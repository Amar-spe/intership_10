"""
sensor_corridor.py
==================

Single source of truth for the two-wall optical sensor geometry used by BOTH the
batched synthetic dataset generator and the live interactive simulation.  Nothing
else in the project may re-implement a ray, angle, or occlusion formula.

Coordinate system (right-handed, SI units, metres)
--------------------------------------------------
* Floor plane is XZ (y = 0).  +Y is vertical up.
* Wall A (emitters)  at x = 0.0                : emitter  E[i, j] = (0.0, y_i, z_j)
* Wall B (receivers) at x = corridor_width     : receiver R[i, j] = (W,   y_i, z_j)
  (i indexes rows along Y, j indexes columns along Z; M = n_rows, N = n_cols).
* The patient is centred at (x = W/2, z = 0) by default.

Skeleton local frame (what datasets / the squat generator produce)
------------------------------------------------------------------
* y is absolute height above the floor; x and z are relative to the patient centre.
* Yaw 0 -> patient faces +Z.  Because the frame is right-handed with +Y up, the
  patient's LEFT side is then +X (toward Wall B) and the RIGHT side is -X.
* Yaw +90 deg -> patient faces +X (toward Wall B, i.e. a frontal silhouette).
* At yaw 0 the x-directed beams see the SAGITTAL silhouette (knee/hip/trunk
  excursion along z); at yaw 90 they see the FRONTAL silhouette (valgus).

Shapes
------
Every public function accepts joint arrays shaped ``(..., J, 3)`` -- i.e.
``(J, 3)``, ``(T, J, 3)``, ``(B, T, J, 3)`` or any other leading batch dims -- and
returns arrays with the same leading dims.  Time is the LAST leading axis for the
angle/phase helpers (``axis=-1`` by default on ``(..., T)`` angle arrays).

Run ``python sensor_corridor.py`` for a dataset-free end-to-end self-test.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]
Scalar = Union[float, FloatArray]

EPS = 1e-9
UP = np.array([0.0, 1.0, 0.0])

__all__ = [
    "Joint", "JOINT_NAMES", "NUM_JOINTS", "SegmentSpec", "SEGMENTS", "SEGMENT_NAMES",
    "NUM_SEGMENTS", "DEFAULT_LIMB_RADII", "CorridorConfig", "Placement", "Skeleton",
    "OpticalCorridor", "RayHits", "Observation", "as_joint_array", "place_in_corridor",
    "sample_placement", "spawn_rngs", "segment_segment_closest", "apply_sensor_noise",
    "compute_joint_angles", "segment_optical_angles", "frame_delta", "phase_axis",
    "resample_to_phase", "build_ideal_reference", "phase_error",
    "compute_angular_difference_features", "SquatParams", "synthetic_squat",
    "run_self_test",
]

# --------------------------------------------------------------------------- #
# Skeleton definition
# --------------------------------------------------------------------------- #
class Joint(IntEnum):
    """Joint ordering of the canonical (..., 8, 3) skeleton array."""
    PELVIS = 0     # mid-pelvis / hip centre
    L_HIP = 1
    R_HIP = 2
    L_KNEE = 3
    R_KNEE = 4
    L_ANKLE = 5
    R_ANKLE = 6
    TRUNK = 7      # shoulder centre / upper trunk


JOINT_NAMES: Tuple[str, ...] = tuple(j.name for j in Joint)
NUM_JOINTS: int = len(Joint)


@dataclass(frozen=True)
class SegmentSpec:
    """A limb/trunk segment modelled as a capsule: 3-D line segment + radius."""
    name: str
    proximal: Joint
    distal: Joint


SEGMENTS: Tuple[SegmentSpec, ...] = (
    SegmentSpec("L_THIGH", Joint.L_HIP, Joint.L_KNEE),
    SegmentSpec("R_THIGH", Joint.R_HIP, Joint.R_KNEE),
    SegmentSpec("L_SHANK", Joint.L_KNEE, Joint.L_ANKLE),
    SegmentSpec("R_SHANK", Joint.R_KNEE, Joint.R_ANKLE),
    SegmentSpec("TRUNK", Joint.PELVIS, Joint.TRUNK),
)
SEGMENT_NAMES: Tuple[str, ...] = tuple(s.name for s in SEGMENTS)
NUM_SEGMENTS: int = len(SEGMENTS)
_PROX = np.array([int(s.proximal) for s in SEGMENTS])
_DIST = np.array([int(s.distal) for s in SEGMENTS])

DEFAULT_LIMB_RADII: Dict[str, float] = {
    "L_THIGH": 0.08, "R_THIGH": 0.08,
    "L_SHANK": 0.055, "R_SHANK": 0.055,
    "TRUNK": 0.13,
}


def as_joint_array(x: Union[FloatArray, Mapping[str, FloatArray], "Skeleton"],
                   dtype: Any = np.float64) -> FloatArray:
    """Validate/convert to a ``(..., J, 3)`` array. Accepts a name->(...,3) mapping."""
    if isinstance(x, Skeleton):
        return x.joints
    if isinstance(x, Mapping):
        missing = [n for n in JOINT_NAMES if n not in x]
        if missing:
            raise KeyError(f"skeleton dict missing joints: {missing}")
        x = np.stack([np.asarray(x[n], dtype=dtype) for n in JOINT_NAMES], axis=-2)
    a = np.asarray(x, dtype=dtype)
    if a.ndim < 2 or a.shape[-2:] != (NUM_JOINTS, 3):
        raise ValueError(f"expected (..., {NUM_JOINTS}, 3) joints, got {a.shape}")
    return a


@dataclass
class Skeleton:
    """Thin wrapper around a ``(..., J, 3)`` joint array with dict conversion."""
    joints: FloatArray

    def __post_init__(self) -> None:
        self.joints = as_joint_array(self.joints)

    @classmethod
    def from_dict(cls, d: Mapping[str, FloatArray]) -> "Skeleton":
        return cls(as_joint_array(d))

    def to_dict(self) -> Dict[str, FloatArray]:
        return {n: self.joints[..., i, :] for i, n in enumerate(JOINT_NAMES)}

    @property
    def batch_shape(self) -> Tuple[int, ...]:
        return self.joints.shape[:-2]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class CorridorConfig:
    """All sensor + placement parameters; serialisable to/from YAML/dict."""
    corridor_width: float = 2.0
    n_rows: int = 16                                   # M  (emitters along Y)
    n_cols: int = 16                                   # N  (emitters along Z)
    y_range: Tuple[float, float] = (0.05, 1.65)
    z_range: Tuple[float, float] = (-0.6, 0.6)
    # Extra (row, col) receiver index offsets; (0, 0) = straight beams, always kept
    # first.  Non-zero offsets add diagonal beams with non-zero az/el angles.
    receiver_offsets: Tuple[Tuple[int, int], ...] = ((0, 0),)
    patient_center_x: Optional[float] = None           # None -> corridor_width / 2
    patient_center_z: float = 0.0
    patient_yaw_deg: float = 0.0
    limb_radii: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_LIMB_RADII))
    beam_radius: float = 0.005                         # finite beam thickness (m)
    false_positive_rate: float = 0.0                   # clear beam reported blocked
    false_negative_rate: float = 0.0                   # blocked beam reported clear
    joint_noise_std: float = 0.0                       # Gaussian joint jitter (m)
    seed: int = 0
    chunk_frames: int = 256                            # frames per vectorised chunk

    def __post_init__(self) -> None:
        if self.corridor_width <= 0:
            raise ValueError("corridor_width must be > 0")
        if self.n_rows < 2 or self.n_cols < 2:
            raise ValueError("n_rows and n_cols must be >= 2")
        self.y_range = (float(self.y_range[0]), float(self.y_range[1]))
        self.z_range = (float(self.z_range[0]), float(self.z_range[1]))
        offs = [tuple(int(v) for v in o) for o in self.receiver_offsets]
        offs = [o for o in offs if o != (0, 0)]
        self.receiver_offsets = ((0, 0),) + tuple(dict.fromkeys(offs))
        radii = dict(DEFAULT_LIMB_RADII)
        radii.update({k: float(v) for k, v in self.limb_radii.items()})
        unknown = set(radii) - set(SEGMENT_NAMES)
        if unknown:
            raise KeyError(f"unknown segments in limb_radii: {sorted(unknown)}")
        self.limb_radii = radii
        for r in (self.false_positive_rate, self.false_negative_rate):
            if not 0.0 <= r <= 1.0:
                raise ValueError("false_positive/negative rates must be in [0, 1]")

    @property
    def center_x(self) -> float:
        return self.corridor_width / 2.0 if self.patient_center_x is None else self.patient_center_x

    def default_placement(self) -> "Placement":
        return Placement(self.center_x, self.patient_center_z, self.patient_yaw_deg)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CorridorConfig":
        return cls(**dict(d))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str, section: Optional[str] = "corridor") -> "CorridorConfig":
        import yaml  # local import: keeps the module importable without PyYAML
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return cls.from_dict(d[section] if section else d)


# --------------------------------------------------------------------------- #
# Placement & seeding
# --------------------------------------------------------------------------- #
@dataclass
class Placement:
    """Patient pose in the corridor.  Fields may be scalars or arrays whose shape
    matches the LEADING batch dims of the joints (e.g. ``(B,)`` for ``(B,T,J,3)``)."""
    center_x: Scalar
    center_z: Scalar = 0.0
    yaw_deg: Scalar = 0.0


def _lead(v: Scalar, ndim: int) -> FloatArray:
    """Reshape ``v`` so it broadcasts against an ``ndim``-dim array on its LEFT dims."""
    a = np.asarray(v, dtype=np.float64)
    return a.reshape(a.shape + (1,) * max(ndim - a.ndim, 0))


def place_in_corridor(joints_local: Union[FloatArray, Mapping[str, FloatArray]],
                      placement: Placement) -> FloatArray:
    """Local skeleton -> world coordinates (rotation about +Y, then translation)."""
    j = as_joint_array(joints_local)
    nd = j.ndim - 1                                    # dims of the x/y/z component arrays
    th = np.radians(_lead(placement.yaw_deg, nd))
    c, s = np.cos(th), np.sin(th)
    x, y, z = j[..., 0], j[..., 1], j[..., 2]
    xw = x * c + z * s + _lead(placement.center_x, nd)
    zw = -x * s + z * c + _lead(placement.center_z, nd)
    return np.stack([xw, y, zw], axis=-1)


def spawn_rngs(seed: int, n: int) -> List[np.random.Generator]:
    """``n`` statistically independent, reproducible generators (for per-sample/worker use)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def sample_placement(cfg: CorridorConfig, rng: np.random.Generator, n: Optional[int] = None,
                     x_jitter: float = 0.10, z_jitter: float = 0.10,
                     yaw_jitter_deg: float = 10.0) -> Placement:
    """Randomised placement around the config's default (scalars if ``n`` is None)."""
    size = None if n is None else (n,)
    return Placement(
        center_x=cfg.center_x + rng.uniform(-x_jitter, x_jitter, size),
        center_z=cfg.patient_center_z + rng.uniform(-z_jitter, z_jitter, size),
        yaw_deg=cfg.patient_yaw_deg + rng.uniform(-yaw_jitter_deg, yaw_jitter_deg, size),
    )


# --------------------------------------------------------------------------- #
# Core geometry: segment-segment closest point (vectorised, broadcasting)
# --------------------------------------------------------------------------- #
def segment_segment_closest(p1: FloatArray, q1: FloatArray, p2: FloatArray, q2: FloatArray,
                            eps: float = 1e-12) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """Closest distance between segments [p1,q1] and [p2,q2] (Ericson, RTCD 5.1.9).

    All inputs are ``(..., 3)`` and broadcast against each other.  Returns
    ``(distance, s, t)`` with s, t in [0, 1] the parameters of the closest points
    on the first and second segment.  Handles parallel and zero-length segments.
    """
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    a_s, e_s = np.maximum(a, eps), np.maximum(e, eps)
    denom = a * e - b * b
    ok = denom > 1e-10 * np.maximum(a * e, eps)        # non-parallel
    s = np.where(ok, np.clip((b * f - c * e) / np.where(ok, denom, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / e_s
    s = np.where(t < 0.0, np.clip(-c / a_s, 0.0, 1.0),
                 np.where(t > 1.0, np.clip((b - c) / a_s, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    diff = (p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None])
    return np.linalg.norm(diff, axis=-1), s, t


# --------------------------------------------------------------------------- #
# Kinematics
# --------------------------------------------------------------------------- #
def _unit(v: FloatArray) -> FloatArray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), EPS)


def _angle_deg(u: FloatArray, v: FloatArray) -> FloatArray:
    """Unsigned angle between vectors (deg), numerically stable via atan2(|u x v|, u.v)."""
    cross = np.linalg.norm(np.cross(u, v), axis=-1)
    dot = np.sum(u * v, axis=-1)
    return np.degrees(np.arctan2(cross, dot))


def body_axes(joints: FloatArray) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """(forward, lateral_left, up) unit vectors per frame, each ``(..., 3)``.

    lateral points to the patient's LEFT (R_HIP -> L_HIP, made horizontal);
    forward = lateral x up  (= +Z when the patient faces +Z in the right-handed frame).
    """
    lat = joints[..., Joint.L_HIP, :] - joints[..., Joint.R_HIP, :]
    lat = lat - np.sum(lat * UP, axis=-1, keepdims=True) * UP
    lat = _unit(lat)
    up = np.broadcast_to(UP, lat.shape)
    fwd = _unit(np.cross(lat, up))
    return fwd, lat, up


def _fppa(hip: FloatArray, knee: FloatArray, ankle: FloatArray, lat: FloatArray,
          up: FloatArray, outward_sign: float) -> Tuple[FloatArray, FloatArray]:
    """Frontal-plane projection angle (valgus proxy, deg) and knee medial offset (m).

    Positive = valgus (knee medial to the hip-ankle line).  ``outward_sign`` is +1 for
    the left leg (outward = +lateral) and -1 for the right leg.
    """
    def proj(p: FloatArray) -> FloatArray:
        return np.stack([np.sum(p * lat, -1), np.sum(p * up, -1)], axis=-1)

    h, k, a = proj(hip), proj(knee), proj(ankle)
    t, s = h - k, a - k
    cross = t[..., 0] * s[..., 1] - t[..., 1] * s[..., 0]
    interior = np.degrees(np.arctan2(np.abs(cross), np.sum(t * s, -1)))
    dev = 180.0 - interior                               # 0 for a straight leg
    ha = a - h
    u = np.sum((k - h) * ha, -1) / np.maximum(np.sum(ha * ha, -1), EPS)
    off_lat = (k - (h + u[..., None] * ha))[..., 0]      # lateral offset of knee from line
    medial = -outward_sign * off_lat
    return np.where(medial >= 0.0, dev, -dev), medial


def compute_joint_angles(joints: Union[FloatArray, Mapping[str, FloatArray]]) -> Dict[str, FloatArray]:
    """Anatomical angles (deg) for ``(..., J, 3)`` joints; every output is ``(...)``.

    knee_flexion_{l,r}   : 0 = straight leg, grows with flexion
    trunk_lean_sagittal  : + = forward lean ; trunk_lean_frontal: + = toward patient's left
    trunk_lean_total     : angle between trunk axis and vertical
    valgus_{l,r}         : frontal-plane projection angle, + = valgus, - = varus
    knee_medial_offset_{l,r} (m): + = knee medial to hip-ankle line
    knee_flexion_asym    : L - R (deg);  knee_flexion_symmetry_index: 100*(L-R)/mean (%)
    valgus_asym          : valgus_l - valgus_r (deg)
    """
    j = as_joint_array(joints)
    fwd, lat, up = body_axes(j)
    out: Dict[str, FloatArray] = {}
    for side, (hip, knee, ank, sign) in {
        "l": (Joint.L_HIP, Joint.L_KNEE, Joint.L_ANKLE, +1.0),
        "r": (Joint.R_HIP, Joint.R_KNEE, Joint.R_ANKLE, -1.0),
    }.items():
        h, k, a = j[..., hip, :], j[..., knee, :], j[..., ank, :]
        out[f"knee_flexion_{side}"] = 180.0 - _angle_deg(h - k, a - k)
        out[f"valgus_{side}"], out[f"knee_medial_offset_{side}"] = _fppa(h, k, a, lat, up, sign)
    trunk = j[..., Joint.TRUNK, :] - j[..., Joint.PELVIS, :]
    vert = np.sum(trunk * up, -1)
    out["trunk_lean_sagittal"] = np.degrees(np.arctan2(np.sum(trunk * fwd, -1), vert))
    out["trunk_lean_frontal"] = np.degrees(np.arctan2(np.sum(trunk * lat, -1), vert))
    out["trunk_lean_total"] = _angle_deg(trunk, up)
    fl, fr = out["knee_flexion_l"], out["knee_flexion_r"]
    out["knee_flexion_mean"] = 0.5 * (fl + fr)
    out["knee_flexion_asym"] = fl - fr
    mean_abs = 0.5 * (np.abs(fl) + np.abs(fr))
    out["knee_flexion_symmetry_index"] = np.where(
        mean_abs > 1.0, 100.0 * (fl - fr) / np.maximum(mean_abs, EPS), 0.0)
    out["valgus_asym"] = out["valgus_l"] - out["valgus_r"]
    return out


def segment_endpoints(joints: FloatArray) -> FloatArray:
    """``(..., J, 3)`` -> ``(..., S, 2, 3)`` proximal/distal endpoints of every segment."""
    return np.stack([joints[..., _PROX, :], joints[..., _DIST, :]], axis=-2)


def segment_optical_angles(joints: Union[FloatArray, Mapping[str, FloatArray]]) -> Dict[str, FloatArray]:
    """Orientation of each segment (proximal -> distal) w.r.t. the emitter->receiver (+X) axis.

    All outputs ``(..., S)`` in degrees:
      azimuth      : atan2(dz, dx) in the floor plane (ill-conditioned for near-vertical limbs;
                     see ``horizontal_extent``)
      elevation    : atan2(dy, hypot(dx, dz)) above the floor plane
      proj_yz      : atan2(dz, dy) - apparent angle in the sensor (Y-Z) plane vs. vertical;
                     this is what the straight beams actually "see" (well conditioned)
      proj_xy      : atan2(dx, dy) - frontal-plane apparent angle vs. vertical
      horizontal_extent (m): hypot(dx, dz)
    """
    seg = segment_endpoints(as_joint_array(joints))
    d = seg[..., 1, :] - seg[..., 0, :]
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    hor = np.hypot(dx, dz)
    return {
        "azimuth": np.degrees(np.arctan2(dz, dx)),
        "elevation": np.degrees(np.arctan2(dy, hor)),
        "proj_yz": np.degrees(np.arctan2(dz, dy)),
        "proj_xy": np.degrees(np.arctan2(dx, dy)),
        "horizontal_extent": hor,
    }


# --------------------------------------------------------------------------- #
# Optical corridor: beams, occlusion, sensor noise
# --------------------------------------------------------------------------- #
@dataclass
class RayHits:
    """Result of intersecting all beams with all segments.  Leading dims = input batch dims."""
    blocked: BoolArray                      # (..., R)  any segment intercepts the beam
    penetration: FloatArray                 # (..., R)  max (radius+beam - dist), 0 if clear
    first_segment: NDArray[np.int64]        # (..., R)  segment index of deepest hit, -1 if clear
    min_distance: Optional[FloatArray]      # (..., S, R) beam<->segment-axis distance (m)
    blocked_by_segment: Optional[BoolArray]  # (..., S, R)


@dataclass
class Observation:
    """One simulated sensor reading (used identically by generator and live sim)."""
    joints_world: FloatArray                # (..., J, 3)
    hits: RayHits                           # noise-free geometry
    blocked: BoolArray                      # (..., R)  after sensor noise
    grid: NDArray[np.uint8]                 # (..., M, N) straight-beam occlusion image
    placement: Placement

    @property
    def intensity(self) -> FloatArray:
        """Receiver signal: 1.0 clear, 0.0 blocked."""
        return 1.0 - self.blocked.astype(np.float64)


def apply_sensor_noise(blocked: BoolArray, rng: np.random.Generator,
                       false_positive: float, false_negative: float) -> BoolArray:
    """Independent per-beam flips.  Deterministic given ``rng`` state."""
    if false_positive <= 0.0 and false_negative <= 0.0:
        return blocked.copy()
    u = rng.random(blocked.shape)
    return (blocked | (~blocked & (u < false_positive))) & ~(blocked & (u < false_negative))


class OpticalCorridor:
    """Two-wall optical sensor: builds the beam set once, then evaluates skeletons."""

    def __init__(self, cfg: Optional[CorridorConfig] = None) -> None:
        self.cfg = cfg or CorridorConfig()
        c = self.cfg
        M, N, W = c.n_rows, c.n_cols, c.corridor_width
        self.ys = np.linspace(c.y_range[0], c.y_range[1], M)
        self.zs = np.linspace(c.z_range[0], c.z_range[1], N)
        yy, zz = np.meshgrid(self.ys, self.zs, indexing="ij")          # (M, N)
        self.emitters = np.stack([np.zeros_like(yy), yy, zz], axis=-1)  # Wall A, x = 0
        self.receivers = np.stack([np.full_like(yy, W), yy, zz], axis=-1)  # Wall B, x = W

        ii, jj = np.meshgrid(np.arange(M), np.arange(N), indexing="ij")
        origins, ends, eidx, offs = [], [], [], []
        for di, dj in c.receiver_offsets:                 # (0,0) first -> primary beams first
            ri, rj = ii + di, jj + dj
            valid = (ri >= 0) & (ri < M) & (rj >= 0) & (rj < N)
            origins.append(self.emitters[ii[valid], jj[valid]])
            ends.append(self.receivers[ri[valid], rj[valid]])
            eidx.append(np.stack([ii[valid], jj[valid]], -1))
            offs.append(np.tile([di, dj], (int(valid.sum()), 1)))
        self.ray_origins = np.concatenate(origins)         # (R, 3)
        self.ray_ends = np.concatenate(ends)               # (R, 3)
        self.ray_grid_index = np.concatenate(eidx)         # (R, 2) emitter (row, col)
        self.ray_offset = np.concatenate(offs)             # (R, 2)
        d = self.ray_ends - self.ray_origins
        self.ray_length = np.linalg.norm(d, axis=-1)
        self.ray_dirs = d / self.ray_length[:, None]
        hor = np.hypot(d[:, 0], d[:, 2])
        #: beam azimuth (floor-plane angle from +X) and elevation (above floor plane), deg
        self.ray_azimuth_deg = np.degrees(np.arctan2(d[:, 2], d[:, 0]))
        self.ray_elevation_deg = np.degrees(np.arctan2(d[:, 1], hor))
        self.n_rays = self.ray_origins.shape[0]
        self.n_primary = M * N
        self.segment_radii = np.array([c.limb_radii[n] for n in SEGMENT_NAMES])

    # ---- placement helpers ------------------------------------------------ #
    def default_placement(self) -> Placement:
        return self.cfg.default_placement()

    def to_world(self, joints_local: FloatArray, placement: Optional[Placement] = None) -> FloatArray:
        return place_in_corridor(joints_local, placement or self.default_placement())

    # ---- intersection ----------------------------------------------------- #
    def intersect(self, joints_world: Union[FloatArray, Mapping[str, FloatArray]],
                  keep_per_segment: bool = True) -> RayHits:
        """Closest-point distance + interception flags between every beam and every segment.

        A beam is blocked by a segment when the distance between the beam line-segment and
        the segment axis is <= segment radius + beam radius.  Set ``keep_per_segment=False``
        in bulk generation to avoid storing the (..., S, R) distance tensor.
        """
        j = as_joint_array(joints_world)
        lead = j.shape[:-2]
        flat = j.reshape((-1, NUM_JOINTS, 3))
        n = flat.shape[0]
        S, R = NUM_SEGMENTS, self.n_rays
        thr = (self.segment_radii + self.cfg.beam_radius)[None, :, None]      # (1, S, 1)
        blocked = np.empty((n, R), dtype=bool)
        pen = np.empty((n, R))
        first = np.empty((n, R), dtype=np.int64)
        dist_all = np.empty((n, S, R)) if keep_per_segment else None
        p2, q2 = self.ray_origins[None, None], self.ray_ends[None, None]      # (1,1,R,3)
        step = max(int(self.cfg.chunk_frames), 1)
        for a in range(0, n, step):
            seg = segment_endpoints(flat[a:a + step])                         # (n,S,2,3)
            dist, _, _ = segment_segment_closest(
                seg[:, :, None, 0, :], seg[:, :, None, 1, :], p2, q2)         # (n,S,R)
            depth = thr - dist
            hit = depth >= 0.0
            blocked[a:a + step] = hit.any(axis=1)
            pm = np.clip(depth, 0.0, None)
            pen[a:a + step] = pm.max(axis=1)
            first[a:a + step] = np.where(blocked[a:a + step], pm.argmax(axis=1), -1)
            if dist_all is not None:
                dist_all[a:a + step] = dist
        return RayHits(
            blocked=blocked.reshape(lead + (R,)),
            penetration=pen.reshape(lead + (R,)),
            first_segment=first.reshape(lead + (R,)),
            min_distance=None if dist_all is None else dist_all.reshape(lead + (S, R)),
            blocked_by_segment=None if dist_all is None
            else (dist_all <= thr).reshape(lead + (S, R)),
        )

    def to_grid(self, blocked: BoolArray) -> NDArray[np.uint8]:
        """Straight-beam occlusion image ``(..., M, N)``; row i = height y_i, col j = depth z_j."""
        g = blocked[..., :self.n_primary]
        return g.reshape(g.shape[:-1] + (self.cfg.n_rows, self.cfg.n_cols)).astype(np.uint8)

    def silhouette_features(self, grid: NDArray[np.uint8]) -> Dict[str, FloatArray]:
        """Compact sensor-derived features from the occlusion grid (all ``(...)``)."""
        m = grid.astype(bool)
        cnt = m.sum(axis=(-2, -1))
        safe = np.maximum(cnt, 1)
        ys, zs = self.ys[:, None], self.zs[None, :]
        none = cnt == 0

        def ext(vals: FloatArray, fn: Any, fill: float) -> FloatArray:
            return np.where(none, 0.0, fn(np.where(m, vals, fill), axis=(-2, -1)))

        return {
            "blocked_count": cnt.astype(np.float64),
            "centroid_y": (m * ys).sum(axis=(-2, -1)) / safe,
            "centroid_z": (m * zs).sum(axis=(-2, -1)) / safe,
            "y_top": ext(ys, np.max, -np.inf), "y_bottom": ext(ys, np.min, np.inf),
            "z_min": ext(zs, np.min, np.inf), "z_max": ext(zs, np.max, -np.inf),
        }

    # ---- one-call sensor model -------------------------------------------- #
    def observe(self, joints_local: Union[FloatArray, Mapping[str, FloatArray]],
                placement: Optional[Placement] = None, rng: Optional[np.random.Generator] = None,
                noisy: bool = True, keep_per_segment: bool = True) -> Observation:
        """local skeleton -> placement -> beams/occlusion -> sensor noise -> grid.

        This is THE function both the dataset generator and the live simulation call.
        Pass an explicit ``rng`` (see ``spawn_rngs``) for reproducible per-sample noise.
        """
        c = self.cfg
        rng = np.random.default_rng(c.seed) if rng is None else rng
        j = as_joint_array(joints_local)
        if noisy and c.joint_noise_std > 0.0:
            j = j + rng.normal(0.0, c.joint_noise_std, j.shape)
        pl = placement or self.default_placement()
        jw = place_in_corridor(j, pl)
        hits = self.intersect(jw, keep_per_segment=keep_per_segment)
        blocked = hits.blocked
        if noisy:
            blocked = apply_sensor_noise(blocked, rng, c.false_positive_rate, c.false_negative_rate)
        return Observation(jw, hits, blocked, self.to_grid(blocked), pl)


# --------------------------------------------------------------------------- #
# Angular difference features
# --------------------------------------------------------------------------- #
def frame_delta(theta: FloatArray, axis: int = -1, dt: Optional[float] = None,
                pad: str = "zero") -> FloatArray:
    """delta_theta_t = theta_t - theta_{t-1} along ``axis`` (divided by ``dt`` -> deg/s).

    pad: "zero" (delta_0 = 0, same length), "edge" (delta_0 = delta_1), "none" (length T-1).
    """
    th = np.moveaxis(np.asarray(theta, dtype=np.float64), axis, -1)
    d = np.diff(th, axis=-1)
    if pad == "zero" or th.shape[-1] < 2:
        d = np.concatenate([np.zeros_like(th[..., :1]), d], axis=-1)
    elif pad == "edge":
        d = np.concatenate([d[..., :1], d], axis=-1)
    elif pad != "none":
        raise ValueError("pad must be 'zero', 'edge' or 'none'")
    if dt is not None:
        d = d / dt
    return np.moveaxis(d, -1, axis)


def phase_axis(n_phase: int) -> FloatArray:
    """Normalised repetition phase tau in [0, 1]."""
    return np.linspace(0.0, 1.0, n_phase)


def resample_to_phase(theta: FloatArray, n_phase: int = 100, axis: int = -1) -> FloatArray:
    """Linearly resample a time series (one repetition) onto ``n_phase`` points of tau in [0,1]."""
    th = np.moveaxis(np.asarray(theta, dtype=np.float64), axis, -1)
    T = th.shape[-1]
    if T == 1:
        out = np.repeat(th, n_phase, axis=-1)
    else:
        pos = np.linspace(0.0, T - 1, n_phase)
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, T - 1)
        w = pos - i0
        out = th[..., i0] * (1.0 - w) + th[..., i1] * w
    return np.moveaxis(out, -1, axis)


def build_ideal_reference(trajectories: Sequence[FloatArray], n_phase: int = 100
                          ) -> Tuple[FloatArray, FloatArray]:
    """Mean and std over repetitions (each a 1-D angle series, any length) on the tau grid."""
    stack = np.stack([resample_to_phase(np.asarray(t, float), n_phase) for t in trajectories])
    return stack.mean(axis=0), stack.std(axis=0)


def phase_error(theta: FloatArray, theta_ideal: FloatArray, axis: int = -1) -> FloatArray:
    """err_theta_tau = theta_tau - theta_ideal_tau, with theta resampled to the ideal's length."""
    ideal = np.asarray(theta_ideal, dtype=np.float64)
    th_tau = resample_to_phase(theta, ideal.shape[-1], axis=axis)
    return th_tau - np.moveaxis(ideal, -1, axis) if axis != -1 else th_tau - ideal


def compute_angular_difference_features(theta: FloatArray, theta_ideal: Optional[FloatArray] = None,
                                        n_phase: int = 100, dt: Optional[float] = None,
                                        axis: int = -1) -> Dict[str, FloatArray]:
    """Both angular-difference feature families for one angle channel.

    Returns: ``delta`` (time domain, same length as theta), ``theta_tau``, ``delta_tau``
    (delta on the phase grid), ``tau``, and ``err_tau`` when ``theta_ideal`` is given.
    """
    n_out = theta_ideal.shape[-1] if theta_ideal is not None else n_phase
    th_tau = resample_to_phase(theta, n_out, axis=axis)
    out = {
        "delta": frame_delta(theta, axis=axis, dt=dt),
        "theta_tau": th_tau,
        "delta_tau": frame_delta(th_tau, axis=axis, dt=None),
        "tau": phase_axis(n_out),
    }
    if theta_ideal is not None:
        out["err_tau"] = phase_error(theta, theta_ideal, axis=axis)
    return out


# --------------------------------------------------------------------------- #
# Synthetic test squat (planar sagittal model + optional valgus) -- also reusable
# as the base template for the dataset generator's error modes.
# --------------------------------------------------------------------------- #
@dataclass
class SquatParams:
    max_knee_flexion_deg: float = 115.0
    valgus_m: float = 0.0               # peak medial knee displacement (m)
    valgus_right_scale: float = 1.0     # 0 -> left-only valgus (asymmetric)
    shank_incline_ratio: float = 0.45   # shank angle from vertical = ratio * flexion
    trunk_lean_ratio: float = 0.30      # forward trunk lean = ratio * flexion
    shank_length: float = 0.43
    thigh_length: float = 0.45
    trunk_length: float = 0.50
    ankle_height: float = 0.08
    hip_half_width: float = 0.09
    ankle_half_width: float = 0.10


def synthetic_squat(params: Optional[SquatParams] = None, n_frames: int = 120) -> FloatArray:
    """One squat repetition, local frame, facing +Z, returned as ``(T, J, 3)``.

    Knee flexion follows 0.5*(1 - cos(2*pi*tau)) * max_flexion.  Valgus displaces the
    knees medially in proportion to flexion depth (segment lengths change by <1 mm).
    """
    p = params or SquatParams()
    tau = np.linspace(0.0, 1.0, n_frames)
    phi_deg = p.max_knee_flexion_deg * 0.5 * (1.0 - np.cos(2.0 * np.pi * tau))
    phi = np.radians(phi_deg)
    alpha = p.shank_incline_ratio * phi            # shank from vertical (knee forward of ankle)
    gamma = alpha - phi                            # thigh from vertical (hip behind knee)
    beta = p.trunk_lean_ratio * phi                # trunk forward lean from vertical
    ay = p.ankle_height
    kz, ky = p.shank_length * np.sin(alpha), ay + p.shank_length * np.cos(alpha)
    hz, hy = kz + p.thigh_length * np.sin(gamma), ky + p.thigh_length * np.cos(gamma)
    tz, ty = hz + p.trunk_length * np.sin(beta), hy + p.trunk_length * np.cos(beta)
    u = (hy - ky) / np.maximum(hy - ay, EPS)       # knee position along hip->ankle
    depth = phi_deg / max(p.max_knee_flexion_deg, EPS)

    J = np.zeros((n_frames, NUM_JOINTS, 3))
    J[:, Joint.PELVIS] = np.stack([np.zeros(n_frames), hy, hz], -1)
    J[:, Joint.TRUNK] = np.stack([np.zeros(n_frames), ty, tz], -1)
    for sign, hip, knee, ank, vscale in (
        (+1.0, Joint.L_HIP, Joint.L_KNEE, Joint.L_ANKLE, 1.0),
        (-1.0, Joint.R_HIP, Joint.R_KNEE, Joint.R_ANKLE, p.valgus_right_scale),
    ):
        hx, ax = sign * p.hip_half_width, sign * p.ankle_half_width
        kx = hx + (ax - hx) * u - sign * vscale * p.valgus_m * depth   # medial = toward x=0
        J[:, hip] = np.stack([np.full(n_frames, hx), hy, hz], -1)
        J[:, knee] = np.stack([kx, ky, kz], -1)
        J[:, ank] = np.stack([np.full(n_frames, ax), np.full(n_frames, ay), np.zeros(n_frames)], -1)
    return J


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def _brute_min_dist(p1: FloatArray, q1: FloatArray, p2: FloatArray, q2: FloatArray, n: int = 401) -> float:
    s = np.linspace(0.0, 1.0, n)[:, None]
    a, b = p1 + (q1 - p1) * s, p2 + (q2 - p2) * s
    return float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())


def _ascii_grid(cor: OpticalCorridor, grid: NDArray[np.uint8]) -> str:
    rows = []
    for i in range(cor.cfg.n_rows - 1, -1, -1):
        rows.append(f"  y={cor.ys[i]:4.2f} |" + "".join("#" if grid[i, j] else "." for j in range(cor.cfg.n_cols)))
    rows.append("          z: " + f"{cor.zs[0]:+.2f} (behind) ... {cor.zs[-1]:+.2f} (front)")
    return "\n".join(rows)


def run_self_test(verbose: bool = True) -> bool:
    """Dataset-free end-to-end check.  Raises AssertionError on any failed check."""
    log = print if verbose else (lambda *a, **k: None)
    failures: List[str] = []

    def ok(name: str, cond: bool, detail: str = "") -> None:
        log(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        if not cond:
            failures.append(name)

    log("== 1. Geometry ==")
    cfg = CorridorConfig(seed=7)
    cor = OpticalCorridor(cfg)
    M, N, W = cfg.n_rows, cfg.n_cols, cfg.corridor_width
    log(f"  emitters {cor.emitters.shape}, receivers {cor.receivers.shape}, rays {cor.n_rays}")
    ok("Wall A at x=0, Wall B at x=W", np.allclose(cor.emitters[..., 0], 0) and np.allclose(cor.receivers[..., 0], W))
    ok("beams are parallel to +X (az=el=0)", np.allclose(cor.ray_azimuth_deg, 0) and np.allclose(cor.ray_elevation_deg, 0))
    diag = OpticalCorridor(CorridorConfig(receiver_offsets=((0, 0), (1, 2), (-1, -2))))
    ok("diagonal beams give non-zero az/el", np.abs(diag.ray_azimuth_deg).max() > 1 and np.abs(diag.ray_elevation_deg).max() > 1,
       f"{diag.n_rays} rays, max az {np.abs(diag.ray_azimuth_deg).max():.1f} deg")

    log("== 2. Segment-segment distance vs brute force ==")
    ok("parallel offset", abs(segment_segment_closest(np.array([0, 0, 0.]), np.array([1, 0, 0.]), np.array([0, .3, 0.]), np.array([1, .3, 0.]))[0] - 0.3) < 1e-9)
    ok("crossing", abs(segment_segment_closest(np.array([0, 0, 0.]), np.array([1, 0, 0.]), np.array([.5, -1, .5]), np.array([.5, 1, .5]))[0] - 0.5) < 1e-9)
    ok("collinear gap", abs(segment_segment_closest(np.array([0, 0, 0.]), np.array([1, 0, 0.]), np.array([2, 0, 0.]), np.array([3, 0, 0.]))[0] - 1.0) < 1e-9)
    rng = np.random.default_rng(0)
    worst_over, worst_under = 0.0, 0.0
    for _ in range(60):
        P = rng.uniform(0, 2, (4, 3))
        d, _, _ = segment_segment_closest(P[0], P[1], P[2], P[3])
        bf = _brute_min_dist(*P)
        worst_over, worst_under = max(worst_over, float(d) - bf), max(worst_under, bf - float(d))
    ok("analytic <= brute (upper bound) and within 1 cm", worst_over < 1e-9 and worst_under < 0.01,
       f"over {worst_over:.1e}, under {worst_under:.4f}")

    log("== 3. Squat trajectories & kinematics ==")
    T = 120
    trajs = {
        "optimal": synthetic_squat(SquatParams(115.0, 0.0), T),
        "shallow": synthetic_squat(SquatParams(55.0, 0.0), T),
        "valgus": synthetic_squat(SquatParams(110.0, 0.05), T),
        "valgus_L_only": synthetic_squat(SquatParams(110.0, 0.05, valgus_right_scale=0.0), T),
    }
    names = list(trajs)
    batch = np.stack([trajs[k] for k in names])                       # (B, T, J, 3)
    log(f"  local batch {batch.shape}")
    ang = compute_joint_angles(batch)
    log(f"  angle channels: {len(ang)}, each {ang['knee_flexion_l'].shape}")
    pk = {k: ang["knee_flexion_mean"][i].max() for i, k in enumerate(names)}
    fp = {k: np.abs(ang["valgus_l"][i]).max() for i, k in enumerate(names)}
    log("  peak knee flexion (deg): " + ", ".join(f"{k}={v:.1f}" for k, v in pk.items()))
    log("  peak |valgus L| (deg):   " + ", ".join(f"{k}={v:.1f}" for k, v in fp.items()))
    ok("optimal flexion ~115", abs(pk["optimal"] - 115.0) < 3.0)
    ok("shallow flexion ~55", abs(pk["shallow"] - 55.0) < 3.0)
    ok("optimal has ~0 valgus", fp["optimal"] < 1.0)
    ok("valgus case has clear valgus (>5 deg, positive sign)",
       fp["valgus"] > 5.0 and ang["valgus_l"][2].max() > 5.0 and ang["valgus_r"][2].max() > 5.0)
    ok("unilateral valgus -> valgus_asym", np.abs(ang["valgus_asym"][3]).max() > 5.0 and np.abs(ang["valgus_asym"][0]).max() < 1.0,
       f"{np.abs(ang['valgus_asym'][3]).max():.1f} deg")
    ok("optimal knee symmetry ~0", np.abs(ang["knee_flexion_asym"][0]).max() < 1e-6)
    ok("trunk leans forward at depth (+ sagittal)", ang["trunk_lean_sagittal"][0].max() > 25.0,
       f"{ang['trunk_lean_sagittal'][0].max():.1f} deg")
    yawed = place_in_corridor(batch, Placement(1.0, 0.2, 37.0))
    ang_w = compute_joint_angles(yawed)
    ok("angles invariant to placement (rotation/translation)",
       all(np.allclose(ang[k], ang_w[k], atol=1e-6) for k in ang))
    oa = segment_optical_angles(yawed)
    log(f"  optical angles: azimuth {oa['azimuth'].shape} (B,T,S), proj_yz {oa['proj_yz'].shape}")

    log("== 4. Optical occlusion ==")
    obs = cor.observe(batch, noisy=False)
    log(f"  joints_world {obs.joints_world.shape} | blocked {obs.hits.blocked.shape} | grid {obs.grid.shape}")
    log(f"  min_distance {obs.hits.min_distance.shape} | penetration {obs.hits.penetration.shape}")
    sf = cor.silhouette_features(obs.grid)
    log("  silhouette (optimal): standing  count={:.0f} y_top={:.2f} y_bottom={:.2f} | deepest count={:.0f} y_top={:.2f}".format(
        sf["blocked_count"][0, 0], sf["y_top"][0, 0], sf["y_bottom"][0, 0],
        sf["blocked_count"][0, T // 2], sf["y_top"][0, T // 2]))
    ok("some, but not all, beams blocked", 0 < obs.hits.blocked.mean() < 1, f"mean blocked {obs.hits.blocked.mean():.3f}")
    ok("silhouette top drops at depth", sf["y_top"][0, T // 2] < sf["y_top"][0, 0] - 0.2)
    ok("shallow squat is taller at bottom than optimal", sf["y_top"][1, T // 2] > sf["y_top"][0, T // 2] + 0.1)
    ok("first_segment valid", obs.hits.first_segment.max() < NUM_SEGMENTS and np.all((obs.hits.first_segment >= 0) == obs.hits.blocked))
    ok("blocked == any(blocked_by_segment)", np.array_equal(obs.hits.blocked, obs.hits.blocked_by_segment.any(axis=-2)))
    log("  optimal squat, deepest frame (yaw 0, sagittal view; '#' = blocked beam):")
    log(_ascii_grid(cor, obs.grid[0, T // 2]))
    side = cor.observe(batch[:1], Placement(W / 2, 0.0, 90.0), noisy=False)
    ok("yaw 90 changes silhouette (frontal view)", not np.array_equal(side.grid[0], obs.grid[0]))
    per_sample = cor.observe(batch[1], noisy=False)
    ok("batched == per-sample", np.array_equal(per_sample.hits.blocked, obs.hits.blocked[1]))
    lean = cor.observe(batch[:1], noisy=False, keep_per_segment=False)
    ok("keep_per_segment=False drops big tensors", lean.hits.min_distance is None and np.array_equal(lean.hits.blocked, obs.hits.blocked[:1]))
    pls = Placement(np.array([W / 2, W / 2 + .1, W / 2 - .1, W / 2]), np.zeros(4), np.array([0., 10., -10., 90.]))
    ob_b = cor.observe(batch, pls, noisy=False)
    ok("per-sample placement arrays == looped", all(
        np.array_equal(ob_b.blocked[i], cor.observe(batch[i], Placement(float(pls.center_x[i]), 0.0, float(pls.yaw_deg[i])), noisy=False).blocked)
        for i in range(4)))

    log("== 5. Determinism & noise ==")
    ncfg = CorridorConfig(seed=11, false_positive_rate=0.02, false_negative_rate=0.05, joint_noise_std=0.005)
    ncor = OpticalCorridor(ncfg)
    a = ncor.observe(batch[0]).blocked
    b = ncor.observe(batch[0]).blocked
    c = OpticalCorridor(CorridorConfig(**{**ncfg.to_dict(), "seed": 12})).observe(batch[0]).blocked
    ok("same seed -> identical", np.array_equal(a, b))
    ok("different seed -> differs", not np.array_equal(a, c), f"{(a != c).mean():.3%} beams differ")
    r1, r2 = spawn_rngs(5, 2), spawn_rngs(5, 2)
    ok("spawn_rngs reproducible & independent", r1[0].random() == r2[0].random() and r1[0].random() != r1[1].random())

    log("== 6. Angular difference features ==")
    theta = ang["knee_flexion_mean"]                                  # (B, T)
    ideal_mean, ideal_std = build_ideal_reference([ang["knee_flexion_mean"][0]], 100)
    feats = compute_angular_difference_features(theta, ideal_mean, dt=1.0 / 30.0)
    log("  " + ", ".join(f"{k}{feats[k].shape}" for k in feats))
    ok("delta length == T and delta_0 == 0", feats["delta"].shape == theta.shape and np.all(feats["delta"][:, 0] == 0))
    ok("delta matches finite difference", np.allclose(feats["delta"][0, 1:] * (1 / 30.0), np.diff(theta[0])))
    ok("optimal vs its own ideal -> err ~ 0", np.abs(feats["err_tau"][0]).max() < 1e-9)
    mid = 50
    ok("shallow err at mid-phase ~ -60 deg", -66 < feats["err_tau"][1, mid] < -54, f"{feats['err_tau'][1, mid]:.1f} deg")
    ok("phase axis spans [0,1]", feats["tau"][0] == 0.0 and feats["tau"][-1] == 1.0)
    ok("resample to T reproduces series", np.allclose(resample_to_phase(theta, T), theta))

    if failures:
        raise AssertionError(f"{len(failures)} check(s) failed: {failures}")
    log("\nALL CHECKS PASSED")
    return True


if __name__ == "__main__":
    run_self_test(verbose=True)
