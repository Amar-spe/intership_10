"""Articulated 3D human rig, Dataset Replay loader, and Parametric Squat Generator.

All skeleton arrays use the canonical ``(T, 8, 3)`` joint order from
``kneerehab.sensor_corridor``:
  0: PELVIS, 1: L_HIP, 2: R_HIP, 3: L_KNEE, 4: R_KNEE,
  5: L_ANKLE, 6: R_ANKLE, 7: TRUNK.

All ``data/`` reads are strictly read-only and restricted to ``val`` / ``test``
splits by default to preserve subject-disjoint evaluation integrity.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from kneerehab.sensor_corridor import (
    DEFAULT_LIMB_RADII,
    EPS,
    JOINT_NAMES,
    NUM_JOINTS,
    SEGMENTS,
    FloatArray,
    Joint,
    Placement,
    SquatParams,
    as_joint_array,
    body_axes,
    compute_joint_angles,
    place_in_corridor,
    synthetic_squat,
)
from kneerehab.synthetic.error_modes import (
    DEFAULT_CLASSES,
    _apply_asymmetry_and_lean,
    resolve_class_name,
)

__all__ = [
    "REPO_ROOT",
    "ParametricSquatParams",
    "SquatTrajectory",
    "HumanRig",
    "DatasetReplaySource",
    "generate_parametric_squat",
    "export_smplx_pose_dict",
    "export_blender_rig_json",
]

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ParametricSquatParams:
    """User-adjustable parameters for procedural 120-frame knee squat animation."""

    squat_depth_deg: float = 112.0      # peak knee flexion (deg)
    knee_valgus_deg: float = 0.0        # frontal-plane valgus (deg, + = medial collapse)
    trunk_lean_deg: float = 32.0        # peak sagittal trunk forward lean (deg)
    asymmetry_ratio: float = 0.0        # [-1, 1]: 0 symmetric, + left-dominant, - right-dominant
    body_scale: float = 1.0             # uniform anthropometric scale factor
    n_frames: int = 120


@dataclass
class SquatTrajectory:
    """One 120-frame squat trajectory with metadata (joints_local never fed to ML model)."""

    joints_local: FloatArray            # (T, 8, 3)
    placement: Placement
    class_name: str
    mode: str                           # "replay" or "parametric"
    subject_id: str = "parametric"
    trial_id: str = "live_000"
    source: str = "parametric"


def generate_parametric_squat(
    params: Optional[ParametricSquatParams] = None,
    placement: Optional[Placement] = None,
) -> SquatTrajectory:
    """Procedurally animate a 120-frame squat with exact anatomical parameter mapping."""
    p = params or ParametricSquatParams()
    scale = float(np.clip(p.body_scale, 0.75, 1.35))
    flex_deg = float(np.clip(p.squat_depth_deg, 10.0, 135.0))
    flex_rad = np.radians(max(flex_deg, 5.0))

    shank_len = 0.43 * scale
    thigh_len = 0.45 * scale
    trunk_len = 0.50 * scale
    ankle_h = 0.08 * scale
    hip_hw = 0.095 * scale
    ankle_hw = 0.105 * scale

    # Convert target peak trunk_lean_deg into SquatParams.trunk_lean_ratio
    trunk_lean_ratio = float(np.clip(np.radians(p.trunk_lean_deg) / flex_rad, 0.05, 1.25))

    # Convert target knee_valgus_deg into medial knee displacement (m)
    # Approximate geometric relation: medial_m ~ (thigh*shank/(thigh+shank)) * tan(valgus)
    eff_len = 0.5 * (thigh_len + shank_len)
    valgus_m = float(eff_len * np.tan(np.radians(np.clip(p.knee_valgus_deg, -18.0, 38.0))))

    asym = float(np.clip(p.asymmetry_ratio, -1.0, 1.0))
    extras: Dict[str, float] = {
        "left_flex_scale": 1.0,
        "right_flex_scale": 1.0,
        "lateral_trunk_lean_deg": 0.0,
    }
    if asym > 0.05:
        # Left-dominant: right leg stiffer, trunk shifts slightly left
        extras["right_flex_scale"] = 1.0 - 0.25 * asym
        extras["lateral_trunk_lean_deg"] = 8.0 * asym
        v_r_scale = max(0.0, 1.0 - asym)
    elif asym < -0.05:
        # Right-dominant: left leg stiffer, trunk shifts slightly right
        extras["left_flex_scale"] = 1.0 - 0.25 * abs(asym)
        extras["lateral_trunk_lean_deg"] = 8.0 * asym
        v_r_scale = 1.0 + abs(asym) * 1.5
        if abs(valgus_m) < 0.005:
            valgus_m = 0.015 * abs(asym)
    else:
        v_r_scale = 1.0

    sq_params = SquatParams(
        max_knee_flexion_deg=flex_deg,
        valgus_m=valgus_m,
        valgus_right_scale=v_r_scale,
        shank_incline_ratio=0.45,
        trunk_lean_ratio=trunk_lean_ratio,
        shank_length=shank_len,
        thigh_length=thigh_len,
        trunk_length=trunk_len,
        ankle_height=ankle_h,
        hip_half_width=hip_hw,
        ankle_half_width=ankle_hw,
    )
    joints = synthetic_squat(sq_params, n_frames=p.n_frames)
    joints = _apply_asymmetry_and_lean(joints, sq_params, extras)

    # Infer descriptive class label from parameters
    if abs(asym) >= 0.35:
        cls_name = "asymmetry"
    elif p.knee_valgus_deg >= 10.0:
        cls_name = "valgus"
    elif p.trunk_lean_deg >= 45.0:
        cls_name = "forward_lean"
    elif flex_deg <= 80.0:
        cls_name = "shallow_depth"
    else:
        cls_name = "optimal"

    pl = placement or Placement(center_x=1.0, center_z=0.0, yaw_deg=0.0)
    return SquatTrajectory(
        joints_local=joints,
        placement=pl,
        class_name=cls_name,
        mode="parametric",
        subject_id="parametric",
        trial_id="parametric_live",
        source="parametric",
    )


class DatasetReplaySource:
    """Read-only loader for ``reference_squats.h5`` and ``data/synthetic/{val,test}/shard_*.h5``."""

    def __init__(self, data_root: str | Path = REPO_ROOT / "data") -> None:
        self.data_root = Path(data_root)
        self.ref_path = self.data_root / "processed" / "reference_squats.h5"
        self.synth_root = self.data_root / "synthetic"

    def available_synthetic_shards(self, split: str = "val", allow_train: bool = False) -> List[Path]:
        allowed = ("train", "val", "test") if allow_train else ("val", "test")
        if split not in allowed:
            raise ValueError(f"Replay split must be 'val' or 'test' to avoid train leakage, got {split!r}")
        split_dir = self.synth_root / split
        if not split_dir.exists():
            return []
        return sorted(split_dir.glob("shard_*.h5"))

    def load_synthetic_sample(
        self,
        class_name: str = "optimal",
        split: str = "val",
        sample_index: int = 0,
        shard_index: int = 0,
        allow_train: bool = False,
    ) -> SquatTrajectory:
        """Load one 120-frame squat from ``data/synthetic/{split}/shard_*.h5`` (read-only)."""
        canonical = resolve_class_name(class_name)
        if canonical not in DEFAULT_CLASSES:
            raise ValueError(f"Unknown class {class_name!r}; expected one of {DEFAULT_CLASSES}")
        target_label = DEFAULT_CLASSES.index(canonical)
        shards = self.available_synthetic_shards(split=split, allow_train=allow_train)
        if not shards:
            raise FileNotFoundError(f"No synthetic shards found in {self.synth_root / split}")
        shard_path = shards[shard_index % len(shards)]

        with h5py.File(shard_path, "r") as f:
            labels = f["label"][:]
            matches = np.where(labels == target_label)[0]
            if len(matches) == 0:
                idx = int(sample_index % len(labels))
            else:
                idx = int(matches[sample_index % len(matches)])

            joints_local = np.asarray(f["joints_local"][idx], dtype=np.float64)
            pl_arr = np.asarray(f["placement"][idx], dtype=np.float64)
            sid_raw = f["subject_id"][idx]
            tid_raw = f["trial_id"][idx]
            sid = sid_raw.decode("utf-8") if isinstance(sid_raw, bytes) else str(sid_raw)
            tid = tid_raw.decode("utf-8") if isinstance(tid_raw, bytes) else str(tid_raw)

        return SquatTrajectory(
            joints_local=joints_local,
            placement=Placement(float(pl_arr[0]), float(pl_arr[1]), float(pl_arr[2])),
            class_name=canonical,
            mode="replay",
            subject_id=sid,
            trial_id=tid,
            source=f"synthetic/{split}/{shard_path.name}",
        )

    def load_reference_sample(
        self,
        split: str = "val",
        sample_index: int = 0,
        optimal_only: bool = False,
        default_center_x: float = 1.0,
        allow_train: bool = False,
    ) -> SquatTrajectory:
        """Load one real harmonized squat from ``data/processed/reference_squats.h5`` (read-only)."""
        allowed = ("train", "val", "test") if allow_train else ("val", "test")
        if split not in allowed:
            raise ValueError(f"Replay split must be 'val' or 'test', got {split!r}")
        if not self.ref_path.exists():
            raise FileNotFoundError(f"Reference squats file not found: {self.ref_path}")

        with h5py.File(self.ref_path, "r") as f:
            grp = f[split]
            is_opt = np.asarray(grp["is_optimal"][:], dtype=bool)
            if optimal_only and np.any(is_opt):
                matches = np.where(is_opt)[0]
                idx = int(matches[sample_index % len(matches)])
            else:
                idx = int(sample_index % len(is_opt))

            joints_local = np.asarray(grp["joints_local"][idx], dtype=np.float64)
            lbl_raw = grp["label"][idx]
            sid_raw = grp["subject_id"][idx]
            tid_raw = grp["trial_id"][idx]
            src_raw = grp["source"][idx]

            lbl = lbl_raw.decode("utf-8") if isinstance(lbl_raw, bytes) else str(lbl_raw)
            sid = sid_raw.decode("utf-8") if isinstance(sid_raw, bytes) else str(sid_raw)
            tid = tid_raw.decode("utf-8") if isinstance(tid_raw, bytes) else str(tid_raw)
            src = src_raw.decode("utf-8") if isinstance(src_raw, bytes) else str(src_raw)

        return SquatTrajectory(
            joints_local=joints_local,
            placement=Placement(center_x=default_center_x, center_z=0.0, yaw_deg=0.0),
            class_name=lbl,
            mode="replay",
            subject_id=sid,
            trial_id=tid,
            source=f"reference_squats/{split}/{src}",
        )


class HumanRig:
    """Volumetric articulated 3D human body rig built from ``(T, 8, 3)`` world joints."""

    def __init__(self, limb_radii: Optional[Mapping[str, float]] = None) -> None:
        self.limb_radii: Dict[str, float] = dict(DEFAULT_LIMB_RADII)
        if limb_radii:
            self.limb_radii.update({k: float(v) for k, v in limb_radii.items()})

    @staticmethod
    def _visual_landmarks(joints_world: FloatArray) -> Dict[str, FloatArray]:
        """Compute head, neck, shoulders, and feet positions for volumetric 3D rendering."""
        j = as_joint_array(joints_world)
        fwd, lat, up = body_axes(j)
        trunk_vec = j[..., Joint.TRUNK, :] - j[..., Joint.PELVIS, :]
        trunk_len = np.linalg.norm(trunk_vec, axis=-1, keepdims=True)
        trunk_dir = trunk_vec / np.maximum(trunk_len, EPS)

        shoulder_hw = 0.19 * (trunk_len / 0.50)
        head_offset = 0.16 * (trunk_len / 0.50)
        neck = j[..., Joint.TRUNK, :] + 0.04 * trunk_dir
        head = neck + head_offset * up + 0.02 * fwd
        l_shoulder = j[..., Joint.TRUNK, :] + shoulder_hw * lat
        r_shoulder = j[..., Joint.TRUNK, :] - shoulder_hw * lat
        l_foot = j[..., Joint.L_ANKLE, :] + 0.14 * fwd - 0.05 * up
        r_foot = j[..., Joint.R_ANKLE, :] + 0.14 * fwd - 0.05 * up

        # Natural arm posture: hang at sides when standing, raise slightly forward during squat
        pelvis_y = j[..., Joint.PELVIS, 1]
        stand_y = np.max(pelvis_y, axis=-1, keepdims=True)
        squat_depth = np.clip((stand_y - pelvis_y) / 0.35, 0.0, 1.0)[..., None]
        arm_len_upper = 0.28 * (trunk_len / 0.50)
        arm_len_lower = 0.25 * (trunk_len / 0.50)

        l_arm_dir = (0.12 + 0.65 * squat_depth) * fwd + 0.18 * lat + (-0.95 + 0.45 * squat_depth) * up
        l_arm_dir = l_arm_dir / np.maximum(np.linalg.norm(l_arm_dir, axis=-1, keepdims=True), EPS)
        r_arm_dir = (0.12 + 0.65 * squat_depth) * fwd - 0.18 * lat + (-0.95 + 0.45 * squat_depth) * up
        r_arm_dir = r_arm_dir / np.maximum(np.linalg.norm(r_arm_dir, axis=-1, keepdims=True), EPS)

        l_elbow = l_shoulder + arm_len_upper * l_arm_dir
        r_elbow = r_shoulder + arm_len_upper * r_arm_dir

        l_fore_dir = (0.35 + 0.55 * squat_depth) * fwd + 0.06 * lat + (-0.85 + 0.65 * squat_depth) * up
        l_fore_dir = l_fore_dir / np.maximum(np.linalg.norm(l_fore_dir, axis=-1, keepdims=True), EPS)
        r_fore_dir = (0.35 + 0.55 * squat_depth) * fwd - 0.06 * lat + (-0.85 + 0.65 * squat_depth) * up
        r_fore_dir = r_fore_dir / np.maximum(np.linalg.norm(r_fore_dir, axis=-1, keepdims=True), EPS)

        l_hand = l_elbow + arm_len_lower * l_fore_dir
        r_hand = r_elbow + arm_len_lower * r_fore_dir

        return {
            "HEAD": head,
            "NECK": neck,
            "L_SHOULDER": l_shoulder,
            "R_SHOULDER": r_shoulder,
            "L_ELBOW": l_elbow,
            "R_ELBOW": r_elbow,
            "L_HAND": l_hand,
            "R_HAND": r_hand,
            "L_FOOT": l_foot,
            "R_FOOT": r_foot,
        }

    def capsules_for_frame(self, joints_world_frame: FloatArray) -> List[Dict[str, Any]]:
        """Return volumetric capsule primitives (sensor segments + visual torso/head/feet) for 1 frame."""
        j = as_joint_array(joints_world_frame)
        if j.ndim != 2 or j.shape != (NUM_JOINTS, 3):
            raise ValueError(f"Expected single frame (8, 3), got {j.shape}")

        capsules: List[Dict[str, Any]] = []
        # 5 sensor-active capsules (exact match to OpticalCorridor)
        for seg in SEGMENTS:
            capsules.append({
                "name": seg.name,
                "p0": j[int(seg.proximal)].tolist(),
                "p1": j[int(seg.distal)].tolist(),
                "radius": float(self.limb_radii[seg.name]),
                "sensor_active": True,
            })

        # Additional visual-only anatomical capsules for complete humanoid silhouette
        lm = self._visual_landmarks(j)
        capsules.extend([
            {
                "name": "PELVIS_BAR",
                "p0": j[int(Joint.L_HIP)].tolist(),
                "p1": j[int(Joint.R_HIP)].tolist(),
                "radius": 0.075,
                "sensor_active": False,
            },
            {
                "name": "SHOULDER_BAR",
                "p0": lm["L_SHOULDER"].tolist(),
                "p1": lm["R_SHOULDER"].tolist(),
                "radius": 0.065,
                "sensor_active": False,
            },
            {
                "name": "NECK",
                "p0": j[int(Joint.TRUNK)].tolist(),
                "p1": lm["NECK"].tolist(),
                "radius": 0.055,
                "sensor_active": False,
            },
            {
                "name": "L_FOOT",
                "p0": j[int(Joint.L_ANKLE)].tolist(),
                "p1": lm["L_FOOT"].tolist(),
                "radius": 0.045,
                "sensor_active": False,
            },
            {
                "name": "R_FOOT",
                "p0": j[int(Joint.R_ANKLE)].tolist(),
                "p1": lm["R_FOOT"].tolist(),
                "radius": 0.045,
                "sensor_active": False,
            },
        ])
        return capsules

    def to_animation_dict(
        self,
        joints_local: FloatArray,
        placement: Optional[Placement] = None,
    ) -> Dict[str, Any]:
        """Convert a ``(T, 8, 3)`` trajectory to world-space frames for 3D WebGL playback."""
        pl = placement or Placement(center_x=1.0, center_z=0.0, yaw_deg=0.0)
        jw = place_in_corridor(joints_local, pl)
        lm = self._visual_landmarks(jw)
        return {
            "n_frames": int(jw.shape[0]),
            "joint_names": list(JOINT_NAMES),
            "joints_world": np.round(jw, 4).tolist(),
            "head_world": np.round(lm["HEAD"], 4).tolist(),
            "neck_world": np.round(lm["NECK"], 4).tolist(),
            "l_shoulder_world": np.round(lm["L_SHOULDER"], 4).tolist(),
            "r_shoulder_world": np.round(lm["R_SHOULDER"], 4).tolist(),
            "l_elbow_world": np.round(lm["L_ELBOW"], 4).tolist(),
            "r_elbow_world": np.round(lm["R_ELBOW"], 4).tolist(),
            "l_hand_world": np.round(lm["L_HAND"], 4).tolist(),
            "r_hand_world": np.round(lm["R_HAND"], 4).tolist(),
            "l_foot_world": np.round(lm["L_FOOT"], 4).tolist(),
            "r_foot_world": np.round(lm["R_FOOT"], 4).tolist(),
            "segments": [
                {
                    "name": seg.name,
                    "proximal": int(seg.proximal),
                    "distal": int(seg.distal),
                    "radius": float(self.limb_radii[seg.name]),
                }
                for seg in SEGMENTS
            ],
        }


def export_smplx_pose_dict(
    joints_local: FloatArray,
    fps: float = 30.0,
) -> Dict[str, Any]:
    """Export 8-joint trajectory + anatomical angles in a SMPL-X/Blender-friendly dictionary."""
    j = as_joint_array(joints_local)
    ang = compute_joint_angles(j)
    return {
        "format": "kneerehab_smplx_bridge_v1",
        "fps": float(fps),
        "n_frames": int(j.shape[0]),
        "coordinate_system": {"up": "+Y", "forward": "+Z", "units": "meters"},
        "joint_names": list(JOINT_NAMES),
        "joints_local": np.round(j, 6).tolist(),
        "angles_deg": {k: np.round(v, 4).tolist() for k, v in ang.items()},
    }


def export_blender_rig_json(
    joints_local: FloatArray,
    out_path: str | Path,
    fps: float = 30.0,
) -> Path:
    """Write a Blender-importable JSON rig file for the 120-frame squat sequence."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = export_smplx_pose_dict(joints_local, fps=fps)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path
