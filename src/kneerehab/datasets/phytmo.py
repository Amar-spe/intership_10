"""PHYTMO squat (SQT) optical rigid-body loader and repetition segmenter.

Observed PHYTMO schema (verified on ``PHYTMO.zip``):
* Optical squat takes live under ``optical interp/rigid_bodies/lower/{A..E}/*SQT*_interp.csv``
  (OptiTrack Motive CSV v1.23, ``Capture Frame Rate = 100.0``, ``Length Units = Meters``,
  ``Coordinate Space = Global``, ``+Y`` up, ``Rotation Type = Quaternion``).
* Only lower-limb rigid-body clusters are recorded (``shin``, ``thigh``, and usually
  ``shin2``, ``thigh2``; some subjects such as ``A06``/``A07``/``A08``/``D01``/``D03``
  have only a single tracked thigh/shin pair).
* Each take is ~30-80 s containing multiple squat repetitions plus initial/final standing
  or stepping transitions. This module parses the header dynamically, segments clean
  squat repetitions from knee flexion peaks, extracts the real measured thigh/shin
  angles (bilateral when both clusters exist), and reconstructs canonical ``(T, 8, 3)``
  metres skeletons (marking ``has_full_body=False`` in trial metadata).
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from kneerehab.sensor_corridor import EPS, FloatArray, Joint, NUM_JOINTS, SquatParams

from .harmonize import (
    HarmonizedTrial,
    canonicalize_local_skeleton,
    harmonize_trials,
    is_anatomically_valid_squat,
)

__all__ = [
    "load_phytmo_squats",
    "parse_optitrack_csv",
    "segment_phytmo_repetitions",
]

_UNIT_SCALE = {
    "meters": 1.0,
    "millimeters": 1e-3,
    "centimeters": 1e-2,
}
_SQT_NAME_RE = re.compile(r"^([A-E]\d{2})(SQT\d)_(\d+)(?:_interp)?\.csv$", re.IGNORECASE)


def _find_7z() -> Optional[str]:
    for cand in ("7z", "7za", r"C:\Program Files\7-Zip\7z.exe"):
        found = shutil.which(cand)
        if found:
            return found
        if os.path.exists(cand):
            return cand
    return None


def _read_zip_member(zip_path: Path, member: str) -> str:
    with zipfile.ZipFile(zip_path) as z:
        try:
            return z.read(member).decode("utf-8", errors="replace")
        except NotImplementedError:
            exe = _find_7z()
            if exe is None:
                raise RuntimeError(
                    f"{zip_path} uses an unsupported zip compression method (e.g. Deflate64) "
                    "and 7z was not found. Please extract PHYTMO.zip to data/raw/PHYTMO."
                )
            proc = subprocess.run(
                [exe, "e", "-so", str(zip_path), member],
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout


def parse_optitrack_csv(csv_text: str) -> Dict[str, object]:
    """Parse an OptiTrack Motive CSV (v1.23) dynamically from its 7-row header."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip()]
    if len(lines) < 8:
        raise ValueError("OptiTrack CSV has too few lines")

    meta_row = next(csv.reader([lines[0]]))
    meta = {meta_row[i].strip(): meta_row[i + 1].strip() for i in range(0, len(meta_row) - 1, 2)}
    fps = float(meta.get("Capture Frame Rate", meta.get("Export Frame Rate", 100.0)))
    unit_name = meta.get("Length Units", "Meters").strip().lower()
    scale = _UNIT_SCALE.get(unit_name, 1.0)

    # Locate the 'Frame,Time (Seconds),...' column-header row dynamically
    header_idx = None
    for idx in range(min(10, len(lines))):
        if lines[idx].startswith("Frame,"):
            header_idx = idx
            break
    if header_idx is None or header_idx < 4:
        raise ValueError("Could not locate OptiTrack Frame header row")

    types = next(csv.reader([lines[header_idx - 4]]))
    names = next(csv.reader([lines[header_idx - 3]]))
    props = next(csv.reader([lines[header_idx - 1]]))
    axes = next(csv.reader([lines[header_idx]]))

    col_map: Dict[Tuple[str, str], Dict[str, int]] = {}
    for i in range(min(len(types), len(names), len(props), len(axes))):
        if types[i].strip() == "Rigid Body":
            col_map.setdefault((names[i].strip(), props[i].strip()), {})[axes[i].strip()] = i

    data_rows = list(csv.reader(lines[header_idx + 1 :]))
    n_rows = len(data_rows)
    if n_rows == 0:
        raise ValueError("OptiTrack CSV contains zero data frames")

    bodies: Dict[str, Dict[str, FloatArray]] = {}
    available_rbs = sorted({rb for rb, _ in col_map})
    for rb in available_rbs:
        p_cols = col_map.get((rb, "Position"), {})
        r_cols = col_map.get((rb, "Rotation"), {})
        if not all(ax in p_cols for ax in ("X", "Y", "Z")):
            continue
        pos = np.full((n_rows, 3), np.nan, dtype=np.float64)
        rot = np.full((n_rows, 4), np.nan, dtype=np.float64)
        has_rot = all(ax in r_cols for ax in ("X", "Y", "Z", "W"))
        for t, row in enumerate(data_rows):
            if len(row) <= max(p_cols.values()):
                continue
            vals_p = [row[p_cols[a]] for a in ("X", "Y", "Z")]
            if all(v != "" for v in vals_p):
                pos[t] = [float(v) * scale for v in vals_p]
            if has_rot and len(row) > max(r_cols.values()):
                vals_r = [row[r_cols[a]] for a in ("X", "Y", "Z", "W")]
                if all(v != "" for v in vals_r):
                    rot[t] = [float(v) for v in vals_r]
        # Interpolate isolated missing frames if any
        for arr in (pos, rot):
            for c in range(arr.shape[1]):
                valid = np.isfinite(arr[:, c])
                if not np.all(valid) and np.any(valid):
                    idx_all = np.arange(n_rows)
                    arr[:, c] = np.interp(idx_all, idx_all[valid], arr[valid, c])
        if np.all(np.isfinite(pos)):
            bodies[rb] = {"pos": pos, "rot": rot}

    return {"fps": fps, "scale": scale, "bodies": bodies}


def _relative_knee_angles(
    thigh_pos: FloatArray,
    thigh_rot: FloatArray,
    shin_pos: FloatArray,
    shin_rot: FloatArray,
) -> Tuple[FloatArray, FloatArray, FloatArray, int]:
    """Compute knee flexion (deg), shank inclination (deg), and thigh-to-shin axis angles."""
    # Standing frames: upper 35% of thigh height AND shin near baseline height
    shin_med = float(np.median(shin_pos[:, 1]))
    stand_mask = (thigh_pos[:, 1] >= np.percentile(thigh_pos[:, 1], 65.0)) & (
        np.abs(shin_pos[:, 1] - shin_med) < 0.08
    )
    if not np.any(stand_mask):
        stand_mask = thigh_pos[:, 1] >= np.percentile(thigh_pos[:, 1], 75.0)
    idx0 = int(np.where(stand_mask)[0][0])

    r_thigh = Rotation.from_quat(thigh_rot)
    r_shin = Rotation.from_quat(shin_rot)
    rel = r_thigh.inv() * r_shin
    phi_deg = np.degrees((rel * rel[idx0].inv()).magnitude())

    # Sagittal tilt of thigh & shin segments relative to their standing orientations
    r_t_rel0 = r_thigh[idx0].inv() * r_thigh
    r_s_rel0 = r_shin[idx0].inv() * r_shin
    thigh_tilt_deg = np.degrees(r_t_rel0.magnitude())
    shin_tilt_deg = np.degrees(r_s_rel0.magnitude())
    return phi_deg, shin_tilt_deg, thigh_tilt_deg, idx0


def _reconstruct_skeleton_from_angles(
    phi_l: FloatArray,
    phi_r: FloatArray,
    alpha_l: FloatArray,
    alpha_r: FloatArray,
    shank_len: float,
    thigh_len: float,
    trunk_lean_ratio: float = 0.30,
) -> FloatArray:
    """Reconstruct canonical ``(T, 8, 3)`` squat skeleton from measured leg angles.

    Keeps the pelvis rigid (``L_HIP`` and ``R_HIP`` share sagittal/vertical ``(hz, hy)``
    with fixed lateral offset ``+-hip_half_width``) so L/R measurement differences never
    introduce spurious hip drift or yaw rotation, and enforces ``|alpha - phi| <= 75 deg``
    so the hip stays safely above the knees.
    """
    T = phi_l.shape[0]
    p = SquatParams(shank_length=shank_len, thigh_length=thigh_len)
    ay = p.ankle_height

    # Drive the rigid pelvis from the mean bilateral trajectory with physical shank incline
    phi_mean_deg = np.clip(0.5 * (phi_l + phi_r), 0.0, 122.0)
    alpha_mean_deg = np.clip(0.5 * (alpha_l + alpha_r), 0.0, 60.0)
    # Ensure thigh never dips past horizontal (phi - alpha <= 75 deg -> hy > ky + 0.10m)
    alpha_mean_deg = np.maximum(alpha_mean_deg, np.maximum(0.42 * phi_mean_deg, phi_mean_deg - 75.0))

    phi_m = np.radians(phi_mean_deg)
    alpha_m = np.radians(alpha_mean_deg)
    gamma_m = alpha_m - phi_m
    kz_m = shank_len * np.sin(alpha_m)
    ky_m = ay + shank_len * np.cos(alpha_m)
    hz = kz_m + thigh_len * np.sin(gamma_m)
    hy = ky_m + thigh_len * np.cos(gamma_m)

    # Preserve bilateral flexion asymmetry cleanly in knee depth/forward excursion
    al_eff = np.radians(np.clip(np.maximum(alpha_l, 0.42 * phi_l), 0.0, 60.0))
    ar_eff = np.radians(np.clip(np.maximum(alpha_r, 0.42 * phi_r), 0.0, 60.0))
    kz_l = shank_len * np.sin(al_eff)
    ky_l = np.minimum(ay + shank_len * np.cos(al_eff), hy - 0.05)
    kz_r = shank_len * np.sin(ar_eff)
    ky_r = np.minimum(ay + shank_len * np.cos(ar_eff), hy - 0.05)

    beta = trunk_lean_ratio * phi_m
    tz = hz + p.trunk_length * np.sin(beta)
    ty = hy + p.trunk_length * np.cos(beta)

    joints = np.zeros((T, NUM_JOINTS, 3), dtype=np.float64)
    joints[:, Joint.PELVIS] = np.stack([np.zeros(T), hy, hz], axis=-1)
    joints[:, Joint.TRUNK] = np.stack([np.zeros(T), ty, tz], axis=-1)

    joints[:, Joint.L_HIP] = np.stack([np.full(T, p.hip_half_width), hy, hz], axis=-1)
    joints[:, Joint.L_KNEE] = np.stack([np.full(T, p.hip_half_width), ky_l, kz_l], axis=-1)
    joints[:, Joint.L_ANKLE] = np.stack([np.full(T, p.ankle_half_width), np.full(T, ay), np.zeros(T)], axis=-1)

    joints[:, Joint.R_HIP] = np.stack([np.full(T, -p.hip_half_width), hy, hz], axis=-1)
    joints[:, Joint.R_KNEE] = np.stack([np.full(T, -p.hip_half_width), ky_r, kz_r], axis=-1)
    joints[:, Joint.R_ANKLE] = np.stack([np.full(T, -p.ankle_half_width), np.full(T, ay), np.zeros(T)], axis=-1)
    return canonicalize_local_skeleton(joints, floor_y=0.0)


def segment_phytmo_repetitions(
    parsed: Dict[str, object],
    subject_id: str,
    trial_prefix: str,
    variant: str,
    target_fps: float = 30.0,
    n_phase: int = 100,
) -> List[HarmonizedTrial]:
    """Segment individual squat repetitions from one PHYTMO rigid-body take."""
    fps = float(parsed["fps"])
    bodies: Dict[str, Dict[str, FloatArray]] = parsed["bodies"]  # type: ignore[assignment]

    has_leg1 = "thigh" in bodies and "shin" in bodies
    has_leg2 = "thigh2" in bodies and "shin2" in bodies
    if not has_leg1 and not has_leg2:
        return []

    if has_leg1:
        phi1, alpha1, _, idx0 = _relative_knee_angles(
            bodies["thigh"]["pos"], bodies["thigh"]["rot"],
            bodies["shin"]["pos"], bodies["shin"]["rot"],
        )
        shin1_pos = bodies["shin"]["pos"]
        thigh1_pos = bodies["thigh"]["pos"]
    else:
        phi1, alpha1, _, idx0 = _relative_knee_angles(
            bodies["thigh2"]["pos"], bodies["thigh2"]["rot"],
            bodies["shin2"]["pos"], bodies["shin2"]["rot"],
        )
        shin1_pos = bodies["shin2"]["pos"]
        thigh1_pos = bodies["thigh2"]["pos"]

    if has_leg1 and has_leg2:
        phi2, alpha2, _, _ = _relative_knee_angles(
            bodies["thigh2"]["pos"], bodies["thigh2"]["rot"],
            bodies["shin2"]["pos"], bodies["shin2"]["rot"],
        )
        shin2_pos = bodies["shin2"]["pos"]
    else:
        phi2, alpha2 = phi1.copy(), alpha1.copy()
        shin2_pos = shin1_pos

    # Smooth for robust peak/trough detection (0.15 s boxcar)
    win = max(int(round(0.15 * fps)), 3)
    phi_mean = 0.5 * (phi1 + phi2)
    phi_sm = uniform_filter1d(phi_mean, size=win)

    min_dist = max(int(round(0.8 * fps)), 10)
    peaks, _ = find_peaks(phi_sm, height=35.0, prominence=25.0, distance=min_dist)
    if len(peaks) == 0:
        return []

    # Determine left vs right leg geometrically when both legs exist:
    # At peak flexion of first valid peak, hip/thigh moves behind knee -> fwd = -(thigh - shin) horiz
    pk0 = int(peaks[0])
    dv = (thigh1_pos[pk0] - shin1_pos[pk0]) - (thigh1_pos[idx0] - shin1_pos[idx0])
    fwd_xz = np.array([-dv[0], 0.0, -dv[2]], dtype=np.float64)
    fn = float(np.linalg.norm(fwd_xz))
    leg2_is_left = True
    if has_leg1 and has_leg2 and fn > 0.02:
        fwd_u = fwd_xz / fn
        lat_left = np.cross(np.array([0.0, 1.0, 0.0]), fwd_u)
        leg2_is_left = float(np.dot(shin2_pos[idx0] - shin1_pos[idx0], lat_left)) >= 0.0

    phi_l, phi_r = (phi2, phi1) if leg2_is_left else (phi1, phi2)
    alpha_l, alpha_r = (alpha2, alpha1) if leg2_is_left else (alpha1, alpha2)

    # Estimate anthropometric lengths within physiological bounds from standing cluster spacing
    dy_stand = float(np.median(thigh1_pos[idx0, 1] - shin1_pos[idx0, 1]))
    shank_len = float(np.clip(0.43 if dy_stand <= 0.1 else max(dy_stand * 1.1, 0.36), 0.36, 0.50))
    thigh_len = float(np.clip(shank_len * 1.05, 0.38, 0.52))

    # Reject stepping/walking frames where shin lifts substantially above standing
    shin_y_base = float(np.median(shin1_pos[:, 1]))
    max_half = int(round(2.5 * fps))
    min_rep = max(int(round(0.5 * fps)), 15)

    trials: List[HarmonizedTrial] = []
    is_optimal = variant.upper() == "SQT0"
    for r_idx, pk in enumerate(peaks):
        lo_search = max(0, pk - max_half)
        hi_search = min(len(phi_sm), pk + max_half)
        left_seg = phi_sm[lo_search:pk]
        right_seg = phi_sm[pk:hi_search]
        if len(left_seg) < 5 or len(right_seg) < 5:
            continue
        start = lo_search + int(np.argmin(left_seg))
        end = pk + int(np.argmin(right_seg)) + 1
        if end - start < min_rep:
            continue
        # Reject segments with large shin lift or horizontal walking translation
        shin_seg = shin1_pos[start:end]
        if float(shin_seg[:, 1].max() - shin_y_base) > 0.15:
            continue
        horiz_disp = float(np.linalg.norm(shin_seg[-1, [0, 2]] - shin_seg[0, [0, 2]]))
        if horiz_disp > 0.35:
            continue

        # Constrain shank inclination and flexion cleanly to physiological squat range
        al = np.clip(alpha_l[start:end] - alpha_l[start], 0.0, 60.0)
        ar = np.clip(alpha_r[start:end] - alpha_r[start], 0.0, 60.0)
        pl = np.clip(phi_l[start:end], 0.0, 125.0)
        pr = np.clip(phi_r[start:end], 0.0, 125.0)
        joints = _reconstruct_skeleton_from_angles(pl, pr, al, ar, shank_len, thigh_len)
        if not is_anatomically_valid_squat(joints, min_peak_flex=35.0, max_standing_flex=30.0):
            continue

        trials.append(
            HarmonizedTrial(
                joints_local=joints,
                subject_id=f"phytmo:{subject_id}",
                trial_id=f"phytmo_{trial_prefix}_rep{r_idx:02d}",
                source="phytmo",
                label="optimal" if is_optimal else "sqt_variant",
                is_optimal=is_optimal,
                source_fps=fps,
                target_fps=target_fps,
                n_phase=n_phase,
                has_full_body=False,
                metadata={
                    "variant": variant,
                    "bilateral": bool(has_leg1 and has_leg2),
                    "frame_start": int(start),
                    "frame_end": int(end),
                },
            )
        )
    return trials


def load_phytmo_squats(
    root: str | os.PathLike[str],
    exercise: str = "SQT",
    target_frames: Optional[int] = 120,
    target_fps: float = 30.0,
    n_phase: int = 100,
    allow_missing: bool = True,
) -> List[HarmonizedTrial]:
    """Load and segment PHYTMO optical squat trials from a directory or ``PHYTMO.zip``."""
    ex_code = "SQT" if exercise.lower() in {"squat", "sqt"} else exercise.upper()
    root_path = Path(root)
    if not root_path.exists():
        if allow_missing:
            return []
        raise FileNotFoundError(f"PHYTMO root not found: {root_path}")

    items: List[Tuple[str, str]] = []  # (filename, csv_text)
    zip_target: Optional[Path] = None
    if root_path.is_file() and root_path.suffix.lower() == ".zip":
        zip_target = root_path
    else:
        csvs = sorted(root_path.rglob(f"*{ex_code}*_interp.csv"))
        if not csvs:
            csvs = sorted(
                p for p in root_path.rglob(f"*{ex_code}*.csv")
                if "rigid_bodies" in str(p).replace("\\", "/").lower()
            )
        if csvs:
            for p in csvs:
                items.append((p.name, p.read_text(encoding="utf-8", errors="replace")))
        else:
            zips = sorted(root_path.glob("*PHYTMO*.zip")) + sorted(root_path.glob("*.zip"))
            if zips:
                zip_target = zips[0]

    if zip_target is not None:
        with zipfile.ZipFile(zip_target) as z:
            members = sorted(
                n for n in z.namelist()
                if n.startswith("optical interp/rigid_bodies/lower/")
                and ex_code in n
                and n.endswith(".csv")
            )
            for m in members:
                items.append((m.rsplit("/", 1)[-1], _read_zip_member(zip_target, m)))

    trials: List[HarmonizedTrial] = []
    for fname, txt in items:
        m = _SQT_NAME_RE.match(fname)
        if not m:
            continue
        subj, variant, take_idx = m.groups()
        parsed = parse_optitrack_csv(txt)
        trials.extend(
            segment_phytmo_repetitions(
                parsed,
                subject_id=subj,
                trial_prefix=f"{subj}{variant}_{take_idx}",
                variant=variant,
                target_fps=target_fps,
                n_phase=n_phase,
            )
        )

    if target_frames is not None and trials:
        trials = harmonize_trials(
            trials, target_frames=target_frames, target_fps=target_fps, n_phase=n_phase
        )
    return trials
