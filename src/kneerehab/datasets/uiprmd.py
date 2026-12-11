"""UI-PRMD Deep Squat (m01) dataset loader and canonical 8-joint mapper.

Observed UI-PRMD schema (verified on ``Segmented Movements.zip`` &
``Incorrect Segmented Movements.zip``):
* **Vicon** (``Vicon/Positions/m01_sXX_eYY_positions[_inc].txt``):
  117 comma-separated floats per frame = 39 Plug-in Gait markers x 3 in **mm**,
  ``+Z`` up, ``+X`` forward, ``+Y`` patient left, ~100 Hz.
* **Kinect** (``Kinect/Positions/...`` & ``Kinect/Angles/...``):
  66 comma-separated floats per frame = 22 joints x 3. ``J00`` is global pelvis
  position in **cm** (``+Y`` up); ``J01..J21`` are parent-relative bone offsets in
  **cm** rotated via ``Angles`` (22 x 3 Euler deg in BVH ``ZXY`` order stored as
  ``(X, Y, Z)`` columns), ~30 Hz.
"""
from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from kneerehab.sensor_corridor import FloatArray, Joint, NUM_JOINTS

from .harmonize import HarmonizedTrial, canonicalize_local_skeleton, harmonize_trials

__all__ = [
    "UIPRMD_KINECT_PARENTS",
    "load_uiprmd_squats",
    "vicon_markers_to_canonical",
    "kinect_fk_to_canonical",
]

# UI-PRMD 22-joint Kinect/BVH hierarchy
UIPRMD_KINECT_PARENTS: Tuple[int, ...] = (
    -1,  # 0: Waist / Pelvis
    0, 1, 2, 3, 4,        # 1..5: Spine / Chest / Neck / Head / HeadTop
    2, 6, 7, 8,           # 6..9: Left Clavicle / Shoulder / Elbow / Wrist
    2, 10, 11, 12,        # 10..13: Right Clavicle / Shoulder / Elbow / Wrist
    0, 14, 15, 16,        # 14..17: Left Hip / Knee / Ankle / Foot
    0, 18, 19, 20,        # 18..21: Right Hip / Knee / Ankle / Foot
)

# UI-PRMD 39-marker Vicon Plug-in Gait indices
_VICON_LSHO = 9
_VICON_RSHO = 16
_VICON_LASI = 23
_VICON_RASI = 24
_VICON_LPSI = 25
_VICON_RPSI = 26
_VICON_LKNE = 28
_VICON_LANK = 30
_VICON_RKNE = 34
_VICON_RANK = 36

_TRIAL_RE = re.compile(
    r"^(m\d+)_(s\d+)_(e\d+)_positions(_inc)?\.txt$", re.IGNORECASE
)


def _parse_loadtxt(text: str) -> FloatArray:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty UI-PRMD data file")
    delim = "," if "," in lines[0] else None
    return np.loadtxt(lines, delimiter=delim, dtype=np.float64)


def vicon_markers_to_canonical(raw_mm: FloatArray) -> FloatArray:
    """Convert UI-PRMD Vicon ``(T, 39, 3)`` mm positions to local ``(T, 8, 3)`` metres."""
    arr = np.asarray(raw_mm, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 117:
        arr = arr.reshape(arr.shape[0], 39, 3)
    if arr.ndim != 3 or arr.shape[1:] != (39, 3):
        raise ValueError(f"expected (T, 39, 3) or (T, 117) Vicon array, got {arr.shape}")

    # Convert mm -> m and rotate (x_v, y_v, z_v) -> (y_v, z_v, x_v) [det = +1, +Y up, +Z fwd]
    m = arr * 1e-3
    m = np.stack([m[..., 1], m[..., 2], m[..., 0]], axis=-1)

    joints = np.empty((m.shape[0], NUM_JOINTS, 3), dtype=np.float64)
    joints[:, Joint.PELVIS] = 0.25 * (
        m[:, _VICON_LASI] + m[:, _VICON_RASI] + m[:, _VICON_LPSI] + m[:, _VICON_RPSI]
    )
    joints[:, Joint.L_HIP] = 0.5 * (m[:, _VICON_LASI] + m[:, _VICON_LPSI])
    joints[:, Joint.R_HIP] = 0.5 * (m[:, _VICON_RASI] + m[:, _VICON_RPSI])
    joints[:, Joint.L_KNEE] = m[:, _VICON_LKNE]
    joints[:, Joint.R_KNEE] = m[:, _VICON_RKNE]
    joints[:, Joint.L_ANKLE] = m[:, _VICON_LANK]
    joints[:, Joint.R_ANKLE] = m[:, _VICON_RANK]
    joints[:, Joint.TRUNK] = 0.5 * (m[:, _VICON_LSHO] + m[:, _VICON_RSHO])

    return canonicalize_local_skeleton(joints, floor_y=0.0)


def kinect_fk_to_canonical(pos_cm: FloatArray, ang_deg: FloatArray) -> FloatArray:
    """Reconstruct UI-PRMD Kinect 22-joint FK in metres and map to canonical ``(T, 8, 3)``."""
    kp = np.asarray(pos_cm, dtype=np.float64)
    ka = np.asarray(ang_deg, dtype=np.float64)
    if kp.ndim == 2 and kp.shape[1] == 66:
        kp = kp.reshape(kp.shape[0], 22, 3)
    if ka.ndim == 2 and ka.shape[1] == 66:
        ka = ka.reshape(ka.shape[0], 22, 3)
    if kp.shape != ka.shape or kp.ndim != 3 or kp.shape[1:] != (22, 3):
        raise ValueError(f"expected matching (T, 22, 3) Kinect arrays, got {kp.shape} and {ka.shape}")

    T = kp.shape[0]
    kp_m = kp * 0.01  # cm -> m

    # Vectorized FK over all T frames in BVH ZXY order stored as (X, Y, Z) columns
    pts = np.zeros((T, 22, 3), dtype=np.float64)
    rots = np.zeros((T, 22, 3, 3), dtype=np.float64)
    for j, parent in enumerate(UIPRMD_KINECT_PARENTS):
        eul_zxy = ka[:, j, [2, 0, 1]]
        r_loc = Rotation.from_euler("ZXY", eul_zxy, degrees=True).as_matrix()  # (T, 3, 3)
        if parent < 0:
            pts[:, j] = kp_m[:, j]
            rots[:, j] = r_loc
        else:
            rots[:, j] = rots[:, parent] @ r_loc
            pts[:, j] = pts[:, parent] + np.einsum("tij,tj->ti", rots[:, parent], kp_m[:, j])

    joints = np.empty((T, NUM_JOINTS, 3), dtype=np.float64)
    joints[:, Joint.PELVIS] = pts[:, 0]
    joints[:, Joint.TRUNK] = 0.5 * (pts[:, 6] + pts[:, 10])
    joints[:, Joint.L_HIP] = pts[:, 14]
    joints[:, Joint.L_KNEE] = pts[:, 15]
    joints[:, Joint.L_ANKLE] = pts[:, 16]
    joints[:, Joint.R_HIP] = pts[:, 18]
    joints[:, Joint.R_KNEE] = pts[:, 19]
    joints[:, Joint.R_ANKLE] = pts[:, 20]

    return canonicalize_local_skeleton(joints, floor_y=None, ankle_height_fallback=0.09)


def _iter_dir_entries(root: Path, src_dir_name: str, movement_id: str) -> Iterable[Tuple[str, str, Optional[str], bool]]:
    """Yield (rel_id, pos_text, ang_text_or_None, is_optimal) from extracted directories."""
    pos_files = sorted(root.rglob(f"{movement_id}_*_positions*.txt"))
    for pf in pos_files:
        parts_lower = [p.lower() for p in pf.parts]
        if src_dir_name.lower() not in parts_lower:
            continue
        is_inc = ("incorrect" in " ".join(parts_lower)) or pf.stem.endswith("_inc")
        pos_txt = pf.read_text(encoding="utf-8", errors="replace")
        ang_txt: Optional[str] = None
        if src_dir_name.lower() == "kinect":
            ang_name = pf.name.replace("_positions", "_angles")
            ang_path = pf.parent.parent / "Angles" / ang_name
            if not ang_path.exists():
                continue
            ang_txt = ang_path.read_text(encoding="utf-8", errors="replace")
        yield pf.name, pos_txt, ang_txt, (not is_inc)


def _iter_zip_entries(zip_path: Path, src_dir_name: str, movement_id: str) -> Iterable[Tuple[str, str, Optional[str], bool]]:
    """Yield (filename, pos_text, ang_text_or_None, is_optimal) from a UI-PRMD zip archive."""
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        pos_entries = sorted(
            n for n in names
            if f"/{src_dir_name}/Positions/{movement_id}_" in n and n.endswith(".txt")
        )
        for pn in pos_entries:
            fname = pn.rsplit("/", 1)[-1]
            is_inc = ("incorrect" in pn.lower()) or fname.endswith("_positions_inc.txt")
            pos_txt = z.read(pn).decode("utf-8", errors="replace")
            ang_txt: Optional[str] = None
            if src_dir_name.lower() == "kinect":
                an = pn.replace("/Positions/", "/Angles/").replace("_positions", "_angles")
                if an not in names:
                    continue
                ang_txt = z.read(an).decode("utf-8", errors="replace")
            yield fname, pos_txt, ang_txt, (not is_inc)


def load_uiprmd_squats(
    root: str | os.PathLike[str],
    movement_id: str = "m01",
    skeleton_source: str = "vicon",
    target_frames: Optional[int] = 120,
    target_fps: float = 30.0,
    n_phase: int = 100,
    zip_paths: Optional[Sequence[str | os.PathLike[str]]] = None,
    allow_missing: bool = True,
) -> List[HarmonizedTrial]:
    """Load and harmonise UI-PRMD deep-squat (``m01``) trials.

    Supports extracted directory trees (e.g. ``data/raw/UI-PRMD``) as well as direct
    ``.zip`` archives (``Segmented Movements.zip``, ``Incorrect Segmented Movements.zip``).
    """
    src = skeleton_source.strip().lower()
    if src not in {"vicon", "kinect"}:
        raise ValueError(f"skeleton_source must be 'vicon' or 'kinect', got {skeleton_source!r}")
    src_dir_name = "Vicon" if src == "vicon" else "Kinect"
    source_fps = 100.0 if src == "vicon" else 30.0

    entries: List[Tuple[str, str, Optional[str], bool]] = []
    if zip_paths:
        for zp in zip_paths:
            p = Path(zp)
            if p.exists():
                entries.extend(_iter_zip_entries(p, src_dir_name, movement_id))
    else:
        root_path = Path(root)
        if not root_path.exists():
            if allow_missing:
                return []
            raise FileNotFoundError(f"UI-PRMD root not found: {root_path}")
        if root_path.is_file() and root_path.suffix.lower() == ".zip":
            entries.extend(_iter_zip_entries(root_path, src_dir_name, movement_id))
        else:
            # Check for extracted files first, then any .zip files inside root_path
            entries.extend(_iter_dir_entries(root_path, src_dir_name, movement_id))
            if not entries:
                for zp in sorted(root_path.glob("*.zip")):
                    entries.extend(_iter_zip_entries(zp, src_dir_name, movement_id))

    trials: List[HarmonizedTrial] = []
    for fname, pos_txt, ang_txt, is_optimal in entries:
        m = _TRIAL_RE.match(fname)
        if not m:
            continue
        mov, subj, rep, inc_flag = m.groups()
        pos_arr = _parse_loadtxt(pos_txt)
        if src == "vicon":
            joints = vicon_markers_to_canonical(pos_arr)
        else:
            assert ang_txt is not None
            ang_arr = _parse_loadtxt(ang_txt)
            joints = kinect_fk_to_canonical(pos_arr, ang_arr)

        suffix = "_inc" if (inc_flag or not is_optimal) else ""
        trial_id = f"uiprmd_{src}_{mov}_{subj}_{rep}{suffix}"
        trials.append(
            HarmonizedTrial(
                joints_local=joints,
                subject_id=f"uiprmd:{subj}",
                trial_id=trial_id,
                source=f"uiprmd_{src}",
                label="optimal" if is_optimal else "incorrect",
                is_optimal=is_optimal,
                source_fps=source_fps,
                target_fps=target_fps,
                n_phase=n_phase,
                has_full_body=True,
                metadata={"movement_id": mov, "rep": rep, "filename": fname},
            )
        )

    if target_frames is not None and trials:
        trials = harmonize_trials(
            trials, target_frames=target_frames, target_fps=target_fps, n_phase=n_phase
        )
    return trials
