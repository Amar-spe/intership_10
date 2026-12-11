"""Reference skeleton harmonisation, canonical frame alignment, and leak-free splitting.

All angular and phase-resampling math is delegated directly to
``kneerehab.sensor_corridor``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from kneerehab.sensor_corridor import (
    EPS,
    FloatArray,
    Joint,
    NUM_JOINTS,
    as_joint_array,
    body_axes,
    build_ideal_reference,
    compute_angular_difference_features,
    compute_joint_angles,
    resample_to_phase,
    spawn_rngs,
)

__all__ = [
    "HarmonizedTrial",
    "SplitResult",
    "assert_no_subject_leakage",
    "canonicalize_local_skeleton",
    "compute_reference_and_features",
    "harmonize_trials",
    "is_anatomically_valid_squat",
    "resample_trial",
    "split_by_subject",
]


@dataclass
class HarmonizedTrial:
    """One squat repetition in the canonical corridor local frame.

    ``joints_local`` has shape ``(T, 8, 3)`` in SI metres, ``+Y`` up, floor near ``y=0``,
    patient centred horizontally at standing mid-ankle ``(x=0, z=0)`` and facing ``+Z``.
    """

    joints_local: FloatArray
    subject_id: str
    trial_id: str
    source: str
    label: str
    is_optimal: bool
    source_fps: float
    target_fps: float
    n_phase: int
    has_full_body: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.joints_local = as_joint_array(self.joints_local, dtype=np.float64)
        if self.joints_local.ndim != 3:
            raise ValueError(f"expected (T, {NUM_JOINTS}, 3), got {self.joints_local.shape}")
        if not np.all(np.isfinite(self.joints_local)):
            raise ValueError(f"non-finite joint coordinates in trial {self.trial_id}")


@dataclass
class SplitResult:
    """Subject-disjoint train / val / test partitions."""

    train: List[HarmonizedTrial]
    val: List[HarmonizedTrial]
    test: List[HarmonizedTrial]
    train_subjects: Tuple[str, ...]
    val_subjects: Tuple[str, ...]
    test_subjects: Tuple[str, ...]


def _standing_frame_mask(joints: FloatArray) -> NDArray[np.bool_]:
    """Identify upright standing frames (top 20% of pelvis height, at least first/last frame)."""
    pel_y = joints[:, Joint.PELVIS, 1]
    thr = np.percentile(pel_y, 80.0)
    mask = pel_y >= thr
    if not np.any(mask):
        mask[0] = True
    return mask


def canonicalize_local_skeleton(
    joints: FloatArray,
    floor_y: Optional[float] = None,
    ankle_height_fallback: float = 0.08,
) -> FloatArray:
    """Align a ``(T, 8, 3)`` metre-scale Y-up skeleton to the corridor local frame.

    * Rotates about ``+Y`` by the trial's standing yaw so ``body_axes`` forward faces ``+Z``
      and patient's left (``R_HIP -> L_HIP``) points along ``+X``.
    * Translates horizontally so standing mid-ankle sits at ``(x=0, z=0)``.
    * Shifts vertically by ``floor_y`` when given; otherwise preserves floor-referenced ``y``
      if standing ankle height is already plausible (``[0.03, 0.25] m``), or lifts/lowers
      so standing ankle sits at ``ankle_height_fallback``.
    """
    j = as_joint_array(joints, dtype=np.float64).copy()
    if j.ndim != 3:
        raise ValueError(f"expected (T, {NUM_JOINTS}, 3), got {j.shape}")
    if not np.all(np.isfinite(j)):
        raise ValueError("canonicalize_local_skeleton received NaN/Inf coordinates")

    stand = _standing_frame_mask(j)
    fwd, lat, _ = body_axes(j[stand])
    mean_fwd = fwd.mean(axis=0)
    mean_lat = lat.mean(axis=0)
    # Orthonormal horizontal basis: x_local = lat, z_local = fwd, y_local = +Y
    hx, hz = float(mean_lat[0]), float(mean_lat[2])
    norm_h = float(np.hypot(hx, hz))
    if norm_h < EPS:
        fx, fz = float(mean_fwd[0]), float(mean_fwd[2])
        fn = max(float(np.hypot(fx, fz)), EPS)
        fz /= fn
        fx /= fn
        # fwd = (fx, 0, fz), lat = fwd x up? No, lat x up = fwd => lat = up x fwd = (fz, 0, -fx)
        lx, lz = fz, -fx
    else:
        lx, lz = hx / norm_h, hz / norm_h
    # Since up = (0, 1, 0), fwd = lat x up = (-lz, 0, lx).
    fx, fz = -lz, lx

    # Rotate every frame into canonical local coordinates:
    # x_new = dot(p_xz, lat_xz), z_new = dot(p_xz, fwd_xz), y_new = y
    x = j[..., 0]
    y = j[..., 1]
    z = j[..., 2]
    x_rot = x * lx + z * lz
    z_rot = x * fx + z * fz
    j_rot = np.stack([x_rot, y, z_rot], axis=-1)

    # Center horizontally at standing mid-ankle
    mid_ank_stand = 0.5 * (
        j_rot[stand, Joint.L_ANKLE, :] + j_rot[stand, Joint.R_ANKLE, :]
    )
    cx = float(np.median(mid_ank_stand[:, 0]))
    cz = float(np.median(mid_ank_stand[:, 2]))
    j_rot[..., 0] -= cx
    j_rot[..., 2] -= cz

    # Floor alignment along +Y
    if floor_y is not None:
        j_rot[..., 1] -= float(floor_y)
    else:
        ank_y = float(np.median(mid_ank_stand[:, 1]))
        if ank_y < 0.03 or ank_y > 0.25:
            j_rot[..., 1] -= ank_y - ankle_height_fallback

    return j_rot


def is_anatomically_valid_squat(
    joints_local: FloatArray,
    min_peak_flex: float = 45.0,
    max_peak_flex: float = 135.0,
    max_standing_flex: float = 25.0,
    max_abs_valgus: float = 45.0,
    max_abs_trunk_sag: float = 85.0,
    min_hip_above_knee: float = 0.04,
    min_trunk_above_pelvis: float = 0.06,
) -> bool:
    """Return True if a ``(T, 8, 3)`` squat satisfies anatomical and orientation hygiene."""
    j = as_joint_array(joints_local, dtype=np.float64)
    if j.ndim != 3 or not np.all(np.isfinite(j)):
        return False

    # Upright trunk & hip above knee (prevents 2D frontal/sagittal +-180 deg wraps)
    if float((j[:, Joint.TRUNK, 1] - j[:, Joint.PELVIS, 1]).min()) < min_trunk_above_pelvis:
        return False
    mid_knee_y = 0.5 * (j[:, Joint.L_KNEE, 1] + j[:, Joint.R_KNEE, 1])
    if float((j[:, Joint.PELVIS, 1] - mid_knee_y).min()) < min_hip_above_knee:
        return False

    # Patient left hip must stay on +X relative to right hip (no flipped/drifted pelvis)
    lr_dx = j[:, Joint.L_HIP, 0] - j[:, Joint.R_HIP, 0]
    lr_dz = np.abs(j[:, Joint.L_HIP, 2] - j[:, Joint.R_HIP, 2])
    if float(lr_dx.min()) < 0.08 or float(lr_dz.max()) > 0.12:
        return False

    ang = compute_joint_angles(j)
    kf = ang["knee_flexion_mean"]
    if float(kf.max()) < min_peak_flex or float(kf.max()) > max_peak_flex:
        return False
    if float(min(kf[0], kf[-1])) > max_standing_flex:
        return False
    if float(np.abs(ang["valgus_l"]).max()) > max_abs_valgus:
        return False
    if float(np.abs(ang["valgus_r"]).max()) > max_abs_valgus:
        return False
    if float(np.abs(ang["trunk_lean_sagittal"]).max()) > max_abs_trunk_sag:
        return False
    return True


def resample_trial(joints: FloatArray, target_frames: int) -> FloatArray:
    """Resample ``(T, 8, 3)`` skeleton to fixed ``target_frames`` via ``sensor_corridor.resample_to_phase``."""
    if target_frames < 2:
        raise ValueError("target_frames must be >= 2")
    j = as_joint_array(joints, dtype=np.float64)
    return resample_to_phase(j, n_phase=target_frames, axis=0)


def harmonize_trials(
    trials: Sequence[HarmonizedTrial],
    target_frames: int = 120,
    target_fps: float = 30.0,
    n_phase: int = 100,
) -> List[HarmonizedTrial]:
    """Resample all trials onto a uniform frame count so duration cannot leak labels."""
    out: List[HarmonizedTrial] = []
    for tr in trials:
        res_j = resample_trial(tr.joints_local, target_frames)
        out.append(
            HarmonizedTrial(
                joints_local=res_j,
                subject_id=tr.subject_id,
                trial_id=tr.trial_id,
                source=tr.source,
                label=tr.label,
                is_optimal=tr.is_optimal,
                source_fps=tr.source_fps,
                target_fps=target_fps,
                n_phase=n_phase,
                has_full_body=tr.has_full_body,
                metadata={**tr.metadata, "orig_frames": int(tr.joints_local.shape[0])},
            )
        )
    return out


def assert_no_subject_leakage(split: SplitResult) -> None:
    """Verify strict subject disjointness across train, val, and test."""
    s_tr = {t.subject_id for t in split.train}
    s_va = {t.subject_id for t in split.val}
    s_te = {t.subject_id for t in split.test}
    if s_tr & s_va:
        raise AssertionError(f"subject leakage between train and val: {sorted(s_tr & s_va)}")
    if s_tr & s_te:
        raise AssertionError(f"subject leakage between train and test: {sorted(s_tr & s_te)}")
    if s_va & s_te:
        raise AssertionError(f"subject leakage between val and test: {sorted(s_va & s_te)}")


def _allocate_counts(n_subjects: int, val_split: float, test_split: float) -> Tuple[int, int, int]:
    if n_subjects == 0:
        return 0, 0, 0
    if n_subjects == 1:
        return 1, 0, 0
    if n_subjects == 2:
        return 1, (1 if val_split > 0 else 0), (0 if val_split > 0 else 1)
    n_val = int(round(n_subjects * val_split)) if val_split > 0 else 0
    n_test = int(round(n_subjects * test_split)) if test_split > 0 else 0
    if val_split > 0 and n_val == 0:
        n_val = 1
    if test_split > 0 and n_test == 0:
        n_test = 1
    while n_val + n_test >= n_subjects:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
    return n_subjects - n_val - n_test, n_val, n_test


def split_by_subject(
    trials: Sequence[HarmonizedTrial],
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 1234,
    stratify_by_source: bool = True,
) -> SplitResult:
    """Group trials by ``subject_id`` BEFORE splitting into train / val / test.

    Guarantees zero subject overlap across splits. When ``stratify_by_source`` is True,
    subjects from each dataset source are partitioned proportionally.
    """
    if not (0.0 <= val_split < 1.0 and 0.0 <= test_split < 1.0 and val_split + test_split < 1.0):
        raise ValueError(f"invalid split ratios val={val_split}, test={test_split}")

    by_subj: Dict[str, List[HarmonizedTrial]] = {}
    for tr in trials:
        by_subj.setdefault(tr.subject_id, []).append(tr)

    if not by_subj:
        return SplitResult([], [], [], (), (), ())

    # Group subjects by primary source if stratifying
    groups: Dict[str, List[str]] = {}
    for sid in sorted(by_subj):
        key = by_subj[sid][0].source if stratify_by_source else "all"
        groups.setdefault(key, []).append(sid)

    rng = spawn_rngs(seed, 1)[0]
    train_sids: List[str] = []
    val_sids: List[str] = []
    test_sids: List[str] = []

    for _, sids in sorted(groups.items()):
        perm = list(sids)
        rng.shuffle(perm)
        n_tr, n_va, n_te = _allocate_counts(len(perm), val_split, test_split)
        train_sids.extend(perm[:n_tr])
        val_sids.extend(perm[n_tr : n_tr + n_va])
        test_sids.extend(perm[n_tr + n_va : n_tr + n_va + n_te])

    train = [tr for sid in train_sids for tr in by_subj[sid]]
    val = [tr for sid in val_sids for tr in by_subj[sid]]
    test = [tr for sid in test_sids for tr in by_subj[sid]]

    res = SplitResult(
        train=train,
        val=val,
        test=test,
        train_subjects=tuple(sorted(train_sids)),
        val_subjects=tuple(sorted(val_sids)),
        test_subjects=tuple(sorted(test_sids)),
    )
    assert_no_subject_leakage(res)
    return res


def compute_reference_and_features(
    train_trials: Sequence[HarmonizedTrial],
    eval_trials: Optional[Sequence[HarmonizedTrial]] = None,
    n_phase: int = 100,
    dt: Optional[float] = None,
) -> Dict[str, Any]:
    """Build ideal reference strictly from training optimal trials, then compute angular features.

    Uses ``compute_joint_angles``, ``build_ideal_reference``, and
    ``compute_angular_difference_features`` from ``kneerehab.sensor_corridor``.
    """
    opt_train = [t for t in train_trials if t.is_optimal]
    if not opt_train:
        opt_train = list(train_trials)
    if not opt_train:
        raise ValueError("cannot build ideal reference from empty trial list")

    flex_series = [compute_joint_angles(t.joints_local)["knee_flexion_mean"] for t in opt_train]
    trunk_series = [compute_joint_angles(t.joints_local)["trunk_lean_sagittal"] for t in opt_train]
    ideal_flex_mean, ideal_flex_std = build_ideal_reference(flex_series, n_phase=n_phase)
    ideal_trunk_mean, ideal_trunk_std = build_ideal_reference(trunk_series, n_phase=n_phase)

    target_list = list(train_trials) if eval_trials is None else list(eval_trials)
    features: List[Dict[str, FloatArray]] = []
    for tr in target_list:
        ang = compute_joint_angles(tr.joints_local)
        dt_eff = dt if dt is not None else (1.0 / max(tr.target_fps, 1.0))
        f_feats = compute_angular_difference_features(
            ang["knee_flexion_mean"], theta_ideal=ideal_flex_mean, n_phase=n_phase, dt=dt_eff
        )
        t_feats = compute_angular_difference_features(
            ang["trunk_lean_sagittal"], theta_ideal=ideal_trunk_mean, n_phase=n_phase, dt=dt_eff
        )
        features.append(
            {
                "knee_flexion_mean": ang["knee_flexion_mean"],
                "valgus_l": ang["valgus_l"],
                "valgus_r": ang["valgus_r"],
                "valgus_asym": ang["valgus_asym"],
                "knee_flexion_asym": ang["knee_flexion_asym"],
                "trunk_lean_sagittal": ang["trunk_lean_sagittal"],
                "flexion_delta": f_feats["delta"],
                "flexion_theta_tau": f_feats["theta_tau"],
                "flexion_delta_tau": f_feats["delta_tau"],
                "flexion_err_tau": f_feats["err_tau"],
                "trunk_err_tau": t_feats["err_tau"],
                "tau": f_feats["tau"],
            }
        )

    return {
        "ideal_flexion_mean": ideal_flex_mean,
        "ideal_flexion_std": ideal_flex_std,
        "ideal_trunk_mean": ideal_trunk_mean,
        "ideal_trunk_std": ideal_trunk_std,
        "features": features,
    }
