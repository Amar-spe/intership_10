"""Squat error-mode definitions, subject anthropometry, and continuous correction targets.

All skeleton synthesis and kinematic calculations delegate directly to
``kneerehab.sensor_corridor`` (``SquatParams``, ``synthetic_squat``,
``compute_joint_angles``, ``compute_angular_difference_features``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from kneerehab.sensor_corridor import (
    EPS,
    FloatArray,
    Joint,
    SquatParams,
    as_joint_array,
    compute_angular_difference_features,
    compute_joint_angles,
    phase_axis,
    resample_to_phase,
    synthetic_squat,
)

__all__ = [
    "DEFAULT_CLASSES",
    "CLASS_ALIASES",
    "TARGET_NAMES",
    "SubjectAnthropometry",
    "resolve_class_name",
    "sample_subject_anthropometry",
    "sample_error_params",
    "generate_error_skeleton",
    "compute_continuous_targets",
]

DEFAULT_CLASSES: Tuple[str, ...] = (
    "optimal",
    "shallow_depth",
    "valgus",
    "forward_lean",
    "asymmetry",
)

CLASS_ALIASES: Dict[str, str] = {
    "shallow_flexion": "shallow_depth",
    "knee_valgus_asymmetry": "asymmetry",
    "trunk_lean_or_tempo_error": "forward_lean",
}

TARGET_NAMES: Tuple[str, ...] = (
    "peak_flexion_deg",
    "peak_flexion_error_deg",
    "flexion_correction_deg",
    "peak_valgus_deg",
    "valgus_correction_deg",
    "peak_trunk_lean_error_deg",
    "trunk_lean_correction_deg",
    "peak_flexion_asym_deg",
    "peak_valgus_asym_deg",
)


def resolve_class_name(name: str) -> str:
    """Resolve canonical class name or known alias."""
    key = name.strip().lower()
    return CLASS_ALIASES.get(key, key)


@dataclass(frozen=True)
class SubjectAnthropometry:
    """Subject-level body proportions held constant across a subject's repetitions."""

    subject_id: str
    shank_length: float
    thigh_length: float
    trunk_length: float
    ankle_height: float
    hip_half_width: float
    ankle_half_width: float
    base_trunk_lean_ratio: float
    base_shank_incline_ratio: float


def sample_subject_anthropometry(subject_id: str, rng: np.random.Generator) -> SubjectAnthropometry:
    """Sample realistic adult anthropometric proportions for one synthetic subject."""
    scale = float(rng.uniform(0.90, 1.12))
    hip_hw = float(rng.uniform(0.08, 0.11))
    return SubjectAnthropometry(
        subject_id=subject_id,
        shank_length=0.43 * scale * float(rng.uniform(0.96, 1.04)),
        thigh_length=0.45 * scale * float(rng.uniform(0.96, 1.04)),
        trunk_length=0.50 * scale * float(rng.uniform(0.95, 1.05)),
        ankle_height=float(rng.uniform(0.07, 0.095)),
        hip_half_width=hip_hw,
        ankle_half_width=hip_hw + float(rng.uniform(0.0, 0.03)),
        base_trunk_lean_ratio=float(rng.uniform(0.25, 0.34)),
        base_shank_incline_ratio=float(rng.uniform(0.41, 0.49)),
    )


def sample_error_params(
    cls_name: str,
    rng: np.random.Generator,
    anthro: SubjectAnthropometry,
) -> Tuple[SquatParams, Dict[str, float]]:
    """Sample ``SquatParams`` and trajectory perturbation knobs for a given error class."""
    canonical = resolve_class_name(cls_name)
    extras: Dict[str, float] = {
        "left_flex_scale": 1.0,
        "right_flex_scale": 1.0,
        "lateral_trunk_lean_deg": 0.0,
        "tempo_skew": 0.0,
    }

    if canonical == "optimal":
        params = SquatParams(
            max_knee_flexion_deg=float(rng.uniform(104.0, 120.0)),
            valgus_m=float(rng.uniform(-0.005, 0.008)),
            valgus_right_scale=float(rng.uniform(0.85, 1.15)),
            shank_incline_ratio=max(0.45, anthro.base_shank_incline_ratio + float(rng.uniform(-0.01, 0.03))),
            trunk_lean_ratio=anthro.base_trunk_lean_ratio + float(rng.uniform(-0.03, 0.03)),
            shank_length=anthro.shank_length,
            thigh_length=anthro.thigh_length,
            trunk_length=anthro.trunk_length,
            ankle_height=anthro.ankle_height,
            hip_half_width=anthro.hip_half_width,
            ankle_half_width=anthro.ankle_half_width,
        )
        extras["tempo_skew"] = float(rng.uniform(-0.08, 0.08))
    elif canonical == "shallow_depth":
        params = SquatParams(
            max_knee_flexion_deg=float(rng.uniform(42.0, 75.0)),
            valgus_m=float(rng.uniform(-0.005, 0.010)),
            valgus_right_scale=float(rng.uniform(0.85, 1.15)),
            shank_incline_ratio=max(0.44, anthro.base_shank_incline_ratio + float(rng.uniform(-0.02, 0.03))),
            trunk_lean_ratio=anthro.base_trunk_lean_ratio + float(rng.uniform(-0.03, 0.04)),
            shank_length=anthro.shank_length,
            thigh_length=anthro.thigh_length,
            trunk_length=anthro.trunk_length,
            ankle_height=anthro.ankle_height,
            hip_half_width=anthro.hip_half_width,
            ankle_half_width=anthro.ankle_half_width,
        )
        extras["tempo_skew"] = float(rng.uniform(-0.10, 0.10))
    elif canonical == "valgus":
        params = SquatParams(
            max_knee_flexion_deg=float(rng.uniform(95.0, 116.0)),
            valgus_m=float(rng.uniform(0.040, 0.072)),
            valgus_right_scale=float(rng.uniform(0.75, 1.25)),
            shank_incline_ratio=max(0.46, anthro.base_shank_incline_ratio + float(rng.uniform(-0.01, 0.03))),
            trunk_lean_ratio=anthro.base_trunk_lean_ratio + float(rng.uniform(-0.03, 0.04)),
            shank_length=anthro.shank_length,
            thigh_length=anthro.thigh_length,
            trunk_length=anthro.trunk_length,
            ankle_height=anthro.ankle_height,
            hip_half_width=anthro.hip_half_width,
            ankle_half_width=anthro.ankle_half_width,
        )
        extras["tempo_skew"] = float(rng.uniform(-0.08, 0.08))
    elif canonical == "forward_lean":
        params = SquatParams(
            max_knee_flexion_deg=float(rng.uniform(85.0, 110.0)),
            valgus_m=float(rng.uniform(-0.005, 0.012)),
            valgus_right_scale=float(rng.uniform(0.85, 1.15)),
            shank_incline_ratio=max(0.44, anthro.base_shank_incline_ratio + float(rng.uniform(-0.03, 0.02))),
            trunk_lean_ratio=float(rng.uniform(0.55, 0.72)),
            shank_length=anthro.shank_length,
            thigh_length=anthro.thigh_length,
            trunk_length=anthro.trunk_length,
            ankle_height=anthro.ankle_height,
            hip_half_width=anthro.hip_half_width,
            ankle_half_width=anthro.ankle_half_width,
        )
        extras["tempo_skew"] = float(rng.uniform(-0.20, 0.20))
    elif canonical == "asymmetry":
        # Unilateral medial knee collapse + optional L-R flexion/frontal trunk shift
        left_dominant = bool(rng.integers(0, 2))
        val_m = float(rng.uniform(0.042, 0.070))
        if left_dominant:
            v_r_scale = float(rng.uniform(-0.10, 0.20))
            l_scale, r_scale = 1.0, float(rng.uniform(0.75, 0.88))
            lat_lean = float(rng.uniform(4.0, 10.0))
        else:
            val_m = 0.002
            v_r_scale = float(rng.uniform(21.0, 35.0))
            l_scale, r_scale = float(rng.uniform(0.75, 0.88)), 1.0
            lat_lean = -float(rng.uniform(4.0, 10.0))
        params = SquatParams(
            max_knee_flexion_deg=float(rng.uniform(95.0, 115.0)),
            valgus_m=val_m,
            valgus_right_scale=v_r_scale,
            shank_incline_ratio=max(0.46, anthro.base_shank_incline_ratio + float(rng.uniform(-0.01, 0.03))),
            trunk_lean_ratio=anthro.base_trunk_lean_ratio + float(rng.uniform(-0.03, 0.04)),
            shank_length=anthro.shank_length,
            thigh_length=anthro.thigh_length,
            trunk_length=anthro.trunk_length,
            ankle_height=anthro.ankle_height,
            hip_half_width=anthro.hip_half_width,
            ankle_half_width=anthro.ankle_half_width,
        )
        extras["left_flex_scale"] = l_scale
        extras["right_flex_scale"] = r_scale
        extras["lateral_trunk_lean_deg"] = lat_lean
        extras["tempo_skew"] = float(rng.uniform(-0.12, 0.12))
    else:
        raise ValueError(f"unknown squat error class: {cls_name!r}")

    return params, extras


def _apply_asymmetry_and_lean(
    joints: FloatArray,
    params: SquatParams,
    extras: Mapping[str, float],
) -> FloatArray:
    """Apply smooth phase-modulated bilateral asymmetry or lateral trunk lean."""
    j = as_joint_array(joints, dtype=np.float64).copy()
    T = j.shape[0]
    tau = phase_axis(T)
    depth = 0.5 * (1.0 - np.cos(2.0 * np.pi * tau))  # smooth 0 -> 1 -> 0

    # Lateral trunk lean about pelvis
    lat_deg = float(extras.get("lateral_trunk_lean_deg", 0.0))
    if abs(lat_deg) > 1e-4:
        trunk_vec = j[:, Joint.TRUNK] - j[:, Joint.PELVIS]
        th = np.radians(lat_deg) * depth
        c, s = np.cos(th), np.sin(th)
        vx, vy, vz = trunk_vec[:, 0], trunk_vec[:, 1], trunk_vec[:, 2]
        # Rotation in XY frontal plane (tilt toward +X = patient left)
        j[:, Joint.TRUNK, 0] = j[:, Joint.PELVIS, 0] + vx * c + vy * s
        j[:, Joint.TRUNK, 1] = j[:, Joint.PELVIS, 1] - vx * s + vy * c
        j[:, Joint.TRUNK, 2] = j[:, Joint.PELVIS, 2] + vz

    # Unilateral leg flexion asymmetry (shift one side's hip/knee slightly upward at depth)
    for scale_key, hip_j, knee_j in (
        ("left_flex_scale", Joint.L_HIP, Joint.L_KNEE),
        ("right_flex_scale", Joint.R_HIP, Joint.R_KNEE),
    ):
        sc = float(extras.get(scale_key, 1.0))
        if abs(sc - 1.0) > 1e-4:
            # Blend toward standing pose on the stiffer side
            j0_h = j[0:1, hip_j]
            j0_k = j[0:1, knee_j]
            j[:, hip_j] = j0_h + sc * (j[:, hip_j] - j0_h)
            j[:, knee_j] = j0_k + sc * (j[:, knee_j] - j0_k)

    # Re-center pelvis midway between hips
    j[:, Joint.PELVIS] = 0.5 * (j[:, Joint.L_HIP] + j[:, Joint.R_HIP])
    return j


def generate_error_skeleton(
    cls_name: str,
    rng: np.random.Generator,
    anthro: Optional[SubjectAnthropometry] = None,
    n_frames: int = 120,
) -> FloatArray:
    """Synthesise one ``(n_frames, 8, 3)`` squat repetition for ``cls_name``."""
    if anthro is None:
        anthro = sample_subject_anthropometry("synth:default", rng)
    params, extras = sample_error_params(cls_name, rng, anthro)
    joints = synthetic_squat(params, n_frames=n_frames)
    joints = _apply_asymmetry_and_lean(joints, params, extras)

    # Apply smooth phase-domain tempo skew, then resample back to exact n_frames
    skew = float(extras.get("tempo_skew", 0.0))
    if abs(skew) > 1e-4:
        tau = phase_axis(n_frames)
        # Monotonic warp on [0, 1] (derivative >= 1 - 2*pi*|skew|/10 > 0 for |skew| <= 0.25)
        u = np.clip(tau + (skew / (2.0 * np.pi)) * np.sin(2.0 * np.pi * tau), 0.0, 1.0)
        pos = u * (n_frames - 1)
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, n_frames - 1)
        w = (pos - i0)[:, None, None]
        warped = joints[i0] * (1.0 - w) + joints[i1] * w
        joints = resample_to_phase(warped, n_phase=n_frames, axis=0)

    return joints


def compute_continuous_targets(
    joints_local: FloatArray,
    ideal_flexion_tau: FloatArray,
    ideal_trunk_tau: FloatArray,
    n_phase: int = 100,
    dt: float = 1.0 / 30.0,
) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """Compute continuous error/correction targets and angular-difference features.

    All angle & phase-error math comes strictly from ``kneerehab.sensor_corridor``.

    Returns:
      ``(targets, flexion_delta, flexion_err_tau)`` where:
        * ``targets`` has shape ``(9,)`` matching ``TARGET_NAMES``.
        * ``flexion_delta`` has shape ``(T,)`` (frame-to-frame angular velocity, deg/s).
        * ``flexion_err_tau`` has shape ``(n_phase,)``.
    """
    ang = compute_joint_angles(joints_local)
    flex_mean = ang["knee_flexion_mean"]
    trunk_sag = ang["trunk_lean_sagittal"]

    flex_feats = compute_angular_difference_features(
        flex_mean, theta_ideal=ideal_flexion_tau, n_phase=n_phase, dt=dt
    )
    trunk_feats = compute_angular_difference_features(
        trunk_sag, theta_ideal=ideal_trunk_tau, n_phase=n_phase, dt=dt
    )

    peak_flex = float(np.max(flex_mean))
    ideal_peak_flex = float(np.max(ideal_flexion_tau))
    peak_flex_err = peak_flex - ideal_peak_flex
    flex_corr = -peak_flex_err

    # Signed peak valgus across L and R (largest magnitude)
    vl, vr = ang["valgus_l"], ang["valgus_r"]
    idx_l = int(np.argmax(np.abs(vl)))
    idx_r = int(np.argmax(np.abs(vr)))
    peak_valgus = float(vl[idx_l] if abs(vl[idx_l]) >= abs(vr[idx_r]) else vr[idx_r])
    valgus_corr = -peak_valgus

    peak_trunk_err = float(np.max(trunk_sag) - np.max(ideal_trunk_tau))
    trunk_corr = -peak_trunk_err

    idx_fa = int(np.argmax(np.abs(ang["knee_flexion_asym"])))
    peak_flex_asym = float(ang["knee_flexion_asym"][idx_fa])
    idx_va = int(np.argmax(np.abs(ang["valgus_asym"])))
    peak_valgus_asym = float(ang["valgus_asym"][idx_va])

    targets = np.array(
        [
            peak_flex,
            peak_flex_err,
            flex_corr,
            peak_valgus,
            valgus_corr,
            peak_trunk_err,
            trunk_corr,
            peak_flex_asym,
            peak_valgus_asym,
        ],
        dtype=np.float32,
    )
    return (
        targets,
        flex_feats["delta"].astype(np.float32),
        flex_feats["err_tau"].astype(np.float32),
    )
