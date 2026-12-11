"""Trajectory, tempo, and corridor placement augmentations.

All corridor placement sampling and phase resampling delegate directly to
``kneerehab.sensor_corridor``.
"""
from __future__ import annotations

import numpy as np

from kneerehab.sensor_corridor import (
    CorridorConfig,
    FloatArray,
    Joint,
    Placement,
    as_joint_array,
    phase_axis,
    resample_to_phase,
    sample_placement,
)

from .error_modes import resolve_class_name

__all__ = [
    "sample_trial_placement",
    "tempo_warp_and_resample",
    "perturb_real_squat",
]


def sample_trial_placement(
    corridor_cfg: CorridorConfig,
    rng: np.random.Generator,
    x_m: float = 0.10,
    z_m: float = 0.10,
    yaw_deg: float = 10.0,
) -> Placement:
    """Delegate placement jitter directly to ``sensor_corridor.sample_placement``."""
    return sample_placement(
        corridor_cfg, rng, n=None, x_jitter=x_m, z_jitter=z_m, yaw_jitter_deg=yaw_deg
    )


def tempo_warp_and_resample(
    joints_local: FloatArray,
    rng: np.random.Generator,
    n_frames: int,
    max_skew: float = 0.20,
) -> FloatArray:
    """Apply a smooth monotonic tempo warp and resample to fixed ``n_frames``."""
    j = as_joint_array(joints_local, dtype=np.float64)
    T = j.shape[0]
    skew = float(rng.uniform(-max_skew, max_skew))
    if abs(skew) > 1e-4 and T >= 4:
        tau = phase_axis(T)
        u = np.clip(tau + (skew / (2.0 * np.pi)) * np.sin(2.0 * np.pi * tau), 0.0, 1.0)
        pos = u * (T - 1)
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, T - 1)
        w = (pos - i0)[:, None, None]
        j = j[i0] * (1.0 - w) + j[i1] * w
    return resample_to_phase(j, n_phase=n_frames, axis=0)


def perturb_real_squat(
    joints_local: FloatArray,
    cls_name: str,
    rng: np.random.Generator,
    n_frames: int = 120,
) -> FloatArray:
    """Inject kinematic error perturbations onto a real harmonised optimal squat."""
    canonical = resolve_class_name(cls_name)
    j = resample_to_phase(as_joint_array(joints_local, dtype=np.float64), n_phase=n_frames, axis=0)
    tau = phase_axis(n_frames)
    depth = 0.5 * (1.0 - np.cos(2.0 * np.pi * tau))

    if canonical == "optimal":
        return tempo_warp_and_resample(j, rng, n_frames=n_frames, max_skew=0.10)

    out = j.copy()
    stand = j[0:1]  # reference standing pose
    if canonical == "shallow_depth":
        scale = float(rng.uniform(0.38, 0.65))
        out = stand + scale * (j - stand)
    elif canonical == "valgus":
        shift_m = float(rng.uniform(0.040, 0.072))
        out[:, Joint.L_KNEE, 0] -= shift_m * depth
        out[:, Joint.R_KNEE, 0] += shift_m * float(rng.uniform(0.75, 1.25)) * depth
    elif canonical == "forward_lean":
        extra_deg = float(rng.uniform(18.0, 32.0))
        tv = out[:, Joint.TRUNK] - out[:, Joint.PELVIS]
        base_pitch = np.arctan2(tv[:, 2], np.maximum(tv[:, 1], 1e-4))
        max_total = np.radians(78.0)
        th = np.minimum(np.radians(extra_deg) * depth, np.maximum(max_total - base_pitch, 0.0))
        c, s = np.cos(th), np.sin(th)
        # Pitch forward (+Z in sagittal YZ plane) while keeping TRUNK.y > PELVIS.y
        out[:, Joint.TRUNK, 1] = out[:, Joint.PELVIS, 1] + tv[:, 1] * c - tv[:, 2] * s
        out[:, Joint.TRUNK, 2] = out[:, Joint.PELVIS, 2] + tv[:, 1] * s + tv[:, 2] * c
    elif canonical == "asymmetry":
        shift_m = float(rng.uniform(0.042, 0.070))
        if rng.integers(0, 2) == 0:
            out[:, Joint.L_KNEE, 0] -= shift_m * depth
            out[:, Joint.R_KNEE] = stand[:, Joint.R_KNEE] + 0.80 * (j[:, Joint.R_KNEE] - stand[:, Joint.R_KNEE])
        else:
            out[:, Joint.R_KNEE, 0] += shift_m * depth
            out[:, Joint.L_KNEE] = stand[:, Joint.L_KNEE] + 0.80 * (j[:, Joint.L_KNEE] - stand[:, Joint.L_KNEE])
        out[:, Joint.PELVIS] = 0.5 * (out[:, Joint.L_HIP] + out[:, Joint.R_HIP])
    else:
        raise ValueError(f"unknown squat error class: {cls_name!r}")

    return tempo_warp_and_resample(out, rng, n_frames=n_frames, max_skew=0.15)
