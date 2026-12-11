"""Batched synthetic dataset generation (Step 3; runs on CPUs / sharded workers).

All sensor output comes from ``OpticalCorridor.observe(...)`` and all angular/phase
features from ``compute_joint_angles`` / ``compute_angular_difference_features`` in
``kneerehab.sensor_corridor``. Uses ``spawn_rngs`` for per-worker RNG streams.
"""
from .augment import perturb_real_squat, sample_trial_placement, tempo_warp_and_resample
from .error_modes import (
    CLASS_ALIASES,
    DEFAULT_CLASSES,
    TARGET_NAMES,
    SubjectAnthropometry,
    compute_continuous_targets,
    generate_error_skeleton,
    resolve_class_name,
    sample_error_params,
    sample_subject_anthropometry,
)
from .generator import (
    ANGLE_CHANNEL_NAMES,
    SILHOUETTE_FEATURE_NAMES,
    ShardSpec,
    generate_synthetic_dataset,
)

__all__ = [
    "ANGLE_CHANNEL_NAMES",
    "CLASS_ALIASES",
    "DEFAULT_CLASSES",
    "SILHOUETTE_FEATURE_NAMES",
    "ShardSpec",
    "SubjectAnthropometry",
    "TARGET_NAMES",
    "compute_continuous_targets",
    "generate_error_skeleton",
    "generate_synthetic_dataset",
    "perturb_real_squat",
    "resolve_class_name",
    "sample_error_params",
    "sample_subject_anthropometry",
    "sample_trial_placement",
    "tempo_warp_and_resample",
]
