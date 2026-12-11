"""Reference dataset loading and harmonisation (UI-PRMD m01 & PHYTMO SQT).

Every loader returns skeleton arrays in the canonical ``(T, 8, 3)`` layout defined by
``kneerehab.sensor_corridor.Joint`` (SI metres, ``+Y`` up, patient facing ``+Z``, local
frame), resampled onto a uniform frame count via ``sensor_corridor.resample_to_phase``.
"""
from .harmonize import (
    HarmonizedTrial,
    SplitResult,
    assert_no_subject_leakage,
    canonicalize_local_skeleton,
    compute_reference_and_features,
    harmonize_trials,
    is_anatomically_valid_squat,
    resample_trial,
    split_by_subject,
)
from .phytmo import load_phytmo_squats, parse_optitrack_csv, segment_phytmo_repetitions
from .uiprmd import (
    UIPRMD_KINECT_PARENTS,
    kinect_fk_to_canonical,
    load_uiprmd_squats,
    vicon_markers_to_canonical,
)

__all__ = [
    "HarmonizedTrial",
    "SplitResult",
    "UIPRMD_KINECT_PARENTS",
    "assert_no_subject_leakage",
    "canonicalize_local_skeleton",
    "compute_reference_and_features",
    "harmonize_trials",
    "is_anatomically_valid_squat",
    "kinect_fk_to_canonical",
    "load_phytmo_squats",
    "load_uiprmd_squats",
    "parse_optitrack_csv",
    "resample_trial",
    "segment_phytmo_repetitions",
    "split_by_subject",
    "vicon_markers_to_canonical",
]
