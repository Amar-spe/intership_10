"""Interactive two-wall optical break-beam corridor simulation and live AI bridge.

Contract: every frame is passed through ``kneerehab.sensor_corridor.OpticalCorridor.observe``
so the 3D simulation produces exact dataset-schema sensor tensors without ever leaking
ground-truth skeleton joints into the markerless ML model.
"""
from .corridor_scene import CorridorScene, RoomBounds, build_corridor_scene
from .human_rig import (
    DatasetReplaySource,
    HumanRig,
    ParametricSquatParams,
    SquatTrajectory,
    export_blender_rig_json,
    export_smplx_pose_dict,
    generate_parametric_squat,
)
from .stream_bridge import (
    ModelInferenceBridge,
    SimulationStream,
    StreamFrame,
    compute_ground_truth_summary,
)

__all__ = [
    "CorridorScene",
    "RoomBounds",
    "build_corridor_scene",
    "DatasetReplaySource",
    "HumanRig",
    "ParametricSquatParams",
    "SquatTrajectory",
    "generate_parametric_squat",
    "export_smplx_pose_dict",
    "export_blender_rig_json",
    "StreamFrame",
    "SimulationStream",
    "ModelInferenceBridge",
    "compute_ground_truth_summary",
]
