"""Unit and integration tests for the 3D optical break-beam corridor simulation."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from kneerehab.simulation import (
    DatasetReplaySource,
    HumanRig,
    ModelInferenceBridge,
    ParametricSquatParams,
    SimulationStream,
    build_corridor_scene,
    compute_ground_truth_summary,
    export_blender_rig_json,
    generate_parametric_squat,
)


def test_corridor_scene_geometry():
    scene = build_corridor_scene()
    assert scene.n_rays == 556
    assert scene.n_primary == 256
    assert scene.n_diagonal == 300
    assert scene.cfg.corridor_width == pytest.approx(2.0)

    panels = scene.wall_panels()
    assert panels["wall_a"]["x"] == pytest.approx(0.0)
    assert panels["wall_b"]["x"] == pytest.approx(2.0)

    origins, ends, mask = scene.ray_segments(include_primary=True, include_diagonal=False)
    assert origins.shape == (256, 3)
    assert ends.shape == (256, 3)
    assert int(mask.sum()) == 256


def test_parametric_stream_shapes_and_physics():
    scene = build_corridor_scene()
    traj = generate_parametric_squat(
        ParametricSquatParams(squat_depth_deg=115.0, knee_valgus_deg=0.0, trunk_lean_deg=32.0),
        placement=scene.corridor.default_placement(),
    )
    stream = SimulationStream(scene, traj, noisy=False)

    assert stream.blocked.shape == (120, 556)
    assert stream.blocked.dtype == np.uint8
    assert stream.grid.shape == (120, 16, 16)
    assert stream.grid.dtype == np.uint8
    assert stream.silhouette.shape == (120, 7)
    assert stream.silhouette.dtype == np.float32

    assert set(np.unique(stream.blocked).tolist()).issubset({0, 1})
    assert set(np.unique(stream.grid).tolist()).issubset({0, 1})
    assert np.all(np.isfinite(stream.silhouette))

    # Standing (t=0) vs deep-squat (t=60) must be distinct & physically consistent
    standing_y_top = float(stream.silhouette[0, 3])
    squat_y_top = float(stream.silhouette[60, 3])
    assert standing_y_top > squat_y_top + 0.25
    assert not np.array_equal(stream.blocked[0], stream.blocked[60])

    # Iterator yields 120 frames
    frames = list(stream)
    assert len(frames) == 120
    assert frames[0].t == 0 and frames[-1].t == 119


def test_dataset_replay_val_test_only_and_read_only():
    scene = build_corridor_scene()
    replay = DatasetReplaySource()

    with pytest.raises(ValueError, match="val.*test"):
        replay.load_synthetic_sample(class_name="optimal", split="train")

    traj_syn = replay.load_synthetic_sample(class_name="valgus", split="val", sample_index=0)
    stream_syn = SimulationStream(scene, traj_syn, noisy=False)
    assert stream_syn.blocked.shape == (120, 556)
    assert stream_syn.grid.shape == (120, 16, 16)
    assert stream_syn.silhouette.shape == (120, 7)

    traj_ref = replay.load_reference_sample(split="test", sample_index=0)
    stream_ref = SimulationStream(scene, traj_ref, noisy=False)
    assert stream_ref.blocked.shape == (120, 556)
    assert np.all(np.isfinite(stream_ref.silhouette))


def test_beam_ablation_and_exporters(tmp_path: Path):
    scene = build_corridor_scene()
    traj = generate_parametric_squat(ParametricSquatParams(squat_depth_deg=110.0))

    beam_mask = np.zeros(scene.n_rays, dtype=bool)
    beam_mask[::2] = True  # 50% ablation (278 beams)
    stream = SimulationStream(scene, traj, beam_mask=beam_mask, noisy=False)

    # Disabled beams must remain 0
    assert np.all(stream.blocked[:, ~beam_mask] == 0)

    h5_path = stream.export_h5(tmp_path / "packet.h5")
    with h5py.File(h5_path, "r") as f:
        assert f["blocked"].shape == (120, 556)
        assert f["grid"].shape == (120, 16, 16)
        assert f["silhouette"].shape == (120, 7)
        assert int(f.attrs["active_beams"]) == 278

    json_path = stream.export_json(tmp_path / "packet.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["active_beams"] == 278
    assert len(data["blocked"]) == 120

    rig_path = export_blender_rig_json(traj.joints_local, tmp_path / "rig.json")
    assert rig_path.exists()

    rig = HumanRig(scene.cfg.limb_radii)
    anim = rig.to_animation_dict(traj.joints_local, traj.placement)
    assert anim["n_frames"] == 120
    assert len(anim["segments"]) == 5


def test_markerless_model_bridge_and_ground_truth():
    scene = build_corridor_scene()
    traj = generate_parametric_squat(ParametricSquatParams(squat_depth_deg=60.0))
    stream = SimulationStream(scene, traj, noisy=False)

    bridge = ModelInferenceBridge(checkpoint_path="runs/nonexistent.pt")
    pred = bridge.predict(stream.to_sensor_tensors())
    assert pred["model_loaded"] is False
    assert pred["predicted_class"] is None

    gt = compute_ground_truth_summary(traj)
    assert len(gt["targets"]) == 9
    assert gt["targets"]["peak_flexion_deg"] == pytest.approx(60.0, abs=3.0)
