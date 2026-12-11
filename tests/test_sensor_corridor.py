"""pytest wrapper around the dataset-free self-test in sensor_corridor.py."""
import numpy as np

from kneerehab import sensor_corridor as sc


def test_self_test_passes():
    assert sc.run_self_test(verbose=False)


def test_batch_shapes():
    cor = sc.OpticalCorridor(sc.CorridorConfig())
    j = np.stack([sc.synthetic_squat(n_frames=20)] * 3)          # (B, T, J, 3)
    obs = cor.observe(j, noisy=False)
    assert obs.grid.shape == (3, 20, 16, 16)
    assert obs.blocked.shape == (3, 20, cor.n_rays)
    assert sc.compute_joint_angles(j)["knee_flexion_l"].shape == (3, 20)
