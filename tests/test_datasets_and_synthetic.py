"""Unit and sanity tests for dataset harmonisation, loaders, and synthetic generation."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kneerehab import sensor_corridor as sc
from kneerehab.config import load_config
from kneerehab.datasets import (
    HarmonizedTrial,
    UIPRMD_KINECT_PARENTS,
    assert_no_subject_leakage,
    compute_reference_and_features,
    harmonize_trials,
    is_anatomically_valid_squat,
    kinect_fk_to_canonical,
    load_phytmo_squats,
    load_uiprmd_squats,
    parse_optitrack_csv,
    segment_phytmo_repetitions,
    split_by_subject,
    vicon_markers_to_canonical,
)
from kneerehab.synthetic import (
    DEFAULT_CLASSES,
    TARGET_NAMES,
    generate_error_skeleton,
    generate_synthetic_dataset,
    resolve_class_name,
    sample_subject_anthropometry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_uiprmd_vicon_fixture(n_frames: int = 80) -> np.ndarray:
    """Build a synthetic 39-marker Vicon trial in mm (+Z up, +X fwd, +Y left) from synthetic_squat."""
    sk = sc.synthetic_squat(sc.SquatParams(max_knee_flexion_deg=110.0), n_frames=n_frames)
    # Corridor local: (+X left, +Y up, +Z fwd) -> Vicon mm: (z*1000, x*1000, y*1000)
    def to_vicon_mm(p: np.ndarray) -> np.ndarray:
        return np.stack([p[..., 2], p[..., 0], p[..., 1]], axis=-1) * 1000.0

    v = np.zeros((n_frames, 39, 3), dtype=np.float64)
    pel = to_vicon_mm(sk[:, sc.Joint.PELVIS])
    l_hip = to_vicon_mm(sk[:, sc.Joint.L_HIP])
    r_hip = to_vicon_mm(sk[:, sc.Joint.R_HIP])
    sh = to_vicon_mm(sk[:, sc.Joint.TRUNK])
    # ASIS (+100 mm fwd in X) & PSIS (-100 mm back in X)
    v[:, 23] = l_hip + np.array([100.0, 0.0, 0.0])
    v[:, 24] = r_hip + np.array([100.0, 0.0, 0.0])
    v[:, 25] = l_hip + np.array([-100.0, 0.0, 0.0])
    v[:, 26] = r_hip + np.array([-100.0, 0.0, 0.0])
    v[:, 9] = sh + np.array([0.0, 180.0, 0.0])
    v[:, 16] = sh + np.array([0.0, -180.0, 0.0])
    v[:, 28] = to_vicon_mm(sk[:, sc.Joint.L_KNEE])
    v[:, 30] = to_vicon_mm(sk[:, sc.Joint.L_ANKLE])
    v[:, 34] = to_vicon_mm(sk[:, sc.Joint.R_KNEE])
    v[:, 36] = to_vicon_mm(sk[:, sc.Joint.R_ANKLE])
    # Fill remaining markers stably near pelvis so no zero-norms exist
    for idx in range(39):
        if np.all(v[:, idx] == 0.0):
            v[:, idx] = pel
    return v


def _make_uiprmd_kinect_fixture(n_frames: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic 22-joint Kinect Positions (cm) + Angles (deg) pair."""
    tau = sc.phase_axis(n_frames)
    flex = 100.0 * 0.5 * (1.0 - np.cos(2.0 * np.pi * tau))

    kp = np.zeros((n_frames, 22, 3), dtype=np.float64)
    kp[:, 0] = np.array([0.0, 90.0, -200.0])
    kp[:, 1] = np.array([0.0, 28.0, 0.0])
    kp[:, 2] = np.array([0.0, 20.0, 0.0])
    kp[:, 6] = np.array([10.0, 0.0, 0.0])
    kp[:, 10] = np.array([-10.0, 0.0, 0.0])
    kp[:, 14] = np.array([9.0, 0.0, 0.0])
    kp[:, 15] = np.array([0.0, -42.0, 0.0])
    kp[:, 16] = np.array([0.0, -40.0, 0.0])
    kp[:, 18] = np.array([-9.0, 0.0, 0.0])
    kp[:, 19] = np.array([0.0, -42.0, 0.0])
    kp[:, 20] = np.array([0.0, -40.0, 0.0])

    # Angles stored as (X, Y, Z) columns, applied in BVH ZXY order
    ka = np.zeros((n_frames, 22, 3), dtype=np.float64)
    ka[:, 14, 0] = -0.5 * flex   # hip flexion pitch about X
    ka[:, 15, 0] = flex          # knee flexion pitch about X
    ka[:, 18, 0] = -0.5 * flex
    ka[:, 19, 0] = flex
    # Lower pelvis smoothly as knees flex
    kp[:, 0, 1] = 90.0 - 40.0 * (flex / 100.0)
    return kp, ka


def _make_phytmo_csv_fixture(n_reps: int = 3, fps: float = 100.0, units: str = "Meters") -> str:
    """Synthesise an OptiTrack Motive v1.23 CSV with ``n_reps`` squat cycles."""
    scale = 1.0 if units == "Meters" else 1000.0
    n_frames = int((1.5 + n_reps * 2.0) * fps)
    t = np.arange(n_frames) / fps
    phi_deg = np.zeros(n_frames)
    for r in range(n_reps):
        t0 = 1.0 + r * 2.0
        mask = (t >= t0) & (t <= t0 + 1.5)
        tau = (t[mask] - t0) / 1.5
        phi_deg[mask] = 95.0 * 0.5 * (1.0 - np.cos(2.0 * np.pi * tau))

    alpha = 0.45 * np.radians(phi_deg)
    gamma = alpha - np.radians(phi_deg)
    # Quaternions rotating around +X (sagittal pitch)
    q_shin = Rotation.from_euler("X", alpha[:, None], degrees=False).as_quat()
    q_thigh = Rotation.from_euler("X", gamma[:, None], degrees=False).as_quat()

    p_shin1 = np.stack([np.full(n_frames, -0.1), np.full(n_frames, 0.25), np.sin(alpha) * 0.2], axis=-1) * scale
    p_thigh1 = np.stack([np.full(n_frames, -0.1), 0.65 - 0.1 * np.sin(np.radians(phi_deg)), -np.sin(gamma) * 0.2], axis=-1) * scale
    p_shin2 = p_shin1.copy()
    p_shin2[:, 0] += 0.2 * scale
    p_thigh2 = p_thigh1.copy()
    p_thigh2[:, 0] += 0.2 * scale

    header = [
        f"Format Version,1.23,Take Name,A01SQT0_1,Take Notes,,Capture Frame Rate,{fps:.6f},Export Frame Rate,{fps:.6f},Capture Start Time,2020-01-01,Total Frames in Take,{n_frames},Total Exported Frames,{n_frames},Rotation Type,Quaternion,Length Units,{units},Coordinate Space,Global",
        "",
        ",Type," + ",".join(["Rigid Body"] * 28),
        ",Name," + ",".join(["shin"] * 7 + ["thigh"] * 7 + ["shin2"] * 7 + ["thigh2"] * 7),
        ",ID," + ",".join(["ID1"] * 7 + ["ID2"] * 7 + ["ID3"] * 7 + ["ID4"] * 7),
        ",," + ",".join((["Rotation"] * 4 + ["Position"] * 3) * 4),
        "Frame,Time (Seconds)," + ",".join(["X", "Y", "Z", "W", "X", "Y", "Z"] * 4),
    ]
    rows = []
    for i in range(n_frames):
        vals = [str(i), f"{t[i]:.6f}"]
        for q, p in ((q_shin[i], p_shin1[i]), (q_thigh[i], p_thigh1[i]), (q_shin[i], p_shin2[i]), (q_thigh[i], p_thigh2[i])):
            vals.extend(f"{v:.6f}" for v in list(q) + list(p))
        rows.append(",".join(vals))
    return "\n".join(header + rows)


def test_uiprmd_vicon_and_kinect_harmonization(tmp_path: Path):
    v_mm = _make_uiprmd_vicon_fixture(80)
    v_canon = vicon_markers_to_canonical(v_mm)
    assert v_canon.shape == (80, 8, 3)
    assert np.all(np.isfinite(v_canon))
    ang_v = sc.compute_joint_angles(v_canon)
    assert 100.0 < ang_v["knee_flexion_mean"].max() < 120.0
    # Standing ankle height should be in metres (~0.08 m)
    assert 0.04 < v_canon[0, sc.Joint.L_ANKLE, 1] < 0.15

    kp, ka = _make_uiprmd_kinect_fixture(50)
    k_canon = kinect_fk_to_canonical(kp, ka)
    assert k_canon.shape == (50, 8, 3)
    assert np.all(np.isfinite(k_canon))
    ang_k = sc.compute_joint_angles(k_canon)
    assert ang_k["knee_flexion_mean"].max() > 85.0

    # Directory loading + resampling to uniform frame count
    vdir = tmp_path / "UI-PRMD" / "Segmented Movements" / "Vicon" / "Positions"
    vdir.mkdir(parents=True)
    np.savetxt(vdir / "m01_s01_e01_positions.txt", v_mm.reshape(80, 117), delimiter=",")
    trials = load_uiprmd_squats(tmp_path / "UI-PRMD", skeleton_source="vicon", target_frames=120)
    assert len(trials) == 1
    assert trials[0].joints_local.shape == (120, 8, 3)
    assert trials[0].subject_id == "uiprmd:s01"
    assert trials[0].is_optimal is True

    # Missing directory gracefully returns [] when allow_missing=True
    assert load_uiprmd_squats(tmp_path / "does_not_exist", allow_missing=True) == []


def test_phytmo_csv_parsing_and_segmentation(tmp_path: Path):
    csv_mm = _make_phytmo_csv_fixture(n_reps=3, fps=100.0, units="Millimeters")
    parsed = parse_optitrack_csv(csv_mm)
    assert parsed["fps"] == pytest.approx(100.0)
    assert parsed["scale"] == pytest.approx(1e-3)
    reps = segment_phytmo_repetitions(parsed, subject_id="A01", trial_prefix="A01SQT0_1", variant="SQT0")
    assert len(reps) == 3
    for rep in reps:
        assert np.all(np.isfinite(rep.joints_local))
        assert rep.subject_id == "phytmo:A01"
        assert rep.has_full_body is False
        pk = sc.compute_joint_angles(rep.joints_local)["knee_flexion_mean"].max()
        assert 85.0 < pk < 105.0

    # Directory loader resamples every rep to fixed 120 frames
    pdir = tmp_path / "PHYTMO" / "optical interp" / "rigid_bodies" / "lower" / "A"
    pdir.mkdir(parents=True)
    (pdir / "A01SQT0_1_interp.csv").write_text(csv_mm, encoding="utf-8")
    loaded = load_phytmo_squats(tmp_path / "PHYTMO", target_frames=120)
    assert len(loaded) == 3
    assert all(t.joints_local.shape == (120, 8, 3) for t in loaded)
    assert load_phytmo_squats(tmp_path / "missing_phytmo", allow_missing=True) == []


def test_subject_wise_split_prevents_leakage():
    trials = []
    for s_idx in range(10):
        sid = f"uiprmd:s{s_idx:02d}"
        for rep in range(3):
            sk = sc.synthetic_squat(sc.SquatParams(110.0 if rep < 2 else 60.0), n_frames=50 + 10 * rep)
            trials.append(
                HarmonizedTrial(
                    joints_local=sk,
                    subject_id=sid,
                    trial_id=f"{sid}_r{rep}",
                    source="uiprmd_vicon",
                    label="optimal" if rep < 2 else "incorrect",
                    is_optimal=(rep < 2),
                    source_fps=100.0,
                    target_fps=30.0,
                    n_phase=100,
                )
            )
    harm = harmonize_trials(trials, target_frames=120)
    assert all(t.joints_local.shape == (120, 8, 3) for t in harm)

    sp = split_by_subject(harm, val_split=0.2, test_split=0.2, seed=42)
    assert_no_subject_leakage(sp)
    assert set(sp.train_subjects).isdisjoint(sp.val_subjects)
    assert set(sp.train_subjects).isdisjoint(sp.test_subjects)
    assert set(sp.val_subjects).isdisjoint(sp.test_subjects)
    assert len(sp.train_subjects) + len(sp.val_subjects) + len(sp.test_subjects) == 10

    # Leakage assertion catches intentional overlap
    leaked = type(sp)(
        train=sp.train + sp.val[:1],
        val=sp.val,
        test=sp.test,
        train_subjects=sp.train_subjects,
        val_subjects=sp.val_subjects,
        test_subjects=sp.test_subjects,
    )
    with pytest.raises(AssertionError):
        assert_no_subject_leakage(leaked)

    ref = compute_reference_and_features(sp.train, sp.test, n_phase=100)
    assert ref["ideal_flexion_mean"].shape == (100,)
    assert len(ref["features"]) == len(sp.test)


def test_error_modes_kinematic_signatures():
    rng = sc.spawn_rngs(99, 1)[0]
    anthro = sample_subject_anthropometry("synth:s0000", rng)
    assert resolve_class_name("shallow_flexion") == "shallow_depth"
    assert resolve_class_name("knee_valgus_asymmetry") == "asymmetry"

    sk_opt = generate_error_skeleton("optimal", rng, anthro=anthro, n_frames=120)
    sk_sh = generate_error_skeleton("shallow_depth", rng, anthro=anthro, n_frames=120)
    sk_val = generate_error_skeleton("valgus", rng, anthro=anthro, n_frames=120)
    sk_lean = generate_error_skeleton("forward_lean", rng, anthro=anthro, n_frames=120)
    sk_asym = generate_error_skeleton("asymmetry", rng, anthro=anthro, n_frames=120)

    a_opt = sc.compute_joint_angles(sk_opt)
    a_sh = sc.compute_joint_angles(sk_sh)
    a_val = sc.compute_joint_angles(sk_val)
    a_lean = sc.compute_joint_angles(sk_lean)
    a_asym = sc.compute_joint_angles(sk_asym)

    assert a_sh["knee_flexion_mean"].max() < a_opt["knee_flexion_mean"].max() - 15.0
    assert max(np.abs(a_val["valgus_l"]).max(), np.abs(a_val["valgus_r"]).max()) > 5.0
    assert a_lean["trunk_lean_sagittal"].max() > a_opt["trunk_lean_sagittal"].max() + 12.0
    assert (
        np.abs(a_asym["valgus_asym"]).max() > 5.0
        or np.abs(a_asym["knee_flexion_asym"]).max() > 8.0
    )


def test_synthetic_generator_determinism_shapes_and_no_leakage(tmp_path: Path):
    cfg = load_config(str(REPO_ROOT / "configs" / "default.yaml"))
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    out_c = tmp_path / "run_c"

    man_a = generate_synthetic_dataset(cfg, out_dir=out_a, n_samples_per_class=10, n_workers=1, dry_run=True)
    man_b = generate_synthetic_dataset(cfg, out_dir=out_b, n_samples_per_class=10, n_workers=1, dry_run=True)

    cfg_diff = {**cfg, "seed": 9999, "corridor": {**cfg["corridor"], "seed": 9999}}
    man_c = generate_synthetic_dataset(cfg_diff, out_dir=out_c, n_samples_per_class=10, n_workers=1, dry_run=True)

    # Zero subject overlap across train / val / test in manifest
    s_tr = set(man_a["splits"]["train"]["subject_ids"])
    s_va = set(man_a["splits"]["val"]["subject_ids"])
    s_te = set(man_a["splits"]["test"]["subject_ids"])
    assert s_tr and s_va and s_te
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)

    # Check exact HDF5 shapes, no NaNs/Infs, balanced classes, and determinism
    cor = sc.OpticalCorridor(sc.CorridorConfig.from_dict(cfg["corridor"]))
    n_frames = cfg["synthetic"]["n_frames"]
    n_phase = cfg["exercise"]["n_phase"]

    for sp_name in ("train", "val", "test"):
        sh_a = man_a["splits"][sp_name]["shards"]
        sh_b = man_b["splits"][sp_name]["shards"]
        sh_c = man_c["splits"][sp_name]["shards"]
        assert len(sh_a) == len(sh_b) >= 1

        labels_all = []
        sids_all = set()
        for pa, pb, pc in zip(sh_a, sh_b, sh_c):
            with h5py.File(pa, "r") as fa, h5py.File(pb, "r") as fb, h5py.File(pc, "r") as fc:
                n = int(fa.attrs["n_samples"])
                assert fa["blocked"].shape == (n, n_frames, cor.n_rays)
                assert fa["grid"].shape == (n, n_frames, cor.cfg.n_rows, cor.cfg.n_cols)
                assert fa["silhouette"].shape == (n, n_frames, 7)
                assert fa["joints_local"].shape == (n, n_frames, 8, 3)
                assert fa["angles"].shape == (n, n_frames, 6)
                assert fa["flexion_delta"].shape == (n, n_frames)
                assert fa["flexion_err_tau"].shape == (n, n_phase)
                assert fa["label"].shape == (n,)
                assert fa["targets"].shape == (n, len(TARGET_NAMES))
                assert fa["placement"].shape == (n, 3)

                for ds in ("silhouette", "joints_local", "angles", "flexion_delta", "flexion_err_tau", "targets", "placement"):
                    assert np.all(np.isfinite(fa[ds][...])), f"non-finite {ds}"
                    assert np.array_equal(fa[ds][...], fb[ds][...]), f"non-deterministic {ds}"
                assert np.all(np.abs(fa["angles"][..., 2:4]) < 65.0), "valgus angle wrap detected"
                assert np.all(np.abs(fa["angles"][..., 4:6]) < 88.0), "trunk angle wrap detected"
                assert np.array_equal(fa["blocked"][...], fb["blocked"][...])
                assert not np.array_equal(fa["joints_local"][...], fc["joints_local"][...])

                labels_all.append(fa["label"][...])
                sids_all.update(s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in fa["subject_id"][...])

        counts = np.bincount(np.concatenate(labels_all), minlength=len(DEFAULT_CLASSES))
        assert np.all(counts == counts[0]) and counts[0] > 0
        assert sids_all == set(man_a["splits"][sp_name]["subject_ids"])

    # Verify clean optimal baseline and anatomical hygiene filter
    assert max(man_a["ideal_flexion_tau"]) > 100.0
    bad_sk = sc.synthetic_squat(sc.SquatParams(112.0, 0.0), 40)
    bad_sk[:, sc.Joint.PELVIS, 1] = bad_sk[:, sc.Joint.L_KNEE, 1] - 0.05
    assert not is_anatomically_valid_squat(bad_sk)


def test_cli_dry_run_smoke(tmp_path: Path):
    out_dir = tmp_path / "cli_synth"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "generate_dataset.py"),
            "--dry-run",
            "--skip-real",
            "--n-per-class",
            "6",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[synthetic] wrote shards" in proc.stdout
    man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["dry_run"] is True
    assert man["splits"]["train"]["n_samples"] > 0
