"""Batched, deterministic, subject-disjoint synthetic dataset generator (HDF5 shards).

All optical ray occlusion comes from ``OpticalCorridor.observe(...)`` and all
angular/phase features come from ``kneerehab.sensor_corridor``.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from kneerehab.datasets.harmonize import (
    HarmonizedTrial,
    SplitResult,
    is_anatomically_valid_squat,
    split_by_subject,
)
from kneerehab.sensor_corridor import (
    CorridorConfig,
    FloatArray,
    OpticalCorridor,
    Placement,
    build_ideal_reference,
    compute_joint_angles,
    spawn_rngs,
)

from .augment import perturb_real_squat, sample_trial_placement
from .error_modes import (
    DEFAULT_CLASSES,
    TARGET_NAMES,
    SubjectAnthropometry,
    compute_continuous_targets,
    generate_error_skeleton,
    resolve_class_name,
    sample_subject_anthropometry,
)

__all__ = [
    "SILHOUETTE_FEATURE_NAMES",
    "ANGLE_CHANNEL_NAMES",
    "ShardSpec",
    "generate_synthetic_dataset",
]

SILHOUETTE_FEATURE_NAMES: Tuple[str, ...] = (
    "blocked_count",
    "centroid_y",
    "centroid_z",
    "y_top",
    "y_bottom",
    "z_min",
    "z_max",
)

ANGLE_CHANNEL_NAMES: Tuple[str, ...] = (
    "knee_flexion_l",
    "knee_flexion_r",
    "valgus_l",
    "valgus_r",
    "trunk_lean_sagittal",
    "trunk_lean_frontal",
)


@dataclass(frozen=True)
class ShardSpec:
    """Self-contained specification for generating one HDF5 shard deterministically."""

    split: str
    shard_idx: int
    out_path: str
    seed: int
    corridor_cfg_dict: Dict[str, Any]
    classes: Tuple[str, ...]
    sample_class_indices: Tuple[int, ...]
    sample_subject_ids: Tuple[str, ...]
    sample_trial_ids: Tuple[str, ...]
    anthropometries: Dict[str, SubjectAnthropometry]
    n_frames: int
    n_phase: int
    fps: float
    placement_jitter: Dict[str, float]
    ideal_flexion_tau: List[float]
    ideal_trunk_tau: List[float]
    real_base_skeletons: Optional[List[FloatArray]] = None
    real_blend_prob: float = 0.0


def _process_shard(spec: ShardSpec) -> Dict[str, Any]:
    """Generate one shard's skeletons, optical observations, features, and write HDF5."""
    n = len(spec.sample_class_indices)
    T = spec.n_frames
    cfg = CorridorConfig.from_dict(spec.corridor_cfg_dict)
    corridor = OpticalCorridor(cfg)
    rng_skel, rng_place, rng_obs = spawn_rngs(spec.seed, 3)

    joints_local = np.empty((n, T, 8, 3), dtype=np.float64)
    cx = np.empty(n, dtype=np.float64)
    cz = np.empty(n, dtype=np.float64)
    yaw = np.empty(n, dtype=np.float64)

    has_real = bool(spec.real_base_skeletons) and spec.real_blend_prob > 0.0
    for i in range(n):
        cls_name = spec.classes[spec.sample_class_indices[i]]
        sid = spec.sample_subject_ids[i]
        if has_real and float(rng_skel.random()) < spec.real_blend_prob:
            base = spec.real_base_skeletons[int(rng_skel.integers(0, len(spec.real_base_skeletons)))]  # type: ignore[index]
            joints_local[i] = perturb_real_squat(base, cls_name, rng_skel, n_frames=T)
        else:
            anthro = spec.anthropometries[sid]
            joints_local[i] = generate_error_skeleton(cls_name, rng_skel, anthro=anthro, n_frames=T)

        pl = sample_trial_placement(
            cfg,
            rng_place,
            x_m=float(spec.placement_jitter.get("x_m", 0.10)),
            z_m=float(spec.placement_jitter.get("z_m", 0.10)),
            yaw_deg=float(spec.placement_jitter.get("yaw_deg", 10.0)),
        )
        cx[i] = float(pl.center_x)
        cz[i] = float(pl.center_z)
        yaw[i] = float(pl.yaw_deg)

    # Sub-batch corridor.observe to bound peak RayHits memory (penetration/first_segment)
    # when R is large with diagonal beams.
    obs_batch = 128
    blocked_u8 = np.empty((n, T, corridor.n_rays), dtype=np.uint8)
    grid_u8 = np.empty((n, T, cfg.n_rows, cfg.n_cols), dtype=np.uint8)
    sil_arr = np.empty((n, T, len(SILHOUETTE_FEATURE_NAMES)), dtype=np.float32)
    for b0 in range(0, n, obs_batch):
        b1 = min(b0 + obs_batch, n)
        pl_b = Placement(center_x=cx[b0:b1], center_z=cz[b0:b1], yaw_deg=yaw[b0:b1])
        obs_b = corridor.observe(
            joints_local[b0:b1], placement=pl_b, rng=rng_obs, keep_per_segment=False
        )
        blocked_u8[b0:b1] = obs_b.blocked.astype(np.uint8)
        grid_u8[b0:b1] = obs_b.grid.astype(np.uint8)
        sf_b = corridor.silhouette_features(obs_b.grid)
        sil_arr[b0:b1] = np.stack([sf_b[k] for k in SILHOUETTE_FEATURE_NAMES], axis=-1).astype(np.float32)

    ang = compute_joint_angles(joints_local)
    ang_arr = np.stack([ang[k] for k in ANGLE_CHANNEL_NAMES], axis=-1).astype(np.float32)

    ideal_flex = np.asarray(spec.ideal_flexion_tau, dtype=np.float64)
    ideal_trunk = np.asarray(spec.ideal_trunk_tau, dtype=np.float64)
    dt = 1.0 / max(spec.fps, 1.0)

    targets = np.empty((n, len(TARGET_NAMES)), dtype=np.float32)
    flex_delta = np.empty((n, T), dtype=np.float32)
    flex_err_tau = np.empty((n, spec.n_phase), dtype=np.float32)
    for i in range(n):
        t_i, d_i, e_i = compute_continuous_targets(
            joints_local[i], ideal_flex, ideal_trunk, n_phase=spec.n_phase, dt=dt
        )
        targets[i] = t_i
        flex_delta[i] = d_i
        flex_err_tau[i] = e_i

    labels = np.asarray(spec.sample_class_indices, dtype=np.int64)
    pl_arr = np.stack([cx, cz, yaw], axis=-1).astype(np.float32)
    joints_f32 = joints_local.astype(np.float32)

    for arr_name, arr in (
        ("joints_local", joints_f32),
        ("silhouette", sil_arr),
        ("angles", ang_arr),
        ("targets", targets),
        ("flexion_delta", flex_delta),
        ("flexion_err_tau", flex_err_tau),
        ("placement", pl_arr),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in {arr_name} for shard {spec.out_path}")

    out_path = Path(spec.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(out_path, "w") as f:
        f.create_dataset("blocked", data=blocked_u8, compression="gzip", compression_opts=1)
        f.create_dataset("grid", data=grid_u8, compression="gzip", compression_opts=1)
        f.create_dataset("silhouette", data=sil_arr, compression="gzip", compression_opts=1)
        f.create_dataset("joints_local", data=joints_f32, compression="gzip", compression_opts=1)
        f.create_dataset("angles", data=ang_arr, compression="gzip", compression_opts=1)
        f.create_dataset("flexion_delta", data=flex_delta, compression="gzip", compression_opts=1)
        f.create_dataset("flexion_err_tau", data=flex_err_tau, compression="gzip", compression_opts=1)
        f.create_dataset("label", data=labels)
        f.create_dataset("targets", data=targets)
        f.create_dataset("placement", data=pl_arr)
        f.create_dataset("subject_id", data=np.asarray(spec.sample_subject_ids, dtype=object), dtype=str_dt)
        f.create_dataset("trial_id", data=np.asarray(spec.sample_trial_ids, dtype=object), dtype=str_dt)
        f.attrs["split"] = spec.split
        f.attrs["n_samples"] = n
        f.attrs["n_frames"] = T
        f.attrs["n_phase"] = spec.n_phase

    return {
        "split": spec.split,
        "shard_idx": spec.shard_idx,
        "path": str(out_path),
        "n_samples": n,
        "class_counts": {spec.classes[c]: int((labels == c).sum()) for c in range(len(spec.classes))},
        "subjects": sorted(set(spec.sample_subject_ids)),
    }


def _partition_synthetic_subjects(
    n_subjects: int,
    val_split: float,
    test_split: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    """Create and partition synthetic subject IDs before sample generation."""
    sids = [f"synth:s{i:04d}" for i in range(n_subjects)]
    rng = spawn_rngs(seed, 1)[0]
    perm = list(sids)
    rng.shuffle(perm)

    n_val = int(round(n_subjects * val_split)) if val_split > 0 else 0
    n_test = int(round(n_subjects * test_split)) if test_split > 0 else 0
    if val_split > 0 and n_val == 0 and n_subjects >= 3:
        n_val = 1
    if test_split > 0 and n_test == 0 and n_subjects >= 3:
        n_test = 1
    while n_val + n_test >= n_subjects:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
    n_train = n_subjects - n_val - n_test
    return (
        sorted(perm[:n_train]),
        sorted(perm[n_train : n_train + n_val]),
        sorted(perm[n_train + n_val :]),
    )


def _build_ideal_from_train(
    train_sids: Sequence[str],
    anthros: Mapping[str, SubjectAnthropometry],
    n_frames: int,
    n_phase: int,
    seed: int,
    train_real_optimal: Sequence[HarmonizedTrial],
) -> Tuple[List[float], List[float]]:
    """Compute ideal flexion and trunk trajectories strictly from training optimal samples."""
    rng = spawn_rngs(seed, 1)[0]
    flex_series: List[FloatArray] = []
    trunk_series: List[FloatArray] = []

    n_ref = min(max(len(train_sids) * 4, 32), 256)
    for i in range(n_ref):
        sid = train_sids[i % len(train_sids)]
        sk = generate_error_skeleton("optimal", rng, anthro=anthros[sid], n_frames=n_frames)
        ang = compute_joint_angles(sk)
        flex_series.append(ang["knee_flexion_mean"])
        trunk_series.append(ang["trunk_lean_sagittal"])

    for tr in train_real_optimal:
        ang = compute_joint_angles(tr.joints_local)
        flex_series.append(ang["knee_flexion_mean"])
        trunk_series.append(ang["trunk_lean_sagittal"])

    f_mean, _ = build_ideal_reference(flex_series, n_phase=n_phase)
    t_mean, _ = build_ideal_reference(trunk_series, n_phase=n_phase)
    return f_mean.tolist(), t_mean.tolist()


def generate_synthetic_dataset(
    cfg: Mapping[str, Any],
    out_dir: Optional[str | Path] = None,
    n_samples_per_class: Optional[int] = None,
    n_workers: Optional[int] = None,
    real_trials: Optional[Sequence[HarmonizedTrial]] = None,
    real_blend_prob: float = 0.25,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Generate balanced, subject-disjoint HDF5 shards + ``manifest.json``.

    * All subjects (both synthetic and optional real reference trials) are split by
      ``subject_id`` BEFORE generating shards or building the ideal reference curve.
    * Every class gets equal representation within every split.
    * Uses ``spawn_rngs`` for independent, deterministic per-shard RNG streams.
    """
    seed = int(cfg.get("seed", 1234))
    corridor_cfg = CorridorConfig.from_dict(cfg["corridor"])
    ex_cfg = cfg.get("exercise", {})
    fps = float(ex_cfg.get("fps", 30.0))
    n_phase = int(ex_cfg.get("n_phase", 100))

    syn_cfg = cfg.get("synthetic", {})
    tr_cfg = cfg.get("training", {})
    val_split = float(tr_cfg.get("val_split", 0.15))
    test_split = float(tr_cfg.get("test_split", 0.15))

    classes_raw = syn_cfg.get("classes", list(DEFAULT_CLASSES))
    classes = tuple(resolve_class_name(c) for c in classes_raw)
    n_classes = len(classes)

    n_per_cls = int(
        n_samples_per_class
        if n_samples_per_class is not None
        else (20 if dry_run else syn_cfg.get("n_samples_per_class", 20000))
    )
    n_frames = int(syn_cfg.get("n_frames", 120))
    shard_size = int(min(syn_cfg.get("shard_size", 2048), max(n_per_cls * n_classes, 1)))
    if dry_run:
        shard_size = min(shard_size, 50)
    workers = int(n_workers if n_workers is not None else (1 if dry_run else syn_cfg.get("n_workers", 1)))
    placement_jitter = dict(syn_cfg.get("placement_jitter", {"x_m": 0.10, "z_m": 0.10, "yaw_deg": 10.0}))

    dest = Path(out_dir if out_dir is not None else syn_cfg.get("out_dir", "data/synthetic"))
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Partition real trials (if any) strictly by subject_id FIRST
    real_split: Optional[SplitResult] = None
    if real_trials:
        real_split = split_by_subject(real_trials, val_split=val_split, test_split=test_split, seed=seed)

    # 2. Create and partition synthetic subjects strictly BEFORE sample generation
    total_samples = n_per_cls * n_classes
    n_subjects = max(12, min(400, total_samples // max(n_classes, 1)))
    train_sids, val_sids, test_sids = _partition_synthetic_subjects(
        n_subjects, val_split=val_split, test_split=test_split, seed=seed
    )
    all_sids = train_sids + val_sids + test_sids
    sid_rngs = spawn_rngs(seed + 101, len(all_sids))
    anthros = {
        sid: sample_subject_anthropometry(sid, r) for sid, r in zip(all_sids, sid_rngs)
    }

    # 3. Build ideal reference strictly from clean, full-depth training optimal trials
    def _is_clean_ideal(tr: HarmonizedTrial) -> bool:
        return tr.is_optimal and is_anatomically_valid_squat(
            tr.joints_local,
            min_peak_flex=100.0,
            max_peak_flex=124.0,
            max_standing_flex=18.0,
            max_abs_valgus=20.0,
            min_hip_above_knee=0.08,
        )

    def _is_clean_blend(tr: HarmonizedTrial) -> bool:
        return tr.is_optimal and is_anatomically_valid_squat(
            tr.joints_local,
            min_peak_flex=95.0,
            max_peak_flex=125.0,
            max_standing_flex=20.0,
            max_abs_valgus=22.0,
            min_hip_above_knee=0.08,
        )

    train_real_opt = [t for t in (real_split.train if real_split else []) if _is_clean_ideal(t)]
    ideal_flex_tau, ideal_trunk_tau = _build_ideal_from_train(
        train_sids, anthros, n_frames, n_phase, seed + 202, train_real_opt
    )

    # 4. Allocate balanced per-split class counts
    train_ratio = 1.0 - val_split - test_split
    split_per_cls = {
        "train": max(1, int(round(n_per_cls * train_ratio))),
        "val": int(round(n_per_cls * val_split)) if val_split > 0 else 0,
        "test": int(round(n_per_cls * test_split)) if test_split > 0 else 0,
    }
    if val_split > 0 and split_per_cls["val"] == 0:
        split_per_cls["val"] = 1
    if test_split > 0 and split_per_cls["test"] == 0:
        split_per_cls["test"] = 1

    split_sids_map = {"train": train_sids, "val": val_sids, "test": test_sids}
    split_real_opt_map = {
        "train": [t.joints_local for t in (real_split.train if real_split else []) if _is_clean_blend(t)],
        "val": [t.joints_local for t in (real_split.val if real_split else []) if _is_clean_blend(t)],
        "test": [t.joints_local for t in (real_split.test if real_split else []) if _is_clean_blend(t)],
    }

    # 5. Build deterministic shard specs
    shard_specs: List[ShardSpec] = []
    assign_rng = spawn_rngs(seed + 303, 1)[0]
    for split_name in ("train", "val", "test"):
        per_c = split_per_cls[split_name]
        sids = split_sids_map[split_name]
        if per_c == 0 or not sids:
            continue
        cls_list: List[int] = []
        for c_idx in range(n_classes):
            cls_list.extend([c_idx] * per_c)
        perm = np.arange(len(cls_list))
        assign_rng.shuffle(perm)
        cls_shuffled = [cls_list[i] for i in perm]
        subj_shuffled = [sids[i % len(sids)] for i in range(len(cls_shuffled))]
        trial_shuffled = [f"{split_name}_{i:07d}" for i in range(len(cls_shuffled))]

        n_split = len(cls_shuffled)
        n_shards = max(1, math.ceil(n_split / shard_size))
        for sh in range(n_shards):
            a = sh * shard_size
            b = min(a + shard_size, n_split)
            shard_path = dest / split_name / f"shard_{sh:04d}.h5"
            real_skels = split_real_opt_map[split_name]
            shard_specs.append(
                ShardSpec(
                    split=split_name,
                    shard_idx=sh,
                    out_path=str(shard_path),
                    seed=0,  # filled below via spawn_rngs
                    corridor_cfg_dict=corridor_cfg.to_dict(),
                    classes=classes,
                    sample_class_indices=tuple(cls_shuffled[a:b]),
                    sample_subject_ids=tuple(subj_shuffled[a:b]),
                    sample_trial_ids=tuple(trial_shuffled[a:b]),
                    anthropometries={sid: anthros[sid] for sid in set(subj_shuffled[a:b])},
                    n_frames=n_frames,
                    n_phase=n_phase,
                    fps=fps,
                    placement_jitter=placement_jitter,
                    ideal_flexion_tau=ideal_flex_tau,
                    ideal_trunk_tau=ideal_trunk_tau,
                    real_base_skeletons=real_skels if real_skels else None,
                    real_blend_prob=real_blend_prob if real_skels else 0.0,
                )
            )

    # Assign statistically independent integer seeds derived from SeedSequence
    child_seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed + 404).spawn(len(shard_specs))]
    shard_specs = [
        ShardSpec(**{**sp.__dict__, "seed": s_int}) for sp, s_int in zip(shard_specs, child_seeds)
    ]

    if workers > 1 and len(shard_specs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(shard_specs))) as ex:
            shard_reports = list(ex.map(_process_shard, shard_specs))
    else:
        shard_reports = [_process_shard(sp) for sp in shard_specs]

    # Verify zero subject leakage across written shards
    subj_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for rep in shard_reports:
        subj_by_split[rep["split"]].update(rep["subjects"])
    if subj_by_split["train"] & subj_by_split["val"]:
        raise AssertionError("subject overlap between train and val shards")
    if subj_by_split["train"] & subj_by_split["test"]:
        raise AssertionError("subject overlap between train and test shards")
    if subj_by_split["val"] & subj_by_split["test"]:
        raise AssertionError("subject overlap between val and test shards")

    manifest = {
        "seed": seed,
        "dry_run": dry_run,
        "classes": list(classes),
        "target_names": list(TARGET_NAMES),
        "silhouette_feature_names": list(SILHOUETTE_FEATURE_NAMES),
        "angle_channel_names": list(ANGLE_CHANNEL_NAMES),
        "n_frames": n_frames,
        "n_phase": n_phase,
        "fps": fps,
        "corridor": corridor_cfg.to_dict(),
        "ideal_flexion_tau": ideal_flex_tau,
        "ideal_trunk_tau": ideal_trunk_tau,
        "splits": {
            sp_name: {
                "n_samples": sum(r["n_samples"] for r in shard_reports if r["split"] == sp_name),
                "n_subjects": len(subj_by_split[sp_name]),
                "subject_ids": sorted(subj_by_split[sp_name]),
                "shards": [r["path"] for r in shard_reports if r["split"] == sp_name],
            }
            for sp_name in ("train", "val", "test")
        },
        "real_reference_summary": (
            {
                "train_trials": len(real_split.train),
                "val_trials": len(real_split.val),
                "test_trials": len(real_split.test),
            }
            if real_split
            else None
        ),
    }
    manifest_path = dest / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
