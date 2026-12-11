"""Thin CLI runner for reference dataset harmonisation and synthetic shard generation.

Reads ``configs/default.yaml`` (or ``--config``) so training and live simulation
share the exact same ``CorridorConfig``. Supports ``--dry-run`` using
``sensor_corridor.synthetic_squat`` when raw UI-PRMD / PHYTMO files are absent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np

# Allow running directly via `python scripts/generate_dataset.py` without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kneerehab.config import load_config, seed_everything
from kneerehab.datasets import (
    HarmonizedTrial,
    compute_reference_and_features,
    load_phytmo_squats,
    load_uiprmd_squats,
    split_by_subject,
)
from kneerehab.synthetic import generate_synthetic_dataset


def _save_processed_real(
    trials: List[HarmonizedTrial],
    out_dir: Path,
    val_split: float,
    test_split: float,
    seed: int,
    n_phase: int,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    split = split_by_subject(trials, val_split=val_split, test_split=test_split, seed=seed)
    ref_info = compute_reference_and_features(split.train, n_phase=n_phase)
    str_dt = h5py.string_dtype(encoding="utf-8")
    h5_path = out_dir / "reference_squats.h5"

    with h5py.File(h5_path, "w") as f:
        for sp_name, sp_trials in (("train", split.train), ("val", split.val), ("test", split.test)):
            grp = f.create_group(sp_name)
            if sp_trials:
                joints = np.stack([t.joints_local for t in sp_trials]).astype(np.float32)
                sids = np.asarray([t.subject_id for t in sp_trials], dtype=object)
                tids = np.asarray([t.trial_id for t in sp_trials], dtype=object)
                srcs = np.asarray([t.source for t in sp_trials], dtype=object)
                lbls = np.asarray([t.label for t in sp_trials], dtype=object)
                opt = np.asarray([t.is_optimal for t in sp_trials], dtype=bool)
            else:
                joints = np.zeros((0, 120, 8, 3), dtype=np.float32)
                sids = tids = srcs = lbls = np.asarray([], dtype=object)
                opt = np.zeros((0,), dtype=bool)
            grp.create_dataset("joints_local", data=joints)
            grp.create_dataset("subject_id", data=sids, dtype=str_dt)
            grp.create_dataset("trial_id", data=tids, dtype=str_dt)
            grp.create_dataset("source", data=srcs, dtype=str_dt)
            grp.create_dataset("label", data=lbls, dtype=str_dt)
            grp.create_dataset("is_optimal", data=opt)

    summary = {
        "h5_path": str(h5_path),
        "n_trials": len(trials),
        "train_subjects": list(split.train_subjects),
        "val_subjects": list(split.val_subjects),
        "test_subjects": list(split.test_subjects),
        "ideal_flexion_tau": ref_info["ideal_flexion_mean"].tolist(),
        "ideal_trunk_tau": ref_info["ideal_trunk_mean"].tolist(),
    }
    (out_dir / "reference_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Harmonise reference datasets and generate synthetic optical shards.")
    p.add_argument("--config", default=str(_REPO_ROOT / "configs" / "default.yaml"), help="Path to YAML config.")
    p.add_argument("--dry-run", action="store_true", help="Run a small smoke generation using synthetic_squat.")
    p.add_argument("--skip-real", action="store_true", help="Skip loading UI-PRMD and PHYTMO.")
    p.add_argument("--real-only", action="store_true", help="Only harmonise reference datasets.")
    p.add_argument("--uiprmd-root", default=None, help="Override datasets.uiprmd.root.")
    p.add_argument("--uiprmd-source", default=None, choices=["vicon", "kinect"], help="Override UI-PRMD skeleton source.")
    p.add_argument("--uiprmd-zips", nargs="*", default=None, help="Optional UI-PRMD zip paths.")
    p.add_argument("--phytmo-root", default=None, help="Override datasets.phytmo.root.")
    p.add_argument("--processed-dir", default=str(_REPO_ROOT / "data" / "processed"), help="Output dir for harmonised real data.")
    p.add_argument("--out-dir", default=None, help="Override synthetic.out_dir.")
    p.add_argument("--n-per-class", type=int, default=None, help="Override synthetic.n_samples_per_class.")
    p.add_argument("--n-workers", type=int, default=None, help="Override synthetic.n_workers.")
    p.add_argument("--seed", type=int, default=None, help="Override top-level seed.")
    return p


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
        cfg["corridor"]["seed"] = int(args.seed)
    seed = int(cfg.get("seed", 1234))
    seed_everything(seed)

    ex_cfg = cfg.get("exercise", {})
    syn_cfg = cfg.get("synthetic", {})
    ds_cfg = cfg.get("datasets", {})
    tr_cfg = cfg.get("training", {})

    n_frames = int(syn_cfg.get("n_frames", 120))
    fps = float(ex_cfg.get("fps", 30.0))
    n_phase = int(ex_cfg.get("n_phase", 100))

    real_trials: List[HarmonizedTrial] = []
    if not args.skip_real:
        ui_cfg = ds_cfg.get("uiprmd", {})
        ui_root = args.uiprmd_root or str(_REPO_ROOT / ui_cfg.get("root", "data/raw/UI-PRMD"))
        ui_src = args.uiprmd_source or str(ui_cfg.get("skeleton_source", "vicon"))
        ui_mov = str(ui_cfg.get("movement_id", "m01"))
        real_trials.extend(
            load_uiprmd_squats(
                ui_root,
                movement_id=ui_mov,
                skeleton_source=ui_src,
                target_frames=n_frames,
                target_fps=fps,
                n_phase=n_phase,
                zip_paths=args.uiprmd_zips,
                allow_missing=True,
            )
        )

        ph_cfg = ds_cfg.get("phytmo", {})
        ph_root = args.phytmo_root or str(_REPO_ROOT / ph_cfg.get("root", "data/raw/PHYTMO"))
        ph_ex = str(ph_cfg.get("exercise", "squat"))
        real_trials.extend(
            load_phytmo_squats(
                ph_root,
                exercise=ph_ex,
                target_frames=n_frames,
                target_fps=fps,
                n_phase=n_phase,
                allow_missing=True,
            )
        )

        if real_trials:
            proc_summary = _save_processed_real(
                real_trials,
                Path(args.processed_dir),
                val_split=float(tr_cfg.get("val_split", 0.15)),
                test_split=float(tr_cfg.get("test_split", 0.15)),
                seed=seed,
                n_phase=n_phase,
            )
            print(f"[datasets] harmonised {proc_summary['n_trials']} real trials -> {proc_summary['h5_path']}")
        else:
            print("[datasets] no raw UI-PRMD/PHYTMO files found; proceeding with synthetic_squat only.")

    if args.real_only:
        return 0

    out_dir = args.out_dir or str(_REPO_ROOT / syn_cfg.get("out_dir", "data/synthetic"))
    manifest = generate_synthetic_dataset(
        cfg,
        out_dir=out_dir,
        n_samples_per_class=args.n_per_class,
        n_workers=args.n_workers,
        real_trials=real_trials if real_trials else None,
        dry_run=args.dry_run,
    )
    print(f"[synthetic] wrote shards -> {Path(out_dir) / 'manifest.json'}")
    for sp, info in manifest["splits"].items():
        print(f"  {sp}: n_samples={info['n_samples']}, n_subjects={info['n_subjects']}, shards={len(info['shards'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
