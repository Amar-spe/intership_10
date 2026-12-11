"""Real-time ray-casting sensor stream, packet exporter, and markerless ML bridge.

Strictly enforces the project contract:
- All ray intersections go through ``OpticalCorridor.observe(...)``.
- Sensor tensors match the dataset schema:
    * ``blocked``:    uint8   (120, 556)
    * ``grid``:       uint8   (120, 16, 16)
    * ``silhouette``: float32 (120, 7)
- Ground-truth ``joints_local`` and ``angles`` are NEVER passed into the ML model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import h5py
import numpy as np
from numpy.typing import NDArray

from kneerehab.sensor_corridor import (
    FloatArray,
    Observation,
    Placement,
    compute_joint_angles,
)
from kneerehab.synthetic.error_modes import (
    DEFAULT_CLASSES,
    TARGET_NAMES,
    compute_continuous_targets,
)
from kneerehab.synthetic.generator import ANGLE_CHANNEL_NAMES, SILHOUETTE_FEATURE_NAMES

from .corridor_scene import CorridorScene
from .human_rig import REPO_ROOT, SquatTrajectory

__all__ = [
    "StreamFrame",
    "SimulationStream",
    "ModelInferenceBridge",
    "compute_ground_truth_summary",
]

DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "synthetic" / "manifest.json"


@dataclass(frozen=True)
class StreamFrame:
    """Single-frame sensor packet emitted by ``SimulationStream``."""

    t: int
    blocked: NDArray[np.uint8]       # (556,)
    grid: NDArray[np.uint8]          # (16, 16)
    silhouette: FloatArray           # (7,) float32
    active_beam_count: int


class SimulationStream:
    """Computes and streams markerless optical sensor tensors for a 120-frame squat."""

    def __init__(
        self,
        scene: CorridorScene,
        trajectory: SquatTrajectory,
        beam_mask: Optional[NDArray[np.bool_]] = None,
        noisy: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.scene = scene
        self.trajectory = trajectory
        self.noisy = bool(noisy)
        self.n_frames = int(trajectory.joints_local.shape[0])

        n_rays = scene.n_rays
        if beam_mask is not None:
            bm = np.asarray(beam_mask, dtype=bool)
            if bm.shape != (n_rays,):
                raise ValueError(f"beam_mask must have shape ({n_rays},), got {bm.shape}")
            self.beam_mask = bm
        else:
            self.beam_mask = np.ones(n_rays, dtype=bool)

        rng = np.random.default_rng(scene.cfg.seed if seed is None else seed)
        self.observation: Observation = scene.corridor.observe(
            trajectory.joints_local,
            placement=trajectory.placement,
            rng=rng,
            noisy=self.noisy,
            keep_per_segment=False,
        )

        # Apply optional beam ablation mask and recompute grid + silhouette from active beams
        raw_blocked = np.asarray(self.observation.blocked, dtype=bool)
        masked_blocked = raw_blocked & self.beam_mask[None, :]
        self.blocked: NDArray[np.uint8] = masked_blocked.astype(np.uint8)
        self.grid: NDArray[np.uint8] = scene.corridor.to_grid(masked_blocked).astype(np.uint8)

        sf = scene.corridor.silhouette_features(self.grid)
        self.silhouette: FloatArray = np.stack(
            [sf[k] for k in SILHOUETTE_FEATURE_NAMES], axis=-1
        ).astype(np.float32)

        self._cursor = 0

    def __len__(self) -> int:
        return self.n_frames

    def __getitem__(self, t: int) -> StreamFrame:
        if t < 0 or t >= self.n_frames:
            raise IndexError(f"Frame index {t} out of range [0, {self.n_frames})")
        return StreamFrame(
            t=int(t),
            blocked=self.blocked[t],
            grid=self.grid[t],
            silhouette=self.silhouette[t],
            active_beam_count=int(self.beam_mask.sum()),
        )

    def __iter__(self) -> Iterator[StreamFrame]:
        for t in range(self.n_frames):
            yield self[t]

    def __next__(self) -> StreamFrame:
        if self._cursor >= self.n_frames:
            self._cursor = 0
            raise StopIteration
        frame = self[self._cursor]
        self._cursor += 1
        return frame

    def to_sensor_tensors(self) -> Dict[str, np.ndarray]:
        """Return markerless sensor-only tensors matching the dataset schema."""
        return {
            "blocked": self.blocked,
            "grid": self.grid,
            "silhouette": self.silhouette,
        }

    def export_h5(self, out_path: str | Path) -> Path:
        """Export the simulated sensor stream to an HDF5 packet."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f.create_dataset("blocked", data=self.blocked, compression="gzip", compression_opts=1)
            f.create_dataset("grid", data=self.grid, compression="gzip", compression_opts=1)
            f.create_dataset("silhouette", data=self.silhouette, compression="gzip", compression_opts=1)
            f.create_dataset("beam_mask", data=self.beam_mask.astype(np.uint8))
            f.attrs["n_frames"] = self.n_frames
            f.attrs["n_rays"] = self.scene.n_rays
            f.attrs["active_beams"] = int(self.beam_mask.sum())
            f.attrs["class_name"] = self.trajectory.class_name
            f.attrs["mode"] = self.trajectory.mode
            f.attrs["subject_id"] = self.trajectory.subject_id
            f.attrs["trial_id"] = self.trajectory.trial_id
        return path

    def export_json(self, out_path: str | Path) -> Path:
        """Export the simulated sensor stream to a JSON packet."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_frames": self.n_frames,
            "n_rays": self.scene.n_rays,
            "active_beams": int(self.beam_mask.sum()),
            "silhouette_feature_names": list(SILHOUETTE_FEATURE_NAMES),
            "blocked": self.blocked.tolist(),
            "grid": self.grid.tolist(),
            "silhouette": np.round(self.silhouette, 5).tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path


def _load_ideal_references(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    n_phase: int = 100,
) -> tuple[FloatArray, FloatArray]:
    """Load ideal_flexion_tau and ideal_trunk_tau from manifest.json if available."""
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        if "ideal_flexion_tau" in m and "ideal_trunk_tau" in m:
            return (
                np.asarray(m["ideal_flexion_tau"], dtype=np.float64),
                np.asarray(m["ideal_trunk_tau"], dtype=np.float64),
            )
    tau = np.linspace(0.0, 1.0, n_phase)
    wave = 0.5 * (1.0 - np.cos(2.0 * np.pi * tau))
    return 103.0 * wave, 30.0 * wave


def compute_ground_truth_summary(
    trajectory: SquatTrajectory,
    fps: float = 30.0,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Compute ground-truth joint angles and 9 correction targets (for UI comparison only)."""
    ang = compute_joint_angles(trajectory.joints_local)
    ang_arr = np.stack([ang[k] for k in ANGLE_CHANNEL_NAMES], axis=-1).astype(np.float32)

    ideal_flex, ideal_trunk = _load_ideal_references(manifest_path)
    targets, flex_delta, flex_err_tau = compute_continuous_targets(
        trajectory.joints_local,
        ideal_flex,
        ideal_trunk,
        n_phase=len(ideal_flex),
        dt=1.0 / max(fps, 1.0),
    )
    return {
        "class_name": trajectory.class_name,
        "angles": np.round(ang_arr, 3).tolist(),
        "angle_channel_names": list(ANGLE_CHANNEL_NAMES),
        "targets": {name: float(round(float(val), 3)) for name, val in zip(TARGET_NAMES, targets)},
        "target_names": list(TARGET_NAMES),
        "flexion_delta_peak": float(round(float(np.max(np.abs(flex_delta))), 2)),
        "flexion_err_tau_min": float(round(float(np.min(flex_err_tau)), 2)),
    }


class ModelInferenceBridge:
    """Markerless ML inference bridge accepting ONLY ``(blocked, grid, silhouette)``."""

    def __init__(
        self,
        checkpoint_path: str | Path = REPO_ROOT / "runs" / "best.pt",
        norm_stats_path: str | Path = REPO_ROOT / "runs" / "norm_stats.json",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.norm_stats_path = Path(norm_stats_path)
        self.model: Any = None
        self.norm_stats: Optional[Dict[str, Any]] = None
        self.load_error: Optional[str] = None
        self._try_load()

    def _try_load(self) -> None:
        if not self.checkpoint_path.exists():
            self.load_error = f"Checkpoint not found at {self.checkpoint_path}"
            return
        try:
            import torch

            if self.norm_stats_path.exists():
                with open(self.norm_stats_path, "r", encoding="utf-8") as f:
                    self.norm_stats = json.load(f)
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, torch.nn.Module):
                self.model = ckpt.eval()
            else:
                self.load_error = "Checkpoint is a state_dict; waiting for model class in kneerehab.training"
        except Exception as exc:  # pragma: no cover - defensive fallback
            self.load_error = str(exc)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, sensor_tensors: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Run markerless inference strictly from ``blocked``, ``grid``, ``silhouette``."""
        # Explicitly whitelist only sensor keys — never accept joints_local or angles
        blocked = np.asarray(sensor_tensors["blocked"], dtype=np.float32)
        grid = np.asarray(sensor_tensors["grid"], dtype=np.float32)
        silhouette = np.asarray(sensor_tensors["silhouette"], dtype=np.float32)

        if not self.is_loaded:
            return {
                "model_loaded": False,
                "status": self.load_error or "Model not loaded",
                "predicted_class": None,
                "class_probabilities": None,
                "predicted_targets": None,
            }

        import torch

        with torch.no_grad():
            if self.norm_stats and "silhouette_mean" in self.norm_stats:
                mean = np.asarray(self.norm_stats["silhouette_mean"], dtype=np.float32)
                std = np.maximum(np.asarray(self.norm_stats["silhouette_std"], dtype=np.float32), 1e-6)
                silhouette = (silhouette - mean) / std

            b_t = torch.from_numpy(blocked[None, ...])
            g_t = torch.from_numpy(grid[None, ...])
            s_t = torch.from_numpy(silhouette[None, ...])
            out = self.model(b_t, g_t, s_t)
            logits = out["logits"][0] if isinstance(out, dict) else out[0][0]
            reg = out["targets"][0] if isinstance(out, dict) else out[1][0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pred_idx = int(np.argmax(probs))
            reg_np = reg.cpu().numpy()

        return {
            "model_loaded": True,
            "status": "ok",
            "predicted_class": DEFAULT_CLASSES[pred_idx],
            "class_probabilities": {
                cls_name: float(round(float(p), 4)) for cls_name, p in zip(DEFAULT_CLASSES, probs)
            },
            "predicted_targets": {
                name: float(round(float(v), 3)) for name, v in zip(TARGET_NAMES, reg_np)
            },
        }
