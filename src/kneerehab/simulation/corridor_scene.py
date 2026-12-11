"""3D Room & Two-Wall Optical Sensor Corridor geometry for live simulation.

All ray definitions, wall coordinates, and sensor parameters are sourced directly
from ``configs/default.yaml`` and ``kneerehab.sensor_corridor.OpticalCorridor``
so the 3D scene never drifts from the dataset generator.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from kneerehab.config import corridor_from_config, load_config
from kneerehab.sensor_corridor import CorridorConfig, FloatArray, OpticalCorridor

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "CorridorScene",
    "build_corridor_scene",
]

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"


@dataclass(frozen=True)
class RoomBounds:
    """3D bounding box (m) of the simulated room enclosing the two-wall corridor."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float


class CorridorScene:
    """3D room + opposing Wall A (emitters) and Wall B (receivers) + 556 optical rays."""

    def __init__(self, corridor: Optional[OpticalCorridor] = None) -> None:
        self.corridor: OpticalCorridor = corridor or OpticalCorridor(CorridorConfig())
        self.cfg: CorridorConfig = self.corridor.cfg

        # Precompute primary (offset == [0, 0]) vs diagonal ray masks
        offs = self.corridor.ray_offset
        self.is_primary: NDArray[np.bool_] = (offs[:, 0] == 0) & (offs[:, 1] == 0)
        self.is_diagonal: NDArray[np.bool_] = ~self.is_primary

        # Room dimensions: floor at y=0, walls at x=0 and x=corridor_width
        w = float(self.cfg.corridor_width)
        y_top = max(float(self.cfg.y_range[1]) + 0.35, 2.0)
        z_pad = 0.65
        self.room = RoomBounds(
            x_min=-0.35,
            x_max=w + 0.35,
            y_min=0.0,
            y_max=y_top,
            z_min=float(self.cfg.z_range[0]) - z_pad,
            z_max=float(self.cfg.z_range[1]) + z_pad,
        )

    @classmethod
    def from_config(cls, config_path: str | Path = DEFAULT_CONFIG_PATH) -> "CorridorScene":
        """Build a ``CorridorScene`` from a YAML config file (default: ``configs/default.yaml``)."""
        cfg_dict = load_config(str(config_path))
        cor_cfg = corridor_from_config(cfg_dict)
        return cls(OpticalCorridor(cor_cfg))

    @property
    def n_rays(self) -> int:
        return self.corridor.n_rays

    @property
    def n_primary(self) -> int:
        return self.corridor.n_primary

    @property
    def n_diagonal(self) -> int:
        return int(self.is_diagonal.sum())

    def wall_panels(self) -> Dict[str, Dict[str, Any]]:
        """Return 3D panel metadata for Wall A (emitters, x=0) and Wall B (receivers, x=W)."""
        y0, y1 = float(self.cfg.y_range[0]), float(self.cfg.y_range[1])
        z0, z1 = float(self.cfg.z_range[0]), float(self.cfg.z_range[1])
        pad_y, pad_z = 0.08, 0.08
        height = (y1 - y0) + 2.0 * pad_y
        depth = (z1 - z0) + 2.0 * pad_z
        cy = 0.5 * (y0 + y1)
        cz = 0.5 * (z0 + z1)
        return {
            "wall_a": {
                "name": "Wall A (Emitters)",
                "x": 0.0,
                "center": [0.0, cy, cz],
                "height": height,
                "depth": depth,
                "nodes": self.corridor.emitters.reshape(-1, 3),
            },
            "wall_b": {
                "name": "Wall B (Receivers)",
                "x": float(self.cfg.corridor_width),
                "center": [float(self.cfg.corridor_width), cy, cz],
                "height": height,
                "depth": depth,
                "nodes": self.corridor.receivers.reshape(-1, 3),
            },
        }

    def active_ray_mask(
        self,
        include_primary: bool = True,
        include_diagonal: bool = True,
        beam_mask: Optional[NDArray[np.bool_]] = None,
    ) -> NDArray[np.bool_]:
        """Compute boolean mask ``(R,)`` of rays active/visible in the corridor."""
        mask = np.zeros(self.n_rays, dtype=bool)
        if include_primary:
            mask |= self.is_primary
        if include_diagonal:
            mask |= self.is_diagonal
        if beam_mask is not None:
            bm = np.asarray(beam_mask, dtype=bool)
            if bm.shape != (self.n_rays,):
                raise ValueError(f"beam_mask must have shape ({self.n_rays},), got {bm.shape}")
            mask &= bm
        return mask

    def ray_segments(
        self,
        include_primary: bool = True,
        include_diagonal: bool = True,
        beam_mask: Optional[NDArray[np.bool_]] = None,
    ) -> Tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
        """Return ``(origins, ends, mask)`` for active optical rays."""
        mask = self.active_ray_mask(
            include_primary=include_primary,
            include_diagonal=include_diagonal,
            beam_mask=beam_mask,
        )
        return self.corridor.ray_origins[mask], self.corridor.ray_ends[mask], mask

    @staticmethod
    def ray_colors(
        blocked: NDArray[np.bool_ | np.uint8],
        clear_rgb: Tuple[float, float, float] = (0.0, 0.90, 0.63),
        blocked_rgb: Tuple[float, float, float] = (1.0, 0.23, 0.19),
    ) -> FloatArray:
        """Map per-ray ``blocked`` flags ``(..., R)`` to RGB colors ``(..., R, 3)``."""
        b = np.asarray(blocked, dtype=bool)
        colors = np.empty(b.shape + (3,), dtype=np.float32)
        colors[b] = np.asarray(blocked_rgb, dtype=np.float32)
        colors[~b] = np.asarray(clear_rgb, dtype=np.float32)
        return colors

    def to_scene_dict(self) -> Dict[str, Any]:
        """Serialize static 3D room, wall grids, and ray geometry for WebGL/Three.js."""
        panels = self.wall_panels()
        return {
            "corridor_width": float(self.cfg.corridor_width),
            "n_rows": int(self.cfg.n_rows),
            "n_cols": int(self.cfg.n_cols),
            "y_range": [float(self.cfg.y_range[0]), float(self.cfg.y_range[1])],
            "z_range": [float(self.cfg.z_range[0]), float(self.cfg.z_range[1])],
            "receiver_offsets": [list(o) for o in self.cfg.receiver_offsets],
            "n_rays": int(self.n_rays),
            "n_primary": int(self.n_primary),
            "n_diagonal": int(self.n_diagonal),
            "beam_radius": float(self.cfg.beam_radius),
            "limb_radii": {k: float(v) for k, v in self.cfg.limb_radii.items()},
            "room": {
                "x_min": self.room.x_min,
                "x_max": self.room.x_max,
                "y_min": self.room.y_min,
                "y_max": self.room.y_max,
                "z_min": self.room.z_min,
                "z_max": self.room.z_max,
            },
            "wall_a": {
                "center": panels["wall_a"]["center"],
                "height": panels["wall_a"]["height"],
                "depth": panels["wall_a"]["depth"],
                "nodes": np.round(panels["wall_a"]["nodes"], 4).tolist(),
            },
            "wall_b": {
                "center": panels["wall_b"]["center"],
                "height": panels["wall_b"]["height"],
                "depth": panels["wall_b"]["depth"],
                "nodes": np.round(panels["wall_b"]["nodes"], 4).tolist(),
            },
            "ray_origins": np.round(self.corridor.ray_origins, 4).tolist(),
            "ray_ends": np.round(self.corridor.ray_ends, 4).tolist(),
            "is_primary": self.is_primary.tolist(),
        }


def build_corridor_scene(config_path: str | Path = DEFAULT_CONFIG_PATH) -> CorridorScene:
    """Convenience constructor loading ``configs/default.yaml``."""
    return CorridorScene.from_config(config_path)
