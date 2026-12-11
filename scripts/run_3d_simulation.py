#!/usr/bin/env python3
"""One-command interactive 3D optical break-beam corridor simulation viewer.

Usage:
    python scripts/run_3d_simulation.py
    python scripts/run_3d_simulation.py --port 8765 --no-browser
    python scripts/run_3d_simulation.py --headless-check
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import unquote

import numpy as np

DEFAULT_FBX_PATH = Path(r"C:\Users\Dell\OneDrive\ドキュメント\makehuman\v1py3\exports.fbx")
DEFAULT_DAE_PATH = Path(r"C:\Users\Dell\OneDrive\ドキュメント\makehuman\v1py3\exports.dae")

# Ensure src/ is importable even if run without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kneerehab.config import load_config  # noqa: E402
from kneerehab.simulation import (  # noqa: E402
    CorridorScene,
    DatasetReplaySource,
    HumanRig,
    ModelInferenceBridge,
    ParametricSquatParams,
    SimulationStream,
    build_corridor_scene,
    compute_ground_truth_summary,
    generate_parametric_squat,
)


class SimulationBackend:
    """Holds the CorridorScene, DatasetReplaySource, HumanRig, and ModelInferenceBridge."""

    def __init__(
        self,
        config_path: Path = REPO_ROOT / "configs" / "default.yaml",
        fbx_path: Optional[Path] = DEFAULT_FBX_PATH,
    ) -> None:
        self.cfg = load_config(str(config_path))
        self.scene: CorridorScene = build_corridor_scene(config_path)
        self.rig = HumanRig(self.scene.cfg.limb_radii)
        self.replay = DatasetReplaySource(REPO_ROOT / "data")
        ckpt = REPO_ROOT / self.cfg.get("simulation", {}).get("inference_checkpoint", "runs/best.pt")
        self.model = ModelInferenceBridge(checkpoint_path=ckpt, norm_stats_path=ckpt.parent / "norm_stats.json")
        self.fps = float(self.cfg.get("simulation", {}).get("fps", 30.0))
        self.rng = np.random.default_rng()
        self.fbx_path: Optional[Path] = fbx_path if (fbx_path and fbx_path.exists()) else None
        dae_candidate = (
            self.fbx_path.with_suffix(".dae")
            if self.fbx_path is not None
            else (DEFAULT_DAE_PATH if DEFAULT_DAE_PATH.exists() else None)
        )
        self.dae_path: Optional[Path] = dae_candidate if (dae_candidate and dae_candidate.exists()) else None
        asset_anchor = self.dae_path or self.fbx_path
        self.textures_dir: Optional[Path] = (
            asset_anchor.parent / "textures"
            if asset_anchor and (asset_anchor.parent / "textures").exists()
            else None
        )

    def _build_beam_mask(self, ablation_keep: float) -> Optional[np.ndarray]:
        keep = float(np.clip(ablation_keep, 0.05, 1.0))
        if keep >= 0.999:
            return None
        n = self.scene.n_rays
        step = max(int(round(1.0 / keep)), 1)
        mask = np.zeros(n, dtype=bool)
        mask[::step] = True
        return mask

    def run_simulation(self, params: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(params.get("mode", "parametric"))
        req_class = str(params.get("class_name", "mixed"))
        split = str(params.get("split", "train"))
        sample_index = int(params.get("sample_index", 0))
        randomize = bool(params.get("randomize", False))
        ablation_keep = float(params.get("ablation_keep", 1.0))

        all_classes = ("optimal", "shallow_depth", "valgus", "forward_lean", "asymmetry")
        if req_class == "mixed":
            # ~35% optimal, ~65% wrong variations so error modes appear every 2-3 runs
            probs = [0.35, 0.17, 0.16, 0.16, 0.16]
            chosen_class = str(self.rng.choice(all_classes, p=probs))
        else:
            chosen_class = req_class

        if mode == "replay_synthetic":
            shards = self.replay.available_synthetic_shards(split=split, allow_train=True)
            shard_index = int(self.rng.integers(0, len(shards))) if (randomize and shards) else 0
            if randomize:
                sample_index = int(self.rng.integers(0, 2048))
            traj = self.replay.load_synthetic_sample(
                class_name=chosen_class,
                split=split,
                sample_index=sample_index,
                shard_index=shard_index,
                allow_train=True,
            )
        elif mode == "replay_reference":
            if randomize:
                sample_index = int(self.rng.integers(0, 1009))
            traj = self.replay.load_reference_sample(
                split=split,
                sample_index=sample_index,
                optimal_only=(req_class == "optimal"),
                default_center_x=self.scene.cfg.center_x,
                allow_train=True,
            )
        else:
            if randomize and req_class == "mixed":
                presets = {
                    "optimal": (float(self.rng.uniform(105, 120)), 0.0, float(self.rng.uniform(26, 35)), 0.0),
                    "shallow_depth": (float(self.rng.uniform(45, 72)), 0.0, float(self.rng.uniform(20, 30)), 0.0),
                    "valgus": (float(self.rng.uniform(95, 115)), float(self.rng.uniform(14, 26)), 32.0, 0.0),
                    "forward_lean": (float(self.rng.uniform(90, 110)), 0.0, float(self.rng.uniform(48, 65)), 0.0),
                    "asymmetry": (float(self.rng.uniform(95, 115)), float(self.rng.uniform(10, 20)), 32.0, float(self.rng.choice([-0.75, 0.75]))),
                }
                depth_d, valg_d, trunk_d, asym_r = presets[chosen_class]
                p = ParametricSquatParams(
                    squat_depth_deg=depth_d,
                    knee_valgus_deg=valg_d,
                    trunk_lean_deg=trunk_d,
                    asymmetry_ratio=asym_r,
                    body_scale=float(params.get("body_scale", 1.0)),
                )
            else:
                p = ParametricSquatParams(
                    squat_depth_deg=float(params.get("squat_depth_deg", 112.0)),
                    knee_valgus_deg=float(params.get("knee_valgus_deg", 0.0)),
                    trunk_lean_deg=float(params.get("trunk_lean_deg", 32.0)),
                    asymmetry_ratio=float(params.get("asymmetry_ratio", 0.0)),
                    body_scale=float(params.get("body_scale", 1.0)),
                )
            traj = generate_parametric_squat(p, placement=self.scene.corridor.default_placement())

        beam_mask = self._build_beam_mask(ablation_keep)
        stream = SimulationStream(self.scene, traj, beam_mask=beam_mask, noisy=False)

        # Strictly pass ONLY sensor tensors into the ML model
        prediction = self.model.predict(stream.to_sensor_tensors())
        ground_truth = compute_ground_truth_summary(traj, fps=self.fps)
        animation = self.rig.to_animation_dict(traj.joints_local, traj.placement)

        return {
            "meta": {
                "mode": traj.mode,
                "class_name": traj.class_name,
                "subject_id": traj.subject_id,
                "trial_id": traj.trial_id,
                "sample_index": sample_index,
                "source": traj.source,
                "fps": self.fps,
                "active_beams": int(stream.beam_mask.sum()),
                "total_beams": int(self.scene.n_rays),
            },
            "animation": animation,
            "sensor": {
                "blocked": stream.blocked.tolist(),
                "grid": stream.grid.tolist(),
                "silhouette": np.round(stream.silhouette, 4).tolist(),
                "beam_mask": stream.beam_mask.astype(int).tolist(),
            },
            "ground_truth": ground_truth,
            "prediction": prediction,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Knee Rehab Optical Corridor — 3D Break-Beam Simulation</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #131a26;
      --border: #243044;
      --text: #e6edf7;
      --muted: #8fa3bf;
      --accent: #00e5a0;
      --danger: #ff4d42;
      --warn: #ffb020;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: grid;
      grid-template-columns: 320px 1fr 340px;
      height: 100vh;
      overflow: hidden;
    }
    aside {
      background: var(--panel);
      border-right: 1px solid var(--border);
      padding: 14px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    aside.right { border-right: none; border-left: 1px solid var(--border); }
    h1 { font-size: 15px; font-weight: 700; color: var(--accent); letter-spacing: 0.3px; }
    h2 { font-size: 12px; font-weight: 600; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }
    .card {
      background: rgba(255,255,255,0.03);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
    }
    label { display: flex; justify-content: space-between; font-size: 12px; margin: 6px 0 2px; color: var(--muted); }
    label span.val { color: var(--text); font-weight: 600; }
    select, input[type="range"], input[type="number"], button {
      width: 100%;
      background: #0d131d;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 8px;
      font-size: 12px;
    }
    input[type="range"] { padding: 0; accent-color: var(--accent); }
    button {
      cursor: pointer;
      background: #1b2738;
      font-weight: 600;
      transition: background 0.15s;
    }
    button:hover { background: #26364d; }
    button.primary { background: var(--accent); color: #07120e; border-color: var(--accent); }
    button.primary:hover { filter: brightness(1.08); }
    .row { display: flex; gap: 6px; align-items: center; }
    .check { display: flex; align-items: center; gap: 8px; font-size: 12px; margin: 4px 0; cursor: pointer; }
    .check input { width: auto; accent-color: var(--accent); }
    main { position: relative; width: 100%; height: 100%; }
    #canvas-wrap { width: 100%; height: 100%; }
    .hud {
      position: absolute;
      top: 12px;
      left: 12px;
      background: rgba(11,15,23,0.82);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 12px;
      pointer-events: none;
    }
    .transport {
      position: absolute;
      bottom: 14px;
      left: 50%;
      transform: translateX(-50%);
      width: min(620px, 92%);
      background: rgba(19,26,38,0.92);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .transport button { width: auto; padding: 6px 12px; }
    .badge {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      background: rgba(0,229,160,0.16);
      color: var(--accent);
    }
    .badge.warn { background: rgba(255,77,66,0.18); color: var(--danger); }
    table { width: 100%; border-collapse: collapse; font-size: 11px; }
    td, th { padding: 4px 2px; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: left; }
    td.num { text-align: right; font-variant-numeric: tabular-nums; }
    canvas#heatmap {
      width: 100%;
      aspect-ratio: 1;
      image-rendering: pixelated;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #080c12;
    }
  </style>
</head>
<body>
  <aside>
    <div>
      <h1>KNEE-REHAB OPTICAL CORRIDOR</h1>
      <div style="font-size:11px;color:var(--muted);margin-top:2px;">556-Ray Two-Wall Break-Beam Sim</div>
    </div>

    <div class="card">
      <h2>Trajectory Source</h2>
      <label>Mode</label>
      <select id="mode">
        <option value="replay_synthetic" selected>Dataset Replay (Synthetic train/val/test)</option>
        <option value="replay_reference">Dataset Replay (Real Reference)</option>
        <option value="parametric">Parametric Squat Generator</option>
      </select>
      <label>Squat Class / Error Mode</label>
      <select id="class_name">
        <option value="mixed" selected>Random (Optimal + Wrong Variations)</option>
        <option value="optimal">optimal</option>
        <option value="shallow_depth">shallow_depth</option>
        <option value="valgus">valgus</option>
        <option value="forward_lean">forward_lean</option>
        <option value="asymmetry">asymmetry</option>
      </select>
      <div class="row" style="margin-top:6px;">
        <div style="flex:1">
          <label>Split</label>
          <select id="split">
            <option value="train" selected>train</option>
            <option value="val">val</option>
            <option value="test">test</option>
          </select>
        </div>
        <div style="flex:1">
          <label>Sample #</label>
          <input id="sample_index" type="number" min="0" value="0" />
        </div>
      </div>
      <div style="margin-top:6px;">
        <button class="primary" id="btn-random-sample">Re-simulate (New Random Sample)</button>
      </div>
    </div>

    <div class="card" id="param-card">
      <h2>Parametric Exercise Controls</h2>
      <label>Squat Depth (deg) <span class="val" id="v-depth">112</span></label>
      <input id="squat_depth_deg" type="range" min="35" max="130" step="1" value="112" />
      <label>Knee Valgus (deg) <span class="val" id="v-valgus">0</span></label>
      <input id="knee_valgus_deg" type="range" min="-10" max="32" step="1" value="0" />
      <label>Trunk Lean (deg) <span class="val" id="v-trunk">32</span></label>
      <input id="trunk_lean_deg" type="range" min="10" max="70" step="1" value="32" />
      <label>Asymmetry Ratio <span class="val" id="v-asym">0.00</span></label>
      <input id="asymmetry_ratio" type="range" min="-1" max="1" step="0.05" value="0" />
      <label>Body Scale <span class="val" id="v-scale">1.00</span></label>
      <input id="body_scale" type="range" min="0.85" max="1.20" step="0.01" value="1.00" />
    </div>

    <div class="card">
      <h2>3D Body &amp; Optical Beams</h2>
      <label class="check"><input type="checkbox" id="show_fbx" /> Realistic Human (FBX/DAE)</label>
      <label class="check"><input type="checkbox" id="show_capsules" checked /> 3D Articulated Figure (Shoulders + Arms)</label>
      <label class="check"><input type="checkbox" id="show_primary" checked /> Primary Grid Rays (256)</label>
      <label class="check"><input type="checkbox" id="show_diagonal" checked /> Diagonal Offset Rays (300)</label>
      <label class="check"><input type="checkbox" id="show_clear" checked /> Show Clear Rays (Cyan/Green)</label>
      <label>Sensor Ablation (Active Beams)</label>
      <select id="ablation_keep">
        <option value="1.0">100% (556 beams)</option>
        <option value="0.5">50% (278 beams)</option>
        <option value="0.25">25% (139 beams)</option>
      </select>
      <div style="margin-top:8px;">
        <button class="primary" id="btn-apply">Update Simulation</button>
      </div>
    </div>
  </aside>

  <main>
    <div id="canvas-wrap"></div>
    <div class="hud" id="hud">Loading 3D corridor...</div>
    <div class="transport">
      <button id="btn-play">Pause</button>
      <button class="primary" id="btn-resim">Re-simulate</button>
      <label class="check" style="margin:0;white-space:nowrap;"><input type="checkbox" id="auto_next" /> Auto-Next</label>
      <input id="scrubber" type="range" min="0" max="119" value="0" style="flex:1" />
      <span id="frame-label" style="font-size:12px;min-width:66px;text-align:right;">0 / 119</span>
      <select id="speed" style="width:72px;">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1.0x</option>
        <option value="2">2.0x</option>
      </select>
    </div>
  </main>

  <aside class="right">
    <div class="card">
      <h2>Assessment (GT vs Markerless ML)</h2>
      <div style="font-size:12px;margin-bottom:6px;">
        GT Class: <span class="badge" id="gt-class">—</span>
        &nbsp;Pred: <span class="badge" id="pred-class">—</span>
      </div>
      <div id="ml-status" style="font-size:11px;color:var(--muted);margin-bottom:6px;"></div>
      <table>
        <thead><tr><th>Target</th><th class="num">GT</th><th class="num">Pred</th></tr></thead>
        <tbody id="targets-body"></tbody>
      </table>
    </div>

    <div class="card">
      <h2>16×16 Primary Occlusion Grid</h2>
      <canvas id="heatmap" width="16" height="16"></canvas>
      <div id="sil-stats" style="font-size:11px;color:var(--muted);margin-top:6px;"></div>
    </div>
  </aside>

  <script type="importmap">
    {
      "imports": {
        "three": "https://unpkg.com/three@0.162.0/build/three.module.js",
        "three/addons/": "https://unpkg.com/three@0.162.0/examples/jsm/"
      }
    }
  </script>
  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
    import { ColladaLoader } from 'three/addons/loaders/ColladaLoader.js';
    import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';

    const wrap = document.getElementById('canvas-wrap');
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(wrap.clientWidth, wrap.clientHeight);
    wrap.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f17);

    const camera = new THREE.PerspectiveCamera(48, wrap.clientWidth / wrap.clientHeight, 0.05, 50);
    camera.position.set(2.9, 1.8, 2.7);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(1.0, 0.85, 0.0);
    controls.update();

    scene.add(new THREE.AmbientLight(0xffffff, 0.6));
    scene.add(new THREE.HemisphereLight(0xddeeff, 0x223344, 0.75));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.25);
    dirLight.position.set(3, 5, 4);
    scene.add(dirLight);
    const fillLight = new THREE.DirectionalLight(0x88bbff, 0.5);
    fillLight.position.set(-3, 2, -3);
    scene.add(fillLight);

    // State
    let staticScene = null;
    let simData = null;
    let frameIdx = 0;
    let playing = true;
    let lastTick = performance.now();

    // 3D objects
    let rayLines = null;
    let rayColorsAttr = null;
    const capsuleGroup = new THREE.Group();
    scene.add(capsuleGroup);
    const capsuleMeshes = [];
    const extraLimbMeshes = [];
    const jointMeshes = [];
    const extraJointMeshes = [];
    let headMesh = null;

    // MakeHuman FBX model + bone map
    let fbxRoot = null;
    const boneMap = {};
    const boneList = [];

    function makeWall(panel, colorHex) {
      const geo = new THREE.BoxGeometry(0.025, panel.height, panel.depth);
      const mat = new THREE.MeshStandardMaterial({
        color: colorHex, transparent: true, opacity: 0.22, roughness: 0.4
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(...panel.center);
      scene.add(mesh);

      const nodeGeo = new THREE.SphereGeometry(0.011, 8, 8);
      const nodeMat = new THREE.MeshBasicMaterial({ color: colorHex });
      const inst = new THREE.InstancedMesh(nodeGeo, nodeMat, panel.nodes.length);
      const dummy = new THREE.Object3D();
      panel.nodes.forEach((p, idx) => {
        dummy.position.set(p[0], p[1], p[2]);
        dummy.updateMatrix();
        inst.setMatrixAt(idx, dummy.matrix);
      });
      scene.add(inst);
    }

    function initRoom(data) {
      staticScene = data;
      const grid = new THREE.GridHelper(4.0, 20, 0x2d3b55, 0x1b2434);
      grid.position.set(data.corridor_width / 2, 0.0, 0.0);
      scene.add(grid);

      makeWall(data.wall_a, 0x00c8ff);
      makeWall(data.wall_b, 0x7c5cff);

      // Build 556 ray segments
      const n = data.n_rays;
      const pos = new Float32Array(n * 6);
      const col = new Float32Array(n * 6);
      for (let i = 0; i < n; i++) {
        const o = data.ray_origins[i];
        const e = data.ray_ends[i];
        pos[i*6+0]=o[0]; pos[i*6+1]=o[1]; pos[i*6+2]=o[2];
        pos[i*6+3]=e[0]; pos[i*6+4]=e[1]; pos[i*6+5]=e[2];
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      rayColorsAttr = new THREE.BufferAttribute(col, 3);
      geo.setAttribute('color', rayColorsAttr);
      const mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.25 });
      rayLines = new THREE.LineSegments(geo, mat);
      scene.add(rayLines);
    }

    function initBody(segments) {
      capsuleMeshes.forEach(m => capsuleGroup.remove(m));
      extraLimbMeshes.forEach(m => capsuleGroup.remove(m));
      jointMeshes.forEach(m => capsuleGroup.remove(m));
      extraJointMeshes.forEach(m => capsuleGroup.remove(m));
      if (headMesh) capsuleGroup.remove(headMesh);
      capsuleMeshes.length = 0;
      extraLimbMeshes.length = 0;
      jointMeshes.length = 0;
      extraJointMeshes.length = 0;

      const bodyMat = new THREE.MeshStandardMaterial({
        color: 0x5c9eff, roughness: 0.42, metalness: 0.12
      });
      const jointMat = new THREE.MeshStandardMaterial({ color: 0xffe066, roughness: 0.3 });

      segments.forEach(seg => {
        const geo = new THREE.CylinderGeometry(seg.radius, seg.radius, 1.0, 16);
        const mesh = new THREE.Mesh(geo, bodyMat);
        mesh.userData = seg;
        capsuleGroup.add(mesh);
        capsuleMeshes.push(mesh);
      });

      // Extra anatomical limbs: shoulders, pelvis bar, neck, upper arms, forearms, feet
      const extraSpecs = [
        { key: 'SHOULDER_BAR', r: 0.068 },
        { key: 'PELVIS_BAR', r: 0.075 },
        { key: 'NECK', r: 0.050 },
        { key: 'L_UPPERARM', r: 0.048 },
        { key: 'R_UPPERARM', r: 0.048 },
        { key: 'L_FOREARM', r: 0.038 },
        { key: 'R_FOREARM', r: 0.038 },
        { key: 'L_FOOT', r: 0.045 },
        { key: 'R_FOOT', r: 0.045 },
      ];
      extraSpecs.forEach(spec => {
        const geo = new THREE.CylinderGeometry(spec.r, spec.r, 1.0, 14);
        const mesh = new THREE.Mesh(geo, bodyMat);
        mesh.userData = spec;
        capsuleGroup.add(mesh);
        extraLimbMeshes.push(mesh);
      });

      for (let i = 0; i < 8; i++) {
        const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.038, 12, 12), jointMat);
        capsuleGroup.add(mesh);
        jointMeshes.push(mesh);
      }

      // Shoulders (2), Elbows (2), Hands (2)
      [0.052, 0.052, 0.036, 0.036, 0.044, 0.044].forEach((r, idx) => {
        const mat = idx >= 4 ? bodyMat : jointMat;
        const mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 12), mat);
        capsuleGroup.add(mesh);
        extraJointMeshes.push(mesh);
      });

      headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.095, 18, 18), bodyMat);
      capsuleGroup.add(headMesh);
      capsuleGroup.visible = document.getElementById('show_capsules').checked;
    }

    let modelLabel = 'Capsules';
    function setupHumanModel(obj, label) {
      fbxRoot = obj;
      let meshCount = 0;
      obj.traverse(child => {
        if (child.isMesh) {
          meshCount++;
          child.visible = true;
          child.castShadow = true;
          child.receiveShadow = true;
          child.frustumCulled = false;
          const mats = Array.isArray(child.material) ? child.material : [child.material];
          mats.forEach(m => {
            if (m) {
              m.visible = true;
              m.transparent = false;
              m.opacity = 1.0;
              m.depthWrite = true;
              m.side = THREE.DoubleSide;
              if (m.roughness !== undefined) m.roughness = Math.max(m.roughness, 0.55);
              m.needsUpdate = true;
            }
          });
        }
        if (child.isBone) {
          boneMap[child.name.toLowerCase()] = child;
          child.userData.restQuat = child.quaternion.clone();
          child.userData.restPos = child.position.clone();
          boneList.push(child);
        }
      });
      obj.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(obj);
      const height = Math.max(box.max.y - box.min.y, 0.01);
      obj.scale.multiplyScalar(1.68 / height);
      obj.updateMatrixWorld(true);
      modelLabel = `${label} [${meshCount}m/${boneList.length}b]`;
      scene.add(obj);
      obj.visible = document.getElementById('show_fbx').checked;
    }

    function loadHumanModel(fbxUrl, daeUrl) {
      if (fbxUrl) {
        return new Promise(resolve => {
          const loader = new FBXLoader();
          loader.setResourcePath('/assets/textures/');
          loader.load(fbxUrl, obj => {
            setupHumanModel(obj, 'FBX (exports.fbx)');
            resolve();
          }, undefined, err => {
            console.warn('FBX load failed, trying DAE:', err);
            loadHumanModel(null, daeUrl).then(resolve);
          });
        });
      }
      if (daeUrl) {
        return new Promise(resolve => {
          const loader = new ColladaLoader();
          loader.load(daeUrl, collada => {
            setupHumanModel(collada.scene, 'DAE (exports.dae)');
            resolve();
          }, undefined, err => {
            console.warn('DAE load failed, falling back to capsules:', err);
            document.getElementById('show_fbx').checked = false;
            document.getElementById('show_capsules').checked = true;
            capsuleGroup.visible = true;
            resolve();
          });
        });
      }
      document.getElementById('show_fbx').checked = false;
      document.getElementById('show_capsules').checked = true;
      capsuleGroup.visible = true;
      return Promise.resolve();
    }

    function aimBoneToTarget(bone, childBone, targetDirWorld) {
      if (!bone || !childBone) return;
      bone.updateMatrixWorld(true);
      const p0 = new THREE.Vector3();
      const p1 = new THREE.Vector3();
      bone.getWorldPosition(p0);
      childBone.getWorldPosition(p1);
      const curDir = p1.sub(p0);
      if (curDir.lengthSq() < 1e-8 || targetDirWorld.lengthSq() < 1e-8) return;
      curDir.normalize();
      const tgt = targetDirWorld.clone().normalize();
      const deltaWorld = new THREE.Quaternion().setFromUnitVectors(curDir, tgt);

      const parentQuat = new THREE.Quaternion();
      if (bone.parent) bone.parent.getWorldQuaternion(parentQuat);
      const curWorldQuat = new THREE.Quaternion();
      bone.getWorldQuaternion(curWorldQuat);

      const newWorldQuat = deltaWorld.multiply(curWorldQuat);
      bone.quaternion.copy(parentQuat.invert().multiply(newWorldQuat));
      bone.updateMatrixWorld(true);
    }

    function updateFBXHuman(joints) {
      if (!fbxRoot) return;
      fbxRoot.visible = document.getElementById('show_fbx').checked;
      if (!fbxRoot.visible) return;

      // Reset pose to rest before applying frame rotations
      for (const b of boneList) {
        b.quaternion.copy(b.userData.restQuat);
        b.position.copy(b.userData.restPos);
      }
      fbxRoot.position.set(0, 0, 0);
      fbxRoot.rotation.set(0, 0, 0);
      fbxRoot.updateMatrixWorld(true);

      // Canonical joints: 0:PELVIS, 1:L_HIP, 2:R_HIP, 3:L_KNEE, 4:R_KNEE, 5:L_ANKLE, 6:R_ANKLE, 7:TRUNK
      const v = i => new THREE.Vector3(...joints[i]);
      const pelvisTgt = v(0), lHip = v(1), rHip = v(2), lKnee = v(3), rKnee = v(4), lAnk = v(5), rAnk = v(6), trunk = v(7);

      // Patient facing direction (yaw) from hip lateral vector
      const lat = new THREE.Vector3().subVectors(lHip, rHip).setY(0).normalize();
      const fwd = new THREE.Vector3().crossVectors(lat, UP).normalize();
      const yaw = Math.atan2(fwd.x, fwd.z);
      fbxRoot.rotation.y = yaw;
      fbxRoot.updateMatrixWorld(true);

      // Align FBX pelvis bone world position to PELVIS joint
      const pelvisBone = boneMap['pelvis'];
      if (pelvisBone) {
        const curPelvis = new THREE.Vector3();
        pelvisBone.getWorldPosition(curPelvis);
        fbxRoot.position.add(new THREE.Vector3().subVectors(pelvisTgt, curPelvis));
        fbxRoot.updateMatrixWorld(true);
      }

      // Spine / trunk lean
      const spineDir = new THREE.Vector3().subVectors(trunk, pelvisTgt);
      aimBoneToTarget(boneMap['spine_01'], boneMap['spine_03'] || boneMap['neck_01'], spineDir);

      // Legs: thigh -> calf -> foot
      aimBoneToTarget(boneMap['thigh_l'], boneMap['calf_l'], new THREE.Vector3().subVectors(lKnee, lHip));
      aimBoneToTarget(boneMap['calf_l'], boneMap['foot_l'], new THREE.Vector3().subVectors(lAnk, lKnee));
      aimBoneToTarget(boneMap['thigh_r'], boneMap['calf_r'], new THREE.Vector3().subVectors(rKnee, rHip));
      aimBoneToTarget(boneMap['calf_r'], boneMap['foot_r'], new THREE.Vector3().subVectors(rAnk, rKnee));

      // Shoulders, arms & hands: natural squat balance (arms lower at standing, raise forward at depth)
      const squatDepth = THREE.MathUtils.clamp((0.92 - pelvisTgt.y) / 0.35, 0, 1);
      const armFwd = 0.15 + 0.85 * squatDepth;
      const armDown = -0.95 + 0.55 * squatDepth;
      const lArmDir = new THREE.Vector3().addScaledVector(fwd, armFwd).addScaledVector(lat, 0.18).addScaledVector(UP, armDown).normalize();
      const rArmDir = new THREE.Vector3().addScaledVector(fwd, armFwd).addScaledVector(lat, -0.18).addScaledVector(UP, armDown).normalize();
      aimBoneToTarget(boneMap['upperarm_l'], boneMap['lowerarm_l'], lArmDir);
      aimBoneToTarget(boneMap['upperarm_r'], boneMap['lowerarm_r'], rArmDir);
      const lForeDir = new THREE.Vector3().addScaledVector(fwd, armFwd + 0.35).addScaledVector(lat, 0.08).addScaledVector(UP, armDown + 0.25 * squatDepth).normalize();
      const rForeDir = new THREE.Vector3().addScaledVector(fwd, armFwd + 0.35).addScaledVector(lat, -0.08).addScaledVector(UP, armDown + 0.25 * squatDepth).normalize();
      aimBoneToTarget(boneMap['lowerarm_l'], boneMap['hand_l'], lForeDir);
      aimBoneToTarget(boneMap['lowerarm_r'], boneMap['hand_r'], rForeDir);
    }

    const UP = new THREE.Vector3(0, 1, 0);
    function updateFrame(t) {
      if (!simData || !staticScene) return;
      frameIdx = t;
      document.getElementById('scrubber').value = t;
      document.getElementById('frame-label').textContent = `${t} / ${simData.animation.n_frames - 1}`;

      const joints = simData.animation.joints_world[t];
      updateFBXHuman(joints);
      capsuleGroup.visible = document.getElementById('show_capsules').checked;
      joints.forEach((p, idx) => jointMeshes[idx].position.set(p[0], p[1], p[2]));
      const hd = simData.animation.head_world[t];
      headMesh.position.set(hd[0], hd[1], hd[2]);

      const placeLimb = (mesh, pA, pB) => {
        const dir = new THREE.Vector3().subVectors(pB, pA);
        const len = Math.max(dir.length(), 1e-4);
        mesh.position.copy(pA).add(pB).multiplyScalar(0.5);
        mesh.scale.set(1, len, 1);
        mesh.quaternion.setFromUnitVectors(UP, dir.normalize());
      };

      capsuleMeshes.forEach(mesh => {
        const seg = mesh.userData;
        placeLimb(mesh, new THREE.Vector3(...joints[seg.proximal]), new THREE.Vector3(...joints[seg.distal]));
      });

      const anim = simData.animation;
      const lSh = new THREE.Vector3(...anim.l_shoulder_world[t]);
      const rSh = new THREE.Vector3(...anim.r_shoulder_world[t]);
      const lEl = new THREE.Vector3(...anim.l_elbow_world[t]);
      const rEl = new THREE.Vector3(...anim.r_elbow_world[t]);
      const lHa = new THREE.Vector3(...anim.l_hand_world[t]);
      const rHa = new THREE.Vector3(...anim.r_hand_world[t]);
      const lFt = new THREE.Vector3(...anim.l_foot_world[t]);
      const rFt = new THREE.Vector3(...anim.r_foot_world[t]);
      const hdV = new THREE.Vector3(...anim.head_world[t]);

      const ptsMap = {
        SHOULDER_BAR: [lSh, rSh],
        PELVIS_BAR: [new THREE.Vector3(...joints[1]), new THREE.Vector3(...joints[2])],
        NECK: [new THREE.Vector3(...joints[7]), hdV],
        L_UPPERARM: [lSh, lEl],
        R_UPPERARM: [rSh, rEl],
        L_FOREARM: [lEl, lHa],
        R_FOREARM: [rEl, rHa],
        L_FOOT: [new THREE.Vector3(...joints[5]), lFt],
        R_FOOT: [new THREE.Vector3(...joints[6]), rFt],
      };
      extraLimbMeshes.forEach(mesh => {
        const pair = ptsMap[mesh.userData.key];
        if (pair) placeLimb(mesh, pair[0], pair[1]);
      });

      [lSh, rSh, lEl, rEl, lHa, rHa].forEach((p, idx) => {
        if (extraJointMeshes[idx]) extraJointMeshes[idx].position.copy(p);
      });

      // Update rays
      const showPrimary = document.getElementById('show_primary').checked;
      const showDiag = document.getElementById('show_diagonal').checked;
      const showClear = document.getElementById('show_clear').checked;
      const blocked = simData.sensor.blocked[t];
      const beamMask = simData.sensor.beam_mask;
      const col = rayColorsAttr.array;

      let blockedCount = 0;
      for (let i = 0; i < staticScene.n_rays; i++) {
        const isPrim = staticScene.is_primary[i];
        const vis = beamMask[i] === 1 && ((isPrim && showPrimary) || (!isPrim && showDiag));
        const isBlk = blocked[i] === 1;
        if (isBlk) blockedCount++;
        let r = 0, g = 0, b = 0;
        if (vis && isBlk) {
          r = 1.0; g = 0.24; b = 0.16;
        } else if (vis && showClear) {
          r = 0.0; g = 0.72; b = 0.52;
        }
        col[i*6+0]=r; col[i*6+1]=g; col[i*6+2]=b;
        col[i*6+3]=r; col[i*6+4]=g; col[i*6+5]=b;
      }
      rayColorsAttr.needsUpdate = true;

      // Update 16x16 heatmap
      const hm = document.getElementById('heatmap').getContext('2d');
      const grid = simData.sensor.grid[t];
      const img = hm.createImageData(16, 16);
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 16; c++) {
          const val = grid[15 - r][c]; // flip Y so top is up
          const idx = (r * 16 + c) * 4;
          img.data[idx+0] = val ? 255 : 16;
          img.data[idx+1] = val ? 77 : 28;
          img.data[idx+2] = val ? 66 : 42;
          img.data[idx+3] = 255;
        }
      }
      hm.putImageData(img, 0, 0);

      const sil = simData.sensor.silhouette[t];
      document.getElementById('sil-stats').textContent =
        `Blocked rays: ${blockedCount}/${simData.meta.active_beams} | Grid count: ${sil[0].toFixed(0)} | y_top: ${sil[3].toFixed(2)}m`;
      document.getElementById('hud').textContent =
        `${simData.meta.mode.toUpperCase()} | ${simData.meta.class_name} | ${simData.meta.subject_id} | ${simData.meta.source} | Frame ${t}`;
    }

    function updateTelemetry(data) {
      document.getElementById('gt-class').textContent = data.ground_truth.class_name;
      const pred = data.prediction;
      const predEl = document.getElementById('pred-class');
      predEl.textContent = pred.model_loaded ? pred.predicted_class : 'N/A (no ckpt)';
      predEl.className = 'badge' + (pred.model_loaded && pred.predicted_class !== data.ground_truth.class_name ? ' warn' : '');
      document.getElementById('ml-status').textContent = pred.model_loaded
        ? 'Markerless ML inference active (sensor-only)'
        : `Sensor stream active (${pred.status})`;

      const tbody = document.getElementById('targets-body');
      tbody.innerHTML = '';
      data.ground_truth.target_names.forEach(name => {
        const gt = data.ground_truth.targets[name];
        const pr = pred.model_loaded && pred.predicted_targets ? pred.predicted_targets[name].toFixed(2) : '—';
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>${name}</td><td class="num">${gt.toFixed(2)}</td><td class="num">${pr}</td>`;
        tbody.appendChild(tr);
      });
    }

    async function runSim(randomize = false) {
      const payload = {
        mode: document.getElementById('mode').value,
        class_name: document.getElementById('class_name').value,
        split: document.getElementById('split').value,
        sample_index: parseInt(document.getElementById('sample_index').value || '0', 10),
        randomize: Boolean(randomize),
        squat_depth_deg: parseFloat(document.getElementById('squat_depth_deg').value),
        knee_valgus_deg: parseFloat(document.getElementById('knee_valgus_deg').value),
        trunk_lean_deg: parseFloat(document.getElementById('trunk_lean_deg').value),
        asymmetry_ratio: parseFloat(document.getElementById('asymmetry_ratio').value),
        body_scale: parseFloat(document.getElementById('body_scale').value),
        ablation_keep: parseFloat(document.getElementById('ablation_keep').value),
      };
      const res = await fetch('/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      simData = await res.json();
      if (simData.meta && simData.meta.sample_index !== undefined) {
        document.getElementById('sample_index').value = simData.meta.sample_index;
      }
      if (capsuleMeshes.length === 0) initBody(simData.animation.segments);
      updateTelemetry(simData);
      if (randomize) {
        frameIdx = 0;
        playing = true;
        document.getElementById('btn-play').textContent = 'Pause';
      }
      updateFrame(frameIdx % simData.animation.n_frames);
    }

    // Bind sliders & buttons
    const sliderLabels = [
      ['squat_depth_deg', 'v-depth', 0],
      ['knee_valgus_deg', 'v-valgus', 0],
      ['trunk_lean_deg', 'v-trunk', 0],
      ['asymmetry_ratio', 'v-asym', 2],
      ['body_scale', 'v-scale', 2],
    ];
    sliderLabels.forEach(([id, lbl, dec]) => {
      const el = document.getElementById(id);
      el.addEventListener('input', () => {
        document.getElementById(lbl).textContent = parseFloat(el.value).toFixed(dec);
      });
      el.addEventListener('change', () => runSim(false));
    });
    ['mode', 'class_name', 'split'].forEach(id => {
      document.getElementById(id).addEventListener('change', () => runSim(true));
    });
    ['sample_index', 'ablation_keep'].forEach(id => {
      document.getElementById(id).addEventListener('change', () => runSim(false));
    });
    document.getElementById('btn-random-sample').addEventListener('click', () => runSim(true));
    document.getElementById('btn-resim').addEventListener('click', () => runSim(true));
    ['show_fbx', 'show_capsules', 'show_primary', 'show_diagonal', 'show_clear'].forEach(id => {
      document.getElementById(id).addEventListener('change', () => updateFrame(frameIdx));
    });
    document.getElementById('btn-apply').addEventListener('click', () => runSim(true));
    document.getElementById('btn-play').addEventListener('click', () => {
      playing = !playing;
      document.getElementById('btn-play').textContent = playing ? 'Pause' : 'Play';
    });
    document.getElementById('scrubber').addEventListener('input', e => {
      playing = false;
      document.getElementById('btn-play').textContent = 'Play';
      updateFrame(parseInt(e.target.value, 10));
    });

    window.addEventListener('resize', () => {
      camera.aspect = wrap.clientWidth / wrap.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(wrap.clientWidth, wrap.clientHeight);
    });

    function animate(now) {
      requestAnimationFrame(animate);
      if (playing && simData) {
        const fps = (simData.meta.fps || 30) * parseFloat(document.getElementById('speed').value);
        if (now - lastTick >= 1000 / fps) {
          lastTick = now;
          const next = frameIdx + 1;
          if (next >= simData.animation.n_frames) {
            if (document.getElementById('auto_next').checked) {
              playing = false;
              runSim(true);
            } else {
              playing = false;
              document.getElementById('btn-play').textContent = 'Play';
            }
          } else {
            updateFrame(next);
          }
        }
      }
      renderer.render(scene, camera);
    }

    // Boot
    fetch('/api/scene').then(r => r.json()).then(async data => {
      initRoom(data);
      await loadHumanModel(data.fbx_url, data.dae_url);
      await runSim(true);
      requestAnimationFrame(animate);
    });
  </script>
</body>
</html>
"""


def make_handler(backend: SimulationBackend):
    scene_payload = backend.scene.to_scene_dict()
    scene_payload["has_dae"] = backend.dae_path is not None
    scene_payload["dae_url"] = "/assets/human.dae" if backend.dae_path is not None else None
    scene_payload["has_fbx"] = backend.fbx_path is not None
    scene_payload["fbx_url"] = "/assets/human.fbx" if backend.fbx_path is not None else None
    scene_bytes = json.dumps(scene_payload).encode("utf-8")
    html_bytes = HTML_PAGE.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # keep console clean

        def _send_file(self, file_path: Path, content_type: Optional[str] = None) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = file_path.read_bytes()
            ctype = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            req_path = unquote(self.path.split("?", 1)[0])
            if req_path == "/" or req_path == "/index.html":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif req_path == "/api/scene":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(scene_bytes)))
                self.end_headers()
                self.wfile.write(scene_bytes)
            elif req_path == "/assets/human.dae" and backend.dae_path is not None:
                self._send_file(backend.dae_path, "model/vnd.collada+xml")
            elif req_path == "/assets/human.fbx" and backend.fbx_path is not None:
                self._send_file(backend.fbx_path, "application/octet-stream")
            elif req_path.startswith("/assets/textures/") and backend.textures_dir is not None:
                tex_name = req_path.replace("\\", "/").split("/")[-1]
                self._send_file(backend.textures_dir / tex_name)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/simulate":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            params = json.loads(raw.decode("utf-8"))
            result = backend.run_simulation(params)
            body = json.dumps(result).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 3D Optical Break-Beam Corridor Simulation")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fbx-path", type=Path, default=DEFAULT_FBX_PATH, help="Path to MakeHuman FBX model")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--headless-check", action="store_true", help="Run one simulation cycle and exit")
    args = parser.parse_args()

    backend = SimulationBackend(fbx_path=args.fbx_path)
    if args.headless_check:
        res = backend.run_simulation({"mode": "parametric", "class_name": "optimal"})
        print(
            f"[headless-check] class={res['meta']['class_name']}, "
            f"frames={res['animation']['n_frames']}, "
            f"active_beams={res['meta']['active_beams']}/{res['meta']['total_beams']}"
        )
        return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    url = f"http://{args.host}:{args.port}"
    print(f"3D Optical Corridor Simulation running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down simulation server.")
        server.server_close()


if __name__ == "__main__":
    main()
