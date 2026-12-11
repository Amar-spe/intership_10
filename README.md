# knee-rehab-optical

Synthetic Optical Sensor Simulation and AI-Based Exercise Error Detection for Knee Rehabilitation
(scoped to the deep squat; reference movements from UI-PRMD and PHYTMO).

## Layout

```
knee-rehab-optical/
├── pyproject.toml
├── requirements.txt
├── README.md
├── .gitignore
├── configs/
│   └── default.yaml                 # corridor / exercise / datasets / synthetic / training / sim
├── data/
│   ├── raw/        (UI-PRMD, PHYTMO go here; git-ignored)
│   ├── processed/  (harmonised skeletons)
│   └── synthetic/  (generated shards)
├── src/kneerehab/
│   ├── __init__.py
│   ├── sensor_corridor.py           # [DONE] shared two-wall geometry, kinematics, beams, features
│   ├── config.py                    # [DONE] yaml loader, seeding
│   ├── datasets/                    # [Step 2] uiprmd.py, phytmo.py, harmonize.py
│   ├── synthetic/                   # [Step 3] error_modes.py, generator.py, augment.py
│   ├── training/                    # [Step 4] dataset.py, models.py, train.py, evaluate.py
│   └── simulation/                  # [Step 5] app.py, inference.py
├── scripts/                         # thin CLI wrappers (generate_dataset.py, train.py, run_simulation.py)
└── tests/
    └── test_sensor_corridor.py
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                 # core + tests
pip install -e ".[train,sim,dev]"       # everything (on DGX B200 install a CUDA 12.8+ torch build first)
pytest -q
python src/kneerehab/sensor_corridor.py   # dataset-free end-to-end self-test
```

## Rule that keeps training and live sim identical

Only `sensor_corridor.py` contains ray, occlusion, angle, or angular-difference formulas.
The generator and the live simulation both call `OpticalCorridor.observe(...)` and
`compute_joint_angles(...)` / `compute_angular_difference_features(...)`; the corridor is
configured from the same `corridor:` block of `configs/default.yaml`.
