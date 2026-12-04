# AGENTS.md — guide for agents working on this repo

## Project
GraphChem3D: a GATv2 model predicting per-bond local geometry (distance r, polar θ, relative azimuth Δφ) from a
molecular graph, then reconstructing 3D coordinates (BFS placement → multi-start averaging → L-BFGS refinement).
Paper under major revision at J. Cheminformatics. Reviews: `papers/review.pdf`, `papers/report 1.pdf`.

**Current task:** code fixes so all results can be rerun. Read `PLAN.md` (why/what) and `TODO.md` (checklist) first.
Scope is code only; do not edit the manuscript.

## Layout
- `src/utils/` — `dataset.py` (streaming CSV dataset, subgraph extraction, k-fold), `geometry.py` (local frames,
  neighbour sort keys, Δφ), `model.py` (LocalGeometryGNN), `loss.py`, `metrics.py`, `checkpoint.py`, `config.py`
- `src/train/` — `train_model.py` (entry), `train_loop.py`
- `src/reconstruction/` — `reconstruction.py` (all phases), `molecules.py` (hand-built test molecules/polymers),
  `reconstruct_polymer_time.py` (timing)
- `src/metrics_calculation.py` — bond/angle error tables
- `src/simulation/geom_relaxation_mass.py` — Quantum ESPRESSO relaxation driver (HPC)
- `Database_final/` — 20 CSVs, ~9.5k molecules (PubChem graph + PBE geometry + atom mapping)
- `config/config.yaml`, `models/best_model.pt`

## Commands
- Env: `uv sync`
- Train: `uv run python -m src.train.train_model` (uses `config/config.yaml`)
- Reconstruct: `uv run python -m src.reconstruction.reconstruction`
- Metrics: `uv run python src/metrics_calculation.py --root <out> --csv-dir Database_final --checkpoint models/best_model.pt`

## Rules
- One TODO item per commit; tick it in `TODO.md` in the same commit.
- Never evaluate on data used for training or model selection. All train/val/test membership comes from
  `splits/*.json` (once WS0 is done), never from ad-hoc shuffles or Python `hash()`.
- Keep old behaviour reachable behind config flags (e.g. `loss.phi_loss: linear`) so v1 numbers can be reproduced.
- Timings: same machine, report CPU/GPU separately, warm-up first, ≥3 repeats, include every phase that produces the
  final structure. Never extrapolate beyond measured sizes.
- Report all categories in result tables (full tables to CSV for the SI); no hand-picked rows.
- Do not change line endings inside a content commit (CRLF normalisation is its own commit).
- DFT/HPC jobs (WS6) and long retrains: ask the user before launching.
- Keep emails/personal details out of code, logs and outputs.

## Known pitfalls (see PLAN.md §1)
- `hash(str)` is randomised per process → splits not reproducible (F1).
- Δφ loss is not periodic (F3).
- Phase 1 azimuth uses an arbitrary frame axis; torsions are not predicted (F4).
- Figures/timing currently call Phase 1 only (F5, F6).
- `create_graph_data` is O(molecule size) per bond query (F7).
- `use_chirality` is on but chirality is never populated (F9).
