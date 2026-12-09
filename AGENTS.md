# AGENTS.md — guide for agents working on this repo

## Project
GraphChem3D: a GATv2 model predicting per-bond local geometry (distance r, polar θ, relative azimuth Δφ) from a
molecular graph, then reconstructing 3D coordinates (BFS placement → multi-start averaging → L-BFGS refinement).
Paper under major revision at J. Cheminformatics. Reviews: `papers/review.pdf`, `papers/report 1.pdf`.

**Current task:** a clean full rerun with the names below (code ready 2026-12-09; nothing rerun yet). **Paper setup:** model `graphchem3d` (= `config/config.yaml`: distance prior + stereo input + LayerNorm + linear distance correction; trained earlier as `runs/x_stereo_ln`), reconstruction `src/reconstruction/pipeline.py --pipeline full` (placement + refinement; with stereo tags the refinement keeps stereocentres, `stereo_strict`, F42), planarity restraint **off** by default (`--planarity` / `w_planar=PLANARITY_WEIGHT` to add it; user decision 2026-12-09), stereo passed when known. Names: no v1/v2 or a–f letters; old names only in PLAN.md history and old `runs/` folders. Read `PLAN.md` (why/what) and `TODO.md` (checklist) first; `HUMAN_TODO.md` lists the decisions a person signs off.
Scope is code only; do not edit the manuscript.

## Layout
- `src/utils/` — `dataset.py` (streaming CSV dataset, subgraph extraction, k-fold), `geometry.py` (local frames,
  neighbour sort keys, Δφ), `model.py` (LocalGeometryGNN), `loss.py`, `metrics.py`, `checkpoint.py`, `config.py`
- `src/train/` — `train_model.py` (entry), `train_loop.py`
- `src/reconstruction/` — `reconstruction.py` (original code; also `load_trained_model`), `molecules.py` (hand-built test molecules/polymers)
- `src/reconstruction/pipeline.py` — the pipeline: batched predictions, anchored placement, refinement, SMILES CLI
  (`reconstruct_v2.py` is a shim to it); `src/evaluation/methods.py` — method names used in every result table
- `src/data/make_split.py` — fixed CID split; `src/experiments/` — `run_matrix` (every training run), `quick_check`
- `src/evaluation/` — `local_metrics.py` (per-bond errors, test/val), `global_eval.py` (RMSD/validity/MMFF vs
  ETKDG), `validity.py`, `molio.py` (graph→RDKit), `bond_reference.py`
- `src/benchmark/` — `run_benchmark.py`, `plot.py` (Fig. 6 replacement); `src/analysis/` — dataset stats, DFT pilot
- `tests/test_permutation_invariance.py`; `splits/` (split + bond reference); `runs/`, `results/` (outputs)
- `archive/` — code no longer used (original metrics/timing scripts, tuning scripts, chunks, old summaries); see `archive/README.md`
- `src/simulation/geom_relaxation_mass.py` — Quantum ESPRESSO relaxation driver (HPC)
- `Database_final/` — 20 CSVs, ~9.5k molecules (PubChem graph + PBE geometry + atom mapping)
- `config/config.yaml`, `models/best_model.pt`

## Commands
- Env: `uv sync` (uv was installed to `~/.local/bin/uv`; RDKit + imageio are now dependencies)
- Fixed split (once): `uv run python -m src.data.make_split` → `splits/split_seed42.json`
- Train one config: `CONFIG_FILE=config/config.yaml uv run python -m src.train.train_model`
- **Everything, in stages:** `scripts/run_all.sh data|train|ladder|extra|val|test|benchmark|examples` (test needs `CONFIRM_TEST=1`)
- Training runs: `uv run python -m src.experiments.run_matrix --list`; `--only graphchem3d`; `--set ladder|variants|plateau|cv` → `runs/<name>/`
- Evaluate runs: `UV=uv scripts/evaluate_runs.sh val|test <run> ...` → `results/{local,global}/<split>/<run>/`
- Whole molecules: `global_eval --methods graphchem3d graphchem3d_planarity graphchem3d_placement etkdg etkdg_mmff [--stereo]`
- Final-structure geometry vs DFT (all methods) + RMSD by flexibility: `uv run python -m src.evaluation.structure_geometry --checkpoint ... --split test --global-csv results/global/test/<run>/global_eval.csv --out results/structure/test/<run>`
- Reconstruct from SMILES: `uv run python -m src.reconstruction.pipeline --smiles "..." --checkpoint runs/graphchem3d/checkpoints/best_model.pt --out x.xyz [--planarity]` (`--pipeline full` default; `placement`, `dg`, `auto` = dg ≤ 250 bonds); @/@@ go to the model (`--no-stereo` to ignore)
- Figure molecules: `uv run python src/reconstruction/reconstruct_<name>.py --checkpoint ... --pipeline full|placement|dg|auto|original [--planarity]`
- Benchmark (machine otherwise idle!): `uv run python -m src.benchmark.run_benchmark --checkpoint runs/graphchem3d/checkpoints/best_model.pt --device cpu|cuda --threads 1 --out results/benchmark/<device>`
  then `uv run python -m src.benchmark.plot <csv> --out <dir>`
- Uncertainty / error analysis: `uv run python -m src.evaluation.uncertainty_eval --local ... [--global-csv ...]`, `uv run python -m src.analysis.error_by_class --global-csv ... --split val`
- Dataset stats: `uv run python -m src.analysis.dataset_stats`; bond reference: `uv run python -m src.evaluation.bond_reference`
- DFT pilot: **dropped 2026-12-09 (no HPC; dataset fixed as it is)**. Code kept (`src.analysis.dft_settings_pilot`, `QE_PROFILE=revision`) for future work only
- Permutation test: `GC3D_CKPT=<ckpt> uv run pytest tests/test_permutation_invariance.py -s --no-cov -p no:cacheprovider`

## Rules
- Keep `PLAN.md` (§1b change log, findings table) and `TODO.md` updated *as you go* whenever the plan changes.
- No git commits unless the user asks. Source files use CRLF: preserve it (`git diff --ignore-cr-at-eol` to review).
- Never evaluate on data used for training or model selection. All train/val/test membership comes from
  `splits/*.json` (once WS0 is done), never from ad-hoc shuffles or Python `hash()`.
- Keep old behaviour reachable behind config flags so v1 numbers can be reproduced: `loss.phi_loss: linear`,
  `data.canonical_neighbor_order: false`, `data.random_orientation: false`, `model.use_torsion: false`,
  `training.validation_mode: per_file` + `training.num_epochs: 5` + `early_stopping_patience: 80`,
  `training.optimizer: adam` + `lr_scheduler: plateau`, `data.tie_order: index`, `loss.phi_mirror: false`,
  `loss.torsion_symmetric: false`, `model.distance_prior: false`, `model.norm: batch`,
  `model.distance_correction: tanh`, `data.stereo_input: false` + `model.use_chirality: false` (all at once: `run_matrix --only original`),
  `--pipeline original`, `QE_PROFILE=v1`. A flag missing from an old checkpoint means old behaviour.
- Choose configurations on the **val** split; report the **test** split once, at the end.
- Timings: same machine, report CPU/GPU separately, warm-up first, ≥3 repeats, include every phase that produces the
  final structure. Never extrapolate beyond measured sizes.
- Report all categories in result tables (full tables to CSV for the SI); no hand-picked rows.
- Do not change line endings inside a content commit (CRLF normalisation is its own commit).
- The dataset is fixed (user, 2026-12-09): no HPC, no DFT, no new or recomputed reference data. Long retrains: ask the user before launching.
- Keep emails/personal details out of code, logs and outputs.

## Known pitfalls (see PLAN.md §1)
- `hash(str)` is randomised per process → splits not reproducible (F1).
- Δφ loss is not periodic (F3).
- Phase 1 azimuth uses an arbitrary frame axis; torsions are not predicted (F4).
- Figures/timing currently call Phase 1 only (F5, F6).
- `create_graph_data` is O(molecule size) per bond query (F7).
- `use_chirality` is on but chirality is never populated (F9) → now off.
- Bond orientation in raw data is always heavier-atom-first (F20) → `data.random_orientation`.
- v1 training validated per file and stepped the LR scheduler on it → LR collapsed, models under-trained (F29);
  use `validation_mode: epoch`. Logged val distance MAE was a broadcast bug (F30).
- Old 5-epoch runs live in `runs_5ep/` / `results/5ep/` — do not select models from them.
- Adam with coupled weight decay erased rare-element embeddings (F35) → `training.optimizer: adamw`.
- Δφ / torsion handedness is not in a stereo-free graph (F32): compare models with the *mirror-invariant* Δφ
  metric (`src/experiments/quick_check.py`), not the label-based one.
- Quick comparisons of checkpoints: `uv run python -m src.experiments.quick_check <ckpt> ... --out <csv>`.
- BatchNorm after ReLU has dead channels (running var ≈ 0) that amplify unusual inputs ×300 per layer in eval
  (F37; showed up as distances stuck at r_sum + 0.5 Å, F36) → `model.norm: layer`. Uncertainty heads
  (`model.uncertainty`) flag such bonds: `src/evaluation/uncertainty_eval.py`.
- Full list of findings: PLAN.md §1 (F1–F37).
