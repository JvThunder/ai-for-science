# TODO — code fixes for revision rerun

See PLAN.md for the reasoning behind each item. Tags: `[R1.x]` = Reviewer 1, `[R2.x]` = Reviewer 2, `[Fx]` = finding in PLAN.md §1.
Nothing below has been implemented yet.

## WS0 — Repo + reproducibility
- [ ] Add `.gitattributes` and normalise CRLF → LF (separate commit, no content change) [F12]
- [ ] `config/config.yaml`: `train_folder: Database_final` [F12]
- [ ] Delete duplicate `src/train_model.py` (identical to `src/train/train_model.py`) [F12]
- [ ] Replace `hash(file)` with stable hash in `src/utils/dataset.py:550`, `src/train/train_loop.py:304`, `src/train/train_model.py:312` [F1]
- [ ] `src/data/make_split.py`: CID-level train/val/test split → `splits/split_seed42.json` [R1.8, F1]
- [ ] Dataset + metrics read the split file; test split never touched during training [F2]
- [ ] Save git SHA, config, split hash in checkpoints (`src/utils/checkpoint.py`)

## WS1 — Dataset accounting
- [ ] `src/analysis/dataset_funnel.py`: selected → converged → mapped → train/val/test counts; selection criteria [R1.6, R1.8]
- [ ] `src/analysis/cpu_budget.py`: CPU-hours from QE outputs, by size and converged/failed [R1.6]
- [ ] Organic vs metal-containing counts [R2.4]
- [ ] Locate atom-correspondence preprocessing script (not in repo) → add timing vs atom count [R1.7]
- [ ] `src/analysis/pbe_vs_b3lyp.py`: RMSD + bond/angle deltas vs PubChemQC B3LYP [R1.6, R2.3]

## WS2 — Model / loss (retrain)
- [ ] Periodic Δφ loss option (`wrapped` / `cosine`) in `src/utils/loss.py:177`; wrapped Δφ metrics [R2.6, F3]
- [ ] Canonical neighbour + centre-atom ordering via RDKit canonical ranks (`geometry.py:399`, `reconstruction.py:295`) [R1.12, R2.8, F8]
- [ ] Populate chirality from graph stereo tags OR remove flag [F9, R2.8]
- [ ] Pass `subgraph_depth` from config; ablate 1/2/3 [R2.5, F10]
- [ ] Optional edge features: conjugation/amide, ring, aromatic [R2.5]
- [ ] Torsion target + head + cosine loss [R1.3, F4]
- [ ] Per-bond-type loss logging; data-size and capacity sweeps [R1.14]
- [ ] Retrain: baseline (fixed split + periodic loss) → ablations; 5 folds

## WS3 — Reconstruction
- [ ] Anchor azimuth to placed atoms + use predicted torsion in `reconstruct_from_center` [R1.3, F4]
- [ ] `molecules.run` and timing script use full `reconstruct_molecule`; per-phase timing flag [F5, F6]
- [ ] Phase-3: add non-bonded repulsion + torsion terms with analytic gradients [R1.3, R2.7]
- [ ] Build graph once, local k-hop extraction, batch queries per BFS level [F7, R1.17]
- [ ] `tests/test_permutation_invariance.py` [R1.12]

## WS4 — Evaluation
- [ ] `metrics_calculation.py`: test split only; export all bond/angle types; captions legend for "(order)" [R1.15, F2]
- [ ] `src/evaluation/global_rmsd.py`: heavy-atom/all-atom RMSD to DFT (symmetry-aware) [R2.7]
- [ ] `src/evaluation/validity.py`: connectivity, bond/angle outliers, planarity, clashes, fragments, ring closure [R1.3, R2.7]
- [ ] xTB/MMFF energy after short relaxation [R1.17]
- [ ] C=O/C=N/amide and rotatable-vs-rigid breakdowns [R2.5]

## WS5 — Benchmark (replaces Fig. 6)
- [ ] `src/benchmark/run_benchmark.py`: same molecules, overlapping sizes, all methods, repeats, timeouts, failures logged [R1.17, F6]
- [ ] Methods: GraphChem3D (P1 / full), ETKDGv3, ETKDG+MMFF, (opt.) ETKDG+xTB
- [ ] Record time + RMSD + validity + energy; plot measured points only
- [ ] `--smiles` input entry point; document input = graph only [R1.16]

## WS6 — DFT settings (needs decision)
- [ ] QE template: fixed occupations, `assume_isolated`, `vdw_corr='dft-d3'` (`geom_relaxation_mass.py:175-186`) [R2.2, R2.4]
- [ ] Pilot re-relax ~200 molecules; compare geometries; decide on full rerun

## Final
- [ ] Regenerate all tables (main + SI) and Figs 3–6 from scripts, one command each
- [ ] Update README with exact rerun commands
