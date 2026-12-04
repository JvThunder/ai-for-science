# PLAN — Code fixes for the GraphChem3D revision (J. Cheminformatics, major revision)

Sources: `papers/review.pdf` (Reviewer 1, items R1.1–R1.18), `papers/report 1.pdf` (Reviewer 2, items R2.1–R2.9),
manuscript `papers/v1_covered_*.pdf`.

**Scope:** code changes only, so that every experiment can be rerun and every number/figure regenerated.
Writing-only comments (literature review R1.1/R1.2/R1.4/R2.1, condensing text R1.5/R1.13, citation typo R2.9,
conclusions R1.18) are **out of scope** here. No code has been written yet; this file says what *will* change.

---

## 1. What we found in the current code (why a rerun is needed)

These are confirmed by reading the code, not guesses. Each one invalidates or weakens a reported result.

| # | Problem | Where | Effect on paper |
|---|---------|-------|-----------------|
| F1 | Train/val split seeded with `hash(filename)`. Python string hashing is randomised per process, so **every run gets a different split**. | `src/utils/dataset.py:550`, `src/train/train_loop.py:304`, `src/train/train_model.py:312` | "Deterministic 5-fold CV" claim is false; saved `validation_ids.json` does not match a re-run. |
| F2 | Evaluation script iterates **all** CSVs with no held-out filter. | `src/metrics_calculation.py:234` (`iter_valid_molecules`) | Tables 1–3 likely include training molecules (leakage). |
| F3 | Δφ loss is linear `|Δφ̂−Δφ|/360`, not periodic. 359° vs 1° is penalised as 358° instead of 2°. A `circular_angle_loss` exists but is unused. | `src/utils/loss.py:177` | Inflates Δφ error, bad gradients near 0/360 (R2.6). |
| F4 | Phase 1 places each atom's azimuth relative to an **arbitrary x-axis** from `create_orthonormal_frame`, never anchored to already-placed atoms. The model predicts no torsion across a bond. | `src/reconstruction/reconstruction.py:688` (`reconstruct_from_center`), `src/utils/geometry.py:21` | Random torsions → out-of-plane aromatic H, compact polyester, broken PEG (R1.3). |
| F5 | Figures 4/5 use **Phase 1 only**; the multi-start + L-BFGS refinement described in Sec. 3.4 is never called. | `src/reconstruction/molecules.py:160` (`run`) | Figures do not show the method the paper describes. |
| F6 | Timing benchmark also runs Phase 1 only, and only GraphChem3D (no RDKit code in repo). | `src/reconstruction/reconstruct_polymer_time.py:78` | Fig. 6 excludes refinement cost; baselines not reproducible (R1.17). |
| F7 | `create_graph_data` rebuilds adjacency from **all** bonds and copies all coordinates for **every** bond query → O(B) per query × O(B) queries = O(B²). | `src/reconstruction/reconstruction.py:156` | The "B^1.98" scaling is an implementation artefact, not an algorithmic property. |
| F8 | Neighbour slot order ties broken by **atom index**; centre atom ties broken by index. | `src/utils/geometry.py:399`, `src/reconstruction/reconstruction.py:295` | Output depends on input atom ordering; –CH3 vs –CH2CH3 not distinguished (R1.12, R2.8). |
| F9 | Chirality feature is enabled in config/model but **never populated** (dataset never sets `data.chirality`) → always zeros. | `src/utils/model.py:172`, `src/utils/dataset.py` | README/paper claim a feature that does nothing. |
| F10 | 5 GAT layers but subgraph depth hard-coded to 1 hop (not passed from config). | `src/utils/dataset.py:376`, `src/train/train_model.py` | Layers 2–5 add no receptive field; R2.5 asks about deeper extraction. |
| F11 | DFT inputs: MV smearing on closed-shell molecules, `assume_isolated=None` (no dipole/isolated correction), no vdW. | `src/simulation/geom_relaxation_mass.py:175-186` | R2.2, R2.4. |
| F12 | Hygiene: `config.yaml` points at `B3YLP_Database` but data is in `Database_final/`; `src/train_model.py` duplicates `src/train/train_model.py`; all files show as modified only due to CRLF line endings. | repo | Fresh clone cannot run. |

---

## 2. Planned changes (what will be edited)

Each change lists **file → change → reviewer item it answers**. Ordered by dependency.

### WS0 — Make the repo runnable and the run reproducible
| Change | Files | Answers |
|---|---|---|
| Normalise line endings (`.gitattributes`, one commit, no content change). | repo | — |
| Point `data.train_folder` to `Database_final`; delete duplicate `src/train_model.py`. | `config/config.yaml`, `src/train_model.py` | — |
| Replace `hash(filename)` with a stable hash (e.g. `zlib.crc32` of the basename) in all three places. | `dataset.py`, `train_loop.py`, `train/train_model.py` | R1.8 |
| **Split at molecule (CID) level into train/val/test once**, write `splits/split_seed42.json` (CID lists), and have training + evaluation read that file. Test set never used for model selection. | new `src/data/make_split.py`, `dataset.py`, `metrics_calculation.py` | R1.8, R1.15 |
| Log run metadata (git SHA, config, split file hash) into each checkpoint. | `src/utils/checkpoint.py` | reproducibility |

### WS1 — Dataset accounting (numbers the reviewers asked for)
| Change | Files | Answers |
|---|---|---|
| Script that reports the funnel: PubChemQC candidates selected → submitted → converged → mapping OK → used in train/val/test, plus selection criteria. Reads QE outputs/CSVs. | new `src/analysis/dataset_funnel.py` | R1.6, R1.8 |
| Parse QE `.out` files for CPU time per molecule and aggregate (by size, converged vs failed). | new `src/analysis/cpu_budget.py` | R1.6 |
| Count organic vs metal-containing molecules; element histogram. | same script | R2.4 |
| Instrument the atom-correspondence step (distance-based bonds + graph isomorphism) with timing vs atom count. | the preprocessing code (locate — not in this repo snapshot; see TODO) | R1.7 |
| PBE vs PubChemQC B3LYP comparison: per-molecule heavy-atom RMSD after Kabsch alignment, bond-length and angle deltas by bond type. | new `src/analysis/pbe_vs_b3lyp.py` | R1.6, R2.3 |

### WS2 — Model and loss fixes (requires retraining)
| Change | Files | Answers |
|---|---|---|
| Periodic Δφ loss: use wrapped difference (`circular_angle_loss`) or `1−cos(Δφ̂−Δφ)`, selectable via `loss.phi_loss: linear|wrapped|cosine`. Report Δφ metrics with wrapped error everywhere. | `src/utils/loss.py`, `config.yaml` | R2.6, R1.14 |
| Canonical neighbour ordering independent of input order: sort key = (element, bond order, canonical rank from RDKit `CanonicalRankAtoms`) instead of raw index. Same for centre-atom choice. | `src/utils/geometry.py`, `reconstruction.py`, `dataset.py` | R1.12, R2.8 |
| Either populate chirality (CIP / signed volume from **graph** stereo tags, not coordinates) or remove the flag and the claim. Recommendation: populate from RDKit chiral tags. | `dataset.py`, `model.py`, `reconstruction.py` | R2.8 |
| Expose `data.subgraph_depth` in config and pass it through; run depth ∈ {1,2,3} ablation. | `config.yaml`, `train/train_model.py`, `dataset.py`, `reconstruction.py` | R2.5, R1.14 |
| Optional richer bond features: conjugation / amide flag, ring membership, aromaticity (RDKit) as extra edge features. | `dataset.py`, `model.py` | R2.5 |
| **Add a torsion (dihedral) target**: for bond A–B, the dihedral between A's slot-0 neighbour and B's slot-0 neighbour, predicted as (sin, cos) with a cosine loss. This is the missing degree of freedom behind F4. | `geometry.py`, `dataset.py`, `model.py`, `loss.py` | R1.3, R1.14 |
| Loss-plateau diagnostics: log per-component loss per bond type; learning-curve vs train-set size (25/50/100%) and vs hidden_dim. | `train_loop.py`, `src/utils/metrics.py` | R1.14 |

### WS3 — Reconstruction fixes
| Change | Files | Answers |
|---|---|---|
| Anchor azimuth to placed atoms: when a centre already has another placed neighbour (or ref has one), set φ=0 from that atom and use the predicted torsion (WS2) instead of the arbitrary frame axis. | `reconstruction.py:688` | R1.3, R2.7 |
| Make `molecules.run` and the timing script call the **full** pipeline (`reconstruct_molecule`: multi-start + refinement), with a flag to time each phase separately. | `molecules.py`, `reconstruct_polymer_time.py` | R1.3, R1.17 |
| Add to the Phase-3 objective: a soft non-bonded repulsion term (pairs > 3 bonds apart, via a neighbour list) and the torsion term; keep analytic gradients. | `reconstruction.py` (`global_optimization_refinement`) | R1.3, R2.7 |
| Linear-time inference: build adjacency/bond-type maps **once**, extract the k-hop subgraph locally, batch all bond queries per BFS level into one forward pass. | `reconstruction.py:156` and callers | R1.17 (F7) |
| Order-invariance test: reconstruct the same molecule under 10 random atom permutations, report RMSD between outputs. | new `tests/test_permutation_invariance.py` | R1.12 |

### WS4 — Evaluation (new, honest metrics)
| Change | Files | Answers |
|---|---|---|
| `metrics_calculation.py` evaluates the **test split only** and writes **all** bond/angle types to CSV (tables in SI), with counts and an explicit "(bond order)" legend. | `src/metrics_calculation.py` | R1.15, R1.13 |
| New global evaluation: for every test molecule, full reconstruction → heavy-atom and all-atom RMSD to DFT (Kabsch, with symmetry-aware matching via RDKit `GetBestRMS`). | new `src/evaluation/global_rmsd.py` | R2.7, R1.17 |
| Chemical validity checks per structure: connectivity preserved (re-perceive bonds from coordinates and compare), bond-length outliers, angle outliers, aromatic-ring planarity, steric clashes (< 0.7×vdW), fragment count. | new `src/evaluation/validity.py` | R1.3 |
| Short-relaxation energy: GFN2-xTB (or MMFF) single-point and energy after N steps from each method's output. | `src/evaluation/global_rmsd.py` | R1.17 |
| Ring-closure error metric for fused/macro rings before vs after Phase 3. | `validity.py` | R2.7 |
| Error breakdown for C=O / C=N / amide motifs (R2.5) and Δφ by rotatable vs rigid bond. | `metrics_calculation.py` | R2.5, R1.15 |

### WS5 — Fair baseline benchmark (Fig. 6 replacement)
| Change | Files | Answers |
|---|---|---|
| New benchmark runner: **same molecules** for all methods, spanning test-set small molecules → polymers (overlapping bond counts, e.g. 10–10⁴ bonds), same hardware, single-thread CPU and GPU reported separately, repeats ≥ 3. | new `src/benchmark/run_benchmark.py` | R1.17 |
| Methods: GraphChem3D (Phase 1 only / full), RDKit ETKDGv3, ETKDG+MMFF, optional GFN2-xTB opt from ETKDG. Per-method timeout; record failures rather than drop them. | same | R1.17, R1.2 |
| Record time **and** quality (RMSD to DFT where available, validity, xTB energy) per molecule; no extrapolation in plots — only measured points. | same + `src/benchmark/plot.py` | R1.17 |
| Report input explicitly: pipeline input = SMILES/graph (element + bond list), no coordinates. Add a `--smiles` entry point. | `reconstruction.py` CLI | R1.16 |

### WS6 — DFT reference settings (decision needed: costly)
| Change | Files | Answers |
|---|---|---|
| Update QE template: `occupations='fixed'` for closed-shell molecules, `assume_isolated='mt'` (Martyna–Tuckerman) or dipole correction, `vdw_corr='dft-d3'`, cell padding check. | `src/simulation/geom_relaxation_mass.py` | R2.2, R2.4 |
| Pilot: re-relax a stratified subset (~200 molecules, polar + large flexible) with new settings; measure geometry change vs current data. Full re-run only if changes are material. | new `src/analysis/dft_settings_pilot.py` | R2.2, R2.4 |

---

## 3. Rerun order

1. WS0 (split file fixed) → 2. WS1 analyses (no training needed) → 3. WS6 pilot (runs on HPC in parallel)
→ 4. WS2 retrain: baseline (fixed split + periodic loss) then ablations (canonical order, depth, torsion, chirality)
→ 5. WS3 reconstruction with best model → 6. WS4 evaluation on test split → 7. WS5 benchmark → regenerate all tables/figures.

Each retrain: 5 folds on train/val, one final evaluation on the untouched test split.

## 4. Decisions for the authors

- WS6: full DFT re-run vs pilot-only + discussion (compute budget).
- WS2 torsion head: accept architecture change (recommended — it fixes the root cause of R1.3) vs only add refinement terms.
- Whether xTB is available on the cluster for WS4/WS5.
