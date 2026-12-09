# GraphChem3D: 3D molecular structures from the bond graph

GraphChem3D builds a 3D structure of a molecule from its bond graph alone (elements, bonds, bond orders, and
stereo tags when known). No coordinates go in.

**The idea.** Bond lengths and bond angles are almost fixed by an atom's bonded neighbourhood, so a network can
learn them from a small piece of the graph around each bond. GraphChem3D never predicts coordinates directly. For
every bond A–B it predicts three *local* quantities that do not depend on how the molecule is rotated:

* the bond length *r*;
* the bond angle *θ* from the bond to each neighbour of A and of B;
* the relative azimuth *Δφ*: how far around the bond axis each neighbour sits, relative to the previous one.

A 3D structure is then assembled from these local pieces:

1. **Predict** every bond in one batched pass of a GATv2 network over the bond's neighbourhood;
2. **Place** atoms outwards from a start atom (breadth-first), each from its predicted bond length, angle and azimuth;
3. **Refine** all atoms together (L-BFGS) so that the structure agrees with every prediction at once and has no clashes.

Every step is local, so the cost grows almost linearly with molecule size. This is what makes long polymers
practical, where RDKit's ETKDG (whose cost grows roughly with the cube of the size) times out.
What the graph does *not* fix, such as rotation about single bonds, is not learned. Neither ETKDG nor GraphChem3D
can know which of several low-energy conformers the DFT reference happens to be in.

## Quick start

```bash
uv sync                                    # environment (PyTorch, PyTorch Geometric, RDKit)
uv run python -m src.reconstruction.pipeline --smiles "C[C@H](N)C(=O)O" \
    --checkpoint runs/graphchem3d/checkpoints/best_model.pt --out alanine.xyz
```

`@`/`@@` in the SMILES are passed to the model as stereo input (`--no-stereo` ignores them).
Options: `--pipeline full|placement|dg|auto` (default `full` = placement + refinement), `--planarity` (adds an
aromatic planarity restraint to the refinement; off by default).

## Reproducing every result

`scripts/run_all.sh` runs everything from the raw CSVs, in stages. Each stage says how long it takes:

```bash
scripts/run_all.sh data        # fixed split, bond reference, dataset statistics, leakage audit
scripts/run_all.sh train       # the final model -> runs/graphchem3d
scripts/run_all.sh ladder      # one run per step from the original training to the final model
scripts/run_all.sh extra       # variants, capacity / data-size runs, 5-fold cross-validation
scripts/run_all.sh val         # every validation table (all choices are made on validation data)
CONFIRM_TEST=1 scripts/run_all.sh test   # the held-out test set, once, at the end
scripts/run_all.sh benchmark   # runtime + quality for every method, CPU and GPU (idle machine only)
scripts/run_all.sh examples    # example structures + the interactive results page
```

The results page (`results/examples/examples_3d.html`) shows rotatable example structures next to the DFT
reference and ETKDG, plus every metric table. Open it with
`python -m http.server -d results/examples 8765`, then http://127.0.0.1:8765/examples_3d.html.

Rules the stages follow: train/val/test membership comes only from `splits/split_seed42.json`; configurations
are chosen on the validation fold; the test set is evaluated once; timings are measured on one machine, CPU and
GPU separately, after a warm-up, at least 3 repeats, and never extrapolated beyond the measured sizes.

## Names used in the code and the results

**Training runs** (`uv run python -m src.experiments.run_matrix --list`). The ladder goes from the original
training to the final model, one change per step. Every run states all of its settings, so the ladder does not
depend on what `config/config.yaml` contains.

| Run | Adds |
|---|---|
| `original` | the original training code and settings (first submission) |
| `training_fixes` | validation once per epoch, cosine learning-rate schedule, AdamW |
| `random_orientation` | bond direction A/B swapped at random in training |
| `periodic_azimuth` | periodic Δφ loss (359° and 1° are 2° apart) |
| `canonical_order` | neighbour slots ordered from the graph, not from atom numbering |
| `mirror_invariant` | Δφ loss forgives the handedness a stereo-free graph does not fix |
| `distance_prior` | bond length = learned radii r_A + r_B + a learned correction |
| `circular_azimuth` | Δφ predicted as a point on a circle (atan2) instead of through a sigmoid, so training cannot get stuck at 0°/360° |
| `layernorm` | LayerNorm and an unbounded distance correction |
| `graphchem3d` | stereocentre handedness as an input: **the final model** (= `config/config.yaml`) |

Other sets: `variants` (alternatives that were checked and not adopted), `plateau` (smaller/larger model, less
data) and `cv` (the final model on each of the 5 folds).

**Methods** in the result tables (`src/evaluation/methods.py`):

| Method | What it is |
|---|---|
| `graphchem3d` | the default pipeline: placement + refinement |
| `graphchem3d_planarity` | the same + aromatic planarity restraint |
| `graphchem3d_placement` | placement only, no refinement |
| `graphchem3d_dg` | GraphChem3D distances as bounds in RDKit distance geometry, then refinement |
| `graphchem3d_mmff` | `graphchem3d` + MMFF94 optimisation |
| `graphchem3d_original` | the original placement-only code (first submission) |
| `etkdg`, `etkdg_mmff` | RDKit ETKDGv3, without and with MMFF94 optimisation |

## Layout

```text
config/config.yaml           the final model's settings
splits/                      fixed train/val/test split (by PubChem CID), bond-length reference
Database_final/              20 CSVs, ~9.5k molecules: PubChem graph + PBE geometry + atom mapping
src/utils/                   dataset (streaming CSV, subgraphs, folds), geometry, model (GATv2), loss
src/train/                   training entry point and loop
src/reconstruction/          pipeline.py (predict, place, refine; SMILES CLI), molecules.py (figure molecules)
src/evaluation/              per-bond errors, whole-molecule evaluation, validity checks, final-structure geometry
src/experiments/             run_matrix (every training run), quick_check (fast model comparison)
src/benchmark/               runtime + quality benchmark and its plot
src/analysis/                dataset statistics, leakage audit, example gallery and results page
src/simulation/              Quantum ESPRESSO relaxation driver (DFT reference)
scripts/run_all.sh           every stage above
archive/                     code no longer used, kept as a record (archive/README.md)
tests/                       permutation invariance, stereo consistency
```

Tests: `GC3D_CKPT=runs/graphchem3d/checkpoints/best_model.pt uv run pytest tests -s --no-cov -p no:cacheprovider`.

## Data

Each CSV row is one molecule. The columns used:

| Column | Description |
|--------|-------------|
| `geometry_xyz` | DFT-optimised (PBE) coordinates, XYZ format |
| `bonds_geom_valence` | bond list with `i`, `j`, `order` |
| `atoms.aid_pubchem`, `atoms.element_pubchem` | PubChem atom ids and atomic numbers |
| `bonds.aid1_pubchem`, `bonds.aid2_pubchem`, `bonds.order_pubchem` | PubChem bonds and bond orders |
| `Pubchem_to_xyz_aid_mapping` | PubChem atom order → XYZ atom order |

PubChem columns are used by default; rows whose mapping contains `error` fall back to `geometry_xyz` /
`bonds_geom_valence`.

## History

The original behaviour stays reachable for comparison: the `original` training run sets every old flag, and
`--pipeline original` in the figure scripts (`src/reconstruction/reconstruct_<molecule>.py`) uses the original
placement code. `PLAN.md` lists every problem found in the original code (F1–F40), why it mattered and how it
was fixed. Runs made before 2026-12-09 used other names; their folders keep their exact `config.yaml`:

| Old run | Now |
|---|---|
| `v1_exact` | `original` |
| `a_train`, `b_orient`, `c_wrapped`, `d_canonical`, `e_mirror`, `f_prior` | `training_fixes` … `distance_prior` |
| `n_layernorm_linear` | `layernorm` |
| `x_stereo_ln` | `graphchem3d` |

Old pipeline names `v2` / `v2_p1` / `v1` are still accepted as `full` / `placement` / `original`.
