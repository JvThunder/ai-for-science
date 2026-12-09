"""
Every training run of the paper, by name. Each run gets its own folder ``runs/<name>/`` with the exact config
used, the training log and the checkpoints, so any number can be traced to one folder.

A run = ``config/config.yaml`` (the final GraphChem3D model) + the settings listed here. Every run of the
ladder states *all* settings in which the original training and the final model differ, so no run depends on
what config.yaml happens to contain.

Sets (all on fold 1; choices are made on its val split):
  ladder    original → … → graphchem3d, one change per step: what each fix contributes
  variants  graphchem3d + one alternative each (checked and not adopted)
  plateau   graphchem3d with less capacity / less data (is the error capacity- or data-limited?)
  cv        graphchem3d on each of the 5 folds

Usage::

    uv run python -m src.experiments.run_matrix --list
    uv run python -m src.experiments.run_matrix --only graphchem3d          # the final model
    uv run python -m src.experiments.run_matrix --set ladder [--dry-run]

Runs made before 2026-12-09 used other names (v1_exact, a_train … f_prior, x_stereo_ln, …); their folders keep
their exact config.yaml. PLAN.md maps old to new names.
"""

import argparse
import copy
import os
import subprocess
import sys
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------------------------------------
# The two ends of the ladder. Each key is one switch between the original code and the final model.
# ---------------------------------------------------------------------------------------------------------
TRAINING_ORIGINAL = {      # per-file validation drove the LR scheduler to ~0 early (F29); Adam decayed embeddings (F35)
    "training.optimizer": "adam", "training.validation_mode": "per_file", "training.num_epochs": 5,
    "training.early_stopping_patience": 80, "training.lr_scheduler": "plateau",
    "training.lr_scheduler_params": {"factor": 0.7, "patience": 2, "mode": "min"}}
TRAINING_FIXED = {
    "training.optimizer": "adamw", "training.validation_mode": "epoch", "training.num_epochs": 10,
    "training.early_stopping_patience": 8, "training.lr_scheduler": "cosine",
    "training.lr_scheduler_params": {"eta_min": 1.0e-5}}

STEPS = [   # (run name, what this step adds, settings switched on by it)
    ("training_fixes", "epoch-level validation, cosine schedule, AdamW (F29, F35)", TRAINING_FIXED),
    ("random_orientation", "bond direction A/B swapped at random in training (F20)",
     {"data.random_orientation": True}),
    ("periodic_azimuth", "periodic (wrapped) Δφ loss (F3)", {"loss.phi_loss": "wrapped"}),
    ("canonical_order", "neighbour slots ordered from the graph, not atom numbering (F8)",
     {"data.canonical_neighbor_order": True}),
    ("mirror_invariant", "Δφ loss forgives the handedness a stereo-free graph does not fix (F32)",
     {"data.tie_order": "azimuth", "loss.phi_mirror": True}),
    ("distance_prior", "bond length = learned radii r_A + r_B + correction (F33)", {"model.distance_prior": True}),
    ("circular_azimuth", "Δφ predicted as a point on a circle (atan2), no saturating ends (F38)",
     {"model.phi_output": "circular"}),
    ("layernorm", "LayerNorm and an unbounded distance correction (F36, F37)",
     {"model.norm": "layer", "model.distance_correction": "linear"}),
    ("graphchem3d", "stereocentre handedness as an input (F9, R1): the final model",
     {"data.stereo_input": True, "model.use_chirality": True}),
]
ORIGINAL = {**TRAINING_ORIGINAL,
            "data.random_orientation": False, "loss.phi_loss": "linear", "data.canonical_neighbor_order": False,
            "data.tie_order": "index", "loss.phi_mirror": False, "model.distance_prior": False,
            "model.norm": "batch", "model.distance_correction": "tanh",
            "data.stereo_input": False, "model.use_chirality": False,
            "model.use_torsion": False, "model.phi_output": "sigmoid"}   # torsion_symmetric only matters with a torsion head


def _ladder():
    out, cur = {"original": dict(ORIGINAL)}, dict(ORIGINAL)
    for name, _, change in STEPS:
        cur = {**cur, **change}
        out[name] = dict(cur)
    return out


LADDER = _ladder()
FINAL = LADDER["graphchem3d"]
DESCRIPTION = {"original": "the original training code and settings (first submission)",
               **{n: d for n, d, _ in STEPS}}

# graphchem3d + one alternative each
VARIANTS = {
    "torsion_head": {"model.use_torsion": True, "loss.torsion_symmetric": True, "loss.torsion_weight": 0.1},
    "torsion_bins": {"model.use_torsion": True, "model.torsion_bins": 72, "model.torsion_detach": True,
                     "loss.torsion_symmetric": True, "loss.torsion_weight": 1.0,
                     "loss.torsion_bin_sigma": 10.0, "loss.torsion_bin_loss": "soft_ce"},
    "cosine_azimuth_loss": {"loss.phi_loss": "cosine"},
    "rich_edges": {"data.edge_features": "rich", "model.num_bond_types": 16},
    "depth2": {"data.subgraph_depth": 2},
    "depth3": {"data.subgraph_depth": 3},
    "geometry_weight4": {"loss.geometry_weight": 4.0},
    "geometry_weight8": {"loss.geometry_weight": 8.0},
    "epochs20": {"training.num_epochs": 20},
    "uncertainty": {"model.uncertainty": True},      # detached Laplace heads: a diagnostic, geometry unchanged
}
DESCRIPTION.update({
    "torsion_head": "+ regression head for torsions (symmetric loss)", "torsion_bins": "+ torsion head over 72 bins",
    "cosine_azimuth_loss": "Δφ loss 1 − cos instead of wrapped absolute", "rich_edges": "16 bond types (ring, conjugation)",
    "depth2": "2-hop subgraphs", "depth3": "3-hop subgraphs", "geometry_weight4": "angle-loss weight 4 (default 2)",
    "geometry_weight8": "angle-loss weight 8", "epochs20": "20 epochs (default 10)",
    "uncertainty": "+ detached Laplace uncertainty heads (diagnostic)",
    "hidden64": "hidden size 64 (default 128)", "hidden256": "hidden size 256", "data25": "25% of training molecules",
    "data50": "50% of training molecules", **{f"cv_fold{f}": f"final model, validation fold {f}" for f in range(10)}})

PLATEAU = {
    "hidden64": {"model.hidden_dim": 64, "model.embedding_dim": 64},
    "hidden256": {"model.hidden_dim": 256, "model.embedding_dim": 256},
    "data25": {"data.train_fraction": 0.25},
    "data50": {"data.train_fraction": 0.5},
}


# F38 check: circular Δφ output on the final model, three seeds (fold-1 val only)
CIRCULAR_CHECK = {f"circular_seed{s}": {"model.phi_output": "circular", "random_seed": s} for s in (42, 1, 2)}
# (done 2026-12-09; kept so the runs can be reproduced: FINAL now already has phi_output circular)
DESCRIPTION.update({k: f"final model with circular Δφ output, seed {v['random_seed']}"
                    for k, v in CIRCULAR_CHECK.items()})


def plan_for(set_name, kfold=5):
    if set_name == "ladder":
        return dict(LADDER)
    if set_name == "variants":
        return {k: {**FINAL, **v} for k, v in VARIANTS.items()}
    if set_name == "plateau":
        return {k: {**FINAL, **v} for k, v in PLATEAU.items()}
    if set_name == "circular_check":
        return {k: {**FINAL, **v} for k, v in CIRCULAR_CHECK.items()}
    if set_name == "cv":
        return {f"cv_fold{f}": {**FINAL, "data.current_fold": f} for f in range(kfold)}
    raise ValueError(set_name)


def set_path(cfg, dotted, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def build_config(base_cfg, overrides, run_dir: Path):
    cfg = copy.deepcopy(base_cfg)
    for k, v in overrides.items():
        set_path(cfg, k, v)
    cfg["checkpointing"]["checkpoint_dir"] = str(run_dir / "checkpoints")
    cfg["checkpointing"]["keep_last_n"] = 1
    cfg["logging"]["log_dir"] = str(run_dir / "logs")
    cfg["logging"]["validation_ids_file"] = str(run_dir / "logs" / "validation_ids.json")
    cfg["logging"]["use_wandb"] = False
    return cfg


def run_one(name, overrides, base_cfg, runs_root: Path, dry_run=False, force=False):
    run_dir = runs_root / name
    done_flag = run_dir / "DONE"
    if done_flag.exists() and not force:
        print(f"[skip] {name} (already done)")
        return 0
    print(f"[run] {name}: {overrides}")
    if dry_run:              # nothing is written
        return 0
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(build_config(base_cfg, overrides, run_dir), sort_keys=False))
    env = dict(os.environ, CONFIG_FILE=str(cfg_path), PYTHONHASHSEED="0")
    with open(run_dir / "train.log", "w") as log:
        rc = subprocess.call([sys.executable, "-m", "src.train.train_model"],
                             env=env, stdout=log, stderr=subprocess.STDOUT)
    if rc == 0:
        done_flag.write_text("ok\n")
    print(f"[{'ok' if rc == 0 else 'FAIL'}] {name} (exit {rc})")
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("config/config.yaml"))
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--set", choices=["ladder", "variants", "plateau", "cv", "circular_check"], default=None)
    ap.add_argument("--only", nargs="*", default=None, help="run names from any set (see --list)")
    ap.add_argument("--list", action="store_true", help="print every run name and what it changes")
    ap.add_argument("--dry-run", action="store_true", help="print the runs, write nothing")
    ap.add_argument("--force", action="store_true", help="re-run runs marked DONE")
    args = ap.parse_args()

    base_cfg = yaml.safe_load(args.base.read_text())
    kfold = base_cfg["data"].get("kfold", 5)
    every = {}
    for s in ("ladder", "variants", "plateau", "cv", "circular_check"):
        every.update(plan_for(s, kfold))
    if args.list:
        for s in ("ladder", "variants", "plateau", "cv", "circular_check"):
            print(f"[{s}]")
            for k in plan_for(s, kfold):
                print(f"  {k:22s} {DESCRIPTION.get(k, '')}")
        return
    plan = plan_for(args.set, kfold) if args.set else {}
    if args.only:
        unknown = [k for k in args.only if k not in every]
        if unknown:
            sys.exit(f"unknown run(s) {unknown}; see --list")
        plan = {k: every[k] for k in args.only}
    if not plan:
        sys.exit("nothing to run: give --set or --only (see --list)")

    failures = 0
    for name, ov in plan.items():
        failures += run_one(name, ov, base_cfg, args.runs_root, args.dry_run, args.force) != 0
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
