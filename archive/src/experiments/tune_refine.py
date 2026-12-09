"""
Tune the phase-3 refinement weights on VALIDATION molecules (never test).

Predictions and phase-1 placements are computed once per molecule; only the
refinement is re-run for each weight setting. Selection criterion (in order):
fraction of structures passing all validity checks, then median heavy-atom RMSD.

    uv run python -m src.experiments.tune_refine --checkpoint runs/<run>/checkpoints/best_model.pt \
        --n 150 --out results/tune_refine/<run>
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--fold", type=int, default=None, help="default: the checkpoint's own val fold")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", type=json.loads, default=None,
                    help='JSON dict overriding grid entries, e.g. \'{"w_torsion": [0, 0.1, 0.5]}\'')
    a = ap.parse_args()

    from src.evaluation import validity
    from src.evaluation.global_eval import aromatic_rings
    from src.evaluation.molio import heavy_rmsd, iter_split_molecules, to_rdkit
    from src.reconstruction import pipeline as R
    from src.reconstruction.reconstruction import load_trained_model

    model, vocab, dev = load_trained_model(a.checkpoint, a.config)
    import torch
    ck_fold = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"]["data"].get("current_fold", 1)
    if a.fold is None:
        a.fold = ck_fold
    elif a.fold != ck_fold:
        raise SystemExit(f"--fold {a.fold} is a training fold of this checkpoint (val fold {ck_fold})")
    val = set(json.load(open("splits/split_seed42.json"))["folds"][a.fold])
    cache = []
    for k, (cid, el, b, dft) in enumerate(iter_split_molecules("Database_final", val)):
        if k >= a.n:
            break
        g = R.MolGraph.from_bond_dicts(el, b, canonical=getattr(model, "canonical_order", False))
        if getattr(model, "edge_features", "basic") == "rich":
            g.use_rich_edges()
        pred = R.predict_all_bonds(model, g, vocab, dev, model.max_bonds)
        p1, _ = R.place_atoms(g, pred)
        mol = to_rdkit(el, b, dft)
        cache.append((cid, el, b, g, pred, p1, mol, aromatic_rings(mol) if mol else None))

    grid = dict(w_bond=[1.0, 10.0, 30.0], w_angle=[0.3, 1.0], w_azimuth=[0.05, 0.1, 0.2], w_torsion=[0.1, 0.5],
                w_clash=[1.0], clash_scale=[0.7])
    grid.update(a.grid or {})
    if not getattr(model, "use_torsion", False):
        grid["w_torsion"] = [0.0]
    rows = []
    for vals in itertools.product(*grid.values()):
        w = dict(zip(grid.keys(), vals))
        res = []
        for cid, el, b, g, pred, p1, mol, rings in cache:
            pos = R.refine(g, pred, p1, **w)
            v = validity.check(el, b, pos, rings)
            r = dict(valid=v["valid_all"], conn=v["connectivity_ok"], clash_free=v["clashes"] == 0,
                     planar=v["planarity_ok"], bond_ok=v["bond_outliers"] == 0,
                     arom=v.get("arom_substituent_max_dev", np.nan))
            if mol is not None:
                r["rmsd"] = heavy_rmsd(mol, pos)[0]
            res.append(r)
        d = pd.DataFrame(res)
        rows.append({**w, "valid_all": d.valid.mean(), "connectivity": d.conn.mean(),
                     "clash_free": d.clash_free.mean(), "planar": d.planar.mean(), "bond_ok": d.bond_ok.mean(),
                     "arom_dev_median": d.arom.median(),
                     "rmsd_heavy_median": d.rmsd.median()})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows).sort_values(["valid_all", "rmsd_heavy_median"], ascending=[False, True])
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "grid.csv", index=False)
    best = df.iloc[0].to_dict()
    (a.out / "best.json").write_text(json.dumps(best, indent=1))
    print("BEST", best)


if __name__ == "__main__":
    main()
