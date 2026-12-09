"""
Tune Option 1 (GraphChem3D-informed distance geometry, pipeline.reconstruct_dg) on
VALIDATION molecules of the checkpoint's own val fold (never test).

Predictions are computed once per molecule; for each setting only the bounds, the ETKDG
embedding and the optional refinement are redone. References on the same molecules:
graphchem3d (current pipeline) and plain ETKDG. Selection: valid fraction, then median
heavy-atom RMSD (as tune_refine.py); fragment RMSD and TFD are reported alongside.

    uv run python -m src.experiments.tune_dg --checkpoint runs/graphchem3d/checkpoints/best_model.pt \
        --n 150 --out results/tune_dg/graphchem3d
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", type=json.loads, default=None, help="JSON dict overriding grid entries")
    a = ap.parse_args()

    import torch
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from src.evaluation import validity
    from src.evaluation.global_eval import aromatic_rings, run_rdkit
    from src.evaluation.molio import heavy_rmsd, iter_split_molecules, to_rdkit
    from src.evaluation.structure_geometry import global_shape_metrics
    from src.reconstruction import pipeline as R
    from src.reconstruction.reconstruction import load_trained_model

    model, vocab, dev = load_trained_model(a.checkpoint, a.config)
    fold = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"]["data"].get("current_fold", 1)
    val = set(json.load(open("splits/split_seed42.json"))["folds"][fold])
    has_bins = bool(getattr(model, "torsion_bins", 0))

    def score(el, b, pos, mol, rings):
        v = validity.check(el, b, pos, rings)
        r = dict(valid=v["valid_all"], conn=v["connectivity_ok"], planar=v["planarity_ok"],
                 clash_free=v["clashes"] == 0, rmsd=heavy_rmsd(mol, pos)[0])
        r.update({k: gm for k, gm in global_shape_metrics(mol, pos).items() if k in ("frag_rmsd", "tfd")})
        return r

    cache, ref_rows = [], []
    for k, (cid, el, b, dft) in enumerate(iter_split_molecules("Database_final", val)):
        if k >= a.n:
            break
        mol_ref = to_rdkit(el, b, dft)
        mol = to_rdkit(el, b)
        if mol_ref is None or mol is None:
            continue
        rings = aromatic_rings(mol_ref)
        g = R.MolGraph.from_bond_dicts(el, b, canonical=getattr(model, "canonical_order", False))
        pred = R.predict_all_bonds(model, g, vocab, dev, model.max_bonds)
        p1, _ = R.place_atoms(g, pred)
        ref_rows.append(dict(method="graphchem3d", **score(el, b, R.refine(g, pred, p1, use_torsion=False), mol_ref, rings)))
        p, *_ = run_rdkit(mol_ref, False)
        if p is not None:
            ref_rows.append(dict(method="etkdg", **score(el, b, p, mol_ref, rings)))
        cache.append((el, b, g, pred, mol, mol_ref, rings))
    print(f"{len(cache)} molecules", flush=True)

    grid = dict(tol12=[0.005, 0.01, 0.02], tol13=[0.02, 0.05, 0.1], refine_after=[False, True],
                w_tdist=[0.0] + ([0.1, 0.3, 1.0] if has_bins else []))
    grid.update(a.grid or {})
    if not getattr(model, "uncertainty", False):
        grid.pop("unc_k12", None), grid.pop("unc_k13", None)
    rows = []
    for vals in itertools.product(*grid.values()):
        w = dict(zip(grid.keys(), vals))
        if w["w_tdist"] > 0 and not w["refine_after"]:
            continue
        res, n_fallback = [], 0
        for el, b, g, pred, mol, mol_ref, rings in cache:
            bm, ok = R.gc3d_bounds_matrix(g, pred, mol, w["tol12"], w["tol13"],
                                          unc_k12=w.get("unc_k12"), unc_k13=w.get("unc_k13"))
            n_fallback += not ok
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            if ok:
                params.SetBoundsMat(bm)
            m = Chem.Mol(mol)
            if AllChem.EmbedMolecule(m, params) != 0:
                params.useRandomCoords = True
                if AllChem.EmbedMolecule(m, params) != 0:
                    res.append(dict(valid=False, conn=False, planar=False, clash_free=False, rmsd=np.nan))
                    continue
            pos = m.GetConformer().GetPositions()
            if w["refine_after"]:
                rkw = {k: w[k] for k in ("w_planar", "w_azimuth", "w_angle", "w_bond") if k in w}
                pos = R.refine(g, pred, pos, use_torsion=False, w_tdist=w["w_tdist"], **rkw)
            res.append(score(el, b, pos, mol_ref, rings))
        d = pd.DataFrame(res)
        rows.append({**w, "valid_all": d.valid.mean(), "connectivity": d.conn.mean(), "planar": d.planar.mean(),
                     "clash_free": d.clash_free.mean(), "rmsd_heavy_median": d.rmsd.median(),
                     "rmsd_heavy_mean": d.rmsd.mean(), "frag_rmsd_median": d.frag_rmsd.median(),
                     "tfd_median": d.tfd.median(), "bounds_fallback_frac": n_fallback / len(cache)})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values(["valid_all", "rmsd_heavy_median"], ascending=[False, True])
    df.to_csv(a.out / "grid.csv", index=False)
    ref = pd.DataFrame(ref_rows).groupby("method").agg(
        valid_all=("valid", "mean"), connectivity=("conn", "mean"), planar=("planar", "mean"),
        clash_free=("clash_free", "mean"), rmsd_heavy_median=("rmsd", "median"), rmsd_heavy_mean=("rmsd", "mean"),
        frag_rmsd_median=("frag_rmsd", "median"), tfd_median=("tfd", "median"))
    ref.to_csv(a.out / "reference.csv")
    (a.out / "best.json").write_text(json.dumps(df.iloc[0].to_dict(), indent=1, default=float))
    pd.set_option("display.width", 250)
    print(ref.round(3).to_string())
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
