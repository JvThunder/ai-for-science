"""
Ensemble evaluation [item 3]: the graph does not fix torsions, so judge each method by the
*set* of k structures it produces, as in the conformer-generation literature.

Per molecule and method (k structures each, heavy atoms, symmetry-aware RMSD to the DFT geometry):
  best_rmsd   min over the k structures   (can the method reach the DFT conformer?)
  mean_rmsd   mean over the k structures
  valid_frac  fraction of the k structures passing all validity checks
  cov@t       1 if best_rmsd <= t  (coverage, t = 0.5 / 1.0 / 1.5 Å)
Methods: etkdg, etkdg_mmff (k ETKDG seeds, ± MMFF), graphchem3d_dg (k seeds of GraphChem3D-bounded ETKDG +
refine; predictions computed once), etkdg_nn (plain ETKDG seeds + GraphChem3D refine), and the
ensemble floor etkdg_k50 (best of 50 ETKDG conformers).

    uv run python -m src.evaluation.ensemble_eval --checkpoint runs/graphchem3d/checkpoints/best_model.pt \
        --split val --limit 150 --k 10 --out results/ensemble/val/graphchem3d
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

THRESH = (0.5, 1.0, 1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--split-file", default="splits/split_seed42.json")
    ap.add_argument("--csv-dir", default="Database_final")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--floor-k", type=int, default=50)
    ap.add_argument("--methods", nargs="*", default=["etkdg", "etkdg_mmff", "graphchem3d_dg", "etkdg_nn", "etkdg_k50"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import torch
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from src.evaluation import validity
    from src.evaluation.global_eval import aromatic_rings
    from src.evaluation.molio import heavy_rmsd, iter_split_molecules, to_rdkit
    from src.reconstruction import pipeline as R
    from src.reconstruction.reconstruction import load_trained_model

    model, vocab, dev = load_trained_model(a.checkpoint, a.config)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"]
    sp = json.load(open(a.split_file))
    cids = set(sp["test"]) if a.split == "test" else set(sp["folds"][ck["data"].get("current_fold", 1)])

    def etkdg_confs(mol, k, mmff, seed=42):
        m = Chem.Mol(mol)
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        ids = list(AllChem.EmbedMultipleConfs(m, numConfs=k, params=p))
        if not ids:
            p.useRandomCoords = True
            ids = list(AllChem.EmbedMultipleConfs(m, numConfs=k, params=p))
        if mmff and ids:
            AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
        return [m.GetConformer(i).GetPositions() for i in ids]

    rows = []
    for n, (cid, el, b, dft) in enumerate(iter_split_molecules(a.csv_dir, cids)):
        if n >= a.limit:
            break
        mref, mol = to_rdkit(el, b, dft), to_rdkit(el, b)
        if mref is None or mol is None:
            continue
        rings = aromatic_rings(mref)
        g = R.MolGraph.from_bond_dicts(el, b, canonical=getattr(model, "canonical_order", False))
        t = time.perf_counter()
        pred = R.predict_all_bonds(model, g, vocab, dev, model.max_bonds)
        t_pred = time.perf_counter() - t
        for meth in a.methods:
            t = time.perf_counter()
            if meth == "etkdg":
                S = etkdg_confs(mol, a.k, False)
            elif meth == "etkdg_mmff":
                S = etkdg_confs(mol, a.k, True)
            elif meth == "etkdg_k50":
                S = etkdg_confs(mol, a.floor_k, False)
            elif meth == "graphchem3d_dg":
                S = R.dg_ensemble(g, pred, mol, a.k)
            elif meth == "etkdg_nn":
                S = R.dg_ensemble(g, pred, mol, a.k, gc3d_bounds=False)
            dt = time.perf_counter() - t + (t_pred if meth in ("graphchem3d_dg", "etkdg_nn") else 0.0)
            if not S:
                rows.append(dict(cid=cid, method=meth, n_struct=0, time=dt))
                continue
            rm = [heavy_rmsd(mref, p)[0] for p in S]
            va = [validity.check(el, b, p, rings)["valid_all"] for p in S]
            rows.append(dict(cid=cid, method=meth, n_atoms=len(el), n_struct=len(S), time=dt,
                             best_rmsd=min(rm), mean_rmsd=float(np.mean(rm)), first_rmsd=rm[0],
                             valid_frac=float(np.mean(va)), any_valid=bool(any(va)),
                             **{f"cov@{t_}": min(rm) <= t_ for t_ in THRESH}))
        if (n + 1) % 25 == 0:
            print(f"{n + 1} molecules", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "ensemble.csv", index=False)
    ok = d[d.n_struct > 0]
    summ = ok.groupby("method").agg(n=("cid", "count"), best_rmsd_median=("best_rmsd", "median"),
                                    best_rmsd_mean=("best_rmsd", "mean"), mean_rmsd_median=("mean_rmsd", "median"),
                                    first_rmsd_median=("first_rmsd", "median"), valid_frac=("valid_frac", "mean"),
                                    **{f"cov@{t_}": (f"cov@{t_}", "mean") for t_ in THRESH},
                                    time_median_s=("time", "median"))
    summ["n_failed"] = d[d.n_struct == 0].groupby("method").size().reindex(summ.index).fillna(0).astype(int)
    summ.to_csv(a.out / "summary.csv")
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
