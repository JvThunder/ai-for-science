"""
Where do the methods fail?  Final-structure quality (from global_eval.csv) broken down by chemistry
class of the molecule, for every method in the file. A molecule can be in several classes; every
class is reported (no hand-picked rows), with its size n.

Classes: size bins (heavy atoms), rotatable-bond bins, ring features (aromatic, fused, large ring > 8,
macrocycle ≥ 12), charged (non-zero formal charge on any atom), heteroatom families (halogen, S, P,
B/Si/Se/other rare elements), and "CHNO only".

    uv run python -m src.analysis.error_by_class --global-csv results/global/val/graphchem3d/global_eval.csv \
        --split val --out results/error_by_class/val/graphchem3d
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def classify(mol):
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.Lipinski import RotatableBondSmarts
    heavy = mol.GetNumHeavyAtoms()
    n_rot = len(mol.GetSubstructMatches(RotatableBondSmarts))
    ri = mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]
    sizes = [len(r) for r in rings]
    els = {a.GetSymbol() for a in mol.GetAtoms()}
    fused = any(len(rings[i] & rings[j]) >= 2 for i in range(len(rings)) for j in range(i + 1, len(rings)))
    c = {
        "heavy_atoms": ("≤10" if heavy <= 10 else "11–20" if heavy <= 20 else "21–30" if heavy <= 30 else ">30"),
        "rotatable_bonds": ("0" if n_rot == 0 else "1–3" if n_rot <= 3 else "4–7" if n_rot <= 7 else "≥8"),
        "acyclic": not rings,
        "aromatic": rdMolDescriptors.CalcNumAromaticRings(mol) > 0,
        "fused_rings": fused,
        "large_ring_gt8": any(s > 8 for s in sizes),
        "macrocycle_ge12": any(s >= 12 for s in sizes),
        "small_ring_3_4": any(s <= 4 for s in sizes),
        "charged": any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()),
        "halogen": bool(els & {"F", "Cl", "Br", "I"}),
        "sulfur": "S" in els,
        "phosphorus": "P" in els,
        "rare_element": bool(els - {"H", "C", "N", "O", "F", "Cl", "Br", "I", "S", "P"}),
        "CHNO_only": els <= {"H", "C", "N", "O"},
    }
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--global-csv", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--fold", type=int, default=1, help="val fold (the checkpoint's current_fold)")
    ap.add_argument("--split-file", default="splits/split_seed42.json")
    ap.add_argument("--csv-dir", default="Database_final")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from src.evaluation.molio import iter_split_molecules, to_rdkit

    g = pd.read_csv(a.global_csv)
    g = g[g.method != "dft_reference"]
    # compare methods on the same molecules: keep those that every method has
    common = set.intersection(*(set(s.cid) for _, s in g.groupby("method")))
    if len(common) < g.cid.nunique():
        print(f"restricting to {len(common)} molecules common to all methods (of {g.cid.nunique()})")
    g = g[g.cid.isin(common)]
    sp = json.load(open(a.split_file))
    allowed = set(sp["folds"][a.fold]) if a.split == "val" else set(sp["test"])
    cids = set(g.cid) & allowed
    if len(cids) < g.cid.nunique():
        raise SystemExit(f"{g.cid.nunique() - len(cids)} molecules of the csv are not in the {a.split} split")
    rows = []
    for cid, el, b, _ in iter_split_molecules(a.csv_dir, cids):
        mol = to_rdkit(el, b)
        if mol is not None:
            rows.append(dict(cid=cid, **classify(mol)))
    cls = pd.DataFrame(rows)
    d = g.merge(cls, on="cid")
    out = []
    for col in cls.columns[1:]:
        for val, sub in d.groupby(col):
            if isinstance(val, (bool, np.bool_)) and not val:
                continue
            label = col if isinstance(val, (bool, np.bool_)) else f"{col}={val}"
            for m, s in sub.groupby("method"):
                out.append(dict(cls=label, method=m, n=len(s), rmsd_median=s.rmsd_heavy.median(),
                                rmsd_mean=s.rmsd_heavy.mean(), valid=s.valid_all.mean(),
                                planar=s.planarity_ok.mean(), conn=s.connectivity_ok.mean()))
    res = pd.DataFrame(out)
    a.out.mkdir(parents=True, exist_ok=True)
    cls.to_csv(a.out / "classes.csv", index=False)
    res.to_csv(a.out / "error_by_class.csv", index=False)
    pd.set_option("display.width", 250)
    for metric in ("rmsd_median", "valid"):
        t = res.pivot_table(index="cls", columns="method", values=metric)
        t.insert(0, "n", res.groupby("cls").n.max())
        print(f"\n{metric}\n" + t.round(3).to_string())


if __name__ == "__main__":
    main()
