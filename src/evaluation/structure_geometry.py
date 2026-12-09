"""
Local geometry of the FINAL 3D structures vs DFT, measured identically for every method,
plus a rigid-vs-flexible breakdown of the reconstruction RMSD [R2.5].

Why: local_metrics.py scores GraphChem3D's raw per-bond predictions, which ETKDG does not
have. Here every method is scored on the structure it actually outputs:
  * bond lengths |d - d_DFT| for every bond,
  * bond angles  |α - α_DFT| for every i–j–k with i, k bonded to j,
grouped by all / heavy atoms and by bond type. ETKDG / ETKDG+MMFF use the same seed as
global_eval.py, so they are the same structures that were scored there.

Global metrics that separate what the graph determines from what it does not
(heavy atoms; symmetry-aware: min over graph automorphisms, as in heavy_rmsd):
  * rigid-fragment RMSD: cut the heavy-atom graph at rotatable bonds (RDKit
    RotatableBondSmarts); every rigid core with >= 3 heavy atoms, plus the atoms bonded
    to it across a cut bond, is superimposed on its own; per molecule
    sqrt(Σ n_f·RMSD_f² / Σ n_f). Graph-determined → should be near 0 for a good method.
  * dRMSD: RMS difference of all heavy-atom pair distances (no superposition).
  * TFD: RDKit torsion fingerprint deviation (Schulz-Gasch et al. 2012), 0 = same
    torsions, 1 = maximally different. Torsions about rotatable bonds are NOT fixed by the
    graph: TFD says how close a method lands to the DFT conformer, not whether it is right.

The flexibility breakdown joins global_eval.csv (per-molecule RMSD/validity, already
computed) with the RDKit rotatable-bond count of each molecule.

    uv run python -m src.evaluation.structure_geometry --checkpoint runs/graphchem3d/checkpoints/best_model.pt \
        --split test --global-csv results/global/test/graphchem3d/global_eval.csv --out results/structure/test/graphchem3d
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FLEX_BINS = [(-1, 0, "0"), (0, 2, "1-2"), (2, 5, "3-5"), (5, 1000, ">5")]


def _fmt(o):
    return {1.0: "1", 1.5: "ar", 2.0: "2", 3.0: "3"}.get(o, str(o))


def bond_angle_errors(el, bonds, pos, ref):
    """Per-bond length and per-angle errors of `pos` against `ref` (same atom order)."""
    adj = {i: [] for i in range(len(el))}
    order = {}
    for b in bonds:
        i, j, o = int(b["i"]), int(b["j"]), float(b.get("order", 1.0))
        adj[i].append(j); adj[j].append(i)
        order[(i, j)] = order[(j, i)] = o
    br, ar = [], []
    for (i, j), o in order.items():
        if i < j:
            d, d0 = np.linalg.norm(pos[i] - pos[j]), np.linalg.norm(ref[i] - ref[j])
            br.append(dict(type=f"{'–'.join(sorted([el[i], el[j]]))} ({_fmt(o)})",
                           heavy=el[i] != "H" and el[j] != "H", err=abs(d - d0)))

    def ang(P, a, c, b):
        u, v = P[a] - P[c], P[b] - P[c]
        return np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12), -1, 1)))

    for c in range(len(el)):
        nb = adj[c]
        for x in range(len(nb)):
            for y in range(x + 1, len(nb)):
                a, b = nb[x], nb[y]
                ar.append(dict(type=f"{el[min(a, b, key=lambda k: el[k])]}–{el[c]}–{el[max(a, b, key=lambda k: el[k])]}",
                               heavy=el[a] != "H" and el[b] != "H" and el[c] != "H",
                               err=abs(ang(pos, a, c, b) - ang(ref, a, c, b))))
    return br, ar


def _kabsch_rmsd(P, Q):
    P, Q = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    S[-1] *= d
    return float(np.sqrt(max((P ** 2).sum() + (Q ** 2).sum() - 2 * S.sum(), 0.0) / len(P)))


def rigid_fragments(hmol):
    """Rigid units of a heavy-atom mol: (core atoms, core + atoms across cut bonds)."""
    from rdkit.Chem.Lipinski import RotatableBondSmarts
    cut = {frozenset(m) for m in hmol.GetSubstructMatches(RotatableBondSmarts)}
    n = hmol.GetNumAtoms()
    adj = {i: [] for i in range(n)}
    for b in hmol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append(j); adj[j].append(i)
    seen, frags = set(), []
    for s0 in range(n):
        if s0 in seen:
            continue
        comp, stack = [], [s0]
        seen.add(s0)
        while stack:
            u = stack.pop(); comp.append(u)
            for v in adj[u]:
                if v not in seen and frozenset((u, v)) not in cut:
                    seen.add(v); stack.append(v)
        if len(comp) >= 3:
            ext = set(comp) | {v for u in comp for v in adj[u]}
            frags.append((sorted(comp), sorted(ext)))
    return frags, len(cut)


def global_shape_metrics(mol_ref, pos):
    """Heavy-atom rigid-fragment RMSD, dRMSD, TFD of predicted coords vs mol_ref's conformer."""
    from rdkit import Chem
    from rdkit.Chem import TorsionFingerprints
    from rdkit.Geometry import Point3D
    heavy = [a.GetIdx() for a in mol_ref.GetAtoms() if a.GetAtomicNum() > 1]
    if len(heavy) < 2:                                  # e.g. H2, H2O: nothing to compare
        return dict(frag_rmsd=np.nan, n_frag_atoms=0, drmsd=np.nan, tfd=np.nan, n_rot_cut=0)
    hmol = Chem.RemoveHs(mol_ref)                       # keeps heavy-atom order
    R = mol_ref.GetConformer().GetPositions()[heavy]
    X = np.asarray(pos)[heavy]
    frags, n_rot = rigid_fragments(hmol)
    perms = hmol.GetSubstructMatches(hmol, uniquify=False, maxMatches=1000, useChirality=False) or \
        [tuple(range(len(heavy)))]
    iu = np.triu_indices(len(heavy), 1)
    DR = np.linalg.norm(R[:, None] - R[None], axis=-1)[iu]
    best_f, best_d = np.inf, np.inf
    for pm in perms:
        Xp = X[list(pm)]                                 # predicted coords relabelled by the automorphism
        if frags:
            num = sum(len(e) * _kabsch_rmsd(Xp[e], R[e]) ** 2 for _, e in frags)
            best_f = min(best_f, np.sqrt(num / sum(len(e) for _, e in frags)))
        DX = np.linalg.norm(Xp[:, None] - Xp[None], axis=-1)[iu]
        best_d = min(best_d, float(np.sqrt(np.mean((DX - DR) ** 2))) if len(DR) else 0.0)
    prb = Chem.Mol(mol_ref)
    conf = prb.GetConformer()
    for i, (x, y, z) in enumerate(pos):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    try:
        tfd = float(TorsionFingerprints.GetTFDBetweenMolecules(mol_ref, prb))
    except Exception:
        tfd = np.nan
    return dict(frag_rmsd=best_f if frags else np.nan, n_frag_atoms=sum(len(e) for _, e in frags),
                drmsd=best_d, tfd=tfd, n_rot_cut=n_rot)


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(x.size), mae=float(x.mean()) if x.size else None,
                rmse=float(np.sqrt((x ** 2).mean())) if x.size else None,
                p95=float(np.percentile(x, 95)) if x.size else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--split-file", default="splits/split_seed42.json")
    ap.add_argument("--csv-dir", default="Database_final")
    ap.add_argument("--global-csv", type=Path, nargs="*", default=[],
                    help="global_eval.csv file(s) of the same split → flexibility breakdown (concatenated)")
    ap.add_argument("--mmff", action="store_true", help="also score graphchem3d_mmff (GraphChem3D + MMFF94)")
    ap.add_argument("--dg", action="store_true", help="also score graphchem3d_dg (reconstruct_dg)")
    ap.add_argument("--planarity", action="store_true",
                    help="also score graphchem3d_planarity (planarity restraint on, weight PLANARITY_WEIGHT)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import torch
    from rdkit.Chem import rdMolDescriptors
    from src.evaluation.global_eval import mmff_relax, run_rdkit
    from src.evaluation.molio import iter_split_molecules, to_rdkit
    from src.reconstruction.pipeline import reconstruct
    from src.reconstruction.reconstruction import load_trained_model

    model, vocab, device = load_trained_model(a.checkpoint, a.config)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"]
    sp = json.load(open(a.split_file))
    if a.split == "test":
        cids = set(sp["test"])
    else:
        cids = set(sp["folds"][ck["data"].get("current_fold", 1)])

    rows_b, rows_a, flex, rows_g = [], [], [], []
    for k, (cid, el, bonds, dft) in enumerate(iter_split_molecules(a.csv_dir, cids)):
        if a.limit and k >= a.limit:
            break
        mol = to_rdkit(el, bonds, dft)
        flex.append(dict(cid=cid, n_rot=rdMolDescriptors.CalcNumRotatableBonds(mol) if mol is not None else np.nan,
                         n_heavy=sum(e != "H" for e in el)))
        structs = {}
        p, _ = reconstruct(model, el, bonds, vocab, device, int(ck["data"]["max_bonds"]), refine_steps=True)
        structs["graphchem3d"] = p
        if a.planarity:
            from src.reconstruction.pipeline import PLANARITY_WEIGHT
            structs["graphchem3d_planarity"] = reconstruct(model, el, bonds, vocab, device,
                                                           int(ck["data"]["max_bonds"]), refine_steps=True,
                                                           w_planar=PLANARITY_WEIGHT)[0]
        if a.dg:
            from src.reconstruction.pipeline import reconstruct_dg
            structs["graphchem3d_dg"] = reconstruct_dg(model, el, bonds, vocab, device, int(ck["data"]["max_bonds"]))[0]
        if a.mmff and mol is not None:
            structs["graphchem3d_mmff"] = mmff_relax(mol, p)[0]
        if mol is not None:
            for name, mm in (("etkdg", False), ("etkdg_mmff", True)):
                p, *_ = run_rdkit(mol, mm)
                if p is not None:
                    structs[name] = p
        for name, p in structs.items():
            br, ar = bond_angle_errors(el, bonds, np.asarray(p), dft)
            rows_b += [dict(cid=cid, method=name, **r) for r in br]
            rows_a += [dict(cid=cid, method=name, **r) for r in ar]
            if mol is not None:
                try:
                    gm = global_shape_metrics(mol, np.asarray(p))
                except Exception as ex:                # record, never drop the molecule silently
                    print(f"shape metrics failed cid={cid} {name}: {ex}", flush=True)
                    gm = dict(frag_rmsd=np.nan, n_frag_atoms=0, drmsd=np.nan, tfd=np.nan, n_rot_cut=0)
                rows_g.append(dict(cid=cid, method=name, **gm))
        if (k + 1) % 100 == 0:
            print(f"{k + 1} molecules", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    B, A, F, Gm = pd.DataFrame(rows_b), pd.DataFrame(rows_a), pd.DataFrame(flex), pd.DataFrame(rows_g)
    # only molecules every method produced, so the comparison is on identical sets
    common = set.intersection(*(set(B[B.method == m].cid) for m in B.method.unique()))
    B, A, Gm = B[B.cid.isin(common)], A[A.cid.isin(common)], Gm[Gm.cid.isin(common)]
    Gm.to_csv(a.out / "shape_metrics.csv", index=False)
    summ = {"n_molecules": len(common)}
    for m in sorted(B.method.unique()):
        b, an = B[B.method == m], A[A.method == m]
        summ[m] = {"bond_all": stats(b.err), "bond_heavy": stats(b[b.heavy].err),
                   "angle_all": stats(an.err), "angle_heavy": stats(an[an.heavy].err)}
        g = Gm[Gm.method == m]
        for col in ("frag_rmsd", "drmsd", "tfd"):
            v = g[col].dropna()
            summ[m][col] = dict(n=int(v.size), median=float(v.median()) if v.size else None,
                                mean=float(v.mean()) if v.size else None)
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))
    B.groupby(["type", "method"]).err.agg(["count", "mean"]).unstack("method").sort_values(
        ("count", "graphchem3d"), ascending=False).to_csv(a.out / "bond_by_type.csv")
    A.groupby(["type", "method"]).err.agg(["count", "mean"]).unstack("method").sort_values(
        ("count", "graphchem3d"), ascending=False).to_csv(a.out / "angle_by_type.csv")
    F.to_csv(a.out / "flexibility.csv", index=False)

    gcsv = [g for g in a.global_csv if g.exists()]
    if gcsv:
        G = pd.concat([pd.read_csv(g) for g in gcsv]).drop_duplicates(["cid", "method"]).merge(F, on="cid").merge(Gm, on=["cid", "method"], how="left")
        G["flex_bin"] = pd.cut(G.n_rot, [lo for lo, _, _ in FLEX_BINS] + [FLEX_BINS[-1][1]],
                               labels=[l for *_, l in FLEX_BINS])
        valid_col = "valid_all" if "valid_all" in G else None
        agg = {"rmsd_heavy": ["count", "median", "mean"], "frag_rmsd": ["median"], "drmsd": ["median"],
               "tfd": ["median"]}
        if valid_col:
            agg[valid_col] = ["mean"]
        T = G.groupby(["flex_bin", "method"], observed=True).agg(agg)
        T.columns = ["_".join(c) for c in T.columns]
        T.to_csv(a.out / "rmsd_by_flexibility.csv")
        print(T.round(3).to_string())
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
