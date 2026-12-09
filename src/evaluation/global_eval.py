"""
Whole-molecule evaluation on the TEST split (R2.7, R1.3, R1.17 quality part).

For every test molecule and every method, records:
  wall-clock time (per phase for GraphChem3D), heavy-atom and all-atom RMSD to
  the DFT geometry (symmetry-aware), PoseBusters checks (src/evaluation/posebusters_eval.py; headline validity:
  pb_valid, pb_geometry_valid), in-house checks (src/evaluation/validity.py: valid_all),
  and the MMFF energy of the structure relative to the MMFF-minimised DFT
  geometry (ΔE, kcal/mol; single point, plus after a short 200-step relaxation).

Methods: see src/evaluation/methods.py (graphchem3d = the default pipeline; etkdg, etkdg_mmff = baselines).

Usage::

    uv run python -m src.evaluation.global_eval --checkpoint runs/graphchem3d/checkpoints/best_model.pt \
        --split test --out results/global/test/graphchem3d [--stereo] [--limit 200]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation import posebusters_eval, validity  # noqa: E402
from src.evaluation.molio import heavy_rmsd, iter_split_molecules, to_rdkit  # noqa: E402

from src.evaluation.methods import METHODS as ALL_METHODS  # noqa: E402

METHODS = ["graphchem3d", "graphchem3d_placement", "etkdg", "etkdg_mmff"]   # default set


def mmff_energy(mol, coords, relax_steps=0):
    """MMFF94 energy (kcal/mol) at coords, optionally after `relax_steps` minimisation."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    props = AllChem.MMFFGetMoleculeProperties(m)
    if props is None:
        return np.nan
    ff = AllChem.MMFFGetMoleculeForceField(m, props)
    if ff is None:
        return np.nan
    try:
        if relax_steps:
            ff.Minimize(maxIts=relax_steps)
        return float(ff.CalcEnergy())
    except RuntimeError:
        # degenerate geometry (e.g. coincident atoms) — RDKit's line search fails
        return np.nan


def mmff_relax(mol, coords, max_iters=2000):
    """MMFF94-optimise `coords` (same settings as etkdg_mmff). Returns (coords, converged, seconds);
    (input coords, None, s) when MMFF has no parameters for the molecule."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    t = time.perf_counter()
    try:
        conv = AllChem.MMFFOptimizeMolecule(m, maxIters=max_iters)   # 0 = converged, -1 = no params
    except Exception:
        conv = -1
    dt = time.perf_counter() - t
    if conv == -1:
        return np.asarray(coords), None, dt
    return m.GetConformer().GetPositions(), conv == 0, dt


def run_rdkit(mol, with_mmff, seed=42):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    t = time.perf_counter()
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cid = AllChem.EmbedMolecule(m, params)
    if cid != 0:                       # documented fallback for difficult molecules
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(m, params)
    status = "ok" if cid == 0 else "embed_fail"
    conv = None
    if cid == 0 and with_mmff:
        conv = AllChem.MMFFOptimizeMolecule(m, maxIters=2000)  # 0 = converged
    dt = time.perf_counter() - t
    if cid != 0:
        return None, dt, status, conv
    return m.GetConformer().GetPositions(), dt, status, conv


def aromatic_rings(mol):
    ri = mol.GetRingInfo()
    return [r for r in ri.AtomRings() if all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in r)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    ap.add_argument("--split-file", default="splits/split_seed42.json")
    ap.add_argument("--csv-dir", default="Database_final")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--methods", nargs="*", default=METHODS, choices=ALL_METHODS)
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="val = fold `--fold` of the CV folds (for model selection); test = held-out")
    ap.add_argument("--w-planar", type=float, default=None,
                    help="weight of the planarity restraint for graphchem3d_planarity (default PLANARITY_WEIGHT)")
    ap.add_argument("--start", choices=["degree", "center"], default="degree",
                    help="placement start atom: highest degree (default) or midpoint of the graph diameter")
    ap.add_argument("--no-stereo-strict", dest="stereo_strict", action="store_false",
                    help="refinement may invert known stereocentres (behaviour before 2026-12-09, F42); "
                         "by default it keeps them (only matters with --stereo)")
    ap.add_argument("--no-posebusters", dest="posebusters", action="store_false",
                    help="skip the PoseBusters checks (~0.1–0.8 s per structure; on by default)")
    ap.add_argument("--stereo", action="store_true",
                    help="give R/S + E/Z tags (from the DFT reference, = isomeric SMILES) to GraphChem3D and ETKDG; "
                         "adds stereo_correct per molecule")
    ap.add_argument("--fold", type=int, default=None,
                    help="val fold; default: the checkpoint's own data.current_fold (never a training fold)")
    args = ap.parse_args()

    import torch
    from src.reconstruction.reconstruction import load_trained_model, reconstruct_from_center
    from src.reconstruction.pipeline import PLANARITY_WEIGHT, MolGraph, choose_start_atom, reconstruct
    w_planar = args.w_planar if args.w_planar is not None else PLANARITY_WEIGHT
    start = "center" if args.start == "center" else None

    model, vocab, device = load_trained_model(str(args.checkpoint), str(args.config))
    _ckcfg = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]
    max_bonds = int(_ckcfg["data"]["max_bonds"])
    if args.split == "val":
        ck_fold = _ckcfg["data"].get("current_fold", 1)
        if args.fold is None:
            args.fold = ck_fold
        elif args.fold != ck_fold:
            raise SystemExit(f"--fold {args.fold} is a training fold of this checkpoint (val fold {ck_fold})")
    _s = json.load(open(args.split_file))
    test = set(_s["test"]) if args.split == "test" else set(_s["folds"][args.fold])
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (cid, el, bonds, dft) in enumerate(iter_split_molecules(args.csv_dir, test)):
        if args.limit and k >= args.limit:
            break
        mol = to_rdkit(el, bonds, dft)
        rings = aromatic_rings(mol) if mol is not None else None
        st_mol, st_ref = None, None
        if args.stereo and mol is not None:
            from src.evaluation.molio import stereo_labels
            st_mol, ref_atoms, ref_bonds = stereo_labels(mol)
            st_ref = (ref_atoms, ref_bonds)
        e_ref = np.nan
        if mol is not None:
            e_ref = mmff_energy(mol, dft, relax_steps=2000)   # MMFF minimum near the DFT structure
        results = {}
        if "graphchem3d_original" in args.methods:
            g = MolGraph.from_bond_dicts(el, bonds, canonical=False)
            t = time.perf_counter()
            with torch.no_grad():
                p, *_ = reconstruct_from_center(model, el, bonds, vocab, device, max_bonds,
                                                choose_start_atom(g))
            results["graphchem3d_original"] = (p, time.perf_counter() - t, {})
        if {"graphchem3d", "graphchem3d_placement", "graphchem3d_mmff"} & set(args.methods):
            p, info = reconstruct(model, el, bonds, vocab, device, max_bonds, refine_steps=True, stereo_mol=st_mol,
                                  start=start, stereo_strict=args.stereo_strict)
            t_p1 = info["t_graph"] + info["t_predict"] + info["t_place"]
            results["graphchem3d_placement"] = (info["pos_phase1"], t_p1, info)
            results["graphchem3d"] = (p, info["t_total"], info)
        if "graphchem3d_planarity" in args.methods:
            p, info = reconstruct(model, el, bonds, vocab, device, max_bonds, refine_steps=True, stereo_mol=st_mol,
                                  start=start, w_planar=w_planar, stereo_strict=args.stereo_strict)
            results["graphchem3d_planarity"] = (p, info["t_total"], info)
        if "graphchem3d_dg" in args.methods:
            from src.reconstruction.pipeline import reconstruct_dg
            p, info = reconstruct_dg(model, el, bonds, vocab, device, max_bonds, stereo_mol=st_mol,
                                     refine_kw={"stereo_strict": args.stereo_strict})
            results["graphchem3d_dg"] = (p, info["t_total"] if "t_total" in info else np.nan, info)
        if "graphchem3d_mmff" in args.methods and mol is not None:
            p, _, info = results["graphchem3d"]
            q, conv, dt = mmff_relax(mol, p)
            results["graphchem3d_mmff"] = (q, info["t_total"] + dt, {**info, "mmff_converged": conv})
        for name, mm in (("etkdg", False), ("etkdg_mmff", True)):
            if name in args.methods and mol is not None:
                p, dt, status, conv = run_rdkit(st_mol if st_mol is not None else mol, mm)
                results[name] = (p, dt, {"status": status, "mmff_converged": conv == 0 if conv is not None else None})
        for name, (p, dt, info) in results.items():
            if name not in args.methods:
                continue
            row = dict(cid=cid, method=name, n_atoms=len(el), n_bonds=len(bonds), time_s=dt)
            if p is None:
                row["status"] = info.get("status", "fail")
                rows.append(row)
                continue
            row["status"] = "ok"
            if mol is not None:
                try:
                    row["rmsd_heavy"], row["rmsd_all"] = heavy_rmsd(mol, p)
                except Exception as e:  # pragma: no cover
                    row["rmsd_error"] = str(e)[:80]
                row["dE_mmff_sp"] = mmff_energy(mol, p) - e_ref
                row["dE_mmff_relax200"] = mmff_energy(mol, p, relax_steps=200) - e_ref
            row.update(validity.check(el, bonds, p, rings))
            if args.posebusters:                  # standard checks (headline validity, HUMAN_TODO E1)
                row.update(posebusters_eval.check(mol, p))
            if st_ref is not None and (st_ref[0] or st_ref[1]):
                from src.evaluation.molio import stereo_labels
                from rdkit import Chem
                mo = Chem.Mol(mol)
                conf = mo.GetConformer()
                for ii, xyz in enumerate(np.asarray(p, float)):
                    conf.SetAtomPosition(ii, [float(c) for c in xyz])
                _, oa, ob = stereo_labels(mo)
                n_el = len(st_ref[0]) + len(st_ref[1])
                row["stereo_correct"] = (sum(oa.get(i) == c for i, c in st_ref[0].items()) +
                                         sum(ob.get(ij) == c for ij, c in st_ref[1].items())) / n_el
            for key in ("t_graph", "t_predict", "t_place", "t_refine"):
                if key in info:
                    row[key] = info[key]
            if "anchoring" in info:
                row.update({f"anchor_{a}": c for a, c in info["anchoring"].items()})
            if "mmff_converged" in info:
                row["mmff_converged"] = info["mmff_converged"]
            rows.append(row)
        # also validate the DFT reference itself (sanity check of the thresholds)
        r = dict(cid=cid, method="dft_reference", n_atoms=len(el), n_bonds=len(bonds), status="ok",
                 rmsd_heavy=0.0, rmsd_all=0.0)
        r.update(validity.check(el, bonds, dft, rings))
        if args.posebusters:
            r.update(posebusters_eval.check(mol, dft))
        rows.append(r)
        if (k + 1) % 50 == 0:
            print(f"{k + 1} molecules", flush=True)
            pd.DataFrame(rows).to_csv(args.out / "global_eval.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "global_eval.csv", index=False)
    summary = summarise(df)
    summary.to_csv(args.out / "summary.csv")
    print(summary.to_string())


def summarise(df):
    ok = df[df.status == "ok"]
    agg = {
        "n": ("cid", "count"),
        "rmsd_heavy_median": ("rmsd_heavy", "median"),
        "rmsd_heavy_mean": ("rmsd_heavy", "mean"),
        "rmsd_all_median": ("rmsd_all", "median"),
        "connectivity_ok_frac": ("connectivity_ok", "mean"),
        "bond_outlier_frac_mean": ("bond_outlier_frac", "mean"),
        "clash_free_frac": ("clashes", lambda c: float(np.mean(c == 0))),
        "fragments_ok_frac": ("fragments_ok", "mean"),
        "pb_valid_frac": ("pb_valid", "mean"),
        "pb_geometry_valid_frac": ("pb_geometry_valid", "mean"),
        "valid_all_frac": ("valid_all", "mean"),
        "stereo_correct_mean": ("stereo_correct", "mean"),          # molecules with a stereo element only
        "stereo_all_correct_frac": ("stereo_correct", lambda c: float(np.mean(c.dropna() == 1)) if c.notna().any() else np.nan),
        "time_s_median": ("time_s", "median"),
    }
    if "arom_substituent_max_dev" in ok:
        agg["arom_subst_dev_median"] = ("arom_substituent_max_dev", "median")
    if "dE_mmff_relax200" in ok:
        agg["dE_relax200_median"] = ("dE_mmff_relax200", "median")
    s = ok.groupby("method").agg(**{k: v for k, v in agg.items() if v[0] in ok.columns})
    s["n_failed"] = df[df.status != "ok"].groupby("method").size().reindex(s.index).fillna(0).astype(int)
    return s


if __name__ == "__main__":
    main()
