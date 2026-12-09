"""
Example structures, side by side: ground truth (DFT) vs ETKDG vs GraphChem3D (original) vs GraphChem3D.

(a) Validation molecules (fold-1 val, never test): the molecules of the first --pool val molecules whose
    heavy-atom count is closest to the --quantiles of heavy-atom count (fixed rule, not picked by eye).
    Every structure is superimposed on DFT (heavy atoms, no reflection); RMSD in the panel title.
(b) Polymers (hand-built graphs, no DFT exists), with validity and wall time.

GraphChem3D, original = the original training settings (--original-checkpoint, runs/original) + the
     original placement-only code (reconstruct_from_center), as in the first submission.
GraphChem3D = the final model (--checkpoint) + the default pipeline (placement + refinement).
GraphChem3D + planarity = the same with the optional aromatic planarity restraint (--planarity-column).
Stereo tags (from DFT, = isomeric SMILES) go to ETKDG and GraphChem3D for (a); the original model cannot use them.

    uv run python -m src.analysis.example_gallery --checkpoint runs/graphchem3d/checkpoints/best_model.pt \
        --out results/examples
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

CPK = {"H": "#E8E8E8", "C": "#505050", "N": "#3050F8", "O": "#FF2010", "F": "#7FD03B", "Cl": "#1FF01F",
       "Br": "#A62929", "I": "#940094", "S": "#E0C020", "P": "#FF8000", "Si": "#DAA520", "B": "#FFB5B5"}
SIZE = {"H": 14}
POLY_NAMES = {"peg": "PEG", "polystyrene": "Polystyrene", "polyester": "Polyester", "ptfe": "PTFE"}


# ---------------------------------------------------------------------------- geometry helpers
def kabsch(P, Q, w):
    """Rotation R, translation t minimising Σ w |R·P + t − Q|² (proper rotation only)."""
    w = w / w.sum()
    pc, qc = (w[:, None] * P).sum(0), (w[:, None] * Q).sum(0)
    H = ((P - pc) * w[:, None]).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def principal_frame(X, w=None):
    w = np.ones(len(X)) if w is None else w
    c = (w[:, None] * X).sum(0) / w.sum()
    _, _, Vt = np.linalg.svd((X - c) * np.sqrt(w[:, None]), full_matrices=False)
    if np.linalg.det(Vt) < 0:
        Vt[2] *= -1
    return c, Vt


def draw(ax, el, bonds, X, title, show_h=True, scale=1.0, note=None, note_color="black"):
    """Depth-sorted 2D ball-and-stick (X already in the view frame: x right, y up, z towards viewer)."""
    keep = np.array([show_h or e != "H" for e in el])
    items = []
    for b in bonds:
        i, j = int(b["i"]), int(b["j"])
        if not (keep[i] and keep[j]):
            continue
        z = 0.5 * (X[i, 2] + X[j, 2])
        m = 0.5 * (X[i] + X[j])
        for a, mid in ((i, m), (j, m)):
            items.append((z - 0.01, "b", (X[a, :2], mid[:2], CPK.get(el[a], "#FF1493"),
                                          2.2 * scale if el[a] != "H" else 1.2 * scale)))
    for i in np.where(keep)[0]:
        items.append((X[i, 2], "a", (X[i, :2], CPK.get(el[i], "#FF1493"), SIZE.get(el[i], 40) * scale)))
    for _, kind, d in sorted(items, key=lambda t: t[0]):
        if kind == "b":
            ax.plot([d[0][0], d[1][0]], [d[0][1], d[1][1]], color=d[2], lw=d[3], solid_capstyle="round", zorder=1)
        else:
            ax.scatter([d[0][0]], [d[0][1]], s=d[2], c=[d[1]], edgecolors="black", linewidths=0.4, zorder=2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)
    if note:
        ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top", fontsize=8, color=note_color)


def molblock(el, bonds, pos, title):
    """MDL molfile (V2000) with the *input graph's* bonds (a viewer that guessed bonds from distances
    would hide broken structures). Aromatic bonds (order 1.5) as type 4."""
    lines = [title[:80], "  GraphChem3D          3D", "",
             f"{len(el):3d}{len(bonds):3d}  0  0  0  0  0  0  0  0999 V2000"]
    for e, (x, y, z) in zip(el, np.asarray(pos, float)):
        lines.append(f"{x:10.4f}{y:10.4f}{z:10.4f} {e:<3} 0  0  0  0  0  0  0  0  0  0  0  0")
    for bd in bonds:
        o = float(bd.get("order", 1.0))
        t = 4 if o == 1.5 else int(round(o))
        lines.append(f"{int(bd['i']) + 1:3d}{int(bd['j']) + 1:3d}{t:3d}  0")
    lines.append("M  END")
    return "\n".join(lines)


def _graph_ball(el, bonds, start, depth):
    adj = {i: [] for i in range(len(el))}
    for x in bonds:
        adj[int(x["i"])].append(int(x["j"]))
        adj[int(x["j"])].append(int(x["i"]))
    seen, front = {start}, [start]
    for _ in range(depth):
        front = [v for u in front for v in adj[u] if v not in seen and not seen.add(v)]
    return seen


def failures(v):
    """Human-readable list of failed validity checks (validity.check)."""
    bad = [k.replace("_ok", "") for k, x in v.items() if k.endswith("_ok") and not bool(x)]
    if v.get("clashes", 0):
        bad.append(f"{v['clashes']} clashes")
    if v.get("bond_outlier_frac", 0.0) > 0:
        bad.append(f"bond outliers {100 * v['bond_outlier_frac']:.1f}%")
    return bad


# ---------------------------------------------------------------------------- methods
def run_etkdg(mol_noconf, seed=42):
    from rdkit.Chem import AllChem
    from rdkit import Chem
    m = Chem.Mol(mol_noconf)
    m.RemoveAllConformers()
    p = AllChem.ETKDGv3()
    p.randomSeed = seed
    t = time.perf_counter()
    cid = AllChem.EmbedMolecule(m, p)
    if cid != 0:
        p.useRandomCoords = True
        cid = AllChem.EmbedMolecule(m, p)
    dt = time.perf_counter() - t
    return (m.GetConformer().GetPositions() if cid == 0 else None), dt


def run_original(orig, el, bonds):
    import torch
    from reconstruction.reconstruction import reconstruct_from_center
    from src.reconstruction.pipeline import MolGraph, choose_start_atom
    model, vocab, dev = orig
    g = MolGraph.from_bond_dicts(el, bonds, canonical=False)
    t = time.perf_counter()
    with torch.no_grad():
        p, *_ = reconstruct_from_center(model, el, bonds, vocab, dev, model.max_bonds, choose_start_atom(g))
    return np.asarray(p, float), time.perf_counter() - t


def run_graphchem3d(m, el, bonds, stereo_mol=None, pipeline="full", planarity=False):
    from src.reconstruction.pipeline import PLANARITY_WEIGHT, reconstruct_auto
    model, vocab, dev = m
    t = time.perf_counter()
    p, info = reconstruct_auto(model, el, bonds, vocab, dev, model.max_bonds, pipeline=pipeline,
                               stereo_mol=stereo_mol, w_planar=PLANARITY_WEIGHT if planarity else 0.0)
    return p, time.perf_counter() - t, info["pipeline"]


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/graphchem3d/checkpoints/best_model.pt")
    ap.add_argument("--original-checkpoint", default="runs/original/checkpoints/best_model.pt")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--pool", type=int, default=300)
    ap.add_argument("--quantiles", type=float, nargs="+", default=[0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95])
    ap.add_argument("--polymers", nargs="+", default=["peg:60", "peg:200", "polystyrene:30", "polystyrene:80", "polyester:30", "ptfe:150"],
                    help="name:size (repeat units; PTFE: carbons)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--zoom-depth", type=int, default=10)
    ap.add_argument("--pipeline", default="full", choices=["full", "auto", "dg"],
                    help="full = placement + refinement for every molecule (default); auto = dg up to 250 bonds")
    ap.add_argument("--no-planarity-column", action="store_true",
                    help="leave out the 'GraphChem3D + planarity restraint' column")
    ap.add_argument("--out", type=Path, default=Path("results/examples"))
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from rdkit import Chem
    from src.evaluation import posebusters_eval, validity
    from src.evaluation.global_eval import aromatic_rings
    from src.evaluation.molio import heavy_rmsd, iter_split_molecules, to_rdkit
    from src.evaluation.molio import stereo_labels
    from src.reconstruction.reconstruction import load_trained_model

    a.out.mkdir(parents=True, exist_ok=True)
    gc3d = load_trained_model(a.checkpoint, a.config, device=a.device)
    orig = load_trained_model(a.original_checkpoint, a.config, device=a.device)
    G, GO, GP = "GraphChem3D", "GraphChem3D, original", "GraphChem3D + planarity restraint"
    gcols = [GO, G] + ([] if a.no_planarity_column else [GP])
    rows = []
    structs = []      # (group, group label, method, note, valid, molblock) → .sdf files + 3D viewer

    # (a) validation molecules -------------------------------------------------------------
    fold = 1
    val = set(json.load(open("splits/split_seed42.json"))["folds"][fold])
    pool = []
    for k, (cid, el, b, dft) in enumerate(iter_split_molecules("Database_final", val)):
        if k >= a.pool:
            break
        pool.append((cid, el, b, np.asarray(dft, float), sum(e != "H" for e in el)))
    sizes = np.array([p[4] for p in pool])
    picks = []
    for q in a.quantiles:
        target = np.quantile(sizes, q)
        for i in np.argsort(np.abs(sizes - target), kind="stable"):
            if i not in picks and to_rdkit(pool[i][1], pool[i][2], pool[i][3]) is not None:
                picks.append(i)
                break

    cols = ["DFT (ground truth)", "ETKDG"] + gcols
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(16, 3.2 * len(picks)))
    for r, i in enumerate(picks):
        cid, el, b, dft, nh = pool[i]
        ref = to_rdkit(el, b, dft)
        ref_st, _, _ = stereo_labels(ref)
        rings = aromatic_rings(ref)
        res = {"DFT (ground truth)": (dft, 0.0, "")}
        p, dt = run_etkdg(ref_st)
        res["ETKDG"] = (p, dt, "")
        p, dt = run_original(orig, el, b)
        res[GO] = (p, dt, "")
        res[G] = run_graphchem3d(gc3d, el, b, stereo_mol=ref_st, pipeline=a.pipeline)
        if GP in cols:
            res[GP] = run_graphchem3d(gc3d, el, b, stereo_mol=ref_st, pipeline=a.pipeline, planarity=True)
        heavy = np.array([e != "H" for e in el], float)
        c0, V = principal_frame(dft, heavy)
        for cidx, name in enumerate(cols):
            ax = axes[r, cidx]
            pos, dt, pl = res[name]
            if pos is None:
                ax.axis("off")
                ax.set_title(f"{name}\nembedding failed", fontsize=9)
                continue
            if name != "DFT (ground truth)":
                R, t = kabsch(pos, dft, heavy)
                pos = pos @ R.T + t
            X = (pos - c0) @ V.T
            v = validity.check(el, b, pos, rings)
            # headline validity = PoseBusters geometry checks (standard; chemistry checks fail equally for DFT)
            pbr = posebusters_eval.check(ref, pos)
            ok = bool(pbr["pb_geometry_valid"]) if pbr["pb_geometry_valid"] == pbr["pb_geometry_valid"] else bool(v["valid_all"])
            rmsd = heavy_rmsd(ref, pos)[0] if name != "DFT (ground truth)" else 0.0
            bad = [f"PoseBusters: {t_.replace('_', ' ')}" for t_ in posebusters_eval.GEOMETRY
                   if pbr.get(posebusters_eval._key(t_)) is False]
            title = f"{name} ({pl})" if name == G and pl != "full" else name
            if name == "DFT (ground truth)":
                title = f"CID {cid}, {nh} heavy atoms\n{title}"
            else:
                title = f"\n{title}"
            note = ("" if name == "DFT (ground truth)" else
                    f"RMSD {rmsd:.2f} Å · {'valid' if ok else 'invalid: ' + ', '.join(bad)}")
            draw(ax, el, b, X, title, note=note, note_color="black" if ok else "#C00000")
            structs.append(dict(group=f"val_{cid}", kind="val", title=f"CID {cid}",
                                subtitle=f"{nh} heavy atoms · {len(b)} bonds", method=name,
                                reference=(name == "DFT (ground truth)"), valid=ok,
                                failures=bad, rmsd=(None if name == "DFT (ground truth)" else float(rmsd)),
                                seconds=(None if name == "DFT (ground truth)" else float(dt)),
                                molblock=molblock(el, b, pos, f"{cid} {name}")))
            rows.append(dict(panel="val", cid=cid, heavy_atoms=nh, method=name, pipeline=pl, rmsd_heavy=rmsd,
                             valid=ok, posebusters_valid=pbr["pb_valid"], in_house_valid=bool(v["valid_all"]),
                             failed=";".join(bad), seconds=dt))
    fig.suptitle("Validation molecules (fold-1 val; sizes at the " + "/".join(f"{q*100:g}" for q in a.quantiles) +
                 "th percentile of the first "
                 f"{a.pool}), superimposed on DFT", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out / "examples_val_molecules.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # (b) polymers ---------------------------------------------------------------------------
    from src.reconstruction import molecules as M
    build = {"peg": M.PEG.create_topology, "polystyrene": M.Polystyrene.create_topology,
             "polyester": M.Polyester.create_topology, "ptfe": M.PTFE.create_topology}
    pcols = ["ETKDG"] + gcols
    # two rows per polymer: whole chain (heavy atoms) and a close-up of its middle (all atoms)
    fig, axes = plt.subplots(2 * len(a.polymers), len(pcols), figsize=(20, 5.6 * len(a.polymers)),
                             gridspec_kw={"height_ratios": [1, 1.5] * len(a.polymers)})
    axes = np.atleast_2d(axes)
    for r, spec in enumerate(a.polymers):
        name, n = spec.split(":")
        el, b = build[name](int(n))
        mol = to_rdkit(el, b)
        rings = aromatic_rings(mol) if mol is not None else None
        res = {}
        p, dt = run_etkdg(mol) if mol is not None else (None, 0.0)
        res["ETKDG"] = (p, dt, "")
        p, dt = run_original(orig, el, b)
        res[GO] = (p, dt, "")
        res[G] = run_graphchem3d(gc3d, el, b, pipeline=a.pipeline)
        if GP in pcols:
            res[GP] = run_graphchem3d(gc3d, el, b, pipeline=a.pipeline, planarity=True)
        mid = sorted(i for i, e in enumerate(el) if e != "H")[int(sum(e != "H" for e in el) // 2)]
        frag = sorted(_graph_ball(el, b, mid, a.zoom_depth))
        fmap = {o: k for k, o in enumerate(frag)}
        fel = [el[o] for o in frag]
        fb = [{"i": fmap[int(x["i"])], "j": fmap[int(x["j"])], "order": x.get("order", 1.0)} for x in b
              if int(x["i"]) in fmap and int(x["j"]) in fmap]
        for cidx, mname in enumerate(pcols):
            pos, dt, pl = res[mname]
            zax = axes[2 * r + 1, cidx]
            if pos is not None:
                fp = np.asarray(pos, float)[frag]
                c0, V = principal_frame(fp, np.array([e != "H" for e in fel], float))
                draw(zax, fel, fb, (fp - c0) @ V.T, f"close-up: atoms ≤ {a.zoom_depth} bonds from the chain middle",
                     show_h=True, scale=0.9)
            else:
                zax.axis("off")
            ax = axes[2 * r, cidx]
            label = f"{name} ({len(b)} bonds)\n{mname}" if cidx == 0 else f"\n{mname}" + (f" ({pl})" if pl not in ("", "full") else "")
            if pos is None:
                ax.axis("off")
                ax.set_title(f"{label}\nembedding failed", fontsize=9)
                continue
            heavy = np.array([e != "H" for e in el], float)
            c0, V = principal_frame(pos, heavy)
            X = (pos - c0) @ V.T
            v = validity.check(el, b, pos, rings)
            bad = failures(v)
            note = f"{dt:.1f} s · {'valid' if v['valid_all'] else 'invalid: ' + ', '.join(bad)}"
            draw(ax, el, b, X, label, show_h=False, scale=0.6, note=note,
                 note_color="black" if v["valid_all"] else "#C00000")
            structs.append(dict(group=f"poly_{name}", kind="polymer", title=POLY_NAMES.get(name, name),
                                subtitle=f"{n} repeat units · {len(b)} bonds", method=mname, reference=False,
                                valid=bool(v["valid_all"]), failures=bad, rmsd=None, seconds=float(dt),
                                molblock=molblock(el, b, pos, f"{spec} {mname}")))
            rows.append(dict(panel="polymer", cid=spec, heavy_atoms=int(heavy.sum()), method=mname, pipeline=pl,
                             rmsd_heavy=np.nan, valid=bool(v["valid_all"]), failed=";".join(bad), seconds=dt))
    fig.suptitle("Polymers (hand-built graphs; no DFT reference exists). Whole chain: heavy atoms; close-up: all "
                 "atoms.\nWall time of one run (ETKDG on CPU, GraphChem3D model on --device), indicative only — "
                 "timing is in the benchmark", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out / "examples_polymers.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    (a.out / "structures.json").write_text(json.dumps(structs))
    from src.analysis.gallery_page import build_page
    build_page(a.out)
    pd.DataFrame(rows).to_csv(a.out / "examples.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
