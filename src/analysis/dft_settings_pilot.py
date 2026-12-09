"""
Pilot for reviewer 2, comments 2-4: do fixed occupations, an isolated-system
(Martyna-Tuckerman) correction and D3 dispersion change the reference
geometries materially?

prepare: pick a stratified sample of TEST molecules and write QE inputs in the
         repo's compound format (src/simulation/compound/<id>/<id>.txt),
         starting from the current PBE geometry, so any change after
         re-relaxation is caused by the settings alone. Run them on the HPC with
             QE_PROFILE=revision python src/simulation/geom_relaxation_mass.py
compare: parse the relaxed geometries (final ATOMIC_POSITIONS in *.out) and
         report heavy-atom RMSD and bond-length / angle changes vs the v1
         geometries, overall and per stratum (polar / large-flexible / other).

    uv run python -m src.analysis.dft_settings_pilot prepare --n 200 --out pilot_dft
    uv run python -m src.analysis.dft_settings_pilot compare --run-dir pilot_dft --out results/dft_pilot
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.molio import iter_split_molecules  # noqa: E402

POLAR_ORDERS = {("C", "O", 2.0), ("C", "N", 2.0), ("C", "N", 1.0), ("N", "O", 2.0)}


def stratum(el, bonds):
    rot = sum(1 for b in bonds if float(b.get("order", 1)) == 1.0
              and el[b["i"]] != "H" and el[b["j"]] != "H")
    if len(el) >= 80 and rot >= 15:
        return "large_flexible"
    for b in bonds:
        k = tuple(sorted([el[b["i"]], el[b["j"]]])) + (float(b.get("order", 1)),)
        if k in POLAR_ORDERS:
            return "polar"
    return "other"


def prepare(args):
    test = set(json.load(open(args.split_file))["test"])
    mols = list(iter_split_molecules(args.csv_dir, test))
    df = pd.DataFrame([dict(cid=c, stratum=stratum(el, b), n=len(el)) for c, el, b, _ in mols])
    rng = np.random.default_rng(args.seed)
    per = {"polar": int(args.n * 0.4), "large_flexible": int(args.n * 0.4)}
    per["other"] = args.n - sum(per.values())
    chosen = []
    for s, k in per.items():
        c = df[df.stratum == s].cid.tolist()
        chosen += list(rng.choice(c, size=min(k, len(c)), replace=False))
    chosen = set(int(c) for c in chosen)
    out = Path(args.out)
    for cid, el, _, xyz in mols:
        if cid not in chosen:
            continue
        d = out / str(cid)
        d.mkdir(parents=True, exist_ok=True)
        lines = [f"# prefix = {cid}", "# type = molecule", "# quality = 1", "# calculation = relax", "",
                 "CELL_PARAMETERS angstrom", "  20.000000  0.000000  0.000000",
                 "  0.000000  20.000000  0.000000", "  0.000000  0.000000  20.000000", ""]
        lines += [f"{e:<3} {x:15.8f} {y:15.8f} {z:15.8f}" for e, (x, y, z) in zip(el, xyz)]
        (d / f"{cid}.txt").write_text("\n".join(lines) + "\n")
    df[df.cid.isin(chosen)].to_csv(out / "pilot_selection.csv", index=False)
    print(f"wrote {len(chosen)} inputs to {out}; strata: "
          f"{df[df.cid.isin(chosen)].stratum.value_counts().to_dict()}")


def last_positions(out_file: Path):
    txt = out_file.read_text(errors="ignore")
    blocks = re.findall(r"ATOMIC_POSITIONS \(angstrom\)\n(.*?)(?:\nEnd final coordinates|\n\n)", txt, re.S)
    if not blocks:
        return None
    return np.array([[float(v) for v in l.split()[1:4]] for l in blocks[-1].strip().splitlines()])


def kabsch_rmsd(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def compare(args):
    sel = pd.read_csv(Path(args.run_dir) / "pilot_selection.csv")
    cids = set(sel.cid)
    rows = []
    for cid, el, bonds, xyz in iter_split_molecules(args.csv_dir, cids):
        outs = sorted((Path(args.run_dir) / str(cid)).glob("*.out"))
        new = last_positions(outs[-1]) if outs else None
        if new is None or len(new) != len(el):
            rows.append(dict(cid=cid, status="missing_or_unconverged"))
            continue
        heavy = [i for i, e in enumerate(el) if e != "H"]
        dl = [abs(np.linalg.norm(new[b["i"]] - new[b["j"]]) - np.linalg.norm(xyz[b["i"]] - xyz[b["j"]]))
              for b in bonds]
        rows.append(dict(cid=cid, status="ok", rmsd_heavy=kabsch_rmsd(new[heavy], xyz[heavy]),
                         rmsd_all=kabsch_rmsd(new, xyz), bond_mad=float(np.mean(dl)), bond_max=float(np.max(dl))))
    df = pd.DataFrame(rows).merge(sel, on="cid", how="left")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out) / "pilot_compare.csv", index=False)
    ok = df[df.status == "ok"]
    summ = ok.groupby("stratum")[["rmsd_heavy", "bond_mad", "bond_max"]].median()
    summ.loc["all"] = ok[["rmsd_heavy", "bond_mad", "bond_max"]].median()
    print(summ.to_string())
    print(f"missing/unconverged: {(df.status != 'ok').sum()}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--out", default="pilot_dft")
    p.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("--run-dir", default="pilot_dft")
    c.add_argument("--out", default="results/dft_pilot")
    for q in (p, c):
        q.add_argument("--split-file", default="splits/split_seed42.json")
        q.add_argument("--csv-dir", default="Database_final")
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else compare(a)


if __name__ == "__main__":
    main()
