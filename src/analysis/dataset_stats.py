"""
Dataset accounting for the revision (R1.6, R1.8, R2.4).

Reports, from the released CSVs + split file:
  * molecules per CSV and per split (train folds / test), bonds per split
  * element composition; molecules containing metals / metalloids / only organic elements
  * size distribution (atoms, bonds, heavy atoms)
  * bond-order distribution
Writes results/dataset/dataset_stats.json and per-molecule table molecules.csv.

    uv run python -m src.analysis.dataset_stats
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.molio import iter_split_molecules  # noqa: E402

ORGANIC = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
METALLOID = {"B", "Si", "Ge", "As", "Sb", "Te", "Se"}
NOBLE = {"He", "Ne", "Ar", "Kr", "Xe"}


def main(split_file="splits/split_seed42.json", csv_dir="Database_final", out="results/dataset"):
    s = json.load(open(split_file))
    test = set(s["test"])
    allc = test | {c for f in s["folds"] for c in f}
    rows, el_count, order_count = [], Counter(), Counter()
    for cid, el, bonds, _ in iter_split_molecules(csv_dir, allc):
        els = set(el)
        cls = ("organic" if els <= ORGANIC else
               "metal-containing" if els - ORGANIC - METALLOID - NOBLE else "metalloid/noble")
        el_count.update(el)
        order_count.update(float(b.get("order", 1.0)) for b in bonds)
        rows.append(dict(cid=cid, file=s["cid_to_file"][str(cid)], split="test" if cid in test else "train/val",
                         n_atoms=len(el), n_heavy=sum(e != "H" for e in el), n_bonds=len(bonds),
                         elements="".join(sorted(els)), cls=cls,
                         metals=",".join(sorted(els - ORGANIC - METALLOID - NOBLE))))
    df = pd.DataFrame(rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out) / "molecules.csv", index=False)
    stats = {
        "n_molecules": len(df),
        "per_split": df.groupby("split").agg(n=("cid", "count"), bonds=("n_bonds", "sum")).to_dict("index"),
        "per_file": df.groupby("file").size().to_dict(),
        "class_counts": df.cls.value_counts().to_dict(),
        "metal_molecules_by_metal": Counter(m for ms in df.metals if ms for m in ms.split(",")),
        "element_atom_counts": dict(el_count.most_common()),
        "bond_order_counts": {str(k): v for k, v in order_count.items()},
        "atoms": dict(zip(["min", "median", "max"], np.percentile(df.n_atoms, [0, 50, 100]).tolist())),
        "bonds": dict(zip(["min", "median", "max"], np.percentile(df.n_bonds, [0, 50, 100]).tolist())),
    }
    (Path(out) / "dataset_stats.json").write_text(json.dumps(stats, indent=1, default=int))
    print(json.dumps({k: stats[k] for k in ("n_molecules", "per_split", "class_counts",
                                            "metal_molecules_by_metal", "atoms", "bonds", "bond_order_counts")},
                     indent=1, default=int))


if __name__ == "__main__":
    main()
