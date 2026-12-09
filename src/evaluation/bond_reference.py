"""
Reference bond lengths for validity checks, from the DFT geometries of the
NON-test molecules (train+val folds): median and 1st/99th percentile per
(sorted element pair, bond order). Avoids judging conjugated bonds against a
crude covalent-radius sum (e.g. ester C-O ~1.34 Å vs 1.42 Å from radii).

    uv run python -m src.evaluation.bond_reference   →  splits/bond_reference.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.molio import iter_split_molecules  # noqa: E402


def main(split_file="splits/split_seed42.json", csv_dir="Database_final", out="splits/bond_reference.json"):
    s = json.load(open(split_file))
    cids = {c for f in s["folds"] for c in f}          # never the test set
    lengths = defaultdict(list)
    for _, el, bonds, xyz in iter_split_molecules(csv_dir, cids):
        for b in bonds:
            i, j = int(b["i"]), int(b["j"])
            key = f"{'-'.join(sorted([el[i], el[j]]))}|{float(b.get('order', 1.0)):.1f}"
            lengths[key].append(float(np.linalg.norm(xyz[i] - xyz[j])))
    table = {k: dict(n=len(v), median=float(np.median(v)), p01=float(np.percentile(v, 1)),
                     p99=float(np.percentile(v, 99))) for k, v in lengths.items() if len(v) >= 20}
    Path(out).write_text(json.dumps(dict(source=split_file, table=table), indent=1))
    print(f"{len(table)} bond types → {out}")


if __name__ == "__main__":
    main()
