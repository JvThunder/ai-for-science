"""
Leakage audit of the split: can anything from the test (or val) molecules reach training?

Checks
  1. CID overlap between test, the CV folds and each other (must be 0);
  2. the same molecule under two CIDs: identical 2D graph (canonical SMILES without stereo) in test and in
     the training folds of the model's fold, and the same for its val fold;
  3. elements that occur only outside the training folds (their embeddings are never trained).
Optional: with --global-csv (a global_eval.csv of the test split), the RMSD / validity summary with and
without the duplicated molecules, as a sensitivity check.

Writes results/leakage/summary.json (shown on the results page) and the duplicate list
results/leakage/test_duplicates.csv.

    uv run python -m src.analysis.leakage_audit [--global-csv results/global/test/graphchem3d/global_eval.csv]
"""
import argparse
import collections
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-file", default="splits/split_seed42.json")
    ap.add_argument("--csv-dir", default="Database_final")
    ap.add_argument("--fold", type=int, default=1, help="validation fold of the model (its other folds train it)")
    ap.add_argument("--global-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results/leakage"))
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from src.evaluation.molio import iter_split_molecules, to_rdkit

    s = json.load(open(a.split_file))
    test, folds = set(s["test"]), [set(f) for f in s["folds"]]
    val = folds[a.fold]
    train = set().union(*(f for k, f in enumerate(folds) if k != a.fold))
    cid_overlap = sum(len(test & f) for f in folds) + sum(
        len(folds[i] & folds[j]) for i in range(len(folds)) for j in range(i + 1, len(folds)))

    key, elems = {}, collections.defaultdict(set)
    for cid, el, bonds, _ in iter_split_molecules(a.csv_dir, test | set().union(*folds)):
        m = to_rdkit(el, bonds)
        key[cid] = (Chem.MolToSmiles(Chem.RemoveHs(m, sanitize=False), isomericSmiles=False) if m is not None
                    else ("graph", tuple(sorted(el)), tuple(sorted((min(el[b["i"]], el[b["j"]]),
                                                                     max(el[b["i"]], el[b["j"]]),
                                                                     float(b.get("order", 1))) for b in bonds))))
        part = "test" if cid in test else ("val" if cid in val else "train")
        elems[part].update(el)
    train_keys = {key[c] for c in train if c in key}
    dup_test = sorted(c for c in test if c in key and key[c] in train_keys)
    dup_val = sorted(c for c in val if c in key and key[c] in train_keys)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"cid": dup_test, "smiles": [key[c] for c in dup_test]}).to_csv(a.out / "test_duplicates.csv",
                                                                                  index=False)

    summary = {
        "molecule IDs shared between test / folds": f"{cid_overlap}",
        "test molecules with the same 2D graph as a training molecule":
            f"{len(dup_test)} of {len(test)} ({100 * len(dup_test) / len(test):.1f}%)",
        f"val (fold {a.fold}) molecules with the same 2D graph as a training molecule":
            f"{len(dup_val)} of {len(val)} ({100 * len(dup_val) / len(val):.1f}%)",
        "elements only in test": ", ".join(sorted(elems["test"] - elems["train"])) or "none",
        "elements only in val": ", ".join(sorted(elems["val"] - elems["train"])) or "none",
    }
    if a.global_csv is not None and a.global_csv.exists():
        g = pd.read_csv(a.global_csv)
        g = g[g.method != "dft_reference"]
        for lab, sub in (("all test molecules", g), ("without duplicates", g[~g.cid.isin(dup_test)])):
            r = sub.groupby("method").agg(rmsd=("rmsd_heavy", "median"), valid=("valid_all", "mean"))
            summary[f"RMSD median / valid, {lab}"] = "; ".join(
                f"{m} {x.rmsd:.3f} / {x.valid:.3f}" for m, x in r.iterrows())
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
