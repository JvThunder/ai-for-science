"""
Chemical-validity checks for a 3D structure against its intended graph (R1.3).

All thresholds are fixed here and are independent of the refinement objective
(so the checks are not "graded by the same rule the optimiser was trained on").

* connectivity: bonds re-perceived from coordinates (d < 1.25 × covalent-radius
  sum) must equal the input graph → counts of missing / extra bonds;
* bond_outliers: bonds outside [0.95·p01, 1.05·p99] of the DFT length distribution
  for that (element pair, order) in the NON-test molecules (splits/bond_reference.json,
  src/evaluation/bond_reference.py); unseen types fall back to |d/d_cov − 1| > 0.10
  with d_cov = covalent-radius sum minus a bond-order shortening;
* clashes: pairs ≥ 4 bonds apart with d < 0.55·(vdW_i + vdW_j). Calibrated on DFT
  reference geometries of CV fold 0 (not used for model selection): this flags 0.25%
  of reference molecules (intramolecular H-bonds stay below it); an absolute
  "vdW sum − 0.6 Å" rule flagged 19% of the references and was rejected;
* fragments: connected components of the re-perceived bond graph;
* ring planarity: measured, NOT part of validity (user decision 2026-12-09): max out-of-plane deviation of
  aromatic ring atoms and of their directly attached atoms (Å), reported as arom_ring_max_dev /
  arom_substituent_max_dev. Until 2026-12-09 valid_all also required substituent deviation < 0.40 Å
  (planarity_ok); it was dropped because the optional planarity restraint optimises the same quantity.

valid_all = connectivity recovered, no clashes, no bond-length outliers, fragments as in the graph.
"""

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree

COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "P": 1.07, "S": 1.05, "Cl": 1.02,
       "Br": 1.20, "I": 1.39, "Si": 1.11, "B": 0.84, "Se": 1.20}
VDW = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80, "S": 1.80, "Cl": 1.75,
       "Br": 1.85, "I": 1.98, "Si": 2.10, "B": 1.92, "Se": 1.90}
# bond-order shortening (Å) applied to the covalent-radius sum (single/aromatic/double/triple)
CLASH_FACTOR = 0.55
ORDER_SHORTEN = {1.0: 0.0, 1.5: 0.10, 2.0: 0.17, 3.0: 0.30}


_REF = None


def _bond_ref():
    global _REF
    if _REF is None:
        p = Path(__file__).resolve().parents[2] / "splits" / "bond_reference.json"
        _REF = json.loads(p.read_text())["table"] if p.exists() else {}
    return _REF


def _components(n, edges):
    adj = defaultdict(list)
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    seen, k = np.zeros(n, bool), 0
    for s in range(n):
        if seen[s]:
            continue
        k += 1
        q = deque([s])
        seen[s] = True
        while q:
            u = q.popleft()
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
    return k


def _within(adj, n, maxd):
    """Pairs within `maxd` bonds (BFS from every atom; molecules here are small/sparse)."""
    close = set()
    for s in range(n):
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            if dist[u] == maxd:
                continue
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for v in dist:
            if v > s:
                close.add((s, v))
    return close


def check(elements: List[str], bonds: List[Dict], pos: np.ndarray, aromatic_rings=None) -> Dict:
    n = len(elements)
    pos = np.asarray(pos, float)
    gset = {(min(int(b["i"]), int(b["j"])), max(int(b["i"]), int(b["j"]))) for b in bonds}
    order = {(min(int(b["i"]), int(b["j"])), max(int(b["i"]), int(b["j"]))): float(b.get("order", 1.0)) for b in bonds}
    cov = np.array([COV.get(e, 1.0) for e in elements])
    vdw = np.array([VDW.get(e, 1.8) for e in elements])
    tree = cKDTree(pos)

    # connectivity
    cand = tree.query_pairs(r=1.25 * 2 * cov.max(), output_type="ndarray")
    perceived = set()
    for i, j in cand:
        if np.linalg.norm(pos[i] - pos[j]) < 1.25 * (cov[i] + cov[j]):
            perceived.add((min(i, j), max(i, j)))
    missing = len(gset - perceived)
    extra = len(perceived - gset)

    # bond length outliers
    outl = 0
    table = _bond_ref()
    for (i, j), o in order.items():
        d = np.linalg.norm(pos[i] - pos[j])
        t = table.get(f"{'-'.join(sorted([elements[i], elements[j]]))}|{o:.1f}")
        if t is not None:
            bad = d < 0.95 * t["p01"] or d > 1.05 * t["p99"]
        else:
            bad = abs(d / (cov[i] + cov[j] - ORDER_SHORTEN.get(o, 0.0)) - 1.0) > 0.10
        outl += int(bad)

    # clashes (≥4 bonds apart)
    adj = defaultdict(list)
    for i, j in gset:
        adj[i].append(j)
        adj[j].append(i)
    near = _within(adj, n, 3)
    clashes = 0
    for i, j in tree.query_pairs(r=2 * vdw.max(), output_type="ndarray"):
        a, b = min(i, j), max(i, j)
        if (a, b) in near:
            continue
        if np.linalg.norm(pos[a] - pos[b]) < CLASH_FACTOR * (vdw[a] + vdw[b]):
            clashes += 1

    out = dict(n_atoms=n, n_bonds=len(gset), missing_bonds=missing, extra_bonds=extra,
               connectivity_ok=(missing == 0 and extra == 0), bond_outliers=outl,
               bond_outlier_frac=outl / max(1, len(gset)), clashes=clashes,
               fragments=_components(n, perceived), graph_components=_components(n, gset))
    out["fragments_ok"] = out["fragments"] == out["graph_components"]

    # aromatic ring planarity (+ attached atoms)
    if aromatic_rings:
        dev_ring, dev_sub = 0.0, 0.0
        for ring in aromatic_rings:
            P = pos[list(ring)]
            c = P.mean(0)
            normal = np.linalg.svd(P - c)[2][-1]
            dev_ring = max(dev_ring, float(np.max(np.abs((P - c) @ normal))))
            subs = [v for u in ring for v in adj[u] if v not in ring]
            if subs:
                dev_sub = max(dev_sub, float(np.max(np.abs((pos[subs] - c) @ normal))))
        out["arom_ring_max_dev"] = dev_ring
        out["arom_substituent_max_dev"] = dev_sub
    out["valid_all"] = bool(out["connectivity_ok"] and clashes == 0 and outl == 0 and out["fragments_ok"])
    return out
