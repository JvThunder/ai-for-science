"""
Chunk assembly (divide and conquer) for GraphChem3D reconstruction.

1. Cut the molecular graph at rotatable bonds (RDKit RotatableBondSmarts on the input graph).
   A joint is kept uncut (its two chunks merged) when GraphChem3D's two query directions disagree
   about it (A→B vs B→A bond length, or the angles at the joint), i.e. when the model is unsure.
2. Build every chunk together with a one-atom shell across each of its cut bonds, by ETKDG with
   GraphChem3D's 1-2 / 1-3 distances as tight bounds (as reconstruct_dg, but on a small piece).
3. Assemble outward from the largest chunk. The shared joint atoms fix a new chunk up to the
   rotation about the joint bond; that rotation is chosen among staggered (sp3) or planar
   (conjugated) candidates by clash score, optionally weighted by a binned torsion distribution.
4. A short global refinement (bonds, angles, azimuths, planarity, clashes) removes residual
   strain and inter-chunk contacts.

Falls back to reconstruct_dg for molecules RDKit cannot fragment or embed.
"""
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.reconstruction import pipeline as R


def rotatable_bonds(mol) -> set:
    from rdkit.Chem.Lipinski import RotatableBondSmarts
    return {(min(a, b), max(a, b)) for a, b in mol.GetSubstructMatches(RotatableBondSmarts)}


def joint_disagreement(pred, a, b, ang_tol=5.0):
    """How much the two query directions disagree about joint a–b: relative bond-length gap and
    the largest gap between the two predictions of any angle at a or b involving the other end."""
    pa, pb = pred.get((a, b)), pred.get((b, a))
    if pa is None or pb is None:
        return np.inf
    rel = abs(pa.dist - pb.dist) / max(0.5 * (pa.dist + pb.dist), 1e-3)
    # θ of nb in frame (c→r) = angle r–c–nb; compare the angle at a seen from (a,b) with the same
    # angle seen from (a, nb) where nb's slot list contains b
    worst = 0.0
    for c, r, p in ((a, b, pa), (b, a, pb)):
        for k, nb in enumerate(p.slots):
            q = pred.get((c, nb))
            if q is None or r not in q.slots:
                continue
            worst = max(worst, abs(p.theta[k] - q.theta[q.slots.index(r)]))
    return max(rel / 0.02, worst / ang_tol)      # ≥ 1 means "unsure" at the default tolerances


def find_chunks(g, mol, pred, max_disagreement=1.0):
    cut = {e for e in rotatable_bonds(mol) if joint_disagreement(pred, *e) < max_disagreement}
    parent = list(range(g.n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in g.bonds:
        if (min(i, j), max(i, j)) not in cut:
            parent[find(i)] = find(j)
    groups: Dict[int, List[int]] = {}
    for i in range(g.n):
        groups.setdefault(find(i), []).append(i)
    chunks = list(groups.values())
    which = np.empty(g.n, dtype=int)
    for c, atoms in enumerate(chunks):
        which[atoms] = c
    return chunks, cut, which


def _sub_bounds(g, pred, U, sub, tol12, tol13):
    """Bounds matrix for the sub-molecule on atoms U (sub = RDKit mol, atoms in U order)."""
    from rdkit.Chem import rdDistGeom
    from rdkit.DistanceGeometry import DoTriangleSmoothing
    loc = {a: k for k, a in enumerate(U)}
    bm = rdDistGeom.GetMoleculeBoundsMatrix(sub)
    for i, j, _ in g.bonds:
        if i in loc and j in loc:
            d = R.bond_length(pred, i, j)
            a, b = sorted((loc[i], loc[j]))
            bm[a, b], bm[b, a] = d + tol12, max(d - tol12, 0.1)
    _, (a1, ac, a2, at), _ = R._targets(g, pred)
    for x, c, y, ang in zip(a1, ac, a2, at):
        if x in loc and c in loc and y in loc:
            r1, r2 = R.bond_length(pred, x, c), R.bond_length(pred, y, c)
            d = math.sqrt(max(r1 * r1 + r2 * r2 - 2 * r1 * r2 * math.cos(math.radians(ang)), 1e-6))
            a, b = sorted((loc[x], loc[y]))
            bm[a, b], bm[b, a] = d + tol13, max(d - tol13, 0.1)
    return bm, bool(DoTriangleSmoothing(bm))


def build_chunk(g, pred, elements, bond_dicts, core, seed=42, tol12=0.005, tol13=0.1):
    """Embed core ∪ shell (one atom across every cut bond). Returns {atom: xyz} or None."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from src.evaluation.molio import to_rdkit
    core_s = set(core)
    shell = sorted({nb for a in core for nb in g.adjacency[a] if nb not in core_s})
    U = list(core) + shell
    loc = {a: k for k, a in enumerate(U)}
    sub_b = [{"i": loc[int(b["i"])], "j": loc[int(b["j"])], "order": b.get("order", 1.0)}
             for b in bond_dicts if int(b["i"]) in loc and int(b["j"]) in loc]
    if len(U) == 1:
        return {U[0]: np.zeros(3)}
    sub = to_rdkit([elements[a] for a in U], sub_b)
    if sub is None:
        return None
    bm, ok = _sub_bounds(g, pred, U, sub, tol12, tol13)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if ok:
        params.SetBoundsMat(bm)
    m = Chem.Mol(sub)
    if AllChem.EmbedMolecule(m, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(m, params) != 0:
            return None
    P = m.GetConformer().GetPositions()
    return {a: P[k] for a, k in loc.items()}


def _rot(axis, ang):
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _align_two(src_a, src_b, dst_a, dst_b):
    """Rigid map sending src_b→dst_b and direction (src_b→src_a) onto (dst_b→dst_a)."""
    u = src_a - src_b
    v = dst_a - dst_b
    u, v = u / (np.linalg.norm(u) + 1e-12), v / (np.linalg.norm(v) + 1e-12)
    c = float(np.clip(u @ v, -1, 1))
    ax = np.cross(u, v)
    if np.linalg.norm(ax) < 1e-8:
        ax = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
        Rm = _rot(ax, 0.0 if c > 0 else math.pi)
    else:
        Rm = _rot(ax, math.acos(c))
    return lambda X: (X - src_b) @ Rm.T + dst_b


def _is_sp2(g, a):
    return any(g.order.get((a, nb), 1.0) > 1.0 for nb in g.adjacency[a])


def assemble(g, pred, chunks, cut, which, local, torsion_probs=None, w_tprob=1.0, n_cand=None):
    """Place chunks outward (BFS over the chunk tree) from the largest one."""
    radii = np.array([R.VDW.get(e, 1.8) for e in g.elements])
    excl = R._graph_dist_le2(g)
    pos = np.full((g.n, 3), np.nan)
    start = max(range(len(chunks)), key=lambda c: len(chunks[c]))
    for a in chunks[start]:
        pos[a] = local[start][a]
    placed = set(chunks[start])
    done = {start}
    frontier = [start]
    joints = {}
    for a, b in cut:
        joints.setdefault(which[a], []).append((a, b))
        joints.setdefault(which[b], []).append((b, a))
    while frontier:
        c = frontier.pop(0)
        # most confident joints first
        for a, b in sorted(joints.get(c, []), key=lambda e: joint_disagreement(pred, *e)):
            cb = which[b]
            if cb in done:
                continue
            L = local[cb]
            # b is core of cb with a in its shell; in chunk c, b is in the shell of a
            # global position of b as predicted by chunk c: map chunk c's local frame to global
            ca = [x for x in chunks[c] if not np.isnan(pos[x][0])]
            src = np.array([local[c][x] for x in ca])
            dst = pos[ca]
            if len(ca) >= 3:
                Rm, t = _kabsch(src, dst)
                b_glob = local[c][b] @ Rm.T + t
            else:
                b_glob = pos[a] + (local[c][b] - local[c][a])
            f = _align_two(L[a], L[b], pos[a], b_glob)
            atoms = chunks[cb]
            X0 = f(np.array([L[x] for x in atoms]))
            axis_pt, axis = b_glob, pos[a] - b_glob
            # candidate rotations about the joint axis
            if n_cand:
                cands = np.linspace(0, 2 * math.pi, n_cand, endpoint=False)
            elif _is_sp2(g, a) and _is_sp2(g, b):
                cands = np.radians([0, 180, 30, 150, 210, 330])
            else:
                cands = np.radians(np.arange(0, 360, 30))
            others = np.array(sorted(placed))
            best, best_s = None, np.inf
            for ang in cands:
                Rm = _rot(axis, ang)
                X = (X0 - axis_pt) @ Rm.T + axis_pt
                d = np.linalg.norm(X[:, None, :] - pos[others][None], axis=-1)
                rmin = 0.7 * (radii[atoms][:, None] + radii[others][None])
                over = np.clip(rmin - d, 0, None)
                for ii, x in enumerate(atoms):          # ignore pairs ≤ 2 bonds apart
                    for jj, y in enumerate(others):
                        if over[ii, jj] > 0 and (min(x, y), max(x, y)) in excl:
                            over[ii, jj] = 0.0
                s = float(np.sum(over ** 2))
                if torsion_probs is not None and (a, b) in torsion_probs:
                    q, probs = torsion_probs[(a, b)]
                    P_try = pos.copy(); P_try[atoms] = X
                    tau = math.degrees(R._dihedral_np(P_try, *[np.array([v]) for v in q])[0][0])
                    K = len(probs)
                    k = int(round((tau + 180.0) * K / 360.0)) % K
                    s += w_tprob * -math.log(probs[k] + 1e-6)
                if s < best_s:
                    best, best_s = X, s
            pos[atoms] = best
            placed |= set(atoms)
            done.add(cb)
            frontier.append(cb)
    return pos


def _kabsch(src, dst):
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    Rm = Vt.T @ D @ U.T
    return Rm, cd - cs @ Rm.T


def reconstruct_chunks(model, elements, bond_dicts, element_to_idx, device, max_bonds: int,
                       max_disagreement=1.0, refine_kw=None, final_maxiter=100, final_rounds=2,
                       seed=42, torsion_probs=False, w_tprob=1.0, n_cand=None):
    from src.evaluation.molio import to_rdkit
    info = {}
    t0 = time.perf_counter()
    g = R.MolGraph.from_bond_dicts(elements, bond_dicts, canonical=getattr(model, "canonical_order", False))
    if getattr(model, "edge_features", "basic") == "rich":
        g.use_rich_edges()
    pred = R.predict_all_bonds(model, g, element_to_idx, device, max_bonds)
    if device.type == "cuda":
        torch.cuda.synchronize()
    info["t_predict"] = time.perf_counter() - t0
    mol = to_rdkit(elements, bond_dicts)
    from rdkit import Chem
    if mol is None or len(Chem.GetMolFrags(mol)) > 1:       # salts etc.: no single chunk tree
        pos, inf2 = R.reconstruct_dg(model, elements, bond_dicts, element_to_idx, device, max_bonds)
        return pos, {**inf2, "chunk_status": "fallback_dg"}
    t = time.perf_counter()
    chunks, cut, which = find_chunks(g, mol, pred, max_disagreement)
    local = []
    for c in chunks:
        L = build_chunk(g, pred, elements, bond_dicts, c, seed=seed)
        if L is None:
            pos, inf2 = R.reconstruct_dg(model, elements, bond_dicts, element_to_idx, device, max_bonds)
            return pos, {**inf2, "chunk_status": "fallback_dg"}
        local.append(L)
    info["t_chunks"] = time.perf_counter() - t
    t = time.perf_counter()
    tp = None
    if torsion_probs:
        quads, probs = R._torsion_dists(g, pred)
        tp = {}
        for q, p in zip(quads, probs):
            tp[(q[1], q[2])] = (q, p)
            tp[(q[2], q[1])] = (q, p)
    pos = assemble(g, pred, chunks, cut, which, local, tp, w_tprob, n_cand=n_cand)
    info["t_assemble"] = time.perf_counter() - t
    t = time.perf_counter()
    kw = {"w_planar": 0.1, "w_azimuth": 0.1, "maxiter": final_maxiter, "rounds": final_rounds, **(refine_kw or {})}
    pos = R.refine(g, pred, pos, use_torsion=False, **kw)
    info["t_refine"] = time.perf_counter() - t
    info.update(n_chunks=len(chunks), n_cut=len(cut), chunk_status="ok",
                t_total=time.perf_counter() - t0)
    return pos, info
