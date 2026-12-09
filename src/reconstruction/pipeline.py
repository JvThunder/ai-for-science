"""
GraphChem3D reconstruction pipeline.

Input: a molecular graph only — element symbols + bond list with orders
(e.g. from SMILES via ``graph_from_smiles``). No coordinates are used.

Why this pipeline replaces the original code
--------------------------------------------
The original code (``reconstruction.reconstruct_from_center``, ``--pipeline original``) had three
problems found while answering the reviews (PLAN.md F4, F5, F7):

1. *Unanchored azimuth.* Around each centre C (reached from parent R) the model
   predicts θ and Δφ of C's other neighbours **relative to each other**. One
   rotation α about the C→R axis is left free. The original code set α from an arbitrary
   perpendicular axis, i.e. every torsion in the molecule was random — hence
   out-of-plane aromatic H, folded polyester, broken PEG.
   This pipeline fixes α from (i) neighbours already placed (ring closures), else
   (ii) the predicted torsion a0-C-R-r0 (torsion head), else (iii) an anti
   (180°) default for models without a torsion head.
2. *Quadratic cost.* The original code rebuilt the whole-molecule adjacency for every bond
   query → O(B²). The model's inputs do not depend on coordinates, so here we build
   the graph once and predicts **every bond in one batched pass** → O(B).
3. *Phase 3 never used* for figures/timing. This pipeline always reports per-phase times
   and the refinement adds torsion + soft-clash terms (exact gradients via
   torch autograd).

Phases: 0 predict (batched) → 1 anchored BFS placement → 3 refinement.
(The original "Phase 2" — collecting angle targets — is folded into phase 0.)

Modes (``--pipeline``): ``full`` (default) = placement + refinement; ``placement`` = placement only;
``dg`` = GraphChem3D bounds inside RDKit distance geometry + refinement; ``auto`` = dg up to
DG_MAX_BONDS bonds, full above. The aromatic planarity restraint is off by default (``--planarity``
turns it on, weight 0.1). Old mode names v2 / v2_p1 are accepted as aliases of full / placement.
"""

from __future__ import annotations

import math
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from geometry import canonical_ranks, dihedral_deg, get_neighbor_sort_keys, slots_untied  # noqa: E402

BOND_TYPE = {1.0: 0, 1.5: 1, 2.0: 2, 3.0: 3}
_CCW_SIGN = 1.0   # sign of (n0-c)·((n1-c)×(n2-c)) for an RDKit CHI_TETRAHEDRAL_CCW centre (see tests)

# Bondi-like vdW radii (Å) for the soft clash term
VDW = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80, "S": 1.80,
       "Cl": 1.75, "Br": 1.85, "I": 1.98, "Si": 2.10, "B": 1.92}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
@dataclass
class MolGraph:
    elements: List[str]
    bonds: List[Tuple[int, int, float]]
    adjacency: Dict[int, List[int]] = field(default_factory=dict)
    order: Dict[Tuple[int, int], float] = field(default_factory=dict)
    ranks: Optional[List[int]] = None
    etype: Dict[Tuple[int, int], int] = field(default_factory=dict)   # edge-type index fed to the model
    # stereo input (model.stereo_input): atom -> (RDKit neighbour order, +1/-1 signed-volume sign of
    # its first three neighbours), from the chiral tags of a stereo-annotated RDKit mol
    chiral: Dict[int, Tuple[List[int], float]] = field(default_factory=dict)

    @classmethod
    def from_bond_dicts(cls, elements, bond_dicts, canonical: bool):
        bonds = []
        for b in bond_dicts:
            i, j = int(b["i"]), int(b["j"])
            if i != j and i < len(elements) and j < len(elements):
                bonds.append((i, j, float(b.get("order", 1.0))))
        g = cls(list(elements), bonds)
        adj = defaultdict(list)
        for i, j, o in bonds:
            adj[i].append(j)
            adj[j].append(i)
            g.order[(i, j)] = o
            g.order[(j, i)] = o
        g.adjacency = adj
        if canonical:
            g.ranks = canonical_ranks(len(elements), adj, g.elements, g.order)
        g.etype = {k: BOND_TYPE.get(o, 0) for k, o in g.order.items()}
        return g

    def use_rich_edges(self):
        """Edge type = order + 4·conjugated + 8·in_ring (must match training, data.edge_features: rich)."""
        from dataset import rdkit_bond_flags
        flags = rdkit_bond_flags(self.elements, [{"i": i, "j": j, "order": o} for i, j, o in self.bonds], self.n)
        for (i, j), base in list(self.etype.items()):
            conj, ring = flags.get((min(i, j), max(i, j)), (0, 0))
            self.etype[(i, j)] = BOND_TYPE.get(self.order[(i, j)], 0) + 4 * conj + 8 * ring

    @property
    def n(self):
        return len(self.elements)

    def set_stereo_from_mol(self, mol):
        """Tetrahedral stereocentres from an RDKit mol with the same atom order (explicit H) whose chiral
        tags are set, e.g. an isomeric SMILES or AssignStereochemistryFrom3D on a reference. Only atoms
        RDKit calls real (assigned) centres are used, as in training (dataset.stereo_centres_from_3d)."""
        from rdkit import Chem
        centres = {i for i, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=False,
                                                            useLegacyImplementation=False)}
        self.chiral = {}
        for i in centres:
            atom = mol.GetAtomWithIdx(i)
            tag = atom.GetChiralTag()
            if tag not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                continue
            order = [b.GetOtherAtomIdx(i) for b in atom.GetBonds()]
            if len(order) != 4:
                continue        # implicit H / lone pair: not produced by graphs with explicit H
            # RDKit: looking from order[0] to the centre, order[1..3] run CCW (tag CCW) or CW.
            # That fixes the sign of (n0-c)·((n1-c)×(n2-c)); _CCW_SIGN is checked in tests.
            self.chiral[i] = (order, _CCW_SIGN if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW else -_CCW_SIGN)

    def parity(self, c: int, r: int) -> float:
        """Handedness of centre c in the query frame (reference r, slots s0, s1 in model order):
        sign of (r-c)·((s0-c)×(s1-c)), same as geometry.slot_parity in training; 0 if c is not a
        known stereocentre."""
        if c not in self.chiral:
            return 0.0
        order, sign = self.chiral[c]
        nbrs = [n for n in self.adjacency[c] if n != r]
        if not slots_untied(get_neighbor_sort_keys(nbrs, self.elements, self.order, c, ranks=self.ranks)):
            return 0.0      # slot order not fixed by the graph: no input, as in training
        slots = self.sorted_neighbors(c, exclude=r)
        perm = [r, slots[0], slots[1]] + [x for x in order if x not in (r, slots[0], slots[1])]
        idx = [order.index(x) for x in perm]
        inv = sum(1 for p in range(4) for q in range(p + 1, 4) if idx[p] > idx[q])
        return float(sign * (1 if inv % 2 == 0 else -1))

    def sorted_neighbors(self, center: int, exclude: int) -> List[int]:
        """Canonical slot order of center's neighbours (excluding `exclude`) —
        identical rule to training (geometry.get_neighbor_sort_keys)."""
        nbrs = [n for n in self.adjacency[center] if n != exclude]
        keys = get_neighbor_sort_keys(nbrs, self.elements, self.order, center, ranks=self.ranks)
        return [n for _, n in sorted(zip(keys, nbrs))]

    def khop(self, start: int, depth: int) -> set:
        seen, frontier = {start}, [start]
        for _ in range(depth):
            nxt = []
            for u in frontier:
                for v in self.adjacency[u]:
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
        return seen


def graph_from_smiles(smiles: str, add_hs: bool = True):
    """SMILES → (elements, bond dicts). Aromatic bonds get order 1.5 (as in training)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    if add_hs:
        mol = Chem.AddHs(mol)
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    bonds = [{"i": b.GetBeginAtomIdx(), "j": b.GetEndAtomIdx(),
              "order": 1.5 if b.GetIsAromatic() else float(b.GetBondTypeAsDouble())}
             for b in mol.GetBonds()]
    return elements, bonds


# ---------------------------------------------------------------------------
# Phase 0 — batched predictions for every bond, both orientations
# ---------------------------------------------------------------------------
@dataclass
class BondPrediction:
    dist: float
    slots: List[int]            # C's neighbours (excl. R) in slot order
    theta: np.ndarray           # (k,) degrees
    phi: np.ndarray             # (k,) cumulative azimuth, degrees, slot0 = 0
    torsion: Optional[float]    # dihedral(slot0, C, R, r0) in degrees, or None
    torsion_probs: Optional[np.ndarray] = None   # (K,) bin probabilities (model.torsion_bins), bins at −180+k·360/K
    dist_sigma: Optional[float] = None           # predicted Laplace scale of the distance (Å), model.uncertainty
    theta_sigma: Optional[np.ndarray] = None     # (k,) predicted Laplace scale of θ per slot (degrees)


def _query_data(g: MolGraph, a: int, b: int, element_to_idx, depth: int):
    from torch_geometric.data import Data
    nodes = sorted(g.khop(a, depth) | g.khop(b, depth))
    m = {old: new for new, old in enumerate(nodes)}
    ei, ea = [], []
    for u in nodes:
        for v in g.adjacency[u]:
            if v in m:
                ei.append((m[u], m[v]))
                ea.append(g.etype[(u, v)])
    x = torch.tensor([element_to_idx.get(g.elements[u], 0) for u in nodes], dtype=torch.long)
    edge_index = torch.tensor(ei, dtype=torch.long).t().contiguous() if ei else torch.empty((2, 0), dtype=torch.long)
    chirality = torch.zeros(len(nodes), dtype=torch.float)
    if g.chiral:
        chirality[m[a]] = g.parity(a, b)
        chirality[m[b]] = g.parity(b, a)
    return Data(x=x, edge_index=edge_index, edge_attr=torch.tensor(ea, dtype=torch.long),
                node_a=m[a], node_b=m[b], num_nodes=len(nodes), chirality=chirality)


@torch.no_grad()
def predict_all_bonds(model, g: MolGraph, element_to_idx, device, max_bonds: int,
                      batch_size: int = 2048) -> Dict[Tuple[int, int], BondPrediction]:
    """One model query per (C, R) orientation of every bond: 2·B queries, batched."""
    from torch_geometric.data import Batch
    depth = getattr(model, "subgraph_depth", 1)
    use_t = getattr(model, "use_torsion", False)
    queries = [(i, j) for i, j, _ in g.bonds] + [(j, i) for i, j, _ in g.bonds]
    out: Dict[Tuple[int, int], BondPrediction] = {}
    model.eval()
    for s in range(0, len(queries), batch_size):
        chunk = queries[s:s + batch_size]
        batch = Batch.from_data_list([_query_data(g, c, r, element_to_idx, depth) for c, r in chunk]).to(device)
        res = model(batch, return_torsion=True) if use_t else model(batch)
        dist = res[0].view(-1).cpu().numpy()
        geom = res[1].cpu().numpy()                          # (Q, max_bonds, 2): θ, Δφ of C's slots
        unc = getattr(model, "last_uncertainty", None) if getattr(model, "uncertainty", False) else None
        u_d = unc["dist"].cpu().numpy() if unc is not None else None
        u_t = unc["geom_a"][:, :, 0].cpu().numpy() if unc is not None else None
        tors, tprob = None, None
        if use_t:
            from src.utils.model import torsion_to_deg
            tors = torsion_to_deg(res[3]).cpu().numpy()
            if res[3].dim() == 2:
                tprob = torch.softmax(res[3], dim=1).cpu().numpy()
        for q, (c, r) in enumerate(chunk):
            slots = g.sorted_neighbors(c, exclude=r)[:max_bonds]
            k = len(slots)
            theta = geom[q, :k, 0].astype(float)
            dphi = geom[q, :k, 1].astype(float).copy()
            if k:
                dphi[0] = 0.0
            out[(c, r)] = BondPrediction(
                dist=float(dist[q]), slots=slots, theta=theta,
                phi=np.cumsum(dphi) % 360.0,
                torsion=(float(tors[q]) if use_t else None),
                torsion_probs=(tprob[q] if tprob is not None else None),
                dist_sigma=(float(u_d[q]) if u_d is not None else None),
                theta_sigma=(u_t[q, :k].astype(float) if u_t is not None else None))
    out["_symmetric"] = bool(getattr(model, "random_orientation", False))
    out["_phi_mirror"] = bool(getattr(model, "phi_mirror", False))
    out["_torsion_mirror"] = bool(getattr(model, "torsion_symmetric", False))
    out["_elements"] = g.elements
    return out


# Atomic numbers, used to pick the training-data bond orientation (PLAN F20)
Z = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17,
     "Se": 34, "Br": 35, "I": 53}


def bond_length(pred, a, b):
    """
    Predicted bond length. Models trained with random A/B orientation are
    queried both ways and averaged. Models trained without it (the original training)
    only ever saw the PubChem orientation — heavier atom first — so only that
    orientation is used (the reverse query is out of distribution).
    """
    el = pred["_elements"]
    if pred.get("_symmetric", True):
        d = 0.5 * (pred[(a, b)].dist + pred[(b, a)].dist)
    else:
        first, second = (a, b) if Z.get(el[a], 100) >= Z.get(el[b], 100) else (b, a)
        d = pred[(first, second)].dist
    # Guard: a degenerate prediction (seen once: 0.000 Å from a model without the
    # distance prior) would put two atoms on top of each other and make every
    # local frame NaN. Fall back to the covalent-radius sum and count it.
    if not np.isfinite(d) or d < 0.5:
        pred.setdefault("_fallback_bonds", set()).add((min(a, b), max(a, b)))
        from src.utils.model import COVALENT_RADII
        d = COVALENT_RADII.get(el[a], 1.0) + COVALENT_RADII.get(el[b], 1.0)
    return d


# ---------------------------------------------------------------------------
# Phase 1 — anchored BFS placement
# ---------------------------------------------------------------------------
def _frame(z):
    z = z / np.linalg.norm(z)
    ref = np.zeros(3)
    ref[np.argmin(np.abs(z))] = 1.0
    x = ref - np.dot(ref, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                 # right-handed, same rule as geometry.create_orthonormal_frame
    return x, y, z


def _sph(center, frame, r, theta_deg, phi_deg):
    x, y, z = frame
    t, p = math.radians(theta_deg), math.radians(phi_deg)
    return center + r * (math.sin(t) * math.cos(p) * x + math.sin(t) * math.sin(p) * y + math.cos(t) * z)


def _azimuth(center, frame, pos):
    x, y, z = frame
    v = pos - center
    v = v - np.dot(v, z) * z
    return math.degrees(math.atan2(np.dot(v, y), np.dot(v, x))) % 360.0


def choose_start_atom(g: MolGraph) -> int:
    """Highest degree; ties by canonical rank (atom-order independent), then index."""
    def key(i):
        return (-len(g.adjacency[i]), g.ranks[i] if g.ranks is not None else 0, i)
    return min(range(g.n), key=key)


def center_start_atom(g: MolGraph) -> int:
    """Midpoint of a longest shortest path (double BFS, O(n); exact graph centre for trees). Placement
    errors accumulate along each branch from the start, so a central start halves the longest branch.
    Of the (up to two) middle atoms: highest degree, then canonical rank, then index."""
    def bfs(s):
        par, order, frontier = {s: None}, [s], [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in g.adjacency[u]:
                    if v not in par:
                        par[v] = u
                        nxt.append(v)
            order += nxt
            frontier = nxt
        return par, order[-1]
    if g.n == 0:
        return 0
    _, u = bfs(choose_start_atom(g))
    par, v = bfs(u)
    path = [v]
    while par[path[-1]] is not None:
        path.append(par[path[-1]])
    L = len(path) - 1
    mids = {path[L // 2], path[(L + 1) // 2]}
    return min(mids, key=lambda i: (-len(g.adjacency[i]), g.ranks[i] if g.ranks is not None else 0, i))


def place_atoms(g: MolGraph, pred, start: Optional[int] = None,
                default_torsion: float = 180.0) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Phase 1. Returns positions and counts of how α was fixed at each centre
    (anchor_placed / anchor_torsion / anchor_default / gauge).
    """
    n = g.n
    pos = np.zeros((n, 3))
    placed = np.zeros(n, dtype=bool)
    stats = defaultdict(int)
    if not g.bonds:
        return pos, dict(stats)

    comps_done = np.zeros(n, dtype=bool)
    starts = [start if start is not None else choose_start_atom(g)]
    offset = np.zeros(3)
    while starts:
        s = starts.pop()
        if not g.adjacency[s]:
            pos[s] = offset
            placed[s] = comps_done[s] = True
        else:
            r0 = g.sorted_neighbors(s, exclude=-1)[0]
            pos[s] = offset
            pos[r0] = offset + np.array([bond_length(pred, s, r0), 0.0, 0.0])
            placed[s] = placed[r0] = True
            parent = {s: r0, r0: s}
            queue = deque([s, r0])
            while queue:
                c = queue.popleft()
                comps_done[c] = True
                r = parent[c]
                p = pred[(c, r)]
                if not p.slots or all(placed[nb] for nb in p.slots):
                    continue
                frame = _frame(pos[r] - pos[c])

                # --- fix the free rotation α about the C→R axis ---
                done = [(k, nb) for k, nb in enumerate(p.slots) if placed[nb]]
                if done:
                    # circular mean of (actual - predicted) azimuth over placed slots
                    d = [math.radians(_azimuth(pos[c], frame, pos[nb]) - p.phi[k]) for k, nb in done]
                    alpha = math.degrees(math.atan2(sum(map(math.sin, d)), sum(map(math.cos, d))))
                    stats["anchor_placed"] += 1
                else:
                    r_side = [x for x in g.sorted_neighbors(r, exclude=c) if placed[x]]
                    if r_side:
                        target = p.torsion if p.torsion is not None else default_torsion
                        stats["anchor_torsion" if p.torsion is not None else "anchor_default"] += 1
                        a0 = _sph(pos[c], frame, 1.0, p.theta[0], p.phi[0])
                        d0 = dihedral_deg(a0, pos[c], pos[r], pos[r_side[0]])
                        a1 = _sph(pos[c], frame, 1.0, p.theta[0], p.phi[0] + 10.0)
                        d1 = dihedral_deg(a1, pos[c], pos[r], pos[r_side[0]])
                        if math.isnan(d0) or math.isnan(d1):
                            alpha = 0.0
                        else:
                            sign = 1.0 if ((d1 - d0 + 180.0) % 360.0 - 180.0) > 0 else -1.0
                            alpha = sign * ((target - d0 + 180.0) % 360.0 - 180.0)
                    else:
                        alpha = 0.0  # pure gauge (first centre): any rotation is equivalent
                        stats["gauge"] += 1

                for k, nb in enumerate(p.slots):
                    if placed[nb]:
                        continue
                    pos[nb] = _sph(pos[c], frame, bond_length(pred, c, nb), p.theta[k], p.phi[k] + alpha)
                    placed[nb] = True
                    parent[nb] = c
                    queue.append(nb)
        # disconnected fragments (salts etc.): place next component 10 Å away
        rest = [i for i in range(n) if not comps_done[i]]
        if rest:
            offset = pos[placed].max(axis=0) + 10.0
            sub = [i for i in rest]
            starts.append(min(sub, key=lambda i: (-len(g.adjacency[i]), i)))
    return pos, dict(stats)


# ---------------------------------------------------------------------------
# Phase 3 — refinement
# ---------------------------------------------------------------------------
def _targets(g: MolGraph, pred):
    """Bond, angle and torsion targets collected from phase-0 predictions."""
    bi, bj, br = [], [], []
    for i, j, _ in g.bonds:
        bi.append(i); bj.append(j); br.append(bond_length(pred, i, j))
    ang = {}
    for key0, p in pred.items():
        if isinstance(key0, str):
            continue
        c, r = key0
        for k, nb in enumerate(p.slots):          # θ of nb in frame (c→r) = angle r-c-nb
            key = (min(r, nb), c, max(r, nb))
            ang.setdefault(key, []).append(p.theta[k])
    a1, ac, a2, at = [], [], [], []
    for (x, c, y), v in ang.items():
        a1.append(x); ac.append(c); a2.append(y); at.append(float(np.mean(v)))
    t0, t1, t2, t3, tt = [], [], [], [], []
    for i, j, _ in g.bonds:
        p = pred[(i, j)]
        if p.torsion is None or not p.slots:
            continue
        r_side = g.sorted_neighbors(j, exclude=i)
        if not r_side:
            continue
        # pred[(i,j)].torsion = dihedral(slot0_i, i, j, slot0_j); average with reverse query
        q = pred[(j, i)]
        tau = p.torsion if q.torsion is None else math.degrees(
            math.atan2(math.sin(math.radians(p.torsion)) + math.sin(math.radians(q.torsion)),
                       math.cos(math.radians(p.torsion)) + math.cos(math.radians(q.torsion))))
        t0.append(p.slots[0]); t1.append(i); t2.append(j); t3.append(r_side[0]); tt.append(tau)
    # Azimuth restraints: the model's Δφ between consecutive slots of centre c
    # (frame c→r) equals −dihedral(n_i, c, r, n_{i-1}) (verified on DFT
    # geometries). The original refinement ignored these predictions, so it could bend
    # aromatic substituents out of plane or invert sp3 centres.
    z0, z1, z2, z3, zt = [], [], [], [], []
    for key0, p in pred.items():
        if isinstance(key0, str) or len(p.slots) < 2:
            continue
        c, r = key0
        for k in range(1, len(p.slots)):
            z0.append(p.slots[k]); z1.append(c); z2.append(r); z3.append(p.slots[k - 1])
            zt.append(-((p.phi[k] - p.phi[k - 1]) % 360.0))
    t0 += z0; t1 += z1; t2 += z2; t3 += z3; tt += zt
    n_torsion = len(tt) - len(zt)
    return (np.array(bi), np.array(bj), np.array(br)), (np.array(a1), np.array(ac), np.array(a2), np.array(at)), \
           (np.array(t0), np.array(t1), np.array(t2), np.array(t3), np.array(tt), n_torsion)


def _graph_dist_le2(g: MolGraph):
    """Set of pairs within 2 bonds (excluded from the clash term)."""
    ex = set()
    for i in range(g.n):
        for j in g.adjacency[i]:
            ex.add((min(i, j), max(i, j)))
            for k in g.adjacency[j]:
                if k != i:
                    ex.add((min(i, k), max(i, k)))
    return ex


def _aromatic_bond_set(g: MolGraph):
    """Aromatic bonds of the input graph: RDKit aromaticity perception on the graph (no coordinates),
    so rings written in Kekulé form (alternating 1/2, e.g. furan, pyrrole, pyridone) are included,
    plus every bond given with order 1.5. Cached on the graph."""
    if getattr(g, "_arom", None) is not None:
        return g._arom
    arom = {(min(i, j), max(i, j)) for i, j, o in g.bonds if o == 1.5}
    try:
        from src.evaluation.molio import to_rdkit
        m = to_rdkit(g.elements, [{"i": i, "j": j, "order": o} for i, j, o in g.bonds])
        if m is not None:
            arom |= {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                     for b in m.GetBonds() if b.GetIsAromatic()}
    except Exception:
        pass
    g._arom = arom
    return arom


def _aromatic_dihedrals(g: MolGraph):
    """Quadruples (a, i, j, b) for every aromatic bond i–j (see _aromatic_bond_set) and every
    a ∈ N(i)∖{j}, b ∈ N(j)∖{i}. In a flat aromatic system with in-plane
    substituents each such dihedral is 0° or 180°, so Σ sin²τ = 0 exactly when
    the rings and their directly attached atoms are coplanar. Read from the graph
    only (bond orders), no ring perception needed; sin² is mirror-free."""
    out = []
    arom = _aromatic_bond_set(g)
    for i, j, o in g.bonds:
        if (min(i, j), max(i, j)) not in arom:
            continue
        for a in g.adjacency[i]:
            if a == j:
                continue
            for b in g.adjacency[j]:
                if b != i and b != a:
                    out.append((a, i, j, b))
    return np.array(out, dtype=int).reshape(-1, 4)


def _aromatic_dihedral_targets(g: MolGraph, pq: np.ndarray) -> np.ndarray:
    """Target of each planarity dihedral (a, i, j, b): +1 = cis (0°), −1 = trans (180°), 0 = unknown.
    In a flat ring system a and b are cis iff they lie in a common ring with bond i–j, or neither lies in
    any ring through i–j (two substituents); otherwise trans (one in the ring, one outside, or the two
    rings of a fused bond). With the target known the restraint has one minimum: sin²τ (target 0 → both
    0° and 180° allowed) could fold a badly placed ring into the wrong basin (polystyrene: 1,3 ring atoms
    1.29 Å apart)."""
    s = np.zeros(len(pq))
    if not len(pq):
        return s
    try:
        from src.evaluation.molio import to_rdkit
        m = to_rdkit(g.elements, [{"i": i, "j": j, "order": o} for i, j, o in g.bonds])
        rings = [set(r) for r in m.GetRingInfo().AtomRings()] if m is not None else None
    except Exception:
        rings = None
    if rings is None:
        return s
    for k, (a, i, j, b) in enumerate(pq):
        rr = [r for r in rings if i in r and j in r]
        if not rr:
            continue
        both = any(a in r and b in r for r in rr)
        a_in, b_in = any(a in r for r in rr), any(b in r for r in rr)
        s[k] = 1.0 if (both or (not a_in and not b_in)) else -1.0
    return s


def _dihedral_t(P, i0, i1, i2, i3):
    """Dihedral angles (radians) of index tensors, as in the torsion restraint."""
    b0 = P[i0] - P[i1]
    b1 = P[i2] - P[i1]
    b2 = P[i3] - P[i2]
    b1n = b1 / (torch.linalg.norm(b1, dim=1, keepdim=True) + 1e-9)
    v = b0 - torch.sum(b0 * b1n, 1, keepdim=True) * b1n
    w = b2 - torch.sum(b2 * b1n, 1, keepdim=True) * b1n
    return torch.atan2(torch.sum(torch.cross(b1n, v, dim=1) * w, 1), torch.sum(v * w, 1) + 1e-12)


def _torsion_dists(g: MolGraph, pred):
    """(quadruples (slot0_i, i, j, slot0_j), bin probabilities averaged over both query
    orientations) for every bond whose torsion is defined and predicted as a distribution."""
    quads, probs = [], []
    for i, j, _ in g.bonds:
        p, q = pred.get((i, j)), pred.get((j, i))
        if p is None or p.torsion_probs is None or not p.slots:
            continue
        r_side = g.sorted_neighbors(j, exclude=i)
        if not r_side:
            continue
        pr = p.torsion_probs if q is None or q.torsion_probs is None else 0.5 * (p.torsion_probs + q.torsion_probs)
        quads.append((p.slots[0], i, j, r_side[0])); probs.append(pr)
    if not quads:
        return np.empty((0, 4), dtype=int), None
    return np.array(quads, dtype=int), np.array(probs)


def _scatter3(n, idx, vec):
    """Σ vec rows into an (n, 3) array at idx (vectorised np.add.at)."""
    out = np.empty((n, 3))
    for k in range(3):
        out[:, k] = np.bincount(idx, weights=vec[:, k], minlength=n)
    return out


def _dihedral_np(P, i0, i1, i2, i3):
    """Dihedral (rad) with the same convention as the torch restraint (_dihedral_t) and its
    gradient w.r.t. the four atoms (Blondel & Karplus 1996), each (m, 3)."""
    F, G, H = P[i0] - P[i1], P[i1] - P[i2], P[i3] - P[i2]
    A, B = np.cross(F, G), np.cross(H, G)
    nG = np.linalg.norm(G, axis=1) + 1e-12
    A2, B2 = np.sum(A * A, 1) + 1e-12, np.sum(B * B, 1) + 1e-12
    # value computed exactly as _dihedral_t (b0 = p0−p1 = F, b1 = p2−p1 = −G, b2 = p3−p2 = H)
    b1n = -G / nG[:, None]
    v = F - np.sum(F * b1n, 1)[:, None] * b1n
    w = H - np.sum(H * b1n, 1)[:, None] * b1n
    tau = np.arctan2(np.sum(np.cross(b1n, v) * w, 1), np.sum(v * w, 1) + 1e-12)
    g0 = -(nG / A2)[:, None] * A
    g3 = (nG / B2)[:, None] * B
    fg, hg = np.sum(F * G, 1) / nG, np.sum(H * G, 1) / nG
    g1 = -g0 + (fg / A2)[:, None] * A - (hg / B2)[:, None] * B
    g2 = -g3 - (fg / A2)[:, None] * A + (hg / B2)[:, None] * B
    return tau, (g0, g1, g2, g3)


def _make_fg_np(n, bonds, angles, dihed, planar, clash):
    """Energy and analytic gradient of refine()'s objective (all terms except w_tdist) in numpy.
    Mirrors energy() in refine() term by term; checked against torch autograd."""
    bi, bj, br, w_bond = bonds
    bi, bj, br = np.asarray(bi, int), np.asarray(bj, int), np.asarray(br, float)
    a1, ac, a2, at, w_angle = angles
    a1, ac, a2 = np.asarray(a1, int), np.asarray(ac, int), np.asarray(a2, int)
    cos_at = np.cos(np.radians(np.asarray(at, float)))
    if dihed is not None:
        t0, t1, t2, t3, tt, tw, mir = dihed
        t0, t1, t2, t3 = (np.asarray(t, int) for t in (t0, t1, t2, t3))
        ttr, tw, mir = np.radians(np.asarray(tt, float)), np.asarray(tw, float), np.asarray(mir, bool)
    if planar is not None:
        pq, w_planar, ps = planar
    if clash is not None:
        ci, cj, rmin, w_clash = clash
    denom = (br + 1e-3) ** 2

    def fg(x):
        P = x.reshape(-1, 3)
        G = np.zeros((n, 3))
        # bonds: w Σ ((d − r)/(r + ε))²
        dv = P[bi] - P[bj]
        d = np.linalg.norm(dv, axis=1)
        e = w_bond * np.sum((d - br) ** 2 / denom)
        gb = (2 * w_bond * (d - br) / denom / (d + 1e-12))[:, None] * dv
        G += _scatter3(n, bi, gb) - _scatter3(n, bj, gb)
        # angles: w Σ (cos α − cos α̂)²
        if len(a1):
            u, v = P[a1] - P[ac], P[a2] - P[ac]
            nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
            c = np.sum(u * v, 1) / (nu * nv + 1e-9)
            e += w_angle * np.sum((c - cos_at) ** 2)
            k = 2 * w_angle * (c - cos_at)
            gu = k[:, None] * (v / (nu * nv + 1e-9)[:, None] - (c / (nu * nu + 1e-18))[:, None] * u)
            gv = k[:, None] * (u / (nu * nv + 1e-9)[:, None] - (c / (nv * nv + 1e-18))[:, None] * v)
            G += _scatter3(n, a1, gu) + _scatter3(n, a2, gv) - _scatter3(n, ac, gu + gv)
        # torsion / azimuth restraints: Σ w (1 − cos Δ), Δ = τ − τ̂ or |τ| − |τ̂| (mirror)
        if dihed is not None and len(t0):
            tau, (g0, g1, g2, g3) = _dihedral_np(P, t0, t1, t2, t3)
            dang = np.where(mir, np.abs(tau) - np.abs(ttr), tau - ttr)
            e += np.sum(tw * (1 - np.cos(dang)))
            k = tw * np.sin(dang) * np.where(mir, np.sign(tau), 1.0)
            for idx, gg in ((t0, g0), (t1, g1), (t2, g2), (t3, g3)):
                G += _scatter3(n, idx, k[:, None] * gg)
        # aromatic planarity: w Σ sin²τ
        if planar is not None and len(pq):
            tau, gs = _dihedral_np(P, pq[:, 0], pq[:, 1], pq[:, 2], pq[:, 3])
            # known target (ps = ±1): 2w(1 − ps·cosτ), one minimum; unknown (0): w sin²τ. Same curvature.
            kn = ps != 0
            e += w_planar * (np.sum(2.0 * (1.0 - ps[kn] * np.cos(tau[kn]))) + np.sum(np.sin(tau[~kn]) ** 2))
            k = w_planar * np.where(kn, 2.0 * ps * np.sin(tau), np.sin(2 * tau))
            for c_, gg in enumerate(gs):
                G += _scatter3(n, pq[:, c_], k[:, None] * gg)
        # clashes: w Σ max(0, rmin − d)²
        if clash is not None and len(ci):
            dv = P[ci] - P[cj]
            dc = np.linalg.norm(dv, axis=1)
            over = np.clip(rmin - dc, 0.0, None)
            e += w_clash * np.sum(over ** 2)
            gc = (-2 * w_clash * over / (dc + 1e-12))[:, None] * dv
            G += _scatter3(n, ci, gc) - _scatter3(n, cj, gc)
        return float(e), G.ravel()
    return fg


def _with_chirality(fg, g: MolGraph, w, m):
    """fg plus the stereocentre volume term (see refine, stereo_strict); analytic gradient."""
    cs = np.array(list(g.chiral), int)
    o = np.array([g.chiral[c][0][:3] for c in cs], int)
    s = np.array([g.chiral[c][1] for c in cs], float)

    def f(x):
        e, G = fg(x)
        P = x.reshape(-1, 3)
        u, v, z = P[o[:, 0]] - P[cs], P[o[:, 1]] - P[cs], P[o[:, 2]] - P[cs]
        V = np.sum(u * np.cross(v, z), 1)
        over = np.clip(m - s * V, 0.0, None)
        if not over.any():
            return e, G
        k = (-2.0 * w * over * s)[:, None]                       # dE/dV
        gu, gv, gz = k * np.cross(v, z), k * np.cross(z, u), k * np.cross(u, v)
        n = len(P)
        Gc = (_scatter3(n, o[:, 0], gu) + _scatter3(n, o[:, 1], gv) + _scatter3(n, o[:, 2], gz)
              - _scatter3(n, cs, gu + gv + gz))
        return e + w * float(np.sum(over ** 2)), G + Gc.ravel()
    return f


def refine(g: MolGraph, pred, pos0: np.ndarray, w_bond=10.0, w_angle=1.0, w_torsion=0.0, w_azimuth=0.1, w_clash=1.0,
           clash_scale=0.7, rounds=3, maxiter=300, use_torsion=True, w_planar=0.0, w_tdist=0.0, tdist_kappa=None,
           backend="numpy", stereo_strict=True, w_chiral=1.0, chiral_margin=0.5):
    """
    stereo_strict (F42, default on since 2026-12-09; False = old behaviour): keep the handedness of known
    stereocentres (g.chiral, from stereo_mol; without stereo tags there are none and nothing changes). Two changes:
      * the azimuth restraint is signed at those centres (mirror-invariant elsewhere, as the loss, F32);
      * a chirality term w_chiral Σ_c max(0, m − s_c·V_c)², V_c = (n0−c)·((n1−c)×(n2−c)) for three of c's
        neighbours and s_c = ±1 the wanted sign, m = chiral_margin (Å³). A tetrahedral centre has |V| ≈ 2–3 Å³,
        so the term is zero for a correct centre and only resists inversion, which ring closure otherwise
        causes (val check 2026-12-09: placement right, refinement inverted ring centres).
    Phase 3: minimise
        w_bond    Σ_bonds ((|pi-pj| - r̂)/r̂)²
      + w_angle   Σ_angles (cos α - cos α̂)²
      + w_torsion Σ_torsions (1 - cos(τ - τ̂))          (torsion head)
      + w_azimuth Σ_slots    (1 - cos(d - (-Δφ̂)))      (Δφ between consecutive slots)
      + w_clash   Σ_{pairs > 2 bonds apart} max(0, s·(R_i+R_j) - d)²
      + w_planar  Σ_{aromatic bonds i–j, a∈N(i), b∈N(j)} sin²(τ_aijb)   (refine() default 0; reconstruct() 0.1)
      + w_tdist   Σ_bonds −log Σ_k p_k exp(κ(cos(τ − c_k) − 1))      (binned torsion head; 0 = off)
                  a multimodal torsion potential from the predicted distribution (Option 2)
    with L-BFGS-B. backend="numpy": vectorised analytic gradients (default; ~10× less overhead
    per evaluation on small molecules); backend="torch": autograd reference (always used for
    w_tdist > 0). Both compute the same energy. The clash pair list is rebuilt each round with
    a KD-tree, so the cost stays ~linear in atoms.
    """
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    if g.n < 3 or not g.bonds:
        return pos0.copy()
    (bi, bj, br), (a1, ac, a2, at), (t0, t1, t2, t3, tt, n_tors) = _targets(g, pred)
    if not use_torsion:            # drop torsion-head terms, keep azimuth restraints
        sl = slice(n_tors, None)
        t0, t1, t2, t3, tt, n_tors = t0[sl], t1[sl], t2[sl], t3[sl], tt[sl], 0
    tw = np.where(np.arange(len(tt)) < n_tors, w_torsion, w_azimuth)
    # mirror-invariant azimuth restraints for models trained with loss.phi_mirror
    # (their per-bond handedness is arbitrary by construction, F32)
    is_az = np.arange(len(tt)) >= n_tors
    mirror_np = (is_az & bool(pred.get("_phi_mirror", False))) | (~is_az & bool(pred.get("_torsion_mirror", False)))
    if stereo_strict and g.chiral:
        mirror_np = mirror_np & ~(is_az & np.isin(t1, list(g.chiral)))
    mirror = torch.as_tensor(mirror_np)
    T = lambda a: torch.as_tensor(a, dtype=torch.long)
    bi_, bj_, br_ = T(bi), T(bj), torch.as_tensor(br, dtype=torch.float64)
    a1_, ac_, a2_ = T(a1), T(ac), T(a2)
    cos_at = torch.cos(torch.deg2rad(torch.as_tensor(at, dtype=torch.float64)))
    use_t = len(tt) > 0
    if use_t:
        t0_, t1_, t2_, t3_ = T(t0), T(t1), T(t2), T(t3)
        tt_ = torch.deg2rad(torch.as_tensor(tt, dtype=torch.float64))
        tw_ = torch.as_tensor(tw, dtype=torch.float64)
    radii = np.array([VDW.get(e, 1.8) for e in g.elements])
    excl = _graph_dist_le2(g)
    tq, tp = _torsion_dists(g, pred) if w_tdist > 0 else (np.empty((0, 4), dtype=int), None)
    use_td = len(tq) > 0
    if use_td:
        q0_, q1_, q2_, q3_ = (T(tq[:, k]) for k in range(4))
        tp_ = torch.as_tensor(tp, dtype=torch.float64)                       # (n, K)
        K = tp.shape[1]
        if tdist_kappa is None:              # von Mises width ≈ one bin: κ = 1/(bin width in rad)²
            tdist_kappa = 1.0 / math.radians(360.0 / K) ** 2
        cen_ = torch.deg2rad(-180.0 + torch.arange(K, dtype=torch.float64) * (360.0 / K))
    pq = _aromatic_dihedrals(g) if w_planar > 0 else np.empty((0, 4), dtype=int)
    use_p = len(pq) > 0
    ps = _aromatic_dihedral_targets(g, pq) if use_p else np.empty(0)
    if use_p:
        p0_, p1_, p2_, p3_ = (T(pq[:, k]) for k in range(4))
        ps_ = torch.as_tensor(ps, dtype=torch.float64)

    def energy(x, ci, cj, rmin):
        P = x.view(-1, 3)
        d = torch.linalg.norm(P[bi_] - P[bj_], dim=1)
        e = w_bond * torch.sum(((d - br_) / (br_ + 1e-3)) ** 2)
        if len(a1):
            u = P[a1_] - P[ac_]
            v = P[a2_] - P[ac_]
            cosv = torch.sum(u * v, 1) / (torch.linalg.norm(u, dim=1) * torch.linalg.norm(v, dim=1) + 1e-9)
            e = e + w_angle * torch.sum((cosv - cos_at) ** 2)
        if use_t:
            b0 = P[t0_] - P[t1_]
            b1 = P[t2_] - P[t1_]
            b2 = P[t3_] - P[t2_]
            b1n = b1 / (torch.linalg.norm(b1, dim=1, keepdim=True) + 1e-9)
            vv = b0 - torch.sum(b0 * b1n, 1, keepdim=True) * b1n
            ww = b2 - torch.sum(b2 * b1n, 1, keepdim=True) * b1n
            xx = torch.sum(vv * ww, 1)
            yy = torch.sum(torch.cross(b1n, vv, dim=1) * ww, 1)
            tau = torch.atan2(yy, xx + 1e-12)
            d_ang = torch.where(mirror, torch.abs(tau) - torch.abs(tt_), tau - tt_)
            e = e + torch.sum(tw_ * (1.0 - torch.cos(d_ang)))
        if use_td:
            tau_d = _dihedral_t(P, q0_, q1_, q2_, q3_)                            # (n,)
            mix = torch.sum(tp_ * torch.exp(tdist_kappa * (torch.cos(tau_d[:, None] - cen_[None]) - 1.0)), 1)
            e = e + w_tdist * torch.sum(-torch.log(mix + 1e-12))
        if use_p:
            # sin²τ = 1 - cos²τ with cos τ = n1·n2 / (|n1||n2|), n = normals of the two planes
            n1 = torch.cross(P[p0_] - P[p1_], P[p2_] - P[p1_], dim=1)
            n2 = torch.cross(P[p1_] - P[p2_], P[p3_] - P[p2_], dim=1)
            cs = torch.sum(n1 * n2, 1) / (torch.linalg.norm(n1, dim=1) * torch.linalg.norm(n2, dim=1) + 1e-9)
            e = e + w_planar * torch.sum(torch.where(ps_ != 0, 2.0 * (1.0 - ps_ * cs), 1.0 - cs ** 2))
        if ci is not None and len(ci):
            dc = torch.linalg.norm(P[ci] - P[cj], dim=1)
            e = e + w_clash * torch.sum(torch.clamp(rmin - dc, min=0.0) ** 2)
        return e

    x = pos0.astype(np.float64).ravel().copy()
    for _ in range(rounds):
        P = x.reshape(-1, 3)
        pairs = cKDTree(P).query_pairs(r=2 * clash_scale * radii.max(), output_type="ndarray")
        if len(pairs):
            keep = np.array([(min(a, b), max(a, b)) not in excl for a, b in pairs])
            pairs = pairs[keep] if keep.any() else np.empty((0, 2), dtype=int)
        ci = T(pairs[:, 0]) if len(pairs) else None
        cj = T(pairs[:, 1]) if len(pairs) else None
        rmin = torch.as_tensor(clash_scale * (radii[pairs[:, 0]] + radii[pairs[:, 1]]),
                               dtype=torch.float64) if len(pairs) else None

        def fg_torch(xn):
            xt = torch.tensor(xn, dtype=torch.float64, requires_grad=True)
            e = energy(xt, ci, cj, rmin)
            e.backward()
            return e.item(), xt.grad.numpy().copy()

        fg = fg_torch if (backend == "torch" or use_td) else _make_fg_np(
            g.n, (bi, bj, br, w_bond), (a1, ac, a2, at, w_angle),
            (t0, t1, t2, t3, tt, tw, mirror.numpy()) if use_t else None,
            (pq, w_planar, ps) if use_p else None,
            (pairs[:, 0], pairs[:, 1], clash_scale * (radii[pairs[:, 0]] + radii[pairs[:, 1]]), w_clash)
            if len(pairs) else None)

        if stereo_strict and g.chiral and w_chiral > 0:
            fg = _with_chirality(fg, g, w_chiral, chiral_margin)
        res = minimize(fg, x, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        x = res.x
    return x.reshape(-1, 3)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def reconstruct(model, elements, bond_dicts, element_to_idx, device, max_bonds: int,
                refine_steps: bool = True, use_torsion_in_refine: bool = True,
                default_torsion: float = 180.0, start: Optional[int] = None, w_planar: float = 0.0,
                stereo_mol=None, stereo_strict: bool = True):
    """
    Full pipeline (placement + refinement). Returns (positions, info) where info holds per-phase
    wall-clock times (s) and anchoring statistics.
    w_planar: aromatic planarity restraint in the refinement. Default 0 (off; user decision 2026-12-09).
    PLANARITY_WEIGHT (0.1) turns it on: on val it raises validity 0.82 → 0.95 with unchanged RMSD (PLAN.md).
    """
    info = {}
    t = time.perf_counter()
    g = MolGraph.from_bond_dicts(elements, bond_dicts, canonical=getattr(model, "canonical_order", False))
    if getattr(model, "edge_features", "basic") == "rich":
        g.use_rich_edges()
    if stereo_mol is not None and getattr(model, "stereo_input", False):
        g.set_stereo_from_mol(stereo_mol)
    info["t_graph"] = time.perf_counter() - t

    t = time.perf_counter()
    pred = predict_all_bonds(model, g, element_to_idx, device, max_bonds)
    if device.type == "cuda":
        torch.cuda.synchronize()
    info["t_predict"] = time.perf_counter() - t

    t = time.perf_counter()
    if start == "center":           # midpoint of the graph diameter instead of the highest-degree atom
        start = center_start_atom(g)
    pos, stats = place_atoms(g, pred, start=start, default_torsion=default_torsion)
    info["t_place"] = time.perf_counter() - t
    info["anchoring"] = stats
    info["n_fallback_bonds"] = len(pred.get("_fallback_bonds", ()))
    info["pos_phase1"] = pos.copy()

    if refine_steps:
        t = time.perf_counter()
        pos = refine(g, pred, pos, use_torsion=use_torsion_in_refine, w_planar=w_planar, stereo_strict=stereo_strict)
        info["t_refine"] = time.perf_counter() - t
    else:
        info["t_refine"] = 0.0
    info["t_total"] = info["t_graph"] + info["t_predict"] + info["t_place"] + info["t_refine"]
    return pos, info


def _sigma_dist(pred, a, b):
    s = [p.dist_sigma for p in (pred.get((a, b)), pred.get((b, a))) if p is not None and p.dist_sigma is not None]
    return float(np.mean(s)) if s else None


def _sigma_angle(pred, x, c, y):
    """Predicted scale (degrees) of angle x–c–y: mean over the queries that predict it."""
    s = []
    for r, nb in ((x, y), (y, x)):
        p = pred.get((c, r))
        if p is not None and p.theta_sigma is not None and nb in p.slots:
            s.append(p.theta_sigma[p.slots.index(nb)])
    return float(np.mean(s)) if s else None


def gc3d_bounds_matrix(g: MolGraph, pred, mol, tol12=0.01, tol13=0.03, unc_k12=None, unc_k13=None,
                       min_tol12=0.002, min_tol13=0.02, max_tol12=0.3, max_tol13=0.5):
    """RDKit distance-bounds matrix with GraphChem3D's 1-2 and 1-3 distances.

    1-2: predicted bond length ± tol12. 1-3 (x–c–y): law of cosines from the two predicted
    bond lengths and the predicted angle, ± tol13. Every other pair keeps RDKit's own
    bounds. Upper bounds in the upper triangle, lower bounds in the lower (RDKit layout).
    Returns (matrix, smoothed_ok)."""
    from rdkit.Chem import rdDistGeom
    from rdkit.DistanceGeometry import DoTriangleSmoothing
    # unc_k12 / unc_k13 (model.uncertainty): half-widths k·σ from the predicted Laplace scales instead
    # of the fixed tol12 / tol13 (floored at min_tol*); the 1-3 width propagates σ of both bond lengths
    # and of the angle through the law of cosines. Widths are capped at max_tol* (σ can run away on
    # gross failures, F36).
    bm = rdDistGeom.GetMoleculeBoundsMatrix(mol)
    for i, j, _ in g.bonds:
        d = bond_length(pred, i, j)
        a, b = min(i, j), max(i, j)
        t12 = tol12
        if unc_k12 is not None and _sigma_dist(pred, i, j) is not None:
            t12 = min(max(unc_k12 * _sigma_dist(pred, i, j), min_tol12), max_tol12)
        bm[a, b], bm[b, a] = d + t12, max(d - t12, 0.1)
    _, (a1, ac, a2, at), _ = _targets(g, pred)
    for x, c, y, ang in zip(a1, ac, a2, at):
        r1, r2 = bond_length(pred, x, c), bond_length(pred, y, c)
        d = math.sqrt(max(r1 * r1 + r2 * r2 - 2 * r1 * r2 * math.cos(math.radians(ang)), 1e-6))
        a, b = min(x, y), max(x, y)
        t13 = tol13
        if unc_k13 is not None:
            s1, s2, sa = _sigma_dist(pred, x, c), _sigma_dist(pred, y, c), _sigma_angle(pred, x, c, y)
            if None not in (s1, s2, sa):
                ca = math.cos(math.radians(ang))
                dd1, dd2 = (r1 - r2 * ca) / d, (r2 - r1 * ca) / d
                dda = r1 * r2 * math.sin(math.radians(ang)) / d
                sig = math.sqrt((dd1 * s1) ** 2 + (dd2 * s2) ** 2 + (dda * math.radians(sa)) ** 2)
                t13 = min(max(unc_k13 * sig, min_tol13), max_tol13)
        bm[a, b], bm[b, a] = d + t13, max(d - t13, 0.1)
    ok = DoTriangleSmoothing(bm)
    return bm, bool(ok)


def reconstruct_dg(model, elements, bond_dicts, element_to_idx, device, max_bonds: int,
                   tol12=0.005, tol13=0.1, refine_after=True, seed=42, w_tdist=0.0, refine_kw=None,
                   gc3d_bounds=True, unc_k12=None, unc_k13=None, stereo_mol=None, retry_rdkit_bounds=None):
    """
    Option 1: GraphChem3D-informed distance geometry. ETKDGv3 (rings, stereo handling,
    experimental-torsion preferences) embedded with GraphChem3D's 1-2 / 1-3 distances as
    tight bounds; then, optionally, the refinement with GraphChem3D's restraints
    (bonds, angles, azimuths, and the binned-torsion potential if w_tdist > 0).
    Falls back to RDKit's own bounds if smoothing fails, and to reconstruct() if
    RDKit cannot build or embed the molecule; info["dg_status"] says which.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from src.evaluation.molio import to_rdkit
    info = {}
    t = time.perf_counter()
    g = MolGraph.from_bond_dicts(elements, bond_dicts, canonical=getattr(model, "canonical_order", False))
    if getattr(model, "edge_features", "basic") == "rich":
        g.use_rich_edges()
    if stereo_mol is not None and getattr(model, "stereo_input", False):
        g.set_stereo_from_mol(stereo_mol)
    pred = predict_all_bonds(model, g, element_to_idx, device, max_bonds)
    if device.type == "cuda":
        torch.cuda.synchronize()
    info["t_predict"] = time.perf_counter() - t
    # stereo_mol: an RDKit mol with the same atom order carrying R/S and E/Z tags (e.g. from an isomeric
    # SMILES, or AssignStereochemistryFrom3D on a reference); ETKDG then embeds that stereoisomer.
    # None (default) = stereo-free graph, as in all reported results.
    if stereo_mol is not None:
        from rdkit import Chem as _Chem
        mol = _Chem.Mol(stereo_mol)
        mol.RemoveAllConformers()
    else:
        mol = to_rdkit(elements, bond_dicts)
    if mol is None:
        pos, inf2 = reconstruct(model, elements, bond_dicts, element_to_idx, device, max_bonds,
                                stereo_mol=stereo_mol)
        return pos, {**inf2, "dg_status": "no_rdkit_mol"}
    t = time.perf_counter()
    # gc3d_bounds=False: plain ETKDG start, GraphChem3D only in the refinement ("ETKDG + learned
    # force field", the counterpart of ETKDG + MMFF)
    bm, ok = (gc3d_bounds_matrix(g, pred, mol, tol12, tol13, unc_k12=unc_k12, unc_k13=unc_k13)
              if gc3d_bounds else (None, False))
    status = ("gc3d_bounds" if ok else "rdkit_bounds") if gc3d_bounds else "etkdg_start"
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if ok:
        params.SetBoundsMat(bm)
    m = Chem.Mol(mol)
    cid = AllChem.EmbedMolecule(m, params)
    if cid != 0:
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(m, params)
    # retry_rdkit_bounds (default: on iff stereo_mol is given): if the tight GraphChem3D bounds cannot be
    # embedded together with the stereo constraints, retry with RDKit's own bounds (stereo kept, the
    # refinement still applies GraphChem3D's geometry) before falling back to the stereo-free full pipeline.
    # Off for stereo-free input, so the tested gc3d_dg pipeline is unchanged.
    if retry_rdkit_bounds is None:
        retry_rdkit_bounds = stereo_mol is not None
    if cid != 0 and ok and retry_rdkit_bounds:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        cid = AllChem.EmbedMolecule(m, params)
        if cid != 0:
            params.useRandomCoords = True
            cid = AllChem.EmbedMolecule(m, params)
        if cid == 0:
            status = "rdkit_bounds_retry"
    info["t_embed"] = time.perf_counter() - t
    if cid != 0:
        pos, inf2 = reconstruct(model, elements, bond_dicts, element_to_idx, device, max_bonds)
        return pos, {**inf2, "dg_status": "embed_fail"}
    pos = m.GetConformer().GetPositions()
    info["pos_dg"] = pos.copy()
    t = time.perf_counter()
    if refine_after:
        # defaults chosen on val fold 1 (archive/src/experiments/tune_dg.py → results/tune_dg/f_prior_planar2): planarity restraint on
        # (RDKit-perceived aromaticity of the input graph), azimuth 0.1, no torsion-distribution term
        kw = {"w_planar": 0.1, "w_azimuth": 0.1, **(refine_kw or {})}
        pos = refine(g, pred, pos, use_torsion=False, w_tdist=w_tdist, **kw)
    info["t_refine"] = time.perf_counter() - t
    info["dg_status"] = status
    info["t_total"] = info["t_predict"] + info["t_embed"] + info["t_refine"]
    return pos, info


PLANARITY_WEIGHT = 0.1   # weight of the optional aromatic planarity restraint (--planarity)
PIPELINES = ("full", "placement", "dg", "auto")
LEGACY_PIPELINES = {"v2": "full", "v2_p1": "placement"}   # names used before 2026-12-09

DG_MAX_BONDS = 250   # "auto": dg up to here (drug-sized), full above (polymers); the
                     # measured runtime crossover with ETKDG is 120–250 bonds (results/benchmark/prelim_cpu)


def reconstruct_auto(model, elements, bond_dicts, element_to_idx, device, max_bonds: int,
                     pipeline: str = "full", dg_max_bonds: int = DG_MAX_BONDS, stereo_mol=None,
                     w_planar: float = 0.0):
    """Paper pipeline: "full" = placement + refinement for every molecule (default). Others: "placement"
    (placement only), "dg" (GraphChem3D bounds in distance geometry + refinement), "auto" (dg if
    #bonds <= dg_max_bonds, else full). w_planar: planarity restraint of the full pipeline (0 = off).
    Returns (positions, info); info["pipeline"] says which one ran."""
    pipeline = LEGACY_PIPELINES.get(pipeline, pipeline)
    if pipeline == "auto":
        pipeline = "dg" if len(bond_dicts) <= dg_max_bonds else "full"
    if pipeline == "dg":
        pos, info = reconstruct_dg(model, elements, bond_dicts, element_to_idx, device, max_bonds,
                                   stereo_mol=stereo_mol)
    elif pipeline in ("full", "placement"):
        pos, info = reconstruct(model, elements, bond_dicts, element_to_idx, device, max_bonds,
                                refine_steps=(pipeline == "full"), stereo_mol=stereo_mol, w_planar=w_planar)
    else:
        raise ValueError(f"unknown pipeline {pipeline!r}")
    info["pipeline"] = pipeline
    return pos, info


def dg_ensemble(g: MolGraph, pred, mol, k: int, seed=42, gc3d_bounds=True, tol12=0.005, tol13=0.1,
                refine_after=True, refine_kw=None):
    """k structures for one molecule (reconstruct_dg with k ETKDG seeds; predictions reused).
    Returns a list of (n, 3) arrays (fewer than k if embedding fails)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if gc3d_bounds:
        bm, ok = gc3d_bounds_matrix(g, pred, mol, tol12, tol13)
        if ok:
            params.SetBoundsMat(bm)
    m = Chem.Mol(mol)
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=k, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(m, numConfs=k, params=params))
    out = []
    kw = {"w_planar": 0.1, "w_azimuth": 0.1, **(refine_kw or {})}
    for c in cids:
        pos = m.GetConformer(c).GetPositions()
        if refine_after:
            pos = refine(g, pred, pos, use_torsion=False, **kw)
        out.append(pos)
    return out


# ---------------------------------------------------------------------------
# CLI — the input is a SMILES string (or a graph JSON); no coordinates (R1.16)
# ---------------------------------------------------------------------------
def _main():
    import argparse
    import json

    ap = argparse.ArgumentParser(description="GraphChem3D: 3D structure from a molecular graph")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--smiles", help="SMILES string (hydrogens are added explicitly)")
    src.add_argument("--graph-json", help='JSON file {"elements": [...], "bonds": [{"i","j","order"}]}')
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--out", required=True, help="output .xyz")
    ap.add_argument("--pipeline", default="full", choices=list(PIPELINES) + list(LEGACY_PIPELINES),
                    help=f"full (default) = placement + refinement; placement = placement only; dg = GraphChem3D "
                         f"bounds in distance geometry; auto = dg up to {DG_MAX_BONDS} bonds, full above")
    ap.add_argument("--planarity", action="store_true",
                    help=f"add the aromatic planarity restraint (weight {PLANARITY_WEIGHT}) to the refinement")
    ap.add_argument("--dg-max-bonds", type=int, default=DG_MAX_BONDS)
    ap.add_argument("--no-refine", action="store_true", help="same as --pipeline placement")
    ap.add_argument("--no-stereo", action="store_true",
                    help="ignore @/@@ and / \\ in the SMILES (stereo-free graph)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from src.reconstruction.reconstruction import load_trained_model
    model, vocab, device = load_trained_model(a.checkpoint, a.config, device=a.device)
    stereo_mol = None
    if a.smiles:
        elements, bonds = graph_from_smiles(a.smiles)
        if not a.no_stereo:
            # R/S tags of an isomeric SMILES (same atom order as graph_from_smiles); none → unknown
            from rdkit import Chem
            stereo_mol = Chem.AddHs(Chem.MolFromSmiles(a.smiles))
    else:
        g = json.load(open(a.graph_json))
        elements, bonds = g["elements"], g["bonds"]
    pos, info = reconstruct_auto(model, elements, bonds, vocab, device, model.max_bonds,
                                 pipeline="placement" if a.no_refine else a.pipeline, dg_max_bonds=a.dg_max_bonds,
                                 stereo_mol=stereo_mol, w_planar=PLANARITY_WEIGHT if a.planarity else 0.0)
    with open(a.out, "w") as f:
        f.write(f"{len(elements)}\nGraphChem3D pipeline={info['pipeline']} t_total={info['t_total']:.3f}s\n")
        for e, (x, y, z) in zip(elements, pos):
            f.write(f"{e:<3}{x:14.6f}{y:14.6f}{z:14.6f}\n")
    print(f"wrote {a.out}  ({len(elements)} atoms, pipeline {info['pipeline']}, {info['t_total']:.3f} s)")


if __name__ == "__main__":
    _main()
