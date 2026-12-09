"""
Model architecture for stereochemistry-aware 3D reconstruction.

This module implements the LocalGeometryGNN model that predicts:
- Bond distances (A-B distance)
- Local spherical angular geometry (θ, Δφ) for neighbors of both atoms
  where Δφ are relative azimuthal angle differences (first neighbor at Δφ=0)

Architecture improvements over the baseline:
- GATv2Conv: dynamic attention that conditions on both source and target features,
  fixing the static-attention limitation of GAT.
- Native edge features: bond type embeddings flow directly into the GATv2 attention
  mechanism (edge_dim parameter) instead of being manually aggregated and concatenated.
- Residual connections: skip connection from each layer's input to its output,
  with a learned projection only on the first layer (dimension mismatch). Critical
  for stable gradient flow at depth=10.
- Separate geometry heads per atom role: atom A and atom B have different chemical
  roles (central vs neighbour of the bond being evaluated) and benefit from
  independent prediction networks.
- Cross-atom context: each geometry head receives cat(emb_self, emb_partner) so
  the predicted angles around A are conditioned on the nature of B and vice versa.
- Bond-slot positional embeddings: a learnable embedding per bond slot lets the
  network learn slot-specific geometric biases (slot 0 is Δφ=0 by definition;
  sp3 vs sp2 patterns differ across slots).
- Reduced dropout: 0.2 in GNN layers (was 0.5), 0.3 in prediction heads (was 0.4).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


class LocalGeometryGNN(nn.Module):
    """
    Graph Attention Network for predicting local molecular geometry.

    Predicts:
    - Distance between target atoms A and B
    - Local spherical geometry (θ, Δφ) for neighbors of A
    - Local spherical geometry (θ, Δφ) for neighbors of B
      where Δφ are relative azimuthal differences (first neighbor at Δφ=0)

    Args:
        num_node_features: Number of input features (unused when vocab_size is set)
        hidden_dim: Hidden dimension for GNN layers (default: 64)
        max_bonds: Maximum number of bonds per atom (default: 7)
        vocab_size: Size of element vocabulary (enables learned embeddings)
        embedding_dim: Dimension of element embeddings (default: 32)
        depth: Number of GATv2 layers (default: 1)
        use_bond_types: Whether to use bond type edge features (default: True)
        num_bond_types: Number of bond types (default: 4)
        bond_embedding_dim: Dimension of bond type embeddings (default: 8)
        use_chirality: Append signed tetrahedral-volume scalar to atom features (default: True)

    Architecture:
        1. Element embedding + optional chirality scalar
        2. Bond type embedding → native GATv2 edge features
        3. GATv2 encoder (depth layers) with residual connections + BatchNorm
        4. Distance head: cat(emb_a, emb_b) → scalar distance (Softplus)
        5. Per-atom geometry encoder: cat(emb_self, emb_partner) → slot_dim vector
        6. Slot positional embedding added per bond slot
        7. Shared slot decoder: slot_repr → (θ, Δφ) with sigmoid activations
    """

    def __init__(
        self,
        num_node_features: int,
        hidden_dim: int = 64,
        max_bonds: int = 7,
        vocab_size: int = None,
        embedding_dim: int = 32,
        depth: int = 1,
        use_bond_types: bool = True,
        num_bond_types: int = 4,
        bond_embedding_dim: int = 8,
        use_chirality: bool = True,
        use_torsion: bool = False,
        distance_prior: bool = False,
        distance_correction: str = "tanh",
        torsion_bins: int = 0,
        torsion_detach: bool = False,
        uncertainty: bool = False,
        norm: str = "batch",
        phi_output: str = "sigmoid"
    ):
        super().__init__()
        self.max_bonds = max_bonds
        # F33: distance = r(A) + r(B) + learned correction, with a learnable
        # per-element radius (initialised from covalent radii by init_radii).
        # Symmetric in A/B by construction; rare elements start from the right
        # size instead of having to be recovered from a diluted node embedding.
        self.distance_prior = bool(distance_prior) and vocab_size is not None
        # F36: "tanh" (old) bounds the correction to ±0.5 Å, but a saturated tanh has ~zero gradient, so
        # rare contexts stuck at +0.5 Å never recover (e.g. azide N=N predicted 1.87 Å, true 1.15 Å).
        # "linear": unbounded correction r(A) + r(B) + c.
        self.distance_correction = distance_correction
        # F38: "sigmoid" (old) gives Δφ = 360·sigmoid(z). Δφ is an angle, but the sigmoid has two far-apart ends
        # (0° and 360°) where its gradient vanishes; the head can saturate there in epoch 1 and never recover.
        # "circular": the slot decoder predicts a 2D vector (c, s) and Δφ = atan2(s, c), a point on a circle:
        # no ends, 0° = 360°, gradient everywhere except at the (unreached) origin.
        if phi_output not in ("sigmoid", "circular"):
            raise ValueError(f"model.phi_output must be sigmoid|circular, got {phi_output!r}")
        self.phi_output = phi_output
        if self.distance_prior:
            self.radius = nn.Embedding(vocab_size, 1)
            nn.init.constant_(self.radius.weight, 0.75)
        self.use_embeddings = vocab_size is not None
        self.use_bond_types = use_bond_types
        self.use_chirality = use_chirality
        self.hidden_dim = hidden_dim
        self.depth = max(1, depth)

        # --- Input features ---
        if self.use_embeddings:
            self.element_embedding = nn.Embedding(vocab_size, embedding_dim)
            encoder_input_dim = embedding_dim + (1 if use_chirality else 0)
        else:
            encoder_input_dim = num_node_features + (1 if use_chirality else 0)

        # Bond type embeddings passed natively into GATv2 attention
        if self.use_bond_types:
            self.bond_embedding = nn.Embedding(num_bond_types, bond_embedding_dim)
            edge_dim = bond_embedding_dim
        else:
            edge_dim = None

        # --- GATv2 encoder ---
        self.gnn_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        # F37: "batch" (old) = BatchNorm after ReLU. A channel that never fires in training has running
        # variance ≈ 0, so in eval an unusual input that fires it is multiplied by 1/sqrt(eps) ≈ 300 per
        # layer (activations 1 → 10⁷ over 5 layers; root cause of F36). "layer" = LayerNorm per atom:
        # no running statistics, same behaviour in training and eval. (Module list name kept.)
        self.norm = norm
        _Norm = nn.LayerNorm if norm == "layer" else nn.BatchNorm1d

        self.gnn_layers.append(
            GATv2Conv(encoder_input_dim, hidden_dim, heads=4, concat=False, edge_dim=edge_dim)
        )
        self.batch_norms.append(_Norm(hidden_dim))

        for _ in range(self.depth - 1):
            self.gnn_layers.append(
                GATv2Conv(hidden_dim, hidden_dim, heads=4, concat=False, edge_dim=edge_dim)
            )
            self.batch_norms.append(_Norm(hidden_dim))

        # Projection for the first residual (encoder_input_dim → hidden_dim).
        # Subsequent layers are identity residuals (hidden_dim → hidden_dim).
        self.res_proj = nn.Linear(encoder_input_dim, hidden_dim, bias=False)

        self.dropout_gnn = nn.Dropout(0.2)

        # --- Distance head ---
        self.distance_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Identity() if self.distance_prior else nn.Softplus()
        )

        # --- Geometry heads ---
        # Each encoder takes cat(emb_self, emb_partner) for cross-atom context.
        slot_dim = hidden_dim // 2
        self.geometry_encoder_a = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, slot_dim)
        )
        self.geometry_encoder_b = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, slot_dim)
        )

        # Positional embedding per bond slot (0 … max_bonds-1).
        # Added to the encoder output before decoding so each slot has its own bias.
        self.slot_embedding = nn.Embedding(max_bonds, slot_dim)

        # Shared slot decoder: same weights for A and B since the encoders already
        # capture atom-role differences.
        self.slot_decoder = nn.Linear(slot_dim, 3 if phi_output == "circular" else 2)

        # Uncertainty heads (optional): Laplace scale b (expected |error|) of the distance (Å) and of
        # each slot's θ / Δφ (degrees). They read DETACHED features and are trained on detached
        # residuals, so they cannot change the geometry predictions. Output kept in
        # self.last_uncertainty after every forward pass.
        self.uncertainty = bool(uncertainty)
        if self.uncertainty:
            self.unc_dist = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
            self.unc_slot = nn.Sequential(nn.Linear(slot_dim, slot_dim), nn.ReLU(), nn.Linear(slot_dim, 2))
        self.last_uncertainty = None

        # --- Torsion head (optional) ---
        # Predicts the dihedral a0-A-B-b0 as a unit vector (cos τ, sin τ) so the
        # output is periodic by construction (no 0°/360° seam).
        # torsion_bins > 0: classify τ into K bins of 360/K degrees centred on
        # −180 + k·360/K (so 180°, ±60°, 0° are centres). A distribution can express
        # the several torsions a graph allows (anti / gauche±) instead of regressing
        # to their average. Symmetrised in A/B. torsion_detach: the head reads
        # detached embeddings, so it cannot change the geometry predictions.
        self.use_torsion = use_torsion
        self.torsion_bins = int(torsion_bins) if use_torsion else 0
        self.torsion_detach = bool(torsion_detach)
        if use_torsion:
            self.torsion_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, self.torsion_bins if self.torsion_bins else 2)
            )

    def forward(self, data, return_torsion: bool = False):
        """
        Forward pass.

        Args:
            data: PyG Data object with x, edge_index, edge_attr, node_a, node_b,
                  optionally batch and chirality.

        Returns:
            distance:   (B, 1)             predicted A-B distances
            geometry_a: (B, max_bonds, 2)  predicted (θ, Δφ) for A's neighbors
            geometry_b: (B, max_bonds, 2)  predicted (θ, Δφ) for B's neighbors
        """
        x, edge_index = data.x, data.edge_index
        elem_idx = x
        node_a, node_b = data.node_a, data.node_b
        batch = getattr(data, 'batch', None)
        edge_attr = getattr(data, 'edge_attr', None)
        chirality = getattr(data, 'chirality', None)

        # Element embeddings
        if self.use_embeddings:
            x = self.element_embedding(x)

        # Chirality scalar appended to each atom feature vector
        if self.use_chirality:
            if chirality is not None:
                x = torch.cat([x, chirality.float().unsqueeze(-1)], dim=-1)
            else:
                x = torch.cat([x, torch.zeros(x.size(0), 1, device=x.device)], dim=-1)

        # Bond type → edge feature tensor for GATv2
        if self.use_bond_types and edge_attr is not None:
            edge_features = self.bond_embedding(edge_attr)
        else:
            edge_features = None

        # GATv2 encoding with residual connections
        for i, (gnn_layer, bn_layer) in enumerate(zip(self.gnn_layers, self.batch_norms)):
            x_res = x
            if self.use_bond_types and edge_features is not None:
                h = gnn_layer(x, edge_index, edge_attr=edge_features)
            else:
                h = gnn_layer(x, edge_index)
            h = F.relu(h)
            if h.size(0) > 1:
                h = bn_layer(h)
            h = self.dropout_gnn(h)
            # First layer: project residual to match hidden_dim; subsequent: identity
            x = h + (self.res_proj(x_res) if i == 0 else x_res)

        # Extract target-atom embeddings, handling batched graphs
        if batch is not None:
            batch_size = batch.max().item() + 1
            counts = torch.bincount(batch, minlength=batch_size)
            batch_offsets = torch.cat([
                torch.zeros(1, dtype=torch.long, device=batch.device),
                counts.cumsum(0)
            ])
            batch_indices = torch.arange(batch_size, device=batch.device)
            emb_a = x[node_a + batch_offsets[batch_indices]]
            emb_b = x[node_b + batch_offsets[batch_indices]]
        else:
            emb_a = x[node_a].unsqueeze(0)
            emb_b = x[node_b].unsqueeze(0)

        # Distance prediction
        if self.distance_prior:
            if batch is not None:
                ia = node_a + batch_offsets[batch_indices]
                ib = node_b + batch_offsets[batch_indices]
            else:
                ia, ib = node_a, node_b
            r_sum = self.radius(elem_idx[ia]).view(-1, 1) + self.radius(elem_idx[ib]).view(-1, 1)
            # symmetric correction: head on both orders, averaged; Softplus is
            # replaced by a bounded residual (±0.5 Å)
            corr = 0.5 * (self.distance_head(torch.cat([emb_a, emb_b], dim=-1)) +
                          self.distance_head(torch.cat([emb_b, emb_a], dim=-1)))
            if self.distance_correction == "linear":
                distance = r_sum + corr
            else:
                distance = r_sum + 0.5 * torch.tanh(corr)
        else:
            distance = self.distance_head(torch.cat([emb_a, emb_b], dim=-1))

        # Slot positional embeddings shared by both atoms
        slot_indices = torch.arange(self.max_bonds, device=x.device)
        slot_embs = self.slot_embedding(slot_indices)  # (max_bonds, slot_dim)

        # Geometry A: self=A, partner=B
        base_a = self.geometry_encoder_a(torch.cat([emb_a, emb_b], dim=-1))  # (B, slot_dim)
        slot_repr_a = base_a.unsqueeze(1) + slot_embs.unsqueeze(0)           # (B, max_bonds, slot_dim)
        geom_a_raw = self.slot_decoder(slot_repr_a)                           # (B, max_bonds, 2)

        # Geometry B: self=B, partner=A (reversed)
        base_b = self.geometry_encoder_b(torch.cat([emb_b, emb_a], dim=-1))  # (B, slot_dim)
        slot_repr_b = base_b.unsqueeze(1) + slot_embs.unsqueeze(0)           # (B, max_bonds, slot_dim)
        geom_b_raw = self.slot_decoder(slot_repr_b)                           # (B, max_bonds, 2)

        # Output activations: θ ∈ [0, 180°], Δφ ∈ [0, 360°)
        geometry_a = self._decode_angles(geom_a_raw)
        geometry_b = self._decode_angles(geom_b_raw)

        if self.uncertainty:
            ea_, eb_ = emb_a.detach(), emb_b.detach()
            ld = 0.5 * (self.unc_dist(torch.cat([ea_, eb_], dim=-1)) + self.unc_dist(torch.cat([eb_, ea_], dim=-1)))
            self.last_uncertainty = {
                "dist": F.softplus(ld).view(-1) * 0.01 + 1e-5,                     # Å, starts ≈ 0.007
                "geom_a": F.softplus(self.unc_slot(slot_repr_a.detach())) * 2.0 + 1e-3,   # degrees
                "geom_b": F.softplus(self.unc_slot(slot_repr_b.detach())) * 2.0 + 1e-3,
            }

        if return_torsion:
            if not self.use_torsion:
                raise ValueError("Model was built without a torsion head (use_torsion=False)")
            ea, eb = (emb_a.detach(), emb_b.detach()) if self.torsion_detach else (emb_a, emb_b)
            if self.torsion_bins:
                logits = 0.5 * (self.torsion_head(torch.cat([ea, eb], dim=-1)) +
                                self.torsion_head(torch.cat([eb, ea], dim=-1)))
                return distance, geometry_a, geometry_b, logits          # (B, K)
            t = self.torsion_head(torch.cat([ea, eb], dim=-1))
            t = t / (t.norm(dim=-1, keepdim=True) + 1e-8)          # (B, 2) unit vector
            torsion_deg = torch.rad2deg(torch.atan2(t[:, 1], t[:, 0]))  # (B,) in (-180, 180]
            return distance, geometry_a, geometry_b, torsion_deg
        return distance, geometry_a, geometry_b


def torsion_bin_centres(k: int) -> torch.Tensor:
    """Centres (degrees) of the K torsion bins: −180 + i·360/K."""
    return -180.0 + torch.arange(k, dtype=torch.float) * (360.0 / k)


def torsion_to_deg(t: torch.Tensor) -> torch.Tensor:
    """Torsion head output → degrees: unchanged for the (cos, sin) head; for bin
    logits (B, K) the centre of the most probable bin."""
    if t.dim() == 2:
        return torsion_bin_centres(t.shape[1]).to(t.device)[t.argmax(dim=1)]
    return t


COVALENT_RADII = {"H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Si": 1.11, "P": 1.07,
                  "S": 1.05, "Cl": 1.02, "Se": 1.20, "Br": 1.20, "I": 1.39, "As": 1.19, "Ge": 1.20, "Sn": 1.39}


def init_radii(model: nn.Module, element_to_idx: dict):
    """Initialise the learnable radii of a distance_prior model from covalent radii."""
    if getattr(model, "distance_prior", False):
        with torch.no_grad():
            for e, i in element_to_idx.items():
                if i < model.radius.num_embeddings:
                    model.radius.weight[i, 0] = COVALENT_RADII.get(e, 1.2)
            # start the learned correction at exactly 0, i.e. from the physical prior
            last = [mod for mod in model.distance_head if isinstance(mod, nn.Linear)][-1]
            last.weight.zero_()
            last.bias.zero_()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _decode_angles_impl(model, raw):
    theta = torch.sigmoid(raw[:, :, 0:1]) * 180.0
    if model.phi_output == "circular":
        phi = torch.remainder(torch.rad2deg(torch.atan2(raw[:, :, 2:3], raw[:, :, 1:2])), 360.0)
    else:
        phi = torch.sigmoid(raw[:, :, 1:2]) * 360.0
    return torch.cat([theta, phi], dim=-1)


LocalGeometryGNN._decode_angles = _decode_angles_impl


def initialize_weights(model: nn.Module):
    """Xavier init for Linear layers; constant init for BatchNorm; normal for Embeddings."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0, std=0.1)