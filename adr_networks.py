"""
adr_networks.py — Pure PyTorch nn.Module definitions for the Late-Fusion
Cross-Modal Attention ADR prediction system.

Architecture
────────────
  Modality A  │  Drug SMILES   →  GNN Encoder  (GCN / fallback MLP on descriptors)
  Modality B  │  Patient data  →  Dense MLP Encoder with LayerNorm
  Modality C  │  PGx data      →  Tree-MLP Encoder (differentiable TabNet-style)
  Modality D  │  FAERS history →  Bi-LSTM Encoder

  Fusion      │  Cross-Modal Multi-Head Attention  →  Concat + projection

  Heads       │  Primary  — Multi-label ADR classification
              │  Secondary — Seriousness binary classifier
              │  Uncertainty — MC Dropout wrapper

NOT runnable directly — imported by main.ipynb.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Optional PyTorch Geometric ─────────────────────────────────────────────
try:
    from torch_geometric.nn import GCNConv, SAGEConv, global_mean_pool, global_add_pool
    from torch_geometric.data import Batch as PyGBatch
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    warnings.warn("PyTorch Geometric not available – GNN falls back to descriptor MLP.")


# ══════════════════════════════════════════════════════════════════════════════
# 0.  SHARED BUILDING BLOCKS
# ══════════════════════════════════════════════════════════════════════════════

class MLPBlock(nn.Module):
    """Linear → LayerNorm → GELU → Dropout."""
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualMLPBlock(nn.Module):
    """Dense residual block: Linear → LN → GELU → Drop → Linear → LN + skip."""
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.norm1   = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.norm2   = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.act     = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.linear1(x)))
        h = self.dropout(h)
        h = self.norm2(self.linear2(h))
        return self.act(x + h)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  MODALITY A — GNN DRUG ENCODER
# ══════════════════════════════════════════════════════════════════════════════

class GNNDrugEncoder(nn.Module):
    """
    Graph Neural Network over molecular atom graphs.

    Architecture: 3-layer GraphSAGE (with edge-aware skip) →
                  global mean pooling + global add pooling (concat) →
                  2-layer projection MLP.

    Falls back to a plain descriptor MLP when PyG is unavailable.

    Parameters
    ──────────
    atom_feat_dim   : input node feature dimension (= ATOM_FEATURE_DIM from datasets)
    hidden_dim      : internal GCN channel width
    out_dim         : final embedding dimension (shared across all encoders)
    dropout         : dropout rate
    desc_fallback_dim : dimension of the descriptor vector fallback path
    """

    def __init__(
        self,
        atom_feat_dim: int = 9,
        hidden_dim: int = 128,
        out_dim: int = 256,
        dropout: float = 0.2,
        desc_fallback_dim: int = 10,
    ):
        super().__init__()
        self.use_pyg = PYG_AVAILABLE
        self.out_dim = out_dim

        if self.use_pyg:
            self.conv1 = SAGEConv(atom_feat_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim,    hidden_dim)
            self.conv3 = SAGEConv(hidden_dim,    hidden_dim)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.norm3 = nn.LayerNorm(hidden_dim)
            # global mean + global add → 2 * hidden_dim → out_dim
            self.proj = nn.Sequential(
                nn.Linear(2 * hidden_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(out_dim, out_dim),
            )
        else:
            # Fallback: simple MLP on pre-computed descriptor vector
            self.proj = nn.Sequential(
                MLPBlock(desc_fallback_dim, hidden_dim, dropout),
                MLPBlock(hidden_dim, out_dim, dropout),
            )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        drug_graph: Optional["PyGBatch"],
        drug_desc: torch.Tensor,  # [B, desc_fallback_dim]
    ) -> torch.Tensor:             # [B, out_dim]
        if self.use_pyg and drug_graph is not None:
            x, edge_index, batch = (
                drug_graph.x.to(DEVICE),
                drug_graph.edge_index.to(DEVICE),
                drug_graph.batch.to(DEVICE),
            )
            x = F.gelu(self.norm1(self.conv1(x, edge_index)))
            x = self.dropout(x)
            x = F.gelu(self.norm2(self.conv2(x, edge_index)))
            x = self.dropout(x)
            x = F.gelu(self.norm3(self.conv3(x, edge_index)))

            # Dual pooling — captures both average atom character and total counts
            h = torch.cat([global_mean_pool(x, batch),
                            global_add_pool(x, batch).clamp(-5, 5)], dim=-1)
            return self.proj(h)          # [B, out_dim]
        else:
            return self.proj(drug_desc)  # [B, out_dim]


# ══════════════════════════════════════════════════════════════════════════════
# 2.  MODALITY B — DENSE MLP PATIENT ENCODER
# ══════════════════════════════════════════════════════════════════════════════

class PatientMLPEncoder(nn.Module):
    """
    Dense MLP with LayerNorm and residual connections for NHANES patient data.

    Input → expansion → N residual blocks → projection to out_dim.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        out_dim: int = 256,
        n_blocks: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = MLPBlock(in_dim, hidden_dim, dropout)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, patient_dim]
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.output_proj(h)  # [B, out_dim]


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MODALITY C — TREE-MLP PGx ENCODER
# ══════════════════════════════════════════════════════════════════════════════

class PGxTreeEncoder(nn.Module):
    """
    Differentiable tree-inspired encoder for PGx variant data.

    Implements a lightweight "soft-tree" ensemble: multiple learned threshold
    functions that partition the input space, inspired by DNDT / Node-GAM.
    The result is concatenated and projected to out_dim.

    For very low-dimensional PGx inputs (typically 2 features) the network
    deliberately expands via feature interaction before tree-routing.
    """

    def __init__(
        self,
        in_dim: int = 2,
        n_trees: int = 16,
        tree_depth: int = 4,
        out_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_trees   = n_trees
        self.tree_depth = tree_depth
        n_leaves = 2 ** tree_depth  # leaves per tree

        # Feature interaction layer: expand low-dimensional input
        self.feature_expand = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        # Per-tree routing layers: layer d produces n_trees * 2**d decisions,
        # i.e. one sigmoid gate per current node before branching.
        self.routing_layers = nn.ModuleList([
            nn.Linear(64, n_trees * (2 ** d))
            for d in range(tree_depth)   # d=0→n_trees*1, d=1→n_trees*2, …
        ])

        # Leaf values
        self.leaf_values = nn.Parameter(
            torch.randn(n_trees, n_leaves) * 0.01
        )

        # Final projection
        self.proj = nn.Sequential(
            MLPBlock(n_trees * n_leaves, out_dim, dropout),
            nn.Linear(out_dim, out_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, in_dim]
        h = self.feature_expand(x)                        # [B, 64]

        # Soft routing: at each depth produce a probability distribution
        # over left/right branches using sigmoid decisions.
        B = x.size(0)
        # Initialise all-ones path probability
        path_prob = torch.ones(B, self.n_trees, 1, device=x.device)

        # routing_layers[d] produces n_trees * 2**d gates — one per current node.
        # After cat(left, right) the node count doubles each step:
        #   step 0: [B, n_trees, 1]  → [B, n_trees, 2]
        #   step 1: [B, n_trees, 2]  → [B, n_trees, 4]
        #   …
        #   step tree_depth-1: → [B, n_trees, n_leaves]
        for d, layer in enumerate(self.routing_layers):
            n_nodes = 2 ** d                               # nodes entering this step
            decisions = torch.sigmoid(layer(h))           # [B, n_trees * n_nodes]
            decisions = decisions.view(B, self.n_trees, n_nodes)
            # Each node splits into left/right child
            left  = path_prob * decisions        # [B, n_trees, n_nodes]
            right = path_prob * (1 - decisions)
            path_prob = torch.cat([left, right], dim=-1)  # [B, n_trees, 2*n_nodes]

        # path_prob: [B, n_trees, n_leaves]
        leaf_out = (path_prob * self.leaf_values.unsqueeze(0)).view(B, -1)  # [B, n_trees*n_leaves]
        leaf_out = self.dropout(leaf_out)
        return self.proj(leaf_out)   # [B, out_dim]


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MODALITY D — Bi-LSTM FAERS/EHR ENCODER
# ══════════════════════════════════════════════════════════════════════════════

class FAERSBiLSTMEncoder(nn.Module):
    """
    Bi-directional LSTM over tokenised FAERS adverse-event term sequences.

    Embedding → 2-layer Bi-LSTM → attention pooling → projection.

    The attention pooling aggregates across time steps, weighting hidden states
    by a learned query vector (content-based attention).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 2,
        out_dim: int = 256,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_dim * 2  # bidirectional

        # Attention query
        self.attn_query = nn.Linear(lstm_out_dim, 1, bias=False)

        self.proj = nn.Sequential(
            nn.Linear(lstm_out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,    # [B, T]
        seq_lens: torch.Tensor,  # [B] — actual lengths before padding
    ) -> torch.Tensor:            # [B, out_dim]
        emb = self.dropout(self.embedding(tokens))  # [B, T, embed_dim]

        # Pack for efficient LSTM on variable-length sequences
        seq_lens_cpu = seq_lens.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, seq_lens_cpu, batch_first=True, enforce_sorted=False
        )
        lstm_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        # out: [B, T, 2*hidden_dim]

        # Content-based attention pooling
        attn_scores = self.attn_query(out).squeeze(-1)  # [B, T]
        # Mask padding positions
        T = out.size(1)
        mask = torch.arange(T, device=tokens.device).unsqueeze(0) >= seq_lens.unsqueeze(1)
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)   # [B, T]
        context = (attn_weights.unsqueeze(-1) * out).sum(dim=1)  # [B, 2*hidden]

        return self.proj(context)   # [B, out_dim]


# ══════════════════════════════════════════════════════════════════════════════
# 5.  CROSS-MODAL ATTENTION FUSION
# ══════════════════════════════════════════════════════════════════════════════

class CrossModalAttentionFusion(nn.Module):
    """
    Multi-Head Cross-Modal Attention Fusion layer.

    Each modality embedding acts as a query attending over all other modalities
    (key/value). The attended outputs are concatenated and projected.

    4 modalities × out_dim  →  concat [4, out_dim]  →  MHA self-attention
    →  residual + LayerNorm  →  FFN  →  global pooling to [B, fused_dim].

    Parameters
    ──────────
    modal_dim  : dimension of each modality embedding (same for all four)
    n_heads    : number of attention heads
    dropout    : attention + FFN dropout
    fused_dim  : final fused embedding dimension
    """

    N_MODALITIES = 4  # drug, patient, pgx, faers

    def __init__(
        self,
        modal_dim: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
        fused_dim: int = 512,
    ):
        super().__init__()
        assert modal_dim % n_heads == 0, (
            f"modal_dim ({modal_dim}) must be divisible by n_heads ({n_heads})"
        )
        self.modal_dim = modal_dim
        self.n_heads   = n_heads

        # Positional / modality type embeddings so MHA knows which is which
        self.modality_embedding = nn.Parameter(
            torch.randn(self.N_MODALITIES, modal_dim) * 0.02
        )

        # Multi-head self-attention across the 4 modality tokens
        self.mha = nn.MultiheadAttention(
            embed_dim=modal_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(modal_dim)

        # Position-wise FFN
        self.ffn = nn.Sequential(
            nn.Linear(modal_dim, modal_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(modal_dim * 4, modal_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(modal_dim)

        # Final projection: flatten 4 modal tokens → fused_dim
        self.fusion_proj = nn.Sequential(
            nn.Linear(self.N_MODALITIES * modal_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        drug_emb:    torch.Tensor,  # [B, modal_dim]
        patient_emb: torch.Tensor,  # [B, modal_dim]
        pgx_emb:     torch.Tensor,  # [B, modal_dim]
        faers_emb:   torch.Tensor,  # [B, modal_dim]
    ) -> torch.Tensor:               # [B, fused_dim]
        # Stack to a sequence of 4 "tokens": [B, 4, modal_dim]
        seq = torch.stack([drug_emb, patient_emb, pgx_emb, faers_emb], dim=1)

        # Add modality-type embeddings (broadcast over batch)
        seq = seq + self.modality_embedding.unsqueeze(0)  # [B, 4, modal_dim]

        # Self-attention across modalities
        attended, _ = self.mha(seq, seq, seq)             # [B, 4, modal_dim]
        seq = self.norm1(seq + attended)                  # residual

        # FFN applied position-wise
        seq = self.norm2(seq + self.ffn(seq))             # [B, 4, modal_dim]

        # Flatten and project
        B = seq.size(0)
        return self.fusion_proj(seq.view(B, -1))          # [B, fused_dim]


# ══════════════════════════════════════════════════════════════════════════════
# 6.  OUTPUT HEADS
# ══════════════════════════════════════════════════════════════════════════════

class ADRClassificationHead(nn.Module):
    """
    Multi-label ADR classification head.

    fused_dim → hidden → n_adr_targets  (sigmoid at inference)
    """
    def __init__(self, fused_dim: int, n_adr_targets: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 2),
            nn.LayerNorm(fused_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim // 2, n_adr_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # raw logits


class SeriousnessHead(nn.Module):
    """
    Binary seriousness classifier.

    fused_dim → separate path → scalar logit
    Uses a wider intermediate layer to capture complex interactions.
    """
    def __init__(self, fused_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 2),
            nn.LayerNorm(fused_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim // 2, fused_dim // 4),
            nn.GELU(),
            nn.Linear(fused_dim // 4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # [B]


# ══════════════════════════════════════════════════════════════════════════════
# 7.  FULL MULTIMODAL ADR NET
# ══════════════════════════════════════════════════════════════════════════════

class MultiModalLateFusionNet(nn.Module):
    """
    End-to-end Late-Fusion Cross-Modal Attention ADR model.

    Encoder streams
    ───────────────
      drug_stream    : GNNDrugEncoder        (Modality A)
      patient_stream : PatientMLPEncoder     (Modality B)
      pgx_stream     : PGxTreeEncoder        (Modality C)
      faers_stream   : FAERSBiLSTMEncoder    (Modality D)

    Fusion
    ──────
      CrossModalAttentionFusion → fused [B, fused_dim]

    Heads
    ─────
      adr_head         : ADRClassificationHead  → [B, n_adr_targets]  (logits)
      seriousness_head : SeriousnessHead         → [B]                 (logit)

    MC Dropout inference is supported via mc_dropout_predict().
    """

    def __init__(
        self,
        patient_dim: int,
        pgx_dim: int,
        vocab_size: int,
        n_adr_targets: int,
        # shared embedding dim for all modalities
        modal_dim: int = 256,
        # architecture hyper-params
        gnn_hidden: int = 128,
        patient_hidden: int = 256,
        patient_n_blocks: int = 3,
        pgx_n_trees: int = 16,
        pgx_tree_depth: int = 4,
        lstm_embed: int = 64,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        # fusion
        n_attn_heads: int = 8,
        fused_dim: int = 512,
        # regularisation
        dropout: float = 0.3,
        # atom feat dim (matches ATOM_FEATURE_DIM in adr_datasets)
        atom_feat_dim: int = 9,
        drug_desc_dim: int = 10,
    ):
        super().__init__()

        # ── Modality encoders ────────────────────────────────────────────────
        self.drug_encoder = GNNDrugEncoder(
            atom_feat_dim=atom_feat_dim,
            hidden_dim=gnn_hidden,
            out_dim=modal_dim,
            dropout=dropout,
            desc_fallback_dim=drug_desc_dim,
        )
        self.patient_encoder = PatientMLPEncoder(
            in_dim=patient_dim,
            hidden_dim=patient_hidden,
            out_dim=modal_dim,
            n_blocks=patient_n_blocks,
            dropout=dropout,
        )
        self.pgx_encoder = PGxTreeEncoder(
            in_dim=pgx_dim,
            n_trees=pgx_n_trees,
            tree_depth=pgx_tree_depth,
            out_dim=modal_dim,
            dropout=dropout,
        )
        self.faers_encoder = FAERSBiLSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=lstm_embed,
            hidden_dim=lstm_hidden,
            n_layers=lstm_layers,
            out_dim=modal_dim,
            dropout=dropout,
        )

        # ── Fusion ───────────────────────────────────────────────────────────
        self.fusion = CrossModalAttentionFusion(
            modal_dim=modal_dim,
            n_heads=n_attn_heads,
            dropout=dropout,
            fused_dim=fused_dim,
        )

        # ── Output heads ─────────────────────────────────────────────────────
        self.adr_head         = ADRClassificationHead(fused_dim, n_adr_targets, dropout)
        self.seriousness_head = SeriousnessHead(fused_dim, dropout)

        self._init_weights()

    def _init_weights(self):
        """Kaiming init for linear layers; orthogonal for LSTM."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.01)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    def encode(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        """Run all four encoders and return individual embeddings."""
        drug_emb    = self.drug_encoder(batch.get("drug_graph"), batch["drug_desc"])
        patient_emb = self.patient_encoder(batch["patient"])
        pgx_emb     = self.pgx_encoder(batch["pgx"])
        faers_emb   = self.faers_encoder(batch["faers_tok"], batch["seq_lens"])
        return drug_emb, patient_emb, pgx_emb, faers_emb

    def fuse(
        self,
        drug_emb: torch.Tensor,
        patient_emb: torch.Tensor,
        pgx_emb: torch.Tensor,
        faers_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-modal attention fusion."""
        return self.fusion(drug_emb, patient_emb, pgx_emb, faers_emb)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Returns:
            adr_logits      : [B, n_adr_targets]
            serious_logit   : [B]
            fused           : [B, fused_dim]  (for SHAP / explainability)
        """
        drug_emb, patient_emb, pgx_emb, faers_emb = self.encode(batch)
        fused = self.fuse(drug_emb, patient_emb, pgx_emb, faers_emb)

        return {
            "adr_logits":    self.adr_head(fused),          # [B, n_adr]
            "serious_logit": self.seriousness_head(fused),  # [B]
            "fused":         fused,
        }

    @torch.no_grad()
    def mc_dropout_predict(
        self, batch: Dict[str, torch.Tensor], n_samples: int = 20
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Monte Carlo Dropout uncertainty estimation.

        Enables dropout (full train mode) for `n_samples` stochastic forward
        passes, then restores eval mode.

        Returns
        ───────
        adr_mean   : [B, n_adr]   — mean ADR probabilities
        adr_std    : [B, n_adr]   — epistemic uncertainty (std over samples)
        ser_mean   : [B]          — mean seriousness probability
        ser_std    : [B]          — seriousness uncertainty
        """
        self.train()  # activate dropout + stochastic BN
        adr_preds, ser_preds = [], []

        for _ in range(n_samples):
            out = self.forward(batch)
            adr_preds.append(torch.sigmoid(out["adr_logits"]).cpu().numpy())
            ser_preds.append(torch.sigmoid(out["serious_logit"]).cpu().numpy())

        self.eval()

        adr_arr = np.stack(adr_preds)  # [n_samples, B, n_adr]
        ser_arr = np.stack(ser_preds)  # [n_samples, B]

        return (
            adr_arr.mean(axis=0),
            adr_arr.std(axis=0),
            ser_arr.mean(axis=0),
            ser_arr.std(axis=0),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# 8.  FOCAL LOSS
# ══════════════════════════════════════════════════════════════════════════════

class AlphaFocalLoss(nn.Module):
    """
    Alpha-balanced Focal Loss for multi-label binary classification.

    L = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Parameters
    ──────────
    pos_weight : [n_targets] class imbalance weights (neg/pos ratio)
    gamma      : focusing exponent (2.0 is standard)
    alpha      : per-target balance coefficient in [0, 1]
                 (0.25 is a common default; None → use pos_weight only)
    """
    def __init__(
        self,
        pos_weight: torch.Tensor,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight)
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Standard weighted BCE
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        prob = torch.sigmoid(logits)
        p_t  = targets * prob + (1 - targets) * (1 - prob)
        focal_weight = (1 - p_t) ** self.gamma

        if self.alpha is not None:
            alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
            focal_weight = alpha_t * focal_weight

        return (focal_weight * bce).mean()