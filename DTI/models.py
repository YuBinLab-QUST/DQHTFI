#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BioAFM-DTI model with protein domain graph branch and modality-aware
four-role fragment-domain hyperedge interaction aggregation.
"""

from __future__ import annotations

from typing import Tuple, Dict, Optional, Union, Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GINEConv
    from torch_geometric.utils import softmax as pyg_softmax
except ImportError as e:
    GINEConv = None
    pyg_softmax = None
    _PYG_IMPORT_ERROR = e
else:
    _PYG_IMPORT_ERROR = None


def loss_function(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    labels = labels.float().reshape(-1)
    logits = logits.reshape(-1)
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    return logits, loss




def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    mask = mask.bool()
    masked_logits = logits.masked_fill(~mask, -1e9)
    out = F.softmax(masked_logits, dim=dim)
    out = out * mask.float()
    denom = out.sum(dim=dim, keepdim=True).clamp(min=1e-12)
    return out / denom


def _safe_pair_mask(pair_mask: torch.Tensor) -> torch.Tensor:
    """Ensure at least one valid pair per sample to avoid all-masked softmax."""
    pair_mask = pair_mask.bool().clone()
    if pair_mask.numel() == 0:
        return pair_mask
    B = pair_mask.size(0)
    flat = pair_mask.view(B, -1)
    empty = ~flat.any(dim=1)
    if empty.any():
        flat[empty, 0] = True
    return flat.view_as(pair_mask)


class PrecomputedFragmentEncoder(nn.Module):
    """Project precomputed ChemBERTa fragment embeddings to model dimension."""

    def __init__(self, in_dim: int = 384, out_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(int(in_dim), int(out_dim)),
            nn.LayerNorm(int(out_dim)),
            nn.Dropout(float(dropout)),
        )
        self.out_dim = int(out_dim)

    def forward(self, frag_embs: torch.Tensor) -> torch.Tensor:
        return self.proj(frag_embs.float())


class PrecomputedDomainEncoder(nn.Module):
    """Project precomputed ESM PFAM-domain embeddings to model dimension."""

    def __init__(self, in_dim: int = 480, out_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(int(in_dim), int(out_dim)),
            nn.LayerNorm(int(out_dim)),
            nn.Dropout(float(dropout)),
        )
        self.out_dim = int(out_dim)

    def forward(self, domain_embs: torch.Tensor) -> torch.Tensor:
        return self.proj(domain_embs.float())


class MolecularGraphFragmentEncoder(nn.Module):
    """
    RDKit atom-bond graph encoder. The full molecular graph is encoded with
    GINEConv and then pooled to BRICS-fragment-level graph vectors.
    """

    def __init__(
        self,
        atom_feat_dim: int = 44,
        bond_feat_dim: int = 14,
        out_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        if GINEConv is None:
            raise ImportError(
                "PyTorch Geometric is required for the PyG graph branch. "
                "Install it first, for example: pip install torch_geometric"
            ) from _PYG_IMPORT_ERROR

        self.out_dim = int(out_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.atom_proj = nn.Linear(int(atom_feat_dim), self.out_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(int(max(1, num_layers))):
            mlp = nn.Sequential(
                nn.Linear(self.out_dim, self.out_dim),
                nn.ReLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.out_dim, self.out_dim),
            )
            self.convs.append(
                GINEConv(nn=mlp, eps=0.0, train_eps=True, edge_dim=int(bond_feat_dim))
            )
            self.norms.append(nn.LayerNorm(self.out_dim))

        self.out_norm = nn.LayerNorm(self.out_dim)

    def forward(
        self,
        graph_batch: Any,
        frag_atom_indices: torch.Tensor,
        frag_atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        graph_batch = graph_batch.to(device)

        x = graph_batch.x.float()
        edge_index = graph_batch.edge_index.long()
        edge_attr = graph_batch.edge_attr.float()
        frag_atom_indices = frag_atom_indices.to(device).long()
        frag_atom_mask = frag_atom_mask.to(device).bool()

        h = F.relu(self.atom_proj(x))
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index, edge_attr)
            h = norm(h + self.dropout(h_new))

        num_atoms = max(1, h.size(0))
        idx = frag_atom_indices.clamp(min=0, max=num_atoms - 1)
        gathered = h[idx]  # [B, M, A, K]
        mask = frag_atom_mask.unsqueeze(-1).float()
        summed = (gathered * mask).sum(dim=2)
        denom = mask.sum(dim=2).clamp(min=1.0)
        frag_vecs = summed / denom
        frag_vecs = frag_vecs * (frag_atom_mask.any(dim=2).unsqueeze(-1).float())
        return self.out_norm(frag_vecs)


class ProteinDomainGraphLayer(nn.Module):
    """EdgeMLP-biased multi-head domain graph attention layer."""

    def __init__(self, k: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if pyg_softmax is None:
            raise ImportError(
                "PyTorch Geometric is required for domain graph attention."
            ) from _PYG_IMPORT_ERROR
        self.k = int(k)
        self.heads = int(max(1, heads))
        if self.k % self.heads != 0:
            raise ValueError(f"hidden dim K={self.k} must be divisible by heads={self.heads}")
        self.dh = self.k // self.heads
        self.q_proj = nn.Linear(self.k, self.k, bias=False)
        self.k_proj = nn.Linear(self.k, self.k, bias=False)
        self.v_proj = nn.Linear(self.k, self.k, bias=False)
        self.edge_mlp = nn.Sequential(
            nn.Linear(self.k * 4, self.k),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.k, self.heads),
        )
        self.out_proj = nn.Linear(self.k, self.k)
        self.norm = nn.LayerNorm(self.k)
        self.dropout = nn.Dropout(float(dropout))
        self.last_alpha: Optional[torch.Tensor] = None

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if h.numel() == 0:
            return h
        src, dst = edge_index.long()
        q = self.q_proj(h).view(-1, self.heads, self.dh)
        k = self.k_proj(h).view(-1, self.heads, self.dh)
        v = self.v_proj(h).view(-1, self.heads, self.dh)

        edge_pair = torch.cat([h[src], h[dst], torch.abs(h[src] - h[dst]), h[src] * h[dst]], dim=-1)
        edge_bias = self.edge_mlp(edge_pair)  # [E, H]
        score = (q[dst] * k[src]).sum(dim=-1) / math.sqrt(self.dh)
        score = score + edge_bias
        alpha = pyg_softmax(score, dst, num_nodes=h.size(0))  # [E, H]
        self.last_alpha = alpha.detach()

        msg = v[src] * alpha.unsqueeze(-1)  # [E, H, dh]
        agg = torch.zeros((h.size(0), self.heads, self.dh), device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, msg)
        agg = agg.reshape(h.size(0), self.k)
        out = self.out_proj(agg)
        return self.norm(h + self.dropout(out))


class ProteinDomainGraphEncoder(nn.Module):
    """PFAM-domain graph branch: domain_graph_batch -> [B, N, K]."""

    def __init__(self, in_dim: int = 480, out_dim: int = 128, heads: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.out_dim = int(out_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(int(in_dim), self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.Dropout(float(dropout)),
        )
        self.layers = nn.ModuleList([
            ProteinDomainGraphLayer(self.out_dim, heads=heads, dropout=dropout)
            for _ in range(int(max(1, layers)))
        ])
        self.out_norm = nn.LayerNorm(self.out_dim)

    def forward(self, domain_graph_batch: Any, domain_mask: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = next(self.parameters()).device
        domain_graph_batch = domain_graph_batch.to(device)
        domain_mask = domain_mask.to(device).bool()

        h = self.input_proj(domain_graph_batch.x.float())
        edge_index = domain_graph_batch.edge_index.long()
        edge_alpha = None
        for layer in self.layers:
            h = layer(h, edge_index)
            edge_alpha = layer.last_alpha
        h = self.out_norm(h)

        B, N_max = domain_mask.shape
        out = torch.zeros((B, N_max, self.out_dim), device=device, dtype=h.dtype)
        ptr = getattr(domain_graph_batch, "ptr", None)
        if ptr is None:
            n = min(int(domain_mask[0].sum().item()), h.size(0)) if B > 0 else 0
            if B > 0 and n > 0:
                out[0, :n] = h[:n]
            return out, edge_alpha

        ptr = ptr.to(device)
        for b in range(B):
            n_valid = int(domain_mask[b].sum().item())
            if n_valid <= 0:
                continue
            start = int(ptr[b].item())
            out[b, :n_valid] = h[start:start + n_valid]
        out = out * domain_mask.unsqueeze(-1).float()
        return out, edge_alpha



class DynamicQueryHyperedgeTransformer(nn.Module):
    """
    Cross-conditioned dual-query hyperedge Transformer for modality fusion.

    For each fragment-domain pair, 8K cross-conditioned features generate two queries.
    The queries attend to four modality-role tokens:
        [frag_text_i, frag_graph_i, dom_text_j, dom_graph_j].
    """

    def __init__(
        self,
        k: int = 128,
        query_hidden: int = 128,
        heads: int = 4,
        dropout: float = 0.1,
        ffn_mult: int = 2,
        gamma_init: float = 0.1,
    ):
        super().__init__()
        self.k = int(k)
        self.heads = int(max(1, heads))
        if self.k % self.heads != 0:
            raise ValueError(f"hidden dim K={self.k} must be divisible by heads={self.heads}")
        self.dh = self.k // self.heads
        ffn_dim = int(max(1, ffn_mult)) * self.k
        cross_dim = self.k * 8

        # Eq. (16): independent bias-free linear dynamic queries.
        self.frag_query_net = nn.Linear(cross_dim, self.k, bias=False)
        self.dom_query_net = nn.Linear(cross_dim, self.k, bias=False)

        # Role embeddings for four modality-role tokens:
        # 0: frag_text, 1: frag_graph, 2: dom_text, 3: dom_graph.
        self.role_embedding = nn.Parameter(torch.zeros(4, self.k))

        self.q_proj = nn.Linear(self.k, self.k, bias=False)
        self.k_proj = nn.Linear(self.k, self.k, bias=False)
        self.v_proj = nn.Linear(self.k, self.k, bias=False)
        self.out_proj = nn.Linear(self.k, self.k)

        self.attn_norm = nn.LayerNorm(self.k)
        self.ffn = nn.Sequential(
            nn.Linear(self.k, ffn_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(ffn_dim, self.k),
        )
        self.ffn_norm = nn.LayerNorm(self.k)

        self.drop = nn.Dropout(float(dropout))
        self.frag_out_norm = nn.LayerNorm(self.k)
        self.dom_out_norm = nn.LayerNorm(self.k)

        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.role_embedding, mean=0.0, std=0.02)

    def _multi_head_cross_attention(
        self,
        queries: torch.Tensor,
        tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Two-query multi-head cross-attention over four modality tokens.

        Args:
            queries: [L, 2, K]
            tokens:  [L, 4, K]

        Returns:
            context: [L, 2, K]
            attn:    [L, 2, 4], averaged over heads.
        """
        L = queries.size(0)
        q = self.q_proj(queries).view(L, 2, self.heads, self.dh).transpose(1, 2)   # [L,H,2,D]
        k = self.k_proj(tokens).view(L, 4, self.heads, self.dh).transpose(1, 2)    # [L,H,4,D]
        v = self.v_proj(tokens).view(L, 4, self.heads, self.dh).transpose(1, 2)    # [L,H,4,D]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)         # [L,H,2,4]
        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        context = torch.matmul(attn, v)                                            # [L,H,2,D]
        context = context.transpose(1, 2).contiguous().view(L, 2, self.k)          # [L,2,K]
        context = self.out_proj(context)
        attn_mean = attn.mean(dim=1)                                               # [L,2,4]
        return context, attn_mean

    def forward(
        self,
        frag_text: torch.Tensor,
        frag_graph: torch.Tensor,
        dom_text: torch.Tensor,
        dom_graph: torch.Tensor,
        frag_mask: torch.Tensor,
        dom_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, _ = frag_text.shape
        N = dom_text.size(1)
        device = frag_text.device

        frag_mask = frag_mask.to(device).bool()
        dom_mask = dom_mask.to(device).bool()
        pair_mask = _safe_pair_mask(frag_mask.unsqueeze(2) & dom_mask.unsqueeze(1))
        pair_mask_f = pair_mask.unsqueeze(-1).float()

        ft = frag_text.unsqueeze(2).expand(B, M, N, self.k)
        fg = frag_graph.unsqueeze(2).expand(B, M, N, self.k)
        dt = dom_text.unsqueeze(1).expand(B, M, N, self.k)
        dg = dom_graph.unsqueeze(1).expand(B, M, N, self.k)

        cross_feat = torch.cat(
            [
                ft,
                fg,
                dt,
                dg,
                ft * dt,
                ft * dg,
                fg * dt,
                fg * dg,
            ],
            dim=-1,
        )

        q_frag = self.frag_query_net(cross_feat)
        q_dom = self.dom_query_net(cross_feat)
        queries = torch.stack([q_frag, q_dom], dim=3)                              # [B,M,N,2,K]

        tokens = torch.stack([ft, fg, dt, dg], dim=3)                              # [B,M,N,4,K]
        tokens = tokens + self.role_embedding.view(1, 1, 1, 4, self.k)

        queries_flat = queries.reshape(B * M * N, 2, self.k)
        tokens_flat = tokens.reshape(B * M * N, 4, self.k)

        ctx, attn = self._multi_head_cross_attention(queries_flat, tokens_flat)
        x = self.attn_norm(queries_flat + self.drop(ctx))
        x = self.ffn_norm(x + self.drop(self.ffn(x)))                              # [B*M*N,2,K]
        x = x.view(B, M, N, 2, self.k)
        attn = attn.view(B, M, N, 2, 4)

        frag_ctx = x[:, :, :, 0, :]
        dom_ctx = x[:, :, :, 1, :]

        frag_base = 0.5 * (ft + fg)
        dom_base = 0.5 * (dt + dg)
        frag_fused = self.frag_out_norm(frag_base + self.gamma * self.drop(frag_ctx))
        dom_fused = self.dom_out_norm(dom_base + self.gamma * self.drop(dom_ctx))

        frag_fused = frag_fused * pair_mask_f
        dom_fused = dom_fused * pair_mask_f

        frag_modal_attention = attn[:, :, :, 0, :] * pair_mask.unsqueeze(-1).float()
        dom_modal_attention = attn[:, :, :, 1, :] * pair_mask.unsqueeze(-1).float()
        return frag_fused, dom_fused, frag_modal_attention, dom_modal_attention, pair_mask


class PairwiseInteractionEncoder(nn.Module):
    """Construct h_eij from pair-specific fused fragment/domain representations."""

    def __init__(self, k: int = 128, dropout: float = 0.1):
        super().__init__()
        self.k = int(k)
        self.edge_encoder = nn.Sequential(
            nn.Linear(self.k * 4, self.k),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.k, self.k),
            nn.LayerNorm(self.k),
        )

    def forward(
        self,
        frag_fused: torch.Tensor,
        dom_fused: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        pair_mask_f = pair_mask.unsqueeze(-1).float()
        edge_feat = torch.cat(
            [
                frag_fused,
                dom_fused,
                frag_fused * dom_fused,
                torch.abs(frag_fused - dom_fused),
            ],
            dim=-1,
        )
        return self.edge_encoder(edge_feat) * pair_mask_f


class PairwiseLowRankBilinearAFM(nn.Module):
    """Pair-level low-rank bilinear attention over modality-aware hyperedges."""

    def __init__(
        self,
        k: int = 128,
        bilinear_rank: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.k = int(k)
        self.r = int(max(1, bilinear_rank))
        self.scale = 1.0 / math.sqrt(self.r)
        self.proj_frag = nn.Linear(self.k, self.r, bias=False)
        self.proj_dom = nn.Linear(self.k, self.r, bias=False)
        # Eq. (20): bias-free linear hyperedge score.
        self.edge_score = nn.Linear(self.k, 1, bias=False)
        self.out_norm = nn.LayerNorm(self.k)

    def forward(
        self,
        h_e: torch.Tensor,
        frag_fused: torch.Tensor,
        dom_fused: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, N, _ = h_e.shape
        pair_mask = pair_mask.bool()

        q = self.proj_frag(frag_fused)
        k = self.proj_dom(dom_fused)
        bilinear_score = (q * k).sum(dim=-1) * self.scale
        edge_score = self.edge_score(h_e).squeeze(-1)
        pair_logits = bilinear_score + edge_score
        pair_logits = pair_logits.masked_fill(~pair_mask, -1e9)

        beta = F.softmax(pair_logits.view(B, -1), dim=-1).view(B, M, N)
        beta = beta * pair_mask.float()
        beta = beta / beta.sum(dim=(1, 2), keepdim=True).clamp(min=1e-12)

        z = (beta.unsqueeze(-1) * h_e).sum(dim=(1, 2))
        z = self.out_norm(z)
        return z, beta


class ModalityAwareHyperedgeInteractionLayer(nn.Module):
    """Dynamic-query hyperedge Transformer followed by pairwise bilinear attention."""

    def __init__(
        self,
        k: int = 128,
        bilinear_rank: int = 32,
        dropout: float = 0.1,
        modal_gate_hidden: int = 128,
        modal_gate_dropout: float = 0.1,
        hyper_trans_heads: int = 4,
        hyper_trans_dropout: float = 0.1,
        hyper_trans_ffn_mult: int = 2,
        hyper_trans_gamma_init: float = 0.1,
    ):
        super().__init__()
        self.hyperedge_transformer = DynamicQueryHyperedgeTransformer(
            k=k,
            query_hidden=modal_gate_hidden,
            heads=hyper_trans_heads,
            dropout=hyper_trans_dropout,
            ffn_mult=hyper_trans_ffn_mult,
            gamma_init=hyper_trans_gamma_init,
        )
        self.pair_encoder = PairwiseInteractionEncoder(
            k=k,
            dropout=modal_gate_dropout,
        )
        self.afm = PairwiseLowRankBilinearAFM(
            k=k,
            bilinear_rank=bilinear_rank,
            dropout=dropout,
        )

    @staticmethod
    def _side_gate_from_attention(
        attn: torch.Tensor,
        sem_idx: int,
        graph_idx: int,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        sem = attn[..., sem_idx]
        graph = attn[..., graph_idx]
        gate = sem / (sem + graph).clamp(min=1e-12)
        return gate * pair_mask.float()

    def forward(
        self,
        frag_text: torch.Tensor,
        frag_graph: torch.Tensor,
        dom_text: torch.Tensor,
        dom_graph: torch.Tensor,
        frag_mask: torch.Tensor,
        dom_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        frag_fused, dom_fused, frag_attn, dom_attn, pair_mask = self.hyperedge_transformer(
            frag_text=frag_text,
            frag_graph=frag_graph,
            dom_text=dom_text,
            dom_graph=dom_graph,
            frag_mask=frag_mask,
            dom_mask=dom_mask,
        )
        h_e = self.pair_encoder(
            frag_fused=frag_fused,
            dom_fused=dom_fused,
            pair_mask=pair_mask,
        )
        z, beta = self.afm(
            h_e=h_e,
            frag_fused=frag_fused,
            dom_fused=dom_fused,
            pair_mask=pair_mask,
        )

        drug_gate = self._side_gate_from_attention(frag_attn, sem_idx=0, graph_idx=1, pair_mask=pair_mask)
        protein_gate = self._side_gate_from_attention(dom_attn, sem_idx=2, graph_idx=3, pair_mask=pair_mask)

        aux = {
            "frag_modal_attention": frag_attn.detach(),
            "dom_modal_attention": dom_attn.detach(),
            "drug_modal_gate": drug_gate.detach(),
            "protein_modal_gate": protein_gate.detach(),
            "pair_attention_beta": beta.detach(),
            "hyperedge_rep": h_e.detach(),
        }
        return z, aux


class BioAFMDTI(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        model_cfg = cfg.get("MODEL", {})
        self.m_max = None
        self.n_max = None
        self.k = int(model_cfg.get("K", 128))
        dropout = float(model_cfg.get("DROPOUT", 0.1))

        self.frag_encoder = PrecomputedFragmentEncoder(
            in_dim=int(model_cfg.get("CHEMBERTA_EMB_DIM", model_cfg.get("FRAG_EMB_DIM", 384))),
            out_dim=self.k,
            dropout=dropout,
        )
        self.graph_frag_encoder = MolecularGraphFragmentEncoder(
            atom_feat_dim=int(model_cfg.get("GRAPH_ATOM_FEAT_DIM", 44)),
            bond_feat_dim=int(model_cfg.get("GRAPH_BOND_FEAT_DIM", 14)),
            out_dim=self.k,
            num_layers=int(model_cfg.get("PYG_GINE_LAYERS", model_cfg.get("GIN_LAYERS", model_cfg.get("FRAG_GRAPH_NUM_LAYERS", 3)))),
            dropout=dropout,
        )
        self.dom_encoder = PrecomputedDomainEncoder(
            in_dim=int(model_cfg.get("ESM_EMB_DIM", model_cfg.get("DOMAIN_EMB_DIM", 480))),
            out_dim=self.k,
            dropout=dropout,
        )
        self.domain_graph_encoder = ProteinDomainGraphEncoder(
            in_dim=int(model_cfg.get("ESM_EMB_DIM", model_cfg.get("DOMAIN_EMB_DIM", 480))),
            out_dim=self.k,
            heads=int(model_cfg.get("DOMAIN_GRAPH_HEADS", 4)),
            layers=int(model_cfg.get("DOMAIN_GRAPH_LAYERS", 2)),
            dropout=dropout,
        )
        self.interaction = ModalityAwareHyperedgeInteractionLayer(
            k=self.k,
            bilinear_rank=int(model_cfg.get("AFM_BILINEAR_RANK", 32)),
            dropout=dropout,
            modal_gate_hidden=int(model_cfg.get("HYPER_QUERY_HIDDEN", model_cfg.get("MODAL_GATE_HIDDEN", self.k))),
            modal_gate_dropout=float(model_cfg.get("MODAL_GATE_DROPOUT", dropout)),
            hyper_trans_heads=int(model_cfg.get("HYPER_TRANS_HEADS", 4)),
            hyper_trans_dropout=float(model_cfg.get("HYPER_TRANS_DROPOUT", dropout)),
            hyper_trans_ffn_mult=int(model_cfg.get("HYPER_TRANS_FFN_MULT", 2)),
            hyper_trans_gamma_init=float(model_cfg.get("HYPER_TRANS_GAMMA_INIT", 0.1)),
        )
        self.predictor = nn.Sequential(
            nn.Linear(self.k, self.k),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.k, 1),
        )

    def forward(
        self,
        frag_embs: torch.Tensor,
        frag_mask: torch.Tensor,
        graph_batch: Any,
        frag_atom_indices: torch.Tensor,
        frag_atom_mask: torch.Tensor,
        domain_embs: torch.Tensor,
        domain_mask: torch.Tensor,
        domain_graph_batch: Optional[Any] = None,
        return_attention: bool = False,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]], Dict[str, Any]]:
        if domain_graph_batch is None:
            raise ValueError("domain_graph_batch is required for the protein domain graph branch.")

        frag_text = self.frag_encoder(frag_embs)
        frag_graph = self.graph_frag_encoder(
            graph_batch=graph_batch,
            frag_atom_indices=frag_atom_indices,
            frag_atom_mask=frag_atom_mask,
        )
        dom_text = self.dom_encoder(domain_embs)
        dom_graph, domain_edge_attention = self.domain_graph_encoder(domain_graph_batch, domain_mask)

        z, aux = self.interaction(
            frag_text=frag_text,
            frag_graph=frag_graph,
            dom_text=dom_text,
            dom_graph=dom_graph,
            frag_mask=frag_mask,
            dom_mask=domain_mask,
        )
        preds = self.predictor(z)
        aux["domain_edge_attention"] = domain_edge_attention
        aux["domain_edge_index"] = domain_graph_batch.edge_index.detach()
        if hasattr(domain_graph_batch, "ptr") and domain_graph_batch.ptr is not None:
            aux["domain_graph_ptr"] = domain_graph_batch.ptr.detach()

        if return_aux:
            return {"preds": preds, "aux": aux}
        if return_attention:
            return preds, aux
        return preds
