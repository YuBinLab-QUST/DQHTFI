#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dataProcess.py (BioAFM-DTI, dynamic batching + PyG graph branch + precomputed LM embeddings)

Reads from preprocessing:
- precomputed BRICS fragments per SMILES: smiles_to_brics.pkl
- precomputed BRICS fragment-to-atom mapping: smiles_to_brics_atom_map.pkl
- precomputed ChemBERTa fragment embeddings: frag_chemberta.pt
- precomputed ESM PFAM-domain embeddings: prot_esm_domain.pt

Drug side:
- Text branch uses precomputed BRICS-fragment ChemBERTa embeddings.
- Graph branch builds a full RDKit molecular graph as a PyG Data object.
- Fragment-to-atom indices are global indices aligned with PyG Batch.x and the
  fragment order is exactly aligned with frag_embs / frag_mask.

Protein side:
- Domain branch uses precomputed ESM domain embeddings.

Dataset collate output:
(frag_embs, frag_mask,
 graph_batch, frag_atom_indices, frag_atom_mask,
 domain_embs, domain_mask,
 domain_graph_batch,
 labels)
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.utils.data as data

try:
    from torch_geometric.data import Data, Batch
except ImportError as e:
    raise ImportError(
        "PyTorch Geometric is required for the PyG graph branch. "
        "Install it first, for example: pip install torch_geometric"
    ) from e


ATOM_FEATURE_DIM = 44
BOND_FEATURE_DIM = 14


def _one_hot_with_unknown(value, choices: List[Any]) -> List[float]:
    out = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices)
    out[idx] = 1.0
    return out


def _atom_features(atom) -> List[float]:
    from rdkit import Chem

    atom_types = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
    degrees = [0, 1, 2, 3, 4, 5]
    formal_charges = [-2, -1, 0, 1, 2]
    hybridizations = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]
    total_hs = [0, 1, 2, 3, 4]
    chiral_tags = [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    ]

    feat: List[float] = []
    feat += _one_hot_with_unknown(atom.GetAtomicNum(), atom_types)          # 13
    feat += _one_hot_with_unknown(atom.GetTotalDegree(), degrees)           # 7
    feat += _one_hot_with_unknown(atom.GetFormalCharge(), formal_charges)   # 6
    feat += _one_hot_with_unknown(atom.GetHybridization(), hybridizations)  # 6
    feat += _one_hot_with_unknown(atom.GetTotalNumHs(), total_hs)           # 6
    feat += _one_hot_with_unknown(atom.GetChiralTag(), chiral_tags)         # 4
    feat += [float(atom.GetIsAromatic())]
    feat += [float(atom.IsInRing())]
    assert len(feat) == ATOM_FEATURE_DIM
    return feat


def _bond_features(bond) -> List[float]:
    from rdkit import Chem

    bond_types = [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ]
    stereo_types = [
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOANY,
        Chem.rdchem.BondStereo.STEREOZ,
        Chem.rdchem.BondStereo.STEREOE,
        Chem.rdchem.BondStereo.STEREOCIS,
        Chem.rdchem.BondStereo.STEREOTRANS,
    ]
    feat: List[float] = []
    feat += _one_hot_with_unknown(bond.GetBondType(), bond_types)  # 5
    feat += [float(bond.GetIsConjugated())]
    feat += [float(bond.IsInRing())]
    feat += _one_hot_with_unknown(bond.GetStereo(), stereo_types)  # 7
    assert len(feat) == BOND_FEATURE_DIM
    return feat


def _empty_graph() -> Data:
    # One zero atom avoids zero-sized tensors in rare invalid-SMILES batches.
    return Data(
        x=torch.zeros((1, ATOM_FEATURE_DIM), dtype=torch.float32),
        edge_index=torch.zeros((2, 0), dtype=torch.long),
        edge_attr=torch.zeros((0, BOND_FEATURE_DIM), dtype=torch.float32),
    )


def _mol_to_pyg_data(smiles: str) -> Data:
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return _empty_graph()

    x = torch.tensor([_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)

    edges = []
    edge_attrs = []
    for bond in mol.GetBonds():
        i = int(bond.GetBeginAtomIdx())
        j = int(bond.GetEndAtomIdx())
        bf = _bond_features(bond)
        edges.append((i, j))
        edge_attrs.append(bf)
        edges.append((j, i))
        edge_attrs.append(bf)

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEATURE_DIM), dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def _to_float_tensor(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float()
    return torch.as_tensor(x, dtype=torch.float32).detach().cpu()


def _infer_dim_from_map(m: Optional[Dict[Any, Any]], default: int) -> int:
    if isinstance(m, dict):
        for v in m.values():
            try:
                t = _to_float_tensor(v)
                if t.numel() == 0:
                    continue
                return int(t.shape[-1])
            except Exception:
                continue
    return int(default)


def _domain_graph_from_embeddings(x: torch.Tensor) -> Data:
    """
    Build a fully connected PFAM-domain graph with self-loops.
    Node features are precomputed ESM domain embeddings.
    """
    x = x.detach().cpu().float()
    n = int(x.size(0))
    if n <= 0:
        x = torch.zeros((1, int(x.size(-1)) if x.dim() == 2 else 1), dtype=torch.float32)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        return Data(x=x, edge_index=edge_index)

    edges = []
    if n == 1:
        edges.append((0, 0))
    else:
        for src in range(n):
            for dst in range(n):
                if src != dst:
                    edges.append((src, dst))
        # Explicit self-loops preserve each domain as a graph node even when
        # attention later suppresses all cross-domain messages.
        for idx in range(n):
            edges.append((idx, idx))

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return Data(x=x.contiguous(), edge_index=edge_index)


class DTIDataset(data.Dataset):
    def __init__(
        self,
        df,
        pfam_map: Dict[str, List[Dict[str, Any]]],
        smiles_to_topm: Dict[str, List[str]],
        smiles_to_brics_atom_map: Optional[Dict[str, List[List[int]]]] = None,
        frag_emb_map: Optional[Dict[str, Any]] = None,
        prot_domain_emb_map: Optional[Dict[str, Any]] = None,
        frag_emb_dim: Optional[int] = None,
        domain_emb_dim: Optional[int] = None,
        m_max: Optional[int] = None,
        n_max: Optional[int] = None,
    ):
        """m_max/n_max are ignored; fragment/domain counts are uncapped."""
        self.df = df.reset_index(drop=True)
        self.pfam_map = pfam_map
        self.smiles_to_topm = smiles_to_topm
        self.smiles_to_brics_atom_map = smiles_to_brics_atom_map or {}
        self.frag_emb_map = {str(k): _to_float_tensor(v) for k, v in (frag_emb_map or {}).items()}
        self.prot_domain_emb_map = {str(k): _to_float_tensor(v) for k, v in (prot_domain_emb_map or {}).items()}
        self.frag_emb_dim = int(frag_emb_dim) if frag_emb_dim is not None else _infer_dim_from_map(self.frag_emb_map, 384)
        self.domain_emb_dim = int(domain_emb_dim) if domain_emb_dim is not None else _infer_dim_from_map(self.prot_domain_emb_map, 480)
        self.m_max = None
        self.n_max = None
        self._graph_cache: Dict[str, Data] = {}

    def __len__(self):
        return len(self.df)

    def _get_graph(self, smiles: str) -> Data:
        if smiles not in self._graph_cache:
            self._graph_cache[smiles] = _mol_to_pyg_data(smiles)
        return self._graph_cache[smiles]

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        smiles = str(row["SMILES"])
        protein = str(row["Protein"])
        y = float(row["Y"])

        frags = list(self.smiles_to_topm.get(smiles, []))

        frag_atom_lists = self.smiles_to_brics_atom_map.get(smiles, [])
        if len(frag_atom_lists) != len(frags):
            frag_atom_lists = [[] for _ in frags]
        else:
            frag_atom_lists = [list(x) for x in frag_atom_lists]

        graph = self._get_graph(smiles)

        doms = list(self.pfam_map.get(protein, []))
        if doms:
            doms = sorted(
                doms,
                key=lambda d: (
                    float(d.get("evalue", 1e9)),
                    -(int(d.get("end", 0)) - int(d.get("start", 0)) + 1),
                ),
            )

        return smiles, frags, frag_atom_lists, graph, protein, doms, y

    def get_collate_fn(self):
        frag_emb_map = self.frag_emb_map
        prot_domain_emb_map = self.prot_domain_emb_map
        frag_emb_dim = self.frag_emb_dim
        domain_emb_dim = self.domain_emb_dim

        def collate(batch):
            B = len(batch)

            m_batch = max(1, max((len(item[1]) for item in batch), default=0))
            n_batch = max(1, max((len(item[5]) for item in batch), default=0))
            a_batch = max(
                1,
                max((max((len(x) for x in item[2]), default=0) for item in batch), default=0),
            )

            frag_embs = torch.zeros((B, m_batch, frag_emb_dim), dtype=torch.float32)
            frag_mask = torch.zeros((B, m_batch), dtype=torch.bool)
            domain_embs = torch.zeros((B, n_batch, domain_emb_dim), dtype=torch.float32)
            domain_mask = torch.zeros((B, n_batch), dtype=torch.bool)
            labels = torch.zeros((B,), dtype=torch.float32)

            frag_atom_indices = torch.full((B, m_batch, a_batch), -1, dtype=torch.long)
            frag_atom_mask = torch.zeros((B, m_batch, a_batch), dtype=torch.bool)

            graph_list: List[Data] = []
            domain_graph_list: List[Data] = []
            atom_offset = 0

            for i, (_, frags, frag_atom_lists, graph, prot, doms, y) in enumerate(batch):
                graph_list.append(graph)
                num_atoms = int(graph.x.size(0))

                frags = list(frags)
                if len(frags) > 0:
                    frag_mask[i, : len(frags)] = True
                    for m, s in enumerate(frags):
                        emb = frag_emb_map.get(str(s), None)
                        if emb is not None and emb.numel() > 0:
                            d = min(frag_emb_dim, int(emb.shape[-1]))
                            frag_embs[i, m, :d] = emb.reshape(-1)[:d]

                for m, atom_ids in enumerate(frag_atom_lists[:m_batch]):
                    valid = []
                    for aidx in atom_ids:
                        aidx = int(aidx)
                        if 0 <= aidx < num_atoms:
                            valid.append(atom_offset + aidx)
                    valid = valid[:a_batch]
                    if valid:
                        frag_atom_indices[i, m, : len(valid)] = torch.tensor(valid, dtype=torch.long)
                        frag_atom_mask[i, m, : len(valid)] = True

                atom_offset += num_atoms

                doms = list(doms)
                prot_emb = prot_domain_emb_map.get(str(prot), None)
                if prot_emb is not None:
                    prot_emb = prot_emb.float()
                    if prot_emb.dim() == 1:
                        prot_emb = prot_emb.unsqueeze(0)

                for j, dct in enumerate(doms[:n_batch]):
                    domain_mask[i, j] = True
                    if prot_emb is not None and j < int(prot_emb.size(0)):
                        d = min(domain_emb_dim, int(prot_emb.size(-1)))
                        domain_embs[i, j, :d] = prot_emb[j].reshape(-1)[:d]

                n_valid = int(domain_mask[i].sum().item())
                if n_valid > 0:
                    domain_graph_list.append(_domain_graph_from_embeddings(domain_embs[i, :n_valid]))
                else:
                    domain_graph_list.append(_domain_graph_from_embeddings(torch.zeros((0, domain_emb_dim), dtype=torch.float32)))

                labels[i] = float(y)

            graph_batch = Batch.from_data_list(graph_list) if graph_list else Batch.from_data_list([_empty_graph()])
            domain_graph_batch = Batch.from_data_list(domain_graph_list)

            return (
                frag_embs, frag_mask,
                graph_batch, frag_atom_indices, frag_atom_mask,
                domain_embs, domain_mask,
                domain_graph_batch,
                labels,
            )

        return collate
