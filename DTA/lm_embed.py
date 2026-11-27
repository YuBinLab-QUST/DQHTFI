#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lm_embed.py (DQHTFI-DTA)

Offline large pretrained-model embedding extraction for DQHTFI-DTA.

Inputs produced by preprocess.py:
- datasets/<data>/smiles_to_brics.pkl
- datasets/<data>/protein_to_pfam_domains.pkl

Outputs:
- datasets/<data>/frag_chemberta.pt
    Dict[str, Tensor[chemberta_hidden_dim]]
- datasets/<data>/prot_esm_domain.pt
    Dict[str, Tensor[num_domains, esm_hidden_dim]]

Run:
python lm_embed.py --data davis --cfg configs/DTIModel.yaml --batch-size 64 --device cuda:0
"""

from __future__ import annotations

import os
import argparse
from typing import Dict, Any, List, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from tqdm import tqdm
from transformers import RobertaTokenizer, RobertaModel
import esm

from utils import load_config, load_pickle, load_pfam_domain_map, set_seed


ESM_LAYERS = {
    "esm2_t6_8M_UR50D": 6,
    "esm2_t12_35M_UR50D": 12,
    "esm2_t30_150M_UR50D": 30,
    "esm2_t33_650M_UR50D": 33,
    "esm2_t36_3B_UR50D": 36,
}


ESM_DIMS = {
    "esm2_t6_8M_UR50D": 320,
    "esm2_t12_35M_UR50D": 480,
    "esm2_t30_150M_UR50D": 640,
    "esm2_t33_650M_UR50D": 1280,
    "esm2_t36_3B_UR50D": 2560,
}


def _sorted_domains(doms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        list(doms),
        key=lambda d: (
            float(d.get("evalue", 1e9)),
            -(int(d.get("end", 0)) - int(d.get("start", 0)) + 1),
        ),
    )


def _batched(items: List[Any], batch_size: int):
    for i in range(0, len(items), int(batch_size)):
        yield items[i: i + int(batch_size)]


def _normalize_esm_name(model_name: str) -> str:
    name = str(model_name).strip().rstrip("/").split("/")[-1]
    if name not in ESM_LAYERS:
        supported = ", ".join(sorted(ESM_LAYERS))
        raise ValueError(
            f"Unsupported fair-esm model '{model_name}'. Supported models: {supported}"
        )
    return name


def _load_fair_esm_model(
    model_name: str,
    device: torch.device,
) -> Tuple[torch.nn.Module, Any, int, int]:
    name = _normalize_esm_name(model_name)
    loader = getattr(esm.pretrained, name, None)
    if loader is None:
        raise AttributeError(f"fair-esm has no pretrained loader named '{name}'")

    print(f"[ESM] loading fair-esm model: {name}")
    model, alphabet = loader()
    batch_converter = alphabet.get_batch_converter()
    model = model.to(device)
    model.eval()

    last_layer = int(ESM_LAYERS[name])
    hidden_dim = int(ESM_DIMS[name])
    print(f"[ESM] model loaded on {device}; layer={last_layer}, dim={hidden_dim}")
    return model, batch_converter, last_layer, hidden_dim


@torch.no_grad()
def build_fragment_embeddings(
    smiles_to_brics: Dict[str, List[str]],
    model_name: str,
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Encode BRICS fragments with ChemBERTa without truncation. max_len is unused."""
    _ = max_len

    frags = sorted({str(f) for xs in smiles_to_brics.values() for f in xs if str(f)})
    print(f"[ChemBERTa] unique fragments={len(frags)}")
    print("[ChemBERTa] tokenizer truncation is disabled")

    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    model = RobertaModel.from_pretrained(model_name).to(device)
    model.eval()

    out: Dict[str, torch.Tensor] = {}
    for batch in tqdm(list(_batched(frags, batch_size)), desc="ChemBERTa fragments"):
        encoded = tokenizer(
            batch,
            padding=True,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        outputs = model(**encoded)
        hidden = outputs.last_hidden_state.float()
        attn = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * attn).sum(dim=1) / attn.sum(dim=1).clamp(min=1.0)
        pooled = pooled.detach().cpu()
        for s, vec in zip(batch, pooled):
            out[str(s)] = vec.contiguous()

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def build_protein_domain_embeddings(
    pfam_map: Dict[str, List[Dict[str, Any]]],
    model_name: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Encode complete protein sequences with fair-esm ESM-2 and pool PFAM domains.

    This follows the ESP-DTI full-sequence ESM-2 strategy (one protein per forward pass).
    PFAM coordinates are assumed to be 1-based inclusive (hmmscan convention).
    """
    proteins = sorted(str(p) for p in pfam_map.keys())
    print(f"[ESM] unique proteins={len(proteins)}")
    print("[ESM] full-sequence fair-esm encoding; protein batch size is fixed to 1")

    model, batch_converter, last_layer, hidden_dim = _load_fair_esm_model(
        model_name=model_name,
        device=device,
    )

    out: Dict[str, torch.Tensor] = {}

    for protein in tqdm(proteins, desc="ESM protein domains (batch=1)"):
        doms = _sorted_domains(pfam_map.get(str(protein), []))
        if not doms:
            out[str(protein)] = torch.zeros((0, hidden_dim), dtype=torch.float32)
            continue

        batch_data = [("protein_0", protein)]

        try:
            batch_labels, batch_strs, batch_tokens = batch_converter(batch_data)
            _ = batch_labels

            token_length = int(batch_tokens.size(1))
            if token_length > 8196:
                print(
                    f"[ESM] warning: sequence token length={token_length} (>8196); "
                    "this may cause substantial GPU memory use"
                )

            batch_tokens = batch_tokens.to(device)

            results = model(
                batch_tokens,
                repr_layers=[last_layer],
                return_contacts=False,
            )
            token_embeddings = results["representations"][last_layer]  # [1, T, H]

            seq_len = len(protein)
            # fair-esm adds BOS/EOS tokens. Residues occupy [1, seq_len] inclusively.
            residue_hidden = token_embeddings[0, 1: seq_len + 1].float()

            if int(residue_hidden.size(0)) != seq_len:
                raise RuntimeError(
                    "ESM residue-length mismatch: "
                    f"protein_len={seq_len}, residue_embedding_len={residue_hidden.size(0)}, "
                    f"token_len={token_length}"
                )

            dom_vecs: List[torch.Tensor] = []
            for d in doms:
                start = int(d.get("start", 1))
                end = int(d.get("end", 1))

                if start < 1 or end < 1 or start > seq_len or end > seq_len:
                    raise ValueError(
                        "PFAM domain coordinate out of protein range: "
                        f"start={start}, end={end}, protein_len={seq_len}, "
                        f"pfam_id={d.get('pfam_id', 'unknown')}"
                    )

                s_1based, e_1based = min(start, end), max(start, end)
                # Convert 1-based inclusive [s, e] to zero-based half-open [s-1, e).
                s0 = s_1based - 1
                e0 = e_1based
                domain_hidden = residue_hidden[s0:e0]

                if domain_hidden.numel() == 0:
                    raise RuntimeError(
                        "Empty PFAM domain slice after coordinate conversion: "
                        f"start={start}, end={end}, protein_len={seq_len}, "
                        f"pfam_id={d.get('pfam_id', 'unknown')}"
                    )

                vec = domain_hidden.mean(dim=0)
                dom_vecs.append(vec.detach().cpu())

            out[str(protein)] = torch.stack(dom_vecs, dim=0).contiguous()

            del batch_tokens, results, token_embeddings, residue_hidden

        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(
                "Full-length fair-esm encoding failed. No fallback features were used. "
                f"protein_length={len(protein)}, model={_normalize_esm_name(model_name)}"
            ) from exc

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--protein-batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--frag-out", default=None)
    parser.add_argument("--domain-out", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = load_config(args.cfg)
    model_cfg = cfg.get("MODEL", {})

    device = torch.device(
        args.device if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[Device] {device}")

    if args.protein_batch_size not in (None, 1):
        print(
            f"[ESM] warning: --protein-batch-size={args.protein_batch_size} is ignored; "
            "full-sequence ESM encoding is fixed to batch size 1"
        )

    data_dir = os.path.join("datasets", args.data)
    brics_path = os.path.join(data_dir, "smiles_to_brics.pkl")
    pfam_map_path = os.path.join(data_dir, "protein_to_pfam_domains.pkl")

    if not os.path.exists(brics_path):
        raise FileNotFoundError(f"BRICS file not found: {brics_path}. Run preprocess.py first.")
    if not os.path.exists(pfam_map_path):
        raise FileNotFoundError(f"PFAM map not found: {pfam_map_path}. Run preprocess.py first.")

    frag_file = args.frag_out or model_cfg.get("FRAG_EMB_FILE", "frag_chemberta.pt")
    domain_file = args.domain_out or model_cfg.get("DOMAIN_EMB_FILE", "prot_esm_domain.pt")
    frag_out_path = frag_file if os.path.isabs(str(frag_file)) else os.path.join(data_dir, str(frag_file))
    domain_out_path = domain_file if os.path.isabs(str(domain_file)) else os.path.join(data_dir, str(domain_file))

    smiles_to_brics = load_pickle(brics_path)
    pfam_map = load_pfam_domain_map(pfam_map_path)

    if args.force or not os.path.exists(frag_out_path):
        frag_emb = build_fragment_embeddings(
            smiles_to_brics=smiles_to_brics,
            model_name=model_cfg.get("CHEMBERTA_NAME", "DeepChem/ChemBERTa-77M-MLM"),
            max_len=int(model_cfg.get("CHEMBERTA_MAX_LEN", 256)),
            batch_size=int(args.batch_size),
            device=device,
        )
        os.makedirs(os.path.dirname(frag_out_path) or ".", exist_ok=True)
        torch.save(frag_emb, frag_out_path)
        print(f"[Saved] {frag_out_path} size={len(frag_emb)}")
    else:
        print(f"[Skip] existing fragment embeddings: {frag_out_path}")

    if args.force or not os.path.exists(domain_out_path):
        domain_emb = build_protein_domain_embeddings(
            pfam_map=pfam_map,
            model_name=model_cfg.get("ESM_NAME", "facebook/esm2_t12_35M_UR50D"),
            device=device,
        )
        os.makedirs(os.path.dirname(domain_out_path) or ".", exist_ok=True)
        torch.save(domain_emb, domain_out_path)
        print(f"[Saved] {domain_out_path} size={len(domain_emb)}")
    else:
        print(f"[Skip] existing protein-domain embeddings: {domain_out_path}")

    print("[Done] LM embedding precompute complete.")


if __name__ == "__main__":
    main()
