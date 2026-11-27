#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py (DTI binary classification with precomputed ChemBERTa/ESM embeddings)

Required preprocessing outputs:
- datasets/<data>/protein_to_pfam_domains.pkl
- datasets/<data>/smiles_to_brics.pkl
- datasets/<data>/smiles_to_brics_atom_map.pkl
- datasets/<data>/frag_chemberta.pt
- datasets/<data>/prot_esm_domain.pt

Run:
python preprocess.py --data davis --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5
python lm_embed.py --data davis --cfg configs/DTIModel.yaml --batch-size 32 --device cuda:0
python main.py --cfg configs/DTIModel.yaml --data davis
"""

from __future__ import annotations

import os
import logging
import argparse

import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from utils import (
    set_seed, mkdir, load_config,
    load_pfam_domain_map,
    load_pickle, save_pickle,
)
from dataProcess import DTIDataset
from models import BioAFMDTI
from train import Training


def _safe_stratify(y: np.ndarray):
    try:
        vals, cnts = np.unique(y, return_counts=True)
        if len(vals) < 2 or np.any(cnts < 2):
            return None
        return y
    except Exception:
        return None


def _setup_logger(out_dir: str):
    mkdir(out_dir)
    log_path = os.path.join(out_dir, "train.log")
    logger = logging.getLogger("bioafm")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.info(f"[Log] {log_path}")
    return logger


def _infer_last_dim(m: dict, default: int) -> int:
    for v in m.values():
        t = torch.as_tensor(v)
        if t.numel() > 0:
            return int(t.shape[-1])
    return int(default)


def _load_lm_embeddings(data_dir: str, cfg: dict, logger):
    model_cfg = cfg.setdefault("MODEL", {})
    frag_file = model_cfg.get("FRAG_EMB_FILE", "frag_chemberta.pt")
    domain_file = model_cfg.get("DOMAIN_EMB_FILE", "prot_esm_domain.pt")
    frag_path = frag_file if os.path.isabs(str(frag_file)) else os.path.join(data_dir, str(frag_file))
    domain_path = domain_file if os.path.isabs(str(domain_file)) else os.path.join(data_dir, str(domain_file))

    if not os.path.exists(frag_path):
        raise FileNotFoundError(f"Fragment LM embeddings not found: {frag_path}. Run lm_embed.py first.")
    if not os.path.exists(domain_path):
        raise FileNotFoundError(f"Protein-domain LM embeddings not found: {domain_path}. Run lm_embed.py first.")

    frag_emb_map = torch.load(frag_path, map_location="cpu")
    prot_domain_emb_map = torch.load(domain_path, map_location="cpu")

    frag_dim = _infer_last_dim(frag_emb_map, int(model_cfg.get("CHEMBERTA_EMB_DIM", 384)))
    domain_dim = _infer_last_dim(prot_domain_emb_map, int(model_cfg.get("ESM_EMB_DIM", 480)))
    model_cfg["CHEMBERTA_EMB_DIM"] = frag_dim
    model_cfg["ESM_EMB_DIM"] = domain_dim

    logger.info(f"[LM Emb] loaded: {frag_path} size={len(frag_emb_map)} dim={frag_dim}")
    logger.info(f"[LM Emb] loaded: {domain_path} size={len(prot_domain_emb_map)} dim={domain_dim}")
    return frag_emb_map, prot_domain_emb_map, frag_dim, domain_dim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    cfg = load_config(args.cfg)

    out_dir = os.path.join("result", args.data, "regular")
    logger = _setup_logger(out_dir)
    setup_cfg = cfg.get("SETUP", {})
    model_cfg = cfg.get("MODEL", {})

    set_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[Device] {device}")
    logger.info("[Task] DTI binary prediction with precomputed ChemBERTa/ESM embeddings")

    csv_path = os.path.join("datasets", args.data, f"{args.data}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    for col in ["SMILES", "Protein", "Y"]:
        if col not in df.columns:
            raise ValueError(f"{csv_path} must contain columns: SMILES, Protein, Y")

    test_ratio = float(setup_cfg.get("TEST_RATIO", 0.1))
    val_ratio = float(setup_cfg.get("VAL_RATIO", 0.1))

    y_all = df["Y"].values
    df_trainval, df_test = train_test_split(
        df,
        test_size=test_ratio,
        random_state=args.seed,
        stratify=_safe_stratify(y_all),
    )
    val_ratio_rel = val_ratio / max(1e-8, (1.0 - test_ratio))
    y_tv = df_trainval["Y"].values
    df_train, df_val = train_test_split(
        df_trainval,
        test_size=val_ratio_rel,
        random_state=args.seed,
        stratify=_safe_stratify(y_tv),
    )

    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)
    logger.info(f"[Split] train={len(df_train)} val={len(df_val)} test={len(df_test)}")

    data_dir = os.path.join("datasets", args.data)
    pfam_map = load_pfam_domain_map(os.path.join(data_dir, "protein_to_pfam_domains.pkl"))
    smiles_to_topm = load_pickle(os.path.join(data_dir, "smiles_to_brics.pkl"))
    atom_map_path = os.path.join(data_dir, "smiles_to_brics_atom_map.pkl")
    if not os.path.exists(atom_map_path):
        raise FileNotFoundError(
            f"BRICS atom map not found: {atom_map_path}. "
            "Run preprocess.py first to build the graph branch inputs."
        )
    smiles_to_brics_atom_map = load_pickle(atom_map_path)
    frag_emb_map, prot_domain_emb_map, frag_dim, domain_dim = _load_lm_embeddings(data_dir, cfg, logger)


    logger.info("[Fragment/Domain] No fixed M_MAX/N_MAX limit. Using dynamic batch padding.")

    ds_kwargs = dict(
        pfam_map=pfam_map,
        smiles_to_topm=smiles_to_topm,
        smiles_to_brics_atom_map=smiles_to_brics_atom_map,
        frag_emb_map=frag_emb_map,
        prot_domain_emb_map=prot_domain_emb_map,
        frag_emb_dim=frag_dim,
        domain_emb_dim=domain_dim,
    )
    train_ds = DTIDataset(df_train, **ds_kwargs)
    val_ds = DTIDataset(df_val, **ds_kwargs)
    test_ds = DTIDataset(df_test, **ds_kwargs)
    collate_fn = train_ds.get_collate_fn()

    batch_size = int(setup_cfg.get("BATCH_SIZE", 8))
    num_workers = int(setup_cfg.get("NUM_WORKERS", 0))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn, pin_memory=torch.cuda.is_available())

    model = BioAFMDTI(cfg=cfg).to(device)

    lr = float(setup_cfg.get("LR", 1e-4))
    wd = float(setup_cfg.get("WEIGHT_DECAY", 0.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    scheduler = None
    if bool(setup_cfg.get("USE_SCHEDULER", False)):
        step = int(setup_cfg.get("LR_STEP", 10))
        gamma = float(setup_cfg.get("LR_GAMMA", 0.5))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step, gamma=gamma)

    best_path = os.path.join(out_dir, "best_model.pt")
    trainer = Training(model, train_loader, val_loader, cfg)

    max_epoch = int(setup_cfg.get("MAX_EPOCH", 50))
    trainer.fit(optimizer=optimizer, scheduler=scheduler, device=device, num_epochs=max_epoch, save_path=best_path)

    logger.info(f"[Test] Loading best checkpoint: {best_path}")
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    test_metrics = trainer.evaluate(test_loader, device=device, desc="Test")
    logger.info(
        f"[Test] loss={test_metrics['loss']:.4f} "
        f"auc={test_metrics['auc']:.4f} "
        f"aupr={test_metrics['aupr']:.4f} "
        f"acc={test_metrics['acc']:.4f} "
        f"f1={test_metrics['f1']:.4f}"
    )
    logger.info(f"[Done] Outputs: {out_dir}")


if __name__ == "__main__":
    main()
