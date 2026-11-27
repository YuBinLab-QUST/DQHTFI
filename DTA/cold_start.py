#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import logging
import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from utils import (
    set_seed,
    mkdir,
    load_config,
    load_pfam_domain_map,
    load_pickle,
    save_pickle,
)

from dataProcess import DTIDataset
from models import BioAFMDTI
from train import Training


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


def _load_split_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)

    required_cols = ["SMILES", "Protein", "Y"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"{path} must contain columns: {required_cols}")

    return df.reset_index(drop=True)


def _check_entity_overlap(df_train, df_val, df_test, cold_setting: str, logger):
    """
    只做日志检查，不中断训练。
    cold_drug:
        train 和 valid/test 之间 drug 不应重叠。
    cold_target:
        train 和 valid/test 之间 target 不应重叠。
    """
    drug_col = "compound_id" if "compound_id" in df_train.columns else "SMILES"
    target_col = "target_name" if "target_name" in df_train.columns else "Protein"

    train_drugs = set(df_train[drug_col].astype(str))
    val_drugs = set(df_val[drug_col].astype(str))
    test_drugs = set(df_test[drug_col].astype(str))

    train_targets = set(df_train[target_col].astype(str))
    val_targets = set(df_val[target_col].astype(str))
    test_targets = set(df_test[target_col].astype(str))

    train_val_drug_overlap = len(train_drugs & val_drugs)
    train_test_drug_overlap = len(train_drugs & test_drugs)
    val_test_drug_overlap = len(val_drugs & test_drugs)

    train_val_target_overlap = len(train_targets & val_targets)
    train_test_target_overlap = len(train_targets & test_targets)
    val_test_target_overlap = len(val_targets & test_targets)

    logger.info("[Cold Check] drug_col=%s target_col=%s", drug_col, target_col)
    logger.info(
        "[Cold Check] drug overlap: train-valid=%d train-test=%d valid-test=%d",
        train_val_drug_overlap,
        train_test_drug_overlap,
        val_test_drug_overlap,
    )
    logger.info(
        "[Cold Check] target overlap: train-valid=%d train-test=%d valid-test=%d",
        train_val_target_overlap,
        train_test_target_overlap,
        val_test_target_overlap,
    )

    if cold_setting == "cold_drug":
        ok = train_val_drug_overlap == 0 and train_test_drug_overlap == 0
        if ok:
            logger.info("[Cold Check] PASSED: drug cold-start")
        else:
            logger.warning("[Cold Check] FAILED: drug cold-start has train-valid/test drug overlap")

    elif cold_setting == "cold_target":
        ok = train_val_target_overlap == 0 and train_test_target_overlap == 0
        if ok:
            logger.info("[Cold Check] PASSED: target cold-start")
        else:
            logger.warning("[Cold Check] FAILED: target cold-start has train-valid/test target overlap")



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
    parser = argparse.ArgumentParser()

    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)

    parser.add_argument(
        "--cold_setting",
        type=str,
        required=True,
        choices=["cold_drug", "cold_target"],
        help="cold_drug: unseen drugs; cold_target: unseen targets",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    cfg = load_config(args.cfg)

    setup_cfg = cfg.get("SETUP", {})
    model_cfg = cfg.get("MODEL", {})

    set_seed(args.seed)

    device = torch.device(
        args.device
        if args.device is not None
        else "cuda" if torch.cuda.is_available() else "cpu"
    )

    out_dir = os.path.join("result", args.data, args.cold_setting)
    logger = _setup_logger(out_dir)

    logger.info(f"[Device] {device}")
    logger.info("[Task] DTA single cold-start affinity prediction with precomputed ChemBERTa/ESM embeddings")
    logger.info(f"[Cold Setting] {args.cold_setting}")

    data_dir = os.path.join("datasets", args.data)
    cold_dir = os.path.join(data_dir, args.cold_setting)

    train_path = os.path.join(cold_dir, "train.csv")
    valid_path = os.path.join(cold_dir, "valid.csv")
    test_path = os.path.join(cold_dir, "test.csv")

    df_train = _load_split_csv(train_path)
    df_val = _load_split_csv(valid_path)
    df_test = _load_split_csv(test_path)

    logger.info(
        f"[Cold Split] train={len(df_train)} "
        f"valid={len(df_val)} "
        f"test={len(df_test)}"
    )

    logger.info(
        f"[Train] unique SMILES={df_train['SMILES'].nunique()} "
        f"unique Protein={df_train['Protein'].nunique()}"
    )
    logger.info(
        f"[Valid] unique SMILES={df_val['SMILES'].nunique()} "
        f"unique Protein={df_val['Protein'].nunique()}"
    )
    logger.info(
        f"[Test] unique SMILES={df_test['SMILES'].nunique()} "
        f"unique Protein={df_test['Protein'].nunique()}"
    )

    _check_entity_overlap(
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        cold_setting=args.cold_setting,
        logger=logger,
    )

    pfam_map_path = os.path.join(data_dir, "protein_to_pfam_domains.pkl")
    brics_path = os.path.join(data_dir, "smiles_to_brics.pkl")

    pfam_map = load_pfam_domain_map(pfam_map_path)
    smiles_to_topm = load_pickle(brics_path)
    atom_map_path = os.path.join(data_dir, "smiles_to_brics_atom_map.pkl")
    if not os.path.exists(atom_map_path):
        raise FileNotFoundError(
            f"BRICS atom map not found: {atom_map_path}. "
            "Run the updated preprocess.py first to build the graph branch inputs."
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

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    model = BioAFMDTI(cfg=cfg).to(device)

    lr = float(setup_cfg.get("LR", 1e-4))
    weight_decay = float(setup_cfg.get("WEIGHT_DECAY", 0.0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    scheduler = None
    if bool(setup_cfg.get("USE_SCHEDULER", False)):
        step = int(setup_cfg.get("LR_STEP", 10))
        gamma = float(setup_cfg.get("LR_GAMMA", 0.5))

        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step,
            gamma=gamma,
        )

    best_path = os.path.join(out_dir, "best_model.pt")

    trainer = Training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        dataset_name=args.data,
    )

    max_epoch = int(setup_cfg.get("MAX_EPOCH", 50))

    trainer.fit(
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=max_epoch,
        save_path=best_path,
    )

    logger.info(f"[Test] Loading best checkpoint: {best_path}")

    model.load_state_dict(
        torch.load(best_path, map_location=device)
    )

    model.eval()

    test_metrics = trainer.evaluate(
        test_loader,
        device=device,
        desc="Test",
    )

    logger.info(
        f"[{args.cold_setting}-Test] loss={test_metrics['loss']:.4f} "
        f"ci={test_metrics['ci']:.4f} "
        f"mse={test_metrics['mse']:.4f} "
        f"r2m={test_metrics['r2m']:.4f} "
        f"aupr={test_metrics['aupr']:.4f}"
    )

    logger.info(f"[Done] Outputs: {out_dir}")


if __name__ == "__main__":
    main()
