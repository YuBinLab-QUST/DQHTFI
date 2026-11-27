#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py (affinity regression with precomputed LM embeddings)

- metrics: CI / MSE / r2_m / AUPR
- saves only best checkpoint (by val_ci)
"""

from __future__ import annotations

import os
import logging
from typing import Dict, Any, Optional

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, average_precision_score

from models import loss_function


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    total = 0
    correct = 0.0

    n = len(y_true)
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue

            total += 1
            if y_true[i] > y_true[j]:
                diff = y_pred[i] - y_pred[j]
            else:
                diff = y_pred[j] - y_pred[i]

            if diff > 0:
                correct += 1.0
            elif diff == 0:
                correct += 0.5

    if total == 0:
        return float("nan")
    return float(correct / total)


def get_k(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(y_pred * y_pred)
    if denom == 0:
        return 0.0
    return float(np.sum(y_obs * y_pred) / denom)


def squared_error_zero(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    k = get_k(y_obs, y_pred)
    y_obs_mean = np.mean(y_obs)
    denom = np.sum((y_obs - y_obs_mean) ** 2)
    if denom == 0:
        return 0.0
    num = np.sum((y_obs - k * y_pred) ** 2)
    return float(1 - num / denom)


def get_rm2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    r = np.corrcoef(y_true, y_pred)[0, 1]
    if np.isnan(r):
        return float("nan")
    r2 = r * r
    r02 = squared_error_zero(y_true, y_pred)
    # Eq. (36): r2 >= r02 analytically; guard against negative round-off.
    return float(r2 * (1 - np.sqrt(max(r2 - r02, 0.0))))


class Training:
    DATASET_AUPR_THRESHOLDS = {
        "davis": 7.0,
        "kiba": 12.1,
    }

    def __init__(self, model, train_loader, val_loader, cfg: dict, dataset_name: Optional[str] = None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg or {}
        setup = self.cfg.get("SETUP", {})
        self.patience = int(setup.get("EARLY_STOPPING_PATIENCE", 200))
        self.min_delta = float(setup.get("EARLY_STOPPING_MIN_DELTA", 1e-6))
        self.logger = logging.getLogger("bioafm")
        self.dataset_name = str(dataset_name or "").strip().lower()
        self.aupr_threshold = float(self.DATASET_AUPR_THRESHOLDS.get(self.dataset_name, 7.0))
        self.logger.info(
            f"[AUPR] dataset={self.dataset_name or 'unknown'} threshold={self.aupr_threshold:.4f}"
        )

    def _step(self, batch, device):
        (
            frag_embs, frag_mask,
            graph_batch, frag_atom_indices, frag_atom_mask,
            domain_embs, domain_mask,
            domain_graph_batch,
            labels
        ) = batch

        frag_embs = frag_embs.to(device, non_blocking=True)
        frag_mask = frag_mask.to(device, non_blocking=True)
        graph_batch = graph_batch.to(device)
        frag_atom_indices = frag_atom_indices.to(device, non_blocking=True)
        frag_atom_mask = frag_atom_mask.to(device, non_blocking=True)

        domain_embs = domain_embs.to(device, non_blocking=True)
        domain_mask = domain_mask.to(device, non_blocking=True)
        domain_graph_batch = domain_graph_batch.to(device)

        labels = labels.to(device, non_blocking=True)

        preds = self.model(
            frag_embs=frag_embs,
            frag_mask=frag_mask,
            graph_batch=graph_batch,
            frag_atom_indices=frag_atom_indices,
            frag_atom_mask=frag_atom_mask,
            domain_embs=domain_embs,
            domain_mask=domain_mask,
            domain_graph_batch=domain_graph_batch,
            return_aux=False,
        )
        preds, loss = loss_function(preds, labels)
        return preds.detach(), labels.detach(), loss

    @torch.no_grad()
    def evaluate(self, loader, device, desc="Val") -> Dict[str, float]:
        self.model.eval()
        losses = []
        preds = []
        labels = []

        for batch in tqdm(loader, desc=f"{desc} Epoch", leave=False):
            p, y, loss = self._step(batch, device)
            losses.append(float(loss.item()))
            preds.append(p.cpu().numpy())
            labels.append(y.cpu().numpy())

        y_pred = np.concatenate(preds).reshape(-1)
        y_true = np.concatenate(labels).reshape(-1)

        mse = float(mean_squared_error(y_true, y_pred))
        ci = concordance_index(y_true, y_pred)
        r2m = get_rm2(y_true, y_pred)

        y_bin = (y_true > self.aupr_threshold).astype(np.int64)
        if len(np.unique(y_bin)) < 2:
            aupr = float("nan")
            self.logger.warning(
                f"[AUPR] {desc}: skipped because labels become a single class after "
                f"threshold={self.aupr_threshold:.4f}"
            )
        else:
            aupr = float(average_precision_score(y_bin, y_pred))

        return {
            "loss": float(np.mean(losses)) if losses else 0.0,
            "mse": mse,
            "ci": ci,
            "r2m": r2m,
            "aupr": aupr,
        }

    def fit(self, optimizer, scheduler: Optional[Any], device, num_epochs: int, save_path: str):
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        best_ci = -1.0
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, int(num_epochs) + 1):
            self.model.train()
            train_losses = []

            for batch in tqdm(self.train_loader, desc=f"Train Epoch {epoch}", leave=False):
                optimizer.zero_grad(set_to_none=True)
                _, _, loss = self._step(batch, device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(float(loss.item()))

            if scheduler is not None:
                scheduler.step()

            val = self.evaluate(self.val_loader, device, desc="Val")
            train_loss = float(np.mean(train_losses)) if train_losses else 0.0

            improved = (val["ci"] == val["ci"]) and (val["ci"] > best_ci + self.min_delta)
            if improved:
                best_ci = float(val["ci"])
                best_epoch = epoch
                no_improve = 0
                torch.save(self.model.state_dict(), save_path)
                best_tag = "YES"
            else:
                no_improve += 1
                best_tag = "no"

            self.logger.info(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_loss:.4f} val_loss={val['loss']:.4f} | "
                f"val_ci={val['ci']:.4f} val_mse={val['mse']:.4f} "
                f"val_r2m={val['r2m']:.4f} val_aupr={val['aupr']:.4f} "
                f"best={best_tag} (best_epoch={best_epoch}, best_ci={best_ci:.4f})"
            )

            if no_improve >= self.patience:
                self.logger.info(
                    f"Early stopping: val_ci did not improve for {self.patience} epochs. "
                    f"Stop at epoch={epoch}. Best epoch={best_epoch}, best_ci={best_ci:.4f}."
                )
                break

        if not os.path.exists(save_path):
            torch.save(self.model.state_dict(), save_path)
