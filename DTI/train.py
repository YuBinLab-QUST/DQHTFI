#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py (DTI binary classification with precomputed LM embeddings)

- metrics: AUC / AUPR / ACC / Precision / Recall / F1
- early stopping: configurable epochs without val_auc improvement
- saves only best checkpoint (by val_auc)
"""

from __future__ import annotations

import os
import logging
from typing import Dict, Any, Optional

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, accuracy_score

from models import loss_function


class Training:
    def __init__(self, model, train_loader, val_loader, cfg: dict):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg or {}
        setup = self.cfg.get("SETUP", {})
        self.patience = int(setup.get("EARLY_STOPPING_PATIENCE", 100))
        self.min_delta = float(setup.get("EARLY_STOPPING_MIN_DELTA", 1e-6))
        self.logger = logging.getLogger("bioafm")

    def _step(self, batch, device):
        (
            frag_embs, frag_mask,
            graph_batch, frag_atom_indices, frag_atom_mask,
            domain_embs, domain_mask,
            domain_graph_batch,
            labels,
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
        logits = []
        labels = []

        for batch in tqdm(loader, desc=f"{desc} Epoch", leave=False):
            p, y, loss = self._step(batch, device)
            losses.append(float(loss.item()))
            logits.append(p.cpu().numpy())
            labels.append(y.cpu().numpy())

        y_logit = np.concatenate(logits).reshape(-1)
        y_true = np.concatenate(labels).reshape(-1)
        y_prob = 1.0 / (1.0 + np.exp(-y_logit))

        if len(np.unique(y_true)) < 2:
            auc = float("nan")
            aupr = float("nan")
        else:
            auc = float(roc_auc_score(y_true, y_prob))
            aupr = float(average_precision_score(y_true, y_prob))

        y_pred = (y_prob >= 0.5).astype(np.int64)
        acc = float(accuracy_score(y_true, y_pred))
        pre, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )

        return {
            "loss": float(np.mean(losses)) if losses else 0.0,
            "auc": auc,
            "aupr": aupr,
            "acc": acc,
            "pre": float(pre),
            "rec": float(rec),
            "f1": float(f1),
        }

    def fit(self, optimizer, scheduler: Optional[Any], device, num_epochs: int, save_path: str):
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        best_auc = -1.0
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

            improved = (val["auc"] == val["auc"]) and (val["auc"] > best_auc + self.min_delta)
            if improved:
                best_auc = float(val["auc"])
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
                f"val_auc={val['auc']:.4f} val_aupr={val['aupr']:.4f} "
                f"val_acc={val['acc']:.4f} val_f1={val['f1']:.4f} "
                f"best={best_tag} (best_epoch={best_epoch}, best_auc={best_auc:.4f})"
            )

            if no_improve >= self.patience:
                self.logger.info(
                    f"Early stopping: val_auc did not improve for {self.patience} epochs. "
                    f"Stop at epoch={epoch}. Best epoch={best_epoch}, best_auc={best_auc:.4f}."
                )
                break

        if not os.path.exists(save_path):
            torch.save(self.model.state_dict(), save_path)
