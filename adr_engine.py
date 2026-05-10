"""
adr_engine.py — Training engine, evaluation loop, threshold calibration,
and SHAP explainability for the Late-Fusion Cross-Modal Attention ADR system.

Implements:
  • Focal-loss training loop with early stopping & LR scheduling
  • Per-target threshold calibration (F1-maximisation on validation set)
  • Full evaluation suite (AUROC, AUPRC, Sensitivity, Specificity, MCC …)
  • SHAP wrapper for fused-embedding attribution
  • generate_clinical_report() — structured clinical risk report

NOT runnable directly — imported by main.ipynb.
"""

from __future__ import annotations

import os
import re
import json
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_curve, roc_curve,
    f1_score, matthews_corrcoef,
    confusion_matrix, brier_score_loss,
)

from adr_datasets import make_dataloader, MultiModalADRDataset
from adr_networks import MultiModalLateFusionNet, AlphaFocalLoss, DEVICE

warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLT_AVAILABLE = True
except ImportError:
    PLT_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# 1.  TRAINING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class ADRTrainingEngine:
    """
    Manages model training, validation, and checkpointing.

    Usage
    ─────
    engine = ADRTrainingEngine(model, train_dataset, val_dataset, cfg)
    engine.fit()
    """

    def __init__(
        self,
        model: MultiModalLateFusionNet,
        train_dataset: MultiModalADRDataset,
        val_dataset: MultiModalADRDataset,
        cfg: Dict,
    ):
        self.model   = model.to(DEVICE)
        self.train_ds = train_dataset
        self.val_ds   = val_dataset
        self.cfg      = cfg

        # Hyperparameters
        self.epochs      = cfg.get("epochs", 80)
        self.batch_size  = cfg.get("batch_size", 256)
        self.lr          = cfg.get("lr", 1e-3)
        self.weight_decay= cfg.get("weight_decay", 1e-4)
        self.patience    = cfg.get("patience", 15)
        self.gamma       = cfg.get("focal_gamma", 2.0)
        self.output_dir  = cfg.get("output_dir", "adr_output")
        self.num_workers = cfg.get("num_workers", 0)

        os.makedirs(self.output_dir, exist_ok=True)

        # Build class-balanced focal loss — ADR columns only (all but last)
        y_train      = train_dataset.labels.numpy()
        y_adr        = y_train[:, :-1]   # [N, n_adr_targets]  — excludes is_serious
        pos          = y_adr.sum(axis=0).clip(min=1)
        neg          = y_adr.shape[0] - pos
        pos_weight   = torch.tensor(
            np.clip(neg / pos, 1.0, 20.0), dtype=torch.float32
        ).to(DEVICE)
        # Alpha: proportional to minority class frequency (per ADR target)
        alpha        = torch.tensor(
            np.clip(pos / y_adr.shape[0], 0.05, 0.95), dtype=torch.float32
        ).to(DEVICE)

        self.adr_criterion = AlphaFocalLoss(pos_weight, gamma=self.gamma, alpha=alpha)

        # Seriousness head: standard weighted BCE (last label column)
        y_ser = y_train[:, -1]
        ser_pos = y_ser.sum().clip(min=1)
        ser_pw  = torch.tensor(
            float(np.clip((len(y_ser) - ser_pos) / ser_pos, 1.0, 20.0)),
            dtype=torch.float32
        ).to(DEVICE)
        self.ser_criterion = nn.BCEWithLogitsLoss(pos_weight=ser_pw)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=5, verbose=False
        )

        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [], "val_auprc": [], "val_auroc": []
        }
        self.best_val_auprc = 0.0
        self.best_state: Optional[Dict] = None

    # ── single epoch ─────────────────────────────────────────────────────────

    def _train_epoch(self, loader) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in loader:
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            # Move PyG batch if present
            if batch.get("drug_graph") is not None:
                batch["drug_graph"] = batch["drug_graph"].to(DEVICE)

            out = self.model(batch)

            adr_targets = batch["labels"][:, :-1]   # all but last = ADRs
            ser_target  = batch["labels"][:, -1]    # last = is_serious

            # Combined loss: weighted sum of ADR focal + seriousness BCE
            adr_loss = self.adr_criterion(out["adr_logits"], adr_targets)
            ser_loss = self.ser_criterion(out["serious_logit"], ser_target)
            loss = adr_loss + 0.3 * ser_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / max(len(loader), 1)

    # ── validation epoch ──────────────────────────────────────────────────────

    @torch.no_grad()
    def _val_epoch(self, loader) -> Tuple[float, float, float]:
        self.model.eval()
        total_loss = 0.0
        all_probs, all_labels = [], []

        for batch in loader:
            batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            if batch.get("drug_graph") is not None:
                batch["drug_graph"] = batch["drug_graph"].to(DEVICE)

            out = self.model(batch)
            adr_targets = batch["labels"][:, :-1]
            ser_target  = batch["labels"][:, -1]

            adr_loss = self.adr_criterion(out["adr_logits"], adr_targets)
            ser_loss = self.ser_criterion(out["serious_logit"], ser_target)
            total_loss += (adr_loss + 0.3 * ser_loss).item()

            # Concatenate ADR probs + seriousness for metric computation
            adr_prob  = torch.sigmoid(out["adr_logits"])
            ser_prob  = torch.sigmoid(out["serious_logit"]).unsqueeze(-1)
            probs     = torch.cat([adr_prob, ser_prob], dim=-1)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(batch["labels"].cpu().numpy())

        val_loss = total_loss / max(len(loader), 1)
        y_prob   = np.vstack(all_probs)
        y_true   = np.vstack(all_labels)

        auprcs, aurocs = [], []
        for i in range(y_true.shape[1]):
            yt, yp = y_true[:, i], y_prob[:, i]
            if yt.sum() > 0 and (1 - yt).sum() > 0:
                auprcs.append(average_precision_score(yt, yp))
                aurocs.append(roc_auc_score(yt, yp))

        return val_loss, np.mean(auprcs) if auprcs else 0.0, np.mean(aurocs) if aurocs else 0.0

    # ── main fit loop ─────────────────────────────────────────────────────────

    def fit(self) -> MultiModalLateFusionNet:
        """
        Full training loop with early stopping.
        Returns the model loaded with the best validation weights.
        """
        train_loader = make_dataloader(
            self.train_ds, batch_size=self.batch_size,
            shuffle=True, num_workers=self.num_workers
        )
        val_loader = make_dataloader(
            self.val_ds, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers
        )

        n_params = self.model.count_parameters()
        print(f"\n{'='*68}")
        print(f"  ADR Training Engine  |  device={DEVICE}  |  params={n_params:,}")
        print(f"  Epochs={self.epochs}  batch={self.batch_size}  lr={self.lr}")
        print(f"{'='*68}")
        print(f"  {'Epoch':>5}  {'TrainLoss':>10}  {'ValLoss':>9}  "
              f"{'ValAUPRC':>9}  {'ValAUROC':>9}  {'LR':>8}")

        wait = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_loss, val_auprc, val_auroc = self._val_epoch(val_loader)
            lr_now = self.optimizer.param_groups[0]["lr"]

            self.scheduler.step(val_auprc)
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_auprc"].append(val_auprc)
            self.history["val_auroc"].append(val_auroc)

            if epoch % 5 == 0 or epoch == 1:
                print(f"  {epoch:5d}  {train_loss:10.4f}  {val_loss:9.4f}  "
                      f"{val_auprc:9.4f}  {val_auroc:9.4f}  {lr_now:8.6f}")

            if val_auprc > self.best_val_auprc:
                self.best_val_auprc = val_auprc
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                wait = 0
                self._save_checkpoint(epoch, val_auprc)
            else:
                wait += 1
                if wait >= self.patience:
                    print(f"\n  Early stopping at epoch {epoch} "
                          f"(best val AUPRC={self.best_val_auprc:.4f})")
                    break

        if self.best_state:
            self.model.load_state_dict(self.best_state)

        self.model.to(DEVICE)
        self._save_training_curve()
        print(f"\n[OK] Training complete  |  best_val_AUPRC={self.best_val_auprc:.4f}\n")
        return self.model

    def _save_checkpoint(self, epoch: int, val_auprc: float):
        path = os.path.join(self.output_dir, "best_model.pt")
        torch.save({
            "epoch": epoch,
            "val_auprc": val_auprc,
            "model_state": {k: v.cpu() for k, v in self.model.state_dict().items()},
            "cfg": self.cfg,
        }, path)

    def _save_training_curve(self):
        if not PLT_AVAILABLE:
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(self.history["train_loss"]) + 1)

        axes[0].plot(epochs, self.history["train_loss"], label="Train Loss")
        axes[0].plot(epochs, self.history["val_loss"],   label="Val Loss")
        axes[0].set_title("Loss Curves")
        axes[0].legend()

        axes[1].plot(epochs, self.history["val_auprc"], label="Val AUPRC", color="green")
        axes[1].plot(epochs, self.history["val_auroc"], label="Val AUROC", color="blue")
        axes[1].set_title("Validation Metrics")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "training_curves.png"), dpi=120)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# 2.  INFERENCE UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_inference(
    model: MultiModalLateFusionNet,
    dataset: MultiModalADRDataset,
    batch_size: int = 256,
    num_workers: int = 0,
    mc_samples: int = 0,   # 0 = deterministic, >0 = MC Dropout
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run full-dataset inference.

    Returns
    ───────
    adr_probs  : [N, n_adr_targets]
    adr_stds   : [N, n_adr_targets]  (zeros if mc_samples=0)
    ser_probs  : [N]
    y_true     : [N, n_targets]
    """
    loader = make_dataloader(dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    model.eval()

    all_adr_probs, all_adr_stds, all_ser_probs, all_labels = [], [], [], []

    for batch in loader:
        batch_d = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                   for k, v in batch.items()}
        if batch_d.get("drug_graph") is not None:
            batch_d["drug_graph"] = batch_d["drug_graph"].to(DEVICE)

        if mc_samples > 0:
            adr_mean, adr_std, ser_mean, _ = model.mc_dropout_predict(
                batch_d, n_samples=mc_samples
            )
        else:
            out     = model(batch_d)
            adr_mean = torch.sigmoid(out["adr_logits"]).cpu().numpy()
            adr_std  = np.zeros_like(adr_mean)
            ser_mean = torch.sigmoid(out["serious_logit"]).cpu().numpy()

        all_adr_probs.append(adr_mean)
        all_adr_stds.append(adr_std)
        all_ser_probs.append(ser_mean)
        all_labels.append(batch["labels"].numpy())

    return (
        np.vstack(all_adr_probs),
        np.vstack(all_adr_stds),
        np.concatenate(all_ser_probs),
        np.vstack(all_labels),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 3.  THRESHOLD CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════

def calibrate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_names: List[str],
) -> np.ndarray:
    """
    Per-target F1-maximising threshold calibration on the validation set.

    Returns a threshold array of shape [n_targets], clipped to [0.05, 0.80].
    """
    n = y_true.shape[1]
    thresholds = np.full(n, 0.5, dtype=np.float32)

    print("\n── Threshold Calibration (F1-maximisation) ──────────────────")
    for i in range(n):
        yt, yp = y_true[:, i], y_prob[:, i]
        if yt.sum() < 2 or (1 - yt).sum() < 2:
            continue
        prec, rec, thr = precision_recall_curve(yt, yp)
        denom = prec[:-1] + rec[:-1]
        f1s   = np.where(denom > 0, 2 * prec[:-1] * rec[:-1] / denom, 0.0)
        if len(thr) > 0:
            thresholds[i] = float(np.clip(thr[np.argmax(f1s)], 0.05, 0.80))

    print(f"  Mean threshold: {thresholds.mean():.3f}  "
          f"(range {thresholds.min():.3f}–{thresholds.max():.3f})")
    return thresholds


# ══════════════════════════════════════════════════════════════════════════════
# 4.  EVALUATION SUITE
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_predictions(
    y_true: np.ndarray,
    adr_probs: np.ndarray,
    ser_probs: np.ndarray,
    target_names: List[str],
    thresholds: np.ndarray,
    model_name: str = "MultiModal Late Fusion",
) -> pd.DataFrame:
    """
    Compute per-target metrics and print a summary table.

    PASS criterion (dual condition):
      • AUPRC lift ≥ 10 pp over prevalence baseline
      • AUROC ≥ 0.65

    Returns a DataFrame with one row per ADR target.
    """
    # Combine ADR probs with seriousness for unified evaluation
    all_probs = np.hstack([adr_probs, ser_probs[:, np.newaxis]])
    n = all_probs.shape[1]

    results = []
    for i in range(n):
        yt, yp = y_true[:, i], all_probs[:, i]
        if yt.sum() < 1 or (1 - yt).sum() < 1:
            continue

        prevalence   = float(yt.mean())
        auroc        = roc_auc_score(yt, yp)
        auprc        = average_precision_score(yt, yp)
        auprc_lift   = auprc - prevalence
        status       = "PASS" if (auprc_lift >= 0.10 and auroc >= 0.65) else "FAIL"

        thresh = float(thresholds[i]) if i < len(thresholds) else 0.5
        pred   = (yp >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()

        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        ppv  = tp / max(tp + fp, 1)
        npv  = tn / max(tn + fn, 1)
        f1   = f1_score(yt, pred, zero_division=0)
        mcc  = matthews_corrcoef(yt, pred)
        brier= brier_score_loss(yt, yp)

        results.append({
            "Target":      target_names[i] if i < len(target_names) else f"Target_{i}",
            "Prevalence":  prevalence,
            "AUROC":       auroc,
            "AUPRC":       auprc,
            "AUPRC_Lift":  auprc_lift,
            "F1":          f1,
            "Sensitivity": sens,
            "Specificity": spec,
            "PPV":         ppv,
            "NPV":         npv,
            "MCC":         mcc,
            "Brier":       brier,
            "Threshold":   thresh,
            "Status":      status,
        })

    df = pd.DataFrame(results)

    print(f"\n{'='*80}")
    print(f"  {model_name} — Test Set Evaluation")
    print(f"{'='*80}")

    summary_cols = ["Prevalence", "AUPRC", "AUPRC_Lift", "AUROC", "F1", "Sensitivity", "Specificity"]
    if not df.empty and "Status" in df.columns:
        print(df.groupby("Status")[summary_cols].mean().round(4).to_string())

    print("\n  Macro-Averages:")
    for col in summary_cols:
        if col in df.columns:
            print(f"    {col:16s}: {df[col].mean():.4f}  ±  {df[col].std():.4f}")

    n_pass = (df["Status"] == "PASS").sum() if "Status" in df.columns else 0
    print(f"\n  Targets PASS: {n_pass}/{len(df)}")
    print(f"{'='*80}\n")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 5.  SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════

def compute_shap_on_fused(
    model: MultiModalLateFusionNet,
    dataset: MultiModalADRDataset,
    target_names: List[str],
    n_background: int = 100,
    n_explain: int = 200,
    output_dir: str = "adr_output",
) -> Optional[np.ndarray]:
    """
    Use SHAP KernelExplainer on the fused embedding → ADR logit mapping.

    Because the GNN makes the full model non-trivially non-tabular, we extract
    the fused representation from the Cross-Modal Attention layer and treat it
    as the SHAP input.  SHAP importance is then at the level of the fused
    feature dimensions.

    Returns shap_values array of shape [n_explain, fused_dim] for the first ADR target.
    """
    if not SHAP_AVAILABLE:
        print("⚠ SHAP not installed (pip install shap).  Skipping.")
        return None

    os.makedirs(output_dir, exist_ok=True)
    print("  Computing SHAP on fused representation …")

    loader = make_dataloader(dataset, batch_size=512, shuffle=False)
    model.eval()

    # Collect fused embeddings
    all_fused, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch_d = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                       for k, v in batch.items()}
            if batch_d.get("drug_graph") is not None:
                batch_d["drug_graph"] = batch_d["drug_graph"].to(DEVICE)
            out = model(batch_d)
            all_fused.append(out["fused"].cpu().numpy())
            all_labels.append(batch["labels"].numpy())

    fused_all = np.vstack(all_fused)   # [N, fused_dim]
    labels_all = np.vstack(all_labels)  # [N, n_targets]

    rng = np.random.default_rng(42)
    bg_idx  = rng.choice(len(fused_all), size=min(n_background, len(fused_all)), replace=False)
    exp_idx = rng.choice(len(fused_all), size=min(n_explain,    len(fused_all)), replace=False)

    background  = fused_all[bg_idx]
    X_explain   = fused_all[exp_idx]

    # Classifier: fused → ADR logit for target 0
    adr_head = model.adr_head

    def predict_fn(fused_np: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(fused_np.astype(np.float32)).to(DEVICE)
        with torch.no_grad():
            return torch.sigmoid(adr_head(t)).cpu().numpy()

    explainer   = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(X_explain, nsamples=100, silent=True)

    if PLT_AVAILABLE and isinstance(shap_values, list) and len(shap_values) > 0:
        # Plot for first ADR target
        sv = shap_values[0] if isinstance(shap_values[0], np.ndarray) else shap_values
        plt.figure(figsize=(10, 5))
        plt.title(f"SHAP — Fused Embedding → {target_names[0]}")
        mean_abs = np.abs(sv).mean(axis=0)
        top_k = np.argsort(mean_abs)[-15:][::-1]
        plt.barh(
            [f"fused_{i}" for i in top_k],
            mean_abs[top_k],
            color="steelblue"
        )
        plt.xlabel("|Mean SHAP|")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "shap_fused_embedding.png"), dpi=120)
        plt.close()
        print(f"  [OK] SHAP plot saved → {output_dir}/shap_fused_embedding.png")

    return shap_values


# ══════════════════════════════════════════════════════════════════════════════
# 6.  CLINICAL REPORT
# ══════════════════════════════════════════════════════════════════════════════

def generate_clinical_report(
    patient_features: Dict,
    drug_name: str,
    adr_probabilities: Dict[str, float],
    seriousness_prob: float,
    thresholds: Dict[str, float],
    adr_uncertainties: Optional[Dict[str, float]] = None,
    output_dir: str = "adr_output",
) -> str:
    """
    Generate a structured plain-text clinical ADR risk report and save to disk.

    Parameters
    ──────────
    patient_features   : dict of {feature_name: value}
    drug_name          : string drug label
    adr_probabilities  : {adr_name: predicted_probability}
    seriousness_prob   : probability of a serious outcome
    thresholds         : {adr_name: calibrated_threshold}
    adr_uncertainties  : optional MC Dropout std per ADR
    output_dir         : where to save the .txt report
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    flagged_adrs, max_prob = [], 0.0
    processed = []

    for adr_name, prob in adr_probabilities.items():
        t = thresholds.get(adr_name, 0.5)
        if   prob >= 2 * t and prob >= 0.30: level = "HIGH"
        elif prob >= t:                       level = "MOD"
        elif prob >= 0.5 * t:                level = "LOW"
        else:                                 level = "MIN"
        if level in ("HIGH", "MOD"):
            flagged_adrs.append(adr_name)
        if prob > max_prob:
            max_prob = prob
        uncert = (adr_uncertainties or {}).get(adr_name, 0.0)
        processed.append((adr_name, prob, uncert, level, t))

    n_flags    = len(flagged_adrs)
    risk_score = int(min(100, (n_flags * 10) + (max_prob * 100 * 0.3)))
    risk_level = "LOW" if risk_score < 30 else ("MODERATE" if risk_score < 60 else "HIGH")
    sorted_adrs = sorted(processed, key=lambda x: -x[1])

    lines = []
    lines += ["PRECISION PHARMACOVIGILANCE - CLINICAL ADR RISK REPORT",
              "----------------------------------------------------------------------",
              f"Generated : {timestamp}",
              f"Drug      : {drug_name}",
              ""]

    lines.append("PATIENT PROFILE")
    lines.append("----------------------------------------------------------------------")
    for k, v in patient_features.items():
        lines.append(f"  {k:32s}: {v}")

    lines += ["",
              "OVERALL ADR RISK ASSESSMENT",
              "----------------------------------------------------------------------",
              f"  Risk Score : {risk_score}/100  ({risk_level} RISK)",
              f"  Active Flags        : {n_flags} adverse reactions breach threshold",
              f"  Seriousness Prob    : {seriousness_prob*100:.1f}%",
              "",
              "PREDICTED ADVERSE DRUG REACTIONS",
              "----------------------------------------------------------------------",
              f"  {'ADR':40s} {'Probability':>16s}  {'Risk':>5s}  {'Thresh'}",
              f"  {'-'*70}"]

    for adr_name, prob, uncert, level, t in sorted_adrs[:15]:
        if level == "MIN":
            continue
        ps  = f"{prob*100:5.1f}% ±{uncert*100:4.1f}%" if uncert > 0 else f"{prob*100:5.1f}%"
        lines.append(f"  {adr_name:40s} {ps:>16s}  {level:>5s}  [{t*100:.1f}%]")

    lines += ["",
              "CLINICAL RECOMMENDATIONS",
              "----------------------------------------------------------------------"]
    if risk_level == "HIGH":
        lines += ["  HIGH RISK - Consider alternative therapy or enhanced monitoring",
                  "  * Implement close clinical monitoring for flagged ADRs",
                  "  * Consider dose adjustment or pharmacogenomic testing"]
    elif risk_level == "MODERATE":
        lines += ["  MODERATE RISK - Standard monitoring with awareness",
                  "  * Monitor for predicted ADRs during treatment",
                  "  * Review patient metabolic and lifestyle risk factors"]
    else:
        lines += ["  LOW RISK - Standard of care appropriate",
                  "  * Routine monitoring sufficient"]

    if seriousness_prob >= 0.5:
        lines += ["",
                  "  ELEVATED SERIOUSNESS RISK:",
                  "    Predicted likelihood of serious outcome is highly elevated.",
                  "    (hospitalisation, life-threatening event, disability, or fatality)"]

    lines += ["",
              "DISCLAIMER",
              "----------------------------------------------------------------------",
              "  This report is generated by an AI system and is intended to",
              "  supplement, not replace, clinical judgment. All predictions are",
              "  probabilistic and based on population-level FAERS/NHANES data."]

    report_text = "\n".join(lines)

    safe  = re.sub(r'[\\/:*?"<>|]', "_", drug_name).replace(" ", "_")
    safe  = re.sub(r"_+", "_", safe).strip("_")
    fname = f"report_{safe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as f:
        f.write(report_text)

    return report_text


# ══════════════════════════════════════════════════════════════════════════════
# 7.  MODEL PERSISTENCE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def save_model_artefacts(
    model: MultiModalLateFusionNet,
    thresholds: np.ndarray,
    target_names: List[str],
    cfg: Dict,
    output_dir: str = "adr_output",
):
    """Save model weights, thresholds, and configuration to disk."""
    os.makedirs(output_dir, exist_ok=True)
    torch.save({
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "cfg": cfg,
    }, os.path.join(output_dir, "multimodal_adr_model.pt"))

    np.save(os.path.join(output_dir, "thresholds.npy"), thresholds)

    with open(os.path.join(output_dir, "target_names.json"), "w") as f:
        json.dump(target_names, f, indent=2)

    print(f"[OK] Artefacts saved → {output_dir}/")


def load_model_artefacts(
    output_dir: str,
    model_cls = MultiModalLateFusionNet,
) -> Tuple[MultiModalLateFusionNet, np.ndarray, List[str], Dict]:
    """Load model weights, thresholds, and configuration from disk."""
    checkpoint = torch.load(
        os.path.join(output_dir, "multimodal_adr_model.pt"),
        map_location=DEVICE,
        weights_only=False,
    )
    cfg = checkpoint["cfg"]

    with open(os.path.join(output_dir, "target_names.json")) as f:
        target_names = json.load(f)

    model = model_cls(**cfg["model_kwargs"]).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    thresholds = np.load(os.path.join(output_dir, "thresholds.npy"))
    return model, thresholds, target_names, cfg