from __future__ import annotations

import argparse
import json
import os
import pickle
import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score

from .data import filter_profile, load_profile_and_metadata, make_cv_loaders, make_loader
from .metrics import add_smhi, optimal_threshold_by_youden
from .models import create_cnn_model
from .plots import plot_auc_boxplot, plot_roc, plot_violin


def _set_seed(seed: int = 1234) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def train_one_fold(
    *,
    model: nn.Module,
    train_loader,
    val_loader,
    device,
    n_epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float, float, dict]:
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=2)

    best_val = float("inf")
    best_state = None
    waited = 0
    for _epoch in range(n_epochs):
        model.train()
        for xb, yb, _idx in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb, _idx in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                val_loss += float(criterion(logits, yb).item())
        val_loss /= max(1, len(val_loader))
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    def _predict(loader):
        probs = []
        labels = []
        indices = []
        model.eval()
        with torch.no_grad():
            for xb, yb, idx in loader:
                xb = xb.to(device)
                logits = model(xb)
                p = torch.sigmoid(logits).cpu().numpy().reshape(-1)
                probs.extend(p.tolist())
                labels.extend(yb.cpu().numpy().reshape(-1).tolist())
                indices.extend(idx.cpu().numpy().reshape(-1).tolist())
        return np.asarray(labels, dtype=int), np.asarray(probs, dtype=float), np.asarray(indices, dtype=int)

    y_tr, p_tr, idx_tr = _predict(train_loader)
    y_va, p_va, idx_va = _predict(val_loader)

    th = optimal_threshold_by_youden(y_va, p_va) if len(np.unique(y_va)) >= 2 else 0.5
    train_auc = float(roc_auc_score(y_tr, p_tr)) if len(np.unique(y_tr)) >= 2 else float("nan")
    val_auc = float(roc_auc_score(y_va, p_va)) if len(np.unique(y_va)) >= 2 else float("nan")

    train_ids = train_loader.dataset.indices  # type: ignore[attr-defined]
    val_ids = val_loader.dataset.indices  # type: ignore[attr-defined]
    df_tr = pd.DataFrame({"seq.id": train_ids[idx_tr], "true_label": y_tr, "predicted_probability": p_tr})
    df_va = pd.DataFrame({"seq.id": val_ids[idx_va], "true_label": y_va, "predicted_probability": p_va})
    return df_tr, df_va, th, train_auc, val_auc, best_state or {}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("SMHI CNN training (repo version)")
    p.add_argument("--prof_path", required=True)
    p.add_argument("--meta_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target", default="SMHI_demo")
    p.add_argument("--n_folds", type=int, default=10)
    p.add_argument("--num_epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--min_abundance", type=float, default=1e-4)
    p.add_argument("--min_prevalence", type=float, default=0.1)
    p.add_argument("--top_species", type=int, default=100)
    p.add_argument("--feature_path", default=None)
    p.add_argument("--sortFeature", default="abundance", choices=["none", "abundance", "name"])
    p.add_argument("--balance_samples", default="True", choices=["True", "False"])
    p.add_argument("--use_mask", action="store_true")
    p.add_argument("--model_type", default="bn_enhanced", choices=["standard", "bn_enhanced"])
    p.add_argument("--bn_momentum", type=float, default=0.1)
    p.add_argument("--bn_eps", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--no_plots", action="store_true")
    args = p.parse_args(argv)

    _set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    profile_raw, y = load_profile_and_metadata(args.prof_path, args.meta_path)
    fr = filter_profile(
        profile_raw,
        min_abundance=args.min_abundance,
        min_prevalence=args.min_prevalence,
        top_species=args.top_species,
        sort_feature=args.sortFeature,
        feature_path=args.feature_path,
        add_mask=args.use_mask,
    )
    profile = fr.profile_filtered

    model_dir = os.path.join(args.output_dir, args.target, "model")
    os.makedirs(model_dir, exist_ok=True)
    profile.to_csv(os.path.join(model_dir, "profile_filtered.csv"), index=True)
    with open(os.path.join(model_dir, "profile_filtered_scaler.pkl"), "wb") as f:
        pickle.dump(fr.scaler, f)

    train_loaders, val_loaders = make_cv_loaders(
        profile,
        y,
        n_folds=args.n_folds,
        batch_size=args.batch_size,
        balance_samples=(args.balance_samples.lower() == "true"),
    )

    all_tr = []
    all_va = []
    thresholds = []
    train_aucs = []
    val_aucs = []

    for fold in range(args.n_folds):
        model = create_cnn_model(
            model_type=args.model_type,
            input_dim=profile.shape[1],
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            bn_momentum=args.bn_momentum,
            bn_eps=args.bn_eps,
        ).to(device)
        df_tr, df_va, th, auc_tr, auc_va, best_state = train_one_fold(
            model=model,
            train_loader=train_loaders[fold],
            val_loader=val_loaders[fold],
            device=device,
            n_epochs=args.num_epochs,
            patience=args.patience,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        df_tr["fold"] = fold
        df_va["fold"] = fold
        df_tr["optimal_threshold"] = th
        df_va["optimal_threshold"] = th
        all_tr.append(df_tr)
        all_va.append(df_va)
        thresholds.append({"fold": fold, "optimal_threshold": th})
        train_aucs.append(auc_tr)
        val_aucs.append(auc_va)
        torch.save(model.state_dict(), os.path.join(model_dir, f"CNN_best_model_{fold}.pt"))

    tr_all = pd.concat(all_tr, ignore_index=True)
    va_all = pd.concat(all_va, ignore_index=True)
    th_df = pd.DataFrame(thresholds)
    tr_all.to_csv(os.path.join(model_dir, "Train_predictions_all.csv"), index=False)
    va_all.to_csv(os.path.join(model_dir, "Val_predictions_all.csv"), index=False)
    th_df.to_csv(os.path.join(model_dir, "optimal_thresholds.csv"), index=False)

    # mean by sample
    tr_mean = tr_all.groupby("seq.id").agg({"predicted_probability": "mean", "true_label": "first"}).reset_index()
    va_mean = va_all.groupby("seq.id").agg({"predicted_probability": "mean", "true_label": "first"}).reset_index()
    mean_th = float(th_df["optimal_threshold"].mean()) if len(th_df) else 0.5
    tr_mean = add_smhi(tr_mean, mean_th)
    va_mean = add_smhi(va_mean, mean_th)
    tr_mean.to_csv(os.path.join(model_dir, "Train_predictions_mean.csv"), index=False)
    va_mean.to_csv(os.path.join(model_dir, "Val_predictions_mean.csv"), index=False)

    if not args.no_plots:
        plot_auc_boxplot(train_aucs, val_aucs, os.path.join(model_dir, "auc_boxplot.pdf"))
        plot_roc(tr_mean["true_label"].to_numpy(), tr_mean["predicted_probability"].to_numpy(), os.path.join(model_dir, "train_roc.pdf"), "Train ROC")
        plot_roc(va_mean["true_label"].to_numpy(), va_mean["predicted_probability"].to_numpy(), os.path.join(model_dir, "val_roc.pdf"), "Val ROC")
        plot_violin(tr_mean, "true_label", "predicted_probability", os.path.join(model_dir, "Train_probability_violin.pdf"), "Train probability")
        plot_violin(va_mean, "true_label", "predicted_probability", os.path.join(model_dir, "Val_probability_violin.pdf"), "Val probability")
        plot_violin(tr_mean, "true_label", "SMHI", os.path.join(model_dir, "Train_SMHI_violin.pdf"), "Train SMHI")
        plot_violin(va_mean, "true_label", "SMHI", os.path.join(model_dir, "Val_SMHI_violin.pdf"), "Val SMHI")

    # avoid leaking absolute local paths (e.g. /Users/...)
    home_dir = os.path.expanduser("~")

    def _sanitize_path(p: str) -> str:
        try:
            # make path relative to home directory when possible
            rel = os.path.relpath(p, start=home_dir)
            return rel if not rel.startswith("..") else p
        except Exception:
            return p

    params = {
        "model_parameters": {
            "target": args.target,
            "batch_size": args.batch_size,
            "epochs": args.num_epochs,
            "n_folds": args.n_folds,
            "patience": args.patience,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "model_type": args.model_type,
            "bn_momentum": args.bn_momentum,
            "bn_eps": args.bn_eps,
            "dropout": args.dropout,
            "hidden_dim": args.hidden_dim,
        },
        "filtering_parameters": {
            "min_abundance": args.min_abundance,
            "min_prevalence": args.min_prevalence,
            "top_species": args.top_species,
            "sort_feature": args.sortFeature,
            "filtering_method": fr.filtering_method,
            "use_mask": bool(args.use_mask),
        },
        "input_paths": {
            "profile": _sanitize_path(args.prof_path),
            "metadata": _sanitize_path(args.meta_path),
        },
        "output_paths": {
            "model_dir": _sanitize_path(model_dir),
        },
        "results": {"train_auc_mean": float(np.nanmean(train_aucs)), "val_auc_mean": float(np.nanmean(val_aucs))},
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(model_dir, "parameters.json"), "w") as f:
        json.dump(params, f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

