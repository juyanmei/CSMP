from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import torch

from .calibration import calibrate_probabilities
from .data import load_profile_and_metadata
from .metrics import add_smhi
from .models import create_cnn_model
from .plots import plot_roc, plot_violin


def _load_train_feature_list(feature_list_csv: str) -> list[str]:
    df = pd.read_csv(feature_list_csv, index_col=0)
    return df.columns.tolist()

def _load_training_hparams(model_dir: str) -> dict:
    """
    Load training hyperparameters from model_dir/parameters.json if present.
    Falls back to sensible defaults (bn_enhanced, hidden_dim=128, dropout=0.5).
    """
    params_path = os.path.join(model_dir, "parameters.json")
    if not os.path.exists(params_path):
        return {
            "model_type": "bn_enhanced",
            "hidden_dim": 128,
            "dropout": 0.5,
            "bn_momentum": 0.1,
            "bn_eps": 1e-5,
        }
    with open(params_path, "r") as f:
        params = json.load(f)
    mp = params.get("model_parameters", {}) or {}
    return {
        "model_type": mp.get("model_type", "bn_enhanced"),
        "hidden_dim": int(mp.get("hidden_dim", 128)),
        "dropout": float(mp.get("dropout", 0.5)),
        "bn_momentum": float(mp.get("bn_momentum", 0.1)),
        "bn_eps": float(mp.get("bn_eps", 1e-5)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("SMHI external evaluation (repo version)")
    p.add_argument("--prof_path", required=True)
    p.add_argument("--meta_path", required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--feature_list", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--target", default="External")
    p.add_argument("--n_folds", type=int, default=10)
    p.add_argument("--calibration_method", default=None, choices=[None, "compression", "percentile_mapping", "single_class_adaptive"])
    p.add_argument("--train_results", dest="train_results_path", default=None)
    p.add_argument("--use_mask", action="store_true")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # load external raw
    profile_raw, y = load_profile_and_metadata(args.prof_path, args.meta_path)
    profile_raw = np.log(profile_raw + 1e-6).astype("float64")

    train_features = _load_train_feature_list(args.feature_list)
    train_original = [f for f in train_features if not f.endswith("_mask")]
    train_mask_bases = [f[:-5] for f in train_features if f.endswith("_mask")]
    train_has_mask = len(train_mask_bases) > 0

    original_external_columns = set(profile_raw.columns)
    missing = sorted(set(train_original) - set(profile_raw.columns))
    extra = sorted(set(profile_raw.columns) - set(train_original))
    report = pd.DataFrame([{
        "dataset": args.target,
        "total_training_features": len(train_original),
        "total_external_features": int(profile_raw.shape[1]),
        "common_features": len(set(train_original) & set(profile_raw.columns)),
        "missing_features": len(missing),
        "extra_features": len(extra),
    }])
    report.to_csv(os.path.join(args.output_dir, f"{args.target}_feature_matching_report.csv"), index=False)
    pd.DataFrame({"missing_feature": missing, "feature_type": "missing" if missing else "none", "dataset": args.target}).to_csv(
        os.path.join(args.output_dir, f"{args.target}_missing_features.csv"), index=False
    )

    for f in missing:
        profile_raw[f] = 0.0
    profile_raw = profile_raw[train_original]

    scaler_path = os.path.join(os.path.dirname(args.feature_list), "profile_filtered_scaler.pkl")
    scaler = None
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
    if scaler is not None:
        profile_scaled = pd.DataFrame(scaler.transform(profile_raw), index=profile_raw.index, columns=profile_raw.columns)
    else:
        profile_scaled = profile_raw

    if args.use_mask and train_has_mask:
        mask_df = pd.DataFrame(
            {f"{base}_mask": (0.0 if base in original_external_columns else 1.0) for base in train_mask_bases},
            index=profile_scaled.index,
        )
        profile = pd.concat([profile_scaled, mask_df], axis=1)
    else:
        profile = profile_scaled

    # build loader
    X = torch.tensor(profile.values, dtype=torch.float32)
    y_t = torch.tensor(y.values.reshape(-1, 1), dtype=torch.float32)
    idx = torch.tensor(np.arange(len(profile.index)), dtype=torch.long)
    ds = torch.utils.data.TensorDataset(X, y_t, idx)
    ds.indices = profile.index.values  # type: ignore[attr-defined]
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    optimal_thresholds_path = os.path.join(args.model_dir, "optimal_thresholds.csv")
    if os.path.exists(optimal_thresholds_path):
        th_df = pd.read_csv(optimal_thresholds_path)
    else:
        th_df = pd.DataFrame({"fold": range(args.n_folds), "optimal_threshold": [0.5] * args.n_folds})

    hparams = _load_training_hparams(args.model_dir)

    all_rows = []
    for fold in range(args.n_folds):
        model_path = os.path.join(args.model_dir, f"CNN_best_model_{fold}.pt")
        state = torch.load(model_path, map_location=device)
        # infer type: bn_enhanced has fc_mid + bn_fc_mid
        inferred_type = "bn_enhanced" if ("fc_mid.weight" in state and "bn_fc_mid.weight" in state) else "standard"
        model_type = hparams["model_type"] if hparams.get("model_type") in ["standard", "bn_enhanced"] else inferred_type
        model = create_cnn_model(
            model_type=model_type,
            input_dim=profile.shape[1],
            hidden_dim=int(hparams.get("hidden_dim", 128)),
            dropout=float(hparams.get("dropout", 0.5)),
            bn_momentum=float(hparams.get("bn_momentum", 0.1)),
            bn_eps=float(hparams.get("bn_eps", 1e-5)),
        ).to(device)
        model.load_state_dict(state)
        model.eval()

        probs = []
        labels = []
        indices = []
        with torch.no_grad():
            for xb, yb, idxb in loader:
                xb = xb.to(device)
                logits = model(xb)
                p = torch.sigmoid(logits).cpu().numpy().reshape(-1)
                probs.extend(p.tolist())
                labels.extend(yb.cpu().numpy().reshape(-1).tolist())
                indices.extend(idxb.cpu().numpy().reshape(-1).tolist())

        fold_th = float(th_df.loc[th_df["fold"] == fold, "optimal_threshold"].iloc[0]) if "fold" in th_df.columns else 0.5
        seq_ids = ds.indices[np.asarray(indices, dtype=int)]  # type: ignore[attr-defined]
        df_fold = pd.DataFrame(
            {
                "seq.id": seq_ids,
                "predicted_probability": np.asarray(probs, dtype=float),
                "true_label": np.asarray(labels, dtype=int),
                "fold": fold,
                "optimal_threshold": fold_th,
            }
        )
        df_fold = add_smhi(df_fold, fold_th)
        all_rows.append(df_fold)

    all_df = pd.concat(all_rows, ignore_index=True)
    all_df.to_csv(os.path.join(args.output_dir, f"{args.target}_External_predictions_all.csv"), index=False)
    mean_df = all_df.groupby("seq.id").agg({"predicted_probability": "mean", "true_label": "first", "SMHI": "mean"}).reset_index()
    mean_df.to_csv(os.path.join(args.output_dir, f"{args.target}_External_predictions_mean.csv"), index=False)

    # plots
    plot_roc(mean_df["true_label"].to_numpy(), mean_df["predicted_probability"].to_numpy(), os.path.join(args.output_dir, f"{args.target}_External_roc.pdf"), "External ROC")
    plot_violin(mean_df, "true_label", "predicted_probability", os.path.join(args.output_dir, f"{args.target}_External_predicted_probability_violin.pdf"), "External probability")
    plot_violin(mean_df, "true_label", "SMHI", os.path.join(args.output_dir, f"{args.target}_External_SMHI_violin.pdf"), "External SMHI")

    # calibration (optional)
    if args.calibration_method is not None:
        if args.train_results_path is None:
            raise SystemExit("--train_results is required when --calibration_method is set")
        train_results = pd.read_csv(args.train_results_path)
        calibrated_rows = []
        for fold in range(args.n_folds):
            fold_ext = all_df[all_df["fold"] == fold].copy()
            fold_train = train_results[train_results["fold"] == fold].copy() if "fold" in train_results.columns else train_results.copy()
            cal = calibrate_probabilities(train_results=fold_train, external_results=fold_ext, method=args.calibration_method)
            fold_th = float(th_df.loc[th_df["fold"] == fold, "optimal_threshold"].iloc[0]) if "fold" in th_df.columns else 0.5
            cal["SMHI_calibrated"] = 0 - (cal["predicted_probability_calibrated"] - fold_th)
            calibrated_rows.append(cal)
        cal_all = pd.concat(calibrated_rows, ignore_index=True)
        cal_mean = cal_all.groupby("seq.id").agg({"predicted_probability_calibrated": "mean", "true_label": "first", "SMHI_calibrated": "mean"}).reset_index()
        cal_mean.to_csv(os.path.join(args.output_dir, f"{args.target}_External_predictions_mean_calibrated.csv"), index=False)
        plot_roc(cal_mean["true_label"].to_numpy(), cal_mean["predicted_probability_calibrated"].to_numpy(), os.path.join(args.output_dir, f"{args.target}_External_roc_calibrated.pdf"), "External ROC (calibrated)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

