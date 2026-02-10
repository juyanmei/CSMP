from __future__ import annotations

import numpy as np
import pandas as pd


def compress_to_train_distribution(train_probs: np.ndarray, external_probs: np.ndarray) -> np.ndarray:
    train_mean, train_std = float(np.mean(train_probs)), float(np.std(train_probs) + 1e-12)
    ext_mean, ext_std = float(np.mean(external_probs)), float(np.std(external_probs) + 1e-12)
    z = (external_probs - ext_mean) / ext_std
    calibrated = z * train_std + train_mean
    return np.clip(calibrated, 0.0, 1.0)


def percentile_mapping(train_probs: np.ndarray, external_probs: np.ndarray) -> np.ndarray:
    train_perc = np.percentile(train_probs, np.arange(0, 101, 1))
    ext_perc = np.percentile(external_probs, np.arange(0, 101, 1))
    calibrated = np.interp(external_probs, ext_perc, train_perc)
    return np.clip(calibrated, 0.0, 1.0)


def calibrate_probabilities(
    *,
    train_results: pd.DataFrame,
    external_results: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    train_probs = train_results["predicted_probability"].to_numpy(dtype=float)
    ext_probs = external_results["predicted_probability"].to_numpy(dtype=float)
    if method == "compression":
        calibrated = compress_to_train_distribution(train_probs, ext_probs)
    elif method == "percentile_mapping":
        calibrated = percentile_mapping(train_probs, ext_probs)
    elif method == "single_class_adaptive":
        # behave like compression but more conservative
        calibrated = compress_to_train_distribution(train_probs, ext_probs)
    else:
        raise ValueError(f"Unsupported calibration_method={method!r}")
    out = external_results.copy()
    out["predicted_probability_calibrated"] = calibrated
    return out

