from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def optimal_threshold_by_youden(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thresholds[int(np.argmax(j))])


def evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    out: dict[str, float] = {}
    if len(np.unique(y_true)) < 2:
        out["AUC"] = float("nan")
        out["Accuracy"] = float("nan")
        out["Balanced_Accuracy"] = float("nan")
        out["Specificity"] = float("nan")
        return out
    out["AUC"] = float(roc_auc_score(y_true, y_prob))
    out["Accuracy"] = float(accuracy_score(y_true, y_pred))
    out["Balanced_Accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    out["Specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return out


def add_smhi(df: pd.DataFrame, threshold: float, prob_col: str = "predicted_probability") -> pd.DataFrame:
    df = df.copy()
    df["SMHI"] = 0 - (df[prob_col].astype(float) - float(threshold))
    return df

