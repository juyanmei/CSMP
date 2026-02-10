from __future__ import annotations

import os
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve


def plot_auc_boxplot(train_aucs: Sequence[float], val_aucs: Sequence[float], out_pdf: str) -> None:
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    df = pd.DataFrame({"Train": list(train_aucs), "Validation": list(val_aucs)})
    df.to_csv(out_pdf.replace(".pdf", "_data.csv"), index=False)
    plt.figure(figsize=(8, 6))
    plt.boxplot([df["Train"], df["Validation"]], labels=["Train", "Validation"], widths=0.5, patch_artist=True)
    plt.title("AUC Distribution Across Folds")
    plt.ylabel("AUC")
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=200, bbox_inches="tight")
    plt.close()


def plot_roc(y_true: np.ndarray, y_prob: np.ndarray, out_pdf: str, title: str = "ROC") -> None:
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()
    if len(np.unique(y_true)) < 2:
        # single-class: produce an empty informative plot
        plt.figure(figsize=(6, 5))
        plt.text(0.5, 0.5, "ROC unavailable (single class)", ha="center", va="center")
        plt.axis("off")
        plt.savefig(out_pdf, dpi=200, bbox_inches="tight")
        plt.close()
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f"AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=200, bbox_inches="tight")
    plt.close()


def plot_violin(df: pd.DataFrame, x: str, y: str, out_pdf: str, title: str) -> None:
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    plt.figure(figsize=(7, 5))
    sns.violinplot(data=df, x=x, y=y)
    sns.stripplot(data=df, x=x, y=y, color="black", size=3, alpha=0.3)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=200, bbox_inches="tight")
    plt.close()

