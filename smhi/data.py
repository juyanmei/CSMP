from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.utils import resample
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_profile_and_metadata(profile_path: str, metadata_path: str) -> tuple[pd.DataFrame, pd.Series]:
    profile = pd.read_csv(profile_path, index_col=0)
    meta = pd.read_csv(metadata_path, index_col=0)
    if "disease.type" not in meta.columns:
        raise ValueError("'disease.type' column not found in metadata")
    meta = meta[["disease.type"]]
    meta = meta[meta["disease.type"].notna()]
    common = profile.index.intersection(meta.index)
    if len(common) == 0:
        raise ValueError("No common samples found between profile and metadata")
    profile = profile.loc[common]
    y = meta.loc[common, "disease.type"].apply(lambda x: 0 if x in ["HC"] else 1).astype(int)
    return profile, y


@dataclass
class FilterResult:
    profile_filtered: pd.DataFrame
    scaler: RobustScaler | None
    filtering_method: str


def _log_and_scale(df: pd.DataFrame) -> tuple[pd.DataFrame, RobustScaler]:
    logged = np.log(df + 1e-6).astype("float64")
    scaler = RobustScaler()
    scaled = pd.DataFrame(scaler.fit_transform(logged), index=df.index, columns=df.columns)
    return scaled, scaler


def filter_profile(
    profile: pd.DataFrame,
    *,
    min_abundance: float,
    min_prevalence: float,
    top_species: int | None,
    sort_feature: str,
    feature_path: str | None,
    add_mask: bool,
) -> FilterResult:
    if feature_path is not None:
        feature_df = pd.read_csv(feature_path)
        if "feature_name" in feature_df.columns:
            feature_list = feature_df["feature_name"].tolist()
        elif len(feature_df.columns) > 1:
            feature_list = feature_df.columns.tolist()
        else:
            feature_list = feature_df.iloc[:, 0].tolist()
        existing = [f for f in feature_list if f in profile.columns]
        missing = [f for f in feature_list if f not in profile.columns]
        if not existing:
            raise ValueError("No features from feature_path exist in profile columns")
        filtered = profile[existing].copy()
        for f in missing:
            filtered[f] = 0.0
        filtered = filtered[feature_list]
        method = "feature_path"
    else:
        mean_abundance = profile.mean(axis=0)
        prevalence = (profile > 0).mean(axis=0)
        valid = (mean_abundance > min_abundance) & (prevalence > min_prevalence)
        selected = profile.columns[valid]
        if top_species is not None and top_species > 0:
            top = mean_abundance[selected].sort_values(ascending=False).head(top_species).index
            selected = top
        filtered = profile[selected].copy()
        method = "enhanced"

    if sort_feature == "abundance":
        filtered = filtered[filtered.mean(axis=0).sort_values(ascending=False).index]
    elif sort_feature == "name":
        filtered = filtered[sorted(filtered.columns)]
    elif sort_feature != "none":
        raise ValueError("sortFeature must be one of: none, abundance, name")

    scaled, scaler = _log_and_scale(filtered)

    if add_mask:
        original_cols = set(profile.columns)
        mask_df = pd.DataFrame({f"{c}_mask": (0.0 if c in original_cols else 1.0) for c in scaled.columns}, index=scaled.index)
        scaled = pd.concat([scaled, mask_df], axis=1)

    return FilterResult(profile_filtered=scaled, scaler=scaler, filtering_method=method)


def make_loader(profile: pd.DataFrame, y: pd.Series, *, batch_size: int, shuffle: bool) -> DataLoader:
    X = torch.tensor(profile.values, dtype=torch.float32)
    y_t = torch.tensor(y.values.reshape(-1, 1), dtype=torch.float32)
    idx = torch.tensor(np.arange(len(profile.index)), dtype=torch.long)
    ds = TensorDataset(X, y_t, idx)
    ds.indices = profile.index.values  # type: ignore[attr-defined]
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def balance_downsample(X: pd.DataFrame, y: pd.Series, *, random_state: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    counts = y.value_counts()
    if len(counts) < 2:
        return X, y
    majority = counts.idxmax()
    minority = counts.idxmin()
    X_maj = X[y == majority]
    y_maj = y[y == majority]
    X_min = X[y == minority]
    y_min = y[y == minority]
    X_maj_ds = resample(X_maj, replace=False, n_samples=len(X_min), random_state=random_state)
    y_maj_ds = y_maj.loc[X_maj_ds.index]
    X_bal = pd.concat([X_maj_ds, X_min], axis=0)
    y_bal = pd.concat([y_maj_ds, y_min], axis=0)
    # shuffle once, apply to both X and y
    shuffled_idx = X_bal.sample(frac=1.0, random_state=random_state).index
    return X_bal.loc[shuffled_idx], y_bal.loc[shuffled_idx]


def make_cv_loaders(
    profile: pd.DataFrame,
    y: pd.Series,
    *,
    n_folds: int,
    batch_size: int,
    balance_samples: bool,
) -> tuple[list[DataLoader], list[DataLoader]]:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    train_loaders: list[DataLoader] = []
    val_loaders: list[DataLoader] = []
    for train_idx, val_idx in skf.split(profile, y):
        X_train = profile.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_val = profile.iloc[val_idx]
        y_val = y.iloc[val_idx]
        if balance_samples:
            X_train, y_train = balance_downsample(X_train, y_train)
        train_loaders.append(make_loader(X_train, y_train, batch_size=batch_size, shuffle=True))
        val_loaders.append(make_loader(X_val, y_val, batch_size=batch_size, shuffle=False))
    return train_loaders, val_loaders

