from __future__ import annotations

import torch
import torch.nn as nn


class CNNClassifier(nn.Module):
    """3-block Conv1D + BN + ReLU + MaxPool, then FC."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.5):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)

        conv_out = max(1, input_dim // 8)
        self.fc1 = nn.Linear(128 * conv_out, hidden_dim)
        self.bn_fc1 = nn.BatchNorm1d(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.drop(self.relu(self.bn_fc1(self.fc1(x))))
        return self.fc2(x)


class CNNClassifierBN(nn.Module):
    """Same as CNNClassifier, but with extra FC and tunable BN params."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        bn_momentum: float = 0.1,
        bn_eps: float = 1e-5,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32, momentum=bn_momentum, eps=bn_eps)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64, momentum=bn_momentum, eps=bn_eps)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128, momentum=bn_momentum, eps=bn_eps)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.drop_conv = nn.Dropout(dropout * 0.5)

        conv_out = max(1, input_dim // 8)
        self.fc1 = nn.Linear(128 * conv_out, hidden_dim)
        self.bn_fc1 = nn.BatchNorm1d(hidden_dim, momentum=bn_momentum, eps=bn_eps)
        self.drop_fc1 = nn.Dropout(dropout)
        self.fc_mid = nn.Linear(hidden_dim, max(1, hidden_dim // 2))
        self.bn_fc_mid = nn.BatchNorm1d(max(1, hidden_dim // 2), momentum=bn_momentum, eps=bn_eps)
        self.drop_mid = nn.Dropout(dropout * 0.7)
        self.fc2 = nn.Linear(max(1, hidden_dim // 2), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.pool(self.drop_conv(self.relu(self.bn1(self.conv1(x)))))
        x = self.pool(self.drop_conv(self.relu(self.bn2(self.conv2(x)))))
        x = self.pool(self.drop_conv(self.relu(self.bn3(self.conv3(x)))))
        x = x.view(x.size(0), -1)
        x = self.drop_fc1(self.relu(self.bn_fc1(self.fc1(x))))
        x = self.drop_mid(self.relu(self.bn_fc_mid(self.fc_mid(x))))
        return self.fc2(x)


def create_cnn_model(
    *,
    model_type: str,
    input_dim: int,
    hidden_dim: int = 128,
    dropout: float = 0.5,
    bn_momentum: float = 0.1,
    bn_eps: float = 1e-5,
) -> nn.Module:
    if model_type == "standard":
        return CNNClassifier(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    if model_type == "bn_enhanced":
        return CNNClassifierBN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            bn_momentum=bn_momentum,
            bn_eps=bn_eps,
        )
    raise ValueError(f"Unknown model_type={model_type!r}. Use 'standard' or 'bn_enhanced'.")

