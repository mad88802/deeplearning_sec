"""Task 5: PyTorch Model Architectures for Intrusion Detection.

Implements three distinct neural architectures operating on tabular network flow vectors:
1. MLPClassifier — Fully connected multi-layer perceptron with BatchNorm & Dropout.
2. CNN1DClassifier — 1D Convolutional Network extracting local feature patterns.
3. SelfAttentionClassifier — Feature-tokenized Transformer Encoder with Multi-Head Self-Attention.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class MLPClassifier(nn.Module):
    """Model 1: Deep Fully Connected MLP for tabular flow classification."""

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        h2 = max(32, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, h2),
            nn.BatchNorm1d(h2),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CNN1DClassifier(nn.Module):
    """Model 2: 1D Convolutional Network treating normalized features as a 1D sequence."""

    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        c1 = max(16, hidden_dim // 2)
        c2 = hidden_dim
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=3, padding=1),
            nn.BatchNorm1d(c1),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm1d(c2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(c2 * 2, c2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(c2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.unsqueeze(1)  # (B, 1, F)
        feat = self.conv_block(seq)  # (B, C2, F)
        pooled = torch.cat([self.avg_pool(feat).squeeze(-1), self.max_pool(feat).squeeze(-1)], dim=-1)
        return self.head(pooled).squeeze(-1)


class SelfAttentionClassifier(nn.Module):
    """Model 3: Feature-tokenized Transformer Encoder using Multi-Head Self-Attention."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        dropout: float = 0.15,
        nhead: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        # Ensure hidden_dim is divisible by nhead
        d_model = max(nhead * 4, (hidden_dim // nhead) * nhead)
        self.feature_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, in_features, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Tokenize each scalar feature: (B, F) -> (B, F, 1) -> (B, F, d_model)
        tokens = self.feature_proj(x.unsqueeze(-1)) + self.pos_embed
        encoded = self.encoder(tokens)
        pooled = self.norm(encoded.mean(dim=1))
        return self.head(pooled).squeeze(-1)


MODEL_REGISTRY = {
    "mlp": {
        "cls": MLPClassifier,
        "display_name": "Model 1 — MLP (Fully Connected)",
        "short_name": "MLP",
        "description": "Multi-layer perceptron with BatchNorm1d, GELU activations, and Dropout regularization.",
    },
    "cnn1d": {
        "cls": CNN1DClassifier,
        "display_name": "Model 2 — 1D Convolutional Network",
        "short_name": "1D-CNN",
        "description": "1D ConvNet over ordered flow features with dual Avg+Max adaptive pooling.",
    },
    "attention": {
        "cls": SelfAttentionClassifier,
        "display_name": "Model 3 — Self-Attention Network",
        "short_name": "Self-Attention",
        "description": "Feature-tokenized Transformer Encoder learning pairwise interactions across flow features.",
    },
}


def build_model(model_type: str, in_features: int, params: Dict[str, Any]) -> nn.Module:
    """Instantiate one of the 3 registered PyTorch models with given hyperparameters."""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model_type: {model_type}")
    cls = MODEL_REGISTRY[model_type]["cls"]
    hidden_dim = int(params.get("hidden_dim", 64))
    dropout = float(params.get("dropout", 0.2))
    if model_type == "attention":
        nhead = int(params.get("nhead", 4))
        num_layers = int(params.get("num_layers", 2))
        return cls(
            in_features=in_features,
            hidden_dim=hidden_dim,
            dropout=dropout,
            nhead=nhead,
            num_layers=num_layers,
        )
    return cls(in_features=in_features, hidden_dim=hidden_dim, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
