"""Every network returns [rows, members] logits, including single-output models."""

import math

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )

    def forward(self, x):
        return x + self.branch(x)


class EnsembleLinear(nn.Module):
    """TabM shared projection with member-specific input/output scales and bias."""

    def __init__(self, inputs, outputs, members, first=False):
        super().__init__()
        self.shared = nn.Linear(inputs, outputs, bias=False)
        scale = torch.ones(members, inputs)
        if first:
            scale.bernoulli_().mul_(2).sub_(1)
        self.r = nn.Parameter(scale)
        self.s = nn.Parameter(torch.ones(members, outputs))
        self.bias = nn.Parameter(torch.zeros(members, outputs))

    def forward(self, x):
        return self.shared(x * self.r) * self.s + self.bias


class TabM(nn.Module):
    """Compact PyTorch implementation of TabM, https://arxiv.org/abs/2410.24210."""

    def __init__(self, inputs, dropout, members=8, width=128):
        super().__init__()
        self.backbone = nn.Sequential(
            EnsembleLinear(inputs, width, members, first=True),
            nn.ReLU(),
            nn.Dropout(dropout),
            EnsembleLinear(width, width, members),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.Parameter(torch.empty(members, width))
        nn.init.kaiming_uniform_(self.heads, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(members))

    def forward(self, x):
        features = self.backbone(x[:, None, :])
        return (features * self.heads).sum(dim=-1) + self.bias


def make_model(name, inputs, dropout):
    if name == "mlp":
        return nn.Sequential(
            nn.Linear(inputs, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
    if name == "resnet":
        return nn.Sequential(
            nn.Linear(inputs, 128),
            ResidualBlock(128, dropout),
            ResidualBlock(128, dropout),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
    if name == "tabm":
        return TabM(inputs, dropout)
    raise ValueError(f"Unknown architecture: {name}")
