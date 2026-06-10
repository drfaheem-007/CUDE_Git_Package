import torch
from torch import nn
from torch.nn import functional as F


class DirichletFusion(nn.Module):
    """Transformer meta-learner producing Dirichlet concentration parameters."""

    def __init__(self, num_experts: int = 3, num_classes: int = 8, d_model: int = 64, nhead: int = 4):
        super().__init__()
        self.num_experts = num_experts
        self.num_classes = num_classes
        self.input_proj = nn.Linear(num_classes * 2, d_model)  # mean probability + variance per expert
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(num_experts * d_model, 128), nn.ReLU(), nn.Linear(128, num_classes))

    def forward(self, expert_mean_probs, expert_vars):
        x = torch.cat([expert_mean_probs, expert_vars], dim=-1)
        h = self.transformer(self.input_proj(x))
        evidence = F.softplus(self.head(h))
        alpha = evidence + 1.0
        probs = alpha / alpha.sum(dim=-1, keepdim=True)
        uncertainty = self.num_classes / alpha.sum(dim=-1)
        return {"alpha": alpha, "probs": probs, "uncertainty": uncertainty, "evidence": evidence}


def dirichlet_nll_loss(alpha, target):
    log_prob = torch.digamma(alpha) - torch.digamma(alpha.sum(dim=-1, keepdim=True))
    return F.nll_loss(log_prob, target)
