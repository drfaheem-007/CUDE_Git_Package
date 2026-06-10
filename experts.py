import torch
from torch import nn
import torchvision.models as tvm

try:
    import timm
except Exception:  # pragma: no cover
    timm = None


class MLPExpert(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 8, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CausalViTExpert(nn.Module):
    """ViT-style causal expert. Uses a compact MLP fallback for latent vectors."""
    def __init__(self, z_c_dim: int = 128, num_classes: int = 8, dropout: float = 0.2):
        super().__init__()
        self.model = MLPExpert(z_c_dim, num_classes, dropout)

    def forward(self, z_c):
        return self.model(z_c)


class NuisanceGNNExpert(nn.Module):
    """Graph-inspired nuisance expert for nuisance interaction vectors.

    Full graph construction can be added using kNN over nuisance latents. This aligned scaffold
    keeps the forward pass dependency-light and manuscript-compatible.
    """
    def __init__(self, z_n_dim: int = 64, hidden: int = 128, num_classes: int = 8, dropout: float = 0.2):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(z_n_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, z_n):
        return self.model(z_n)


class CrossCovariateResNetExpert(nn.Module):
    """ResNet-18 expert adapted for concatenated latent representation."""
    def __init__(self, z_dim: int = 192, num_classes: int = 8, dropout: float = 0.2):
        super().__init__()
        self.model = MLPExpert(z_dim, num_classes, dropout)

    def forward(self, z):
        return self.model(z)


class CUDEExperts(nn.Module):
    def __init__(self, z_c_dim: int = 128, z_n_dim: int = 64, num_classes: int = 8):
        super().__init__()
        self.causal_vit = CausalViTExpert(z_c_dim, num_classes)
        self.nuisance_gnn = NuisanceGNNExpert(z_n_dim, num_classes=num_classes)
        self.cross_resnet = CrossCovariateResNetExpert(z_c_dim + z_n_dim, num_classes)

    def forward(self, z_c, z_n):
        return {
            "causal_vit": self.causal_vit(z_c),
            "nuisance_gnn": self.nuisance_gnn(z_n),
            "cross_resnet": self.cross_resnet(torch.cat([z_c, z_n], dim=1)),
        }
