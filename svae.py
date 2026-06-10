import torch
from torch import nn
from torch.nn import functional as F


class ConvEncoder(nn.Module):
    def __init__(self, z_c_dim: int = 128, z_n_dim: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.mu_c = nn.Linear(256, z_c_dim)
        self.logvar_c = nn.Linear(256, z_c_dim)
        self.mu_n = nn.Linear(256, z_n_dim)
        self.logvar_n = nn.Linear(256, z_n_dim)

    def forward(self, x):
        h = self.features(x)
        return self.mu_c(h), self.logvar_c(h), self.mu_n(h), self.logvar_n(h)


class ConvDecoder(nn.Module):
    def __init__(self, z_c_dim: int = 128, z_n_dim: int = 64):
        super().__init__()
        self.fc = nn.Linear(z_c_dim + z_n_dim, 256 * 16 * 16)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh(),
        )

    def forward(self, z_c, z_n):
        z = torch.cat([z_c, z_n], dim=1)
        h = self.fc(z).view(z.shape[0], 256, 16, 16)
        return self.net(h)


class StructuredVAE(nn.Module):
    """Structured VAE with causal and nuisance latent heads."""

    def __init__(self, z_c_dim: int = 128, z_n_dim: int = 64, num_classes: int = 8):
        super().__init__()
        self.encoder = ConvEncoder(z_c_dim, z_n_dim)
        self.decoder = ConvDecoder(z_c_dim, z_n_dim)
        self.nuisance_adversary = nn.Sequential(nn.Linear(z_n_dim, 128), nn.ReLU(), nn.Linear(128, num_classes))

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu_c, logvar_c, mu_n, logvar_n = self.encoder(x)
        z_c = self.reparameterize(mu_c, logvar_c)
        z_n = self.reparameterize(mu_n, logvar_n)
        recon = self.decoder(z_c, z_n)
        adv_logits = self.nuisance_adversary(z_n)
        return {"recon": recon, "z_c": z_c, "z_n": z_n, "mu_c": mu_c, "logvar_c": logvar_c, "mu_n": mu_n, "logvar_n": logvar_n, "adv_logits": adv_logits}


def kl_divergence(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def orthogonality_loss(z_c, z_n):
    zc = F.normalize(z_c - z_c.mean(0), dim=0)
    zn = F.normalize(z_n - z_n.mean(0), dim=0)
    corr = zc.T @ zn / max(z_c.shape[0] - 1, 1)
    return corr.pow(2).mean()


def svae_loss(batch, output, beta_kl=1.0, lambda_orthogonality=0.1, lambda_adversarial=0.5):
    recon_loss = F.mse_loss(output["recon"], batch["image"])
    kl = kl_divergence(output["mu_c"], output["logvar_c"]) + kl_divergence(output["mu_n"], output["logvar_n"])
    ortho = orthogonality_loss(output["z_c"], output["z_n"])
    # Negative adversarial CE encourages nuisance representation to be label-uninformative.
    adv = -F.cross_entropy(output["adv_logits"], batch["label"])
    total = recon_loss + beta_kl * kl + lambda_orthogonality * ortho + lambda_adversarial * adv
    return {"loss": total, "recon": recon_loss.detach(), "kl": kl.detach(), "orthogonality": ortho.detach(), "adv": adv.detach()}
