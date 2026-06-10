#!/usr/bin/env python
import argparse, yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from cude.datasets import ISICManifestDataset, build_transforms
from cude.models.svae import StructuredVAE, svae_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = ISICManifestDataset(cfg["data"]["manifest"], "train", build_transforms(cfg["data"]["image_size"], train=True))
    loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
    model = StructuredVAE(cfg["svae"]["z_c_dim"], cfg["svae"]["z_n_dim"], num_classes=len(cfg["data"]["classes"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["optim"]["lr_svae"]), weight_decay=float(cfg["optim"]["weight_decay"]))
    for epoch in range(cfg["svae"]["epochs"]):
        model.train()
        pbar = tqdm(loader, desc=f"SVAE epoch {epoch+1}")
        for batch in pbar:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            out = model(batch["image"])
            loss_dict = svae_loss(batch, out, cfg["svae"]["beta_kl"], cfg["svae"]["lambda_orthogonality"], cfg["svae"]["lambda_adversarial"])
            opt.zero_grad(); loss_dict["loss"].backward(); opt.step()
            pbar.set_postfix(loss=float(loss_dict["loss"].detach().cpu()))
    torch.save(model.state_dict(), "checkpoints/svae.pt")

if __name__ == "__main__":
    main()
