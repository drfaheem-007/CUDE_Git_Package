from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


def build_transforms(image_size: int = 256, train: bool = True) -> Callable:
    ops = []
    if train:
        ops.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        ])
    ops.extend([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return transforms.Compose(ops)


class ISICManifestDataset(Dataset):
    """Dataset backed by a CUDE manifest CSV.

    Required columns: image_path, label, split.
    Optional nuisance columns: nuisance_hair, nuisance_marker, nuisance_light, nuisance_shadow.
    """

    def __init__(self, manifest_csv: str, split: str, transform: Optional[Callable] = None):
        self.manifest_csv = Path(manifest_csv)
        self.df = pd.read_csv(self.manifest_csv)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        self.transform = transform or build_transforms(train=(split == "train"))
        if self.df.empty:
            raise ValueError(f"No rows found for split={split} in {manifest_csv}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)
        label = torch.tensor(CLASS_TO_INDEX[row["label"]], dtype=torch.long)
        nuisance_cols = [c for c in self.df.columns if c.startswith("nuisance_")]
        nuisance = torch.tensor(row[nuisance_cols].astype(float).values, dtype=torch.float32) if nuisance_cols else torch.zeros(0)
        return {"image": image, "label": label, "nuisance": nuisance, "image_id": row.get("image_id", str(idx))}
