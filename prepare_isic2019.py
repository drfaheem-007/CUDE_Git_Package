#!/usr/bin/env python
"""Prepare a reviewer-safe CUDE manifest from ISIC 2019 ground-truth CSV.

This script does not download or redistribute ISIC data. Download the official
ISIC 2019 files from the ISIC Challenge/Archive website, then run this script
to create a reproducible stratified split manifest.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CLASS_COLUMNS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def _validate_split(train_size: float, val_size: float, test_size: float) -> None:
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split sizes must sum to 1.0, got {total:.6f}")
    if min(train_size, val_size, test_size) <= 0:
        raise ValueError("All split sizes must be positive.")


def main():
    parser = argparse.ArgumentParser(description="Prepare CUDE split manifest from ISIC 2019 ground-truth CSV.")
    parser.add_argument("--metadata", required=True, help="Path to ISIC_2019_Training_GroundTruth.csv")
    parser.add_argument("--image_dir", required=True, help="Directory containing ISIC JPEG images")
    parser.add_argument("--out", default="data/processed/isic2019_manifest.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_size", type=float, default=0.70)
    parser.add_argument("--val_size", type=float, default=0.10)
    parser.add_argument("--test_size", type=float, default=0.20)
    args = parser.parse_args()

    _validate_split(args.train_size, args.val_size, args.test_size)

    df = pd.read_csv(args.metadata)
    missing = [c for c in CLASS_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Metadata is missing expected class columns: {missing}")

    if "image" in df.columns:
        id_col = "image"
    elif "image_id" in df.columns:
        id_col = "image_id"
    else:
        raise ValueError("Metadata must contain an 'image' or 'image_id' column.")

    # Keep only rows assigned to one of the eight manuscript classes.
    df = df[df[CLASS_COLUMNS].sum(axis=1) > 0].copy()
    df["label"] = df[CLASS_COLUMNS].idxmax(axis=1)
    df["image_id"] = df[id_col].astype(str)

    image_dir = Path(args.image_dir)
    df["image_path"] = df["image_id"].apply(lambda x: str(image_dir / f"{x}.jpg"))

    train_val_size = args.train_size + args.val_size
    test_fraction = args.test_size
    train_val, test = train_test_split(
        df, test_size=test_fraction, random_state=args.seed, stratify=df["label"]
    )
    val_fraction_within_train_val = args.val_size / train_val_size
    train, val = train_test_split(
        train_val,
        test_size=val_fraction_within_train_val,
        random_state=args.seed,
        stratify=train_val["label"],
    )

    train = train.assign(split="train")
    val = val.assign(split="val")
    test = test.assign(split="test")
    out = pd.concat([train, val, test], ignore_index=True)

    # Optional nuisance placeholders; replace with detector outputs or human annotation when available.
    for col in ["nuisance_hair", "nuisance_marker", "nuisance_light", "nuisance_shadow"]:
        out[col] = 0

    cols = [
        "image_id",
        "image_path",
        "label",
        "split",
        "nuisance_hair",
        "nuisance_marker",
        "nuisance_light",
        "nuisance_shadow",
    ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(args.out, index=False)

    counts = out.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(f"Wrote {len(out)} rows to {args.out}")
    print(counts)


if __name__ == "__main__":
    main()
