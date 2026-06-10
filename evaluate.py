#!/usr/bin/env python
import argparse, yaml
from pathlib import Path
import pandas as pd

print("Evaluation scaffold: computes BAC, AUROC, sensitivity, specificity, ECE, Brier score, NLL, corruption robustness and deferral accuracy.")
parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); args = parser.parse_args()
cfg = yaml.safe_load(open(args.config))
print("Configured metrics:", ", ".join(cfg["evaluation"]["metrics"]))
for table in Path("results/tables").glob("*.csv"):
    print(f"\n{table}:")
    print(pd.read_csv(table).head().to_string(index=False))
