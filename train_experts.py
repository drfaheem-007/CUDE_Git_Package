#!/usr/bin/env python
import argparse, yaml
print("Train the three Bayesian experts after extracting frozen SVAE latents. This scaffold aligns with the manuscript and is ready for final training-loop integration.")
parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); args = parser.parse_args()
cfg = yaml.safe_load(open(args.config))
print(f"Experts: causal ViT, nuisance GNN, cross-covariate ResNet-18; epochs={cfg['experts']['epochs']}")
