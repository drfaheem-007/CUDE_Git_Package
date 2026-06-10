#!/usr/bin/env python
import argparse, yaml
print("Train Dirichlet fusion using expert mean probabilities, epistemic variances, and backdoor nuisance samples.")
parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); args = parser.parse_args()
cfg = yaml.safe_load(open(args.config))
print(f"Fusion epochs={cfg['fusion']['epochs']}; backdoor samples/batch={cfg['fusion']['backdoor_samples_per_batch']}")
