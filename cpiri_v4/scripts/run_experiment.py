"""Run a packaged V4 experiment with explicit CPU thread limits."""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy

from threadpoolctl import threadpool_limits
import torch


EXPERIMENTS = {
    "validate-ranking": "62_uncertainty_v4_validation.py",
    "validate-forecast": "63_uncertainty_v4_forecast_validation.py",
    "evaluate-hard": "64_uncertainty_v4_final.py",
    "fusion-pilot": "65_v4_counterfactual_pilot.py",
    "fusion-validation": "66_v4_counterfactual_validation.py",
    "evaluate-random": "67_uncertainty_v4_random_final.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    source = Path(__file__).resolve().parent / EXPERIMENTS[args.experiment]
    with threadpool_limits(limits=args.threads):
        runpy.run_path(str(source), run_name="__main__")


if __name__ == "__main__":
    main()
