from __future__ import annotations

import argparse
import json

from .config import load_config
from .experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the G0/G1 operator-field compression spike.")
    parser.add_argument("config", help="Path to a YAML experiment configuration")
    args = parser.parse_args()
    result = run_experiment(load_config(args.config))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

