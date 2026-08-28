from __future__ import annotations

import argparse
import json

from .config import load_config
from .diagnostic import run_g0_diagnostic


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the single-tensor G0 representability diagnostic.")
    parser.add_argument("config", help="Path to a YAML diagnostic configuration")
    args = parser.parse_args()
    result = run_g0_diagnostic(load_config(args.config))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

