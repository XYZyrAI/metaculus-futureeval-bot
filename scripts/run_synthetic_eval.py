#!/usr/bin/env python
"""Run the offline synthetic Spring 2027 calibration benchmark (zero network)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from futureeval_bot.synthetic_eval import run_synthetic_eval  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline synthetic calibration benchmark.")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--n-per-type", type=int, default=200)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    result = run_synthetic_eval(seed=args.seed, n_per_type=args.n_per_type)
    payload = json.dumps(result, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
