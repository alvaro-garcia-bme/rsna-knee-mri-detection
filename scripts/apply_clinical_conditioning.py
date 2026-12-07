"""CLI for applying orthopedic clinical co-occurrence conditioning to prediction CSVs."""

from __future__ import annotations

import argparse

import pandas as pd

from rsna_knee.clinical_engine import ClinicalConditioningEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply orthopedic clinical conditioning to RSNA knee predictions.")
    parser.add_argument("--input", required=True, help="Input prediction CSV path.")
    parser.add_argument("--output", required=True, help="Output conditioned CSV path.")
    parser.add_argument("--no-rank", action="store_true", help="Disable final percentile rank normalization.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    engine = ClinicalConditioningEngine(rank_normalize=not args.no_rank)
    out = engine.apply(df)
    out.to_csv(args.output, index=False)
    print(f"Saved conditioned predictions ({len(out)} rows) to {args.output}")


if __name__ == "__main__":
    main()
