from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nvidia_nemotron_model_reasoning_challenge.problem_generation.problem_types.equation_transformation_prior import (
    build_equation_transformation_numeric_generation_prior,
    dump_equation_transformation_numeric_generation_prior,
)


def parse_args() -> argparse.Namespace:
    """CLI 引数を解釈する。"""

    parser = argparse.ArgumentParser(
        description="equation_transformation numeric の record_stats.csv から prior YAML を構築する。",
    )
    parser.add_argument(
        "--record-file",
        required=True,
        help="input record_stats.csv の path",
    )
    parser.add_argument(
        "--output-file",
        required=True,
        help="output prior YAML の path",
    )
    parser.add_argument(
        "--version",
        default="equation_transformation_numeric_v001",
        help="prior version 名",
    )
    return parser.parse_args()


def main() -> int:
    """record CSV を読み、prior YAML を保存する。"""

    args = parse_args()
    record_path = Path(args.record_file)
    output_path = Path(args.output_file)
    record_frame = pd.read_csv(record_path, dtype="string").fillna("")
    prior = build_equation_transformation_numeric_generation_prior(
        record_frame,
        version=str(args.version),
        source_record_file=str(record_path),
    )
    dump_equation_transformation_numeric_generation_prior(prior, output_path)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
