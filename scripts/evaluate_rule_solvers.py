from __future__ import annotations

import argparse
from pathlib import Path

from nvidia_nemotron_model_reasoning_challenge.eval.rule_solvers import write_rule_solver_evaluation


def parse_args() -> argparse.Namespace:
    """CLI 引数を解釈する。"""

    parser = argparse.ArgumentParser(description="既存 rule solver を問題 CSV で評価する。")
    parser.add_argument(
        "--problem-file",
        type=Path,
        default=Path("data/nvidia-nemotron-model-reasoning-challenge/train.csv"),
        help="評価対象の問題 CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eval/001_rule_solver"),
        help="結果を保存するディレクトリ",
    )
    parser.add_argument(
        "--solver-key",
        type=str,
        default="rule_dispatch",
        help="使用する solver key。例: rule_dispatch, rule_dispatch_numeric24",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="問題ごとの並列実行数。`-1` で全 CPU を使う。",
    )
    parser.add_argument(
        "--exhaustive-rule-scan",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "bit_manipulation / equation_transformation で最初の一致規則で止まらず、"
            "全一致規則を収集して results.jsonl に保存する。既定は有効。"
        ),
    )
    return parser.parse_args()


def main() -> int:
    """rule solver 評価を実行する。"""

    args = parse_args()
    artifact_paths = write_rule_solver_evaluation(
        problem_path=args.problem_file,
        output_dir=args.output_dir,
        solver_key=args.solver_key,
        n_jobs=args.n_jobs,
        exhaustive_rule_scan=args.exhaustive_rule_scan,
    )
    print(f"results: {artifact_paths['results']}")
    print(f"summary: {artifact_paths['summary']}")
    print(f"metadata: {artifact_paths['metadata']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
