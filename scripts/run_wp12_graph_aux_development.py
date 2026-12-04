"""Freeze all nine WP04 selected models and score an independently released development window."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.wp12_graph_aux_development import evaluate
from evaluation.wp12_graph_aux_freeze import freeze
from research_runtime import code_snapshot, require_frozen_code


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="operation", required=True)
    freeze_args = commands.add_parser("freeze", help="Verify a complete training batch and publish all selected states")
    score_args = commands.add_parser("score", help="Verify the frozen batch and score authorized development only")
    for command in (freeze_args, score_args):
        command.add_argument("--expected-commit", required=True)
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--plan-sha256", required=True)
        command.add_argument("--train-release", type=Path, required=True)
        command.add_argument("--train-release-sha256", required=True)
        command.add_argument("--batch-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
    freeze_args.add_argument("--batch", type=Path, required=True)
    score_args.add_argument("--frozen", type=Path, required=True)
    score_args.add_argument("--freeze-sha256", required=True)
    score_args.add_argument("--windows", type=Path, required=True)
    score_args.add_argument("--approval-sha256", required=True, help="Pinned approval received from the data custodian")
    score_args.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    source = code_snapshot()
    require_frozen_code(source)
    if sys.platform != "linux" or source["commit"] != args.expected_commit:
        raise ValueError("Use the clean expected Linux commit")
    receipt = freeze(args, source) if args.operation == "freeze" else evaluate(args, source)
    print(json.dumps(dict(operation=args.operation, receipt_sha256=receipt, commit=source["commit"],
                          optimizer_updates=0, formal_query_reads=0)), flush=True)
    return receipt


if __name__ == "__main__":
    main()
