from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import PROJECT_ROOT, Settings, load_json
from .pipeline.demo import run_demo
from .pipeline.final_evaluator import FinalEvaluationPipeline
from .pipeline.trainer import TrainingPipeline


def _parse_dates(value: str | None, defaults: list[str]) -> list[str]:
    if not value:
        return defaults
    return [item.strip() for item in value.split(",") if item.strip()]


def command_train(args: argparse.Namespace, settings: Settings) -> int:
    dates = _parse_dates(args.dates, settings.get("training_dates", []))
    pipeline = TrainingPipeline(settings, PROJECT_ROOT)
    policy = pipeline.run(dates)
    print(f"Training complete. Learned policy version: {policy.version}")
    print(f"Improvement log: {PROJECT_ROOT / 'outputs' / 'improvement_log.md'}")
    return 0


def command_final(args: argparse.Namespace, settings: Settings) -> int:
    dates = _parse_dates(args.dates, settings.get("final_dates", []))
    pipeline = FinalEvaluationPipeline(settings, PROJECT_ROOT)
    paths = pipeline.run(dates, compare_baseline=args.compare_baseline)
    print("\nFinal puzzle validation:")
    result = pipeline.validate(paths)
    print(result.stdout.strip())
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        return result.returncode
    print("All final puzzle files passed the supplied validator.")
    return 0


def command_validate(args: argparse.Namespace) -> int:
    checker = PROJECT_ROOT / "check_puzzle.py"
    paths = [Path(value) for value in args.files] if args.files else [
        PROJECT_ROOT / "outputs" / "final" / f"final-{index}.json" for index in range(1, 4)
        if (PROJECT_ROOT / "outputs" / "final" / f"final-{index}.json").exists()
    ]
    if not paths:
        print("No final puzzle JSON files found. Generate them with the final command first.", file=sys.stderr)
        return 2
    resolved = [str(path if path.is_absolute() else PROJECT_ROOT / path) for path in paths]
    result = subprocess.run([sys.executable, str(checker), *resolved], cwd=PROJECT_ROOT, text=True)
    return result.returncode


def command_demo() -> int:
    output = run_demo(PROJECT_ROOT)
    print("Offline smoke test completed using the assignment's fictional starter sample.")
    print(f"Demo puzzle: {output.relative_to(PROJECT_ROOT)}")
    print("Do not submit demo output as real-news evaluation.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crossword-agent", description="News-driven crossword creator with adaptive learning")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Run the five automatic training rounds")
    train.add_argument("--dates", help="Optional comma-separated list of exactly five training dates")
    train.set_defaults(func=command_train)

    final = subparsers.add_parser("final", help="Generate three unseen-date final puzzles")
    final.add_argument("--dates", help="Optional comma-separated list of exactly three final dates")
    final.add_argument("--compare-baseline", action="store_true", help="Also run the original policy on the same dates for comparison (extra API calls)")
    final.set_defaults(func=command_final)

    validate = subparsers.add_parser("validate", help="Run dubdub's supplied checker on puzzle files")
    validate.add_argument("files", nargs="*", help="Puzzle JSON paths; defaults to outputs/final/*.json")
    validate.set_defaults(func=command_validate)

    demo = subparsers.add_parser("demo", help="Run an offline smoke test using the fictional supplied sample")
    demo.set_defaults(func=lambda _args, _settings: command_demo())
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "demo":
        return command_demo()
    try:
        settings = Settings.load(PROJECT_ROOT)
        return args.func(args, settings)
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
