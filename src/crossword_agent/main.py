from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import PROJECT_ROOT, Settings, load_json
from .pipeline.demo import run_demo
from .pipeline.final_evaluator import FinalEvaluationPipeline
from .pipeline.trainer import TrainingPipeline
from .news.provider import NewsService, NewsUnavailableError
from .utils import write_json


def _parse_dates(value: str | None, defaults: list[str]) -> list[str]:
    if not value:
        return defaults
    return [item.strip() for item in value.split(",") if item.strip()]


def command_train(args: argparse.Namespace, settings: Settings) -> int:
    dates = _parse_dates(args.dates, settings.get("training_dates", []))
    pipeline = TrainingPipeline(settings, PROJECT_ROOT)
    try:
        policy = pipeline.run(dates, resume=args.resume, reset=args.reset)
    finally:
        usage_path = PROJECT_ROOT / "outputs" / "llm_usage.json"
        if usage_path.exists():
            try:
                usage = load_json(usage_path)
                print(
                    "LLM usage summary: "
                    f"successful={usage.get('successful_requests', 0)}, failed={usage.get('failed_requests', 0)}, "
                    f"retries={usage.get('retry_attempts', 0)}, estimated prompt={usage.get('estimated_prompt_tokens', 0)}, "
                    f"actual prompt={usage.get('actual_prompt_tokens', 0)}, completion={usage.get('actual_completion_tokens', 0)}, "
                    f"TPM 429s={usage.get('rate_limit_responses', 0)}"
                )
            except (OSError, ValueError, TypeError):
                pass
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


def command_validate(args: argparse.Namespace, _settings: Settings | None = None) -> int:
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


def command_news_check(args: argparse.Namespace, settings: Settings) -> int:
    """Check date-filtered news collection without spending LLM tokens."""
    date_value = args.date
    service = NewsService(settings)
    output_dir = PROJECT_ROOT / "outputs" / "news_check" / date_value
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_path = output_dir / "news_diagnostics.json"
    try:
        articles = service.get_news(date_value, force_refresh=args.refresh)
    except NewsUnavailableError as exc:
        write_json(diagnostics_path, service.last_diagnostics)
        print(f"News check failed: {exc}", file=sys.stderr)
        print(f"Diagnostics: {diagnostics_path.relative_to(PROJECT_ROOT)}", file=sys.stderr)
        return 1
    write_json(diagnostics_path, service.last_diagnostics)
    write_json(output_dir / "news_articles.json", [article.to_dict() for article in articles])
    by_topic: dict[str, int] = {}
    full_text_by_topic: dict[str, int] = {}
    for article in articles:
        by_topic[article.topic] = by_topic.get(article.topic, 0) + 1
        if article.full_text_available:
            full_text_by_topic[article.topic] = full_text_by_topic.get(article.topic, 0) + 1
    print(f"News check passed for {date_value}: {len(articles)} date-verified articles")
    print(f"Articles by topic: {by_topic}")
    print(f"Missing topic coverage: {[topic for topic in ('sports', 'entertainment', 'current_affairs', 'other') if not by_topic.get(topic)]}")
    print(f"Full text available by topic: {full_text_by_topic}")
    print(f"Saved: {diagnostics_path.relative_to(PROJECT_ROOT)}")
    print("No LLM calls were made.")
    return 0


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
    modes = train.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true", help="Continue incomplete rounds from outputs/training/manifest.json")
    modes.add_argument("--reset", action="store_true", help="Deliberately discard training round state and start over")
    train.set_defaults(func=command_train)

    final = subparsers.add_parser("final", help="Generate three unseen-date final puzzles")
    final.add_argument("--dates", help="Optional comma-separated list of exactly three final dates")
    final.add_argument("--compare-baseline", action="store_true", help="Also run the original policy on the same dates for comparison (extra API calls)")
    final.set_defaults(func=command_final)

    validate = subparsers.add_parser("validate", help="Run dubdub's supplied checker on puzzle files")
    validate.add_argument("files", nargs="*", help="Puzzle JSON paths; defaults to outputs/final/*.json")
    validate.set_defaults(func=command_validate)

    news_check = subparsers.add_parser("news-check", help="Test date-filtered news discovery without calling the LLM")
    news_check.add_argument("--date", required=True, help="News date in YYYY-MM-DD (Asia/Kolkata)")
    news_check.add_argument("--refresh", action="store_true", help="Ignore a successful cached collection and query providers again")
    news_check.set_defaults(func=command_news_check)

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
