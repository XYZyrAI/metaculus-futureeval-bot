"""Command-line entry point for the Metaculus FutureEval calibrated forecasting bot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .bot import FutureEvalBot, load_questions_from_file
from .config import BotConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="futureeval-bot",
        description="Calibrated AI forecasting bot for Metaculus FutureEval tournaments.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and emit exact Metaculus API payloads without POSTing forecasts or comments.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Block all outbound HTTP calls and use deterministic local mock LLM + news fixtures.",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Allow outbound HTTP calls (still respects DRY_RUN and ENABLE_LIVE_SUBMIT gates).",
    )
    parser.add_argument(
        "--tournament",
        type=str,
        default=None,
        help="Metaculus tournament ID or slug (e.g., minibench, 33232, bot-testing-area).",
    )
    parser.add_argument(
        "--question-id",
        type=int,
        default=None,
        help="Forecast a single question/post ID instead of listing the whole tournament.",
    )
    parser.add_argument(
        "--questions-file",
        type=str,
        default=None,
        help="Load questions from a local JSON fixture file (great for offline testing).",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Maximum questions to process in this run.",
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default=None,
        help="Path to atomic JSON dedup & forecast history store.",
    )
    parser.add_argument(
        "--audit-log",
        type=str,
        default=None,
        help="Path to redacted JSONL audit log.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write full run summary and validated API payloads JSON.",
    )
    parser.add_argument(
        "--no-comment",
        action="store_true",
        help="Skip comment generation/posting for this run.",
    )
    parser.add_argument(
        "--load-dotenv",
        action="store_true",
        help="Load local `.env` file without overriding existing environment variables.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.offline and args.online:
        print("ERROR: Cannot specify both --offline and --online.", file=sys.stderr)
        return 2

    config = BotConfig.from_env(load_dotenv=args.load_dotenv)
    if args.offline:
        config.offline_mode = True
    elif args.online:
        config.offline_mode = False
    if args.dry_run:
        config.dry_run = True
    if args.tournament:
        config.tournament_id = args.tournament
        config.tournament_explicit = True
    if args.max_questions is not None:
        config.max_questions_per_run = max(1, args.max_questions)
    if args.state_file:
        config.state_file = args.state_file
    if args.audit_log:
        config.audit_log_file = args.audit_log
    if args.no_comment:
        config.enable_post_comment = False

    questions = None
    if args.questions_file:
        try:
            questions = load_questions_from_file(args.questions_file)
        except Exception as exc:
            print(f"ERROR: Failed to load questions file: {config.redact(str(exc))}", file=sys.stderr)
            return 2

    try:
        bot = FutureEvalBot(config)
        summary = bot.run(
            questions=questions,
            question_id=args.question_id,
            max_questions=args.max_questions,
        )
    except Exception as exc:
        print(f"ERROR: {config.redact(f'{type(exc).__name__}: {exc}')}", file=sys.stderr)
        return 1

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")

    mode_label = "OFFLINE" if summary.offline_mode else ("LIVE-SUBMIT" if not summary.dry_run else "ONLINE-DRY-RUN")
    print(
        f"[FutureEvalBot] mode={mode_label} tournament={summary.tournament_id} "
        f"fetched={summary.fetched_count} forecasted={summary.forecasted_count} "
        f"submitted={summary.submitted_count} skipped={summary.skipped_count} "
        f"failed={summary.failed_count} comments_posted={summary.comments_posted_count} "
        f"comments_failed={summary.comments_failed_count} comments_pending={summary.comments_pending_count} "
        f"cost=${summary.total_cost_usd:.4f}"
    )
    if summary.errors:
        for err in summary.errors:
            print(f"  ERROR q={err.get('question_id')}: {err.get('error')}", file=sys.stderr)
    if not summary.dry_run and (summary.comments_failed_count or summary.comments_pending_count):
        print(
            f"ERROR: {summary.comments_pending_count} live forecast(s) still lack their mandatory comment; "
            "queued in the state file for the next run.",
            file=sys.stderr,
        )
        return 1
    return 1 if (summary.failed_count > 0 and summary.forecasted_count == 0) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
