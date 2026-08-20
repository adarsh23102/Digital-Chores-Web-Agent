"""
Main Entry Point.
CLI interface for the autonomous web agent with argument parsing and structured logging.
"""
import argparse
import asyncio
import logging
import sys

from config import MAX_STEPS, PRIMARY_MODEL
from agent import run_agent


def _ensure_utf8_console() -> None:
    """Reconfigure stdout/stderr to UTF-8 so emoji and special chars render."""
    import io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    else:
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer, encoding="utf-8", errors="replace"
        )


def setup_logging(verbose: bool = False) -> None:
    """Configure structured logging with clean formatting."""
    level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter(
        fmt="%(asctime)s │ %(levelname)-7s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [handler]

    # Quiet noisy libraries
    for lib in ("httpx", "openai", "playwright", "urllib3", "httpcore"):
        logging.getLogger(lib).setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Autonomous Web Agent - Completes web tasks via natural language.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python main.py --url https://google.com --goal "Search for AI news"
  python main.py --url https://example.com --goal "Find the contact page" --max-steps 20
  python main.py --url https://example.com --goal "Read the homepage" --headless --verbose
""",
    )
    parser.add_argument(
        "--url", required=True,
        help="Starting URL for the agent.",
    )
    parser.add_argument(
        "--goal", required=True,
        help="Natural language goal for the agent to achieve.",
    )
    parser.add_argument(
        "--max-steps", type=int, default=MAX_STEPS,
        help=f"Maximum steps before stopping (default: {MAX_STEPS}).",
    )
    parser.add_argument(
        "--headless", action="store_true", default=False,
        help="Run the browser in headless mode (not recommended, increases bot detection).",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=False,
        help="Enable DEBUG-level logging.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help=f"Override the LLM model (default: {PRIMARY_MODEL}).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    _ensure_utf8_console()
    args = parse_args()
    setup_logging(verbose=args.verbose)

    log = logging.getLogger(__name__)

    print()
    print("=" * 60)
    print("  🤖 AUTONOMOUS WEB AGENT")
    print("=" * 60)
    print(f"  Goal:       {args.goal}")
    print(f"  Start URL:  {args.url}")
    print(f"  Max Steps:  {args.max_steps}")
    print(f"  Headless:   {args.headless}")
    print(f"  Model:      {args.model or PRIMARY_MODEL}")
    print("=" * 60)
    print()

    try:
        asyncio.run(
            run_agent(
                start_url=args.url,
                goal=args.goal,
                max_steps=args.max_steps,
                headless=args.headless,
                model=args.model,
            )
        )
    except KeyboardInterrupt:
        print("\n🛑 Agent stopped by user.")
    except Exception as exc:
        log.critical("💥 Agent crashed: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
