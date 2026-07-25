"""Run one of the article-specific pipelines without changing the master flow.

Examples:
    python run_article_pipeline.py article_1_hydroclimate --dry-run
    python run_article_pipeline.py article_1_hydroclimate
    python run_article_pipeline.py article_2_spatial_topography --include-supplement
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import run_pipeline
from article_pipeline_config import ARTICLE_PIPELINES, steps_for


def selected_steps(article_key: str, include_supplement: bool) -> list[dict]:
    wanted = steps_for(article_key, include_supplement=include_supplement)
    by_step = {step["step"]: step for step in run_pipeline.PIPELINE}
    missing = [step for step in wanted if step not in by_step]
    if missing:
        raise SystemExit(f"Missing steps in master pipeline: {', '.join(missing)}")
    return [by_step[step] for step in wanted]


def print_plan(article_key: str, include_supplement: bool) -> None:
    config = ARTICLE_PIPELINES[article_key]
    steps = selected_steps(article_key, include_supplement)
    print("=" * 72)
    print(config["title"])
    print("=" * 72)
    print(config["question"])
    print("\nSteps:")
    for step in steps:
        print(f"  {step['step']:>4}  {step['script']:<45} {step['description']}")
    print("\nNotes:")
    for note in config["notes"]:
        print(f"  - {note}")
    if not include_supplement:
        print("\nSupplement steps are omitted. Use --include-supplement to include them.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run article-specific ENSO-Colombia pipelines")
    parser.add_argument("article", choices=sorted(ARTICLE_PIPELINES))
    parser.add_argument("--include-supplement", action="store_true", help="Include supplementary/exploratory steps")
    parser.add_argument("--dry-run", action="store_true", help="Print the selected steps without running them")
    parser.add_argument("--force", action="store_true", help="Ignore checkpoints, same behavior as master pipeline")
    args = parser.parse_args()

    print_plan(args.article, args.include_supplement)
    if args.dry_run:
        return

    run_pipeline.FORCE = args.force
    failures = 0
    successes = 0
    start = time.time()
    for step_info in selected_steps(args.article, args.include_supplement):
        ok = run_pipeline.run_step(step_info)
        successes += int(ok)
        failures += int(not ok)
        if not ok:
            break

    elapsed = time.time() - start
    print("\n" + "=" * 72)
    print(f"ARTICLE PIPELINE COMPLETED: {successes} successes, {failures} failures")
    print(f"Elapsed: {elapsed:.0f}s")
    print("=" * 72)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
