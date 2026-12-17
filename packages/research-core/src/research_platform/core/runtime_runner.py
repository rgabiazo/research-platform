"""Shared entry point for the managed BIDS pipeline scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import runtime_review
from .run_lifecycle import path_entry_exists
from .runtime_plan import _execute_steps, _validate_unit_id, runtime_plan_units, write_runtime_plan_marker


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan or execute a managed BIDS run.", allow_abbrev=False)
    parser.add_argument("--run-manifest", required=True, action="append")
    parser.add_argument("--plan-path", action="append", help="Exact runtime plan path declared by this run.")
    parser.add_argument("--marker", action="append", help="Exact success marker for the selected action.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan-only", action="count", help="Build or verify controls without executing commands.")
    group.add_argument("--aggregate-only", action="count", help="Write the aggregate marker.")
    group.add_argument("--prepare-container-only", action="count", help="Prepare the shared runtime image.")
    group.add_argument("--unit-id", action="append", help="Execute one runtime unit by exact ID.")
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if value is None:
            continue
        if isinstance(value, list) and len(value) == 1 and value[0]:
            setattr(args, name, value[0])
        elif value != 1:
            parser.error(f"Supply --{name.replace('_', '-')} once with a nonempty value.")
    if bool(args.marker) == bool(args.plan_only):
        parser.error("Supply --marker for every action except --plan-only.")
    return args


def _execute_preprocessing(plan: dict, *, cwd: Path, review: runtime_review.Review | None = None) -> int:
    units = runtime_plan_units(plan, require_generated=True)
    steps = [step for unit in units for step in unit["steps"]]
    return _execute_steps(steps, cwd=cwd, before_later_step=review.check if review else None)


def _execute(review: runtime_review.Review, marker: Path, args: argparse.Namespace, action: str) -> int:
    run, plan = review.run, review.plan
    prep = plan.get("container_prep")
    if not args.aggregate_only and prep is not None:
        ready = Path(prep["marker_path"])
        if path_entry_exists(ready):
            runtime_review._read(ready)
        else:
            code = _execute_steps([prep], cwd=run.workspace)
            if code:
                return code
            review.check()
            runtime_review.require_absent(ready)
            write_runtime_plan_marker(ready, step_count=1, exclusive=True)
            if args.prepare_container_only:
                return 0
    if args.prepare_container_only:
        counts = {"step_count": 1}
    elif review.unit:
        steps = review.unit["steps"]
        counts = {"step_count": len(steps), "unit_id": args.unit_id}
        code = _execute_steps(steps, cwd=run.workspace, before_later_step=review.check)
        if code:
            return code
    else:
        counts = {"step_count": len(plan["steps"]), "unit_count": len(plan["units"])}
        if not args.aggregate_only:
            code = (_execute_preprocessing(plan, cwd=run.workspace, review=review) if action == "preprocess"
                    else _execute_steps(plan["steps"], cwd=run.workspace, before_later_step=review.check))
            if code:
                return code
    review.check()
    runtime_review.require_absent(marker)
    write_runtime_plan_marker(marker, exclusive=True, **counts)
    return 0


def main(argv: list[str] | None, *, workspace: Path, action: str, required_tool: str | None = None) -> int:
    args = _arguments(argv)
    try:
        if args.unit_id is not None:
            _validate_unit_id(args.unit_id)
        run = runtime_review.inspect_run(workspace, action, required_tool, args.run_manifest, args.plan_path, args.plan_only)
        marker = None if args.plan_only else run.marker(args.marker, args.unit_id, args.prepare_container_only)
        review = runtime_review.review_plan(run, args.unit_id)
        if args.unit_id is not None and review.unit is None:
            raise SystemExit(f"Unknown runtime unit {args.unit_id!r}. Use the exact unit ID and marker from {run.plan}.")
        if marker is None:
            return 0
        return _execute(review, marker, args, action)
    except (OSError, ValueError, TypeError, AttributeError, LookupError, ImportError, RecursionError, OverflowError) as exc:
        raise SystemExit(
            f"Cannot use this BIDS run. {exc} Check the execution host, preserve existing files and "
            f"choose a fresh run ID. For local inspection use rp run plan {action} bids."
        ) from exc
