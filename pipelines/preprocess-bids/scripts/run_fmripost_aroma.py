#!/usr/bin/env python3
"""Thin pipeline runner for derivative-first fMRIPost-AROMA execution."""

from __future__ import annotations

from pathlib import Path
import sys

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
for package in ("core", "hpc", "neuro", "utils"):
    package_src = WORKSPACE_ROOT / "packages" / f"research-{package}" / "src"
    if str(package_src) not in sys.path:
        sys.path.insert(0, str(package_src))

from research_platform.core import runtime_runner  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    return runtime_runner.main(argv, workspace=WORKSPACE_ROOT, action="preprocess", required_tool="fmripost_aroma")


if __name__ == "__main__":
    raise SystemExit(main())
