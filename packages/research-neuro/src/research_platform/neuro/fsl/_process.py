"""Check the evidence returned by an injected FSL command runner."""

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any


def process_returncode(outcome: Any, argv: Sequence[str]) -> int:
    """Accept an integer status or an explicit returncode for this invocation."""
    missing = object()

    def field(name: str) -> Any:
        if isinstance(outcome, Mapping):
            return outcome.get(name, missing)
        return getattr(outcome, name, missing)

    status = outcome if isinstance(outcome, Integral) else field("returncode")
    for name in ("args", "argv"):
        args = field(name)
        if args is not missing and (not isinstance(args, (tuple, list)) or tuple(args) != tuple(argv)):
            raise ValueError("Runner result does not identify the invocation sent.")
    if isinstance(status, bool) or not isinstance(status, Integral):
        raise ValueError("Runner must return an integer process status or an explicit integer returncode.")
    return int(status)
