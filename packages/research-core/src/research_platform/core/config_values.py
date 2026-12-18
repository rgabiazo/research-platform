"""Environment substitution and numeric and mapping checks for configuration values."""

from __future__ import annotations

import math
import os
import re
from typing import Any


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}")


class ConfigurationParseError(ValueError):
    """A configuration error that can be reported without exposing source text."""


def _resolve_env(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        variable = match.group(1)
        default = match.group(3) or ""
        return os.environ.get(variable, default)

    return _ENV_PATTERN.sub(replace, value)


def resolve_env_value(value: Any) -> str | None:
    if value is None:
        return None
    text = _resolve_env(str(value)).strip()
    return text or None


def _unique_json_mapping(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    mapping = {}
    for index, (key, value) in enumerate(pairs, start=1):
        if key in mapping:
            raise ConfigurationParseError(
                f"Duplicate key at entry {index} of a JSON object. Define each key only once per object."
            )
        mapping[key] = value
    return mapping


def _configuration_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ConfigurationParseError("Configuration number is outside the finite floating-point range.")
    if number == 0.0:
        mantissa = token.lower().partition("e")[0]
        if any(char.isdecimal() and int(char) != 0 for char in mantissa):
            raise ConfigurationParseError("Configuration number is too small to represent without rounding to zero.")
    return number
