"""Participant mean intervals shared by the MVPA exports."""

from collections.abc import Mapping, Sequence
from decimal import Context, Decimal, localcontext
from fractions import Fraction
import math
from numbers import Real
import statistics
import sys
from typing import Any


STUDENT_METHOD = "student_t_two_sided"
_STUDENT_DEPENDENCY_ERROR = "Student t inference requires SciPy. Check that SciPy and its dependencies load in the analysis environment."


def reject_inference_settings(config: Mapping[str, Any], label: str, errors: list[str]) -> None:
    for name in ("statistics", "ci_level", "ci_method", "confidence_level", "interval_method", "fdr_by"):
        if name in config:
            errors.append(f"{label} does not support {name} here. Remove this setting.")


def validate_interval(
    config: Mapping[str, Any], label: str, errors: list[str], *, fixed: bool = False,
) -> None:
    if "confidence_level" in config or "interval_method" in config:
        errors.append(f"{label} supports ci_level and ci_method for confidence intervals.")
    level = config.get("ci_level", 0.95)
    if type(level) not in (int, float) or not 0 < level < 1 or 1.0 - level == 1.0:
        errors.append(f"{label}.ci_level must be a representable number strictly between 0 and 1.")
    elif fixed and level != 0.95:
        errors.append(f"{label}.ci_level must be 0.95 for publication tables and figures.")
    method = config.get("ci_method", STUDENT_METHOD)
    if method != STUDENT_METHOD and not (method == "t_95_two_sided" and level == 0.95):
        errors.append(f"{label}.ci_method must be {STUDENT_METHOD}.")


def summary_float(value: Fraction, label: str) -> float:
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"Cannot represent the {label}. Rescale the distances.") from exc
    if value and number == 0:
        raise ValueError(f"A nonzero {label} rounded to zero. Rescale the distances.")
    return number


def checked_mean(values: Sequence[float | Fraction]) -> Fraction:
    """Keep the exact binary observations through both levels of averaging."""
    mean = sum(map(Fraction, values), start=Fraction()) / len(values)
    summary_float(mean, "mean")
    return mean


def _student_t() -> Any:
    try:
        from scipy import stats
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError):
        raise ValueError(_STUDENT_DEPENDENCY_ERROR) from None
    try:
        return getattr(stats, "t", None)
    except (ImportError, OSError):
        raise ValueError(_STUDENT_DEPENDENCY_ERROR) from None
    except NotImplementedError:
        raise ValueError("Student t inference requires SciPy t support. Check the SciPy version.") from None
    except (ValueError, ArithmeticError, RuntimeError, TypeError):
        raise ValueError("Student t could not load the required function. Check the analysis environment.") from None


def provider_real(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Expected a real numerical scalar.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite numerical scalar.")
    return number


def _student_value(distribution: Any, method: str, *args: Any) -> float:
    unsupported_error = f"Student t inference requires SciPy t.{method} support. Check the SciPy version."
    calculation_error = f"Student t {method} calculation failed. Check the analysis environment and inputs."
    try:
        calculate = getattr(distribution, method, None)
    except NotImplementedError:
        raise ValueError(unsupported_error) from None
    except (ImportError, OSError):
        raise ValueError(_STUDENT_DEPENDENCY_ERROR) from None
    except (ValueError, ArithmeticError, RuntimeError, TypeError, AttributeError):
        raise ValueError(calculation_error) from None
    if not callable(calculate):
        raise ValueError(unsupported_error)
    try:
        result = calculate(*args)
    except NotImplementedError:
        raise ValueError(unsupported_error) from None
    except ImportError:
        raise ValueError(_STUDENT_DEPENDENCY_ERROR) from None
    except (ValueError, ArithmeticError, RuntimeError, TypeError, AttributeError, OSError):
        raise ValueError(calculation_error) from None
    try:
        value = provider_real(result)
    except ImportError:
        raise ValueError(_STUDENT_DEPENDENCY_ERROR) from None
    except (ValueError, ArithmeticError, RuntimeError, TypeError, AttributeError, OSError):
        raise ValueError(f"Student t {method} returned an invalid numerical result.") from None
    if not 0 < value <= (1 if method == "sf" else math.inf):
        raise ValueError(f"Student t {method} returned an out-of-range numerical result.")
    return value


def _printed_range(text: str) -> tuple[Decimal, Decimal]:
    """Allow rounding to the last printed place plus binary conversion and calculation error."""
    value = Decimal(text)
    radius = Decimal("0.5").scaleb(value.as_tuple().exponent) + 8 * Decimal(math.ulp(float(value)))
    return value - radius, value + radius


def check_reported_student(row: Mapping[str, str], n: int, level: float | None) -> None:
    """Check whether a common mean and margin fit the reported precision."""
    if n > 2**53:
        raise ValueError("Student interval n must be at most 9,007,199,254,740,992 for exact counts in double precision.")
    with localcontext(Context(prec=34)):
        _check_rounded_bounds(row, n, level)


def _check_rounded_bounds(row: Mapping[str, str], n: int, level: float | None) -> None:
    m0, m1 = _printed_range(row["group_mean_crossnobis"])
    l0, l1 = _printed_range(row["ci_low"])
    h0, h1 = _printed_range(row["ci_high"])
    # For margin r, the mean must lie in [m0,m1], [l0+r,l1+r] and [h0-r,h1-r].
    minimum = max(Decimal(0), m0 - l1, h0 - m1, (h0 - l1) / 2)
    maximum = min(m1 - l0, h1 - m0, (h1 - l0) / 2)
    if minimum > maximum:
        raise ValueError("Student t bounds must be symmetric about the reported mean.")
    if not row.get("sd") and not row.get("sem"):
        return
    lower, upper = Decimal(0), Decimal("Infinity")
    if row.get("sd"):
        sd0, sd1 = _printed_range(row["sd"])
        root = Decimal(n).sqrt()
        lower, upper = sd0 / root, sd1 / root
    if row.get("sem"):
        sem0, sem1 = _printed_range(row["sem"])
        lower, upper = max(lower, sem0), min(upper, sem1)
    if lower > upper:
        raise ValueError("Student t interval requires sem compatible with sd and n.")
    if level is not None:
        critical = _student_value(_student_t(), "isf", (1 - level) / 2, n - 1)
        if lower * Decimal(critical) > maximum or upper * Decimal(critical) < minimum:
            raise ValueError("Student t bounds disagree with ci_level, dispersion and n.")


def student_summary(values: Sequence[float | Fraction], level: float, *, test_zero: bool = False) -> dict[str, Any]:
    """Compute a two-sided t interval and optional tests against zero."""
    n = len(values)
    if n < 2 or not all(math.isfinite(x) for x in values):
        raise ValueError("Provide at least two finite participant values.")
    mean = float(checked_mean(values))
    sd = statistics.stdev(values)
    sem = sd / math.sqrt(n)
    row: dict[str, Any] = {
        "mean": mean, "sd": sd, "sem": sem, "ci_level": level,
        "ci_method": "not_available", "ci_low": "", "ci_high": "",
    }
    if min(values) == max(values):
        return row
    if not sys.float_info.min <= sem < math.inf:
        raise ValueError("Participant standard error is out of range. Rescale the distances.")
    distribution = _student_t()
    df = n - 1
    margin = _student_value(distribution, "isf", (1 - level) / 2, df) * sem
    low, high = mean - margin, mean + margin
    if not -math.inf < low < mean < high < math.inf:
        raise ValueError("Student t bounds are out of range. Check ci_level and the scale of the distances.")
    row.update(ci_method=STUDENT_METHOD, ci_low=low, ci_high=high)
    if test_zero:
        t, dz = mean / sem, mean / sd
        if mean and (t == 0 or dz == 0):
            raise ValueError("Student t statistic or effect size rounded to zero. Check participant values.")
        two = 2 * _student_value(distribution, "sf", abs(t), df)
        greater = _student_value(distribution, "sf", t, df)
        if not math.isfinite(t) or not 0 < two <= 1 or not 0 < greater <= 1:
            raise ValueError("Student t statistic or tail probability is out of range. Check participant values.")
        row.update(t=t, p_two=two, p_one_greater=greater, dz=dz)
    return row


def format_mean_interval(mean: float, low: float, high: float, spec: str) -> tuple[str, str]:
    lower = format(low, spec)
    upper = format(high, spec)
    center = format(mean, spec)
    if (float(lower) >= float(upper)
            or any(x != 0 and float(text) == 0 for x, text in ((low, lower), (high, upper), (mean, center)))
            or (low < mean < high and not float(lower) < float(center) < float(upper))):
        lower, center, upper = str(low), str(mean), str(high)
    return center, f"[{lower}, {upper}]"


def error_lengths(row: Mapping[str, Any], mean: float) -> list[list[float]] | None:
    if row["ci_low"] == "" or row["ci_high"] == "":
        return None
    return [[mean - float(row["ci_low"])], [float(row["ci_high"]) - mean]]
