"""Local FSL featquery helpers for reusable ROI extraction workflows."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from typing import Any
import math
import os
import re
import subprocess

from ._process import process_returncode


CommandRunner = Callable[[Sequence[str]], Any]

SUPPORTED_FEATQUERY_METRICS = frozenset({"percent_signal_change", "mean_cope", "roi_voxel_count"})

_SAFE_OUTPUT_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_COPE = re.compile(r"((?:stats/)?cope(?P<index>[1-9][0-9]*))(\.nii(?:\.gz)?)?")
_FSL_SUFFIXES = tuple(
    image + compression
    for image in (".nii", ".hdr", ".img")
    for compression in ("", ".gz", ".bz2", ".zst")
)
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class FeatqueryCommandPlan:
    """A shell-safe local featquery command plan."""

    feat_dir: Path
    value_image: str
    output_name: str
    roi_mask_path: Path
    output_dir: Path
    report_path: Path
    metrics: tuple[str, ...]
    include_percent_signal_change: bool
    commands: tuple[tuple[str, ...], ...]
    environment: Mapping[str, str]

    @property
    def command(self) -> tuple[str, ...]:
        """Return the single featquery command argument vector."""

        return self.commands[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feat_dir": str(self.feat_dir),
            "value_image": self.value_image,
            "output_name": self.output_name,
            "roi_mask_path": str(self.roi_mask_path),
            "output_dir": str(self.output_dir),
            "report_path": str(self.report_path),
            "metrics": list(self.metrics),
            "include_percent_signal_change": self.include_percent_signal_change,
            "commands": [list(command) for command in self.commands],
            "environment": dict(self.environment),
        }


@dataclass(frozen=True)
class FeatqueryReport:
    """Parsed values and QC state from one featquery report.txt."""

    report_path: Path | None
    stats_image: str | None = None
    mean_psc: float | None = None
    median_psc: float | None = None
    mean_cope: float | None = None
    median_cope: float | None = None
    max_cope: float | None = None
    roi_voxel_count: int | None = None
    max_voxel_coordinate: tuple[int, int, int] | None = None
    max_mm_coordinate: tuple[float, float, float] | None = None
    warnings: tuple[str, ...] = ()
    qc_flags: tuple[str, ...] = ()
    all_intensities_zero: bool | None = None
    report_sha256: str | None = None
    _psc_range: tuple[float, float] | None = field(default=None, kw_only=True, repr=False, compare=False)

    @property
    def usable(self) -> bool:
        return "ambiguous_report_values" not in self.qc_flags and "missing_report_values" not in self.qc_flags

    def to_dict(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in {
                "report_path": str(self.report_path) if self.report_path is not None else None,
                "stats_image": self.stats_image,
                "mean_psc": self.mean_psc,
                "median_psc": self.median_psc,
                "mean_cope": self.mean_cope,
                "median_cope": self.median_cope,
                "max_cope": self.max_cope,
                "roi_voxel_count": self.roi_voxel_count,
                "all_intensities_zero": self.all_intensities_zero,
                "report_sha256": self.report_sha256,
                "max_voxel_coordinate": self.max_voxel_coordinate,
                "max_mm_coordinate": self.max_mm_coordinate,
                "usable": self.usable,
                "qc_flags": list(self.qc_flags),
                "warnings": list(self.warnings),
            }.items()
            if value is not None
        }


def _cope_image(value_image: str) -> re.Match[str]:
    match = _COPE.fullmatch(value_image) if isinstance(value_image, str) else None
    if not match:
        raise ValueError("Use a relative COPE image such as stats/cope1 or cope1.nii.gz for featquery value_image.")
    return match


def build_featquery_command_plan(
    *,
    feat_dir: str | Path,
    roi_mask_path: str | Path,
    output_name: str,
    value_image: str = "stats/cope1",
    metrics: Sequence[str] = ("mean_cope",),
    include_percent_signal_change: Any | None = None,
    environment: Mapping[str, Any] | None = None,
) -> FeatqueryCommandPlan:
    """Build a featquery command without requiring FSL to be installed."""

    requested = _normalize_metrics(metrics)
    include_psc = _normalize_percent_signal_change_request(
        requested,
        include_percent_signal_change=include_percent_signal_change,
    )
    match = _cope_image(value_image)
    name = output_name
    if (
        not isinstance(name, str) or not _SAFE_OUTPUT_NAME.fullmatch(name)
        or name in {".", ".."} or name.startswith("-")
    ):
        raise ValueError("featquery output_name must be a safe single path segment.")

    for path in (feat_dir, roi_mask_path):
        if not isinstance(path, (str, Path)) or not str(path).strip() or not str(path).isprintable():
            raise ValueError("Supply FEAT directory and mask paths as nonempty text or Path objects.")
    feat = Path(feat_dir).resolve()
    mask = Path(roi_mask_path)
    roi = mask.parent.resolve() / mask.name
    output_dir = feat / name
    for image in (feat / value_image, roi):
        if _conflicts_with_image(output_dir, image):
            raise ValueError(f"Choose a featquery output name separate from the image stem and variants of {image}.")
    # featquery determines eligibility for -p from the operand's trailing digits.
    operand = match[1] if include_psc else value_image
    command_parts = ["featquery", "1", str(feat), "1", operand, name]
    if include_psc:
        command_parts.append("-p")
    command_parts.append(str(roi))
    command = tuple(command_parts)

    env = {str(key): str(value) for key, value in dict(environment or {}).items()}
    return FeatqueryCommandPlan(
        feat_dir=feat,
        value_image=value_image,
        output_name=name,
        roi_mask_path=roi,
        output_dir=output_dir,
        report_path=output_dir / "report.txt",
        metrics=requested,
        include_percent_signal_change=include_psc,
        commands=(command,),
        environment=env,
    )


def execute_featquery_command_plan(
    plan: FeatqueryCommandPlan,
    *,
    runner: CommandRunner | None = None,
) -> Path:
    """Execute a featquery command plan and return the expected report path."""

    report = _run_featquery_report(plan, runner=runner)
    if not report.usable:
        raise ValueError("Unusable featquery report. " + " ".join(report.warnings))
    return plan.report_path


def _image_stem(path: Path) -> Path:
    return path.with_name(re.sub(r"\.nii(?:\.gz)?$", "", path.name))


def _conflicts_with_image(output: Path, image: Path) -> bool:
    # A new directory can become a competing FSL lookup even on a later query.
    output = Path(str(output).casefold())
    image = Path(str(image).casefold())
    if image.parent != output.parent:
        return image.is_relative_to(output)
    stem = _image_stem(image).name
    return any(output.name == stem + suffix for suffix in ("", *_FSL_SUFFIXES))


def _nifti_input(path: Path) -> Path:
    stem = _image_stem(path)
    if stem == path and path.name.lower().endswith(_FSL_SUFFIXES):
        raise ValueError(f"Unsupported featquery input {path}. Select a .nii or .nii.gz image.")
    if stem.is_symlink() or stem.exists():
        raise ValueError(f"Ambiguous featquery input. Move the competing extensionless path {stem}.")
    choices = (Path(f"{stem}{suffix}") for suffix in _FSL_SUFFIXES)
    found = [item for item in choices if item.is_symlink() or item.exists()]
    if len(found) != 1 or path not in (stem, found[0]) or not found[0].name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"Keep one matching .nii or .nii.gz image for {path}. Check for missing or competing files.")
    image = found[0]
    if image.resolve(strict=True) != image or not image.is_file() or not image.stat().st_size:
        raise ValueError(f"Expected a nonempty regular NIfTI file without links for {path}.")
    return image


def _report_bytes(path: Path) -> bytes:
    if (
        path.parent.is_symlink() or path.parent.resolve(strict=True) != path.parent
        or path.lstat().st_nlink != 1 or path.is_symlink() or not path.is_file()
    ):
        raise ValueError(f"Expected a regular featquery report without links at {path}.")
    data = path.read_bytes()
    if not data.strip():
        raise ValueError(f"Empty featquery report at {path}.")
    return data


def _run_featquery_report(
    plan: FeatqueryCommandPlan, *, runner: CommandRunner | None = None,
    required_metrics: Sequence[str] | None = None,
    zero_cope: bool = False,
) -> FeatqueryReport:
    """Run one checked invocation. Managed callers apply their own report QC policy."""
    expected = build_featquery_command_plan(
        feat_dir=plan.feat_dir, value_image=plan.value_image, output_name=plan.output_name,
        roi_mask_path=plan.roi_mask_path, metrics=plan.metrics, environment=plan.environment,
    )
    if plan != expected or plan.include_percent_signal_change is not expected.include_percent_signal_change:
        raise ValueError("Inconsistent featquery plan. Rebuild the command before executing.")
    if plan.output_dir.is_symlink() or plan.output_dir.exists():
        raise FileExistsError(f"Choose a fresh featquery output name. Already occupied: {plan.output_dir}")
    image = _nifti_input(plan.feat_dir / plan.value_image)
    mask = _nifti_input(plan.roi_mask_path)
    if image.samefile(mask):
        raise ValueError("Select a separate ROI mask and COPE image.")
    command_runner = _subprocess_runner(plan.environment) if runner is None else runner
    status = process_returncode(command_runner(plan.command), plan.command)
    if status:
        raise subprocess.CalledProcessError(status, plan.command)

    data = _report_bytes(plan.report_path)
    report = _parse_report(
        data.decode("utf-8"), report_path=plan.report_path,
        required_metrics=plan.metrics if required_metrics is None else required_metrics,
        expected_image=str(image.relative_to(plan.feat_dir)),
        zero_cope=zero_cope,
    )
    return replace(report, report_sha256=sha256(data).hexdigest())


def parse_featquery_report(
    report_path: str | Path,
    *,
    required_metrics: Sequence[str] = (),
) -> FeatqueryReport:
    """Parse an FSL featquery report.txt file."""

    path = Path(report_path)
    return parse_featquery_report_text(
        path.read_text(encoding="utf-8"),
        report_path=path,
        required_metrics=required_metrics,
    )


def parse_featquery_report_text(
    text: str,
    *,
    report_path: str | Path | None = None,
    required_metrics: Sequence[str] = (),
) -> FeatqueryReport:
    """Parse featquery report text while preserving ambiguous or missing values."""

    return _parse_report(text, report_path=report_path, required_metrics=required_metrics)


def _parse_report(
    text: str, *, report_path: str | Path | None, required_metrics: Sequence[str],
    expected_image: str | None = None, zero_cope: bool = False,
) -> FeatqueryReport:
    requested = _normalize_metrics(required_metrics) if required_metrics else ()
    psc = "percent_signal_change" in requested and "mean_cope" not in requested
    state: dict[str, Any] = {}
    warnings: list[str] = []
    flags: set[str] = set()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    try:
        if not lines:
            warnings.append("Empty featquery report.")
        elif _COPE.fullmatch(lines[0].split()[0]) or lines[0][0] in "0123456789":
            if len(lines) != 1:
                raise ValueError("Expected one featquery image row without duplicate or mixed results.")
            state = _result_row(lines[0], psc, expected_image)
        else:
            for line in lines:
                field, token = _labeled_value(line)
                if field in state:
                    raise ValueError(f"Repeated featquery report value for {field}.")
                if expected_image is not None and field.endswith("_cope" if psc else "_psc"):
                    raise ValueError(f"Reported {field} does not match the requested featquery conversion.")
                state[field] = _count(token) if field == "roi_voxel_count" else _number(token)
            if "max_cope" in state:
                for field in ("mean_cope", "median_cope"):
                    if field in state and state[field] > state["max_cope"]:
                        raise ValueError(f"Reported {field} exceeds the maximum COPE.")
            state = {k: float(v) if isinstance(v, Decimal) else v for k, v in state.items()}
    except ValueError as exc:
        warnings.append(str(exc))
        flags.add("ambiguous_report_values")
        state.clear()

    # Only managed PSC also checks the returned mask against independent support.
    if state.get("roi_voxel_count") == 0 and not (psc and zero_cope and state.get("all_intensities_zero")):
        warnings.append("The report has zero voxels. Check mask coverage and image support before using estimates.")
        flags.add("ambiguous_report_values")
        for field in ("mean_psc", "median_psc", "mean_cope", "median_cope", "max_cope"):
            state.pop(field, None)
    fields = {"percent_signal_change": "mean_psc", "mean_cope": "mean_cope", "roi_voxel_count": "roi_voxel_count"}
    missing = [fields[m] for m in requested if fields[m] not in state]
    if missing:
        warnings.append(f"Missing requested featquery report value(s): {', '.join(missing)}.")
    if missing or not state:
        flags.add("missing_report_values")
    return FeatqueryReport(
        report_path=Path(report_path) if report_path is not None else None,
        warnings=tuple(warnings), qc_flags=tuple(sorted(flags)) or ("pass",), **state,
    )


def _normalize_metrics(metrics: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(metrics, (tuple, list)) or not metrics or not all(isinstance(m, str) for m in metrics):
        raise ValueError("At least one featquery metric must be requested.")
    requested = tuple(metrics)
    unknown = sorted(set(requested) - SUPPORTED_FEATQUERY_METRICS)
    if unknown:
        raise ValueError(f"Unsupported featquery metric(s): {', '.join(unknown)}.")
    return requested


def _normalize_percent_signal_change_request(
    metrics: Sequence[str],
    *,
    include_percent_signal_change: Any | None,
) -> bool:
    metric_requested = "percent_signal_change" in metrics
    raw_requested = "mean_cope" in metrics
    explicit = _optional_bool(include_percent_signal_change, label="include_percent_signal_change")
    include_psc = metric_requested if explicit is None else explicit
    if metric_requested and explicit is False:
        raise ValueError("percent_signal_change requires FSL featquery -p; remove include_percent_signal_change: false.")
    if include_psc and raw_requested:
        raise ValueError(
            "FSL featquery raw COPE and percent signal change require separate extraction targets because PSC uses the -p conversion flag."
        )
    if include_psc and not metric_requested:
        raise ValueError("include_percent_signal_change requires the percent_signal_change metric.")
    return include_psc


def _optional_bool(value: Any | None, *, label: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{label} must be a boolean value.")


def _subprocess_runner(environment: Mapping[str, str]) -> CommandRunner:
    def _run(command: Sequence[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(part) for part in command],
            check=True,
            env={**os.environ, **dict(environment)} if environment else None,
        )

    return _run


def _number(token: str) -> Decimal:
    if _NUMBER.fullmatch(token):
        try:
            value = Decimal(token)
            converted = float(value)
            if math.isfinite(converted) and (converted or not value):
                return value
        except InvalidOperation:
            pass
    raise ValueError(f"Invalid or unrepresentable featquery number {token!r}.")


def _count(token: str) -> int:
    if not re.fullmatch("[0-9]+", token):
        raise ValueError("Expected a nonnegative integer featquery voxel count.")
    return int(token)


_LABELS = {
    **{f"{stat} {unit}": f"{stat}_psc" for stat in ("mean", "median")
       for unit in ("psc", "% signal change", "percent signal change")},
    **{f"{stat} {unit}".strip(): f"{stat}_cope" for stat in ("mean", "median", "max")
       for unit in ("", "cope", "value", "intensity")},
    **{label: "roi_voxel_count" for label in (
        "nvox", "nvoxels", "voxels", "number of voxels", "voxel count", "roi voxel count",
    )},
}


def _labeled_value(line: str) -> tuple[str, str]:
    parts = re.split(r"[:=]", line, maxsplit=1) if ":" in line or "=" in line else line.rsplit(None, 1)
    if len(parts) == 2:
        label = " ".join(parts[0].lower().replace("_", " ").split())
        field = _LABELS.get(label.replace("maximum", "max"))
        if field:
            return field, parts[1].strip()
    raise ValueError(f"Expected one named featquery value per line. Check {line!r}.")


def _result_row(line: str, psc: bool, expected_image: str | None) -> dict[str, Any]:
    tokens = line.split()
    if tokens[0] == "1":
        tokens = tokens[1:]
    elif expected_image is not None:
        raise ValueError("A single-image featquery command requires FEAT index 1.")
    lengths = (12, 15) if expected_image is not None else (8, 9, 12, 15)
    if len(tokens) not in lengths:
        raise ValueError("Incomplete or extra featquery statistics or coordinates.")
    image, count, *values = tokens
    if not _COPE.fullmatch(image):
        raise ValueError(f"Expected a featquery COPE image. Check {image!r}.")
    if expected_image is not None and image not in (expected_image, expected_image.split(".")[0]):
        raise ValueError(f"Expected {expected_image} in the featquery report. Found {image!r}.")
    intensity = [_number(token) for token in values[:7]]
    low, p10, mean, median, p90, high, *sd = intensity
    if not low <= mean <= high or not low <= p10 <= median <= p90 <= high or (sd and sd[0] < 0):
        raise ValueError("Inconsistent featquery intensity range, percentiles or standard deviation.")
    state = {
        "stats_image": image,
        "roi_voxel_count": _count(count),
        "mean_psc" if psc else "mean_cope": float(mean),
        "median_psc" if psc else "median_cope": float(median),
        "all_intensities_zero": not any(intensity),
    }
    if psc and expected_image is not None:
        state["_psc_range"] = (float(low), float(high))
    elif not psc:
        state["max_cope"] = float(high)
    if len(values) >= 10:
        if not all(re.fullmatch(r"\+?[0-9]+(?:\.0+)?", token) for token in values[7:10]):
            raise ValueError("Expected three nonnegative integer maximum voxel coordinates.")
        state["max_voxel_coordinate"] = tuple(int(token.partition(".")[0]) for token in values[7:10])
    if len(values) == 13:
        state["max_mm_coordinate"] = tuple(float(_number(token)) for token in values[10:])
    return state
