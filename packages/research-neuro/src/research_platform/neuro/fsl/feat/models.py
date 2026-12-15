"""First-level FEAT models and FSF rendering."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
from typing import Any, TextIO

from .authoring import FSF_TEXT_RULE, is_fsf_literal, require_valid_model
from .settings import design_settings, nonzero_significand, validate_design_tr, validate_volume_count


@dataclass(frozen=True)
class FeatContrast:
    name: str
    weights: list[float]


@dataclass(frozen=True)
class FeatFirstLevelModel:
    name: str
    ev_order: list[str]
    derivative_on: list[str]
    contrasts: list[FeatContrast]
    nonconvolved: list[str] = field(default_factory=list)

    def real_ev_count(self, empty_evs: list[str]) -> int:
        return len(self.ev_order) + len(set(self.derivative_on).difference(empty_evs))


@dataclass(frozen=True)
class FeatFirstLevelPlan:
    row: dict[str, str]
    entities: dict[str, str]
    bids_base: str
    bold_path: Path
    confounds_path: Path | None
    ev_paths_by_name: dict[str, Path]
    missing_evs: list[str]
    out_dir: Path
    fsf_path: Path
    empty_evs: list[str] = field(default_factory=list)
    nvols: int | None = None
    tr: float | None = None


def load_model_spec(model_ref: str, payload: dict[str, Any]) -> FeatFirstLevelModel:
    require_valid_model(model_ref, payload)
    return FeatFirstLevelModel(
        name=model_ref,
        ev_order=list(payload["ev_order"]),
        derivative_on=list(payload.get("derivative_on", [])),
        nonconvolved=list(payload.get("nonconvolved", [])),
        contrasts=[
            FeatContrast(item["name"], [float(weight) for weight in item["weights"]])
            for item in payload["contrasts"]
        ],
    )


def _fsf_path(field: str, path: Path) -> str:
    value = str(path)
    if not is_fsf_literal(value):
        raise ValueError(f"Unsupported FSF {field} path. {FSF_TEXT_RULE}")
    return f'"{value}"'


def render_first_level_fsf(
    *,
    model: FeatFirstLevelModel,
    plan: FeatFirstLevelPlan,
    tr: float,
    npts: int,
    settings: dict[str, Any],
) -> str:
    # Direct callers can construct a model or mutate its lists after loading.
    model = load_model_spec(model.name, asdict(model))
    parsed = design_settings(settings)
    validate_design_tr(tr, parsed["tr"])
    validate_volume_count(npts, parsed["delete_vols"])
    version = _feat_header_version()
    evs_orig = len(model.ev_order)
    derivative_on = set(model.derivative_on)
    nonconvolved = set(model.nonconvolved)
    empty_evs = set(plan.empty_evs)
    evs_real = model.real_ev_count(plan.empty_evs)
    ncon = len(model.contrasts)

    lines: list[str] = [
        "# FEAT version number",
        f"set fmri(version) {version}",
        "set fmri(inmelodic) 0",
        "set fmri(level) 1",
        "set fmri(analysis) 7",
        "set fmri(relative_yn) 0",
        "set fmri(help_yn) 1",
        "set fmri(featwatcher_yn) 1",
        "set fmri(sscleanup_yn) 0",
        f"set fmri(outputdir) {_fsf_path('output directory', plan.out_dir)}",
        f"set fmri(tr) {tr}",
        f"set fmri(npts) {npts}",
        f"set fmri(ndelete) {parsed['delete_vols']}",
        "set fmri(tagfirst) 1",
        "set fmri(multiple) 1",
        "set fmri(inputtype) 2",
        "set fmri(filtering_yn) 1",
        "set fmri(brain_thresh) 10",
        "set fmri(critical_z) 5.3",
        "set fmri(noise) 0.66",
        "set fmri(noisear) 0.34",
        f"set fmri(mc) {parsed['mc']}",
        "set fmri(sh_yn) 0",
        "set fmri(regunwarp_yn) 0",
        "set fmri(gdc) \"\"",
        "set fmri(dwell) 0.0",
        "set fmri(te) 0.0",
        "set fmri(signallossthresh) 10",
        "set fmri(unwarp_dir) y-",
        f"set fmri(st) {parsed['slice_timing']}",
        "set fmri(st_file) \"\"",
        f"set fmri(bet_yn) {parsed['bet']}",
        f"set fmri(smooth) {parsed['smooth_mm']}",
        f"set fmri(norm_yn) {parsed['norm']}",
        "set fmri(perfsub_yn) 0",
        "set fmri(temphp_yn) 1",
        "set fmri(templp_yn) 0",
        "set fmri(melodic_yn) 0",
        "set fmri(stats_yn) 1",
        f"set fmri(prewhiten_yn) {parsed['prewhiten']}",
        "set fmri(motionevs) 0",
        "set fmri(motionevsbeta) \"\"",
        "set fmri(scriptevsbeta) \"\"",
        "set fmri(robust_yn) 0",
        "set fmri(mixed_yn) 2",
        "set fmri(randomisePermutations) 5000",
        f"set fmri(evs_orig) {evs_orig}",
        f"set fmri(evs_real) {evs_real}",
        "set fmri(evs_vox) 0",
        "set fmri(con_mode_old) orig",
        "set fmri(con_mode) orig",
        f"set fmri(ncon_orig) {ncon}",
        f"set fmri(ncon_real) {ncon}",
        "set fmri(nftests_orig) 0",
        "set fmri(nftests_real) 0",
        "set fmri(constcol) 0",
        "set fmri(poststats_yn) 1",
        "set fmri(threshmask) \"\"",
        "set fmri(thresh) 3",
        "set fmri(prob_thresh) 0.05",
        "set fmri(z_thresh) 3.1",
        "set fmri(zdisplay) 0",
        "set fmri(zmin) 2",
        "set fmri(zmax) 8",
        "set fmri(rendertype) 1",
        "set fmri(bgimage) 1",
        "set fmri(tsplot_yn) 1",
        "set fmri(reginitial_highres_yn) 0",
        "set fmri(reginitial_highres_search) 90",
        "set fmri(reginitial_highres_dof) 3",
        "set fmri(reghighres_yn) 0",
        "set fmri(reghighres_search) 90",
        "set fmri(reghighres_dof) BBR",
        "set fmri(regstandard_yn) 0",
        "set fmri(alternateReference_yn) 0",
        "set fmri(regstandard) \"\"",
        "set fmri(regstandard_search) 90",
        "set fmri(regstandard_dof) 12",
        "set fmri(regstandard_nonlinear_yn) 0",
        "set fmri(regstandard_nonlinear_warpres) 10",
        f"set fmri(paradigm_hp) {parsed['hpf']}",
        "set fmri(fnirt_config) \"T1_2_MNI152_2mm\"",
        "set fmri(ncopeinputs) 0",
        f"set feat_files(1) {_fsf_path('BOLD', plan.bold_path)}",
    ]

    if plan.confounds_path is not None:
        lines.extend(
            [
                "set fmri(confoundevs) 1",
                f"set confoundev_files(1) {_fsf_path('confounds', plan.confounds_path)}",
            ]
        )
    else:
        lines.append("set fmri(confoundevs) 0")

    for index, ev_name in enumerate(model.ev_order, start=1):
        ev_path = plan.ev_paths_by_name.get(ev_name)
        ev_is_empty = ev_name in empty_evs
        conv_code = 0 if ev_is_empty or ev_name in nonconvolved else 3
        lines.extend(
            [
                f"set fmri(evtitle{index}) \"{ev_name}\"",
                f"set fmri(shape{index}) {10 if ev_is_empty else 3}",
                f"set fmri(convolve{index}) {conv_code}",
                f"set fmri(convolve_phase{index}) 0",
                f"set fmri(tempfilt_yn{index}) 1",
                f"set fmri(deriv_yn{index}) {1 if ev_name in derivative_on and not ev_is_empty else 0}",
                f"set fmri(skip{index}) 0",
                f"set fmri(off{index}) 0",
                f"set fmri(on{index}) 0",
                f"set fmri(phase{index}) 0",
                f"set fmri(stop{index}) -1",
                f"set fmri(gammasigma{index}) 3",
                f"set fmri(gammadelay{index}) 6",
                f"set fmri(ortho{index}.0) 0",
            ]
        )
        if not ev_is_empty and ev_path is not None:
            lines.append(f"set fmri(custom{index}) {_fsf_path(ev_name + ' EV', ev_path)}")
        for other_index in range(1, evs_orig + 1):
            lines.append(f"set fmri(ortho{index}.{other_index}) 0")

    for contrast_index, contrast in enumerate(model.contrasts, start=1):
        lines.extend(
            [
                f"set fmri(conpic_real.{contrast_index}) 1",
                f"set fmri(conname_real.{contrast_index}) \"{contrast.name}\"",
                f"set fmri(conpic_orig.{contrast_index}) 1",
                f"set fmri(conname_orig.{contrast_index}) \"{contrast.name}\"",
            ]
        )
        real_weights: list[float] = []
        for ev_index, weight in enumerate(contrast.weights, start=1):
            lines.append(f"set fmri(con_orig{contrast_index}.{ev_index}) {weight}")
            real_weights.append(weight)
            ev_name = model.ev_order[ev_index - 1]
            if ev_name in derivative_on and ev_name not in empty_evs:
                real_weights.append(0.0)
        for ev_index, weight in enumerate(real_weights, start=1):
            lines.append(f"set fmri(con_real{contrast_index}.{ev_index}) {weight}")

    lines.append("set fmri(conmask_zerothresh_yn) 0")
    for contrast_index in range(1, ncon + 1):
        lines.append(f"set fmri(conmask{contrast_index}_{contrast_index}) 0")

    lines.extend(
        [
            "set fmri(alternative_mask) \"\"",
            "set fmri(init_initial_highres) \"\"",
            "set fmri(init_highres) \"\"",
            "set fmri(init_standard) \"\"",
            f"set fmri(overwrite_yn) {1 if settings.get('overwrite_design') else 0}",
            "",
        ]
    )
    return "\n".join(lines)


_INVALID_NUMERIC_TEXT = re.compile(r"[^0-9.+\-eE \t\v\f\r\n]")


def _numeric_shape(
    stream: TextIO, *, columns: int | None = None, events: bool = False, first_line: int = 1,
) -> tuple[int, int]:
    """Return row and column counts after checking each token without retaining the matrix."""
    count = 0
    for line_number, line in enumerate(stream, first_line):
        # Screen a row once. float() also accepts underscores and non-ASCII digits.
        if _INVALID_NUMERIC_TEXT.search(line):
            raise ValueError(f"Line {line_number} must contain only ASCII decimal numbers and whitespace.")
        tokens = line.split()
        if not tokens:
            continue
        if columns is None:
            columns = len(tokens)
        if len(tokens) != columns:
            raise ValueError(f"Line {line_number} has {len(tokens)} columns. Expected {columns}.")
        for column, token in enumerate(tokens, 1):
            try:
                value = float(token)
            except ValueError as exc:
                raise ValueError(f"Invalid number at line {line_number}, column {column}.") from exc
            if not math.isfinite(value) or (value == 0 and nonzero_significand(token)):
                raise ValueError(f"Number out of range at line {line_number}, column {column}.")
            if events and column == 2 and value < 0:
                raise ValueError(f"Negative duration at line {line_number}.")
        count += 1
    return count, columns or 0


def count_feat_events(path: Path) -> int:
    """Count validated FEAT onset, duration and amplitude rows."""
    try:
        with path.open(encoding="utf-8") as stream:
            rows, _ = _numeric_shape(stream, columns=3, events=True)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid 3-column EV file {path}: {exc}") from exc
    return rows


def inspect_ev_files(
    ev_paths_by_name: dict[str, Path], *, ev_order: list[str], allow_empty: bool,
) -> tuple[list[str], list[str]]:
    empty: list[str] = []
    problems: list[str] = []
    for name in ev_order:
        path = ev_paths_by_name.get(name)
        if path is None or not path.is_file():
            problems.append(f"Missing EV file for {name}.")
            continue
        try:
            rows = count_feat_events(path)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if rows == 0:
            if allow_empty:
                empty.append(name)
            else:
                problems.append(f"EV file is empty: {path}")
    return empty, problems


def validate_ev_files(ev_paths_by_name: dict[str, Path], *, ev_order: list[str]) -> list[str]:
    _, problems = inspect_ev_files(ev_paths_by_name, ev_order=ev_order, allow_empty=False)
    return problems


def validated_confound_width(confounds_path: Path | None, *, npts: int) -> int:
    if confounds_path is None:
        return 0
    if not confounds_path.is_file():
        raise ValueError(f"Confounds file is missing: {confounds_path}")
    try:
        with confounds_path.open(encoding="utf-8") as stream:
            rows, columns = _numeric_shape(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid confounds file {confounds_path}: {exc}") from exc
    if not rows or rows != npts:
        raise ValueError(f"Confounds rows ({rows}) must match the retained volumes ({npts}): {confounds_path}")
    return columns


def validate_confounds_rows(confounds_path: Path | None, *, npts: int) -> tuple[bool, str | None]:
    try:
        validated_confound_width(confounds_path, npts=npts)
    except ValueError as exc:
        return False, str(exc)
    return True, None


def feat_results_complete(out_dir: Path) -> bool:
    if not out_dir.exists():
        return False
    if not (out_dir / "design.fsf").exists():
        return False
    if (out_dir / "filtered_func_data.nii.gz").exists():
        return True
    stats_dir = out_dir / "stats"
    if stats_dir.exists():
        for filename in ("pe1.nii.gz", "cope1.nii.gz", "zstat1.nii.gz"):
            if (stats_dir / filename).exists():
                return True
    return (out_dir / "report.html").exists()


def _check_design_matrix(path: Path, expected_points: int | None, expected_waves: int | None) -> None:
    entry = path.lstat()
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ValueError(f"Expected a newly generated regular design matrix: {path.name}")
    sizes: dict[str, int] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            key = fields[0]
            if key == "/Matrix":
                if len(fields) != 1:
                    raise ValueError("Expected /Matrix on its own line.")
                break
            if key in ("/NumWaves", "/NumPoints"):
                if key in sizes or len(fields) != 2 or not re.fullmatch(r"[0-9]+", fields[1]):
                    raise ValueError(f"Invalid or duplicate {key} in design matrix.")
                sizes[key] = int(fields[1])
        else:
            raise ValueError("Missing /Matrix in design matrix.")
        if not sizes.get("/NumWaves") or not sizes.get("/NumPoints"):
            raise ValueError("Design matrix requires positive /NumWaves and /NumPoints.")
        points = sizes["/NumPoints"]
        if expected_points is not None and points != expected_points:
            raise ValueError(f"Design /NumPoints ({points}) must match the retained volumes ({expected_points}).")
        waves = sizes["/NumWaves"]
        if expected_waves is not None and waves != expected_waves:
            raise ValueError(f"Design /NumWaves ({waves}) must match EV and confound columns ({expected_waves}).")
        rows, _ = _numeric_shape(stream, columns=waves, first_line=line_number + 1)
        if rows != points:
            raise ValueError(f"Design matrix rows ({rows}) must match /NumPoints ({points}).")


def preflight_feat_model(
    fsf_path: Path, *, fsf_text: str | None = None, confounds_path: Path | None = None,
    expected_points: int | None = None, expected_waves: int | None = None,
) -> tuple[bool, str]:
    feat_model_path = shutil.which("feat_model")
    if not feat_model_path:
        return True, "feat_model not found on the planning host, skipping preflight."

    try:
        # feat_model writes matrices and other sidecars beside its design.
        with tempfile.TemporaryDirectory(prefix="feat-model-") as scratch:
            design = Path(scratch) / f"{fsf_path.stem}.fsf"
            if fsf_text is None:
                shutil.copyfile(fsf_path, design)
            else:
                design.write_text(fsf_text, encoding="utf-8")
            command = [feat_model_path, design.stem]
            if confounds_path is not None:
                command.append(str(confounds_path.resolve()))
            completed = subprocess.run(command, cwd=design.parent, check=False, capture_output=True, text=True)
            if completed.returncode != 0:
                tail = "\n".join((completed.stderr or completed.stdout or "").strip().splitlines()[-12:])
                return False, f"feat_model exited with code {completed.returncode}.\n{tail}"
            _check_design_matrix(design.with_suffix(".mat"), expected_points, expected_waves)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        return False, f"feat_model preflight failed: {exc}"
    return True, "Host feat_model generated a finite matrix of the declared shape for the supplied inputs."


def write_text_file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _feat_header_version() -> str:
    try:
        fsl_dir = os.environ.get("FSLDIR")
        if fsl_dir:
            version_file = Path(fsl_dir) / "etc" / "fslversion"
            if version_file.exists():
                match = re.search(r"(\d+\.\d+)", version_file.read_text(encoding="utf-8"))
                if match:
                    return f"{float(match.group(1)):.2f}"
    except Exception:
        pass
    return "6.00"
