"""Resolve local FEAT COPEs and the recorded height factors for PSC."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from .featquery import _cope_image, _nifti_input, _number

_COPE_FOLDER = re.compile(r"cope([1-9][0-9]*)\.feat")


def _index(value: int | None, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _image(stem: Path) -> str:
    try:
        return str(_nifti_input(stem))
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Check the image and remove links for {stem}.") from exc


def _metadata(path: Path, *, external: bool) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Expected a separate regular file without links for {path}.")
    if not external:
        return path.read_text(encoding="utf-8")
    # Featquery searches for PPheights by substring and splits shell fields.
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if any(not c.isprintable() and c not in "\n\t" for c in text):
        raise ValueError(f"Use ordinary spaces, tabs and line endings in {path}.")
    if path.name == "design.con" and text.casefold().count("ppheights") != 1:
        raise ValueError("Require one unambiguous /PPheights line in design.con, including title text.")
    return text


def _height(token: str, *, external: bool) -> float:
    if external and re.fullmatch(r"[+-]?0[0-9]+", token):
        raise ValueError("Use unpadded decimal heights for Featquery.")
    return float(_number(token))


def _design(text: str, local_cope: int | None, *, external: bool = False) -> tuple[int, float, str | None, str]:
    """Select a recorded height and check any corroborating VEST evidence."""
    heights = []
    titles = {}
    counts = {}
    matrix = required_effect = False
    rows = width = 0
    index = local_cope or 1
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        key = fields[0]
        if matrix:
            if width and width != len(fields):
                raise ValueError("Inconsistent /Matrix row widths in design.con.")
            weights = [_number(token) for token in fields]
            width = len(fields)
            rows += 1
            if rows == index and not any(weights):
                raise ValueError("The selected contrast has only zero weights.")
        elif key == "/Matrix" and len(fields) == 1:
            matrix = True
        elif key == "/PPheights" and not heights and len(fields) > 1:
            heights = [_height(token, external=external) for token in fields[1:]]
        elif key in ("/NumContrasts", "/NumWaves") and key not in counts and len(fields) == 2:
            if not re.fullmatch("[1-9][0-9]*", fields[1]):
                raise ValueError(f"Invalid {key} in design.con.")
            counts[key] = int(fields[1])
        elif match := re.fullmatch(r"/ContrastName([1-9][0-9]*)", key):
            number = int(match[1])
            title = line.strip()[len(key):].strip()
            if not title or not title.isprintable() or number in titles:
                raise ValueError(f"Invalid or duplicate {key} in design.con.")
            titles[number] = title
        elif key == "/RequiredEffect" and not required_effect and len(fields) > 1:
            required_effect = True
        else:
            raise ValueError(f"Invalid or duplicate design.con field {key}.")
    n = len(heights)
    if not n or counts.get("/NumContrasts", n) != n or any(i > n for i in titles):
        raise ValueError("Provide one /PPheights vector consistent with the design.con contrasts.")
    if matrix and (rows != n or counts.get("/NumWaves", width) != width):
        raise ValueError("The design.con /Matrix dimensions disagree with the local design.")
    evidence = "declared_count" if "/NumContrasts" in counts else "heights_only"
    if matrix:
        evidence = "matrix"
    if local_cope is None and (n != 1 or evidence == "heights_only"):
        raise ValueError("Specify local_cope explicitly without a confirmed single contrast.")
    if index > n or heights[index - 1] <= 0:
        raise ValueError("Choose a local_cope with a positive /PPheights entry.")
    return index, heights[index - 1], titles.get(index), evidence


def _higher_layout(folder: Path, level: str | None, source: str) -> bool:
    parent = _COPE_FOLDER.fullmatch(folder.name)
    in_gfeat = folder.parent.name.endswith(".gfeat")
    if (in_gfeat or level == "fixed_effects") and not parent and re.fullmatch(
        r"cope[\d+._\s-]+(?:[eE][+-]?\d+)?\.feat", folder.name,
    ):
        raise ValueError(f"Use a canonical positive COPE folder number without leading zeros in {folder.name}.")
    standard = parent is not None and in_gfeat
    if standard and level == "run":
        raise ValueError("A .gfeat/copeN.feat path conflicts with level run. Check the FEAT directory.")
    if (standard or level == "fixed_effects") and parent and parent[1] != source:
        raise ValueError(f"Source cope {source} disagrees with {folder.name}. Check the FEAT directory.")
    return standard


def _feat_inputs(
    folder: Path, *, level: str, cope: int | None, local_cope: int | None,
    external_image: str | None = None,
) -> dict[str, Any]:
    """Resolve the source association separately from the local design row."""
    cope = _index(cope, "cope")
    external = external_image is not None
    if local_cope is not None:
        _index(local_cope, "local_cope")
    if not folder.is_dir() or folder.is_symlink() or (folder / "stats").is_symlink():
        raise ValueError("Select a genuine FEAT directory with an unlinked stats directory.")
    if folder.parent.is_symlink() and (
        folder.parent.name.endswith(".gfeat") or folder.parent.resolve().name.endswith(".gfeat")
    ):
        raise ValueError("Select the actual .gfeat directory without links.")
    folder = folder.resolve(strict=True)
    layout = _higher_layout(folder, level, str(cope))

    design = folder / "design.con"
    lower = folder / "design.lcon"
    mean_height = None
    if level == "run":
        if any(part.endswith(".gfeat") for part in folder.parts):
            raise ValueError("Cannot use a .gfeat directory or its contents as a run. Check the model level.")
        for marker in (lower, folder / "design.lev"):
            if marker.is_symlink() or marker.exists():
                raise ValueError(f"Unexpected {marker.name} for a run. Check the model level.")
        if local_cope is not None and local_cope != cope:
            raise ValueError("A run requires local_cope equal to cope.")
        local_cope = cope
        association = "run"
    else:
        if local_cope is None and not layout:
            raise ValueError("Specify local_cope explicitly for this fixed-effects directory.")
        association = "layout" if layout else "declared"
        text = _metadata(lower, external=external)
        try:
            mean_height = _height(text.strip(), external=external)
        except ValueError as exc:
            raise ValueError("Invalid height in design.lcon.") from exc
        if mean_height <= 0:
            raise ValueError("Provide one positive mean contributing-run height in design.lcon.")

    try:
        local_cope, height, title, evidence = _design(_metadata(design, external=external), local_cope, external=external)
    except ValueError as exc:
        raise ValueError(f"Check {design}: {exc}") from exc
    if external_image is not None and _cope_image(external_image)["index"] != str(local_cope):
        raise ValueError("The Featquery image must match the selected local contrast.")
    return {
        "feat_dir": str(folder), "cope": cope, "cope_association": association,
        "local_cope": local_cope, "local_contrast_name": title, "design_evidence": evidence,
        "design_con": str(design), "design_lcon": str(lower) if mean_height is not None else None,
        "estimate": _image(folder / (external_image or f"stats/cope{local_cope}")),
        "baseline": _image(folder / "mean_func"),
        "height": height, "mean_run_height": mean_height,
    }
