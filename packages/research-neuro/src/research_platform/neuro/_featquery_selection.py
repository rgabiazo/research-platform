"""Resolve managed Featquery selectors before expanding commands."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re
from typing import Any, NamedTuple

from .fsl._psc import _COPE_FOLDER
from .fsl.featquery import _cope_image, _optional_bool


_IDS = ("source_contrast", "contrast_id", "contrast")
_ALIASES = ("alias", "compact_alias", "filename_alias", "bids_alias")
_NUMBERS = ("cope", "cope_number")
_LISTS = ("contrasts", "source_contrasts")
_PARALLEL = ("copes", "cope_numbers")
_SELECTION = {*_IDS, *_NUMBERS, *_LISTS, *_PARALLEL}
_BLOCKS = ("featquery", "fsl", "backend_settings", "fsl_featquery")
_CONVERSION = "include_percent_signal_change"
_UNSUPPORTED = {
    "run", "runs", "run_id", "run_ids", "scaling", "height", "mean_run_height",
    "estimate", "baseline", "effective_height", "invalid_voxels",
}
_TARGET_ONLY = {
    *_UNSUPPORTED, *_BLOCKS, "level", "local_cope", "metrics", "inputs",
    "feat_dir", "feat_dirs", "cope_dir", "cope_dirs", "feat_dir_pattern", "cope_dir_pattern",
    "value_image", "value_image_path",
}


class Contrast(NamedTuple):
    source_contrast: str
    cope: str
    desc: str
    fields: Mapping[str, Any]


def _number(value: Any) -> str:
    if type(value) not in (int, str) or not re.fullmatch(r"[1-9][0-9]*", str(value)):
        raise ValueError("Use a positive COPE number such as 2 or '2'.")
    return str(value)


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value or not value.isprintable() or value.strip() != value:
        raise ValueError("Use a nonempty contrast ID or description without surrounding whitespace.")
    return value


def _one(fields: Mapping[str, Any], keys: tuple[str, ...], *, number: bool = False) -> str:
    parse = _number if number else _text
    values = {parse(fields[key]) for key in keys if key in fields}
    if len(values) != 1:
        raise ValueError(f"Specify one consistent Featquery {' or '.join(keys)}.")
    return values.pop()


def _contrast(item: Mapping[str, Any]) -> Contrast:
    misplaced = item.keys() & (_TARGET_ONLY | {*_LISTS, *_PARALLEL, _CONVERSION})
    if misplaced:
        raise ValueError(f"Remove {sorted(misplaced)} from the contrast. Use separate Featquery targets.")
    name = _one(item, ("id", "name", *_IDS))
    if any(key in item for key in _ALIASES):
        _one(item, _ALIASES)
    desc = _one(item, ("desc", "contrast_desc")) if item.keys() & {"desc", "contrast_desc"} else name
    return Contrast(name, _one(item, _NUMBERS, number=True), desc, item)


def _contrasts(scope: Mapping[str, Any]) -> list[Contrast]:
    lists = [scope[key] for key in _LISTS if key in scope]
    parallel = [scope[key] for key in _PARALLEL if key in scope]
    if not lists and not parallel:
        name = _one(scope, _IDS)
        return [Contrast(name, _one(scope, _NUMBERS, number=True), name, {})]
    if len(lists) != 1 or len(parallel) > 1 or scope.keys() & {*_IDS, *_NUMBERS}:
        raise ValueError("Choose one contrasts list or one source_contrast and cope pair per scope.")
    items = lists[0]
    if not isinstance(items, list) or not items:
        raise ValueError("Supply a nonempty Featquery contrasts list.")
    if parallel:
        numbers = parallel[0]
        if not isinstance(numbers, list) or len(items) != len(numbers) or not all(isinstance(i, str) for i in items):
            raise ValueError("Pair contrast names with an equal-length copes list, or use id and cope mappings.")
        selected = [Contrast(_text(name), _number(number), name, {}) for name, number in zip(items, numbers)]
    else:
        if not all(isinstance(item, Mapping) for item in items):
            raise ValueError("Give each contrast an id and cope, or pair names with a copes list.")
        selected = [_contrast(item) for item in items]
    if len({item.source_contrast for item in selected}) != len(selected):
        raise ValueError("Use distinct Featquery contrast IDs within a target.")
    return selected


def contrasts(
    common: Mapping[str, Any], target: Mapping[str, Any], *, required: bool = True,
) -> list[Contrast]:
    selected = []
    for scope in (common, target):
        if scope.keys() & _SELECTION:
            selected = _contrasts(scope)
    if required and not selected:
        raise ValueError("fsl_featquery extraction requires contrasts or source_contrast plus cope_number.")
    return selected


def options(common: Mapping[str, Any], target: Mapping[str, Any]) -> tuple[str | None, str | None, bool | None]:
    level = local = convert = None
    for scope in (common, target):
        if unsupported := scope.keys() & _UNSUPPORTED:
            raise ValueError(f"Remove unsupported Featquery settings {sorted(unsupported)}. Select FEAT paths and metrics.")
        if "level" in scope:
            level = scope["level"]
            if level not in ("run", "fixed_effects"):
                raise ValueError("Use Featquery level run or fixed_effects.")
        if "local_cope" in scope:
            local = _number(scope["local_cope"])
        for key in ("outputs", "runtime", "entities", "bids_entities", "roi_masks", "masks"):
            block = scope.get(key)
            items = block if isinstance(block, list) else (block,)
            if any(isinstance(item, Mapping) and _CONVERSION in item for item in items):
                raise ValueError(f"Move {_CONVERSION} from {key} to the Featquery target.")
        declarations = [scope]
        for key in _BLOCKS:
            if key not in scope:
                continue
            block = scope[key]
            if not isinstance(block, Mapping) or block.keys() & (_TARGET_ONLY | _SELECTION):
                raise ValueError(f"Use a {key} mapping. Put Featquery selectors and metrics on the target.")
            declarations.append(block)
        flags = {_optional_bool(d[_CONVERSION], label=_CONVERSION) for d in declarations if _CONVERSION in d}
        if flags:
            if None in flags or len(flags) != 1:
                raise ValueError(f"Specify one consistent boolean {_CONVERSION} or omit it.")
            convert = flags.pop()
    return level, local, convert


def bind_cope(
    folder: Path, image: str | None, source: str, *, level: str | None, local: str | None,
) -> dict[str, str]:
    """Bind the rendered operand without assuming that a layout proves a model."""
    parent = _COPE_FOLDER.fullmatch(folder.name)
    in_gfeat = folder.parent.name.endswith(".gfeat")
    if (in_gfeat or level == "fixed_effects") and not parent and re.fullmatch(
        r"cope[\d+._\s-]+(?:[eE][+-]?\d+)?\.feat", folder.name,
    ):
        raise ValueError(f"Use a canonical positive COPE folder number without leading zeros in {folder.name}.")
    standard = parent is not None and in_gfeat
    if standard and level == "run":
        raise ValueError("A .gfeat/copeN.feat path conflicts with level run. Check the FEAT directory.")
    higher = standard or level == "fixed_effects"
    if higher:
        if parent and parent[1] != source:
            raise ValueError(f"Source cope {source} disagrees with {folder.name}. Check the FEAT directory.")
        if not standard and local is None:
            raise ValueError("Specify local_cope for fixed effects outside the .gfeat/copeN.feat layout.")
        if image is None and local is None:
            raise ValueError("Select a local_cope or value_image explicitly for a higher-level FEAT directory.")
    if image is None:
        image = f"stats/cope{local or source}"
    index = _cope_image(image)["index"]
    if local is not None and local != index:
        raise ValueError(f"local_cope {local} disagrees with value_image {image}.")
    if not higher and index != source:
        raise ValueError(f"Run value_image {image} must match source cope {source}. Check level and local_cope.")
    return {
        "value_image": image,
        "local_cope": index,
        "level": level or ("higher_level" if standard else "run"),
        "level_source": "declared" if level else ("layout" if standard else "assumed"),
    }
