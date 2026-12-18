"""Metadata-only parsing helpers for FSL FEAT ``design.fsf`` files.

The helpers in this module intentionally parse only FEAT design metadata. They
do not run FSL, discover FEAT directories, check PE images, inspect NIfTI data,
or import optional neuroimaging dependencies.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from itertools import islice
from pathlib import Path
from typing import Any
import re
import shlex


_EVTITLE_VARIABLE = re.compile(r"^fmri\(evtitle([0-9]+)\)$")
_EVTITLE_HINT = re.compile(r"\bfmri\s*\(\s*evtitle", re.IGNORECASE)
_BEST_EFFORT_EV_INDEX = re.compile(r"evtitle\s*([0-9]+)", re.IGNORECASE)
_LAYOUT_HINT = re.compile(
    r"""^(?:\S+\s+)?["']?fmri\s*\(\s*(evs_orig|evs_real|ncon_real|deriv_yn|basisfnum|nharmonics|convolve(?!_phase))""",
    re.IGNORECASE,
)
_LAYOUT_SET = re.compile(
    r"""set\s+fmri\((evs_orig|evs_real|ncon_real|(?:deriv_yn|basisfnum|nharmonics|convolve)[1-9][0-9]*)\)"""
    r"""\s+(["']?)([0-9]+)\2(?:\s+#.*)?"""
)
_CONNAME_REAL_VARIABLE = re.compile(r"^fmri\(conname_real\.([0-9]+)\)$")
_CONNAME_REAL_HINT = re.compile(r"\bfmri\s*\(\s*conname_real\s*\.", re.IGNORECASE)
_BEST_EFFORT_CONTRAST_NUMBER = re.compile(r"conname_real\s*\.\s*([0-9]+)", re.IGNORECASE)
_SAFE_CONDITION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_FORBIDDEN_CONDITION_FIELDS = frozenset(
    {
        "pe",
        "pe_number",
        "pe_index",
        "cope_index",
        "contrast_index",
        "varcope_index",
        "cope",
        "cope_number",
        "contrast_number",
        "design_pe",
        "feat_pe",
        "varcope",
        "varcope_number",
    }
)
_MISSING_POLICY_ERROR = frozenset({"error", "fail"})
_MISSING_POLICY_WARNING = frozenset({"skip", "warn", "warning"})


@dataclass(frozen=True)
class FslEvTitle:
    """One parsed FEAT EV-title row."""

    ev_index: int | None
    ev_title: str | None
    source_line: str
    line_number: int
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    main_pe_number: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class FslDesignParseResult:
    """Parsed FEAT EV-title metadata from a ``design.fsf`` payload."""

    ev_titles: tuple[FslEvTitle, ...]
    ev_main_pe_numbers: Mapping[int, int] = field(default_factory=dict)
    ev_column_counts: Mapping[int, int] = field(default_factory=dict)
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    layout_valid: bool = True

    @property
    def valid(self) -> bool:
        return self.status != "error"

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe_dataclass(self)
        payload["valid"] = self.valid
        return payload


@dataclass(frozen=True)
class FslContrastName:
    """One parsed FEAT contrast-name row."""

    contrast_number: int | None
    contrast_name: str | None
    source_line: str
    line_number: int
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class FslContrastNameParseResult:
    """Parsed FEAT contrast-name metadata from a ``design.fsf`` payload."""

    contrasts: tuple[FslContrastName, ...]
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.status != "error"

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe_dataclass(self)
        payload["valid"] = self.valid
        return payload


@dataclass(frozen=True)
class EvTitlePeMapping:
    """A metadata-only EV-title to PE image-name mapping row."""

    ev_index: int | None
    ev_title: str | None
    pe_number: int | None
    pe_filename: str | None
    source_line: str
    line_number: int
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class EvTitlePeMappingResult:
    """Result rows for deriving PE numbers from FEAT EV indexes."""

    mappings: tuple[EvTitlePeMapping, ...]
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.status != "error"

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe_dataclass(self)
        payload["valid"] = self.valid
        return payload


@dataclass(frozen=True)
class ContrastCopeMapping:
    """A metadata-only contrast-name to COPE/VARCOPE image-name mapping row."""

    contrast_number: int | None
    contrast_name: str | None
    cope_number: int | None
    cope_filename: str | None
    varcope_number: int | None
    varcope_filename: str | None
    source_line: str
    line_number: int
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class ContrastCopeMappingResult:
    """Result rows for deriving COPE/VARCOPE numbers from FEAT contrasts."""

    mappings: tuple[ContrastCopeMapping, ...]
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.status != "error"

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe_dataclass(self)
        payload["valid"] = self.valid
        return payload


@dataclass(frozen=True)
class ConditionPeMapping:
    """A condition-to-PE mapping row derived from EV-title metadata."""

    condition_id: str | None
    requested_ev_title: str | None
    matched_ev_title: str | None
    matched_by: str | None
    ev_index: int | None
    pe_number: int | None
    pe_filename: str | None
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class ConditionPeMappingResult:
    """Result rows for matching configured conditions to FEAT PE metadata."""

    mappings: tuple[ConditionPeMapping, ...]
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.status != "error"

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe_dataclass(self)
        payload["valid"] = self.valid
        return payload


@dataclass(frozen=True)
class ContrastAliasCopeMapping:
    """A configured contrast alias resolved to derived COPE/VARCOPE numbers."""

    contrast_id: str | None
    requested_contrast_name: str | None
    matched_contrast_name: str | None
    matched_by: str | None
    contrast_number: int | None
    cope_number: int | None
    cope_filename: str | None
    varcope_number: int | None
    varcope_filename: str | None
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class ContrastAliasCopeMappingResult:
    """Result rows for matching configured contrast aliases to FEAT metadata."""

    mappings: tuple[ContrastAliasCopeMapping, ...]
    status: str = "ok"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.status != "error"

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe_dataclass(self)
        payload["valid"] = self.valid
        return payload


def _title_tokens(statement: str) -> list[str]:
    """A comment may follow a complete assignment. A mid-word # belongs to the title."""
    lexer = shlex.shlex(statement, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    tokens = list(islice(lexer, 3))
    rest = lexer.instream.read().strip()
    if rest and not rest.startswith("#"):
        tokens.append(rest)
    return tokens


def parse_fsl_design_ev_titles(text: str) -> FslDesignParseResult:
    """Parse FEAT EV-title lines from a ``design.fsf`` text payload.

    Content problems are reported on result rows and on the aggregate result;
    malformed design content does not raise.
    """

    drafts: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        source_line = raw_line.rstrip("\r\n")
        stripped = source_line.strip()
        if stripped.startswith("#") or not _EVTITLE_HINT.search(stripped):
            continue
        try:
            tokens = _title_tokens(stripped)
        except ValueError as exc:
            drafts.append(
                _ev_title_draft(
                    ev_index=_best_effort_ev_index(stripped),
                    ev_title=None,
                    source_line=source_line,
                    line_number=line_number,
                    errors=(f"Malformed evtitle line: {exc}",),
                )
            )
            continue

        if len(tokens) != 3 or tokens[0] != "set":
            drafts.append(
                _ev_title_draft(
                    ev_index=_best_effort_ev_index(stripped),
                    ev_title=_best_effort_ev_title(tokens),
                    source_line=source_line,
                    line_number=line_number,
                    errors=("Malformed evtitle line: expected `set fmri(evtitleN) <title>`.",),
                )
            )
            continue

        variable_match = _EVTITLE_VARIABLE.fullmatch(tokens[1])
        if variable_match is None:
            drafts.append(
                _ev_title_draft(
                    ev_index=_best_effort_ev_index(tokens[1]),
                    ev_title=tokens[2],
                    source_line=source_line,
                    line_number=line_number,
                    errors=("Malformed evtitle line: expected FEAT variable `fmri(evtitleN)`.",),
                )
            )
            continue

        ev_index = _index(variable_match.group(1))
        ev_title = tokens[2]
        errors: list[str] = []
        if ev_index is None:
            errors.append("EV index must be a positive integer in range.")
        if not ev_title.strip():
            errors.append("EV title is empty.")
        drafts.append(
            _ev_title_draft(
                ev_index=ev_index,
                ev_title=ev_title,
                source_line=source_line,
                line_number=line_number,
                errors=tuple(errors),
            )
        )

    _annotate_duplicate_ev_titles(drafts)
    warnings = ()
    layout_valid = True
    try:
        indexes = _design_indexes(drafts, "ev_index", "EV index")
        warnings = _gap_warnings(indexes, "EV index(es)")
        counts, numbers = _ev_layout(text, indexes)
    except ValueError as exc:
        layout_valid = False
        counts, numbers = {}, {}
        if not drafts:
            drafts.append(_ev_title_draft(ev_index=None, ev_title=None, source_line="", line_number=0))
        for draft in drafts:
            draft["errors"].append(f"Invalid FEAT column layout: {exc}")
    rows = tuple(_finalize_ev_title(draft, numbers.get(draft["ev_index"])) for draft in drafts)
    return FslDesignParseResult(
        ev_titles=rows,
        ev_main_pe_numbers=numbers,
        ev_column_counts=counts,
        layout_valid=layout_valid,
        status=_aggregate_status(rows, warnings=warnings),
        warnings=warnings,
        errors=_aggregate_row_errors(rows),
    )


def parse_fsl_design_file(path: str | Path) -> FslDesignParseResult:
    """Read and parse a FEAT ``design.fsf`` file."""

    return parse_fsl_design_ev_titles(Path(path).read_text(encoding="utf-8"))


def parse_fsl_design_contrast_names(text: str) -> FslContrastNameParseResult:
    """Parse FEAT contrast-name lines from a ``design.fsf`` text payload.

    Read ``fmri(conname_real.N)`` and any declared ``ncon_real`` limit. COPE/VARCOPE numbers are
    later derived from the parsed contrast number; configured numeric selectors
    are intentionally not accepted.
    """

    drafts: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        source_line = raw_line.rstrip("\r\n")
        stripped = source_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not _CONNAME_REAL_HINT.search(stripped):
            continue

        try:
            tokens = _title_tokens(stripped)
        except ValueError as exc:
            drafts.append(
                _contrast_name_draft(
                    contrast_number=_best_effort_contrast_number(stripped),
                    contrast_name=None,
                    source_line=source_line,
                    line_number=line_number,
                    errors=(f"Malformed contrast-name line: {exc}",),
                )
            )
            continue

        if not tokens:
            continue

        if len(tokens) != 3 or tokens[0] != "set":
            drafts.append(
                _contrast_name_draft(
                    contrast_number=_best_effort_contrast_number(stripped),
                    contrast_name=_best_effort_contrast_name(tokens),
                    source_line=source_line,
                    line_number=line_number,
                    errors=("Malformed contrast-name line: expected `set fmri(conname_real.N) <name>`.",),
                )
            )
            continue

        variable_match = _CONNAME_REAL_VARIABLE.fullmatch(tokens[1])
        if variable_match is None:
            drafts.append(
                _contrast_name_draft(
                    contrast_number=_best_effort_contrast_number(tokens[1]),
                    contrast_name=tokens[2],
                    source_line=source_line,
                    line_number=line_number,
                    errors=("Malformed contrast-name line: expected FEAT variable `fmri(conname_real.N)`.",),
                )
            )
            continue

        contrast_number = _index(variable_match.group(1))
        contrast_name = tokens[2]
        errors: list[str] = []
        if contrast_number is None:
            errors.append("Contrast number must be a positive integer in range.")
        if not contrast_name.strip():
            errors.append("Contrast name is empty.")
        drafts.append(
            _contrast_name_draft(
                contrast_number=contrast_number,
                contrast_name=contrast_name,
                source_line=source_line,
                line_number=line_number,
                errors=tuple(errors),
            )
        )

    _annotate_duplicate_contrast_names(drafts)
    warnings = ()
    try:
        numbers = _design_indexes(drafts, "contrast_number", "contrast number")
        warnings = _gap_warnings(numbers, "contrast number(s)")
        limit = _layout_settings(text, contrast=True).get("ncon_real")
        if limit is not None and max(numbers, default=0) > limit:
            raise ValueError(f"Contrast number exceeds ncon_real ({limit}).")
    except ValueError as exc:
        if not drafts:
            drafts.append(_contrast_name_draft(contrast_number=None, contrast_name=None, source_line="", line_number=0))
        for draft in drafts:
            draft["errors"].append(f"Invalid FEAT contrast layout: {exc}")
    rows = tuple(_finalize_contrast_name(draft) for draft in drafts)
    return FslContrastNameParseResult(
        contrasts=rows,
        status=_aggregate_status(rows, warnings=warnings),
        warnings=warnings,
        errors=_aggregate_row_errors(rows),
    )


def parse_fsl_design_contrast_file(path: str | Path) -> FslContrastNameParseResult:
    """Read and parse FEAT contrast names from a ``design.fsf`` file."""

    return parse_fsl_design_contrast_names(Path(path).read_text(encoding="utf-8"))


def map_contrast_names_to_cope_numbers(
    contrasts: FslContrastNameParseResult | Sequence[FslContrastName],
) -> ContrastCopeMappingResult:
    """Derive COPE/VARCOPE mappings from FEAT contrast-name rows.

    COPE and VARCOPE numbers are derived only from ``contrast_number``. This
    function does not accept configured COPE, VARCOPE, or contrast numbers and
    does not check image existence.
    """

    rows = _contrast_name_rows(contrasts)
    issue = _evidence_error(contrasts, rows)
    mappings = []
    for row in rows:
        errors = row.errors or ((issue,) if issue else ())
        number = None if errors else row.contrast_number
        mappings.append(ContrastCopeMapping(
            contrast_number=row.contrast_number,
            contrast_name=row.contrast_name,
            cope_number=number,
            cope_filename=f"cope{number}.nii.gz" if number is not None else None,
            varcope_number=number,
            varcope_filename=f"varcope{number}.nii.gz" if number is not None else None,
            source_line=row.source_line,
            line_number=row.line_number,
            status=_row_status(row.warnings, errors),
            warnings=row.warnings,
            errors=errors,
        ))
    return ContrastCopeMappingResult(
        mappings=tuple(mappings),
        status="error" if issue else _aggregate_status(mappings),
        warnings=_aggregate_row_warnings(mappings),
        errors=_aggregate_row_errors(mappings) or ((issue,) if issue else ()),
    )


def resolve_contrast_aliases_to_cope_numbers(
    aliases: Sequence[Any],
    contrasts: FslContrastNameParseResult | ContrastCopeMappingResult | Sequence[FslContrastName] | Sequence[ContrastCopeMapping],
    *,
    case_sensitive: bool = True,
    missing_policy: str = "error",
) -> ContrastAliasCopeMappingResult:
    """Match configured contrast aliases to derived COPE/VARCOPE numbers.

    Alias objects are read by duck typing. Mappings and ordinary objects may
    provide ``id``, ``name``, ``condition``, ``contrast_id`` or
    ``source_contrast`` for the alias identifier, optional ``contrast_name`` or
    ``fsl_contrast_name`` for an exact FEAT contrast name, and optional
    ``aliases``. Numeric contrast, COPE, and VARCOPE fields are rejected.
    """

    missing_policy = _normalize_missing_policy(missing_policy)
    contrast_rows = _contrast_mapping_rows(contrasts)
    drafts: list[dict[str, Any]] = []
    for selector, matched_row, warnings, errors in _resolve_selectors(
        aliases, contrast_rows, source=contrasts, case_sensitive=case_sensitive, missing_policy=missing_policy, contrast=True,
    ):
        contrast_id = selector.identifier
        requested_contrast_name = selector.title
        matched_by = ("contrast_name" if selector.title else "alias") if matched_row else None
        drafts.append(
            {
                "contrast_id": contrast_id,
                "requested_contrast_name": requested_contrast_name,
                "matched_contrast_name": matched_row.contrast_name if matched_row is not None else None,
                "matched_by": matched_by,
                "contrast_number": matched_row.contrast_number if matched_row is not None else None,
                "cope_number": matched_row.cope_number if matched_row is not None else None,
                "cope_filename": matched_row.cope_filename if matched_row is not None else None,
                "varcope_number": matched_row.varcope_number if matched_row is not None else None,
                "varcope_filename": matched_row.varcope_filename if matched_row is not None else None,
                "warnings": warnings,
                "errors": errors,
            }
        )

    _annotate_duplicate_cope_assignments(drafts)

    mappings = tuple(
        ContrastAliasCopeMapping(
            contrast_id=draft["contrast_id"],
            requested_contrast_name=draft["requested_contrast_name"],
            matched_contrast_name=draft["matched_contrast_name"],
            matched_by=draft["matched_by"],
            contrast_number=draft["contrast_number"],
            cope_number=draft["cope_number"],
            cope_filename=draft["cope_filename"],
            varcope_number=draft["varcope_number"],
            varcope_filename=draft["varcope_filename"],
            status=_row_status(draft["warnings"], draft["errors"]),
            warnings=tuple(draft["warnings"]),
            errors=tuple(draft["errors"]),
        )
        for draft in drafts
    )
    return ContrastAliasCopeMappingResult(
        mappings=mappings,
        status=_aggregate_status(mappings),
        warnings=_aggregate_row_warnings(mappings),
        errors=_aggregate_row_errors(mappings),
    )


def map_ev_titles_to_pe_numbers(ev_titles: FslDesignParseResult | Sequence[FslEvTitle]) -> EvTitlePeMappingResult:
    """Derive metadata-only PE mappings from FEAT EV-title rows.

    PE numbers are derived from the main-effect design column for each EV.
    Temporal derivatives and extra basis-function columns on preceding EVs are
    counted, so PE numbers are not assumed to equal EV indexes. This function
    does not accept configured PE numbers and does not check image existence.
    """

    rows = _ev_title_rows(ev_titles)
    issue = _evidence_error(ev_titles, rows)
    numbers = ev_titles.ev_main_pe_numbers if isinstance(ev_titles, FslDesignParseResult) else {}
    mappings = []
    for row in rows:
        errors = row.errors or ((issue,) if issue else ())
        number = None if errors else numbers.get(row.ev_index, row.main_pe_number or row.ev_index)
        mappings.append(EvTitlePeMapping(
            ev_index=row.ev_index,
            ev_title=row.ev_title,
            pe_number=number,
            pe_filename=f"pe{number}.nii.gz" if number is not None else None,
            source_line=row.source_line,
            line_number=row.line_number,
            status=_row_status(row.warnings, errors),
            warnings=row.warnings,
            errors=errors,
        ))
    return EvTitlePeMappingResult(
        mappings=tuple(mappings),
        status="error" if issue else _aggregate_status(mappings),
        warnings=_aggregate_row_warnings(mappings),
        errors=_aggregate_row_errors(mappings) or ((issue,) if issue else ()),
    )


def map_conditions_to_pe_numbers(
    conditions: Sequence[Any],
    ev_titles: FslDesignParseResult | EvTitlePeMappingResult | Sequence[FslEvTitle] | Sequence[EvTitlePeMapping],
    *,
    case_sensitive: bool = True,
    missing_policy: str = "error",
) -> ConditionPeMappingResult:
    """Match condition declarations to FEAT PE numbers using EV titles.

    Condition objects are read by duck typing. Mappings and ordinary objects may
    provide ``id`` or ``condition_id``, optional ``ev_title`` or
    ``fsl_ev_title``, and optional ``aliases``. No PE or COPE fields are
    accepted from condition payloads.
    """

    missing_policy = _normalize_missing_policy(missing_policy)
    ev_rows = _condition_ev_rows(ev_titles)
    drafts: list[dict[str, Any]] = []
    for selector, matched_row, warnings, errors in _resolve_selectors(
        conditions, ev_rows, source=ev_titles, case_sensitive=case_sensitive, missing_policy=missing_policy, contrast=False,
    ):
        condition_id = selector.identifier
        requested_ev_title = selector.title
        matched_by = ("ev_title" if selector.title else "alias") if matched_row else None
        drafts.append(
            {
                "condition_id": condition_id,
                "requested_ev_title": requested_ev_title,
                "matched_ev_title": matched_row.ev_title if matched_row is not None else None,
                "matched_by": matched_by,
                "ev_index": matched_row.ev_index if matched_row is not None else None,
                "pe_number": matched_row.pe_number if matched_row is not None else None,
                "pe_filename": matched_row.pe_filename if matched_row is not None else None,
                "warnings": warnings,
                "errors": errors,
            }
        )

    _annotate_duplicate_pe_assignments(drafts, label_key="condition_id")
    mappings = tuple(
        ConditionPeMapping(
            condition_id=draft["condition_id"],
            requested_ev_title=draft["requested_ev_title"],
            matched_ev_title=draft["matched_ev_title"],
            matched_by=draft["matched_by"],
            ev_index=draft["ev_index"],
            pe_number=draft["pe_number"],
            pe_filename=draft["pe_filename"],
            status=_row_status(draft["warnings"], draft["errors"]),
            warnings=tuple(draft["warnings"]),
            errors=tuple(draft["errors"]),
        )
        for draft in drafts
    )
    return ConditionPeMappingResult(
        mappings=mappings,
        status=_aggregate_status(mappings),
        warnings=_aggregate_row_warnings(mappings),
        errors=_aggregate_row_errors(mappings),
    )


def _contrast_name_draft(
    *,
    contrast_number: int | None,
    contrast_name: str | None,
    source_line: str,
    line_number: int,
    warnings: tuple[str, ...] = (),
    errors: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "contrast_number": contrast_number,
        "contrast_name": contrast_name,
        "source_line": source_line,
        "line_number": line_number,
        "warnings": list(warnings),
        "errors": list(errors),
    }


def _finalize_contrast_name(draft: Mapping[str, Any]) -> FslContrastName:
    warnings = tuple(draft["warnings"])
    errors = tuple(draft["errors"])
    return FslContrastName(
        contrast_number=draft["contrast_number"],
        contrast_name=draft["contrast_name"],
        source_line=draft["source_line"],
        line_number=draft["line_number"],
        status=_row_status(warnings, errors),
        warnings=warnings,
        errors=errors,
    )


def _ev_title_draft(
    *,
    ev_index: int | None,
    ev_title: str | None,
    source_line: str,
    line_number: int,
    warnings: tuple[str, ...] = (),
    errors: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "ev_index": ev_index,
        "ev_title": ev_title,
        "source_line": source_line,
        "line_number": line_number,
        "warnings": list(warnings),
        "errors": list(errors),
    }


def _finalize_ev_title(draft: Mapping[str, Any], main_pe_number: int | None) -> FslEvTitle:
    warnings = tuple(draft["warnings"])
    errors = tuple(draft["errors"])
    return FslEvTitle(
        main_pe_number=main_pe_number,
        ev_index=draft["ev_index"],
        ev_title=draft["ev_title"],
        source_line=draft["source_line"],
        line_number=draft["line_number"],
        status=_row_status(warnings, errors),
        warnings=warnings,
        errors=errors,
    )


def _best_effort_ev_index(text: str) -> int | None:
    match = _BEST_EFFORT_EV_INDEX.search(text)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _best_effort_ev_title(tokens: Sequence[str]) -> str | None:
    if len(tokens) < 3:
        return None
    return " ".join(tokens[2:])


def _best_effort_contrast_number(text: str) -> int | None:
    match = _BEST_EFFORT_CONTRAST_NUMBER.search(text)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _best_effort_contrast_name(tokens: Sequence[str]) -> str | None:
    if len(tokens) < 3:
        return None
    return " ".join(tokens[2:])


def _design_indexes(drafts: list[dict[str, Any]], key: str, label: str) -> set[int]:
    indexes = set()
    for draft in drafts:
        index = draft[key]
        if index is None:
            continue
        if index in indexes:
            raise ValueError(f"Duplicate {label}: {index}.")
        indexes.add(index)
    return indexes


def _annotate_duplicate_ev_titles(drafts: list[dict[str, Any]]) -> None:
    by_title: dict[str, list[dict[str, Any]]] = {}
    for draft in drafts:
        ev_title = draft["ev_title"]
        if ev_title:
            by_title.setdefault(ev_title, []).append(draft)
    for ev_title, duplicate_rows in by_title.items():
        if len(duplicate_rows) > 1:
            for draft in duplicate_rows:
                draft["warnings"].append(f"Duplicate EV title: {ev_title}.")


def _annotate_duplicate_contrast_names(drafts: list[dict[str, Any]]) -> None:
    by_name: dict[str, list[dict[str, Any]]] = {}
    for draft in drafts:
        contrast_name = draft["contrast_name"]
        if contrast_name:
            by_name.setdefault(contrast_name, []).append(draft)
    for contrast_name, duplicate_rows in by_name.items():
        if len(duplicate_rows) > 1:
            for draft in duplicate_rows:
                draft["warnings"].append(f"Duplicate contrast name: {contrast_name}.")


def _index(value: str) -> int | None:
    if len(value) > 10 or value.startswith("0"):
        return None
    number = int(value)
    return number if 0 < number <= 2**31 - 1 else None


def _gap_warnings(indexes: set[int], label: str) -> tuple[str, ...]:
    missing = []
    previous = 0
    for index in sorted(indexes):
        if index > previous + 1:
            gap = str(previous + 1) if index == previous + 2 else f"{previous + 1}-{index - 1}"
            missing.append(gap)
        previous = index
    return (f"Missing {label}: {', '.join(missing)}.",) if missing else ()


def _layout_settings(text: str, *, contrast: bool = False) -> dict[str, int]:
    """Read only literal FEAT settings that affect estimate numbering."""
    settings = {}
    for line, raw in enumerate(text.splitlines(), 1):
        statement = raw.strip()
        hint = _LAYOUT_HINT.match(statement)
        if statement.startswith("#") or not hint or (hint[1].lower() == "ncon_real") != contrast:
            continue
        match = _LAYOUT_SET.fullmatch(statement)
        if not match:
            raise ValueError(f"Malformed {hint[1]} setting on line {line}.")
        key = match[1]
        value = 0 if match[3] == "0" else _index(match[3])
        if value is None or (not value and key in {"evs_orig", "evs_real", "ncon_real"}):
            raise ValueError(f"Invalid {key} value on line {line}.")
        if key in settings and settings[key] != value:
            raise ValueError(f"Conflicting {key} declarations on line {line}.")
        settings[key] = value
    return settings


def _ev_layout(text: str, titles: set[int]) -> tuple[dict[int, int], dict[int, int]]:
    settings = _layout_settings(text)
    original = settings.pop("evs_orig", None)
    real = settings.pop("evs_real", None)
    indexes = set(titles)
    for key in settings:
        index = _index(re.search(r"[0-9]+$", key)[0])
        if index is None:
            raise ValueError(f"Invalid EV index in {key}.")
        indexes.add(index)
    if original is not None and max(indexes, default=0) > original:
        raise ValueError(f"EV index exceeds evs_orig ({original}).")

    counts, numbers = {}, {}
    extra = 0
    for index in sorted(indexes):
        mode = settings.get(f"convolve{index}")
        basis = settings.get(f"basisfnum{index}")
        derivative = settings.get(f"deriv_yn{index}", 0)
        if derivative not in (0, 1):
            raise ValueError(f"deriv_yn{index} must be 0 or 1.")
        if settings.get(f"nharmonics{index}", 0):
            raise ValueError(f"EV {index} uses unsupported harmonics.")
        if basis is not None and mode is None:
            raise ValueError(f"basisfnum{index} requires convolve{index}.")
        if mode is not None and mode > 6:
            raise ValueError(f"Unsupported convolve{index} mode {mode}.")
        if mode in (4, 5, 6):
            if not basis or derivative:
                raise ValueError(f"EV {index} requires a positive basisfnum{index} and no derivative.")
            width = basis
        else:
            width = 1 + derivative
        if index in titles:
            numbers[index] = index + extra
        counts[index] = width
        extra += width - 1

    width = (original or max(indexes, default=0)) + extra
    if width > 2**31 - 1:
        raise ValueError("Model width exceeds the supported integer range.")
    sparse = max(titles, default=0) > len(titles)
    if real is not None and (width > real or ((original is not None or sparse) and width != real)):
        raise ValueError(f"evs_real ({real}) disagrees with the represented model width ({width}).")
    return counts, numbers


def _ev_title_rows(ev_titles: FslDesignParseResult | Sequence[FslEvTitle]) -> tuple[FslEvTitle, ...]:
    if isinstance(ev_titles, FslDesignParseResult):
        return ev_titles.ev_titles
    return tuple(ev_titles)


def _contrast_name_rows(contrasts: FslContrastNameParseResult | Sequence[FslContrastName]) -> tuple[FslContrastName, ...]:
    if isinstance(contrasts, FslContrastNameParseResult):
        return contrasts.contrasts
    return tuple(contrasts)


def _condition_ev_rows(
    ev_titles: FslDesignParseResult | EvTitlePeMappingResult | Sequence[FslEvTitle] | Sequence[EvTitlePeMapping],
) -> tuple[EvTitlePeMapping, ...]:
    if isinstance(ev_titles, EvTitlePeMappingResult):
        return ev_titles.mappings
    if isinstance(ev_titles, FslDesignParseResult):
        return map_ev_titles_to_pe_numbers(ev_titles).mappings

    rows = tuple(ev_titles)
    if not rows:
        return ()
    if isinstance(rows[0], EvTitlePeMapping):
        return rows  # type: ignore[return-value]
    return map_ev_titles_to_pe_numbers(rows).mappings  # type: ignore[arg-type]


def _contrast_mapping_rows(
    contrasts: FslContrastNameParseResult | ContrastCopeMappingResult | Sequence[FslContrastName] | Sequence[ContrastCopeMapping],
) -> tuple[ContrastCopeMapping, ...]:
    if isinstance(contrasts, ContrastCopeMappingResult):
        return contrasts.mappings
    if isinstance(contrasts, FslContrastNameParseResult):
        return map_contrast_names_to_cope_numbers(contrasts).mappings

    rows = tuple(contrasts)
    if not rows:
        return ()
    if isinstance(rows[0], ContrastCopeMapping):
        return rows  # type: ignore[return-value]
    return map_contrast_names_to_cope_numbers(rows).mappings  # type: ignore[arg-type]


@dataclass(frozen=True)
class _EstimateSelector:
    identifier: str | None
    title: str | None
    aliases: tuple[str, ...]
    errors: tuple[str, ...]


def _selector_values(payload: Any, names: tuple[str, ...]) -> Iterator[Any]:
    # A typed configuration may retain the original declarations under fields.
    nested = payload.get("fields") if isinstance(payload, Mapping) else getattr(payload, "fields", None)
    for source in (payload, nested):
        for name in names:
            value = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
            if value is not None:
                yield value


def _selector_text(payload: Any, names: tuple[str, ...], errors: list[str]) -> str | None:
    values = []
    for value in _selector_values(payload, names):
        if not isinstance(value, str) or not value or value != value.strip():
            errors.append(f"{names[0]} requires a nonempty string without surrounding whitespace.")
        elif value not in values:
            values.append(value)
    if len(values) > 1:
        errors.append(f"Conflicting declarations for {' / '.join(names)}: {values}.")
    return values[0] if values else None


def _alias_names(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) or not item or item != item.strip() for item in value
    ):
        raise ValueError("Provide aliases as a string or a list of nonempty strings without outer whitespace.")
    return tuple(value)


def _estimate_selector(payload: Any, *, contrast: bool) -> _EstimateSelector:
    errors: list[str] = []
    if contrast:
        label = "Contrast alias"
        ids = ("id", "name", "condition", "contrast_id", "source_contrast")
        titles = ("contrast_name", "fsl_contrast_name", "con_name")
        alternatives = ("aliases", "contrast_aliases", "names")
    else:
        label = "Condition"
        ids = ("id", "condition_id")
        titles = ("ev_title", "fsl_ev_title")
        alternatives = ("aliases", "condition_aliases", "alias")
    identifier = _selector_text(payload, ids, errors)
    if identifier is None:
        errors.append(f"{label} id must be defined.")
    elif not _SAFE_CONDITION_ID.fullmatch(identifier):
        errors.append(f"{label} id is not safe: {identifier}.")
    title = _selector_text(payload, titles, errors)
    aliases = []
    for value in _selector_values(payload, alternatives):
        try:
            aliases.extend(_alias_names(value))
        except ValueError as exc:
            errors.append(str(exc))
    for path in _forbidden_field_paths(payload, path="", seen=set()):
        errors.append(f"{label} payload must not hard-code PE/COPE selector field `{path}`.")
    return _EstimateSelector(identifier, title, tuple(dict.fromkeys(aliases)), tuple(errors))


def _positive(value: Any) -> bool:
    return type(value) is int and 0 < value <= 2**31 - 1


def _evidence_error(source: Any, rows: Sequence[Any]) -> str | None:
    """Check the structured evidence still present after a design is projected to rows."""
    if getattr(source, "errors", ()):
        return source.errors[0]
    if getattr(source, "status", "ok") not in ("ok", "warning"):
        return "The supplied FEAT result has a failed status."
    main, widths = {}, {}
    if isinstance(source, FslDesignParseResult):
        main, widths = source.ev_main_pe_numbers, source.ev_column_counts
        if not source.layout_valid:
            return "Invalid FEAT column layout."
        for table in (main, widths):
            if not isinstance(table, Mapping) or any(not _positive(k) or not _positive(v) for k, v in table.items()):
                return "FEAT indexes, column widths and PE numbers must be positive integers."

    seen = set()
    positions = dict(main)
    for row in rows:
        if row.errors:
            return row.errors[0]
        if row.status not in ("ok", "warning"):
            return "A FEAT row has a failed status."
        contrast = isinstance(row, (FslContrastName, ContrastCopeMapping))
        index = row.contrast_number if contrast else row.ev_index
        title = row.contrast_name if contrast else row.ev_title
        if not isinstance(title, str) or not title.strip() or not _positive(index):
            return "Each FEAT row needs a name and a positive integer index."
        if index in seen:
            return f"Duplicate FEAT index: {index}."
        seen.add(index)
        if isinstance(row, ContrastCopeMapping):
            if (
                not _positive(row.cope_number) or not _positive(row.varcope_number)
                or row.cope_number != index or row.varcope_number != index
                or row.cope_filename != f"cope{index}.nii.gz" or row.varcope_filename != f"varcope{index}.nii.gz"
            ):
                return f"Inconsistent COPE or VARCOPE number or filename for contrast {index}."
        elif not contrast:
            if isinstance(row, FslEvTitle):
                pe = row.main_pe_number if row.main_pe_number is not None else main.get(index, index)
            else:
                pe = row.pe_number
                if row.pe_filename != f"pe{pe}.nii.gz":
                    return f"Inconsistent PE filename for EV {index}."
            if not _positive(pe) or main.get(index, pe) != pe:
                return f"Inconsistent PE number for EV {index}."
            positions[index] = pe

    extra = 0
    for index in sorted(positions.keys() | widths.keys()):
        if index in positions:
            offset = positions[index] - index
            if offset < extra or ((widths or index == 1) and offset != extra):
                return f"PE number conflicts with preceding columns for EV {index}."
            extra = offset
        extra += widths.get(index, 1) - 1
    return None


def _resolve_selectors(
    selectors: Sequence[Any], rows: Sequence[EvTitlePeMapping | ContrastCopeMapping], *,
    source: Any, case_sensitive: bool, missing_policy: str, contrast: bool,
) -> Iterator[tuple[_EstimateSelector, Any, list[str], list[str]]]:
    label = "contrast name" if contrast else "EV title"
    kind = "contrast alias" if contrast else "condition"
    parsed = [_estimate_selector(item, contrast=contrast) for item in selectors]
    counts = Counter(item.identifier for item in parsed)
    index: dict[str, list[Any]] = {}
    issue = _evidence_error(source, rows)
    for row in rows if not issue else ():
        name = row.contrast_name if isinstance(row, ContrastCopeMapping) else row.ev_title
        if name is not None:
            index.setdefault(name if case_sensitive else name.casefold(), []).append(row)

    for item in parsed:
        errors = list(item.errors)
        warnings: list[str] = []
        if not isinstance(case_sensitive, bool):
            errors.append("case_sensitive must be a boolean.")
        if item.identifier and counts[item.identifier] > 1:
            errors.append(f"Duplicate {kind} id: {item.identifier}.")
        if issue:
            errors.append(f"Invalid FEAT design: {issue}")
        names = (item.title,) if item.title else item.aliases
        match = None
        if not errors:
            keys = dict.fromkeys(name if case_sensitive else name.casefold() for name in names)
            matches = [row for key in keys for row in index.get(key, ())]
            description = f"{kind} {item.identifier}: {', '.join(names)}"
            if len(matches) > 1:
                errors.append(f"{label} match is ambiguous for {description}.")
            elif matches:
                match = matches[0]
            else:
                messages = warnings if missing_policy in _MISSING_POLICY_WARNING else errors
                if names:
                    messages.append(f"No {label} match for {description}.")
                else:
                    messages.append(f"No {label} or aliases available for {kind} {item.identifier}.")
        yield item, match, warnings, errors


def _forbidden_field_paths(
    value: Any,
    *,
    path: str,
    seen: set[int],
    forbidden: frozenset[str] | set[str] = _FORBIDDEN_CONDITION_FIELDS,
) -> list[str]:
    value_id = id(value)
    if value_id in seen:
        return []
    if isinstance(value, (Mapping, list, tuple)) or (is_dataclass(value) and not isinstance(value, type)):
        seen.add(value_id)

    paths: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            if key_text.lower() in forbidden:
                paths.append(child_path)
            paths.extend(_forbidden_field_paths(child, path=child_path, seen=seen, forbidden=forbidden))
        return paths

    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            paths.extend(_forbidden_field_paths(child, path=f"{path}[{index}]", seen=seen, forbidden=forbidden))
        return paths

    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            child_path = f"{path}.{field.name}" if path else field.name
            child = getattr(value, field.name)
            if field.name.lower() in forbidden:
                paths.append(child_path)
            paths.extend(_forbidden_field_paths(child, path=child_path, seen=seen, forbidden=forbidden))
        return paths

    for field_name in forbidden:
        if hasattr(value, field_name):
            paths.append(f"{path}.{field_name}" if path else field_name)
    for field_name in ("selector", "pattern_selector", "fields"):
        child = getattr(value, field_name, None)
        if isinstance(child, Mapping):
            child_path = f"{path}.{field_name}" if path else field_name
            paths.extend(_forbidden_field_paths(child, path=child_path, seen=seen, forbidden=forbidden))
    return paths


def _normalize_missing_policy(value: str) -> str:
    policy = str(value).strip().lower()
    if policy in _MISSING_POLICY_ERROR or policy in _MISSING_POLICY_WARNING:
        return policy
    supported = ", ".join(sorted(_MISSING_POLICY_ERROR | _MISSING_POLICY_WARNING))
    raise ValueError(f"missing_policy must be one of: {supported}.")


def _annotate_duplicate_pe_assignments(drafts: list[dict[str, Any]], *, label_key: str) -> None:
    by_pe: dict[int, list[dict[str, Any]]] = {}
    for draft in drafts:
        pe_number = draft.get("pe_number")
        if pe_number is not None:
            by_pe.setdefault(pe_number, []).append(draft)
    for pe_number, duplicate_rows in by_pe.items():
        if len(duplicate_rows) > 1:
            labels = ", ".join(str(row.get(label_key) or "<unknown>") for row in duplicate_rows)
            for draft in duplicate_rows:
                draft["errors"].append(f"Duplicate PE assignment for pe{pe_number}: {labels}.")


def _annotate_duplicate_cope_assignments(drafts: list[dict[str, Any]]) -> None:
    by_cope: dict[int, list[dict[str, Any]]] = {}
    for draft in drafts:
        cope_number = draft.get("cope_number")
        if cope_number is not None:
            by_cope.setdefault(cope_number, []).append(draft)
    for cope_number, duplicate_rows in by_cope.items():
        if len(duplicate_rows) > 1:
            labels = ", ".join(str(row.get("contrast_id") or "<unknown>") for row in duplicate_rows)
            for draft in duplicate_rows:
                draft["errors"].append(f"Duplicate COPE assignment for cope{cope_number}: {labels}.")


def _row_status(warnings: Sequence[str], errors: Sequence[str]) -> str:
    if errors:
        return "error"
    if warnings:
        return "warning"
    return "ok"


def _aggregate_status(rows: Sequence[Any], *, warnings: Sequence[str] = ()) -> str:
    if any(row.errors for row in rows):
        return "error"
    if warnings or any(row.warnings for row in rows):
        return "warning"
    return "ok"


def _aggregate_row_errors(rows: Sequence[Any]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(message for row in rows for message in row.errors))


def _aggregate_row_warnings(rows: Sequence[Any]) -> tuple[str, ...]:
    warnings: list[str] = []
    for row in rows:
        warnings.extend(row.warnings)
    return tuple(warnings)


def _json_safe_dataclass(value: Any) -> dict[str, Any]:
    return {field.name: _json_safe(getattr(value, field.name)) for field in fields(value)}


def _json_safe(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe_dataclass(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(child) for child in value]
    return str(value)
