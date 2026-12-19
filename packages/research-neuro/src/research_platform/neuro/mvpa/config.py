"""Plan-only MVPA configuration contracts.

The helpers in this module validate dictionary-shaped MVPA set configs without
resolving files, discovering FEAT directories, parsing designs, loading masks,
or importing optional neuroimaging/MVPA dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar
import math
import re

from research_platform.utils.text import optional_text as _optional_text

from .pattern_sources import (
    ALLOWED_PATTERN_BACKENDS,
    ALLOWED_UNIT_SELECTION_MODES,
    PATTERN_BACKEND_BIDS_DERIVATIVE_PATTERN_TABLE,
    PATTERN_BACKEND_FSL_FEAT_PE,
    PATTERN_BACKEND_MATERIALIZED_PATTERN_TABLE,
    PATTERN_BACKEND_NILEARN_GLM,
    PATTERN_BACKEND_SURFACE_CIFTI,
    UNIT_SELECTION_EXACT,
    UNIT_SELECTION_LEGACY_CARTESIAN,
    PatternSourceAdapterRegistry,
    UnitSelectionConfig,
)


METRIC_CROSSNOBIS = "crossnobis"
METRIC_EUCLIDEAN = "euclidean"
METRIC_CORRELATION = "correlation"
ENGINE_NATIVE_REFERENCE = "native_reference"
ENGINE_RSATOOLBOX = "rsatoolbox"
ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1 = "manual_diagonal_crossnobis_v1"
NOISE_NORMALIZATION_IDENTITY = "identity"
NOISE_NORMALIZATION_DIAGONAL = "diagonal"
CV_UNIT_RUN = "run"
CV_UNIT_SESSION = "session"
CV_UNIT_SUBJECT = "subject"
CV_UNIT_CUSTOM = "custom"
MISSING_INPUT_POLICY_WARN = "warn"
MISSING_INPUT_POLICY_SKIP = "skip"
MISSING_INPUT_POLICY_FAIL = "fail"
ROI_SOURCE_ROI_SET = "roi_set"
ROI_SOURCE_ROI_SET_RUNTIME = "roi_set_runtime"
ROI_SOURCE_ROI_SET_PUBLICATION = "roi_set_publication"
ROI_SOURCE_EXPLICIT_MASKS = "explicit_masks"
ROI_SOURCE_MATERIALIZED_FEATURES = "materialized_features"
RUNTIME_EXISTING_OUTPUT_FAIL = "fail"

ALLOWED_METRICS = frozenset({METRIC_CROSSNOBIS, METRIC_EUCLIDEAN, METRIC_CORRELATION})
ALLOWED_ENGINES = frozenset({ENGINE_NATIVE_REFERENCE, ENGINE_RSATOOLBOX, ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1})
ALLOWED_NOISE_NORMALIZATION_METHODS = frozenset({NOISE_NORMALIZATION_IDENTITY, NOISE_NORMALIZATION_DIAGONAL})
ALLOWED_NOISE_NONPOSITIVE_POLICIES = frozenset(
    {"strict", "fail", "drop_pattern", "drop_features", "filter_nonpositive_features"}
)
CONDITION_PAIR_MODE_ALL_PAIRS = "all_pairs"
DEFAULT_NOISE_NONPOSITIVE_POLICY = "strict"
DEFAULT_MIN_RETAINED_FEATURES = 5
DEFAULT_WARN_DROPPED_FEATURE_FRACTION = 0.10
ALLOWED_CV_UNITS = frozenset({CV_UNIT_RUN, CV_UNIT_SESSION, CV_UNIT_SUBJECT, CV_UNIT_CUSTOM})
ALLOWED_MISSING_INPUT_POLICIES = frozenset(
    {MISSING_INPUT_POLICY_WARN, MISSING_INPUT_POLICY_SKIP, MISSING_INPUT_POLICY_FAIL}
)
ALLOWED_ROI_SOURCE_TYPES = frozenset(
    {
        ROI_SOURCE_ROI_SET,
        ROI_SOURCE_ROI_SET_RUNTIME,
        ROI_SOURCE_ROI_SET_PUBLICATION,
        ROI_SOURCE_EXPLICIT_MASKS,
        ROI_SOURCE_MATERIALIZED_FEATURES,
    }
)
_ROI_SET_SOURCE_TYPES = frozenset({ROI_SOURCE_ROI_SET, ROI_SOURCE_ROI_SET_RUNTIME, ROI_SOURCE_ROI_SET_PUBLICATION})

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SAFE_SELECTOR_VALUE = re.compile(r"^[A-Za-z0-9_.{}<>:-]+$")
_BIDS_LABEL_VALUE = re.compile(r"^[A-Za-z0-9]+$")
_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_ABSOLUTE_PATH_PATTERNS = (
    re.compile(r"(^|[=:\s])/[^\s]+"),
    re.compile(r"(^|[=:\s])~(?:/|$)"),
    re.compile(r"(^|[=:\s])[A-Za-z]:[\\/][^\s]+"),
)
_PE_COPE_SELECTOR_FIELDS = frozenset(
    {
        "pe",
        "pe_number",
        "pe_index",
        "cope",
        "cope_number",
        "design_pe",
        "feat_pe",
    }
)
_MVPA_PAYLOAD_KEYS = frozenset(
    {
        "condition_pairs",
        "conditions",
        "distance",
        "entities",
        "exclusion_rules",
        "grouping_columns",
        "mean_centering",
        "missing_input_policy",
        "outputs",
        "pattern_sources",
        "roi_sources",
        "runtime",
        "run_exclusions",
        "runs",
        "sessions",
        "subjects",
        "threshold_sweeps",
        "unit_selection",
        "within_roi_mean_centering",
    }
)
_PATH_LIKE_KEYS = frozenset(
    {
        "path",
        "paths",
        "relative_path",
        "relative_paths",
        "pattern",
        "patterns",
        "mask_path",
        "mask_paths",
        "mask_pattern",
        "mask_patterns",
        "template",
        "templates",
    }
)
_FSL_FEAT_PE_TEMPLATE_FIELDS = frozenset(
    {
        "feat_dir_template",
        "design_file",
        "pe_image_template",
        "noise_image_template",
    }
)
_FSL_FEAT_PE_MISSING_KEYS = frozenset(
    {
        "default",
        "root",
        "feat_dir",
        "design_fsf",
        "design_parse",
        "condition_ev_title",
        "ambiguous_ev_title",
        "pe_image",
        "noise_image",
        "event_file",
        "event_file_parse",
    }
)
_ROI_SOURCE_MISSING_KEYS = frozenset(
    {
        "default",
        "root",
        "roi_mask",
        "roi_sidecar",
        "roi_label",
        "roi_source",
        "provenance",
    }
)
_ALLOWED_MEAN_CENTERING_SCOPES = frozenset({"none", "roi", "within_roi"})


@dataclass(frozen=True)
class SubjectSessionRunSelector:
    """Subject/session/run selectors for a plan-only MVPA set."""

    subjects: tuple[str, ...]
    sessions: tuple[str, ...]
    runs: tuple[str, ...]
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MvpaEntities:
    """BIDS-like entity selectors carried by MVPA plans."""

    task: str | None = None
    direction: str | None = None
    model: str | None = None
    space: str | None = None
    resolution: str | None = None
    acquisition: str | None = None
    datatype: str | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConditionDefinition:
    """A configured condition without PE/COPE-number coupling."""

    id: str
    aliases: tuple[str, ...] = ()
    selector: Mapping[str, Any] = field(default_factory=dict)
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConditionPairConfig:
    """A configured condition pair for runtime distance filtering."""

    id: str
    condition_id_a: str
    condition_id_b: str
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PatternSourceConfig:
    """A deferred pattern source declaration."""

    name: str
    backend: str
    root_ref: str | None = None
    path: str | None = None
    pattern: str | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoiSourceConfig:
    """A deferred ROI source declaration."""

    name: str
    source: str
    roi_set_ref: str | None = None
    root_ref: str | None = None
    path: str | None = None
    pattern: str | None = None
    masks: tuple[Mapping[str, Any], ...] = ()
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EventThresholdConfig:
    """Event-count thresholds carried forward for future checks."""

    min_events_per_condition_per_run: int | None = None
    min_runs_per_condition: int | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ThresholdSweepConfig:
    """Minimum event/observation thresholds to evaluate at runtime."""

    id: str
    min_events: int | None = None
    min_observations: int | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExclusionRule:
    """A configured exclusion rule for a deferred MVPA plan."""

    id: str
    reason: str | None = None
    subject_id: str | None = None
    session_id: str | None = None
    run_id: str | None = None
    source_config_field: str = "mvpa_set.exclusions.rules"
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MeanCenteringConfig:
    """Within-ROI pattern mean-centering runtime settings."""

    enabled: bool = False
    scope: str = "none"
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NoiseNormalizationConfig:
    """Noise-normalization settings for distance contracts."""

    method: str = "identity"
    variance_source: str | None = None
    nonpositive_policy: str = DEFAULT_NOISE_NONPOSITIVE_POLICY
    min_retained_features: int = DEFAULT_MIN_RETAINED_FEATURES
    warn_dropped_feature_fraction: float = DEFAULT_WARN_DROPPED_FEATURE_FRACTION
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DistanceConfig:
    """Distance/RDM settings without execution behavior."""

    metrics: tuple[str, ...] = ("crossnobis",)
    engines: tuple[str, ...] = ("native_reference",)
    cv_unit: str = "run"
    grouping_columns: tuple[str, ...] = ()
    noise_normalization: NoiseNormalizationConfig = field(default_factory=NoiseNormalizationConfig)
    fields: Mapping[str, Any] = field(default_factory=dict)

    require_explicit_grouping: bool = False
    pool_rows: bool = False

    @property
    def grouping_intent(self) -> str:
        if self.pool_rows:
            return "pool"
        return "named" if self.grouping_columns else "omitted"

    @property
    def engine(self) -> str:
        """Return the preferred engine for callers that expect one value."""

        return self.engines[0]


@dataclass(frozen=True)
class OutputRootConfig:
    """A root-ref plus relative path template output declaration."""

    name: str
    root_ref: str
    path: str
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OutputConfig:
    """Configured plan output roots."""

    roots: tuple[OutputRootConfig, ...]
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeConfig:
    """Local runtime ownership and collision policy."""

    existing_output: str = RUNTIME_EXISTING_OUTPUT_FAIL
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PublicationConfig:
    """Publication settings for future MVPA derivatives."""

    enabled: bool = False
    derivative_name: str | None = None
    write_json_sidecars: bool = True
    write_provenance: bool = True
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MissingInputPolicy:
    """How runtime steps handle missing inputs."""

    policy: str = "warn"
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProvenanceConfig:
    """Provenance metadata supplied by config."""

    schema_version: str | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MvpaSetConfig:
    """Validated plan-only MVPA set config."""

    name: str
    unit_selection: UnitSelectionConfig
    selector: SubjectSessionRunSelector
    entities: MvpaEntities
    conditions: tuple[ConditionDefinition, ...]
    pattern_sources: tuple[PatternSourceConfig, ...]
    roi_sources: tuple[RoiSourceConfig, ...]
    distance: DistanceConfig
    outputs: OutputConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    event_thresholds: EventThresholdConfig | None = None
    condition_pairs: tuple[ConditionPairConfig, ...] = ()
    threshold_sweeps: tuple[ThresholdSweepConfig, ...] = ()
    exclusions: tuple[ExclusionRule, ...] = ()
    mean_centering: MeanCenteringConfig = field(default_factory=MeanCenteringConfig)
    publication: PublicationConfig = field(default_factory=PublicationConfig)
    missing_input_policy: MissingInputPolicy = field(default_factory=MissingInputPolicy)
    provenance: ProvenanceConfig = field(default_factory=ProvenanceConfig)
    fields: Mapping[str, Any] = field(default_factory=dict)


def _resolved_pattern_source_adapter_registry(
    adapter_registry: PatternSourceAdapterRegistry | None,
) -> PatternSourceAdapterRegistry:
    if adapter_registry is not None:
        return adapter_registry
    from .pattern_source_adapters import default_pattern_source_adapter_registry

    return default_pattern_source_adapter_registry()


def validate_mvpa_set_document(
    document: Mapping[str, Any] | Any,
    *,
    adapter_registry: PatternSourceAdapterRegistry | None = None,
) -> list[str]:
    """Validate a plan-only MVPA set document.

    Validation checks dictionary shape and configured contract values only. It
    intentionally does not inspect the filesystem, discover FEAT outputs, parse
    ``design.fsf``, resolve ROI masks, extract images, or run commands.
    """

    errors: list[str] = []
    _resolve_mvpa_set_document(document, adapter_registry, errors)
    return errors


def parse_mvpa_set_document(
    document: Mapping[str, Any],
    *,
    adapter_registry: PatternSourceAdapterRegistry | None = None,
) -> MvpaSetConfig:
    """Parse a validated MVPA set document into frozen config contracts."""

    errors: list[str] = []
    config = _resolve_mvpa_set_document(document, adapter_registry, errors)
    if config is None:
        raise ValueError("; ".join(errors))
    return config


def _resolve_mvpa_set_document(
    document: Any,
    adapter_registry: PatternSourceAdapterRegistry | None,
    errors: list[str],
) -> MvpaSetConfig | None:
    if not isinstance(document, Mapping):
        errors.append("MVPA set document must contain a mapping.")
        return None
    mvpa_set = _payload_mapping(document, errors=errors)
    if not mvpa_set:
        if not errors:
            errors.append("mvpa_set must contain a nonempty mapping.")
        return None

    if mvpa_set is not document:
        _reject_wrapper_grouping(document, errors)

    name = _optional_text(mvpa_set.get("name"))
    if name is None:
        errors.append("mvpa_set.name must be defined.")
    else:
        _validate_safe_identifier(name, "mvpa_set.name", errors)

    _validate_no_personal_paths(mvpa_set, "mvpa_set", errors)
    _validate_relative_path_strings(mvpa_set, "mvpa_set", errors)

    _validate_unit_selection(mvpa_set, errors)
    _validate_selector(mvpa_set, errors)
    _validate_entities(_entities_payload(mvpa_set), errors)
    conditions = _resolve_conditions(mvpa_set, errors)
    registry = _resolved_pattern_source_adapter_registry(adapter_registry)
    _validate_pattern_sources(
        mvpa_set,
        errors,
        adapter_registry=registry,
    )
    _validate_pattern_source_selection_contract(
        mvpa_set,
        errors,
        adapter_registry=registry,
    )
    _validate_roi_sources(mvpa_set, errors)
    event_thresholds = _resolve_event_thresholds(mvpa_set, errors)
    condition_pairs = _resolve_condition_pairs(mvpa_set, tuple(row.id for row in conditions), errors)
    threshold_sweeps = _resolve_threshold_sweeps(mvpa_set, errors)
    _validate_exclusions(mvpa_set, errors)
    mean_centering = _resolve_mean_centering(mvpa_set, errors)
    distance = _resolve_distance(mvpa_set, errors)
    _validate_outputs(mvpa_set, errors)
    _validate_runtime(mvpa_set, errors)
    _validate_publication(mvpa_set, errors)
    _validate_missing_input_policy(mvpa_set, errors)
    _validate_provenance(mvpa_set, errors)
    if errors:
        return None

    selector = _parse_selector(mvpa_set)
    entities = _parse_entities(mvpa_set)
    pattern_sources = tuple(_parse_pattern_source(source) for source in _pattern_source_mappings(mvpa_set))
    roi_sources = tuple(_parse_roi_source(source) for source in _roi_source_mappings(mvpa_set))
    return MvpaSetConfig(
        name=str(mvpa_set["name"]).strip(),
        unit_selection=_parse_unit_selection(mvpa_set),
        selector=selector,
        entities=entities,
        conditions=conditions,
        pattern_sources=pattern_sources,
        roi_sources=roi_sources,
        event_thresholds=event_thresholds,
        condition_pairs=condition_pairs,
        threshold_sweeps=threshold_sweeps,
        exclusions=tuple(_parse_exclusion(rule, source_config_field=source) for rule, source in _exclusion_mapping_rows(mvpa_set)),
        mean_centering=mean_centering,
        distance=distance,
        outputs=_parse_outputs(mvpa_set),
        runtime=_parse_runtime(mvpa_set),
        publication=_parse_publication(mvpa_set),
        missing_input_policy=_parse_missing_input_policy(mvpa_set),
        provenance=_parse_provenance(mvpa_set),
        fields=dict(mvpa_set),
    )


def _payload_mapping(document: Mapping[str, Any], *, errors: list[str] | None = None) -> Mapping[str, Any]:
    if "mvpa_set" in document:
        payload = document.get("mvpa_set")
    elif _looks_like_mvpa_set_payload(document):
        payload = document
    else:
        if errors is not None:
            errors.append("mvpa_set must contain a mapping.")
        return {}
    if not isinstance(payload, Mapping):
        if errors is not None:
            errors.append("mvpa_set must contain a mapping.")
        return {}
    return payload


def _looks_like_mvpa_set_payload(document: Mapping[str, Any]) -> bool:
    return "name" in document and bool(_MVPA_PAYLOAD_KEYS.intersection(document.keys()))


def _validate_unit_selection(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    raw = mvpa_set.get("unit_selection")
    if raw is not None and not isinstance(raw, Mapping):
        errors.append("mvpa_set.unit_selection must contain a mapping when configured.")
        return

    payload = raw if isinstance(raw, Mapping) else {}
    mode = _optional_text(payload.get("mode")) or UNIT_SELECTION_LEGACY_CARTESIAN
    if mode not in ALLOWED_UNIT_SELECTION_MODES:
        errors.append(
            "mvpa_set.unit_selection.mode must be one of: "
            f"{', '.join(sorted(ALLOWED_UNIT_SELECTION_MODES))}."
        )
        return

    raw_key_columns = payload.get("key_columns")
    key_columns = _string_sequence(raw_key_columns)
    if mode == UNIT_SELECTION_EXACT:
        if raw_key_columns is not None and (
            not isinstance(raw_key_columns, Sequence)
            or isinstance(raw_key_columns, (str, bytes, bytearray))
        ):
            errors.append("mvpa_set.unit_selection.key_columns must contain an ordered list.")
        if not key_columns:
            errors.append(
                "mvpa_set.unit_selection.key_columns must define at least one column in exact_units mode."
            )
        for index, column in enumerate(key_columns):
            _validate_safe_identifier(column, f"mvpa_set.unit_selection.key_columns[{index}]", errors)
        for duplicate in _duplicates(key_columns):
            errors.append(
                f"mvpa_set.unit_selection.key_columns contains duplicate column: {duplicate}."
            )
        if "subject_id" not in key_columns:
            errors.append(
                "mvpa_set.unit_selection.key_columns must include subject_id in exact_units mode."
            )
        if _has_inline_unit_selectors(mvpa_set):
            errors.append(
                "mvpa_set exact_units selection must not be mixed with inline subject, session, or run selectors."
            )
    elif raw_key_columns is not None:
        errors.append(
            "mvpa_set.unit_selection.key_columns is only valid when mode is exact_units."
        )


def _parse_unit_selection(mvpa_set: Mapping[str, Any]) -> UnitSelectionConfig:
    raw = mvpa_set.get("unit_selection")
    payload = dict(raw) if isinstance(raw, Mapping) else {}
    mode = _optional_text(payload.get("mode")) or UNIT_SELECTION_LEGACY_CARTESIAN
    return UnitSelectionConfig(
        mode=mode,
        key_columns=tuple(_string_sequence(payload.get("key_columns"))),
        fields=payload,
    )


def _unit_selection_mode(mvpa_set: Mapping[str, Any]) -> str:
    raw = mvpa_set.get("unit_selection")
    if not isinstance(raw, Mapping):
        return UNIT_SELECTION_LEGACY_CARTESIAN
    return _optional_text(raw.get("mode")) or UNIT_SELECTION_LEGACY_CARTESIAN


def _has_inline_unit_selectors(mvpa_set: Mapping[str, Any]) -> bool:
    selector_keys = {"subject", "subjects", "session", "sessions", "run", "runs"}
    if selector_keys.intersection(mvpa_set):
        return True
    selector = mvpa_set.get("selector")
    if isinstance(selector, Mapping) and selector_keys.intersection(selector):
        return True
    cohort = mvpa_set.get("cohort")
    return isinstance(cohort, Mapping) and bool(selector_keys.intersection(cohort))


def _validate_selector(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    if _unit_selection_mode(mvpa_set) == UNIT_SELECTION_EXACT:
        return
    selector = _selector_payload(mvpa_set)
    subjects = _selector_values(selector, "subjects", "subject")
    sessions = _selector_values(selector, "sessions", "session")
    runs = _selector_values(selector, "runs", "run")
    _validate_required_selector_values(subjects, "mvpa_set.subjects", errors)
    _validate_required_selector_values(sessions, "mvpa_set.sessions", errors)
    _validate_required_selector_values(runs, "mvpa_set.runs", errors)


def _parse_selector(mvpa_set: Mapping[str, Any]) -> SubjectSessionRunSelector:
    selector = _selector_payload(mvpa_set)
    fields = dict(selector)
    return SubjectSessionRunSelector(
        subjects=tuple(_selector_values(selector, "subjects", "subject")),
        sessions=tuple(_selector_values(selector, "sessions", "session")),
        runs=tuple(_selector_values(selector, "runs", "run")),
        fields=fields,
    )


def _selector_payload(mvpa_set: Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(mvpa_set.get("selector"), Mapping):
        return mvpa_set["selector"]  # type: ignore[index]
    if isinstance(mvpa_set.get("cohort"), Mapping):
        cohort = mvpa_set["cohort"]  # type: ignore[index]
        payload: dict[str, Any] = {}
        if isinstance(cohort.get("subjects"), Mapping):
            payload["subjects"] = cohort["subjects"].get("include")  # type: ignore[index]
        elif "subjects" in cohort:
            payload["subjects"] = cohort.get("subjects")
        for key in ("sessions", "runs"):
            if key in cohort:
                payload[key] = cohort.get(key)
        for key in ("subjects", "sessions", "runs"):
            if key in mvpa_set:
                payload[key] = mvpa_set.get(key)
        return payload
    return mvpa_set


def _selector_values(selector: Mapping[str, Any], plural: str, singular: str) -> tuple[str, ...]:
    raw = selector.get(plural, selector.get(singular))
    if isinstance(raw, Mapping):
        raw = raw.get("include", raw.get("values"))
    return tuple(_string_sequence(raw))


def _validate_required_selector_values(values: Sequence[str], label: str, errors: list[str]) -> None:
    if not values:
        errors.append(f"{label} must define at least one value.")
        return
    for index, value in enumerate(values):
        item_label = f"{label}[{index}]"
        if not value:
            errors.append(f"{item_label} must be a non-empty value.")
        elif not _SAFE_SELECTOR_VALUE.fullmatch(value):
            errors.append(f"{item_label} must be a safe selector label or placeholder.")


def _validate_entities(entities: Mapping[str, Any], errors: list[str]) -> None:
    for canonical, aliases in _entity_aliases().items():
        value = _first_present(entities, aliases)
        text = _optional_text(value)
        if text is not None:
            _validate_bids_label_or_placeholder(text, f"mvpa_set.entities.{canonical}", errors)


def _parse_entities(mvpa_set: Mapping[str, Any]) -> MvpaEntities:
    entities = _entities_payload(mvpa_set)
    return MvpaEntities(
        task=_optional_text(_first_present(entities, ("task", "task_id"))),
        direction=_optional_text(_first_present(entities, ("direction", "dir"))),
        model=_optional_text(entities.get("model")),
        space=_optional_text(entities.get("space")),
        resolution=_optional_text(_first_present(entities, ("resolution", "res"))),
        acquisition=_optional_text(_first_present(entities, ("acquisition", "acq"))),
        datatype=_optional_text(entities.get("datatype")),
        fields=dict(entities),
    )


def _entities_payload(mvpa_set: Mapping[str, Any]) -> Mapping[str, Any]:
    payload: dict[str, Any] = {}
    if isinstance(mvpa_set.get("entities"), Mapping):
        payload.update(mvpa_set["entities"])  # type: ignore[arg-type]
    for alias_group in _entity_aliases().values():
        for alias in alias_group:
            if alias in mvpa_set:
                payload[alias] = mvpa_set.get(alias)
    return payload


def _entity_aliases() -> Mapping[str, tuple[str, ...]]:
    return {
        "task": ("task", "task_id"),
        "direction": ("direction", "dir"),
        "model": ("model",),
        "space": ("space",),
        "resolution": ("resolution", "res"),
        "acquisition": ("acquisition", "acq"),
        "datatype": ("datatype",),
    }


_T = TypeVar("_T")


def _agreed(values: Sequence[_T], label: str, errors: list[str], default: _T) -> _T:
    """Compare normalized declarations, including any aliases."""
    if not values:
        return default
    if any(value != values[0] for value in values[1:]):
        errors.append(f"{label} has conflicting declarations.")
    return values[0]


def _text_alias(
    row: Mapping[str, Any], keys: tuple[str, ...], label: str, errors: list[str], *, identifier: bool = False
) -> str | None:
    values = []
    for key in keys:
        if key in row:
            value = row[key]
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{label}.{key} must be a nonempty string.")
            elif identifier and value != value.strip():
                errors.append(f"{label}.{key} must have no surrounding whitespace.")
            else:
                values.append(value.strip())
    return _agreed(values, f"{label}.{keys[0]}", errors, None)


def _resolve_conditions(mvpa_set: Mapping[str, Any], errors: list[str]) -> tuple[ConditionDefinition, ...]:
    conditions = _mapping_list(mvpa_set.get("conditions"), "mvpa_set.conditions", errors, require_non_empty=True)
    resolved: list[ConditionDefinition] = []
    aliases: list[str] = []
    for index, condition in enumerate(conditions):
        label = f"mvpa_set.conditions[{index}]"
        keys = ("id", "condition_id") if "id" in condition or "condition_id" in condition else ("name",)
        condition_id = _text_alias(condition, keys, label, errors, identifier=True)
        condition_aliases = _condition_aliases(condition, label, errors)
        aliases.extend(dict.fromkeys(condition_aliases))
        _text_alias(condition, ("ev_title", "fsl_ev_title"), label, errors)
        selector = _condition_selector(condition, label, errors)
        if condition_id is None:
            errors.append(f"{label}.id must be defined.")
        else:
            _validate_safe_identifier(condition_id, f"{label}.id", errors)
            resolved.append(ConditionDefinition(condition_id, condition_aliases, selector, fields=dict(condition)))
        _validate_no_hard_coded_pe_cope_fields(condition, label, errors)
    for duplicate in _duplicates([row.id for row in resolved]):
        errors.append(f"mvpa_set.conditions contains duplicate condition id: {duplicate}.")
    for duplicate in _duplicates(aliases):
        errors.append(f"mvpa_set.conditions contains duplicate condition alias: {duplicate}.")
    return tuple(resolved)


def _condition_aliases(condition: Mapping[str, Any], label: str, errors: list[str]) -> tuple[str, ...]:
    declarations = []
    for key in ("aliases", "condition_aliases"):
        if key in condition:
            raw = condition[key]
            if isinstance(raw, (list, tuple)) and not raw:
                declarations.append(())
            else:
                declarations.append(_label_sequence(raw, f"{label}.{key}", errors))
    aliases = _agreed(declarations, f"{label}.aliases", errors, ())
    extra = _text_alias(condition, ("alias",), label, errors)
    return aliases if extra is None else (*aliases, extra)


def _same_selector(left: Any, right: Any) -> bool:
    """Compare selectors without equating booleans to numeric labels."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same_selector(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same_selector(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def _condition_selector(condition: Mapping[str, Any], label: str, errors: list[str]) -> dict[str, Any]:
    selectors = []
    for key in ("selector", "pattern_selector"):
        if key in condition:
            if not isinstance(condition[key], Mapping):
                errors.append(f"{label}.{key} must be a mapping.")
            else:
                selectors.append(condition[key])
    if len(selectors) == 2 and not _same_selector(*selectors):
        errors.append(f"{label}.selector conflicts with pattern_selector.")
    selector = dict(selectors[0]) if selectors else {}
    event_keys = ("event_id", "event_name", "ev_name")
    event = _text_alias(condition, event_keys, label, errors)
    selected = _text_alias(selector, event_keys, f"{label}.selector", errors)
    if event is not None and selected is not None and event != selected:
        errors.append(f"{label} and its selector must specify the same event_id.")
    return selector


def _validate_no_hard_coded_pe_cope_fields(payload: Any, label: str, errors: list[str]) -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            child_label = f"{label}.{key}"
            if str(key).lower() in _PE_COPE_SELECTOR_FIELDS:
                errors.append(f"{child_label} must not hard-code PE/COPE selector numbers in condition definitions.")
            _validate_no_hard_coded_pe_cope_fields(value, child_label, errors)
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            _validate_no_hard_coded_pe_cope_fields(value, f"{label}[{index}]", errors)


def _validate_pattern_sources(
    mvpa_set: Mapping[str, Any],
    errors: list[str],
    *,
    adapter_registry: PatternSourceAdapterRegistry,
) -> None:
    sources = _pattern_source_mappings(mvpa_set, errors=errors)
    for index, source in enumerate(sources):
        label = f"mvpa_set.pattern_sources[{index}]"
        name = _optional_text(source.get("name") or source.get("id"))
        if name is None:
            errors.append(f"{label}.name must be defined.")
        else:
            _validate_safe_identifier(name, f"{label}.name", errors)
        backend = _optional_text(source.get("backend"))
        if backend is None:
            errors.append(f"{label}.backend must be defined.")
        else:
            adapter = adapter_registry.adapter(backend)
            if adapter is None:
                errors.append(
                    f"{label}.backend must be one of: {', '.join(sorted(adapter_registry.names))}."
                )
            else:
                errors.extend(adapter.validate_source(source, label))
        _validate_optional_root_ref(source.get("root_ref"), f"{label}.root_ref", errors)
        _validate_source_relative_path_fields(source, label, errors)


def _parse_pattern_source(source: Mapping[str, Any]) -> PatternSourceConfig:
    return PatternSourceConfig(
        name=str(source.get("name") or source.get("id")).strip(),
        backend=str(source.get("backend")).strip(),
        root_ref=_optional_text(source.get("root_ref")),
        path=_optional_text(source.get("path") or source.get("relative_path")),
        pattern=_optional_text(source.get("pattern")),
        fields=dict(source),
    )


def _validate_pattern_source_selection_contract(
    mvpa_set: Mapping[str, Any],
    errors: list[str],
    *,
    adapter_registry: PatternSourceAdapterRegistry,
) -> None:
    sources = _pattern_source_mappings(mvpa_set)
    materialized = tuple(
        source
        for source in sources
        if _optional_text(source.get("backend")) == PATTERN_BACKEND_MATERIALIZED_PATTERN_TABLE
    )
    if materialized and _unit_selection_mode(mvpa_set) != UNIT_SELECTION_EXACT:
        errors.append(
            "mvpa_set materialized_pattern_table sources require unit_selection.mode=exact_units."
        )

    representation_kinds: set[str] = set()
    for source in sources:
        backend = _optional_text(source.get("backend"))
        adapter = adapter_registry.adapter(backend) if backend is not None else None
        if adapter is not None:
            representation_kinds.update(adapter.capabilities.representation_kinds)
    if "image" in representation_kinds and "prepared_features" in representation_kinds:
        errors.append(
            "mvpa_set must not mix image and prepared_features pattern-source representations in v1."
        )


def _pattern_source_mappings(mvpa_set: Mapping[str, Any], *, errors: list[str] | None = None) -> list[Mapping[str, Any]]:
    return _mapping_list(mvpa_set.get("pattern_sources"), "mvpa_set.pattern_sources", errors, require_non_empty=True)


def _validate_roi_sources(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    sources = _roi_source_mappings(mvpa_set, errors=errors)
    for index, source in enumerate(sources):
        label = f"mvpa_set.roi_sources[{index}]"
        name = _optional_text(source.get("name") or source.get("id"))
        if name is None:
            errors.append(f"{label}.name must be defined.")
        else:
            _validate_safe_identifier(name, f"{label}.name", errors)
        kind = _roi_source_kind(source, label, errors)
        if kind in _ROI_SET_SOURCE_TYPES:
            roi_set_ref = _optional_text(source.get("roi_set_ref") or source.get("roi_set"))
            if roi_set_ref is None:
                errors.append(f"{label}.roi_set_ref or {label}.roi_set must be defined for source {kind}.")
            else:
                _validate_safe_identifier(roi_set_ref, f"{label}.roi_set_ref", errors)
        elif kind == "explicit_masks":
            _validate_explicit_masks(source, label, errors)
        elif kind == ROI_SOURCE_MATERIALIZED_FEATURES:
            _validate_materialized_feature_identity(source, label, errors)
        _validate_optional_root_ref(source.get("root_ref"), f"{label}.root_ref", errors)
        _validate_source_relative_path_fields(source, label, errors)
        _validate_roi_source_missing(source, label, errors)


def _parse_roi_source(source: Mapping[str, Any]) -> RoiSourceConfig:
    kind = _roi_source_kind(source, "mvpa_set.roi_sources[]", [])
    masks = tuple(dict(mask) for mask in _mask_mappings(source))
    return RoiSourceConfig(
        name=str(source.get("name") or source.get("id")).strip(),
        source=kind or str(source.get("source")).strip(),
        roi_set_ref=_optional_text(source.get("roi_set_ref") or source.get("roi_set")),
        root_ref=_optional_text(source.get("root_ref")),
        path=_optional_text(source.get("path") or source.get("relative_path")),
        pattern=_optional_text(source.get("pattern") or source.get("mask_pattern")),
        masks=masks,
        fields=dict(source),
    )


def _roi_source_mappings(mvpa_set: Mapping[str, Any], *, errors: list[str] | None = None) -> list[Mapping[str, Any]]:
    return _mapping_list(mvpa_set.get("roi_sources"), "mvpa_set.roi_sources", errors, require_non_empty=True)


def _roi_source_kind(source: Mapping[str, Any], label: str, errors: list[str]) -> str | None:
    source_text = _optional_text(source.get("source"))
    has_roi_ref = _optional_text(source.get("roi_set_ref") or source.get("roi_set")) is not None
    has_masks = _has_mask_declarations(source) or ("mask_template" in source and not has_roi_ref)
    if source_text is not None:
        if source_text not in ALLOWED_ROI_SOURCE_TYPES:
            errors.append(f"{label}.source must be one of: {', '.join(sorted(ALLOWED_ROI_SOURCE_TYPES))}.")
            return None
        if source_text in _ROI_SET_SOURCE_TYPES and has_masks:
            errors.append(f"{label} must not mix roi_set references with explicit mask declarations.")
        if source_text == "explicit_masks" and has_roi_ref:
            errors.append(f"{label} must not mix explicit mask declarations with roi_set references.")
        if source_text == ROI_SOURCE_MATERIALIZED_FEATURES and (has_roi_ref or has_masks):
            errors.append(
                f"{label} materialized feature identities must not declare ROI-set references or mask paths."
            )
        return source_text
    if has_roi_ref and has_masks:
        errors.append(f"{label} must not mix roi_set references with explicit mask declarations.")
        return None
    if has_roi_ref:
        return ROI_SOURCE_ROI_SET
    if has_masks:
        return ROI_SOURCE_EXPLICIT_MASKS
    errors.append(f"{label}.source must be one of: {', '.join(sorted(ALLOWED_ROI_SOURCE_TYPES))}.")
    return None


def _validate_roi_source_missing(source: Mapping[str, Any], label: str, errors: list[str]) -> None:
    missing = source.get("missing")
    if missing is None:
        return
    if not isinstance(missing, Mapping):
        errors.append(f"{label}.missing must contain a mapping when configured.")
        return
    for key, value in missing.items():
        key_text = str(key)
        if key_text not in _ROI_SOURCE_MISSING_KEYS:
            continue
        policy = _optional_text(value)
        if policy not in ALLOWED_MISSING_INPUT_POLICIES:
            errors.append(
                f"{label}.missing.{key_text} must be one of: "
                f"{', '.join(sorted(ALLOWED_MISSING_INPUT_POLICIES))}."
            )


def _validate_explicit_masks(source: Mapping[str, Any], label: str, errors: list[str]) -> None:
    masks = _mask_mappings(source, errors=errors, label=f"{label}.masks")
    if not masks:
        path_value = _source_path_value(source)
        if path_value is None:
            errors.append(f"{label}.masks or {label}.path must define at least one explicit mask reference.")
            return
        root_ref = _optional_text(source.get("root_ref"))
        root = _optional_text(source.get("root"))
        if root_ref is None and root is None:
            errors.append(f"{label}.root_ref must be defined for explicit mask references.")
        else:
            if root_ref is not None:
                _validate_safe_identifier(root_ref, f"{label}.root_ref", errors)
        _validate_relative_path(path_value, f"{label}.path", errors)
        return
    source_root_ref = _optional_text(source.get("root_ref"))
    source_root = _optional_text(source.get("root"))
    for index, mask in enumerate(masks):
        mask_label = f"{label}.masks[{index}]"
        roi_label = _optional_text(mask.get("label") or mask.get("roi_label"))
        if roi_label is not None:
            _validate_bids_label_or_placeholder(roi_label, f"{mask_label}.label", errors)
        root_ref = _optional_text(mask.get("root_ref")) or source_root_ref
        root = _optional_text(mask.get("root")) or source_root
        if root_ref is None and root is None:
            errors.append(f"{mask_label}.root_ref must be defined for explicit mask references.")
        else:
            if root_ref is not None:
                _validate_safe_identifier(root_ref, f"{mask_label}.root_ref", errors)
        path_value = _mask_path_value(mask)
        if path_value is None:
            errors.append(f"{mask_label}.path or {mask_label}.pattern must be defined for explicit mask references.")
        else:
            _validate_relative_path(path_value, f"{mask_label}.path", errors)


def _validate_materialized_feature_identity(
    source: Mapping[str, Any],
    label: str,
    errors: list[str],
) -> None:
    labels = _string_sequence(source.get("roi_labels"))
    if not labels:
        errors.append(f"{label}.roi_labels must define at least one prepared-vector ROI label.")
    for index, roi_label in enumerate(labels):
        _validate_safe_identifier(roi_label, f"{label}.roi_labels[{index}]", errors)
    for field_name in ("feature_space_id", "roi_definition_id"):
        value = _optional_text(source.get(field_name))
        if value is None:
            errors.append(f"{label}.{field_name} must be defined for materialized feature identities.")
        else:
            _validate_safe_identifier(value, f"{label}.{field_name}", errors)


def _has_mask_declarations(source: Mapping[str, Any]) -> bool:
    return any(
        key in source
        for key in (
            "masks",
            "mask",
            "roi_masks",
            "explicit_masks",
            "path",
            "relative_path",
            "pattern",
            "mask_path",
            "mask_pattern",
        )
    )


def _mask_mappings(
    source: Mapping[str, Any],
    *,
    errors: list[str] | None = None,
    label: str = "masks",
) -> list[Mapping[str, Any]]:
    raw = source.get("masks", source.get("roi_masks", source.get("explicit_masks", source.get("mask"))))
    if isinstance(raw, Mapping):
        return [raw]
    return _mapping_list(raw, label, errors, require_non_empty=False)


def _mask_path_value(mask: Mapping[str, Any]) -> str | None:
    return _optional_text(
        mask.get("path")
        or mask.get("relative_path")
        or mask.get("pattern")
        or mask.get("mask_path")
        or mask.get("mask_pattern")
        or mask.get("mask_template")
    )


def _source_path_value(source: Mapping[str, Any]) -> str | None:
    return _optional_text(
        source.get("path")
        or source.get("relative_path")
        or source.get("pattern")
        or source.get("mask_path")
        or source.get("mask_pattern")
        or source.get("mask_template")
    )


def _count_alias(
    row: Mapping[str, Any], keys: tuple[str, ...], label: str, errors: list[str]
) -> int | None:
    values = []
    for key in keys:
        if key in row:
            value = _optional_strict_int(row[key])
            if value is None or value < 0:
                errors.append(f"{label}.{key} must be a non-negative integer.")
            else:
                values.append(value)
    return _agreed(values, f"{label}.{keys[0]}", errors, None)


_SWEEP_MINIMA = {"min_events", "min_observations", "min_events_per_condition", "min_observations_per_condition"}


def _resolve_event_thresholds(mvpa_set: Mapping[str, Any], errors: list[str]) -> EventThresholdConfig | None:
    events = mvpa_set.get("events")
    declarations = []
    if "event_thresholds" in mvpa_set:
        declarations.append(mvpa_set["event_thresholds"])
    if isinstance(events, Mapping) and "thresholds" in events:
        declarations.append(events["thresholds"])

    label = "mvpa_set.event_thresholds"
    normalized = []
    for row in declarations:
        if not isinstance(row, Mapping):
            errors.append(f"{label} must contain a mapping.")
            continue
        if _SWEEP_MINIMA.intersection(row):
            errors.append(f"{label} cannot contain sweep minima. Use mvpa_set.threshold_sweeps.")
        fields = dict(row)
        for key in ("min_events_per_condition_per_run", "min_runs_per_condition"):
            if key in row:
                fields[key] = _count_alias(row, (key,), label, errors)
        normalized.append(fields)
    fields = _agreed(normalized, label, errors, None)
    if fields is None:
        return None
    return EventThresholdConfig(
        min_events_per_condition_per_run=fields.get("min_events_per_condition_per_run"),
        min_runs_per_condition=fields.get("min_runs_per_condition"),
        fields=fields,
    )


def _resolve_condition_pairs(
    mvpa_set: Mapping[str, Any], configured: tuple[str, ...], errors: list[str]
) -> tuple[ConditionPairConfig, ...]:
    distance = mvpa_set.get("distance")
    declarations = []
    for source in (mvpa_set, distance):
        if isinstance(source, Mapping) and "condition_pairs" in source:
            rows = _condition_pair_mappings(source["condition_pairs"], configured, errors)
            declarations.append(_resolve_pair_rows(rows, set(configured), errors))
    if len(declarations) == 2:
        first, second = declarations
        if len(first) != len(second) or any(
            (a.id, a.condition_id_a, a.condition_id_b) != (b.id, b.condition_id_a, b.condition_id_b)
            for a, b in zip(first, second)
        ):
            errors.append("mvpa_set.condition_pairs conflicts with mvpa_set.distance.condition_pairs.")
    return declarations[0] if declarations else ()


def _resolve_pair_rows(
    rows: Sequence[Mapping[str, Any]], condition_ids: set[str], errors: list[str]
) -> tuple[ConditionPairConfig, ...]:
    pairs = []
    seen_pairs: set[frozenset[str]] = set()
    seen_ids: set[str] = set()
    for index, pair in enumerate(rows):
        label = f"mvpa_set.condition_pairs[{index}]"
        left = _text_alias(pair, ("left", "condition_id_a", "condition_a"), label, errors, identifier=True)
        right = _text_alias(pair, ("right", "condition_id_b", "condition_b"), label, errors, identifier=True)
        if left is None or right is None:
            errors.append(f"{label} must define both left and right condition ids.")
            continue
        for side, value in (("left", left), ("right", right)):
            _validate_selector_label(value, f"{label}.{side}", errors)
            if value not in condition_ids:
                errors.append(f"{label}.{side} references unknown condition id: {value}.")
        if left == right:
            errors.append(f"{label} must contain two distinct condition ids.")
        pair_key = frozenset((left, right))
        if pair_key in seen_pairs:
            errors.append(f"mvpa_set.condition_pairs contains duplicate unordered pair: {left}/{right}.")
        seen_pairs.add(pair_key)
        pair_id = _text_alias(pair, ("id", "name"), label, errors, identifier=True) or _generated_pair_id(left, right)
        _validate_safe_identifier(pair_id, f"{label}.id", errors)
        if pair_id in seen_ids:
            errors.append(f"mvpa_set.condition_pairs contains duplicate pair id: {pair_id}.")
        seen_ids.add(pair_id)
        pairs.append(ConditionPairConfig(pair_id, left, right, fields=dict(pair)))
    return tuple(pairs)


def _condition_pair_mappings(
    raw: Any, configured: tuple[str, ...], errors: list[str]
) -> list[Mapping[str, Any]]:
    label = "mvpa_set.condition_pairs"
    if not isinstance(raw, Mapping):
        return _mapping_list(raw, label, errors, require_non_empty=True)
    if "mode" in raw:
        return _condition_pair_mappings_from_mode(raw, configured, errors)
    if not raw:
        errors.append(f"{label} must define at least one pair.")
    rows = []
    for pair_id, value in raw.items():
        if not isinstance(pair_id, str) or not pair_id.strip():
            errors.append(f"{label} keys must be nonempty pair ids.")
            continue
        if isinstance(value, Mapping):
            row = dict(value)
            if "id" in row and row["id"] != pair_id:
                errors.append(f"{label} mapping key and pair id must agree.")
            row.setdefault("id", pair_id)
            rows.append(row)
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            rows.append({"id": pair_id, "left": value[0], "right": value[1]})
        else:
            errors.append(f"{label} entries must contain a mapping or two condition ids.")
    return rows


def _label_sequence(
    raw: Any, label: str, errors: list[str], *, identifiers: bool = False
) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = (raw,)
    if not isinstance(raw, (list, tuple)) or not raw or any(
        not isinstance(value, str) or not value.strip() for value in raw
    ):
        errors.append(f"{label} must define one or more nonempty strings.")
        return ()
    return tuple(raw) if identifiers else tuple(value.strip() for value in raw)


def _condition_pair_mappings_from_mode(
    raw: Mapping[str, Any], configured: tuple[str, ...], errors: list[str]
) -> list[Mapping[str, Any]]:
    label = "mvpa_set.condition_pairs"
    if _text_alias(raw, ("mode",), label, errors) != CONDITION_PAIR_MODE_ALL_PAIRS:
        errors.append(f"{label}.mode must be {CONDITION_PAIR_MODE_ALL_PAIRS!r}.")
        return []
    before = len(errors)
    if set(raw).difference({"mode", "conditions", "condition_ids", "id_template", "pair_id_template", "notes"}):
        errors.append(f"{label} in all_pairs mode accepts only a condition list, an ID template and notes.")
    selections = [
        _label_sequence(raw[key], f"{label}.{key}", errors, identifiers=True)
        for key in ("conditions", "condition_ids") if key in raw
    ]
    selected = _agreed(selections, f"{label}.conditions", errors, configured)
    if len(selected) < 2:
        errors.append(f"{label}.conditions must define at least two conditions for all_pairs mode.")
    for duplicate in _duplicates(selected):
        errors.append(f"{label}.conditions contains duplicate condition id: {duplicate}.")
    known = set(configured)
    for condition_id in selected:
        if not _SAFE_SELECTOR_VALUE.fullmatch(condition_id):
            errors.append(f"{label}.conditions contains unsafe condition id: {condition_id}.")
        elif condition_id not in known:
            errors.append(f"{label}.conditions references unknown condition id: {condition_id}.")
    templates = []
    for key in ("id_template", "pair_id_template"):
        template = _text_alias(raw, (key,), label, errors)
        if template is not None:
            templates.append(template.replace("{condition_a}", "{left}").replace("{condition_b}", "{right}"))
    template = _agreed(templates, f"{label}.id_template", errors, "{left}_minus_{right}")
    if len(errors) > before:
        return []
    return [
        {
            "id": template.replace("{left}", left).replace("{right}", right),
            "left": left,
            "right": right,
            "mode": CONDITION_PAIR_MODE_ALL_PAIRS,
        }
        for index, left in enumerate(selected)
        for right in selected[index + 1:]
    ]


def _resolve_threshold_sweeps(
    mvpa_set: Mapping[str, Any], errors: list[str]
) -> tuple[ThresholdSweepConfig, ...]:
    thresholds = mvpa_set.get("thresholds")
    declarations = []
    if "threshold_sweeps" in mvpa_set:
        declarations.append(_resolve_sweep_rows(mvpa_set["threshold_sweeps"], errors))
    if isinstance(thresholds, Mapping) and "sweeps" in thresholds:
        declarations.append(_resolve_sweep_rows(thresholds["sweeps"], errors))
    if len(declarations) == 2:
        first, second = declarations
        if len(first) != len(second) or any(
            (a.id, a.min_events, a.min_observations) != (b.id, b.min_events, b.min_observations)
            for a, b in zip(first, second)
        ):
            errors.append("mvpa_set.threshold_sweeps conflicts with mvpa_set.thresholds.sweeps.")
    return declarations[0] if declarations else ()


def _resolve_sweep_rows(raw: Any, errors: list[str]) -> tuple[ThresholdSweepConfig, ...]:
    if not isinstance(raw, list):
        errors.append("mvpa_set.threshold_sweeps must contain a list.")
        return ()
    sweeps = []
    seen: set[str] = set()
    for index, row in enumerate(_mapping_list(raw, "mvpa_set.threshold_sweeps", errors, require_non_empty=False)):
        label = f"mvpa_set.threshold_sweeps[{index}]"
        if set(row).difference(_SWEEP_MINIMA, {"id", "name"}):
            errors.append(f"{label} contains unsupported fields. Use id, min_events or min_observations.")
        sweep_id = _text_alias(row, ("id", "name"), label, errors, identifier=True) or f"threshold-{index + 1}"
        _validate_safe_identifier(sweep_id, f"{label}.id", errors)
        if sweep_id in seen:
            errors.append(f"{label} contains duplicate threshold id: {sweep_id}.")
        seen.add(sweep_id)
        events = _count_alias(row, ("min_events", "min_events_per_condition"), label, errors)
        observations = _count_alias(row, ("min_observations", "min_observations_per_condition"), label, errors)
        if events is None and observations is None:
            errors.append(f"{label} must define min_events or min_observations.")
        sweeps.append(ThresholdSweepConfig(sweep_id, events, observations, fields=dict(row)))
    return tuple(sweeps)


def _validate_exclusions(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    rules = _exclusion_mapping_rows(mvpa_set)
    for index, (rule, source_config_field) in enumerate(rules):
        label = f"{source_config_field}[{index}]"
        rule_id = _optional_text(rule.get("id") or rule.get("name"))
        if rule_id is None:
            errors.append(f"{label}.id must be defined.")
        else:
            _validate_safe_identifier(rule_id, f"{label}.id", errors)
        selectors = rule.get("match") if isinstance(rule.get("match"), Mapping) else rule
        if isinstance(selectors, Mapping):
            for key in ("subject", "subject_id", "session", "session_id", "run", "run_id"):
                value = _optional_text(selectors.get(key))
                if value is not None:
                    _validate_selector_label(value, f"{label}.{key}", errors)


def _parse_exclusion(rule: Mapping[str, Any], *, source_config_field: str) -> ExclusionRule:
    payload = dict(rule)
    match = payload.get("match")
    if isinstance(match, Mapping):
        payload.update(match)
    return ExclusionRule(
        id=str(rule.get("id") or rule.get("name")).strip(),
        reason=_optional_text(rule.get("reason")),
        subject_id=_optional_text(_first_present(payload, ("subject_id", "subject"))),
        session_id=_optional_text(_first_present(payload, ("session_id", "session"))),
        run_id=_optional_text(_first_present(payload, ("run_id", "run"))),
        source_config_field=source_config_field,
        fields=dict(rule),
    )


def _exclusion_mappings(mvpa_set: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [row for row, _source in _exclusion_mapping_rows(mvpa_set)]


def _exclusion_mapping_rows(mvpa_set: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], str]]:
    rows: list[tuple[Mapping[str, Any], str]] = []
    exclusions = mvpa_set.get("exclusions")
    if isinstance(exclusions, Mapping):
        rows.extend(
            (row, "mvpa_set.exclusions.rules")
            for row in _mapping_list(exclusions.get("rules"), "mvpa_set.exclusions.rules", None, require_non_empty=False)
        )
    rows.extend(
        (row, "mvpa_set.run_exclusions")
        for row in _mapping_list(mvpa_set.get("run_exclusions"), "mvpa_set.run_exclusions", None, require_non_empty=False)
    )
    rows.extend(
        (row, "mvpa_set.exclusion_rules")
        for row in _mapping_list(mvpa_set.get("exclusion_rules"), "mvpa_set.exclusion_rules", None, require_non_empty=False)
    )
    return rows


def _resolve_mean_centering(mvpa_set: Mapping[str, Any], errors: list[str]) -> MeanCenteringConfig:
    declarations = []
    for key in ("within_roi_mean_centering", "mean_centering"):
        if key not in mvpa_set:
            continue
        label = f"mvpa_set.{key}"
        raw = mvpa_set[key]
        payload = dict(raw) if isinstance(raw, Mapping) else {"enabled": raw}
        if set(payload).difference({"enabled", "within_roi", "scope"}):
            errors.append(f"{label} accepts only enabled, within_roi and scope.")
        flags = []
        for flag in ("enabled", "within_roi"):
            if flag in payload:
                if not isinstance(payload[flag], bool):
                    errors.append(f"{label}.{flag} must be a boolean.")
                else:
                    flags.append(payload[flag])
        enabled = _agreed(flags, label, errors, key == "within_roi_mean_centering")
        scope = _text_alias(payload, ("scope",), label, errors)
        expected = "roi" if enabled else "none"
        if scope is not None and scope not in _ALLOWED_MEAN_CENTERING_SCOPES:
            errors.append(f"{label}.scope must be none, roi or within_roi.")
        elif scope is not None and ("roi" if scope == "within_roi" else scope) != expected:
            errors.append(f"{label}.scope must agree with enabled (expected {expected}).")
        payload.update(enabled=enabled, scope=expected)
        declarations.append(MeanCenteringConfig(enabled=enabled, scope=expected, fields=payload))
    if len(declarations) == 2 and declarations[0].enabled != declarations[1].enabled:
        errors.append("mvpa_set.mean_centering conflicts with within_roi_mean_centering.")
    return declarations[0] if declarations else MeanCenteringConfig(fields={"enabled": False, "scope": "none"})


def _generated_pair_id(left: str, right: str) -> str:
    return f"{_safe_generated_label(left)}__{_safe_generated_label(right)}"


def _safe_generated_label(value: str) -> str:
    text = "".join(character if character.isalnum() or character in {"-", "_", "."} else "_" for character in value)
    return text.strip("._-") or "condition"


def _validate_selector_label(value: str, label: str, errors: list[str]) -> None:
    if not _SAFE_SELECTOR_VALUE.fullmatch(value):
        errors.append(f"{label} must be a safe selector label or placeholder.")


def _resolve_distance(mvpa_set: Mapping[str, Any], errors: list[str]) -> DistanceConfig:
    distance = mvpa_set.get("distance")
    if not isinstance(distance, Mapping):
        errors.append("mvpa_set.distance must contain a mapping.")
        return DistanceConfig()
    metrics = _agreed(
        [
            _label_sequence(distance[key], f"mvpa_set.distance.{key}", errors)
            for key in ("metrics", "metric") if key in distance
        ],
        "mvpa_set.distance.metrics", errors, (METRIC_CROSSNOBIS,),
    )
    if not set(metrics).issubset(ALLOWED_METRICS):
        errors.append(f"mvpa_set.distance.metrics must contain only: {', '.join(sorted(ALLOWED_METRICS))}.")
    engines = _agreed(
        [
            _engine_sequence(distance[key], f"mvpa_set.distance.{key}", errors)
            for key in ("engine", "engines", "engine_name") if key in distance
        ],
        "mvpa_set.distance.engine", errors, (ENGINE_NATIVE_REFERENCE,),
    )
    if not set(engines).issubset(ALLOWED_ENGINES):
        errors.append(f"mvpa_set.distance.engine must be one of: {', '.join(sorted(ALLOWED_ENGINES))}.")
    cv_unit, grouping, required, pool = _resolve_cross_validation(mvpa_set, distance, errors)
    for key, values in (("metrics", metrics), ("engines", engines), ("grouping_columns", grouping)):
        if len(set(values)) != len(values):
            errors.append(f"mvpa_set.distance.{key} must not contain duplicates.")
    noise = _resolve_noise_normalization(mvpa_set, distance, errors)
    if ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1 in engines and noise.method != NOISE_NORMALIZATION_DIAGONAL:
        errors.append("mvpa_set.distance.engine manual_diagonal_crossnobis_v1 requires diagonal noise normalization.")
    return DistanceConfig(
        metrics=metrics,
        engines=engines,
        cv_unit=cv_unit,
        grouping_columns=grouping,
        noise_normalization=noise,
        fields=dict(distance),
        require_explicit_grouping=required,
        pool_rows=pool,
    )


def _engine_sequence(raw: Any, label: str, errors: list[str]) -> tuple[str, ...]:
    if isinstance(raw, Mapping):
        raw = [raw[key] for key in ("preferred", "fallback", "name") if key in raw]
    return _label_sequence(raw, label, errors)


def _resolve_cross_validation(
    mvpa_set: Mapping[str, Any], distance: Mapping[str, Any], errors: list[str]
) -> tuple[str, tuple[str, ...], bool, bool]:
    label = "mvpa_set.distance"
    _reject_misplaced_grouping(mvpa_set, "mvpa_set", errors, allow_columns=True)
    _reject_misplaced_grouping(distance, label, errors, allow_columns=True)
    selection = mvpa_set.get("unit_selection")
    if isinstance(selection, Mapping):
        _reject_misplaced_grouping(selection, "mvpa_set.unit_selection", errors, allow_columns=False)
    for key in ("cv_unit", "cross_validation", "cv"):
        if key in mvpa_set:
            errors.append(f"mvpa_set.{key} must be configured under {label}.")
    for key in ("unit", "group_by"):
        if key in distance:
            errors.append(f"{label}.{key} belongs under {label}.cross_validation.")

    python_only = {"minimum_cv_units", "require_balanced_condition_cv"}
    sources = [(label, distance)]
    for key in ("cross_validation", "cv"):
        if key not in distance:
            continue
        cv = distance[key]
        if not isinstance(cv, Mapping):
            errors.append(f"{label}.{key} must contain a mapping.")
            continue
        if set(cv).difference({"unit", "grouping_columns", "group_by", "require_explicit_grouping", "pool_rows"}, python_only):
            errors.append(f"{label}.{key} accepts only unit, grouping_columns, group_by, require_explicit_grouping and pool_rows.")
        sources.append((f"{label}.{key}", cv))

    requirements: list[bool] = []
    pools: list[bool] = []
    for path, source in sources[1:]:
        if "require_explicit_grouping" in source:
            requirement = source["require_explicit_grouping"]
            if not isinstance(requirement, bool):
                errors.append(f"{path}.require_explicit_grouping must be a boolean.")
            else:
                requirements.append(requirement)
        if "pool_rows" in source:
            if source["pool_rows"] is not True:
                errors.append(f"{path}.pool_rows must be true when declared.")
            else:
                pools.append(True)

    units = []
    groups = []
    for path, source in [*sources, ("mvpa_set", mvpa_set)]:
        for key in sorted(python_only.intersection(source)):
            errors.append(f"{path}.{key} is only supported by the Python distance API.")
        if path != "mvpa_set":
            unit = _text_alias(source, ("cv_unit",) if path == label else ("unit",), path, errors)
            if unit is not None:
                units.append(unit)
        for key in ("grouping_columns", "group_by"):
            if key in source:
                groups.append(_label_sequence(source[key], f"{path}.{key}", errors))
    cv_unit = _agreed(units, f"{label}.cross_validation.unit", errors, CV_UNIT_RUN)
    if cv_unit not in ALLOWED_CV_UNITS:
        errors.append(f"{label}.cross_validation.unit must be one of: {', '.join(sorted(ALLOWED_CV_UNITS))}.")
    grouping = _agreed(groups, f"{label}.grouping_columns", errors, ())
    for index, column in enumerate(grouping):
        _validate_safe_identifier(column, f"{label}.grouping_columns[{index}]", errors)
    if pools and groups:
        errors.append(f"{label} cannot declare both pool_rows and grouping columns.")
    required = _agreed(requirements, f"{label}.require_explicit_grouping", errors, False)
    return cv_unit, grouping, required, bool(pools)


def _reject_wrapper_grouping(document: Mapping[str, Any], errors: list[str]) -> None:
    _reject_misplaced_grouping(document, "document", errors, allow_columns=False)
    distance = document.get("distance")
    if isinstance(distance, Mapping):
        _reject_misplaced_grouping(distance, "document.distance", errors, allow_columns=False)


def _reject_misplaced_grouping(
    source: Mapping[str, Any], path: str, errors: list[str], *, allow_columns: bool
) -> None:
    keys = {"require_explicit_grouping", "pool_rows", "grouping_colums", "grouping_column"}
    if not allow_columns:
        keys.update({"grouping_columns", "group_by", "cross_validation", "cv"})
    for key in sorted(keys.intersection(source)):
        errors.append(f"{path}.{key} is an invalid grouping control at this location.")


def resolve_managed_grouping(
    document: Mapping[str, Any], *, require_explicit_grouping: bool = False
) -> tuple[tuple[str, ...] | None, bool]:
    """Resolve the current managed grouping decision and effective requirement."""
    if not isinstance(require_explicit_grouping, bool):
        raise ValueError("require_explicit_grouping must be a boolean.")
    errors: list[str] = []
    payload = _payload_mapping(document, errors=errors)
    if payload is not document:
        _reject_wrapper_grouping(document, errors)
    distance = payload.get("distance")
    _, columns, configured, pool = _resolve_cross_validation(
        payload, distance if isinstance(distance, Mapping) else {}, errors
    )
    if len(set(columns)) != len(columns):
        errors.append("mvpa_set.distance.grouping_columns must not contain duplicates.")
    required = configured or require_explicit_grouping
    if required and not columns and not pool:
        errors.append("Explicit grouping is required. Declare grouping columns or distance.cross_validation.pool_rows: true.")
    if errors:
        raise ValueError("; ".join(errors))
    return (columns if columns or pool else None), required


def _resolve_noise_normalization(
    mvpa_set: Mapping[str, Any], distance: Mapping[str, Any], errors: list[str]
) -> NoiseNormalizationConfig:
    declarations = []
    for source in (distance, mvpa_set):
        if "noise_normalization" in source:
            raw = source["noise_normalization"]
            payload = raw if isinstance(raw, Mapping) else {"method": raw}
            declarations.append(_resolve_noise_fields(payload, errors))
    if len(declarations) == 2:
        first, second = declarations
        for field_name in (
            "method", "variance_source", "nonpositive_policy",
            "min_retained_features", "warn_dropped_feature_fraction",
        ):
            if getattr(first, field_name) != getattr(second, field_name):
                errors.append(
                    f"mvpa_set.distance.noise_normalization.{field_name} conflicts with mvpa_set.noise_normalization."
                )
    return declarations[0] if declarations else NoiseNormalizationConfig()


def _resolve_noise_fields(payload: Mapping[str, Any], errors: list[str]) -> NoiseNormalizationConfig:
    label = "mvpa_set.distance.noise_normalization"
    method = _text_alias(payload, ("method",), label, errors) or NOISE_NORMALIZATION_IDENTITY
    if method not in ALLOWED_NOISE_NORMALIZATION_METHODS:
        errors.append(f"{label}.method must be one of: {', '.join(sorted(ALLOWED_NOISE_NORMALIZATION_METHODS))}.")
    policies = []
    for key in ("nonpositive_policy", "nonpositive"):
        policy = _text_alias(payload, (key,), label, errors)
        if policy is not None:
            if policy not in ALLOWED_NOISE_NONPOSITIVE_POLICIES:
                allowed = ", ".join(sorted(ALLOWED_NOISE_NONPOSITIVE_POLICIES))
                errors.append(f"{label}.{key} must be one of: {allowed}.")
            policies.append(_normalized_noise_nonpositive_policy(policy))
    min_retained = _optional_positive_int(payload.get("min_retained_features", DEFAULT_MIN_RETAINED_FEATURES))
    if min_retained is None:
        errors.append(f"{label}.min_retained_features must be an integer of at least 1.")
    fraction = _optional_fraction(payload.get("warn_dropped_feature_fraction", DEFAULT_WARN_DROPPED_FEATURE_FRACTION))
    if fraction is None:
        errors.append(f"{label}.warn_dropped_feature_fraction must be between 0 and 1.")
    return NoiseNormalizationConfig(
        method=method,
        variance_source=_text_alias(payload, ("variance_source",), label, errors),
        nonpositive_policy=_agreed(policies, f"{label}.nonpositive_policy", errors, DEFAULT_NOISE_NONPOSITIVE_POLICY),
        min_retained_features=min_retained or DEFAULT_MIN_RETAINED_FEATURES,
        warn_dropped_feature_fraction=fraction if fraction is not None else DEFAULT_WARN_DROPPED_FEATURE_FRACTION,
        fields=dict(payload),
    )


def _validate_outputs(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    outputs = mvpa_set.get("outputs")
    if not isinstance(outputs, Mapping):
        errors.append("mvpa_set.outputs must contain at least one root-ref output declaration.")
        return
    roots = _output_root_mappings(outputs, errors=errors)
    if not roots:
        errors.append("mvpa_set.outputs must contain at least one root-ref output declaration.")
        return
    for name, root in roots:
        label = f"mvpa_set.outputs.{name}"
        root_ref = _optional_text(root.get("root_ref"))
        if root_ref is None:
            errors.append(f"{label}.root_ref must be defined.")
        else:
            _validate_safe_identifier(root_ref, f"{label}.root_ref", errors)
        path = _optional_text(root.get("path") or root.get("relative_path"))
        if path is None:
            errors.append(f"{label}.path must be defined.")
        else:
            _validate_relative_path(path, f"{label}.path", errors)


def _parse_outputs(mvpa_set: Mapping[str, Any]) -> OutputConfig:
    outputs = mvpa_set["outputs"]
    assert isinstance(outputs, Mapping)
    roots = tuple(
        OutputRootConfig(
            name=name,
            root_ref=str(root["root_ref"]).strip(),
            path=str(root.get("path") or root.get("relative_path")).strip(),
            fields=dict(root),
        )
        for name, root in _output_root_mappings(outputs)
    )
    return OutputConfig(roots=roots, fields=dict(outputs))


def _validate_runtime(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    runtime = mvpa_set.get("runtime")
    if runtime is None:
        return
    if not isinstance(runtime, Mapping):
        errors.append("mvpa_set.runtime must contain a mapping when declared.")
        return
    unsupported = sorted(str(key) for key in runtime if str(key) != "existing_output")
    if unsupported:
        errors.append(
            "mvpa_set.runtime supports only existing_output in v1; unsupported fields: "
            + ", ".join(unsupported)
            + "."
        )
    policy = _optional_text(runtime.get("existing_output")) or RUNTIME_EXISTING_OUTPUT_FAIL
    if policy != RUNTIME_EXISTING_OUTPUT_FAIL:
        errors.append("mvpa_set.runtime.existing_output must be 'fail' in v1.")


def _parse_runtime(mvpa_set: Mapping[str, Any]) -> RuntimeConfig:
    runtime = mvpa_set.get("runtime")
    if not isinstance(runtime, Mapping):
        return RuntimeConfig()
    return RuntimeConfig(
        existing_output=_optional_text(runtime.get("existing_output")) or RUNTIME_EXISTING_OUTPUT_FAIL,
        fields=dict(runtime),
    )


def _output_root_mappings(
    outputs: Mapping[str, Any],
    *,
    errors: list[str] | None = None,
) -> list[tuple[str, Mapping[str, Any]]]:
    if "root_ref" in outputs or "path" in outputs or "relative_path" in outputs:
        return [("root", outputs)]
    roots: list[tuple[str, Mapping[str, Any]]] = []
    for key, value in outputs.items():
        if isinstance(value, Mapping):
            if _is_output_root_key(str(key)) or "root_ref" in value or "path" in value or "relative_path" in value:
                roots.append((str(key), value))
        elif _is_output_root_key(str(key)) and errors is not None:
            errors.append(f"mvpa_set.outputs.{key} must contain a mapping.")
    return roots


def _is_output_root_key(key: str) -> bool:
    return key.endswith("_root") or key in {"runtime", "published", "publication", "derivative", "report"}


def _validate_publication(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    publication = mvpa_set.get("publication")
    if publication is None:
        return
    if not isinstance(publication, Mapping):
        errors.append("mvpa_set.publication must contain a mapping when declared.")
        return
    derivative_name = _optional_text(publication.get("derivative_name"))
    if derivative_name is not None:
        _validate_path_segment(derivative_name, "mvpa_set.publication.derivative_name", errors)


def _parse_publication(mvpa_set: Mapping[str, Any]) -> PublicationConfig:
    publication = mvpa_set.get("publication")
    if not isinstance(publication, Mapping):
        return PublicationConfig()
    return PublicationConfig(
        enabled=bool(publication.get("enabled", False)),
        derivative_name=_optional_text(publication.get("derivative_name")),
        write_json_sidecars=bool(publication.get("write_json_sidecars", True)),
        write_provenance=bool(publication.get("write_provenance", True)),
        fields=dict(publication),
    )


def _validate_missing_input_policy(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    policy = _missing_input_policy_value(mvpa_set)
    if policy not in ALLOWED_MISSING_INPUT_POLICIES:
        errors.append(f"mvpa_set.missing_input_policy must be one of: {', '.join(sorted(ALLOWED_MISSING_INPUT_POLICIES))}.")


def _parse_missing_input_policy(mvpa_set: Mapping[str, Any]) -> MissingInputPolicy:
    raw = mvpa_set.get("missing_input_policy", mvpa_set.get("missing_inputs", mvpa_set.get("missing_input")))
    fields = dict(raw) if isinstance(raw, Mapping) else {}
    return MissingInputPolicy(policy=_missing_input_policy_value(mvpa_set), fields=fields)


def _missing_input_policy_value(mvpa_set: Mapping[str, Any]) -> str:
    raw = mvpa_set.get("missing_input_policy", mvpa_set.get("missing_inputs", mvpa_set.get("missing_input")))
    if isinstance(raw, Mapping):
        raw = raw.get("policy", raw.get("value"))
    return _optional_text(raw) or "warn"


def _validate_provenance(mvpa_set: Mapping[str, Any], errors: list[str]) -> None:
    provenance = mvpa_set.get("provenance")
    if provenance is not None and not isinstance(provenance, Mapping):
        errors.append("mvpa_set.provenance must contain a mapping when declared.")


def _parse_provenance(mvpa_set: Mapping[str, Any]) -> ProvenanceConfig:
    provenance = mvpa_set.get("provenance")
    if not isinstance(provenance, Mapping):
        return ProvenanceConfig()
    return ProvenanceConfig(
        schema_version=_optional_text(provenance.get("schema_version")),
        fields=dict(provenance),
    )


def _validate_source_relative_path_fields(source: Mapping[str, Any], label: str, errors: list[str]) -> None:
    root_ref = _optional_text(source.get("root_ref"))
    root = _optional_text(source.get("root"))
    for key in ("path", "relative_path", "pattern", "mask_pattern"):
        value = _optional_text(source.get(key))
        if value is None:
            continue
        _validate_relative_path(value, f"{label}.{key}", errors)
        if root_ref is None and root is None:
            errors.append(f"{label}.root_ref must be defined when {key} is configured.")


def validate_fsl_feat_pe_source_fields(
    source: Mapping[str, Any],
    label: str,
) -> tuple[str, ...]:
    """Validate FSL FEAT source-owned fields without filesystem access."""

    errors: list[str] = []
    if "root" in source:
        root = source.get("root")
        if not isinstance(root, str):
            errors.append(f"{label}.root must be a string when configured.")
        elif _has_parent_traversal(root):
            errors.append(f"{label}.root must not contain parent-directory traversal.")

    for key in sorted(_FSL_FEAT_PE_TEMPLATE_FIELDS):
        if key not in source:
            continue
        value = source.get(key)
        if not isinstance(value, str):
            errors.append(f"{label}.{key} must be a string when configured.")
            continue
        _validate_relative_path(value, f"{label}.{key}", errors)

    if "case_sensitive" in source and not isinstance(source.get("case_sensitive"), bool):
        errors.append(f"{label}.case_sensitive must be a boolean when configured.")

    missing = source.get("missing")
    if missing is None:
        return tuple(errors)
    if not isinstance(missing, Mapping):
        errors.append(f"{label}.missing must contain a mapping when configured.")
        return tuple(errors)
    for key, value in missing.items():
        key_text = str(key)
        if key_text not in _FSL_FEAT_PE_MISSING_KEYS:
            continue
        policy = _optional_text(value)
        if policy not in ALLOWED_MISSING_INPUT_POLICIES:
            errors.append(
                f"{label}.missing.{key_text} must be one of: "
                f"{', '.join(sorted(ALLOWED_MISSING_INPUT_POLICIES))}."
            )
    return tuple(errors)


def _validate_optional_root_ref(value: Any, label: str, errors: list[str]) -> None:
    text = _optional_text(value)
    if text is not None:
        _validate_safe_identifier(text, label, errors)


def _validate_safe_identifier(value: str, label: str, errors: list[str]) -> None:
    if not _SAFE_IDENTIFIER.fullmatch(value):
        errors.append(f"{label} must be a safe identifier using letters, numbers, dots, underscores, or hyphens.")


def _validate_bids_label_or_placeholder(value: str, label: str, errors: list[str]) -> None:
    if _has_placeholder(value):
        return
    if not _BIDS_LABEL_VALUE.fullmatch(value):
        errors.append(f"{label} must contain only letters and numbers for BIDS-like label use.")


def _validate_path_segment(value: str, label: str, errors: list[str]) -> None:
    if not _SAFE_IDENTIFIER.fullmatch(value):
        errors.append(f"{label} must be a safe path segment.")


def _validate_relative_path(value: str, label: str, errors: list[str]) -> None:
    text = value.strip()
    if not text:
        errors.append(f"{label} must be a non-empty relative path.")
        return
    if text.startswith(("/", "\\")) or _WINDOWS_ABSOLUTE_PATH.match(text):
        errors.append(f"{label} must be a relative path under a root_ref.")
    if _has_parent_traversal(text):
        errors.append(f"{label} must not contain parent-directory traversal.")


def _validate_relative_path_strings(payload: Any, label: str, errors: list[str]) -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            child_label = f"{label}.{key}"
            if _is_path_like_key(str(key)):
                for path_index, text in enumerate(_path_like_values(value)):
                    suffix = f"[{path_index}]" if path_index else ""
                    _validate_relative_path(text, f"{child_label}{suffix}", errors)
            else:
                _validate_relative_path_strings(value, child_label, errors)
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            _validate_relative_path_strings(value, f"{label}[{index}]", errors)


def _is_path_like_key(key: str) -> bool:
    lower = key.lower()
    return lower in _PATH_LIKE_KEYS or lower.endswith("_path") or lower.endswith("_pattern")


def _path_like_values(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(item for item in value if isinstance(item, str))
    return ()


def _has_parent_traversal(value: str) -> bool:
    return any(part == ".." for part in re.split(r"[\\/]+", value))


def _validate_no_personal_paths(payload: Any, label: str, errors: list[str]) -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            _validate_no_personal_paths(value, f"{label}.{key}", errors)
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            _validate_no_personal_paths(value, f"{label}[{index}]", errors)
    elif isinstance(payload, str):
        for pattern in _ABSOLUTE_PATH_PATTERNS:
            if pattern.search(payload):
                errors.append(f"{label} contains a personal absolute path; use a root_ref plus relative path instead.")
                break


def _mapping_list(
    value: Any,
    label: str,
    errors: list[str] | None,
    *,
    require_non_empty: bool,
) -> list[Mapping[str, Any]]:
    if value is None:
        if require_non_empty and errors is not None:
            errors.append(f"{label} must define at least one mapping.")
        return []
    if not isinstance(value, list) or (require_non_empty and not value):
        if errors is not None:
            errors.append(f"{label} must define at least one mapping.")
        return []
    mappings: list[Mapping[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            if errors is not None:
                errors.append(f"{label}[{index}] must contain a mapping.")
            continue
        mappings.append(item)
    return mappings


def _string_sequence(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        return (text,) if text else ()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        values: list[str] = []
        for item in value:
            text = _optional_text(item)
            if text is not None:
                values.append(text)
            else:
                values.append("")
        return tuple(values)
    text = _optional_text(value)
    return (text,) if text is not None else ()


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping.get(key)
    return None


def _optional_strict_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"-?\d+", text):
            try:
                return int(text)
            except ValueError:
                return None
    return None


def _optional_positive_int(value: Any) -> int | None:
    resolved = _optional_strict_int(value)
    if resolved is None or resolved < 1:
        return None
    return resolved


def _optional_fraction(value: Any) -> float | None:
    if isinstance(value, str) and not value.isascii():
        return None
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return None
    try:
        resolved = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if resolved == 0.0 and isinstance(value, str) and re.search("[1-9]", value.lower().partition("e")[0]):
        return None
    if not math.isfinite(resolved) or resolved < 0.0 or resolved > 1.0:
        return None
    return resolved


def _normalized_noise_nonpositive_policy(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"", "strict", "fail", "drop_pattern"}:
        return "strict"
    if normalized in {"drop_features", "filter_nonpositive_features"}:
        return "drop_features"
    return normalized


def _duplicates(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates


def _has_placeholder(value: str) -> bool:
    return ("{" in value and "}" in value) or ("<" in value and ">" in value)


__all__ = [
    "ALLOWED_CV_UNITS",
    "ALLOWED_ENGINES",
    "ALLOWED_METRICS",
    "ALLOWED_MISSING_INPUT_POLICIES",
    "ALLOWED_NOISE_NONPOSITIVE_POLICIES",
    "ALLOWED_NOISE_NORMALIZATION_METHODS",
    "ALLOWED_PATTERN_BACKENDS",
    "ALLOWED_ROI_SOURCE_TYPES",
    "ALLOWED_UNIT_SELECTION_MODES",
    "DEFAULT_MIN_RETAINED_FEATURES",
    "DEFAULT_NOISE_NONPOSITIVE_POLICY",
    "DEFAULT_WARN_DROPPED_FEATURE_FRACTION",
    "ConditionDefinition",
    "ConditionPairConfig",
    "CV_UNIT_CUSTOM",
    "CV_UNIT_RUN",
    "CV_UNIT_SESSION",
    "CV_UNIT_SUBJECT",
    "DistanceConfig",
    "ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1",
    "ENGINE_NATIVE_REFERENCE",
    "ENGINE_RSATOOLBOX",
    "EventThresholdConfig",
    "ExclusionRule",
    "MeanCenteringConfig",
    "METRIC_CORRELATION",
    "METRIC_CROSSNOBIS",
    "METRIC_EUCLIDEAN",
    "MissingInputPolicy",
    "MvpaEntities",
    "MvpaSetConfig",
    "MISSING_INPUT_POLICY_FAIL",
    "MISSING_INPUT_POLICY_SKIP",
    "MISSING_INPUT_POLICY_WARN",
    "NOISE_NORMALIZATION_DIAGONAL",
    "NOISE_NORMALIZATION_IDENTITY",
    "NoiseNormalizationConfig",
    "OutputConfig",
    "OutputRootConfig",
    "PATTERN_BACKEND_BIDS_DERIVATIVE_PATTERN_TABLE",
    "PATTERN_BACKEND_FSL_FEAT_PE",
    "PATTERN_BACKEND_MATERIALIZED_PATTERN_TABLE",
    "PATTERN_BACKEND_NILEARN_GLM",
    "PATTERN_BACKEND_SURFACE_CIFTI",
    "PatternSourceConfig",
    "ProvenanceConfig",
    "PublicationConfig",
    "ROI_SOURCE_EXPLICIT_MASKS",
    "ROI_SOURCE_MATERIALIZED_FEATURES",
    "ROI_SOURCE_ROI_SET",
    "ROI_SOURCE_ROI_SET_PUBLICATION",
    "ROI_SOURCE_ROI_SET_RUNTIME",
    "RoiSourceConfig",
    "RUNTIME_EXISTING_OUTPUT_FAIL",
    "RuntimeConfig",
    "SubjectSessionRunSelector",
    "ThresholdSweepConfig",
    "UNIT_SELECTION_EXACT",
    "UNIT_SELECTION_LEGACY_CARTESIAN",
    "UnitSelectionConfig",
    "parse_mvpa_set_document",
    "validate_fsl_feat_pe_source_fields",
    "validate_mvpa_set_document",
]
