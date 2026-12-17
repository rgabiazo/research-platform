"""LOSO group-map ROI planning and local execution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from string import Formatter
from typing import Any
import hashlib
import json
import math
import stat

from research_platform.neuro._local_files import _require_fresh_output, _write_optional_output
from research_platform.neuro._roi_runtime_outputs import (
    RoiRuntimeOutputError,
    _named_root_relative_path,
    _validate_staged_file,
)
from research_platform.neuro.roi import (
    RoiDefinition,
    RoiSet,
    _validate_common_numeric_rules,
    normalize_sidecar_provenance,
    parse_roi_set_document,
    provenance_path_reference,
    validate_portable_provenance_paths,
)
from research_platform.utils.hashing import file_sha256
from research_platform.utils.text import optional_text as _optional_text


FIXED_EFFECTS_LAYOUT_FSL_GFEAT_NESTED = "fsl_gfeat_nested"
GROUP_MASK_STRATEGY_FIXED_EFFECTS_INTERSECTION = "fixed_effects_mask_intersection"
_FIXED_EFFECTS_INPUT_LAYOUTS = frozenset({FIXED_EFFECTS_LAYOUT_FSL_GFEAT_NESTED})
_TASK_KEYS = ("task", "task_id", "tasks", "task_ids")
_MODEL_KEYS = ("model", "model_id", "models", "model_ids")
_GENERATED_GROUP_MASK_STRATEGY_ALIASES = {
    GROUP_MASK_STRATEGY_FIXED_EFFECTS_INTERSECTION: GROUP_MASK_STRATEGY_FIXED_EFFECTS_INTERSECTION,
    "generated_intersection": GROUP_MASK_STRATEGY_FIXED_EFFECTS_INTERSECTION,
    "generated_fixed_effects_mask_intersection": GROUP_MASK_STRATEGY_FIXED_EFFECTS_INTERSECTION,
}
_GENERATED_GROUP_MASK_SCOPES = frozenset(
    {
        "loso_training_subjects",
        "training_subjects",
        "included_subjects_intersection",
    }
)
_FSL_GFEAT_NESTED_GFEAT_DIR = (
    "{subject_dir}/{session_dir}/"
    "{subject_dir}_{session_dir}_task-{task_id}_dir-{direction}_desc-{model}.gfeat"
)
_FSL_GFEAT_NESTED_IMAGES = {
    "cope_image": "stats/cope1.nii.gz",
    "varcope_image": "stats/varcope1.nii.gz",
    "mask_image": "mask.nii.gz",
}


@dataclass(frozen=True)
class LosoContrastSpec:
    """Configured group-map contrast for LOSO ROI construction."""

    contrast_id: str
    cope_number: str
    desc: str
    fields: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contrast_id": self.contrast_id,
            "cope_number": self.cope_number,
            "desc": self.desc,
        }


@dataclass(frozen=True)
class FixedEffectsInput:
    """Subject-level fixed-effects inputs for one subject and contrast."""

    subject_id: str
    session_id: str | None
    task_id: str
    model: str
    contrast_id: str
    cope_number: str
    cope_dir: Path
    cope_path: Path
    varcope_path: Path
    mask_path: Path
    missing: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.missing

    @property
    def subject_dir(self) -> str:
        return f"sub-{self.subject_id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "subject_dir": self.subject_dir,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "model": self.model,
            "contrast_id": self.contrast_id,
            "cope_number": self.cope_number,
            "cope_dir": str(self.cope_dir),
            "cope_path": str(self.cope_path),
            "varcope_path": str(self.varcope_path),
            "mask_path": str(self.mask_path),
            "missing": list(self.missing),
            "complete": self.complete,
        }


@dataclass(frozen=True)
class LosoGroupMaskInput:
    """Configured group-level mask input for one LOSO entity group."""

    session_id: str | None
    task_id: str
    model: str
    contrast_id: str
    cope_number: str
    mask_path: Path
    missing: tuple[str, ...]
    generated: bool = False
    strategy: str | None = None
    scope: str | None = None
    heldout_subject: str | None = None
    included_subjects: tuple[str, ...] = ()
    excluded_subjects: tuple[str, ...] = ()
    source_mask_paths: tuple[Path, ...] = ()
    sidecar_path: Path | None = None

    @property
    def complete(self) -> bool:
        return not self.missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "task_id": self.task_id,
            "model": self.model,
            "contrast_id": self.contrast_id,
            "cope_number": self.cope_number,
            "mask_path": str(self.mask_path),
            "missing": list(self.missing),
            "complete": self.complete,
            "generated": self.generated,
            "strategy": self.strategy,
            "scope": self.scope,
            "heldout_subject": self.heldout_subject,
            "included_subjects": list(self.included_subjects),
            "excluded_subjects": list(self.excluded_subjects),
            "source_mask_paths": [str(path) for path in self.source_mask_paths],
            "sidecar_path": str(self.sidecar_path) if self.sidecar_path is not None else None,
        }


@dataclass(frozen=True)
class GeneratedGroupMaskPlan:
    """Planned LOSO group mask generated from subject fixed-effects masks."""

    strategy: str
    scope: str
    mask_path: Path
    sidecar_path: Path
    source_mask_paths: tuple[Path, ...]
    included_subjects: tuple[str, ...]
    excluded_subjects: tuple[str, ...]
    heldout_subject: str | None
    contrast_id: str
    cope_number: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "scope": self.scope,
            "mask_path": str(self.mask_path),
            "sidecar_path": str(self.sidecar_path),
            "source_mask_paths": [str(path) for path in self.source_mask_paths],
            "included_subjects": list(self.included_subjects),
            "excluded_subjects": list(self.excluded_subjects),
            "heldout_subject": self.heldout_subject,
            "contrast_id": self.contrast_id,
            "cope_number": self.cope_number,
        }


@dataclass(frozen=True)
class LosoGroupMapJob:
    """A unique held-out-subject/contrast LOSO group-map job."""

    roi_set_name: str
    heldout_subject: str
    session_id: str | None
    task_id: str
    model: str
    contrast: LosoContrastSpec
    training_inputs: tuple[FixedEffectsInput, ...]
    heldout_input: FixedEffectsInput | None
    group_mask_path: Path
    zstat_path: Path
    sidecar_path: Path
    work_dir: Path
    output_root: Path
    input_root: Path
    cache_key: str
    cache_reuse: bool
    generated_group_mask: GeneratedGroupMaskPlan | None
    backend_config: Mapping[str, Any]
    design_config: Mapping[str, Any]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "roi_set": self.roi_set_name,
            "heldout_subject": self.heldout_subject,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "model": self.model,
            "contrast": self.contrast.to_dict(),
            "training_subjects": [input_spec.subject_id for input_spec in self.training_inputs],
            "training_inputs": [input_spec.to_dict() for input_spec in self.training_inputs],
            "heldout_input": self.heldout_input.to_dict() if self.heldout_input is not None else None,
            "group_mask_path": str(self.group_mask_path),
            "zstat_path": str(self.zstat_path),
            "sidecar_path": str(self.sidecar_path),
            "work_dir": str(self.work_dir),
            "output_root": str(self.output_root),
            "input_root": str(self.input_root),
            "cache_key": self.cache_key,
            "cache_reuse": self.cache_reuse,
            "generated_group_mask": self.generated_group_mask.to_dict() if self.generated_group_mask is not None else None,
            "backend_config": dict(self.backend_config),
            "design_config": dict(self.design_config),
            "warnings": list(self.warnings),
        }


def load_loso_roi_set_config(document: Mapping[str, Any], *, validate_personal_paths: bool = True) -> RoiSet:
    """Validate and parse a LOSO ROI set config."""

    roi_set = parse_roi_set_document(document, validate_personal_paths=validate_personal_paths)
    loso_rois = [roi for roi in roi_set.rois if roi.family == "loso_group_map"]
    if not loso_rois:
        raise ValueError("LOSO ROI config must contain at least one loso_group_map ROI.")
    for roi in loso_rois:
        backend = roi.backend or roi_set.backend
        if backend != "fsl_flame1":
            raise ValueError("LOSO ROI execution supports only backend fsl_flame1.")
    return roi_set


def discover_subject_fixed_effects_inputs(
    document: Mapping[str, Any],
    *,
    context: Any,
    session_id: str | None = None,
    task_id: str | None = None,
    model: str | None = None,
    contrast_id: str | None = None,
    validate_personal_paths: bool = True,
) -> tuple[FixedEffectsInput, ...]:
    """Discover configured subject fixed-effects inputs for one LOSO entity group."""

    roi_set = load_loso_roi_set_config(document, validate_personal_paths=validate_personal_paths)
    return tuple(
        item
        for group in _discovery_groups(roi_set, context, session_id, task_id, model, contrast_id)
        for item in group.inputs
    )


def discover_loso_group_mask_inputs(
    document: Mapping[str, Any],
    *,
    context: Any,
    session_id: str | None = None,
    task_id: str | None = None,
    model: str | None = None,
    contrast_id: str | None = None,
    validate_personal_paths: bool = True,
) -> tuple[LosoGroupMaskInput, ...]:
    """Resolve configured LOSO group masks without planning or running FLAME1."""

    roi_set = load_loso_roi_set_config(document, validate_personal_paths=validate_personal_paths)
    masks = []
    for group in _discovery_groups(roi_set, context, session_id, task_id, model, contrast_id, masks_only=True):
        identifiers = dict(
            session_id=group.session, task_id=group.task, model=group.model,
            contrast_id=group.contrast.contrast_id, cope_number=group.contrast.cope_number,
        )
        if not _uses_generated_group_mask(group.fields):
            path = group.static_mask(context)
            masks.append(LosoGroupMaskInput(
                **identifiers, mask_path=path, missing=() if group.files.fingerprints[path]["exists"] else ("group_mask",),
            ))
            continue
        for heldout in group.selection.heldouts:
            generated = group.generated_mask(context, heldout, group.training(heldout))
            masks.append(LosoGroupMaskInput(
                **identifiers, mask_path=generated.mask_path, missing=(), generated=True,
                strategy=generated.strategy, scope=generated.scope, heldout_subject=heldout,
                included_subjects=generated.included_subjects, excluded_subjects=generated.excluded_subjects,
                source_mask_paths=generated.source_mask_paths, sidecar_path=generated.sidecar_path,
            ))
    return tuple(masks)


def expected_loso_group_map_build_action_count(document: Mapping[str, Any]) -> int:
    """Return the number of LOSO ROI mask build actions implied by config."""

    roi_set = load_loso_roi_set_config(document)
    common = _roi_set_common_fields(roi_set)
    selection = _selection(common)
    rois = tuple(roi for roi in roi_set.rois if roi.family == "loso_group_map")
    _group_specs(common, rois, selection)
    return len(rois) * len(selection.heldouts) * len(selection.sessions) * len(selection.tasks) * len(selection.models)


def plan_loso_group_map_jobs(document: Mapping[str, Any], *, context: Any) -> tuple[LosoGroupMapJob, ...]:
    """Plan unique LOSO group-map jobs from a config document."""

    roi_set = load_loso_roi_set_config(document)
    loso_rois = tuple(roi for roi in roi_set.rois if roi.family == "loso_group_map")
    return tuple(_plan_unique_group_jobs(roi_set, loso_rois, context=context).values())


def plan_loso_group_map_build_actions(
    roi_set: RoiSet,
    rois: Sequence[RoiDefinition],
    *,
    context: Any,
) -> tuple[Any, ...]:
    """Plan LOSO ROI mask build actions for the local execution surface."""

    from research_platform.neuro.roi_execution import RoiBuildAction

    sources: set[Path] = set()
    jobs = _plan_unique_group_jobs(roi_set, rois, context=context, sources=sources)
    protected = frozenset(sources)
    actions: list[RoiBuildAction] = []
    common = _roi_set_common_fields(roi_set)
    output_root = _resolve_base_output_root(common, context=context)
    roi_output_root = output_root / "rois" / roi_set.name

    for roi in rois:
        fields = _merge_fields(common, roi.fields)
        contrast = _contrast_for_roi(fields, _contrast_specs(fields))
        method_desc = _method_desc(roi, contrast)
        parameters = _roi_loso_parameters(common, roi.fields)
        policy = _mask_intersection_policy(fields)
        coverage = _agree("coverage_masks", _declarations(fields, "coverage_masks"), {})
        _check_coverage(coverage, policy)
        for job in jobs.values():
            if job.contrast.contrast_id != contrast.contrast_id:
                continue
            entities = _entities(
                subject_id=job.heldout_subject,
                session_id=job.session_id,
                task_id=job.task_id,
                model=job.model,
                fields=fields,
                roi_set_name=roi_set.name,
            )
            mask_path = _build_roi_mask_path(
                roi_output_root,
                entities=entities,
                roi_label=roi.label,
                method_desc=method_desc,
            )
            sidecar_path = _build_roi_sidecar_path(mask_path)
            coverage_paths = {
                name: _resolve_path(spec, context=context, values=entities, label=f"coverage_masks.{name}")
                for name, spec in coverage.items()
            }
            input_paths = _action_input_paths(job, coverage_paths)
            actions.append(
                RoiBuildAction(
                    roi_label=roi.label,
                    family=roi.family,
                    backend="fsl_flame1",
                    mask_path=mask_path,
                    sidecar_path=sidecar_path,
                    input_paths=input_paths,
                    _loso_inputs=protected,
                    metadata={
                        "desc": method_desc,
                        "entities": entities,
                        "loso_group_job": job.to_dict(),
                        "roi_parameters": parameters,
                        "mask_intersection_policy": policy,
                        "coverage_masks": {name: str(path) for name, path in coverage_paths.items()},
                    },
                )
            )
    return tuple(actions)


def _verify_group_inputs(job: Mapping[str, Any]) -> None:
    paths = [] if job.get("generated_group_mask") else [job["group_mask_path"]]
    for item in job["training_inputs"]:
        paths.extend((item["cope_path"], item["varcope_path"], item["mask_path"]))
    if job.get("heldout_input"):
        paths.append(job["heldout_input"]["mask_path"])
    current = build_loso_group_map_cache_key(
        input_paths=paths, contrast_id=job["contrast"]["contrast_id"], heldout_subject=job["heldout_subject"],
        design_config=job["design_config"], backend_config=job["backend_config"],
    )
    if current != job["cache_key"]:
        raise ValueError("LOSO inputs changed after planning. Review a fresh plan.")


def _group_revision(job: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    paths = [job["zstat_path"], job["sidecar_path"]]
    generated = job.get("generated_group_mask")
    if generated:
        paths.extend((generated["mask_path"], generated["sidecar_path"]))
    return tuple(_path_fingerprint(path) for path in paths)


def _mask_digests(mask: Path, sidecar: Path) -> dict[str, str]:
    _validate_staged_file(mask)
    _validate_staged_file(sidecar)
    return {"mask": file_sha256(mask), "sidecar": file_sha256(sidecar)}


def _generated_digests(job: Mapping[str, Any]) -> dict[str, str] | None:
    generated = job.get("generated_group_mask")
    if generated:
        return _mask_digests(Path(generated["mask_path"]), Path(generated["sidecar_path"]))
    return None


def execute_loso_build_action(
    action: Any,
    roi: RoiDefinition,
    *,
    context: Any,
    cache_state: dict[str, Mapping[str, Any]] | None = None,
    provenance_job: Mapping[str, Any] | None = None,
) -> Any:
    """Execute one LOSO ROI build action, reusing group-map cache state."""

    from research_platform.neuro.fsl import flame
    from research_platform.neuro.nifti import load_nifti_image
    from research_platform.neuro.roi_builders import build_loso_group_map_roi

    job = _job_metadata(action)
    recorded_job = provenance_job or job
    parameters = dict(action.metadata.get("roi_parameters", {}))
    policy = str(action.metadata.get("mask_intersection_policy") or "intersection")
    extra_masks = action.metadata.get("coverage_masks", {})
    _check_coverage(extra_masks, policy)
    cache_key = str(job["cache_key"])
    cache = cache_state if cache_state is not None else {}
    zstat_path = Path(str(job["zstat_path"]))
    sidecar_path = Path(str(job["sidecar_path"]))
    _verify_group_inputs(job)
    if cache_key in cache:
        if cache[cache_key].get("revision") != _group_revision(job):
            raise ValueError("The in-memory LOSO cache no longer identifies the same group map.")
        cache_status = "reused_in_memory"
    else:
        cache_status = "reused_existing" if _can_reuse_group_map(job) else None

    # Managed replacements supply fresh staged paths here, even on a cache hit.
    _require_fresh_output(action.mask_path)
    _require_fresh_output(action.sidecar_path)
    if cache_status is None:
        _require_fresh_output(sidecar_path)
        _require_fresh_output(zstat_path)
        if isinstance(job.get("generated_group_mask"), Mapping):
            materialize_generated_group_mask(
                job,
                root_refs=getattr(context, "root_refs", {}),
                provenance_job=recorded_job,
            )
        mask_digests = _generated_digests(job)
        command_plan = flame.build_flame1_command_plan(
            cope_inputs=[item["cope_path"] for item in job["training_inputs"]],
            varcope_inputs=[item["varcope_path"] for item in job["training_inputs"]],
            mask_path=job["group_mask_path"],
            work_dir=job["work_dir"],
            output_zstat_path=job["zstat_path"],
            environment=dict(job.get("backend_config", {})).get("environment", {}),
        )
        recorded_command_plan = flame.build_flame1_command_plan(
            cope_inputs=[item["cope_path"] for item in recorded_job["training_inputs"]],
            varcope_inputs=[item["varcope_path"] for item in recorded_job["training_inputs"]],
            mask_path=recorded_job["group_mask_path"],
            work_dir=recorded_job["work_dir"],
            output_zstat_path=recorded_job["zstat_path"],
            environment=dict(recorded_job.get("backend_config", {})).get("environment", {}),
        )
        flame.execute_flame1_command_plan(command_plan)
        _verify_group_inputs(job)
        if mask_digests != _generated_digests(job):
            raise ValueError("Generated group mask or its provenance changed during fitting.")
        _write_group_map_sidecar(
            recorded_job,
            generated_mask_sha256=mask_digests,
            output_path=sidecar_path,
            zstat_sha256=file_sha256(zstat_path),
            command_plan=recorded_command_plan.to_dict(),
            cache_status="computed",
            root_refs=getattr(context, "root_refs", {}),
        )
        cache_status = "computed"
    zstat_image = load_nifti_image(zstat_path)
    if cache_key not in cache:
        cache[cache_key] = {
            "zstat_path": str(zstat_path), "status": cache_status, "revision": _group_revision(job),
        }
    group_mask = load_nifti_image(job["group_mask_path"])
    coverage_masks: dict[str, Any] = {}
    if policy == "intersection":
        coverage_masks["group"] = group_mask
        heldout = job.get("heldout_input")
        if not isinstance(heldout, Mapping):
            raise ValueError("LOSO ROI execution requires a held-out subject fixed-effects mask.")
        coverage_masks["heldout_subject"] = load_nifti_image(str(heldout["mask_path"]))
        for name, raw_path in extra_masks.items():
            coverage_masks[str(name)] = load_nifti_image(raw_path)
    elif policy != "none":
        raise ValueError("LOSO mask execution supports mask_intersection_policy none or intersection.")

    provenance = {
        "roi_set": job["roi_set"],
        "project": context.project_name,
        "held_out_subject": f"sub-{job['heldout_subject']}",
        "session": f"ses-{job['session_id']}" if job.get("session_id") else None,
        "task": job["task_id"],
        "model": job["model"],
        "source_contrast": job["contrast"]["contrast_id"],
        "cope_number": job["contrast"]["cope_number"],
        "group_map_path": _provenance_path_reference(
            recorded_job["zstat_path"],
            job=recorded_job,
            context=context,
        ),
        "group_map_cache_key": cache_key,
        "group_map_cache_status": cache_status,
        "training_subjects": [f"sub-{item['subject_id']}" for item in job["training_inputs"]],
        "mask_intersection_policy": policy,
    }
    provenance = {key: value for key, value in provenance.items() if value is not None}
    return build_loso_group_map_roi(
        zstat_image=zstat_image,
        search_mask_image=group_mask,
        roi_label=action.roi_label,
        desc=_optional_text(action.metadata.get("desc")),
        output_mask_path=action.mask_path,
        sidecar_path=action.sidecar_path,
        seed_xyz_mm=_number_sequence(parameters["seed_coordinate"], label="seed_coordinate"),
        search_radius_mm=_number_value(parameters["search_radius_mm"], label="search_radius_mm"),
        sphere_radius_mm=_number_value(parameters["sphere_radius_mm"], label="sphere_radius_mm"),
        z_threshold=_number_value(parameters["z_threshold"], label="z_threshold"),
        exploratory_z_threshold=_optional_number(parameters.get("exploratory_z_threshold")),
        allow_below_threshold_fallback=_bool_value(parameters.get("allow_below_threshold_fallback"), default=False),
        coverage_masks=coverage_masks,
        min_voxels_warn=_optional_int(parameters.get("min_voxels_warn")),
        min_voxels_fail=_optional_int(parameters.get("min_voxels_fail")),
        fail_on_qc=_bool_value(parameters.get("fail_on_qc"), default=True),
        provenance=provenance,
    )


def build_loso_group_map_cache_key(
    *,
    input_paths: Sequence[str | Path],
    contrast_id: str,
    heldout_subject: str,
    design_config: Mapping[str, Any] | None = None,
    backend_config: Mapping[str, Any] | None = None,
) -> str:
    """Build a deterministic lightweight cache key for one LOSO group map."""

    return _group_cache_key(
        [_path_fingerprint(path) for path in input_paths], contrast_id, heldout_subject, design_config, backend_config,
    )


def _group_cache_key(
    fingerprints: Sequence[Mapping[str, Any]], contrast_id: str, heldout_subject: str,
    design_config: Mapping[str, Any] | None, backend_config: Mapping[str, Any] | None,
) -> str:
    payload = {
        "backend_config": dict(backend_config or {}),
        "contrast_id": str(contrast_id),
        "design_config": dict(design_config or {}),
        "heldout_subject": _strip_entity_prefix(str(heldout_subject), "sub"),
        "inputs": fingerprints,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def materialize_generated_group_mask(
    job: Mapping[str, Any],
    *,
    root_refs: Mapping[str, str | Path] | None = None,
    provenance_job: Mapping[str, Any] | None = None,
) -> Path:
    """Write a generated LOSO group mask by intersecting source subject masks."""

    generated = job.get("generated_group_mask")
    if not isinstance(generated, Mapping):
        raise ValueError("LOSO group-map job does not define a generated_group_mask plan.")
    if generated.get("strategy") != GROUP_MASK_STRATEGY_FIXED_EFFECTS_INTERSECTION:
        raise ValueError(f"Unsupported generated group mask strategy {generated.get('strategy')!r}.")

    import numpy as np
    from research_platform.neuro.nifti import _read_image_values, make_nifti_like, save_nifti_image
    from research_platform.neuro.roi_masks import validate_binary_mask

    source_paths = tuple(Path(str(path)) for path in generated.get("source_mask_paths", ()))
    if not source_paths:
        raise ValueError("Generated LOSO group mask requires at least one source mask.")

    reference_image, data = _read_image_values(source_paths[0])
    intersection = validate_binary_mask(data, label="source_masks[0]")
    for index, source_path in enumerate(source_paths[1:], start=1):
        _, data = _read_image_values(source_path, reference=reference_image)
        intersection &= validate_binary_mask(data, label=f"source_masks[{index}]")
    if not intersection.any():
        raise ValueError("LOSO training masks have no common voxels.")
    mask_path = Path(str(generated["mask_path"]))
    _require_fresh_output(mask_path)
    _require_fresh_output(Path(str(generated["sidecar_path"])))
    mask_image = make_nifti_like(reference_image, intersection.astype(np.uint8), dtype=np.uint8)
    save_nifti_image(mask_image, mask_path)
    recorded_job = provenance_job or job
    recorded_generated = recorded_job.get("generated_group_mask")
    if not isinstance(recorded_generated, Mapping):
        raise ValueError("LOSO provenance job does not define a generated_group_mask plan.")
    _write_generated_group_mask_sidecar(
        recorded_job,
        recorded_generated,
        output_path=Path(str(generated["sidecar_path"])),
        voxel_count=int(np.count_nonzero(intersection)),
        root_refs=root_refs,
    )
    return mask_path


@dataclass
class _Files:
    """Physical image assignments across all fits in one discovery or plan."""

    fingerprints: dict[Path, dict[str, Any]] = field(default_factory=dict)
    owners: dict[Any, tuple[str, str, Path]] = field(default_factory=dict)

    def inspect(self, path: Path, role: str, owner: str) -> bool:
        if path not in self.fingerprints:
            self.fingerprints[path] = _path_fingerprint(path, image=True)
        item = self.fingerprints[path]
        key = (item["dev"], item["ino"]) if item["exists"] else item["path"]
        previous = self.owners.get(key)
        if previous is None:
            self.owners[key] = (role, owner, path)
        elif role in ("generated mask", "zstat") and previous[0] in ("generated mask", "zstat"):
            raise ValueError(f"LOSO duplicate destinations for {previous[1]} {previous[0]} and {owner} {role}: {path}.")
        elif role != previous[0] or (role != "mask" and owner != previous[1]):
            raise ValueError(
                f"LOSO {owner} {role} {path} reuses {previous[1]} {previous[0]} {previous[2]}. "
                "Use distinct estimates for every subject and role, including held-out subjects."
            )
        return item["exists"]


@dataclass
class _Group:
    """One effective fit, shared across its held-out targets."""

    fields: Mapping[str, Any]
    selection: _Selection
    session: str | None
    task: str
    model: str
    contrast: LosoContrastSpec
    files: _Files
    inputs: tuple[FixedEffectsInput, ...] = ()
    input_root: Path | None = None
    mask_path: Path | None = None

    def training(self, heldout: str) -> tuple[FixedEffectsInput, ...]:
        return tuple(item for item in self.inputs if item.subject_id != heldout and item.complete)

    def static_mask(self, context: Any) -> Path:
        if self.mask_path is not None:
            return self.mask_path
        path = _resolve_static_group_mask_path(
            self.fields, context=context, session_id=self.session, task_id=self.task,
            model=self.model, contrast=self.contrast,
        )
        self.files.inspect(path, "mask", "group")
        self.mask_path = path
        return path

    def generated_mask(
        self, context: Any, heldout: str, training: Sequence[FixedEffectsInput],
    ) -> GeneratedGroupMaskPlan:
        generated = _plan_generated_group_mask(
            self.fields, context=context, session_id=self.session, task_id=self.task, model=self.model,
            contrast=self.contrast, heldout_subject=heldout, training_inputs=training,
            heldout_in_cohort=heldout in self.selection.subjects,
        )
        self.files.inspect(generated.mask_path, "generated mask", f"sub-{heldout} {self.contrast.contrast_id}")
        return generated


def _group_specs(
    common: Mapping[str, Any], rois: Sequence[RoiDefinition], selection: _Selection,
) -> dict[str, tuple[LosoContrastSpec, Mapping[str, Any]]]:
    specs = {}
    fits = {}
    for roi in rois:
        if roi.family != "loso_group_map":
            continue
        fields = _merge_fields(common, roi.fields)
        if _selection(fields) != selection:
            raise ValueError(f"LOSO ROI {roi.label} changes the shared participant or entity selection.")
        _mask_intersection_policy(fields)  # Per-ROI choice, independent of the shared fit.
        contrast = _contrast_for_roi(fields, _contrast_specs(fields))
        name = contrast.contrast_id
        if _declarations(roi.fields, "contrasts") and _declarations(common, "contrasts"):
            if contrast.to_dict() not in [item.to_dict() for item in _contrast_specs(common)]:
                raise ValueError(f"LOSO ROI {roi.label} conflicts with the declared contrast {name}.")
        # Only settings affecting the shared group map belong here. Seeds, thresholds
        # and other per-ROI mask settings legitimately differ.
        fit = (
            contrast.to_dict(), _fixed_effects_input_config(fields, required=False),
            _group_mask_config(fields, required=False)[0], _backend_config(fields),
            _cache_reuse(fields), _missing_policy(fields),
            _minimum(fields) if _declarations(fields, "min_group_n") else None,
            tuple((fields.get(key), contrast.fields.get(key)) for key in
                  ("space", "direction", "dir", "resolution", "res", "datatype")),
        )
        if not _same_settings(fits.setdefault(name, fit), fit):
            raise ValueError(f"Conflicting LOSO group settings for {name} at ROI {roi.label}. Use one group fit.")
        specs.setdefault(name, (contrast, fields))
    return specs


def _discovery_groups(
    roi_set: RoiSet, context: Any, session_id: str | None = None, task_id: str | None = None,
    model: str | None = None, contrast_id: str | None = None, *, masks_only: bool = False,
    selected_only: bool = False,
) -> Iterable[_Group]:
    common = _roi_set_common_fields(roi_set)
    for keys, value in ((_TASK_KEYS, task_id), (_MODEL_KEYS, model)):
        if value is not None and not _declarations(common, *keys):
            common[keys[0]] = value
    selection = _selection(common)
    specs = _group_specs(common, roi_set.rois, selection)
    sessions = selection.sessions if session_id is None else _labels(session_id, "session", "ses-")
    tasks = selection.tasks if task_id is None else _labels(task_id, "task")
    models = selection.models if model is None else _labels(model, "model")
    if not selected_only and _declarations(common, "contrasts"):
        contrasts = _contrast_specs(common)
    else:
        contrasts = tuple(contrast for contrast, _ in specs.values())
    if contrast_id is not None:
        selected = _label(contrast_id, "contrast_id")
        contrasts = tuple(c for c in contrasts if c.contrast_id == selected)
        if not contrasts:
            raise ValueError(f"Unknown LOSO contrast_id {selected!r}.")
    files = _Files()
    for session, task, model_name, item in product(sessions, tasks, models, contrasts):
        contrast, fields = specs.get(item.contrast_id, (item, common))
        group = _Group(fields, selection, session, task, model_name, contrast, files)
        spec, _ = _group_mask_config(fields, required=False)
        generated = spec is not None and _generated_group_mask_strategy(spec) is not None
        if not masks_only or generated or _fixed_effects_input_config(fields, required=False):
            _discover_fixed_effects_inputs_for_group(group, context=context)
        if not masks_only and generated:
            for heldout in selection.heldouts:
                group.generated_mask(context, heldout, group.training(heldout))
        elif spec is not None and not generated:
            group.static_mask(context)
        yield group


def _plan_unique_group_jobs(
    roi_set: RoiSet,
    rois: Sequence[RoiDefinition],
    *,
    context: Any,
    sources: set[Path] | None = None,
) -> dict[tuple[str, str | None, str, str, str], LosoGroupMapJob]:
    common = _roi_set_common_fields(roi_set)
    selection = _selection(common)
    output_root = _resolve_base_output_root(common, context=context)
    group_output_root = output_root / "loso_groupmaps" / roi_set.name
    jobs = {}
    files = _Files()
    for contrast, fields in _group_specs(common, rois, selection).values():
        groups = {}
        for heldout, session, task, model in product(
            selection.heldouts, selection.sessions, selection.tasks, selection.models,
        ):
            key = (session, task, model)
            if key not in groups:
                group = _Group(fields, selection, session, task, model, contrast, files)
                _discover_fixed_effects_inputs_for_group(group, context=context)
                if sources is not None:
                    # Protect even absent components of incomplete and held-out subjects.
                    for item in group.inputs:
                        sources.update((item.cope_path, item.varcope_path, item.mask_path))
                groups[key] = group
            jobs[(heldout, session, task, model, contrast.contrast_id)] = _plan_group_job(
                roi_set, groups[key], context=context, heldout_subject=heldout,
                group_output_root=group_output_root, output_root=output_root,
            )
    return jobs


def _plan_group_job(
    roi_set: RoiSet,
    group: _Group,
    *,
    context: Any,
    heldout_subject: str,
    group_output_root: Path,
    output_root: Path,
) -> LosoGroupMapJob:
    fields = group.fields
    session_id, task_id, model, contrast = group.session, group.task, group.model, group.contrast
    all_inputs = group.inputs
    heldout_input = next((item for item in all_inputs if item.subject_id == heldout_subject), None)
    training_inputs = group.training(heldout_subject)
    min_group_n = _minimum(fields)
    warnings = _missing_input_messages(all_inputs)
    if heldout_input is None:
        warnings.append(f"held-out subject sub-{heldout_subject} was not present in configured subjects (external target)")
    elif "mask" in heldout_input.missing:
        warnings.append(f"held-out subject sub-{heldout_subject} is missing fixed-effects mask: {heldout_input.mask_path}")
    if len(training_inputs) < min_group_n:
        raise ValueError(
            "LOSO group map has fewer than min_group_n complete training subjects "
            f"for held-out sub-{heldout_subject}, contrast {contrast.contrast_id}: "
            f"{len(training_inputs)} < {min_group_n}."
        )

    generated_group_mask: GeneratedGroupMaskPlan | None = None
    if _uses_generated_group_mask(fields):
        generated_group_mask = group.generated_mask(context, heldout_subject, training_inputs)
        group_mask_path = generated_group_mask.mask_path
    else:
        group_mask_path = group.static_mask(context)
        if not group.files.fingerprints[group_mask_path]["exists"]:
            warnings.append(f"group mask is missing: {group_mask_path}")
    if _missing_policy(fields) == "error" and warnings:
        raise ValueError("LOSO input discovery failed: " + "; ".join(warnings))

    backend_config = _backend_config(fields)
    design_config = {
        "kind": "one_sample_group_mean",
        "n_subjects": len(training_inputs),
        "training_subjects": [item.subject_id for item in training_inputs],
        "cope_number": contrast.cope_number,
        "session_id": session_id,
        "task_id": task_id,
        "model": model,
    }
    if generated_group_mask is not None:
        design_config["group_mask"] = {
            "strategy": generated_group_mask.strategy,
            "scope": generated_group_mask.scope,
        }
    input_paths = [] if generated_group_mask is not None else [group_mask_path]
    for item in training_inputs:
        input_paths.extend([item.cope_path, item.varcope_path, item.mask_path])
    if heldout_input is not None:
        input_paths.append(heldout_input.mask_path)
    cache_key = _group_cache_key(
        [group.files.fingerprints[path] for path in input_paths],
        contrast.contrast_id, heldout_subject, design_config, backend_config,
    )
    zstat_path = _build_loso_group_map_path(
        group_output_root,
        session_id=session_id,
        task_id=task_id,
        space=str(fields["space"]),
        direction=_optional_text(fields.get("direction") or fields.get("dir")),
        resolution=_optional_text(fields.get("resolution") or fields.get("res")),
        method_desc=_bids_label(f"{model}{contrast.desc}"),
        heldout_subject=heldout_subject,
    )
    group.files.inspect(zstat_path, "zstat", f"sub-{heldout_subject} {contrast.contrast_id}")
    return LosoGroupMapJob(
        roi_set_name=roi_set.name,
        heldout_subject=heldout_subject,
        session_id=session_id,
        task_id=task_id,
        model=model,
        contrast=contrast,
        training_inputs=training_inputs,
        heldout_input=heldout_input,
        group_mask_path=group_mask_path,
        zstat_path=zstat_path,
        sidecar_path=_nii_sidecar_path(zstat_path),
        work_dir=output_root / ".cache" / "loso_groupmaps" / roi_set.name / cache_key[:16],
        output_root=output_root,
        input_root=group.input_root,
        cache_key=cache_key,
        cache_reuse=_cache_reuse(fields),
        generated_group_mask=generated_group_mask,
        backend_config=backend_config,
        design_config=design_config,
        warnings=tuple(warnings),
    )


def _discover_fixed_effects_inputs_for_group(
    group: _Group, *, context: Any,
) -> None:
    fields = group.fields
    session_id, task_id, model, contrast = group.session, group.task, group.model, group.contrast
    input_config = _normalized_fixed_effects_input_config(_fixed_effects_input_config(fields))
    root = _input_root(input_config, context=context)
    group.input_root = root
    inputs: list[FixedEffectsInput] = []
    for subject in group.selection.subjects:
        values = _entities(
            subject_id=subject,
            session_id=session_id,
            task_id=task_id,
            model=model,
            fields={**fields, **contrast.fields},
            roi_set_name=_optional_text(fields.get("name")) or _optional_text(fields.get("roi_set")) or "roi_set",
        )
        values.update(
            {
                "contrast_id": contrast.contrast_id,
                "contrast": contrast.contrast_id,
                "contrast_desc": contrast.desc,
                "cope_number": contrast.cope_number,
                "cope": contrast.cope_number,
                "model": model,
            }
        )
        cope_dir = _resolve_input_path(root, input_config["cope_dir"], values, label="cope_dir")
        cope_path = _resolve_relative_or_spec(
            input_config,
            root=root,
            base=cope_dir,
            values=values,
            keys=("cope_image", "cope_image_path", "cope_path", "cope_pattern"),
            label="cope_image",
        )
        varcope_path = _resolve_relative_or_spec(
            input_config,
            root=root,
            base=cope_dir,
            values=values,
            keys=("varcope_image", "varcope_image_path", "varcope_path", "varcope_pattern"),
            label="varcope_image",
        )
        mask_path = _resolve_relative_or_spec(
            input_config,
            root=root,
            base=cope_dir,
            values=values,
            keys=("mask_image", "mask_path", "mask", "subject_mask"),
            label="mask_image",
        )
        missing = tuple(
            name
            for name, path in (
                ("cope", cope_path),
                ("varcope", varcope_path),
                ("mask", mask_path),
            )
            if not group.files.inspect(path, name, f"sub-{subject}")
        )
        inputs.append(
            FixedEffectsInput(
                subject_id=subject,
                session_id=session_id,
                task_id=task_id,
                model=model,
                contrast_id=contrast.contrast_id,
                cope_number=contrast.cope_number,
                cope_dir=cope_dir,
                cope_path=cope_path,
                varcope_path=varcope_path,
                mask_path=mask_path,
                missing=missing,
            )
        )
    group.inputs = tuple(inputs)


def _roi_loso_parameters(common: Mapping[str, Any], roi: Mapping[str, Any]) -> dict[str, Any]:
    # Resolve synonyms within each scope before applying the ROI overrides.
    fields = {**common, **roi}
    fallback = False
    for scope in (common, roi):
        for key, alias, parse in (
            ("seed_coordinate", "coordinate", _number_sequence),
            ("sphere_radius_mm", "radius_mm", _number_value),
        ):
            if key in scope or alias in scope:
                fields[key] = _agree(key, (parse(scope[k], label=k) for k in (key, alias) if k in scope))
        flags = _declarations(scope, "allow_below_threshold_fallback", "below_threshold_fallback")
        fallback = _agree("allow_below_threshold_fallback", (_bool_value(v, default=False) for v in flags), fallback)
    parameters = {
        "seed_coordinate": _required_value(fields, "seed_coordinate", "coordinate"),
        "search_radius_mm": _number_value(_required_value(fields, "search_radius_mm"), label="search_radius_mm"),
        "sphere_radius_mm": _required_value(fields, "sphere_radius_mm", "radius_mm"),
        "z_threshold": _number_value(_required_value(fields, "z_threshold"), label="z_threshold"),
        "allow_below_threshold_fallback": fallback,
        "fail_on_qc": _bool_value(fields.get("fail_on_qc"), default=True),
    }
    exploratory = _optional_number(fields.get("exploratory_z_threshold"))
    if exploratory is not None:
        parameters["exploratory_z_threshold"] = exploratory
    for key in ("min_voxels_warn", "min_voxels_fail"):
        value = _optional_int(fields.get(key))
        if value is not None:
            parameters[key] = value
    errors: list[str] = []
    _validate_common_numeric_rules(parameters, f"LOSO ROI {roi['label']}", errors)
    if errors:
        raise ValueError("; ".join(errors))
    return parameters


def _action_input_paths(job: LosoGroupMapJob, coverage_paths: Mapping[str, Path]) -> dict[str, Path]:
    paths: dict[str, Path] = {
        "loso_zstat": job.zstat_path,
        "group_mask": job.group_mask_path,
    }
    if job.heldout_input is not None:
        paths["heldout_mask"] = job.heldout_input.mask_path
    for item in job.training_inputs:
        paths[f"cope:sub-{item.subject_id}"] = item.cope_path
        paths[f"varcope:sub-{item.subject_id}"] = item.varcope_path
        paths[f"mask:sub-{item.subject_id}"] = item.mask_path
    for name, path in coverage_paths.items():
        paths[f"coverage_mask:{name}"] = path
    return paths


def _write_generated_group_mask_sidecar(
    job: Mapping[str, Any],
    generated: Mapping[str, Any],
    *,
    output_path: str | Path | None = None,
    voxel_count: int,
    root_refs: Mapping[str, str | Path] | None = None,
) -> Path:
    sidecar_path = Path(output_path) if output_path is not None else Path(str(generated["sidecar_path"]))
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    payload = normalize_sidecar_provenance(
        {
            "backend": GROUP_MASK_STRATEGY_FIXED_EFFECTS_INTERSECTION,
            "generation_policy": generated["strategy"],
            "scope": generated.get("scope"),
            "group_mask_path": generated["mask_path"],
            "source_mask_paths": list(generated.get("source_mask_paths", ())),
            "source_mask_count": len(tuple(generated.get("source_mask_paths", ()))),
            "voxel_count": voxel_count,
            "included_subjects": [f"sub-{subject}" for subject in generated.get("included_subjects", ())],
            "excluded_subjects": [f"sub-{subject}" for subject in generated.get("excluded_subjects", ())],
            "held_out_subject": f"sub-{job['heldout_subject']}",
            "contrast": job["contrast"],
            "cope_number": job["contrast"]["cope_number"],
            "model": job["model"],
            "roi_set": job["roi_set"],
            "session": f"ses-{job['session_id']}" if job.get("session_id") else None,
            "task": job["task_id"],
        },
        env_roots=_sidecar_env_roots(job),
        root_refs=root_refs,
    )
    payload = {key: value for key, value in payload.items() if value is not None}
    errors = validate_portable_provenance_paths(payload, label="LOSO generated group-mask sidecar")
    if errors:
        raise ValueError("Invalid LOSO generated group-mask sidecar provenance: " + "; ".join(errors))
    _write_optional_output(payload, sidecar_path)
    return sidecar_path


def _write_group_map_sidecar(
    job: Mapping[str, Any],
    *,
    output_path: str | Path | None = None,
    zstat_sha256: str,
    generated_mask_sha256: Mapping[str, str] | None,
    command_plan: Mapping[str, Any],
    cache_status: str,
    root_refs: Mapping[str, str | Path] | None = None,
) -> Path:
    sidecar_path = Path(output_path) if output_path is not None else Path(str(job["sidecar_path"]))
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    payload = normalize_sidecar_provenance(
        {
            "backend": "fsl_flame1",
            "cache_key": job["cache_key"],
            "cache_status": cache_status,
            "contrast": job["contrast"],
            "group_mask_path": job["group_mask_path"],
            "held_out_subject": f"sub-{job['heldout_subject']}",
            "model": job["model"],
            "roi_set": job["roi_set"],
            "session": f"ses-{job['session_id']}" if job.get("session_id") else None,
            "task": job["task_id"],
            "training_subjects": [f"sub-{item['subject_id']}" for item in job["training_inputs"]],
            "zstat_path": job["zstat_path"],
            "zstat_sha256": zstat_sha256,
            "generated_mask_sha256": generated_mask_sha256,
            "command_plan": command_plan,
        },
        env_roots=_sidecar_env_roots(job),
        root_refs=root_refs,
    )
    payload = {key: value for key, value in payload.items() if value is not None}
    errors = validate_portable_provenance_paths(payload, label="LOSO group-map sidecar")
    if errors:
        raise ValueError("Invalid LOSO group-map sidecar provenance: " + "; ".join(errors))
    _write_optional_output(payload, sidecar_path)
    return sidecar_path


def _can_reuse_group_map(job: Mapping[str, Any]) -> bool:
    if not job.get("cache_reuse"):
        return False
    zstat_path = Path(job["zstat_path"])
    sidecar_path = Path(job["sidecar_path"])
    try:
        _validate_staged_file(zstat_path)
        _validate_staged_file(sidecar_path)
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        return (
            isinstance(payload, Mapping)
            and payload.get("cache_key") == job["cache_key"]
            and payload.get("generated_mask_sha256") == _generated_digests(job)
            and isinstance(payload.get("zstat_sha256"), str)
            and file_sha256(zstat_path) == payload["zstat_sha256"]
        )
    except (OSError, ValueError, RoiRuntimeOutputError):
        return False


def _provenance_path_reference(path: str | Path, *, job: Mapping[str, Any], context: Any) -> str:
    env_roots: dict[str, str | Path] = {}
    output_root = job.get("output_root")
    if output_root is not None:
        env_roots["ROI_DERIV_ROOT"] = output_root
    return provenance_path_reference(path, env_roots=env_roots, root_refs=getattr(context, "root_refs", {}))


def _sidecar_env_roots(job: Mapping[str, Any]) -> dict[str, str | Path]:
    env_roots: dict[str, str | Path] = {}
    output_root = job.get("output_root")
    if output_root is not None:
        env_roots["ROI_DERIV_ROOT"] = output_root
    input_root = job.get("input_root")
    if input_root is not None:
        env_roots["ROI_FEAT_ROOT"] = input_root
    return env_roots


def _job_metadata(action: Any) -> Mapping[str, Any]:
    job = action.metadata.get("loso_group_job")
    if not isinstance(job, Mapping):
        raise ValueError("LOSO build action is missing group-map job metadata.")
    return job


def _roi_set_common_fields(roi_set: RoiSet) -> dict[str, Any]:
    return {
        **dict(roi_set.fields),
        "name": roi_set.name,
        "roi_set": roi_set.name,
        "desc": roi_set.desc,
        "backend": roi_set.backend,
    }


def _merge_fields(common: Mapping[str, Any], fields: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(common)
    for key, value in fields.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = {**dict(merged[key]), **dict(value)}
        else:
            merged[key] = value
    return merged


def _loso_block(fields: Mapping[str, Any]) -> Mapping[str, Any]:
    block = fields.get("loso", {})
    if not isinstance(block, Mapping):
        raise ValueError("LOSO settings under loso must form a mapping.")
    return block


def _declarations(fields: Mapping[str, Any], *keys: str) -> list[Any]:
    return [row[key] for row in (fields, _loso_block(fields)) for key in keys if key in row]


def _same_settings(left: Any, right: Any) -> bool:
    """Keep booleans, indices and decimal values distinct even in repeated mappings."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        return left.keys() == right.keys() and all(_same_settings(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_settings(a, b) for a, b in zip(left, right))
    return left == right


def _agree(label: str, values: Iterable[Any], default: Any = None) -> Any:
    declared = list(values)
    if not declared:
        return default
    first = declared[0]
    if any(not _same_settings(first, value) for value in declared[1:]):
        raise ValueError(f"Conflicting LOSO {label} declarations. Supply one unambiguous selection.")
    return first


def _label(value: Any, key: str) -> str:
    if (not isinstance(value, str) or not value or value in (".", "..")
            or not value.isprintable() or any(c.isspace() or c in "/\\{}," for c in value)):
        raise ValueError(f"LOSO {key} requires a nonempty literal string label.")
    return value


def _labels(value: Any, key: str, prefix: str = "") -> tuple[str, ...]:
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, (tuple, list)) or not items:
        raise ValueError(f"Supply one or more LOSO {key} labels.")
    result = []
    seen = set()
    for item in items:
        text = _label(item, key)
        if prefix:
            text = _label(text.removeprefix(prefix), key)
            if text.startswith(prefix):
                raise ValueError(f"Repeated {prefix} prefix on LOSO {key} label {item!r}.")
        if text in seen:
            raise ValueError(f"Duplicate LOSO {key} label {item!r} after normalization.")
        seen.add(text)
        result.append(text)
    return tuple(result)


@dataclass(frozen=True)
class _Selection:
    subjects: tuple[str, ...]
    heldouts: tuple[str, ...]
    sessions: tuple[str | None, ...]
    tasks: tuple[str, ...]
    models: tuple[str, ...]


def _selection(fields: Mapping[str, Any]) -> _Selection:
    def collect(*keys: str, prefix: str = "", default: Any = None) -> tuple:
        values = (_labels(value, keys[0], prefix) for value in _declarations(fields, *keys))
        selected = _agree(keys[0], values, default)
        if selected is None:
            raise ValueError(f"LOSO ROI config must define {keys[0]}.")
        return selected

    subjects = collect("subjects", "subject_ids", prefix="sub-")
    return _Selection(
        subjects,
        collect("heldout_subjects", "held_out_subjects", "heldout_subject", "held_out_subject",
                prefix="sub-", default=subjects),
        collect("session", "session_id", "sessions", "session_ids", prefix="ses-", default=(None,)),
        collect(*_TASK_KEYS),
        collect(*_MODEL_KEYS),
    )


def _contrast_label(row: Mapping[str, Any], *, definition: bool = False) -> str | None:
    keys = ("contrast_id", "contrast", "source_contrast")
    if definition:
        keys += ("id", "name")
    return _agree("contrast ID", (_label(v, "contrast ID") for v in _declarations(row, *keys)))


def _cope_number(row: Mapping[str, Any]) -> str | None:
    values = []
    for value in _declarations(row, "cope_number", "cope", "cope_id"):
        if type(value) not in (str, int) or not str(value).isascii() or not str(value).isdecimal() or int(value) < 1:
            raise ValueError("LOSO cope_number requires a positive COPE index.")
        values.append(str(value))
    return _agree("cope_number", values)


def _contrast_specs(fields: Mapping[str, Any]) -> tuple[LosoContrastSpec, ...]:
    raw = _agree("contrasts", _declarations(fields, "contrasts"))
    selected = _contrast_label(fields)
    index = _cope_number(fields)
    if raw is None:
        if selected and index:
            return (LosoContrastSpec(selected, index, _bids_label(selected), {}),)
        raise ValueError("LOSO ROI config must define contrasts or contrast_id plus cope_number.")
    if not isinstance(raw, list) or not raw:
        raise ValueError("LOSO contrasts must contain a non-empty list.")
    contrasts = {}
    for position, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"LOSO contrasts[{position}] must contain a mapping.")
        name = _contrast_label(item, definition=True)
        number = _cope_number(item)
        if name is None or number is None:
            raise ValueError(f"LOSO contrasts[{position}] must define id and cope_number.")
        if name in contrasts:
            raise ValueError(f"Duplicate LOSO contrast ID {name!r}. Supply one COPE index per contrast.")
        desc = _optional_text(item.get("desc") or item.get("method_desc")) or name
        contrasts[name] = LosoContrastSpec(name, number, _bids_label(desc), dict(item))
    if selected is not None and selected not in contrasts:
        raise ValueError(f"LOSO ROI references unknown contrast_id {selected!r}.")
    if index is not None:
        match = contrasts.get(selected) if selected else next(iter(contrasts.values())) if len(contrasts) == 1 else None
        if match is None or match.cope_number != index:
            raise ValueError("LOSO cope_number must match the declared contrast ID and index.")
    return tuple(contrasts.values())


def _contrast_for_roi(fields: Mapping[str, Any], contrasts: Sequence[LosoContrastSpec]) -> LosoContrastSpec:
    selected = _contrast_label(fields)
    if selected is None:
        if len(contrasts) == 1:
            return contrasts[0]
        raise ValueError("LOSO ROI must define contrast_id when multiple contrasts are configured.")
    return next(item for item in contrasts if item.contrast_id == selected)


def _method_desc(roi: RoiDefinition, contrast: LosoContrastSpec) -> str:
    return _bids_label(_optional_text(roi.desc) or contrast.desc)


def _fixed_effects_input_config(
    fields: Mapping[str, Any], *, required: bool = True,
) -> Mapping[str, Any] | None:
    keys = ("fixed_effects_inputs", "subject_fixed_effects", "subject_level_fixed_effects")
    sources = _declarations(fields, *keys)
    inputs = fields.get("inputs")
    if isinstance(inputs, Mapping):
        sources.extend(inputs[k] for k in ("fixed_effects", *keys[1:]) if k in inputs)
    if not sources and not required:
        return None
    config = _agree("fixed_effects_inputs", sources)
    if not isinstance(config, Mapping):
        raise ValueError("LOSO ROI config must define subject fixed-effects input discovery settings.")
    return config


def _option(fields: Mapping[str, Any], *keys: str) -> Any:
    return _agree(keys[0], (fields[key] for key in keys if fields.get(key) is not None))


def _normalized_fixed_effects_input_config(input_config: Mapping[str, Any]) -> Mapping[str, Any]:
    layout = _optional_text(_option(input_config, "layout", "source_layout"))
    if layout is not None and layout not in _FIXED_EFFECTS_INPUT_LAYOUTS:
        known = ", ".join(sorted(_FIXED_EFFECTS_INPUT_LAYOUTS))
        raise ValueError(f"Unsupported LOSO fixed-effects input layout {layout!r}. Known layouts: {known}.")
    cope_dir = _option(input_config, "cope_dir", "cope_dir_pattern")
    if layout == FIXED_EFFECTS_LAYOUT_FSL_GFEAT_NESTED:
        gfeat_dir = _option(input_config, "gfeat_dir", "gfeat_dir_template", "group_feat_dir", "group_feat_dir_template")
        if gfeat_dir is not None or cope_dir is None:
            nested = f"{gfeat_dir or _FSL_GFEAT_NESTED_GFEAT_DIR}/cope{{cope_number}}.feat"
            if cope_dir is not None and cope_dir != nested:
                raise ValueError("Conflicting LOSO cope_dir and gfeat_dir. Supply one directory template.")
            cope_dir = nested
    if cope_dir is None:
        raise ValueError("LOSO fixed-effects input config must define cope_dir or cope_dir_pattern.")
    return {**input_config, "layout": layout, "cope_dir": cope_dir}


def _root_options(spec: Mapping[str, Any]) -> tuple[str | None, Any]:
    ref = _optional_text(_option(spec, "root_ref", "output_root_ref"))
    root = _option(spec, "root", "output_root", "path_root")
    if ref is not None and root is not None:
        raise ValueError("Conflicting LOSO roots. Keep only root_ref or a single root path.")
    return ref, root


def _input_root(input_config: Mapping[str, Any], *, context: Any) -> Path:
    root_ref, root = _root_options(input_config)
    if root_ref is not None:
        return Path(context.resolve_root_ref(root_ref))
    if root is not None:
        return _resolve_path(root, context=context, values={}, label="fixed_effects.root")
    return context.project_root


def _uses_generated_group_mask(fields: Mapping[str, Any]) -> bool:
    spec, _label = _group_mask_config(fields)
    return _generated_group_mask_strategy(spec) is not None


def _plan_generated_group_mask(
    fields: Mapping[str, Any],
    *,
    context: Any,
    session_id: str | None,
    task_id: str,
    model: str,
    contrast: LosoContrastSpec,
    heldout_subject: str,
    training_inputs: Sequence[FixedEffectsInput],
    heldout_in_cohort: bool,
) -> GeneratedGroupMaskPlan:
    spec, label = _group_mask_config(fields)
    strategy = _generated_group_mask_strategy(spec)
    if strategy is None:
        raise ValueError(f"{label} must define strategy: {GROUP_MASK_STRATEGY_FIXED_EFFECTS_INTERSECTION}.")
    scope = _generated_group_mask_scope(spec)
    heldout = _strip_entity_prefix(heldout_subject, "sub")
    values = _group_mask_template_values(
        fields,
        session_id=session_id,
        task_id=task_id,
        model=model,
        contrast=contrast,
        heldout_subject=heldout,
    )
    mask_path = _resolve_path(spec, context=context, values=values, label=label)
    included = tuple(item.subject_id for item in training_inputs)
    return GeneratedGroupMaskPlan(
        strategy=strategy,
        scope=scope,
        mask_path=mask_path,
        sidecar_path=_nii_sidecar_path(mask_path),
        source_mask_paths=tuple(item.mask_path for item in training_inputs),
        included_subjects=included,
        excluded_subjects=(heldout,) if heldout_in_cohort else (),
        heldout_subject=heldout,
        contrast_id=contrast.contrast_id,
        cope_number=contrast.cope_number,
    )


def _resolve_static_group_mask_path(
    fields: Mapping[str, Any],
    *,
    context: Any,
    session_id: str | None,
    task_id: str,
    model: str,
    contrast: LosoContrastSpec,
) -> Path:
    spec, label = _group_mask_config(fields)
    if _generated_group_mask_strategy(spec) is not None:
        raise ValueError(f"{label} defines a generated group mask and requires LOSO planning context.")
    values = _group_mask_template_values(
        fields,
        session_id=session_id,
        task_id=task_id,
        model=model,
        contrast=contrast,
        heldout_subject=None,
    )
    return _resolve_path(spec, context=context, values=values, label=label)


def _group_mask_config(fields: Mapping[str, Any], *, required: bool = True) -> tuple[Any, str]:
    values = _declarations(fields, "group_mask", "group_mask_path", "mask")
    spec = _agree("group_mask", values)
    if spec is None and required:
        raise ValueError("LOSO ROI config must define a group_mask or group_mask_path.")
    return spec, "group_mask"


def _group_mask_template_values(
    fields: Mapping[str, Any],
    *,
    session_id: str | None,
    task_id: str,
    model: str,
    contrast: LosoContrastSpec,
    heldout_subject: str | None,
) -> dict[str, Any]:
    values = _entities(
        subject_id="group",
        session_id=session_id,
        task_id=task_id,
        model=model,
        fields={**fields, **contrast.fields},
        roi_set_name=_optional_text(fields.get("name")) or _optional_text(fields.get("roi_set")) or "roi_set",
    )
    values.update(
        {
            "contrast_id": contrast.contrast_id,
            "contrast": contrast.contrast_id,
            "contrast_desc": contrast.desc,
            "cope_number": contrast.cope_number,
            "cope": contrast.cope_number,
        }
    )
    if heldout_subject is not None:
        heldout = _strip_entity_prefix(heldout_subject, "sub")
        values.update(
            {
                "heldout_subject": heldout,
                "heldout_subject_id": heldout,
                "heldout_subject_dir": f"sub-{heldout}",
                "held_out_subject": heldout,
                "held_out_subject_id": heldout,
                "held_out_subject_dir": f"sub-{heldout}",
            }
        )
    return values


def _generated_group_mask_strategy(spec: Any) -> str | None:
    if not isinstance(spec, Mapping):
        return None
    raw = _optional_text(spec.get("strategy") or spec.get("source") or spec.get("policy"))
    if raw is None:
        return None
    strategy = _GENERATED_GROUP_MASK_STRATEGY_ALIASES.get(raw)
    if strategy is None:
        known = ", ".join(sorted(_GENERATED_GROUP_MASK_STRATEGY_ALIASES))
        raise ValueError(f"Unsupported generated LOSO group mask strategy {raw!r}. Known strategies: {known}.")
    return strategy


def _generated_group_mask_scope(spec: Any) -> str:
    if not isinstance(spec, Mapping):
        return "loso_training_subjects"
    scope = _optional_text(spec.get("scope")) or "loso_training_subjects"
    if scope not in _GENERATED_GROUP_MASK_SCOPES:
        known = ", ".join(sorted(_GENERATED_GROUP_MASK_SCOPES))
        raise ValueError(f"Unsupported generated LOSO group mask scope {scope!r}. Known scopes: {known}.")
    return scope


def _check_coverage(raw: Mapping[str, Any], policy: str) -> None:
    if not isinstance(raw, Mapping):
        raise ValueError("coverage_masks must contain a mapping.")
    if raw and policy != "intersection":
        raise ValueError("Use mask_intersection_policy intersection or remove extra coverage masks.")
    if any(not isinstance(name, str) or not name.strip() or name in {"group", "heldout_subject"} for name in raw):
        raise ValueError("Give each coverage mask a name other than the reserved group and heldout_subject.")


def _resolve_base_output_root(fields: Mapping[str, Any], *, context: Any) -> Path:
    outputs = fields.get("outputs")
    if isinstance(outputs, Mapping):
        if outputs.get("root_ref") is not None:
            root = context.resolve_root_ref(str(outputs["root_ref"]))
            subpath = _optional_text(outputs.get("path") or outputs.get("subpath"))
            return root / _named_root_relative_path(subpath, label="outputs.path") if subpath else root
        if outputs.get("path") is not None:
            return context.project_root / _named_root_relative_path(outputs["path"], label="outputs.path")
        for key in ("root", "output_root", "derivative_root"):
            if outputs.get(key) is not None:
                return _resolve_path(outputs[key], context=context, values={}, label=f"outputs.{key}")
    for key in ("output_root", "derivative_root"):
        if fields.get(key) is not None:
            return _resolve_path(fields[key], context=context, values={}, label=key)
    project = context.project_name or "project"
    return context.artifacts_root / "roi" / project / "derivatives"


def _build_roi_mask_path(
    derivative_root: Path,
    *,
    entities: Mapping[str, Any],
    roi_label: str,
    method_desc: str,
) -> Path:
    from research_platform.bids.roi import build_roi_mask_path

    return build_roi_mask_path(
        derivative_root,
        subject_id=str(entities["subject_id"]),
        session_id=_optional_text(entities.get("session_id")),
        task_id=str(entities["task_id"]),
        direction=_optional_text(entities.get("direction")),
        space=str(entities["space"]),
        resolution=_optional_text(entities.get("resolution")),
        roi_label=roi_label,
        method_desc=method_desc,
        pipeline_name=None,
        datatype=str(entities.get("datatype", "func")),
    )


def _build_loso_group_map_path(
    derivative_root: Path,
    *,
    session_id: str | None,
    task_id: str,
    space: str,
    direction: str | None,
    resolution: str | None,
    method_desc: str,
    heldout_subject: str,
) -> Path:
    from research_platform.bids.roi import build_loso_group_map_path

    return build_loso_group_map_path(
        derivative_root,
        session_id=session_id,
        task_id=task_id,
        direction=direction,
        space=space,
        resolution=resolution,
        method_desc=method_desc,
        heldout_subject=heldout_subject,
        statistic=None,
        suffix="zstat",
        pipeline_name=None,
    )


def _build_roi_sidecar_path(mask_path: Path) -> Path:
    from research_platform.bids.roi import build_roi_sidecar_path

    return build_roi_sidecar_path(mask_path)


def _nii_sidecar_path(path: Path) -> Path:
    if path.name.endswith(".nii.gz"):
        return path.with_name(f"{path.name[:-7]}.json")
    return path.with_suffix(".json")


def _resolve_relative_or_spec(
    input_config: Mapping[str, Any],
    *,
    root: Path,
    base: Path,
    values: Mapping[str, Any],
    keys: Sequence[str],
    label: str,
) -> Path:
    paths = []
    for key in keys:
        if input_config.get(key) is None:
            continue
        raw = input_config[key]
        if isinstance(raw, Mapping):
            paths.append(_resolve_path(raw, context=_PathContext(root), values=values, label=key))
            continue
        rendered = _render_template(str(raw), values, label=key)
        path = Path(rendered).expanduser()
        directory = root if key.endswith(("pattern", "_path")) else base
        paths.append(directory / path)
    if paths:
        return _agree(label, paths)
    if input_config["layout"] == FIXED_EFFECTS_LAYOUT_FSL_GFEAT_NESTED:
        return base / _FSL_GFEAT_NESTED_IMAGES[label]
    raise ValueError(f"LOSO fixed-effects input config must define {label}.")


def _resolve_input_path(root: Path, pattern: Any, values: Mapping[str, Any], *, label: str) -> Path:
    rendered = _render_template(str(pattern), values, label=label)
    path = Path(rendered).expanduser()
    return root / path


def _resolve_path(spec: Any, *, context: Any, values: Mapping[str, Any], label: str) -> Path:
    # Keep the declared entry for collision checks. Fingerprints resolve its target.
    if isinstance(spec, (str, Path)):
        rendered = _render_template(str(spec), values, label=label)
        path = Path(rendered).expanduser()
        return context.project_root / path
    if not isinstance(spec, Mapping):
        raise ValueError(f"{label} must be a path string or mapping.")
    root_ref, root_value = _root_options(spec)
    if root_ref is not None:
        base = context.resolve_root_ref(root_ref)
    else:
        base = _resolve_path_root(root_value, context=context, values=values, label=f"{label}.root") if root_value is not None else context.project_root
    raw = _option(spec, "pattern", "path", "output_template", "template", "subpath")
    if raw is None:
        return Path(base)
    rendered = _render_template(str(raw), values, label=label)
    if root_ref is not None:
        return Path(base) / _named_root_relative_path(rendered, label=label)
    path = Path(rendered).expanduser()
    return Path(base) / path


def _resolve_path_root(root_value: Any, *, context: Any, values: Mapping[str, Any], label: str) -> Path:
    if isinstance(root_value, Mapping):
        return _resolve_path(root_value, context=context, values=values, label=label)
    rendered = _render_template(str(root_value), values, label=label)
    path = Path(rendered).expanduser()
    return context.project_root / path


class _PathContext:
    def __init__(self, root: Path) -> None:
        self.project_root = root

    def resolve_root_ref(self, name: str) -> Path:
        raise ValueError(f"Nested input path specs cannot use root_ref {name!r}.")


def _required_value(fields: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if fields.get(key) is not None:
            return fields[key]
    raise ValueError(f"LOSO ROI config must define one of: {', '.join(keys)}.")


def _entities(
    *,
    subject_id: str,
    session_id: str | None,
    task_id: str,
    model: str,
    fields: Mapping[str, Any],
    roi_set_name: str,
) -> dict[str, Any]:
    subject = _strip_entity_prefix(subject_id, "sub")
    session = _strip_entity_prefix(session_id, "ses") if session_id is not None else None
    direction = _optional_text(fields.get("direction") or fields.get("dir"))
    resolution = _optional_text(fields.get("resolution") or fields.get("res"))
    space = _optional_text(fields.get("space"))
    if space is None:
        raise ValueError("LOSO ROI config must define space.")
    return {
        "subject_id": subject,
        "subject": subject,
        "subject_dir": f"sub-{subject}" if subject != "group" else "group",
        "session_id": session,
        "session": session,
        "session_dir": f"ses-{session}" if session else "",
        "task_id": task_id,
        "task": task_id,
        "model": model,
        "space": space,
        "direction": direction,
        "dir": direction,
        "resolution": resolution,
        "res": resolution,
        "datatype": _optional_text(fields.get("datatype")) or "func",
        "roi_set": roi_set_name,
    }


def _missing_input_messages(inputs: Sequence[FixedEffectsInput]) -> list[str]:
    messages: list[str] = []
    for item in inputs:
        for missing in item.missing:
            path = getattr(item, f"{missing}_path")
            messages.append(f"sub-{item.subject_id} missing {missing}: {path}")
    return messages


def _missing_policy(fields: Mapping[str, Any]) -> str:
    policies = _declarations(fields, "missing_inputs", "missing_input_policy")
    policy = _agree("missing_inputs", policies, "warn")
    if policy not in ("warn", "error"):
        raise ValueError("missing_input_policy must be warn or error.")
    return policy


def _mask_intersection_policy(fields: Mapping[str, Any]) -> str:
    values = (_optional_text(value) for value in _declarations(fields, "mask_intersection_policy"))
    policy = _agree("mask_intersection_policy", filter(None, values), "intersection")
    if policy not in {"none", "intersection"}:
        raise ValueError("LOSO mask execution supports mask_intersection_policy none or intersection.")
    return policy


def _cache_reuse(fields: Mapping[str, Any]) -> bool:
    values = [cache.get("reuse") for cache in _declarations(fields, "cache") if isinstance(cache, Mapping)]
    values.append(fields.get("reuse_loso_group_maps"))
    flags = (_bool_value(value, default=True) for value in values if value is not None)
    return _agree("cache.reuse", flags, True)


def _backend_config(fields: Mapping[str, Any]) -> dict[str, Any]:
    settings = _declarations(fields, "backend_config")
    settings.append(fields.get("fsl_flame1"))
    configs = [dict(value) for value in settings if isinstance(value, Mapping) and value]
    if configs:
        return _agree("backend_config", configs)
    runtime = fields.get("runtime")
    if isinstance(runtime, Mapping):
        return dict(runtime)
    return {}


def _path_fingerprint(path: str | Path, *, image: bool = False) -> dict[str, Any]:
    resolved = Path(path).resolve()
    if image and not resolved.name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"Use a single-file .nii or .nii.gz LOSO image: {path}.")
    try:
        info = resolved.stat()
    except FileNotFoundError:
        return {"path": str(resolved), "exists": False}
    except OSError as exc:
        raise ValueError(f"Cannot inspect LOSO input {path}: {exc}") from exc
    if image and (not stat.S_ISREG(info.st_mode) or info.st_size == 0):
        raise ValueError(f"Expected a regular, nonempty LOSO image: {path}.")
    return {
        "path": str(resolved), "exists": True, "dev": info.st_dev, "ino": info.st_ino,
        "size": info.st_size, "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns,
    }


def _render_template(template: str, values: Mapping[str, Any], *, label: str) -> str:
    names = {field_name for _, field_name, _, _ in Formatter().parse(template) if field_name}
    missing = sorted(name for name in names if name not in values)
    if missing:
        raise ValueError(f"{label} references missing template field(s): {', '.join(missing)}.")
    return template.format(**values)


def _strip_entity_prefix(value: str | None, prefix: str) -> str:
    text = _optional_text(value)
    if text is None:
        return ""
    token = f"{prefix}-"
    return text[len(token) :] if text.startswith(token) else text


def _bids_label(value: str) -> str:
    cleaned = "".join(character for character in str(value) if character.isalnum())
    if not cleaned:
        raise ValueError(f"Cannot derive BIDS-like label from {value!r}.")
    return cleaned


def _number_sequence(value: Any, *, label: str) -> tuple[float, float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f"{label} must contain exactly three numeric values.")
    return tuple(_number_value(item, label=f"{label}[{index}]") for index, item in enumerate(value))


def _number_value(value: Any, *, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be numeric.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite.")
    return number


def _optional_number(value: Any) -> float | None:
    if value is None:
        return None
    return _number_value(value, label="number")


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    return int(value)


def _minimum(fields: Mapping[str, Any]) -> int:
    numbers = []
    for value in _declarations(fields, "min_group_n"):
        if isinstance(value, str) and value.isascii() and value.isdecimal() and not value.startswith("0"):
            value = int(value)
        if type(value) is not int or value <= 0:
            raise ValueError("LOSO min_group_n must be a positive integer.")
        numbers.append(value)
    if not numbers:
        raise ValueError("LOSO ROI config must define min_group_n.")
    return _agree("min_group_n", numbers)


def _bool_value(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError("Boolean LOSO ROI config fields must contain true or false.")
