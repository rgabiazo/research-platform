from __future__ import annotations

import ast
import builtins
from dataclasses import replace
from enum import Enum
import json
import math
from pathlib import Path

import pytest

import research_platform.analysis.mvpa.prepared_distances as prepared_distances
from research_platform.analysis.mvpa import (
    DistanceEstimate,
    ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
    METRIC_EUCLIDEAN,
    NOISE_NORMALIZATION_DIAGONAL,
    MvpaPatternRowPreparationQcRow,
    NOISE_NORMALIZATION_IDENTITY,
    PreparedMvpaPatternGroup,
    PreparedMvpaPatternRow,
    compute_mvpa_distances_from_prepared_groups,
    prepare_mvpa_pattern_row_groups,
    rdm_long_rows_from_estimates,
)


def _row(
    condition_id: str,
    cv_label: str,
    feature_values: list[float],
    *,
    index: int,
    group_key: dict[str, str] | None = None,
    voxel_index_hash: str | None = None,
    noise_values: list[object] | tuple[object, ...] = (),
    noise_usable: bool | None = None,
    noise_status: str | None = None,
    noise_feature_count: int | None = None,
    noise_voxel_index_hash: str | None = None,
) -> PreparedMvpaPatternRow:
    return PreparedMvpaPatternRow(
        pattern_id=f"p{index}",
        condition_id=condition_id,
        cv_unit="run",
        cv_label=cv_label,
        feature_values=feature_values,
        feature_count=len(feature_values),
        group_key={"subject_id": "sub-01"} if group_key is None else group_key,
        source_row_index=index,
        voxel_index_hash=voxel_index_hash,
        noise_values=noise_values,
        noise_usable=noise_usable,
        noise_status=noise_status,
        noise_feature_count=noise_feature_count,
        noise_voxel_index_hash=noise_voxel_index_hash,
    )


def _first_seen(values: list[str]) -> tuple[str, ...]:
    ordered: dict[str, None] = {}
    for value in values:
        ordered[value] = None
    return tuple(ordered)


def _group(
    rows: list[PreparedMvpaPatternRow],
    *,
    group_id: str = "g1",
    group_key: dict[str, str] | None = None,
    condition_ids: tuple[str, ...] | None = None,
    voxel_index_hash: str | None = None,
) -> PreparedMvpaPatternGroup:
    resolved_group_key = {"subject_id": "sub-01"} if group_key is None else group_key
    return PreparedMvpaPatternGroup(
        group_id=group_id,
        group_key=resolved_group_key,
        group_by=tuple(resolved_group_key),
        rows=tuple(rows),
        cv_unit="run",
        cv_labels=_first_seen([row.cv_label for row in rows]),
        condition_ids=condition_ids or _first_seen([row.condition_id for row in rows]),
        feature_count=len(rows[0].feature_values) if rows else 1,
        voxel_index_hash=voxel_index_hash,
    )


def _valid_negative_group() -> PreparedMvpaPatternGroup:
    rows = [
        _row("a", "fold-1", [1.0, 0.0], index=1),
        _row("b", "fold-1", [0.0, 0.0], index=2),
        _row("a", "fold-2", [-2.0, 0.0], index=3),
        _row("b", "fold-2", [0.0, 0.0], index=4),
    ]
    return _group(rows, condition_ids=("a", "b"))


def _valid_identity_group() -> PreparedMvpaPatternGroup:
    rows = [
        _row("a", "fold-1", [1.0, 2.0], index=1),
        _row("b", "fold-1", [0.0, 0.0], index=2),
        _row("a", "fold-2", [3.0, 4.0], index=3),
        _row("b", "fold-2", [0.0, 0.0], index=4),
    ]
    return _group(rows, condition_ids=("a", "b"))


def _diagonal_row(
    condition_id: str,
    cv_label: str,
    feature_values: list[float],
    *,
    index: int,
    noise_values: list[object] | tuple[object, ...],
    noise_usable: bool | None = True,
    noise_feature_count: int | None = None,
    voxel_index_hash: str | None = "hash-a",
    noise_voxel_index_hash: str | None = "hash-a",
) -> PreparedMvpaPatternRow:
    return _row(
        condition_id,
        cv_label,
        feature_values,
        index=index,
        voxel_index_hash=voxel_index_hash,
        noise_values=noise_values,
        noise_usable=noise_usable,
        noise_status="nonpositive_noise_values" if noise_usable is False else None,
        noise_feature_count=len(noise_values) if noise_feature_count is None else noise_feature_count,
        noise_voxel_index_hash=noise_voxel_index_hash,
    )


def _valid_diagonal_group() -> PreparedMvpaPatternGroup:
    rows = [
        _diagonal_row("a", "fold-1", [2.0, 4.0], index=1, noise_values=[1.0, 4.0]),
        _diagonal_row("b", "fold-1", [0.0, 0.0], index=2, noise_values=[3.0, 4.0]),
        _diagonal_row("a", "fold-2", [6.0, 8.0], index=3, noise_values=[2.0, 2.0]),
        _diagonal_row("b", "fold-2", [0.0, 0.0], index=4, noise_values=[2.0, 6.0]),
    ]
    return _group(rows, condition_ids=("a", "b"), voxel_index_hash="hash-a")


def _diagonal_group_with_first_row(
    *,
    noise_values: list[object] | tuple[object, ...] = (1.0, 4.0),
    noise_usable: bool | None = True,
    noise_feature_count: int | None = 2,
    voxel_index_hash: str | None = "hash-a",
    noise_voxel_index_hash: str | None = "hash-a",
    group_voxel_index_hash: str | None = "hash-a",
) -> PreparedMvpaPatternGroup:
    rows = [
        _diagonal_row(
            "a",
            "fold-1",
            [2.0, 4.0],
            index=1,
            noise_values=noise_values,
            noise_usable=noise_usable,
            noise_feature_count=noise_feature_count,
            voxel_index_hash=voxel_index_hash,
            noise_voxel_index_hash=noise_voxel_index_hash,
        ),
        _diagonal_row("b", "fold-1", [0.0, 0.0], index=2, noise_values=[3.0, 4.0]),
        _diagonal_row("a", "fold-2", [6.0, 8.0], index=3, noise_values=[2.0, 2.0]),
        _diagonal_row("b", "fold-2", [0.0, 0.0], index=4, noise_values=[2.0, 6.0]),
    ]
    return _group(rows, condition_ids=("a", "b"), voxel_index_hash=group_voxel_index_hash)


def _raw_manual_pattern_row(
    condition_id: str,
    run_id: str,
    feature_values: list[float],
    *,
    event_count: int | None,
    index: int,
    noise_values: list[float] | tuple[float, ...] = (1.0, 1.0),
) -> dict[str, object]:
    return {
        "pattern_id": f"raw-{index}",
        "condition_id": condition_id,
        "feature_values": feature_values,
        "feature_count": len(feature_values),
        "subject_id": "sub-01",
        "session_id": "ses-01",
        "run_id": run_id,
        "task_id": "memory",
        "direction": "AP",
        "model": "modelA",
        "pattern_source_name": "success_feat",
        "roi_source_name": "primary8",
        "roi_label": "EncodingFrontalPole",
        "voxel_order": "c_flat_index",
        "voxel_index_hash": "hash-a",
        "usable": True,
        "event_count": event_count,
        "noise_values": list(noise_values),
        "noise_usable": True,
        "noise_feature_count": len(noise_values),
        "noise_voxel_index_hash": "hash-a",
    }


def _codes(result) -> set[str]:
    return {qc.code for qc in result.qc_rows}


def _provenance(result) -> dict[str, object]:
    return {row.key: row.value for row in result.provenance}


def _require_optional_rsatoolbox() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("rsatoolbox")


def _assert_prepared_distance_parity(rsatoolbox_result, native_result) -> None:
    assert rsatoolbox_result.errors == ()
    assert native_result.errors == ()
    assert len(rsatoolbox_result.distances) == len(native_result.distances)
    for rsa_distance, native_distance in zip(
        rsatoolbox_result.distances,
        native_result.distances,
        strict=True,
    ):
        assert rsa_distance.group_id == native_distance.group_id
        assert rsa_distance.group_key == native_distance.group_key
        assert rsa_distance.condition_id_a == native_distance.condition_id_a
        assert rsa_distance.condition_id_b == native_distance.condition_id_b
        assert rsa_distance.distance == pytest.approx(native_distance.distance)
        assert rsa_distance.metric == native_distance.metric
        assert rsa_distance.engine_name == "rsatoolbox"
        assert native_distance.engine_name == "native_reference"
        assert rsa_distance.normalization_method == native_distance.normalization_method
        assert rsa_distance.cv_unit_count == native_distance.cv_unit_count
        assert rsa_distance.feature_count == native_distance.feature_count
        assert rsa_distance.observation_count == native_distance.observation_count
        assert rsa_distance.context == native_distance.context


def test_native_reference_default_behavior_remains_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.endswith("rsatoolbox_adapter") or "rsatoolbox_adapter" in (fromlist or ()):
            raise AssertionError("default native_reference path imported the rsatoolbox adapter")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    result = compute_mvpa_distances_from_prepared_groups([_valid_negative_group()])

    assert result.errors == ()
    assert len(result.distances) == 1
    distance = result.distances[0]
    assert (distance.condition_id_a, distance.condition_id_b) == ("a", "b")
    assert distance.distance == pytest.approx(-2.0)
    assert distance.cv_unit_count == 2
    assert distance.engine_name == "native_reference"
    assert distance.normalization_method == NOISE_NORMALIZATION_IDENTITY
    provenance = _provenance(result)
    assert provenance["engine_name"] == "native_reference"
    assert provenance["native_reference_fallback_used"] is False
    assert provenance["rsatoolbox_adapter_used"] is False
    assert provenance["distance_engine_failure_count"] == 0


def test_explicit_rsatoolbox_selection_uses_optional_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    from research_platform.analysis.mvpa import rsatoolbox_adapter

    calls: list[tuple[tuple[float, ...] | None, str]] = []

    def fake_compute_distances(self, dataset, request):
        calls.append((self.diagonal_variances, request.engine_name))
        return (
            DistanceEstimate(
                condition_id_a="a",
                condition_id_b="b",
                distance=-2.0,
                metric=request.metric,
                engine_name=self.name,
                normalization_method=request.noise_normalization.method,
                cv_unit_count=2,
                context={
                    "condition_index_a": 0,
                    "condition_index_b": 1,
                    "feature_count": len(dataset.feature_names),
                    "observation_count": len(dataset.observations),
                },
            ),
        )

    monkeypatch.setattr(rsatoolbox_adapter.RsatoolboxDistanceEngine, "compute_distances", fake_compute_distances)

    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_negative_group()],
        engine_name="rsatoolbox",
    )

    assert result.errors == ()
    assert calls == [(None, "rsatoolbox")]
    assert isinstance(result.distances[0], prepared_distances.PreparedMvpaDistanceRow)
    assert result.distances[0].engine_name == "rsatoolbox"
    assert result.distances[0].distance == pytest.approx(-2.0)
    provenance = _provenance(result)
    assert provenance["engine_name"] == "rsatoolbox"
    assert provenance["rsatoolbox_adapter_used"] is True
    assert provenance["native_reference_fallback_used"] is False
    assert provenance["distance_engine_failure_count"] == 0


def test_rsatoolbox_missing_dependency_returns_qc_without_native_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from research_platform.analysis.mvpa import rsatoolbox_adapter

    real_import_module = rsatoolbox_adapter.importlib.import_module

    def fake_import_module(name: str):
        if name == "numpy":
            raise ImportError("simulated missing numpy")
        return real_import_module(name)

    monkeypatch.setattr(rsatoolbox_adapter.importlib, "import_module", fake_import_module)

    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_negative_group()],
        engine_name="rsatoolbox",
    )

    assert result.distances == ()
    assert _codes(result) == {"optional_distance_engine_unavailable"}
    assert "numpy" in result.errors[0]
    assert "native_reference" in result.errors[0]
    qc_row = result.qc_rows[0]
    assert qc_row.context["engine_name"] == "rsatoolbox"
    assert qc_row.context["optional_dependency"] == "numpy"
    assert qc_row.context["native_reference_fallback_used"] is False
    provenance = _provenance(result)
    assert provenance["rsatoolbox_adapter_used"] is True
    assert provenance["native_reference_fallback_used"] is False
    assert provenance["distance_engine_failure_count"] == 1


def test_rsatoolbox_diagonal_receives_mean_prepared_noise_variances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from research_platform.analysis.mvpa import rsatoolbox_adapter

    calls: list[tuple[float, ...] | None] = []

    def fake_compute_distances(self, dataset, request):
        calls.append(None if self.diagonal_variances is None else tuple(self.diagonal_variances))
        return (
            DistanceEstimate(
                condition_id_a="a",
                condition_id_b="b",
                distance=14.0,
                metric=request.metric,
                engine_name=self.name,
                normalization_method=request.noise_normalization.method,
                cv_unit_count=2,
                context={
                    "condition_index_a": 0,
                    "condition_index_b": 1,
                    "feature_count": len(dataset.feature_names),
                    "observation_count": len(dataset.observations),
                },
            ),
        )

    monkeypatch.setattr(rsatoolbox_adapter.RsatoolboxDistanceEngine, "compute_distances", fake_compute_distances)

    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_diagonal_group()],
        engine_name="rsatoolbox",
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.errors == ()
    assert calls == [(2.0, 4.0)]
    assert all(isinstance(value, float) for value in calls[0])
    assert result.distances[0].normalization_method == NOISE_NORMALIZATION_DIAGONAL
    provenance = _provenance(result)
    assert provenance["diagonal_noise_groups_succeeded"] == 1
    assert provenance["rsatoolbox_adapter_used"] is True


def test_valid_diagonal_crossnobis_uses_mean_prepared_noise_variances() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_diagonal_group()],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.errors == ()
    assert len(result.distances) == 1
    distance = result.distances[0]
    assert distance.distance == pytest.approx(14.0)
    assert distance.normalization_method == NOISE_NORMALIZATION_DIAGONAL
    provenance = _provenance(result)
    assert provenance["phase"] == "3B.4"
    assert provenance["noise_aggregation"] == "mean"
    assert provenance["diagonal_noise_groups_attempted"] == 1
    assert provenance["diagonal_noise_groups_succeeded"] == 1
    assert provenance["diagonal_noise_groups_failed"] == 0
    assert provenance["output_written"] is False
    assert provenance["rsatoolbox_adapter_used"] is False


@pytest.mark.parametrize("engine", ["native_reference", ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1])
@pytest.mark.parametrize("unit,other,valid", [
    ("run", "run-01", False), ("session", "ses-01", False), ("subject", "sub-01", False),
    ("run", "run-1", True), ("session", "ses-1", True), ("custom", "run-01", True),
])
def test_typed_cv_revalidated_before_pair_estimation(engine, unit, other, valid) -> None:
    rows = [
        _diagonal_row(condition, label, features, index=i, noise_values=[1, 1])
        for i, (condition, label, features) in enumerate([
            ("a", "01", [1, -1]), ("b", "01", [0, 0]),
            ("a", other, [-1, 1]), ("b", other, [0, 0]),
        ])
    ]
    group = replace(_group(rows, voxel_index_hash="hash-a"), cv_unit=unit,
                    rows=[replace(row, cv_unit=unit) for row in rows])
    result = compute_mvpa_distances_from_prepared_groups(
        [group], engine_name=engine, noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )
    if not valid:
        assert not result.distances and "invalid_cv_labels" in _codes(result)
        return
    assert not result.errors
    pair, = result.distances
    # Native sums products. Manual averages products of centered differences.
    assert pair.distance == (-2 if engine == "native_reference" else -1)
    assert pair.cv_unit_count == 2
    assert pair.context["cv_unit"] == unit and pair.context["cv_labels"] == ("01", other)
    estimate = DistanceEstimate(
        pair.condition_id_a, pair.condition_id_b, pair.distance, pair.metric,
        engine_name=pair.engine_name, normalization_method=pair.normalization_method,
        cv_unit_count=pair.cv_unit_count, context=pair.context,
    )
    assert rdm_long_rows_from_estimates([estimate])[0]["cv_labels"] == ("01", other)


def test_manual_diagonal_engine_uses_run_pair_dot_per_valid_voxel() -> None:
    rows = [
        _diagonal_row("a", "run-1", [1.0, -1.0], index=1, noise_values=[1.0, 1.0]),
        _diagonal_row("b", "run-1", [0.0, 0.0], index=2, noise_values=[1.0, 1.0]),
        _diagonal_row("a", "run-2", [1.0, -1.0], index=3, noise_values=[1.0, 1.0]),
        _diagonal_row("b", "run-2", [0.0, 0.0], index=4, noise_values=[1.0, 1.0]),
    ]

    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, condition_ids=("a", "b"), voxel_index_hash="hash-a")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.errors == ()
    distance = result.distances[0]
    assert distance.engine_name == ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1
    assert distance.distance == pytest.approx(1.0)
    assert distance.feature_count == 2
    assert distance.context["run_pair_details"][0]["dot_product"] == pytest.approx(2.0)
    assert distance.context["min_retained_features"] == 2


@pytest.mark.parametrize(
    "repeats,baseline,second_delta,expected",
    [
        ([1, math.ulp(1.0) / 8, -1], 0, 1, math.ulp(1.0) / 96),
        ([1, math.nextafter(1, math.inf)], 1, 1, math.ulp(1.0) / 8),
        ([1e308, 1e308], 0, 1, 2.5e307),
        ([math.ulp(0.0), 0], 0, 8, math.ulp(0.0)),
    ],
)
def test_manual_diagonal_keeps_exact_cell_means_until_centering(repeats, baseline, second_delta, expected) -> None:
    # For two features with unit noise, centering [d, 0] gives [d/2, -d/2].
    for order in (repeats, repeats[::-1]):
        cells = [
            *(("z", "u", value) for value in order),
            ("b", "u", baseline), ("z", "v", second_delta), ("b", "v", 0),
        ]
        rows = [
            _diagonal_row(condition, run, [str(value), 0], index=i, noise_values=[1, 1])
            for i, (condition, run, value) in enumerate(cells)
        ]
        result = compute_mvpa_distances_from_prepared_groups(
            [_group(rows, voxel_index_hash="hash-a")],
            engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
            noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        )
        assert result.errors == ()
        distance, = result.distances
        assert distance.distance == expected
        assert distance.context["run_pair_details"][0]["dot_product"] == 2 * expected
        json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "scale,other_variance,expected",
    [
        (math.ulp(0.0), 2 * math.ulp(0.0), 2 / 3),
        (1e308, 1e308, 1.0),
    ],
)
def test_native_diagonal_keeps_exact_variance_mean_until_division(scale, other_variance, expected) -> None:
    rows = [
        _diagonal_row(condition, run, [value, 0], index=i, noise_values=[variance, 1])
        for i, (condition, run, value, variance) in enumerate([
            ("z", "u", scale, scale), ("b", "u", 0, scale),
            ("z", "v", 1, other_variance), ("b", "v", 0, other_variance),
        ])
    ]
    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, voxel_index_hash="hash-a")],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.errors == ()
    assert result.distances[0].distance == expected
    json.dumps(result.to_dict(), allow_nan=False)


def test_manual_diagonal_range_failure_is_pair_qc() -> None:
    rows = [
        _diagonal_row(condition, run, vector, index=i, noise_values=[1, 1])
        for i, (condition, run, vector) in enumerate([
            ("a", "u", [1e-190, 0]), ("b", "u", [0, 0]),
            ("a", "v", [1e-190, 0]), ("b", "v", [0, 0]),
        ])
    ]
    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, voxel_index_hash="hash-a")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )
    assert not result.distances
    failure = next(row for row in result.qc_rows if row.code == "distance_computation_failed")
    assert (failure.condition_id_a, failure.condition_id_b) == ("a", "b")
    assert "rescale" in failure.message.lower()


def _four_condition_manual_group(
    *,
    missing_condition_d_in_run3: bool = False,
    missing_condition_d_in_run2: bool = False,
    noise_values_run1: list[object] | tuple[object, ...] = (1.0, 1.0),
    noise_values_run2: list[object] | tuple[object, ...] = (1.0, 1.0),
    noise_values_run3: list[object] | tuple[object, ...] = (1.0, 1.0),
    noise_usable_run1: bool | None = True,
    noise_usable_run2: bool | None = True,
    noise_usable_run3: bool | None = True,
    d_run2_noise_voxel_hash: str | None = "hash-a",
) -> PreparedMvpaPatternGroup:
    condition_vectors = {
        "a": [1.0, 0.0],
        "b": [0.0, 0.0],
        "c": [0.0, 1.0],
        "d": [1.0, 1.0],
    }
    rows: list[PreparedMvpaPatternRow] = []
    index = 1
    for run_label, noise_values, noise_usable in (
        ("run-1", noise_values_run1, noise_usable_run1),
        ("run-2", noise_values_run2, noise_usable_run2),
        ("run-3", noise_values_run3, noise_usable_run3),
    ):
        for condition_id, vector in condition_vectors.items():
            if condition_id == "d" and run_label == "run-3" and missing_condition_d_in_run3:
                continue
            if condition_id == "d" and run_label == "run-2" and missing_condition_d_in_run2:
                continue
            rows.append(
                _diagonal_row(
                    condition_id,
                    run_label,
                    [*vector, *([0.0] * (len(noise_values) - 2))],
                    index=index,
                    noise_values=noise_values,
                    noise_usable=noise_usable,
                    noise_voxel_index_hash=d_run2_noise_voxel_hash
                    if condition_id == "d" and run_label == "run-2"
                    else "hash-a",
                )
            )
            index += 1
    return _group(rows, condition_ids=("a", "b", "c", "d"), voxel_index_hash="hash-a")


def test_manual_diagonal_all_pairs_computes_six_pairs_from_four_conditions() -> None:
    condition_pairs = [
        {"id": "a_minus_b", "left": "a", "right": "b"},
        {"id": "a_minus_c", "left": "a", "right": "c"},
        {"id": "a_minus_d", "left": "a", "right": "d"},
        {"id": "b_minus_c", "left": "b", "right": "c"},
        {"id": "b_minus_d", "left": "b", "right": "d"},
        {"id": "c_minus_d", "left": "c", "right": "d"},
    ]

    result = compute_mvpa_distances_from_prepared_groups(
        [_four_condition_manual_group()],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        condition_pairs=condition_pairs,
    )

    assert result.errors == ()
    assert len(result.distances) == 6
    assert [row.condition_pair_id for row in result.distances] == [pair["id"] for pair in condition_pairs]
    assert all(row.cv_unit_count == 3 for row in result.distances)


def test_manual_diagonal_all_pairs_missing_condition_warns_when_enough_cv_units_remain() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_four_condition_manual_group(missing_condition_d_in_run3=True)],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.errors == ()
    assert len(result.distances) == 6
    distances_by_pair = {
        frozenset((row.condition_id_a, row.condition_id_b)): row.cv_unit_count for row in result.distances
    }
    assert distances_by_pair[frozenset(("a", "d"))] == 2
    assert distances_by_pair[frozenset(("a", "b"))] == 3
    assert any(
        row.code == "manual_pair_missing_condition_in_run" and row.status == "warning"
        for row in result.qc_rows
    )


def test_manual_diagonal_all_pairs_too_few_cv_units_remains_error() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [
            _four_condition_manual_group(
                missing_condition_d_in_run2=True,
                missing_condition_d_in_run3=True,
            )
        ],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert len(result.distances) == 3
    assert result.errors
    assert "insufficient_valid_runs" in _codes(result)


def test_manual_diagonal_all_pairs_incompatible_noise_hash_fails_cleanly() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_four_condition_manual_group(missing_condition_d_in_run3=True, d_run2_noise_voxel_hash="hash-b")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert len(result.distances) == 3
    assert "manual_diagonal_noise_voxel_hash_mismatch" in _codes(result)
    assert any(row.status == "failed" for row in result.qc_rows if row.code == "manual_diagonal_noise_voxel_hash_mismatch")


def test_manual_diagonal_all_pairs_drop_features_policy_filters_nonpositive_noise() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [
            _four_condition_manual_group(
                noise_values_run1=(1.0, 0.0, 1.0),
                noise_usable_run1=False,
                noise_values_run2=(1.0, 4.0, 1.0),
                noise_values_run3=(1.0, 4.0, 1.0),
            )
        ],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        noise_nonpositive_policy="drop_features",
        min_retained_features=1,
    )

    assert result.errors == ()
    assert len(result.distances) == 6
    assert all(row.context["retained_feature_count"] == 2 for row in result.distances)
    assert _provenance(result)["min_retained_features"] == 2
    assert any(
        row.code == "manual_diagonal_noise_feature_filter_warning" and row.status == "warning"
        for row in result.qc_rows
    )


def test_manual_diagonal_cannot_center_a_single_remaining_feature() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_four_condition_manual_group(noise_values_run1=(1, 0), noise_usable_run1=False)],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        noise_nonpositive_policy="drop_features",
        min_retained_features=1,
    )
    assert not result.distances
    failed = [row for row in result.qc_rows if row.code == "insufficient_valid_voxels"]
    assert len(failed) == 6
    assert all(row.context["retained_feature_count"] == 1 for row in failed)
    assert all(row.context["min_valid_voxels"] == 2 for row in failed)


@pytest.mark.parametrize("manual", [True, False])
def test_prepared_event_exclusions_precede_repeated_cell_means_and_variance_pool(manual: bool) -> None:
    cells = [
        ("a", "u", 1, 4), ("a", "u", 3, 3), ("b", "u", 0, 3),
        ("a", "v", 2, 3), ("b", "v", 0, 4),
        ("a", "u", 400, 2), ("b", "v", -800, None),
        ("c", "v", 5, 3),
    ]
    rows = []
    for i, (condition, run, value, count) in enumerate(cells):
        variance = 25 if count is None or count < 3 else 7 if condition == "c" else 1
        rows.append(_raw_manual_pattern_row(
            condition, run, [value, 0], event_count=count, index=i, noise_values=[variance, 1],
        ))
    sweeps = [{"min_events": 2}, {"min_events_per_condition": "3", "min_observations": 2}]
    for prefilter in (False, True):
        prepared = prepare_mvpa_pattern_row_groups(rows, threshold_sweeps=sweeps if prefilter else ())
        result = compute_mvpa_distances_from_prepared_groups(
            prepared.groups, engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1 if manual else "native_reference",
            threshold_sweeps=sweeps, preparation_qc_rows=prepared.qc_rows, condition_pairs=[("a", "b")],
            noise_normalization_method="diagonal",
        )
        assert not result.errors
        distance, = result.distances
        assert distance.distance == (1 if manual else 2)
        assert distance.observation_count == distance.context["observation_count"] == 5
        assert distance.context["observation_counts"] == {"a": 3, "b": 2}
        assert distance.context["cv_labels"] == ("u", "v")
        assert tuple(distance.context["pattern_ids"]) == tuple(f"raw-{i}" for i in range(5))
        if manual:
            assert distance.context["sigma_pooling_source_runs"] == ["u", "v"]
        else:
            pool_ids = _provenance(result)["noise_pool_pattern_ids_by_group"]
            assert pool_ids[distance.group_id] == tuple(f"raw-{i}" for i in (0, 1, 2, 3, 4, 7))
            assert distance.context["noise_pool_observation_count"] == 6
        assert [qc.pattern_id for qc in result.qc_rows if qc.code == "threshold_failure"] == [
            "raw-5", "raw-6", "raw-6"
        ]
        assert all(qc.status == "warning" for qc in result.qc_rows)
        assert {qc.group_id for qc in result.qc_rows} == {distance.group_id}
        assert {qc.source for qc in result.qc_rows} == {"row_preparation" if prefilter else "prepared_distances"}
        json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("manual", [True, False])
def test_min_observations_uses_only_matched_rows_for_each_pair(manual: bool) -> None:
    rows = [
        _diagonal_row(condition, run, [1, 0], index=i, noise_values=[1, 1])
        for i, (condition, run) in enumerate([
            ("a", "u"), ("b", "u"), ("a", "v"), ("b", "v"), ("a", "w"), ("b", "x"),
        ])
    ]
    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, voxel_index_hash="hash-a")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1 if manual else "native_reference",
        require_balanced_condition_cv=False, threshold_sweeps=[{"min_observations": 3}],
        noise_normalization_method="diagonal",
    )
    assert not result.distances
    assert result.errors
    failure, = [row for row in result.qc_rows if row.code == "threshold_failure"]
    assert failure.context["observed_value"] == 2


def test_unrequested_disjoint_pair_does_not_block_selected_native_distances() -> None:
    rows = [
        _row(condition, run, [int(condition == "b")], index=i)
        for i, (condition, run) in enumerate([
            ("a", "u"), ("b", "u"), ("a", "v"), ("b", "v"),
            ("c", "w"), ("b", "w"), ("c", "x"), ("b", "x"),
        ])
    ]
    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows)], require_balanced_condition_cv=False, condition_pairs=[("b", "c"), ("a", "b")],
    )
    assert not result.errors
    assert [row.distance for row in result.distances] == [1, 1]
    assert [row.context["cv_labels"] for row in result.distances] == [("u", "v"), ("w", "x")]
    assert [row.context["excluded_cv_labels"] for row in result.distances] == [("w", "x"), ("u", "v")]


def test_zero_event_minimum_still_requires_known_counts_and_equivalent_aliases_are_allowed() -> None:
    rows = [
        _raw_manual_pattern_row(condition, run, [1, 0], event_count=0, index=i)
        for i, (condition, run) in enumerate([("a", "u"), ("b", "u"), ("a", "v"), ("b", "v")])
    ]
    rows.append(_raw_manual_pattern_row("a", "v", [20, 0], event_count=None, index=4))
    prepared = prepare_mvpa_pattern_row_groups(rows)
    result = compute_mvpa_distances_from_prepared_groups(
        prepared.groups,
        threshold_sweeps=[{"id": "t", "name": "t", "min_events": 0, "min_events_per_condition": "0"}],
        condition_pairs=[{"id": "p", "name": "p", "left": "a", "condition_a": "a", "right": "b"}],
    )
    assert not result.errors
    assert result.distances[0].distance == 0
    assert result.distances[0].observation_count == 4
    assert result.qc_rows[0].context["failure_reason"] == "event_count_metadata_missing"


def _event_rows() -> list[dict[str, object]]:
    return [
        _raw_manual_pattern_row(condition, run, [value, 0], event_count=count, index=i)
        for i, (condition, run, value, count) in enumerate([
            ("a", "u", 1, 4), ("b", "u", 0, 4), ("a", "v", 1, 4), ("b", "v", 0, 4),
            ("a", "u", 101, 1), ("b", "u", 0, 1),
        ])
    ]


@pytest.mark.parametrize("manual", [True, False])
def test_conflicting_event_exclusions_require_original_rows(manual: bool) -> None:
    original = prepare_mvpa_pattern_row_groups(_event_rows())
    prior = prepare_mvpa_pattern_row_groups(_event_rows(), threshold_sweeps=[{"id": "t", "min_events": 3}])
    for groups in (original.groups, prior.groups):
        result = compute_mvpa_distances_from_prepared_groups(
            groups, preparation_qc_rows=prior.qc_rows,
            threshold_sweeps=[{"id": "renamed", "min_events": 1}],
            engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1 if manual else "native_reference",
            noise_normalization_method="diagonal",
        )
        assert not result.distances
        assert any("original rows" in error for error in result.errors)
    stale = compute_mvpa_distances_from_prepared_groups(original.groups, preparation_qc_rows=prior.qc_rows)
    assert not stale.distances
    assert stale.errors


@pytest.mark.parametrize("sweeps", [None, [{"min_events": 2}], [{"min_events": 3}], [{"min_events": 1}, {"min_events": 4}]])
def test_prior_exclusions_allow_curated_input_and_compatible_effective_minima(sweeps) -> None:
    prior = prepare_mvpa_pattern_row_groups(_event_rows(), threshold_sweeps=[{"min_events": 3}])
    result = compute_mvpa_distances_from_prepared_groups(
        prior.groups, threshold_sweeps=sweeps, preparation_qc_rows=prior.qc_rows,
    )
    assert result.errors == ()
    assert result.distances[0].distance == 1


def test_empty_after_event_exclusion_is_scoped_to_the_affected_group() -> None:
    sweeps = [{"min_events": 3}]
    failed = prepare_mvpa_pattern_row_groups(_event_rows()[4:], threshold_sweeps=sweeps)
    empty = compute_mvpa_distances_from_prepared_groups(
        failed.groups, threshold_sweeps=sweeps, preparation_qc_rows=failed.qc_rows,
    )
    assert empty.errors and not empty.distances
    other = prepare_mvpa_pattern_row_groups([dict(row, subject_id="sub-02") for row in _event_rows()])
    mixed = compute_mvpa_distances_from_prepared_groups(other.groups, preparation_qc_rows=failed.qc_rows)
    assert "empty_prepared_group" in _codes(mixed)
    assert mixed.distances[0].distance == 51


def test_manual_balance_can_be_required_explicitly() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_four_condition_manual_group(missing_condition_d_in_run3=True)],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1, noise_normalization_method="diagonal",
        require_balanced_condition_cv=True,
    )
    assert not result.distances
    assert "unbalanced_condition_cv_presence" in _codes(result)


@pytest.mark.parametrize("options", [
    {"minimum_cv_units": 2.0}, {"require_balanced_condition_cv": 1},
    {"require_balanced_condition_cv": "false"}, {"engine_name": "rsatoolbox", "require_balanced_condition_cv": False},
    {"condition_pairs": [{"id": False, "left": "a", "right": "b"}]},
    {"condition_pairs": [{"name": "p", "id": "q", "left": "a", "right": "b"}]},
    {"condition_pairs": [{"left": "a", "condition_a": "c", "right": "b"}]},
    {"condition_pairs": [{"id": "p", "left": "a", "right": "b"}, {"id": "p", "left": "a", "right": "c"}]},
    {"condition_pairs": [{"a", "b"}]},
])
def test_ambiguous_pair_and_balance_options_raise(options) -> None:
    with pytest.raises(ValueError):
        compute_mvpa_distances_from_prepared_groups([], **options)


def test_manual_sensitivity_threshold_exclusion_can_warn_when_distance_is_computed() -> None:
    threshold_sweeps = [{"id": "sensitivity", "min_events": 3}]
    prepared = prepare_mvpa_pattern_row_groups(
        [
            _raw_manual_pattern_row("a", "run-1", [1.0, -1.0], event_count=3, index=1),
            _raw_manual_pattern_row("b", "run-1", [0.0, 0.0], event_count=3, index=2),
            _raw_manual_pattern_row("a", "run-2", [1.0, -1.0], event_count=3, index=3),
            _raw_manual_pattern_row("b", "run-2", [0.0, 0.0], event_count=3, index=4),
            _raw_manual_pattern_row("a", "run-3", [5.0, -5.0], event_count=3, index=5),
            _raw_manual_pattern_row("b", "run-3", [0.0, 0.0], event_count=2, index=6),
        ],
        threshold_sweeps=threshold_sweeps,
    )

    result = compute_mvpa_distances_from_prepared_groups(
        prepared.groups,
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        threshold_sweeps=threshold_sweeps,
        preparation_qc_rows=prepared.qc_rows,
    )

    assert prepared.errors == ()
    assert result.errors == ()
    assert len(result.distances) == 1
    assert result.distances[0].cv_unit_count == 2
    assert result.distances[0].distance == pytest.approx(1.0)
    statuses_by_code = {row.code: row.status for row in result.qc_rows}
    assert statuses_by_code["threshold_failure"] == "warning"
    assert statuses_by_code["manual_pair_missing_condition_in_run"] == "warning"


def test_manual_missing_condition_can_warn_when_distance_is_computed() -> None:
    rows = [
        _diagonal_row("a", "run-1", [1.0, -1.0], index=1, noise_values=[1.0, 1.0]),
        _diagonal_row("b", "run-1", [0.0, 0.0], index=2, noise_values=[1.0, 1.0]),
        _diagonal_row("a", "run-2", [1.0, -1.0], index=3, noise_values=[1.0, 1.0]),
        _diagonal_row("b", "run-2", [0.0, 0.0], index=4, noise_values=[1.0, 1.0]),
        _diagonal_row("a", "run-3", [3.0, -3.0], index=5, noise_values=[1.0, 1.0]),
    ]

    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, condition_ids=("a", "b"), voxel_index_hash="hash-a")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.errors == ()
    assert len(result.distances) == 1
    assert result.distances[0].cv_unit_count == 2
    assert any(
        row.code == "manual_pair_missing_condition_in_run" and row.status == "warning"
        for row in result.qc_rows
    )


def test_manual_sensitivity_threshold_exclusion_remains_error_when_too_few_cv_units_remain() -> None:
    threshold_sweeps = [{"id": "sensitivity", "min_events": 3}]
    prepared = prepare_mvpa_pattern_row_groups(
        [
            _raw_manual_pattern_row("a", "run-1", [1.0, -1.0], event_count=3, index=1),
            _raw_manual_pattern_row("b", "run-1", [0.0, 0.0], event_count=3, index=2),
            _raw_manual_pattern_row("a", "run-2", [1.0, -1.0], event_count=3, index=3),
            _raw_manual_pattern_row("b", "run-2", [0.0, 0.0], event_count=2, index=4),
        ],
        threshold_sweeps=threshold_sweeps,
    )

    result = compute_mvpa_distances_from_prepared_groups(
        prepared.groups,
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        threshold_sweeps=threshold_sweeps,
        preparation_qc_rows=prepared.qc_rows,
    )

    assert result.distances == ()
    assert result.errors
    assert "insufficient_valid_runs" in _codes(result)
    assert any(row.code == "insufficient_valid_runs" and row.status == "failed" for row in result.qc_rows)


@pytest.mark.parametrize("values", ["123", b"123", {1, 2, 3}, {1: 1, 2: 2, 3: 3}])
def test_prepared_noise_requires_ordered_vector(values) -> None:
    with pytest.raises(ValueError, match="noise_values"):
        replace(_valid_diagonal_group().rows[0], noise_values=values)


@pytest.mark.parametrize("engine", ["native_reference", ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1])
@pytest.mark.parametrize("changes", [
    {"noise_status": "failed"}, {"noise_status": " ok"}, {"noise_status": []},
    {"noise_usable": False}, {"noise_usable": None}, {"noise_usable": 1},
    {"noise_voxel_index_hash": "hash-a "}, {"noise_voxel_index_hash": None},
    {"noise_feature_count": 2.0}, {"noise_feature_count": None},
    {"noise_values": ()}, {"noise_values": (1,)}, {"noise_values": (True, 1)},
    {"noise_values": (10**500, 1)}, {"noise_values": ("1e-500", 1)},
    {"noise_values": (float("inf"), 1)}, {"noise_values": (1+0j, 1)},
])
def test_bad_repeat_cannot_borrow_another_rows_noise(engine, changes) -> None:
    group = _four_condition_manual_group()
    extra = replace(group.rows[0], pattern_id="extra", source_row_index=90, **changes)
    result = compute_mvpa_distances_from_prepared_groups(
        [replace(group, rows=(*group.rows, extra))], engine_name=engine,
        noise_normalization_method="diagonal", condition_pairs=[{"left": "a", "right": "b"}],
    )
    assert not result.distances
    assert any(qc.pattern_id == "extra" and qc.status == "failed" for qc in result.qc_rows)
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("engine", ["native_reference", ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1])
def test_prepared_noise_qc_summarizes_repeated_feature_failures(engine) -> None:
    rows = [
        _diagonal_row(c, run, [0] * 2048, index=i, noise_values=[0, float("nan")] * 1024)
        for i, (c, run) in enumerate([("a", "u"), ("b", "u"), ("a", "v"), ("b", "v")])
    ]
    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, voxel_index_hash="hash-a")], engine_name=engine, noise_normalization_method="diagonal",
    )
    assert not result.distances
    assert len(result.qc_rows) == 8
    for code, first in (("nonpositive_value", 0), ("nonfinite_value", 1)):
        failures = [qc for qc in result.qc_rows if qc.code.endswith(code)]
        assert len(failures) == 4
        assert all(qc.context["feature_index"] == first for qc in failures)
        assert all(qc.context["affected_feature_count"] == 1024 for qc in failures)


@pytest.mark.parametrize("status", [None, "ok", "warning", "usable", "OK", "Warning", "USABLE"])
def test_compatible_prepared_noise_declarations(status) -> None:
    rows = _event_rows()
    rows[0].update(
        noise_values=["1.0", "1"], noise_status=status, noise_feature_count="2", noise_value_kind="VaRiAnCe",
        voxel_order="c_flat_index", noise_voxel_order="c_flat_index",
        feature_space_id="space", noise_feature_space_id="space", roi_definition_id="roi", noise_roi_definition_id="roi",
    )
    group, = prepare_mvpa_pattern_row_groups(rows).groups
    group = replace(group, rows=[group.rows[0], replace(group.rows[1], noise_values=("1", "1")), *group.rows[2:]])
    result = compute_mvpa_distances_from_prepared_groups(
        [group], engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1, noise_normalization_method="diagonal",
    )
    assert len(result.distances) == 1
    assert not result.errors


@pytest.mark.parametrize("changes", [
    {"noise_feature_count": 2.0}, {"noise_voxel_index_hash": " hash-a"},
    {"noise_status": True}, {"noise_status": "ok "}, {"noise_usable": "true"},
])
def test_malformed_raw_noise_remains_invalid_for_diagonal_only(changes) -> None:
    rows = _event_rows()
    rows[0].update(changes)
    groups = prepare_mvpa_pattern_row_groups(rows).groups
    assert compute_mvpa_distances_from_prepared_groups(groups).distances[0].observation_count == 6
    result = compute_mvpa_distances_from_prepared_groups(groups, noise_normalization_method="diagonal")
    assert not result.distances
    assert result.errors


@pytest.mark.parametrize("changes", [
    {"noise_value_kind": "standard_deviation"}, {"noise_value_kind": " variance"}, {"noise_value_kind": 1},
    {"noise_voxel_order": "other"}, {"noise_voxel_order": []},
    {"noise_feature_space_id": "other"}, {"noise_feature_space_id": 1}, {"noise_feature_space_id": "space "},
    {"noise_roi_definition_id": "other"}, {"noise_roi_definition_id": False},
    {"noise_feature_space_id": "space", "feature_space_id": None},
    {"noise_roi_definition_id": "roi", "roi_definition_id": None},
    {"noise_voxel_order": "c_flat_index", "voxel_order": None},
])
def test_raw_noise_declarations_must_describe_matching_variances(changes) -> None:
    rows = _event_rows()
    rows[0].update(feature_space_id="space", roi_definition_id="roi")
    rows[0].update(changes)
    prepared = prepare_mvpa_pattern_row_groups(rows)
    assert not prepared.errors and prepared.warnings
    identity = compute_mvpa_distances_from_prepared_groups(prepared.groups)
    assert identity.distances[0].observation_count == 6
    for engine in ("native_reference", ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1):
        result = compute_mvpa_distances_from_prepared_groups(
            prepared.groups, engine_name=engine, noise_normalization_method="diagonal",
        )
        assert not result.distances and result.errors


@pytest.mark.parametrize("column", ["feature_space_id", "roi_definition_id"])
def test_feature_identity_is_checked_on_raw_and_prepared_groups(column) -> None:
    rows = _event_rows()
    rows[0][column] = "first"
    group, = prepare_mvpa_pattern_row_groups(rows).groups
    assert getattr(group.rows[0], column) == "first"
    assert getattr(group.rows[1], column) is None
    rows[1][column] = "second"
    raw = prepare_mvpa_pattern_row_groups(rows)
    assert not raw.groups
    assert f"{column}_mismatch" in _codes(raw)
    other = replace(group.rows[1], **{column: "second"})
    for method in ("identity", "diagonal"):
        result = compute_mvpa_distances_from_prepared_groups(
            [replace(group, rows=(group.rows[0], other, *group.rows[2:]))], noise_normalization_method=method,
        )
        assert not result.distances and f"{column}_mismatch" in _codes(result)


@pytest.mark.parametrize("column", ["feature_space_id", "roi_definition_id"])
def test_feature_identity_matches_the_group_key(column) -> None:
    group = _valid_diagonal_group()
    key = {**group.group_key, column: "first"}
    rows = [replace(row, group_key=key, **{column: "other"}) for row in group.rows]
    result = compute_mvpa_distances_from_prepared_groups([
        replace(group, rows=rows, group_key=key, group_by=tuple(key)),
    ])
    assert not result.distances
    assert f"{column}_mismatch" in _codes(result)


@pytest.mark.parametrize("usable,status,variance", [
    (False, None, 0), (True, "ok", 0), (False, "failed", 0), (False, "nonpositive_noise_values", 1),
    (None, "nonpositive_noise_values", 0), (False, "nonpositive_noise_values", float("inf")),
    (False, "nonpositive_noise_values", "1e-500"),
])
def test_prepared_feature_dropping_requires_specific_evidence(usable, status, variance) -> None:
    rows = [
        _diagonal_row(c, run, [1, 0, 2], index=i, noise_values=[1, variance, 1])
        for i, (c, run) in enumerate([("a", "u"), ("b", "u"), ("a", "v"), ("b", "v")])
    ]
    result = compute_mvpa_distances_from_prepared_groups(
        [_group([replace(row, noise_usable=usable, noise_status=status) for row in rows], voxel_index_hash="hash-a")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1, noise_normalization_method="diagonal",
        noise_nonpositive_policy="drop_features", min_retained_features=2,
    )
    assert not result.distances
    assert result.errors


def test_prepared_manual_drop_features_with_producer_evidence() -> None:
    rows = [
        _raw_manual_pattern_row(c, run, [int(c == "a"), 0, 0], event_count=2, index=i, noise_values=(1, 1, 1))
        for i, (c, run) in enumerate([("a", "u"), ("b", "u"), ("a", "v"), ("b", "v")])
    ]
    for row in rows[:2]:
        row.update(noise_values=(1, -1, 1), noise_usable=False, noise_status="nonpositive_noise_values")
    groups = prepare_mvpa_pattern_row_groups(rows).groups
    result = compute_mvpa_distances_from_prepared_groups(
        groups, engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1, noise_normalization_method="diagonal",
        noise_nonpositive_policy="drop_features", min_retained_features=2,
    )
    distance, = result.distances
    assert not result.errors
    assert distance.feature_count == 2
    assert distance.distance == pytest.approx(0.25)
    assert distance.context["dropped_noise_feature_count"] == 1


def test_unselected_noise_is_in_the_native_pool_only() -> None:
    group = _four_condition_manual_group(d_run2_noise_voxel_hash="wrong")
    options = dict(noise_normalization_method="diagonal", condition_pairs=[{"left": "a", "right": "b"}])
    manual = compute_mvpa_distances_from_prepared_groups(
        [group], engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1, **options,
    )
    native = compute_mvpa_distances_from_prepared_groups([group], **options)
    assert len(manual.distances) == 1
    assert not manual.errors
    assert not native.distances
    assert "diagonal_noise_voxel_hash_mismatch" in _codes(native)


@pytest.mark.parametrize("scope", ["both", "unmatched", "unselected", "filtered"])
def test_manual_shared_noise_across_disjoint_requested_pairs(scope) -> None:
    group = _four_condition_manual_group(missing_condition_d_in_run3=scope == "unmatched")
    rows = [
        replace(row, noise_values=(2, 1), event_count=1)
        if row.condition_id in ("c", "d") and row.cv_label == "run-3" else replace(row, event_count=5)
        for row in group.rows
    ]
    pairs = [{"left": "a", "right": "b"}, {"left": "c", "right": "d"}]
    result = compute_mvpa_distances_from_prepared_groups(
        [replace(group, rows=rows)], condition_pairs=pairs[:1] if scope == "unselected" else pairs,
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1, noise_normalization_method="diagonal",
        threshold_sweeps=[{"min_events": 2}] if scope == "filtered" else None,
    )
    if scope == "both":
        assert not result.distances
        assert "manual_diagonal_noise_mismatch_within_run" in _codes(result)
    else:
        assert not result.errors
        assert len(result.distances) == (1 if scope == "unselected" else 2)


def test_noise_settings_and_variances_reject_lossy_scalars() -> None:
    for key, value in [
        ("min_retained_features", 2.0), ("min_retained_features", math.inf),
        ("warn_dropped_feature_fraction", "1e-500"), ("warn_dropped_feature_fraction", 10**500),
    ]:
        with pytest.raises(ValueError, match=key):
            compute_mvpa_distances_from_prepared_groups([], **{key: value})


def test_noise_rejects_boolean_and_complex_numpy_scalars() -> None:
    np = pytest.importorskip("numpy")
    for value in (np.bool_(True), np.complex128(1)):
        for key in ("min_retained_features", "warn_dropped_feature_fraction"):
            with pytest.raises(ValueError, match=key):
                compute_mvpa_distances_from_prepared_groups([], **{key: value})
        group = _diagonal_group_with_first_row(noise_values=(value, 1))
        result = compute_mvpa_distances_from_prepared_groups([group], noise_normalization_method="diagonal")
        assert not result.distances
        assert "diagonal_noise_nonfinite_value" in _codes(result)


def test_manual_diagonal_strict_policy_preserves_nonpositive_noise_failure() -> None:
    rows = [
        _diagonal_row("a", "run-1", [1.0, 5.0], index=1, noise_values=[1.0, 0.0]),
        _diagonal_row("b", "run-1", [0.0, 0.0], index=2, noise_values=[1.0, 0.0]),
        _diagonal_row("a", "run-2", [3.0, 7.0], index=3, noise_values=[1.0, 4.0]),
        _diagonal_row("b", "run-2", [0.0, 0.0], index=4, noise_values=[1.0, 4.0]),
    ]

    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, condition_ids=("a", "b"), voxel_index_hash="hash-a")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.distances == ()
    assert "manual_diagonal_noise_nonpositive_value" in _codes(result)


def test_manual_diagonal_drop_features_policy_filters_invalid_noise_features() -> None:
    rows = [
        _diagonal_row("a", "run-1", [2.0, 4.0, 6.0], index=1, noise_values=[1.0, 0.0, 4.0], noise_usable=False),
        _diagonal_row("b", "run-1", [1.0, 1.0, 1.0], index=2, noise_values=[1.0, 0.0, 4.0], noise_usable=False),
        _diagonal_row("a", "run-2", [4.0, 6.0, 8.0], index=3, noise_values=[1.0, 9.0, 4.0]),
        _diagonal_row("b", "run-2", [1.0, 1.0, 1.0], index=4, noise_values=[1.0, 9.0, 4.0]),
    ]

    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, condition_ids=("a", "b"), voxel_index_hash="hash-a")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        noise_nonpositive_policy="drop_features",
        min_retained_features=2,
    )

    assert result.errors == ()
    distance = result.distances[0]
    assert distance.distance == pytest.approx(0.1875)
    assert distance.feature_count == 2
    assert distance.context["noise_nonpositive_policy"] == "drop_features"
    assert distance.context["original_feature_count"] == 3
    assert distance.context["retained_feature_count"] == 2
    assert distance.context["dropped_noise_feature_count"] == 1
    assert distance.context["dropped_feature_fraction"] == pytest.approx(1.0 / 3.0)
    assert any(
        row.code == "manual_diagonal_noise_feature_filter_warning" and row.status == "warning"
        for row in result.qc_rows
    )
    provenance = _provenance(result)
    assert provenance["noise_nonpositive_policy"] == "drop_features"
    assert provenance["min_retained_features"] == 2


def test_manual_diagonal_drop_features_policy_fails_when_too_few_features_remain() -> None:
    rows = [
        _diagonal_row("a", "run-1", [2.0, 4.0, 6.0], index=1, noise_values=[1.0, 0.0, 0.0], noise_usable=False),
        _diagonal_row("b", "run-1", [1.0, 1.0, 1.0], index=2, noise_values=[1.0, 0.0, 0.0], noise_usable=False),
        _diagonal_row("a", "run-2", [4.0, 6.0, 8.0], index=3, noise_values=[1.0, 9.0, 4.0]),
        _diagonal_row("b", "run-2", [1.0, 1.0, 1.0], index=4, noise_values=[1.0, 9.0, 4.0]),
    ]

    result = compute_mvpa_distances_from_prepared_groups(
        [_group(rows, condition_ids=("a", "b"), voxel_index_hash="hash-a")],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        noise_nonpositive_policy="drop_features",
        min_retained_features=2,
    )

    assert result.distances == ()
    assert "insufficient_valid_voxels" in _codes(result)
    qc_context = next(row.context for row in result.qc_rows if row.code == "insufficient_valid_voxels")
    assert qc_context["retained_feature_count"] == 1
    assert qc_context["dropped_noise_feature_count"] == 2


def test_identity_mode_ignores_prepared_noise_values() -> None:
    group = _group(
        [
            _row("a", "fold-1", [1.0, 0.0], index=1, noise_values=[0.0, "bad"], noise_usable=False),
            _row("b", "fold-1", [0.0, 0.0], index=2, noise_values=[0.0, "bad"], noise_usable=False),
            _row("a", "fold-2", [-2.0, 0.0], index=3, noise_values=[0.0, "bad"], noise_usable=False),
            _row("b", "fold-2", [0.0, 0.0], index=4, noise_values=[0.0, "bad"], noise_usable=False),
        ],
        condition_ids=("a", "b"),
    )

    result = compute_mvpa_distances_from_prepared_groups([group])

    assert result.errors == ()
    assert result.qc_rows == ()
    assert result.distances[0].distance == pytest.approx(-2.0)
    assert result.distances[0].normalization_method == NOISE_NORMALIZATION_IDENTITY
    provenance = _provenance(result)
    assert provenance["diagonal_noise_groups_attempted"] == 0


def test_missing_diagonal_noise_fails_group_without_distance() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_negative_group()],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.distances == ()
    assert _codes(result) == {"diagonal_noise_missing"}
    assert result.errors
    provenance = _provenance(result)
    assert provenance["diagonal_noise_groups_attempted"] == 1
    assert provenance["diagonal_noise_groups_succeeded"] == 0
    assert provenance["diagonal_noise_groups_failed"] == 1


def test_partial_missing_diagonal_noise_fails_whole_group_without_partial_distance() -> None:
    rows = [
        _diagonal_row("a", "fold-1", [2.0, 4.0], index=1, noise_values=[1.0, 4.0]),
        _diagonal_row("b", "fold-1", [0.0, 0.0], index=2, noise_values=[3.0, 4.0]),
        _diagonal_row("a", "fold-2", [6.0, 8.0], index=3, noise_values=[2.0, 2.0]),
        _row("b", "fold-2", [0.0, 0.0], index=4, voxel_index_hash="hash-a"),
    ]
    group = _group(rows, condition_ids=("a", "b"), voxel_index_hash="hash-a")

    result = compute_mvpa_distances_from_prepared_groups(
        [group],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.distances == ()
    assert {"diagonal_noise_partial_availability", "diagonal_noise_missing"} <= _codes(result)
    assert {qc.source_row_index for qc in result.qc_rows if qc.code == "diagonal_noise_missing"} == {4}


@pytest.mark.parametrize("bad_noise", ["bad", math.nan, math.inf, -math.inf, True])
def test_nonfinite_or_nonnumeric_diagonal_noise_is_rejected(bad_noise: object) -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_diagonal_group_with_first_row(noise_values=[bad_noise, 4.0])],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.distances == ()
    assert "diagonal_noise_nonfinite_value" in _codes(result)


@pytest.mark.parametrize("bad_noise", [0.0, -1.0])
def test_zero_or_negative_diagonal_noise_is_rejected(bad_noise: float) -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_diagonal_group_with_first_row(noise_values=[bad_noise, 4.0])],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.distances == ()
    assert "diagonal_noise_nonpositive_value" in _codes(result)


@pytest.mark.parametrize(
    "noise_values,noise_feature_count",
    [
        ([1.0], 1),
        ([1.0, 4.0], 3),
    ],
)
def test_diagonal_noise_feature_count_mismatch_is_rejected(
    noise_values: list[object],
    noise_feature_count: int,
) -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_diagonal_group_with_first_row(noise_values=noise_values, noise_feature_count=noise_feature_count)],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.distances == ()
    assert "diagonal_noise_feature_count_mismatch" in _codes(result)


@pytest.mark.parametrize(
    "row_hash,noise_hash,group_hash",
    [
        ("hash-a", "hash-a", None),
        (None, "hash-a", "hash-a"),
        ("hash-a", None, "hash-a"),
        ("hash-b", "hash-a", "hash-a"),
        ("hash-a", "hash-b", "hash-a"),
    ],
)
def test_diagonal_noise_voxel_hash_mismatch_or_missing_hash_is_rejected(
    row_hash: str | None,
    noise_hash: str | None,
    group_hash: str | None,
) -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [
            _diagonal_group_with_first_row(
                voxel_index_hash=row_hash,
                noise_voxel_index_hash=noise_hash,
                group_voxel_index_hash=group_hash,
            )
        ],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.distances == ()
    assert "diagonal_noise_voxel_hash_mismatch" in _codes(result)


def test_negative_diagonal_crossnobis_remains_valid() -> None:
    rows = [
        _diagonal_row("a", "fold-1", [1.0, 0.0], index=1, noise_values=[2.0, 1.0]),
        _diagonal_row("b", "fold-1", [0.0, 0.0], index=2, noise_values=[2.0, 1.0]),
        _diagonal_row("a", "fold-2", [-2.0, 0.0], index=3, noise_values=[2.0, 1.0]),
        _diagonal_row("b", "fold-2", [0.0, 0.0], index=4, noise_values=[2.0, 1.0]),
    ]
    group = _group(rows, condition_ids=("a", "b"), voxel_index_hash="hash-a")

    result = compute_mvpa_distances_from_prepared_groups(
        [group],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    assert result.errors == ()
    assert result.distances[0].distance == pytest.approx(-1.0)
    assert result.distances[0].normalization_method == NOISE_NORMALIZATION_DIAGONAL


@pytest.mark.parametrize(
    "changes",
    [
        {"group_key": {"subject_id": "other"}}, {"cv_unit": "session"},
        {"pattern_id": "p2"}, {"pattern_id": " p1"}, {"source_row_index": 2},
        {"source_row_index": True}, {"cv_label": "fold-2 "}, {"condition_id": "a "},
        {"feature_count": 2.0}, {"feature_count": 3}, {"event_count": False},
        {"voxel_index_hash": "other"}, {"voxel_order": "other"},
        {"mean_centering_applied": False}, {"mean_centering_scope": "other"},
        {"feature_values": [True, 1.0]}, {"feature_values": [1.0, "1e-500"]},
        {"feature_values": [math.inf, 1.0]}, {"feature_values": [1.0]},
        {"group_key": {"subject_id": ["sub-01"]}}, {"source_row_index": -1},
    ],
)
def test_prepared_row_identity_checked_before_manual_estimation(changes) -> None:
    group = _valid_diagonal_group()
    rows = [
        replace(row, voxel_order="flat", noise_values=(1, 1), mean_centering_applied=True, mean_centering_scope="roi")
        for row in group.rows
    ]
    rows[0] = replace(rows[0], **changes)

    result = compute_mvpa_distances_from_prepared_groups(
        [replace(group, rows=rows)],
        engine_name=ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        noise_normalization_method="diagonal",
    )

    assert not result.distances
    assert result.errors
    assert result.qc_rows[0].level == "group"


@pytest.mark.parametrize(
    "changes",
    [
        {"condition_ids": ()}, {"cv_labels": ()}, {"group_id": " g1"}, {"group_by": ()}, {"group_by": ("subject_id", "subject_id")},
        {"group_key": {"subject_id": "other"}}, {"cv_unit": "session"},
        {"cv_labels": ("fold-1",)}, {"cv_labels": ("fold-1", "fold-2", "fold-1")},
        {"condition_ids": (" a", "b")}, {"condition_ids": ("a", "b", "c")},
        {"condition_ids": ("b",)}, {"feature_count": 2.0}, {"voxel_index_hash": "other"},
        {"group_key": {"subject_id": math.nan}}, {"cv_unit": None}, {"voxel_order": "flat "},
    ],
)
def test_prepared_group_metadata_checked_before_pair_selection(changes) -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [replace(_valid_diagonal_group(), **changes)], condition_pairs=[("a", "b")]
    )
    assert result.errors
    assert not result.distances
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("column", ["cv_label", "condition_id"])
def test_ambiguous_text_labels_fail_before_estimation(column: str) -> None:
    class Unit(str, Enum):
        ONE = "1"
        TWO = "2"

    rows = [
        replace(row, **{column: Unit.ONE if getattr(row, column) in {"fold-1", "a"} else Unit.TWO})
        for row in _valid_identity_group().rows
    ]

    result = compute_mvpa_distances_from_prepared_groups([_group(rows)])
    assert not result.distances
    assert result.errors


def test_ambiguous_group_column_fails_even_with_matching_plain_row_keys() -> None:
    class Column(str, Enum):
        SUBJECT = "subject_id"

    group = replace(_valid_identity_group(), group_by=(Column.SUBJECT,))
    result = compute_mvpa_distances_from_prepared_groups([group])
    assert not result.distances
    assert result.errors


def test_numpy_text_labels_remain_valid() -> None:
    np = pytest.importorskip("numpy")
    rows = [
        {"run_id": np.str_(run), "condition_id": np.str_(condition), "feature_values": [value]}
        for run in ("1", "2")
        for condition, value in (("a", 1), ("b", 0))
    ]
    prepared = prepare_mvpa_pattern_row_groups(rows)
    result = compute_mvpa_distances_from_prepared_groups(prepared.groups)
    assert not prepared.errors and not result.errors
    assert result.distances[0].distance == pytest.approx(1)
    assert result.distances[0].context["cv_labels"] == ("1", "2")


def test_empty_grouping_and_explicit_orders_preserve_distinct_repeated_observations() -> None:
    group = _valid_identity_group()
    rows = [replace(row, group_key={}) for row in group.rows]
    rows.append(replace(rows[0], source_row_index=0, pattern_id="repeat", feature_values=("3", "4")))
    rows[0] = replace(rows[0], voxel_index_hash="hash-a", mean_centering_applied=False)
    group = replace(
        group, group_id="custom", group_key={}, group_by=(), rows=rows,
        condition_ids=("b", "a"), cv_labels=("fold-2", "fold-1"),
    )

    result = compute_mvpa_distances_from_prepared_groups([group])

    assert result.errors == ()
    distance, = result.distances
    assert (distance.condition_id_a, distance.condition_id_b) == ("b", "a")
    assert distance.distance == pytest.approx(2 * 3 + 3 * 4)
    assert distance.observation_count == 5


@pytest.mark.parametrize("same_key", [True, False])
def test_conflicting_group_id_or_key_blocks_both_groups(same_key: bool) -> None:
    group = _valid_identity_group()
    key = {"subject_id": "sub-02"}
    other = replace(group, group_id="alternate") if same_key else replace(
        group, group_key=key, rows=[replace(row, group_key=key) for row in group.rows]
    )
    result = compute_mvpa_distances_from_prepared_groups([group, other])

    assert not result.distances
    assert result.errors
    assert _codes(result) == {"duplicate_group_key" if same_key else "duplicate_group_id"}


def test_multiple_groups_are_returned_in_deterministic_group_order() -> None:
    group_two = _group(
        [
            _row("a", "fold-1", [1.0], index=1, group_key={"subject_id": "sub-02"}),
            _row("b", "fold-1", [0.0], index=2, group_key={"subject_id": "sub-02"}),
            _row("a", "fold-2", [3.0], index=3, group_key={"subject_id": "sub-02"}),
            _row("b", "fold-2", [0.0], index=4, group_key={"subject_id": "sub-02"}),
        ],
        group_id="g2",
        group_key={"subject_id": "sub-02"},
        condition_ids=("a", "b"),
    )
    group_one = _group(
        [
            _row("a", "fold-1", [2.0], index=5, group_key={"subject_id": "sub-01"}),
            _row("b", "fold-1", [0.0], index=6, group_key={"subject_id": "sub-01"}),
            _row("a", "fold-2", [4.0], index=7, group_key={"subject_id": "sub-01"}),
            _row("b", "fold-2", [0.0], index=8, group_key={"subject_id": "sub-01"}),
        ],
        group_id="g1",
        group_key={"subject_id": "sub-01"},
        condition_ids=("a", "b"),
    )

    result = compute_mvpa_distances_from_prepared_groups([group_two, group_one])

    assert [row.group_id for row in result.distances] == ["g1", "g2"]
    assert [row.distance for row in result.distances] == [pytest.approx(8.0), pytest.approx(3.0)]


def test_missing_condition_per_cv_unit_returns_group_qc_instead_of_distance() -> None:
    group = _group(
        [
            _row("a", "fold-1", [1.0], index=1),
            _row("b", "fold-1", [0.0], index=2),
            _row("a", "fold-2", [2.0], index=3),
        ],
        condition_ids=("a", "b"),
    )

    result = compute_mvpa_distances_from_prepared_groups([group])

    assert result.distances == ()
    assert {qc.code for qc in result.qc_rows} == {"unbalanced_condition_cv_presence"}
    assert result.qc_rows[0].level == "group"
    assert result.errors


def test_fewer_than_two_cv_units_returns_group_qc() -> None:
    group = _group(
        [
            _row("a", "fold-1", [1.0], index=1),
            _row("b", "fold-1", [0.0], index=2),
        ],
        condition_ids=("a", "b"),
    )

    result = compute_mvpa_distances_from_prepared_groups([group])

    assert result.distances == ()
    assert {qc.code for qc in result.qc_rows} == {"insufficient_cv_units"}


def test_condition_pair_selection_filters_conditions_and_orders_pair_by_group_condition_order() -> None:
    group = _group(
        [
            _row("c", "fold-1", [10.0], index=1),
            _row("a", "fold-1", [1.0], index=2),
            _row("b", "fold-1", [0.0], index=3),
            _row("c", "fold-2", [20.0], index=4),
            _row("a", "fold-2", [2.0], index=5),
            _row("b", "fold-2", [0.0], index=6),
        ],
        condition_ids=("c", "a", "b"),
    )

    result = compute_mvpa_distances_from_prepared_groups([group], condition_pairs=[("b", "a")])

    assert result.errors == ()
    assert [(row.condition_id_a, row.condition_id_b) for row in result.distances] == [("a", "b")]


def test_condition_pair_rows_are_deterministic_for_unordered_configured_pairs() -> None:
    group = _group(
        [
            _row("b", "fold-1", [0.0], index=1),
            _row("a", "fold-1", [1.0], index=2),
            _row("c", "fold-1", [3.0], index=3),
            _row("b", "fold-2", [0.0], index=4),
            _row("a", "fold-2", [2.0], index=5),
            _row("c", "fold-2", [4.0], index=6),
        ],
        condition_ids=("b", "a", "c"),
    )

    result = compute_mvpa_distances_from_prepared_groups(
        [group],
        condition_pairs=[("c", "a"), ("a", "b")],
    )

    assert [(row.condition_id_a, row.condition_id_b) for row in result.distances] == [
        ("b", "a"),
        ("a", "c"),
    ]


def test_condition_pair_id_and_grouping_columns_are_preserved_in_distance_rows() -> None:
    group_key = {"participant_id": "participant-a", "task_id": "task-alpha"}
    group = _group(
        [
            _row("condition-a", "run-a", [1.0], index=1, group_key=group_key),
            _row("condition-b", "run-a", [0.0], index=2, group_key=group_key),
            _row("condition-a", "run-b", [2.0], index=3, group_key=group_key),
            _row("condition-b", "run-b", [0.0], index=4, group_key=group_key),
        ],
        group_id="group-alpha",
        group_key=group_key,
        condition_ids=("condition-a", "condition-b"),
    )

    result = compute_mvpa_distances_from_prepared_groups(
        [group],
        condition_pairs=[{"id": "pair-alpha", "left": "condition-a", "right": "condition-b"}],
    )

    assert result.errors == ()
    distance = result.distances[0]
    assert distance.condition_pair_id == "pair-alpha"
    assert distance.group_key == group_key
    assert distance.to_dict()["group_key"] == group_key
    json.dumps(result.to_dict(), sort_keys=True, allow_nan=False)


def test_min_observations_threshold_failure_records_pair_provenance() -> None:
    group_key = {"participant_id": "participant-a", "task_id": "task-alpha"}
    group = _group(
        [
            _row("condition-a", "run-a", [1.0], index=1, group_key=group_key),
            _row("condition-b", "run-a", [0.0], index=2, group_key=group_key),
            _row("condition-a", "run-b", [2.0], index=3, group_key=group_key),
            _row("condition-b", "run-b", [0.0], index=4, group_key=group_key),
        ],
        group_id="group-alpha",
        group_key=group_key,
        condition_ids=("condition-a", "condition-b"),
    )

    result = compute_mvpa_distances_from_prepared_groups(
        [group],
        condition_pairs=[{"id": "pair-alpha", "left": "condition-a", "right": "condition-b"}],
        threshold_sweeps=[{"id": "threshold-observations-high", "min_observations": 3}],
    )

    assert result.distances == ()
    assert _codes(result) == {"threshold_failure"}
    qc = result.qc_rows[0]
    assert qc.condition_pair_id == "pair-alpha"
    assert qc.context == {
        "threshold_id": "threshold-observations-high",
        "threshold_type": "min_observations",
        "required_value": 3,
        "observed_value": 2,
        "failure_reason": "observed_observations_below_required_minimum",
        "condition_pair_id": "pair-alpha",
        "cv_labels": ("run-a", "run-b"),
        "observation_count": 4,
        "observation_counts": {"condition-a": 2, "condition-b": 2},
        "pattern_ids": ("p1", "p2", "p3", "p4"),
        "excluded_cv_labels": (),
        "excluded_pattern_ids": (),
    }
    provenance = _provenance(result)
    assert provenance["threshold_sweep_count"] == 1
    assert provenance["threshold_failure_count"] == 1
    json.dumps(result.to_dict(), sort_keys=True, allow_nan=False)


def test_preparation_qc_rows_are_propagated_into_distance_result() -> None:
    preparation_qc = MvpaPatternRowPreparationQcRow(
        level="noise",
        status="warning",
        code="invalid_noise_values",
        message="Source row 7 had invalid noise metadata.",
        source_row_index=7,
        group_id="g1",
        group_key={"subject_id": "sub-01"},
        cv_unit="run",
        cv_label="fold-1",
    )

    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_negative_group()],
        preparation_qc_rows=[preparation_qc],
    )

    assert result.qc_rows[0].source == "row_preparation"
    assert result.qc_rows[0].code == "invalid_noise_values"
    assert result.qc_rows[0].context == {"phase": "3B.1"}
    assert result.warnings == ("Source row 7 had invalid noise metadata.",)


def test_result_to_dict_is_json_safe() -> None:
    result = compute_mvpa_distances_from_prepared_groups([_valid_negative_group()])

    payload = result.to_dict()

    assert payload["distances"][0]["distance"] == pytest.approx(-2.0)
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_diagonal_result_to_dict_is_json_safe() -> None:
    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_diagonal_group()],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    payload = result.to_dict()

    assert payload["distances"][0]["normalization_method"] == NOISE_NORMALIZATION_DIAGONAL
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_rsatoolbox_missing_dependency_result_to_dict_is_json_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    from research_platform.analysis.mvpa import rsatoolbox_adapter

    real_import_module = rsatoolbox_adapter.importlib.import_module

    def fake_import_module(name: str):
        if name == "numpy":
            raise ImportError("simulated missing numpy")
        return real_import_module(name)

    monkeypatch.setattr(rsatoolbox_adapter.importlib, "import_module", fake_import_module)

    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_negative_group()],
        engine_name="rsatoolbox",
    )

    payload = result.to_dict()

    assert payload["distances"] == []
    assert payload["qc_rows"][0]["code"] == "optional_distance_engine_unavailable"
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_no_output_writing_occurs(monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = builtins.open

    def guarded_open(file, mode: str = "r", *args, **kwargs):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"unexpected write open for {file!r}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)

    result = compute_mvpa_distances_from_prepared_groups([_valid_negative_group()])

    provenance = {row.key: row.value for row in result.provenance}
    assert len(result.distances) == 1
    assert provenance["output_written"] is False


def test_no_output_writing_occurs_in_diagonal_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = builtins.open

    def guarded_open(file, mode: str = "r", *args, **kwargs):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"unexpected write open for {file!r}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)

    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_diagonal_group()],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )

    provenance = _provenance(result)
    assert len(result.distances) == 1
    assert provenance["output_written"] is False
    assert provenance["rsatoolbox_adapter_used"] is False


def test_no_output_writing_occurs_with_explicit_rsatoolbox(monkeypatch: pytest.MonkeyPatch) -> None:
    from research_platform.analysis.mvpa import rsatoolbox_adapter

    real_open = builtins.open

    def guarded_open(file, mode: str = "r", *args, **kwargs):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"unexpected write open for {file!r}")
        return real_open(file, mode, *args, **kwargs)

    def fake_compute_distances(self, dataset, request):
        return (
            DistanceEstimate(
                condition_id_a="a",
                condition_id_b="b",
                distance=-2.0,
                metric=request.metric,
                engine_name=self.name,
                normalization_method=request.noise_normalization.method,
                cv_unit_count=2,
                context={
                    "condition_index_a": 0,
                    "condition_index_b": 1,
                    "feature_count": len(dataset.feature_names),
                    "observation_count": len(dataset.observations),
                },
            ),
        )

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(rsatoolbox_adapter.RsatoolboxDistanceEngine, "compute_distances", fake_compute_distances)

    result = compute_mvpa_distances_from_prepared_groups(
        [_valid_negative_group()],
        engine_name="rsatoolbox",
    )

    provenance = _provenance(result)
    assert len(result.distances) == 1
    assert provenance["output_written"] is False
    assert provenance["rsatoolbox_adapter_used"] is True


def test_rejects_unknown_engine_unsupported_noise_and_aggregation() -> None:
    group = _valid_negative_group()

    with pytest.raises(ValueError, match="engine_name"):
        compute_mvpa_distances_from_prepared_groups([group], engine_name="unknown")
    with pytest.raises(ValueError, match="Phase 3B.4"):
        compute_mvpa_distances_from_prepared_groups([group], noise_normalization_method="full")
    with pytest.raises(ValueError, match="mean"):
        compute_mvpa_distances_from_prepared_groups([group], noise_aggregation="median")
    with pytest.raises(ValueError, match="crossnobis"):
        compute_mvpa_distances_from_prepared_groups(
            [group],
            metric=METRIC_EUCLIDEAN,
            noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        )


def test_optional_prepared_identity_crossnobis_parity_with_rsatoolbox() -> None:
    _require_optional_rsatoolbox()
    group = _valid_identity_group()

    native_result = compute_mvpa_distances_from_prepared_groups([group])
    rsatoolbox_result = compute_mvpa_distances_from_prepared_groups([group], engine_name="rsatoolbox")

    _assert_prepared_distance_parity(rsatoolbox_result, native_result)


def test_optional_prepared_negative_crossnobis_parity_with_rsatoolbox() -> None:
    _require_optional_rsatoolbox()
    group = _valid_negative_group()

    native_result = compute_mvpa_distances_from_prepared_groups([group])
    rsatoolbox_result = compute_mvpa_distances_from_prepared_groups([group], engine_name="rsatoolbox")

    _assert_prepared_distance_parity(rsatoolbox_result, native_result)
    assert rsatoolbox_result.distances[0].distance < 0


def test_optional_prepared_condition_pair_filtering_parity_with_rsatoolbox() -> None:
    _require_optional_rsatoolbox()
    group = _group(
        [
            _row("b", "fold-1", [0.0, 1.0], index=1),
            _row("a", "fold-1", [1.0, 2.0], index=2),
            _row("c", "fold-1", [3.0, 1.0], index=3),
            _row("b", "fold-2", [0.0, 2.0], index=4),
            _row("a", "fold-2", [2.0, 3.0], index=5),
            _row("c", "fold-2", [4.0, 1.0], index=6),
        ],
        condition_ids=("b", "a", "c"),
    )

    native_result = compute_mvpa_distances_from_prepared_groups(
        [group],
        condition_pairs=[("c", "a"), ("a", "b")],
    )
    rsatoolbox_result = compute_mvpa_distances_from_prepared_groups(
        [group],
        engine_name="rsatoolbox",
        condition_pairs=[("c", "a"), ("a", "b")],
    )

    _assert_prepared_distance_parity(rsatoolbox_result, native_result)
    assert [(row.condition_id_a, row.condition_id_b) for row in rsatoolbox_result.distances] == [
        ("b", "a"),
        ("a", "c"),
    ]


def test_optional_prepared_diagonal_parity_with_rsatoolbox() -> None:
    _require_optional_rsatoolbox()
    group = _valid_diagonal_group()

    native_result = compute_mvpa_distances_from_prepared_groups(
        [group],
        noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
    )
    try:
        rsatoolbox_result = compute_mvpa_distances_from_prepared_groups(
            [group],
            engine_name="rsatoolbox",
            noise_normalization_method=NOISE_NORMALIZATION_DIAGONAL,
        )
    except RuntimeError as exc:
        pytest.skip(f"rsatoolbox diagonal precision input is unavailable: {exc}")
    if rsatoolbox_result.errors:
        pytest.skip(f"rsatoolbox diagonal precision input is unavailable: {rsatoolbox_result.errors[0]}")

    _assert_prepared_distance_parity(rsatoolbox_result, native_result)


def test_forbidden_import_guard_for_prepared_distances_module_and_tests() -> None:
    forbidden_modules = (
        "research_platform.neuro",
        "research_platform.bids",
        "research_platform.core",
        "research_platform.viz",
        "research_platform.ml",
        "nibabel",
        "nilearn",
        "rsatoolbox",
        "numpy",
        "pandas",
        "polars",
        "scipy",
        "sklearn",
        "pipelines",
        "ops",
    )

    imported_modules: list[str] = []
    for path in (Path(prepared_distances.__file__), Path(__file__)):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.append(node.module)

    for imported_module in imported_modules:
        assert not any(
            imported_module == forbidden or imported_module.startswith(f"{forbidden}.")
            for forbidden in forbidden_modules
        )


@pytest.mark.parametrize("column", ["subject_id", "participant_id", "specimen_id"])
@pytest.mark.parametrize(
    "repeat, pooled",
    [
        (((1, 1), (1, 1)), 0.0),
        (((3, 1), (1, 3)), -0.25),
        (((1, 0), (0, 1)), -1.0),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_explicit_grouping_and_pooling_change_membership_and_repeat_weights(
    column, repeat, pooled, reverse
) -> None:
    rows = [
        {
            column: sensor,
            "pattern_id": f"{sensor}-{batch}-{index}-{condition}",
            "run_id": f"batch-{batch}",
            "condition_id": condition,
            "feature_values": [value if condition == "a" else 0.0],
        }
        for batch, counts in enumerate(repeat)
        for sensor, value, count in (("X", 1.0, counts[0]), ("Y", -1.0, counts[1]))
        for index in range(count)
        for condition in ("a", "b")
    ]
    if reverse:
        rows.reverse()
    for fields in ((column,), ()):
        prepared = prepare_mvpa_pattern_row_groups(rows, group_by=fields, require_explicit_grouping=True)
        assert not prepared.errors and not prepared.warnings
        for group in prepared.groups:
            assert {row.pattern_id for row in group.rows} == {
                row["pattern_id"] for row in rows
                if all(row[key] == group.group_key[key] for key in fields)
            }
        distances = compute_mvpa_distances_from_prepared_groups(prepared.groups)
        observed = [row.distance for row in distances.distances]
        if not fields:
            assert observed == [pooled]
        elif pooled == -1:
            assert distances.errors and not observed
        else:
            assert observed == [1.0, 1.0]
    with pytest.warns(UserWarning, match="Inferred MVPA grouping"):
        historical = prepare_mvpa_pattern_row_groups(rows)
    assert len(historical.groups) == (2 if column == "subject_id" else 1)
