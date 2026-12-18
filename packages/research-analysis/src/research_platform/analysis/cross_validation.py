"""Cross-validation confined to the training units of a reviewed tabular split."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any, Unpack

from research_platform.ml.evaluate import evaluate_logistic_regression, evaluate_regression_model
from research_platform.ml.metrics import classification_scores, regression_scores
from research_platform.ml.train import fit_logistic_regression, fit_regression_model, regression_setting_names

from ._groups import grouped_folds
from ._standardization import compile_column, fit_column
from .prediction import (
    TrainingSettings, _continuous_target, _logistic_options, _numeric_rows, _partition, _training_labels,
)
from .prep import _predictors


def _standardize(
    features: list[dict[str, float]], columns: list[str], train: list[int], source: list[int],
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    statistics = {name: fit_column([features[i][name] for i in train], name) for name in columns}
    transforms = [compile_column(name, stats) for name, stats in statistics.items()]
    projected = [
        {t.column: t.score(row[t.column], index + 1) for t in transforms}
        for row, index in zip(features, source, strict=True)
    ]
    return projected, statistics


def _pooled(predictions: list[dict[str, Any]], binary: bool) -> dict[str, Any]:
    actuals = [p["actual"] for p in predictions]
    if binary:
        summary = classification_scores(targets=actuals, probabilities=[p["probability"] for p in predictions])
        del summary["metrics"]["test_count"]
        return summary
    return {"metrics": regression_scores(actuals=actuals, predictions=[p["predicted"] for p in predictions])}


def cross_validate_partition_model(
    *,
    rows: list[dict[str, str]],
    split_manifest: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    kind: str,
    feature_columns: list[str],
    folds: int,
    standardize: bool = False,
    positive_label: str | None = None,
    **settings: Unpack[TrainingSettings],
) -> dict[str, Any]:
    """Fit once per training complement and pool each training row's out-of-fold prediction."""

    if type(standardize) is not bool:
        raise ValueError("standardize must be a boolean.")
    membership, digest, _ = _partition(rows, split_manifest, target_column, prepared=False)
    unit = split_manifest["unit_column"]
    columns = _predictors(list(rows[0]), target_column, feature_columns, unit)
    source = split_manifest["train_rows"]
    binary = kind == "logistic_regression"
    encoding = {}
    if binary:
        settings = _logistic_options(settings)
        names = settings.keys()
        mapping = _training_labels(rows, source, target_column, positive_label)
        encoding = {"positive_label": mapping.positive, "negative_label": mapping.negative}
        parse = mapping.encode
    else:
        if positive_label is not None:
            raise ValueError("positive_label applies only to binary classification.")
        names = regression_setting_names(kind)
        if unused := settings.keys() - names:
            option = "--" + min(unused).replace("_", "-")
            raise ValueError(f"{kind} does not accept {option}. Remove the setting or change the estimator.")
        parse = _continuous_target

    seed = random.Random(f"folds:{split_manifest['seed']}").getrandbits(53)
    assignment = grouped_folds(
        (rows[i][unit] for i in source),
        (rows[i][target_column] for i in source) if binary else None,
        folds=folds, seed=seed,
    )
    unit_counts = Counter(assignment.values())
    by_row = [assignment[rows[i][unit]] for i in source]
    features, targets = _numeric_rows(
        rows, membership, columns, target_column, partition="train", parse=parse, validate_other=False,
    )
    predictions: list[dict[str, Any]] = [{}] * len(source)
    summaries = []
    for fold in range(1, folds + 1):
        train = [i for i, number in enumerate(by_row) if number != fold]
        validation = [i for i, number in enumerate(by_row) if number == fold]
        summary: dict[str, Any] = {
            "fold": fold,
            "counts": {
                "train": {"rows": len(train), "units": len(assignment) - unit_counts[fold]},
                "validation": {"rows": len(validation), "units": unit_counts[fold]},
            },
        }
        try:
            data = features
            if standardize:
                data, summary["statistics"] = _standardize(features, columns, train, source)
            def batch(indices: list[int]) -> dict[str, Any]:
                return {
                    "feature_rows": [data[i] for i in indices],
                    "targets": [targets[i] for i in indices],
                    "target_column": target_column,
                    "table_path": table_path,
                }

            if binary:
                model = fit_logistic_regression(**batch(train), feature_columns=columns, **settings)
                result = evaluate_logistic_regression(**batch(validation), model=model)
                summary["confusion_matrix"] = result["confusion_matrix"]
            else:
                model = fit_regression_model(**batch(train), feature_columns=columns, kind=kind, **settings)
                result = evaluate_regression_model(**batch(validation), model=model, bootstrap_iterations=None)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"Validation fold {fold} of {folds} failed. {exc}") from exc
        summary["metrics"] = {
            k: v for k, v in result["metrics"].items() if k != "test_count" and not k.startswith("r2_ci_")
        }
        summaries.append(summary)
        for prediction, position in zip(result["predictions"], validation, strict=True):
            prediction.update(row_number=source[position], fold=fold)
            predictions[position] = prediction
    return {
        "kind": f"{kind}_cross_validation",
        "table_path": model["table_path"],
        "input_table_sha256": digest,
        "split_sha256": split_manifest["split_sha256"],
        "split_strategy": split_manifest["split_strategy"],
        "objective": split_manifest["objective"],
        "unit_column": unit,
        "split_seed": split_manifest["seed"],
        "fold_seed": seed,
        "fold_strategy": "stratified_binary" if binary else "random",
        "target_column": target_column,
        "feature_columns": columns,
        "settings": {name: model[name] for name in sorted(names)},
        "standardize": standardize,
        "counts": {"rows": len(source), "units": len(assignment)},
        "fold_count": folds,
        "folds": summaries,
        "predictions": predictions,
        **encoding,
        **_pooled(predictions, binary),
    }
