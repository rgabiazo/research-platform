from __future__ import annotations

import argparse
import json
import sys

from ._tabular import finite_float, read_json, read_rows, write_json, write_rows
from .cross_validation import cross_validate_partition_model
from .prediction import EvaluationSettings, TrainingSettings, evaluate_partition_model, fit_partition_model
from .prep import apply_standardization_plan, fit_standardization_plan
from .splits import create_split_manifest, write_split_manifest
from .statistics import anova_report, correlation_report, linear_model_report, mixed_effects_report, summary_table_report


class _Once(argparse.Action):
    """Reject repeated options even when the supplied values agree."""

    def __call__(self, parser, namespace, values, option_string=None):
        supplied = vars(namespace).setdefault("_supplied", set())
        if self.dest in supplied:
            raise argparse.ArgumentError(self, "supply this option only once")
        supplied.add(self.dest)
        setattr(namespace, self.dest, self.const if self.nargs == 0 else values)


def _add_fit_arguments(parser: argparse.ArgumentParser, *, binary: bool, validation: bool) -> None:
    action = _Once if validation or binary else "store"
    parser.add_argument(
        "--table", required=True, action=action,
        help="Original split source table." if validation else "Original or prepared feature table path.",
    )
    parser.add_argument("--split", required=True, action=action, help="Split manifest path.")
    parser.add_argument("--expected-table-sha256", action=action, help="Expected SHA-256 of the exact table bytes.")
    parser.add_argument("--expected-split-sha256", action=action, help="Expected SHA-256 of the exact split bytes.")
    parser.add_argument("--target-column", action=action, help="If supplied, must match the split target.")
    parser.add_argument("--output", required=True, action=action, help="New report path." if validation else "New model path.")
    parser.add_argument(
        "--feature-columns", nargs="+", action="extend", required=validation,
        help="Ordered predictors. Repeat for names starting with '-'." if validation
        else "Ordered predictors. Required without --plan.",
    )
    if validation:
        parser.add_argument("--folds", type=int, action=_Once, required=True, help="Number of training folds.")
        parser.add_argument(
            "--standardize", nargs=0, action=_Once, const=True, default=False,
            help="Fit standardization separately on each training complement.",
        )
        parser.set_defaults(handler=_run_cross_validate)
    else:
        parser.add_argument("--table-reference", action=action, help="Optional metadata-only reference. Input is read from --table.")
        parser.add_argument("--plan", action=action, help="Required for prepared tables. Omit for the original split source.")
        parser.add_argument("--expected-plan-sha256", action=action, help="Expected SHA-256 of the exact plan bytes.")
        if binary:
            parser.add_argument("--expected-training-sha256", action=_Once, help=argparse.SUPPRESS)
        parser.set_defaults(handler=_run_model_train)

    def setting(flag: str, value_type, help_text: str) -> None:
        parser.add_argument(flag, type=value_type, action=action, default=argparse.SUPPRESS, help=help_text)

    if binary:
        parser.add_argument(
            "--positive-label", action=_Once, metavar="LABEL",
            help="Exact target text encoded as 1. Required unless the two classes are 0 and 1.",
        )
        parser.add_argument("--kind", action=action, default="logistic_regression", help="Only logistic_regression is supported.")
        setting("--learning-rate", finite_float, "Logistic learning rate.")
        setting("--iterations", int, "Logistic update count.")
    else:
        parser.add_argument(
            "--kind", action=action, default="elastic_net_regression",
            choices=["elastic_net_regression", "xgboost_regression"], help="Regression model kind.",
        )
        setting("--alpha", finite_float, "ElasticNet alpha penalty.")
        setting("--l1-ratio", finite_float, "ElasticNet L1/L2 mixing.")
        setting("--max-iter", int, "ElasticNet max iterations.")
        setting("--random-state", int, "Model random seed.")
        setting("--learning-rate", finite_float, "XGBoost learning rate.")
        setting("--n-estimators", int, "XGBoost tree count.")
        setting("--max-depth", int, "XGBoost max tree depth.")
        setting("--subsample", finite_float, "XGBoost row subsample ratio.")
        setting("--colsample-bytree", finite_float, "XGBoost feature subsample ratio per tree.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split-aware tabular analysis CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    split = subparsers.add_parser("split", help="Split manifest operations.")
    split_subparsers = split.add_subparsers(dest="split_command", required=True)
    split_create = split_subparsers.add_parser("create", help="Create a train/test split manifest.")
    split_create.add_argument("--table", action=_Once, required=True, help="Canonical feature table path.")
    split_create.add_argument("--expected-table-sha256", action=_Once, help="Expected SHA-256 of the exact table bytes.")
    split_create.add_argument("--target-column", action=_Once, required=True, help="Target column used for stratification.")
    split_create.add_argument(
        "--objective", action=_Once, required=True, choices=["independent_rows", "new_groups"],
        help="Use independent_rows for unique independent IDs or new_groups to hold out entire units.",
    )
    split_create.add_argument("--unit-column", action=_Once, required=True, help="Column identifying independent units.")
    split_create.add_argument(
        "--test-fraction", action=_Once, type=float, default=0.25,
        help="Requested fraction of rows within strata or whole units for new_groups (default 0.25).",
    )
    split_create.add_argument("--seed", action=_Once, type=int, default=23, help="Split seed.")
    split_create.add_argument(
        "--strategy",
        action=_Once,
        default="stratified_binary",
        choices=["random", "stratified_binary", "stratified_binned"],
        help="Train/test split strategy.",
    )
    split_create.add_argument(
        "--stratify-bin-count",
        action=_Once,
        type=int,
        default=5,
        help="Quantile bin count for stratified_binned splits only (default 5).",
    )
    split_create.add_argument("--output", action=_Once, required=True, help="Output split manifest path.")
    split_create.set_defaults(handler=_run_split_create)

    prep = subparsers.add_parser("prep", help="Preprocessing plan operations.")
    prep_subparsers = prep.add_subparsers(dest="prep_command", required=True)
    prep_fit = prep_subparsers.add_parser("fit", help="Fit a preprocessing plan on the training split.")
    prep_fit.add_argument("--table", action=_Once, required=True, help="Canonical feature table path.")
    prep_fit.add_argument("--split", action=_Once, required=True, help="Split manifest path.")
    prep_fit.add_argument("--expected-table-sha256", action=_Once, help="Optional expected SHA-256 of the exact table bytes.")
    prep_fit.add_argument("--expected-split-sha256", action=_Once, help="Optional expected SHA-256 of the exact split bytes.")
    prep_fit.add_argument("--target-column", action=_Once, help="Target column in the split.")
    prep_fit.add_argument("--feature-columns", nargs="+", action="extend", help="Required ordered predictor columns.")
    prep_fit.add_argument("--output", action=_Once, required=True, help="Output preprocessing plan path.")
    prep_fit.set_defaults(handler=_run_prep_fit)

    prep_apply = prep_subparsers.add_parser("apply", help="Apply a preprocessing plan.")
    prep_apply.add_argument("--table", action=_Once, required=True, help="Canonical feature table path.")
    prep_apply.add_argument("--plan", action=_Once, required=True, help="Preprocessing plan path.")
    prep_apply.add_argument("--split", action=_Once, help="Optional split manifest to annotate output rows.")
    prep_apply.add_argument("--expected-table-sha256", action=_Once, help="Optional expected SHA-256 of the exact table bytes.")
    prep_apply.add_argument("--expected-plan-sha256", action=_Once, help="Optional expected SHA-256 of the exact plan bytes.")
    prep_apply.add_argument("--expected-split-sha256", action=_Once, help="Optional expected SHA-256 of the exact split bytes.")
    prep_apply.add_argument("--output", action=_Once, required=True, help="Output transformed table path.")
    prep_apply.set_defaults(handler=_run_prep_apply)

    model = subparsers.add_parser("model", help="Model operations.")
    model_subparsers = model.add_subparsers(dest="model_command", required=True)
    model_train = model_subparsers.add_parser("train", help="Train a logistic regression model.")
    model_cv = model_subparsers.add_parser("cross-validate", help="Validate logistic regression within training units.")
    _add_fit_arguments(model_train, binary=True, validation=False)
    _add_fit_arguments(model_cv, binary=True, validation=True)

    model_evaluate = model_subparsers.add_parser("evaluate", help="Evaluate a logistic regression model.")
    model_evaluate.add_argument("--table", action=_Once, required=True, help="Exact feature table used for training.")
    model_evaluate.add_argument("--split", action=_Once, required=True, help="Split manifest path.")
    model_evaluate.add_argument("--target-column", action=_Once, help="Binary target column.")
    model_evaluate.add_argument("--model", action=_Once, required=True, help="Trained model manifest path.")
    model_evaluate.add_argument("--expected-table-sha256", action=_Once, help="Optional expected SHA-256 of the exact table bytes.")
    model_evaluate.add_argument("--expected-split-sha256", action=_Once, help="Optional expected SHA-256 of the exact split bytes.")
    model_evaluate.add_argument("--expected-model-sha256", action=_Once, help="Optional expected SHA-256 of the exact model bytes.")
    model_evaluate.add_argument("--output", action=_Once, required=True, help="Output evaluation report path.")
    model_evaluate.add_argument("--expected-training-sha256", action=_Once, help=argparse.SUPPRESS)
    model_evaluate.set_defaults(handler=_run_model_evaluate)

    regression = subparsers.add_parser("regression", help="Regression model operations.")
    regression_subparsers = regression.add_subparsers(dest="regression_command", required=True)

    regression_train = regression_subparsers.add_parser("train", help="Train a regression model.")
    regression_cv = regression_subparsers.add_parser("cross-validate", help="Validate regression within training units.")
    _add_fit_arguments(regression_train, binary=False, validation=False)
    _add_fit_arguments(regression_cv, binary=False, validation=True)

    regression_evaluate = regression_subparsers.add_parser("evaluate", help="Evaluate a regression model.")
    regression_evaluate.add_argument("--table", required=True, help="Exact feature table used for training.")
    regression_evaluate.add_argument("--split", required=True, help="Split manifest path.")
    regression_evaluate.add_argument("--target-column", help="Continuous target column.")
    regression_evaluate.add_argument("--model", required=True, help="Trained model manifest path.")
    regression_evaluate.add_argument("--expected-table-sha256", help="Optional expected SHA-256 of the exact table bytes.")
    regression_evaluate.add_argument("--expected-split-sha256", help="Optional expected SHA-256 of the exact split bytes.")
    regression_evaluate.add_argument("--expected-model-sha256", help="Optional expected SHA-256 of the exact model bytes.")
    regression_evaluate.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=1000,
        help="Independent-unit draws for MAE and MSE intervals.",
    )
    regression_evaluate.add_argument("--bootstrap-seed", type=int, default=23, help="Bootstrap random seed.")
    regression_evaluate.add_argument("--output", required=True, help="Output evaluation report path.")
    regression_evaluate.set_defaults(handler=_run_model_evaluate)

    stats = subparsers.add_parser("stats", help="Statistical analysis operations.")
    stats_subparsers = stats.add_subparsers(dest="stats_command", required=True)

    correlation = stats_subparsers.add_parser("correlation", help="Compute a Pearson or Spearman correlation.")
    correlation.add_argument("--table", action=_Once, required=True)
    correlation.add_argument("--expected-table-sha256", action=_Once)
    correlation.add_argument("--x", action=_Once, required=True)
    correlation.add_argument("--y", action=_Once, required=True)
    correlation.add_argument("--method", action=_Once, choices=("pearson", "spearman"), default="pearson")
    correlation.add_argument("--output", action=_Once, required=True)
    correlation.set_defaults(handler=_run_stats_correlation)

    summary = stats_subparsers.add_parser("summary_table", help="Summarize numeric columns.")
    summary.add_argument("--table", action=_Once, required=True)
    summary.add_argument("--expected-table-sha256", action=_Once)
    summary.add_argument("--column", action="append", required=True)
    summary.add_argument("--output", action=_Once, required=True)
    summary.set_defaults(handler=_run_stats_summary_table)

    linear_model = stats_subparsers.add_parser("linear_model", help="Fit a small ordinary least-squares model.")
    linear_model.add_argument("--table", action=_Once, required=True)
    linear_model.add_argument("--expected-table-sha256", action=_Once)
    linear_model.add_argument("--outcome", action=_Once, required=True)
    linear_model.add_argument("--predictor", action="append", required=True)
    linear_model.add_argument("--output", action=_Once, required=True)
    linear_model.set_defaults(handler=_run_stats_linear_model)

    anova = stats_subparsers.add_parser("anova", help="Compute a one-way ANOVA summary.")
    anova.add_argument("--table", action=_Once, required=True)
    anova.add_argument("--expected-table-sha256", action=_Once)
    anova.add_argument("--outcome", action=_Once, required=True)
    anova.add_argument("--group", action=_Once, required=True)
    anova.add_argument("--output", action=_Once, required=True)
    anova.set_defaults(handler=_run_stats_anova)

    mixed = stats_subparsers.add_parser("mixed_effects", help="Render a grouped mixed-effects-ready summary.")
    mixed.add_argument("--table", action=_Once, required=True)
    mixed.add_argument("--expected-table-sha256", action=_Once)
    mixed.add_argument("--outcome", action=_Once, required=True)
    mixed.add_argument("--predictor", action="append", default=[])
    mixed.add_argument("--group", action=_Once)
    mixed.add_argument("--output", action=_Once, required=True)
    mixed.set_defaults(handler=_run_stats_mixed_effects)
    return parser


def _run_split_create(args: argparse.Namespace) -> int:
    try:
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        manifest = create_split_manifest(
            rows=rows,
            target_column=args.target_column, objective=args.objective, unit_column=args.unit_column,
            table_path=args.table,
            test_fraction=args.test_fraction,
            seed=args.seed,
            split_strategy=args.strategy,
            stratify_bin_count=args.stratify_bin_count,
        )
        write_split_manifest(args.output, manifest)
        print(json.dumps({"written": args.output, "row_count": len(rows)}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _target(args: argparse.Namespace, split: dict) -> str:
    return args.target_column if args.target_column is not None else split.get("target_column", "")


def _run_prep_fit(args: argparse.Namespace) -> int:
    try:
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        split = read_json(args.split, expected_sha256=args.expected_split_sha256)
        plan = fit_standardization_plan(
            rows=rows,
            feature_columns=args.feature_columns,
            target_column=_target(args, split),
            split_manifest=split,
            table_path=args.table,
        )
        write_json(args.output, plan)
        print(json.dumps({"written": args.output, "feature_count": len(plan["feature_columns"])}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_prep_apply(args: argparse.Namespace) -> int:
    try:
        if args.expected_split_sha256 is not None and args.split is None:
            raise ValueError("--expected-split-sha256 requires --split.")
        fieldnames, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        plan = read_json(args.plan, expected_sha256=args.expected_plan_sha256)
        split_manifest = (
            read_json(args.split, expected_sha256=args.expected_split_sha256) if args.split is not None else None
        )
        output_fields, output_rows = apply_standardization_plan(
            rows=rows,
            fieldnames=fieldnames,
            plan=plan,
            split_manifest=split_manifest,
        )
        write_rows(args.output, fieldnames=output_fields, rows=output_rows)
        print(json.dumps({"written": args.output, "row_count": len(output_rows)}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_cross_validate(args: argparse.Namespace) -> int:
    try:
        if args.command == "model" and args.kind != "logistic_regression":
            raise ValueError("Use logistic_regression for binary classification.")
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        split = read_json(args.split, expected_sha256=args.expected_split_sha256)
        report = cross_validate_partition_model(
            rows=rows, split_manifest=split, target_column=_target(args, split), table_path=args.table,
            kind=args.kind, feature_columns=args.feature_columns, folds=args.folds, standardize=args.standardize,
            positive_label=getattr(args, "positive_label", None),
            **{name: value for name, value in vars(args).items() if name in TrainingSettings.__optional_keys__},
        )
        write_json(args.output, report)
        print(json.dumps({"written": args.output, "fold_count": report["fold_count"], "metrics": report["metrics"]}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_model_train(args: argparse.Namespace) -> int:
    try:
        if args.command == "model" and args.kind != "logistic_regression":
            raise ValueError("Use logistic_regression for binary classification.")
        expected_training = getattr(args, "expected_training_sha256", None)
        if expected_training is not None and args.table_reference is not None:
            raise ValueError("A reviewed training run cannot override its prepared table reference.")
        if args.expected_plan_sha256 is not None and args.plan is None:
            raise ValueError("--expected-plan-sha256 requires --plan.")
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        split = read_json(args.split, expected_sha256=args.expected_split_sha256)
        plan = read_json(args.plan, expected_sha256=args.expected_plan_sha256) if args.plan is not None else None
        model = fit_partition_model(
            rows=rows, split_manifest=split, plan=plan, kind=args.kind,
            positive_label=getattr(args, "positive_label", None), expected_training_sha256=expected_training,
            target_column=_target(args, split), feature_columns=args.feature_columns,
            table_path=args.table_reference if args.table_reference is not None else args.table,
            **{name: value for name, value in vars(args).items() if name in TrainingSettings.__optional_keys__},
        )
        write_json(args.output, model)
        summary = {"written": args.output, "feature_count": len(model["feature_columns"])}
        if args.command == "regression":
            summary["kind"] = model["kind"]
        print(json.dumps(summary, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_model_evaluate(args: argparse.Namespace) -> int:
    try:
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        split = read_json(args.split, expected_sha256=args.expected_split_sha256)
        model = read_json(args.model, expected_sha256=args.expected_model_sha256)
        report = evaluate_partition_model(
            rows=rows, split_manifest=split, model=model, target_column=_target(args, split), table_path=args.table,
            task="classification" if args.command == "model" else "regression",
            expected_training_sha256=getattr(args, "expected_training_sha256", None),
            **{name: value for name, value in vars(args).items() if name in EvaluationSettings.__optional_keys__},
        )
        write_json(args.output, report)
        metric = "accuracy" if args.command == "model" else "r2"
        print(json.dumps({"written": args.output, metric: report["metrics"][metric]}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_stats_correlation(args: argparse.Namespace) -> int:
    try:
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        report = correlation_report(rows, x_column=args.x, y_column=args.y, method=args.method)
        report["table"] = args.table
        write_json(args.output, report)
        print(json.dumps({"written": args.output, "r": report["r"]}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_stats_summary_table(args: argparse.Namespace) -> int:
    try:
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        report = summary_table_report(rows, columns=list(args.column))
        report["table"] = args.table
        write_json(args.output, report)
        print(json.dumps({"written": args.output, "columns": args.column}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_stats_linear_model(args: argparse.Namespace) -> int:
    try:
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        report = linear_model_report(rows, outcome=args.outcome, predictors=list(args.predictor))
        report["table"] = args.table
        write_json(args.output, report)
        print(json.dumps({"written": args.output, "n": report["n"]}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_stats_anova(args: argparse.Namespace) -> int:
    try:
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        report = anova_report(rows, outcome=args.outcome, group=args.group)
        report["table"] = args.table
        write_json(args.output, report)
        print(json.dumps({"written": args.output, "f": report["f"]}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_stats_mixed_effects(args: argparse.Namespace) -> int:
    try:
        _, rows = read_rows(args.table, expected_sha256=args.expected_table_sha256)
        report = mixed_effects_report(rows, outcome=args.outcome, predictors=list(args.predictor), group=args.group)
        report["table"] = args.table
        write_json(args.output, report)
        print(json.dumps({"written": args.output, "engine": report["engine"]}, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "split" and "stratify_bin_count" in args._supplied and args.strategy != "stratified_binned":
        parser.error("--stratify-bin-count requires --strategy stratified_binned")
    try:
        return args.handler(args)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
