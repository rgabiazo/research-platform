# research-ml

`research-ml` provides the estimators and metrics used by the bounded synthetic
classification and regression workflows.

## Current status

This is an unreleased `0.1.0a1` source-checkout alpha for Python 3.11 and 3.12.
It is an internal package-level interface used by `research-analysis` and `rp`;
it has no standalone CLI and is not a stable model service or unified SDK.

The checked-in logistic-classification and ElasticNet-regression paths are
tested on synthetic tabular data. The
[capability matrix](../../docs/capabilities.md) defines their exact public
status and limitations.

## Responsibilities

`research-ml` owns:

- binary logistic-regression fit, probability prediction, and evaluation;
- ElasticNet regression fit, prediction, and evaluation;
- mean absolute error (MAE), mean squared error (MSE) and R²;
- conditional percentile bootstrap intervals for R²;
- stratified unit bootstrap intervals for accuracy, MAE and MSE with fixed predictions;
- an optional XGBoost regression adapter with explicit dependency handling.

It does not own:

- table reading, writing, or merging;
- train/test split construction or leakage-safe preprocessing;
- protocol-neutral crossnobis or RDM mathematics;
- project configuration or run orchestration;
- model registries, hosted inference, deployment, experiment tracking, or
  monitoring.

The placeholder `infer.py` and `registry.py` modules do not provide inference
service or registry functionality.

## Source-checkout use

Install the coordinated workspace through the repository
[quickstart](../../docs/onboarding/quickstart.md). The base package depends on
`scikit-learn>=1.4,<2`. The optional `xgboost` extra adds
`xgboost>=2,<3`.

The primary continuous-target example uses ElasticNet. The optional XGBoost
adapter fits a squared-error regressor. Supply positive integer boosting rounds,
nonnegative integer depth, and a learning rate and sampling fractions in
`(0, 1]`. Feature names must exclude `[`, `]`, `<` and NUL. Training labels
and predictors use float32. Distinct values can round to the same number.
The adapter rejects overflow, nonzero inputs that round to zero and training
columns that lose all variation. Center or rescale using training data only.

The adapter saves the booster in UBJ format and reloads it for training
scores, checking that the fitted column names survive. Each evaluation loads
one booster and scores the batch in the declared
column order. It checks the objective, number of rounds, feature count and
stored feature names when present. Older boosters without names rely on the
wrapper's column order.

## Tested metrics example

```python
from research_platform.ml.metrics import mean_absolute_error, mean_squared_error, r2_score

actuals = [1.0, 2.0, 3.0, 4.0]
predictions = [1.0, 2.0, 3.0, 5.0]

assert mean_squared_error(actuals=actuals, predictions=predictions) == 0.25
assert mean_absolute_error(actuals=actuals, predictions=predictions) == 0.25
assert r2_score(actuals=actuals, predictions=predictions) == 0.8
```

To score pooled held-out predictions, align each row with its observed target.
In `research_platform.ml.metrics`, use
`classification_scores(targets=..., probabilities=...)` with binary labels
and positive-class probabilities. It
returns `metrics` and `confusion_matrix`. Use
`regression_scores(actuals=..., predictions=...)` for `r2`, `r2_reason`,
`mse` and `mae`. Both functions score the supplied rows together without
fitting a model or resampling.

Estimator helpers accept numeric feature-row mappings, explicit ordered feature
columns, targets, model settings, and caller-supplied table metadata. They
return JSON-compatible model and evaluation dictionaries containing model
parameters, metrics, predictions, residuals or confusion counts, and provenance
fields. The caller owns split integrity, persistence, access control, and any
publication decision.

`fit_regression_model` accepts `random_state` for either estimator.
Supply `alpha`, `l1_ratio` and `max_iter` only for ElasticNet. Supply
`learning_rate`, `n_estimators`, `max_depth`, `subsample` and
`colsample_bytree` only for XGBoost. Passing a setting for a different
estimator raises an error even if the value equals its default.

For training and evaluation bound to an explicit partition, use
[the Analysis helpers](../research-analysis/README.md#fitting-and-evaluating-a-partition).
Their versioned models require the complete fitted parameters and input
digests, including translated coordinates for ElasticNet.

## ElasticNet regression

Choose a positive `alpha` and an `l1_ratio` between 0 and 1. Scikit-learn
cautions that ratios at or below 0.01 can be unreliable without an explicit
penalty sequence. This helper fits one specified penalty. A convergence warning
stops the fit. Check feature scales and `max_iter` before retrying. Constant
training targets give zero slopes and the constant as the intercept.

To preserve small differences at large offsets, the fit subtracts the value
nearest zero in each training range, including the target range. This keeps
the units and the penalty unchanged. The model saves these offsets and the
intercept in translated coordinates. Use `predict_regression` to score the
original predictors. It reconstructs the intercept exactly from the fitted
parameters and recomputes sums at risk of cancellation before rounding.
The stored raw intercept is a float64 approximation.
Complete older models without translation fields use their raw intercept.

## Regression scores and intervals

Pass nonempty, aligned sequences of finite real values exactly representable
as float64. Scores use exact integer sums and round only the final ratio.
Rescale the data if the requested score overflows or a nonzero value rounds
to zero. R² can be negative. With one row or constant targets, R² is undefined
even for perfect predictions. Older models reporting a numeric training R²
for one row are rejected. Training and evaluation report a null `r2` with
`r2_reason` and retain MAE and MSE.

For point estimates alone, pass `bootstrap_iterations=None` to
`evaluate_regression_model`, `evaluate_elastic_net_regression` or
`evaluate_xgboost_regression` in `research_platform.ml.evaluate`.
Leave the seed and confidence level at their defaults. The report retains
predictions, point scores and `test_count`, sets both interval bounds to null
with `r2_ci_reason="not_requested"`, and omits bootstrap details. Omitting
`bootstrap_iterations` requests 1,000 draws.

`bootstrap_r2_confidence_interval` assumes independent rows. Each draw samples
the original number of actual and predicted pairs with replacement. Predictions
stay fixed, so the interval excludes model fitting and selection uncertainty.
Repeated observations from the same participant require a grouped analysis.
The interval is conditional on draws with varying targets. Evaluation records
the seed, method, requested iterations, and counts of valid and constant draws.

For confidence level `c` and `v` valid draws, the helper trims
`floor((1 - c) * v / 2)` estimates from each end of the sorted scores and
returns the two remaining extremes. Bounds are null if R² is undefined, a tail
contains fewer than one draw, or both endpoints coincide. The helper reports
the reason in `reason` and evaluation uses `r2_ci_reason`.

## Fixed-prediction intervals for independent units

Analysis split evaluation uses this method for accuracy, MAE and MSE.
It passes `bootstrap_iterations=None` to regression scoring so R² remains
a point estimate. Its regression CLI bootstrap options control MAE and
MSE intervals.

Use `bootstrap_prediction_intervals` from `research_platform.ml.uncertainty`
when observations may repeat within an independent unit. Pass aligned
`actuals`, `predictions` and text `units`. For `task="classification"`,
use observed and predicted 0/1 labels for accuracy. For `task="regression"`,
use numeric outcomes and predictions for MAE and MSE.

Optional text `strata` assign each unit to one stratum. Otherwise all units
share the `all` stratum. Choose units that are independent and exchangeable
within each stratum. Each draw samples the original number of units in each
stratum uniformly with replacement. Every selected occurrence contributes
all its rows. Scores divide the total correct count or total loss by the
drawn row count, so larger units have more weight. Predictions stay fixed.
The intervals omit uncertainty from training, tuning and split selection.

For replay, retain the inputs, seed, NumPy version, confidence level and
iteration count. The helper sorts units by ID, orders strata by their first
sorted ID and samples in that order within each draw using NumPy PCG64.
The defaults are seed 23, confidence level 0.95 and 1,000 draws.
For `B` draws and confidence level `c`, sort each metric's values and take
zero-based positions `k` and `B - 1 - k`, where `k = floor((1 - c) * B / 2)`.

Each entry in `intervals` includes the observed estimate, bounds and a reason
when bounds are null. A singleton stratum, fewer than one draw per tail or
equal endpoints prevents an interval. An estimate or draw outside the
float64 range invalidates that metric's bounds. An unrepresentable estimate
is itself null. No draws are discarded to obtain bounds.

## Binary logistic regression

Supply distinct feature names in order and keep the target separate. Each row
must contain all selected features. Use finite real values exactly representable
as float64 and numeric labels of 0 or 1. The Python helpers reject booleans,
strings and missing values. Training requires both classes. Evaluation accepts
a single class and requires the fitted target name and complete model metadata.

The estimator starts at zero and uses a fixed positive learning rate.
`iterations` records the requested maximum number of full-batch steps.
If all computed gradients are exactly zero, the fit skips the remaining
identical steps. The iteration count alone cannot establish convergence.
The estimator clips logits to ±35 and predicts class 1 at probabilities
of 0.5 or higher.

Decisions use the reported float64 probability, including ties rounded
to 0.5. For logits `|z| <= 2^-24`, the estimator uses `0.5 + z/4` to
preserve differences near the threshold. The approximation error before
rounding is at most `|z|³/48`. The logit `-2^-53` rounds to a tie, while
the next more negative float gives a probability below 0.5. For a positive
training label the gradient uses `-sigmoid(-z)`, retaining small errors
and symmetry between opposite scores with opposite labels.

Log loss clips probabilities to `[1e-9, 1 - 1e-9]` without changing reported
probabilities or decisions. Precision is null when there are no predicted
positives. Recall is null when there are no actual positives. Only undefined
metrics include their corresponding `precision_reason` or `recall_reason`.

Scores and weight gradients use float64. The estimator screens individual sums
for rounding risk, including cancellation near the decision threshold. It
recomputes flagged sums with exact products before rounding once to float64.
Rescale features if a sum falls outside the representable range. This local
check does not bound error across training iterations.
Changes in rounding can affect fitted weights and near-tie decisions.
For consistent comparisons with earlier runs, refit and rescore using
the same implementation.

## Evidence

- [`test_classification.py`](tests/unit/test_classification.py) checks gradient
  steps, single-row and batch predictions, input validation and fitted models.
- [`test_metrics.py`](tests/unit/test_metrics.py) checks numerical range,
  undefined scores, paired resampling and percentile ranks.
- [`test_uncertainty.py`](tests/unit/test_uncertainty.py) checks whole-unit
  resampling, per-row weighting, replay and unavailable bounds.
- [`test_regression.py`](tests/unit/test_regression.py) covers synthetic
  ElasticNet fit and evaluation, score reporting and the missing-XGBoost error.
- [`test_xgboost.py`](tests/unit/test_xgboost.py) checks batch scoring and
  validation with a simulated backend. A model round trip runs when the
  optional dependency is installed.
- [`research-analysis/test_tabular_cli.py`](../research-analysis/tests/unit/test_tabular_cli.py)
  exercises the package through synthetic logistic-classification and
  ElasticNet-regression lifecycles.
- [`research-core/test_tabular_transaction_cli.py`](../research-core/tests/unit/test_tabular_transaction_cli.py)
  exercises the integrated local model workflow.

## Limitations

- The public examples cover small synthetic classification and regression
  problems, not broad model selection or production prediction.
- No registry, inference service, deployment API, experiment tracker, or model
  monitoring system is implemented.
- LDA, SVM, nonlinear decoding, AutoML, and arbitrary estimator compatibility
  are not current support claims.
- Split construction and leakage prevention remain analysis responsibilities.
- Crossnobis and RDM mathematics remain in `research-analysis`.
- Package-level Python interfaces are alpha and no unified stable SDK is
  claimed.

See the [repository overview](../../README.md),
[architecture](../../ARCHITECTURE.md),
[capability matrix](../../docs/capabilities.md), and
[tabular guide](../../docs/analysis-workflows.md#tabular).
