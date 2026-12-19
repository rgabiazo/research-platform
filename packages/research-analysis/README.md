# research-analysis

`research-analysis` provides leakage-safe tabular preparation, generic
statistics and association contracts, publication-table handoffs, and
protocol-neutral MVPA mathematics.

## Current status

This is an unreleased `0.1.0a1` source-checkout alpha for Python 3.11 and 3.12.
Its package CLI and Python modules are advanced interfaces beneath `rp`, not a
stable unified SDK.

The capability matrix currently identifies bounded synthetic tabular workflows
and one checked-in local materialized-pattern crossnobis workflow as runnable.
Other analysis, publication, imaging, and external-runtime claims remain limited
to their exact classifications in the
[capability matrix](../../docs/capabilities.md).

## Responsibilities

`research-analysis` owns:

- deterministic split manifests and random, binary-stratified, and
  binned-continuous split strategies;
- training-only fit and later application of numeric standardization;
- package-level classification and regression orchestration through
  `research-ml`;
- overall and grouped summaries, correlation, linear models and one-way ANOVA;
- bounded generic association calculation, QC, multiplicity, and supplied-result
  contracts;
- no-write publication-table handoffs;
- protocol-neutral pattern, cross-validation, distance, crossnobis, summary,
  and RDM-shaped data contracts.

It does not own:

- tabular storage backends or merge behaviour, which belong in `research-io`;
- estimators and metrics, which belong in `research-ml`;
- image loading, pattern extraction, or neuroimaging semantics;
- BIDS path and derivative naming;
- figure and report rendering;
- scheduler, transfer, or remote execution behaviour;
- project-specific scientific choices.

## Source-checkout use

Use the repository [quickstart](../../docs/onboarding/quickstart.md) to install
the coordinated workspace. `research-analysis` has no standalone console-script
entry point; its package CLI is invoked as:

```bash
python -m research_platform.analysis.cli --help
```

The base package depends on `research-ml` and on `research-utils` for text
helpers, atomic writes, hashing, and output-path checks. Multiple regression
and partial correlation load NumPy on demand. The required scikit-learn
dependency of `research-ml` supplies it. If NumPy fails to load, check the
workspace installation. The optional
`rsatoolbox` extra specifies NumPy and `rsatoolbox>=0.3,<0.4` for the guarded
crossnobis adapter. The native reference distance implementation does not
require that extra.

## Statistics without a project

Use a CSV or tab-delimited TSV or TXT file with a header and a new output
path. Use distinct nonblank headers and full-width records with at least
one nonblank cell per record. The example describes a measurement by site.

```bash
python -m research_platform.analysis.cli stats grouped_summary \
  --table measurements.csv --outcome response --group site --output by-site.json
```

In Python, pass named rows to `research_platform.analysis.statistics.grouped_summary_report`
with `outcome` and `group`. Replace `mixed_effects_report` or the old
`mixed_effects` command with this descriptive summary and remove predictors.
Neither fits a mixed model. For separate overall summaries, use
`summary_table_report` with `columns`, or repeat `--column` with `stats summary_table`.
The report's `columns` list defines the order, regardless of JSON object ordering.
Keep column names exact. Use `--x=-sensor` or `--column=-sensor` for a leading dash.

Each included row has equal weight. `n` counts rows. `n_total` counts all
input records and `n_used` counts eligible records, separately by column
for `summary_table`. These reports have no declared unit key. Participant
and repeat counts are null and `independence_assessed` is false, even if
a column looks like an identifier. A person ID does not
aggregate rows or adjust uncertainty for repeated observations. Choose the
unit of analysis first. Blank values are omitted independently by column
for overall summaries. Grouped summaries omit rows missing either the outcome
or group and preserve nonblank group text exactly. An empty column has
`n = 0` and null statistics. With no complete rows, a grouped summary has
`n = 0` and `groups = {}`. One observation has no sample SD. For two or more, `std`
uses the sample denominator `n - 1`. Rescale if a nonzero mean or sample SD
would round to zero or overflow.

`stats correlation` defaults to Pearson and needs at least two complete
pairs with both variables varying. All selected nonblank numeric cells must
convert to finite binary64 values without rounding a nonzero input to zero.
Distinct inputs can round to the same float before calculation, especially
at large offsets. Spearman ranks use the original decimal values and average
ties. For Python floats, ranking uses the shortest round-trip decimal spelling.
It cannot recover precision lost before input. A nonzero correlation that would
round to zero raises an error.

`stats linear_model` and `linear_model_report` fit ordinary least squares
with an intercept. Use a linear, additive relationship and distinct
columns for the outcome and predictors. The label `intercept` is reserved
in the coefficient mapping. The only fit results are the complete row
count `n` and descriptive `coefficients` in the original units, regardless
of residual degrees of freedom. At least one row per coefficient is
required. Equality leaves no residual variance estimate. With a full-rank
design, a constant outcome gives zero slopes.

With one or two predictors, regression computes coefficients from exact
centered products of the binary64 inputs. With two or more predictors,
and for every partial correlation, NumPy least squares checks numerical
rank before reporting a fit. Predictors are centered and scaled to unit
root mean square. Each response is centered and scaled separately.
The condition number `k` is the ratio of largest to smallest singular
value of the scaled predictor matrix.
Fits above `1/sqrt(eps)` (67,108,864 for binary64 machine precision `eps`)
fail with `ill_conditioned_design` in association QC. Check the complete
rows for constant or nearly redundant columns. Numerical checks cannot
establish that a design is scientifically appropriate. Precision can be
limited for small slopes and intercepts far from the observed predictor
range. The intercept is the fitted outcome when every predictor is zero.
Centering predictors changes this reference point.

The direct fit withholds the whole report if any coefficient, including
the intercept, would overflow or a nonzero coefficient would round to
zero. Change the measurement units and retry. A nonzero subnormal value
can be reported, with limited precision. Adjusted regression converts
only the primary slope for reporting.

With three or more predictors, let `s` be the larger of the scaled slope
vector norm and the scaled response root mean square. The solver checks
for small coefficients that could be obscured by rounding.

- For `k <= 32`, a scaled slope of magnitude at most `sqrt(eps) * k² * s`
  triggers individual checks.
- For `k > 32`, the solver makes one QR correction. A remaining
  correction norm above `32 * eps * k * s` fails. Individual checks apply
  if any slope magnitude is at most `sqrt(eps) * s` before or after the
  correction, or if a remaining change exceeds `sqrt(eps)` times that
  slope's magnitude.

The small-magnitude checks also apply to the scaled intercept, replacing `s` by
`abs(v) + (1 + norm(u)) * s`. Here `u` and `v` are the predictor and
response means divided by their respective scales. This checks for
cancellation when restoring the intercept. A reported coefficient in
input units also triggers checks if its magnitude is at least half the
largest finite value or is positive and at most the smallest normal value.

Individual checks use exact means and centered products of predictors
and residuals, with up to four extra QR corrections. Dividing the norm
of these products by the smallest singular value squared gives a slope
error estimate. Multiplying by `norm(u)` gives the intercept error
estimate. Each must be at most `sqrt(eps) / 2` times the corresponding
reported coefficient magnitude. Near the range limits, the estimated
error in input units must also be at most half the distance to the
rounding boundary for zero or overflow. An adjusted regression reports
only the primary slope, so it requires this precision only for that slope.

To verify a possible zero, the solver rounds the other slopes in input
units and checks that all centered products vanish exactly. It can also
resolve a predictor orthogonal to every other predictor directly.
An unresolved fit gives `unstable_coefficients` in association QC.
Check measurement precision and whether other predictors explain nearly
all the variation. Center predictors near observed values if the intercept
is poorly resolved. The checks can withhold a genuine zero when other
slopes cannot be represented exactly. They cannot guarantee relative
accuracy.

`stats anova` and `anova_report` use complete outcome and group pairs for
one-way ANOVA. Use independent observations with a common within-group
variance. The classical F reference distribution also assumes normal errors.
The report gives F and degrees of freedom without a p-value.
For `k` observed groups and `n` complete rows, `df_between` is `k - 1`
and `df_within` is `n - k`. Both must be positive. A group with one
observation contributes its mean but no residual degrees of
freedom. If no group has variation, check the labels and outcome precision
or use `grouped_summary` to describe the data.

ANOVA uses unrounded group sums of the binary64 observations and rounds
the final F once. With positive pooled variation, exactly equal group means
give `f = 0`. Means that look equal after rounding can still give a positive
F. Use the original rows to check or reproduce the result.

Group summaries must also be reportable. If a mean or sample SD would
overflow or a nonzero value would round to zero, try rescaling all original
measurements by the same nonzero factor. This preserves the mathematical F,
so it cannot fix a positive F that would itself overflow or round to zero.
See the [managed statistics guide](../../docs/analysis-workflows.md#statistics-from-one-table)
for project settings and local report checks.

## Tested tabular example

The checked-in 24-row synthetic feature table supports a deterministic
binary-stratified split:

```bash
python -m research_platform.analysis.cli split create \
  --table datasets/ds-derivatives-example/derivatives/features/project-pilot-tabular/toy_features.tsv \
  --target-column binary_target \
  --objective new_groups --unit-column level_id \
  --output artifacts/package-doc-example/analysis/split.json
```

The package tests continue this exact table through training-only
standardization, application, logistic classification, and evaluation with an
explicit ordered predictor list. A separate test follows the continuous target
through a random whole-level split, standardization, ElasticNet training, and
evaluation. The primary integrated execution path remains the `rp` tabular
workflow described in the [quickstart](../../docs/onboarding/quickstart.md).

## Inputs and outputs

Tabular inputs are explicit rows or delimited tables, target columns, ordered
predictor columns, split manifests, and analysis settings. Outputs include
split and preprocessing manifests, transformed tables, model/evaluation
documents delegated through `research-ml`, statistics rows, QC and provenance
rows, and publication-table-compatible handoffs.

The tabular CLI and `write_split_manifest` require an unused output path.
If a script reused a filename, choose a fresh name or run directory for
each invocation. Existing files and links, including input aliases and
dangling symlinks, are preserved. JSON output rejects NaN and infinities.

Use a trusted, stable directory on a filesystem that supports hard links.
Analysis writes a private temporary file in that directory, closes it,
then creates the requested name with a hard link. The output retains
owner-only permissions on POSIX systems to protect research data. If
linking fails, choose a compatible destination. If cleanup fails after
publication, check the reported output and temporary paths before retrying.
This applies to one file at a time. Local `rp` runs manage their own
multi-file transactions.

### Tabular split manifests

Declare `objective` and `unit_column` in `create_split_manifest` or use
`--objective` and `--unit-column` with `split create`. Each unit ID must
be printable text without padding. Exact Unicode, case and leading zeros
matter. Keep this column separate from predictors, the target and the
generated `split_set`. Each row needs an observed nonblank target.

- `independent_rows` requires one row per unit. Within each stratum the
  seeded shuffle reserves the rounded test fraction, clamped to leave at
  least one row on each side. Rounding uses ties to even. Binary splits
  stratify by the two exact target classes. Binned splits rank finite
  outcomes in ascending order, breaking ties in input order, then use
  equal-width rank intervals (default five bins). Each stratum needs at
  least two rows.
- `new_groups` keeps whole units together. With `G` units the test size
  `T` is the rounded test fraction of `G`, clamped to `1…G−1`. Random
  selection shuffles sorted IDs. Binary stratification groups units by
  profile (one class only, the other only, or both). For profile sizes
  `nᵢ` it chooses test counts `xᵢ` minimizing `Σ(G xᵢ − T nᵢ)²` subject
  to both classes on both sides. Ties and selection within profiles use
  the seed. An infeasible split fails. Row totals and class proportions
  can differ across sets. Use random selection for grouped regression.

Only `stratified_binned` accepts `stratify_bin_count` in Python or
`--stratify-bin-count` on the CLI. For other strategies, omit the argument
entirely, even when a script previously passed the default of five.

Random selection uses a single stratum. The default seed is 23 and the
default test fraction is 0.25. Choose independent, exchangeable units
within strata. Check for undeclared dependencies. These splits do not
test forecasting.

Each zero-based row index appears exactly once in the sorted `train_rows`
or `test_rows`. When rows are supplied, validation repeats the allocation
and checks the assignments and counts. Raw inputs must match the complete
table digest. Prepared inputs retain the unit and target columns and
must match the plan at training and the model at evaluation. Checking
prepared data alone cannot verify a raw table that was never supplied.

Unbound and version 1 splits support inspection without rows only. The
loader treats a missing legacy `split_strategy` as `stratified_binary`.
Recreate the split, refit preprocessing, regenerate features and retrain.

### Table and split identity

Each digest uses SHA-256 over compact UTF-8 JSON with sorted object keys,
literal Unicode and no spaces between fields. Each record ends in LF.

- `table_sha256` starts with `research-platform:tabular-table:v1` and LF,
  followed by a JSON array of column names and one array of text cells
  per row in their original order. This includes IDs, blank cells and
  unused columns. Preserve exact text, including whitespace and leading
  zeros. Python callers must supply ordered dictionaries with matching
  keys and text values.
- `split_sha256` starts with `research-platform:tabular-split:v2` and LF,
  followed by the manifest object excluding `table_path` and
  `split_sha256`. The object includes `schema_version` (2), `kind`,
  `table_sha256`, row count, objective, unit column, target, split settings,
  ordered index lists and train/test counts of rows and units. Binary
  stratification also records row counts by class and mixed-unit counts.
- `prepared_table_sha256` uses the table format above for the expected
  standardized table, including unchanged cells and the final `split_set`
  column. Fitting computes means and population standard deviations on
  training rows only, then transforms every row to calculate this digest.
- `plan_sha256` starts with `research-platform:tabular-plan:v1` and LF,
  followed by the plan object excluding `table_path` and `plan_sha256`.
  It covers the target, unit column, ordered predictors, fitted statistics, source,
  split, expected prepared table, version and kind.
- `model_sha256` starts with `research-platform:tabular-model:v1` and LF,
  followed by the full model excluding `table_path` and `model_sha256`.
  It covers `schema_version` (1), estimator kind, settings, fitted
  parameters, training metrics, target, ordered predictors and input
  digests. `plan_sha256` is null only for original tables.

Relocation or conversion between CSV and tab-delimited files preserves
identity when the parsed table stays identical. An optional expected file
SHA-256 checks the exact bytes before parsing. These checks detect changes
but cannot authenticate a manifest or guarantee independent observations.

Supply ordered `--feature-columns` to `prep fit` and to training commands
using original tables. Repeat `--feature-columns` to extend the ordered list
without duplicating names. Supply each scalar option only once in split,
preprocessing, logistic, regression and statistics commands. When applying a plan
with a split, the source, split and prepared values must match.
Without a split, application checks
the plan and accepts compatible new rows without assigning labels.

Each predictor's exact training mean is computed from finite binary64
values and stored as a reduced fraction. `center_numerator` and
`center_denominator` are decimal strings. The denominator is positive.
`mean` is rounded for display and can round to zero. `std` is the
population standard deviation (divisor *n*). `scale` equals `std`,
except that constant training values have `std` zero and `scale` one.

Projection subtracts the exact center and divides by the stored scale,
rounding the score once to binary64. Reading the decimal output recovers
that score exactly. A nonconstant training predictor needs a standard
deviation of at least `sys.float_info.min` (about 2.23 × 10⁻³⁰⁸).
Rescale and refit if a score overflows or a nonzero score rounds to zero.
Representable subnormal scores are preserved. Refit older plans missing
these statistics or digests, regenerate features and retrain.

For `model train` and `regression train`, omit `--plan` for the exact
original table. Supply `--plan` for prepared tables with a final
`split_set` column. Optionally verify the plan file with
`--expected-plan-sha256`. Prepared training uses the plan's ordered
predictors when omitted and checks the entire table against the plan.
Before local publication, `rp` uses `validate_tabular_preparation` in
`research_platform.analysis.prep` to reproduce the split and plan from
the reviewed input bytes and compare them with the staged outputs.

### Fitting and evaluating a partition

For binary workflows, `research_platform.analysis.prediction.validate_tabular_inputs`
checks the source bytes, predictor values and requested split without fitting.
Supplying logistic `model_settings` also checks the learning rate and iteration
count for that training split and returns the resolved positive label.
If supplied, `kind` must be `logistic_regression` and `feature_columns`
must match the requested order. The optional `check_copied_cell` callback
receives the text, column name and one-based row number of each cell copied
unchanged, including target labels.

Use `fit_partition_model` and `evaluate_partition_model` from
`research_platform.analysis.prediction` for the same checks in Python.
Both take ordered text `rows`, a `split_manifest`, `target_column` and
`table_path`. For fitting, supply the estimator `kind`, its settings,
and either `feature_columns` or the fitted `plan`. Only training rows
enter the estimator. All predictor and target cells must be valid,
including held-out cells.

For logistic regression, both classes must occur in training. Only the
exact ASCII pair `0` and `1` has a default positive class (`1`). Set
`positive_label="0"` to reverse it. For other labels, supply the exact
positive text at fit time, for example `positive_label="case"` in Python
or `--positive-label case` on `model train`. Unicode, case, internal spaces
and numeric-looking text are preserved. Remove missing codes before
splitting. Labels cannot be blank, padded, contain control characters
or line breaks, or be signed or unsigned NaN, Inf or Infinity in any case.

The logistic model digest covers `positive_label` and `negative_label`.
Evaluation verifies these against the training classes and copies both to
the report. Predictions use 1 for positive and 0 for negative. A reported
positive-class probability of 0.5 or higher predicts 1, including values
that round to 0.5. The [logistic calculation](../research-ml/README.md#binary-logistic-regression)
preserves small differences near this threshold. Rounding changes can
affect the fitted weights and predictions. Retrain models missing the
class labels. For comparisons across versions, rerun cross-validation,
training and evaluation with the same implementation.

Classification reports set `metrics.precision` to null with
`precision_reason="no_predicted_positives"` if no row is predicted positive.
With no positive test labels, `recall` is null with
`recall_reason="no_actual_positives"`. Reasons appear only for undefined
metrics. A defined metric can be zero.

For evaluation, pass the fitted `model` and its `task` (`classification`
or `regression`). The model identifies whether to use the original
or prepared table. Evaluation requires the same split and ordered table
and scores only test rows. The report carries `model_sha256`,
`split_sha256`, `plan_sha256` and `input_table_sha256`. The input digest
uses the table format above, including labels for prepared inputs.
Retrain older models without this binding.

For both tasks, `predictions[].row_number` is the zero-based index in
the full input table, excluding the header. Predictions follow table
order. Regenerate
earlier reports that numbered the test subset from zero. Standalone ML
evaluators still number rows within the batch supplied by the caller.

Read `uncertainty` for row-weighted 95% percentile intervals from the
[unit bootstrap](../research-ml/README.md#fixed-prediction-intervals-for-independent-units).
With fixed predictions, resample test units within their original split
strata. The report names strata `all`, `bin-1` and so on, `mixed` or
`class:` followed by the JSON-encoded class text. `absent_strata` lists
source profiles missing from the holdout. The intervals condition on
represented strata and exclude fitting and split uncertainty. Inspect
`reason` for null bounds, including strata with a single test unit.
Accuracy uses 1,000 draws and seed 23. For regression the same defaults
apply to MAE and MSE. Override them with `--bootstrap-iterations` and
`--bootstrap-seed`. R² remains a point estimate with null interval bounds
and `r2_ci_reason` set to `not_requested`.

Before publishing, local `rp` training repeats the logistic fit using the
verified prepared rows and reviewed settings, including the positive label.
It checks the model digest and the portable `outputs/features.tsv` reference.
For local logistic evaluation, `validate_tabular_evaluation` scores the
saved model again from the verified input bytes and compares every
report field, including JSON types, before publication.

For generated SLURM logistic commands, `plan_tabular_inputs` takes the
source bytes and the planned prepared table path. It uses the same split
for label selection and standardization within that snapshot. It returns
the resolved positive label and a training digest covering the split, training-only
standardization, prepared table and its run-specific path, ordered
predictors, target and estimator settings. When given an external split,
`fit_standardization_plan` independently verifies it against the source rows.

Core supplies the training digest to
training and evaluation for a SLURM training plan. Evaluation uses the
preprocessing digest recorded in the model without opening `prep.json`.
For a locally committed model, Core instead supplies the three file digests
from the training receipt. The portable model digest still excludes the
table path. See [SLURM planning limits](../../docs/analysis-workflows.md#slurm-tabular-training-and-evaluation-plans).

### Cross-validation within the training set

Use `research_platform.analysis.cross_validation.cross_validate_partition_model`
with the original text `rows`, version 2 `split_manifest`, `target_column`,
`table_path`, estimator `kind`, ordered `feature_columns`, integer `folds`
and the estimator's training options. Choose the positive label just as
for fitting. Supply `standardize=True` to fit a fresh population
standardizer for each training complement. Raw predictors are the default.
Use the [package commands](../../docs/analysis-workflows.md#cross-validation-within-the-training-set)
for the corresponding CLI workflow.

Only the split's training rows enter the folds. Unit IDs are sorted before
shuffling. The fold seed is `random.Random(f"folds:{seed}").getrandbits(53)`
using the outer split seed. Regression assigns shuffled units cyclically,
including for a binned outer split. Classification places mixed units
between the two shuffled single-class blocks before cycling. Every
validation fold and its complement must contain both classes. An infeasible
fold count fails without retrying.

Each entry in `predictions` names the original zero-based `row_number` and
one-based validation `fold`. Read `metrics` for scores pooled over rows.
The `folds` list records training and validation row and unit counts,
scores and any fitted standardization statistics. For a singleton or
constant validation target, R² is null with a reason. The report includes
the actual estimator settings, both seeds and the table and split digests.
It contains no fitted models or intervals. Prespecify the analysis, then
refit on the entire training set before using the final test set once.

### MVPA inputs and outputs

MVPA inputs are already prepared numeric pattern vectors with explicit
condition, grouping, and cross-validation labels and optional noise values.
Outputs are package-owned distance estimates, long-form distance rows,
summaries, QC, and provenance. The package does not extract vectors from images.

The checked-in runnable MVPA example is limited to synthetic, materialized
prepared vectors and local crossnobis. It is not evidence for real-data
analysis, image extraction, HPC execution, publication rendering, or a
supported RDM-export workflow.

## Direct MVPA distance inputs

In `PatternDataset` and `pattern_dataset_from_rows`, give each observation
a unique `pattern_id` across all conditions and folds. Repeated measurements
of one condition in the same `cv_unit` keep that unit and get distinct
pattern IDs. The native engine averages them within that cell. Remove
accidental copies before assigning IDs.

Use nonblank text without surrounding whitespace for labels and feature
names. Convert numeric IDs to consistent text upstream. In a generic
`PatternDataset`, each observation's `cv_unit` is a literal fold label.
For manual diagonal crossnobis, supply one `ManualCrossnobisRun` per run
with a unique `run_id`, including excluded runs. Here `"run-01"` and
`"01"` identify the same run, distinct from `"1"`. Verify independence
from the study design.

When overriding `DistanceRequest` defaults, pass `CrossValidationSpec` and
`NoiseNormalization` objects. By default each CV unit needs all conditions.
Use `CrossValidationSpec(require_balanced_units=False)` to let native
crossnobis use only complete units for each condition pair.
Check `estimate.context["cv_labels"]` for the contributing units in
first-seen order. Each pair needs at least two units and must meet
`minimum_units`. Supply `condition_order` to control pair order.

`compute_mvpa_distances_from_prepared_groups` defaults to `native_reference`.
The optional `rsatoolbox` engine requires explicit selection and balanced
units. Both sum over aligned features. The manual estimator centers each
normalized run difference and divides by retained feature count. See
[distance conventions](../../docs/mvpa-crossnobis.md#distance-conventions).

Direct native Euclidean distance and correlation distance (one minus
Pearson's r) compare condition means. Each available unit for a condition
gets equal weight. Correlation is undefined for a constant mean vector.

Pass feature names and condition order as sequences. Keep `pattern_id`,
`condition_id` and `cv_unit` out of `feature_columns`. Supply integer counts,
boolean flags and finite real features or numeric text. Conversion rejects
overflow and nonzero values rounded to zero. Manual inputs can also use
explicit NaN or infinity for the estimator's feature mask.

Direct manual estimation excludes configured and event-ineligible runs
before pooling noise. By default a finite negative variance fails, while
a zero in one run is allowed if the pooled variance is positive. A nonfinite
value or a zero pooled variance removes that feature across all eligible
runs. Select `noise_nonpositive_policy="drop_features"` to remove a feature
for any nonpositive variance. Centering requires at least two retained
features, even when `min_valid_voxels=1`. Prepared strict mode requires
positive finite variances in each eligible run.

### Building an RDM from estimates

Pass `DistanceEstimate` values to `rdm_long_rows_from_estimates` or
`rdm_wide_rows_from_estimates`. Use one metric, engine, normalization and
original feature space per matrix. Supplied `context["cv_unit"]` types
must agree across the matrix. Without a type, manual estimates use run
identity and other estimates compare fold labels literally.
Supplied feature widths refer to the retained features. For pair-specific
masks, give the original width in
`original_feature_count` or include the dropped count with the retained
width. Keep the original estimates to inspect each mask.
The `manual_diagonal_crossnobis_v1` engine requires crossnobis, diagonal
normalization and at least two retained features. A supplied manual
`estimator` in the context must match `engine_name`. Optional
`run_pair_details` must cover every unordered pair of contributing
units once. Keep both `run_id_i` and `run_id_j` in each record.
Keep the original manual distance at full precision. A supplied
`context["crossnobis"]` and a sole pair's reported distance must match it.
Complete numerical reports for multiple pairs are checked against the
aggregate with allowance for independent binary64 rounding. Supply
the retained width to check the scale of reported dot products.
See the [MVPA guide](../../docs/mvpa-crossnobis.md) for TSV evidence
and rounding checks.

Supply at most one estimate per unordered pair. Crossnobis can be negative.
A supplied CV count needs at least two units for each crossnobis pair.
The long rows retain a `cv_unit_count` supplied in the estimate or its
context. Both counts must agree when present. The `cv_labels` column
holds the supplied labels as a tuple or `None` if unavailable. Euclidean
distances must be nonnegative and correlation distances must lie in [0, 2].

Use distinct, exact text IDs in `condition_order` or omit it for first-seen
order. The wide matrix reserves `condition_id` for row IDs. Its diagonal
is zero. Explicit self-distances must be zero and appear once in long
output. Missing pairs have two symmetric `None` cells and no long row.

## Preparing MVPA rows in Python

`prepare_mvpa_pattern_row_groups` accepts mappings. Use nonblank text
without surrounding whitespace for condition, CV and grouping labels.
Convert numeric identifiers to text. For string enums whose printed name
differs from their text, pass the underlying `.value`. Omit `pattern_id`
to generate one from the source row index. A supplied ID must be valid
and unique within its group, including alongside generated IDs.

Set `cv_unit` to `run` (default), `session`, `subject` or `custom`.
These read labels from `run_id`, `session_id`, `subject_id` and
`cv_unit`, respectively. Setting `cv_label_column` changes only the
source column. Run, session and subject labels allow one optional
`run-`, `ses-` or `sub-` prefix respectively. Use one spelling per unit
within each group, without whitespace. Mixing `ses-01` and `01` fails
session QC. Repeated rows may share the same label. Custom labels
are literal. Pair context records the type in `cv_unit` and preserves
the contributing labels in `cv_labels`.

Omitting `usable` includes the row. Supply a boolean or case-insensitive
text (`true`/`false`, `yes`/`no`, `y`/`n` or `1`/`0`). False excludes
the row before feature validation. Invalid flags fail QC. Only rows with
a true or omitted flag determine the default grouping columns. Omitting
`group_by` or passing `None` retains historical inference from the known
column names, such as `subject_id` and `session_id`. It emits a Python
warning and records the same warning in the result. Inference can pool
independent units when identifiers change, for example from `subject_id`
to `participant_id`. Specify the intended grouping columns explicitly.
Pass `group_by=()` or `[]` for deliberate pooling. Provenance records
`grouping_source`, `declared_group_by` (`None` for inference), and the
effective `group_by`.

For new unattended Python analyses, enable `require_explicit_grouping=True`.
Supply the researcher's fresh explicit scientific choice of grouping fields
or deliberate pooling. Reuse an independently approved declaration only after
fully revalidating the current inputs and study design upstream. Strict mode
checks that an explicit declaration is supplied. Scientific intent still
requires the researcher's judgment or that independent approval and revalidation.
Prior approval or saved results alone do not establish current intent. In the
[managed configuration](../../docs/mvpa-crossnobis.md#new-project-lifecycle),
declare ordered nonempty grouping columns or `distance.cross_validation.pool_rows: true`.
New scaffolds carry `distance.cross_validation.require_explicit_grouping: true`.
Use `--require-explicit-grouping` on each unattended managed doctor, plan and
run command. The managed plan distinguishes omission from deliberate pooling
with `grouping_intent`, even when its serialized grouping column list is empty.
Managed YAML rejects empty lists and null grouping declarations. Never pass a
raw empty serialized list into Python row preparation. Execution records the declared intent and the actual effective columns. The
standalone Python API retains the distinction between `None` for inference
and an empty sequence for deliberate pooling.

The same boolean forms for row flags work for
`mean_centering_applied`. Supply ordered finite real features
or numeric text. Optional counts accept nonnegative integers or decimal
digit strings. Blank count cells mean missing. If both `event_count`
and `n_events` give counts, they must agree.

When constructing `PreparedMvpaPatternGroup` directly, give each group a
unique ID and a unique mapping of grouping columns to values. Use
`group_by=()` and `group_key={}` for one ungrouped analysis. Each row
needs the same key and CV unit as its group, a distinct nonnegative integer
source index and the declared feature width. Use integers for counts.
List all observed CV labels and condition IDs exactly once. The order
of `condition_ids` controls pair order. Supplied voxel orders, index hashes,
`feature_space_id`, `roi_definition_id` and producer centering declarations
must agree within a group. A scope of `none` means no centering.

Identity normalization ignores noise. For diagonal normalization supply
ordered, positive finite `noise_values`, boolean `noise_usable=True` and
a `noise_voxel_index_hash` matching both row and group voxel hashes.
Use an integer `noise_feature_count` equal to the pattern width on
caller-built rows. Preparation infers an omitted count from the vector.
Valid optional `noise_status` values are `ok`, `warning` and `usable`.
On raw mappings, supply `variance` if declaring `noise_value_kind`.
These three statuses and the variance kind accept mixed case.
When declaring `noise_voxel_order`, `noise_feature_space_id` or
`noise_roi_definition_id`, supply the same label in the corresponding
pattern field without the `noise_` prefix.

Prepared manual `drop_features` also accepts finite vectors containing
nonpositive values with `noise_usable=False` and the exact lowercase status
`noise_status="nonpositive_noise_values"`. Regenerate older unusable
rows missing the status. All contributing observations in a run must
agree on one vector, even across disjoint pairs. See
[distance conventions](../../docs/mvpa-crossnobis.md#distance-conventions)
for pooling and feature selection.

The native and manual estimators retain exact means of the binary64
observations within each condition and CV unit. They also retain exact
variance means. The optional `rsatoolbox` adapter passes these means as
floating-point values.

In `compute_mvpa_distances_from_prepared_groups`, the default
`require_balanced_condition_cv=None` requires all selected conditions in
each selected unit for native and `rsatoolbox` distances. Manual diagonal
matches units separately for each pair. Set `True` for balanced coverage
or `False` for pairwise matching with native or manual diagonal. Each
pair must meet `minimum_cv_units` (at least two). Use `condition_pairs`
to request distinct unordered pairs. Results follow `condition_ids` order.

Each entry in `threshold_sweeps` adds a simultaneous constraint. Supply
nonnegative integer minima or decimal digit strings. Use unique threshold
and pair IDs. Omitted threshold IDs default to `threshold-1`, `threshold-2`
and so on by position. Sweeps accept `id`, `min_events` and
`min_observations`, with aliases `name`, `min_events_per_condition` and
`min_observations_per_condition`. Aliases must agree. A `min_events` rule
requires a known count even at zero. Both entry points remove failing
rows before pooling. At distance computation, `min_observations`
counts each condition's remaining rows in units shared by the pair.
Repeated measurements contribute to the count and share a cell mean.

Pass the corresponding `preparation_qc_rows` to retain earlier exclusions.
Omitting a new event minimum keeps the prepared subset. If changing the
minimum could restore an excluded row, prepare the original rows again.
The distance API can detect conflicts only from supplied records.
QC `source` distinguishes earlier exclusions from filtering during distance
computation.

Check `context["pattern_ids"]`, `context["observation_counts"]` and
`context["cv_labels"]` for the observations behind each distance.
`excluded_pattern_ids` and `excluded_cv_labels` describe unmatched or
unusable units after event filtering. See threshold QC for event exclusions.

Check `errors` from preparation and distance computation before using
results. Invalid rows or groups can leave other results available. Group
checks cover every supplied row even when requesting a subset of pairs.

## Descriptive MVPA distance summaries

In `research_platform.analysis.mvpa`, `distance_summary_rows_from_estimates`
and `distance_summary_rows_from_long_rows` summarize all rows together
unless given `group_by`. Pass a complete distance result to
`summarize_prepared_mvpa_distances` to retain upstream failures, warnings and
exclusions. Its default grouping keeps `group_id`, both condition IDs,
metric, engine and normalization method separate. Use `group_by=()` for
one overall summary. Check warnings if that combines methods.

Give each field one kind of label across rows (nonblank text, number or
boolean). Optional labels can be `None`. Integral numeric labels become
integers. Keep identifiers with leading zeros as text. Fields repeated in
`group_key` and the row must agree. Reserve `n` and the five summary value
columns for output.

Supply finite real distances as numbers in mappings. `DistanceEstimate` and
`PreparedMvpaDistanceRow` also parse numeric strings using Python's `float`
syntax. Conversion to binary64 rejects booleans, complex values, durations,
overflow and nonzero input rounded to zero.
Rescale distances if the mean rounds from nonzero to zero, sample SD
overflows or a varying group's SEM falls below the normal binary64 range.

Each valid row has equal weight. The [summary columns](../../docs/mvpa-crossnobis.md#complete-v1-output-inventory)
describe rows without assuming independent participants. For `n = 1`, sample
SD and SEM are `None` (empty TSV cells). Update readers that expect zero.
An empty overall summary has `n = 0` and all other values missing.

Check `errors` before using prepared summaries. Row failures can leave
diagnostic summaries of the valid rows. QC reports zero-based row indices
and provenance counts valid and invalid inputs. Summary QC retains
upstream records, including successes (`ok`). A success adds no warning.
A record marked both `ok` and unusable fails QC.
An unexecuted source, mixed label types or an out-of-range result
suppresses all summaries.
`prepared_mvpa_distance_summary_rows` raises on failed QC.

## Generic subject inference

Use `research_platform.analysis.subject_inference.summarize_subject_level_inference`
for the equally weighted mean of independent participants in each observed
group. Give distinct `subject_column` and `value_column` names. Use
`group_columns` to separate incompatible measures, conditions and populations.
Requested group and effect labels, measures and nulls must each be present
and constant within a group. A requested `measure_column` takes precedence
over `measure`. Mixed descriptive metadata generate a warning.

Choose a single type for each participant, group, label and family field.
Use nonempty text without tabs or line breaks, or use finite integers and
binary floats. Numeric `1` and `1.0` coincide, as do signed zeros. Trimmed
text preserves leading zeros, so `002` and `2` are distinct. Convert mixed
types consistently before analysis, checking aliases against the original
identifiers. Apply the same conversion to the optional `expected_subjects`
roster, which must contain unique identifiers. Check `missingness_rows` for missing
and unexpected participants. The default `missing_unit_policy="report"`
describes coverage. To require exactly the same participants in every observed
group, set `missing_unit_policy="strict"` and pass a nonempty roster after
prespecified exclusions. A mismatch withholds the group's raw test and
leave-one-out results. For new studies that require both the intended
participants and hypotheses, use `missing_unit_policy="strict"` with
`expected_subjects` and `planned_groups`. Also supply `fdr_family_columns`
drawn from `group_columns`, or `()` for a single correction family.
In report mode, losing a participant with a contrary result can make the
evidence look stronger.
Substituting another participant with the same value can leave the count
and estimate unchanged. Without a hypothesis plan, losing an entire
group can reduce the number of tests included in the adjustment.

Duplicate participants fail a group by default.
Choose `duplicate_subject_policy="mean"` only for comparable repeats with
appropriate coverage. It averages all supplied repeats within participant,
reports repeat counts in QC and gives each participant equal weight.
Enter decimal measurements and nulls as decimal text or `Decimal` and
exact rational values as `Fraction`. Each float uses its shortest
round-trip binary64 decimal spelling. This treats `0.3` as three tenths.
For an exact binary measurement, pass `Fraction.from_float(x)` for each
such value, including the null if applicable. These rules apply per
value, including mixed inputs. Values must be finite and in the reporting
range. The chosen ratios remain exact through participant averaging,
centering, sign comparisons and resampling. A tie means equality on this
scale. There is no tolerance around the observed contrast.

Changing units by a common positive factor preserves sign counts if
the values and null are rescaled exactly. Arithmetic on floats can
change their decimal spellings, and lost precision cannot be recovered.
Keep `null_value_ratio` and the `signflip_input_policy` provenance with
the original observations. Rerun analyses that used binary comparisons
for rounded measurements or rounded participant means before centering.
Check repeat identity and completeness upstream.

Require `min_n` of at least two independent participants. Earlier runs with
`min_n=1` could report zero dispersion for singletons. Resolve invalid
observations and rerun entire groups, including any previously analyzed
using only their valid rows. An invalid repeat fails the group even when
averaging. Inspect `errors`, `qc_rows` and row status before using results.
`valid_row_count` and `invalid_row_count` describe individual observations
before group checks. For example, a row with a valid participant, group key,
value and null can count as valid even when a blank requested measure
causes the group to fail.

The default `ci_method="student_t_two_sided"` gives a pointwise 95%
interval for the participant mean, even for a one-sided sign-flip test.
It uses the sample SD divided by the square root of N and a Student t
critical value with `df = N - 1`. Exact coverage assumes independent
participant means from the same normal population. Check skew and outliers
especially at small N. Set `confidence_level` to change the level. The
summary stores the method and level and provenance records `ci_assumptions`.
Earlier serialized `normal_approximation` results retain that meaning.
Request that method explicitly for a large-sample normal approximation.
For values 1 through 5 the 95% Student interval is 1.037 to 4.963,
compared with 1.614 to 4.386 under the normal approximation.
With `ci_method="bootstrap"`, each draw samples N
participants with replacement from ascending text IDs. For B sorted means
(default 2,000, minimum two), the zero-based lower rank is
`k = floor((1-level) × (B-1) / 2)` and the upper rank is `B-1-k`.
Ranks use the shortest decimal representation of the confidence level.
For example, 90% with 1,001 draws selects ranks 50 and 950. Rerun earlier
intervals at rank boundaries because rounding could change an endpoint
even with the same seed.

MVPA bootstrap percentiles use linear interpolation. Constant samples
retain the sign-flip test but have no interval, t or standardized
effect. Coincident bootstrap bounds and unrepresentable statistics are
unavailable with warnings. Leave-one-out rows report mean and median
even for a retained singleton, whose sample SD and SE are undefined.

The p-value tests the mean contrast under independent sign symmetry about
the null. It includes exact ties on the measurement scale above. The
default test compares absolute mean contrasts. Use `greater` or `less`
for one-sided alternatives.
Exact testing covers N through `exact_max_n` (default 20, allowed 0–28).
Larger samples use Monte Carlo with 10,000 draws by default and
`(exceedances + 1) / (draws + 1)`. Keep the `signflip_method`, `signflip_seed`,
`signflip_draws` and `signflip_exceedances` fields. The seed defaults to zero.
Each group restarts the seeded generator separately for bootstrap and sign
flips. Sorted contrasts and random bits in blocks of up to eight replaced
per-observation uniform draws. Regenerate seeded results and corrections
together.

Supply `provenance_rows` as a sequence of `SubjectInferenceProvenanceRow`
objects or mappings with `key`, `value` and optional `source`. Use nonempty
text without tabs or line breaks for keys and sources. Keys must be unique
and cannot replace settings. When migrating older records, assign each a
key and move extra fields such as `reference` into a mapping under `value`.

Prespecify all hypotheses. To detect entirely absent groups, supply one
`planned_groups` mapping per hypothesis, with exactly the `group_columns`
as keys. For example, `group_columns=["condition"]`,
`planned_groups=[{"condition": "A"}, {"condition": "B"}]` and
`fdr_family_columns=()` declare two tests in one family. With a plan,
`fdr_family_columns` is required and its fields must come from the group
columns. Missing and extra tests withhold adjustment for the affected
families. Extra groups also lose raw and leave-one-out results. Without a
plan, correction covers observed groups only. Reserve `missing_unit_policy`,
`planned_group_count`,
`planned_groups` and `expected_subjects` when supplying provenance.

Without a hypothesis plan, omit `fdr_family_columns` for raw results.
For adjustment, pass `()` for one Benjamini–Hochberg family or specify
grouping fields. Without a plan, families can also use constant metadata
or `group_label`, `effect_label`, `measure`.
If one of these label names also names a grouping or metadata column,
use that same column for the label or rename the field.
Choose families where independence or suitable positive dependence holds.
A failed test withholds q-values for its family. Unassignable observations
or ambiguous families withhold all q-values. Raw results remain available
for valid groups.

## Experimental MVPA exports

Check `valid` and `errors` in the plan before writing exports. Pass a
boolean `execute=True` only with fresh destinations on a filesystem
supporting hard links. Wait for both `valid` and `executed` before using
the files. Review `warnings` for incomplete staging cleanup even after
successful publication. See [writing experimental exports](../../docs/mvpa-crossnobis.md#writing-experimental-mvpa-exports)
for input selection, path aliases and visibility limits.

Preserve subject labels exactly, including leading zeros. Regenerate paired distance
and audit tables if an older export padded numeric IDs. Publication requires
a one-to-one join before selecting rows. Use original unpooled distances.
Table A and the audit retain supplied condition pairs, source labels and
`cv_unit`. The audit includes distances and measurement counts. Regenerate
both tables from prepared distances to recover missing fold types.
Untyped manual estimates use `run` and cannot be paired with a different
type. Other unknown types remain blank. Publication checks counts and
contributing labels across both tables. Only the study records can
establish whether these lists are complete. Keep one type per inference
cell and RDM. Supply participant membership lists separately from group
summaries. If the fixed columns cannot retain a `group_key` dimension,
split the inputs by that dimension, remove it from
`distance.cross_validation.grouping_columns` or Python `group_by` and
regenerate the distances for distinct analysis variants. Inference uses one
finite value per participant in each cell, with at least two participants.
Each enabled `roi_group_inference` or `phase_pooled_group_inference`
table can require the same `expected_participants` in every selected cell.
Supply distinct text identifiers, for example `["001", "002"]`.
To require specific hypotheses, set the table's `planned_groups` to a list
of exact group mappings. Include `analysis_variant`, `family_id`,
`phase_id` and `contrast_id` in each mapping. Include `roi_label` for
ROI inference, or both `roi_set_id` and `roi_family` for pooled inference.
Publication checks the selected cells after filtering and pooled cells
after within-participant averaging. A mismatch prevents the entire export.
For new studies, declare both the participant roster and the planned hypotheses.
Publication settings reserve the `expected_` and `planned_` prefixes regardless
of case. Set `expected_participants` and `planned_groups` directly on an
enabled inference table, outside nested settings such as `entities`.
Set `expected_counts` directly under `manuscript_primary_main` or
`manuscript_primary_figures`, alongside `figure_defaults`. Custom filter
column names may use either prefix. The exact names `expected_subjects`,
`expected_participants`, `planned_groups` and `missing_unit_policy`
are reserved in table filters.
Keep approved rosters and exclusions with the study design. The manifest
records counts for the supplied declarations.

Pooled inference retains exact averages of the binary64 input values.
Use `pooled_mean_ratio` to check a participant mean. Regenerate older
pooled estimates from original observations before comparing results.
Declare output entities at the export level and use canonical names
such as `session_id` for repeated dimensions. For imported RDMs, keep
one measurement context and set of pooled levels per matrix. Put pooled
counts on the TSV rows and check them against the distinct levels.
Check the within-participant method separately from the group unit.
Unreported aggregation remains unknown.
For complete, equally weighted means over repeated levels, see the
[participant configuration and migration guidance](../../docs/mvpa-crossnobis.md#participant-values-in-experimental-exports).

Review the [intervals and tests](../../docs/mvpa-crossnobis.md#intervals-and-tests-in-experimental-exports)
before comparing exports. Nonconstant samples require SciPy for Student
intervals during planning. Publication tables and plots use 95% intervals,
and imported RDM intervals retain their reported levels when available.
Regenerate seeded analyses and adjusted values together. Monte Carlo
sign flips include the observed assignment in the p-value correction.
Retain the printed precision of reported Student intervals. Publication
checks their consistency with the mean, sample size, level and dispersion
when provided. Choose distinct figure identifiers and output filenames.

## Loading association sources

Supply records by source ID in `source_rows_by_id` or configure a small
UTF-8 CSV, TSV or JSON file. Supplied records take precedence over the
file. Declare the format when the filename has a different suffix. Paths
may contain spaces but cannot begin or end with whitespace. Check the
actual filename before correcting a padded path. If the filename itself
ends with a space, rename the file and update the configured path.

For a workflow source named `scores` with a configured file path, select
the `rows` array in a JSON object with this runtime override.

```python
from research_platform.analysis.tabular_associations import run_tabular_association_qc

qc = run_tabular_association_qc(
    workflow,
    source_inventory_specs=[{"source_id": "scores", "source_format": "json", "row_key": "rows"}],
)
```

For a persistent selection, set `row_key` on the workflow source or in
its `metadata`. Declare each source ID once per workflow and at most once
in `source_inventory_specs`. Both `source_rows_by_id` and
`source_inventory_specs` accept only IDs declared by this workflow.
Filter shared inputs to those IDs before calling the analysis. A runtime
entry can override the source path, format or selector. Aliases within a
declaration must agree. Inspect
`source_load_rows[*].provenance` for the `sha256` of the parsed bytes
and the effective `row_key` when selecting an array.

- Trim headers and record keys before use. Records retain whitespace,
  while inventory names are trimmed and must stay unique and nonblank.
  CSV and TSV need a header and the same number of fields
  on every data row. A header alone describes an empty table. Blank rows
  fail loading. Quote fields containing delimiters or line breaks.
- Supply JSON as an array of row objects, or set `row_key` to select an
  array inside a top-level object. Only the latter accepts `row_key`.
  Remove surrounding whitespace from the selector and its object key.
  Rows can omit fields. Keys must be nonblank and unique in each object,
  including nested objects. Use standard JSON numbers. Quote identifiers
  if their spelling matters, such as `"001"`.
- Use consistent labels across record keys and optional `columns`
  metadata. For example, `1` and `"1"` cannot both name fields in the same
  source. Reserve the generated index name when requesting a row index.

Check `errors` and `source_load_rows` for declaration errors, read errors
and optional-source warnings. A failed source contributes no partial
records or statistics. Numeric QC checks bounds and integrality before
rounding can hide violations. Values that overflow or round from nonzero
to zero in floating-point conversion are invalid measurements.

### Participant and repeated-measures keys

Use one representation per identifier column across the source, including
participant, session, visit, custom duplicate, repeated-unit and cluster
keys. Supply nonblank text or finite numbers. Booleans, containers and
mixed text and numeric IDs fail loading. Convert mixed columns consistently
before loading and check each conversion against the original identifiers.
Text matches exactly, including surrounding spaces. Blank text and nulls
are missing. Text `01`, `1` and `1.0` remain distinct. Numeric `1` and
`1.0` match, as do signed zeros. CSV and TSV fields arrive as text.
For every observation, supply the participant ID and all columns selected
in `duplicate_subject_policy.key_columns`. Missing components produce
`missing_observation_key` errors even for nullable or undeclared columns.
Use unpadded names and keep aliases consistent across source and schema
declarations. A single text value in `key_columns`, `unit_columns` or
`required_roles` selects one name. A single allowed categorical value
denotes one exact level, including any surrounding spaces.

For correlations and adjusted analyses, declare the participant column
in the schema. The participant ID alone identifies an observation by
default. If participants have several visits, set
`duplicate_subject_policy.key_columns` to the complete observation key,
for example `["participant", "visit"]`. The supplied tuple defines
uniqueness exactly. A globally unique trial ID can serve as that key,
but every row still needs a participant ID.

Duplicate keys fail by default. Resolve duplicates before analysis if
you need the first, last or an aggregate observation. The strategies
`first`, `last` and `aggregate_deferred` cannot perform that selection.
Explicit `allow` keeps repeated observations with a warning. Each row
has equal weight, so a participant with three usable observations has
three times the weight of a participant with one. These descriptive
associations do not account for dependence within a participant.

For `repeated_measures` and `mixed_model`, use
`run_tabular_association_repeated_measures_design_qc` to inspect the
observed design. Declare the complete observation key in `unit_columns`,
including the participant and any visit or trial identifiers needed to
distinguish rows. Omitting `unit_columns` uses the participant and any
declared session and timepoint columns. Each component is compared
separately. Read multi-column duplicate labels as JSON arrays. Cluster
counts include only distinct complete tuples. Check `missing_cluster_keys`
for the number of rows with incomplete cluster labels.

Use one type per within-participant factor. Numeric and text levels follow
the identifier rules. If a factor is also a key, invalid types stop loading.
Check `source_load_rows` for the column to correct. Other factors can also
use boolean levels. For these factors, mixed types, containers and nonfinite
numbers produce `invalid_repeated_factor` errors. Check `factor_summary_rows`
for level and participant counts. Invalid factors have no level summary.

In `design_summary_rows`, `balanced_design` requires equal observation totals
and equal counts per level of each declared within-participant factor across
participants. Counterbalanced orders can satisfy this check. When false,
inspect `qc_rows` for `imbalanced_repeated_design` (unequal counts) or
`repeated_design_not_assessable` (empty input, incomplete or duplicate
observation keys, missing participants, or missing or invalid factors).
The latter sets `imbalance_indicator` to `not_assessable`. These marginal
counts cannot establish complete factor combinations, coverage of
unobserved levels or model estimability. The checker fits no model.

### Checking association results

Use exact, unpadded text IDs for workflows, variables, methods and
families. A display `name` can differ from `workflow_id`. Keep one
declaration for each setting or make its aliases agree. For example,
`method: pearson` and `method_name: SPEARMAN` conflict. A single
`predictor_id: score` agrees with `predictor_ids: [score]`. The same
rule applies to outcomes, covariates, groupings and family members.
Check keyed declarations against their inner IDs and use one
correction declaration per family. The spellings `fdr_bh` and
`benjamini_hochberg` agree across aliases. Duplicate definitions,
conflicting aliases and unknown family members stop correction.
Resolve errors in `workflow_validation_rows` before retrying.

Declare model variables on the method itself. Supported spellings for
covariates are `covariate_ids`, `covariates` and `covariate_id`.
Without an explicit adjustment request, partial correlation uses all
declared covariates and regression uses none. Use `covariate_ids` to
select the intended adjustment set. A standalone `adjustment_ids`
request defers the estimate.

Recognized modifiers such as `group_by`, `partial_spearman` and
`model_type` can appear on the method or in its `metadata`. Conflicting
copies invalidate the workflow. Grouped correlations, partial rank
correlations and logistic regressions are unsupported. Even a valid
workflow can contain deferred pairs. Check `pair_plan_rows` for
`deferred` and read each pair's warnings before running.

On a method, `family` names the correction family. Inside method
`metadata`, `family` is an alias for `model_family`. A binomial
family or a formula supplied as `formula`, `model_formula` or
`formula_like` defers ordinary regression. Use text for design
labels. For example, `"false"` names a factor or group even when a
boolean `false` would disable an option.

Transformation and standardization policies describe intended processing.
An active policy such as `transformation_policy: {method: log, variable_ids: score}`
defers estimates using `score` as outcome, predictor or covariate. An
empty target list or unknown ID defers every computed pair. Check the IDs
or supply preprocessed inputs and disable the corresponding policy with
`method: none`. Externally supplied model results remain supplied estimates.

Correlations use complete finite rows for each outcome and predictor
pair. Partial correlations and regressions also require the covariates
in that model. Listwise exclusion applies within the model. Different
pairs or models can use different observations.
Use a separate column for each role in an adjusted fit. Two variable
IDs mapped to the same column defer the affected pair with
`duplicate_adjusted_columns`. Distinct columns may contain equal values.

Pearson and Spearman require at least two complete pairs and variation
in both series. Each measurement must convert to finite binary64 without
rounding a nonzero input to zero. Pearson uses the converted values.
Large offsets can make distinct measurements equal during conversion.

After this range check, Spearman ranks the original values in complete
pairs. It preserves numeric order in text, JSON numbers, integers and
`Decimal` values. For floats, ranking uses the shortest round-trip decimal
spelling. Ties receive their average rank. For the three outcomes `0.3`,
`0.30` and `0.30000000000000001`, the first two tie and the third ranks
higher. The report counts two tied observations (`tie_count_outcome = 2`)
in one group (`tie_group_count_outcome = 1`).

Adjusted regression reports the fitted change in the outcome per unit
increase in the primary predictor, holding the covariates fixed. It
requires variation in both the outcome and the predictor. On success,
`residual_degrees_of_freedom` equals `n_used` minus the full rank,
including the intercept. A zero value carries a warning that residual
variance cannot be estimated. Consumers of result and QC rows should now
allow null (empty in TSV) when the coefficient is withheld. The nominal
`model_parameter_count` remains available.

For tabular associations with high-resolution clock data, supply checked
records or exact integer ticks and retain their units, timezone and clock
reference. The generic association reader checks source schemas before reading
columns or rows and checks schemas on row-provider results, including sequences
and iterators, before iterating them. Nanosecond temporal schemas and unreadable
schemas are refused even for empty sources. A precision refusal produces
invalid QC and zero records for that source, and its record iterator raises.
`iter_tabular_association_records` and the adapter's `iter_records` method
raise `ValueError` when conversion returns an invalid result or errors. Use
`coerce_tabular_association_records` or the adapter's `coerce` method to
inspect QC and handle conversion failures explicitly. A valid empty source
still yields an empty iterator.
See the [IO record conversion guidance](../research-io/README.md#inputs-and-outputs).

Partial correlation fits the outcome and predictor against the same
intercept and covariates. Pearson measures correlation between the
two sets of residuals in the scaled coordinates. Both adjusted methods
use the [least squares safeguards](#statistics-without-a-project)
and report descriptive estimates without uncertainty. The records backend
requires no dataframe library.
For `underdetermined_covariate_design`, check that the number of complete
rows exceeds the number of covariates plus one for the intercept.
For `singular_covariate_design`, check for constant or redundant covariates.
Check the within-column range for `scaling_precision_loss`. Scaling would
erase a nonzero measurement.

For each scaled response `y`, let `Z` be the scaled matrix of `p` covariates,
`b` its fitted slopes, and `r` the residual. The roundoff diagnostic uses
Euclidean vector norms and the largest singular value of `Z`.

```text
limit = 8 * max(n_used, p + 1) * eps * (norm(y) + sigma_max(Z) * norm(b))
```

If `norm(r) <= limit`, `zero_residual_variance_outcome` or
`zero_residual_variance_predictor` identifies a zero or numerically
unresolved residual. Check how well the controls explain each variable.
If either `limit / norm(r)` exceeds `1e-6` on an accepted fit, QC warns
that roundoff may affect the estimate. This ratio gives no accuracy
guarantee. Decisions near the threshold can change with rounding.
When both residuals vary, a one-dimensional residual space forces a
correlation of ±1 in exact arithmetic. QC warns even when rounding
changes the computed value.

Exact zero is a valid correlation. A tiny nonzero magnitude can round up
to the smallest positive binary64 value. If it would round to zero,
`correlation_not_representable` withholds the estimate.

Missing values in required columns with roles in
`missing_data_policy.required_roles` (outcome and predictor by default)
block affected estimates under `pairwise`, `listwise` and `drop_rows`.
Correct the values or declare a measurement `required=False` when
missing values are expected. The `allow` strategy permits exclusion
with a warning. The `error` strategy blocks any missing measurement
used by the pair or model. These options never fill in missing values.
Strict numeric checks apply to selected measurements and to active keys
declared numeric. Strict categorical checks apply to active keys and
selected measurements with specified allowed levels. Key violations
block the entire source.
Measurement violations and nonfinite values under the `error` policy
block the affected estimates.

Check each result's `status`, `errors` and `computation_qc_rows`.
`n_total` counts source observations. `n_used` counts complete finite
observations available to the pair or model, even when another check
prevents estimation. `participant_count` counts distinct declared subject
IDs among those eligible rows and `repeated_observation_count` counts
additional rows beyond the first per ID. Missing identities can prevent
both counts and block estimation. Two visits each for six participants
give 12 observations, six IDs and six repeats. The same counts apply to
six schools measured over two terms. Each row receives equal weight,
so units with more eligible rows contribute more. Independence is
unassessed even when every ID is unique. A repeated-unit warning calls
for checking the design before using standard errors or p-values.
Multiple-comparison correction cannot resolve within-unit dependence.

An error row has no statistic. A different pair
can still be usable if its measurements pass. Keep failed rows for
diagnostics. Resolve failures before correcting the planned family
and never attach p-values or q-values to a failed result.

If you supply `qc_result`, use a successful result from
`run_tabular_association_qc` for the same workflow. Failed checks and
plans stop execution before pair rows are built. Inspect the top-level
`errors`, fix the problem and rerun QC. Omit `qc_result` to check only
the current inputs for this analysis. The current key and measurement
checks always run before estimation, even with successful prior QC.

## Publishing adjusted association rows

### Plan and run correction

Define the hypotheses and eligibility criteria before inspecting results.
Pass all original uncorrected `result_rows` to
`plan_tabular_association_multiplicity`, then use the same rows for
`run_tabular_association_multiplicity`. Planning checks identities,
family membership and p-values without computing q-values. Omit
`result_rows` to review the workflow alone. An explicit empty list
has no eligible families.

Supply unpadded IDs. A row's `family_id` must agree with the method.
If absent, the method's explicit family takes precedence over a unique
family membership. A nonempty `method_ids` list restricts which methods
can join. A missing or undeclared assignment blocks every
Benjamini–Hochberg family in the call. An explicit correction of
`none` leaves other families unaffected.

For Pearson, Spearman, partial correlation and regression, each bound
method contributes every planned outcome–predictor pair. Omitted variable
lists use all variables for that role. Supply method, outcome and predictor
IDs and the declared adjustment IDs in order. The order binds each ID to
its source and column for reproducible matching. Reordering equivalent
model terms can leave an estimate unchanged, but the correction cannot
establish equivalence from a list of names. A new row label cannot turn
a duplicate pair into a different test. Compare `n_planned` and `n_matched`
with the supplied count `n_family_total`, valid p-values and `n_adjusted`.
A matched identity can still have a failed test. Missing, extra, ambiguous,
failed or explicitly excluded rows withhold the family's adjustment.
Define smaller families in advance using separate methods with the intended
variable lists. Do not remove unfavorable tests after seeing their results.

Where no pair plan is available, such as externally defined model terms,
supply at least one result identifying each method declared for the family.
Several terms from one method still count as evidence for that one method.
External rows may omit covariate evidence. Omission leaves the adjustment
unknown. Verify it against the fitted model before using the results.
If supplied, covariate IDs must match the full declared sequence. Keep
columns and sources in that order too. With every declared method represented,
`supplied_family_only` warns that the complete hypothesis list still needs
independent verification. Keep these families separate from planned pairs.
The usual Benjamini–Hochberg guarantee needs valid p-values and independence
or suitable positive dependence. Recreate old
correction receipts from the raw results because the family digest now
includes the planned count.

Check the diagnostics before using q-values.

- Duplicate identities, conflicting IDs or inconsistent populated
  p-value aliases stop correction before family checks. Inspect
  `errors` and `workflow_validation_rows`, repair the inputs and rerun.
- A missing or invalid p-value withholds every q-value in its family.
  The default `p_value_policy="warn"` reports a warning. Use `"error"`
  to make this an error. A failed source result always counts as an
  error and blocks its family.
- Check `family_plan_rows`, `qc_rows` and `n_adjusted` in
  `method_summary_rows`. A deferred family plan identifies its first blocker.
  Missing or disabled corrections take precedence over supplied evidence.
  For enabled families with supplied rows, resolve family assignments before
  unsuccessful results and missing or invalid p-values, then missing declared methods
  and incomplete planned membership. Check `qc_rows` for additional issues.
  A warning can leave `valid=True` with corrections
  withheld. With `valid=False`, a separate complete family may still
  have q-values. Rebuild older tables corrected over only available p-values.

When supplying model results, a validation error withholds the entire
`model_result_rows` list. Use the counts and indexed QC messages to fix
the original batch, then normalize it again.

Use `p_value` or name a raw column with `p_value_field`. Use an exact
unpadded name and keep populated aliases consistent. Never use
`q_value` as the raw column. Supply finite numbers in binary64 range.
Nonzero values that would round to zero are invalid. Text probabilities
and interval bounds are checked before rounding. Integral estimates and
interval limits supplied as integers or integral decimal text retain
their integer values. Other measurements and probabilities use binary64
precision. Supply original text if rounding has already obscured an
integer or a boundary.

Tabular associations, subject inference and MVPA publication exports
use the same Benjamini–Hochberg calculation. For each stored binary
p-value, the calculation rounds `p × family size / rank` once, then
takes the running minimum from the highest rank down, capped at 1.
Earlier calculations could round an intermediate product and move a
q-value across a decision threshold. Rerun correction on the original
complete families and rebuild affected tables before comparing
full-precision q-values with a threshold.

### Build the table

Use the original association rows for every table, including raw displays.
Never feed a correction result or an adjusted table back into correction.
Default exports retain `multiplicity_match_field` for matched rows.
Keep that field in custom projections. Older or custom exports without
correction evidence may go undetected, as can omitted hypotheses.

With `multiplicity_rows=None`, a failed association can appear as a
diagnostic row with blank statistic, p-value and q-value. Supplying
statistics on a failed row makes the handoff invalid. For a corrected
table, every displayed association must be eligible and match a
successful correction.

Give each hypothesis a stable text identifier before running
`run_tabular_association_multiplicity`. Keep the same field on both sides of
the handoff. `pair_id`, `result_row_id`, `row_id`, `association_id` and
`result_id` are distinct. Rerun correction from the original identified
rows if an older table relies on row order, `input_row_index` or a `pair_id`
copied into `result_row_id`. Regenerate older producer tables with family
counts but no `family_digest` the same way. For older normalized model results
that merged identifiers, normalize the original supplied rows again first.
Equal p-values cannot identify a hypothesis.

Supply sample counts as non-negative integers. Use `n` or its alias `n_rows`
for the same count. Keep `n_used`, `n_total` and model observation, participant
and cluster counts separate. Default tables include `participant_count` and
`repeated_observation_count` from the original rows beside the row counts.
A zero repeat count means no known repeats. Missing counts stay blank in
the display and null in machine rows. Invalid counts block publication. Keep both
counts and warnings when selecting columns for repeated observations.
Rows used cannot exceed total rows. Regenerate older corrections that predate
these count checks. If the workflow declares
any of a row’s covariates, declare the full list to preserve their order.
If a variable conflicts with a method declaration, check the
method and source definitions against the original analysis before rerunning.

Pass the complete, unchanged `result_rows` for each displayed family as
`multiplicity_rows` to `plan_tabular_association_publication_tables` or
`build_tabular_association_publication_tables`. You can reorder either input
or display a subset of associations. The original family determines the
q-values. For external corrections without family evidence, supply exactly
one correction per displayed association. Omit `multiplicity_rows` or pass
`None` for raw results only. An empty list leaves a nonempty table unmatched.

Check `valid` before using a handoff. On a mismatch the handoff withholds
all corrections. Use `qc_table_rows` and manifest errors to locate the
first conflict. See the [association decision](../../docs/decisions/ADR-0014-generic-tabular-association-workflow.md#correction-identity)
for matching and family checks.

## Evidence

Tabular and statistics behaviour is exercised by:

- [`test_splits.py`](tests/unit/test_splits.py);
- [`test_tabular_cli.py`](tests/unit/test_tabular_cli.py);
- [`test_tabular_input_integrity.py`](tests/unit/test_tabular_input_integrity.py);
- [`test_subject_inference.py`](tests/unit/test_subject_inference.py);
- [`test_publication_tables.py`](tests/unit/test_publication_tables.py);
- the focused `test_tabular_association_*.py` modules under `tests/unit/`.

MVPA contracts are exercised by:

- [`test_mvpa_contracts.py`](tests/unit/test_mvpa_contracts.py);
- [`test_mvpa_native_reference.py`](tests/unit/test_mvpa_native_reference.py);
- [`test_mvpa_row_preparation.py`](tests/unit/test_mvpa_row_preparation.py);
- [`test_mvpa_prepared_distances.py`](tests/unit/test_mvpa_prepared_distances.py);
- [`test_mvpa_prepared_summary.py`](tests/unit/test_mvpa_prepared_summary.py);
- the bounded integrated toy workflow in
  [`test_toy_mvpa_project_cli.py`](../research-core/tests/integration/test_toy_mvpa_project_cli.py).

## Limitations

- Only the documented synthetic tabular and materialized-vector examples have
  their stated local support.
- Explicit predictor selection remains a scientific contract; identifiers,
  targets, alternate outcomes, and leakage-prone columns must not be inferred
  into a model.
- Publication handoffs do not render or publish reports.
- Repeated-measures helpers plan and inspect designs or normalize supplied
  results; they do not fit mixed models.
- Prepared-vector MVPA does not imply image-backed, real-data, HPC, or
  project-level RDM-export support.
- Package-level Python interfaces remain alpha and do not form a stable unified
  SDK.

See the [repository overview](../../README.md),
[architecture](../../ARCHITECTURE.md),
[capability matrix](../../docs/capabilities.md),
[tabular guide](../../docs/analysis-workflows.md#tabular), and
[MVPA guide](../../docs/mvpa-crossnobis.md).
