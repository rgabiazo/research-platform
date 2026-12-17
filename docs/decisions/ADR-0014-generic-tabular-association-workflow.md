# ADR-0014: Generic Tabular Association Workflow

## Status

Accepted

## Context

The platform has reusable MVPA and subject-level inference foundations, but it
also needs a generic workflow contract for subject-level and other rectangular
tabular association analyses beyond MVPA: correlations, partial correlations,
covariate-adjusted associations, regression-style associations,
repeated-measures or mixed-model design planning, group comparisons,
behavioral-neuroimaging association tables, ROI-to-behavior associations, and
biomarker-to-outcome associations.

Before this decision the repository had generic subject-level inference
summaries and publication table helpers in `research-analysis`, visualization
and report rendering with visual QC in `research-viz`, optional table IO and a
dataframe backend protocol in `research-io`, and schema-only workflow recipe
contracts in `research-core`. None of them formed a complete association
workflow with validated input schemas, standardized result rows, missingness
and duplicate policies, multiple-testing families, handoff rows, and
provenance.

## Decision

Generic tabular association workflows are config-driven, row-oriented, and
package-owned by responsibility:

- `research-analysis` owns the association schema, validation, statistical
  planning, generic statistics, row shaping, QC, provenance, and publication
  table handoff.
- `research-viz` owns reusable visualization and report rendering only.
- `research-io` owns the optional dataframe-to-records adapters.
- `research-neuro` owns neuro, MVPA, fMRI, ROI, and extraction semantics only.
- `research-core` stays thin and orchestration-only, and `research-ml` is not
  the owner of generic statistical association summaries.
- Project overlays stay limited to config and manifests; `pipelines` and `ops`
  remain the orchestration and HPC layers.

Association outputs are generic JSON/TSV/CSV-safe rows that the existing
publication table and visualization/report helpers consume; the platform does
not create separate publication or plotting systems for association
workflows. Association contracts accept explicit column names and metadata and
do not infer study, task, subject, ROI, contrast, or project conventions from
names. They do not bake in MVPA-specific, neuro-specific, study-specific,
task-specific, subject-specific, project-specific, or cluster-specific labels.
Multiple-testing methods are configured metadata and generic q-value fields,
not domain-specific publication assumptions.

## What the contract covers

`research_platform.analysis.tabular_associations` operates on records
without output writes. The records adapter uses the standard library.
Partial correlations and multiple regression load NumPy for least squares
when fitting. The runtime backend remains `records` for these calculations.
The module provides the following operations.

- source, schema, variable (outcome, predictor, covariate, grouping), policy
  (missing data, duplicate subject, non-finite, standardization,
  transformation), method (correlation, partial correlation, regression,
  repeated measures), family, multiple-testing, output, and handoff specs;
  `validate_tabular_association_workflow_document` and
  `plan_tabular_association_workflow` validate a workflow document and preview
  its plan;
- `plan_tabular_association_row_source_adapter` plans input conversion and
  `coerce_tabular_association_records` copies records from
  generic record-producing protocols (mapping-row sequences, row-level
  dataclasses or `to_dict()` mappings, `to_dicts()`, mapping-like
  `to_records()`, `iter_rows(named=True)`, zero-argument `iter_rows()`,
  and `rows` or `records` as attributes or zero-argument methods). These
  generic protocols require no dataframe imports.
- `plan_tabular_association_qc` and `run_tabular_association_qc`: source
  inventory, schema validation, missingness, duplicate, non-finite, and
  categorical/numeric QC;
- `plan_tabular_association_correlations` and
  `run_tabular_association_correlations`: same-source, records-backed
  Pearson/Spearman rows with QC and provenance;
- `plan_tabular_association_adjusted` and `run_tabular_association_adjusted`:
  same-source residualized partial/covariate-adjusted rows and OLS
  primary-predictor coefficients;
- `plan_tabular_association_multiplicity` and
  `run_tabular_association_multiplicity`: Benjamini-Hochberg q-values from
  already-supplied valid p-value fields in in-memory result rows;
- `plan_tabular_association_publication_tables` and
  `build_tabular_association_publication_tables`: in-memory display and
  machine row handoff, manifest rows, and provenance rows through the existing
  `publication_tables.py` helpers;
- `plan_tabular_association_repeated_measures` and
  `run_tabular_association_repeated_measures_design_qc`: records-backed
  model-plan rows, long-format design summaries, factor summaries, QC rows, and
  provenance rows, with metadata-only declarations for fixed-effect terms,
  random intercepts and slopes, repeated, within-subject, between-subject and
  grouping factors, cluster terms, timepoint roles, categorical coding,
  formula and design intent, planned comparisons, contrasts, model family, and
  link, plus duplicate-ID, unknown-reference, malformed-metadata, and
  missing-column QC;
- `plan_tabular_association_model_results`,
  `validate_tabular_association_model_result_rows`, and
  `normalize_tabular_association_model_result_rows`: supplied-only,
  externally computed model-fit summary, fixed-effect, random-effect,
  variance-component, planned-comparison, and contrast rows, normalized and
  validated (identifiers, result kinds, numeric fields, p and q values,
  confidence-interval bounds, optional model-plan references), with provenance
  recording `runtime_backend="records"`, `supplied_only=True`, and
  `computed_by_research_analysis=False`.

In `research-viz` (`research_platform.viz.tabular_associations`):
`plan_tabular_association_visualization_handoff` and
`build_tabular_association_visualization_handoff` produce pathless, no-write,
records-backed point/interval dataset rows, visual QC rows, report handoff
specs, manifest rows, and provenance rows. `research-viz` owns forest and
point/interval plots, Markdown, HTML, and text reports, visual QC (overlapping
or crowded text and data labels, readable fonts, figure dimensions, spacing,
long-label and dense-tick warnings, legend, title and caption collisions,
missing required text), and reusable text controls for titles, subtitles,
captions, footnotes, axis labels, legend titles and labels, panel labels, alt
text, and methods notes, with safe metadata-template expansion.

In `research-io` (`research_platform.io.dataframe`): `records` converts
generic dataframe-like objects to copied ordered records with QC and
provenance rows and deterministic `input_row_index` fields, standard library
only; `pandas_ops` and `polars_ops` convert real pandas and Polars DataFrames
to the same `DataframeRecordsResult` shape with lazy imports inside the
adapter calls (Polars Series and LazyFrames are rejected without collecting);
`association_records` converts a source-ID mapping of records, dataframe-like,
pandas, or Polars sources into a no-write `source_rows_by_id` mapping for the
`research-analysis` functions above without importing `research-analysis` or
auto-detecting dataframe objects.

## Source identity

Association QC and computations share the same [source rules](../../packages/research-analysis/README.md#loading-association-sources).
They reject unknown runtime source IDs and paths with surrounding
whitespace before opening files to avoid selecting a different input.
Each file load hashes and parses one in-memory byte sequence. The digest
identifies that input for provenance. JSON objects also record the
effective array selector because one file can contain multiple tables.
Separate calls read the file anew.
Delimited files use the declared separator and strict CSV parsing.
The records adapter checks label identity before copying keys to text
and discards partial results after a protocol failure.

The JSON loader keeps integer tokens as integers and fractional or
exponent tokens as decimal numbers. This preserves numeric precision
and distinguishes numbers from text at load time. QC checks bounds
and integrality using exact decimals, with the shortest decimal spelling
for floating-point bounds and values. Measurements for
floating-point calculations still round to binary64. Conversion rejects
overflow and nonzero decimals that would round to zero. The source
loader does not assign categorical codes or change missing-data policy.

### Observation identity and repeated designs

Association source loading checks active identifier columns before
record serialization. Each column uses either exact text or finite
numeric identifiers. Numeric equality uses exact decimals, with the
shortest decimal spelling for record floats. This keeps numeric aliases
together while preserving distinct textual spellings. Nulls and blank
text remain missing. Composite identifiers compare as tuples so a
delimiter in one component cannot change the grouping. The duplicate
policy applies after these checks. QC requires the participant ID and
each selected duplicate key component on every observation, even when
the schema permits missing values. The repeated design uses the declared
`unit_columns` or, by default, the participant and any declared session
and timepoint columns.

Repeated-measures and mixed-model design QC compare observation totals
and marginal counts by observed level for each within-participant factor.
This admits counterbalanced sequences while detecting unequal replication.
Between-participant factors stay outside this comparison. Empty input,
incomplete participant or observation keys, duplicate observation keys
and missing or invalid repeated factor values prevent assessment. Each
factor uses a single type with the same numeric or text equality rules.
Non-key factors can also use boolean levels. When `design_summary_rows`
reports false for balance, `repeated_design_not_assessable` in `qc_rows`
distinguishes unavailable evidence from unequal counts. Valid factor
counts remain in `factor_summary_rows`. Distinct complete cluster tuples
are counted separately. The check does not establish
factorial completeness, independence or estimability. See the
[key and balance guidance](../../packages/research-analysis/README.md#participant-and-repeated-measures-keys).

## Association eligibility

Workflow, method, role, family, correction and policy aliases must agree
after parsing supported shorthand. A scalar variable ID names one variable.
The method and its metadata share the same recognized estimator options.
Competing declarations fail during parsing. A supported declaration can
still request an unavailable estimator. The pair plan records this as
`deferred` and execution withholds the estimate to avoid substituting a
different model, such as a pooled correlation for a grouped one.
This applies even when the option normally describes another method.
Workflow validation errors block executable pair plans and correction
before any method or family is selected for adjustment. A warning
alone does not prevent adjustment of supplied results.

Active transformation and standardization policies defer only computed
pairs that use a targeted measurement, including adjustment covariates.
Unspecified or unresolved targets can affect every pair. This check applies
to estimation and leaves external model results and repeated design
metadata available without fitting.

Correlation and adjusted analyses share one load and validation pass
per source in each call. Workflow errors prevent successful estimates.
Observation key errors apply to the source. Measurement errors apply
to the pairs and models that use the affected columns. The separate
source QC API inspects the whole declared schema. Auxiliary duplicate
summaries describe coarser groupings without overriding a unique
observation key. Repeated design QC still assesses its own unit key.

The optional `qc_result` records prior QC for correlations, adjusted
analyses and repeated design checks. Successful QC can have
`executed=False` because QC fits no model. A legacy `status` of `ok`
or `warning`, or a matching workflow with `valid=True`, can provide
advisory evidence. Conflicting workflow IDs, plan-only results or
reported failures prevent execution. This evidence cannot establish
input identity or replace validation of the current observations.

Failed estimates retain counts and diagnostics. Publication can carry
an error row for inspection but withholds statistics and rejects
supplied values on unsuccessful results. See the
[measurement and exclusion rules](../../packages/research-analysis/README.md#checking-association-results).

## Correction identity

Planning and adjustment use the same checks on the caller's hypothesis
list. An explicit row family must agree with the method declaration.
In its absence, use the method's family, then a unique membership.
A nonempty family method list constrains every identified method.
Benjamini–Hochberg requires a successful result and a valid raw p-value
for every supplied member. Dropping a failed member changes the number
of hypotheses and can change decisions. Unresolved membership blocks
all Benjamini–Hochberg adjustments in the call. Enumerated families require
every planned method, outcome, predictor and ordered adjustment. For external
model terms, a method declaration requires at least one result identifying
that method. When every declared method is represented, the supplied-family
warning still applies because the term list needs independent verification.

An association and correction must share a unique, same-named identifier
(`result_row_id`, `pair_id`, `row_id`, `association_id` or `result_id`). Reuse requires
distinct family or method IDs that disambiguate both sides. Each correction
may serve at most one association. Row positions and indices record
provenance only. Workflow overrides cannot reconcile conflicting association
and correction identities.

Shared identifiers, method, family, source, variable, covariate and statistic
labels must agree, including aliases. For supplied model results this includes
model, plan, result kind, term, comparison, contrast, grouping and cluster
identities. Shared estimates and all available raw p-values must agree
numerically after matching, including fields named by `p_value_field` on
either side. The association supplies the published raw p-value. Publication
never generates a p-value or recalculates correction.

Supplied model results retain their original identifier fields through
normalization. For example, `row_id` remains separate from `result_row_id`.
Identifiers cannot have surrounding whitespace. Invalid batches retain
counts, provenance and indexed QC without exposing a partial set of rows.
Normalization and correction reject prior correction receipts and marked
adjusted tables. A supplied q-value by itself does not establish prior
processing by this package.
Normalization stores a declared custom raw p-value in `p_value` and retains
its original field name. Supplied probabilities must be in [0, 1] and
confidence levels in (0, 1] before conversion to binary64. Standard
errors and degrees of freedom must be nonnegative. Interval bounds
must be ordered in the supplied representation. Multiplicity carries
a supplied effect size for comparison without estimating one.

Matching compares shared sample counts exactly. Only `n` and `n_rows`
are aliases. Rows used, total rows, observations, participants and clusters
can have different counts. When a supplied variable identifies a declared
outcome, predictor or covariate, correction retains its source and column for
later checks even without a method ID. Populated covariate IDs for a declared
external adjustment must match the declaration in order. Default publication
tables retain supplied participant and repeated observation counts. Explicit
method restrictions apply only when that method is identified. A model term
such as an intercept does not require a predictor ID. Rows used cannot exceed
total rows, including when the counts come from different sides of a match.

Multiplicity results carry original family counts and an order-independent
SHA-256 `family_digest` over the correction rows, including identifiers,
analysis metadata, p-values and q-values. Keep the full result for every
displayed family, even when selecting fewer hypotheses for display. Missing,
mixed, failed or changed corrections invalidate the handoff. The digest
detects accidental changes and provides no authentication. External rows
without producer evidence require exact one-to-one coverage. Their original
family membership and adjustment arithmetic remain the supplier's responsibility.

## Dataframe backend policy

- Records and mapping rows are the canonical runtime input. Association
  workflows in `research-analysis` do not import pandas, Polars, or
  `research-io` at import time.
- No hard Polars default is added to `research-analysis`. pandas is an
  optional interoperability backend for notebooks and user-provided dataframe
  inputs; Polars is an optional backend for large, transformation-heavy
  tabular work.
- Adapters use lazy imports, their tests skip when the package is absent, and
  they convert inputs to records before the analysis logic runs. They
  preserve row order, produce deterministic `input_row_index` fields, never
  mutate user-supplied dataframe objects, and do not duplicate QC,
  correlation, adjusted/regression, multiplicity, publication, or
  visualization logic.
- Outputs stay JSON/TSV/CSV safe.

## Not covered

The association workflow does not fit repeated-measures, mixed or generalized
linear models. It computes descriptive correlation and OLS coefficients,
using residuals internally for partial correlation. It omits fitted residual
tables, confidence intervals, p-values and corrections beyond Benjamini-Hochberg.
Publication table file writing, visualization or report rendering from association
handoff bundles, CLI commands, pipelines and HPC orchestration remain outside
this workflow. The decision adds no
dependencies or dependency extras. Tests use synthetic tabular rows only and
need no real fMRI data, NIfTI files, FSL, ANTs, rsatoolbox, pandas, Polars, or
scipy.

## Consequences

Positive:

- Generic association work builds on the existing subject-level inference,
  publication, visualization, IO, and orchestration foundations.
- Project overlays remain thin and declarative.
- Publication and visualization handoffs stay reusable instead of creating
  duplicate systems.
- Dataframe dependencies remain optional and adapter-driven.

Tradeoffs:

- Association execution is narrow: same-source Pearson/Spearman, residualized
  partial/covariate-adjusted, and OLS primary-predictor rows, plus
  Benjamini-Hochberg q-values from supplied p-values. Publication and
  visualization/report support are in-memory no-write handoffs only.
- Repeated-measures and mixed-model behavior is limited to design/QC planning,
  metadata-only declarations with reference QC, and supplied-only externally
  computed model-result rows.
- Statistical semantics, QC fields, and handoff rows must be specified
  carefully before runtime behavior is added.
