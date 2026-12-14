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
- generic summary, correlation, linear-model, one-way ANOVA, and
  mixed-effects-ready summary helpers;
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
helpers, atomic writes, hashing, and output-path checks. The optional
`rsatoolbox` extra adds NumPy and `rsatoolbox>=0.3,<0.4` for the guarded
crossnobis adapter. The native reference distance implementation does not
require that extra.

## Tested tabular example

The checked-in 24-row synthetic feature table supports a deterministic
binary-stratified split:

```bash
python -m research_platform.analysis.cli split create \
  --table datasets/ds-derivatives-example/derivatives/features/project-pilot-tabular/toy_features.tsv \
  --target-column binary_target \
  --output artifacts/package-doc-example/analysis/split.json
```

The package tests continue this exact table through training-only
standardization, application, logistic classification, and evaluation with an
explicit ordered predictor list. A separate test follows the continuous target
through binned stratification, standardization, ElasticNet training, and
evaluation. The primary integrated execution path remains the `rp` tabular
workflow described in the [quickstart](../../docs/onboarding/quickstart.md).

## Inputs and outputs

Tabular inputs are explicit rows or delimited tables, target columns, ordered
predictor columns, split manifests, and analysis settings. Outputs include
split and preprocessing manifests, transformed tables, model/evaluation
documents delegated through `research-ml`, statistics rows, QC and provenance
rows, and publication-table-compatible handoffs.

MVPA inputs are already prepared numeric pattern vectors with explicit
condition, grouping, and cross-validation labels and optional noise values.
Outputs are package-owned distance estimates, long-form distance rows,
summaries, QC, and provenance. The package does not extract vectors from images.

The checked-in runnable MVPA example is limited to synthetic, materialized
prepared vectors and local crossnobis. It is not evidence for real-data
analysis, image extraction, HPC execution, publication rendering, or a
supported RDM-export workflow.

## Experimental MVPA exports

Check `valid` and `errors` in the plan before writing exports. Preserve
subject labels exactly, including leading zeros. Regenerate paired distance
and audit tables if an older export padded numeric IDs. Publication requires
a one-to-one join before selecting rows. Use original unpooled distances.
Table A retains supplied condition pairs and source labels. The audit
includes distances and measurement counts. Older tables can verify only
the fields they contain. Inference uses one
finite value per participant in each cell, with at least two participants.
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

## Publishing adjusted association rows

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
and cluster counts separate. Rows used cannot exceed total rows. Regenerate
older corrections that predate these count checks. If the workflow declares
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
