# Changelog

All notable changes to Research Platform will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The coordinated Python distributions use
[PEP 440](https://peps.python.org/pep-0440/) version identifiers.

## [Unreleased]

### Imaging and remote execution

- FLAME1 now requires fresh product paths and checks merged images and the
  fitted map before publication. Recompute uncertain earlier fits and their
  dependent results. LOSO disk caches require matching digests for the
  map and any generated mask and its sidecar. LOSO peak selection excludes
  background outside the fitted mask. Rebuild affected ROIs and downstream
  measurements. Linked ROI extraction warns about identifiable selection-file reuse.
- Pulls require a fresh destination. Previews print their plan without
  changing scheduler status. Staging reserves the configured remote
  workspace through job completion. Review [manual release and uncertain
  submissions](docs/how-to/hpc-troubleshooting.md#remote-workspace-reservation)
  before reusing the workspace. Reconcile earlier jobs before regenerating
  older plans with new IDs. Standalone submission checks saved commands
  before preview or execution. A busy workspace stops preparation before
  run creation if already occupied at the initial check.
- Pulls test exclusive directory publication before transfer. See
  [pull recovery](docs/how-to/hpc-troubleshooting.md#pull-outputs)
  for retry conditions and legacy `~/` sources.

### Scientific results and compatibility

Keep earlier outputs with their software version. When a change below
applies, rerun from the original measurements in a fresh destination
and regenerate dependent tables and figures together.

- **Correction families and publication.** Supply every declared method
  and keep covariate evidence in plan order. External families without
  an enumerable plan still require a manual completeness check. Publication
  tables include participant and repeat counts when available.
- **Measurements and observations.** Malformed tables, ambiguous IDs,
  invalid keys and nonfinite or out-of-range measurements can now stop
  an analysis or withhold affected estimates. Complete-pair ranking,
  least squares, ANOVA and sample dispersion can give different results.
  Statistics and association reports count equally weighted observations
  and flag repeated or unknown units. Subject inference requires unique
  participants unless you explicitly request within-person averaging.
  Use `grouped_summary` for the old descriptive `mixed_effects` request.
- **Inference.** Subject mean intervals default to two-sided Student t.
  Select `normal_approximation` for the earlier approximation or
  `bootstrap` for participant resampling. Sign flips preserve decimal
  ties through centering and pooling. Float inputs use their shortest
  round-trip decimal. Seeded draws, bootstrap bounds and p-values can
  change. Recheck conclusions near decision thresholds.
- **Multiple comparisons.** Benjamini–Hochberg rounding and family
  checks changed. Missing or duplicate planned association pairs can
  withhold correction. Recompute from the full set of original raw
  results before selecting display rows. Older correction receipts
  cannot verify the new membership evidence.
- **Prediction.** Splits keep declared groups together. Cross-validation
  uses training rows and fits standardization within folds. Evaluation
  intervals resample whole test units with fixed predictions and
  row-weighted metrics. Rebuild pre-v2 splits and dependent preprocessing,
  retrain models missing identity evidence and rescore held-out data.
- **Imaging.** Check run identity, timing, contrasts, alignment, mask
  support and intensity scaling before reusing derivatives. Regional
  means, percent signal change and crossnobis distances can change.
  Keep negative cross-validated distances and distinguish native feature
  sums from centered, variance-normalized per-feature averages.

Saved outputs are not migrated automatically. Replan incompatible
requests and regenerate reports whose inputs, settings or fields no
longer match. See the [analysis guide](packages/research-analysis/README.md)
and [distance export guidance](docs/mvpa-crossnobis.md#intervals-and-tests-in-experimental-exports).

### v0.1.0a1 development series

This unreleased section records completed changes in the `v0.1.0a1`
development series; it does not describe a published release. Future planned
work belongs in the [roadmap](ROADMAP.md). The future coordinated release title
is **Research Platform 0.1.0 Alpha 1**; it remains unpublished.

- Prepared the source checkout for a future public alpha; the coordinated packages are
  not currently distributed through PyPI.
- Added runnable local examples for synthetic tabular analysis,
  coordinate-sphere ROI construction, generic-NIfTI extraction, and
  materialized-pattern crossnobis analysis.
- Added an RDM-ready pairwise-distance table to the crossnobis example;
  RDM/report export remains a separate deferred capability.
- Kept local HPC validation and rendering plan-only, while remote
  and scheduler execution, and other external-runtime integrations, as
  experimental or externally configured surfaces. No live-cluster or public
  real-data validation is claimed.
- Added deterministic, generated-from-scratch public fixtures with documented
  provenance and non-mutating verification commands.
- Established public/private overlay boundaries, repository sanitation checks,
  portable path safeguards, side-effect-free planning, and failure-safe
  transactional output handling for the documented local tabular workflow.
- Moved the events build-spec semantics into `research-bids`
  (`research_platform.bids.events.semantics`) and kept
  `research_platform.neuro.events` as a compatibility facade; `research-neuro`
  declares `research-core` and offers `research-bids` and `research-analysis`
  as the `bids` and `analysis` extras, and `research-bids` declares no internal
  package dependency.
- Added `research-utils`, a dependency-free package of stdlib-only helpers
  (atomic text writes, hashing, output-path checks, and the YAML writer) that
  the other packages may depend on.
- Replaced the identical copies of the text, atomic-write, hashing,
  output-path and YAML-writer helpers in `research-analysis`, `research-core`,
  `research-hpc`, `research-neuro` and `research-viz` with imports from
  `research-utils`, which those packages declare as a dependency; the remote
  sync scope, the remote run `PYTHONPATH` and the BIDS pipeline runners include
  `packages/research-utils`.

See the [capability and support matrix](docs/capabilities.md) for the exact
runnable, plan-only, external-runtime, and scaffold boundaries.
