# MVPA Crossnobis Workflows

> **Alpha status.** Local materialized-pattern crossnobis is **Runnable
> locally** through the checked-in `project-example` `toy-crossnobis` path.
> FSL/image execution, real-data MVPA, HPC integration, deferred adapters, and
> MVPA export/publication remain **Experimental or external-runtime**.

This page describes the reusable platform contract for MVPA/crossnobis
analysis. Selection and scientific choices remain configuration-owned. Private
or active-study overlays belong outside the public repository; do not weaken
the public overlay allowlist to store them here.

## Checked-in local walkthrough

The public `toy-crossnobis` example consumes the deterministically generated
ROI-final vectors in `datasets/ds-mvpa-example`. Its batch records exactly four
existing units—two invented subjects with two runs each, no artificial session
column—and its table contains 16 rows across two conditions and two ROIs.

From the repository root, direct runtime products to a fresh disposable
directory outside the checkout, using the operating system's temporary
directory and `/tmp` as a portable fallback. Then validate and inspect the
configuration, bundle, source digest, exact-unit plan, and complete output
preview before authorizing the final command:

```bash
TMP_BASE="${TMPDIR:-/tmp}"
export ARTIFACTS_ROOT="$(
  mktemp -d "${TMP_BASE%/}/research-platform-toy-mvpa.XXXXXX"
)"

rp analysis bundle validate toy-crossnobis \
  --project project-example

rp analysis bundle doctor toy-crossnobis \
  --project project-example

rp analysis bundle plan toy-crossnobis \
  --project project-example

rp analysis mvpa validate toy-crossnobis \
  --project project-example

rp analysis mvpa doctor toy-crossnobis \
  --project project-example \
  --bundle toy-crossnobis

rp analysis mvpa plan toy-crossnobis \
  --project project-example \
  --bundle toy-crossnobis

rp analysis mvpa run toy-crossnobis \
  --project project-example \
  --bundle toy-crossnobis

rp analysis mvpa run toy-crossnobis \
  --project project-example \
  --bundle toy-crossnobis \
  --execute
```

For a new managed analysis, declare the grouping described below before
requesting execution with the explicit grouping requirement.

The first seven commands are non-mutating. `run --execute` alone authorizes
the failure-safe runtime transaction beneath `ARTIFACTS_ROOT`. A second run at
the same destination fails without modifying the first runtime tree. The
resulting `analysis/prepared-distances/distances.tsv` is an RDM-ready
pairwise-distance table, not an exported RDM. RDM table/figure export,
derivative export, and publication are separate advanced surfaces.

### Running from Python

From the workspace root, in the installed local environment, the same managed
workflow can be called directly using `run_mvpa`. The example already declares
five grouping dimensions in `distance.grouping_columns`. This Python example
uses a disposable runtime directory and releases it on exit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from research_platform.core.mvpa_run import run_mvpa

with TemporaryDirectory(prefix="rp-toy-mvpa-") as runtime_dir:
    request = {
        "workspace_root": Path.cwd(),
        "project": "project-example",
        "name": "toy-crossnobis",
        "bundle": "toy-crossnobis",
        "environment": {"ARTIFACTS_ROOT": runtime_dir},
    }
    preview = run_mvpa(**request)
    print(preview["grouping"], preview["counts"])
    if not preview["ready_for_execution"]:
        raise RuntimeError("Review MVPA readiness diagnostics before execution.")

    # Explicitly authorize a new execution after reviewing readiness.
    result = run_mvpa(**request, execute=True)
    if not (result["valid"] and result["executed"]):
        raise RuntimeError("Review the MVPA execution diagnostics.")
    print(result["row_counts"])
```

The function performs local planning or execution without invoking a CLI or
contacting a remote host. Supply the workspace directory containing
`WORKSPACE.yaml`. Each call resolves current configuration and inputs.
Execution with `execute=True` authorizes a fresh request. A previous preview
carries no execution authorization or frozen-plan identity.

Python defaults to `require_explicit_grouping=True`. The CLI retains historical
grouping inference for legacy configurations, with the strict option available
as `--require-explicit-grouping`. An explicit requirement in the configuration
always applies, even when the Python argument is `False`. Declare pooling
intentionally using `pool_rows: true` as described below.

`environment=None` starts from the process environment, with workspace-aware
handling of managed defaults. An explicit mapping, including `{}`, supplies
request-local environment values independently of the process environment.
In this case, local workspace, project, target configuration and analysis
root paths starting with `~` are refused. MVPA resolves every entry under
`paths` in `WORKSPACE.yaml`, including roots the selected analysis does not
use. Supply absolute paths for these home-relative settings. Configured target defaults
can still fill missing values. CLI startup loads local HPC environment
defaults into the process. Python callers supply any needed local settings
themselves. Always direct a test execution to a fresh disposable
`ARTIFACTS_ROOT`.

Selection failures and missing package dependencies, including those detected
during execution, can raise `AnalysisInputError` from the `mvpa_run` module,
with structured diagnostics in `payload`. Invalid workspace, project,
arguments or unreadable configuration can also raise exceptions. Readiness and
managed execution failures can return `valid=False`. Inspect `errors`,
`executed` and, for failed execution, `failure_stage`. Preserve any reported
`recovery_path` for investigation before retrying. Use a persistent private
directory when retaining recovery evidence. Results and errors can contain
resolved machine-local paths. Keep these diagnostics private and share only
reviewed portable evidence.

## New-project lifecycle

Start a dependency-light prepared-vector configuration and review its YAML.
Declare the current scientific grouping and use one named analysis bundle
throughout readiness, planning, and runtime preview. Keep the explicit grouping
requirement on every unattended request, including execution.

```bash
rp analysis mvpa init <mvpa-set> \
  --project <project> \
  --template materialized-crossnobis

rp analysis mvpa validate <mvpa-set> \
  --project <project>

rp analysis mvpa doctor <mvpa-set> \
  --project <project> \
  --bundle <bundle> \
  --require-explicit-grouping

rp analysis mvpa plan <mvpa-set> \
  --project <project> \
  --bundle <bundle> \
  --require-explicit-grouping

rp analysis mvpa run <mvpa-set> \
  --project <project> \
  --bundle <bundle> \
  --require-explicit-grouping

rp analysis mvpa run <mvpa-set> \
  --project <project> \
  --bundle <bundle> \
  --require-explicit-grouping \
  --execute
```

The commands intentionally mean different things:

- `init` writes one editable
  `project/<project>/config/analysis/mvpa/<mvpa-set>.yaml` by default;
- `validate` checks only the configuration schema;
- `doctor` resolves the bundle and reports full execution readiness without
  numerical analysis, external tools, temporary paths, or writes;
- `plan` renders the deterministic unit, source, adapter, collision, provenance,
  and output plan without decoding feature or noise vectors;
- `run` without `--execute` previews the complete runtime and output contract
  without computation, temporary paths, or writes; and
- `run --execute` is the only authorization for local analysis output mutation.

`schema_valid`, `bundle_valid`, `plan_valid`,
`ready_for_materialization`, `ready_for_execution`, and `executed` are separate
states. A schema-valid scaffold is not execution-ready, and a planning error
returns a nonzero result rather than being hidden by schema validity.

### Initialization templates

`materialized-crossnobis` is the recommended template. It writes one
structurally valid exact-unit YAML with two neutral editable conditions, one
comparison, the fixed materialized-table v1 declaration, prepared-vector ROI
and feature-space placeholders, and explicit CV, centering, noise, threshold,
runtime-root, and collision defaults. It deliberately remains not ready until
the user supplies a real bundle, named source root, and pattern table.

Use `--dry-run` to preview the YAML without writing. Use `--force` only to
replace an existing scaffold YAML; it has no runtime overwrite meaning.

`fsl-feat-crossnobis` is an advanced external-input image template. It requires
coherent FEAT design metadata, parameter-estimate and noise images, ROI masks,
and the applicable optional runtime. The older `distance-rdm` template name is
retained only as a compatibility alias. Detailed condition, comparison, ROI,
component, engine, noise, and CV authoring options are advanced scaffold
overrides; the reviewed YAML remains the reproducible source of truth.

No template claims SPM, Nilearn, CIFTI, or BIDS-derivative execution support.

## Exact analysis units

The preferred selection source is an
[analysis bundle](decisions/ADR-0015-analysis-batches-cohorts-bundles.md). Its
resolved rows come from one batch manifest under
`project/<name>/manifests/batches/`; the MVPA lifecycle does not introduce
another unit manifest.

Each resolved row represents one combination that actually exists.
`subject_id` is required; `session_id`, `task_id`, and BIDS `run_id` are
optional. Cross-sectional rows do not need artificial dimensions. Irregular
longitudinal rows can contain different visits and run counts per subject. The
resolver preserves canonical stored identifiers, row order, exclusions, and
arbitrary deterministic metadata; neither the bundle nor MVPA planner creates
a Cartesian product.

An MVPA set declares its expected identity contract without copying rows:

```yaml
mvpa_set:
  unit_selection:
    mode: exact_units
    key_columns:
      - subject_id
      - session_id
      - run_id
```

Cross-sectional configurations can use only `subject_id`. Optional dimensions
belong in `key_columns` only when they distinguish real source rows.

The bundle passed through `--bundle` must resolve successfully and its
`components.mvpa_set` value must equal the requested MVPA set. The lifecycle
carries the included and excluded unit audit plus source-batch, effective
bundle, selection-plan, and MVPA-configuration digests into planning and
runtime provenance. It does not infer a bundle when one is omitted and does not
copy bundle rows into MVPA YAML.

The earlier inline subject, session, and run selectors remain only as the
advanced `legacy_cartesian` compatibility mode for existing FSL configurations
when no bundle is requested. Exact units and legacy selectors cannot be mixed.
The analysis-bundle command family itself remains plan-only and has no `run`
command.

## Pattern-source adapters and representations

`research-neuro` owns one explicit adapter registry. Every canonical pattern
row represents one exact unit and one condition. Shared fields carry:

- deterministic unit identity and canonical subject, optional session, task,
  and BIDS run identity;
- an explicit cross-validation label and condition identifier;
- source and backend names plus an `image` or `prepared_features`
  representation kind;
- a portable pattern reference and optional portable noise reference;
- optional event-count and QC/status information; and
- preserved unit metadata with backend-specific metadata isolated separately.

FSL EV indices, parameter-estimate numbers, design rows, cope mappings, and
FEAT conventions stay in FSL-specific metadata and compatibility details.

At execution, one representation-aware facade consumes the private handle from
the exact reviewed plan:

- `image` sources use the existing image and ROI-mask extraction path;
- `prepared_features` sources use the digest-checked materialized-table loader.

Both normalize into the existing backend-neutral preparation boundary.
Materialized rows explicitly preserve `cross_validation_label`; they are never
routed through fake `pe_image`, ROI-mask, or FEAT compatibility fields. Mixed
image and prepared-feature sources are rejected in v1. Unknown or deferred
representations are not execution-ready.

Private execution handles are retained only in memory and are excluded from
serialized plans, equality, CLI output, and portable provenance. Canonical
pattern rows use portable references. Advanced FSL compatibility details in a
run-local plan may still show resolved FEAT, design, image, mask, or event
paths; those details are execution audit material, not portable publication
references. Materialized execution uses the private handle and digest from the
exact plan; it does not replan the table or accept a replacement digest.

`fsl_feat_pe` remains an advanced external-runtime image source. Local CLI
execution remains unavailable because the image path lacks the portable
feature-space, ROI-definition and noise-scope identities required by the
successful-run manifest. Plans can contain run-local paths.

These source schemas can be structurally valid but remain deferred:

- `bids_derivative_pattern_table`;
- `nilearn_glm`;
- `surface_cifti`.

There is no SPM adapter, and this release neither implements nor claims SPM
support.

### FEAT estimate numbers

Use the run's `design.fsf` to map names to files. The main PE for an EV
is its first model column. For example, an EV with a temporal derivative
followed by a three-column basis places the third EV at `stats/pe6.nii.gz`.
Title-only fragments assume one column per EV unless a derivative is
declared. Missing title indexes in such fragments produce a warning.
An empty EV still has a column. Its position does not establish estimability.

Convolution modes 0–3 ignore inactive `basisfnum` settings. Modes 4–6
require a positive basis count. Custom bases, active harmonics, an active
basis plus a derivative, and contradictory layout declarations are
unsupported. When both counts are declared, `evs_real` must equal
`evs_orig` plus all extra columns from derivatives and active bases,
before extra nuisance regressors. This applies even if some titles are
missing. With title gaps and only `evs_real` declared, all columns must
be explained by the represented EV indexes and settings. For example,
titles 1 and 3 with four real columns need evidence for the extra column.
With `deriv_yn2` set to 1 and no other expansion, EV 3 maps to PE 4.

Localizer fixed-effects planning uses the number in `conname_real.N`
for both `copeN` and `varcopeN`. A declared `ncon_real` bounds that
number. Set `contrast_name` or `fsl_contrast_name` for an exact selection,
or use aliases with the same unique-match rule. Explicit localizer
contrast declarations take precedence over the legacy `pe_mapping_aliases`
fallback. Keep numeric PE, COPE and VARCOPE selectors out of condition
and contrast declarations.

### Standalone FEAT smoke check

To check manual diagonal crossnobis for one ROI and condition pair, use existing
FEAT results from independent acquisitions. This experimental local command
requires no project or cluster.
For example, suppose each FEAT directory has timing files
`events/bright.txt` and `events/dark.txt` and the EV titles are in French.

```sh
rp analysis mvpa smoke-manual-crossnobis \
  --subject sub-001 --roi-mask roi.nii.gz \
  --condition-a bright --condition-a-alias "Lumière vive" \
  --condition-b dark --condition-b-alias "Obscurité" \
  --feat-run 01=first.feat --feat-run 02=second.feat \
  --event-pattern 'events/{condition}.txt'
```

Use simple run and condition IDs starting with an ASCII letter or digit,
followed by ASCII letters, digits, underscores, periods or hyphens. Choose
IDs unique across sessions, even ignoring case. Use a bare run ID or one
lowercase `run-` prefix. `01` and `run-01` denote the same run. `1` is
distinct. Give each assignment once. Each condition ID and its title
aliases must together match just one EV, ignoring case. Override a run's
`design.fsf` with `--design-file 01=designs/first.fsf` when necessary.

An explicit `--event-file 01:bright:timings/bright.txt` takes precedence
over the pattern for that run and condition. Relative explicit paths start
in the current directory. Relative patterns start in each FEAT directory.
Patterns can use `{feat_dir}` (absolute), `{run}` or `{run_id}` (without
`run-`), `{condition}` or `{condition_id}`, `{subject}`, `{subject_id}`
(without `sub-`) and `{phase}` when `--phase` is supplied.

Each nonblank timing row must contain three finite numbers for onset,
nonnegative duration and amplitude. Omit headers and comments. Early
onsets and signed amplitudes are allowed. Even zero amplitude counts as
one row. Malformed timing files fail the check. By default both conditions
need at least one row in a run. `--min-events 0` disables the count minimum
for known counts, including empty files. Missing files give unknown counts
and drop the run even at zero. Use `--excluded-run 02` to omit a declared run.

Use a binary 3D mask and real 3D estimates on the same grid, including
affine and spatial units. Each run needs its own FEAT directory. The
selected `stats/peN.nii.gz` and `stats/sigmasquareds.nii.gz` files must
be distinct, including through links. Designs and timings can be shared.
You assert the file assignments, condition labels and independence of runs.
These checks cannot detect a consistently swapped label or copied estimate.
Matching titles and sufficient event counts establish neither onset alignment
nor design estimability.

An estimate needs at least two eligible runs. Centering requires at least
two voxels retained across all eligible runs. At each retained voxel,
both PEs and the variance must be finite in every run, and the pooled
variance must be positive. A finite negative variance in the ROI is an
error. Raise the voxel minimum with `--min-valid-voxels`. The estimator
reports its effective minimum in `min_valid_voxels`.

Review the PE mapping, event counts and run QC in the JSON on stdout.
If too few runs or voxels qualify, the command returns diagnostic JSON
and exits nonzero. If it encounters invalid timing data, images, designs
or incompatible grids, it reports the error on stderr and exits nonzero
without saving the optional JSON file.

The command writes nothing by default. To save JSON, including QC for
insufficient data, add `--output results/check.json`. Use a fresh path
outside `stats/`, without symlinks or `..`. Keep it distinct even ignoring
case from every input, including missing files, pattern candidates and
linked estimates in excluded runs.
Use a local filesystem supporting hard links and keep paths stable during
the check.

#### Comparing with a reference

To check a result against an independent calculation, add
`--roi-label seed --reference-tsv reference.tsv` to the smoke command.
Use a dedicated UTF-8 tab-separated table with unique column names and
the same number of fields in every row. This example compares one ROI.

```tsv
subject_id	roi_label	crossnobis
001	seed	-0.125
```

The default required headers are `subject_id`, `roi_label` and
`crossnobis`. For phased data add `phase` and pass `--phase`, even for
one row. Exactly one row must match. The subject's `sub-` prefix is
optional on either side. Keep leading zeros. ROI and phase labels match
exactly. For unphased data omit the phase column or leave the matching
phase field empty.

Select custom keys with `--reference-subject-column`,
`--reference-roi-column` and `--reference-phase-column`. A custom phase
header is required even for unphased data. The selected columns must be
distinct and present. Subject aliases (`subject_id`, `subject`,
`participant_id`), ROI aliases (`roi_label`, `roi_id`, `roi`) and phase
aliases (`phase`, `phase_id`) must agree on every row. Aliases never
replace selected headers. Only the selected value is compared. For older
tables that relied on a fallback to `distance`, use
`--reference-column distance`. Column options and `--tolerance` require
`--reference-tsv`.

If present, the matching row's `condition_a` and `condition_b` or
`condition_id_a` and `condition_id_b` must form complete pairs in the
requested order. The check expects `metric=crossnobis`,
`normalization_method=diagonal`, `status=ok` and
`engine_name` or `estimator` equal to `manual_diagonal_crossnobis_v1`
when declared. Reported `min_events`, effective `min_valid_voxels`,
`n_voxels_raw` (also `original_feature_count`), `n_valid_runs` (also
`cv_unit_count`) and
`n_voxels_used` (also `feature_count` or `retained_feature_count`)
must agree. Omit optional declarations or supply exact values on the
matching row. Blanks fail. Write counts as decimal integers without
signs or leading zeros.

For a wider export, first check the contrast, estimator, preprocessing,
runs and voxel identities yourself. Matching counts alone cannot establish
the same runs or voxels. Prepare a separate flat TSV with the selected
columns and any supported declarations above. Additional `crossnobis`,
`distance`, `comment` and `notes` columns are allowed. Leave out other
columns such as `context`, run lists, observation counts and dropped
feature summaries. These cannot be used as custom keys or values.

Use finite decimal values and a nonnegative absolute `--tolerance`
(default `1e-8`). Nonzero values that round to zero are rejected.
The comparison uses the exact difference between the
parsed binary64 numbers and includes the tolerance boundary. The displayed
`absolute_difference` is rounded. For example, comparing
`-2.6666666666666665` with `1e-30` fails at tolerance
`2.6666666666666665`, even though the displayed difference rounds to
that value. Comparing with zero at the same tolerance passes. A difference
that overflows binary64 is an error.

**Check `reference_comparison.passed`.** A completed calculation exits
zero with top-level `status: ok` even when the numbers disagree. In that
case stderr warns, comparison status is `failed` and `passed` is false.
An unavailable estimate gives `not_computed` and `passed: false`. With
an empty mask, thresholds remain known but the run count is unassessed.
Missing, ambiguous or invalid references cause a nonzero exit without
saving a result.

## Image grid and centering checks

Within each unit, the ROI mask and any usable noise image must match the
parameter-estimate (PE) image's spatial shape and NIfTI spatial unit label.
Matching `unknown` labels are allowed. The affines selected by NiBabel must
be finite and agree to absolute tolerance `1e-5` with zero relative tolerance.
The [extraction grid checks](roi-workflows.md#example-generic-nifti-extraction)
require independent spatial axes and consistent handedness across selected
affines and coded sforms and qforms. Displacement between selected affines
must stay within `0.01` voxel per axis in both grids out to the outer voxel
boundaries. Extraction does not resample images.
A mask mismatch blocks the pattern. A noise mismatch leaves the PE pattern
available without noise normalization. Check registration independently.

Use real scalar 3D images and finite binary masks. For single-file
NIfTI inputs, the reader checks the format marker and whole-byte
data offset and rejects infinite scaling slopes. Extraction checks
the selected PE and variance voxels separately. Complex images and
integer encodings that exceed the [regional extraction precision limits](roi-workflows.md#example-generic-nifti-extraction),
including the rounding limit for integer images with a nonzero offset,
fail the corresponding check. A failed variance check leaves the
pattern usable without diagonal normalization. For a precision error,
review the original storage type and scaling before re-exporting.
If the stored offset nearly cancels the scaled voxel values, regenerate
both PE and noise vectors from the source images. Rounding the product
before adding the offset can change the remaining signal.

Across runs, compare only patterns with matching `voxel_index_hash` values.
Image extraction binds the ordered C-flat voxel indices to the PE shape,
spatial unit and exact selected affine. Signed zeros are equivalent. Even
a one-step change in a stored affine value changes the hash. Aligned noise
uses the same hash. Extraction provenance records `voxel_index_hash_version`
as `research_platform.neuro.mvpa.voxel_index.v2`. Regenerate image-derived
patterns and their IDs together before combining runs. Keep older index-only
hashes separate. Materialized tables retain their producer-supplied hashes.

Optional within-ROI centering subtracts the exact mean of the selected
binary64 PE values and rounds each difference once. Overflow or a nonzero
difference rounding to zero fails pattern QC. For a saved discovery plan,
use a `mean_centering` mapping with a boolean `enabled` and a matching
`scope` (`roi` or `none`). Omission disables centering. Supply known
`event_count` values as nonnegative integers or decimal digit strings.
If present, `n_events` must agree.

`noise_mean` summarizes finite noise values for QC and can reflect
floating-point rounding. Distance estimators use the noise vectors directly.

## Materialized pattern table v1

The normative producer-facing field, identity, noise, and portability contract
is [Materialized Pattern Table v1](materialized-pattern-table-v1.md). The
summary below explains how that input participates in this lifecycle.

Use this exact source declaration:

```yaml
pattern_sources:
  - name: prepared_patterns
    backend: materialized_pattern_table
    root_ref: mvpa_inputs
    path: patterns.tsv
    schema_version: research_platform.neuro.mvpa.materialized_pattern_table.v1
```

The five fields are fixed in v1. Alternate delimiters, column mappings, globs,
shards, plugins, URI paths, and binary formats are not accepted.

Each TSV row is one final ROI vector for one exact unit and one condition. It
is not an instruction to load an image or apply a mask. The fixed contract
requires schema and pattern identity, exact-unit keys and canonical subject
identity, condition and source identity, ROI source and label, feature count
and values, `voxel_order`, `voxel_index_hash`, `feature_space_id`,
`roi_definition_id`, usability and status, explicit centering state and scope,
and explicit noise status and usability. Session, task, BIDS run, and
`cross_validation_label` remain optional when they are not part of the unit.

Rows join through the configured exact key tuple. The adapter preserves bundle
order and canonical values, never infers identity from filenames, and orders
selected rows by bundle unit, configured condition, ROI source, and ROI label.
Unselected table rows remain visible through audited counts and stable
identities but never enter analysis.

Planning streams scalar metadata, records the exact source-byte SHA-256,
portable reference, columns, and selected/unselected counts, and emits
`prepared_features` rows. It does not decode or retain feature or noise
vectors. The loader later rechecks that digest and either validates the entire
selected set or fails without returning a partial set.

Loaded feature vectors must be nonempty finite numeric arrays matching their
declared count, order, index hash, feature space, and ROI definition. The
loader does not reorder, center, normalize, truncate, pad, or repair them. A
supplied CV label must equal the label derived from the exact unit and configured
CV contract. Diagonal normalization requires finite positive variances with
matching width and identity plus explicit variance, estimation-scope, source,
and usability declarations. Identity normalization records noise as unused.
Usability, QC, exclusions, warnings, and errors remain auditable.

The checked-in `toy-crossnobis` walkthrough uses this exact contract. For real
analyses, users must generate and independently review their own ROI-final
vectors and metadata. See the [producer reference](materialized-pattern-table-v1.md)
and [ADR-0017](decisions/ADR-0017-materialized-mvpa-pattern-tables.md).

## Configuring comparisons and thresholds

Define each key once per YAML mapping or JSON object. For example, put
multiple event thresholds in one `threshold_sweeps` list. Each entry can
have its own `min_events` value. If you supply aliases or repeat a setting
in two supported locations, the declarations must agree. Write
IDs without surrounding whitespace. For example, `left` and `condition_a`
must identify the same condition. Give each unordered pair once. Keep
pair and sweep IDs unique within their respective lists, including
generated IDs such as `a__b` and `threshold-1`. Choose either explicit
pairs or `mode: all_pairs`. In that mode, `conditions` selects an ordered
subset and `id_template` names the generated pairs.

For FEAT, use a condition ID starting with an ASCII letter or digit and
containing only ASCII letters, digits, underscores, periods or hyphens.
The ID names the result. Use `ev_title` or `fsl_ev_title` to request an EV
by name. An explicit title must identify one row on its own. A missing
or ambiguous title never falls back to aliases.

Without a title, all `aliases` (also spelled `condition_aliases`) and any
single `alias` are alternatives for the same EV. Their order does not
select a winner. For example, `id: rain` can use `alias: "Pluie légère"`.
With `case_sensitive: false`, several spellings matching a single row
are fine. A genuinely missing match stays unmapped and follows the
configured fail, warn or skip policy. Ambiguous matches and invalid
column layouts always fail. Compare the title or aliases with the original
`design.fsf` and correct the mismatched declarations.

Use `selector` or `pattern_selector` for a condition's selector mapping.
The event-file identifier (`event_id`, `event_name` or `ev_name`) must
agree across the condition and its selector. It can differ from the EV title.

For all configured condition pairs and uncentered vectors, include
these settings under `mvpa_set`.

```yaml
condition_pairs:
  mode: all_pairs
mean_centering:
  enabled: false
  scope: none
```

Use YAML booleans for `enabled`. Set `enabled: true` with `scope: roi`
for within-ROI centering. Prepared vectors must already match the declaration.
Set the CV unit at `distance.cross_validation.unit` (default `run`).
All new runtime scaffolds set `require_explicit_grouping: true` in the same
mapping but leave the scientific grouping for the researcher to declare.
The scaffold is schema valid while this choice is pending. Discovery refuses
execution readiness until the choice is supplied.

For example, with two runs per specimen and aligned ROI features, set the
following fields in the existing MVPA YAML, preserving the remaining fields.

```yaml
mvpa_set:
  distance:
    cross_validation:
      unit: run
      require_explicit_grouping: true
      grouping_columns:
        - specimen_id
        - roi_label
```

To deliberately pool all usable rows, replace the grouping columns with
`pool_rows: true`. Pooling combines observations into a single group.
`grouping_columns` (or `group_by` in the CV mapping) accepts an ordered
nonempty list or a single text label. Existing column aliases continue to
work if they agree. `cv` is an alias for `cross_validation`. Both policy
controls must be YAML booleans under one of these CV mappings. Pooling
requires the positive declaration and cannot coexist with named columns.
Empty lists and null declarations are invalid in managed YAML.

Use `--require-explicit-grouping` on every unattended doctor, plan and run
request. It strengthens the configured requirement. The Neuro discovery API
accepts `require_explicit_grouping=True` for the same purpose. On older
configurations without either requirement or a declaration, historical
known-column inference remains available with a warning. Deploy matching
Core, Neuro and Analysis versions to use the strict managed contract.

Materialized discovery checks nonblank, unpadded text grouping labels on
usable selected rows before decoding vectors, including custom table columns,
exact-unit metadata and nested `grouping_values`. Conflicting values cause
a refusal. Strict discovery also checks that the declared grouping has
condition-pair support in at least two shared distinct CV labels, accounting
for configured minimum-event filtering. Runtime analysis still checks feature
alignment, eligibility, noise and pair support. Review selection and grouping
when the cohort changes, even when the column names and row count stay the
same. If reusing a previously approved declaration, fully revalidate the
current inputs and study design upstream, then resubmit that decision. Saved
previews and successful prior runs supply no current scientific approval.

Plan output records `grouping_intent` (`omitted`, `named` or `pool`) with
the ordered `grouping_columns` and effective `require_explicit_grouping`.
An empty serialized grouping column list represents either omission or
deliberate pooling according to the intent field, so never pass the raw
empty list into the Python row preparation API.
The execution result and success manifest record the same decision plus
`effective_grouping_columns`, including historical inference. Exact-unit
membership and source digests remain in the existing selection and source
receipts. An explicit declaration is a prerequisite for strict execution and
still needs the researcher's scientific judgment.

For materialized inputs, distinguish the two checks below. Supply each
minimum as a nonnegative integer or a string of decimal digits.

- Before execution, `event_thresholds.min_events_per_condition_per_run`
  requires a known event count at or above the minimum on every usable
  selected row. `min_runs_per_condition` checks distinct runs for each
  subject, session, task, source, ROI and condition.
- During analysis, optional `threshold_sweeps` entries apply together.
  Each entry accepts an optional `id` and requires `min_events`,
  `min_observations` or both. Their aliases are `name`,
  `min_events_per_condition` and `min_observations_per_condition`.
  A `min_events` rule excludes rows with missing or lower counts before
  computing condition means. Even a zero minimum requires a known count.

## Distance conventions

Grouping changes the estimand. Consider two aligned specimens in two
independent runs, with within-run condition differences of +1 for one
specimen and -1 for the other. Separate specimen crossnobis distances are
both 1. Deliberate pooling with equal repeats gives 0, while changing the
repeat counts from 3:1 to 1:3 across runs gives -1/4. If each specimen
appears in only one run, pooling can give -1 despite insufficient independent
runs for either separate specimen estimate. Interpret pooled results at the
pooled level and assess whether the participating observations are
exchangeable for the intended design.

For [Python row preparation](../packages/research-analysis/README.md#preparing-mvpa-rows-in-python),
keep pattern IDs unique within each group, including repeated observations
in the same condition and CV unit. Within a group, check that supplied
voxel orders, index hashes, feature space IDs, ROI definition IDs and
producer centering declarations agree. Review failed QC before
interpreting results.

Prepared crossnobis defaults to `native_reference` with identity normalization.
Keep features in the same order and use independent CV units. Average repeated
observations within each condition and unit. For a condition pair let
`d[u, f]` be the difference between its two cell means for unit `u` and
feature `f`. For each pair of distinct units `u, v`, sum
`d[u, f] * d[v, f] / variance[f]` over features. Average those sums with
equal weight over all unordered unit pairs. Identity uses variance one.
With diagonal normalization, the native engine averages positive finite
variance estimates for each feature across all prepared rows remaining
in the group after event filtering. This includes unselected conditions
and units outside a particular pair. Each row has equal weight in this
pool. The engine keeps cell and variance means exact for the supplied
binary64 values when computing the distance.
Negative distances are valid. The engine adds no centering.

The materialized CLI requires complete usable coverage of every selected
unit, condition and ROI before filtering. After filtering, each pair needs
at least two independent CV units with both conditions. Native crossnobis
and `rsatoolbox` require all selected conditions in each remaining selected
unit. Manual diagonal crossnobis matches units separately for each pair
and requires `distance.noise_normalization.method` set to `diagonal`.
Only the [Python API](../packages/research-analysis/README.md#preparing-mvpa-rows-in-python)
accepts `minimum_cv_units` and `require_balanced_condition_cv`.

Check `min_observations` for each condition using only rows in units with both
conditions. Repeated rows count separately. In the distance context,
compare `cv_labels` and `observation_counts` across pairs. For native
diagonal estimates, `noise_pool_observation_count` gives the pool size.
Look up the group ID under `noise_pool_pattern_ids_by_group` in distance
provenance to identify the rows used for noise. The distance writer saves
this mapping under `input_provenance` in its JSON file.

Explicitly selecting `rsatoolbox` requires the optional dependencies and
balanced units. Its adapter passes cell and variance means as floating-point
values and multiplies the external channel average by feature count to
recover the feature sum. A missing or failing dependency
produces an error without switching engines.

The separate `manual_diagonal_crossnobis_v1` estimator defaults to pairwise
matching. Each pair pools one variance vector per contributing run.
All rows contributing to any selected pair in that run must agree on
the vector, including repeats and pairs sharing no conditions. Unmatched
rows contribute only if matched for another selected pair. Check
`sigma_pooling_source_runs` for the runs used by each estimate.
It divides each run's condition difference by the square root of the pooled
variance per feature, then subtracts the spatial mean. Each unordered run
pair contributes its dot product divided by the retained feature count.
Keep these estimates separate when summarizing results.

Centering needs at least two retained features. A single feature would
always yield zero, so the estimator reports `insufficient_valid_voxels`.
The direct API honors higher `min_valid_voxels` settings. Prepared strict
mode requires positive finite noise and uses a two-feature minimum.

For prepared diagonal distances, each contributing row needs an ordered
vector of finite variances with the pattern's feature count and voxel
index hash. Positive vectors require `noise_usable=True`. When supplied,
`noise_status` must be `ok`, `warning` or `usable` and `noise_value_kind`
must be `variance`. These three statuses and the variance kind accept
mixed case. Supplied `noise_voxel_order`, `noise_feature_space_id` and
`noise_roi_definition_id` must match the corresponding pattern fields on
the same row.

A failed noise check blocks every estimate using that row. When checking
a prepared vector, distance QC gives the first zero-based `feature_index`
and `affected_feature_count` for each numerical problem. If preparation
already discarded a malformed raw vector, see the row warning instead.

For prepared manual estimates, explicit `drop_features` also accepts
finite vectors containing zero or negative variances when the producer
reported `noise_usable=False` and the exact lowercase status
`noise_status=nonpositive_noise_values`.
If older rows lack that evidence, repeat extraction with feature dropping
enabled. Each affected feature is removed across all runs of that estimate.
Filtering requires at least `max(2, min_retained_features)` features
(default five). Check the effective minimum and dropped counts in QC.
The [direct manual API](../packages/research-analysis/README.md#direct-mvpa-distance-inputs)
can also mask nonfinite inputs.

The manual estimator keeps the condition means and pooled variance exact
for the supplied binary64 inputs. It increases precision when rounding
could change a distance. A nonzero dot product or distance that rounds
to zero fails the estimate. True zeros are valid. In rare cases cancellation
across different noise scales can leave the sign or rounding unresolved. Direct computation
raises an error and prepared computation reports failed pair QC. Review the
contrasts and variance scales before interpreting these pairs.

## Readiness and compute-before-write

Doctor reports stable checks for configuration and filename identity, bundle
existence and component matching, exact-unit resolution, adapter availability,
source roots and inputs, scalar table digest and coverage, condition and ROI
coverage, feature-space and CV identity, centering, thresholds, normalization
and noise requirements, external inputs where applicable, runtime-root safety,
collisions, and transaction support. It performs no numerical analysis and
writes nothing.

An authorized execution starts only when every required readiness state is
true. It then:

1. rechecks source digests;
2. materializes or extracts the complete pattern-row set;
3. requires usable, scientifically coherent QC;
4. prepares all pattern groups;
5. computes every requested distance;
6. computes all summaries; and
7. requires nonempty groups, independent CV partitions with the coverage
   required by each engine, usable distance rows, and summary rows.

Only after every requested group succeeds does output staging begin. A fatal
failure in one group prevents all groups from being committed. The lifecycle
does not change the existing distance, comparison, extraction, or summary
mathematics.

## Runtime collision and transaction contract

The fixed v1 runtime policy is:

```yaml
mvpa_set:
  outputs:
    runtime_root:
      root_ref: artifact_root
      path: .research-platform/mvpa/{mvpa_set}
  runtime:
    existing_output: fail
```

`fail` is the default and only supported value. Any existing final runtime root
or planned destination fails before vector or image loading, numerical work,
or staging. A deliberate rerun uses a different configured artifacts path.
There is no overwrite, replace, resume, retry, or cleanup CLI flag.

Read-only preflight evaluates the complete destination set at once. It rejects
duplicates and lexical aliases, paths outside the configured runtime or named
root, existing files and directories, special files, symbolic-link targets or
parents, unusable parents, representation-name conflicts, and a final manifest
collision.

After computation succeeds, the lifecycle creates one unique hidden sibling
staging directory on the same filesystem as the final root. Existing
serializers write every file into that owned tree. The exact inventory, TSV
headers and row counts, JSON parseability, finite numeric values, provenance
relationships, output hashes, and portable path boundary are validated before
the complete directory is committed with one atomic rename when supported.

Ordinary computation, writer, serialization, validation, interruption,
promotion, or concurrent-destination failures leave the final root absent and
remove all owned temporary paths. If cleanup itself fails catastrophically,
the recovery tree is retained and its location is reported.

### Complete v1 output inventory

The fixed transaction inventory reserves four representation-specific
source-audit files. The image-dispatch inventory is tested, but no current
image adapter passes CLI execution readiness. That reserved image layout is:

```text
neuro/pattern-extraction/patterns.tsv
neuro/pattern-extraction/qc.tsv
neuro/pattern-extraction/provenance.json
neuro/pattern-extraction/vector_metadata.json
```

Prepared-feature sources use:

```text
neuro/pattern-materialization/patterns.tsv
neuro/pattern-materialization/qc.tsv
neuro/pattern-materialization/provenance.json
neuro/pattern-materialization/vector_metadata.json
```

Both representations then write the same nine downstream files:

```text
analysis/prepared-patterns/rows.tsv
analysis/prepared-patterns/qc.tsv
analysis/prepared-patterns/provenance.json
analysis/prepared-distances/distances.tsv
analysis/prepared-distances/qc.tsv
analysis/prepared-distances/provenance.json
analysis/prepared-summaries/summaries.tsv
analysis/prepared-summaries/qc.tsv
analysis/prepared-summaries/provenance.json
```

Those 13 source and analysis files are committed with the top-level marker:

```text
manifest.json
```

In `analysis/prepared-patterns/rows.tsv`, the optional `noise_status`
column follows `noise_voxel_index_hash` and records the producer’s reason
alongside `noise_usable`. The next two columns, `feature_space_id` and
`roi_definition_id`, preserve supplied feature identifiers. Read columns
by name. Blank cells and missing columns in older files indicate unknown
values.

`analysis/prepared-distances/distances.tsv` is the runtime's RDM-ready
pairwise-distance table. Producing a separately exported RDM table or figure
still requires the advanced export surfaces and is not part of this local
walkthrough.

`analysis/prepared-summaries/summaries.tsv` describes the distance rows
within each group and condition pair, keeping metrics, engines and
normalization methods separate. Each row contributes equally, including
negative distances. `n` counts rows. Repeated observations from a participant
can contribute more than once, so these summaries alone do not establish
participant-level uncertainty.

With two or more rows, `std_distance` is the sample SD (denominator
`n - 1`) and `sem_distance` is that SD divided by `sqrt(n)`. A single
row gives a mean, minimum and maximum but no estimate of sample spread.
Read both empty dispersion cells as missing. For older results, treat
zeros in those two columns as missing when `n = 1`. Equal distances with
`n > 1` still give zero spread.

For the implemented materialized-table execution path, the manifest records
status `succeeded`, project and MVPA identity, MVPA and
bundle/batch/selection digests, planned and loaded source-table digest,
portable source reference, adapter and representation, selected and excluded unit
audits, CV, conditions and pairs, ROI and feature identities, centering, noise,
threshold and exclusion contracts, distance engine, row counts, warnings, an
empty successful error list, and the relative path and SHA-256 of every other
output.

The manifest does not hash itself because that would be circular, but staged
validation requires it in the exact inventory. It contains no timestamp,
absolute root, private handle, temporary path, or machine-specific value.
Identical materialized-table inputs written into independent clean roots
therefore produce byte-identical text and JSON files. No equivalent
cross-machine determinism claim is made for the deferred FSL/image CLI path.

## Portable and private references

Canonical plan rows and the successful manifest use dataset-relative or named
root references when the mapping is truthful. Runtime-resolved local paths can
remain in private in-memory handles and run-specific audit rows, but must not be
copied into portable provenance or the successful manifest. Published values
are recursively checked for embedded POSIX, Windows, UNC, tilde, and local
`file:` path references.

Project configuration should declare named roots and relative paths, not
workstation paths, user-home references, or environment-specific storage.

## Advanced and external surfaces

The following are advanced rather than beginner lifecycle guidance:

- `legacy_cartesian` selectors;
- FSL FEAT ingestion and manual smoke commands;
- detailed scaffold overrides;
- custom engines, normalization, noise, and CV choices;
- table, figure, RDM, derivative, and publication export command families;
- deferred adapters; and
- HPC integration.

Review command help and the relevant configuration before using these
surfaces. Export and publication commands remain separate from the local
runtime transaction described here.

### Participant values in experimental exports

Use one exact text label for each person. Only a single optional `sub-`
prefix is normalized. For example, `2` matches `sub-2` and differs from
`sub-002`. Harmonize inconsistent labels upstream. Regenerate older Table A
and audit files together if bare numeric IDs were padded. Review the original
labels before combining studies or visits. The same session, task or run
with and without its `ses-`, `task-` or `run-` prefix counts as one level.
The same rule applies to direction labels with and without `dir-`.
Use consistent entity values in the top-level settings and `entities`.
Normalization applies to join keys, filters and aggregation levels.
Declare output entities at the export's top level. You can also assert
entities on each Table A source or individual RDM in an RDM export.
Keep entity settings out of input and output mappings, including
publication subject and audit paths. Remove them from the `tables` and
`figures` containers, publication table families, phase groups, RDM
summary sources, figures, aggregates and group summaries.

Publication compares the full subject and audit tables **before filters**.
Each participant, analysis variant, phase, ROI and contrast must match
exactly once within its session, task and run. Keep `subject_id` and
`family_id` in the audit. Shared context must agree. Table A retains
varying entities and run labels. To restore an omitted session or task,
the entire audit must give one value matching an explicit output entity.
For multi-visit sources, keep a neutral table filename. Filter each enabled
inference table to the intended session and use matching output labels.
Place `filters` on each inference table, figure or RDM. Use a mapping to
nonempty values or lists, with no null choices. Set `enabled` with unquoted
booleans. Individual phase groups select their phase and ROI labels only.

Publication figures select complete cells from the inference tables.
Each entry in `figures.items` can use its own `display_labels` without
changing table labels, other figures or adjusted p-values. Manuscript
figures use the publication settings `labels.roi_display_labels` and
`labels.phase_display_labels`. Remove any manuscript `display_labels`.

Under `figures.manuscript_primary_main`, explicit `phase_order` and
`roi_order` lists must include each selected phase and ROI exactly once.
The ROI plots share positions from `roi_order`. Omit `encoding_roi_order`
and `recognition_roi_order` to show every selected ROI for each phase.
To show fewer, supply a nonempty subset of that phase's ROI identifiers
in the shared order, without duplicates. Skipped ROIs retain their places
in the shared coordinates and in the adjustment family. To reorder a
subset, update `roi_order` and the phase list together.

Start with unpooled crossnobis distances for Table A, participant figures,
RDMs and publication inference. Keep the metric, engine and normalization
in prepared distances. If the source supplies a JSON `group_key`, the flat
participant, visit, task, run and ROI labels must agree with it. Retain
`run_id` for run-specific distances. Use one unordered condition pair per
contrast within each analysis variant, family and phase. A custom contrast
label is fine. Reversing the pair leaves the distance unchanged. Table A
retains supplied condition endpoints. Keep `contrast_id` in participant
tables whenever an endpoint or `condition_pair_id` appears in a column
or in `group_key`. If both IDs are nonempty, `contrast_id` must equal
`condition_pair_id`. RDM pair
mappings must agree with the endpoints. Publication checks the combined
endpoint evidence from both tables before applying filters.

Fixed participant exports reject dimensions in `group_key` that they
cannot retain, even if a field occurs once or has a single value.
For example, split short and long acquisitions before preparation.
Remove the now constant acquisition from
`distance.cross_validation.grouping_columns` in the managed workflow
or from `group_by` in Python. Give each source a distinct
`analysis_variant` and regenerate the distances and tables.
Keep `mvpa_set` as source metadata outside
`group_key`. Unrelated flat columns do not declare groups. For repeated
measurements on an ordinary flat TSV, explicitly select the dimension
to average in the figure or RDM configuration.

Table A and its audit retain supplied `direction`, `model`,
`pattern_source_name` and `roi_source_name`. Inspect them before analysis.
Within an inference cell, keep direction, model and pattern source fixed.
A missing value cannot be mixed with a known one. Different ROIs in an
explicit ROI mean may have different sources, provided each ROI has one
consistent source across participants. Check `roi_sources` in the pooled
output for the mapping. Remove pooled rows carrying `roi_sources` from
participant inputs and use their original distances instead. Older inputs
lacking a source field leave that evidence unknown, even when an output
filename includes a label.

New audits record the condition endpoints when available, `crossnobis`,
`feature_count`, `cv_unit_count` and `observation_count`. Publication
compares supplied evidence. Older audits verify only the fields they carry.
Regenerate both tables from the same source to check the values. Counts
must agree with any duplicated counts in the JSON `context`. Supply at
least one feature, two cross-validation units and four total observations.
The observation count must be at least twice the cross-validation unit
count.

Publication checks the counts, feature widths and support supplied
across each matched subject and audit row. Contributor lists must name
the same members in any order. An exclusion on either side cannot name
a contributor. If both tables supply `run_pair_details`, use the same
records in the same order. These checks cannot establish that the lists
are complete.

Keep the prepared JSON `context` when available. Its `cv_unit` identifies
the fold type. A matching TSV column, if supplied, must agree. For
`run`, `session` and `subject`, the optional `run-`, `ses-` and `sub-`
prefixes do not distinguish units. For example, `01` and `run-01` identify
one run, distinct from `1`. Reserve `custom` for genuinely custom
folds whose labels are compared literally.

Table A, its audit, figure data and summaries, RDM participant and long
rows and publication statistics retain `cv_unit`. An empty TSV field
leaves the type unspecified. Paired tables may supply it on either side
and must agree when both types are known. Older distances without a
declared type use `run` when the row identifies the manual estimator.
Pairing such a row with a different explicit type fails. For other
estimators the missing type stays blank and labels are literal.
Keep a single type throughout
each inference cell and matrix, including imported RDM summaries.
Never pool across `cv_unit`. Report the type in a group summary and
keep membership lists and run details in the participant inputs.
Separate known and unknown types. Regenerate both tables from prepared
distances to recover dropped types. If aliases may have inflated
support, give all observations from the same acquisition one consistent
source label and recompute the distances. Check independence against
the study design.

In participant distance TSVs, put membership lists, `observation_counts`,
`n_valid_runs` and `run_pair_details` inside the JSON `context`. Remove
flat columns for these fields. Use `cv_unit_count` for the flat unit count
and `feature_count` for the retained width. Move `n_voxels_used`,
`retained_feature_count`, `n_voxels_raw`, `original_feature_count` and
`dropped_feature_count` into `context` if supplied.
Supplied `cv_labels` and `pattern_ids` must be distinct within each list,
match their respective unit and observation counts and exclude omitted
labels and patterns.
When supplying `observation_counts`, retain both `condition_id_a` and
`condition_id_b` as table columns. The two keys must match these endpoints.
Their counts must sum to the total and each must be at least the number
of CV units. These totals cannot establish which observations contributed
in each unit or whether the units were independent.

For manual diagonal estimates, retain `engine_name=manual_diagonal_crossnobis_v1`.
Any `estimator` in the JSON context must agree with that engine.
The manual method uses crossnobis with diagonal normalization and requires
at least two retained features. The `valid_runs`, `sigma_pooling_source_runs`
and `cv_labels` lists must identify the same contributing units when
supplied, even for a different declared fold type. Omit excluded and
invalid units from those lists. Check that `n_voxels_used` and
`retained_feature_count` match the feature count and that adding
`dropped_feature_count` recovers `original_feature_count`.

If supplied, manual `run_pair_details` must list each unordered pair of
contributing units once using `run_id_i` and `run_id_j`. These IDs follow
the declared fold type. The units must agree with any supplied membership
lists and counts, including `n_valid_runs`. Each `n_voxels_used` must agree
with the retained width. When both values and the width are available,
the reader checks that `distance` equals `dot_product` divided by the
width. Without a width the reader checks signs, zeros and bounds
implied by at least two features. Passing those checks does not
establish the retained width or show that one integer width fits
all reports. Supply the width for a precise check.

For a manual estimate, a supplied `context.crossnobis` must match the
selected distance. The same holds for a single run pair's reported
`distance`. With multiple pairs, supply full precision for each pair's
`distance` or its `dot_product` and retained width. If every pair has
enough evidence, the reader checks the mean against all supplied reports.
The checks assume independent binary64 rounding to nearest with ties
to even. Zero denotes an exact zero because the manual estimator rejects
underflow to zero. Rounding and cancellation can hide differences.
If a pair lacks both numbers, the reader cannot check the mean. Keep the
original aggregate even when averaging rounded pairs gives another value.
Regenerate inconsistent reports from the original estimates.

Only figure and RDM exports accept custom distance column names.
Table A reads `distance` from prepared inputs. Publication inference
reads `crossnobis` from participant tables.
Set figure `y` and RDM `value_column` to the input distance column.
Only the RDM setting can be omitted, in which case it uses `crossnobis`.
For a custom name such as `distance_value`, remove any old
`aggregate.value` or `aggregate_within_participant.value` override,
or set it to the same name. Check `value_column` in the plan and export
manifests. Keep identifiers, grouping columns and support fields separate
from the distance. Use an actual repeated dimension such as `roi_label`
for averaging. Counts such as `feature_count` cannot define levels.
Use canonical column names such as `session_id`, `task_id` or `run_id`
for `across` and `pooled_across`. Rename a repeated column called
`session` or `ses` to `session_id` before export. A custom dimension such
as `wave` is fine. Participant labels, distances and summary statistics
cannot serve as repeated dimensions.

Each ROI, phase pool, figure category or RDM pair needs at least two
participants and one finite value per person after any declared averaging.
Separate cells can use different participants. Exports reject hidden repeats
and mixtures of visits, tasks, runs or computation methods within a cell.
For example, to summarize one visit across two equally weighted ROIs,
use this publication configuration fragment.

```yaml
entities: {session_id: ses-01, task_id: memory}
tables:
  roi_group_inference:
    filters: {session_id: ses-01}
  phase_pooled_group_inference:
    filters: {session_id: ses-01}
    groups:
      - roi_set_id: encoding_pair
        phase_id: encoding
        roi_labels: [RoiA, RoiB]
```

Disable phase pooling with `enabled: false` if unused. Explicit
`roi_labels: "*"` uses the observed ROI set within each cell. Every
participant must supply every level exactly once. A wildcard cannot detect a
level absent for everyone, so list expected ROIs when the design fixes them.

For figures, set `aggregate.group_by` to include `participant_id` and
the category column, and name the repeated dimension in `aggregate.across`.
For RDMs, participants and pairs define the groups. Enable
`aggregate_within_participant` and specify `across` there. Both use
a balanced mean. Supply a `levels` list in the aggregation mapping to
require specific levels even when one is absent throughout. Check
the participant rows for the included levels.

Use one measurement context throughout each group RDM. Keep the method,
session, task, run, direction, model, sources, variant, family, phase and
ROI fixed, or use identical levels across pairs for a pooled dimension.
A pooled ROI must also retain the same source across pairs. If you set
`aggregate_within_participant.group_by`, include `participant_id` and
omit the dimension being averaged. Additional grouping columns beyond
participant and pair identifiers must stay constant across the matrix.
Participant feature widths and the CV units contributing to a pair can vary.

Inspect `participant_support` in the RDM manifest. The value `common`
means every estimated pair used the same people. A value of
`pair_specific` triggers a warning even when counts agree. Each cell
averages everyone available for that pair. Check the subject-pairs TSV
before interpreting differences between cells, which may also reflect
differences in who contributed.

Give each condition a unique text ID and an optional display label.
Use no surrounding spaces. Matrix columns use the label when supplied
and the ID otherwise. These column names must be unique and cannot use
`condition_id`. Each `pair_mappings` entry links one `contrast_id` to
two distinct IDs in `condition_a` and `condition_b`. By default, map every
unordered pair once. Set `strict_all_pairs: false` and select only mapped
contrasts for a partial matrix. Set `symmetric: false` to fill only the
mapped direction. The diagonal is zero. Unmapped off-diagonal cells stay
blank and contribute no long rows.

Publication ROI and pooled phase inference read decimal distance text
exactly within the supported numeric range. Pooling retains the exact
rational mean through sign comparisons, rank ordering and bootstrap
interpolation. Check `signflip_input_policy` in the table manifest.
Use `crossnobis_ratio` in the ROI subject table and `pooled_mean_ratio`
in the phase subject table to recover the values used for inference.
Read them as text, for example `1/3`. The numeric `crossnobis` field is
rounded for display. Separate figure and RDM workflows still pool the
represented binary64 inputs and report their own `pooled_mean_ratio`.
Ratios can differ even if displayed measurements agree.
Keep the original distances and level membership for reruns. Reusing
rounded participant values can change ties and adjusted p-values.

A publication RDM summary marks imported counts as `count_source: reported`.
It cannot establish participant membership from those estimates alone.
Use neutral output labels for pooled visits, tasks or runs. For example,
omit the session label when publishing an RDM averaged across sessions.

Keep one measurement context and pooling method per `rdm_id`, including
the same pooled levels and ROI sources for every pair. Contrasts and
participant counts can vary by pair. Use separate matrices for different
sessions or ROI pools. In the summary TSV, give `pooled_across` and a
JSON array of distinct `pooled_levels` together. For example, a run mean
can use `run_id` with `["4","5"]`. Leave the flat `run_id` field blank
when pooling multiple runs. Labels `4` and `run-4` name the same level.
Reserve `mean_across_rois` for ROI means. When specifying `roi_sources`,
use `pooled_across` of `roi_label` and a JSON object with one key per
pooled ROI. An empty source name indicates an unknown source. If the row
also specifies `roi_source_name`, every entry must agree with it. For
mixed or unknown sources, leave that field blank and keep the mapping.

Keep pooling levels, source mappings and counts on the TSV rows.
Optional `pooled_row_count` and ROI-only `pooled_roi_count` must be
positive integers matching the number of distinct levels. Supplied pool
counts must agree across all pairs of the same `rdm_id`, even across
source files or when level details are missing. Equal counts alone cannot
establish which levels contributed. For the within-person method `none`,
any supplied pool count must equal one. Leave missing level details blank.

Report `within_participant_aggregation` for the within-person method
and `aggregation_across` for the group unit on each row or its publication
source. Keep these RDM declarations out of the publication and table
defaults. Repeated declarations must agree. Use `participant` for the group
unit. The aliases `participant_id`, `subject` and `subject_id` resolve to
`participant`. Omit unavailable settings or leave optional TSV fields
empty. Missing declarations remain `unknown`. Use trimmed, nonempty
text for explicit settings.

## Intervals and tests in experimental exports

For each cell, figures and RDMs estimate the arithmetic mean across
independent participants. Set `ci_level` on each figure or under each
RDM's `group_summary`. Use a numeric fraction strictly between zero and
one, such as `0.90`. The default is `0.95`. Publication ROI and phase
tables and their error bars always use `0.95`.

The two-sided Student interval uses the sample SD divided by the square root
of the participant count and `n - 1` degrees of freedom. This is exact for
independent, identically distributed normal observations. Check the
distribution, especially with small groups. A nonconstant sample requires
SciPy even for planning. If the interval cannot be computed, inspect the
environment, level and scale before retrying. Errors distinguish failed
SciPy or required imports, unavailable Student t functions and failed calculations or
invalid numerical results. Constant samples have no
estimated interval, t test or standardized effect. Their means appear
without error bars. Check `ci_method` for `student_t_two_sided` or
`not_available`. A blank variance
with `variance_status` set to `out_of_range` means the squared SD cannot
be represented even though the SD itself can. Rescale source distances
when an input, mean, quartile, interquartile range or bootstrap bound
rounds from a nonzero value to zero, or the standard error is too small
for reliable inference. A nonzero mean with a t statistic or standardized
effect that rounds to zero also stops the export. Check the participant
values since changing units cannot fix these ratios. Compact tables and annotations retain
extra digits when rounding would collapse an interval or displace its mean.

Publication imports RDM bounds as `ci_source: reported` and labels the
compact column `Reported CI`. The row and its source declaration must
agree on any known `ci_level` and `ci_method`. Missing metadata remains
`unknown`. Regenerate older RDM summaries to recover missing metadata.

- A declared `student_t_two_sided`, legacy `t_95_two_sided` or `percentile`
  interval requires two finite bounds with `ci_low < ci_high`.
- Use `not_available` when no interval was available and leave both
  bounds blank. If a declared method is missing its bounds, recover
  them from the source before importing.
- When the method is unknown in both the row and source, supply both
  finite, increasing bounds if reported, or leave both blank.

The legacy `t_95_two_sided` label implies a 95% confidence level.
For a reported Student interval, the two bounds must be compatible with
a symmetric interval about the mean. If both are present, SEM must match
SD divided by the square root of the count. A known level and either
dispersion measure let the importer check the margin using SciPy.
The reported Student count must be at most `2^53` so counts and degrees
of freedom can be represented exactly in double precision.
The checks allow half a unit in the last printed place of each estimate
and a small floating-point allowance. Preserve significant digits and
trailing zeros, including in scientific notation. Coarsely rounded values
may fit multiple levels. These checks cannot recover missing information
or verify the original sample.

### Publication statistics

Choose families and filters before inspecting results. For example, use
these settings with the participant configuration above.

```yaml
statistics:
  ci_level: 0.95
  ci_method: student_t_two_sided
  signflip_seed: 12345
  bootstrap: {enabled: true, draws: 1000, seed: 12345, method: percentile}
```

- `p_two` and `p_one_greater` test a zero mean using Student's t.
  `dz` divides the mean by the sample SD. The supplementary two-sided
  Wilcoxon signed-rank test assumes symmetry about zero under the null.
  The test encodes distinct absolute magnitudes in order and restores
  their signs, preserving exact ties and zeros for SciPy to rank.
  SciPy chooses the calculation with `method="auto"` and drops zeros
  with `zero_method="wilcox"`. Ties, zeros and SciPy version can affect
  the calculation. An unavailable test leaves `p_wilcoxon` blank.
  In `wilcoxon_method`, `scipy_auto_wilcox_two_sided` records a
  successful test, `dependency_unavailable` means SciPy or a required
  import could not load,
  and `unsupported_capability` means the installed SciPy lacks the
  required function or cannot implement the requested test. The existing
  `not_available` label covers all-zero samples and failed calculations.
  Planning and execution report a warning for each distinct failure.
  All-zero samples require no Wilcoxon calculation and produce no warning.
  Readers that accept a fixed set of method labels should recognize
  `dependency_unavailable` and `unsupported_capability`.
  Supplementary test failures leave the sign-flip
  probabilities and their correction family intact.
- `p_signflip` tests a zero center assuming the joint null distribution
  is invariant under independent sign reversals. It compares absolute sums
  including ties using the exact participant means. Through 28 participants
  the method counts all sign assignments, including repeats due to zeros.
  Larger groups use 100,000 independent assignments with replacement.
  With `b` exceedances among `B` draws the Monte Carlo p-value is
  `(b + 1) / (B + 1)`. Inspect the method, seed, draws and exceedances
  in the statistics rows. The default seed is 12345.
- Optional bootstrap intervals are disabled by default. When enabled,
  resample participants with replacement within each cell and take the
  linearly interpolated 2.5th and 97.5th percentiles of the means.
  Use integer seeds and at least two draws (default 1000). Increase draws
  to check stability. Constant samples and collapsed quantiles yield no
  bootstrap interval. Small samples can give poor percentile coverage.
- `q_FDR` uses Benjamini–Hochberg adjustment of every sign-flip p-value in
  each selected family. Its usual FDR guarantee assumes independence or
  suitable positive dependence. Cells can share participants and use the
  same random draws when seeds and sample sizes match. Check these
  assumptions for your design. ROI and phase tables are adjusted separately
  before figure filtering. Absent cells cannot be counted, so compare
  `fdr_family_size` with the planned tests. The default `fdr_by` lists are
  `[analysis_variant, phase_id]` for ROI and `[analysis_variant, roi_set_id]`
  for phase. Set a nonempty list of distinct identifiers on each table.
  Both allow `analysis_variant`, `family_id`, `phase_id` and `contrast_id`.
  ROI also allows `roi_label`. Phase also allows `roi_set_id` and
  `roi_family`, which requires explicit membership on every group.
  `fdr_by` and `fdr_family` in the output are JSON lists of keys and values.

Keep `statistics` at the publication level. Place `fdr_by` on each
inference table. Give each figure a distinct identifier and each figure or
RDM output a unique `output_basename`, including repeated plots of one
kind. Use letters, numbers, underscores, dots or hyphens in filename
stems. Start with a letter, number or underscore. Avoid trailing dots
and names that differ only in case or Unicode normalization.
Use nonempty display labels. Plans reject conflicting destinations.

### Writing experimental MVPA exports

For table, figure, RDM and publication exports, use a named `root_ref`
and a relative `path`. Omit optional paths to select defaults. Replace
blank paths, unknown template names and conflicting settings before
rerunning. Use one spelling for each setting. If you supply both `path`
and `relative_path`, or both `input` and `input_table`, they must agree.
Table sources also accept `distances_path`. A source link must resolve
within its named root. Keep output directories and filenames below the
named root free of symbolic links.

Use UTF-8 TSV inputs with unique, nonempty column names. Quote fields
containing tabs or line breaks and double any embedded quotation marks.
Check permissions, encoding, quoting and field sizes if a table fails to
load. Specify one input for the whole figure export. RDMs can override
their input individually. The RDM plan reports the default table’s
columns and row count only when an active matrix reads it. Check each
matrix’s `input_table` for its actual source.

Skip disabled exports and remove disabled table sources before planning.
Individual figures, RDMs and publication table families can use
`enabled: false`. With no active outputs, `executed` stays false.
For publication, remove `enabled` from the `tables` and `figures`
containers, individual phase groups and RDM summary sources. List only
the intended groups and sources, then review the FDR families. Omit
`figures.items` for the default plots or set it to `[]` to omit those
plots. Configure manuscript figures separately.

Inspect the plan, then pass the boolean `execute=True` to write. Choose
fresh destinations on a filesystem supporting hard links. Execution
stages all requested files together and checks for rendering failures,
fatal layout warnings and missing or empty files before publishing any.
Figure and RDM manifests hash their other outputs with SHA-256.

Files become visible one at a time, with manifests last. A competing
creator keeps its file. If a link fails, the exporter attempts to remove
its own links and reports any cleanup it cannot confirm. Check `valid`
and `executed` before using the complete set and inspect `errors` on
failure. If publication succeeds but staging cleanup fails, `executed`
stays true. Check `warnings` and inspect the output directory for a
remaining `.mvpa-` directory. Keep parent directories and published files
stable during the operation. There is no atomic switch for the whole set, protection against
hostile replacement or automatic recovery after a process or host crash.

Regenerate pooled figures, RDMs, publication tables and adjusted values
from original inputs if earlier exports rounded participant means before
inference. Keep related outputs together. Older error bars
could use a normal approximation. Seeded bootstrap and Monte Carlo
results can change because both now use sorted participant values.
`monte_carlo_block8_plus_one_v1` samples a uniform bit mask per block of
up to eight sorted signed weights. This preserves assignment multiplicity
and gives positive sampled p-values. Recompute adjusted values with them.

## Layer boundaries

- `packages/research-analysis` owns reusable pattern preparation, distance,
  summary, table, figure, publication, RDM, and statistical logic.
- `packages/research-neuro` owns pattern-source adapters, representation
  materialization, image extraction, and the local runtime transaction.
- `packages/research-bids` owns BIDS naming and derivative-path helpers.
- `packages/research-core` owns managed runtime orchestration, configuration
  loading, exact bundle resolution and readiness. Its CLI handles command
  arguments and presents the resulting plans and outcomes.
- `project/` overlays stay thin and contain reviewed configuration and exact
  unit manifests only.

## Public-alpha boundary

The project-level integration test exercises the checked-in synthetic table,
exact bundle handoff, 16 planned pattern rows, materialized loading, unchanged
native crossnobis mathematics, the complete 14-file transaction, portable
provenance, collision safety, and deterministic independent runs. That evidence
makes only the bounded local materialized-pattern path **Runnable locally** in
the [capability matrix](capabilities.md).

Image/FSL execution, real imaging inputs, HPC, deferred adapters, custom
scientific configurations, and all RDM/report/export/publication surfaces remain
**Experimental or external-runtime**. No SPM adapter is implemented or claimed.

Any proposal to broaden this boundary must follow the current
[capability matrix](capabilities.md) and the remote design and acceptance
requirements in [ADR-0022](decisions/ADR-0022-headline-hpc-execution-contract.md)
and [ADR-0023](decisions/ADR-0023-hpc-safety-primitives.md), where applicable.
Treat any study-specific MVPA material as private unless it has been
independently rewritten as a deterministic synthetic example.
