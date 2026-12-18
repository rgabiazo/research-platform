# research-neuro

> **Alpha status — mixed support.** The checked-in coordinate-sphere ROI,
> generic NIfTI extraction, and prepared-pattern crossnobis examples are
> **Runnable locally** within their documented synthetic contracts. Advanced
> ROI paths, image-backed MVPA, FEAT, DeepPrep, fMRIPost-AROMA, and external
> neuroimaging-tool execution remain **Experimental or external-runtime**.

`research-neuro` owns reusable neuroimaging semantics and adapters. Package
ownership identifies where behaviour belongs; it is not evidence that every
adapter or execution path is currently supported.

## Ownership and boundaries

This package owns:

- generic NIfTI utilities and neuroimaging metadata inspection;
- coordinate-sphere and other ROI contracts, mask construction, value
  extraction, readiness checks, and neuroimaging-specific runtime safety;
- neuroimaging pattern-source discovery and extraction contracts;
- the prepared-vector `materialized_pattern_table` adapter and its
  neuroimaging-specific exact-unit runtime handoff;
- DeepPrep, fMRIPost-AROMA, FSL FEAT, Featquery, and related tool-specific
  adapters and command construction;
- general event-file inspection and FEAT-specific event and confound checks.

It does not own:

- BIDS entity ordering or reusable derivative naming, which belong in
  `research-bids`;
- generic crossnobis/RDM mathematics, statistics, or tabular association
  methods, which belong in `research-analysis`;
- top-level workspace orchestration, which belongs in `research-core` and the
  `rp` CLI;
- SSH, rsync, SLURM, or remote-safety mechanics, which belong in
  `research-hpc` and `ops/`;
- project-specific contrasts, cohorts, ROI definitions, task mappings, or
  scientific validity decisions.

Private or study-specific configuration belongs in a private project overlay.
Do not add participant identifiers, local paths, site details, or scientific
defaults to reusable package code or public examples.

## Relationship to `rp`

The supported local examples are exposed through the integrated `rp analysis`
lifecycles. Package modules remain available for advanced Python consumers, but
there is no separate `research-neuro` console command and no promise of a
single stable high-level Python SDK.

`rp` resolves project configuration and delegates neuroimaging behaviour to
this package. It does not make an experimental adapter supported merely by
exposing a command or configuration schema.

## Runtime plan and command preview

The FEAT, DeepPrep and fMRIPost-AROMA adapters check both paths before
creating designs, filters or controls. Choose separate fresh paths with
stable, unlinked parents. Keep them outside input files, result trees,
markers and other generated files. Use one writer. A repeat must match
both files byte for byte, including the rendered environment. The files
must be readable and the preview executable by its owner. The writers
leave matching files and permissions unchanged.

In new container plans, `step.container_env` records settings already
passed inside the container through Docker `-e` or Apptainer and
Singularity `--env`. The preparation and processing commands inherit the
host environment at launch. Check site variables and shell startup files
on the execution host. A preview cannot verify their effective values.

Use `env` for host overrides on native FEAT steps or explicit Python
commands, including preparation. The command preview renders these
overrides once per command and requires shell variable names. Older
container plans with `env` still override the host. Generate fresh plans
and previews before running, and read `container_env` in code that
inspects container settings.

The adapters stage the preview and JSON beside their destinations, with
owner-only modes `0700` and `0600` respectively. The filesystem must
support hard links. They publish the JSON last and attempt to remove
their own new links if interrupted. The two links are separate operations.
A crash or I/O failure may leave support files or incomplete controls.
Preserve them for diagnosis and choose a fresh run if an exact repeat
is unavailable. A matching pair alone cannot prove the inputs or results.

The managed BIDS runners record `step.input_sha256` on the execution
host. This digest covers selected paths and file revisions (device,
inode, size, modification and change times in nanoseconds). FEAT also
hashes EV, confound and observed timing metadata bytes. Selected images
and required Recon files must be nonempty and use file revisions only.
FEAT still accepts empty EVs under `empty_ev_policy: as_zero`.
Keep these inputs stable, with
one link per file and real parent directories. Copies, scratch moves
or different filesystem views across compute nodes can invalidate the
review. Preserve the old run and choose a fresh ID if inputs change.

Each unit check covers its own steps. Plan review and aggregation cover
all units. Between commands the runner rechecks run controls and the
next step's selected inputs and design or filter, where applicable.
These checks assume an exclusive workspace. They cannot
detect every change during a command, authenticate unrecorded sidecars
or external dependencies, or validate scientific results. Direct Python
process execution does not perform the managed review.

For Python callers, `build_batch_runtime_plan` for fMRIPost-AROMA normally
prepares filters and returns the plan without writing the pair.
`write_runtime_plan` and `write_command_script` each publish one file
independently. Use the declared paths when present. These helpers can
check only the roles supplied in the plan.

## Percent signal change in Python

For an already fitted contrast, use aligned arrays and a positive signal
baseline from the same model. Record the contrast direction, baseline
definition and source of each scale factor. The caller verifies these
assumptions. This calculation does not fit models or combine runs.

```python
from research_platform.neuro.psc import compute_percent_signal_change

result = compute_percent_signal_change(
    [2, -1, 6], [200, 100, 300],
    contrast_id="task_minus_rest", level="run", scaling="height", height=1.5,
)
assert result.mean_psc == 1.0
```

Use `level="run"` or `"fixed_effects"`. Choose `scaling="signal"` for an
effect already in baseline units, or `"height"` for a coefficient requiring
one positive effective contrast height. Only use `"fixed_heights"` when a
compatible fixed-effects coefficient requires both the fixed `height` and
the recorded `mean_run_height`. Never rescale an existing percentage.

The calculation divides each scaled effect by its own baseline, multiplies
by 100 and averages eligible voxels equally. The example gives 1.5%, −1.5%
and 3%. Under the recorded-height convention, interpretation depends on
design scaling and event timing. An isolated trial may require a different
contrast. Generic ROI means remain in map units. FSL Featquery is separate.

Supply unmasked, equal-shaped real arrays of at most 64 bits and an optional
same-shaped binary `mask`. Selected integers must lie within ±`2^53`.
Zero and negative estimates are valid. A nonfinite estimate or nonpositive
or nonfinite baseline withholds the entire result (`invalid_voxels`) by
default. Explicit `invalid_voxels="omit"` allows `partial` results.
Check `result.to_dict()` for status and counts. Reasons can overlap.
Only `ok` and `partial` have a mean. An empty selection or no eligible
voxels after omission gives `no_support`. Unavailable locations in
`result.voxel_psc` are NaN. Overflow and nonzero results rounded to zero
raise an error even with omission enabled.

For aligned NIfTI files and an ROI mask, see
[percent signal change from fitted images](../../docs/roi-workflows.md#percent-signal-change-from-fitted-images).
Use `research_platform.neuro.psc_files.compute_psc_from_files` to check the
grid and declared inputs or read COPE heights from a selected FEAT directory.
Pass `plan_only=True` to defer voxel checks and calculation. The standalone
`rp analysis roi psc` command uses the same service without a project or FSL.
Use `--output` (`output_path` in Python) to save a usable result to a new
local JSON file. For [managed native PSC](../../docs/roi-workflows.md#managed-native-psc),
use `backend: native_psc` in an extraction set with a target per fitted
contrast and one or more explicit ROI masks. Values and local QC tables
use the existing ROI runtime transaction.

## Reading FEAT design metadata

Use `parse_fsl_design_ev_titles` and `map_conditions_to_pe_numbers` from
`research_platform.neuro.fsl.feat_design`. Check the complete parse
result for errors and duplicate names before filtering. A parsed EV row
retains its main PE number when filtered or reordered. A manually
constructed title row without column metadata assumes one column per
index. Check mapping errors before using image names. The helpers check
internal consistency. Callers must verify that supplied rows and files
belong to the intended design and run, and separately check contrast
direction and estimability. See
[FEAT estimate numbers](../../docs/mvpa-crossnobis.md#feat-estimate-numbers)
for supported layouts and contrast selection.

For [subject-level localizer fixed-effects planning](../../docs/roi-workflows.md#planning-subject-level-localizer-fixed-effects-in-python),
use `plan_localizer_fixed_effects` from `research_platform.neuro.localizer_ffx`.
Review the per-run title, COPE and VARCOPE mapping and exclusions before
using a plan. The planner reads design metadata without running FSL.
Keep the local inputs stable and
[check saved plans](../../docs/roi-workflows.md#checking-a-saved-localizer-plan)
before use. Regenerate older plans or plans whose inputs have changed.
[Local execution](../../docs/roi-workflows.md#executing-a-localizer-job-in-python)
checks image grids, mask support and merged volume order and stages the
files for each job. Tests use a simulated FSL runner.
Keep the plan and full result together for the
[read-only product check](../../docs/roi-workflows.md#checking-completed-fixed-effects-products).
Use `require_verified_execution=True` to require matching command records
and product hashes before handoff.
For [LOSO matching](../../docs/roi-workflows.md#matching-localizer-products-to-a-loso-roi-set),
provide the ROI document and confirm the participant subset, paths and
contrasts selected by the ROIs. Check `handoff.valid` first. In a valid
handoff, an available job has no matched ROI input.

For [FEAT ROI extraction](../../docs/roi-workflows.md#percent-signal-change-with-fsl-featquery),
keep one image per COPE and mask stem. Check both indices in the
managed plan. For example, `visit.gfeat/cope2.feat/stats/cope1` selects
source `cope` 2 and `local_cope` 1. Review each planned output before
using `runtime.existing_output: replace`. This replaces the whole query
directory, including other files beside the report. Review past PSC commands that
passed `.nii` or `.nii.gz` to `featquery -p` because FSL may have returned
a raw mean. The current command passes the extensionless COPE for PSC.
Managed raw and PSC preflight requires a nonempty binary source mask
and checks optional sidecar counts and participant declarations.
[Managed PSC](../../docs/roi-workflows.md#managed-psc-checks) also requires
the existing baseline, design heights and an independently checked
returned mask. Review the selected local index, heights and distinct
mask and report counts in QC. Verify the installed tool's conversion
independently.

For a [standalone FEAT smoke check](../../docs/mvpa-crossnobis.md#standalone-feat-smoke-check),
use the local command or `compute_manual_crossnobis_smoke` from
`research_platform.neuro.mvpa.manual_smoke` with the `analysis` extra.
Supply independent FEAT runs, a binary ROI mask and three-column event
timings. The check is experimental and read-only unless you request a new
JSON file.

## Experimental FEAT timing

`research_platform.neuro.fsl.infer_nvols_and_tr` returns a volume count
and constant TR in seconds. Invalid or unresolved timing raises
`ValueError`. NiBabel reads NIfTI-1 and NIfTI-2 headers. A limited
NIfTI-1 header reader also works without NiBabel.

Pass derivative and raw dataset roots in `metadata_search_roots` to
include inherited timing. For sibling pipelines, the helper uses a
single raw root or a `derivatives/` directory. With multiple roots, it
first excludes the closest declared ancestor of the image. If more
than one candidate remains, it skips sibling discovery. A pipeline
directly under `derivatives/` never expands into nested pipelines.

For nonstandard layouts, supply additional dataset roots or explicit
JSON files in `metadata_paths`. For explicit files the helper checks
run labels on both the supplied and resolved paths.
Explicit intervals must agree with effective sidecar values. See
[BOLD timing and volume count](../../docs/analysis-workflows.md#bold-timing-and-volume-count)
for supported locations, units, overrides and runtime evidence.

FEAT validation reads every numeric row. Event files require exactly
three columns and nonnegative durations. For `validate_confounds_rows`,
pass the retained volume count as `npts`. The FSF itself retains the
full input count. See [event timing and confound rows](../../docs/analysis-workflows.md#event-timing-and-confound-rows)
for the timing origin and file format.

## Install from a source checkout

The alpha packages are not published on PyPI. From the repository root, use a
supported Python 3.11 or 3.12 interpreter:

```bash
bash ops/envs/dev/bootstrap.sh --profile minimal
source .venv/bin/activate
python -c "import research_platform.neuro"
```

See the [source-checkout quickstart](../../docs/onboarding/quickstart.md) for
the complete environment and smoke-check procedure.

## Checked-in local ROI example

The `project-example` ROI path uses deterministic regular-grid NIfTI fixtures.
It builds two coordinate-sphere masks and extracts mean, median, and voxel
count from one synthetic value image:

```bash
rp analysis roi validate toy-spheres --project project-example
rp analysis roi doctor toy-spheres --project project-example
rp analysis roi build toy-spheres --project project-example
rp analysis roi build toy-spheres --project project-example --execute

rp analysis roi extraction validate toy-values --project project-example
rp analysis roi extraction doctor toy-values --project project-example
rp analysis roi extraction run toy-values --project project-example
rp analysis roi extraction run toy-values --project project-example --execute
```

The commands without `--execute` validate readiness or render a plan. Execution
writes masks, portable sidecars, extraction rows, and run-specific QC beneath
the ignored artifact root. It does not alter the input dataset or publish a
canonical derivative. Reusing an occupied configured destination fails before
changing the existing result.

For [spheres and peak locations](../../docs/roi-workflows.md#example-coordinate-sphere-roi),
verify that the header declares spatial units and a coded transform.
Coordinates use millimetres. Rebuild masks and recompute summaries if
earlier builds used images in metres or microns.

For generic NIfTI summaries, compare `voxel_count` (mask size) with
`valid_voxel_count` (finite selected intensities) in QC. Statistical rows
need at least one finite value. Count-only requests retain zero counts.
Check the [ROI workflow guide](../../docs/roi-workflows.md#example-generic-nifti-extraction)
for image and grid requirements, scaling limits and reasons for excluded rows.
Generic ROI extraction, image-backed MVPA and localizer fixed effects
check handedness across coded transforms and selected affines. In addition
to absolute affine tolerance `1e-5`, displacement must stay within `0.01`
voxel per axis across the full field in both grids.
When decoding selected voxels, extraction rechecks signals at risk of
precision loss from cancellation between the scaled value and stored
offset. For integer images with a nonzero offset, it also checks rounding
error against the size of one stored step. Recompute affected summaries
and patterns from the original images.

The evidence verifies two nonempty seven-voxel masks on a synthetic regular
grid. It does not establish anatomical validity, atlas validity, registration
quality, or suitability for real imaging data.

## Checked-in prepared-pattern crossnobis example

The `toy-crossnobis` example consumes invented ROI-final vectors from the fixed
`materialized_pattern_table` v1 contract. It does not load images or apply ROI
masks:

```bash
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

Validation, doctor, planning, and the first `run` preview are non-mutating. The
final command authorizes one failure-safe 14-file runtime transaction. The
runtime `distances.tsv` is an RDM-ready pairwise-distance table, not an exported
RDM. It is stored at `analysis/prepared-distances/distances.tsv`. RDM, figure,
report, derivative, and publication exports remain separate advanced surfaces.

When adapting the example, check the
[comparison and threshold settings](../../docs/mvpa-crossnobis.md#configuring-comparisons-and-thresholds).
The materialized CLI checks full usable coverage and scalar event thresholds
before optional row filtering. The selected engine determines the required
condition coverage afterward. Planning checks scalar metadata and hashes the
source bytes. Execution verifies the digest before decoding selected vectors.

The fixture contains two invented subjects, two runs, two conditions, and two
ROIs represented by 16 prepared-vector rows. This verifies bounded software
behaviour and exact-unit handling, not image-backed extraction or real-data
MVPA. FSL/image execution, real-data MVPA, HPC, RDM/report exports,
publication, and deferred adapters remain Experimental or external-runtime.

## Inputs and outputs

| Surface | Inputs | Result |
| --- | --- | --- |
| Coordinate-sphere ROI | Reviewed sphere definitions and a compatible reference NIfTI | Binary NIfTI masks and portable JSON sidecars under the configured artifact root |
| Generic NIfTI extraction | Existing masks, a value NIfTI, and configured statistics | Primary values TSV plus run-specific QC/audit output |
| Prepared-pattern MVPA | Fixed v1 ROI-final vector table, exact bundle units, condition/ROI/CV identities | Failure-safe runtime records and an RDM-ready pairwise distance table |
| Advanced ROI and image MVPA | User imaging/FEAT inputs, reviewed geometry and scientific metadata, and optional tools | Experimental planning or external-runtime behaviour only |
| Tool adapters | User-owned BIDS/derivative inputs and tool/runtime configuration | Discovery, selection, or command/runtime plans; not general execution support |

Generic crossnobis computation remains an analysis-package responsibility.
`research-neuro` owns the neuroimaging input adapter, prepared-pattern
validation, and runtime handoff around that mathematics.

## External dependencies and limitations

The package depends on `research-core` for environment value resolution and
[container cache preparation](../../docs/how-to/hpc-setup.md#container-cache-requirements),
on `research-utils` for text
helpers, atomic writes, and output-path checks, and on `nibabel>=5.0`. The
`bids` extra adds `research-bids` for BIDS entities, paths, naming, and the events
semantics behind `research_platform.neuro.events`; the `analysis` extra adds
`research-analysis` for the crossnobis smoke module. The repository
bootstrap installs the coordinated package closure for the bounded local
examples.

FSL, ANTs, Nextflow, Apptainer or another container runtime, DeepPrep images,
fMRIPost-AROMA images, scheduler access, and real imaging inputs are not
bundled. Their presence in adapters or tests does not establish live execution,
scientific validity, or support on an arbitrary workstation or cluster.

Calling `execute_runtime_plan` directly for FEAT or fMRIPost-AROMA runs
the declared container preparation before the workflow commands, even if
a preparation marker already exists. The preparation command can reuse
an existing image. A zero status confirms process exits only. Check the
expected outputs and reports separately.

Advanced ROI surfaces include LOSO/group-map planning and execution, FSL
Featquery, FSL/ANTs transforms, publication helpers, and real FEAT/BOLD inputs.
They remain experimental or external-runtime despite unit tests around
synthetic or mocked boundaries.

The [LOSO example](../../docs/roi-workflows.md#example-loso-modela-style-roi-set)
shows how to check fold membership, complete inputs and cache reuse.
The example's cleanup policy removes the runtime cache after successful publication.
Managed builds preserve the declared training order in the FLAME1 execution
plan and the group-map sidecar. Execution uses staged output paths, and the
sidecar records portable references to final paths.
Distinct participant IDs and files alone cannot establish independence.

The experimental `percent_signal_change` route requires local FSL for
execution. Verify the design and conversion independently before using
PSC estimates.

Likewise, image-backed MVPA, FEAT-derived PE discovery, real-data MVPA, HPC
execution, and deferred BIDS-derivative, Nilearn, or surface adapters are not
covered by the prepared-vector example. No SPM adapter is implemented or
claimed.

For [image-backed MVPA extraction](../../docs/mvpa-crossnobis.md#image-grid-and-centering-checks),
regenerate patterns and IDs together when moving from index-only hashes to
grid-aware hashes. Matching voxel indices alone cannot establish common
spatial coordinates. Check registration separately.

## Evidence and authority

The support boundary comes from the accepted architecture, capability matrix,
and ADRs rather than package ownership or API presence. Focused tests verify
synthetic NIfTI geometry and extraction, collision refusal, portable paths,
prepared-vector schema and source digests, exact-unit crossnobis output, and
mocked advanced adapters.

Further reading:

- [ROI workflows](../../docs/roi-workflows.md)
- [MVPA and crossnobis](../../docs/mvpa-crossnobis.md)
- [Capability matrix](../../docs/capabilities.md)
- [Architecture and package ownership](../../ARCHITECTURE.md)
- [ADR-0005: BIDS tool adapter seam](../../docs/decisions/ADR-0005-bids-tool-adapters.md)
- [ADR-0008: analysis action and first-level FEAT](../../docs/decisions/ADR-0008-analysis-action-and-first-level-feat.md)
- [ADR-0011: reusable ROI foundations](../../docs/decisions/ADR-0011-reusable-roi-workflow-foundations.md)
- [ADR-0012: MVPA crossnobis foundation](../../docs/decisions/ADR-0012-mvpa-crossnobis-foundation.md)
- [ADR-0017: materialized MVPA pattern tables](../../docs/decisions/ADR-0017-materialized-mvpa-pattern-tables.md)
- [ADR-0018: exact-unit MVPA transactions](../../docs/decisions/ADR-0018-mvpa-exact-unit-runtime-transactions.md)
