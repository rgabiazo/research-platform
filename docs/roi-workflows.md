# Reusable ROI Workflows

> **Alpha status — Runnable locally for the checked-in generic path.**
> `project-example` now provides deterministic synthetic NIfTI inputs and a
> verified project-level coordinate-sphere build and generic-NIfTI extraction
> path. LOSO, featquery, transforms, real BOLD/FEAT inputs, and HPC execution
> remain experimental or external-runtime; atlas-label and data-driven hooks
> remain scaffolds.

This document describes the reusable ROI workflow foundation.

The foundation provides validation, provenance, BIDS-like derivative paths,
and thin lifecycle CLI commands; generic NIfTI ROI geometry, mask writing, peak
selection from existing statistical maps, and non-FSL extraction helpers;
local, config-driven commands for generic ROI mask builds and generic
extraction tables; local FSL-backed leave-one-subject-out (LOSO) group-map
planning and ROI mask creation from existing subject-level fixed-effects
COPE/VARCOPE inputs; and local FSL `featquery` extraction from existing FEAT or
fixed-effects COPE-style directories using configured ROI masks, including
LOSO masks.

None of these commands estimates subject-level fixed effects, runs general
group FEAT orchestration, changes LOSO FLAME1 generation beyond consuming
existing masks, adds analysis-bids runtime stages, or stages/submits any HPC
ROI jobs.

Use the [read-only fixed-effects handoff](#checking-completed-fixed-effects-products)
to inspect subject-level localizer COPE, VARCOPE and mask outputs before
planning a LOSO ROI build.

MNI-to-T1w ROI transform planning is also available in `research-neuro` as a
plan-only preflight surface. It inventories existing MNI-space ROI masks,
target T1w or subject-specific FEAT/MVPA reference images, ordered transform
chains, planned transformed-mask paths, and QC checks to perform during explicit
execution. It renders shell-safe `antsApplyTransforms` argv vectors and checks
whether `antsApplyTransforms` is available on `PATH` or supplied as an explicit
executable path. The planner remains no-write.

Step 6B adds explicit package APIs in `research_platform.neuro.roi_transforms`
to validate, select, and execute already-planned MNI-to-T1w ROI transform jobs.
Execution runs exactly the planned ANTs argv vector, refuses unplanned or
unsafe writes by default, then performs actual transformed-mask QC: output
existence, reference geometry match, binary mask validation, voxel count and
empty/small-mask thresholds, optional coverage-mask overlap, nearest-neighbor
interpolation provenance, and ordered transform-chain provenance. ANTs remains
an external runtime dependency; the package does not install it. This support
now has a thin CLI lifecycle under `rp analysis roi transform`. It does not
create LOSO masks, run FSL, run MVPA extraction, or write visualization/report
outputs.

## Package Boundaries

- `research-neuro` owns reusable ROI set, extraction set, and sidecar validation,
  plus generic NIfTI image IO, geometry, masks, peak selection, sidecar writing,
  extraction metrics, and local generic ROI execution.
- `research-bids` owns BIDS-like ROI derivative path naming helpers.
- `research-core` exposes thin lifecycle and local execution commands that
  locate project config, resolve project roots, and delegate validation/runtime
  behavior.
- Project overlays stay thin and may carry ROI YAML under `config/analysis/`.

Suggested project config locations:

```text
project/<project-name>/config/analysis/roi_sets/<roi-set>.yaml
project/<project-name>/config/analysis/roi_transforms/<transform-set>.yaml
project/<project-name>/config/analysis/extraction_sets/<extraction-set>.yaml
```

## Public Toy ROI Quickstart

The checked-in `project-example` overlay provides a complete local example. It
uses the small regular-grid images in `datasets/ds-roi-example`, the named
`roi_example` root, two 2.1 mm spheres named `SeedA` and `SeedB`, and the
synthetic `sub-toy01`/`ses-01`/`exampletask` entities. Every input value is an
algorithmic invention; the images are visibly non-anatomical and exist only to
verify generic ROI mechanics.

From the repository root, run the lifecycle in this order:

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

The commands without `--execute` only validate or print a plan. The checked-in
configuration directs runtime masks, sidecars, extraction tables, and QC output
beneath the ignored `artifacts/project-example/toy-roi/` root; it does not
modify the canonical input dataset and does not publish a canonical derivative.
Set `ARTIFACTS_ROOT` to a fresh disposable directory before the sequence if you
want an isolated run. A repeated execution into an occupied destination fails
before changing the first result because `runtime.existing_output` is `fail`.
The mask sidecars and primary values table use portable identifiers. The QC
table is a run-specific execution audit and may retain resolved local input and
mask paths, so do not publish the artifact tree as a canonical derivative.

Regenerate or non-mutatingly verify the input fixtures with:

```bash
python3 ops/scripts/generate_toy_roi_fixtures.py
python3 ops/scripts/generate_toy_roi_fixtures.py --check
```

See the [dataset provenance](../datasets/ds-roi-example/README.md) for the exact
voxel and affine formulas. This bounded example verifies local
`coordinate_sphere` building and `generic_nifti` mean, median, and voxel-count
extraction only. It is not evidence for ROI analysis on real imaging data or
for any external-runtime backend.

## Beginner Local Lifecycle

The beginner contract is config-first. Start with the dependency-light
`coordinate_sphere` template, then review the generated YAML before validating,
checking readiness, reviewing the plan, and executing only after review:

```bash
rp analysis roi init <name> \
  --project <project> \
  --template coordinate_sphere

rp analysis roi validate <name> \
  --project <project>

rp analysis roi doctor <name> \
  --project <project>

rp analysis roi build <name> \
  --project <project>

rp analysis roi build <name> \
  --project <project> \
  --execute
```

Generic NIfTI extraction follows the same review boundary:

```bash
rp analysis roi extraction init <extraction-set> \
  --project <project> \
  --roi-set <roi-set> \
  --template generic_nifti

rp analysis roi extraction validate <extraction-set> \
  --project <project>

rp analysis roi extraction doctor <extraction-set> \
  --project <project>

rp analysis roi extraction run <extraction-set> \
  --project <project>

rp analysis roi extraction run <extraction-set> \
  --project <project> \
  --execute
```

For [native percent signal change](#managed-native-psc), supply an extraction
set directly and use the same validate, doctor and run commands. For one
local ROI without project configuration, use [the standalone command](#standalone-command).

Generic ROI construction and `generic_nifti` extraction each plan one configured
entity. Keep the same singular `subject` identity in the ROI and extraction
YAML; a session remains optional, while the existing subject, task, and space
requirements still apply. A single `--subjects` value can replace the scaffold
subject, but generic execution does not expand a list or create Cartesian
combinations. Multi-subject lists and inclusive ranges belong to the advanced
`loso_group_map` ROI and FSL `fsl_featquery` extraction scaffolds.

`validate` checks the YAML schema and portable configuration structure. A
fresh scaffold can therefore be schema-valid before its placeholder inputs
exist. `doctor` performs the read-only execution-readiness checks and reports
separate `schema_valid` and `ready_for_execution` fields. A not-ready doctor
report exits nonzero and names the input, dependency, tool, geometry, output,
or deferred-runtime finding that needs attention.

`build` and `extraction run` print JSON plans by default. Planning creates no
outputs, temporary files, publication artifacts, or external-tool processes.
Adding `--execute` is the only authorization for local ROI output mutation.
`list` and `show` are supporting inspection commands; see `rp analysis roi
--help` and the subcommand help for their concise interfaces.

## Bring your own 3D NIfTI pair

The runnable generic route builds one coordinate-sphere mask from one 3D
reference NIfTI, then summarizes one 3D value NIfTI inside that mask. Register
the private input directory in `config/analysis.yaml`; this declaration expands
only the named environment variable and neither copies nor publishes data:

```yaml
analysis:
  external_input_roots:
    private_inputs:
      label: private-inputs
      local_root: ${RP_PRIVATE_INPUT_ROOT}
      sync_enabled: false
```

The ROI document at `config/analysis/roi_sets/private-sphere.yaml` is one
configured entity. This complete example deliberately omits the optional
session; if a session is supplied, use the same singular identity in both
documents and filenames.

```yaml
roi_set:
  name: private-sphere
  subject: sub-example01
  task: exampletask
  space: ExampleNative
  outputs:
    root_ref: artifacts_root
    path: private-roi/build
  runtime:
    existing_output: fail
  rois:
    -
      label: SeedA
      family: coordinate_sphere
      backend: generic_nifti
      desc: CoordinateSphere
      reference_image:
        root_ref: private_inputs
        path: images/sub-example01_task-exampletask_space-ExampleNative_desc-reference.nii.gz
      coordinate:
        - 0.0
        - 0.0
        - 0.0
      radius_mm: 4.0
```

The matching extraction document at
`config/analysis/extraction_sets/private-values.yaml` uses the mask planned by
that ROI set and the same subject, task, and space:

```yaml
extraction_set:
  name: private-values
  roi_set: private-sphere
  subject: sub-example01
  task: exampletask
  space: ExampleNative
  outputs:
    root_ref: artifacts_root
    path: private-roi/extraction
    format: tsv
  runtime:
    existing_output: fail
  targets:
    -
      name: PrivateValues
      backend: generic_nifti
      desc: PrivateValues
      metrics:
        - mean
        - median
        - voxel_count
        - valid_voxel_count
      inputs:
        root_ref: private_inputs
        path: images/sub-example01_task-exampletask_space-ExampleNative_desc-values.nii.gz
      roi_labels:
        - SeedA
```

Set and inspect the root, then validate, check readiness, review each plan, and
authorize each execution separately:

```bash
export RP_PRIVATE_INPUT_ROOT=/path/to/private-inputs
PROJECT_NAME=my-private-project

rp config validate --project "$PROJECT_NAME"
rp config paths --project "$PROJECT_NAME"
rp analysis roi validate private-sphere --project "$PROJECT_NAME"
rp analysis roi doctor private-sphere --project "$PROJECT_NAME"
rp analysis roi build private-sphere --project "$PROJECT_NAME"
rp analysis roi build private-sphere --project "$PROJECT_NAME" --execute
rp analysis roi extraction validate private-values --project "$PROJECT_NAME"
rp analysis roi extraction doctor private-values --project "$PROJECT_NAME"
rp analysis roi extraction run private-values --project "$PROJECT_NAME"
rp analysis roi extraction run private-values --project "$PROJECT_NAME" --execute
```

Replace `/path/to/private-inputs` only in the local shell; do not commit that
literal path. Generic ROI construction and extraction do not expand subject
lists or create Cartesian combinations. The reference and value images must
each be 3D and expose a finite 4x4 affine. The configured xyz coordinate is a
world-millimetre coordinate, the radius must be positive, and the resulting
sphere must contain at least one in-grid voxel. The value image and mask must
pass the [extraction grid checks](#example-generic-nifti-extraction).
This path performs no resampling, registration, transforms or 4D
time-series analysis.

Only finite selected values contribute to numeric summaries. `voxel_count`
counts every voxel selected by the binary mask. `valid_voxel_count` counts
the selected voxels whose value is finite, including zeros. Review a difference between those counts
before interpreting a summary. A successful one-ROI build produces one binary
`*_mask.nii.gz` and one matching `*_mask.json` sidecar. Extraction produces one
`*_roiextract.tsv` values table and one `*_roiextract_qc.tsv` audit table. With
multiple configured ROI labels, the build produces a mask/sidecar pair per ROI.
The QC table retains every action and both counts. The values table retains
only included actions and the requested measurements.

`runtime.existing_output: fail` preserves existing outputs. A collision or
failed transaction is not a request to delete the old tree: inspect the mask
sidecars, values/QC tables, and any transaction recovery material, then choose
a new configured artifacts path. QC can contain identifiers and resolved local
input paths, so treat the artifact tree as private. This recipe validates file
geometry and software contracts, not anatomy or scientific appropriateness.
FSL, ANTs, SPM, real-data pipelines, and multi-entity execution are outside
this local generic route.

## Advanced and External-Runtime Interfaces

MNI-to-T1w transforms are an advanced interface. They require
user transform/reference inputs and ANTs for execution:

```bash
rp analysis roi transform validate <transform-set> --project <project>
rp analysis roi transform doctor <transform-set> --project <project>
rp analysis roi transform plan <transform-set> --project <project>
rp analysis roi transform run <transform-set> --project <project>
rp analysis roi transform run <transform-set> --project <project> --execute
```

The `loso_group_map` and `fsl_featquery` templates are also advanced,
external-runtime surfaces. They consume existing fixed-effects/FEAT inputs and
require FSL; they are not the beginner local path. The optional
`research_platform_fsl_ffx` scaffold profile expresses the platform's reusable
FSL fixed-effects layout, but does not install FSL or supply imaging inputs.

Scaffolded YAML is project configuration only. If a YAML file is for one
person's local study run, it can stay local and untracked unless the team
intentionally wants that project overlay committed. Use a distinct named-root
output path for each project or run so independent experiments do not target
the same ROI outputs.
Tracked ROI and extraction YAML should not contain literal personal absolute
paths. It is safe for raw YAML to use environment-root placeholders that expand
to local absolute paths at runtime; validation checks the raw configured strings
for the personal-path policy, while doctor and plan-only commands use the
expanded paths for existence checks and runtime planning.

## Scaffold ROI Configs

Use scaffold commands to create editable starter YAML under a project overlay:

```bash
rp analysis roi init example_rois --project project-demo --template coordinate_sphere
rp analysis roi extraction init example_values --project project-demo --roi-set example_rois --template generic_nifti
```

These commands scaffold configs only. They do not create ROI masks, run FSL,
run featquery, or extract values. The generated YAML is the reproducible source
of truth. Review and edit it for project-specific images, coordinates,
entities, output policy, masks, contrasts, thresholds, metrics, and labels
before planning or executing a build or extraction.

Template choices and their runtime requirements are listed by each init
command's `--help`; invalid-template errors list the same choices. The local
NIfTI templates still require user-provided image inputs. Atlas and custom-hook
templates are deferred scaffolds, while LOSO and featquery require FSL.

`--dry-run` previews the destination and complete YAML without writing.
`--force` replaces only an existing scaffold configuration; it never authorizes
runtime output replacement. Advanced scaffold override options remain
available for compatibility and are grouped separately in command help. Keep
path patterns, subject selectors, contrasts, thresholds, metrics, external
runtime settings, and other analysis choices in YAML rather than turning the
init command into a long invocation.

## ROI Families

The schema recognizes these ROI families:

- `manual_mask`
- `coordinate_sphere`
- `atlas_label`
- `functional_threshold_map`
- `loso_group_map`
- `data_driven_hook`

Local execution covers `generic_nifti`, `fsl_flame1` LOSO builds and the
`native_psc` and `fsl_featquery` extraction backends. Other recognized
names include `nilearn`, `freesurfer` and `ants`.
Plan-only validation does not import or require FSL, Nilearn, FreeSurfer, ANTs,
or surface/CIFTI tooling.

Config-driven local builds cover:

- `coordinate_sphere` masks from xyz millimeter coordinates and a radius.
- `manual_mask` outputs by validating and copying an existing binary NIfTI mask.
- `functional_threshold_map` masks by selecting a peak from an already-existing
  statistical NIfTI map and building a sphere around that peak.

`loso_group_map` masks can also be built locally when the backend is
`fsl_flame1`. The FSL commands are planned as shell-safe argument vectors and
can be mocked in tests; real execution requires a local FSL install.

`fsl_featquery` extraction runs locally when the source FEAT
directories and ROI masks already exist. Plan-only mode builds the featquery
argument vectors and reports expected `report.txt` paths without running FSL.
Execution mode calls local `featquery`, parses the resulting reports, and writes
a configured summary table.

`atlas_label` and `data_driven_hook` remain schema/deferred families for now.

## Naming

Default ROI masks use `label-<roiLabel>` plus `desc-<methodContrast>`:

```text
sub-001_ses-01_task-exampletask_dir-AP_space-MNI152NLin2009cAsym_res-2_label-SeedSphere_desc-ModelAContrast_mask.nii.gz
```

The JSON sidecar uses the same stem:

```text
sub-001_ses-01_task-exampletask_dir-AP_space-MNI152NLin2009cAsym_res-2_label-SeedSphere_desc-ModelAContrast_mask.json
```

LOSO/group maps use BIDS-like ordering and may include the platform convention
`heldout-<subject>` for leave-one-subject-out maps. Treat that as derivative
metadata, not a guarantee of full BIDS-validator compliance.

LOSO builds write group maps under the configured output root:

```text
<output_root>/loso_groupmaps/<roi_set>/group/<session>/func/<group_entities>_desc-<modelContrast>_heldout-sub<id>_zstat.nii.gz
```

LOSO ROI masks use:

```text
<output_root>/rois/<roi_set>/sub-<id>/<session>/func/sub-<id>_<session>_task-<task>_space-<space>_label-<roiLabel>_desc-<contrast>_mask.nii.gz
```

New LOSO FLAME1 scaffolds default their runtime/cache outputs to:

```text
<dataset_derivatives_root>/.research-platform/roi-loso-flame1-runtime/<roi-set>/
```

They also include a separate `publication:` block. When enabled,
`rp analysis roi build ... --execute` still writes the runtime/cache outputs
above and then automatically publishes a polished derivative view:

```text
<dataset_derivatives_root>/roi-loso-flame1/
  dataset_description.json
  README.md
  maps/group/<session>/func/*_contrast-<alias>_stat-z_heldout-sub<id>_desc-<model>LOSOFlame1_statmap.nii.gz
  maps/group/<session>/func/*_statmap.json
  masks/sub-<id>/<session>/func/*_label-<roiLabel>_contrast-<alias>_desc-<model>LOSOFlame1Sphere<radius>mm_mask.nii.gz
  masks/sub-<id>/<session>/func/*_mask.json
```

Likewise, `rp analysis roi extraction run ... --execute` publishes featquery
tables when the extraction config has compatible publication settings:

```text
<dataset_derivatives_root>/roi-loso-flame1/tables/group/<session>/func/
  <session>_task-<task>_dir-<dir>_desc-<model>LOSOFlame1Featquery_roistats.tsv
  <session>_task-<task>_dir-<dir>_desc-<model>LOSOFlame1FeatqueryQC_roistats.tsv
  <matching table sidecars>.json
```

The canonical publication set therefore consists of dataset metadata, the
copied maps and masks with JSON sidecars, analysis and QC tables with JSON data
dictionaries, and their portable source, contrast, coordinate, voxel-count,
warning, and QC metadata. Commands and exact runtime output/report paths are
run-audit fields, not canonical publication fields.

Publication is controlled by YAML, not a separate command or extra CLI flags.
Old configs without `publication:` keep the previous behavior and do not
publish. Contrast aliases are read from `publication.contrast_aliases` or
per-contrast alias fields when present; otherwise the workflow derives a stable
BIDS-safe CamelCase alias from the configured contrast id or description.

Runtime/cache outputs and the canonical published derivative have different
provenance boundaries. Run-specific artifacts may retain exact local paths and
commands for a private execution audit. The canonical derivative does not copy
those values verbatim. Published inputs use a path relative to the derivative
dataset or a named reference such as `root_ref:dataset_derivatives_root/...`
when the configured root makes that mapping truthful. Publication fails when a
local absolute or user-root reference cannot be mapped; it does not invent,
hash, or silently sanitize a replacement. This check covers filenames and all
text-bearing content, including nested JSON keys and values, TSV headers and
cells, serialized command data, and Markdown.

Existing destinations are also controlled in the YAML publication block:

```yaml
publication:
  enabled: true
  layout: loso_flame1_bidslike
  existing_output: fail
```

`existing_output` defaults to `fail`. In that mode, any conflicting destination
stops the complete publication operation before an existing file is changed.
Set `existing_output: replace` deliberately when the complete planned output
set has been reviewed and replacement is intended; there is no additional CLI
flag. The `publication.root.path` value must be relative and remain beneath its
named root. Unrelated files already present in the derivative remain outside
the replacement set. Directory/special-file collisions and symbolic-link
parents are rejected. Published maps and masks are independent copies.
LOSO mask publication protects the build inputs and runtime files even
when replacing an existing derivative.

The publisher preflights every source and destination and renders the complete
output set into a temporary staging directory on the same filesystem.
It requires regular staged files without links, compares each copied map and
mask with its source, and checks the JSON and README against the expected
text. It then promotes the completed tree
transactionally. A validation, serialization, copy, or promotion failure rolls
back the operation, removes publication staging data, and leaves the previous
derivative tree unchanged. If the underlying filesystem rejects both the
primary rollback and its independent-copy fallback, or repeatedly refuses
staging cleanup, the publisher raises an explicit recovery error and retains the hidden
`.<publication-root-name>.publication-*` recovery directory beside the nearest
existing publication parent instead of deleting the last backup.

Runtime build and extraction outputs use a separate YAML-owned collision
policy:

```yaml
runtime:
  existing_output: fail
```

The safe default is `fail`, including when `existing_output` is omitted. Set it
to `replace` only after reviewing the complete plan and deliberately choosing
to replace that runtime output set. This policy is independent of
`publication.existing_output`, and scaffold `--force` never changes it.

For builds, keep all output paths distinct even after case and Unicode
normalization. Avoid symbolic links and extra hard links on outputs.
Use the actual input path or one direct symbolic link. If a link points
through another link or enters a folder and then steps back out of it,
supply the actual path. Keep the link and its target outside the
replacement set.
Replacement cannot overwrite references, source masks, coverage masks or
fixed-effects inputs, including those for incomplete and held-out subjects.
Replacing a LOSO work directory replaces its contents. Keep unrelated files
outside it.

For extraction, review the values and QC tables and every query directory
across all targets. Keep these destinations distinct, including by case
and Unicode spelling. Protect inputs even for skipped targets. Keep
outputs away from FEAT's own files and directories, including `stats`,
`reg`, `logs`, `design.*` and child FEAT analyses. Avoid symbolic links
and use ordinary, unlinked `.tsv` or `.csv` files for replacement tables.

Only `fsl_featquery` supports an explicit `outputs.summary_table`.
Generic NIfTI and native PSC compute table names. In a mixed extraction set put
this setting on the Featquery target. A relative string starts at the
project root. This target uses the named root `project_root`.

```yaml
featquery_output_name: "fq_{roi_label}_cope{cope}"
outputs:
  summary_table:
    root_ref: project_root
    path: tables/memory_values.tsv
  format: tsv
```

This writes `tables/memory_values.tsv` and `tables/memory_qc.tsv`.
Without a trailing `_values` in the stem, QC adds `_qc` before the suffix.
Target settings override shared settings. To switch an inherited TSV to
CSV, supply a new `.csv` filename and matching `format` or `extension`
on the target. Use one spelling per setting in each scope. The aliases
`summary_table_path` and `output_name` work when unambiguous.
Keep runtime settings outside `provenance`. If paths collide, choose a
fresh filename or query name, then recheck the plan and doctor output.

For several FEAT directories under one named root, use `inputs.patterns`.
Changing only the input root keeps all shared patterns in order.
A relative `inputs.feat_dir` can inherit the shared named root when
there is one shared directory specification. When replacing several
patterns or switching roots, give the target both `inputs.feat_root_ref`
and its new path or patterns. Use `project_root` for project-relative
paths. Specify one path per mask and per summary table.

For generated table names, a target’s `outputs.root_ref` replaces the
entire shared output root. Repeat `outputs.path` on that target to keep
the same subdirectory.

**Replacing a query replaces its entire directory**, including unrelated
files beside `report.txt`. An empty directory is eligible. A nonempty
directory needs a regular, single-link report with a matching positional
COPE row, an explicit mean COPE or PSC label, or a compatible mean and
voxel count. This check cannot establish ownership. Inspect the directory
first. If the report is missing or you are unsure about any contents,
choose a fresh output name.

Before execution writes anything, the runtime preflight checks every input and
planned destination, including duplicate paths, unexpected file types,
symbolic-link parents, image readability, and geometry. Generic NIfTI
mask/sidecar and values/QC sets are rendered under same-filesystem temporary
roots, validated, and promoted transactionally. Before promoting a build,
the executor checks each staged ROI mask against its reference grid and
computed voxels and each JSON sidecar against its expected provenance.
This includes final LOSO ROI masks. Featquery runs into a hidden
same-filesystem output name and promotes the completed directory with its
tables. Before promotion, extraction checks the complete staged values and
QC files against the expected headers, rows and cells in order. Keep inputs
and destinations stable during execution. LOSO zstats, sidecars, generated
masks, work trees, and final ROI files also use same-filesystem candidates.
The executor copies a complete reusable cache set into staging for validation.
During a managed LOSO build, FSL reads the original COPE and VARCOPE images
and any configured static group mask. It uses a staged work directory,
generated mask (if requested) and outputs. Provenance records the reviewed
destinations. Temporary runtime trees are removed after success or a
successfully rolled-back failure. FSL and ANTs remain advanced
external-runtime integrations.

Runtime execution and canonical publication use separate transactions.
Before cleanup, the managed command checks the exact published paths and
verifies runtime tables and all published files against their expected contents.
If publication is incomplete or verification fails, the command reports an
error and retains completed runtime outputs. Inspect both locations before
retrying.

Canonical export supports LOSO group maps and masks and Featquery tables.
Generic NIfTI builds and extractions write runtime outputs only. Leave
publication disabled for these workflows and for mixed extraction sets.
A mixed extraction set inherits publication from a referenced ROI set.
If the ROI set enables publication, set `publication.enabled` to `false`
on the extraction set to keep only runtime tables.
Only the LOSO entries in a mixed build are published.
For Featquery, give distinct sessions, tasks, directions and models separate
summary tables and distinct publication names. Each QC table uses its values
table's target metadata. Use one COPE and one alias per extraction contrast
ID. The publisher requires unique, nonblank column
names without surrounding whitespace and rows matching the header width.
It removes private runtime columns, checks portable paths and verifies the
staged CSV or TSV against the public rows before promotion. Keep the source
files and directories stable through publication and cleanup.

Runtime/cache folders are hidden by default and remain separate from the
published derivative. New LOSO FLAME1 scaffolds also include config-driven
cleanup defaults:

```yaml
runtime:
  existing_output: fail
  cleanup:
    after_roi_build: roi_runtime
    after_extraction: none
```

For FSL featquery extraction scaffolds:

```yaml
roi_mask_source:
  source: roi_set_publication
runtime:
  existing_output: fail
  cleanup:
    after_extraction: extraction_runtime
```

New featquery configs use published ROI masks by default. The supported
`roi_mask_source.source` values are `roi_set_publication` and
`roi_set_runtime`; absence means the legacy `roi_set_runtime` behavior. Explicit
target-level `roi_masks` always override referenced ROI-set mask lookup.
Published-mask lookup computes the expected BIDS-like mask path from the
referenced ROI set's `publication.root`, contrast alias, mask description, and
subject/session/task/direction/space/resolution/ROI-label entities; it does not
glob the filesystem.

Cleanup runs only after successful, complete publication. After ROI build
publication, `roi_runtime` can remove the current ROI set's
`.cache/loso_groupmaps/<roi_set>/`, `loso_groupmaps/<roi_set>/`, and
`rois/<roi_set>/` directories. `cache_only` remains available for legacy
runtime-mask workflows and removes only `.cache/loso_groupmaps/<roi_set>/`.
After successful Featquery table publication, `extraction_runtime` can remove
`roi_extract/<extraction_set>/`. Old configs without `runtime.cleanup` keep
their runtime outputs.

The managed command checks each directory against the current run's outputs.
A newly committed FLAME work directory counts as one output. Cleanup skips
linked paths, directories containing inputs or unrelated entries, and old
locations left behind by output overrides. Mixed builds keep their runtime
directories. Extraction keeps earlier ROI build directories because it cannot
establish ownership of those files. Check the cleanup summary for skipped
targets.

Direct Python calls to `cleanup_after_loso_roi_build` or
`cleanup_after_loso_featquery_extraction` now retain runtime directories by
default. If migrating an existing script, verify successful publication,
inspect the configured directories and confirm ownership of **all** their
contents before passing `confirm_runtime_ownership=True`. The managed CLI
uses its own record of committed outputs.

Published maps and masks are independent copies, so later runtime changes do
not alter the canonical derivative. Cleanup can reclaim the separate runtime
copies after successful publication. Visible old-run folders such as
`<dataset_derivatives_root>/roi-loso-flame1-runtime/` are legacy artifacts; only
remove them manually after verifying the published
`<dataset_derivatives_root>/roi-loso-flame1/` output.

## Example: LOSO ModelA-Style ROI Set

Save this example as
`project/project-demo/config/analysis/roi_sets/loso_demo.yaml`. In the shell
where you run `rp`, export `ROI_FEAT_ROOT` with the absolute path to your
existing fixed-effects directory. Check the subject and group mask paths
against that directory before planning.

```yaml
roi_set:
  name: loso_demo
  backend: fsl_flame1
  space: MNI152NLin2009cAsym
  session: ses-01
  task: exampletask
  model: ModelA
  subjects:
    - sub-001
    - sub-002
    - sub-003
  held_out_subjects:
    - sub-001
  min_group_n: 2
  outputs:
    root_ref: dataset_derivatives_root
    path: .research-platform/roi-loso-flame1-runtime/loso_demo
  runtime:
    existing_output: fail
    cleanup:
      after_roi_build: roi_runtime
      after_extraction: none
  publication:
    enabled: true
    layout: loso_flame1_bidslike
    root:
      root_ref: dataset_derivatives_root
      path: roi-loso-flame1
    dataset_description:
      name: ROI LOSO FLAME1 outputs
      generated_by_name: roi-loso-flame1
    map_desc: "{model}LOSOFlame1"
    mask_desc: "{model}LOSOFlame1Sphere{sphere_radius_mm}mm"
  fixed_effects_inputs:
    root: "${ROI_FEAT_ROOT:-datasets/example/derivatives/fixed-effects}"
    cope_dir: "{subject_dir}/{session_dir}/func/task-{task_id}_model-{model}_contrast-{contrast_id}"
    cope_image: "cope{cope_number}.nii.gz"
    varcope_image: "varcope{cope_number}.nii.gz"
    mask_image: "mask.nii.gz"
  group_mask:
    path: "${ROI_FEAT_ROOT:-datasets/example/derivatives/fixed-effects}/group/{session_dir}/func/task-{task_id}_model-{model}/cope{cope_number}.gfeat/mask.nii.gz"
  contrasts:
    -
      id: CondA
      cope_number: 1
      desc: CondA
  cache:
    reuse: true
  provenance:
    schema_version: "1"
    generated_by:
      -
        name: research-platform
        description: Local LOSO ROI workflow
  rois:
    -
      label: SeedA
      family: loso_group_map
      backend: fsl_flame1
      desc: CondA
      contrast: CondA
      seed_coordinate:
        - 0
        - -52
        - 26
      search_radius_mm: 12
      sphere_radius_mm: 6
      z_threshold: 3.1
      exploratory_z_threshold: 2.3
      allow_below_threshold_fallback: true
      min_voxels_fail: 4
      min_voxels_warn: 12
      mask_intersection_policy: intersection
```

The ROI's settings override set defaults even when they use different
spellings. Use one of `seed_coordinate` or `coordinate`, one of
`sphere_radius_mm` or `radius_mm`, and one of
`allow_below_threshold_fallback` or `below_threshold_fallback`.
Aliases within one scope must agree. Peak selection uses `z_threshold`.
The sidecar records `exploratory_z_threshold` for context only.

With `mask_intersection_policy: intersection`, the builder intersects the
sphere with the group mask, held-out subject mask and each extra mask in
`coverage_masks`. A coverage path such as
`{subject_dir}/{session_dir}/{model}/extra.nii` uses the held-out
participant, session and model of each job. This leaves the static group
mask unchanged. Give extra masks distinct names. The names `group` and
`heldout_subject` are reserved. Remove extra masks if using `none`.
The [physical grid requirements](#example-coordinate-sphere-roi) apply
to LOSO inputs and the fitted statistical map. An empty training mask or
group mask blocks execution. Setting `fail_on_qc: false` applies only to
the final ROI. The workflow checks the full fitted map before publication.

To generate an intersection of training masks, replace the entire
`group_mask` mapping under `roi_set` with the following block. Indent it
two spaces under `roi_set` and keep only one `group_mask` key.

```yaml
group_mask:
  strategy: fixed_effects_mask_intersection
  scope: loso_training_subjects
  root_ref: dataset_derivatives_root
  path: roi-loso-flame1/group_masks/{subject_dir}/{session_dir}/func/{subject_dir}_{session_dir}_task-{task_id}_space-{space}_desc-{contrast_desc}_heldout-sub{heldout_subject_id}_mask.nii.gz
```

Doctor and plan commands report these as planned `generated_group_mask` outputs
and still report missing subject fixed-effects masks as required inputs.
A new fit writes a binary mask and JSON sidecar per target and contrast.
With cache reuse enabled, the managed runtime stages existing results for
reuse only when the group zstat, generated mask and both JSON sidecars
are present as regular files without symlinks. The generated mask and its
sidecar must match the SHA-256 digests recorded with the fit. The
`existing_output` policy still applies.

Plan without running FSL or writing masks:

```bash
rp analysis roi build loso_demo --project project-demo
```

Run locally after reviewing the plan:

```bash
rp analysis roi build loso_demo --project project-demo --execute
```

Here the one-sample FLAME1 group map for `sub-001` uses `sub-002` and
`sub-003`, in that order. Omit `held_out_subjects` to plan one fold per
participant. Use unique, case-sensitive string labels. Quote numeric labels
to keep leading zeros. `001` and `sub-001` identify the same participant.
Use one declaration per contrast ID and keep group settings consistent
across ROIs using the same fit. Put these settings under `roi_set`.
The `provenance` block only records metadata.

Choose either a named `root_ref` or a root path per input. For relative
strings, `cope_image` starts at `cope_dir` and `cope_path` starts at the
input root. Absolute strings keep their own location. An image mapping
with a relative `path` and no additional root starts at the input root.
Remove conflicting aliases. With `layout: fsl_gfeat_nested`, an explicit
image path takes precedence over the layout default.

After excluding the target by ID, the planner counts only participants
with a COPE, VARCOPE and mask toward the positive integer `min_group_n`.
With `missing_inputs: warn` (default), absent files produce warnings, even
for the held-out participant. An outside target produces an external-target
warning and excludes nobody. Set `missing_inputs: error` to reject either
case. Planning stops if too few complete training participants remain.
This example uses mask intersection, so execution still needs the held-out
participant’s mask. A plan for an external target cannot supply that mask.

For each session, task, model and contrast, use distinct, nonempty
single-file NIfTI estimates per participant and role, including for the
held-out participant. Masks may be shared as masks. The planner checks
resolved paths and file identities across fits without reading voxels.
Use a unique generated mask and zstat destination for each job. Check labels,
registration and statistical independence yourself. Copies and mislabeled
images can pass these checks.

Peak selection searches for a local maximum within both the fitted group
mask and the configured sphere around `seed_coordinate` using `z_threshold`.
The search fails if they have no voxels in common. Held-out and additional
coverage masks apply only to the final sphere. If no voxel reaches the threshold
and `allow_below_threshold_fallback` is true, the strongest searched voxel is
used and the sidecar records `fallback_status: below_threshold_fallback`.
The fitted mask limits both searches even when final coverage is disabled.
If an earlier search included background outside this mask, rebuild the
ROIs and dependent measurements. Peaks and search counts can change.

The final sphere mask is intersected with the configured group mask, the
held-out subject's fixed-effects mask, and any optional coverage masks when
`mask_intersection_policy: intersection` is used. `min_voxels_warn` records a
QC warning; `min_voxels_fail` fails the build unless `fail_on_qc: false`.

LOSO group maps are cached per target, session, task, model, contrast, COPE index,
ordered training participants, backend, design and input file metadata.
Multiple ROI labels using the same fit reuse the same group zstat map.
Keep trusted local files stable through planning and execution. The cache
uses paths, device and inode, size, modification time and change time.
These are lightweight revision checks. They do not verify file contents.
Disk reuse also requires the group-map bytes to match `zstat_sha256` in
the runtime sidecar. Preserve older results. An absent digest or a changed
map requires recomputation in a fresh location or explicit managed
replacement. The example removes the runtime cache after publication.

The Python FLAME1 runner requires unused design, merge, log and result
paths. An empty working directory is fine. Direct calls to
`execute_loso_build_action` require fresh ROI mask and sidecar paths even
when the group map is reusable. After interruption, preserve the old tree
and choose fresh paths. Use only one writer per output set.
Managed replacement stages a new fit separately from the prior results.
A successful exit alone cannot publish a map. The runner compares the
merged volumes with the input order and values on mask support and requires
one fresh, readable map on the mask grid, finite within the mask, at either
`flame1/zstat1.nii.gz` or `flame1/stats/zstat1.nii.gz`. An injected runner
must write to the temporary paths in its actual argument vector. Sidecars
describe the logical destinations using portable references such as
`${ROI_DERIV_ROOT:-}/loso_groupmaps/...`. These checks do not validate the
fit or authenticate the software. If an earlier fit reused a work directory
and you cannot establish which map it produced, recompute the fit, masks
and dependent measurements before interpreting them.

## Check independence before interpreting extracted values

Selecting voxels for a large effect and then measuring that same effect
can inflate estimates. For inference, establish that selection and the
tested statistic are independent under the null, or use an appropriate
independent localizer or held-out data. See
[Kriegeskorte et al. on circular analysis](https://www.nature.com/articles/nn.2303).

In a linked ROI set, extraction can compare the measurement file with
the configured threshold map or, for LOSO Featquery, the group zstat
and training COPE and VARCOPE files. A matching path or file identity
adds a warning to the plan and QC table and a `selection_overlap` warning
to preflight. Extraction remains available for descriptive use and for
designs with justified independence. The warning leaves numerical values
and QC eligibility unchanged. A held-out person's coverage mask alone
does not count as using their effect to choose the peak.

Review the localizer plan and the extraction inputs side by side. Trace
the participants, sessions, original runs and fitted contrasts contributing
to each estimate. Check the role of each mask and any shared preprocessing.
The fixed-effects handoff identifies products. It cannot reconstruct all
contributing runs from their filenames. A matching task or COPE index
alone cannot establish reuse. Copied images, different maps from a common
fit and explicit masks without a linked build, including native PSC masks,
may provide no detectable overlap. Silence does not establish independence.

## Planning subject-level localizer fixed effects in Python

Use `research_platform.neuro.localizer_ffx.plan_localizer_fixed_effects`
with a localizer document and a `roots` mapping from root names to local
directories. The planner reads FEAT design metadata and checks paths.
It writes nothing and runs no FSL commands. The ROI CLI consumes existing
fixed-effects outputs. General group FEAT orchestration, scheduler staging,
remote execution and analysis-bids runtime stages remain outside this workflow.

This standalone example expects existing `sub-01/run-01.feat` and
`sub-01/run-02.feat` directories under `example/first-level`.

```python
from research_platform.neuro.localizer_ffx import plan_localizer_fixed_effects

document = {
    "localizer_fixed_effects": {
        "feat_sources": [{
            "name": "visual",
            "root_ref": "first",
            "feat_dir_template": "sub-{subject_id}/run-{run_id}.feat",
        }],
        "contrast_aliases": {"light": ["Light versus dark"]},
        "runs": [{"subject_id": "01", "run_id": run} for run in ("01", "02")],
        "min_complete_runs": 2,
        "outputs": {"root_ref": "combined"},
    }
}
roots = {"first": "example/first-level", "combined": "example/combined"}
plan = plan_localizer_fixed_effects(document, roots=roots)
print(plan.status, plan.errors)
```

Keep cohort selectors, exclusions, contrast aliases and the run minimum
under `localizer_fixed_effects`. Source and run rows can carry custom
template fields. Use singular labels directly on explicit `runs` rows,
including optional `session_id`, `task_id` and `source_name`. Omitting `source_name`
selects every declared source. Alternatively, supply `cohort.subjects`
and `cohort.runs` lists with optional `cohort.sessions` and `cohort.tasks`.
The planner expands all combinations. Use exact string labels, including
leading zeros. Each source, subject, session, task and run combination
must be unique. To omit a run, add a `run_exclusions`
entry with a unique `id`, optional `reason` and matching `selectors` such as
`{subject_id: "01", run_id: "02"}`. Use these entries instead of cohort
exclusion lists. Keep the remaining selection nonempty.

The positive integer `min_complete_runs` defaults to 1. Choose a higher
minimum to require more runs per job. Inspect `inventory_rows`,
`excluded_run_rows` and `missing_input_rows`. Missing inputs or other
errors invalidate the plan and leave no jobs. One run can be planned when
the minimum is 1. This says nothing about population effects.

Check each run's contrast title and number in the inventory. FEAT can assign
different numbers to the same named contrast. Each job reports a first-level
name or number only if all contributing runs agree on that field. Use
`{contrast_id}` for a stable output name. Run tokens are unavailable in
subject-level output and work templates. The planned fixed-effects output
uses `stats/cope1.nii.gz` and `stats/varcope1.nii.gz`.

Set `outputs.root_ref` for standalone plans. A workflow can instead use a
single entry in `analysis_workflow.output_roots` or one named `runtime_root`.
Keep work and output directories separate from each other and all FEAT
inputs, including excluded runs. Use relative templates without `..` or
symlink redirection.
Runs can share designs or masks. Their FEAT directories, COPE and VARCOPE
files must be distinct, including through links. Separate copies can still
represent the same observation.

The planner takes the mask from the first included run in sorted run-ID
order. It checks image paths and file identity only. Verify that this mask
covers common usable voxels across runs. Check registration, grids,
independence, run assignments, common units and contrast direction
yourself. Names and indexes cannot establish these facts or show that
an FSL run succeeded.

### Checking a saved localizer plan

Keep the plan with the same local inputs. The recorded request keeps
effective settings and template values. Free-form metadata no longer
carries over as workflow settings. Validate the plan object, its
`plan.to_dict()` mapping or the complete mapping read with `json.load()`.
Even a failed check returns a nonempty report. Check its `valid` field.

```python
from research_platform.neuro.localizer_ffx_execution import validate_localizer_fixed_effects_execution_plan

report = validate_localizer_fixed_effects_execution_plan(plan.to_dict())
if not report["valid"]:
    raise ValueError(report["errors"])
print(report["job_count"], report["output_path_count"])
```

Validation regenerates jobs from the selection, templates and roots. It compares
the inventory, commands, output ownership and input revisions before any
dispatch. `select_executable_localizer_ffx_jobs` returns no jobs if any
check fails. For an older, edited or stale plan, regenerate it with
`plan_localizer_fixed_effects` and review the new inventory.

If a required file disappears after planning,
`execute_localizer_fixed_effects_plan` stops before the first job by
default. With `missing_input_policy="skip"`, it skips every job that needs
the missing design, mask, COPE or VARCOPE. It never combines fewer runs
within an affected job. A changed surviving input still stops the batch.
Inspect `skipped_job_rows` and `executed` in the execution result. When
every job is skipped, the status is `warning` and no command runs.
Deleting a symlink changes the recorded link identity and can require a
new plan even when losing only its target would allow a skip.

Use trusted plans and keep files stable through execution. The plan
checksum detects accidental edits. It cannot authenticate the request.
The checks include design file hashes, resolved paths and local file
metadata (device, inode, size, modification and status-change times).
They cannot prove image contents or guard against concurrent changes.
Copies on another filesystem need a fresh plan.

### Executing a localizer job in Python

Execution needs NumPy and NiBabel. Calling
`execute_localizer_fixed_effects_plan(plan)` in the same module uses local
FSL by default. Put `fslmerge` and `flameo` on `PATH` and set
`FSLOUTPUTTYPE=NIFTI_GZ`. Synthetic tests use a simulated runner. Live FSL
behavior remains unverified. Check the results with your FSL installation
before scientific use. The estimates concern only the supplied runs. Degrees of
freedom, t or z statistics, population inference and equivalence to a
complete FEAT analysis are outside this contract.

Execution checks all selected jobs before launching the first command.
The planner looks up `stats/cope<N>.nii.gz` and `stats/varcope<N>.nii.gz`
without an uncompressed fallback. A custom mask may use `.nii` or `.nii.gz`.
Both a link and its resolved target must name single-file NIfTI images
inside the source root with matching compression. Paired
`.hdr` and `.img` files are unsupported. Supply real scalar 3D images
with matching shape, affine and spatial units. The same
[grid checks](#example-generic-nifti-extraction) apply to run inputs, merged
volumes and fitted images. Every run mask must be binary and cover exactly
the same nonempty set of voxels. On these voxels, COPE values must be finite and VARCOPE
values finite and positive. Resolve grid or coverage differences explicitly
before replanning. Grid agreement cannot establish registration, independent
observations, common effect units or contrast direction.

The two merges use the same sorted run order. Each merged volume must
match the corresponding input exactly on the common support. The one-group
design supplies `design.grp` via `--cs` to `flameo --runmode=fe`, with
`--ld` pointing at a fresh `stats` directory. After checking both new
estimates, the executor writes the common mask. A completed job publishes
only these planned files plus an execution record when it can write one.

- The work directory holds `design.mat`, `design.con`, `design.grp`,
  `merged_cope.nii.gz` and `merged_varcope.nii.gz`.
- The output directory holds `stats/cope1.nii.gz`, `stats/varcope1.nii.gz`
  and `mask.nii.gz`.

Existing planned files block the entire batch before launch unless you
pass `overwrite=True`. Resolve competing `.nii` and `.nii.gz` names before
running. Replacements are staged and rolled back together per job on
ordinary failure. Earlier jobs remain published and later jobs can still
succeed after a runtime error. For a retry, generate and review a fresh
plan for just the failed jobs with all their original runs, or deliberately
replace the full set with `overwrite=True`. If rollback fails, preserve
the retained staging files for recovery and inspect the affected paths
before retrying.

An attempted job can leave a separate `localizer_ffx_execution_provenance*.json`
in the work directory even on failure. The returned dictionary uses
`command_records` and `expected_output_check_rows`. The saved record uses
`commands` and `expected_output_checks`. In the command records, compare
`planned_argv` with the actual staged `argv`. Temporary paths normally
disappear. In `expected_output_check_rows`, `present` describes a staged
file and `published` records successful promotion. Use
`completed_job_rows` to identify published results and
`failed_job_rows` to diagnose failures. `executed` only indicates that a
runner was invoked.

In `research_platform.neuro.fsl.flame`, the standalone
`write_fixed_effects_design` creates three new files and has no overwrite
option. Choose a fresh directory without symlink redirection. The
`build_fixed_effects_command_plan` helper only prepares argument lists.
Running them directly bypasses the executor's image checks, staging and
rollback.

### Checking completed fixed-effects products

All inventory modes require an intact current-format `plan`.
Keep the plan and the full dictionary returned by
`execute_localizer_fixed_effects_plan` together. Both support a JSON round
trip. With that dictionary in `result`, check the products without
running FSL or writing files.

```python
from research_platform.neuro.roi_handoff import plan_loso_roi_handoff

handoff = plan_loso_roi_handoff(
    localizer_ffx_plan=plan,
    localizer_ffx_execution_result=result,
    require_verified_execution=True,
)
if not handoff.valid:
    raise ValueError(handoff.errors)
print(handoff.source_spec.completion_check, handoff.warnings)
```

Pass an existing `roi_set_document` and its named `roots` to also preview
the ROI plan. For inventory alone, use
`inventory_completed_subject_ffx_outputs(plan, execution_result=result, require_verified_execution=True)`
from the same module. First confirm the inventory is nonempty. A damaged
plan can return `()`. Then inspect each row’s `complete` and
`completion_source`. Every file check rejects competing `.nii` and
`.nii.gz` siblings. Keep only the intended product at its planned path.

- `verified_execution` requires matching plan and job identities, attempts,
  ordered command operands, successful outcomes and published path checks.
  Execution hashes the three validated images before promotion. Verification
  reads each planned product again and compares SHA-256 digests.
- `filesystem` checks only for regular, nonempty files without links
  at the planned locations. To inspect supplied derivatives intentionally,
  omit the execution result argument entirely and leave
  `require_verified_execution` at its default of `False`.
  An explicit `None`, empty result or conflicting settings are errors.
- `compact_unverified` requires exactly four fields, with `status="ok"`,
  `executed=True`, `completed_job_rows` and `expected_output_check_rows`.
  Every planned job must appear once as completed. Its three
  `expected_outputs` must agree with the global checks and the planned
  files. This form cannot verify execution. Keep a full
  execution result intact. A per-job provenance file cannot replace it.
- `planned_unchecked` means no result was supplied and
  `check_filesystem=False`. No job is marked complete. When a result is
  supplied, file checks always run.

Use `require_verified_execution=True` to reject every fallback. A failed,
skipped or incomplete batch cannot authorize matches or a preview. Check
`errors` and `missing_ffx_output_rows`, restore the original products or
rerun the affected analysis with a reviewed plan. Strict verification
requires one complete result for that same plan. A separate retry plan
cannot merge receipts with the partial batch. A missing provenance write
may leave a warning after successful promotion.

These checks assume trusted local records and stable files. Only the
three products per job must remain at their original locations. Handoff
does not reopen first-level FEAT images or require the temporary staging
tree, merged stacks or designs. This is a local consistency check.
It cannot authenticate a runner, distinguish a simulation from live FSL,
validate fitted values scientifically or guarantee portability after moving
the products.

### Matching localizer products to a LOSO ROI set

Check `handoff.valid` before interpreting `handoff_rows`. On error, use
`handoff.errors` to correct the declarations. Without an ROI document, a
valid handoff reports available jobs only. For matches, pass one complete
`roi_set_document` and its named `roots` or a `RoiExecutionContext`. If
you supply both, shared names must resolve to the same paths. The context
must include all required names.

The handoff matches only the participants and contrasts selected by the
LOSO ROIs. Other completed jobs remain `available`, including products for
unused catalog contrasts. Each participant, session, task and source
contrast must identify one job across the entire inventory, even outside
the subset. Source names and model labels cannot disambiguate duplicates.

Each match requires the same COPE, VARCOPE and mask paths. One optional
`sub-` or `ses-` prefix is ignored for identity comparisons. Other spelling,
case and leading zeros matter. Multiple ROIs can share a fit. If the source
specifies a model, its label must match on every call. Only jobs without a
source model label can be reused across different model labels, with a
separate handoff call for each model. Reuse does not establish independent
estimates.

Adapt the LOSO YAML above by setting `fixed_effects_inputs.root` and
`cope_dir` to locate each planned localizer output directory. Set
`cope_image` to `stats/cope1.nii.gz`, `varcope_image` to
`stats/varcope1.nii.gz` and `mask_image` to `mask.nii.gz`, all relative to
that directory. Use `cope_number: 1` for these products even when the run
contrasts have different indices. General LOSO inputs can use other indices.

If your fixed-effects job calls the contrast `faces` and your ROI set
calls it `faceResponse`, pass `handoff_config=contrast_settings` to
`plan_loso_roi_handoff` with the following settings.

```python
contrast_settings = {
    "contrast_mapping": [
        {"source_contrast_id": "faces", "target_contrast_id": "faceResponse"}
    ]
}
```

The mapping is directional and one-to-one. In ROI paths, `{contrast_id}`
expands to the target `faceResponse`. Use the literal source name `faces`
in the template where it appears on disk. The mapping never renames files.
Supply complete pairs in `contrast_mapping` or `contrast_handoffs`, or
omit those keys. `contrast_aliases` also accepts explicit pairs. The
supported alternative field names are `from` / `to` and
`source` / `target`. Replace inferred or reversed aliases with explicit
pairs. Descriptions, labels, design titles and filenames cannot establish
equivalence. Check contrast direction and meaning independently.

Use the same ROI definition across Python arguments and config, including
any nested `loso_roi_handoff` section. The `roi_set` spelling also accepts
the inner ROI mapping. Keep shared inputs consistent across ROIs.
`generate_plan_object=True` can fill missing `fixed_effects_inputs` from
the handoff config. Remove contradictory definitions before planning.
`preview_existing_roi_build=False` skips fold previews while still checking
the selected inputs. When enabled, the preview checks each fold’s
contributors and paths against those matches and excludes its target.

For direct use of `map_ffx_outputs_to_loso_fixed_effects_inputs`, pass
complete inventory rows or their `to_dict()` results, the ROI document
and a `RoiExecutionContext`. Supply explicit contrast pairs through
`contrast_aliases`. Replace partial or hand-written rows with output from
`inventory_completed_subject_ffx_outputs`. Direct mapping trusts these
rows and does not repeat execution verification or hash the files.

## Example: Coordinate Sphere ROI

Sphere centers, peak coordinates and radii use millimetres. Use 3D images
with a coded sform or qform and spatial units of `mm`, `meter` or `micron`.
If units or transforms are missing, verify the original acquisition and
processing records before correcting the source header. A coded transform
alone cannot establish registration. Bare affine matrices passed to Python
helpers are already in millimetres.

The builder converts all three spatial rows of the selected affine,
including translation, for calculation only. It keeps the original image
grid, units and NIfTI version. Membership uses voxel centers within the
radius, including a boundary tolerance of `1e-9` mm. Header rounding can
affect voxels right on the boundary. Coverage masks must share the
[image grid](#example-generic-nifti-extraction). An empty result fails
voxel-count QC. Setting `fail_on_qc: false` retains a failed mask for
inspection. Check `qc_flags` before using a mask.

For this example, use a project named `project-demo-roi`. Save the
following as `config/analysis/roi_sets/coordinate_examples.yaml` in the
project. The built-in `project_roi_root` points to its `config/analysis`
directory. Supply a 3D reference image at the indicated relative path
with a millimetre grid covering the example coordinate.

```yaml
roi_set:
  name: coordinate_examples
  subject: sub-001
  session: ses-01
  task: exampletask
  space: MNI152NLin2009cAsym
  outputs:
    root_ref: artifacts_root
    path: roi-runtime/coordinate_examples
  runtime:
    existing_output: fail
  rois:
    -
      label: SeedSphere
      family: coordinate_sphere
      backend: generic_nifti
      desc: CoordinateSphere
      reference_image:
        root_ref: project_roi_root
        path: fixtures/reference/sub-001_ses-01_task-exampletask_space-MNI152NLin2009cAsym_desc-reference.nii.gz
      coordinate:
        - 0
        - -52
        - 26
      radius_mm: 6
```

```bash
rp analysis roi build coordinate_examples --project project-demo-roi
rp analysis roi build coordinate_examples --project project-demo-roi --execute
```

Callable usage:

```python
from research_platform.bids.roi import build_roi_mask_path, build_roi_sidecar_path
from research_platform.neuro.nifti import load_nifti_image
from research_platform.neuro.roi_builders import build_coordinate_sphere_roi

reference = load_nifti_image("datasets/example/derivatives/preproc/sub-001/func/reference.nii.gz")
mask_path = build_roi_mask_path(
    "datasets/example/derivatives",
    subject_id="001",
    task_id="exampletask",
    space="MNI152NLin2009cAsym",
    roi_label="SeedSphere",
    method_desc="CoordinateSphere",
)

build_coordinate_sphere_roi(
    reference_image=reference,
    center_xyz_mm=[0, -52, 26],
    radius_mm=6,
    roi_label="SeedSphere",
    desc="CoordinateSphere",
    output_mask_path=mask_path,
    sidecar_path=build_roi_sidecar_path(mask_path),
)
```

## Example: Atlas Label ROI

```yaml
roi_set:
  name: atlas_examples
  rois:
    - label: AtlasLabel
      family: atlas_label
      desc: ExampleAtlas
      atlas: ExampleAtlas
      atlas_space: MNI152NLin2009cAsym
      labels: [17, 53]
```

## Example: Manual Mask ROI

Save this as `config/analysis/roi_sets/manual_examples.yaml` in
`project-demo-roi`. Supply the binary mask under `config/analysis` at the
indicated path. Copying a mask with unknown spatial units preserves voxel
counts and omits physical volume metadata.

```yaml
roi_set:
  name: manual_examples
  subject: sub-001
  session: ses-01
  task: exampletask
  space: MNI152NLin2009cAsym
  outputs:
    root_ref: artifacts_root
    path: roi-runtime/manual_examples
  runtime:
    existing_output: fail
  rois:
    -
      label: ManualMask
      family: manual_mask
      backend: manual
      desc: CuratedMask
      source:
        root_ref: project_roi_root
        path: fixtures/manual_masks/sub-001_space-MNI152NLin2009cAsym_label-ManualMask_mask.nii.gz
```

```bash
rp analysis roi build manual_examples --project project-demo-roi
rp analysis roi build manual_examples --project project-demo-roi --execute
```

The execution path validates that a manual mask is binary and
geometry-compatible with a reference image when one is supplied, then writes a
normalized uint8 mask plus a JSON sidecar:

```python
from research_platform.neuro.roi_builders import copy_manual_mask_roi

copy_manual_mask_roi(
    source_mask_path="project/example/config/analysis/manual_masks/sub-001_label-ManualMask_mask.nii.gz",
    output_mask_path=mask_path,
    sidecar_path=build_roi_sidecar_path(mask_path),
    reference_image=reference,
    roi_label="ManualMask",
    desc="CuratedMask",
    source_ref="config/analysis/manual_masks/sub-001_label-ManualMask_mask.nii.gz",
)
```

## Example: Functional Threshold Map From Existing NIfTI

The functional threshold map builder consumes an already-existing statistical map. It does not estimate a
group model or run FLAME1. Peak selection can be constrained by a search mask or
by a spherical search region around a seed coordinate. If configured, the helper
can fall back to the strongest below-threshold local maximum and records that
status in the sidecar. With a restricted search, intensity precision
checks on the statistical map apply only inside the search region.

Save this as `config/analysis/roi_sets/functional_examples.yaml` in
`project-demo-roi`. Supply the map under `config/analysis` at the indicated
path with a [physical grid](#example-coordinate-sphere-roi) covering the seed.

```yaml
roi_set:
  name: functional_examples
  subject: sub-001
  session: ses-01
  task: exampletask
  space: MNI152NLin2009cAsym
  outputs:
    root_ref: artifacts_root
    path: roi-runtime/functional_examples
  runtime:
    existing_output: fail
  rois:
    -
      label: PeakSphere
      family: functional_threshold_map
      backend: generic_nifti
      desc: ExistingMap
      stat_map:
        root_ref: project_roi_root
        path: fixtures/group/task-exampletask_space-MNI152NLin2009cAsym_desc-existing_stat-z_map.nii.gz
      seed_coordinate:
        - 0
        - -52
        - 26
      search_radius_mm: 12
      sphere_radius_mm: 6
      z_threshold: 3.1
      allow_below_threshold_fallback: true
```

That local generic build runs from config:

```bash
rp analysis roi build functional_examples --project project-demo-roi
rp analysis roi build functional_examples --project project-demo-roi --execute
```

Callable usage:

```python
from research_platform.neuro.roi_builders import build_functional_threshold_map_roi

stat_map = load_nifti_image("datasets/example/derivatives/group/task-exampletask_desc-existing_stat-z_map.nii.gz")

build_functional_threshold_map_roi(
    stat_image=stat_map,
    roi_label="PeakSphere",
    desc="ExistingMap",
    output_mask_path=mask_path,
    sidecar_path=build_roi_sidecar_path(mask_path),
    sphere_radius_mm=6,
    threshold=3.1,
    seed_xyz_mm=[0, -52, 26],
    search_radius_mm=12,
    allow_below_threshold_fallback=True,
)
```

## Example: Generic NIfTI Extraction

Use a real scalar 3D value map and a 3D mask containing only finite
zeros and ones. Both images must have the same shape and NIfTI spatial
unit. Two `unknown` units can match. NiBabel prefers a coded sform over
a coded qform and uses a fallback affine when neither is coded.
The selected affines and all coded forms must be
finite, have three independent spatial axes and agree in handedness.
The two forms in one header can describe different coordinate frames.

Between images, selected affines must agree to absolute tolerance `1e-5`
with zero relative tolerance. Across the full field, including outer
voxel boundaries, displacement along each axis must also stay within
`0.01` voxel in both grids. This catches shifts that can pass the first
check when coordinates are in meters. Extraction does not resample
images or convert units. Verify anatomical alignment independently.
Check the source mask's build `qc_flags` separately because generic
extraction can measure a nonempty mask retained after failed build QC.

Generic extraction summarizes finite selected intensities, including
zeros, in the decoded map's units. It performs no percent signal change
conversion. Request any of `mean`, `median`, `sum`, `std`, `min`, `max`,
`voxel_count` and `valid_voxel_count`. The population standard deviation
(`std`, divisor N) is zero for one finite voxel.

Review `included_in_values` and `exclude_reason` in the managed QC table.
When statistics were requested, an empty mask (`empty_mask`) or a nonempty
mask with no finite intensities (`no_finite_voxels`) leaves the statistics
blank in QC and excludes the row from values. Count-only requests keep
zero counts. Recheck older tables for empty masks, nonfinite summaries and
differences between the two voxel counts.

When loading single-file NIfTI images, the reader checks the on-disk
format marker and voxel data offset. Data must start on a whole byte
at or beyond byte 352 for NIfTI-1 or 544 for NIfTI-2. Infinite scaling
slopes are invalid. A zero or undefined slope leaves values unscaled.

Extraction applies the stored slope and offset to the mask and selected
values. When the offset nearly cancels a rounded product, extraction
rechecks the combined signal using exact ratios before rounding to
binary64. A product can exceed the binary64 range if the offset brings
the signal back into range. Checks reject final overflow, a
nonzero contribution lost entirely to the offset and spurious zeros
from underflow or cancellation. Ordinary rounding can still occur.

For integer images with a nonzero offset, one stored step (the absolute
slope) must cover the binary64 spacing across the selected values.
Each decoded intensity must differ from its exact scaled value by at
most `2^-20 × abs(slope)`. Larger rounding errors can erase or exaggerate
differences between neighboring codes.
Selected 64-bit integer codes must lie within ±`2^53`.
For those codes, and for narrower integers at risk of cancellation,
the largest absolute code times the odd part of the
slope's binary fraction numerator must also be at most `2^53`. This
conservative check can reject some exactly representable products.

For a precision error, review the source encoding and re-export from
the original values with an appropriate scale and offset. If a requested
statistic overflows or a nonzero result rounds to zero, rescale the map
or request just the statistics you need.

Build `SeedSphere` using the [coordinate example](#example-coordinate-sphere-roi)
and supply a matching 3D value map under `config/analysis/fixtures/value_maps`.
Save this extraction set as `config/analysis/extraction_sets/generic_values.yaml`.
The ROI label selects the mask path from the build configuration.

```yaml
extraction_set:
  name: generic_values
  roi_set: coordinate_examples
  subject: sub-001
  session: ses-01
  task: exampletask
  space: MNI152NLin2009cAsym
  outputs:
    root_ref: artifacts_root
    path: roi-runtime/generic_values
    format: tsv
  runtime:
    existing_output: fail
  targets:
    -
      name: GenericValues
      backend: generic_nifti
      desc: GenericValues
      metrics:
        - mean
        - median
        - std
        - voxel_count
        - valid_voxel_count
      inputs:
        root_ref: project_roi_root
        path: fixtures/value_maps/sub-001_ses-01_task-exampletask_desc-value_map.nii.gz
      roi_labels:
        - SeedSphere
```

```bash
rp analysis roi extraction run generic_values --project project-demo-roi
rp analysis roi extraction run generic_values --project project-demo-roi --execute
```

To use an existing matching mask, keep `roi_set: coordinate_examples`
and replace the target's `roi_labels` block with the following mapping
at the same indentation as `inputs`. Supply the specified file under
`config/analysis/fixtures/masks`.

```yaml
roi_masks:
  -
    label: ManualMask
    root_ref: project_roi_root
    path: fixtures/masks/sub-001_ses-01_task-exampletask_label-ManualMask_mask.nii.gz
```

The Python helpers return NaN for statistics with no finite support.
Check `valid_voxel_count` before writing a standalone row. In
`build_extraction_result`, use `provenance` for extra metadata such as
`subject_id`. Supply the ROI label, value description and metrics through
their named arguments. Backend, measurement and QC fields are reserved.

```python
from research_platform.neuro.nifti import load_nifti_image
from research_platform.neuro.roi_extraction import (
    build_extraction_result,
    extraction_result_to_row,
    write_extraction_table,
)

result = build_extraction_result(
    value_image=load_nifti_image("datasets/example/derivatives/sub-001/func/value_map.nii.gz"),
    roi_mask_image=load_nifti_image(str(mask_path)),
    roi_label="SeedSphere",
    value_desc="ExampleValueMap",
)

if not result.metrics["valid_voxel_count"]:
    raise ValueError("Check the ROI mask and value image for finite overlap.")

write_extraction_table(
    [extraction_result_to_row(result)],
    "datasets/example/derivatives/roi/sub-001/func/sub-001_task-exampletask_desc-ExampleValueMap_roiextract.tsv",
)
```

## Percent signal change from fitted images

For a single local ROI, use `rp analysis roi psc` or the Python function
below with a fitted signed contrast, its matched mean signal and an aligned
binary mask. Both compute the equal-voxel mean of
`100 × scaled effect / baseline`. A ratio of regional means or an average of
run percentages can give different results.

### Standalone command

Install `research-neuro` alongside the CLI. No project, workspace or FSL
installation is required. Use existing FEAT derivatives when the recorded
heights are appropriate for the contrast. For the first COPE in a run, supply
a matching mask and the exact FEAT directory.

```bash
rp analysis roi psc --level run --mask roi.nii.gz --feat-dir run.feat --cope 1
```

For other fitted images, replace `--feat-dir run.feat --cope 1` with
`--estimate coefficient.nii.gz --baseline mean_signal.nii.gz --contrast-id task_minus_rest --scaling height --height 1.5`.
Use your model's actual height. If the effect is already in signal units,
use `--scaling signal` and omit `--height`. For fixed effects, use
`--level fixed-effects` and either FEAT with the applicable `--local-cope`
or explicit images. Use `--scaling fixed-heights` with `--height` and
`--mean-run-height` only when both factors apply.

Add `--plan` to preview the resolved files, scaling and grid. The JSON
shows `status` as `planned` and lists `deferred_checks`. Planning writes
no files and leaves voxel counts and PSC for execution.

Run without `--plan` to calculate PSC. Read the JSON summary on standard
output and check `status`, `valid_voxel_count` and `mean_psc`. Invalid
selected values cause failure by default. `--invalid-voxels omit` permits
partial support. A status of `invalid_voxels` or `no_support` gives a
diagnostic summary and a nonzero exit code. Invalid arguments, unreadable
inputs and failed saves give an error on standard error and a nonzero exit
code. Check the exit code before using a result.

Optionally add `--output results/psc.json` to save a usable result.
Choose a new local `.json` path outside the selected FEAT folder and clear
of the input image names, stems and alternate suffixes. Avoid symlinks
and `..` components. Keep the inputs and parent directories stable.
Execution can create missing parent directories. It publishes the complete
file with a hard link, preserving any existing destination. Planning cannot
confirm write permissions or filesystem support for hard links.

### Python and model assumptions

```python
from research_platform.neuro.psc_files import compute_psc_from_files

inputs = dict(
    mask="roi.nii.gz", estimate="coefficient.nii.gz", baseline="mean_signal.nii.gz",
    contrast_id="task_minus_rest", level="run", scaling="height", height=1.5,
)
plan = compute_psc_from_files(**inputs, plan_only=True)
print(plan["shape"], plan["spatial_units"], plan["deferred_checks"])
result = compute_psc_from_files(**inputs)
print(result["status"], result["valid_voxel_count"], result["mean_psc"])
```

Replace the paths and example height with values from your model. Use
`scaling="height"` to multiply a coefficient by one positive effective
contrast height. Use `scaling="signal"` without a height for an effect
already in baseline units. Never supply an existing percentage. For
`level="fixed_effects"`, use `scaling="fixed_heights"` only if the fitted
estimate requires both a fixed `height` and a recorded `mean_run_height`.

For FEAT, let the service read the images and factors from the selected
directory. This example uses source contrast 2 and local contrast 1.

```python
result = compute_psc_from_files(
    mask="roi.nii.gz", level="fixed_effects", feat_dir="model.gfeat/cope2.feat",
    cope=2, local_cope=1,
)
```

The local index selects `stats/cope1` and its positive `design.con`
`/PPheights` entry. Fixed effects also require one positive scalar in
`design.lcon`. For fixed effects, omitting `local_cope` requires a matching
`.gfeat/copeN.feat` folder with one contrast confirmed by
`/NumContrasts 1` or a one-row `/Matrix`. A renamed fixed-effects
directory requires both indices. If its name still has the form
`copeN.feat`, N must match the source index. Use ordinary positive
decimal digits without padding, or a distinct descriptive folder name.
For a run, set `level="run"` and supply its FEAT directory and `cope`.
Select a run directory outside any `.gfeat` tree. This layout check
applies to FEAT directory selection. With explicit estimate and baseline
files, verify the model level and scaling yourself.
The local index matches `cope`, and `design.lcon` and `design.lev` must
be absent. Each directory needs a unique `mean_func` baseline and one
image for the selected COPE.

Check `design_evidence`. A supplied matrix (`matrix`) must agree with the
design dimensions and have a nonzero selected row. Without a matrix,
`declared_count` records a supplied contrast count. A height vector
alone (`heights_only`) supplies a factor for an explicit or run index
without confirming the number of contrasts. The local design provides
`local_contrast_name` when available. An optional `contrast_id` labels
the analysis separately.

Verify model level, contrast direction, signal units, contributing runs
and anatomical alignment independently. [FSL's guide](https://fsl.fmrib.ox.ac.uk/fsl/docs/task_fmri/feat/featquery.html)
describes effective heights. [Featquery 2104.0](https://git.fmrib.ox.ac.uk/fsl/feat5/-/blob/2104.0/featquery?ref_type=tags)
uses the local height and recorded lower-level height. This Python route
requires the applicable factors and baseline and makes no FSL calls.
Design scaling and event timing affect interpretation. For single-event
amplitudes, see [Mumford, pp. 2–5](https://jeanettemumford.org/assets/files/perchange_guide.pdf)
and [Pernet (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3896880/).

Supply stable, distinct regular files without symbolic or hard links.
Use real scalar `.nii` or `.nii.gz` images of at most 64 bits per voxel
with three nonempty axes, the same shape and matching spatial units.
The [grid and binary64 decoding limits](#example-generic-nifti-extraction)
apply, and each image needs a coded qform or sform. For independently
verified corresponding arrays without coded geometry, use the
[array function](../packages/research-neuro/README.md#percent-signal-change-in-python).

Planning reads headers and design metadata. Execution rechecks inputs,
requires finite mask values of exactly 0 or 1 and returns a dictionary
with resolved paths, grid, factors, status and counts. Pass `output_path`
to request a new JSON file on successful execution. A selected nonfinite
estimate or nonfinite or nonpositive baseline withholds the mean by
default. Use `invalid_voxels="omit"`
to allow partial support. Only `ok` and `partial` have a mean in percent.
An empty mask gives `no_support`. Precision and range errors still raise.

### Managed native PSC

Use `backend: native_psc` for local tables from supplied fitted contrasts
and existing masks. It runs the same native calculation as the standalone
command, with no FSL invocation. For execution by FSL use the separate
[Featquery backend](#percent-signal-change-with-fsl-featquery).

Save the following as `config/analysis/extraction_sets/signed.yaml` in
your project. Supply matching images relative to the project root, or
use a named `root_ref` and one `path` or `pattern` per input. Replace the
example entities and height with those from your fit.

```yaml
extraction_set:
  name: signed
  subject: sub-01
  session: ses-02
  task: memory
  space: T1w
  model: taskfit
  outputs:
    root_ref: artifacts_root
    path: roi-tables/signed
    format: tsv
  targets:
    -
      name: Run01
      backend: native_psc
      run: "01"
      level: run
      contrast_id: task_minus_rest
      scaling: height
      height: 1.5
      inputs:
        estimate: maps/effect{run}.nii.gz
        baseline: maps/mean{run}.nii.gz
      roi_masks:
        -
          label: Seed
          path: masks/seed.nii.gz
        -
          label: Reference
          path: masks/reference.nii.gz
```

```bash
rp analysis roi extraction validate signed --project project-demo-roi
rp analysis roi extraction doctor signed --project project-demo-roi
rp analysis roi extraction run signed --project project-demo-roi
rp analysis roi extraction run signed --project project-demo-roi --execute
```

Each target declares one measurement with distinct labeled masks. Give
each estimate its own target and a distinct alphanumeric name or `desc`
for its table. The filename omits the run, so choose different descriptors
across runs. Supply singular text entities once, shared or on the target.
Subject, task and space are required. Session, model and a run-level
`run` are optional. A combined `fixed_effects` target omits `run`. The
backend can be shared at extraction-set level. Put `contrast_id`, `level`,
scaling and voxel policy on the target.

Use alphanumeric subject, session and run labels. An optional `sub-`,
`ses-` or `run-` prefix is removed once for that entity. Input templates
and table IDs use the bare labels. Quote numeric labels to preserve
leading zeros. For example, `run-01` and `"01"` give the same ID, distinct
from `"1"`. Keep `outputs.path` literal, without template placeholders.

For FEAT, replace the explicit inputs with `inputs.feat_dir` and remove
all scaling and height fields. Keep the required `contrast_id` and
`level`. Supply `cope` and the applicable `local_cope` as unquoted
positive YAML integers on the target. The
[same model assumptions](#python-and-model-assumptions) apply. The only metric is `mean_psc`. Validation checks declarations.
Planning checks file headers and design metadata and lists deferred
voxel checks. Doctor and execution check every mask. A missing input,
invalid selection, numerical error or empty support blocks the set.
Only explicit `invalid_voxels: omit` permits a partial measurement.
If planning stops early, doctor marks the input inventory incomplete.
Correct the reported error and rerun doctor to check the remaining files.

Execution stages a values and QC table per target together. Both retain
the measurement identity, backend, operand source, scaling factors,
status and voxel counts. In both tables, `mean_psc` is in percent.
The `spatial_units` field describes the NIfTI grid. QC adds local paths,
grid dimensions, the affine and inclusion details.
Use `runtime.existing_output` for [replacement policy](#naming). Keep output
locations separate from inputs, image variants and FEAT directories.
Native sets do not support LOSO publication or runtime cleanup.

## Example: FSL Featquery Extraction

This experimental local workflow requires FSL for execution. Use the
published `SeedA` mask from `loso_demo` above and an existing FEAT directory
on the same grid. In `config/analysis.yaml`, set
`analysis.external_input_roots.first_level_feat_root.local_root` to the
directory containing `sub-001/`. Confirm that `CondA` is COPE 1 in the
selected design and that the FEAT directory is writable for local output.
Save this extraction set as
`project/project-demo/config/analysis/extraction_sets/modelA_featquery.yaml`.

```yaml
extraction_set:
  name: modelA_featquery
  roi_set_ref: loso_demo
  subjects:
    - sub-001
  session: ses-01
  task: exampletask
  model: ModelA
  space: MNI152NLin2009cAsym
  roi_mask_source:
    source: roi_set_publication
  outputs:
    root_ref: dataset_derivatives_root
    path: .research-platform/roi-loso-flame1-runtime/modelA_featquery
    format: tsv
  runtime:
    existing_output: fail
  targets:
    -
      name: FeatqueryValues
      backend: fsl_featquery
      desc: ModelAFeatquery
      metrics:
        - mean_cope
        - roi_voxel_count
      inputs:
        feat_root_ref: first_level_feat_root
        feat_dir: "{subject_dir}/{session_dir}/func/sub-{subject_id}_{session_dir}_task-{task_id}_model-{model}.feat"
        value_image: "stats/cope{cope}"
      contrasts:
        -
          id: CondA
          cope: 1
          desc: CondA
      roi_labels:
        - SeedA
      featquery_output_name: "fq_{roi_label}_{source_contrast}_cope{cope}"
      missing:
        feat_dir: warn
        roi_mask: warn
        report_values: warn
```

For Featquery, any target-level `subject`, `subject_id`, `subjects` or
`subject_ids` replaces the shared subject selection. The same rule
applies to session, task and model. Use one nonempty string or a list
of distinct strings per selector. Aliases at the same level must agree
in order after removing optional `sub-` and `ses-` prefixes. A target
inherits shared session and model settings unless it overrides them.
Omit a dimension at both scopes when it does not apply.

Specify each source contrast once. A complete target selection replaces
the shared selection. Use positive ASCII indices without leading zeros.
Use `--contrast CondA:2` with `rp analysis roi extraction init` to create
a scaffold. To change an existing extraction set, edit its YAML. Choose
one form per scope, even for repeated values.

- Prefer `contrasts` entries with a unique `id` and positive `cope` such as
  `2` or `"2"`. Equivalent `name` and `cope_number` spellings must agree.
  Distinct labels may refer to the same COPE.
- For one contrast, use `source_contrast` and `cope` together.
- For parallel lists, pair `contrasts` (or `source_contrasts`) containing
  names with exactly as many `copes` (or `cope_numbers`) in matching order.

For a run, `stats/cope2` requires source `cope: 2`. The default run image
is `stats/cope{cope}`. Higher-level layouts require an explicit local
choice. For example, replace the target's `contrasts` and `inputs` blocks
with these fields to select source 2 and local contrast 1.

```yaml
contrasts:
  -
    id: CondA
    cope: 2
inputs:
  feat_root_ref: first_level_feat_root
  feat_dir: "{subject_dir}/{session_dir}/session.gfeat/cope{cope}.feat"
  value_image: "stats/cope1"
```

Alternatively, set `local_cope: 1` alongside `inputs` and omit
`value_image` from both scopes. If you supply both, the rendered image
must match `local_cope`. The local index can differ across designs. The plan
records `cope`, `local_cope`, `level` and `level_source`. Without an explicit
level it interprets `.gfeat/copeN.feat` as a higher-level layout and assumes
a run elsewhere. Verify the model, contrast direction and local design
independently. Paths and numbers alone cannot establish them.

To declare a nonstandard fixed-effects layout, set `level: fixed_effects`
and `local_cope` alongside `inputs`. A folder named
`copeN.feat` must still match the source index for fixed effects.
Move per-contrast level, image and conversion choices to separate targets.
Select runs by FEAT paths instead of `run` or `runs`. Remove native Python
scaling and `invalid_voxels` settings from Featquery targets.

Plan without running FSL:

```bash
rp analysis roi extraction run modelA_featquery --project project-demo
```

Run locally after reviewing the plan:

```bash
rp analysis roi extraction run modelA_featquery --project project-demo --execute
```

When ROI masks come from an ROI set, `roi_set_ref` points at
`config/analysis/roi_sets/<roi-set>.yaml`. New generated featquery configs use
published masks from the referenced ROI set's `publication.root/masks/`; old
configs without `roi_mask_source` continue to use runtime masks from
`outputs.root/rois/<roi_set>/`. Keep the original LOSO inputs accessible
for planning and validation even when the masks have been published.
If you have only the derived masks, use explicit masks. Remove `roi_set_ref`
and `roi_mask_source` and replace the target's `roi_labels` with the following
block at the same indentation as `inputs`. Supply the file under
`config/analysis/masks/`.

```yaml
roi_masks:
  -
    label: SeedA
    family: manual_mask
    root_ref: project_roi_root
    pattern: "masks/{subject_dir}/{session_dir}/func/sub-{subject_id}_{session_dir}_task-{task_id}_label-SeedA_mask.nii.gz"
```

Plan-only output includes missing-input warnings, expected featquery output
directories, report paths, and command argument vectors such as:

```text
featquery 1 <feat_dir> 1 stats/cope1 fq_SeedA_CondA_cope1 <roi_mask>
```

The JSON plan preserves each argument, including spaces in paths.
Check that the installed external script can handle those paths and
its working directory. The platform cannot control how a script
passes arguments to other programs or what extra files it creates.

### Percent Signal Change with FSL featquery

`mean_cope` is the raw mean COPE value reported by FSL `featquery` without
percent-signal-change conversion. Existing `mean_cope` configurations keep this
behavior and render commands without `-p`.

`percent_signal_change` requests conversion by FSL `featquery` with `-p`
and records the reported mean in `mean_psc`. Use a relative `value_image`
such as `stats/cope1` or `cope1` with an optional `.nii` or `.nii.gz` suffix.
Use a positive index without leading zeros. Keep one NIfTI file per stem
for both the COPE and the separate ROI mask. Remove competing formats,
including Analyze pairs, from the lookup directory.

For PSC, replace the target's `metrics` block with these two settings at
the same indentation as `inputs`. Choose a distinct output name if keeping
the raw extraction.

```yaml
metrics:
  - percent_signal_change
  - roi_voxel_count
featquery:
  include_percent_signal_change: true
```

That target renders command argument vectors such as:

```text
featquery 1 <feat_dir> 1 stats/cope1 fq_SeedA_CondA_cope1 -p <roi_mask>
```

Use separate targets for `mean_cope` and `percent_signal_change`. The plan
retains the requested filename, but passes the extensionless COPE operand
for `-p` so FSL can recognize the trailing contrast number. Review earlier
PSC runs that passed a suffix to FSL. A plausible result may be a raw
mean. Rebuild those plans and verify the design and conversion independently
before using the estimates. A successful command alone cannot establish
that PSC prerequisites were met or that FSL applied the conversion.

An explicit target `include_percent_signal_change` replaces the shared
flag. Keep only one consistent value per scope, including any `featquery`,
`fsl`, `backend_settings` or `fsl_featquery` blocks. The effective flag must
agree with the requested metrics.

#### Managed PSC checks

Planning displays the intended arguments. Supply the COPE, `mean_func`,
ROI mask and applicable design files before execution. Featquery must
produce a new mask and report during the run. Raw `mean_cope` does not
require a baseline or height files.

- The COPE, `mean_func`, supplied mask and returned mask must each be
  one regular single-file NIfTI (`.nii` or `.nii.gz`) without links, with
  real values of at most 64 bits per voxel and a coded sform or qform.
  All four must share the 3D grid and spatial units. Both masks must be
  binary and select the same voxels. Selected COPE values must be
  finite and selected baseline values finite and positive. Values outside
  the mask do not enter those checks.
- Supply one unambiguous `/PPheights` row in `design.con` with a positive
  finite height for the selected local contrast. Use ordinary spaces or
  tabs and decimal numbers without integer padding. Scientific notation
  is supported. Keep the token `PPheights` out of titles. Check any
  declared dimensions and matrix against the local design.
- For higher-level PSC, including `.gfeat/copeN.feat`, provide the
  single positive lower-level height in `design.lcon`. A run cannot
  carry `design.lev` or `design.lcon` or use a `.gfeat` directory or its contents.
  The height product in the order
  `100 × local height × lower height` must remain positive and finite.
  These requirements rule out some fallback behavior of external scripts.
- Without a regular `design.lev` file, Featquery can infer mask space
  from dimensions even in a higher-level directory. Managed PSC refuses
  a `reg/standard` or `reg/highres` image matching the supplied mask
  dimensions when that marker is absent. In this case the platform
  rejects a linked `reg` directory and checks that each available
  reference has a single unambiguous NIfTI file. It does not validate
  the full registration directory. Any `design.lev` must be a regular
  file without symbolic links.

Keep inputs stable. The installed script may also need `example_func`
or other registration inputs. Check its requirements and alignment
independently. For ambiguous mask space, consider the native Python
method on a verified grid.

For example, three COPE values `[2, -1, 6]` with run height `1.5`
and baseline `[200, 100, 300]` correspond to `[1.5, -1.5, 3]` percent.
The voxelwise mean is **1%**. Managed extraction records FSL's reported
mean, which can reflect tool-specific precision and rounding. The checks
establish eligibility and a conversion request. Verify model history,
the installed script and scaling independently, especially for extreme
values. See [FSL's Featquery guide](https://fsl.fmrib.ox.ac.uk/fsl/docs/task_fmri/feat/featquery.html).

For direct Python execution, choose a fresh output name. Avoid the COPE
and mask stems or their FSL filename variants in the same directory.
Injected runners must return an integer status or an explicit integer
`returncode`. Success requires zero and a new, regular, nonempty
`report.txt`. Standalone parsing retains a zero count as evidence and
marks that report unusable.

Managed PSC also requires a fresh `mask.nii` or `mask.nii.gz` from
Featquery with the same binary support and grid as the original mask.
Any mismatch stops runtime replacement. Managed extraction checks the
staged report's SHA-256 and, for PSC, the returned mask's SHA-256 again
before promoting the runtime outputs. Use `missing.report_values: fail`
to stop on missing or conflicting statistics. With `warn` and explicit
runtime replacement, a QC exclusion can replace a previous valid result.
Canonical publication follows runtime promotion with its own replacement
policy. A publication failure can leave new runtime files alongside
older published tables. Check publication status before using them.

Managed raw and PSC extraction require a nonempty binary source mask.
The adjacent JSON sidecar is optional. If present, use a regular file
without links or duplicate keys. Keep runtime fields, including those
under `RuntimeSidecar`, consistent with published fields. For example,
`voxel_count` and `VoxelCount` must agree. Supply a nonnegative JSON integer
or a legacy decimal string such as `"19"` with no padding. If present,
`shape` must contain three positive JSON integers. Preflight checks both
against the original mask. Zero support stops execution. JSON numbers
with fractions or exponents round to binary64 precision. The entire
sidecar is rejected if a number overflows or a nonzero value rounds to
zero. Representable subnormal values and signed zeros are accepted.

Use a nonempty list of QC codes for `qc_flags` or `QCFlags`. A code
beginning with `fail` in any letter case records `roi_qc_failed` and
excludes the measurement from the values table. Combining `pass` with
any failure invalidates the sidecar and stops execution.

`HeldOutSubject` or `held_out_subject` must match the requested participant.
Write IDs as JSON strings. `"001"` and `"sub-001"` agree, while `"1"`
is different. A supplied `Subject` or `subject_id` must match for
participant-level or held-out records. A supplied training list for
a held-out participant must contain distinct IDs and exclude that participant.

For runtime or published masks from an ROI set, any supplied ROI label
must match the selected build. For LOSO builds, `source_contrast` or
`ContrastName` identifies the configured contrast ID in the build job.
Any supplied ID, contrast alias, COPE number and training membership
must match that job, even if the sidecar omits the held-out ID.
Independent explicit masks can have a different label and defining
contrast from the measurement. These checks cannot establish independence.

QC records `source_mask_voxel_count` and `reported_voxel_count` separately.
For raw COPE, `roi_voxel_count` retains the verified sidecar count when
available and otherwise the report count. Neither verifies the sampled
mask. Check `roi_voxel_count_source` for `sidecar` or `report`.

For managed PSC, `roi_voxel_count` counts the verified returned mask
(`returned_mask`). QC also retains `sidecar_voxel_count` if supplied.
FSL's reported count is required even when requesting only PSC. It can
equal the mask size or the number of nonzero COPE values within it.
For example, `[0, -1, 6]` permits a report count of 2 or 3 on three
voxels. The count alone does not determine the mean's denominator.
For an all-zero COPE in a nonempty mask, every reported intensity
statistic must be zero. Only a matching positional row with all-zero
statistics can support a count of zero in that case. Cancellation of
nonzero values can produce a zero mean but cannot justify a zero count.

If all selected COPE values are nonnegative or all are nonpositive,
managed PSC rejects the opposite sign in positional intensity summaries
or in a labelled PSC mean or median. Standard deviation is excluded from
this sign check. Rounded zeros are allowed. A reported maximum voxel
coordinate must lie within the COPE grid. This check establishes grid
bounds only. Millimetre coordinates can be negative.

When checked against a single-image command, a positional FSL report
row must identify FEAT index 1 and the selected COPE. It includes
maximum voxel coordinates and optionally three millimetre
coordinates. Standalone parsing also accepts shorter legacy rows. Its
`required_metrics` is the caller's assertion about conversion for positional
means. For labelled reports, use one explicit value per line, such as
`Mean PSC: 1.25` or `Mean cope: 2.5`. A generic mean is raw. Labels alone
cannot confirm the source image or conversion. Replace duplicate fields and
column-header tables with a single unambiguous report.

By default, extraction writes BIDS-like group-level derivatives under the
configured output root:

```text
<output_root>/roi_extract/<extraction_set>/group/<session>/group_<session>_task-<task>_desc-<targetDesc>_values.tsv
<output_root>/roi_extract/<extraction_set>/group/<session>/group_<session>_task-<task>_desc-<targetDesc>_qc.tsv
```

Use the values TSV for statistics. It is analysis-ready: path, provenance,
runtime, command, usability, `qc_flags`, and `warnings` columns are omitted, and
metric columns that are completely empty, such as an unreported `mean_psc`, are
omitted as well. The `subject_id` and `session_id` columns use BIDS entity values
without `sub-` or `ses-` prefixes, for example `002` and `01`.

For a target with multiple FEAT directories, both tables include
`feat_index`, the zero-based position in the declared order before missing
directories are skipped. Use it with the participant, model, ROI and
contrast columns to look up `feat_dir` in QC. This position supplies no
run ID or evidence of independence. Both tables identify the source
`cope`. QC also records the selected image's `local_cope`.

Example values columns include:

```text
subject_id  session_id  task_id  model  roi_set  roi_label  roi_desc  roi_family  source_contrast  cope  mean_cope  mean_psc  roi_voxel_count  thresholded_peak  below_threshold_fallback  peak_x_mm  peak_y_mm  peak_z_mm  z_at_peak
```

Use the runtime QC TSV for the private execution audit. It includes all rows,
including rows excluded from the values TSV, and may retain exact paths,
commands, backend, usability, `qc_flags`, and `warnings`. Its canonical
published counterpart keeps the reusable diagnostics and portable source
references, but omits exact runtime commands and rejects unmapped local paths.
The QC table also records whether each row was included in the values table and,
when excluded, the reason.

The report parser tolerates colon, tab, and multi-space label/value variants.
It prefers explicit labels such as `Mean % signal change`, `Mean cope`, and
`Voxels`. If requested values are missing or a report line contains ambiguous
numeric values, the QC row records flags/warnings instead of inventing a value;
unusable rows are omitted from the values TSV.

Featquery extraction consumes existing FEAT directories and existing ROI masks only. It does
not create subject-level fixed effects, run group FEAT, change LOSO FLAME1 map
generation, stage SLURM/HPC jobs, run remotely, or wire ROI extraction into the
analysis-bids runtime pipeline.

## Sidecar Fields

ROI JSON sidecars can record:

- held-out subject, session, task, and model
- ROI label and family
- source contrast
- full-sample seed coordinate
- search radius
- LOSO peak coordinate
- z value at the selected peak
- selected peak coordinate and voxel index for generic functional maps
- sphere radius
- z threshold
- thresholded versus below-threshold fallback status
- mask intersection policy
- voxel count
- warnings and QC flags

Example:

```yaml
roi_label: LosoExample
roi_family: loso_group_map
held_out_subject: sub-001
session: ses-01
task: exampletask
model: ModelA
source_contrast: condition_a_gt_baseline
full_sample_seed_coordinate: [0, -52, 26]
search_radius_mm: 12
loso_peak_coordinate: [2, -50, 24]
selected_peak_z: 4.2
sphere_radius_mm: 6
z_threshold: 3.1
fallback_status: thresholded
mask_intersection_policy: intersection
voxel_count: 104
warnings: []
qc_flags: [pass]
```

## Current ROI Lifecycle Surface

- Local plan-only validation for generic ROI build and extraction configs.
- Local `--execute` builds for `coordinate_sphere`, `manual_mask`, and
  `functional_threshold_map`.
- Local FSL-backed LOSO ROI mask builds from existing fixed-effects inputs.
- JSON sidecars beside generated masks.
- BIDS-like ROI mask paths using `label-<roi>` and `desc-<methodContrast>`.
- Local `generic_nifti` and `native_psc` extraction tables in TSV or CSV format.
- Local `fsl_featquery` plan-only command reporting and optional execution from
  existing FEAT directories or fixed-effects COPE-style directories.
- Safe parsing of synthetic or real `featquery` `report.txt` outputs into group
  summary TSV/CSV tables.
- Advanced MNI-to-T1w or subject-reference ROI transform planning and explicit
  execution with `antsApplyTransforms` preflight and post-execution ROI QC.
- Project-relative and named-root paths such as `project_roi_root`,
  `artifacts_root`, `dataset_root`, `derivative_root`, and
  `analysis.external_input_roots` entries when configured.
