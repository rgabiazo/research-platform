# preprocess-bids

> **Alpha status — Experimental or external-runtime.** This is substantive
> orchestration with automated planning and adapter coverage, not a supported
> end-to-end public preprocessing workflow. The checked-in public inputs are
> insufficient for imaging execution.

This pipeline coordinates adapter-driven BIDS preprocessing. Its Snakemake
workflow loads a reviewed run manifest, delegates runtime-plan construction to
the registered adapter, fans out plan units, and aggregates completion markers.
It does not own tool-specific scientific or command semantics:

- `research-core` owns generic manifests and orchestration contracts;
- `research-neuro` owns the DeepPrep and fMRIPost-AROMA adapters, discovery,
  validation, and command rendering;
- `research-hpc` owns generic remote transfer and scheduler mechanics; and
- this directory owns workflow definitions, profiles, and thin runners.

Before execution, each unit must match its ordered steps, count and
planned marker path. A single fMRIPost-AROMA subject can have several
steps. If an older plan lacks a `unit_id` on any top-level workflow step
or fails these checks, build a fresh plan in a new run and review it
against the intended inputs.

Choose fresh JSON plan and command preview paths. When an adapter builds
a plan again, it requires byte-for-byte matches for the existing pair.
Each referenced fMRIPost-AROMA BIDS filter must be a regular file with
one link and match the generated JSON exactly. The adapter accepts the
current sorted key order and the earlier insertion order.

Start the managed runner with empty `outputs/` except for the required
[DeepPrep BOLD-only Recon trees](../../docs/how-to/run-deepprep-on-slurm.md#check-the-execution-scope).
The runner records
`runtime-review.json` beside the run manifest and checks the batch,
plan, executable preview and selected filters before use and before
writing success markers. Dry runs permit only `--plan-only`. Even on
a dry run, this action can write the plan, preview, filters and review
without running preprocessing or writing a success marker.
`--aggregate-only` checks the preparation and all unit receipts and
rechecks the recorded product metadata before marking the run complete.
The default `bids_preprocess` target repeats this check even if the final
marker exists. Keep the generated work directory and run paths together.
Use a fresh ID after failure. Rerunning Snakemake on an existing run can
remove earlier outputs before the runner checks them.
These local workflow receipts cannot establish a terminal scheduler
state or scientific validity. Check the job status and results separately.

Keep the execution dataset stable after runtime planning. DeepPrep
rechecks eligible T1w and BOLD inputs for each participant and task,
or the required Recon files instead of T1w in BOLD-only mode.
Functional runs also check eligible B0 field maps across the selected
participant’s sessions. Managed DeepPrep steps recheck applicable
adjacent and inherited JSON sidecars by path, revision and content hash.
fMRIPost-AROMA rechecks matching raw and derivative BOLD files under
the generated filters. Unit checks assume BIDS files belong under the
correct participant directory. Initial review and aggregation scan the
full requested scope. Transfer checks do not establish this membership.
Review field map use, metadata meaning, file validity and external
dependencies separately. The checks cover selected files only.

For missing, changed or older controls, preserve the run and choose a
fresh ID. See [runtime plan and command preview](../../packages/research-neuro/README.md#runtime-plan-and-command-preview)
for file permissions and recovery limits.

Review each step's `expected_products`, a minimum list of filenames
relative to its `output_dir`. Runtime planning requires fresh product
paths and real parent directories. If a target exists, preserve it and
use a fresh run ID. Each successful child must produce these files as
nonempty regular files without links before the next child runs.
Check the actual files and diagnostics. Presence, reports or a successful
process exit alone cannot establish valid completion or scientific correctness.

For fMRIPost-AROMA 0.0.12, check `_desc-aroma_metrics.tsv` for **every**
matched run, even when a single invocation covers several runs.
Product names use the matched `sub`, `ses`, `task`, `acq`, `dir` and `run`
labels in that order, omitting absent labels and retaining run padding.
Omit `denoising_method` for metrics alone. A single `aggr`, `nonaggr`
(scaffold default) or `orthaggr` also requires the corresponding
`_space-MNI152NLin6Asym_res-2_desc-<method>Denoised_bold.nii.gz`.
Distinct products can share the same subject and session directories.

Keep each `*.attempt.json` with its marker. After a failed or interrupted
attempt, reconcile any running jobs and use a fresh ID. Repeating a
verified success leaves the results in place. Read the
[receipt limits](../../packages/research-core/README.md#managed-bids-receipts)
and check the actual image, derivatives and reports separately.

Execution requires user BIDS data, Snakemake, the selected tool or container
runtime, any tool-specific assets such as a FreeSurfer license, and site
configuration for remote use. fMRIPost-AROMA also requires matching input
derivatives. [Prepare both trees](../../docs/how-to/hpc-setup.md#prepare-fmripost-aroma-inputs)
on the execution host before building the runtime plan. No checked-in
project supplies a complete executable imaging dataset, and no live-cluster
validation has been accepted. Adapter presence, a rendered plan, or mocked
execution evidence does not change that support boundary.

DeepPrep uses the selected profile's `environment` inside its container.
fMRIPost-AROMA does not support profile environment overrides. Move job
variables to `compute.slurm.environment` and [regenerate your plan](../../docs/how-to/hpc-setup.md#bids-tool-environments).

DeepPrep and fMRIPost-AROMA request read-only mounts for raw inputs,
input derivatives, filters and license files where applicable. Output,
work and TemplateFlow mounts remain writable. Choose host and container
paths without `:` for Docker, Apptainer and Singularity. Also avoid `,`
for Apptainer and Singularity. Rename or relocate ambiguous paths before
planning. Keep read-only and writable mount trees separate, including
their aliases. Derivative inputs can sit beneath raw BIDS inputs when
both mounts are read-only. Put writable outputs outside the raw tree,
including when the raw tree contains a `derivatives/` directory.
Inspect the actual mounts on your host, including any implicit
or nested mounts. See [cache requirements](../../docs/how-to/hpc-setup.md#container-cache-requirements)
for image and Nextflow preparation.

For fMRIPost-AROMA, `RP_TEMPLATEFLOW_HOME` takes precedence over
`TEMPLATEFLOW_HOME` on the execution host. The dedicated runner also
honors the pipeline's `tool.templateflow_home` when neither variable is set.
By default, runs with outputs under `<artifacts-root>/runs/<run-id>/outputs`
share `<artifacts-root>/templateflow` when the artifacts root is below the
filesystem root. Other layouts use `templateflow/` inside the output
directory. Choose an output directory below the filesystem root.
The container always sees the cache at `/templateflow`.

For [DeepPrep](../../docs/how-to/run-deepprep-on-slurm.md#check-the-execution-scope),
use one row per participant and task, or per participant for anatomy
alone. Leave session and acquisition run fields blank. All eligible
sessions and runs on the execution host are in scope.

DeepPrep 25.1.0 anatomy and combined plans list `mri/T1.mgz`,
`mri/aparc+aseg.mgz`, `surf/lh.white` and `surf/rh.white` under
`Recon/sub-<id>`. In `bold_only` mode the existing reconstruction is
an input. Each functional series needs a coregistration transform and
a preprocessed template volume under `BOLD/sub-<id>/func`. For
`bold_volume_space: "None"`, look for the motion transform instead
of that volume. Optional confounds, surfaces and CIFTI files need separate review.

For functional `bold_cifti: true`, set `bold_surface_spaces: fsaverage6`
(change any `fsnative` setting), `bold_volume_space: MNI152NLin6Asym`
and `bold_volume_res: 2`. DeepPrep uses `res-02` there. Other functional
plans send unpadded decimal indices such as `2` for `res-2`.
Use a positive integer below 2^63. Confirm the index exists for your
template and inspect image dimensions separately.

See the [capability matrix](../../docs/capabilities.md), the
[HPC setup guide](../../docs/how-to/hpc-setup.md), and
[ADR-0005](../../docs/decisions/ADR-0005-bids-tool-adapters.md).
