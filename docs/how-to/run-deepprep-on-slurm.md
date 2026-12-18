# Run DeepPrep on SLURM

> **Alpha support — Experimental or external-runtime.** Adapter behavior,
> planning, and dry-run safety are tested. This guide requires user raw BIDS
> data, a FreeSurfer license, Nextflow, a container runtime, and a configured
> site. It has not been validated against a live cluster for this release
> candidate.

This guide covers the reusable raw-BIDS DeepPrep workflow on a generic SLURM cluster. Project and
connection details stay in project configuration and local, untracked files under `secrets/`.

## Prerequisites

- A valid raw BIDS dataset is available locally.
- A FreeSurfer license is available locally and at a configured remote path.
- Compute nodes can run Apptainer, either directly or through an optional site module.
- The project uses the `deepprep` preprocessing adapter.

Use neutral values while trying the workflow:

```bash
export PROJECT="<project>"
export BATCH="synthetic-deepprep"
export TASK="exampletask"
export SUBJECT="synthetic01"
export HPC_LOGIN_USER="<cluster-user>"
export HPC_LOGIN_HOST="<login-host>"

export LOCAL_BIDS_ROOT="/path/to/synthetic-bids"
export REMOTE_BIDS_ROOT="<remote-bids-root>"
export FS_LICENSE_FILE="secrets/freesurfer/license.txt"
export FS_LICENSE_REMOTE="<remote-license-path>"

export RP_REMOTE_WORKSPACE_ROOT="<remote-workspace-root>"
export RP_REMOTE_ARTIFACTS_ROOT="<remote-artifacts-root>"
export RP_REMOTE_CONTAINER_ROOT="<remote-container-root>"
```

## Configure a local target

Create the local starter configuration and keep it untracked:

```bash
rp hpc setup \
  --target target-a \
  --host "$HPC_LOGIN_HOST" \
  --user "$HPC_LOGIN_USER" \
  --remote-workspace-root "$RP_REMOTE_WORKSPACE_ROOT" \
  --remote-artifacts-root "$RP_REMOTE_ARTIFACTS_ROOT" \
  --remote-container-root "$RP_REMOTE_CONTAINER_ROOT"

rp hpc validate --target target-a
rp hpc target use target-a
```

`rp hpc setup` writes local defaults and an SSH-profile template under
`secrets/`. It makes no network call and does not test credentials, host
reachability, the scheduler, storage, runtime, or data. The default
provider-neutral `generic` template assumes no provider, authentication
method, module stack, scratch
path, container runtime, account, partition, or software version. The explicit
`--template alliance` form is an optional provider integration requiring site
review, not live-provider validation.

`rp hpc validate` writes nothing and contacts nothing. It verifies the local
target/profile structure, project override, remote-root syntax, placeholders,
and required `atomic_no_replace` policy declaration. That policy is declared,
not remotely verified. Site modules, accounts, partitions, container/cache
roots, and identity-file references belong in `secrets/hpc/` only when the
reviewed site requires them.

`rp hpc init` remains a legacy, backward-compatible Alliance-oriented
local-default helper; it is not the beginner entry point.

## Scaffold and configure the project

Create a raw-BIDS DeepPrep project when one does not already exist.
Use an existing local directory and an absolute remote path without
`..`. Choose an ASCII BIDS task label (letters, digits or `+`, optionally
prefixed by `task-`). Avoid digit-only tasks such as `01` and any spelling of
`true` or `false`. [Nextflow type detection](https://github.com/nextflow-io/nextflow/blob/v24.10.3/modules/nextflow/src/main/groovy/nextflow/cli/CmdRun.groovy#L646-L658)
can change those labels. For those tasks use a separately validated workflow.
The participant argument includes `sub-` to preserve labels such as `001`.
To discover several tasks, omit `--task-id` during setup and discovery and
leave `bold_task_type` unset. The examples below select one task.

```bash
rp project init bids-preprocess \
  --project "$PROJECT" \
  --tool deepprep \
  --study-root "$LOCAL_BIDS_ROOT" \
  --remote-study-root "$REMOTE_BIDS_ROOT" \
  --task-id "$TASK"
```

After the overlay exists, repeat offline validation with its target override:

```bash
rp hpc validate --target target-a --project "$PROJECT"
```

Only after offline validation, the following **SSH-active** readiness check
immediately loads the selected profile and contacts its host. It may prompt for
host-key acceptance, authentication, or MFA, and has only mocked repository
evidence:

```bash
rp hpc doctor --project "$PROJECT"
```

Keep runtime choices in `project/$PROJECT/config/preprocessing.yaml`. A typical synthetic example
sets `bold_task_type: exampletask`, the desired output spaces, and the local and remote FreeSurfer
license paths. Keep container and Nextflow versions pinned in project compute configuration.

Set `ignore_error` to false or omit it. Use one nonnegative integer for
`bold_skip_frame` (legacy alias `bold_skip_frames`). Set `bold_confounds: false`
to request disabling [confound generation](https://github.com/pBFSLab/DeepPrep/blob/25.1.0/deepprep/nextflow/deepprep.nf#L2819-L2826).
Functional plans require the default `bold_sdc: true`. DeepPrep 25.1.0
can still use field maps during [per-series processing](https://github.com/pBFSLab/DeepPrep/blob/25.1.0/deepprep/nextflow/bin/bold_preprocess.py#L237-L260)
with `bold_sdc: false`. Requesting correction does not establish that
correction was applied. Use a separately validated workflow if you need it disabled.

For DeepPrep, the Apptainer and Singularity backends enable Nextflow
staging by default. Prepare the jar before launching jobs. Setting
`nextflow.enabled: false` skips both the preparation download and the
per-unit copy. Check that your runtime can supply Nextflow in that case.

DeepPrep always uses a container. Omit `container.enabled` or set it to
unquoted `true`. The DeepPrep profile's `environment` mapping sets variables inside the
container. Use distinct shell variable names and values that remain
nonempty after expansion. Apptainer and Singularity treat commas as
assignment separators, so omit commas from values. Docker accepts
commas. Move host cache variables to `compute.slurm.environment` for
both preparation and the job, then regenerate your plan.

Use a separate `nextflow.host_home` and give `nextflow.version` and
`nextflow.jar_name` one literal path component each. Leave
`nextflow.container_home` and the container's `NXF_HOME` at
`/output/WorkDir/nextflow` when staging the jar.
Keep shared caches outside the managed unit output tree. Choose matching
registry sources and site paths on both hosts. With `pull_mode: never`,
Apptainer and Singularity require a pre-staged image path such as a
`.sif` file in `container.image`. Keep its registry URI in
`container.source_image` or pass `--source-image` for jar preparation.
Docker can use a registry image directly.

Check the [cache requirements](hpc-setup.md#container-cache-requirements) on the
preparation and compute hosts. The preparation host needs network access
and `curl` or `wget` for a missing jar. Both hosts need Python 3 for
path checks, including compute jobs with pre-staged images. When overriding
the image destination, define the original profile's path variables on
the preparation host too. Preview the command first.

```bash
rp hpc container prepare --project "$PROJECT"
```

Review both destinations and the configured sources. Existing nonempty
regular files are reused without a checksum check. Authorize the remote
preparation only after checking site policy and the versions.

```bash
rp hpc container prepare --project "$PROJECT" --execute
```

Do not add site module commands to the public root `WORKSPACE.yaml`. Put optional module and directory
setup in the selected local target or in the project compute config when it is genuinely project-wide.

## Choose resources

DeepPrep fan-out uses the project compute policy. For example:

```yaml
compute:
  policy:
    presets:
      deepprep:
        cpus: 4
        ram_gb: 32
        threads: 4
        n_jobs: 10
```

`cpus` and `ram_gb` are per-unit requests, `threads` controls each DeepPrep unit, and `n_jobs`
limits concurrent units. Start with a small `n_jobs` value and increase it only after a successful
trial run.

## Validate and discover

```bash
rp config validate --project "$PROJECT"

rp batch discover bids \
  --project "$PROJECT" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK"
```

Review `project/$PROJECT/manifests/batches/$BATCH.tsv` before continuing.
Discovery can fill the starter header and reuse an identical table. For a
different selection, set `BATCH` to a fresh name and use it throughout sync,
verification and submission.

For manual batches, use `subject_id`, `session_id`, `task_id` and `run_id`
with explicit empty cells for unused fields. Functional runs also accept
exactly `subject_id` and `task_id`. A subject-only header requires
`preprocessing.tool_options.anat_only: true`. Include all four headers
when adding metadata. Replan after editing the TSV so the saved
[batch digest](hpc-setup.md#review-a-bids-batch-before-planning) matches.

### Check the execution scope

Each functional row selects a participant and one task across **all eligible
sessions and runs on the execution host**, including distinct acquisitions
and directions. Discovery writes one row per pair. A single task selector or
`bold_task_type` can supply a missing task. Keep explicit tasks consistent
with both. Each unit needs a distinct output name. The default
`{subject_id}-{task_id}` gives `sub-synthetic01-exampletask` in this example.
Omit `preprocessing.output.unit_dir_template` for the default. An explicit
empty value is invalid. For a custom name use `{subject_id}` (including
`sub-`), `{task_id}` or `{task_label}` (both bare task labels), ASCII letters,
digits, `.`, `_`, `+` and `-`. Use one directory name without a leading
`-`. Names must remain distinct when compared without regard to case.

Leave `session_id` and `run_id` cells empty. Remove session and acquisition run
[selectors](hpc-setup.md#select-preprocessing-rows) from the project, dataset
and command. Keep `--run-id` on run commands for the workflow ID.
Regenerate older per-run batches and plans under fresh names after checking
that the wider scope is appropriate. To process only a specific session,
prepare a separate, validated input dataset for that selection.

Discovery and the execution-side plan check raw filenames. For BOLD and
T1w, use regular, unlinked `.nii.gz` files. Compress or separate selected
uncompressed BOLD and T1w images before rediscovery. Eligible B0 field
maps can use `.nii` or `.nii.gz`. Resolve duplicate or conflicting labels.
Place BOLD under `func/` and T1w under `anat/` inside the participant
directory or its session directory. For example, use
`sub-001/ses-01/func/sub-001_ses-01_task-study_run-01_bold.nii.gz`
and `sub-001/anat/sub-001_T1w.nii.gz`. Include the session in the filename
exactly when it appears in the path. Use the supported
[BIDS entity order](https://bids-specification.readthedocs.io/en/stable/appendices/entity-table.html)
`sub`, `ses`, `task`, `acq`, `ce`, `rec`, `dir`, `run`, `echo` for BOLD.
Omit `task` and `dir` for T1w.

- The default combined mode requires matching BOLD and participant T1w images.
- For `anat_only: true`, use one row per participant with T1w data. Remove
  task selectors, `bold_task_type` and task values in the batch. The default
  output name becomes `sub-synthetic01`.
- For `bold_only: true`, discovery needs BOLD only. Before the runtime plan
  is built, provide [Recon inputs](https://github.com/pBFSLab/DeepPrep/blob/25.1.0/deepprep/nextflow/deepprep.nf#L2887-L2917)
  under each unit’s `outputs/deepprep_units/<unit>/Recon/<subject_id>/`.
  Include `T1.mgz`, `brainmask.mgz`, `norm.mgz`, `aseg.presurf.mgz`,
  `aseg.mgz` and `aparc+aseg.mgz` in `mri/`, plus both `lh.` and `rh.`
  versions of `pial` and `white` in `surf/` and `cortex.label` and `aparc.annot`
  in `label/`. Each file must be regular, unlinked and nonempty. Arrange
  these separately from raw data sync. The [DeepPrep 25.1.0 BOLD-only picker](https://github.com/pBFSLab/DeepPrep/blob/25.1.0/deepprep/nextflow/bin/bold_get_bold_file_in_bids.py#L43-L54)
  skips Recon participants whose label contains the literal `fsaverage`.

**BOLD-only staging.** The combined `rp run submit` recipe below cannot
stage Recon inputs from scratch. Creating the remote run directory first
blocks its exclusive reservation. To plan a BOLD-only job, follow
[separate staging and submission](hpc-setup.md#separate-staging-and-submission).
After successful staging reserves the remote run, provide Recon on the
execution host before standalone submission. Keep the staged controls
unchanged. Only the selected units' Recon trees may be present under
`outputs/` before the first runtime plan. Additional reconstruction files
inside each selected subject's tree are fine. Prior `WorkDir`, `BOLD`,
other units or old markers require a fresh run. Live execution of this
sequence remains unverified.

Keep selected files stable from runtime planning through aggregation.
The managed runner rechecks image and required Recon file revisions.
For each selected T1w, BOLD and B0 field map image, it also rechecks
the applicable JSON sidecars, including inherited files, and hashes
their bytes. Anatomy-only runs check T1w images and their sidecars.
BOLD-only runs check the required Recon files in place of T1w inputs.
These checks cannot establish which field maps DeepPrep uses, whether
the files are valid or whether the entire dataset matches the workstation.
Review field map associations, metadata and other FreeSurfer files yourself.
If an input changes, preserve the prior run. Check the affected file and
its metadata on the execution host, resolve any conflicts and plan again
with a fresh run ID.

## Sync and verify

**Review shared files before transferring data.** Selected sync and
verification include `dataset_description.json` and the **entire**
`participants.tsv` when present at the dataset root, even for a single
participant. The planner leaves all rows and columns intact. Confirm the
destination is approved for this information. Use regular files without
symbolic or extra hard links.

Plan transfers first. Selected sync includes eligible raw files and
sidecars identified for the batch. A subject directory in the
**Verification only** list is a path check. Sync never copies that
directory recursively in selected mode. Review disabled subtrees and
separate destinations and arrange any omitted inputs separately.

For functional requests the selection includes all supported B0 field
maps for each selected participant across sessions. It checks `.nii` and
`.nii.gz` files directly inside `sub-<label>/[ses-<label>/]fmap/` with
suffixes `epi`, `phase1`, `phase2`, `phasediff`, `fieldmap`, `magnitude`,
`magnitude1` or `magnitude2`. Use matching participant and session labels.
[EPI field maps](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#case-4-multiple-phase-encoded-directions-pepolar)
require `dir`. Nested folders, hidden files and other suffixes such as
`m0scan` are outside this selection. Review field map associations yourself.
Selection checks filenames without interpreting `IntendedFor` or validating
`PhaseEncodingDirection`.

Selected sync and verification include applicable JSON sidecars for
selected BOLD, T1w and field map images. Following the
[BIDS inheritance principle](https://bids-specification.readthedocs.io/en/stable/common-principles.html#the-inheritance-principle),
the planner checks the image directory and each parent through the dataset
root. It includes up to one matching JSON per level with the same suffix
and a subset of the image's entities. Resolve same-level conflicts and
replace linked or nonregular sidecars before retrying. Transfer planning
checks filenames and paths. Runtime review hashes the selected JSON
without interpreting or merging it. The shared `dataset_description.json`
and `participants.tsv` are outside this per-step review.

```bash
rp hpc sync workspace
rp hpc sync project --project "$PROJECT"
rp hpc sync data --project "$PROJECT" --batch "$BATCH" --selected-only
```

Review every rendered source, destination, exclusion, and local plan path. Then repeat the same commands
with explicit execution authorization:

```bash
rp hpc sync workspace --execute
rp hpc sync project --project "$PROJECT" --execute
rp hpc sync data --project "$PROJECT" --batch "$BATCH" --selected-only --execute
```

The non-execute forms may write reported local plan, manifest, or status
files; they do not prove remote reachability or readiness. The `--execute`
forms cross the external rsync/SSH boundary.

Before verification, copy the FreeSurfer license separately to
`FS_LICENSE_REMOTE` and confirm `preprocessing.inputs.remote_fs_license_file`
points there. Verification checks that configured remote path. Keep the
license out of version control.

**SSH-active read-only verification** checks the local batch and inputs
first. If those checks pass, it contacts the configured host to inspect
remote roots and expected files. Have credentials and connectivity ready.
Extra remote runs can enter the job. Check the execution dataset separately
for additional images, inherited metadata and field maps. Path checks alone
cannot establish an identical inventory or validate image contents.

```bash
rp hpc verify data \
  --project "$PROJECT" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK"
```

## Render a SLURM plan

```bash
export CHECK_ID="deepprep-${TASK}-slurm-check"

rp run slurm preprocess bids \
  --project "$PROJECT" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK" \
  --run-id "$CHECK_ID"
```

Inspect `artifacts/runs/$CHECK_ID/submit.sbatch`, the filtered batch, requested resources, and the
generated Snakemake command before submission. Check `tool.scope` in
`run-manifest.yaml`. A workstation plan can use a prepared batch without
local images. In each managed runtime step, inspect `inputs` for selected
image paths, including `fmap` and `sidecars` when present. Use `batch.local_path` to
review the workstation copy. With absolute remote roots, `batch.path` and
the command's `batch_manifest` should name the same file under the remote
run's `inputs/` directory. Regenerate older filtered plans without this
mapping under a fresh run ID.

## Submit and monitor

Plan one explicitly synthetic submission first:

```bash
export RUN_ID="deepprep-${TASK}-synthetic01"

rp run submit preprocess bids \
  --project "$PROJECT" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK" \
  --run-id "$RUN_ID"
```

Inspect the reported local files, transfer commands and submission plan.
Use the same run ID to authorize the reviewed selection. Omit `--discover`
if you used it when planning. For a different selection, changed SSH
destination or an older plan without review records, plan a fresh run ID.

```bash
rp run submit preprocess bids \
  --project "$PROJECT" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK" \
  --run-id "$RUN_ID" \
  --execute
```

Omitting `--subject-id` cannot expand a one-participant batch. To include
more participants, review the configured subject defaults and rediscover
under a fresh batch name with the intended selection. Review the rows,
sync and verify again, then plan with the new batch and a fresh run ID.

Use the platform status command to monitor the recorded controller and child jobs:

```bash
rp hpc status --run-id "$RUN_ID"
```

That form reads recorded local state only. It does not prove scheduler state.
To authorize an immediate SSH connection and one `squeue` query, use:

```bash
rp hpc status --run-id "$RUN_ID" --live
```

Inspect the returned scheduler payload, including `checked` and `ok`. Empty
`squeue` output is `not-found-or-completed`, an ambiguous value that is not
proof of completion or success. This command does not run `sacct` or reconcile
terminal accounting.

For advanced scheduler-native troubleshooting, an operator can inspect the
queue and remote log directly:

```bash
ssh "$HPC_LOGIN_USER@$HPC_LOGIN_HOST" "squeue -u $HPC_LOGIN_USER"
ssh "$HPC_LOGIN_USER@$HPC_LOGIN_HOST" \
  "tail -n 200 $RP_REMOTE_ARTIFACTS_ROOT/runs/$RUN_ID/logs/slurm.err"
```

Those direct SSH commands are optional advanced operator examples requiring
site review; they are not automatic `rp` behavior. If the job disappears from
`squeue`, use the site's accounting interface separately (for example,
`sacct` where available) before interpreting a terminal result.

## Retrieve outputs

After independently establishing terminal scheduler success, review and
authorize retrieval:

```bash
rp hpc pull --run-id "$RUN_ID" --execute
```

For a focused retrieval, add a relative `--subpath` under the run output directory. Pulled files land
under `artifacts/runs/$RUN_ID/hpc/pulled/`; publishing into a canonical derivative remains a separate,
explicit step.

Omit `--execute` to print an advisory plan before authorizing retrieval. Execution uses
private staging and publishes to a fresh destination after transfer and
local file checks. The default `hpc/pulled` tree is single-use even for a
focused pull. For another retrieval, choose a fresh private
`--destination` outside the run and any earlier pull tree. Confirm the
remote outputs independently and inspect the retrieved files before
publishing derivatives. See [pull recovery](hpc-troubleshooting.md#pull-outputs)
for interruptions and destination conflicts.

Keep the [workspace reservation](hpc-troubleshooting.md#remote-workspace-reservation)
until scheduler state and outputs are resolved, all readers have finished
and you have ruled out further submission for this run.
