# Run First-Level FEAT on SLURM

> **Alpha support — Experimental or external-runtime.** Discovery, FSF
> rendering, runtime planning, and dry-run safety are tested. Execution requires
> user BOLD, EV, and confound inputs plus FSL or a configured container and
> site. It has not been validated against a live cluster for this release
> candidate.

This guide covers the reusable BIDS first-level FSL FEAT workflow on a generic SLURM cluster. It
keeps local data paths in project configuration, remote paths in local target configuration, and run
outputs under `artifacts/runs/<run-id>/`.

## Prerequisites and environment

- The project has `config/analysis.yaml` and a first-level model under `config/analysis/models/`.
- The intended BOLD derivative, events and confounds are available locally and remotely.
- The selected SLURM target can run the configured FSL backend.

Use synthetic labels while validating the workflow:

```bash
export PROJECT="<project>"
export MODEL="task_glm"
export BATCH="synthetic-first-level"
export TASK="exampletask"
export SUBJECT="synthetic01"
export HPC_LOGIN_USER="<cluster-user>"
export HPC_LOGIN_HOST="<login-host>"

export LOCAL_BIDS_ROOT="/path/to/synthetic-bids"
export LOCAL_DERIV_ROOT="/path/to/synthetic-bids/derivatives/fmripost_aroma"
export LOCAL_EVENTS_ROOT="/path/to/synthetic-bids/derivatives/events"

export REMOTE_BIDS_ROOT="<remote-bids-root>"
export REMOTE_DERIV_ROOT="<remote-derivative-root>"
export REMOTE_EVENTS_ROOT="<remote-events-root>"
export RP_REMOTE_WORKSPACE_ROOT="<remote-workspace-root>"
export RP_REMOTE_ARTIFACTS_ROOT="<remote-artifacts-root>"
export RP_REMOTE_CONTAINER_ROOT="<remote-container-root>"
```

Configure and activate a local target if needed:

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

`rp hpc setup` writes ignored local defaults and an SSH-profile template. It
makes no network call and proves neither credentials nor host, scheduler,
runtime, storage, or data readiness. The default provider-neutral `generic`
template assumes no provider, authentication method, module stack, scratch path, container
runtime, account, partition, or software version. Alliance SSH support remains
an optional `--template alliance` integration requiring site review, not
live-provider validation.

`rp hpc validate` writes nothing and contacts nothing. It validates local
target/profile structure, project overrides, remote-root syntax, placeholders,
and the required `atomic_no_replace` declaration. That policy is declared, not
remotely verified. Keep real hosts, users, optional identity paths, accounts,
partitions, module names, and container/cache roots in `secrets/hpc/`.

`rp hpc init` remains only a legacy, backward-compatible Alliance-oriented
local-default helper.

## Scaffold or inspect the project

For an fMRIPost-AROMA-backed input derivative:

```bash
rp project init bids-analysis \
  --project "$PROJECT" \
  --tool feat \
  --template fmripost-aroma-first-level \
  --study-root "$LOCAL_BIDS_ROOT" \
  --derivative-root "$LOCAL_DERIV_ROOT" \
  --events-root "$LOCAL_EVENTS_ROOT" \
  --confounds-root "$LOCAL_EVENTS_ROOT" \
  --remote-study-root "$REMOTE_BIDS_ROOT" \
  --remote-derivative-root "$REMOTE_DERIV_ROOT" \
  --remote-events-root "$REMOTE_EVENTS_ROOT" \
  --remote-confounds-root "$REMOTE_EVENTS_ROOT" \
  --task-id "$TASK"
```

The AROMA template requires `desc-nonaggrDenoised` BOLD files. For older
projects, remove preproc and wildcard fallback patterns from
`analysis.inputs.bold.patterns` in `config/analysis.yaml` before discovery.
[Choose one image and compatible auxiliary files per run](../analysis-workflows.md#choose-one-input-per-run).

This example keeps events and required confounds together. For separate
locations, change both `--confounds-root` and `--remote-confounds-root`.
When moving an input later, supply its new remote path again. Check that
each [external input](../analysis-workflows.md#external-analysis-input-roots)
has one root and that its patterns start with `{input_root}/`.

Use `--template deepprep-t1w-first-level` when the configured BOLD input is a DeepPrep T1w-space
derivative. Preview [first-level design settings](../analysis-workflows.md#design-configure)
with `rp analysis design configure first-level` and `--dry-run` before
saving. Check any TR override across all runs. Only use `--slice-timing on`
for a regular ascending acquisition that still needs correction.

After the overlay exists, repeat offline validation with its target override:

```bash
rp hpc validate --target target-a --project "$PROJECT"
```

## Validate and discover

```bash
rp config validate --project "$PROJECT"
rp analysis model validate "$MODEL" --project "$PROJECT"

rp batch discover analysis bids \
  --project "$PROJECT" \
  --stage first_level \
  --batch "$BATCH" \
  --task-id "$TASK"
```

Review the selected manifest before planning or syncing data. Discovery can
fill the starter header and reuse an identical table. If the rows or columns
differ, choose a fresh `BATCH` and use it for all subsequent steps. Discovery
checks BOLD images. Use the local preflight below to check timing files
and confounds for the selected runs. Command-line selectors override
first-level stage defaults and then dataset defaults for each field. Use
`--run-id 01` for a BIDS run during discovery or verification. On `rp run`
commands, select it with `--row-run-id 01` and reserve `--run-id` for the
workflow run name. Use `--session-id` for discovery and verification. For
run commands, configure `analysis.stages.first_level.session_id` or use a
session-specific batch and check the defaults. Keep the same selectors
through planning and submission. In YAML, use exact tool and model names
and quote padded labels such as `"01"`. Omit an optional override or set
it to `null` to inherit the default. Remove blank labels and empty lists.
Use `task_id` consistently and check older `task` or `task_label` settings
at the same level for conflicts.

## Run a local preflight

Render the run plan and FSFs without submitting:

```bash
export PLAN_RUN_ID="feat-preflight"

rp run plan analysis bids \
  --project "$PROJECT" \
  --stage first_level \
  --model "$MODEL" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK" \
  --output-desc modelA \
  --run-id "$PLAN_RUN_ID"

python pipelines/analysis-bids/scripts/run_bids_analysis.py \
  --run-manifest "artifacts/runs/$PLAN_RUN_ID/run-manifest.yaml" \
  --plan-only
```

Check [event timing and confound rows](../analysis-workflows.md#event-timing-and-confound-rows)
against the retained volumes in each run. Use a new run ID if a target
`.feat` already exists, including an empty or apparently complete directory.
Keep `overwrite.results: false`. The optional `overwrite.design: true`
allows a changed `.fsf` only. Review the
[minimum planned outputs](../analysis-workflows.md#bids-first-level-feat)
and check the actual images and logs separately.

For newly rendered designs, the planner runs `feat_model` in a temporary
directory if available on the planning host. It supplies the design and
the path to any confound matrix. The generated `.mat` must contain finite
values, one row per retained volume and one column per original EV,
active temporal derivative and supplied confound column.

Each step's `preflight` records the result or a skip if the host lacks
the tool. The planner waits for all checks before writing the FSFs and
runtime plan. These checks cannot verify the cluster environment, later
motion regressors, model fit or contrast estimability.

The run manifest records the SHA-256 digest of the selected TSV. If
the batch changes, or an older plan lacks `batch.source_sha256`, review
the rows and create a new plan with a fresh workflow run ID.

Inspect the filtered batch and a representative synthetic FSF:

```bash
cat "artifacts/runs/$PLAN_RUN_ID/inputs/$BATCH-filtered.tsv"

FSF="artifacts/runs/$PLAN_RUN_ID/outputs/fsf/sub-synthetic01/ses-01/sub-synthetic01_ses-01_task-exampletask_run-01_desc-modelA.fsf"
grep -n 'fmri(tr)\|fmri(npts)\|evs_real\|evtitle\|shape\|convolve\|custom\|deriv_yn\|con_orig\|con_real' "$FSF"
```

Compare each step in `artifacts/runs/$PLAN_RUN_ID/outputs/fsl-feat-plan.json`
with the intended image, confounds and timing files. The scaffold's `task_glm`
model needs a file for each of `condition_a`, `condition_b` and `button_press`.
Compare `timing.tr_seconds` and `timing.nvols` with the FSF values and
review [BOLD timing and volume count](../analysis-workflows.md#bold-timing-and-volume-count),
especially any override. Check EV ordering, empty-EV policy and registration
settings before syncing. Compare `con_orig` weights with the
[model](../analysis-workflows.md#model-authoring) in EV order. In
`con_real`, expect an extra zero after each EV with `deriv_yn` set to 1.
An empty EV keeps its original position and adds no derivative column.
Review each step's `empty_evs` and `affected_contrasts` for weights on
absent conditions.

Make the same BOLD JSON files listed in `timing.metadata` available under
the corresponding dataset roots on the cluster. Stage them separately
when needed. Selected input verification does not check these sidecars.
Runtime planning reads the files present on the execution host. Look
for extra matching JSON files there too. They can change the inherited
TR or make the selection ambiguous.

## Sync and verify remote inputs

Use `--workflow analysis` to identify a custom FEAT batch in a project
that also runs preprocessing. Sync and verification use the configured
default stage and model. Overrides from a separate run command do not
carry over. Selected sync applies the configured stage and dataset selectors
to the named batch. The flags on verification below have no effect on the
preceding sync. To transfer a smaller selection, discover a separate batch
and set `BATCH` to its name. Check the configured selectors first. Sync
fails if the smaller batch omits any required alternative, such as a
subject in a configured list.

Review the workflow and file list. Selected sync includes only enabled
files under the derivative root with the same relative path at the
destination. Review **Verification only** paths and stage external timing
and confound files separately. Configure each input root's `remote_root`
for its cluster location. An explicit destination also applies to a
local root inside the workspace.

Only after offline validation, the following **SSH-active** readiness check
immediately loads the configured profile and contacts its host. It may prompt
for host-key acceptance, authentication, or MFA, and has only mocked repository
evidence:

```bash
rp hpc doctor --project "$PROJECT"
```

```bash
rp hpc sync workspace
rp hpc sync project --project "$PROJECT"
rp hpc sync data --project "$PROJECT" --workflow analysis --batch "$BATCH" --selected-only
```

Review every rendered source, destination, exclusion, and local plan path. Then repeat the same commands
with explicit execution authorization:

```bash
rp hpc sync workspace --execute
rp hpc sync project --project "$PROJECT" --execute
rp hpc sync data --project "$PROJECT" --workflow analysis --batch "$BATCH" --selected-only --execute
```

The non-execute forms may write reported local plans, manifests, or status
files. They do not validate credentials or remote infrastructure. The
`--execute` forms cross the external rsync/SSH boundary.

**SSH-active read-only verification** validates the selected local batch
and inputs before connecting to check remote paths. It requires credentials,
connectivity and the external site. It modifies no remote data.

```bash
rp hpc verify data \
  --workflow analysis \
  --project "$PROJECT" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK"
```

Check that verification reports every expected path. Confirm file contents
separately before submitting.

## Render a SLURM bundle

```bash
export CHECK_ID="feat-slurm-check"

rp run slurm analysis bids \
  --project "$PROJECT" \
  --stage first_level \
  --model "$MODEL" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK" \
  --output-desc modelA \
  --run-id "$CHECK_ID"

rp hpc stage --run-id "$CHECK_ID"
```

Inspect `artifacts/runs/$CHECK_ID/submit.sbatch` and the staged filtered batch. Target-provided account,
partition, QoS, constraint, and node directives should appear only when configured. Sites that reject
per-job memory directives can set `compute.slurm.omit_mem_directive: true` in the relevant project or
local target configuration.

For a filtered SLURM plan, compare the TSV at `batch.local_path` with the
copy under the local run's `hpc/stage/inputs/` directory. Use absolute
remote roots for execution and check that `batch.path` and the command's
`batch_manifest` both name the file under the remote run's `inputs/`.
Keep `$CHECK_ID` for inspection only. Its separate `rp hpc stage` files
prevent using that ID for `run submit`.

## Submit and monitor

```bash
export RUN_ID="feat-${TASK}-synthetic01"

rp run submit analysis bids \
  --project "$PROJECT" \
  --stage first_level \
  --model "$MODEL" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK" \
  --output-desc modelA \
  --run-id "$RUN_ID"
```

Inspect the reported local files, transfer commands and submission plan.
Use the same run ID to authorize the reviewed selection. Omit `--discover`
if you used it when planning. For a different selection, changed SSH
destination or an older plan without review records, plan a fresh run ID.

```bash
rp run submit analysis bids \
  --project "$PROJECT" \
  --stage first_level \
  --model "$MODEL" \
  --batch "$BATCH" \
  --subject-id "$SUBJECT" \
  --task-id "$TASK" \
  --output-desc modelA \
  --run-id "$RUN_ID" \
  --execute
```

After explicit submission, use the platform status command to monitor the
recorded local state without invoking a subprocess:

```bash
rp hpc status --run-id "$RUN_ID"
```

That result does not prove scheduler state. To authorize an immediate SSH
connection and one `squeue` query, use:

```bash
rp hpc status --run-id "$RUN_ID" --live
```

Inspect the returned scheduler payload, including `checked` and `ok`. Empty
`squeue` output is reported as `not-found-or-completed`; it is ambiguous, not
proof of completion or success. The command does not run `sacct` or reconcile
terminal accounting.

For advanced scheduler-native troubleshooting, an operator can inspect the
queue and remote log directly:

```bash
ssh "$HPC_LOGIN_USER@$HPC_LOGIN_HOST" "squeue -j <job-id>"
ssh "$HPC_LOGIN_USER@$HPC_LOGIN_HOST" \
  "tail -n 200 $RP_REMOTE_ARTIFACTS_ROOT/runs/$RUN_ID/logs/slurm.err"
```

The expected order is the analysis planner, optional container preparation, and
one first-level unit per selected BIDS run. Advanced operators can use `squeue`
and a separately invoked site accounting command such as `sacct` for
scheduler-native child-job checks when needed. These direct SSH commands are
optional operator examples requiring site review; `rp hpc status --live` does
not run `sacct` automatically.

## Retrieve outputs

After independently establishing terminal scheduler success, review and
authorize retrieval:

```bash
rp hpc pull --run-id "$RUN_ID" --execute
```

Pulled outputs land under `artifacts/runs/$RUN_ID/hpc/pulled/outputs/`. Publishing them into a
canonical derivative remains a separate, explicit action.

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
