# HPC Troubleshooting

> **Alpha support — Experimental or external-runtime.** These checks require a
> user-configured SSH target, scheduler, remote runtime, and data. No live
> cluster troubleshooting path was validated for this release candidate. Start
> with local recorded state from `rp hpc status --run-id <run-id>`. Use
> `--live` only when you intend to contact the configured host. Direct `ssh`,
> `squeue`, and `sacct` examples below are advanced operator diagnostics, not
> commands that `rp` runs automatically.

This page collects common checks for `rp hpc` and SLURM-backed runs.

## Remote Data Verification Fails

**SSH-active command:** `rp hpc verify data` immediately connects to the
configured host and checks configured remote roots and expected files. It is
remotely read-only, but it requires credentials, host reachability, and any
host-key or MFA interaction. Repository coverage mocks this boundary; it is
not live-cluster evidence.

Run:

```bash
rp hpc verify data \
  --project <project> \
  --batch <batch> \
  --subject-id 001 \
  --profile <profile> \
  --role login
```

If remote roots are missing, sync data:

```bash
rp hpc sync data \
  --project <project> \
  --profile <profile> \
  --role login \
  --execute
```

If a broad sync drops with `rsync: Broken pipe`, preserve its logs and inspect
both endpoints before deciding whether to retry. A repeated merge-oriented
rsync may skip matching files and continue copying, but it is not a
transaction, an integrity receipt, or guaranteed interrupted-transfer
recovery. If only one configured root is missing, review a targeted transfer
plan for that root before authorizing it.

## Recorded State Versus Live Scheduler State

For a run with a manifest, read the recorded status and local submission
evidence without contacting the cluster. For notebook jobs, use your
site's scheduler tools to check status or request cancellation.

```bash
rp hpc status --run-id <run-id>
```

Add `--live` to check one recorded allocation over SSH with `squeue`.

```bash
rp hpc status --run-id <run-id> --live
```

Inspect `checked` and `ok` in the scheduler payload. A plan without a job ID
skips the query. For a submitted job, keep the original run, script, stage
plan, submission records and SSH settings together. Eligible legacy jobs
without receipts carry a warning. When staging or submission records
require a missing receipt, live status and cancellation can stop before
SSH or a status update. The command expects a single job ID stored as
decimal text. Reconcile any legacy or unresolved record with the scheduler
and verify the target independently. Preserve the original files and
never patch a receipt to enable a query.

Only one matching allocation row with a recognized SLURM state is supported.
Check arrays, job steps, unexpected banners, diagnostics and unsupported
states with your site operator. Empty successful output gives
`not-found-or-completed`. This is intentionally ambiguous and is not evidence of
successful completion. Live status does not run `sacct` or reconcile terminal
accounting. Elapsed time is for display only. A clock difference can give
`INVALID`.

## Job Is Pending

Check the queue:

```bash
ssh <user>@<login-host> "squeue -j <job-id>"
```

`ST=PD` with `(Priority)` means the scheduler is waiting for priority or resources. This is not a
run failure.

## Job Is Running

Check the controller log:

```bash
ssh <user>@<login-host> \
  "tail -n 200 <configured-remote-artifacts-root>/runs/<run-id>/logs/slurm.err"
```

For `analysis bids` FEAT runs, the controller usually submits child jobs. The controller log prints
their job ids and log paths.

## Snakemake Child Logs

A child job log path looks like:

```text
<remote-run-root>/work/.snakemake/slurm_logs/rule_<rule>/<unit-id>/<job-id>.log
```

For example:

```bash
ssh <user>@<login-host> \
  "tail -n 200 <configured-remote-artifacts-root>/runs/<run-id>/work/.snakemake/slurm_logs/rule_bids_analysis_unit/<unit-id>/<job-id>.log"
```

If the file is not present yet, the child job may still be pending.

## Check Final State

An advanced operator can separately run the site's accounting command after a
job disappears from `squeue`. For a SLURM site with `sacct`, for example:

```bash
ssh <user>@<login-host> \
  "sacct -j <job-id> --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS"
```

Successful jobs should show:

```text
COMPLETED 0:0
```

This is a manual operator check. The current `rp hpc status --live` command
does not run `sacct`, and scheduler availability and retention policy are
site-specific. This is a separate advanced operator command.

## Request Cancellation

`rp hpc cancel` records a local `cancel-requested` state and, when enough
metadata exists, renders a possible `scancel` command. It has no `--execute`
option, invokes no SSH or scheduler process, and does not cancel or confirm
cancellation of a remote job:

```bash
rp hpc cancel --run-id <run-id>
```

The local update requires an eligible SLURM run and exclusive access
through the run's claim. Keep all clients on the same run storage.
If the claim or records change, preserve the files and check the run
before any further action. An advanced operator
must separately apply and verify any site-approved scheduler action. The
command does not run `scancel`; local `cancel-requested` state is not proof of
remote cancellation.

## Remote run directory or transfer failure

If staging fails, preserve the local plan, status and reported remote
path. Interrupted separate staging can leave `staging` status or a
`.<run-id>.claim` directory beside the run. Check for an active writer
and keep the claim and `hpc/transfer.json` if present. Standalone
submission requires both `staged` status and the matching receipt.
Compare the run ID, SSH target, remote manifest if present and
scheduler history. Ask the site operator to confirm ownership if needed.
If submission reports older generated commands and says the request
stopped before submission, that request never reached the scheduler.
This says nothing about earlier attempts. Check previous activity and
replan with a new ID. Keep any outstanding submission intent for reconciliation.
An existing directory may belong to another client. A lost SSH reply
can leave a directory behind even if no files were transferred.

Do not delete or adopt the directory or repeat staging in place. Once
you know whether a job or partial transfer exists, use a fresh ID for
any new attempt. If a shared transfer overlaps the run, move the
configured artifacts root outside that transfer's destination and
review a new plan before execution.

## Remote workspace reservation

A visible workspace reservation stops staging before it creates the remote
run directory. A concurrent reservation can still win after that check.
A generated stage with a configured workspace claims
`<remote-workspace>/.rp-workspace-in-use` before shared transfers. A
`run-<sha256>` child identifies the run by the SHA-256 of its absolute remote
run path. Submission checks that reservation. Workspace, project and data
sync use a unique `sync-<id>` child and remove their reservation on success.
A lost reply or interrupted command can leave a reservation even if transfer
never started. The parent can remain empty if the command stopped between
directory operations.

When a reservation blocks a command, identify its owner against the reviewed
remote paths and transfer or scheduler records. Check for active transfers
and readers, including queued jobs and child jobs. Keep a run's reservation
until you have resolved scheduler state, inspected the transfer and outputs,
confirmed all readers have finished and ruled out further submission for that
run. For an interrupted sync, verify that its writer is gone and reconcile any
partial transfer. Ask the site operator if you cannot establish ownership.

After those checks, remove the exact empty owner directory with `rmdir`,
then remove the empty reservation parent with `rmdir`. If either removal
fails or the entry differs from the reviewed record, stop and inspect it
again. Leave run directories, local claims and submission records intact.
Review a fresh run ID if another run is needed. Dedicated workspaces allow
parallel runs. Coordinate shared external datasets, notebooks and access
through other clients with their operators.

## Uncertain SLURM submission

Stop and reconcile the run if submission exits nonzero, even if it prints
a valid job ID. Do the same if the job ID is missing or ambiguous.
A lost SSH reply, a login banner mixed with the job ID or conflicting output can leave
`submit-uncertain` even when SLURM accepted the job. After an interruption,
a submitted notebook can still show `planned` locally and a project run
can still show `staged`. Keep the plan, status, terminal output and remote
directory. Do not repeat the
submission or reset the status.

Preserve the hidden `.<run-id>.job` directory beside the local run and
`.submission-attempt` inside its remote run directory. A generated stage
submission creates the remote marker before calling `sbatch`. Its presence
records an attempted handoff, and another generated submission to that
directory stops before dispatch. Leave the [workspace
reservation](#remote-workspace-reservation) in place during reconciliation.
For a notebook, look under `notebook-runs/<project>/` in the local
artifacts root and keep the script, status and `notebook-plan.json`.
If the script, local notebook, profile or settings changed, check the
existing run and choose a fresh ID for a new plan.
`intent.json` identifies the intended command and target. It cannot
establish whether the scheduler received the command. If present,
`acknowledgement.json` gives the job ID and any returned cluster. A
nonzero exit can follow a valid acknowledgement if local checks or
status writing failed. Save any job details printed in that case.
An incomplete or missing record does not rule out a job.

Compare the run ID, job name, owner, cluster, working directory and
submission time with the site's queue and accounting records. Use site
tools to check the acknowledged cluster directly. For project runs, live status
and the proposed cancellation command select the recorded cluster with
`-M` when present. If the evidence is incomplete,
ask the site operator to check for a job before planning another attempt.
A job ID alone does not establish completion.

## Missing Run-Local Filtered Batch

Symptom:

```text
FileNotFoundError: .../artifacts/runs/<run-id>/inputs/<batch>-filtered.tsv
```

A batch filtered by subject, session, task or run may be missing if
staging failed or the job used the wrong path. Compare `batch.local_path`
with the local file. Check that `batch.path` and the job's `batch_manifest`
point to the TSV in the remote run's `inputs/` directory.

First create a matching local `rp run slurm` plan under a separate
`<inspection-id>`. Repeat the project, workflow and batch. Match the
original manifest's effective `batch.filters`, including project and stage
defaults. For session selection, use the original configuration. Run
commands have no `--session-id` flag. Use `--row-run-id` for the acquisition
and `--run-id` for the separate inspection ID. Plan with the same profile
and role as the command below so it writes a local stage plan and changes
the status to `stage-prepared`. A different profile only displays commands.

```bash
rp hpc stage \
  --run-id <inspection-id> \
  --profile <profile> \
  --role login

find "artifacts/runs/<inspection-id>/hpc/stage" -maxdepth 3 -type f
```

Look for the filtered file at this path.

```text
artifacts/runs/<inspection-id>/hpc/stage/inputs/<batch>-filtered.tsv
```

If the file is missing, reconcile the failed run first. Fix staging
locally, then plan a fresh submission with a different ID.

## Container Prep Takes A Long Time

For FEAT runs with Apptainer, the first run may spend time in `bids_analysis_container_prep` while
building or reusing the FSL image. This is normal on shared filesystems. Later runs should reuse the
same `.sif`.

If preparation fails, preserve logs, paths, temporary files and any old
locks. A new pull or jar download uses a private directory beside its
destination and a hard link to publish the completed file. An empty file,
directory, symbolic link or competing publication at the destination stops
preparation. Check for another active job and inspect the file with your
site operator. Verify the intended version and checksum before reuse or
choose a fresh cache path. Leave other jobs' files and locks alone.
Check [cache requirements](hpc-setup.md#container-cache-requirements)
if Python or hard linking fails.

If container preparation fails with a registry timeout from a compute node,
an operator may pre-stage a reviewed `.sif` from a site-approved host and set
`container.image` to a path beneath the configured remote container root with
`container.pull_mode: never`. When using `rp hpc container prepare` for
the Nextflow jar, retain the matching registry URI in `container.source_image`
or supply `--source-image` even if the image already exists. Adding
`--execute` runs preparation remotely. Repository tests do not validate
that operation on a live site.

If DeepPrep reports a missing Nextflow jar, check that the same profile
and site variables select the same files on both hosts. Verify that
`<host_home>/framework/<version>/<jar_name>` is a nonempty regular
file without a symbolic link. The shared image, shared jar and job-local
jar must resolve to three different files, including through symbolic or
hard links.
With `nextflow.enabled: true`,
[pre-stage the image and jar](run-deepprep-on-slurm.md) from an approved
host with registry access and `curl` or `wget`. The job stages the jar
under its own `WorkDir/nextflow` before DeepPrep starts. Leave
`nextflow.container_home` and `NXF_HOME` at `/output/WorkDir/nextflow`.

If DeepPrep reaches `bold_get_bold_file_in_bids` and reports missing `sub-*` outputs, check the
selected raw BIDS inputs rather than the container. DeepPrep intersects matching BOLD runs with raw
T1w subjects during combined anatomical plus BOLD preprocessing, so selected data sync and verify
must include the subject's T1w files as well as the task BOLD files.

## Pull Outputs

Only after independently checking terminal scheduler state should an operator
review a retrieval plan and authorize it:

```bash
rp hpc pull \
  --run-id <run-id> \
  --profile <profile> \
  --role login \
  --execute
```

Pulled files land under:

```text
artifacts/runs/<run-id>/hpc/pulled/
```

Use the plan printed without `--execute` to review the remote source and
final destination. The CLI uses merge-oriented `rsync -az` only in private
staging. For a legacy source beginning with `~/`, keep the saved manifest
intact. Confirm the absolute remote path and run identity with the site,
then use a site-approved transfer to a fresh directory for that run.
Configure an absolute remote run root for future runs.

Before rsync the CLI tests that it can move a directory to a free name and
that a collision preserves both directories. If that check fails, no
transfer starts. Restore native support or choose a writable local
`--destination`. After rsync exits successfully, the CLI checks for at least one
nonempty regular file and publishes the tree with a local no-replace rename.
This requires native support on macOS or Linux and the destination filesystem. Symlinks and special files cause the pull to fail. The pull
does not prove that the scheduler job succeeded or give a digest receipt.
Treat a remote tree that is still changing as unsuitable for retrieval.
Review the resulting files before publishing any canonical data or
derivatives.

The default `hpc/pulled` tree can be used once, including for a focused pull
to a nested subpath. Use `--destination` for later pulls. Choose a fresh path
outside the run and all earlier pull trees. Use a trusted, stable local
parent directory. Each publication leaves an empty sibling directory
`.<destination-name>.rp-pull` to protect against later nested pulls. Keep
it beside the tree. For default pulls this is `.pulled.rp-pull`. Older or
moved exports may lack this protection. An interruption after reservation
can leave that marker without a published result. Inspect the destination
and preserve the marker while reconciling any uncertain publication.

All writers must respect the claim throughout the pull, including cleanup.
A definite refusal before publication can release the current attempt's
empty marker when ownership is clear. Once support is restored, retry the
same plan only if the source is still stable and the destination, claim and
marker are all absent. A successful probe cannot guarantee later publication.
On network or unidentified storage a rename error can leave the outcome
uncertain. Keep any marker, check both paths with the storage operator and
use a fresh destination after reconciliation. Never remove another client's
reservation.

After interruption also inspect the parent for `.<destination-name>.claim` and
temporary `.rp-pull-*` directories. Preserve the incomplete material and
verify that no transfer is active before recovering it. Choose a fresh
destination after resolving the remote source, and start a new pull instead
of treating the partial staging tree as an interrupted-transfer recovery
mechanism.
