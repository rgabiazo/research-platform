# research-hpc

> **Alpha status — plan-first and provider-neutral.** Local configuration,
> offline validation, target inspection, command rendering, and non-execute
> planning are **Plan/validation only**. SSH-active checks, transfers,
> submission, live status, and retrieval are **Experimental or
> external-runtime** and have not been accepted against a live provider.

`research-hpc` owns reusable target/profile, SSH, rsync, SLURM, and remote
lifecycle mechanics. It does not establish credentials, provider readiness,
scientific validity, or a complete remote transaction merely by rendering a
command.

## Ownership and boundaries

This package owns:

- provider-neutral local target and SSH-profile configuration;
- offline target/profile validation and local inspection;
- SSH, rsync, and SLURM command construction;
- local planning for synchronization, staging, submission, status,
  cancellation requests, and retrieval;
- claims, receipts, quarantine, recovery, and no-overwrite publication
  mechanics where implemented;
- reusable remote-safety primitives where explicitly implemented.

It does not own:

- private credentials, accounts, partitions, hosts, or provider policy;
- scientific workflow meaning, BIDS or neuroimaging semantics, or project
  configuration;
- proof that a remote path, scheduler, runtime, dataset, or tool is ready;
- universal compatibility with arbitrary clusters;
- a complete, live-validated remote lifecycle or end-to-end receipt contract.

The top-level `rp hpc` surface is the guided workspace interface.
`research-hpc` exposes lower-level package commands for advanced inspection and
explicitly authorized operations.

For repository developers, Core supplies the source check to HPC's internal
`workspace.transfer_sync_entries` operation through the integer callback of
`workspace.run_sync`. Each rendered action supplies `mkdir_command`,
`rsync_command` and `destination_path`. HPC coordinates the reservation,
transfer ordering and exact child results. After mkdir handling, it calls the
source check on the complete guarded action and rechecks any selected filters
before each rsync. The source check is a Core no-op for ordinary entries. The
transfer operation returns the first failure record or `None` on success. Core owns source selection,
source identity, temporary Git filters and transfer diagnostics.

The host and profile rsync builders consider `exclude_file` first, then
`exclude_files` in list order, keeping the first occurrence of each rendered
path. Every supplied file must be readable, regular and free of links and NUL
bytes. A missing or invalid file stops the transfer, including a preview.
An empty or comment-only file is valid and supplies no exclusion rules.
Use repeated `--exclude-file` options to specify several files in order with
`research-hpc rsync`. These profile commands have no implicit exclusion file.
Reviewed sync, stage and pull operations check the selected paths and their
content before remote contact and again before the relevant rsync invocation.
Keep filter files and their parent directories stable during a transfer,
because rsync itself opens the files by name after the local check.

## Staging a remote run

Use `rp hpc stage` for project plans created with `rp run slurm`. Plans
prepared by `rp run submit` stay on that route. `research-hpc stage`
accepts a standalone run with these files in one real directory named for
its run ID.

- `run-manifest.yaml` declares `run_id`, `execution.mode: slurm`,
  `execution.command` as a list, `slurm.script_path` pointing to this
  run's `submit.sbatch`, and `hpc.remote_run_root` plus an SSH host or
  profile. Use workspace-relative or absolute paths to declare run inputs.
- `status.yaml` names the same `run_id` in `planned` state without a job.
- Include `submit.sbatch` and only the run files declared by command
  arguments, including nested files. Keep all these paths free of links.

```bash
research-hpc stage --workspace-root "$WORKSPACE" --run-root "$RUN_ROOT"
research-hpc submit --run-root "$RUN_ROOT"
```

These commands preview the operations. Add `--execute` separately to
authorize each step. A matching stage preview prepares
the local file list under `hpc/` and marks the run `stage-prepared`.
An alternate profile preview is read-only. Stage execution requires the
original files, connection, commands and applicable exclusions. The run
transfer explicitly lists each payload file without applying global
exclusions. Only a successful transfer of every planned step creates
`hpc/transfer.json` and marks the run `staged`.

Before submitting, confirm the job has not already been submitted.
`research-hpc submit --execute` requires both `staged` status and the exact
transfer receipt for the same run. It checks the local plan, run-local
files and scripts, and the generated command. It does not reread the
original table or an unfiltered batch TSV outside the run directory.
Either separate staging route can supply the receipt. Older status-only
runs and plans without `submission_record` in `hpc/stage-plan.yaml` require
reconciliation and a fresh run ID. This applies to local previews and
transferred runs with a destination and receipt. These checks assume
trusted local files and cooperative writers. They cannot authenticate
forged records or guarantee atomic changes across machines.

A stage preview creates no remote directories. For execution, use
canonical absolute POSIX paths below `/` for the remote run and any
configured workspace and artifacts roots. Use letters, digits and
`/._-+@`. Shared transfer targets must be disjoint from the run.
When configured, `execution.log_dir`, `work_dir` and `output_dir`, and
the parent directories of `slurm.jobspec.log_out` and `log_err`, must
use canonical absolute paths at or below the remote run directory.
SLURM filenames such as `slurm-%j.out` are supported. Directory checks
compare path components and cannot resolve remote aliases, mounts or
symbolic links.

The generated SSH command creates parent directories, uses plain
`mkdir` to reserve the final run directory, then prepares the remaining
directories. Transfers start only after this command succeeds. A
separate `research-hpc submit` after successful staging uses the
existing directory. Confirm the staged run and scheduler state first.

For a configured remote workspace, an existing reservation stops preparation
before the remote run directory is created. Two concurrent attempts can
both create directories, but only one can reserve the workspace.
If the stage has a configured remote workspace, it claims that workspace's
`.rp-workspace-in-use/run-<sha256>` before shared transfers. The suffix
is the SHA-256 of the absolute remote run path. Generated submission checks
the matching reservation. The `rp hpc sync workspace`, `rp hpc sync project`
and `rp hpc sync data` execute forms reserve that same parent directory
for the duration of a successful sync. Keep the run reservation until all
scheduler and transfer activity is resolved, the outputs are checked and
all readers finish. Once no further submission is planned,
[release the reservation](../../docs/how-to/hpc-troubleshooting.md#remote-workspace-reservation).
Use disjoint workspaces for parallel runs and coordinate changes to shared
external roots, notebook jobs and other clients separately.

Declare each shared transfer with `kind: file` or `kind: directory`.
Planning can render commands before the source exists. Before SSH and
again before each shared push, staging checks that the resolved source
still names a regular file or directory of the declared kind. Each push
also checks its reviewed exclusions. Single-file pushes disable recursion,
links, devices and special files. Replan older runs with a fresh ID if
their shared file commands lack these options.

Staging does not inventory every file in a shared directory. It checks
the reported arguments and exit code after each local SSH or rsync
process. A missing or mismatched command stops further transfers.
These checks cannot verify remote files or the machine behind an SSH alias.

If staging is interrupted, `staging` status or a sibling `.<run-id>.claim`
directory may remain. Check for an active writer. Preserve the claim,
status, stage plan and `hpc/transfer.json` if present. The receipt alone
cannot authorize submission.
Inspect the destination and scheduler records even after a lost reply.
Never adopt, delete or retry a failed directory in place. Regenerate
older stage plans with a fresh run ID after reconciling prior work.
Standalone submission checks saved commands before preview and execution.
This includes the workspace check before run creation.

Python callers must pass `execute_stage_plan` a trusted, unmodified
report generated by the current `build_stage_plan`. Use the `report`
field of the result. The helper executes the supplied command arguments.
Its destination checks do not authenticate a report or validate arbitrary
replacement commands. Regenerate stale plans from trusted inputs.

## SLURM acknowledgement

Generated submission plans use `sbatch --parsable submit.sbatch`.
The command for a staged run first reserves `.submission-attempt` inside its
remote run directory. Keep the marker if dispatch or the reply is uncertain.
A repeated generated command stops before calling `sbatch`. Use fresh plans
after reconciling any earlier execution. Callers supplying explicit raw
scheduler arguments manage their own replay protection.
A successful reply requires exit code zero and one job ID on stdout,
optionally followed by `;cluster`. A second acknowledgement on stderr
invalidates the reply even if it repeats the same ID. The helper rejects
`sbatch` errors and fatal messages except for three recognized retry
notices about a full queue, temporary job refusal or disabled job creation.
Ordinary warnings are allowed. Explicit older
`sbatch submit.sbatch` commands use SLURM's corresponding
`Submitted batch job` message.

Review the returned command, job ID and cluster before checking job status.
During execution, `research-hpc submit`, `rp run submit` and
[`rp hpc notebook submit`](../../docs/how-to/hpc-setup.md#submit-a-notebook-to-slurm) reserve
`.<run-id>.job` beside the run before dispatch. The directory can remain
even if the command never reaches SLURM. The commands sync `intent.json`,
save a verified allocation in `acknowledgement.json` and update the local
status. Preserve this directory even if it is empty or status writing
failed. A partial record blocks another attempt. All clients must use
the same persistent run storage with exclusive directory creation,
hard links and file and directory synchronization.
If the reply is missing or ambiguous, preserve the output and check the
scheduler and remote directory before any further submission. The job may
already exist. Acceptance alone does not establish execution or completion.

## Install from a source checkout

The alpha packages are not published on PyPI. From the repository root, use a
supported Python 3.11 or 3.12 interpreter:

```bash
bash ops/envs/dev/bootstrap.sh --profile minimal
source .venv/bin/activate
research-hpc --help
```

`research-hpc` declares no third-party runtime dependency; it depends on
`research-utils` for YAML writing. External commands such as SSH, rsync, and
scheduler tools are user- and site-supplied and are used only by the surfaces
that explicitly cross those boundaries.

## Provider-neutral first-time flow

Start with the high-level `rp hpc setup` command:

```bash
rp hpc setup \
  --target <target-name> \
  --host <login-host> \
  --user <ssh-user> \
  --remote-workspace-root <remote-workspace-root>
```

Setup writes ignored local defaults and an SSH-profile template beneath
`secrets/`. It makes no network call, tests no credential, and proves no host
reachability, scheduler behaviour, runtime availability, storage, or data
readiness. The default `generic` template assumes no provider, authentication
method, account, partition, module stack, scratch path, container runtime, or
software version.

The profile defaults to the target, the role defaults to `login`, and the
remote artifacts root defaults below the supplied remote workspace root.
Noninteractive generic setup requires the target, host, user, and absolute
remote workspace root before writing.
Use `--target` and `--user` in new scripts. If a script supplies a nonblank
value for an option and its legacy alias, the values must agree even with
`--force`.

Next, run the distinct offline check:

```bash
rp hpc validate --target <target-name>
```

`rp hpc validate` is subprocess-free, write-free, and network-free. It checks
local target/profile linkage, placeholders, remote-root syntax, declared
scheduler structure, and `promotion.mode: atomic_no_replace`. That promotion
policy is **declared, not remotely verified**. Validation does not inspect
credentials, host reachability, authentication, scheduler/account
authorization, remote paths, runtime, storage, quota, data readiness, or
promotion capability.

The full offline form accepts explicit local selections:

```bash
rp hpc validate \
  --target <target-name> \
  --targets-config secrets/hpc/targets.yaml \
  --profile <profile-name> \
  --role login \
  --ssh-config secrets/hpc/ssh-profiles.yaml \
  --project <project-name> \
  --json
```

Omit `--project` to validate only the target/profile pair. Adding it checks the
existing project overlay and selected target override without discovery,
scientific execution, or external-tool checks.

Only after reviewing local validation should an operator cross the remote
boundary.

**SSH-active:** `rp hpc doctor` immediately loads the selected SSH profile and
checks connectivity. It may require host-key acceptance, authentication, or
MFA:

```bash
rp hpc doctor --project <project-name>
```

Repository tests mock that boundary; no live cluster is validated. Alliance is
an optional provider integration selected explicitly with
`--template alliance`. It requires site review and is not provider validation.
The legacy `rp hpc init` command remains only a backward-compatible,
Alliance-oriented helper and is not the beginner entry point.

## Local configuration safety

The high-level setup surface confines its configuration destinations beneath
`secrets/`. It rejects conflicting selected entries unless `--force` is
explicitly supplied; forced replacement is limited to those entries and
preserves unrelated configuration.

High-level `rp hpc setup` rejects destinations outside its private boundary,
existing public scaffold exceptions, symlink or non-regular files, and
hard-linked destinations. On POSIX systems, it creates private directories
with mode `0700` and private configuration files with mode `0600`. It fails
before content mutation if those modes cannot be established and verified.

The generic SSH profile needs only an explicit host and user:

```yaml
profiles:
  target-name:
    host: <replace-with-real-ssh-host>
    user: <replace-with-real-ssh-user>
```

Place real values only beneath ignored `secrets/`. Configuration records
private-key and known-hosts paths, never key contents. Offline validation never
reads identity-file or known-hosts-file contents and does not establish path
existence or regular-file type. Perform those checks privately before an
SSH-active operation.

In an existing SSH profile, use an absolute path or `${NAME}` for portable
`identity_file` and `known_hosts_file` references. With an explicit environment
mapping, these two fields also accept `$NAME` in the selected field template
and its chosen fallbacks, using values from the supplied mapping. A missing
variable needs a fallback such as `${KEY:-/site/key}`. A bare variable in a
supplied replacement value is rejected. Leading `~` continues to use the
process home. Offline validation (`rp hpc validate` or
`validate_hpc_configuration`) requires selected SSH file references to resolve
with or without an environment mapping, while `load_ssh_profile` without a
mapping can omit an unset braced reference or retain an unresolved bare
variable. Supply concrete file paths to `rp hpc setup`.

## Lower-level package interface

For a lower-level provider-neutral SSH starter:

```bash
research-hpc ssh init-config \
  --template generic \
  --profile <profile-name> \
  --host <login-host> \
  --user <ssh-user> \
  --output secrets/hpc/ssh-profiles.yaml
```

The low-level command also defaults to `generic`. Unlike the high-level
surface, its caller-selected output is not confined to `secrets/`. Its private
writer rejects symlink, special-file, and hard-linked destinations; on POSIX it
creates private parents with mode `0700` and secures the output with mode
`0600` before writing. Prefer an untracked path beneath `secrets/`.

Inspect the resolved profile locally:

```bash
research-hpc ssh list --config secrets/hpc/ssh-profiles.yaml
research-hpc ssh show \
  --profile <profile-name> \
  --role login \
  --config secrets/hpc/ssh-profiles.yaml
```

**SSH-active:** the following command immediately checks the configured host
and may prompt for host-key, authentication, or MFA handling:

```bash
research-hpc ssh check \
  --profile <profile-name> \
  --role login \
  --config secrets/hpc/ssh-profiles.yaml \
  --mode auto
```

A lower-level rsync command renders a transfer by default:

```bash
research-hpc rsync push \
  --profile <profile-name> \
  --role login \
  --config secrets/hpc/ssh-profiles.yaml \
  --source ./project \
  --destination <remote-workspace-root>/project \
  --mode interactive
```

Review the rendered command before repeating an applicable transfer with
`--execute`. An execute form crosses the remote boundary.

## Planning and remote-contact boundaries

Project-aware planning remains under `rp hpc`:

```bash
rp hpc sync workspace \
  --profile <profile-name> \
  --role login \
  --config secrets/hpc/ssh-profiles.yaml

rp hpc sync project \
  --project <project-name> \
  --profile <profile-name> \
  --role login \
  --config secrets/hpc/ssh-profiles.yaml

rp hpc sync data \
  --project <project-name> \
  --profile <profile-name> \
  --role login \
  --config secrets/hpc/ssh-profiles.yaml

rp hpc notebook plan \
  --project <project-name> \
  --profile <profile-name> \
  --role login \
  --config secrets/hpc/ssh-profiles.yaml
```

These forms do not authorize a remote transfer. They may write reported local
manifests, plan files, or status records beneath the artifact boundary. Review
the reported sources, destinations, commands, and local files before adding
`--execute` to a supported operation.

**SSH-active:** remote data verification is read-only but is not offline
validation. It contacts configured paths over SSH:

```bash
rp hpc verify data --project <project-name>
```

The package helper `verify_remote_paths` checks a nonempty list in one SSH
command. It keeps exact path spellings and reports duplicates once in
request order. Paths may contain spaces and Unicode. Omit outer whitespace,
control characters and `.` or `..` components. Each requested path needs
one unambiguous reply. Invalid replies raise `ValueError`. A nonzero
transport exit returns no path results. If the command exceeds system
limits, split the request into smaller batches.

Custom runners must leave the issued SSH arguments unchanged and return
them in `CompletedProcess.args` as a list or tuple of strings. A successful
probe requires an exact match. These checks cannot identify the machine
behind an SSH alias.

Presence does not prove scheduler, runtime, software, quota, or full dataset
readiness.

## Status and cancellation

Use these commands for runs with a manifest. Check notebook jobs and
request their cancellation through the site's scheduler tools. Default
status reads recorded local state and invokes no subprocess.

```bash
rp hpc status --run-id <run-id>
```

Recorded state is not proof of the scheduler's current or terminal state.

**SSH-active** — add `--live` to check one recorded allocation with `squeue`.

```bash
rp hpc status --run-id <run-id> --live
```

Inspect the returned payload's `checked` and `ok` fields. A plan without a
job ID skips the query. Expect one matching allocation row with a known
state and no diagnostics. Empty successful output gives the ambiguous
`not-found-or-completed`. The command does not run `sacct` or reconcile
terminal accounting.

Cancellation is currently a local request record:

```bash
rp hpc cancel --run-id <run-id>
```

It records `cancel-requested` and may render a possible `scancel` command. It
has no `--execute` option, invokes no SSH or scheduler subprocess, and does not
run `scancel`. The local record is not proof of remote cancellation or
confirmed cancel behaviour.

For acknowledged jobs these operations check the local submission records
and effective SSH command and select the returned cluster with `-M` if
present. Verify legacy job IDs and targets independently. Eligible legacy
jobs without receipts carry a warning. Missing required receipts can stop
the query or request before SSH or a status update.

Set `RUN_ROOT` to the local directory containing `run-manifest.yaml`.
The standalone commands read local records and preview cancellation
without updating the status.

```bash
research-hpc status --run-root "$RUN_ROOT"
research-hpc cancel --run-root "$RUN_ROOT"
```

## Retrieval

After independently verifying terminal scheduler state, an operator may
authorize run-manifest-based retrieval:

```bash
rp hpc pull --run-id <run-id> --execute
```

A focused retrieval can specify a run-relative source and explicit local
destination:

```bash
rp hpc pull \
  --run-id <run-id> \
  --subpath <relative-subpath> \
  --destination <local-destination> \
  --execute
```

Without `--execute`, both `rp hpc pull` and `research-hpc pull` print an
advisory plan and leave the run record untouched. Both require the workspace's
`ops/sync/rsync/exclude.txt` for run retrieval. The separate low-level profile
rsync command checks the files supplied to that invocation. Execute through
the CLI to use merge-oriented `rsync -az` only in private staging. The CLI tests
native no-replace rename on the destination filesystem before transfer.
Use absolute remote paths. Legacy `~/` sources need site-assisted retrieval.
On success the CLI
checks the downloaded tree and publishes to a fresh local destination.
The default `hpc/pulled` tree is single-use, including a retrieval to a
subpath. For another pull, specify a fresh `--destination` outside the run
and prior pull trees. Keep the empty sibling `.<destination-name>.rp-pull`
with each export to prevent later pulls into that tree.

A successful pull does not prove that the scheduler job succeeded or attest
an end-to-end digest. Verify terminal state separately, use a stable remote
source, and inspect the retrieved files before publication into a canonical
dataset or derivative. Preserve transfer evidence and see
[pull recovery](../../docs/how-to/hpc-troubleshooting.md#pull-outputs)
if an interruption leaves private staging or a destination claim.

## Current lifecycle limitations

Local tests cover configuration, validation, rendering, no-execute behaviour,
and mocked crossings of SSH, rsync, and scheduler boundaries. They do not
constitute live-provider evidence.

The complete remote lifecycle remains unsupported. In particular, the current
surface does not provide all of the following as one accepted transaction:

- live readiness and provider validation;
- verified staging and immutable remote input identity;
- scheduler submission with terminal accounting reconciliation;
- confirmed remote cancellation;
- verified end-to-end retrieval of the complete remote result;
- complete, digest-bound receipts and recovery evidence.

The safety helpers described by
[ADR-0023](../../docs/decisions/ADR-0023-hpc-safety-primitives.md) are
foundational library primitives. They do not make existing YAML, manifest,
workflow, transfer, submission, or retrieval writers transactional, and no
complete remote runtime consumes them end to end.

The HPC execution contract in
[ADR-0022](../../docs/decisions/ADR-0022-headline-hpc-execution-contract.md)
remains incomplete. Provider-neutral configuration means the package avoids
embedding one site's values; it does not claim compatibility with arbitrary
clusters, schedulers, authentication systems, storage policies, or scientific
tools.

Further reading:

- [Capability matrix](../../docs/capabilities.md)
- [HPC setup](../../docs/how-to/hpc-setup.md)
- [HPC troubleshooting](../../docs/how-to/hpc-troubleshooting.md)
- [Architecture and package ownership](../../ARCHITECTURE.md)
- [ADR-0022: HPC execution contract](../../docs/decisions/ADR-0022-headline-hpc-execution-contract.md)
- [ADR-0023: HPC safety primitives](../../docs/decisions/ADR-0023-hpc-safety-primitives.md)
