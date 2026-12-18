# HPC setup

Local setup, validation, manifest rendering, and SLURM plan rendering for the
public example are **Plan/validation only**. The execute paths are
**Experimental or external-runtime**: the checked-in BIDS dataset has no
executable imaging payload, and no live SSH host, scheduler, or remote runtime
has been validated.

This repository includes safe orchestration for adapter-driven BIDS preprocessing and analysis. The
original concrete path is fMRIPost-AROMA; DeepPrep now uses the same submit, sync, verify, status, and pull flow
while consuming raw BIDS inputs directly.

- project overlay: `project/project-pilot-bids`
- pipeline: `pipelines/preprocess-bids`
- tools: `fmripost_aroma`, `deepprep`
- input derivative: required for derivative-backed tools such as `fmripost_aroma`; not required for raw-BIDS tools such as `deepprep`
- batch manifests: `project/project-pilot-bids/manifests/batches/*.tsv`

The workflow uses a config-loaded adapter:

- `research-core` loads `preprocessing.tool_adapter` and stays orchestration-only
- `research-neuro` owns DeepPrep/fMRIPost-AROMA-specific validation, discovery, selectors, and runtime metadata
- `research-hpc` owns stage, pull, and submit execution behavior

The workspace CLI stays orchestration-only:

- `rp project init bids-preprocess`
- `rp config validate`
- `rp config show`
- `rp config paths`
- `rp batch list`
- `rp batch show`
- `rp batch discover bids`
- `rp run plan preprocess bids`
- `rp run local preprocess bids`
- `rp run slurm preprocess bids`
- `rp run submit preprocess bids --run-id <run_id> [--execute] [--profile <profile>] [--role <role>] [--config <path>]`
- `rp hpc setup` (canonical local starter)
- `rp hpc validate` (subprocess-free, write-free offline configuration validation)
- `rp hpc init` (legacy Alliance-oriented local-default helper)
- `rp hpc doctor` (immediate SSH connectivity check)
- `rp hpc sync workspace [--profile <profile>] [--role <role>] [--config <path>]`
- `rp hpc sync project --project <project> [--profile <profile>] [--role <role>] [--config <path>]`
- `rp hpc sync data --project <project> [--selected-only --batch <batch> [--workflow <workflow>]] [--profile <profile>] [--role <role>] [--config <path>]`
- `rp hpc verify data --project <project> [--batch <batch>] [--workflow <workflow>] [--subject-id <subject>] [--session-id <session>] [--task-id <task>] [--run-id <row-run-id>] [--profile <profile>] [--role <role>] [--config <path>]` (checks remote paths over SSH after local resolution)
- `rp hpc stage --run-id <run_id> [--execute] [--profile <profile>] [--role <role>] [--config <path>]`
- `rp hpc status --run-id <run_id>`
- `rp hpc status --run-id <run_id> --live` (uses SSH for one `squeue` query when a recorded job is available)
- `rp hpc pull --run-id <run_id> [--profile <profile>] [--role <role>] [--config <path>]`
- `rp hpc pull --run-id <run_id> --subpath <relative-subpath> --destination <local-destination> --execute [--profile <profile>] [--role <role>] [--config <path>]`
- `rp hpc pull --run-id <run_id> --execute [--profile <profile>] [--role <role>] [--config <path>]`
- `rp hpc cancel --run-id <run_id>`

Install the public `rp` command from the source checkout using the canonical
[quickstart](../onboarding/quickstart.md):

```bash
bash ops/envs/dev/bootstrap.sh --profile minimal
source .venv/bin/activate
rp --help
```

## HPC command boundaries

- `rp hpc setup` is the canonical beginner entry point. It writes ignored
  local starter configuration under `secrets/` and makes no network call. It
  does not test credentials, host reachability, scheduler, runtime, storage, or
  data readiness. The default `generic` template records only the explicit
  host, user, target, and remote-root values and assumes no provider,
  authentication method, module stack, scratch path, container runtime,
  account, partition, or software version.
- `rp hpc validate` is the required next step. It invokes no subprocess,
  writes nothing, contacts nothing, and validates only local configuration.
  The required `promotion.mode: atomic_no_replace` value is a declared policy,
  not proof that the remote filesystem supports it.
- Alliance/MFA behavior remains available only through explicit
  `--template alliance` selection as an optional provider integration
  requiring site review. No provider has been live validated.
- `rp hpc init` is a legacy, backward-compatible
  Alliance-oriented local-default helper.
- `rp hpc doctor` immediately loads the selected profile and checks SSH
  connectivity. Host-key acceptance, interactive authentication, or MFA may
  be required. The command has mocked boundary coverage, not live-cluster
  validation.
- `rp hpc verify data` resolves local selections before checking remote paths
  over SSH. It reads remote data without changing it.
- `rp hpc status` reads recorded local state. With `--live` and a recorded
  job, it checks the run before using SSH for one `squeue` query. It never
  runs `sacct`. The outcome `not-found-or-completed` is ambiguous.
- `rp hpc cancel` has no `--execute` form. It records a local cancellation
  request and may render `scancel`; it does not run the command or confirm
  cancellation.
- `rp hpc pull` prints an advisory plan. With `--execute`, it transfers into
  private staging and publishes to a fresh local destination after checking
  the transfer. Confirm scheduler success and remote output completeness separately.

Operational notes:

- `rp run plan ...` writes the run manifest and status. BIDS selectors can also produce a filtered TSV under the run's `inputs/` directory. Use a fresh `--run-id` for a different selection.
- `WORKSPACE.yaml` can provide scaffold-time HPC runtime presets for `compute.slurm.modules` and `compute.slurm.pre_activate_commands`, but the scaffolded project `config/compute.yaml` remains the runtime source of truth after project creation.
- `rp batch discover bids` delegates deterministic row discovery to the configured adapter and writes TSV rows with `subject_id`, `session_id`, `task_id`, and `run_id`.
- For BIDS preprocessing and analysis, use a batch name without the `.tsv` suffix or directory components. Discovery, including `rp run submit ... --discover`, can create a TSV or fill the exact four-column starter header from project initialization. It leaves matching columns and ordered rows untouched. Choose a fresh `--batch` for different rows, a changed header or a malformed file. Keep the batch directory and file free of links.
- BIDS batches require POSIX directory descriptors. Creating a new TSV also requires hard links within the directory. A temporary `.pending` file coordinates writers using the same batch name. Avoid external edits or directory moves during discovery. These checks cannot lock other editors or guarantee network filesystem behavior.
- If a batch is busy, wait for the writer to finish. If a `.pending` file remains after an interruption, leave it in place and use a fresh `--batch` for discovery, planning and submission. If someone moved the directory during discovery, check the original directory for a completed TSV before retrying.
- BIDS preprocessing plans record scalar selectors in `selection` and all active filters, including subject lists, in `batch.filters`. Derivative-backed preprocessors discover derivative rows. DeepPrep discovers eligible raw images under `sub-*` directories. Its [selected sync](run-deepprep-on-slurm.md#sync-and-verify) includes the whole `participants.tsv` when present, even for one participant.
- `rp run local ...` writes the same contract and can execute only when `--execute` is supplied.
- `rp run slurm ...` writes the run manifest and renders `submit.sbatch` but does not submit.
- `rp run submit preprocess bids` reuses the same manifest contract and renders local stage and submission plans without remote calls; `--execute` explicitly stages and submits them.
- The `--execute` form of `rp run submit preprocess bids` stages the bootstrap payload needed for repo bootstrap on a fresh remote, including `ops/` and `packages/research-hpc`, so it no longer requires a separate `rp hpc sync workspace` just to make bootstrap assets available.
- Use `compute.slurm.environment` for SLURM job exports, including host cache paths. The selected BIDS tool profile can override the job's `modules`, `pre_activate_commands` and `prepare_directories` lists.
- Planned SLURM manifests can record generic `hpc.connection` metadata for a named SSH profile; stage/pull/submit resolve that profile inside `research-hpc` instead of depending on `hpc.ssh_host` alone.
- `rp hpc bootstrap --run-id <run_id>` writes an opt-in remote bootstrap plan when the SLURM compute config declares `compute.slurm.bootstrap.enabled: true`.
- `rp hpc bootstrap --run-id <run_id> --execute` explicitly runs that bootstrap plan over SSH; it is never run automatically.
- Explicit bootstrap resolves `hpc.connection` first and falls back to legacy `hpc.ssh_host` only when no profile metadata is present.
- `rp hpc verify data` uses SSH to check remote roots and expected input files after resolving local rows. It requires credentials and reachability even though it has no `--execute` flag.
- Generic non-BIDS or adapter-less projects can opt into Layer A remote-root checks by declaring `project.yaml` `hpc.data_roots` entries with `local_path` and `remote_root`.
- `analysis bids` projects can also declare `analysis.external_input_roots` and reference them from `analysis.inputs.*.root_ref`; those roots are merged into the same generic `data_roots` model used by `rp hpc sync data`, `rp hpc verify data`, and SLURM run staging.
- Local validation remains lenient when an analysis external root's `remote_root` env var is unset, but `rp run slurm analysis bids` and `rp run submit analysis bids` fail early if a selected external analysis root outside the workspace has no remote destination.
- FEAT-backed `analysis bids` runs can now use `compute.tool_profiles.<profile>.{local,slurm}.execution_backend` with `native`, `apptainer`, or `singularity`.
- Newly scaffolded `rp project init bids-analysis --tool feat` projects now get a container-ready `compute.tool_profiles.fsl` by default, while cluster-specific module loading still stays in base `compute.slurm.modules` / `compute.slurm.pre_activate_commands` and optional `WORKSPACE.yaml hpc.runtime_defaults`.
- When the selected FSL runtime profile uses a container backend and `container.image` is a `docker://...` URI with `pull_mode: if_missing`, FEAT prepares the `.sif` before running the selected units.
- Containerized FEAT units automatically identity-bind the workspace root, dataset root, derivative root, selected analysis external input roots, and run output root, so the normal HPC flow does not require hand-maintained bind lists or FEAT-specific path rewriting.
- Non-interactive FEAT execution is headless by default in the FSL layer, so HPC runs do not try to open a browser while still producing normal FEAT reports.
- Layer A still runs when unrelated project validation issues are present.
- A missing or empty default batch can trigger adapter discovery when you omit `--batch`. Explicit batches must exist and contain rows.
- With no explicit workflow or batch, verification can report only root checks when adapter inputs are unavailable. Review the number of rows checked.
- `rp hpc stage` prepares a separate local transfer for a reviewed `rp run slurm` plan. A preview for a different SSH profile is read-only. Stage plans live under `hpc/` and `status.yaml` lives at the run root. Stage and pull require `--execute` for remote operations. Cancel has no `--execute` option: it records local `cancel-requested` state and may render a proposed `scancel` command, but it never runs `scancel` or confirms cancellation.
- `rp hpc status --run-id <run_id>` reports only the local status recorded for that run and invokes no subprocess. It does not prove scheduler state.
- `rp hpc status --run-id <run_id> --live` checks the recorded job before contacting the SSH host for one `squeue` query. An empty reply gives `not-found-or-completed`. Inspect `checked` and `ok` in the scheduler payload and [verify completion separately](hpc-troubleshooting.md#recorded-state-versus-live-scheduler-state).
- Check the final exit status of each runtime command. [fMRIPost-AROMA 0.0.12](https://github.com/nipreps/fmripost-aroma/blob/0.0.12/src/fmripost_aroma/cli/run.py#L155-L209) can log “finished successfully” before report generation fails. The unit runner waits for each command to exit and stops on the first failure. Even after a zero exit, verify the expected derivatives and reports for each selected run.
- `rp hpc stage --execute` and `rp hpc pull --execute` make execution explicit and generic.
- `rp hpc stage`, `rp hpc pull`, and both plan and execute forms of `rp run submit preprocess bids` can use the same named SSH profile defaults as `rp hpc sync workspace` and `rp hpc sync data`.
- After `rp hpc setup`, the common pull path is `rp hpc pull --run-id <run_id> --execute`.
- If `rp hpc pull` omits both `--subpath` and `--destination`, it pulls the full remote run root into `artifacts/runs/<run_id>/hpc/pulled`.
- If `rp hpc pull` supplies `--subpath` but omits `--destination`, it pulls into `artifacts/runs/<run_id>/hpc/pulled/<subpath>`.
- The default `hpc/pulled` tree is single-use, including a pull with `--subpath`. For later pulls, choose a fresh private `--destination` outside the run and any earlier pull tree.
- `rp hpc sync data` can sync project-declared external local BIDS roots only when the project config also declares explicit remote destinations.
- `rp hpc sync data` preserves overlapping configured data roots as distinct sync targets when a nested root also declares its own remote destination.
- Workspace-aware `rp` commands walk upward to find `WORKSPACE.yaml`, so you can invoke them from the repo root or any repository subdirectory.
- Runtime planning artifacts stay in `artifacts/runs/<run_id>/outputs/`; adapter metadata chooses tool-specific plan and command-script filenames.
- Apptainer-backed preprocessing runs materialize shared container images through a one-time workflow-managed prep step before subject-level fan-out.
- Publish-back remains planning-only in this pass.

### BIDS job time limits

For FEAT, DeepPrep and fMRIPost-AROMA, set `compute.slurm.time` in
`config/compute.yaml` to request a limit for both the SLURM controller
job and each execution unit. Use integer minutes or quote a SLURM time
such as `"01:30:00"`. Accepted forms are `minutes`, `minutes:seconds`,
`hours:minutes:seconds`, `days-hours`, `days-hours:minutes` and
`days-hours:minutes:seconds`. Use ASCII digits without surrounding
spaces. The limit must be positive and at most 2,147,483,647 seconds.
Your cluster may set a lower maximum.

SLURM rounds a partial minute up. For example, `"00:30"` requests
30 seconds and the unit gets `1m`. Use `"00:30:00"` for 30 minutes.
Zero means unlimited in SLURM and is unsupported here. Omitting `time`
keeps the controller default of `02:00:00` and leaves the unit runtime
unset. For an older plan with a compound or inconsistent unit runtime,
preserve the reviewed files and regenerate with a fresh run ID.

### BIDS tool environments

If you declare `compute.tool_profiles`, include a mapping for each
explicit `runtime_profile` name. Preprocessing defaults to the tool name.
You can omit the `slurm` block for local use. Planning checks both
`local` and `slurm` mappings when present. In the `slurm` block, use
lists of nonempty strings for setup. A single string also works for
`modules` or `pre_activate_commands`. Use a list for `prepare_directories`.
Use shell variable names such as `MY_CACHE`. Start with a letter or
underscore and use only ASCII letters, digits and underscores.

For DeepPrep and FEAT, omit `execution_backend` and `container.backend`
to use the tool's defaults. When selecting a container, use the same
runtime name for both fields if you specify both.

Set `compute.tool_profiles.<name>.slurm.environment` for the DeepPrep
container or the FEAT process (native or containerized). The launcher
reads these assignments from the run manifest. They do not become job
exports or host settings for `rp hpc container prepare`. For local runs,
use the profile's `local.environment`.

The fMRIPost-AROMA adapter reads backend and image variables on the
execution host when it builds the runtime plan. Set
`RP_FMRIPOST_AROMA_LOCAL_BACKEND` locally or
`RP_FMRIPOST_AROMA_SLURM_BACKEND` in `compute.slurm.environment`.
Use `RP_FMRIPOST_AROMA_IMAGE_REPOSITORY` and `RP_FMRIPOST_AROMA_IMAGE_TAG`
in the same environment for a custom image. Leave backend, image,
container, Nextflow and environment settings out of its tool profile.
Use the workflow's preparation step for SLURM images. If you change
these variables after planning, regenerate the runtime plan. The runner
loads the saved JSON and keeps the choices recorded there.

If you used a tool profile to set job variables, move those entries to
`compute.slurm.environment`. Regenerate the plan with a fresh run ID
and check the exports in `submit.sbatch` before submitting.

### Container cache requirements

For DeepPrep, fMRIPost-AROMA and FEAT image preparation, use a trusted,
stable cache directory on the execution host. The generated commands need
Bash, `mktemp -d`, Python 3 (`python3`) and a filesystem that supports hard
links within each destination directory. The same requirements apply to
Nextflow jar staging, including the copy into the DeepPrep work directory.

For DeepPrep and FEAT, set `container.image_root` to a directory and `container.image_name` to one
literal filename. Put subdirectories and site variables such as `$CACHE_ROOT`
or `${ROOT:-$CACHE_ROOT/site}` in the root. Avoid `..` components. Choose
site variable names distinct from `RUNTIME_IMAGE`, `CONFIGURED_IMAGE`,
`NEXTFLOW_JAR` and `IMAGE_SOURCE`, including in defaults. To use an
existing image directly, specify its path in `container.image` with
`pull_mode: never`. For DeepPrep login-node preparation, supply each override
(`--backend`, `--image`, `--source-image`) at most once. Use a file path
for `--image` and a registry URI for `--source-image`. Even with an existing
DeepPrep image, retain `container.source_image` or supply `--source-image`
when preparing the Nextflow jar.

Use the same DeepPrep SLURM profile and site variable values on the preparation
and compute hosts. Keep `container.backend` consistent with `execution_backend`.
An override names a separate preparation request and leaves the job profile
unchanged. Choose a new image destination when changing the registry source.
Keep the image and shared jar outside the managed per-unit output tree.

Preparation reuses an existing nonempty regular file. Check the version
and integrity separately. Use distinct destinations for different sources
and [review cache errors](hpc-troubleshooting.md#container-prep-takes-a-long-time)
before retrying.

### Choose a BIDS workflow for a batch

Verification and selected-only sync use the project's BIDS workflow.
If a project configures both preprocessing and analysis, these rules apply.

- A named batch matching exactly one workflow's default selects that workflow.
- With neither `--batch` nor `--workflow`, verification uses preprocessing
  only when a preprocessing default is configured and distinct from the
  analysis default.
- For a custom batch, shared default or other ambiguity, specify
  `--workflow preprocess` or `--workflow analysis`. A batch declared only
  for the other workflow cannot be selected this way.

Explicit batches must exist and contain rows. Analysis uses the default
stage and its configured model, including a stage-specific model reference.
A run's command-line overrides do not carry over to these commands.

For data sync, both `--workflow` and `--batch` require `--selected-only`,
and selected-only sync requires an explicit `--batch`. Add `--selected-only`
to older sync commands that supplied only a batch. With no selection
options, data sync uses all configured, enabled sync roots. Review the
workflow, sources and destinations before authorizing a transfer.

Selected sync requires an adapter that identifies each local source and
remote destination. Adapters that supply only remote paths can still
verify them. The plan includes regular files under the input root that
keep the same relative path under its remote root. A disabled root
(`sync_enabled: false`) excludes its whole subtree. Review **Verification
only** destinations for excluded files, separate roots, directories and
auxiliary inputs. A nested sync destination that differs from the
runtime path excludes that file too. If every input is excluded, the
command stops before transfer. Arrange missing inputs separately, then use
`rp hpc verify data` with the same workflow and batch to check path
presence. This check does not compare file contents.

Read the root statuses and row count together. If row checks were skipped,
only the listed roots and any listed auxiliary paths were checked. A
project with no adapter and no remote roots reports zero rows without
opening SSH. If a complete reply reports missing paths, the command lists
them under `Missing paths` and exits with code 1. A transport error or an
incomplete, duplicate or unexpected reply leaves path presence unknown.
Check SSH connectivity and shell startup output, then retry. For a
command-length error, verify smaller batches separately.

Selected sync rechecks the local file identity and metadata before each
push. A failed action stops later transfers. The report counts earlier
successful rsync exits. Check the destination before retrying.

### Review a BIDS batch before planning

Use a tab-separated file with `subject_id`, `session_id`, `task_id` and
`run_id`. Order can vary. Each row needs a subject and a cell for every
header. Keep tabs for intentionally blank fields, including trailing ones.
Use literal labels with their original zero padding. Remove surrounding
whitespace, environment references and control characters from labels.
Include all four headers when adding metadata. Metadata such as `${GROUP}`
remains literal.

`rp batch show` displays the header and rows, including a starter header
with zero rows. A missing BIDS file raises an error. In mixed projects
the preprocessing default takes precedence. Pass `--batch` to inspect
the FEAT batch. This inspection checks the table structure. Planning
applies the workflow's column requirements.

These are the only shorter headers accepted for preprocessing.

| Workflow | Exact headers in either order |
| --- | --- |
| fMRIPost-AROMA | `subject_id`, `session_id` |
| DeepPrep functional | `subject_id`, `task_id` |
| DeepPrep with `anat_only: true` | `subject_id` |

For older batches, correct any misspellings and add missing columns or
rediscover with a new batch name. Review the rows before replanning.
Filtered copies include all four headers. Review any labels filled in from
your selectors before submitting.

The run manifest records `batch.row_count` and `batch.source_sha256` for
the exact TSV at `batch.path`. DeepPrep, fMRIPost-AROMA and FEAT check these
values when constructing runtime plans. Use regular TSV files without
symbolic or extra hard links. Keep the project or run directory and its
batch directories free of links. Avoid `..` in batch paths.

For filtered SLURM runs, review `batch.local_path` on the workstation.
It is relative to the workspace or absolute for an external artifact root.
The command's `batch_manifest` and the manifest's `batch.path` both point to
the same filename under `hpc.remote_run_root/inputs/`. Staging checks the
local and staged TSV against the saved digest. Unfiltered runs keep using
the project batch. Use absolute remote workspace and artifact roots for
execution. Rendering a plan with relative roots cannot establish where a
remote job will look for its inputs.

If an older filtered SLURM plan lacks `batch.local_path` or points to
workstation storage, create a plan with a fresh `--run-id` and review the
staged batch before submitting.

Replan after any edit, including row reordering or changing line endings.
Older manifests check only the evidence present. A count alone cannot
detect substitutions or reordering. With neither count nor digest, the
runtime cannot compare the batch to the original plan. Replan those runs
to record both. The digest covers the TSV only.

### Select preprocessing rows

Discovery, planning and verification resolve each subject, session, task
and run label separately. A command-line selector overrides the matching
`preprocessing` setting, which overrides the `dataset` default. Use
`subject_id`, `session_id`, `task_id` and `run_id`. At the same level,
`task` and `task_label` must agree with `task_id` when supplied together.
Selected-only sync applies configured defaults to the named batch.

For older configurations, omit unused selectors, quote IDs such as
`"02"` in YAML and reconcile conflicting task aliases. Use a bare label
or exactly one matching prefix. Change `sub-sub-001` to `sub-001` only
after confirming the intended participant. Subject, session and task
labels accept letters, digits and `+`. Acquisition run labels use only
ASCII digits 0–9. In a TSV leave an optional field empty instead of
writing a prefix such as `ses-`.

Supply several subjects together or repeat `--subject-id`. Every requested
subject needs a row after the other filters apply. Repeat a session, task
or BIDS run flag only with the same label. For example, `run-02` and `02`
agree, while `2` is different. Discovery and verification use `--session-id`
and `--run-id`. For run commands, configure the session, use `--row-run-id`
for the acquisition and reserve `--run-id` for the workflow run.
For [DeepPrep](run-deepprep-on-slurm.md#check-the-execution-scope) leave
session and acquisition run cells blank and remove those selectors.
Each functional unit covers all eligible sessions and runs for one
participant and task on the execution host. Anatomy-only selection uses
the participant alone. Rediscover older per-run batches and review
`tool.scope` in a fresh plan before staging.

For fMRIPost-AROMA, a session, task or run selector can narrow a field
that is blank across all rows eligible under the other filters. The
filtered copy records that label. If blank and explicit labels compete,
rediscover with explicit labels. Remove duplicate or overlapping rows.
An unrestricted blank can still cover several acquisitions. Review
the actual inputs separately because a matching row alone cannot
establish that the files exist.

### Prepare fMRIPost-AROMA inputs

Discovery, selected-only sync and row-level verification inspect the
local derivative tree. They leave raw BOLD matching to runtime planning.
Supply one compressed BOLD per acquisition ending in
`_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz`. For example,
the following pair describes run `01` in the anterior-to-posterior direction.

```text
sub-A/func/sub-A_task-study_dir-AP_run-01_bold.nii.gz
sub-A/func/sub-A_task-study_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz
```

Keep subject, session, task, acquisition, direction and run labels
consistent, including case and zero padding. A single batch row can select
several `acq` or `dir` values. Each gets a separate filter. Keep those
labels in the filenames and omit unsupported selector columns such as
`acquisition`, `direction` or `echo` from the batch. Separate duplicate
generations and index variants such as `res-02`. Avoid the literal
substring `Query` in filter values because
[version 0.0.12 interprets it specially](https://github.com/nipreps/fmripost-aroma/blob/0.0.12/src/fmripost_aroma/config.py#L460-L474).

Selected-only sync transfers derivative files. Verification with an
explicit `--workflow`, `--batch` or any effective selector (including
configured defaults) requires local matches for all selected rows.
Without those choices, verification can skip unresolved rows and report
only root checks.

On the execution host, put both inputs under `func` in their respective
trees. Keep shared directories and all sessions of selected participants
readable and free of symlinks, even when selecting a single session.
The scanner skips the top-level `code`, `models`, `stimuli`, `sourcedata`
and `derivatives` subdirectories of each input root. The configured
derivative root itself can be named `derivatives`. Keep matching BOLD
files out of hidden paths, `.zarr` directories and folders with ambiguous
prefixes such as `code-old` at the top level.

Runtime planning checks every row against raw `*_bold.nii` and
`*_bold.nii.gz` files. The tool's raw query excludes echo-labelled files
and non-magnitude parts first. The adapter requires single-echo pairs
and rejects extra selected entities including `part-mag` and `rec`.
A missing qualifier leaves that field unrestricted.
For example, a filter without `run` can include extra numbered runs.
If any match is missing, ambiguous or extra, correct the inputs or narrow
the batch and regenerate the plan. Choose separate output and work
directories without symlinks, each distinct from the raw and derivative
roots. Use a fresh output directory if an existing filter differs or is
linked. Validate the dataset, images and other files independently.

### Beginner onboarding example

For guided setup, run `rp onboard preprocess` and choose BIDS. Type the
actual directory names at the prompts. In the shell, quote paths with
spaces or `#` and supply each option once. Use an existing local directory
(`.` selects the current one) and absolute remote paths without `..`.
Give the same local folder one remote destination.

Choose a new project name or the exact name of an empty directory.
Use a project folder separate from each input directory. Avoid symbolic
links and `..` in `repos.project_root` in `WORKSPACE.yaml`. For projects
outside the workspace, use a direct absolute path. If setup stops
partway through, inspect any files it created and choose a fresh project
name for the retry if needed.

BIDS setup preserves task labels such as `01`. Omit the task or leave the prompt empty to
skip this default. For a path that should vary by environment, put
`${NAME}` in the project configuration after setup.

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    rp project init bids-preprocess \
      --project project-demo-bids \
      --study-root /data/studies/demo-bids \
      --derivative-root /data/studies/demo-bids-derivatives/deepprep-bold \
      --tool fmripost_aroma \
      --remote-study-root /remote/studies/demo-bids \
      --remote-derivative-root /remote/studies/demo-bids/derivatives/deepprep-bold
```

Optional scaffold-time runtime preset example in `WORKSPACE.yaml`:

```yaml
hpc:
  runtime_defaults:
    default: generic-slurm
    catalog:
      generic-slurm:
        slurm:
          modules: []
          pre_activate_commands: []
```

This provider-neutral preset intentionally loads no module stack and defines no
site scratch convention. Add modules, activation commands, cache roots, and
temporary directories only in an optional site configuration after checking
that site's documentation.

That scaffold creates:

- `project/project-demo-bids/project.yaml`
- `project/project-demo-bids/config/dataset.yaml`
- `project/project-demo-bids/config/compute.yaml`
- `project/project-demo-bids/config/preprocessing.yaml`
- `project/project-demo-bids/manifests/batches/default.tsv`

## Plan-first HPC operator flow

The commands in this section map the intended operator sequence. Planning is
locally testable; execution requires external infrastructure and is not a
publicly verified end-to-end cluster walkthrough.

For a first run on a fresh remote, the beginner-facing sequence is:

1. Create or select local HPC defaults with `rp hpc setup`.
2. Run the local-only `rp hpc validate`; correct every error before continuing.
3. Deliberately cross the network boundary with the SSH-active
   `rp hpc doctor` only when credentials and host access are ready.
4. Sync workspace, project, and data as needed for your project.
5. Render the stage and submission plan with `rp run submit ...`.
6. Review it, then use the same `--run-id` with `--execute` to authorize remote staging and scheduler submission.
7. Inspect recorded local state with `rp hpc status`; use the SSH-active `--live` query only when you intend to contact the cluster.
8. Establish terminal state separately, then retrieve into a fresh private destination with `rp hpc pull --execute` and inspect the returned files.
9. When no further submission is planned and every process has finished using the remote workspace, [release its reservation](hpc-troubleshooting.md#remote-workspace-reservation).

Use `rp run submit --help` for the available workflows. Submission supports
`preprocess bids`, `analysis bids` and `analysis tabular`. Use `rp run slurm`
to plan tabular preprocessing, training and evaluation. Spell out `rp run`
options in full, including `--execute`.

If you customize `ops/slurm/job_templates/sbatch.job.sh`, keep exactly
one `{{ command }}` on a line of its own. Put any setup on separate lines.
For managed BIDS runs, keep exactly one `#SBATCH --time={{ time }}`
on its own line starting in column one, before the first shell command.
Blank lines and comments can precede it. Remove any other time options,
including `-t`, grouped forms such as `-vt0` and legacy `#SLURM` time
directives. Keep short options separate. The check compares the
rendered limit with the planned request. It cannot confirm the cluster's
effective limit or validate other directives.
Review the resulting script, including the effect of your shell settings.

When planning a BIDS or tabular run with a plain SSH host, omit `--role`
and `--config`. These options require an SSH profile selected with
`--profile` or through configured defaults. Use unquoted keys in SSH profile
YAML and define each key once per mapping. Different profiles can each
have a `host` key. Quote `host`, `ssh_config_host` and `user` values that
YAML would read as numbers, Booleans or null. Use a port from 1 to 65535,
written as an integer or quoted decimal digits.

For staging, use a hostname, IPv4 address or SSH alias. A plain
`ssh_host` can also use `user@host`. Set a custom port in the profile's
`port` field. Keep colons out of the host because rsync uses a colon
to separate the host from the remote path. For IPv6, use an SSH alias.

With an SSH host or a resolved profile, `rp run slurm` records
`hpc.commands_sha256` for the rendered commands, effective SSH connection
and applicable exclusion rules. A selected profile must resolve locally
at planning time. With only the remote paths configured, you can inspect
a plan offline. Configure an SSH host or profile and replan with a fresh
ID before authorizing a transfer. For
[paired tabular plans](../analysis-workflows.md#slurm-tabular-training-and-evaluation-plans),
regenerate both runs.

For all three submission workflows, configure an SSH connection and
absolute POSIX paths for the remote workspace and any separate artifacts
root before planning. For a new BIDS submission, `run submit` requires
an SSH host or a locally resolved profile before `--discover` writes a
batch. Use named directories below `/`, with letters, digits
and `/._-+@` only. Avoid `..` components, repeated separators and trailing
slashes. With a fresh ID, `run submit` creates a local plan. Adding
`--execute` on that first call also stages and submits immediately. To
review it first, omit `--execute` and authorize the saved ID later.
`rp run submit --execute` requires an explicit `--run-id`. A preview
without an ID generates one from the time. Use the ID it prints.

- For BIDS, use `--discover` only on the first call. Omit it when
  authorizing a saved ID. Omitted options keep the reviewed settings,
  including the batch, filters and SSH profile. Explicit options must
  agree. You can also submit a reviewed BIDS `run slurm` ID directly with
  `run submit ... --execute` if `work/`, `logs/` and `outputs/` are empty
  and there is no `hpc/` directory.
- For tabular analysis, start with `run submit` and repeat the same
  project, analysis and connection options when adding `--execute`.

Only a planned, jobless SLURM run is eligible. Keep plans created by
`rp run submit` on that route. If a plan lacks reviewed commands, uses
relative remote paths or came from `--dry-run`, check local status,
scheduler jobs and remote files before replanning with a fresh ID. Do the
same if a claim remains or a transfer fails.

### Submit a notebook to SLURM

Use `rp hpc notebook submit` for unattended execution. Configure an absolute
remote workspace path. Remote artifacts default to `artifacts/` under that
workspace. Use an absolute path for a separate remote artifacts root.
Make the notebook, its inputs, Jupyter and nbconvert available on the
cluster first. The command streams only the job script. It cannot verify
the remote notebook, data or tools.
Set `PROJECT` and `PROFILE` to your overlay and SSH profile names.

```bash
rp hpc notebook submit --project "$PROJECT" --profile "$PROFILE" --run-id notebook-01
```

Review `submit.sbatch` and `notebook-plan.json` in the printed local
directory. Repeat the command with `--execute` using the same site,
profile and effective settings. You can also include `--execute` on the
first call with a fresh explicit ID. A preview
without an ID prints a generated one. Supply that ID when authorizing the
plan. A `--dry-run` or a preview with relative remote roots is for inspection only.
Use a fresh ID with absolute roots to make an executable plan.

The project supplies the default notebook, which may exist only remotely.
To override it, select one `.ipynb` file with `--notebook`. If a relative
path matches different files under the workspace and the project, supply
an absolute path inside the workspace.
Quote names with spaces and avoid glob patterns. Use `--output-notebook`
for a single `.ipynb` filename without directories or format braces.
Use a positive integer for `--cpus` and a single plain value without
spaces for each of `--job-name`, `--mem` and `--time`.

Local and remote runs use `notebook-runs/<project>/<run-id>` under their
respective artifacts roots. With `--execute`, the SSH command reserves
a new remote run directory, writes the script and checks its byte count
with `wc -c` before calling `sbatch`. A length mismatch stops submission.
Matching lengths cannot prove identical contents. Check scheduler records and remote
outputs to confirm completion.

Preserve older notebook runs that contain only a script. For those runs
and for any interrupted or failed submission,
[check scheduler records and remote files](hpc-troubleshooting.md#uncertain-slurm-submission)
before choosing a fresh ID.

### Separate staging and submission

For a project plan created by `rp run slurm`, use `rp hpc stage`. The
standalone `research-hpc stage` command accepts only
[plain standalone runs](../../packages/research-hpc/README.md#staging-a-remote-run).
Use the original SSH host or profile. A preview for another profile or
a profile supplied to a plan without a target prints commands only.
Create a fresh SLURM plan with the intended connection before transferring.

A preview for the reviewed target prepares `hpc/stage/` and
`hpc/stage-plan.yaml` and changes the status to `stage-prepared`.
Use a separate run ID for inspections if you intend to use `rp run submit`.
Keep the run directory, scripts, inputs and transfer settings unchanged.
`--execute` authorizes the transfer, including local preparation if needed.
The following example assumes a matching planned run and the default
artifacts root. Run each line separately and inspect its result.

```bash
rp hpc stage --run-id "$RUN_ID" --execute
research-hpc submit --run-root "artifacts/runs/$RUN_ID" --execute
```

Only proceed to the second command after successful transfer and after
checking that the job has not already been submitted. It rechecks the
local stage and `hpc/transfer.json`, then sends the reviewed submission
command without repeating transfers. It requires both `staged` status
and the matching receipt. It checks the run-local payload without
rereading a table or unfiltered batch TSV outside the run directory.

If an older `hpc/stage-plan.yaml` lacks `submission_record`, check scheduler
records and the remote directory, then replan with a fresh ID. This
applies even if the plan lists the destination and has a transfer receipt,
or if you only prepared a local preview. Standalone submission also checks
saved preparation and submission commands before preview or execution.
Reconcile and regenerate plans with outdated commands, including workspace
plans that lack the occupancy check.

### Remote directories and transfer checks

Planning reserves no remote space. Only with `--execute` does `rp run submit`
or `rp hpc stage` reserve the remote run directory. The SSH command uses
plain `mkdir` without `-p` on that final directory. If it already exists or SSH loses the reply,
transfers stop. Keep the workspace outside the run. The workspace can
contain the run, but no shared file or directory transfer may target it,
an ancestor or a descendant. For example, keep the artifacts root out
of the provisioned `ops/` tree. Keep work, output and log directories,
including the parents of SLURM output and error files, at or below the
remote run directory. Use canonical absolute paths for each directory.

After a staging failure, [inspect the remote directory and scheduler
records](hpc-troubleshooting.md#remote-run-directory-or-transfer-failure)
before attempting another run. Review a fresh plan with a new ID after reconciliation if the saved
commands lack the current run, workspace and submission protections.

For a stage with a configured remote workspace, the command also reserves
`.rp-workspace-in-use` there before shared transfers. It first checks for
an existing reservation before creating the remote run directory. Concurrent
clients may pass that check together. Only one can acquire the workspace
and a losing client may leave a run directory behind. The reservation's
`run-<sha256>` child identifies the absolute remote run path. The generated
submission checks that the reservation belongs to that run. Keep it through
terminal scheduler state and until all processes using the workspace finish,
including any child jobs. Release it only after checking transfer, scheduler
and output evidence and deciding against any further submission for that run.
[Release or reconcile a workspace reservation](hpc-troubleshooting.md#remote-workspace-reservation).

The execute forms of `rp hpc sync workspace`, `rp hpc sync project` and
`rp hpc sync data` use the same reservation with a unique `sync-<id>` child
and release it after a successful sync. Use dedicated, disjoint workspaces
for parallel runs. Use the same canonical directory for provisioning
and execution. Keep shared stage transfers inside that workspace. Provision
external inputs separately. Do not overlap workspaces or alias their paths
through links or mounts. A data sync checks for existing reservations above
an external destination, but cannot lock another site's readers or writers.
Coordinate all use of external roots separately. Manual commands, notebooks and other clients can still change
shared files. Keep the inputs stable until every reader has finished.

The run transfer lists the reviewed manifest and SLURM script, plus
`execute.sh` for tabular workflows or the filtered TSV for a
filtered BIDS run. Shared exclusion rules do not apply to this file list.
For `rp run submit`, the staged manifest omits the local `submission_identity` that covers the
staged files. Keep these files and run controls free of links.

Before SSH and each shared push, staging checks that the resolved source
matches the planned file or directory type. Shared file pushes disable
recursion and copying links, devices and special files. If an older plan
lacks these safeguards, reconcile prior activity and replan with a fresh ID.

Shared transfers still use their own `--exclude-from` files under
`ops/sync/rsync/`. `exclude.txt` and the raw-dataset `exclude.neuro-bids.txt`
are required wherever selected. The built-in common, overlay and tabular/ML
defaults may be absent during scope selection. Explicitly declared filters,
`exclude.workspace.txt` and active temporary Git filters must exist and be
readable regular files. Empty files supply no rules. Review the rules for any
required code or data they might omit. Keep these files unchanged and free of
links. Repeat `--extra-exclude-file` to add several workspace filters in order.
Workspace sync stops if Git status fails in a marked checkout while Git
exclusions are requested, or an excluded Git path cannot be represented safely
as a literal rule. Separate staging checks project inputs and local controls
before and after transfer.
`rp run submit` checks the reviewed rules before shared transfers and rechecks the local batch
or table, scripts, manifest, staging files, commands and rules before
submission. Each planned transfer step must report success in order.
Checks cover local files at those points. Keep them stable until the transfer
finishes as rsync opens the rule paths after each local check. Local checks do
not evaluate filter patterns, verify remote contents or identify the host
behind an SSH alias.

`rp run submit`, `rp hpc notebook submit` and generated `research-hpc submit`
plans use `sbatch --parsable`. During execution, these commands reserve
a hidden `.<run-id>.job` directory beside the local run.
They save `intent.json` there before sending the
submission command and `acknowledgement.json` after a confirmed reply.
Keep the directory even if execution stops before dispatch. Its presence
blocks another stage or submission at that local run path, even after a
status reset. The ID can exist in other run directories. This protection
assumes all clients use the same persistent local
run storage and preserve its records.

For staged runs, the generated command creates `.submission-attempt` in the
remote run directory immediately before calling SLURM. If the entry already
exists, the command stops before a second scheduler call. Keep it if dispatch
or the reply is uncertain. Notebook submission instead reserves a fresh
remote run directory before streaming its script. Use the current generated
commands and preserve both local and remote evidence.

The `submitted` status records the acknowledged job ID and, when supplied,
the cluster. For runs with a manifest, live status and the proposed
cancellation command use that cluster when present. For notebook jobs,
use the site's scheduler tools. Acknowledgement confirms scheduler acceptance only.
Check execution and completion separately.
If the CLI reports `submit-uncertain` or loses the reply, [check the
scheduler and remote run](hpc-troubleshooting.md#uncertain-slurm-submission)
before considering another submission.

After local HPC setup, `rp hpc stage`, `rp hpc pull`, and `rp run submit preprocess bids` can usually omit
`--profile`, `--role`, and `--config`. Those defaults resolve from the selected local target, matching env
vars, and the default `secrets/hpc/ssh-profiles.yaml` lookup path.

Provider-neutral local starter:

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc setup \
      --target target-a \
      --user <ssh-user> \
      --host <login-host> \
      --remote-workspace-root /remote/workspace \
      --remote-artifacts-root /remote/workspace/artifacts \
      --ssh-config secrets/hpc/ssh-profiles.yaml \
      --targets-config secrets/hpc/targets.yaml \
      --set-default

env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    rp hpc validate --target target-a --project project-demo-bids

# SSH-active: contacts the selected host immediately.
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    rp hpc doctor --project project-demo-bids

env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc sync workspace

env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc sync project --project project-demo-bids

env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc sync data --project project-demo-bids
```

`rp hpc setup` writes ignored local defaults and an SSH-profile template. It
makes no network call and proves no credentials, reachability, scheduler,
storage, runtime, or data readiness. Generic setup does not inherit workspace
runtime defaults and writes no container root, module, account, or partition
unless the operator supplies it explicitly. Offline validation reports the
promotion policy as declared, not remotely verified; it does not prove
authentication, remote path existence, atomic promotion support, installed
software, quota, or data readiness.

For tabular projects, `rp hpc sync project` selects project and package sources,
and `rp hpc sync data` selects feature data.

Review the reported local plan files, sources, exclusions, and remote
destinations. Planning may write local manifests, plans, or status files, but
invokes no remote subprocess. Then repeat only the required commands with
explicit authorization:

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc sync workspace --execute

env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc sync project --project project-demo-bids --execute

env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc sync data --project project-demo-bids --execute
```

Use only the sync steps you need. The `--execute` form of `rp run submit preprocess bids` stages its own
run payload for a fresh remote, so `rp hpc sync workspace` is about broader workspace bootstrap rather than
a required submit pre-step for every run.

Minimal pull after setup:

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc pull --run-id demo-submit --execute
```

The full pull publishes to `artifacts/runs/demo-submit/hpc/pulled`.
Both `rp hpc pull` and `research-hpc pull` require the workspace's
`ops/sync/rsync/exclude.txt`. The separate profile command `research-hpc rsync`
accepts repeated `--exclude-file` options and has no implicit exclusion file.
With `--subpath` and no `--destination`, the files appear at that subpath
inside a fresh `hpc/pulled` tree. The command uses merge-oriented `rsync -az`
only in private staging. Before transfer, it tests native no-replace rename
on the destination filesystem using disposable directories.
After a successful transfer and local file checks,
it publishes the new tree. Plan output leaves run records untouched. Use
the CLI to execute so the transfer goes through private staging. Use a
canonical absolute remote run path and a literal subpath without wildcards.
For older manifests with a relative run path, verify the SSH login directory
and target before retrieval. For a `~/` source, follow the
[legacy retrieval instructions](hpc-troubleshooting.md#pull-outputs).
The execution report lists the local paths
created, including any reservation left after a publication failure. Keep the [sibling reservation](hpc-troubleshooting.md#pull-outputs)
beside the retrieved tree. Choose a fresh destination for each later pull.

Clearly labeled fMRIPost-AROMA example:

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp run submit preprocess bids --project project-demo-bids --discover --run-id aroma-demo
```

Inspect the rendered stage and submission plans and every reported local file. Then authorize the same
submission explicitly:

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp run submit preprocess bids --project project-demo-bids --run-id aroma-demo --execute

env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc status --run-id aroma-demo
```

This status is recorded local state only. Establish terminal scheduler state
separately before retrieval. For a recorded job, `rp hpc status --live`
queries `squeue` once over SSH. Empty output is ambiguous and the command
does not run `sacct`.

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    rp hpc pull \
      --run-id aroma-demo \
      --subpath outputs/fmripost_aroma \
      --destination /tmp/rp-hpc-downloads/fmripost_aroma \
      --execute
```

Inspect the retrieved inventory and check that it matches the intended
scheduler output. A successful pull has not atomically captured a changing
remote tree, and the CLI provides no end-to-end digest receipt. For
interrupted-transfer recovery and destination conflicts, see
[Pull Outputs](hpc-troubleshooting.md#pull-outputs).

Clearly labeled DeepPrep example:

```bash
rp project init bids-preprocess \
  --project project-demo-deepprep \
  --study-root "$STUDY_BIDS_ROOT" \
  --tool deepprep \
  --task-id exampletask \
  --remote-study-root "$STUDY_REMOTE_BIDS_ROOT"

rp batch discover bids \
  --project project-demo-deepprep \
  --batch exampletask \
  --subject-id 001 \
  --task-id exampletask
```

Verification checks the local selection and inputs first. A local error
can stop it before SSH. Otherwise it contacts the configured host for a
read-only check. Have credentials, host-key policy and any required MFA
ready.

```bash
rp hpc verify data \
  --project project-demo-deepprep \
  --batch exampletask \
  --subject-id 001
```

After reviewing the remote verification report, render the local submission
plan:

```bash
rp run submit preprocess bids \
  --project project-demo-deepprep \
  --batch exampletask \
  --subject-id 001 \
  --task-id exampletask \
  --run-id deepprep-demo-exampletask
```

Review the reported local plans, then repeat with explicit authorization:

```bash
rp run submit preprocess bids \
  --project project-demo-deepprep \
  --batch exampletask \
  --subject-id 001 \
  --task-id exampletask \
  --run-id deepprep-demo-exampletask \
  --execute
```

After independently establishing terminal scheduler success, retrieve the
focused result into a fresh private destination:

```bash
rp hpc pull \
  --run-id deepprep-demo-exampletask \
  --subpath outputs/deepprep_units/sub-001-exampletask \
  --execute
```

Local example:

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    RP_TEMPLATEFLOW_HOME=/tmp/rp-hpc-templateflow \
    rp run local preprocess bids --run-id demo-local --execute
```

HPC/script-generation example:

```bash
env PATH="/tmp/research-platform-venv/bin:$PATH" \
    RESEARCH_PLATFORM_ROOT="$PWD" \
    ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts \
    RP_HPC_PROFILE=target-a \
    RESEARCH_HPC_SSH_CONFIG=secrets/hpc/ssh-profiles.yaml \
    RP_REMOTE_WORKSPACE_ROOT=/remote/workspace \
    RP_REMOTE_ARTIFACTS_ROOT=/remote/workspace/artifacts \
    rp run slurm preprocess bids --run-id demo-slurm
```

This writes `/tmp/rp-hpc-artifacts/runs/demo-slurm/submit.sbatch` locally.
The run manifest records the planned remote helper paths as follows.

- `/remote/workspace/artifacts/runs/demo-slurm/outputs/fmripost-aroma-plan.json`
- `/remote/workspace/artifacts/runs/demo-slurm/outputs/run-fmripost-aroma.sh`

Command inventory, not a local verification script:

The test, validation, setup, and non-execute plan forms below are locally
testable, though some write reported local control files. Every `--execute`
form is external-runtime behavior. `rp hpc verify data` is also SSH-active even
without `--execute`. Do not run this block end to end as a beginner checklist;
use only reviewed commands appropriate to the configured site.

```bash
python3 packages/research-core/tests/unit/test_cli.py
python3 packages/research-hpc/tests/unit/test_hpc_helpers.py
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp config validate
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" rp project init bids-preprocess --project project-demo-bids --study-root /data/studies/demo-bids --derivative-root /data/studies/demo-bids-derivatives/deepprep-bold --tool fmripost_aroma
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp batch discover bids --batch demo_discovered
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp run plan preprocess bids --run-id demo-plan
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" rp hpc setup --target target-a --user <ssh-user> --host <login-host> --remote-workspace-root /remote/workspace --remote-artifacts-root /remote/workspace/artifacts --ssh-config secrets/hpc/ssh-profiles.yaml --targets-config secrets/hpc/targets.yaml --set-default
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" rp hpc validate --target target-a --project project-demo-bids
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc sync workspace
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc sync workspace --execute
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc sync project --project project-demo-bids
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc sync project --project project-demo-bids --execute
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts RP_REMOTE_WORKSPACE_ROOT=/remote/workspace RP_REMOTE_ARTIFACTS_ROOT=/remote/workspace/artifacts rp run submit preprocess bids --project project-demo-bids --discover --run-id demo-submit
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts RP_REMOTE_WORKSPACE_ROOT=/remote/workspace RP_REMOTE_ARTIFACTS_ROOT=/remote/workspace/artifacts rp run submit preprocess bids --project project-demo-bids --run-id demo-submit --execute
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc sync data --project project-demo-bids
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc sync data --project project-demo-bids --execute
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc verify data --project project-demo-bids --profile target-a
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc status --run-id demo-submit
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc pull --run-id demo-submit --execute
env PATH="/tmp/research-platform-venv/bin:$PATH" RESEARCH_PLATFORM_ROOT="$PWD" ARTIFACTS_ROOT=/tmp/rp-hpc-artifacts rp hpc pull --run-id demo-submit --subpath outputs/fmripost_aroma --destination /tmp/rp-hpc-downloads/fmripost_aroma --execute
```
