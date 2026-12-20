# research-core

`research-core` provides the integrated `rp` command, workspace and project
configuration, orchestration, and generic run-lifecycle services.

## Current status

This is an unreleased `0.1.0a1` source-checkout alpha for Python 3.11 and 3.12.
`rp` is the primary integrated user interface. The underlying Python modules are
package-level interfaces, not a stable unified Research Platform SDK.

Support is bounded by the
[capability matrix](../../docs/capabilities.md). Command presence or plan
rendering does not establish that a workflow is runnable.

## Responsibilities

`research-core` owns:

- workspace and project configuration;
- generic path and reference resolution;
- the top-level `rp` CLI;
- reviewed-plan composition and identity;
- generic manifests, provenance, and run-state concepts;
- the bounded local tabular transaction;
- thin orchestration over behaviour owned by other packages.

It does not own:

- table backend behaviour, which belongs in `research-io`;
- preprocessing, statistics, or MVPA mathematics, which belong in
  `research-analysis`;
- estimators and metrics, which belong in `research-ml`;
- BIDS or neuroimaging semantics;
- low-level SSH, transfer, scheduler, or remote-safety mechanics.

The direct `research-hpc` dependency supports CLI composition. It does not make
the complete remote lifecycle supported. `research-core` also depends on
`research-utils` for text helpers and YAML writing.

The internal `_run_planning` module composes resource plans, run paths,
commands, manifests and SLURM script bytes from resolved context. It reads
configuration-owned planning material and raises `RunLifecycleError` for
invalid run plans. Callers handle argument parsing, run reservation,
publication and execution separately.

For internal Python clients, `statistics_planning.plan_configured_statistics`
renders a configured tabular analysis from a resolved project context. This
example requires `research-analysis`, a project with
`config/analysis/summary.yaml` and its input table.

```python
from research_platform.core.hpc_projects import build_project_hpc_context
from research_platform.core.statistics_planning import StatisticsRequest, plan_configured_statistics

context = build_project_hpc_context("my-study", root=".", environment={"TABLE_PATH": "data/summary.tsv"})
plan = plan_configured_statistics(StatisticsRequest("summary", "plan", "review"), context=context)
```

The project record and bundle loaders and the project and workspace HPC
context builders accept `root` and a keyword `environment`. The root takes
precedence over `RESEARCH_PLATFORM_ROOT`. A supplied mapping replaces process
settings, including when empty. Its values take precedence over project and
target defaults. Pass only the variables needed by the request. Without a
mapping, the loaders use process settings and deliberately initialized local
defaults from the selected workspace. Workspace selection happens before
target defaults are applied. The loaders leave the process environment
unchanged and return an empty `hpc_target.skipped_env` mapping when a target
is selected. Callers that relied on loading a project to set process-wide
target defaults or report skipped values must call
`apply_hpc_target_defaults` explicitly. Its report can contain caller values.

A complete loaded bundle retains its workspace root and settings for
validation, summaries and BIDS path resolution. A complete project context
retains settings for later adapter data-root, table and SSH profile expansion.
An explicit mapping keeps the effective request values. With an implicit
environment, effective values for target keys stay bound and other variables
come from the current process, subject to workspace-local defaults. Profile
lookup uses the selected workspace for its default configuration file.

Ordinary dictionary copies preserve the private settings binding. Treat the
whole bundle or context as sensitive and keep it in memory. The binding
does not support JSON serialization or pickling. Pass the complete object
to helpers that accept it. Detached project or analysis mappings, inline
root declarations and individual root specifications carry no binding.
Their scalar expansion uses the active scalar scope, then the current
process environment when that scope expires. Process conventions such as
the current working directory and home-directory expansion still apply.

For portable site configuration, use absolute local paths, including values
supplied through `${NAME}`. The Python `run_mvpa` operation with an explicit
`environment` refuses leading `~` in its local workspace, project, target
configuration and analysis roots. Workspace-relative paths keep their usual
anchors. With an omitted environment, home-relative paths use the process home.

The configured statistics planner supports `plan`, `local` and `slurm`
rendering. Supply the resolved context with absolute `Path` values for
`workspace_root`, `project_root` and `paths.artifacts_root`, a `project`
mapping with a nonblank `name`, and a `compute` mapping. SLURM rendering also
requires `paths.ops_root` as an absolute `Path` and a remote workspace or
artifacts root in `compute.slurm`.
Present compute sections and optional settings used by the planner must have
the expected mappings and values.

The returned plan contains the manifest before publication, command, script
bytes, table path and digest of the opened table snapshot. Each access to
`plan.manifest` or `plan.command` returns a fresh, independently mutable
dictionary or list. Editing these values leaves the plan and its identity
intact. The operation performs no file writes or remote contact. Environment
placeholders in the analysis specification are expanded only in `input_table`.
Analysis names and explicit connection values must be nonempty text without
outer whitespace or control characters. Connection overrides require `slurm`
mode, roles are `login` or `robot`, and `dry_run` is a boolean. Invalid names
raise `ScaffoldNameError`, and invalid planning inputs raise
`RunLifecycleError`. The managed CLI remains responsible for run identity,
persistence, execution and recovery, including rechecking reviewed inputs.
This is an internal application operation.

## Configuration files

Core reads an indented YAML subset and JSON-style documents. Define each
key once per mapping, even when repeating the same value. Separate list
items can reuse a key. Floating-point numbers must be finite and nonzero
values must remain nonzero after conversion. Use decimal notation in
indented YAML, where exponent notation is read as text.

## Source-checkout use

Follow the repository [quickstart](../../docs/onboarding/quickstart.md) to build
a coordinated environment. The packages are not currently published on PyPI
and should not be treated as independently versioned public services.
See [matched package revisions](../../docs/onboarding/local-dev.md#keep-package-revisions-matched)
for compatibility checks, upgrades and rollback.

After activating the source-checkout environment:

```bash
rp --version
rp config validate --project project-pilot-tabular
```

## Tested local tabular transaction

Preprocessing and training plans require `research-analysis` and `research-ml`.
Core hashes the same table bytes that Analysis checks for valid rows, finite
predictors and a feasible binary split. Training plans also check the model
settings and record the chosen `models.default.positive_label`. The exact
labels `0` and `1` default to positive class `1`. Other pairs require an
explicit text label. Evaluation uses the class mapping in the saved model.

Set `preprocessing.objective` and `preprocessing.unit_column` in
`config/preprocessing.yaml` before planning. The pilot uses `new_groups`
with `level_id`. For `independent_rows` each ID must occur once. Evaluation
uses the original training settings, including the seed and test fraction,
and verifies row-weighted accuracy and fixed-prediction uncertainty against
the reviewed inputs.

The checked-in synthetic tabular workflow is the primary runnable `rp` example:

```bash
rp batch show \
  --project project-pilot-tabular \
  --batch toy_binary_logreg

rp run local preprocess tabular \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id package-doc-example \
  --dry-run
```

The dry run reserves the run identity and writes reviewable planning material
beneath `artifacts/runs/package-doc-example/`; it does not execute the
preprocessing workflow. After reviewing the unchanged plan, the same request
can make its one allowed transition to execution:

```bash
rp run local preprocess tabular \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id package-doc-example \
  --execute
```

The transaction consumes the selected project and batch configuration plus the
checked-in synthetic feature table. A successful execution atomically publishes
this exact output set beneath the run:

- `outputs/split.json`;
- `outputs/prep.json`;
- `outputs/features.tsv`;
- `outputs/transaction-manifest.json`.

After the atomic rename, Core verifies the final directory and files again
before recording `succeeded` and `transaction_manifest_sha256` in `status.yaml`.
The local CLI reports the absolute final paths by logical name in `outputs`.
Local execution requires an unchanged plan with no existing execution claim
or scheduler attempt. Core creates its own claim and checks that it remains
empty and belongs to the run. It rechecks the control files before launch and
promotion, then checks both the current and staged status before replacement.
It compares file identities, sizes and modification and change times across
the final status sync to detect changes to verified inputs and outputs.
These checks assume a cooperative workspace. They cannot prevent concurrent
writes or changes after the checks finish.

Local evaluation requires a successful local training transaction for the
same project and batch. Keep the original input table and the exact bytes
of the training batch manifest. The training status
records the SHA-256 digest of `outputs/transaction-manifest.json`, the receipt
for the published outputs. Preserve older runs missing this digest or runs
with conflicting records, including any claim or scheduler attempt. Check
for active work before training again under a new run ID.

The manifest records byte sizes and TSV row counts as integers. Each local
verification reads and hashes the files again. Within one command, Core can
reuse only the column names and row count of a successfully parsed TSV with
the same SHA-256 digest, byte length and parser limits. It checks the expected
header each time and reparses JSON files on every check.

JSON files and JSON arrays or objects in TSV cells reject duplicate keys,
non-finite numbers and nonzero numbers that round to zero. Plain TSV text
such as a numeric-looking identifier remains text.

Fresh BIDS and tabular plans require a filesystem that supports hard links
and directory sync. An existing `.<run-id>.job` beside the run directory
reserves that ID for a prior submission attempt. New plans create scripts
and the manifest exclusively, then write the initial status last. Wait for
the command to succeed. A visible `status.yaml` can precede directory sync
and final checks.
If a local command reports uncertain completion, preserve the status,
outputs and any temporary files it lists, even if `succeeded` is visible.
If publication stops partway through, preserve the directory and any
execution claim. Check local processes and scheduler jobs before using a
fresh run ID. Never delete a claim to force a retry. Run material under
`artifacts/` stays noncanonical. Canonical publication requires a separate
workflow-specific policy.

## Runtime plan commands

Load generated BIDS plans with `load_runtime_plan`. Each workflow step
needs a `unit_id`. Several steps may share a unit. Each unit repeats its
steps in order with the exact arguments, environment and metadata. Its
positive integer `step_count` must equal the number of steps in the unit.
Units may appear in a different order from the first occurrence of their
steps. Marker paths must match the tool and unit under
`<output_root>/runtime-plan-markers/`. Core checks the whole plan before
unit selection. These checks establish internal consistency only. Review
the plan against the intended manifest and inputs before use.

Managed BIDS pipeline scripts also require a registered adapter, the
run manifest, the batch it names and an empty `outputs/` at first use
except for required DeepPrep BOLD-only Recon inputs.
Run SLURM plans in the projected workspace with the staged `submit.sbatch`.
For a remote run outside the workspace, supply its exact `--plan-path`
to `--plan-only`. Dry runs permit only `--plan-only`.

The first invocation creates `runtime-review.json` beside the manifest.
Even on a dry run, `--plan-only` can write that review, the plan, command
preview and tool files such as designs or filters. It launches no workflow
commands and writes no success marker.

Subsequent invocations check the manifest, batch digest, plan, executable
preview and selected unit controls. Planning and aggregation check all units.

### Local BIDS completion

For `rp run local` with `--execute`, wait for the CLI to finish. A successful
run requires Snakemake to exit zero for the reviewed command and Core to
verify the aggregate, unit receipts and minimum products through the final
status update. These checks use simulated processes in the test suite.
Inspect tool logs, reports and the scientific results separately.

Keep the generated `status.yaml` with the local run. The runner binds the
active state at first review, either `running` during local execution or
`planned` for direct use of a non-dry local plan. Direct scripts do not
publish CLI success. A missing or failed status, scheduler attempt, job ID
or conflicting execution claim blocks local work. A `succeeded` run can
only verify evidence or recover a missing aggregate. If interrupted or
unsure about status persistence, preserve the run, check processes and
logs, and use a fresh run ID after reconciliation.

Use the generated work directory and paths together. Both workflow targets
recheck the aggregate even when its file exists. Avoid rerunning Snakemake
directly against prior work. It can remove earlier declared outputs before
the runner can check them. If configuration parsing changes a path (for
example at a space followed by `#`), choose an unambiguous location and
plan a fresh run.

### Managed BIDS receipts

The runner creates an exclusive `*.attempt.json` before preparation and
before each unit. It records success in the corresponding JSON marker,
including when preparation requires no command. Independent units can
run concurrently after preparation. Repeating a successful request
rechecks its receipts without launching the commands again. For a partial
run, the full runner verifies existing work before launching any units
that have never started.
If only the aggregate receipt is missing, `--aggregate-only` can create
it without launching a tool. It requires matching preparation and unit
receipts and unchanged products for the whole plan.

Keep the review, attempts, markers and products together. An attempt
without a matching success receipt may have failed or been interrupted.
Check the processes, scheduler and logs before proceeding.
Preserve the run and use a fresh run ID after reconciliation. Never delete
an attempt to force a retry. Older reviews and count-only markers also
require a fresh run ID.

Each child must exit successfully and create its declared products at
previously unused paths. The runner checks nonempty single-link regular
files and records device, inode, size, modification time and change time.
It also checks concrete image files. For registry references or paths
with shell variables it can verify only the configured command and
process result. Check the actual image separately.

Use a trusted POSIX filesystem with stable directories and consistent
metadata across workers. The runner checks marker contents. A timestamp
change alone can still affect workflow scheduling. Changes to product
timestamps or different file identities across nodes can cause refusal.
Coarse timestamps can hide changes. The checks do not authenticate files,
hash entire volumes, or establish scientific correctness. Check logs,
reports and results independently.

Core checks the full sequence of commands and explicit environment overrides
for each call to `execute_runtime_plan_steps` before starting a process.
Each command inherits the process environment at launch. Execution stops
on launch failure, missing or mismatched process arguments, or any status
other than integer zero. A success message in the log cannot override a
later failure. Check the expected products and reports separately.

## Evidence

The bounded contracts are exercised by:

- [`test_tabular_transaction_cli.py`](tests/unit/test_tabular_transaction_cli.py);
- [`test_tabular_output_transaction.py`](tests/unit/test_tabular_output_transaction.py);
- [`test_tabular_transaction_review_regressions.py`](tests/unit/test_tabular_transaction_review_regressions.py);
- [`test_cli.py`](tests/unit/test_cli.py);
- [`test_runtime_plan.py`](tests/unit/test_runtime_plan.py),
  [`test_runtime_plan_identity.py`](tests/unit/test_runtime_plan_identity.py) and
  [`test_runtime_runner.py`](tests/unit/test_runtime_runner.py).

## Limitations

- Only the capability-matrix examples have their stated support status.
- Generic workflow recipes and many command families are validation or planning
  surfaces, not execution claims.
- Core does not add BIDS, neuroimaging, scientific-model, or HPC semantics.
- Local tabular transaction guarantees do not extend to remote execution.
- No stable high-level Python SDK, HTTP API, or supported graphical application
  is claimed.

See the [repository overview](../../README.md),
[architecture](../../ARCHITECTURE.md),
[quickstart](../../docs/onboarding/quickstart.md), and
[tabular guide](../../docs/analysis-workflows.md#tabular).
