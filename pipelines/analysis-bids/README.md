# analysis-bids

> **Alpha status — Experimental or external-runtime.** This pipeline has real
> planning and orchestration code, but the public repository does not contain
> an executable end-to-end BIDS analysis dataset or accepted live-runtime
> evidence.

This directory provides generic BIDS analysis orchestration. The current
implemented path is first-level FSL FEAT: the pipeline loads a reviewed run
manifest, asks the registered adapter to build a runtime plan, fans out plan
units, and aggregates completion markers.

Before execution, each FEAT unit must match its steps, count and planned
marker path. If any unit is inconsistent, build a fresh plan in a new
run and review it against the intended inputs.

Each step declares `expected_products` relative to its `.feat` directory.
Runtime planning requires that directory to be absent. Keep
`overwrite.results: false`. Use a fresh run ID for existing results.
In direct adapter calls, an identical unlinked `.fsf` may be reused. Updating a different design
requires `overwrite.design: true` and fresh plan and preview paths. Retire
any earlier plan referencing the same design before updating it. Neither
setting permits replacing results.

Start the managed runner with empty `outputs/`. It records
`runtime-review.json` beside the run manifest and checks the batch,
JSON plan, executable command preview and selected designs before use
and before writing success markers. Dry runs permit only `--plan-only`.
Even on a dry run, this action can write the plan, preview, designs and
review without running FEAT or writing a success marker. Each successful
unit must create the declared products as fresh, nonempty regular files.
`--aggregate-only` rechecks all unit and preparation receipts and the
recorded product metadata before marking the run complete.
The default `bids_analysis` target repeats this check even if the final
marker exists. Keep the generated work directory and run paths together.
Use a fresh ID after failure. Rerunning Snakemake on an existing run can
remove earlier outputs before the runner checks them.
These local workflow receipts cannot establish a terminal scheduler
state or scientific validity. Check the job status and results separately.

The managed runner rechecks each selected BOLD file, its timing
sources, EVs and any supplied confounds. It repeats timing resolution
and checks for competing FSL image names without rediscovering runs.
Keep these files and paths stable on the execution host.

Keep the review and controls together. Preserve incomplete or older
runs and choose a fresh run ID for changes.
See [runtime plan and command preview](../../packages/research-neuro/README.md#runtime-plan-and-command-preview)
for file permissions and recovery limits.

Keep each `*.attempt.json` with its marker. After a failed or interrupted
attempt, reconcile any running jobs and use a fresh ID. Repeating a
verified success leaves the results in place. Read the
[receipt limits](../../packages/research-core/README.md#managed-bids-receipts)
and check the actual image and FEAT results separately.

Ownership remains separated:

- `research-core` owns the generic `analysis` action, manifests, and CLI;
- `research-neuro` owns FEAT selection, validation, FSF authoring, and command
  rendering;
- `research-hpc` owns generic remote transfer and scheduler mechanics; and
- this directory owns the Snakemake workflow, profiles, and thin runner.

Actual execution requires user BOLD data, the configured EV inputs and any
required confounds, Snakemake, FSL or a reviewed container runtime, and site
configuration for SLURM use. The public BIDS fixture contains metadata and
placeholders rather than those executable inputs. Planning and automated
adapter tests therefore do not establish supported local or remote FEAT
execution.

See the [capability matrix](../../docs/capabilities.md), the
[analysis workflows guide](../../docs/analysis-workflows.md#bids-first-level-feat), and
[ADR-0008](../../docs/decisions/ADR-0008-analysis-action-and-first-level-feat.md).
