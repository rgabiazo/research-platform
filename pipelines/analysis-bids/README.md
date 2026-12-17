# analysis-bids

> **Alpha status — Experimental or external-runtime.** This pipeline has real
> planning and orchestration code, but the public repository does not contain
> an executable end-to-end BIDS analysis dataset or accepted live-runtime
> evidence.

This directory provides generic BIDS analysis orchestration. The current
implemented path is first-level FSL FEAT: the pipeline loads a reviewed run
manifest, asks the configured adapter to build a runtime plan, fans out plan
units, and aggregates completion markers.

Before execution, each FEAT unit must match its steps, count and planned
marker path. If any unit is inconsistent, build a fresh plan in a new
run and review it against the intended inputs.

Each step declares `expected_products` relative to its `.feat` directory.
Runtime planning requires that directory to be absent. Keep
`overwrite.results: false`. Use a fresh run ID for existing results.
An identical unlinked `.fsf` may be reused. Updating a different design
requires `overwrite.design: true` and fresh plan and preview paths. Retire
any earlier plan referencing the same design before updating it. Neither
setting permits replacing results.

When the FEAT adapter builds a plan again, it requires byte-for-byte
matches for the existing JSON plan, command preview and designs. The
runner loads a saved plan without repeating those checks. Use a new
run ID if any of these files has changed or is missing.
See [runtime plan and command preview](../../packages/research-neuro/README.md#runtime-plan-and-command-preview)
for file permissions and recovery limits.

The runner can skip container preparation when a preparation marker
exists. Check the actual image and expected FEAT outputs separately.
Process exit checks cannot establish whether an earlier marker is current.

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
