# Architecture

Research Platform is a CLI-first, multi-package Python research software
platform for reproducible tabular and BIDS-oriented workflows. This
source-checkout alpha keeps reusable code, orchestration, project configuration,
canonical data, and run-specific outputs in one coordinated workspace with
explicit ownership boundaries.

## Purpose

Research Platform is for labs running neuroimaging/BIDS and statistics or ML
workflows on their own computing, from research software engineers to
researchers without a coding background. The `rp` command is a thin layer over
the packages, which hold the behaviour, so a later interface can reuse them.
Every environment-specific value (scheduler account and partition, host,
remote roots, data root, study) comes from a project or site configuration file
or an environment variable, each with a checked-in example
(`project/project-template`, `ops/sync/ssh/targets.example.yaml`,
`ops/slurm/cluster_configs/cluster.example.yaml`). SLURM and rsync over SSH,
driven from a local workstation, are the only supported scheduler and transfer
tool, and neither has live-cluster validation.

This document explains the current structural boundaries and intended dependency
direction. It does not expand support beyond the evidence recorded in the
[capability and support matrix](docs/capabilities.md).

## System at a glance

The source checkout is one coordinated workspace. Its components have clear,
separately owned responsibilities, but they are directories in the current
repository rather than separate repositories.

| Path | Role |
| --- | --- |
| `packages/` | Installable Python packages containing reusable behaviour and package-level interfaces |
| `pipelines/` | Workflow orchestration that combines package behaviour with workflow engines, external tools, containers, and execution profiles |
| `project/` | Thin project overlays containing reviewed configuration, manifests, notebooks, reports, and light integration code |
| `datasets/` | Approved canonical inputs and reusable derivatives |
| `artifacts/` | Run-scoped, noncanonical plans, outputs, diagnostics, and recovery evidence |
| `ops/` | Development environments, CI, containers, synchronization, scheduler support, and operational guidance |
| `secrets/` | Ignored local credentials and connection settings that must never be tracked |
| `scratch/` | Disposable local working space that is not part of a reproducible result |
| `docs/` | User guidance, capability status, architecture, decisions, and contributor documentation |

Package code provides reusable behaviour. Pipelines orchestrate that behaviour.
Project overlays select data and scientific configuration. Datasets and artifacts
record different stages of the data and output lifecycle.

## CLI and programmatic use

`rp` is the primary integrated user interface. It coordinates project setup,
configuration validation, planning, and the bounded workflows listed in the
capability matrix. Package-specific commands remain available for advanced or
specialized work.

Reusable workflow decisions belong in their owning modules, outside CLI
handlers unless a specific reason is documented. Apply this convention to
new behaviour and when changing existing consequential decisions. Keep each
change scoped to the behaviour under review. Use explicit requests and results,
with distinct inspection, persistence, remote contact, execution, and recovery
responsibilities as described in
[ADR-0026](docs/decisions/ADR-0026-reusable-application-operations.md).

The underlying packages contain importable modules and package-level interfaces.
Those interfaces have package-specific maturity and compatibility expectations;
together they are not one frozen unified SDK, and no stable high-level platform
SDK is currently claimed.

No HTTP API currently exists. The repository does not provide a supported
dashboard, Streamlit application, desktop client, or other graphical product.

### Where to find workflow decisions

Use these source locations when tracing or changing the corresponding behaviour.
Underscore-prefixed names identify private implementation details for developers.

| Task | Source locations |
| --- | --- |
| Managed MVPA readiness, planning and execution | [Core CLI](packages/research-core/src/research_platform/core/cli.py) `_handle_analysis_mvpa_doctor`, `_handle_analysis_mvpa_plan` and `_handle_analysis_mvpa_run` share `_admit_mvpa` in [mvpa_run.py](packages/research-core/src/research_platform/core/mvpa_run.py). The run handler and Python `run_mvpa` share `_run_mvpa_for_project`. |
| Exact analysis bundle and named input selection | Core CLI `_handle_analysis_bundle_doctor` and `_handle_analysis_bundle_plan` use `_resolve_analysis_bundle` in [_analysis_inputs.py](packages/research-core/src/research_platform/core/_analysis_inputs.py), shared with managed MVPA. |
| Tabular run planning and execution | Core CLI `_handle_run_plan`, `_handle_run_local` and `_handle_run_slurm` dispatch through `_plan_run`. `_plan_tabular_run`, `_render_tabular_plan`, `_load_tabular_input_run`, `_inspect_tabular_reviewed_plan` and `_finalize_tabular_run` still contain planning, evaluation-input, run admission and transaction decisions. Configured statistics planning uses `plan_configured_statistics` in [statistics_planning.py](packages/research-core/src/research_platform/core/statistics_planning.py) and shares Core's CLI finalization. |
| Association source and QC | [Analysis tabular_associations.py](packages/research-analysis/src/research_platform/analysis/tabular_associations.py) owns `inspect_tabular_association_row_source` and `run_tabular_association_qc`. |
| Association modelling and design | The same Analysis module owns `run_tabular_association_correlations`, `run_tabular_association_adjusted`, `run_tabular_association_repeated_measures_design_qc` and `validate_tabular_association_model_result_rows`. The latter two cover design QC and supplied results respectively. |
| Association multiplicity and publication | The same Analysis module owns `run_tabular_association_multiplicity` and `build_tabular_association_publication_tables` for in-memory correction and publication-table handoff. |

## Component ownership

| Package | Owns | Does not own or imply |
| --- | --- | --- |
| `research-core` | Workspace and project configuration, generic path and reference resolution, orchestration, reviewed-plan composition, generic run lifecycle concepts, generic provenance and manifests, the top-level `rp` CLI, and thin wrappers around behaviour owned elsewhere | BIDS or neuroimaging semantics, tool-specific scientific validity, or low-level SSH, rsync, SLURM, and remote-safety mechanics |
| `research-io` | Generic tabular reading, writing, inspection, merge, cleaning, format support, and dataframe backend adapters | BIDS layouts, neuroimaging behaviour, or split-aware train/test semantics |
| `research-analysis` | Split manifests and strategies, leakage-safe preprocessing, generic statistics and associations, publication-table handoffs, and protocol-neutral MVPA/RSA mathematics and contracts | Image extraction or project-specific scientific decisions |
| `research-ml` | Estimators, model helpers, metrics, and supported classification and regression behaviour | Protocol-neutral crossnobis and RDM mathematics, which remain analysis concerns |
| `research-bids` | BIDS entities, traversal, discovery, event-table behaviour, portable BIDS paths, and derivative naming semantics | Neuroimaging-tool execution, HPC mechanics, or generic statistical analysis |
| `research-neuro` | Neuroimaging adapters and semantics, including DeepPrep, fMRIPost-AROMA, FEAT, NIfTI utilities, ROI behaviour, image and pattern extraction, and neuroimaging-specific MVPA inputs | Ownership of an adapter does not mean its execution path is currently supported |
| `research-hpc` | The provider-neutral implementation home for target configuration, SSH, rsync, SLURM, remote readiness, safety primitives, claims, receipts, staging, cancellation, retrieval, quarantine, recovery, no-overwrite publication mechanics, and remote lifecycle behaviour where implemented | Ownership does not mean that the complete remote lifecycle is implemented, accepted, or supported |
| `research-viz` | Reusable visualization and reporting specifications, rendering primitives, figures, tables, and report outputs | A checked-in dashboard product or a general project-level reporting workflow |
| `research-utils` | Stdlib-only helpers for writing files safely: atomic text writes, file hashing, output-path checks, and the YAML writer | Domain semantics, numerical code, or anything that imports another research package or a third-party library |

Package ownership identifies where behaviour belongs. It does not by itself make
that behaviour a supported public workflow.

## Dependency direction

The architecture uses stable ownership rules rather than treating the workspace
as one unrestricted import graph:

- Shared packages must not depend on project overlays or apps.
- Project overlays configure reusable behaviour and remain thin; they do not
  become alternate homes for package logic.
- Pipelines orchestrate packages and external tools. Scientific and operational
  semantics remain in their owning packages.
- Every package may use its own modules and Utils. Core may also orchestrate
  HPC, Analysis and Neuro. Analysis may use ML. Neuro may use BIDS and
  Analysis ([ADR-0024](docs/decisions/ADR-0024-bids-below-neuro.md)). These
  are the general sibling dependencies permitted in package source. Other
  sibling imports require a specific reviewed contract.
- Utils uses only its own modules and the standard library
  ([ADR-0025](docs/decisions/ADR-0025-research-utils-leaf-package.md)).
- Reusable modules cannot import CLI, entry-point or `__main__` modules.
  CLI adapters may call reusable operations, and Core's installed entry point
  may delegate to its CLI. Rendering a command for later execution does not
  load its CLI module.
- Core's initialization and lower contracts (`runtime_plan`, `manifests`,
  `bids_batches`, `compute`, `version`, `container_runtime`, `config_values`)
  must load independently of application operations and other packages except
  Utils. `config`, `paths` and `run_lifecycle` have additional counted imports
  for workspace discovery, adapter validation and durable attempt evidence.
- Core's `config_values` provides environment substitution and parsing checks
  using only the standard library. Runtime plan decoding uses these checks
  independently of workspace discovery and application configuration.
- Core's `runtime_plan` provides checked preview steps, canonical plan JSON
  bytes and lexical Unicode path comparison for Neuro runtime controls. Neuro
  owns shell rendering, platform path aliases, filesystem identity checks and
  control publication. Runtime plan execution validates its own inputs.
- Neuro may depend on BIDS-owned entities, portable paths, and naming
  contracts. BIDS must not depend on Neuro-specific types or scientific
  semantics.
- HPC remains independent of BIDS and neuroimaging scientific meaning. It owns
  provider-neutral remote mechanics and safety contracts.
- Generic Analysis contracts remain separate from image and pattern extraction
  owned by Neuro.
- Application or product assembly may compose packages without making every
  package depend on every other package.
- Third-party library objects should not become the platform's public
  compatibility boundary unintentionally. Adapters should translate them into
  package-owned contracts.

The [import boundary tests](ops/tests/test_import_boundaries.py) enforce this
direction for absolute, relative and ordinary `importlib` and `builtins`
dynamic imports, along with private sibling symbols, distribution dependency
declarations and the built-in tool adapter references. Static analysis covers
those import forms without evaluating arbitrary runtime code. The tests count
permitted Neuro imports of Core's checked runtime preview, encoding and path
key, and the configuration value resolver. Temporary counted dependencies
document the reason and retirement condition for remaining container, runtime
table, registry and lifecycle coupling. Both types of allowance name the
importing file and imported symbol.
Remove unused allowances when an edge disappears. Core's configured adapter
loader is the single counted unresolved import call. Fresh source-only import
tests check that lower contracts and selected application operations load from
their owning source roots without loading CLI modules.

## Package boundaries

- BIDS and neuroimaging code belongs in `research-bids` or `research-neuro`,
  not in `research-core`.
- HPC and remote-execution code belongs in `research-hpc` and `ops/`.
- Within `research-io`, only `dataframe/polars_ops.py` and
  `dataframe/pandas_ops.py` import `polars` or `pandas` directly.
- Reusable logic belongs in `packages/`, not in notebooks or project overlays.

Where changes belong:

- Package API or reusable helper: `packages/`
- Workflow orchestration, job templates, profiles: `pipelines/` or `ops/`
- Dataset metadata or reusable derivative metadata: `datasets/`
- Run outputs: `artifacts/`
- Local-only credentials: `secrets/`
- Project-specific cohort, model, and report configuration: `project/`

A structural change updates this file when stable boundaries change,
`ROADMAP.md` when public future direction changes, and an ADR under
`docs/decisions/` when a durable decision changes. It must keep both BIDS and
non-BIDS use cases working.

## Projects and configuration

Project overlays hold project-specific configuration, manifests, exact analysis
units, cohort views, workflow selections, model choices, reporting definitions,
and other reviewed scientific decisions. They should be configuration-driven
and contain only light integration code. Reusable validation, transformation,
analysis, or execution behaviour belongs in the owning package.

The public repository contains templates and deterministic synthetic examples.
Real-study overlays may remain private while using the public platform. Private
overlays, participant data, credentials, private infrastructure settings, and
machine-local paths must not be added to the public repository.

Configuration expresses scientific and operational choices explicitly. The CLI
and pipelines resolve that configuration; they should not replace reviewed
project decisions with hidden command defaults.

## Data and output lifecycle

`datasets/` contains approved canonical inputs and reusable derivatives.
`artifacts/` contains run-scoped, noncanonical material. Artifacts can include
plans, logs, diagnostics, generated tables and figures, staging material, and
failure, uncertainty, or recovery evidence. Some artifacts can be regenerated;
others must be retained long enough to explain what happened during a run.

An artifact becomes a canonical derivative only through an explicit,
workflow-specific validation and publication policy. The presence of a file or
a successful command exit does not authorize generic promotion into
`datasets/`.

The [data lifecycle guide](docs/architecture/data-lifecycle.md) explains the
directory-level flow. [ADR-0002](docs/decisions/ADR-0002-canonical-vs-ephemeral-data.md)
records the accepted canonical-versus-run-specific boundary.

## Local and external execution boundaries

The capability matrix uses four exact classifications:

- **Runnable locally**
- **Plan/validation only**
- **Experimental or external-runtime**
- **Scaffold only**

Bounded synthetic examples are runnable from the source checkout, including the
primary tabular workflow, deterministic BIDS event construction, the documented
local ROI examples, and local materialized-pattern crossnobis. These examples
establish only their documented software and scientific boundaries.

The checked-in BIDS pilot, generic SLURM planning, and other planning paths are
**Plan/validation only** where classified. Plan rendering, command presence, or
mocked command-boundary evidence does not prove end-to-end execution.

DeepPrep, fMRIPost-AROMA, FEAT, advanced ROI paths, image-backed MVPA, live
scheduler operations, and other remote actions remain **Experimental or
external-runtime** where classified. They require separate user data, external
software, credentials, containers, infrastructure, and acceptance evidence.
Checked-in notebook content and the atlas-label and data-driven ROI families
remain **Scaffold only**.

The complete transactional remote lifecycle is under development. It is not a
supported or released public workflow, and no accepted end-to-end live-cluster
validation exists for it. The project makes no arbitrary-cluster or
arbitrary-pipeline claim. Detailed
conditional design and safety decisions live in
[ADR-0022](docs/decisions/ADR-0022-headline-hpc-execution-contract.md) and
[ADR-0023](docs/decisions/ADR-0023-hpc-safety-primitives.md); neither decision
changes the current classifications in the
[capability matrix](docs/capabilities.md).

## Provenance and publication

Provenance and publication guarantees are workflow-specific. The documented
local tabular workflow uses a reviewable plan, explicit execution, provenance,
collision-safe publication, and a one-shot run identity. An unchanged reviewed
plan can make its one permitted transition to execution under the planned run
ID; completed or failed runs are preserved rather than overwritten. The detailed
contracts are recorded in
[ADR-0020](docs/decisions/ADR-0020-tabular-run-identity-and-execution-claims.md)
and
[ADR-0021](docs/decisions/ADR-0021-transactional-tabular-outputs.md).

The local ROI and materialized-pattern MVPA examples have narrower contracts.
They do not automatically inherit the tabular transaction, run-identity,
publication, or recovery model.

Scheduler completion, command exit, file existence, or a log marker is not a
universal proof of scientific success. Canonical publication must be explicit, validated, and provenance-aware, and
must reject overwrite where the owning workflow supports that guarantee. Current local guarantees do not establish complete
remote staging, scheduler reconciliation, receipts, verified retrieval, or
publication.

## Extension points

The extension mechanisms are adapters and configuration: BIDS tool adapters for
preprocessing and analysis tools, MVPA pattern-source adapters, ROI build and
extraction backends, and HPC target and profile entries. A new tool is added by
implementing an adapter contract and a new cluster by adding a target entry.
Managed BIDS runners require registration in the corresponding Core tool
registry. They verify the manifest's adapter reference before loading the
registered implementation. Neuro supplies command and unit control digests.
Core binds the published plan to the run on the execution host.

No cloud execution backend, arbitrary backend interchangeability, or arbitrary
third-party plugin system is currently supported.

## Current limitations

- Research Platform is an unreleased source-checkout alpha at version
  `0.1.0a1`; its packages are not currently published on PyPI and it is not
  production-ready.
- Package-level Python interfaces exist, but no unified stable SDK is claimed.
- No HTTP API or supported graphical application currently exists.
- Remote and external-runtime workflows remain bounded by the capability
  matrix and by user- or environment-supplied data, tools, configuration, and
  acceptance evidence.
- Scaffold presence is not implementation or support evidence.
- The project does not claim arbitrary pipeline or arbitrary cluster support.

## Decision records

This architecture document is a stable overview, not the complete decision
history. Accepted [Architecture Decision Records](docs/decisions/README.md)
contain detailed technical, scientific-boundary, and safety decisions. The
[capability matrix](docs/capabilities.md) records present workflow status, and
the [README](README.md) remains the public entry point.

Future direction belongs in the [roadmap](ROADMAP.md), not in this overview.
