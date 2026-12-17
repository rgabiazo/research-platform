# preprocess-bids

> **Alpha status — Experimental or external-runtime.** This is substantive
> orchestration with automated planning and adapter coverage, not a supported
> end-to-end public preprocessing workflow. The checked-in public inputs are
> insufficient for imaging execution.

This pipeline coordinates adapter-driven BIDS preprocessing. Its Snakemake
workflow loads a reviewed run manifest, delegates runtime-plan construction to
the selected adapter, fans out plan units, and aggregates completion markers.
It does not own tool-specific scientific or command semantics:

- `research-core` owns generic manifests and orchestration contracts;
- `research-neuro` owns the DeepPrep and fMRIPost-AROMA adapters, discovery,
  validation, and command rendering;
- `research-hpc` owns generic remote transfer and scheduler mechanics; and
- this directory owns workflow definitions, profiles, and thin runners.

Execution requires user BIDS data, Snakemake, the selected tool or container
runtime, any tool-specific assets such as a FreeSurfer license, and site
configuration for remote use. fMRIPost-AROMA also requires matching input
derivatives. [Prepare both trees](../../docs/how-to/hpc-setup.md#prepare-fmripost-aroma-inputs)
on the execution host before building the runtime plan. No checked-in
project supplies a complete executable imaging dataset, and no live-cluster
validation has been accepted. Adapter presence, a rendered plan, or mocked
execution evidence does not change that support boundary.

For [DeepPrep](../../docs/how-to/run-deepprep-on-slurm.md#check-the-execution-scope),
use one row per participant and task, or per participant for anatomy
alone. Leave session and acquisition run fields blank. All eligible
sessions and runs on the execution host are in scope.

See the [capability matrix](../../docs/capabilities.md), the
[HPC setup guide](../../docs/how-to/hpc-setup.md), and
[ADR-0005](../../docs/decisions/ADR-0005-bids-tool-adapters.md).
