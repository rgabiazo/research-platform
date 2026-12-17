# Helper scripts for this pipeline

Snakemake uses `run_bids_preprocess.py` for registered preprocessing
adapters. The dedicated `run_fmripost_aroma.py` entry point accepts
only fMRIPost-AROMA. When building a plan it still honors the pipeline's
`tool` defaults for the image, backend and TemplateFlow home. The
execution host's [environment settings](../../../docs/how-to/hpc-setup.md#bids-tool-environments)
take precedence. Replan under a new ID to change an existing selection.

Use the declared paths and one action per invocation. Supply the exact
marker for preparation, a selected unit, aggregation or a full run.
Omit the marker for `--plan-only`, the sole action for dry runs.
See the [managed runner checks](../README.md) before reusing controls.
