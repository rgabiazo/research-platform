# rsync helper scripts and filters

Scope-oriented exclude files for first-time HPC provisioning:

- `exclude.txt`: global excludes that should never be uploaded
- `exclude.workspace.txt`: tracked default excludes for whole-workspace bootstrap syncs
- `exclude.common.txt`: shared workspace/config payload excludes
- `exclude.project-overlay.txt`: project overlay excludes that keep tracked notebooks available remotely
- `exclude.neuro-bids.txt`: excludes applied to raw neuro/BIDS dataset syncs
- `exclude.tabular-ml.txt`: excludes applied to tabular/ML package syncs

`research-core` selects scopes and attaches exclude-file references in the run manifest.
The global, whole-workspace and raw BIDS rules are required when selected,
as are all explicitly declared or additional files. The built-in common,
project-overlay and tabular/ML defaults may be absent when selecting their
scope. An empty regular rule file is valid. `research-hpc` checks selected
files and their order when rendering `rsync` commands and before executing
reviewed transfers. Keep the files and their directories unchanged until
rsync finishes.
