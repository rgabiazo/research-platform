# project-pilot-bids

> **Alpha status — Plan/validation only.** This public synthetic overlay can be
> validated and used to review BIDS/HPC plans. It does not contain executable
> BOLD data or establish local, external-tool, scheduler, or cluster support.

This is the smallest checked-in BIDS/HPC planning overlay. It includes:

- a `preprocess-bids` configuration for the external-runtime
  `fmripost_aroma` adapter;
- an `analysis-bids` first-level FEAT configuration whose execution is also
  external-runtime;
- a placeholder `deepprep-bold` derivative reference; and
- separate synthetic planning batches with invented identifiers.

Preprocessing uses `manifests/batches/fmripost_aroma_subject_sessions.tsv`.
First-level FEAT uses `manifests/batches/feat_first_level.tsv`, which adds
`task-study` and `run-01` to the same subject and session pairs. Both
manifests illustrate planning only.

Plans and local manifests from this workflow may be written under `artifacts/runs/`,
not under canonical derivatives. DeepPrep, fMRIPost-AROMA, FEAT, and remote
execution require separate user data, tools or containers, credentials, and
reviewed site configuration. The presence of adapters and plans does not make
this an executed imaging workflow.

See the [HPC setup guide](../../docs/how-to/hpc-setup.md), the
[source-checkout quickstart](../../docs/onboarding/quickstart.md), and the
[capability matrix](../../docs/capabilities.md).

## Privacy boundary

This is one of four checked-in public overlays only. Do not copy active-study
configuration, participant manifests, exclusion notes, or data into it.
Real-study configuration must live in a separate private repository or another
explicit private boundary, outside the public `project/` tree. Do not weaken
the root project allowlist.
