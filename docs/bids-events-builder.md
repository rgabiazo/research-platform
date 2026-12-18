# BIDS Events Builder

> **Alpha status — Runnable locally for synthetic event construction.** The
> deterministic toy-memory example provides exact plan/build commands and
> verifies event output. Separate checked-in synthetic tests cover traversal,
> anchor discovery, and publish mechanics. This advanced package-specific
> interface does not prove BOLD preprocessing or another imaging workflow. The
> default Polars path is in the minimal environment, and the pandas event writer
> uses the optional pandas extra.

## Where It Lives

- reusable BIDS-specific logic: `packages/research-bids`
- study-specific event mappings and sidecar content: `project/*/config/events/`
- staged previews, manifests, sidecars, copied stimuli: `artifacts/...`
- canonical published outputs: `datasets/...`

## Current Scope

The current implementation is a reusable BIDS events builder specialized for encoding/recognition-style tasks.

Reusable package behavior includes:
- BIDS path/entity handling
- anchor discovery and inherited entities
- staged build outputs and manifest-driven publish
- deterministic sidecars
- optional stimuli staging/publish with strict source resolution and collision checks

The current row-semantics layer is narrower:
- rows are grouped by configured phase prefixes
- recognition rows derive probe type and outcome labels
- encoding rows derive later outcomes from linked recognition rows
- the current source-schema contract expects a recognition label column such as `image_old_new`
- the emitted schema assumes fields such as `acc_label`, `probe_type`, `enc_is_tested`, and `enc_later_outcome`

That is sufficient for the current encoding/recognition examples, but it is not a fully generic config-driven events engine for arbitrary task families. The public `toy-memory` example and its goldens are deterministically generated and contain no participant-derived data.

## Commands

```bash
python -m research_platform.bids.cli events plan --spec ... --source ... --artifact-root ...
python -m research_platform.bids.cli events build --spec ... --source ... --artifact-root ... --write-sidecars --copy-stimuli
python -m research_platform.bids.cli events publish --dataset-root ... --manifest artifacts/.../manifests/build-manifest.json
```

## Contract

- canonical events semantics live at `research_platform.bids.events.semantics`, owned by `research-bids`
- the BIDS events facade for plan/build/publish consumes that semantic surface
- `plan` resolves staged output paths and manifest entries
- `build` writes staged `_events.tsv`, optional `_events.json`, optional `stimuli/`, and a deterministic build manifest under `artifacts/...`
- `publish` copies only the staged files listed in that manifest into `datasets/...`

## Backend Compatibility

- `polars` is the default backend
- `pandas` is the compatibility backend for the established encoding/recognition numeric output
- the pandas path preserves emitted `onset` strings and normalizes `duration`
  and `response_time` before pandas infers column types
- decimal strings and `Decimal` values retain their numeric value without
  redundant fractional zeros. Python floats use their shortest round-trip text.
- nonzero magnitudes below `1e-4` or at least `1e16` use scientific notation.
  In fixed-point notation, whole seconds always include `.0`, even in a column
  of integers. Signed zero is preserved.
- missing and invalid timings are written as `n/a`, and infinities as `inf` or
  `-inf`. Rows use LF line endings.

High-precision timings can produce different TSV bytes from legacy pandas
numeric conversion. `1.7962680830387399` keeps all of its digits. Legacy
conversion could round it to `1.79626808303874`.
