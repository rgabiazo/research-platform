# research-io

`research-io` provides backend-neutral tabular reading, writing, preview,
inspection, merge, concatenation, and generic cleaning operations.

## Current status

This is an unreleased `0.1.0a1` source-checkout alpha for Python 3.11 and 3.12.
The `research-io` command and package-level Python interfaces are advanced
interfaces beneath the primary `rp` workflow. They are not a stable unified
SDK.

The checked-in synthetic preview and keyed-merge examples are
**Runnable locally** as bounded by the
[capability matrix](../../docs/capabilities.md).

## Responsibilities

`research-io` owns:

- table-oriented path and format handling;
- Polars and pandas backend adapters;
- table preview and inspection;
- concatenation and explicit keyed merge;
- generic missing-value and row-cleaning helpers;
- conversion of dataframe-like values to copied record rows;
- tabular output writing to caller-selected paths.

It does not own:

- BIDS layout discovery or neuroimaging behaviour;
- project-specific raw-data normalization;
- train/test splits or leakage-safe preprocessing;
- statistical analysis, model fitting, or scientific interpretation;
- canonical dataset promotion or run-transaction policy.

## Backends and formats

Polars `1.37.1` is the default and required backend. Pandas support is optional
and uses the package's `pandas` extra, which also installs PyArrow.

Supported table formats are:

- CSV;
- TSV and delimiter-compatible text;
- Parquet;
- Feather.

Callers choose the backend explicitly when behaviour depends on it. Only
`dataframe/polars_ops.py` and `dataframe/pandas_ops.py` import `polars` or
`pandas` directly. The reader, writer and preview modules delegate
backend-specific behaviour to these adapters. Preview formatting restores
temporary Polars display settings after use.

Two-input merges accept a shared key or explicit left and right keys. Merges of
three or more tables require shared keys and one join mode. Non-key name
collisions are resolved deterministically with source-position suffixes.
Pandas-index-based joins are not supported.

The merge command infers delimited column types by default. Numeric inference
can match both `01` and `1` to either spelling. Ordinary joins use the
backend's type and equality rules. Pandas can match null keys to each other.
When joining integers to floats, rounding above `2**53` can match different
integer identities. For literal identifiers, add
`--literal-keys` to a merge with `--on` or both `--left-on` and `--right-on`.
Naming both sides’ keys in `--string-columns` also protects them, including
a shared key named once. On this route a blank key is an error.
`--literal-keys` alone protects each delimited input's own join key.
Every `--string-columns` name beyond the declared join keys must be present
in each checked delimited input. With side-specific keys, the opposite
side's key is optional and is read as text if present and named in
`--string-columns`.
For Parquet and Feather, column types remain as stored. Additional string
column names beyond the declared join keys are rejected.
An unprotected delimited join prints an inference warning.

In Python, pass `identifier_columns` to `read_tabular` or `read_tabulars` to
read exact identifiers, then pass it to `merge_tabular` or `merge_tabulars`
to check the keys. For a composite such as `left_on=["station", "visit"]`
and `right_on=["code", "occasion"]`, use `identifier_columns=["station"]`
to protect the spelling of station and code while retaining numeric visits.
Supplying `identifier_columns` or `validate` requires matching key types.
Every component on both sides must be a supported scalar and present, even
in unmatched rows. Checks refuse null, NaN, NaT, empty and whitespace-only
text. Declared identifiers must already be text. Padding and
the text `NA` are significant. Missing outcomes retain their ordinary
backend representation.

Checked reads snapshot each file in memory, including with `lazy=True`, so
the header and fields come from the same bytes. Subsequent Polars operations
can remain lazy. Memory scales with the full input and decoded fields.
For a synthetic 200,000-row input with 1,000 bytes per row and one match,
peak process memory was about 1.2 GiB with literal keys and 490 MiB with
inference (Darwin arm64, Polars 1.37.1, two threads). Actual peaks depend on
the input and environment. Pretyped lazy-frame join checks run on materialization.
Checked CSV, TSV and text inputs require UTF-8, unique nonblank headers and
consistent field counts. The supported options are extra `string_columns`
and a comma, tab, semicolon or pipe separator (tab for TSV). Parquet and
Feather identifiers must already contain text. A prior numeric conversion
can permanently erase original spellings.

Binary merges accept `validate="1:1"`, `"1:m"`, `"m:1"` or `"m:m"`.
For example, `"m:1"` permits repeated readings and requires a unique
calibration key. To enable key checks for an existing two-table Python merge
while allowing repeated keys on both sides, pass `validate="m:m"`. Check
unmatched readings separately. Omitting both `validate` and
`identifier_columns` retains ordinary backend matching rules, including
pandas null-key matching. The default inner join retains every matching
pair, so repeated keys can multiply rows and change summary denominators.

With Polars 1.37.1, a binary full join on `id` with keys `[1]` and `[2]`
places the right-only value `2` in `id_right`. For literal text identifiers,
use a protected N-way full join to keep shared keys from either side
available to subsequent tables. In Polars Python, an unprotected full join
of three tables with shared key `id` containing `[1]`, `[2]` and `[2]`
raises `DuplicateError` because the second join would create another
`id_right`. The CLI reports a sanitized merge failure.

## Source-checkout use

Create the coordinated environment with the repository
[quickstart](../../docs/onboarding/quickstart.md). The package is not currently
published on PyPI.

The installed package command is:

```bash
research-io --help
```

## Tested synthetic example

Preview the checked-in backend-neutral table:

```bash
research-io preview \
  datasets/ds-tabular-example/toy_observations.csv \
  --format csv \
  --backend polars \
  --head 4
```

Materialize the two checked-in source tables into a noncanonical artifact:

```bash
research-io merge \
  datasets/ds-derivatives-example/derivatives/features/project-pilot-tabular/sources/toy_core.tsv \
  datasets/ds-derivatives-example/derivatives/features/project-pilot-tabular/sources/toy_measurements.tsv \
  --on record_id \
  --format tsv \
  --backend polars \
  --output artifacts/package-doc-example/io/toy_features.tsv
```

For these synthetic inputs, the merge produces 24 rows with deterministic
column order and exact bytes matching the checked-in `toy_features.tsv`
reference. That evidence does not establish arbitrary-schema normalization or
scientific validity.

## Inputs and outputs

Inputs are caller-selected table paths or supported in-memory dataframe values,
together with explicit format, backend, merge, inspection, or cleaning options.

Outputs are backend dataframe values, copied record rows, terminal previews or
inspection documents, or a table written to the caller-selected path. A write
does not make an output canonical; generated work belongs under `artifacts/`
unless a separate publication policy says otherwise.

The generic record adapters perform no writes. Real pandas and Polars objects
must use their explicit adapters rather than relying on hidden auto-detection.

Automatic date parsing can discard submicrosecond differences. Keep exact text
or read a precise stored type and project integer ticks before converting to
Python records. Retain units, timezone and clock reference with the ticks.
Polars record conversion accepts microsecond-aligned temporal values and
refuses unrepresentable nanoseconds or nested high-resolution temporal
columns. The affected source has invalid QC and zero records. Its record
iterator raises an error.

Generic row sources that advertise a schema must allow it to be read. An
unreadable schema is refused before converting rows, even for an empty source.
Generic row sequences and row-provider results, including iterators, cannot
certify nanosecond precision from a temporal schema. Supply exact integer
ticks instead.
Valid integer-tick sequences and valid empty sources convert normally.
If a custom adapter has an optional `schema` property, return `None` when no
schema is available.
When a row-producing callback supplies no schema, its precision cannot be
checked from the converted rows alone. Preserve exact ticks before conversion.
Protocol planning does not evaluate row-producing descriptors. Its protocol
label can be conservative for properties or dynamically provided methods.
Successful conversion reports the protocol actually used.

The generic, pandas and Polars record iterators, including adapter methods,
raise `DataframeRecordsSourceError` when conversion returns an invalid result
or errors. Temporal precision errors retain their specific code. Other
conversion failures use `conversion_failed`. Use the corresponding
`*_to_records` result API to inspect QC and handle conversion failures
explicitly. A valid empty source still yields an empty iterator.

## Evidence

The bounded public examples and backend rules are exercised by:

- [`test_cli_merge_output.py`](tests/unit/test_cli_merge_output.py);
- [`test_string_columns.py`](tests/unit/test_string_columns.py);
- [`test_dataframe_records.py`](tests/unit/test_dataframe_records.py);
- [`test_pandas_records.py`](tests/unit/test_pandas_records.py);
- [`test_polars_records.py`](tests/unit/test_polars_records.py);
- [`test_tabular_association_source_rows.py`](tests/unit/test_tabular_association_source_rows.py).

## Limitations

- `research-io` is table-oriented and does not discover raw or BIDS directory
  structures.
- Merge keys, row grain, schema compatibility, and scientific meaning remain
  caller responsibilities.
- IO helpers do not create train/test isolation or prevent leakage.
- Writes do not provide the local transaction guarantees owned by `rp`.
- Package-level Python compatibility is alpha and no unified SDK is claimed.

See the [repository overview](../../README.md),
[architecture](../../ARCHITECTURE.md),
[capability matrix](../../docs/capabilities.md), and
[tabular guide](../../docs/analysis-workflows.md#tabular).
