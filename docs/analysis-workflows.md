# Analysis workflows

Two checked-in analysis paths: the tabular workflow is **Runnable locally**;
first-level FEAT is **Experimental or external-runtime**. The
[capability matrix](capabilities.md) records the evidence for each.

## Tabular

### What is checked in

The non-BIDS tabular path runs one checked-in configuration:

- project overlay: `project/project-pilot-tabular`
- canonical feature root: `datasets/ds-derivatives-example/derivatives/features/project-pilot-tabular/`
- batch manifests: `project/project-pilot-tabular/manifests/batches/*.tsv`
- preprocessing/model path: split manifest, numeric standardization, logistic regression

For public tabular preprocess, train, and evaluate workflows, `--batch` must
name a batch manifest containing exactly one data row. These commands do not
silently select the first row, iterate rows, or create Cartesian expansions;
split distinct intentions into named one-row batch manifests and select the
intended one with `--batch`. The referenced feature table may contain many data
records. This admission rule does not apply to BIDS batches, analysis-unit
bundles or cohorts, or configuration-owned `analysis tabular` runs.

Supply each tabular selector once with a nonblank value, including
`--input-run` for evaluation. For `analysis tabular`, remove `--batch` and
BIDS filters from older commands. The specification selected by `--analysis`
sets the input table. See `rp run submit analysis tabular --help` for the
supported options. A saved tabular analysis plan with a nonempty `--batch`
cannot be reused. Keep the plan, check whether it was already submitted and
use a fresh run ID if you still need to submit.

For a continuous regression target, choose `--strategy random` when you run
`split create`. This works for both independent rows and whole groups.
The default, `stratified_binary`, requires exactly two target values.

For independent rows you can also choose `--strategy stratified_binned`.
The splitter ranks finite outcomes in ascending order, breaking ties in
input order. It rounds the requested test count in each bin and keeps
at least one row on each side. Check the resulting counts, especially
with small bins.

Use `regression cross-validate`, `regression train` and `regression evaluate`
with `elastic_net_regression` or the optional `xgboost_regression`.

The workspace CLI orchestrates these commands:

- `rp run plan preprocess tabular`
- `rp run local preprocess tabular`
- `rp run slurm preprocess tabular`
- `rp run plan train model`
- `rp run local train model`
- `rp run slurm train model`
- `rp run plan evaluate model`
- `rp run local evaluate model`
- `rp run slurm evaluate model`
- `rp hpc stage --run-id <run_id>`
- `rp hpc status --run-id <run_id>`
- `rp hpc pull --run-id <run_id>`
- `rp hpc cancel --run-id <run_id>`

### Statistics from one table

Choose what one row represents before running an analysis. Each included row
has equal weight and `n` counts rows. Repeated observations give that person
more weight. A person ID alone does not aggregate records or adjust uncertainty.
For a participant-level analysis, first prepare one appropriate value per person.
The Python and CLI reports give `n_total` and `n_used` (per column for
overall summaries). They cannot establish participant identity or
independence. For counts from a declared identifier, see the
[association guide](../packages/research-analysis/README.md#checking-association-results).
Recreate older managed reports in a fresh destination before exact replay.

Use `rp onboard analysis` and choose `tabular`, or save a specification under
`config/analysis/` in your project. The analysis name `transaction-manifest`
is reserved in any capitalization. For example, to describe a measurement
within each site, put the following in `config/analysis/by-site.yaml` and
substitute the path and column names from your table.

```yaml
analysis:
  kind: grouped_summary
  input_table: measurements.csv
  outcome: response
  group: site
```

```bash
rp run plan analysis tabular --project example --analysis by-site --run-id site-summary
rp run local analysis tabular --project example --analysis by-site --run-id site-summary --execute
```

Put all settings under `analysis`. Use a workspace-relative or absolute path
without leading or trailing spaces. Only `input_table` accepts environment
placeholders such as `${TABLE_DIR}/measurements.csv`. Set each variable to a
nonempty value or give a fallback for an unset variable, such as
`${TABLE_DIR:-tables}`. Supply literal, distinct column names, including any
spaces in the header. Quote names that look like numbers or booleans.

Use a well-formed CSV or tab-delimited TSV or TXT table. Every header must
be distinct and nonblank. Each record must match the header width and contain
at least one nonblank cell. Individual cells can be blank as described below.

| Kind | Additional fields | Included rows |
| --- | --- | --- |
| `summary_table` | Ordered `columns` | Nonblank values for each column separately. An empty column has `n = 0` and null statistics. |
| `grouped_summary` | `outcome`, `group` | Both fields present. With no complete rows, `n = 0` and `groups` is empty. |
| `correlation` | `x`, `y`, optional `method` | At least two complete pairs with both variables varying. Pearson measures linear association by default. Choose `spearman` for ranks. |
| `linear_model` | `outcome`, ordered `predictors` | At least as many complete rows as coefficients, including the intercept. The predictors and intercept must be linearly independent. |
| `anova` | `outcome`, `group` | Complete rows from at least two groups. Requires positive residual degrees of freedom (more complete rows than observed groups) and positive pooled within-group variation. |

`linear_model` fits ordinary least squares on complete rows with equal weight.
It reports descriptive coefficients in the input units. With one row per
coefficient, a unique fit leaves no degrees of freedom to estimate residual
variance. For a singular or ill-conditioned design, check for predictors
that are constant or almost determined by other columns on the complete
rows.

The intercept is the fitted outcome when every predictor is zero. If
that point is far from your data, consider subtracting a meaningful
reference value from each predictor. Record these values. The intercept
now refers to that combination of predictors. If any coefficient would
overflow or a nonzero coefficient would round to zero, no report is
written. Choose more suitable units and rerun the analysis.

One-way ANOVA compares group means using a pooled estimate of the
within-group variance. Use independent observations and check that a common
variance across groups is plausible. The classical F reference distribution
also assumes normal errors. The report gives F and its degrees of freedom
without a p-value. A group with one observation contributes to the
comparison but has no sample SD.

Selected nonblank measurements must convert to finite binary64 values without
rounding a nonzero input to zero. Distinct measurements can round to the same
value before calculation, especially at large offsets. Spearman ranks use
the original decimal values to distinguish them.

Use YAML block lists for `columns` and `predictors`, with one name per line,
especially for names containing commas. Replace older comma-separated strings
with these lists. For one-way ANOVA, move a single legacy predictor to
`group` and remove `predictors`. Replace `mixed_effects` with
`grouped_summary` and remove predictors. The old command produced descriptive
summaries without fitting a mixed model. For an overall summary use
`summary_table`.

The plan checks the selected names against the header and records the input
digest. Execution checks row widths and every selected nonblank measurement,
even when another required cell is blank. Before publishing locally, Core
recomputes the report from the reviewed table bytes and compares settings,
counts and results exactly. Numerical library or solver changes can alter
low-order digits. Reproduce the original environment to check earlier
results, or plan a new run with a new destination. This checks report
integrity. It provides no independent
statistical validation. See the [package guide](../packages/research-analysis/README.md#statistics-without-a-project)
for sample dispersion, ranking and numerical limits.

### Run identity, review, and recovery


A run ID is a durable scientific execution identity in the workspace-global
`artifacts/runs/<run-id>/` namespace shared by tabular, BIDS, and other run
workflows. An explicit or generated ID must be one safe, nonempty filesystem
name. It cannot be `.`, `..`, an absolute or nested path, contain `/` or `\\`,
contain control characters, or escape the configured runs directory. Unsafe IDs
are rejected rather than normalized.

A fresh plan atomically reserves its absent run root, writes the complete
control-plane plan, and finishes with `state: planned`. It creates no execution
claim and invokes no scientific or remote subprocess. The manifest stores a
versioned SHA-256 plan identity that binds the run, project, workflow, selected
batch and table, ordered predictors, scientific settings, upstream run where
applicable, normalized resources, output contract, complete rendered commands,
and the exact reviewed `execute.sh` bytes. SLURM and submission material are also
bound when it belongs to that plan. Timestamps, authorization state, and later
scheduler observations do not change this scientific identity.

An intact plan may transition once to local execution under the same ID. Both
documented review forms are supported:

```bash
rp run plan preprocess tabular \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id tabular-preprocess-reviewed

rp run local preprocess tabular \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id tabular-preprocess-reviewed \
  --execute
```

or:

```bash
rp run local preprocess tabular \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id tabular-preprocess-reviewed \
  --dry-run

rp run local preprocess tabular \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id tabular-preprocess-reviewed \
  --execute
```

The same contract applies to `train model`, `evaluate model`, and local
`analysis tabular` runs. Evaluation must repeat its original `--input-run`; that
upstream identity is part of the reviewed plan. The allowed transition preserves
the original creation time, identity digest, and reviewed script. Any scientific,
configuration, resource, input, output-contract, or script drift requires a new
run ID. `rp run slurm ...` remains plan-only and always requires a fresh run ID;
it is not an execution transition from an earlier local plan.

To review a remote tabular analysis before submission, use a fresh run ID
and omit `--execute` on the first call. Using `--execute` with a fresh ID can
plan, stage and submit immediately.

```bash
rp run submit analysis tabular \
  --project <project> \
  --analysis <analysis-name> \
  --run-id <run-id>

rp run submit analysis tabular \
  --project <project> \
  --analysis <analysis-name> \
  --run-id <run-id> \
  --execute
```

The first command plans without SSH, transfer or scheduler execution.
Review the input table, generated scripts and transfer and submission
commands. Repeat the same request with the same run ID and add
`--execute`. Repeat any explicit `--profile`, `--role` and `--config` options.
Configure [absolute remote paths](how-to/hpc-setup.md) before planning.
A preview leaves the remote path unreserved. Staging must create a fresh
remote run directory before transferring files. If that directory already
exists or the connection fails, inspect remote files and scheduler jobs
before choosing another ID. The configured remote workspace remains
[reserved](how-to/hpc-troubleshooting.md#remote-workspace-reservation)
through staging and scheduler execution. Keep it reserved until all readers
finish, then reconcile the outputs before releasing it. Remote staging
and submission have yet to be validated on a live cluster.

The CLI checks the local input table against its reviewed SHA-256 digest
and checks for file changes through staging. The staged analysis command
also supplies this digest for the execution-time check. Keep the table
and configuration unchanged until the job finishes. A `--dry-run`
preview, a tabular `run slurm` plan or an older plan may lack the reviewed
commands or SSH target needed for submission. Check local status, the
scheduler and remote files for earlier work. Once you have reconciled
them, replan with `run submit` and a fresh ID. Check that the new plan
includes `packages/research-utils` before refreshing remote packages.

Every other existing-root use fails closed before a subprocess or mutation. A
second plan, second execution, cross-workflow collision, changed request,
foreign or unexpected payload, malformed control file, modified script, or a
root in `running`, `failed`, `succeeded`, `completed`, `staged`, `submitted`,
`stage-failed`, `submit-failed`, `submit-uncertain`, cancellation-related, or
unknown state is never reused. A submitted job still needs a separate
completion check. Supply `--run-id` with `rp run submit ... --execute`
and preserve the hidden `.<run-id>.job` directory beside the local run and
`.submission-attempt` inside the remote run directory.
For an uncertain submission, [reconcile scheduler
records](how-to/hpc-troubleshooting.md#uncertain-slurm-submission) before
planning any further work.
There is no run overwrite, resume, retry, replace, force, or automatic takeover
option.

Before execution, an exclusive hidden sibling claim such as
`artifacts/runs/.<run-id>.claim` establishes one process as the owner. The owner
rechecks the plan and root after claiming it. A concurrent request or stale or
foreign claim is preserved and rejected; do not delete such a claim casually,
because it is recovery evidence. The platform removes only a claim it created
and can still identify as the same filesystem object.

Local tabular commands have no built-in time limit. SLURM time limits
apply to scheduled jobs only. After interrupting a local command, check
for surviving processes and preserve the run before planning a fresh ID.

Inspect a preserved run with:

```bash
rp hpc status --run-id <run-id>
```

That status form reads recorded local manifest/status state and invokes no
subprocess. It does not prove a scheduler job's current or terminal state.
`rp hpc status --live` checks the recorded job and uses SSH to query
`squeue` once, selecting the acknowledged cluster if present. It does not
run `sacct` or reconcile terminal accounting. An empty reply gives the
ambiguous `not-found-or-completed`. `rp hpc cancel` has no
`--execute` option, records local `cancel-requested`, and may render a proposed
`scancel` command without running it. A stage preview can write local plan
and status material. A pull preview prints its plan and leaves run records
untouched. `rp hpc pull --execute` retrieves into private staging and
publishes a fresh local destination after transfer and file checks. Check
terminal scheduler state and the remote result separately. For another pull,
choose a fresh destination outside the run and any prior pull tree.

Also inspect `run-manifest.yaml`, `status.yaml`, `execute.sh`, and `logs/` before
choosing a new run ID. Admission failures leave the existing tree unchanged.
The atomic claim and one-shot state machine protect the control plane and prevent
duplicate launch. For the supported local tabular workflows, the output
transaction below additionally prevents ordinary pre-promotion failures from
exposing a partial final scientific output tree. The SLURM workflow's
remote output directory can still contain partial scientific output if
the job fails.

### Local output transactions


A local plan or dry-run records a stable, versioned transaction plan in
`run-manifest.yaml`. It names the absent final `outputs/` directory, the exact
logical scientific inventory and relative filenames, content types,
`outputs/transaction-manifest.json`, and the fail-if-existing collision policy.
Planning creates neither `outputs/` nor a staging directory. An older planned
root that already contains an output directory is not adopted; preserve it and
choose a new run ID.

After acquiring and revalidating the execution claim, local execution records
`state: running`, creates one exclusively owned hidden staging directory beside
`outputs/`, and directs every reviewed producer command there. The platform
validates the complete inventory, JSON and TSV structure, predictor and target
provenance, row contracts, finite values, confinement, and source stability.
It then writes the transaction manifest, flushes the staged tree, and uses a
supported atomic no-replace directory rename to publish the absent `outputs/`
directory. It never replaces or merges with an existing final directory.
After the rename, Core checks the directory identity and full inventory
again, verifies the files against the sealed manifest and compares the
manifest's exact bytes by SHA-256. A mismatch leaves the output tree and
execution claim in place for inspection, with the run still marked `running`.

On success, Core saves `transaction_manifest_sha256` with `state: succeeded`
in `status.yaml`. After releasing the claim, the local CLI prints one JSON
result. Its `outputs` mapping gives the absolute final path for each logical
output, and `transaction_manifest` gives the manifest path. Producer diagnostics
on standard error remain visible.

The exact committed inventories are:

| Local workflow | Scientific files | Attestation |
| --- | --- | --- |
| `preprocess tabular` | `split.json`, `prep.json`, `features.tsv` | `transaction-manifest.json` |
| `train model` | `split.json`, `prep.json`, `features.tsv`, `model.json` | `transaction-manifest.json` |
| `evaluate model` | `evaluation.json` | `transaction-manifest.json` |
| `analysis tabular` | `<analysis-name>.json` | `transaction-manifest.json` |

No other files, directories, links, devices, caches, or temporary entries are
valid in a committed output tree. Each transaction-manifest record contains the
logical output name, portable path beneath `outputs/`, content type, byte size,
and SHA-256 of the exact validated bytes. TSV records also contain row count and
ordered columns. The manifest binds the run, workflow, and reviewed plan
identity; it contains no host or staging path and does not recursively attest
itself. No committed scientific file or manifest may contain the transient
staging path. Training records the portable final `outputs/features.tsv`
reference in model provenance even though fitting reads the owned staged file.

Before publishing local preprocessing or training outputs, `rp` reproduces
the split from the reviewed table, objective, unit column, seed and test fraction. It refits
the preprocessing plan using training rows and checks the staged feature
table against the expected transformed values, unchanged cells and labels.
For local training it also repeats the logistic fit with the reviewed
settings and verifies the complete model and its portable table reference.
For local evaluation it scores the held-out rows again with the saved
model. Publication requires the entire staged report to match, including
input digests, source row numbers, labels, probabilities, confusion counts
and metrics. Evaluation never refits the model.

The batch and selected input-table bytes are checked against the reviewed
digests before computation, after staged validation, and immediately before
promotion. A changed source fails without publication. Ordinary producer,
validation, cleanup-safe, or collision failures remove only the staging tree
owned by the current process, record `failed`, leave final `outputs/` absent,
and release the owned claim after durable status. A foreign directory introduced
at the destination remains untouched.

After an interruption or cleanup failure, preserve the reported recovery
paths and any remaining claim. Once promotion may have occurred, an
interruption leaves the existing status intact. If the success write was
interrupted, `status.yaml` may show `running` or `succeeded`. A remaining
claim blocks evaluation in either case. There is no power-loss rollback,
automatic recovery, resume, retry, output adoption, or stale-claim deletion.

If printing the result fails after claim release, the CLI returns a nonzero
exit code and reports the final output directory on standard error. The
successful status, manifest digest and committed files remain intact.

#### Verified training inputs for evaluation

Local evaluation can be planned only from an unclaimed, `succeeded`, local
`train model` run for the same project and batch. Its reviewed plan and
`execute.sh` must still validate; `outputs/` must contain exactly the train
inventory; and every regular nonsymlink output must match the portable path,
size, and SHA-256 in its valid transaction manifest. Planned, running, failed,
submitted, remote-only, legacy, malformed, wrong-project, wrong-batch, claimed,
extra-file, missing-file, symlinked, escaped, or modified sources are rejected
before the evaluation root is created.

For `rp run plan` and `rp run local` evaluation, the current project input
table must match the original training table byte for byte. Restore the
original table or train again with a new run ID if it changed. Evaluation
uses the saved model and predictor list even if the model configuration
has since changed.

The training transaction manifest must still match the SHA-256 recorded
in the training run's `status.yaml`. If the digest is missing or differs,
preserve the run and retrain with a new run ID. These local checks assume
the run's control files are trusted. They cannot authenticate a replacement
of both the output tree and its status record.

The evaluation plan binds the upstream plan identity, the SHA-256 of the source
transaction manifest, every attested output record, and the expected split,
feature-table, and model digests. The complete upstream transaction is checked
again after the evaluation claim is acquired, immediately before the consumer,
and after output validation before promotion. The low-level consumer reads each
input once, checks the expected digest over those bytes, and parses those same
bytes. Before publication, the verifier checks the training transaction
again and verifies the exact bytes used for rescoring against the reviewed
digests. A mismatch stops publication. Keep the rejected plan intact and
choose a new run ID.

Each prediction's `row_number` is the zero-based data row in the full input
table. The first row after the header is row 0. Predictions follow table
order, so their row numbers match the sorted `test_rows` in `split.json`.
Earlier reports numbered rows within the test subset. Regenerate those
reports before joining predictions to the original table by row number.

#### SLURM tabular training and evaluation plans

For `rp run slurm evaluate model`, choose a training `--input-run` for
the same project, batch and source bytes. Two sources are supported.

- For a completed local training run, the local checks above still apply.
  Provide identical copies of `split.json`, `features.tsv` and `model.json`
  under the training run's `outputs/` in the configured remote artifacts
  root. Check the paths in the generated evaluation command. It verifies
  all three file digests against the local receipt. Planning transfers no files.
- For an `rp run slurm train model` plan, keep the remote workspace and
  remote artifacts root unchanged. Preserve the SSH host or resolved
  profile, applicable rsync exclusions and training resource settings.
  Evaluation can use different resources. Repeat any explicit
  `--profile`, `--role` and `--config` options on both commands. Keep the
  training run unclaimed in `planned` state with its original scripts and
  empty output, work and log directories.

When a SLURM training plan specifies an SSH host or profile, Core checks
the effective connection (including host, user and port) and the applicable
exclusion file contents when rebuilding the training plan. After rendering
evaluation, Core rechecks both plans against those settings.

With a configured SLURM workspace, plan the two runs in this order.

```bash
rp run slurm train model \
  --project project-pilot-tabular --batch toy_binary_logreg \
  --run-id tabular-slurm-train
rp run slurm evaluate model \
  --project project-pilot-tabular --batch toy_binary_logreg \
  --input-run tabular-slurm-train --run-id tabular-slurm-evaluate
```

If an older plan with an SSH host or profile lacks `hpc.commands_sha256`,
regenerate the pair with new IDs. With only the remote paths configured,
you can plan both runs offline. Configure an SSH host or profile and replan
both runs with new IDs before staging.

Plan evaluation before staging training. A preview for the reviewed target
creates an `hpc/` directory that prevents reuse of the training plan.
Follow [separate staging and submission](how-to/hpc-setup.md#separate-staging-and-submission)
for training. Confirm training completed successfully and check the remote
files before using the same steps for the evaluation ID. Submission alone
does not establish that training finished. `rp run submit` does not support
tabular training or model evaluation.

When planning SLURM training, Core creates the split from the local source
snapshot and fits standardization on the training rows. Only evaluation
planning from a SLURM training plan repeats those steps with the saved
settings, even if project defaults have changed. Neither planning step
fits a model or contacts the cluster.

Commands that read raw inputs check their exact bytes, including for
`analysis tabular`. For a SLURM training plan, Core records
`training_sha256` and passes it to the training and evaluation commands.
The model records the split, preprocessing and prepared-table digests.
Evaluation checks these together with the table path, predictor order,
target, positive class and logistic settings against the planned digest.
It consumes the split, prepared table and model without loading a separate
`prep.json`. Numerical differences across environments can cause these
exact checks to fail. Align software and inputs before regenerating plans.

These checks establish compatibility with the reviewed plan. They do not
prove remote execution, authenticate fitted coefficients or protect against
replacement of the plan and all its evidence. Local output transactions
and receipts do not apply to remote outputs.

### Bring your own table


The public `rp` route accepts a UTF-8 `.csv`, `.tsv`, or tab-delimited `.txt`
feature table with one nonempty header and stable row ordering. A selected
batch manifest contains exactly one data row that names `feature_table` and
`target_column`; the referenced table may contain many records. The resolved
input is:

```text
DATASETS_ROOT / canonical_dataset / canonical_features_root / feature_table
```

Review that path with `rp config paths` and the batch row with `rp batch show`.
Keep the table unchanged through execution and evaluation. Before creating
a preprocessing or training plan, Core reads the table once and records the
SHA-256 of the bytes checked by Analysis. The binary split needs exactly two
target classes with each class represented in both sets. Planning validates row structure,
ordered predictors and split settings without fitting a model. A successful
plan cannot establish that a later fit or remote job will succeed.

Planning also checks cells that preprocessing copies unchanged into
`features.tsv`, including annotations and target labels. Remove nonfinite
tokens such as `NaN` or `Inf`. Embedded JSON arrays and objects must have
unique keys and finite numbers that do not underflow to zero.

The ordered, nonempty `models.default.feature_columns` list must name finite
numeric predictors. Do not include identifiers, the selected target, alternate
outcomes, group variables, or other leakage-prone fields. This bounded path
does not automatically encode categorical values, impute missing or nonfinite
predictors, convert multiclass targets, merge tables, iterate batch rows, or
construct Cartesian combinations. Prepare those choices explicitly before
running the platform.

After registering the private overlay and its data root as described in the
[bring-your-own-data guide](byod.md), use one fresh run ID per stage:

```bash
PROJECT_NAME=my-private-project
BATCH_NAME=my-binary-table
PREPROCESS_RUN_ID=byod-preprocess-001
TRAIN_RUN_ID=byod-train-001
EVALUATE_RUN_ID=byod-evaluate-001

rp config validate --project "$PROJECT_NAME"
rp config paths --project "$PROJECT_NAME"
rp batch show --project "$PROJECT_NAME" --batch "$BATCH_NAME"

rp run local preprocess tabular \
  --project "$PROJECT_NAME" --batch "$BATCH_NAME" \
  --run-id "$PREPROCESS_RUN_ID" --dry-run
rp run local preprocess tabular \
  --project "$PROJECT_NAME" --batch "$BATCH_NAME" \
  --run-id "$PREPROCESS_RUN_ID" --execute

rp run local train model \
  --project "$PROJECT_NAME" --batch "$BATCH_NAME" \
  --run-id "$TRAIN_RUN_ID" --dry-run
rp run local train model \
  --project "$PROJECT_NAME" --batch "$BATCH_NAME" \
  --run-id "$TRAIN_RUN_ID" --execute
rp hpc status --run-id "$TRAIN_RUN_ID"

rp run local evaluate model \
  --project "$PROJECT_NAME" --batch "$BATCH_NAME" \
  --run-id "$EVALUATE_RUN_ID" --input-run "$TRAIN_RUN_ID" --dry-run
rp run local evaluate model \
  --project "$PROJECT_NAME" --batch "$BATCH_NAME" \
  --run-id "$EVALUATE_RUN_ID" --input-run "$TRAIN_RUN_ID" --execute
```

Plan local evaluation only after training reaches `succeeded`. The training
transaction must still have its exact reviewed script, inventory, manifest,
sizes, and digests. Preprocess commits `split.json`, `prep.json`, and
`features.tsv`; train adds `model.json`; evaluation commits
`evaluation.json`. Each committed `outputs/` tree also contains exactly
`transaction-manifest.json`. Review the run manifest, status, logs, predictor
provenance, transaction manifest, and evaluation metrics. A failed,
interrupted, running, or completed run root is never reused. Preserve its QC,
claim, staging, and recovery evidence, then choose a new run ID.

### Choose what to hold out

Decide which observations can be treated as independent before reviewing
scores. Set `objective` and `unit_column` once in the `preprocessing`
mapping of `config/preprocessing.yaml`. For the package CLI, make the
same choice at `split create` using `--objective` and `--unit-column`.

- Use `independent_rows` for one row per independent observation. The unit
  column must identify each row uniquely.
- Use `new_groups` to predict for previously unseen units. Give related
  rows the same ID. All observations for that ID stay together, including
  singleton units. The test fraction applies to units, so the fraction
  of rows held out may differ.

Use exact, printable text IDs without surrounding whitespace. Case and
leading zeros matter. Keep the unit column separate from the target,
`split_set` and predictors. A unique row key cannot establish independence.
Check for shared participants, sites or other dependencies yourself. Neither
choice validates forecasting or protects against undeclared relationships.

The synthetic pilot's 24 rows represent 12 pairs. The join key `record_id`
differs within each pair. The pilot uses `new_groups` and `level_id` to
hold out three whole pairs. For grouped binary stratification, each class
must occur in at least two distinct units. The requested number of test
units must also allow both classes in each set. If it cannot, review the
design and test fraction. Evaluation uses the training run's recorded
split settings even if the project settings have since changed.

### Predictor contract

Public `rp` preprocessing and model-training workflows take their ordered
predictor contract only from `models.default.feature_columns` in
`config/models.yaml`. The selected batch row continues to own `feature_table`
and `target_column`; predictor names do not belong in the batch TSV or in
`config/preprocessing.yaml`.

The list must be nonempty, unique, known to the selected table, distinct from
the target and generated columns, and numeric. Exclude identifiers, alternate
outcomes, group variables, and any other leakage-prone columns. Predictor order
is scientifically meaningful and is preserved in preprocessing, model, run,
and evaluation provenance. Invalid contracts fail before a run directory or
scientific output is written.

In a tabular project, `models.default` accepts `kind`, `feature_columns`,
`positive_label`, `learning_rate` and `iterations`. Remove any other settings.
The default learning rate is 0.2 and the default iteration count is 350.
Use a finite positive rate and a positive integer count. Write small rates
as unquoted decimals, for example `learning_rate: 0.00001`.

Training requires an exact positive class. For the text labels `0` and `1`,
`1` is positive by default. Set `positive_label: "0"` to reverse that choice.
For any other pair, specify the positive label as text, for example
`positive_label: "case"`. Preserve case, spaces within labels and leading
zeros. Check `settings.model.positive_label` in the training plan before
execution. Evaluation uses the mapping saved in the fitted model.

The public synthetic binary model uses this exact order:

```yaml
models:
  default:
    kind: logistic_regression
    feature_columns:
      - feature_a
      - feature_b
      - feature_c
      - measure_x
      - measure_y
      - feature_d
```

### Package-level commands

Start with an unused `artifacts/tabular-example/` folder. The IO merge
writes a new input table there for both examples. For a rerun, change the
folder name throughout the commands, including the merge.

Each Analysis `--output` requires a new path. Existing files, directories
and links (even dangling symlinks) are refused. Use a stable, writable
directory on a filesystem that supports hard links. Analysis publishes
one complete file at a time, with owner-only permissions on POSIX systems.
Earlier files remain if a later command fails. Use the `rp` workflow above
for local run transactions.

Every row needs a nonblank target. For binary stratification, supply two
classes with at least two independent units each. Choose a test size that
can retain both classes in both sets. Binned stratification uses finite
numbers and needs at least two rows per bin. Use it only with
`independent_rows`. Supply `--stratify-bin-count` only with
`--strategy stratified_binned` (default five bins). Choose
`--strategy random` for grouped regression.
A random split does not enforce class balance. Logistic training requires
both classes in training and never retries the split.

Keep the table in its original order and use the same target throughout.
Reserve `split_set` for the generated train and test labels. For a
stratified split, both sets must contain every class or bin.
Moving the source file preserves its identity. Changing a cell, even in
an unused column, or reordering rows or columns requires a fresh split
and new downstream outputs. Recreate splits predating schema version 2,
refit their plans, regenerate prepared tables and retrain. Later CLI steps
read the target from the split. If you supply it again, it must match.

#### Cross-validation within the training set

After creating a split, optionally run `model cross-validate` or
`regression cross-validate` on the original table. Prespecify predictors,
the estimator and its settings, the fold count and any standardization.
Keep the final test set aside until the analysis is fixed. The commands
check the full table against the split and use only training rows for
fold assignment, fitting and scoring.

Supply `--folds` of at least 2 and at most the number of training units.
Each independent unit stays together and enters validation once. Logistic
validation requires each class in at least that many training units.
For noncanonical labels supply the same `--positive-label` at validation
and training. Regression shuffles whole training units even when the
outer split used rank bins.

Supply each predictor once in the desired order. For names beginning
with a dash, repeat the option using `--feature-columns=-x --feature-columns=z`.
Predictors stay in their original units by default. With `--standardize`,
each fold learns the mean and scale only from the rows outside that
validation fold in the training set. Never supply prepared features or
a fitted plan. They may already incorporate the validation rows.

The report lists one out-of-fold prediction per training row in table
order. The original `row_number` starts at zero and the validation `fold`
starts at one. The pooled `metrics` score these training predictions.
Each row has equal weight, so larger groups contribute more. Fold scores
describe the individual fits. Cross-validation supplies neither an
uncertainty interval nor automatic model selection.

For final test scores, refit any preprocessing on the whole training set,
train with the same settings and evaluate once on the reserved test set.

#### Fitting and evaluating the final model

Use `prep apply` with the matching `--split` to generate labeled features.
Omit both `--split` and `--expected-split-sha256` to transform a compatible
new table without assigning it training or test labels.

Pass the same `--plan` when training on prepared features. Omit it only
when training directly on the original table used to create the split.
Supply an ordered `--feature-columns` list for `prep fit` and raw training.
For prepared training, omit the list to use the plan's predictors or
repeat them in the same order. For names starting with a dash, use
`--target-column=--target` and `--unit-column=--unit`. Split, preprocessing,
logistic, regression and statistics commands reject repeated scalar options,
even when the values agree. In scripts, replace an existing setting before
launching the command instead of appending an override. You can
repeat `--feature-columns` to extend the list in order, for example
`--feature-columns=-x --feature-columns=plain --feature-columns=--other`.

The fit uses the exact mean of each predictor's parsed training values
and the population standard deviation. A constant training predictor
uses a scale of one. If the spread is too small or a score falls outside
the supported range, check the units and rescale the input before fitting.
The plan records a digest of the expected output for every row, so
changed test values or labels invalidate prepared training. Refit plans
that lack exact centers, scales or digests and regenerate the features.

For logistic regression, the Analysis package accepts two exact text
labels. Both must occur in training. For ASCII `0` and `1`, the positive
class defaults to `1`. To reverse it, pass `--positive-label 0` to
`model train`. For other pairs, choose the positive class explicitly,
for example `--positive-label yes` for `no` and `yes`. Use the equals
form for labels beginning with a dash, such as `--positive-label=-1`.

Case, internal spaces and leading zeros matter. Exclude missing codes
before splitting. Blank labels, surrounding whitespace, control characters
and signed or unsigned spellings of NaN, Inf and Infinity are rejected.
Training records `positive_label` and `negative_label`. Evaluation uses
that same mapping. In predictions, `probability` refers to the positive
class and `actual` and `predicted` use 1 for positive and 0 for negative.
The model predicts the chosen positive class at reported probabilities
of 0.5 or higher, including ties rounded to 0.5. Training and scoring
clip logits to ±35. Rounding changes can affect weights and decisions
near 0.5. Retrain older logistic models missing the labels. To compare
earlier fits consistently, rerun cross-validation, training and evaluation
with the same software version and new output paths.

Read null precision as no predicted positives and null recall as no actual
positives in the test rows. A numeric zero means the denominator was positive
but there were no true positives. Only the log-loss calculation clips
probabilities to the range from `1e-9` through `1 - 1e-9`.

For regression, supply only settings for the chosen estimator.
For example, `--alpha` applies to ElasticNet and `--n-estimators` applies
to XGBoost. Numeric estimator options
must be finite. A nonzero value that rounds to zero is rejected.

Evaluation requires the same ordered table and split used for training.
The report records digests of that table, split, fitted model and any
preprocessing plan. Retrain older models without `model_sha256`.
These digests detect changes but do not authenticate a model. Use only
trusted models.

Read `counts` for training and test rows and independent units. Binary
stratification also reports rows by class and counts of mixed units.
`uncertainty` gives fixed-prediction, row-weighted 95% intervals for
accuracy or for MAE and MSE. R² is a point estimate only. Resampling
draws whole test units with replacement within the represented split
strata. For grouped binary splits these are the two pure classes and
mixed units. `absent_strata` lists source strata missing from the test set.
Intervals condition on represented strata and exclude training, model
selection and split uncertainty. A null bound has a reason, such as a
single test unit in a stratum or equal endpoints.

```bash
python -m research_platform.io.cli merge \
  datasets/ds-derivatives-example/derivatives/features/project-pilot-tabular/sources/toy_core.tsv \
  datasets/ds-derivatives-example/derivatives/features/project-pilot-tabular/sources/toy_measurements.tsv \
  --on record_id \
  --format tsv \
  --backend polars \
  --output artifacts/tabular-example/input.tsv

python -m research_platform.analysis.cli split create \
  --table artifacts/tabular-example/input.tsv \
  --target-column binary_target \
  --objective new_groups --unit-column level_id \
  --output artifacts/tabular-example/split.json

python -m research_platform.analysis.cli model cross-validate \
  --table artifacts/tabular-example/input.tsv \
  --split artifacts/tabular-example/split.json \
  --feature-columns feature_a feature_b feature_c measure_x measure_y feature_d \
  --folds 3 --standardize \
  --output artifacts/tabular-example/cross-validation.json

python -m research_platform.analysis.cli prep fit \
  --table artifacts/tabular-example/input.tsv \
  --split artifacts/tabular-example/split.json \
  --feature-columns feature_a feature_b feature_c measure_x measure_y feature_d \
  --output artifacts/tabular-example/prep.json

python -m research_platform.analysis.cli prep apply \
  --table artifacts/tabular-example/input.tsv \
  --plan artifacts/tabular-example/prep.json \
  --split artifacts/tabular-example/split.json \
  --output artifacts/tabular-example/features.tsv

python -m research_platform.analysis.cli model train \
  --table artifacts/tabular-example/features.tsv \
  --plan artifacts/tabular-example/prep.json \
  --split artifacts/tabular-example/split.json \
  --output artifacts/tabular-example/model.json

python -m research_platform.analysis.cli model evaluate \
  --table artifacts/tabular-example/features.tsv \
  --split artifacts/tabular-example/split.json \
  --model artifacts/tabular-example/model.json \
  --output artifacts/tabular-example/evaluation.json
```

For regression, reuse the merged input table from the first command.

```bash
python -m research_platform.analysis.cli split create \
  --table artifacts/tabular-example/input.tsv \
  --target-column continuous_target \
  --objective new_groups --unit-column level_id \
  --strategy random \
  --output artifacts/tabular-example/regression-split.json

python -m research_platform.analysis.cli regression cross-validate \
  --table artifacts/tabular-example/input.tsv \
  --split artifacts/tabular-example/regression-split.json \
  --feature-columns feature_a feature_b feature_c measure_x measure_y feature_d \
  --folds 3 --standardize \
  --output artifacts/tabular-example/regression-cross-validation.json

python -m research_platform.analysis.cli prep fit \
  --table artifacts/tabular-example/input.tsv \
  --split artifacts/tabular-example/regression-split.json \
  --feature-columns feature_a feature_b feature_c measure_x measure_y feature_d \
  --output artifacts/tabular-example/regression-prep.json

python -m research_platform.analysis.cli prep apply \
  --table artifacts/tabular-example/input.tsv \
  --plan artifacts/tabular-example/regression-prep.json \
  --split artifacts/tabular-example/regression-split.json \
  --output artifacts/tabular-example/regression-features.tsv

python -m research_platform.analysis.cli regression train \
  --table artifacts/tabular-example/regression-features.tsv \
  --plan artifacts/tabular-example/regression-prep.json \
  --split artifacts/tabular-example/regression-split.json \
  --kind elastic_net_regression \
  --output artifacts/tabular-example/regression-model.json

python -m research_platform.analysis.cli regression evaluate \
  --table artifacts/tabular-example/regression-features.tsv \
  --split artifacts/tabular-example/regression-split.json \
  --model artifacts/tabular-example/regression-model.json \
  --output artifacts/tabular-example/regression-evaluation.json
```

Stage separation is enforced at the `rp` layer:

- `rp run preprocess tabular` only creates split/preprocess outputs
- `rp run train model` creates train-stage outputs, including the model artifact
- `rp run evaluate model` must consume an existing train run via `--input-run <train_run_id>` and only runs `model evaluate`

For local execution, finish training before planning evaluation.

```bash
rp run local train model \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id tabular-train \
  --dry-run
rp run local train model \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id tabular-train \
  --execute
rp run local evaluate model \
  --project project-pilot-tabular \
  --batch toy_binary_logreg \
  --run-id tabular-eval \
  --input-run tabular-train \
  --dry-run
```

`rp run preprocess tabular` consumes an already-materialized canonical feature table and does not own merge semantics.

The canonical input is `datasets/ds-tabular-example/toy_observations.csv`;
`toy_core.tsv`, `toy_measurements.tsv`, and `toy_features.tsv` are validated
example derivatives. Every identifier and value is an algorithmic invention.
No participant, patient, health, demographic, or other human data were used,
and no external dataset was used. Regenerate or verify all four files with:

```bash
python3 ops/scripts/generate_toy_tabular_fixtures.py
python3 ops/scripts/generate_toy_tabular_fixtures.py --check
```

## BIDS first-level FEAT

This section covers the `analysis bids` action and its first-level FEAT workflow.

### Scope and boundaries

The action provides:

- `rp project init bids-analysis`
- `rp batch discover analysis bids`
- `rp run plan analysis bids`
- `rp run local analysis bids`
- `rp run slurm analysis bids`
- `rp run submit analysis bids`

It is limited to:

- BIDS analysis only
- first-level FSL FEAT only
- local planning/execution and SLURM planning/submission
- the existing run-manifest, runtime-plan, Snakemake, stage, submit, and pull flow

It does not include:

- subject-level FFX
- group FEAT
- featquery
- reusable ROI execution or ROI generation
- published-derivative fallback by default

Ownership:

- `packages/research-core` owns the generic `analysis` action, bundle loading, manifest planning, and CLI surface.
- `packages/research-neuro` owns FEAT-specific selection, FSF rendering, validation, and runtime-plan assembly.
- `packages/research-hpc` continues to own generic SSH, rsync, manifest, and SLURM mechanics.
- `pipelines/analysis-bids` owns generic BIDS analysis orchestration.
- `project/<overlay>/config/analysis.yaml` owns thin analysis defaults, tool selection, input patterns, and stage defaults.
- `project/<overlay>/config/analysis/models/*.yaml` owns reusable GLM specs.

Reusable ROI workflows are documented separately in [ROI workflows](roi-workflows.md).
The deterministic generic-NIfTI ROI example is outside the first-level FEAT
workflow and provides no BOLD or FEAT execution.

### Configuration

#### Config shape

`rp project init bids-analysis` scaffolds:

- `config/analysis.yaml`
- `config/analysis/models/task_glm.yaml`
- `config/analysis/groupings/.gitkeep`

For guided setup, select BIDS in `rp onboard analysis`. Use a direct
project directory with the exact spelling and case of the project name.
Choose a different folder for the project and its inputs.
For projects outside the workspace, set `repos.project_root` in
`WORKSPACE.yaml` to a direct absolute path without `..`. If setup fails
partway through, inspect any files it created and retry with a fresh
project name if needed.

Enter literal paths at prompts and expand shell variables as shown below.
Use absolute remote paths without `..`. If EVs and confounds share a
folder, use the same remote destination for both.

Local setup uses workspace runtime defaults without selecting a site.
Pass `--hpc-target` to `rp project init bids-analysis` to apply defaults
from a configured target. If the target cannot be loaded, configure it
or omit the option for local setup. You can add environment placeholders
to the configuration after setup.

Select the intended site again for later commands. When you supply
`--hpc-target`, each printed command sets `RESEARCH_HPC_TARGET` for that
command only. Verify the SSH profile and remote paths before planning
or submitting. Choosing an SSH profile alone does not select the target’s
remote paths.

The scaffold keeps runtime/tool setup reusable by referencing:

- `analysis.tools.<tool>.runtime_profile`
- `compute.tool_profiles.<profile>`

For FEAT, the scaffold uses `runtime_profile: fsl`.

For FEAT scaffolds, `rp project init bids-analysis --tool feat` writes a
container-ready `compute.tool_profiles.fsl` by default:

- `compute.tool_profiles.fsl.local.execution_backend: native`
- `compute.tool_profiles.fsl.slurm.execution_backend: apptainer`
- `compute.tool_profiles.fsl.slurm.container.enabled: true`

Generated compatibility scaffolds may include provider-style path fallbacks.
Review them before SLURM execution. A provider-neutral public configuration
uses explicit environment-owned values such as:

- `container.image: ${RP_FSL_CONTAINER_IMAGE:-docker://vnmd/fsl_6.0.7.4:latest}`
- `container.image_name: fsl_6.0.7.4.sif`
- `container.image_root: ${RP_REMOTE_CONTAINER_ROOT}`

The scaffold intentionally leaves `compute.tool_profiles.fsl.slurm.modules` and
`compute.tool_profiles.fsl.slurm.pre_activate_commands` unset. In the current repo, that is the
safest way to preserve generic site/runtime setup through base `compute.slurm.modules`,
`compute.slurm.pre_activate_commands`, and optional `WORKSPACE.yaml hpc.runtime_defaults`.

The checked-in provider-neutral examples do not choose a module stack, scratch
environment variable, or node-local temporary path. Before SLURM execution,
configure `RP_REMOTE_CONTAINER_ROOT` and any Apptainer cache or temporary
directories for the target site. Optional provider profiles may supply those
values, but they must be reviewed rather than treated as workspace defaults.

#### FEAT templates

`rp project init bids-analysis --tool feat` supports scaffold templates. The default is
`--template auto`, which keeps the generic FEAT scaffold unless the inputs clearly point to a known
tool profile.

Supply each initializer option once, with a nonempty value. The generic
template uses `*_desc-<ev>_events.txt` in the event directory and looks
for optional `*_desc-confounds_timeseries.tsv` files under the derivative
root. Use `--events-root` or `--confounds-root` to point either search
at a separate directory. An explicit confounds root makes those files
required. Keep the subject, optional session and `func/` layout there.

If a confound file matches, it must be a prepared headerless
[numeric matrix](#event-timing-and-confound-rows). If the generic pattern
matches a labelled TSV, prepare a separate matrix. After initialization,
use `--confounds-pattern` with `rp analysis design configure first-level`
to select it. This makes confounds required.

For fMRIPost-AROMA first-level FEAT inputs, provide the EV root during project creation:

```bash
rp project init bids-analysis \
  --project project-demo-feat \
  --tool feat \
  --template auto \
  --study-root "$BIDS_ROOT" \
  --derivative-root "$AROMA_ROOT" \
  --events-root "$EV_ROOT" \
  --confounds-root "$EV_ROOT" \
  --remote-study-root "$REMOTE_BIDS_ROOT" \
  --remote-derivative-root "$REMOTE_AROMA_ROOT" \
  --remote-events-root "$REMOTE_EV_ROOT" \
  --remote-confounds-root "$REMOTE_EV_ROOT" \
  --task-id exampletask
```

With `--events-root` or `--confounds-root`, `auto` selects
`fmripost-aroma-first-level` if the derivative directory name contains
`aroma` (case-insensitive). Otherwise, a derivative path containing both
`deepprep` and `bold` as directory names selects `deepprep-t1w-first-level`.
Both specialized templates require `--events-root` even when selected
automatically. You can also select a template explicitly:

```bash
rp project init bids-analysis \
  --project project-demo-feat \
  --tool feat \
  --template fmripost-aroma-first-level \
  --study-root "$BIDS_ROOT" \
  --derivative-root "$AROMA_ROOT" \
  --events-root "$EV_ROOT"
```

The fMRIPost-AROMA template generates:

- non-aggressively denoised AROMA BOLD inputs ending in `_desc-nonaggrDenoised_bold.nii.gz`
- external EV and confound roots under `analysis.external_input_roots`
- `*_desc-confounds_noGSR.txt` confound patterns
- `*_desc-<ev>_events.txt` EV patterns
- first-level settings suitable for pre-normalized derivative inputs

For DeepPrep BOLD inputs in T1w space, use the DeepPrep template:

```bash
rp project init bids-analysis \
  --project project-demo-feat-t1w \
  --tool feat \
  --template deepprep-t1w-first-level \
  --study-root "$BIDS_ROOT" \
  --derivative-root "$DEEPPREP_BOLD_ROOT" \
  --events-root "$EV_ROOT" \
  --confounds-root "$EV_ROOT" \
  --remote-study-root "$REMOTE_BIDS_ROOT" \
  --remote-derivative-root "$REMOTE_DEEPPREP_BOLD_ROOT" \
  --remote-events-root "$REMOTE_EV_ROOT" \
  --remote-confounds-root "$REMOTE_EV_ROOT"
```

The DeepPrep T1w template generates `*_space-T1w_desc-preproc_bold.nii.gz` BOLD patterns, external
EV/confound roots, noGSR confound patterns, and first-level settings for already-preprocessed inputs
with registration, motion correction, slice timing, BET, normalization, and smoothing off.

Both specialized templates use the events directory for confounds unless
you set `--confounds-root`. When the local directories coincide, the
initializer uses `--remote-events-root` for an omitted `--remote-confounds-root`.
When they differ, specify each remote location separately.

#### Choose one input per run

Batch discovery checks BOLD files only. A FEAT batch TSV requires all four
headers `subject_id`, `session_id`, `task_id` and `run_id`. Additional metadata
columns are preserved. Use the labels exactly as written, including case,
plus signs and zero padding. Every row needs a subject. A blank session,
task or run cell can select several distinct runs when that field has no
active selector. Avoid duplicate or overlapping rows.

`rp batch show` inspects the table structure and displays headers even
for a starter batch with zero rows. A missing BIDS file raises an error.
In a mixed project, the preprocessing default takes precedence. Pass
`--batch` with the FEAT batch name. Planning checks the workflow's column
requirements. Use literal labels without surrounding whitespace or
environment references. Metadata values remain literal. Check the
[preprocessing batch formats](how-to/hpc-setup.md#review-a-bids-batch-before-planning).

For older batches, correct misspelled headers or rediscover with a fresh
`--batch` name. Review the rows before replanning and use the same name
for planning and submission. Use explicit empty cells only for
intentional broad selections. Rediscover with explicit labels before
filtering on a blank field. Runtime planning requires a BOLD match for
every selected row.

All configured patterns contribute matches. A run must have one regular
`_bold.nii` or `_bold.nii.gz` file across those patterns. Narrow
`analysis.inputs.bold.patterns` in `config/analysis.yaml` to the intended
acquisition, direction, echo, space, resolution and description. Separate
files with the same four batch labels are ambiguous. Repeated matches to
the same resolved file are fine if the labels agree.

For older fMRIPost-AROMA projects, remove `desc-preproc` and wildcard fallback
patterns. Keep only the session and sessionless patterns for
`space-MNI152NLin6Asym_res-2_desc-nonaggrDenoised_bold.nii.gz`. If your model
needs preprocessed images, configure preproc-only patterns explicitly.
Rediscover the batch and review the selected runs before planning.

Runtime planning also checks all patterns for each model EV and for
confounds. Each EV needs its own regular timing file. Use `{bids_base}`
and `{ev_name}` to select run-specific timings. To reuse an identical
schedule for one condition across runs, specify an exact path such as
`{input_root}/shared/{ev_name}.txt`. Wildcard matches cannot authorize
reuse. Confounds must be run-specific. Optional confounds may be absent.
Ambiguous matches or conflicting run labels stop planning even for
optional inputs. Check `bold_path`, `ev_paths_by_name` and `confounds_path`
in each runtime plan step.

For example, suppose the synthetic run `sub-synthetic01_ses-01_task-exampletask_run-01`
has two images in `sub-synthetic01/ses-01/func/`. For an AROMA analysis, keep
the first pattern below and remove the second from the older project.

```text
{derivative_root}/{subject_dir}/{session_dir}/func/{bids_base}_space-MNI152NLin6Asym_res-2_desc-nonaggrDenoised_bold.nii.gz
{derivative_root}/{subject_dir}/{session_dir}/func/{bids_base}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz
```

Here `{bids_base}` is the run label above. It retains acquisition, direction
and echo when present and drops `space`, `res` and `desc`. For the scaffold's
`task_glm` model, check these filenames under the corresponding derivative,
EV and confound roots in `outputs/fsl-feat-plan.json` after local preflight.

```text
sub-synthetic01_ses-01_task-exampletask_run-01_space-MNI152NLin6Asym_res-2_desc-nonaggrDenoised_bold.nii.gz
sub-synthetic01_ses-01_task-exampletask_run-01_desc-condition_a_events.txt
sub-synthetic01_ses-01_task-exampletask_run-01_desc-condition_b_events.txt
sub-synthetic01_ses-01_task-exampletask_run-01_desc-button_press_events.txt
sub-synthetic01_ses-01_task-exampletask_run-01_desc-confounds_noGSR.txt
```

#### BOLD timing and volume count

Leave `analysis.stages.first_level.settings.tr` null to infer a constant
TR per run. Runtime planning checks every selected image before writing
designs. Use a single-file NIfTI time series with positive spatial
dimensions, at least two volumes and a real scalar integer or floating-point
datatype with matching `bitpix`. Additional axes must have length one.
The planner checks the header without loading voxel data. It converts
seconds, milliseconds or microseconds to seconds, so a header interval of
1250 ms gives `set fmri(tr) 1.25`.

Check matching BOLD JSON files in the image directory and its ancestors.
The search stops after the first directory that is a declared root, contains
`dataset_description.json` or sits directly under `derivatives/`. If no
declared root contains the image, this search stays in its directory.
For each configured root outside that search, the planner checks the root
and the corresponding subject, optional session and `func/` directories.
After resolving the configured roots, the planner rejects
symlinked search directories and matching sidecars encountered during
discovery. Use direct paths within each dataset.

Only one `bold.json` or `*_bold.json` file per level may have a subset of
the selected image's labels. Match case and zero padding exactly and use
each label once. For example, `run-1` and `run-01` are ambiguous while
`run-10` is a different run. A more local `RepetitionTime` in seconds
replaces an inherited value. Separate datasets must agree.

If neither the matching files nor the header supplies a usable TR, the
planner also checks matching BOLD JSON files for the same acquisition
in those locations and in sibling `derivatives/<pipeline>/` trees under
the raw root, using the same subject, session and `func/` layout. Only `space`,
`res` and `desc` may differ. Each fallback file inherits within its own
dataset. All effective intervals must agree. The search does not check
whether a corresponding image exists or scan arbitrary subdirectories.

When present, the JSON interval supplies the design TR and must match
the converted header within one relative machine epsilon for its storage
precision (2⁻²³ for NIfTI-1 or 2⁻⁵² for NIfTI-2). A zero header interval
or unspecified time unit requires JSON timing or an explicit override.

Use a finite positive numeric `settings.tr` in seconds only after checking
the acquisition. It replaces the inferred interval for **every** selected
run, including when a valid header and a single effective JSON value
disagree. Invalid headers, malformed or ambiguous metadata, frequency
units and `VolumeTiming` still stop planning. Check each step's `timing`
in `outputs/fsl-feat-plan.json` for `nvols`, `tr_seconds`, `source`,
the original `pixdim4` and `units`, and the metadata files and values.

#### Design configure

This example sets a one-second TR override for every selected run.
Omitted options keep their current settings. To restore per-run TR
inference, set `tr: null` in `config/analysis.yaml`. Add `--dry-run` to
inspect the updated YAML before saving. Supply each option once with
a nonempty value. Preview and save check `analysis.yaml` and compare
destinations with any local study and derivative mappings in
`config/dataset.yaml`. The editor works without that file or a compute
profile. Use `rp config validate` to check the full project. A SLURM preview
checks that the patterns can be translated to cluster paths. For a local
mirror, `rp hpc verify data` resolves selected inputs locally before
checking their remote paths. Runtime planning checks actual file matches
and volume counts where FEAT runs.

```bash
rp analysis design configure first-level \
  --project project-demo-feat-t1w \
  --bold-space T1w \
  --bold-desc preproc \
  --confounds-root "$EV_ROOT" \
  --remote-confounds-root "$REMOTE_EV_ROOT" \
  --confounds-pattern "desc-confounds_noGSR.txt" \
  --tr 1.0 \
  --hpf 100 \
  --smooth-mm 0 \
  --norm off \
  --motion-correction off \
  --slice-timing off \
  --bet off \
  --prewhiten on
```

Changing just `--confounds-pattern` keeps the current search root.
A suffix such as `desc-motion.txt` selects `{bids_base}_desc-motion.txt`
in each run's `func/` directory. With `--confounds-root`, use a suffix
or a full pattern starting with `{input_root}/`. Either option makes
confounds required. Changing a local directory clears its previous remote
destination. Supply the corresponding remote option again for that site.
A remote-only change needs one unambiguous local root for the input.
Changing a root updates placeholder prefixes and leaves literal absolute
patterns unchanged. Before moving files, replace the old absolute prefix
with `{input_root}/` for an input with its own root, or `{derivative_root}/`
for confounds still under the derivative directory.

Use a direct project directory and a regular `config/analysis.yaml`
without symbolic or hard links. A successful save atomically replaces
that file. Avoid simultaneous edits because the command does not lock
the file. Check `analysis.stages.first_level.settings` in the preview
and compare each runtime step's `settings` with its generated FSF.

| Setting | Accepted values and interpretation |
| --- | --- |
| `tr` | A positive number of seconds, or `null` for [run-specific inference](#bold-timing-and-volume-count). Use an unquoted plain number in YAML. |
| `hpf` | Positive cutoff in seconds. High-pass filtering is enabled, so zero and negative values cannot turn it off. |
| `smooth_mm` | Nonnegative smoothing width (FWHM) in millimetres. Zero disables smoothing. If the legacy `smooth` field is present too, the values must agree. An explicit `--smooth-mm` replaces both with a single `smooth_mm` value. |
| `delete_vols` | YAML only. Use a nonnegative integer and leave at least two volumes in every run. This check alone cannot establish design rank. |
| `norm`, `mc`, `bet`, `prewhiten` | Use `on` or `off` on the command line. In YAML use 0, 1, `false` or `true`. |
| `slice_timing` | 0 disables correction, 1 selects regular ascending order, 2 regular descending and 5 interleaved even then odd zero-based indices. Modes 3 and 4 need an order or timing file that this renderer cannot supply. |

**`--slice-timing on` always selects regular ascending order.** Check
the acquisition order yourself. The command does not infer it from
BIDS metadata. Set modes 2 or 5 directly in YAML when appropriate.

If a key is absent, FEAT infers TR, uses a 100-second high-pass cutoff
and 5 mm smoothing, enables normalization and prewhitening, and leaves
volume deletion, motion correction, slice timing and BET off. Check the
explicit values written by the project template. Generic and DeepPrep
T1w projects set `norm: 0`, while fMRIPost-AROMA sets `norm: 1`.
DeepPrep T1w also disables smoothing.

Only `tr` accepts `null`. Use finite decimal numbers. The CLI accepts exponent notation for
TR, cutoff and smoothing. Outside `tr`, quoted decimal numbers also
work for cutoff and smoothing, and quoted integers work for counts
and codes. Nonzero values that round to zero are rejected.

#### Event timing and confound rows

Use plain numeric text for the files supplied directly to FEAT. Separate
values with spaces or tabs. Blank lines are ignored. Omit headings and
comments. Resolve missing values before preparing the files. Use finite
decimal numbers with ASCII digits, optionally signed or in scientific
notation. A nonzero value must remain nonzero after conversion.

- For each EV, supply exactly three values per row in order. Give the
  onset in seconds, duration in seconds and amplitude. Negative onsets,
  zero durations and signed amplitudes are allowed. A duration cannot be
  negative. A zero-amplitude event still counts as a row.
- For confounds, use the same number of columns on every row and one
  row per retained BOLD volume, in acquisition order. Prepare this
  numeric matrix separately from any labelled confounds table.

With five input volumes and `delete_vols: 2`, the FSF still specifies
`npts` of five. Provide three confound rows, starting with the third
volume. Event time zero is the start of that first retained volume.
The planner uses the supplied rows and onsets unchanged. See the
[FEAT user guide](https://fsl.fmrib.ox.ac.uk/fsl/docs/task_fmri/feat/user_guide.html)
and [FSL motion outlier guidance](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/motion_outliers.html).

#### Empty EV policy

An EV file can be empty in one run and contain events in another.
The FEAT project initializer writes `as_zero`. Omitting the policy
defaults to `fail`. Use one of those exact strings.

```yaml
analysis:
  stages:
    first_level:
      validation:
        empty_ev_policy: as_zero
```

With `as_zero`, an existing blank file produces FEAT's `Empty (all zeros)`
shape without a custom file or temporal derivative for that run.
With `fail`, a blank file stops planning. A comment-only file is invalid
under either policy.

Every EV in `ev_order` needs a file, even when `allow_missing_evs` is set.
Use an empty file with `as_zero` only when the run truly had zero events
for that condition. Recover missing timing data before planning. If you
change the EVs or their order, update the model's contrast weights to match.
Malformed non-empty EV files fail validation. A run command can override
the empty-file policy for one plan or submission:

```bash
rp run plan analysis bids \
  --project project-demo-bids-feat \
  --stage first_level \
  --empty-ev-policy fail
```

The run manifest carries the policy to SLURM. In each runtime plan step,
`empty_evs` names EVs with blank files. `affected_contrasts` lists only
contrasts assigning those EVs a nonzero weight. Weights are unchanged.
A file with only zero-amplitude events still has rows and can yield an
all-zero regressor without triggering either list. Check estimability
before interpreting any contrast.

#### Output descriptors

First-level outputs use the selected run's BIDS-like stem by default:

```text
sub-001_ses-01_task-exampletask_dir-AP_run-01.feat
```

Projects can optionally add a BIDS-style `desc` label to generated FEAT and FSF output names:

```yaml
analysis:
  stages:
    first_level:
      outputs:
        desc: modelA
```

This renders output stems such as:

```text
sub-001_ses-01_task-exampletask_dir-AP_run-01_desc-modelA.feat
sub-001_ses-01_task-exampletask_dir-AP_run-01_desc-modelA.fsf
```

The run commands also accept a one-off override:

```bash
rp run submit analysis bids \
  --project project-demo-bids-feat \
  --stage first_level \
  --output-desc modelA \
  --run-id feat-model-a
```

Review the reported local files and commands before authorizing staging and
submission with `rp run submit analysis bids --run-id feat-model-a --execute`.
Omitted options keep the reviewed selection. Explicit options must match
the saved stage, model, output descriptor, empty-EV policy, batch, selectors
and remote connection. Use a new run ID to change any of these settings.

The label must contain only letters and numbers, matching the usual BIDS label style. The resolved
descriptor is recorded in the run manifest so local planning and remote SLURM execution agree on
output names.

#### Subject filters

Discovery, analysis planning and data verification choose each subject,
session, task and run selector independently. A command-line value overrides
the first-level stage setting, which overrides the dataset default. Each
configured field accepts a label or a nonempty list of alternatives.
Rows must match every active field. Each requested label must occur in the resulting
rows. Supply multiple subjects together or repeat `--subject-id`. Repeating
a session, task or BIDS run option requires the same label each time.
The optional prefix can vary, but zero padding must match. Conflicting
values stop the command. Omit an unused option instead of
supplying an empty value.

In `config/analysis.yaml`, all three references under `analysis.defaults`
must resolve even when a run specifies `--model`. Set `stage` to
`first_level`, the only supported stage, `tool` to `feat` for FEAT, and
`model_ref` to the exact model name. Use names without surrounding
whitespace. The stage can override the tool and model. A run's `--model`
takes precedence. Omit an optional YAML override or set it to `null`
to inherit the next default.

Each tool key must match the name declared by its analysis adapter.
Set its `runtime_profile` to the compute profile name. If you define
`compute.tool_profiles` in `config/compute.yaml`, include a mapping for
that profile.

Use `subject_id`, `session_id`, `task_id` and `run_id` in the stage or
dataset. The task aliases `task` and `task_label` must agree with any other
task setting at the same active level. Use strings for labels and quote
padded numbers such as `"02"`. An integer run ID of `2` selects `run-2`.
Replace empty lists or blank settings with `null` and remove empty list
items. To leave a field unrestricted, omit it at every level.

Use `--session-id` during discovery or verification. For run commands,
configure `analysis.stages.first_level.session_id` or use a batch scoped
to that session and check the configured defaults.

In an analysis run command, `--run-id` names the workflow run and
`--row-run-id` selects the BIDS acquisition run. For example, select
run 02 of the study task for two subjects from an existing batch.

```bash
rp run plan analysis bids \
  --project project-demo-bids-feat \
  --stage first_level \
  --batch feat_first_level \
  --subject-id 001 002 \
  --task-id study \
  --row-run-id 02 \
  --run-id study-pair
```

For BIDS rows, shorthand labels such as `001` are matched the same way as full labels such as
`sub-001`. The filtered batch is written under the run directory, and the run manifest records the
source batch, source row count, filtered row count, and normalized filters. This keeps the original
project batch unchanged.

Discovery, including `rp run submit analysis bids --discover`, writes to the
project batch before planning. It can fill the untouched four-column starter
header or reuse the same columns and ordered rows. Choose a fresh `--batch`
to change the selection and a fresh `--run-id` for the new plan. Omit
`--discover` when authorizing a saved plan. Older plans without a reviewed
script and destination, or plans marked `--dry-run`, need a new run ID.

With no active selectors, the plan uses the original project TSV. In either
case `batch.source_sha256` covers the bytes of the TSV named by `batch.path`.
FEAT checks this digest and the row count before building its runtime plan.
Replan under a new workflow run ID after any batch edit, including row
reordering. Managed runs require both values. The digest excludes images,
timings and confounds.

For `rp batch discover analysis bids` and `rp hpc verify data`, use `--run-id`
for the BIDS run label. In a project with both workflows, use
`--workflow analysis` for a custom or shared verification batch. Without
a workflow or batch, distinct defaults select preprocessing. An explicitly
named verification batch must exist and contain rows. Analysis verification
and selected-only sync use the configured default stage and its model.
A separate run's stage and model overrides do not carry over. Verification
resolves the batch, selectors and local inputs before contacting the host
over SSH. It may require host-key acceptance, authentication or MFA.

FEAT resolves the selected rows together. Remove overlapping run rows,
use run-specific confounds and name an exact timing file when intentionally
sharing it for the same EV. Verification checks path presence under the
roots used by the runtime templates. Resolve conflicting root mappings or
destinations shared by different files before retrying.

```bash
rp hpc verify data \
  --workflow analysis \
  --project project-demo-bids-feat \
  --batch feat_first_level \
  --subject-id 001 002 \
  --task-id study \
  --run-id 02 \
  --profile <profile> \
  --role login
```

Inspect the returned remote check report; command completion alone does not
prove data or infrastructure readiness.

For filtered SLURM runs, `batch.local_path` identifies the workstation copy.
`batch.path` and `batch_manifest` identify the TSV under the remote run's
`inputs/` directory, even when artifacts live outside the workspace. Use
absolute remote roots for execution.

To inspect local staging separately, create a `run slurm` plan with an
inspection-only ID and the same SSH profile and role as the example below.
A preview with a different profile only prints commands. With the planned
profile the example makes no remote call. It writes
the local stage plan and changes the status to `stage-prepared`, which
makes that ID ineligible for `run submit`. Look for the filtered file
under `hpc/stage/inputs/`.

```bash
rp hpc stage \
  --run-id <inspection-id> \
  --profile <profile> \
  --role login

find "artifacts/runs/<inspection-id>/hpc/stage" -maxdepth 3 -type f
```

For submission, use a separate fresh ID with `rp run submit`. You can
review that command's local stage plan before adding `--execute`.

If an older filtered plan lacks `batch.local_path` or uses a workstation
path for the job, replan under a fresh run ID. Check the local and staged TSV
against `batch.source_sha256` and review the remote destination before submission.

### External analysis input roots

External input roots are a generic analysis-scoped way to declare input roots that live outside the
workspace and outside the main BIDS derivative root.

Use `analysis.external_input_roots` for reusable named roots:

```yaml
analysis:
  external_input_roots:
    evs:
      local_root: ${STUDY_EV_ROOT:-}
      remote_root: ${STUDY_REMOTE_EV_ROOT:-}
      sync_enabled: true

  inputs:
    evs:
      root_ref: evs
      patterns:
        - "{input_root}/{subject_dir}/{session_dir}/func/{bids_base}_desc-{ev_name}_events.txt"
```

For FEAT root or confound pattern edits, use literal root names and
`root_ref` values. To keep path placeholders in `local_root` or
`remote_root`, change the environment values. Setting `--events-root`
or `--confounds-root` writes a resolved path even when it points to the
same directory as a placeholder. This can clear `remote_root`. Supply
`--remote-events-root` or `--remote-confounds-root` as needed.

Rules:

- Choose a named `root_ref` or an inline `root` for each input. For older configurations with both, check the intended path. To keep the named root, move its remote path into that declaration and remove the inline `root` and `remote_root`.
- Without either field, a matching name in `external_input_roots` supplies the input root. If `external_input_roots.confounds` conflicts with a derivative pattern, set `--confounds-root` explicitly to move the search or remove the stale declaration to keep using the derivative directory.
- Use exact root names and path strings without surrounding whitespace. An omitted, empty or null `remote_root` leaves the destination unspecified. Spaces within paths are allowed.
- Give a shared local directory one remote destination. To move only one input, set its own local and remote paths together.
- Use nonempty strings for each pattern and YAML booleans for `required` and `validation.require_confounds`.
- local validation and `rp run plan analysis bids` stay lenient when the external root's `remote_root` env var is unset.
- `rp run slurm analysis bids` and `rp run submit analysis bids` stay strict for selected external analysis roots that are outside the workspace and need a remote destination.
- Project-wide data sync can include enabled external roots with configured destinations. Run staging alone does not ensure their contents are present. For selected sync, arrange external EV and confound files separately and check their expected paths with `rp hpc verify data`.
- Start BOLD patterns with `{derivative_root}/`. Confounds without their own root can use it too. For an EV or confound input with a declared root, replace a stale `{derivative_root}/` prefix with `{input_root}/` even when the directories coincide. The aliases `{ev_root}/` and `{confounds_root}/` work for their respective inputs.
- Local FEAT accepts a symbolic link when its target stays within the search root. Any run or EV labels on either path must agree with the selected run and condition. A shared timing path such as `{input_root}/shared/{ev_name}.txt` can omit run labels. Selected sync and verification require a direct match for the file. A link alone is insufficient. Declare a separate root for files elsewhere.
- SLURM planning translates absolute patterns under these roots when the root is literal. Use a root placeholder if the root contains glob characters or substitutions. Keep wildcards in the relative path and end the pattern with a filename, without a trailing `/` or `/.`.
- A nested sync destination does not change a template's search path. If the paths disagree, selected sync leaves that file out and lists the runtime destination for verification.

### FSL runtime backend

The FSL runtime backend keeps `research-core` generic and lives in
`packages/research-neuro/src/research_platform/neuro/fsl/`.

The FEAT first-level runtime supports:

- `execution_backend: native`
- `execution_backend: apptainer`
- `execution_backend: singularity`

Runtime config stays under the existing tool-profile contract. The following
is a reviewed provider-neutral example override, not a verbatim representation
of every generated compatibility scaffold:

```yaml
compute:
  tool_profiles:
    fsl:
      local:
        execution_backend: native
        environment:
          FSLOUTPUTTYPE: NIFTI_GZ

      slurm:
        execution_backend: apptainer
        environment:
          FSLOUTPUTTYPE: NIFTI_GZ
        container:
          enabled: true
          backend: apptainer
          image: ${RP_FSL_CONTAINER_IMAGE:-docker://vnmd/fsl_6.0.7.4:latest}
          pull_mode: if_missing
          image_name: fsl_6.0.7.4.sif
          image_root: ${RP_REMOTE_CONTAINER_ROOT}
```

Container behavior:

- if `container.image` is a prebuilt `.sif`, FEAT runs it directly
- use a literal filename for `container.image_name` and put site variables in `container.image_root`
- for `docker://...` with `pull_mode: if_missing`, preparation reuses a nonempty
  regular file at the configured destination and rejects a symlink. If absent,
  it creates the parent directory as needed, pulls to a private temporary
  directory alongside the destination and publishes the image with a hard link
  without overwriting another file. The cache filesystem must support hard links.
- no separate manual `apptainer pull` step is required in the normal `rp run slurm analysis bids` / `rp run submit analysis bids` flow
- cluster-specific module loading still belongs in base `compute.slurm.modules` or scaffold-time
  `WORKSPACE.yaml hpc.runtime_defaults`, not in the FEAT tool profile

FEAT workflow order for SLURM-backed runs:

- `bids_analysis_plan`
- `bids_analysis_container_prep`
- `bids_analysis_unit` fan-out
- `bids_analysis` verification of the complete set of unit receipts and minimum products

FEAT unit jobs do not materialize `docker://...` images inline. The one-time prep step
builds or reuses the shared `.sif`, writes `_container-ready.txt`, and only then allows per-run FEAT
jobs to start.

FEAT runtime outputs preserve subject/session structure when those labels are available in the
selected batch rows. For example, a first-level run writes:

- `outputs/fsl_feat/sub-001/ses-01/sub-001_ses-01_task-exampletask_dir-AP_run-01.feat`
- `outputs/fsf/sub-001/ses-01/sub-001_ses-01_task-exampletask_dir-AP_run-01.fsf`

When a run has no session label, omit the `ses-*` segment rather than creating an empty directory.

Choose a **fresh result destination** for every active FEAT run. Even
an empty or apparently complete `.feat` directory blocks runtime planning.
Keep `overwrite.results: false`. Use a new run ID to preserve previous
results. Start the managed workflow with empty `outputs/`. It saves
`runtime-review.json` beside the manifest. Keep it with the plan, executable
command preview and designs. If any are missing or changed, preserve the
old run and replan with a new ID.

Keep each design's resolved BOLD, EV and confound files in place with
one link per file. Managed execution repeats timing resolution with the
same TR override, if any. Even a new matching timing sidecar can change
the evidence and require a fresh run. Keep one BOLD image per FSL
basename. Move competing files such as a second `.nii`, an Analyze
pair or an extensionless copy elsewhere. These checks follow the
design's selected paths without discovering additional runs.

In direct adapter calls an identical generated `.fsf` can stay in place. To revise a
different design at the same location, explicitly set `overwrite.design: true`
in the stage and review the new file. Both switches take YAML booleans
and default to false. Keep generated files unlinked and use stable directories
with one writer. To replace a design, you must own it and have owner
read permission. The replacement keeps only the owner's existing
read and write permission bits.
Design updates always leave `fmri(overwrite_yn)` off.

Each step lists minimum `expected_products` relative to its `.feat`
directory. Look for `design.fsf`, `design.mat`, `mask`, `filtered_func_data`,
`stats/sigmasquareds` and one `stats/peN` per real modeled EV. Active
temporal derivatives count separately. An empty EV retained as zero has
no derivative. Extra nuisance columns enter the preflight width check,
but their PEs are outside this minimum. For contrasts also check `design.con`
and each `stats/copeN` and `stats/varcopeN`. See the
[FSL output guide](https://fsl.fmrib.ox.ac.uk/fsl/docs/task_fmri/feat/feat_output.html).
The FSL profile's `environment` applies to the native FEAT process or
inside the selected container. Use distinct shell variable names with
nonempty values. `FSLOUTPUTTYPE` defaults to `NIFTI_GZ` (`.nii.gz`) and
also supports `NIFTI` (`.nii`). For Apptainer or Singularity, set
`container.enabled` to the YAML boolean `true` without quotes and avoid
commas in values because they separate assignments. For native FEAT
(the default if `execution_backend` is absent), omit `container.enabled`
or set it to unquoted `false`. Put SLURM job variables such as host cache
paths in `compute.slurm.environment` and regenerate existing plans.

The managed runner checks that each unit created the declared files and
rechecks their metadata at aggregation. Preserve the
[attempts and receipts](../packages/research-core/README.md#managed-bids-receipts).
Review the actual outputs, logs and diagnostics.
A file, report or successful process exit alone cannot establish valid completion
or scientific correctness.

#### Container troubleshooting

On shared HPC filesystems, the one-time Apptainer build can still feel slow because unpacking and SIF
creation are metadata-heavy and I/O-heavy. In practice this often looks like a long wait in
`bids_analysis_container_prep` even though FEAT itself has not started yet.

Advanced operator guidance, requiring review against the target site's
documentation and preserving failed evidence:

- check that the cached image matches the intended source. Reuse checks the
  file type and size but cannot establish image identity.
- concurrent pulls may race to publish the image. If preparation fails,
  preserve logs, remaining temporary files and scheduler evidence for diagnosis.
- if the prep job is still making progress but is close to its walltime limit, increase prep runtime
  before increasing memory
- use more CPU only as a secondary tuning pass; the bottleneck is often shared-filesystem I/O rather
  than CPU saturation

When operators want to warm the image before launching a full FEAT run, an
out-of-band prebuild is a valid workflow. This optional operator example is
provider-neutral in its placeholders only: choose scheduler resources and make
Apptainer available using the target site's documented method before running
it. This direct scheduler/container example is not automatic `rp` behavior and
has no live-cluster validation. Use it only for a fresh destination with
no other writers. Match the image reference, root and filename in your profile.

```bash
salloc --cpus-per-task=2 --mem=32G --time=02:00:00

: "${RP_REMOTE_CONTAINER_ROOT:?Set RP_REMOTE_CONTAINER_ROOT for this site}"
TMP_BASE="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${TMP_BASE%/}/apptainer-cache}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${TMP_BASE%/}/apptainer-tmp}"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$RP_REMOTE_CONTAINER_ROOT"
cd "$RP_REMOTE_CONTAINER_ROOT" || exit 1
command -v apptainer >/dev/null || {
  echo "Make Apptainer available using this site's documented method." >&2
  exit 1
}
apptainer pull fsl_6.0.7.4.sif docker://vnmd/fsl_6.0.7.4:latest || exit 1
apptainer exec "$RP_REMOTE_CONTAINER_ROOT/fsl_6.0.7.4.sif" fslversion
```

The manual pull writes directly to the destination. If it fails, treat
any remaining file as untrusted. Preserve it for diagnosis and choose
a fresh destination in your profile before retrying. The normal
`bids_analysis_container_prep` step can reuse a nonempty file even
if the download stopped early.

Automatic identity binds:

- workspace root
- dataset root
- derivative root
- selected analysis external input roots
- run output root

The binds use the same host and container path, so FEAT FSF files do not need path rewriting.

Non-interactive FEAT runs are headless by default:

- `FSL_FEAT_WATCH=0`
- `BROWSER=false`

This suppresses watcher/browser launch behavior while still generating the normal FEAT report files.

### Model authoring

`rp analysis model` manages first-level FEAT models in
`project/<overlay>/config/analysis/models/<name>.yaml`. Match the spelling
and case of existing project and model names. Each filename stem must
match the nonempty string `model.name` exactly. Select a model
for a run with `rp run ... analysis bids --model <name>`. The CLI can
infer `--tool` from `analysis.defaults.tool`. Model commands use the local
workspace and current environment without loading site defaults.
Higher-level FEAT settings stay outside this command.

Choose one way to create a model. Supply explicit EVs and contrasts,
use `--interactive` for guided entry, or select a template with
`--template`. Supply each option once except `--contrast`, which you
can repeat for distinct contrasts. Separate EV names with spaces or
commas.

```bash
rp analysis model init example_glm \
  --project project-example-feat \
  --ev-order condition_a condition_b condition_c instruction \
  --derivative-on condition_a condition_b condition_c \
  --nonconvolved instruction \
  --contrast "task_gt_baseline:1,1,1,0" \
  --contrast "condition_c_gt_others:-1,-1,2,0"
```

For guided entry, leave optional EV lists blank to disable those options.
Enter a blank line after the last contrast to finish. End of input aborts
the wizard without saving.

```bash
rp analysis model init example_glm \
  --project project-example-feat \
  --interactive
```

Alternatively, `--template basic` starts with two conditions, temporal
derivatives enabled for both and a contrast.
`--template blank` creates a draft that needs EVs and contrasts before
validation, copying or use. For ordinary models, `init` and `copy` check
the model before writing, even with `--force`. Copy to a different name.
Use direct project and config directories with regular UTF-8 files,
free of symbolic and hard links. New model files use mode `0600`.
Replacing a model keeps its basic permission bits. Avoid simultaneous
edits because the commands check for changes without locking the files.

If a save reports a cleanup failure, inspect the named files in
`config/analysis/models/` before retrying. Keep any independent edits.
Remove a leftover temporary link only after confirming which file to keep.

Use `${NAME}` or `${NAME:-default}` for environment placeholders. For
models using them, `show --format summary` points to `show --format yaml`
to inspect the saved text without printing expanded values. Validation
and copying check the resolved model. A copy keeps literal placeholders
and metadata, so validate it again in the intended environment. Use
single-line values and keys without colons to preserve the model in YAML.

```bash
rp analysis model copy example_glm example_glm_v2 \
  --project project-example-feat

rp analysis model show example_glm \
  --project project-example-feat \
  --format summary

rp analysis model show example_glm \
  --project project-example-feat \
  --format yaml

rp analysis model validate example_glm \
  --project project-example-feat

rp analysis model validate --all \
  --project project-example-feat
```

When editing YAML, use indented lists for EVs, contrasts and weights.
Put the dash before each contrast on its own line. This minimal
`task_glm.yaml` omits temporal derivatives.

```yaml
model:
  name: task_glm
  ev_order:
    - condition_a
    - condition_b
  contrasts:
    -
      name: a_minus_b
      weights:
        - 1
        - -1
```

- Give `ev_order` a nonempty list of unique EV names. Use one name per
  item. Split older combined strings into separate items. Use printable
  names without spaces or commas.
- Use lists of unique names from `ev_order` for `derivative_on` and
  `nonconvolved`. Omit either field or use `[]` to disable it. Replace
  `null` with `[]`. This adapter excludes overlap between the two lists.
- Add at least one entry to `contrasts`. Give each a unique printable
  string `name` without outer whitespace. Spaces, `+` and `#` inside
  titles are fine. Quote numeric-looking names in YAML.
- Use printable text without double quotes, backslashes, dollar signs
  or square brackets in EV names, contrast names and paths written into
  the FSF. Check the full BOLD, confound, EV and output paths, including
  parent directories. These restrictions keep quoted FSF fields literal.
- Supply one `weights` list per contrast with one value per EV in
  `ev_order`, including any empty EV. Give at least one EV a nonzero
  weight. Negative-only and zero-sum contrasts are allowed. The renderer
  inserts a zero after each EV with an active temporal derivative.
- Use finite numbers or quoted decimal or scientific notation with ASCII
  digits. CLI and quoted weights must fit a double without rounding a
  nonzero value to zero. Plain integers must be exactly representable.
  Quote very small YAML weights to check them before conversion. These
  checks do not assess rank or contrast estimability.

For older flat files, indent the model fields under a top-level `model`
mapping. Give each model its own name and matching filename. For example,
`task_glm.yaml` must declare `model.name` as `task_glm`. Check references
after renaming. Configuration validation, planning and selected input
checks verify every model's identity and validate the selected model's
contents. A named model check inspects just that file. Use `--all` to
validate the contents of every model.

### Planning example with external inputs

```bash
rp project init bids-analysis \
  --project project-demo-bids-feat \
  --study-root /data/studies/demo-bids \
  --derivative-root /data/studies/demo-bids/derivatives/fmriprep \
  --tool feat

rp batch discover analysis bids \
  --project project-demo-bids-feat \
  --stage first_level

rp run plan analysis bids \
  --project project-demo-bids-feat \
  --stage first_level \
  --run-id feat-plan

rp run slurm analysis bids \
  --project project-demo-bids-feat \
  --stage first_level \
  --run-id feat-slurm
```

### Outputs

- canonical data stays in `datasets/`
- ephemeral run outputs stay in `artifacts/runs/<run_id>/`
- FEAT outputs are written under the run output root and are not published back by default

## See also

- [First-level FEAT on SLURM](how-to/run-feat-first-level-on-slurm.md)
- [HPC setup](how-to/hpc-setup.md)
- [HPC troubleshooting](how-to/hpc-troubleshooting.md)
- [ADR-0003](decisions/ADR-0003-tabular-merge-clean-split-preprocessing.md),
  [ADR-0008](decisions/ADR-0008-analysis-action-and-first-level-feat.md),
  [ADR-0009](decisions/ADR-0009-run-local-filtered-batches.md),
  [ADR-0020](decisions/ADR-0020-tabular-run-identity-and-execution-claims.md),
  [ADR-0021](decisions/ADR-0021-transactional-tabular-outputs.md)
