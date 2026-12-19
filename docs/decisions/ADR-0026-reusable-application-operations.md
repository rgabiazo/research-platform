# ADR-0026: Reusable application operations

## Status

Accepted

## Context

The CLI coordinates configuration, scientific workflows and execution. Reusing
these workflows from Python or another interface requires access to the same
decisions, validation and evidence that the CLI uses. Direct scientific
calculations also need to remain independently callable.

## Decision

Place reusable workflow decisions in their owning modules outside CLI handlers
unless a specific reason for an exception is documented. Apply this convention
to new behaviour and when changing an existing consequential decision, such as
selection, scientific admissibility, execution authorization, or publication.
Extract the affected decisions along their ownership boundaries as needed,
keeping unrelated code outside the change. Core owns
cross-package composition, while scientific semantics and remote mechanics stay
in their respective packages. Prefer plain functions and small records with
fields that callers need. Keep existing serialized contracts where required.

Each operation should name its inputs, results, expected domain errors and
recovery responsibility. Pass an explicit request and resolved settings or
input snapshots as needed. The owning operation validates its contract,
delegates domain checks to the responsible packages and revalidates relevant
inputs, reviewed identities and ownership at effect boundaries. Return plans,
commands, script bytes, decisions, diagnostics or outcomes as appropriate.
Represent expected failures with typed domain errors and carry relevant evidence
in results or errors. Clients own argument parsing, formatting, printing, prompts,
exit codes and process termination.

Declare the effects and authorization of each operation.

- Inspection and in-memory planning may read the supplied local configuration,
  data or recorded state within the declared scope. They perform no writes or
  remote contact.
- Persistence explicitly identifies the local destinations, admission checks
  and publication policy.
- Remote contact, including read-only queries, requires an explicit request
  authorizing that scope.
- Execution requires explicit authorization for the intended work and applies
  the workflow's admission and validation rules. The owning workflow determines
  recovery and reports committed or partial work, receipts, residual uncertainty
  and recovery paths where relevant. Preserve uncertain evidence and allow
  retries only under the owning workflow's policy.

For example, managed local tabular planning renders a manifest and script in
memory, then persists reviewed controls under the run ID. A plan command can
therefore write files without launching the scientific calculation.
[ADR-0020](ADR-0020-tabular-run-identity-and-execution-claims.md) governs the
permitted transition to execution, and
[ADR-0021](ADR-0021-transactional-tabular-outputs.md) governs local scientific
output publication and failure evidence.

## Consequences

This convention allows future clients to reuse workflow decisions directly.
Preserve existing command effects, scientific behaviour and reviewed-plan
compatibility when extracting operations. Test parity and effect boundaries for
each changed route. The convention is independent of any shared result schema or
application framework. The [architecture overview](../../ARCHITECTURE.md#where-to-find-workflow-decisions)
indexes existing decision locations for incremental work. Current support
remains governed by the [capability matrix](../capabilities.md).
