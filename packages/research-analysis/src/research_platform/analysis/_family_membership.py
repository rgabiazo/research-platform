"""Compare supplied hypotheses with their declared identities."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .tabular_associations import TabularAssociationWorkflowSpec


def planned_group_keys(
    records: Iterable[Mapping[str, Any]], columns: Sequence[str],
    identifier: Callable[[str, Any], str | None],
) -> set[tuple[str, ...]]:
    """Read exact group declarations using the consuming table's identity rules."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("planned_groups requires a nonempty collection of group mappings.")
    keys = set()
    for record in records:
        if not isinstance(record, Mapping) or record.keys() != set(columns):
            raise ValueError("Each planned_groups entry must specify exactly the grouping columns.")
        parts = []
        for column in columns:
            value = identifier(column, record[column])
            if value is None:
                raise ValueError("planned_groups contains an invalid group identifier.")
            parts.append(value)
        key = tuple(parts)
        if key in keys:
            raise ValueError("planned_groups contains duplicate group identities.")
        keys.add(key)
    if not keys:
        raise ValueError("planned_groups must contain at least one group.")
    return keys


@dataclass(frozen=True)
class Membership:
    planned: int | None
    matched: int | None
    mixed_scope: bool
    missing_methods: tuple[str, ...]

    def complete(self, supplied: int) -> bool:
        return not self.mixed_scope and self.planned == self.matched == supplied


@dataclass(frozen=True)
class FamilyEligibility:
    executable: bool
    code: str
    reason: str | None = None
    error: bool = False


def family_eligibility(
    group: Mapping[str, int], members: Membership | None, *,
    has_spec: bool, correction_method: str | None, supplied: bool,
    has_supplied_families: bool, unresolved: bool, p_value_policy: str,
) -> FamilyEligibility:
    """Choose the producer's family eligibility and highest-priority diagnostic."""
    if not has_spec:
        return FamilyEligibility(False, "missing_multiple_testing_spec", "missing_multiple_testing_spec")
    if correction_method != "benjamini_hochberg":
        return FamilyEligibility(False, "multiple_testing_method_deferred", "multiple_testing_method_deferred")
    if supplied and not group:
        reason = None if has_supplied_families else "no_supplied_rows"
        return FamilyEligibility(False, "no_supplied_rows", reason)
    if unresolved:
        return FamilyEligibility(False, "unresolved_membership", "unresolved_membership")
    if group and (group["n_ineligible"] or group["n_valid_p"] != group["n_family_total"]):
        return FamilyEligibility(
            False, "incomplete_family", "ineligible_or_invalid_results",
            error=bool(group["n_ineligible"]) or p_value_policy == "error",
        )
    if group and members and members.missing_methods:
        return FamilyEligibility(False, "incomplete_family", "missing_methods", error=p_value_policy == "error")
    if members and (
        members.mixed_scope
        or (members.planned is not None and group and not members.complete(group["n_family_total"]))
    ):
        return FamilyEligibility(False, "incomplete_family", "incomplete_membership", error=p_value_policy == "error")
    if members is None or members.planned is None:
        return FamilyEligibility(True, "supplied_family_only", "supplied_family_only")
    return FamilyEligibility(True, "multiple_testing_family_planned")


def family_membership(
    workflow: "TabularAssociationWorkflowSpec", rows: Sequence[Mapping[str, Any]], *,
    deferred: frozenset[str], partial: str, unsupported: set[str],
) -> dict[str, Membership]:
    """Count distinct planned pairs without allocating their Cartesian product."""
    outcomes = frozenset(v.variable_id for v in workflow.outcomes)
    predictors = frozenset(v.variable_id for v in workflow.predictors)
    covariates = tuple(v.variable_id for v in workflow.covariates)
    memberships = defaultdict(set)
    for family in workflow.families:
        for method_id in family.method_ids:
            memberships[method_id].add(family.family_id)
    domains = {}
    sizes = defaultdict(int)
    unsupported_families = set()
    external_methods = defaultdict(set)
    for method in workflow.methods:
        families = {method.family_id} if method.family_id else memberships[method.method_id]
        if method.method_name in deferred:
            for family_id in families:
                external_methods[family_id].add(method.method_id)
            continue
        ys = frozenset(method.outcome_ids) or outcomes
        xs = frozenset(method.predictor_ids) or predictors
        if method.method_id in unsupported:
            unsupported_families.update(families)
        adjustment = tuple(method.covariate_ids)
        if not adjustment and method.method_name == partial:
            adjustment = covariates
        for family_id in families:
            domains[family_id, method.method_id] = ys, xs, adjustment
            sizes[family_id] += len(ys) * len(xs)

    seen = defaultdict(set)
    represented_methods = defaultdict(set)
    for row in rows:
        family, method = row["family_id"], row["method_id"]
        if method in external_methods.get(family, ()):
            represented_methods[family].add(method)
        domain = domains.get((family, method))
        if domain is None:
            continue
        ys, xs, adjustment = domain
        y, x = row["outcome_id"], row["predictor_id"]
        if tuple(row["covariate_ids"]) != adjustment:
            continue
        # Populated IDs have already been checked against the declared columns
        # and sources. A column alone cannot establish an adjustment.
        if not adjustment and (row["covariate_columns"] or row["covariate_source_ids"]):
            continue
        if y in ys and x in xs:
            seen[family].add((method, y, x))
    return {
        family: Membership(
            planned=sizes.get(family),
            matched=len(seen[family]) if family in sizes else None,
            mixed_scope=family in sizes and (family in unsupported_families or family in external_methods),
            missing_methods=tuple(sorted(external_methods.get(family, set()) - represented_methods[family])),
        )
        for family in dict.fromkeys((*sizes, *external_methods))
    }
