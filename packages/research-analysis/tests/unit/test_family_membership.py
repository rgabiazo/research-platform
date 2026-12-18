import pytest

from research_platform.analysis._family_membership import FamilyEligibility, Membership, family_eligibility


@pytest.mark.parametrize("policy", ["warn", "error"])
def test_family_eligibility_resolves_competing_blockers_in_order(policy):
    members = Membership(planned=2, matched=1, mixed_scope=True, missing_methods=("external",))
    group = {"n_family_total": 2, "n_valid_p": 1, "n_ineligible": 1}
    options = {
        "has_spec": False, "correction_method": "none", "supplied": True,
        "has_supplied_families": True, "unresolved": True, "p_value_policy": policy,
    }
    assert family_eligibility(group, members, **options) == FamilyEligibility(
        False, "missing_multiple_testing_spec", "missing_multiple_testing_spec",
    )
    options["has_spec"] = True
    assert family_eligibility(group, members, **options) == FamilyEligibility(
        False, "multiple_testing_method_deferred", "multiple_testing_method_deferred",
    )
    options["correction_method"] = "benjamini_hochberg"
    assert family_eligibility({}, members, **options) == FamilyEligibility(False, "no_supplied_rows")
    assert family_eligibility(group, members, **options) == FamilyEligibility(
        False, "unresolved_membership", "unresolved_membership",
    )
    options["unresolved"] = False
    assert family_eligibility(group, members, **options) == FamilyEligibility(
        False, "incomplete_family", "ineligible_or_invalid_results", error=True,
    )
    group["n_ineligible"] = 0
    assert family_eligibility(group, members, **options) == FamilyEligibility(
        False, "incomplete_family", "ineligible_or_invalid_results", error=policy == "error",
    )
    group["n_valid_p"] = 2
    assert family_eligibility(group, members, **options) == FamilyEligibility(
        False, "incomplete_family", "missing_methods", error=policy == "error",
    )
    assert family_eligibility(group, Membership(2, 2, True, ()), **options) == FamilyEligibility(
        False, "incomplete_family", "incomplete_membership", error=policy == "error",
    )
    assert family_eligibility(group, Membership(2, 1, False, ()), **options) == FamilyEligibility(
        False, "incomplete_family", "incomplete_membership", error=policy == "error",
    )
    assert family_eligibility(group, Membership(2, 2, False, ()), **options) == FamilyEligibility(
        True, "multiple_testing_family_planned",
    )


@pytest.mark.parametrize("members", [None, Membership(None, None, False, ()), Membership(2, 0, False, ())])
def test_family_eligibility_distinguishes_preview_and_empty_results(members):
    options = {
        "has_spec": True, "correction_method": "benjamini_hochberg", "has_supplied_families": False,
        "unresolved": False, "p_value_policy": "error",
    }
    if members is None or members.planned is None:
        preview = FamilyEligibility(True, "supplied_family_only", "supplied_family_only")
    else:
        preview = FamilyEligibility(True, "multiple_testing_family_planned")
    assert family_eligibility({}, members, supplied=False, **options) == preview
    assert family_eligibility({}, members, supplied=True, **options) == FamilyEligibility(
        False, "no_supplied_rows", "no_supplied_rows",
    )


def test_family_eligibility_warns_about_supplied_only_evidence():
    group = {"n_family_total": 2, "n_valid_p": 2, "n_ineligible": 0}
    assert family_eligibility(
        group, Membership(None, None, False, ()), has_spec=True, correction_method="benjamini_hochberg",
        supplied=True, has_supplied_families=True, unresolved=False, p_value_policy="error",
    ) == FamilyEligibility(True, "supplied_family_only", "supplied_family_only")
