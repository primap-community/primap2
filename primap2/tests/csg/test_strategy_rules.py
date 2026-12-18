"""Tests for the strategy rule checking machinery in ``primap2.csg``.

The main focus is the :class:`~primap2.csg.RuleViolation` class, which is the
result of checking a :class:`~primap2.csg.StrategyDefinition` against a set of
rules via :func:`~primap2.csg.check_compliance` or :meth:`~primap2.csg.RuleSet.check`.
"""

import pytest
from attr.exceptions import FrozenInstanceError

import primap2.csg
from primap2.csg import (
    FitParameters,
    GlobalLSStrategy,
    LocalTrendsStrategy,
    SubstitutionStrategy,
)
from primap2.csg._extrapolation_wrapper import csg_extrap_rules
from primap2.csg._models import StrategyDefinition
from primap2.csg._strategy_rules import (
    BoolValue,
    ParameterConstraint,
    ParameterRange,
    RuleSet,
    RuleViolation,
    StrategyRule,
    check_compliance,
)

# ---------------------------------------------------------------------------
# RuleViolation as a data container
# ---------------------------------------------------------------------------
_DEFAULT_DESCRIPTION = (
    "strategy type 'globalLS' is not in the allowed strategy types ['substitution']"
)


def _make_violation(**overrides) -> RuleViolation:
    """Build a RuleViolation with sensible defaults, overridable per test."""
    kwargs = {
        "rule": StrategyRule(mode="allow", strategies=["substitution"]),
        "entry_index": 1,
        "selector": {"source": "A"},
        "strategy_type": "globalLS",
        "description": _DEFAULT_DESCRIPTION,
    }
    kwargs.update(overrides)
    return RuleViolation(**kwargs)


def test_rule_violation_construction_and_fields():
    violation = _make_violation()

    assert isinstance(violation, RuleViolation)
    assert violation.entry_index == 1
    assert violation.selector == {"source": "A"}
    assert violation.strategy_type == "globalLS"
    assert (
        violation.description
        == "strategy type 'globalLS' is not in the allowed strategy types ['substitution']"
    )
    assert isinstance(violation.rule, StrategyRule)
    assert violation.rule.mode == "allow"
    assert violation.rule.strategies == frozenset({"substitution"})


def test_rule_violation_frozen():
    violation = _make_violation()

    with pytest.raises(FrozenInstanceError):
        violation.entry_index = 2  # type: ignore[misc]

    with pytest.raises(FrozenInstanceError):
        del violation.selector  # type: ignore[misc]


def test_rule_violation_equality():
    violation = _make_violation()
    same = _make_violation()
    different_index = _make_violation(entry_index=0)
    different_selector = _make_violation(selector={"source": "B"})
    different_description = _make_violation(description="something else")

    assert violation == same
    assert violation != different_index
    assert violation != different_selector
    assert violation != different_description


def test_rule_violation_str():
    violation = _make_violation()
    assert str(violation) == (
        "entry 1: selector={'source': 'A'}, strategy=globalLS: "
        "strategy type 'globalLS' is not in the allowed strategy types ['substitution']"
    )


def test_rule_violation_str_empty_selector():
    violation = _make_violation(entry_index=0, selector={})
    assert str(violation) == (
        "entry 0: selector={}, strategy=globalLS: "
        "strategy type 'globalLS' is not in the allowed strategy types ['substitution']"
    )


def test_rule_violation_repr_contains_fields():
    violation = _make_violation()
    repr_str = repr(violation)

    assert "RuleViolation(" in repr_str
    assert "entry_index=1" in repr_str
    assert "strategy_type='globalLS'" in repr_str


# ---------------------------------------------------------------------------
# check_compliance: type-based violations
# ---------------------------------------------------------------------------
def test_check_compliance_allow_mode_violation():
    rule = StrategyRule(mode="allow", strategies=["substitution"])
    sd = StrategyDefinition(
        [
            ({}, SubstitutionStrategy()),
            ({"source": "A"}, GlobalLSStrategy()),
        ]
    )

    violations = check_compliance(sd, rule)

    assert len(violations) == 1
    violation = violations[0]
    assert isinstance(violation, RuleViolation)
    assert violation.rule is rule
    assert violation.entry_index == 1
    assert violation.selector == {"source": "A"}
    assert violation.strategy_type == "globalLS"
    assert (
        violation.description
        == "strategy type 'globalLS' is not in the allowed strategy types ['substitution']"
    )


def test_check_compliance_allow_mode_compliant():
    rule = StrategyRule(mode="allow", strategies=["substitution"])
    sd = StrategyDefinition([({}, SubstitutionStrategy())])

    assert check_compliance(sd, rule) == []


def test_check_compliance_forbid_mode_violation():
    rule = StrategyRule(mode="forbid", strategies=["globalLS"])
    sd = StrategyDefinition(
        [
            ({}, SubstitutionStrategy()),
            ({"source": "A"}, GlobalLSStrategy()),
        ]
    )

    violations = check_compliance(sd, rule)

    assert len(violations) == 1
    violation = violations[0]
    assert violation.entry_index == 1
    assert violation.strategy_type == "globalLS"
    assert violation.description == "strategy type 'globalLS' is forbidden by this rule"


def test_check_compliance_forbid_mode_compliant():
    rule = StrategyRule(mode="forbid", strategies=["globalLS"])
    sd = StrategyDefinition([({}, SubstitutionStrategy())])

    assert check_compliance(sd, rule) == []


# ---------------------------------------------------------------------------
# check_compliance: parameter-range violations
# ---------------------------------------------------------------------------
def test_check_compliance_allow_mode_parameter_outside_range():
    rule = StrategyRule(
        mode="allow",
        strategies=["localTrends"],
        parameters={
            "localTrends": [
                ParameterRange(name="fit_params.trend_length", min=5, max=20),
            ],
        },
    )
    compliant = LocalTrendsStrategy(fit_params=FitParameters(trend_length=10))
    violating = LocalTrendsStrategy(fit_params=FitParameters(trend_length=3))
    sd = StrategyDefinition(
        [
            ({}, compliant),
            ({"source": "A"}, violating),
        ]
    )

    violations = check_compliance(sd, rule)

    assert len(violations) == 1
    violation = violations[0]
    assert violation.entry_index == 1
    assert violation.strategy_type == "localTrends"
    assert (
        violation.description
        == "parameter 'fit_params.trend_length' = 3 of strategy 'localTrends' "
        "does not satisfy the allowed constraint fit_params.trend_length in [5, 20]"
    )


def test_check_compliance_allow_mode_parameter_within_range():
    rule = StrategyRule(
        mode="allow",
        strategies=["localTrends"],
        parameters={
            "localTrends": [
                ParameterRange(name="fit_params.trend_length", min=5, max=20),
            ],
        },
    )
    sd = StrategyDefinition([({}, LocalTrendsStrategy(fit_params=FitParameters(trend_length=10)))])

    assert check_compliance(sd, rule) == []


def test_check_compliance_forbid_mode_parameter_inside_range():
    rule = StrategyRule(
        mode="forbid",
        parameters={
            "localTrends": [
                ParameterRange(name="fit_params.trend_length", max=4),
            ],
        },
    )
    violating = LocalTrendsStrategy(fit_params=FitParameters(trend_length=3))
    sd = StrategyDefinition([({"source": "A"}, violating)])

    violations = check_compliance(sd, rule)

    assert len(violations) == 1
    violation = violations[0]
    assert violation.entry_index == 0
    assert violation.strategy_type == "localTrends"
    assert (
        violation.description
        == "parameter 'fit_params.trend_length' = 3 of strategy 'localTrends' "
        "satisfies the forbidden constraint fit_params.trend_length in [-inf, 4]"
    )


def test_check_compliance_forbid_mode_parameter_outside_range():
    rule = StrategyRule(
        mode="forbid",
        parameters={
            "localTrends": [
                ParameterRange(name="fit_params.trend_length", max=4),
            ],
        },
    )
    sd = StrategyDefinition([({}, LocalTrendsStrategy(fit_params=FitParameters(trend_length=10)))])

    assert check_compliance(sd, rule) == []


def test_check_compliance_allow_mode_missing_parameter_violates():
    # SubstitutionStrategy has no ``fit_params`` attribute, so a rule that
    # requires it in allow mode must be violated.
    rule = StrategyRule(
        mode="allow",
        strategies=["substitution"],
        parameters={
            "substitution": [
                ParameterRange(name="fit_params.trend_length", min=1),
            ],
        },
    )
    sd = StrategyDefinition([({}, SubstitutionStrategy())])

    violations = check_compliance(sd, rule)

    assert len(violations) == 1
    assert (
        violations[0].description == "strategy 'substitution' does not define the parameter "
        "'fit_params.trend_length' required by this rule"
    )


def test_check_compliance_forbid_mode_missing_parameter_allowed():
    # In forbid mode a missing parameter is not a violation.
    rule = StrategyRule(
        mode="forbid",
        parameters={
            "substitution": [
                ParameterRange(name="fit_params.trend_length", min=1),
            ],
        },
    )
    sd = StrategyDefinition([({}, SubstitutionStrategy())])

    assert check_compliance(sd, rule) == []


# ---------------------------------------------------------------------------
# check_compliance: bool-value violations
# ---------------------------------------------------------------------------
def test_check_compliance_allow_mode_bool_value_compliant():
    # GlobalLSStrategy defaults to allow_shift=True.
    rule = StrategyRule(
        mode="allow",
        strategies=["globalLS"],
        parameters={
            "globalLS": [
                BoolValue(name="allow_shift", value=True),
            ],
        },
    )
    sd = StrategyDefinition([({}, GlobalLSStrategy())])

    assert check_compliance(sd, rule) == []


def test_check_compliance_allow_mode_bool_value_violation():
    # GlobalLSStrategy defaults to allow_shift=True, which violates the rule.
    rule = StrategyRule(
        mode="allow",
        strategies=["globalLS"],
        parameters={
            "globalLS": [
                BoolValue(name="allow_shift", value=False),
            ],
        },
    )
    sd = StrategyDefinition([({"source": "A"}, GlobalLSStrategy())])

    violations = check_compliance(sd, rule)

    assert len(violations) == 1
    violation = violations[0]
    assert violation.entry_index == 0
    assert violation.strategy_type == "globalLS"
    assert (
        violation.description == "parameter 'allow_shift' = True of strategy 'globalLS' "
        "does not satisfy the allowed constraint allow_shift = False"
    )


def test_check_compliance_forbid_mode_bool_value_violation():
    rule = StrategyRule(
        mode="forbid",
        parameters={
            "globalLS": [
                BoolValue(name="allow_negative", value=True),
            ],
        },
    )
    violating = GlobalLSStrategy(allow_negative=True)
    sd = StrategyDefinition([({"source": "A"}, violating)])

    violations = check_compliance(sd, rule)

    assert len(violations) == 1
    assert (
        violations[0].description == "parameter 'allow_negative' = True of strategy 'globalLS' "
        "satisfies the forbidden constraint allow_negative = True"
    )


def test_check_compliance_forbid_mode_bool_value_compliant():
    # GlobalLSStrategy defaults to allow_negative=False.
    rule = StrategyRule(
        mode="forbid",
        parameters={
            "globalLS": [
                BoolValue(name="allow_negative", value=True),
            ],
        },
    )
    sd = StrategyDefinition([({}, GlobalLSStrategy())])

    assert check_compliance(sd, rule) == []


# ---------------------------------------------------------------------------
# ParameterConstraint: base class and type-specific check methods
# ---------------------------------------------------------------------------
def test_parameter_constraint_subclasses():
    assert issubclass(ParameterRange, ParameterConstraint)
    assert issubclass(BoolValue, ParameterConstraint)


def test_parameter_range_check():
    constraint = ParameterRange(name="fit_params.trend_length", min=5, max=20)
    assert constraint.check(5)
    assert constraint.check(10)
    assert constraint.check(20)
    assert not constraint.check(4)
    assert not constraint.check(21)
    assert not constraint.check("10")
    assert not constraint.check(None)


def test_bool_value_check():
    constraint = BoolValue(name="allow_shift", value=True)
    assert constraint.check(True)
    assert not constraint.check(False)
    assert not constraint.check("True")
    assert not constraint.check(None)


def test_parameter_constraint_invalid_name():
    with pytest.raises(ValueError, match="Invalid parameter name"):
        ParameterConstraint(name="")
    with pytest.raises(ValueError, match="Invalid parameter name"):
        ParameterRange(name="a..b", min=1)
    with pytest.raises(ValueError, match="Invalid parameter name"):
        BoolValue(name="a..b", value=True)


# ---------------------------------------------------------------------------
# check_compliance: ordering and aggregation
# ---------------------------------------------------------------------------
def test_check_compliance_violation_ordering():
    # Order of violations follows the order of strategy entries, then rules.
    rule_forbid = StrategyRule(mode="forbid", strategies=["globalLS"])
    rule_allow = StrategyRule(mode="allow", strategies=["substitution"])
    sd = StrategyDefinition(
        [
            ({"source": "A"}, GlobalLSStrategy()),
            ({"source": "B"}, GlobalLSStrategy()),
        ]
    )

    violations = check_compliance(sd, [rule_forbid, rule_allow])

    # Both globalLS entries violate both rules. The order of the violations
    # follows the order of the strategy entries, then the order of the rules.
    assert len(violations) == 4
    assert [v.entry_index for v in violations] == [0, 0, 1, 1]
    assert violations[0].rule is rule_forbid
    assert violations[1].rule is rule_allow
    assert violations[2].rule is rule_forbid
    assert violations[3].rule is rule_allow
    assert violations[0].selector == {"source": "A"}
    assert violations[1].selector == {"source": "A"}
    assert violations[2].selector == {"source": "B"}
    assert violations[3].selector == {"source": "B"}


def test_check_compliance_empty_definition():
    rule = StrategyRule(mode="allow", strategies=["substitution"])
    sd = StrategyDefinition([])

    assert check_compliance(sd, rule) == []


# ---------------------------------------------------------------------------
# RuleSet
# ---------------------------------------------------------------------------
def test_ruleset_check_matches_check_compliance():
    rule_forbid = StrategyRule(mode="forbid", strategies=["globalLS"])
    rule_allow = StrategyRule(mode="allow", strategies=["substitution"])
    sd = StrategyDefinition(
        [
            ({"source": "A"}, GlobalLSStrategy()),
            ({"source": "B"}, SubstitutionStrategy()),
        ]
    )

    ruleset = RuleSet(rules=[rule_forbid]).add(rule_allow)

    assert len(ruleset) == 2
    assert [rule.mode for rule in ruleset] == ["forbid", "allow"]

    assert ruleset.check(sd) == check_compliance(sd, [rule_forbid, rule_allow])
    assert [type(v) for v in ruleset.check(sd)] == [RuleViolation] * 2


def test_ruleset_add_returns_new_instance():
    base = RuleSet(rules=[StrategyRule(mode="allow", strategies=["substitution"])])
    extra = StrategyRule(mode="forbid", strategies=["globalLS"])
    extended = base.add(extra)

    assert base is not extended
    assert len(base) == 1
    assert len(extended) == 2
    assert extended.rules[-1] is extra


def test_ruleset_empty_is_compliant_with_anything():
    sd = StrategyDefinition([({}, GlobalLSStrategy())])

    assert RuleSet().check(sd) == []


# ---------------------------------------------------------------------------
# RuleViolation integration through the public API
# ---------------------------------------------------------------------------
def test_rule_violation_exposed_in_public_api():
    # The rule checking machinery is part of the public primap2.csg API.
    assert primap2.csg.RuleViolation is RuleViolation
    assert primap2.csg.StrategyRule is StrategyRule
    assert primap2.csg.ParameterConstraint is ParameterConstraint
    assert primap2.csg.ParameterRange is ParameterRange
    assert primap2.csg.BoolValue is BoolValue
    assert primap2.csg.RuleSet is RuleSet
    assert primap2.csg.check_compliance is check_compliance

    violation = primap2.csg.check_compliance(
        StrategyDefinition([({}, GlobalLSStrategy())]),
        primap2.csg.StrategyRule(mode="allow", strategies=["substitution"]),
    )
    assert len(violation) == 1
    assert isinstance(violation[0], primap2.csg.RuleViolation)


# Test with actual config for extrapolation
def test_extrapolation_rules():

    # check if localTrends is allowed
    violation = primap2.csg.check_compliance(
        StrategyDefinition([({}, LocalTrendsStrategy())]),
        csg_extrap_rules,
    )
    assert len(violation) == 0

    # check if substitution is forbidden
    violation = primap2.csg.check_compliance(
        StrategyDefinition([({}, SubstitutionStrategy())]),
        csg_extrap_rules,
    )
    assert len(violation) == 1
    # assert (
    #         violation[0].description == "strategy type 'substitution' is not "
    #                                     "in the allowed strategy types "
    #                                     "['globalLS', 'localLS', 'localTrends']"
    # )

    # check if globalLS is forbidden with shift and allowed without shift
    violation = primap2.csg.check_compliance(
        StrategyDefinition([({}, GlobalLSStrategy())]),
        csg_extrap_rules,
    )
    assert len(violation) == 1
    assert (
        violation[0].description == "parameter 'allow_shift' = True of "
        "strategy 'globalLS' does not satisfy "
        "the allowed constraint allow_shift = False"
    )

    violation = primap2.csg.check_compliance(
        StrategyDefinition([({}, GlobalLSStrategy(allow_shift=False))]),
        csg_extrap_rules,
    )
    assert len(violation) == 0

    # TODO: local LS tests after merge of localLS strategy
