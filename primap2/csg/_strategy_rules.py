"""Rules to check a StrategyDefinition for compliance.

A rule is either an allow-list or a forbid-list:

- An allow-list rule explicitly lists the strategy types and/or parameter
  ranges that are allowed. All strategy types and parameter values that are
  not listed are not allowed.
- A forbid-list rule explicitly lists the strategy types and/or parameter
  ranges that are forbidden. All strategy types and parameter values that are
  not listed are allowed.

A set of rules is a collection of rules which a StrategyDefinition has to
comply with. ``check_compliance`` applies a set of rules to a
StrategyDefinition and returns a list of rule violations.
"""

import typing
from collections.abc import Hashable, Iterable

import attrs
from attr import define

from primap2.csg._models import FillingStrategyModel, StrategyDefinition

RuleMode = typing.Literal["allow", "forbid"]


@define(frozen=True, kw_only=True)
class ParameterConstraint:
    """
    Base class for constraints on a single strategy parameter.

    A constraint restricts the values a strategy parameter may take (in allow
    mode) or may not take (in forbid mode). Subclasses implement a
    parameter-type-specific :meth:`check` method; the compliance checks in
    :meth:`StrategyRule.check_strategy` are agnostic of the specific
    constraint type.

    Attributes
    ----------
    name
        Name of the strategy parameter. Nested parameters can be addressed
        using a dot-separated path, e.g. ``"fit_params.trend_length"``.
    """

    name: str

    def __attrs_post_init__(self):
        if not self.name or not all(part for part in self.name.split(".")):
            raise ValueError(f"Invalid parameter name: {self.name!r}")

    def check(self, value: typing.Any) -> bool:
        """
        Check whether a strategy parameter value complies with this constraint.

        Subclasses must override this method with a parameter-type-specific
        check. Values that cannot be compared (e.g. strings, ``None`` or NaN)
        are considered not to comply.
        """
        raise NotImplementedError


@define(frozen=True, kw_only=True)
class ParameterRange(ParameterConstraint):
    """
    An inclusive range of values for a single strategy parameter.

    The bounds are inclusive: a value ``v`` is in the range if
    ``min <= v <= max``. One of the bounds can be left unset to constrain
    only one side of the range.

    Attributes
    ----------
    name
        Name of the strategy parameter. Nested parameters can be addressed
        using a dot-separated path, e.g. ``"fit_params.trend_length"``.
    min
        Lower bound of the range. ``None`` means no lower bound.
    max
        Upper bound of the range. ``None`` means no upper bound.

    Examples
    --------
        A trend length between 5 and 20 (inclusive)::

            ParameterRange(name="fit_params.trend_length", min=5, max=20)

        A trend length of at least 5::

            ParameterRange(name="fit_params.trend_length", min=5)
    """

    min: int | float | None = None
    max: int | float | None = None

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if self.min is None and self.max is None:
            raise ValueError("At least one of min and max must be set.")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min}) must not be greater than max ({self.max}).")

    def check(self, value: typing.Any) -> bool:
        """
        Check whether a value lies within the range (inclusive bounds).

        Values that cannot be compared to the bounds (e.g. strings, ``None``
        or NaN) are considered not to lie within the range.
        """
        try:
            if value != value:  # noqa: PLR0124 - NaN check
                return False
            if self.min is not None and value < self.min:
                return False
            if self.max is not None and value > self.max:
                return False
        except (TypeError, ValueError):
            # value can't be compared to the bounds (e.g. a string, None or an
            # array); it is not within the range.
            return False
        return True

    def __str__(self) -> str:
        lower = self.min if self.min is not None else "-inf"
        upper = self.max if self.max is not None else "+inf"
        return f"{self.name} in [{lower}, {upper}]"


@define(frozen=True, kw_only=True)
class BoolValue(ParameterConstraint):
    """
    A constraint that a bool parameter has a specific value.

    Attributes
    ----------
    name
        Name of the strategy parameter. Nested parameters can be addressed
        using a dot-separated path, e.g. ``"allow_shift"``.
    value
        The value the parameter must (or must not) have: ``True`` or
        ``False``.

    Examples
    --------
        Allow shifts::

            BoolValue(name="allow_shift", value=True)
    """

    value: bool

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if self.value is None:
            raise ValueError("Value must be set.")

    def check(self, value: typing.Any) -> bool:
        """
        Check whether a strategy parameter value equals this constraint's value.

        Values that cannot be compared (e.g. strings, ``None`` or NaN) are
        considered not to comply.
        """
        try:
            if value != value:  # noqa: PLR0124 - NaN check
                return False
        except (TypeError, ValueError):
            # value can't be compared (e.g. a string, None or an array); it
            # does not comply.
            return False
        return self.value == value

    def __str__(self) -> str:
        return f"{self.name} = {self.value}"


@define(frozen=True, kw_only=True, hash=False)
class StrategyRule:
    """
    A rule that a StrategyDefinition has to comply with.

    A rule is either an allow-list or a forbid-list, set through ``mode``:

    - ``"allow"``: Only the explicitly listed strategy types and parameter
      ranges are allowed. All other strategy types and parameter values are
      not allowed.
    - ``"forbid"``: Only the explicitly listed strategy types and parameter
      ranges are forbidden. All other strategy types and parameter values are
      allowed.

    A rule can specify strategies, parameter ranges, or both:

    Attributes
    ----------
    mode
        ``"allow"`` or ``"forbid"``.
    strategies
        Strategy types (the ``type`` attribute of a FillingStrategyModel,
        e.g. ``"substitution"``, ``"globalLS"`` or ``"localTrends"``) that
        are allowed (``mode="allow"``) or forbidden (``mode="forbid"``).
    parameters
        Mapping of strategy types to lists of ParameterConstraint (e.g.
        ParameterRange for numeric bounds or BoolValue for boolean
        parameters). In allow mode, the values of the listed parameters must
        satisfy all listed constraints. In forbid mode, values satisfying any
        of the listed constraints are forbidden. Strategy types that are not
        a key of this mapping are not parameter-constrained by this rule.

    In allow mode, a strategy type that is not listed violates the rule. If
    no strategy types are listed in ``strategies``, the keys of ``parameters``
    are the allowed strategy types. A strategy of an allowed type that does
    not provide a listed parameter also violates the rule. In forbid mode, a
    strategy type that is listed in ``strategies`` violates the rule, and a
    parameter of a listed strategy whose value lies within a listed range
    violates the rule; a missing parameter is not a violation.

    Examples
    --------
        Allow only substitution strategies and local trend strategies with a
        trend length of at least 5 years::

            StrategyRule(
                mode="allow",
                strategies=["substitution", "localTrends"],
                parameters={
                    "localTrends": [
                        ParameterRange(name="fit_params.trend_length", min=5),
                    ],
                },
            )

        Forbid global least squares strategies and local trend strategies
        with a trend length of less than 5 years::

            StrategyRule(
                mode="forbid",
                strategies=["globalLS"],
                parameters={
                    "localTrends": [
                        ParameterRange(name="fit_params.trend_length", max=4),
                    ],
                },
            )
    """

    mode: RuleMode
    strategies: frozenset[str] = attrs.field(factory=frozenset)
    parameters: dict[str, list[ParameterConstraint]] = attrs.field(factory=dict)

    def __attrs_post_init__(self):
        if self.mode not in ("allow", "forbid"):
            raise ValueError(f"mode must be 'allow' or 'forbid', got {self.mode!r}")
        if not self.strategies and not self.parameters:
            raise ValueError(
                "A StrategyRule must specify at least one strategy type or one parameter range."
            )
        object.__setattr__(self, "strategies", frozenset(self.strategies))
        object.__setattr__(
            self,
            "parameters",
            {strategy_type: list(ranges) for strategy_type, ranges in self.parameters.items()},
        )

    def check_strategy(self, strategy: FillingStrategyModel) -> list[str]:
        """
        Check a single strategy against this rule.

        Returns a list of human-readable violation descriptions. An empty
        list means that the strategy complies with this rule.
        """
        strategy_type = strategy.type

        violations: list[str] = []
        # Check the strategy type first. If the type itself is disallowed,
        # no further checks are necessary.
        if self.mode == "allow":
            allowed_types = sorted(self.strategies)
            if strategy_type not in allowed_types:
                violations = [
                    (
                        f"strategy type '{strategy_type}' is not in the allowed "
                        f"strategy types {allowed_types}"
                    )
                ]
                return violations
        elif strategy_type in self.strategies:
            violations = [f"strategy type '{strategy_type}' is forbidden by this rule"]
            return violations

        # Allow and forbid rules for strategies are checked first,
        # so pass if there are no further restrictions on parameters
        if strategy_type not in self.parameters:
            return violations

        # All parameter constraints derive from ParameterConstraint, which
        # provides a parameter-type-specific check method, so all constraint
        # types are handled uniformly here.
        for constraint in self.parameters[strategy_type]:
            try:
                value = _get_parameter(strategy, constraint.name)
            except AttributeError:
                if self.mode == "allow":
                    violations.append(
                        f"strategy '{strategy_type}' does not define the "
                        f"parameter '{constraint.name}' required by this rule"
                    )
                # in forbid mode a missing parameter is not forbidden
                continue

            complies = constraint.check(value)
            if self.mode == "allow" and not complies:
                violations.append(
                    f"parameter '{constraint.name}' = {value!r} of strategy "
                    f"'{strategy_type}' does not satisfy the allowed "
                    f"constraint {constraint}"
                )
            elif self.mode == "forbid" and complies:
                violations.append(
                    f"parameter '{constraint.name}' = {value!r} of strategy "
                    f"'{strategy_type}' satisfies the forbidden "
                    f"constraint {constraint}"
                )

        return violations

    def __hash__(self) -> int:
        # ``parameters`` is a dict and therefore not hashable; normalize it to a
        # hashable representation so that the hash is consistent with ``__eq__``.
        return hash(
            (
                self.mode,
                self.strategies,
                frozenset(
                    (strategy_type, tuple(ranges))
                    for strategy_type, ranges in self.parameters.items()
                ),
            )
        )


@define(frozen=True, kw_only=True)
class RuleViolation:
    """
    A single rule violation in a StrategyDefinition.

    Attributes
    ----------
    rule
        The rule that was violated.
    entry_index
        Index of the (selector, strategy) entry in
        ``StrategyDefinition.strategies`` that was in violation.
    selector
        The selector of the violating entry.
    strategy_type
        The ``type`` of the strategy of the violating entry.
    description
        Human-readable description of the violation.
    """

    rule: StrategyRule
    entry_index: int
    selector: dict[Hashable, str | list[str]]
    strategy_type: str
    description: str

    def __str__(self) -> str:
        return (
            f"entry {self.entry_index}: selector={self.selector}, "
            f"strategy={self.strategy_type}: {self.description}"
        )


@define(frozen=True, kw_only=True)
class RuleSet:
    """
    A set of rules that a StrategyDefinition has to comply with.

    Attributes
    ----------
    rules
        The rules to apply. A StrategyDefinition is compliant if it does not
        violate any of the rules.
    """

    rules: list[StrategyRule] = attrs.field(factory=list)

    def add(self, rule: StrategyRule) -> "RuleSet":
        """Return a new RuleSet which contains the given rule as well."""
        return RuleSet(rules=[*self.rules, rule])

    def check(self, strategy_definition: StrategyDefinition) -> list[RuleViolation]:
        """
        Check a StrategyDefinition against this set of rules.

        Returns a list of RuleViolation. An empty list means that the
        StrategyDefinition complies with all rules.
        """
        return check_compliance(strategy_definition, self.rules)

    def __iter__(self) -> typing.Iterator[StrategyRule]:
        return iter(self.rules)

    def __len__(self) -> int:
        return len(self.rules)


def check_compliance(
    strategy_definition: StrategyDefinition,
    rules: RuleSet | StrategyRule | Iterable[StrategyRule],
) -> list[RuleViolation]:
    """
    Check a StrategyDefinition against a set of rules.

    Every (selector, strategy) entry of the StrategyDefinition is checked
    against every rule. The order of the returned violations follows the
    order of the strategy entries and the order of the rules.

    Parameters
    ----------
    strategy_definition
        The StrategyDefinition to check.
    rules
        A RuleSet, a single StrategyRule, or an iterable of StrategyRule.

    Returns
    -------
        A list of RuleViolation. An empty list means that the
        StrategyDefinition complies with all rules.

    Examples
    --------
        Check that only substitution strategies are used::

            violations = check_compliance(
                strategy_definition,
                RuleSet(rules=[StrategyRule(mode="allow", strategies=["substitution"])]),
            )
    """
    if isinstance(rules, RuleSet):
        rules = rules.rules
    elif isinstance(rules, StrategyRule):
        rules = [rules]
    else:
        rules = list(rules)

    violations: list[RuleViolation] = []
    for entry_index, (selector, strategy) in enumerate(strategy_definition.strategies):
        for rule in rules:
            for description in rule.check_strategy(strategy):
                violations.append(
                    RuleViolation(
                        rule=rule,
                        entry_index=entry_index,
                        selector=selector,
                        strategy_type=strategy.type,
                        description=description,
                    )
                )
    return violations


def _get_parameter(strategy: FillingStrategyModel, name: str) -> typing.Any:
    """Get a parameter value from a strategy, supporting dot-separated names.

    Raises AttributeError if any part of the path does not exist.
    """
    value: typing.Any = strategy
    for part in name.split("."):
        value = getattr(value, part)
    return value
