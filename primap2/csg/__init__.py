"""
Composite Source Generator

Generate a composite harmonized dataset from multiple sources according to defined
source priorities and matching algorithms.
"""

from ._compose import compose
from ._extrapolation_wrapper import create_extrapolated_source
from ._models import (
    ExtrapPriorityDefinition,
    PriorityDefinition,
    StrategyDefinition,
)
from ._strategies.exceptions import StrategyUnableToProcess
from ._strategies.gaps import FitParameters, MatchParameters
from ._strategies.global_least_squares import GlobalLSStrategy
from ._strategies.local_least_squares import LocalLSStrategy
from ._strategies.local_trends import LocalTrendsStrategy
from ._strategies.substitution import SubstitutionStrategy
from ._strategy_rules import (
    BoolValue,
    ParameterConstraint,
    ParameterRange,
    RuleSet,
    RuleViolation,
    StrategyRule,
    check_compliance,
)
from ._wrapper import create_composite_source

__all__ = [
    "BoolValue",
    "ExtrapPriorityDefinition",
    "FitParameters",
    "GlobalLSStrategy",
    "LocalLSStrategy",
    "LocalTrendsStrategy",
    "MatchParameters",
    "ParameterConstraint",
    "ParameterRange",
    "PriorityDefinition",
    "RuleSet",
    "RuleViolation",
    "StrategyDefinition",
    "StrategyRule",
    "StrategyUnableToProcess",
    "SubstitutionStrategy",
    "check_compliance",
    "compose",
    "create_composite_source",
    "create_extrapolated_source",
]
