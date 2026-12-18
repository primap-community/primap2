---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# The Composite Source Generator

The {ref}`primap2.csg` module can be used to create a composite dataset from multiple source
datasets using specified rules.

The general strategy for combining datasets is to always treat a single timeseries, i.e.
an array with only the time as dimension.
For each timeseries, the available source timeseries are ordered according to defined
priorities, and the result timeseries is initialized from the highest-priority
timeseries.
Then, lower-priority source timeseries are used in turn to fill any missing information
in the result timeseries, one source timeseries at a time.
For filling the missing information, a strategy (such as direct substitution or
least-squares matching of data) is selected for each source timeseries as configured.
When no missing information is left in the result timeseries, the algorithm terminates.
It also terminates if all source timeseries are used, even if missing information is
left.

## The `compose` function

The core function to use is the {py:func}`primap2.csg.compose` function.
It needs the following input:

* The input dataset, containing all sources. The shape and dimensions of the input dataset also determine the shape
  and dimensions of the composed dataset.
* A definition of priority dimensions and priorities. The priority dimensions are the dimensions in the input dataset
  which will be used to select source datasets. The result dataset will not have the priority dimensions as dimensions
  any more, because along these dimensions, the source timeseries will be combined into a single composite timeseries.
  The priorities are a list of selections which have to specify exactly one value for each priority dimension, so
  that priorities are clearly defined. You can specify values for other dimensions than the priority dimensions, e.g.
  if you want to change the priorities for some countries or categories. You can also specify exclusions from either
  the result or input datasets to skip specific sources or categories.
* A definition of strategies. Using selectors along any input dataset dimensions, it is possible to define filling
  strategies to use. For each timeseries, a filling strategy has to be specified, so it is a good idea to define
  a default filling strategy using an empty selector (see example below).


```{code-cell} ipython3
:tags: [hide-cell]
:mystnb:
:  code_prompt_show: "Logging setup for the docs"

# setup logging for the docs - we don't need debug logs
import sys
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO")
```

```{code-cell} ipython3
import numpy as np
import primap2
import primap2.csg

ureg = primap2.ureg

input_ds = primap2.open_dataset("../opulent_ds.nc")[["CH4", "CO2", "SF6"]]
input_ds["CH4"].loc[
    {
        "category (IPCC 2006)": "1",
        "time": slice("2000", "2001"),
        "scenario (FAOSTAT)": "lowpop",
    }
][:] = np.nan * ureg("Gg CH4 / year")
input_ds
```

```{code-cell}
priority_definition = primap2.csg.PriorityDefinition(
    priority_dimensions=["source", "scenario (FAOSTAT)"],
    priorities=[
        # only applies to category 0: prefer highpop
        {
            "category (IPCC 2006)": "0",
            "source": "RAND2020",
            "scenario (FAOSTAT)": "highpop",
        },
        {"source": "RAND2020", "scenario (FAOSTAT)": "lowpop"},
        {"source": "RAND2020", "scenario (FAOSTAT)": "highpop"},
        {"source": "RAND2021", "scenario (FAOSTAT)": "lowpop"},
        # the RAND2021, highpop combination is not used at all - you don't have to use all source timeseries
    ],
    # category 5 is not defined for CH4 in this example, so we skip processing it
    # altogether
    exclude_result=[{"entity": "CH4", "category (IPCC 2006)": "5"}],
    # in this example, we know that COL has reported wrong data in the RAND2020 source
    # for SF6 category 1, so we exclude it from processing, it will be skipped and the
    # other data sources will be used as configured in the priorities instead.
    exclude_input=[
        {
            "entity": "SF6",
            "category (IPCC 2006)": "1",
            "area (ISO3)": "COL",
            "source": "RAND2020",
        }
    ],
)
```

```{code-cell} ipython3
# We use the empty selector {}, which matches everything, to configure
# to use the substitution strategy for all timeseries.
strategy_definition = primap2.csg.StrategyDefinition(
    strategies=[({}, primap2.csg.SubstitutionStrategy())]
)
```

```{code-cell} ipython3
result_ds = primap2.csg.compose(
    input_data=input_ds,
    priority_definition=priority_definition,
    strategy_definition=strategy_definition,
    progress_bar=None,  # The animated progress bar is useless in the generated documentation

)

result_ds
```

In the result, you can see that the priority dimensions have been removed, and that
processing information was added which describes for each timeseries how it was derived.
If the input data has processing information, the histories of the input timeseries
are the parents of the composed timeseries, otherwise their history starts with the
composition. Use {py:meth}`xarray.Dataset.pr.processing_info` to select it, see
[processing information](processing_info.md).

```{code-cell}
sel = {
    "animal": "cow",
    "category": ["0", "1"],
    "product": "milk",
    "time": slice("2000", "2002"),
    "area": "MEX",
}
result_ds["CH4"].pr.loc[sel]
```

```{code-cell}
del sel["time"]
processing = result_ds.pr.processing_info()["CH4"].pr.loc[sel]
processing
```

```{code-cell}
for step in processing.values.flat:
    print(step.format_history())
    print()
```

We can see that - as configured - for category 0 "highpop" was preferred, and for
category 1 "lowpop" was preferred.
For category 0, the initial timeseries did not contain NaNs, so no filling was needed.
For category 1, there was information missing in the initial timeseries, so the
lower-priority timeseries was used to fill the holes.

## The `create_composite_source` wrapper function

The {py:func}`primap2.csg.compose` function creates a composite time series according to
the given priorities and strategies, but it does not take care of pre- and postprocessing
of the data. It will carry along unnecessary data and the resulting dataset will miss the
priority coordinates. The {py:func}`primap2.csg.create_composite_source` function takes care
of these steps and prepares the input data and completes the output data to a primap2 dataset
with all desired dimensions and metadata.

The function takes the same inputs as {py:func}`primap2.csg.compose` with additional input to
define pre- and postprocessing:

* **result_prio_coords** Defines the values for the priority coordinates in the output dataset. As the
priority coordinates differ for all input sources there is no canonical value
for the result and it has to be explicitly defined
* **metadata** Set metadata values such as title and references

```{code-cell} ipython3
result_prio_coords = {
    "source": {"value": "PRIMAP-test"},
    "scenario": {"value": "HISTORY", "terminology": "PRIMAP"},
}
metadata = {"references": "test-data", "contact": "test@example.com"}

```

* **limit_coords** Optional parameter to remove data for coordinate values not needed for the
composition from the input data. The time coordinate is treated separately, use
`time_range` for it. Besides dimensions, the key `variable` can be used to limit the
input data to a subset of the data variables.
* **time_range** Optional parameter to limit the time coverage of the input data. The input can either be a pandas `DatetimeIndex` or a tuple of `str` or datetime-like in the form (year_from, year_to) where both boundaries are included in the range. Only the overlap of the supplied index or index created from the tuple with the time coordinate of the input dataset will be used.


```{code-cell} ipython3
limit_coords = {'area (ISO3)': ['COL', 'ARG', 'MEX']}
time_range = ("2000", "2010")

```

```{code-cell} ipython3
complete_result_ds = primap2.csg.create_composite_source(
    input_ds,
    priority_definition=priority_definition,
    strategy_definition=strategy_definition,
    result_prio_coords=result_prio_coords,
    limit_coords=limit_coords,
    time_range=time_range,
    metadata=metadata,
    progress_bar=None,
)

complete_result_ds
```

## The `create_extrapolated_source` wrapper function

The {py:func}`primap2.csg.create_extrpolated_source` function extends the functionality of
{py:func}`primap2.csg.create_composite_source` to also allow the use of data for different coordinate
values. We call this "extrapolation" as it is often used to extend time-series far into the past where
only low resolution datasets exist. {py:func}`primap2.csg.create_extrpolated_source` takes an extended
priority definition {py.class}`primap2.csg.ExtrapPriorityDefinition` which allows to specify a "mapping" field in each priority step which defines coordinate value mappings for individual coordinates and priority steps.

The function uses the mapping information to copy time-series to the according coordinate values to enable their use in the csg.

The function takes the same inputs as {py:func}`primap2.csg.create_composite_source` with the exception
of the priority definition which is an instance of {py:class}`primap2.csg.ExtrapPriorityDefinition` and an additional
parameter `check_strategies` which controls if the {py:class}`primap2.csg.StrategyDefinition` passed in the parameter
`strategy_definition` is checked against the rules for safe extrapolation strategies. More on the rules below.


```{code-cell} ipython3
extrap_priority_definition = primap2.csg.ExtrapPriorityDefinition(
    priority_dimensions=["source", "scenario (FAOSTAT)"],
    priorities=[
        # only applies to category 0: prefer highpop
        {
            "category (IPCC 2006)": "0",
            "source": "RAND2020",
            "scenario (FAOSTAT)": "highpop",
        },
        {
            "source": "RAND2020",
            "scenario (FAOSTAT)": "lowpop",
            "mapping": {
                "category (IPCC 2006)":
                    {
                        "1.A": ["1.A.1", "1.A.2"],
                    },  # use 1.A also for 1.A.1 and 1.A.2
            },
        },
        {"source": "RAND2020", "scenario (FAOSTAT)": "highpop"},
        {"source": "RAND2021", "scenario (FAOSTAT)": "lowpop"},
        # the RAND2021, highpop combination is not used at all - you don't have to use all source timeseries
    ],
    # category 5 is not defined for CH4 in this example, so we skip processing it
    # altogether
    exclude_result=[{"entity": "CH4", "category (IPCC 2006)": "5"}],
    # in this example, we know that COL has reported wrong data in the RAND2020 source
    # for SF6 category 1, so we exclude it from processing, it will be skipped and the
    # other data sources will be used as configured in the priorities instead.
    exclude_input=[
        {
            "entity": "SF6",
            "category (IPCC 2006)": "1",
            "area (ISO3)": "COL",
            "source": "RAND2020",
        }
    ],
)
```


```{code-cell} ipython3

input_ds = input_ds.drop("category_names")

complete_result_ds = primap2.csg.create_extrapolated_source(
    input_ds,
    extrap_priority_definition=extrap_priority_definition,
    strategy_definition=strategy_definition,
    result_prio_coords=result_prio_coords,
    limit_coords=limit_coords,
    time_range=time_range,
    metadata=metadata,
    check_strategies=False,
    progress_bar=None,
)

complete_result_ds
```
#################################

## Filling strategies
Currently the following filling strategies are implemented
* Global least square matching: {py:class}`primap2.csg.GlobalLSStrategy`
* Local least square matching: {py:class}`primap2.csg.LocalLSStrategy`
* Straight substitution: {py:class}`primap2.csg.SubstitutionStrategy`
* Local trend matching: {py:class}`primap2.csg.LocalTrendsStrategy`

## Compliance rules for Filling strategies

The {py:mod}`primap2.csg` module provides a rule system to check a
{py:class}`primap2.csg.StrategyDefinition` for compliance before the composite
dataset is created. This is useful to enforce a set of policies on which filling
strategies may be used and with which parameters. A use case already built into primap2
is the check for safe rules for use with {py:func}`primap2.csg.create_extrapolated_source`,
where we e.g. disallow the {py:class}:`primap2.csg.SubstitutionStrategy` because using unharmonized
data from other categories, areas etc. is not a sensible operation for data completion.

A rule is either an allow-list or a forbid-list:

* An **allow-list** rule (`mode="allow"`) explicitly lists the strategy types and
  parameter values that are allowed. All strategy types and parameter values that
  are not listed are not allowed.
* A **forbid-list** rule (`mode="forbid"`) explicitly lists the strategy types and
  parameter values that are forbidden. All strategy types and parameter values that
  are not listed are allowed.

A {py:class}`primap2.csg.StrategyDefinition` is compliant with a set of rules if it
violates none of them.

### Strategy rules

A {py:class}`primap2.csg.StrategyRule` restricts strategy types, parameter values, or
both. Strategy types are the `type` attributes of the filling strategies, e.g.
`"substitution"`, `"globalLS"` or `"localTrends"`.

Parameters are addressed by name, and nested parameters can be addressed with
dot-separated paths, e.g. `"fit_params.trend_length"`. The allowed or forbidden
values of a parameter are described by parameter constraints:

* {py:class}`primap2.csg.ParameterRange` — an inclusive range of numeric values, e.g.
  `ParameterRange(name="fit_params.trend_length", min=5)` requires a trend length
  of at least 5. Both bounds can be set, or one of them can be left open.
* {py:class}`primap2.csg.BoolValue` — an exact boolean value, e.g.
  `BoolValue(name="allow_shift", value=True)`.

In allow mode, a strategy type that is not listed in `strategies` violates the rule,
and the values of all listed parameters of an
allowed strategy must satisfy all listed constraints — a strategy that is missing
a listed parameter also violates the rule. In forbid mode, the listed strategy
types and the listed parameter values are forbidden; a strategy that is missing a
listed parameter is not a violation.

```{code-cell} ipython3
# Allow substitution and local trend strategies, and require a trend length
# of at least 5 years for the local trend strategies.
allow_rule = primap2.csg.StrategyRule(
    mode="allow",
    strategies=["substitution", "localTrends"],
    parameters={
        "localTrends": [
            primap2.csg.ParameterRange(name="fit_params.trend_length", min=5),
        ],
    },
)

# Forbid global least squares strategies and local trend strategies that
# allow negative values.
forbid_rule = primap2.csg.StrategyRule(
    mode="forbid",
    strategies=["globalLS"],
    parameters={
        "localTrends": [
            primap2.csg.BoolValue(name="allow_negative", value=True),
        ],
    },
)
```

Rules can be grouped in a {py:class}`primap2.csg.RuleSet`, which a
{py:class}`primap2.csg.StrategyDefinition` has to comply with as a whole:

```{code-cell} ipython3
rule_set = primap2.csg.RuleSet(rules=[allow_rule]).add(forbid_rule)

len(rule_set)
```

### Checking compliance

{py:func}`primap2.csg.check_compliance` checks a {py:class}`primap2.csg.StrategyDefinition`
against a rule, an iterable of rules, or a {py:class}`primap2.csg.RuleSet`. It returns a
list of {py:class}`primap2.csg.RuleViolation` with a human-readable description of each
violation; an empty list means that the strategy definition is compliant.

```{code-cell} ipython3
# A strategy definition that complies with the rule set.
strategy_definition = primap2.csg.StrategyDefinition(
    strategies=[
        ({}, primap2.csg.SubstitutionStrategy()),
        (
            {"area (ISO3)": "COL"},
            primap2.csg.LocalTrendsStrategy(
                fit_params=primap2.csg.FitParameters(trend_length=10)
            ),
        ),
    ]
)

primap2.csg.check_compliance(strategy_definition, rule_set)
```

```{code-cell} ipython3
# A strategy definition that violates the rules:
# - the global least squares strategy is forbidden, and it is not in the
#   allowed strategy types either. Each rule produces a violation.
# - the trend length of the local trend strategy is less than 5 years
strategy_definition = primap2.csg.StrategyDefinition(
    strategies=[
        ({}, primap2.csg.GlobalLSStrategy()),
        (
            {"area (ISO3)": "COL"},
            primap2.csg.LocalTrendsStrategy(
                fit_params=primap2.csg.FitParameters(trend_length=3)
            ),
        ),
    ]
)

violations = primap2.csg.check_compliance(strategy_definition, rule_set)
for violation in violations:
    print(violation)
```

A typical way to enforce the rules, e.g. in a build script, is to raise an error
if the strategy definition is not compliant:

```{code-cell} ipython3
def enforce_rules(strategy_definition, rules):
    violations = primap2.csg.check_compliance(strategy_definition, rules)
    if violations:
        details = "\n".join(f"- {v}" for v in violations)
        raise ValueError(f"strategy definition violates the rules:\n{details}")
```
