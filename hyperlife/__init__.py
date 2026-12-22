"""HyperLife: Life-like cellular automata in any number of dimensions."""

from hyperlife.engine import Conway, World, count_neighbours, step
from hyperlife.metrics import ClumpRun, Fate, Ignition, SoupRun, run_clump, run_soup
from hyperlife.rules import Rule, RuleSpec, max_neighbours
from hyperlife.survey import GliderFind, RuleReport, sample_rules, survey_rule

__all__ = [
    "ClumpRun",
    "Conway",
    "Fate",
    "GliderFind",
    "Ignition",
    "Rule",
    "RuleReport",
    "RuleSpec",
    "SoupRun",
    "World",
    "count_neighbours",
    "max_neighbours",
    "run_clump",
    "run_soup",
    "sample_rules",
    "step",
    "survey_rule",
]
__version__ = "2.0.0"
