"""HyperLife: Life-like cellular automata in any number of dimensions."""

from hyperlife.engine import Conway, World, count_neighbours, step
from hyperlife.metrics import ClumpRun, Fate, Ignition, SoupRun, run_clump, run_soup
from hyperlife.rules import Rule, RuleSpec, max_neighbours

__all__ = [
    "ClumpRun",
    "Conway",
    "Fate",
    "Ignition",
    "Rule",
    "RuleSpec",
    "SoupRun",
    "World",
    "count_neighbours",
    "max_neighbours",
    "run_clump",
    "run_soup",
    "step",
]
__version__ = "2.0.0"
