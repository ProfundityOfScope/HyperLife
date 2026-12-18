"""HyperLife: Life-like cellular automata in any number of dimensions."""

from hyperlife.engine import Conway, World, count_neighbours, step
from hyperlife.rules import Rule, RuleSpec, max_neighbours

__all__ = [
    "Conway",
    "Rule",
    "RuleSpec",
    "World",
    "count_neighbours",
    "max_neighbours",
    "step",
]
__version__ = "2.0.0"
