"""Survey rules: sample them, and report how each one behaves.

A report puts the separate tests of a rule side by side, because no single
one is enough. Soup on a wrapped world can boil while a clump of the same
soup in empty space evaporates; a rule can look calm to random seeds and
explode from a symmetric one; and a rule whose soups all die can still hold
gliders. `survey_rule` runs:

- small seeds of several kinds on empty boards (plain random, mirror
  symmetric, and stacked), recording what becomes of them and any gliders,
  including ones that fly out of a growing mess;
- thin clumps of soup in empty space, to see whether they ignite;
- soups filling a wrapped world, to see how they end.

Two of the reported properties are David Eppstein's: a rule is *fertile* if
some pattern puts a cell outside its own bounding box, and *mortal* if some
pattern dies out completely. Only a fertile rule can have gliders. Here both
are reported as observed among the seeds tried, so ``False`` means "not
seen", not "impossible".

Examples
--------
>>> report = survey_rule("B3/S23", ndim=2, seeds=300, clumps=2, soups=2, seed=1)
>>> report.fertile, report.mortal
(True, True)
>>> [(find.cells, find.period) for find in report.gliders]
[(5, 4)]
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from hyperlife.engine import World, _apply
from hyperlife.metrics import run_clump, run_soup
from hyperlife.rules import Rule, RuleSpec
from hyperlife.search import (
    Outcome,
    SeedResult,
    canonical_form,
    escapees,
    random_seeds,
    search_seeds,
    stacked_seeds,
    symmetric_seeds,
)

__all__ = ["GliderFind", "RuleReport", "leaves_box", "sample_rules", "survey_rule"]

SEED_DENSITIES = (0.3, 0.5)
"""Fills used for small seeds, in turn."""

CLUMP_FILLS = (0.06, 0.1, 0.16)
"""Fills used for clumps in empty space, in turn. They are thin on purpose:
soups in three and four dimensions boil at densities of 10 to 15 percent,
and a denser clump dies of overcrowding before it can show whether it would
spread."""

FERTILITY_SEEDS = 100
"""How many seeds of each kind are watched for a cell leaving its box, when
none of that kind grew or flew."""

PIECE_SIDE = 6
"""Widest piece of a growing pattern that is tried as a glider on its own."""

SOUP_FILLS = (0.1, 0.2)
"""Fills used for soups on a wrapped world, in turn."""


def sample_rules(
    count: int,
    births: Sequence[int],
    survivals: Sequence[int],
    most_births: int = 2,
    most_survivals: int = 4,
    seed: int | None = None,
) -> list[Rule]:
    """Draw distinct random rules whose counts need not be contiguous.

    Each rule gets one to ``most_births`` birth counts and zero to
    ``most_survivals`` survival counts, picked at random from the candidates.
    Gaps matter: most of the 3D rules Bays found with gliders have survival
    sets such as ``2,5`` or ``4,7`` that no sweep over ranges would visit.

    Parameters
    ----------
    count
        Number of rules wanted. Fewer are returned if the candidates allow
        fewer distinct rules.
    births
        Neighbour counts a rule may use for birth.
    survivals
        Neighbour counts a rule may use for survival.
    most_births
        Largest number of birth counts in one rule.
    most_survivals
        Largest number of survival counts in one rule.
    seed
        Seed for the random generator, for reproducible samples.

    Returns
    -------
    list[Rule]
        The rules, in the order drawn.

    Examples
    --------
    >>> [str(rule) for rule in sample_rules(3, births=[5, 6], survivals=range(2, 9), seed=1)]
    ['B6/S236', 'B5/S3678', 'B5/S5678']
    """
    rng = np.random.default_rng(seed)
    rules: dict[Rule, None] = {}
    for _ in range(50 * count):
        if len(rules) == count:
            break
        born = rng.choice(
            births, size=rng.integers(1, min(most_births, len(births)) + 1), replace=False
        )
        kept = rng.choice(
            survivals, size=rng.integers(0, min(most_survivals, len(survivals)) + 1), replace=False
        )
        rules.setdefault(Rule(frozenset(born.tolist()), frozenset(kept.tolist())))
    return list(rules)


def leaves_box(seeds: World, rule: RuleSpec, generations: int = 4) -> bool:
    """Say whether any seed puts a living cell outside its starting box.

    This is Eppstein's test of a fertile rule, tried on the seeds given.

    Parameters
    ----------
    seeds
        A stack of seed patterns along the first axis.
    rule
        The rule to run, in any form `Rule.parse` accepts.
    generations
        How many generations to watch.
    """
    seeds = (np.asarray(seeds) != 0).astype(np.uint8)
    ndim = seeds.ndim - 1
    birth, survival = Rule.parse(rule).tables(ndim)
    boards = np.pad(seeds, [(0, 0)] + [(generations + 1,) * 2] * ndim)
    outside = np.ones(boards.shape[1:], dtype=bool)
    outside[tuple(slice(generations + 1, generations + 1 + n) for n in seeds.shape[1:])] = False
    for _ in range(generations):
        boards = _apply(boards, birth, survival, stacked=True)
        if boards[:, outside].any():
            return True
    return False


@dataclass(frozen=True)
class GliderFind:
    """One kind of glider found while surveying a rule.

    Attributes
    ----------
    cells
        Living cells at the start of its cycle.
    period
        Generations in its cycle.
    displacement
        Cells moved along each axis in one period.
    count
        How many seeds produced it.
    sources
        The kinds of seed that produced it; ``escaped`` marks one cut out
        of a growing pattern.
    pattern
        Coordinates of its living cells at the start of its cycle.
    """

    cells: int
    period: int
    displacement: tuple[int, ...]
    count: int
    sources: tuple[str, ...]
    pattern: tuple[tuple[int, ...], ...]

    def world(self) -> World:
        """Return the glider as an array cropped to its bounding box."""
        cells = np.array(self.pattern)
        world = np.zeros(tuple(cells.max(axis=0) + 1), dtype=np.uint8)
        world[tuple(cells.T)] = 1
        return world


@dataclass(frozen=True)
class RuleReport:
    """How one rule behaved under every test of a survey.

    Attributes
    ----------
    rule
        The rule, in ``B.../S...`` notation.
    ndim
        Dimension of the worlds.
    fertile
        Whether some seed put a cell outside its starting box.
    mortal
        Whether some seed died out completely.
    seeds
        For each kind of seed, how many met each `Outcome`.
    gliders
        The distinct gliders found, most common first.
    clumps
        How many thin clumps in empty space met each `Ignition` outcome.
    soups
        How many soups on a wrapped world met each `Fate`.
    soup_density
        Mean final density of those soups.
    """

    rule: str
    ndim: int
    fertile: bool
    mortal: bool
    seeds: dict[str, dict[str, int]]
    gliders: tuple[GliderFind, ...]
    clumps: dict[str, int]
    soups: dict[str, int]
    soup_density: float

    def growing(self, kind: str) -> float:
        """Fraction of the seeds of one kind that outgrew their boards."""
        counts = self.seeds.get(kind, {})
        total = sum(counts.values())
        return counts.get(Outcome.GROWING.value, 0) / total if total else 0.0

    @property
    def calm(self) -> bool:
        """Whether nothing blew up: no clump ignited and no soup stayed unsettled."""
        return not self.clumps.get("ignited") and not self.soups.get("unsettled")

    def to_json(self) -> dict[str, Any]:
        """Return the report as plain values that `json` can write."""
        return asdict(self)

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> RuleReport:
        """Rebuild a report from what `to_json` returned."""
        gliders = tuple(
            GliderFind(
                cells=find["cells"],
                period=find["period"],
                displacement=tuple(find["displacement"]),
                count=find["count"],
                sources=tuple(find["sources"]),
                pattern=tuple(tuple(cell) for cell in find["pattern"]),
            )
            for find in record["gliders"]
        )
        return cls(**{**record, "gliders": gliders})


def survey_rule(
    rule: RuleSpec,
    ndim: int = 3,
    seeds: int = 1000,
    size: int = 4,
    generations: int = 150,
    clumps: int = 6,
    clump: int = 8,
    soups: int = 4,
    soup_side: int = 16,
    seed: int = 0,
) -> RuleReport:
    """Run every test of the survey on one rule.

    Parameters
    ----------
    rule
        The rule to survey, in any form `Rule.parse` accepts.
    ndim
        Dimension of the worlds.
    seeds
        Number of small seeds of each kind.
    size
        Side of the small seeds.
    generations
        The most generations to run a seed or a clump. Soups get twice this.
    clumps
        Number of thin clumps to run in empty space.
    clump
        Side of each clump.
    soups
        Number of soups to run on a wrapped world.
    soup_side
        Side of the soup world.
    seed
        Seed for every random choice, for reproducible reports.

    Returns
    -------
    RuleReport
        The results of all the tests.
    """
    parsed = Rule.parse(rule)
    stacks = _seed_stacks(seeds, size, ndim, seed)
    fertile = False
    tallies: dict[str, dict[str, int]] = {}
    flown: list[tuple[str, SeedResult]] = []
    for kind, stack in stacks.items():
        results = search_seeds(stack, parsed, generations, board=max(stack.shape[1:]) + 10)
        tallies[kind] = {
            outcome.value: count for outcome, count in Counter(r.outcome for r in results).items()
        }
        flown += [(kind, result) for result in results if result.outcome is Outcome.GLIDER]
        pieces = escapees(results, parsed, generations, board=PIECE_SIDE + 10, largest=PIECE_SIDE)
        flown += [("escaped", result) for result in pieces]
        escaped = any(r.outcome in (Outcome.GLIDER, Outcome.GROWING) for r in results)
        fertile = fertile or escaped or leaves_box(stack[:FERTILITY_SEEDS], parsed)

    clump_runs = [
        run_clump(parsed, ndim, clump, CLUMP_FILLS[i % len(CLUMP_FILLS)], seed + i, generations)
        for i in range(clumps)
    ]
    soup_runs = [
        run_soup(
            parsed, (soup_side,) * ndim, SOUP_FILLS[i % len(SOUP_FILLS)], seed + i, 2 * generations
        )
        for i in range(soups)
    ]
    return RuleReport(
        rule=str(parsed),
        ndim=ndim,
        fertile=fertile,
        mortal=any(counts.get(Outcome.DIED.value) for counts in tallies.values()),
        seeds=tallies,
        gliders=_distinct_gliders(flown, parsed),
        clumps=dict(Counter(run.outcome.value for run in clump_runs)),
        soups=dict(Counter(run.fate.value for run in soup_runs)),
        soup_density=float(np.mean([run.density for run in soup_runs])) if soup_runs else 0.0,
    )


def _seed_stacks(count: int, size: int, ndim: int, seed: int) -> dict[str, World]:
    """Make the seeds of every kind: random, mirrored, and stacked."""

    def mixed(kind: int, make: Callable[..., World], **options: int) -> World:
        share = -(-count // len(SEED_DENSITIES))
        parts = [
            make(share, size, ndim, density, seed=1000 * seed + 10 * kind + i, **options)
            for i, density in enumerate(SEED_DENSITIES)
        ]
        return np.concatenate(parts)[:count]

    stacks = {
        "random": mixed(0, random_seeds),
        "mirrored": mixed(1, symmetric_seeds, mirrors=1),
    }
    if ndim >= 2:
        stacks["mirrored twice"] = mixed(2, symmetric_seeds, mirrors=2)
        stacks["stacked"] = mixed(3, stacked_seeds, flat=1)
    if ndim >= 3:
        stacks["stacked twice"] = mixed(4, stacked_seeds, flat=2)
    return stacks


def _distinct_gliders(flown: list[tuple[str, SeedResult]], rule: Rule) -> tuple[GliderFind, ...]:
    """Group glider results into distinct gliders, most common first."""
    groups: dict[object, tuple[SeedResult, int, set[str]]] = {}
    for kind, result in flown:
        assert result.pattern is not None
        label = canonical_form(result.pattern, rule, result.period)
        first, count, kinds = groups.get(label, (result, 0, set()))
        groups[label] = (first, count + 1, kinds | {kind})
    finds = []
    for result, count, kinds in groups.values():
        assert result.pattern is not None
        finds.append(
            GliderFind(
                cells=int(result.pattern.sum()),
                period=result.period,
                displacement=result.displacement,
                count=count,
                sources=tuple(sorted(kinds)),
                pattern=tuple(tuple(int(i) for i in cell) for cell in np.argwhere(result.pattern)),
            )
        )
    return tuple(sorted(finds, key=lambda find: (-find.count, find.cells, find.period)))
