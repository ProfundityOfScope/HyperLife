"""Measurements of how a rule behaves, for ranking rules against each other.

Two experiments are run on a rule, and each returns a record of plain
numbers that can be stored and compared:

* `run_soup` fills a world at random and watches how it ends: dead, frozen,
  cycling, or still changing when the generations run out.
* `run_clump` puts a small random clump in an otherwise empty world and
  watches whether it dies, stays contained or *ignites*, growing without
  limit. A rule that ignites cannot keep gliders and a quiet background
  side by side, however lively its soup looks.

Examples
--------
>>> run = run_soup("B3/S23", shape=(32, 32), fill=0.3, seed=1, generations=2000)
>>> run.fate
<Fate.FROZEN: 'frozen'>
>>> run.period, run.settled_at
(1, 158)
>>> run_clump("B3/S23", ndim=2, seed=1).outcome
<Ignition.CONTAINED: 'contained'>
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import blake2b

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hyperlife.engine import World, _apply
from hyperlife.rules import Rule, RuleSpec

__all__ = ["ClumpRun", "Fate", "Ignition", "SoupRun", "run_clump", "run_soup"]


class Fate(Enum):
    """How a soup ended."""

    DIED = "died"
    FROZEN = "frozen"
    """Alive and no longer changing: every object is a still life."""
    PERIODIC = "periodic"
    """Repeating with a period above one: at least one oscillator, or a
    glider circling the torus."""
    UNSETTLED = "unsettled"
    """Still changing, without having repeated, when the generations ran out.
    `SoupRun.population_trend` and `SoupRun.volatility` tell a steady boil
    from a slow burn that has not finished."""


@dataclass(frozen=True, eq=False)
class SoupRun:
    """The record of one soup.

    Attributes
    ----------
    rule
        The rule, in ``B.../S...`` notation.
    shape
        Shape of the world.
    fill
        Fraction of cells alive at the start.
    fate
        How the run ended.
    period
        Length of the final cycle: 1 if frozen, more if periodic, 0 otherwise.
    settled_at
        The generation the world died, or first entered its final cycle; for
        an unsettled run, the number of generations run.
    populations
        Living cells at every generation, the start included.
    changes
        Cells that changed state in each step; ``changes[t]`` is the step
        from generation ``t`` to ``t + 1``.
    """

    rule: str
    shape: tuple[int, ...]
    fill: float
    fate: Fate
    period: int
    settled_at: int
    populations: NDArray[np.int64]
    changes: NDArray[np.int64]

    @property
    def cells(self) -> int:
        """Number of cells in the world."""
        return int(np.prod(self.shape))

    @property
    def generations(self) -> int:
        """Number of generations run."""
        return len(self.changes)

    @property
    def density(self) -> float:
        """Fraction of cells alive at the end."""
        return float(self.populations[-1]) / self.cells

    def _closing_steps(self, window: int) -> int:
        """Return how many final steps describe the state the run ended in.

        None for a dead or frozen world, one whole cycle for a periodic one,
        and the last ``window`` steps for an unsettled one.
        """
        if self.fate is Fate.PERIODIC:
            return self.period
        return min(window, self.generations) if self.fate is Fate.UNSETTLED else 0

    def activity(self, window: int = 20) -> float:
        """Return the fraction of all cells changing per step at the end.

        This describes the state the run ended in, not the transient before
        it: 0 for a dead or frozen world, the average over one cycle for a
        periodic one, and the average over the last ``window`` steps for an
        unsettled one. A world that replaces every cell each generation
        scores near twice its density.
        """
        steps = self._closing_steps(window)
        return float(self.changes[-steps:].mean()) / self.cells if steps else 0.0

    def volatility(self, window: int = 20) -> float:
        """Return the changes per step for each living cell at the end.

        Measured over the same steps as `activity`, but it does not depend on
        how full the world is: a few blinkers in a sea of still lifes score
        low, and a boil scores well above 1, whatever the density.
        """
        steps = self._closing_steps(window)
        if not steps:
            return 0.0
        alive = float(self.populations[-steps - 1 : -1].mean())
        return float(self.changes[-steps:].mean()) / alive if alive else 0.0

    @property
    def population_trend(self) -> float:
        """Mean population of the last quarter of the run over the quarter before.

        About 1 for a steady world, below 1 for one burning down and above 1
        for one still filling up. 0 if the earlier quarter was empty or the run
        was shorter than four generations.
        """
        quarter = len(self.populations) // 4
        if not quarter:
            return 0.0
        earlier = float(self.populations[-2 * quarter : -quarter].mean())
        latest = float(self.populations[-quarter:].mean())
        return latest / earlier if earlier else 0.0

    def summary(self) -> dict[str, str | int | float]:
        """Return the run as a flat record of names and plain values."""
        return {
            "rule": self.rule,
            "ndim": len(self.shape),
            "cells": self.cells,
            "fill": self.fill,
            "fate": self.fate.value,
            "period": self.period,
            "settled_at": self.settled_at,
            "generations": self.generations,
            "density": self.density,
            "activity": self.activity(),
            "volatility": self.volatility(),
            "population_trend": self.population_trend,
        }


def run_soup(
    rule: RuleSpec,
    shape: tuple[int, ...] = (24, 24, 24),
    fill: float = 0.2,
    seed: int | None = None,
    generations: int = 500,
    world: ArrayLike | None = None,
) -> SoupRun:
    """Run a random soup until it settles or the generations run out.

    Every generation is fingerprinted, so the run stops as soon as the world
    returns to any earlier state, and the length of that cycle is known
    exactly, whatever its period.

    Parameters
    ----------
    rule
        The rule to run, in any form `Rule.parse` accepts.
    shape
        Shape of the world. Ignored when ``world`` is given.
    fill
        Chance that each cell starts alive.
    seed
        Seed for the starting world, for reproducible runs.
    generations
        The most generations to run.
    world
        A starting world to use instead of a random one. ``fill`` is then
        recorded as the fraction of it that is alive.

    Returns
    -------
    SoupRun
        The record of the run.
    """
    parsed = Rule.parse(rule)
    if world is None:
        cells: World = (np.random.default_rng(seed).random(shape) < fill).astype(np.uint8)
    else:
        cells = (np.asarray(world) != 0).astype(np.uint8)
        fill = float(cells.mean())
    birth, survival = parsed.tables(cells.ndim)

    populations = [int(cells.sum())]
    changes: list[int] = []
    seen = {_fingerprint(cells): 0}
    fate, period, settled_at = Fate.UNSETTLED, 0, generations
    for generation in range(1, generations + 1):
        if not populations[-1]:
            fate, settled_at = Fate.DIED, generation - 1
            break
        after = _apply(cells, birth, survival)
        changes.append(int(np.count_nonzero(after != cells)))
        populations.append(int(after.sum()))
        cells = after
        first_seen = seen.setdefault(_fingerprint(cells), generation)
        if first_seen != generation and populations[-1]:
            period, settled_at = generation - first_seen, first_seen
            fate = Fate.FROZEN if period == 1 else Fate.PERIODIC
            break
    else:
        if not populations[-1]:
            fate, settled_at = Fate.DIED, generations

    return SoupRun(
        rule=str(parsed),
        shape=cells.shape,
        fill=fill,
        fate=fate,
        period=period,
        settled_at=settled_at,
        populations=np.array(populations, dtype=np.int64),
        changes=np.array(changes, dtype=np.int64),
    )


def _fingerprint(world: World) -> bytes:
    """Return a short digest that identifies a world's exact state."""
    return blake2b(world.tobytes(), digest_size=16).digest()


class Ignition(Enum):
    """What became of a clump of cells in empty space."""

    DIED = "died"
    CONTAINED = "contained"
    """Still alive and no bigger than a full seed box. This includes clumps
    that settle, that keep churning in place, and that throw off gliders."""
    IGNITED = "ignited"
    """Grew to more living cells than the whole seed box could hold."""


@dataclass(frozen=True, eq=False)
class ClumpRun:
    """The record of one clump run in empty space.

    Attributes
    ----------
    rule
        The rule, in ``B.../S...`` notation.
    ndim
        Dimension of the world.
    clump
        Side of the box the clump started in.
    fill
        Fraction of that box alive at the start.
    outcome
        Whether the clump died, stayed contained or ignited.
    generation
        When the outcome was decided: the generation of death or ignition, or
        the number of generations run for a contained clump.
    populations
        Living cells at every generation, the start included.
    """

    rule: str
    ndim: int
    clump: int
    fill: float
    outcome: Ignition
    generation: int
    populations: NDArray[np.int64]

    @property
    def growth(self) -> float:
        """Final population over starting population; 0 for an empty start."""
        start = float(self.populations[0])
        return float(self.populations[-1]) / start if start else 0.0

    def summary(self) -> dict[str, str | int | float]:
        """Return the run as a flat record of names and plain values."""
        return {
            "rule": self.rule,
            "ndim": self.ndim,
            "clump": self.clump,
            "fill": self.fill,
            "outcome": self.outcome.value,
            "generation": self.generation,
            "growth": self.growth,
        }


def run_clump(
    rule: RuleSpec,
    ndim: int = 3,
    clump: int = 6,
    fill: float = 0.3,
    seed: int | None = None,
    generations: int = 100,
    board: int | None = None,
) -> ClumpRun:
    """Run a small random clump in empty space and see whether it ignites.

    The clump is a box of side ``clump`` filled at random, in the middle of an
    empty torus. It counts as ignited the moment it has more living cells
    than the box has cells, which no pattern confined to the box could have.

    Parameters
    ----------
    rule
        The rule to run, in any form `Rule.parse` accepts.
    ndim
        Dimension of the world.
    clump
        Side of the starting box.
    fill
        Chance that each cell of the box starts alive.
    seed
        Seed for the clump, for reproducible runs.
    generations
        The most generations to run.
    board
        Side of the world. The default, four times the clump, leaves room for
        an ignited clump to pass the threshold long before it wraps around.

    Returns
    -------
    ClumpRun
        The record of the run.
    """
    parsed = Rule.parse(rule)
    side = 4 * clump if board is None else board
    birth, survival = parsed.tables(ndim)
    cells = np.zeros((side,) * ndim, dtype=np.uint8)
    corner = (side - clump) // 2
    box = (slice(corner, corner + clump),) * ndim
    cells[box] = np.random.default_rng(seed).random((clump,) * ndim) < fill

    threshold = clump**ndim
    populations = [int(cells.sum())]
    outcome, decided = Ignition.CONTAINED, generations
    for generation in range(1, generations + 1):
        if not populations[-1]:
            outcome, decided = Ignition.DIED, generation - 1
            break
        cells = _apply(cells, birth, survival)
        populations.append(int(cells.sum()))
        if populations[-1] > threshold:
            outcome, decided = Ignition.IGNITED, generation
            break
    else:
        if not populations[-1]:
            outcome, decided = Ignition.DIED, generations

    return ClumpRun(
        rule=str(parsed),
        ndim=ndim,
        clump=clump,
        fill=fill,
        outcome=outcome,
        generation=decided,
        populations=np.array(populations, dtype=np.int64),
    )
