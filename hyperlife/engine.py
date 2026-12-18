"""A vectorised engine for Life-like cellular automata in any dimension.

A world is an array of 0s and 1s on a torus: every axis wraps around. One
generation is two whole-array operations, counting each cell's living
neighbours and looking the count up in the rule, so the cost per generation
is a handful of numpy passes whatever the dimension.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hyperlife.rules import Rule, RuleSpec

__all__ = ["Conway", "World", "count_neighbours", "step"]

World: TypeAlias = NDArray[np.uint8]
"""An array of cells, 1 for alive and 0 for dead."""


def count_neighbours(world: World, stacked: bool = False) -> World:
    """Count the living Moore neighbours of every cell on a torus.

    The neighbourhood of a cell is the ``3**ndim`` block centred on it. A sum
    over that block separates into one three-cell sum per axis, so the count
    takes ``ndim`` passes instead of one per neighbour (4 instead of 80 in
    4D). Subtracting the cell itself leaves only its neighbours.

    Parameters
    ----------
    world
        Cells as 0s and 1s, with every axis at least 3 long.
    stacked
        Treat ``world`` as a stack of independent worlds along its first
        axis: cells are neighbours only within their own world. This steps
        thousands of small worlds in one pass.

    Returns
    -------
    World
        The number of living neighbours of each cell.
    """
    total = world
    for axis in range(int(stacked), world.ndim):
        total = np.roll(total, 1, axis) + total + np.roll(total, -1, axis)
    return total - world


def step(world: World, rule: Rule, stacked: bool = False) -> World:
    """Return the next generation of ``world`` under ``rule``.

    With ``stacked``, ``world`` is a stack of independent worlds along its
    first axis, as in `count_neighbours`.
    """
    birth, survival = rule.tables(world.ndim - int(stacked))
    return _apply(world, birth, survival, stacked)


def _apply(
    world: World,
    birth: NDArray[np.bool_],
    survival: NDArray[np.bool_],
    stacked: bool = False,
) -> World:
    """Advance one generation using a rule's lookup tables."""
    neighbours = count_neighbours(world, stacked)
    alive = np.where(world, survival[neighbours], birth[neighbours])
    return alive.astype(np.uint8)


class Conway:
    """A world of cells and the rule that evolves it.

    Parameters
    ----------
    shape
        Size of the world along each axis; its length is the dimension.
        Ignored when ``world`` is given.
    prob
        Chance that each cell of a random starting world is alive.
    rule
        A `Rule`, a string such as ``"B3/S23"``, or four numbers
        ``(survive_low, survive_high, birth_low, birth_high)``.
    seed
        Seed for the random starting world, for reproducible runs.
    world
        A starting world to use instead of a random one. Non-zero cells are
        alive. The array is copied, never modified.
    keep_history
        Whether to keep every generation in `history`. Turn this off for
        long runs of large worlds, where only the latest world is needed.

    Attributes
    ----------
    world : World
        The current generation.
    rule : Rule
        The rule in use.
    generation : int
        How many generations have been run.
    history : list[World]
        Every generation so far, starting world first, when ``keep_history``
        is on; otherwise only the current world.

    Examples
    --------
    >>> life = Conway(shape=(20, 20, 20, 20), prob=0.2, rule=(5, 6, 8, 8), seed=1)
    >>> life.run(10)
    10
    >>> life.world.shape
    (20, 20, 20, 20)
    """

    def __init__(
        self,
        shape: Sequence[int] = (10, 10),
        prob: float = 0.3,
        rule: RuleSpec = "B3/S23",
        seed: int | None = None,
        world: ArrayLike | None = None,
        keep_history: bool = True,
    ) -> None:
        if world is None:
            if not 0.0 <= prob <= 1.0:
                raise ValueError(f"prob must lie between 0 and 1, not {prob}")
            cells = np.random.default_rng(seed).random(tuple(shape)) < prob
        else:
            cells = np.asarray(world) != 0
        if cells.ndim == 0 or min(cells.shape) < 3:
            raise ValueError(
                f"every axis must be at least 3 cells long so that a cell's "
                f"neighbours are distinct; got shape {cells.shape}"
            )

        self.world: World = cells.astype(np.uint8)
        self.prob = prob
        self.seed = seed
        self.rule = Rule.parse(rule)
        self.keep_history = keep_history
        self.generation = 0
        self.history: list[World] = [self.world]
        self._birth, self._survival = self.rule.tables(self.world.ndim)

    @property
    def shape(self) -> tuple[int, ...]:
        """Size of the world along each axis."""
        return self.world.shape

    @property
    def ndim(self) -> int:
        """Dimension of the world."""
        return self.world.ndim

    @property
    def population(self) -> int:
        """Number of living cells in the current generation."""
        return int(np.count_nonzero(self.world))

    def step(self) -> None:
        """Advance the world by one generation."""
        self.world = _apply(self.world, self._birth, self._survival)
        self.generation += 1
        if self.keep_history:
            self.history.append(self.world)
        else:
            self.history = [self.world]

    def run(self, generations: int) -> int:
        """Advance the world, stopping early once nothing more can happen.

        The run ends before ``generations`` are up if every cell has died or
        if a generation is identical to the one before it (a still life).

        Parameters
        ----------
        generations
            The most generations to run.

        Returns
        -------
        int
            The number of generations actually run.
        """
        for done in range(generations):
            previous = self.world
            self.step()
            if not self.world.any() or np.array_equal(self.world, previous):
                return done + 1
        return generations

    def evolve(self, generations: int) -> Iterator[World]:
        """Yield the current world, then each of the next ``generations``.

        Unlike `run` this never stops early, and it hands worlds over one at
        a time, which suits drawing a long run of a large world with
        ``keep_history`` off.

        Parameters
        ----------
        generations
            How many generations to advance.

        Yields
        ------
        World
            ``generations + 1`` worlds, starting with the current one.
        """
        yield self.world
        for _ in range(generations):
            self.step()
            yield self.world

    def unique_name(self) -> str:
        """Return a file-name-safe label built from the world's settings."""
        size = "x".join(map(str, self.shape))
        rule = str(self.rule).replace("/", "_").replace(",", ".")
        return f"world_n{size}_d{self.ndim}_p{round(100 * self.prob):02d}_{rule}"

    def __repr__(self) -> str:
        """Summarise the world's settings and progress."""
        return (
            f"Conway(shape={self.shape}, rule='{self.rule}', "
            f"generation={self.generation}, population={self.population})"
        )
