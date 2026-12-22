"""Search for gliders by running small random seeds on empty boards.

This is the method Carter Bays used to find gliders in 3D Life: drop a small
random clump of cells into empty space, run it, and see what becomes of it.
Most seeds die or freeze. A few come back as the same shape in a different
place, and those are gliders.

Each seed gets a board of its own, and all the boards are stepped together as
one stacked array. After every generation each living pattern is cropped to
its bounding box. A pattern whose cropped shape has been seen before has
entered a cycle: if it is in the same place it is a still life or an
oscillator, and if it has moved it is a glider.

Examples
--------
>>> seeds = random_seeds(count=200, size=3, ndim=2, density=0.5, seed=4)
>>> results = search_seeds(seeds, "B3/S23", generations=100)
>>> sorted(outcome.value for outcome in tally(results))
['died', 'glider', 'growing', 'oscillator', 'still life']
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import permutations, product

import numpy as np
from numpy.typing import NDArray

from hyperlife.engine import World, _apply
from hyperlife.rules import Rule, RuleSpec

__all__ = [
    "Outcome",
    "SeedResult",
    "canonical_form",
    "distinct_patterns",
    "escapees",
    "random_seeds",
    "search_seeds",
    "stacked_seeds",
    "symmetric_seeds",
    "symmetries",
    "tally",
]

Label = tuple[tuple[int, ...], bytes]
"""A pattern's shape and cells, usable as a dictionary key."""

MARGIN = 2
"""Empty cells kept between a pattern and the edge of its board."""


class Outcome(Enum):
    """What became of a seed."""

    DIED = "died"
    STILL = "still life"
    OSCILLATOR = "oscillator"
    GLIDER = "glider"
    GROWING = "growing"
    """Outgrew its board. This includes a glider that leaves debris behind;
    `escapees` looks for those."""
    UNRESOLVED = "unresolved"
    """Still changing, without repeating, when the generations ran out."""


@dataclass(frozen=True, eq=False)
class SeedResult:
    """The fate of one seed.

    Attributes
    ----------
    outcome
        What became of the seed.
    seed
        The starting pattern, as given.
    generation
        When the outcome was decided: the generation the pattern died or
        outgrew its board, or the first generation of its cycle.
    period
        Length of the cycle, for still lifes (1), oscillators and gliders;
        otherwise 0.
    displacement
        How far the pattern moves along each axis in one period. All zeros
        unless the outcome is a glider.
    pattern
        The pattern cropped to its bounding box: at the start of its cycle
        for still lifes, oscillators and gliders, and at the moment it
        outgrew its board for growing seeds. Otherwise ``None``.
    """

    outcome: Outcome
    seed: World
    generation: int
    period: int = 0
    displacement: tuple[int, ...] = ()
    pattern: World | None = None

    @property
    def speed(self) -> float:
        """Cells moved per generation along the fastest axis; 0 if not a glider."""
        if not self.period:
            return 0.0
        return max((abs(step) for step in self.displacement), default=0) / self.period


def random_seeds(
    count: int, size: int, ndim: int, density: float = 0.5, seed: int | None = None
) -> World:
    """Make a stack of small random patterns to use as seeds.

    Parameters
    ----------
    count
        Number of seeds.
    size
        Side of the box each seed fills.
    ndim
        Dimension of the seeds.
    density
        Chance that each cell of a seed is alive.
    seed
        Seed for the random generator, for reproducible searches.

    Returns
    -------
    World
        An array of shape ``(count, size, ..., size)``.
    """
    cells = np.random.default_rng(seed).random((count,) + (size,) * ndim) < density
    return cells.astype(np.uint8)


def symmetric_seeds(
    count: int,
    size: int,
    ndim: int,
    density: float = 0.5,
    seed: int | None = None,
    mirrors: int = 1,
) -> World:
    """Make random seeds that are mirror images of themselves.

    Bays found that seeds with a plane of symmetry produce gliders tens to
    thousands of times as often as plain random seeds, because many gliders
    are themselves symmetric and a random seed almost never is.

    Parameters
    ----------
    count
        Number of seeds.
    size
        Side of the box each seed fills.
    ndim
        Dimension of the seeds.
    density
        Chance that each cell of a seed is alive.
    seed
        Seed for the random generator, for reproducible searches.
    mirrors
        How many axes to mirror across, starting from the first. Each seed
        is random within one corner of its box and reflected into the rest.

    Returns
    -------
    World
        An array of shape ``(count, size, ..., size)``.

    Examples
    --------
    >>> seeds = symmetric_seeds(count=3, size=5, ndim=2, seed=0)
    >>> bool((seeds == seeds[:, ::-1]).all())
    True
    """
    if not 0 <= mirrors <= ndim:
        raise ValueError(f"mirrors must be between 0 and {ndim}, not {mirrors}")
    cells = random_seeds(count, size, ndim, density, seed)
    for axis in range(1, mirrors + 1):
        half = np.take(cells, range((size + 1) // 2), axis=axis)
        rest = np.flip(np.take(half, range(size // 2), axis=axis), axis=axis)
        cells = np.concatenate([half, rest], axis=axis)
    return cells


def stacked_seeds(
    count: int,
    size: int,
    ndim: int,
    density: float = 0.5,
    seed: int | None = None,
    flat: int = 1,
    layers: int = 2,
) -> World:
    """Make random seeds that are identical in every layer along some axes.

    A stacked seed is a random pattern of lower dimension copied into
    ``layers`` adjacent layers along each of ``flat`` axes. Such a pattern
    follows a lower-dimensional rule for as long as it stays stacked, which
    lets it behave in ways no plain random seed samples: under B8 in 4D, a
    2D pattern stacked two by two evolves by the 2D rule B2.

    Parameters
    ----------
    count
        Number of seeds.
    size
        Side of the random pattern along the axes that are not stacked.
    ndim
        Dimension of the seeds.
    density
        Chance that each cell of the random pattern is alive.
    seed
        Seed for the random generator, for reproducible searches.
    flat
        How many axes to stack along, starting from the first.
    layers
        Number of identical layers along each stacked axis.

    Returns
    -------
    World
        An array of shape ``(count, layers, ..., size, ...)``, with ``flat``
        axes of length ``layers`` followed by ``ndim - flat`` of ``size``.

    Examples
    --------
    >>> stacked_seeds(count=4, size=3, ndim=4, flat=2, seed=0).shape
    (4, 2, 2, 3, 3)
    """
    if not 0 <= flat < ndim:
        raise ValueError(f"flat must be between 0 and {ndim - 1}, not {flat}")
    cells = random_seeds(count, size, ndim - flat, density, seed)
    for _ in range(flat):
        cells = np.repeat(cells[:, np.newaxis], layers, axis=1)
    return cells


def search_seeds(
    seeds: World,
    rule: RuleSpec,
    generations: int = 200,
    board: int | None = None,
) -> list[SeedResult]:
    """Run every seed alone on an empty board and report what becomes of it.

    Parameters
    ----------
    seeds
        A stack of seed patterns along the first axis, as `random_seeds`
        makes. The remaining axes set the dimension of the search.
    rule
        The rule to run, in any form `Rule.parse` accepts.
    generations
        The most generations to run a seed before calling it unresolved.
    board
        Side of the board each seed runs on. A pattern that comes within
        ``MARGIN`` cells of filling it counts as growing. The default leaves
        ten cells of room around the seed.

    Returns
    -------
    list[SeedResult]
        One result per seed, in the order given.
    """
    seeds = (np.asarray(seeds) != 0).astype(np.uint8)
    ndim = seeds.ndim - 1
    side = max(seeds.shape[1:]) + 20 if board is None else board
    if side < max(seeds.shape[1:]) + 2 * MARGIN:
        raise ValueError(
            f"a board of side {side} is too small for seeds of shape {seeds.shape[1:]}"
        )
    birth, survival = Rule.parse(rule).tables(ndim)

    boards = np.zeros((len(seeds),) + (side,) * ndim, dtype=np.uint8)
    centre = [slice((side - n) // 2, (side - n) // 2 + n) for n in seeds.shape[1:]]
    boards[tuple([slice(None), *centre])] = seeds

    # Boards are re-centred as their patterns drift; `shifts` remembers by how
    # much, so that a pattern's true position can still be followed.
    shifts = np.zeros((len(seeds), ndim), dtype=np.int64)
    pending = np.arange(len(seeds))
    seen: list[dict[Label, tuple[int, NDArray[np.int64]]]]
    seen = [{} for _ in seeds]
    results: dict[int, SeedResult] = {}

    for generation in range(generations + 1):
        low, high = _bounding_boxes(boards)
        resolved = np.zeros(len(pending), dtype=bool)
        for row, index in enumerate(pending.tolist()):
            result = _examine(
                boards[row], seeds[index], low[row], high[row], shifts[row], seen[index], generation
            )
            if result is not None:
                results[index] = result
                resolved[row] = True
        boards, shifts, pending = boards[~resolved], shifts[~resolved], pending[~resolved]
        if not len(pending):
            break
        if generation < generations:
            boards = _apply(boards, birth, survival, stacked=True)

    for index in pending.tolist():
        results[index] = SeedResult(Outcome.UNRESOLVED, seeds[index], generations)
    return [results[index] for index in range(len(seeds))]


def _bounding_boxes(boards: World) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Find the bounding box of the living cells on each board of a stack.

    Returns the lowest and highest occupied index along each axis, as arrays
    of shape ``(boards, ndim)``. An empty board has ``low > high``.
    """
    ndim = boards.ndim - 1
    low = np.empty((len(boards), ndim), dtype=np.int64)
    high = np.empty((len(boards), ndim), dtype=np.int64)
    for axis in range(ndim):
        side = boards.shape[axis + 1]
        others = tuple(other + 1 for other in range(ndim) if other != axis)
        occupied = np.asarray(boards.any(axis=others))
        empty = ~occupied.any(axis=1)
        low[:, axis] = np.where(empty, side, occupied.argmax(axis=1))
        high[:, axis] = np.where(empty, -1, side - 1 - occupied[:, ::-1].argmax(axis=1))
    return low, high


def _examine(
    board: World,
    seed: World,
    low: NDArray[np.int64],
    high: NDArray[np.int64],
    shift: NDArray[np.int64],
    seen: dict[Label, tuple[int, NDArray[np.int64]]],
    generation: int,
) -> SeedResult | None:
    """Decide one board's outcome, or return ``None`` if it is still open.

    An open board is re-centred in place when its pattern nears an edge, and
    ``shift`` is updated to match.
    """
    side = board.shape[0]
    if low[0] > high[0]:
        return SeedResult(Outcome.DIED, seed, generation)
    pattern = board[tuple(slice(lo, hi + 1) for lo, hi in zip(low, high, strict=True))]
    if (high - low + 1 > side - 2 * MARGIN).any():
        return SeedResult(Outcome.GROWING, seed, generation, pattern=pattern.copy())
    key = (pattern.shape, pattern.tobytes())
    position = low - shift
    if key in seen:
        start, origin = seen[key]
        displacement = tuple(int(step) for step in position - origin)
        period = generation - start
        if any(displacement):
            outcome = Outcome.GLIDER
        else:
            outcome = Outcome.STILL if period == 1 else Outcome.OSCILLATOR
        return SeedResult(outcome, seed, start, period, displacement, pattern.copy())
    seen[key] = (generation, position)

    if (low < MARGIN).any() or (high > side - 1 - MARGIN).any():
        recentre = (side - (high - low + 1)) // 2 - low
        board[...] = np.roll(board, tuple(int(step) for step in recentre), tuple(range(board.ndim)))
        shift += recentre
    return None


def tally(results: list[SeedResult]) -> Counter[Outcome]:
    """Count the results of a search by outcome."""
    return Counter(result.outcome for result in results)


def symmetries(pattern: World) -> Iterator[World]:
    """Yield every rotation and reflection of a pattern.

    These are the axis permutations combined with the axis flips: 8 in 2D,
    48 in 3D and 384 in 4D. A symmetric pattern yields some of them twice.
    """
    for order in permutations(range(pattern.ndim)):
        turned = np.transpose(pattern, order)
        for flips in product((False, True), repeat=pattern.ndim):
            yield np.flip(turned, tuple(axis for axis, flip in enumerate(flips) if flip))


def canonical_form(
    pattern: World, rule: RuleSpec, period: int = 1
) -> tuple[tuple[int, ...], bytes]:
    """Return a label shared by every phase and orientation of a pattern.

    Two finds of the same still life, oscillator or glider get the same
    label however they are turned or mirrored and whichever phase of the
    cycle each was caught in.

    Parameters
    ----------
    pattern
        The pattern, cropped or not.
    rule
        The rule the pattern lives under.
    period
        Length of the pattern's cycle.

    Returns
    -------
    Label
        The shape and cells of the smallest phase and orientation, in an
        arbitrary but fixed order.
    """
    birth, survival = Rule.parse(rule).tables(pattern.ndim)
    phase = _crop((np.asarray(pattern) != 0).astype(np.uint8))
    best: Label | None = None
    for _ in range(period):
        # Cheap tests first: only a phase and orientation that could beat the
        # best so far is turned into bytes.
        for form in symmetries(phase):
            if best is None or form.shape <= best[0]:
                label = (form.shape, form.tobytes())
                if best is None or label < best:
                    best = label
        # Two empty cells all round keep a pattern from meeting itself across
        # the wrapped edges of this small board.
        phase = _crop(_apply(np.pad(phase, MARGIN), birth, survival))
    assert best is not None
    return best


def _crop(board: World) -> World:
    """Cut a board down to the bounding box of its living cells."""
    low, high = _bounding_boxes(board[np.newaxis])
    return board[tuple(slice(lo, hi + 1) for lo, hi in zip(low[0], high[0], strict=True))]


def distinct_patterns(
    results: list[SeedResult], rule: RuleSpec, outcome: Outcome = Outcome.GLIDER
) -> list[tuple[SeedResult, int]]:
    """Group the results with one outcome into distinct patterns.

    Parameters
    ----------
    results
        Results from `search_seeds`.
    rule
        The rule the search ran under.
    outcome
        Which outcome to group: gliders, oscillators or still lifes.

    Returns
    -------
    list[tuple[SeedResult, int]]
        One representative result per distinct pattern with the number of
        seeds that produced it, most common first.
    """
    groups: dict[Label, tuple[SeedResult, int]] = {}
    for result in results:
        if result.outcome is outcome and result.pattern is not None:
            label = canonical_form(result.pattern, rule, result.period)
            first, count = groups.get(label, (result, 0))
            groups[label] = (first, count + 1)
    return sorted(groups.values(), key=lambda group: -group[1])


def escapees(
    results: list[SeedResult],
    rule: RuleSpec,
    generations: int = 200,
    board: int | None = None,
    gap: int = 2,
    largest: int = 8,
) -> list[SeedResult]:
    """Look for gliders flying out of the seeds that outgrew their boards.

    A glider that leaves debris behind, or a seed that throws off a glider
    and keeps churning, never repeats as a whole, so `search_seeds` can only
    call it growing. This is Bays' remedy: take whatever has reached the
    outside of the pattern, put it on an empty board by itself, and see
    whether it flies.

    For each growing result, the group of cells at each of the pattern's
    outer faces is cut out and run as a seed of its own.

    Parameters
    ----------
    results
        Results from `search_seeds`. Only the growing ones are examined.
    rule
        The rule the search ran under.
    generations
        The most generations to run each cut-out piece.
    board
        Side of the board each piece runs on, as in `search_seeds`.
    gap
        Cells closer together than this many empty cells count as one piece.
    largest
        Pieces wider than this are skipped; they are the bulk of the
        pattern, not something leaving it.

    Returns
    -------
    list[SeedResult]
        One result per distinct piece that turned out to be a glider. Its
        ``seed`` is the piece, not the seed of the original search.
    """
    pieces: dict[Label, World] = {}
    for result in results:
        if result.outcome is Outcome.GROWING and result.pattern is not None:
            for piece in _outer_pieces(result.pattern, gap):
                if max(piece.shape) <= largest:
                    pieces.setdefault((piece.shape, piece.tobytes()), piece)
    if not pieces:
        return []
    ndim = next(iter(pieces.values())).ndim
    seeds = np.zeros((len(pieces),) + (largest,) * ndim, dtype=np.uint8)
    for row, piece in enumerate(pieces.values()):
        seeds[row][tuple(slice(0, n) for n in piece.shape)] = piece
    found = search_seeds(seeds, rule, generations, board)
    return [result for result in found if result.outcome is Outcome.GLIDER]


def _outer_pieces(pattern: World, gap: int) -> Iterator[World]:
    """Yield the connected group of cells at each outer face of a pattern.

    Cells belong to one group when a chain of living cells joins them with
    no more than ``gap`` empty cells between neighbours in the chain.
    """
    cells = np.argwhere(pattern)
    for axis in range(pattern.ndim):
        for end in (cells[:, axis].argmin(), cells[:, axis].argmax()):
            member = np.zeros(len(cells), dtype=bool)
            frontier = np.array([end])
            while len(frontier):
                member[frontier] = True
                reach = np.abs(cells[:, np.newaxis] - cells[frontier]).max(axis=2)
                frontier = np.flatnonzero((reach <= gap + 1).any(axis=1) & ~member)
            group = cells[member]
            piece = np.zeros(tuple(np.ptp(group, axis=0) + 1), dtype=np.uint8)
            piece[tuple((group - group.min(axis=0)).T)] = 1
            yield piece
