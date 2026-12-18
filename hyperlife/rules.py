"""Birth/survival rules for Life-like cellular automata in any dimension.

A rule says which neighbour counts bring a dead cell to life (*birth*) and
which keep a living cell alive (*survival*). Neighbours are the cells of the
Moore neighbourhood: everything within one step along every axis, which is
``3**ndim - 1`` cells (8 in 2D, 26 in 3D, 80 in 4D).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = ["Rule", "RuleSpec", "max_neighbours"]


def max_neighbours(ndim: int) -> int:
    """Return the size of the Moore neighbourhood in ``ndim`` dimensions."""
    return int(3**ndim - 1)


@dataclass(frozen=True)
class Rule:
    """The neighbour counts for which a cell is born or survives.

    Parameters
    ----------
    birth
        Neighbour counts at which a dead cell becomes alive.
    survival
        Neighbour counts at which a living cell stays alive.

    Examples
    --------
    >>> Rule.parse("B3/S23")
    Rule(birth=frozenset({3}), survival=frozenset({2, 3}))
    >>> str(Rule.from_ranges(4, 5, 5, 5))
    'B5/S45'
    >>> str(Rule.parse("B10-12/S5,9-11"))
    'B10-12/S5,9-11'
    """

    birth: frozenset[int]
    survival: frozenset[int]

    def __post_init__(self) -> None:
        """Normalise the counts to frozensets and reject negative ones."""
        for name in ("birth", "survival"):
            counts = frozenset(int(count) for count in getattr(self, name))
            if any(count < 0 for count in counts):
                raise ValueError(f"{name} counts must be non-negative")
            object.__setattr__(self, name, counts)

    @classmethod
    def from_string(cls, text: str) -> Rule:
        """Build a rule from ``B.../S...`` notation.

        Two spellings of the counts are understood:

        * the classic one, where every digit is a count: ``"B3/S23"``;
        * a list of counts and inclusive ranges, needed once counts pass 9:
          ``"B6-8/S5,9-11"``. A lone count above 9 is written as a
          one-element range, ``"B10-10/S..."``.

        The two halves may come in either order and in either case.
        """
        parts = text.strip().split("/")
        halves = {part[:1].upper(): part[1:] for part in parts}
        if len(parts) != 2 or set(halves) != {"B", "S"}:
            raise ValueError(f"rule {text!r} is not of the form 'B.../S...'")
        try:
            return cls(_parse_counts(halves["B"]), _parse_counts(halves["S"]))
        except ValueError as error:
            raise ValueError(f"cannot read the counts in rule {text!r}") from error

    @classmethod
    def from_ranges(
        cls,
        survive_low: int,
        survive_high: int,
        birth_low: int,
        birth_high: int,
    ) -> Rule:
        """Build a rule from inclusive survival and birth ranges.

        This is the four-number notation Carter Bays used for 3D Life: a
        living cell survives with ``survive_low..survive_high`` neighbours
        and a dead cell is born with ``birth_low..birth_high``. Conway's Life
        is ``(2, 3, 3, 3)``.
        """
        return cls(
            birth=frozenset(range(birth_low, birth_high + 1)),
            survival=frozenset(range(survive_low, survive_high + 1)),
        )

    @classmethod
    def parse(cls, spec: RuleSpec) -> Rule:
        """Turn a rule, a rule string or a four-number range into a rule."""
        if isinstance(spec, Rule):
            return spec
        if isinstance(spec, str):
            return cls.from_string(spec)
        numbers = tuple(spec)
        if len(numbers) != 4:
            raise ValueError(
                "a range rule needs four numbers: "
                "(survive_low, survive_high, birth_low, birth_high)"
            )
        return cls.from_ranges(*numbers)

    def tables(self, ndim: int) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """Return the rule as lookup tables indexed by neighbour count.

        Parameters
        ----------
        ndim
            Dimension of the world the rule will run in.

        Returns
        -------
        birth, survival
            Boolean arrays of length ``3**ndim``; entry ``n`` says whether a
            dead cell is born, or a living cell survives, with ``n``
            neighbours.

        Raises
        ------
        ValueError
            If the rule uses a count that cannot occur in ``ndim``
            dimensions.
        """
        limit = max_neighbours(ndim)
        too_big = sorted(count for count in self.birth | self.survival if count > limit)
        if too_big:
            raise ValueError(
                f"rule {self} uses neighbour counts {too_big}, "
                f"but a {ndim}D cell has only {limit} neighbours"
            )
        birth = np.zeros(limit + 1, dtype=np.bool_)
        survival = np.zeros(limit + 1, dtype=np.bool_)
        birth[sorted(self.birth)] = True
        survival[sorted(self.survival)] = True
        return birth, survival

    def __str__(self) -> str:
        """Write the rule in ``B.../S...`` notation that `from_string` reads."""
        return f"B{_format_counts(self.birth)}/S{_format_counts(self.survival)}"


RuleSpec: TypeAlias = Rule | str | Iterable[int]
"""Anything `Rule.parse` accepts."""


def _parse_counts(text: str) -> frozenset[int]:
    """Read the counts of one half of a rule string."""
    if "," not in text and "-" not in text:
        return frozenset(int(digit) for digit in text)
    counts: set[int] = set()
    for item in text.split(","):
        low, _, high = item.partition("-")
        counts.update(range(int(low), int(high if "-" in item else low) + 1))
    return frozenset(counts)


def _format_counts(counts: frozenset[int]) -> str:
    """Write counts the way `_parse_counts` reads them."""
    if all(count < 10 for count in counts):
        return "".join(str(count) for count in sorted(counts))
    items = [str(low) if low == high else f"{low}-{high}" for low, high in _runs(sorted(counts))]
    if len(items) == 1 and "-" not in items[0]:
        return f"{items[0]}-{items[0]}"
    return ",".join(items)


def _runs(ordered: list[int]) -> list[tuple[int, int]]:
    """Group sorted integers into inclusive runs of consecutive values."""
    runs: list[tuple[int, int]] = []
    for value in ordered:
        if runs and value == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], value)
        else:
            runs.append((value, value))
    return runs
