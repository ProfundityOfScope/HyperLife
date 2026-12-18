import numpy as np
import pytest

from hyperlife import Rule, max_neighbours


@pytest.mark.parametrize(("ndim", "expected"), [(1, 2), (2, 8), (3, 26), (4, 80)])
def test_max_neighbours(ndim: int, expected: int) -> None:
    assert max_neighbours(ndim) == expected


@pytest.mark.parametrize(
    ("text", "birth", "survival"),
    [
        ("B3/S23", {3}, {2, 3}),
        ("S23/B3", {3}, {2, 3}),
        ("b36/s23", {3, 6}, {2, 3}),
        ("B/S", set(), set()),
        ("B6-8/S5,9-11", {6, 7, 8}, {5, 9, 10, 11}),
        ("B10-10/S4,12", {10}, {4, 12}),
        (" B3/S23 ", {3}, {2, 3}),
    ],
)
def test_from_string(text: str, birth: set[int], survival: set[int]) -> None:
    rule = Rule.from_string(text)
    assert rule.birth == birth
    assert rule.survival == survival


@pytest.mark.parametrize("text", ["", "B3", "B3/B4", "B3/S23/S4", "X3/S23", "B3/Sx", "B3-/S2"])
def test_from_string_rejects_malformed_rules(text: str) -> None:
    with pytest.raises(ValueError, match="rule"):
        Rule.from_string(text)


def test_from_ranges_is_conways_life() -> None:
    assert Rule.from_ranges(2, 3, 3, 3) == Rule.from_string("B3/S23")


def test_parse_accepts_every_spelling() -> None:
    life = Rule(frozenset({3}), frozenset({2, 3}))
    assert Rule.parse(life) is life
    assert Rule.parse("B3/S23") == life
    assert Rule.parse((2, 3, 3, 3)) == life
    assert Rule.parse([2, 3, 3, 3]) == life
    assert Rule.parse(np.array([2, 3, 3, 3])) == life


def test_parse_rejects_wrong_length_ranges() -> None:
    with pytest.raises(ValueError, match="four numbers"):
        Rule.parse((2, 3, 3))


def test_negative_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        Rule(frozenset({-1}), frozenset())


@pytest.mark.parametrize(
    "rule",
    [
        Rule.from_string("B3/S23"),
        Rule.from_string("B/S"),
        Rule.from_ranges(5, 6, 8, 8),
        Rule.from_ranges(10, 14, 9, 11),
        Rule(frozenset({10}), frozenset({12})),
        Rule(frozenset({2, 10, 11, 40}), frozenset({80})),
    ],
)
def test_string_round_trip(rule: Rule) -> None:
    assert Rule.from_string(str(rule)) == rule


def test_tables() -> None:
    birth, survival = Rule.from_string("B3/S23").tables(2)
    assert birth.tolist() == [False, False, False, True, False, False, False, False, False]
    assert survival.tolist() == [False, False, True, True, False, False, False, False, False]
    assert len(Rule.from_ranges(5, 6, 8, 8).tables(4)[0]) == 81


def test_tables_reject_counts_beyond_the_neighbourhood() -> None:
    with pytest.raises(ValueError, match="only 8 neighbours"):
        Rule.from_string("B9/S23").tables(2)


def test_rules_are_hashable() -> None:
    assert len({Rule.from_string("B3/S23"), Rule.from_ranges(2, 3, 3, 3)}) == 1
