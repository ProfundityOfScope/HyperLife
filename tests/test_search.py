import numpy as np
import pytest

from hyperlife import Rule, World, count_neighbours, step
from hyperlife.search import (
    Outcome,
    SeedResult,
    canonical_form,
    distinct_patterns,
    random_seeds,
    search_seeds,
    symmetries,
    tally,
)

LIFE = "B3/S23"


def pattern(*rows: str) -> World:
    return np.array([[char == "#" for char in row] for row in rows], dtype=np.uint8)


GLIDER = pattern(".#.", "..#", "###")
LWSS = pattern(".#..#", "#....", "#...#", "####.")
BLINKER = pattern("###")
BLOCK = pattern("##", "##")
R_PENTOMINO = pattern(".##", "##.", ".#.")


def search_one(seed: World, **kwargs: int) -> SeedResult:
    return search_seeds(seed[np.newaxis], LIFE, **kwargs)[0]


def test_stacked_worlds_do_not_see_each_other() -> None:
    rng = np.random.default_rng(0)
    stack = (rng.random((5, 6, 7, 8)) < 0.4).astype(np.uint8)
    counts = count_neighbours(stack, stacked=True)
    rule = Rule.parse("B6/S3-6")
    stepped = step(stack, rule, stacked=True)
    for world, count, after in zip(stack, counts, stepped, strict=True):
        np.testing.assert_array_equal(count, count_neighbours(world))
        np.testing.assert_array_equal(after, step(world, rule))


def test_glider_is_found_with_its_period_and_displacement() -> None:
    result = search_one(GLIDER)
    assert result.outcome is Outcome.GLIDER
    assert result.period == 4
    assert result.displacement == (1, 1)
    assert result.generation == 0
    assert result.speed == 0.25
    assert result.pattern is not None
    np.testing.assert_array_equal(result.pattern, GLIDER)


def test_glider_is_followed_across_many_recentrings() -> None:
    result = search_one(pattern("#..", ".##", "##.", "..."), board=9, generations=50)
    assert result.outcome is Outcome.GLIDER
    assert result.period == 4


def test_orthogonal_spaceship() -> None:
    result = search_one(LWSS)
    assert result.outcome is Outcome.GLIDER
    assert result.period == 4
    assert sorted(map(abs, result.displacement)) == [0, 2]
    assert result.speed == 0.5


def test_still_life_oscillator_and_death() -> None:
    block, blinker, lonely = search_seeds(
        np.stack([np.pad(BLOCK, ((0, 1), (0, 1))), np.pad(BLINKER, ((1, 1), (0, 0))), np.eye(3)]),
        LIFE,
    )
    assert (block.outcome, block.period, block.displacement) == (Outcome.STILL, 1, (0, 0))
    assert (blinker.outcome, blinker.period) == (Outcome.OSCILLATOR, 2)
    assert (lonely.outcome, lonely.period, lonely.pattern) == (Outcome.DIED, 0, None)
    assert lonely.generation == 2
    assert block.speed == blinker.speed == lonely.speed == 0.0


def test_pattern_settling_later_reports_the_start_of_its_cycle() -> None:
    result = search_one(pattern("###", "#..", "..."))
    assert result.outcome is Outcome.STILL
    assert result.generation > 0


def test_r_pentomino_outgrows_a_small_board_or_runs_out_of_time() -> None:
    assert search_one(R_PENTOMINO, board=20, generations=500).outcome is Outcome.GROWING
    unresolved = search_one(R_PENTOMINO, board=60, generations=20)
    assert unresolved.outcome is Outcome.UNRESOLVED
    assert unresolved.generation == 20


def test_results_keep_the_order_and_content_of_the_seeds() -> None:
    seeds = random_seeds(50, 3, 2, seed=1)
    results = search_seeds(seeds, LIFE, generations=60)
    assert len(results) == 50
    for seed, result in zip(seeds, results, strict=True):
        np.testing.assert_array_equal(result.seed, seed)
    assert sum(tally(results).values()) == 50


def test_board_too_small_for_the_seeds_is_rejected() -> None:
    with pytest.raises(ValueError, match="too small"):
        search_seeds(random_seeds(2, 4, 2), LIFE, board=6)


def test_random_seeds() -> None:
    seeds = random_seeds(1000, 4, 3, density=0.25, seed=2)
    assert seeds.shape == (1000, 4, 4, 4)
    assert seeds.dtype == np.uint8
    assert seeds.mean() == pytest.approx(0.25, abs=0.01)
    np.testing.assert_array_equal(seeds, random_seeds(1000, 4, 3, density=0.25, seed=2))


@pytest.mark.parametrize(("ndim", "count"), [(2, 8), (3, 48), (4, 384)])
def test_symmetries_of_an_asymmetric_pattern_are_all_different(ndim: int, count: int) -> None:
    shape = tuple(range(3, 3 + ndim))
    asymmetric = (np.random.default_rng(3).random(shape) < 0.5).astype(np.uint8)
    forms = {(form.shape, form.tobytes()) for form in symmetries(asymmetric)}
    assert len(forms) == count


def test_canonical_form_ignores_orientation_phase_and_padding() -> None:
    label = canonical_form(GLIDER, LIFE, period=4)
    life = Rule.parse(LIFE)
    later = step(step(np.pad(GLIDER, 3), life), life)
    for form in [*symmetries(GLIDER), later, np.pad(GLIDER, 2)]:
        assert canonical_form(form, LIFE, period=4) == label
    assert canonical_form(BLINKER, LIFE, 2) == canonical_form(BLINKER.T, LIFE, 2)
    assert canonical_form(BLINKER, LIFE, 2) != canonical_form(BLOCK, LIFE, 1)


def test_distinct_patterns_groups_a_random_search() -> None:
    results = search_seeds(random_seeds(2000, 3, 2, seed=4), LIFE, generations=100)
    gliders = distinct_patterns(results, LIFE)
    assert len(gliders) == 1
    assert gliders[0][1] == tally(results)[Outcome.GLIDER] > 0
    still = distinct_patterns(results, LIFE, Outcome.STILL)
    counts = [count for _, count in still]
    assert counts == sorted(counts, reverse=True)
    assert still[0][0].pattern is not None
    np.testing.assert_array_equal(still[0][0].pattern, BLOCK)
    blinkers = [
        count
        for result, count in distinct_patterns(results, LIFE, Outcome.OSCILLATOR)
        if result.pattern is not None and result.pattern.size == 3
    ]
    assert len(blinkers) == 1


def test_three_dimensional_search_runs_and_classifies() -> None:
    results = search_seeds(random_seeds(300, 3, 3, seed=0), "B6/S3-6", generations=40)
    outcomes = tally(results)
    assert sum(outcomes.values()) == 300
    assert outcomes[Outcome.DIED] > 0
    assert outcomes[Outcome.STILL] > 0
