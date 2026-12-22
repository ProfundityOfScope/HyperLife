import json

import numpy as np
import pytest

from hyperlife import Rule, step
from hyperlife.search import (
    Outcome,
    canonical_form,
    escapees,
    random_seeds,
    search_seeds,
    stacked_seeds,
    symmetric_seeds,
    tally,
)
from hyperlife.survey import GliderFind, RuleReport, leaves_box, sample_rules, survey_rule

LIFE = "B3/S23"


@pytest.mark.parametrize("size", [4, 5])
@pytest.mark.parametrize("mirrors", [0, 1, 2, 3])
def test_symmetric_seeds_mirror_across_the_first_axes(size: int, mirrors: int) -> None:
    seeds = symmetric_seeds(count=20, size=size, ndim=3, seed=3, mirrors=mirrors)
    assert seeds.shape == (20, size, size, size)
    for axis in range(1, 4):
        mirrored = bool((seeds == np.flip(seeds, axis)).all())
        assert mirrored == (axis <= mirrors)


def test_symmetric_seeds_reject_too_many_mirrors() -> None:
    with pytest.raises(ValueError, match="mirrors"):
        symmetric_seeds(count=1, size=3, ndim=2, mirrors=3)


def test_stacked_seeds_repeat_one_pattern_in_every_layer() -> None:
    seeds = stacked_seeds(count=10, size=3, ndim=4, seed=2, flat=2, layers=2)
    assert seeds.shape == (10, 2, 2, 3, 3)
    assert (seeds == seeds[:, :1, :1]).all()
    assert len({seed.tobytes() for seed in seeds}) > 1


def test_stacked_seeds_need_an_axis_left_to_be_random() -> None:
    with pytest.raises(ValueError, match="flat"):
        stacked_seeds(count=1, size=3, ndim=2, flat=2)


def test_stacked_pattern_follows_the_lower_dimensional_rule() -> None:
    # Two layers of a 2D pattern under B8 in 4D count four cells per square,
    # so a block of two squares side by side gives birth as B2 does in 2D.
    flat = np.zeros((1, 6, 6), dtype=np.uint8)
    flat[0, 2:4, 2] = 1
    stacked = np.repeat(np.repeat(flat[:, np.newaxis, np.newaxis], 2, axis=1), 2, axis=2)
    low = search_seeds(flat, "B2/S", generations=12, board=30)[0]
    high = search_seeds(stacked, "B8/S", generations=12, board=30)[0]
    assert low.outcome is high.outcome


def test_growing_results_keep_the_overgrown_pattern() -> None:
    seeds = random_seeds(count=300, size=5, ndim=2, density=0.4, seed=1)
    results = search_seeds(seeds, LIFE, generations=300, board=25)
    growing = [result for result in results if result.outcome is Outcome.GROWING]
    assert growing
    assert all(result.pattern is not None and result.pattern.any() for result in growing)


def test_escapees_find_gliders_thrown_off_by_growing_seeds() -> None:
    seeds = random_seeds(count=600, size=5, ndim=2, density=0.4, seed=1)
    results = search_seeds(seeds, LIFE, generations=300, board=25)
    found = escapees(results, LIFE)
    assert found
    glider = canonical_form(np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.uint8), LIFE, 4)
    for result in found:
        assert result.outcome is Outcome.GLIDER
        assert result.pattern is not None
        assert canonical_form(result.pattern, LIFE, result.period) == glider


def test_escapees_of_a_search_without_growth_is_empty() -> None:
    results = search_seeds(random_seeds(20, 3, 2, seed=0), "B3/S", generations=50)
    assert Outcome.GROWING not in tally(results)
    assert escapees(results, "B3/S") == []


def test_canonical_form_is_the_same_from_every_phase() -> None:
    board = np.pad(np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.uint8), 8)
    labels = set()
    for _ in range(8):
        labels.add(canonical_form(board, LIFE, period=4))
        board = step(board, Rule.parse(LIFE))
    assert len(labels) == 1


def test_sample_rules_are_distinct_gapped_and_reproducible() -> None:
    rules = sample_rules(40, births=[5, 6], survivals=range(2, 10), seed=5)
    assert len(rules) == len(set(rules)) == 40
    assert rules == sample_rules(40, births=[5, 6], survivals=range(2, 10), seed=5)
    assert all(rule.birth <= {5, 6} and rule.birth for rule in rules)
    assert all(rule.survival <= set(range(2, 10)) and len(rule.survival) <= 4 for rule in rules)
    gapped = [
        r for r in rules if r.survival and len(r.survival) <= max(r.survival) - min(r.survival)
    ]
    assert gapped


def test_sample_rules_stop_when_no_more_exist() -> None:
    rules = sample_rules(50, births=[3], survivals=[2, 3], seed=0)
    assert {str(rule) for rule in rules} == {"B3/S", "B3/S2", "B3/S3", "B3/S23"}


def test_leaves_box_tells_fertile_rules_from_confined_ones() -> None:
    seeds = random_seeds(count=50, size=3, ndim=2, seed=0)
    assert leaves_box(seeds, LIFE)
    # No dead cell outside a box sees more than three of its cells.
    assert not leaves_box(seeds, "B4/S234")


def test_survey_of_life_finds_its_glider_and_round_trips_through_json() -> None:
    report = survey_rule(LIFE, ndim=2, seeds=300, clumps=2, soups=2, seed=1)
    assert report.rule == LIFE
    assert report.fertile and report.mortal
    assert set(report.seeds) == {"random", "mirrored", "mirrored twice", "stacked"}
    assert all(sum(counts.values()) == 300 for counts in report.seeds.values())
    assert (report.gliders[0].cells, report.gliders[0].period) == (5, 4)
    assert report.gliders[0].world().sum() == 5
    assert sum(report.clumps.values()) == 2 and sum(report.soups.values()) == 2
    assert RuleReport.from_json(json.loads(json.dumps(report.to_json()))) == report


def test_survey_of_a_confined_rule_reports_no_fertility_and_no_gliders() -> None:
    report = survey_rule("B4/S234", ndim=2, seeds=100, clumps=1, soups=1)
    assert not report.fertile
    assert report.gliders == ()
    assert report.calm
    assert report.growing("random") == 0.0


def test_glider_find_rebuilds_its_pattern() -> None:
    find = GliderFind(3, 2, (0, 1), 1, ("random",), ((0, 0), (0, 2), (1, 1)))
    assert find.world().tolist() == [[1, 0, 1], [0, 1, 0]]
