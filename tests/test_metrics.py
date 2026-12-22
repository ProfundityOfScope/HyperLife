"""Tests for the soup and clump measurements."""

import numpy as np
import pytest
from numpy.typing import NDArray

from hyperlife import Conway
from hyperlife.metrics import Fate, Ignition, run_clump, run_soup

LIFE = "B3/S23"


def board(*cells: tuple[int, int], side: int = 8) -> NDArray[np.uint8]:
    world = np.zeros((side, side), dtype=np.uint8)
    for cell in cells:
        world[cell] = 1
    return world


BLOCK = board((3, 3), (3, 4), (4, 3), (4, 4))
BLINKER = board((3, 2), (3, 3), (3, 4))
GLIDER = board((1, 2), (2, 3), (3, 1), (3, 2), (3, 3))


class TestRunSoup:
    def test_block_is_frozen_from_the_start(self) -> None:
        run = run_soup(LIFE, world=BLOCK)
        assert (run.fate, run.period, run.settled_at) == (Fate.FROZEN, 1, 0)
        assert run.generations == 1
        assert run.activity() == 0.0
        assert run.volatility() == 0.0

    def test_blinker_is_periodic(self) -> None:
        run = run_soup(LIFE, world=BLINKER)
        assert (run.fate, run.period, run.settled_at) == (Fate.PERIODIC, 2, 0)
        assert run.populations.tolist() == [3, 3, 3]
        assert run.changes.tolist() == [4, 4]
        assert run.activity() == pytest.approx(4 / 64)
        assert run.volatility() == pytest.approx(4 / 3)

    def test_glider_circling_the_torus_is_periodic(self) -> None:
        run = run_soup(LIFE, world=GLIDER)
        assert (run.fate, run.period, run.settled_at) == (Fate.PERIODIC, 32, 0)

    def test_lone_cell_dies(self) -> None:
        run = run_soup(LIFE, world=board((3, 3)))
        assert (run.fate, run.period, run.settled_at) == (Fate.DIED, 0, 1)
        assert run.density == 0.0

    def test_empty_world_is_dead_at_once(self) -> None:
        run = run_soup(LIFE, world=board())
        assert (run.fate, run.settled_at, run.generations) == (Fate.DIED, 0, 0)
        assert run.activity() == 0.0
        assert run.population_trend == 0.0

    def test_death_on_the_last_generation_counts(self) -> None:
        run = run_soup(LIFE, world=board((3, 3)), generations=1)
        assert (run.fate, run.settled_at) == (Fate.DIED, 1)

    def test_transient_before_settling_is_measured(self) -> None:
        # An L of three cells becomes a block after one step.
        run = run_soup(LIFE, world=board((3, 3), (3, 4), (4, 3)))
        assert (run.fate, run.period, run.settled_at) == (Fate.FROZEN, 1, 1)

    def test_unsettled_when_generations_run_out(self) -> None:
        run = run_soup(LIFE, world=GLIDER, generations=10)
        assert (run.fate, run.period, run.settled_at) == (Fate.UNSETTLED, 0, 10)
        assert run.generations == 10

    def test_boiling_rule_is_unsettled_and_volatile(self) -> None:
        # 3D rule B4/S4 keeps a random soup churning at a steady density.
        run = run_soup("B4/S4", shape=(12, 12, 12), fill=0.2, seed=0, generations=60)
        assert run.fate is Fate.UNSETTLED
        assert run.volatility() > 1.0
        assert 0.5 < run.population_trend < 2.0

    def test_matches_the_engine(self) -> None:
        run = run_soup(LIFE, shape=(16, 16), fill=0.3, seed=3, generations=20)
        life = Conway((16, 16), 0.3, LIFE, seed=3)
        populations = [life.population]
        for _ in range(run.generations):
            life.step()
            populations.append(life.population)
        assert run.populations.tolist() == populations

    def test_seed_makes_runs_reproducible(self) -> None:
        first = run_soup(LIFE, shape=(16, 16), seed=5, generations=50)
        again = run_soup(LIFE, shape=(16, 16), seed=5, generations=50)
        assert first.summary() == again.summary()

    def test_fill_is_measured_from_a_given_world(self) -> None:
        assert run_soup(LIFE, world=BLOCK).fill == pytest.approx(4 / 64)

    def test_summary_is_flat_and_plain(self) -> None:
        summary = run_soup(LIFE, world=BLINKER).summary()
        assert summary["rule"] == LIFE
        assert summary["fate"] == "periodic"
        assert summary["ndim"] == 2
        assert all(type(value) in (str, int, float) for value in summary.values())


class TestRunClump:
    def test_life_clump_stays_contained(self) -> None:
        run = run_clump(LIFE, ndim=2, seed=1)
        assert run.outcome is Ignition.CONTAINED
        assert run.generation == 100

    def test_rule_without_births_dies(self) -> None:
        run = run_clump("B/S", ndim=3, seed=0)
        assert (run.outcome, run.generation) == (Ignition.DIED, 1)
        assert run.growth == 0.0

    def test_eager_rule_ignites(self) -> None:
        run = run_clump("B1/S", ndim=2, clump=4, fill=0.5, seed=0)
        assert run.outcome is Ignition.IGNITED
        assert run.populations[-1] > 4**2
        assert run.generation == len(run.populations) - 1

    def test_empty_clump_is_dead_at_once(self) -> None:
        run = run_clump(LIFE, ndim=2, fill=0.0)
        assert (run.outcome, run.generation, run.growth) == (Ignition.DIED, 0, 0.0)

    def test_clump_starts_inside_its_box(self) -> None:
        run = run_clump(LIFE, ndim=2, clump=5, fill=1.0, generations=0)
        assert run.populations.tolist() == [25]
        assert run.outcome is Ignition.CONTAINED

    def test_summary_is_flat_and_plain(self) -> None:
        summary = run_clump(LIFE, ndim=2, seed=1).summary()
        assert summary["outcome"] == "contained"
        assert all(type(value) in (str, int, float) for value in summary.values())
