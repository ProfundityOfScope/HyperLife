from itertools import product

import numpy as np
import pytest

from hyperlife import Conway, Rule, World, count_neighbours, max_neighbours, step

LIFE = Rule.from_string("B3/S23")


def brute_force_neighbours(world: World) -> World:
    """Count neighbours the obvious way: one shifted copy per neighbour."""
    total = np.zeros(world.shape, dtype=np.int64)
    for offset in product((-1, 0, 1), repeat=world.ndim):
        if any(offset):
            total += np.roll(world, offset, axis=tuple(range(world.ndim)))
    return total.astype(np.uint8)


def random_world(shape: tuple[int, ...], prob: float, seed: int) -> World:
    return (np.random.default_rng(seed).random(shape) < prob).astype(np.uint8)


def place(pattern: list[str], shape: tuple[int, int], corner: tuple[int, int] = (1, 1)) -> World:
    """Put a pattern drawn with ``#`` for living cells onto an empty board."""
    world = np.zeros(shape, dtype=np.uint8)
    cells = np.array([[char == "#" for char in row] for row in pattern], dtype=np.uint8)
    row, col = corner
    world[row : row + cells.shape[0], col : col + cells.shape[1]] = cells
    return world


SHAPES = [(5,), (9, 7), (3, 3), (6, 5, 7), (3, 4, 5), (5, 4, 6, 3), (4, 4, 4, 4, 4)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("prob", [0.1, 0.5, 1.0])
def test_count_neighbours_matches_brute_force(shape: tuple[int, ...], prob: float) -> None:
    world = random_world(shape, prob, seed=len(shape))
    counts = count_neighbours(world)
    assert counts.dtype == np.uint8
    np.testing.assert_array_equal(counts, brute_force_neighbours(world))


@pytest.mark.parametrize("ndim", [1, 2, 3, 4])
def test_full_world_has_every_neighbour(ndim: int) -> None:
    world = np.ones((4,) * ndim, dtype=np.uint8)
    assert (count_neighbours(world) == max_neighbours(ndim)).all()


def test_count_neighbours_wraps_around_edges() -> None:
    world = np.zeros((5, 6), dtype=np.uint8)
    world[0, 0] = 1
    counts = count_neighbours(world)
    assert counts[0, 0] == 0
    for row, col in [(4, 5), (4, 0), (0, 5), (1, 1), (4, 1), (1, 5)]:
        assert counts[row, col] == 1
    assert counts.sum() == 8


@pytest.mark.parametrize("shape", [(8, 9), (6, 5, 7), (5, 4, 6, 5)])
def test_step_matches_brute_force_for_random_rules(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(42)
    limit = max_neighbours(len(shape))
    for _ in range(10):
        rule = Rule(
            birth=frozenset(rng.choice(limit + 1, size=4).tolist()),
            survival=frozenset(rng.choice(limit + 1, size=6).tolist()),
        )
        world = random_world(shape, 0.4, seed=int(rng.integers(1_000_000)))
        neighbours = brute_force_neighbours(world)
        expected = [
            count in (rule.survival if alive else rule.birth)
            for alive, count in zip(world.flat, neighbours.flat, strict=True)
        ]
        result = step(world, rule)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result.ravel(), np.array(expected, dtype=np.uint8))


def test_step_does_not_modify_its_input() -> None:
    world = random_world((8, 8), 0.4, seed=0)
    before = world.copy()
    step(world, LIFE)
    np.testing.assert_array_equal(world, before)


def test_block_is_a_still_life() -> None:
    block = place(["##", "##"], (6, 6))
    np.testing.assert_array_equal(step(block, LIFE), block)


def test_blinker_has_period_two() -> None:
    horizontal = place(["###"], (5, 5), corner=(2, 1))
    vertical = place(["#", "#", "#"], (5, 5), corner=(1, 2))
    np.testing.assert_array_equal(step(horizontal, LIFE), vertical)
    np.testing.assert_array_equal(step(vertical, LIFE), horizontal)


def test_glider_moves_one_cell_diagonally_every_four_generations() -> None:
    glider = place([".#.", "..#", "###"], (8, 8))
    world = glider
    for _ in range(4):
        world = step(world, LIFE)
    np.testing.assert_array_equal(world, np.roll(glider, (1, 1), axis=(0, 1)))


def test_glider_returns_home_around_the_torus() -> None:
    life = Conway(world=place([".#.", "..#", "###"], (8, 8)))
    assert life.run(32) == 32
    np.testing.assert_array_equal(life.world, life.history[0])


def test_random_worlds_are_reproducible() -> None:
    first = Conway(shape=(6, 6, 6), prob=0.3, seed=7)
    second = Conway(shape=(6, 6, 6), prob=0.3, seed=7)
    other = Conway(shape=(6, 6, 6), prob=0.3, seed=8)
    np.testing.assert_array_equal(first.world, second.world)
    assert not np.array_equal(first.world, other.world)


@pytest.mark.parametrize(("prob", "population"), [(0.0, 0), (1.0, 5**4)])
def test_prob_extremes(prob: float, population: int) -> None:
    assert Conway(shape=(5,) * 4, prob=prob, rule=(5, 6, 8, 8)).population == population


def test_random_density_is_near_prob() -> None:
    life = Conway(shape=(20,) * 4, prob=0.2, rule=(5, 6, 8, 8), seed=3)
    assert life.population / life.world.size == pytest.approx(0.2, abs=0.01)


def test_given_world_is_copied_and_binarised() -> None:
    start = np.array([[0, 2, 0], [0, -1, 0], [0, 7, 0], [0, 0, 0]])
    life = Conway(world=start)
    assert life.shape == (4, 3)
    assert life.world.dtype == np.uint8
    assert life.world.tolist() == [[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, 0]]
    life.step()
    assert start[0, 1] == 2


def test_history_and_generation() -> None:
    life = Conway(world=place(["###"], (5, 5), corner=(2, 1)))
    life.step()
    life.step()
    assert life.generation == 2
    assert len(life.history) == 3
    assert life.history[-1] is life.world
    np.testing.assert_array_equal(life.history[0], life.history[2])
    assert not np.array_equal(life.history[0], life.history[1])


def test_history_can_be_switched_off() -> None:
    life = Conway(shape=(8, 8), seed=1, keep_history=False)
    life.run(5)
    assert life.generation == 5
    assert len(life.history) == 1
    assert life.history[0] is life.world


def test_run_stops_when_the_world_dies() -> None:
    lonely = np.zeros((5, 5), dtype=np.uint8)
    lonely[2, 2] = 1
    life = Conway(world=lonely)
    assert life.run(50) == 1
    assert life.population == 0


def test_run_stops_at_a_still_life() -> None:
    life = Conway(world=place(["##", "##"], (6, 6)))
    assert life.run(50) == 1
    assert life.population == 4


def test_run_goes_the_distance_for_an_oscillator() -> None:
    life = Conway(world=place(["###"], (5, 5), corner=(2, 1)))
    assert life.run(11) == 11
    assert life.generation == 11


def test_run_matches_repeated_steps_in_4d() -> None:
    rule = Rule.from_ranges(8, 14, 9, 12)
    start = random_world((6, 6, 6, 6), 0.3, seed=5)
    life = Conway(world=start, rule=rule)
    ran = life.run(4)
    expected = start
    for _ in range(ran):
        expected = step(expected, rule)
    np.testing.assert_array_equal(life.world, expected)


@pytest.mark.parametrize("shape", [(2, 5), (5, 5, 1), ()])
def test_axes_shorter_than_three_are_rejected(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="at least 3"):
        Conway(world=np.zeros(shape))


@pytest.mark.parametrize("prob", [-0.1, 1.5])
def test_prob_outside_unit_interval_is_rejected(prob: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        Conway(prob=prob)


def test_rule_must_fit_the_dimension() -> None:
    with pytest.raises(ValueError, match="only 8 neighbours"):
        Conway(shape=(5, 5), rule=(5, 6, 9, 9))


def test_unique_name_and_repr() -> None:
    life = Conway(shape=(5, 6, 7), prob=0.25, rule=(10, 12, 5, 5), seed=0)
    assert life.unique_name() == "world_n5x6x7_d3_p25_B5_S10-12"
    assert repr(life).startswith("Conway(shape=(5, 6, 7), rule='B5/S10-12', generation=0")


def test_evolve_yields_the_start_and_every_generation() -> None:
    life = Conway(world=place(["##", "##"], (6, 6)), keep_history=False)
    worlds = list(life.evolve(3))
    assert len(worlds) == 4
    assert life.generation == 3
    assert worlds[-1] is life.world
    for world in worlds:
        np.testing.assert_array_equal(world, worlds[0])
