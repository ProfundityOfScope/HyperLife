from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import imageio
import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.typing import NDArray

from hyperlife import Conway, World
from hyperlife import lifeplotter as lp

SIDE = lp.FIGURE_INCHES * lp.FIGURE_DPI


@pytest.mark.parametrize("ndim", [2, 3, 4])
def test_render_frame_draws_each_dimension(ndim: int) -> None:
    life = Conway(shape=(4,) * ndim, prob=0.3, rule="B3/S23", seed=0)
    image = lp.render_frame(life.world, generation=3, title="test")
    assert image.shape == (SIDE, SIDE, 3)
    assert image.dtype == np.uint8
    assert image.any()
    assert plt.get_fignums() == []


def test_view_world_rejects_other_dimensions() -> None:
    with pytest.raises(ValueError, match="no view"):
        lp.view_world(np.zeros((3,) * 5, dtype=np.uint8))


def shadow_pixels(
    world: World, axis: int = -1, thickness: int | None = None
) -> NDArray[np.float64]:
    fig = lp.view_shadow(world, axis, thickness)
    pixels = np.asarray(fig.axes[0].images[0].get_array())
    plt.close(fig)
    return pixels


def test_shadow_colours_columns_by_their_first_living_cell() -> None:
    world = np.zeros((4, 5, 6), dtype=np.uint8)
    world[1, 2, 0] = 1
    world[3, 4, 5] = 1
    world[3, 4, 2] = 1
    pixels = shadow_pixels(world)
    cmap = matplotlib.colormaps[lp.COLORMAP]
    assert pixels.shape == (4, 5, 4)
    np.testing.assert_allclose(pixels[1, 2], cmap(1.0))
    np.testing.assert_allclose(pixels[3, 4], cmap(1.0 - 2 / 5))
    empty = np.ones((4, 5), dtype=bool)
    empty[1, 2] = empty[3, 4] = False
    np.testing.assert_array_equal(pixels[empty], np.broadcast_to([0, 0, 0, 1], (18, 4)))


def test_shadow_looks_along_the_chosen_axis_and_flattens_4d() -> None:
    assert shadow_pixels(np.ones((4, 5, 6), dtype=np.uint8), axis=0).shape == (5, 6, 4)
    assert shadow_pixels(np.ones((3, 4, 5, 6), dtype=np.uint8)).shape == (3, 4, 4)


def test_large_3d_worlds_are_drawn_as_shadows(monkeypatch: pytest.MonkeyPatch) -> None:
    world = np.ones((4, 4, 4), dtype=np.uint8)
    cubes = lp.view_world(world)
    monkeypatch.setattr(lp, "VOXEL_LIMIT", 10)
    shadow = lp.view_world(world)
    assert cubes.axes[0].name == "3d"
    assert shadow.axes[0].name == "rectilinear"
    plt.close("all")


def test_frames_spin_the_camera() -> None:
    worlds = [np.zeros((3, 3, 3), dtype=np.uint8)] * 3
    still = [view for *_, view, _ in lp._frames(worlds, "", (10.0, None), 0.0, None)]
    turning = [view for *_, view, _ in lp._frames(worlds, "", (10.0, 40.0), 2.0, None)]
    assert still == [(10.0, None)] * 3
    assert turning == [(10.0, 40.0), (10.0, 42.0), (10.0, 44.0)]
    assert [generation for _, generation, *_ in lp._frames(worlds, "", (None, None), 0, 5)] == [
        0,
        1,
        2,
    ]


@pytest.mark.parametrize("workers", [1, 2])
def test_write_history_writes_one_frame_per_world(tmp_path: Path, workers: int) -> None:
    life = Conway(shape=(6, 6, 6), prob=0.3, rule="B6/S3-6", seed=1, keep_history=False)
    target = tmp_path / "run.mp4"
    assert lp.write_history(life.evolve(3), target, title="t", spin=1.0, workers=workers) == 4
    assert life.generation == 3
    with imageio.get_reader(target) as reader:
        assert reader.count_frames() == 4  # type: ignore[attr-defined]


def test_shadow_of_a_slab_ignores_deeper_layers() -> None:
    world = np.zeros((4, 5, 6), dtype=np.uint8)
    world[1, 2, 1] = 1
    world[3, 4, 4] = 1
    pixels = shadow_pixels(world, thickness=3)
    np.testing.assert_allclose(pixels[1, 2], matplotlib.colormaps[lp.COLORMAP](0.5))
    np.testing.assert_array_equal(pixels[3, 4], [0, 0, 0, 1])
