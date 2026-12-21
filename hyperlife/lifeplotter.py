"""Matplotlib views of 2D, 3D and 4D worlds, and an mp4 writer.

Plotting needs the optional dependencies: ``pip install hyperlife[plot]``.

Every view returns a square figure on a black background. Small 3D worlds are
drawn as cubes; large ones, where cubes are too slow and too crowded to read,
are drawn as a *shadow*: a picture looking down one axis in which each pixel
is coloured by the position of the first living cell along it.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Iterable, Iterator
from itertools import count
from pathlib import Path

import imageio
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from hyperlife.engine import World

__all__ = [
    "figure_to_image",
    "render_frame",
    "view_2d",
    "view_3d",
    "view_4d",
    "view_shadow",
    "view_world",
    "write_history",
]

View = tuple[float | None, float | None]
"""Elevation and azimuth of a 3D camera, in degrees; ``None`` keeps the default."""

FIGURE_INCHES = 8
FIGURE_DPI = 100
"""Together 800 x 800 pixels, a multiple of 16 as h264 encoders want."""

VOXEL_LIMIT = 32**3
"""Largest 3D world, in cells, that `view_world` draws as cubes."""

_FrameArgs = tuple[World, int, str, View, int | None]
"""The arguments of `render_frame`, packed for a worker process."""

COLORMAP = "viridis"
BACKGROUND = "black"


def _new_figure() -> Figure:
    """Start a square figure with the shared background."""
    return plt.figure(figsize=(FIGURE_INCHES, FIGURE_INCHES), dpi=FIGURE_DPI, facecolor=BACKGROUND)


def _draw_image(image: NDArray[np.float64]) -> Figure:
    """Fill a figure with an RGBA image, one square pixel per cell."""
    fig = _new_figure()
    ax = fig.add_axes((0.04, 0.02, 0.92, 0.88), facecolor=BACKGROUND)
    ax.imshow(image, interpolation="nearest")
    ax.axis("off")
    return fig


def _draw_voxels(filled: NDArray[np.bool_], colors: NDArray[np.float64], view: View) -> Figure:
    """Fill a figure with cubes in a box the size of the world."""
    fig = _new_figure()
    ax = fig.add_subplot(projection="3d", facecolor=BACKGROUND)
    ax.voxels(filled, facecolors=colors, edgecolors=(0, 0, 0, 0.6), linewidth=0.3)
    ax.set(xlim=(0, filled.shape[0]), ylim=(0, filled.shape[1]), zlim=(0, filled.shape[2]))
    ax.set_box_aspect(filled.shape)
    ax.axis("off")
    ax.view_init(*view)
    fig.subplots_adjust(0, 0, 1, 1)
    return fig


def view_2d(world: World) -> Figure:
    """Draw a 2D world as an image, living cells in white."""
    alive = world.astype(bool)
    return _draw_image(np.stack([alive, alive, alive, np.ones_like(alive)], axis=-1).astype(float))


def view_shadow(world: World, axis: int = -1, thickness: int | None = None) -> Figure:
    """Draw a world of three or more dimensions as a picture down one axis.

    Each pixel stands for a column of cells along ``axis``. It is black if
    the column is empty and otherwise coloured by how far along the column
    the first living cell sits, so nearer structure hides what is behind it.
    Drawing takes one pass over the world, which keeps it fast at any size.
    Worlds of more than three dimensions are first flattened onto their first
    two axes and ``axis``.

    Parameters
    ----------
    world
        The world to draw.
    axis
        The axis to look along.
    thickness
        Draw only the first ``thickness`` layers along ``axis``. A deep world
        seen whole has a living cell in nearly every column, so its shadow is
        a wash of colour; a slab a dozen or so layers thick shows the
        individual objects. ``None`` draws the whole depth.
    """
    cells = np.moveaxis(world.astype(bool), axis, -1)[..., :thickness]
    alive: NDArray[np.bool_] = np.asarray(cells.any(axis=tuple(range(2, cells.ndim - 1))))
    depth = np.argmax(alive, axis=-1) / max(alive.shape[-1] - 1, 1)
    image = matplotlib.colormaps[COLORMAP](1.0 - depth)
    image[~alive.any(axis=-1)] = (0.0, 0.0, 0.0, 1.0)
    return _draw_image(image)


def view_3d(world: World, view: View = (None, None)) -> Figure:
    """Draw a 3D world with one cube per living cell, coloured by height."""
    alive = world.astype(bool)
    height = np.broadcast_to(np.linspace(0.0, 1.0, alive.shape[2]), alive.shape)
    return _draw_voxels(alive, matplotlib.colormaps[COLORMAP](height), view)


def view_4d(world: World, view: View = (None, None)) -> Figure:
    """Draw a 4D world as its 3D shadow along the first axis.

    Each column along the first axis collapses to one cube, drawn if any cell
    in the column is alive and coloured by the position of the first living
    cell in it.
    """
    alive = world.astype(bool)
    depth = np.argmax(alive, axis=0) / max(alive.shape[0] - 1, 1)
    filled: NDArray[np.bool_] = np.asarray(alive.any(axis=0))
    return _draw_voxels(filled, matplotlib.colormaps[COLORMAP](depth), view)


def view_world(world: World, view: View = (None, None), thickness: int | None = None) -> Figure:
    """Draw a 2D, 3D or 4D world with the view that suits its dimension.

    Parameters
    ----------
    world
        The world to draw. A 3D world of more than `VOXEL_LIMIT` cells is
        drawn as a shadow instead of as cubes.
    view
        Camera elevation and azimuth for the views made of cubes.
    thickness
        Number of layers to include when a 3D world is drawn as a shadow;
        see `view_shadow`.

    Returns
    -------
    Figure
        The figure, for the caller to show, save or close.
    """
    if world.ndim == 2:
        return view_2d(world)
    if world.ndim == 3:
        if world.size <= VOXEL_LIMIT:
            return view_3d(world, view)
        return view_shadow(world, thickness=thickness)
    if world.ndim == 4:
        return view_4d(world, view)
    raise ValueError(f"no view for a {world.ndim}D world; only 2D, 3D and 4D can be drawn")


def figure_to_image(fig: Figure) -> NDArray[np.uint8]:
    """Render a figure to an RGB image array and close it."""
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()  # type: ignore[attr-defined, unused-ignore]
    plt.close(fig)
    return image


def render_frame(
    world: World,
    generation: int = 0,
    title: str = "",
    view: View = (None, None),
    thickness: int | None = None,
) -> NDArray[np.uint8]:
    """Draw one captioned video frame of a world.

    Parameters
    ----------
    world
        The world to draw.
    generation
        The generation number to print in the caption.
    title
        A heading printed above the caption, such as the rule.
    view
        Camera elevation and azimuth for the views made of cubes.
    thickness
        Number of layers to include when a 3D world is drawn as a shadow.
        The caption's population always counts the whole world.

    Returns
    -------
    NDArray[np.uint8]
        The frame as an RGB image.
    """
    fig = view_world(world, view, thickness)
    population = int(np.count_nonzero(world))
    caption = f"generation {generation:4d}   population {population:,}"
    fig.text(0.03, 0.955, title, color="white", fontsize=15)
    fig.text(0.03, 0.92, caption, color="0.75", fontsize=12, family="monospace")
    return figure_to_image(fig)


def _frames(
    history: Iterable[World], title: str, view: View, spin: float, thickness: int | None
) -> Iterator[_FrameArgs]:
    """Pair each world with the arguments `render_frame` needs for it."""
    elevation, azimuth = view
    for generation, world in zip(count(), history):
        turned = (30.0 if azimuth is None else azimuth) + spin * generation
        yield world, generation, title, (elevation, turned if spin else azimuth), thickness


def write_history(
    history: Iterable[World],
    savename: str | Path,
    fps: int = 15,
    title: str = "",
    view: View = (None, None),
    spin: float = 0.0,
    thickness: int | None = None,
    workers: int = 1,
) -> int:
    """Write a sequence of worlds to an mp4 file, one frame per generation.

    The worlds are consumed one at a time, so ``history`` can be a generator
    such as ``Conway.evolve(...)`` and a long run of a large world never has
    to be held in memory.

    Parameters
    ----------
    history
        The worlds to draw, in order.
    savename
        Path of the video to write.
    fps
        Frames per second.
    title
        A heading printed on every frame.
    view
        Starting camera elevation and azimuth for the views made of cubes.
    spin
        Degrees the camera turns about the vertical axis each generation.
    thickness
        Number of layers to include when a 3D world is drawn as a shadow.
    workers
        Number of processes drawing frames. Drawing, not simulating, is what
        takes the time, so more workers help up to the number of cores.

    Returns
    -------
    int
        The number of frames written.
    """
    frames = _frames(history, title, view, spin, thickness)
    written = 0
    with imageio.get_writer(savename, fps=fps, quality=8, codec="h264") as writer:
        if workers > 1:
            with multiprocessing.Pool(workers) as pool:
                for image in pool.imap(_render_packed, frames):
                    writer.append_data(image)  # type: ignore[attr-defined, unused-ignore]
                    written += 1
        else:
            for image in map(_render_packed, frames):
                writer.append_data(image)  # type: ignore[attr-defined, unused-ignore]
                written += 1
    return written


def _render_packed(args: _FrameArgs) -> NDArray[np.uint8]:
    """Call `render_frame` with arguments packed for ``Pool.imap``."""
    return render_frame(*args)
