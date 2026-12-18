"""Matplotlib views of 2D, 3D and 4D worlds, and an mp4 writer.

Plotting needs the optional dependencies: ``pip install hyperlife[plot]``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import imageio
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from numpy.typing import NDArray

from hyperlife.engine import World

__all__ = ["figure_to_image", "view_2d", "view_3d", "view_4d", "view_world", "write_history"]

View = tuple[float | None, float | None]
"""Elevation and azimuth of a 3D camera, in degrees; ``None`` keeps the default."""

FIGURE_DPI = 120
FIGURE_SIZE = (16, 9 + 2 / 30)
"""Inches; 1920 x 1088 pixels, both multiples of 16 as h264 encoders want."""


def view_2d(world: World) -> Figure:
    """Draw a 2D world as an image, living cells in white."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, layout="tight")
    ax.imshow(world, cmap="Greys_r", interpolation="nearest")
    ax.axis("off")
    return fig


def view_3d(world: World, view: View = (None, None)) -> Figure:
    """Draw a 3D world with one cube per living cell."""
    fig = plt.figure(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, layout="tight")
    ax = fig.add_subplot(projection="3d")
    ax.voxels(world.astype(bool), facecolors="w", edgecolors="k")
    ax.axis("off")
    ax.view_init(*view)
    return fig


def view_4d(world: World, view: View = (None, None)) -> Figure:
    """Draw a 4D world as its 3D shadow along the first axis.

    Each column along the first axis collapses to one cube, drawn if any cell
    in the column is alive and coloured by the position of the first living
    cell in it.
    """
    alive = world.astype(bool)
    depth = np.argmax(alive, axis=0)
    colors = matplotlib.colormaps["viridis"](Normalize(vmin=0, vmax=len(world))(depth))

    fig = plt.figure(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, layout="tight")
    ax = fig.add_subplot(projection="3d")
    ax.voxels(alive.any(axis=0), facecolors=colors)
    ax.view_init(*view)
    return fig


def view_world(world: World, view: View = (None, None)) -> Figure:
    """Draw a 2D, 3D or 4D world with the view that suits its dimension.

    Parameters
    ----------
    world
        The world to draw.
    view
        Camera elevation and azimuth for the 3D and 4D views.

    Returns
    -------
    Figure
        The figure, for the caller to show, save or close.
    """
    if world.ndim == 2:
        return view_2d(world)
    if world.ndim == 3:
        return view_3d(world, view)
    if world.ndim == 4:
        return view_4d(world, view)
    raise ValueError(f"no view for a {world.ndim}D world; only 2D, 3D and 4D can be drawn")


def figure_to_image(fig: Figure) -> NDArray[np.uint8]:
    """Render a figure to an RGB image array and close it."""
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()  # type: ignore[attr-defined]
    plt.close(fig)
    return image


def write_history(
    history: Iterable[World],
    savename: str | Path,
    fps: int = 5,
    draw: Callable[[World], Figure] = view_world,
) -> None:
    """Write a sequence of worlds to an mp4 file, one frame per generation.

    Parameters
    ----------
    history
        The worlds to draw, in order, such as ``Conway.history``.
    savename
        Path of the video to write.
    fps
        Frames per second.
    draw
        Function that turns one world into a figure.
    """
    with imageio.get_writer(savename, fps=fps, quality=9, codec="h264") as writer:
        for world in history:
            writer.append_data(figure_to_image(draw(world)))  # type: ignore[attr-defined]
