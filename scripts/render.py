#!/usr/bin/env python3
"""Run a random world and write it out as an mp4.

Examples
--------
A 3D rule drawn as cubes, with the camera turning::

    python scripts/render.py --size 24 --dim 3 --rule B6/S3-6 --spin 0.6

A large 3D world, drawn as the shadow of a slab 12 layers thick::

    python scripts/render.py --size 256 --dim 3 --rule B6/S3-6 -g 400 --slab 12

A 4D world::

    python scripts/render.py --size 16 --dim 4 --rule B8/S5-6 --prob 0.2
"""

from __future__ import annotations

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")

from hyperlife import Conway
from hyperlife.lifeplotter import write_history


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-n", "--size", type=int, default=24, help="cells along each axis")
    parser.add_argument("-d", "--dim", type=int, default=3, choices=(2, 3, 4), help="dimension")
    parser.add_argument("-p", "--prob", type=float, default=0.15, help="starting fill fraction")
    parser.add_argument("-r", "--rule", default="B6/S3-6", help="rule, such as B6/S3-6")
    parser.add_argument("-g", "--generations", type=int, default=200, help="generations to run")
    parser.add_argument("-s", "--seed", type=int, default=None, help="random seed")
    parser.add_argument("--fps", type=int, default=15, help="frames per second")
    parser.add_argument("--spin", type=float, default=0.0, help="camera degrees per generation")
    parser.add_argument(
        "--slab", type=int, default=None, help="layers drawn of a large 3D world; default all"
    )
    parser.add_argument("-o", "--output", default=None, help="video path; default from settings")
    parser.add_argument(
        "-w", "--workers", type=int, default=os.cpu_count() or 1, help="drawing processes"
    )
    return parser.parse_args()


def main() -> None:
    """Run the world and save the video."""
    args = parse_args()
    life = Conway(
        shape=(args.size,) * args.dim,
        prob=args.prob,
        rule=args.rule,
        seed=args.seed,
        keep_history=False,
    )
    output = args.output or life.unique_name() + ".mp4"
    title = f"{life.ndim}D Life  {life.rule}   {args.size}^{life.ndim} torus"

    start = time.perf_counter()
    frames = write_history(
        life.evolve(args.generations),
        output,
        fps=args.fps,
        title=title,
        spin=args.spin,
        thickness=args.slab,
        workers=args.workers,
    )
    print(f"Wrote {frames} frames to {output} in {time.perf_counter() - start:.0f} s")
    print(life)


if __name__ == "__main__":
    main()
