#!/usr/bin/env python3
"""Run a random world and write it out as an mp4.

Example
-------
    python scripts/gameoflife_3d.py -N 12 -D 3 -R 4 5 5 5
"""

import argparse

import matplotlib

matplotlib.use("Agg")

from hyperlife import Conway
from hyperlife.lifeplotter import write_history


def main() -> None:
    """Parse the command line, run the world and save the video."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-N", "--Nsize", help="Size of one dim", type=int, default=5)
    parser.add_argument("-D", "--dim", help="Dimensionality", type=int, default=3)
    parser.add_argument("-P", "--prob", help="Fill probability", type=float, default=0.2)
    parser.add_argument(
        "-R",
        "--rule",
        help="Rule as survive_low survive_high birth_low birth_high",
        nargs=4,
        type=int,
        default=(4, 5, 5, 5),
    )
    parser.add_argument("-G", "--generations", help="Most generations to run", type=int, default=50)
    parser.add_argument("-S", "--seed", help="Random seed", type=int, default=69)
    args = parser.parse_args()

    life = Conway(shape=(args.Nsize,) * args.dim, prob=args.prob, rule=args.rule, seed=args.seed)
    ran = life.run(args.generations)
    print(f"Ran {ran} generations: {life!r}")

    write_name = life.unique_name() + ".mp4"
    print("Writing:", write_name)
    write_history(life.history, write_name)


if __name__ == "__main__":
    main()
