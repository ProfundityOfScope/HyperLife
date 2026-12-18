#!/usr/bin/env python3
"""Look for gliders by running small random seeds on empty boards.

Examples
--------
Conway's Life, where the search should find the glider::

    python scripts/glidersearch.py --dim 2 --rule B3/S23 --size 3

Carter Bays' 3D rule 5766, saving what it finds::

    python scripts/glidersearch.py --dim 3 --rule B6/S5-7 --seeds 20000 --save found.npz
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from hyperlife import Rule
from hyperlife.search import Outcome, distinct_patterns, random_seeds, search_seeds, tally


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-d", "--dim", type=int, default=3, help="dimension")
    parser.add_argument("-r", "--rule", default="B6/S5-7", help="rule, such as B6/S5-7")
    parser.add_argument("-n", "--seeds", type=int, default=10_000, help="number of seeds")
    parser.add_argument("-k", "--size", type=int, default=4, help="side of the seed box")
    parser.add_argument("-p", "--density", type=float, default=0.4, help="seed fill fraction")
    parser.add_argument("-g", "--generations", type=int, default=150, help="most generations")
    parser.add_argument("-b", "--board", type=int, default=None, help="board side; default auto")
    parser.add_argument("-s", "--seed", type=int, default=None, help="random seed")
    parser.add_argument("--batch", type=int, default=2000, help="seeds stepped together")
    parser.add_argument("--save", default=None, help="write distinct gliders to this .npz file")
    return parser.parse_args()


def main() -> None:
    """Run the search and print what it found."""
    args = parse_args()
    rule = Rule.parse(args.rule)
    seeds = random_seeds(args.seeds, args.size, args.dim, args.density, args.seed)

    start = time.perf_counter()
    results = []
    for first in range(0, len(seeds), args.batch):
        batch = seeds[first : first + args.batch]
        results += search_seeds(batch, rule, args.generations, args.board)
    elapsed = time.perf_counter() - start

    print(f"{args.dim}D {rule}: {len(seeds):,} seeds of side {args.size} in {elapsed:.1f} s")
    for outcome, count in tally(results).most_common():
        print(f"  {outcome.value:<11} {count:>8,}  {100 * count / len(seeds):5.1f}%")

    gliders = distinct_patterns(results, rule)
    print(f"{len(gliders)} distinct gliders")
    for result, count in gliders:
        assert result.pattern is not None
        print(
            f"  found {count:,} times: {int(result.pattern.sum())} cells in a "
            f"{'x'.join(map(str, result.pattern.shape))} box, period {result.period}, "
            f"moves {result.displacement} per period"
        )
    for outcome in (Outcome.OSCILLATOR, Outcome.STILL):
        print(f"{len(distinct_patterns(results, rule, outcome))} distinct {outcome.value}s")

    if args.save and gliders:
        arrays = {f"glider_{number}": result.pattern for number, (result, _) in enumerate(gliders)}
        np.savez_compressed(args.save, **arrays)  # type: ignore[arg-type]
        print(f"Saved {len(gliders)} gliders to {args.save}")


if __name__ == "__main__":
    main()
