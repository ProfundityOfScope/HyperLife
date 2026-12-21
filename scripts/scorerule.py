"""Score one rule: how its soups end at several fills, and whether a clump ignites.

Example
-------
    python scripts/scorerule.py B6/S3-6 --dim 3
"""

from __future__ import annotations

import argparse
from collections import Counter

from hyperlife.metrics import run_clump, run_soup


def main() -> None:
    """Parse the command line, run the soups and clumps, and print a table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rule", help="rule such as B3/S23 or B6/S3-6")
    parser.add_argument("-d", "--dim", type=int, default=3, help="dimension of the world")
    parser.add_argument("-n", "--size", type=int, default=24, help="side of the soup world")
    parser.add_argument("-g", "--generations", type=int, default=400, help="most generations")
    parser.add_argument("--seeds", type=int, default=4, help="soups per fill")
    parser.add_argument(
        "--fills", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5], help="soup fills"
    )
    parser.add_argument("--clump", type=int, default=6, help="side of the clump box")
    parser.add_argument("--clumps", type=int, default=24, help="number of clumps to try")
    args = parser.parse_args()

    shape = (args.size,) * args.dim
    print(f"{args.rule} in {args.dim}D, soups on {args.size}^{args.dim}")
    print(f"{'fill':>5}  {'seed':>4}  {'fate':<9}  {'period':>6}  {'settled':>7}  "
          f"{'density':>7}  {'volatility':>10}")  # fmt: skip
    for fill in args.fills:
        for seed in range(args.seeds):
            run = run_soup(args.rule, shape, fill, seed, args.generations)
            print(f"{fill:5.2f}  {seed:4d}  {run.fate.value:<9}  {run.period:6d}  "
                  f"{run.settled_at:7d}  {run.density:7.4f}  {run.volatility():10.2f}")  # fmt: skip

    clump_fills = (0.2, 0.35, 0.5)
    outcomes = Counter(
        run_clump(args.rule, args.dim, args.clump, clump_fills[i % 3], seed=i).outcome.value
        for i in range(args.clumps)
    )
    tally = ", ".join(f"{count} {name}" for name, count in outcomes.most_common())
    print(f"clumps of side {args.clump} in empty space: {tally}")


if __name__ == "__main__":
    main()
