"""Survey many rules and keep one line of results per rule.

Rules are drawn at random from the birth and survival counts given, each
is put through every test in `hyperlife.survey`, and its report is added to
a JSON-lines file as soon as it is done. Stop the run whenever you like:
started again with the same arguments, it skips the rules already in the
file and carries on. By default it uses one process at low priority, so it
can be left running in the background.

Examples
--------
    python scripts/survey.py --dim 3 --births 5 6 --survivals 2-9 --rules 200 -o survey3d.jsonl
    python scripts/survey.py --dim 4 --births 8 9 10 --survivals 3-16 -o survey4d.jsonl --workers 4
    python scripts/survey.py --show survey4d.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

from hyperlife.rules import Rule
from hyperlife.survey import RuleReport, sample_rules, survey_rule


def counts(texts: list[str]) -> list[int]:
    """Read counts given as numbers and ranges, such as ``5 6`` or ``2-9``."""
    found: list[int] = []
    for text in texts:
        low, _, high = text.partition("-")
        found.extend(range(int(low), int(high or low) + 1))
    return found


def survey_one(job: tuple[str, int, int, int]) -> RuleReport:
    """Survey one rule; a function of one argument so that a pool can map it."""
    rule, ndim, seeds, seed = job
    return survey_rule(Rule.parse(rule), ndim, seeds=seeds, seed=seed)


def load(path: Path) -> list[RuleReport]:
    """Read the reports already in a results file."""
    if not path.exists():
        return []
    with path.open() as lines:
        return [RuleReport.from_json(json.loads(line)) for line in lines if line.strip()]


def describe(report: RuleReport) -> str:
    """Summarise a report in one line."""
    gliders = ", ".join(
        f"{find.cells} cells p{find.period} x{find.count}" for find in report.gliders[:4]
    )
    grew = max((report.growing(kind) for kind in report.seeds), default=0.0)
    return (
        f"{report.rule:<22} {'calm' if report.calm else 'wild':<5} "
        f"clumps {report.clumps}  soups {report.soups}  "
        f"seeds growing up to {grew:.0%}  gliders: {gliders or 'none'}"
    )


def show(path: Path) -> None:
    """Print the rules in a results file, those with gliders and calm first."""
    reports = load(path)
    reports.sort(key=lambda report: (not report.gliders, not report.calm, -len(report.gliders)))
    for report in reports:
        print(describe(report))
    with_gliders = sum(bool(report.gliders) for report in reports)
    both = sum(bool(report.gliders) and report.calm for report in reports)
    print(f"{len(reports)} rules, {with_gliders} with gliders, {both} of those calm")


def main() -> None:
    """Parse the command line, then run or show a survey."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", type=Path, help="print a results file and exit")
    parser.add_argument("-d", "--dim", type=int, default=3, help="dimension of the worlds")
    parser.add_argument("--births", nargs="+", default=["5", "6"], help="birth counts to draw from")
    parser.add_argument(
        "--survivals", nargs="+", default=["2-9"], help="survival counts to draw from"
    )
    parser.add_argument("--most-births", type=int, default=2, help="most birth counts in a rule")
    parser.add_argument("--most-survivals", type=int, default=4, help="most survival counts")
    parser.add_argument("--rules", type=int, default=100, help="number of rules to survey")
    parser.add_argument("--seeds", type=int, default=1000, help="small seeds of each kind per rule")
    parser.add_argument("--seed", type=int, default=0, help="seed for every random choice")
    parser.add_argument("-o", "--out", type=Path, default=Path("survey.jsonl"), help="results file")
    parser.add_argument("--workers", type=int, default=1, help="processes to use")
    parser.add_argument("--full-speed", action="store_true", help="do not lower the priority")
    args = parser.parse_args()

    if args.show:
        show(args.show)
        return
    if not args.full_speed and hasattr(os, "nice"):
        os.nice(19)

    rules = sample_rules(
        args.rules,
        counts(args.births),
        counts(args.survivals),
        args.most_births,
        args.most_survivals,
        args.seed,
    )
    done = {report.rule for report in load(args.out)}
    jobs = [(str(rule), args.dim, args.seeds, args.seed) for rule in rules if str(rule) not in done]
    print(f"{len(rules)} rules drawn, {len(rules) - len(jobs)} already in {args.out}")

    started = time.perf_counter()
    with Pool(args.workers) as pool, args.out.open("a") as out:
        for number, report in enumerate(pool.imap_unordered(survey_one, jobs), start=1):
            out.write(json.dumps(report.to_json()) + "\n")
            out.flush()
            minutes = (time.perf_counter() - started) / 60
            print(f"[{number}/{len(jobs)}, {minutes:.1f} min] {describe(report)}", flush=True)


if __name__ == "__main__":
    main()
