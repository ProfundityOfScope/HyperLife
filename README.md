# HyperLife

Life-like cellular automata in any number of dimensions. Rules follow the
principles of Conway's Game of Life: a cell is born or survives depending on
how many of its `3**ndim - 1` neighbours are alive, on a world that wraps
around at every edge.

## Install

```sh
pip install -e .            # the engine, needs only numpy
pip install -e ".[plot]"    # plus matplotlib views and mp4 output
pip install -e ".[dev]"     # plus pytest, ruff and mypy
```

## Use

```python
from hyperlife import Conway

life = Conway(shape=(20, 20, 20, 20), prob=0.2, rule=(5, 6, 8, 8), seed=1)
life.run(50)  # stops early if the world dies or freezes
life.population  # living cells now
life.history  # every generation, as arrays of 0s and 1s
```

A rule is a string such as `"B3/S23"`, or `"B6-8/S5,9-11"` once counts pass
9, or four numbers `(survive_low, survive_high, birth_low, birth_high)`.

## Layout

- `hyperlife/engine.py`: the vectorised engine, `Conway`, `step`, `count_neighbours`
- `hyperlife/rules.py`: `Rule` and its notations
- `hyperlife/lifeplotter.py`: 2D, 3D and 4D views and an mp4 writer
- `hyperlife/search.py`: glider search by running small seeds (random, mirror-symmetric or
  stacked) on empty boards
- `scripts/glidersearch.py`: run that search for a rule and list what it finds
- `hyperlife/metrics.py`: scores for a rule: how a random soup ends (`run_soup`) and whether
  a small clump in empty space ignites (`run_clump`)
- `scripts/scorerule.py`: print those scores for one rule
- `hyperlife/survey.py`: sample rules (`sample_rules`) and run every test on one (`survey_rule`):
  random, mirrored and stacked seeds, gliders that escape a growing mess, clumps and soups
- `scripts/survey.py`: survey many rules into a results file; it can be stopped and resumed,
  and by default runs as one low-priority process
- `scripts/render.py`: run a world and write it to an mp4 (`--help` for examples)
- `scripts/`: also a rule sweep and a coupled-channel experiment
- `cpp/`: an experimental C++ port of 2D Life

## Develop

```sh
ruff check . && ruff format --check . && mypy && pytest
```
