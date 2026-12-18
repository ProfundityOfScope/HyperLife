#!/usr/bin/env python3
"""Sweep a grid of 4D rules and plot how each one's world behaves.

Every rule runs from the same random 20^4 world. Rules whose world dies or
freezes before the end of the run are left blank in the plots.
"""

import sys
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from tqdm import trange

from hyperlife import Conway


def get_compression_ratio(a):
    uncompressed = BytesIO()
    compressed = BytesIO()
    np.savez_compressed(compressed, a)
    np.savez(uncompressed, a)

    return sys.getsizeof(uncompressed) / sys.getsizeof(compressed)


if __name__ == "__main__":
    maxrun = 50

    survive_arr = np.arange(4, 15)
    fertile_arr = np.arange(5, 10)
    shape_for = len(survive_arr), len(fertile_arr)

    rs = np.random.randint(0, 1000)

    for sgap in range(1, 3):
        run_length = np.zeros(shape_for)
        run_entr = np.zeros(shape_for)
        run_ends = np.zeros(shape_for)
        run_mean = np.zeros(shape_for)
        run_std = np.zeros(shape_for)

        for i in range(len(survive_arr)):
            surv = int(survive_arr[i])
            for j in trange(len(fertile_arr)):
                fert = int(fertile_arr[j])

                test_rule = surv, surv + sgap, fert, fert
                c = Conway((20,) * 4, 0.2, test_rule, seed=rs)

                run_length[i][j] = c.run(maxrun)
                worlds = c.history

                count = np.array([np.sum(w) for w in worlds])
                se = [get_compression_ratio(w) for w in worlds]

                run_entr[i][j] = se[-1] / se[0]
                run_ends[i][j] = count[-1] / count[0]
                run_mean[i][j] = np.mean(count) / count[0]
                run_std[i][j] = np.std(count) / count[0]

        ims = [run_entr, run_mean, run_ends, run_std]
        name = ["compressability", "mean factor", "end factor", "variance"]
        dies_early = run_length != maxrun

        fig = plt.figure(figsize=(8, 8))
        for i in range(4):
            ee = [
                min(fertile_arr) - 0.5,
                max(fertile_arr) + 0.5,
                min(survive_arr) - 0.5,
                max(survive_arr) + 0.5,
            ]
            im = ims[i]
            im[dies_early] = np.nan

            plt.subplot2grid((2, 2), (i // 2, i % 2))
            plt.imshow(im, origin="lower", extent=ee, norm=LogNorm())
            plt.title(f"{name[i]} (sg={sgap})")
            plt.xlabel("fertile")
            plt.xticks(np.arange(np.min(fertile_arr), np.max(fertile_arr) + 1))
            plt.ylabel("survive")
            plt.yticks(np.arange(np.min(survive_arr), np.max(survive_arr) + 1))
            plt.colorbar()
        break

    plt.show()
