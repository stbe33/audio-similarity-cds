#!/usr/bin/env python3
"""Plot artist-excluded precision with artist-cluster bootstrap intervals."""

import argparse
import json
from pathlib import Path
import numpy as np


def plot(report, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["song", "max", "chamfer", "random"]
    labels = ["Song\ncosine", "Segment\nmax", "Segment\nchamfer", "Random"]
    colors = ["#2864a0", "#cf7928", "#328564", "#93999c"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    for ax, category in zip(axes, ["genre", "instrument", "mood/theme", "all"]):
        data = report["results"]["different_artist"]["summary"][category]
        means = np.array([data[m]["precision"]["mean"] for m in methods])
        ci = np.array([data[m]["precision"]["artist_cluster_ci95"] for m in methods])
        errors = np.maximum(0, np.stack([means - ci[:, 0], ci[:, 1] - means]))
        ax.bar(range(4), means, color=colors, yerr=errors, capsize=4, width=0.68)
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_title(category.replace("all", "All tags"))
        ax.set_ylim(0, max(ci[:, 1]) * 1.18)
        ax.set_ylabel("Precision@10")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle(
        f"{report['n_tracks']:,} tracks · same-artist candidates excluded · 95% artist-cluster intervals",
        fontsize=12,
    )
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    plot(json.loads(Path(a.report).read_text()), a.out)
