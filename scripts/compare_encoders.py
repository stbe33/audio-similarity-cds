#!/usr/bin/env python3
"""Paired song-cosine difference between two compare_retrieval.py reports."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from compare_retrieval import bootstrap


def compare(baseline, other, metadata):
    with open(metadata) as f:
        artists = {
            Path(row[3]).stem: row[1]
            for row in list(csv.reader(f, delimiter="\t"))[1:]
            if len(row) >= 5
        }
    deltas = {}
    for mode, a in baseline["results"].items():
        b = other["results"][mode]
        deltas[mode] = {}
        for g, keys in a["query_ids"].items():
            if keys != b["query_ids"][g]:
                raise ValueError(f"reports have different {g} queries")
            deltas[mode][g] = {
                s: bootstrap(
                    np.array(b["per_query_scores"][g]["song"][s])
                    - np.array(a["per_query_scores"][g]["song"][s]),
                    groups=[artists[key] for key in keys],
                )
                for s in ("precision", "jaccard", "ndcg")
            }
    return deltas


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline")
    p.add_argument("other")
    p.add_argument("--metadata", default="data/metadata/autotagging.tsv")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    deltas = compare(
        json.loads(Path(a.baseline).read_text()),
        json.loads(Path(a.other).read_text()),
        a.metadata,
    )
    Path(a.out).write_text(json.dumps(deltas, indent=2) + "\n")
    for mode, result in deltas.items():
        print(mode)
        for g, d in result.items():
            if d["precision"]:
                print(g, round(d["precision"]["mean"], 4), d["precision"]["artist_cluster_ci95"])
