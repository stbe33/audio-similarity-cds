#!/usr/bin/env python3
"""Render retrieval comparisons with artist-cluster uncertainty intervals."""

import argparse
import json
from pathlib import Path


def render(report):
    lines = [
        f"# Tagged retrieval comparison — {report['n_tracks']} tracks",
        "",
        f"Checkpoint: `{report['checkpoint']}` at `{report['revision']}`. k={report['k']}; segment reranking pool={report['candidate_pool']}.",
        "",
        "Precision means the fraction of top-10 candidates sharing at least one tag. Intervals below are 95% artist-cluster bootstrap intervals; paired deltas compare each method with song cosine on the same queries.",
        "",
    ]
    for mode, result in report["results"].items():
        lines.extend(
            [
                f"## {mode.replace('_',' ')}",
                "",
                "| Category | Queries | Method | Precision@10 [95% CI] | Δ vs song [95% CI] | Jaccard@10 | nDCG@10 |",
                "|---|---:|---|---|---|---:|---:|",
            ]
        )
        for category, methods in result["summary"].items():
            for method, metrics in methods.items():
                p = metrics["precision"]
                low, high = p["artist_cluster_ci95"]
                delta = "—"
                if method != "song":
                    d = result["paired_delta_vs_song"][category][method]["precision"]
                    dl, dh = d["artist_cluster_ci95"]
                    delta = f"{d['mean']:+.3f} [{dl:+.3f}, {dh:+.3f}]"
                lines.append(
                    f"| {category} | {result['query_counts'][category]} | {method} | {p['mean']:.3f} [{low:.3f}, {high:.3f}] | {delta} | {metrics['jaccard']['mean']:.3f} | {metrics['ndcg']['mean']:.3f} |"
                )
        lines.append("")
    lines.extend(
        [
            "## Interpretation limits",
            "",
            report["limitations"],
            "",
            "The fixed sample is balanced across primary genre-tag strata from two selected archive shards. It contains full tracks, not fixed-length excerpts. Results are descriptive; multiple method/category comparisons are exploratory. Genre/mood/instrument tags are incomplete and coarse. Human listening ratings are still required.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).write_text(render(json.loads(Path(a.report).read_text())))
