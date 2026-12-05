#!/usr/bin/env python3
"""Paired retrieval comparison with query-bootstrap intervals and artist exclusion."""

import argparse
import json
import platform
import hashlib
from dataclasses import asdict
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np
from audio_similarity.aggregate import l2_normalize
from audio_similarity.config import Config
from audio_similarity.data.metadata import load_autotagging_tsv
from audio_similarity.evaluate.metrics import filter_category, jaccard, ndcg_at_k
from audio_similarity.index.store import load_index
from audio_similarity.segments import load_segments


def bootstrap(values, seed=42, trials=2000, groups=None):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return None
    rng = np.random.default_rng(seed)
    means = np.array(
        [rng.choice(x, len(x), replace=True).mean() for _ in range(trials)]
    )
    result = {
        "mean": float(x.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }
    if groups is not None:
        labels = sorted(set(groups))
        totals = np.array([x[np.array(groups) == label].sum() for label in labels])
        counts = np.array([sum(group == label for group in groups) for label in labels])
        samples = rng.integers(0, len(labels), size=(trials, len(labels)))
        clustered = totals[samples].sum(axis=1) / counts[samples].sum(axis=1)
        result["artist_cluster_ci95"] = np.quantile(clustered, [0.025, 0.975]).tolist()
    return result


def compare(cfg, k=10, pool=50):
    ids, v = load_index(cfg.paths.index_path)
    tracks = load_autotagging_tsv(Path(cfg.paths.metadata_dir) / "autotagging.tsv")
    v = l2_normalize(v)
    sim = v @ v.T
    seg = [
        l2_normalize(load_segments(cfg.paths.embeddings_dir, cfg.model.name, key))
        for key in ids
    ]
    artists = {}
    import csv

    with open(Path(cfg.paths.metadata_dir) / "autotagging.tsv") as f:
        for row in list(csv.reader(f, delimiter="\t"))[1:]:
            if len(row) >= 5:
                artists[Path(row[3]).stem] = row[1]
    rng = np.random.default_rng(42)
    tag_groups = {
        g: [
            (
                set(tracks[x].tags)
                if g == "all"
                else filter_category(set(tracks[x].tags), g)
            )
            for x in ids
        ]
        for g in ("genre", "instrument", "mood/theme", "all")
    }
    query_artists = {
        g: [artists[key] for key, tags in zip(ids, sets) if tags]
        for g, sets in tag_groups.items()
    }
    outputs = {}
    for exclude_artist in (False, True):
        scores = {
            g: {
                m: {s: [] for s in ("precision", "jaccard", "ndcg")}
                for m in ("song", "max", "chamfer", "random")
            }
            for g in ("genre", "instrument", "mood/theme", "all")
        }
        rankings = {}
        for i, key in enumerate(ids):
            candidates = np.array(
                [
                    j
                    for j in range(len(ids))
                    if j != i
                    and (not exclude_artist or artists.get(key) != artists.get(ids[j]))
                ]
            )
            order = candidates[np.argsort(-sim[i, candidates], kind="stable")]
            shortlist = order[:pool]
            matrices = [seg[i] @ seg[j].T for j in shortlist]
            max_scores = np.array([m.max() for m in matrices])
            chamfer = np.array(
                [(m.max(0).mean() + m.max(1).mean()) / 2 for m in matrices]
            )
            ranked = {
                "song": order,
                "max": np.concatenate(
                    [shortlist[np.argsort(-max_scores, kind="stable")], order[pool:]]
                ),
                "chamfer": np.concatenate(
                    [shortlist[np.argsort(-chamfer, kind="stable")], order[pool:]]
                ),
            }
            rankings[key] = {m: [ids[j] for j in r[:k]] for m, r in ranked.items()}
            random_orders = [rng.permutation(candidates) for _ in range(20)]
            for g in scores:
                tags = tag_groups[g]
                if not tags[i]:
                    continue
                rel = np.array([jaccard(tags[i], t) for t in tags])
                ideal = sorted(rel[candidates], reverse=True)
                for method in scores[g]:
                    orders = random_orders if method == "random" else [ranked[method]]
                    vals = []
                    for r in orders:
                        top = r[:k]
                        vals.append(
                            [
                                np.mean(rel[top] > 0),
                                np.mean(rel[top]),
                                ndcg_at_k(rel[r].tolist(), k, ideal_relevances=ideal),
                            ]
                        )
                    for z, s in enumerate(("precision", "jaccard", "ndcg")):
                        scores[g][method][s].append(float(np.mean(vals, axis=0)[z]))
        summary = {
            g: {
                m: {
                    s: bootstrap(values, groups=query_artists[g])
                    for s, values in metrics.items()
                }
                for m, metrics in methods.items()
            }
            for g, methods in scores.items()
        }
        deltas = {
            g: {
                m: {
                    s: bootstrap(
                        np.array(scores[g][m][s]) - np.array(scores[g]["song"][s]),
                        groups=query_artists[g],
                    )
                    for s in ("precision", "jaccard", "ndcg")
                }
                for m in ("max", "chamfer", "random")
            }
            for g in scores
        }
        outputs["different_artist" if exclude_artist else "all_artists"] = {
            "summary": summary,
            "paired_delta_vs_song": deltas,
            "rankings": rankings,
            "query_counts": {g: len(scores[g]["song"]["precision"]) for g in scores},
            "per_query_scores": scores,
            "query_ids": {
                g: [key for key, tags in zip(ids, tag_groups[g]) if tags]
                for g in scores
            },
        }
    software = {"python": platform.python_version()}
    for package in ("numpy", "torch", "transformers", "librosa"):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None
    return {
        "n_tracks": len(ids),
        "k": k,
        "candidate_pool": pool,
        "seed": 42,
        "bootstrap_trials": 2000,
        "random_trials": 20,
        "checkpoint": cfg.model.checkpoint,
        "revision": cfg.model.revision,
        "software": software,
        "segmentation": asdict(cfg.segment),
        "pooling": "mean of segment vectors, then L2 normalization",
        "track_ids": ids,
        "n_artists": len({artists[key] for key in ids}),
        "song_cosine_quantiles": dict(
            zip(
                ("min", "p05", "median", "p95", "max"),
                np.quantile(
                    sim[~np.eye(len(ids), dtype=bool)], [0, 0.05, 0.5, 0.95, 1]
                ).tolist(),
            )
        ),
        "metadata_sha256": hashlib.sha256(
            (Path(cfg.paths.metadata_dir) / "autotagging.tsv").read_bytes()
        ).hexdigest(),
        "results": outputs,
        "limitations": "Both query and artist-cluster bootstrap intervals are reported (2,000 resamples). These describe this fixed corpus, not generalization across datasets. Different-artist filtering removes same-artist candidates. Tag overlap is a proxy; no human ratings implied.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    report = compare(Config.load(a.config))
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    for mode, result in report["results"].items():
        print(mode)
        for g, methods in result["summary"].items():
            print(g, {m: round(v["precision"]["mean"], 4) for m, v in methods.items()})
