#!/usr/bin/env python3
"""Fixed, exploratory genre-prompt retrieval check against corpus tags.

This tests exact genre-tag matches, not general text understanding. Both prompt
styles are reported without choosing a winner after seeing the results.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from audio_similarity.aggregate import l2_normalize
from audio_similarity.config import Config
from audio_similarity.data.metadata import load_autotagging_tsv
from audio_similarity.embed.clap import ClapEmbedder
from audio_similarity.index.store import load_index

GENRES = (
    "classical",
    "jazz",
    "electronic",
    "rock",
    "pop",
    "hiphop",
    "metal",
    "ambient",
    "blues",
    "reggae",
    "country",
    "folk",
)
TEMPLATES = ("{} music", "This is a recording of {} music.")


def evaluate(cfg):
    ids, vectors = load_index(cfg.paths.index_path)
    tracks = load_autotagging_tsv(Path(cfg.paths.metadata_dir) / "autotagging.tsv")
    encoder = ClapEmbedder(
        checkpoint=cfg.model.checkpoint, revision=cfg.model.revision, device="cpu"
    )
    prompts = [template.format(genre) for template in TEMPLATES for genre in GENRES]
    text = l2_normalize(encoder.embed_text(prompts))
    similarity = text @ l2_normalize(vectors).T
    rows = []
    for i, prompt in enumerate(prompts):
        genre = GENRES[i % len(GENRES)]
        tag = "genre---" + genre
        relevant = np.array([tag in tracks[key].tags for key in ids])
        order = np.argsort(-similarity[i], kind="stable")[:10]
        rows.append(
            {
                "prompt": prompt,
                "target_tag": tag,
                "relevant_tracks": int(relevant.sum()),
                "precision_at_10": float(relevant[order].mean()),
                "expected_random_precision": float(relevant.mean()),
                "top10": [
                    {
                        "id": ids[j],
                        "cosine": float(similarity[i, j]),
                        "has_target_tag": bool(relevant[j]),
                    }
                    for j in order
                ],
            }
        )
    summary = {}
    for style in range(len(TEMPLATES)):
        eligible = [
            r
            for r in rows[style * len(GENRES) : (style + 1) * len(GENRES)]
            if r["relevant_tracks"]
        ]
        summary[TEMPLATES[style]] = {
            "n_prompts": len(eligible),
            "macro_precision_at_10": float(
                np.mean([r["precision_at_10"] for r in eligible])
            ),
            "macro_expected_random_precision": float(
                np.mean([r["expected_random_precision"] for r in eligible])
            ),
        }
    return {
        "checkpoint": cfg.model.checkpoint,
        "revision": cfg.model.revision,
        "n_tracks": len(ids),
        "genres": list(GENRES),
        "summary": summary,
        "queries": rows,
        "limitations": "Fixed exploratory genre prompts; exact tags are incomplete proxies. This does not evaluate free-form text search or human sonic judgments. Zero-positive targets remain in raw rows but are excluded from macro means.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.general.yaml")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    report = evaluate(Config.load(a.config))
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
