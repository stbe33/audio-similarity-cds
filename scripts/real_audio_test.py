#!/usr/bin/env python3
"""First real-audio test of the pipeline: 10 short, real, licensed music clips
(librosa's bundled example corpus) through the actual CLAP embedder.

These are NOT MTG-Jamendo tracks and have no ground-truth tags -- the genre
labels below are informal, hand-assigned by listening/description, only to
make the output readable. This is a qualitative smoke test of real audio
through the real pipeline (segment -> CLAP embed -> mean-pool -> cosine,
plus segment-level self-similarity), not a quantitative evaluation.

    python scripts/real_audio_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from audio_similarity import segments as seg  # noqa: E402
from audio_similarity import visualize as viz  # noqa: E402
from audio_similarity.aggregate import aggregate_segments, l2_normalize  # noqa: E402
from audio_similarity.config import Config  # noqa: E402
from audio_similarity.data.metadata import TrackMeta  # noqa: E402
from audio_similarity.embed.clap import ClapEmbedder  # noqa: E402
from audio_similarity.embed.runner import embed_corpus  # noqa: E402
from audio_similarity.index.search import cosine_topk  # noqa: E402
from audio_similarity.index.store import save_index  # noqa: E402
from audio_similarity.preprocess.loader import load_audio  # noqa: E402
from audio_similarity.preprocess.segment import frame_signal  # noqa: E402

# key -> informal label (NOT a ground-truth tag; for readability only)
CLIPS = {
    "brahms":     "classical/orchestral",
    "nutcracker": "classical/orchestral",
    "sweetwaltz": "classical/orchestral",
    "pistachio":  "ragtime piano",
    "trumpet":    "solo trumpet",
    "choice":     "electronic (drum & bass)",
    "vibeace":    "electronic/funk",
    "fishin":     "pop/country song",
    "robin":      "non-music (bird call)",
    "humpback":   "non-music (whale song)",
}


def fetch_real_audio() -> dict[str, str]:
    import librosa

    return {k: librosa.ex(k) for k in CLIPS}


def main() -> int:
    cfg = Config.load()
    out_dir = Path(__file__).resolve().parent.parent / "embeddings" / "real_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Fetching real audio clips (librosa example corpus, first run downloads)...")
    paths = fetch_real_audio()
    for k, p in paths.items():
        dur = __import__("librosa").get_duration(path=p)
        print(f"  {k:12} {dur:6.1f}s  [{CLIPS[k]}]")

    print(f"\nLoading {cfg.model.checkpoint}...")
    embedder = ClapEmbedder(checkpoint=cfg.model.checkpoint, device=cfg.model.device)

    print(f"Embedding {len(paths)} real tracks (segment -> CLAP -> mean-pool)...")
    ids, matrix = embed_corpus(embedder, paths, cfg, overwrite=False)
    index_path = save_index(out_dir / "real_index.npz", ids, matrix)
    print(f"Saved {len(ids)} song vectors (dim={matrix.shape[1]}) -> {index_path}")

    tracks = {k: TrackMeta(k, f"{k}.ogg", 0.0, frozenset({f"label---{CLIPS[k]}"}))
              for k in ids}

    # 1) Nearest neighbor for every real track.
    print("\n--- Nearest real-audio neighbor per track (song-level cosine) ---")
    for i, key in enumerate(ids):
        idx, scores = cosine_topk(matrix[i], matrix, k=1, exclude_index=i)
        nb = ids[int(idx[0])]
        print(f"  {key:12} [{CLIPS[key]:24}] -> {nb:12} [{CLIPS[nb]:24}] cos={scores[0]:.3f}")

    # 2) Full pairwise similarity matrix (printed + heatmap).
    sim = l2_normalize(matrix, axis=1) @ l2_normalize(matrix, axis=1).T
    print("\n--- Full pairwise cosine similarity ---")
    header = "".join(f"{k[:8]:>9}" for k in ids)
    print(" " * 13 + header)
    for i, key in enumerate(ids):
        print(f"{key:12} " + "".join(f"{sim[i, j]:9.3f}" for j in range(len(ids))))

    # 3) Text -> real audio: do text prompts retrieve the expected clips?
    prompts = ["classical orchestral music", "electronic drum and bass",
               "a bird call", "a solo trumpet"]
    print("\n--- Text query -> top-3 real audio matches ---")
    txt = l2_normalize(embedder.embed_text(prompts), axis=1)
    for p, tv in zip(prompts, txt):
        idx, scores = cosine_topk(tv, matrix, k=3, assume_normalized=False)
        hits = ", ".join(f"{ids[int(j)]}({s:.3f})" for j, s in zip(idx, scores))
        print(f'  "{p}"\n      -> {hits}')

    # 4) Segment-level self-similarity of one real, longer track.
    long_key = max(ids, key=lambda k: np.load(out_dir.parent / "clap" / f"{k}.npz")["segments"].shape[0])
    segs = np.load(out_dir.parent / "clap" / f"{long_key}.npz")["segments"]
    print(f"\nSelf-similarity of a real track with structure: {long_key} "
          f"({segs.shape[0]} segments, [{CLIPS[long_key]}])")
    viz.segment_heatmap(
        seg.self_similarity(segs, normalize=True),
        out_dir / f"selfsim_{long_key}.png",
        title=f"Self-similarity: {long_key} (real audio, {CLIPS[long_key]})",
        xlabel="segment (~5s hop)", ylabel="segment (~5s hop)",
    )

    # 5) Community viz over the 10 real tracks (small k given the tiny sample).
    # Use the lower-level calls directly so the tag summary uses our "label"
    # category (the all-in-one visualize_index defaults to genre/instrument/
    # mood/theme, which our informal labels don't use).
    graph = viz.build_knn_graph(ids, matrix, k=3, mutual=True)
    label_of, communities, modularity = viz.detect_communities(graph)
    summary = viz.summarize_communities(communities, tracks, categories=["label"])
    print(f"\nCommunities over 10 real tracks: {len(communities)} found "
          f"(modularity={modularity:.3f})")
    for c in summary:
        members = [k for k in ids if label_of[k] == c["community"]]
        print(f"  C{c['community']} (n={c['size']}): "
              + ", ".join(f"{m}[{CLIPS[m]}]" for m in members))
    coords = viz.project_2d(matrix, method="pca")
    viz.projection_scatter(coords, label_of, ids, out_dir / "real_communities_pca.png",
                           title="10 real tracks (PCA, colored by community)", summary=summary)
    viz.community_graph(graph, label_of, out_dir / "real_communities_graph.png",
                        title="10 real tracks: mutual-3NN graph", summary=summary)
    viz.similarity_heatmap(ids, matrix, label_of, out_dir / "real_communities_heatmap.png",
                           title="10 real tracks: cosine similarity by community")

    print(f"\nFigures written under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
