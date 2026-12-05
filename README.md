# audio-similarity

Current progress, pilot results, and next steps: [docs/STATUS.md](docs/STATUS.md).

**Checkpoint update (December 5):** the baseline now uses `laion/larger_clap_general`.
The former music checkpoint produced near-constant embeddings; CPU/MPS checks
and an alternate-checkpoint comparison isolate this as a checkpoint issue.
Historical figures and findings below used the former checkpoint; see
[the diagnosis](docs/results/checkpoint-diagnosis/README.md) for current evidence.
New caches and the index live under `embeddings/general/`.

Find songs that **sound** alike — similar genre, mood, instrumentation, and
production — from the audio itself, not from artist or genre metadata.

**Pipeline:** segment each track → embed each segment with a pretrained music
encoder (CLAP) → mean-pool to a song vector → rank by cosine similarity →
evaluate with tag-overlap metrics on an [MTG-Jamendo](https://mtg.github.io/mtg-jamendo-dataset)
subset. See [PLAN.md](PLAN.md) for the full design and milestones.

```
MTG-Jamendo shards ─▶ subset ─▶ load+resample(48k mono) ─▶ segment(10s/5s hop)
   ─▶ CLAP embed ─▶ mean-pool + L2-norm ─▶ song index ─▶ cosine top-k ─▶ evaluate
```

## Install

Python 3.9+. CLAP runs on CPU/MPS on Apple Silicon; a GPU is optional.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # add ".[dev]" for pytest, ".[notebook]" for the listening notebook
```

## Quickstart

For the current 1,000-track baseline, use the [bounded acquisition and evaluation runbook](docs/BASELINE_RUNBOOK.md).


```bash
# 1. Metadata (small; downloads a tag TSV from the MTG-Jamendo repo)
audio-sim download-metadata --name autotagging

# 2. Audio. Full MTG-Jamendo is ~508 GB, so grab a subset. Easiest path:
#    clone the dataset repo and let its script fetch the smallest labeled,
#    low-quality-audio subset (~46 GB), then copy just the tracks we sampled.
#    (Or point data/raw at ANY folder of audio files and skip MTG entirely.)
git clone https://github.com/MTG/mtg-jamendo-dataset
python3 mtg-jamendo-dataset/scripts/download/download.py \
    --dataset autotagging_moodtheme --type audio-low --from mtg-fast \
    data/_full --unpack --remove

# 3. Pick a genre-balanced ~1.5k-track subset and embed it
audio-sim subset --n 1500 --category genre
audio-sim embed

# 4. Query and evaluate
audio-sim query --key <TRACK_ID>
audio-sim query --text "mellow jazz guitar"     # CLAP text->audio search
audio-sim evaluate --k 10
```

`audio-sim info` shows config and how many tracks/embeddings are present.

> If you downloaded the full subset to `data/_full`, copy only the sampled
> tracks into `data/raw` with `copy_subset` (see `src/audio_similarity/data/download.py`)
> so you embed ~1.5k files, not all of them.

## How it works (modules)

| Stage | Module | Notes |
| --- | --- | --- |
| Config | `config.py` | typed, loaded from `config.yaml` |
| Metadata / subset | `data/metadata.py`, `data/subset.py` | parse tag TSVs; genre-stratified sampling |
| Download | `data/download.py` | fetch TSVs; wrap the official audio downloader |
| Preprocess | `preprocess/loader.py`, `preprocess/segment.py` | mono/resample; 10 s windows, 5 s hop |
| Embed | `embed/base.py`, `embed/clap.py`, `embed/runner.py` | swappable `Embedder`; per-track `.npz` cache |
| Aggregate | `aggregate.py` | mean pool + L2 normalize |
| Index / search | `index/store.py`, `index/search.py` | `.npz` index; cosine top-k (FAISS later) |
| Evaluate | `evaluate/metrics.py`, `evaluate/run_eval.py` | precision@k, Jaccard, nDCG vs a random floor |
| Visualize | `visualize.py` | kNN graph + Louvain communities, projection scatter, similarity heatmap |
| Segments | `segments.py` | segment-vs-segment similarity, max/chamfer scorers, self-similarity, re-ranking |

The encoder sits behind a tiny `Embedder` interface (`embed_segments` in,
vectors out, at a declared sample rate), so Discogs-EffNet and other models drop
in without touching the rest of the pipeline (milestone 2).

## Evaluation

There is no ground-truth "these two sound alike" label, so shared MTG-Jamendo
tags are the proxy. For every track we rank all others and score the ranking
per category (genre / instrument / mood/theme) and overall:

- **precision@k** — fraction of top-k sharing ≥1 tag with the query
- **Jaccard@k** — mean tag-set overlap
- **nDCG@k** — graded by tag Jaccard
- **random floor** — same metrics under random ranking; the bar to beat

Reports are written beneath the configured embeddings directory.

## Visualizing communities

`audio-sim visualize` finds **communities** of mutually-similar songs and draws
three complementary views. It builds a mutual-kNN cosine graph, partitions it
with Louvain (modularity) community detection, and writes figures +
`communities.md` (dominant tags per community) to `embeddings/figures/`.

```bash
pip install -e .[viz]                       # matplotlib + networkx
audio-sim visualize --k 10 --projection tsne   # pca | tsne | umap
python scripts/visualize_demo.py            # example figures on synthetic data
```

Example output (synthetic data, six genre clusters — `scripts/visualize_demo.py`):

| Similarity graph | 2-D projection | Similarity heatmap |
| --- | --- | --- |
| ![graph](docs/examples/communities_graph.png) | ![scatter](docs/examples/communities_tsne.png) | ![heatmap](docs/examples/communities_heatmap.png) |

- **graph** — each node a song, edges = top-k cosine neighbors, color = community
- **projection** — PCA/t-SNE/UMAP of the song vectors, color = community (centroid-labeled)
- **heatmap** — cosine matrix reordered by community; the dark diagonal blocks *are* the communities

Colors use a colorblind-validated categorical palette; the heatmap uses a
single-hue magnitude ramp. `visualize.py` also exposes `build_knn_graph`,
`detect_communities`, `project_2d`, and `summarize_communities` for notebooks.

## Segment-level comparison

Song-level mean pooling answers *"are these tracks alike on average"*. It cannot
answer *"do these tracks share a moment"* — a drop, riff, or texture — because
averaging dilutes any single matching section. `segments.py` compares the cached
per-segment embeddings directly:

- `max_similarity` — the single best-matching segment pair (a shared moment)
- `chamfer_similarity` — each segment's best match, averaged
- `self_similarity` — a song's segment-vs-segment matrix (its section structure)

`audio-sim query --key <id> --rerank max` re-scores the top song-level
candidates by segment similarity, surfacing shared-moment matches.

Example (`scripts/segment_demo.py`, synthetic segment embeddings — A, B, C each
have a section identical to one of A's; D only *leans* toward A on average):

| Self-similarity of one song | Two songs' segments (shared section) |
| --- | --- |
| ![selfsim](docs/examples/segment_selfsim.png) | ![cross](docs/examples/segment_cross.png) |

| candidate | song-cos | **seg-max** | chamfer |
| --- | ---: | ---: | ---: |
| B (shares a section) | 0.158 | **0.928** | 0.278 |
| C (shares a section) | 0.212 | **0.907** | 0.301 |
| D (diffuse, no shared moment) | **0.536** | 0.689 | 0.431 |

Song-level cosine is *fooled* — it ranks D top because D's mean aligns with A's —
while segment-max correctly surfaces B and C, which each contain a near-identical
section. These illustrations used the former music checkpoint. Its compressed real-audio
cosines motivated the checkpoint diagnosis; see the current baseline report
for results with the replacement general checkpoint.

## Real-audio smoke test

Everything above can be exercised on synthetic data. `scripts/real_audio_test.py`
runs the **real** pipeline on **real, licensed audio** for the first time: 10
short clips from librosa's bundled example corpus (classical, ragtime,
electronic, a pop song, solo trumpet, plus two non-music clips — bird call,
whale song — as an out-of-distribution check), embedded with the real CLAP
model. These aren't MTG-Jamendo tracks and have no ground-truth tags, so this
is a qualitative check, not a quantitative evaluation.

```bash
pip install -e .[viz]          # + librosa/soundfile from the base install
python scripts/real_audio_test.py
```

Findings so far:

- **Communities form by sonic texture, not genre label.** All three classical
  pieces and a ragtime piano track grouped together (acoustic/melodic); solo
  trumpet grouped with the bird call and whale song (sparse, sustained, tonal
  — not musically related, but texturally similar); the three rhythm/beat-
  driven tracks grouped together. This is consistent with the project's goal
  of sonic rather than genre similarity, though it means "communities" won't
  always match genre intuition.
- **Real audio is more anisotropic than the synthetic check suggested.** Every
  pairwise cosine among the 10 real clips fell in **0.948–1.000** — a far
  narrower band than even the synthetic-tone check in `clap_smoke.py`. The
  community heatmap below only shows structure because its color scale
  auto-zooms to the top couple of percentage points.
- **Text queries did not work at this scale/prompt style.** Plain prompts and
  CLAP's recommended `"This is a sound of ..."` template both produced nearly
  flat, uninformative audio-similarity scores (~0.007–0.009, barely
  distinguishable) across all 10 clips, regardless of the prompt's content.
- **Segment self-similarity reveals real structure.** Even inside the narrow
  cosine band, a real 133s song's self-similarity matrix shows a visibly
  different, lower-similarity stretch of segments roughly two-thirds through
  the track (plausibly a bridge or quiet section), standing out against an
  otherwise more self-consistent track.

| Self-similarity of a real song | Community heatmap (10 real clips) |
| --- | --- |
| ![fishin](docs/examples/selfsim_fishin.png) | ![heatmap](docs/examples/real_communities_heatmap.png) |

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests     # no extra deps
# or, with dev extras:
pytest
```

The pure-logic layers (segmenting, pooling, metrics, search, subset, and the
store→search→evaluate path) are covered without needing torch or audio files.

## Notes

- **Apple Silicon:** CLAP (PyTorch) installs cleanly and uses MPS. Set
  `model.device: cpu` in `config.yaml` if you hit an MPS kernel gap.
- **torch / checkpoint loading:** `larger_clap_music` ships only pickle (`.bin`)
  weights, which transformers won't `torch.load` on torch < 2.6
  (CVE-2025-32434). `ClapEmbedder` handles this: on first load it converts the
  cached weights to safetensors with a safe `weights_only=True` load, so
  embedding works on torch 2.2+ without upgrading. `scripts/clap_smoke.py`
  prints what the vectors look like (shape, norm, cosine structure).
- **Licensing:** `laion/larger_clap_music` is research-friendly; Discogs-EffNet
  (milestone 2) is CC BY-NC-SA 4.0 (non-commercial). MTG-Jamendo audio is
  Creative Commons.
