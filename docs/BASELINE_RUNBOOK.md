# Reproducing the tagged baseline

Use Python 3.12 and the pinned checkpoint revision in config.general.yaml.
The default config.yaml now selects the validated general checkpoint too.
Historical music-checkpoint embeddings are not comparable and remain separate.

## Setup and data

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,viz]'
export HF_HOME="$PWD/data/huggingface"
audio-sim download-metadata
mkdir -p data/shards
curl -L --fail https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/download/raw_30s_audio-low_sha256_tars.txt -o data/shards/tar-checksums.txt
curl -L --fail https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/download/raw_30s_audio-low_sha256_tracks.txt -o data/shards/track-checksums.txt
python scripts/download_shards.py 0 50
python scripts/prepare_verified_sample.py data/shards/raw_30s_audio-low-00.tar data/shards/raw_30s_audio-low-50.tar --tar-checks data/shards/tar-checksums.txt --track-checks data/shards/track-checksums.txt --n 1000
```

The downloader resumes partial archives and validates HTTP range responses, but only the preparation step establishes integrity via official archive and per-track checksums. Do not use a completed transfer as evidence of integrity. Two shards require about 3 GB for archives plus space for extracted clips and model weights. Failed chunks remain resumable. An archive checksum failure must be investigated or redownloaded before preparation proceeds. If all official audio members are present and every member matches its official SHA-256, `--verify-all-members` permits that explicitly recorded alternative; the manifest retains expected and observed container hashes. This was necessary for shard 00 in this run, whose 586 member hashes all match despite the container mismatch. Shard 50 matches both container and member hashes.

Only metadata-listed regular tar members are copied; low-quality .low.mp3 names are mapped to metadata .mp3 names. Sampling is seeded round-robin across each track's lexically first genre tag. This balances primary tag strata, not every overlapping genre. The two shard IDs are a fixed convenience choice, not a dataset-wide random sample. The archive contains full tracks: decoded sample durations range from about 30 to 1,724 seconds, with a median of 211 seconds. The generated sample manifest records exact track IDs, archive membership, and hashes.

## Embed and compare

```bash
audio-sim --config config.general.yaml embed
audio-sim --config config.general.yaml evaluate --k 10
python scripts/compare_retrieval.py --config config.general.yaml --out embeddings/general/comparison-1000.json
python scripts/build_listening_review.py --config config.general.yaml --report embeddings/general/comparison-1000.json
pytest -q
```

Comparison uses the same query/candidate corpus for song cosine, segment-max and symmetric segment-chamfer. Segment methods rerank the top 50 song-level candidates; k=10 is fixed. Random retrieval averages 20 rankings per query. Both ordinary query bootstrap and artist-cluster bootstrap use 2,000 resamples with seed 42; paired differences use identical resampled queries. A second evaluation excludes same-artist candidates to expose artist-related inflation. These intervals quantify variability within this corpus; they do not establish generalization to other datasets. Tags remain a proxy for sonic similarity.

The listening worksheet is local at embeddings/general/listening-review.html. It presents the same 12 varied-genre queries across methods, with method order randomized and same-artist candidates excluded. Rate each three-result set and download the ratings JSON. Human ratings are required before claiming audible quality; no automatic tag metric substitutes for that check. Audio stays local and is not uploaded to GitHub.
