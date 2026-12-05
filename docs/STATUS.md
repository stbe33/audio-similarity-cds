# Project status — December 5, 2026

Current run: checkpoint diagnosis completed; the 1,000-track evaluation is being prepared. See [BASELINE_RUNBOOK.md](BASELINE_RUNBOOK.md) for reproducible commands.

The music checkpoint was found to collapse unrelated inputs; the baseline now uses pinned laion/larger_clap_general with isolated caches. The historical 42-track numbers below are retained as a record, not evidence for the new checkpoint.

Milestone 1 is implemented but not yet validated at the planned 1–2k-track scale.
The first tagged retrieval pilot now runs end to end locally.

## Completed this session

- Synced local main to GitHub before starting; created a local Python 3.12 virtual environment with development and visualization dependencies.
- Fixed metadata downloading: GitHub raw serves the upstream autotagging.tsv symlink as a filename. Follow bounded, same-directory TSV links and reject malformed responses before replacing the destination. Metadata now contains 55,609 tracks.
- Fixed current Transformers CLAP API compatibility: use audio= and read pooler_output from structured feature outputs, while retaining legacy tensor support.
- Re-ran the 10-clip real-audio demonstration successfully. Text queries remain weak and uninformative; the compatibility fixes do not resolve that model-quality issue.
- Embedded and evaluated 42 tagged MTG-Jamendo 30-second clips. Every clip was verified against official per-track SHA-256 checksums.
- Validation: 59 tests pass, including downloader regression tests and both CLAP feature-output formats; git diff --check passes.

## Pilot results and limitations

At k=10, genre precision is 0.208 versus random 0.127; overall precision is 0.260 versus random 0.186. Instrument Jaccard is below random (0.048 versus 0.051). Full reports, exact track IDs and the installed dependency snapshot are in results/pilot-42*.

This is a convenience sample from the available prefix of raw_30s_audio-low-00.tar, not a genre-balanced or representative dataset. Only 40 queries have genre tags, 17 instrument tags and 13 mood tags. There are no uncertainty estimates and no listening validation yet. These results do not establish milestone completion or segment reranking gains.

Source: https://github.com/MTG/mtg-jamendo-dataset/tree/master/data/download
The official downloader specifies the CDN layout. Used raw_30s/audio-low/raw_30s_audio-low-00.tar from https://cdn.freesound.org/mtg-jamendo/ . Low-quality archive names end in .low.mp3; extracted clips were renamed to .mp3 to match metadata paths. Checked against raw_30s_audio-low_sha256_tracks.txt. The full archive transfer was stopped after the pilot; the local archive is partial and must not be treated as verified.

## Reproduce on this checkout

Audio, model weights, metadata and embeddings remain gitignored. With the local environment and pilot files present:

```bash
source .venv/bin/activate
export HF_HOME="$PWD/data/huggingface"
audio-sim info
audio-sim embed
audio-sim evaluate --k 10
MPLCONFIGDIR=/tmp/audio-sim-mpl python scripts/real_audio_test.py
pytest -q
```

## Next work

1. Acquire a reproducible, bounded set of complete official shards, verify checksums, and sample approximately 1–2k tagged tracks across shards. Account for .low.mp3 filenames and 30-second clips versus full tracks explicitly.
2. Investigate compressed audio similarities and ineffective text retrieval before committing to larger embedding runs; compare processor/model configuration and known reference outputs.
3. Evaluate song-level retrieval with uncertainty estimates and listening checks. Compare segment reranking on the same queries.
4. Only after baseline validation, compare a second encoder (M2), then broaden pooling/fusion experiments and scale.
