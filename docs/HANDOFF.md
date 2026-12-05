# Teammate handoff

The research prototype and its quantitative baseline are ready to hand over. Human listening ratings are the remaining milestone-1 acceptance check. The project is a CLI/research pipeline; a production app and a second encoder are later milestones.

## Team

- Thai Koehnle — [tak86@cornell.edu](mailto:tak86@cornell.edu)
- Idhant Gode — [iag32@cornell.edu](mailto:iag32@cornell.edu)
- Makhmut Omar — [mo495@cornell.edu](mailto:mo495@cornell.edu)

## Start here

1. Read [STATUS.md](STATUS.md) for current findings and limitations.
2. Read the [shareable two-page PDF](../output/pdf/research-prototype-report.pdf), [the final baseline report](results/baseline-1000/README.md) and [comparison table](results/baseline-1000/comparison.md).
3. Use [BASELINE_RUNBOOK.md](BASELINE_RUNBOOK.md) to reproduce the dataset and experiment on another machine.

The active model is laion/larger_clap_general, pinned in both config files. The old music checkpoint collapsed unrelated inputs and is retained only in historical reports. Keep song cosine as the default: segment-chamfer has no clear overall gain, although its mood-tag result warrants listening checks.

## Five-minute demo on the prepared Mac

Run from the repository root:

```bash
source .venv/bin/activate
export HF_HOME="$PWD/data/huggingface"
audio-sim info
audio-sim query --key 1312250 --k 5
audio-sim query --text "jazz music" --k 5
audio-sim query --key 1312250 --rerank chamfer --k 5
```

`info` should report 1,000 available tracks and a present index. The song query returns ranked neighbors with cosine scores and available tags. The text query loads the pinned model from the local cache. The last command reranks song-level candidates using symmetric segment matching; its scores use a different scoring rule, so compare rank order and audible matches.

Open `embeddings/general/listening-review.html` in a browser for playback and a blind comparison. It has 12 queries, three randomized method sets per query, three candidates per set, 36 ratings and 12 note fields. All 120 audio links were checked against local files. Players contain full tracks; spot-listen and seek as needed. Download the ratings JSON before closing the page. No human ratings have been supplied yet.

## What the results support

- 1,000 full tracks, 62.58 hours, 699 artists, 79 primary genre strata.
- Same-artist-excluded overall precision@10: 0.565, 95% artist-cluster interval 0.545–0.585; random 0.231.
- Chamfer's overall paired gain: 0.002 [−0.005, +0.009]. Its mood-tag gain: 0.009 [+0.002, +0.016], exploratory.
- Fixed genre text prompts: macro precision@10 0.517 (plain) and 0.508 (templated), expected random 0.079.
- 64 automated tests pass. Indexed vectors are finite, unit-normalized, 512-dimensional and have 1,000 unique IDs.

Shared tags are a proxy for sound similarity. The fixed two-shard corpus and incomplete category tags limit generalization. These results do not establish human listening quality or general free-form text-search accuracy.

## Data and environment

GitHub contains the implementation, pinned model configuration, full quantitative results, per-query rankings/scores, sample manifest, member hashes, track IDs, dependency snapshot, figures and writeup. The prepared Mac also has the virtual environment, audio, metadata, model weights, per-segment caches, song index and listening worksheet. Those large machine-local assets are gitignored; cloning the repo does not download them.

Reproduce from the runbook rather than the historical large-download examples. Shard 50 matches the official container and member checksums. Shard 00 has a documented container checksum discrepancy, while its complete set of 586 official audio members passes every per-file checksum. The preparation tool rejects container discrepancies by default. Its explicit `--verify-all-members` mode requires complete official member coverage and all member hashes; the sample manifest retains both container hashes. The discrepancy's cause remains unresolved.

Per-track cache signatures validate checkpoint, revision, segmentation, sample rate, source path/stat and mono setting. Keep experiment directories separate. Run the comparison script against a completed index and its matching segment caches.

## Acceptance and next ownership

A teammate should complete the listening worksheet, retain the exported ratings and notes, and record the findings in STATUS.md. Decide whether top matches are audibly sensible, document failures, and only then mark milestone 1 complete. 

After acceptance, compare a second encoder on the exact recorded sample and protocol (M2). Further pooling/fusion experiments and catalog-scale indexing are later work; they do not block handing over this prototype.
