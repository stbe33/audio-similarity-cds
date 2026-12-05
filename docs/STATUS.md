# Project status — December 5, 2026

The research prototype is ready for teammate handoff; start with [HANDOFF.md](HANDOFF.md). The baseline is quantitatively validated on 1,000 real tagged tracks. Human listening validation remains pending, so milestone 1 is not yet fully complete.

## Current results

The sample contains 62.58 hours of full audio, 699 artists and 79 primary genre strata. It was selected with seed 42 from 1,128 genre-tagged tracks in two official shards. All selected audio files match official per-track SHA-256 checksums. All 1,000 indexed vectors are finite, 512-dimensional and unit-normalized.

With same-artist candidates excluded, overall precision@10 is **0.565** (95% artist-cluster interval **0.545–0.585**) versus random **0.231**. Genre precision is **0.496** versus random **0.177**. Shared tags are the proxy for retrieval quality, not a human sonic judgment.

Segment-max lowers genre precision. Segment-chamfer has **no clear overall gain** over song cosine: paired overall delta +0.002, interval −0.005 to +0.009. Its mood/theme gain is +0.009, interval +0.002 to +0.016; this is an exploratory category result. Keep song cosine as the default while collecting listening evidence.

The fixed 12-genre text check gives macro precision@10 **0.517** for plain prompts and **0.508** for templated prompts, versus expected random **0.079**. This supports useful genre text retrieval with the replacement checkpoint; it is not a free-form text-search benchmark.

- [Shareable two-page writeup](../output/pdf/research-prototype-report.pdf)
- [Full results, uncertainty intervals, provenance and figure](results/baseline-1000/README.md)
- [Reproduction commands](BASELINE_RUNBOOK.md)
- [Checkpoint diagnosis](results/checkpoint-diagnosis/README.md)

## What changed

The old laion/larger_clap_music checkpoint produced nearly identical embeddings for unrelated inputs on both CPU and MPS. The baseline now uses **laion/larger_clap_general**, pinned to revision ada0c23a36c4e8582805bb38fec3905903f18b41. Separate caches and cache signatures prevent mixing checkpoint, revision, source-file or segmentation settings. Historical pilot reports remain in results/pilot-42* and are not the current baseline.

The repository now includes bounded resumable shard acquisition, checksum-based sample preparation, comparison of song/max/chamfer retrieval, paired query and artist-cluster bootstrap intervals, same-artist exclusion, fixed text-prompt evaluation, and a blind listening worksheet generator. **64 tests pass**, including cache invalidation, range resumption, metadata-link resolution, output compatibility, artist exclusion and complete-member integrity checks.

## Data integrity and scope

Shard 50 matches the official archive hash and all 554 member hashes. Shard 00 retains a container hash discrepancy; its complete set of 586 official audio members is present and every member matches its official hash. The manifest records both observed and expected container hashes. The preparation tool rejects container mismatches by default; its explicit complete-member verification alternative requires all expected members and all member hashes to match. We have not established the cause of the container discrepancy.

Decoded durations range from about 30 to 1,724 seconds, with a median of 211 seconds. The raw_30s release name was initially misinterpreted as fixed 30-second excerpts; all embeddings actually use the full supplied audio. Documentation and the manifest have been corrected.

The fixed two-shard sample is not representative of the entire music catalog. Bootstrap intervals describe this corpus. Genre tags cover 1,000 queries, instrument tags 466, and mood/theme tags 333.

## Remaining work

1. Complete human listening ratings using the generated local worksheet at embeddings/general/listening-review.html. It contains 12 varied queries with randomized method order and excludes same-artist matches. No ratings have been supplied or inferred.
2. Use listening findings to decide whether mood-focused chamfer reranking is useful. Preserve song cosine as the baseline.
3. After that validation, proceed to M2: compare a second encoder on exactly the same recorded sample and evaluation protocol.

Code, manifests, results and reproduction instructions are committed. Audio, model weights and embedding caches stay local under gitignored data/ and embeddings/.
