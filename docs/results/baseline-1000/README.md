# Baseline on 1,000 full tracks

Song cosine is a strong tagged-retrieval baseline on this fixed sample. With same-artist candidates excluded, overall precision@10 is 0.565 versus random 0.231. The artist-cluster 95% interval is 0.545–0.585. Segment-chamfer's overall paired gain is 0.002 [−0.005, +0.009], so it does not show a clear overall benefit. Its mood/theme gain is 0.009 [+0.002, +0.016], an exploratory category-specific result. Segment-max reduces genre precision. Keep song cosine as the default.

![Precision with same-artist candidates excluded](precision.png)

The 1,000 tracks contain 62.58 hours of audio from 699 artists and span 79 primary genre strata. Selection is seeded round-robin across each track's lexically first genre tag, drawn from 1,128 eligible tracks in shards 00 and 50. These are full tracks: decoded durations are approximately 30–1,724 seconds, median 211 seconds. Every selected audio member matches the official SHA-256. Shard 50's container also matches; shard 00's container differs, but all 586 expected members and their hashes match. Exact observed and expected hashes are in the manifest; the container discrepancy remains unresolved.

The encoder is laion/larger_clap_general at revision ada0c23a36c4e8582805bb38fec3905903f18b41. Tracks use 10-second windows, 5-second hop, padded tails, CLAP segment vectors, mean pooling and L2 normalization. Segment-max and symmetric chamfer rerank the top 50 song-cosine candidates at k=10. Random scores average 20 rankings per query. Both query and artist-cluster bootstrap intervals use 2,000 resamples and paired method differences. Tag coverage is 1,000 genre, 466 instrument, and 333 mood/theme queries. All comparisons are exploratory and conditional on this fixed sample.

A separate, predeclared set of 12 genre prompts produces macro precision@10 of 0.517 for plain prompts and 0.508 for templated prompts, versus expected random 0.079. Both styles are reported. This validates a narrow tag-based genre retrieval check, not arbitrary text understanding. Song-cosine off-diagonal median is 0.504 (5th–95th percentile 0.247–0.759), a substantially broader distribution than the old checkpoint's collapsed examples.

Files:

- [Comparison table](comparison.md): all categories, methods, same-artist filtering and paired intervals.
- [Complete comparison data](comparison.json): per-query scores, rankings, configuration, versions, metadata hash and track IDs.
- [Text queries](text-queries.json): all fixed prompts, matches and expected random precision.
- [Sample manifest](sample-manifest.json): sampling procedure, archive integrity, member hashes, metadata hash and decoded durations.
- [Track IDs](track-ids.txt) and [environment snapshot](requirements.txt).

See [the runbook](../../BASELINE_RUNBOOK.md) to reproduce the experiment. Human listening ratings remain pending; generate and open embeddings/general/listening-review.html. The worksheet presents 12 queries and randomized song/max/chamfer result sets without revealing method labels until requested. The report is not evidence that a human has judged the matches audibly sensible.
