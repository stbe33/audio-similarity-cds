# Tagged retrieval comparison — 1000 tracks

Checkpoint: `laion/larger_clap_general` at `ada0c23a36c4e8582805bb38fec3905903f18b41`. k=10; segment reranking pool=50.

Precision means the fraction of top-10 candidates sharing at least one tag. Intervals below are 95% artist-cluster bootstrap intervals; paired deltas compare each method with song cosine on the same queries.

## all artists

| Category | Queries | Method | Precision@10 [95% CI] | Δ vs song [95% CI] | Jaccard@10 | nDCG@10 |
|---|---:|---|---|---|---:|---:|
| genre | 1000 | song | 0.505 [0.486, 0.526] | — | 0.189 | 0.283 |
| genre | 1000 | max | 0.492 [0.472, 0.512] | -0.013 [-0.022, -0.005] | 0.183 | 0.270 |
| genre | 1000 | chamfer | 0.507 [0.487, 0.527] | +0.001 [-0.006, +0.008] | 0.189 | 0.283 |
| genre | 1000 | random | 0.177 [0.169, 0.184] | -0.329 [-0.348, -0.310] | 0.051 | 0.076 |
| instrument | 466 | song | 0.297 [0.269, 0.325] | — | 0.168 | 0.208 |
| instrument | 466 | max | 0.303 [0.275, 0.331] | +0.006 [-0.003, +0.016] | 0.166 | 0.207 |
| instrument | 466 | chamfer | 0.300 [0.272, 0.328] | +0.003 [-0.005, +0.012] | 0.172 | 0.213 |
| instrument | 466 | random | 0.137 [0.127, 0.151] | -0.160 [-0.184, -0.134] | 0.052 | 0.067 |
| mood/theme | 333 | song | 0.089 [0.066, 0.112] | — | 0.034 | 0.067 |
| mood/theme | 333 | max | 0.086 [0.064, 0.109] | -0.002 [-0.011, +0.006] | 0.033 | 0.068 |
| mood/theme | 333 | chamfer | 0.101 [0.076, 0.126] | +0.012 [+0.005, +0.019] | 0.038 | 0.080 |
| mood/theme | 333 | random | 0.025 [0.022, 0.027] | -0.064 [-0.086, -0.043] | 0.009 | 0.016 |
| all | 1000 | song | 0.573 [0.552, 0.593] | — | 0.141 | 0.288 |
| all | 1000 | max | 0.565 [0.545, 0.584] | -0.008 [-0.016, +0.001] | 0.137 | 0.279 |
| all | 1000 | chamfer | 0.577 [0.557, 0.597] | +0.004 [-0.003, +0.011] | 0.142 | 0.291 |
| all | 1000 | random | 0.230 [0.221, 0.240] | -0.343 [-0.360, -0.325] | 0.039 | 0.083 |

## different artist

| Category | Queries | Method | Precision@10 [95% CI] | Δ vs song [95% CI] | Jaccard@10 | nDCG@10 |
|---|---:|---|---|---|---:|---:|
| genre | 1000 | song | 0.496 [0.477, 0.517] | — | 0.181 | 0.269 |
| genre | 1000 | max | 0.481 [0.462, 0.502] | -0.015 [-0.024, -0.007] | 0.174 | 0.256 |
| genre | 1000 | chamfer | 0.496 [0.476, 0.516] | -0.001 [-0.008, +0.006] | 0.180 | 0.267 |
| genre | 1000 | random | 0.177 [0.170, 0.184] | -0.320 [-0.339, -0.301] | 0.051 | 0.076 |
| instrument | 466 | song | 0.289 [0.263, 0.315] | — | 0.160 | 0.195 |
| instrument | 466 | max | 0.295 [0.268, 0.322] | +0.006 [-0.004, +0.016] | 0.159 | 0.196 |
| instrument | 466 | chamfer | 0.291 [0.265, 0.317] | +0.002 [-0.006, +0.011] | 0.163 | 0.199 |
| instrument | 466 | random | 0.138 [0.127, 0.152] | -0.151 [-0.175, -0.127] | 0.051 | 0.068 |
| mood/theme | 333 | song | 0.074 [0.058, 0.090] | — | 0.027 | 0.051 |
| mood/theme | 333 | max | 0.072 [0.056, 0.088] | -0.002 [-0.009, +0.006] | 0.026 | 0.052 |
| mood/theme | 333 | chamfer | 0.083 [0.066, 0.100] | +0.009 [+0.002, +0.016] | 0.030 | 0.061 |
| mood/theme | 333 | random | 0.024 [0.022, 0.027] | -0.049 [-0.065, -0.035] | 0.009 | 0.017 |
| all | 1000 | song | 0.565 [0.545, 0.585] | — | 0.133 | 0.274 |
| all | 1000 | max | 0.556 [0.536, 0.576] | -0.009 [-0.017, -0.000] | 0.130 | 0.266 |
| all | 1000 | chamfer | 0.567 [0.547, 0.586] | +0.002 [-0.005, +0.009] | 0.134 | 0.275 |
| all | 1000 | random | 0.231 [0.222, 0.241] | -0.334 [-0.352, -0.316] | 0.039 | 0.085 |

## Interpretation limits

Both query and artist-cluster bootstrap intervals are reported (2,000 resamples). These describe this fixed corpus, not generalization across datasets. Different-artist filtering removes same-artist candidates. Tag overlap is a proxy; no human ratings implied.

The fixed sample is balanced across primary genre-tag strata from two selected archive shards. It contains full tracks, not fixed-length excerpts. Results are descriptive; multiple method/category comparisons are exploratory. Genre/mood/instrument tags are incomplete and coarse. Human listening ratings are still required.
