# Checkpoint diagnosis

On identical inputs, CPU and MPS embeddings differ by less than 2e-7 maximum absolute coordinate error. The old laion/larger_clap_music checkpoint maps the trumpet and electronic example clips to cosine 0.992829; laion/larger_clap_general produces 0.443950. With the general checkpoint, trumpet audio scores 0.416211 against "The sound of a trumpet." and 0.050796 against "Electronic music with drums." The music checkpoint scores these prompts at 0.007598 and 0.008471 respectively.

This controlled replacement supports checkpoint quality as the cause, rather than MPS or waveform preprocessing. We have not audited every original weight, so this does not prove the precise upstream conversion defect. Independent upstream reports describe the same collapse:

- https://github.com/embeddings-benchmark/mteb/issues/5069
- https://huggingface.co/laion/larger_clap_music/discussions/2
- Alternate official checkpoint: https://huggingface.co/laion/larger_clap_general

The 10-clip alternate-checkpoint demo retrieves appropriate first results for classical orchestral music, bird call, and solo trumpet. "electronic drum and bass" still fails on this tiny corpus. This is a diagnostic check, not a text-retrieval benchmark or human listening assessment.

Run scripts/diagnose_clap.py with either checkpoint ID. Raw diagnostic logs are retained here; progress bars may contain terminal control characters. Historical 42-track pilot results used the suspect music checkpoint and must not be used as the new baseline. config.general.yaml isolates the new run. Per-track caches now validate checkpoint, model revision, segmentation, source file identity/stat, and preprocessing settings before reuse.
