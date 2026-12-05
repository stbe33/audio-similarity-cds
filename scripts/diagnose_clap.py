"""Compare checkpoint behavior on two real clips and CPU versus MPS.

HF_HOME=$PWD/data/huggingface python scripts/diagnose_clap.py [checkpoint]
"""

import sys
import numpy as np, torch, librosa
from audio_similarity.embed.clap import ClapEmbedder
from audio_similarity.aggregate import l2_normalize

emb = ClapEmbedder(
    checkpoint=sys.argv[1] if len(sys.argv) > 1 else "laion/larger_clap_general",
    device="cpu",
)
audio = [
    librosa.load(librosa.ex(k), sr=48000)[0][:480000] for k in ["trumpet", "choice"]
]
inputs = emb.processor(audio=audio, sampling_rate=48000, return_tensors="pt")
print(
    "inputs",
    [
        (k, tuple(v.shape), float(v.float().min()), float(v.float().max()))
        for k, v in inputs.items()
    ],
    flush=True,
)
print("audio config", emb.model.config.audio_config, flush=True)
a = emb.embed_segments(np.stack([np.pad(y, (0, 480000 - len(y))) for y in audio]))
t = emb.embed_text(["The sound of a trumpet.", "Electronic music with drums."])
print(
    "cpu cosine",
    l2_normalize(a) @ l2_normalize(a).T,
    "cross",
    l2_normalize(a) @ l2_normalize(t).T,
    flush=True,
)
if not torch.backends.mps.is_available():
    raise SystemExit(0)
emb.model = emb.model.to("mps")
emb.device = "mps"
a2 = emb.embed_segments(np.stack([np.pad(y, (0, 480000 - len(y))) for y in audio]))
print(
    "mps cosine",
    l2_normalize(a2) @ l2_normalize(a2).T,
    "cross",
    l2_normalize(a2) @ l2_normalize(t).T,
    "delta",
    np.max(abs(a - a2)),
    flush=True,
)
