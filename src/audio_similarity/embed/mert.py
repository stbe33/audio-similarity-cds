"""MERT music encoder (``m-a-p/MERT-v1-95M``) via HuggingFace Transformers.

MERT expects 24 kHz mono waveforms and has no text tower. A segment's vector is
the mean over its 12 transformer layers of each layer's time-averaged output
(768-d). torch/transformers are imported lazily.
"""

from __future__ import annotations

import numpy as np

from .base import Embedder, iter_batches, resolve_device
from .clap import _prepare_checkpoint


class MertEmbedder(Embedder):
    name = "mert"
    target_sr = 24000  # required by the MERT feature extractor

    def __init__(
        self,
        checkpoint: str = "m-a-p/MERT-v1-95M",
        device: str = "auto",
        batch_size: int = 16,
        revision: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        self._torch = torch
        self.checkpoint = checkpoint
        self.batch_size = batch_size
        self.device = resolve_device(device)

        resolved = _prepare_checkpoint(checkpoint, revision)
        self.revision = revision
        # The model class is repository code; config.mert.yaml pins its revision.
        self.model = AutoModel.from_pretrained(
            resolved, revision=revision, trust_remote_code=True
        ).to(self.device).eval()
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(resolved, revision=revision)
        self.dim = int(self.model.config.hidden_size)
        # transformers 5 no longer returns MERT's hidden states, so record each layer's output.
        self._layer_outputs = []
        for layer in self.model.encoder.layers:
            layer.register_forward_hook(
                lambda module, args, out: self._layer_outputs.append(
                    out[0] if isinstance(out, tuple) else out
                )
            )

    def _fallback_to_cpu(self) -> None:
        """Move the model to CPU after an unsupported-accelerator op."""
        print(f"[mert] '{self.device}' is missing an op for MERT; "
              "falling back to CPU for this model.")
        self.model = self.model.to("cpu")
        self.device = "cpu"

    def _audio_features(self, inputs: dict):
        moved = {k: v.to(self.device) for k, v in inputs.items()}
        self._layer_outputs = []
        with self._torch.no_grad():
            self.model(**moved)
        layers = [
            h.mean(dim=1).detach().cpu().float().numpy() for h in self._layer_outputs
        ]
        return np.mean(layers, axis=0)

    def embed_segments(self, segments: np.ndarray) -> np.ndarray:
        segments = np.asarray(segments, dtype=np.float32)
        if segments.ndim != 2:
            raise ValueError(f"expected (n, samples), got {segments.shape}")

        outputs = []
        for batch in iter_batches(segments, self.batch_size):
            inputs = self.processor(
                list(batch),
                sampling_rate=self.target_sr,
                return_tensors="pt",
            )
            try:
                feats = self._audio_features(inputs)
            except NotImplementedError:
                # e.g. an op not implemented on MPS and no CPU fallback kicked in.
                if self.device == "cpu":
                    raise
                self._fallback_to_cpu()
                feats = self._audio_features(inputs)
            outputs.append(feats)
        return np.concatenate(outputs, axis=0).astype(np.float32)
