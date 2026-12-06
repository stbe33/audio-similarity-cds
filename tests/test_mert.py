"""Exercise MERT layer averaging with a mocked Transformers model."""
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from audio_similarity.embed.mert import MertEmbedder


class FakeTensor:
    def __init__(self, value): self.value = value
    def to(self, device): return self
    def mean(self, dim): return self
    def detach(self): return self
    def cpu(self): return self
    def float(self): return self
    def numpy(self): return np.full((1, 768), self.value, dtype=np.float32)


class TestFeatures(unittest.TestCase):
    def test_averages_transformer_layers(self):
        embedder = MertEmbedder.__new__(MertEmbedder)
        embedder.device = 'cpu'
        embedder.batch_size = 1
        embedder._torch = SimpleNamespace(no_grad=nullcontext)
        layers = [FakeTensor(i) for i in range(1, 13)]  # what the 12 layer hooks record
        embedder.model = Mock(side_effect=lambda **kw: embedder._layer_outputs.extend(layers))
        embedder.processor = Mock(return_value={'input_values': FakeTensor(0)})
        out = embedder.embed_segments(np.zeros((2, 24000)))
        self.assertEqual(out.shape, (2, 768))
        np.testing.assert_allclose(out, 6.5)  # mean of layers 1-12
        self.assertEqual(embedder.processor.call_args.kwargs['sampling_rate'], 24000)
        with self.assertRaises(NotImplementedError):
            embedder.embed_text(['piano'])
