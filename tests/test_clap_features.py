"""Exercise legacy tensor and current structured Transformers outputs."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from audio_similarity.embed.clap import ClapEmbedder


class FakeTensor:
    def to(self, device): return self
    def detach(self): return self
    def cpu(self): return self
    def float(self): return self
    def numpy(self): return np.ones((1, 512), dtype=np.float32)


class TestFeatures(unittest.TestCase):
    def test_audio_and_text_output_formats(self):
        from contextlib import nullcontext
        for structured in (False, True):
            with self.subTest(structured=structured):
                tensor = FakeTensor()
                output = SimpleNamespace(pooler_output=tensor) if structured else tensor
                embedder = ClapEmbedder.__new__(ClapEmbedder)
                embedder.device = 'cpu'
                embedder.batch_size = 1
                embedder._torch = SimpleNamespace(no_grad=nullcontext)
                embedder.model = Mock()
                embedder.model.get_audio_features.return_value = output
                embedder.model.get_text_features.return_value = output
                embedder.processor = Mock(return_value={'input_features': tensor})
                self.assertEqual(embedder.embed_segments(np.zeros((1, 48000))).shape, (1, 512))
                self.assertIn('audio', embedder.processor.call_args.kwargs)
                self.assertEqual(embedder.embed_text(['piano']).shape, (1, 512))
