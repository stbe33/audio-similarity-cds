import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from audio_similarity.config import Config
from audio_similarity.embed.runner import embed_corpus


class TestCache(unittest.TestCase):
    def test_checkpoint_and_segment_changes_recompute(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "audio.wav"
            source.write_bytes(b"placeholder")
            cfg = Config()
            cfg.paths.embeddings_dir = str(Path(d) / "emb")
            from types import SimpleNamespace

            encoder = SimpleNamespace(
                name="clap", checkpoint="first", target_sr=48000, dim=2
            )
            with patch(
                "audio_similarity.embed.runner.embed_track",
                return_value=np.array([[1.0, 0.0]], dtype=np.float32),
            ) as embed:
                for _ in range(2):
                    embed_corpus(encoder, {"a": str(source)}, cfg, progress=False)
                self.assertEqual(embed.call_count, 1)
                encoder.checkpoint = "second"
                embed_corpus(encoder, {"a": str(source)}, cfg, progress=False)
                self.assertEqual(embed.call_count, 2)
                cfg.segment.hop_seconds = 10
                embed_corpus(encoder, {"a": str(source)}, cfg, progress=False)
                self.assertEqual(embed.call_count, 3)
                source.write_bytes(b"changed source")
                embed_corpus(encoder, {"a": str(source)}, cfg, progress=False)
                self.assertEqual(embed.call_count, 4)
