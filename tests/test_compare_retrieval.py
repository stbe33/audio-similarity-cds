import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
from audio_similarity.config import Config
from audio_similarity.index.store import save_index

spec = importlib.util.spec_from_file_location(
    "compare_retrieval", Path(__file__).parents[1] / "scripts/compare_retrieval.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestComparison(unittest.TestCase):
    def test_bootstrap_constant_and_empty(self):
        self.assertEqual(
            module.bootstrap([0.5, 0.5], trials=20), {"mean": 0.5, "ci95": [0.5, 0.5]}
        )
        self.assertIsNone(module.bootstrap([]))

    def test_rankings_exclude_self_and_same_artist(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            meta = root / "metadata"
            meta.mkdir()
            cache = root / "clap"
            cache.mkdir()
            ids = ["1", "2", "3", "4"]
            vectors = np.array([[1, 0], [1, 0.1], [0.8, 0.2], [0, 1]], dtype=np.float32)
            save_index(root / "index.npz", ids, vectors)
            rows = ["TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS"]
            for i, key in enumerate(ids):
                np.savez(cache / f"{key}.npz", segments=vectors[i : i + 1])
                rows.append(
                    f"track_{key}\tartist_{0 if i<2 else i}\talbum\t00/{key}.mp3\t30\tgenre---rock"
                )
            (meta / "autotagging.tsv").write_text("\n".join(rows) + "\n")
            cfg = Config()
            cfg.paths.index_path = str(root / "index.npz")
            cfg.paths.embeddings_dir = str(root)
            cfg.paths.metadata_dir = str(meta)
            result = module.compare(cfg, k=1, pool=2)
            for mode in result["results"].values():
                for key, methods in mode["rankings"].items():
                    for ranking in methods.values():
                        self.assertNotIn(key, ranking)
            for ranking in result["results"]["different_artist"]["rankings"][
                "1"
            ].values():
                self.assertNotIn("2", ranking)
