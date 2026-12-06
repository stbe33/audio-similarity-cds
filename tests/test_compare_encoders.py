import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from audio_similarity.config import Config
from audio_similarity.index.store import save_index

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import compare_encoders  # noqa: E402
import compare_retrieval  # noqa: E402

IDS = ["1", "2", "3", "4"]


def report(root, name, vectors):
    cache = root / name / name
    cache.mkdir(parents=True)
    cfg = Config()
    cfg.model.name = name
    cfg.paths.index_path = str(root / name / "index.npz")
    cfg.paths.embeddings_dir = str(root / name)
    cfg.paths.metadata_dir = str(root)
    save_index(cfg.paths.index_path, IDS, vectors)
    for i, key in enumerate(IDS):
        np.savez(cache / f"{key}.npz", segments=vectors[i : i + 1])
    return compare_retrieval.compare(cfg, k=1, pool=2)


class TestEncoderComparison(unittest.TestCase):
    def test_paired_difference_of_song_scores(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = ["TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS"]
            for i, key in enumerate(IDS):
                genre = "rock" if i < 2 else "pop"
                rows.append(f"track_{key}\tartist_{i}\talbum\t00/{key}.mp3\t30\tgenre---{genre}")
            tsv = root / "autotagging.tsv"
            tsv.write_text("\n".join(rows) + "\n")
            clap = report(root, "clap", np.array([[1, 0], [1, 0.1], [0, 1], [0.1, 1]], dtype=np.float32))
            mert = report(root, "mert", np.array([[1, 0], [0, 1], [1, 0.1], [0.1, 1]], dtype=np.float32))
            deltas = compare_encoders.compare(clap, mert, tsv)
            self.assertEqual(compare_encoders.compare(clap, clap, tsv)["all_artists"]["genre"]["precision"]["mean"], 0.0)
            mert["results"]["all_artists"]["query_ids"]["genre"] = IDS[:2]
            with self.assertRaises(ValueError):
                compare_encoders.compare(clap, mert, tsv)
        a = np.array(clap["results"]["all_artists"]["per_query_scores"]["genre"]["song"]["precision"])
        b = np.array(mert["results"]["all_artists"]["per_query_scores"]["genre"]["song"]["precision"])
        self.assertAlmostEqual(deltas["all_artists"]["genre"]["precision"]["mean"], float((b - a).mean()))
