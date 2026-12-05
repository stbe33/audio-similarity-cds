import importlib.util
import io
import os
import tarfile
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "prepare_sample", Path(__file__).parents[1] / "scripts/prepare_verified_sample.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestVerifiedSample(unittest.TestCase):
    def test_verifies_and_renames_low_quality_audio(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as d:
            try:
                os.chdir(d)
                Path("data/metadata").mkdir(parents=True)
                Path("data/metadata/autotagging.tsv").write_text(
                    "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\ntrack_1\ta\tb\t00/1.mp3\t30\tgenre---rock\n"
                )
                with tarfile.open("sample.tar", "w") as t:
                    info = tarfile.TarInfo("00/1.low.mp3")
                    info.size = 3
                    t.addfile(info, io.BytesIO(b"abc"))
                    info = tarfile.TarInfo("../escape")
                    info.size = 3
                    t.addfile(info, io.BytesIO(b"bad"))
                import hashlib

                module.prepare(
                    ["sample.tar"],
                    {"sample.tar": module.sha256("sample.tar")},
                    {"00/1.low.mp3": hashlib.sha256(b"abc").hexdigest()},
                    n=1,
                )
                self.assertEqual(Path("data/raw/00/1.mp3").read_bytes(), b"abc")
                self.assertEqual(Path("data/subset-1000.txt").read_text(), "1\n")
                with self.assertRaises(ValueError):
                    module.prepare(["sample.tar"], {"sample.tar": "wrong"}, {}, n=1)
                Path("sample.tar").rename("sample-00.tar")
                track_hashes = {"00/1.low.mp3": hashlib.sha256(b"abc").hexdigest()}
                module.prepare(
                    ["sample-00.tar"],
                    {"sample-00.tar": "wrong"},
                    track_hashes,
                    n=1,
                    verify_all_members=True,
                )
                import json

                manifest = json.loads(
                    Path("data/sample-1000-manifest.json").read_text()
                )
                self.assertFalse(
                    manifest["archives"]["sample-00.tar"]["archive_matches"]
                )
                track_hashes["00/2.low.mp3"] = "missing"
                with self.assertRaises(ValueError):
                    module.prepare(
                        ["sample-00.tar"],
                        {"sample-00.tar": "wrong"},
                        track_hashes,
                        n=1,
                        verify_all_members=True,
                    )
            finally:
                os.chdir(previous)
