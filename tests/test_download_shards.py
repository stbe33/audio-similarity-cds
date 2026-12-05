import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location(
    "download_shards", Path(__file__).parents[1] / "scripts/download_shards.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestShardRanges(unittest.TestCase):
    def test_resumes_exact_range(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as d:
            try:
                os.chdir(d)
                Path("data/shards").mkdir(parents=True)
                dest = Path("data/shards/raw_30s_audio-low-00.tar")
                dest.write_bytes(b"a")
                head = Mock(headers={"Content-Length": "3"})
                response = Mock(
                    status_code=206, headers={"Content-Range": "bytes 1-2/3"}
                )
                response.iter_content.return_value = [b"bc"]
                context = Mock()
                context.__enter__ = Mock(return_value=response)
                context.__exit__ = Mock(return_value=False)
                with (
                    patch.object(module.requests, "head", return_value=head),
                    patch.object(module.requests, "get", return_value=context) as get,
                ):
                    module.fetch_shard(0)
                self.assertEqual(dest.read_bytes(), b"abc")
                self.assertEqual(
                    get.call_args.kwargs["headers"], {"Range": "bytes=1-2"}
                )
            finally:
                os.chdir(previous)
