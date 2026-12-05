import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audio_similarity.data.download import download_metadata


class TestDownload(unittest.TestCase):
    def test_resolves_raw_github_symlink(self):
        table = b'TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n'
        with tempfile.TemporaryDirectory() as dest:
            with patch('urllib.request.urlopen', side_effect=[io.BytesIO(b'actual.tsv'), io.BytesIO(table)]) as fetch:
                result = download_metadata(dest)
            self.assertEqual(result.read_bytes(), table)
            self.assertTrue(fetch.call_args_list[1].args[0].endswith('/actual.tsv'))

    def test_invalid_response_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as dest:
            target = Path(dest) / 'autotagging.tsv'
            target.write_text('existing')
            with patch('urllib.request.urlopen', return_value=io.BytesIO(b'bad response')):
                with self.assertRaises(ValueError):
                    download_metadata(dest)
            self.assertEqual(target.read_text(), 'existing')
