import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cloud_prepare import download


class Response:
    def __init__(self, data=None, content=b''):
        self.data, self.content = data, content

    def raise_for_status(self):
        pass

    def json(self):
        return self.data

    def iter_content(self, size):
        yield self.content


class DownloadIntegrityTests(unittest.TestCase):
    def test_same_size_corruption_is_replaced(self):
        correct = b'verified vector bytes'
        item = dict(name='embeddings/queries.npy', size=str(len(correct)),
                    metadata={'sha256': hashlib.sha256(correct).hexdigest()},
                    mediaLink='https://storage.googleapis.com/owned-object')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / item['name']
            target.parent.mkdir()
            target.write_bytes(b'x' * len(correct))
            replies = [Response({'access_token': 'synthetic-test-token'}),
                       Response({'items': [item]}), Response(content=correct)]
            with patch('cloud_prepare.BUCKET','example-bucket'), patch('cloud_prepare.requests.get', side_effect=replies):
                download('embeddings/', root)
            self.assertEqual(target.read_bytes(), correct)

    def test_corrupt_download_does_not_replace_existing_file(self):
        correct = b'verified vector bytes'
        item = dict(name='embeddings/queries.npy', size=str(len(correct)),
                    metadata={'sha256': hashlib.sha256(correct).hexdigest()},
                    mediaLink='https://storage.googleapis.com/owned-object')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / item['name']
            target.parent.mkdir()
            previous = b'previous copy retained'
            target.write_bytes(previous)
            replies = [Response({'access_token': 'synthetic-test-token'}),
                       Response({'items': [item]}), Response(content=b'x' * len(correct))]
            with patch('cloud_prepare.BUCKET','example-bucket'), patch('cloud_prepare.requests.get', side_effect=replies):
                with self.assertRaises(AssertionError):
                    download('embeddings/', root)
            self.assertEqual(target.read_bytes(), previous)


if __name__ == '__main__':
    unittest.main()
