import tempfile
import unittest
import zipfile
from pathlib import Path
from extract_data import extract_scenes


class ExtractDataTest(unittest.TestCase):
    def test_select_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'data.zip'
            with zipfile.ZipFile(archive, 'w') as f:
                f.writestr('data/nvidia/Balloon1/images/000.png', b'frame')
                f.writestr('data/iphone/paper-windmill/images/000.png', b'frame')
                f.writestr('eval_utils/nvidia_rodynrf_gt/Balloon1/test.png', b'gt')
            extract_scenes(archive, root / 'out', [('nvidia', 'Balloon1')])
            self.assertTrue((root / 'out/data/nvidia/Balloon1/.downloaded').is_file())
            self.assertFalse((root / 'out/data/iphone/paper-windmill').exists())
            self.assertTrue((root / 'out/eval_utils/nvidia_rodynrf_gt/Balloon1/test.png').is_file())

    def test_missing_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'data.zip'
            with zipfile.ZipFile(archive, 'w') as f:
                f.writestr('data/nvidia/Balloon1/images/000.png', b'frame')
            with self.assertRaises(ValueError):
                extract_scenes(archive, root / 'out', [('iphone', 'paper-windmill')])

    def test_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'data.zip'
            with zipfile.ZipFile(archive, 'w') as f:
                f.writestr('../outside', b'bad')
            with self.assertRaises(ValueError):
                extract_scenes(archive, root / 'out', [])


if __name__ == '__main__':
    unittest.main()
