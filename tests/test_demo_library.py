import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fractureiq.app import demo_content


class DemoLibraryTest(unittest.TestCase):
    def test_missing_library_leaves_upload_mode_available(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            self.assertEqual(demo_content('/demo-cases', directory), (b'[]', 'application/json; charset=utf-8'))
            self.assertIsNone(demo_content('/demo-cases/assets/view-1.png', directory))

    def test_only_manifest_listed_images_are_served(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            files = {'view-1.jpg': b'test original', 'mask.png': b'test annotation', 'not-listed.png': b'test exclusion'}
            for name, content in files.items():
                (directory / name).write_bytes(content)
            payload = [{'views': [{'image': 'view-1.jpg', 'reference_mask': 'mask.png', 'thumbnail': None}]}]
            (directory / 'library.json').write_text(json.dumps(payload), encoding='utf-8')
            self.assertEqual(demo_content('/demo-cases/assets/view-1.jpg', directory), (b'test original', 'image/jpeg'))
            self.assertEqual(demo_content('/demo-cases/assets/mask.png', directory), (b'test annotation', 'image/png'))
            self.assertIsNone(demo_content('/demo-cases/assets/not-listed.png', directory))
            self.assertIsNone(demo_content('/demo-cases/assets/library.json', directory))
            self.assertIsNone(demo_content('/demo-cases/assets/../view-1.jpg', directory))


if __name__ == '__main__':
    unittest.main()
