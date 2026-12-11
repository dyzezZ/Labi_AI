import base64
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from lab1 import load_image, save_image, preview_png, detect_faces_and_eyes


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((160, 240, 3), dtype=np.uint8)
        self.image[20:100, 30:200] = (32, 90, 180)

    def test_png_unicode_path(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Результат.png"
            save_image(path, self.image)
            np.testing.assert_array_equal(load_image(path), self.image)

    def test_jpg_and_bmp(self):
        with tempfile.TemporaryDirectory() as folder:
            for ext in (".jpg", ".jpeg", ".bmp"):
                with self.subTest(ext=ext):
                    path = Path(folder) / ("result" + ext)
                    save_image(path, self.image)
                    result = load_image(path)
                    self.assertEqual(result.shape, self.image.shape)

    def test_invalid_image(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.png"
            path.write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                load_image(path)

    def test_unsupported_save_format(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                save_image(Path(folder) / "result.txt", self.image)

    def test_preview_preserves_aspect_ratio(self):
        data = np.frombuffer(base64.b64decode(preview_png(self.image, 120, 100)),
                             dtype=np.uint8)
        decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (80, 120, 3))

    def test_processed_image_saved_at_original_resolution(self):
        face = cv2.CascadeClassifier(cv2.data.haarcascades +
                                     "haarcascade_frontalface_default.xml")
        eye = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        result = detect_faces_and_eyes(self.image.copy(), face, eye)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Результат.png"
            save_image(path, result)
            np.testing.assert_array_equal(load_image(path), result)
            self.assertEqual(result.shape, self.image.shape)


if __name__ == "__main__":
    unittest.main()
