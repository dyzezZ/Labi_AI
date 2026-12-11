import tempfile
import unittest
from pathlib import Path
import numpy as np
from lab3 import (ContourRecognizer, contour_vector, normalized_correlation,
                  load_image, save_image)
from examples.generate_examples import make_image, SAMPLES


class ContourTests(unittest.TestCase):
    def test_closed_vector(self):
        points = np.array([[0,0],[4,0],[4,4],[0,4]])
        v = contour_vector(points)
        self.assertEqual(len(v), 64)
        self.assertAlmostEqual(abs(v.sum()), 0.0, places=9)

    def test_invariant_translation_scale_rotation_and_start(self):
        a = np.array([[0,0],[4,0],[4,4],[0,4]], dtype=float)
        b = np.roll(a, 2, axis=0) @ np.array([[0,-1],[1,0]]) * 3 + [20,10]
        self.assertAlmostEqual(normalized_correlation(contour_vector(a), contour_vector(b)), 1.0, places=6)

    def test_samples(self):
        for name, text, mode in SAMPLES:
            with self.subTest(name=name):
                self.assertEqual(ContourRecognizer(mode).recognize(make_image(text)).text, text)

    def test_inverted_text(self):
        text = "HELLO 123"
        self.assertEqual(ContourRecognizer("Латиница + цифры").recognize(
            255-make_image(text)).text, text)

    def test_empty_image(self):
        r = ContourRecognizer("Только цифры").recognize(np.full((100, 200, 3),255,np.uint8))
        self.assertEqual(r.text, "")
        self.assertEqual(r.scores, [])

    def test_image_save(self):
        image = make_image("123")
        result = ContourRecognizer("Только цифры").recognize(image)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"Контуры.png"
            save_image(p,result.image)
            np.testing.assert_array_equal(load_image(p),result.image)

    def test_adaptive_threshold(self):
        r = ContourRecognizer("Только цифры").recognize(make_image("12345"), adaptive=True)
        self.assertEqual(r.text, "12345")


if __name__ == "__main__":
    unittest.main()
