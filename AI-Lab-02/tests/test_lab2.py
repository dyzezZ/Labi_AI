import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from lab2 import ObjectDetector, load_image, save_image
from examples.generate_examples import generate


class ObjectDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.scene, cls.negative, cls.corners = generate()
        cls.detector = ObjectDetector()
        cls.detector.set_reference(cls.reference)

    def test_sift_descriptors(self):
        self.assertGreaterEqual(len(self.detector.reference_points), 8)
        self.assertEqual(self.detector.reference_descriptors.shape[1], 128)

    def test_transformed_object_detected(self):
        result = self.detector.search(self.scene)
        self.assertTrue(result.found)
        self.assertGreaterEqual(result.inliers, 8)
        error = np.linalg.norm(result.corners - self.corners, axis=1)
        self.assertLess(float(error.max()), 10)

    def test_unrelated_scene_not_detected(self):
        result = self.detector.search(self.negative)
        self.assertGreater(result.keypoints, 0)
        self.assertFalse(result.found)

    def test_blank_scene(self):
        self.assertFalse(self.detector.search(np.zeros_like(self.scene)).found)

    def test_blank_reference_rejected(self):
        with self.assertRaises(ValueError):
            ObjectDetector().set_reference(np.zeros_like(self.reference))

    def test_reference_required(self):
        with self.assertRaises(ValueError):
            ObjectDetector().search(self.scene)

    def test_overlay_options(self):
        scene_only = self.detector.search(self.scene, True, False)
        combined = self.detector.search(self.scene, True, True)
        self.assertTrue(scene_only.found)
        self.assertEqual(scene_only.image.shape, self.scene.shape)
        self.assertEqual(combined.image.shape[1],
                         self.scene.shape[1] + self.reference.shape[1])

    def test_save_unicode_path(self):
        result = self.detector.search(self.scene)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Результат.png"
            save_image(path, result.image)
            np.testing.assert_array_equal(load_image(path), result.image)


if __name__ == "__main__":
    unittest.main()
