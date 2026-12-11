import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from lab1 import detect_faces_and_eyes, find_eyes, same_face


class DetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.face = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        cls.eye = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

    def test_cascades_loaded(self):
        self.assertFalse(self.face.empty())
        self.assertFalse(self.eye.empty())

    def test_blank_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch.object(cv2, "putText", wraps=cv2.putText) as count:
            detect_faces_and_eyes(frame, self.face, self.eye)
        self.assertEqual(count.call_args.args[1], "Faces: 0")

    def test_duplicate_face(self):
        self.assertTrue(same_face((358, 203, 472, 472), (427, 443, 364, 364)))

    def test_separate_faces(self):
        self.assertFalse(same_face((10, 10, 120, 120), (200, 10, 120, 120)))

    def test_eye_geometry(self):
        eye = Mock()
        # Координаты внутри ROI: два корректных глаза, один дубликат и нос.
        eye.detectMultiScale3.return_value = (
            [(25, 30, 30, 30), (95, 30, 30, 30), (24, 31, 30, 30),
             (69, 65, 30, 30)],
            [1, 1, 1, 1], [6.0, 5.0, 3.0, 9.0]
        )
        gray = np.zeros((200, 200), dtype=np.uint8)
        result = find_eyes(gray, (0, 0, 200, 200), eye)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], (41, 50, 30, 30))
        self.assertEqual(result[1], (111, 50, 30, 30))

    def test_duplicate_detections_suppressed(self):
        face = Mock()
        face.detectMultiScale3.return_value = (
            [(20, 20, 200, 200), (35, 100, 160, 160),
             (300, 20, 200, 200)],
            [1, 1, 1], [8.0, 2.0, 7.0]
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch("lab1.find_eyes", return_value=[]), \
                patch.object(cv2, "putText", wraps=cv2.putText) as count:
            detect_faces_and_eyes(frame, face, self.eye)
        self.assertEqual(count.call_args.args[1], "Faces: 2")


if __name__ == "__main__":
    unittest.main()
