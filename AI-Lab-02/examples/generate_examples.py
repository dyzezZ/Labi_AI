"""Создаёт оригинальные тестовые изображения без внешних фотографий."""
from pathlib import Path
import cv2
import numpy as np


def generate():
    rng = np.random.default_rng(42)
    ref = np.full((300, 450, 3), (240, 240, 231), dtype=np.uint8)
    cv2.rectangle(ref, (7, 7), (442, 292), (65, 75, 110), 4)
    for i in range(90):
        x, y = rng.integers([18, 18], [430, 280])
        color = tuple(int(v) for v in rng.integers(10, 220, 3))
        if i % 2:
            cv2.circle(ref, (int(x), int(y)), int(rng.integers(3, 10)), color, -1)
        else:
            cv2.line(ref, (int(x), int(y)), (int(x+12), int(y+7)), color, 2)
    cv2.rectangle(ref, (35, 83), (415, 215), (220, 235, 248), -1)
    cv2.putText(ref, "SIFT 2026", (52, 141), cv2.FONT_HERSHEY_DUPLEX, 2, (25, 30, 65), 4)
    cv2.putText(ref, "OBJECT 02", (88, 192), cv2.FONT_HERSHEY_DUPLEX, 1.15, (20, 80, 145), 2)
    scene = np.full((520, 800, 3), (57, 76, 86), dtype=np.uint8)
    for i in range(70):
        x, y = rng.integers([0, 0], [800, 520])
        cv2.circle(scene, (int(x), int(y)), int(rng.integers(3, 18)),
                   (65, 82, 95), -1)
    no_object = scene.copy()
    cv2.rectangle(no_object, (80, 90), (640, 430), (170, 140, 110), -1)
    for i in range(90):
        x, y = rng.integers([90, 100], [625, 414])
        color = tuple(int(v) for v in rng.integers(10, 230, 3))
        cv2.rectangle(no_object, (int(x), int(y)), (int(x+9), int(y+14)), color, 2)
    cv2.putText(no_object, "DIFFERENT SCENE", (105, 250),
                cv2.FONT_HERSHEY_DUPLEX, 1.4, (12, 12, 12), 3)
    src = np.float32([[0, 0], [449, 0], [449, 299], [0, 299]])
    dst = np.float32([[190, 130], [640, 75], [670, 380], [225, 430]])
    homography = cv2.getPerspectiveTransform(src, dst)
    transformed = cv2.warpPerspective(ref, homography, (800, 520))
    mask = cv2.warpPerspective(np.full(ref.shape[:2], 255, np.uint8),
                              homography, (800, 520))
    scene[mask > 0] = transformed[mask > 0]
    return ref, scene, no_object, dst


if __name__ == "__main__":
    folder = Path(__file__).parent
    for name, image in zip(("reference.png", "scene.png", "negative.png"), generate()[:3]):
        cv2.imwrite(str(folder / name), image)
