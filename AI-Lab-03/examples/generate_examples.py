"""Создаёт воспроизводимые примеры печатного текста."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab3 import FONT_DIR, ContourRecognizer, save_image

SAMPLES = [
    ("russian", "ПРИВЕТ МИР 123\nКонтурный анализ", "Кириллица + цифры"),
    ("english", "HELLO WORLD 123\nContour Analysis", "Латиница + цифры"),
    ("digits", "0123456789", "Только цифры"),
]


def make_image(text, size=55, font_name="DejaVuSans.ttf"):
    font = ImageFont.truetype(str(FONT_DIR/font_name), size)
    image = Image.new("RGB", (850, 200), "white")
    ImageDraw.Draw(image).multiline_text((25, 20), text, font=font, fill="black", spacing=14)
    return np.asarray(image)[:, :, ::-1].copy()


if __name__ == "__main__":
    folder = Path(__file__).parent
    for name, text, mode in SAMPLES:
        image = make_image(text)
        result = ContourRecognizer(mode).recognize(image)
        print(name,repr(result.text))
        save_image(folder/(name+".png"), image)
        save_image(folder/(name+"_result.png"), result.image)
        (folder/(name+"_result.txt")).write_text(result.text, encoding="utf-8")
