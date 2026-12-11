"""Лабораторная работа № 3 — распознавание текста контурным анализом."""
from dataclasses import dataclass
from pathlib import Path
import base64
import string
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
FONT_DIR = BASE / "fonts"
POINTS = 64
RUSSIAN = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
PUNCT = ".,:;!?()-"
AUTO_MODE = "Автоматически (русский / английский)"
ALPHABETS = {
    "Кириллица + цифры": RUSSIAN + RUSSIAN.lower() + string.digits + PUNCT,
    "Латиница + цифры": string.ascii_letters + string.digits + PUNCT,
    "Только цифры": string.digits,
    "Кириллица + латиница + цифры": RUSSIAN + RUSSIAN.lower() + string.ascii_letters + string.digits + PUNCT,
}


@dataclass
class Glyph:
    fft: np.ndarray
    norm: float
    mask: np.ndarray
    ink: int
    aspect: float
    holes: int
    components: int


@dataclass
class Recognition:
    text: str
    image: np.ndarray
    binary: np.ndarray
    scores: list[float]


def contour_vector(contour, length=POINTS):
    """Равномерная интерполяция замкнутого контура по длине дуги."""
    p = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(p) < 2:
        raise ValueError("Недостаточно точек контура")
    # Одинаковое направление обхода; координата Y изображения направлена вниз.
    p = p[:, 0] - 1j * p[:, 1]
    closed = np.r_[p, p[0]]
    lengths = np.abs(np.diff(closed))
    valid = np.r_[True, lengths > 1e-10]
    closed = closed[valid]
    arc = np.r_[0., np.cumsum(np.abs(np.diff(closed)))]
    if arc[-1] < 1e-10:
        raise ValueError("Вырожденный контур")
    t = np.linspace(0, arc[-1], length, endpoint=False)
    z = np.interp(t, arc, closed.real) + 1j * np.interp(t, arc, closed.imag)
    return np.diff(np.r_[z, z[0]])


def normalized_correlation(a, b):
    """Максимальный модуль NSP по циклическим сдвигам (через FFT)."""
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm <= 1e-12:
        return 0.
    corr = np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b))) / norm
    return float(np.clip(np.abs(corr).max(), 0, 1))


def describe(mask):
    """Комплексный контур плюс структурные признаки символа."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("Пустой символ")
    mask = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = mask.shape
    # Дополнительное масштабирование даёт корректные контуры даже для точек.
    normalized = cv2.resize(mask, (48, 64), interpolation=cv2.INTER_LINEAR)
    normalized = (normalized >= 128).astype(np.uint8)*255
    contours, hierarchy = cv2.findContours(normalized, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    tree = hierarchy[0]
    external = [c for c, row in zip(contours, tree) if row[3] < 0]
    largest = max(external, key=cv2.contourArea)
    vector = contour_vector(largest)
    return Glyph(np.fft.fft(vector), float(np.linalg.norm(vector)),
                 (normalized > 0).ravel(), int(np.count_nonzero(normalized)),
                 w / h, sum(row[3] >= 0 for row in tree), len(external))


def glyph_image(char, font):
    box = font.getbbox(char)
    w, h = max(1, box[2]-box[0]), max(1, box[3]-box[1])
    image = Image.new("L", (w+8, h+8), 0)
    ImageDraw.Draw(image).text((4-box[0], 4-box[1]), char, font=font, fill=255)
    return (np.asarray(image) > 127).astype(np.uint8)*255


def binarize(image, adaptive=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    border = np.r_[gray[0], gray[-1], gray[:, 0], gray[:, -1]]
    # Белые символы на чёрном фоне и чёрные на белом.
    if np.median(border) < 128:
        gray = 255-gray
    if adaptive:
        block = min(35, min(gray.shape) // 2 * 2 - 1)
        if block >= 3:
            return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY_INV, block, 8)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def runs(values):
    """Непрерывные интервалы ненулевой проекции."""
    indices = np.flatnonzero(np.diff(np.r_[False, values > 0, False]))
    return [(int(a), int(b)) for a, b in indices.reshape(-1, 2)]


def segment(binary):
    """Строки по горизонтальной, символы по вертикальной проекции."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    heights = [h for x, y, w, h, area in stats[1:] if h >= 4 and area >= 8]
    typical = float(np.median(heights)) if heights else 10.
    # Склеиваем небольшой вертикальный разрыв между буквой и диакритикой.
    bands = []
    for y0, y1 in runs(np.count_nonzero(binary, axis=1)):
        if bands and y0-bands[-1][1] <= max(2, 0.26*typical):
            bands[-1] = (bands[-1][0], y1)
        else:
            bands.append((y0, y1))
    lines = []
    for y0, y1 in bands:
        region = binary[y0:y1]
        _, _, parts, _ = cv2.connectedComponentsWithStats(region)
        boxes = [(int(x), int(y)+y0, int(w), int(h))
                 for x,y,w,h,area in parts[1:] if area >= 3]
        # Диакритические знаки и точки объединяются с основной частью буквы,
        # но соседние буквы с пересекающимися проекциями остаются раздельными.
        changed = True
        while changed:
            changed = False
            for i, a in enumerate(boxes):
                for j in range(i+1, len(boxes)):
                    b = boxes[j]
                    ix = min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0])
                    iy = min(a[1]+a[3], b[1]+b[3])-max(a[1], b[1])
                    if ix >= 0.25*min(a[2],b[2]) and iy <= 0 and -iy <= 0.4*typical:
                        x, y = min(a[0], b[0]), min(a[1], b[1])
                        boxes[i] = (x,y,max(a[0]+a[2],b[0]+b[2])-x,
                                    max(a[1]+a[3],b[1]+b[3])-y)
                        boxes.pop(j)
                        changed = True
                        break
                if changed:
                    break
        boxes.sort(key=lambda box: box[0])
        if boxes:
            lines.append(boxes)
    return lines


class ContourRecognizer:
    def __init__(self, mode="Кириллица + цифры", extra_fonts=()):
        self.auto_models = None
        if mode == AUTO_MODE:
            self.auto_models = [
                ContourRecognizer("Кириллица + цифры", extra_fonts),
                ContourRecognizer("Латиница + цифры", extra_fonts)
            ]
            return
        chars = list(dict.fromkeys(ALPHABETS[mode]))
        self.labels = []
        descriptors = []
        paths = sorted(FONT_DIR.glob("*.ttf")) + list(map(Path, extra_fonts))
        for path in paths:
            for size in (20, 24, 30, 36, 44, 55, 64, 72, 80):
                font = ImageFont.truetype(str(path), size)
                for char in chars:
                    try:
                        descriptor = describe(glyph_image(char, font))
                    except (ValueError, cv2.error):
                        continue
                    self.labels.append(char)
                    descriptors.append(descriptor)
        if not descriptors:
            raise RuntimeError("Не удалось создать шаблоны символов.")
        self.fft = np.asarray([d.fft for d in descriptors])
        self.norms = np.asarray([d.norm for d in descriptors])
        self.masks = np.asarray([d.mask for d in descriptors])
        self.ink = np.asarray([d.ink for d in descriptors])
        self.aspects = np.asarray([d.aspect for d in descriptors])
        self.holes = np.asarray([d.holes for d in descriptors])
        self.components = np.asarray([d.components for d in descriptors])

    def classify(self, mask):
        g = describe(mask)
        corr = np.fft.ifft(g.fft * np.conj(self.fft), axis=1) / (
            np.maximum(self.norms * g.norm, 1e-12)[:, None])
        # Модуль NSP инвариантен к повороту; действительная часть учитывает
        # ориентацию текста, чтобы не путать, например, 6 и 9.
        invariant = np.abs(corr).max(axis=1)
        directed = np.maximum(0, corr.real.max(axis=1))
        overlap = np.count_nonzero(self.masks & g.mask, axis=1)
        iou = overlap / np.maximum(self.ink + g.ink - overlap, 1)
        aspect = np.exp(-np.abs(np.log(self.aspects / g.aspect)))
        scores = (0.26*invariant + 0.24*directed + 0.40*iou + 0.10*aspect
                  - 0.13*np.abs(self.holes-g.holes)
                  - 0.08*np.abs(self.components-g.components))
        best = int(np.argmax(scores))
        score = float(np.clip(scores[best], 0, 1))
        return self.labels[best] if score >= 0.56 else "?", score

    def recognize(self, image, adaptive=False):
        if self.auto_models is not None:
            results = [model.recognize(image, adaptive) for model in self.auto_models]
            # Выбираем алфавит для изображения целиком, не смешивая похожие
            # русские и английские буквы по отдельности.
            def quality(r):
                return (float(np.mean(r.scores)) - 0.3*r.text.count("?") /
                        max(1,len(r.scores))) if r.scores else -1
            return max(results, key=quality)
        binary = binarize(image, adaptive)
        overlay = image.copy()
        result = []
        scores = []
        for boxes in segment(binary):
            heights = [h for x,y,w,h in boxes]
            typical_height = float(np.median(heights))
            # Буквы Ы/ы состоят из двух горизонтально разнесённых компонент.
            # Объединяем только близкие компоненты, если их общий шаблон подходит.
            merged = []
            i = 0
            while i < len(boxes):
                a = boxes[i]
                if i+1 < len(boxes):
                    b = boxes[i+1]
                    x = a[0]
                    y = min(a[1], b[1])
                    w = b[0]+b[2]-x
                    h = max(a[1]+a[3], b[1]+b[3])-y
                    gap = b[0]-a[0]-a[2]
                    if (gap <= 0.18*typical_height and 0.6 <= w/h <= 1.65
                            and b[3] >= 0.6*a[3]):
                        try:
                            joined, score = self.classify(binary[y:y+h, x:x+w])
                            _, score_a = self.classify(binary[a[1]:a[1]+a[3], a[0]:a[0]+a[2]])
                            _, score_b = self.classify(binary[b[1]:b[1]+b[3], b[0]:b[0]+b[2]])
                            if joined in "Ыы" and score >= 0.78 and score >= (score_a+score_b)/2-0.025:
                                merged.append((x,y,w,h))
                                i += 2
                                continue
                        except (ValueError, cv2.error):
                            pass
                merged.append(a)
                i += 1
            boxes = merged
            # Пробелы восстанавливаются по увеличенному межсимвольному интервалу.
            gaps = [b[0] - a[0]-a[2] for a,b in zip(boxes, boxes[1:])]
            small_gaps = [g for g in gaps if g < 0.35*typical_height]
            gap_threshold = max(0.32*typical_height,
                                1.8*(float(np.median(small_gaps)) if small_gaps else 1))
            line = ""
            previous = None
            for x,y,w,h in boxes:
                if previous is not None and x-previous > gap_threshold:
                    line += " "
                previous = x+w
                try:
                    char, score = self.classify(binary[y:y+h, x:x+w])
                except (ValueError, cv2.error):
                    char, score = "?", 0.
                line += char
                scores.append(score)
                color = (0, 180, 0) if score >= 0.70 else (20, 120, 245)
                cv2.rectangle(overlay, (x, y), (x+w-1, y+h-1), color, 1)
                # Рисуем фактические границы символов, включая внутренние отверстия.
                contours, _ = cv2.findContours(binary[y:y+h, x:x+w],
                                               cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay[y:y+h, x:x+w], contours, -1, color, 1)
            result.append(line)
        return Recognition("\n".join(result), overlay, binary, scores)


def load_image(path):
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8),
                       cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Не удалось прочитать изображение.")
    return img


def save_image(path, img):
    suffix = Path(path).suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".bmp"):
        raise ValueError("Выберите PNG, JPEG или BMP.")
    ok, buf = cv2.imencode(suffix, img)
    if not ok:
        raise ValueError("Не удалось сохранить изображение.")
    Path(path).write_bytes(buf.tobytes())


def preview(image, width, height):
    h,w=image.shape[:2]
    scale=min(max(1,width)/w,max(1,height)/h,1)
    if scale < 1:
        image=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),
                         interpolation=cv2.INTER_AREA)
    ok, data=cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Ошибка предпросмотра.")
    return base64.b64encode(data.tobytes()).decode("ascii")


class App:
    def __init__(self, root):
        self.root = root
        self.image = self.result = None
        self.recognizer = None
        self.recognizer_key = None
        self.extra_fonts = []
        self.photo = None
        self.resize_job = None
        self.filename = "text"
        root.title("Лабораторная работа № 3 — распознавание текста")
        root.geometry("1160x740")
        root.minsize(1000, 520)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#F0F3F8")
        style.configure("TLabel", background="#F0F3F8", foreground="#24334A",
                        font=("Segoe UI", 10))
        style.configure("Heading.TLabel", font=("Segoe UI", 19, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=(9, 7))
        style.configure("TCheckbutton", background="#F0F3F8", font=("Segoe UI", 10))

        panel = ttk.Frame(root, padding=16)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Распознавание текста", style="Heading.TLabel").pack(anchor="w")
        ttk.Label(panel, text="Контурный анализ • комплексные векторы • сравнение шаблонов").pack(
            anchor="w", pady=(3, 10))
        bar = ttk.Frame(panel)
        bar.pack(fill="x")
        ttk.Button(bar, text="Открыть изображение", command=self.open).pack(side="left", padx=(0, 6))
        self.rec_button = ttk.Button(bar, text="Распознать", command=self.recognize,
                                     state="disabled")
        self.rec_button.pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="Добавить шрифт", command=self.add_font).pack(side="left", padx=(0, 6))
        self.save_image_button = ttk.Button(bar, text="Сохранить контуры", command=self.save_overlay,
                                            state="disabled")
        self.save_image_button.pack(side="right", padx=(6, 0))
        self.save_text_button = ttk.Button(bar, text="Сохранить текст", command=self.save_text,
                                           state="disabled")
        self.save_text_button.pack(side="right")

        settings = ttk.Frame(panel)
        settings.pack(fill="x", pady=(12, 8))
        ttk.Label(settings, text="Алфавит:").pack(side="left", padx=(0, 6))
        self.mode = tk.StringVar(value=AUTO_MODE)
        comb = ttk.Combobox(settings, textvariable=self.mode, values=[AUTO_MODE] + list(ALPHABETS),
                            state="readonly", width=33)
        comb.pack(side="left", padx=(0, 14))
        comb.bind("<<ComboboxSelected>>", lambda _: self.recognize())
        self.adaptive = tk.BooleanVar(value=False)
        ttk.Checkbutton(settings, text="Адаптивная бинаризация", variable=self.adaptive,
                        command=self.recognize).pack(side="left")
        self.view = tk.StringVar(value="Контуры")
        ttk.Label(settings, text="Просмотр:").pack(side="left", padx=(16, 3))
        views = ttk.Combobox(settings, textvariable=self.view,
                             values=["Исходное", "Контуры", "Бинарное"], state="readonly", width=12)
        views.pack(side="left")
        views.bind("<<ComboboxSelected>>", lambda _: self.refresh())

        panes = ttk.Frame(panel)
        panes.pack(fill="both", expand=True)
        panes.columnconfigure(0, weight=3, uniform="p")
        panes.columnconfigure(1, weight=2, uniform="p")
        panes.rowconfigure(1, weight=1)
        ttk.Label(panes, text="Изображение").grid(row=0, column=0, sticky="w", pady=(0, 5))
        ttk.Label(panes, text="Распознанный текст").grid(row=0, column=1, sticky="w",
                                                       padx=(12, 0), pady=(0, 5))
        self.canvas = tk.Canvas(panes, background="#192333", highlightthickness=0, width=1, height=1)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.canvas.bind("<Configure>", self.schedule)
        text_panel = ttk.Frame(panes)
        text_panel.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        self.text = tk.Text(text_panel, wrap="word", font=("Segoe UI", 13), undo=True,
                            padx=12, pady=12, relief="flat", height=5, width=12)
        scroll = ttk.Scrollbar(text_panel, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.text.pack(fill="both", expand=True)
        self.copy_button = ttk.Button(text_panel, text="Копировать текст", command=self.copy_text,
                                      state="disabled")
        self.copy_button.pack(anchor="e", pady=(8, 0))
        self.status = tk.StringVar(value="Откройте изображение с печатным текстом.")
        ttk.Label(panel, textvariable=self.status, wraplength=950).pack(anchor="w", pady=(8, 0))

    def schedule(self, event=None):
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after_idle(self.on_resize)

    def on_resize(self):
        self.resize_job = None
        self.refresh()

    def refresh(self):
        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        image = self.image
        if self.result is not None:
            if self.view.get() == "Контуры":
                image = self.result.image
            elif self.view.get() == "Бинарное":
                image = self.result.binary
        if image is None:
            self.canvas.create_text(w/2,h/2,text="Откройте изображение",
                                    fill="#BCCBDD",font=("Segoe UI",12))
        else:
            self.photo = tk.PhotoImage(data=preview(image, w-12, h-12))
            self.canvas.create_image(w/2,h/2,image=self.photo)

    def open(self):
        path = filedialog.askopenfilename(parent=self.root, title="Открыть изображение",
            filetypes=[("Изображения","*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                       ("Все файлы","*.*")])
        if not path:
            return
        try:
            self.image = load_image(path)
            self.filename = Path(path).stem
            self.result = None
            self.text.delete("1.0", "end")
            for button in (self.save_image_button, self.save_text_button, self.copy_button):
                button.configure(state="disabled")
            self.rec_button.configure(state="normal")
            self.recognize()
        except (OSError, ValueError, cv2.error, tk.TclError) as error:
            messagebox.showerror("Ошибка", str(error), parent=self.root)

    def add_font(self):
        path = filedialog.askopenfilename(parent=self.root, title="Выберите шрифт",
            filetypes=[("Шрифты","*.ttf *.otf"),("Все файлы","*.*")])
        if path:
            try:
                ImageFont.truetype(path, 80)
                if path not in self.extra_fonts:
                    self.extra_fonts.append(path)
                self.status.set(f"Добавлен шрифт: {Path(path).name}")
                self.recognize()
            except (OSError, ValueError) as error:
                messagebox.showerror("Ошибка шрифта", str(error), parent=self.root)

    def recognize(self):
        if self.image is None:
            return
        self.status.set("Распознавание…")
        self.root.update_idletasks()
        try:
            key = (self.mode.get(), tuple(self.extra_fonts))
            if key != self.recognizer_key:
                self.recognizer = ContourRecognizer(key[0], key[1])
                self.recognizer_key = key
            self.result = self.recognizer.recognize(self.image, self.adaptive.get())
            self.text.delete("1.0", "end")
            self.text.insert("1.0", self.result.text)
            self.view.set("Контуры")
            self.refresh()
            mean = np.mean(self.result.scores) if self.result.scores else 0
            self.status.set(f"Символов: {len(self.result.scores)} • "
                            f"Средняя мера сходства: {mean:.0%} • "
                            "Зелёный: сходство ≥ 70%, оранжевый: ниже.")
            for button in (self.save_image_button, self.save_text_button, self.copy_button):
                button.configure(state="normal")
        except (RuntimeError, ValueError, OSError, cv2.error, tk.TclError) as error:
            self.status.set("Распознавание не выполнено.")
            messagebox.showerror("Ошибка распознавания", str(error), parent=self.root)

    def copy_text(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.text.get("1.0","end-1c"))

    def save_text(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="Сохранить текст",
            initialfile=self.filename+".txt", defaultextension=".txt",
            filetypes=[("Текст UTF-8","*.txt")])
        if path:
            try:
                Path(path).write_text(self.text.get("1.0","end-1c"), encoding="utf-8")
                self.status.set(f"Сохранено: {Path(path).name}")
            except OSError as error:
                messagebox.showerror("Ошибка записи",str(error),parent=self.root)

    def save_overlay(self):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="Сохранить контуры",
            initialfile=self.filename+"_contours.png", defaultextension=".png",
            filetypes=[("PNG","*.png"),("JPEG","*.jpg *.jpeg"),("BMP","*.bmp")])
        if path:
            try:
                save_image(path, self.result.image)
                self.status.set(f"Сохранено: {Path(path).name}")
            except (OSError, ValueError, cv2.error) as error:
                messagebox.showerror("Ошибка записи",str(error),parent=self.root)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
