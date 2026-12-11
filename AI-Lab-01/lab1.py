"""Лабораторная работа № 1. Обнаружение лиц и глаз на фото и в видеопотоке."""

import base64
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np


def find_eyes(gray, face, eye_cascade):
    """Ищет не более одного глаза в каждой половине верхней части лица."""
    x, y, w, h = map(int, face)
    top = int(0.10 * h)
    bottom = int(0.65 * h)
    margin = int(0.08 * w)
    roi = gray[y + top:y + bottom, x + margin:x + w - margin]

    eyes, _, weights = eye_cascade.detectMultiScale3(
        roi, scaleFactor=1.08, minNeighbors=3,
        minSize=(max(15, int(w * 0.10)), max(15, int(h * 0.10))),
        maxSize=(int(w * 0.36), int(h * 0.36)),
        outputRejectLevels=True
    )

    best = [None, None]
    for rect, weight in zip(eyes, weights):
        ex, ey, ew, eh = map(int, rect)
        ex += margin
        ey += top
        cx = (ex + ew / 2) / w
        cy = (ey + eh / 2) / h

        # Центр глаза должен находиться на уровне глаз, а не носа или рта.
        if not 0.18 <= cy <= 0.49:
            continue
        if 0.13 <= cx <= 0.48:
            side = 0
        elif 0.52 <= cx <= 0.87:
            side = 1
        else:
            continue

        candidate = (float(weight), (x + ex, y + ey, ew, eh))
        if best[side] is None or candidate[0] > best[side][0]:
            best[side] = candidate

    # Если найденная пара неправдоподобна, оставляем более уверенный результат.
    if all(item is not None for item in best):
        left, right = best
        lrect, rrect = left[1], right[1]
        lcy = lrect[1] + lrect[3] / 2
        rcy = rrect[1] + rrect[3] / 2
        lcx = lrect[0] + lrect[2] / 2
        rcx = rrect[0] + rrect[2] / 2
        if abs(lcy - rcy) > 0.16 * h or rcx - lcx < 0.22 * w:
            best[0 if left[0] < right[0] else 1] = None

    return [item[1] for item in best if item is not None]


def same_face(first, second):
    """Проверяет, не являются ли два пересекающихся прямоугольника одним лицом."""
    x1, y1, w1, h1 = map(int, first)
    x2, y2, w2, h2 = map(int, second)
    iw = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    ih = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    intersection = iw * ih
    return intersection / min(w1 * h1, w2 * h2) >= 0.50


def detect_faces_and_eyes(frame, face_cascade, eye_cascade):
    """Находит лица и глаза, удаляя дублирующиеся обнаружения."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces, _, weights = face_cascade.detectMultiScale3(
        gray, scaleFactor=1.08, minNeighbors=7, minSize=(60, 60),
        outputRejectLevels=True
    )

    candidates = []
    for rect, weight in zip(faces, weights):
        eyes = find_eyes(gray, rect, eye_cascade)
        candidates.append((tuple(map(int, rect)), float(weight), eyes))

    # При пересечении предпочтение отдаём лицу с правдоподобной парой глаз
    # и более высокой уверенностью каскада.
    candidates.sort(key=lambda c: (len(c[2]) == 2, c[1]), reverse=True)
    accepted = []
    for rect, weight, eyes in candidates:
        if any(same_face(rect, previous[0]) for previous in accepted):
            continue
        accepted.append((rect, eyes))

    for (x, y, w, h), eyes in accepted:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        for ex, ey, ew, eh in eyes:
            cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

    cv2.putText(frame, f"Faces: {len(accepted)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return frame


def open_camera():
    """Пробует доступные способы подключения к основной камере."""
    backends = (
        [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "Media Foundation"),
         (cv2.CAP_ANY, "Auto")]
        if sys.platform == "win32" else [(cv2.CAP_ANY, "Auto")]
    )

    for backend, name in backends:
        print(f"Подключение к камере: {name}...", flush=True)
        camera = cv2.VideoCapture(0, backend)
        if camera.isOpened():
            for _ in range(10):
                success, frame = camera.read()
                if success and frame is not None and frame.size:
                    print(f"Камера подключена ({name}).", flush=True)
                    return camera, frame
        camera.release()
    return None, None


def load_image(path):
    """Читает фотографию, в том числе из пути с кириллицей."""
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    if not data.size:
        raise ValueError("Файл изображения пуст.")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Не удалось прочитать изображение. Проверьте формат файла.")
    return image


def save_image(path, image):
    """Сохраняет обработанное изображение в исходном разрешении."""
    suffix = Path(path).suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".bmp"):
        raise ValueError("Выберите формат PNG, JPG или BMP.")
    success, data = cv2.imencode(suffix, image)
    if not success:
        raise ValueError("Не удалось закодировать изображение.")
    Path(path).write_bytes(data.tobytes())


def preview_png(image, width, height):
    """Готовит пропорционально уменьшенное изображение для интерфейса."""
    h, w = image.shape[:2]
    scale = min(max(1, width) / w, max(1, height) / h, 1)
    if scale < 1:
        image = cv2.resize(
            image, (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA
        )
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Не удалось подготовить предпросмотр.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


class LabApp:
    def __init__(self, root, face_cascade, eye_cascade):
        self.root = root
        self.face_cascade = face_cascade
        self.eye_cascade = eye_cascade
        self.camera = None
        self.timer = None
        self.original = None
        self.result = None
        self.source_name = "result"
        self.preview_images = {}
        self.resize_timer = None

        root.title("Лабораторная работа № 1 — обнаружение лиц и глаз")
        root.geometry("1160x720")
        root.minsize(960, 470)
        root.configure(background="#F0F3F8")
        root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#F0F3F8")
        style.configure("TLabel", background="#F0F3F8", foreground="#253347",
                        font=("Segoe UI", 10))
        style.configure("Heading.TLabel", font=("Segoe UI", 19, "bold"))
        style.configure("Subheading.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 8))
        style.configure("Accent.TButton", background="#1765CC", foreground="white")
        style.map("Accent.TButton", background=[("disabled", "#A8BBD3"),
                                               ("active", "#1256B3")])

        main = ttk.Frame(root, padding=18)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="Обнаружение лиц и глаз",
                  style="Heading.TLabel").pack(anchor="w")
        ttk.Label(main, text="OpenCV • каскады Хаара • лабораторная работа № 1").pack(
            anchor="w", pady=(3, 14))

        toolbar = ttk.Frame(main)
        toolbar.pack(fill="x", pady=(0, 14))
        self.photo_button = ttk.Button(toolbar, text="Открыть изображение",
                                       command=self.choose_image)
        self.photo_button.pack(side="left", padx=(0, 8))
        self.camera_button = ttk.Button(toolbar, text="Включить веб-камеру",
                                        command=self.start_camera)
        self.camera_button.pack(side="left", padx=(0, 8))
        self.stop_button = ttk.Button(toolbar, text="Остановить камеру",
                                      command=self.stop_camera, state="disabled")
        self.stop_button.pack(side="left", padx=(0, 8))
        self.save_button = ttk.Button(toolbar, text="Сохранить результат",
                                      style="Accent.TButton", state="disabled",
                                      command=self.choose_save)
        self.save_button.pack(side="right")

        panels = ttk.Frame(main)
        panels.pack(fill="both", expand=True)
        panels.columnconfigure(0, weight=1, uniform="panels")
        panels.columnconfigure(1, weight=1, uniform="panels")
        panels.rowconfigure(0, weight=1)
        self.original_canvas = self.make_panel(panels, 0, "Исходное изображение",
                                               "Откройте фото или включите камеру")
        self.result_canvas = self.make_panel(panels, 1, "Результат обработки",
                                             "Здесь появится результат")

        footer = ttk.Frame(main)
        footer.pack(fill="x", pady=(12, 0))
        self.status = tk.StringVar(value="Готово к работе.")
        ttk.Label(footer, textvariable=self.status, wraplength=680).pack(
            side="left", fill="x", expand=True)
        legend = ttk.Frame(footer)
        legend.pack(side="right")
        tk.Label(legend, text="■ Лицо", foreground="#1765CC", background="#F0F3F8",
                 font=("Segoe UI", 10)).pack(side="left", padx=8)
        tk.Label(legend, text="■ Глаз", foreground="#168843", background="#F0F3F8",
                 font=("Segoe UI", 10)).pack(side="left")

    def make_panel(self, parent, column, heading, placeholder):
        panel = ttk.Frame(parent)
        panel.grid(row=0, column=column, sticky="nsew",
                   padx=(0, 8) if column == 0 else (8, 0))
        ttk.Label(panel, text=heading, style="Subheading.TLabel").pack(
            anchor="w", pady=(0, 8))
        canvas = tk.Canvas(panel, background="#192333", highlightthickness=0,
                           width=1, height=1)
        canvas.pack(fill="both", expand=True)
        canvas.placeholder = placeholder
        canvas.bind("<Configure>", self.schedule_preview)
        return canvas

    def schedule_preview(self, event=None):
        if self.resize_timer is not None:
            self.root.after_cancel(self.resize_timer)
        self.resize_timer = self.root.after_idle(self.on_resize)

    def on_resize(self):
        self.resize_timer = None
        self.refresh_preview()

    def refresh_preview(self):
        self.draw(self.original_canvas, self.original)
        self.draw(self.result_canvas, self.result)

    def draw(self, canvas, image):
        width, height = canvas.winfo_width(), canvas.winfo_height()
        canvas.delete("all")
        if image is None:
            canvas.create_text(width / 2, height / 2, text=canvas.placeholder,
                               fill="#B5C4D5", font=("Segoe UI", 11),
                               width=max(100, width - 32))
            return
        photo = tk.PhotoImage(data=preview_png(image, width - 16, height - 16))
        self.preview_images[canvas] = photo
        canvas.create_image(width / 2, height / 2, image=photo, anchor="center")

    def process(self, frame):
        self.original = frame.copy()
        self.result = detect_faces_and_eyes(
            frame.copy(), self.face_cascade, self.eye_cascade
        )
        self.save_button.configure(state="normal")
        self.refresh_preview()

    def choose_image(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="Выберите изображение",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                       ("Все файлы", "*.*")]
        )
        if not path:
            return

        try:
            frame = load_image(path)
            self.stop_camera()
            self.source_name = Path(path).stem
            self.process(frame)
            h, w = frame.shape[:2]
            self.status.set(f"Фото: {Path(path).name} • {w} × {h} пикселей")
        except (OSError, ValueError, cv2.error, tk.TclError) as error:
            messagebox.showerror("Ошибка обработки", str(error), parent=self.root)

    def start_camera(self):
        if self.camera is not None:
            return
        self.status.set("Подключение к веб-камере…")
        self.camera_button.configure(state="disabled")
        self.root.update_idletasks()
        try:
            self.camera, frame = open_camera()
            if self.camera is None:
                raise RuntimeError("Не удалось подключиться к веб-камере. "
                                   "Проверьте разрешения Windows и другие приложения.")
            self.source_name = "camera"
            self.stop_button.configure(state="normal")
            self.process(frame)
            self.status.set("Веб-камера активна. Можно сохранить текущий кадр.")
            self.timer = self.root.after(30, self.update_camera)
        except (RuntimeError, ValueError, cv2.error, tk.TclError) as error:
            self.stop_camera()
            self.status.set("Веб-камера недоступна.")
            messagebox.showerror("Ошибка подключения", str(error), parent=self.root)

    def update_camera(self):
        self.timer = None
        if self.camera is None:
            return
        try:
            success, frame = self.camera.read()
            if not success or frame is None or not frame.size:
                raise RuntimeError("Не удалось получить следующий кадр.")
            self.process(frame)
            self.timer = self.root.after(30, self.update_camera)
        except (RuntimeError, ValueError, cv2.error, tk.TclError) as error:
            self.stop_camera()
            self.status.set("Получение видеопотока остановлено.")
            messagebox.showerror("Ошибка камеры", str(error), parent=self.root)

    def stop_camera(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
            self.status.set("Веб-камера остановлена. Последний кадр можно сохранить.")
        self.stop_button.configure(state="disabled")
        self.camera_button.configure(state="normal")

    def choose_save(self):
        if self.result is None:
            return
        # Снимок берётся до открытия диалога, чтобы кадр не изменился при записи.
        snapshot = self.result.copy()
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Сохранить обработанное изображение",
            initialfile=self.source_name + "_result.png", defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("BMP", "*.bmp")]
        )
        if not path:
            return
        try:
            save_image(path, snapshot)
            self.status.set(f"Результат сохранён: {Path(path).name}")
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror("Ошибка сохранения", str(error), parent=self.root)

    def close(self):
        self.stop_camera()
        if self.resize_timer is not None:
            self.root.after_cancel(self.resize_timer)
        self.root.destroy()


def main():
    print(f"Python: {sys.executable}", flush=True)
    print(f"OpenCV: {cv2.__version__}", flush=True)
    root = tk.Tk()
    root.withdraw()
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )
    if face_cascade.empty() or eye_cascade.empty():
        messagebox.showerror("Ошибка", "Не удалось загрузить каскады Хаара.",
                             parent=root)
        root.destroy()
        return 1

    app = LabApp(root, face_cascade, eye_cascade)
    root.deiconify()
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
