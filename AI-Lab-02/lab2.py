"""Лабораторная работа № 2 — поиск объекта по образцу (SIFT)."""
import base64
import sys
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np


@dataclass
class SearchResult:
    image: np.ndarray
    keypoints: int
    matches: int
    inliers: int
    found: bool
    corners: np.ndarray | None


class ObjectDetector:
    """Сопоставление SIFT-признаков образца и сцены."""

    def __init__(self):
        self.sift = cv2.SIFT_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.reference = None
        self.reference_points = []
        self.reference_descriptors = None

    def set_reference(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        points, descriptors = self.sift.detectAndCompute(gray, None)
        if descriptors is None or len(points) < 8:
            raise ValueError("На образце слишком мало ключевых точек. "
                             "Выберите более детализированное изображение.")
        self.reference = image.copy()
        self.reference_points, self.reference_descriptors = points, descriptors

    def search(self, scene, show_points=False, show_matches=True):
        if self.reference is None:
            raise ValueError("Сначала загрузите изображение-образец.")
        gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
        scene_points, scene_descriptors = self.sift.detectAndCompute(gray, None)
        good = []
        if scene_descriptors is not None and len(scene_descriptors) >= 2:
            pairs = self.matcher.knnMatch(self.reference_descriptors,
                                          scene_descriptors, k=2)
            # Тест Лоу: ближайший дескриптор должен заметно превосходить второй.
            good = [pair[0] for pair in pairs
                    if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
            # Не позволяем разным точкам образца ссылаться на одну точку сцены.
            unique = {}
            for match in sorted(good, key=lambda x: x.distance):
                unique.setdefault(match.trainIdx, match)
            good = list(unique.values())

        found = False
        corners = None
        inliers = []
        output = scene.copy()
        if len(good) >= 8:
            source = np.float32([self.reference_points[m.queryIdx].pt for m in good])
            target = np.float32([scene_points[m.trainIdx].pt for m in good])
            matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
            if matrix is not None and mask is not None and np.isfinite(matrix).all():
                inliers = [m for m, keep in zip(good, mask.ravel()) if keep]
                h, w = self.reference.shape[:2]
                reference_corners = np.float32([[0, 0], [w-1, 0],
                                                [w-1, h-1], [0, h-1]])
                projected = cv2.perspectiveTransform(
                    reference_corners.reshape(-1, 1, 2), matrix
                ).reshape(-1, 2)
                sh, sw = scene.shape[:2]
                # Геометрическая проверка: достаточное число согласованных точек,
                # выпуклый контур разумного размера, присутствующий в кадре.
                if (len(inliers) >= 8 and len(inliers) / len(good) >= 0.45
                        and np.isfinite(projected).all()
                        and np.max(np.abs(projected)) < 10 * max(sh, sw)):
                    area = cv2.contourArea(projected)
                    source_inliers = source[mask.ravel().astype(bool)]
                    coverage = cv2.contourArea(cv2.convexHull(source_inliers)) / (w*h)
                    if (area >= 200 and area <= 3 * sh * sw and coverage >= 0.03
                            and cv2.isContourConvex(projected)):
                        screen = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
                        overlap, _ = cv2.intersectConvexConvex(projected, screen)
                        if overlap / area >= 0.35:
                            found = True
                            corners = projected

        if show_points:
            output = cv2.drawKeypoints(output, scene_points, None,
                color=(255, 160, 25), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        if found:
            cv2.polylines(output, [np.rint(corners).astype(np.int32)], True,
                          (0, 220, 0), 3, cv2.LINE_AA)
        # При включённых линиях показываем образец и сцену рядом,
        # соединяя только геометрически согласованные пары.
        if show_matches:
            reference_display = self.reference
            if show_points:
                reference_display = cv2.drawKeypoints(self.reference,
                    self.reference_points, None, color=(255, 160, 25),
                    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            output = cv2.drawMatches(reference_display, self.reference_points,
                output, scene_points, inliers[:40] if found else [], None,
                matchColor=(60, 210, 80),
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        return SearchResult(output, len(scene_points), len(good), len(inliers),
                            found, corners)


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
    def __init__(self, root):
        self.root = root
        self.detector = ObjectDetector()
        self.scene = self.result = None
        self.camera = self.timer = self.resize_timer = None
        self.source_name = "scene"
        self.preview = None

        root.title("Лабораторная работа № 2 — поиск объекта по образцу")
        root.geometry("1220x780")
        root.minsize(1000, 520)
        root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#F0F3F8")
        style.configure("TLabel", background="#F0F3F8", foreground="#24334A",
                        font=("Segoe UI", 10))
        style.configure("Heading.TLabel", font=("Segoe UI", 19, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 7))
        style.configure("TCheckbutton", background="#F0F3F8", font=("Segoe UI", 10))

        main = ttk.Frame(root, padding=18)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="Поиск объекта по образцу", style="Heading.TLabel").pack(anchor="w")
        ttk.Label(main, text="OpenCV • SIFT • сопоставление ключевых точек и RANSAC").pack(
            anchor="w", pady=(3, 10))
        bar = ttk.Frame(main)
        bar.pack(fill="x")
        ttk.Button(bar, text="1. Загрузить образец", command=self.choose_reference).pack(
            side="left", padx=(0, 6))
        self.photo_button = ttk.Button(bar, text="2. Открыть сцену", command=self.choose_scene,
                                       state="disabled")
        self.photo_button.pack(side="left", padx=(0, 6))
        self.camera_button = ttk.Button(bar, text="Веб-камера", command=self.start_camera,
                                        state="disabled")
        self.camera_button.pack(side="left", padx=(0, 6))
        self.stop_button = ttk.Button(bar, text="Остановить", command=self.stop_camera,
                                      state="disabled")
        self.stop_button.pack(side="left", padx=(0, 6))
        self.save_button = ttk.Button(bar, text="Сохранить результат", command=self.choose_save,
                                      state="disabled")
        self.save_button.pack(side="right")

        self.ref_text = tk.StringVar(value="Образец не выбран")
        ttk.Label(main, textvariable=self.ref_text).pack(anchor="w", pady=(10, 4))
        options = ttk.Frame(main)
        options.pack(fill="x", pady=(0, 8))
        self.show_points = tk.BooleanVar(value=False)
        self.show_matches = tk.BooleanVar(value=True)
        ttk.Checkbutton(options, text="Ключевые точки", variable=self.show_points,
                        command=self.reprocess).pack(side="left", padx=(0, 18))
        ttk.Checkbutton(options, text="Линии совпадений", variable=self.show_matches,
                        command=self.reprocess).pack(side="left")
        self.status = tk.StringVar(value="Загрузите изображение-образец.")
        self.metrics = tk.StringVar(value="")
        ttk.Label(main, textvariable=self.metrics).pack(anchor="w", pady=(0, 2))
        ttk.Label(main, text="При включённых линиях: образец слева, сцена справа.").pack(
            anchor="w", pady=(0, 6))
        self.canvas = tk.Canvas(main, background="#192333", highlightthickness=0,
                                width=1, height=1)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.schedule_preview)
        ttk.Label(main, textvariable=self.status, wraplength=950).pack(anchor="w", pady=(10, 0))

    def schedule_preview(self, event=None):
        if self.resize_timer is not None:
            self.root.after_cancel(self.resize_timer)
        self.resize_timer = self.root.after_idle(self.on_resize)

    def on_resize(self):
        self.resize_timer = None
        self.refresh()

    def refresh(self):
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        image = self.result.image if self.result is not None else self.detector.reference
        if image is None:
            self.canvas.create_text(width/2, height/2, fill="#BCCBDD",
                                    text="Загрузите образец, затем сцену или камеру.",
                                    font=("Segoe UI", 12))
            return
        self.preview = tk.PhotoImage(data=preview_png(image, width-16, height-16))
        self.canvas.create_image(width/2, height/2, image=self.preview)

    def select_file(self, title):
        return filedialog.askopenfilename(parent=self.root, title=title,
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                       ("Все файлы", "*.*")])

    def choose_reference(self):
        path = self.select_file("Выберите изображение-образец")
        if not path:
            return
        try:
            self.detector.set_reference(load_image(path))
            self.ref_text.set(f"Образец: {Path(path).name} • "
                              f"{len(self.detector.reference_points)} ключевых точек")
            self.photo_button.configure(state="normal")
            if self.camera is None:
                self.camera_button.configure(state="normal")
            self.status.set("Выберите сцену или включите веб-камеру.")
            self.reprocess()
            self.refresh()
        except (ValueError, OSError, cv2.error, tk.TclError) as error:
            messagebox.showerror("Ошибка образца", str(error), parent=self.root)

    def choose_scene(self):
        path = self.select_file("Выберите изображение для поиска объекта")
        if not path:
            return
        try:
            image = load_image(path)
            self.stop_camera()
            self.source_name = Path(path).stem
            self.process(image)
        except (ValueError, OSError, cv2.error, tk.TclError) as error:
            messagebox.showerror("Ошибка сцены", str(error), parent=self.root)

    def process(self, frame):
        result = self.detector.search(frame, self.show_points.get(), self.show_matches.get())
        self.scene, self.result = frame, result
        self.metrics.set(f"Точки сцены: {result.keypoints}   •   "
                         f"Совпадения: {result.matches}   •   RANSAC: {result.inliers}")
        self.status.set("Объект найден — зелёный контур." if result.found else
                        "Объект не найден: недостаточно согласованных совпадений.")
        self.save_button.configure(state="normal")
        self.refresh()

    def reprocess(self):
        if self.scene is not None:
            try:
                self.process(self.scene)
            except (ValueError, cv2.error, tk.TclError) as error:
                messagebox.showerror("Ошибка обработки", str(error), parent=self.root)

    def start_camera(self):
        if self.camera is not None:
            return
        self.camera_button.configure(state="disabled")
        self.status.set("Подключение к веб-камере…")
        self.root.update_idletasks()
        try:
            self.camera, frame = open_camera()
            if self.camera is None:
                raise RuntimeError("Не удалось подключиться к веб-камере.")
            self.source_name = "camera"
            self.stop_button.configure(state="normal")
            self.process(frame)
            self.timer = self.root.after(30, self.update_camera)
        except (RuntimeError, ValueError, cv2.error, tk.TclError) as error:
            self.stop_camera()
            messagebox.showerror("Ошибка камеры", str(error), parent=self.root)

    def update_camera(self):
        self.timer = None
        if self.camera is None:
            return
        try:
            ok, frame = self.camera.read()
            if not ok or frame is None or not frame.size:
                raise RuntimeError("Не удалось получить кадр.")
            self.process(frame)
            self.timer = self.root.after(30, self.update_camera)
        except (RuntimeError, ValueError, cv2.error, tk.TclError) as error:
            self.stop_camera()
            messagebox.showerror("Ошибка камеры", str(error), parent=self.root)

    def stop_camera(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
            self.status.set("Камера остановлена. Последний результат можно сохранить.")
        self.stop_button.configure(state="disabled")
        self.camera_button.configure(state="normal" if self.detector.reference is not None
                                     else "disabled")

    def choose_save(self):
        if self.result is None:
            return
        snapshot = self.result.image.copy()
        path = filedialog.asksaveasfilename(parent=self.root, title="Сохранить результат",
            initialfile=self.source_name + "_result.png", defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("BMP", "*.bmp")])
        if path:
            try:
                save_image(path, snapshot)
                self.status.set(f"Сохранено: {Path(path).name}")
            except (ValueError, OSError, cv2.error) as error:
                messagebox.showerror("Ошибка сохранения", str(error), parent=self.root)

    def close(self):
        self.stop_camera()
        if self.resize_timer is not None:
            self.root.after_cancel(self.resize_timer)
        self.root.destroy()


def main():
    root = tk.Tk()
    app = LabApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
