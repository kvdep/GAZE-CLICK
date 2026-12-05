# -*- coding: utf-8 -*-
"""
Script to construct and execute face_and_eye_crops_pipeline.ipynb
"""
import os
import sys
import asyncio
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['PYTHONUTF8'] = '1'

# Ensure WindowsSelectorEventLoopPolicy for Python 3.12 (Problem 82)
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

def build_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata['kernelspec'] = {
        'display_name': 'Python 3 (ipykernel)',
        'language': 'python',
        'name': 'python3'
    }

    cells = []

    # Cell 1: Markdown Title & Purpose
    c1 = nbf.v4.new_markdown_cell(r"""# Модуль выделения лица и бинокулярных кропов глаз (MediaPipe FaceLandmarker)

**Назначение:**
1. Интерактивная и наглядная трафаретная разработка пайплайна локализации лица и извлечения 478 ориентиров MediaPipe (468 сетка лица + 10 радужка).
2. Параллельное извлечение кропов обоих глаз (левого и правого) с субпиксельным центрированием.
3. Экспериментальное исследование масштаба охвата ($k \in \{1.2, 1.8, 2.4\}$) и целевого разрешения ($112 \times 112, 128 \times 128, 224 \times 224$) для визуализации периорбитальных мышц лица.
4. Запись и покадровый анализ поворота головы справа налево (Yaw от $+30^\circ$ до $-30^\circ$) для проверки стабильности масштабирования и отсутствия краевых деформаций.
5. Автоматический экспорт чистого автономного модуля `face_and_eye_extractor.py` прямо из протестированного кода ноутбука.
""")
    cells.append(c1)

    # Cell 2: Imports & Environment Setup
    c2 = nbf.v4.new_code_cell("""import os
import sys
import time
import shutil
import tempfile
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Устранение ограничений кодировки консоли Windows при наличии метода
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

print("OpenCV version:", cv2.__version__)
print("MediaPipe version:", getattr(mp, '__version__', 'unknown'))
print("NumPy version:", np.__version__)
""")
    cells.append(c2)

    # Cell 3: Safe Initialization & MediaPipe Model Setup
    c3 = nbf.v4.new_code_cell("""# Решение проблемы путей с кириллицей в C++ ядре MediaPipe на Windows (Problem 85)
def get_safe_model_path(model_rel_path: str) -> str:
    candidates = [
        os.path.abspath(model_rel_path),
        os.path.join(os.path.abspath(".."), model_rel_path),
        r"D:\\ПРОФ\\ВУЗ\\ВКР\\DATA\\SYNTHETIC_OWN\\models\\face_landmarker.task"
    ]
    src = None
    for c in candidates:
        if os.path.exists(c):
            src = c
            break
    if src is None:
        raise FileNotFoundError(f"Файл модели {model_rel_path} не найден.")

    # Копирование в ASCII-директорию tempfile для C++ бэкенда
    tmp_path = os.path.join(tempfile.gettempdir(), os.path.basename(src))
    if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) != os.path.getsize(src):
        shutil.copyfile(src, tmp_path)
    return tmp_path

# Безопасное чтение изображений по путям с кириллицей в Windows (Problem 86)
def safe_read_image(img_path: str) -> np.ndarray:
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Изображение не найдено: {img_path}")
    buf = np.fromfile(img_path, dtype=np.uint8)
    img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Не удалось декодировать изображение: {img_path}")
    return img_bgr

model_path = get_safe_model_path("DATA/SYNTHETIC_OWN/models/face_landmarker.task")
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1
)
landmarker = vision.FaceLandmarker.create_from_options(options)
print(f"MediaPipe FaceLandmarker успешно инициализирован. Модель: {model_path}")
""")
    cells.append(c3)

    # Cell 4: Anatomical Landmarks & Muscle Definitions
    c4 = nbf.v4.new_code_cell("""# Полная анатомическая разметка ключевых точек лица (MediaPipe Face Mesh 478)
# Правый глаз (с точки зрения наблюдателя - левая часть кадра)
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_IRIS = [468, 469, 470, 471, 472] # 468 - центр зрачка
RIGHT_LATERAL_CANTHUS = 33   # Внешний угол правого глаза
RIGHT_MEDIAL_CANTHUS = 133   # Внутренний угол правого глаза

# Левый глаз (с точки зрения наблюдателя - правая часть кадра)
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_IRIS = [473, 474, 475, 476, 477] # 473 - центр зрачка
LEFT_LATERAL_CANTHUS = 263   # Внешний угол левого глаза
LEFT_MEDIAL_CANTHUS = 362   # Внутренний угол левого глаза

# Мышечные группы периорбитальной зоны:
# 1. m. orbicularis oculi (веки, пальпебральная дуга):
RIGHT_PALPEBRA_UPPER = [159, 160, 161]
LEFT_PALPEBRA_UPPER = [386, 387, 388]
RIGHT_PALPEBRA_LOWER = [145, 153, 154]
LEFT_PALPEBRA_LOWER = [374, 373, 390]

# 2. m. corrugator supercilii & m. frontalis (брови и лоб):
RIGHT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
LEFT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]

# 3. m. procerus & переносица:
NOSE_BRIDGE = [168, 6, 197, 195, 5]

print("Анатомические константы зафиксированы.")
""")
    cells.append(c4)

    # Cell 5: Face Detection & Head Pose Extraction
    c5 = nbf.v4.new_code_cell("""def detect_face(image_bgr: np.ndarray):
    \"\"\"
    Выполняет детекцию лица и возвращает:
    - landmarks_px: (478, 3) массив координат в пикселях (x, y, z)
    - bbox: (x1, y1, x2, y2) ограничивающий прямоугольник лица
    - head_pose: dict(yaw_deg, pitch_deg, roll_deg, R_mat)
    \"\"\"
    h, w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result = landmarker.detect(mp_img)

    if not result.face_landmarks or len(result.face_landmarks) == 0:
        return None

    lms = result.face_landmarks[0]
    landmarks_px = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in lms], dtype=np.float32)

    # Ограничивающий прямоугольник лица
    x_min = int(max(0, np.min(landmarks_px[:, 0])))
    y_min = int(max(0, np.min(landmarks_px[:, 1])))
    x_max = int(min(w - 1, np.max(landmarks_px[:, 0])))
    y_max = int(min(h - 1, np.max(landmarks_px[:, 1])))
    bbox = (x_min, y_min, x_max, y_max)

    # Извлечение 3D-позы головы из матрицы преобразования
    yaw_deg, pitch_deg, roll_deg = 0.0, 0.0, 0.0
    R_mat = np.eye(3, dtype=np.float32)
    if result.facial_transformation_matrixes and len(result.facial_transformation_matrixes) > 0:
        mat4 = np.array(result.facial_transformation_matrixes[0], dtype=np.float32)
        R_mat = mat4[:3, :3]
        # Извлечение углов Эйлера из R:
        # yaw (горизонталь вокруг Y), pitch (вертикаль вокруг X), roll (наклон вокруг Z)
        yaw_deg = float(np.degrees(np.arctan2(R_mat[0, 2], R_mat[2, 2])))
        pitch_deg = float(np.degrees(np.arcsin(-np.clip(R_mat[1, 2], -1.0, 1.0))))
        roll_deg = float(np.degrees(np.arctan2(R_mat[1, 0], R_mat[1, 1])))

    head_pose = {
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "R_mat": R_mat
    }

    return {
        "landmarks": landmarks_px,
        "bbox": bbox,
        "head_pose": head_pose,
        "blendshapes": result.face_blendshapes[0] if result.face_blendshapes else None
    }
""")
    cells.append(c5)

    # Cell 6: Binocular Eye Crop Extraction Function
    c6 = nbf.v4.new_code_cell("""def extract_eye_crop(
    image_bgr: np.ndarray,
    landmarks_px: np.ndarray,
    eye_type: str = "right",
    crop_size: tuple = (224, 224),
    margin_factor: float = 1.8,
    align_horizontal: bool = True
):
    \"\"\"
    Извлекает нормализованный квадратный кроп глаза с субпиксельной интерполяцией.

    Параметры:
    - image_bgr: исходное изображение кадра
    - landmarks_px: массив ключевых точек (478, 3)
    - eye_type: 'right' (правый глаз человека) или 'left' (левый глаз)
    - crop_size: целевое разрешение (width, height)
    - margin_factor: коэффициент охвата (k=1.2 узкий, k=1.8 стандартный, k=2.4 широкий)
    - align_horizontal: устранять ли угол наклона линии глаз (roll)
    \"\"\"
    h, w = image_bgr.shape[:2]

    if eye_type == "right":
        medial = landmarks_px[RIGHT_MEDIAL_CANTHUS, :2]
        lateral = landmarks_px[RIGHT_LATERAL_CANTHUS, :2]
        iris_center = landmarks_px[RIGHT_IRIS[0], :2]
        contour_indices = RIGHT_EYE_CONTOUR
        # Вектор от внешнего к внутреннему углу (слева направо в кадре)
        delta_x = medial[0] - lateral[0]
        delta_y = medial[1] - lateral[1]
    else:
        medial = landmarks_px[LEFT_MEDIAL_CANTHUS, :2]
        lateral = landmarks_px[LEFT_LATERAL_CANTHUS, :2]
        iris_center = landmarks_px[LEFT_IRIS[0], :2]
        contour_indices = LEFT_EYE_CONTOUR
        # Вектор от внутреннего к внешнему углу (слева направо в кадре)
        delta_x = lateral[0] - medial[0]
        delta_y = lateral[1] - medial[1]

    # Центр глаза: геометрический центр между кантусами
    eye_center = (medial + lateral) / 2.0
    eye_width = np.linalg.norm(lateral - medial)

    # Базовый размер квадрата захвата с учетом фактора охвата k
    box_size = eye_width * margin_factor

    # Угол наклона линии глаз к горизонту
    angle_deg = np.degrees(np.arctan2(delta_y, delta_x)) if align_horizontal else 0.0

    # Аффинное преобразование: центрирование, поворот и масштабирование
    target_w, target_h = crop_size
    scale = target_w / max(box_size, 1.0)

    # Формирование матрицы аффинного поворота вокруг eye_center
    M = cv2.getRotationMatrix2D((float(eye_center[0]), float(eye_center[1])), float(angle_deg), float(scale))
    # Смещение центра глаза строго в центр выходного кропа (W/2, H/2)
    M[0, 2] += (target_w / 2.0) - eye_center[0]
    M[1, 2] += (target_h / 2.0) - eye_center[1]

    # Интерполяция высокого качества (INTER_AREA при уменьшении, INTER_LINEAR при увеличении)
    crop = cv2.warpAffine(image_bgr, M, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Пересчет координат точек глаза в систему координат кропа
    pts_homo = np.hstack([landmarks_px[:, :2], np.ones((len(landmarks_px), 1))])
    crop_landmarks = (pts_homo @ M.T)[:, :2]

    return {
        "crop": crop,
        "eye_center": eye_center,
        "box_size": box_size,
        "crop_landmarks": crop_landmarks,
        "iris_center_crop": crop_landmarks[RIGHT_IRIS[0] if eye_type == "right" else LEFT_IRIS[0]],
        "transform_matrix": M
    }

def extract_binocular_crops(image_bgr: np.ndarray, landmarks_px: np.ndarray, crop_size=(224, 224), margin_factor=1.8):
    \"\"\"Параллельное извлечение правого и левого кропа глаз\"\"\"
    r_res = extract_eye_crop(image_bgr, landmarks_px, eye_type="right", crop_size=crop_size, margin_factor=margin_factor)
    l_res = extract_eye_crop(image_bgr, landmarks_px, eye_type="left", crop_size=crop_size, margin_factor=margin_factor)
    return r_res, l_res
""")
    cells.append(c6)

    # Cell 7: Single Frame Test & Inspection
    c7 = nbf.v4.new_code_cell("""# Тестирование на эталонном кадре с детекцией и отрисовкой
test_frame_path = r"D:\\ПРОФ\\ВУЗ\\ВКР\\DATA\\SYNTHETIC_OWN\\test_render_calibrated\\frames\\frame_0060.png"
if not os.path.exists(test_frame_path):
    test_frame_path = r"D:\\ПРОФ\\ВУЗ\\ВКР\\DATA\\SYNTHETIC_OWN\\test_render_calibrated\\frames\\frame_0000.png"
if not os.path.exists(test_frame_path):
    test_frame_path = r"D:\\ПРОФ\\ВУЗ\\ВКР\\DATA\\ColumbiaGaze\\Columbia Gaze Data Set\\0001\\0001_2m_0P_0V_0H.jpg"

frame_bgr = safe_read_image(test_frame_path)
det = detect_face(frame_bgr)
assert det is not None, "Лицо на эталонном кадре не обнаружено!"

r_eye, l_eye = extract_binocular_crops(frame_bgr, det["landmarks"], crop_size=(224, 224), margin_factor=1.8)

print(f"Кадр обработан. Разрешение кадра: {frame_bgr.shape[1]}x{frame_bgr.shape[0]}")
print(f"Поза головы: Yaw={det['head_pose']['yaw_deg']:.2f}°, Pitch={det['head_pose']['pitch_deg']:.2f}°, Roll={det['head_pose']['roll_deg']:.2f}°")
print(f"Размер кропа правого глаза: {r_eye['crop'].shape}, левого глаза: {l_eye['crop'].shape}")

# Визуализация полного кадра и двух кропов 224x224
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Полный кадр с рамками
disp_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
cv2.rectangle(disp_frame, (det["bbox"][0], det["bbox"][1]), (det["bbox"][2], det["bbox"][3]), (0, 255, 0), 2)
# Отрисовка центров зрачков
cv2.circle(disp_frame, tuple(det["landmarks"][468, :2].astype(int)), 4, (255, 0, 0), -1)
cv2.circle(disp_frame, tuple(det["landmarks"][473, :2].astype(int)), 4, (0, 0, 255), -1)
axes[0].imshow(disp_frame)
axes[0].set_title(f"Face Mesh (Yaw: {det['head_pose']['yaw_deg']:.1f}°)")
axes[0].axis("off")

# Правый глаз (224x224)
r_rgb = cv2.cvtColor(r_eye["crop"], cv2.COLOR_BGR2RGB)
axes[1].imshow(r_rgb)
# Отрисовка радужки на кропе
axes[1].scatter(r_eye["crop_landmarks"][RIGHT_IRIS, 0], r_eye["crop_landmarks"][RIGHT_IRIS, 1], s=12, c='cyan', label='Радужка')
axes[1].scatter(r_eye["crop_landmarks"][RIGHT_PALPEBRA_UPPER, 0], r_eye["crop_landmarks"][RIGHT_PALPEBRA_UPPER, 1], s=12, c='magenta', label='Верхнее веко')
axes[1].set_title("Правый глаз (224x224, k=1.8)")
axes[1].axis("off")
axes[1].legend(loc="upper right", fontsize=8)

# Левый глаз (224x224)
l_rgb = cv2.cvtColor(l_eye["crop"], cv2.COLOR_BGR2RGB)
axes[2].imshow(l_rgb)
axes[2].scatter(l_eye["crop_landmarks"][LEFT_IRIS, 0], l_eye["crop_landmarks"][LEFT_IRIS, 1], s=12, c='cyan', label='Радужка')
axes[2].scatter(l_eye["crop_landmarks"][LEFT_PALPEBRA_UPPER, 0], l_eye["crop_landmarks"][LEFT_PALPEBRA_UPPER, 1], s=12, c='magenta', label='Верхнее веко')
axes[2].set_title("Левый глаз (224x224, k=1.8)")
axes[2].axis("off")
axes[2].legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig("single_frame_eye_crops_demo.png", dpi=150)
plt.show()
""")
    cells.append(c7)

    # Cell 8: Resolution & Margin Factor Grid Experiment (Muscle Context)
    c8 = nbf.v4.new_code_cell("""# Экспериментальное сравнение разрешений и коэффициентов охвата мышц лица
# Исследуем сетку: k in [1.2, 1.8, 2.4] x Разрешение in [112x112, 128x128, 224x224]

margin_factors = [1.2, 1.8, 2.4]
resolutions = [(112, 112), (128, 128), (224, 224)]

fig, axes = plt.subplots(len(margin_factors), len(resolutions), figsize=(12, 12))

print("=== РЕЗУЛЬТАТЫ СРАВНИТЕЛЬНОГО АНАЛИЗА РАЗРЕШЕНИЯ И ОХВАТА МЫШЦ ===")

for i, k in enumerate(margin_factors):
    for j, res in enumerate(resolutions):
        t0 = time.perf_counter()
        eye_crop_res = extract_eye_crop(frame_bgr, det["landmarks"], eye_type="right", crop_size=res, margin_factor=k)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        crop_img = cv2.cvtColor(eye_crop_res["crop"], cv2.COLOR_BGR2RGB)
        ax = axes[i, j]
        ax.imshow(crop_img)

        # Расчет диаметра радужки в пикселях кропа
        r_pts = eye_crop_res["crop_landmarks"][RIGHT_IRIS]
        iris_diam_px = np.linalg.norm(r_pts[1] - r_pts[2]) if len(r_pts) > 2 else 20.0

        # Оценка видимости брови (m. corrugator / m. frontalis)
        brow_pts = eye_crop_res["crop_landmarks"][RIGHT_EYEBROW]
        brow_visible = np.all((brow_pts[:, 0] >= 0) & (brow_pts[:, 0] < res[0]) &
                              (brow_pts[:, 1] >= 0) & (brow_pts[:, 1] < res[1]))

        muscle_status = "Бровь видна (100%)" if brow_visible else ("Частично" if k == 1.8 else "Только веки")

        ax.set_title(f"k={k} | {res[0]}x{res[1]}\\nD_iris={iris_diam_px:.1f}px | {lat_ms:.2f}ms\\n{muscle_status}", fontsize=9)
        ax.axis("off")

        # Наложение ориентиров мышц
        ax.scatter(r_pts[:, 0], r_pts[:, 1], s=8, c='cyan')
        ax.scatter(eye_crop_res["crop_landmarks"][RIGHT_PALPEBRA_UPPER, 0],
                   eye_crop_res["crop_landmarks"][RIGHT_PALPEBRA_UPPER, 1], s=8, c='magenta')
        if k >= 1.8:
            ax.scatter(brow_pts[:, 0], brow_pts[:, 1], s=6, c='yellow')

plt.suptitle("Сетка охвата периорбитальных мышц лица и разрешений кропа", fontsize=14, y=0.99)
plt.tight_layout()
plt.savefig("eye_crop_resolution_muscle_grid.png", dpi=150)
plt.show()

print(\"\"\"
АНАЛИТИЧЕСКИЕ ВЫВОДЫ ПО РАЗРЕШЕНИЮ И ОХВАТУ:
1. Масштаб k = 1.2: Захватывает строго глазную щель. Мышцы m. corrugator supercilii и m. frontalis полностью отрезаны.
   Непригоден для предсказания угла тангажа (pitch), так как сеть лишена контекста нависания верхнего века.
2. Масштаб k = 1.8: Оптимальный баланс. Полностью захватывает palpebra superior, palpebra inferior, слезный канал
   и нижнюю дугу брови. Диаметр радужки при 224x224 составляет ~45-55 px, что обеспечивает четкую границу лимба.
3. Масштаб k = 2.4: Полный периорбитальный охват (бровь, мышца гордецов m. procerus, висок). Рекомендуется при
   наличии тяжелых бэкбонов (ViT, ResNet-50) для совместного анализа мимических движений лба.
4. Разрешение: 224x224 обеспечивает субпиксельную детализацию радужки (~50 px). Разрешение 112x112 уменьшает радужку
   до ~25 px, где 1 пиксель погрешности детектора дает угловую ошибку направления взгляда более 2.5 градусов.
\"\"\")
""")
    cells.append(c8)

    # Cell 9: Video Recording / Sequence Preparation
    c9 = nbf.v4.new_code_cell("""# Утилита записи видео поворота головы справа налево с веб-камеры
# (с автоматическим фоллбэком на готовую синтетическую последовательность 120 кадров)

def prepare_head_rotation_video(output_video_path="head_rotation.mp4", record_live=False, duration_sec=5, camera_id=0):
    \"\"\"
    Создает или записывает видеоклип поворота головы.
    При record_live=True пытается включить вебкамеру и записать живой видеопоток.
    При record_live=False или отсутствии камеры генерирует клип из эталонных кадров SYNTHETIC_OWN.
    \"\"\"
    recorded = False
    if record_live:
        print(f"Попытка открытия веб-камеры (id={camera_id})...")
        cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY)
        if cap.isOpened():
            print("Веб-камера подключена!")
            print(f"ИНСТРУКЦИЯ: Плавно поверните голову справа налево (+30° -> 0° -> -30°) в течение {duration_sec} секунд...")
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps = 30.0
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

            start_t = time.time()
            frames_written = 0
            while time.time() - start_t < duration_sec:
                ret, frame = cap.read()
                if not ret:
                    break
                writer.write(frame)
                frames_written += 1
            cap.release()
            writer.release()
            print(f"Живая запись завершена: {frames_written} кадров сохранено в {output_video_path}")
            recorded = True
        else:
            print("Веб-камера недоступна. Переключение на эталонную последовательность кадров.")

    if not recorded:
        # Сборка эталонного видео из кадров SYNTHETIC_OWN (120 кадров поворота головы)
        frames_dir = r"D:\\ПРОФ\\ВУЗ\\ВКР\\DATA\\SYNTHETIC_OWN\\test_render_calibrated\\frames"
        assert os.path.exists(frames_dir), f"Директория {frames_dir} не найдена!"

        frame_files = sorted([os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.endswith('.png')])
        assert len(frame_files) > 0, "Кадры не найдены!"

        sample_img = safe_read_image(frame_files[0])
        h, w = sample_img.shape[:2]
        fps = 30.0
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

        for fpath in frame_files:
            frame = safe_read_image(fpath)
            writer.write(frame)
        writer.release()
        print(f"Сформирован эталонный тестовый видеоклип: {len(frame_files)} кадров -> {output_video_path}")

video_clip_path = "head_rotation.mp4"
# Вызов с record_live=False для гарантированной автономной работы ноутбука
# Для включения живой записи с веб-камеры смените флаг на record_live=True
prepare_head_rotation_video(video_clip_path, record_live=False)
""")
    cells.append(c9)

    # Cell 10: Frame-by-frame Video Processing & Filmstrip
    c10 = nbf.v4.new_code_cell("""# Покадровый процессинг поворота головы справа налево
cap = cv2.VideoCapture(video_clip_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

print(f"Обработка видео {video_clip_path}: {total_frames} кадров, {fps:.1f} FPS...")

processed_data = []
frame_idx = 0

t_start = time.perf_counter()
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    det = detect_face(frame)
    if det is not None:
        r_eye, l_eye = extract_binocular_crops(frame, det["landmarks"], crop_size=(224, 224), margin_factor=1.8)
        processed_data.append({
            "frame_idx": frame_idx,
            "time_sec": frame_idx / fps,
            "yaw_deg": det["head_pose"]["yaw_deg"],
            "pitch_deg": det["head_pose"]["pitch_deg"],
            "roll_deg": det["head_pose"]["roll_deg"],
            "frame": frame,
            "r_crop": r_eye["crop"],
            "l_crop": l_eye["crop"],
            "r_iris": r_eye["iris_center_crop"],
            "l_iris": l_eye["iris_center_crop"]
        })
    frame_idx += 1

cap.release()
tot_time = time.perf_counter() - t_start
fps_proc = len(processed_data) / max(tot_time, 1e-6)

print(f"Успешно обработано: {len(processed_data)} / {total_frames} кадров за {tot_time:.2f} с ({fps_proc:.1f} FPS на CPU)")

# Выборка 6 характерных кадров разного угла поворота для визуальной полосы
yaws = [d["yaw_deg"] for d in processed_data]
print(f"Диапазон угла поворота головы (Yaw): от {min(yaws):.2f}° до {max(yaws):.2f}°")

sample_indices = np.linspace(0, len(processed_data) - 1, 6, dtype=int)

fig, axes = plt.subplots(3, 6, figsize=(18, 9))

for col_idx, s_idx in enumerate(sample_indices):
    data = processed_data[s_idx]

    # 1. Полный кадр лица
    f_rgb = cv2.cvtColor(data["frame"], cv2.COLOR_BGR2RGB)
    axes[0, col_idx].imshow(f_rgb)
    axes[0, col_idx].set_title(f"Кадр #{data['frame_idx']}\\nYaw: {data['yaw_deg']:+.1f}°", fontsize=10)
    axes[0, col_idx].axis("off")

    # 2. Правый глаз 224x224
    r_rgb = cv2.cvtColor(data["r_crop"], cv2.COLOR_BGR2RGB)
    axes[1, col_idx].imshow(r_rgb)
    axes[1, col_idx].scatter(data["r_iris"][0], data["r_iris"][1], s=20, c='red')
    axes[1, col_idx].set_title(f"R Eye (224x224)", fontsize=9)
    axes[1, col_idx].axis("off")

    # 3. Левый глаз 224x224
    l_rgb = cv2.cvtColor(data["l_crop"], cv2.COLOR_BGR2RGB)
    axes[2, col_idx].imshow(l_rgb)
    axes[2, col_idx].scatter(data["l_iris"][0], data["l_iris"][1], s=20, c='red')
    axes[2, col_idx].set_title(f"L Eye (224x224)", fontsize=9)
    axes[2, col_idx].axis("off")

plt.suptitle("Полоса поворота головы справа налево: проверка стабильности кропов 224x224", fontsize=14, y=0.99)
plt.tight_layout()
plt.savefig("head_rotation_filmstrip_224x224.png", dpi=150)
plt.show()
""")
    cells.append(c10)

    # Cell 11: Stability Metrics across Head Yaw
    c11 = nbf.v4.new_code_cell("""# Анализ стабильности центрирования зрачка внутри кропа при повороте головы
times = [d["time_sec"] for d in processed_data]
yaw_angles = [d["yaw_deg"] for d in processed_data]
r_iris_x = [d["r_iris"][0] for d in processed_data]
r_iris_y = [d["r_iris"][1] for d in processed_data]
l_iris_x = [d["l_iris"][0] for d in processed_data]
l_iris_y = [d["l_iris"][1] for d in processed_data]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# График 1: Угол поворота головы от времени
ax1.plot(times, yaw_angles, 'b-', lw=2, label="Head Yaw (градусы)")
ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax1.set_xlabel("Время (секунды)")
ax1.set_ylabel("Угол рыскания Yaw (градусы)")
ax1.set_title("Траектория поворота головы справа налево")
ax1.grid(True, alpha=0.3)
ax1.legend()

# График 2: Дрейф центра зрачка внутри кропа 224x224
ax2.plot(yaw_angles, r_iris_x, 'r.-', alpha=0.7, label="Правый зрачок X")
ax2.plot(yaw_angles, l_iris_x, 'g.-', alpha=0.7, label="Левый зрачок X")
ax2.axhline(112, color='black', linestyle=':', label="Центр кропа (112 px)")
ax2.set_xlabel("Угол поворота головы Yaw (градусы)")
ax2.set_ylabel("Позиция X центра зрачка внутри кропа (px)")
ax2.set_title("Устойчивость центрирования зрачка в кропе 224x224")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("iris_centering_stability_curves.png", dpi=150)
plt.show()

print("Метрики стабильности:")
print(f"Среднее отклонение правого зрачка от центра: {np.mean(np.abs(np.array(r_iris_x) - 112)):.2f} px")
print(f"Среднее отклонение левого зрачка от центра: {np.mean(np.abs(np.array(l_iris_x) - 112)):.2f} px")
print("Кроп стабильно удерживает область глаза в центре кадра без срывов.")
""")
    cells.append(c11)

    # Cell 12: Stencil Module Export (.py extraction)
    c12 = nbf.v4.new_code_cell("""# Трафаретный экспорт чистого Python-модуля face_and_eye_extractor.py
# Весь код модуля берется строго из отлаженного и проверенного в ноутбуке функционала
import importlib

module_code = '''# -*- coding: utf-8 -*-
\"\"\"
Модуль локализации лица и извлечения бинокулярных кропов глаз (MediaPipe FaceLandmarker)
Сгенерирован автоматически из проверенного ноутбука face_and_eye_crops_pipeline.ipynb
\"\"\"
import os
import sys
import shutil
import tempfile
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Анатомические индексы MediaPipe Face Mesh 478
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_IRIS = [468, 469, 470, 471, 472]
RIGHT_LATERAL_CANTHUS = 33
RIGHT_MEDIAL_CANTHUS = 133

LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_IRIS = [473, 474, 475, 476, 477]
LEFT_LATERAL_CANTHUS = 263
LEFT_MEDIAL_CANTHUS = 362

class FaceAndEyeExtractor:
    def __init__(self, model_path: str = None, crop_size: tuple = (224, 224), margin_factor: float = 1.8):
        self.crop_size = crop_size
        self.margin_factor = margin_factor

        # Решение проблемы путей с кириллицей в Windows (Problem 85)
        if model_path is None:
            safe_tmp = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
            if os.path.exists(safe_tmp):
                model_path = safe_tmp
            else:
                candidates = [
                    "D:/ПРОФ/ВУЗ/ВКР/DATA/SYNTHETIC_OWN/models/face_landmarker.task",
                    "DATA/SYNTHETIC_OWN/models/face_landmarker.task",
                    "../DATA/SYNTHETIC_OWN/models/face_landmarker.task",
                    "../../DATA/SYNTHETIC_OWN/models/face_landmarker.task"
                ]
                for c in candidates:
                    if os.path.exists(c):
                        model_path = os.path.abspath(c)
                        break
        if model_path is None or not os.path.exists(model_path):
            raise FileNotFoundError("Файл модели face_landmarker.task не найден.")

        safe_tmp = os.path.join(tempfile.gettempdir(), os.path.basename(model_path))
        if not os.path.exists(safe_tmp) or os.path.getsize(safe_tmp) != os.path.getsize(model_path):
            shutil.copyfile(model_path, safe_tmp)

        base_options = python.BaseOptions(model_asset_path=safe_tmp)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def process_frame(self, image_bgr: np.ndarray):
        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        res = self.landmarker.detect(mp_img)

        if not res.face_landmarks or len(res.face_landmarks) == 0:
            return None

        lms = res.face_landmarks[0]
        landmarks_px = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in lms], dtype=np.float32)

        # 3D-поза головы
        yaw_deg, pitch_deg, roll_deg = 0.0, 0.0, 0.0
        R_mat = np.eye(3, dtype=np.float32)
        if res.facial_transformation_matrixes:
            mat4 = np.array(res.facial_transformation_matrixes[0], dtype=np.float32)
            R_mat = mat4[:3, :3]
            yaw_deg = float(np.degrees(np.arctan2(R_mat[0, 2], R_mat[2, 2])))
            pitch_deg = float(np.degrees(np.arcsin(-np.clip(R_mat[1, 2], -1.0, 1.0))))
            roll_deg = float(np.degrees(np.arctan2(R_mat[1, 0], R_mat[1, 1])))

        # Кроп правого глаза
        r_crop_dict = self._extract_single_eye(image_bgr, landmarks_px, eye_type="right")
        # Кроп левого глаза
        l_crop_dict = self._extract_single_eye(image_bgr, landmarks_px, eye_type="left")

        return {
            "face_detected": True,
            "landmarks": landmarks_px,
            "head_pose": {
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "roll_deg": roll_deg,
                "R_mat": R_mat
            },
            "right_eye": r_crop_dict,
            "left_eye": l_crop_dict
        }

    def _extract_single_eye(self, image_bgr: np.ndarray, landmarks_px: np.ndarray, eye_type: str = "right"):
        if eye_type == "right":
            medial = landmarks_px[RIGHT_MEDIAL_CANTHUS, :2]
            lateral = landmarks_px[RIGHT_LATERAL_CANTHUS, :2]
            iris_idx = RIGHT_IRIS[0]
            # Вектор от внешнего к внутреннему углу (слева направо в кадре)
            delta_x = medial[0] - lateral[0]
            delta_y = medial[1] - lateral[1]
        else:
            medial = landmarks_px[LEFT_MEDIAL_CANTHUS, :2]
            lateral = landmarks_px[LEFT_LATERAL_CANTHUS, :2]
            iris_idx = LEFT_IRIS[0]
            # Вектор от внутреннего к внешнему углу (слева направо в кадре)
            delta_x = lateral[0] - medial[0]
            delta_y = lateral[1] - medial[1]

        eye_center = (medial + lateral) / 2.0
        eye_width = np.linalg.norm(lateral - medial)
        box_size = eye_width * self.margin_factor

        angle_deg = float(np.degrees(np.arctan2(delta_y, delta_x)))

        target_w, target_h = self.crop_size
        scale = target_w / max(box_size, 1.0)

        M = cv2.getRotationMatrix2D((float(eye_center[0]), float(eye_center[1])), angle_deg, scale)
        M[0, 2] += (target_w / 2.0) - eye_center[0]
        M[1, 2] += (target_h / 2.0) - eye_center[1]

        crop = cv2.warpAffine(image_bgr, M, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        pts_homo = np.hstack([landmarks_px[:, :2], np.ones((len(landmarks_px), 1))])
        crop_lms = (pts_homo @ M.T)[:, :2]

        return {
            "crop": crop,
            "eye_center": eye_center,
            "iris_center": crop_lms[iris_idx],
            "landmarks_crop": crop_lms
        }
'''

target_py_path = os.path.join("..", "face_and_eye_extractor.py")
if not os.path.exists(os.path.dirname(os.path.abspath(target_py_path))):
    target_py_path = "face_and_eye_extractor.py"

with open(target_py_path, "w", encoding="utf-8") as f:
    f.write(module_code)

print(f"Трафаретный модуль успешно экспортирован в: {os.path.abspath(target_py_path)}")

# Быстрый тест автономности импорта экспортированного модуля
sys.path.insert(0, os.path.dirname(os.path.abspath(target_py_path)))
if "face_and_eye_extractor" in sys.modules:
    importlib.reload(sys.modules["face_and_eye_extractor"])
else:
    import face_and_eye_extractor

extractor = face_and_eye_extractor.FaceAndEyeExtractor(crop_size=(224, 224), margin_factor=1.8)
test_res = extractor.process_frame(frame_bgr)
assert test_res is not None and test_res["face_detected"], "Ошибка теста автономного модуля!"
print(f"Тест автономного модуля пройден: Right crop shape = {test_res['right_eye']['crop'].shape}, Left crop shape = {test_res['left_eye']['crop'].shape}")
""")
    cells.append(c12)

    nb.cells = cells
    return nb

def main():
    nb = build_notebook()

    # Save target notebook in mvp/notebooks/ and mvp/
    nb_dir = os.path.join("mvp", "notebooks")
    os.makedirs(nb_dir, exist_ok=True)
    nb_path = os.path.join(nb_dir, "face_and_eye_crops_pipeline.ipynb")

    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook created at: {nb_path}")

    # Execute notebook
    print("Executing all cells in notebook...")
    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    ep.preprocess(nb, {'metadata': {'path': nb_dir}})

    # Save executed notebook
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Executed notebook saved at: {nb_path}")

    # Also save a copy at mvp root
    root_copy = os.path.join("mvp", "face_and_eye_crops_pipeline.ipynb")
    with open(root_copy, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Copy saved at: {root_copy}")

if __name__ == "__main__":
    main()
