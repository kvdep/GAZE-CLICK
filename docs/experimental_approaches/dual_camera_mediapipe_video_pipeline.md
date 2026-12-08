# Экспериментальный подход: стереопоток + MediaPipe + ring buffer видеомодель + поправка kappa + курсор на экране

## Оглавление

1. [Общая схема пайплайна](#1-общая-схема-пайплайна)
2. [Карта кода (файлы, функции, строки)](#2-карта-кода-файлы-функции-строки)
3. [Пошаговая математика и потоки данных](#3-пошаговая-математика-и-потоки-данных)
   - [3.1. Безмодельная триангуляция положения глаз](#31-безмодельная-триангуляция-положения-глаз)
   - [3.2. MediaPipe: минимальный квадрат глаза и мышц + нормализация](#32-mediapipe-минимальный-квадрат-глаза-и-мышц--нормализация)
   - [3.3. MediaPipe: поза головы для учёта смещения kappa](#33-mediapipe-поза-головы-для-учёта-смещения-kappa)
   - [3.4. Ring buffer и видеомодель направления взгляда](#34-ring-buffer-и-видеомодель-направления-взгляда)
   - [3.5. Исправление kappa и получение истинного вектора взгляда](#35-исправление-kappa-и-получение-истинного-вектора-взгляда)
   - [3.6. Пересечение лучей с плоскостью экрана и курсор](#36-пересечение-лучей-с-плоскостью-экрана-и-курсор)
4. [Соответствие текущей реализации и выявленные разрывы](#4-соответствие-текущей-реализации-и-выявленные-разрывы)

---

## 1. Общая схема пайплайна

Целевой экспериментальный пайплайн работает в реальном времени по видеопотоку с двух откалиброванных камер (`cam_left`, `cam_right`):

1. На каждом такте берётся синхронная пара кадров $(I_L, I_R)$.
2. **Ветка 1 (алгоритмическая триангуляция):** без обучаемой модели по известным матрицам проекции камер $P_L, P_R \in \mathbb{R}^{3 \times 4}$ и 2D-координатам вычисляется 3D-положение $(X, Y, Z)_{\text{eye}}$ левого и правого глаз в миллиметрах.
3. **Ветка 2 (MediaPipe FaceLandmarker):** параллельно на каждом кадре решает две задачи:
   - по 16 точкам контура глаза и 10 точкам брови (окологлазных мышц) строит минимальный квадрат, вырезает и нормализует кропы каждого глаза;
   - из 3D-матрицы лица извлекает углы поворота головы $[\text{roll}, \text{pitch}, \text{yaw}]$ в координатах камеры для последующего учёта смещения $\kappa$.
4. **Ring buffer и нейросеть (обучаемая часть):** 4 кропа одного момента времени (2 глаза × 2 камеры) складываются в кольцевой буфер глубиной $T$ (в обучении $T = 32$) и подаются в видеомодель взгляда из реестра моделей Google Sheets (с пометкой `видео` в столбце `input`). Модель предсказывает направление взгляда.
5. **Поправка на $\kappa$:** предсказанное направление корректируется с учётом угла $\kappa$ (индивидуального расхождения оптической и зрительной осей) и текущей позы головы из MediaPipe.
6. **Курсор на экране:** для левого и правого глаза формируются лучи $O_{\text{eye}} + t \hat{g}_{\text{true}}$, где $O_{\text{eye}}$ берётся из триангуляции, а $\hat{g}_{\text{true}}$ — исправленное направление взгляда. Находится пересечение каждого луча с известной плоскостью экрана в координатах камер и вычисляются экранные координаты курсора $(u, v)$.

> **Граница обучения:** обучение в ноутбуке [`video_gaze_peft_training.ipynb`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/notebooks/video_gaze_peft_training.ipynb) относится только к шагу 4 — модели, которая определяет направление взгляда по кропам глаз (и для ST-Gaze дополнительно по кропу лица).

---

## 2. Карта кода (файлы, функции, строки)

| Этап пайплайна | Файл и строки | Символ | Назначение в проекте |
| --- | --- | --- | --- |
| MediaPipe точки глаз и бровей | [`vision.py:11-19`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/vision.py#L11-L19) | `CONTOURS`, `IRIS`, `BROWS` | Индексы 16 точек глаза, центров радужки (`468`, `473`) и 10 точек брови |
| Квадратный кроп глаза + брови | [`vision.py:26-89`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/vision.py#L26-L89) | `square_eye_crop` | Минимальный квадрат (`1.2 * max(w, h)`) и аффинный кроп `128×128` + маска |
| Кроп лица (для ST-Gaze) | [`vision.py:92-115`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/vision.py#L92-L115) | `square_face_crop` | Минимальный квадрат лица (`1.08 * max(w, h)`) `128×128` |
| Поза головы из MediaPipe | [`vision.py:118-137`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/vision.py#L118-L137) | `rotation_matrix_to_head_pose_rad` | SVD-ортонормализация и перевод осей MediaPipe в OpenCV `[roll, pitch, yaw]` |
| Экстрактор кадра | [`vision.py:138-188`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/vision.py#L138-L188) | `Eyes` | Запуск `FaceLandmarker` (`output_facial_transformation_matrixes=True`) |
| Триангуляция и пересечение экрана | [`geometry.py:6-30`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/geometry.py#L6-L30) | `unit`, `triangulate`, `intersect_screen` | DLT-триангуляция (`cv2.triangulatePoints`) и луч–плоскость экрана в мм |
| Стерео-пайплайн предпросмотра | [`pipeline.py:7-40`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/pipeline.py#L7-L40) | `prepare_views`, `prepare_sequence`, `make_batch` | Вызов `Eyes` для пары камер и `triangulate` по радужке (`[0, 1]`, 4 канала) |
| Поворотная калибровка $\kappa$ / смещения | [`calibration.py:6-17`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/calibration.py#L6-L17) | `fit_rotation`, `calibrate` | Подгонка ортогональной матрицы $R \in SO(3)$ через SVD по $\ge 3$ точкам на глаз |
| Модель EyeNet-GRU + LoRA/PEFT | [`eve_video_training.py:27-130`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/eve_video_training.py#L27-L130) | `EyeNet`, `LowRankAdapter`, `build_eyenet_tier` | 4 независимых потока `[B, T, S=4, 3, 128, 128]` + `head_angles[B, T, S, 2]` |
| Модель ST-Gaze + PEFT | [`st_gaze_training.py`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/st_gaze_training.py) | `STGazeVideo`, `build_st_gaze_tier` | Последовательности глазных и лицевых кропов |
| Реестр и аудит видеомоделей | [`audit_video_model_registry.py`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/scripts/audit_video_model_registry.py) | `export_registry` | Выгрузка 18 моделей из Google Sheets (`video_model_registry.csv`) |
| Оценка, репроекция и экранные метрики | [`video_evaluation.py`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/video_evaluation.py) | `run_tier2_synthetic_test`, `compute_aligned_screen_metrics` | Оценка уникальных кадров и проверка репроекции поз камер ($\le 1$ px) |
| Программная запись в Google Sheets | [`google_sheets_sync.py`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/google_sheets_sync.py) | `write_evaluation_manifest`, `prepare_metrics`, `publish_metrics` | Верификация полного test-прогона (SHA-256) и запись в таблицу |

---

## 3. Пошаговая математика и потоки данных

### 3.1. Безмодельная триангуляция положения глаз

Даны матрицы проекции двух камер $P_1, P_2 \in \mathbb{R}^{3 \times 4}$ в миллиметрах в системе координат камеры 1 и пиксельные координаты точки на левом и правом кадре $\mathbf{x}_1 = (u_1, v_1)^T$, $\mathbf{x}_2 = (u_2, v_2)^T$.

Функция [`geometry.triangulate`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/geometry.py#L12-L17) решает однородную DLT-систему через `cv2.triangulatePoints` для $\tilde{X} = (X_h, Y_h, Z_h, W_h)^T$, нормирует $X = \tilde{X}_{1:3} / W_h$ при $|W_h| \ge 10^{-12}$ и проверяет положительность глубины перед обеими камерами:

$$(P_1 [X, 1]^T)_3 > 0 \quad \text{и} \quad (P_2 [X, 1]^T)_3 > 0.$$

**Как получить геометрический центр глазного яблока вместо поверхности радужки:**
1. Триангулировать пару 2D-координат радужки (`IRIS` `468`, `473`) или середину уголков глаза (`362/263` для левого, `33/133` для правого), получив 3D-точку на передней поверхности $X_{\text{surface}}$.
2. Сдвинуть точку вглубь головы на анатомический радиус глазного яблока $d_{\text{cornea}\to\text{center}} \approx 12.5\text{ мм}$ вдоль единичной нормали лица внутрь головы (`+R_cv[:, 2]` из п. 3.3, так как в OpenCV-координатах $+z$ направлен от камеры внутрь головы):
   $$O_{\text{eyeball}, e} = X_{\text{iris}, e} + d_{\text{cornea}\to\text{center}} \cdot R_{\text{CV}}[:, 2].$$
   Монокулярная оценка этого же центра реализована в [`estimate_3d_eye_center_from_landmarks`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/perspective_normalization.py#L31-L65).
3. Пространственные GT-координаты `eye_centers_world_mm` из метаданных `SYNTHETIC_OWN` **не передаются** в `model(images, head_angles)` при обучении (положение глаза в пространстве не влияет на определение направления взгляда по кропу) и запрещены на инференсе.

### 3.2. MediaPipe: минимальный квадрат глаза и мышц + перспективная нормализация $W$

Для каждой стороны `side ∈ {"left", "right"}` берутся 26 ориентиров из множества $L_{\text{side}} = \text{CONTOURS}_{\text{side}} \cup \text{BROWS}_{\text{side}}$ (16 точек векового контура глаза + 10 точек брови):
$$p_{\min} = \min_{i \in L_{\text{side}}} p_i, \quad p_{\max} = \max_{i \in L_{\text{side}}} p_i, \quad c = \frac{p_{\min} + p_{\max}}{2}, \quad L = 1.2 \cdot \max\bigl((p_{\max} - p_{\min})_x,\; (p_{\max} - p_{\min})_y\bigr).$$

1. **Базовый аффинный кроп ДО нормализации (`square_eye_crop`):** `128×128`, `uint8 [0, 255]`, масштабирование без поворота.
2. **Перспективная нормализация виртуальной камеры `W` ([`perspective_normalization.py`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/perspective_normalization.py)):**
   По матрице камеры $K$ (из `camera_matrix` / `Camera.mat` / `SYNTH_CAMERA_K` / оценки пинхола), 3D-центру $o_{\text{cam}}$ и $R_{\text{head}} = R_{\text{CV}}$:
   $$z_{\text{virt}} = \frac{o_{\text{cam}}}{\|o_{\text{cam}}\|_2}, \quad y_{\text{virt}} = \frac{z_{\text{virt}} \times R_{\text{head}}[:, 0]}{\|z_{\text{virt}} \times R_{\text{head}}[:, 0]\|_2}, \quad x_{\text{virt}} = y_{\text{virt}} \times z_{\text{virt}}, \quad R_{\text{norm}} = \begin{bmatrix} x_{\text{virt}}^T \\ y_{\text{virt}}^T \\ z_{\text{virt}}^T \end{bmatrix},$$
   $$S_{\text{norm}} = \operatorname{diag}\!\left(1,\; 1,\; \frac{600.0}{\|o_{\text{cam}}\|_2}\right), \quad K_{\text{norm}} = \begin{bmatrix} f_{\text{norm}} & 0 & 64 \\ 0 & f_{\text{norm}} & 64 \\ 0 & 0 & 1 \end{bmatrix} \;(f_{\text{norm}}=1800\text{ для глаз},\; 600\text{ для лица}),$$
   $$W = K_{\text{norm}}\, S_{\text{norm}}\, R_{\text{norm}}\, K^{-1}.$$
   Изображение трансформируется `cv2.warpPerspective(..., W, (128, 128))` и нормируется в `float32 [-1, 1]`: $I_{\text{norm}} = 2 \cdot I_{\text{RGB}}/255 - 1$. Целевые углы и углы головы переводятся в виртуальную камеру через $R_{\text{norm}}$, а на инференсе/пересечении с экраном обращаются через $R_{\text{norm}}^T$.

### 3.3. MediaPipe: поза головы для учёта смещения kappa

MediaPipe возвращает матрицу $M_{\text{MP}} \in \mathbb{R}^{4 \times 4}$, чья верхне-левая подматрица $A = M_{\text{MP}}[0:3, 0:3]$ содержит масштаб лица и задана в системе координат MediaPipe ($+x$ вправо, $+y$ вверх, $+z$ к камере). В [`vision.py`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/vision.py#L118-L147) реализовано:

1. Ортонормирование без масштаба через SVD: $A = U \Sigma V^T$, $R_{\text{MP}} = U V^T$, $\det(R_{\text{MP}}) = +1$ ($\sigma_{\min} \ge 10^{-10}$, анизотропия $\le 0.05$).
2. Перевод в OpenCV-базис матрицей $S = \operatorname{diag}(1, -1, -1)$: $R_{\text{CV}} = S R_{\text{MP}} S$, $n = -S R_{\text{MP}} e_3 = R_{\text{CV}}[:, 2]$.
3. Углы головы `[roll, pitch, yaw]`:
   $$\text{pitch} = \operatorname{atan2}\bigl(n_y,\; \sqrt{n_x^2 + n_z^2}\bigr), \quad \text{yaw} = \operatorname{atan2}(n_x, n_z), \quad \text{roll} = \operatorname{atan2}\bigl((R_{\text{CV}})_{1,0},\; (R_{\text{CV}})_{0,0}\bigr).$$

На 320 кадрах EVE прежний прямой Euler ZYX без SVD и $S$ давал корреляцию с `EVE head_pose` по `pitch` $-0.181$ (`MAE = 12.763°`), текущая реализация — $+0.9598$ (`MAE = 0.876°`) по `pitch` и $+0.9185$ (`MAE = 3.213°`) по `yaw`.

### 3.4. Ring buffer и видеомодель направления взгляда

- **Кольцевой буфер ([`StereoRingBuffer`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/ring_buffer.py)):** FIFO-буфер ёмкостью $T = 32$ моментов времени; на каждом шаге 4 кропа в порядке $S = [\text{(cam\_left, left)},\; \text{(cam\_left, right)},\; \text{(cam\_right, left)},\; \text{(cam\_right, right)}]$ размером `128×128`. Заполненный буфер выдаёт тензоры `images: [1, 32, 4, 3, 128, 128]` (`float32 [-1, 1]`), `head_angles: [1, 32, 4, 2]`, опционально `faces: [1, 32, 2, 3, 128, 128]` и `norm_rotations: [1, 32, 4, 3, 3]`.
- **Почему потоки обрабатываются независимо и как сделать межкамерный fusion:**
  В `EyeNet` и `STGazeVideo` вход `[B, T, S, ...]` сворачивается в `B*S`, чтобы (a) сохранять 1:1 совместимость с чекпоинтом Tier 2 `eve_eyenet_GRU.pt` (`fc_common` `130→128` на 1 поток) и (б) обучать одну модель одновременно на `S=2` (фото) и `S=4` (стереовидео). Реализовать межкамерный fusion можно отдельным residual-слоем после `video_adapter` (`[B, T, 4, 128]` $\to$ cross-view attention/MLP по 2 камерам для каждого глаза с zero-init гейтом и маской для `S=2`).
- **Переход углы $\leftrightarrow$ 3D-вектор взгляда:**
  $$g_x = -\cos(\theta_{\text{pitch}})\sin(\theta_{\text{yaw}}), \quad g_y = -\sin(\theta_{\text{pitch}}), \quad g_z = -\cos(\theta_{\text{pitch}})\cos(\theta_{\text{yaw}}).$$
- **Активные датасеты обучения:** `EVE`, `SYNTHETIC_OWN_VIDEO`, `SYNTHETIC_OWN_STILL`, `MPIIFaceGaze`, `ColumbiaGaze`, `RT-GENE`. **`Gaze360` исключён**, так как средняя дистанция глаз ~2 м не даёт достаточного разрешения глаз.

### 3.5. Исправление kappa и получение истинного вектора взгляда

> [!IMPORTANT]
> **Прибавлять некалиброванное $\kappa$-смещение поверх выхода обученной модели нельзя — это удвоит угловую ошибку.** Все активные выборки обучения (`EVE`, `SYNTHETIC_OWN`, `MPIIFaceGaze`, `ColumbiaGaze`, `RT-GENE`) размечены по **зрительной (визуальной) оси** (цели на экране), а `EyeNet-GRU` уже получает углы головы на вход. Модель выучивает средний популяционный сдвиг $\kappa$ внутри своих весов.

Допустима только **персональная калибровка остаточного индивидуального смещения $\kappa$** по известным точкам экрана ($N \ge 3$ фиксаций):
1. Прокрустова SVD-матрица в [`calibration.fit_rotation`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/calibration.py#L6-L11): $H = B^T A = U \Sigma V^T$, $D = \operatorname{diag}(1, 1, \det(U V^T))$, $R_\kappa = U D V^T$.
2. Перенос персонального смещения $R_{\kappa,\text{head}}$, измеренного в системе головы, в камерную систему при текущем повороте головы $R_{\text{head}}(t) = R_{\text{CV}}(t)$:
   $$\hat{g}_{\text{true}}(t) = R_{\text{head}}(t) \, R_{\kappa,\text{head}} \, R_{\text{head}}(t)^T \, \hat{g}_{\text{model\_cam}}(t), \quad \text{где } \hat{g}_{\text{model\_cam}}(t) = R_{\text{norm}}^T(t) \, \hat{g}_{\text{model\_norm}}(t).$$

### 3.6. Пересечение лучей с плоскостью экрана и курсор

Функция [`geometry.intersect_screen`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/geometry.py#L20-L30) для каждого глаза $e \in \{\text{left}, \text{right}\}$ с центром $O_e$ и истинным направлением $\hat{g}_e = \text{unit}(g_e)$:
$$n = \frac{e_x \times e_y}{\|e_x \times e_y\|_2}, \quad t_e = \frac{n \cdot (p_0 - O_e)}{n \cdot \hat{g}_e} > 0, \quad P_{\text{hit},e} = O_e + t_e \hat{g}_e, \quad \begin{pmatrix} u_e \\ v_e \end{pmatrix} = \arg\min_{uv} \bigl\| [e_x \;\; e_y] uv - (P_{\text{hit},e} - p_0) \bigr\|_2.$$
Координаты курсора получаются объединением $(u_L, v_L)$ и $(u_R, v_R)$.

---

## 4. Соответствие текущей реализации и выявленные разрывы

| Компонент целевого пайплайна | Статус в коде | Конкретное расхождение / замечание |
| --- | --- | --- |
| Минимальный квадрат `глаз + бровь` + перспективная нормализация `W` | Реализовано и подключено | [`perspective_normalization.py`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/perspective_normalization.py) воспроизводит `left_W`/`left_R` EVE с точностью $10^{-4}$; включено через `PERSPECTIVE_NORMALIZATION=True` в обучении и датасетах. |
| Поза головы MediaPipe $\to$ камера | Исправлено и проверено | [`vision.py:118-147`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/vision.py#L118-L147) удаляет масштаб через SVD и применяет `S = diag(1, -1, -1)`. |
| Геометрический центр глазного яблока при триангуляции | Требует доработки на стерео-рантайме | `pipeline.py:10` триангулирует только радужку (`468`, `473`); формула сдвига $+12.5\text{ мм} \cdot R_{\text{CV}}[:, 2]$ реализована в монокулярном оценщике `estimate_3d_eye_center_from_landmarks`, а в `SYNTHETIC_OWN` также выявлено расхождение фокусного расстояния между отрендеренным видео (межзрачковая дистанция MediaPipe `92–108 px`) и метаданными `CAMERA_K` (`56–63 px`). |
| Кольцевой буфер `StereoRingBuffer` | Класс реализован и протестирован | [`StereoRingBuffer`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/ring_buffer.py) собран и визуализирован в ноутбуке; отдельного live-демона захвата 2 USB-вебкамер и управления системным курсором ОС ещё нет. |
| Межкамерное слияние 4 потоков в модели | Реализовано (`CrossViewFusionAdapter`) | [`cross_view_adapter.py`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/cross_view_adapter.py) и [`cross_view_fusion_adapter_experiments.ipynb`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/notebooks/training/cross_view_fusion_adapter_experiments.ipynb): 4 места подключения (`before_temporal`, `after_temporal`, `after_gru`, `before_and_after_gru`), размерности `16–128`, `mlp`/`attention`, zero-init на шаге 0 и обход `S=2`. |
| Унификация каналов (`3×[-1,1]` vs `4×[0,1]`) | Разрыв только в `pipeline.py` | Датасеты, трейнер и `StereoRingBuffer` используют 3 канала `float32 [-1, 1]`; старый `pipeline.py` даёт 4 канала `[0, 1]` и используется только в `gaze_input_pipeline.ipynb`. |
| Линейка из 18 видеомоделей Google Sheets | Подключены 2 из 18 (`Tier 0/1/2`) | Реально исполняются `EyeNet-GRU` и `ST-Gaze` (все три тира); остальные 16 либо имеют несовместимую задачу/сенсор, либо не интегрированы/не имеют открытых весов (детали в `docs/models/video_training_tiers.csv`). |
| Учёт смещения $\kappa$ с позой головы | Только offline `calibration.py` | Нет онлайн-обёртки $R_{\text{head}}(t)\,R_{\kappa,\text{head}}\,R_{\text{head}}(t)^T\,R_{\text{norm}}^T(t)\,\hat{g}_{\text{model\_norm}}(t)$ поверх live-выхода. |
| Пересечение с экраном `intersect_screen` | Готово геометрически | [`geometry.intersect_screen`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/geometry.py#L20-L30) и `video_evaluation.py` проверяются с допуском репроекции $\le 1$ px. |
