# Видеоаугментации для оценки направления взгляда: параметры, визуальные примеры и результаты исследований

Подробные описания всех операций лаборатории: [каталог аугментаций](video_augmentation_catalog.md). Разбор ThinPlateSpline, закрытия глаз в отдельных кадрах и опубликованных абляций: [закрытие глаз и деформации](occlusion_and_deformation.md). Отдельная проверка PiecewiseAffine, CoarseDropout, Erasing и Perspective: [влияние на признаки глаза и метки](four_augmentations_target_validity.md).

## Оглавление

1. [Что известно о влиянии на точность](#1-что-известно-о-влиянии-на-точность)
2. [Визуальное сравнение на EVE](#2-визуальное-сравнение-на-eve)
3. [Параметры и применение основных преобразований](#3-параметры-и-применение-основных-преобразований)
4. [Специфика видео: параметры во времени](#4-специфика-видео-параметры-во-времени)
5. [Геометрические преобразования и качество метки](#5-геометрические-преобразования-и-качество-метки)
6. [Каталог 84 вариантов и их параметры](#6-каталог-84-вариантов-и-их-параметры)
7. [Что показывает ноутбук](#7-что-показывает-ноутбук)

**Главный результат:** эффект зависит от данных, модели и условий оценки. Опубликованные эксперименты показывают и улучшение, и ухудшение. Найденные численные результаты ниже не являются измерениями твоей системы: целевая модель ещё не обучена. Для большинства отдельных операций из лаборатории найденных мной численных абляций именно на двухкамерном видеовзгляде нет.

## 1. Что известно о влиянии на точность

### 1.1. Направление взгляда: аугментация не всегда уменьшает ошибку

Bao и соавторы сравнили оценку взгляда при переносе между датасетами: `E` — ETH-XGaze, `G` — Gaze360, `M` — MPIIFaceGaze, `D` — EyeDiap. Стрелка означает исходные и целевые данные. Числа — **средняя угловая ошибка в градусах, меньше лучше**, таблица 6 статьи. `RAT` — обучение с аугментацией в исходном домене; `RUDA` дополнительно использует адаптацию к целевым данным без меток взгляда. Поэтому строку `Rotation+RUDA` нельзя трактовать как эффект одного только поворота или как модель без доступа к целевым изображениям. [Статья Bao et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Bao_Generalizing_Gaze_Estimation_With_Rotation_Consistency_CVPR_2022_paper.pdf).

| Метод | ETH-XGaze→MPIIFaceGaze | ETH-XGaze→EyeDiap | Gaze360→MPIIFaceGaze | Gaze360→EyeDiap |
| --- | --- | --- | --- | --- |
| ResNet18 | 8.20 | 7.16 | 7.74 | 7.64 |
| Geometry+RAT | 9.75 | 8.50 | 7.88 | 7.41 |
| Noise+RAT | 8.70 | 8.12 | 7.80 | 7.65 |
| Rotation+RAT | 7.92 | 7.44 | 7.60 | 7.10 |
| Rotation+RUDA(ours) | 5.70 | 6.29 | 6.20 | 5.86 |

В этом конкретном сравнении масштабирование/сдвиг и шум в схеме `+RAT` дали разный результат в зависимости от переноса; в нескольких столбцах ошибка выросла относительно ResNet18. Статья исследует нормализованные изображения лица и адаптацию, а не твою двухкамерную видеомодель. Параметры интенсивности этих групп в таблице результатов не раскрыты: подставлять произвольные границы было бы неверно.

### 1.2. Освещение и фон при синтезе лиц

Qin и соавторы добавляли цветной фон, изображения сцен и слабый свет к синтезированным видам лица. Таблица 2 статьи сообщает среднюю угловую ошибку в градусах; строки добавляются последовательно, поэтому разница между ними не изолирует только одну переменную при всех остальных условиях. Первый столбец — `MPII-NV`, второй — `XGazeF-NV`; они используют разные исходные данные и протоколы. Это синтез лиц по снимкам, не результат для EVE-видео. [Qin et al., CVPRW 2022](https://openaccess.thecvf.com/content/CVPR2022W/GAZE/papers/Qin_Learning-by-Novel-View-Synthesis_for_Full-Face_Appearance-Based_3D_Gaze_Estimation_CVPRW_2022_paper.pdf).

| Условия | MPII-NV | XGazeF-NV |
| --- | --- | --- |
| Black | 26.0 | 21.6 |
| + Color (1:1) | 17.8 | 18.7 |
| + Scene (1:1:3) | 14.4 | 12.9 |
| + Weak-light | 14.0 | 11.2 |

### 1.3. Согласованность во времени: результат из другой задачи

В эксперименте распознавания действий на UCF-101 Choi сравнил применение фотометрических и геометрических преобразований отдельно на каждом кадре с согласованным преобразованием последовательности. Показатель — `Top-1 accuracy`, %, больше лучше; использована схема полуконтролируемого обучения и указанное в исследовании подмножество размеченных данных. Это исследование показывает эффект в **распознавании действий**, а не прямой прирост точности взгляда. [Диссертация Choi, таблица 5.2](https://vtechworks.lib.vt.edu/bitstream/handle/10919/101780/Choi_J_D_2021.pdf?isAllowed=y&sequence=1).

| Способ | Набор и протокол | Top-1, % |
| --- | --- | --- |
| Per-frame | UCF-101 20% labels | 44.17 |
| Temporally-coherent | UCF-101 20% labels | 53.37 |

Это не означает, что все параметры должны быть неизменными в видео. В DynaAugment исследовали **плавное изменение интенсивности во времени** для видеораспознавания; оно отличается от независимого сильного скачка на каждом кадре. [Kim et al., ICLR 2023](https://arxiv.org/abs/2206.15015).

### 1.4. Числа в этой документации и CSV

[CSV с опубликованными результатами](assets/published_augmentation_results.csv) извлечён кодом из текстового представления PDF; в нём указаны источник, метод, набор, метрика и значение. Таблицы выше сформированы из этого CSV. [Код извлечения](scripts/extract_published_results.py) читает текст, полученный из PDF через `pdftotext`. Это цитирование результатов статей, не собственный эксперимент на EVE. При сравнении нельзя смешивать `°` и `%`, разные наборы, исходные модели и наличие адаптации.

## 2. Визуальное сравнение на EVE

На каждой панели слева исходный квадрат глаза с бровью, справа одно преобразование. Это кадр реального фрагмента EVE, а не результаты сети. Названия операций, seed, индекс кадра и их фактические параметры сохранены в [CSV примеров](assets/eve_augmentation_examples.csv). [Код построения листов каталога](scripts/create_eve_catalog.py) берёт параметры из выполненного ноутбука. Изображение позволяет оценить видимое искажение, но не определяет, улучшится ли после него точность модели.

![Сравнение восьми аугментаций на кадре EVE](assets/eve_augmentation_comparison.png)

Ниже показаны все варианты лаборатории: на листах изображён только результат, исходное изображение доступно в панели выше. Повороты, инверсия, погодные эффекты и сильные деформации включены для просмотра; наличие примера не означает, что операция подходит для обучения взгляду. Часть таких преобразований изменяет геометрию либо удаляет признаки глаза.

![Каталог визуальных примеров 1](assets/eve_catalog_01.png)

![Каталог визуальных примеров 2](assets/eve_catalog_02.png)

![Каталог визуальных примеров 3](assets/eve_catalog_03.png)

![Каталог визуальных примеров 4](assets/eve_catalog_04.png)

![Каталог визуальных примеров 5](assets/eve_catalog_05.png)

![Каталог визуальных примеров 6](assets/eve_catalog_06.png)

![Каталог визуальных примеров 7](assets/eve_catalog_07.png)

## 3. Параметры и применение основных преобразований

### 3.1. Примеры параметров, использованных в конкретных работах

| Источник и задача | Операция | Опубликованный параметр | Что означает и чего результат не доказывает |
|---|---|---|---|
| NVIDIA TAO GazeNet, пример конфигурации | `gamma` | `gamma_min=0.9`, `gamma_max=1.1`, вероятность `0.1` | Значения примера конфигурации модели; их эффективность отдельно не измерена в этой документации. |
| NVIDIA TAO GazeNet | размытие | ядра `1, 3, 5, 7, 9`, вероятность по умолчанию `0.0` | Это набор допускаемых размеров в примере, при нулевой вероятности размытие не применяется. |
| NVIDIA TAO GazeNet | сдвиг bounding box | максимум `0.16`, вероятность `0.9` | Параметры примера GazeNet, не установленный оптимум для квадратного кропа с бровью. |
| Pylids, сегментация век на близком изображении глаза | JPEG | качество от `32` до `8` с шагом `8` | Сильное покадровое сжатие; результат для сегментации век на близкой камере нельзя приравнять к ошибке RGB-модели взгляда. |
| Pylids, сегментация век | освещённость | четыре уровня с добавлением `35` к яркости на каждом уровне, ограничение `255` | Авторы создавали контролируемую помеху; это не оптимальное усиление для веб-камеры. |
| Pylids, сегментация век | поворот | шаг `5°`; при `15°` и `20°` глаз частично выходил за кадр | Поворот может удалить края глаза; для 3D-направления также нужно определить преобразование метки. |
| Pylids, сегментация век | размытие движения | интенсивность от `20` до `80`, угол от `−45°` до `45°` | Числа относятся к реализации imgaug; они не обязаны совпадать с аргументами Albumentations. |

Источники параметров: [NVIDIA TAO GazeNet](https://docs.nvidia.com/tao/tao-toolkit-archive/tao-40-1/text/gaze_estimation/gaze_estimation.html), [работа Pylids, приложение A](https://link.springer.com/content/pdf/10.3758/s13428-023-02266-3.pdf). В Pylids исследуется сегментация век на изображениях камеры около глаза; эти параметры нельзя объявить оптимальными для двух удалённых камер.

### 3.2. Сравнение семейств по влиянию на изображение и возможному применению

| Семейство и примеры | Какой параметр управляет эффектом | Когда имеет смысл исследовать | Что происходит при увеличении силы |
|---|---|---|---|
| Яркость / контраст: `RandomBrightnessContrast`, `AutoContrast`, `CLAHE` | `brightness_limit`, `contrast_limit`, `clip_limit`, размер сетки | Разные экспозиция, сенсоры и контраст при освещении. | Возрастают пересветы или потеря деталей; `CLAHE` также может усилить шум и изменить локальный контраст. |
| `RandomGamma`, `RandomToneCurve` | `gamma_limit`, форма тоновой кривой | Нелинейная передача яркости и тёмные участки. | Может исчезать граница тёмного зрачка; гамма не эквивалентна физическому увеличению экспозиции. |
| Цвет: `ColorJitter`, `HueSaturationValue`, `RGBShift`, `PlanckianJitter` | амплитуда яркости, насыщенности, hue, каналов или температуры | Различия освещения и баланса белого двух камер. | Сильный сдвиг меняет цвет радужки и кожи неестественно. |
| Разрешение и фокус: `Downscale`, `GaussianBlur`, `Defocus`, `AdvancedBlur` | `scale_range`, сигма и размер ядра | Дефокус и слабая детализация реальных камер. | Удаляются высокочастотные границы; последующее увеличение размера не возвращает уничтоженные детали. |
| Движение: `MotionBlur` | размер, угол и асимметрия ядра | Смазывание при движении головы или глаза. | Текстура и границы размазываются. Один фильтр не воспроизводит интегрирование реального непрерывного движения в течение экспозиции. |
| Шум: `GaussNoise`, `ISONoise`, `ShotNoise`, `AdditiveNoise` | стандартное отклонение, интенсивность, распределение | Низкое освещение и шумы сенсора. | При высокой амплитуде теряется слабый контур радужки; временная структура шума влияет на видео отдельно от амплитуды. |
| Сжатие: `ImageCompression` | формат и `quality_range` | Покадровые JPEG/WEBP-артефакты. | Блоки и потери высокочастотных деталей; JPEG не моделирует межкадровые зависимости H.264/H.265. |
| Неравномерный свет: `Illumination`, `RandomShadow`, `PlasmaShadow` | интенсивность, геометрия, положение тени | Тень от лица, экрана или источников света. | Можно искусственно скрыть глаз; стационарная тень может стать неестественной при движении. |
| Окклюзия: `CoarseDropout`, `GridDropout`, `PixelDropout`, `Erasing` | число, размер, цвет и положение отверстий | Устойчивость к частичному перекрытию. | Метка взгляда остаётся записанной, но пиксельных данных для её восстановления может не остаться. |
| Геометрия: `Affine`, `RandomResizedCrop`, `Perspective`, `HorizontalFlip` | угол, сдвиг, масштаб, рамка и перспектива | Вариативность кадрирования и ошибок детектора. | Может измениться положение или видимость глаза. Без преобразования калибровки и меток демонстрация не является корректным обучающим примером. |
| Сильное разрушение: `RandomGridShuffle`, `InvertImg`, `VerticalFlip`, `Solarize` | сетка, порог или выбор операции | Контроль устойчивости и изучение пределов модели. | Меняет структуру и цвет изображения настолько, что сцена может не соответствовать задаче. Не считается рекомендованным набором. |

Параметры в таблице — названия интерфейса Albumentations. Фактические значения примеров в лаборатории зависят от настроек конкретной ячейки; [CSV с параметрами изображений каталога](assets/eve_catalog_params.csv). Описание поддерживаемых операций: [Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

## 4. Специфика видео: параметры во времени

Для последовательности `I_t` нужно отдельно задать закон изменения параметра `a_t`, а не только диапазон `a`:

| Режим | Определение | Что моделирует / ограничение |
|---|---|---|
| Постоянный на клип | `a_t = a` для всех кадров | Постоянная экспозиция, баланс белого или фокус в коротком окне. Удаляет искусственные случайные скачки параметра, но не моделирует автоэкспозицию. |
| Плавный во времени | `a_t = (1−λ_t)a_0 + λ_t a_1` | Постепенную смену света или автоэкспозиции. `λ_t` надо задать и ограничить; резкие скачки здесь не моделируются. |
| Независимый по кадрам | `a_t` выбирается отдельно | Может воспроизвести отдельные виды мерцания или нестабильности, но может создать нереалистичное мерцание. Для сенсорного шума важна также независимость самого шумового поля. |
| Постоянные параметры и случайный шум по кадрам | Распределение шума фиксировано, реализации `ε_t` различаются | Более подходящее описание ряда шумов сенсора, если оно подтверждено для камеры; не равно фиксированному рисунку шума. |

Лаборатория Albumentations применяет общие параметры к `images` на клип. Для некоторых шумовых операций при этом повторяется и рисунок шума; это видно в просмотре и не следует автоматически считать точной моделью сенсора. Для объективного сравнения этих временных режимов по ошибке твоей модели собственных измерений пока нет.

## 5. Геометрические преобразования и качество метки

При преобразовании пикселей матрицей `H`, если первоначальная проекция `p ~ P X`, новая проекция `p' ~ H P X`; следовательно, для того же 3D-мира в новых пиксельных координатах `P' = H P`. Для нелинейной дисторсии одной такой матрицы в общем случае недостаточно. Точки, маски, порядок глаз и камер и видимость должны соответствовать выбранному преобразованию. Для отражения и вращения нужно явно различать изменение системы координат изображения и физическое изменение сцены; статья Bao использует конкретное определение преобразования 3D-направления. [Bao et al.](https://openaccess.thecvf.com/content/CVPR2022/papers/Bao_Generalizing_Gaze_Estimation_With_Rotation_Consistency_CVPR_2022_paper.pdf).

Визуальные ячейки `Affine`, `HorizontalFlip`, `Perspective`, `ElasticTransform` и другие в ноутбуке **не преобразуют метки и матрицы камер**. Их видео предназначены для исследования изображения, а не для прямой подачи как размеченных обучающих примеров.

## 6. Каталог 84 вариантов и их параметры

В таблице приведены параметры, использованные для создания изображений на листах выше. Значения прочитаны из конфигураций ноутбука и сохранены в CSV; это не вывод об их оптимальности. Если результат на листе был другого размера, он масштабирован только для отображения. Некоторые операции могут выглядеть почти одинаково на данном кадре или при выбранном seed.

| № | Операция | Параметры визуального примера |
| --- | --- | --- |
| 1 | `AdditiveNoise` | `{"noise_type": "uniform", "spatial_mode": "constant", "noise_params": null, "approximation": 1.0}` |
| 2 | `AdvancedBlur` | `{"blur_limit": [3, 7], "sigma_x_limit": [0.2, 1.0], "sigma_y_limit": [0.2, 1.0], "rotate_limit": [-90, 90], "beta_limit": [0.5, 8.0], "noise_limit": [0.9, 1.1]}` |
| 3 | `Affine` | `{"scale": [1.0, 1.0], "translate_percent": null, "translate_px": null, "rotate": [-10, 10], "shear": [0.0, 0.0], "interpolation": 1, "mask_interpolation": 0, "fit_output": false, "keep_ratio": false, "rotate_method": "largest_box", "balanced_scale": false, "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 4 | `AutoContrast` | `{"cutoff": 0, "ignore": null, "method": "cdf"}` |
| 5 | `Blur` | `{"blur_limit": [3, 7]}` |
| 6 | `CLAHE` | `{"clip_limit": 4.0, "tile_grid_size": [8, 8]}` |
| 7 | `CenterCrop` | `{"pad_if_needed": false, "pad_position": "center", "border_mode": 0, "fill": 0.0, "fill_mask": 0.0, "height": 224, "width": 224}` |
| 8 | `ChannelDropout` | `{"channel_drop_range": [1, 1], "fill": 0}` |
| 9 | `ChannelShuffle` | `{}` |
| 10 | `ChromaticAberration` | `{"primary_distortion_limit": [-0.02, 0.02], "secondary_distortion_limit": [-0.05, 0.05], "mode": "green_purple", "interpolation": 1}` |
| 11 | `CoarseDropout` | `{"num_holes_range": [1, 2], "hole_height_range": [0.1, 0.2], "hole_width_range": [0.1, 0.2], "fill": 0, "fill_mask": null}` |
| 12 | `ColorJitter` | `{"brightness": [0.8, 1.2], "contrast": [0.8, 1.2], "saturation": [0.8, 1.2], "hue": [-0.5, 0.5]}` |
| 13 | `Crop` | `{"x_min": 8, "y_min": 8, "x_max": 248, "y_max": 248, "pad_if_needed": false, "pad_position": "center", "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 14 | `Defocus` | `{"radius": [3, 10], "alias_blur": [0.1, 0.5]}` |
| 15 | `Downscale` | `{"scale_range": [0.25, 0.25], "interpolation_pair": {"upscale": 0, "downscale": 0}}` |
| 16 | `ElasticTransform` | `{"alpha": 1, "sigma": 50, "interpolation": 1, "approximate": false, "same_dxdy": false, "mask_interpolation": 0, "noise_distribution": "gaussian", "keypoint_remapping_method": "mask", "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 17 | `Emboss` | `{"alpha": [0.2, 0.5], "strength": [0.2, 0.7]}` |
| 18 | `Equalize` | `{"mode": "cv", "by_channels": true, "mask": null, "mask_params": []}` |
| 19 | `Erasing` | `{"scale": [0.02, 0.33], "ratio": [0.3, 3.3], "fill": 0, "fill_mask": null}` |
| 20 | `FancyPCA` | `{"alpha": 0.1}` |
| 21 | `GaussNoise` | `{"std_range": [0.2, 0.44], "mean_range": [0.0, 0.0], "per_channel": true, "noise_scale_factor": 1}` |
| 22 | `GaussianBlur` | `{"blur_limit": 0, "sigma_limit": [0.5, 3.0]}` |
| 23 | `GlassBlur` | `{"sigma": 0.7, "max_delta": 4, "iterations": 2, "mode": "fast"}` |
| 24 | `GridDistortion` | `{"num_steps": 5, "distort_limit": [-0.3, 0.3], "interpolation": 1, "normalized": true, "mask_interpolation": 0, "keypoint_remapping_method": "mask", "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 25 | `GridDropout` | `{"ratio": 0.5, "random_offset": true, "unit_size_range": null, "holes_number_xy": null, "shift_xy": [0, 0], "fill": 0, "fill_mask": null}` |
| 26 | `HorizontalFlip` | `{}` |
| 27 | `HueSaturationValue` | `{"hue_shift_limit": [-20, 20], "sat_shift_limit": [-30, 30], "val_shift_limit": [-20, 20]}` |
| 28 | `ISONoise` | `{"color_shift": [0.01, 0.05], "intensity": [0.1, 0.5]}` |
| 29 | `Illumination` | `{"mode": "linear", "intensity_range": [0.01, 0.2], "effect_type": "both", "angle_range": [0, 360], "center_range": [0.1, 0.9], "sigma_range": [0.2, 1.0]}` |
| 30 | `ImageCompression` | `{"compression_type": "jpeg", "quality_range": [99, 100]}` |
| 31 | `InvertImg` | `{}` |
| 32 | `LongestMaxSize` | `{"max_size": 220, "max_size_hw": null, "interpolation": 1, "mask_interpolation": 0, "area_for_downscale": null}` |
| 33 | `MedianBlur` | `{"blur_limit": [3, 7]}` |
| 34 | `Morphological` | `{"scale": [2, 3], "operation": "dilation"}` |
| 35 | `MotionBlur` | `{"blur_limit": [3, 7], "allow_shifted": true, "angle_range": [0, 360], "direction_range": [-1.0, 1.0]}` |
| 36 | `MultiplicativeNoise` | `{"multiplier": [0.9, 1.1], "per_channel": false, "elementwise": false}` |
| 37 | `OpticalDistortion` | `{"distort_limit": [-0.05, 0.05], "interpolation": 1, "mask_interpolation": 0, "mode": "camera", "keypoint_remapping_method": "mask", "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 38 | `Pad` | `{"padding": 12, "fill": 0, "fill_mask": 0, "border_mode": 0}` |
| 39 | `PadIfNeeded` | `{"min_height": 280, "min_width": 280, "pad_height_divisor": null, "pad_width_divisor": null, "position": "center", "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 40 | `Perspective` | `{"scale": [0.05, 0.1], "keep_size": true, "fit_output": false, "interpolation": 1, "mask_interpolation": 0, "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 41 | `PiecewiseAffine` | `{"scale": [0.03, 0.05], "nb_rows": [4, 4], "nb_cols": [4, 4], "interpolation": 1, "mask_interpolation": 0, "absolute_scale": false, "keypoint_remapping_method": "mask", "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 42 | `PixelDropout` | `{"dropout_prob": 0.01, "per_channel": false, "drop_value": 0, "mask_drop_value": null}` |
| 43 | `PlanckianJitter` | `{"mode": "blackbody", "temperature_limit": null, "sampling_method": "uniform"}` |
| 44 | `PlasmaBrightnessContrast` | `{"brightness_range": [-0.3, 0.3], "contrast_range": [-0.3, 0.3], "plasma_size": 256, "roughness": 3.0}` |
| 45 | `PlasmaShadow` | `{"shadow_intensity_range": [0.3, 0.7], "plasma_size": 256, "roughness": 3.0}` |
| 46 | `Posterize` | `{"num_bits": 4}` |
| 47 | `RGBShift` | `{"r_shift_limit": [-20, 20], "g_shift_limit": [-20, 20], "b_shift_limit": [-20, 20]}` |
| 48 | `RandomBrightnessContrast` | `{"brightness_limit": [-0.2, 0.2], "contrast_limit": [-0.2, 0.2], "brightness_by_max": true, "ensure_safe_range": false}` |
| 49 | `RandomCrop` | `{"pad_if_needed": false, "pad_position": "center", "border_mode": 0, "fill": 0.0, "fill_mask": 0.0, "height": 224, "width": 224}` |
| 50 | `RandomCropFromBorders` | `{"crop_left": 0.1, "crop_right": 0.1, "crop_top": 0.1, "crop_bottom": 0.1}` |
| 51 | `RandomFog` | `{"alpha_coef": 0.08, "fog_coef_range": [0.3, 1]}` |
| 52 | `RandomGamma` | `{"gamma_limit": [80, 120]}` |
| 53 | `RandomGravel` | `{"gravel_roi": [0.1, 0.4, 0.9, 0.9], "number_of_patches": 2}` |
| 54 | `RandomGridShuffle` | `{"grid": [3, 3]}` |
| 55 | `RandomRain` | `{"slant_range": [-10, 10], "drop_length": null, "drop_width": 1, "drop_color": [200, 200, 200], "blur_value": 7, "brightness_coefficient": 0.7, "rain_type": "default"}` |
| 56 | `RandomResizedCrop` | `{"scale": [0.08, 1.0], "ratio": [0.75, 1.3333333333333333], "interpolation": 1, "mask_interpolation": 0, "area_for_downscale": null, "size": [256, 256]}` |
| 57 | `RandomRotate90` | `{}` |
| 58 | `RandomScale` | `{"scale_limit": [-0.1, 0.1], "interpolation": 1, "mask_interpolation": 0, "area_for_downscale": null}` |
| 59 | `RandomShadow` | `{"shadow_roi": [0, 0.5, 1, 1], "num_shadows_limit": [1, 2], "shadow_dimension": 5, "shadow_intensity_range": [0.5, 0.5]}` |
| 60 | `RandomSizedCrop` | `{"w2h_ratio": 1.0, "interpolation": 1, "mask_interpolation": 0, "area_for_downscale": null, "min_max_height": [200, 240], "size": [256, 256]}` |
| 61 | `RandomSnow` | `{"brightness_coeff": 2.5, "snow_point_range": [0.1, 0.3], "method": "bleach"}` |
| 62 | `RandomSunFlare` | `{"flare_roi": [0, 0, 1, 0.5], "src_radius": 400, "src_color": [255, 255, 255], "angle_range": [0, 1], "num_flare_circles_range": [6, 10], "method": "overlay"}` |
| 63 | `RandomToneCurve` | `{"scale": 0.1, "per_channel": false}` |
| 64 | `Resize` | `{"interpolation": 1, "mask_interpolation": 0, "area_for_downscale": null, "height": 256, "width": 256}` |
| 65 | `RingingOvershoot` | `{"blur_limit": [7, 15], "cutoff": [0.7853981633974483, 1.5707963267948966]}` |
| 66 | `Rotate` | `{"limit": [-90, 90], "interpolation": 1, "border_mode": 0, "rotate_method": "largest_box", "crop_border": false, "mask_interpolation": 0, "fill": 0, "fill_mask": 0}` |
| 67 | `SafeRotate` | `{"limit": [-90, 90], "interpolation": 1, "border_mode": 0, "rotate_method": "largest_box", "mask_interpolation": 0, "fill": 0, "fill_mask": 0}` |
| 68 | `SaltAndPepper` | `{"amount": [0.01, 0.06], "salt_vs_pepper": [0.4, 0.6]}` |
| 69 | `Sharpen` | `{"alpha": [0.2, 0.5], "lightness": [0.5, 1.0], "method": "kernel", "kernel_size": 5, "sigma": 1.0}` |
| 70 | `ShiftScaleRotate` | `{"shift_limit": [-0.0625, 0.0625], "scale_limit": [-0.1, 0.1], "rotate_limit": [-45, 45], "interpolation": 1, "border_mode": 0, "shift_limit_x": null, "shift_limit_y": null, "rotate_method": "largest_box", "mask_interpolation": 0, "fill": 0, "fill_mask": 0}` |
| 71 | `ShotNoise` | `{"scale_range": [0.1, 0.3]}` |
| 72 | `SmallestMaxSize` | `{"max_size": 220, "max_size_hw": null, "interpolation": 1, "mask_interpolation": 0, "area_for_downscale": null}` |
| 73 | `Solarize` | `{"threshold_range": [0.5, 0.5]}` |
| 74 | `Spatter` | `{"mean": [0.65, 0.65], "std": [0.3, 0.3], "gauss_sigma": [2, 2], "cutout_threshold": [0.68, 0.68], "intensity": [0.6, 0.6], "mode": "rain", "color": null}` |
| 75 | `SquareSymmetry` | `{}` |
| 76 | `Superpixels` | `{"p_replace": [0, 0.1], "n_segments": [100, 100], "max_size": 128, "interpolation": 1}` |
| 77 | `ThinPlateSpline` | `{"scale_range": [0.2, 0.4], "num_control_points": 4, "interpolation": 1, "mask_interpolation": 0, "keypoint_remapping_method": "mask", "border_mode": 0, "fill": 0, "fill_mask": 0}` |
| 78 | `ToGray` | `{"num_output_channels": 3, "method": "weighted_average"}` |
| 79 | `ToSepia` | `{}` |
| 80 | `Transpose` | `{}` |
| 81 | `UnsharpMask` | `{"blur_limit": [3, 7], "sigma_limit": 0.0, "alpha": [0.2, 0.5], "threshold": 10}` |
| 82 | `VerticalFlip` | `{}` |
| 83 | `XYMasking` | `{"num_masks_x": 1, "num_masks_y": 0, "mask_x_length": [8, 20], "mask_y_length": 0, "fill": 0, "fill_mask": null}` |
| 84 | `ZoomBlur` | `{"max_factor": [1, 1.31], "step_factor": [0.01, 0.03]}` |

## 7. Что показывает ноутбук

Открой `mvp/notebooks/aug/video_augmentation_lab.ipynb`. В первой ячейке задаются камера, глаз, диапазон кадров, квадратный кроп с бровью и seed. В ячейке каждой операции можно изменить `params`; `enabled=True` включает её в итоговую комбинацию, `probability` задаёт вероятность. Для просмотра каждой операции используется `PREVIEW_FRAMES`, последняя ячейка обрабатывает весь загруженный клип. Изменив ячейку настройки, нужно выполнить её снова перед итоговой. Квадрат фиксируется по первому кадру выбранного фрагмента; это не проверка сопровождения.

84 визуальные операции выполнены средствами установленной Albumentations; остальные библиотеки в этой лаборатории не реализованы. [Каталог Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/), [Kornia VideoSequential](https://kornia.readthedocs.io/en/stable/augmentation.container.html), [TorchVision v2](https://docs.pytorch.org/vision/stable/transforms.html), [PyTorchVideo](https://pytorchvideo.readthedocs.io/en/stable/api/transforms/transforms.html).
