# Каталог аугментаций видеолаборатории

Здесь собраны описания из [ноутбука видеоаугментаций](../../mvp/notebooks/aug/video_augmentation_lab.ipynb): что делает каждая операция и какие её параметры можно менять. Каждую операцию можно посмотреть на видео и настроить в её ячейке ноутбука. Иллюстрации для сравнения находятся в [основной статье](video_augmentations.md). Описание операции само по себе не означает, что она сохраняет корректность направления взгляда или улучшает точность.

Разбор деформации TPS и закрытия глаз с опубликованными результатами — [отдельно](occlusion_and_deformation.md).

## Оглавление

- [1. AdditiveNoise](#augmentation-1)
- [2. AdvancedBlur](#augmentation-2)
- [3. Affine](#augmentation-3)
- [4. AutoContrast](#augmentation-4)
- [5. Blur](#augmentation-5)
- [6. CLAHE](#augmentation-6)
- [7. CenterCrop](#augmentation-7)
- [8. ChannelDropout](#augmentation-8)
- [9. ChannelShuffle](#augmentation-9)
- [10. ChromaticAberration](#augmentation-10)
- [11. CoarseDropout](#augmentation-11)
- [12. ColorJitter](#augmentation-12)
- [13. Crop](#augmentation-13)
- [14. Defocus](#augmentation-14)
- [15. Downscale](#augmentation-15)
- [16. ElasticTransform](#augmentation-16)
- [17. Emboss](#augmentation-17)
- [18. Equalize](#augmentation-18)
- [19. Erasing](#augmentation-19)
- [20. FancyPCA](#augmentation-20)
- [21. GaussNoise](#augmentation-21)
- [22. GaussianBlur](#augmentation-22)
- [23. GlassBlur](#augmentation-23)
- [24. GridDistortion](#augmentation-24)
- [25. GridDropout](#augmentation-25)
- [26. HorizontalFlip](#augmentation-26)
- [27. HueSaturationValue](#augmentation-27)
- [28. ISONoise](#augmentation-28)
- [29. Illumination](#augmentation-29)
- [30. ImageCompression](#augmentation-30)
- [31. InvertImg](#augmentation-31)
- [32. LongestMaxSize](#augmentation-32)
- [33. MedianBlur](#augmentation-33)
- [34. Morphological](#augmentation-34)
- [35. MotionBlur](#augmentation-35)
- [36. MultiplicativeNoise](#augmentation-36)
- [37. OpticalDistortion](#augmentation-37)
- [38. Pad](#augmentation-38)
- [39. PadIfNeeded](#augmentation-39)
- [40. Perspective](#augmentation-40)
- [41. PiecewiseAffine](#augmentation-41)
- [42. PixelDropout](#augmentation-42)
- [43. PlanckianJitter](#augmentation-43)
- [44. PlasmaBrightnessContrast](#augmentation-44)
- [45. PlasmaShadow](#augmentation-45)
- [46. Posterize](#augmentation-46)
- [47. RGBShift](#augmentation-47)
- [48. RandomBrightnessContrast](#augmentation-48)
- [49. RandomCrop](#augmentation-49)
- [50. RandomCropFromBorders](#augmentation-50)
- [51. RandomFog](#augmentation-51)
- [52. RandomGamma](#augmentation-52)
- [53. RandomGravel](#augmentation-53)
- [54. RandomGridShuffle](#augmentation-54)
- [55. RandomRain](#augmentation-55)
- [56. RandomResizedCrop](#augmentation-56)
- [57. RandomRotate90](#augmentation-57)
- [58. RandomScale](#augmentation-58)
- [59. RandomShadow](#augmentation-59)
- [60. RandomSizedCrop](#augmentation-60)
- [61. RandomSnow](#augmentation-61)
- [62. RandomSunFlare](#augmentation-62)
- [63. RandomToneCurve](#augmentation-63)
- [64. Resize](#augmentation-64)
- [65. RingingOvershoot](#augmentation-65)
- [66. Rotate](#augmentation-66)
- [67. SafeRotate](#augmentation-67)
- [68. SaltAndPepper](#augmentation-68)
- [69. Sharpen](#augmentation-69)
- [70. ShiftScaleRotate](#augmentation-70)
- [71. ShotNoise](#augmentation-71)
- [72. SmallestMaxSize](#augmentation-72)
- [73. Solarize](#augmentation-73)
- [74. Spatter](#augmentation-74)
- [75. SquareSymmetry](#augmentation-75)
- [76. Superpixels](#augmentation-76)
- [77. ThinPlateSpline](#augmentation-77)
- [78. ToGray](#augmentation-78)
- [79. ToSepia](#augmentation-79)
- [80. Transpose](#augmentation-80)
- [81. UnsharpMask](#augmentation-81)
- [82. VerticalFlip](#augmentation-82)
- [83. XYMasking](#augmentation-83)
- [84. ZoomBlur](#augmentation-84)

<a id="augmentation-1"></a>
## 1. AdditiveNoise

**Что делает:** Добавляет к пикселям случайные значения: шум может быть общим для изображения или различаться по пикселям.

**Что менять:** `noise_type` выбирает распределение, `spatial_mode` — расположение шума, `noise_params` — его параметры.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-2"></a>
## 2. AdvancedBlur

**Что делает:** Размывает изображение случайным анизотропным ядром, которое может иметь разную ширину по двум осям и поворот.

**Что менять:** `blur_limit` задаёт размер ядра, `sigma_x_limit` и `sigma_y_limit` — ширину размытия, `rotate_limit` — его направление.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-3"></a>
## 3. Affine

**Что делает:** Масштабирует, сдвигает, поворачивает и наклоняет изображение.

**Что менять:** `scale` — масштаб, `translate_percent` или `translate_px` — сдвиг, `rotate` — угол, `shear` — наклон.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-4"></a>
## 4. AutoContrast

**Что делает:** Растягивает диапазон яркостей, чтобы тёмные и светлые значения заняли более широкий диапазон.

**Что менять:** `cutoff` задаёт долю отсекаемых крайних значений, `method` — способ вычисления.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-5"></a>
## 5. Blur

**Что делает:** Усредняет значения соседних пикселей, смягчая мелкие детали и границы.

**Что менять:** `blur_limit` задаёт диапазон размера ядра: большее ядро обычно сильнее размывает.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-6"></a>
## 6. CLAHE

**Что делает:** Локально усиливает контраст: изображение делится на области, яркости в них перераспределяются с ограничением усиления. Аббревиатура означает ограниченное по контрасту адаптивное выравнивание гистограммы.

**Что менять:** `clip_limit` ограничивает усиление контраста; `tile_grid_size` задаёт число областей по двум осям. Увеличение усиления может сделать заметнее и шум.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-7"></a>
## 7. CenterCrop

**Что делает:** Вырезает прямоугольник из центра кадра, убирая окружающую часть.

**Что менять:** `height` и `width` — размеры результата; `pad_if_needed` разрешает дополнение, если вход меньше.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-8"></a>
## 8. ChannelDropout

**Что делает:** Заменяет выбранные цветовые каналы заданным значением.

**Что менять:** `channel_drop_range` задаёт число отключаемых каналов, `fill` — значение замены.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-9"></a>
## 9. ChannelShuffle

**Что делает:** Случайно переставляет цветовые каналы, меняя соответствие каналов цветам.

**Что менять:** Специальных параметров силы нет; `probability` в ячейке управляет вероятностью в итоговой комбинации.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-10"></a>
## 10. ChromaticAberration

**Что делает:** Создаёт цветные смещения по краям объектов, имитируя несовпадение цветовых каналов оптики.

**Что менять:** `primary_distortion_limit` и `secondary_distortion_limit` управляют искажением, `mode` — типом цветового смещения.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-11"></a>
## 11. CoarseDropout

**Что делает:** Закрывает несколько прямоугольных областей изображения. Физическая метка взгляда не меняется, но часть признаков может стать невидимой.

**Что менять:** `num_holes_range` задаёт число областей, `hole_height_range` и `hole_width_range` — их размеры относительно высоты и ширины кропа, `fill` — заполнение. Здесь одна пространственная маска применяется ко всем кадрам клипа. `fill_mask=None` оставляет маску без изменений.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-12"></a>
## 12. ColorJitter

**Что делает:** Случайно изменяет яркость, контраст, насыщенность и цветовой тон.

**Что менять:** `brightness`, `contrast`, `saturation` и `hue` задают соответствующие диапазоны.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-13"></a>
## 13. Crop

**Что делает:** Вырезает прямоугольник по заданным координатам.

**Что менять:** `x_min`, `y_min`, `x_max`, `y_max` задают границы вырезки в пикселях.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-14"></a>
## 14. Defocus

**Что делает:** Размывает изображение ядром, моделирующим расфокусировку объектива.

**Что менять:** `radius` задаёт радиус размытия, `alias_blur` влияет на сглаживание ядра.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-15"></a>
## 15. Downscale

**Что делает:** Уменьшает изображение и затем увеличивает обратно, теряя мелкие детали.

**Что менять:** `scale_range` задаёт степень уменьшения: меньшее значение даёт более низкое промежуточное разрешение; `interpolation_pair` выбирает интерполяцию.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-16"></a>
## 16. ElasticTransform

**Что делает:** Нелинейно смещает пиксели с помощью сглаженного поля деформации.

**Что менять:** `alpha` управляет величиной смещения, `sigma` — сглаживанием поля.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-17"></a>
## 17. Emboss

**Что делает:** Выделяет границы и создаёт эффект рельефа с направленным освещением.

**Что менять:** `alpha` задаёт долю эффекта, `strength` — его силу.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-18"></a>
## 18. Equalize

**Что делает:** Перераспределяет яркости по гистограмме, изменяя распределение контраста.

**Что менять:** `mode` выбирает реализацию, `by_channels` — обработку каналов по отдельности.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-19"></a>
## 19. Erasing

**Что делает:** Закрывает один случайный прямоугольник заданным заполнением. Физическая метка взгляда остаётся прежней, но радужка или веко могут оказаться невидимыми.

**Что менять:** `scale` — доля площади кропа, `ratio` — ширина, делённая на высоту прямоугольника, `fill` — способ заполнения. Здесь одна пространственная маска применяется ко всем кадрам клипа. `fill_mask=None` оставляет маску без изменений.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-20"></a>
## 20. FancyPCA

**Что делает:** Меняет цвета вдоль основных направлений их изменчивости в изображении.

**Что менять:** `alpha` задаёт масштаб случайного сдвига цвета: большее значение обычно усиливает эффект.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-21"></a>
## 21. GaussNoise

**Что делает:** Добавляет нормально распределённый шум к значениям пикселей.

**Что менять:** `std_range` задаёт диапазон стандартного отклонения, `mean_range` — среднего, `per_channel` — независимость каналов.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-22"></a>
## 22. GaussianBlur

**Что делает:** Размывает изображение гауссовым ядром и ослабляет мелкие детали.

**Что менять:** `sigma_limit` задаёт ширину распределения, `blur_limit` — размер ядра.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-23"></a>
## 23. GlassBlur

**Что делает:** Комбинирует размытие с локальной перестановкой пикселей, создавая неровное искажение.

**Что менять:** `sigma` задаёт размытие, `max_delta` — предел локального смещения, `iterations` — число повторений.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-24"></a>
## 24. GridDistortion

**Что делает:** Искажает положение пикселей с помощью нерегулярной сетки.

**Что менять:** `num_steps` задаёт число делений, `distort_limit` — диапазон деформации.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-25"></a>
## 25. GridDropout

**Что делает:** Закрывает повторяющиеся области по сетке.

**Что менять:** `ratio` задаёт долю закрытия в ячейке, `unit_size_range` или `holes_number_xy` — размер либо число ячеек, `fill` — заполнение.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-26"></a>
## 26. HorizontalFlip

**Что делает:** Отражает изображение слева направо.

**Что менять:** Параметра силы нет; `probability` задаёт вероятность в итоговой комбинации. Отражение меняет пиксельные координаты.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-27"></a>
## 27. HueSaturationValue

**Что делает:** Меняет цветовой тон, насыщенность и яркостную составляющую HSV.

**Что менять:** `hue_shift_limit`, `sat_shift_limit`, `val_shift_limit` задают диапазоны соответствующих сдвигов.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-28"></a>
## 28. ISONoise

**Что делает:** Добавляет цветовой и яркостный шум, имитируя шум при высокой светочувствительности.

**Что менять:** `color_shift` задаёт цветовую составляющую, `intensity` — силу шума.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-29"></a>
## 29. Illumination

**Что делает:** Создаёт неоднородное осветление или затемнение части изображения.

**Что менять:** `mode` выбирает форму, `intensity_range` — силу, `effect_type` — осветление или затемнение, `angle_range` — направление.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-30"></a>
## 30. ImageCompression

**Что делает:** Кодирует и декодирует изображение с потерями, создавая артефакты сжатия.

**Что менять:** `compression_type` выбирает JPEG или WEBP, `quality_range` — качество: меньшие значения обычно дают больше потерь.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-31"></a>
## 31. InvertImg

**Что делает:** Инвертирует значения пикселей: светлое становится тёмным и наоборот.

**Что менять:** Параметра силы нет; `probability` задаёт вероятность в итоговой комбинации.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-32"></a>
## 32. LongestMaxSize

**Что делает:** Масштабирует изображение с сохранением пропорций так, чтобы длинная сторона имела заданную длину.

**Что менять:** `max_size` задаёт длину длинной стороны, `interpolation` — метод изменения размера.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-33"></a>
## 33. MedianBlur

**Что делает:** Заменяет пиксель медианой соседних значений, сглаживая отдельные выбросы.

**Что менять:** `blur_limit` задаёт размер окрестности.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-34"></a>
## 34. Morphological

**Что делает:** Применяет морфологическое расширение или сужение структур изображения.

**Что менять:** `operation` выбирает расширение или сужение, `scale` — размер используемого ядра.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-35"></a>
## 35. MotionBlur

**Что делает:** Размывает изображение вдоль выбранного направления, создавая эффект движения.

**Что менять:** `blur_limit` задаёт размер ядра, `angle_range` — направление, `direction_range` — распределение размытия относительно центра.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-36"></a>
## 36. MultiplicativeNoise

**Что делает:** Умножает значения пикселей на случайный коэффициент.

**Что менять:** `multiplier` задаёт диапазон коэффициента, `per_channel` — раздельность каналов, `elementwise` — отдельные множители для пикселей.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-37"></a>
## 37. OpticalDistortion

**Что делает:** Нелинейно искажает координаты изображения, моделируя оптическую дисторсию.

**Что менять:** `distort_limit` задаёт величину искажения, `mode` — тип модели.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-38"></a>
## 38. Pad

**Что делает:** Добавляет поля вокруг изображения.

**Что менять:** `padding` задаёт размеры полей, `border_mode` — способ заполнения, `fill` — цвет постоянного заполнения.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-39"></a>
## 39. PadIfNeeded

**Что делает:** Добавляет поля, если изображение меньше заданных размеров.

**Что менять:** `min_height` и `min_width` задают минимальный размер, `position` — расположение исходного изображения, `fill` — заполнение.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-40"></a>
## 40. Perspective

**Что делает:** Перемещает углы изображения и применяет перспективное преобразование.

**Что менять:** `scale` задаёт распределение смещений углов, `keep_size` — сохранение размера результата, `fit_output` — включение всей преобразованной области.

**Геометрия:** операция изменяет пиксельные координаты, но физическая сцена остаётся прежней. Для триангуляции нужно согласовать полную гомографию, кроп, изменение размера и матрицы камер. Здесь разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-41"></a>
## 41. PiecewiseAffine

**Что делает:** Делит изображение на сетку и локально деформирует её участки.

**Что менять:** `scale` задаёт величину смещения, `nb_rows` и `nb_cols` — число строк и столбцов сетки.

**Геометрия:** радужка может сместиться относительно век, хотя исходный вектор взгляда сохранён. Это потенциально противоречивый обучающий сигнал. Здесь разметка и калибровка не преобразуются. В установленной версии 2.0.8 даже почти нулевой `scale` может сильно исказить изображение; при нулевом `scale` с точками обнаружена ошибка.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-42"></a>
## 42. PixelDropout

**Что делает:** Заменяет случайные отдельные пиксели выбранным значением.

**Что менять:** `dropout_prob` — вероятность замены пикселя, `per_channel` — независимость каналов, `drop_value` — значение замены.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-43"></a>
## 43. PlanckianJitter

**Что делает:** Меняет цветовой баланс, используя распределение цвета источников света по температуре.

**Что менять:** `mode` выбирает модель, `temperature_limit` — диапазон температуры, `sampling_method` — способ выборки.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-44"></a>
## 44. PlasmaBrightnessContrast

**Что делает:** Меняет яркость и контраст неодинаково по изображению, используя случайную пространственную карту.

**Что менять:** `brightness_range` и `contrast_range` задают силу, `plasma_size` — размер карты, `roughness` — её неоднородность.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-45"></a>
## 45. PlasmaShadow

**Что делает:** Добавляет пространственно неоднородное затемнение по случайной карте.

**Что менять:** `shadow_intensity_range` задаёт силу затемнения, `plasma_size` и `roughness` — свойства карты.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-46"></a>
## 46. Posterize

**Что делает:** Уменьшает число используемых битов цвета, делая переходы яркости ступенчатыми.

**Что менять:** `num_bits` задаёт число сохраняемых битов: меньшее число даёт более грубые переходы.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-47"></a>
## 47. RGBShift

**Что делает:** Независимо сдвигает значения красного, зелёного и синего каналов.

**Что менять:** `r_shift_limit`, `g_shift_limit`, `b_shift_limit` задают диапазоны сдвигов каждого канала.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-48"></a>
## 48. RandomBrightnessContrast

**Что делает:** Случайно меняет общую яркость и контраст изображения.

**Что менять:** `brightness_limit` задаёт диапазон изменения яркости, `contrast_limit` — контраста, `brightness_by_max` — способ масштабирования сдвига яркости.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-49"></a>
## 49. RandomCrop

**Что делает:** Вырезает прямоугольник фиксированного размера из случайной позиции.

**Что менять:** `height` и `width` задают размер; `pad_if_needed` разрешает дополнение слишком маленького входа.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-50"></a>
## 50. RandomCropFromBorders

**Что делает:** Случайно обрезает части изображения с каждой стороны.

**Что менять:** `crop_left`, `crop_right`, `crop_top`, `crop_bottom` задают предельные доли обрезки по сторонам.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-51"></a>
## 51. RandomFog

**Что делает:** Добавляет светлую дымку, уменьшающую видимый контраст.

**Что менять:** `fog_coef_range` задаёт интенсивность дымки, `alpha_coef` — прозрачность наложения.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-52"></a>
## 52. RandomGamma

**Что делает:** Нелинейно меняет яркость: тёмные и светлые области изменяются неодинаково.

**Что менять:** `gamma_limit` задаёт диапазон гаммы в процентах; значение 100 соответствует гамме 1.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-53"></a>
## 53. RandomGravel

**Что делает:** Накладывает на выбранную область изображения пятна, имитирующие гравий.

**Что менять:** `gravel_roi` задаёт область, `number_of_patches` — число пятен.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-54"></a>
## 54. RandomGridShuffle

**Что делает:** Делит изображение на сетку и переставляет её ячейки.

**Что менять:** `grid` задаёт число строк и столбцов сетки. Преобразование нарушает исходное расположение частей глаза.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-55"></a>
## 55. RandomRain

**Что делает:** Добавляет линии дождя и изменяет изображение под эффект дождливой сцены.

**Что менять:** `slant_range` — наклон, `drop_length` и `drop_width` — размеры капель, `brightness_coefficient` — изменение яркости.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-56"></a>
## 56. RandomResizedCrop

**Что делает:** Случайно вырезает часть изображения и масштабирует её до заданного размера.

**Что менять:** `size` — размер результата, `scale` — диапазон доли исходной площади, `ratio` — соотношение сторон вырезки.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-57"></a>
## 57. RandomRotate90

**Что делает:** Поворачивает изображение на случайное число четвертей оборота; среди вариантов есть отсутствие поворота.

**Что менять:** Отдельного диапазона углов нет; `probability` задаёт вероятность вызова в итоговой комбинации.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-58"></a>
## 58. RandomScale

**Что делает:** Изменяет размеры изображения на случайный масштаб.

**Что менять:** `scale_limit` задаёт диапазон отклонения масштаба от единицы; `interpolation` — метод пересчёта.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-59"></a>
## 59. RandomShadow

**Что делает:** Затемняет случайные многоугольные области изображения.

**Что менять:** `shadow_roi` задаёт область расположения, `num_shadows_limit` — число теней, `shadow_intensity_range` — силу затемнения.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-60"></a>
## 60. RandomSizedCrop

**Что делает:** Вырезает случайную область по диапазону высот и масштабирует её до заданного размера.

**Что менять:** `min_max_height` задаёт диапазон высот вырезки, `size` — размер результата, `w2h_ratio` — отношение ширины к высоте.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-61"></a>
## 61. RandomSnow

**Что делает:** Осветляет или текстурно изменяет изображение, создавая эффект снега.

**Что менять:** `snow_point_range` задаёт уровень эффекта, `brightness_coeff` — усиление яркости, `method` — способ генерации.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-62"></a>
## 62. RandomSunFlare

**Что делает:** Добавляет источник света и связанные с ним блики.

**Что менять:** `flare_roi` задаёт область источника, `src_radius` — его радиус, `num_flare_circles_range` — число бликов.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-63"></a>
## 63. RandomToneCurve

**Что делает:** Меняет яркость с помощью случайной плавной тоновой кривой.

**Что менять:** `scale` задаёт разброс кривой, `per_channel` — отдельную кривую для каждого канала.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-64"></a>
## 64. Resize

**Что делает:** Изменяет высоту и ширину изображения до заданных значений.

**Что менять:** `height` и `width` задают результат, `interpolation` — способ пересчёта пикселей.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-65"></a>
## 65. RingingOvershoot

**Что делает:** Добавляет светлые и тёмные контуры около резких границ, похожие на артефакты обработки сигнала.

**Что менять:** `blur_limit` задаёт размер ядра, `cutoff` — диапазон параметра частотного ограничения.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-66"></a>
## 66. Rotate

**Что делает:** Поворачивает изображение на случайный угол в заданном диапазоне.

**Что менять:** `limit` задаёт диапазон углов в градусах, `border_mode` и `fill` — обработку пустых областей.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-67"></a>
## 67. SafeRotate

**Что делает:** Поворачивает и масштабирует изображение так, чтобы вместить исходное содержимое в выходной кадр.

**Что менять:** `limit` задаёт диапазон углов, `interpolation` — метод пересчёта, `fill` — заполнение границ.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-68"></a>
## 68. SaltAndPepper

**Что делает:** Заменяет случайные пиксели крайними тёмными и светлыми значениями.

**Что менять:** `amount` задаёт долю затронутых пикселей, `salt_vs_pepper` — соотношение светлых и тёмных точек.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-69"></a>
## 69. Sharpen

**Что делает:** Усиливает локальный контраст у границ, делая изображение визуально резче.

**Что менять:** `alpha` задаёт долю эффекта, `lightness` — яркость в режиме ядра, `method` — способ усиления.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-70"></a>
## 70. ShiftScaleRotate

**Что делает:** Комбинирует случайный сдвиг, масштабирование и поворот.

**Что менять:** `shift_limit`, `scale_limit`, `rotate_limit` задают диапазоны соответствующих изменений.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-71"></a>
## 71. ShotNoise

**Что делает:** Добавляет шум, связанный с количеством зарегистрированного света.

**Что менять:** `scale_range` задаёт масштаб эффекта: выбранное значение влияет на выраженность шума.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-72"></a>
## 72. SmallestMaxSize

**Что делает:** Масштабирует изображение с сохранением пропорций по короткой стороне.

**Что менять:** `max_size` задаёт размер короткой стороны, `interpolation` — способ изменения размера.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-73"></a>
## 73. Solarize

**Что делает:** Инвертирует только пиксели выше выбранного порога яркости.

**Что менять:** `threshold_range` задаёт диапазон порога: от него зависит, какие области будут инвертированы.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-74"></a>
## 74. Spatter

**Что делает:** Накладывает случайные пятна, имитирующие капли или грязь.

**Что менять:** `mode` выбирает тип пятен, `intensity` — силу, `gauss_sigma` — сглаживание, `cutout_threshold` — порог формы.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-75"></a>
## 75. SquareSymmetry

**Что делает:** Применяет один из поворотов и отражений квадратной симметрии; среди вариантов может быть исходная ориентация.

**Что менять:** Параметра угла нет: операция выбирает преобразование из фиксированного набора.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-76"></a>
## 76. Superpixels

**Что делает:** Группирует соседние пиксели в области и заменяет часть областей усреднёнными цветами.

**Что менять:** `n_segments` задаёт число областей, `p_replace` — долю заменяемых областей, `max_size` — размер для внутренней обработки.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-77"></a>
## 77. ThinPlateSpline

**Что делает:** Плавно деформирует изображение по перемещённым управляющим точкам.

**Что менять:** `scale_range` задаёт диапазон перемещения, `num_control_points` — количество управляющих точек на ось.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-78"></a>
## 78. ToGray

**Что делает:** Преобразует цветное изображение в оттенки серого.

**Что менять:** `method` выбирает способ вычисления серого, `num_output_channels` — число выходных каналов.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-79"></a>
## 79. ToSepia

**Что делает:** Меняет цвета изображения на оттенки сепии.

**Что менять:** Параметра силы нет; `probability` задаёт вероятность в итоговой комбинации.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-80"></a>
## 80. Transpose

**Что делает:** Меняет местами горизонтальную и вертикальную оси изображения.

**Что менять:** Параметра силы нет; `probability` задаёт вероятность в итоговой комбинации. Координаты изображения при этом меняются.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-81"></a>
## 81. UnsharpMask

**Что делает:** Вычитает размытую составляющую из исходного изображения для усиления границ.

**Что менять:** `blur_limit` и `sigma_limit` задают размытие, `alpha` — силу усиления, `threshold` — порог его применения.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-82"></a>
## 82. VerticalFlip

**Что делает:** Отражает изображение сверху вниз.

**Что менять:** Параметра силы нет; `probability` задаёт вероятность в итоговой комбинации.

**Геометрия:** эта операция меняет пиксельные координаты; в данном ноутбуке разметка и калибровка не преобразуются.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-83"></a>
## 83. XYMasking

**Что делает:** Закрывает вертикальные и горизонтальные полосы изображения.

**Что менять:** `num_masks_x`, `num_masks_y` задают число полос, `mask_x_length`, `mask_y_length` — их толщину, `fill` — заполнение.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).

<a id="augmentation-84"></a>
## 84. ZoomBlur

**Что делает:** Смешивает несколько масштабированных версий изображения, создавая радиальное размытие.

**Что менять:** `max_factor` задаёт предел масштаба, `step_factor` — шаг между масштабированными версиями.

[Документация Albumentations](https://albumentations.ai/docs/reference/supported-targets-by-transform/).
