# Рекомендуемый стартовый пресет для оценки направления взгляда

Этот файл и CSV экспортируются из JSON пресета обучения. Параметры сверены с API Albumentations 2.0.8 и документацией преобразований. Значения являются консервативной отправной точкой; эксперимент на отложенных реальных видео не выполнен, поэтому численно оптимальными их считать нельзя.

Одновременно выбирается не более **3** операций. Включённые операции проходят независимый отбор с собственным значением p. Затем выбранные операции применяются с p=1.0. Значение p в этом конфиге означает вероятность отбора операции для одного обучающего примера.

Пресет включает только изменения, которые не требуют менять целевое направление взгляда: умеренные изменения света и цвета, монохромный режим, шум, размытие, уменьшение разрешения и сжатие. Сдвиг и изменение масштаба кропа включены без поворота.

Всего операций: **84**; включено: **43**. Отключённые операции сохранены для индивидуального просмотра и имеют p=0.

| Операция | Включена | p отбора | Параметры |
| --- | --- | ---: | --- |
| `AdditiveNoise` | да | 0.15 | `{"approximation": 1.0, "noise_params": null, "noise_type": "uniform", "spatial_mode": "constant"}` |
| `AdvancedBlur` | да | 0.15 | `{"beta_limit": [0.5, 8.0], "blur_limit": [5, 5], "noise_limit": [0.9, 1.1], "rotate_limit": [0, 0], "sigma_x_limit": [0.6, 0.6], "sigma_y_limit": [0.6, 0.6]}` |
| `Affine` | нет | 0.15 | `{"balanced_scale": false, "border_mode": 0, "fill": 0, "fill_mask": 0, "fit_output": false, "interpolation": 1, "keep_ratio": false, "mask_interpolation": 0, "rotate": [0, 0], "rotate_method": "largest_box", "scale": [1.0, 1.0], "shear": [0.0, 0.0], "translate_percent": null, "translate_px": null}` |
| `AutoContrast` | да | 0.15 | `{"cutoff": 0, "ignore": null, "method": "cdf"}` |
| `Blur` | да | 0.15 | `{"blur_limit": [5, 5]}` |
| `CLAHE` | да | 0.15 | `{"clip_limit": 4.0, "tile_grid_size": [8, 8]}` |
| `CenterCrop` | нет | 0.15 | `{"border_mode": 0, "fill": 0.0, "fill_mask": 0.0, "height": 224, "pad_if_needed": false, "pad_position": "center", "width": 224}` |
| `ChannelDropout` | да | 0.15 | `{"channel_drop_range": [1, 1], "fill": 0}` |
| `ChannelShuffle` | да | 0.15 | `{}` |
| `ChromaticAberration` | да | 0.15 | `{"interpolation": 1, "mode": "green_purple", "primary_distortion_limit": [0.0, 0.0], "secondary_distortion_limit": [0.0, 0.0]}` |
| `CoarseDropout` | нет | 0.15 | `{"fill": 0, "fill_mask": null, "hole_height_range": [0.15000000000000002, 0.15000000000000002], "hole_width_range": [0.15000000000000002, 0.15000000000000002], "num_holes_range": [2, 2]}` |
| `ColorJitter` | да | 0.15 | `{"brightness": [1.0, 1.0], "contrast": [1.0, 1.0], "hue": [0.0, 0.0], "saturation": [1.0, 1.0]}` |
| `Crop` | нет | 0.15 | `{"border_mode": 0, "fill": 0, "fill_mask": 0, "pad_if_needed": false, "pad_position": "center", "x_max": 248, "x_min": 8, "y_max": 248, "y_min": 8}` |
| `Defocus` | да | 0.15 | `{"alias_blur": [0.3, 0.3], "radius": [6, 6]}` |
| `Downscale` | да | 0.15 | `{"interpolation_pair": {"downscale": 0, "upscale": 0}, "scale_range": [0.25, 0.25]}` |
| `ElasticTransform` | нет | 0.15 | `{"alpha": 1, "approximate": false, "border_mode": 0, "fill": 0, "fill_mask": 0, "interpolation": 1, "keypoint_remapping_method": "mask", "mask_interpolation": 0, "noise_distribution": "gaussian", "same_dxdy": false, "sigma": 50}` |
| `Emboss` | да | 0.15 | `{"alpha": [0.35, 0.35], "strength": [0.44999999999999996, 0.44999999999999996]}` |
| `Equalize` | да | 0.15 | `{"by_channels": true, "mask": null, "mask_params": [], "mode": "cv"}` |
| `Erasing` | нет | 0.15 | `{"fill": 0, "fill_mask": null, "ratio": [1.7999999999999998, 1.7999999999999998], "scale": [0.17500000000000002, 0.17500000000000002]}` |
| `FancyPCA` | да | 0.15 | `{"alpha": 0.1}` |
| `GaussNoise` | да | 0.15 | `{"mean_range": [0.0, 0.0], "noise_scale_factor": 1, "per_channel": true, "std_range": [0.32, 0.32]}` |
| `GaussianBlur` | да | 0.15 | `{"blur_limit": 0, "sigma_limit": [1.75, 1.75]}` |
| `GlassBlur` | нет | 0.15 | `{"iterations": 2, "max_delta": 4, "mode": "fast", "sigma": 0.7}` |
| `GridDistortion` | нет | 0.15 | `{"border_mode": 0, "distort_limit": [0.0, 0.0], "fill": 0, "fill_mask": 0, "interpolation": 1, "keypoint_remapping_method": "mask", "mask_interpolation": 0, "normalized": true, "num_steps": 5}` |
| `GridDropout` | нет | 0.15 | `{"fill": 0, "fill_mask": null, "holes_number_xy": null, "random_offset": true, "ratio": 0.5, "shift_xy": [0, 0], "unit_size_range": null}` |
| `HorizontalFlip` | нет | 0.15 | `{}` |
| `HueSaturationValue` | да | 0.15 | `{"hue_shift_limit": [0, 0], "sat_shift_limit": [0, 0], "val_shift_limit": [0, 0]}` |
| `ISONoise` | да | 0.15 | `{"color_shift": [0.030000000000000002, 0.030000000000000002], "intensity": [0.3, 0.3]}` |
| `Illumination` | да | 0.15 | `{"angle_range": [180, 180], "center_range": [0.1, 0.9], "effect_type": "both", "intensity_range": [0.10500000000000001, 0.10500000000000001], "mode": "linear", "sigma_range": [0.2, 1.0]}` |
| `ImageCompression` | да | 0.15 | `{"compression_type": "jpeg", "quality_range": [100, 100]}` |
| `InvertImg` | да | 0.15 | `{}` |
| `LongestMaxSize` | нет | 0.15 | `{"area_for_downscale": null, "interpolation": 1, "mask_interpolation": 0, "max_size": 220, "max_size_hw": null}` |
| `MedianBlur` | да | 0.15 | `{"blur_limit": [5, 5]}` |
| `Morphological` | нет | 0.15 | `{"operation": "dilation", "scale": [2, 2]}` |
| `MotionBlur` | да | 0.15 | `{"allow_shifted": true, "angle_range": [180, 180], "blur_limit": [5, 5], "direction_range": [0.0, 0.0]}` |
| `MultiplicativeNoise` | да | 0.15 | `{"elementwise": false, "multiplier": [1.0, 1.0], "per_channel": false}` |
| `OpticalDistortion` | нет | 0.15 | `{"border_mode": 0, "distort_limit": [0.0, 0.0], "fill": 0, "fill_mask": 0, "interpolation": 1, "keypoint_remapping_method": "mask", "mask_interpolation": 0, "mode": "camera"}` |
| `Pad` | нет | 0.15 | `{"border_mode": 0, "fill": 0, "fill_mask": 0, "padding": 12}` |
| `PadIfNeeded` | нет | 0.15 | `{"border_mode": 0, "fill": 0, "fill_mask": 0, "min_height": 280, "min_width": 280, "pad_height_divisor": null, "pad_width_divisor": null, "position": "center"}` |
| `Perspective` | нет | 0.15 | `{"border_mode": 0, "fill": 0, "fill_mask": 0, "fit_output": false, "interpolation": 1, "keep_size": true, "mask_interpolation": 0, "scale": [0.07500000000000001, 0.07500000000000001]}` |
| `PiecewiseAffine` | нет | 0.15 | `{"absolute_scale": false, "border_mode": 0, "fill": 0, "fill_mask": 0, "interpolation": 1, "keypoint_remapping_method": "mask", "mask_interpolation": 0, "nb_cols": [4, 4], "nb_rows": [4, 4], "scale": [0.04, 0.04]}` |
| `PixelDropout` | нет | 0.15 | `{"drop_value": 0, "dropout_prob": 0.01, "mask_drop_value": null, "per_channel": false}` |
| `PlanckianJitter` | да | 0.15 | `{"mode": "blackbody", "sampling_method": "uniform", "temperature_limit": null}` |
| `PlasmaBrightnessContrast` | да | 0.15 | `{"brightness_range": [0.0, 0.0], "contrast_range": [0.0, 0.0], "plasma_size": 256, "roughness": 3.0}` |
| `PlasmaShadow` | да | 0.15 | `{"plasma_size": 256, "roughness": 3.0, "shadow_intensity_range": [0.5, 0.5]}` |
| `Posterize` | да | 0.15 | `{"num_bits": 4}` |
| `RGBShift` | да | 0.15 | `{"b_shift_limit": [0, 0], "g_shift_limit": [0, 0], "r_shift_limit": [0, 0]}` |
| `RandomBrightnessContrast` | да | 0.15 | `{"brightness_by_max": true, "brightness_limit": [0.0, 0.0], "contrast_limit": [0.0, 0.0], "ensure_safe_range": false}` |
| `RandomCrop` | нет | 0.15 | `{"border_mode": 0, "fill": 0.0, "fill_mask": 0.0, "height": 224, "pad_if_needed": false, "pad_position": "center", "width": 224}` |
| `RandomCropFromBorders` | нет | 0.15 | `{"crop_bottom": 0.1, "crop_left": 0.1, "crop_right": 0.1, "crop_top": 0.1}` |
| `RandomFog` | да | 0.15 | `{"alpha_coef": 0.08, "fog_coef_range": [0.65, 0.65]}` |
| `RandomGamma` | да | 0.15 | `{"gamma_limit": [100, 100]}` |
| `RandomGravel` | нет | 0.15 | `{"gravel_roi": [0.1, 0.4, 0.9, 0.9], "number_of_patches": 2}` |
| `RandomGridShuffle` | нет | 0.15 | `{"grid": [3, 3]}` |
| `RandomRain` | нет | 0.15 | `{"blur_value": 7, "brightness_coefficient": 0.7, "drop_color": [200, 200, 200], "drop_length": null, "drop_width": 1, "rain_type": "default", "slant_range": [0, 0]}` |
| `RandomResizedCrop` | нет | 0.15 | `{"area_for_downscale": null, "interpolation": 1, "mask_interpolation": 0, "ratio": [1.0416666666666665, 1.0416666666666665], "scale": [0.54, 0.54], "size": [256, 256]}` |
| `RandomRotate90` | нет | 0.15 | `{}` |
| `RandomScale` | нет | 0.15 | `{"area_for_downscale": null, "interpolation": 1, "mask_interpolation": 0, "scale_limit": [0.0, 0.0]}` |
| `RandomShadow` | да | 0.15 | `{"num_shadows_limit": [2, 2], "shadow_dimension": 5, "shadow_intensity_range": [0.5, 0.5], "shadow_roi": [0, 0.5, 1, 1]}` |
| `RandomSizedCrop` | нет | 0.15 | `{"area_for_downscale": null, "interpolation": 1, "mask_interpolation": 0, "min_max_height": [220, 220], "size": [256, 256], "w2h_ratio": 1.0}` |
| `RandomSnow` | нет | 0.15 | `{"brightness_coeff": 2.5, "method": "bleach", "snow_point_range": [0.2, 0.2]}` |
| `RandomSunFlare` | нет | 0.15 | `{"angle_range": [0, 1], "flare_roi": [0, 0, 1, 0.5], "method": "overlay", "num_flare_circles_range": [8, 8], "src_color": [255, 255, 255], "src_radius": 400}` |
| `RandomToneCurve` | да | 0.15 | `{"per_channel": false, "scale": 0.1}` |
| `Resize` | нет | 0.15 | `{"area_for_downscale": null, "height": 256, "interpolation": 1, "mask_interpolation": 0, "width": 256}` |
| `RingingOvershoot` | да | 0.15 | `{"blur_limit": [11, 11], "cutoff": [1.1780972450961724, 1.1780972450961724]}` |
| `Rotate` | нет | 0.15 | `{"border_mode": 0, "crop_border": false, "fill": 0, "fill_mask": 0, "interpolation": 1, "limit": [0, 0], "mask_interpolation": 0, "rotate_method": "largest_box"}` |
| `SafeRotate` | нет | 0.15 | `{"border_mode": 0, "fill": 0, "fill_mask": 0, "interpolation": 1, "limit": [0, 0], "mask_interpolation": 0, "rotate_method": "largest_box"}` |
| `SaltAndPepper` | да | 0.15 | `{"amount": [0.034999999999999996, 0.034999999999999996], "salt_vs_pepper": [0.5, 0.5]}` |
| `Sharpen` | да | 0.15 | `{"alpha": [0.35, 0.35], "kernel_size": 5, "lightness": [0.75, 0.75], "method": "kernel", "sigma": 1.0}` |
| `ShiftScaleRotate` | нет | 0.15 | `{"border_mode": 0, "fill": 0, "fill_mask": 0, "interpolation": 1, "mask_interpolation": 0, "rotate_limit": [0, 0], "rotate_method": "largest_box", "scale_limit": [0.0, 0.0], "shift_limit": [0.0, 0.0], "shift_limit_x": null, "shift_limit_y": null}` |
| `ShotNoise` | да | 0.15 | `{"scale_range": [0.2, 0.2]}` |
| `SmallestMaxSize` | нет | 0.15 | `{"area_for_downscale": null, "interpolation": 1, "mask_interpolation": 0, "max_size": 220, "max_size_hw": null}` |
| `Solarize` | да | 0.15 | `{"threshold_range": [0.5, 0.5]}` |
| `Spatter` | нет | 0.15 | `{"color": null, "cutout_threshold": [0.68, 0.68], "gauss_sigma": [2, 2], "intensity": [0.6, 0.6], "mean": [0.65, 0.65], "mode": "rain", "std": [0.3, 0.3]}` |
| `SquareSymmetry` | нет | 0.15 | `{}` |
| `Superpixels` | нет | 0.15 | `{"interpolation": 1, "max_size": 128, "n_segments": [100, 100], "p_replace": [0.05, 0.05]}` |
| `ThinPlateSpline` | нет | 0.15 | `{"border_mode": 0, "fill": 0, "fill_mask": 0, "interpolation": 1, "keypoint_remapping_method": "mask", "mask_interpolation": 0, "num_control_points": 4, "scale_range": [0.30000000000000004, 0.30000000000000004]}` |
| `ToGray` | да | 0.15 | `{"method": "weighted_average", "num_output_channels": 3}` |
| `ToSepia` | да | 0.15 | `{}` |
| `Transpose` | нет | 0.15 | `{}` |
| `UnsharpMask` | да | 0.15 | `{"alpha": [0.35, 0.35], "blur_limit": [5, 5], "sigma_limit": 0.0, "threshold": 10}` |
| `VerticalFlip` | нет | 0.15 | `{}` |
| `XYMasking` | нет | 0.15 | `{"fill": 0, "fill_mask": null, "mask_x_length": [14, 14], "mask_y_length": 0, "num_masks_x": 1, "num_masks_y": 0}` |
| `ZoomBlur` | да | 0.15 | `{"max_factor": [1.155, 1.155], "step_factor": [0.02, 0.02]}` |
