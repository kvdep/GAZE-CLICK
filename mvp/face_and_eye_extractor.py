# -*- coding: utf-8 -*-
"""
Модуль локализации лица и извлечения бинокулярных кропов глаз (MediaPipe FaceLandmarker)
Сгенерирован автоматически из проверенного ноутбука face_and_eye_crops_pipeline.ipynb
"""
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
