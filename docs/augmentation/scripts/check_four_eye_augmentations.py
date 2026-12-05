"""Measure four notebook transforms on one real EVE eye-and-brow crop.

The CSV describes geometry and visible pixels, not a trained model's accuracy.
"""
import ast
import json
from pathlib import Path

import albumentations as A
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from eye_measurements import relative_iris

ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = ROOT / 'mvp/notebooks/aug/video_augmentation_lab.ipynb'
DATA = Path(r'D:\Programs\AGENTIC\scratch\eve_inspect\sample\webcam_l.mp4')
LANDMARKER = ROOT / 'DATA/SYNTHETIC_OWN/models/face_landmarker.task'
ASSETS = ROOT / 'docs/augmentation/assets'
SIZE = 256
MARGIN = 1.35
SAMPLES = 64
NAMES = ('PiecewiseAffine', 'CoarseDropout', 'Erasing', 'Perspective')
CONTOUR = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398,336,296,334,293,300]
IRIS = [474, 475, 476, 477]
# MediaPipe anatomical side convention matches the source notebook.
PUPIL_AND_CORNERS = [473, 362, 263]

nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
settings = {}
for cell in nb['cells']:
    source = ''.join(cell.get('source', []))
    if cell['cell_type'] != 'code':
        continue
    try:
        tree = ast.parse(source)
    except SyntaxError:
        continue
    assignments = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            try:
                assignments[stmt.targets[0].id] = ast.literal_eval(stmt.value)
            except (ValueError, TypeError):
                pass
    if assignments.get('name') in NAMES and isinstance(assignments.get('params'), dict):
        settings[assignments['name']] = assignments['params']
assert set(settings) == set(NAMES)

cap = cv2.VideoCapture(str(DATA))
if not cap.isOpened():
    raise FileNotFoundError(DATA)
opts = vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_buffer=LANDMARKER.read_bytes()),num_faces=1)
candidate_rows = []
best = None
with vision.FaceLandmarker.create_from_options(opts) as detector:
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for index in range(0, min(total,200), 10):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            continue
        candidate = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=candidate))
        if not found.face_landmarks:
            continue
        h, w = candidate.shape[:2]
        candidate_points = np.array([[p.x*w, p.y*h] for p in found.face_landmarks[0]], dtype=np.float64)
        eye_width = np.linalg.norm(candidate_points[362]-candidate_points[263])
        aperture = np.linalg.norm(candidate_points[386]-candidate_points[374]) / eye_width
        candidate_rows.append({'frame':index, 'eye_opening_ratio':aperture})
        if best is None or aperture > best[0]:
            best = (aperture, index, candidate, candidate_points)
cap.release()
if best is None:
    raise ValueError('FaceLandmarker did not find a face in sampled frames')
pd.DataFrame(candidate_rows).to_csv(ASSETS/'four_eye_frame_selection.csv',index=False)
_, FRAME, rgb, points = best
h, w = rgb.shape[:2]
lo, hi = points[CONTOUR].min(axis=0), points[CONTOUR].max(axis=0)
center = (lo + hi)/2
side = min(int(np.ceil(np.max(hi-lo)*MARGIN)), h, w)
x = int(np.clip(round(center[0]-side/2), 0, w-side))
y = int(np.clip(round(center[1]-side/2), 0, h-side))
crop = cv2.resize(rgb[y:y+side, x:x+side], (SIZE, SIZE))
crop_points = (points - [x,y]) * (SIZE / side)
iris_polygon = np.round(crop_points[IRIS]).astype(np.int32)
iris_mask = np.zeros((SIZE,SIZE), dtype=np.uint8)
cv2.fillPoly(iris_mask, [iris_polygon], 1)
if not iris_mask.any():
    raise ValueError('Empty iris polygon')
keypoints = crop_points[PUPIL_AND_CORNERS].astype(np.float32)

reference = relative_iris(keypoints)
print('Исходные точки (радужка, углы):',keypoints.tolist(), 'относительная позиция:',reference.tolist())
records = []
examples = []
for name in (*NAMES, 'PiecewiseAffine_near_zero'):
    class_name = 'PiecewiseAffine' if name == 'PiecewiseAffine_near_zero' else name
    params = dict(settings[class_name])
    if name == 'PiecewiseAffine_near_zero':
        params['scale'] = (1e-8, 1e-8)
    # In occlusion experiments this mask tracks which iris pixels remain visible.
    if name in ('CoarseDropout', 'Erasing'):
        params['fill_mask'] = 0
    for seed in range(1 if name == 'PiecewiseAffine_near_zero' else SAMPLES):
        pipeline = A.Compose([getattr(A,class_name)(**params,p=1)],
                             keypoint_params=A.KeypointParams(format='xy',remove_invisible=False),
                             seed=seed, save_applied_params=True)
        aug = pipeline(image=crop, mask=iris_mask, keypoints=keypoints.tolist())
        iris_after = np.asarray(aug['mask'])
        point_after = np.asarray(aug['keypoints'])
        info = aug['applied_transforms'][0][1]
        holes = np.asarray(info.get('holes', np.empty((0,4),dtype=int)))
        covered = np.zeros_like(iris_mask)
        for x0,y0,x1,y1 in holes:
            covered[y0:y1,x0:x1] = 1
        rel = relative_iris(point_after)
        is_dropout = name in ('CoarseDropout','Erasing')
        records.append({'transform':name,'seed':seed,'frame':FRAME,'image_size_px':SIZE,
                        'source_crop_side_px':side,'iris_source_pixels':int(iris_mask.sum()),
                        'covered_crop_fraction':float(covered.mean()) if is_dropout else np.nan,
                        'covered_iris_fraction':float(1-iris_after.sum()/iris_mask.sum()) if is_dropout else np.nan,
                        'iris_center_in_hole':bool(covered[int(np.clip(round(keypoints[0,1]),0,SIZE-1)),int(np.clip(round(keypoints[0,0]),0,SIZE-1))]) if is_dropout else None,
                        'iris_x_px':float(point_after[0,0]),'iris_y_px':float(point_after[0,1]),
                        'corner_a_x_px':float(point_after[1,0]),'corner_a_y_px':float(point_after[1,1]),
                        'corner_b_x_px':float(point_after[2,0]),'corner_b_y_px':float(point_after[2,1]),
                        'relative_iris_dx':float(rel[0]-reference[0]),
                        'relative_iris_dy':float(rel[1]-reference[1])})
        if seed == 0:
            annotated = aug['image'].copy()
            for j,point in enumerate(point_after):
                pos=tuple(np.round(point).astype(int))
                cv2.circle(annotated,pos,3,(255,0,0) if j==0 else (0,255,0),-1)
            cv2.putText(annotated,name,(4,18),cv2.FONT_HERSHEY_SIMPLEX,0.48,(255,255,255),1,cv2.LINE_AA)
            examples.append(annotated)
source = crop.copy()
for j,point in enumerate(keypoints):
    cv2.circle(source,tuple(np.round(point).astype(int)),3,(255,0,0) if j==0 else (0,255,0),-1)
cv2.putText(source,'original',(4,18),cv2.FONT_HERSHEY_SIMPLEX,0.48,(255,255,255),1,cv2.LINE_AA)
grid = np.concatenate([source,*examples],axis=1)
ok, encoded = cv2.imencode('.png', cv2.cvtColor(grid,cv2.COLOR_RGB2BGR))
if not ok:
    raise ValueError('Failed to encode the comparison image')
encoded.tofile(str(ASSETS/'four_eye_augmentations.png'))
table = pd.DataFrame(records)
table.to_csv(ASSETS/'four_eye_augmentations.csv', index=False)
print('Albumentations', A.__version__, 'rows', len(table), 'source crop', side, 'iris pixels', iris_mask.sum())
print(table.groupby('transform')[['covered_crop_fraction','covered_iris_fraction','relative_iris_dx','relative_iris_dy']].agg(['mean','min','max']).to_string())

zero_params = dict(settings['PiecewiseAffine'])
zero_params['scale'] = (0.0, 0.0)
zero_rows = []
for with_keypoints in (False, True):
    pipeline = A.Compose([A.PiecewiseAffine(**zero_params,p=1)],
                         keypoint_params=A.KeypointParams(format='xy',remove_invisible=False) if with_keypoints else None,
                         seed=0)
    try:
        kwargs = {'image':crop, 'mask':iris_mask}
        if with_keypoints:
            kwargs['keypoints'] = keypoints.tolist()
        zero_result = pipeline(**kwargs)
        zero_rows.append({'with_keypoints':with_keypoints, 'status':'ok', 'output_h':zero_result['image'].shape[0],
                          'output_w':zero_result['image'].shape[1], 'error':''})
    except Exception as error:
        zero_rows.append({'with_keypoints':with_keypoints,'status':'error','output_h':None,'output_w':None,
                          'error':f'{type(error).__name__}: {error}'})
pd.DataFrame(zero_rows).to_csv(ASSETS/'piecewise_zero_audit.csv',index=False)

# The rendered summary is calculated from the exported measurements, not edited by hand.
table = pd.read_csv(ASSETS/'four_eye_augmentations.csv')
selection = pd.read_csv(ASSETS/'four_eye_frame_selection.csv')
selected = selection.loc[selection.eye_opening_ratio.idxmax()]
lines = [f"Выбран кадр `{int(selected.frame)}` с максимальным отношением раскрытия к ширине глаза среди просмотренных кадров; это выбор одного примера, не выборка людей. Для каждого основного преобразования использованы {SAMPLES} seed, вероятность применения — 1.",
         '', '| Перекрытие | Число seed | Центр радужки закрыт | Закрыто не менее половины её области | Полностью закрыта |', '| --- | ---: | ---: | ---: | ---: |']
for name in ('CoarseDropout','Erasing'):
    group = table[table['transform'] == name]
    lines.append(f"| {name} | {len(group)} | {group.iris_center_in_hole.eq(True).sum()} | {group.covered_iris_fraction.ge(.5).sum()} | {group.covered_iris_fraction.ge(1).sum()} |")
lines += ['', '| Геометрия | Число seed | Максимальный абсолютный сдвиг по оси углов глаза, в долях расстояния между углами |', '| --- | ---: | ---: |']
for name in ('PiecewiseAffine','Perspective','PiecewiseAffine_near_zero'):
    group = table[table['transform'] == name]
    lines.append(f"| {name} | {len(group)} | {group.relative_iris_dx.abs().max():.4f} |")
zero = pd.read_csv(ASSETS/'piecewise_zero_audit.csv')
image_only = zero[zero.with_keypoints.eq(False)].iloc[0]
with_points = zero[zero.with_keypoints.eq(True)].iloc[0]
lines += ['', f"При `scale=(0, 0)` проверка изображения и маски вернула форму `{int(image_only.output_h)}×{int(image_only.output_w)}` вместо `{SIZE}×{SIZE}`. При передаче 2D-точек: `{with_points.error}`. [CSV с результатами](assets/piecewise_zero_audit.csv).",
          '', 'Для почти нулевого scale приведён один запуск. Эти числа описывают только этот глаз и эти параметры; на других кадрах доля закрытий и относительные сдвиги изменятся.']
doc = ROOT/'docs/augmentation/four_augmentations_target_validity.md'
content = doc.read_text(encoding='utf-8')
start, end = '<!-- BEGIN MEASURED -->', '<!-- END MEASURED -->'
assert content.count(start) == content.count(end) == 1
before, rest = content.split(start)
_, after = rest.split(end)
doc.write_text(before + start + '\n\n' + '\n'.join(lines) + '\n\n' + end + after, encoding='utf-8')
