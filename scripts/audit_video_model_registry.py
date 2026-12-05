"""Export verified video-model registry and check names in the user's Sheet."""
import csv
import io
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
URL='https://docs.google.com/spreadsheets/d/1J4LHhZXiZYnBFjymL6ayOt2jAafnt4sISfhsUsNiKLo/export?format=csv'
MODELS=[
    ('EyeNet-GRU','EyeNet-GRU','видео глаза и поза головы','каузальный GRU','https://github.com/swook/EVE'),
    ('EyeNet + GazeRefineNet','EyeNet + GazeRefineNet','видео глаза и содержимое экрана','рекуррентная модель','https://github.com/swook/EVE'),
    ('Gaze360','Gaze360 (LSTM Sequence','видео головы','двунаправленный LSTM, окно 7 кадров','https://github.com/erkil1452/gaze360'),
    ('EyeTAG','EyeTAG (Kinematic','видео лица и глаз','каузальный Transformer, окно 48 кадров в протоколе авторов','https://github.com/peter8366/EyeTAG'),
    ('ST-Gaze','ST-Gaze (без SCPT)','видео лица и глаз','GRU по пространственным и временным признакам','https://arxiv.org/abs/2512.17673'),
    ('FE-NET','FE-NET (Ren et al.)','видео лица и глаз','временная модель с GRU','https://doi.org/10.1109/ACCESS.2023.3317013'),
    ('MCGaze','MCGaze (Spatial-Temporal','видео головы, лица и глаз','пространственно-временная обработка','https://github.com/zgchen33/MCGaze'),
    ('STAGE','STAGE (SAM','видео головы и лица','временной модуль внимания; персонализация опциональна','https://github.com/jswati31/stage'),
    ('STTDN','STTDN (Static Transformer','видео лица и глаз','статическая и временная ветви','https://www.mdpi.com/2227-7390/11/3/686'),
    ('Differential Gaze PRECOG','Differential Gaze —','видео лица и калибровочные кадры','в статье есть временной вариант','https://arxiv.org/abs/2610.11036'),
    ('ARGaze','ARGaze','видео сцены от первого лица','каузальная авторегрессия; глаз на входе нет','https://arxiv.org/abs/2602.05132'),
    ('DV-Gaze','DV-Gaze (Dual-View','две камеры, один момент','двухкамерная, временная обработка не установлена','https://github.com/yihuacheng/DVGaze'),
]
with urllib.request.urlopen(URL,timeout=30) as r:
    sheet=list(csv.reader(io.StringIO(r.read().decode('utf-8-sig'))))
rows=[]
for name,needle,inputs,temporal,source in MODELS:
    matching=[i for i,row in enumerate(sheet,1) if len(row)>1 and needle.casefold() in row[1].casefold()]
    if len(matching)!=1: raise ValueError(f'{name}: expected one matching sheet row, got {matching}')
    rows.append({'model':name,'sheet_row':matching[0],'input':inputs,'temporal':temporal,'source':source})
path=ROOT/'docs/models/video_model_registry.csv'
with path.open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print('verified rows',len(rows),'output',path)
