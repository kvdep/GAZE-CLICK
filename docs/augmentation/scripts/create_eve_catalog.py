from pathlib import Path
import cv2,numpy as np,csv,mediapipe as mp,albumentations as A,nbformat,ast,json
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
root=Path(r'D:\Programs\AGENTIC\scratch\eve_inspect\sample');out=Path(r'D:\ПРОФ\ВУЗ\ВКР\docs\augmentation\assets'); model=Path(r'D:\ПРОФ\ВУЗ\ВКР\DATA\SYNTHETIC_OWN\models\face_landmarker.task')
cap=cv2.VideoCapture(str(root/'webcam_l.mp4'));ok,first=cap.read();assert ok
opts=vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_buffer=model.read_bytes()),num_faces=1)
with vision.FaceLandmarker.create_from_options(opts) as det:
 rgb=cv2.cvtColor(first,cv2.COLOR_BGR2RGB);r=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
H,W=first.shape[:2];lm=np.array([[q.x*W,q.y*H] for q in r.face_landmarks[0]]); ids=[362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398,336,296,334,293,300];xy=lm[ids];lo=xy.min(0);hi=xy.max(0);center=(lo+hi)/2;side=min(int(np.ceil(np.max(hi-lo)*1.35)),W,H);x=int(np.clip(round(center[0]-side/2),0,W-side));y=int(np.clip(round(center[1]-side/2),0,H-side));cap.set(cv2.CAP_PROP_POS_FRAMES,45);ok,frame=cap.read();cap.release();assert ok
crop=cv2.cvtColor(cv2.resize(frame[y:y+side,x:x+side],(256,256)),cv2.COLOR_BGR2RGB)
nb=nbformat.read(r'D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\video_augmentation_lab.ipynb',4);configs={}
for c in nb.cells:
 if c.cell_type=='code' and c.source.startswith('name='):
  tree=ast.parse(c.source); configs[ast.literal_eval(tree.body[0].value)]=ast.literal_eval(tree.body[1].value)
names=list(configs); tiles=[];rows=[]
for index,name in enumerate(names):
 t=A.Compose([getattr(A,name)(**configs[name],p=1)],seed=42);img=t(images=np.stack([crop]))['images'][0]
 img=cv2.resize(img,(192,192));tile=np.full((218,192,3),255,np.uint8);tile[26:]=img;cv2.putText(tile,str(index+1)+'. '+name,(3,18),cv2.FONT_HERSHEY_SIMPLEX,.38,(0,0,0),1,cv2.LINE_AA);tiles.append(tile)
 rows.append([index+1,name,45,42,json.dumps(configs[name],ensure_ascii=False)])
for start in range(0,len(tiles),12):
 subset=tiles[start:start+12]
 while len(subset)<12:subset.append(np.full((218,192,3),255,np.uint8))
 board=np.vstack([np.hstack(subset[i:i+4]) for i in range(0,12,4)])
 cv2.imencode('.png',cv2.cvtColor(board,cv2.COLOR_RGB2BGR))[1].tofile(str(out/f'eve_catalog_{start//12+1:02d}.png'))
with (out/'eve_catalog_params.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.writer(f);w.writerow(['number','augmentation','frame_index','seed','params']);w.writerows(rows)
print('saved',len(rows),'examples')
