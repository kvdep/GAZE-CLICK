"""MediaPipe detection and crop/mask extraction shared by notebook and training."""
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

CONTOURS={'right':[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246], 'left':[362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]}
IRIS={'right':468,'left':473}

class Eyes:
    def __init__(self, model_path, size=(64,128)):
        self.size=size; model_path=Path(model_path)
        options=vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_buffer=model_path.read_bytes()),num_faces=1)
        self.detector=vision.FaceLandmarker.create_from_options(options)
    def close(self): self.detector.close()
    def __call__(self,bgr):
        h,w=bgr.shape[:2]; rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        result=self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
        if not result.face_landmarks: raise ValueError('MediaPipe did not detect a face')
        points=np.array([[x.x*w,x.y*h] for x in result.face_landmarks[0]],dtype=np.float64)
        patches=[]; irises=[]; boxes=[]
        for eye in ('left','right'):
            poly=points[CONTOURS[eye]]; iris=points[IRIS[eye]]
            x0,y0=poly.min(0); x1,y1=poly.max(0); margin=(x1-x0)*0.6
            x0=max(0,int(np.floor(x0-margin))); x1=min(w,int(np.ceil(x1+margin)))
            y0=max(0,int(np.floor(y0-margin))); y1=min(h,int(np.ceil(y1+margin)))
            if x1<=x0 or y1<=y0: raise ValueError('empty eye crop')
            mask=np.zeros((h,w),np.uint8); cv2.fillPoly(mask,[np.rint(poly).astype(np.int32)],255)
            size=(self.size[1],self.size[0]); patch=cv2.resize(rgb[y0:y1,x0:x1],size,interpolation=cv2.INTER_AREA)
            mask=cv2.resize(mask[y0:y1,x0:x1],size,interpolation=cv2.INTER_NEAREST)
            patches.append(np.concatenate([patch,mask[:,:,None]],axis=2)); irises.append(iris); boxes.append((x0,y0,x1,y1))
        return {'patches':np.stack(patches), 'iris_px':np.stack(irises), 'boxes':boxes,'landmarks_px':points}
