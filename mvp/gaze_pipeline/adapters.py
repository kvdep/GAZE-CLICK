"""Dataset-specific calibration and labels; no labels enter the model input."""
import json
from pathlib import Path
import cv2
import h5py
import numpy as np
import pandas as pd
from .geometry import unit
from experiments.eve_geometry_audit import pair_nearest


def read_frame(path,index):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise FileNotFoundError(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(index)); ok,frame=cap.read(); cap.release()
    if not ok: raise ValueError(f'cannot decode {path} frame {index}')
    return frame

class EVEAdapter:
    def __init__(self,folder):
        self.folder=Path(folder); self.cams=[]
        for c in ('webcam_l','webcam_r'):
            with h5py.File(self.folder/f'{c}.h5') as f:
                keys=['left_o','right_o','left_PoG_tobii','right_PoG_tobii']
                d={k:(f[k]['data'][:],f[k]['validity'][:].astype(bool)) for k in keys}
                d.update(K=f['camera_matrix'][()].astype(float),T=f['camera_transformation'][()].astype(float),mmpp=f['millimeters_per_pixel'][()].astype(float))
            d['ts']=np.loadtxt(self.folder/f'{c}.timestamps.txt').astype(np.int64); d['path']=self.folder/f'{c}.mp4'; self.cams.append(d)
        self.pairs=pair_nearest(self.cams[0]['ts'],self.cams[1]['ts'])
        self.valid=[]
        used=set(); tolerance=0.5*min(np.median(np.diff(self.cams[0]['ts'])),np.median(np.diff(self.cams[1]['ts'])))
        for i,j in enumerate(self.pairs):
            j=int(j); delta=abs(int(self.cams[0]['ts'][i])-int(self.cams[1]['ts'][j]))
            if j in used or delta>tolerance: continue
            if all(self.cams[0][eye+'_o'][1][i] and self.cams[0][eye+'_PoG_tobii'][1][i] for eye in ('left','right')):
                self.valid.append(i); used.add(j)
    def get(self,i):
        a,b=self.cams; j=int(self.pairs[i]); T1=a['T']; relative=b['T']@np.linalg.inv(T1)
        P1=a['K']@np.eye(4)[:3]; P2=b['K']@relative[:3]
        origins=[]; targets=[]; pixels=[]
        for eye in ('left','right'):
            origins.append(a[eye+'_o'][0][i]); px=a[eye+'_PoG_tobii'][0][i]; pixels.append(px)
            screen=np.r_[px*a['mmpp'],0.,1.]; targets.append((T1@screen)[:3])
        origins=np.asarray(origins,float); targets=np.asarray(targets,float)
        # EVE origin is a normalization estimate, not verified anatomical ground truth.
        return {'images':[read_frame(a['path'],i),read_frame(b['path'],j)],'P':[P1,P2], 'direction':unit(targets-origins),'center':origins,'center_valid':np.zeros(2,dtype=bool),'target_px':np.asarray(pixels),'origin_kind':'eve_normalization_estimate', 'identity':'train13','frames':(int(i),j),'timestamps':(int(a['ts'][i]),int(b['ts'][j])), 'screen':((T1@np.array([0.,0.,0.,1.]))[:3],T1[:3,:3]@np.array([a['mmpp'][0],0,0]),T1[:3,:3]@np.array([0,a['mmpp'][1],0]))}


def ue_axes(pitch,yaw,roll):
    p,y,r=np.deg2rad([pitch,yaw,roll]);cp,sp=np.cos(p),np.sin(p);cy,sy=np.cos(y),np.sin(y);cr,sr=np.cos(r),np.sin(r)
    return np.array([[cp*cy,cp*sy,sp],[sr*sp*cy-cr*sy,sr*sp*sy+cr*cy,-sr*cp],[-(cr*sp*cy+sr*sy),-cr*sp*sy+sr*cy,cr*cp]])

class SyntheticAdapter:
    def __init__(self,folder,keys_dir,subject):
        self.folder=Path(folder); self.subject=subject.lower()
        self.data=pd.read_parquet(self.folder/f'calibrated_metadata_{self.subject}.parquet')
        self.rows={cam:df.set_index('frame_id') for cam,df in self.data.groupby('cam_id')}
        self.keys=json.loads((Path(keys_dir)/f'calibrated_keys_{self.subject}.json').read_text(encoding='utf-8'))
        self.valid=sorted(set(self.rows['left'].index)&set(self.rows['right'].index))
        self.K=np.array([[26/36*1280,0,640],[0,26/24*720,360],[0,0,1]],dtype=float)
    def camera(self,name,i):
        j=self.keys['warmup_frames']+int(i); q=self.keys['camera_transforms'][name]
        C=np.array([q['trans_'+axis][j] for axis in 'xyz'])*10
        axes=ue_axes(q['rot_pitch'][j],q['rot_yaw'][j],q['rot_roll'][j]); R=np.stack([axes[1],-axes[2],axes[0]])
        T=np.eye(4);T[:3,:3]=R;T[:3,3]=-R@C;return T
    def get(self,i):
        rows=[self.rows[c].loc[i] for c in ('left','right')]; T1,T2=(self.camera(c,i) for c in ('left','right')); relative=T2@np.linalg.inv(T1)
        P1=self.K@np.eye(4)[:3];P2=self.K@relative[:3]
        # Key files are overwritten by the generator; reject calibration from a different take.
        for row_check,T in zip(rows,(T1,T2)):
            for eye in ('left','right'):
                w=np.array([row_check[f'eye_{eye}_world_{a}_cm'] for a in 'xyz'],float)*10
                z=self.K@(T@np.r_[w,1])[:3]
                if z[2]<=0: raise ValueError('synthetic calibration projects eye behind camera')
                uv=z[:2]/z[2]; annotated=np.array([row_check[f'eye_{eye}_px_u'],row_check[f'eye_{eye}_px_v']])
                if np.linalg.norm(uv-annotated)>1.0: raise ValueError('synthetic camera keys do not match the metadata frame')
        Tc=self.camera('center',i); center_to_first=T1@np.linalg.inv(Tc)
        screen=((center_to_first@np.array([-301.6/2,-188.5/2,0.,1.]))[:3],center_to_first[:3,:3]@np.array([301.6/2880,0,0]),center_to_first[:3,:3]@np.array([0,188.5/1800,0]))
        row=rows[0]; targets=np.array([row['target_world_'+a+'_cm'] for a in 'xyz'],float)*10
        origin_world=np.array([[row['eye_'+eye+'_world_'+a+'_cm'] for a in 'xyz'] for eye in ('left','right')],float)*10
        transform=lambda p:(T1@np.r_[p,1])[:3]
        origin=np.stack([transform(p) for p in origin_world]); target=transform(targets)
        images=[read_frame(self.folder/('cam_'+c)/r.video_file,i) for c,r in zip(('left','right'),rows)]
        return {'images':images,'P':[P1,P2], 'direction':unit(target[None,:]-origin),'center':origin,'center_valid':np.ones(2,dtype=bool),'target_px':np.tile([row.por_screen_x_px,row.por_screen_y_px],(2,1)),'origin_kind':'synthetic_metadata','identity':self.subject,'frames':(int(i),int(i)),'timestamps':(float(rows[0].timestamp_sec),float(rows[1].timestamp_sec)), 'screen':screen}

class MPIIFaceGazeAdapter:
    """Monocular still images with direction from face center to target, not eyeball labels."""
    def __init__(self,folder,subject):
        self.folder=Path(folder);self.subject=subject
        path=self.folder/'processed'/'mpiifacegaze_full.parquet'
        data=pd.read_parquet(path);self.rows=data[data.subject==subject].reset_index(drop=True)
        if self.rows.empty: raise ValueError('subject has no metadata')
        self.valid=list(range(len(self.rows)))
    def get(self,i):
        row=self.rows.iloc[i];path=self.folder/str(row.subject)/str(row.image_path)
        frame=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None: raise FileNotFoundError(path)
        direction=unit(np.array([row.gaze_target_x_mm-row.face_center_x_mm,row.gaze_target_y_mm-row.face_center_y_mm,row.gaze_target_z_mm-row.face_center_z_mm],float))
        return {'image':frame,'direction':direction,'identity':row.subject,'path':str(path),'origin_kind':'face_center','row':row.to_dict()}
