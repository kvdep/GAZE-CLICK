"""EVE EyeNet-GRU with pretrained weights and a trainable low-rank adapter.

EyeNet architecture follows Park et al., https://github.com/swook/EVE (MIT).
The two cameras and two eyes are processed as four independent recurrent streams.
"""
from pathlib import Path
import json
import re

import cv2
import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, ConcatDataset
from torchvision.models.resnet import BasicBlock, ResNet

from experiments.eve_geometry_audit import pair_nearest
from .augmentation_selection import augment_eye_streams


class EyeNet(nn.Module):
    """Original checkpoint-compatible ResNet18/GRU EyeNet architecture."""
    def __init__(self):
        super().__init__()
        self.cnn_layers = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=128, norm_layer=nn.InstanceNorm2d)
        self.fc_common = nn.Sequential(nn.Linear(130,128), nn.SELU(inplace=True), nn.Linear(128,128))
        self.rnn_cells = nn.ModuleList([nn.GRUCell(128,128)])
        self.fc_to_gaze = nn.Sequential(nn.Linear(128,128), nn.SELU(inplace=True), nn.Linear(128,2,bias=False), nn.Tanh())
        self.fc_to_pupil = nn.Sequential(nn.Linear(128,128), nn.SELU(inplace=True), nn.Linear(128,1), nn.ReLU(inplace=True))

    def forward(self, images, head_angles):
        if images.ndim != 6 or images.shape[2:] != (4,3,128,128):
            raise ValueError('images must be B,T,4,3,128,128')
        b,t,s = images.shape[:3]
        if head_angles.shape != (b,t,s,2):
            raise ValueError('head_angles must be B,T,4,2')
        features = self.cnn_layers(images.reshape(-1,3,128,128)).reshape(b,t,s,128)
        features = self.fc_common(torch.cat([features,head_angles], dim=-1))
        state = None
        output=[]
        for index in range(t):
            state = self.rnn_cells[0](features[:,index].reshape(b*s,128),state)
            output.append((torch.pi / 2 * self.fc_to_gaze(state)).reshape(b,s,2))
        return torch.stack(output, dim=1)


class LowRankAdapter(nn.Module):
    """LoRA update to a frozen linear layer; initial update is exactly zero."""
    def __init__(self, layer, rank=8, alpha=8):
        super().__init__()
        if not isinstance(layer, nn.Linear) or rank < 1:
            raise ValueError('expected linear layer and positive rank')
        self.base = layer
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.a = nn.Linear(layer.in_features,rank,bias=False)
        self.b = nn.Linear(rank,layer.out_features,bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=5 ** .5)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale*self.b(self.a(x))


def load_pretrained_with_adapter(weights, rank=8, alpha=8):
    model = EyeNet()
    checkpoint = torch.load(Path(weights), map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.fc_common[0] = LowRankAdapter(model.fc_common[0], rank, alpha)
    return model


def pitchyaw_to_vector(a):
    pitch, yaw = a[...,0], a[...,1]
    return torch.stack((torch.cos(pitch)*torch.sin(yaw), torch.sin(pitch), torch.cos(pitch)*torch.cos(yaw)),dim=-1)


def gaze_loss(prediction, target, valid):
    mask = valid.bool() & torch.isfinite(target).all(dim=-1)
    if not mask.any():
        raise ValueError('batch has no valid gaze labels')
    pred = pitchyaw_to_vector(prediction[mask])
    truth = pitchyaw_to_vector(target[mask])
    return (1 - (pred*truth).sum(dim=-1).clamp(-1,1)).mean()


class EVESequence(Dataset):
    """Paired webcam eye videos and EVE normalised head/gaze annotations."""
    def __init__(self, folder, length=4, stride=1, augmentation_configs=None, max_augmentations=3, seed=None, include_faces=False, max_gap_periods=2.5):
        self.folder=Path(folder)
        if length < 1 or stride < 1:
            raise ValueError('length and stride must be positive')
        if max_gap_periods < 1:
            raise ValueError('max_gap_periods must be at least one')
        self.length=length
        self.include_faces=include_faces
        self.augmentation_configs=augmentation_configs
        self.max_augmentations=max_augmentations
        self.random=np.random.default_rng(seed)
        self.cameras=[]
        for camera in ('webcam_l','webcam_r'):
            values={}
            with h5py.File(self.folder / f'{camera}.h5','r') as h:
                for eye in ('left','right'):
                    for suffix in ('h','g_tobii'):
                        key=f'{eye}_{suffix}'
                        values[key]=h[key]['data'][:]
                        values[key+'_valid']=h[key]['validity'][:].astype(bool)
            timestamps=np.loadtxt(self.folder/f'{camera}.timestamps.txt',dtype=np.float64)
            if not np.isfinite(timestamps).all() or np.any(np.abs(timestamps)>2**53) or np.any(timestamps != np.rint(timestamps)):
                raise ValueError('timestamps cannot be converted exactly to int64')
            values['timestamps']=timestamps.astype(np.int64)
            values['video']=self.folder/f'{camera}_eyes.mp4'
            if not values['video'].is_file():
                raise FileNotFoundError(values['video'])
            values['face_video']=self.folder/f'{camera}_face.mp4'
            if include_faces and not values['face_video'].is_file():
                raise FileNotFoundError(values['face_video'])
            self.cameras.append(values)
        left,right=self.cameras
        pairs=pair_nearest(left['timestamps'],right['timestamps'])
        periods=[np.median(np.diff(c['timestamps'])) for c in self.cameras]
        tol=0.5*min(periods)
        max_gap=max_gap_periods*max(periods)
        available=[]
        last_right=-1
        for i,j in enumerate(pairs):
            if abs(int(left['timestamps'][i])-int(right['timestamps'][j])) > tol: continue
            if j <= last_right: continue
            if not all(c[f'{e}_h_valid'][n] and np.isfinite(c[f'{e}_h'][n]).all()
                       for c,n in ((left,i),(right,j)) for e in ('left','right')): continue
            available.append((i,int(j)))
            last_right=int(j)
        self.windows=[]
        previous_start=None
        for k in range(len(available)-length+1):
            if previous_start is not None and k-previous_start<stride: continue
            window=available[k:k+length]
            if all(0 < int(self.cameras[c]['timestamps'][window[x+1][c]])-int(self.cameras[c]['timestamps'][window[x][c]]) <= max_gap
                   for x in range(length-1) for c in range(2)):
                if any(c[f'{e}_g_tobii_valid'][n] and np.isfinite(c[f'{e}_g_tobii'][n]).all()
                       for pair in window for c,n in zip(self.cameras,pair) for e in ('left','right')):
                    self.windows.append(window)
                    previous_start=k
        if not self.windows:
            raise ValueError('no synchronized windows with valid head pose and at least one valid gaze label')

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,index):
        images=[]; faces=[]; angles=[]; targets=[]; valid=[]
        caps=[cv2.VideoCapture(str(c['video'])) for c in self.cameras]
        face_caps=[cv2.VideoCapture(str(c['face_video'])) for c in self.cameras] if self.include_faces else []
        try:
            if not all(c.isOpened() for c in caps+face_caps):
                raise ValueError('cannot open EVE eye or face video')
            for pair in self.windows[index]:
                frame_images=[]; frame_faces=[]; frame_head=[]; frame_target=[]; frame_valid=[]
                for camera_index,(camera,cap,frame_id) in enumerate(zip(self.cameras,caps,pair)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id)
                    ok,frame=cap.read()
                    if not ok: raise ValueError(f'cannot read frame {frame_id}')
                    frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                    frame=cv2.resize(frame,(256,128),interpolation=cv2.INTER_LINEAR)
                    if self.include_faces:
                        face_caps[camera_index].set(cv2.CAP_PROP_POS_FRAMES,frame_id)
                        ok,face=face_caps[camera_index].read()
                        if not ok: raise ValueError(f'cannot read face frame {frame_id}')
                        frame_faces.append(cv2.resize(cv2.cvtColor(face,cv2.COLOR_BGR2RGB),(128,128),interpolation=cv2.INTER_LINEAR))
                    for eye,patch in (('left',frame[:,128:]),('right',frame[:,:128])):
                        frame_images.append(patch)
                        frame_head.append(camera[f'{eye}_h'][frame_id])
                        frame_target.append(camera[f'{eye}_g_tobii'][frame_id])
                        frame_valid.append(camera[f'{eye}_g_tobii_valid'][frame_id])
                images.append(frame_images);faces.append(frame_faces);angles.append(frame_head);targets.append(frame_target);valid.append(frame_valid)
        finally:
            for cap in caps+face_caps: cap.release()
        images=np.asarray(images,dtype=np.uint8)
        if self.include_faces:
            images=np.concatenate((images,np.asarray(faces,dtype=np.uint8)),axis=1)
        seed=-1
        selected=[]
        if self.augmentation_configs is not None:
            seed=int(self.random.integers(0,2**32,dtype=np.uint32))
            images,selected=augment_eye_streams(images,self.augmentation_configs,self.max_augmentations,seed)
        images=images.transpose(0,1,4,2,3).astype(np.float32)*(2/255)-1
        result={'images':torch.from_numpy(images[:,:4]),
                'head_angles':torch.from_numpy(np.asarray(angles,dtype=np.float32)),
                'targets':torch.from_numpy(np.asarray(targets,dtype=np.float32)),
                'valid':torch.from_numpy(np.asarray(valid,dtype=bool)),
                'frame_pairs':torch.tensor(self.windows[index],dtype=torch.int64),
                'timestamps':torch.tensor([[int(self.cameras[c]['timestamps'][frame_id]) for c,frame_id in enumerate(pair)] for pair in self.windows[index]],dtype=torch.int64),
                'augmentation_seed':seed,'augmentation_names':json.dumps(selected,ensure_ascii=False),
                'recording':str(self.folder)}
        if self.include_faces:
            result['faces']=torch.from_numpy(images[:,4:])
        return result


def make_eve_dataset(root, split='train', length=4, stride=1, augmentation_configs=None, max_augmentations=3, seed=None, include_faces=False, max_gap_periods=2.5):
    """Open a single recording or collect complete recordings under split subjects."""
    root=Path(root)
    arguments={'length':length,'stride':stride,'augmentation_configs':augmentation_configs,
               'max_augmentations':max_augmentations,'seed':seed,'include_faces':include_faces,'max_gap_periods':max_gap_periods}
    if (root/'webcam_l.h5').is_file():
        if split=='train' and root.parent.name.startswith(('val','test')):
            raise ValueError('refusing to use a validation or test subject for training')
        if split=='val' and not re.fullmatch(r'val\d+',root.parent.name):
            raise ValueError('validation recording must be inside a val subject folder')
        return EVESequence(root,**arguments)
    if split not in ('train','val'):
        raise ValueError('split must be train or val')
    if root.name=='EVE_NORMALIZED_STEREO':
        report=Path(__file__).resolve().parents[1]/'experiments/eve_extract/logs/train.log'
        if not report.is_file() or 'finished files=' not in report.read_text(encoding='utf-8'):
            raise RuntimeError('EVE extraction is still running or did not finish; inspect mvp/experiments/eve_extract/logs/train.log')
        if include_faces:
            face_report=Path(__file__).resolve().parents[1]/'experiments/eve_extract_faces/logs/train.log'
            if not face_report.is_file() or 'finished files=' not in face_report.read_text(encoding='utf-8'):
                raise RuntimeError('EVE face extraction is still running or did not finish')
    required=('webcam_l.h5','webcam_r.h5','webcam_l_eyes.mp4','webcam_r_eyes.mp4',
              'webcam_l.timestamps.txt','webcam_r.timestamps.txt')
    if include_faces: required+=('webcam_l_face.mp4','webcam_r_face.mp4')
    folders=sorted(p for p in root.glob(f'{split}[0-9][0-9]/*') if p.is_dir())
    datasets=[]
    index_report=[]
    rng=np.random.default_rng(seed)
    for folder in folders:
        missing=[name for name in required if not (folder/name).is_file()]
        if missing:
            index_report.append({'recording':str(folder),'status':'skipped','windows':0,'reason':'missing: '+', '.join(missing)})
            continue
        arguments['seed']=int(rng.integers(0,2**32,dtype=np.uint32))
        try:
            item=EVESequence(folder,**arguments)
            datasets.append(item)
            index_report.append({'recording':str(folder),'status':'ready','windows':len(item),'reason':''})
        except ValueError as e:
            if str(e)!='no synchronized windows with valid head pose and at least one valid gaze label': raise
            index_report.append({'recording':str(folder),'status':'skipped','windows':0,'reason':str(e)})
    if not datasets:
        raise ValueError(f'no complete {split} recordings with valid windows under {root}')
    result=ConcatDataset(datasets)
    result.index_report=index_report
    return result
