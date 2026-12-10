"""EVE EyeNet-GRU with pretrained weights and a trainable low-rank adapter.

EyeNet architecture follows Park et al., https://github.com/swook/EVE (MIT).
The two cameras and two eyes are processed as four independent recurrent streams.
"""
from pathlib import Path
import json
import os
import re
import zipfile

import cv2
import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, ConcatDataset
from torchvision.models.resnet import BasicBlock, ResNet

from experiments.eve_geometry_audit import audit_timestamp_pairs
from .augmentation_selection import augment_eye_streams
from .multisource_video_data import eve_normalized_to_camera_model_target
from .perspective_normalization import PERSPECTIVE_NORM_VERSION, normalize_frame_perspective, rotate_pitchyaw
from .vision import FaceFrameUnavailableError


class EyeNet(nn.Module):
    """Original checkpoint-compatible ResNet18/GRU EyeNet architecture."""
    def __init__(self):
        super().__init__()
        self.cnn_layers = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=128, norm_layer=nn.InstanceNorm2d)
        self.video_adapter = None
        self.cross_view_placement = 'none'
        self.cross_view_before_temporal = None
        self.cross_view_after_temporal = None
        self.cross_view_after_gru = None
        self.freeze_spatial_backbone = False
        self.fc_common = nn.Sequential(nn.Linear(130,128), nn.SELU(inplace=True), nn.Linear(128,128))
        self.rnn_cells = nn.ModuleList([nn.GRUCell(128,128)])
        self.fc_to_gaze = nn.Sequential(nn.Linear(128,128), nn.SELU(inplace=True), nn.Linear(128,2,bias=False), nn.Tanh())
        self.fc_to_pupil = nn.Sequential(nn.Linear(128,128), nn.SELU(inplace=True), nn.Linear(128,1), nn.ReLU(inplace=True))

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_spatial_backbone:
            if hasattr(self.cnn_layers,'backbone'):
                self.cnn_layers.backbone.eval()
            if hasattr(self.cnn_layers,'detector'):
                self.cnn_layers.detector.eval()
        return self

    def forward(self, images, head_angles):
        if images.ndim != 6 or images.shape[3:] != (3,128,128) or images.shape[2] < 1:
            raise ValueError('images must be B,T,S,3,128,128 with S >= 1')
        b,t,s = images.shape[:3]
        if head_angles.shape != (b,t,s,2):
            raise ValueError('head_angles must be B,T,S,2')
        features = self.cnn_layers(images.reshape(-1,3,128,128)).reshape(b,t,s,128)
        if self.cross_view_before_temporal is not None:
            features = self.cross_view_before_temporal(features)
        if self.video_adapter is not None:
            features = self.video_adapter(features)
        if self.cross_view_after_temporal is not None:
            features = self.cross_view_after_temporal(features)
        features = self.fc_common(torch.cat([features,head_angles], dim=-1))
        state = None
        gru_states = []
        for index in range(t):
            state = self.rnn_cells[0](features[:,index].reshape(b*s,128),state)
            gru_states.append(state.reshape(b,s,128))
        states = torch.stack(gru_states, dim=1)
        if self.cross_view_after_gru is not None:
            states = self.cross_view_after_gru(states)
        return torch.pi / 2 * self.fc_to_gaze(states)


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


def load_eyenet_author_checkpoint(weights):
    """Load the complete author EyeNet-GRU checkpoint without adding trainable PEFT layers."""
    model = EyeNet()
    checkpoint = torch.load(Path(weights), map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_pretrained_with_adapter(weights, rank=8, alpha=8):
    model = load_eyenet_author_checkpoint(weights)
    model.fc_common[0] = LowRankAdapter(model.fc_common[0], rank, alpha)
    return model


def build_eyenet_tier(
    tier,
    weights=None,
    rank=8,
    alpha=8,
    backbone_dir=None,
    backbone_name='resnet18',
    cross_view_placement='none',
    cross_view_adapter_dim=64,
    cross_view_fusion_type='mlp',
    adapter_mode='v2',
):
    """Build EyeNet from scratch, ImageNet backbone, or author gaze weights."""
    from .cross_view_adapter import attach_cross_view_adapters

    if tier not in (0,1,2):
        raise ValueError('EyeNet tier must be 0, 1, or 2')
    if tier==2:
        if weights is None or not Path(weights).is_file():
            raise FileNotFoundError('Tier 2 requires the verified author EyeNet checkpoint')
        model = load_pretrained_with_adapter(weights,rank,alpha)
        cross_view_modules = attach_cross_view_adapters(
            model,
            placement=cross_view_placement,
            adapter_dim=cross_view_adapter_dim,
            fusion_type=cross_view_fusion_type,
        )
        for module in cross_view_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        model._cross_view_parameters = sum(
            parameter.numel() for module in cross_view_modules
            for parameter in module.parameters() if parameter.requires_grad
        )
        return model
    model=EyeNet()
    if tier==1:
        from .video_backbones import VideoTemporalAdapter, build_video_gaze_encoder
        directory=Path(backbone_dir) if backbone_dir is not None else Path(__file__).resolve().parents[1]/'models/weights/backbones'
        directory.mkdir(parents=True,exist_ok=True)
        encoder,metadata=build_video_gaze_encoder(backbone_name,directory,pretrained=True,output_dim=128,adapter_mode=adapter_mode)
        model.cnn_layers=encoder
        temporal_hidden=512 if adapter_mode=='v2' else 256
        model.video_adapter=VideoTemporalAdapter(feature_dim=128,hidden_dim=temporal_hidden,temporal_kernel=3)
        model.freeze_spatial_backbone=True
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        cross_view_modules = attach_cross_view_adapters(
            model,
            placement=cross_view_placement,
            adapter_dim=cross_view_adapter_dim,
            fusion_type=cross_view_fusion_type,
        )
        spatial_adapter_modules=(list(encoder.spatial_adapters) if hasattr(encoder,'spatial_adapters')
                                 else [encoder.spatial_adapter])
        feature_projection_modules=([encoder.projections,encoder.fusion] if hasattr(encoder,'projections')
                                    else [encoder.projection])
        for module in (*spatial_adapter_modules,*feature_projection_modules,model.video_adapter,
                       *cross_view_modules,model.fc_common,model.rnn_cells,model.fc_to_gaze):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        model._backbone_metadata=metadata
        model._cross_view_parameters = sum(
            parameter.numel() for module in cross_view_modules
            for parameter in module.parameters() if parameter.requires_grad
        )
        model._peft_adapter_parameters=sum(
            parameter.numel() for module in (*spatial_adapter_modules,model.video_adapter,*cross_view_modules)
            for parameter in module.parameters() if parameter.requires_grad
        )
        model._backbone_tensors_loaded=len(encoder.state_dict())
        return model
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    cross_view_modules = attach_cross_view_adapters(
        model,
        placement=cross_view_placement,
        adapter_dim=cross_view_adapter_dim,
        fusion_type=cross_view_fusion_type,
    )
    model._cross_view_parameters = sum(
        parameter.numel() for module in cross_view_modules
        for parameter in module.parameters() if parameter.requires_grad
    )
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
    def __init__(self, folder, length=32, stride=8, augmentation_configs=None, max_augmentations=3, seed=None, include_faces=False, max_gap_periods=2.5, image_source='eve_eyes', eye_extractor=None, eve_zip=None, raw_cache_dir=None, perspective_normalization=False, crop_cache=None):
        self.folder=Path(folder)
        if length < 1 or stride < 1:
            raise ValueError('length and stride must be positive')
        if max_gap_periods < 1:
            raise ValueError('max_gap_periods must be at least one')
        self.length=length
        self.include_faces=include_faces
        self.perspective_normalization=bool(perspective_normalization)
        self.crop_cache=crop_cache
        if image_source not in ('eve_eyes','mediapipe_raw'):
            raise ValueError("image_source must be 'eve_eyes' or 'mediapipe_raw'")
        if image_source=='mediapipe_raw' and eye_extractor is None:
            raise ValueError('mediapipe_raw requires the same EyeLandmarker extractor used by inference')
        if image_source=='mediapipe_raw' and raw_cache_dir is None:
            raise ValueError('mediapipe_raw requires an explicit D: drive raw_cache_dir')
        self.image_source=image_source
        self.eye_extractor=eye_extractor
        self.eve_zip=Path(eve_zip) if eve_zip is not None else None
        self.raw_cache_dir=Path(raw_cache_dir) if raw_cache_dir is not None else None
        self.mediapipe_frame_attempts=0
        self.mediapipe_frame_misses=0
        self.augmentation_configs=augmentation_configs
        self.max_augmentations=max_augmentations
        self.random=np.random.default_rng(seed)
        self.cameras=[]
        for camera in ('webcam_l','webcam_r'):
            values={}
            with h5py.File(self.folder / f'{camera}.h5','r') as h:
                if 'camera_matrix' in h:
                    values['K']=h['camera_matrix'][()].astype(np.float64)
                for eye in ('left','right'):
                    for suffix in ('h','g_tobii','R'):
                        key=f'{eye}_{suffix}'
                        values[key]=h[key]['data'][:]
                        values[key+'_valid']=h[key]['validity'][:].astype(bool)
            timestamps=np.loadtxt(self.folder/f'{camera}.timestamps.txt',dtype=np.float64)
            if not np.isfinite(timestamps).all() or np.any(np.abs(timestamps)>2**53) or np.any(timestamps != np.rint(timestamps)):
                raise ValueError('timestamps cannot be converted exactly to int64')
            values['timestamps']=timestamps.astype(np.int64)
            values['video']=self.folder/f'{camera}_eyes.mp4'
            if image_source=='eve_eyes' and not values['video'].is_file():
                raise FileNotFoundError(values['video'])
            values['raw_video']=self.folder/f'{camera}.mp4'
            values['face_video']=self.folder/f'{camera}_face.mp4'
            if include_faces and image_source=='eve_eyes' and not values['face_video'].is_file():
                raise FileNotFoundError(values['face_video'])
            self.cameras.append(values)
        left,right=self.cameras
        periods=[np.median(np.diff(c['timestamps'])) for c in self.cameras]
        max_gap=max_gap_periods*max(periods)
        head_valid=[]
        for camera in self.cameras:
            valid=np.ones(len(camera['timestamps']),dtype=bool)
            for eye in ('left','right'):
                valid &= camera[f'{eye}_h_valid'] & np.isfinite(camera[f'{eye}_h']).all(axis=1)
            head_valid.append(valid)
        self.pair_audit=audit_timestamp_pairs(
            left['timestamps'],right['timestamps'],head_valid[0],head_valid[1]
        )
        available=[]
        for row in self.pair_audit.itertuples(index=False):
            if row.accepted:
                available.append((row.left_frame,row.right_frame))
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

    def _raw_video_path(self,camera_index):
        camera_name=('webcam_l','webcam_r')[camera_index]
        local=self.folder/f'{camera_name}.mp4'
        if local.is_file():
            return local
        if self.eve_zip is None or not self.eve_zip.is_file():
            raise FileNotFoundError(f'raw EVE video is absent; provide the EVE ZIP: {local}')
        root=next((parent for parent in self.folder.parents if parent.name=='EVE_NORMALIZED_STEREO'),None)
        if root is None:
            raise ValueError('folder must be under EVE_NORMALIZED_STEREO when reading raw video from the EVE ZIP')
        relative=self.folder.relative_to(root)
        output=self.raw_cache_dir/relative/f'{camera_name}.mp4'
        if output.is_file():
            return output
        member=(Path('eve_dataset')/relative/camera_name).as_posix()+'.mp4'
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=output.with_suffix(output.suffix+'.partial')
        try:
            with zipfile.ZipFile(self.eve_zip) as archive:
                info=archive.getinfo(member)
                with archive.open(info) as source, temporary.open('wb') as destination:
                    while True:
                        block=source.read(1024*1024)
                        if not block: break
                        destination.write(block)
            if temporary.stat().st_size!=info.file_size:
                raise IOError(f'incomplete EVE raw video extraction: {member}')
            os.replace(temporary,output)
        finally:
            if temporary.exists(): temporary.unlink()
        return output

    def __len__(self):
        return len(self.windows)

    def training_state_dict(self):
        """Persist EVE's per-recording augmentation RNG and preprocessing audit counters."""
        return {
            "format_version": 1,
            "augmentation_rng": self.random.bit_generator.state,
            "mediapipe_frame_attempts": int(self.mediapipe_frame_attempts),
            "mediapipe_frame_misses": int(self.mediapipe_frame_misses),
        }

    def load_training_state_dict(self, state):
        if state.get("format_version") != 1:
            raise ValueError("unsupported EVE dataset state format")
        self.random.bit_generator.state = state["augmentation_rng"]
        self.mediapipe_frame_attempts = int(state["mediapipe_frame_attempts"])
        self.mediapipe_frame_misses = int(state["mediapipe_frame_misses"])

    def __getitem__(self,index):
        images=[]; faces=[]; angles=[]; targets=[]; valid=[]; masks=[]; norm_rotations=[]
        use_crop_cache=self.image_source=='mediapipe_raw' and self.crop_cache is not None
        video_paths=(None if use_crop_cache else
                     ([self._raw_video_path(i) for i in range(2)] if self.image_source=='mediapipe_raw'
                      else [camera['video'] for camera in self.cameras]))
        caps=[None,None] if use_crop_cache else [cv2.VideoCapture(str(path)) for path in video_paths]
        face_caps=[cv2.VideoCapture(str(c['face_video'])) for c in self.cameras] if self.include_faces and self.image_source=='eve_eyes' else []
        try:
            if not use_crop_cache and not all(c.isOpened() for c in caps+face_caps):
                raise ValueError('cannot open the configured EVE raw, eye, or face video')
            for pair in self.windows[index]:
                frame_images=[]; frame_faces=[]; frame_head=[]; frame_target=[]; frame_valid=[]; frame_masks=[]; frame_rotations=[]
                for camera_index,(camera,frame_id) in enumerate(zip(self.cameras,pair)):
                    camera_frame_valid=True
                    eye_r_norms=[np.eye(3,dtype=np.float32),np.eye(3,dtype=np.float32)]
                    if self.image_source=='mediapipe_raw':
                        norm_tag=PERSPECTIVE_NORM_VERSION if self.perspective_normalization else 'raw'
                        disk_key=f"eve|{self.folder.parent.name}/{self.folder.name}|{camera_index}|{int(frame_id)}|p{int(self.perspective_normalization)}|{norm_tag}"
                        cached=self.crop_cache.get(disk_key) if use_crop_cache else None
                        if cached is not None:
                            camera_frame_valid=bool(cached['frame_valid'])
                            if not camera_frame_valid:
                                crop_height,crop_width=cached['patches'].shape[1],cached['patches'].shape[2]
                                empty_crop=np.zeros((crop_height,crop_width,3),dtype=np.uint8)
                                empty_mask=np.zeros((crop_height,crop_width),dtype=np.uint8)
                                empty_head=np.zeros(2,dtype=np.float32)
                                frame_images.extend([empty_crop.copy(),empty_crop.copy()])
                                frame_masks.extend([empty_mask.copy(),empty_mask.copy()])
                                frame_head.extend([empty_head.copy(),empty_head.copy()])
                                if self.include_faces:
                                    frame_faces.append(np.zeros((crop_height,crop_width,3),dtype=np.uint8))
                            else:
                                frame_images.extend([cached['patches'][e] for e in range(2)])
                                frame_head.extend([cached['head_angles'][e] for e in range(2)])
                                eye_r_norms=[cached['r_norms'][e].astype(np.float32) for e in range(2)]
                                if self.include_faces:
                                    frame_faces.append(cached['face_patch'])
                                frame_masks.extend([cached['masks'][e] for e in range(2)])
                        else:
                            cap=caps[camera_index]
                            if cap is None:
                                cap=cv2.VideoCapture(str(self._raw_video_path(camera_index)))
                                if not cap.isOpened():
                                    raise ValueError('cannot open the configured EVE raw, eye, or face video')
                                caps[camera_index]=cap
                            cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id)
                            ok,frame=cap.read()
                            if not ok: raise ValueError(f'cannot read frame {frame_id}')
                            self.mediapipe_frame_attempts+=1
                            try:
                                view=self.eye_extractor(frame)
                                if view['head_angles_rad'] is None:
                                    raise FaceFrameUnavailableError('MediaPipe did not return head pose')
                                if self.perspective_normalization and view.get('head_rotation_cv') is None:
                                    raise FaceFrameUnavailableError('MediaPipe did not return rotation matrix for perspective normalization')
                            except FaceFrameUnavailableError:
                                self.mediapipe_frame_misses+=1
                                camera_frame_valid=False
                                crop_height,crop_width=self.eye_extractor.size
                                empty_crop=np.zeros((crop_height,crop_width,3),dtype=np.uint8)
                                empty_mask=np.zeros((crop_height,crop_width),dtype=np.uint8)
                                empty_head=np.zeros(2,dtype=np.float32)
                                frame_images.extend([empty_crop.copy(),empty_crop.copy()])
                                frame_masks.extend([empty_mask.copy(),empty_mask.copy()])
                                frame_head.extend([empty_head.copy(),empty_head.copy()])
                                if self.include_faces:
                                    frame_faces.append(np.zeros((crop_height,crop_width,3),dtype=np.uint8))
                                if use_crop_cache:
                                    self.crop_cache.put(disk_key,{
                                        'patches':np.stack([empty_crop,empty_crop],axis=0),
                                        'face_patch':np.zeros((crop_height,crop_width,3),dtype=np.uint8),
                                        'masks':np.stack([empty_mask,empty_mask],axis=0),
                                        'head_angles':np.zeros((2,2),dtype=np.float32),
                                        'r_norms':np.stack([np.eye(3,dtype=np.float32),np.eye(3,dtype=np.float32)],axis=0),
                                        'frame_valid':False,
                                    })
                            else:
                                need_face=bool(self.include_faces or use_crop_cache)
                                eye_centers=None
                                if self.perspective_normalization:
                                    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                                    persp=normalize_frame_perspective(
                                        rgb,
                                        view['landmarks_px'],
                                        view['head_rotation_cv'],
                                        camera_K=camera.get('K'),
                                        output_size=tuple(self.eye_extractor.size),
                                        include_face=need_face,
                                    )
                                    patches_pair=[persp['patches_rgb'][e] for e in range(2)]
                                    masks_pair=[persp['masks_norm'][e] for e in range(2)]
                                    heads_pair=[persp['head_angles_norm'][e] for e in range(2)]
                                    eye_r_norms=[persp['R_norm'][e].astype(np.float32) for e in range(2)]
                                    eye_centers=persp['eye_centers_cam_mm'].astype(np.float32)
                                    face_rgb=persp['face_rgb'] if need_face else None
                                else:
                                    patches_pair=[view['patches'][e,:,:,:3] for e in range(2)]
                                    masks_pair=[view['masks'][e] for e in range(2)]
                                    heads_pair=[view['head_angles_rad'],view['head_angles_rad']]
                                    face_rgb=view['face_patch'] if need_face else None
                                frame_images.extend(patches_pair)
                                frame_head.extend(heads_pair)
                                if self.include_faces:
                                    frame_faces.append(face_rgb)
                                frame_masks.extend(masks_pair)
                                if use_crop_cache:
                                    cache_entry={
                                        'patches':np.stack(patches_pair,axis=0),
                                        'face_patch':face_rgb,
                                        'masks':np.stack(masks_pair,axis=0),
                                        'head_angles':np.asarray(heads_pair,dtype=np.float32),
                                        'r_norms':np.stack(eye_r_norms,axis=0),
                                        'frame_valid':True,
                                    }
                                    if eye_centers is not None:
                                        cache_entry['eye_centers_cam_mm']=eye_centers
                                    self.crop_cache.put(disk_key,cache_entry)
                    else:
                        cap=caps[camera_index]
                        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id)
                        ok,frame=cap.read()
                        if not ok: raise ValueError(f'cannot read frame {frame_id}')
                        frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                        frame=cv2.resize(frame,(256,128),interpolation=cv2.INTER_LINEAR)
                    if self.include_faces and self.image_source=='eve_eyes':
                        face_caps[camera_index].set(cv2.CAP_PROP_POS_FRAMES,frame_id)
                        ok,face=face_caps[camera_index].read()
                        if not ok: raise ValueError(f'cannot read face frame {frame_id}')
                        frame_faces.append(cv2.resize(cv2.cvtColor(face,cv2.COLOR_BGR2RGB),(128,128),interpolation=cv2.INTER_LINEAR))
                    if self.image_source=='eve_eyes':
                        for eye,patch in (('left',frame[:,128:]),('right',frame[:,:128])):
                            frame_images.append(patch)
                            frame_head.append(camera[f'{eye}_h'][frame_id])
                    for eye_idx,eye in enumerate(('left','right')):
                        gaze_valid=bool(camera[f'{eye}_g_tobii_valid'][frame_id])
                        if self.image_source=='mediapipe_raw':
                            gaze_valid=gaze_valid and camera_frame_valid and bool(camera[f'{eye}_R_valid'][frame_id])
                            if gaze_valid:
                                gaze_target=eve_normalized_to_camera_model_target(
                                    camera[f'{eye}_g_tobii'][frame_id],camera[f'{eye}_R'][frame_id])
                                if self.perspective_normalization:
                                    gaze_target=rotate_pitchyaw(gaze_target,eye_r_norms[eye_idx])
                            else:
                                gaze_target=np.full(2,np.nan,dtype=np.float32)
                        else:
                            gaze_target=camera[f'{eye}_g_tobii'][frame_id]
                        frame_target.append(gaze_target)
                        frame_valid.append(gaze_valid)
                        frame_rotations.append(eye_r_norms[eye_idx])
                images.append(frame_images);faces.append(frame_faces);angles.append(frame_head);targets.append(frame_target);valid.append(frame_valid);masks.append(frame_masks);norm_rotations.append(frame_rotations)
        finally:
            for cap in caps+face_caps:
                if cap is not None: cap.release()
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
        if self.image_source=='mediapipe_raw':
            result['masks']=torch.from_numpy(np.asarray(masks,dtype=np.uint8))
        if self.perspective_normalization:
            result['norm_rotations']=torch.from_numpy(np.asarray(norm_rotations,dtype=np.float32))
        return result


def make_eve_dataset(root, split='train', length=32, stride=8, augmentation_configs=None, max_augmentations=3, seed=None, include_faces=False, max_gap_periods=2.5, image_source='eve_eyes', eye_extractor=None, eve_zip=None, raw_cache_dir=None, perspective_normalization=False, crop_cache=None, subject_folders=None):
    """Open a single recording or collect complete recordings under split subjects."""
    root=Path(root)
    arguments={'length':length,'stride':stride,'augmentation_configs':augmentation_configs,
               'max_augmentations':max_augmentations,'seed':seed,'include_faces':include_faces,'max_gap_periods':max_gap_periods,
               'image_source':image_source,'eye_extractor':eye_extractor,'eve_zip':eve_zip,'raw_cache_dir':raw_cache_dir,
               'perspective_normalization':perspective_normalization,'crop_cache':crop_cache}
    if (root/'webcam_l.h5').is_file():
        if split=='train' and root.parent.name.startswith(('val','test')):
            raise ValueError('refusing to use a validation or test subject for training')
        if split=='val' and not re.fullmatch(r'val\d+',root.parent.name):
            raise ValueError('validation recording must be inside a val subject folder')
        return EVESequence(root,**arguments)
    if split not in ('train','val','test'):
        raise ValueError('split must be train, val, or test')
    if root.name=='EVE_NORMALIZED_STEREO':
        report=Path(__file__).resolve().parents[1]/'experiments/eve_extract/logs/train.log'
        if not report.is_file() or 'finished files=' not in report.read_text(encoding='utf-8'):
            raise RuntimeError('EVE extraction is still running or did not finish; inspect mvp/experiments/eve_extract/logs/train.log')
    if include_faces and image_source=='eve_eyes':
            face_report=Path(__file__).resolve().parents[1]/'experiments/eve_extract_faces/logs/train.log'
            if not face_report.is_file() or 'finished files=' not in face_report.read_text(encoding='utf-8'):
                raise RuntimeError('EVE face extraction is still running or did not finish')
    required=('webcam_l.h5','webcam_r.h5','webcam_l.timestamps.txt','webcam_r.timestamps.txt')
    if image_source=='eve_eyes': required+=('webcam_l_eyes.mp4','webcam_r_eyes.mp4')
    if include_faces and image_source=='eve_eyes': required+=('webcam_l_face.mp4','webcam_r_face.mp4')
    if subject_folders is not None:
        folders=sorted(
            p for sub in subject_folders if (root/str(sub)).is_dir()
            for p in (root/str(sub)).iterdir() if p.is_dir()
        )
    else:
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
