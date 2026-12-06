import sys
import shutil
from pathlib import Path

import pytest
import torch
import csv
import numpy as np
import h5py
from torch.utils.data import DataLoader

MVP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(MVP))
from gaze_pipeline.eve_video_training import EVESequence, EyeNet, gaze_loss, load_pretrained_with_adapter, make_eve_dataset
from gaze_pipeline.vision import FaceFrameUnavailableError
from gaze_pipeline.multisource_video_data import (
    eve_normalized_to_camera_model_target,
    synthetic_camera_angles_to_model,
)

DATA=Path(r'D:\Programs\AGENTIC\scratch\eve_inspect\sample')
WEIGHTS=MVP/'models/weights/eve/eve_eyenet_GRU.pt'
ST_WEIGHTS=MVP/'third_party/st_gaze/weights/efficientnet_b3/best.pth'
EVE_ROOT=MVP.parent/'DATA/EVE_NORMALIZED_STEREO'
IRREGULAR=EVE_ROOT/'train01/step014_image_MIT-i1295626324'


def test_loss_uses_only_valid_targets():
    prediction=torch.tensor([[[[0.,0.],[1.,1.]]]])
    target=torch.tensor([[[[0.,0.],[float('nan'),float('nan')]]]])
    valid=torch.tensor([[[True,False]]])
    assert torch.isfinite(gaze_loss(prediction,target,valid))
    with pytest.raises(ValueError): gaze_loss(prediction,target,torch.zeros_like(valid))


def test_synthetic_target_conversion_reverses_camera_ray():
    pitch_deg=np.array([-28.0,0.0,36.0])
    yaw_deg=np.array([-72.0,41.0,133.0])
    converted=synthetic_camera_angles_to_model(pitch_deg,yaw_deg)
    pitch=np.deg2rad(pitch_deg)
    yaw=np.deg2rad(yaw_deg)
    physical=np.stack((np.cos(pitch)*np.sin(yaw),-np.sin(pitch),np.cos(pitch)*np.cos(yaw)),axis=-1)
    model=np.stack((np.cos(converted[:,0])*np.sin(converted[:,1]),
                    np.sin(converted[:,0]),
                    np.cos(converted[:,0])*np.cos(converted[:,1])),axis=-1)
    np.testing.assert_allclose(model,-physical,atol=1e-6)


def test_eve_target_conversion_applies_inverse_normalization_rotation():
    angles=np.array([0.21,-0.43],dtype=np.float64)
    angle=0.37
    rotation=np.array([[np.cos(angle),-np.sin(angle),0.0],
                       [np.sin(angle), np.cos(angle),0.0],
                       [0.0,0.0,1.0]],dtype=np.float64)
    converted=eve_normalized_to_camera_model_target(angles,rotation)
    normalized=np.array([np.cos(angles[0])*np.sin(angles[1]),
                         -np.sin(angles[0]),
                         np.cos(angles[0])*np.cos(angles[1])])
    expected=rotation.T@normalized
    decoded=np.array([np.cos(converted[0])*np.sin(converted[1]),
                      np.sin(converted[0]),
                      np.cos(converted[0])*np.cos(converted[1])])
    np.testing.assert_allclose(decoded,expected,atol=1e-6)


def test_mixed_epoch_uses_configured_optimizer_update_quotas(tmp_path):
    from gaze_pipeline.train_eve_peft import train_mixed_epoch

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias=torch.nn.Parameter(torch.zeros(2))

        def forward(self,images,head_angles):
            return self.bias.expand(*images.shape[:3],2)

    def make_batch(source):
        return {
            'images':torch.zeros(1,2,3,128,128),
            'head_angles':torch.zeros(1,2,2),
            'targets':torch.zeros(1,2,2),
            'valid':torch.ones(1,2,dtype=torch.bool),
            'source':source,
            'recording':source,
            'augmentation_seed':0,
            'augmentation_names':'',
        }

    model=TinyModel()
    optimizer=torch.optim.SGD(model.parameters(),lr=0.01)
    loaders={
        'EVE':DataLoader([make_batch('EVE')],batch_size=1),
        'MPIIGaze':DataLoader([make_batch('MPIIGaze')],batch_size=1),
    }
    result=train_mixed_epoch(model,loaders,optimizer,torch.device('cpu'),0,
                             tmp_path/'steps.csv',{'EVE':0.75,'MPIIGaze':0.25},
                             steps=4,accumulation_steps=2,seed=13)
    assert result=={'optimizer_steps':4,'source_updates':{'EVE':3,'MPIIGaze':1}}


@pytest.mark.skipif(not DATA.exists() or not WEIGHTS.exists(),reason='real EVE sample or checkpoint unavailable')
def test_pretrained_adapter_preserves_predictions_and_trains(tmp_path):
    from gaze_pipeline.train_eve_peft import restore_checkpoint
    sample=EVESequence(DATA,length=2)[0]
    reference=EyeNet().eval()
    reference.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True),strict=True)
    adapted=load_pretrained_with_adapter(WEIGHTS).eval()
    images=sample['images'][None]
    head=sample['head_angles'][None]
    with torch.no_grad():
        torch.testing.assert_close(reference(images,head),adapted(images,head))
    loss=gaze_loss(adapted(images,head),sample['targets'][None],sample['valid'][None])
    loss.backward()
    trainable=[p for p in adapted.parameters() if p.requires_grad]
    assert len(trainable)==2 and all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    assert all(p.grad is None for p in adapted.parameters() if not p.requires_grad)
    optimizer=torch.optim.AdamW(trainable,lr=1e-4)
    optimizer.step()
    checkpoint=tmp_path/'checkpoint.pt'
    torch.save({'model':adapted.state_dict(),'optimizer':optimizer.state_dict(),'architecture':'eyenet','rank':8},checkpoint)
    restored=load_pretrained_with_adapter(WEIGHTS)
    restored_optimizer=torch.optim.AdamW([p for p in restored.parameters() if p.requires_grad],lr=1e-4)
    restore_checkpoint(restored,restored_optimizer,checkpoint,'eyenet',8)
    for old,new in zip(adapted.parameters(),restored.parameters()):torch.testing.assert_close(old,new)
    with pytest.raises(ValueError):restore_checkpoint(restored,restored_optimizer,checkpoint,'stgaze',8)


@pytest.mark.skipif(not DATA.exists(),reason='real EVE sample unavailable')
def test_collection_separates_training_and_validation(tmp_path):
    for subject in ('train01','val01'):
        folder=tmp_path/subject/'recording'
        folder.mkdir(parents=True)
        for camera in ('webcam_l','webcam_r'):
            for suffix in ('.h5','_eyes.mp4','.timestamps.txt'):
                name=camera+suffix
                shutil.copyfile(DATA/name,folder/name)
    train=make_eve_dataset(tmp_path,split='train',length=2,stride=2)
    val=make_eve_dataset(tmp_path,split='val',length=2,stride=2)
    assert len(train.datasets)==len(val.datasets)==1
    assert 'train01' in train[0]['recording'] and 'val01' in val[0]['recording']
    with pytest.raises(ValueError):
        make_eve_dataset(tmp_path/'val01'/'recording',split='train',length=2)


@pytest.mark.skipif(not IRREGULAR.exists(),reason='real irregular EVE recording unavailable')
def test_pairing_allows_missing_frame_numbers_without_reusing_frames():
    dataset=EVESequence(IRREGULAR,length=4,stride=4)
    assert dataset.windows
    assert all(all(a[0]<b[0] and a[1]<b[1] for a,b in zip(window,window[1:])) for window in dataset.windows)
    assert any(any(b[0]-a[0]>1 or b[1]-a[1]>1 for a,b in zip(window,window[1:])) for window in dataset.windows)


def test_mediapipe_miss_invalidates_only_that_camera_frame(tmp_path,monkeypatch):
    folder=tmp_path/'train01'/'recording'
    folder.mkdir(parents=True)
    frame_count=3
    timestamps=np.arange(frame_count,dtype=np.int64)
    np.savetxt(folder/'webcam_l.timestamps.txt',timestamps,fmt='%d')
    np.savetxt(folder/'webcam_r.timestamps.txt',timestamps,fmt='%d')
    for camera_name in ('webcam_l','webcam_r'):
        (folder/f'{camera_name}.mp4').touch()
        with h5py.File(folder/f'{camera_name}.h5','w') as h5:
            for eye in ('left','right'):
                for suffix,width in (('h',2),('g_tobii',2),('R',3)):
                    group=h5.create_group(f'{eye}_{suffix}')
                    if suffix=='R':
                        values=np.repeat(np.eye(3,dtype=np.float32)[None],frame_count,axis=0)
                    else:
                        values=np.zeros((frame_count,width),dtype=np.float32)
                    group.create_dataset('data',data=values)
                    group.create_dataset('validity',data=np.ones(frame_count,dtype=bool))

    class FakeCapture:
        def __init__(self,path):
            self.camera_offset=10 if 'webcam_r' in str(path) else 0
            self.frame_index=0
        def isOpened(self): return True
        def set(self,property_id,value):
            self.frame_index=int(value)
            return True
        def read(self):
            value=self.frame_index+self.camera_offset
            return True,np.full((8,8,3),value,dtype=np.uint8)
        def release(self): pass

    class FakeExtractor:
        size=(128,128)
        def __call__(self,bgr):
            if bgr[0,0,0]==1:
                raise FaceFrameUnavailableError('test face miss')
            value=int(bgr[0,0,0])
            patches=np.full((2,128,128,4),value,dtype=np.uint8)
            masks=np.full((2,128,128),255,dtype=np.uint8)
            return {
                'patches':patches,'masks':masks,
                'head_angles_rad':np.array([0.1,0.2],dtype=np.float32),
            }

    monkeypatch.setattr('gaze_pipeline.eve_video_training.cv2.VideoCapture',FakeCapture)
    dataset=EVESequence(folder,length=2,stride=1,image_source='mediapipe_raw',
                        eye_extractor=FakeExtractor(),raw_cache_dir=tmp_path/'raw_cache')
    sample=dataset[0]

    assert dataset.mediapipe_frame_attempts==4
    assert dataset.mediapipe_frame_misses==1
    assert sample['valid'][1,:2].tolist()==[False,False]
    assert sample['valid'][1,2:].tolist()==[True,True]
    assert torch.isnan(sample['targets'][1,:2]).all()
    assert torch.all(sample['images'][1,:2]==-1.0)
    assert torch.all(sample['masks'][1,:2]==0)
    assert torch.all(sample['head_angles'][1,:2]==0)


@pytest.mark.skipif(not DATA.exists() or not ST_WEIGHTS.exists(),reason='EVE sample or ST-Gaze checkpoint unavailable')
def test_st_gaze_adapter_and_frozen_batch_norm():
    from gaze_pipeline.st_gaze_training import load_st_gaze_with_adapter
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sample=EVESequence(DATA,length=2,include_faces=True)[0]
    model=load_st_gaze_with_adapter(ST_WEIGHTS).to(device).train()
    assert not model.network.training
    images=sample['images'][None].to(device)
    faces=sample['faces'][None].to(device)
    targets=sample['targets'][None].to(device)
    valid=sample['valid'][None].to(device)
    with torch.no_grad():
        adapted=model(images,None,faces)
        adapter=model.network.fc_to_gaze[0]
        model.network.fc_to_gaze[0]=adapter.base
        reference=model(images,None,faces)
        model.network.fc_to_gaze[0]=adapter
        torch.testing.assert_close(adapted,reference)
    result=model(images,None,faces)
    assert result.shape==(1,2,4,2)
    gaze_loss(result,targets,valid).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


@pytest.mark.skipif(not EVE_ROOT.exists() or not WEIGHTS.exists(),reason='held-out EVE files or weights unavailable')
def test_validation_exports_real_valid_targets(tmp_path):
    from gaze_pipeline.train_eve_peft import evaluate
    candidates=sorted(EVE_ROOT.glob('val[0-9][0-9]/*/webcam_l.h5'))
    assert candidates
    dataset=EVESequence(candidates[0].parent,length=2,stride=2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_pretrained_with_adapter(WEIGHTS).to(device)
    output=tmp_path/'predictions.csv'
    count=evaluate(model,DataLoader(dataset,batch_size=1),device,output,max_batches=1)
    with output.open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    assert count==len(rows)>0
    assert all(0<=float(row['error_deg'])<=180 and 'val' in row['recording'] for row in rows)
