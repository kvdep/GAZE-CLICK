import sys
import shutil
from pathlib import Path

import pytest
import torch
import csv
from torch.utils.data import DataLoader

MVP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(MVP))
from gaze_pipeline.eve_video_training import EVESequence, EyeNet, gaze_loss, load_pretrained_with_adapter, make_eve_dataset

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
