"""Shared preprocessing and batch conversion for notebook, training and inference."""
import numpy as np
import torch
from .geometry import triangulate,intersect_screen


def prepare_views(images, projection_matrices, extractor, brightness=0.0, contrast=1.0):
    """Transform two unlabeled frames into the exact inputs used by the model."""
    views=[extractor(frame) for frame in images]
    iris=np.stack([triangulate(projection_matrices[0],projection_matrices[1],views[0]['iris_px'][e],views[1]['iris_px'][e]) for e in range(2)])
    patches=np.stack([v['patches'] for v in views]).astype(np.float32)
    patches[...,:3]=np.clip(patches[...,:3]*contrast+brightness,0,255)
    return patches.transpose(0,1,4,2,3)/255.0,iris,views


def prepare_sequence(adapter, frame_indices, extractor, brightness=0.0, contrast=1.0, augmentation=None, seed=0):
    if augmentation is not None and (brightness != 0.0 or contrast != 1.0):
        raise ValueError('choose either Albumentations or brightness/contrast parameters')
    records=[]
    for idx in frame_indices:
        sample=adapter.get(int(idx))
        patches,iris,views=prepare_views(sample['images'],sample['P'],extractor,brightness,contrast)
        records.append({'images':patches,'iris':iris,'direction':sample['direction'],'center':sample['center'],'center_valid':sample['center_valid'],'target_px':sample['target_px'],'screen':sample['screen'],'raw':sample,'views':views})
    if not records: raise ValueError('empty sequence')
    if augmentation is not None:
        from .video_augment import transform_clip
        # Same parameters for both eyes in a camera and all frames; cameras use separate seeds.
        for camera in range(2):
            original=np.stack([np.concatenate([r['views'][camera]['patches'][e][...,:3] for e in range(2)],axis=1) for r in records])
            augmented,_=transform_clip(original,augmentation,seed+camera)
            width=augmented.shape[2]//2
            for index,r in enumerate(records):
                for eye in range(2):
                    part=augmented[index,:,eye*width:(eye+1)*width]
                    r['images'][camera,eye,:3]=part.transpose(2,0,1).astype(np.float32)/255.0
    return records


def make_batch(records,device='cpu'):
    return {name:torch.as_tensor(np.stack([r[key] for r in records])[None],dtype=dtype,device=device) for name,key,dtype in [('images','images',torch.float32),('iris','iris',torch.float32),('direction','direction',torch.float32),('center','center',torch.float32),('center_valid','center_valid',torch.bool)]}


def prepare_photo(adapter,index,extractor,brightness=0.0,contrast=1.0):
    sample=adapter.get(index);view=extractor(sample['image']); patches=view['patches'].astype(np.float32)
    patches[...,:3]=np.clip(patches[...,:3]*contrast+brightness,0,255)
    return {'images':patches.transpose(0,3,1,2)/255.0,'direction':sample['direction'],'sample':sample,'view':view}


def photo_batch(record,device='cpu'):
    return {'images':torch.as_tensor(record['images'][None],dtype=torch.float32,device=device),'direction':torch.as_tensor(record['direction'][None],dtype=torch.float32,device=device)}
