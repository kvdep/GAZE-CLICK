"""Sample a bounded set of image-only augmentations for a video clip."""
import json
from pathlib import Path
import numpy as np
import albumentations as A


def select_augmentations(configs, max_count, seed=None):
    if not isinstance(max_count, int) or max_count < 0:
        raise ValueError('max_count must be a nonnegative integer')
    rng = np.random.default_rng(seed)
    candidates = []
    for config in configs:
        probability = float(config['p'])
        if not 0 <= probability <= 1:
            raise ValueError(f"invalid probability for {config['name']}")
        if config['enabled'] and rng.random() < probability:
            candidates.append(config)
    if len(candidates) > max_count:
        indices = sorted(rng.choice(len(candidates), size=max_count, replace=False))
        candidates = [candidates[i] for i in indices]
    return candidates


def augment_eye_streams(frames, configs, max_count, seed):
    """Input/output uint8 T,streams,H,W,3; one sampled set and per-stream parameters."""
    frames=np.asarray(frames)
    if frames.ndim!=5 or frames.shape[-1]!=3 or frames.dtype!=np.uint8:
        raise ValueError('expected uint8 T,streams,H,W,3')
    selected=select_augmentations(configs,max_count,seed)
    out=frames.copy()
    for stream in range(frames.shape[1]):
        if not selected: break
        ops=[getattr(A,c['name'])(**c['params'],p=1) for c in selected]
        pipeline=A.Compose(ops,seed=int((int(seed)+stream+1) % 2**32))
        transformed=np.asarray(pipeline(images=frames[:,stream])['images'])
        if transformed.shape != frames[:,stream].shape:
            raise ValueError('augmentation changed the input shape')
        out[:,stream]=transformed
    return out,[c['name'] for c in selected]


def save_preset(path, configs, max_count):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'max_transforms':max_count,'configs':list(configs)},ensure_ascii=False,indent=2),encoding='utf-8')


def load_preset(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data.get('configs'),list) or not isinstance(data.get('max_transforms'),int):
        raise ValueError('invalid augmentation preset')
    return data
