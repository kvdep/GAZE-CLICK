"""Temporally consistent photometric transformations for RGB clips.

One transform is sampled per clip. Geometry and targets remain unchanged.
"""
import albumentations as A
import numpy as np


def available():
    return {
        'brightness_contrast': lambda: A.RandomBrightnessContrast(brightness_limit=(-.2,.2),contrast_limit=(-.2,.2),p=1),
        'gamma': lambda: A.RandomGamma(gamma_limit=(70,130),p=1),
        'gaussian_blur': lambda: A.GaussianBlur(blur_limit=(3,7),sigma_limit=(.5,2.0),p=1),
        'motion_blur': lambda: A.MotionBlur(blur_limit=(3,7),p=1),
        'compression': lambda: A.ImageCompression(compression_type='jpeg',quality_range=(35,75),p=1),
        'color': lambda: A.HueSaturationValue(hue_shift_limit=(-8,8),sat_shift_limit=(-20,20),val_shift_limit=(-10,10),p=1),
        'sensor_noise': lambda: A.GaussNoise(std_range=(.01,.05),mean_range=(0,0),per_channel=True,p=1),
    }


def transform_clip(frames, name, seed):
    frames=np.asarray(frames)
    if frames.ndim!=4 or frames.shape[-1]!=3 or frames.dtype!=np.uint8: raise ValueError('expected uint8 RGB clip T,H,W,3')
    if name not in available(): raise ValueError(f'unknown transform {name}')
    transform=available()[name]()
    pipeline=A.Compose([transform],seed=int(seed),save_applied_params=True)
    result=pipeline(images=frames)
    return result['images'],result['applied_transforms']
