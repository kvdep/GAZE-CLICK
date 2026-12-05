"""Fit per-eye rotations from independent calibration targets."""
import numpy as np
from .geometry import unit


def fit_rotation(predicted, desired):
    a=unit(predicted);b=unit(desired)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3: raise ValueError('need at least three paired 3D directions')
    if np.linalg.matrix_rank(a)<2: raise ValueError('calibration directions must vary')
    U,_,Vt=np.linalg.svd(b.T@a); D=np.eye(3);D[-1,-1]=np.linalg.det(U@Vt)
    return U@D@Vt


def calibrate(predictions,centers,targets):
    predictions=np.asarray(predictions); centers=np.asarray(centers);targets=np.asarray(targets)
    if predictions.shape!=centers.shape or targets.shape!=centers.shape or centers.shape[1:]!=(2,3): raise ValueError('expected N,2,3 arrays')
    return np.stack([fit_rotation(predictions[:,eye],targets[:,eye]-centers[:,eye]) for eye in range(2)])
