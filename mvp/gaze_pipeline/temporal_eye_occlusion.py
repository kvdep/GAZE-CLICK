"""Occlude selected eye crops on a subset of actual video frames."""
import numpy as np
import pandas as pd


def occlude_eye_frames(images, frame_count, box_fraction, seed, mode='single_view_eye'):
    """uint8 T,V,E,H,W,3 -> same shape plus one row per frame/view/eye.

    Timestamps and target arrays are deliberately not modified by this image operation.
    """
    images=np.asarray(images)
    if images.ndim!=6 or images.shape[1:3]!=(2,2) or images.shape[-1]!=3 or images.dtype!=np.uint8: raise ValueError('expected uint8 T,2,2,H,W,3')
    T,V,E,H,W,_=images.shape
    if not 0<=frame_count<T: raise ValueError('frame_count must be less than T')
    if not 0<box_fraction<=1: raise ValueError('box_fraction must be in (0,1]')
    if mode not in ('single_view_eye','same_eye_both_views'): raise ValueError('unknown mode')
    rng=np.random.default_rng(seed); chosen=set(rng.choice(T,frame_count,replace=False).tolist());out=images.copy(); rows=[]
    for t in range(T):
        target_eye=int(rng.integers(E)) if t in chosen else -1;target_view=int(rng.integers(V)) if t in chosen else -1
        for v in range(V):
            for e in range(E):
                active=t in chosen and e==target_eye and (mode=='same_eye_both_views' or v==target_view)
                x=y=w=h=0
                if active:
                    w=max(1,min(W,int(round(W*box_fraction))));h=max(1,min(H,int(round(H*box_fraction))))
                    x=int(rng.integers(0,W-w+1));y=int(rng.integers(0,H-h+1));out[t,v,e,y:y+h,x:x+w,:]=0
                rows.append({'frame':t,'camera':v,'eye':e,'occluded':active,'x_px':x,'y_px':y,'width_px':w,'height_px':h})
    return out,pd.DataFrame(rows)
