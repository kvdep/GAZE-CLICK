"""Common geometry, in millimetres and camera-1 coordinates."""
import numpy as np
import cv2


def unit(v):
    v=np.asarray(v,dtype=np.float64); norm=np.linalg.norm(v,axis=-1,keepdims=True)
    if np.any(norm<1e-9): raise ValueError('zero length vector')
    return v/norm


def triangulate(P1,P2,xy1,xy2):
    x=cv2.triangulatePoints(np.asarray(P1,dtype=np.float64),np.asarray(P2,dtype=np.float64),np.asarray(xy1,dtype=np.float64).reshape(2,1),np.asarray(xy2,dtype=np.float64).reshape(2,1)).ravel()
    if not np.isfinite(x).all() or abs(x[3])<1e-12: raise ValueError('degenerate stereo points')
    x=x[:3]/x[3]
    if (P1@np.r_[x,1])[2]<=0 or (P2@np.r_[x,1])[2]<=0: raise ValueError('point behind camera')
    return x


def intersect_screen(origin,direction,screen_origin,screen_x_per_pixel,screen_y_per_pixel):
    """Return pixel coordinates and intersection; basis vectors are mm per screen pixel."""
    o=np.asarray(origin,float); g=unit(direction); p=np.asarray(screen_origin,float); x=np.asarray(screen_x_per_pixel,float); y=np.asarray(screen_y_per_pixel,float)
    n=np.cross(x,y); nlen=np.linalg.norm(n)
    if nlen<1e-12: raise ValueError('degenerate screen basis')
    n/=nlen; denom=np.dot(n,g)
    if abs(denom)<1e-7: raise ValueError('ray parallel to screen')
    t=np.dot(n,p-o)/denom
    if t<=0: raise ValueError('screen behind eye')
    point=o+t*g; uv=np.linalg.lstsq(np.stack([x,y],axis=1),point-p,rcond=None)[0]
    return uv,point
