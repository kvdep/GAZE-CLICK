"""Auditable EVE stereo geometry; reference origins are not verified eyeball centers."""
from pathlib import Path
import cv2
import h5py
import numpy as np
import pandas as pd


def pair_nearest(a, b):
    """Pair each left timestamp with the nearest right timestamp; duplicates remain visible."""
    a, b = np.asarray(a), np.asarray(b)
    if not len(a) or not len(b) or np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0):
        raise ValueError("timestamps must be nonempty and strictly increasing")
    j = np.minimum(np.searchsorted(b, a), len(b) - 1)
    prev = np.maximum(j - 1, 0)
    return np.where(np.abs(b[prev] - a) <= np.abs(b[j] - a), prev, j)


def project(P, xyz):
    p = P @ np.r_[xyz, 1.0]
    if p[2] <= 0 or not np.isfinite(p).all():
        raise ValueError("point is behind camera or invalid")
    return p[:2] / p[2]


def triangulate(P1, P2, uv1, uv2):
    X = cv2.triangulatePoints(P1, P2, np.asarray(uv1, dtype=np.float64).reshape(2, 1), np.asarray(uv2, dtype=np.float64).reshape(2, 1)).ravel()
    if not np.isfinite(X).all() or abs(X[3]) < 1e-12:
        raise ValueError("invalid triangulation")
    return X[:3] / X[3]


def load_camera(folder, name):
    with h5py.File(Path(folder) / f"{name}.h5", "r") as f:
        values = {k: (f[k]['data'][:], f[k]['validity'][:].astype(bool)) for k in ['facial_landmarks','left_o','right_o','left_PoG_tobii','right_PoG_tobii']}
        K, T = f['camera_matrix'][()].astype(float), f['camera_transformation'][()].astype(float)
    return {'K': K, 'T': T, 'P': K @ T[:3], 'values': values,
            'time': np.loadtxt(Path(folder) / f'{name}.timestamps.txt').astype(np.int64)}


def analyze(folder, output):
    l, r = (load_camera(folder, 'webcam_' + c) for c in ('l', 'r'))
    pairs = pair_nearest(l['time'], r['time'])
    rows = []
    for i, j in enumerate(pairs):
        row = {'left_frame': i, 'right_frame': int(j), 'timestamp_left_raw': l['time'][i], 'timestamp_right_raw': r['time'][j], 'timestamp_delta_raw': r['time'][j] - l['time'][i]}
        for eye, indices in [('left', [42, 45]), ('right', [36, 39])]:
            origin_l, valid_l = l['values'][eye + '_o']; origin_r, valid_r = r['values'][eye + '_o']
            lm_l, vl_l = l['values']['facial_landmarks']; lm_r, vl_r = r['values']['facial_landmarks']
            pog_l, pl = l['values'][eye + '_PoG_tobii']; pog_r, pr = r['values'][eye + '_PoG_tobii']
            row[eye+'_pog_valid'] = bool(pl[i] and pr[j])
            if row[eye+'_pog_valid']:
                row[eye+'_pog_delta_px'] = float(np.linalg.norm(pog_l[i] - pog_r[j]))
            if not (valid_l[i] and valid_r[j] and vl_l[i] and vl_r[j]): continue
            # EVE defines T as screen-to-camera. Invert to compare in the same screen space.
            Xl = (np.linalg.inv(l['T']) @ np.r_[origin_l[i], 1])[:3]
            Xr = (np.linalg.inv(r['T']) @ np.r_[origin_r[j], 1])[:3]
            uv_l, uv_r = project(l['P'], Xl), project(r['P'], Xr)
            X_oracle = triangulate(l['P'], r['P'], uv_l, uv_r)
            proxy_l, proxy_r = lm_l[i, indices].mean(axis=0), lm_r[j, indices].mean(axis=0)
            X_proxy = triangulate(l['P'], r['P'], proxy_l, proxy_r)
            row.update({eye+'_origin_disagreement_mm': float(np.linalg.norm(Xl-Xr)),
                        eye+'_oracle_to_left_origin_mm': float(np.linalg.norm(X_oracle-Xl)),
                        eye+'_eyecorner_proxy_to_left_origin_mm': float(np.linalg.norm(X_proxy-Xl)),
                        eye+'_proxy_reproj_left_px': float(np.linalg.norm(project(l['P'], X_proxy)-proxy_l)),
                        eye+'_proxy_reproj_right_px': float(np.linalg.norm(project(r['P'], X_proxy)-proxy_r)),
                        eye+'_proxy_x_mm': X_proxy[0], eye+'_proxy_y_mm': X_proxy[1], eye+'_proxy_z_mm': X_proxy[2]})
        rows.append(row)
    df = pd.DataFrame(rows); Path(output).parent.mkdir(parents=True, exist_ok=True); df.to_csv(output, index=False)
    return df


def scan_gaze_lags(folder, output, max_lag=10):
    """Cross-camera Tobii labels: candidate integer lags, not exposure ground truth."""
    l, r = (load_camera(folder, 'webcam_' + c) for c in ('l', 'r'))
    left, vl = l['values']['left_PoG_tobii']; right, vr = r['values']['left_PoG_tobii']
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        i = np.arange(max(0, -lag), min(len(left), len(right)-lag)); j = i + lag
        mask = vl[i] & vr[j] & np.isfinite(left[i]).all(axis=1) & np.isfinite(right[j]).all(axis=1)
        a, b = left[i[mask]], right[j[mask]]
        dist = np.linalg.norm(a-b, axis=1)
        row = {'lag_frames_right_minus_left': lag, 'valid_pairs': len(a),
               'median_distance_px': float(np.median(dist)) if len(a) else np.nan,
               'mean_distance_px': float(np.mean(dist)) if len(a) else np.nan}
        for axis, name in enumerate(('x', 'y')):
            row['pearson_'+name] = float(np.corrcoef(a[:,axis],b[:,axis])[0,1]) if len(a)>2 and np.std(a[:,axis])>0 and np.std(b[:,axis])>0 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows); Path(output).parent.mkdir(parents=True, exist_ok=True); df.to_csv(output,index=False)
    return df
