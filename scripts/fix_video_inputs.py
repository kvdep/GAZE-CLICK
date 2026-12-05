# -*- coding: utf-8 -*-
import re

script_path = 'scripts/export_leaderboard.py'
with open(script_path, 'r', encoding='utf-8') as f:
    text = f.read()

video_map = {
    'EyeTAG (Kinematic Prior + CCAF)': 'видео (7 кадров)',
    'STAGE (SAM Attention + Gaussian Proc)': 'видео (7 кадров)',
    'MCGaze (Spatial-Temporal R-50)': 'видео (7 кадров)',
    'CrossGaze (Multimodal Attention)': 'видео (7 кадров)',
    'EMC-Gaze (EGNN Landmark Graph)': 'видео (16 кадров)',
    'IVGaze (In-Vehicle Transformer)': 'видео (16 кадров)',
    'GazeShift (VR Domain Adaptation)': 'видео (16 кадров)',
    'GLC (SlowFast + Transformer)': 'видео (16 кадров)',
    'GazeCLR (Self-Supervised Contrastive)': 'видео (16 кадров)',
    'OpenFace 3.0 (Multitask ViT)': 'видео (16 кадров)',
}

for name, inp in video_map.items():
    # Only replace if not already having "input":
    pattern = re.compile(rf'("name":\s*"{re.escape(name)}",)(?!\s*"input":)')
    subst = rf'\1\n        "input": "{inp}",'
    text = pattern.sub(subst, text)

with open(script_path, 'w', encoding='utf-8') as f:
    f.write(text)

print('Updated video_map in export_leaderboard.py')
