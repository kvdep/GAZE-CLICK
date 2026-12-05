import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gaze_pipeline.video_augment import transform_clip,available

def test_clip_is_deterministic_and_preserves_shape():
    frame=np.tile(np.arange(96,dtype=np.uint8).reshape(8,4,3),(1,1,1))
    clip=np.stack([frame,frame])
    for name in available():
        out,_=transform_clip(clip,name,31); other,_=transform_clip(clip,name,31)
        assert out.shape==clip.shape and out.dtype==clip.dtype
        np.testing.assert_array_equal(out,other)
        np.testing.assert_array_equal(out[0],out[1])

def test_real_video_augmentation_preserves_masks_and_targets():
    import pytest
    from gaze_pipeline.adapters import EVEAdapter
    from gaze_pipeline.vision import Eyes
    from gaze_pipeline.pipeline import prepare_sequence
    folder=Path(r'D:\Programs\AGENTIC\scratch\eve_inspect\sample')
    task=Path(r'D:\ПРОФ\ВУЗ\ВКР\DATA\SYNTHETIC_OWN\models\face_landmarker.task')
    if not (folder/'webcam_l.h5').exists() or not task.exists(): pytest.skip('local inputs unavailable')
    adapter=EVEAdapter(folder);eyes=Eyes(task)
    try:
        i=adapter.valid[0]; a=prepare_sequence(adapter,[i],eyes);b=prepare_sequence(adapter,[i],eyes,augmentation='gamma',seed=42)
        np.testing.assert_array_equal(a[0]['images'][:,:,3],b[0]['images'][:,:,3])
        np.testing.assert_array_equal(a[0]['direction'],b[0]['direction'])
        np.testing.assert_array_equal(a[0]['center'],b[0]['center'])
        assert not np.array_equal(a[0]['images'][:,:,:3],b[0]['images'][:,:,:3])
    finally: eyes.close()
