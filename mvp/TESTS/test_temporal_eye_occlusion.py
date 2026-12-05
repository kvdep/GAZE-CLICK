import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gaze_pipeline.temporal_eye_occlusion import occlude_eye_frames

def test_occlusion_affects_subset_and_is_reproducible():
 x=np.full((8,2,2,16,16,3),255,np.uint8)
 y,rows=occlude_eye_frames(x,3,.5,7);z,rows2=occlude_eye_frames(x,3,.5,7)
 np.testing.assert_array_equal(y,z);assert rows.equals(rows2)
 assert rows[rows.occluded].frame.nunique()==3
 assert rows.groupby('frame').occluded.any().sum()==3
 assert rows.occluded.sum()==3
 assert np.array_equal(x,np.full_like(x,255))

def test_no_full_sequence_erasure():
 with pytest.raises(ValueError):occlude_eye_frames(np.zeros((4,2,2,8,8,3),np.uint8),4,.5,0)

def test_same_eye_is_selected_in_both_views():
 x=np.full((8,2,2,16,16,3),255,np.uint8)
 y,rows=occlude_eye_frames(x,3,.5,7,mode='same_eye_both_views')
 selected=rows[rows.occluded]
 assert len(selected)==6
 for _, group in selected.groupby('frame'):
  assert set(group.camera)=={0,1}
  assert group.eye.nunique()==1
  for row in group.itertuples():
   assert np.all(y[row.frame,row.camera,row.eye,row.y_px:row.y_px+row.height_px,row.x_px:row.x_px+row.width_px] == 0)
