"""Use the authors' ST-Gaze implementation and checkpoint with a LoRA adapter."""
import importlib
import sys
from pathlib import Path

import torch
from torch import nn

from .eve_video_training import LowRankAdapter


class STGazeVideo(nn.Module):
    """Four independent camera/eye recurrent states, shared pretrained ST-Gaze."""
    def __init__(self, network):
        super().__init__()
        self.network=network

    def train(self, mode=True):
        super().train(mode)
        # Frozen batch-normalization statistics must not drift during PEFT.
        self.network.eval()
        self.network.fc_to_gaze[0].train(mode)
        return self

    def forward(self, images, head_angles=None, faces=None):
        if images.ndim!=6 or images.shape[2:]!=(4,3,128,128):
            raise ValueError('images must be B,T,4,3,128,128')
        b,t=images.shape[:2]
        if faces is None or faces.shape!=(b,t,2,3,128,128):
            raise ValueError('faces must be B,T,2,3,128,128')
        state=None
        predictions=[]
        for index in range(t):
            eye=images[:,index]
            # The authors mirror right-eye inputs and reverse predicted yaw.
            eye=torch.stack((eye[:,0],eye[:,1].flip(-1),eye[:,2],eye[:,3].flip(-1)),dim=1)
            face=faces[:,index].repeat_interleave(2,dim=1)
            inputs={'left_eye_patch':eye.reshape(b*4,3,128,128),
                    'face_patch':face.reshape(b*4,3,128,128)}
            gaze,state=self.network(inputs,'left',state,flip=False)
            gaze=gaze.reshape(b,4,2)
            signs=gaze.new_tensor([1,-1,1,-1])[None]
            gaze=torch.stack((gaze[...,0],gaze[...,1]*signs),dim=-1)
            predictions.append(gaze)
        return torch.stack(predictions,dim=1)


def load_st_gaze_with_adapter(weights, rank=8, alpha=8):
    mvp=Path(__file__).resolve().parents[1]
    repo=mvp/'third_party/st_gaze'
    if not (repo/'models/st_gaze_net.py').is_file():
        raise FileNotFoundError('ST-Gaze authors source is missing')
    existing=sys.modules.get('config')
    if existing is not None and repo not in Path(getattr(existing,'__file__','')).resolve().parents:
        raise RuntimeError('another package named config is loaded; start a fresh kernel')
    if str(repo) not in sys.path:sys.path.insert(0,str(repo))
    old_argv=sys.argv
    old_bytecode=sys.dont_write_bytecode
    try:
        # Authors' config reads argv[0] as a file when initialising.
        sys.argv=[str(repo/'training.py')]
        sys.dont_write_bytecode=True
        source=importlib.import_module('third_party.st_gaze.models.st_gaze_net')
    finally:
        sys.argv=old_argv
        sys.dont_write_bytecode=old_bytecode
    network=source.STGazeNet()
    network.load_state_dict(torch.load(Path(weights),map_location='cpu',weights_only=True),strict=True)
    for parameter in network.parameters():parameter.requires_grad_(False)
    network.fc_to_gaze[0]=LowRankAdapter(network.fc_to_gaze[0],rank,alpha)
    return STGazeVideo(network)
