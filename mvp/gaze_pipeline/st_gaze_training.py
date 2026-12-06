"""Use the authors' ST-Gaze implementation and checkpoint with a LoRA adapter."""
import importlib
import os
import sys
from pathlib import Path

import torch
from torch import nn

from .eve_video_training import LowRankAdapter


class STGazeVideo(nn.Module):
    """Four independent camera/eye recurrent states, shared pretrained ST-Gaze."""
    def __init__(self, network, peft=False):
        super().__init__()
        self.network=network
        self.peft=bool(peft)

    def train(self, mode=True):
        super().train(mode)
        if self.peft:
            # Keep frozen author batch-normalization statistics fixed during PEFT.
            self.network.eval()
            self.network.fc_to_gaze[0].train(mode)
        else:
            self.network.train(mode)
        return self

    def forward(self, images, head_angles=None, faces=None):
        if images.ndim!=6 or images.shape[3:]!=(3,128,128) or images.shape[2]<2 or images.shape[2]%2:
            raise ValueError('images must be B,T,S,3,128,128 with even S >= 2')
        b,t=images.shape[:2]
        views=images.shape[2]//2
        if faces is None or faces.shape!=(b,t,views,3,128,128):
            raise ValueError('faces must be B,T,S/2,3,128,128')
        state=None
        predictions=[]
        for index in range(t):
            eye=images[:,index].reshape(b,views,2,3,128,128).clone()
            # The authors mirror right-eye inputs and reverse predicted yaw.
            eye[:,:,1]=eye[:,:,1].flip(-1)
            eye=eye.reshape(b,views*2,3,128,128)
            face=faces[:,index].repeat_interleave(2,dim=1)
            inputs={'left_eye_patch':eye.reshape(b*views*2,3,128,128),
                    'face_patch':face.reshape(b*views*2,3,128,128)}
            gaze,state=self.network(inputs,'left',state,flip=False)
            gaze=gaze.reshape(b,views*2,2)
            signs=gaze.new_tensor([1,-1]*views)[None]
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
    return STGazeVideo(network,peft=True)


def load_st_gaze_author_checkpoint(weights):
    """Load the complete author ST-Gaze checkpoint for inference without a fresh adapter."""
    mvp=Path(__file__).resolve().parents[1]
    repo=mvp/'third_party/st_gaze'
    if not (repo/'models/st_gaze_net.py').is_file():
        raise FileNotFoundError('ST-Gaze authors source is missing')
    existing=sys.modules.get('config')
    if existing is not None and repo not in Path(getattr(existing,'__file__','')).resolve().parents:
        raise RuntimeError('another package named config is loaded; start a fresh kernel')
    if str(repo) not in sys.path:
        sys.path.insert(0,str(repo))
    old_argv=sys.argv
    old_bytecode=sys.dont_write_bytecode
    try:
        sys.argv=[str(repo/'training.py')]
        sys.dont_write_bytecode=True
        source=importlib.import_module('third_party.st_gaze.models.st_gaze_net')
    finally:
        sys.argv=old_argv
        sys.dont_write_bytecode=old_bytecode
    network=source.STGazeNet()
    network.load_state_dict(torch.load(Path(weights),map_location='cpu',weights_only=True),strict=True)
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return STGazeVideo(network,peft=False)


def build_st_gaze_tier(tier, weights=None, rank=8, alpha=8):
    """Build native ST-Gaze Tier 0/1 or load author weights for Tier 2."""
    if tier not in (0,1,2):
        raise ValueError('ST-Gaze tier must be 0, 1, or 2')
    mvp=Path(__file__).resolve().parents[1]
    repo=mvp/'third_party/st_gaze'
    if not (repo/'models/st_gaze_net.py').is_file():
        raise FileNotFoundError('ST-Gaze authors source is missing')
    os.environ['TORCH_HOME']=str(mvp/'models/torch_cache')
    existing=sys.modules.get('config')
    if existing is not None and repo not in Path(getattr(existing,'__file__','')).resolve().parents:
        raise RuntimeError('another package named config is loaded; start a fresh kernel')
    if str(repo) not in sys.path:sys.path.insert(0,str(repo))
    old_argv=sys.argv
    old_bytecode=sys.dont_write_bytecode
    try:
        sys.argv=[str(repo/'training.py')]
        sys.dont_write_bytecode=True
        source=importlib.import_module('third_party.st_gaze.models.st_gaze_net')
    finally:
        sys.argv=old_argv
        sys.dont_write_bytecode=old_bytecode

    if tier==0:
        network=source.STGazeNet(model_name='efficientnet_b3')
        return STGazeVideo(network,peft=False)
    if tier==1:
        network=source.STGazeNet(model_name='resnet18')
        return STGazeVideo(network,peft=False)
    if weights is None or not Path(weights).is_file():
        raise FileNotFoundError('Tier 2 requires the verified author ST-Gaze checkpoint')
    network=source.STGazeNet()
    network.load_state_dict(torch.load(Path(weights),map_location='cpu',weights_only=True),strict=True)
    for parameter in network.parameters():parameter.requires_grad_(False)
    network.fc_to_gaze[0]=LowRankAdapter(network.fc_to_gaze[0],rank,alpha)
    return STGazeVideo(network,peft=True)
