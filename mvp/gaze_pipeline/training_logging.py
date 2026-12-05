"""Write resource-aware training events separately from tabular metrics."""
from datetime import datetime
from pathlib import Path

import psutil
import torch


def log_event(folder, source, message):
    path=Path(folder)/'logs'/'train.log'
    path.parent.mkdir(parents=True,exist_ok=True)
    ram=psutil.Process().memory_info().rss
    vram=torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    with path.open('a',encoding='utf-8') as f:
        f.write(f'[{datetime.now():%Y:%m:%d:%H:%M:%S}] [{source}] [ram={ram} bytes] [vram={vram} bytes] {message}\n')
