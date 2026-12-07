"""Write resource-aware training events separately from tabular metrics."""
from datetime import datetime
from pathlib import Path

import psutil
import torch


def log_event(folder, source, message, filename='train.log'):
    if Path(filename).name != filename or not filename.endswith('.log'):
        raise ValueError('filename must be a plain .log filename')
    path=Path(folder)/'logs'/filename
    path.parent.mkdir(parents=True,exist_ok=True)
    ram=psutil.Process().memory_info().rss
    if torch.cuda.is_available():
        device=torch.cuda.current_device()
        vram=torch.cuda.memory_allocated(device)
        vram_peak_allocated=torch.cuda.max_memory_allocated(device)
        vram_peak_reserved=torch.cuda.max_memory_reserved(device)
        vram_total=torch.cuda.get_device_properties(device).total_memory
    else:
        vram=vram_peak_allocated=vram_peak_reserved=vram_total=0
    with path.open('a',encoding='utf-8') as f:
        f.write(
            f'[{datetime.now():%Y:%m:%d:%H:%M:%S}] [{source}] '
            f'[ram={ram} bytes] [vram={vram} bytes] '
            f'[vram_peak_allocated={vram_peak_allocated} bytes] '
            f'[vram_peak_reserved={vram_peak_reserved} bytes] '
            f'[vram_total={vram_total} bytes] {message}\n'
        )
