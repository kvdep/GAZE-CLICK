"""Extract only EVE stereo eye videos and annotations needed for training."""
import argparse
import csv
import os
import re
import uuid
import zipfile
from pathlib import Path

from gaze_pipeline.training_logging import log_event

FILES={'webcam_l.h5','webcam_r.h5','webcam_l_eyes.mp4','webcam_r_eyes.mp4',
       'webcam_l.timestamps.txt','webcam_r.timestamps.txt'}


def extract(archive,destination,report,files=FILES):
    root=Path(destination).resolve()
    root.mkdir(parents=True,exist_ok=True)
    report=Path(report)
    report.mkdir(parents=True,exist_ok=True)
    manifest=report/'extracted_files.csv'
    first=not manifest.exists()
    count=0
    with zipfile.ZipFile(archive) as z, manifest.open('a',encoding='utf8',newline='') as log:
        writer=csv.DictWriter(log,fieldnames=['archive_entry','destination','bytes','status'])
        if first: writer.writeheader()
        for info in z.infolist():
            parts=info.filename.split('/')
            if len(parts)!=4 or parts[0]!='eve_dataset' or not re.fullmatch(r'(train|val)\d+',parts[1]) or parts[3] not in files:
                continue
            if parts[2] in ('','.','..') or '\\' in parts[2]: raise ValueError('unsafe archive path')
            target=(root/parts[1]/parts[2]/parts[3]).resolve()
            if root not in target.parents: raise ValueError('archive entry outside destination')
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                status='exists' if target.stat().st_size==info.file_size else 'conflict'
                if status=='conflict':
                    writer.writerow({'archive_entry':info.filename,'destination':str(target),'bytes':info.file_size,'status':status})
                    log.flush()
                    raise FileExistsError(f'existing file has different size: {target}')
            else:
                temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.partial')
                with z.open(info) as src,temporary.open('xb') as dst:
                    for chunk in iter(lambda:src.read(4*1024*1024),b''):dst.write(chunk)
                if temporary.stat().st_size != info.file_size: raise ValueError('extracted size mismatch')
                if target.exists(): raise FileExistsError(f'destination appeared during extraction: {target}')
                os.replace(temporary,target)
                status='ok'
            writer.writerow({'archive_entry':info.filename,'destination':str(target),'bytes':info.file_size,'status':status})
            count+=1
            if count % 50==0:
                log.flush();log_event(report,'extract_eve_training',f'files={count}')
        log.flush()
    log_event(report,'extract_eve_training',f'finished files={count}')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',required=True)
    p.add_argument('--destination',required=True)
    p.add_argument('--report',required=True)
    p.add_argument('--face-only',action='store_true')
    a=p.parse_args()
    extract(a.archive,a.destination,a.report,{'webcam_l_face.mp4','webcam_r_face.mp4'} if a.face_only else FILES)
