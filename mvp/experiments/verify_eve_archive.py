"""Stream-check CRCs in the EVE ZIP without extracting or changing the archive."""
import argparse
import csv
from pathlib import Path
import zipfile
import zlib

from gaze_pipeline.training_logging import log_event


def verify(archive, output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    table=output/'archive_entries.csv'
    completed=set()
    if table.exists():
        with table.open(encoding='utf-8',newline='') as f:
            completed={r['name'] for r in csv.DictReader(f) if r['status']=='ok'}
    first=not table.exists()
    with zipfile.ZipFile(archive) as z, table.open('a',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['name','size_bytes','status','error'])
        if first: writer.writeheader()
        count=0
        for info in z.infolist():
            if info.is_dir() or info.filename in completed: continue
            try:
                with z.open(info) as stream:
                    while stream.read(4*1024*1024): pass
                status,error='ok',''
            except (OSError,zipfile.BadZipFile,RuntimeError,EOFError,zlib.error) as e:
                status,error='error',f'{type(e).__name__}: {e}'
            writer.writerow({'name':info.filename,'size_bytes':info.file_size,'status':status,'error':error})
            count+=1
            if count % 50==0 or status!='ok':
                f.flush()
                log_event(output,'verify_eve_archive',f'new_files={count} last_status={status}')
        f.flush()
    log_event(output,'verify_eve_archive',f'finished new_files={count}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    verify(args.archive,args.output)
