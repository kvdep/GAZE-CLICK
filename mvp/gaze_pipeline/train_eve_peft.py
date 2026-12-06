"""Shared training routine for the EVE notebook and command line."""
import argparse
import csv
import itertools
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .eve_video_training import make_eve_dataset, gaze_loss, load_pretrained_with_adapter, pitchyaw_to_vector
from .augmentation_selection import load_preset
from .training_logging import log_event


def train_epoch(model, loader, optimizer, device, epoch, output_csv, max_batches=None, accumulation_steps=1):
    if accumulation_steps < 1:
        raise ValueError('accumulation_steps must be positive')
    model.train()
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not output_csv.exists()
    count = 0
    with output_csv.open('a', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','batch','source','loss','valid_labels','micro_batches','augmentation_seeds','augmentation_names','recordings'])
        if new_file: writer.writeheader()
        iterator=iter(loader)
        index=0
        while max_batches is None or index<max_batches:
            group=list(itertools.islice(iterator,accumulation_steps))
            if not group:
                break
            batch=group[0]
            valid_counts=[]
            for item in group:
                target=item['targets']
                mask=item['valid'].bool() & torch.isfinite(target).all(dim=-1)
                valid_counts.append(int(mask.sum().item()))
            total_valid=sum(valid_counts)
            if total_valid==0:
                raise ValueError('gradient-accumulation group has no valid gaze labels')
            optimizer.zero_grad(set_to_none=True)
            weighted_loss=0.0
            for item,valid_count in zip(group,valid_counts):
                if valid_count==0:
                    continue
                images=item['images'].to(device)
                head=item['head_angles'].to(device)
                targets=item['targets'].to(device)
                valid=item['valid'].to(device)
                faces=item['faces'].to(device) if 'faces' in item else None
                prediction=model(images,head,faces) if faces is not None else model(images,head)
                if not torch.isfinite(prediction).all(): raise ValueError('non-finite prediction')
                loss=gaze_loss(prediction,targets,valid)
                if not torch.isfinite(loss): raise ValueError('non-finite loss')
                (loss*(valid_count/total_valid)).backward()
                weighted_loss+=float(loss.detach().item())*(valid_count/total_valid)
            optimizer.step()
            writer.writerow({'epoch':epoch,'batch':index,'source':batch.get('source','EVE'),
                             'loss':weighted_loss,'valid_labels':total_valid,'micro_batches':len(group),
                             'augmentation_seeds':batch.get('augmentation_seed',[]),
                             'augmentation_names':batch.get('augmentation_names',[]),
                             'recordings':batch.get('recording',[])})
            f.flush()
            log_event(output_csv.parent,'train_eve_peft',f'epoch={epoch} batch={index} loss={weighted_loss} valid_labels={total_valid} micro_batches={len(group)}')
            count += 1
            index+=1
    return count


def build_source_schedule(source_mix, steps, seed=42):
    """Return a deterministic shuffled source schedule and exact integer quotas."""
    if not source_mix:
        raise ValueError('source_mix must be non-empty')
    if steps < 1:
        raise ValueError('steps must be positive')
    source_names=list(source_mix)
    weights=torch.tensor([float(source_mix[name]) for name in source_names],dtype=torch.float64)
    if not torch.isfinite(weights).all() or (weights<=0).any():
        raise ValueError('source_mix weights must be finite and positive')
    weights=weights/weights.sum()
    raw=weights*steps
    quotas=torch.floor(raw).to(torch.int64)
    remainder=steps-int(quotas.sum())
    if remainder:
        priority=torch.argsort(raw-quotas.to(torch.float64),descending=True)
        quotas[priority[:remainder]]+=1
    schedule=[name for name,quota in zip(source_names,quotas.tolist()) for _ in range(quota)]
    np.random.default_rng(seed).shuffle(schedule)
    return schedule,{name:schedule.count(name) for name in source_names}


def train_mixed_epoch(model, loaders, optimizer, device, epoch, output_csv,
                      source_mix, steps, accumulation_steps=1, seed=42, use_faces=False,
                      start_update_index=0, global_step_start=0, checkpoint_callback=None):
    """Train one optimizer epoch from separate source loaders with exact source quotas."""
    if not loaders or set(loaders) != set(source_mix):
        raise ValueError('loaders and source_mix must contain the same non-empty source names')
    if accumulation_steps < 1:
        raise ValueError('accumulation_steps must be positive')
    schedule,source_updates=build_source_schedule(source_mix,steps,seed+epoch)
    if not 0 <= start_update_index <= len(schedule):
        raise ValueError('start_update_index is outside the source schedule')
    if start_update_index == 0:
        for loader in loaders.values():
            if hasattr(loader.sampler,'set_epoch'):
                loader.sampler.set_epoch(epoch)
    iterators={name:iter(loader) for name,loader in loaders.items()}

    model.train()
    output_csv=Path(output_csv)
    output_csv.parent.mkdir(parents=True,exist_ok=True)
    new_file=not output_csv.exists()
    count=0
    global_step=int(global_step_start)
    with output_csv.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','batch','source','loss','valid_labels','micro_batches','augmentation_seeds','augmentation_names','recordings'])
        if new_file: writer.writeheader()
        for update_index in range(start_update_index,len(schedule)):
            source=schedule[update_index]
            group=[]
            for _ in range(accumulation_steps):
                try:
                    batch=next(iterators[source])
                except StopIteration:
                    iterators[source]=iter(loaders[source])
                    try:
                        batch=next(iterators[source])
                    except StopIteration as exc:
                        raise ValueError(f'{source} loader is empty') from exc
                group.append(batch)
            valid_counts=[]
            for batch in group:
                target=batch['targets']
                valid=batch['valid'].bool() & torch.isfinite(target).all(dim=-1)
                valid_counts.append(int(valid.sum().item()))
            total_valid=sum(valid_counts)
            if total_valid==0:
                raise ValueError(f'{source} accumulation group has no valid gaze labels')

            optimizer.zero_grad(set_to_none=True)
            weighted_loss=0.0
            for batch,valid_count in zip(group,valid_counts):
                if valid_count==0:
                    continue
                images=batch['images'].to(device)
                head=batch['head_angles'].to(device)
                targets=batch['targets'].to(device)
                valid=batch['valid'].to(device)
                faces=batch['faces'].to(device) if use_faces else None
                if use_faces and faces is None:
                    raise ValueError(f'{source} batch lacks face crops required by this model')
                prediction=model(images,head,faces) if use_faces else model(images,head)
                if not torch.isfinite(prediction).all():
                    raise ValueError(f'{source} model output contains non-finite values')
                loss=gaze_loss(prediction,targets,valid)
                if not torch.isfinite(loss):
                    raise ValueError(f'{source} loss contains non-finite values')
                fraction=valid_count/total_valid
                (loss*fraction).backward()
                weighted_loss+=float(loss.detach().item())*fraction
            optimizer.step()
            writer.writerow({
                'epoch':epoch,'batch':update_index,'source':source,'loss':weighted_loss,
                'valid_labels':total_valid,'micro_batches':len(group),
                'augmentation_seeds':repr([batch.get('augmentation_seed') for batch in group]),
                'augmentation_names':repr([batch.get('augmentation_names') for batch in group]),
                'recordings':repr([batch.get('recording') for batch in group]),
            })
            f.flush()
            log_event(output_csv.parent,'train_multisource',
                      f'epoch={epoch} batch={update_index} source={source} loss={weighted_loss} valid_labels={total_valid} micro_batches={len(group)}')
            face_miss_recordings=[]
            for batch in group:
                face_flags=batch.get('face_detection_valid')
                if face_flags is None:
                    continue
                flags=torch.as_tensor(face_flags).bool().reshape(-1).tolist()
                recordings=batch.get('recording')
                if isinstance(recordings,str):
                    recordings=[recordings]
                face_miss_recordings.extend(
                    str(recording) for recording, detected in zip(recordings,flags) if not detected
                )
            if face_miss_recordings:
                log_event(output_csv.parent,'train_multisource',
                          f'epoch={epoch} batch={update_index} MediaPipe_face_miss_recordings={face_miss_recordings!r}')
            count+=1
            global_step+=1
            if checkpoint_callback is not None:
                os.fsync(f.fileno())
                checkpoint_callback({
                    'epoch':epoch,
                    'next_update_index':update_index+1,
                    'global_step':global_step,
                    'last_source':source,
                    'last_loss':weighted_loss,
                    'metrics_offset':f.tell(),
                })
    return {'optimizer_steps':count,'source_updates':source_updates}


@torch.no_grad()
def evaluate(model, loader, device, output_csv, max_batches=None, use_faces=False):
    """Record each valid prediction and its angular error on held-out participants."""
    model.eval()
    output_csv=Path(output_csv)
    output_csv.parent.mkdir(parents=True,exist_ok=True)
    if output_csv.exists(): raise FileExistsError(output_csv)
    count=0
    with output_csv.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['recording','frame_left','frame_right','timestamp_left','timestamp_right',
                                           'stream','target_pitch','target_yaw','prediction_pitch','prediction_yaw','error_deg'])
        writer.writeheader()
        for batch_index,batch in enumerate(loader):
            if max_batches is not None and batch_index>=max_batches:break
            images=batch['images'].to(device)
            head=batch['head_angles'].to(device)
            targets=batch['targets'].to(device)
            faces=batch['faces'].to(device) if use_faces else None
            if use_faces and faces is None:
                raise ValueError('validation batch lacks face crops required by this model')
            prediction=model(images,head,faces) if use_faces else model(images,head)
            valid=batch['valid'].to(device) & torch.isfinite(targets).all(dim=-1)
            pv=pitchyaw_to_vector(prediction)
            tv=pitchyaw_to_vector(targets)
            errors=torch.acos((pv*tv).sum(dim=-1).clamp(-1,1))*(180/math.pi)
            for b,t,s in valid.nonzero(as_tuple=False).tolist():
                writer.writerow({'recording':batch['recording'][b],
                                 'frame_left':batch['frame_pairs'][b,t,0].item(),'frame_right':batch['frame_pairs'][b,t,1].item(),
                                 'timestamp_left':batch['timestamps'][b,t,0].item(),'timestamp_right':batch['timestamps'][b,t,1].item(),
                                 'stream':s,'target_pitch':targets[b,t,s,0].item(),'target_yaw':targets[b,t,s,1].item(),
                                 'prediction_pitch':prediction[b,t,s,0].item(),'prediction_yaw':prediction[b,t,s,1].item(),
                                 'error_deg':errors[b,t,s].item()})
                count+=1
        f.flush()
    log_event(output_csv.parent,'evaluate_eve_peft',f'valid_predictions={count}')
    return count


def restore_checkpoint(model, optimizer, path, architecture, rank):
    checkpoint=torch.load(Path(path),map_location='cpu',weights_only=True)
    if checkpoint.get('architecture')!=architecture or checkpoint.get('rank')!=rank:
        raise ValueError('checkpoint architecture or adapter rank does not match current model')
    model.load_state_dict(checkpoint['model'],strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    return checkpoint


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',required=True)
    parser.add_argument('--weights',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--length',type=int,default=4)
    parser.add_argument('--stride',type=int,default=4)
    parser.add_argument('--max-gap-periods',type=float,default=2.5)
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--max-batches',type=int,default=None)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--rank',type=int,default=8)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--model',choices=('eyenet','stgaze'),default='eyenet')
    parser.add_argument('--augmentation-preset',default=str(Path(__file__).with_name('augmentation_preset.json')))
    parser.add_argument('--no-augmentations',action='store_true')
    parser.add_argument('--validate',action='store_true')
    parser.add_argument('--validation-max-batches',type=int,default=None)
    parser.add_argument('--resume',default=None)
    args=parser.parse_args()
    if args.epochs<1: raise ValueError('epochs must be positive')
    if args.validate and (Path(args.folder)/'webcam_l.h5').exists():
        raise ValueError('validation requires the dataset root containing separate train and val subjects')
    torch.manual_seed(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    preset=None if args.no_augmentations else load_preset(args.augmentation_preset)
    dataset=make_eve_dataset(args.folder,split='train',length=args.length,stride=args.stride,
                        augmentation_configs=None if preset is None else preset['configs'],
                        max_augmentations=0 if preset is None else preset['max_transforms'],
                        include_faces=args.model=='stgaze',seed=args.seed,max_gap_periods=args.max_gap_periods)
    val=make_eve_dataset(args.folder,split='val',length=args.length,stride=args.stride,
                         include_faces=args.model=='stgaze',max_gap_periods=args.max_gap_periods) if args.validate else None
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(args.seed))
    if args.model=='stgaze':
        from .st_gaze_training import load_st_gaze_with_adapter
        model=load_st_gaze_with_adapter(args.weights,rank=args.rank).to(device)
    else:
        model=load_pretrained_with_adapter(args.weights,rank=args.rank).to(device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    if args.resume is not None:
        restore_checkpoint(model,optimizer,args.resume,args.model,args.rank)
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'refusing to overwrite an existing run directory: {out}')
    out.mkdir(parents=True,exist_ok=True)
    if hasattr(dataset,'index_report'):
        with (out/'train_index.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['recording','status','windows','reason']);writer.writeheader();writer.writerows(dataset.index_report)
    if preset is not None:
        import json
        (out/'augmentation_preset.json').write_text(json.dumps(preset,ensure_ascii=False,indent=2),encoding='utf-8')
    metrics=out/'train_steps.csv'
    if metrics.exists(): raise FileExistsError(f'refusing to append to existing run: {metrics}')
    for epoch in range(args.epochs):
        train_epoch(model,loader,optimizer,device,epoch,metrics,args.max_batches)
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                'rank':args.rank,'base_weights':str(Path(args.weights).resolve()),
                'dataset_folder':str(Path(args.folder).resolve()),'epochs':args.epochs,'architecture':args.model,
                'seed':args.seed},out/'checkpoint.pt')
    if args.validate:
        evaluate(model,DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0),device,
                 out/'validation_predictions.csv',args.validation_max_batches)
    print('training results:',out)


if __name__=='__main__':
    main()
