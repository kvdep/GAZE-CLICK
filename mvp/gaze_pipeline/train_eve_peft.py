"""Shared training routine for the EVE notebook and command line."""
import argparse
import csv
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .eve_video_training import make_eve_dataset, gaze_loss, load_pretrained_with_adapter, pitchyaw_to_vector
from .augmentation_selection import load_preset
from .training_logging import log_event


def train_epoch(model, loader, optimizer, device, epoch, output_csv, max_batches=None):
    model.train()
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not output_csv.exists()
    count = 0
    with output_csv.open('a', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','batch','loss','valid_labels','augmentation_seeds','augmentation_names','recordings'])
        if new_file: writer.writeheader()
        for index,batch in enumerate(loader):
            if max_batches is not None and index >= max_batches: break
            images=batch['images'].to(device)
            head=batch['head_angles'].to(device)
            targets=batch['targets'].to(device)
            valid=batch['valid'].to(device)
            optimizer.zero_grad(set_to_none=True)
            faces=batch['faces'].to(device) if 'faces' in batch else None
            prediction=model(images,head,faces) if faces is not None else model(images,head)
            if not torch.isfinite(prediction).all(): raise ValueError('non-finite prediction')
            loss=gaze_loss(prediction,targets,valid)
            if not torch.isfinite(loss): raise ValueError('non-finite loss')
            loss.backward()
            optimizer.step()
            writer.writerow({'epoch':epoch,'batch':index,'loss':loss.detach().item(),
                             'valid_labels':int((valid & torch.isfinite(targets).all(-1)).sum().item()),
                             'augmentation_seeds':batch['augmentation_seed'].tolist(),
                             'augmentation_names':list(batch['augmentation_names']),'recordings':list(batch['recording'])})
            f.flush()
            log_event(output_csv.parent,'train_eve_peft',f'epoch={epoch} batch={index} loss={loss.detach().item()}')
            count += 1
    return count


@torch.no_grad()
def evaluate(model, loader, device, output_csv, max_batches=None):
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
            faces=batch['faces'].to(device) if 'faces' in batch else None
            prediction=model(images,head,faces) if faces is not None else model(images,head)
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
