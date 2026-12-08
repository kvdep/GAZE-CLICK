import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import numpy as np
import albumentations as A
from gaze_pipeline.augmentation_selection import select_augmentations, augment_eye_streams, load_preset


def test_limit_and_seed_reproducibility():
    configs = [{'name':str(i), 'enabled':True, 'p':1} for i in range(8)]
    a = select_augmentations(configs, 3, 11)
    b = select_augmentations(configs, 3, 11)
    assert a == b and len(a) == 3
    assert [int(v['name']) for v in a] == sorted(int(v['name']) for v in a)


def test_probability_and_disabled():
    configs = [{'name':'never', 'enabled':True, 'p':0},
               {'name':'always', 'enabled':True, 'p':1},
               {'name':'disabled', 'enabled':False, 'p':1}]
    assert [v['name'] for v in select_augmentations(configs, 3, 42)] == ['always']
    with pytest.raises(ValueError):
        select_augmentations([{'name':'bad', 'enabled':True, 'p':1.5}], 3)


def test_temporal_image_consistency_and_preset_exclusions():
    images=np.full((3,2,8,8,3),100,np.uint8)
    cfg=[{'name':'InvertImg','params':{},'enabled':True,'p':1.0}]
    out,names=augment_eye_streams(images,cfg,1,7)
    assert names==['InvertImg'] and np.all(out==155)
    preset=load_preset(Path(__file__).resolve().parents[1]/'gaze_pipeline/augmentation_preset.json')
    enabled={c['name'] for c in preset['configs'] if c['enabled']}
    assert not enabled.intersection({'Transpose','VerticalFlip','HorizontalFlip','Rotate','Perspective',
                                     'PiecewiseAffine','ThinPlateSpline','CoarseDropout','Erasing'})


def test_reviewed_preset_and_all_transform_parameters_construct():
    preset=load_preset(Path(__file__).resolve().parents[1]/'gaze_pipeline/augmentation_preset.json')
    configs=preset['configs']
    assert preset['max_transforms']==2
    assert len(configs)==84
    assert len({c['name'] for c in configs})==84
    enabled=[c for c in configs if c['enabled']]
    assert len(enabled)==23
    assert {'PlanckianJitter','ToGray','ImageCompression','Illumination'}.issubset(
        {c['name'] for c in enabled}
    )
    assert all(0<=c['p']<=1 for c in configs)
    assert all(c['p']==0 for c in configs if not c['enabled'])
    for config in configs:
        transform=getattr(A,config['name'])(**config['params'],p=1.0)
        assert transform.p==1.0


def test_notebook_demos_match_training_preset():
    notebook_path=Path(__file__).resolve().parents[1]/'notebooks/prepare_data/aug/old/video_augmentation_lab.ipynb'
    notebook=json.loads(notebook_path.read_text(encoding='utf-8'))
    configs_cell=''.join(notebook['cells'][2]['source'])
    tree=ast.parse(configs_cell)
    assignment=next(node for node in tree.body if isinstance(node,ast.Assign)
                    and any(isinstance(target,ast.Name) and target.id=='initial_configs'
                            for target in node.targets))
    initial=ast.literal_eval(assignment.value)
    demos={}
    for cell in notebook['cells']:
        if cell.get('cell_type')!='code':
            continue
        code=''.join(cell.get('source',[]))
        try:
            statements=ast.parse(code).body
        except SyntaxError:
            continue
        values={}
        for statement in statements:
            if isinstance(statement,ast.Assign) and len(statement.targets)==1 and isinstance(statement.targets[0],ast.Name):
                key=statement.targets[0].id
                if key in {'name','params','enabled','probability'}:
                    try:
                        values[key]=ast.literal_eval(statement.value)
                    except (ValueError,TypeError):
                        pass
        if {'name','params','enabled','probability'}<=values.keys():
            demos[values['name']]={
                'params':json.loads(json.dumps(values['params'])),
                'enabled':values['enabled'],'p':values['probability'],
            }
    source_by_name={item['name']:item for item in initial}
    assert len(demos)==84
    assert set(demos)==set(source_by_name)
    for name,demo in demos.items():
        source=source_by_name[name]
        assert demo=={
            'params':json.loads(json.dumps(source['params'])),
            'enabled':source['enabled'],'p':source['p'],
        }
