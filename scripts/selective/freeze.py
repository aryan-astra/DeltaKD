"""Freeze source, data, base outputs and the predeclared decision before training."""
from items import ROOT,sha,save
from pathlib import Path
import platform
from importlib.metadata import version
import torch
import datetime

FILES=['preload.py','items.py','frozen.py','core.py','objective.py','train.py','PLAN.md','freeze.py']


def locked():
    src={name:sha(name) for name in FILES}
    data={p.name:sha(p) for p in ROOT.iterdir() if p.is_file() and p.name!='lock.json'
          and p.suffix in ('.json','.npz')}
    return dict(source=src,data=data)


if __name__=='__main__':
    assert not (ROOT/'fits').exists()
    assert all((ROOT/(split+'_'+role+'.npz')).exists() for split in
               ('train','dev','test','transfer') for role in ('student','teacher'))
    save(ROOT/'lock.json',dict(files=locked(),time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
         gpu=torch.cuda.get_device_name(),python=platform.python_version(),
         packages={x:version(x) for x in ('numpy','torch','transformers','peft','accelerate',
                   'huggingface_hub','safetensors','pyarrow','matplotlib')}))
    print(sha(ROOT/'lock.json'))
