"""Small separate three-scene banks for the production queue qualification."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from loadData.observation_sampling import BandMetadata
from model.research_config import digest
from model.VCASAHGCN import MultiDatasetVCASAHGCN
from research_runtime import tensor_hash
from transfer import development_bank as custody, registered_development as dev


PROFILE = "wp08_pair_queue_synthetic_only_v2"
COUNTS = {"paviaU":9, "xuzhou":9, "whu-honghu":22}
SCENE_SEEDS = {"paviaU":64,"xuzhou":512,"whu-honghu":2048}


def make(scene):
    classes = COUNTS[scene]
    shape = (46,64,8)
    metadata = BandMetadata(f"{PROFILE}:{scene}",tuple(range(8)),tuple(np.linspace(460.,830.,8)),
                            "nm","approximate",(True,)*8)
    key = digest([PROFILE,scene,shape])
    stats = dict(schema_version=1,fit_partition="train",plan_hash=key,minimum=[-4.]*8,maximum=[4.]*8)
    stats["statistics_hash"] = digest(stats)
    rng = np.random.default_rng(801+classes)
    rows, arrays = [], {}
    for tile,(y,x) in enumerate(((2,2),(2,28),(25,2)),1):
        h = w = 20
        box = [y,y+h,x,x+w]
        role = "devval" if tile==3 else "devtrain"
        labels = [c for c in range(1,classes+1) for _ in range(5)
                  if tile==3 or c%2==tile%2]
        cells = sorted(rng.choice(h*w,len(labels),replace=False).tolist())
        samples = [[(y+cell//w)*shape[1]+x+cell%w,label] for cell,label in zip(cells,labels,strict=True)]
        data = rng.normal(0,.6,(h,w,8)).astype("float32")
        for cell,label in zip(cells,labels,strict=True):
            data[cell//w,cell%w,label%8] += 1.5
        rows.append(dict(id=tile,role=role,partition="val" if tile==3 else "train",box=box,
            parent_tile=tile,parent_box=box,samples=samples,origin=dict(synthetic_sha256=tensor_hash(data)),
            representation="raw_fp32",blocked=None))
        arrays[tile]=data
    release=custody.BankRelease(scene,"synthetic",shape,classes,key,metadata,stats,
        dict(kind=PROFILE,shared_state=digest([PROFILE,scene,1911])),dict(minimum_buffer=2),tuple(rows))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1911)
        model=MultiDatasetVCASAHGCN({scene:classes},latent_channels=8,adapter_embed_dim=8,
            locality_window=None,graph_mode="learned",norm_type="group_norm").eval()
    model.backbone.adapter.cache_attention=False
    return release,arrays,model


def init(root):
    root.mkdir()
    for scene in COUNTS:
        release,arrays,_=make(scene)
        published=custody.publish(root/scene,root,release,lambda row:arrays[row["id"]])
        dev._json_new(root/f"{scene}.json",{k:published[k] for k in ("root","sha256","registration")})


def open_fixture(root, scene, fixture):
    from evaluation.frozen_training_stages import file_pin, json_pin
    folder=Path(fixture).resolve(strict=True)
    if not folder.is_relative_to(root):
        raise ValueError("Synthetic matrix must stay below its authorized root")
    if scene not in COUNTS:
        raise ValueError("Unknown synthetic science scene")
    pin=file_pin(folder/f"{scene}.json")
    release,_,model=make(scene)
    return custody.Bank(json_pin(root,pin),folder,release),pin,SimpleNamespace(baseline=model)
