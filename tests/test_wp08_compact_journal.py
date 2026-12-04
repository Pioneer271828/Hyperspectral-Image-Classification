"""Fault injection for the append-only compact WP08 commit protocol."""
from copy import deepcopy
from errno import ENOSPC
from threading import Event, Thread
from time import perf_counter

import pytest
import torch

from research_runtime import tensor_hash
from model.research_config import digest
from transfer import wp08_compact_journal as compact


CONTRACT = "a"*64


class ExampleRun:
    def __init__(self):
        self.model = torch.nn.Linear(5,3)
        self.optimizer = torch.optim.Adam(self.model.parameters())
        self.timing = {"forward":0.}
        self.history = []
        self.validation = []
        self.selected = None
        self.advance(0,validate=True)

    def advance(self, step, *, validate=False):
        if step:
            self.optimizer.zero_grad()
            self.model(torch.ones(1,5)).sum().backward()
            self.optimizer.step()
            self.history.append(dict(step=step, graph=dict(refresh=[[float(step)]*128]*8)))
        if validate:
            state = deepcopy(self.model.state_dict())
            loss = 3. if step==0 else 2.
            self.validation.append(dict(step=step,fused_nll=loss,
                state_sha256=digest({name:tensor_hash(t) for name,t in state.items()})))
            if self.selected is None or self.selected["fused_nll"]>loss:
                self.selected = dict(step=step,fused_nll=loss,state=state)

    def pack(self):
        return dict(format="test",registration=CONTRACT,cursor=len(self.history),model=self.model.state_dict(),
                    optimizer=self.optimizer.state_dict(),rng={"test":torch.arange(8)},
                    history=self.history,validation=self.validation,selected=self.selected)


def append(place, run, parent, start, end):
    return compact.append(place,run,None if parent is None else parent["pin"]["sha256"],start,end,
                          CONTRACT,run.timing.copy(),"test",perf_counter())


def committed(tmp_path):
    run = ExampleRun()
    first = append(tmp_path,run,None,0,0)
    run.advance(1,validate=True)
    second = append(tmp_path,run,first,0,1)
    return run,first,second


def test_compact_enospc_orphan_and_exact_retry(tmp_path,monkeypatch):
    run,_,second = committed(tmp_path)
    run.advance(2)
    atomic = compact._atomic_new
    def fail_index(path, body):
        if path.name=="compact-0002.json":
            raise OSError(ENOSPC,"test write full")
        return atomic(path,body)
    monkeypatch.setattr(compact,"_atomic_new",fail_index)
    with pytest.raises(OSError,match="write full"):
        append(tmp_path,run,second,1,2)
    assert compact.checkpoints(tmp_path,tmp_path,CONTRACT,steps=3)[-1]["step"]==1
    assert not (tmp_path/"compact-0002.json").exists()
    monkeypatch.setattr(compact,"_atomic_new",atomic)
    last = append(tmp_path,run,second,1,2)
    packet = compact.packet(tmp_path,last["pin"])["training"]
    assert packet["history"]==run.history and packet["validation"]==run.validation
    assert packet["selected"]["step"]==1 and packet["cursor"]==2
    assert all(torch.equal(t,packet["model"][k]) for k,t in run.model.state_dict().items())


@pytest.mark.parametrize("corruption",["missing_parent","truncate","tamper","wrong_contract","foreign_root"])
def test_compact_rejects_corruption(tmp_path,corruption):
    import json

    path = tmp_path/"arm"
    path.mkdir()
    _,first,second=committed(path)
    last=path/"compact-0001.json"
    envelope=json.loads(last.read_bytes())
    member=path/"objects"/(envelope["objects"]["events"]["sha256"]+".z")
    if corruption=="missing_parent":
        (path/"compact-0000.json").unlink()
    elif corruption in ("truncate","tamper"):
        original=member.read_bytes()
        member.chmod(0o644)
        member.write_bytes(original[:-1] if corruption=="truncate" else bytes([original[0]^1])+original[1:])
    with pytest.raises((ValueError,FileNotFoundError)):
        if corruption=="foreign_root":
            compact.packet(tmp_path/"different",second["pin"])
        elif corruption=="wrong_contract":
            compact.checkpoints(tmp_path,path,"b"*64,steps=2)
        else:
            compact.packet(tmp_path,second["pin"])


def test_concurrent_reader_sees_only_indexed_prefix(tmp_path,monkeypatch):
    run,_,second=committed(tmp_path)
    run.advance(2)
    in_write, resume = Event(), Event()
    atomic = compact._atomic_new
    def wait_for_reader(path,body):
        if path.name=="compact-0002.json":
            in_write.set()
            assert resume.wait(10)
        atomic(path,body)
    monkeypatch.setattr(compact,"_atomic_new",wait_for_reader)
    errors = []
    def writer():
        try:
            append(tmp_path,run,second,1,2)
        except BaseException as error:
            errors.append(error)
    thread=Thread(target=writer)
    thread.start()
    try:
        assert in_write.wait(10)
        assert compact.checkpoints(tmp_path,tmp_path,CONTRACT,steps=2)[-1]["step"]==1
    finally:
        resume.set()
        thread.join(10)
    assert not thread.is_alive() and not errors
    assert compact.checkpoints(tmp_path,tmp_path,CONTRACT,steps=2)[-1]["step"]==2
