"""Authenticated prefix deltas for opt-in WP08 durable checkpoints."""
from hashlib import sha256
import io
from pathlib import Path
import re
from time import perf_counter
import zlib

import torch

from evaluation.frozen_training_stages import file_pin, json_pin, pinned, require
from model.research_config import canonical_json, digest
from research_runtime import tensor_hash
from transfer.development_bank import _atomic_new
from transfer.g3_training import state_hash


FORMAT = "wp08_compact_checkpoint_v1"
INDEX = re.compile(r"compact-(\d{4})\.json")
HASH = re.compile(r"[0-9a-f]{64}")
KINDS = ("model", "selected", "optimizer", "events")


def _encode(value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    raw = buffer.getvalue()
    return zlib.compress(raw, level=3), len(raw)


def _put(place, value):
    compressed, decoded = _encode(value)
    signature = sha256(compressed).hexdigest()
    path = place / "objects" / f"{signature}.z"
    path.parent.mkdir(exist_ok=True)
    require(path.parent.resolve() == path.parent, "Compact object path is not a real arm directory")
    if not path.exists():
        try:
            _atomic_new(path, compressed)
        except FileExistsError:
            pass
    require(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == signature,
            "Existing compact object bytes differ")
    return dict(sha256=signature, size=len(compressed), decoded=decoded)


def _object(place, ref, io_stats):
    require(isinstance(ref, dict) and set(ref) == {"sha256","size","decoded"}
            and isinstance(ref["sha256"],str) and HASH.fullmatch(ref["sha256"])
            and all(type(ref[k]) is int and ref[k] > 0 for k in ("size","decoded")), "Invalid compact object reference")
    path = place/"objects"/f"{ref['sha256']}.z"
    require(path.resolve(strict=True) == path and path.stat().st_size == ref["size"],"Compact object size or location differs")
    compressed = path.read_bytes()
    if io_stats is not None:
        io_stats["object_bytes"] = io_stats.get("object_bytes",0)+len(compressed)
    require(sha256(compressed).hexdigest() == ref["sha256"],"Compact object hash differs")
    stream = zlib.decompressobj()
    raw = stream.decompress(compressed,ref["decoded"]+1)
    require(stream.eof and not stream.unused_data and len(raw)==ref["decoded"],"Truncated or oversized compact record")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def _validate_objects(place, refs):
    for ref in refs.values():
        require(isinstance(ref,dict) and set(ref)=={"sha256","size","decoded"}
                and isinstance(ref["sha256"],str) and HASH.fullmatch(ref["sha256"])
                and all(type(ref[k]) is int and ref[k]>0 for k in ("size","decoded")),
                "Invalid compact object descriptor")
        member = place/"objects"/f"{ref['sha256']}.z"
        require(member.resolve(strict=True)==member and member.stat().st_size==ref["size"],
                "Missing, foreign or truncated compact object")


def _index_paths(place, stop):
    # The sorted directory snapshot defines the complete committed prefix a
    # concurrent reader observes. Atomic object writes alone never add a cursor.
    for path in sorted(place.glob("compact-*.json")):
        match = INDEX.fullmatch(path.name)
        require(match is not None,"Invalid compact checkpoint index name")
        step = int(match[1])
        if stop is not None and step > stop:
            break
        yield path,step


def checkpoints(root, place, contract, *, steps, read_all=False, stop=None, io_stats=None):
    require(not any(place.glob("clock-*.pt")), "Legacy and compact checkpoints cannot share an arm")
    rows, history, validation = [], [], []
    previous = None
    for path,step in _index_paths(place,stop):
        pin = file_pin(path)
        index = json_pin(root,pin)
        if io_stats is not None:
            io_stats["index_bytes"] = io_stats.get("index_bytes",0)+path.stat().st_size
        require(set(index)=={"schema","journal","objects","validation_count","training_format"}
                and index["schema"]==FORMAT and set(index["objects"])==set(KINDS),
                "Unknown compact index")
        info,refs = index["journal"],index["objects"]
        start = 0 if previous is None else previous["step"]
        require(info["registration"]==contract and info["start"]==start and info["step"]==step
                and info["parent"]==(None if previous is None else previous["pin"]["sha256"])
                and info["updates"]==step-start and (step==0 if previous is None else start<step<=steps),
                "Compact checkpoint parent, contract or cursor differs")
        _validate_objects(place,refs)
        event = _object(place,refs["events"],io_stats)
        require(set(event)=={"history","validation"} and len(event["history"])==step-start
                and [x["step"] for x in event["history"]]==list(range(start+1,step+1))
                and len(validation)+len(event["validation"])==index["validation_count"],
                "Compact prefix event inventory differs")
        for entry in event["validation"]:
            require((entry["step"]==0 if not validation else validation[-1]["step"]<entry["step"] and start<entry["step"])
                    and entry["step"]<=step,"Compact validation clock differs")
            validation.append(entry)
        history.extend(event["history"])
        previous = {**info,"pin":pin,"validation_count":len(validation)}
        rows.append(previous)
        if read_all:
            # An independent full scan authenticates state at each commit.
            item = _state(place,index,io_stats,history,validation)
    if rows:
        rows[-1]["item"] = item if read_all else _state(place,index,io_stats,history,validation)
    if stop is not None:
        require(rows and rows[-1]["step"]==stop,"Requested compact commit is missing")
    return rows


def _state(place,index,io_stats,history,validation):
    refs = index["objects"]
    state = _object(place,refs["optimizer"],io_stats)
    require(set(state)=={"optimizer","rng","selected"} and set(state["selected"])=={"step","fused_nll"},
            "Compact dynamic state inventory differs")
    model = _object(place,refs["model"],io_stats)
    selected = model if refs["selected"]==refs["model"] else _object(place,refs["selected"],io_stats)
    info = index["journal"]
    require(bool(validation),"Compact checkpoint has no baseline validation")
    chosen = min(validation,key=lambda entry:entry["fused_nll"])
    require(digest({k:tensor_hash(v) for k,v in model.items()})==info["model_state"]
            and digest({k:tensor_hash(v) for k,v in selected.items()})==chosen["state_sha256"],
            "Compact current or selected tensor digest differs")
    require(all(state["selected"][k]==chosen[k] for k in ("step","fused_nll")),
            "Compact selected checkpoint differs from original validation")
    packet = dict(format=index["training_format"],registration=info["registration"],cursor=info["step"],
                  model=model,optimizer=state["optimizer"],rng=state["rng"],history=history,validation=validation,
                  selected=dict(state["selected"],state=selected))
    return dict(journal=info,training=packet)


def packet(root,pin):
    path = pinned(root,pin)
    index = json_pin(root,pin)
    match = INDEX.fullmatch(path.name)
    require(match is not None,"Not an authenticated compact commit")
    step = int(match[1])
    rows = checkpoints(root,path.parent,index["journal"]["registration"],steps=step,stop=step)
    require(rows[-1]["pin"]==pin,"Requested compact commit changed during read")
    return rows[-1]["item"]


def append(place, run, parent, start, end, contract, timings, reason, started, *, cuda_peak=None):
    require(not any(place.glob("clock-*.pt")),"Legacy and compact checkpoints cannot share an arm")
    packet = run.pack()
    require(packet["registration"]==contract and packet["cursor"]==end and len(packet["history"])==end,
            "Unexpected compact append contract or cursor")
    prior = 0
    if parent is not None:
        index = place/f"compact-{start:04d}.json"
        require(file_pin(index)["sha256"]==parent and start<end,"Compact writer parent differs")
        previous = json_pin(place,file_pin(index))
        require(previous["journal"]["registration"]==contract,"Compact writer mixed registered arms")
        prior = previous["validation_count"]
    else:
        require(start==end==0 and not list(place.glob("compact-*.json")),"Compact root must start at zero")
    if start:
        require(prior <= len(packet["validation"]) and all(v["step"]>start for v in packet["validation"][prior:]),
                "Compact writer repeated an already committed validation event")
    interval = {k:run.timing[k]-old for k,old in timings.items()}
    info = dict(registration=contract,parent=parent,start=start,step=end,updates=end-start,
        wall_seconds=perf_counter()-started,timing=interval,reason=reason,model_state=state_hash(run.model),
        learning_rate=run.optimizer.param_groups[0]["lr"])
    if cuda_peak is not None:
        info["cuda_peak"] = cuda_peak
    tick = perf_counter()
    selected = packet["selected"]
    model_ref = _put(place,packet["model"])
    selected_ref = model_ref if selected["step"]==end else _put(place,selected["state"])
    refs = dict(model=model_ref,selected=selected_ref,
                optimizer=_put(place,dict(optimizer=packet["optimizer"],rng=packet["rng"],
                                     selected={k:selected[k] for k in ("step","fused_nll")})),
                events=_put(place,dict(history=packet["history"][start:],validation=packet["validation"][prior:])))
    path = place/f"compact-{end:04d}.json"
    manifest = dict(schema=FORMAT,journal=info,objects=refs,validation_count=len(packet["validation"]),
                    training_format=packet["format"])
    _atomic_new(path,(canonical_json(manifest)+"\n").encode())
    return dict(**info,pin=file_pin(path),validation_count=len(packet["validation"]),
                serialization_seconds=perf_counter()-tick)
