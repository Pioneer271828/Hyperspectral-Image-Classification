"""Measure native A2 CUDA replay on a label-free, registered block subset."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
import subprocess

import torch

from evaluation.wp06_frozen_donor import capture
from evaluation.wp08_remote_slots import MODES, replay, require
from research_runtime import hash_file
from scripts.run_wp06_frozen_donor import pavia, xuzhou
from scripts.run_wp08_frozen_slots import honghu
from transfer.development_block_probe import VIEWS
from transfer.native_scale_observation import from_bank
from transfer.shared_gpu_lease import observed_cuda_device, physical_lease


@torch.no_grad()
def measure(args):
    protocol = json.loads(args.protocol.read_text())
    previous = json.loads(Path(protocol["prior_role_contract"]).read_text())
    require(hash_file(args.registration) == args.registration_sha, "Remote plan digest differs")
    reg = json.loads(args.registration.read_text())
    require(reg["protocol_sha256"] == hash_file(args.protocol), "Wrong CUDA replay protocol")
    if args.honghu:
        released, _ = honghu(args.project, protocol)
        scenes = (released,)
        scales = {"whu-honghu": protocol["supplemental_honghu"]["scale"]}
    else:
        scenes = (pavia(args.project, previous["sources"]["paviaU"], protocol["models"]),
                  xuzhou(args.project, args.preflight, previous["sources"]["xuzhou"], protocol["models"]))
        scales = {name: source["graph_scale"] for name, source in previous["sources"].items()}
    rows = []
    with physical_lease(args.gpu):
        free, utilization = subprocess.check_output(["nvidia-smi", "-i", args.gpu,
            "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip().split(",")
        require(int(free) >= 768, "Insufficient free memory for short stage-only replay")
        device = observed_cuda_device(args.gpu)
        for scene in scenes:
            for seed, (model, _) in scene.models.items():
                qualifying = [number for number in range(1, len(scene.rows)+1)
                              if reg["cases"][f"{scene.dataset}-{seed}-{number}"]["selection"]["rows"]]
                if not qualifying:
                    continue
                index = qualifying[0]
                entry = reg["cases"][f"{scene.dataset}-{seed}-{index}"]
                actual, _ = from_bank(scene.bank, "devval", scene.rows[index-1]["id"], VIEWS["full"], 1, reg["commit"])
                require(actual.receipt["observation"] == entry["observation"], "CUDA measurement read a foreign block")
                info = capture(model, actual, reg["commit"], scales[scene.dataset])
                branch = deepcopy(model.backbone.HGNN_Branch).to("cuda")
                regions = info.regions.to("cuda")
                for mode in MODES:
                    cpu = replay(info.a2, entry["selection"], mode)
                    graph = cpu.to("cuda")
                    ref = model.backbone.graph_stage2(info.regions, cpu, scene.dataset)
                    call = lambda: branch.forward_stage2(regions, graph, scene.dataset)
                    for _ in range(5):
                        value = call()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(value.cpu(), ref, rtol=5e-5, atol=5e-6)
                    torch.cuda.reset_peak_memory_stats()
                    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                              for _ in range(24)]
                    for begin, end in events:
                        begin.record()
                        value = call()
                        end.record()
                    torch.cuda.synchronize()
                    rows.append(dict(scene=scene.dataset, seed=seed, block=index, arm=mode, nnz=graph._nnz(),
                         median_milliseconds=median(a.elapsed_time(b) for a,b in events),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         cpu_max_abs_delta=float((value.cpu() - ref).abs().max())))
    require(rows, "No qualifying GPU timing block")
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(dict(device=device, measurements=rows, initial_free_mib=int(free),
                       initial_utilization=int(utilization), cpu_search_excluded=True, model_updates=0), handle, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "preflight", "protocol", "registration", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--registration-sha", required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--honghu", action="store_true")
    torch.set_num_threads(1)
    measure(p.parse_args())


if __name__ == "__main__":
    main()
