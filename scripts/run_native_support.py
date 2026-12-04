"""Register, preflight, execute and audit bounded WP07/WP08 CPU experiments."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from research_runtime import code_snapshot, require_frozen_code
from transfer.container_runtime import training_container_kind
from transfer import native_support_campaign as campaign


def pin(value):
    path, checksum = value
    return dict(path=str(Path(path).resolve(strict=True)), sha256=checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    registration = actions.add_parser("register")
    registration.add_argument("--root", required=True)
    registration.add_argument("--live-device", help="Opt into matched live refresh on cpu or an explicit GPU UUID")
    registration.add_argument("--slot-budget", action="store_true", help="Register the four synthetic budget arms")
    qualify = actions.add_parser("pair-qualify")
    qualify.add_argument("--runs", required=True)
    qualify.add_argument("--out", required=True)
    qualify.add_argument("--devices",nargs=2,required=True)
    qualify.add_argument("--slot-budget",action="store_true")
    qualify.add_argument("--compact-journal",action="store_true")
    for name in ("pair-queue","pair-worker"):
        queue = actions.add_parser(name)
        queue.add_argument("--runs",required=True)
        queue.add_argument("--queue",nargs=2,required=True)
        if name=="pair-queue":
            queue.add_argument("--workers",type=int,default=3)
        else:
            queue.add_argument("--case",required=True)
    for name in ("pair-prepare", "pair-zero-audit", "pair-stage", "pair-audit", "pair-summarize"):
        pair = actions.add_parser(name)
        pair.add_argument("--runs", required=True)
        pair.add_argument("--out", required=True)
        if name == "pair-prepare":
            pair.add_argument("--slot-budget",action="store_true")
            pair.add_argument("--compact-journal",action="store_true")
        else:
            pair.add_argument("--proposal", nargs=2, required=True)
        if name in ("pair-stage","pair-audit"):
            pair.add_argument("--approval", nargs=2)
            pair.add_argument("--scene", required=True)
            pair.add_argument("--seed", type=int, required=True)
        if name == "pair-stage":
            pair.add_argument("--arm", required=True)
            pair.add_argument("--phase", choices=("prefix","resume","completed"), required=True)
        if name == "pair-summarize":
            pair.add_argument("--audit", nargs=2, action="append", default=[])
    for name in ("preflight", "stage", "freeze", "audit", "cost", "real-probe", "live-real-probe", "supplement"):
        action = actions.add_parser(name)
        if name == "live-real-probe":
            action.add_argument("--out", required=True)
            action.add_argument("--runs", required=True)
            action.add_argument("--slot-budget", action="store_true", help="Audit real geometry at the registered budget stages")
            continue
        if name in ("real-probe", "supplement"):
            action.add_argument("--out", required=True)
        if name == "real-probe":
            for flag in ("prior-wp07", "prior-wp08", "curator"):
                action.add_argument("--" + flag, nargs=2, required=True, metavar=("PATH", "SHA256"))
            continue
        action.add_argument("--registration", nargs=2, required=True, metavar=("PATH", "SHA256"))
        if name in ("audit", "cost"):
            action.add_argument("--producer-commit")
            action.add_argument("--out")
        if name == "supplement":
            action.add_argument("--previous-tables")
            for flag in ("audit", "cost", "real", "freeze"):
                action.add_argument("--" + flag, nargs=2, required=True, metavar=("PATH", "SHA256"))
        if name in ("audit", "cost"):
            action.add_argument("--freeze", nargs=2, required=True, metavar=("PATH", "SHA256"))
        if name == "stage":
            action.add_argument("--case", required=True)
            action.add_argument("--arm", required=True)
            action.add_argument("--phase", choices=("full", "prefix", "refresh", "resume", "completed"), required=True)
            action.add_argument("--prior", nargs=2, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    if not training_container_kind() or not __debug__:
        parser.error("Authorized Linux container with assertions required")
    torch.set_num_threads(1)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    code = code_snapshot()
    if code["commit"] != args.expected_commit:
        parser.error("Exact frozen experiment SHA required")
    require_frozen_code(code)
    if args.action in ("pair-qualify","pair-queue","pair-worker"):
        from transfer import native_live_pair_queue as queue
        if args.action=="pair-qualify":
            result=queue.qualify(args.runs,args.out,code,args.devices,slot_budget=args.slot_budget,compact=args.compact_journal)
        elif args.action=="pair-queue":
            result=queue.queue_run(args.runs,pin(args.queue),code,args.workers)
        else:
            result=queue.worker(args.runs,pin(args.queue),code,args.case)
    elif args.action.startswith("pair-"):
        from transfer import native_live_pair as design, native_live_pair_execution as pair
        if args.action == "pair-prepare":
            result = design.prepare(args.runs,args.out,code,slot_budget=args.slot_budget,compact=args.compact_journal)
        else:
            proposal = pin(args.proposal)
            if args.action == "pair-zero-audit":
                result = pair.zero_audit(args.runs,proposal,code,args.out)
            elif args.action == "pair-summarize":
                result = pair.summarize(args.runs,proposal,[pin(row) for row in args.audit],args.out)
            else:
                authority = None if args.approval is None else pin(args.approval)
                scope = (args.runs,args.out,proposal,authority,code,args.scene,args.seed)
                result = pair.stage(*scope,args.arm,args.phase) if args.action == "pair-stage" else pair.audit(*scope)
    elif args.action == "register":
        result = campaign.register(args.root, code, live_device=args.live_device, slot_budget=args.slot_budget)
    elif args.action == "preflight":
        result = campaign.preflight(pin(args.registration), code)
    elif args.action == "real-probe":
        from transfer.native_support_real import probe
        result = probe(args.out, pin(args.prior_wp07), pin(args.prior_wp08), pin(args.curator), code)
    elif args.action == "live-real-probe":
        from transfer.native_live_preflight import preflight
        result = preflight(args.out, args.runs, code, slot_budget=args.slot_budget)
    elif args.action == "supplement":
        from evaluation.wp12_native_support_evidence import adapt
        result = adapt(args.out, args.previous_tables, pin(args.registration), pin(args.freeze),
                       pin(args.audit), pin(args.cost), pin(args.real), code["commit"])
    elif args.action == "stage":
        result = campaign.execute(pin(args.registration), code, args.case, args.arm, args.phase,
                                  None if args.prior is None else pin(args.prior))
    else:
        from transfer import native_support_audit as audit
        if args.action == "freeze":
            result = audit.freeze(pin(args.registration), code)
        elif args.action == "audit":
            registration = pin(args.registration)
            producer = campaign.pinned_producer(registration, args.producer_commit or code["commit"])
            result = audit.audit(registration, pin(args.freeze), code, producer, output=args.out)
        else:
            registration, frozen = pin(args.registration), pin(args.freeze)
            from transfer import registered_development as dev
            if json.loads(dev._read(registration))["version"] == 3:
                result = audit.live_cost(registration, frozen, code, output=args.out)
            else:
                from inference.native_support_cost import measure
                result = measure(registration, frozen, code, args.producer_commit or code["commit"], output=args.out)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
