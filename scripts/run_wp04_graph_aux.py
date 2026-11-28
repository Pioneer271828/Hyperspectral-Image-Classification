"""Plan or execute the fixed graph-auxiliary comparison with released train/selection roles."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from joint_graph_aux_study import execute, load_train, read_plan, selected_case, study
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code, write_json


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    actions = root.add_subparsers(dest="command", required=True)
    p = actions.add_parser("plan")
    case = actions.add_parser("case")
    for command in (p,case):
        command.add_argument("--expected-commit",required=True)
        command.add_argument("--out",type=Path,required=True)
    p.add_argument("--profile",choices=("engineering","full"),required=True)
    case.add_argument("--plan",type=Path,required=True)
    case.add_argument("--plan-sha256",required=True)
    case.add_argument("--release",type=Path,required=True)
    case.add_argument("--release-sha256",required=True)
    case.add_argument("--arm",required=True)
    case.add_argument("--seed",type=int,required=True)
    case.add_argument("--resume",action="store_true")
    case.add_argument("--stop-after",type=int)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    source = code_snapshot()
    require_frozen_code(source)
    if sys.platform != "linux" or source["commit"] != args.expected_commit:
        raise ValueError("Use the clean expected Linux commit")
    out = external_directory(args.out)
    if args.command == "plan":
        if out.exists():
            raise ValueError("A frozen plan may not be overwritten")
        write_json(out,study(args.profile,source["commit"]))
        return dict(plan_sha256=hash_file(out),commit=source["commit"],new_updates=0)
    plan = read_plan(args.plan,args.plan_sha256,source["commit"])
    selected = selected_case(plan,args.arm,args.seed)
    data, provenance = load_train(args.release,args.release_sha256,plan,args.plan_sha256)
    started = perf_counter()
    result = execute(plan,selected,data,provenance,source,out,resume=args.resume,stop_after=args.stop_after)
    print(json.dumps(dict(arm=args.arm,seed=args.seed,profile=plan["profile"],operation=result["operation"],
                          updates=result["updates_this_call"],elapsed_seconds=perf_counter()-started)),flush=True)
    return result


if __name__ == "__main__":
    result=main()
    if "plan_sha256" in result:
        print(json.dumps(result,sort_keys=True))
