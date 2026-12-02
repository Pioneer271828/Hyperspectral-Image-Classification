"""Read-only WP12 consumer for independently audited WP08 compact runs."""
import argparse
from pathlib import Path

from evaluation.frozen_training_stages import json_pin
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, require_frozen_code
from transfer import native_live_pair as design, native_live_pair_execution as consumer
from transfer import registered_development as dev, wp08_compact_journal as compact


def publish(root, proposal, audit_pins, output, code):
    root = external_directory(root)
    plan = json_pin(root,proposal)
    design.registered_arms(plan)
    if plan["schema"] != design.COMPACT_PLAN or plan["code"] != {
            k:code[k] for k in ("commit","source_hash")} or not audit_pins:
        raise ValueError("WP12 compact evidence requires current pinned WP08 v4 audits")
    checked = {}
    auditable_bytes = 0
    for pin in audit_pins:
        audit = json_pin(root,pin)
        key = f'{audit["scene"]}/{audit["seed"]}'
        if key in checked or audit["proposal"] != proposal:
            raise ValueError("WP12 duplicate or foreign compact audit")
        arms = {}
        for name,arm in audit["arms"].items():
            spec = json_pin(root,arm["registration"])
            if (spec["proposal"] != proposal or spec["seed"] != audit["seed"] or spec["arm"] != name
                    or spec.get("journal_format") != compact.FORMAT or spec["producer"] != code["commit"]):
                raise ValueError("WP12 registration differs from the compact arm")
            path = Path(arm["registration"]["path"]).parent
            stats = {}
            rows = compact.checkpoints(root,path,digest(spec),steps=spec["steps"],read_all=True,io_stats=stats)
            if not rows or [r["pin"] for r in rows] != arm["lineage"]:
                raise ValueError("WP12 compact audit lineage differs")
            done = json_pin(root,arm["completed"])
            state = rows[-1]["item"]["training"]
            if (done["registration"] != arm["registration"] or done["checkpoint"] != rows[-1]["pin"]
                    or done["new_updates"] != 0 or done["cursor"] != spec["steps"]
                    or state["selected"]["step"] != arm["endpoints"]["selected"]["step"]
                    or rows[-1]["step"] != arm["endpoints"]["last"]["step"]):
                raise ValueError("WP12 compact selected or completed checkpoint differs")
            for label in ("selected","last"):
                step = arm["endpoints"][label]["step"]
                endpoint = arm["endpoints"][label]
                saved = next(x for x in state["validation"] if x["step"] == step)
                if (endpoint["validation_sha256"] != digest(saved) or endpoint["head_probability_sha256"] !=
                        digest([r["heads"] for r in saved["rows"]])):
                    raise ValueError("WP12 compact replay probability or validation identity differs")
                for head,value in endpoint["heads"].items():
                    matrix = value["confusion"]
                    n = spec["classes"]
                    if (len(matrix)!=n or any(len(row)!=n or sum(row)!=5 or
                            any(type(count) is not int or count<0 for count in row) for row in matrix)
                            or value["n"]!=sum(r["scores"][head]["count"] for r in saved["rows"])
                            or value["per_class_correct"]!=[row[i] for i,row in enumerate(matrix)]
                            or value["correct"]!=sum(value["per_class_correct"])):
                        raise ValueError("WP12 independently audited confusion or released denominator differs")
            auditable_bytes += sum(stats.values())
            arms[name] = dict(commits=len(rows),updates=len(state["history"]),read_bytes=stats,
                              selected_step=state["selected"]["step"],final_checkpoint=rows[-1]["pin"]["sha256"])
        checked[key] = arms

    published = consumer.summarize(root,proposal,audit_pins,output)
    return dev._json_new(Path(published["path"]).parent/"compact-receipt.json",dict(
        schema="wp12_wp08_compact_publication_v1",producer=code["commit"],scope=plan["scope"],
        proposal_sha256=proposal["sha256"],source_audit_sha256=[p["sha256"] for p in audit_pins],
        summary_sha256=published["sha256"],auditable_bytes=auditable_bytes,cases=checked,
        optimizer_updates=0,query=False,raw_gt=False))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--expected-commit",required=True)
    parser.add_argument("--proposal",nargs=2,required=True)
    parser.add_argument("--audit",nargs=2,required=True,action="append")
    args = parser.parse_args(argv)
    code = code_snapshot()
    require_frozen_code(code)
    if code["commit"] != args.expected_commit:
        raise ValueError("Exact WP12 source required")
    def pin(pair):
        return dict(path=str(Path(pair[0]).resolve(strict=True)),sha256=pair[1])
    import json

    print(json.dumps(publish(args.runs,pin(args.proposal),[pin(p) for p in args.audit],args.out,code)))
