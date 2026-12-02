"""Read-only WP12 consumer for independently audited WP08 compact runs."""
import argparse
from pathlib import Path
import re

from evaluation.frozen_training_stages import file_pin, json_pin
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, require_frozen_code
from transfer import native_live_pair as design, native_live_pair_execution as consumer
from transfer import registered_development as dev, wp08_compact_journal as compact


def verify_scene(root, proposal, audit, producer, plan):
    scene, seed = audit["scene"], audit["seed"]
    if scene not in plan["scopes"] or str(seed) not in plan["scopes"][scene]["pairs"]:
        raise ValueError("WP12 audit scene or seed is outside the released proposal")
    if set(audit["arms"]) != set(design.registered_arms(plan)):
        raise ValueError("WP12 audit does not cover all registered arms")
    scope = plan["scopes"][scene]
    verified = {}
    for arm,row in audit["arms"].items():
        spec = json_pin(root,row["registration"])
        destination = Path(row["registration"]["path"]).parent
        if destination.name != arm or destination != Path(spec["destination"]):
            raise ValueError("WP12 arm storage does not match its registration")
        _, token = design.approval(root,proposal,spec["release"],producer,destination.parent,scene,seed)
        provider = consumer._provider(root,destination.parent,proposal,spec["release"],producer,scene,seed,arm,scope,token)
        expected = provider.contract(scope["classes"],seed,arm,1,producer["commit"],numeric=spec["numeric"])
        if spec != expected:
            raise ValueError("WP12 compact arm differs from its approved scene bank, role schedule or initialization")
        verified[arm] = (destination,spec)
    if len({path.parent for path,_ in verified.values()}) != 1 or len({
            spec["release"]["sha256"] for _,spec in verified.values()}) != 1:
        raise ValueError("WP12 arms do not belong to one released scene pair")
    return verified


def publish(root, proposal, audit_pins, output, code, *, producer_commit=None):
    root = external_directory(root)
    plan = json_pin(root,proposal)
    design.registered_arms(plan)
    producer = plan["code"]
    expected_source = code["commit"] if producer_commit is None else producer_commit
    if (plan["schema"] != design.COMPACT_PLAN or not re.fullmatch("[0-9a-f]{40}",expected_source)
            or producer["commit"] != expected_source or not audit_pins
            or (expected_source == code["commit"] and producer["source_hash"] != code["source_hash"])):
        raise ValueError("WP12 compact evidence requires current pinned WP08 v4 audits")
    checked = {}
    auditable_bytes = 0
    for pin in audit_pins:
        audit = json_pin(root,pin)
        key = f'{audit["scene"]}/{audit["seed"]}'
        if (key in checked or audit["proposal"] != proposal or audit["schema"] != plan["schema"]
                or audit["scope"] != plan["scope"]):
            raise ValueError("WP12 duplicate or foreign compact audit")
        identities = verify_scene(root,proposal,audit,producer,plan)
        arms = {}
        for name,arm in audit["arms"].items():
            path,spec = identities[name]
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
            if set(arm["endpoints"]) != {"selected","last"}:
                raise ValueError("WP12 requires selected and last endpoint closure")
            for label in ("selected","last"):
                step = arm["endpoints"][label]["step"]
                endpoint = arm["endpoints"][label]
                saved = next(x for x in state["validation"] if x["step"] == step)
                if (endpoint["validation_sha256"] != digest(saved) or endpoint["head_probability_sha256"] !=
                        digest([r["heads"] for r in saved["rows"]])):
                    raise ValueError("WP12 compact replay probability or validation identity differs")
                if set(endpoint["heads"]) != set(design.HEADS) or any(
                        set(r["heads"]) != set(design.HEADS) or set(r["scores"]) != set(design.HEADS)
                        for r in saved["rows"]):
                    raise ValueError("WP12 compact endpoint lacks the registered three heads")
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
        parent = next(iter(identities.values()))[0].parent
        accepted = parent/"accepted.json"
        if not accepted.is_file():
            raise ValueError("WP12 requires a completed queue acceptance receipt for detailed counts")
        receipt = json_pin(root,file_pin(accepted))
        if receipt["case"] != key or receipt["audit"] != pin or receipt["optimizer_updates"] != audit["actual_updates"]:
            raise ValueError("WP12 audit differs from the original accepted queue receipt")
        checked[key] = arms

    published = consumer.summarize(root,proposal,audit_pins,output)
    return dev._json_new(Path(published["path"]).parent/"compact-receipt.json",dict(
        schema="wp12_wp08_compact_publication_v2",producer=producer["commit"],consumer=code["commit"],scope=plan["scope"],
        proposal_sha256=proposal["sha256"],source_audit_sha256=[p["sha256"] for p in audit_pins],
        summary_sha256=published["sha256"],auditable_bytes=auditable_bytes,cases=checked,
        optimizer_updates=0,query=False,raw_gt=False))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--expected-commit",required=True)
    parser.add_argument("--producer-commit",help="Explicit source SHA for a previously audited compact proposal")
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

    print(json.dumps(publish(args.runs,pin(args.proposal),[pin(p) for p in args.audit],args.out,code,
                             producer_commit=args.producer_commit)))
