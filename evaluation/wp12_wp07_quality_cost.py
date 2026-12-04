"""Review existing WP07 quality and timing receipts without scoring or measuring."""
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import tarfile

from evaluation.wp12_cost_primitives import pin, read_pinned

SCHEMA = "wp07_wp12_existing_evidence_manifest_v1"
HEADS = ("fused", "graph", "cnn")
VIEWS = ("full", "even_retained_positions")
CASES = ("xuzhou", "whu-honghu")
AXES = ("scene", "seed", "variant", "factor", "graph_scale", "step", "state", "band",
        "data_protocol", "population", "backend", "device")
BOUNDARIES = {"fixed_host_view", "device_resident", "audited_e2e", "bank_to_heads_trace"}
SOURCES = {"accuracy-receipt.json","accuracy-checkpoints.csv","accuracy-heads.csv","accuracy-classes.csv",
           "accuracy-gates.csv","lxc-cost.csv","lxc-models.json","rm-cost.csv","rm-cpu.json","rm-cuda.json",
           "fine16-xuzhou-quality.json","fine16-paviau-quality.json","historic-paviau.tar.gz","frozen54.csv"}
PRODUCER = "a5f8d5d0ff070b09251f74c6ac4e447c745c958c"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(row):
    require(set(AXES) <= row.keys() and all(row[k] not in ("", None) for k in AXES)
            and pin(row["state"]) and pin(row["population"]), "Incomplete model, role or execution identity")
    return tuple(row[k] for k in AXES)


def unique(rows, key):
    indexed = {}
    for row in rows:
        token = key(row)
        require(token not in indexed, "Duplicate semantic evidence row")
        indexed[token] = row
    return indexed


def strict_pairs(quality, timing, *, boundary):
    """Pair exact endpoints only within one declared timing scope."""
    require(boundary in BOUNDARIES, "Unknown requested timing boundary")
    scores = unique(quality, identity)
    costs = unique(timing, lambda row: (identity(row), row["boundary"]))
    for row in costs.values():
        require(row["boundary"] in BOUNDARIES and math.isfinite(row["p50_ms"])
                and math.isfinite(row["p95_ms"]) and 0 < row["p50_ms"] <= row["p95_ms"],
                "Invalid timing boundary or samples")
        if row.get("throughput") is not None:
            require(isinstance(row.get("throughput_unit"),str) and row["throughput_unit"] and
                    math.isfinite(row["throughput"]) and row["throughput"] > 0,
                    "Throughput requires an original positive value and its unit")
    return [(scores[k],cost) for (k,scope),cost in costs.items() if scope==boundary and k in scores]


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def files(root, manifest, expected):
    declared = read_pinned(manifest, expected)
    require(declared["schema"] == SCHEMA and set(declared["files"]) == SOURCES, "Unknown evidence inventory")
    blobs = {}
    for name, meta in declared["files"].items():
        path = root / name
        require(path.resolve(strict=True)==path and pin(meta["sha256"]), "Evidence file escaped its manifest root")
        data = path.read_bytes()
        require(sha256(data).hexdigest() == meta["sha256"], f"Evidence SHA-256 differs for {name}")
        blobs[name] = data
    return declared,blobs


def wp07_quality(blobs):
    receipt = json.loads(blobs["accuracy-receipt.json"])
    require(receipt["complete"] and receipt["cases"]==receipt["selected_weight_states_verified"]==114
            and receipt["worker"]==PRODUCER and receipt["per_scene_cases"]==dict.fromkeys(CASES,57)
            and receipt["query_reads"]==receipt["raw_gt_reads"]==0, "114-case quality receipt differs")
    names = ("scene", "model_seed", "factor", "arm", "selected_step")

    def key(row):
        return tuple(row[i] for i in names)
    checkpoints = unique(read_csv(blobs["accuracy-checkpoints.csv"]), key)
    require(len(checkpoints)==114 and all(pin(r["checkpoint_sha256"]) and pin(r["selected_weights_sha256"])
                                          for r in checkpoints.values()), "114-model checkpoint inventory differs")
    heads = read_csv(blobs["accuracy-heads.csv"])
    classes = read_csv(blobs["accuracy-classes.csv"])
    gates = read_csv(blobs["accuracy-gates.csv"])
    require(len(heads)==receipt["table_rows"]["endpoints.csv"]
            and len(classes)==receipt["table_rows"]["classes.csv"], "Quality tables are incomplete")
    indexed = unique(heads, lambda row: (*key(row),row["view"],row["head"]))
    roster = []
    for case, record in checkpoints.items():
        require(record["data_role"]=="devval" and record["K"]==record["validation_points_per_class"]=="5",
                "114-case role has changed")
        for view in VIEWS:
            for head in HEADS:
                row = indexed[(*case,view,head)]
                require(int(row["n"])==receipt["devval_points_by_scene"][record["scene"]], "Quality view denominator differs")
            roster.append(dict(scene=record["scene"], seed=int(record["model_seed"]), factor=int(record["factor"]),
                 variant=record["arm"], endpoint="selected", step=int(record["selected_step"]), band=view,
                 checkpoint=record["checkpoint_sha256"], state=record["selected_weights_sha256"],
                 graph_scale=100, role="devval", data_protocol="WP07_native_release_114_K5_V5",
                 device={"xuzhou":"LXC GPU0","whu-honghu":"LXC GPU6"}[record["scene"]],
                 n=receipt["devval_points_by_scene"][record["scene"]]))
    return roster, gates


def application_cost(blobs, quality):
    lxc = json.loads(blobs["lxc-models.json"])
    remote = {label:json.loads(blobs[name]) for label,name in (("cpu","rm-cpu.json"),("cuda","rm-cuda.json"))}
    fine = {label:json.loads(blobs[name]) for label,name in
            (("paviaU","fine16-paviau-quality.json"),("xuzhou","fine16-xuzhou-quality.json"))}
    lxc_scenes = unique(lxc["scenes"],lambda row: row["scene"])
    source_cost = (("LXC", read_csv(blobs["lxc-cost.csv"])), ("RM Vision", read_csv(blobs["rm-cost.csv"])))
    result = []
    for host, rows in source_cost:
        for c in rows:
            scene,mode,band = (c[k] for k in ("scene","mode","band"))
            require(scene in fine and band in VIEWS and c["model_seed"]=="512", "Unknown fine16 timing case")
            rtc = c["device"].lower()
            dev = "CPU" if rtc=="cpu" else "GPU" if rtc=="cuda" else None
            require(dev is not None and (host!="LXC" or dev=="CPU"), "Unsupported execution backend")
            if host=="LXC":
                context = lxc_scenes[scene]
                original,grafted=(context[k] for k in ("original_state","graft_state"))
                scope="bank_to_heads_trace"
            else:
                source = remote[rtc]
                context = next(row for row in source["scenes"] if row["scene"]==scene)
                require(context["weights_rng_unchanged"] and source["numeric"]["device"]==("cpu" if dev=="CPU" else "cuda:0"),
                        "Timing hardware or frozen model differs")
                original,grafted = (context["initial"][k] for k in ("content","graft"))
                scope=c["scope"]
            require(mode in {"content","balanced_summary","balanced_exact"} and scope in BOUNDARIES,
                    "Unknown variant or timing scope")
            checkpoint, bank = (context[k]["sha256"] for k in ("checkpoint","bank"))
            core = lxc_scenes[scene]
            require((checkpoint,bank,original,grafted)==(core["checkpoint"]["sha256"],core["bank"]["sha256"],
                core["original_state"],core["graft_state"]) and all(map(pin,(checkpoint,bank,original,grafted))),
                "The application timing is not pinned to the same source/variant")
            sibling=fine[scene]
            require(sibling["case"]==f"{scene}/512/content" and sibling["selected_step"]==(60 if scene=="paviaU" else 62)
                    and sibling["query_accessed"] is sibling["raw_gt_loaded"] is False, "Invalid fine16 quality scope")
            state=original if mode=="content" else grafted
            lines=[q for q in quality if q["scene"]==scene and q["band"]==band]
            overlap=any(state==q["state"] or checkpoint==q["checkpoint"] for q in lines)
            require(not overlap,"An application endpoint now intersects 114; verify the full join protocol")
            p50,p95=float(c["p50_ms"]),float(c["p95_ms"])
            require(math.isfinite(p50) and math.isfinite(p95) and 0<p50<=p95, "Invalid published application latencies")
            result.append(dict(scene=scene,seed=512,factor=1,graph_scale=16,variant=mode,step=sibling["selected_step"],
                 band=band,role="devval",checkpoint=checkpoint,actual_state=state,bank=bank,device=f"{host} {dev}",
                 boundary=scope,blocks=int(c["tiles"]), samples=int(c["samples"]),p50_ms=p50,p95_ms=p95,
                 throughput=None,strict_pair_to_114=False,
                 mismatch_to_114=("checkpoint,graph_program,variant" if lines else "scene_absent,checkpoint"),
                 other_quality_scope=("fine16_same_base_checkpoint_original_GPU3_only" if mode=="content"
                                      else "untrained_added_condition_variant_no_matching_accuracy"),
                 same_device_quality=False,source_commit=c.get("producer",c.get("source_commit"))))
    unique(result,lambda r: tuple(r[k] for k in ("scene","device","variant","boundary","band")))
    require(len(result)==60, "Application timing evidence coverage differs")
    return result


def bundle_read(archive, member, expected=None):
    reader=archive.extractfile(member)
    require(reader is not None, "Expected a named archived evidence member")
    with reader:
        data=reader.read()
    require(expected is None or sha256(data).hexdigest()==expected,"Archived member SHA-256 differs")
    return data


def historic_native(blobs):
    """Bind the existing 39 selected endpoints to their own representative-block timing."""
    with tarfile.open(fileobj=io.BytesIO(blobs["historic-paviau.tar.gz"])) as archive:
        receipt=json.loads(bundle_read(archive,"aggregate/results/comparison-audit.json"))
        require(receipt["schema"]=="wp07_paviau_released_devval_results_v1" and receipt["status"]=="passed"
                and receipt["case_count"]==39 and receipt["audit_optimizer_updates"]==0
                and receipt["scope"]=="released_development_only" and receipt["query_accessed"] is False
                and receipt["raw_gt_loaded"] is False and receipt["denominators"]==[5]*9
                and receipt["within_seed_same_physical_device"] and
                receipt["inference_scope"]=="fixed_devval_block_host_view_with_resident_model",
                "Historical native source does not have admitted scope")
        pins={Path(row["path"]).name:row["sha256"] for row in receipt["files"]}

        def table(name):
            return read_csv(bundle_read(archive,f"aggregate/results/{name}",pins[name]))

        q=unique((r for r in table("endpoints.csv") if r["endpoint"]=="selected"),
                 lambda r:(r["case"],r["band"],r["head"]))
        cls=unique((r for r in table("per-class.csv") if r["endpoint"]=="selected"),
                   lambda r:(r["case"],r["band"],r["head"],int(r["class_id"])))
        reference=unique((r for r in table("paired-per-class.csv")
                          if r["endpoint"]=="selected" and r["relation"]=="same_factor_off"),
                         lambda r:(r["seed"],r["factor"],r["arm"],r["band"],r["head"],int(r["class_id"])))
        timings=unique(table("resident-inference.csv"), lambda r:(r["case"],r["band"]))
        quality,costs,endpoint_classes=[],[],{}
        for roster in receipt["case_replays"]:
            name="verified-replays/"+Path(roster["path"]).name
            case=json.loads(bundle_read(archive,name,roster["sha256"]))
            scene,seed,factor,arm=case["case"].split("/")
            require(scene=="paviaU" and case["point_set"]==receipt["point_set"] and case["bank"]==receipt["bank"]
                    and case["audit_optimizer_updates"]==0 and case["actual_cuda_uuid"]==case["numeric"]["physical_uuid"]
                    and case["actual_cuda_uuid"]==receipt["seed_gpus"][seed], "PaviaU role or device witness differs")
            selected=case["selected_step"]
            observations={(r["band"],int(r["tile"])) for r in case["validation_views"]["selected"]}
            for band in VIEWS:
                t=timings[case["case"],band]
                require(int(t["step"])==selected and t["physical_gpu"]==case["actual_cuda_uuid"]
                        and (band,int(t["tile"])) in observations and t["scope"]==
                              "synchronized_native_forward_graph_and_trace_from_fixed_host_view",
                        "Representative timing row changed endpoint, device or released observation")
                key=dict(scene=scene,seed=int(seed),variant=arm,factor=int(factor),graph_scale=50,step=selected,
                         state=case["selected_model_sha256"],band=band,data_protocol=receipt["schema"],
                         population=case["point_set"]["devval"],backend=case["numeric"]["protocol"],
                         device=f"LXC native CUDA seed {seed}")
                heads={}
                for head in HEADS:
                    score=q[case["case"],band,head]
                    require(int(score["step"])==selected and score["physical_gpu"]==case["actual_cuda_uuid"]
                            and int(score["denominator"])==45, "Quality row left the timed endpoint")
                    protected=[]
                    for c in range(1,10):
                        entry=cls[case["case"],band,head,c]
                        require(int(entry["denominator"])==5, "Historical per-class denominator differs")
                        compare=reference.get((seed,factor,arm,band,head,c))
                        before=None if compare is None else int(compare["base_correct"])
                        correct=int(entry["correct"])
                        require(compare is None or int(compare["correct"])==correct,
                                "Historic protection row disagrees with selected decision")
                        protected.append(dict(class_id=c,n=5,correct=correct,off_correct=before,
                                drop_over_2pp=None if before is None else (correct-before)/5 < -.02))
                    heads[head]={k:float(score[k]) for k in ("oa","aa","nll")}
                    require(abs(sum(r["correct"] for r in protected)/45-heads[head]["oa"])<1e-10,
                            "Historical OA disagrees with released class integers")
                    endpoint_classes[identity(key),head]=protected
                quality.append({**key,"heads":heads})
                costs.append({**key,"boundary":"fixed_host_view","p50_ms":float(t["p50_ms"]),
                              "p95_ms":float(t["p95_ms"]),"timed_blocks":1,"repeats":int(t["repeats"]),
                              "throughput":float(t["blocks_per_second"]),
                              "throughput_unit":"blocks/s (reported original median latency)",
                              "replay_receipt":roster["sha256"]})
    matches=strict_pairs(quality,costs,boundary="fixed_host_view")
    require(len(matches)==len(timings)==78 and len(q)==234 and len(cls)==2106, "PaviaU coverage differs")
    joint,protected_rows=[],[]
    for q,c in matches:
        common={k:c[k] for k in (*AXES,"boundary","replay_receipt")}
        for head in HEADS:
            detail=endpoint_classes[identity(q),head]
            for part in detail:
                protected_rows.append(dict(**common,head=head,**part))
            joint.append(dict(**common,head=head,accuracy_points=45,timed_blocks=c["timed_blocks"],repeats=c["repeats"],
                              **q["heads"][head],class_drop_count=sum(r["drop_over_2pp"] is True for r in detail),
                              protection_reference="same_factor_off" if detail[0]["off_correct"] is not None else "",
                              **{k:c[k] for k in ("p50_ms","p95_ms","throughput","throughput_unit")}))
    return joint,protected_rows


def write_table(path, rows):
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(root, manifest, expected, out, *, producer):
    declared,blobs=files(root,manifest,expected)
    roster,gates=wp07_quality(blobs)
    application=application_cost(blobs,roster)
    joint,classes=historic_native(blobs)
    frozen=read_csv(blobs["frozen54.csv"])
    historical=unique(frozen,lambda row:(row["checkpoint"],row["scope"]))
    require(len(historical)==108 and len({row["checkpoint"] for row in frozen})==54 and
            not {row["checkpoint"] for row in frozen}.intersection(row["checkpoint"] for row in roster),
            "Frozen54 coverage or overlap changed")
    require(not {row["state"] for row in joint}.intersection(row["state"] for row in roster),
            "Historic PaviaU weights unexpectedly overlap the 114 cases")
    covered=Counter((row["scene"],row["factor"],row["band"]) for row in roster)
    coverage=[dict(scene=s,factor=f,band=b,accuracy_cases=n,strict_cost_pairs=0,
                   missing="same selected endpoint, native graph, role and device timing")
              for (s,f,b),n in sorted(covered.items())]
    out.mkdir()
    outputs={"coverage-114":coverage,"timing-114-status":[dict(**r,cost_status="missing_same_endpoint") for r in roster],
             "fine16-cost-only":application,"historical-paviau-matched":joint,
             "historical-paviau-protection":classes}
    for name,rows in outputs.items():
        write_table(out/f"{name}.csv",rows)
    report=dict(schema="wp07_wp12_quality_cost_readback_v1",producer=producer,manifest_sha256=expected,
                source_hashes={k:v["sha256"] for k,v in declared["files"].items()},
                models_114=114,scored_views_114=228,strict_quality_cost_pairs_114=0,
                historical_protection_rows_114=len(gates),cost_only_rows=60,other_frozen54_cases=54,
                historical_paviau_exact_state_views=len(joint)//3, historical_paviau_heads=len(joint),
                historical_paviau_protection_rows=len(classes),
                new_optimizer_updates=0,new_real_forwards=0,new_timing_samples=0,query_reads=0)
    (out/"receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    products=sorted(out.iterdir())
    (out/"SHA256SUMS").write_text("".join(
        f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in products),encoding="utf-8")
    return report
