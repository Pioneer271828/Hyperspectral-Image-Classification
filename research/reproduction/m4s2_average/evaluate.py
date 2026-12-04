"""Issue 548, fixed 1473/1503 parameter average on the original development roles."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import torch
from joint_baseline import NAMES, _item_fingerprint
from joint_calibrated_selection import first_maximum, validation_candidate
from joint_supervision import SupervisionRuntime
from joint_supervision_study import EXPECTED, select_case
from model.bn_calibration import state_digest
from model.checkpoint_io import save_model_checkpoint
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code, write_json
from scripts.train_joint_m4 import graph_binding
from transfer.container_runtime import training_container_kind


SEEDS = (64, 512, 2048)
SOURCE = "b36f1c976120eb8abd7d74e7f44295227550e9ea"
LAUNCH = "c3527a7d0422a5c605b8b7271fa41644784c5a3e91145fde198983fb7df4e805"
PREPARED = "414084cb22aef1c1866bb6512fa1f99c4397425de625c6fc2608ce0fb3eb1b6b"
RAW_EARLY = "raw-validation-001473.pt"
RAW_FINAL = "raw-validation-001503.pt"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def weights(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def check_file(path, expected):
    need(not path.is_symlink() and path.is_file() and hash_file(path) == expected,
         f"Artifact fingerprint differs: {path.name}")


def development_items(folder):
    check_file(folder / "manifest.json", PREPARED)
    manifest = read(folder / "manifest.json")
    need(set(manifest["datasets"]) == set(NAMES) and manifest["test_scoring"] is False, "preparation roles")
    items = {}
    for name in NAMES:
        entry = manifest["datasets"][name]
        need(entry["prepared_file"] == name + "-prepared.pt", "prepared filename")
        path = folder / entry["prepared_file"]
        check_file(path, entry["prepared_sha256"])
        keys = set(entry["prepared_fields"])
        need(not any(k.startswith(("test_", "query_")) for k in keys), "held-out field")
        item = weights(path)
        need(set(item) == keys and _item_fingerprint(item) == entry["prepared_fields"], "prepared tensors")
        train, val = (item[k + "_samples_gt"].reshape(-1) for k in ("train", "val"))
        need(not ((train > 0) & (val > 0)).any(), "development overlap")
        items[name] = item
    return items


def average_parameters(model, early, final):
    expected = model.state_dict()
    need(early.keys() == final.keys() == expected.keys(), "different checkpoint schema")
    names = {key for key, p in model.named_parameters() if p.requires_grad}
    changed = 0
    for key, ref in expected.items():
        a, b = early[key], final[key]
        need(a.shape == b.shape == ref.shape and a.dtype == b.dtype == ref.dtype, "tensor shape or dtype")
        if key in names:
            need(a.is_floating_point() and torch.isfinite(a).all() and torch.isfinite(b).all(), "parameter values")
            if key.startswith(("cnn_heads.", "hgnn_heads.")):
                need(torch.equal(a, b), "inactive auxiliary head changed")
            avg = ((a.double() + b.double()) * 0.5).to(b.dtype)
            changed += torch.count_nonzero(avg != b).item()
            expected[key] = avg
        else:
            expected[key] = b
    need(changed > 0, "average did not change any parameter")
    model.load_state_dict(expected, strict=True)
    return changed


def verify_replay(saved, replay):
    max_diff = 0.
    for n in NAMES:
        for phase in ("train", "val"):
            old, new = saved[n][phase], replay[n][phase]
            need(set(old) == set(new) == {"fused"}, "trained endpoint")
            a, b = old["fused"], new["fused"]
            need(a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all() and
                 torch.equal(a.argmax(1), b.argmax(1)), f"frozen decisions changed in {n}/{phase}")
            max_diff = max(max_diff, float((a-b).abs().max()))
    return max_diff


def confusion(item, phase, p):
    truth = item[phase + "_samples_gt"].reshape(-1).long()
    truth = truth[truth > 0] - 1
    c = item["class_num"]
    need(p.shape == (len(truth), c) and torch.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 and
         torch.allclose(p.sum(1), torch.ones_like(p[:,0]), atol=2e-6, rtol=0), "invalid scored probabilities")
    return torch.bincount(truth*c + p.argmax(1), minlength=c*c).reshape(c, c)


def metrics(cm):
    support = cm.sum(1)
    need((support > 0).all(), "unsupported class")
    recall = 100 * cm.diag().double() / support
    return dict(support=support.tolist(), confusion=cm.tolist(), recall=recall.tolist(),
                oa=100 * cm.diag().sum().item() / support.sum().item(), aa=float(recall.mean()))


def run_case(case, review, root, items, moved, counts, out):
    rt = SupervisionRuntime("x_residual", "primary_only")
    checked = ("primary.pt", "primary.pt.json", RAW_EARLY, RAW_FINAL, "selected-probabilities.pt",
               "history.json", "result.json")
    need(Path(case["out"]).resolve() == root.resolve() and review["name"] == case["name"] and
         review["updates"] == review["selected_step"] == 1503 and not review["test_scoring"], "case identity")
    for name in checked:
        check_file(root / name, review["artifacts"][name])
    result = read(root / "result.json")
    history = read(root / "history.json")
    need(result["settings"] == case["settings"] and result["optimizer_steps"] == result["selected_step"] == 1503
         and result["start_code"]["commit"] == SOURCE and not result["test_scoring"] and
         [r["step"] for r in history] == list(range(3, 1504, 30)) and first_maximum(history)["step"] == 1503,
         "training provenance or first maximum")
    source = rt.load_selected(root/"primary.pt", items, root/RAW_FINAL, device="cuda")
    source_id = state_digest(source)
    original, base = rt.validation_snapshot(source, moved)
    saved = weights(root/"selected-probabilities.pt")
    replay_error = verify_replay(saved, base)
    need(source_id == state_digest(source), "source mutated by replay")
    early, final = weights(root/RAW_EARLY), weights(root/RAW_FINAL)
    model = source.cpu()
    for name, value in model.named_parameters():
        need(torch.equal(value.detach(), final[name]), "selected parameters differ from the final raw state")
    changed = average_parameters(model, early, final)
    model.cuda().eval()
    candidate, calibration = validation_candidate(model, moved, out/"raw-average.pt")
    candidate_id = state_digest(candidate)
    pins = {name:review["artifacts"][name] for name in checked}
    candidate.training_config["m4s2_average"] = dict(seed=case["seed"], producer=SOURCE, weights=[.5,.5],
            steps=[1473,1503], raw_sha256=[pins[RAW_EARLY],pins[RAW_FINAL]], raw_average_sha256=hash_file(out/"raw-average.pt"))
    save_model_checkpoint(candidate, out/"candidate.pt")
    restored = rt.load_selected(out/"candidate.pt", items, out/"raw-average.pt", device="cuda")
    need(state_digest(restored) == candidate_id == calibration["state_sha256"] and calibration["optimizer_updates"] == 0,
         "candidate restore or calibration")
    _, cand = rt.validation_snapshot(restored, moved)
    need(state_digest(restored) == candidate_id, "candidate changed during inference")
    tables = {}
    decisions = {}
    for n in NAMES:
        tables[n] = {}
        decisions[n] = {}
        for phase in ("train", "val"):
            decisions[n][phase] = {}
            for arm, probs in (("source",base),("candidate",cand)):
                decisions[n][phase][arm] = probs[n][phase]["fused"].argmax(1)
                table = metrics(confusion(items[n], phase, probs[n][phase]["fused"]))
                if phase == "train":
                    need(table["support"] == counts[n], "frozen training counts")
                if arm == "source":
                    need(table["confusion"] == original["metrics"][n][phase]["fused"]["confusion"] ==
                         result["selected_validation"]["metrics"][n][phase]["fused"]["confusion"], "source confusion")
                tables[n].setdefault(phase,{})[arm] = table
    for name in checked:
        check_file(root / name, pins[name])
    torch.save(decisions, out/"development-decisions.pt")
    return dict(seed=case["seed"], source_state=source_id, candidate_state=candidate_id,
                decision_file_sha256=hash_file(out/"development-decisions.pt"),
                input_artifacts=pins, max_source_probability_abs_diff=replay_error, baseline_decision_mismatches=0,
                changed_parameter_elements=changed, raw_average_sha256=hash_file(out/"raw-average.pt"),
                candidate_file_sha256=hash_file(out/"candidate.pt"), optimizer_updates=0, tables=tables)


def decision(rows):
    need([r["seed"] for r in rows] == list(SEEDS), "all three paired seeds")
    def val(row, name, arm):
        return row["tables"][name]["val"][arm]
    macro = {arm:[mean(val(r,n,arm)["oa"] for n in NAMES) for r in rows] for arm in ("source","candidate")}
    delta = [b-a for a,b in zip(macro["source"], macro["candidate"])]
    checks = {"mean_macro_gain": mean(delta)>0, "positive_seeds": sum(d>0 for d in delta)>=2}
    guards = {}
    for n in NAMES:
        aa = mean(val(r,n,"candidate")["aa"] - val(r,n,"source")["aa"] for r in rows)
        oa = mean(val(r,n,"candidate")["oa"] - val(r,n,"source")["oa"] for r in rows)
        checks[n + "/aa"] = aa >= -.5 - 1e-12
        if n == "whu-honghu":
            checks[n + "/oa"] = oa >= -.5 - 1e-12
        counts = rows[0]["tables"][n]["train"]["source"]["support"]
        recalls = [mean(val(r,n,"candidate")["recall"][k] - val(r,n,"source")["recall"][k] for r in rows)
                   for k in range(len(counts))]
        for k, count in enumerate(counts):
            if count <= 25:
                checks[f"{n}/class-{k+1}"] = recalls[k] >= -2 - 1e-12
        guards[n] = dict(oa_delta_pp=oa, aa_delta_pp=aa, recall_delta_pp=recalls, train_count=counts)
    return dict(macro_oa_percent=macro, macro_mean={k:mean(v) for k,v in macro.items()},
                macro_sample_sd={k:stdev(v) for k,v in macro.items()}, delta_pp=delta, mean_delta_pp=mean(delta),
                sample_sd_delta_pp=stdev(delta), checks=checks, guards=guards, admitted=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    for name in ("batch","prepared","out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    code = code_snapshot()
    need(training_container_kind() == "lxc" and not code["dirty"] and code["commit"] == args.expected_commit,
         "authorized clean LXC checkout")
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and torch.cuda.device_count() == 1,
         "one CUDA device and registered workspace")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    check_file(args.batch/"launch.json", LAUNCH)
    launch = read(args.batch/"launch.json")
    source = launch["code"]
    need(source["commit"] == SOURCE and all(code["files"].get(n) == h for n,h in source["files"].items()),
         "producer source files")
    need(Path(launch["prepared"]).resolve() == args.prepared.resolve(), "prepared path")
    items = development_items(args.prepared)
    need(graph_binding(items) == launch["provenance"]["m4_graph_binding"], "frozen graphs")
    moved = {n:{k:(v.cuda() if torch.is_tensor(v) else v) for k,v in item.items()} for n,item in items.items()}
    out = external_directory(args.out)
    need(not any(out.is_relative_to(p.resolve()) for p in (args.batch,args.prepared,Path(launch["data_root"]))),
         "output must be outside frozen inputs")
    out.mkdir(mode=0o700)
    rows = []
    review_pins = read(Path(__file__).with_name("review-pins.json"))
    for seed in SEEDS:
        case = select_case(launch, source, EXPECTED, "x_residual", "primary_only", seed)
        review_path = args.batch/"reviews"/(case["name"]+".json")
        check_file(review_path, review_pins[str(seed)])
        case_out = out/str(seed)
        case_out.mkdir()
        row = run_case(case, read(review_path), args.batch/"cases"/case["name"], items, moved,
                       launch["train_class_counts"], case_out)
        write_json(case_out/"evaluation.json", row)
        rows.append(row)
    require_frozen_code(code)
    check_file(args.batch/"launch.json", LAUNCH)
    summary = dict(consumer_commit=code["commit"], source_commit=SOURCE, launch_sha256=LAUNCH,
                   prepared_sha256=PREPARED, review_sha256=review_pins, seeds=list(SEEDS), development_only=True,
                   test_label_reads=0, query_label_reads=0, additional_optimizer_updates=0,
                   case_sha256={str(s):hash_file(out/str(s)/"evaluation.json") for s in SEEDS},
                   **decision(rows))
    write_json(out/"summary.json", summary)


if __name__ == "__main__":
    main()
