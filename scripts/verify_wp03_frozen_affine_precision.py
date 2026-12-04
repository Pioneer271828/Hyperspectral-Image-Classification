"""Reopen the approved K10 folded heads with FP32 storage and FP64 accumulation."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.nn.functional as F

from research_runtime import code_snapshot, external_directory, require_frozen_code, write_json


SCHEMA = "wp03_frozen_affine_fp32_storage_fp64_accum_v1"
CLASSES = {"paviaU": 9, "xuzhou": 9, "whu-honghu": 22}
SEEDS = (64, 512, 2048)
SPLITS = (512, 2048)
PINS = {
    "registration.json": "ba3ef2f3099cb6c1f87d696abf005f387dddea03bdf0ef2a6f63448e08aa2aaa",
    "capture.json": "32895f96a52090fe5fa7d54217c5307cf7e9a221350fd6eae437783b2f7d67bc",
    "fit.json": "805f5134885865976894a550e845f9dfacf5320f2e92c5d7481ef61e4724809a",
    "deploy.json": "072a2c69ae8976947b173f9409e6fbe18c1db286478ccd706f66913d051f9b59",
}
RTOL, ATOL = 1e-5, 1e-6


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, sha):
    require(path.is_file() and not path.is_symlink(), "Expected a pinned regular file")
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == sha, "Frozen file SHA-256 differs")
    return content


def tensor_pack(content):
    return torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)


def binding(capture):
    role, scene, seed, split = (capture[k] for k in ("role", "scene", "seed", "split"))
    require(scene in CLASSES and seed in SEEDS and split in SPLITS and role == f"{scene}-{seed}-{split}",
            "Foreign frozen model or development split")
    return dict(role=role, state=capture["frozen"], features=capture["capture_sha256"], width=64,
                feature_axis="native_0.8_fused_64", classes=list(range(1, CLASSES[scene]+1)))


def checked_coefficients(state, classes, dtype):
    require(set(state) == {"weight", "bias"}, "Expected exactly one affine weight and bias")
    for name, shape in (("weight", (classes,64)), ("bias", (classes,))):
        value = state[name]
        require(torch.is_tensor(value) and tuple(value.shape) == shape and value.dtype == dtype
                and value.device.type == "cpu" and bool(torch.isfinite(value).all()), "Invalid affine tensor")
    return state["weight"], state["bias"]


class FoldedHead:
    def __init__(self, state, artifact_binding, expected_binding):
        require(artifact_binding == expected_binding and artifact_binding["feature_axis"] == "native_0.8_fused_64"
                and artifact_binding["width"] == 64, "Frozen endpoint, roles, class axis or feature basis differ")
        classes = artifact_binding["classes"]
        require(classes == list(range(1, len(classes)+1)) and len(classes) in (9,22), "Foreign class dictionary")
        w,b = checked_coefficients(state, len(classes), torch.float32)
        self.weight, self.bias = w.double(), b.double()

    def __call__(self, features):
        require(features.ndim == 2 and features.shape[1] == 64 and features.dtype == torch.float32
                and features.device.type == "cpu" and bool(torch.isfinite(features).all()),
                "Expected finite native FP32 features")
        return F.linear(features.double(), self.weight, self.bias).float()


def accepted(root):
    reg, cap, fit, _ = (json.loads(pinned(root/n, sha)) for n,sha in PINS.items())
    require(reg["primary"] == "standardized support-only same-capacity linear refit"
            and reg["end_step_fixed"] and not reg["development_selection"] and reg["steps"] == 500
            and not reg["query_access"] and not reg["raw_gt_access"]
            and not cap["query_access"] and not fit["query_access"]
            and cap["backbone_updates"] == fit["backbone_updates"] == 0
            and not fit["dev_selection"], "Wrong frozen readout contract")
    captures = {r["role"]: r for r in cap["rows"]}
    fitted = {r["role"]: r["arms"]["standardized"] for r in fit["rows"]}
    require(set(captures) == set(fitted)
            == {f"{scene}-{seed}-{split}" for scene in CLASSES for seed in SEEDS for split in SPLITS},
            "Missing or foreign frozen endpoints")
    return captures, fitted, {"capture_seconds": cap["seconds"], "prior_fit_seconds": fit["seconds"],
                              "prior_fit_updates": fit["head_updates"], "historical_deploy_pin": PINS["deploy.json"]}


def export(root, out):
    captures, fitted, _ = accepted(root)
    out.mkdir()
    roles = {}
    for role,row in sorted(captures.items()):
        frozen = fitted[role]
        require(frozen["updates"] == 500, "Historical fit update count differs")
        sha = frozen["deploy_sha256"]
        payload = pinned(root/f"{role}-standardized.pt", sha)
        bind = binding(row)
        checked_coefficients(tensor_pack(payload), len(bind["classes"]), torch.float32)
        (out/f"{role}.pt").write_bytes(payload)
        roles[role] = dict(binding=bind, state_sha256=sha)
    write_json(out/"manifest.json", dict(schema=SCHEMA, backend="cpu_linear_fp64_cast_fp32", inputs=PINS, roles=roles))


def explicit_logits(features, ref):
    norm = ref["norm"]
    exponent = norm["working_exponent"]
    working_scale = torch.ldexp(norm["scale"], -exponent)
    transformed = ((torch.ldexp(features.double(), -exponent)-norm["anchor"])-norm["center_offset"])/working_scale
    return F.linear(transformed, ref["weight"], ref["bias"])


def error(actual, expected):
    require(actual.shape == expected.shape and bool(torch.isfinite(actual).all())
            and bool(torch.isfinite(expected).all()), "Logit shape or finiteness differs")
    value = actual.double()
    delta = (value-expected).abs()
    return dict(count=delta.numel(), outliers=int((delta > ATOL+RTOL*expected.abs()).sum()),
                max_abs=float(delta.max()), decisions_changed=int((value.argmax(1)!=expected.argmax(1)).sum()))


def class_panel(labels, original, corrected, count):
    require(labels.shape == (5*count,) and labels.dtype == torch.int64
            and bool(((labels>=0)&(labels<count)).all())
            and labels.bincount(minlength=count).tolist() == [5]*count, "Development denominator differs")
    before, after = original.argmax(1), corrected.argmax(1)
    old, new = before==labels, after==labels
    rows = []
    for index in range(count):
        where = labels==index
        rows.append(dict(class_id=index+1, n=5, original=int((where&old).sum()),
                         folded=int((where&new).sum()), corrected=int((where&~old&new).sum()),
                         harmed=int((where&old&~new).sum())))
    return rows


def time_head(action):
    for _ in range(10):
        action()
    times = []
    for _ in range(7):
        t = perf_counter_ns()
        for _ in range(100):
            action()
        times.append((perf_counter_ns()-t)/100_000)
    return median(times)


@torch.inference_mode()
def verify(root, capsule, sha):
    captures, fitted, prior_cost = accepted(root)
    manifest = json.loads(pinned(capsule/"manifest.json", sha))
    require(manifest["schema"] == SCHEMA and manifest["backend"] == "cpu_linear_fp64_cast_fp32"
            and manifest["inputs"] == PINS and set(manifest["roles"]) == set(captures), "Unknown exported head set")
    result = []
    for role,row in sorted(captures.items()):
        bind = binding(row)
        classes = len(bind["classes"])
        claim = manifest["roles"][role]
        req = fitted[role]
        require(claim["state_sha256"] == req["deploy_sha256"] and claim["binding"] == bind,
                "Exported readout does not bind the exact endpoint")
        state = tensor_pack(pinned(capsule/f"{role}.pt", claim["state_sha256"]))
        candidate = FoldedHead(state, claim["binding"], bind)
        pack = tensor_pack(pinned(root/f"{role}-features.pt", bind["features"]))
        require(pack["frozen_state"] == bind["state"] and set(pack["fused"]) == {"train","val"},
                "Stored features have a different endpoint or role")
        ref = tensor_pack(pinned(root/f"{role}-standardized-reference.pt", req["reference_sha256"]))
        w,b = checked_coefficients(state, classes, torch.float32)
        original_w, original_b = checked_coefficients(pack["head"], classes, torch.float32)
        phases = {}
        head_gain = {}
        for part,num in (("train",10),("val",5)):
            x = pack["fused"][part]
            require(x.shape == (num*classes, 64) and x.dtype == torch.float32,
                    "Captured feature axis or support denominator differs")
            expected = explicit_logits(x, ref)
            full_fold = F.linear(x.double(), ref["folded_weight"], ref["folded_bias"])
            rounded_coefficients = F.linear(x.double(), candidate.weight, candidate.bias)
            stored_fp32 = F.linear(x, w, b)
            actual = candidate(x)
            phases[part] = dict(exact_coefficients=error(full_fold,expected),
                                coefficient_rounding=error(rounded_coefficients,expected),
                                native_fp32_cpu=error(stored_fp32,expected), candidate=error(actual,expected))
            require(torch.allclose(full_fold, expected, atol=1e-12, rtol=1e-12), "Historical FP64 folding differs")
            if part == "val":
                original = pack["original_logits"]
                fallback = F.linear(x, original_w, original_b)
                head_gain = dict(native_reload=error(fallback, original.double()),
                                 class_panel=class_panel(pack["labels"]["val"],original,actual,classes))
        timings = dict(native_head_cpu_us=time_head(lambda: F.linear(x, original_w, original_b)),
                       candidate_head_cpu_us=time_head(lambda: candidate(x)))
        result.append(dict(role=role, phases=phases, **head_gain, **timings, parameters=classes*65,
                           serialized_coefficients_bytes=4*classes*65, loaded_candidate_coefficients_bytes=8*classes*65))
    return {"phase": "frozen_head_arithmetic_only", "rows": result, "historical_cost": prior_cost,
            "new_model_updates": 0, "new_head_updates": 0, "backbone_forwards": 0, "query": 0, "gt": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--source", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("export")
    create.add_argument("out", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("capsule", type=Path)
    check.add_argument("sha256")
    check.add_argument("report", type=Path)
    args = parser.parse_args()
    code = code_snapshot()
    require(code["commit"] == args.expected_commit, "Expected frozen reader SHA differs")
    require_frozen_code(code)
    torch.set_num_threads(1)
    if args.command == "export":
        export(args.source, external_directory(args.out))
    else:
        out = external_directory(args.report)
        require(not out.exists(), "Use a fresh report destination")
        write_json(out, {**verify(args.source, args.capsule, args.sha256), "commit": code["commit"]})


if __name__ == "__main__":
    main()
