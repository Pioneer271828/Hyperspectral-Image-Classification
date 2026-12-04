"""Serve repeated exact WP10 scans through the existing qualified executable."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs/references/wp10-fixed-precision-session.json"


def read_json(path, digest=None):
    data = path.read_bytes()
    if digest is not None and sha256(data).hexdigest() != digest:
        raise ValueError("Fingerprint differs from the frozen WP10 session")
    return json.loads(data)


def git(path, *command):
    return subprocess.check_output(["git", "-C", str(path), *command], text=True).strip()


def verify_checkout(path, expected):
    if git(path, "rev-parse", "HEAD") != expected or git(path, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("The expected clean Linux checkout is required")


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def accept(line, sequence):
    value = json.loads(line)
    if not isinstance(value, dict) or set(value) != {"seq"} or type(value["seq"]) is not int or value["seq"] != sequence:
        raise ValueError("Use the next consecutive scan ordinal")
    return sequence


def emit(record):
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


class QualifiedProducer:
    def __init__(self, source, capsule, proof_dir, references, rule, *, check_startup_proofs=True):
        verify_checkout(source, rule["source_commit"])
        # Import the original executable from its own pinned, unchanged checkout.
        sys.path.insert(0, str(source))
        import torch
        from inference import wp10_precision_deployment as deployment
        from research_runtime import ROOT as LEGACY_ROOT, code_snapshot, require_frozen_code, tensor_hash
        from transfer.container_runtime import training_container_kind

        if LEGACY_ROOT.resolve() != source or training_container_kind() != "lxc":
            raise ValueError("Use the authorized LXC and the original executable")
        torch.set_num_threads(1)
        code = code_snapshot()
        require_frozen_code(code)
        if code["commit"] != rule["source_commit"] or code["source_hash"] != rule["source_hash"]:
            raise ValueError("Historical proof source differs")
        _, plan = deployment.read_source(capsule / "source-plan.json", rule["plan_sha256"])
        if (plan["resident_inputs"]["sha256"] != rule["observations_sha256"]
                or {name: plan["packages"][name]["weights"]["sha256"] for name in rule["weights"]} != rule["weights"]):
            raise ValueError("The original input or model differs")
        self.proofs = {}
        for arm, pin in rule["proofs"].items():
            path = proof_dir / f"qualification-{arm}.json"
            if check_startup_proofs:
                self.check_proof(arm, path, pin, code["commit"])
            self.proofs[arm] = str(path), pin
        anchors = read_json(references, rule["prior_cuda_endpoint_hashes"])
        self.anchors = {arm: anchors[arm] for arm in rule["arms"]}
        self.capsule, self.rule, self.code = capsule, rule, code
        self.deployment, self.torch, self.tensor_hash = deployment, torch, tensor_hash
        self.source, self.require_frozen_code = source, require_frozen_code

    @staticmethod
    def check_proof(arm, path, pin, commit):
        attestation = read_json(path, pin)
        if (attestation["variant"] != arm or attestation["tested_commit"] != commit
                or attestation["status"] != "passed"):
            raise ValueError("Original variant-specific qualification required")

    def require_physical_device(self):
        gpu = self.rule["gpu"]
        torch = self.torch
        if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Expose only the original qualified physical GPU")
        actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
        if actual != gpu.removeprefix("GPU-"):
            raise ValueError("The actual CUDA device differs from the physical lease")

    def run(self, destination, arm):
        request = "fp32" if arm == "budget-fp32" else "qat-first"
        proof = self.proofs.get(arm)
        self.deployment.execute(self.capsule, self.rule["plan_sha256"], destination, self.code,
                                requested=request, partition="native", gpu=self.rule["gpu"],
                                cuda_pointwise_proof=proof, cuda_pointwise_variant=arm if proof else "reference")
        return self.check_scan(destination, arm, request, proof, (
            "cuda_pointwise_execution_failed", "cuda_pointwise_unavailable"))

    def check_scan(self, destination, arm, request, proof, fallback_reasons):
        check_started = perf_counter_ns()
        receipt = read_json(destination / "receipt.json")
        prediction = destination / "predictions.pt"
        if sha256(prediction.read_bytes()).hexdigest() != receipt["predictions_sha256"]:
            raise ValueError("Published prediction bytes changed")
        values = self.torch.load(prediction, map_location="cpu", weights_only=True)
        heads = [dict(zip(self.deployment.HEADS, map(self.tensor_hash, row), strict=True)) for row in values]
        selected = "budget-fp32" if receipt["executed"] == "fp32" else receipt["cuda_pointwise_variant"]
        if selected != arm and (selected != "budget-fp32" or receipt["reason"] not in fallback_reasons):
            raise ValueError("Unexpected precision route or fallback")
        if (receipt["tested_commit"] != self.code["commit"] or receipt["requested"] != request
                or receipt["source_plan_sha256"] != self.rule["plan_sha256"]
                or receipt["selected_weight_sha256"] != self.rule["weights"][receipt["executed"]]
                or receipt["partition"] != "native" or receipt["arithmetic"]["physical_uuid"] != self.rule["gpu"]):
            raise ValueError("The producer left the fixed deployment contract")
        cache = receipt.get("resident", {}).get("graph_cache")
        graph_counts = receipt["counts"]["graph_builds"], receipt["counts"]["graph_reuses"]
        allowed = {(5, 0)}
        if cache is not None:
            if (cache["policy"] != "bounded-frozen" or cache["tiles"] != 5 or cache["capacity"] != 5
                    or receipt.get("fallback_kind") is not None or cache["tensor_bytes"] <= 0):
                raise ValueError("Invalid frozen graph cache receipt")
            allowed.add((0, 5))
        if (receipt["counts"]["full_calls"] != 5 or graph_counts not in allowed
                or receipt["counts"]["light_calls"]
                or any(receipt[key] for key in ("calibration_updates", "optimizer_updates", "query_reads", "label_reads"))
                or heads != self.anchors[selected]):
            raise ValueError("Unqualified or changed output cannot be published")
        if selected != "budget-fp32" and receipt["cuda_pointwise_proof_sha256"] != proof[1]:
            raise ValueError("The executed precision requires the original proof digest")
        return dict(producer=receipt, selected=selected, head_hashes=heads, verification_ms=elapsed(check_started))


def publish_scan(producer, arm, out, seq, *, verify=None):
    """Expose one complete five-tile result after the original guard and replay."""
    try:
        return _publish_scan(producer, arm, out, seq, verify=verify)
    except Exception:
        if hasattr(producer, "invalidate"):
            producer.invalidate()
        raise


def _publish_scan(producer, arm, out, seq, *, verify):
    started = perf_counter_ns()
    final = out / f"scan-{seq:06}"
    if final.exists() or final.is_symlink():
        raise FileExistsError(final)
    if verify is not None:
        verify()
    admission_ms = elapsed(started)
    with TemporaryDirectory(prefix=".scan-", dir=out) as name:
        stage = Path(name) / "result"
        data = producer.run(stage, arm)
        staged_ms = elapsed(started)
        before_commit = perf_counter_ns()
        if verify is not None:
            verify()
        precommit_ms = elapsed(before_commit)
        if final.exists() or final.is_symlink():
            raise FileExistsError(final)
        stage.rename(final)
    return dict(seq=seq, arm=arm, staged_ms=staged_ms, published_ms=elapsed(started),
                transaction_admission_ms=admission_ms, precommit_source_ms=precommit_ms, **data)


def main():
    if __package__:
        from .wp10_frozen_graph_cache import GRAPH_POLICIES
        from .wp10_nvml_telemetry import worker_telemetry
    else:
        from wp10_frozen_graph_cache import GRAPH_POLICIES
        from wp10_nvml_telemetry import worker_telemetry

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--proof-dir", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--arm", choices=("budget-fp32", "reference", "optimized", "qat-both", "ternary"),
                        default="budget-fp32")
    parser.add_argument("--session-mode", choices=("per-scan", "resident"), default="per-scan")
    parser.add_argument("--graph-cache", choices=GRAPH_POLICIES, default="rebuild")
    parser.add_argument("--telemetry", choices=("nvidia-smi", "nvml"), help="Measure the three resident snapshots")
    parser.add_argument("--lease-fd", type=int, help="Inherited shared lease descriptor for a coordinated scan")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.telemetry and args.session_mode != "resident":
        parser.error("Telemetry comparison requires the resident worker")
    if args.session_mode == "per-scan" and args.arm in ("qat-both", "ternary"):
        parser.error("Use the explicit resident mode to request an unqualified precision")
    if args.graph_cache != "rebuild" and (args.session_mode != "resident" or args.arm in ("qat-both", "ternary")):
        parser.error("Frozen graph replay requires an explicit qualified resident arm")
    started = perf_counter_ns()
    verify_checkout(ROOT, args.expected_commit)
    source, capsule, out = args.producer.resolve(strict=True), args.capsule.resolve(strict=True), args.out.resolve()
    if not out.is_relative_to("/dev/shm") or any(out.is_relative_to(p) for p in (ROOT, capsule, source)):
        raise ValueError("Run in a fresh LXC memory directory outside either checkout and the capsule")
    rule = read_json(CONTRACT)
    producer = QualifiedProducer(source, capsule, args.proof_dir.resolve(strict=True), args.references.resolve(strict=True),
                                 rule, check_startup_proofs=args.session_mode == "per-scan")
    from transfer.shared_gpu_lease import physical_lease
    runner = producer
    if args.session_mode == "resident":
        if __package__:
            from .wp10_resident_precision import ResidentPrecision
        else:
            from wp10_resident_precision import ResidentPrecision
        runner = ResidentPrecision(producer, args.arm, graph_cache=args.graph_cache)

    def verify_transaction_source():
        verify_checkout(ROOT, args.expected_commit)
        verify_checkout(source, rule["source_commit"])
    count = 0
    with physical_lease(rule["gpu"], args.lease_fd), worker_telemetry(producer, args.telemetry) as samples:
        producer.require_physical_device()
        out.mkdir(mode=0o700)
        emit(dict(event="ready", commit=args.expected_commit, producer=producer.code["commit"], arm=args.arm,
                  startup_ms=elapsed(started), observations_sha256=rule["observations_sha256"], gpu=rule["gpu"],
                  session_mode=args.session_mode, graph_cache=args.graph_cache,
                  **({"telemetry": args.telemetry} if samples is not None else {})))
        for line in sys.stdin:
            seq = accept(line, count)
            data = publish_scan(runner, args.arm, out, seq, verify=verify_transaction_source)
            if samples is not None:
                data["telemetry_samples"] = list(samples)
                samples.clear()
            emit(dict(event="scan", **data))
            count += 1
        producer.require_frozen_code(producer.code)
        verify_checkout(ROOT, args.expected_commit)
    emit(dict(event="eof", completed_scans=count, labels_read=0, optimizer_updates=0, query_reads=0))


if __name__ == "__main__":
    main()
