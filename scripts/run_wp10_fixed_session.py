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
    def __init__(self, source, capsule, proof_dir, references, rule):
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
            attestation = read_json(path, pin)
            if attestation["variant"] != arm or attestation["tested_commit"] != code["commit"] or attestation["status"] != "passed":
                raise ValueError("Original variant-specific qualification required")
            self.proofs[arm] = str(path), pin
        anchors = read_json(references, rule["prior_cuda_endpoint_hashes"])
        self.anchors = {arm: anchors[arm] for arm in rule["arms"]}
        self.capsule, self.rule, self.code = capsule, rule, code
        self.deployment, self.torch, self.tensor_hash = deployment, torch, tensor_hash
        self.source, self.require_frozen_code = source, require_frozen_code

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
        check_started = perf_counter_ns()
        receipt = read_json(destination / "receipt.json")
        prediction = destination / "predictions.pt"
        if sha256(prediction.read_bytes()).hexdigest() != receipt["predictions_sha256"]:
            raise ValueError("Published prediction bytes changed")
        values = self.torch.load(prediction, map_location="cpu", weights_only=True)
        heads = [dict(zip(self.deployment.HEADS, map(self.tensor_hash, row), strict=True)) for row in values]
        selected = "budget-fp32" if receipt["executed"] == "fp32" else receipt["cuda_pointwise_variant"]
        if selected != arm and (selected != "budget-fp32" or proof is None or receipt["reason"] not in (
                "cuda_pointwise_execution_failed", "cuda_pointwise_unavailable")):
            raise ValueError("Unexpected precision route or fallback")
        if (receipt["tested_commit"] != self.code["commit"] or receipt["requested"] != request
                or receipt["source_plan_sha256"] != self.rule["plan_sha256"]
                or receipt["selected_weight_sha256"] != self.rule["weights"][receipt["executed"]]
                or receipt["partition"] != "native" or receipt["arithmetic"]["physical_uuid"] != self.rule["gpu"]):
            raise ValueError("The producer left the fixed deployment contract")
        if (receipt["counts"]["full_calls"] != 5 or receipt["counts"]["graph_builds"] != 5
                or receipt["counts"]["light_calls"] or receipt["counts"]["graph_reuses"]
                or any(receipt[key] for key in ("calibration_updates", "optimizer_updates", "query_reads", "label_reads"))
                or heads != self.anchors[selected]):
            raise ValueError("Unqualified or changed output cannot be published")
        if selected != "budget-fp32" and receipt["cuda_pointwise_proof_sha256"] != proof[1]:
            raise ValueError("The executed precision requires the original proof digest")
        return dict(producer=receipt, selected=selected, head_hashes=heads, verification_ms=elapsed(check_started))


def publish_scan(producer, arm, out, seq):
    """Expose one complete five-tile result after the original guard and replay."""
    started = perf_counter_ns()
    final = out / f"scan-{seq:06}"
    if final.exists():
        raise FileExistsError(final)
    with TemporaryDirectory(prefix=".scan-", dir=out) as name:
        stage = Path(name) / "result"
        data = producer.run(stage, arm)
        staged_ms = elapsed(started)
        stage.rename(final)
    return dict(seq=seq, arm=arm, staged_ms=staged_ms, published_ms=elapsed(started), **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--proof-dir", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--arm", choices=("budget-fp32", "reference", "optimized"), required=True)
    parser.add_argument("--lease-fd", type=int, help="Inherited shared lease descriptor for a coordinated scan")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter_ns()
    verify_checkout(ROOT, args.expected_commit)
    source, capsule, out = args.producer.resolve(strict=True), args.capsule.resolve(strict=True), args.out.resolve()
    if not out.is_relative_to("/dev/shm") or any(out.is_relative_to(p) for p in (ROOT, capsule, source)):
        raise ValueError("Run in a fresh LXC memory directory outside either checkout and the capsule")
    rule = read_json(CONTRACT)
    producer = QualifiedProducer(source, capsule, args.proof_dir.resolve(strict=True), args.references.resolve(strict=True), rule)
    from transfer.shared_gpu_lease import physical_lease
    count = 0
    with physical_lease(rule["gpu"], args.lease_fd):
        producer.require_physical_device()
        out.mkdir()
        emit(dict(event="ready", commit=args.expected_commit, producer=producer.code["commit"], arm=args.arm,
                  startup_ms=elapsed(started), observations_sha256=rule["observations_sha256"], gpu=rule["gpu"]))
        for line in sys.stdin:
            seq = accept(line, count)
            emit(dict(event="scan", **publish_scan(producer, args.arm, out, seq)))
            count += 1
        producer.require_frozen_code(producer.code)
        verify_checkout(ROOT, args.expected_commit)
    emit(dict(event="eof", completed_scans=count, labels_read=0, optimizer_updates=0, query_reads=0))


if __name__ == "__main__":
    main()
