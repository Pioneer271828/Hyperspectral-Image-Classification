"""Resume the pinned HongHu development producer at committed call boundaries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


PRODUCER = "92c8bd250381049c62a82e53397d5b15e508f112"
AUDIT_FILES = ("audit.json", "step120_views.json", "affine_freeze_audit.json")


def pending(stops, cursor, folder):
    if cursor not in (0, *stops):
        raise ValueError("Unregistered worker boundary")
    completed = (folder / "completed-resume.json").is_file()
    audits = [(folder / name).is_file() for name in AUDIT_FILES]
    missing_snapshot = not (folder / "step30_front_bn.pt").is_file()
    if cursor > 30 and missing_snapshot:
        raise ValueError("Missing original step-30 buffer and affine snapshot")
    if cursor < stops[-1] and (completed or any(audits) or (folder / "result.json").exists()):
        raise ValueError("Terminal evidence precedes its committed update")
    if cursor == stops[-1] and not (folder / "result.json").is_file():
        raise ValueError("Missing committed terminal result")
    if any(audits) and not completed:
        raise ValueError("Audit precedes completed resume")
    work = [("advance", stop) for stop in stops if stop > cursor]
    if cursor == 30 and missing_snapshot:
        work.insert(0, ("snapshot", None))
    if not completed:
        work.append(("completed", None))
    if not all(audits):
        work.append(("audit", None))
    return work


def worker(module, root, path, pin, case, operation, until, lock):
    args = [sys.executable, "-B", str(Path(module.__file__)), "worker",
            "--expected-commit", PRODUCER, "--scope", str(path), "--scope-sha256", pin,
            "--case", case["id"], "--operation", operation]
    if until is not None:
        args += ["--until", str(until)]
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES=case["physical_uuid"], CUBLAS_WORKSPACE_CONFIG=module.device.WORKSPACE,
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.NamedTemporaryFile(dir=path.parent / "logs", prefix=f"resume-{case['id']}-{operation}-",
                                     suffix=".log", delete=False) as stream:
        # If the controller exits, the live worker must retain the physical GPU lease.
        subprocess.run(args, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       pass_fds=(lock.fileno(),), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer-checkout", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--scope-sha256", required=True)
    args = parser.parse_args()
    root = args.producer_checkout.resolve(strict=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "-uall"])
    if head != PRODUCER or dirty:
        raise ValueError("Expected the clean, original production checkout")
    sys.path.insert(0, str(root))
    from scripts import run_wp05_honghu_domainbn_dev_real as module

    path, pin = args.scope.resolve(strict=True), args.scope_sha256
    code = module.code_snapshot()
    scope, _ = module._load_dev_scope(path, pin, code)
    gpu, = scope["gpus"]
    if not (path == Path(scope["fit"]["execution"]) / "scope.json"
            and scope["development_only_diagnostic"] is True and scope["synthetic"] is False
            and scope["independent_confirmation_units"] == 0
            and all(case["physical_uuid"] == gpu for case in scope["cases"])):
        raise ValueError("Expected the original single-device development run")
    updates = 0
    with module.device.lease(module._slot_lock_path(gpu)) as lock:
        module.batch.check_pins(scope["protected_files"])
        summary = path.parent / "summary.json"
        for case in scope["cases"]:
            folder = path.parent / "cases" / case["id"]
            cursor, _ = module.audit.ledger(folder, case, pin, stops=module.STOPS)
            work = pending(module.STOPS, cursor, folder)
            if work and summary.exists():
                raise ValueError("Pre-existing summary with incomplete case evidence")
            for operation, until in work:
                if operation == "snapshot":
                    state = module.torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
                    if state["cursor"] != 30 or state["runtime"]["case"] != case:
                        raise ValueError("Recovery requires the committed step-30 state")
                    snapshot = module._front_bn_param_snapshot(state["model"], module.guarded.SCENE)
                    with tempfile.NamedTemporaryFile(dir=folder) as stream:
                        module.torch.save(snapshot, stream)
                        stream.flush()
                        os.link(stream.name, folder / "step30_front_bn.pt")
                    continue
                worker(module, root, path, pin, case, operation, until, lock)
                if operation == "advance":
                    updates += until - cursor
                    cursor = until
        if not summary.exists():
            module.summarize(path, pin, code)
        value = json.loads(summary.read_text())
        if (value["scope_sha256"], value["commit"], value["total_real_optimizer_updates"],
            value["independent_confirmation_units"]) != (pin, PRODUCER, 720, 0):
            raise ValueError("Summary differs from the registered run")
        module.require_frozen_code(code)
        print(json.dumps({"new_optimizer_updates": updates, "scope_sha256": pin,
                          "summary_sha256": module.hash_file(summary)}))


if __name__ == "__main__":
    main()
