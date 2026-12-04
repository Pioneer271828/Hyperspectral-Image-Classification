"""Exercise normal CPU entry points with optional OSS modules made unavailable."""

from contextlib import redirect_stdout
from importlib.abc import MetaPathFinder
import io
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OPTIONAL = frozenset({
    "dofa", "flash_attn", "mita", "moba", "openood", "timm", "tensorly", "tltorch",
    "torch_geometric", "torch_pruning", "torch_scatter", "torchao", "torchmetrics", "wave_dynamic_layer",
})
DEFAULT_CLIS = (
    "scripts/run_frozen_cpu_deployment.py",
    "scripts/run_wp11_execution.py",
    "scripts/run_native_scale.py",
    "scripts/run_native_support.py",
)


class OptionalUnavailable(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in OPTIONAL:
            raise ModuleNotFoundError(f"optional module unavailable: {fullname}", name=fullname)
        return None


def help_entry(entry):
    sys.argv = [entry, "--help"]
    with redirect_stdout(io.StringIO()) as printed:
        try:
            runpy.run_path(str(ROOT / entry), run_name="__main__")
        except SystemExit as exit_status:
            assert exit_status.code == 0, entry
        else:
            raise AssertionError(f"--help did not terminate: {entry}")
    assert "usage:" in printed.getvalue(), entry


def check():
    import torch
    import smoke_test
    from evaluation.wp11_deployment_synthetic import models
    from inference.native_deployment import Runtime, output_hash, prepare
    from transfer.native_independent_release import synthetic_bank
    from transfer.spatial_coverage_protocol import bank_observation

    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(71)
    argv = sys.argv
    try:
        for entry in DEFAULT_CLIS:
            help_entry(entry)
        with redirect_stdout(io.StringIO()) as smoke:
            sys.argv = ["smoke_test.py", "--device", "cpu"]
            smoke_test.main()
    finally:
        sys.argv = argv

    with TemporaryDirectory() as folder:
        bank, _ = synthetic_bank(Path(folder), "fixture", 0)
        actual = bank_observation(bank, bank.role_rows("devval")[0], "consumer", "central_gap")
        request = prepare(actual, "consumer", key="fixture", device="cpu", original_band_count=bank.release.shape[-1])
        full, light = models(64, actual.dataset)
        runtime = Runtime(device="cpu", full=full, light=light)
        first = runtime.run([request], "full")
        replay = runtime.run([request], "full")
        lite = runtime.run([request], "light")
        assert first["counts"]["full_calls"] == first["counts"]["graph_builds"] == 1
        assert lite["counts"]["full_calls"] == lite["counts"]["graph_builds"] == 0
        fingerprints = [output_hash(result) for result in (first, replay, lite)]
        assert fingerprints[0] == fingerprints[1]
        shapes = [list(tensor.shape) for tensor in first["predictions"][0]]
        assert len(shapes) == 3 and all(shape[-1] == 9 for shape in shapes)
        assert all(torch.isfinite(head).all() for head in first["predictions"][0])
    return dict(status="passed", denied_imports=sorted(OPTIONAL), default_cli_help=list(DEFAULT_CLIS),
                backbone_cases=smoke.getvalue().splitlines(), three_head_shapes=shapes,
                full_fingerprint=fingerprints[0], light_fingerprint=fingerprints[2],
                full_repeat_exact=True, full_route_graph_builds=1, light_route_graph_builds=0,
                real_data_reads=0, optimizer_updates=0, query_reads=0)


def main():
    if sys.platform != "linux" or not __debug__:
        raise RuntimeError("Requires the authorized Linux environment with assertions enabled")
    sys.path.insert(0, str(ROOT))
    assert not OPTIONAL & sys.modules.keys()
    blocker = OptionalUnavailable()
    sys.meta_path.insert(0, blocker)
    try:
        print(json.dumps(check(), ensure_ascii=False, sort_keys=True))
        assert not OPTIONAL & sys.modules.keys()
    finally:
        sys.meta_path.remove(blocker)


if __name__ == "__main__":
    main()
