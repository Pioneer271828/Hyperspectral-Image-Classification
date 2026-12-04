"""WP10 read-only NVML ABI, physical binding and transaction failure checks."""
import ctypes as C
import os
from types import SimpleNamespace

import pytest

from scripts import wp10_nvml_telemetry as telemetry
from scripts.run_wp10_fixed_session import CONTRACT, publish_scan, read_json


GPU = read_json(CONTRACT)["gpu"]


class FakeDriver:
    def __init__(self):
        self.calls = []
        self.failure = None
        self.identity = GPU

    @staticmethod
    def nvmlErrorString(status):
        return b"no permission"

    def __getattr__(self, name):
        def invoke(*args):
            self.calls.append(name)
            if name == self.failure:
                return 4
            if name == "nvmlDeviceGetHandleByUUID":
                assert args[0] == GPU.encode()
                C.cast(args[1], C.POINTER(C.c_void_p))[0] = 27
            elif name == "nvmlDeviceGetUUID":
                assert args[0].value == 27
                args[1].value = self.identity.encode()
            elif name == "nvmlDeviceGetMemoryInfo":
                mem = C.cast(args[1], C.POINTER(telemetry.Memory)).contents
                mem.total, mem.free = 4 << 20, (2 << 20) + 73
            elif name == "nvmlDeviceGetUtilizationRates":
                C.cast(args[1], C.POINTER(telemetry.Utilization)).contents.gpu = 83
            elif name == "nvmlSystemGetDriverVersion":
                args[0].value = b"580.4"
            return 0
        return invoke


@pytest.fixture
def driver(monkeypatch):
    fake = FakeDriver()
    monkeypatch.setattr(telemetry, "load_driver", lambda: fake)
    return fake


def test_fresh_samples_and_identity(driver):
    read = telemetry.NvmlSnapshot(GPU)
    with pytest.raises(ValueError, match="full physical"):
        telemetry.NvmlSnapshot("7")
    with pytest.raises(ValueError, match="lease"):
        read("0")
    assert driver.calls == []
    for _ in range(2):
        assert read(GPU) == dict(physical_uuid=GPU, free_mib=2, utilization=83, driver="580.4")
    assert driver.calls.count("nvmlDeviceGetHandleByUUID") == driver.calls.count("nvmlShutdown") == 2
    driver.identity = GPU.upper()
    with pytest.raises(ValueError, match="different GPU"):
        read(GPU)
    assert driver.calls[-2:] == ["nvmlDeviceGetUUID", "nvmlShutdown"]


@pytest.mark.parametrize("operation", ["nvmlInit_v2", "nvmlDeviceGetHandleByUUID", "nvmlDeviceGetUUID",
                                       "nvmlDeviceGetMemoryInfo", "nvmlDeviceGetUtilizationRates",
                                       "nvmlSystemGetDriverVersion", "nvmlShutdown"])
def test_driver_error_never_publishes(operation, driver, tmp_path):
    driver.failure = operation
    read = telemetry.NvmlSnapshot(GPU)
    def run(stage, arm):
        stage.mkdir()
        read(GPU)
    with pytest.raises(RuntimeError, match=operation + " returned 4: no permission"):
        publish_scan(SimpleNamespace(run=run), "optimized", tmp_path, 0)
    assert not list(tmp_path.iterdir())
    assert driver.calls[-1] == ("nvmlInit_v2" if operation == "nvmlInit_v2" else "nvmlShutdown")


def test_missing_library(monkeypatch):
    def unavailable(name):
        raise OSError(name)
    monkeypatch.setattr(telemetry.C, "CDLL", unavailable)
    with pytest.raises(OSError, match="libnvidia-ml.so.1"):
        telemetry.NvmlSnapshot(GPU)(GPU)


@pytest.mark.skipif(os.environ.get("CUDA_VISIBLE_DEVICES") != GPU, reason="requires original qualified GPU")
def test_live_read_matches_bracketing_inventory():
    from transfer.p4_runtime_device import snapshot
    from transfer.shared_gpu_lease import dispatch_lease
    with dispatch_lease(GPU):
        rows = [snapshot(GPU), telemetry.NvmlSnapshot(GPU)(GPU), snapshot(GPU)]
    assert all(set(row) == set(rows[0]) for row in rows)
    assert all(row["physical_uuid"] == GPU and row["driver"] == rows[0]["driver"] for row in rows)
    assert all(row["free_mib"] >= 0 and 0 <= row["utilization"] <= 100 for row in rows)
