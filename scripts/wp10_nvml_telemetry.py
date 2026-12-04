"""Read the same four physical-device fields as the qualified WP10 worker."""
from contextlib import contextmanager
import ctypes as C
from pathlib import Path
import re
from time import perf_counter_ns


class Memory(C.Structure):
    _fields_ = [(key, C.c_ulonglong) for key in ("total", "free", "used")]


class Utilization(C.Structure):
    _fields_ = [(key, C.c_uint) for key in ("gpu", "memory")]


def load_driver():
    lib = C.CDLL("libnvidia-ml.so.1")
    signatures = {
        "nvmlInit_v2": [], "nvmlShutdown": [],
        "nvmlDeviceGetHandleByUUID": [C.c_char_p, C.POINTER(C.c_void_p)],
        "nvmlDeviceGetUUID": [C.c_void_p, C.POINTER(C.c_char), C.c_uint],
        "nvmlDeviceGetMemoryInfo": [C.c_void_p, C.POINTER(Memory)],
        "nvmlDeviceGetUtilizationRates": [C.c_void_p, C.POINTER(Utilization)],
        "nvmlSystemGetDriverVersion": [C.POINTER(C.c_char), C.c_uint],
    }
    for name, args in signatures.items():
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = C.c_int
    lib.nvmlErrorString.argtypes = [C.c_int]
    lib.nvmlErrorString.restype = C.c_char_p
    return lib


class NvmlSnapshot:
    """Resolve the library lazily. Each timed sample owns a fresh NVML reference."""

    def __init__(self, gpu):
        if not re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", gpu):
            raise ValueError("Expected a full physical GPU UUID")
        self.gpu = gpu
        self.lib = None

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            detail = self.lib.nvmlErrorString(status) or b"unknown error"
            raise RuntimeError(f"{name} returned {status}: {detail.decode('ascii', errors='replace')}")

    def __call__(self, gpu):
        if gpu != self.gpu:
            raise ValueError("The requested GPU differs from the physical lease")
        if self.lib is None:
            self.lib = load_driver()
        self.call("nvmlInit_v2")
        try:
            handle = C.c_void_p()
            self.call("nvmlDeviceGetHandleByUUID", gpu.encode("ascii"), C.byref(handle))
            if not handle.value:
                raise ValueError("NVML returned an empty physical handle")
            identity = C.create_string_buffer(96)
            self.call("nvmlDeviceGetUUID", handle, identity, len(identity))
            if identity.value.decode("ascii") != gpu:
                raise ValueError("NVML returned a different GPU UUID")
            memory, rates = Memory(), Utilization()
            self.call("nvmlDeviceGetMemoryInfo", handle, C.byref(memory))
            self.call("nvmlDeviceGetUtilizationRates", handle, C.byref(rates))
            driver = C.create_string_buffer(96)
            self.call("nvmlSystemGetDriverVersion", driver, len(driver))
            version = driver.value.decode("ascii")
            if not version.strip() or memory.total == 0 or memory.free > memory.total or rates.gpu > 100:
                raise ValueError("NVML returned invalid physical-device fields")
            return dict(physical_uuid=gpu, free_mib=memory.free // (1 << 20),
                        utilization=rates.gpu, driver=version)
        finally:
            self.call("nvmlShutdown")


@contextmanager
def worker_telemetry(producer, backend):
    """Bind both snapshot aliases only for the serial worker inside its physical lease."""
    if backend is None:
        yield None
        return
    from transfer import p4_runtime_device as device

    deployment = producer.deployment
    original = device.snapshot
    if (deployment.snapshot is not original or
            Path(device.__file__).resolve() != producer.source / "transfer/p4_runtime_device.py" or
            deployment.deployment_arithmetic.__globals__["arithmetic"] is not device.arithmetic):
        raise ValueError("Unexpected snapshot binding in the qualified checkout")
    provider = {"nvidia-smi": original, "nvml": NvmlSnapshot(producer.rule["gpu"])}[backend]
    samples = []

    def sample(gpu):
        start = perf_counter_ns()
        row = provider(gpu)
        samples.append(dict(ms=(perf_counter_ns() - start) / 1e6, **row))
        return row

    device.snapshot = deployment.snapshot = sample
    try:
        yield samples
    finally:
        device.snapshot = deployment.snapshot = original
