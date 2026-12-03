"""Bounded replay for the legacy native runtime's frozen graph policy."""
from time import perf_counter_ns


GRAPH_POLICIES = ("rebuild", "bounded-frozen")


class FrozenGraphs(dict):
    """The original runtime may populate only its authenticated scan's entries."""

    def __init__(self, runtime, scope, requests, tensor_hash, digest):
        super().__init__()
        self.scope = scope
        self.keys_allowed = tuple((runtime.identity["full"], row.identity) for row in requests)
        if len(self.keys_allowed) != 5 or len(set(self.keys_allowed)) != 5:
            raise ValueError("Frozen graph replay requires five distinct authenticated tiles")
        self.device = runtime.device
        self.tensor_hash = tensor_hash
        self.digest = digest
        self.sealed = None

    def __setitem__(self, key, value):
        if key not in self.keys_allowed or key in self or self.sealed is not None:
            raise ValueError("Frozen graph cache rejected an unregistered write")
        super().__setitem__(key, value)

    def _reject_mutation(self, *args, **kwargs):
        raise ValueError("Frozen graph cache rejected an unregistered mutation")

    __delitem__ = pop = popitem = setdefault = update = __ior__ = _reject_mutation

    def clear(self):
        self.sealed = None
        super().clear()

    def snapshot(self):
        if set(self) != set(self.keys_allowed):
            raise ValueError("Frozen graph cache has an incomplete or foreign key set")
        entries = {}
        size = 0

        def encode(value):
            nonlocal size
            if isinstance(value, dict):
                return {key: encode(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [encode(item) for item in value]
            if not hasattr(value, "layout"):
                return value
            if value.device != self.device or value.requires_grad:
                raise ValueError("Frozen graph tensor must be local and detached")
            if value.is_sparse and not value.is_coalesced():
                raise ValueError("Frozen graph sparse tensor must be coalesced")
            tensors = (value.indices(), value.values()) if value.is_sparse else (value,)
            size += sum(tensor.numel() * tensor.element_size() for tensor in tensors)
            return self.tensor_hash(value)

        for key in self.keys_allowed:
            state, features = self[key]
            entries[key[1]] = dict(Q=encode(state.Q), A0=encode(state.A0),
                                   positions=encode(state.region_positions), features=features,
                                   graph_data=self.digest(encode([state.image_shape, state.grid_shape,
                                                                  state.regularizers, state.diagnostics])))
        return dict(entries=entries, tensor_bytes=size)

    def verify(self, scope, runtime=None, requests=None):
        if runtime is not None and runtime.device != self.device:
            raise ValueError("Frozen graph cache device changed")
        if requests is not None and runtime is not None:
            if tuple((runtime.identity["full"], row.identity) for row in requests) != self.keys_allowed:
                raise ValueError("Frozen graph cache request identities changed")
        if scope != self.scope or self.sealed is None or self.snapshot() != self.sealed:
            raise ValueError("Frozen graph cache identity or values changed")


def run_with_frozen_graphs(runtime, scope, requests, scan, tensor_hash, digest, clock, times):
    started = perf_counter_ns()
    if type(runtime.cache) is FrozenGraphs:
        cache = runtime.cache
        cache.verify(scope, runtime=runtime, requests=requests)
        reused = True
    else:
        if runtime.cache:
            raise ValueError("Unregistered graph state cannot be reused")
        cache = runtime.cache = FrozenGraphs(runtime, scope, requests, tensor_hash, digest)
        reused = False
    times["graph_cache_validate_ms"] += clock(started)
    try:
        result = scan()
        started = perf_counter_ns()
        counts = result["counts"]
        expected = (0, 5) if reused else (5, 0)
        if (counts["graph_builds"], counts["graph_reuses"]) != expected:
            raise ValueError("Frozen graph replay must agree across all five tiles")
        if reused:
            cache.verify(scope, runtime=runtime, requests=requests)
        else:
            cache.sealed = cache.snapshot()
        times["graph_cache_validate_ms"] += clock(started)
    except Exception:
        if not reused:
            cache.clear()
            runtime.cache = {}
        raise
    return result, dict(policy="bounded-frozen", scope_sha256=scope, tiles=len(cache),
                        capacity=len(cache.keys_allowed), graph_sha256=digest(cache.sealed["entries"]),
                        tensor_bytes=cache.sealed["tensor_bytes"])
