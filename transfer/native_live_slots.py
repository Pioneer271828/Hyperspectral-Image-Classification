"""Matched support refresh from the admitted native training forward."""

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch

from evaluation.wp08_remote_slots import seal
from model.research_config import digest
from research_runtime import tensor_hash


ARMS = ("local", "fixed", "random_remote", "spectral_remote", "joint_remote")
DISTANCES = (2, 3, 5, 9)


def validate_policy(policy, updates):
    fields = {"version", "arm", "warmup", "every", "device"}
    version = policy.get("version")
    if version == 2:
        fields |= {"slot_schedule", "refresh"}
    if (set(policy) != fields or type(version) is not int or version not in (1, 2)
            or policy["arm"] not in ARMS or type(policy["warmup"]) is not int
            or type(policy["every"]) is not int or not 0 <= policy["warmup"] < updates
            or policy["every"] <= 0 or not isinstance(policy["device"], str)
            or (policy["device"] != "cpu" and not policy["device"].startswith("GPU-"))):
        raise ValueError("Invalid registered native refresh policy")
    if version == 2:
        schedule = policy["slot_schedule"]
        if (type(policy["refresh"]) is not bool or not isinstance(schedule, list) or not schedule
                or any(not isinstance(event, list) or len(event) != 2
                       or any(type(v) is not int for v in event) for event in schedule)
                or schedule[0][0] != 1
                or any(not 1 <= start <= updates or cap < 0 for start, cap in schedule)
                or any(a[0] >= b[0] or a[1] < b[1] for a, b in zip(schedule, schedule[1:]))
                or (policy["arm"] in ("local", "fixed") and policy["refresh"])):
            raise ValueError("Invalid native remote slot schedule")


def verify_device(binding):
    if binding == "cpu":
        return torch.device("cpu")
    import os
    from subprocess import check_output

    devices = check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines()
    if (binding not in devices or os.environ.get("CUDA_VISIBLE_DEVICES") != binding
            or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or torch.cuda.device_count() != 1
            or not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()):
        raise ValueError("Deterministic single physical CUDA device must match registration")
    return torch.device("cuda:0")


class NativeLiveSlots:
    """One admitted tile. Refresh epochs use the tile's first actual visit."""

    def __init__(self, entry, policy, support_seed, updates):
        validate_policy(policy, updates)
        self.policy = deepcopy(policy)
        self.identity, self.context = entry["identity"], entry["context"]
        self.n = len(self.context["node_ids"])
        self.base = entry["adjacency"].detach().cpu().coalesce()
        self.groups = self.context["partitions"]
        self.centers = np.array(list(np.ndindex(*self.identity["grid"])), dtype=np.float64)
        self.updates = updates
        self.seed = support_seed
        self.cost = {"refresh_seconds": 0.0, "render_seconds": 0.0}
        self.role = self.context["role"]
        self.local = self.role == "devval" or policy["arm"] == "local"
        self.initial_spectra, self.initial_graph = entry["spectra"], entry["graph_features"]
        self.initial = None if self.local else self._plan(self.initial_spectra, self.initial_graph, 0)
        self.active = self.initial
        self.epoch, self.step = 0, 0
        self.last_stats = {}
        self.budget_event = None
        self.base_indices = self.base.indices()

    def _plan(self, spectra, features, epoch):
        # Each tile/epoch has a stateless draw. Visit order and rejected rows
        # in other graphs cannot advance its stream.
        seed = int(digest([self.seed, self.context["block"], epoch])[:8], 16)
        return seal(self.base, self.centers, spectra.detach().cpu().numpy(), features.detach().cpu().numpy(),
                    self.groups, {"k": 1, "minimum_candidates": 3,
                                  "distance_bins": list(DISTANCES), "random_seed": seed})

    def _epoch(self, step):
        first = self.policy["warmup"] + 1
        if step < first:
            return 0
        return first + (step - first) // self.policy["every"] * self.policy["every"]

    def _donors(self, plan, mode):
        return {} if plan is None else {key: row["added"][mode] for key, row in plan["rows"].items()}

    def slot_cap(self, step):
        schedule = self.policy.get("slot_schedule")
        if schedule is None:
            return None
        return next(cap for start, cap in reversed(schedule) if start <= max(step, 1))

    def _selection(self, plan, epoch, step=None):
        if plan is None:
            return {}
        mode = self.policy["arm"] if epoch else "joint_remote"
        if self.policy["version"] == 2 and self.policy["arm"] != "fixed":
            mode = self.policy["arm"]
        donors = self._donors(plan, mode)
        cap = self.slot_cap(self.step if step is None else step)
        if cap is None:
            return donors
        ranked = sorted(donors, key=lambda row: (digest([self.seed, self.context["block"], row]), int(row)))
        return {row: donors[row] for row in ranked[:cap]}

    def _replacements(self, plan, epoch, step):
        return {(int(row), plan["rows"][row]["drop"], sender)
                for row, sender in self._selection(plan, epoch, step).items()}

    def _refresh_due(self, step):
        return (not self.local and self.policy.get("refresh", self.policy["arm"] != "fixed")
                and self._epoch(step) > self.epoch)

    def _record(self, step, spectra, graph):
        epoch = self._epoch(step)
        budgeted = self.policy["version"] == 2
        prior = self._replacements(self.active, self.epoch, self.step) if budgeted else set()
        change = None
        if self._refresh_due(step):
            started = perf_counter()
            previous = self._selection(self.active, self.epoch)
            spectra, graph = (x.detach().to("cpu").contiguous() for x in (spectra, graph))
            plan = self._plan(spectra, graph, epoch)
            current = self._selection(plan, epoch, step)
            added = sorted((int(i), j) for i, j in current.items() if previous.get(i) != j)
            removed = sorted((int(i), j) for i, j in previous.items() if current.get(i) != j)
            change = dict(epoch=epoch, spectra=spectra.tolist(), graph=graph.tolist(), plan=plan,
                          added=added, withdrawn=removed, repeated=len(current)-len(added))
            self.active, self.epoch = plan, epoch
            self.cost["refresh_seconds"] += perf_counter() - started
        if budgeted:
            current = self._replacements(self.active, self.epoch, step)
            # Each render starts from the native local indices. A released
            # slot therefore gets its original local edge and live coefficient.
            old_local = {(row, col) for row, col, _ in prior}
            new_local = {(row, col) for row, col, _ in current}
            old_far = {(row, col) for row, _, col in prior}
            new_far = {(row, col) for row, _, col in current}
            self.budget_event = dict(added=len(new_far-old_far), withdrawn=len(old_far-new_far),
                                     restored_local=len(old_local-new_local))
        self.step = step
        return change

    def _graph_indices(self, device):
        donors = self._selection(self.active, self.epoch)
        if not donors:
            return self.base_indices.to(device=device)
        indices = self.base_indices.clone()
        lookup = {tuple(pair): i for i, pair in enumerate(indices.T.tolist())}
        for key, col in donors.items():
            i = int(key)
            old = self.active["rows"][key]["drop"]
            indices[1, lookup[(i, old)]] = col
        return indices.to(device=device)

    def render(self, adjacency, features, spectra, graph, *, step=None):
        started = perf_counter()
        current = adjacency.coalesce()
        if not torch.equal(current.indices().detach().cpu(), self.base_indices):
            raise ValueError("Native radius-one topology differs from admitted training context")
        change = None
        if step is not None:
            if self.role != "devtrain" or not self.step < step <= self.updates:
                raise ValueError("Only increasing admitted training visits may refresh support")
            change = self._record(step, spectra, graph)
        else:
            if self.role != "devval":
                raise ValueError("Validation requires a separate development selector")
        a, b = current.indices()
        similarity = torch.nn.functional.cosine_similarity(features[a], features[b], dim=-1)
        values = (current.values() + (similarity * .5).exp()) * .5
        # Segmented sums use dense placement to avoid unordered atomics when
        # computing a denominator shared across all matched arms.
        totals = torch.sparse_coo_tensor(current.indices(), values, current.shape,
                                         is_coalesced=True).to_dense().sum(1)
        adjusted = torch.sparse_coo_tensor(self._graph_indices(current.device), values / totals[a],
                                           current.shape).coalesce()
        if (adjusted._nnz() != current._nnz() or not torch.isfinite(adjusted.values()).all()
                or (adjusted.values() <= 0).any()):
            raise ValueError("Live support changed degree or finite positive mass")
        if step is not None:
            self.cost["render_seconds"] += perf_counter() - started
        return adjusted, change

    def snapshot(self):
        result = dict(step=self.step, epoch=self.epoch, active=None if self.active is None else self.active["plan_hash"],
                      indices=tensor_hash(self._graph_indices("cpu")))
        if self.policy["version"] == 2:
            result["budget"] = dict(cap=0 if self.local else self.slot_cap(self.step),
                used=len(self._selection(self.active, self.epoch)),
                eligible=0 if self.active is None else len(self.active["rows"]),
                changes=self.budget_event)
        return result

    def replay(self, step, snapshot, change):
        if self.role != "devtrain" or not self.step < step <= self.updates:
            raise ValueError("Invalid registered live-support history visit")
        expected = self._refresh_due(step)
        if expected != (change is not None):
            raise ValueError("Refresh trigger differs from registered clock")
        proof = self._record(step, *(torch.tensor(change[k], dtype=torch.float32) for k in ("spectra", "graph"))) \
            if expected else self._record(step, None, None)
        if proof != change or self.snapshot() != snapshot:
            raise ValueError("Live refresh allocation or history differs on replay")
