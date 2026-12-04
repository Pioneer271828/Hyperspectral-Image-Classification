"""Sealed static A2 training and exact continuation for the controlled WP06 assay."""

import copy

import torch
import torch.nn.functional as F

from evaluation.linear_probe import fingerprint
from evaluation.wp06_coverage import materialize
from loadData.dataset_registry import file_hash
from model.research_config import digest
from research_runtime import tensor_hash
from scripts.run_wp06_controlled_distance import PAIR, at_target, model_at, require
from target_training import save_tensor_mapping
from transfer.g3_training import state_hash


def register(first, original, masks, contract):
    """Bind immutable per-arm topology and weights before the first optimizer step."""
    graphs = {arm: materialize(original, mask, contract["normalization"]) for arm, mask in masks.items()}
    identity = dict(first=tensor_hash(first), original=tensor_hash(original), masks=digest(masks),
                    normalization=contract["normalization"],
                    graphs={arm: tensor_hash(graph) for arm, graph in graphs.items()})
    return graphs, identity


class FixedStage2Run:
    def __init__(self, seed, train, cue, q, first, second, registration, arm, contract):
        require(tensor_hash(first) == registration["first"] and
                tensor_hash(second) == registration["graphs"][arm], "Foreign fixed graph registration")
        self.model = model_at(seed)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=contract["learning_rate"])
        self.train, self.cue, self.q, self.first, self.second = train, cue, q, first, second
        self.graph_hashes = (tensor_hash(first), tensor_hash(second), tensor_hash(q))
        self.budget = contract["steps"]
        require(len(train) == self.budget, "Wrong frozen train stream budget")
        self.initial = state_hash(self.model)
        self.contract = digest(dict(arm=arm, seed=seed, initial=self.initial, train=tensor_hash(train),
                                    cue=tensor_hash(cue), q=self.graph_hashes[2], graph=registration, plan=contract))
        self.losses = []

    def check(self):
        require((tensor_hash(self.first), tensor_hash(self.second), tensor_hash(self.q)) == self.graph_hashes
                and not any(m.training for m in self.model.modules()), "Frozen graph, assignment or norm mode changed")

    def advance(self, stop):
        self.check()
        require(type(stop) is int and len(self.losses) <= stop <= self.budget,
                "Forbidden fixed graph training cursor")
        rng = torch.get_rng_state()
        start = len(self.losses)
        for background in self.train[start:stop]:
            self.optimizer.zero_grad(set_to_none=True)
            values = torch.stack([at_target(self.model, background + sign*self.cue, self.q,
                                            (self.first, self.second)) for sign in (-1, 1)])
            loss = F.cross_entropy(values.flatten(0, 1), PAIR.repeat_interleave(values.shape[1]))
            require(torch.isfinite(loss), "Nonfinite training objective")
            loss.backward()
            self.optimizer.step()
            self.losses.append(float(loss.detach()))
        require(torch.equal(rng, torch.get_rng_state()), "Deterministic fixed-graph optimizer consumed RNG")
        self.check()
        return len(self.losses) - start

    def snapshot(self):
        return dict(contract=self.contract, cursor=len(self.losses), losses=self.losses.copy(),
                    model=copy.deepcopy(self.model.state_dict()), optimizer=copy.deepcopy(self.optimizer.state_dict()))

    def save(self, path):
        state = self.snapshot()
        save_tensor_mapping(dict(state=state, checksum=fingerprint(state)), path)
        return file_hash(path)

    def restore(self, path, expected_sha):
        require(file_hash(path) == expected_sha, "Fixed-graph checkpoint digest differs")
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        value = artifact["state"]
        require(not self.losses and artifact["checksum"] == fingerprint(value) and value["contract"] == self.contract
                and type(value["cursor"]) is int and value["cursor"] == len(value["losses"])
                and 0 <= value["cursor"] <= self.budget, "Foreign fixed-graph continuation state")
        self.model.load_state_dict(value["model"], strict=True)
        self.optimizer.load_state_dict(value["optimizer"])
        self.losses = value["losses"].copy()
        self.check()
