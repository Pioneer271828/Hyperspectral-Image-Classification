"""Resume the actual fixed-budget native A2 training stream with scheduled refreshes."""

from copy import deepcopy
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.linear_probe import fingerprint
from evaluation.wp08_remote_slots import replay, seal, require, verify_support
from loadData.dataset_registry import file_hash
from model.research_config import digest
from research_runtime import tensor_hash
from scripts.run_wp06_controlled_distance import PAIR, TARGET, at_target, model_at
from scripts.run_wp06_controlled_matched_retraining import heldout
from target_training import save_tensor_mapping
from transfer.g3_training import state_hash


BASE_MODES = ("static", "random_remote", "spectral_remote", "joint_remote")


class LiveRefresh:
    def __init__(self, fixture, train, holdout, cues, schedule, spec, mode, seed, changing):
        require(mode in BASE_MODES and len(train) == schedule.updates, "Wrong live arm or budget")
        self.first, self.base, self.q, self.assignment, self.centers, self.slot = fixture
        self.train, self.holdout, self.cues, self.schedule = train, holdout, cues, schedule
        self.spec, self.mode, self.changing = spec, mode, changing
        self.model = model_at(seed)
        self.initial = state_hash(self.model)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=spec["lr"])
        self.rng = np.random.default_rng(seed)
        self.losses, self.history, self.cost = [], [], []
        self.contract = digest(dict(seed=seed, initial=self.initial, train=tensor_hash(train), heldout=tensor_hash(holdout),
            mode=mode, changing=changing, plan=spec, slot=self.slot, schedule=schedule.__dict__,
            first=tensor_hash(self.first), base=tensor_hash(self.base), q=tensor_hash(self.q),
            cues=[tensor_hash(x) for x in cues]))
        self.current = replay(self.base, self.selection(train[0], self.cues[0], self.slot["random_seed"])[0],
                              "spectral_remote")
        self.active_sha256 = tensor_hash(self.current)
        self.initial_graph = self.active_sha256

    def cue_index(self, step):
        return int(self.changing and step > self.spec["switch_after"])

    @torch.no_grad()
    def selection(self, background, cue, random_seed):
        minus, plus = (background + sign*cue for sign in (-1, 1))
        contrast = (plus[..., :8] - minus[..., :8]).abs().reshape(-1, 8).mean(1)
        q = self.q.to_dense()
        raw = (q.T @ contrast) / q.sum(0)
        propagated = (self.first.to_dense() @ raw).numpy()
        captured = []
        fn = self.model.backbone.graph_stage1
        def collect(*args, **kwargs):
            result = fn(*args, **kwargs)
            captured.append(result)
            return result
        with patch.object(self.model.backbone, "graph_stage1", collect):
            for image in (minus, plus):
                at_target(self.model, image, self.q, (self.first, self.base))
        require(len(captured) == 2, "Training feature tap did not reach native graph stage one")
        delta = (captured[1] - captured[0]).square().mean(1).sqrt().numpy()
        spectra = np.column_stack((propagated, np.ones(len(delta))))
        features = np.column_stack((delta, np.ones(len(delta))))
        spectra[TARGET] = features[TARGET] = [1.0, 0.0]
        groups = [0]*len(delta)
        plan = seal(self.base, self.centers, spectra, features, groups,
                    {**self.slot, "random_seed": random_seed}, receivers=[TARGET])
        require(len(plan["rows"]) == 1, "No common qualified remote slot")
        metadata = dict(input=tensor_hash(torch.stack((minus, plus))),
                        graph_features=tensor_hash(torch.stack(captured)), owner=state_hash(self.model),
                        spectra=tensor_hash(torch.from_numpy(spectra)))
        return plan, metadata

    def refresh(self, step):
        started = perf_counter()
        random_seed = int(self.rng.integers(2**32))
        plan, witness = self.selection(self.train[step-2], self.cues[self.cue_index(step-1)], random_seed)
        next_graph = replay(self.base, plan, self.mode)
        verify_support(self.base, next_graph, self.centers, [0]*len(self.centers), plan, self.mode)
        before, after = ({tuple(e) for e in graph.indices().T.tolist()} for graph in (self.current, next_graph))
        prior = {int(row["donor"]) for row in self.history}
        donor = plan["rows"][str(TARGET)]["added"][self.mode]
        self.current = next_graph
        self.active_sha256 = tensor_hash(next_graph)
        self.history.append(dict(step=step, last_training_step=step-1, support=self.active_sha256,
                                 added=sorted(after-before), withdrawn=sorted(before-after),
                                 donor=donor, repeated_donor=donor in prior, plan=plan, seed=random_seed, **witness))
        self.cost.append(dict(step=step, seconds=perf_counter()-started))

    def advance(self, stop):
        start = len(self.losses)
        require(start <= stop <= self.schedule.updates and not any(m.training for m in self.model.modules()),
                "Invalid optimizer cursor or evaluation-norm state")
        rng = torch.get_rng_state()
        for step in range(start+1, stop+1):
            if self.mode != "static" and self.schedule.refresh(step):
                self.refresh(step)
            self.optimizer.zero_grad(set_to_none=True)
            cue = self.cues[self.cue_index(step)]
            bg = self.train[step-1]
            output = torch.stack([at_target(self.model, bg + sign*cue, self.q, (self.first,self.current))
                                  for sign in (-1,1)])
            loss = F.cross_entropy(output.flatten(0, 1), PAIR.repeat_interleave(output.shape[1]))
            require(torch.isfinite(loss), "Nonfinite live training result")
            loss.backward()
            self.optimizer.step()
            self.losses.append(float(loss.detach()))
        require(torch.equal(rng, torch.get_rng_state()) and self.active_sha256 == tensor_hash(self.current),
                "Training changed unregistered RNG or graph support")
        return len(self.losses)-start

    def snapshot(self):
        return dict(contract=self.contract, cursor=len(self.losses), losses=self.losses.copy(),
                    model=deepcopy(self.model.state_dict()), optimizer=deepcopy(self.optimizer.state_dict()),
                    graph=self.current.clone(), graph_sha256=self.active_sha256, initial_graph=self.initial_graph,
                    history=deepcopy(self.history), rng=deepcopy(self.rng.bit_generator.state))

    def validate(self, cue_index):
        snapshot = fingerprint(self.snapshot())
        result = heldout(self.model, self.holdout, self.cues[cue_index], self.q, self.first, self.current)
        require(fingerprint(self.snapshot()) == snapshot, "Validation advanced live support or optimizer")
        return result

    def save(self, path):
        value = self.snapshot()
        save_tensor_mapping(dict(state=value, checksum=fingerprint(value)), path)
        return file_hash(path)

    def restore(self, path, sha):
        require(not self.losses and file_hash(path) == sha, "Wrong live checkpoint or dirty optimizer")
        obj = torch.load(path, weights_only=True, map_location="cpu")
        state = obj["state"]
        cursor = state["cursor"]
        require(obj["checksum"] == fingerprint(state) and state["contract"] == self.contract and
                state["initial_graph"] == self.initial_graph and type(cursor) is int and
                cursor == len(state["losses"]) <= self.schedule.updates, "Backup contract/checksum mismatch")
        wanted = [] if self.mode == "static" else [i for i in range(1,cursor+1) if self.schedule.refresh(i)]
        require([row["step"] for row in state["history"]] == wanted, "Refresh clock differs")
        if wanted:
            record = state["history"][-1]
            require(tensor_hash(replay(self.base, record["plan"], self.mode)) == record["support"],
                    "Last refresh does not replay")
            final_sha = record["support"]
        else:
            final_sha = self.initial_graph
        require(state["graph_sha256"] == tensor_hash(state["graph"]) == final_sha,
                "Checkpoint active graph differs")
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.rng.bit_generator.state = state["rng"]
        self.history, self.losses = state["history"], state["losses"]
        self.current, self.active_sha256 = state["graph"], final_sha
