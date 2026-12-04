"""Native WP08 pairing on a fixed, externally released development bank."""

from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.frozen_training_stages import json_pin
from model.research_config import digest
from research_runtime import external_directory, tensor_hash
from transfer import registered_development as dev
from transfer.development_bank import _gap
from transfer.development_bank_training import _initial
from transfer.development_blocks import array_hash
from transfer.development_bank_custody import protect
from transfer.development_block_probe import VIEWS
from transfer.g3_training import state_hash
from transfer.native_live_audit import candidates
from transfer.native_live_preflight import PAVIA_PUBLICATION
from transfer.native_live_slots import ARMS, DISTANCES, NativeLiveSlots
from transfer.native_released_points import HEADS, LOSS, MODE, bind, scores
from transfer.native_released_preflight import open_bank, target_head_baseline
from transfer.native_scale_observation import EDGE_POLICY, from_bank
from transfer.native_support import NativeSupportModel, forward_released_observation
from transfer.p4_runtime_device import CPU, CUDA_FP64_WEIGHT, UUID
from transfer.wp08_compact_journal import FORMAT as COMPACT_FORMAT


PLAN = "wp08_native_live_released_pair_proposal_v2"
RELEASE = "wp08_native_live_released_pair_authorization_v2"
ENGINEERING_RELEASE = "wp08_native_live_pair_engineering_only_v2"
FORMAT = "wp08_native_live_released_pair_checkpoint_v2"
BUDGET_PLAN = "wp08_native_live_released_budget_proposal_v3"
BUDGET_RELEASE = "wp08_native_live_released_budget_authorization_v3"
BUDGET_ENGINEERING = "wp08_native_live_budget_engineering_only_v3"
BUDGET_FORMAT = "wp08_native_live_released_budget_checkpoint_v3"
COMPACT_PLAN = "wp08_native_live_released_compact_proposal_v4"
COMPACT_RELEASE = "wp08_native_live_released_compact_authorization_v4"
COMPACT_ENGINEERING = "wp08_native_live_compact_engineering_only_v4"
BUDGET_SCHEMAS = (BUDGET_PLAN, COMPACT_PLAN)
BUDGET_ARMS = {
    "local": ("local", False, (0, 0, 0, 0, 0)),
    "fixed": ("fixed", False, (8, 8, 8, 8, 8)),
    "static_low": ("joint_remote", True, (2, 2, 2, 2, 2)),
    "tighten_a": ("joint_remote", True, (8, 6, 4, 2, 2)),
    "tighten_b": ("joint_remote", True, (8, 5, 5, 2, 2)),
}
SEEDS = (64, 512, 2048)
PASSES = 5
SCENES = {
    "paviaU": (50, 9, 127, 41, 30, [3, 5, 7, 9]),
    "xuzhou": (100, 9, 73, 5, 31, [5, 6]),
    "whu-honghu": (100, 22, 261, 10, 66, [6, 15, 21]),
}


def _open(root, scene, fixture=None):
    if fixture is not None:
        from transfer.native_live_pair_fixture import open_fixture
        return open_fixture(root,scene,fixture)
    publication = dict(path=str(root/"wp02-paviau-bank-nov18.json"), sha256=PAVIA_PUBLICATION)
    return open_bank(root, scene, publication=publication if scene == "paviaU" else None)


def _event(tile):
    return dict(tile=tile, factor=1, band="full", profile=None, condition="missing")


def _policy(arm, visit_period):
    return dict(version=1, arm=arm, warmup=visit_period, every=visit_period, device="cpu")


def registered_arms(plan):
    if plan["schema"] == PLAN and plan["arms"] == list(ARMS):
        return ARMS
    if plan["schema"] in BUDGET_SCHEMAS and plan["arms"] == list(BUDGET_ARMS):
        return tuple(BUDGET_ARMS)
    raise ValueError("Foreign WP08 proposal or arm roster")


def budget_policies(period):
    return {arm: dict(_policy(mode,period),version=2,refresh=refresh,
                      slot_schedule=[[index*period+1,cap] for index,cap in enumerate(caps)])
            for arm,(mode,refresh,caps) in BUDGET_ARMS.items()}


def budget_exposure(schedule, tiles, policies):
    result = {}
    for arm, policy in policies.items():
        clocks = policy["slot_schedule"]
        rows = []
        for event in schedule:
            cap = next(value for start,value in reversed(clocks) if start <= event["step"])
            eligible = 0 if arm == "local" else tiles[str(event["tile"])]["matchable"]
            rows.append([cap,min(cap,eligible)])
        result[arm] = rows
    return result


def _observation(bank, role, tile, producer):
    actual, row = from_bank(bank, role, tile, VIEWS["full"], 1, producer,engineering=bank.release.profile=="synthetic")
    points = bind(actual, row, producer, role)
    return actual, points


def _entry(graph, frame, actual, role, tile):
    n = frame["A0"].shape[0]
    return dict(identity=dict(grid=graph["grid"], block_input=actual.receipt["observation"]),
                context=dict(role=role, block=str(tile), node_ids=list(range(n)), partitions=[tile]*n),
                adjacency=frame["A0"], spectra=frame["spectra"], graph_features=frame["descriptor"])


def _binding(actual, points, graph):
    return dict(observation=actual.receipt["observation"], footprint=actual.receipt["footprints"],
                release=points.summary(), grid=graph["grid"], q=graph["q"], a0=graph["a0"])


def _schedule(tiles, seed):
    ordered = np.random.default_rng(seed).permutation(tiles).tolist()
    visits = ordered * PASSES
    return [dict(_event(tile), step=i) for i, tile in enumerate(visits, 1)]


@torch.no_grad()
def prepare(root, output, code, *, fixture=None, slot_budget=False, compact=False):
    if compact and not slot_budget:
        raise ValueError("Compact WP08 proposal requires the registered budget route")
    root = external_directory(root)
    arms = tuple(BUDGET_ARMS) if slot_budget else ARMS
    result = {}
    for name, (scale, classes, ntrain, nval, labeled, focus) in SCENES.items():
        bank, authority, intake = _open(root, name, fixture)
        if fixture is not None:
            from transfer.native_live_pair_fixture import SCENE_SEEDS

            scale,ntrain,nval,labeled=16,2,1,2
        seeds = SEEDS if fixture is None else (SCENE_SEEDS[name],)
        source = intake.baseline
        before = state_hash(source)
        source.backbone.adapter.cache_attention = False
        model = NativeSupportModel.initialize(source, SEEDS[0]+7321)
        rosters = {role: bank.role_rows(role) for role in ("devtrain","devval")}
        train = [row for row in rosters["devtrain"] if row["samples"]]
        validation = rosters["devval"]
        if (bank.release.classes, len(rosters["devtrain"]), len(validation), len(train)) != (classes,ntrain,nval,labeled):
            raise ValueError("Released WP08 input roster differs")
        gap = bank.release.custody["minimum_buffer"]
        if any(_gap(a["box"], b["box"]) < gap for a in rosters["devtrain"] for b in validation):
            raise ValueError("WP08 uses overlapping or insufficiently buffered roles")
        blocks, costs, coverage = {}, {}, {}
        for role, rows in (("devtrain",train), ("devval",validation)):
            blocks[role], costs[role] = {}, []
            eligible, excluded = Counter(), Counter()
            total = Counter()
            for row in rows:
                tick = perf_counter()
                tile = row["id"]
                actual, points = _observation(bank, role, tile, code["commit"])
                _, graph, frame, _ = forward_released_observation(model, actual, code["commit"], role, graph_scale=scale)
                entry = _entry(graph,frame,actual,role,tile)
                selector = NativeLiveSlots(entry,_policy("joint_remote",labeled),19064,labeled*PASSES)
                plan = selector._plan(entry["spectra"],entry["graph_features"],0)
                independent, missing = candidates(selector, entry["spectra"],entry["graph_features"],0)
                if independent != plan["rows"] or missing != plan["failures"]:
                    raise ValueError("Independent native role match differs")
                counts = dict(receivers=selector.n, matchable=len(independent), empty=int(not independent))
                eligible.update(counts)
                excluded.update(missing)
                total.update(label for _,label in points.points)
                blocks[role][str(tile)] = dict(_binding(actual,points,graph), **counts)
                costs[role].append(perf_counter()-tick)
            if [total[i] for i in range(1, classes+1)] != [5]*classes:
                raise ValueError("Released WP08 labels differ from fixed K5/V5")
            coverage[role] = dict(eligible, excluded=dict(excluded), blocks=len(rows), points=sum(total.values()))
        pairs = {}
        tiles = [row["id"] for row in train]
        for seed in seeds:
            schedule = _schedule(tiles,seed)
            visits = Counter(event["tile"] for event in schedule)
            exposures = Counter(label for row in train for _,label in row["samples"] for _ in range(visits[row["id"]]))
            if set(visits.values()) != {PASSES} or [exposures[i] for i in range(1, classes+1)] != [25]*classes:
                raise ValueError("Future native exposure differs from five fixed passes")
            pairs[str(seed)] = dict(training=schedule, unique_points=classes*5, point_visits=sum(exposures.values()),
                per_class_visits=[25]*classes, exposure_sha256=digest(schedule),
                source_state=state_hash(target_head_baseline(source,name,seed)))
            if slot_budget:
                policies = budget_policies(labeled)
                pairs[str(seed)]["slot_exposures"] = budget_exposure(schedule,blocks["devtrain"],policies)
        cold = float(sum(costs["devtrain"])) * PASSES + float(sum(costs["devval"])) * (PASSES+1)
        result[name] = dict(graph_scale=scale, classes=classes, visit_period=labeled, steps=PASSES*labeled,
            source_sha256=before, bank=bank.pin, bank_publication=authority,
            protected=protect(intake) if fixture is None else [authority], buffer=gap,
            engineering_fixture=None if fixture is None else str(fixture),
            roles=coverage, tiles=blocks, pairs=pairs, validation=[_event(row["id"]) for row in validation],
            clock=[i*labeled for i in range(PASSES+1)], local_inference="fixed_local_topology_live_values",
            focus_classes=focus, planned_updates=PASSES*labeled*len(seeds)*len(arms),
            preview_cpu_seconds_per_arm=cold, stage_costs="proposal uses zero-update CPU observations; backward and Adam excluded")
        if slot_budget:
            result[name]["budget_policies"] = budget_policies(labeled)
            result[name]["slot_exposure_policy"] = "sum_of_per_visit_cap_and_matchable_directed_slots"
        if compact:
            result[name]["journal_format"] = COMPACT_FORMAT
        bank.verify_authority(bank.pin)
        if state_hash(source) != before:
            raise ValueError("Preflight changed the authenticated source")
    return dev._json_new(external_directory(output), dict(schema=COMPACT_PLAN if compact else BUDGET_PLAN if slot_budget else PLAN, decision="proposal_only",
        scope="released_development" if fixture is None else "synthetic_engineering",
        code={k:code[k] for k in ("commit","source_hash")}, arms=list(arms), seeds=list(SEEDS), passes=PASSES,
        distances=list(DISTANCES), scopes=result, planned_updates=sum(r["planned_updates"] for r in result.values()),
        actual_updates=0, query=False, raw_gt=False, new_labels=0,
        comparisons=(["tighten_a/static_low","tighten_b/static_low","tighten_a/tighten_b"] if slot_budget else
                     ["joint_remote/fixed","joint_remote/random_remote","spectral_remote/fixed"]),
        protection=dict(primary="last_fused_correct", reported="selected_and_last_three_heads",
            minimum_release_support_per_class=5, maximum_focus_class_correct_loss_per_seed=1,
            focus_controls=["local","fixed"], inference_refresh_endpoint="inference_refresh_frozen_secondary_not_admitted")))


def approval(root, proposal_pin, release_pin, code, destination, scene, seed):
    """Check separate execution authority for the complete five-arm paired case."""
    plan = json_pin(root, proposal_pin)
    if release_pin is None:
        raise ValueError("A separately issued WP08 real execution release is required")
    token = json_pin(root, release_pin)
    arms = registered_arms(plan)
    budgeted = plan["schema"] in BUDGET_SCHEMAS
    compact = plan["schema"] == COMPACT_PLAN
    if (plan["decision"] != "proposal_only"
            or plan["code"] != {k:code[k] for k in ("commit","source_hash")}
            or scene not in SCENES or seed not in SEEDS or plan["actual_updates"] or plan["query"] or plan["raw_gt"]):
        raise ValueError("Foreign WP08 real pairing proposal")
    spec = plan["scopes"][scene]
    if str(seed) not in spec["pairs"]:
        raise ValueError("The proposed seed does not belong to this scene")
    uuid = token.get("physical_uuid")
    if uuid is not None and (not isinstance(uuid,str) or UUID.fullmatch(uuid) is None):
        raise ValueError("Explicit physical pairing GPU required")
    engineering = plan["scope"]=="synthetic_engineering"
    if plan["scope"] not in ("synthetic_engineering","released_development") or engineering != bool(spec["engineering_fixture"]):
        raise ValueError("WP08 release scope differs")
    release_schema = ((BUDGET_ENGINEERING if engineering else BUDGET_RELEASE) if budgeted else
                      (ENGINEERING_RELEASE if engineering else RELEASE))
    expected = dict(schema=release_schema, decision="approved", proposal=proposal_pin,
        producer=code["commit"], source_hash=code["source_hash"], destination=str(destination),
        scene=scene, seed=seed, arms=list(arms), updates=len(arms)*spec["steps"],
        physical_uuid=uuid, protocol=CPU if uuid is None else CUDA_FP64_WEIGHT,
        training_route="durable_queue", resource_policy="physical_lock_and_telemetry", raw_gt_authorized=False,
        query_authorized=False)
    if compact:
        expected["schema"] = COMPACT_ENGINEERING if engineering else COMPACT_RELEASE
    if budgeted:
        policies = budget_policies(spec["visit_period"])
        pair = spec["pairs"][str(seed)]
        exposure = budget_exposure(pair["training"],spec["tiles"]["devtrain"],policies)
        if spec["budget_policies"] != policies or pair["slot_exposures"] != exposure:
            raise ValueError("Registered budget clocks or predicted slot exposure differ")
        expected["budget_sha256"] = digest([policies, exposure])
    if compact:
        expected["journal_format"] = COMPACT_FORMAT
    if ("journal_format" in spec) != compact or (compact and spec["journal_format"] != COMPACT_FORMAT):
        raise ValueError("WP08 compact journal format differs from the proposal")
    if token != expected:
        raise ValueError("WP08 execution release does not bind source, complete pairing, budget and destination")
    return plan, token


class PairedRefreshProvider:
    """Bridge only the admitted WP08 protocol to the released native runner."""

    scores = staticmethod(scores)

    def __init__(self, root, proposal, spec, code, scene, seed, arm, *,
                 approval_pin=None, token=None, destination=None):
        self.budgeted = "budget_policies" in spec
        if (arm not in (BUDGET_ARMS if self.budgeted else ARMS) or seed not in SEEDS or (approval_pin is None) != (token is None)
                or (token is None) != (destination is None)):
            raise ValueError("Explicit WP08 paired identity and authorization")
        self.root, self.scene, self.seed, self.arm = root, scene, seed, arm
        self.proposal, self.scope, self.code = proposal, spec, code
        self.token, self.approval_pin, self.destination = token, approval_pin, destination
        self.producer = code["commit"]
        self.engineering = spec["engineering_fixture"] is not None
        self.bank, authority, self.intake = _open(root, scene,spec["engineering_fixture"])
        if self.engineering != (self.bank.release.profile == "synthetic"):
            raise ValueError("WP08 fixture cannot authorize a real bank")
        self.intake.baseline.backbone.adapter.cache_attention = False
        if (self.bank.pin != spec["bank"] or authority != spec["bank_publication"]
                or state_hash(self.intake.baseline) != spec["source_sha256"]):
            raise ValueError("Released authority or parent weights changed")
        self.epoch_size = spec["visit_period"]
        self.steps = spec["steps"]
        self.lookup = {row["observation"]: (role,int(tile)) for role, blocks in spec["tiles"].items()
                       for tile,row in blocks.items()}
        if len(self.lookup) != sum(len(rows) for rows in spec["tiles"].values()):
            raise ValueError("Duplicate bank observations across roles")
        self.selectors = {}
        self.capture_model = self.model_factory(self.baseline(seed), arm, seed+7321).eval()
        self.pending = None

    def baseline(self, seed):
        model = target_head_baseline(self.intake.baseline,self.scene,seed)
        if state_hash(model) != self.scope["pairs"][str(seed)]["source_state"]:
            raise ValueError("Released paired head initialization differs")
        return model

    @staticmethod
    def model_factory(baseline, arm, seed):
        return NativeSupportModel.initialize(baseline,seed)

    def contract(self, classes, seed, arm, factor, producer, *, numeric):
        if self.token is None:
            raise ValueError("A zero-update WP08 provider cannot construct an optimizer")
        if (classes,seed,arm,factor,producer) != (self.scope["classes"],self.seed,self.arm,1,self.producer):
            raise ValueError("Foreign WP08 released training request")
        if (numeric is None or numeric["physical_uuid"] != self.token["physical_uuid"]
                or numeric["protocol"] != self.token["protocol"]
                or json_pin(self.root,self.approval_pin) != self.token):
            raise ValueError("WP08 release or arithmetic scope changed")
        self.bank.verify_authority(self.scope["bank"])
        source = self.baseline(seed)
        model = self.model_factory(source,arm,seed+7321)
        contract = dict(format=BUDGET_FORMAT if self.budgeted else FORMAT, producer=producer, classes=classes, seed=seed, arm=arm, factor=factor,
            supervision=MODE, objective=LOSS, training=self.scope["pairs"][str(seed)]["training"],
            validation=self.scope["validation"], steps=self.steps, prefix=self.epoch_size, events=self.scope["clock"],
            learning_rate=0.0001, module_seed=seed+7321, rng_seed=seed+15000, initialization=_initial(model,source),
            parameters=sum(p.numel() for p in model.parameters()), edge=EDGE_POLICY, synthetic=self.engineering,
            selection="first_min_released_point_fused_nll", numeric=numeric, bank=self.bank.pin,
            proposal=self.proposal, release=self.approval_pin, route="durable_queue", destination=str(self.destination),
            registered_graph_scale=self.scope["graph_scale"], architecture=dict(backend="region_support"),
            frozen_stage_protocol=True)
        if self.budgeted:
            contract["slot_budget"] = deepcopy(self.scope["budget_policies"][arm])
            contract["slot_exposures"] = deepcopy(self.scope["pairs"][str(seed)]["slot_exposures"][arm])
        if "journal_format" in self.scope:
            contract["journal_format"] = self.scope["journal_format"]
        return contract

    def check_destination(self, path):
        path = Path(path)
        if self.destination is None or path.parent != self.destination or path.resolve() != path:
            raise ValueError("WP08 checkpoint outside independently released arm directory")

    def materialize(self, role, event, producer):
        if producer != self.producer or role not in ("devtrain","devval") or any(
                event[key] != value for key,value in _event(event["tile"]).items()):
            raise ValueError("Unexpected WP08 role, view or producer")
        actual, points = _observation(self.bank,role,event["tile"],producer)
        labels = np.asarray(points.points,dtype=np.int64).reshape((-1,2))
        return actual, labels, points

    def validate_observation(self, spec, actual, labels, targets, event):
        receipt = actual.receipt
        role = receipt["role"]
        expected = self.scope["tiles"][role][str(event["tile"])]
        if (receipt["observation"] != expected["observation"] or receipt["footprints"] != expected["footprint"]
                or targets.summary() != expected["release"]):
            raise ValueError("WP08 bank observation or released point binding differs")
        if role == "devtrain":
            n = event["step"]
            if event != self.scope["pairs"][str(self.seed)]["training"][n-1]:
                raise ValueError("WP08 encountered an exposure outside its paired order")
            self.pending = (receipt["observation"],n)

    @torch.no_grad()
    def _selector(self, actual, role, tile):
        key = role,tile
        if key not in self.selectors:
            _, graph, frame, _ = forward_released_observation(self.capture_model,actual,self.producer,role,
                graph_scale=self.scope["graph_scale"])
            check = self.scope["tiles"][role][str(tile)]
            if any(graph[name] != check[name] for name in ("grid","q","a0")):
                raise ValueError("WP08 CPU anchor graph differs from preregistration")
            self.selectors[key] = NativeLiveSlots(_entry(graph,frame,actual,role,tile),
                self.scope["budget_policies"][self.arm] if self.budgeted else _policy(self.arm,self.epoch_size),
                19000+self.seed,self.steps)
        return self.selectors[key]

    def registered_forward(self, model, actual, role, execution):
        started = perf_counter()
        observation = actual.receipt["observation"]
        expected_role,tile = self.lookup[observation]
        if role != expected_role or (role == "devtrain" and (self.pending is None or self.pending[0] != observation)):
            raise ValueError("Forward escaped the registered WP08 graph role")
        step = self.pending[1] if role == "devtrain" else None
        self.pending = None
        selector = self._selector(actual,role,tile)
        anchor_seconds = perf_counter()-started
        before = selector.cost.copy()
        output, graph, _, timing = forward_released_observation(model,actual,self.producer,role,
            graph_scale=self.scope["graph_scale"],selector=selector,training_step=step,execution=execution)
        if self.budgeted and step is not None:
            expected = self.scope["pairs"][str(self.seed)]["slot_exposures"][self.arm][step-1]
            observed = graph["live_support"]["snapshot"]["budget"]
            if [observed["cap"],observed["used"]] != expected:
                raise ValueError("Live used slots differ from registered geometry or schedule")
        elapsed = selector.cost["refresh_seconds"]-before["refresh_seconds"]
        timing["regional"] = dict(anchor_graph_seconds=anchor_seconds,
            selection_seconds=elapsed, strict_search_seconds=0.0, sparse_build_seconds=0.0,
            render_seconds=sum(timing["native_layers"]["render"]))
        return output,graph,timing

    def validate_history(self, spec, packet):
        if self.selectors:
            raise ValueError("Restore requires an unused paired graph provider")
        for row in packet["history"]:
            actual, labels, points = self.materialize("devtrain",row,self.producer)
            exposure = spec["training"][row["step"]-1]
            self.validate_observation(spec,actual,labels,points,exposure)
            graph = row["graph"]
            if (row["observation"] != actual.receipt["observation"] or row["labels"] != array_hash(labels)
                    or row["released"] != points.summary()
                    or row["supervised_area"] != len(points.points) or graph["q_shape"][0] != actual.receipt["pixels"]):
                raise ValueError("Saved WP08 training exposure or graph geometry differs")
            selector = self._selector(actual,"devtrain",row["tile"])
            support = graph["live_support"]
            if self.budgeted and support["refresh"] is not None:
                change = support["refresh"]
                rows, failures = candidates(selector,change["spectra"],change["graph"],change["epoch"])
                if rows != change["plan"]["rows"] or failures != change["plan"]["failures"]:
                    raise ValueError("Independent WP08 live candidate accounting differs")
            selector.replay(row["step"],support["snapshot"],support["refresh"])
            if self.budgeted:
                projected = spec["slot_exposures"][row["step"]-1]
                ledger = support["snapshot"]["budget"]
                if [ledger["cap"],ledger["used"]] != projected:
                    raise ValueError("Checkpoint support differs from its registered capacity or geometry")
            if support["a0_nnz"] != support["stage2_nnz"] or support["stage2_nnz"] != selector.base._nnz():
                raise ValueError("Saved WP08 graph violates the fixed degree inventory")
        self.pending = None
        for evaluation in packet["validation"]:
            if len(evaluation["rows"]) != len(spec["validation"]):
                raise ValueError("Saved WP08 validation omits released blocks")
            fused_losses = []
            for row,event in zip(evaluation["rows"],spec["validation"],strict=True):
                reference = self.scope["tiles"]["devval"][str(event["tile"])]
                live = row["graph"]["live_support"]
                if (any(row[k] != v for k,v in event.items()) or row["observation"] != reference["observation"]
                        or row["released"] != reference["release"] or live["refresh"] is not None
                        or live["snapshot"]["step"] or live["snapshot"]["epoch"]
                        or any(head["count"] != reference["release"]["points"] for head in row["scores"].values())):
                    raise ValueError("Saved WP08 validation reselected support or changed its denominator")
                fused_losses.append(row["scores"]["fused"]["nll_sum"])
            if sum(fused_losses) / self.scope["roles"]["devval"]["points"] != evaluation["fused_nll"]:
                raise ValueError("Saved WP08 validation fused loss differs")
