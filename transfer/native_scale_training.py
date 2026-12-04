"""Preregistered native-grid training, exact continuation and endpoint replay."""

from copy import deepcopy
from contextlib import nullcontext
from functools import partial
from itertools import product
import io
import random
from time import perf_counter

import numpy as np
import torch

from joint_training import _restore_rng, _rng_state
from model.research_config import digest
from model.task_losses import detached_loss_values
from research_runtime import tensor_hash
from transfer.development_bank import _atomic_new
from transfer.development_bank_training import _baseline, _initial, _state
from transfer.development_blocks import array_hash
from transfer.g3_training import state_hash
from transfer.native_scale_fixture import BANDS, PROFILES, Fixture, condition_for, registration
from transfer.native_scale_observation import EDGE_POLICY, FACTORS, forward, head_hashes
from transfer.native_scale_supervision import PURITY_DENOMINATOR, PURITY_NUMERATOR, loss, metrics
from transfer.spatial_multiscale import ARMS, initialize
from transfer.xuzhou_multiscale_audit import _exact


FORMAT = "wp07-native-scale-continuation-v1"
DEVICE_FORMAT = "wp07-native-scale-device-continuation-v1"
SEEDS = (64,512,2048)
CPU = torch.device("cpu")
MAIN = (96,7,12,"mixture")
HARD = (24,7,6,"high_purity")
EFFECT = dict(nll_margin=0.005, min_paired_seeds=3, min_matched_weight_change=1e-7,
              projected_oa_tolerance=0.01, rare_recall_tolerance=0.05,
              rare_definition="last four planted classes")
SLOTS = tuple((f,b,p) for f,b,p in product(FACTORS,BANDS,PROFILES) if not (f==4 and p in ("c","d")))
VAL_SLOTS = ((1,"full","a"),(1,BANDS[1],"c"),(2,"full","d"),(2,BANDS[1],"b"),
             (4,"full","a"),(4,BANDS[1],"b"))
DEVICE_SLOTS = (*VAL_SLOTS, (1,"full","b"), (1,BANDS[1],"d"), (2,"full","a"),
                (2,BANDS[1],"c"), (4,"full","b"), (4,BANDS[1],"a"))


def baseline(classes, seed):
    from types import SimpleNamespace
    return _baseline(SimpleNamespace(scene=registration(classes)["dataset"],classes=classes),seed)


def contract(classes, seed, arm, producer, *, mode="mixture", numeric=None):
    if seed not in SEEDS or arm not in ARMS or not isinstance(producer,str) or not producer:
        raise ValueError("Invalid native campaign seed, arm or producer")
    if numeric is not None:
        if mode != "mixture":
            raise ValueError("Device short run uses the frozen mixture supervision")
        steps,prefix,interval = 12,5,6
    elif mode=="high_purity":
        if seed!=64 or arm!="joint":
            raise ValueError("Hard supervision has two fixed nine/twenty-two class recovery controls")
        steps,prefix,interval,_ = HARD
    elif mode=="mixture":
        steps,prefix,interval,_ = MAIN
    else:
        raise ValueError("Unknown native supervision mode")
    fixture = registration(classes)
    train = Fixture(classes,"devtrain")
    rng = np.random.default_rng(seed)
    orders = [int(i) for _ in range(steps//len(train.tiles)) for i in rng.permutation(train.tiles)]
    schedule = []
    slots = SLOTS if numeric is None else DEVICE_SLOTS
    for clock,tile in enumerate(orders,1):
        factor,band,profile = slots[(clock-1)%len(slots)]
        schedule.append(dict(step=clock,tile=tile,factor=factor,band=band,profile=profile,condition="matched"))
    val = [dict(tile=tile,factor=factor,band=band,profile=profile,condition="matched")
           for tile,(factor,band,profile) in product(Fixture(classes,"devval").tiles,VAL_SLOTS)]
    source = baseline(classes,seed)
    model = initialize(source,arm,seed+7321)
    registered = dict(format=FORMAT,producer=producer,classes=classes,seed=seed,arm=arm,supervision=mode,
                steps=steps,prefix=prefix,events=list(range(0,steps+1,interval)),training=schedule,validation=val,
                module_seed=seed+7321,rng_seed=seed+15000,learning_rate=0.0001,
                edge=EDGE_POLICY,graph_scale_native_pixels=16,fixture=fixture,
                area_weights="represented_original_pixels",
                purity=[PURITY_NUMERATOR,PURITY_DENOMINATOR],selection="first_min_mixture_fused_nll",
                effect=dict(EFFECT),initialization=_initial(model,source),
                parameters=sum(param.numel() for param in model.parameters()),real_updates=0)
    if numeric is not None:
        registered.update(format=DEVICE_FORMAT,numeric=deepcopy(numeric))
    return registered


@torch.no_grad()
def evaluate_validation(model, events, step, materialize, forward_view, *, released=None,
                        detailed=False, observe=None, calibration=False):
    """Evaluate the registered views, preserving the evidence for unlabeled blocks."""
    rows = []
    totals = None
    if calibration:
        from transfer import native_development_calibration as capture, native_released_training
        from transfer.native_released_real import RealReleasedRun

        if released is not native_released_training and (
            type(released) is not RealReleasedRun or released.development_calibration != capture.PROTOCOL
        ):
            raise ValueError("Calibration requires a separately approved released devval provider")
        totals = capture.Calibration(events)
    model.eval()
    for event in events:
        actual, labels, targets = materialize(event)
        if totals is not None:
            totals.verify_next(event, actual, targets)
        output, graph, condition = forward_view(actual, "devval", event["condition"])
        if totals is None:
            observed = (metrics(output, actual, labels, targets, detailed=detailed) if released is None else
                        released.scores(output, targets, detailed=detailed))
        else:
            observed = released.scores(output, targets, detailed=detailed,
                                       observe_probabilities=partial(totals.observe, event["band"], targets))
        row = dict(**event, observation=actual.receipt["observation"], labels=array_hash(labels),
                   condition_key=None if condition is None else condition.source_key,
                   area=int(targets.area.sum()), heads=head_hashes(output, actual), graph=graph, scores=observed)
        if released is not None:
            row["released"] = targets.summary()
            if hasattr(released, "stage_evidence"):
                row.update(released.stage_evidence(actual))
        if totals is not None:
            totals.record_view(event, row)
        rows.append(row)
        if observe is not None:
            observe(event, actual, output, targets)
    denominator = sum(row["scores"]["fused"]["count"] for row in rows)
    if denominator <= 0:
        raise ValueError("Validation requires at least one labeled point across its registered views")
    numerator = sum(row["scores"]["fused"]["nll_sum"] for row in rows)
    value = dict(step=step, fused_nll=numerator/denominator, rows=rows)
    if totals is not None:
        value["calibration"] = totals.finish(step)
    return value


def validate_adam(optimizer, saved, cursor):
    """Validate the positional Adam mapping before PyTorch can silently remap it."""
    current = optimizer.state_dict()["param_groups"]
    groups = saved["param_groups"]
    if ([group["params"] for group in groups] != [group["params"] for group in current]
            or any(saved_group != current_group
                   for saved_group, current_group in zip(groups, current, strict=True))):
        raise ValueError("Native Adam parameter order or configuration differs")
    parameters = {
        index: parameter
        for group, bound in zip(groups, optimizer.param_groups, strict=True)
        for index, parameter in zip(group["params"], bound["params"], strict=True)
    }
    slots = saved["state"]
    if bool(slots) != (cursor > 0) or not slots.keys() <= parameters.keys():
        raise ValueError("Native Adam cursor or parameter identity differs")
    for index, slot in slots.items():
        step = slot.get("step")
        if not torch.is_tensor(step) or step.ndim != 0 or step.item() != cursor:
            raise ValueError("Native Adam cursor differs")
        parameter = parameters[index]
        if set(slot) != {"step", "exp_avg", "exp_avg_sq"} or any(
                not torch.is_tensor(moment) or moment.shape != parameter.shape
                or moment.dtype != parameter.dtype or moment.layout != torch.strided
                or not torch.isfinite(moment).all().item()
                for name, moment in slot.items() if name != "step"):
            raise ValueError("Native Adam moment layout differs")


class Run:
    def __init__(self, registered, producer, *, execution=None, released=None):
        numeric = None if execution is None else execution.numeric
        clean = deepcopy(registered)
        if released is not None:
            from transfer import native_released_training
            from transfer.native_released_real import RealReleasedRun
            if released is not native_released_training and type(released) is not RealReleasedRun:
                from transfer.spatial_coverage_training import SpatialReleasedFixture
                from transfer.band_graph_fixture import BandGraphFixture
                from transfer.band_scale_fixture import BandScaleFixture
                from transfer.native_coverage_queue import CoverageFixture
                providers = (SpatialReleasedFixture, BandGraphFixture, BandScaleFixture, CoverageFixture)
                from transfer.native_long_campaign import MatchedProvider
                from transfer.native_positive_training import PositiveProvider
                from transfer.native_production_provider import ProductionProvider
                from transfer.native_mechanism_edges import EdgeProvider
                from transfer.native_paired_head import PairedHeadProvider
                from transfer.native_external_paired import ExternalPairedProvider
                from transfer.wp_paired_structure import StructuralProvider
                from transfer.native_live_pair import PairedRefreshProvider
                from transfer.wp06_released_fixed_masks import FixedMaskProvider
                if (type(released) not in (MatchedProvider, ProductionProvider, ExternalPairedProvider, StructuralProvider,
                                           PairedRefreshProvider, FixedMaskProvider)
                        and (type(released) not in (*providers, PositiveProvider, EdgeProvider, PairedHeadProvider) or not released.is_synthetic)):
                    raise ValueError("Unknown released supervision provider")
        self._capacity = None
        self._region_action = None
        if released is not None and released is native_released_training:
            from monitoring import released_region

            if clean["format"] == released_region.RECOVERY:
                self._region_action = released_region
        if released is not None and released is native_released_training:
            from transfer import native_released_capacity
            if clean["format"] == native_released_capacity.FORMAT:
                self._capacity = native_released_capacity
        if self._capacity is not None:
            expected = self._capacity.experiment(clean["classes"], clean["seed"], clean["arm"], clean["factor"],
                                                 clean["intervention"], producer, numeric=numeric)
        elif self._region_action is not None:
            expected = self._region_action.recovery_contract(
                clean["classes"], clean["seed"], clean["arm"], clean["factor"], producer,
                clean["region_operation"], numeric)
        elif released is not None and released is native_released_training and "development_calibration" in clean:
            expected = released.contract(clean["classes"], clean["seed"], clean["arm"], clean["factor"],
                                         producer, numeric=numeric, calibration=True)
        else:
            expected = (contract(clean["classes"],clean["seed"],clean["arm"],producer,
                                 mode=clean["supervision"],numeric=numeric) if released is None else
                        released.contract(clean["classes"], clean["seed"], clean["arm"], clean["factor"], producer,
                                          numeric=numeric))
        if clean != expected:
            raise ValueError("Native training registration, grid, supervision or producer differs")
        self._contract = clean
        self.producer = producer
        self.execution = execution
        self._released = released
        self.device = CPU if numeric is None else torch.device(numeric["device"])
        source = (baseline(clean["classes"],clean["seed"]) if released is None or released is native_released_training
                  else released.baseline(clean["seed"]))
        factory = initialize if self._capacity is None else self._capacity.model
        if hasattr(released, "model_factory"):
            factory = released.model_factory
        self.model = factory(source, clean["arm"], clean["module_seed"]).to(self.device)
        options = {} if numeric is None else {"foreach":False,"fused":False}
        self.optimizer = torch.optim.Adam(self.model.parameters(),lr=clean["learning_rate"],**options)
        self._train, self._val = (("devtrain", "devval") if released is not None and released is not native_released_training
                                  else (Fixture(clean["classes"],"devtrain"), Fixture(clean["classes"],"devval")))
        self._history, self._validation, self._selected = [], [], None
        self.timing = dict(train_update_seconds=0.,validation_seconds=0.,transform_seconds=0.,
                           forward_seconds=0.,graph_seconds=0.)
        if clean.get("architecture",{}).get("backend")=="region_support":
            self.timing.update({key:0. for key in ("region_anchor_seconds","region_selection_seconds",
                "region_strict_search_seconds","region_cpu_sparse_seconds","region_render_seconds")})
        self._fresh = tuple(clean["initialization"]["fresh"])

    @property
    def registered(self):
        return deepcopy(self._contract)

    def _materialize(self, fixture, event):
        start = perf_counter()
        if self._released is not None:
            result = self._released.materialize(fixture, event, self.producer)
            actual, labels, targets = result
            self._released.validate_observation(self._contract, actual, labels, targets, event)
        else:
            result = fixture.materialize(event["tile"],event["factor"],event["band"],event["profile"],self.producer)
        if self.execution is not None and self._released is None:
            actual,labels,targets = result
            self.execution.validate_observation(self._contract["classes"],actual.receipt["role"],event,
                                                actual,array_hash(labels),targets)
        self.timing["transform_seconds"] += perf_counter()-start
        return result

    def _forward(self, actual, role, intervention):
        if hasattr(self._released, "registered_forward"):
            out, graph, timing = self._released.registered_forward(self.model,actual,role,self.execution)
            self.timing["forward_seconds"] += timing["forward_seconds"]
            self.timing["graph_seconds"] += sum(timing["graph_seconds"])
            if "regional" in timing:
                details = timing["regional"]
                self.timing["region_anchor_seconds"] += details["anchor_graph_seconds"]
                self.timing["region_selection_seconds"] += details["selection_seconds"]
                self.timing["region_strict_search_seconds"] += details["strict_search_seconds"]
                self.timing["region_cpu_sparse_seconds"] += details["sparse_build_seconds"]
                self.timing["region_render_seconds"] += details["render_seconds"]
            return out, graph, None
        if hasattr(self._released, "selection_condition"):
            condition = self._released.selection_condition(actual, self._contract)
        elif self._capacity is not None:
            condition = self._capacity.condition(actual, self._contract["intervention"])
        else:
            condition = None if actual.receipt["synthetic_profile"] is None else condition_for(actual,intervention)
        timed = {}
        kwargs = dict(condition=condition, timed=timed, execution=self.execution,
                      graph_scale=self._contract.get("registered_graph_scale"))
        if hasattr(self._released, "graph_override"):
            kwargs["graph_override"] = self._released.graph_override(actual)
        graph_context = nullcontext()
        if self._region_action is not None and self._contract["region_operation"] == "zero":
            graph_context = self._region_action.region_action(self.model.backbone, self._region_action.RegionAction("zero"))
        with graph_context:
            out, graph = forward(self.model, actual, self.producer, role, **kwargs)
        self.timing["forward_seconds"] += timed["forward_seconds"]
        self.timing["graph_seconds"] += sum(timed["graph_seconds"])
        return out,graph,condition

    def evaluate(self, step, *, detailed=False, observe=None):
        started = perf_counter()
        value = evaluate_validation(self.model, self._contract["validation"], step,
            lambda event: self._materialize(self._val, event), self._forward, released=self._released,
            detailed=detailed, observe=observe, calibration="development_calibration" in self._contract)
        self.timing["validation_seconds"] += perf_counter()-started
        return value

    def _record_validation(self, step):
        value = self.evaluate(step)
        if self._contract.get("frozen_stage_protocol"):
            value["state_sha256"] = state_hash(self.model)
        self._validation.append(value)
        if self._selected is None or value["fused_nll"]<self._selected["fused_nll"]:
            self._selected = dict(step=step,fused_nll=value["fused_nll"],state=_state(self.model))

    def start(self):
        if self._validation:
            raise ValueError("Native run is already started")
        seed = self._contract["rng_seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(seed)
        self._record_validation(0)

    def update(self, requested):
        cursor = len(self._history)
        if (not self._validation or cursor>=self._contract["steps"]
                or requested!=self._contract["training"][cursor]):
            raise ValueError("Update differs from the next registered native exposure")
        event = self._contract["training"][cursor]
        started = perf_counter()
        actual,labels,targets = self._materialize(self._train,event)
        # Empty eligible supervision is rejected before changing optimizer
        # state, gradients, model mode or the exposure cursor.
        values, mask = targets.weights(self._contract["supervision"])
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        out,graph,condition = self._forward(actual,"devtrain",event["condition"])
        terms = loss(out,values,mask)
        if not torch.isfinite(terms["total"]):
            raise ValueError("Nonfinite native supervision")
        named = dict(self.model.named_parameters())
        before = {name:tensor_hash(named[name]) for name in self._fresh}
        terms["total"].backward()
        grads = {name:None if named[name].grad is None else float(named[name].grad.abs().sum())
                 for name in self._fresh}
        self.optimizer.step()
        self._history.append(dict(**event,observation=actual.receipt["observation"],labels=array_hash(labels),
            condition_key=None if condition is None else condition.source_key,
            gsd_m=None if condition is None else condition.gsd_m,area=int(targets.area.sum()),
            supervised_area=int(mask[:,0].sum()),histogram=array_hash(targets.histogram),
            heads=head_hashes(out,actual),graph=graph,loss=detached_loss_values(terms),
            fresh={name:dict(gradient_l1=grads[name],changed=tensor_hash(named[name])!=before[name])
                   for name in self._fresh}))
        if self._released is not None:
            self._history[-1]["released"] = targets.summary()
            if hasattr(self._released, "stage_evidence"):
                self._history[-1].update(self._released.stage_evidence(actual))
        self.timing["train_update_seconds"] += perf_counter()-started
        if event["step"] in self._contract["events"]:
            self._record_validation(event["step"])

    def pack(self):
        optimizer = deepcopy(self.optimizer.state_dict())
        for state in optimizer["state"].values():
            for name,value in state.items():
                if torch.is_tensor(value):
                    state[name] = value.detach().cpu()
        return dict(format=self._contract["format"],registration=digest(self._contract),cursor=len(self._history),
                    model=_state(self.model),optimizer=optimizer,rng=_rng_state(self.device),
                    history=deepcopy(self._history),validation=deepcopy(self._validation),
                    selected=deepcopy(self._selected))

    def restore(self, value, cursor):
        packet = deepcopy(value)
        expected = self._contract["training"][:cursor]
        if (packet["format"]!=self._contract["format"] or packet["registration"]!=digest(self._contract)
                or (packet["rng"]["cuda"] is None)!=(self.device.type=="cpu")
                or packet["cursor"]!=cursor or len(packet["history"])!=cursor
                or [x["step"] for x in packet["validation"]] != [x for x in self._contract["events"] if x<=cursor]
                or any({k:a[k] for k in b}!=b for a,b in zip(packet["history"],expected,strict=True))):
            raise ValueError("Native checkpoint registration or cursor differs")
        if self._released is not None:
            self._released.validate_history(self._contract, packet)
        elif self.execution is not None:
            self.execution.validate_history(self._contract,packet,cursor)
        if "development_calibration" in self._contract:
            from transfer.native_development_calibration import verify

            for completed in packet["validation"]:
                verify(completed, self._contract["validation"])
        selected = min(packet["validation"],key=lambda x:x["fused_nll"])
        if any(packet["selected"][key]!=selected[key] for key in ("step","fused_nll")):
            raise ValueError("Native checkpoint selection differs")
        validate_adam(self.optimizer, packet["optimizer"], cursor)
        self.model.load_state_dict(packet["model"],strict=True)
        if self._contract.get("frozen_stage_protocol") and cursor in self._contract["events"]:
            if packet["validation"][-1]["state_sha256"] != state_hash(self.model):
                raise ValueError("Frozen development stage checkpoint differs")
        self.optimizer.load_state_dict(packet["optimizer"])
        self._history, self._validation, self._selected = packet["history"],packet["validation"],packet["selected"]
        _restore_rng(packet["rng"],self.device)


def execute(registered, phase, path, producer, prior=None, *, execution=None, released=None, progress=None):
    run = Run(registered,producer,execution=execution,released=released)
    spec = run.registered
    if released is not None and spec.get("release") is not None:
        released.check_destination(path)
    prefix,steps = spec["prefix"],spec["steps"]
    start,end = {"full":(0,steps),"prefix":(0,prefix),"resume":(prefix,steps),"completed":(steps,steps)}[phase]
    if (start>0)!=(prior is not None) or path.exists():
        raise ValueError("Native phase requires the pinned predecessor and a new destination")
    if start:
        run.restore(prior,start)
    else:
        run.start()
    for event in spec["training"][start:end]:
        run.update(event)
        if progress is not None:
            progress(event["step"])
    packet = run.pack()
    if phase=="completed" and not _exact(prior,packet):
        raise ValueError("Completed native re-entry changed state")
    with io.BytesIO() as buffer:
        torch.save(packet,buffer)
        _atomic_new(path,buffer.getvalue())
    return dict(phase=phase,updates=end-start,state=state_hash(run.model),selected=packet["selected"]["step"],
                timing=run.timing)
