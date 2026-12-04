"""A factorial intervention on the order of complete, already admitted events."""

from collections import Counter, deque
from copy import deepcopy
from itertools import combinations
import math
from time import perf_counter

import numpy as np
import torch

from evaluation.classification_metrics import metrics_from_confusion
from model.research_config import digest
from transfer.curriculum_exposure import ExposureLedger, ExposurePlan
from transfer.curriculum_factorial import ARMS
from transfer.curriculum_observation_admission import RestrictedObservation, audited_forward
from transfer.curriculum_training import CurriculumRun
from transfer.g3_training import state_hash
from transfer.observation_policy import ObservationPolicy, evaluate_conditions
from transfer.xuzhou_multiscale import LR, SEED


HEADS = ("fused", "graph", "cnn")
FORMAT = "wp01-fixed-joint-event-order-v1"


def _sample(event):
    return event["tile_id"], event["anchor"], tuple(event["support_ids"])


def _mask(record):
    return tuple(record["selected_band_ids"]), record["selected_metadata_hash"]


def _pairs(keys, scores):
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    return iter(sorted(
        ((i, j) for group in groups.values() for i, j in combinations(group, 2) if scores[i] != scores[j]),
        key=lambda pair: (pair[0] - pair[1], *pair),
    ))


def build_orders(plan, policy, teacher):
    """Pair slots without reading outcomes. Reserve disjoint slots for the two factors."""
    registered = plan.to_dict()
    template = registered["events"]
    observation = policy.to_dict()["training"]
    support = registered["support"]
    if (len(observation) != len(template) or teacher["support"] != support
            or len(teacher["losses"]) != len(support["indices"])
            or any(not math.isfinite(v) or v < 0 for v in teacher["losses"])):
        raise ValueError("Frozen observation and teacher support must match the event budget")
    losses = dict(zip(support["indices"], teacher["losses"], strict=True))
    labels = dict(zip(support["indices"], support["labels"], strict=True))
    samples = [_sample(event) for event in template]
    masks = [_mask(row) for row in observation]
    difficulty = {
        "sample": [math.fsum(losses[v] for v in ids) / len(ids) for _, _, ids in samples],
        "observation": [-len(mask[0]) for mask in masks],
    }
    candidates = {
        "sample": _pairs(masks, difficulty["sample"]),
        "observation": _pairs(samples, difficulty["observation"]),
    }
    reserved = set()
    lanes = {factor: [] for factor in candidates}
    while candidates:
        for factor, eligible in list(candidates.items()):
            pair = next((p for p in eligible if reserved.isdisjoint(p)), None)
            if pair is None:
                del candidates[factor]
                continue
            reserved.update(pair)
            lanes[factor].append(pair)

    orders = {arm: list(range(plan.updates)) for arm in ARMS}
    stats = {}
    for axis, (factor, pairs) in enumerate(lanes.items()):
        moved, gap = 0, []
        for i, j in pairs:
            # Off uses a seed-only orientation, chosen without inspecting validation or difficulty.
            flip = int(digest((registered["seed"], factor, i, j))[-1], 16) % 2
            off = (j, i) if flip else (i, j)
            on = tuple(sorted((i, j), key=difficulty[factor].__getitem__))
            moved += off != on
            gap.append(difficulty[factor][on[1]] - difficulty[factor][on[0]])
            for arm, flags in ARMS.items():
                orders[arm][i], orders[arm][j] = on if flags[axis] else off
        if not moved:
            raise ValueError(f"Frozen event pool has no nondegenerate {factor} order contrast")
        stats[factor] = dict(pairs=len(pairs), changed_pairs=moved, mean_on_difficulty_gap=math.fsum(gap)/len(gap))

    records = []
    for sample, obs in zip(samples, observation, strict=True):
        tile, anchor, ids = sample
        denominators = dict(sorted(Counter(labels[i] for i in ids).items()))
        records.append(dict(tile=tile, anchor=anchor, support=list(ids), weights=[1.0]*len(ids),
                            loss_denominator=len(ids), class_denominators=denominators,
                            observation_record=obs["record_hash"], band_ids=obs["selected_band_ids"]))
    validate_orders(orders, records, samples, masks)
    masks_by_sample = {}
    for sample, mask, score in zip(samples, masks, difficulty["sample"], strict=True):
        masks_by_sample.setdefault((sample, score), set()).add(mask)
    compatible_rectangles = sum(
        len({len(mask[0]) for mask in left & right}) > 1
        for ((_, score_left), left), ((_, score_right), right) in combinations(masks_by_sample.items(), 2)
        if score_left != score_right
    )
    return orders, dict(
        event_multiset_sha256=digest(sorted(digest(row) for row in records)),
        joint_spectral_support_visits=sum(len(mask[0]) * len(event[2]) for event, mask in zip(samples, masks, strict=True)),
        sample_visits=sum(len(event[2]) for event in samples),
        band_visits=sum(len(mask[0]) for mask in masks),
        changed_order_hashes={arm: digest(rows) for arm, rows in orders.items()},
        factors=stats, simultaneous_factor_slots=0, compatible_crossed_sample_pairs=compatible_rectangles,
        band_count_histogram=dict(sorted((str(n), count) for n, count in Counter(len(m[0]) for m in masks).items())),
    )


def validate_orders(orders, records, samples, masks):
    if set(orders) != set(ARMS) or any(sorted(order) != list(range(len(records))) for order in orders.values()):
        raise ValueError("An arm omitted or duplicated a registered full joint event")
    joint = Counter(digest(row) for row in records)
    for order in orders.values():
        if Counter(digest(records[index]) for index in order) != joint:
            raise ValueError("Joint event exposure differs")
    sample = {arm: [samples[i] for i in order] for arm, order in orders.items()}
    obs = {arm: [masks[i] for i in order] for arm, order in orders.items()}
    if (sample["none"] != sample["o_only"] or sample["s_only"] != sample["s_plus_o"]
            or obs["none"] != obs["s_only"] or obs["o_only"] != obs["s_plus_o"]):
        raise ValueError("A factor changed the other factor's actual presentation")
    if sample["none"] == sample["s_only"] or obs["none"] == obs["o_only"]:
        raise ValueError("Degenerate sample or observation schedule")


class OrderedExposure(ExposurePlan):
    """Reuse the exposure ledger and carry the attested order into every cursor."""

    def __init__(self, native, order):
        value = native.to_dict()
        if sorted(order) != list(range(value["updates"])):
            raise ValueError("An event order must be a complete permutation")
        events = value["events"]
        value["events"] = [dict(events[i], step=n) for n, i in enumerate(order, 1)]
        value["resampling"] = "forbidden_joint_order_replay"
        value.pop("plan_hash")
        value["plan_hash"] = digest(value)
        self._value = value


class OrderedObservation(RestrictedObservation):
    """Validate original observation records with the normal metadata replay."""

    def __init__(self, original, order, *, full_only=False):
        value = original.to_dict()
        if sorted(order) != list(range(value["updates"])):
            raise ValueError("Invalid observation order")
        rows = value["training"]
        value["training"] = [rows[i] for i in order]
        value.pop("curriculum", None)
        value["schedule_rule"] = FORMAT
        if full_only:
            value["validation"] = {"full": value["validation"]["full"]}
        value.pop("policy_hash")
        value["policy_hash"] = digest(value)
        ObservationPolicy.__init__(self, value)


class OrderedSampler:
    """Consume the original RNG schedule while replaying the registered event order."""

    def __init__(self, sampler, scene, native, ordered):
        self.sampler = sampler
        self.tiles = scene.plan["tiles"]
        rng = np.random.default_rng(native.to_dict()["seed"])
        self.slots = {}
        for step in range(1, native.updates + 1):
            key = digest(rng.bit_generator.state)
            original = native.event(step)
            drawn, anchor = sampler.draw(rng)
            if key in self.slots or (drawn["id"], anchor) != (original["tile_id"], original["anchor"]):
                raise ValueError("Native sampling RNG disagrees with registered exposure")
            self.slots[key] = (original, ordered.event(step))

    def draw(self, rng):
        try:
            original, ordered = self.slots[digest(rng.bit_generator.state)]
        except KeyError as error:
            raise ValueError("Unknown registered sampling RNG cursor") from error
        drawn, anchor = self.sampler.draw(rng)
        if (drawn["id"], anchor) != (original["tile_id"], original["anchor"]):
            raise ValueError("Original sampling RNG draw differs")
        return self.tiles[ordered["tile_id"]], ordered["anchor"]


class JointOrderRun(CurriculumRun):
    FORMAT = FORMAT
    FAILURE_FORMAT = "wp01-fixed-joint-event-order-failure-v1"

    def __init__(self, source, scene, record, *, plan, policy, lr, torch_seed, expected_source_state,
                 expected_plan_hash, expected_policy_hash, observation_policy, expected_observation_hash, trial):
        arm, order, original, witness = trial
        ordered = OrderedExposure(plan, order)
        expected_digests = witness["changed_order_hashes"]
        if (arm not in ARMS or digest(order) != expected_digests[arm] or policy is not None
                or expected_policy_hash is not None or lr != LR or torch_seed != plan.to_dict()["seed"]
                or expected_plan_hash != ordered.plan_hash or observation_policy is None
                or observation_policy.policy_hash != expected_observation_hash
                or source.backbone.graph_mode != "learned" or source.backbone.graph_assignment_mode != "learned"
                or source.backbone.coverage_modulation is not None or source.backbone.adapter.cache_attention):
            raise ValueError("Joint schedule, initialization, graph or optimizer contract differs")
        super().__init__(source, scene, record, plan=plan, policy=None, lr=lr, torch_seed=torch_seed,
                         expected_source_state=expected_source_state, expected_plan_hash=plan.plan_hash,
                         expected_policy_hash=None)
        self.plan = ordered
        self.sampler = OrderedSampler(self.sampler, scene, plan, self.plan)
        self.ledger = ExposureLedger(self.plan)
        self.observation_policy = observation_policy
        self.validation_policy = OrderedObservation(original, list(range(plan.updates)), full_only=True)
        self.observation_policy.validate(scene, record, plan.updates)
        self.frozen_observations = self.observation_policy.to_dict()["training"]
        self.recent_validation = deque(maxlen=2)
        self.timings = {"train_forward": [], "development_validation": []}
        self.spec.update(exposure_hash=self.plan.plan_hash, observation_policy_hash=expected_observation_hash,
                         ordering=dict(arm=arm, native_exposure=plan.plan_hash,
                                       native_observation=original.policy_hash, witness=witness,
                                       slot_order_sha256=digest(order), validation_policy=self.validation_policy.policy_hash))
        self.contract_hash = digest(self.spec)
        self._seal()

    def _training_forward(self, tile, step, extra):
        started = perf_counter()
        result, self.forward_evidence = audited_forward(
            self.model, self.scene, self.record, tile, extra["observation_view"], self.frozen_observations[step-1]
        )
        self.timings["train_forward"].append(perf_counter() - started)
        return result

    def _evaluate(self, model):
        started = perf_counter()
        full = evaluate_conditions(model, self.scene, self.record, self.validation_policy)["conditions"]["full"]
        heads = {
            head: dict(nll=full[head]["nll"], oa=full[head]["oa"], confusion=full[head]["confusion_matrix"],
                       count=full[head]["count"], support=[v["support"] for v in full[head]["per_class"]],
                       recall=[v["recall"] for v in full[head]["per_class"]])
            for head in HEADS
        }
        self.recent_validation.append(heads)
        self.timings["development_validation"].append(perf_counter() - started)
        return heads["fused"]

    def _history_extensions(self, outputs):
        return dict(forward_evidence=self.forward_evidence, validation_heads=self.recent_validation[-1])

    def _history_extension_keys(self):
        return {"forward_evidence", "validation_heads"}

    def _validate_history_extensions(self, row):
        frozen = self.frozen_observations[row["step"] - 1]
        seen = row["forward_evidence"]
        heads = row["validation_heads"]
        if (seen["band_ids"] != frozen["selected_band_ids"] or seen["band_count"] != len(frozen["selected_positions"])
                or not seen["graph_features_sha256"] or set(heads) != set(HEADS) or heads["fused"] != row["validation"]):
            raise ValueError("Observed bands, graph or validation history differs")
        for val in heads.values():
            result = metrics_from_confusion(val["confusion"], self.record["classes"])
            if (val["oa"] != result["oa"] or val["count"] != result["count"]
                    or val["support"] != [5]*self.scene.classes
                    or val["support"] != [v["support"] for v in result["per_class"]]
                    or val["recall"] != [v["recall"] for v in result["per_class"]]
                    or not math.isfinite(val["nll"]) or val["nll"] < 0):
                raise ValueError("Three-head development metric or class denominator changed")

    @classmethod
    def load(cls, source, scene, record, path, *, plan, trial, selector_seed, expected_sha256, expected_contract_hash):
        if selector_seed != SEED:
            raise ValueError("Unknown registered restore selector")
        _, order, original, _ = trial
        obs = OrderedObservation(original, order)
        run = CurriculumRun.load.__func__(
            cls, source, scene, record, path, plan=plan, policy=None, observation_policy=obs,
            expected_sha256=expected_sha256, expected_contract_hash=expected_contract_hash,
            constructor_kwargs={"trial": trial},
        )
        if run.completed:
            expected = [run.history[step-1]["validation_heads"] for step in (run.selected_step, run.completed)]
            if list(run.recent_validation) != expected:
                raise ValueError("Selected or last three-head evaluation changed on restore")
        return run


def new_run(source, scene, record, plan, trial):
    _, order, original, _ = trial
    obs = OrderedObservation(original, order)
    return JointOrderRun(
        source, scene, record, plan=plan, policy=None, lr=LR, torch_seed=plan.to_dict()["seed"],
        expected_source_state=state_hash(source), expected_plan_hash=OrderedExposure(plan, order).plan_hash,
        expected_policy_hash=None, observation_policy=obs, expected_observation_hash=obs.policy_hash, trial=trial,
    )
