"""Registered label-blind fixed A2 masks for released WP06 paired training."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from math import hypot, sqrt
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from evaluation.frozen_training_stages import json_pin, require
from evaluation.k10_matched_edges import discover_motifs, sparse_graph
from evaluation.wp06_coverage import geometric_order, masks_at_depth, materialize, row_sums
from model.graph_state import GraphState
from model.research_config import digest
from research_runtime import tensor_hash
from transfer import native_live_pair as source
from transfer.band_graph_control import FixedNativeGraph
from transfer.development_bank_training import _initial
from transfer.g3_training import state_hash
from transfer.native_released_points import HEADS, LOSS, MODE, scores
from transfer.native_scale_observation import EDGE_POLICY, forward
from transfer.p4_runtime_device import CPU, CUDA_FP64_WEIGHT
from transfer.wp08_compact_journal import FORMAT as COMPACT_FORMAT
from scripts.audit_paviau_fixed_graph import distance_key


PLAN = "wp06_released_fixed_a2_binned_proposal_v1"
RELEASE = "wp06_released_fixed_a2_binned_approval_v1"
ENGINEERING = "wp06_fixed_a2_engineering_approval_v1"
COMPACT_PLAN = "wp06_released_fixed_a2_compact_proposal_v2"
COMPACT_RELEASE = "wp06_released_fixed_a2_compact_approval_v2"
COMPACT_ENGINEERING = "wp06_fixed_a2_compact_engineering_approval_v2"
PLAN_SCHEMAS = (PLAN, COMPACT_PLAN)
ENGINEERING_SCHEMAS = (ENGINEERING, COMPACT_ENGINEERING)
CHECKPOINT = "wp06_released_fixed_a2_checkpoint_v1"
ARMS = ("full","important","low_weight","random_67242","random_67243")
NORMS = ("retained","fixed_row_mass")
DEFAULT_EDGE_BUDGET = 4
VALID_EDGE_BUDGETS = (1, 2, 3, 4)
POLICY = dict(version="wp06_binned_two_switches_v1",distance_bins_pixels=[8,16,32,64,128,256],
              delete_fraction_cap=.10,motif_cap=2,traversal_seed=67241,
              strata_axis=4,random_seeds=[67242,67243],
              validation="common_full_frozen_a2",fallback="all_arms_full",
              hypothesis="larger matched A2 weight removal hurts fused accuracy relative to low-weight and repeated random")


POLICIES = {
    "binned":POLICY,
    "exact":dict(POLICY,version="wp06_exact_nominal_two_switches_v1",distance_bins_pixels=None),
}


def validate_contract_options(edge_budget=DEFAULT_EDGE_BUDGET, edge_disjoint=False):
    require(not isinstance(edge_budget, bool) and isinstance(edge_budget, int)
            and edge_budget in VALID_EDGE_BUDGETS,
            f"Unsupported WP06 edge_budget: {edge_budget!r}; expected one of {VALID_EDGE_BUDGETS}")
    require(isinstance(edge_disjoint, bool), "edge_disjoint must be a boolean")
    require(not (edge_disjoint and edge_budget != DEFAULT_EDGE_BUDGET),
            "edge_disjoint matching requires edge_budget == 4")
    return edge_budget, edge_disjoint


def policy_for(metric, edge_budget=DEFAULT_EDGE_BUDGET, edge_disjoint=False):
    require(metric in POLICIES, f"Unknown WP06 metric: {metric!r}")
    validate_contract_options(edge_budget, edge_disjoint)
    base = POLICIES[metric]
    if edge_budget == DEFAULT_EDGE_BUDGET and not edge_disjoint:
        return base
    if edge_disjoint:
        return dict(base, version=f"{base['version']}_edge_disjoint",
                    edge_budget=edge_budget, matching_mode="edge_disjoint_k22")
    return dict(base, version=f"{base['version']}_eb{edge_budget}_receiver_bin",
                edge_budget=edge_budget, motif_cap=None, matching_mode="receiver_bin_matched")


class ReleasedFixedGraph(FixedNativeGraph):
    def verify(self, actual):
        if self.view_hash != actual.receipt["observation"]:
            raise ValueError("Fixed WP06 graph belongs to another released observation")


def measure_mask(mask, centers, n):
    edges = [divmod(i,n) for i in mask]
    distances = sorted(hypot(*(centers[r]-centers[c])) for r,c in edges)
    return dict(receivers=[list(x) for x in sorted(Counter(r for r,_ in edges).items())],
                senders=[list(x) for x in sorted(Counter(c for _,c in edges).items())], nnz=len(edges),
                distance_bins=np.bincount(np.searchsorted(POLICY["distance_bins_pixels"],distances,side="right"),
                                           minlength=len(POLICY["distance_bins_pixels"])+1).tolist(),
                distances=distances)


def _discover_edge_disjoint_motifs(graph, centers, contract, order):
    """Enumerate edge-disjoint weight-discriminated K2,2 switches with equal binned distances."""
    graph = sparse_graph(graph)
    n = graph.shape[0]
    coordinates = np.asarray(centers, dtype=np.float64)
    require(coordinates.shape == (n, 2) and np.isfinite(coordinates).all(), "Invalid native graph coordinates")
    receiver_ids, sender_ids = graph.indices().numpy()
    weights = dict(zip(zip(receiver_ids.tolist(), sender_ids.tolist()), graph.values().tolist(), strict=True))
    bins = np.square(contract["distance_bins_pixels"])
    squared = ((coordinates[receiver_ids] - coordinates[sender_ids]) ** 2).sum(1)
    distance_bins = dict(zip(weights, np.searchsorted(bins, squared, side="right").tolist(), strict=True))
    incoming = [[] for _ in range(n)]
    outgoing = [set() for _ in range(n)]
    for row, col in weights:
        if row != col:
            incoming[row].append(col)
            outgoing[col].add(row)
    e_off = len(weights) - n
    limit = min(int(e_off * contract["delete_fraction_cap"]) // 2, contract["motif_cap"])
    rank = {node: i for i, node in enumerate(order)}
    used_edges = set()
    motifs = []
    equal_mass = 0
    for first in order:
        if len(motifs) == limit:
            break
        available = sorted(incoming[first], key=rank.get)
        for left, right in combinations(available, 2):
            for second in sorted(outgoing[left] & outgoing[right], key=rank.get):
                if rank[second] <= rank[first]:
                    continue
                diagonal = [(first, left), (second, right)]
                alternate = [(first, right), (second, left)]
                all_edges = set(diagonal) | set(alternate)
                if all_edges & used_edges:
                    continue
                if sorted(distance_bins[e] for e in diagonal) != sorted(distance_bins[e] for e in alternate):
                    continue
                a, b = (sum(weights[edge] for edge in pair) for pair in (diagonal, alternate))
                if a == b:
                    equal_mass += 1
                    continue
                motifs.append((diagonal, alternate) if a > b else (alternate, diagonal))
                used_edges.update(all_edges)
                break
            if len(motifs) == limit:
                break
    return motifs, {"distinct_weight_motifs": len(motifs), "equal_mass_rejections": equal_mass,
                    "motif_cap": limit, "incoming_off_diagonal_edges": e_off,
                    "matching_mode": "edge_disjoint_k22"}


def _discover_receiver_bin_masks(graph, centers, contract, order, edge_budget):
    """Select 4 distinct receiver- and distance-bin-matched k-edge masks with strict weight ordering."""
    graph = sparse_graph(graph)
    n = graph.shape[0]
    coordinates = np.asarray(centers, dtype=np.float64)
    require(coordinates.shape == (n, 2) and np.isfinite(coordinates).all(), "Invalid native graph coordinates")
    receiver_ids, sender_ids = graph.indices().numpy()
    weights = dict(zip(zip(receiver_ids.tolist(), sender_ids.tolist()), graph.values().tolist(), strict=True))
    e_off = len(weights) - n
    cap_edges = int(e_off * contract["delete_fraction_cap"])
    stats = {"edge_budget": edge_budget, "cap_edges": cap_edges,
             "incoming_off_diagonal_edges": e_off, "matching_mode": "receiver_bin_matched"}
    if cap_edges < edge_budget:
        return None, stats, "delete_fraction_cap_below_edge_budget"
    bins = np.square(contract["distance_bins_pixels"])
    squared = ((coordinates[receiver_ids] - coordinates[sender_ids]) ** 2).sum(1)
    distance_bins = dict(zip(weights, np.searchsorted(bins, squared, side="right").tolist(), strict=True))
    in_deg = Counter(r for r, c in weights if r != c)
    by_receiver_bin = {}
    for (r, c), w in weights.items():
        if r != c:
            by_receiver_bin.setdefault((r, distance_bins[(r, c)]), []).append((c, w))
    seeds = contract["random_seeds"]
    for receiver in order:
        if in_deg[receiver] - edge_budget < 1:
            continue
        bins_for_r = sorted({b for (r, b) in by_receiver_bin if r == receiver})
        for bin_id in bins_for_r:
            candidates = sorted(by_receiver_bin[(receiver, bin_id)], key=lambda item: item[0])
            if len(candidates) < edge_budget:
                continue
            subsets = []
            for comb in combinations(candidates, edge_budget):
                edge_ids = sorted(receiver * n + c for c, _ in comb)
                total_w = sum(w for _, w in comb)
                subsets.append((total_w, tuple(edge_ids)))
            if len(subsets) < len(ARMS) - 1:
                continue
            subsets.sort(key=lambda item: (item[0], item[1]))
            low_w, low_mask = subsets[0]
            high_w, high_mask = subsets[-1]
            middle = [item for item in subsets[1:-1] if low_w < item[0] < high_w]
            if len(middle) < len(seeds):
                continue
            chosen = {"full": [], "important": list(high_mask), "low_weight": list(low_mask)}
            used = {high_mask, low_mask}
            for seed in seeds:
                rng = np.random.default_rng(seed)
                pool = [item[1] for item in middle if item[1] not in used]
                pick = pool[int(rng.integers(0, len(pool)))]
                used.add(pick)
                chosen[f"random_{seed}"] = list(pick)
            stats["selected_receiver"] = int(receiver)
            stats["selected_distance_bin"] = int(bin_id)
            stats["candidate_subsets"] = len(subsets)
            return chosen, stats, None
    return None, stats, "no_feasible_receiver_bin_group"


def design(graph, centers, metric="binned", *, grid=None, shape=None,
           edge_budget=DEFAULT_EDGE_BUDGET, edge_disjoint=False):
    validate_contract_options(edge_budget, edge_disjoint)
    n = graph.shape[0]
    policy = policy_for(metric, edge_budget, edge_disjoint)
    order,_ = geometric_order(centers,policy["strata_axis"],policy["traversal_seed"])
    matching_centers = centers
    if metric=="exact":
        gh,gw=grid
        h,w=shape
        matching_centers=np.array([(y*h*gw,x*w*gh) for y,x in np.ndindex(*grid)],dtype=np.float64)
        squared=sorted({distance_key(r*n+c,grid,shape) for r,c in graph.indices().T.tolist()})
        policy=dict(policy,distance_bins_pixels=[sqrt((a+b)/2) for a,b in zip(squared,squared[1:])])
    if edge_budget == DEFAULT_EDGE_BUDGET:
        if edge_disjoint:
            motifs,coverage = _discover_edge_disjoint_motifs(graph,matching_centers,policy,order=order)
        else:
            motifs,coverage = discover_motifs(graph,matching_centers,policy,order=order)
        if len(motifs) != POLICY["motif_cap"]:
            return {arm:[] for arm in ARMS},dict(matched=False,search=coverage,reason="fewer_than_two_distinct_switches")
        masks = {"full":[],**masks_at_depth(motifs,n,POLICY["random_seeds"])}
        keys = ("receivers","senders","nnz")
    else:
        masks,coverage,fail_reason = _discover_receiver_bin_masks(graph,matching_centers,policy,order,edge_budget)
        if masks is None:
            return {arm:[] for arm in ARMS},dict(matched=False,search=coverage,reason=fail_reason)
        keys = ("receivers","nnz")
    require(len({tuple(x) for x in masks.values()})==len(ARMS),"Matched WP06 masks repeated")
    measured = {arm:measure_mask(m,centers,n) for arm,m in masks.items() if arm!="full"}
    a = measured["important"]
    require(a["nnz"]==edge_budget,"WP06 edge budget count differs")
    require(all(all(row[k]==a[k] for k in keys) for row in measured.values()),
            "Independent matched degree audit differs")
    if metric=="exact":
        actual=[sorted(distance_key(edge,grid,shape) for edge in m) for arm,m in masks.items() if arm!="full"]
        require(all(x==actual[0] for x in actual),"Independent exact distance contract differs")
        axis=dict(exact_squared_distance_numerators=actual[0],denominator=(grid[0]*grid[1])**2)
    else:
        require(all(row["distance_bins"]==a["distance_bins"] for row in measured.values()),
                "Independent distance-bin contract differs")
        axis=dict(distance_bins=a["distance_bins"])
    weights = {int(r)*n+int(c):v for (r,c),v in zip(graph.indices().T.tolist(),graph.values().tolist(),strict=True)}
    mass = {arm:sum(weights[k] for k in mask) for arm,mask in masks.items()}
    require(mass["important"] > max(mass[k] for k in ARMS[2:]) and
            mass["low_weight"] < min(mass[k] for k in ARMS[3:]),"WP06 weight ordering failed")
    return masks, dict(matched=True,search=coverage,removed=a["nnz"],axis={k:a[k] for k in keys}|axis,
                       maximum_sorted_distance_difference=max(abs(x-y) for row in measured.values()
                           for x,y in zip(a["distances"],row["distances"],strict=True)),removed_mass=mass)


@torch.no_grad()
def capture(model,actual,producer,role,scale,metric="binned",*,
            edge_budget=DEFAULT_EDGE_BUDGET,edge_disjoint=False):
    validate_contract_options(edge_budget, edge_disjoint)
    if model.training:
        raise ValueError("WP06 anchor graph must use a frozen eval model")
    backbone = model.backbone
    stage,found = backbone.forward_stages,[]
    def observe(*args,**kwargs):
        found.append((args[2].detach().cpu().coalesce(),args[3].detach().cpu().coalesce()))
        return stage(*args,**kwargs)
    timing = {}
    with patch.object(backbone,"forward_stages",observe):
        _, trace = forward(model,actual,producer,role,timed=timing,graph_scale=scale)
    require(len(found)==1,"Expected one released native graph")
    q,a0 = found[0]
    h,w = actual.lattice.shape
    from model.region_pixel_alignment import pool_regions
    pixels = torch.tensor(np.stack(np.mgrid[:h,:w],axis=-1).reshape(-1,2),dtype=torch.float32)
    centers = pool_regions(q,pixels).numpy().astype(np.float64)
    state = GraphState(q,a0,torch.tensor(centers / np.asarray([max(1,h-1),max(1,w-1)]),dtype=torch.float32),
                       (h,w),tuple(trace["grid"])).validate()
    tick = perf_counter()
    masks, proof = design(a0,centers,metric,grid=tuple(trace["grid"]),shape=(h,w),
                          edge_budget=edge_budget,edge_disjoint=edge_disjoint)
    costs = {"forward_seconds":timing["forward_seconds"],"q_a0_seconds":sum(timing["graph_seconds"]),
             "mask_seconds":perf_counter()-tick}
    graphs = {norm:{} for norm in NORMS}
    tick = perf_counter()
    for norm in NORMS:
        for arm,mask in masks.items():
            graph = materialize(a0,mask,norm)
            require(graph._nnz()==a0._nnz()-len(mask),"Physical A2 deletion differs")
            removed = row_sums(a0)-row_sums(graph)
            graphs[norm][arm] = (graph,dict(sha256=tensor_hash(graph),nnz=graph._nnz(),
                                            max_row_mass_error=float(removed.abs().max())))
    costs["a2_seconds"] = perf_counter()-tick
    identity = dict(observation=actual.receipt["observation"],q=tensor_hash(q),a0=tensor_hash(a0),
                    centers=tensor_hash(centers),masks=masks,proof=proof,
                    a2={norm:{arm:v[1] for arm,v in choices.items()} for norm,choices in graphs.items()})
    return state,graphs,identity,costs


def register(root, roster_pin, code, *, engineering=False, metric="binned", compact=False,
             edge_budget=DEFAULT_EDGE_BUDGET, edge_disjoint=False):
    validate_contract_options(edge_budget, edge_disjoint)
    non_default = (edge_budget != DEFAULT_EDGE_BUDGET) or edge_disjoint
    base = json_pin(root,roster_pin)
    require(base["schema"] in source.BUDGET_SCHEMAS and base["actual_updates"]==0
            and (base["scope"]=="synthetic_engineering") == engineering,"Foreign WP06 observation roster")
    groups,summary = {},{}
    for scene,scope in base["scopes"].items():
        bank,authority,intake = source._open(root,scene,scope["engineering_fixture"])
        require(bank.pin==scope["bank"] and authority==scope["bank_publication"],"Released WP06 bank changed")
        for seed_text,pair in scope["pairs"].items():
            seed = int(seed_text)
            anchor = source.target_head_baseline(intake.baseline,scene,seed)
            anchor.backbone.adapter.cache_attention=False
            require(state_hash(anchor)==pair["source_state"],"Frozen WP06 initialization differs")
            rows,costs = {},Counter()
            for role,blocks in scope["tiles"].items():
                rows[role]={}
                for tile in blocks:
                    actual,_ = source._observation(bank,role,int(tile),code["commit"])
                    _,_,item,timing=capture(anchor,actual,code["commit"],role,scope["graph_scale"],metric,
                                            edge_budget=edge_budget,edge_disjoint=edge_disjoint)
                    rows[role][tile]=item
                    costs.update(timing)
            schedule = pair["training"]
            exposure = [rows["devtrain"][str(row["tile"])]["proof"]["matched"] for row in schedule]
            group_entry = dict(scene=scene,seed=seed,scope=scope,initial=pair["source_state"],
                 training=schedule,validation=scope["validation"],graphs=rows,matched_exposures=sum(exposure),metric=metric)
            if non_default:
                group_entry["edge_budget"] = edge_budget
                group_entry["edge_disjoint"] = edge_disjoint
            groups[f"{scene}/{seed}"] = group_entry
            summary[f"{scene}/{seed}"]=dict(train_steps=len(schedule),matched_exposures=sum(exposure),
                fallback_exposures=len(exposure)-sum(exposure),validation_tiles=len(scope["validation"]),
                matched_tiles=sum(r["proof"]["matched"] for r in rows["devtrain"].values()),
                maximum_sorted_distance_difference=max((r["proof"]["maximum_sorted_distance_difference"]
                    for r in rows["devtrain"].values() if r["proof"]["matched"]),default=0.),
                validation_matched_tiles=sum(r["proof"]["matched"] for r in rows["devval"].values()),
                timings_seconds=dict(costs))
        bank.verify_authority(bank.pin)
    payload = dict(schema=COMPACT_PLAN if compact else PLAN,
                   scope="synthetic_engineering" if engineering else "released_development",
                   source=roster_pin,producer=code["commit"],source_hash=code["source_hash"],groups=groups,
                   arms=list(ARMS),normalizations=list(NORMS),
                   policy=policy_for(metric,edge_budget,edge_disjoint),metric=metric,
                   source_query=False,new_updates=0,summary=summary)
    if compact:
        payload["journal_format"] = COMPACT_FORMAT
    if non_default:
        payload["edge_budget"] = edge_budget
        payload["edge_disjoint"] = edge_disjoint
    return payload


def approve(root, plan_pin, release_pin, code, group, destination, *, compact=False,
            edge_budget=DEFAULT_EDGE_BUDGET, edge_disjoint=False):
    validate_contract_options(edge_budget, edge_disjoint)
    non_default = (edge_budget != DEFAULT_EDGE_BUDGET) or edge_disjoint
    plan = json_pin(root,plan_pin)
    is_compact = plan.get("schema") == COMPACT_PLAN
    require(plan.get("schema") in PLAN_SCHEMAS and is_compact == bool(compact)
            and ("journal_format" in plan) == is_compact
            and (not is_compact or plan["journal_format"] == COMPACT_FORMAT)
            and ("edge_budget" in plan) == non_default
            and ("edge_disjoint" in plan) == non_default
            and plan.get("edge_budget", DEFAULT_EDGE_BUDGET) == edge_budget
            and plan.get("edge_disjoint", False) == edge_disjoint
            and plan["producer"]==code["commit"] and plan["source_hash"]==code["source_hash"]
            and plan.get("metric") in POLICIES
            and plan["policy"]==policy_for(plan["metric"],edge_budget,edge_disjoint)
            and plan["arms"]==list(ARMS) and plan["normalizations"]==list(NORMS),
            "Foreign fixed mask registration")
    require(release_pin is not None,"Independent WP06 fixed-mask execution release is required")
    release=json_pin(root,release_pin)
    item=plan["groups"][group]
    require(item["metric"]==plan["metric"]
            and item.get("edge_budget", DEFAULT_EDGE_BUDGET)==edge_budget
            and item.get("edge_disjoint", False)==edge_disjoint,
            "Fixed mask metric or edge-budget contract differs across the registration")
    require(item["matched_exposures"]>0,"Four matched deletion policies unavailable on the released schedule")
    uuid=release["physical_uuid"]
    if uuid is not None:
        from transfer.p4_runtime_device import UUID
        require(isinstance(uuid,str) and UUID.fullmatch(uuid),"Explicit registered physical GPU required")
    engineering = plan["scope"]=="synthetic_engineering"
    schema = (COMPACT_ENGINEERING if engineering else COMPACT_RELEASE) if is_compact else (
        ENGINEERING if engineering else RELEASE)
    expected=dict(schema=schema,decision="approved",producer=code["commit"],plan=plan_pin,group=group,
                  destination=str(destination),physical_uuid=uuid,query=False,
                  updates=len(item["training"])*len(ARMS)*len(NORMS))
    if is_compact:
        expected["journal_format"] = COMPACT_FORMAT
    if non_default:
        expected["edge_budget"] = edge_budget
        expected["edge_disjoint"] = edge_disjoint
    require(release==expected,"WP06 fixed mask authority differs")
    return item,release


class FixedMaskProvider:
    scores = staticmethod(scores)

    def __init__(self,root,plan,group,code,arm,norm,release,destination,*,compact=False,
                 edge_budget=DEFAULT_EDGE_BUDGET,edge_disjoint=False):
        self.compact=bool(compact)
        self.edge_budget,self.edge_disjoint=validate_contract_options(edge_budget,edge_disjoint)
        self.item,self.token=approve(root,plan,release,code,group,destination,compact=self.compact,
                                     edge_budget=self.edge_budget,edge_disjoint=self.edge_disjoint)
        self.producer,self.scene,self.seed=code["commit"],self.item["scene"],self.item["seed"]
        self.arm,self.norm,self.plan,self.release=arm,norm,plan,release
        self.root,self.destination=root,destination
        scope=self.item["scope"]
        self.bank,authority,self.intake=source._open(root,self.scene,scope["engineering_fixture"])
        require(self.bank.pin==scope["bank"] and authority==scope["bank_publication"]
                and (self.bank.release.profile=="synthetic")==(self.token["schema"] in ENGINEERING_SCHEMAS),
                "WP06 observation bank or scope differs")
        self.anchor=self.baseline(self.seed)
        self.capture_cache={}
        self.graph_by_observation={role:{item["observation"]:item for item in rows.values()}
                                   for role,rows in self.item["graphs"].items()}
        self.timing=Counter()
        self.diagnostic=False

    def baseline(self,seed):
        model=source.target_head_baseline(self.intake.baseline,self.scene,seed)
        model.backbone.adapter.cache_attention=False
        require(seed==self.seed and state_hash(model)==self.item["initial"],"WP06 initialization differs")
        return model

    @staticmethod
    def model_factory(baseline,arm,seed):
        return deepcopy(baseline)

    def contract(self,classes,seed,arm,factor,producer,*,numeric):
        scope=self.item["scope"]
        require((classes,seed,arm,factor,producer)==(scope["classes"],self.seed,self.arm,1,self.producer)
            and self.arm in ARMS and self.norm in NORMS and json_pin(self.root,self.release)==self.token
            and numeric["physical_uuid"]==self.token["physical_uuid"] and numeric["protocol"]==
                (CPU if self.token["physical_uuid"] is None else CUDA_FP64_WEIGHT),"WP06 training contract differs")
        self.bank.verify_authority(self.bank.pin)
        fixed_a2=dict(arm=arm,normalization=self.norm,plan=self.plan,release=self.release,
                      graph_inventory=digest(self.item["graphs"]))
        if self.edge_budget != DEFAULT_EDGE_BUDGET or self.edge_disjoint:
            fixed_a2["edge_budget"]=self.edge_budget
            fixed_a2["edge_disjoint"]=self.edge_disjoint
        spec=dict(format=CHECKPOINT,producer=producer,classes=classes,seed=seed,arm=arm,factor=1,
            supervision=MODE,objective=LOSS,training=self.item["training"],validation=self.item["validation"],
            steps=len(self.item["training"]),prefix=scope["visit_period"],events=scope["clock"],learning_rate=.0001,
            module_seed=seed+7321,rng_seed=seed+15000,initialization=_initial(self.anchor,self.anchor),
            parameters=sum(p.numel() for p in self.anchor.parameters()),edge=EDGE_POLICY,
            synthetic=self.bank.release.profile=="synthetic",selection="first_min_released_point_fused_nll",
            numeric=numeric,bank=self.bank.pin,registered_graph_scale=scope["graph_scale"],
            frozen_stage_protocol=True,
            fixed_a2=fixed_a2,
            destination=str(self.destination))
        if self.compact:
            spec["journal_format"]=COMPACT_FORMAT
        return spec

    def materialize(self,role,event,producer):
        require(producer==self.producer and role in self.item["graphs"],"Foreign WP06 observation role")
        actual,points=source._observation(self.bank,role,event["tile"],producer)
        return actual,np.asarray(points.points,dtype=np.int64).reshape((-1,2)),points

    def _bound(self,actual,role):
        key=actual.receipt["observation"]
        if key not in self.capture_cache:
            expected=self.graph_by_observation[role][key]
            state,graphs,identity,timing=capture(self.anchor,actual,self.producer,role,
                      self.item["scope"]["graph_scale"],self.item["metric"],
                      edge_budget=self.edge_budget,edge_disjoint=self.edge_disjoint)
            require(identity==expected,"WP06 fixed graph registration differs")
            self.capture_cache[key]=state,graphs,identity
            self.timing.update(timing)
        return self.capture_cache[key]

    def validate_observation(self,spec,actual,labels,points,event):
        role=actual.receipt["role"]
        expected=self.item["scope"]["tiles"][role][str(event["tile"])]
        require(points.summary()==expected["release"],"WP06 released point exposure differs")
        self._bound(actual,role)

    def registered_forward(self,model,actual,role,execution):
        state,graphs,identity=self._bound(actual,role)
        arm=self.arm if role=="devtrain" or self.diagnostic else "full"
        a2,proof=graphs[self.norm][arm]
        original=model.backbone.graph_stage2
        called=[]
        def consume(regions,adjacency,dataset_name=None):
            require(tensor_hash(adjacency)==identity["a0"],"WP06 original first-stage graph changed")
            called.append(proof["sha256"])
            return original(regions,a2.to(regions.device),dataset_name)
        timing={}
        override=ReleasedFixedGraph(identity["observation"],state)
        override.verify(actual)
        t=perf_counter()
        with patch.object(model.backbone,"graph_stage2",consume):
            output,trace=forward(model,actual,self.producer,role,execution=execution,timed=timing,
                graph_scale=self.item["scope"]["graph_scale"],graph_override=override)
        self.timing["consumed_forward_seconds"]+=perf_counter()-t
        require(called==[proof["sha256"]] and trace["q"]==identity["q"],"WP06 fixed A2 was not consumed")
        trace["fixed_a2"]=dict(**proof,arm=arm,normalization=self.norm,observation=identity["observation"])
        return output,trace,timing

    def validate_history(self,spec,packet):
        events=[("devtrain",item) for item in packet["history"]]
        events.extend(("devval",item) for val in packet["validation"] for item in val["rows"])
        require(all(len(v["rows"])==len(spec["validation"]) and all(
                all(r[k]==value for k,value in registered.items())
                for r,registered in zip(v["rows"],spec["validation"],strict=True)) for v in packet["validation"]),
                "WP06 saved validation order differs")
        for role,row in events:
            actual,labels,points=self.materialize(role,row,self.producer)
            self.validate_observation(spec,actual,labels,points,row)
            _,_,identity=self._bound(actual,role)
            arm=self.arm if role=="devtrain" or self.diagnostic else "full"
            graph=row["graph"]
            require(row["observation"]==actual.receipt["observation"] and graph["q"]==identity["q"]
                    and graph["a0"]==identity["a0"] and row["released"]==points.summary()
                    and graph["fixed_a2"]==dict(**identity["a2"][self.norm][arm],arm=arm,normalization=self.norm,
                                                 observation=identity["observation"]),"WP06 restored observations or A2 differ")
