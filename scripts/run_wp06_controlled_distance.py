"""Run the registered WP06 paired distance and relay assay with synthetic inputs only."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.controlled_signal import _distances
from evaluation.controlled_signal_learning import adjacency
from evaluation.frozen_training_stages import HEADS
from model.VCASAHGCN import MultiDatasetVCASAHGCN
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, require_frozen_code, tensor_hash
from transfer.g3_training import state_hash


SCENE = "synthetic"
PROTOCOL = ROOT / "docs/references/wp06-controlled-distance-protocol.json"
LAYERS = ((0, 1), (2, 3), (4, 5), (6, 7), (15, 8), (9, 10), (11, 12), (13, 14))
NODES = 16
TARGET, SOURCE = 0, 15
EDGE = 6
SIDE = 4 * EDGE
PIXEL = 2 * SIDE + 2
WAVELENGTHS = torch.linspace(480, 860, 8)
PAIR = torch.tensor([0, 1])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def assignment():
    yy, xx = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    region = ((yy // EDGE) * 4 + xx // EDGE).flatten()
    rows = torch.arange(SIDE * SIDE)
    return torch.sparse_coo_tensor(torch.stack([rows, region]), torch.ones_like(rows, dtype=torch.float32),
                                   (len(rows), NODES)).coalesce(), region.reshape(SIDE, SIDE)


def cycle(swap=None):
    # Relabel only the graph roles. Pixel membership and the physical source stay fixed.
    def relabel(node):
        if swap is None:
            return node
        return swap if node == SOURCE else SOURCE if node == swap else node

    return {(relabel(i), relabel(j)) for layer, receivers in enumerate(LAYERS)
            for i in receivers for j in (*LAYERS[layer - 1], i)}


def graph_arms():
    off = cycle()
    result = {name: (links, links) for name, links in
              (("one_hop", cycle(13)), ("two_hop", cycle(11)), ("four_hop_local", off))}
    for count, name in enumerate(("four_hop_one_relay", "four_hop_two_relays"), 1):
        stage2 = set(off)
        for old, remote in list(zip(LAYERS[-1], LAYERS[5], strict=True))[:count]:
            stage2.remove((TARGET, old))
            stage2.remove((11, remote))
            stage2.update(((TARGET, remote), (11, old)))
        result[name] = (off, stage2)

    graphs, proof = {}, {}
    expected = ((1, 0), (2, 2), (4, 0), (4, 1), (4, 2))
    for (name, stages), (distance, routes) in zip(result.items(), expected, strict=True):
        tensors = tuple(adjacency(sorted(edges), NODES) for edges in stages)
        dense = [tube.to_dense() for tube in tensors]
        supports = [value.gt(0).int().numpy() for value in dense]
        for graph, support in zip(tensors, supports, strict=True):
            require(graph._nnz() == NODES * 3 and (support.sum(0) == 3).all()
                    and (support.sum(1) == 3).all() and (support.diagonal() == 1).all()
                    and torch.equal(graph.values(), torch.full((NODES * 3,), 1 / 3)),
                    "In/out degree, support, self loop or normalized weights differ")
        first, second = supports
        actual = _distances(dense[0], SOURCE)[TARGET]
        reachable = int((second @ first)[TARGET, SOURCE])
        relays = np.flatnonzero(second[TARGET] & first[:, SOURCE]).tolist()
        nontrivial = [node for node in relays if node not in (SOURCE, TARGET)]
        require(actual == distance and len(nontrivial) == routes
                and bool(reachable) == (distance <= 2 or routes > 0), "Path oracle failed")
        graph_distance = 1 if first[TARGET, SOURCE] or second[TARGET, SOURCE] else 2 if reachable else None
        graphs[name] = tensors
        proof[name] = dict(original_hops=actual, effective_hops=graph_distance, relay_nodes=nontrivial,
                           stage_walks=reachable, first_target_senders=np.flatnonzero(first[TARGET]).tolist(),
                           second_target_senders=np.flatnonzero(second[TARGET]).tolist(),
                           edge_hashes=[digest(sorted(edges)) for edges in stages])
    require(proof["two_hop"]["first_target_senders"] == proof["four_hop_local"]["first_target_senders"]
            == [0, 13, 14], "The two-hop versus four-hop target neighborhood changed")
    require(proof["four_hop_one_relay"]["edge_hashes"][0] == proof["four_hop_two_relays"]["edge_hashes"][0]
            == proof["four_hop_local"]["edge_hashes"][0], "Remote support touched stage one")
    return graphs, proof


def synthetic_base(salt, seed, count):
    rows = torch.linspace(-1, 1, SIDE)
    yy, xx = torch.meshgrid(rows, rows, indexing="ij")
    extra = torch.stack((yy, xx), dim=-1).expand(count, -1, -1, -1)
    rng = np.random.default_rng([salt, seed])
    signals = rng.normal(0, .04, size=(count, SIDE, SIDE, len(WAVELENGTHS))).astype(np.float32)
    return torch.cat((torch.from_numpy(signals), extra), dim=-1)


def model_at(seed, norm="batch_norm"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = MultiDatasetVCASAHGCN({SCENE: 2}, graph_mode="static", norm_type=norm,
                                      latent_channels=16, adapter_embed_dim=16)
    model.backbone.adapter.cache_attention = False
    return model.eval()


def at_target(model, image, q, stages):
    first, second = stages
    backbone = model.backbone
    if first is second:
        values = model(SCENE, image, q, first, wavelengths=WAVELENGTHS, return_logits=True)
    else:
        original = backbone.graph_stage2
        def use_registered_support(regions, adjacency_seen, dataset_name=None):
            require(adjacency_seen is first, "Unexpected native stage dispatcher")
            return original(regions, second, dataset_name)
        with patch.object(backbone, "graph_stage2", new=use_registered_support):
            values = model(SCENE, image, q, first, wavelengths=WAVELENGTHS, return_logits=True)
    result = torch.stack([head[PIXEL] for head in values])
    require(torch.isfinite(result).all(), "Nonfinite original head output")
    return result


def fit(model, base, cue, q, stages, learning_rate):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    for background in base:
        optimizer.zero_grad(set_to_none=True)
        negative = at_target(model, background - cue, q, stages)
        positive = at_target(model, background + cue, q, stages)
        logits = torch.stack((negative, positive))
        loss = F.cross_entropy(logits.flatten(0, 1), PAIR.repeat_interleave(logits.shape[1]))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def margins(model, sample, q, stages):
    logits = at_target(model, sample, q, stages)
    return logits[:, 1] - logits[:, 0]


def evaluate(model, base, cue, q, stages, criteria):
    eps = criteria["central_difference_epsilon"]
    labels = []
    outputs, erased, derivatives, differences = [], [], [], []
    for background in base:
        with torch.no_grad():
            erased.append(at_target(model, background, q, stages))
        for label, sign in enumerate((-1., 1.)):
            amplitude = torch.tensor(sign, requires_grad=True)
            logits = at_target(model, background + amplitude * cue, q, stages)
            score = logits[:, 1] - logits[:, 0]
            jac = torch.stack([torch.autograd.grad(element, amplitude, retain_graph=index + 1 < len(HEADS))[0]
                               for index, element in enumerate(score)])
            with torch.no_grad():
                high = margins(model, background + (sign + eps) * cue, q, stages)
                low = margins(model, background + (sign - eps) * cue, q, stages)
                fd = (high - low) / (2 * eps)
            labels.append(label)
            outputs.append(logits.detach())
            derivatives.append(jac)
            differences.append(fd)
    y = torch.tensor(labels)
    logits = torch.stack(outputs)
    gone = torch.stack(erased).repeat_interleave(2, dim=0)
    shuffled = logits[torch.arange(len(y)) ^ 1]
    jac, fd = torch.stack(derivatives), torch.stack(differences)
    rows = {}
    for i, head in enumerate(HEADS):
        recovered = logits[:, i].argmax(-1) == y
        missed = shuffled[:, i].argmax(-1) != y
        error = (jac[:, i] - fd[:, i]).abs()
        condition = criteria["central_difference_atol"] + criteria["central_difference_rtol"] * fd[:, i].abs()
        rows[head] = dict(cases=len(y), correct=int(recovered.sum()), by_class=[
            int((recovered & (y == cls)).sum()) for cls in (0, 1)], class_denominators=[len(base)] * 2,
            swapped_correct=int((~missed).sum()), erased_correct=int((gone[:, i].argmax(-1) == y).sum()),
            loses_recovery_when_swapped=int((recovered & missed).sum()),
            source_swap_max_abs_logit_change=float((logits[:, i] - shuffled[:, i]).abs().max()),
            jacobian_abs_median=float(jac[:, i].abs().median()), jacobian_abs_max=float(jac[:, i].abs().max()),
            finite_difference_abs_max=float(fd[:, i].abs().max()), fd_abs_error_max=float(error.max()),
            fd_tolerance_failures=int((error > condition).sum()),
            logits_sha256=tensor_hash(logits[:, i]), jacobian_sha256=tensor_hash(jac[:, i]),
            fd_sha256=tensor_hash(fd[:, i]))
    return rows


@torch.no_grad()
def normalization_and_pooling(model, base, cue, q, stages, seed):
    # The diagnostic uses the existing GroupNorm option and the same learned affine weights.
    group = model_at(seed, "group_norm")
    source_state = model.state_dict()
    own = group.state_dict()
    require(all(key in source_state and source_state[key].shape == value.shape for key, value in own.items()),
            "GroupNorm comparison could not bind shared affine/state tensors")
    group.load_state_dict({key: source_state[key] for key in own}, strict=True)
    modules = [item for item in group.modules() if isinstance(item, nn.GroupNorm)]
    require(len(modules) == 4, "All four native spatial GroupNorm sites must be captured")
    reference, swapped = base - cue, base + cue
    moments = {}

    def capture(module, inputs, output):
        x = inputs[0].reshape(inputs[0].shape[0], module.num_groups, -1)
        moments[module] = (x.mean(-1, keepdim=True), x.var(-1, unbiased=False, keepdim=True))

    def frozen(module, inputs, output):
        x = inputs[0]
        mean, variance = moments[module]
        normalized = ((x.reshape(x.shape[0], module.num_groups, -1) - mean)
                      * (variance + module.eps).rsqrt()).reshape_as(x)
        return normalized * module.weight[None, :, None, None] + module.bias[None, :, None, None]

    with ExitStack() as hooks:
        for module in modules:
            hooks.callback(module.register_forward_hook(capture).remove)
        first = at_target(group, reference, q, stages)
    require(set(moments) == set(modules), "A native spatial normalization site was not exercised")
    live = at_target(group, swapped, q, stages)
    with ExitStack() as hooks:
        for module in modules:
            hooks.callback(module.register_forward_hook(frozen).remove)
        fixed_first = at_target(group, reference, q, stages)
        fixed_swap = at_target(group, swapped, q, stages)
    cnn = HEADS.index("cnn")
    # Measure a deliberately global raw-mean fallback to expose possible broadcast leakage.
    local0, local1 = reference[2, 2, 0], swapped[2, 2, 0]
    pooled = [float(x[..., 0].mean()) for x in (reference, swapped)]
    return dict(groupnorm_cnn_source_swap=float((live[cnn] - first[cnn]).abs().max()),
                fixed_moments_cnn_source_swap=float((fixed_swap[cnn] - fixed_first[cnn]).abs().max()),
                replayed_reference_cnn_max_error=float((fixed_first[cnn] - first[cnn]).abs().max()),
                target_raw_delta=float(local1 - local0), global_mean_raw_scores=pooled,
                global_pool_sign_control_correct=int(pooled[0] < 0) + int(pooled[1] > 0))


def verdict(trials, controls, criteria):
    exact, learned = True, True
    for name, result in trials.items():
        graph, cnn = result["heads"]["graph"], result["heads"]["cnn"]
        active = name != "four_hop_local"
        exact &= (cnn["jacobian_abs_max"] <= criteria["inactive_source_abs_jacobian_max"]
                  and cnn["correct"] == cnn["erased_correct"] == 12
                  and cnn["source_swap_max_abs_logit_change"] == 0
                  and all(row["erased_correct"] == 12 for row in result["heads"].values()))
        if active:
            learned &= (graph["correct"] >= criteria["graph_recovery_min_correct_of_24"]
                        and graph["swapped_correct"] <= criteria["graph_source_swap_max_correct_of_24"]
                        and graph["jacobian_abs_median"] >= criteria["active_source_median_abs_jacobian_min"])
        else:
            exact &= all(row["correct"] == row["swapped_correct"] == 12
                         and row["jacobian_abs_max"] <= criteria["inactive_source_abs_jacobian_max"]
                         and row["source_swap_max_abs_logit_change"] == 0 for row in result["heads"].values())
        if "closed" in result:
            exact &= all(row["correct"] == row["swapped_correct"] == 12
                         and row["jacobian_abs_max"] <= criteria["inactive_source_abs_jacobian_max"]
                         and row["source_swap_max_abs_logit_change"] == 0 for row in result["closed"].values())
    exact &= (controls["fixed_moments_cnn_source_swap"] <= criteria["normalization_frozen_target_atol"]
              and controls["replayed_reference_cnn_max_error"] <= criteria["normalization_frozen_target_atol"]
              and controls["target_raw_delta"] == 0 and controls["global_pool_sign_control_correct"] == 2)
    # A finite perturbation can cross the original activation kink. Record disagreements explicitly.
    return dict(exact_controls_passed=bool(exact), learned_graph_recovery_passed=bool(learned))


def run(p):
    graphs, graph_proof = graph_arms()
    require(list(graphs) == p["arms"], "Registered arm order differs")
    q, regions = assignment()
    cue_vector = torch.tensor([.85, 0., -.85, 0., .42, 0., -.42, 0., 0., 0.])
    cue = (regions == SOURCE).unsqueeze(-1) * cue_vector
    require(torch.all(q.to_dense().sum(0) == EDGE**2) and int(q._nnz()) == SIDE**2
            and int(cue.abs().sum((0, 1)).gt(0).sum()) == 4 and not cue.flatten(0, 1)[PIXEL].any(),
            "Fixture collapsed, pooled regions overlap or target contains source")
    e = p["training"]
    scope = {}
    for seed in p["seeds"]:
        training = synthetic_base(e["fit_stream"], seed, e["paired_updates_per_arm"])
        holdout = synthetic_base(e["confirmation_stream"], seed, e["confirmation_pairs"])
        start = model_at(seed)
        initial = state_hash(start)
        trials = {}
        for name, stages in graphs.items():
            model = model_at(seed)
            require(state_hash(model) == initial, "Arm initialization differs")
            bn = {key: tensor_hash(value) for key, value in model.state_dict().items()
                  if key.endswith(("running_var", "running_mean", "num_batches_tracked"))}
            losses = fit(model, training, cue, q, stages, e["learning_rate"])
            endpoint = state_hash(model)
            require(endpoint != initial and all(tensor_hash(model.state_dict()[key]) == value
                                                for key, value in bn.items()),
                    "The registered fit did not update weights or its frozen BN moved")
            entry = dict(initial_state=initial, endpoint_state=endpoint, losses=losses,
                         heads=evaluate(model, holdout, cue, q, stages, p["criteria"]))
            if name in ("four_hop_one_relay", "four_hop_two_relays"):
                entry["closed"] = evaluate(model, holdout, cue, q, graphs["four_hop_local"], p["criteria"])
            trials[name] = entry
            if name == "four_hop_two_relays":
                controls = normalization_and_pooling(model, holdout[0], cue, q, stages, seed)
            require(endpoint == state_hash(model), "A confirmation intervention mutated the endpoint")
        scope[str(seed)] = dict(parameter_count=sum(value.numel() for value in start.parameters()),
                                training_sha256=tensor_hash(training), holdout_sha256=tensor_hash(holdout),
                                arms=trials, bypass_controls=controls, acceptance=verdict(trials, controls, p["criteria"]))
    require(len({tensor_hash_ for item in scope.values() for tensor_hash_ in
                 (item["training_sha256"], item["holdout_sha256"])}) == len(scope) * 2,
            "A seed or partition reuses the nuisance stream")
    return dict(graphs=graph_proof, assignment_sha256=tensor_hash(q.to_dense()), seeds=scope,
                synthetic_updates=len(scope) * len(graphs) * e["paired_updates_per_arm"],
                real_updates=0, raw_gt_reads=0, query_reads=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixture-only", action="store_true", help="Validate graph schedules without fitting")
    args = parser.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    require(sys.platform == "linux" and not torch.cuda.is_available() and code["commit"] == args.expected_commit,
            "Use the clean registered CPU checkout")
    out = external_directory(args.out)
    require(not out.exists() and out.is_relative_to(Path("/dev/shm")), "Fresh LXC tmpfs output required")
    protocol = json.loads(PROTOCOL.read_bytes())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = dict(graphs=graph_arms()[1], synthetic_updates=0) if args.fixture_only else run(protocol)
    require_frozen_code(code)
    out.mkdir()
    receipt = dict(commit=code["commit"], protocol_sha256=digest(protocol), torch_version=torch.__version__, **result)
    (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(commit=code["commit"], synthetic_updates=result["synthetic_updates"],
                          acceptance={key: row["acceptance"] for key, row in result.get("seeds", {}).items()}),
                     sort_keys=True))


if __name__ == "__main__":
    main()
