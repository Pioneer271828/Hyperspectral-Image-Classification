"""Compare the fixed author DepGraph with the project's terminal channel mapping."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import io
import json
import math
from pathlib import Path

import torch
from torch import nn

from model.cross_branch_interaction import SelectiveMessage
from model.VCASAHGCN import MultiDatasetVCASAHGCN
from research_runtime import external_directory, require_frozen_code, tensor_hash
from transfer.curriculum_cli import _code
from transfer.oss_a_fusion_dependency import (
    CNN, FAMILIES, GRAPH, SOURCE_PINS, UPSTREAM, compact_terminal_for_audit, pinned_depgraph, raw_trace,
)


DOMAINS = {"probe3": 3, "probe9": 9, "probe22": 22}
CASES = {
    "batch_norm": {},
    "domain_bn_residual": {"norm_type": "domain_bn", "interaction_mode": "add", "region_residual_mode": "x_residual"},
    "group_norm_residual": {"norm_type": "group_norm", "interaction_mode": "add"},
}
DROP = [2, 19, 61]


def fixture(case, device="cpu"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1701)
        model = MultiDatasetVCASAHGCN(DOMAINS, **CASES[case]).eval()
        for layer in model.modules():
            if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
                with torch.no_grad():
                    layer.running_mean.copy_(torch.linspace(-.3, .25, layer.num_features))
                    layer.running_var.copy_(torch.linspace(.6, 1.4, layer.num_features))
                    layer.bias.copy_(torch.linspace(-.15, .22, layer.num_features))
        inputs = [torch.rand(5, 6, 8) for _ in DOMAINS]
    i = torch.arange(30) % 5
    q = .75*torch.nn.functional.one_hot(i, 5) + .25*torch.nn.functional.one_hot((i+1)%5, 5)
    eye = torch.eye(5)
    a = .5*eye + .25*eye.roll(1, 0) + .25*eye.roll(-1, 0)
    return model.to(device), [value.to(device) for value in inputs], q.to_sparse().to(device), a.to_sparse().to(device)


def snapshot(model):
    return {name: tensor_hash(value) for name, value in model.state_dict().items()}


def _check(left, right, *, atol=2e-6, rtol=1e-5):
    torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
    return float((left.detach() - right.detach()).abs().max())


def _head_loss(heads):
    losses = []
    for head in heads:
        coeff = torch.linspace(.1, 1.1, head.shape[-1], device=head.device)
        losses.append(((head * coeff).square()).mean())
    return sum(losses)


def _forwards(model, features, q, a):
    return {name: model(name, image, q, a, return_logits=True)
            for name, image in zip(DOMAINS, features, strict=True)}


def _retained_gradient(gradient, name, axes, kept):
    for (tensor, axis) in sorted(axes):
        if tensor == name:
            gradient = gradient.index_select(axis, torch.tensor(kept, device=gradient.device))
    return gradient


def terminal_numeric(case, depgraph, device):
    source, inputs, q, a = fixture(case, device)
    before = snapshot(source)
    architecture = source.export_config()
    compact, result = compact_terminal_for_audit(source, q, a, (5, 6), DROP, depgraph=depgraph)
    dense = deepcopy(source)
    xr = [x.clone().requires_grad_() for x in inputs]
    xc = [x.clone().requires_grad_() for x in inputs]

    def mask(_module, args):
        masked = args[0].clone()
        masked[:, DROP] = 0
        return (masked,)

    shared = []
    def call_identity(layer, _inputs, _result):
        shared.append(id(layer.weight))
    with ExitStack() as stack:
        for family in FAMILIES:
            for head in getattr(dense, family).values():
                stack.enter_context(head.register_forward_pre_hook(mask))
        stack.enter_context(compact.get_submodule(CNN).point_conv.register_forward_hook(call_identity))
        reference = _forwards(dense, xr, q, a)
        compared = _forwards(compact, xc, q, a)
    if len(shared) != len(DOMAINS) or len(set(shared)) != 1:
        raise ValueError("The physical CNN projection is no longer shared")

    max_logits, changes = {}, 0
    for domain, heads in compared.items():
        max_logits[domain] = []
        for left, right in zip(reference[domain], heads, strict=True):
            if right.shape != (30, DOMAINS[domain]):
                raise ValueError("A physical projection changed a head's class axis")
            max_logits[domain].append(_check(left, right))
            changes += int((left.argmax(1) != right.argmax(1)).sum())
    if changes:
        raise ValueError("The physical witness changed a masked-reference decision")

    rc = [_head_loss(heads) for heads in compared.values()]
    rr = [_head_loss(heads) for heads in reference.values()]
    params_c, params_r = dict(compact.named_parameters()), dict(dense.named_parameters())
    if tuple(params_c) != tuple(params_r):
        raise ValueError("Different registered parameters")
    probes = (params_c[GRAPH+".weight"], params_c[CNN+".point_conv.weight"])
    contributions = [torch.autograd.grad(loss, probes, retain_graph=True) for loss in rc]
    if not all(torch.count_nonzero(grad).item() for row in contributions for grad in row):
        raise ValueError("Every domain must consume the same graph and CNN parameters")
    grad_c = torch.autograd.grad(sum(rc), [*xc, *params_c.values()], allow_unused=True)
    grad_r = torch.autograd.grad(sum(rr), [*xr, *params_r.values()], allow_unused=True)
    n = len(inputs)
    max_input_grad = max(_check(left, right) for left, right in zip(grad_r[:n], grad_c[:n], strict=True))
    dims = {tuple(pair) for pair in result["axis_map"]}
    max_param_grad = 0.0
    num_gradients = 0
    for name, left, right in zip(params_c, grad_r[n:], grad_c[n:], strict=True):
        if (left is None) != (right is None):
            raise ValueError(f"Gradient participation differs: {name}")
        if left is not None:
            num_gradients += 1
            sliced = _retained_gradient(left, name, dims, result["retained"])
            max_param_grad = max(max_param_grad, _check(sliced, right))
    for j, key in enumerate((GRAPH+".weight", CNN+".point_conv.weight")):
        shared_grad = grad_c[n+tuple(params_c).index(key)]
        _check(sum(row[j] for row in contributions), shared_grad)

    if snapshot(source) != before or source.export_config() != architecture:
        raise ValueError("The original network changed during structural audit")
    with io.BytesIO() as store:
        torch.save(compact.state_dict(), store)
        store.seek(0)
        restored, _ = compact_terminal_for_audit(source, q, a, (5, 6), DROP, depgraph=depgraph)
        restored.load_state_dict(torch.load(store, weights_only=True, map_location=device), strict=True)
    with torch.no_grad():
        direct, loaded = _forwards(compact, inputs, q, a), _forwards(restored, inputs, q, a)
        for domain in DOMAINS:
            for prior, value in zip(direct[domain], loaded[domain], strict=True):
                _check(prior, value, atol=0, rtol=0)
    result.update(
        case=case, out_channels=compact.get_submodule(CNN).point_conv.out_channels,
        graph_readout_shape=list(compact.get_submodule(GRAPH).weight.shape),
        head_shapes={name:[list(head.shape) for head in values] for name, values in compared.items()},
        max_logit_error=max_logits, max_input_gradient_error=max_input_grad,
        max_retained_parameter_gradient_error=max_param_grad, named_gradients_checked=num_gradients,
        decision_changes=changes, shared_parameter_domains=len(DOMAINS), exact_in_memory_reload=True,
        source_unchanged=True,
    )
    return result


def residual_normalization_negative():
    """Removing features inside the actual add message changes LayerNorm's denominator."""
    dropped, keep = [1, 6], [0, 2, 3, 4, 5, 7]
    with torch.random.fork_rng(devices=[]):
        wide = SelectiveMessage(8, 4, False, .5, 0).eval()
        narrow = SelectiveMessage(6, 4, False, .5, 0).eval()
    with torch.no_grad():
        wide.projection.weight.copy_(torch.eye(8))
        narrow.projection.weight.copy_(wide.projection.weight[keep][:,keep])
        narrow.source_norm.weight.copy_(wide.source_norm.weight[keep])
        narrow.source_norm.bias.copy_(wide.source_norm.bias[keep])
    source = torch.linspace(-3., 2., 24).view(3,8).requires_grad_()
    masked = source.clone()
    masked[:, dropped] = 0
    target = torch.linspace(-.4, .8, 24).view(3,8)
    ref, _ = wide(target, masked)
    updated, _ = narrow(target[:,keep], source[:,keep])
    output_gap = float((ref[:,keep] - updated).detach().abs().max())
    g1 = torch.autograd.grad(ref[:,keep].square().sum(), source)[0][:,keep]
    g2 = torch.autograd.grad(updated.square().sum(), source)[0][:,keep]
    gradient_gap = float((g1 - g2).abs().max())
    if not (output_gap > .01 and gradient_gap > .01):
        raise ValueError("Known incompatible cross-channel LayerNorm negative control did not separate")
    return dict(native_shape=[3,8], shape_valid_compact=[3,6], output_gap=output_gap,
                gradient_gap=gradient_gap, compatible=False, source="actual SelectiveMessage added projection")


def audit(depgraph, device):
    raw_cases = {}
    for case in ("batch_norm", "domain_bn_residual"):
        model, inputs, q, a = fixture(case, device)
        raw_cases[case] = raw_trace(model, inputs[0], q, a, DROP, stage=1, depgraph=depgraph)
    model, inputs, q, a = fixture("domain_bn_residual", device)
    mid = raw_trace(model, inputs[0], q, a, DROP, stage=0, depgraph=depgraph)
    if not all(case["extra_targets"] for case in raw_cases.values()) or not mid["missing_known_targets"]:
        raise ValueError("Whole-model negative scope did not reproduce at the pinned version")
    return dict(
        upstream=dict(commit=UPSTREAM, spdx="MIT", source_pins=SOURCE_PINS),
        raw_terminal_groups=raw_cases, raw_additive_middle_group=mid,
        terminal=[terminal_numeric(c, depgraph, device) for c in CASES],
        normalization_negative=residual_normalization_negative(),
        data="synthetic features through actual stock G4 model", device=device, torch=torch.__version__,
        real_data_reads=0, query_reads=0, optimizer_updates=0, production_replacement=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--torch-pruning", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    code = _code(args.expected_commit)
    out = external_directory(args.out)
    if out.exists():
        raise ValueError("Fresh external report required")
    value = audit(pinned_depgraph(args.torch_pruning), args.device)
    require_frozen_code(code)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(dict(status="passed", commit=code["commit"], **value), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
