"""Opt-in physical channel oracle for the fixed G4 terminal fusion boundary."""

from copy import deepcopy
import hashlib
import importlib
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn

from compression.channel_mapping import _slice_state
from model.region_pixel_alignment import broadcast_regions
from model.SAHGCN import HGNN_conv
from model.VCASAHGCN import DatasetAwareSSConv, MultiDatasetVCASAHGCN, SharedHGCN, VCASAHGCNBackbone


UPSTREAM = "e80127d7c6935c319a7dd6719b8a72e3c1fcbff9"
SOURCE_PINS = {
    "LICENSE": "73b75aa7704b862659dc7692374b6a5dd849701e3d63c5605be95933bec0edbb",
    "torch_pruning/dependency/graph.py": "8bef11cfff2e3801e69fb17c7e1363c1e1440b0494e4ac5232b6d8b9d34f2fb1",
    "torch_pruning/dependency/group.py": "ee6af9f5577bfb9334d23c968a21570e0b8d2a13ce080ef17162f890c4e88bf0",
    "torch_pruning/pruner/function.py": "922abab9bbb670df5ecdb28c25af5b1f06e24aa464284686c11e1586118f9678",
}
CNN = "backbone.CNN_Branch.1"
GRAPH = "backbone.HGNN_Branch.hgc2"
FAMILIES = ("heads", "hgnn_heads", "cnn_heads")


def pinned_depgraph(root):
    """Opt in to the author's exact, unmodified checkout before importing it."""
    root = Path(root).resolve(strict=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"])
    if head != UPSTREAM or dirty:
        raise ValueError("Clean fixed Torch-Pruning source required")
    if any(hashlib.sha256((root/name).read_bytes()).hexdigest() != sha for name, sha in SOURCE_PINS.items()):
        raise ValueError("Pinned author source or MIT notice differs")
    loaded = sys.modules.get("torch_pruning")
    if loaded is not None and Path(loaded.__file__).resolve().parents[1] != root:
        raise ValueError("Another Torch-Pruning source is already loaded")
    sys.path.insert(0, str(root))
    try:
        upstream = importlib.import_module("torch_pruning")
    finally:
        sys.path.pop(0)
    if Path(upstream.__file__).resolve().parents[1] != root:
        raise ValueError("Imported Torch-Pruning is outside the pinned checkout")
    return upstream


def _validate(model, removed):
    if (type(model) is not MultiDatasetVCASAHGCN or type(model.backbone) is not VCASAHGCNBackbone
            or model.backbone.graph_mode != "static" or model.backbone.edge_updater is not None
            or model.backbone.graph_router is not None
            or type(model.backbone.HGNN_Branch) is not SharedHGCN
            or type(model.get_submodule(GRAPH)) is not HGNN_conv
            or type(model.get_submodule(CNN)) is not DatasetAwareSSConv
            or any(layer.training for layer in model.modules())):
        raise ValueError("Stock evaluated G4 with a fixed graph and stock late fusion is required")
    domains = tuple(model.heads)
    if (not domains or any(tuple(getattr(model, family)) != domains for family in FAMILIES)
            or any(type(head) is not nn.Linear or head.in_features != 64 or head.bias is None
                   for family in FAMILIES for head in getattr(model, family).values())):
        raise ValueError("Every registered domain must expose its three stock input heads")
    cnn, graph = model.get_submodule(CNN), model.get_submodule(GRAPH)
    if (cnn.point_conv.in_channels != 128 or cnn.point_conv.out_channels != 64
            or cnn.depth_conv.groups != 64 or cnn.depth_conv.in_channels != 64 or cnn.depth_conv.out_channels != 64
            or cnn.point_conv.bias is not None or cnn.depth_conv.bias is None
            or graph.weight.shape != (128, 64) or graph.bias is None or graph.bias.shape != (64,)):
        raise ValueError("Unexpected original late-channel geometry")
    tensors = [value for value in model.state_dict().values() if value.numel()]
    storage = {(value.device, value.untyped_storage().data_ptr()) for value in tensors}
    if len(storage) != len(tensors):
        raise ValueError("Separately registered tensor aliases require a dedicated joint mapping")
    if (not removed or any(type(index) is not int or not 0 <= index < 64 for index in removed)
            or len(set(removed)) != len(removed) or len(removed) == 64):
        raise ValueError("Unique terminal channels with at least one retained channel are required")
    return domains


def declared_axes(domains):
    """Independent project channel table, in the native parameter orientation."""
    return {
        (CNN+".point_conv.weight", 0),
        (CNN+".depth_conv.weight", 0),
        (CNN+".depth_conv.bias", 0),
        (GRAPH+".weight", 1),
        (GRAPH+".bias", 0),
        *((f"{family}.{name}.weight", 1) for family in FAMILIES for name in domains),
    }


class _WidthAwareBackbone(VCASAHGCNBackbone):
    def cnn_stage2(self, pixels, image_shape, dataset_name=None):
        height, width = image_shape
        nchw = pixels.reshape(height, width, 128).permute(2, 0, 1).unsqueeze(0)
        result = self.CNN_Branch[1](nchw, dataset_name)
        return result.squeeze(0).permute(1, 2, 0).reshape(height * width, -1)


class _WitnessModel(MultiDatasetVCASAHGCN):
    def export_config(self):
        raise ValueError("Engineering witness has no production checkpoint schema")


def _copy_for_witness(model):
    config = model.export_config()
    with torch.random.fork_rng(devices=[]):
        copy = _WitnessModel(config["class_counts"], **config["backbone_kwargs"])
        copy.backbone = _WidthAwareBackbone(**config["backbone_kwargs"])
    copy.to(next(model.parameters())).eval()
    original = dict(model.named_modules())
    for name, layer in copy.named_modules():
        if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            if type(layer) is not type(original[name]) or layer.extra_repr() != original[name].extra_repr():
                raise ValueError(f"Non-stock normalization settings require separate review: {name}")
    for name, param in copy.named_parameters():
        param.requires_grad_(model.get_parameter(name).requires_grad)
    copy.load_state_dict(model.state_dict(), strict=True)
    return copy


class _GraphReadout(nn.Module):
    """A fixed Q/A graph readout has separate input and output channel spaces."""

    def __init__(self, branch, q, a):
        super().__init__()
        self.branch = branch
        self.register_buffer("q", q)
        self.register_buffer("a", a)

    def forward(self, regions, domain):
        return broadcast_regions(self.q, self.branch.forward_stage2(regions, self.a, domain))


class _Suffix(nn.Module):
    def __init__(self, model, q, a, shape):
        super().__init__()
        self.model = model
        self.graph = _GraphReadout(model.backbone.HGNN_Branch, q, a)
        self.shape = shape

    def forward(self, pixels, regions):
        outputs = []
        for domain in self.model.heads:
            cnn = self.model.backbone.cnn_stage2(pixels, self.shape, domain)
            graph = self.graph(regions, domain)
            outputs.extend(self.model.fuse_and_predict(cnn, graph, domain, return_logits=True))
        return tuple(outputs)


def _readout_pruner(depgraph):
    class ReadoutPruner(depgraph.pruner.BasePruningFunc):
        TARGET_MODULES = _GraphReadout

        def prune_out_channels(self, layer, idxs):
            projection = layer.branch.hgc2
            keep = [i for i in range(projection.bias.numel()) if i not in idxs]
            projection.weight = self._prune_parameter_and_grad(projection.weight, keep, 1)
            projection.bias = self._prune_parameter_and_grad(projection.bias, keep, 0)
            return layer

        def prune_in_channels(self, layer, idxs):
            raise ValueError("The fixed readout only permits terminal output deletion")

        def get_out_channels(self, layer):
            return layer.branch.hgc2.weight.shape[1]

        def get_in_channels(self, layer):
            return layer.branch.hgc2.weight.shape[0]

    return ReadoutPruner()


def _group_axes(trace, group, removed):
    model = trace.model
    cnn = model.get_submodule(CNN)
    allowed = {
        cnn.point_conv: ("prune_out_channels", {(CNN+".point_conv.weight", 0)}),
        cnn.depth_conv: ("prune_out_channels", {(CNN+".depth_conv.weight", 0), (CNN+".depth_conv.bias", 0)}),
        trace.graph: ("prune_out_channels", {(GRAPH+".weight", 1), (GRAPH+".bias", 0)}),
    }
    for family in FAMILIES:
        for name, head in getattr(model, family).items():
            allowed[head] = ("prune_in_channels", {(f"{family}.{name}.weight", 1)})
    named = {module: name for name, module in trace.named_modules()}
    named.update({parameter: name for name, parameter in trace.named_parameters()})
    axes = set()
    for dependency, chosen in group:
        layer = dependency.target.module
        if layer in allowed:
            handler, state = allowed[layer]
            if dependency.handler.__name__ != handler or sorted(chosen) != sorted(removed):
                raise ValueError("Upstream handler or original channel indices differ")
            axes.update(state)
        elif layer in named:
            raise ValueError(f"Unexpected real dependency {named[layer]}")
    if axes != declared_axes(tuple(model.heads)):
        raise ValueError("Late group missed required axes or domain consumers")
    return axes


def compact_terminal_for_audit(model, q, a, shape, removed, *, depgraph):
    """Trace a bounded suffix and shorten only its attested axes on a new copy."""
    domains = _validate(model, removed)
    height, width = shape
    if q.shape != (height*width, a.shape[0]) or a.shape != (a.shape[0], a.shape[0]):
        raise ValueError("Fixed graph axes must be distinct from channel axes")
    compact = _copy_for_witness(model)
    dtype_device = next(model.parameters())
    pixels = torch.linspace(-.5, .8, height*width*128, device=dtype_device.device, dtype=dtype_device.dtype)
    regions = torch.linspace(-.9, .2, a.shape[0]*128, device=dtype_device.device, dtype=dtype_device.dtype)
    trace = _Suffix(compact, q, a, shape)
    sample = (pixels.reshape(-1, 128), regions.reshape(-1, 128))
    with torch.enable_grad():
        graph = depgraph.DependencyGraph().build_dependency(
            trace, example_inputs=sample, customized_pruners={_GraphReadout: _readout_pruner(depgraph)}, verbose=False
        )
        group = graph.get_pruning_group(compact.get_submodule(CNN).point_conv, depgraph.prune_conv_out_channels, idxs=removed)
    if not graph.check_pruning_group(group):
        raise ValueError("Upstream rejected the bounded terminal group")
    axes = _group_axes(trace, group, removed)
    group.prune()
    kept = [i for i in range(64) if i not in removed]
    mapped = _slice_state(model.state_dict(), compact.state_dict(), {axis: kept for axis in axes})
    for name, actual in compact.state_dict().items():
        torch.testing.assert_close(actual, mapped[name], rtol=0, atol=0)
    proof = dict(
        removed=list(removed), retained=kept, axis_map=[list(axis) for axis in sorted(axes)],
        domains=list(domains), unchanged_named_tensors=len(mapped)-len(axes),
        exactly_mapped_named_tensors=len(axes), candidate_accepted=False, optimizer_updates=0,
    )
    return compact, proof


class _WholeG4(nn.Module):
    def __init__(self, model, q, a):
        super().__init__()
        self.model = model
        self.register_buffer("q", q)
        self.register_buffer("a", a)

    def forward(self, image):
        return tuple(logits for domain in self.model.heads for logits in
                     self.model(domain, image, self.q, self.a, return_logits=True))


def raw_trace(model, image, q, a, removed, *, stage, depgraph):
    """Read named targets of the upstream whole-model proposal without applying it."""
    domains = _validate(model, removed)
    audit_model = deepcopy(model)
    body = _WholeG4(audit_model, q, a)
    root = audit_model.backbone.CNN_Branch[stage].point_conv
    with torch.enable_grad():
        graph = depgraph.DependencyGraph().build_dependency(body, example_inputs=image, verbose=False)
        group = graph.get_pruning_group(root, depgraph.prune_conv_out_channels, idxs=removed)
    names = {layer: name for name, layer in audit_model.named_modules()}
    names.update({parameter: name for name, parameter in audit_model.named_parameters()})
    targets = {names[dep.target.module]: dep.handler.__name__ for dep, _ in group if dep.target.module in names}
    if stage == 1:
        expected = {CNN+".point_conv", CNN+".depth_conv", GRAPH+".weight", GRAPH+".bias"}
        expected.update(f"{family}.{domain}" for family in FAMILIES for domain in domains)
    else:
        expected = {GRAPH+".weight", GRAPH.replace("hgc2", "hgc1")+".weight",
                    GRAPH.replace("hgc2", "hgc1")+".bias"}
    return dict(upstream_group_check=bool(graph.check_pruning_group(group)), targets=targets,
                missing_known_targets=sorted(expected-targets.keys()), extra_targets=sorted(targets.keys()-expected)
                if stage == 1 else [], applied=False)
