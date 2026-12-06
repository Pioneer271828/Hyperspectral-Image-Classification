"""Controlled factorial composition of physical G4 shortening and one INT8 layer."""

from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from compression.g4_cnn_stage1 import FIRST, SECOND, _CompactBackbone, _CompactModel
from compression.int8 import CalibratedMatrix, _kind
from compression.int8_cuda_pointwise import (
    CudaInt8PointConv, CudaPointwiseExecutionError, CudaPointwiseUnavailable, require_cuda_pointwise,
)
from compression.int8_model import _ObserveTraining, _replace
from compression.int8_torchao_onednn import OneDNNExecutionError, OneDNNPointConv, OneDNNUnavailable
from compression.int8_torchao_reference import frozen_parameters
from compression.precision_fallback import LIMITS, SMALL_CLASS_MAX_SUPPORT
from evaluation.classification_metrics import classification_metrics
from model.VCASAHGCN import DatasetAwareSSConv, MultiDatasetVCASAHGCN, VCASAHGCNBackbone
from monitoring.dependency_groups import HEADS, _protection
from research_runtime import digest, tensor_hash


SCHEMA = "wp10_compact_precision_controlled_v1"
SCENE = "controlled-g4"
LAYER = FIRST + ".point_conv"
CLASSES = (1, 2, 3)
CUDA_ALIGN = 16
RUNTIME_ERRORS = (CudaPointwiseExecutionError, OneDNNExecutionError)


class CompactCudaInt8PointConv(nn.Module):
    """Lower a 16-aligned compacted 64-to-width 1x1 convolution on CUDA via S8/S8 -> S32 _int_mm."""

    def __init__(self, native, out_channels):
        super().__init__()
        if type(out_channels) is not int or not (CUDA_ALIGN <= out_channels < 128) or out_channels % CUDA_ALIGN != 0:
            raise ValueError("Compact CUDA INT8 requires a 16-aligned physical output width in [16, 112]")
        p = frozen_parameters(native)
        weight = p["weight"]
        self.out_channels = out_channels
        self.input_scale = float(p["input_scale"].item())
        self.input_zero = int(p["input_zero"].item())
        self.output_scale = float(p["output_scale"].item())
        self.output_zero = int(p["output_zero"].item())
        if (weight.shape != (out_channels, 64) or p["bias"] is not None
                or not all(math.isfinite(s) and s > 0 for s in (self.input_scale, self.output_scale))
                or not 0 <= self.input_zero <= 127 or not 0 <= self.output_zero <= 255
                or not (torch.isfinite(p["weight_scales"]) & (p["weight_scales"] > 0)).all()):
            raise ValueError("Unsupported frozen compact WP10 weight shape or affine qparams")
        self.register_buffer("integer_weight", weight.contiguous())
        self.register_buffer("accumulator_scale", p["weight_scales"].float() * self.input_scale)
        self.eval()

    def centered_pixels(self, x):
        if (self.training or x.requires_grad or x.dtype != torch.float32 or not x.is_cuda
                or x.device != self.integer_weight.device or x.ndim != 4 or x.shape[1] != 64
                or min(x.shape) <= 0 or not torch.isfinite(x).all().item()):
            raise CudaPointwiseExecutionError("Expected finite float32 CUDA NCHW input for frozen compact inference")
        lo, hi = -self.input_zero, 127 - self.input_zero
        values = x.permute(0, 2, 3, 1).reshape(-1, 64).contiguous()
        return values.clamp(lo * self.input_scale, hi * self.input_scale).mul(1 / self.input_scale).round().clamp(lo, hi).to(torch.int8)

    def accumulate(self, pixels):
        count = pixels.shape[0]
        aligned = max(24, (count + 7) // 8 * 8)
        if aligned != count:
            pixels = F.pad(pixels, (0, 0, 0, aligned - count))
        try:
            result = torch._int_mm(pixels, self.integer_weight.T)
        except (RuntimeError, NotImplementedError) as error:
            if isinstance(error, torch.OutOfMemoryError):
                raise
            raise CudaPointwiseExecutionError("CUDA compact S8/S8 matrix multiply failed") from error
        if result.dtype != torch.int32 or result.shape != (aligned, self.out_channels):
            raise CudaPointwiseExecutionError("CUDA compact integer accumulator returned unexpected dtype or shape")
        return result[:count]

    def codes(self, x):
        accum = self.accumulate(self.centered_pixels(x))
        scaled = accum.float().mul(self.accumulator_scale).mul(1 / self.output_scale)
        codes = scaled.round().add(self.output_zero).clamp(0, 255).to(torch.uint8)
        return codes.view(x.shape[0], x.shape[2], x.shape[3], self.out_channels).permute(0, 3, 1, 2)

    def forward(self, x):
        return (self.codes(x).float() - self.output_zero) * self.output_scale


@dataclass(frozen=True)
class Arm:
    name: str
    compact: bool
    low_bit: bool


ARMS = (Arm("dense-fp32", False, False), Arm("compact-fp32", True, False),
        Arm("dense-int8", False, True), Arm("compact-int8", True, True))


@dataclass(frozen=True)
class Tile:
    key: str
    role: str
    image: torch.Tensor
    labels: torch.Tensor

    def pin(self):
        return [self.key, self.role, tensor_hash(self.image), tensor_hash(self.labels)]


def state_pin(model):
    return digest({name: tensor_hash(value) for name, value in model.state_dict().items()})


def geometry(model, arm, removed):
    """Check the same axes used by physical compaction, including consumers."""
    if arm not in ARMS or set(model.heads.keys()) != {SCENE}:
        raise ValueError("Use a registered controlled arm and its native head")
    if arm.compact and (not removed or len(set(removed)) != len(removed)
                        or any(type(index) is not int or not 0 <= index < 128 for index in removed)
                        or len(removed) >= 128):
        raise ValueError("Unique stage-1 removed channels with at least one retained channel required")
    width = 128 - len(removed) if arm.compact else 128
    types = (_CompactModel, _CompactBackbone) if arm.compact else (MultiDatasetVCASAHGCN, VCASAHGCNBackbone)
    backbone = model.backbone
    if (type(model), type(backbone)) != types or (backbone.interaction is not None
            or backbone.edge_updater is not None or backbone.graph_mode != "learned"
            or backbone.adapter.cache_attention or getattr(backbone, "stage1_width", width) != width):
        raise ValueError("Unsupported branch dependency or controlled graph topology")
    first, second = (model.get_submodule(key) for key in (FIRST, SECOND))
    point = first.point_conv.layer if type(first.point_conv) is CalibratedMatrix else first.point_conv
    if not arm.low_bit and point is not first.point_conv:
        raise ValueError("FP32 arm cannot carry calibration")
    if (type(first) is not DatasetAwareSSConv or type(second) is not DatasetAwareSSConv
            or _kind(point) != "conv1x1" or tuple(point.weight.shape) != (width, 64, 1, 1)
            or point.bias is not None or tuple(first.depth_conv.weight.shape) != (width, 1, 3, 3)
            or first.depth_conv.groups != width or tuple(second.point_conv.weight.shape) != (64, width, 1, 1)
            or first.norm.norm_type != "domain_bn" or second.norm.norm_type != "domain_bn"
            or SCENE not in second.norm.norm.norms
            or second.norm.norm.norms[SCENE].num_features != width):
        raise ValueError("Physical channel axes and pointwise shape differ")
    return width


def forward(model, tile):
    return model(SCENE, tile.image, superpixel_scale=16)


def calibration_plan(model, arm, removed, train_tiles):
    width = geometry(model, arm, removed)
    if (not arm.low_bit or type(model.get_submodule(LAYER)) is CalibratedMatrix or not train_tiles
            or any(tile.role != "controlled-training" for tile in train_tiles)):
        raise ValueError("Independent initial geometry and registered training tiles required for calibration")
    return dict(schema=SCHEMA, arm=arm.name, width=width, removed=list(removed) if arm.compact else [],
                graph=MultiDatasetVCASAHGCN.export_config(model), initial_state=state_pin(model),
                role="controlled-training", inputs=[tile.pin()[:3] for tile in train_tiles], layer=LAYER)


def calibrate(model, arm, removed, train_tiles, plan, *, expected_sha256):
    if digest(plan) != expected_sha256 or plan != calibration_plan(model, arm, removed, train_tiles):
        raise ValueError("Calibration scope or compact geometry changed")
    candidate = deepcopy(model).eval()
    layer = CalibratedMatrix(candidate.get_submodule(LAYER), qat=True)
    _replace(candidate, LAYER, _ObserveTraining(layer))
    with torch.no_grad():
        for tile in train_tiles:
            forward(candidate, tile)
    _replace(candidate, LAYER, layer.freeze())
    return candidate


def calibration_state(model, arm, removed, plan):
    width = geometry(model, arm, removed)
    layer = model.get_submodule(LAYER)
    if (not arm.low_bit or type(layer) is not CalibratedMatrix or not bool(layer.ranges_frozen)
            or not isinstance(plan, dict)
            or int(layer.batches_seen) != len(plan.get("inputs", ())) or plan.get("width") != width
            or plan.get("removed") != (list(removed) if arm.compact else [])
            or plan.get("role") != "controlled-training" or plan.get("layer") != LAYER
            or plan.get("arm") != arm.name or plan.get("schema") != SCHEMA
            or plan.get("graph") != MultiDatasetVCASAHGCN.export_config(model)
            or any(bool(q.observer_enabled) or not bool(q.fake_quant_enabled) for q in layer.quantizers())
            or [q.scale.numel() for q in layer.quantizers()] != [1, width, 1]):
        raise ValueError("Frozen calibration does not match the selected arm")
    return digest(dict(plan=plan, quantizers=[state_pin(q) for q in layer.quantizers()]))


class NoIntegerBackend(RuntimeError):
    """A valid controlled candidate has no matching executable integer backend."""


def integer_model(model, arm, removed, device):
    device = torch.device(device)
    width = geometry(model, arm, removed)
    layer = model.get_submodule(LAYER)
    if (type(layer) is not CalibratedMatrix or layer.training or model.training
            or not bool(layer.ranges_frozen) or not arm.low_bit):
        raise ValueError("Only a frozen recovered low-bit master can be lowered")
    result = deepcopy(model).requires_grad_(False)
    try:
        if device.type == "cpu":
            if not (torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled):
                raise NoIntegerBackend("onednn_unavailable")
            native = OneDNNPointConv(layer.convert())
        elif device.type == "cuda":
            if width == 128:
                require_cuda_pointwise(device)
                native = CudaInt8PointConv(layer.convert())
            elif width >= CUDA_ALIGN and width % CUDA_ALIGN == 0:
                require_cuda_pointwise(device)
                native = CompactCudaInt8PointConv(layer.convert(), width)
            else:
                raise NoIntegerBackend("cuda_physical_output_width_unqualified")
        else:
            raise NoIntegerBackend("unsupported_device")
    except (CudaPointwiseUnavailable, OneDNNUnavailable) as error:
        raise NoIntegerBackend("integer_backend_unavailable") from error
    _replace(result, LAYER, native)
    return result.to(device).eval()


@torch.no_grad()
def complete_scan(model, tiles):
    """Return three heads only after all tiles complete and outputs transfer."""
    if not tiles:
        raise ValueError("Controlled scan requires at least one tile")
    device = next(model.parameters()).device
    committed = []
    for tile in tiles:
        image = Tile(tile.key, tile.role, tile.image.to(device), tile.labels)
        heads = tuple(value.cpu() for value in forward(model, image))
        if len(heads) != len(HEADS) or any(
                value.shape != (tile.labels.numel(), len(CLASSES)) or not torch.isfinite(value).all()
                for value in heads):
            raise ValueError("Native controlled scan produced incomplete or nonfinite output")
        committed.append(heads)
    return tuple(torch.cat(parts) for parts in zip(*committed, strict=True))


def protection(fp32, proposed, labels, training_support):
    ids = CLASSES
    small = [class_id for class_id in ids if training_support[class_id - 1] <= SMALL_CLASS_MAX_SUPPORT]
    truth = labels.cpu().numpy()
    before = [(probability.argmax(1) + 1).cpu().numpy() for probability in fp32]
    after = [(probability.argmax(1) + 1).cpu().numpy() for probability in proposed]
    return {
        key: _protection(classification_metrics(truth, old, ids), classification_metrics(truth, new, ids),
                         truth, old, new, ids, small, LIMITS)
        for key, old, new in zip(HEADS, before, after, strict=True)
    }


def evidence_scope(model, fallback, arm, removed, plan, scales, device, arithmetic, guard_tiles):
    """Bind a device- and arm-specific controlled attestation, never a release proof."""
    fallback_arm = ARMS[int(arm.compact)]
    geometry(fallback, fallback_arm, removed)
    if calibration_state(model, arm, removed, plan) != scales:
        raise ValueError("Frozen scales changed from the arm's own calibration")
    if not guard_tiles or any(tile.role != "controlled-guard" for tile in guard_tiles):
        raise ValueError("Controlled qualification requires an independent guard cohort")
    return digest(dict(schema=SCHEMA, arm=arm.name, layer=LAYER, candidate=state_pin(model),
                       fallback=state_pin(fallback), scales=scales, device=str(device),
                       arithmetic=arithmetic, guard=[tile.pin() for tile in guard_tiles]))


def qualify(scope, guards):
    if (not isinstance(guards, dict) or set(guards) != set(HEADS)
            or any(not isinstance(row, dict) or type(row.get("passes_metric_guards")) is not bool
                   for row in guards.values())):
        raise ValueError("Every native head needs an independent guard")
    return dict(schema=SCHEMA, scope_sha256=scope, guards=guards,
                passed=all(row["passes_metric_guards"] is True for row in guards.values()))


def dispatch(primary, fallback, tiles, proof, scope, *, expected_proof_sha256):
    """Consume a complete request or restart at tile one on the matching FP32 arm."""
    if primary is None:
        return complete_scan(fallback, tiles), "integer_backend_unavailable"
    try:
        valid = (isinstance(proof, dict) and proof.get("schema") == SCHEMA and proof.get("scope_sha256") == scope
                 and digest(proof) == expected_proof_sha256
                 and isinstance(proof.get("guards"), dict) and set(proof["guards"]) == set(HEADS)
                 and proof == qualify(scope, proof["guards"]))
    except (ValueError, TypeError):
        valid = False
    if not valid:
        return complete_scan(fallback, tiles), "foreign_or_expired_proof"
    if not proof["passed"]:
        return complete_scan(fallback, tiles), "three_head_protection"
    try:
        return complete_scan(primary, tiles), "integer"
    except RUNTIME_ERRORS:
        return complete_scan(fallback, tiles), "integer_runtime_fault"
