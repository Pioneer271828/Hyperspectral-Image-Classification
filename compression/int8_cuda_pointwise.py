"""S8/S8 -> S32 CUDA lowering for the frozen WP10 reduced-range 1x1 convolution."""

from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch
from torch import nn
from torch.nn import functional as F

from compression.int8_torchao_reference import frozen_parameters


class CudaPointwiseUnavailable(RuntimeError):
    """This runtime does not implement the admitted CUDA integer contract."""


class CudaPointwiseExecutionError(RuntimeError):
    """The selected CUDA pointwise operation failed during inference."""


class CudaInt8PointConv(nn.Module):
    """Lower the 64-to-128 convolution independently at each spatial position."""

    def __init__(self, native):
        super().__init__()
        p = frozen_parameters(native)
        weight = p["weight"]
        self.input_scale = float(p["input_scale"].item())
        self.input_zero = int(p["input_zero"].item())
        self.output_scale = float(p["output_scale"].item())
        self.output_zero = int(p["output_zero"].item())
        if (weight.shape != (128, 64) or p["bias"] is not None
                or not all(math.isfinite(s) and s > 0 for s in (self.input_scale, self.output_scale))
                or not 0 <= self.input_zero <= 127 or not 0 <= self.output_zero <= 255
                or not (torch.isfinite(p["weight_scales"]) & (p["weight_scales"] > 0)).all()):
            raise ValueError("Unsupported frozen WP10 weight shape or affine qparams")
        self.register_buffer("integer_weight", weight.contiguous())
        self.register_buffer("accumulator_scale", p["weight_scales"].float() * self.input_scale)
        self.eval()

    def centered_pixels(self, x):
        if (self.training or x.requires_grad or x.dtype != torch.float32 or not x.is_cuda
                or x.device != self.integer_weight.device or x.ndim != 4 or x.shape[1] != 64
                or min(x.shape) <= 0 or not torch.isfinite(x).all().item()):
            raise CudaPointwiseExecutionError("Expected finite float32 CUDA NCHW input for frozen inference")
        lo, hi = -self.input_zero, 127 - self.input_zero
        values = x.permute(0, 2, 3, 1).reshape(-1, 64).contiguous()
        # qx - input_zero fits S8 for the original reduced input range [0, 127].
        return values.clamp(lo*self.input_scale, hi*self.input_scale).mul(1/self.input_scale).round().clamp(lo, hi).to(torch.int8)

    def accumulate(self, pixels):
        count = pixels.shape[0]
        aligned = max(24, (count + 7)//8*8)
        if aligned != count:
            pixels = F.pad(pixels, (0, 0, 0, aligned - count))
        try:
            result = torch._int_mm(pixels, self.integer_weight.T)
        except (RuntimeError, NotImplementedError) as error:
            if isinstance(error, torch.OutOfMemoryError):
                raise
            raise CudaPointwiseExecutionError("CUDA S8/S8 matrix multiply failed") from error
        if result.dtype != torch.int32:
            raise CudaPointwiseExecutionError("CUDA integer accumulator did not produce S32")
        return result[:count]

    def codes(self, x):
        accum = self.accumulate(self.centered_pixels(x))
        scaled = accum.float().mul(self.accumulator_scale).mul(1/self.output_scale)
        codes = scaled.round().add(self.output_zero).clamp(0, 255).to(torch.uint8)
        return codes.view(x.shape[0], x.shape[2], x.shape[3], 128).permute(0, 3, 1, 2)

    def forward(self, x):
        return (self.codes(x).float() - self.output_zero) * self.output_scale


_scan_checks = ContextVar("wp10_cuda_pointwise_scan_checks", default=None)


class CudaInt8PointConvOptimized(CudaInt8PointConv):
    """Reduce tensor materialization and validate the scan before publishing it."""

    @contextmanager
    def pending_inputs(self):
        checks = []
        token = _scan_checks.set((self, checks))
        try:
            yield checks
        finally:
            _scan_checks.reset(token)

    @staticmethod
    def inputs_finite(checks):
        return not checks or bool(torch.stack(checks).isfinite().all().item())

    def centered_pixels(self, x):
        if (self.training or x.requires_grad or x.dtype != torch.float32 or not x.is_cuda
                or x.device != self.integer_weight.device or x.ndim != 4 or x.shape[1] != 64
                or min(x.shape) <= 0):
            raise CudaPointwiseExecutionError("Expected finite float32 CUDA NCHW input for frozen inference")
        extrema = torch.aminmax(x)
        pending = _scan_checks.get()
        deferred = pending is not None and pending[0] is self
        if deferred:
            pending[1].extend(extrema)
        elif not self.inputs_finite(list(extrema)):
            raise CudaPointwiseExecutionError("Nonfinite input to the CUDA point convolution")

        # Work on a fresh NCHW tensor. The only layout copy moves S8 elements.
        lo, hi = -self.input_zero, 127 - self.input_zero
        values = x.clamp(lo*self.input_scale, hi*self.input_scale)
        if deferred:
            # The scan will reject invalid extrema. Keep casts and downstream
            # math defined while finishing that scan.
            values.nan_to_num_(nan=0.)
        values.mul_(1/self.input_scale).round_().clamp_(lo, hi)
        return values.to(torch.int8).permute(0, 2, 3, 1).reshape(-1, 64).contiguous()

    def _rounded_codes(self, x):
        values = self.accumulate(self.centered_pixels(x)).float()
        # Keep both float32 multiplications and the original rounding order.
        return values.mul_(self.accumulator_scale).mul_(1/self.output_scale).round_().add_(self.output_zero).clamp_(0,255)

    @staticmethod
    def _nchw(values, x):
        return values.view(x.shape[0], x.shape[2], x.shape[3], 128).permute(0, 3, 1, 2)

    def codes(self, x):
        return self._nchw(self._rounded_codes(x).to(torch.uint8), x)

    def forward(self, x):
        # Rounded values in [0,255] are exactly representable in FP32.
        values = self._rounded_codes(x).sub_(self.output_zero).mul_(self.output_scale)
        return self._nchw(values, x)


def require_cuda_pointwise(device):
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (8, 9)
            or str(torch.__version__) != "2.7.1+cu128"
            or not torch._C._dispatch_has_kernel_for_dispatch_key("aten::_int_mm", "CUDA")):
        raise CudaPointwiseUnavailable("The qualified Ada/PyTorch CUDA integer backend is unavailable")
