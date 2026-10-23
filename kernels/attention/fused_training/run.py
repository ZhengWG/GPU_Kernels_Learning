import ctypes
import math
from dataclasses import dataclass

import torch

from common.gpu import (
    INT,
    POINTER,
    bind,
    checked,
    library,
    output_like,
    stream,
    validate,
)
from kernels.operators.dropout_philox.run import U64, configuration

DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@dataclass
class Workspace:
    signature: tuple
    strides: object
    output: torch.Tensor
    maxima: torch.Tensor
    sums: torch.Tensor
    delta: torch.Tensor
    config: tuple | None = None
    saved_versions: tuple | None = None

    @property
    def auxiliary_bytes(self):
        return sum(
            t.numel() * t.element_size() for t in (self.maxima, self.sums, self.delta)
        )


def signature(q, k, v):
    if (
        any(
            t.ndim != 4 or not t.is_cuda or t.dtype != q.dtype or t.device != q.device
            for t in (q, k, v)
        )
        or q.dtype not in DTYPES
    ):
        raise ValueError("expected same-device/dtype CUDA FP32, FP16 or BF16 4D inputs")
    if q.device.index != torch.cuda.current_device():
        raise ValueError("select the input CUDA device first")
    b, hq, _nq, d = q.shape
    bk, hkv, _nk, dk = k.shape
    if (
        not b
        or not hq
        or not hkv
        or hq % hkv
        or b != bk
        or dk != d
        or v.shape[:3] != k.shape[:3]
        or not 1 <= d <= 128
        or not 1 <= v.shape[-1] <= 128
    ):
        raise ValueError("invalid GQA shapes; D and Dv must be in [1,128]")
    for t in (q, k, v):
        if (
            t.numel() >= 2**31
            or math.prod(t.shape[:3]) >= 2**31
            or any(size >= 2**31 for size in t.shape)
        ):
            raise ValueError("experiment uses 32-bit logical row/output indices")
        span = 1
        for stride, size in sorted(zip(t.stride(), t.shape)):
            if stride <= 0 or (size > 1 and stride < span):
                raise ValueError("inputs need positive, non-overlapping strides")
            span += (size - 1) * stride if size else 0
        if span >= 2**63:
            raise ValueError("input byte/element offset exceeds int64")
    if math.prod(q.shape[:3]) * v.shape[-1] >= 2**31:
        raise ValueError("output exceeds 32-bit element indices")
    return tuple(
        (tuple(t.shape), t.stride(), t.dtype, t.device, t.data_ptr(), t._version)
        for t in (q, k, v)
    )


def prepare(q, k, v):
    sig = signature(q, k, v)
    shape = q.shape[:3]
    return Workspace(
        sig,
        (ctypes.c_int64 * 12)(*[s for t in (q, k, v) for s in t.stride()]),
        torch.empty((*shape, v.shape[-1]), device=q.device),
        *[torch.empty(shape, device=q.device) for _ in range(3)],
    )


def _call(q, k, v, state, dout=None, gradients=None):
    causal, seed, offset, threshold, inverse = state.config
    call = bind(
        library("kernels/attention/fused_training/fused.cu"),
        "gkl_fused",
        [POINTER] * 12 + [INT] * 10 + [U64] * 3 + [ctypes.c_float, POINTER],
    )
    tensors = (
        q,
        k,
        v,
        state.output,
        state.maxima,
        state.sums,
        dout,
        state.delta,
        *(gradients if gradients is not None else (None, None, None)),
    )
    checked(
        call(
            *[t.data_ptr() if t is not None else None for t in tensors],
            ctypes.cast(state.strides, POINTER),
            q.shape[0],
            q.shape[1],
            k.shape[1],
            q.shape[2],
            k.shape[2],
            q.shape[-1],
            v.shape[-1],
            DTYPES.index(q.dtype),
            bool(causal),
            dout is not None,
            seed,
            offset,
            threshold,
            inverse,
            stream(),
        )
    )


def forward(q, k, v, *, causal=False, seed=0, offset=0, dropout_p=0.0, workspace=None):
    sig = signature(q, k, v)
    count = math.prod(q.shape[:3]) * k.shape[2]
    threshold = configuration(seed, offset, count, dropout_p)
    state = prepare(q, k, v) if workspace is None else workspace
    if state.signature != sig:
        raise ValueError("workspace/input signature mismatch or inputs modified")
    buffers = []
    for tensor, shape in [
        (state.output, (*q.shape[:3], v.shape[-1])),
        *[(t, q.shape[:3]) for t in (state.maxima, state.sums, state.delta)],
    ]:
        output_like(shape, (q, k, v, *buffers), tensor)
        buffers.append(tensor)
    state.config = (bool(causal), seed, offset, threshold, 1 / (1 - dropout_p))
    _call(q, k, v, state)
    state.saved_versions = tuple(
        t._version for t in (state.output, state.maxima, state.sums, state.delta)
    )
    return state.output, state


def backward(q, k, v, dout, state, *, gradients=None):
    if state.config is None or state.signature != signature(q, k, v):
        raise ValueError("backward requires an unmodified matching forward state")
    if state.saved_versions != tuple(
        t._version for t in (state.output, state.maxima, state.sums, state.delta)
    ):
        raise ValueError("forward state tensors were modified")
    validate(dout)
    if dout.shape != state.output.shape or dout.device != q.device:
        raise ValueError("dout must match the FP32 forward output")
    gradients = (None, None, None) if gradients is None else gradients
    if len(gradients) != 3:
        raise ValueError("expected three gradient outputs")
    inputs = [q, k, v, dout, state.output, state.maxima, state.sums, state.delta]
    actual = []
    for tensor, target in zip((q, k, v), gradients):
        actual.append(output_like(tensor.shape, (*inputs, *actual), target))
    _call(q, k, v, state, dout, actual)
    return tuple(actual)
