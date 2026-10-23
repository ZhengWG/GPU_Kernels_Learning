from pathlib import Path

import torch
import triton
import triton.language as tl

from common.gpu import LOADED_SOURCES, output_like

LOADED_SOURCES.add(Path(__file__).resolve())


@triton.jit
def kernel(x, y, stride_row, stride_col, columns: tl.constexpr, BLOCK: tl.constexpr):
    # Promote before multiplication: small numel can have >2**31 stride offsets.
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK).to(tl.int64)
    value = tl.load(
        x + row * stride_row + c * stride_col, c < columns, other=-float("inf")
    ).to(tl.float32)
    peak = tl.max(value, 0)
    weight = tl.where(peak == -float("inf"), 0.0, tl.exp(value - peak))
    total = tl.sum(weight, 0)
    result = weight / tl.where(total == 0.0, 1.0, total)
    tl.store(y + row * columns + c, result, c < columns)


def softmax(x, *, out=None, num_warps=4):
    if (
        not x.is_cuda
        or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or x.ndim != 2
        or not 1 <= x.shape[1] <= 8192
        or x.numel() >= 2**31
        or x.device.index != torch.cuda.current_device()
        or any(s <= 0 for s in x.stride())
    ):
        raise ValueError(
            "expected current-device CUDA FP32/FP16/BF16 matrix, positive strides, 1..8192 columns"
        )
    if num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")
    out = output_like(x.shape, (x,), out, dtype=x.dtype)
    if x.shape[0]:
        kernel[(x.shape[0],)](
            x,
            out,
            *x.stride(),
            x.shape[1],
            triton.next_power_of_2(x.shape[1]),
            num_warps=num_warps,
        )
    return out
