import ctypes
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


@dataclass
class Maps:
    signature: tuple
    encoded: object
    inputs: tuple


def signature(a, b):
    validate(a, b, dtype=torch.float16)
    if torch.cuda.get_device_capability() != (9, 0):
        raise ValueError("this experiment requires SM90a (validated on H20)")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected A[M,K], B[N,K] for A @ B.T")
    m, k = a.shape
    n, kb = b.shape
    if not m or not n or not k or m % 64 or n % 8 or k % 16 or kb != k:
        raise ValueError("M/N/K must be positive multiples of 64/8/16")
    if any(t.data_ptr() % 16 or t.numel() >= 2**31 for t in (a, b)) or m * n >= 2**31:
        raise ValueError("need 16-byte aligned pointers and 32-bit element indices")
    if m // 64 > 65535:
        raise ValueError("M exceeds grid.y limit")
    return tuple((tuple(t.shape), t.device, t.data_ptr()) for t in (a, b))


def _library():
    return library(
        "kernels/gemm/hopper/hopper.cu",
        extra_flags=("-code=sm_90a", "-lcuda"),
        architecture="compute_90a",
    )


def prepare(a, b):
    sig = signature(a, b)
    encoded = ctypes.create_string_buffer(256)
    call = bind(_library(), "gkl_hopper_maps", [POINTER] * 2 + [INT] * 3 + [POINTER])
    checked(
        call(a.data_ptr(), b.data_ptr(), a.shape[0], b.shape[0], a.shape[1], encoded)
    )
    return Maps(sig, encoded, (a, b))


def gemm(a, b, *, tma=True, maps=None, out=None):
    sig = signature(a, b)
    if tma:
        maps = prepare(a, b) if maps is None else maps
        if maps.signature != sig:
            raise ValueError("tensor maps refer to different inputs")
    out = output_like((a.shape[0], b.shape[0]), (a, b), out)
    call = bind(
        _library(), "gkl_hopper", [POINTER] * 3 + [INT] * 3 + [POINTER, INT, POINTER]
    )
    checked(
        call(
            a.data_ptr(),
            b.data_ptr(),
            out.data_ptr(),
            a.shape[0],
            b.shape[0],
            a.shape[1],
            maps.encoded if tma else None,
            bool(tma),
            stream(),
        )
    )
    return out
