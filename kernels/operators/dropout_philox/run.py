import ctypes
import math

import torch

from common.gpu import INT, POINTER, bind, checked, library, output_like, stream

U64 = ctypes.c_uint64


def configuration(seed, offset, count, dropout_p):
    if any(type(x) is not int or not 0 <= x < 2**64 for x in (seed, offset)):
        raise ValueError("seed and offset must be unsigned 64-bit integers")
    if count < 0 or offset + max(count - 1, 0) >= 2**64:
        raise ValueError("random counter overflows uint64")
    if not math.isfinite(dropout_p) or not 0 <= dropout_p < 1:
        raise ValueError("dropout_p must be finite and in [0,1)")
    return math.floor(dropout_p * 2**32)


def _generate(shape, seed, offset, dropout_p, mode, out):
    if any(type(x) is not int or x < 0 for x in shape):
        raise ValueError("shape must contain nonnegative integers")
    count = math.prod(shape)
    if count >= 2**31:
        raise ValueError("experiment supports fewer than 2**31 elements")
    threshold = configuration(seed, offset, count, dropout_p)
    dtype = torch.uint8 if mode == 2 else torch.uint32
    device = torch.device("cuda", torch.cuda.current_device())
    anchor = torch.empty(0, device=device)
    out = output_like(shape, (anchor,), out, dtype=dtype)
    call = bind(
        library("kernels/operators/dropout_philox/random.cu"),
        "gkl_random",
        [POINTER, INT, U64, U64, U64, INT, POINTER],
    )
    checked(call(out.data_ptr(), count, seed, offset, threshold, mode, stream()))
    return out


def random_words(count, *, seed, offset=0, reference=False):
    return _generate((count,), seed, offset, 0, int(reference), None)


def mask(shape, *, seed, dropout_p, offset=0, out=None):
    return _generate(tuple(shape), seed, offset, dropout_p, 2, out)
