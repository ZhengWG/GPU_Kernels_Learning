import torch

from common.gpu import (
    INT,
    POINTER,
    bind,
    checked,
    library,
    output_like,
    pointers,
    stream,
    validate,
)


def gemm(a, b, *, out=None, version="shared"):
    versions = {"direct": 0, "shared": 1, "register": 2, "async": 3, "wmma": 4}
    if version not in versions:
        raise ValueError("GEMM version must be direct/shared/register/async/wmma")
    dtype = torch.float16 if version == "wmma" else torch.float32
    validate(a, b, dtype=dtype)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected [M,K] and [K,N]")
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    if max(m, n, k) > 65535 or max(m * n, m * k, k * n) >= 2**31:
        raise ValueError(
            "teaching GEMM requires dimensions <=65535 and 32-bit element offsets"
        )
    out = output_like((m, n), (a, b), out)
    call = bind(
        library("kernels/gemm/stages/gemm.cu"),
        "gkl_gemm",
        [POINTER] * 3 + [INT] * 4 + [POINTER],
    )
    checked(call(*pointers(a, b, out), m, n, k, versions[version], stream()))
    return out
