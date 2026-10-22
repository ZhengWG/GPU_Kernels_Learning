from dataclasses import dataclass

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


@dataclass
class Workspace:
    signature: tuple
    scores: torch.Tensor | None
    query_lengths: torch.Tensor | None
    key_lengths: torch.Tensor | None


def signature(q, k, v):
    if q.dtype not in (torch.float32, torch.float16):
        raise ValueError("attention supports FP32 and FP16")
    validate(q, k, v, dtype=q.dtype)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected [batch, heads, positions, features]")
    b, hq, nq, d = q.shape
    bk, hkv, nk, dk = k.shape
    if (
        b != bk
        or v.shape[:3] != k.shape[:3]
        or d != dk
        or hkv <= 0
        or hq <= 0
        or hq % hkv
    ):
        raise ValueError("batch, dimensions and whole GQA groups must match")
    if not 1 <= d <= 128 or not 1 <= v.shape[-1] <= 128 or b * hq > 65535:
        raise ValueError("feature widths must be 1..128 and batch*heads <=65535")
    if max(q.numel(), k.numel(), v.numel(), b * hq * nq * nk) >= 2**31:
        raise ValueError("32-bit element offsets required")
    return tuple(q.shape), tuple(k.shape), tuple(v.shape), q.dtype, q.device


def prepare(q, k, v, *, query_lengths=None, key_lengths=None, split=False):
    shapes = signature(q, k, v)
    b, hq, nq, _ = q.shape
    nk = k.shape[2]

    def lengths(values, maximum):
        if values is None:
            return None
        if len(values) != b or any(
            not isinstance(x, int) or not 0 <= x <= maximum for x in values
        ):
            raise ValueError(
                "lengths must be integer values inside the allocated sequence"
            )
        return torch.tensor(values, device=q.device, dtype=torch.int32)

    return Workspace(
        shapes,
        torch.empty((b * hq * nq, nk), device=q.device) if split else None,
        lengths(query_lengths, nq),
        lengths(key_lengths, nk),
    )


def attention(q, k, v, *, causal=False, version="tiled", workspace=None, out=None):
    shapes = signature(q, k, v)
    versions = {"split": 0, "online": 1, "tiled": 2}
    if version not in versions:
        raise ValueError("attention version must be split/online/tiled")
    if workspace is None:
        workspace = prepare(q, k, v, split=version == "split")
    if workspace.signature != shapes or (
        version == "split" and workspace.scores is None
    ):
        raise ValueError("workspace does not match this input/version")
    b, hq, nq, d = q.shape
    hkv, nk, dv = k.shape[1], k.shape[2], v.shape[-1]
    out = output_like((b, hq, nq, dv), (q, k, v), out, dtype=q.dtype)
    call = bind(
        library("kernels/attention/forward/attention.cu"),
        "gkl_attention",
        [POINTER] * 7 + [INT] * 10 + [POINTER],
    )
    optional = [
        POINTER(t.data_ptr()) if t is not None else None
        for t in (workspace.scores, workspace.query_lengths, workspace.key_lengths)
    ]
    checked(
        call(
            *pointers(q, k, v, out),
            *optional,
            b,
            hq,
            hkv,
            nq,
            nk,
            d,
            dv,
            bool(causal),
            versions[version],
            q.dtype == torch.float16,
            stream(),
        )
    )
    return out
