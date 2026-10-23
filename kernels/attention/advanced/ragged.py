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
class Workspace:
    signature: tuple
    query_offsets: torch.Tensor
    key_offsets: torch.Tensor | None
    pages: torch.Tensor | None
    key_lengths: torch.Tensor | None
    states: torch.Tensor
    splits: int
    batch: int


def _signature(q, k, v, paged):
    validate(q, k, v)
    if q.ndim != 3 or k.ndim != (4 if paged else 3) or k.shape[:-1] != v.shape[:-1]:
        raise ValueError(
            "expected Q [Tq,Hq,D], packed KV [Tk,Hkv,D] or paged KV [P,S,Hkv,D]"
        )
    hq, d = q.shape[-2:]
    hkv = k.shape[-2]
    if hq <= 0 or hkv <= 0 or hq % hkv or k.shape[-1] != d:
        raise ValueError("whole GQA groups and matching Q/K width required")
    if not 1 <= d <= 128 or not 1 <= v.shape[-1] <= 128:
        raise ValueError("feature widths must be 1..128")
    if (
        max(q.numel(), k.numel(), v.numel(), q.shape[0] * hq * (v.shape[-1] + 2))
        >= 2**31
    ):
        raise ValueError("32-bit offsets required")
    return tuple(q.shape), tuple(k.shape), tuple(v.shape), q.device


def prepare(
    q, k, v, query_offsets, *, key_offsets=None, pages=None, key_lengths=None, splits=1
):
    paged = pages is not None
    shapes = _signature(q, k, v, paged)
    if not isinstance(splits, int) or not 1 <= splits <= 64:
        raise ValueError("splits must be 1..64")

    def offsets(values, end):
        if (
            not isinstance(values, (list, tuple))
            or len(values) < 2
            or values[0] != 0
            or values[-1] != end
            or any(type(x) is not int or x < 0 for x in values)
            or any(a > b for a, b in zip(values, values[1:]))
        ):
            raise ValueError(
                "offsets must be nondecreasing integers from 0 to total tokens"
            )
        return torch.tensor(values, device=q.device, dtype=torch.int32)

    qo = offsets(query_offsets, q.shape[0])
    batch = len(query_offsets) - 1
    if batch > 64:
        raise ValueError("this teaching lookup supports at most 64 sequences")
    ko = table = lengths = None
    if paged:
        if (
            key_offsets is not None
            or not isinstance(key_lengths, (list, tuple))
            or len(key_lengths) != batch
        ):
            raise ValueError("paged mode requires key_lengths and no key_offsets")
        if (
            not isinstance(pages, (list, tuple))
            or len(pages) != batch
            or k.shape[1] <= 0
        ):
            raise ValueError(
                "supply a rectangular CPU page table with one row per sequence"
            )
        width = len(pages[0])
        if width <= 0 or any(len(row) != width for row in pages):
            raise ValueError("page table must be nonempty and rectangular")
        for row, length in zip(pages, key_lengths):
            if type(length) is not int or not 0 <= length <= width * k.shape[1]:
                raise ValueError("key length exceeds page table capacity")
            for j, index in enumerate(row):
                if type(index) is not int or (
                    j * k.shape[1] < length and not 0 <= index < k.shape[0]
                ):
                    raise ValueError("every used physical page index must be in range")
        table = torch.tensor(pages, dtype=torch.int32, device=q.device)
        lengths = torch.tensor(key_lengths, dtype=torch.int32, device=q.device)
    else:
        if key_lengths is not None:
            raise ValueError("packed mode uses key_offsets")
        ko = offsets(key_offsets, k.shape[0])
        if len(key_offsets) != len(query_offsets):
            raise ValueError("Q/K batch count mismatch")
    size = q.shape[0] * q.shape[1] * splits * (v.shape[-1] + 2)
    if size >= 2**31:
        raise ValueError("split scratch exceeds 32-bit offsets")
    return Workspace(
        shapes,
        qo,
        ko,
        table,
        lengths,
        torch.empty(size, device=q.device),
        splits,
        batch,
    )


def attention(q, k, v, workspace, *, causal=False, out=None):
    paged = workspace.pages is not None
    if _signature(q, k, v, paged) != workspace.signature:
        raise ValueError("workspace signature mismatch")
    out = output_like((*q.shape[:2], v.shape[-1]), (q, k, v), out)
    tensors = (
        q,
        k,
        v,
        workspace.query_offsets,
        workspace.key_offsets,
        workspace.pages,
        workspace.key_lengths,
        workspace.states,
        out,
    )
    call = bind(
        library("kernels/attention/advanced/ragged.cu"),
        "gkl_ragged",
        [POINTER] * 9 + [INT] * 10 + [POINTER],
    )
    checked(
        call(
            *[POINTER(t.data_ptr()) if t is not None else None for t in tensors],
            workspace.batch,
            q.shape[0],
            q.shape[1],
            k.shape[-2],
            q.shape[-1],
            v.shape[-1],
            workspace.splits,
            k.shape[1] if paged else 0,
            workspace.pages.shape[1] if paged else 0,
            bool(causal),
            stream(),
        )
    )
    return out
