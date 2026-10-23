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
from kernels.attention.forward.run import signature


@dataclass
class Workspace:
    signature: tuple
    probabilities: torch.Tensor
    ds: torch.Tensor


def prepare(q, k, v):
    shapes = signature(q, k, v)
    validate(q, k, v)
    shape = (*q.shape[:3], k.shape[2])
    return Workspace(
        shapes, torch.empty(shape, device=q.device), torch.empty(shape, device=q.device)
    )


def _call(
    q, k, v, *, causal, keep, dropout_p, workspace, out=None, dout=None, gradients=None
):
    shapes = signature(q, k, v)
    validate(q, k, v)
    if not math.isfinite(dropout_p) or not 0 <= dropout_p < 1:
        raise ValueError("dropout_p must be finite and in [0,1)")
    expected = (*q.shape[:3], k.shape[2])
    if keep is not None:
        validate(keep, dtype=torch.uint8)
        if tuple(keep.shape) != expected or keep.device != q.device:
            raise ValueError("keep must be uint8 [B,Hq,Lq,Lk] on the input device")
    elif dropout_p:
        raise ValueError("supply an explicit keep mask when dropout_p is nonzero")
    if not dropout_p and keep is not None:
        raise ValueError("keep requires dropout_p > 0")
    workspace = prepare(q, k, v) if workspace is None else workspace
    if workspace.signature != shapes:
        raise ValueError("workspace signature mismatch")
    if dout is None:
        out = output_like((*q.shape[:3], v.shape[-1]), (q, k, v), out)
        gradients = (None, None, None)
    else:
        validate(dout)
        if dout.shape != (*q.shape[:3], v.shape[-1]) or dout.device != q.device:
            raise ValueError("dout shape/device mismatch")
        if gradients is None:
            gradients = (None, None, None)
        if len(gradients) != 3:
            raise ValueError("expected three gradient outputs")
        grads = []
        for tensor, target in zip((q, k, v), gradients):
            grads.append(output_like(tensor.shape, (q, k, v, dout, *grads), target))
        gradients = tuple(grads)
    tensors = (
        q,
        k,
        v,
        dout,
        keep,
        workspace.probabilities,
        workspace.ds,
        out,
        *gradients,
    )
    call = bind(
        library("kernels/attention/advanced/training.cu"),
        "gkl_training",
        [POINTER] * 11 + [INT] * 9 + [ctypes.c_float, POINTER],
    )
    checked(
        call(
            *[POINTER(t.data_ptr()) if t is not None else None for t in tensors],
            q.shape[0],
            q.shape[1],
            k.shape[1],
            q.shape[2],
            k.shape[2],
            q.shape[-1],
            v.shape[-1],
            bool(causal),
            dout is not None,
            1 / (1 - dropout_p),
            stream(),
        )
    )
    return out if dout is None else gradients


def forward(
    q, k, v, *, causal=False, keep=None, dropout_p=0.0, workspace=None, out=None
):
    return _call(
        q,
        k,
        v,
        causal=causal,
        keep=keep,
        dropout_p=dropout_p,
        workspace=workspace,
        out=out,
    )


def backward(
    q,
    k,
    v,
    dout,
    *,
    causal=False,
    keep=None,
    dropout_p=0.0,
    workspace=None,
    gradients=None,
):
    return _call(
        q,
        k,
        v,
        causal=causal,
        keep=keep,
        dropout_p=dropout_p,
        workspace=workspace,
        dout=dout,
        gradients=gradients,
    )
