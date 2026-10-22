import ctypes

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


def function(name, arguments):
    return bind(library("kernels/operators/classic/classic.cu"), name, arguments)


def matrix(x):
    validate(x)
    if x.ndim != 2 or x.shape[1] == 0 or x.numel() >= 2**31 or x.shape[0] > 65535:
        raise ValueError("expected [rows<=65535, columns>0], fewer than 2**31 elements")
    return x.shape


def transpose(x, *, out=None, version="padded"):
    m, n = matrix(x)
    versions = {"direct": 0, "shared": 1, "padded": 2}
    if version not in versions:
        raise ValueError("transpose version must be direct/shared/padded")
    out = output_like((n, m), (x,), out)
    checked(
        function("gkl_transpose", [POINTER, POINTER, INT, INT, INT, POINTER])(
            *pointers(x, out), m, n, versions[version], stream()
        )
    )
    return out


def row_operation(x, *, out=None, operation="sum"):
    rows, d = matrix(x)
    kinds = {"serial_sum": 0, "sum": 1, "softmax": 2}
    if operation not in kinds:
        raise ValueError("unknown row operation")
    out = output_like(x.shape if operation == "softmax" else (rows,), (x,), out)
    checked(
        function("gkl_row", [POINTER, POINTER, INT, INT, INT, POINTER])(
            *pointers(x, out), rows, d, kinds[operation], stream()
        )
    )
    return out


def norm(x, gamma, *, beta=None, residual=None, eps=1e-5, out=None):
    rows, d = matrix(x)
    if not 0 < eps < float("inf"):
        raise ValueError("epsilon must be positive and finite")
    parameters = (
        [gamma]
        + ([beta] if beta is not None else [])
        + ([residual] if residual is not None else [])
    )
    validate(x, *parameters)
    if gamma.shape != (d,) or (beta is not None and beta.shape != (d,)):
        raise ValueError("gamma/beta must match row width")
    if residual is not None and (residual.shape != x.shape or beta is not None):
        raise ValueError("residual RMSNorm requires matching residual and no beta")
    out = output_like(x.shape, (x, *parameters), out)
    kind = 2 if residual is not None else (0 if beta is not None else 1)
    checked(
        function("gkl_norm", [POINTER] * 5 + [INT, INT, ctypes.c_float, INT, POINTER])(
            POINTER(x.data_ptr()),
            POINTER(residual.data_ptr()) if residual is not None else None,
            POINTER(gamma.data_ptr()),
            POINTER(beta.data_ptr()) if beta is not None else None,
            POINTER(out.data_ptr()),
            rows,
            d,
            eps,
            kind,
            stream(),
        )
    )
    return out


def fused_bias_relu(x, bias, *, out=None):
    rows, d = matrix(x)
    validate(x, bias)
    if bias.shape != (d,):
        raise ValueError("bias must match row width")
    out = output_like(x.shape, (x, bias), out)
    checked(
        function("gkl_bias_relu", [POINTER] * 3 + [INT, INT, POINTER])(
            *pointers(x, bias, out), rows, d, stream()
        )
    )
    return out


def scan(x, *, out=None):
    rows, d = matrix(x)
    if d > 256:
        raise ValueError(
            "this introductory inclusive scan supports at most 256 columns"
        )
    out = output_like(x.shape, (x,), out)
    checked(
        function("gkl_scan", [POINTER, POINTER, INT, INT, POINTER])(
            *pointers(x, out), rows, d, stream()
        )
    )
    return out


def rope(x, cosine, sine, *, split=False, out=None):
    rows, d = matrix(x)
    validate(x, cosine, sine)
    if d % 2 or cosine.shape != (rows, d // 2) or sine.shape != cosine.shape:
        raise ValueError("RoPE requires even width and [rows, width/2] cosine/sine")
    out = output_like(x.shape, (x, cosine, sine), out)
    checked(
        function("gkl_rope", [POINTER] * 4 + [INT, INT, INT, POINTER])(
            *pointers(x, cosine, sine, out), rows, d, split, stream()
        )
    )
    return out


def quantize(x, *, out=None, scales=None):
    rows, d = matrix(x)
    out = output_like(x.shape, (x,), out, dtype=torch.int8)
    scales = output_like((rows,), (x, out), scales)
    checked(
        function("gkl_quantize", [POINTER] * 3 + [INT, INT, POINTER])(
            *pointers(x, out, scales), rows, d, stream()
        )
    )
    return out, scales
