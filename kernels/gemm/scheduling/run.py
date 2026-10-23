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
    inputs: tuple
    outputs: tuple
    descriptors: torch.Tensor
    tasks: int
    scratch: torch.Tensor | None = None
    splits: int = 1


def _validate(a, b):
    validate(a, b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected contiguous FP32 A[M,K], B[K,N]")
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    if max(m, n, k) > 65535 or max(m * n, m * k, k * n) >= 2**31:
        raise ValueError("dimensions <=65535 and 32-bit element offsets required")
    return m, n, k


def prepare(problems, *, outputs=None, splits=1):
    if not 1 <= len(problems) <= 64 or type(splits) is not int or not 1 <= splits <= 64:
        raise ValueError("1..64 groups and 1..64 splits required")
    if splits > 1 and len(problems) != 1:
        raise ValueError("split-K experiment supports one GEMM")
    if outputs is None:
        outputs = [None] * len(problems)
    if len(outputs) != len(problems):
        raise ValueError("output group count mismatch")
    inputs = tuple(x for pair in problems for x in pair)
    validate(*inputs)
    descriptors = []
    results = []
    tasks = 0
    scratch = None
    for (a, b), out in zip(problems, outputs):
        m, n, k = _validate(a, b)
        out = output_like((m, n), (*inputs, *results), out)
        results.append(out)
        target = out
        if splits > 1:
            if splits * m * n >= 2**31:
                raise ValueError("split scratch exceeds 32-bit offsets")
            scratch = torch.empty(splits, m, n, device=a.device)
            target = scratch
        tasks += ((m + 15) // 16) * ((n + 15) // 16)
        descriptors.append(
            [a.data_ptr(), b.data_ptr(), target.data_ptr(), m, n, k, tasks]
        )
    if tasks >= 2**31:
        raise ValueError("too many tiles")
    return Workspace(
        inputs,
        tuple(results),
        torch.tensor(descriptors, device=inputs[0].device, dtype=torch.int64),
        tasks,
        scratch,
        splits,
    )


def run(workspace, *, persistent_ctas=0, swizzle=False):
    if type(persistent_ctas) is not int or not 0 <= persistent_ctas <= 65535:
        raise ValueError("persistent_ctas must be 0..65535; zero launches one CTA/tile")
    validate(*workspace.inputs)
    lib = library("kernels/gemm/scheduling/scheduling.cu")
    if workspace.splits == 1:
        call = bind(lib, "gkl_grouped", [POINTER] + [INT] * 4 + [POINTER])
        checked(
            call(
                *pointers(workspace.descriptors),
                len(workspace.outputs),
                workspace.tasks,
                persistent_ctas,
                bool(swizzle),
                stream(),
            )
        )
    else:
        if persistent_ctas or swizzle:
            raise ValueError("split-K uses a regular tile grid")
        call = bind(lib, "gkl_splitk", [POINTER] * 3 + [INT] * 3 + [POINTER])
        checked(
            call(
                *pointers(
                    workspace.descriptors, workspace.scratch, workspace.outputs[0]
                ),
                workspace.tasks,
                workspace.outputs[0].numel(),
                workspace.splits,
                stream(),
            )
        )
    return workspace.outputs
