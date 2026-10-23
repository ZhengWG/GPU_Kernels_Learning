import torch

from kernels.operators.dropout_philox.run import mask


def reference(q, k, v, go, causal, p, seed, offset):
    a, b, c = [t.detach().double().requires_grad_() for t in (q, k, v)]
    groups = q.shape[1] // k.shape[1]
    scores = (
        a @ b.repeat_interleave(groups, dim=1).transpose(-1, -2) / q.shape[-1] ** 0.5
    )
    visible = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool)
    if causal:
        visible = torch.arange(k.shape[2], device=q.device)[None, :] <= (
            torch.arange(q.shape[2], device=q.device)[:, None] + k.shape[2] - q.shape[2]
        )
    scores = scores.masked_fill(~visible, float("-inf"))
    # Fully masked rows have exactly zero probability and derivative.
    valid = visible.any(-1, keepdim=True)
    safe = torch.where(valid, scores, torch.zeros_like(scores))
    probabilities = safe.softmax(-1) * valid if k.shape[2] else scores
    keep = mask(scores.shape, seed=seed, offset=offset, dropout_p=p).double()
    out = (probabilities * keep / (1 - p)) @ c.repeat_interleave(groups, dim=1)
    grads = torch.autograd.grad(out, (a, b, c), go.double())
    return out.detach(), tuple(t.detach() for t in grads)


def inputs(dtype, layout, b=1, hq=4, hkv=2, nq=7, nk=11, d=17, dv=23):
    torch.manual_seed(123)
    result = []
    for shape in [(b, hq, nq, d), (b, hkv, nk, d), (b, hkv, nk, dv)]:
        if layout == "bshd":
            result.append(
                torch.randn(
                    shape[0], shape[2], shape[1], shape[3], device="cuda", dtype=dtype
                ).transpose(1, 2)
            )
        elif layout == "slice":
            result.append(
                torch.randn(*shape[:-1], shape[-1] * 2, device="cuda", dtype=dtype)[
                    ..., ::2
                ]
            )
        else:
            result.append(torch.randn(shape, device="cuda", dtype=dtype))
    return result
