import pytest
import torch

from kernels.gemm.scheduling.run import prepare, run

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("ctas", [0, 1, 7, 78])
@pytest.mark.parametrize("swizzle", [False, True])
def test_grouped(ctas, swizzle):
    torch.manual_seed(123)
    shapes = [
        (0, 9, 3),
        (1, 1, 0),
        (17, 33, 19),
        (145, 49, 65),
        (3, 0, 2),
        (129, 15, 1),
    ]
    problems = [
        (torch.randn(m, k, device="cuda"), torch.randn(k, n, device="cuda"))
        for m, n, k in shapes
    ]
    guards = [
        torch.full((m * n + 2,), float("nan"), device="cuda") for m, n, k in shapes
    ]
    outputs = [g[1:-1].reshape(m, n) for g, (m, n, k) in zip(guards, shapes)]
    workspace = prepare(problems, outputs=outputs)
    actual = run(workspace, persistent_ctas=ctas, swizzle=swizzle)
    for (a, b), out, guard in zip(problems, actual, guards):
        torch.testing.assert_close(
            out, (a.double() @ b.double()).float(), atol=2e-4, rtol=5e-5
        )
        assert torch.isnan(guard[[0, -1]]).all()


@pytest.mark.parametrize("shape", [(1, 1, 0), (17, 33, 19), (32, 64, 1025), (0, 3, 7)])
@pytest.mark.parametrize("splits", [2, 3, 16])
def test_splitk(shape, splits):
    torch.manual_seed(123)
    m, n, k = shape
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    workspace = prepare([(a, b)], splits=splits)
    out = run(workspace)[0]
    torch.testing.assert_close(
        out, (a.double() @ b.double()).float(), atol=2e-4, rtol=5e-5
    )


def test_rejections_and_stream():
    a = torch.ones(17, 9, device="cuda")
    b = torch.ones(9, 3, device="cuda")
    with pytest.raises(ValueError):
        prepare([(a, b)], outputs=[a])
    with pytest.raises(ValueError):
        prepare([(a, b), (a, b)], splits=2)
    with pytest.raises(ValueError):
        prepare([(a.half(), b.half())])
    with torch.cuda.stream(torch.cuda.Stream()):
        workspace = prepare([(a * 2, b * 3)], splits=3)
        torch.testing.assert_close(
            run(workspace)[0], torch.full((17, 3), 54.0, device="cuda")
        )
    torch.cuda.synchronize()
