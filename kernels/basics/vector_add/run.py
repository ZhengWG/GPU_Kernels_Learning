import torch

from common.gpu import (
    INT,
    POINTER,
    SIZE,
    bind,
    checked,
    library,
    output_like,
    pointers,
    stream,
    validate,
)


def vector_add(x, z, *, out=None, version="direct"):
    validate(x, z)
    if x.ndim != 1 or x.shape != z.shape or version not in ("direct", "loop"):
        raise ValueError("matching vectors and version direct/loop required")
    out = output_like(x.shape, (x, z), out)
    function = bind(
        library("kernels/basics/vector_add/vector_add.cu"),
        "gkl_add",
        [POINTER, POINTER, POINTER, SIZE, POINTER, INT],
    )
    checked(function(*pointers(x, z, out), x.numel(), stream(), version == "loop"))
    return out


if __name__ == "__main__":
    x = torch.arange(1000, device="cuda", dtype=torch.float32)
    z = torch.full_like(x, 0.5)
    torch.testing.assert_close(vector_add(x, z), x + z, atol=0, rtol=0)
    print("vector_add: 1000 elements including tail passed")
