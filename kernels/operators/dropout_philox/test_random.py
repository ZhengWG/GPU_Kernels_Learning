import math

import pytest
import torch

from kernels.operators.dropout_philox.run import mask, random_words

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_known_answer():
    assert random_words(4, seed=0).cpu().tolist() == [
        0x6627E8D5,
        0xE169C58D,
        0xBC57AC4C,
        0x9B00DBD8,
    ]


@pytest.mark.parametrize("seed", [0, 123, 2**64 - 1])
@pytest.mark.parametrize("offset", [0, 1, 3, 4, 2**32 + 3])
def test_curand(seed, offset):
    actual = random_words(259, seed=seed, offset=offset)
    expected = random_words(259, seed=seed, offset=offset, reference=True)
    assert torch.equal(actual, expected)


def test_chunks():
    whole = random_words(283, seed=91, offset=7)
    parts = [
        random_words(n, seed=91, offset=o) for n, o in [(3, 7), (257, 10), (23, 267)]
    ]
    assert torch.equal(whole, torch.cat(parts))
    assert not torch.equal(whole, random_words(283, seed=92, offset=7))


@pytest.mark.parametrize("p", [0, 0.1, 0.5, 0.9, 1 - 2**-32])
def test_mask_threshold(p):
    words = random_words(200_003, seed=51, offset=9).to(torch.int64)
    actual = mask((200_003,), seed=51, offset=9, dropout_p=p)
    expected = words >= math.floor(p * 2**32)
    assert torch.equal(actual.bool(), expected)
    probability = actual.float().mean().item()
    assert abs(probability - (1 - p)) < 6 * math.sqrt(p * (1 - p) / len(words)) + 1e-5


def test_graph_and_stream():
    with torch.cuda.stream(torch.cuda.Stream()):
        out = torch.empty((3, 7), device="cuda", dtype=torch.uint8)
        mask(out.shape, seed=11, dropout_p=0.3, out=out)
        expected = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mask(out.shape, seed=11, dropout_p=0.3, out=out)
        graph.replay()
        assert torch.equal(out, expected)


def test_empty_and_guards():
    assert mask((0, 7), seed=1, dropout_p=0.2).numel() == 0
    for kwargs in [
        {"seed": -1},
        {"seed": True},
        {"seed": 0, "offset": 2**64 - 1},
        {"seed": 0, "dropout_p": 1},
        {"seed": 0, "dropout_p": float("nan")},
    ]:
        args = {"seed": 0, "dropout_p": 0.2}
        args.update(kwargs)
        with pytest.raises(ValueError):
            mask((2,), **args)
    with pytest.raises(ValueError):
        mask((2,), seed=1, dropout_p=0.2, out=torch.empty(2, device="cuda"))
