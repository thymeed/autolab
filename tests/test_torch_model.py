import numpy as np
import pytest

torch = pytest.importorskip("torch")

from runner.evaluate import StateHook
from runner.model import SSMLM
from runner.quant import fake_quant, quantize_np
from runner.tasks import VOCAB


def _states():
    rng = np.random.default_rng(2)
    h = rng.normal(size=(3, 8, 4)).astype(np.float32)
    keep = np.array([True, False, False, True, False, False, False, False])
    return h, keep


def test_fake_quant_matches_numpy_reference():
    h, keep = _states()
    for bits in (8, 4, 2):
        for kp in (None, keep):
            ref = quantize_np(h, bits, kp)
            got = fake_quant(torch.from_numpy(h), bits, None if kp is None else torch.from_numpy(kp)).numpy()
            assert np.allclose(ref, got, atol=1e-6), (bits, kp is None)


def test_fake_quant_static_matches_numpy_reference():
    h, _ = _states()
    ref = quantize_np(h, 4, static=(-2.0, 3.0))
    got = fake_quant(torch.from_numpy(h), 4, static=(-2.0, 3.0)).numpy()
    assert np.allclose(ref, got, atol=1e-6)


@pytest.fixture
def model_and_input():
    torch.manual_seed(0)
    m = SSMLM(32, 2, 2, 8).eval()
    x = torch.randint(0, VOCAB, (2, 40))
    return m, x


def test_noop_hook_changes_nothing(model_and_input):
    m, x = model_and_input
    base = m(x)
    assert base.shape == (2, 40, VOCAB)
    assert torch.allclose(base, m(x, [StateHook(), StateHook()]), atol=1e-6)


def test_fewer_bits_larger_deviation(model_and_input):
    m, x = model_and_input
    base = m(x)
    q8 = m(x, [StateHook(bits=8), StateHook(bits=8)])
    q2 = m(x, [StateHook(bits=2), StateHook(bits=2)])
    assert (q8 - base).abs().mean() < (q2 - base).abs().mean()


def test_ablation_has_an_effect(model_and_input):
    m, x = model_and_input
    ab = torch.ones(2, m.d_inner, 1)
    ab[:, 0, 0] = 0
    assert not torch.allclose(m(x, [StateHook(ablate=ab), None]), m(x))


def test_causality(model_and_input):
    m, x = model_and_input
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % VOCAB
    assert torch.allclose(m(x2)[:, :-1], m(x)[:, :-1], atol=1e-5)
