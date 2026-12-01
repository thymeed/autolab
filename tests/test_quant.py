import numpy as np

from runner.quant import quantize_np


def _states():
    rng = np.random.default_rng(1)
    return rng.normal(size=(3, 8, 4)).astype(np.float32)


def test_error_within_half_step():
    h = _states()
    for bits in (8, 4, 2):
        q = quantize_np(h, bits)
        for i in range(3):
            assert len(np.unique(q[i])) <= 2**bits
            lo, hi = min(h[i].min(), 0), max(h[i].max(), 0)
            step = (hi - lo) / (2**bits - 1)
            assert np.abs(q[i] - h[i]).max() <= step / 2 + 1e-6


def test_zeros_stay_exact():
    assert (quantize_np(np.zeros((1, 4, 2), np.float32), 4) == 0).all()


def test_kept_channels_untouched():
    h = _states()
    keep = np.array([True, False, False, True, False, False, False, False])
    q = quantize_np(h, 2, keep)
    assert (q[:, keep] == h[:, keep]).all()
    assert len(np.unique(q[0][~keep])) <= 4
    assert (quantize_np(h, 4, np.ones(8, bool)) == h).all()


def test_more_bits_less_error():
    h = _states()
    errs = [np.abs(quantize_np(h, b) - h).mean() for b in (2, 4, 8)]
    assert errs[0] > errs[1] > errs[2]
