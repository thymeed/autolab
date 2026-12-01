import numpy as np

from runner.tasks import KEY0, QUERY, VAL0, make_recall_batch


def test_recall_batch_structure():
    rng = np.random.default_rng(0)
    for d in (64, 256, 1024):
        inp, tgt = make_recall_batch(rng, 5, d)
        assert inp.shape == tgt.shape == (5, 8 + d + 12 - 1)
        for i in range(5):
            bind = {inp[i, 2 * j] - KEY0: inp[i, 2 * j + 1] - VAL0 for j in range(4)}
            pos = np.where(tgt[i] != -100)[0]
            assert len(pos) == 4
            for p in pos:  # input at p is the queried key, target is its value
                assert inp[i, p - 1] == QUERY
                assert bind[inp[i, p] - KEY0] == tgt[i, p] - VAL0
        assert (inp[:, 8 : 8 + d] < 256).all()  # filler is plain bytes
