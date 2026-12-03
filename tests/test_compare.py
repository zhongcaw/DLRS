import numpy as np

from coldrec.compare import paired_bootstrap


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    users = rng.integers(0, 300, size=2000)
    noise = rng.normal(0, 0.1, size=2000)

    mean, low, high, p = paired_bootstrap(users, noise, n_boot=2000)
    assert low < 0 < high and p > 0.05  # no real difference

    mean, low, high, p = paired_bootstrap(users, noise + 0.05, n_boot=2000)
    assert abs(mean - 0.05) < 0.01 and low > 0 and p < 0.001

    # One user with many targets must not make the interval look tighter than it is.
    users = np.concatenate([np.zeros(1000, int), np.arange(1, 21)])
    diff = np.concatenate([np.full(1000, 0.2), np.zeros(20)])
    _, low, high, p = paired_bootstrap(users, diff, n_boot=2000)
    assert low == 0.0 and p > 0.05
