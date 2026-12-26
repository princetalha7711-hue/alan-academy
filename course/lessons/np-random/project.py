PROJECT_TESTS = r'''
import numpy as np
X = np.arange(20).reshape(10, 2); y = np.arange(10)
Xtr, Xte, ytr, yte = split(X, y, 0.8, np.random.default_rng(0))
assert Xtr.shape == (8, 2) and Xte.shape == (2, 2) and len(ytr) == 8, "split: 80% of rows for training"
assert (Xtr[:, 0] == ytr * 2).all() and (Xte[:, 0] == yte * 2).all(), "split: every row must stay with its label"
assert sorted(np.concatenate([ytr, yte]).tolist()) == list(range(10)), "split: every row used once"
assert not np.array_equal(ytr, np.arange(8)), "split: the rows should be shuffled"
w1 = wait_share(5, 6, 50_000, np.random.default_rng(1)); w2 = wait_share(5, 6, 50_000, np.random.default_rng(1))
assert w1 == w2 and 0.21 < w1 < 0.25, "wait_share: about 0.238 for rate 5 and 6 doctors, the same with the same seed"
lo, hi = boot_ci(np.array([10, 20, 30, 40, 50]), 5000, np.random.default_rng(2))
assert type(lo) is float and lo < 30 < hi and hi - lo < 30, "boot_ci: two floats around the mean"
pts = np.array([[0, 0], [5, 5], [1, 1], [9, 9]])
assert int(nearest(pts, 0)) == 2 and int(nearest(pts, 3)) == 1, "nearest: the closest other point"
assert np.allclose(fit_line(np.array([0, 1, 2, 3]), np.array([1, 3, 5, 7])), [1, 2]), "fit_line: y = 1 + 2x"
'''
STARTER = r'''import numpy as np

def split(X, y, share, rng):
    pass

def wait_share(rate, doctors, trials, rng):
    pass

def boot_ci(data, trials, rng):
    pass

def nearest(points, i):
    pass

def fit_line(x, y):
    pass
'''
