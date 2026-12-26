PROJECT_TESTS = r'''
import numpy as np
X = np.array([[70.0, 175, 36.8, 1], [82, 180, 38.1, 0], [55, 162, 37.0, 1], [91, 188, 37.4, 0]])
orig = X.copy()
imp = to_imperial(X)
assert np.allclose(imp[:, 0], X[:, 0] * 2.2046) and np.allclose(imp[:, 1], X[:, 1] * 0.3937) and np.allclose(imp[:, 2:], X[:, 2:]), "to_imperial: only columns 0 and 1 change"
z = zscore(X)
assert np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1), "zscore: every column should have mean 0 and std 1"
m = minmax(X)
assert np.allclose(m.min(axis=0), 0) and np.allclose(m.max(axis=0), 1), "minmax: every column from 0 to 1"
c = centre_rows(X)
assert c.shape == X.shape and np.allclose(c.mean(axis=1), 0), "centre_rows: every row should average 0"
assert np.allclose(risk(X, np.array([0, 0, 0, 2.0])), [2, 0, 2, 0]), "risk: the weighted sum of each row"
assert np.allclose(safe_ratio(np.array([1.0, 2, 3]), np.array([2.0, 0, 3])), [0.5, 0, 1]), "safe_ratio: 0 where b is 0"
assert np.array_equal(X, orig), "do not change X"
'''
STARTER = r'''import numpy as np

def to_imperial(X):
    pass

def zscore(X):
    pass

def minmax(X):
    pass

def centre_rows(X):
    pass

def risk(X, weights):
    pass

def safe_ratio(a, b):
    pass
'''
