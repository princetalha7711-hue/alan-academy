PROJECT_TESTS = r'''
import numpy as np
s = np.arange(48)
d = to_days(s, 24)
assert d.shape == (2, 24) and d[1, 0] == 24, "to_days: one row per day"
X = features(np.array([72, 95]), np.array([36.8, 38.1]), np.array([120, 135]))
assert X.shape == (2, 3) and X[1].tolist() == [95, 38.1, 135], "features: one row per patient, columns hr, temp, bp"
m = add_month(np.zeros((3, 2)), np.ones((2, 2)))
assert m.shape == (5, 2) and m[-1, 0] == 1, "add_month: b goes under a"
tr, te = train_test(np.arange(20).reshape(10, 2), 0.8)
assert tr.shape == (8, 2) and te.shape == (2, 2) and te[0, 0] == 16, "train_test: first 80% of rows, then the rest"
assert as_batch(np.zeros((28, 28))).shape == (1, 28, 28), "as_batch: add a batch axis at the front"
assert flat_labels(np.array([[1], [0], [1]])).tolist() == [1, 0, 1], "flat_labels: shape (n,)"
'''
STARTER = r'''import numpy as np

def to_days(stream, hours):
    pass

def features(hr, temp, bp):
    pass

def add_month(a, b):
    pass

def train_test(X, share):
    pass

def as_batch(img):
    pass

def flat_labels(pred):
    pass
'''
