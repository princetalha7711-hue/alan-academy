PROJECT_TESTS = r'''
import numpy as np
log = empty_log(3, 24)
assert log.shape == (3, 24) and log.dtype.kind == "f" and not log.any(), "empty_log: a float array of zeros, beds × hours"
assert np.allclose(hour_marks(0, 12, 5), [0, 3, 6, 9, 12]), "hour_marks: count values, both ends included"
assert len(hour_marks(6, 18, 13)) == 13, "hour_marks must give exactly count values"
t = from_text(["72", "95", "64"])
assert t.dtype.kind == "i" and t.tolist() == [72, 95, 64], "from_text: an int array"
img = np.array([250, 100, 230, 0], dtype=np.uint8)
assert fix_pixels(img).tolist() == [255, 140, 255, 40], "fix_pixels: add 40 without wrapping, cap at 255"
assert img.tolist() == [250, 100, 230, 0], "fix_pixels must not change img"
d = describe(np.zeros((2, 3)))
assert d == {"shape": (2, 3), "ndim": 2, "size": 6, "kind": "f"}, "describe a 2 × 3 float array"
assert describe(np.array(["a", "b"]))["kind"] == "U", "describe: text arrays have kind 'U'"
'''
STARTER = r'''import numpy as np

def empty_log(beds, hours):
    pass

def hour_marks(start, end, count):
    pass

def from_text(values):
    pass

def fix_pixels(img):
    pass

def describe(a):
    pass
'''
