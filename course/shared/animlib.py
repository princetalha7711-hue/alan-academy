"""Step-by-step animated explainers for lessons.

In content.md write a block that starts with ```anim <title> and contains Python.
The Python runs at build time (with real numpy and pandas) and calls F(...) once per step:

    F("caption for this step", P("a", arr, hl=arr > 2), O("+"), P("b", other, ghost=...))

P(label, data, hl=, mark=, ghost=)  a grid: numpy array, list, scalar or pandas DataFrame/Series.
    hl    cells to highlight (blue): a boolean array of the same shape, or a list of (row, col)
    mark  cells to mark as a result (green), same forms
    ghost cells drawn faded (for example values broadcasting stretches but never stores)
O(text)  an operator or arrow between grids.
T(text)  a line of code shown above the grids for that step.
"""
import json

def _cells(data):
    try:
        import pandas as pd
        if isinstance(data, pd.Series): data = data.to_frame()
        if isinstance(data, pd.DataFrame):
            vals = [[_fmt(v) for v in row] for row in data.itertuples(index=False)]
            return vals, [str(c) for c in data.columns], [str(i) for i in data.index]
    except ImportError:
        pass
    import numpy as np
    raw = np.asarray(data)
    if raw.dtype.kind == "U": raw = np.vectorize(repr, otypes=[object])(raw)
    a = np.asarray(raw, dtype=object)
    if a.ndim == 0: a = a.reshape(1, 1)
    if a.ndim == 1: a = a.reshape(1, -1)
    if a.ndim > 2: raise ValueError("grids show 1-D or 2-D data; show a 3-D array one slice at a time")
    return [[_fmt(v) for v in row] for row in a.tolist()], None, None

def _fmt(v):
    if isinstance(v, bool) or type(v).__name__ == "bool_": return "True" if v else "False"
    if isinstance(v, float) or type(v).__name__.startswith("float"):
        if v != v: return "NaN"
        if v == int(v) and abs(v) < 1e6: return f"{v:.1f}"
        return f"{v:.6g}"
    return str(v)

def _mask(m, shape):
    if m is None: return []
    import numpy as np
    if isinstance(m, list) and m and isinstance(m[0], tuple): return [list(x) for x in m]
    a = np.asarray(m, dtype=bool)
    if a.ndim == 0: a = np.full(shape, bool(a))
    if a.ndim == 1: a = a.reshape(1, -1)
    return [[int(r), int(c)] for r, c in zip(*np.nonzero(a))]

class Builder:
    def __init__(self): self.frames = []
    def P(self, label, data, hl=None, mark=None, ghost=None):
        cells, cols, rows = _cells(data); shape = (len(cells), len(cells[0]) if cells else 0)
        return {"k": "g", "label": label, "cells": cells, "cols": cols, "rows": rows,
                "hl": _mask(hl, shape), "mark": _mask(mark, shape), "ghost": _mask(ghost, shape)}
    def O(self, text): return {"k": "o", "t": text}
    def T(self, text): return {"k": "t", "t": text}
    def F(self, caption, *items): self.frames.append({"cap": caption, "items": list(items)})

def build(title, src):
    b = Builder(); ns = {"F": b.F, "P": b.P, "O": b.O, "T": b.T}
    exec("import numpy as np\nimport pandas as pd\n" + src, ns)
    if not b.frames: raise ValueError(f"explainer {title!r} has no steps")
    return json.dumps({"title": title, "frames": b.frames})
