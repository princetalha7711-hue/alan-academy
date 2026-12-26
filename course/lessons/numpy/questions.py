# NumPy lesson 1 (arrays, shapes and dtypes): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import numpy as np

NP = "import numpy as np\n"
def arr(rng, lo, hi, n=None): return [rng.randint(lo, hi) for _ in range(n or rng.randint(5, 7))]
CTX = [("heart rates", 55, 150), ("ticket prices", 200, 900), ("daily orders", 10, 90), ("exam marks", 30, 100)]

# ---------------- multiple choice: creating ----------------
@mcq_t("create")
def m_arange(rng):
    a, b, s = rng.randint(0, 5), rng.randint(15, 30), rng.choice([3, 4, 5]); e = f"np.arange({a}, {b}, {s}).tolist()"
    return finish(rng, "m_arange", f"What is `{e}`?", NP, run(NP, e), [repr(list(range(a, b + 1, s)) if (b - a) % s == 0 else list(range(a, b, s)) + [b]), repr(list(range(a + s, b, s))), repr(list(range(a, b, s + 1)))],
                  "arange works like range: it starts at start, adds the step, and stops before stop.")
@mcq_t("create")
def m_linspace(rng):
    a, n = rng.choice([0, 10, 20]), rng.choice([3, 5, 6]); b = a + (n - 1) * rng.choice([5, 10]); e = f"np.linspace({a}, {b}, {n}).tolist()"
    step = (b - a) / (n - 1)
    return finish(rng, "m_linspace", f"What is `{e}`?", NP, run(NP, e), [repr([a + step * i for i in range(n - 1)]), repr([float(x) for x in range(a, b, (b - a) // n or 1)][:n]), repr(float(n))],
                  "linspace gives exactly the count you ask for, evenly spaced, and includes the end value.")
@mcq_t("create")
def m_zeros_call(rng):
    r, c = rng.randint(2, 4), rng.randint(3, 6)
    return finish(rng, "m_zeros_call", f"Which line makes a table of zeros with {r} rows and {c} columns?", "", f"np.zeros(({r}, {c}))", [f"np.zeros({r}, {c})", f"np.zeros(({c}, {r}))", f"np.zero({r}, {c})"],
                  "The shape goes in as one tuple, rows first.")
@mcq_t("create")
def m_ragged(rng):
    a, b = arr(rng, 60, 99, 3), arr(rng, 60, 99, 2); e = f"np.array([{a}, {b}])"
    return finish(rng, "m_ragged", f"What happens when you run `{e}`?", NP, "ValueError", [f"an array of shape (2, 3)", "the shorter row is padded with 0", "an array of shape (5,)"],
                  "Rows of different lengths cannot form a table: NumPy raises ValueError (inhomogeneous shape).")
@mcq_t("create")
def m_full(rng):
    n, v = rng.randint(2, 4), rng.randint(5, 99); e = f"np.full({n}, {v}).tolist()"
    return finish(rng, "m_full", f"What is `{e}`?", NP, run(NP, e), [repr([v] * (n + 1)), repr([n] * v if v < 6 else [n, v]), repr(list(range(n, v))[:4])], "full(shape, value) fills the shape with that value.")

# ---------------- multiple choice: attributes ----------------
@mcq_t("attrs")
def m_attr(rng):
    shp = rng.choice([(2, 3), (3, 4), (4, 5), (2, 3, 4), (6,)]); attr = rng.choice(["shape", "ndim", "size"]); setup = NP + f"a = np.zeros({shp})"
    alt = {"shape": [repr(shp[::-1]), repr(int(np.prod(shp))), repr(len(shp))], "ndim": [repr(shp), repr(int(np.prod(shp))), repr(shp[0])], "size": [repr(shp), repr(sum(shp)), repr(len(shp))]}[attr]
    return finish(rng, "m_attr", f"`a = np.zeros({shp})`. What is `a.{attr}`?", setup, run(setup, f"a.{attr}"), alt, "shape is the size per dimension, ndim how many dimensions, size the total (the product of the shape).")
@mcq_t("attrs")
def m_reshape(rng):
    n = rng.choice([12, 20, 24, 30]); r = rng.choice([d for d in (2, 3, 4, 5, 6) if n % d == 0]); setup = NP + f"a = np.arange({n})"
    return finish(rng, "m_reshape", f"`a = np.arange({n})`. What is `a.reshape({r}, -1).shape`?", setup, run(setup, f"a.reshape({r}, -1).shape"), [repr((n // r, r)), repr((r, n)), "ValueError"], "-1 asks NumPy to work out that dimension so the size stays the same.")
@mcq_t("attrs")
def m_badreshape(rng):
    n = rng.choice([10, 14, 22]); setup = NP + f"a = np.arange({n})"
    return finish(rng, "m_badreshape", f"`a = np.arange({n})`. What does `a.reshape(3, -1)` give?", setup, "ValueError", [repr((3, n // 3)), repr((3, n // 3 + 1)), "a padded array"], f"{n} values cannot be split into 3 equal rows, so reshape raises ValueError.")
@mcq_t("attrs")
def m_len(rng):
    r, c = rng.randint(2, 6), rng.randint(2, 6); setup = NP + f"a = np.ones(({r}, {c}))"
    return finish(rng, "m_len", f"`a = np.ones(({r}, {c}))`. What is `len(a)`?", setup, run(setup, "len(a)"), [repr(r * c), repr(c), repr((r, c))], "len gives the size of the first dimension only: the number of rows.")

# ---------------- multiple choice: dtypes ----------------
@mcq_t("dtype")
def m_kind(rng):
    vals = rng.choice(["[1, 2, 3]", "[1, 2.5, 3]", "[1, '2', 3]", "[True, False, True]", "[1, 2, True]"]); e = f"np.array({vals}).dtype.kind"
    return finish(rng, "m_kind", f"What is `{e}`? (`'i'` int, `'f'` float, `'b'` bool, `'U'` text)", NP, run(NP, e), ["'i'", "'f'", "'U'", "'b'"], "One type must hold every value: bool → int → float → text.")
@mcq_t("dtype")
def m_astype(rng):
    xs = [round(rng.uniform(-9, 9), 1) for _ in range(3)]; e = f"np.array({xs}).astype(int).tolist()"
    return finish(rng, "m_astype", f"What is `{e}`?", NP, run(NP, e), [repr([int(round(x)) for x in xs]), repr([int(np.floor(x)) for x in xs]), repr([int(np.ceil(x)) for x in xs])], "astype(int) cuts off the decimal part towards zero; it does not round.")
@mcq_t("dtype")
def m_wrap(rng):
    v, add = rng.randint(200, 250), rng.randint(10, 80); e = f"(np.array([{v}], dtype=np.uint8) + np.uint8({add})).tolist()"
    return finish(rng, "m_wrap", f"What is `{e}`?", NP, run(NP, e), [repr([v + add]), repr([255]), "OverflowError"], "uint8 holds 0 to 255 and wraps round silently.")
@mcq_t("dtype")
def m_nan(rng):
    e = rng.choice(["bool(np.nan == np.nan)", "bool(np.isnan(np.nan))", "np.array([1, np.nan]).dtype.kind", "bool(np.isnan(np.array([3.0, np.nan]).mean()))"])
    return finish(rng, "m_nan", f"What is `{e}`?", NP, run(NP, e), ["True", "False", "'i'", "'f'"], "nan is never equal to anything, only floats hold nan, and nan spreads through sums and means.")
@mcq_t("dtype")
def m_close(rng):
    return finish(rng, "m_close", "Which test correctly checks that `x` equals 0.3, when `x = 0.1 + 0.2`?", "", "np.isclose(x, 0.3)", ["x == 0.3", "x is 0.3", "x.equals(0.3)"], "Floats are stored approximately, so compare them with a tolerance using np.isclose.")

# ---------------- multiple choice: arrays and lists ----------------
@mcq_t("lists")
def m_plus(rng):
    a = arr(rng, 1, 9, 3); op = rng.choice(["+", "*"]); lst = rng.choice([True, False])
    if lst: e = f"{a} {op} {a if op == '+' else 2}"; setup = ""
    else: e = f"(np.array({a}) {op} {('np.array(' + repr(a) + ')') if op == '+' else 2}).tolist()"; setup = NP
    right = run(setup or NP, e); lst_res = repr(a + a if op == "+" else a * 2); arr_res = repr([x + x for x in a] if op == "+" else [x * 2 for x in a])
    return finish(rng, "m_plus", f"What is `{e}`?", setup, right, [lst_res if right != lst_res else arr_res, "TypeError", repr(sum(a) * 2)], "For lists + joins and * repeats; for arrays they work element by element.")
@mcq_t("lists")
def m_build(rng):
    return finish(rng, "m_build", "Values arrive one at a time and you need an array of all of them at the end. What is fastest?", "", "Append to a list, then call np.array once", ["Call np.append for each value", "Make np.empty(0) and assign a[i]", "Convert to text and back"], "np.append copies the whole array each time; lists grow cheaply.")
@mcq_t("lists")
def m_nbytes(rng):
    n, t = rng.choice([1000, 5000, 250]), rng.choice([("float64", 8), ("float32", 4), ("int8", 1)]); setup = NP + f"a = np.zeros({n}, dtype=np.{t[0]})"
    return finish(rng, "m_nbytes", f"`a = np.zeros({n}, dtype=np.{t[0]})`. What is `a.nbytes`?", setup, run(setup, "a.nbytes"), [repr(n), repr(n * 8 if t[1] != 8 else n * 4), repr(t[1])], "nbytes = size × bytes per value (itemsize).")

# ---------------- coding tasks ----------------
@code_t("create")
def k_make(rng):
    name, lo, hi = rng.choice(CTX); a = arr(rng, lo, hi, 6)
    return task("k_make", "From a list to an array", f"`vals` is a list of {name}. Set `a` to it as a NumPy array, and `grid` to the same values arranged as 2 rows of 3.",
                NP + f"vals = {a!r}", "import numpy as np\n", [["type(a).__name__", "ndarray", "a should be a NumPy array."], ["a.tolist()", a, "a should hold the values in order."], ["grid.shape", (2, 3), "grid should be 2 × 3."], ["grid.tolist()", [a[:3], a[3:]], "grid should keep the order, row by row."]],
                "np.array(vals), then a.reshape(2, 3)", "import numpy as np\na = np.array(vals)\ngrid = a.reshape(2, 3)")
@code_t("create")
def k_space(rng):
    a, b, k = rng.choice([0, 10]), rng.choice([100, 50]), rng.choice([5, 6, 11])
    return task("k_space", "Dose levels", f"Set `doses` to {k} evenly spaced values from {a} to {b}, both included, and `steps` to the whole numbers from 0 up to but not including {b}, counting in tens.",
                NP, "import numpy as np\n", [["np.round(doses, 6).tolist()", [round(x, 6) for x in np.linspace(a, b, k).tolist()], f"doses should be {k} values from {a} to {b}."], ["steps.tolist()", list(range(0, b, 10)), "steps is wrong."]],
                f"np.linspace({a}, {b}, {k}) and np.arange(0, {b}, 10)", f"import numpy as np\ndoses = np.linspace({a}, {b}, {k})\nsteps = np.arange(0, {b}, 10)")
@code_t("create")
def k_blank(rng):
    beds, hrs = rng.randint(3, 8), rng.choice([12, 24]); v = rng.choice([-1, 0, 99])
    return task("k_blank", "A blank log", f"Make `log`, a table with {beds} rows (beds) and {hrs} columns (hours) where every value is {v}, and `ident`, the {beds} × {beds} identity matrix.",
                NP, "import numpy as np\n", [["log.shape", (beds, hrs), "log has the wrong shape."], ["bool((log == %d).all())" % v, True, f"every value of log should be {v}."], ["ident.tolist()", np.eye(beds).tolist(), "ident is wrong."]],
                f"np.full(({beds}, {hrs}), {v}) and np.eye({beds})", f"import numpy as np\nlog = np.full(({beds}, {hrs}), {v})\nident = np.eye({beds})")
@code_t("attrs")
def k_info(rng):
    shp = rng.choice([(3, 4), (2, 5), (4, 3, 2)])
    return task("k_info", "Read the shape", f"`data` is an array. Set `rows` to the size of its first dimension, `dims` to its number of dimensions and `total` to how many values it holds, using its attributes.",
                NP + f"data = np.zeros({shp})", "", [["rows", shp[0], "rows is wrong."], ["dims", len(shp), "dims is wrong."], ["total", int(np.prod(shp)), "total is wrong."]],
                "data.shape[0], data.ndim, data.size", "rows = data.shape[0]\ndims = data.ndim\ntotal = data.size")
@code_t("attrs")
def k_column(rng):
    a = arr(rng, 10, 99, rng.choice([4, 5, 6]))
    return task("k_column", "A single column", "scikit-learn wants one feature as a column. Set `col` to `x` reshaped into one column (let NumPy work out the rows), and `back` to `col` flattened into one row again with `reshape(-1)`.",
                NP + f"x = np.array({a})", "", [["col.shape", (len(a), 1), "col should have one column."], ["back.tolist()", a, "back should be the original row."]],
                "x.reshape(-1, 1) and col.reshape(-1)", "col = x.reshape(-1, 1)\nback = col.reshape(-1)")
@code_t("dtype")
def k_text(rng):
    a = arr(rng, 40, 99, 5)
    return task("k_text", "Numbers that arrived as text", "`raw` holds readings as strings. Set `nums` to them as integers and `avg` to their mean as a float.",
                NP + f"raw = np.array({[str(x) for x in a]!r})", "", [["nums.dtype.kind", "i", "nums should be integers."], ["nums.tolist()", a, "nums is wrong."], ["round(float(avg), 4)", round(sum(a) / 5, 4), "avg is wrong."]],
                "raw.astype(int), then .mean()", "nums = raw.astype(int)\navg = nums.mean()")
@code_t("dtype")
def k_round(rng):
    xs = [round(rng.uniform(35.5, 40.5), 2) for _ in range(5)]
    return task("k_round", "Round, then convert", "Set `whole` to the temperatures rounded to the nearest whole number as an int array (round first, then convert).",
                NP + f"t = np.array({xs})", "whole = ", [["whole.dtype.kind", "i", "whole should be integers."], ["whole.tolist()", np.round(np.array(xs)).astype(int).tolist(), "whole should be rounded, not cut off."]],
                "np.round(t).astype(int)", "whole = np.round(t).astype(int)")
@code_t("dtype")
def k_pixels(rng):
    px = [rng.randint(180, 255) for _ in range(4)] + [rng.randint(0, 60)]; add = rng.randint(20, 70)
    return task("k_pixels", "Brighten without wrapping", f"`img` is a `uint8` array. Set `bright` to every pixel plus {add}, capped at 255, without wrapping round: convert to int first, add, then use `np.minimum(..., 255)`.",
                NP + f"img = np.array({px}, dtype=np.uint8)", "bright = ", [["bright.tolist()", [min(p + add, 255) for p in px], "bright is wrong: did the values wrap round?"]],
                "np.minimum(img.astype(int) + add, 255)", f"bright = np.minimum(img.astype(int) + {add}, 255)")
@code_t("lists")
def k_collect(rng):
    n = rng.randint(5, 9); m = rng.randint(2, 5)
    return task("k_collect", "Build with a list, compute with an array", f"Loop over `range({n})`, appending `i * {m}` to a list, then set `a` to that list as an array and `total` to its sum.",
                NP, "import numpy as np\nitems = []\n", [["a.tolist()", [i * m for i in range(n)], "a is wrong."], ["int(total)", sum(i * m for i in range(n)), "total is wrong."]],
                "items.append(i * m) in the loop, then np.array(items)", f"import numpy as np\nitems = []\nfor i in range({n}):\n    items.append(i * {m})\na = np.array(items)\ntotal = a.sum()")
@code_t("lists")
def k_vector(rng):
    p = [rng.choice([450, 1200, 980, 2450]) for _ in range(4)]; d = rng.choice([0.9, 0.85, 0.8])
    return task("k_vector", "No loop needed", f"`prices` is a list. Set `sale` to every price times {d}, as a NumPy array, with no loop.",
                NP + f"prices = {p}", "", [["np.round(sale, 4).tolist()", [round(x * d, 4) for x in p], "sale is wrong."]],
                f"np.array(prices) * {d}", f"sale = np.array(prices) * {d}")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
