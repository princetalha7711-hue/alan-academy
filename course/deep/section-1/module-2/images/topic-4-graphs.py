"""Graphs for Module 2, Topic 4. Diagrams are drawn from the worked example; graphs 3 and 4 come from real calculations on made-up data (seed 0)."""
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from style import *

# ---------- the worked example ----------
x = np.array([1., 2.]); y = 3.; W1 = np.array([[1., -1.], [.5, 1.]]); b1 = np.zeros(2); v = np.array([.5, -1.]); c = 1.
z = x @ W1 + b1; h = np.maximum(0, z); yh = h @ v + c; L = (yh - y) ** 2
dyh = 2 * (yh - y); dv = dyh * h; dh = dyh * v; dz = dh * (z > 0); dW1 = np.outer(x, dz)
print("forward", z, h, yh, L, "backward", dyh, dv, dh, dz, dW1)
f = lambda a: f"{a:g}".replace("-", "−")

# 1. forward and backward through the small network
P = {"x1": (0, 2.2), "x2": (0, 0), "h1": (3.6, 2.2), "h2": (3.6, 0), "y": (7, 1.1), "L": (9.6, 1.1)}
def net(ax, vals, edges, title, col, back):
    for (a, b), (t, pos) in edges.items():
        (x0, y0), (x1, y1) = P[a], P[b]; d = np.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / d, (y1 - y0) / d; r = .47
        s, e = (x0 + ux * r, y0 + uy * r), (x1 - ux * r, y1 - uy * r)
        ax.annotate("", xy=s if back else e, xytext=e if back else s, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8))
        if t: ax.text(x0 + (x1 - x0) * pos, y0 + (y1 - y0) * pos, t, ha="center", va="center", fontsize=13, color=INK, bbox=dict(fc="white", ec="none", pad=1.5))
    for k, (cx, cy) in P.items():
        ax.add_patch(Circle((cx, cy), .45, fc=PALE if not back else "#FCEBDD", ec=col, lw=1.8)); ax.text(cx, cy, vals.get(k, ""), ha="center", va="center", fontsize=14, weight="bold", color=INK)
        ax.text(cx, cy + .58, {"x1": "x₁", "x2": "x₂", "h1": "h₁", "h2": "h₂", "y": "ŷ", "L": "loss"}[k], ha="center", fontsize=13, color=GREY)
    ax.set_title(title, loc="left"); ax.set(xlim=(-.6, 10.2), ylim=(-.65, 3.15), aspect="equal"); ax.axis("off")
E = [("x1", "h1", .5), ("x2", "h1", .28), ("x1", "h2", .28), ("x2", "h2", .5), ("h1", "y", .5), ("h2", "y", .5)]
W = {("x1", "h1"): (W1[0, 0], dW1[0, 0]), ("x2", "h1"): (W1[1, 0], dW1[1, 0]), ("x1", "h2"): (W1[0, 1], dW1[0, 1]), ("x2", "h2"): (W1[1, 1], dW1[1, 1]), ("h1", "y"): (v[0], dv[0]), ("h2", "y"): (v[1], dv[1])}
fig, (a, b) = plt.subplots(2, 1, figsize=(9.6, 8.2))
net(a, {"x1": f(x[0]), "x2": f(x[1]), "h1": f(h[0]), "h2": f(h[1]), "y": f(yh), "L": f(L)}, {**{(p, q): (f(W[p, q][0]), t) for p, q, t in E}, ("y", "L"): ("", .5)}, "Forward: values (weights on the lines)", BLUE, False)
net(b, {"x1": "data", "x2": "data", "h1": f(dh[0]), "h2": f(dh[1]), "y": f(dyh), "L": "1"}, {**{(p, q): (f(W[p, q][1]), t) for p, q, t in E}, ("y", "L"): ("", .5)}, "Backward: slopes of the loss (weight slopes on the lines)", ORANGE, True)
fig.tight_layout(); save(fig, "topic-4-worked.svg")

# 2. three local rules
fig, axs = plt.subplots(1, 3, figsize=(10, 4.2))
def gate(ax, title, sym, ins, out, bins, bout, note):
    ax.add_patch(Circle((2.2, 1.5), .5, fc="#F3F4F6", ec=INK, lw=1.6)); ax.text(2.2, 1.5, sym, ha="center", va="center", fontsize=11 if len(sym) > 1 else 15, weight="bold")
    ys = (2.6, .4) if len(ins) == 2 else (1.5,)
    for yy, i, g in zip(ys, ins, bins):
        e = (1.8, 1.5 + (yy - 1.5) * .28); ax.annotate("", xy=e, xytext=(.3, yy), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
        ax.text(-.1, yy + .12, i, color=BLUE, fontsize=15, weight="bold", ha="center"); ax.text(-.1, yy - .38, g, color=ORANGE, fontsize=15, weight="bold", ha="center")
    ax.annotate("", xy=(4, 1.5), xytext=(2.72, 1.5), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    ax.text(3.5, 1.72, out, color=BLUE, fontsize=15, weight="bold", ha="center"); ax.text(3.5, 1.02, bout, color=ORANGE, fontsize=15, weight="bold", ha="center")
    ax.set_title(title); ax.text(1.9, -.75, note, ha="center", va="top", fontsize=12, color=INK); ax.set(xlim=(-.7, 4.3), ylim=(-1.7, 3.1), aspect="equal"); ax.axis("off")
gate(axs[0], "Add", "+", ["3", "4"], "7", ["5", "5"], "5", "passes the slope\non unchanged"); gate(axs[1], "Multiply", "×", ["3", "4"], "12", ["20", "15"], "5", "each input gets slope ×\nthe other input"); gate(axs[2], "ReLU", "ReLU", ["−2"], "0", ["0"], "5", "blocks the slope when\nits input is negative")
fig.text(.5, -.02, "Blue: value going forward.   Orange: slope coming back.", ha="center", fontsize=13); fig.tight_layout(); save(fig, "topic-4-rules.svg")

# ---------- network for the checks: 5 examples, 4 inputs, 6 hidden (tanh, so no corners), 3 classes ----------
rng = np.random.default_rng(0); X = rng.normal(size=(5, 4)); t = np.array([0, 2, 1, 1, 0]); Y = np.eye(3)[t]
p0 = [rng.normal(size=(4, 6)), rng.normal(size=6), rng.normal(size=(6, 3)), rng.normal(size=3)]
def loss(p):
    H = np.tanh(X @ p[0] + p[1]); S = H @ p[2] + p[3]; S = S - S.max(1, keepdims=True); Q = np.exp(S); Q /= Q.sum(1, keepdims=True); return -np.log(Q[range(5), t]).mean(), H, Q
def grads(p, bug=False):
    _, H, Q = loss(p); D = (Q - Y) / 5; G = D @ p[2].T * (1 if bug else 1 - H ** 2); return [X.T @ G, G.sum(0), H.T @ D, D.sum(0)]
def numeric(p, h, central=True):
    out = []
    for a in p:
        g = np.zeros_like(a)
        for i in np.ndindex(a.shape):
            o = a[i]; a[i] = o + h; up = loss(p)[0]; a[i] = o - h if central else o; dn = loss(p)[0]; a[i] = o; g[i] = (up - dn) / (2 * h if central else h)
        out.append(g)
    return out
flat = lambda g: np.concatenate([q.ravel() for q in g])
def rel(u, w): return np.linalg.norm(u - w) / (np.linalg.norm(u) + np.linalg.norm(w))
true = flat(grads(p0)); hs = 10. ** np.arange(-13, 0)
e1 = [rel(true, flat(numeric(p0, k, False))) for k in hs]; e2 = [rel(true, flat(numeric(p0, k))) for k in hs]
for k, p, q in zip(hs, e1, e2): print(f"h={k:.0e} one-sided {p:.1e} central {q:.1e}")

# 3. step size of the check
fig, ax = plt.subplots(figsize=(8.6, 5)); ax.loglog(hs, e1, "s--", color=ORANGE, label="one step forward"); ax.loglog(hs, e2, "o-", color=BLUE, label="a step to each side (central)")
ax.set(title="The step h must be small, but not too small", xlabel="step h", ylabel="relative difference (lower is better)"); ax.grid(alpha=.25)
ax.text(2e-13, 4e-7, "rounding errors\nspoil it", fontsize=12.5, color=INK, va="top"); ax.text(1.2e-1, 4e-7, "step too\nlong", fontsize=12.5, color=INK, ha="right", va="top"); ax.legend(frameon=False, loc="upper center"); save(fig, "topic-4-step.svg")

# 4. right and wrong backward pass
num = flat(numeric(p0, 1e-5)); bad = flat(grads(p0, True)); print("correct", rel(true, num), "bug", rel(bad, num), len(num))
fig, axs = plt.subplots(1, 2, figsize=(10, 4.9), sharex=True, sharey=True); m = 1.08 * max(abs(num).max(), abs(bad).max())
for ax, g, tt, col, mk in ((axs[0], true, "Correct code", BLUE, "o"), (axs[1], bad, "Slope of tanh forgotten", ORANGE, "s")):
    ax.plot([-m, m], [-m, m], color=GREY, lw=1); ax.scatter(num, g, color=col, marker=mk, s=34, alpha=.8); ax.set_title(tt); ax.set(xlabel="slope measured with small steps", xlim=(-m, m), ylim=(-m, m), aspect="equal"); ax.grid(alpha=.25)
axs[0].set_ylabel("slope from backpropagation"); fig.tight_layout(); save(fig, "topic-4-check.svg")
