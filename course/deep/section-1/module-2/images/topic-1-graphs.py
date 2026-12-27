"""Graphs for Topic 1. The points are made up for teaching. All curves are calculated from the formulas."""
import numpy as np
from matplotlib.patches import Rectangle
from style import *

# 1. squared errors as squares
x = np.array([1, 2.2, 3.6, 5, 6.4, 8.2]); y = np.array([2.3, 2.4, 4.0, 6.6, 4.7, 5.9]); p = 1.4 + .55 * x
fig, ax = plt.subplots(figsize=(8, 5.6)); ax.plot([0, 9.6], [1.4, 1.4 + .55 * 9.6], color=BLUE, lw=2.5)
for a, b, c in zip(x, y, p):
    s = abs(b - c); big = s > 1.5
    ax.add_patch(Rectangle((a - s, min(b, c)), s, s, fc=ORANGE if big else BLUE, alpha=.3, ec=INK)); ax.plot([a, a], [b, c], color=INK, lw=2)
ax.plot(x, y, "o", color=INK, ms=8)
ax.text(5.2, 6.75, "one large error,\none very large square", fontsize=13, color=ORANGE)
ax.text(7.1, 4.75, "the model's line", color=BLUE, rotation=0, va="top")
ax.set(title="Squared error, drawn as squares", xlabel="input x (made-up data)", ylabel="true value y", xlim=(0, 9.8), ylim=(0, 7.6), aspect="equal"); save(fig, "topic-1-squares.svg")

# 2. MSE goes to the mean, MAE to the median
t = np.array([2, 3, 4, 5, 26.]); g = np.linspace(0, 14, 300); fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, f, c, m, n in ((axs[0], lambda e: e ** 2, BLUE, t.mean(), "mean"), (axs[1], abs, ORANGE, np.median(t), "median")):
    L = f(g[:, None] - t).mean(1); v = f(m - t).mean(); ax.plot(g, L, color=c, lw=2.5); ax.plot(m, v, "o", color=INK, ms=9)
    ax.annotate(f"lowest at {m:.0f}, the {n}", (m, v), (7, L.max() * .97), ha="center", arrowprops=dict(arrowstyle="->", color=INK)); ax.set(xlabel="the single guess (minutes)", ylim=(0, L.max() * 1.08), xticks=range(0, 15, 2))
axs[0].set(title="Mean squared error", ylabel="MSE"); axs[1].set(title="Mean absolute error", ylabel="MAE"); fig.tight_layout(); save(fig, "topic-1-mean-median.svg")

# 3. cross-entropy
q = np.linspace(.005, 1, 500); fig, ax = plt.subplots(figsize=(8, 4.8)); ax.plot(q, -np.log(q), color=BLUE, lw=2.8)
for a in (.01, .1, .5, .9): ax.plot(a, -np.log(a), "o", color=ORANGE, ms=9); ax.text(a + .025, -np.log(a) + .12, f"p = {a}: loss {-np.log(a):.2f}", ha="right" if a == .9 else "left") if a != .9 else ax.text(.86, .42, "p = 0.9: loss 0.11", ha="center")
ax.text(.2, 3.6, "sure, and wrong", color=ORANGE, weight="bold"); ax.text(1.0, 1.35, "sure, and right", ha="right", color=GREEN, weight="bold")
ax.set(title="Cross-entropy for one example", xlabel="probability given to the right class, p", ylabel="loss, −ln(p)", xlim=(0, 1.02), ylim=(0, 5.4)); save(fig, "topic-1-crossentropy.svg")

# 4. flat squared error, steep cross-entropy
z = np.linspace(-8, 6, 400); s = 1 / (1 + np.exp(-z)); fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(z, -np.log(s), color=BLUE, lw=2.8); ax.plot(z, (s - 1) ** 2, color=ORANGE, lw=2.8, ls="--")
ax.text(-5.2, 5.9, "cross-entropy: still steep", color=BLUE); ax.text(-7.9, 1.25, "squared error: flat", color=ORANGE)
ax.annotate("very wrong", (-8, -.0), (-6.6, 2.4), color=INK, ha="center", arrowprops=None); ax.text(4.6, .55, "right", ha="center", color=INK)
ax.set(title="Loss of a sigmoid output when the true answer is 1", xlabel="raw score before the sigmoid", ylabel="loss", ylim=(0, 8.2)); save(fig, "topic-1-flat.svg")
