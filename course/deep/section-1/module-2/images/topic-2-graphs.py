"""Graphs for Topic 2. All curves and slopes are calculated from the formulas shown."""
import numpy as np
from matplotlib.patches import FancyBboxPatch
from style import *

# 1. from a line through two points to the tangent
x = np.linspace(-.6, 3.3, 200); fig, ax = plt.subplots(figsize=(8, 5.4)); ax.plot(x, x ** 2, color=INK, lw=2.8)
for h, c, ls, t in ((2, ORANGE, ":", "step 2: slope 4"), (1, GREEN, "--", "step 1: slope 3"), (0, BLUE, "-", "touching line: slope 2")):
    ax.plot(x, 1 + (2 + h) * (x - 1), color=c, ls=ls, lw=2.4, label=t)
    if h: ax.plot(1 + h, (1 + h) ** 2, "o", color=c, ms=9)
ax.plot(1, 1, "o", color=INK, ms=10); ax.text(1.12, .55, "x = 1"); ax.legend(frameon=False, loc="upper left")
ax.set(title="The slope of x² at x = 1", xlabel="x", ylabel="x²", ylim=(-1.2, 10.5)); save(fig, "topic-2-secant.svg")

# 2. the slope is a function too
x = np.linspace(-3, 3, 200); P = ((-2, ORANGE, "slope −4", (-1.75, 4.6)), (0, GREEN, "slope 0", (-.55, .6)), (1.5, BLUE, "slope 3", (.45, 3.6)))
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4)); a.plot(x, x ** 2, color=INK, lw=2.5); b.plot(x, 2 * x, color=INK, lw=2.5); b.axhline(0, color=GREY, lw=1)
for p, c, t, q in P:
    u = np.array([p - .75, p + .75]); a.plot(u, p * p + 2 * p * (u - p), color=c, lw=4); a.plot(p, p * p, "o", color=c, ms=9); a.text(*q, t, color=c, weight="bold"); b.plot(p, 2 * p, "o", color=c, ms=11)
a.set(title="The curve x²", xlabel="x", ylabel="value", ylim=(-1, 9)); b.set(title="Its slope, 2x", xlabel="x", ylabel="slope"); fig.tight_layout(); save(fig, "topic-2-slopes.svg")

# 3. mistake against step size (really calculated)
s = lambda z: 1 / (1 + np.exp(-z)); ex = s(1.) * (1 - s(1.)); h = 10. ** np.arange(-15, 0.01, .125); eps = 1e-17
fig, ax = plt.subplots(figsize=(8, 5)); ax.loglog(h, abs((s(1 + h) - s(1.)) / h - ex) + eps, color=ORANGE, ls="--", lw=2, label="one-sided"); ax.loglog(h, abs((s(1 + h) - s(1 - h)) / (2 * h) - ex) + eps, color=BLUE, lw=2.2, label="two-sided")
ax.text(3e-14, 2e-9, "rounding\nspoils it", color=INK); ax.text(1.5e-2, 1e-8, "the curve\nbends", color=INK)
ax.set(title="Mistake of a numerical slope (sigmoid at 1)", xlabel="step h", ylabel="size of the mistake", ylim=(1e-14, 10)); ax.legend(frameon=False, loc="upper center"); save(fig, "topic-2-stepsize.svg")

# 4. gradient arrows on a height map
g = np.linspace(-3.6, 3.6, 200); A, B = np.meshgrid(g, np.linspace(-2.4, 2.4, 200)); fig, ax = plt.subplots(figsize=(8.6, 5.8))
c = ax.contour(A, B, A ** 2 + 3 * B ** 2, levels=[.5, 2, 4, 7, 11, 16], colors=GREY, linewidths=1.3); ax.clabel(c, fmt="%g", fontsize=11)
for u, v in ((2, 1), (-1, 1), (-2, -.7), (.6, -1.1), (2.4, -.4)): ax.arrow(u, v, .3 * u, .9 * v, width=.03, head_width=.16, color=ORANGE, length_includes_head=True, zorder=3); ax.plot(u, v, "o", color=INK, ms=7, zorder=4)
ax.arrow(2, 1, -.6, -.9, width=.02, head_width=.16, color=BLUE, length_includes_head=True, zorder=3); ax.plot(0, 0, "*", color=GREEN, ms=17); ax.text(0, -.32, "lowest", ha="center", va="center", fontsize=11, color=GREEN, weight="bold")
ax.text(2.7, 1.95, "gradient:\nuphill", color=ORANGE, weight="bold", va="center"); ax.text(1.72, .2, "downhill", color=BLUE, weight="bold")
ax.set(title="The gradient of w₁² + 3w₂²", xlabel="w₁", ylabel="w₂", aspect="equal", xlim=(-3.6, 3.6), ylim=(-2.4, 2.4)); save(fig, "topic-2-gradient.svg")

# 5. chain rule
fig, ax = plt.subplots(figsize=(9.4, 3.8))
for i, (t, n) in enumerate((("x", "1"), ("u = 3x + 1", "4"), ("y = u²", "16"))):
    ax.add_patch(FancyBboxPatch((i * 4.1, 0), 1.9, 1.1, boxstyle="round,pad=.05", fc=PALE, ec=BLUE, lw=1.8)); ax.text(i * 4.1 + .95, .78, t, ha="center", va="center", fontsize=14); ax.text(i * 4.1 + .95, .3, n, ha="center", va="center", fontsize=17, weight="bold", color=BLUE)
for i, t in ((0, "slope 3"), (1, "slope 2u = 8")):
    ax.annotate("", (4.0 + i * 4.1, .55), (2.0 + i * 4.1, .55), arrowprops=dict(arrowstyle="-|>", lw=2, color=INK)); ax.text(3.0 + i * 4.1, .8, t, ha="center", color=ORANGE, weight="bold")
ax.annotate("", (9.15, -.55), (.95, -.55), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=ORANGE)); ax.text(5.05, -1.0, "slope of the whole chain: 8 × 3 = 24", ha="center", color=ORANGE, weight="bold", fontsize=15)
ax.set(title="Multiply the slopes along the chain", xlim=(-.2, 10.4), ylim=(-1.3, 1.8)); ax.axis("off"); save(fig, "topic-2-chain.svg")
