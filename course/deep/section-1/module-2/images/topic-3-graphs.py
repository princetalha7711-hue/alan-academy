"""Graphs for Topic 3. Every path is a real run of gradient descent. Data: diabetes dataset (Efron and others, 2004), as shipped with scikit-learn."""
import numpy as np
from sklearn.datasets import load_diabetes
from style import *

def descend(grad, w, lr, steps):
    p = [np.asarray(w, float)]
    for _ in range(steps): p.append(p[-1] - lr * grad(p[-1]))
    return np.array(p)

# 1. steps that shrink by themselves
p = descend(lambda w: 2 * (w - 3), 0., .1, 14); g = np.linspace(-.4, 6.4, 200); fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(g, (g - 3) ** 2, color=GREY, lw=2.5); ax.plot(p, (p - 3) ** 2, "o-", color=BLUE, ms=8, lw=1.4); ax.plot(3, 0, "*", color=GREEN, ms=18)
ax.annotate("start: steep,\nlong step", (0, 9), (.7, 9.4), va="center"); ax.annotate("nearly level,\nshort steps", (2.55, .3), (2.1, 3.4), arrowprops=dict(arrowstyle="->", color=INK)); ax.text(3, -1.25, "lowest point", ha="center", color=GREEN, weight="bold")
ax.set(title="Gradient descent on (w − 3)², learning rate 0.1", xlabel="weight w", ylabel="loss", ylim=(-1.7, 11.5)); save(fig, "topic-3-steps.svg")

# 2. learning rates on real data
d = load_diabetes(scaled=False); x = d.data[:, 2]; x = (x - x.mean()) / x.std(); y = d.target
def fit(lr, epochs, batch=442, seed=0):
    r = np.random.default_rng(seed); w = b = 0.; P = [(w, b)]; H = [((w * x + b - y) ** 2).mean()]
    for _ in range(epochs):
        o = r.permutation(442)
        for i in range(0, 442, batch):
            k = o[i:i + batch]; e = w * x[k] + b - y[k]; w, b = w - lr * 2 * (e * x[k]).mean(), b - lr * 2 * e.mean(); P.append((w, b))
        H.append(((w * x + b - y) ** 2).mean())
    return np.array(P), np.array(H)
fig, ax = plt.subplots(figsize=(8.4, 5))
for lr, c, ls, t, q in ((.001, GREY, ":", "0.001: too small", (12.3, 31500)), (.01, GREEN, "-.", "0.01: slow", (13, 13800)), (.1, BLUE, "-", "0.1: good", (12, 4500)), (1.05, ORANGE, "--", "1.05: too large", (8, 82000))):
    H = fit(lr, 20)[1]; ax.semilogy(H, color=c, ls=ls, lw=2.8); ax.text(*q, t, color=c, weight="bold"); print(lr, H[-1])
ax.set(title="One setting, four outcomes (442 patients)", xlabel="epoch", ylabel="mean squared error (log scale)", ylim=(3000, 300000), xticks=range(0, 21, 4)); save(fig, "topic-3-rates.svg")

# 3. batch sizes
W, B = np.meshgrid(np.linspace(-10, 75, 120), np.linspace(-10, 195, 120)); bw, bb = np.polyfit(x, y, 1); Z = (W - bw) ** 2 + (B - bb) ** 2
fig, axs = plt.subplots(1, 3, figsize=(9.6, 4.8), sharey=True)
for ax, n, t in zip(axs, (442, 64, 1), ("Full batch\n10 updates", "Batches of 64\n70 updates", "Single examples\n4,420 updates")):
    P, H = fit(.03, 10, n); ax.contour(W, B, Z, levels=[100, 900, 3000, 7000, 14000, 24000], colors="#B8BEC9", linewidths=1); ax.plot(*P.T, "-", marker="o" if n > 1 else None, color=BLUE, ms=4, lw=1.4 if n > 1 else .5)
    ax.plot(0, 0, "s", color=INK, ms=8); ax.plot(bw, bb, "*", color=ORANGE, ms=17, zorder=5); ax.set_title(t, fontsize=13); ax.set_xlabel("w"); print(n, H[-1])
axs[0].set_ylabel("b"); axs[0].text(6, -5, "start", va="center"); axs[0].text(bw, bb + 14, "best line", ha="center", color=ORANGE, weight="bold"); fig.suptitle("10 epochs, learning rate 0.03", weight="bold"); fig.tight_layout(); save(fig, "topic-3-batches.svg")

# 4. narrow and round valley
A, C = np.meshgrid(np.linspace(-9.5, 9.5, 200), np.linspace(-4, 4, 200)); fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.4), sharey=True)
for ax, k, lr, t in ((axs[0], 20, .046, "Uneven scales: 25 steps"), (axs[1], 1, .3, "Similar scales: 6 steps")):
    p = descend(lambda v: np.array([2 * v[0], 2 * k * v[1]]), (-8., 3.), lr, 25 if k > 1 else 6)
    ax.contour(A, C, A ** 2 + k * C ** 2, levels=np.array([.05, .2, .45, .8, 1.3]) * (64 + 9 * k), colors="#B8BEC9", linewidths=1.2); ax.plot(*p.T, "o-", color=ORANGE if k > 1 else BLUE, ms=5, lw=1.5); ax.plot(0, 0, "*", color=GREEN, ms=17, zorder=5); ax.set(title=t, xlabel="first weight", aspect="equal", ylim=(-4, 4)); print(p[-1])
axs[0].set_ylabel("second weight"); fig.tight_layout(); save(fig, "topic-3-valley.svg")

# 5. two valleys
f = lambda w: .1 * w ** 4 - w ** 2 + .5 * w + 4; g = np.linspace(-3.4, 3.2, 300); fig, ax = plt.subplots(figsize=(8, 4.8)); ax.plot(g, f(g), color=GREY, lw=2.5)
for s, c, m in ((-.5, BLUE, "o"), (1., ORANGE, "s")):
    p = descend(lambda w: .4 * w ** 3 - 2 * w + .5, s, .1, 40); ax.plot(p, f(p), m + "-", color=c, ms=7, lw=1); ax.plot(p[0], f(p[0]), m, color=c, ms=13, mfc="white", mew=2.5); print(p[-1], f(p[-1]))
ax.text(-2.35, -.75, "global minimum", ha="center", color=BLUE, weight="bold"); ax.text(2.1, 1.55, "local minimum", ha="center", color=ORANGE, weight="bold"); ax.text(-.5, 4.0, "start 1", ha="center", color=BLUE); ax.text(1.05, 4.0, "start 2", ha="center", color=ORANGE)
ax.set(title="Where you start decides where you end", xlabel="weight w", ylabel="loss", ylim=(-1.2, 6)); save(fig, "topic-3-minima.svg")
