"""Graphs for Topic 4. Data: made-up "moons" points, and handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import warnings; warnings.filterwarnings("ignore")
from math import erf
import numpy as np
from sklearn.datasets import load_digits, make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from style import *
sig = lambda z: 1 / (1 + np.exp(-z))

# 1. the same network without and with ReLU
X, y = make_moons(400, noise=.15, random_state=0); g = np.stack(np.meshgrid(np.linspace(-1.6, 2.6, 300), np.linspace(-1.1, 1.6, 300)), -1)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
for ax, a, t in zip(axs, ("identity", "relu"), ("No activation function", "ReLU")):
    n = MLPClassifier((16, 16), activation=a, max_iter=2000, learning_rate_init=.01, random_state=0).fit(X[:200], y[:200]); s = 100 * n.score(X[200:], y[200:]); print(a, s)
    ax.contourf(g[..., 0], g[..., 1], n.predict(g.reshape(-1, 2)).reshape(300, 300), levels=[-.5, .5, 1.5], colors=["#FBE3D2", "#D9E5FB"])
    for k, c, m in ((0, ORANGE, "^"), (1, BLUE, "o")): ax.scatter(*X[200:][y[200:] == k].T, s=22, c=c, marker=m, lw=0)
    ax.set(title=f"{t}: {s:.1f}% right", xlabel="Input 1"); ax.title.set_fontsize(14)
axs[0].set_ylabel("Input 2"); fig.tight_layout(); save(fig, "topic-4-bend.svg")

# 2. sigmoid and tanh
z = np.linspace(-6, 6, 400); fig, ax = plt.subplots(figsize=(8, 4.4))
ax.axvspan(-6, -3, color=GREY, alpha=.13, lw=0); ax.axvspan(3, 6, color=GREY, alpha=.13, lw=0); ax.axhline(0, color=GREY, lw=.8)
ax.plot(z, sig(z), color=BLUE, lw=2.8, label="sigmoid"); ax.plot(z, np.tanh(z), color=ORANGE, lw=2.8, ls="--", label="tanh")
for x in (-4.5, 4.5): ax.text(x, -.42 if x > 0 else .42, "nearly flat", ha="center")
ax.set(title="Sigmoid and tanh squeeze any number", xlabel="z", ylabel="Output a", xlim=(-6, 6), ylim=(-1.1, 1.1)); ax.grid(alpha=.25); ax.legend(frameon=False, loc="upper left"); save(fig, "topic-4-squash.svg")

# 3. the ReLU family
z = np.linspace(-4, 3, 400); fig, ax = plt.subplots(figsize=(8, 4.8)); ax.axhline(0, color=GREY, lw=.8)
for v, c, s, l in ((np.maximum(0, z), BLUE, "-", "ReLU"), (np.where(z > 0, z, .1 * z), ORANGE, "--", "leaky ReLU (slope 0.1)"), (z * np.array([(1 + erf(q / 2 ** .5)) / 2 for q in z]), GREEN, "-.", "GELU"), (z * sig(z), INK, ":", "SiLU")): ax.plot(z, v, color=c, ls=s, lw=2.6, label=l)
ax.set(title="ReLU and its variants", xlabel="z", ylabel="Output a", xlim=(-4, 3), ylim=(-.6, 3)); ax.grid(alpha=.25); ax.legend(frameon=False, loc="upper left"); save(fig, "topic-4-relu.svg")

# 4. softmax and temperature
fig, axs = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True); s = np.array([2., 1., 0.])
for ax, T in zip(axs, (.5, 1, 5)):
    p = np.exp(s / T); p = 100 * p / p.sum(); b = ax.bar(["cat", "dog", "bird"], p, color=[BLUE, ORANGE, GREEN]); ax.bar_label(b, [f"{v:.0f}%" for v in p], weight="bold"); ax.set(title=f"T = {T}", ylim=(0, 100)); print(T, p.round(1))
axs[0].set_ylabel("Probability (%)"); fig.suptitle("Softmax of the scores 2, 1 and 0", weight="bold", fontsize=15); fig.tight_layout(); save(fig, "topic-4-softmax.svg")

# 5. depth and activation on real digits, average of 3 starts
X, y = load_digits(return_X_y=True); A, B, a, b = train_test_split(X / 16, y, test_size=.3, random_state=0, stratify=y)
fig, ax = plt.subplots(figsize=(8, 4.6)); D = range(1, 7)
for f, l, c, m, s in (("relu", "ReLU", BLUE, "o", "-"), ("tanh", "tanh", ORANGE, "s", "--"), ("logistic", "sigmoid", GREEN, "^", "-")):
    r = [100 * np.mean([MLPClassifier((32,) * d, activation=f, max_iter=60, tol=0, n_iter_no_change=99, learning_rate_init=.002, random_state=k).fit(A, a).score(B, b) for k in range(3)]) for d in D]
    ax.plot(D, r, color=c, marker=m, ls=s, lw=2.5, ms=7, label=l); print(l, np.round(r, 1))
    if f == "logistic":
        for i in (0, 5): ax.annotate(f"{r[i]:.0f}%", (i + 1, r[i]), xytext=(4 if i == 0 else -4, -22), textcoords="offset points", ha="center", weight="bold")
ax.set(title="Digits: sigmoid fails in deep stacks", xlabel="Hidden layers of 32 neurons", ylabel="Correct on new digits (%)", ylim=(0, 105)); ax.grid(alpha=.25); ax.legend(frameon=False, loc="lower left"); save(fig, "topic-4-depth.svg")
