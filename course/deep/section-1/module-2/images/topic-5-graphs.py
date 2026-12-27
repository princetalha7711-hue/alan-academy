"""Graphs for Module 2, Topic 5. The network and the training loop are the same as in the lesson (seed 0).
Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0) and Breast Cancer Wisconsin (Wolberg and others, UCI, CC BY 4.0), as shipped with scikit-learn."""
import numpy as np
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_digits, load_breast_cancer
from style import *

def init(nin, nh, nout, seed=0, scale=.1):
    r = np.random.default_rng(seed); return [r.normal(0, scale, (nin, nh)), np.zeros(nh), r.normal(0, scale, (nh, nout)), np.zeros(nout)]
def forward(p, X):
    Z = X @ p[0] + p[1]; H = np.maximum(0, Z); S = H @ p[2] + p[3]; E = np.exp(S - S.max(1, keepdims=True)); return E / E.sum(1, keepdims=True), Z, H
def loss(p, X, y): return -np.log(np.maximum(forward(p, X)[0][np.arange(len(y)), y], 1e-12)).mean()
def train(X, y, Xv, yv, hidden=32, lr=.5, epochs=30, batch=32, seed=0):
    k = max(y.max(), yv.max()) + 1; p = init(X.shape[1], hidden, k, seed); r = np.random.default_rng(seed); hist = []
    for _ in range(epochs):
        o = r.permutation(len(X))
        for s in range(0, len(X), batch):
            i = o[s:s + batch]; P, Z, H = forward(p, X[i]); D2 = (P - np.eye(k)[y[i]]) / len(i); D1 = (D2 @ p[2].T) * (Z > 0)
            p = [a - lr * g for a, g in zip(p, [X[i].T @ D1, D1.sum(0), H.T @ D2, D2.sum(0)])]
        hist.append((loss(p, X, y), loss(p, Xv, yv)))
    return p, np.array(hist)

# 1. the loop
fig, ax = plt.subplots(figsize=(8.4, 5.6)); T = [("1  Take a batch", .3, 3.4), ("2  Forward pass:\npredictions and loss", 4.5, 3.4), ("3  Backward pass:\nall slopes", 4.5, .9), ("4  Update:\nweight − rate × slope", .3, .9)]
for (t, a, b), c in zip(T, ("#F3F4F6", PALE, "#FCEBDD", "#E7F6EC")):
    ax.add_patch(FancyBboxPatch((a, b), 3.1, 1.2, boxstyle="round,pad=.08", fc=c, ec=INK, lw=1.3)); ax.text(a + 1.55, b + .6, t, ha="center", va="center", fontsize=13, color=INK)
ar = dict(arrowstyle="-|>", color=INK, lw=2)
for p, q in (((3.52, 4), (4.38, 4)), ((6.05, 3.28), (6.05, 2.22)), ((4.38, 1.5), (3.52, 1.5)), ((1.85, 2.22), (1.85, 3.28))): ax.annotate("", xy=q, xytext=p, arrowprops=ar)
ax.text(3.95, 2.75, "one step\nfor each batch", ha="center", va="center", fontsize=13, weight="bold", color=BLUE)
ax.text(3.95, .1, "All batches once = one epoch.  Then mix the examples and start again.", ha="center", fontsize=12.5, color=INK)
ax.set_title("The training loop"); ax.set(xlim=(0, 7.9), ylim=(-.1, 4.9)); ax.axis("off"); save(fig, "topic-5-loop.svg")

# data
d = load_digits(); X, y = d.data / 16, d.target; o = np.random.default_rng(0).permutation(len(X)); tr, va, te = o[:1200], o[1200:1500], o[1500:]

# 2. four shapes of loss curves
few = tr[:150]; r = np.random.default_rng(1); yn = y.copy(); bad = few[r.random(150) < .2]; yn[bad] = (yn[bad] + r.integers(1, 10, len(bad))) % 10; print("labels changed", len(bad))
runs = [("Good", *train(X[tr], y[tr], X[va], y[va])), ("Too slow (rate 0.001)", *train(X[tr], y[tr], X[va], y[va], lr=.001)), ("Stuck (rate 2)", *train(X[tr], y[tr], X[va], y[va], lr=2)),
        ("Overfitting", *train(X[few], yn[few], X[va], y[va], hidden=64, lr=.1, epochs=300))]
fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.6))
for ax, (t, p, h) in zip(axs.ravel(), runs):
    e = np.arange(1, len(h) + 1); ax.plot(e, h[:, 0], color=BLUE, lw=2.2, label="training"); ax.plot(e, h[:, 1], "--", color=ORANGE, lw=2.2, label="validation")
    ax.set_title(t); ax.set(xlabel="epoch", ylabel="loss", ylim=(0, 2.6)); ax.grid(alpha=.25); print(t, h[0], h[-1], "lowest validation", h[:, 1].min(), "at epoch", h[:, 1].argmin() + 1, "silent neurons", int(((X[tr] @ p[0] + p[1]) > 0).sum(0).__eq__(0).sum()))
axs[0, 0].legend(frameon=False); fig.tight_layout(); save(fig, "topic-5-curves.svg")

# 3. test digits that the trained network misreads
p = runs[0][1]; P = forward(p, X[te])[0]; g = P.argmax(1); w = np.where(g != y[te])[0]; print("test accuracy", (g == y[te]).mean(), "wrong", len(w), [(int(y[te][i]), int(g[i]), round(P[i].max(), 2)) for i in w])
w = w[np.argsort(-P[w].max(1))][:6]; fig, axs = plt.subplots(2, 3, figsize=(8.2, 6.2))
for ax, i in zip(axs.ravel(), w): ax.imshow(d.images[te][i], cmap="gray_r"); ax.set_title(f"true {y[te][i]}, read as {g[i]}\nprobability {P[i].max():.2f}", fontsize=13); ax.axis("off")
fig.tight_layout(h_pad=2.5); save(fig, "topic-5-mistakes.svg")

# 4. project: raw against standardised measurements
c = load_breast_cancer(); Xc, yc = c.data, 1 - c.target; o = np.random.default_rng(1).permutation(len(Xc)); a, b = o[:369], o[369:469]; N = (Xc - Xc[a].mean(0)) / Xc[a].std(0)
raw = train(Xc[a], yc[a], Xc[b], yc[b], hidden=16, lr=.1, epochs=40)[1]; std = train(N[a], yc[a], N[b], yc[b], hidden=16, lr=.1, epochs=40)[1]; print("raw", raw[-1], "std", std[-1])
fig, ax = plt.subplots(figsize=(8.4, 4.8)); e = np.arange(1, 41); ax.plot(e, raw[:, 1], "--", color=ORANGE, lw=2.4); ax.plot(e, std[:, 1], color=BLUE, lw=2.4); ax.text(40, raw[-1, 1] + .03, "raw measurements", ha="right", color=ORANGE, fontsize=13); ax.text(40, std[-1, 1] + .05, "standardised", ha="right", color=BLUE, fontsize=13)
ax.set(title="Same network, same rate, different scales", xlabel="epoch", ylabel="validation loss", ylim=(0, .8)); ax.grid(alpha=.25); save(fig, "topic-5-scaling.svg")
