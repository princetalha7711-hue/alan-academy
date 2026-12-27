"""Graphs for Module 4, Topic 6. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import math, random, numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)
d = load_digits(); X = torch.tensor(d.data / 16, dtype=torch.float32); y = torch.tensor(d.target)
Xa, Xr, ya, yr = train_test_split(X, y, train_size=400, random_state=0, stratify=y)
Xv, Xt, yv, yt = train_test_split(Xr, yr, test_size=.5, random_state=0, stratify=yr)
BASE = dict(lr=.001, width=32, dropout=0., decay=.01, epochs=10)
def fit(c, seed=0):
    c = {**BASE, **c}; torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(64, c["width"]), nn.ReLU(), nn.Dropout(c["dropout"]), nn.Linear(c["width"], 10)); o = torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=c["decay"]); f = nn.CrossEntropyLoss()
    for _ in range(c["epochs"]):
        m.train()
        for i in torch.randperm(400).split(32): o.zero_grad(); f(m(Xa[i]), ya[i]).backward(); o.step()
    m.eval()
    with torch.no_grad(): return 100 * (m(Xv).argmax(1) == yv).float().mean().item(), 100 * (m(Xt).argmax(1) == yt).float().mean().item()
val = lambda c, s=0: fit(c, s)[0]

# 1. what matters: change one setting, keep the others at a good value
S = (("learning rate", "lr", (.0001, .0003, .001, .003, .01, .03, .1, .3, 1)), ("width of the hidden layer", "width", (4, 8, 16, 32, 64, 128)), ("dropout", "dropout", (0, .2, .4, .6, .8)), ("weight decay", "decay", (.0001, .001, .01, .1, 1)))
fig, axs = plt.subplots(2, 2, figsize=(9, 7), sharey=True)
for ax, (t, k, vs) in zip(axs.flat, S):
    r = np.array([[val({"lr": .01, k: v}, s) for s in range(3)] for v in vs]); m = r.mean(1); print(t, dict(zip(vs, m.round(1))))
    ax.plot(range(len(vs)), m, "-o", color=BLUE, lw=2.4); ax.fill_between(range(len(vs)), r.min(1), r.max(1), color=BLUE, alpha=.18); ax.set_xticks(range(len(vs)), [f"{v:g}" for v in vs], rotation=45 if len(vs) > 7 else 0, fontsize=11); ax.set(ylim=(0, 100), xlabel=t); ax.grid(axis="y", alpha=.3)
for a in axs[:, 0]: a.set_ylabel("validation accuracy (%)")
fig.suptitle("One setting changed at a time, three runs each", weight="bold"); fig.tight_layout(); save(fig, "topic-6-what-matters.svg")

# 2. grid against random, nine trials each
G = [(l, p) for l in (.0001, .01, 1) for p in (0, .3, .6)]; rng = random.Random(5); Rn = [(10 ** rng.uniform(-4, 0), rng.uniform(0, .6)) for _ in range(9)]
fig, axs = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
for ax, (t, P) in zip(axs, (("Grid: 3 learning rates tried", G), ("Random: 9 learning rates tried", Rn))):
    a = [val(dict(lr=l, dropout=p)) for l, p in P]; print(t, [round(v) for v in a]); b = int(np.argmax(a))
    ax.scatter([l for l, _ in P], [p for _, p in P], s=90, color=[ORANGE if i == b else BLUE for i in range(9)], zorder=3); ax.plot([l for l, _ in P], [-.09] * 9, "|", color=INK, ms=16, mew=2, clip_on=False)
    for (l, p), v in zip(P, a): ax.annotate(f"{v:.0f}%", (l, p), xytext=(0, 9) if P is G or l < .05 else (-9, -4) if l < .1 else (9, -4), textcoords="offset points", ha="center" if P is G or l < .05 else "right" if l < .1 else "left", fontsize=12, weight="bold" if v == a[b] else "normal")
    ax.set(xscale="log", xlim=(4e-5, 2.5), ylim=(-.13, .72), xlabel="learning rate", title=t); ax.minorticks_off()
axs[0].set_yticks((0, .2, .4, .6)); axs[0].set_ylabel("dropout"); fig.tight_layout(); save(fig, "topic-6-grid-random.svg")

# 3. best so far: random against a simple guided search
def draw(r): return dict(lr=10 ** r.uniform(-4, 0), width=r.choice((8, 16, 32, 64)), dropout=r.uniform(0, .6))
def near(c, r): return dict(lr=min(1, max(1e-4, c["lr"] * 10 ** r.gauss(0, .3))), width=r.choice((c["width"], min(64, 2 * c["width"]))), dropout=min(.6, max(0, c["dropout"] + r.gauss(0, .1))))
def search(guided, seed, n=20):
    r = random.Random(seed); H = []
    for i in range(n):
        c = near(max(H, key=lambda h: h[0])[1], r) if guided and i >= 6 else draw(r); H.append((val(c, 0), c))
    return np.maximum.accumulate([h[0] for h in H])
fig, ax = plt.subplots(figsize=(8.4, 4.9))
for n, g, c, ls, mk in (("random search", 0, ORANGE, "--", "s"), ("guided search (6 random trials first)", 1, BLUE, "-", "o")):
    m = np.mean([search(g, s) for s in range(20)], 0); print(n, m.round(1)); ax.plot(range(1, 21), m, ls, marker=mk, color=c, lw=2.4, label=n)
ax.set(xlabel="number of trials", ylabel="best validation accuracy so far (%)", ylim=(0, 100), xticks=(1, 5, 10, 15, 20)); ax.set_title("Mean of 20 searches"); ax.legend(loc="lower right", frameon=False); ax.grid(axis="y", alpha=.3); save(fig, "topic-6-guided.svg")

# 4. the spread of the same settings
fig, ax = plt.subplots(figsize=(8.6, 3.9)); C = (("start", dict()), ("start, 30 epochs", dict(epochs=30)), ("tuned rate", dict(lr=.01)), ("tuned rate, wider", dict(lr=.01, width=64)))
for i, (n, c) in enumerate(C):
    v = np.array([val(c, s) for s in range(20)]); print(n, v.mean().round(1), v.std(ddof=1).round(1), v.min().round(1), v.max().round(1)); ax.plot(v, [3 - i] * 20, "o", color=BLUE, alpha=.35, ms=9); ax.plot(v.mean(), 3 - i, "|", color=ORANGE, ms=30, mew=3.5)
ax.set_yticks(range(4), [n for n, _ in C][::-1]); ax.set(xlabel="validation accuracy (%)", ylim=(-.6, 3.6), xticks=(75, 80, 85, 90, 95)); ax.grid(axis="x", alpha=.3); ax.set_title("Twenty runs of each version, only the seed changes", pad=10); save(fig, "topic-6-spread.svg")
