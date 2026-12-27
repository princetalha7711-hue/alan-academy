"""Graphs for Module 4, Topic 4. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import torch
from torch import nn
from matplotlib.patches import Rectangle
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)
d = load_digits(); X = torch.tensor(d.data / 16, dtype=torch.float32); y = torch.tensor(d.target)
Xa, Xv, ya, yv = train_test_split(X, y, test_size=.3, random_state=0, stratify=y)

def make(norm=None, he=False, depth=6, width=32):
    L, size = [], 64
    for _ in range(depth):
        lin = nn.Linear(size, width, bias=norm is None)
        if he: nn.init.kaiming_normal_(lin.weight, nonlinearity="relu"); nn.init.zeros_(lin.bias)
        L += [lin] + ([norm(width)] if norm else []) + [nn.ReLU()]; size = width
    return nn.Sequential(*L, nn.Linear(size, 10))

def run(norm, he, lr, bs=64, epochs=10, seed=0):
    torch.manual_seed(seed); m = make(norm, he); o = torch.optim.SGD(m.parameters(), lr); f = nn.CrossEntropyLoss(); m.train()
    for _ in range(epochs):
        for i in torch.randperm(len(Xa)).split(bs):
            if len(i) < 2: continue
            o.zero_grad(); f(m(Xa[i]), ya[i]).backward(); o.step()
    m.eval()
    with torch.no_grad(): return 100 * (m(Xv).argmax(1) == yv).float().mean().item()

# 1. which numbers share a mean
vals = [[2, 20, 5], [4, 40, 1], [6, 60, 9], [8, 80, 3]]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.6))
for ax, t, sub, by in ((axs[0], "Batch normalisation", "one mean for each COLUMN", 1), (axs[1], "Layer normalisation", "one mean for each ROW", 0)):
    for i in range(4):
        for j in range(3):
            k = j if by else i; c = ("#BBD0F7", "#FAD3B0", "#BFE5D0", "#DADDE2")[k]
            ax.add_patch(Rectangle((j, 3 - i), 1, 1, fc=c, ec="white", lw=3)); ax.text(j + .5, 3.5 - i, vals[i][j], ha="center", va="center", fontsize=15)
        ax.text(-.12, 3.5 - i, f"example {i + 1}", ha="right", va="center", fontsize=12)
    for j in range(3): ax.text(j + .5, 4.1, f"feature {j + 1}", ha="center", fontsize=11.5)
    ax.text(1.5, -.45, sub, ha="center", weight="bold"); ax.set_title(t, pad=16); ax.set(xlim=(-1.35, 3.1), ylim=(-.7, 4.4)); ax.axis("off")
fig.tight_layout(); save(fig, "topic-4-axes.svg")

# 2. learning rate against accuracy, mean of three seeds
KINDS = (("no normalisation, default start", None, False, GREY, "s", ":"), ("no normalisation, He start", None, True, GREEN, "^", "--"), ("batch normalisation", nn.BatchNorm1d, False, BLUE, "o", "-"), ("layer normalisation", nn.LayerNorm, False, ORANGE, "D", "-"))
lrs = (.005, .02, .05, .1, .2, .5, 1)
fig, ax = plt.subplots(figsize=(8.6, 5.4))
for n, k, he, c, mk, ls in KINDS:
    a = [sum(run(k, he, lr, seed=s) for s in range(3)) / 3 for lr in lrs]; print(n, [round(v, 1) for v in a])
    ax.plot(lrs, a, ls, color=c, marker=mk, lw=2.4, ms=7, label=n)
ax.axhline(10, color=INK, lw=1, ls="-."); ax.text(.0052, 4, "guessing: 10%", fontsize=11)
ax.set(xscale="log", ylim=(0, 102), xlabel="learning rate (each step to the right is larger)", ylabel="validation accuracy (%)"); ax.set_xticks(lrs, [str(l) for l in lrs]); ax.minorticks_off()
ax.set_title("Six hidden layers, ten epochs, mean of three runs", pad=12); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False, fontsize=11.5); save(fig, "topic-4-learning-rate.svg")

# 3. batch size
bss = (2, 4, 8, 16, 64); fig, ax = plt.subplots(figsize=(8.2, 4.8))
for n, k, he, c, mk, ls in KINDS[2:]:
    r = [[run(k, he, .05, bs=b, epochs=5, seed=s) for s in range(3)] for b in bss]; a = [sum(v) / 3 for v in r]; print(n, [round(v, 1) for v in a])
    ax.plot(range(5), a, ls, color=c, marker=mk, lw=2.4, ms=8, label=n + " (mean)")
    for i, v in enumerate(r): ax.plot([i] * 3, v, "x", color=c, alpha=.7, ms=7)
ax.axhline(10, color=INK, lw=1, ls="-."); ax.text(4.1, 4, "guessing", fontsize=11, ha="right")
ax.set_xticks(range(5), bss); ax.set(ylim=(0, 102), xlabel="examples in each training batch", ylabel="validation accuracy (%)"); ax.set_title("Small batches break batch normalisation", pad=12)
ax.legend(loc="lower right", bbox_to_anchor=(1, .12), frameon=False); save(fig, "topic-4-batch-size.svg")
