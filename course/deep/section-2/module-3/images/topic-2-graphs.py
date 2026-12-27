"""Graphs for Module 3, Topic 2. Data shipped with scikit-learn: handwritten digits and breast cancer (both UCI, CC BY 4.0)."""
import torch, torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.datasets import load_digits, load_breast_cancer
from torch.utils.data import DataLoader, TensorDataset
from style import *

# 1. from dataset to model
fig, ax = plt.subplots(figsize=(10, 3.7)); C = [BLUE, ORANGE, GREEN]
def panel(x, w, t, s, c):
    ax.add_patch(FancyBboxPatch((x, 0), w, 3, boxstyle="round,pad=0.05", fc="white", ec=c, lw=2)); ax.text(x + w / 2, 3.28, t, ha="center", weight="bold", fontsize=15, color=INK); ax.text(x + w / 2, -.45, s, ha="center", va="top", fontsize=14, color=INK)
def cell(x, y, n, c): ax.add_patch(Rectangle((x, y), .62, .62, fc=c, alpha=.22, ec=c)); ax.text(x + .31, y + .31, n, ha="center", va="center", fontsize=15)
panel(0, 2.5, "Dataset", "gives one example\nfor one number", BLUE); panel(4, 2.5, "DataLoader", "mixes the order and\nmakes batches", ORANGE); panel(8, 2.5, "Training", "one batch in,\none step", GREEN)
for i in range(9): cell(.24 + (i % 3) * .7, 2.15 - (i // 3) * .8, i, BLUE)
o = torch.randperm(9, generator=torch.Generator().manual_seed(3)).tolist()
for i, n in enumerate(o): cell(4.24 + (i % 3) * .7, 2.15 - (i // 3) * .8, n, C[i // 3])
for i, n in enumerate(o[:3]): cell(8.24 + i * .7, 1.35, n, C[0])
for a, b in ((2.65, 3.85), (6.65, 7.85)): ax.annotate("", (b, 1.65), (a, 1.65), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, mutation_scale=18))
ax.set(xlim=(-.2, 10.7), ylim=(-1.5, 3.7)); ax.axis("off"); save(fig, "topic-2-loader.svg"); print("order", o)

# 2. digits sorted by label: with and without shuffling
d = load_digits(); X = torch.tensor(d.data, dtype=torch.float32) / 16; y = torch.tensor(d.target)
torch.manual_seed(0); p = torch.randperm(1797); tr, va = p[:1347], p[1347:]; tr = tr[torch.argsort(y[tr], stable=True)]
def digits(shuffle):
    torch.manual_seed(0); W = torch.zeros(64, 10, requires_grad=True); b = torch.zeros(10, requires_grad=True); out = []
    for _ in range(10):
        for xb, yb in DataLoader(TensorDataset(X[tr], y[tr]), batch_size=32, shuffle=shuffle):
            F.cross_entropy(xb @ W + b, yb).backward()
            with torch.no_grad():
                for q in (W, b): q -= .5 * q.grad; q.grad = None
        out.append(100 * ((X[va] @ W + b).argmax(1) == y[va]).float().mean().item())
    return out
A, B = digits(True), digits(False); fig, ax = plt.subplots(figsize=(8.6, 4.6)); e = range(1, 11)
ax.plot(e, A, "-o", color=BLUE, lw=2.2, label="shuffle=True"); ax.plot(e, B, "--s", color=ORANGE, lw=2.2, label="shuffle=False, sorted by digit")
ax.set(title="The same data in two orders", xlabel="epoch", ylabel="right on validation set (%)", ylim=(0, 103), xticks=list(e)); ax.legend(frameon=False, loc="lower right"); save(fig, "topic-2-shuffle.svg"); print(A, B)

# 3. breast cancer: raw against normalised inputs, three learning rates each
c = load_breast_cancer(); X = torch.tensor(c.data, dtype=torch.float32); y = torch.tensor(c.target, dtype=torch.float32)
p = torch.randperm(569, generator=torch.Generator().manual_seed(0)); tr, va = p[:342], p[342:456]; Z = (X - X[tr].mean(0)) / X[tr].std(0)
def cancer(X, lr):
    torch.manual_seed(0); w = torch.zeros(30, requires_grad=True); b = torch.zeros(1, requires_grad=True); f = lambda i: F.binary_cross_entropy_with_logits(X[i] @ w + b, y[i]); h = [f(va).item()]
    for _ in range(30):
        for i in tr[torch.randperm(len(tr))].split(32):
            f(i).backward()
            with torch.no_grad():
                for q in (w, b): q -= lr * q.grad; q.grad = None
        h.append(f(va).item())
    return h
fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
for ax, D, t, rates in ((axs[0], X, "Raw inputs", (1e-6, 1e-5, 1e-4)), (axs[1], Z, "Normalised inputs", (.01, .1, 1))):
    for r, k, s in zip(rates, (BLUE, GREEN, ORANGE), ("-", "--", ":")):
        h = cancer(D, r); ax.plot(h, s, color=k, lw=2.4, label=f"rate {r:.6f}".rstrip("0") if r < 1 else "rate 1"); print(t, r, h[-1], min(h), max(h))
    ax.set(title=t, xlabel="epoch", ylim=(.02, 300), yscale="log"); ax.legend(frameon=False, fontsize=12, loc="upper right")
axs[0].set_ylabel("validation loss (log scale)"); fig.tight_layout(); save(fig, "topic-2-normalise.svg")

# 4. three sets
fig, ax = plt.subplots(figsize=(9.4, 2.7)); x = 0
for n, t, s, k in ((342, "Training", "learns the weights", BLUE), (114, "Validation", "guides choices", ORANGE), (113, "Test", "used once,\nat the end", GREEN)):
    ax.add_patch(Rectangle((x, 0), n, 1, fc=k, alpha=.2, ec=k, lw=2)); ax.text(x + n / 2, .64, t, ha="center", va="center", weight="bold", fontsize=13); ax.text(x + n / 2, .3, f"{n} examples", ha="center", va="center", fontsize=11.5); ax.text(x + n / 2, -.12, s, ha="center", va="top", fontsize=11.5, color=INK); x += n
ax.set(xlim=(-5, 574), ylim=(-.75, 1.1)); ax.set_title("569 examples, split 60 : 20 : 20"); ax.axis("off"); save(fig, "topic-2-split.svg")
