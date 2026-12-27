"""Graphs for Module 3, Topic 3. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_digits
from style import *

def box(ax, x, y, t, s="", fc=PALE, ec=BLUE, w=2.6, h=.9, fs=15):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04", fc=fc, ec=ec, lw=1.8))
    ax.text(x, y + (.15 if s else 0), t, ha="center", va="center", fontsize=fs, weight="bold", color=INK)
    if s: ax.text(x, y - .22, s, ha="center", va="center", fontsize=13, color=INK)

def arrow(ax, a, b, c=INK, cs="arc3"): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=2, mutation_scale=17, connectionstyle=cs))

# 1. the five steps
fig, ax = plt.subplots(figsize=(9.4, 4.7)); P = [(1.6, 3.4), (5, 3.4), (8.4, 3.4), (6.9, 1), (3.1, 1)]
T = [("1. Predict", "scores = model(xb)"), ("2. Measure", "loss = loss_fn(…)"), ("3. Clear", "zero_grad()"), ("4. Backward", "loss.backward()"), ("5. Update", "optimiser.step()")]
for (x, y), (t, s), c in zip(P, T, (BLUE, BLUE, GREY, ORANGE, GREEN)): box(ax, x, y, t, s, fc="white", ec=c, w=2.7, h=1.1)
for a, b in (((3.05, 3.4), (3.55, 3.4)), ((6.45, 3.4), (6.95, 3.4)), ((8.1, 2.75), (7.4, 1.65)), ((5.45, 1), (4.55, 1)), ((2.6, 1.65), (1.9, 2.75))): arrow(ax, a, b)
ax.text(5, 2.2, "repeat for\nevery batch", ha="center", va="center", fontsize=13, color=GREY); ax.set(xlim=(0, 10), ylim=(.2, 4.2)); ax.axis("off"); save(fig, "topic-3-steps.svg")

# 2. a module is a tree
fig, ax = plt.subplots(figsize=(9.4, 4)); box(ax, 5, 3.4, "DigitNet", "your nn.Module", w=3)
for x, t, s, n in ((1.7, "hidden", "nn.Linear(64, 32)", "weight (32, 64): 2,048\nbias (32,): 32"), (5, "relu", "nn.ReLU()", "no parameters"), (8.3, "output", "nn.Linear(32, 10)", "weight (10, 32): 320\nbias (10,): 10")):
    box(ax, x, 1.75, t, s, fc="white", w=2.8); ax.text(x, 1.05, n, ha="center", va="top", fontsize=13.5, color=INK); arrow(ax, (5 + (x - 5) * .22, 2.88), (x + (5 - x) * .08, 2.28), GREY)
ax.text(5, -.1, "model.parameters() finds all 2,410 numbers", ha="center", color=BLUE, weight="bold"); ax.set(xlim=(0, 10), ylim=(-.3, 4)); ax.axis("off"); save(fig, "topic-3-tree.svg")

# 3. learning curves
d = load_digits(); X = torch.tensor(d.data, dtype=torch.float32) / 16; y = torch.tensor(d.target)
p = torch.randperm(1797, generator=torch.Generator().manual_seed(0)); tr, va = p[:1077], p[1077:1437]
def net(drop=0.): return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 10))
def train(m, epochs, lr=.1):
    opt = torch.optim.SGD(m.parameters(), lr=lr); f = nn.CrossEntropyLoss(); H = []
    for _ in range(epochs):
        m.train()
        for xb, yb in DataLoader(TensorDataset(X[tr], y[tr]), batch_size=32, shuffle=True):
            loss = f(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): H.append([f(m(X[i]), y[i]).item() for i in (tr, va)] + [100 * (m(X[va]).argmax(1) == y[va]).float().mean().item()])
    return list(zip(*H))
torch.manual_seed(0); a, b, c = train(net(), 40); fig, axs = plt.subplots(1, 2, figsize=(10, 4.2)); e = range(1, 41)
axs[0].plot(e, a, color=BLUE, lw=2.4, label="training"); axs[0].plot(e, b, "--", color=ORANGE, lw=2.4, label="validation"); axs[0].set(title="Loss", xlabel="epoch", ylabel="cross-entropy", ylim=(0, None)); axs[0].legend(frameon=False)
axs[1].plot(e, c, "--", color=ORANGE, lw=2.4); axs[1].set(title="Right answers, validation", xlabel="epoch", ylabel="%", ylim=(0, 102)); fig.tight_layout(); save(fig, "topic-3-curves.svg"); print(a[0], a[-1], b[0], b[-1], c[0], c[-1])

# 4. one digit, 200 predictions in each mode
torch.manual_seed(0); m = net(.5); train(m, 15)
def probs(x):
    with torch.no_grad(): return [torch.softmax(m(x), 0).max().item() for _ in range(200)]
m.eval(); u = [(torch.softmax(m(X[i]), 0).max() - .75).abs().item() for i in va]; x = X[va[u.index(min(u))]]
E_ = probs(x); m.train(); R = probs(x); fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True, sharex=True); bins = [i / 20 for i in range(21)]
for ax, v, t, k in ((axs[0], R, "model.train()", ORANGE), (axs[1], E_, "model.eval()", BLUE)): ax.hist(v, bins=bins, color=k, ec="white"); ax.set(title=t, xlabel="largest probability")
axs[0].set_ylabel("how many of 200 runs"); fig.tight_layout(); save(fig, "topic-3-modes.svg"); print(min(R), max(R), min(E_), max(E_))
