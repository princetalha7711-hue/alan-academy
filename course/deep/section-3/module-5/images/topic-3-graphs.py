"""Graphs for Topic 3. Training runs: made here on the digits of Alpaydin and Kaynak (UCI, CC BY 4.0), as shipped with scikit-learn.
The last graph draws numbers published in table 10 of Liu and others, 2022 (arXiv 2201.03545)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_digits
from style import *
torch.set_num_threads(1)

# 1. three blocks
fig, axs = plt.subplots(1, 3, figsize=(10.5, 5.6))
B = [("Plain block", ["3 × 3 conv, C", "3 × 3 conv, C"], None), ("Residual block", ["3 × 3 conv, C", "3 × 3 conv, C"], "x\nunchanged"), ("Bottleneck block", ["1 × 1 conv, C/4", "3 × 3 conv, C/4", "1 × 1 conv, C"], "x\nunchanged")]
for ax, (t, L, sk) in zip(axs, B):
    ys = np.linspace(3.7, 1.3, len(L)) if len(L) == 3 else [3.3, 1.8]
    ax.text(0, 5.05, "x", ha="center", fontsize=15, weight="bold"); prev = 4.95
    for y, l in zip(ys, L):
        ax.annotate("", (0, y + .32), (0, prev), arrowprops=dict(arrowstyle="->", lw=1.8, color=INK)); ax.add_patch(FancyBboxPatch((-1.15, y - .28), 2.3, .56, boxstyle="round,pad=0.04", fc=PALE, ec=BLUE, lw=1.5)); ax.text(0, y, l, ha="center", va="center", fontsize=12); prev = y - .32
    ax.annotate("", (0, .52 if sk else -.05), (0, prev), arrowprops=dict(arrowstyle="->", lw=1.8, color=INK))
    if sk:
        ax.text(0, .3, "+", ha="center", va="center", fontsize=17, weight="bold", color=ORANGE, bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=ORANGE, lw=2))
        ax.plot([0, 1.75, 1.75], [4.55, 4.55, .3], color=ORANGE, lw=2.6); ax.annotate("", (.25, .3), (1.77, .3), arrowprops=dict(arrowstyle="->", lw=2.6, color=ORANGE)); ax.text(1.88, 2.5, sk, color=ORANGE, va="center", fontsize=11.5)
        ax.annotate("", (0, -.5), (0, .05), arrowprops=dict(arrowstyle="->", lw=1.8, color=INK))
    ax.text(0, -.95 if sk else -.5, "F(x) + x" if sk else "F(x)", ha="center", fontsize=13.5, weight="bold"); ax.set_title(t); ax.set(xlim=(-1.4, 3), ylim=(-1.1, 5.4)); ax.axis("off")
fig.tight_layout(); save(fig, "topic-3-blocks.svg")

# 2. depth against training error, plain and residual, 3 seeds
d = load_digits(); X = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16; y = torch.tensor(d.target); a, b, c, e = X[:1200], y[:1200], X[1200:], y[1200:]
class Block(nn.Module):
    def __init__(s, c, skip):
        super().__init__(); s.skip = skip
        s.f = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))
    def forward(s, x): return torch.relu(s.f(x) + x if s.skip else s.f(x))
def make(n, skip, w=16): return nn.Sequential(nn.Conv2d(1, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(), *[Block(w, skip) for _ in range(n)], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(w, 10))
def err(n, A, B):
    n.eval()
    with torch.no_grad(): return 100 * (n(A).argmax(1) != B).float().mean().item()
def run(n, skip, seed):
    torch.manual_seed(seed); m = make(n, skip); opt = torch.optim.SGD(m.parameters(), lr=.01, momentum=.9)
    for _ in range(6):
        m.train()
        for i in torch.randperm(1200).split(64): opt.zero_grad(); F.cross_entropy(m(a[i]), b[i]).backward(); opt.step()
    return err(m, a, b), err(m, c, e)
N = [3, 6, 12, 18]; depth = [2 * n + 2 for n in N]; fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.7), sharey=True)
R = {s: np.array([[run(n, s, k) for k in range(3)] for n in N]) for s in (False, True)}
for j, (ax, t) in enumerate(zip(axs, ("Error on the training digits", "Error on the test digits"))):
    for s, l, col, m in ((False, "plain", ORANGE, "s--"), (True, "with skip connections", BLUE, "o-")):
        r = R[s][:, :, j]; print(t, l, r.mean(1).round(1), r.std(1).round(1)); ax.errorbar(depth, r.mean(1), r.std(1), fmt=m, color=col, lw=2.4, capsize=4, ms=8, label=l)
    ax.set(title=t, xlabel="number of weight layers", xticks=depth, ylim=(0, 100))
axs[0].set_ylabel("error (%)"); axs[0].legend(frameon=False, loc="upper left"); fig.tight_layout(); save(fig, "topic-3-depth.svg")

# 3. gradient size by block at the start of training
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for s, l, col, m in ((False, "plain", ORANGE, "s--"), (True, "with skip connections", BLUE, "o-")):
    G = []
    for k in range(3):
        torch.manual_seed(k); n = make(24, s); F.cross_entropy(n(a[:128]), b[:128]).backward(); G.append([q.f[0].weight.grad.norm().item() for q in n if isinstance(q, Block)])
    g = np.exp(np.log(G).mean(0)); print(l, g[[0, 12, 23]]); ax.semilogy(range(1, 25), g, m, color=col, lw=2, ms=6, label=l)
ax.set(title="Gradient size before training, 50 layers", xlabel="block (1 = nearest to the picture)", ylabel="size of the gradient (log scale)"); ax.legend(frameon=False); save(fig, "topic-3-gradient.svg")

# 4. published steps from ResNet-50 to ConvNeXt-T
S = [("ResNet-50, old training", 76.13), ("new training recipe", 78.82), ("blocks per stage 3, 3, 9, 3", 79.36), ("4 × 4 patches at the start", 79.51), ("depthwise convolution", 78.28), ("more channels", 80.50), ("inverted bottleneck", 80.64), ("depthwise layer first", 79.92), ("7 × 7 kernels", 80.57), ("GELU for ReLU", 80.62), ("fewer activations", 81.27), ("fewer normalisations", 81.41), ("layer for batch norm", 81.47), ("separate shrinking layers", 81.97)]
fig, ax = plt.subplots(figsize=(9, 6.6)); v = [x for _, x in S]; Y = range(len(S))
ax.scatter(v, Y, s=80, color=[GREY, ORANGE] + [BLUE] * 12, zorder=3)
for i, x in enumerate(v): ax.text(x + .15, i, f"{x:.1f}", va="center", fontsize=11.5)
ax.set(title="From ResNet-50 to ConvNeXt-T, step by step", xlabel="ImageNet top-1 accuracy (%), axis starts at 75", yticks=list(Y), yticklabels=[t for t, _ in S], xlim=(75, 83)); ax.invert_yaxis(); ax.grid(axis="x", alpha=.3)
save(fig, "topic-3-modern.svg")
