"""Graphs for Topic 1. Photo: china.jpg by danielbuechele, CC BY 2.0, as shipped with scikit-learn (cropped, turned grey, filtered)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from matplotlib.patches import Rectangle
from sklearn.datasets import load_sample_image
from style import *
torch.manual_seed(0); torch.set_num_threads(1)

def grid(ax, x, y, vals, c=PALE, s=.8, fs=14, ec=BLUE):
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((x + j * s, y - i * s), s, s, fc=c, ec=ec, lw=1.2)); ax.text(x + (j + .5) * s, y - i * s + s / 2, v, ha="center", va="center", fontsize=fs, color=INK)

# 1. one step of the sliding window
X = np.array([[1, 2, 0, 1], [3, 1, 2, 0], [0, 1, 3, 1], [2, 0, 1, 2]]); K = np.array([[1, 0, -1]] * 3)
Y = np.array([[(X[i:i+3, j:j+3] * K).sum() for j in range(2)] for i in range(2)]); print(Y)
fig, ax = plt.subplots(figsize=(9, 4))
grid(ax, 0, 1.2, X, c="white", ec=GREY); grid(ax, 0, 1.2, X[:3, :3], c="#C9D8F7"); grid(ax, 4.3, .8, K, c="#FBE3D0", ec=ORANGE); grid(ax, 7.8, .4, Y, c="#F3F4F6", ec=GREY)
ax.add_patch(Rectangle((7.8, .4), .8, .8, fill=False, ec=INK, lw=3))
ax.text(3.75, .3, "∗", ha="center", fontsize=22); ax.text(7.25, .3, "=", ha="center", fontsize=22)
for x, t in ((1.6, "input 4 × 4"), (5.5, "kernel 3 × 3"), (8.6, "output 2 × 2")): ax.text(x, -1.75, t, ha="center", color=INK)
ax.text(4.7, 2.55, "left column 1+3+0 = 4,  right column 0+2+3 = 5,  output 4 − 5 = −1", ha="center", weight="bold", fontsize=12.5, color=INK)
ax.set(xlim=(-.2, 9.8), ylim=(-2, 3), aspect="equal"); ax.axis("off"); save(fig, "topic-1-slide.svg")

# 2. edges in a photo
g = torch.tensor(load_sample_image("china.jpg").mean(axis=2) / 255, dtype=torch.float32)[60:380, 130:450]
k = torch.tensor(K, dtype=torch.float32); f = lambda k: F.conv2d(g[None, None], k[None, None])[0, 0].abs().numpy()
fig, axs = plt.subplots(1, 3, figsize=(11, 4))
for ax, (t, p, c) in zip(axs, (("Photo", g.numpy(), "gray"), ("Vertical edges", f(k), "gray_r"), ("Horizontal edges", f(k.T), "gray_r"))):
    ax.imshow(p, cmap=c, vmin=0, vmax=1 if c == "gray" else 1.2, interpolation="none"); ax.set_title(t); ax.axis("off")
fig.tight_layout(); save(fig, "topic-1-edges.svg")

# 3. padding and stride in one dimension
fig, axs = plt.subplots(3, 1, figsize=(9, 7.4))
for ax, (p, s, t) in zip(axs, ((0, 1, "padding 0, stride 1: 5 outputs"), (1, 1, "padding 1, stride 1: 7 outputs"), (1, 2, "padding 1, stride 2: 4 outputs"))):
    n = 7
    for i in range(-p, n + p): real = 0 <= i < n; ax.add_patch(Rectangle((i, 0), .92, .7, fc=PALE if real else "white", ec=BLUE if real else GREY, ls="-" if real else "--", lw=1.4)); ax.text(i + .46, .35, i + 1 if real else 0, ha="center", va="center", color=INK if real else GREY)
    o = (n + 2 * p - 3) // s + 1; assert o == nn.Conv1d(1, 1, 3, s, p)(torch.zeros(1, 1, n)).shape[-1]
    for j in range(o):
        c = -p + j * s + 1.46; first = j < 2; col = (ORANGE, GREEN)[j] if first else GREY
        ax.add_patch(Rectangle((c - .46, 1.75), .92, .7, fc="#F3F4F6", ec=col, lw=2.4 if first else 1.2)); ax.text(c, 2.1, f"y{j+1}", ha="center", va="center", color=INK)
        if first:
            for e in (-1.46, 1.46): ax.plot([c, c + e], [1.72, .74], color=col, lw=2, ls="-" if j == 0 else "--")
    ax.set_title(t, fontsize=14); ax.text(-1.5, 2.1, "output", ha="right", va="center"); ax.text(-1.5, .35, "input", ha="right", va="center")
    ax.set(xlim=(-3, 8.2), ylim=(-.1, 2.6)); ax.axis("off")
fig.tight_layout(); save(fig, "topic-1-padstride.svg")

# 4. receptive field: formula, and measured influence
def field(strides):
    r = step = 1; out = [1]
    for s in strides: r += 2 * step; step *= s; out.append(r)
    return out
a, b = field([1] * 8), field([1, 2] * 4); print(a, b)
G = np.zeros((25, 25))
for _ in range(200):
    net = nn.Sequential(*[m for i in range(8) for m in (nn.Conv2d(1 if i == 0 else 16, 16, 3, padding=1), nn.ReLU())])
    for m in net:
        if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight); nn.init.zeros_(m.bias)
    x = torch.randn(1, 1, 25, 25, requires_grad=True); net(x)[0, :, 12, 12].sum().backward(); G += x.grad[0, 0].abs().numpy() / (x.grad.abs().sum().item() + 1e-9)
print("outside 17x17:", G.sum() - G[4:21, 4:21].sum(), "share in middle 9x9:", G[8:17, 8:17].sum() / G.sum())
fig, (l, r) = plt.subplots(1, 2, figsize=(11, 4.6)); l.plot(range(9), b, "s--", color=ORANGE, lw=2.4); l.plot(range(9), a, "o-", color=BLUE, lw=2.4)
l.text(6.1, 47, "stride 2 in\nevery second\nlayer", color=ORANGE, ha="right"); l.text(8, 20, "stride 1", color=BLUE, ha="right")
l.set(title="Theoretical field", xlabel="number of 3 × 3 layers", ylabel="receptive field (pixels)", ylim=(0, 65))
h = r.imshow(G / G.max(), cmap="Blues"); r.add_patch(Rectangle((3.5, 3.5), 17, 17, fill=False, ec=ORANGE, lw=2.4)); r.text(12, 2.4, "theoretical field: 17 × 17", ha="center", color=ORANGE)
r.set(title="Measured influence", xlabel="input column", ylabel="input row"); fig.colorbar(h, ax=r, label="share of the strongest pixel", shrink=.85)
fig.tight_layout(); save(fig, "topic-1-receptive.svg")
