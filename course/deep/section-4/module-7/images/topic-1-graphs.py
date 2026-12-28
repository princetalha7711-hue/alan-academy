"""Graphs for Topic 1. Random vectors and a small network trained here; no outside data."""
import math, torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from style import *
torch.set_num_threads(1)

# 1. one query worked through
fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axis("off"); ax.set(xlim=(0, 10.4), ylim=(-.2, 5))
def box(x, y, t, w=1.35, c=PALE, ec=BLUE, h=.62):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=.03", fc=c, ec=ec, lw=1.3)); ax.text(x, y, t, ha="center", va="center", fontsize=13, color=INK)
def arr(x1, x2, y, y2=None): ax.annotate("", (x2, y if y2 is None else y2), (x1, y), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.4))
cols = [.95, 3, 4.65, 6.3, 8]
for x, t in zip(cols, ("keys", "score q·k", "divide by 2", "weight", "values")): ax.text(x, 3.9, t, ha="center", weight="bold")
box(1.2, 4.65, "query  2 0 2 0", 2.0, "#FFF4DC", ORANGE)
for y, row in zip((3.2, 2.2, 1.2), (("1 0 1 1", "4", "2", "0.665", "10  0"), ("1 1 0 1", "2", "1", "0.245", "0  10"), ("0 1 0 1", "0", "0", "0.090", "5  5"))):
    for j, (x, t) in enumerate(zip(cols, row)): box(x, y, t, 1.5 if j in (0,) else 1.1, *(("#E7F6EC", GREEN) if j == 4 else ()))
    arr(1.75, 2.4, y); arr(3.6, 4.05, y); arr(5.25, 5.7, y); ax.text(7.12, y, "×", ha="center", va="center", fontsize=17)
arr(8, 8, .85, .5) ; box(8, .15, "output  7.10  2.90", 2.7, "#E7F6EC", GREEN)
ax.text(4.6, .45, "weights add up to 1", ha="center", fontsize=12, color=GREY)
ax.text(8.2, .68, "multiply and add up", va="center", fontsize=11, color=GREY)
save(fig, "topic-1-flow.svg")

# 2. scaling
torch.manual_seed(0); ds = [4, 8, 16, 32, 64, 128, 256, 512, 1024]; R = {0: [], 1: []}
for d in ds:
    s = (torch.randn(2000, 1, d) @ torch.randn(2000, 16, d).transpose(1, 2)).squeeze(1)
    for z, r in ((s, R[0]), (s / math.sqrt(d), R[1])):
        a = z.softmax(-1); j = torch.diag_embed(a) - a[:, :, None] * a[:, None]
        r.append((a.max(-1).values.mean().item(), j.norm(dim=(1, 2)).mean().item()))
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for c, (ax, t, yl) in enumerate(zip(axs, ("Largest of 16 weights", "Size of the softmax derivative"), ("average largest weight", "average matrix norm"))):
    ax.plot(ds, [r[c] for r in R[0]], "o-", color=ORANGE, label="not scaled"); ax.plot(ds, [r[c] for r in R[1]], "s--", color=BLUE, label="divided by √dₖ")
    ax.set_xscale("log", base=2); ax.set(title=t, xlabel="key size dₖ", ylabel=yl, ylim=(0, 1 if c == 0 else .5)); ax.set_xticks([4, 16, 64, 256, 1024], ["4", "16", "64", "256", "1024"]); ax.legend(frameon=False)
fig.tight_layout(); save(fig, "topic-1-scaling.svg"); print(R)

# 3. masks on the same random scores
def heat(ax, w, xt, yt, title, fs=10):
    ax.imshow(w, cmap="Blues", vmin=0, vmax=1)
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            if w[i, j] > 0: ax.text(j, i, f"{w[i, j]:.2f}", ha="center", va="center", fontsize=fs, color="white" if w[i, j] > .55 else INK)
    ax.set_xticks(range(len(xt)), xt); ax.set_yticks(range(len(yt)), yt); ax.set_title(title); ax.spines[:].set_visible(False); ax.tick_params(length=0)
torch.manual_seed(3); s = torch.randn(6, 6); tri = torch.ones(6, 6, dtype=torch.bool).tril(); pad = torch.tensor([1, 1, 1, 1, 0, 0]).bool()
fig, axs = plt.subplots(1, 3, figsize=(14, 5)); lab = ["1", "2", "3", "4", "pad", "pad"]
for ax, m, t in zip(axs, (torch.ones(6, 6).bool(), tri, tri & pad), ("No mask", "Causal mask", "Causal and padding mask")):
    heat(ax, s.masked_fill(~m, -1e9).softmax(-1).numpy().round(2), lab, lab, t, 12); ax.set(xlabel="key", ylabel="query")
fig.tight_layout(); save(fig, "topic-1-masks.svg")

# 4. lookup network, trained exactly as in the lesson
class SA(nn.Module):
    def __init__(s, d, dk): super().__init__(); s.q = nn.Linear(d, dk, bias=False); s.k = nn.Linear(d, dk, bias=False); s.v = nn.Linear(d, d, bias=False)
    def forward(s, x): q = s.q(x); w = (q @ s.k(x).transpose(-2, -1) / math.sqrt(q.size(-1))).softmax(-1); return w @ s.v(x), w
def batch(n, g):
    k = torch.rand(n, 10, generator=g).argsort(-1)[:, :6]; v = torch.randint(0, 10, (n, 6), generator=g); p = torch.randint(0, 6, (n, 1), generator=g)
    return torch.cat([k, k.gather(1, p)], 1), torch.cat([v, torch.full((n, 1), 10)], 1), v.gather(1, p)[:, 0]
torch.manual_seed(0); g = torch.Generator().manual_seed(1); K, V, A, O = nn.Embedding(10, 32), nn.Embedding(11, 32), SA(32, 32), nn.Linear(32, 10)
opt = torch.optim.Adam([p for m in (K, V, A, O) for p in m.parameters()], 3e-3)
for _ in range(400):
    k, v, y = batch(128, g); h, w = A(K(k) + V(v)); l = F.cross_entropy(O(h[:, -1]), y); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad(): k, v, y = batch(2000, g); _, w = A(K(k) + V(v))
lab = [f"key {a}\nvalue {b if b < 10 else '?'}" for a, b in zip(k[0].tolist(), v[0].tolist())]
fig, ax = plt.subplots(figsize=(8.6, 7.4)); heat(ax, w[0].numpy().round(2), lab, lab, "Attention weights in the trained lookup network", 12); ax.set(xlabel="token that is looked at", ylabel="token that asks")
ax.add_patch(plt.Rectangle((-.5, 5.5), 7, 1, fill=False, ec=ORANGE, lw=2.5, clip_on=False)); save(fig, "topic-1-lookup.svg")
