"""Graphs for Topic 2. Shift test: trained here on the digits of Alpaydin and Kaynak (UCI, CC BY 4.0), as shipped with scikit-learn."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision.models as models
from matplotlib.patches import Rectangle
from sklearn.datasets import load_digits
from style import *
torch.set_num_threads(1)

# 1. pooling by hand
X = np.array([[1, 3, 2, 0], [5, 2, 1, 4], [0, 6, 3, 1], [2, 1, 7, 2]]); W = X.reshape(2, 2, 2, 2).swapaxes(1, 2)
C = [["#C9D8F7", "#FBE3D0"], ["#CFEBDD", "#E5E7EB"]]; fig, ax = plt.subplots(figsize=(9.4, 3.8))
def cell(x, y, v, c): ax.add_patch(Rectangle((x, y), .8, .8, fc=c, ec=INK, lw=1.1)); ax.text(x + .4, y + .4, v, ha="center", va="center", fontsize=13, color=INK)
for i in range(4):
    for j in range(4): cell(j * .8, 1.2 - i * .8, X[i, j], C[i // 2][j // 2])
for i in range(2):
    for j in range(2): cell(4.8 + j * .8, .4 - i * .8, W[i, j].max(), C[i][j]); cell(7.8 + j * .8, .4 - i * .8, f"{W[i, j].mean():g}", C[i][j])
ax.annotate("", (4.6, .4), (3.4, .4), arrowprops=dict(arrowstyle="->", lw=2, color=INK))
for x, y, t in ((1.6, 2.25, "Input"), (5.6, 1.45, "Maximum"), (8.6, 1.45, "Average")): ax.text(x, y, t, ha="center", weight="bold", color=INK)
ax.text(4, -.0, "2 × 2\nstride 2", ha="center", va="top", fontsize=11.5); ax.set(xlim=(-.2, 9.8), ylim=(-1.4, 2.7), aspect="equal"); ax.axis("off"); save(fig, "topic-2-pool.svg")

# 2. shift test, mean of 3 seeds
d = load_digits(); D = F.pad(torch.tensor(d.images, dtype=torch.float32)[:, None] / 16, (4,) * 4); y = torch.tensor(d.target); a, b, c, e = D[:1200], y[:1200], D[1200:], y[1200:]
def net(kind):
    s = 2 if kind == "stride" else 1; P = nn.MaxPool2d(2) if kind == "max" else nn.Identity()
    return nn.Sequential(nn.Conv2d(1, 16, 3, s, 1), nn.ReLU(), P, nn.Conv2d(16, 32, 3, s, 1), nn.ReLU(), P, nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(32, 10))
def run(kind, seed):
    torch.manual_seed(seed); n = net(kind); opt = torch.optim.Adam(n.parameters(), lr=3e-3)
    for _ in range(12):
        for i in torch.randperm(1200).split(64): opt.zero_grad(); F.cross_entropy(n(a[i]), b[i]).backward(); opt.step()
    with torch.no_grad(): return [100 * (n(torch.roll(c, s, 3)).argmax(1) == e).float().mean().item() for s in range(5)]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for kind, t, col, m, dy in (("none", "no shrinking (total stride 1)", BLUE, "o-", 2.5), ("max", "maximum pooling, twice", ORANGE, "s--", 3), ("stride", "stride 2, twice", GREEN, "^:", -9)):
    r = np.array([run(kind, s) for s in range(3)]); print(kind, r.mean(0).round(1), r.std(0).round(1))
    ax.errorbar(range(5), r.mean(0), r.std(0), fmt=m, color=col, lw=2.4, capsize=4, ms=8, label=t)
ax.set(title="Accuracy on digits moved to the right", xlabel="shift (pixels)", ylabel="test accuracy (%)", ylim=(0, 105), xticks=range(5)); ax.legend(loc="lower center", bbox_to_anchor=(.5, -.5), frameon=False, ncol=1)
save(fig, "topic-2-shift.svg")

# 3. three classic layouts (size of map, channels), from the layer lists
N = [("LeNet", [("c", 28, 6), ("p", 14, 6), ("c", 10, 16), ("p", 5, 16), ("d", 0, 120), ("d", 0, 84), ("d", 0, 10)])]
for name, mk in (("AlexNet", models.alexnet), ("VGG-16", models.vgg16)):
    m = mk(); x = torch.zeros(1, 3, 224, 224); L = []
    for l in m.features:
        x = l(x)
        if isinstance(l, (nn.Conv2d, nn.MaxPool2d)): L.append(("c" if isinstance(l, nn.Conv2d) else "p", x.shape[2], x.shape[1]))
    N.append((name, L + [("d", 0, l.out_features) for l in m.classifier if isinstance(l, nn.Linear)]))
fig, axs = plt.subplots(3, 1, figsize=(10, 9)); col = dict(c="#9DB8F0", p="#F3B583", d="#D1D5DB")
for ax, (name, L) in zip(axs, N):
    for i, (k, s, ch) in enumerate(L):
        h = .62 + 1.6 * (s / max(l[1] for l in L)) ** .5 if s else 1.0
        ax.add_patch(Rectangle((i, -h / 2), .82, h, fc=col[k], ec=INK, lw=1)); ax.text(i + .41, 0, ch, ha="center", va="center", rotation=90 if len(L) > 14 else 0, fontsize=12, color=INK)
        if s: ax.text(i + .41, -1.3, s, ha="center", va="center", fontsize=11, color=GREY)
    ax.text(-.25, -1.3, "size", ha="right", va="center", fontsize=11, color=GREY); ax.text(-.25, 0, "channels", ha="right", va="center", fontsize=11, color=INK)
    ax.set_title(name); ax.set(xlim=(-2.2 * len(L) / 21 - .8, max(len(L), 9) + .2), ylim=(-1.6, 1.25)); ax.axis("off")
axs[2].legend(handles=[Rectangle((0, 0), 1, 1, fc=col[k], ec=INK, label=t) for k, t in (("c", "convolution"), ("p", "pooling"), ("d", "dense"))], loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3, frameon=False)
fig.tight_layout(); save(fig, "topic-2-nets.svg")

# 4. cost per layer of VGG-16
with torch.device("meta"): v = models.vgg16().eval(); x = torch.zeros(1, 3, 224, 224)
R = []
for m in v.modules():
    if isinstance(m, (nn.Conv2d, nn.Linear)): m.register_forward_hook(lambda m, i, o: R.append((sum(p.numel() for p in m.parameters()) / 1e6, m.weight.numel() * (o.shape[2] * o.shape[3] if o.dim() == 4 else 1) / 1e9, o.numel() / 1e6)))
v(x); R = np.array(R); print(R.sum(0), "first dense share of parameters", R[13, 0] / R[:, 0].sum(), "its share of MACs", R[13, 1] / R[:, 1].sum())
fig, axs = plt.subplots(3, 1, figsize=(9, 8.6), sharex=True)
for ax, i, t, u in zip(axs, range(3), ("Parameters", "Multiply-adds (work)", "Stored outputs"), ("millions", "billions", "millions")):
    ax.bar(range(1, 17), R[:, i], color=[BLUE] * 13 + [GREY] * 3, hatch=[""] * 13 + ["//"] * 3, edgecolor="white"); ax.set_title(t); ax.set_ylabel(u)
axs[2].set(xlabel="weight layer (1 to 13: convolution, 14 to 16: dense, striped)", xticks=range(1, 17)); fig.tight_layout(); save(fig, "topic-2-cost.svg")
