"""Graphs for Module 4, Topic 5. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import numpy as np, torch
from torch import nn
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)
BL = v2.InterpolationMode.BILINEAR
d = load_digits(); X = torch.tensor(d.images / 16, dtype=torch.float32).unsqueeze(1); y = torch.tensor(d.target)

# 1. safe and unsafe changes on a real 6
six = X[34]; pad = nn.functional.pad(six, (1, 1, 1, 1))
P = (("original", six), ("moved 1 pixel", pad[:, 1:9, 0:8]), ("turned 10°", F.rotate(six, 10, interpolation=BL)), ("a little noise", (six + .12 * torch.randn(1, 8, 8, generator=torch.Generator().manual_seed(0))).clamp(0, 1)), ("mirrored", six.flip(-1)), ("turned 180°", six.flip(-1).flip(-2)))
fig, axs = plt.subplots(2, 3, figsize=(8.4, 6.6))
for ax, (t, im), s in zip(axs.flat, P, ("", "still a 6: safe", "still a 6: safe", "still a 6: safe", "no digit at all: unsafe", "looks like a 9: unsafe")):
    ax.imshow(im[0], cmap="gray_r", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=14)
    c = ORANGE if "unsafe" in s else GREEN; ax.set_xlabel(s or "the training picture", color=c if s else INK, fontsize=12.5, weight="bold")
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(c if s else GREY); sp.set_linewidth(3 if s else 1)
fig.tight_layout(); save(fig, "topic-5-safe.svg")

# 2. experiment: 100 training pictures
Xa, Xr, ya, yr = train_test_split(X, y, train_size=100, random_state=0, stratify=y)
Xv, _, yv, _ = train_test_split(Xr, yr, test_size=.5, random_state=0, stratify=yr)
def shift(x):
    p = nn.functional.pad(x, (1, 1, 1, 1)); r, c = torch.randint(0, 3, (2, len(x)))
    return torch.stack([im[:, i:i + 8, j:j + 8] for im, i, j in zip(p, r.tolist(), c.tolist())])
def each(t): return lambda x: torch.stack([t(im) for im in x])
def fit(aug=None, seed=0, epochs=60):
    torch.manual_seed(seed); m = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)); o = torch.optim.Adam(m.parameters(), .003); f = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for i in torch.randperm(100).split(25):
            o.zero_grad(); f(m(aug(Xa[i]) if aug else Xa[i]), ya[i]).backward(); o.step()
    return m
torch.manual_seed(9); Xs = shift(Xv)
acc = lambda m, a: 100 * (m(a).argmax(1) == yv).float().mean().item()
A = (("no change", None), ("small turn", each(v2.RandomRotation(10, interpolation=BL))), ("small move", shift), ("mirror", each(v2.RandomHorizontalFlip(.5))), ("any turn", each(v2.RandomRotation(180, interpolation=BL))))
R = {}
for n, a in A:
    ms = [fit(a, s) for s in range(5)]; R[n] = np.array([[acc(m, Xv), acc(m, Xs)] for m in ms]); print(n, R[n].mean(0).round(1), R[n].std(0, ddof=1).round(1))
fig, ax = plt.subplots(figsize=(8.8, 5.2)); k = np.arange(5)
for j, (t, c, h) in enumerate((("new pictures, centred as in training", BLUE, ""), ("the same pictures, moved by up to 1 pixel", ORANGE, "//"))):
    v = [R[n][:, j].mean() for n, _ in A]; b = ax.bar(k + (j - .5) * .4, v, .38, yerr=[R[n][:, j].std(ddof=1) for n, _ in A], capsize=4, color=c, hatch=h, edgecolor="white", label=t)
    for x, w in zip(k + (j - .5) * .4, v): ax.text(x, 3, f"{w:.0f}", ha="center", color="white", weight="bold", fontsize=13, bbox=dict(fc=c, ec="none", pad=1.5))
ax.set_xticks(k, [n for n, _ in A]); ax.set(ylim=(0, 100), ylabel="validation accuracy (%)", xlabel="random change applied to the 100 training pictures"); ax.set_title("What each change does (mean of five runs)", pad=52); ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=12); save(fig, "topic-5-results.svg")

# 3. mixup of a 3 and an 8
fig, axs = plt.subplots(1, 5, figsize=(10.5, 3.2))
for ax, l in zip(axs, (1, .75, .5, .25, 0)):
    ax.imshow((l * X[45] + (1 - l) * X[28])[0], cmap="gray_r", vmin=0, vmax=1); ax.axis("off"); ax.set_title(f"λ = {l}", fontsize=14); ax.text(3.5, 8.3, f"3: {l:.0%}\n8: {1 - l:.0%}", ha="center", va="top", fontsize=13.5)
fig.subplots_adjust(bottom=.25, top=.85); save(fig, "topic-5-mixup.svg")

# 4. the Beta distribution
rng = np.random.default_rng(0); fig, axs = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
for ax, a in zip(axs, (.2, 1, 5)):
    h, e = np.histogram(rng.beta(a, a, 200_000), bins=10, range=(0, 1)); ax.bar(e[:-1] + .05, h / 2000, .092, color=BLUE); ax.set_title(f"α = {a}"); ax.set(xlabel="λ", xticks=(0, .5, 1)); print(a, (h / 2000).round(0))
axs[0].set_ylabel("share of draws (%)"); fig.suptitle("Where λ falls in 200,000 draws", weight="bold", y=1.03); fig.tight_layout(); save(fig, "topic-5-beta.svg")
