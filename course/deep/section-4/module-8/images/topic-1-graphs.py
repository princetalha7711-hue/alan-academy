"""Graphs for Topic 1. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn, and a made-up ring of points."""
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from matplotlib.patches import Polygon, FancyArrowPatch
from sklearn.datasets import load_digits
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from style import *
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16, dtype=torch.float32)
tr, te = train_test_split(np.arange(len(X)), test_size=.25, random_state=0, stratify=y)
Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

def deep(k, d=64, h=128): return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k), nn.Linear(k, h), nn.ReLU(), nn.Linear(h, d))
def fit(m, X, steps=1000, noise=0., lr=2e-3):
    g = torch.Generator().manual_seed(0); o = torch.optim.Adam(m.parameters(), lr)
    for s in range(steps):
        x = X[torch.randint(0, len(X), (128,), generator=g)]
        loss = F.mse_loss(m(x + noise * torch.randn(x.shape, generator=g)), x); o.zero_grad(); loss.backward(); o.step()
    return m.requires_grad_(False)
def pca(X, k):
    mu = X.mean(0); V = torch.linalg.svd(X - mu, full_matrices=False)[2][:k]; return lambda x: (x - mu) @ V.T @ V + mu

# 1 and 2. shape of an autoencoder, and the error for each code size
ks = (2, 4, 8, 16, 32); nets = {}
for k in ks: torch.manual_seed(0); nets[k] = fit(deep(k), Xtr)
fig, ax = plt.subplots(figsize=(9.6, 3.9)); i = 3
a1 = ax.inset_axes([0, .3, .17, .42]); a1.imshow(Xte[i].reshape(8, 8), cmap="gray_r"); a2 = ax.inset_axes([.83, .3, .17, .42]); a2.imshow(nets[8](Xte[i]).reshape(8, 8), cmap="gray_r")
for a in (a1, a2): a.set_xticks([]); a.set_yticks([])
ax.add_patch(Polygon([(.21, .16), (.21, .86), (.42, .62), (.42, .4)], fc=PALE, ec=BLUE, lw=1.5)); ax.add_patch(Polygon([(.79, .16), (.79, .86), (.58, .62), (.58, .4)], fc="#FBE9DD", ec=ORANGE, lw=1.5))
z = nets[8][:3](Xte[i]).numpy(); ax.add_patch(plt.Rectangle((.465, .33), .07, .36, fc="#E7F6EC", ec=GREEN, lw=1.8))
for j, v in enumerate(z): ax.text(.5, .667 - j * .0435, f"{v:.1f}", ha="center", va="center", fontsize=9.5, color=INK)
for x0, x1 in ((.425, .462), (.538, .575)): ax.add_patch(FancyArrowPatch((x0, .51), (x1, .51), arrowstyle="-|>", mutation_scale=14, color=INK))
for x, yy, t in ((.085, .2, "input x\n64 numbers"), (.915, .2, "rebuilt x̂\n64 numbers"), (.5, .26, "code z\n8 numbers")): ax.text(x, yy, t, ha="center", va="top", color=INK, fontsize=12.5)
ax.text(.315, .51, "encoder\n64 → 128 → 8", ha="center", va="center", fontsize=11.5); ax.text(.685, .51, "decoder\n8 → 128 → 64", ha="center", va="center", fontsize=11.5)
ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off"); ax.set_title("An autoencoder squeezes its input through a narrow code"); save(fig, "topic-1-shape.svg")
P = [F.mse_loss(pca(Xtr, k)(Xte), Xte).item() for k in ks]; D = [F.mse_loss(nets[k](Xte), Xte).item() for k in ks]; print("pca", np.round(P, 4), "deep", np.round(D, 4))
fig, ax = plt.subplots(figsize=(7.6, 4.4)); ax.plot(range(5), P, "s--", c=ORANGE, lw=2.2, ms=8); ax.plot(range(5), D, "o-", c=BLUE, lw=2.2, ms=8)
ax.text(.95, P[1] + .003, "principal components", color=ORANGE, weight="bold"); ax.text(.1, .0145, "deep autoencoder", color=BLUE, weight="bold")
ax.set_xticks(range(5), ks); ax.set(xlabel="numbers in the code", ylabel="mean squared error, test digits", ylim=(0, .06), title="A larger code rebuilds better"); save(fig, "topic-1-codesize.svg")

# 3. denoising
torch.manual_seed(0); plain = fit(deep(64), Xtr); torch.manual_seed(0); dae = fit(deep(64), Xtr, noise=.4)
g = torch.Generator().manual_seed(5); noisy = Xte + .4 * torch.randn(Xte.shape, generator=g); pick = [np.flatnonzero(yte == c)[0] for c in (0, 2, 3, 6, 7, 9)]
for n, p in (("noisy", noisy), ("plain", plain(noisy)), ("dae", dae(noisy))): print(n, round(F.mse_loss(p, Xte).item(), 4))
fig, axs = plt.subplots(4, 6, figsize=(8.4, 6)); names = ("clean", "damaged", "copy-trained\nnetwork", "denoising\nnetwork")
for r, p in enumerate((Xte, noisy, plain(noisy), dae(noisy))):
    for c, i in enumerate(pick): axs[r, c].imshow(p[i].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1); axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
    axs[r, 0].set_ylabel(names[r], rotation=0, ha="right", va="center", labelpad=8)
fig.suptitle("Trained to copy, or trained to repair", weight="bold", fontsize=15, y=.95); save(fig, "topic-1-denoise.svg")

# 4. arrows of a denoiser on a ring
rng = np.random.default_rng(0); t = rng.uniform(0, 2 * np.pi, 3000); R = torch.tensor(np.c_[np.cos(t), np.sin(t)] * (1 + .03 * rng.normal(size=(3000, 1))), dtype=torch.float32)
torch.manual_seed(0); m = fit(deep(64, 2), R, 2500, .25); gx, gy = np.meshgrid(np.linspace(-1.6, 1.6, 15), np.linspace(-1.6, 1.6, 15)); q = torch.tensor(np.c_[gx.ravel(), gy.ravel()], dtype=torch.float32); a = (m(q) - q).numpy()
fig, ax = plt.subplots(figsize=(6.2, 6)); ax.scatter(*R[:700].T, s=8, c=ORANGE, alpha=.5); ax.quiver(q[:, 0], q[:, 1], a[:, 0], a[:, 1], angles="xy", scale_units="xy", scale=2, color=BLUE, width=.0045)
ax.set(aspect="equal", xlabel="x₁", ylabel="x₂", title="A denoiser points back to the data"); save(fig, "topic-1-field.svg")

# 5. unusual cases
A, K = [], []
for c in range(10):
    N = Xtr[ytr != c]; torch.manual_seed(0); m = fit(deep(8), N); A.append(roc_auc_score(yte == c, ((m(Xte) - Xte) ** 2).mean(1))); K.append(roc_auc_score(yte == c, NearestNeighbors(n_neighbors=5).fit(N).kneighbors(Xte)[0].mean(1)))
print("auc ae", np.round(A, 3), "knn", np.round(K, 3), np.mean(A), np.mean(K))
fig, ax = plt.subplots(figsize=(8.4, 4.4)); ax.vlines(range(10), A, K, color="#C7CBD1", lw=3); ax.plot(range(10), A, "o", c=BLUE, ms=10, label="autoencoder error, code of 8"); ax.plot(range(10), K, "s", c=ORANGE, ms=9, label="distance to the 5 nearest training digits")
ax.set_xticks(range(10)); ax.set(ylim=(.85, 1.005), xlabel="digit left out of training", ylabel="AUC (part of the scale)", title="Finding a digit the model has never seen"); ax.legend(frameon=False, loc="lower left", fontsize=11.5); save(fig, "topic-1-anomaly.svg")
