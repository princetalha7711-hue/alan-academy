"""Graphs for Topic 5. Digits: Alpaydin and Kaynak, UCI, CC BY 4.0, as shipped with scikit-learn.
The feature network, the diffusion model and all numbers are the same as in the lesson. The distance is NOT the standard FID."""
import math, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_digits
from style import *
torch.set_num_threads(1)
D, digit = load_digits(return_X_y=True); D = torch.tensor(D / 8 - 1, dtype=torch.float32); digit = torch.tensor(digit)
order = torch.randperm(1797, generator=torch.Generator().manual_seed(0))
train_x, train_y = D[order[:900]], digit[order[:900]]; real, real_y = D[order[900:]], digit[order[900:]]

def frechet(a, b):
    a, b = a.double(), b.double(); A, B = torch.cov(a.T), torch.cov(b.T); val, vec = torch.linalg.eigh(A)
    root = vec @ torch.diag(val.clamp(min=0).sqrt()) @ vec.T
    return (((a.mean(0) - b.mean(0))**2).sum() + A.trace() + B.trace() - 2 * torch.linalg.eigvalsh(root @ B @ root).clamp(min=0).sqrt().sum()).item()
def share_near(a, b, k=3): return (torch.cdist(a, b) <= torch.cdist(b, b).kthvalue(k + 1).values).any(1).float().mean().item()

torch.manual_seed(0)
net = nn.Sequential(nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU()), nn.Linear(16, 10)); opt = torch.optim.Adam(net.parameters(), 3e-3)
for _ in range(600):
    i = torch.randint(0, 900, (128,)); loss = F.cross_entropy(net(train_x[i]), train_y[i]); opt.zero_grad(); loss.backward(); opt.step()
features = net.requires_grad_(False)[0]

T = 200; beta = torch.linspace(1e-4, .05, T); abar = torch.cumprod(1 - beta, 0)
class Denoiser(nn.Module):
    def __init__(self, d=64, h=256, classes=10):
        super().__init__(); self.label = nn.Embedding(classes + 1, 32)
        self.register_buffer("speed", torch.exp(torch.linspace(0, math.log(20), 16)) * math.pi)
        self.first, self.cond, self.last = nn.Linear(d, h), nn.Linear(64, h), nn.Linear(h, d)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(3))
    def forward(self, x, t, c):
        a = t[:, None] / T * self.speed; side = self.cond(torch.cat([a.sin(), a.cos(), self.label(c)], 1)); h = self.first(x)
        for block in self.blocks: h = h + block(h + side)
        return self.last(h)
def train(steps):
    torch.manual_seed(0); m = Denoiser(); opt = torch.optim.Adam(m.parameters(), 2e-3); decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, 900, (128,)); c = torch.where(torch.rand(128) < .15, 10, train_y[i]); t = torch.randint(0, T, (128,)); eps = torch.randn(128, 64); a = abar[t][:, None]
        loss = F.mse_loss(m(a.sqrt() * train_x[i] + (1 - a).sqrt() * eps, t, c), eps); opt.zero_grad(); loss.backward(); opt.step(); decay.step()
    return m.requires_grad_(False)
def generate(m, c, w=0., S=50, seed=0):
    x = torch.randn(len(c), 64, generator=torch.Generator().manual_seed(seed)); visit = torch.linspace(T - 1, 0, S).round().long().tolist()
    for t, s in zip(visit, visit[1:] + [None]):
        now, then = abar[t], abar[s] if s is not None else torch.tensor(1.); k = torch.full((len(c),), t); eps = m(x, k, c)
        if w: eps = (1 + w) * eps - w * m(x, k, torch.full_like(c, 10))
        x = then.sqrt() * (x - (1 - now).sqrt() * eps) / now.sqrt() + (1 - then).sqrt() * eps
    return x.clamp(-1, 1)

long, short = train(2500), train(200); c = train_y[:897]; g = torch.Generator().manual_seed(0)
cloud = (train_x.mean(0) + torch.randn(897, 64, generator=g) @ torch.linalg.cholesky(torch.cov(train_x.T) + 1e-4 * torch.eye(64)).T).clamp(-1, 1)
moved = torch.roll(real.reshape(-1, 8, 8), 1, 2).flatten(1)
sets = {"training pictures": train_x[:897], "diffusion, w = 0": generate(long, c), "diffusion, w = 4": generate(long, c, 4.), "diffusion, trained briefly": generate(short, c),
        "random, right mean\nand covariance": cloud, "20 pictures, repeated": train_x[:20].repeat(45, 1)[:897], "test pictures moved\nby one pixel": moved}
fr = features(real); R = {n: (frechet(features(s), fr), share_near(features(s), fr), share_near(fr, features(s))) for n, s in sets.items()}
for n, r in R.items(): print(n.replace("\n", " "), np.round(r, 2))

# 1. what the numbers look like
pick = [int((c == k).nonzero()[1, 0]) for k in range(8)]; own = [int((real_y[:897] == k).nonzero()[1, 0]) for k in range(8)]; names = [n for n in sets if "20" not in n]
fig, axs = plt.subplots(len(names), 8, figsize=(10.5, 8))
for row, n in enumerate(names):
    for j, i in enumerate(own if "moved" in n else pick):
        ax = axs[row, j]; ax.imshow(sets[n][i].reshape(8, 8), cmap="gray_r", vmin=-1, vmax=1); ax.set_xticks([]); ax.set_yticks([]); [q.set_visible(False) for q in ax.spines.values()]
        if not j: ax.set_ylabel(n, rotation=0, ha="right", va="center", labelpad=10, fontsize=12.5)
    axs[row, 7].text(8.6, 3.5, f"{R[n][0]:.1f}", va="center", weight="bold", color=BLUE, fontsize=16)
axs[0, 7].text(8.6, -2.2, "distance", color=BLUE, weight="bold"); save(fig, "topic-5-rows.svg")

# 2. sample size
N = [25, 50, 100, 200, 400, 800]; g = torch.Generator().manual_seed(4); m, s = [], []
for n in N:
    v = []
    for _ in range(40): q = order[torch.randperm(1797, generator=g)]; v.append(frechet(features(D[q[:n]]), features(D[q[n:n + 800]])))
    m.append(np.mean(v)); s.append(np.std(v))
print(np.round(m, 1), np.round(s, 1)); fig, ax = plt.subplots(figsize=(8.5, 4.6)); ax.errorbar(N, m, s, c=BLUE, marker="o", lw=2.5, ms=8, capsize=5)
for a, b in zip(N, m): ax.annotate(f"{b:.1f}", (a, b), xytext=(12, 8), textcoords="offset points", weight="bold", color=BLUE)
ax.set_xscale("log"); ax.set_xticks(N, [str(n) for n in N]); ax.minorticks_off(); ax.set(ylim=(0, None), xlim=(21, 1150), xlabel="number of pictures in the smaller set (each doubling has equal width)", ylabel="Fréchet distance", title="Real against real: the distance should be 0")
fig.tight_layout(); save(fig, "topic-5-samplesize.svg")

# 3. precision and recall
fig, ax = plt.subplots(figsize=(9, 5.4)); off = {0: (14, -4, "left"), 1: (-14, -4, "right"), 2: (12, -4, "left"), 3: (12, -4, "left"), 4: (12, -10, "left"), 5: (14, -4, "left"), 6: (12, -4, "left")}
for k, (n, r) in enumerate(R.items()):
    ax.scatter(r[2], r[1], s=110, c=GREEN if k == 0 else BLUE if n.startswith("diff") else ORANGE, marker="s" if k == 0 else "o" if n.startswith("diff") else "^", zorder=3); x, y, ha = off[k]; ax.annotate(n, (r[2], r[1]), xytext=(x, y), textcoords="offset points", fontsize=11.5, ha=ha)
ax.set(xlim=(-.05, 1.25), ylim=(0, 1.1), xlabel="recall: share of real pictures near a generated one", ylabel="precision: share of generated\npictures near a real one", title="Quality and variety are two things"); ax.set_xticks(np.arange(0, 1.01, .2)); fig.tight_layout(); save(fig, "topic-5-precision.svg")

# 4. questions along the life of a model
fig, ax = plt.subplots(figsize=(11, 4.3))
B = [("Data", "Who made it?\nWho is shown?\nMay I use it\nfor this?"), ("Training", "What did I use?\nWhat do people\nask to remove?\nWrite it down."), ("Testing", "Does it copy?\nWhom does it\nleave out?\nWhat can\ngo wrong?"), ("Release", "Is it marked\nas generated?\nWhat is refused?\nWhat are\nthe limits?"), ("Use", "Who can\ncomplain?\nHow fast do\nwe react?\nWho decides?")]
for k, (t, q) in enumerate(B):
    ax.add_patch(FancyBboxPatch((k * 2.2, 0), 1.8, 2.5, boxstyle="round,pad=.06", fc=PALE, ec=BLUE, lw=2)); ax.text(k * 2.2 + .9, 2.2, t, ha="center", weight="bold", fontsize=15, color=BLUE); ax.text(k * 2.2 + .9, 1.9, q, ha="center", va="top", fontsize=11.5, linespacing=1.5, color=INK)
    if k < 4: ax.annotate("", (k * 2.2 + 2.12, 1.25), (k * 2.2 + 1.88, 1.25), arrowprops=dict(arrowstyle="->", lw=2.5, color=INK))
ax.annotate("", (.9, -.1), (9.7, -.1), arrowprops=dict(arrowstyle="->", lw=2.5, color=ORANGE, connectionstyle="arc3,rad=-.12")); ax.text(5.3, -1.0, "complaints and errors lead back to the data", ha="center", color=ORANGE, weight="bold")
ax.set(xlim=(-.2, 10.8), ylim=(-1.2, 2.7)); ax.axis("off"); save(fig, "topic-5-questions.svg")
