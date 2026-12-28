"""Graphs for Topic 4. Points: made-up (scikit-learn make_moons). Digits: Alpaydin and Kaynak, UCI, CC BY 4.0, as shipped with scikit-learn.
The same small diffusion model as in the lesson is trained here, once on points and once on digits."""
import math, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits, make_moons
from style import *
torch.set_num_threads(1); plt.rcParams["savefig.dpi"] = 160
T = 200; beta = torch.linspace(1e-4, .05, T); alpha = 1 - beta; abar = alpha.cumprod(0)

class Denoiser(nn.Module):
    def __init__(self, d=2, h=128, classes=2):
        super().__init__()
        self.label = nn.Embedding(classes + 1, 32)
        self.register_buffer("speed", torch.exp(torch.linspace(0, math.log(20), 16)) * math.pi)
        self.first, self.cond, self.last = nn.Linear(d, h), nn.Linear(64, h), nn.Linear(h, d)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(3))
    def forward(self, x, t, c):
        a = t[:, None] / T * self.speed
        side = self.cond(torch.cat([a.sin(), a.cos(), self.label(c)], 1)); h = self.first(x)
        for block in self.blocks: h = h + block(h + side)
        return self.last(h)

def train(model, X, y, none, steps=3000, batch=256, lr=2e-3, drop=.2):
    opt = torch.optim.Adam(model.parameters(), lr); decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (batch,)); c = torch.where(torch.rand(batch) < drop, none, y[i])
        t = torch.randint(0, T, (batch,)); eps = torch.randn_like(X[i]); a = abar[t][:, None]
        loss = F.mse_loss(model(a.sqrt() * X[i] + (1 - a).sqrt() * eps, t, c), eps)
        opt.zero_grad(); loss.backward(); opt.step(); decay.step()
    return model.requires_grad_(False)

def sample(model, c, none, d, S=T, w=0., eta=0., seed=0, keep=()):
    g = torch.Generator().manual_seed(seed); x = torch.randn(len(c), d, generator=g); kept = {}
    ts = torch.linspace(T - 1, 0, S).round().long().tolist()
    for t, s in zip(ts, ts[1:] + [None]):
        if t in keep: kept[t] = x
        now, then = abar[t], abar[s] if s is not None else torch.tensor(1.); k = torch.full((len(c),), t)
        eps = model(x, k, c)
        if w: eps = (1 + w) * eps - w * model(x, k, torch.full_like(c, none))
        clean = (x - (1 - now).sqrt() * eps) / now.sqrt(); sg = eta * ((1 - then) / (1 - now) * (1 - now / then)).sqrt()
        x = then.sqrt() * clean + (1 - then - sg**2).clamp(min=0).sqrt() * eps + sg * torch.randn(x.shape, generator=g)
    return (x, kept) if keep else x

P, l = make_moons(4000, noise=.06, random_state=0); mu, sd = P.mean(0), P.std(0)
X = torch.tensor((P - mu) / sd, dtype=torch.float32); y = torch.tensor(l)
Q, ql = make_moons(2000, noise=.06, random_state=1); real = torch.tensor((Q - mu) / sd, dtype=torch.float32)
torch.manual_seed(0); model = train(Denoiser(), X, y, 2)
two = lambda ax, a, c: [ax.scatter(*a[c == k].T, s=5, rasterized=True, c=col, marker=m) for k, col, m in ((0, BLUE, "o"), (1, ORANGE, "^"))]
def frame(ax, r=3.2): ax.set(xlim=(-r, r), ylim=(-r, r), aspect="equal"); ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])

# 1. forward and backward
c = torch.arange(700) % 2; back, kept = sample(model, c, 2, 2, eta=1., keep=(149, 99, 49)); show = [0, 49, 99, 149, 199]
fig, axs = plt.subplots(2, 5, figsize=(13, 6)); g = torch.Generator().manual_seed(3)
start = torch.randn(700, 2, generator=torch.Generator().manual_seed(0))
for a, t in zip(axs[0], show): two(a, abar[t].sqrt() * X[:700] + (1 - abar[t]).sqrt() * torch.randn(700, 2, generator=g) if t else X[:700], y[:700]); a.set_title("real data" if not t else f"after step {t+1}", fontsize=14); frame(a)
for a, t in zip(axs[1], show): two(a, {0: back, 199: start}.get(t, kept.get(t)), c); a.set_title("generated" if not t else f"at step {t+1}", fontsize=14); frame(a)
axs[0, 0].set_ylabel("adding noise  →", weight="bold"); axs[1, 0].set_ylabel("←  removing noise", weight="bold"); fig.tight_layout(); save(fig, "topic-4-forward.svg")

# 2. schedule and loss for each step
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3)); s = np.arange(1, T + 1)
a.plot(s, abar.sqrt(), c=BLUE, lw=3); a.plot(s, (1 - abar).sqrt(), c=ORANGE, lw=3, ls="--"); a.text(118, .47, "data √ᾱ", color=BLUE, weight="bold"); a.text(112, .79, "noise √(1−ᾱ)", color=ORANGE, weight="bold")
a.set(xlabel="step t", ylabel="weight in the mixture", title="How much of each is left", ylim=(0, 1.05)); L = []
steps = list(range(0, T, 8)) + [T - 1]
for t in steps:
    e = torch.randn(4000, 2, generator=g); L.append(F.mse_loss(model(abar[t].sqrt() * X + (1 - abar[t]).sqrt() * e, torch.full((4000,), t), y), e).item())
b.plot([t + 1 for t in steps], L, c=GREEN, lw=3, marker="o", ms=5); b.set(xlabel="step t", ylabel="mean squared error", title="Loss of the trained network", ylim=(0, 1.1)); fig.tight_layout(); save(fig, "topic-4-schedule.svg"); print("loss", [round(v, 2) for v in L[::4]])

# 3. guidance
fig, axs = plt.subplots(1, 4, figsize=(13, 3.9)); one = torch.ones(1000, dtype=torch.long); low = real[torch.tensor(ql) == 1]
for a, w in zip(axs, (-.5, 0, 3, 8)):
    a.scatter(*low.T, s=5, rasterized=True, c="#C4C9D1"); a.scatter(*sample(model, one, 2, 2, eta=1., w=w).T, s=6, rasterized=True, c=ORANGE, marker="^"); a.set_title(f"w = {w:g}".replace("-", "−")); frame(a, 2.6)
fig.tight_layout(); save(fig, "topic-4-guidance.svg")

# 4. number of steps
S = [3, 5, 10, 20, 50, 100, 200]; c = torch.arange(2000) % 2; fig, ax = plt.subplots(figsize=(8.5, 4.6))
for eta, col, m, ls, name in ((0., BLUE, "o", "-", "η = 0, no new noise"), (1., ORANGE, "^", "--", "η = 1, as in DDPM")):
    v = [torch.cdist(sample(model, c, 2, 2, S=k, eta=eta), real).min(0).values.mean().item() for k in S]; ax.plot(S, v, c=col, marker=m, ls=ls, lw=2.5, ms=8, label=name); print(eta, np.round(v, 3))
r = torch.cdist(X[:2000], real).min(0).values.mean().item(); ax.axhline(r, c=GREY, ls=":", lw=2, label="real training points")
ax.set_xscale("log"); ax.set_xticks(S, [str(k) for k in S]); ax.minorticks_off(); ax.set(xlabel="number of steps, S (each doubling has equal width)", ylabel="average distance from a real\npoint to the nearest generated one", title="Few steps already come close", ylim=(0, None)); ax.legend(frameon=False); fig.tight_layout(); save(fig, "topic-4-steps.svg")

# 5. digits
D, dl = load_digits(return_X_y=True); D = torch.tensor(D / 8 - 1, dtype=torch.float32); dl = torch.tensor(dl)
torch.manual_seed(0); dm = train(Denoiser(64, 256, 10), D, dl, 10, batch=128, drop=.15)
c = torch.arange(10); A = sample(dm, c, 10, 64, S=50, seed=4); B = sample(dm, c, 10, 64, S=50, w=2., seed=4); N = D[torch.cdist(B, D).argmin(1)]
print("distance to nearest training digit", torch.cdist(B, D).min(1).values.numpy().round(1))
fig, axs = plt.subplots(3, 10, figsize=(12, 4.2))
for row, (im, name) in enumerate(((A, "generated\nw = 0"), (B, "generated\nw = 2"), (N, "nearest real\nto row 2"))):
    for k in range(10):
        ax = axs[row, k]; ax.imshow(im[k].reshape(8, 8), cmap="gray_r", vmin=-1, vmax=1); ax.set_xticks([]); ax.set_yticks([]); [q.set_visible(False) for q in ax.spines.values()]
        if not k: ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=8)
        if not row: ax.set_title(f"asked: {k}", fontsize=12, weight="normal")
save(fig, "topic-4-digits.svg")
