"""Graphs for Topic 2. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn; samples from normal distributions."""
import numpy as np, torch
from torch import nn
from scipy.stats import norm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16, dtype=torch.float32)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=0, stratify=y)

class VAE(nn.Module):
    def __init__(s, k, h=128):
        super().__init__(); s.enc = nn.Sequential(nn.Linear(64, h), nn.ReLU(), nn.Linear(h, 2 * k)); s.dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, 64))
    def parts(s, x, s2):
        mu, lv = s.enc(x).chunk(2, -1); r = s.dec(mu + (.5 * lv).exp() * torch.randn_like(mu))
        return ((r - x) ** 2).sum(1) / (2 * s2), .5 * (mu ** 2 + lv.exp() - 1 - lv)
def fit(k, s2, plain=False, steps=1500):
    torch.manual_seed(0); m = VAE(k); o = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(steps):
        x = Xtr[torch.randint(0, len(Xtr), (128,))]
        if plain: loss = ((m.dec(m.enc(x)[:, :k]) - x) ** 2).sum(1).mean() / (2 * s2)
        else: a, b = m.parts(x, s2); loss = (a + b.sum(1)).mean()
        o.zero_grad(); loss.backward(); o.step()
    return m.requires_grad_(False)

# 1. codes of a plain autoencoder and of a VAE
ae, vae = fit(2, .03, True, 6000), fit(2, .03, False, 6000); cm = plt.cm.tab10
fig, axs = plt.subplots(1, 2, figsize=(10.6, 5.2))
for ax, m, t in zip(axs, (ae, vae), ("Plain autoencoder", "Variational autoencoder")):
    z = m.enc(Xte)[:, :2].numpy()
    for (a, b), c in zip(z, yte): ax.text(a, b, c, color=cm(c), fontsize=9, ha="center", va="center", weight="bold")
    L = 4.9; ax.set(xlim=(-L, L), ylim=(-L, L), xlabel="code value 1", ylabel="code value 2", title=t, aspect="equal"); print(t, "centre", z.mean(0).round(1), "spread", z.std(0).round(1), "limit", L)
    for r in (1, 2): ax.add_patch(plt.Circle((0, 0), r, fill=False, ls="--", color=GREY))
fig.tight_layout(); save(fig, "topic-2-codes.svg")

# 2. the decoded plane
q = norm.ppf(np.linspace(.04, .96, 11)); fig, ax = plt.subplots(figsize=(6.4, 6.6)); big = np.zeros((11 * 9, 11 * 9))
for i, b in enumerate(q[::-1]):
    for j, a in enumerate(q): big[i * 9:i * 9 + 8, j * 9:j * 9 + 8] = vae.dec(torch.tensor([[a, b]], dtype=torch.float32)).reshape(8, 8)
ax.imshow(big, cmap="gray_r", vmin=0, vmax=1); ax.set_xticks([3.5, 48.5, 93.5], [f"{q[0]:.2f}", "0", f"{q[-1]:.2f}"]); ax.set_yticks([3.5, 48.5, 93.5], [f"{q[-1]:.2f}", "0", f"{q[0]:.2f}"])
ax.set(xlabel="code value 1", ylabel="code value 2", title="Pictures decoded from a grid of codes"); save(fig, "topic-2-grid.svg")

# 3. balance of the two terms
S = [.003, .01, .02, .05, .1, .2, .4, 1.]; M, K = [], []
for s2 in S:
    m = fit(8, s2); M.append(((m.dec(m.enc(Xte)[:, :8]) - Xte) ** 2).mean().item()); torch.manual_seed(0); K.append(m.parts(Xte, s2)[1].sum(1).mean().item())
print("mse", np.round(M, 4), "kl", np.round(K, 2))
fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.3))
for ax, v, c, t, l in ((axs[0], K, BLUE, "Information kept in the code", "KL term (nats)"), (axs[1], M, ORANGE, "Error of the rebuilt digits", "mean squared error")):
    ax.semilogx(S, v, "o-", color=c, lw=2.2, ms=8); ax.set(xlabel="decoder variance σₓ²", ylabel=l, title=t); ax.set_ylim(0, max(v) * 1.1)
axs[0].annotate("collapse: the code\nsays nothing", (1, K[-1]), (.13, 11), arrowprops=dict(arrowstyle="->", color=INK), fontsize=12); axs[1].axhline(((Xte - Xtr.mean(0)) ** 2).mean(), color=GREY, ls="--"); axs[1].text(.0031, .0695, "always the average picture", color=GREY, fontsize=11.5)
fig.tight_layout(); save(fig, "topic-2-balance.svg")

# 4. two ways to draw the calculation
fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.4))
def node(ax, x, yy, t, c, e): ax.add_patch(FancyBboxPatch((x - .17, yy - .065), .34, .13, boxstyle="round,pad=.01", fc=c, ec=e, lw=1.6)); ax.text(x, yy, t, ha="center", va="center", fontsize=12.5, color=INK)
def go(ax, p, q, c=INK, ls="-"): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=c, ls=ls, lw=1.7))
for ax, t in zip(axs, ("Drawing z directly", "Drawing ε, then computing z")):
    ax.set(xlim=(0, 1.03), ylim=(0, 1), title=t); ax.axis("off"); node(ax, .3, .12, "encoder: μ, σ", PALE, BLUE); node(ax, .3, .88, "decoder, loss", "#FBE9DD", ORANGE)
node(axs[0], .3, .5, "draw z", "#F3F4F6", GREY); node(axs[1], .3, .5, "z = μ + σ·ε", "#E7F6EC", GREEN); node(axs[1], .82, .5, "draw ε", "#F3F4F6", GREY); go(axs[1], (.63, .5), (.49, .5))
for ax in axs: go(ax, (.24, .195), (.24, .425)); go(ax, (.24, .575), (.24, .805)); go(ax, (.36, .805), (.36, .575), ORANGE, "--")
go(axs[1], (.36, .425), (.36, .195), ORANGE, "--"); axs[0].text(.36, .31, "✕", color=ORANGE, fontsize=22, ha="center", va="center", weight="bold")
axs[0].text(.45, .31, "gradient stops:\na draw has no slope", color=ORANGE, va="center", fontsize=12); axs[1].text(.45, .31, "gradient reaches μ and σ", color=ORANGE, va="center", fontsize=12); save(fig, "topic-2-path.svg")

# 5. spread of two gradient estimates of d/dμ1 E[sum z^2], z ~ N(1, I)
D = [1, 2, 5, 10, 20, 50, 100]; A, B = [], []; g = np.random.default_rng(0)
for d in D: e = g.normal(size=(40000, d)); z = 1 + e; f = (z ** 2).sum(1); A.append((2 * z[:, 0]).std()); B.append((f * e[:, 0]).std()); print(d, (2 * z[:, 0]).mean().round(2), (f * e[:, 0]).mean().round(2), round(A[-1], 1), round(B[-1], 1))
fig, ax = plt.subplots(figsize=(7.6, 4.4)); ax.loglog(D, B, "s--", c=ORANGE, lw=2.2, ms=8); ax.loglog(D, A, "o-", c=BLUE, lw=2.2, ms=8); ax.text(3.2, 40, "without the trick", color=ORANGE, weight="bold", ha="center"); ax.text(12, 2.5, "with the trick", color=BLUE, weight="bold")
ax.set_xticks(D, D); ax.set_yticks([1, 10, 100], [1, 10, 100]); ax.minorticks_off(); ax.set(ylim=(1, 400), xlabel="numbers in the code", ylabel="standard deviation of one estimate", title="Same average, very different noise"); save(fig, "topic-2-gradient.svg")
