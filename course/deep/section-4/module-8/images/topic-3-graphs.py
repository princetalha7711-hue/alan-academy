"""Graphs for Topic 3. Data: a made-up ring of eight groups; handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import math, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)

# 1. the contest
fig, ax = plt.subplots(figsize=(10, 4.2)); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off"); ax.set_title("Two networks, two opposite goals")
def node(x, y, t, c, e, w=.17, h=.2): ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=.008", fc=c, ec=e, lw=1.6)); ax.text(x, y, t, ha="center", va="center", fontsize=12, color=INK)
def go(p, q, c=INK, ls="-", r=0): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=c, ls=ls, lw=1.7, connectionstyle=f"arc3,rad={r}"))
node(.09, .36, "noise z", "#F3F4F6", GREY, .13); node(.31, .36, "generator G", "#FBE9DD", ORANGE); node(.53, .36, "generated\nG(z)", "#F3F4F6", GREY, .14); node(.53, .76, "real x", "#F3F4F6", GREY, .14); node(.77, .56, "discriminator D", PALE, BLUE, .2); ax.text(.945, .56, "chance\nof real", ha="center", va="center", fontsize=12, color=INK)
go((.165, .36), (.215, .36)); go((.405, .36), (.45, .36)); go((.61, .39), (.665, .5)); go((.61, .73), (.665, .62)); go((.88, .56), (.905, .56)); go((.77, .44), (.33, .245), ORANGE, "--", -.28)
ax.text(.57, .05, "gradient for G, sent back through D: be taken for real", color=ORANGE, ha="center", fontsize=12); ax.text(.79, .75, "goal of D:\ntell them apart", color=BLUE, ha="center", fontsize=12); save(fig, "topic-3-flow.svg")

# 2. ring of eight groups: balanced and slow discriminator
a = torch.arange(8) * math.pi / 4; C = 2 * torch.stack([a.cos(), a.sin()], 1)
def real(n): return C[torch.randint(0, 8, (n,))] + .05 * torch.randn(n, 2)
def mlp(i, o, h=64, *end): return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(.2), nn.Linear(h, h), nn.LeakyReLU(.2), nn.Linear(h, o), *end)
def ring(lr_d, shots, lr_g=1e-3):
    torch.manual_seed(0); G, D = mlp(4, 2), mlp(2, 1); og = torch.optim.Adam(G.parameters(), lr_g, (.5, .99)); od = torch.optim.Adam(D.parameters(), lr_d, (.5, .99)); out = []
    for s in range(1, shots[-1] + 1):
        l = F.softplus(-D(real(128))).mean() + F.softplus(D(G(torch.randn(128, 4)).detach())).mean(); od.zero_grad(); l.backward(); od.step()
        l = F.softplus(-D(G(torch.randn(128, 4)))).mean(); og.zero_grad(); l.backward(); og.step()
        if s in shots: out.append(G(torch.randn(1000, 4)).detach())
    return out
shots = [600, 1200, 1800, 2400]; fig, axs = plt.subplots(2, 4, figsize=(10.6, 5.9))
for r, (t, lr) in enumerate((("balanced", 1e-3), ("discriminator\nlearns 5 times\nmore slowly", 2e-4))):
    for ax, s, p in zip(axs[r], shots, ring(lr, shots)):
        d, i = torch.cdist(p, C).min(1); n = (torch.bincount(i[d < .3], minlength=8) > 20).sum().item(); print(t[:8], s, "groups", n, "near", (d < .3).float().mean().item())
        ax.scatter(*C.T, s=170, fc="none", ec=GREY, lw=1.3); ax.scatter(*p.T, s=5, c=ORANGE, alpha=.4); ax.set(xlim=(-3.4, 3.4), ylim=(-3.4, 3.4), aspect="equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"step {s}: {n} of 8", fontsize=12.5)
    axs[r, 0].set_ylabel(t, fontsize=12.5, rotation=0, ha="right", va="center", labelpad=10)
fig.tight_layout(); save(fig, "topic-3-ring.svg")

# 3. the game xy
fig, axs = plt.subplots(1, 2, figsize=(10, 4.9))
for ax, g, t, c in zip(axs, (0, .6), ("No penalty: outwards", "With a penalty on y: to the centre"), (ORANGE, GREEN)):
    x, y, P = 1., 0., [(1., 0.)]
    for _ in range(160): x, y = x - .1 * y, y + .1 * (x - g * y); P.append((x, y))
    P = np.array(P); ax.plot(*P.T, c=c, lw=1.8); ax.plot(1, 0, "o", c=INK, ms=8); ax.plot(0, 0, "*", c=BLUE, ms=16); ax.annotate("start", (1, 0), (.42, -.22), fontsize=12); ax.set(xlabel="x, the player who minimises", ylabel="y, the player who maximises", title=t, xlim=(-2.4, 2.4), ylim=(-2.4, 2.4), aspect="equal"); print(t, np.hypot(*P[-1]))
fig.tight_layout(); save(fig, "topic-3-spiral.svg")

# 4. learning signal for the generator
d = np.linspace(.001, .999, 300); fig, ax = plt.subplots(figsize=(7.6, 4.3)); ax.plot(d, d, "--", c=ORANGE, lw=2.4); ax.plot(d, 1 - d, c=BLUE, lw=2.4); ax.axvspan(0, .1, color="#FFF4DC"); ax.text(.115, .52, "start of training:\nfakes are easy\nto spot", fontsize=11.5, color=INK, va="center")
ax.text(.13, .93, "minimise −ln D", color=BLUE, weight="bold"); ax.text(.66, .8, "minimise\nln(1 − D)", color=ORANGE, weight="bold", ha="right"); ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="D's answer for a generated example", ylabel="size of the slope at D's output", title="Which loss still teaches a bad generator?"); save(fig, "topic-3-signal.svg")

# 5. digits on request
X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y); X, _, y, _ = train_test_split(X, y, test_size=.25, random_state=0, stratify=y)
torch.manual_seed(0); G, D = mlp(26, 64, 128, nn.Sigmoid()), mlp(74, 1, 128); og, od = (torch.optim.Adam(m.parameters(), 1e-3, (.5, .99)) for m in (G, D)); hot = lambda c: F.one_hot(c, 10).float(); fake = lambda c: G(torch.cat([torch.randn(len(c), 16), hot(c)], 1)); score = lambda x, c: D(torch.cat([x, hot(c)], 1))
for s in range(3000):
    i = torch.randint(0, len(X), (128,)); x, c = X[i].clone().requires_grad_(), y[i]; r = score(x, c); l = F.softplus(-r).mean() + F.softplus(score(fake(c).detach(), c)).mean() + .5 * torch.autograd.grad(r.sum(), x, create_graph=True)[0].pow(2).sum(1).mean(); od.zero_grad(); l.backward(); od.step()
    c = torch.randint(0, 10, (128,)); l = F.softplus(-score(fake(c), c)).mean(); og.zero_grad(); l.backward(); og.step()
fig, axs = plt.subplots(5, 10, figsize=(9.6, 5.2)); f = fake(torch.arange(10).repeat(5)).detach().reshape(5, 10, 8, 8)
for r in range(5):
    for k in range(10): axs[r, k].imshow(f[r, k], cmap="gray_r", vmin=0, vmax=1); axs[r, k].axis("off"); r == 0 and axs[0, k].set_title(k)
fig.suptitle("Generated digits, one column for each requested label", weight="bold", fontsize=15, y=1.0); save(fig, "topic-3-digits.svg")
