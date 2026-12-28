"""Graphs for Topic 5. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn; the loan data are made up by us."""
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)
d = load_digits(); X = torch.tensor(d.images / 16, dtype=torch.float32)[:, None]; Y = torch.tensor(d.target)
Xa, Xt, Ya, Yt = train_test_split(X, Y, train_size=1000, random_state=0, stratify=Y)
def new(seed):
    torch.manual_seed(seed); return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))
def fit(X, Y, change=None, seed=0, steps=400):
    m = new(seed); o = torch.optim.AdamW(m.parameters(), 3e-3)
    for _ in range(steps):
        j = torch.randint(0, len(X), (64,)); x, y = X[j], Y[j]
        if change: x = change(m, x, y)
        l = F.cross_entropy(m(x), y); o.zero_grad(); l.backward(); o.step()
    return m.eval()
acc = lambda m, x: (m(x).argmax(1) == Yt).float().mean().item()
def grad(m, x, c): x = x.clone().requires_grad_(); return torch.autograd.grad(m(x)[range(len(x)), c].sum(), x)[0]
def ig(m, x, c, k=50): return x * sum(grad(m, x * (i + .5) / k, c) for i in range(k)) / k
def cam(m, x, c): A = m[:4](x).detach().requires_grad_(); g = torch.autograd.grad(m[4:](A)[range(len(x)), c].sum(), A)[0]; return F.relu((g.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True)).detach()
def pgd(m, x, y, eps, steps=20, step=None, start=True):
    step = step or 2.5 * eps / steps; a = (x + eps * (2 * torch.rand_like(x) - 1)).clamp(0, 1) if start else x.clone()
    for _ in range(steps): a.requires_grad_(); g = torch.autograd.grad(F.cross_entropy(m(a), y), a)[0]; a = (a.detach() + step * g.sign()).clamp(x - eps, x + eps).clamp(0, 1)
    return a.detach()
fgsm = lambda m, x, y, e: pgd(m, x, y, e, 1, e, False)

# 1. explanations of a network that uses a mark
g = torch.Generator().manual_seed(0); N = lambda X: X + .3 * torch.randn(X.shape, generator=g); A, B = N(Xa), N(Xt)
def mark(X, q): X = X.clone(); X[q, 0, 7, 0] = 1.; return X
trick = fit(mark(A, Ya == 3), Ya); i = Yt == 3; x, c = mark(B, i)[i], Yt[i]; k = 4
fig, axs = plt.subplots(2, 4, figsize=(10.4, 5.9))
for row, (m, nm) in enumerate(((trick, "trained with the mark"), (new(5), "random weights"))):
    M = (x, grad(m, x, c).abs(), ig(m, x, c), cam(m, x, c))
    for ax, a, t in zip(axs[row], M, ("picture of a 3", "gradient, size", "integrated gradients", "Grad-CAM")):
        a = a[k, 0].detach().numpy(); v = abs(a).max() or 1; ax.imshow(a, cmap="gray_r" if t[0] == "p" else "PuOr_r" if t[0] == "i" else "Blues", vmin=-v if t[0] == "i" else min(a.min(), 0), vmax=v)
        ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(True) for s in ax.spines.values()]; ax.add_patch(plt.Rectangle((-.5, 6.5), 1, 1, fill=False, ec=ORANGE, lw=3, clip_on=False))
        if row == 0: ax.set_title(t, fontsize=13)
    axs[row, 0].set_ylabel(nm, fontsize=12.5)
fig.tight_layout(); save(fig, "topic-5-maps.svg")

# 2. three rules on made-up loans
rng = np.random.default_rng(0); n = 100000; G = rng.integers(0, 2, n); p = 1 / (1 + np.exp(-rng.normal(np.where(G == 0, 1., 0.), 1.2))); y = rng.random(n) < p
same = p >= .6; share, tpr = same.mean(), same[y].mean(); by = lambda f: np.where(G == 0, p >= f(G == 0), p >= f(G == 1))
rules = {"one threshold": same, "equal shares\naccepted": by(lambda m: np.quantile(p[m], 1 - share)), "equal\nopportunity": by(lambda m: np.quantile(p[m & y], 1 - tpr))}
fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
for ax, (t, f) in zip(axs.flat, (("Accepted", lambda s, m: s[m].mean()), ("Accepted, of those who would repay", lambda s, m: s[m & y].mean()), ("Accepted, of those who would not", lambda s, m: s[m & ~y].mean()), ("Repay, of those accepted", lambda s, m: y[m & s].mean()))):
    for g_, c_, h, o in ((0, BLUE, None, -.2), (1, ORANGE, "//", .2)):
        v = [100 * f(s, G == g_) for s in rules.values()]; ax.bar(np.arange(3) + o, v, .38, color=c_, hatch=h, edgecolor="white", label=f"group {'AB'[g_]}"); [ax.text(j + o, q + 1.5, f"{q:.0f}", ha="center", fontsize=12) for j, q in enumerate(v)]; print(t, g_, np.round(v, 1))
    ax.set_title(t, fontsize=13); ax.set_xticks(range(3), rules, fontsize=11); ax.set_ylim(0, 100)
for a in axs[:, 0]: a.set_ylabel("%")
fig.legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .02)); fig.tight_layout(); save(fig, "topic-5-fairness.svg")

# 3. one attacked picture
net = fit(Xa, Ya); torch.manual_seed(0); e = .15; ad = pgd(net, Xt, Yt, e); no = (Xt + e * torch.rand_like(Xt).sub(.5).sign()).clamp(0, 1)
P = lambda q: net(q).softmax(1).detach(); ok = (P(Xt).max(1)[0] > .99) & (P(Xt).argmax(1) == Yt) & (P(no).argmax(1) == Yt) & (P(ad).argmax(1) != Yt) & (P(ad).max(1)[0] > .9); j = ok.nonzero()[0].item()
fig, axs = plt.subplots(1, 4, figsize=(11, 3.7))
for ax, q, t in zip(axs, (Xt, no, ad), ("original", "random change", "PGD attack")):
    pr = P(q)[j]; print(t, Yt[j].item(), pr.argmax().item(), pr.max().item()); ax.imshow(q[j, 0], cmap="gray_r", vmin=0, vmax=1); ax.set_title(f"{t}\n\"{pr.argmax()}\", {pr.max():.0%} sure".replace("100%", "over 99%"), fontsize=12.5)
axs[3].imshow((ad - Xt)[j, 0], cmap="PuOr_r", vmin=-.3, vmax=.3); axs[3].set_title("attack minus original\n(at most ±0.15)", fontsize=12.5)
for ax in axs: ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(True) for s in ax.spines.values()]
fig.tight_layout(); save(fig, "topic-5-attack.svg")

# 4. accuracy against the size of the attack
rob = fit(Xa, Ya, lambda m, x, y: pgd(m, x, y, .15, 5), steps=600); fast = fit(Xa, Ya, lambda m, x, y: fgsm(m, x, y, .15), steps=600); E = [0, .05, .1, .15, .2, .25, .3]; torch.manual_seed(0)
fig, ax = plt.subplots(figsize=(8.8, 5))
for nm, m, atk, c_, mk, ls in (("ordinary network, random change", net, lambda m, x, y, e: (x + e * torch.rand_like(x).sub(.5).sign()).clamp(0, 1), GREY, "s", ":"), ("ordinary network, FGSM", net, fgsm, ORANGE, "^", "--"), ("ordinary network, PGD", net, pgd, ORANGE, "o", "-"), ("trained against PGD, PGD", rob, pgd, BLUE, "D", "-")):
    v = [100 * acc(m, atk(m, Xt, Yt, e) if e else Xt) for e in E]; ax.plot(E, v, mk + ls, color=c_, lw=2, ms=8, label=nm); print(nm, np.round(v, 1))
ax.axvline(.15, color=GREY, lw=1, ls="--"); ax.text(.153, 101, "limit used in training", fontsize=11, color=INK); ax.set(xlabel="largest change of a pixel, ε (0 = white, 1 = black)", ylabel="test accuracy in %", ylim=(0, 106)); ax.set_title("How a small aimed change hurts", pad=12); ax.legend(frameon=False, fontsize=12, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2); save(fig, "topic-5-robust.svg")
