"""Graphs for Module 10, Topic 1. Real runs on the CPU. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import numpy as np, torch, torch.nn.functional as F
from torch import nn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from matplotlib.patches import FancyBboxPatch
from style import *
torch.set_num_threads(1)
d = load_digits(); X = torch.tensor(d.images / 16, dtype=torch.float32); Y = torch.tensor(d.target)
Xa, Xt, Ya, Yt = train_test_split(X, Y, test_size=500, random_state=0, stratify=Y)

def views(x, g, strength=1.0):
    n = len(x); r = lambda *s: (torch.rand(*s, generator=g) - 0.5) * strength
    a, s, t = 0.7 * r(n), 1 + 0.4 * r(n), 0.5 * r(n, 2)
    m = torch.stack([torch.stack([a.cos() * s, -a.sin() * s, t[:, 0]], 1), torch.stack([a.sin() * s, a.cos() * s, t[:, 1]], 1)], 1)
    o = F.grid_sample(x[:, None], F.affine_grid(m, (n, 1, 8, 8), align_corners=False), align_corners=False)
    return (o + 0.1 * strength * torch.randn(o.shape, generator=g)).flatten(1)

def nets():
    torch.manual_seed(0)
    return (nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()), nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32)))

def nt_xent(z1, z2, tau):
    z = F.normalize(torch.cat([z1, z2]), dim=1); s = z @ z.T / tau; s.fill_diagonal_(-1e9)
    return F.cross_entropy(s, torch.arange(len(z)).roll(len(z1)))

def pretrain(tau=0.2, batch=256, strength=1.0, steps=600):
    f, h = nets(); o = torch.optim.AdamW([*f.parameters(), *h.parameters()], 2e-3); g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        x = Xa[torch.randperm(len(Xa), generator=g)[:batch]]; loss = nt_xent(h(f(views(x, g, strength))), h(f(views(x, g, strength))), tau)
        o.zero_grad(); loss.backward(); o.step()
    return f

def probe(f, k, reps=20):
    with torch.no_grad(): A, T = f(Xa.flatten(1)).numpy(), f(Xt.flatten(1)).numpy()
    m, s = A.mean(0), A.std(0) + 1e-6; A, T = (A - m) / s, (T - m) / s; r = []
    for q in range(reps):
        c = np.random.default_rng(q); i = np.concatenate([c.choice(np.where(Ya == u)[0], k, replace=False) for u in range(10)])
        r.append(LogisticRegression(C=0.1, max_iter=500).fit(A[i], Ya[i]).score(T, Yt))
    return 100 * np.mean(r)

# 1. what the method does
fig, ax = plt.subplots(figsize=(9.4, 4.4)); ax.axis("off"); ax.set(xlim=(0, 10), ylim=(0, 5))
g = torch.Generator().manual_seed(3); one = X[[4]]; two = [views(one, g).reshape(8, 8) for _ in range(2)]
def box(x, y, w, t, c=PALE): ax.add_patch(FancyBboxPatch((x, y), w, 1.0, boxstyle="round,pad=.05", fc=c, ec=BLUE)); ax.text(x + w / 2, y + .5, t, ha="center", va="center", fontsize=12, color=INK)
def pic(im, x, y, s=1.3): a = ax.inset_axes([x, y, s, s], transform=ax.transData); a.imshow(im, cmap="gray_r"); a.set(xticks=[], yticks=[])
def arrow(a, b): ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
pic(one[0], .1, 1.85)
for y, v in ((3.35, two[0]), (.35, two[1])):
    pic(v, 2.4, y); arrow((1.5, 2.5 + (.4 if y > 2 else -.4)), (2.35, y + .65)); box(4.4, y + .15, 1.5, "encoder f"); box(6.6, y + .15, 1.2, "head g"); arrow((3.8, y + .65), (4.3, y + .65)); arrow((6.0, y + .65), (6.5, y + .65)); arrow((7.9, y + .65), (8.5, y + .65))
    ax.text(8.6, y + .65, "z" + ("₁" if y > 2 else "₂"), fontsize=18, va="center", weight="bold")
ax.text(.75, 1.55, "one picture,\nno label", ha="center", va="top", fontsize=11); ax.text(5.15, 2.5, "same weights", ha="center", va="center", fontsize=11, color=GREY)
arrow((8.85, 2.75), (8.85, 3.6)); arrow((8.85, 2.35), (8.85, 1.35)); ax.text(9.0, 2.55, "pull\ntogether", va="center", fontsize=11, color=GREEN, weight="bold")
ax.set_title("Two views of one picture must agree"); save(fig, "topic-1-idea.svg")

# 2. few labels
base = pretrain(); ks = [1, 2, 5, 20]; rows = {"raw pixels": nn.Identity(), "untrained encoder": nets()[0], "self-supervised encoder": base}
fig, ax = plt.subplots(figsize=(8.4, 4.8))
for (n, f), c, m in zip(rows.items(), (GREY, ORANGE, BLUE), "s^o"):
    v = [probe(f, k) for k in ks]; print(n, np.round(v, 1)); ax.plot(ks, v, marker=m, color=c, lw=2.2, label=n)
ax.set(xscale="log", xlabel="labels for each digit (10 classes)", ylabel="test accuracy (%)", title="Same labels, better features", ylim=(45, 100)); ax.set_xticks(ks, ks); ax.minorticks_off(); ax.legend(frameon=False); ax.grid(alpha=.25); save(fig, "topic-1-labels.svg")

# 3. two settings
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); T = [.02, .05, .1, .2, .5, 1, 5]; S = [0, .25, .5, 1, 1.5, 2]
v = [probe(pretrain(tau=t), 2) for t in T]; print("tau", np.round(v, 1)); a.plot(T, v, "o-", color=BLUE); a.set(xscale="log", xlabel="temperature τ", ylabel="test accuracy (%), 2 labels per digit", title="Temperature", ylim=(50, 90)); a.set_xticks(T, T, fontsize=10); a.minorticks_off()
v = [probe(pretrain(strength=s), 2) for s in S]; print("strength", np.round(v, 1)); b.plot(S, v, "s-", color=ORANGE); b.set(xlabel="strength of the changes", title="Augmentation strength")
for q in (a, b): q.grid(alpha=.25)
fig.tight_layout(); save(fig, "topic-1-settings.svg")

# 4. the bound on mutual information
rho = .95; dims = np.arange(1, 9); fig, ax = plt.subplots(figsize=(8.4, 4.8)); torch.manual_seed(0)
true = -dims / 2 * np.log(1 - rho ** 2); ax.plot(dims, true, "k--", lw=2, label="true value")
for N, c, m in ((4, ORANGE, "^"), (16, GREEN, "s"), (64, BLUE, "o")):
    e = []
    for k in dims:
        w = 0
        for _ in range(300):
            x = torch.randn(N, int(k)); y = rho * x + (1 - rho ** 2) ** .5 * torch.randn(N, int(k))
            s = -(y[None] - rho * x[:, None]).square().sum(2) / (2 * (1 - rho ** 2)) + y.square().sum(1)[None] / 2; w += np.log(N) - F.cross_entropy(s, torch.arange(N)).item()
        e.append(w / 300)
    print(N, np.round(e, 2)); ax.plot(dims, e, marker=m, color=c, lw=2, label=f"estimate, N = {N}"); ax.axhline(np.log(N), color=c, ls=":", lw=1.2); ax.text(8.15, np.log(N), f"log {N}", va="center", color=c, fontsize=11, bbox=dict(fc="white", ec="none", pad=2))
ax.set(xlabel="number of linked pairs of variables", ylabel="mutual information (nats)", title="The estimate cannot pass log N"); ax.legend(frameon=False); ax.grid(alpha=.25); save(fig, "topic-1-bound.svg")
