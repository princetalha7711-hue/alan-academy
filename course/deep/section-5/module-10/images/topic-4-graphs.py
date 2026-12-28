"""Graphs for Topic 4. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn, and sums modulo 31.
Every line is a real result of the code below. Takes about three minutes on one processor core."""
import numpy as np, torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from style import *

torch.set_num_threads(1)
D = load_digits(); X = D.data / 16; X = X - X.mean(0); y = D.target; EYE = np.eye(10) - .1

def run(N, n=300, noise=0.0, lam=0.0, seed=0, full=False):
    """The same experiment as in the lesson: N random features, n pictures, smallest or ridge solution."""
    r = np.random.default_rng(seed); p = r.permutation(len(X)); tr, te = p[:n], p[n:n + 1000]
    lab = y[tr].copy(); k = int(noise * n); f = r.choice(n, k, replace=False); lab[f] = (lab[f] + r.integers(1, 10, k)) % 10
    W = r.normal(size=(64, N)) / np.sqrt(N); A, B = np.maximum(X[tr] @ W, 0), np.maximum(X[te] @ W, 0)
    if lam: U, S, V = np.linalg.svd(A, full_matrices=False); w = V.T @ ((S / (S**2 + lam))[:, None] * (U.T @ EYE[lab]))
    else: w = np.linalg.pinv(A, rcond=1e-10) @ EYE[lab]
    if full: return w, W
    return ((A @ w).argmax(1) != lab).mean(), ((B @ w).argmax(1) != y[te]).mean(), np.linalg.norm(w)

NS = [10, 30, 60, 100, 150, 200, 250, 300, 350, 400, 600, 1000, 3000, 10000]
def sweep(**k): return np.array([np.mean([run(N, seed=s, **k) for s in range(5)], 0) for N in NS])
def features(ax):
    ax.set_xscale("log"); ax.set_xticks([10, 30, 100, 300, 1000, 10000]); ax.set_xticklabels(["10", "30", "100", "300", "1,000", "10,000"]); ax.minorticks_off()

# 1. bias and variance, measured with 30 training sets of 300 pictures and one fixed set of 500 test pictures
r = np.random.default_rng(99); q = r.permutation(len(X)); te, pool = q[:500], q[500:]; bias, var = [], []
for N in NS[:-1]:
    P = []
    for s in range(30):
        r = np.random.default_rng(s); tr = r.choice(pool, 300, replace=False); W = r.normal(size=(64, N)) / np.sqrt(N)
        P.append(np.maximum(X[te] @ W, 0) @ (np.linalg.pinv(np.maximum(X[tr] @ W, 0), rcond=1e-10) @ EYE[y[tr]]))
    P = np.array(P); v = P.var(0, ddof=1).sum(1).mean(); var.append(v); bias.append(((P.mean(0) - EYE[y[te]])**2).sum(1).mean() - v / 30)  # the mean of 30 still holds v/30 of variance
print("bias2", dict(zip(NS, np.round(bias, 3)))); print("var", dict(zip(NS, np.round(var, 3))))
bias[NS.index(300)] = np.nan  # with so much variance, 30 runs cannot measure the bias here
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.plot(NS[:-1], bias, "-o", c=BLUE, label="squared bias"); ax.plot(NS[:-1], var, "--s", c=ORANGE, label="variance")
features(ax); ax.set_xticks([10, 30, 100, 300, 1000, 3000]); ax.set_xticklabels(["10", "30", "100", "300", "1,000", "3,000"]); ax.set_yscale("log")
ax.axvline(300, c=GREY, ls=":"); ax.text(320, ax.get_ylim()[1] * .55, "300 features for\n300 pictures", color=GREY, fontsize=11.5, va="top")
ax.set(title="Bias and variance, measured", xlabel="number of features N", ylabel="part of the squared error"); ax.legend(frameon=False, loc="upper left"); save(fig, "topic-4-bias.svg")

# 2. double descent and the size of the weights
c, d = sweep(), sweep(noise=.15); print("clean\n", np.round(c, 3), "\nnoisy\n", np.round(d, 3))
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8.4), sharex=True)
a.plot(NS, d[:, 1] * 100, "-s", c=ORANGE, label="test, 15% wrong labels"); a.plot(NS, c[:, 1] * 100, "-o", c=BLUE, label="test, clean labels"); a.plot(NS, c[:, 0] * 100, ":", c=GREY, lw=2.5, label="training, clean labels")
a.set(title="Double descent with 300 training pictures", ylabel="error (%)", ylim=(-2, 100)); a.legend(frameon=False, fontsize=11.5)
b.plot(NS, d[:, 2], "-s", c=ORANGE); b.plot(NS, c[:, 2], "-o", c=BLUE); b.set_yscale("log"); b.set(title="Size of the learned weights", xlabel="number of features N", ylabel="norm of the weights")
for q in (a, b): q.axvline(300, c=INK, ls="--", lw=1)
features(b); fig.tight_layout(); save(fig, "topic-4-double.svg")

# 3. the same models with weight decay
fig, ax = plt.subplots(figsize=(8, 4.8))
for lam, st, col in ((0, "-s", ORANGE), (.1, "--^", GREEN), (1, "-o", BLUE)):
    e = d if lam == 0 else sweep(noise=.15, lam=lam); print("lam", lam, np.round(e[:, 1], 3)); ax.plot(NS, e[:, 1] * 100, st, c=col, label=f"λ = {lam}")
ax.axvline(300, c=INK, ls="--", lw=1); features(ax); ax.set(title="Weight decay removes the peak", xlabel="number of features N", ylabel="test error (%)", ylim=(0, 100)); ax.legend(frameon=False); save(fig, "topic-4-ridge.svg")

# 4. a trained network: 400 pictures, 20% wrong labels, Adam, 3,000 steps with all pictures
XT, YT = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
def net(w, seed, n=400, steps=3000, early=30):
    g = torch.Generator().manual_seed(seed); p = torch.randperm(len(XT), generator=g); a, b = p[:n], p[n:]
    lab = YT[a].clone(); k = n // 5; lab[:k] = (lab[:k] + torch.randint(1, 10, (k,), generator=g)) % 10; torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(64, w), torch.nn.ReLU(), torch.nn.Linear(w, 10)); o = torch.optim.Adam(m.parameters(), lr=.01); out = []
    for i in range(steps + 1):
        if i in (early, steps):
            with torch.no_grad(): z = m(XT[b]); out += [(m(XT[a]).argmax(1) != lab).float().mean().item(), (z.argmax(1) != YT[b]).float().mean().item(), F.cross_entropy(z, YT[b]).item()]
        l = F.cross_entropy(m(XT[a]), lab); o.zero_grad(); l.backward(); o.step()
    return out
WS = [1, 2, 3, 4, 5, 6, 8, 10, 14, 20, 32, 64, 128, 256]; R = np.array([np.mean([net(w, s) for s in range(4)], 0) for w in WS]); print("net\n", np.c_[WS, np.round(R, 3)])
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8.4), sharex=True)
a.plot(WS, R[:, 4] * 100, "-s", c=ORANGE, label="test, after 3,000 steps"); a.plot(WS, R[:, 1] * 100, "--^", c=GREEN, label="test, stopped after 30 steps"); a.plot(WS, R[:, 3] * 100, ":", c=GREY, lw=2.5, label="training, after 3,000 steps")
a.set(title="A trained network, 20% wrong labels", ylabel="error (%)", ylim=(-2, 88)); a.legend(frameon=False, fontsize=11.5)
b.plot(WS, R[:, 5], "-s", c=ORANGE); b.plot(WS, R[:, 2], "--^", c=GREEN); b.set(title="The loss shows the peak more clearly", xlabel="hidden neurons", ylabel="test loss", ylim=(0, None))
b.set_xscale("log"); b.set_xticks([1, 2, 4, 8, 20, 64, 256]); b.set_xticklabels([1, 2, 4, 8, 20, 64, 256]); b.minorticks_off(); fig.tight_layout(); save(fig, "topic-4-network.svg")

# 5. late generalisation on sums modulo 31
def grok(wd, steps=6000, P=31):
    torch.manual_seed(0); a, b = torch.cartesian_prod(torch.arange(P), torch.arange(P)).T
    Z = torch.cat([F.one_hot(a, P), F.one_hot(b, P)], 1).float(); t = (a + b) % P; p = torch.randperm(P * P); tr, te = p[:576], p[576:]
    m = torch.nn.Sequential(torch.nn.Linear(2 * P, 256), torch.nn.ReLU(), torch.nn.Linear(256, P)); o = torch.optim.AdamW(m.parameters(), lr=.003, weight_decay=wd); out = []
    for i in range(steps + 1):
        if i in (1, 3, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400) or i % 500 == 0 and i:
            with torch.no_grad(): out.append((i, *[(m(Z[s]).argmax(1) == t[s]).float().mean().item() * 100 for s in (tr, te)]))
        l = F.cross_entropy(m(Z[tr]), t[tr]); o.zero_grad(); l.backward(); o.step()
    return np.array(out)
fig, axs = plt.subplots(2, 1, figsize=(8, 7.6), sharex=True)
for ax, wd, t in zip(axs, (1.0, 0.0), ("Weight decay 1: test accuracy rises late", "No weight decay: no rise in 6,000 steps")):
    g = grok(wd); print(wd, np.round(g, 1).tolist()); ax.plot(g[:, 0], g[:, 1], "--", c=GREY, lw=2.5, label="training"); ax.plot(g[:, 0], g[:, 2], "-o", c=BLUE, ms=5, label="test"); ax.set(title=t, ylabel="accuracy (%)", ylim=(-4, 104)); ax.set_xscale("log")
axs[0].legend(frameon=False); axs[1].set_xlabel("training steps (each step of the scale is ten times more)"); axs[1].set_xticks([1, 10, 100, 1000, 6000]); axs[1].set_xticklabels(["1", "10", "100", "1,000", "6,000"]); axs[1].minorticks_off(); fig.tight_layout(); save(fig, "topic-4-grok.svg")
