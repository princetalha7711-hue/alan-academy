"""Graphs for Module 4, Topic 1. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn.
The random numbers and the patients in the leakage graph are made up. Same settings as the lesson code."""
import numpy as np, torch
from torch import nn
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_digits
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from style import *
torch.set_num_threads(1)

X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=497, random_state=0, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, train_size=300, random_state=0, stratify=y_rest)
g = torch.Generator().manual_seed(0); chosen = torch.randperm(300, generator=g)[:60]
y_noisy = y_train.clone(); y_noisy[chosen] = torch.randint(0, 10, (60,), generator=g); loss_fn = nn.CrossEntropyLoss()

def net(i, h, o, seed=0): torch.manual_seed(seed); return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))
def acc(m, a, b): return (m(a).argmax(1) == b).float().mean().item()
def fit(m, a, b, va, vb, epochs=300):
    opt = torch.optim.Adam(m.parameters(), lr=.01); H = []
    for _ in range(epochs):
        opt.zero_grad(); loss_fn(m(a), b).backward(); opt.step()
        with torch.no_grad(): H.append((loss_fn(m(a), b).item(), loss_fn(m(va), vb).item()))
    return np.array(H).T

# 1. three sizes, two curves each
fig, axs = plt.subplots(3, 1, figsize=(7.5, 11), sharex=True)
for ax, (h, t) in zip(axs, ((2, "2 hidden neurons: underfitting"), (16, "16 hidden neurons: overfitting"), (256, "256 hidden neurons: faster overfitting"))):
    a, b = fit(net(64, h, 10), X_train, y_noisy, X_val, y_val); x = np.arange(1, 301); k = b.argmin()
    ax.plot(x, a, c=BLUE, lw=2.5, label="training loss"); ax.plot(x, b, c=ORANGE, lw=2.5, ls="--", label="validation loss")
    ax.plot(k + 1, b[k], "o", c=GREEN, ms=10, label="lowest validation loss"); ax.set(title=t, ylabel="cross-entropy loss", ylim=(0, 2.5))
    print(h, k + 1, a[k], b[k], a[-1], b[-1])
axs[0].legend(frameon=False, loc="lower left"); axs[2].set_xlabel("epoch"); fig.tight_layout(); save(fig, "topic-1-curves.svg")

# 2. size of the network, mean of three seeds
sizes = (1, 2, 4, 8, 16, 32, 64, 128, 256); R = np.array([[fit(net(64, h, 10, s), X_train, y_noisy, X_val, y_val)[:, -1] for s in range(3)] for h in sizes]).mean(1); print(R.round(2))
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.plot(sizes, R[:, 0], "o-", c=BLUE, lw=2.5, label="training loss"); ax.plot(sizes, R[:, 1], "s--", c=ORANGE, lw=2.5, label="validation loss")
ax.set_xscale("log", base=2); ax.set_xticks(sizes, [str(s) for s in sizes]); ax.minorticks_off(); ax.set(title="Loss after 300 epochs, by network size", xlabel="hidden neurons", ylabel="cross-entropy loss", ylim=(0, None)); ax.legend(frameon=False); save(fig, "topic-1-size.svg")

# 3. the two orders of work
fig, ax = plt.subplots(figsize=(9, 5.2))
def box(x, yy, s, c, ec): ax.add_patch(FancyBboxPatch((x, yy), 2.3, 1.1, boxstyle="round,pad=.05", fc=c, ec=ec, lw=2)); ax.text(x + 1.15, yy + .55, s, ha="center", va="center", fontsize=12, color=INK)
for yy, T, S, c, ec in ((3, "Leaks: the test rows help to prepare the data", ("All rows", "Prepare with\nall rows", "Split", "Test score\ntoo good"), "#FFF1E6", ORANGE), (.4, "Clean: the test rows stay locked away", ("All rows", "Split", "Prepare with\ntraining rows\nonly", "Test score\nhonest"), "#E7F6EC", GREEN)):
    ax.text(0, yy + 1.5, T, weight="bold", color=INK, fontsize=14)
    for i, s in enumerate(S):
        box(i * 3, yy, s, c, ec)
        if i < 3: ax.annotate("", (i * 3 + 2.92, yy + .55), (i * 3 + 2.38, yy + .55), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
ax.set(xlim=(-.2, 11.6), ylim=(.1, 5)); ax.axis("off"); save(fig, "topic-1-order.svg")

# 4. what leakage does to the score, five random splits
def score(F, T, tr, te, h):
    F = torch.tensor(F, dtype=torch.float32); T = torch.tensor(T); m = net(F.shape[1], h, 2); fit(m, F[tr], T[tr], F[te], T[te], 100); return acc(m, F[te], T[te]) * 100
rng = np.random.default_rng(0); A = rng.normal(size=(200, 5000)); b = rng.integers(0, 2, 200); sel = [[], []]; grp = [[], []]
for s in range(5):
    tr, te = train_test_split(np.arange(200), test_size=100, random_state=s)
    sel[0].append(score(SelectKBest(k=20).fit(A, b).transform(A), b, tr, te, 16)); sel[1].append(score(SelectKBest(k=20).fit(A[tr], b[tr]).transform(A), b, tr, te, 16))
rng = np.random.default_rng(0); patient = np.repeat(np.arange(60), 10); body = rng.normal(size=(60, 20)); ill = rng.permutation(np.repeat([0, 1], 30)); S = body[patient] + .3 * rng.normal(size=(600, 20)); t = ill[patient]
for s in range(5):
    grp[0].append(score(S, t, *train_test_split(np.arange(600), test_size=.3, random_state=s), 64)); grp[1].append(score(S, t, *next(GroupShuffleSplit(1, test_size=.3, random_state=s).split(S, t, groups=patient)), 64))
M = [np.mean(v) for v in (*sel, *grp)]; print([np.round(v, 1) for v in (*sel, *grp)], M)
fig, ax = plt.subplots(figsize=(8, 4.8)); xs = [0, 1, 2.6, 3.6]
bars = ax.bar(xs, M, .8, color=[ORANGE, GREEN, ORANGE, GREEN]); [q.set_hatch("//") for q in (bars[0], bars[2])]
for x, v, pts in zip(xs, M, (*sel, *grp)): ax.plot([x] * 5, pts, "o", c=INK, ms=5, alpha=.6); ax.text(x, 103, f"{v:.1f}%", ha="center", weight="bold")
ax.axhline(50, c=GREY, ls=":", lw=2)
ax.set_xticks(xs, ["chosen on\nall rows", "chosen on\ntraining rows", "patients\nmixed", "patients\nkept apart"], fontsize=11); ax.set(ylim=(0, 112), ylabel="test accuracy (%)", title="Same data, with and without leakage"); save(fig, "topic-1-leakage.svg")
