"""Graphs for Topic 5. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn.
The measured graphs are real runs of the function below. Takes about three minutes on one processor core."""
import numpy as np, torch
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch, Polygon
from sklearn.datasets import load_digits
from style import *

torch.set_num_threads(1)
D = load_digits(); X = torch.tensor(D.images / 16, dtype=torch.float32); Y = torch.tensor(D.target)

def run(seed, shift=1, drop=1, decay=1, wide=1, lr=.01, steps=300, n=300):
    """Test accuracy in %. The seed fixes the split, the starting weights and the order, so equal seeds make a pair."""
    g = torch.Generator().manual_seed(seed); p = torch.randperm(len(X), generator=g); tr, te = p[:n], p[n:]
    torch.manual_seed(seed); h = 256 if wide else 64
    m = torch.nn.Sequential(torch.nn.Linear(64, h), torch.nn.ReLU(), torch.nn.Dropout(.3 if drop else 0), torch.nn.Linear(h, 10))
    o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.1 if decay else 0); r = torch.arange(8)
    for _ in range(steps):
        b = torch.randint(0, n, (64,), generator=g); x = X[tr[b]]
        if shift:
            q = F.pad(x, (1, 1, 1, 1)); dx, dy = torch.randint(0, 3, (2, 64), generator=g)
            x = q[torch.arange(64)[:, None, None], dy[:, None, None] + r[None, :, None], dx[:, None, None] + r[None, None, :]]
        l = F.cross_entropy(m(x.flatten(1)), Y[tr[b]]); o.zero_grad(); l.backward(); o.step()
    m.eval()
    with torch.no_grad(): return (m(X[te].flatten(1)).argmax(1) == Y[te]).float().mean().item() * 100

T95 = 2.093  # t value for 20 runs (19 degrees of freedom), 95%
def line(name, a, ref=None):
    s = f"{name:32s} mean {a.mean():.2f} sd {a.std(ddof=1):.2f} +- {T95 * a.std(ddof=1) / len(a)**.5:.2f}"
    if ref is not None: d = a - ref; s += f" | diff {d.mean():+.2f} +- {T95 * d.std(ddof=1) / len(d)**.5:.2f} wins {(d > 0).mean():.2f} ties {(d == 0).mean():.2f}"
    print(s, flush=True)

# 1. parts of a claim
def box(ax, x, y, w, h, t, c=PALE, ec=BLUE, fs=12, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=c, ec=ec, lw=1.6)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, **k)
fig, ax = plt.subplots(figsize=(8, 6.6)); box(ax, 1.5, 5.3, 5, .9, "The claim in one sentence\nX makes Y better by Z, under C", "#FFF4DC", "#C98A00", weight="bold")
for i, (t, u) in enumerate((("Evidence", "Which table or graph shows it?\nHow many runs? What spread?"), ("Comparison", "Better than what?\nSame data, same tuning effort?"), ("Conditions", "Which data, size, budget?\nWhat was not tried?"), ("Other causes", "More parameters, longer training,\na leak, or luck?"))):
    x, y = (.1 if i % 2 == 0 else 4.3), (3.2 if i < 2 else 1.1); box(ax, x, y, 3.6, 1.35, "", PALE if i < 3 else "#FBE9DF", BLUE if i < 3 else ORANGE)
    ax.text(x + 1.8, y + 1.08, t, ha="center", va="center", weight="bold", fontsize=13, color=INK); ax.text(x + 1.8, y + .47, u, ha="center", va="center", fontsize=11, color=INK)
ax.annotate("", (4, 4.75), (4, 5.2), arrowprops=dict(arrowstyle="->", lw=1.8, color=GREY)); box(ax, .6, -.35, 6.8, .8, "Verdict: supported, partly supported, or not shown", "#E7F6EC", GREEN, weight="bold")
ax.annotate("", (4, .52), (4, .98), arrowprops=dict(arrowstyle="->", lw=1.8, color=GREY)); ax.set(xlim=(-.1, 8.1), ylim=(-.6, 6.5)); ax.axis("off"); save(fig, "topic-5-claim.svg")

# 2. ablation, 20 paired runs, two training lengths
S = range(20); V = [("Start: no part", dict(shift=0, drop=0, decay=0, wide=0)), ("All four parts", {}), ("without shifting", dict(shift=0)), ("without dropout", dict(drop=0)), ("without weight decay", dict(decay=0)), ("without extra width", dict(wide=0))]
fig, axs = plt.subplots(2, 1, figsize=(8, 8.6), sharex=True); rng = np.random.default_rng(0)
for ax, st in zip(axs, (300, 1000)):
    R = [np.array([run(s, steps=st, **k) for s in S]) for _, k in V]; print("steps", st)
    for i, ((t, _), a) in enumerate(zip(V, R)):
        line(t, a, R[1]); c = GREY if i == 0 else BLUE if i == 1 else ORANGE; ax.plot(a, i + rng.uniform(-.18, .18, 20), "o", c=c, alpha=.4, ms=5); ax.plot(a.mean(), i, "D", c=c, ms=9, mec=INK); ax.text(98.1, i, f"{a.mean():.1f}", va="center", weight="bold", color=INK)
    ax.axvline(R[1].mean(), c=BLUE, ls=":"); ax.set_yticks(range(6)); ax.set_yticklabels([t for t, _ in V]); ax.invert_yaxis(); ax.set_title(f"{st:,} training steps"); ax.set_xlim(84.5, 99.3)
axs[1].set_xlabel("test accuracy (%); the axis does not start at 0"); fig.tight_layout(); save(fig, "topic-5-ablation.svg")

print("width alone, 1,000 steps:", np.mean([run(s, 0, 0, 0, 1, steps=1000) - run(s, 0, 0, 0, 0, steps=1000) for s in S]).round(2))

# 3. the same method against weaker and stronger baselines
M = np.array([run(s, shift=0) for s in S]); line("method (dropout, decay, width)", M); line("extra width alone", np.array([run(s, 0, 0, 0, 1) for s in S]), M); LR = [.0003, .001, .003, .01, .03]; G, E = [], []
for lr in LR: a = np.array([run(s, 0, 0, 0, 0, lr=lr) for s in S]); line(f"baseline lr {lr}", a, M); d = M - a; G.append(d.mean()); E.append(T95 * d.std(ddof=1) / 20**.5)
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.bar(range(5), G, yerr=E, color=[ORANGE] * 3 + [BLUE] * 2, ec=INK, capsize=5, width=.62)
for i, g in enumerate(G): ax.text(i, g + E[i] + .3, f"+{g:.1f}", ha="center", weight="bold", color=INK)
ax.set_xticks(range(5)); ax.set_xticklabels(LR); ax.set(title="One method, five different \"gains\"", xlabel="learning rate of the baseline", ylabel="gain of the method (points)", ylim=(0, max(G) + 4)); save(fig, "topic-5-baseline.svg")

# 4. how often k runs name the better version
B = np.array([run(s, shift=0) for s in range(60)]); A = np.array([run(s, 0, 0, 0, 0) for s in range(60)]); print("60 runs: diff", (B - A).mean().round(2), "sd of diff", (B - A).std(ddof=1).round(2), "sd A, B", A.std(ddof=1).round(2), B.std(ddof=1).round(2), "wins", (B > A).mean().round(2), "ties", (B == A).mean().round(2))
K = [1, 2, 3, 5, 10, 20, 30]; pair, free = [], []
for k in K:
    i, j = rng.integers(0, 60, (2, 40000, k)); pair.append((B[i].mean(1) > A[i].mean(1)).mean() * 100); free.append((B[i].mean(1) > A[j].mean(1)).mean() * 100)
print(K, np.round(pair, 1), np.round(free, 1))
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.plot(K, pair, "-o", c=BLUE, label="same splits for both (paired)"); ax.plot(K, free, "--s", c=ORANGE, label="different splits"); ax.axhline(50, c=GREY, ls=":"); ax.text(30, 51.5, "a coin", ha="right", color=GREY, fontsize=11.5)
ax.set(title="Does the comparison name the better one?", xlabel="runs for each version", ylabel="right decision (%)", ylim=(40, 102)); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .18)); save(fig, "topic-5-runs.svg")

# 5. shape of a paper
fig, ax = plt.subplots(figsize=(8, 6.4)); parts = [("Introduction", "What is the question, and why does it matter?", 7.6), ("Related work", "What is known, and what is missing?", 6.6), ("Method", "What exactly was done?", 5.6), ("Experiments", "What happened, compared with what?", 5.6), ("Limits and discussion", "How far does it hold? What else could explain it?", 6.6), ("Conclusion", "What may the reader now believe?", 7.6)]
for i, (t, u, w) in enumerate(parts):
    y = 5 - i; w2 = parts[i + 1][2] if i < 2 else w if i in (2, 3) else (parts[i][2] + 1); wt = w; wb = w2
    if i > 3: wt, wb = w - 1, w
    if i in (2, 3): wb = w
    ax.add_patch(Polygon([(4 - wt / 2, y + .9), (4 + wt / 2, y + .9), (4 + wb / 2, y), (4 - wb / 2, y)], fc=PALE if i not in (2, 3) else "#E7F6EC", ec=BLUE if i not in (2, 3) else GREEN, lw=1.6))
    ax.text(4, y + .63, t, ha="center", va="center", weight="bold", color=INK); ax.text(4, y + .27, u, ha="center", va="center", fontsize=10.5, color=INK)
ax.set(xlim=(0, 8), ylim=(-.15, 6.4), title="A paper: wide, narrow, wide"); ax.axis("off"); save(fig, "topic-5-paper.svg")
