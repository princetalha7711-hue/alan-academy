"""Graphs for Module 4, Topic 2. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn. Same settings as the lesson code."""
import copy, numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)

X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=497, random_state=0, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, train_size=300, random_state=0, stratify=y_rest)
g = torch.Generator().manual_seed(0); chosen = torch.randperm(300, generator=g)[:60]
y_noisy = y_train.clone(); y_noisy[chosen] = torch.randint(0, 10, (60,), generator=g); loss_fn = nn.CrossEntropyLoss()

def run(p=0., wd=0., smooth=0., stop=False, seed=0, epochs=300):
    torch.manual_seed(seed); m = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(p), nn.Linear(256, 10)); torch.manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=.01, weight_decay=wd); tl = nn.CrossEntropyLoss(label_smoothing=smooth); H = []; best = (9e9,)
    for e in range(1, epochs + 1):
        m.train(); opt.zero_grad(); tl(m(X_train), y_noisy).backward(); opt.step(); m.eval()
        with torch.no_grad(): H.append((loss_fn(m(X_train), y_noisy).item(), loss_fn(m(X_val), y_val).item()))
        if H[-1][1] < best[0]: best = (H[-1][1], e, copy.deepcopy(m.state_dict()))
    if stop: m.load_state_dict(best[2])
    with torch.no_grad(): P = m(X_test).softmax(1)
    return m, np.array(H).T, (P.argmax(1) == y_test).float().mean().item() * 100, P.max(1).values.mean().item() * 100, best[1]

# 1. dropout: the full network and two thinned ones
fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.2)); L = [(0, 3), (1, 6), (2, 2)]
for ax, off, t in zip(axs, ((), (1, 2, 5), (0, 3, 4)), ("Evaluation:\nall neurons", "Training,\none batch", "Training,\nnext batch")):
    pos = {(i, j): (x, (j - (n - 1) / 2) * (5 / max(n, 2) if n > 3 else 1.6)) for i, (x, n) in enumerate(L) for j in range(n)}
    for (i, j), a in pos.items():
        for (k, l), b in pos.items():
            if k == i + 1 and not (i == 1 and j in off) and not (k == 1 and l in off): ax.plot((a[0], b[0]), (a[1], b[1]), c=GREY, lw=1, zorder=1)
    for (i, j), (x, yy) in pos.items():
        dead = i == 1 and j in off; ax.plot(x, yy, "o", ms=22, mfc="white" if dead else BLUE, mec=ORANGE if dead else BLUE, mew=2, zorder=2)
        if dead: ax.text(x, yy, "×", ha="center", va="center", color=ORANGE, fontsize=18, weight="bold", zorder=3)
    ax.set_title(t, fontsize=14); ax.set(xlim=(-.3, 2.3), ylim=(-2.7, 2.7)); ax.axis("off")
save(fig, "topic-2-dropout.svg")

# 2. weight decay: validation curves and weights
R = {w: run(wd=w) for w in (0, 1, 10)}; fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, 8.6))
for (w, r), c, ls in zip(R.items(), (ORANGE, GREEN, BLUE), ("--", "-.", "-")): a.plot(range(1, 301), r[1][1], c=c, ls=ls, lw=2.5, label=f"weight_decay={w}"); print(w, r[1][:, -1], r[2])
a.set(title="Validation loss", xlabel="epoch", ylabel="cross-entropy loss", ylim=(0, 2.4)); a.legend(frameon=False)
bins = np.linspace(-1, 1, 61)
for w, c, h in ((10, BLUE, dict(alpha=.6)), (0, ORANGE, dict(histtype="step", lw=2.5))):
    v = R[w][0][0].weight.detach().flatten().numpy(); print(w, "std", v.std(), "outside", (abs(v) > 1).mean()); b.hist(v, bins, color=c, **h, label=f"weight_decay={w}")
b.set(title="Weights of the first layer after training", xlabel="value of the weight", ylabel="number of weights"); b.legend(frameon=False); fig.tight_layout(); save(fig, "topic-2-decay.svg")

# 3. early stopping with a patience of 20
_, H, *_, k = run(); fig, ax = plt.subplots(figsize=(8, 4.8)); n = 80; x = np.arange(1, n + 1); v = H[1]
ax.plot(x, H[0][:n], c=BLUE, lw=2.5, label="training loss"); ax.plot(x, v[:n], c=ORANGE, lw=2.5, ls="--", label="validation loss"); ax.axvspan(k, k + 20, color=PALE)
ax.plot(k, v[k - 1], "o", c=GREEN, ms=11); ax.text(k + 1, 1.75, f"epoch {k}:\nbest, kept", fontsize=12, color=GREEN, weight="bold", ha="left")
ax.axvline(k, c=GREEN, lw=1.5, ls=":"); ax.axvline(k + 20, c=INK, lw=2); ax.text(k + 21, 1.35, f"epoch {k + 20}: stop", fontsize=12, weight="bold")
ax.set(title="Early stopping with a patience of 20", xlabel="epoch", ylabel="cross-entropy loss", ylim=(0, 2.3)); ax.legend(frameon=False, loc="upper right"); save(fig, "topic-2-stopping.svg")

# 4. label smoothing targets for a picture of a 3
fig, axs = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for ax, e, c in zip(axs, (0, .1), (ORANGE, BLUE)):
    t = np.full(10, e / 10); t[3] += 1 - e; ax.bar(range(10), t, color=c); ax.set(title=f"label_smoothing={e}", xlabel="digit", ylim=(0, 1.12)); ax.set_xticks(range(10)); ax.text(3, t[3] + .02, f"{t[3]:.2f}", ha="center", weight="bold"); ax.text(7, t[7] + .03, f"{t[7]:.2f} each", ha="center")
axs[0].set_ylabel("target probability"); fig.tight_layout(); save(fig, "topic-2-smoothing.svg")

# 5. comparison, three starting points each
names = ["nothing", "label smoothing 0.1", "dropout 0.8", "early stopping", "weight decay 10", "dropout 0.5 + decay 3\n+ early stopping"]
S = [[run(seed=s, **k)[2:4] for s in range(3)] for k in ({}, dict(smooth=.1), dict(p=.8), dict(stop=True), dict(wd=10.), dict(p=.5, wd=3., stop=True))]
fig, ax = plt.subplots(figsize=(8.5, 5)); M = [np.mean([q[0] for q in r]) for r in S]; print([np.round(np.mean(r, 0), 1) for r in S])
ax.barh(names[::-1], M[::-1], color=[BLUE] * 5 + [GREY]); ax.set(title="Accuracy on the test set", xlabel="test accuracy (%)", xlim=(0, 100))
for i, (r, m) in enumerate(zip(S[::-1], M[::-1])): ax.plot([q[0] for q in r], [i] * 3, "o", c=INK, ms=5, alpha=.6); ax.text(93, i, f"{m:.1f}%", va="center", weight="bold")
save(fig, "topic-2-compare.svg")
