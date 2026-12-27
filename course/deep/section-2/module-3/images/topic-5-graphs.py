"""Graphs for Topic 5. Noise: a made-up loss with made-up noise. Digits: Alpaydin and Kaynak, UCI, CC BY 4.0, as shipped with scikit-learn."""
import math, numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)

# 1. noise keeps a constant rate from settling. loss = w²/2, gradient = w + noise; mean of 1,000 runs
N = 300; noise = np.random.default_rng(1).normal(0, 1, (N, 1000)); half = lambda t: .5 * (1 + math.cos(math.pi * t / N))
fig, ax = plt.subplots(figsize=(8.4, 4.8))
for lab, f, c, s in (("constant 0.3", lambda t: .3, ORANGE, ":"), ("constant 0.01", lambda t: .01, GREY, "--"), ("cosine, from 0.3 to 0", lambda t: .3 * half(t), BLUE, "-")):
    w, h = np.full(1000, 6.), []
    for t in range(N): h.append(np.abs(w).mean()); w = w - f(t) * (w + noise[t])
    ax.plot(h, s, color=c, lw=2.2, label=lab); print(lab, "mean distance at the end:", round(float(h[-1]), 3))
ax.set(title="Large steps arrive early but never settle", xlabel="step", ylabel="average distance from the best weight", ylim=(0, 6.2)); ax.legend(frameon=False, fontsize=12); save(fig, "topic-5-noise.svg")

# 2. the shapes
fig, axs = plt.subplots(2, 2, figsize=(9, 6.6), sharex=True, sharey=True); t = np.arange(101)
cosine = lambda x, T=100: .05 * (1 + np.cos(np.pi * x / T))
for ax, name, v in zip(axs.flat, ("Constant", "Step: ÷ 10 at 50 and 75", "Cosine", "Warm-up, then cosine"), (np.full(101, .1), np.where(t < 50, .1, np.where(t < 75, .01, .001)), cosine(t), np.where(t < 10, .1 * (t + 1) / 10, cosine(t - 10, 90)))):
    ax.plot(t, v, color=BLUE, lw=2.8, drawstyle="steps-post" if name[0] == "S" else "default"); ax.set_title(name, fontsize=13.5); ax.set_ylim(0, .112); ax.grid(alpha=.25)
for ax in axs[1]: ax.set_xlabel("epoch")
for ax in axs[:, 0]: ax.set_ylabel("learning rate")
fig.tight_layout(); save(fig, "topic-5-shapes.svg")

# digits
X, y = load_digits(return_X_y=True); Xtr, Xva, ytr, yva = train_test_split(X / 16, y, test_size=.25, random_state=0, stratify=y)
Xtr, Xva = (torch.tensor(a, dtype=torch.float32) for a in (Xtr, Xva)); ytr, yva = torch.tensor(ytr), torch.tensor(yva); lossf = nn.CrossEntropyLoss()
def net_(depth): return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), *[l for _ in range(depth - 1) for l in (nn.Linear(64, 64), nn.ReLU())], nn.Linear(64, 10))
def train(make, factor, seed, depth=1, epochs=10):
    torch.manual_seed(seed); net = net_(depth); opt = make(net.parameters()); n = len(torch.arange(len(Xtr)).split(64)) * epochs
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: factor(t / n))
    for _ in range(epochs):
        for b in torch.randperm(len(Xtr)).split(64): loss = lossf(net(Xtr[b]), ytr[b]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad(): return (net(Xva).argmax(1) == yva).float().mean().item() * 100
cosf = lambda u: .5 * (1 + math.cos(math.pi * u)); O = torch.optim

# 3. constant against cosine at four starting rates, five seeds
fig, ax = plt.subplots(figsize=(8.4, 4.8)); rates = (.03, .1, .3, .5)
for k, (lab, f, c, mk) in enumerate((("constant", lambda u: 1., ORANGE, "s"), ("cosine", cosf, BLUE, "o"))):
    for i, r in enumerate(rates):
        a = [train(lambda p: O.SGD(p, lr=r, momentum=.9), f, s) for s in range(5)]; x = i + (k - .5) * .3; print(lab, r, np.round(a, 1), round(float(np.mean(a)), 1))
        ax.plot([x] * 5, a, mk, color=c, alpha=.45, ms=7, label=lab if i == 0 else None); ax.plot([x - .11, x + .11], [np.mean(a)] * 2, color=c, lw=3.5)
ax.set_xticks(range(4), rates); ax.set(title="Constant or cosine? It depends on the start", xlabel="starting learning rate", ylabel="validation accuracy (%)", ylim=(65, 100)); ax.legend(frameon=False, loc="lower left"); ax.grid(axis="y", alpha=.25); save(fig, "topic-5-results.svg")

# 4. warm-up in a deeper network with AdamW, ten seeds
fig, ax = plt.subplots(figsize=(8.4, 4.6)); warm = lambda W: (lambda u: min(1, (u + 1e-3) / W) * cosf(u)) if W else cosf
for i, (r, W) in enumerate(((.1, 0), (.1, .1), (.1, .2), (.03, 0), (.03, .1), (.03, .2))):
    a = [train(lambda p: O.AdamW(p, lr=r), warm(W), s, depth=4) for s in range(10)]; x = i + (i > 2) * .6; c = ORANGE if r == .1 else BLUE; print("AdamW", r, "warm-up", W, np.round(a), round(float(np.mean(a)), 1))
    ax.plot([x] * 10, a, "o" if r == .03 else "s", color=c, alpha=.45, ms=7); ax.plot([x - .22, x + .22], [np.mean(a)] * 2, color=c, lw=3.5)
ax.set_xticks([0, 1, 2, 3.6, 4.6, 5.6], ["none", "10%", "20%"] * 2); ax.set(title="Warm-up rescues a rate that is too bold", xlabel="share of training used for warm-up", ylabel="validation accuracy (%)", ylim=(0, 104)); ax.text(1, 22, "peak rate 0.1", color=ORANGE, ha="center", weight="bold"); ax.text(4.6, 22, "peak rate 0.03", color=BLUE, ha="center", weight="bold"); ax.grid(axis="y", alpha=.25); save(fig, "topic-5-warmup.svg")

# 5. range test
torch.manual_seed(0); net = net_(1); opt = O.SGD(net.parameters(), lr=1e-3, momentum=.9); K = 120; R = np.geomspace(1e-3, 10, K); L = []; k = 0
while k < K:
    for b in torch.randperm(len(Xtr)).split(64):
        if k == K: break
        opt.param_groups[0]["lr"] = float(R[k]); loss = lossf(net(Xtr[b]), ytr[b]); L.append(loss.item()); opt.zero_grad(); loss.backward(); opt.step(); k += 1
fig, ax = plt.subplots(figsize=(8.4, 4.8)); ax.axvspan(.08, .4, color=GREEN, alpha=.15); ax.plot(R, L, color=BLUE, lw=2.2); ax.text(.18, 2.75, "falls fast:\nstart here", ha="center", color=GREEN, weight="bold"); ax.text(.006, 2.55, "too small:\nalmost flat", ha="center", color=GREY, weight="bold"); ax.text(4.2, 1, "too large:\njumps up", ha="center", color=ORANGE, weight="bold")
ax.set(xscale="log", ylim=(0, 3.4), title="A learning rate range test", xlabel="learning rate, raised after every batch", ylabel="training loss of the batch"); save(fig, "topic-5-range.svg"); print([(round(float(r), 4), round(l, 2)) for r, l in zip(R[::8], L[::8])])
