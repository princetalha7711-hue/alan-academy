"""Graphs for Topic 2. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import copy
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)
d = load_digits(); X = torch.tensor(d.data / 16, dtype=torch.float32); Y = torch.tensor(d.target)
Xa, Xt, Ya, Yt = train_test_split(X, Y, test_size=600, random_state=0, stratify=Y)
def net(a, s=0): torch.manual_seed(s); return nn.Sequential(nn.Linear(64, a), nn.ReLU(), nn.Linear(a, a), nn.ReLU(), nn.Linear(a, 10))
def fit(m, steps, lr=2e-3, loss=None, n=len(Xa)):
    g = torch.Generator().manual_seed(0); o = torch.optim.AdamW(m.parameters(), lr)
    for _ in range(steps):
        j = torch.randint(0, n, (128,), generator=g); l = loss(m, j) if loss else F.cross_entropy(m(Xa[j]), Ya[j]); o.zero_grad(); l.backward(); o.step()
    return m
acc = lambda m: 100 * (m(Xt).argmax(1) == Yt).float().mean().item()
teachers = [fit(net(256, s), 400) for s in range(3)]; print("teachers", [acc(t) for t in teachers])

# 1. what quantisation does to numbers
fig, ax = plt.subplots(figsize=(9, 4.4)); lo, hi, n = -.8, 2.2, 15; S = (hi - lo) / n; Z = round(-lo / S)
ax.plot([lo, hi], [2, 2], color=INK, lw=1.5); ax.plot([0, n], [0, 0], color="none")
f = lambda q: lo + (hi - lo) * q / n
for q in range(n + 1): ax.plot([f(q)] * 2, [-.06, .06], color=BLUE, lw=2); ax.text(f(q), -.2, q, ha="center", va="top", fontsize=11, color=INK)
for r, c in ((-.8, GREY), (0., GREEN), (.55, ORANGE), (1.33, ORANGE), (2.2, GREY)):
    q = round(r / S) + Z; ax.annotate("", (f(q), .1), (r, 1.94), arrowprops=dict(arrowstyle="->", color=c, lw=2)); ax.plot(r, 2, "o", color=c, ms=8)
    ax.text(r, 2.12, f"{r:g}", ha="center", fontsize=12, color=INK); print(r, q, S * (q - Z))
ax.text(.7, -.62, f"stored whole numbers 0 to 15 (4 bits), scale S = {S:.1f}, zero point Z = {Z}", ha="center", fontsize=12, color=INK); ax.text(.7, 2.45, "real numbers", ha="center", fontsize=12, color=INK)
ax.set(ylim=(-.8, 2.7), xlim=(-.95, 2.35)); ax.axis("off"); ax.set_title("Every real number moves to the nearest step"); save(fig, "topic-2-grid.svg")

# 2. accuracy against bits
def q(w, b, per):
    n = 2 ** (b - 1) - 1; s = (w.abs().amax(1, keepdim=True) if per else w.abs().max()) / n; return (w / s).round().clamp(-n, n) * s
def quant(m, b, per):
    c = copy.deepcopy(m)
    with torch.no_grad():
        for l in c:
            if isinstance(l, nn.Linear): l.weight.copy_(q(l.weight, b, per))
    return c
def uneven(m):
    c = copy.deepcopy(m); g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for i in (0, 2): k = 10 ** (2 * torch.rand(256, generator=g) - 1); c[i].weight *= k[:, None]; c[i].bias *= k; c[i + 2].weight /= k
    return c
B = [2, 3, 4, 5, 6, 8]; fig, ax = plt.subplots(figsize=(8.8, 4.9)); odd = [uneven(t) for t in teachers]
for lab, M, per, c, mk, ls in (("one scale for each neuron, original network", teachers, 1, GREEN, "^", "-"), ("one scale for each layer, original network", teachers, 0, BLUE, "o", "-"), ("one scale for each layer, neurons rescaled", odd, 0, ORANGE, "s", "--")):
    v = [np.mean([acc(quant(m, b, per)) for m in M]) for b in B]; ax.plot(B, v, mk + ls, color=c, label=lab, lw=2, ms=8); print(lab, np.round(v, 1), "no quant", round(np.mean([acc(m) for m in M]), 1))
ax.set(xlabel="bits for each weight", ylabel="test accuracy in %", ylim=(0, 103), title="Fewer bits, average of 3 networks"); ax.set_xticks(B); ax.legend(frameon=False, fontsize=12, loc="upper center", bbox_to_anchor=(.5, -.15)); save(fig, "topic-2-bits.svg")

# 3. pruning
A = [0, .5, .7, .8, .9, .95, .98]; res = {0: [], 1: []}
for a in A:
    r = {0: [], 1: []}
    for t in teachers:
        for ft in (0, 1):
            c = copy.deepcopy(t)
            if a: prune.global_unstructured([(l, "weight") for l in c if isinstance(l, nn.Linear)], prune.L1Unstructured, amount=a)
            if ft: fit(c, 200, 1e-3)
            r[ft].append(acc(c))
    for k in r: res[k].append(np.mean(r[k]))
print({k: np.round(v, 1) for k, v in res.items()})
fig, ax = plt.subplots(figsize=(8.8, 4.8)); p = [100 * a for a in A]
ax.plot(p, res[1], "o-", color=BLUE, lw=2, ms=8, label="with 200 steps of training afterwards"); ax.plot(p, res[0], "s--", color=ORANGE, lw=2, ms=8, label="weights only removed")
ax.set(xlabel="share of weights set to zero, in %", ylabel="test accuracy in %", ylim=(0, 103), title="Pruning needs a second training"); ax.legend(frameon=False, loc="lower left"); save(fig, "topic-2-prune.svg")

# 4. soft targets
z = teachers[0](Xt).detach(); P4 = F.softmax(z / 4, 1); i = int(torch.where(z.argmax(1) == Yt, P4.topk(2, 1).values[:, 1], 0).argmax()); print("picture", i, "digit", int(Yt[i]))
fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.7), gridspec_kw=dict(width_ratios=[1, 1.5, 1.5])); ax[0].imshow(Xt[i].reshape(8, 8), cmap="gray_r"); ax[0].axis("off"); ax[0].set_title(f"label: {int(Yt[i])}")
for a, T, c in ((ax[1], 1, GREY), (ax[2], 4, ORANGE)):
    pr = F.softmax(z[i] / T, 0).numpy(); a.bar(range(10), pr, color=c); a.set(title=f"teacher, T = {T}", xlabel="digit", ylim=(0, 1.05), xticks=range(10)); print(T, np.round(pr, 3))
ax[1].set_ylabel("probability"); fig.tight_layout(); save(fig, "topic-2-soft.svg")

# 5. distillation with few pictures
def small(s): torch.manual_seed(s); return nn.Sequential(nn.Linear(64, 24), nn.ReLU(), nn.Linear(24, 10))
L = teachers[0](Xa).detach()
def kd(T): return lambda m, j: T * T * F.kl_div(F.log_softmax(m(Xa[j]) / T, 1), F.softmax(L[j] / T, 1), reduction="batchmean")
names = ["100 labels", "teacher, T = 1", "teacher, T = 2", "teacher, T = 4", "teacher, T = 8"]; R = [[acc(fit(small(s), 500, loss=l, n=100)) for s in range(5)] for l in (None, kd(1), kd(2), kd(4), kd(8))]
R.append([acc(fit(small(s), 500)) for s in range(5)]); names.append("all 1,197\nlabels")
fig, ax = plt.subplots(figsize=(8.8, 4.8)); m = [np.mean(r) for r in R]; ax.bar(range(6), m, yerr=[np.std(r, ddof=1) for r in R], capsize=5, color=[GREY] + [BLUE] * 4 + [GREY]); print(np.round(m, 1), [round(np.std(r, ddof=1), 1) for r in R])
for k, v in enumerate(m): ax.text(k, v - 6, f"{v:.1f}", ha="center", color="white", weight="bold")
ax.set_xticks(range(6), [n.replace(", ", ",\n") for n in names], fontsize=11.5); ax.set(ylabel="test accuracy in %", ylim=(0, 105), title="A small student with 100 pictures, 5 runs"); save(fig, "topic-2-distil.svg")
