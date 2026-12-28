"""Graphs for Topic 3. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn, and simulated requests."""
import numpy as np, torch
from matplotlib.patches import FancyBboxPatch
from torch import nn
import torch.nn.functional as F
from scipy.stats import ks_2samp
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)

# 1. the loop around a model
fig, ax = plt.subplots(figsize=(9, 5)); W, H = 2.5, 1.05
B = {"request": (0, 3.2, "request"), "check": (3.2, 3.2, "check input,\nprepare it"), "model": (6.4, 3.2, "model\nversion 7"), "log": (6.4, 1.2, "log input, answer,\nversion, time"), "watch": (3.2, 1.2, "watch: speed, errors,\ndrift, quality"), "act": (0, 1.2, "act: roll back,\nrepair, retrain")}
for k, (x, y, t) in B.items():
    c = ORANGE if k in ("watch", "act") else BLUE; ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=.06", fc="#FFF4DC" if c == ORANGE else PALE, ec=c, lw=2)); ax.text(x + W / 2, y + H / 2, t, ha="center", va="center", fontsize=11.5, color=INK)
def arrow(a, b, **k): ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", lw=2, color=INK, **k))
arrow((2.6, 3.72), (3.1, 3.72)); arrow((5.8, 3.72), (6.3, 3.72)); arrow((7.65, 3.1), (7.65, 2.36)); arrow((6.3, 1.72), (5.8, 1.72)); arrow((3.1, 1.72), (2.6, 1.72))
ax.text(4.45, .1, "true labels, days or months later", ha="center", fontsize=11.5, color=INK, bbox=dict(boxstyle="round,pad=.35", fc="white", ec=GREY, ls="--")); arrow((4.45, .42), (4.45, 1.1))
arrow((1.25, 2.36), (6.6, 3.1)); ax.text(1.75, 2.88, "new version", ha="center", fontsize=11, color=INK)
ax.set(xlim=(-.2, 9.1), ylim=(-.25, 4.5)); ax.axis("off"); ax.set_title("A model in use is a loop, not an end point"); save(fig, "topic-3-loop.svg")

# 2. waiting time against load: simulation of one server, random arrivals, exponential work of 20 ms on average
rng = np.random.default_rng(0); s = .020; R = [.1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .95]; p50, p99, mean = [], [], []
for r in R:
    n = 400_000; gap = rng.exponential(s / r, n); w = rng.exponential(s, n); free = 0.; t = np.cumsum(gap); out = np.empty(n)
    for i in range(n): free = max(free, t[i]) + w[i]; out[i] = free - t[i]
    out = out[20_000:] * 1000; p50.append(np.median(out)); p99.append(np.quantile(out, .99)); mean.append(out.mean())
print(dict(zip(R, zip(np.round(mean), np.round(p50), np.round(p99)))))
fig, ax = plt.subplots(figsize=(8.8, 4.8)); q = [100 * r for r in R]
ax.plot(q, p99, "s-", color=ORANGE, lw=2, label="99% are faster than this"); ax.plot(q, mean, "o-", color=BLUE, lw=2, label="average"); ax.plot(np.linspace(5, 96, 100), 20 / (1 - np.linspace(.05, .96, 100)), ":", color=INK, lw=2, label="formula 20 / (1 − load)")
ax.set(xlabel="load of the server in %", ylabel="time to the answer in ms", ylim=(0, 1200), title="Simulated: waiting explodes near full load"); ax.legend(frameon=False); save(fig, "topic-3-queue.svg")

# 3. batching: work time a + b * size, at most M requests together, start as soon as the server is free
a, b = 8, .5
def serve(rate, M, n=60_000):
    t = np.cumsum(rng.exponential(1000 / rate, n)); free, i, L = 0., 0, []
    while i < n:
        start = max(free, t[i]); j = min(np.searchsorted(t, start, "right"), i + M); free = start + a + b * (j - i); L.append(free - t[i:j]); i = j
        if free - t[min(i, n - 1)] > 3000: return np.nan
    return np.quantile(np.concatenate(L)[n // 10:], .99)
fig, ax = plt.subplots(figsize=(8.8, 4.8)); rates = [20, 40, 60, 80, 100, 110, 150, 200, 300, 400, 500, 600, 640, 700, 900, 1100, 1300]
for M, c, mk in ((1, GREY, "o"), (8, BLUE, "s"), (32, ORANGE, "^")):
    v = [serve(r, M) if r < .97 * 1000 * M / (a + b * M) else np.nan for r in rates]; ax.plot(rates, v, mk + "-", color=c, lw=2, label=f"up to {M} together, limit {1000 * M / (a + b * M):,.0f} a second"); print(M, 1000 * M / (a + b * M), dict(zip(rates, np.round(v))))
ax.set_xscale("log"); ax.set_xticks([20, 50, 100, 200, 500, 1000], ["20", "50", "100", "200", "500", "1,000"]); ax.minorticks_off()
ax.set(xlabel="requests each second", ylabel="99% are faster than, in ms", ylim=(0, 330), title="Simulated: one batch takes 8 ms + 0.5 ms each"); ax.legend(frameon=False, fontsize=12, loc="upper center", bbox_to_anchor=(.5, -.15)); save(fig, "topic-3-batching.svg")

# 4. drift over 30 days
d = load_digits(); X = torch.tensor(d.data / 16, dtype=torch.float32); Y = torch.tensor(d.target)
Xa, Xt, Ya, Yt = train_test_split(X, Y, test_size=900, random_state=0, stratify=Y); Xr, Xl, Yr, Yl = Xt[:400], Xt[400:], Yt[:400], Yt[400:]
torch.manual_seed(0); m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)); o = torch.optim.AdamW(m.parameters(), 3e-3)
for _ in range(400): j = torch.randint(0, len(Xa), (128,)); l = F.cross_entropy(m(Xa[j]), Ya[j]); o.zero_grad(); l.backward(); o.step()
conf = lambda x: F.softmax(m(x), 1).max(1).values.detach().numpy(); ref = conf(Xr); g = np.random.default_rng(0)
limit = np.quantile([ks_2samp(g.choice(ref, 200), g.choice(ref, 200)).statistic for _ in range(4000)], .999); D, A = [], []
for day in range(1, 31):
    i = torch.from_numpy(g.choice(len(Xl), 200, replace=False)); x = Xl[i]
    if 11 <= day <= 20: x = x * .6
    if day > 20: x = x.reshape(-1, 8, 8).roll(1, 2).flatten(1)
    D.append(ks_2samp(ref, conf(x)).statistic); A.append(100 * (m(x).argmax(1) == Yl[i]).float().mean().item())
print("limit", limit, np.round(D, 2), np.round(A, 1)); D, A = np.array(D), np.array(A); print([(round(A[i].mean(), 1), round(D[i].mean(), 2)) for i in (slice(0, 10), slice(10, 20), slice(20, 30))])
fig, ax = plt.subplots(2, 1, figsize=(8.8, 6), sharex=True); t = np.arange(1, 31)
ax[0].plot(t, D, "o-", color=BLUE); ax[0].axhline(limit, color=INK, ls="--"); ax[0].text(1, limit + .02, "alarm limit", fontsize=11.5, color=INK); ax[0].set(ylabel="KS distance of\nthe confidence", ylim=(0, .75), title="An alarm says different, not worse")
ax[1].plot(t, A, "s-", color=ORANGE); ax[1].set(ylabel="accuracy in %\n(needs labels)", xlabel="day, 200 pictures each", ylim=(0, 103))
for z in ax:
    z.axvspan(10.5, 20.5, color=GREY, alpha=.15, lw=0); z.axvspan(20.5, 30.5, color=ORANGE, alpha=.15, lw=0)
for x0, s_ in ((5.5, "normal"), (15.5, "paler strokes"), (25.5, "moved by one pixel")): ax[1].text(x0, 12, s_, ha="center", fontsize=12, color=INK)
fig.tight_layout(); save(fig, "topic-3-drift.svg")

# 5. many tests and large samples
fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.5)); k = np.arange(1, 101); ax[0].plot(k, 100 * (1 - .95 ** k), color=ORANGE, lw=2.5, label="limit 0.05 for each test"); ax[0].plot(k, 100 * (1 - (1 - .05 / k) ** k), "--", color=BLUE, lw=2.5, label="limit 0.05 / number of tests")
ax[0].set(xlabel="number of tests each day", ylabel="chance of a false alarm in %", ylim=(0, 102), title="Many tests"); ax[0].legend(frameon=False, fontsize=11, loc="center right")
N = [100, 300, 1000, 3000, 10000, 30000]; v = []
for n in N: v.append(100 * np.mean([ks_2samp(g.normal(0, 1, n), g.normal(.05, 1, n)).pvalue < .05 for _ in range(200)]))
print(dict(zip(N, v))); ax[1].plot(N, v, "o-", color=GREEN, lw=2.5); ax[1].set_xscale("log"); ax[1].set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"]); ax[1].minorticks_off(); ax[1].set(xlabel="size of each sample", ylabel="tests that report drift in %", ylim=(0, 102), title="Large samples, tiny shift")
fig.tight_layout(); save(fig, "topic-3-alarms.svg")
