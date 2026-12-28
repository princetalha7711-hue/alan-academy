"""Graphs for Topic 4. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn, with random noise added by us."""
import math
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)
d = load_digits(); rng = np.random.default_rng(0)
X = torch.tensor(d.data / 16 + rng.normal(0, .3, d.data.shape), dtype=torch.float32); Y = torch.tensor(d.target)
Xa, Xr, Ya, Yr = train_test_split(X, Y, train_size=400, random_state=0, stratify=Y)
Xc, Xt, Yc, Yt = train_test_split(Xr, Yr, train_size=600, random_state=0, stratify=Yr)
def fit(seed, p=0., X=Xa, Y=Ya):
    torch.manual_seed(seed); m = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 10)); o = torch.optim.AdamW(m.parameters(), 3e-3)
    for _ in range(600): j = torch.randint(0, len(X), (64,)); l = F.cross_entropy(m(X[j]), Y[j]); o.zero_grad(); l.backward(); o.step()
    return m.eval()
@torch.no_grad()
def prob(m, x, T=1.): return (m(x) / T).softmax(1)
def bins(p, y, M=10):
    c, h = p.max(1); ok = (h == y).float(); b = (c * M).ceil().long().clamp(1, M)
    return [(k, (b == k).float().mean().item(), ok[b == k].mean().item(), c[b == k].mean().item()) for k in range(1, M + 1) if (b == k).any()]
ece = lambda p, y: sum(w * abs(a - c) for _, w, a, c in bins(p, y))
def best_T(m): z = m(Xc).detach(); G = torch.linspace(.5, 6, 551); return min(G.tolist(), key=lambda T: F.cross_entropy(z / T, Yc).item())
H = lambda p: -(p * p.clamp_min(1e-12).log()).sum(-1)
nets = [fit(s) for s in range(15)]; drops = [fit(s, .3) for s in range(3)]

# 1. reliability diagrams
m = nets[0]; T = best_T(m); fig, axs = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
for ax, t, n in zip(axs, (1., T), ("As trained", f"Divided by T = {T:.2f}")):
    p = prob(m, Xt, t); B = bins(p, Yt); print(n, ece(p, Yt), [(k, round(w, 3), round(a, 2), round(c, 2)) for k, w, a, c in B])
    ax.bar([k / 10 - .05 for k, *_ in B], [a for _, _, a, _ in B], width=.09, color=BLUE, label="share that is right")
    ax.plot([0, 1], [0, 1], "--", color=INK, lw=1.8, label="perfect calibration"); ax.plot([c for *_, c in B], [a for _, _, a, _ in B], "o", color=ORANGE, ms=7, label="average confidence in the bin")
    ax.set(xlabel="confidence", title=f"{n}\nECE = {ece(p, Yt):.3f}", xlim=(0, 1.02), ylim=(0, 1.04))
axs[0].set_ylabel("share of right answers"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=12, loc="upper center", bbox_to_anchor=(.5, .02), ncol=3); fig.tight_layout(); save(fig, "topic-4-reliability.svg")

# 2. calibration under shift: average of 3 repeats
S = [0, .15, .3, .45, .6]; res = {k: [] for k in ("one network", "one network, temperature", "ensemble of 5", "dropout, 50 passes")}; Ts = [best_T(nets[5 * r]) for r in range(3)]; accs = []
for s in S:
    r = {k: [] for k in res}; ac = []
    for i in range(3):
        g = torch.Generator().manual_seed(100 + i); x = Xt + s * torch.randn(Xt.shape, generator=g); a = nets[5 * i]
        r["one network"].append(ece(prob(a, x), Yt)); r["one network, temperature"].append(ece(prob(a, x, Ts[i]), Yt)); ac.append((prob(a, x).argmax(1) == Yt).float().mean().item())
        r["ensemble of 5"].append(ece(torch.stack([prob(q, x) for q in nets[5 * i:5 * i + 5]]).mean(0), Yt))
        drops[i].train(); torch.manual_seed(i); r["dropout, 50 passes"].append(ece(torch.stack([prob(drops[i], x) for _ in range(50)]).mean(0), Yt))
    accs.append(np.mean(ac)); [res[k].append(np.mean(v)) for k, v in r.items()]
fig, ax = plt.subplots(figsize=(8.8, 5))
for (k, v), c, mk in zip(res.items(), (GREY, ORANGE, BLUE, GREEN), "os^D"): ax.plot(S, v, mk + "-", color=c, lw=2, ms=8, label=k); print(k, np.round(v, 3))
print("acc one", np.round(accs, 3)); ax.set(xlabel="extra noise added to the test pictures", ylabel="ECE (0 is best)", ylim=(0, .5), title="Calibration when the pictures change"); ax.legend(frameon=False, fontsize=12); save(fig, "topic-4-shift.svg")

# 3. known and unknown digits: disagreement in an ensemble trained without 8 and 9
ka = Ya < 8; E = [fit(s, X=Xa[ka], Y=Ya[ka]) for s in range(10)]; P = torch.stack([prob(q, Xt) for q in E]); new = Yt >= 8; tot = H(P.mean(0)); mi = tot - H(P).mean(0)
print("MI known/new", mi[~new].mean().item(), mi[new].mean().item(), "within", H(P).mean(0)[~new].mean().item(), H(P).mean(0)[new].mean().item(), "conf>0.9 on new: one", (P[0][new].max(1)[0] > .9).float().mean().item(), "ens", (P.mean(0)[new].max(1)[0] > .9).float().mean().item(), new.sum().item())
fig, ax = plt.subplots(figsize=(8.8, 4.8))
v = [mi[q].clamp_min(0).numpy() for q in (~new, new)]; w = [np.full(len(q), 100 / len(q)) for q in v]
ax.hist(v, np.linspace(0, .5, 11), weights=w, color=[BLUE, ORANGE], label=["digits 0 to 7, seen in training", "digits 8 and 9, never seen"]); print([np.round(np.histogram(q, np.linspace(0, .5, 11))[0] * 100 / len(q), 1) for q in v])
ax.set(xlabel="disagreement between the 10 networks", ylabel="% of the pictures", title="The networks disagree more about new digits"); ax.legend(frameon=False); save(fig, "topic-4-unknown.svg")

# 4. coverage over many calibration sets
pr = torch.cat([prob(m, Xc, T), prob(m, Xt, T)]); y = torch.cat([Yc, Yt]); s = (1 - pr[range(len(y)), y]).numpy(); r = np.random.default_rng(1)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
for ax, n in zip(axs, (50, 500)):
    cov = []
    for _ in range(3000):
        i = r.permutation(len(s)); q = np.sort(s[i[:n]])[math.ceil((n + 1) * .9) - 1]; cov.append((s[i[n:]] <= q).mean())
    print(n, "mean", np.mean(cov), "sd", np.std(cov), "p5,p95", np.quantile(cov, [.05, .95])); ax.hist(cov, np.linspace(.72, 1, 29), weights=np.full(3000, 100 / 3000), color=BLUE, edgecolor="white")
    ax.axvline(.9, color=ORANGE, lw=2.5, ls="--"); ax.set(title=f"{n} calibration examples", xlabel="share of sets that hold the true digit")
axs[0].set_ylabel("% of 3,000 repeats"); axs[0].text(.892, axs[0].get_ylim()[1] * .96, "promise: 0.90", color=ORANGE, ha="right", va="top"); fig.tight_layout(); save(fig, "topic-4-coverage.svg")

# 5. referral
P5 = torch.stack([prob(q, Xt) for q in nets[:5]]).mean(0); ok = (P5.argmax(1) == Yt).float().numpy(); o = np.argsort(-P5.max(1)[0].numpy()); f = np.arange(0, 51, 5)
v = [100 * ok[o][:round(len(o) * (1 - k / 100))].mean() for k in f]; print("referral", np.round(v, 1))
fig, ax = plt.subplots(figsize=(8.8, 4.6)); ax.plot(f, v, "o-", color=BLUE, lw=2, label="pass on the least confident first"); ax.plot(f, [100 * ok.mean()] * len(f), "--", color=GREY, lw=2, label="pass on pictures at random (expected)")
ax.set(xlabel="% of the pictures passed to a person", ylabel="accuracy on the rest in %", ylim=(70, 101), title="Passing on the doubtful pictures"); ax.legend(frameon=False, loc="lower right"); save(fig, "topic-4-referral.svg")
