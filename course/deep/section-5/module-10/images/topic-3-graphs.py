"""Graphs for Module 10, Topic 3. All data are made up by the code. Real training runs on the CPU (about three minutes)."""
import math, numpy as np, torch, torch.nn.functional as F
from torch import nn
from scipy.optimize import least_squares
from style import *
torch.set_num_threads(1)

# a made-up language: 32 words, the next word depends on the last three through a fixed random network
V = 32; torch.manual_seed(7); emb, w1, w2 = torch.randn(V, 16), torch.randn(48, 256) / 48 ** .5 * 2, torch.randn(256, V) / 256 ** .5 * 3
freq = 1 / (1 + torch.arange(V).float())
teacher = lambda c: (torch.tanh(emb[c].flatten(1) @ w1) @ w2).log_softmax(1)
words = lambda n, g: torch.multinomial(freq, 3 * n, replacement=True, generator=g).view(n, 3)
ct = words(20000, torch.Generator().manual_seed(99)); lt = teacher(ct); FLOOR = -(lt.exp() * lt).sum(1).mean().item()

def student(w, D, lr, bs=64):
    torch.manual_seed(0); g = torch.Generator().manual_seed(1); d = max(2, w // 4)
    m = nn.Sequential(nn.Embedding(V, d), nn.Flatten(), nn.Linear(3 * d, w), nn.ReLU(), nn.Linear(w, V)); S = D // bs
    o = torch.optim.AdamW(m.parameters(), lr, weight_decay=0); c = words(D, g); y = torch.multinomial(teacher(c).exp(), 1, generator=g)[:, 0]
    sch = torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1, (i + 1) / (.05 * S + 1)) * (.05 + .475 * (1 + math.cos(math.pi * i / S))))
    for i in range(S): loss = F.cross_entropy(m(c[i * bs:i * bs + bs]), y[i * bs:i * bs + bs]); o.zero_grad(); loss.backward(); o.step(); sch.step()
    with torch.no_grad(): return -(lt.exp() * m(ct).log_softmax(1)).sum(1).mean().item() - FLOOR
size = lambda w: V * max(2, w // 4) + (3 * max(2, w // 4) + 1) * w + (w + 1) * V
best = lambda w, D: min(student(w, D, lr) for lr in (2e-3, 6e-3, 2e-2))

W = (4, 8, 16, 32, 64, 128, 256); DS = [2 ** k for k in (10, 12, 14, 16, 18)]; T = np.array([[best(w, D) for D in DS] for w in W]); N = np.array([size(w) for w in W]); print("floor", FLOOR); print(N); print(T.round(3))
nn_, dd = np.meshgrid(N, DS, indexing="ij"); r = least_squares(lambda p: np.log(np.exp(p[0]) / nn_ ** p[1] + np.exp(p[2]) / dd ** p[3]).ravel() - np.log(T).ravel(), [3, .4, 3, .4]); print("fit A, a, B, b:", np.exp(r.x[0]), r.x[1], np.exp(r.x[2]), r.x[3], "rms log error", np.sqrt(np.mean(r.fun ** 2)))
fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True)
for j, c, m in ((0, GREY, "^"), (2, ORANGE, "s"), (4, BLUE, "o")): a.loglog(N, T[:, j], marker=m, color=c, lw=2, label=f"{DS[j]:,} examples")
for i, c, m in ((0, GREY, "^"), (3, ORANGE, "s"), (6, BLUE, "o")): b.loglog(DS, T[i], marker=m, color=c, lw=2, label=f"{N[i]:,} parameters")
a.set(xlabel="parameters N", ylabel="loss above the floor (nats)", title="More parameters"); b.set(xlabel="training examples D", title="More data")
for q in (a, b): q.legend(frameon=False, fontsize=11, loc="lower left"); q.grid(alpha=.25, which="both"); q.set_ylim(.06, 2.2)
a.set_yticks([.1, .2, .5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"]); fig.tight_layout(); save(fig, "topic-3-curves.svg")

# 2. a fixed budget
fig, ax = plt.subplots(figsize=(8.4, 4.8))
for e, c, m in ((24, GREY, "^"), (26, ORANGE, "s"), (28, BLUE, "o")):
    p = [(size(w), best(w, int(2 ** e / size(w)))) for w in W if 256 <= 2 ** e / size(w) <= 700000]; x, y = zip(*p); print("budget 2^%d" % e, [(i, round(j, 3)) for i, j in p]); ax.loglog(x, y, marker=m, color=c, lw=2.2, label=f"N × D = {2 ** e / 1e6:.0f} million"); k = int(np.argmin(y)); ax.plot(x[k], y[k], "*", ms=20, color=c, mec=INK)
ax.set(xlabel="parameters N (data D = budget / N)", ylabel="loss above the floor (nats)", title="One budget, many ways to spend it"); ax.set_yticks([.2, .3, .5, 1], ["0.2", "0.3", "0.5", "1"]); ax.yaxis.set_minor_formatter(plt.NullFormatter()); ax.legend(frameon=False); ax.grid(alpha=.25, which="both"); save(fig, "topic-3-budget.svg")

# 3. mixture of experts: who works?
class MoE(nn.Module):
    def __init__(self, d=16, h=16, out=4, n=8):
        super().__init__(); self.n, self.out = n, out; self.router = nn.Linear(d, n, bias=False); self.experts = nn.ModuleList(nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, out)) for _ in range(n))
    def forward(self, x):
        p = self.router(x).softmax(1); v, i = p.max(1); y = x.new_zeros(len(x), self.out)
        for j, f in enumerate(self.experts):
            q = (i == j).nonzero()[:, 0]
            if len(q): y.index_add_(0, q, v[q, None] * f(x[q]))
        self.load = F.one_hot(i, self.n).float().mean(0); self.aux = self.n * (self.load * p.mean(0)).sum(); return y
g = torch.Generator().manual_seed(0); centre = torch.randn(8, 16, generator=g) * 2; rule = torch.randn(8, 16, 4, generator=g) / 2
def groups(n, g): c = torch.randint(0, 8, (n,), generator=g); x = centre[c] + torch.randn(n, 16, generator=g); return x, torch.tanh(torch.einsum("ni,nij->nj", x - centre[c], rule[c]))
xt, yt = groups(4000, torch.Generator().manual_seed(9)); out = {}
for al in (0, .01):
    torch.manual_seed(2); m = MoE(); torch.manual_seed(2); g = torch.Generator().manual_seed(1); o = torch.optim.AdamW(m.parameters(), 3e-3)
    for _ in range(1500): x, y = groups(256, g); loss = F.mse_loss(m(x), y) + al * m.aux; o.zero_grad(); loss.backward(); o.step()
    with torch.no_grad(): e = F.mse_loss(m(xt), yt).item()
    out[al] = (100 * m.load.numpy(), e); print("moe", al, out[al])
fig, ax = plt.subplots(figsize=(8.8, 4.6)); k = np.arange(8)
for o_, (al, n, c, h) in zip((-.2, .2), ((0, "no balance loss", ORANGE, "//"), (.01, "balance loss, weight 0.01", BLUE, ""))): ax.bar(k + o_, out[al][0], .38, color=c, hatch=h, edgecolor="white", label=f"{n}: error {out[al][1]:.3f}")
ax.axhline(12.5, color=INK, ls=":"); ax.text(7.55, 13.2, "equal share", ha="right", fontsize=11); ax.set(xlabel="expert", ylabel="share of the examples (%)", title="Without help, some experts never work", ylim=(0, 50)); ax.set_xticks(k, k + 1); ax.legend(frameon=False, loc="upper left"); save(fig, "topic-3-experts.svg")

# 4. fixed and selective memory
class Memory(nn.Module):
    def __init__(self, selective, d=16):
        super().__init__(); self.selective = selective; self.inp = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, d)); self.rate = nn.Parameter(torch.linspace(-3, 1, d)); self.step = nn.Linear(2, d); self.out = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        u, H, h = self.inp(x), [], 0; s = F.softplus(self.step(x if self.selective else torch.zeros_like(x))); a = torch.exp(-self.rate.exp() * s)
        for t in range(x.shape[1]): h = a[:, t] * h + (1 - a[:, t]) * u[:, t]; H.append(h)
        return self.out(torch.stack(H, 1))[..., 0]
def marked(n, L, g):
    v = torch.randn(n, L, generator=g); k = torch.rand(n, L, generator=g) < .2; k[:, 0] = True; i = torch.where(k, torch.arange(L), 0).cummax(1).values; return torch.stack([v, k.float()], 2), v.gather(1, i)
fig, ax = plt.subplots(figsize=(9.6, 4.6)); x1, y1 = marked(1, 40, torch.Generator().manual_seed(12)); k = x1[0, :, 1] > 0; ax.step(range(40), y1[0], where="post", color=INK, lw=2, ls="--", label="target: last marked value"); ax.plot(np.arange(40)[k], x1[0, k, 0], "D", color=INK, ms=8, label="marked inputs")
for sel, c, mk, n in ((False, ORANGE, "s", "fixed memory"), (True, BLUE, "o", "selective memory")):
    torch.manual_seed(0); m = Memory(sel); o = torch.optim.AdamW(m.parameters(), 5e-3); g = torch.Generator().manual_seed(0)
    for _ in range(1500): x, y = marked(64, 24, g); loss = F.mse_loss(m(x)[:, -1], y[:, -1]); o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); o.step()
    with torch.no_grad():
        x, y = marked(1000, 200, torch.Generator().manual_seed(5)); e = F.mse_loss(m(x)[:, -1], y[:, -1]).item(); print("memory", sel, e); ax.plot(range(40), m(x1)[0], marker=mk, ms=4, color=c, lw=1.6, label=f"{n}: error {e:.3f}")
ax.set(xlabel="position in the sequence", ylabel="value", title="Keeping one number until told otherwise", ylim=(-2.6, 3.9)); ax.legend(frameon=False, ncol=2, fontsize=11, loc="upper center"); ax.grid(alpha=.25); save(fig, "topic-3-memory.svg")
