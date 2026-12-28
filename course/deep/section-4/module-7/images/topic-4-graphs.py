"""Graphs for Topic 4. All results come from the tiny transformer trained in this file on made-up digit strings; the last graph is a simulation."""
import copy, math, torch, numpy as np
import torch.nn as nn, torch.nn.functional as F
from matplotlib.patches import Rectangle
from style import *
torch.set_num_threads(1)
N, COPY, REV, ADD, ANY, EQ = 4, 10, 11, 12, 13, 14

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(self, x):
        b, t, d = x.shape; z = self.n1(x)
        q, k, v = [f(z).view(b, t, self.h, -1).transpose(1, 2) for f in (self.q, self.k, self.v)]
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))

class TinyLM(nn.Module):
    def __init__(self, vocab=15, d=48, h=4, layers=2, length=10):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(length, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
    def forward(self, ids):
        x = self.tok(ids) + self.pos.weight[:ids.shape[1]]
        for b in self.blocks: x = b(x)
        return self.head(self.norm(x))

def make(n, cmd):
    x = torch.randint(0, 10, (n, N))
    y = {COPY: x, REV: x.flip(1), ADD: (x + 1) % 10, ANY: torch.where(torch.rand(n, 1) < .5, x, x.flip(1))}[cmd]
    return torch.cat([torch.full((n, 1), cmd), x, torch.full((n, 1), EQ), y], 1)

def fit(m, cmds, steps, lr, batch=96):
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    for i in range(steps):
        opt.param_groups[0]["lr"] = lr * (1 - i / steps)
        s = torch.cat([make(batch // len(cmds), c) for c in cmds]); lab = s[:, 1:].clone(); lab[:, :N + 1] = -100
        opt.zero_grad(); F.cross_entropy(m(s[:, :-1]).flatten(0, 1), lab.flatten()).backward(); opt.step()
    return m

@torch.no_grad()
def acc(m, cmd, n=1000):
    s = make(n, cmd); g = s[:, :N + 2]
    for _ in range(N): g = torch.cat([g, m(g)[:, -1].argmax(-1, keepdim=True)], 1)
    return (g == s).all(1).float().mean().item()

class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(r)); self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x): return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

def add_lora(m, r, alpha=8):
    m.requires_grad_(False)
    for b in m.blocks: b.q, b.v = LoRA(b.q, r, alpha), LoRA(b.v, r, alpha)
    return m

# 1. diagram: the frozen matrix and the two thin ones
fig, ax = plt.subplots(figsize=(9.4, 4.4))
def mat(x, y, w, h, c, ec, name, sub):
    ax.add_patch(Rectangle((x, y - h / 2), w, h, fc=c, ec=ec, lw=2)); ax.text(x + w / 2, y, name, ha="center", va="center", fontsize=17, weight="bold", color=INK); ax.text(x + w / 2, y - h / 2 - .15, sub, ha="center", va="top", fontsize=12, color=INK)
mat(0, 0, 3, 3, "#E5E7EB", GREY, "W₀", "8 × 8 = 64 numbers\nfrozen"); mat(4.6, 0, .75, 3, "#FBD9C0", ORANGE, "B", "8 × 2\nstarts at 0"); mat(6.2, 0, 3, .75, "#C9D8F7", BLUE, "A", "2 × 8\nstarts random")
ax.text(3.8, 0, "+  α/r ·", ha="center", va="center", fontsize=16); ax.text(5.75, 0, "·", ha="center", va="center", fontsize=24)
ax.text(4.6, 2.05, "Trained: 16 + 16 = 32 numbers in place of 64", ha="center", weight="bold", color=INK)
ax.set(xlim=(-.2, 9.5), ylim=(-2.6, 2.4), aspect="equal"); ax.axis("off"); save(fig, "topic-4-lora.svg")

# 2. accuracy by rank, and the rank of the change made by full fine-tuning
torch.manual_seed(0); base = fit(TinyLM(), [COPY, REV, ANY], 700, 4e-3)
print("base", acc(base, COPY), acc(base, REV))
ranks = [1, 2, 4, 8, 16]; res = []
for r in ranks:
    res.append([]); 
    for seed in (1, 2, 3):
        torch.manual_seed(seed); res[-1].append(acc(fit(add_lora(copy.deepcopy(base), r), [ADD], 150, 5e-3, 64), ADD))
torch.manual_seed(1); full = fit(copy.deepcopy(base), [ADD], 150, 1e-3, 64); fa = acc(full, ADD); res = np.array(res); print(res.round(3), fa)
fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.3)); xs = np.arange(len(ranks))
a.plot(xs, res.mean(1) * 100, "o-", color=BLUE, lw=2.5, label="LoRA, mean of 3 runs"); a.plot(np.repeat(xs, 3), res.ravel() * 100, "o", color=BLUE, alpha=.3, label="single runs")
a.axhline(fa * 100, color=ORANGE, ls="--", lw=2, label="full fine-tuning"); a.set_xticks(xs, ranks); a.set(xlabel="rank r", ylabel="right answers, new task (%)", ylim=(-3, 105), title="Too small a rank fails"); a.legend(frameon=False, fontsize=11, loc=(.42, .18))
for i, bl in enumerate(full.blocks):
    for n, c, ls in (("q", BLUE, "-"), ("v", ORANGE, "--")):
        s = torch.linalg.svdvals((getattr(bl, n).weight - getattr(base.blocks[i], n).weight).detach()) ** 2; e = (s.cumsum(0) / s.sum()).numpy() * 100; print(i, n, e[[0, 1, 3, 7, 15]].round(0))
        b.plot(range(1, 49), e, ls, color=c, lw=2, alpha=1 if i else .5, label=f"block {i + 1}, {n}")
b.axvline(8, color=GREY, lw=1, ls=":"); b.set(xlabel="number of directions kept, of 48", ylabel="share of squared change (%)", ylim=(0, 105), title="Change from full tuning"); b.legend(frameon=False, fontsize=11)
fig.tight_layout(); save(fig, "topic-4-ranks.svg")

# 3. DPO: measured share of the preferred answer against theory
def logp(m, s): return F.log_softmax(m(s[:, :-1])[:, N + 1:], -1).gather(-1, s[:, N + 2:, None]).squeeze(-1).sum(1)
def pairs(n, p):
    x = torch.randint(0, 10, (n, N)); h = torch.cat([torch.full((n, 1), ANY), x, torch.full((n, 1), EQ)], 1)
    a, b = torch.cat([h, x.flip(1)], 1), torch.cat([h, x], 1); c = torch.rand(n, 1) < p
    return torch.where(c, a, b), torch.where(c, b, a)
def share(m):
    torch.manual_seed(9); a, b = pairs(1000, 1.)
    with torch.no_grad(): return torch.sigmoid(logp(m, a) - logp(m, b)).mean().item()
betas = [.3, .5, .75, 1, 1.5, 2, 3]; got = []; s0 = share(base)
for beta in betas:
    torch.manual_seed(1); m = copy.deepcopy(base); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0)
    for _ in range(200):
        w, l = pairs(96, .9)
        with torch.no_grad(): ref = logp(base, w) - logp(base, l)
        opt.zero_grad(); (-F.logsigmoid(beta * (logp(m, w) - logp(m, l) - ref))).mean().backward(); opt.step()
    got.append(share(m))
print("start", s0, "dpo", np.round(got, 3)); g = np.linspace(.25, 3.1, 100); o = 9 ** (1 / g)
fig, ax = plt.subplots(figsize=(8.4, 4.4)); ax.plot(g, 100 * o / (1 + o), color=GREY, lw=2.5, label="theory, from equal shares"); ax.plot(betas, np.array(got) * 100, "o", color=BLUE, ms=9, label="measured after DPO")
ax.axhline(s0 * 100, color=ORANGE, ls="--", lw=2, label="before DPO"); ax.axhline(90, color=GREEN, ls=":", lw=2, label="what the people chose: 90%")
ax.set(xlabel="β (larger: stay closer to the starting model)", ylabel="share of the preferred answer (%)", ylim=(40, 102), title="How far preference tuning goes depends on β"); ax.legend(frameon=False, fontsize=11, loc=(.03, .24)); save(fig, "topic-4-dpo.svg")

# 4. simulation: optimising an imperfect score
rng = np.random.default_rng(0); ns = 2 ** np.arange(0, 13); P, G = [], []
for n in ns:
    k = 4000 if n < 1000 else 1500; gold = rng.normal(size=(k, n)); proxy = gold + .5 * rng.standard_t(2, size=(k, n)); i = proxy.argmax(1); P.append(np.median(proxy[np.arange(k), i])); G.append(gold[np.arange(k), i].mean())
print(np.round(P, 2), np.round(G, 2)); fig, ax = plt.subplots(figsize=(8.4, 4.4))
ax.plot(ns, P, "s--", color=ORANGE, lw=2.5, label="score from the reward model (median)"); ax.plot(ns, G, "o-", color=BLUE, lw=2.5, label="true quality (mean)"); ax.set_xscale("log", base=2); ax.set_yscale("symlog", linthresh=2)
ax.set_yticks([0, 1, 2, 5, 10, 30], ["0", "1", "2", "5", "10", "30"]); ax.set(xlabel="answers to choose from (more = harder optimisation)", ylabel="value of the chosen answer", ylim=(-.3, 40), title="Simulation: the score rises, the quality falls"); ax.legend(frameon=False, fontsize=12); save(fig, "topic-4-proxy.svg")
