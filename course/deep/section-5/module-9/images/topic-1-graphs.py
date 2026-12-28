"""Graphs for Topic 1. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn, and random numbers."""
import weakref
import numpy as np, torch
from matplotlib.patches import Rectangle
from torch import nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import checkpoint
from torch.utils.flop_counter import FlopCounterMode
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)

# 1. the three number formats
fig, ax = plt.subplots(figsize=(9.4, 4.4))
for r, (n, e, m, a, b) in enumerate((("float32", 8, 23, "about 1.2e-38 to 3.4e+38", "about 7 digits"), ("bfloat16", 8, 7, "about 1.2e-38 to 3.4e+38", "about 2 to 3 digits"), ("float16", 5, 10, "about 6.1e-5 to 65,504", "about 3 to 4 digits"))):
    y = (0, -2.2, -4.05)[r]
    for i in range(1 + e + m): ax.add_patch(Rectangle((i, y), 1, .8, fc=GREY if i == 0 else ORANGE if i <= e else BLUE, ec="white", lw=1))
    ax.text(0, y + .95, f"{n}: 1 sign, {e} exponent, {m} fraction bits", weight="bold", color=INK, fontsize=12.5)
    if r: ax.text(1 + e + m + .5, y + .4, f"normal range {a}\n{b}", va="center", fontsize=11.5, color=INK)
    else: ax.text(0, y - .33, f"normal range {a}, {b}", fontsize=11.5, color=INK, va="center")
ax.text(0, -4.75, "grey: sign     orange: exponent (range)     blue: fraction (precision)", fontsize=11.5, color=INK)
ax.set(xlim=(-.3, 33), ylim=(-5, 1.6)); ax.axis("off"); ax.set_title("Where the bits go"); save(fig, "topic-1-formats.svg")

# 2. master weights matter
d = load_digits(); X = torch.tensor(d.data / 16, dtype=torch.float32); Y = torch.tensor(d.target)
a, b = train_test_split(range(len(Y)), test_size=500, random_state=0, stratify=Y); Xa, Ya, Xt, Yt = X[a], Y[a], X[b], Y[b]
def run(dtype=torch.float32, auto=False, lr=.003, steps=1500):
    torch.manual_seed(0); m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10)).to(dtype)
    o = torch.optim.SGD(m.parameters(), lr, momentum=.9); g = torch.Generator().manual_seed(0); H = []
    for i in range(steps):
        if i % 50 == 0:
            with torch.no_grad(): H.append((i, F.cross_entropy(m(Xt.to(dtype)).float(), Yt).item()))
        j = torch.randint(0, len(Ya), (128,), generator=g)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=auto): l = F.cross_entropy(m(Xa[j].to(dtype)).float(), Ya[j])
        o.zero_grad(); l.backward(); o.step()
    return np.array(H)
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for lab, kw, c, st in (("float32", {}, GREY, dict(lw=6, alpha=.45)), ("bfloat16 autocast, float32 weights", dict(auto=True), BLUE, dict(lw=2)), ("everything bfloat16", dict(dtype=torch.bfloat16), ORANGE, dict(lw=2.5, ls="--"))):
    h = run(**kw); ax.plot(h[:, 0], h[:, 1], color=c, label=lab, **st); print(lab, h[-1])
ax.set(xlabel="training step", ylabel="test loss", ylim=(0, 2.45), title="Same network, same data, learning rate 0.003"); ax.legend(frameon=False); save(fig, "topic-1-master.svg")

# 3. checkpointing: peak memory and arithmetic
class Peak(TorchDispatchMode):
    def __enter__(s): s.live = s.peak = 0; s.seen = weakref.WeakSet(); return super().__enter__()
    def free(s, n): s.live -= n
    def __torch_dispatch__(s, f, t, a=(), k=None):
        out = f(*a, **(k or {}))
        for o in tree_leaves(out):
            if isinstance(o, torch.Tensor) and o.untyped_storage() not in s.seen:
                st = o.untyped_storage(); n = st.nbytes(); s.seen.add(st); s.live += n; s.peak = max(s.peak, s.live); weakref.finalize(st, s.free, n)
        return out
torch.manual_seed(0); L = 36; net = nn.Sequential(*[nn.Sequential(nn.Linear(256, 256), nn.Tanh()) for _ in range(L)]); x = torch.randn(2048, 256)
def fb(k):
    net.zero_grad(); h = x.clone().requires_grad_(); s = L // k
    for i in range(0, L, s): h = net[i:i + s](h) if k == 1 else checkpoint(net[i:i + s], h, use_reentrant=False)
    h.square().mean().backward()
K = [1, 2, 3, 4, 6, 9, 12, 18, 36]; mem, fl = [], []
for k in K:
    net.zero_grad()
    with Peak() as p: fb(k)
    with FlopCounterMode(display=False) as f: fb(k)
    mem.append(p.peak / 2**20); fl.append(f.get_total_flops() / 1e9)
print(dict(zip(K, zip(np.round(mem, 1), np.round(fl, 1)))))
fig, ax = plt.subplots(figsize=(8.6, 4.8)); q = range(len(K)); ax.bar(q, mem, color=[GREY] + [BLUE] * 8)
for i, v in enumerate(mem): ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=12, color=INK)
ax.set_xticks(list(q), ["none"] + [str(k) for k in K[1:]]); ax.set(xlabel="number of checkpointed segments in a network of 36 blocks", ylabel="peak memory in MB", ylim=(0, 112), title="Less memory for one third more arithmetic")
ax.text(4.4, 99, f"arithmetic: {fl[0]:.1f} billion operations without,\n{fl[1]:.1f} billion with any number of segments", ha="center", fontsize=11.5, color=INK, va="center"); save(fig, "topic-1-checkpoint.svg")

# 4. steps to a target against batch size
def steps_to(B, lr, seed, target=.25, cap=3000):
    torch.manual_seed(seed); m = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)); o = torch.optim.SGD(m.parameters(), lr)
    g = torch.Generator().manual_seed(seed)
    for i in range(1, cap + 1):
        j = torch.randint(0, len(Ya), (B,), generator=g); l = F.cross_entropy(m(Xa[j]), Ya[j]); o.zero_grad(); l.backward(); o.step()
        if i % 5 == 0:
            with torch.no_grad(): v = F.cross_entropy(m(Xt), Yt).item()
            if not v < 50: return cap
            if v < target: return i
    return cap
Bs = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]; best = []
for B in Bs:
    r = {lr: np.mean([steps_to(B, lr, s) for s in range(3)]) for lr in (.05, .1, .2, .4, .8, 1.2)}; lr = min(r, key=r.get); best.append((r[lr], lr))
print(dict(zip(Bs, best)))
s = np.array([v[0] for v in best]); fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.6))
ax[0].loglog(Bs, s, "o-", color=BLUE, base=2, label="measured"); ax[0].loglog(Bs, s[0] * Bs[0] / np.array(Bs), "--", color=GREY, base=2, label="perfect: twice the batch, half the steps")
ax[0].set(xlabel="batch size", ylabel="steps to a test loss of 0.25", title="Time", ylim=(4, 2500)); ax[0].legend(frameon=False, fontsize=10.5, loc="upper right")
ax[1].loglog(Bs, s * Bs, "s-", color=ORANGE, base=2); ax[1].set(xlabel="batch size", ylabel="examples used in total", title="Computing cost", ylim=(256, 65536))
for z in ax: z.set_xticks(Bs[::2], [str(v) for v in Bs[::2]])
ax[0].set_yticks([8, 32, 128, 512, 2048], ["8", "32", "128", "512", "2,048"]); ax[1].set_yticks([256, 1024, 4096, 16384, 65536], ["256", "1,024", "4,096", "16,384", "65,536"]); fig.tight_layout(); save(fig, "topic-1-batch.svg")

# 5. ZeRO stages, calculated from the formulas
N, P = 64, 7.5; w = [2 * P] * 3 + [2 * P / N]; gr = [2 * P, 2 * P, 2 * P / N, 2 * P / N]; op = [12 * P] + [12 * P / N] * 3
fig, ax = plt.subplots(figsize=(8.8, 4.8)); q = np.arange(4); w, gr, op = map(np.array, (w, gr, op))
ax.bar(q, w, color=BLUE, label="weights, 16 bit", width=.6); ax.bar(q, gr, bottom=w, color=GREEN, hatch="//", ec="white", label="gradients, 16 bit", width=.6); ax.bar(q, op, bottom=w + gr, color=ORANGE, hatch="..", ec="white", label="master weights and Adam averages, 32 bit", width=.6)
for i, v in enumerate(w + gr + op): ax.text(i, v + 2, f"{v:.1f} GB", ha="center", weight="bold", color=INK)
ax.set_xticks(q, ["full copy on\neach device", "stage 1:\noptimiser split", "stage 2:\n+ gradients split", "stage 3:\n+ weights split"]); ax.set(ylabel="GB on each device", ylim=(0, 135), title="7.5 billion parameters on 64 devices"); ax.legend(frameon=False, fontsize=11.5); save(fig, "topic-1-zero.svg"); print(w + gr + op)
