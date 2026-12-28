"""Graphs for Topic 2. All results come from small networks trained here on random made-up tokens."""
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from style import *
torch.set_num_threads(1)

# 1. post-norm and pre-norm block
fig, axs = plt.subplots(1, 2, figsize=(9, 8.2))
def draw(ax, title, parts):
    ax.set_title(title); ax.axis("off"); ax.set(xlim=(0, 4.2), ylim=(-.4, 9.6)); X = 1.9
    ys = np.linspace(1.35, 8.1, len(parts)); ax.text(X, .0, "token vectors in", ha="center"); ax.text(X, 9.1, "token vectors out", ha="center")
    ax.annotate("", (X, 8.95), (X, .3), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))
    for y, p in zip(ys, parts):
        if p == "+": ax.text(X, y, "+", ha="center", va="center", fontsize=20, weight="bold", bbox=dict(boxstyle="circle,pad=.12", fc="white", ec=ORANGE, lw=2))
        else:
            fc, ec = {"attention": (PALE, BLUE), "feed-forward": ("#E7F6EC", GREEN), "layer norm": ("#F3F4F6", GREY)}[p]
            ax.add_patch(FancyBboxPatch((X - .95, y - .36), 1.9, .72, boxstyle="round,pad=.03", fc=fc, ec=ec, lw=1.6, zorder=3)); ax.text(X, y, p, ha="center", va="center", zorder=4)
    start = .62
    for y, p in zip(ys, parts):
        if p == "+":
            ax.plot([X, 3.5, 3.5], [start, start, y], color=ORANGE, lw=2.4); ax.annotate("", (X + .28, y), (3.5, y), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.4)); start = ys[2] + (ys[1] - ys[0]) / 2
draw(axs[0], "Post-norm (2017)", ["attention", "+", "layer norm", "feed-forward", "+", "layer norm"])
draw(axs[1], "Pre-norm", ["layer norm", "attention", "+", "layer norm", "feed-forward", "+"])
fig.text(.5, .1, "orange: residual path around each layer", ha="center", color=ORANGE); save(fig, "topic-2-block.svg")

# shared parts, as in the lesson
def waves(n, d): a = torch.arange(n)[:, None] * 10000 ** (-torch.arange(0, d, 2) / d); return torch.stack([a.sin(), a.cos()], -1).flatten(-2)
def rotate(x):
    n, d = x.shape[-2:]; t = torch.arange(n)[:, None] * 10000 ** (-torch.arange(0, d, 2) / d); a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * t.cos() - b * t.sin(), a * t.sin() + b * t.cos()], -1).flatten(-2)
class MultiHead(nn.Module):
    def __init__(s, d, h, rope=False): super().__init__(); s.h, s.rope = h, rope; s.qkv = nn.Linear(d, 3 * d, bias=False); s.out = nn.Linear(d, d, bias=False)
    def forward(s, x):
        b, n, d = x.shape; q, k, v = (t.view(b, n, s.h, d // s.h).transpose(1, 2) for t in s.qkv(x).chunk(3, -1))
        if s.rope: q, k = rotate(q), rotate(k)
        return s.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, n, d))

# 2. positions
def positions(kind, steps=350, n=24, longer=48, back=3, d=32):
    torch.manual_seed(0); net = nn.ModuleDict(dict(tok=nn.Embedding(10, d), att=MultiHead(d, 2, kind == "rotary"), out=nn.Linear(d, 10), pos=nn.Embedding(longer, d)))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    def run(size, n):
        t = torch.randint(0, 10, (size, n)); x = net["tok"](t)
        if kind == "sine": x = x + waves(n, d)
        if kind == "learned": x = x + net["pos"](torch.arange(n))
        return net["out"](net["att"](x))[:, back:], t[:, :-back]
    for _ in range(steps): z, y = run(64, n); l = F.cross_entropy(z.flatten(0, 1), y.flatten()); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): z, y = run(1000, longer)
    return (z.argmax(-1) == y).float().mean(0).numpy() * 100
fig, ax = plt.subplots(figsize=(9, 4.8))
for kind, c, m in (("rotary", BLUE, "o-"), ("sine", GREEN, "s-"), ("learned", ORANGE, "^-"), ("none", GREY, "x-")):
    r = positions(kind); ax.plot(range(4, 49), r, m, color=c, ms=4, label=kind); print(kind, r[:21].mean(), r[21:].mean(), r[-1])
ax.axvline(24.5, color=INK, ls="--", lw=1.2); ax.text(24, 108, "trained", ha="right"); ax.text(25, 108, "never trained", ha="left")
ax.set(xlabel="place in the sequence", ylabel="right answers (%)", ylim=(0, 118)); ax.set_yticks([0, 25, 50, 75, 100]); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5)); ax.set_title("Name the token 3 places back", pad=12); save(fig, "topic-2-positions.svg")

# 3. residuals and the place of the normalisation
class Block(nn.Module):
    def __init__(s, d, h, mode): super().__init__(); s.a, s.n1, s.n2, s.m = MultiHead(d, h, True), nn.LayerNorm(d), nn.LayerNorm(d), mode; s.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x):
        if s.m == "pre": x = x + s.a(s.n1(x)); return x + s.f(s.n2(x))
        if s.m == "post": x = s.n1(x + s.a(x)); return s.n2(x + s.f(x))
        return s.f(s.n2(s.a(s.n1(x))))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for mode, c, m, lab in (("pre", BLUE, "o-", "with residuals"), ("none", GREY, "x-", "without residuals")):
    torch.manual_seed(0); x = torch.randn(8, 32, 64); r = [0.0]
    for _ in range(12):
        x = Block(64, 4, mode)(x).detach(); z = F.normalize(x, dim=-1); r.append((((z @ z.transpose(1, 2)).sum((1, 2)) - 32) / (32 * 31)).mean().item())
    axs[0].plot(range(13), r, m, color=c, label=lab); print(mode, np.round(r, 2))
axs[0].set(title="How alike the tokens become", xlabel="layer (untrained)", ylabel="average cosine similarity", ylim=(0, 1.05)); axs[0].legend(frameon=False, loc="center right")
def train(mode, seed, d=32, steps=150, lr=.02):
    torch.manual_seed(seed); last = nn.LayerNorm(d) if mode == "pre" else nn.Identity()
    net = nn.Sequential(nn.Embedding(10, d), *[Block(d, 4, mode) for _ in range(6)], last, nn.Linear(d, 10)); opt = torch.optim.Adam(net.parameters(), lr); r = []
    for _ in range(steps): t = torch.randint(0, 10, (16, 24)); l = F.cross_entropy(net(t)[:, 3:].flatten(0, 1), t[:, :-3].flatten()); opt.zero_grad(); l.backward(); opt.step(); r.append(l.item())
    return np.convolve(r, np.ones(10) / 10, "valid")
for mode, c, ls, lab in (("none", GREY, ":", "no residuals"), ("post", ORANGE, "--", "post-norm"), ("pre", BLUE, "-", "pre-norm")):
    for s in range(3): r = train(mode, s); axs[1].plot(range(10, 151), r, ls, color=c, lw=2, label=lab if s == 0 else None); print(mode, s, r[-1])
axs[1].set(title="Learning rate 0.02, six layers", xlabel="training step", ylabel="loss (average of 10 steps)", ylim=(0, 3)); axs[1].legend(frameon=False, loc="center right", bbox_to_anchor=(1, .36)); fig.tight_layout(); save(fig, "topic-2-residual.svg")

for lr in (.001, .003, .01): print("ordinary rate", lr, {m: round(train(m, 0, steps=250, lr=lr)[-1], 3) for m in ("pre", "post")})  # text only

# 4. three types
def grid(ax, M, title, xl, yl, col):
    n, m = M.shape
    for i in range(n):
        for j in range(m): ax.add_patch(plt.Rectangle((j, i), .92, .92, fc=col[M[i, j]], ec="white"))
    ax.set(xlim=(-.1, m), ylim=(n, -.1), aspect="equal"); ax.set_title(title, fontsize=14); ax.set_xticks(np.arange(m) + .46, xl); ax.set_yticks(np.arange(n) + .46, yl); ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.set_xlabel("token that is looked at")
col = {0: "#E5E7EB", 1: BLUE, 2: ORANGE}; n = [str(i) for i in range(1, 7)]; T = np.tril(np.ones((6, 6), int)); E = np.zeros((6, 6), int); E[:3, :3] = 1; E[3:, 3:] = np.tril(np.ones((3, 3), int)); E[3:, :3] = 2
fig, axs = plt.subplots(1, 3, figsize=(12.5, 5)); lab = ["s1", "s2", "s3", "t1", "t2", "t3"]
grid(axs[0], np.ones((6, 6), int), "Encoder only", n, n, col); grid(axs[1], T, "Decoder only", n, n, col); grid(axs[2], E, "Encoder-decoder", lab, lab, col); axs[0].set_ylabel("token that asks")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c) for c in (BLUE, ORANGE, "#E5E7EB")], labels=["self-attention allowed", "cross-attention allowed", "blocked"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.04)); save(fig, "topic-2-types.svg")
