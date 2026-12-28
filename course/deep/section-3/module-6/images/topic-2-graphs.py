"""Graphs for Topic 2. Data: sequences and sentences made up by the script, as in the lesson."""
import random
import torch, torch.nn as nn, torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from style import *

def box(ax, x, y, w, h, t, c=PALE, ec=BLUE, fs=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=.08", fc=c, ec=ec, lw=1.5)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK)
def arrow(ax, a, b, c=BLUE, lw=1.8, rad=0): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, connectionstyle=f"arc3,rad={rad}"))

# 1. folded and unrolled
fig, ax = plt.subplots(figsize=(10, 4.6)); box(ax, .2, 2, 1.1, .8, "tanh")
arrow(ax, (.75, 1.15), (.75, 1.95)); ax.text(.75, .95, "x", ha="center", va="center", weight="bold"); arrow(ax, (1.34, 2.4), (.75, 2.86), rad=1.3); ax.text(1.75, 2.75, "h", weight="bold", va="center", ha="center")
ax.text(.8, 3.95, "one block,\nused again", ha="center", va="center", color=INK); ax.text(2.45, 2.4, "=", fontsize=24, ha="center", va="center"); ax.text(3.1, 2.4, "h₀", weight="bold", ha="center", va="center")
for t in range(4):
    x = 4 + t * 1.75; box(ax, x, 2, 1.0, .8, "tanh"); arrow(ax, (x + .5, 1.15), (x + .5, 1.95)); ax.text(x + .5, .95, "x" + "₁₂₃₄"[t], ha="center", va="center", weight="bold")
    arrow(ax, (x - .68, 2.4), (x - .04, 2.4)); ax.text(x - .37, 2.62, "U", ha="center", color=GREY, fontsize=12); ax.text(x + .68, 1.5, "W", ha="center", color=GREY, fontsize=12)
    if t: arrow(ax, (x + .4, 1.88), (x - 1.15, 1.88), ORANGE, 2, rad=-.25)
arrow(ax, (9.75, 2.85), (9.75, 3.35)); box(ax, 9.25, 3.4, 1.0, .6, "loss", "#FBE3D3", ORANGE)
ax.text(6.4, 3.75, "forward: h₁, h₂, h₃, h₄", ha="center", color=BLUE, weight="bold"); ax.text(6.4, 3.3, "backward: the gradient (orange)", ha="center", color=ORANGE, weight="bold")
ax.set(xlim=(-.1, 10.5), ylim=(.6, 4.4)); ax.axis("off"); ax.set_title("A recurrent layer, folded and written out over time"); save(fig, "topic-2-unrolled.svg")

# 2. truncated backpropagation
fig, ax = plt.subplots(figsize=(10, 3.2))
for t in range(12):
    x = t * .8 + (t // 4) * .35; box(ax, x, 1.2, .5, .5, str(t + 1), fs=12)
    if t: arrow(ax, (x - (.28 if t % 4 else .63), 1.45), (x - .03, 1.45), lw=1.6)
    if t % 4: arrow(ax, (x + .2, 1.12), (x - .5, 1.12), ORANGE, 1.8, rad=-.45)
for s in (1, 2): x = s * 3.55 - .33; ax.plot([x, x], [.45, 2.2], color=INK, ls="--", lw=1.6); ax.text(x, 2.3, "detach", ha="center", color=INK, weight="bold")
for s in range(3): ax.text(s * 3.55 + 1.45, 2.05, f"segment {s + 1}", ha="center", color=GREY)
ax.text(5, .1, "blue: value of the hidden state      orange: gradient", ha="center", color=INK); ax.set(xlim=(-.2, 10.2), ylim=(-.1, 2.6)); ax.axis("off"); ax.set_title("Truncated backpropagation through time", pad=12); save(fig, "topic-2-truncated.svg")

# 3. gradient against lag
def lags(scale, tanh, H=64, T=60):
    torch.manual_seed(0); U = torch.linalg.qr(torch.randn(H, H))[0] * scale; h = torch.zeros(H, requires_grad=True); S = []
    for _ in range(T):
        h = U @ h + .1 * torch.randn(H); h = torch.tanh(h) if tanh else h; h.retain_grad(); S.append(h)
    S[-1][0].backward(); return [S[T - 1 - k].grad.norm().item() for k in range(41)]
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
for ax, th in zip(axs, (False, True)):
    for g, c, ls in ((1.5, ORANGE, "-"), (1.0, INK, "--"), (.9, GREEN, "-."), (.5, BLUE, "-")):
        y = lags(g, th); ax.semilogy(y, color=c, ls=ls, lw=2.4); ax.text(41, y[-1], str(g), va="center", color=c, weight="bold")
    ax.set(xlabel="steps back", title="with tanh" if th else "without tanh", xlim=(0, 45), ylim=(1e-13, 1e9))
axs[0].set_ylabel("size of the gradient"); fig.suptitle("Gradient through time; numbers = scale of U", y=1.02, weight="bold"); fig.tight_layout(); save(fig, "topic-2-lags.svg")

# 4. agreement by distance, five starts
def sentence(rng, k):
    p = rng.random() < .5; n = rng.choice(["cat", "dog", "horse", "farmer"]) + ("s" if p else ""); gap = []
    for _ in range(k): gap += [rng.choice(["near", "behind", "beside"]), "the", rng.choice(["barn", "gate", "road", "river"])]
    return ["<s>", "the", n] + gap + [rng.choice(["sleep", "wait", "eat"]) + ("" if p else "s"), "."]
rng = random.Random(0); tr = [sentence(rng, rng.randint(0, 3)) for _ in range(2000)]; W = ["<pad>"] + sorted({w for s in tr for w in s}); ix = {w: i for i, w in enumerate(W)}
def enc(S): L = max(map(len, S)); return torch.tensor([[ix[w] for w in s] + [0] * (L - len(s)) for s in S])
X = enc(tr); one = [ix[w] for w in ("sleeps", "waits", "eats")]; many = [ix[w] for w in ("sleep", "wait", "eat")]; fig, ax = plt.subplots(figsize=(9, 4.8))
for seed, (c, m) in enumerate(((BLUE, "o"), (ORANGE, "s"), (GREEN, "^"), (GREY, "D"), (INK, "v"))):
    torch.manual_seed(seed); e, r, o = nn.Embedding(len(W), 16, padding_idx=0), nn.RNN(16, 32, batch_first=True), nn.Linear(32, len(W)); ps = [*e.parameters(), *r.parameters(), *o.parameters()]; opt = torch.optim.Adam(ps, lr=5e-3)
    for _ in range(16):
        for b in torch.randperm(len(X)).split(64):
            l = F.cross_entropy(o(r(e(X[b, :-1]))[0]).flatten(0, 1), X[b, 1:].flatten(), ignore_index=0); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(ps, 1.); opt.step()
    acc = []
    for k in range(9):
        g = random.Random(100 + k); S = [sentence(g, k) for _ in range(400)]
        with torch.no_grad(): z = o(r(e(enc(S)[:, :-2]))[0][:, -1])
        acc.append(((z[:, many].logsumexp(1) > z[:, one].logsumexp(1)) == torch.tensor([s[2].endswith("s") for s in S])).float().mean().item() * 100)
    print(seed, [round(a) for a in acc]); ax.plot(acc, color=c, marker=m, lw=2, ms=7, label=f"start {seed + 1}")
ax.axvspan(-.2, 3.2, color=PALE); ax.text(1.5, 40, "lengths used in training", ha="center", color=BLUE); ax.axhline(50, color=GREY, ls=":"); ax.text(8.1, 44, "guessing (50%)", ha="right", color=GREY)
ax.set(ylim=(35, 104), xlim=(-.2, 8.2), xlabel="place phrases between noun and verb (3 words each)", ylabel="right verb form (%)", title="How far does a plain recurrent network remember?"); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, .15)); save(fig, "topic-2-agreement.svg")
