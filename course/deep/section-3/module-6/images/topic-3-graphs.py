"""Graphs for Topic 3. Data: sequences made up by the script, as in the lesson. Takes about 2 minutes on one core."""
import torch, torch.nn as nn, torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch, Circle
from style import *

def box(ax, x, y, w, h, t, c=PALE, ec=BLUE, fs=13, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=.08", fc=c, ec=ec, lw=1.5)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, **k)
def op(ax, x, y, t, c=ORANGE): ax.add_patch(Circle((x, y), .24, fc="white", ec=c, lw=2, zorder=3)); ax.text(x, y, t, ha="center", va="center", fontsize=15, color=INK, zorder=4)
def arrow(ax, a, b, c=GREY, lw=1.7): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0))
def line(ax, *p, c=GREY, lw=1.7): ax.plot([q[0] for q in p], [q[1] for q in p], color=c, lw=lw, solid_capstyle="round")

# 1. the LSTM cell
fig, ax = plt.subplots(figsize=(10, 5.6))
arrow(ax, (.3, 4.6), (1.96, 4.6), BLUE, 3.5); arrow(ax, (2.44, 4.6), (4.36, 4.6), BLUE, 3.5); arrow(ax, (4.84, 4.6), (9.5, 4.6), BLUE, 3.5); op(ax, 2.2, 4.6, "×"); op(ax, 4.6, 4.6, "+")
ax.text(.2, 4.95, "old cell state c", color=BLUE, weight="bold"); ax.text(9.6, 4.95, "new cell state c", color=BLUE, weight="bold", ha="right")
for x, t, n in ((2.2, "f", "forget\ngate"), (3.6, "i", "input\ngate"), (4.6, "g", "new\ncontent"), (6.4, "o", "output\ngate")):
    box(ax, x - .36, 1.7, .72, .6, "tanh" if t == "g" else "σ", "#E7F6EC" if t == "g" else PALE, GREEN if t == "g" else BLUE); ax.text(x + .1, 2.42, t, weight="bold", color=INK); arrow(ax, (x, .75), (x, 1.66)); ax.text(x + .1, 1.13, n, fontsize=10.5, color=GREY, va="center")
arrow(ax, (2.2, 2.34), (2.2, 4.34)); op(ax, 4.6, 3.4, "×"); arrow(ax, (4.6, 2.34), (4.6, 3.14)); arrow(ax, (4.6, 3.66), (4.6, 4.34)); line(ax, (3.6, 2.34), (3.6, 3.4)); arrow(ax, (3.6, 3.4), (4.34, 3.4))
line(ax, (7.8, 4.6), (7.8, 4.1)); box(ax, 7.44, 3.45, .72, .6, "tanh", "#E7F6EC", GREEN); arrow(ax, (7.8, 3.41), (7.8, 2.86)); op(ax, 7.8, 2.6, "×"); line(ax, (6.4, 2.34), (6.4, 2.6)); arrow(ax, (6.4, 2.6), (7.54, 2.6)); arrow(ax, (8.06, 2.6), (9.5, 2.6), INK, 2.5)
ax.text(9.6, 2.85, "new hidden\nstate h", weight="bold", ha="right", va="bottom", color=INK); line(ax, (.3, .75), (6.4, .75), c=INK, lw=2.5); ax.text(.2, 1.0, "old hidden\nstate h", weight="bold", va="bottom", color=INK); arrow(ax, (1.3, .15), (1.3, .73)); ax.text(1.45, .25, "input x", weight="bold", color=INK, va="center")
ax.set(xlim=(0, 9.8), ylim=(0, 5.4)); ax.axis("off"); ax.set_title("One step of an LSTM"); save(fig, "topic-3-lstm.svg")

# 2. LSTM and GRU side by side
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.7))
for ax, t, st, gs, eq, note in ((axs[0], "LSTM", ["cell state c", "hidden state h"], ["forget f", "input i", "output o"], "c = f × old c + i × new\nh = o × tanh(c)", "keep and write: two free shares"),
                                (axs[1], "GRU", ["hidden state h"], ["reset r", "update z"], "h = z × old h\n    + (1 − z) × new", "keep and write: always add up to 1")):
    ax.text(0, 4.05, "States", weight="bold"); ax.text(0, 2.75, "Gates", weight="bold"); ax.text(0, 1.45, "Memory", weight="bold")
    for k, s in enumerate(st): box(ax, k * 2.35 + .02, 3.3, 2.15, .58, s, "#E7F6EC", GREEN, 12)
    for k, s in enumerate(gs): box(ax, k * 1.57 + .02, 2.0, 1.4, .58, s, fs=12)
    box(ax, .02, .45, 4.5, .85, eq, "#F3F4F6", GREY, 12); ax.text(2.27, .1, note, ha="center", color=ORANGE, weight="bold", fontsize=11.5); ax.set(xlim=(-.1, 4.7), ylim=(-.1, 4.3), title=t); ax.axis("off")
fig.tight_layout(w_pad=2.5); save(fig, "topic-3-compare.svg")

# 3. a hand-set cell that stores a value at each mark
cell = nn.LSTMCell(2, 1); v = [.3, 1.5, -2., .8, -.9, -1., .4, 2.]; m = [0, 1, 0, 0, 0, 1, 0, 0]; s = range(1, 9)
with torch.no_grad():
    for p in cell.parameters(): p.zero_()
    cell.weight_ih[0, 1], cell.bias_ih[0], cell.weight_ih[1, 1], cell.bias_ih[1], cell.weight_ih[2, 0], cell.bias_ih[3] = 20., -10., -20., 10., 1., 10.
    h = c = torch.zeros(1, 1); C, I, G = [], [], []
    for a, b in zip(v, m):
        I.append(torch.sigmoid(torch.tensor(20. * b - 10)).item()); G.append(torch.sigmoid(torch.tensor(10 - 20. * b)).item()); h, c = cell(torch.tensor([[a, float(b)]]), (h, c)); C.append(c.item())
fig, (a, b, d) = plt.subplots(3, 1, figsize=(8.8, 6.8), sharex=True)
a.bar(s, v, color=[ORANGE if k else "#9DB8F0" for k in m], width=.55); a.axhline(0, color=GREY, lw=.8); a.set(ylabel="input", ylim=(-2.4, 2.9), title="A cell that stores a value at each mark")
for x, k, val in zip(s, m, v):
    if k: a.text(x, max(val, 0) + .15, "mark", ha="center", color=ORANGE, weight="bold")
b.plot(s, I, color=ORANGE, marker="s", lw=2, label="input gate"); b.plot(s, G, color=BLUE, marker="o", lw=2, ls="--", label="forget gate"); b.set(ylabel="gate", ylim=(-.1, 1.15)); b.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5), fontsize=11.5)
d.step(s, C, where="mid", color=INK, lw=2.4); d.plot(s, C, "o", color=INK); d.axhline(0, color=GREY, lw=.8); d.set(ylabel="cell state", xlabel="step", ylim=(-1.1, 1.3)); d.text(3.5, 1.0, "0.905", ha="center", weight="bold"); d.text(7, -.62, "−0.762", ha="center", weight="bold"); save(fig, "topic-3-latch.svg"); print([round(x, 3) for x in C])

# 4. accuracy against distance
def batch(n, T, g):
    x = torch.zeros(n, T, 2); x[:, :, 0] = .3 * torch.randn(n, T, generator=g); y = torch.randint(0, 2, (n,), generator=g); x[:, 0, 0], x[:, 0, 1] = 2. * y - 1, 1.; return x, y
def recall(kind, T, b, seed, H=32):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); r, o = getattr(nn, kind)(2, H, batch_first=True), nn.Linear(H, 2)
    if b is not None:
        with torch.no_grad(): r.bias_ih_l0[H:2 * H] = b; r.bias_hh_l0[H:2 * H] = 0
    ps = [*r.parameters(), *o.parameters()]; opt = torch.optim.Adam(ps, lr=3e-3)
    for _ in range(400):
        x, y = batch(64, T, g); l = F.cross_entropy(o(r(x)[0][:, -1]), y); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(ps, 1.); opt.step()
    x, y = batch(1000, T, g)
    with torch.no_grad(): return (o(r(x)[0][:, -1]).argmax(1) == y).float().mean().item() * 100
Ts = (5, 10, 20, 40); fig, ax = plt.subplots(figsize=(9.2, 4.8))
for name, kind, b, c, mk, ls, ms in (("LSTM, forget bias 3", "LSTM", 3., ORANGE, "s", "-", 15), ("GRU", "GRU", None, GREEN, "^", "--", 12), ("LSTM, standard start", "LSTM", None, BLUE, "o", "-", 8), ("plain", "RNN", None, INK, "D", ":", 4.5)):
    R = [[recall(kind, T, b, k) for k in range(5)] for T in Ts]; print(name, [[round(q) for q in r] for r in R], flush=True); ax.plot(Ts, [sum(r) / 5 for r in R], color=c, marker=mk, ls=ls, lw=2.3, ms=ms, label=name)
ax.axhline(50, color=GREY, ls=":"); ax.text(5, 45.5, "guessing (50%)", color=GREY); ax.set(xticks=Ts, ylim=(42, 104), xlabel="steps in the sequence (the answer is shown at step 1)", ylabel="accuracy (%)", title="How long can each cell remember?"); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .6), fontsize=12, labelspacing=.9); save(fig, "topic-3-recall.svg")
