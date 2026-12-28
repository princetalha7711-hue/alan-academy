"""Graphs for Topic 5. The digit-reversal task is made up. Model and training are the ones of the lesson, read from topic-5.md one folder up."""
import re, numpy as np, torch
from matplotlib.patches import FancyBboxPatch
from style import *

# take the lesson's own code blocks: data, model, training, decoding
B = re.findall(r"```python\n(.*?)```", open("../topic-5.md", encoding="utf8").read(), re.S)
ns = {}
for key in ("import torch\n", "BOS, EOS, VOCAB", "class Seq2Seq", "def train(", "def exact("):
    b = next(b for b in B if key in b)
    exec(b.split("\nprint(")[0] if "def exact" in b else b, ns)
exact, plain, attending = ns["exact"], ns["plain"], ns["attending"]

def box(ax, x, y, w, h, t, fc, ec, fs=13): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=.12", fc=fc, ec=ec, lw=1.8)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK)
def arrow(ax, a, b, c=INK, lw=1.8): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw))
G, O, Bl = "#E7F6EC", "#FBE3D2", PALE

# 1. encoder and decoder
fig, ax = plt.subplots(figsize=(10.5, 4))
for i, t in enumerate("725"):
    box(ax, i * 1.2, 1.5, .8, .9, f"h{'₁₂₃'[i]}", G, GREEN); ax.text(i * 1.2 + .4, .35, t, ha="center", fontsize=16); arrow(ax, (i * 1.2 + .4, .75), (i * 1.2 + .4, 1.44))
    arrow(ax, (i * 1.2 + .84, 1.95), (i * 1.2 + 1.17, 1.95))
box(ax, 3.62, 1.3, 1.0, 1.3, "one fixed\nvector", O, ORANGE, 11.5)
for i, (a, b) in enumerate(zip(("BOS", "5", "2", "7"), ("5", "2", "7", "EOS"))):
    x = 5.05 + i * 1.3; box(ax, x, 1.5, .8, .9, f"s{'₁₂₃₄'[i]}", Bl, BLUE); arrow(ax, (x - (.39 if i == 0 else .46), 1.95), (x - .04, 1.95))
    ax.text(x + .4, .35, a, ha="center", fontsize=15); arrow(ax, (x + .4, .75), (x + .4, 1.44)); arrow(ax, (x + .4, 2.46), (x + .4, 3.1)); ax.text(x + .4, 3.2, b, ha="center", fontsize=15, weight="bold", color=BLUE)
    if i < 3: ax.plot([x + .66, x + 1.06, x + 1.06, x + 1.5], [3.3, 2.9, .75, .5], c=GREY, ls=":", lw=1.6)
ax.text(1.6, 3.2, "Encoder reads", ha="center", weight="bold", color=GREEN); ax.text(7.4, 3.85, "Decoder writes", ha="center", weight="bold", color=BLUE); ax.text(1.6, -.15, "input tokens", ha="center", fontsize=11.5); ax.text(7.4, -.15, "input: the token written before (dotted)", ha="center", fontsize=11.5)
ax.set(xlim=(-.2, 10.1), ylim=(-.3, 4.2)); ax.axis("off"); save(fig, "topic-5-encdec.svg")

# 2. one attention step
H = np.array([[1, 0], [0, 1], [1, 1.]]); e = H @ [2, 0]; a = np.exp(e) / np.exp(e).sum(); c = a @ H; print(e, a.round(3), c.round(3))
fig, ax = plt.subplots(figsize=(9.6, 5)); xs = (1.0, 3.6, 6.2)
for i, x in enumerate(xs):
    box(ax, x, 0, 1.6, .75, f"h{'₁₂₃'[i]} = ({H[i,0]:.0f}, {H[i,1]:.0f})", G, GREEN, 12.5); arrow(ax, (x + .8, .8), (x + .8, 1.22)); ax.text(x + .8, 1.45, f"score {e[i]:.0f}", ha="center", va="center"); arrow(ax, (x + .8, 1.68), (x + .8, 2.1))
    box(ax, x + .25, 2.15, 1.1, .65, f"{a[i]:.2f}", "#FFFFFF", ORANGE, 14); ax.plot([x + .8, 4.4], [2.85, 3.75], c=ORANGE, lw=1 + 9 * a[i], alpha=.75, solid_capstyle="round")
box(ax, 2.7, 3.75, 3.4, .75, f"context c = ({c[0]:.2f}, {c[1]:.2f})", O, ORANGE, 12.5); box(ax, 8.5, 1.08, 1.75, .75, "s = (2, 0)", Bl, BLUE, 12.5); ax.annotate("", (7.75, 1.45), (8.45, 1.45), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8))
for y, t in ((.37, "encoder\nstates"), (1.45, "s · h"), (2.47, "softmax"), (4.12, "weighted\nsum")): ax.text(.6, y, t, ha="right", va="center", fontsize=11.5, color=GREY)
ax.text(9.37, 2.0, "decoder state", ha="center", fontsize=11.5, color=BLUE); ax.set(xlim=(-.8, 10.4), ylim=(-.1, 4.7)); ax.axis("off"); save(fig, "topic-5-attention.svg")

# 3. length
L = [4, 6, 8, 10, 12, 14, 16, 18, 20]; r = {n: [100 * exact(m, l)[0] for l in L] for n, m in (("without attention", plain), ("with attention", attending))}; print(L, {k: np.round(v, 1) for k, v in r.items()})
fig, ax = plt.subplots(figsize=(8.4, 4.9)); ax.axvspan(3, 12, color="#ECEEF1"); ax.text(3.3, 6, "lengths seen\nin training", fontsize=11.5, color=GREY)
ax.plot(L, r["with attention"], c=BLUE, marker="o", lw=2.4, ms=8, label="with attention"); ax.plot(L, r["without attention"], c=ORANGE, marker="s", ls="--", lw=2.4, ms=8, label="without attention")
ax.set(xlabel="length of the input (digits)", ylabel="outputs with no mistake (%)", ylim=(-2, 105), xticks=L, title="Reversing digits: one vector against attention"); ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, .97)); save(fig, "topic-5-length.svg")

# 4. weights
x = torch.tensor([[3, 1, 4, 5, 9, 2]])
with torch.no_grad(): st, s = attending.encode(x); y = ns["greedy"](attending, x, 7); al = attending.decode(torch.cat([torch.tensor([[ns["BOS"]]]), y[:, :-1]], 1), s, st)[2][0].numpy()
fig, ax = plt.subplots(figsize=(6.4, 6.4)); im = ax.imshow(al, cmap="Blues", vmin=0, vmax=1); ax.set_xticks(range(6), x[0].tolist()); ax.set_yticks(range(7), ["EOS" if t == 11 else t for t in y[0].tolist()])
for i in range(7):
    for j in range(6): ax.text(j, i, f"{al[i, j]:.2f}", ha="center", va="center", fontsize=11, color="white" if al[i, j] > .5 else INK)
ax.set(xlabel="input digit, in reading order", ylabel="output token, first at the top", title="Attention weights of the trained model"); fig.colorbar(im, shrink=.75, label="weight"); save(fig, "topic-5-weights.svg")

# 5. beam tree
fig, ax = plt.subplots(figsize=(10, 5.4)); KEEP, DROP = (Bl, BLUE), ("#F3F4F6", "#B6BBC3")
N = {"s": (0, 2.6, "start", KEEP), "A": (2.6, 4, "A\n0.50", KEEP), "B": (2.6, 1.5, "B\n0.40", KEEP), "E": (2.6, 0, "END\n0.10", DROP),
     "AA": (5.4, 5.1, "A A\n0.075", DROP), "AB": (5.4, 4, "A B\n0.225", KEEP), "AE": (5.4, 2.9, "A END\n0.200", DROP), "BA": (5.4, .75, "B A, B B\n0.020 each", DROP), "BE": (5.4, 1.85, "B END\n0.360", ("#E7F6EC", GREEN)), "ABE": (8.2, 4, "A B END\n0.2025", KEEP)}
for p, q, w in (("s", "A", ".50"), ("s", "B", ".40"), ("s", "E", ".10"), ("A", "AA", ".15"), ("A", "AB", ".45"), ("A", "AE", ".40"), ("B", "BA", ".05"), ("B", "BE", ".90"), ("AB", "ABE", ".90")):
    (x0, y0, _, _), (x1, y1, _, k) = N[p], N[q]; ax.plot([x0 + 1.55, x1 - .05], [y0 + .4, y1 + .4], c=k[1], lw=2.2 if k is not DROP else 1.3, ls="-" if k is not DROP else ":"); ax.text((x0 + x1 + 1.5) / 2, (y0 + y1) / 2 + .4, w, ha="center", va="center", fontsize=10.5, bbox=dict(fc="white", ec="none", pad=1))
for x0, y0, t, k in N.values(): box(ax, x0, y0, 1.5, .8, t, *k, 11.5)
for x0, t in ((3.35, "step 1"), (6.15, "step 2"), (8.95, "step 3")): ax.text(x0, 6.15, t, ha="center", color=GREY)
ax.text(8.95, 2.15, "best finished\nsequence: 0.36", ha="center", va="center", color=GREEN, weight="bold", fontsize=12); ax.annotate("", (6.98, 2.2), (7.75, 2.2), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.8)); ax.text(8.95, .3, "dotted: dropped", ha="center", color=GREY, fontsize=11.5)
ax.set(xlim=(-.1, 10), ylim=(-.1, 6.5)); ax.axis("off"); save(fig, "topic-5-beam.svg")
