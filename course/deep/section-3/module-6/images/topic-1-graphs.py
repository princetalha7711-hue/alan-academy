"""Graphs for Topic 1. Data: sentences made up by the script, as in the lesson."""
import random
import torch, torch.nn as nn, torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import *

def box(ax, x, y, w, t, c=PALE, ec=BLUE, h=.62, fs=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=.08", fc=c, ec=ec, lw=1.4)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK)

# 1. from raw text to vectors
fig, ax = plt.subplots(figsize=(9.4, 5.2)); toks = ["the", "cat", "drinks", "milk", "."]; ids = [2, 5, 9, 1, 3]
box(ax, 2.2, 4.6, 7.1, "The cat drinks milk."); rng = random.Random(3)
for k, (t, i) in enumerate(zip(toks, ids)):
    x = 2.2 + k * 1.45; c, e = (("#FFF4DC", ORANGE) if i == 1 else (PALE, BLUE)); box(ax, x, 3.3, 1.3, t, c, e); box(ax, x, 2.0, 1.3, str(i), c, e)
    for j in range(4): ax.add_patch(Rectangle((x + .4, 1.05 - j * .42), .5, .4, fc=plt.cm.PuOr(rng.uniform(.15, .85)), ec=INK, lw=.8))
for y in (4.5, 3.2, 1.9): ax.annotate("", (5.75, y - .5), (5.75, y), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.8))
for y, t in ((4.9, "1  raw text"), (3.6, "2  tokens"), (2.3, "3  indices"), (.6, "4  vectors\n(rows of E)")): ax.text(-.1, y, t, va="center", weight="bold", color=INK)
ax.text(5.75, -.62, "milk is not in the vocabulary: index 1 = <unk>", ha="center", color=ORANGE, weight="bold")
ax.set(xlim=(-.2, 9.5), ylim=(-.9, 5.4)); ax.axis("off"); ax.set_title("From text to numbers"); save(fig, "topic-1-pipeline.svg")

# 2. skip-gram window
fig, ax = plt.subplots(figsize=(9.6, 4)); words = "a hungry cat runs to the farmer".split()
for k, w in enumerate(words):
    c, e = ("#FBE3D3", ORANGE) if k == 2 else ((PALE, BLUE) if k <= 4 else ("#F3F4F6", GREY)); box(ax, k * 1.4, 1.6, 1.25, w, c, e)
    if k <= 4 and k != 2: ax.annotate("", (k * 1.4 + .62, 2.27), (3.42, 2.27), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.7, connectionstyle="arc3,rad=" + (".45" if k < 2 else "-.45")))
ax.plot([0, 0, 6.85, 6.85], [1.5, 1.35, 1.35, 1.5], color=INK, lw=1.5); ax.text(3.42, 1.0, "window of 2 on each side", ha="center", color=INK)
ax.text(3.42, .35, "pairs: (cat, a)   (cat, hungry)   (cat, runs)   (cat, to)", ha="center", weight="bold", color=INK)
ax.text(8.95, 1.0, "outside", ha="center", color=GREY); ax.set(xlim=(-.1, 9.8), ylim=(.1, 3.3)); ax.axis("off"); ax.set_title("Skip-gram: the centre word predicts its neighbours"); save(fig, "topic-1-window.svg")

# 3. map of trained vectors
groups = {"animal": "cat dog horse rabbit".split(), "food": "bread cheese apple soup".split(), "vehicle": "car bus train lorry".split()}
frames = {"animal": ["the {} sleeps in the barn", "a hungry {} runs to the farmer", "the {} drinks water and sleeps", "the farmer feeds the {}"],
          "food": ["we eat {} for lunch", "she cooks {} in the kitchen", "fresh {} tastes good at lunch", "he buys {} and eats in the kitchen"],
          "vehicle": ["the {} stops at the station", "the driver parks the {} near the road", "the {} needs fuel on the road", "a fast {} leaves the station"]}
random.seed(0); S = []
for _ in range(1500):
    g = random.choice(list(groups)); S.append(random.choice(frames[g]).format(random.choice(groups[g])).split())
V = sorted({w for s in S for w in s}); ix = {w: i for i, w in enumerate(V)}
P = torch.tensor([(ix[s[i]], ix[s[j]]) for s in S for i in range(len(s)) for j in range(max(0, i - 4), min(len(s), i + 5)) if i != j])
torch.manual_seed(0); net = nn.Sequential(nn.Embedding(len(V), 16), nn.Linear(16, len(V), bias=False)); opt = torch.optim.Adam(net.parameters(), lr=.01)
for _ in range(6):
    for b in torch.randperm(len(P)).split(256):
        opt.zero_grad(); F.cross_entropy(net(P[b, 0]), P[b, 1]).backward(); opt.step()
names = [w for g in groups.values() for w in g]; E = F.normalize(net[0].weight.detach()[[ix[w] for w in names]], dim=1); E = E - E.mean(0); u, s, v = torch.linalg.svd(E); Z = (E @ v[:2].T).numpy()
print("share of the spread shown:", round((s[:2] ** 2).sum().item() / (s ** 2).sum().item(), 2))
fig, ax = plt.subplots(figsize=(8.6, 5.6))
for k, (g, c, m) in enumerate(zip(groups, (BLUE, ORANGE, GREEN), "os^")):
    z = Z[4 * k:4 * k + 4]; ax.scatter(z[:, 0], z[:, 1], c=c, marker=m, s=80, label=g)
    ys = []
    for (x, y), w in sorted(zip(z.tolist(), groups[g]), key=lambda t: t[0][1]):
        yy = max(y, ys[-1] + .085) if ys else y; ys.append(yy); ax.annotate(w, (x, y), (z[:, 0].max() + .09, yy), va="center", color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=.6))
ax.margins(.18); ax.set(xlabel="first direction", ylabel="second direction", title="Word vectors learned from made-up sentences"); ax.legend(frameon=False, loc="best"); save(fig, "topic-1-map.svg")
