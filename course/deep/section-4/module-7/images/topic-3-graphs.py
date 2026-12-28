"""Graphs for Topic 3. Tokeniser text: data set descriptions shipped with scikit-learn (BSD licence). Codes and the four short sentences are made up for this course."""
import collections, random, re, torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from sklearn import datasets
from style import *
torch.set_num_threads(1)

# 1. two goals
fig, axs = plt.subplots(2, 1, figsize=(9, 6.6))
def row(ax, title, inp, tgt):
    ax.set_title(title, loc="left"); ax.axis("off"); ax.set(xlim=(-1.3, 9.2), ylim=(-.2, 3))
    ax.text(-1.2, 2.2, "input", va="center"); ax.text(-1.2, .5, "target", va="center")
    for i, (a, b) in enumerate(zip(inp, tgt)):
        x = 1.1 + i * 1.75; hid = a == "[MASK]"
        ax.add_patch(FancyBboxPatch((x - .72, 1.85), 1.44, .7, boxstyle="round,pad=.03", fc="#E5E7EB" if hid else PALE, ec=INK if hid else BLUE, lw=1.5)); ax.text(x, 2.2, a, ha="center", va="center")
        if b:
            ax.add_patch(FancyBboxPatch((x - .72, .15), 1.44, .7, boxstyle="round,pad=.03", fc="#FFF4DC", ec=ORANGE, lw=1.5)); ax.text(x, .5, b, ha="center", va="center")
            ax.annotate("", (x, .95), (x, 1.75), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.5))
        else: ax.text(x, .5, "no target", ha="center", va="center", color=GREY, fontsize=11)
row(axs[0], "Next token: sees the left side only", ["the", "nurse", "reads", "the", "chart"], ["nurse", "reads", "the", "chart", "."])
row(axs[1], "Masked: sees both sides", ["the", "nurse", "[MASK]", "the", "chart"], ["", "", "reads", "", ""]); fig.tight_layout(); save(fig, "topic-3-goals.svg")

# 2. tokens for each word against the number of joins
words = collections.Counter(re.findall(r"[a-z]+", " ".join(getattr(datasets, "load_" + n)().DESCR for n in ("digits", "breast_cancer", "wine", "diabetes", "iris", "linnerud")).lower()))
def join(s, p):
    o, i = [], 0
    while i < len(s):
        if s[i:i + 2] == p: o.append(p[0] + p[1]); i += 2
        else: o.append(s[i]); i += 1
    return tuple(o)
T = {"German": "die aerztin misst jeden morgen den blutdruck des patienten und schreibt das ergebnis in die akte",
     "Spanish": "la doctora mide cada manana la presion del paciente y anota el resultado en la ficha",
     "French": "le medecin mesure chaque matin la tension du patient et note le resultat dans le dossier",
     "English": "the doctor measures the blood pressure of the patient every morning and writes the result in the chart"}
pieces = {tuple(w) + ("_",): c for w, c in words.items()}; test = {k: [tuple(w) + ("_",) for w in s.split()] for k, s in T.items()}; R = {k: [] for k in T}
for j in range(601):
    for k in T: R[k].append(np.mean([len(w) for w in test[k]]))
    c = collections.Counter()
    for s, n in pieces.items():
        for p in zip(s, s[1:]): c[p] += n
    top = max(c, key=lambda p: (c[p], p)); pieces = {join(s, top): n for s, n in pieces.items()}; test = {k: [join(w, top) for w in v] for k, v in test.items()}
fig, ax = plt.subplots(figsize=(9, 5))
for (k, r), c, ls in zip(R.items(), (ORANGE, GREEN, GREY, BLUE), ("-", "--", "-.", "-")):
    ax.plot(r, ls, color=c, lw=2.4); ax.text(608, r[-1] + {"Spanish": .1, "French": -.1}.get(k, 0), f"{k} {r[-1]:.1f}", va="center", color=c); print(k, r[0], r[-1])
ax.set(xlabel="number of joins learned from English text", ylabel="tokens for each word", ylim=(0, 6.5), xlim=(0, 600)); ax.set_title("The same sentence in four languages"); save(fig, "topic-3-bpe.svg")

# 3. memorised codes after one pass, as in the lesson, three seeds
class Block(nn.Module):
    def __init__(s, d, h): super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d, bias=False); s.out = nn.Linear(d, d, bias=False); s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x):
        b, n, d = x.shape; q, k, v = (t.view(b, n, s.h, -1).transpose(1, 2) for t in s.qkv(s.n1(x)).chunk(3, -1))
        x = x + s.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, n, d)); return x + s.ffn(s.n2(x))
class LM(nn.Module):
    def __init__(s, V, d=48):
        super().__init__(); s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(32, d); s.blocks = nn.Sequential(Block(d, 4), Block(d, 4)); s.norm, s.head = nn.LayerNorm(d), nn.Linear(d, V)
        for e in (s.tok, s.pos): nn.init.normal_(e.weight, std=.02)
    def forward(s, t): return s.head(s.norm(s.blocks(s.tok(t) + s.pos(torch.arange(t.size(1))))))
def secrets(seed, times=(0, 1, 4, 16, 64, 128), people=20, others=1500):
    r = random.Random(seed); torch.manual_seed(seed); n = people * len(times)
    lines = torch.tensor([[10 + i] + [r.randrange(10) for _ in range(4)] for i in range(n + others)]); copies = torch.tensor([k for k in times for _ in range(people)] + [1] * others)
    data = lines.repeat_interleave(copies, 0); data = data[torch.randperm(len(data))]; m = LM(10 + n + others); o = torch.optim.AdamW(m.parameters(), 3e-3)
    for i in range(0, len(data), 16): t = data[i:i + 16]; l = F.cross_entropy(m(t[:, :-1]).flatten(0, 1), t[:, 1:].flatten()); o.zero_grad(); l.backward(); o.step()
    g = lines[:n, :1]
    with torch.no_grad():
        for _ in range(4): g = torch.cat([g, m(g)[:, -1].argmax(-1, keepdim=True)], 1)
    return (g == lines[:n]).all(1).view(-1, people).float().mean(1).numpy() * 100
S = np.stack([secrets(s) for s in range(5)]); print(S); mean = S.mean(0)
fig, ax = plt.subplots(figsize=(9, 4.8)); ax.bar(range(6), mean, color=BLUE, width=.65)
for s in S: ax.plot(np.arange(6) + .0, s, "o", color=ORANGE, ms=5, mec="white", mew=.6)
for i, v in enumerate(mean): ax.text(i, S[:, i].max() + 2.5, f"{v:.0f}%", ha="center", va="bottom")
ax.set_xticks(range(6), ["0", "1", "4", "16", "64", "128"]); ax.set(xlabel="how often the code stood in the training text", ylabel="codes completed correctly (%)", ylim=(0, 112)); ax.set_title("Memorised random codes after one pass (dots: 5 runs)"); save(fig, "topic-3-memory.svg")
