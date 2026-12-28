"""Graphs for Topic 5. Made-up pages and facts; every result comes from the small models trained in this file."""
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from sklearn.feature_extraction.text import TfidfVectorizer
from style import *
torch.set_num_threads(1)

# 1. diagram of the pipeline
fig, ax = plt.subplots(figsize=(7.4, 8.2))
steps = [("Question", "may be unclear, or have no answer", PALE), ("Search", "finds k pages; the right one may be missing", PALE), ("Build the prompt", "rules + pages + question; pages may be cut off", PALE), ("Language model", "may ignore, misread or go beyond the pages", "#FBD9C0"), ("Check", "do the quoted words stand in the page?", "#D5EFE1"), ("Answer with source, or “I do not know”", "log it, and test it again after each change", "#D5EFE1")]
for i, (t, s, c) in enumerate(steps):
    y = -i * 1.5; ax.add_patch(FancyBboxPatch((0, y), 7, .95, boxstyle="round,pad=.06", fc=c, ec=GREY, lw=1.4)); ax.text(3.5, y + .66, t, ha="center", va="center", weight="bold", fontsize=15, color=INK); ax.text(3.5, y + .24, s, ha="center", va="center", fontsize=12.5, color=INK)
    if i < 5: ax.annotate("", (3.5, y - .46), (3.5, y - .08), arrowprops=dict(arrowstyle="-|>", lw=2, color=INK))
ax.set(xlim=(-.2, 7.2), ylim=(-7.7, 1.2)); ax.axis("off"); save(fig, "topic-5-pipeline.svg")

# 2. word search against learned vectors
M, CODES = 120, 400; rng = np.random.default_rng(0)
def world(n, codes): return np.array([rng.choice(M, 6, replace=False) for _ in range(n)]), codes
def pages(p, c): return [" ".join(f"a{m}" for m in r) + f" code{k}" for r, k in zip(p, c)]
def questions(p, share): return [" ".join(("a" if rng.random() < share else "b") + str(m) for m in rng.choice(r, 3, replace=False)) for r in p]
def ids(ts): return torch.tensor([[int(w[1:]) if w[0] == "a" else M + int(w[1:]) if w[0] == "b" else 2 * M + int(w[4:]) for w in t.split()] for t in ts])
class Encoder(nn.Module):
    def __init__(self, d=48): super().__init__(); self.e = nn.EmbeddingBag(2 * M + CODES, d, mode="mean")
    def forward(self, i): return F.normalize(self.e(i), dim=1)
torch.manual_seed(0); enc = Encoder(); opt = torch.optim.Adam(enc.parameters(), lr=.02)
for _ in range(400):
    p, c = world(128, rng.integers(0, 200, 128)); s = enc(ids(questions(p, .5))) @ enc(ids(pages(p, c))).T / .05
    opt.zero_grad(); F.cross_entropy(s, torch.arange(128)).backward(); opt.step()
p, c = world(200, np.arange(200, 400)); pt = pages(p, c); tv = TfidfVectorizer().fit(pt)
def rec(S, k=1): return (np.argsort(-S, 1)[:, :k] == np.arange(len(S))[:, None]).any(1).mean() * 100
def both(q):
    with torch.no_grad(): d = (enc(ids(q)) @ enc(ids(pt)).T).numpy()
    a = (tv.transform(q) @ tv.transform(pt).T).toarray(); return rec(a), rec(d), rec(a + d)
R = np.array([both(q) for q in (questions(p, 1), questions(p, .5), questions(p, 0), [f"code{k}" for k in c])]); print(R)
fig, ax = plt.subplots(figsize=(9.2, 4.7)); x = np.arange(4)
for j, (n, col, h) in enumerate((("TF-IDF (words)", ORANGE, ""), ("learned vectors", BLUE, "//"), ("both added", GREEN, ".."))):
    ax.bar(x + (j - 1) * .27, R[:, j], .25, color=col, hatch=h, ec="white", label=n)
    for i in range(4): ax.text(x[i] + (j - 1) * .27, R[i, j] + 1.5, f"{R[i, j]:.0f}", ha="center", fontsize=11, color=INK)
ax.set_xticks(x, ["same words\nas the page", "half the words\nreplaced", "all words\nreplaced", "only a new\nproduct code"]); ax.set(ylabel="right page is first (%)", ylim=(0, 128), title="Two kinds of search fail in different places"); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, ncols=3, loc="upper center", fontsize=12); save(fig, "topic-5-search.svg")

# 3. and 4. a tiny model that answers from memory or from pages
E, VAL = 600, 20; PAD, ASK = E + VAL, E + VAL + 1; torch.manual_seed(0)
truth = torch.randint(0, VAL, (E,)); w = 1 / torch.arange(1, E + 1).float() ** 1.2
class Reader(nn.Module):
    def __init__(self, d=64):
        super().__init__(); self.tok, self.pos = nn.Embedding(E + VAL + 2, d), nn.Embedding(8, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, 0.0, batch_first=True, norm_first=True)
        self.body, self.out = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), nn.Linear(d, VAL)
    def forward(self, i): return self.out(self.body(self.tok(i) + self.pos.weight)[:, -1])
def prompt(who, shown=None):
    c = torch.full((len(who), 6), PAD)
    if shown: c[:, 0::2], c[:, 1::2] = shown[0], E + shown[1]
    return torch.cat([c, torch.full((len(who), 1), ASK), who[:, None]], 1)
def find(who, facts, hit=True):
    n = len(who); names = torch.randint(0, E, (n, 3)); names = torch.where(names == who[:, None], (names + 1) % E, names)
    if hit: names[torch.arange(n), torch.randint(0, 3, (n,))] = who
    return names, facts[names]
m = Reader(); opt = torch.optim.AdamW(m.parameters(), lr=2e-3); S = 1400; seen = torch.zeros(E)
for i in range(S):
    opt.param_groups[0]["lr"] = 2e-3 * min(1, 2 * (1 - i / S)); a = torch.multinomial(w, 32, replacement=True); seen += torch.bincount(a, minlength=E)
    facts = torch.randint(0, VAL, (E,)); b = torch.randint(0, E, (96,)); x = torch.cat([prompt(a), prompt(b, find(b, facts))])
    opt.zero_grad(); F.cross_entropy(m(x), torch.cat([truth[a], facts[b]])).backward(); opt.step()
m.eval()
with torch.no_grad():
    e = torch.arange(E); conf, g = m(prompt(e)).softmax(1).max(1); ok = (g == truth); rag = m(prompt(e, find(e, truth))).argmax(1) == truth; bad = m(prompt(e, find(e, truth, False))).argmax(1) == truth
bins = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 1e9)]; lab = ["under 5", "5–9", "10–19", "20–39", "40 or\nmore"]; A, B, C, K = [], [], [], []
for lo, hi in bins:
    k = (seen >= lo) & (seen < hi); K.append(int(k.sum())); [L.append(v[k].float().mean().item() * 100) for L, v in ((A, ok), (B, rag), (C, bad))]
print(K, np.round(A), np.round(B), np.round(C), rag.float().mean(), bad.float().mean())
fig, ax = plt.subplots(figsize=(8.8, 4.6)); ax.plot(B, "s--", color=GREEN, lw=2.5, ms=8, label="right page in the prompt"); ax.plot(A, "o-", color=BLUE, lw=2.5, ms=8, label="no page: answer from memory"); ax.plot(C, "^:", color=ORANGE, lw=2.5, ms=9, label="three wrong pages in the prompt")
ax.set_xticks(range(5), lab); ax.set(xlabel="how often the fact was seen in training", ylabel="right answers (%)", ylim=(-3, 104), title="Memory fails on rare facts, search helps, until it misses"); ax.title.set_fontsize(13.5); ax.legend(frameon=False, fontsize=11.5, loc=(.42, .2)); save(fig, "topic-5-memory.svg")
ts = np.linspace(0, .98, 50); W, N = [], []
for t in ts: a = conf >= t; W.append((a & ~ok).float().mean().item() * 100); N.append((~a).float().mean().item() * 100)
W, N = np.array(W), np.array(N); print([(round(t, 2), round(a), round(b)) for t, a, b in zip(ts[::5], W[::5], N[::5])])
fig, ax = plt.subplots(figsize=(8.6, 4.5)); ax.stackplot(ts, 100 - W - N, W, N, colors=["#9ED3B9", "#F2A66B", "#E5E7EB"]); ax.set(xlim=(0, .98), ylim=(0, 100), xlabel="answer only if the confidence is at least t", ylabel="share of all questions (%)", title="A threshold trades answers for false statements")
ax.text(.3, 25, "right answers", fontsize=13, ha="center", color=INK); ax.text(.13, 100 - W[6] / 2 - 4, "false\nstatements", fontsize=12, ha="center", va="center", color=INK); ax.text(.8, 82, "“I do not know”", fontsize=13, ha="center", color=INK); save(fig, "topic-5-threshold.svg")
