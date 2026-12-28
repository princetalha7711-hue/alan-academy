"""Graphs for Module 10, Topic 2. All data are made up by the code: random graphs with four groups. Real training runs on the CPU."""
import numpy as np, torch, torch.nn.functional as F
from torch import nn
from sklearn.linear_model import LogisticRegression
from matplotlib.patches import Circle
from style import *
torch.set_num_threads(1)

def graph(h, seed=0, n=600, c=4, deg=8):
    g = torch.Generator().manual_seed(seed); y = torch.arange(n) % c; same = y[:, None] == y[None]
    p = torch.where(same, h * deg / (n / c), (1 - h) * deg / (n - n / c)); A = (torch.rand(n, n, generator=g) < p).float().triu(1); A = A + A.T
    return A, F.normalize(torch.randn(c, 16, generator=g), dim=1)[y] * 1.8 + torch.randn(n, 16, generator=g), y

def gcn_matrix(A): A = A + torch.eye(len(A)); d = A.sum(1).rsqrt(); return d[:, None] * A * d

class Net(nn.Module):
    def __init__(self, kind, A):
        super().__init__(); self.kind = kind; k = 2 if kind == "own" else 1; self.a, self.b = nn.Linear(16 * k, 32), nn.Linear(32 * k, 4)
        self.P = gcn_matrix(A) if kind == "gcn" else A / A.sum(1, keepdim=True).clamp(min=1)
    def mix(self, x): return x if self.kind == "mlp" else self.P @ x if self.kind == "gcn" else torch.cat([x, self.P @ x], 1)
    def forward(self, x): return self.b(self.mix(F.dropout(F.relu(self.a(self.mix(x))), .5, self.training)))

def split(y, seed, per=10):
    p = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed)); tr = torch.cat([p[y[p] == c][:per] for c in range(4)]); te = torch.ones(len(y), dtype=bool); te[tr] = False
    return tr, te

def run(kind, h, seed):
    A, X, y = graph(h, seed); tr, te = split(y, seed); torch.manual_seed(seed); f = Net(kind, A); o = torch.optim.AdamW(f.parameters(), .01, weight_decay=5e-3)
    for _ in range(150): f.train(); loss = F.cross_entropy(f(X)[tr], y[tr]); o.zero_grad(); loss.backward(); o.step()
    f.eval(); return 100 * (f(X).argmax(1) == y)[te].float().mean().item()

def dots(ax, pos, edges, cols, labels=None, r=.24, fs=13):
    for a, b in edges: ax.plot(*zip(pos[a], pos[b]), color=GREY, lw=2, zorder=1)
    for i, (q, c) in enumerate(zip(pos, cols)):
        ax.add_patch(Circle(q, r, fc=c, ec=INK, lw=1.3, zorder=2)); ax.text(*q, labels[i] if labels else "", ha="center", va="center", fontsize=fs, zorder=3, color=INK)

# 1. a graph and its matrix, and one round of messages
fig, (a, b, c) = plt.subplots(1, 3, figsize=(11, 4)); pos = [(0, 1), (1, 1.8), (1, .2), (2.1, 1), (3.1, 1)]; E = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]
dots(a, pos, E, [PALE] * 5, list("ABCDE")); a.set_title("Graph"); a.set(xlim=(-.4, 3.5), ylim=(-.4, 2.4), aspect="equal"); a.axis("off")
M = np.zeros((5, 5), int)
for i, j in E: M[i, j] = M[j, i] = 1
b.imshow(M, cmap="Blues", vmax=2); b.set_xticks(range(5), "ABCDE"); b.set_yticks(range(5), "ABCDE"); b.tick_params(length=0); b.set_title("Adjacency matrix")
for i in range(5):
    for j in range(5): b.text(j, i, M[i, j], ha="center", va="center")
dots(c, pos, E, ["#F8D5B8", "#F8D5B8", PALE, "#F8D5B8", "white"], ["A", "B", "C", "D", "E"])
for q in (0, 1, 3):
    p0, p1 = np.array(pos[q]), np.array(pos[2]); u = (p1 - p0) / np.linalg.norm(p1 - p0); c.annotate("", p1 - .27 * u, p0 + .27 * u, arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.6), zorder=4)
c.set_title("One round: messages to C"); c.set(xlim=(-.4, 3.5), ylim=(-.4, 2.4), aspect="equal"); c.axis("off"); fig.tight_layout(); save(fig, "topic-2-messages.svg")

# 2. equal for message passing
fig, ax = plt.subplots(figsize=(9, 3.6)); t = np.pi / 6 + np.arange(6) * np.pi / 3; hexa = [(1.3 * np.cos(q), 1.3 * np.sin(q)) for q in t]
tri = lambda x: [(x + .85 * np.cos(q), .85 * np.sin(q) - .15) for q in (np.pi / 2, np.pi * 7 / 6, np.pi * 11 / 6)]
dots(ax, hexa, [(i, (i + 1) % 6) for i in range(6)], [PALE] * 6); dots(ax, tri(4) + tri(6.4), [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)], ["#F8D5B8"] * 6)
ax.text(0, -1.9, "one ring of six", ha="center"); ax.text(5.2, -1.9, "two triangles", ha="center"); ax.set(xlim=(-1.8, 7.7), ylim=(-2.2, 1.7), aspect="equal"); ax.axis("off"); ax.set_title("Every node sees two equal neighbours"); save(fig, "topic-2-twins.svg")

# 3. how alike neighbours are
H = [.05, .25, .4, .6, .8, .95]; fig, ax = plt.subplots(figsize=(8.4, 4.8))
for kind, n, col, m in (("mlp", "no graph (MLP)", GREY, "s"), ("gcn", "GCN", BLUE, "o"), ("own", "own vector kept apart", ORANGE, "^")):
    v = np.array([[run(kind, h, s) for s in range(5)] for h in H]); print(kind, v.mean(1).round(1), v.std(1).round(1)); ax.errorbar(H, v.mean(1), v.std(1), marker=m, color=col, lw=2.2, capsize=3, label=n)
ax.axvline(.25, color=INK, ls=":", lw=1.2); ax.text(.26, 22, "edges ignore the class", fontsize=11); ax.set(xlabel="share of edges inside a class (homophily)", ylabel="test accuracy (%)", title="A graph helps only if you use it rightly", ylim=(15, 104)); ax.legend(frameon=False, loc="lower right"); ax.grid(alpha=.25); save(fig, "topic-2-homophily.svg")

# 4. smoothing alone
A, X, y = graph(.8); P = gcn_matrix(A); v = (A.sum(1) + 1).sqrt(); v = v / v.norm(); lam = torch.linalg.eigvalsh(P); l2 = max(lam[-2].item(), -lam[0].item()); print("second eigenvalue", l2)
acc = lambda Z: 100 * np.mean([LogisticRegression(max_iter=1000).fit(Z[tr], y[tr]).score(Z[te], y[te]) for tr, te in (split(y, s) for s in range(5))])
K = list(range(0, 11)) + [12, 16, 20, 24, 32, 48, 64]; Z, W = X.clone(), X.clone(); left, plain, scaled, restart = [], [], [], []
for k in range(65):
    if k in K: left.append(((Z - v[:, None] * (v @ Z)).norm() / Z.norm()).item()); plain.append(acc(Z)); scaled.append(acc((Z - Z.mean(0)) / Z.std(0))); restart.append(acc(W))
    Z = P @ Z; W = .9 * P @ W + .1 * X
for n, q in (("left", left), ("plain", plain), ("scaled", scaled), ("restart", restart)): print(n, dict(zip(K, np.round(q, 4))))
fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.6)); a.semilogy(K, left, "o-", color=BLUE, ms=5, label="measured"); a.semilogy(K, [left[K.index(16)] * l2 ** (k - 16) for k in K], "--", color=INK, label=f"slope of {l2:.2f}ᵏ"); a.set(xlabel="rounds of averaging, k", ylabel="share that differs between nodes", title="Differences die out", ylim=(1e-5, 3)); a.legend(frameon=False)
b.plot(K, restart, "^-", color=GREEN, ms=5, label="10% of the start mixed in"); b.plot(K, scaled, "s-", color=ORANGE, ms=5, label="plain, then rescaled"); b.plot(K, plain, "o-", color=BLUE, ms=5, label="plain averaging"); b.axhline(25, color=GREY, ls=":"); b.set(xlabel="rounds of averaging, k", ylabel="test accuracy (%)", title="First help, then harm", ylim=(0, 104)); b.legend(framealpha=1, edgecolor="white", fontsize=11, loc=(.02, .02))
for q in (a, b): q.grid(alpha=.25)
fig.tight_layout(); save(fig, "topic-2-smoothing.svg")
