"""Graphs for Module 4, Topic 3. Data: random inputs, and handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
from style import *
torch.set_num_threads(1)
he = lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu")
def normal(s): return lambda w: nn.init.normal_(w, 0, s)
def deep(depth, width, act, init, n_in, n_out=10, seed=0):
    torch.manual_seed(seed); s = [n_in] + [width] * depth; L = []
    for a, b in zip(s, s[1:]): L += [nn.Linear(a, b), act()]
    m = nn.Sequential(*L, nn.Linear(width, n_out))
    if init:
        for l in m:
            if isinstance(l, nn.Linear): init(l.weight); nn.init.zeros_(l.bias)
    return m

# 1. size of signal and gradient, 20 ReLU layers of 100 neurons
torch.manual_seed(1); inp = torch.randn(500, 100); lab = torch.randint(0, 10, (500,)); fig, (a, b) = plt.subplots(2, 1, figsize=(8, 10.4)); depth = 20
for name, init, c, mk in (("std 0.2", normal(.2), ORANGE, "^"), ("He", he, GREEN, "o"), ("Xavier", nn.init.xavier_normal_, BLUE, "s"), ("PyTorch default", None, "#7A55C7", "D"), ("std 0.01", normal(.01), GREY, "v")):
    m = deep(depth, 100, nn.ReLU, init, 100); x = inp; S = []
    with torch.no_grad():
        for l in m[:-1]:
            x = l(x)
            if isinstance(l, nn.ReLU): S.append(x.pow(2).mean().sqrt().item())
    nn.functional.cross_entropy(m(inp), lab).backward(); G = [m[2 * i].weight.grad.pow(2).mean().sqrt().item() for i in range(depth)]
    print(name, "signal", ["%.2g" % S[i] for i in (0, 9, 19)], "grad", ["%.2g" % G[i] for i in (0, 9, 19)])
    for ax, v in ((a, S), (b, G)):
        v = np.array(v); v[v < 1e-12] = np.nan; ax.plot(range(1, depth + 1), v, marker=mk, ms=6, lw=2, c=c, label=name)
for ax, t in ((a, "Forward: size of the signal"), (b, "Backward: size of the gradient")): ax.set_yscale("log"); ax.set(title=t, xlabel="hidden layer", ylabel="typical size (log scale)", xticks=(1, 5, 10, 15, 20))
a.set_ylim(1e-12, 1e4); a.legend(frameon=False, loc="lower left", fontsize=11.5); fig.tight_layout(); save(fig, "topic-3-signals.svg")

# 2. what tanh neurons give out in layers 1, 4 and 8
fig, axs = plt.subplots(3, 3, figsize=(9.5, 8), sharex=True, sharey=True)
for r, (name, init, c) in enumerate((("too small\nstd 0.03", normal(.03), GREY), ("Xavier\nstd 0.1", nn.init.xavier_normal_, BLUE), ("too large\nstd 0.5", normal(.5), ORANGE))):
    m = deep(8, 100, nn.Tanh, init, 100); x = inp; k = 0
    with torch.no_grad():
        for l in m[:-1]:
            x = l(x)
            if isinstance(l, nn.Tanh):
                k += 1
                if k in (1, 4, 8): ax = axs[r][(1, 4, 8).index(k)]; v = x.flatten().numpy(); ax.hist(v, np.linspace(-1, 1, 41), color=c, weights=np.full(v.size, 100 / v.size)); print(name.split("\n")[0], k, "std", v.std().round(4), "beyond 0.95:", (abs(v) > .95).mean().round(3))
    axs[r][0].set_ylabel(name + "\n% of outputs", fontsize=12)
for ax, k in zip(axs[0], (1, 4, 8)): ax.set_title(f"layer {k}")
for ax in axs[2]: ax.set_xlabel("output of tanh")
axs[0][0].set_ylim(0, 60); fig.tight_layout(); save(fig, "topic-3-tanh.svg")

# 3. training a network with 10 hidden layers
X, y = load_digits(return_X_y=True); X = torch.tensor(X, dtype=torch.float32); y = torch.tensor(y); X = (X - X[:1000].mean()) / X[:1000].std(); fig, ax = plt.subplots(figsize=(8, 5))
for name, init, c, mk in (("He", he, GREEN, "o"), ("Xavier", nn.init.xavier_normal_, BLUE, "s"), ("PyTorch default", None, "#7A55C7", "D")):
    R = []
    for s in range(3):
        m = deep(10, 64, nn.ReLU, init, 64, seed=s); opt = torch.optim.SGD(m.parameters(), lr=.05); torch.manual_seed(s); A = []
        for e in range(12):
            for i in torch.randperm(1000).split(50): opt.zero_grad(); nn.functional.cross_entropy(m(X[i]), y[i]).backward(); opt.step()
            with torch.no_grad(): A.append((m(X[1000:]).argmax(1) == y[1000:]).float().mean().item() * 100)
        R.append(A)
    R = np.array(R); ax.plot(range(1, 13), R.mean(0), marker=mk, lw=2.5, c=c, label=name); ax.fill_between(range(1, 13), R.min(0), R.max(0), color=c, alpha=.15); print(name, R[:, 7].round(1), R[:, -1].round(1))
ax.axhline(10, c=GREY, ls=":", lw=2); ax.set(title="10 hidden ReLU layers, digits", xlabel="epoch", ylabel="validation accuracy (%)", ylim=(0, 100)); ax.legend(frameon=False, loc=(.62, .13), fontsize=12); save(fig, "topic-3-training.svg")
