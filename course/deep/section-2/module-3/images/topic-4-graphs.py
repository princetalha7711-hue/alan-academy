"""Graphs for Topic 4. Valley: an exact calculation. Digits: Alpaydin and Kaynak, UCI, CC BY 4.0, as shipped with scikit-learn."""
import numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)

# 1. the long valley: loss = (x² + 20y²) / 2
def path(momentum, steps=30, lr=.09):
    w = torch.tensor([-10., 1.5], requires_grad=True); opt = torch.optim.SGD([w], lr=lr, momentum=momentum); p = [w.tolist()]
    for _ in range(steps):
        loss = .5 * (w[0] ** 2 + 20 * w[1] ** 2); opt.zero_grad(); loss.backward(); opt.step(); p.append(w.tolist())
    return np.array(p)
gx, gy = np.meshgrid(np.linspace(-11, 4, 200), np.linspace(-2.1, 2.1, 200)); f = .5 * (gx ** 2 + 20 * gy ** 2)
fig, axs = plt.subplots(2, 1, figsize=(8.4, 7.4), sharex=True)
for ax, m, c in zip(axs, (0, .6), (ORANGE, BLUE)):
    p = path(m); ax.contour(gx, gy, f, levels=[1, 4, 10, 20, 35, 55, 80], colors="#B8BEC9", linewidths=1)
    q = p[:13]; ax.plot(q[:, 0], q[:, 1], "o-", color=c, ms=5, lw=1.8); ax.plot(0, 0, "*", color=GREEN, ms=17)
    d = np.hypot(*p[12]); print("momentum", m, "distance after 12 steps", round(float(d), 3))
    ax.set(title=f"momentum = {m}: {d:.2f} from the lowest point", ylabel="weight 2", xlim=(-11, 4), ylim=(-2.1, 2.1))
axs[1].set_xlabel("weight 1"); fig.suptitle("Twelve steps in a long valley", fontsize=16, weight="bold", color=INK); fig.tight_layout(); save(fig, "topic-4-valley.svg")

# 2. moving averages with different memory
g = np.where(np.arange(60) < 30, 1., -1.) ; rng = np.random.default_rng(0); noisy = g + rng.normal(0, .8, 60)
fig, ax = plt.subplots(figsize=(8.4, 4.4)); ax.plot(noisy, ".", color=GREY, ms=8, label="gradient of each batch (made up)")
for b, c, s in ((.5, ORANGE, ":"), (.9, BLUE, "-"), (.98, GREEN, "--")):
    m, out = 0., []
    for t, v in enumerate(noisy, 1): m = b * m + (1 - b) * v; out.append(m / (1 - b ** t))
    ax.plot(out, s, color=c, lw=2.6, label=f"average with β = {b}")
ax.axhline(0, color=INK, lw=.8); ax.plot([29.5] * 2, [-3.2, 2.6], ":", color=GREY, lw=1); ax.set(title="How much the average remembers", xlabel="step", ylabel="gradient", ylim=(-3.2, 4.6)); ax.legend(fontsize=11, ncol=2, loc="upper center", frameon=False); save(fig, "topic-4-memory.svg")

# 3. optimiser against learning rate, on digits, three seeds
X, y = load_digits(return_X_y=True)
Xtr, Xva, ytr, yva = train_test_split(X / 16, y, test_size=.25, random_state=0, stratify=y)
Xtr, Xva = (torch.tensor(a, dtype=torch.float32) for a in (Xtr, Xva)); ytr, yva = torch.tensor(ytr), torch.tensor(yva); lossf = nn.CrossEntropyLoss()
def train(make, seed=0, epochs=10):
    torch.manual_seed(seed); net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)); opt = make(net.parameters()); h = []
    for _ in range(epochs):
        for b in torch.randperm(len(Xtr)).split(64):
            loss = lossf(net(Xtr[b]), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): h.append(lossf(net(Xva), yva).item())
    with torch.no_grad(): return h, (net(Xva).argmax(1) == yva).float().mean().item()
O = torch.optim
kinds = (("SGD", lambda p, r: O.SGD(p, lr=r), GREY, "s:"), ("SGD, momentum 0.9", lambda p, r: O.SGD(p, lr=r, momentum=.9), GREEN, "^--"), ("RMSprop", lambda p, r: O.RMSprop(p, lr=r), ORANGE, "D-."), ("Adam", lambda p, r: O.Adam(p, lr=r), BLUE, "o-"))
rates = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1]
fig, ax = plt.subplots(figsize=(8.4, 5.2))
for name, mk, c, s in kinds:
    a = [np.mean([train(lambda p: mk(p, r), seed)[1] for seed in range(3)]) * 100 for r in rates]; print(name, np.round(a, 1)); ax.plot(rates, a, s, color=c, lw=2.2, ms=7, label=name)
ax.set(xscale="log", title="Each optimiser has its own good range", xlabel="learning rate (each mark is about 3 times the last)", ylabel="validation accuracy (%)", ylim=(0, 104)); ax.legend(fontsize=11, ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(.5, -.15), columnspacing=1.2); ax.grid(alpha=.25); save(fig, "topic-4-rates.svg")
