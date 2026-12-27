"""Graphs for Topic 5. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn. Curves and items are made up."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from matplotlib.patches import Circle
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from style import *

# 1. a 3-4-4-2 network
S = [3, 4, 4, 2]; fig, ax = plt.subplots(figsize=(9.4, 5)); pos = [[(i * 2.9, (j - (n - 1) / 2) * 1.05) for j in range(n)] for i, n in enumerate(S)]
for a, b in zip(pos, pos[1:]):
    for p in a:
        for q in b: ax.plot(*zip(p, q), color="#9DB8F0", lw=1.2, zorder=1)
for i, (c, l) in enumerate(zip(pos, ("Input", "Hidden 1", "Hidden 2", "Output"))):
    for p in c: ax.add_patch(Circle(p, .33, fc=("#F3F4F6", "#C9D8F7", "#C9D8F7", "#E7F6EC")[i], ec=INK, lw=1.3, zorder=2))
    ax.text(i * 2.9, 2.35, l, ha="center", weight="bold", color=INK); ax.text(i * 2.9, -2.45, "no parameters" if i == 0 else f"{S[i]} biases", ha="center", fontsize=12, color=INK)
    if i: ax.text(i * 2.9 - 1.45, -3.0, f"{S[i-1]} × {S[i]} = {S[i-1]*S[i]} weights", ha="center", fontsize=10.5, color=BLUE, weight="bold")
ax.set(xlim=(-1, 9.7), ylim=(-3.2, 2.7), aspect="equal"); ax.axis("off"); save(fig, "topic-5-network.svg")

# 2. width: more bends, placed by hand
f = lambda h: 15 - 8 * np.cos(2 * np.pi * (h - 4) / 24); h = np.linspace(0, 24, 1001)
fig, axs = plt.subplots(1, 3, figsize=(10.5, 4), sharey=True)
for ax, n in zip(axs, (2, 4, 16)):
    t = np.linspace(0, 24, n + 1); y = f(0) + np.maximum(0, h[:, None] - t[:-1]) @ np.diff(np.diff(f(t)) / np.diff(t), prepend=0); e = abs(y - f(h)).max(); print(n, "neurons, largest error", e)
    ax.plot(h, f(h), color=ORANGE, lw=5, alpha=.45, label="target curve"); ax.plot(h, y, color=BLUE, lw=2.2, label="network"); ax.set(title=f"{n} neurons\nlargest error {e:.1f} °C", xlabel="Hour of the day", xticks=(0, 6, 12, 18, 24), ylim=(0, 26)); ax.title.set_fontsize(13); ax.grid(alpha=.25)
axs[0].set_ylabel("Temperature (°C)"); axs[0].legend(frameon=False, loc="lower right", fontsize=11); fig.tight_layout(); save(fig, "topic-5-width.svg")

# 3. depth: the same fold again and again
x = np.linspace(0, 1, 1025); fig, axs = plt.subplots(1, 4, figsize=(11, 3.3), sharey=True); y = x; k = 0
for m in range(1, 6):
    y = 2 * np.maximum(0, y) - 4 * np.maximum(0, y - .5)
    if m in (1, 2, 3, 5): ax = axs[k]; k += 1; p = (np.diff(np.sign(np.diff(y))) != 0).sum() + 1; ax.plot(x, y, color=BLUE, lw=1.8); ax.set(title=f"{m} layer{'s' * (m > 1)}\n{p} pieces", xlabel="Input", xticks=(0, 1)); ax.title.set_fontsize(13)
axs[0].set_ylabel("Output"); fig.tight_layout(); save(fig, "topic-5-depth.svg")

# 4. width on real digits, average of 3 starts
X, y = load_digits(return_X_y=True); A, B, a, b = train_test_split(X / 16, y, test_size=.3, random_state=0, stratify=y); W = [1, 2, 4, 8, 16, 32, 64, 128]
r = [100 * np.mean([MLPClassifier((w,), max_iter=60, tol=0, n_iter_no_change=99, learning_rate_init=.002, random_state=k).fit(A, a).score(B, b) for k in range(3)]) for w in W]; print(W, np.round(r, 1))
fig, ax = plt.subplots(figsize=(8, 4.5)); ax.plot(W, r, color=BLUE, marker="o", lw=2.5); ax.set_xscale("log"); ax.set_xticks(W, W); ax.minorticks_off(); ax.grid(alpha=.25)
for i in (0, 3, 7): ax.annotate(f"{r[i]:.0f}%", (W[i], r[i]), xytext=(4 if i else 8, -20 if i else -12), textcoords="offset points", weight="bold", ha="center" if i else "left")
ax.set(title="Digits: the first neurons matter most", xlabel="Neurons in the one hidden layer (each step doubles)", ylabel="Correct on new digits (%)", ylim=(0, 105)); save(fig, "topic-5-digits.svg")

# 5. the recycling network of the project
step = lambda z: np.where(z > 0, 1., 0.)
net = lambda P: (step(P @ [[1, 0, 1, 0], [0, 1, 0, 1]] + np.array([-100, -18, -1000, -40])) @ np.array([[0, 0, 2, 0], [0, 1, 0, 0], [0, 0, 0, 3], [0, 0, 0, 3]]) + [.5, 0, 0, 0]).argmax(1)
g, c = np.meshgrid(np.linspace(0, 1300, 651), np.linspace(0, 60, 301)); Z = net(np.c_[g.ravel(), c.ravel()]).reshape(g.shape)
fig, ax = plt.subplots(figsize=(8.6, 5.2)); ax.contourf(g, c, Z, levels=[-.5, .5, 1.5, 2.5, 3.5], colors=["#D5D9DF", "#FBE3D2", "#D9EFE4", "#D9E5FB"])
for n, x, y, dx, dy, ha in (("can", 15, 12, 8, 1, "left"), ("tin", 60, 11, 6, -13, "left"), ("cap", 2, 3, 9, -2, "left"), ("water bottle", 25, 25, 8, 6, "left"), ("shampoo", 50, 20, 8, -3, "left"), ("jam jar", 200, 11, 9, -4, "left"), ("wine bottle", 450, 30, 9, -4, "left"), ("plastic crate", 90, 55, 9, -4, "left"), ("frying pan", 1200, 38, 0, -18, "center")):
    ax.plot(x, y, "o", color=INK, ms=6, clip_on=False, zorder=3); ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=11)
for t, x, y in (("GLASS", 640, 14), ("CHECK BY HAND", 640, 49)): ax.text(x, y, t, ha="center", weight="bold", color=GREY)
for t, p, q in (("PLASTIC", (60, 34), (230, 35)), ("METAL", (85, 6), (230, 4))): ax.annotate(t, p, xytext=q, weight="bold", color=GREY, va="center", arrowprops=dict(arrowstyle="-|>", color=GREY))
ax.set(title="The bins chosen by the hand-set network", xlabel="Weight (g)", ylabel="Longest side (cm)", xlim=(0, 1300), ylim=(0, 60)); save(fig, "topic-5-recycling.svg")
