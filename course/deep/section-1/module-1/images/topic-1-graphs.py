"""Graphs for Topic 1. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from style import *

# 1. AI, machine learning, deep learning
fig, ax = plt.subplots(figsize=(8, 5))
for w, h, y, c in ((9.6, 5.8, 0, "#EEF1F6"), (7, 4.1, -.6, "#C9D8F7"), (4.3, 2.2, -1.25, BLUE)):
    ax.add_patch(Ellipse((0, y), w, h, fc=c, ec="white", lw=2))
ax.text(0, 2.15, "Artificial intelligence", ha="center", weight="bold", color=INK)
ax.text(0, 1.72, "hand-written rules, search, planning", ha="center", fontsize=11, color=INK)
ax.text(0, .82, "Machine learning", ha="center", weight="bold", color=INK)
ax.text(0, .39, "decision trees, linear regression", ha="center", fontsize=11, color=INK)
ax.text(0, -1.15, "Deep learning", ha="center", weight="bold", color="white")
ax.text(0, -1.58, "networks with many layers", ha="center", fontsize=11, color="white")
ax.set(xlim=(-5, 5), ylim=(-3, 3)); ax.axis("off"); save(fig, "topic-1-nested.svg")

# 2. Simple parts become complex parts
fig, ax = plt.subplots(figsize=(9, 3.4))
for i, (t, s, c) in enumerate((("Photo", "raw pixel\nnumbers", "#EEF1F6"), ("Layer 1", "edges", "#C9D8F7"), ("Layer 2", "corners and\noutlines", "#9DB8F0"), ("Layer 3", "parts, like\na wheel", "#6A8FE4"), ("Output", "\"car\"", BLUE))):
    x = i * 2.35; dark = i > 3
    ax.add_patch(FancyBboxPatch((x, 0), 1.75, 1.7, boxstyle="round,pad=.02,rounding_size=.12", fc=c, ec="none"))
    ax.text(x + .875, 1.2, t, ha="center", weight="bold", color="white" if dark else INK)
    ax.text(x + .875, .5, s, ha="center", va="center", fontsize=11, color="white" if dark else INK)
    if i < 4: ax.add_patch(FancyArrowPatch((x + 1.82, .85), (x + 2.28, .85), arrowstyle="-|>", mutation_scale=16, color=INK))
ax.set(xlim=(-.1, 11.3), ylim=(-.1, 1.9)); ax.axis("off"); save(fig, "topic-1-layers.svg")

# 3. A real network learning, round by round
X, y = load_digits(return_X_y=True); X = X / 16
Xa, Xb, ya, yb = train_test_split(X, y, test_size=.3, random_state=0, stratify=y)
net = MLPClassifier((32, 32), learning_rate_init=.002, random_state=0); wrong = []
for _ in range(40):
    net.partial_fit(Xa, ya, classes=range(10)); wrong.append(100 * (1 - net.score(Xb, yb)))
fig, ax = plt.subplots(figsize=(8, 4.4)); ax.plot(range(1, 41), wrong, color=BLUE, lw=2.5, marker="o", ms=4)
ax.set(title="A small network learning to read digits", xlabel="Rounds through the training examples (epochs)", ylabel="Wrong answers on new digits (%)", ylim=(0, 100)); ax.grid(alpha=.25)
for i in (0, 9, 39): ax.annotate(f"{wrong[i]:.1f}%", (i + 1, wrong[i]), xytext=(8, 10), textcoords="offset points", weight="bold", color=INK)
save(fig, "topic-1-learning.svg"); print("wrong after 1, 10, 40 rounds:", [round(wrong[i], 1) for i in (0, 9, 39)], "test digits:", len(yb), "train:", len(ya))

# 4. How the number of examples changes the result (average of 5 repeats)
sizes = [30, 60, 120, 250, 500, len(ya)]; res = {"Neural network": [], "Simple linear model": []}
for n in sizes:
    a, b = [], []
    for seed in range(5):
        i = np.random.default_rng(seed).permutation(len(ya))[:n]
        a.append(MLPClassifier((64, 64), max_iter=600, random_state=seed).fit(Xa[i], ya[i]).score(Xb, yb))
        b.append(LogisticRegression(max_iter=2000).fit(Xa[i], ya[i]).score(Xb, yb))
    res["Neural network"].append(100 * np.mean(a)); res["Simple linear model"].append(100 * np.mean(b))
fig, ax = plt.subplots(figsize=(8, 4.4))
for (k, v), c, m in zip(res.items(), (BLUE, ORANGE), "os"): ax.plot(sizes, v, color=c, marker=m, lw=2.5, label=k)
ax.set(title="More examples, better answers", xlabel="Training digits (each step about doubles)", ylabel="Correct on new digits (%)", ylim=(0, 100)); ax.set_xscale("log"); ax.set_xticks(sizes, sizes); ax.minorticks_off(); ax.grid(alpha=.25); ax.legend(frameon=False, loc="lower right")
save(fig, "topic-1-examples.svg"); print(sizes); print({k: [round(x, 1) for x in v] for k, v in res.items()})
