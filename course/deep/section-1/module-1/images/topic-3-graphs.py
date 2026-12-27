"""Graphs for Topic 3. Data: Breast Cancer Wisconsin (Diagnostic), UCI, CC BY 4.0, as shipped with scikit-learn."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from sklearn.datasets import load_breast_cancer
from style import *

# 1. the parts of a neuron
fig, ax = plt.subplots(figsize=(9.6, 4.2))
def box(x, y, w, h, t, c=PALE, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.02,rounding_size=.12", fc=c, ec=BLUE, lw=1.2)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=INK, **k)
arrow = lambda a, b: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=INK, lw=1.4))
box(0, 2.2, 2, 1, "temperature\n25"); box(0, .4, 2, 1, "wind\n10")
arrow((2.1, 2.7), (4.32, 2.05)); arrow((2.1, .9), (4.32, 1.55))
ax.text(3.25, 2.75, "weight 2\n2 × 25 = 50", ha="center", fontsize=12, color=BLUE, weight="bold"); ax.text(3.25, .3, "weight −1\n−1 × 10 = −10", ha="center", fontsize=12, color=ORANGE, weight="bold")
ax.add_patch(Circle((4.95, 1.8), .62, fc="#C9D8F7", ec=BLUE, lw=1.5)); ax.text(4.95, 1.8, "add", ha="center", va="center", weight="bold")
box(4.15, 3.3, 1.6, .7, "bias −30", c="#F3F4F6"); arrow((4.95, 3.26), (4.95, 2.46))
arrow((5.6, 1.8), (7.0, 1.8)); ax.text(6.28, 2.0, "z = 10", ha="center", fontsize=12, weight="bold")
box(7.05, 1.3, 1.5, 1, "step\nz > 0 ?"); arrow((8.62, 1.8), (9.5, 1.8)); box(9.55, 1.3, 1.2, 1, "1\nopen", c="#E7F6EC", weight="bold")
for x, t in ((1, "inputs"), (4.95, "weighted sum"), (7.8, "activation"), (10.15, "output")): ax.text(x, -.3, t, ha="center", fontsize=12, color=GREY)
ax.set(xlim=(-.1, 10.9), ylim=(-.5, 4.2), aspect="equal"); ax.axis("off"); save(fig, "topic-3-neuron.svg")

# 2. the bias slides the line
fig, ax = plt.subplots(figsize=(8, 4.8)); t = np.linspace(5, 35, 2)
for b, c, s in ((-20, GREEN, "--"), (-30, BLUE, "-"), (-45, ORANGE, ":")): ax.plot(t, 2 * t + b, c=c, ls=s, lw=2.8, label=f"bias −{-b}")
ax.fill_between([15, 35], [0, 40], 0, color=BLUE, alpha=.1)
for n, x, y in (("Monday", 25, 10), ("Tuesday", 18, 20), ("Wednesday", 20, 10)):
    ax.plot(x, y, "o", ms=9, color=INK); ax.annotate(n, (x, y), xytext=(8, -16) if n == "Monday" else (-10, 6), ha="left" if n == "Monday" else "right", textcoords="offset points", bbox=dict(fc="white", ec="none", alpha=.8, pad=1))
ax.text(29.4, 1.6, "open (for bias −30)", color=BLUE, ha="center", weight="bold"); ax.text(9.2, 33, "closed", ha="center", weight="bold")
ax.set(title="The bias slides the boundary", xlabel="Temperature (°C)", ylabel="Wind (km/h)", xlim=(5, 35), ylim=(0, 40)); ax.grid(alpha=.25); ax.legend(frameon=True, loc="upper left", bbox_to_anchor=(0, .78)); save(fig, "topic-3-bias.svg")

# 3. AND, OR, XOR
P = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); fig, axs = plt.subplots(1, 3, figsize=(10, 3.9))
for ax, (n, y, b) in zip(axs, (("AND: both", (0, 0, 0, 1), -1.5), ("OR: at least one", (0, 1, 1, 1), -.5), ("XOR: exactly one", (0, 1, 1, 0), None))):
    for p, v in zip(P, y): ax.plot(*p, "o" if v else "X", ms=15, color=BLUE if v else ORANGE)
    if b: ax.plot([-.5, 1.6], [-b + .5, -b - 1.6], color=INK, lw=2.2)
    else: ax.text(.5, .5, "no line\nworks", ha="center", va="center", weight="bold")
    ax.set(title=n, xlim=(-.35, 1.35), ylim=(-.35, 1.35), xticks=(0, 1), yticks=(0, 1), xlabel="switch 1", aspect="equal"); ax.title.set_fontsize(14)
axs[0].set_ylabel("switch 2")
h = [plt.Line2D([], [], ls="", marker=m, ms=11, color=c, label=l) for m, c, l in (("o", BLUE, "yes (1)"), ("X", ORANGE, "no (0)"))]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.07)); save(fig, "topic-3-gates.svg")

# 4. real measurements, one straight line
d = load_breast_cancer(); n = list(d.feature_names); X = d.data[:, [n.index("worst radius"), n.index("worst concave points")]]; m = d.target == 0
fire = X @ [1, 50] - 24 > 0; print("right", (fire == m).mean(), "missed", (~fire & m).sum(), "false alarms", (fire & ~m).sum())
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(*X[~m].T, s=26, c=BLUE, alpha=.6, label="benign (357)", lw=0); ax.scatter(*X[m].T, s=34, c=ORANGE, marker="^", alpha=.7, label="malignant (212)", lw=0)
r = np.array([7, 24]); ax.plot(r, (24 - r) / 50, color=INK, lw=2.4, label="boundary, bias −24")
ax.set(title="One neuron on 569 tumour samples", xlabel="Worst radius (as given in the dataset)", ylabel="Worst concave points", xlim=(7, 37), ylim=(-.005, .3)); ax.grid(alpha=.25); ax.legend(loc="lower right", frameon=True); save(fig, "topic-3-tumours.svg")
