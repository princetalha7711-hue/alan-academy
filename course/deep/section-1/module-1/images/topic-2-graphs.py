"""Graphs for Topic 2. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn."""
import numpy as np
from matplotlib.patches import Rectangle
from sklearn.datasets import load_digits
from style import *

def grid(ax, x, y, vals, c=PALE, s=.8, fs=12, ec=BLUE):
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((x + j * s, y - i * s), s, s, fc=c, ec=ec, lw=1.2)); ax.text(x + (j + .5) * s, y - i * s + s / 2, v, ha="center", va="center", fontsize=fs, color=INK)

# 1. scalar, vector, matrix, 3-axis tensor
fig, ax = plt.subplots(figsize=(10, 3.4))
grid(ax, 0, 0, [[7]]); grid(ax, 2.2, .8, [[7], [2], [5]]); grid(ax, 4.6, .8, [[7, 2, 5], [1, 0, 3], [4, 9, 6]])
for k in (2, 1, 0): grid(ax, 8.6 + k * .35, .8 + k * .35, [[7, 2, 5], [1, 0, 3], [4, 9, 6]] if k == 0 else [["", "", ""]] * 3, c=("#E8F1FD", "#C9D8F7", "#9DB8F0")[k])
for x, t, s in ((.4, "Scalar", "0 axes\nshape ()"), (2.6, "Vector", "1 axis\nshape (3,)"), (5.8, "Matrix", "2 axes\nshape (3, 3)"), (10.1, "Tensor", "3 axes\nshape (3, 3, 3)")):
    ax.text(x, -1.5, t, ha="center", weight="bold", color=INK); ax.text(x, -1.7, s, ha="center", va="top", fontsize=11, color=INK)
ax.set(xlim=(-.9, 12), ylim=(-2.7, 2.6), aspect="equal"); ax.axis("off"); save(fig, "topic-2-tensors.svg")

# 2. a picture is a table of numbers
im = load_digits().images[0].astype(int)
fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.6)); a.imshow(im, cmap="gray_r"); a.set_title("What we see"); a.axis("off")
b.imshow(im, cmap="gray_r", alpha=.28); b.set_title("What the computer holds"); b.axis("off")
for i in range(8):
    for j in range(8): b.text(j, i, im[i, j], ha="center", va="center", fontsize=12.5, color=INK)
save(fig, "topic-2-digit.svg")

# 3. matrix multiplication
A = np.array([[1, 2, 0], [3, 1, 1]]); B = np.array([[2, 1], [0, 4], [5, 2]]); C = A @ B
fig, ax = plt.subplots(figsize=(9, 3.4)); grid(ax, 0, .4, A); grid(ax, 3.6, .8, B); grid(ax, 6.4, .4, C, c="#F3F4F6", ec=GREY)
for j in range(3): ax.add_patch(Rectangle((j * .8, .4), .8, .8, fc=BLUE, alpha=.3))
for i in range(3): ax.add_patch(Rectangle((3.6, .8 - i * .8), .8, .8, fc=ORANGE, alpha=.35))
ax.add_patch(Rectangle((6.4, .4), .8, .8, fill=False, ec=INK, lw=3)); ax.text(3, .35, "@", ha="center", fontsize=20); ax.text(5.8, .35, "=", ha="center", fontsize=20)
for x, t in ((1.2, "shape (2, 3)"), (4.4, "shape (3, 2)"), (7.2, "shape (2, 2)")): ax.text(x, -1.35, t, ha="center", color=INK)
ax.text(4, 2.1, "first row times first column:  1×2 + 2×0 + 0×5 = 2", ha="center", weight="bold", color=INK)
ax.set(xlim=(-.2, 8.2), ylim=(-1.7, 2.5), aspect="equal"); ax.axis("off"); save(fig, "topic-2-matmul.svg"); print(C)

# 4. broadcasting
fig, ax = plt.subplots(figsize=(9.6, 3.2)); P = np.array([[10, 20, 30], [40, 50, 60]]); v = np.array([1, 2, 3])
grid(ax, 0, .4, P); grid(ax, 3.6, .4, [v]); grid(ax, 3.6, -.4, [v], c="white", ec="#9DB8F0"); grid(ax, 7.2, .4, P + v, c="#F3F4F6", ec=GREY)
ax.text(3, .35, "+", ha="center", fontsize=20); ax.text(6.6, .35, "=", ha="center", fontsize=20)
for x, t in ((1.2, "shape (2, 3)"), (4.8, "shape (3,)\npale row: reused, not stored"), (8.4, "shape (2, 3)")): ax.text(x, -.75, t, ha="center", va="top", color=INK, fontsize=11.5)
ax.set(xlim=(-.2, 9.8), ylim=(-1.8, 1.5), aspect="equal"); ax.axis("off"); save(fig, "topic-2-broadcast.svg")

# 5. what the order setting of reshape does
flat = im.reshape(-1); fig, axs = plt.subplots(1, 3, figsize=(10, 3.8))
for ax, (t, p) in zip(axs, (("reshape(8, 8)\norder='C' (default)", flat.reshape(8, 8)), ("reshape(8, 8, order='F')\nrows and columns swap", flat.reshape(8, 8, order="F")), ("reshape(4, 16)\nright count, wrong shape", flat.reshape(4, 16)))):
    ax.imshow(p, cmap="gray_r"); ax.set_title(t, fontsize=12.5); ax.set(xlabel="column", ylabel="row"); ax.set_xticks([0, p.shape[1] - 1]); ax.set_yticks([0, p.shape[0] - 1])
fig.tight_layout(); save(fig, "topic-2-reshape.svg")
