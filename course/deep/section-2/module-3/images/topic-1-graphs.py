"""Graphs for Module 3, Topic 1. Every number is calculated by PyTorch when this file runs."""
import torch
from matplotlib.patches import FancyBboxPatch
from style import *

def box(ax, x, y, t, fc=PALE, ec=BLUE, w=1.7, h=.9, fs=15):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04", fc=fc, ec=ec, lw=1.8))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, color=INK)

def arrow(ax, a, b, c=BLUE, ls="-"):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=2, ls=ls, mutation_scale=16))

# 1. the recorded graph of the worked example, forward and backward
w = torch.tensor(2., requires_grad=True); b = torch.tensor(1., requires_grad=True); x, y = torch.tensor(3.), torch.tensor(10.)
p = w * x; p.retain_grad(); q = p + b; q.retain_grad(); r = q - y; r.retain_grad(); L = r ** 2; L.backward()
g = lambda t: f"{t.item():g}".replace("-", "−")
fig, ax = plt.subplots(figsize=(10, 5))
box(ax, 0, 3, f"w = {g(w)}"); box(ax, 0, 1, f"x = {g(x)}", "#F3F4F6", GREY); box(ax, 2.5, 3, f"w · x\n{g(p)}"); box(ax, 2.5, 1, f"b = {g(b)}")
box(ax, 5, 3, f"+ b\n{g(q)}"); box(ax, 7.5, 3, f"− y\n{g(r)}"); box(ax, 7.5, 1, f"y = {g(y)}", "#F3F4F6", GREY); box(ax, 10, 3, f"square\nL = {g(L)}")
for a, c in (((.92, 3), (1.58, 3)), ((.6, 1.5), (1.75, 2.5)), ((3.42, 3), (4.08, 3)), ((3.1, 1.5), (4.3, 2.5)), ((5.92, 3), (6.58, 3)), ((7.5, 1.5), (7.5, 2.5)), ((8.42, 3), (9.08, 3))): arrow(ax, a, c)
for xa, xb in ((9.8, 7.7), (7.3, 5.2), (4.8, 2.7), (2.3, .2)): arrow(ax, (xa, 3.75), (xb, 3.75), ORANGE)
for X, t in ((8.75, r.grad), (6.25, q.grad), (3.75, p.grad), (1.25, w.grad)): ax.text(X, 3.95, g(t), ha="center", color=ORANGE, weight="bold", fontsize=15)
arrow(ax, (5, 2.45), (3.5, 1), ORANGE); ax.text(4.75, 1.45, g(b.grad), color=ORANGE, weight="bold", fontsize=15)
ax.text(5, 4.6, "Orange, right to left: slopes of L (backward pass)", ha="center", color=ORANGE, fontsize=13)
ax.text(5, .05, "Blue, left to right: values (forward pass)", ha="center", color=BLUE, fontsize=13)
ax.set(xlim=(-1, 11), ylim=(-.3, 5)); ax.axis("off"); save(fig, "topic-1-graph.svg"); print(w.grad, b.grad)

# 2. clearing against building up, same start and same rate
def run(clear):
    w = torch.tensor(0., requires_grad=True); path = [0.]
    for _ in range(40):
        if clear: w.grad = None
        ((w - 3) ** 2).backward()
        with torch.no_grad(): w -= .1 * w.grad
        path.append(w.item())
    return path
fig, ax = plt.subplots(figsize=(8.6, 4.6)); A, B = run(True), run(False)
ax.plot([0, 40], [3, 3], color=GREY, ls=":", lw=2); ax.text(41, 3, "goal", va="center", color=GREY)
ax.plot(A, "-o", ms=4, color=BLUE, label="cleared before every step"); ax.plot(B, "--s", ms=4, color=ORANGE, label="never cleared")
ax.set(title="Same task, with and without clearing", xlabel="step", ylabel="value of w", ylim=(-1.2, 8.5)); ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=11.5); save(fig, "topic-1-accumulate.svg"); print(A[-1], B[-1], max(B), min(B))

# 3. a curve and its slope, the slope found by autograd
t = torch.linspace(-4, 4, 201, requires_grad=True); f = t * torch.sin(t); f.sum().backward()
fig, (a, c) = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True); xs = t.detach()
a.plot(xs, f.detach(), color=BLUE, lw=2.5); a.set(title="The curve  y = x · sin(x)", ylabel="y")
c.plot(xs, t.grad, color=ORANGE, lw=2.5); c.axhline(0, color=GREY, lw=1); c.set(title="Its slope, calculated by autograd", ylabel="slope", xlabel="x")
s = t.grad; roots = [((xs[i] + xs[i + 1]) / 2).item() for i in range(200) if s[i] * s[i + 1] < 0] ; print(roots)
for z in roots:
    for k in (a, c): k.axvline(z, color=GREY, ls=":", lw=1.4)
fig.tight_layout(); save(fig, "topic-1-slopes.svg")

# 4. two devices
fig, ax = plt.subplots(figsize=(9, 3.9))
for X, t, s, c in ((0, "Main processor", 'device "cpu"', BLUE), (5.2, "Graphics card", 'device "cuda"', GREEN)):
    ax.add_patch(FancyBboxPatch((X, 0), 3.8, 3, boxstyle="round,pad=0.06", fc="white", ec=c, lw=2)); ax.text(X + 1.9, 2.62, t, ha="center", weight="bold", color=INK); ax.text(X + 1.9, 2.2, s, ha="center", color=c, fontsize=14)
box(ax, 1.9, 1.4, "x", w=2.6, h=.6); box(ax, 7.1, 1.4, "copy of x", "#E7F6EC", GREEN, w=2.6, h=.6); box(ax, 7.1, .5, "W", "#E7F6EC", GREEN, w=2.6, h=.6)
arrow(ax, (3.3, 1.4), (5.7, 1.4), ORANGE); ax.text(4.5, 1.62, '.to("cuda")', ha="center", color=ORANGE, fontsize=11.5)
ax.text(4.5, -.55, "x @ W works only when both sit on the same device", ha="center", color=INK)
ax.set(xlim=(-.2, 9.2), ylim=(-.9, 3.2)); ax.axis("off"); save(fig, "topic-1-devices.svg")
