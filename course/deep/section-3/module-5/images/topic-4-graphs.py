"""Graphs for Topic 4. Made-up photos built from real digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn.
Every point is the mean of five runs with different small training sets. Same functions and settings as in the lesson."""
import copy
import torch
from torch import nn
from sklearn.datasets import load_digits
from matplotlib.patches import Rectangle
from style import *
torch.set_num_threads(1)

# 1. the idea
fig, ax = plt.subplots(figsize=(9, 5.4)); shades = ("#E8F1FD", "#C9D8F7", "#A9C1F2", "#86A6EA")
for y, lab, n, c, t in ((3.2, "Source network: digits 0 to 5, many photos", 6, "#F3F4F6", "old head\nthrown away"), (.4, "Target network: digits 6 to 9, few photos", 4, "#FBE3D3", "new head\nrandom weights")):
    ax.text(0, y + 1.42, lab, weight="bold", color=INK)
    for k in range(4):
        ax.add_patch(Rectangle((k * 1.7, y), 1.45, 1.2, fc=shades[k], ec=BLUE, lw=1.5)); ax.text(k * 1.7 + .72, y + .6, f"block {k+1}", ha="center", va="center", color=INK)
        if y > 1: ax.annotate("", (k * 1.7 + .72, 2.25), (k * 1.7 + .72, 3.1), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2))
    ax.add_patch(Rectangle((7.1, y), 2.0, 1.2, fc=c, ec=GREY if y > 1 else ORANGE, lw=2, ls="--" if y > 1 else "-")); ax.text(8.1, y + .6, f"{t}\n{n} outputs", ha="center", va="center", fontsize=11.5, color=INK)
ax.text(8.1, 2.62, "not copied", ha="center", va="center", color=GREY); ax.text(1.56, 2.68, "copy", ha="center", va="center", color=GREEN, weight="bold")
ax.annotate("", (9.1, -.25), (0, -.25), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5)); ax.text(0, -.72, "general: edges, strokes", color=INK); ax.text(9.1, -.72, "specific to one task", ha="right", color=INK)
ax.set(xlim=(-.1, 9.3), ylim=(-.95, 5)); ax.axis("off"); save(fig, "topic-4-idea.svg")

digits = load_digits(); D = torch.tensor(digits.images, dtype=torch.float32) / 16; Y = torch.tensor(digits.target)
def photo(ids, seed, noise=0.15):
    g = torch.Generator().manual_seed(seed); out = torch.zeros(len(ids), 16, 16)
    for n, i in enumerate(ids.tolist()):
        r, c = torch.randint(0, 9, (2,), generator=g).tolist(); light = 0.5 + 0.5 * torch.rand(1, generator=g); out[n, r:r+8, c:c+8] = D[i] * light
    return (out + noise * torch.randn(out.shape, generator=g)).unsqueeze(1)
def block(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
class Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.body = nn.Sequential(block(1, 16), block(16, 32), nn.MaxPool2d(2), block(32, 64), nn.MaxPool2d(2), block(64, 64), nn.AdaptiveMaxPool2d(1), nn.Flatten()); self.head = nn.Linear(64, classes)
    def forward(self, x): return self.head(self.body(x))
def fit(model, x, y, groups, epochs, batch=16, seed=0):
    g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(groups, weight_decay=0.01); frozen = not any(p.requires_grad for p in model.body.parameters())
    for _ in range(epochs):
        model.train()
        if frozen: model.body.eval()
        for i in torch.randperm(len(x), generator=g).split(batch):
            loss = nn.functional.cross_entropy(model(x[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
@torch.no_grad()
def accuracy(model, x, y): model.eval(); return (model(x).argmax(1) == y).float().mean().item()
order = torch.randperm(len(Y), generator=torch.Generator().manual_seed(0)); source, target = order[Y[order] <= 5], order[Y[order] >= 6]
xs, ys = torch.cat([photo(source[:900], seed=s) for s in range(4)]), Y[source[:900]].repeat(4)
torch.manual_seed(0); old = Net(6)
fit(old, xs, ys, [{"params": old.parameters(), "lr": 3e-3}], 5, 64); fit(old, xs, ys, [{"params": old.parameters(), "lr": 5e-4}], 1, 64)
pool, test_t = target[:-300], target[-300:]; xt, yt = photo(test_t, 98), Y[test_t] - 6
def few(k, seed):
    p = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))]; ids = torch.cat([p[Y[p] == c][:k] for c in range(6, 10)]); return photo(ids, 1000 + seed), Y[ids] - 6
def transfer(x, y, body_lr=1e-3, head_lr=1e-2, pretrained=True, epochs=30, seed=0):
    torch.manual_seed(seed); new = Net(4)
    if pretrained: new.body = copy.deepcopy(old.body)
    if body_lr == 0: new.body.requires_grad_(False)
    groups = [{"params": new.head.parameters(), "lr": head_lr}] + ([{"params": new.body.parameters(), "lr": body_lr}] if body_lr > 0 else [])
    fit(new, x, y, groups, epochs, seed=seed); return new
def runs(k, flip=1, **kw):
    r = []
    for s in range(5): x, y = few(k, s); r.append(100 * accuracy(transfer(x * flip, y, seed=s, **kw), xt * flip, yt))
    return r
mean = lambda r: sum(r) / len(r)
plans = {"fine-tuned": dict(body_lr=1e-3), "from scratch": dict(pretrained=False, body_lr=3e-3, head_lr=3e-3), "frozen body": dict(body_lr=0)}
look = {"fine-tuned": (BLUE, "o-"), "from scratch": (ORANGE, "s--"), "frozen body": (GREEN, "^-.")}

# 2. how many images
ks = (5, 10, 25, 50); R = {n: [runs(k, **p) for k in ks] for n, p in plans.items()}
fig, ax = plt.subplots(figsize=(8, 4.8))
for n, rr in R.items():
    c, m = look[n]; ax.plot(ks, [mean(r) for r in rr], m, color=c, lw=2.5, ms=8, label=n); ax.fill_between(ks, [min(r) for r in rr], [max(r) for r in rr], color=c, alpha=.12); print(n, [round(mean(r), 1) for r in rr])
ax.axhline(25, color=GREY, ls=":"); ax.text(5, 19, "guessing", color=GREY)
ax.set(xlabel="training photos of each class", ylabel="test accuracy (%)", title="Transfer helps most when photos are few", ylim=(0, 100), xticks=ks); ax.legend(loc="center right", bbox_to_anchor=(1, .42), frameon=False); save(fig, "topic-4-images.svg")

# 3. body learning rate
rates = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1); rr = [runs(10, body_lr=r) for r in rates]; print("rates", [round(mean(r), 1) for r in rr])
fig, ax = plt.subplots(figsize=(8, 4.4)); ax.plot(rates, [mean(r) for r in rr], "o-", color=BLUE, lw=2.5, ms=8); ax.fill_between(rates, [min(r) for r in rr], [max(r) for r in rr], color=BLUE, alpha=.12)
b = mean(R["from scratch"][1]); ax.axhline(b, color=ORANGE, ls="--", lw=2); ax.text(1e-4, b - 6, "from scratch", color=ORANGE)
ax.set(xscale="log", xlabel="learning rate of the body (log scale)", ylabel="test accuracy (%)", title="Too high a rate wipes out the old features", ylim=(0, 100)); save(fig, "topic-4-rate.svg")

# 4. failure
fig, ax = plt.subplots(figsize=(8, 4.6)); names = ("from scratch", "frozen body", "fine-tuned")
for j, (lab, c, h) in enumerate((("normal photos", BLUE, ""), ("negatives", ORANGE, "//"))):
    v = [mean(R[n][1]) if j == 0 else mean(runs(10, flip=-1, **plans[n])) for n in names]; print(lab, v)
    for i, a in enumerate(v): ax.bar(i + (j - .5) * .38, a, .36, color=c, hatch=h, edgecolor="white", label=lab if i == 0 else None); ax.text(i + (j - .5) * .38, a + 1.5, f"{a:.0f}", ha="center", color=INK)
ax.axhline(25, color=GREY, ls=":"); ax.text(3.0, 26.5, "guessing", ha="right", color=GREY, fontsize=12); ax.set_xticks(range(3), names); ax.set(ylabel="test accuracy (%)", title="On negatives, pretraining does harm", ylim=(0, 100), xlim=(-.5, 3.02)); ax.legend(frameon=False, loc="upper left"); save(fig, "topic-4-fail.svg")
