"""Graphs for Topic 6. Made-up scenes built from real digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn.
Networks, losses and settings are those of the lesson; the bars are means of three seeds."""
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from style import *
torch.set_num_threads(1)

# 1. U-Net
fig, ax = plt.subplots(figsize=(9.4, 6)); W = 1.9
def box(x, y, h, t, c): ax.add_patch(Rectangle((x, y - h / 2), W, h, fc=c, ec=BLUE, lw=1.6)); ax.text(x + W / 2, y, t, ha="center", va="center", fontsize=11, color=INK)
def arrow(a, b, c=INK, ls="-"): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, ls=ls))
for x, y, h, t, c in ((0, 5, 1.7, "32 × 32\n12 channels", PALE), (1.5, 2.6, 1.25, "16 × 16\n24 channels", "#C9D8F7"), (4.1, .5, .95, "8 × 8\n48 channels", "#A9C1F2"), (6.7, 2.6, 1.25, "16 × 16\n24 channels", "#C9D8F7"), (8.2, 5, 1.7, "32 × 32\n12 channels", PALE)): box(x, y, h, t, c)
arrow((1.3, 4.1), (2.1, 3.3)); arrow((3.0, 1.93), (4.3, 1.05)); arrow((5.9, 1.05), (7.1, 1.93)); arrow((8.1, 3.3), (8.8, 4.1))
arrow((2.0, 5), (8.1, 5), GREEN, "--"); arrow((3.5, 2.6), (6.6, 2.6), GREEN, "--")
ax.text(5.05, 5.17, "skip: join the channels", ha="center", color=GREEN, weight="bold"); ax.text(5.05, 2.77, "skip: join the channels", ha="center", color=GREEN, weight="bold", fontsize=12)
ax.text(0, 1.3, "way down:\npooling halves\nthe side", color=INK, fontsize=12, va="center"); ax.text(10.1, 1.3, "way up:\ntransposed convolution\ndoubles the side", color=INK, fontsize=12, va="center", ha="right")
ax.text(.95, 6.15, "image in", ha="center", weight="bold", color=INK); ax.text(9.15, 6.15, "4 scores per pixel out", ha="center", weight="bold", color=INK)
ax.set(xlim=(-.1, 10.5), ylim=(-.1, 6.5)); ax.axis("off"); save(fig, "topic-6-unet.svg")

# 2. one pixel off
n = torch.arange(3, 61); fig, ax = plt.subplots(figsize=(8, 4.6)); ax.plot(n, (n - 1) / n, color=BLUE, lw=2.5, label="Dice"); ax.plot(n, (n - 1) / (n + 1), "--", color=ORANGE, lw=2.5, label="IoU")
ax.set(xlabel="side of the square object (pixels)", ylabel="score", title="The price of being one pixel off", ylim=(0, 1.02), xlim=(0, 61)); ax.legend(frameon=False, loc="lower right"); save(fig, "topic-6-size.svg")

# networks of the lesson
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

digits = load_digits()
D = torch.tensor(digits.images, dtype=torch.float32) / 16
Y = torch.tensor(digits.target)
names, S = ["background", "0", "1", "7"], 32
ids = [torch.where(Y == d)[0] for d in (0, 1, 7)]

def scene(g, part):
    img, mask = torch.zeros(S, S), torch.zeros(S, S, dtype=torch.long)
    for _ in range(torch.randint(1, 3, (1,), generator=g).item()):
        c = torch.randint(0, 3, (1,), generator=g).item()
        own = ids[c][:130] if part == "train" else ids[c][130:]
        d = D[own[torch.randint(0, len(own), (1,), generator=g)]]
        s = torch.randint(8, 17, (1,), generator=g).item()
        d = F.interpolate(d[None], size=(s, s), mode="bilinear")[0, 0]
        y, x = torch.randint(0, S - s + 1, (2,), generator=g).tolist()
        ink = d > 0.4
        img[y:y+s, x:x+s][ink] = d[ink]
        mask[y:y+s, x:x+s][ink] = c + 1
    return (img + 0.25 * torch.randn(S, S, generator=g))[None], mask

def make(n, seed, part):
    g = torch.Generator().manual_seed(seed)
    images, masks = zip(*[scene(g, part) for _ in range(n)])
    return torch.stack(images), torch.stack(masks)

X, M = make(800, 0, "train")
Xt, Mt = make(200, 1, "test")
def double(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

class UNet(nn.Module):
    def __init__(self, classes, w=12, skip=True):
        super().__init__()
        self.skip = skip
        k = 2 if skip else 1
        self.down1, self.down2, self.bottom = double(1, w), double(w, 2 * w), double(2 * w, 4 * w)
        self.up2, self.join2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), double(k * 2 * w, 2 * w)
        self.up1, self.join1 = nn.ConvTranspose2d(2 * w, w, 2, 2), double(k * w, w)
        self.out = nn.Conv2d(w, classes, 1)

    def forward(self, x):
        a = self.down1(x)                                  # side 32
        b = self.down2(F.max_pool2d(a, 2))                 # side 16
        y = self.up2(self.bottom(F.max_pool2d(b, 2)))      # side 8, then back to 16
        y = self.join2(torch.cat([b, y], 1) if self.skip else y)
        y = self.up1(y)                                    # back to 32
        y = self.join1(torch.cat([a, y], 1) if self.skip else y)
        return self.out(y)

@torch.no_grad()
def masks_of(model, x):
    model.eval()
    return model(x).argmax(1)

def overlap(pred, true, c):
    p, t = pred == c, true == c
    shared = (p & t).sum().item()
    return 2 * shared / (p.sum() + t.sum()).item(), shared / (p | t).sum().item()

def dice_loss(scores, true, eps=1.0):
    p = scores.softmax(1)[:, 1:]                           # leave out the background
    t = F.one_hot(true, scores.shape[1]).permute(0, 3, 1, 2)[:, 1:]
    shared = (p * t).sum((0, 2, 3))
    return 1 - ((2 * shared + eps) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + eps)).mean()

def ce_dice(scores, true):
    return F.cross_entropy(scores, true) + dice_loss(scores, true)

def fit(loss_fn, skip=True, epochs=6, seed=0):
    torch.manual_seed(seed)
    model = UNet(4, skip=skip)
    steps = epochs * len(X.split(16))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=steps)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(16):
            loss = loss_fn(model(X[i]), M[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
    return model


def dice(model): p = masks_of(model, Xt); return sum(overlap(p, Mt, c)[0] for c in (1, 2, 3)) / 3
w = torch.tensor([.1, 1, 1, 1]); plans = (("cross-entropy\nalone", F.cross_entropy, True), ("weighted\ncross-entropy", lambda s, t: F.cross_entropy(s, t, weight=w), True), ("Dice", dice_loss, True), ("cross-entropy\n+ Dice", ce_dice, True), ("same,\nno skips", ce_dice, False))
nets, R = {}, []
for t, l, sk in plans:
    r = []
    for seed in range(3): m = fit(l, sk, seed=seed); r.append(dice(m)); nets.setdefault(t, m)
    R.append(r); print(t.replace("\n", " "), [round(v, 3) for v in r], round(sum(r) / 3, 3), flush=True)
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, r in enumerate(R):
    ax.bar(i, sum(r) / 3, .62, color=[BLUE, BLUE, BLUE, GREEN, ORANGE][i], alpha=.75, hatch=["", "", "", "//", ".."][i], edgecolor="white"); ax.plot([i - .12, i, i + .12], r, "o", color=INK, ms=6); ax.text(i, .06, f"{sum(r) / 3:.2f}", ha="center", weight="bold", bbox=dict(fc="white", ec="none", pad=2))
ax.set_xticks(range(5), [p[0] for p in plans], fontsize=11.5); ax.set(ylabel="mean Dice on test scenes", title="Three runs tell more than one", ylim=(0, 1)); save(fig, "topic-6-losses.svg")

# 4. masks: the first test scenes that show two digits
pick = [i for i in range(len(Mt)) if len(Mt[i].unique()) == 3][:3]; cm = ListedColormap(["#FFFFFF", BLUE, ORANGE, GREEN]); fig, axs = plt.subplots(3, 4, figsize=(9, 7.2))
a, b = masks_of(nets["same,\nno skips"], Xt), masks_of(nets["cross-entropy\n+ Dice"], Xt)
for r, i in enumerate(pick):
    for c, (t, im) in enumerate((("image", Xt[i, 0]), ("true mask", Mt[i]), ("no skips", a[i]), ("full U-Net", b[i]))):
        x = axs[r, c]; x.imshow(im, cmap="gray_r" if c == 0 else cm, **({} if c == 0 else dict(vmin=0, vmax=3))); x.set(xticks=[], yticks=[]); [q.set_visible(True) for q in x.spines.values()]
        if r == 0: x.set_title(t)
fig.text(.5, .055, "blue: 0     orange: 1     green: 7", ha="center", color=INK); save(fig, "topic-6-masks.svg")
