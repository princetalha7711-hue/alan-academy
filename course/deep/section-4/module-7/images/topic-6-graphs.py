"""Graphs for Topic 6. Data: handwritten digits (Alpaydin and Kaynak, UCI, CC BY 4.0) as shipped with scikit-learn, and made-up sounds. All results are trained here."""
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
from matplotlib.patches import Rectangle
from sklearn.datasets import load_digits
from style import *
torch.set_num_threads(1)
d = load_digits(); X = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16; y = torch.tensor(d.target); Xtr, ytr, Xte, yte = X[:1200], y[:1200], X[1200:], y[1200:]

# 1. a digit becomes a sequence
im = X[5, 0].numpy(); fig, ax = plt.subplots(figsize=(10, 4.6))
ax.imshow(im, cmap="gray_r", extent=(0, 4, 0, 4), vmin=0, vmax=1)
for k in range(5): ax.plot([k, k], [0, 4], color=ORANGE, lw=2); ax.plot([0, 4], [k, k], color=ORANGE, lw=2)
for i in range(16):
    r, c = divmod(i, 4); ax.text(c + .06, 4 - r - .06, i + 1, ha="left", va="top", fontsize=10, color=ORANGE, weight="bold")
    q, p = divmod(i, 8); x0, y0 = 5.6 + p * .98, 2.35 - q * 1.65; ax.imshow(im[r * 2:r * 2 + 2, c * 2:c * 2 + 2], cmap="gray_r", extent=(x0, x0 + .8, y0, y0 + .8), vmin=0, vmax=1); ax.add_patch(Rectangle((x0, y0), .8, .8, fill=False, ec=ORANGE, lw=1.6)); ax.text(x0 + .4, y0 - .08, f"{i + 1}", ha="center", va="top", fontsize=11, color=INK)
ax.add_patch(Rectangle((4.5, 2.35), .8, .8, fc="#C9D8F7", ec=BLUE, lw=1.6)); ax.text(4.9, 2.75, "class", ha="center", va="center", fontsize=11, color=INK); ax.text(4.9, 2.27, "0", ha="center", va="top", fontsize=11, color=INK)
ax.text(2, 4.25, "8 × 8 pixels, patches of 2 × 2", ha="center", weight="bold", color=INK); ax.text(9, 3.55, "17 tokens: one class token and 16 patches", ha="center", weight="bold", color=INK); ax.set(xlim=(-.1, 13.5), ylim=(-.1, 4.7)); ax.axis("off"); save(fig, "topic-6-patches.svg")

class ViT(nn.Module):
    def __init__(self, p=2, dim=48, layers=2, heads=4, size=8):
        super().__init__(); n = (size // p) ** 2
        self.patch = nn.Conv2d(1, dim, p, stride=p); self.cls = nn.Parameter(torch.zeros(1, 1, dim)); self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * .02)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, 0.0, activation="gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, 10)
    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2); t = torch.cat([self.cls.expand(len(x), -1, -1), t], 1) + self.pos
        return self.out(self.norm(self.body(t))[:, 0])
def conv(): return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))
def fit(m, X, y, steps=400, lr=2e-3):
    o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.05)
    for i in range(steps):
        o.param_groups[0]["lr"] = lr * min(1, (i + 1) / 30) * (1 - i / steps); b = torch.randint(0, len(X), (64,)); o.zero_grad(); F.cross_entropy(m(X[b]), y[b]).backward(); o.step()
    return m.eval()
def acc(m, X):
    with torch.no_grad(): return (m(X).argmax(1) == yte).float().mean().item() * 100
torch.manual_seed(5); perm = torch.randperm(16); shuffle = lambda x: F.fold(F.unfold(x, 2, stride=2)[:, :, perm], (8, 8), 2, stride=2)

# 2. amount of data, and shuffled patches
ns = [60, 150, 400, 1200]; R = {"conv": [], "vit": []}; S = {"conv": [], "vit": []}
for name, f in (("conv", conv), ("vit", ViT)):
    for n in ns:
        r = []
        for sd in range(3): torch.manual_seed(sd); r.append(acc(fit(f(), Xtr[:n], ytr[:n]), Xte))
        R[name].append(r)
    for sd in range(3): torch.manual_seed(sd); S[name].append(acc(fit(f(), shuffle(Xtr), ytr), shuffle(Xte)))
    print(name, np.round(R[name], 1).tolist(), np.round(S[name], 1))
fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.5), width_ratios=(1.25, 1))
for name, c, mk, lab in (("conv", ORANGE, "s--", "convolutional network"), ("vit", BLUE, "o-", "vision transformer")):
    v = np.array(R[name]); a.plot(ns, v.mean(1), mk, color=c, lw=2.5, ms=8, label=lab); a.plot(np.repeat(ns, 3), v.ravel(), mk[0], color=c, alpha=.35)
a.set_xscale("log"); a.set_xticks(ns, ns); a.minorticks_off(); a.set(xlabel="training pictures", ylabel="right answers on new digits (%)", ylim=(30, 101), title="Less data, larger gap"); a.legend(frameon=False, fontsize=12, loc="lower right")
for j, (name, c, h) in enumerate((("conv", ORANGE, ""), ("vit", BLUE, "//"))):
    v = [np.mean(R[name][-1]), np.mean(S[name])]; b.bar(np.arange(2) + (j - .5) * .38, v, .35, color=c, hatch=h, ec="white")
    for i in range(2): b.text(i + (j - .5) * .38, v[i] + 1, f"{v[i]:.1f}", ha="center", fontsize=12, color=INK)
b.set_xticks([0, 1], ["normal\npictures", "patches in a\nfixed wrong order"]); b.set(ylim=(0, 108), ylabel="right answers (%)", title="1,200 training pictures"); fig.tight_layout(); save(fig, "topic-6-data.svg")

# 3. sound
sr = 4000
def sound(y, noise, gen):
    n = len(y); t = torch.arange(sr // 2) / sr; tone = torch.tensor([[500., 1100.], [1100., 500.], [500., 500.], [1100., 1100.]])[y] * (1 + .1 * torch.randn(n, 1, generator=gen)); x = noise * torch.randn(n, sr // 2, generator=gen)
    for k in range(2): s = .03 + .24 * k + .05 * torch.rand(n, 1, generator=gen); x += ((t >= s) & (t < s + .12)) * torch.sin(2 * torch.pi * tone[:, k:k + 1] * t)
    return x
def spec(x): return torch.log(torch.stft(x, 100, 40, window=torch.hann_window(100), return_complex=True).abs() ** 2 + 1e-3)
x = sound(torch.tensor([0]), .3, torch.Generator().manual_seed(1)); s = spec(x)[0].numpy(); print(s.shape)
fig, (a, b) = plt.subplots(2, 1, figsize=(8.8, 6.2), height_ratios=(1, 1.7)); a.plot(np.arange(2000) / sr, x[0], color=BLUE, lw=.7); a.set(xlim=(0, .5), ylabel="air pressure", xlabel="time (seconds)", title="2,000 numbers of a made-up sound: low, then high")
q = b.imshow(s, origin="lower", aspect="auto", cmap="Blues", extent=(-.005, .505, -20, 2020), vmin=-3); b.set(xlabel="time (seconds): 51 columns", ylabel="pitch (hertz): 51 rows", title="The same sound as a spectrogram", xlim=(-.005, .505)); fig.colorbar(q, ax=b, label="log of strength", pad=.02); fig.tight_layout(); save(fig, "topic-6-sound.svg")
