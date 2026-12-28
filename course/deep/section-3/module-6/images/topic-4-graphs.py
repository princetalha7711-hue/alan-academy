"""Graphs for Topic 4. Bike hires are made up; the carbon dioxide series is real (Keeling and Whorf, public domain, from statsmodels).
The functions are the ones of the lesson."""
import numpy as np, torch
from torch import nn
from matplotlib.patches import Rectangle
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
import statsmodels.datasets.co2 as co2_data
from style import *
torch.set_num_threads(1)

def bike_hires(days=1100, seed=2):
    rng = np.random.default_rng(seed); wd = 1.5 * np.array([0, 5, 8, 6, 12, -14, -24])
    return 400 + np.cumsum(rng.normal(0, 6, days)) + wd[np.arange(days) % 7] + rng.normal(0, 6, days)
def make_windows(y, L, H):
    o = np.arange(L, len(y) - H + 1); return np.stack([y[i - L:i] for i in o]), np.stack([y[i:i + H] for i in o]), o
mae = lambda a, b: np.abs(a - b).mean()
snaive = lambda X, H, m: X[:, -m:][:, np.arange(H) % m]
class Forecaster(nn.Module):
    def __init__(self, hidden, H):
        super().__init__(); self.rnn = nn.GRU(1, hidden, batch_first=True); self.out = nn.Linear(hidden, H)
    def forward(self, x): return self.out(self.rnn(x.unsqueeze(-1))[1][-1])
def fit(Xa, Ya, Xv, Yv, epochs, seed=0):
    torch.manual_seed(seed); ref = lambda X: X[:, -1:]; s = (Xa - ref(Xa)).std(); ten = lambda A: torch.tensor(A / s, dtype=torch.float32)
    model = Forecaster(32, Ya.shape[1]); opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01); best = 1e9
    xa, ya, xv, yv = ten(Xa - ref(Xa)), ten(Ya - ref(Xa)), ten(Xv - ref(Xv)), ten(Yv - ref(Xv))
    for _ in range(epochs):
        for i in torch.randperm(len(xa)).split(64):
            loss = nn.functional.mse_loss(model(xa[i]), ya[i]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
        with torch.no_grad(): v = nn.functional.l1_loss(model(xv), yv).item()
        if v < best: best, keep = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(keep); return lambda X: model(ten(X - ref(X))).detach().numpy() * s + ref(X)
def ridge(Xa, Ya):
    r = Ridge(alpha=1.).fit(Xa - Xa[:, -1:], Ya - Xa[:, -1:]); return lambda X: r.predict(X - X[:, -1:]) + X[:, -1:]

# 1. windows
fig, ax = plt.subplots(figsize=(9, 4.2))
for r in range(4):
    for c in range(11):
        inp, tar = r <= c < r + 5, r + 5 <= c < r + 7
        ax.add_patch(Rectangle((c, -r * 1.3), .94, .94, fc="#9DB8F0" if inp else "#F5B58A" if tar else "#F3F4F6", ec=BLUE if inp else ORANGE if tar else "#C9CDD3", lw=1.4, hatch="//" if tar else None))
        ax.text(c + .47, -r * 1.3 + .47, c + 1, ha="center", va="center", fontsize=12, color=INK, bbox=dict(fc="#F5B58A", ec="none", pad=1) if tar else None)
    ax.plot([r + 4.97] * 2, [-r * 1.3 - .12, -r * 1.3 + 1.06], ls="--", c=INK, lw=2); ax.text(-.3, -r * 1.3 + .47, f"window {r + 1}", ha="right", va="center")
ax.text(2.5, 1.25, "input, L = 5", ha="center", color=BLUE, weight="bold"); ax.text(6.1, 1.25, "target, H = 2", ha="center", color=ORANGE, weight="bold"); ax.text(5.5, -4.45, "time step →   (dashed line: forecast origin)", ha="center")
ax.set(xlim=(-2.3, 11.2), ylim=(-4.7, 1.9)); ax.set_title("One series becomes many examples"); ax.axis("off"); save(fig, "topic-4-windows.svg")

# 2. splits
fig, ax = plt.subplots(figsize=(9, 5.6)); rng = np.random.default_rng(3)
def bar(x, w, y, kind): ax.add_patch(Rectangle((x, y), w, .7, fc={"a": "#9DB8F0", "g": "#D5D9DF", "t": "#F0955A"}[kind], ec="white", lw=1.2, hatch="//" if kind == "t" else None))
te = set(rng.choice(40, 9, replace=False))
for i in range(40): bar(i, 1, 6.6, "t" if i in te else "a")
bar(0, 30, 4.6, "a"); bar(30, 1.5, 4.6, "g"); bar(31.5, 8.5, 4.6, "t")
for k in range(4): e = 14 + k * 6; bar(0, e, 2.6 - k * .9, "a"); bar(e, 1.5, 2.6 - k * .9, "g"); bar(e + 1.5, 6, 2.6 - k * .9, "t")
for y0, t in ((7.45, "Random split: wrong for time series"), (5.45, "One split over time"), (3.45, "Rolling origin: several tests")): ax.text(0, y0, t, weight="bold", color=INK, va="bottom")
for x, k, t in ((0, "a", "training"), (12, "g", "gap"), (21, "t", "test")): bar(x, 2, -1.8, k); ax.text(x + 2.6, -1.45, t, va="center")
ax.text(40, -1.0 + .1, "time →", ha="right"); ax.set(xlim=(-.5, 40.5), ylim=(-2, 8.3)); ax.axis("off"); save(fig, "topic-4-splits.svg")

# 3. promise and reality for ten made-up series
P = []
for seed in range(10):
    y = bike_hires(seed=seed); X, Y, o = make_windows(y, 28, 7); dev = o + 7 <= 900; tst = o >= 900; Xd, Yd = X[dev], Y[dev]; n = len(Xd); cut = int(.8 * n); order = np.random.default_rng(1).permutation(n); row = []
    for a, b in ((order[:cut], order[cut:]), (np.arange(cut - 6), np.arange(cut, n))):
        f = RandomForestRegressor(60, max_features=.4, random_state=0).fit(Xd[a], Yd[a]); row += [mae(Yd[b], f.predict(Xd[b])), mae(Y[tst], f.predict(X[tst]))]
    P.append(row)
P = np.array(P); print("random: promise, reality; time: promise, reality\n", P.round(1)); print("above line", (P[:, 1] > P[:, 0]).sum(), (P[:, 3] > P[:, 2]).sum(), "medians", np.median(P, 0).round(1))
fig, ax = plt.subplots(figsize=(7.4, 6)); L = [10, 160]; ax.plot(L, L, c=GREY, ls="--"); ax.scatter(P[:, 0], P[:, 1], c=ORANGE, s=80, label="random split"); ax.scatter(P[:, 2], P[:, 3], c=BLUE, marker="s", s=70, label="split over time")
ax.set(xscale="log", yscale="log", xlabel="estimated MAE (bike hires)", ylabel="real MAE later (bike hires)", title="Promise and reality, ten made-up series")
for a in (ax.xaxis, ax.yaxis): a.set_major_locator(matplotlib.ticker.FixedLocator([10, 20, 40, 80, 160])); a.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.set_minor_locator(matplotlib.ticker.NullLocator())
ax.text(75, 66, "promise = reality", color=GREY, rotation=0, ha="left", va="top"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .02)); save(fig, "topic-4-leak.svg")

# 4. error by day
y = bike_hires(); X, Y, o = make_windows(y, 28, 7); a, v, t = o + 7 <= 750, (o >= 750) & (o + 7 <= 900), o >= 900
F = {"naive": np.repeat(X[:, -1:], 7, 1), "seasonal naive": snaive(X, 7, 7), "ridge": ridge(X[a], Y[a])(X), "GRU": fit(X[a], Y[a], X[v], Y[v], 25)(X)}
fig, ax = plt.subplots(figsize=(8.4, 4.8))
for (k, p), c, m, ls in zip(F.items(), (GREY, INK, ORANGE, BLUE), "^sDo", (":", "--", "-", "-")): e = np.abs(Y[t] - p[t]).mean(0); print(k, e.round(1)); ax.plot(range(1, 8), e, c=c, marker=m, ls=ls, lw=2.2, ms=8, label=k)
ax.set(ylim=(0, 32), xlabel="days ahead", ylabel="MAE (bike hires)", title="Test error for each day ahead (made-up series)"); ax.legend(frameon=False, ncol=2, loc="lower center"); save(fig, "topic-4-horizon.svg")

# 5. project
z = co2_data.load_pandas().data["co2"].resample("MS").mean().interpolate(); idx = z.index; z = z.to_numpy(); X, Y, o = make_windows(z, 36, 12); f1, f2 = len(z) - 180, len(z) - 120; a, v, t = o + 12 <= f1, (o >= f1) & (o + 12 <= f2), o >= f2
F = {"naive": np.repeat(X[:, -1:], 12, 1), "seasonal naive": snaive(X, 12, 12), "seasonal + growth": snaive(X, 12, 12) + (X[:, -12:].mean(1) - X[:, -24:-12].mean(1))[:, None], "ridge": ridge(X[a], Y[a])(X), "GRU": fit(X[a], Y[a], X[v], Y[v], 60)(X)}
fig, (b, c) = plt.subplots(1, 2, figsize=(11.5, 4.9), gridspec_kw=dict(wspace=.62)); mo = range(1, 13)
b.plot(mo, Y[-1], c=INK, lw=3, label="true"); b.plot(mo, F["seasonal naive"][-1], c=GREY, ls="--", marker="s", label="seasonal naive"); b.plot(mo, F["ridge"][-1], c=ORANGE, marker="D", label="ridge"); b.plot(mo, F["GRU"][-1], c=BLUE, marker="o", label="GRU")
b.set(xlabel="month of 2001", ylabel="CO₂ (parts per million)", title="The last test year", xticks=[1, 4, 7, 10, 12], ylim=(365, 379)); b.legend(frameon=False, fontsize=11, ncol=2, loc="upper center"); print("last origin", idx[o[-1]])
e = [mae(Y[t], p[t]) for p in F.values()]; c.barh(range(5), e, color=[GREY, GREY, GREY, ORANGE, BLUE]); c.set_yticks(range(5), F); c.invert_yaxis(); c.set(xlabel="MAE on the test (ppm)", title="Ten test years", xlim=(0, 3.1)); [c.text(q + .05, i, f"{q:.2f}", va="center") for i, q in enumerate(e)]; save(fig, "topic-4-co2.svg")
