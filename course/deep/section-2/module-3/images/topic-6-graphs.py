"""Graphs for Topic 6. Data: Breast Cancer Wisconsin (Diagnostic), Wolberg and others, UCI, CC BY 4.0, as shipped with scikit-learn. The scores in topic-6-rare.svg are made up."""
import numpy as np, torch
from torch import nn
from matplotlib.patches import Rectangle
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from style import *
torch.set_num_threads(1)

# the same small network as in the lesson
data = load_breast_cancer(); y = (data.target == 0).astype(int); X = data.data[:, [list(data.feature_names).index(c) for c in ("mean texture", "mean compactness")]]
Xa, Xte, ya, yte = train_test_split(X, y, test_size=.25, random_state=0, stratify=y); Xtr, Xva, ytr, yva = train_test_split(Xa, ya, test_size=1 / 3, random_state=0, stratify=ya)
mean, std = Xtr.mean(0), Xtr.std(0); T = lambda a: torch.tensor((a - mean) / std, dtype=torch.float32)
torch.manual_seed(0); net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1)); opt = torch.optim.AdamW(net.parameters(), lr=.01); lossf = nn.BCEWithLogitsLoss(); t = torch.tensor(ytr, dtype=torch.float32)
for _ in range(300): opt.zero_grad(); lossf(net(T(Xtr)).squeeze(1), t).backward(); opt.step()
with torch.no_grad(): pva, pte = (torch.sigmoid(net(T(a))).squeeze(1).numpy() for a in (Xva, Xte))

# 1. confusion matrix
C = confusion_matrix(yte, pte >= .5); print(C); fig, ax = plt.subplots(figsize=(7.6, 5))
for i in range(2):
    for j in range(2):
        ax.add_patch(Rectangle((j, 1 - i), 1, 1, fc="#CFE8DC" if i == j else "#FBE3D3", ec="white", lw=4)); ax.text(j + .5, 1.56 - i, C[i, j], ha="center", va="center", fontsize=30, weight="bold", color=INK)
        ax.text(j + .5, 1.2 - i, (("true negative (TN)", "false positive (FP)"), ("false negative (FN)", "true positive (TP)"))[i][j], ha="center", fontsize=12, color=INK)
ax.set(xlim=(0, 2), ylim=(0, 2), xlabel="what the network says", ylabel="what is true", title="143 test samples at threshold 0.5"); ax.set_xticks([.5, 1.5], ["benign", "malignant"]); ax.set_yticks([1.5, .5], ["benign", "malignant"]); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; save(fig, "topic-6-confusion.svg")

# 2. precision and recall against the threshold (validation set)
th = np.linspace(.02, .9, 200); P, R = [], []
for h in th: q = pva >= h; tp = (q & (yva == 1)).sum(); P.append(tp / max(q.sum(), 1)); R.append(tp / yva.sum())
fig, ax = plt.subplots(figsize=(8.4, 4.6)); ax.plot(th, R, color=ORANGE, lw=2.6, label="recall"); ax.plot(th, P, "--", color=BLUE, lw=2.6, label="precision"); ax.set(title="The threshold trades recall for precision", xlabel="threshold: call it malignant from this score on", ylabel="share", ylim=(0, 1.05)); ax.legend(frameon=False, loc="lower center"); ax.grid(alpha=.25); save(fig, "topic-6-threshold.svg")

# 3. ROC curve of the test set
f, r, _ = roc_curve(yte, pte, drop_intermediate=False); auc = roc_auc_score(yte, pte); print("AUC", round(auc, 3)); fig, ax = plt.subplots(figsize=(6.6, 6.2)); ax.fill_between(f, r, step=None, color=PALE); ax.plot(f, r, color=BLUE, lw=2.8); ax.plot([0, 1], [0, 1], "--", color=GREY)
for h, c, m, dx, dy in ((.1, GREEN, "s", .04, -.06), (.5, ORANGE, "o", .04, -.05), (.8, INK, "D", .05, -.03)):
    a, b = (pte[yte == 0] >= h).mean(), (pte[yte == 1] >= h).mean(); print(h, round(a, 3), round(b, 3)); ax.plot(a, b, m, color=c, ms=11); ax.text(a + dx, b + dy, f"threshold {h}", color=c, weight="bold")
ax.text(.62, .32, f"area = {auc:.2f}", fontsize=15, weight="bold", color=BLUE); ax.text(.52, .45, "guessing", rotation=43, color=GREY); ax.set(title="ROC curve of the test samples", xlabel="false positive rate", ylabel="true positive rate (recall)", xlim=(0, 1), ylim=(0, 1.02), aspect="equal"); save(fig, "topic-6-roc.svg")

# 4. common and rare cases: made-up scores
rng = np.random.default_rng(0); fig, axs = plt.subplots(1, 2, figsize=(10, 4.9))
for n_neg, c, s, lab in ((2000, BLUE, "-", "half are ill"), (198000, ORANGE, "--", "1 in 100 is ill")):
    yy = np.r_[np.ones(2000), np.zeros(n_neg)]; z = np.r_[rng.normal(2, 1, 2000), rng.normal(0, 1, n_neg)]; a, b, _ = roc_curve(yy, z); p, q, _ = precision_recall_curve(yy, z); print(lab, "AUC", round(roc_auc_score(yy, z), 3), "AP", round(average_precision_score(yy, z), 3), "precision at recall 0.8", round(p[np.argmin(abs(q - .8))], 3))
    axs[0].plot(a, b, s, color=c, lw=2.6, label=lab); axs[1].plot(q[::5], p[::5], s, color=c, lw=2.6, label=lab)
axs[0].set(title="ROC: almost the same", xlabel="false positive rate", ylabel="recall", ylim=(0, 1.03)); axs[1].set(title="Precision-recall: far apart", xlabel="recall", ylabel="precision", ylim=(0, 1.03)); axs[0].legend(frameon=False, loc="lower right"); fig.tight_layout(); save(fig, "topic-6-rare.svg")

# 5. cost against threshold (validation set): a miss costs 10, a false alarm 1
cost = [10 * ((pva < h) & (yva == 1)).sum() + ((pva >= h) & (yva == 0)).sum() for h in th]; k = int(np.argmin(cost)); print("lowest cost", cost[k], "at", round(th[k], 3), "cost at 0.5:", cost[int(np.argmin(abs(th - .5)))])
fig, ax = plt.subplots(figsize=(8.4, 4.6)); ax.plot(th, cost, color=BLUE, lw=2.6); ax.axvline(1 / 11, color=GREEN, ls="--", lw=2); ax.axvline(.5, color=ORANGE, ls=":", lw=2.4); ax.text(.105, 330, "1/11 = 0.09:\nworked out from the costs", color=GREEN, weight="bold", fontsize=12); ax.text(.515, 60, "the usual 0.5", color=ORANGE, weight="bold", fontsize=12)
ax.set(title="Total cost when a miss costs 10 times as much", xlabel="threshold", ylabel="cost on the validation set", ylim=(0, None)); save(fig, "topic-6-cost.svg")
