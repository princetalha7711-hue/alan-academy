"""Graphs for Topic 5. Made-up scenes built from real digits (Alpaydin and Kaynak, UCI, CC BY 4.0), as shipped with scikit-learn.
The detector is the one from the lesson: same code, same seed."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import box_iou, batched_nms
from matplotlib.patches import Rectangle
from style import *
torch.set_num_threads(1)

# 1. IoU
fig, axs = plt.subplots(1, 3, figsize=(9, 3.6))
for ax, d in zip(axs, (.5, .25, .1)):
    i = (1 - d) ** 2; ax.add_patch(Rectangle((0, 0), 1, 1, fc=BLUE, alpha=.18)); ax.add_patch(Rectangle((d, d), 1, 1, fc=ORANGE, alpha=.18)); ax.add_patch(Rectangle((d, d), 1 - d, 1 - d, fc=GREEN, alpha=.45, hatch="//", ec="white"))
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=BLUE, lw=2.5)); ax.add_patch(Rectangle((d, d), 1, 1, fill=False, ec=ORANGE, lw=2.5, ls="--"))
    ax.set(xlim=(-.05, 1.55), ylim=(1.55, -.05), aspect="equal", title=f"IoU = {i / (2 - i):.2f}"); ax.text(.75, 1.68, f"shift: {d:g} of the side", ha="center", va="top", color=INK, fontsize=12); ax.axis("off")
save(fig, "topic-5-iou.svg")

# 2. one stage, two stages
fig, ax = plt.subplots(figsize=(9.4, 5.6))
def flow(y, title, steps):
    ax.text(0, y + 1.55, title, weight="bold", color=INK, fontsize=14); w = 9.4 / len(steps)
    for k, (t, c) in enumerate(steps):
        ax.add_patch(Rectangle((k * w, y), w - .32, 1.25, fc=c, ec=BLUE, lw=1.5)); ax.text(k * w + (w - .32) / 2, y + .62, t, ha="center", va="center", fontsize=10 if len(steps) > 5 else 11, color=INK)
        if k: ax.annotate("", (k * w, y + .62), (k * w - .32, y + .62), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
flow(3, "One-stage: every place answers at once", [("image", "white"), ("body", PALE), ("grid: score,\nclass and box\nat each place", "#FBE3D3"), ("NMS", "#F3F4F6"), ("boxes", "white")])
flow(0, "Two-stage: suggest first, then look again", [("image", "white"), ("body", PALE), ("suggest\nregions", "#FBE3D3"), ("cut out\ntheir\nfeatures", PALE), ("class and\nbetter box", "#FBE3D3"), ("NMS", "#F3F4F6"), ("boxes", "white")])
ax.text(3.4, -.35, "stage 1", ha="center", va="top", color=ORANGE, weight="bold"); ax.text(6.0, -.35, "stage 2", ha="center", va="top", color=ORANGE, weight="bold")
ax.set(xlim=(-.05, 9.3), ylim=(-.8, 5)); ax.axis("off"); save(fig, "topic-5-stages.svg")

# the detector of the lesson
from sklearn.datasets import load_digits
digits = load_digits()
D = torch.tensor(digits.images, dtype=torch.float32) / 16
Y = torch.tensor(digits.target)
names, S = ["0", "1", "7"], 40
ids = [torch.where(Y == d)[0] for d in (0, 1, 7)]

def scene(g, part):
    img, boxes, labels = torch.zeros(S, S), [], []
    for _ in range(torch.randint(1, 4, (1,), generator=g).item()):
        c = torch.randint(0, 3, (1,), generator=g).item()
        own = ids[c][:130] if part == "train" else ids[c][130:]
        d = D[own[torch.randint(0, len(own), (1,), generator=g)]]
        s = torch.randint(8, 17, (1,), generator=g).item()
        d = F.interpolate(d[None], size=(s, s), mode="bilinear")[0, 0]
        rows, cols = torch.where((d > 0.25).any(1))[0], torch.where((d > 0.25).any(0))[0]
        d = d[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]          # cut to the ink
        h, w = d.shape
        for _ in range(20):                                        # look for a free place
            y, x = (torch.rand(2, generator=g) * torch.tensor([S - h, S - w])).int().tolist()
            b = torch.tensor([x, y, x + w, y + h]).float()
            if not boxes or box_iou(b[None], torch.stack(boxes)).max() < 0.1:
                img[y:y+h, x:x+w] = torch.maximum(img[y:y+h, x:x+w], d)
                boxes.append(b)
                labels.append(c)
                break
    img = img + 0.1 * torch.randn(S, S, generator=g)
    return img[None], torch.stack(boxes), torch.tensor(labels)

def make(n, seed, part):
    g = torch.Generator().manual_seed(seed)
    return [scene(g, part) for _ in range(n)]

train, test = make(1200, 0, "train"), make(200, 1, "test")
train, test = make(1200, 0, "train"), make(200, 1, "test")
line = (torch.arange(10) + 0.5) * 4
P = torch.stack([line.repeat(10), line.repeat_interleave(10)], 1)     # 100 places as (x, y)

def targets(boxes, labels):
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    distance, which = (P[:, None] - centre).abs().amax(2).min(1)      # nearest object
    b = boxes[which]
    sides = torch.cat([P - b[:, :2], b[:, 2:] - P], 1) / 8            # left, top, right, bottom
    return (distance <= 3).float(), labels[which], sides

X = torch.stack([s[0] for s in train])
T = [torch.stack(t) for t in zip(*[targets(b, l) for _, b, l in train])]
class Detector(nn.Module):
    def __init__(self, classes):
        super().__init__()
        def block(i, o, stride=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.body = nn.Sequential(block(1, 16), block(16, 32, 2), block(32, 32),
                                  block(32, 64, 2), block(64, 64), block(64, 64))
        self.head = nn.Conv2d(64, 1 + classes + 4, 1)

    def forward(self, x):
        out = self.head(self.body(x)).flatten(2).transpose(1, 2)      # (batch, 100, 8)
        return out[..., 0], out[..., 1:-4], out[..., -4:]

def loss_fn(out, target):
    (obj, cls, box), (is_obj, label, sides) = out, target
    m = is_obj > 0
    return (5 * F.binary_cross_entropy_with_logits(obj, is_obj)
            + F.cross_entropy(cls[m], label[m]) + 2 * F.l1_loss(box[m], sides[m]))

torch.manual_seed(0)
model = Detector(3)
epochs, batches = 8, len(X.split(32))
opt = torch.optim.AdamW(model.parameters(), lr=6e-3)
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=epochs * batches)
for epoch in range(epochs):
    total = 0
    for i in torch.randperm(len(X)).split(32):
        loss = loss_fn(model(X[i]), [t[i] for t in T])
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        total += loss.item() * len(i)
    if epoch % 2 == 1:
        print(f"epoch {epoch + 1}: loss {total / len(X):.3f}")
@torch.no_grad()
def detect(model, image, score_min=0.05, iou_max=0.5):
    model.eval()
    obj, cls, sides = [o[0] for o in model(image[None])]
    p, label = cls.softmax(1).max(1)
    score = p * obj.sigmoid()
    boxes = torch.cat([P - sides[:, :2] * 8, P + sides[:, 2:] * 8], 1).clamp(0, S)
    k = score > score_min
    boxes, score, label = boxes[k], score[k], label[k]
    k = batched_nms(boxes, score, label, iou_max)
    return boxes[k], score[k], label[k]

def match(found, scenes, c, iou_min):
    scores, right, objects = [], [], 0
    for (b, s, l), (_, tb, tl) in zip(found, scenes):
        b, s, tb = b[l == c], s[l == c], tb[tl == c]
        objects += len(tb)
        free = torch.ones(len(tb), dtype=torch.bool)
        for j in s.argsort(descending=True):
            scores.append(s[j].item())
            hit = False
            if len(tb):
                best, k = (box_iou(b[j][None], tb)[0] * free).max(0)
                hit = best.item() >= iou_min
                if hit:
                    free[k] = False                       # each object can be taken once
            right.append(hit)
    return torch.tensor(scores), torch.tensor(right), objects

def average_precision(scores, right, objects):
    hits = right[scores.argsort(descending=True)].double().cumsum(0)
    recall = hits / objects
    precision = hits / torch.arange(1, len(hits) + 1)
    precision = precision.flip(0).cummax(0).values.flip(0)
    k = torch.searchsorted(recall, torch.linspace(0, 1, 101, dtype=torch.double))
    return torch.cat([precision, torch.zeros(1)])[k].mean().item()


# 3. before and after NMS
img, tb, tl = next(s for s in test[1:] if len(set(s[2].tolist())) == 3)
fig, axs = plt.subplots(1, 2, figsize=(9.4, 5)); look = ((BLUE, "0"), (ORANGE, "1"), (GREEN, "7"))
for ax, t, title in zip(axs, (1.0, .5), ("Before NMS", "After NMS")):
    b, s, l = detect(model, img, score_min=.3, iou_max=t); ax.imshow(img[0], cmap="gray_r", alpha=.6)
    for q in tb: ax.add_patch(Rectangle((q[0] - .5, q[1] - .5), q[2] - q[0], q[3] - q[1], fill=False, ec=INK, ls=":", lw=2))
    for q, p, c in zip(b, s, l):
        ax.add_patch(Rectangle((q[0] - .5, q[1] - .5), q[2] - q[0], q[3] - q[1], fill=False, ec=look[c][0], lw=2))
        if t < 1: ax.text(q[0], q[3] + .2 if q[1] < 5 else q[1] - .9, f"{names[c]}: {p:.2f}", color=look[c][0], weight="bold", va="top" if q[1] < 5 else "bottom", bbox=dict(fc="white", ec="none", pad=1, alpha=.8))
    ax.set_title(f"{title}: {len(b)} boxes"); ax.set(xticks=[], yticks=[]); print(title, len(b), s, [names[c] for c in l], [names[c] for c in tl])
fig.text(.5, .04, "dotted: true boxes        boxes with a score above 0.3", ha="center", color=INK); save(fig, "topic-5-nms.svg")

# 4. precision and recall for the digit 1
found = [detect(model, s[0]) for s in test]; fig, ax = plt.subplots(figsize=(8, 4.8))
for t, c, m in ((.5, BLUE, "-"), (.75, ORANGE, "--"), (.9, GREEN, "-.")):
    sc, ok, n = match(found, test, 1, t); h = ok[sc.argsort(descending=True)].double().cumsum(0); r = h / n; p = (h / torch.arange(1, len(h) + 1)).flip(0).cummax(0).values.flip(0)
    a = average_precision(sc, ok, n); print(t, a, r[-1]); ax.step([0, *r.tolist(), r[-1]], [p[0].item(), *p.tolist(), 0], m, where="pre", color=c, lw=2.5, label=f"IoU at least {t}: AP {a:.2f}")
ax.set(xlabel="recall (share of true objects found)", ylabel="precision", title="Digit 1: the stricter the rule, the lower the AP", xlim=(0, 1.02), ylim=(0, 1.05)); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(.22, .5)); save(fig, "topic-5-pr.svg")
