# Topic 5: Finding objects

## What you will learn

By the end of this topic you can:

- describe a box in three formats, and measure the overlap of two boxes by hand and in code
- explain how a detector turns one image into a list of boxes, classes and scores
- compare one-stage and two-stage detectors, and say what non-maximum suppression does
- calculate average precision by hand, and read mAP, AP50 and AP75 correctly
- build, train and test a small detector of your own

**What you need first:** Topics 1 to 4 of this module, and precision and recall (Module 3, Topic 6).

## The idea in plain words

A classifier answers one question: "What is in this picture?" Often that is not enough. A car must know **where** the people are and **how many**. **Object detection** answers with a list. Each entry holds a box, a class and a score that says how sure the model is.

The list makes detection harder than classification in two ways. Its length changes from image to image. And there is no single right answer for each output, so we must first decide which prediction belongs to which object.

**An everyday comparison.** Imagine a team of guards who watch a square, each with a small area to look after. Each guard reports: "There is a person near my spot, this wide and this tall, and I am 90% sure." Two guards may report the same person, so a chief reads the reports and removes the repeats.

**Where the comparison stops being true.** Guards can talk to each other and ask again. In the basic detector below, the reports are made all at once, and the chief sees only boxes and scores, never the picture.

## Formal definition

:::definition Object detection
**Object detection** is the task of finding every object of a chosen set of classes in an image. The answer is a list of entries, each with a bounding box, a class and a confidence score.
:::

:::definition Bounding box
A **bounding box** is the smallest upright rectangle that contains an object. It can be written as two corners (x₁, y₁, x₂, y₂), as one corner with width and height, or as a centre with width and height.
:::

:::definition Intersection over union
The **intersection over union** (IoU) of two boxes is the area that they share divided by the area that they cover together. It runs from 0 for no overlap to 1 for equal boxes [S565].
:::

:::definition Non-maximum suppression
**Non-maximum suppression** (NMS) keeps the box with the highest score, removes every other box whose IoU with it is above a threshold, and repeats this with the next box that is left [S565].
:::

:::definition Average precision
The **average precision** (AP) of one class is the area under its precision-recall curve, for detections sorted by score and a fixed IoU threshold. **Mean average precision** (mAP) is the mean of AP over the classes. In the COCO rules it is also a mean over ten IoU thresholds [S566].
:::

Results in this field are usually reported on public collections of photos in which people have marked the objects. Two of them appear below: **PASCAL VOC** with 20 classes [S561], and **COCO**, whose paper reports 2.5 million marked objects in 328,000 photos [S576].

## How it works

### Boxes and overlap

In images, x runs to the right and **y runs down**. The corner (0, 0) is at the top left. So (x₁, y₁) is the top left corner of a box and (x₂, y₂) the bottom right one.

:::formula Intersection over union
**IoU = I / (A + B − I)**, with **I = max(0, min(x₂, x₂′) − max(x₁, x₁′)) · max(0, min(y₂, y₂′) − max(y₁, y₁′))**

- I: the area that the two boxes share
- A, B: the areas of the two boxes
- (x₁, y₁, x₂, y₂) and (x₁′, y₁′, x₂′, y₂′): the corners of the two boxes
- max(0, …): boxes that do not meet share an area of 0, not a negative one
:::

![Three pairs of equal squares, each pair with its IoU. A shift by half a side to the right and down gives 0.14. A shift by a quarter of a side in both directions gives 0.39. A shift by a tenth in both directions gives 0.68.](images/topic-5-iou.svg)

*What to notice: IoU falls quickly. A box that looks nearly right, moved by a tenth of its side in both directions, reaches only 0.68.*

IoU is strict with small and thin objects. Move a box by one pixel sideways. If it is 12 pixels wide, the IoU is 11/13 = **0.85**. If it is 4 pixels wide, it is 3/5 = **0.60**.

### One-stage and two-stage detectors

A detector starts with a convolutional body, as in Topic 4. The body gives a map of features, one vector for each region of the image. What follows differs.

![Two flow diagrams. One-stage: image, body, a grid in which each cell predicts score, class and box, then NMS, then the final boxes. Two-stage: image, body, a proposal network that suggests regions, a step that cuts out the features of each region, a second head that classifies and corrects each region, then NMS, then the final boxes.](images/topic-5-stages.svg)

*What to notice: the two-stage detector looks at each suggested region a second time.*

**One-stage detectors** predict class and box directly for every place on a dense grid. The first YOLO model of 2015 cut the image into a **7 × 7** grid. Each cell predicted 2 boxes with 5 numbers each, and 20 class scores, which gives an output of 7 × 7 × 30 [S561]. During training, the cell that holds the centre of an object is responsible for it [S561].

**Two-stage detectors** first ask "is there anything here?" and then "what is it, and where exactly?" In Faster R-CNN a small **region proposal network** suggests regions. It shares the convolutional features with the second stage, so suggestions are cheap. The original system used about **300** suggestions for each image [S562].

| | One-stage | Two-stage |
|---|---|---|
| Looks at a place | Once | Twice, if it is suggested |
| Early speed on a GPU | YOLO: 45 images a second [S561] | Faster R-CNN with VGG-16: 7 a second [S561] |
| Early mAP on VOC 2007 | YOLO: 63.4 [S561] | Faster R-CNN with VGG-16: 73.2 [S561] |
| Main difficulty | Nearly every place is background | More parts and settings, less speed |

Those numbers are from 2016 and one paper. The gap in quality has since closed to a large part. In torchvision, two models with the same kind of body, trained and tested on COCO, reach **37.0** (Faster R-CNN, two-stage) and **36.4** (RetinaNet, one-stage) [S567].

**Why was the one-stage detector behind?** Lin and colleagues found the main cause: extreme imbalance [S563]. A few places hold an object, and thousands hold background. Each background place adds only a small loss, but together they drown the few that matter. Their answer is **focal loss**, which turns down the loss of examples that are already easy.

:::formula Focal loss
**FL = −(1 − p_t)^γ · log(p_t)**

- p_t: the probability that the model gives to the true answer for this place
- γ: the focus, 0 or more; γ = 0 is ordinary cross-entropy, and 2 is the default in torchvision [S567]
- (1 − p_t)^γ: near 0 for easy examples and near 1 for hard ones
:::

An extra weight for the two classes is often added [S567].

**Where do the boxes come from?** Many detectors start from **anchors**: fixed boxes of several sizes and shapes at every place. The network predicts how to move and stretch the anchor that fits best [S565]. Others have no anchors, and predict the distances from the place to the four sides of the box. Our detector below does this.

**Why is NMS needed?** Neighbouring places see the same object, so they report it several times. NMS removes the repeats. It has a price: when two real objects overlap strongly, one of them is removed. DETR, from 2020, avoids both anchors and NMS. A transformer produces a fixed set of predictions, and training pairs each object with exactly one of them [S564]. Transformers come in Module 7.

### Mean average precision

Is a detection right? Four steps decide it:

1. Choose an IoU threshold, for example 0.5, and take one class.
2. Sort all detections of this class, from all test images, by score.
3. Go down the list. A detection is a **true positive** if it overlaps an object of its image by at least the threshold, and that object has not been taken yet. Otherwise it is a **false positive**. A second box on the same object is therefore an error.
4. After each entry, note precision (right ones so far / entries so far) and recall (right ones so far / all objects).

This gives a precision-recall curve. The curve goes up and down in small teeth, so we first replace each precision by the highest precision at the same or a higher recall. We call the result the **corrected curve**. The area below it is AP.

:::formula Average precision with 101 points
**AP = (1/101) · Σᵣ P(r)**, for r = 0, 0.01, 0.02, …, 1

- P(r): the highest precision at any recall of r or more, and 0 if this recall is never reached
- Σᵣ: the sum over the 101 values of r
:::

This is how the COCO evaluation code works. It uses at most 100 detections for each image [S566].

| Name | IoU threshold | What it tells you |
|---|---|---|
| AP50 | 0.50 | Are the objects found, roughly? |
| AP75 | 0.75 | Are the boxes good? |
| AP, or mAP@[.50:.95] | Mean of 0.50, 0.55, …, 0.95 | Both at once; the main number on COCO |
| AP small, medium, large | The same ten | Below 32², between 32² and 96², and above 96² pixels of area |

The thresholds and size limits are from the evaluation code [S566]. An "mAP" without its IoU threshold cannot be compared with anything.

:::warning mAP does not choose your threshold
AP looks at all scores. A product needs one cut: "show boxes with a score above 0.6". Choose it on validation images, from the cost of a missed object and of a false alarm.
:::

## Examples

:::example 1. By hand: IoU
Box A is (0, 0, 4, 4) and box B is (2, 1, 6, 5). The shared part runs from x = 2 to 4 and from y = 1 to 4, so I = 2 × 3 = **6**. Both areas are 16. The union is 16 + 16 − 6 = 26, and IoU = 6/26 = **0.23**. At a threshold of 0.5 this is a miss.
:::

:::example 2. By hand: NMS
Three boxes of class "dog" have scores 0.9, 0.8 and 0.7. The IoU of the first and second is 0.6, of the first and third 0.1, and of the second and third 0.55. The threshold is 0.5. Keep the first. Remove the second, since 0.6 > 0.5. Keep the third, since 0.1 is below 0.5. Its overlap with the second no longer counts, because the second has gone. Two boxes are left.
:::

:::example 3. By hand: average precision
There are 4 cats in the test images. The detector gives 5 detections. Sorted by score they are right, wrong, right, right, wrong.

| Entry | Right? | Precision | Recall | Highest precision from here on |
|---|---|---|---|---|
| 1 | yes | 1/1 = 1.00 | 0.25 | 1.00 |
| 2 | no | 1/2 = 0.50 | 0.25 | 0.75 |
| 3 | yes | 2/3 = 0.67 | 0.50 | 0.75 |
| 4 | yes | 3/4 = 0.75 | 0.75 | 0.75 |
| 5 | no | 3/5 = 0.60 | 0.75 | 0.60 |

The area is 0.25 × 1.00 + 0.50 × 0.75 + 0.25 × 0 = **0.625**. With 101 points, 26 of them (0 to 0.25) have precision 1 and 50 (0.26 to 0.75) have 0.75, which gives (26 + 37.5)/101 = **0.629**. The missed cat costs the last quarter.
:::

:::example 4. Realistic: background everywhere
Our detector below has 100 places and about 2 objects in each image. A place in empty background that already gives 0.99 to the true answer has a cross-entropy of −log 0.99 = 0.01. A hard place that gives 0.3 to the true answer has 1.20. With focal loss and γ = 2 they become 0.01² × 0.01 = 0.000001 and 0.7² × 1.20 = 0.59. The hard place mattered 120 times as much before, and matters about 590,000 times as much now.
:::

## Real-world use

:::realworld Medicine: a second pair of eyes
Imagine a system that marks possible fractures on X-rays. A missed fracture is worse than a false alarm that a doctor rejects in two seconds. The team therefore chooses a low score threshold, and reports the recall at a fixed number of false alarms per image instead of mAP alone.
:::

:::realworld Tech: driver assistance
A camera in a car gives a new image many times a second. A detector that is slightly better but needs half a second is useless there. This is why speed was a main point of YOLO, which ran at **45** images a second in its first version [S561].
:::

:::realworld Finance: reading forms
Imagine a bank that receives scanned forms. A detector first finds the boxes for the date, the amount and the signature. Only these parts go on to a reading model. Boxes must be tight here, because a cut-off digit changes the amount, so AP75 says more than AP50.
:::

:::realworld Business: shelves in a shop
Imagine a shop that counts packets on a shelf from a photo. The packets stand close together, and a low NMS threshold would delete real ones. Such a team sets the threshold on photos of full shelves.
:::

## Code

We build a one-stage detector for made-up scenes. Each scene is 40 × 40 pixels and holds one to three real handwritten digits [S9] of three classes: 0, 1 and 7. Their sizes and places are random. The code ran with PyTorch 2.16 and torchvision 0.29 on a CPU.

### Overlap and NMS by hand and with torchvision

```python
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import box_iou, nms, batched_nms, box_convert, sigmoid_focal_loss

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)

A, B = (0, 0, 4, 4), (2, 1, 6, 5)
print(f"by hand: {iou(A, B):.4f}")
print("torchvision:", box_iou(torch.tensor([A]).float(), torch.tensor([B, (10, 10, 12, 12)]).float()))
```

Output:

```text
by hand: 0.2308
torchvision: tensor([[0.2308, 0.0000]])
```

`box_iou` compares every box of the first list with every box of the second, and returns a matrix.

```python
boxes = torch.tensor([[0, 0, 10, 10], [0, 2, 10, 12], [0, 5, 10, 15], [20, 20, 30, 30]]).float()
scores = torch.tensor([0.9, 0.8, 0.7, 0.6])
print(box_iou(boxes, boxes)[0])
for t in (0.2, 0.5, 0.7):
    print(f"threshold {t}: keep", nms(boxes, scores, t).tolist())
```

Output:

```text
tensor([1.0000, 0.6667, 0.3333, 0.0000])
threshold 0.2: keep [0, 3]
threshold 0.5: keep [0, 2, 3]
threshold 0.7: keep [0, 1, 2, 3]
```

**The settings of `nms`** [S567]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `boxes` | One row (x₁, y₁, x₂, y₂) for each box | Must be given | Other formats give wrong overlaps |
| `scores` | One score for each box | Must be given | They decide which box wins |
| `iou_threshold` | Boxes with a larger IoU are removed | Must be given | Low: close objects vanish. High: repeats stay |

`batched_nms` has one more input, the class of each box. Boxes of different classes never remove each other [S567].

### Made-up scenes

```python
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
image, true_boxes, true_labels = train[0]
print(image.shape, true_boxes.tolist(), [names[c] for c in true_labels])
```

Output:

```text
torch.Size([1, 40, 40]) [[19.0, 7.0, 29.0, 21.0], [11.0, 19.0, 18.0, 28.0], [25.0, 20.0, 33.0, 31.0]] ['0', '1', '7']
```

The test scenes use digits that never appear in the training scenes.

### Targets: which place is responsible?

The network will give a map with 10 × 10 places, one for every 4 × 4 pixels. A place is **positive** if it lies within 3 pixels of an object's centre, in both directions. It must then predict the class and its distances to the four sides.

```python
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
print("shapes:", [tuple(t.shape) for t in T])
print(f"share of positive places: {T[0].mean():.3f}")
```

Output:

```text
shapes: [(1200, 100), (1200, 100), (1200, 100, 4)]
share of positive places: 0.054
```

Only about 5 places in a hundred are positive. This is the imbalance that focal loss was made for.

### The network, the loss and the training

```python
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
```

Output:

```text
epoch 2: loss 1.273
epoch 4: loss 0.401
epoch 6: loss 0.234
epoch 8: loss 0.173
```

- The head is a 1 × 1 convolution. It gives 8 numbers for each place: 1 for "object here?", 3 class scores and 4 distances.
- The loss has three parts. The first counts every place. The class and box parts count positive places only, because background has no class and no box.
- The weights 5 and 2 bring the three parts to a similar size. They are settings that we chose, and other values may work better.
- `OneCycleLR` raises the learning rate and then lowers it, as in Module 3, Topic 5.

### From numbers to boxes

```python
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

image, true_boxes, true_labels = test[0]
b, s, l = detect(model, image)
print("true:", [names[c] for c in true_labels], true_boxes.tolist())
for box, score, c in zip(b, s, l):
    print(f"found {names[c]} with score {score:.2f}", [round(v, 1) for v in box.tolist()])
print("boxes before NMS:", len(detect(model, image, iou_max=1.0)[0]))
```

Output:

```text
true: ['7', '7'] [[23.0, 0.0, 34.0, 13.0], [18.0, 10.0, 29.0, 26.0]]
found 7 with score 0.98 [25.1, 0.2, 33.6, 13.0]
found 7 with score 0.88 [18.2, 8.6, 29.1, 25.5]
found 1 with score 0.37 [18.4, 8.4, 29.2, 24.5]
boxes before NMS: 8
```

Two sevens stand close together here, and the detector finds both. It also reports a 1 with a score of 0.37 on top of the second seven. `batched_nms` does not remove it, because its class is different. A score cut of 0.5 would. The next picture shows an easier scene.

![The same test scene twice. On the left, before NMS, several nearly equal boxes lie around each digit. On the right, after NMS, one box is left for each digit, with its class and score, close to the dotted true box.](images/topic-5-nms.svg)

*What to notice: the network finds each digit several times, from neighbouring places. NMS keeps the best report of each.*

### Average precision from scratch

```python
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

example = average_precision(torch.tensor([.9, .8, .7, .6, .5]), torch.tensor([True, False, True, True, False]), 4)
print(f"the cats from example 3: {example:.3f}")

found = [detect(model, s[0]) for s in test]
for t in (0.5, 0.75, 0.9):
    ap = [average_precision(*match(found, test, c, t)) for c in range(3)]
    print(f"AP{int(t * 100)}", {n: round(a, 2) for n, a in zip(names, ap)}, f"mean {sum(ap) / 3:.2f}")
```

Output:

```text
the cats from example 3: 0.629
AP50 {'0': 0.98, '1': 0.95, '7': 0.99} mean 0.97
AP75 {'0': 0.93, '1': 0.69, '7': 0.89} mean 0.84
AP90 {'0': 0.16, '1': 0.04, '7': 0.11} mean 0.10
```

Our function gives the value that we found by hand. The detector finds nearly every digit, but few of its boxes are nearly perfect. The digit 1 loses most at the stricter threshold. It is thin, so a small error costs a lot of IoU.

![Precision-recall curves for the digit 1 at three IoU thresholds. At 0.5 precision stays above 0.95 until a recall of about 0.9, and the curve ends at 0.96. At 0.75 it falls slowly from the start and ends at a recall of 0.76. At 0.9 it starts at 0.5 and ends at a recall of 0.14.](images/topic-5-pr.svg)

*What to notice: the detections are the same in all three curves. Only the rule for "right" has changed.*

### The effect of the NMS threshold

```python
total = sum(len(s[1]) for s in test)
print("true objects:", total)
for t in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
    f = [detect(model, s[0], iou_max=t) for s in test]
    ap = sum(average_precision(*match(f, test, c, 0.5)) for c in range(3)) / 3
    print(f"NMS threshold {t}: {sum(len(x[0]) for x in f):5d} boxes, AP50 {ap:.3f}")
```

Output:

```text
true objects: 401
NMS threshold 0.1:   410 boxes, AP50 0.968
NMS threshold 0.3:   418 boxes, AP50 0.968
NMS threshold 0.5:   435 boxes, AP50 0.974
NMS threshold 0.7:   546 boxes, AP50 0.970
NMS threshold 0.9:  1109 boxes, AP50 0.911
NMS threshold 1.0:  1433 boxes, AP50 0.850
```

A threshold of 1.0 removes nothing, and every repeat counts as an error. Between 0.1 and 0.7 the result hardly changes here, because our scenes were made with little overlap. In a crowd, a low threshold would delete real objects.

### Looking inside a two-stage detector

torchvision holds ready-made detectors. We can build Faster R-CNN **without** weights to see how it is made. An untrained model finds nothing useful, but its losses show the two stages.

```python
from torchvision.models.detection import fasterrcnn_resnet50_fpn
torch.manual_seed(0)
big = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=4, min_size=160, max_size=160)
answer = [{"boxes": true_boxes, "labels": true_labels + 1}]          # 0 is kept for background
losses = big([image.repeat(3, 1, 1)], answer)
print({k: round(v.item(), 2) for k, v in losses.items()})
print(f"parameters: {sum(p.numel() for p in big.parameters()):,}")
```

Output:

```text
{'loss_classifier': 1.51, 'loss_box_reg': 0.13, 'loss_objectness': 0.71, 'loss_rpn_box_reg': 0.04}
parameters: 41,362,531
```

`loss_objectness` and `loss_rpn_box_reg` belong to the first stage. `loss_classifier` and `loss_box_reg` belong to the second.

**Settings of `fasterrcnn_resnet50_fpn`** [S567]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `num_classes` | Classes **plus one** for background | 91 with the COCO weights | Forgetting the +1 gives an error or wrong labels |
| `min_size`, `max_size` | Images are resized to fit these | 800, 1333 | Smaller is quicker and loses small objects |
| `box_score_thresh` | Lowest score that is returned | 0.05 | Higher gives fewer false alarms and lower recall |
| `box_nms_thresh` | IoU threshold of NMS | 0.5 | As in the test above |
| `box_detections_per_img` | Most boxes for one image | 100 | Too low misses objects in crowds |

**Small objects in large photos.** Resizing makes them even smaller. A common answer is to cut the photo into tiles that overlap a little, run the detector on each tile, and join the boxes with NMS. In one study this raised the AP of three detectors on photos with small objects [S577]. The price is one run for each tile.

For a real project, load the pretrained weights and replace the last part. This was **not run here, because it needs internet**:

```text
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

net = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
n = net.roi_heads.box_predictor.cls_score.in_features
net.roi_heads.box_predictor = FastRCNNPredictor(n, num_classes=4)    # 3 classes + background
```

### Common errors and how to fix them

```python
box_as_width = torch.tensor([[30.0, 30.0, 8.0, 8.0]])                # x, y, width, height
print(box_iou(box_as_width, box_as_width))
print(box_iou(*[box_convert(box_as_width, "xywh", "xyxy")] * 2))
```

Output:

```text
tensor([[0.]])
tensor([[1.]])
```

A box compared with itself must give 1. Here it did not, because `box_iou` read the width and height as a corner. There was no error message. Convert the format first.

```python
nms(torch.tensor([[0, 0, 4, 4]]), torch.tensor([0.9]), 0.5)  # error
```

Output:

```text
RuntimeError: operator(), /__w/vision/vision/pytorch/vision/torchvision/csrc/ops/cpu/nms_kernel.cpp:122, "nms_kernel" not implemented for 'Long'
```

The boxes are whole numbers and the scores are decimals. Add `.float()` to the boxes.

```python
big([image.repeat(3, 1, 1)])  # error
```

Output:

```text
AssertionError: targets should not be none when in training mode
```

In training mode this model needs the true boxes. Call `big.eval()` before you ask for detections.

### Practice examples

**Practice 1.** Turn a centre box into corners and back.

```python
c = torch.tensor([[20.0, 10.0, 8.0, 4.0]])
corners = box_convert(c, "cxcywh", "xyxy")
print(corners.tolist(), box_convert(corners, "xyxy", "cxcywh").tolist())
```

Output:

```text
[[16.0, 8.0, 24.0, 12.0]] [[20.0, 10.0, 8.0, 4.0]]
```

**Practice 2.** A cup stands in front of a plate. What do `nms` and `batched_nms` do with two overlapping boxes of different classes?

```python
b = torch.tensor([[0, 0, 10, 10], [1, 1, 10, 10]]).float()
s = torch.tensor([0.9, 0.8])
print(nms(b, s, 0.5).tolist(), batched_nms(b, s, torch.tensor([0, 1]), 0.5).tolist())
```

Output:

```text
[0] [0, 1]
```

**Practice 3.** Check the focal loss numbers of example 4.

```python
p = torch.tensor([0.99, 0.30])                       # probability of the true answer
logit = torch.logit(p)
for gamma in (0, 2):
    print(gamma, sigmoid_focal_loss(logit, torch.ones(2), alpha=-1, gamma=gamma))      # alpha=-1: no class weight
```

Output:

```text
0 tensor([0.0101, 1.2040])
2 tensor([1.0050e-06, 5.8995e-01])
```

**Practice 4.** Choose a score threshold for a product: precision and recall at three cuts.

```python
for cut in (0.1, 0.5, 0.8):
    right = shown = 0
    for c in range(3):
        sc, ok, _ = match(found, test, c, 0.5)
        right += (ok & (sc > cut)).sum().item()
        shown += (sc > cut).sum().item()
    print(f"score > {cut}: precision {right / shown:.3f}, recall {right / total:.3f}")
```

Output:

```text
score > 0.1: precision 0.931, recall 0.978
score > 0.5: precision 0.980, recall 0.973
score > 0.8: precision 0.992, recall 0.955
```

## Common mistakes

:::warning Mixing box formats
Datasets and libraries use corners, corner with size, or centre with size. Draw a few boxes on their images before you train.
:::

:::warning Comparing mAP values with different rules
AP50 is normally much higher than AP75 and than the mean over ten thresholds. State the thresholds and the dataset.
:::

:::warning Changing the image but not the boxes
If augmentation flips or cuts the image, the boxes must be flipped or cut too.
:::

:::warning Forgetting images without objects
A detector that never sees empty scenes in testing may give many false alarms in real use. Include them.
:::

:::warning Cutting low scores before you calculate AP
A high score cut removes the right-hand end of the curve, and AP falls. Use a very low cut for testing and a chosen cut for the product.
:::

## Key points

:::key IoU
Shared area divided by covered area. It decides which detections are right, and it is strict with small and thin objects.
:::

:::key One stage or two
One-stage detectors predict on a dense grid at once. Two-stage detectors suggest regions and look again.
:::

:::key NMS
Keep the best box, remove those that overlap it too much, repeat. Repeats left over count as errors.
:::

:::key Average precision
Sort by score, match each object at most once, and take the area under the precision-recall curve. mAP is the mean over classes, and on COCO also over ten IoU thresholds.
:::

:::key Imbalance
Nearly all places are background. Focal loss turns down the easy ones.
:::

## Exam practice

**Short questions**

1. *Find the IoU of (0, 0, 6, 4) and (3, 0, 9, 4).* (3 marks)

   **Model answer:** The shared part is 3 wide and 4 high, so I = 12. Both areas are 24. The union is 24 + 24 − 12 = 36, and IoU = 12/36 = 0.33.

2. *Why does a detector need NMS, and what goes wrong if its threshold is too low?* (3 marks)

   **Model answer:** Several neighbouring places report the same object, and each extra report counts as a false positive. NMS keeps only the best. If the threshold is too low, boxes of real neighbouring objects are removed too, and recall falls.

3. *A model has AP50 = 0.80 and AP75 = 0.25. What does this tell you?* (2 marks)

   **Model answer:** It finds most objects and names them correctly, but its boxes are not tight. The place or size of the boxes should be improved.

4. *A cell predicts 3 boxes with 5 numbers each, and 10 class scores, on a 13 × 13 grid. Give the shape of the output and the number of values.* (2 marks)

   **Model answer:** Each cell has 3 × 5 + 10 = 25 numbers. The shape is 13 × 13 × 25, which is 4,225 values.

**Long questions**

5. *A class has 5 objects. Sorted by score, the detections are right, right, wrong, right, wrong, wrong. Work out precision and recall after each one, and the area under the corrected curve.* (10 marks)

   **Model answer:** Precision: 1, 1, 2/3, 3/4, 3/5, 1/2. Recall: 0.2, 0.4, 0.4, 0.6, 0.6, 0.6. Each precision is replaced by the highest one at the same or a higher recall. That is 1 up to a recall of 0.4, then 0.75 up to 0.6, and 0 after that, because two objects are never found. The area is 0.4 × 1 + 0.2 × 0.75 + 0.4 × 0 = 0.55. The two wrong detections at the end do not lower the area, because they come after the last right one. Finding the two missing objects would help most.

6. *Compare one-stage and two-stage detectors: how they work, their main difficulty, and which you would choose for a drone that must avoid birds.* (10 marks)

   **Model answer:** A one-stage detector predicts class, score and box for every place of a dense grid in one pass. A two-stage detector first suggests regions with a small network that shares features with the rest, and then classifies and corrects each region. The main difficulty of the first is imbalance: nearly all places are background, and their many small losses drown the few objects. Focal loss reduces the weight of easy examples and so closes much of the gap in quality. The second has a balanced second stage, but more parts and settings, and the work grows with the number of regions. A drone needs answers within a few hundredths of a second on a small computer, so a one-stage detector is the natural first choice. Birds are small and may fly in groups, which is hard for a coarse grid. So the detector needs a fine feature map, high-resolution images and an NMS threshold tested on flocks. The choice must be tested by recall on small birds and by the real time per image on the drone, not by mAP on a public dataset alone.

## Sources

- [S561] Redmon, Divvala, Girshick and Farhadi, "You Only Look Once", 2015
- [S562] Ren, He, Girshick and Sun, "Faster R-CNN", 2015
- [S563] Lin, Goyal, Girshick, He and Dollár, "Focal Loss for Dense Object Detection", 2017
- [S564] Carion and colleagues, "End-to-End Object Detection with Transformers", 2020
- [S565] *Dive into Deep Learning*, "Anchor Boxes"
- [S566] COCO evaluation code, `cocoeval.py`
- [S567] torchvision 0.29, documentation text and data of `torchvision.ops` and `torchvision.models.detection`
- [S576] Lin and colleagues, the COCO dataset, 2014
- [S577] Akyon, Altinuc and Temizel, slicing for small objects, 2022
- [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-5-graphs.py`.
