# Topic 6: Segmentation

## What you will learn

By the end of this topic you can:

- tell semantic, instance and image segmentation apart, and describe the shapes of input, output and label
- explain why a network must shrink and then enlarge an image, and what U-Net's skip connections add
- calculate Dice and IoU by hand and in code, and change one into the other
- choose a loss when nearly all pixels are background, and test its effect with several seeds
- find the weak points of a segmentation score: small objects, empty images, and averages that hide failures

**What you need first:** Topics 1 to 5 of this module, above all pooling, skip connections and IoU.

## The idea in plain words

A box around a river is of little use. It holds the river, two towns and a forest. To say how much land is under water, you need to know for **every pixel** whether it is water. **Segmentation** gives this answer: a second image of the same size, in which each pixel holds a class. This second image is called a **mask**.

The difficulty is that two needs pull in opposite directions. To know that a dark pixel is water and not a shadow, the network must see a wide area. To place the edge exactly, it must keep fine detail. Pooling helps with the first and destroys the second. U-Net, the main network of this topic, keeps both.

**An everyday comparison.** Imagine colouring a map. You step back to see what is land and what is sea. Then you step close to follow the coast with your pencil.

**Where the comparison stops being true.** You know that a coast is one unbroken line. The network decides for each pixel separately. Nothing forces it to draw one connected region, so a mask can have holes and loose dots.

## Formal definition

:::definition Semantic segmentation
**Semantic segmentation** gives every pixel of an image one class from a fixed list. Two touching objects of the same class become one region.
:::

:::definition Instance segmentation
**Instance segmentation** finds the pixels of each single object. Two dogs of the same class receive two separate masks [S573].
:::

:::definition Transposed convolution
A **transposed convolution** is a layer with learned weights that enlarges a feature map. Each input value is multiplied by the whole filter, and the results are placed `stride` pixels apart and added where they overlap.
:::

:::definition Dice coefficient
The **Dice coefficient** of two masks is twice the number of shared pixels divided by the sum of the sizes of both masks. For pixels it equals the **F1 score** [S570].
:::

## How it works

### Labelling every pixel

In classification, a batch gives scores with the shape (batch, classes). In segmentation, every pixel gets its own scores, so the shape is **(batch, classes, height, width)**. The label has the shape (batch, height, width) and holds a class number for each pixel. The loss is cross-entropy for each pixel, and then the mean over all of them [S572].

| Task | Answer | Two touching cells |
|---|---|---|
| Classification | One class for the image | "Cells" |
| Detection | A box for each object | Two boxes that overlap |
| Semantic segmentation | A class for each pixel | One joined region |
| Instance segmentation | A mask for each object | Two masks |

The plain term **image segmentation** is wider. It also covers old methods that cut an image into similar regions without any classes [S573].

A first idea is a stack of convolutions without pooling. It keeps every pixel, but each output sees only a small area (Topic 1), and large maps cost much memory. Most networks therefore first shrink the map and then enlarge it again.

There are two common ways to enlarge. **Interpolation** fills the new pixels from their neighbours, without any weights. A **transposed convolution** learns how to fill them.

:::formula Size after a transposed convolution
**out = (in − 1) · stride − 2 · padding + kernel**

- in, out: height or width before and after
- stride: how far apart the copies of the filter are placed
- padding: how many pixels are cut from each side of the result
- kernel: the size of the filter (dilation and output padding are left at their defaults)
:::

With kernel 2 and stride 2, a map with a side of 16 becomes (16 − 1) · 2 + 2 = **32**. The side is exactly doubled.

### U-Net

U-Net was made in 2015 for images from microscopes [S568]. It has three parts:

- **The path down.** Blocks of two 3 × 3 convolutions, each followed by ReLU. After each block, 2 × 2 max pooling halves the side, and the next block doubles the channels.
- **The path up.** At each step, a transposed convolution doubles the side and halves the channels. Two more convolutions follow.
- **Skip connections.** Before the convolutions on the way up, the map of the same size from the way down is placed beside the enlarged one.

At the end, a 1 × 1 convolution turns the channels of each pixel into class scores.

![A drawing of a small U-Net in the shape of the letter U. On the left, maps of 32, 16 and 8 pixels per side with 12, 24 and 48 channels go down. On the right, maps of 16 and 32 pixels go up. Two horizontal arrows carry the maps from the left to the right side, where they are joined.](images/topic-6-unet.svg)

*What to notice: the lowest map knows what is in the image, and the horizontal arrows bring back where the edges are.*

These skips are not the ones of residual networks. ResNet **adds** the old map to the new one, so both need the same number of channels. U-Net **joins** the channels, and the next convolution decides how to use them.

The original network took a tile of 572 × 572 pixels and gave a map of 388 × 388, because its convolutions had no padding [S568]. Many later versions, like ours below, use padding, so the output has the same size as the input.

U-Net became known for learning from few images. In one contest on microscope images it was trained on **35** partly labelled images and reached a mean IoU of **0.92**, against 0.83 for the second best method of 2015 [S568]. The authors name strong augmentation as a main reason, above all bending the images at random like rubber. Another idea of theirs is a weight for each pixel in the loss. It is large in the thin gaps between touching cells, so the network learns to keep cells apart [S568].

### Dice and IoU

**Pixel accuracy** is the share of pixels with the right class. It misleads when objects are small. If 2% of the pixels are tumour, a network that always says "healthy" reaches 98%.

:::formula Dice and IoU for masks
**Dice = 2I / (A + B)**  **IoU = I / (A + B − I)**  **Dice = 2 · IoU / (1 + IoU)**

- I: the number of pixels that are in both masks
- A: the number of pixels in the predicted mask
- B: the number of pixels in the true mask
:::

The third formula shows that the two scores always put two results for the same mask in the same order. Dice is never lower than IoU. So report one of them for the overlap, and say which.

Neither tells you **where** the errors are, and both are hard on small objects. Move a square mask by one pixel. With a side of 5 pixels the IoU falls to 4/6 = 0.67. With a side of 50 it falls only to 49/51 = 0.96.

![Line graph of Dice and IoU against the side of a square object, when the mask is one pixel off. For a side of 3 pixels Dice is 0.67 and IoU 0.50. Both rise quickly at first and are above 0.95 at a side of 50 pixels. Dice is always above IoU.](images/topic-6-size.svg)

*What to notice: the error is the same everywhere, one pixel. Only the size of the object changes.*

A large group of experts on medical images therefore recommends an overlap score **together with** a score for the outline, such as the share of the edge that lies within a tolerated distance. If all objects are very small, counting found objects may be the better question [S570].

**Dice as a loss.** Counting pixels has no useful gradient. If we replace the predicted 0 or 1 by the probability, Dice becomes smooth and can be trained. Milletari and colleagues proposed this in 2016 for scans in which the organ fills only a small part [S569].

:::formula Soft Dice loss for one class
**L = 1 − (2 · Σᵢ pᵢtᵢ + ε) / (Σᵢ pᵢ + Σᵢ tᵢ + ε)**

- pᵢ: the predicted probability of the class at pixel i
- tᵢ: 1 if pixel i belongs to the class, otherwise 0
- Σᵢ: the sum over all pixels of the batch
- ε: a small number, here 1, that avoids 0/0 when the class is absent
:::

Background pixels that are rightly predicted as background add almost nothing to this fraction, so they cannot drown the object. Cross-entropy, on the other hand, gives every pixel its own signal. The two are therefore often added together, as in the code below.

A third way is **weighted cross-entropy**. Each class gets a weight, larger for rare classes, and the loss of each pixel is multiplied by the weight of its true class. The mean is then divided by the sum of these weights and not by the number of pixels. In PyTorch this is the setting `weight`, with one number for each class [S572].

:::warning One empty image can change the average
If the true mask and the prediction are both empty, Dice is 0/0. Some programs count this as 1, some as 0, and some leave the image out. Decide on a rule, write it down, and report false alarms on empty images separately.
:::

### After training: from masks to answers

A mask is rarely the final product. Often one more step is needed: remove regions below a size, fill holes, count connected regions, or turn pixels into square metres. Test this last answer too. A model with a Dice of 0.9 can still count two touching cells as one.

A newer direction is a model that segments anything you point at. The Segment Anything model was trained on more than **1 billion** masks from 11 million images. Its input is a point, a box or another hint [S571]. It gives shapes and no class names, so you must still test it on your own images.

## Examples

:::example 1. By hand: Dice and IoU
The true mask has 10 pixels, the predicted one has 8, and they share 6. Dice = 2 × 6 / (8 + 10) = 12/18 = **0.67**. IoU = 6 / (8 + 10 − 6) = 6/12 = **0.50**. Check: 2 × 0.5 / (1 + 0.5) = 0.67.
:::

:::example 2. By hand: accuracy against Dice
A scan has 1,000 pixels, and 20 of them are tumour. A network that marks nothing has 980 right pixels, an accuracy of **98%**. Its Dice is 2 × 0 / (0 + 20) = **0**. Another network marks 25 pixels, and 15 of them are right. It has 10 wrong marks and 5 misses, so its accuracy is 98.5%. Its Dice is 30/45 = **0.67**. Accuracy hardly sees the difference.
:::

:::example 3. By hand: soft Dice loss
Four pixels have the true values (1, 1, 0, 0) and the probabilities (0.9, 0.6, 0.2, 0.1). Without ε, the shared part is 0.9 + 0.6 = 1.5. The sums are 1.8 and 2. The loss is 1 − 3/3.8 = **0.21**.
:::

:::example 4. Realistic: two ways to average
Image 1 has an object of 900 pixels. The mask has 900 pixels too and shares 855, so Dice is 0.95. Image 2 has an object of 20 pixels, and nothing was found, so Dice is 0. The mean over images is **0.475**. If all pixels are put together first, Dice = 2 × 855 / (900 + 920) = **0.94**. The second way hides a missed patient. The experts of [S570] therefore advise working out the score for each image first.
:::

## Real-world use

:::realworld Medicine: counting and measuring cells
U-Net was built for microscope images of cells and nerve tissue, and won a cell tracking contest in 2015 in two of its categories [S568]. The masks give the number, size and shape of cells over time, which no person could trace by hand for thousands of images.
:::

:::realworld Finance: flood damage
Imagine an insurer after a flood. A network marks water on a satellite image, and a map holds the outline of every insured house. The overlap of both tells the insurer which customers to call first. An error of one pixel can be several metres on the ground, so the outline matters.
:::

:::realworld Tech: a blurred background
Imagine a video call that hides your room. A small network marks the pixels that belong to a person in every frame. People notice flicker at the hair more than a slightly wrong Dice, so the team also tests how steady the mask is over time.
:::

:::realworld Research: following a forest
Imagine a team that marks forest on aerial images of the same valley over 30 years. The areas come from counting mask pixels. If the model marks 3% too much each year, the trend is still right. If its error changes with the season, the trend is false.
:::

## Code

The scenes are like those of Topic 5, but smaller, noisier and with masks instead of boxes. Each has 32 × 32 pixels and one or two real handwritten digits [S9] of the classes 0, 1 and 7. The masks mark the ink, so they are thin and hard to follow. The code ran with PyTorch 2.16 on a CPU.

### Images and masks

```python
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
print("images:", X.shape, " masks:", M.shape, M.dtype)
print("share of pixels:", {n: round((M == c).float().mean().item(), 3) for c, n in enumerate(names)})
```

Output:

```text
images: torch.Size([800, 1, 32, 32])  masks: torch.Size([800, 32, 32]) torch.int64
share of pixels: {'background': 0.925, '0': 0.025, '1': 0.024, '7': 0.026}
```

The mask has no channel axis, and its numbers are whole (`int64`), because cross-entropy needs class numbers. More than **92%** of the pixels are background. A network that finds nothing would reach that accuracy.

### Enlarging a map

```python
x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
up = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=2, bias=False)
nn.init.ones_(up.weight)
print(up(x)[0, 0].detach())
print(F.interpolate(x, scale_factor=2, mode="bilinear")[0, 0])
for k, s, p in ((2, 2, 0), (3, 2, 1), (4, 2, 1)):
    layer = nn.ConvTranspose2d(1, 1, k, stride=s, padding=p)
    print(f"kernel {k}, stride {s}, padding {p}: side 16 becomes", layer(torch.zeros(1, 1, 16, 16)).shape[-1])
```

Output:

```text
tensor([[1., 1., 2., 2.],
        [1., 1., 2., 2.],
        [3., 3., 4., 4.],
        [3., 3., 4., 4.]])
tensor([[1.0000, 1.2500, 1.7500, 2.0000],
        [1.5000, 1.7500, 2.2500, 2.5000],
        [2.5000, 2.7500, 3.2500, 3.5000],
        [3.0000, 3.2500, 3.7500, 4.0000]])
kernel 2, stride 2, padding 0: side 16 becomes 32
kernel 3, stride 2, padding 1: side 16 becomes 31
kernel 4, stride 2, padding 1: side 16 becomes 32
```

With a filter of ones, every value is copied into a 2 × 2 block. A trained filter would learn other weights.

**The settings of `nn.ConvTranspose2d`** [S572]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `in_channels`, `out_channels` | Channels before and after | Must be given | As in `Conv2d` |
| `kernel_size` | Side of the filter | Must be given | If it is not a multiple of the stride, overlaps are uneven and can leave a pattern of squares |
| `stride` | Distance between the copies | 1 | 2 roughly doubles the side |
| `padding` | Pixels cut from each side | 0 | Larger gives a smaller output |
| `output_padding` | Rows and columns added at one side | 0 | Repairs a size that is one too small |

### A small U-Net

```python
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

net = UNet(4)
print("scores:", net(X[:2]).shape)
print("parameters with skips:", sum(p.numel() for p in net.parameters()),
      " without:", sum(p.numel() for p in UNet(4, skip=False).parameters()))
```

Output:

```text
scores: torch.Size([2, 4, 32, 32])
parameters with skips: 66052  without: 59572
```

`torch.cat([b, y], 1)` joins the two maps along the channel axis. This is the skip connection. We add batch norm, which the first U-Net did not have, and a switch that turns the skips off for a test.

### Dice, IoU and two losses

```python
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

pred, true = torch.zeros(4, 5, dtype=torch.long), torch.zeros(4, 5, dtype=torch.long)
true[:2] = 1
pred[0, 1:] = 1
pred[1, :2] = 1
pred[3, :2] = 1
print("example 1 again: Dice {:.2f}, IoU {:.2f}".format(*overlap(pred, true, 1)))
```

Output:

```text
example 1 again: Dice 0.67, IoU 0.50
```

`one_hot` puts the classes on the last axis, so `permute` moves them to second place, where the scores have them. `sum((0, 2, 3))` adds over images, rows and columns, and leaves one number for each class.

### Which loss, and do the skips help?

```python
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

def report(name, model):
    p = masks_of(model, Xt)
    d = [overlap(p, Mt, c)[0] for c in (1, 2, 3)]
    print(f"{name:22} accuracy {(p == Mt).float().mean():.3f}  Dice", [round(v, 2) for v in d], f"mean {sum(d)/3:.3f}")

nothing = torch.zeros_like(Mt)
print(f"all background         accuracy {(nothing == Mt).float().mean():.3f}  Dice 0")
unet = fit(ce_dice)
report("cross-entropy", fit(F.cross_entropy))
report("cross-entropy + Dice", unet)
report("the same, no skips", fit(ce_dice, skip=False))
```

Output:

```text
all background         accuracy 0.928  Dice 0
cross-entropy          accuracy 0.981  Dice [0.81, 0.84, 0.7] mean 0.788
cross-entropy + Dice   accuracy 0.988  Dice [0.89, 0.89, 0.88] mean 0.886
the same, no skips     accuracy 0.978  Dice [0.79, 0.86, 0.8] mean 0.817
```

All accuracies lie close together and look excellent. Dice shows larger differences. Here the Dice term seems to give ten points more, and removing the skips costs seven. But this is one run of each. Before you believe it, look at three.

![Bar chart of mean Dice for five ways of training, with a dot for each of three seeds. The means are 0.85 for cross-entropy, 0.85 for weighted cross-entropy, 0.88 for Dice, 0.89 for cross-entropy plus Dice and 0.83 for the same without skips. The dots of plain cross-entropy are 0.79, 0.88 and 0.89, far apart. Those of the sum lie close together.](images/topic-6-losses.svg)

*What to notice: two of the three runs with plain cross-entropy are nearly as good as the sum. The first was unlucky, and it was the one that we printed above.*

So the honest summary is this. The skips helped in all three runs. The Dice term helped a little on average, and its three runs were much closer together. Three seeds are still few, but they already corrected a wrong impression.

![Three test scenes in rows. The columns show the noisy image, the true mask, the mask of the network without skips and the mask of the full U-Net. In the second and third row the full U-Net follows the true strokes almost exactly, while the network without skips draws them too thick. In the first row both make errors: the small 0 is broken, and the full U-Net gives the lower part of a 1 to the class 7.](images/topic-6-masks.svg)

*What to notice: with skips the outlines are sharper. But in the first row, one digit gets two classes. Nothing tells the network that a digit has only one.*

### Common errors and how to fix them

```python
F.cross_entropy(net(X[:2]), M[:2].unsqueeze(1))  # error
```

Output:

```text
RuntimeError: only batches of spatial targets supported (3D tensors) but got targets of dimension: 4
```

The mask must not have a channel axis. Leave out `unsqueeze`, or remove the axis with `squeeze(1)`.

```python
F.cross_entropy(net(X[:2]), M[:2].float())  # error
```

Output:

```text
RuntimeError: expected target dtype to be Long or Byte, but got Float
```

Class numbers must be whole. Use `.long()`.

```python
net(torch.zeros(1, 1, 30, 30))  # error
```

Output:

```text
RuntimeError: Sizes of tensors must match except in dimension 1. Expected size 15 but got size 14 for tensor number 1 in the list.
```

A side of 30 becomes 15 and then 7. Enlarged again, 7 gives 14, which does not fit 15. The side must be divisible by 4, because we pool twice. Pad the image, and cut the result:

```python
image = torch.zeros(1, 1, 30, 30)
padded = F.pad(image, (0, 2, 0, 2), mode="reflect")
print(padded.shape, "->", net(padded)[..., :30, :30].shape)
```

Output:

```text
torch.Size([1, 1, 32, 32]) -> torch.Size([1, 4, 30, 30])
```

A silent error is worse than these three. If you resize a mask with bilinear interpolation, class 0 and class 2 mix to 1 at the edges, which is a different class. Resize masks with `mode="nearest"`:

```python
small = torch.tensor([[[[0.0, 2.0]]]])
print("bilinear:", F.interpolate(small, size=(1, 4), mode="bilinear").tolist())
print("nearest: ", F.interpolate(small, size=(1, 4), mode="nearest").tolist())
```

Output:

```text
bilinear: [[[[0.0, 0.5, 1.5, 2.0]]]]
nearest:  [[[[0.0, 0.0, 2.0, 2.0]]]]
```

### Pixels without a label

Experts cannot always say what a pixel shows, or have time for only a part of the image. Such pixels get a number of their own in the mask, often 255. The loss must leave them out. The setting `ignore_index` does this [S572]. Here we pretend that the upper half of two masks was never labelled:

```python
scores, partly = net(X[:2]), M[:2].clone()
partly[:, :16] = 255
print(f"255 left out:    {F.cross_entropy(scores, partly, ignore_index=255):.4f}")
print(f"lower half only: {F.cross_entropy(scores[:, :, 16:], M[:2, 16:]):.4f}")
```

Output:

```text
255 left out:    1.6885
lower half only: 1.6885
```

Both lines give the same loss. Leave the same pixels out of Dice and IoU too, and say in the report that your scores hold for labelled pixels only.

### Practice examples

**Practice 1.** Change IoU into Dice and back.

```python
for j in (0.2, 0.5, 0.8, 0.9):
    d = 2 * j / (1 + j)
    print(f"IoU {j:.2f}  Dice {d:.3f}  back {d / (2 - d):.2f}")
```

Output:

```text
IoU 0.20  Dice 0.333  back 0.20
IoU 0.50  Dice 0.667  back 0.50
IoU 0.80  Dice 0.889  back 0.80
IoU 0.90  Dice 0.947  back 0.90
```

**Practice 2.** What does a mask that is one pixel off cost at different sizes?

```python
for side in (5, 10, 50):
    t = torch.zeros(60, 60, dtype=torch.long)
    t[2:2+side, 2:2+side] = 1
    print(side, "Dice {:.3f}  IoU {:.3f}".format(*overlap(t.roll(1, dims=1), t, 1)))
```

Output:

```text
5 Dice 0.800  IoU 0.667
10 Dice 0.900  IoU 0.818
50 Dice 0.980  IoU 0.961
```

**Practice 3.** Compare the two ways to average for the class "7".

```python
p = masks_of(unet, Xt)
present = [i for i in range(len(Mt)) if (Mt[i] == 3).any()]
each = torch.tensor([overlap(p[i], Mt[i], 3)[0] for i in present])
print(f"all pixels together {overlap(p, Mt, 3)[0]:.3f}  mean over images {each.mean():.3f}  worst image {each.min():.3f}")
absent = [i for i in range(len(Mt)) if not (Mt[i] == 3).any()]
print("images without a 7:", len(absent), " with a false 7:", sum((p[i] == 3).any().item() for i in absent))
```

Output:

```text
all pixels together 0.881  mean over images 0.849  worst image 0.000
images without a 7: 106  with a false 7: 8
```

**Practice 4.** Remove small loose regions. Does it help, and when does it begin to harm?

```python
from scipy.ndimage import label
def clean(mask, least):
    out = mask.clone()
    for c in (1, 2, 3):
        regions, n = label((mask == c).numpy(), structure=[[1, 1, 1]] * 3)
        for r in range(1, n + 1):
            here = torch.tensor(regions == r)
            if here.sum() < least:
                out[here] = 0
    return out

for least in (1, 5, 10, 20):
    q = torch.stack([clean(m, least) for m in p])
    print(least, "mean Dice", round(sum(overlap(q, Mt, c)[0] for c in (1, 2, 3)) / 3, 3))
```

Output:

```text
1 mean Dice 0.886
5 mean Dice 0.886
10 mean Dice 0.886
20 mean Dice 0.875
```

Here it brings nothing, because the masks have few loose dots, and at 20 pixels real digits begin to disappear. Choose such a size on validation images, not on the test images as in this short exercise.

## Common mistakes

:::warning Reporting pixel accuracy alone
With 92% background, 92% accuracy means nothing. Report Dice or IoU for each class, without the background.
:::

:::warning Averaging the background into the score
The background is easy and has a Dice near 1. In a mean over two classes it lifts a poor 0.5 to about 0.75.
:::

:::warning Changing the image but not the mask
Turn, flip and crop both in the same way. Change brightness and noise in the image only.
:::

:::warning Comparing Dice with IoU
A Dice of 0.80 is an IoU of 0.67. Check which one a paper reports before you compare.
:::

:::warning Splitting by tile or slice
Neighbouring slices of one patient, or tiles of one photo, look alike. Split by patient or place, as in Topic 4.
:::

## Key points

:::key One class for each pixel
Scores have the shape (batch, classes, height, width), and masks (batch, height, width) with whole numbers.
:::

:::key U-Net
A path down for meaning, a path up for size, and skips that join the fine detail from the left to the right.
:::

:::key Dice and IoU
Dice = 2I/(A + B), IoU = I/(A + B − I). They order results in the same way, and Dice is never the lower one.
:::

:::key The loss for rare objects
Cross-entropy gives every pixel a signal, but the background rules it. Dice looks at the object. Their sum is a good first choice. Compare losses with several seeds.
:::

:::key Look behind the mean
Report each class, the worst images, the empty images, and a score for the outline if edges matter.
:::

## Exam practice

**Short questions**

1. *A predicted mask has 40 pixels, the true mask 60, and they share 30. Find Dice and IoU.* (3 marks)

   **Model answer:** Dice = 2 × 30 / (40 + 60) = 0.60. IoU = 30 / (40 + 60 − 30) = 30/70 = 0.43.

2. *What do the skip connections of U-Net carry, and how do they differ from those of ResNet?* (3 marks)

   **Model answer:** They carry fine feature maps from the path down to the layer of the same size on the path up, which helps to place edges. U-Net joins the channels of both maps, while ResNet adds the two maps.

3. *A transposed convolution has kernel 4, stride 2 and padding 1. What is the output side for an input side of 20?* (2 marks)

   **Model answer:** (20 − 1) × 2 − 2 × 1 + 4 = 38 − 2 + 4 = 40.

4. *Give the difference between semantic and instance segmentation, with an example where it matters.* (3 marks)

   **Model answer:** Semantic segmentation gives each pixel a class. Instance segmentation also separates objects of the same class. When cells are counted, two touching cells must be two objects. A semantic mask would join them.

**Long questions**

5. *A network finds small tumours in scans. Its pixel accuracy is 99.6%, and its mean Dice is 0.31. Explain both numbers, and propose changes to training and testing.* (10 marks)

   **Model answer:** Nearly all pixels are healthy, so a network that marks almost nothing is right almost everywhere. Accuracy counts all these easy pixels. Dice ignores healthy pixels that were rightly left out, and compares only the marked and true tumour pixels, so 0.31 shows that the overlap is poor. In training, use the sum of cross-entropy and Dice, or a higher weight for tumour pixels. Show tiles with tumours more often, use a higher resolution so that small tumours keep enough pixels, augment image and mask together, and consider a pretrained path down. In testing, split by patient and report Dice for each patient with the worst cases, not one pooled value. Add the share of tumours found, the false alarms on healthy scans, and a score for the outline. For very small tumours one pixel changes Dice a lot, so the share found is the more useful number.

6. *Describe the path of a 64 × 64 grey image through a U-Net with two poolings, 16 channels in the first block and 3 classes. Give the shape after each main step, and explain why the skips are needed.* (10 marks)

   **Model answer:** With padding, the first block gives (16, 64, 64). Pooling halves the side, and the second block gives (32, 32, 32). Pooling and the lowest block give (64, 16, 16). The first transposed convolution gives (32, 32, 32). Joined with the map of the second block this is (64, 32, 32), and two convolutions reduce it to (32, 32, 32). The next transposed convolution gives (16, 64, 64). Joined with the map of the first block it is (32, 64, 64), and two convolutions give (16, 64, 64). A 1 × 1 convolution gives (3, 64, 64), one score for each class and pixel. In the lowest map, one position stands for a block of 4 × 4 pixels, so the exact place of an edge is no longer clear. The enlarging layers can only guess it. The skips bring maps that were never shrunk to this size, so the network can combine the meaning from below with the exact edges from the side.

## Sources

- [S568] Ronneberger, Fischer and Brox, "U-Net", 2015
- [S569] Milletari, Navab and Ahmadi, "V-Net", 2016
- [S570] Maier-Hein, Reinke and colleagues, "Metrics Reloaded"
- [S571] Kirillov and colleagues, "Segment Anything", 2023
- [S572] PyTorch 2.16, documentation text of `torch.nn.ConvTranspose2d` and `torch.nn.CrossEntropyLoss`
- [S573] *Dive into Deep Learning*, "Semantic Segmentation and the Dataset"
- [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-6-graphs.py`.
