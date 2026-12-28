# Topic 3: Residual networks

## What you will learn

By the end of this topic you can:

- explain the degradation problem, and why it is not overfitting
- write a residual block, with and without a change of shape
- show with the chain rule why a skip connection keeps gradients usable
- compare plain, bottleneck and ConvNeXt-style blocks by their cost
- read a claim such as "our new design is better" with care, because training recipes matter as much

**What you need first:** Topics 1 and 2 of this module, the chain rule (Module 2, Topic 2), and starting weights and normalisation (Module 4, Topics 3 and 4).

## The idea in plain words

More layers should never hurt. Take a good network with 20 layers and add 36 more. If the new layers simply passed their input on unchanged, the longer network would be exactly as good as the short one. In practice, plain deep networks got **worse**, even on the data they were trained on. The good solution existed, but training did not find it.

The cure is almost too simple. Let each group of layers compute only a **change**, and add this change to its input. Doing nothing is now easy: the change must only become zero.

**An everyday comparison.** Imagine a text that passes through fifty editors. If each editor has to write the whole text again from memory, small errors pile up, and little is left at the end. If each one gets the text and only marks corrections, an editor without ideas does no harm.

**Where the comparison stops being true.** Editors work one after another and are finished. In a network, all blocks are trained together, and the corrections of one block depend on those of all others. Also, a "correction" may change the numbers completely. Nothing forces it to be small.

## Formal definition

:::definition Degradation problem
**Degradation** means that a deeper plain network reaches a **higher training error** than a shallower one, although the deeper one could copy the shallower one exactly.
:::

:::definition Residual block
A **residual block** computes a function **F**(**x**) with a few layers and adds its input to the result. The path that carries the input past the layers is called a **skip connection** or **shortcut**.
:::

:::formula Residual block
**y = F(x) + x** if both have the same shape

**y = F(x) + W·x** if the shape changes

- **x**, **y**: input and output of the block
- **F**: the learned layers, usually two or three convolutions with normalisation and activation
- **W**: a learned 1 × 1 convolution, with stride 2 if the map must shrink
:::

The name comes from the target. If the block should compute *f*(**x**), then its layers only have to learn the **residual** *f*(**x**) − **x**. The definitions follow the original paper [S520] and section 7.4 of *Dive into Deep Learning* [S521].

## How it works

### Why deeper got worse

In 2015, He and others trained plain networks with 20 and with 56 layers on small pictures. The one with 56 layers had a higher error on the test pictures **and** on the training pictures [S520]. This rules out overfitting: a network that overfits has a *low* training error.

On ImageNet they saw the same. The table shows top-1 validation errors [S520]:

| Layers | Plain | With skip connections |
|---|---|---|
| 18 | 27.94% | 27.88% |
| 34 | **28.54%** | **25.03%** |

Without shortcuts, 16 more layers made things worse. With them, the same 16 layers helped.

We repeated the idea on a small scale with the 8 × 8 digits: the same blocks, the same training, with and without skip connections.

![Two line graphs of error against 8, 14, 26 and 38 weight layers. Without skip connections the training error rises from about 9 to 66 per cent and the test error from about 13 to 66 per cent. With skip connections the training error stays between 1 and 2 per cent and the test error between 5 and 7 per cent.](images/topic-3-depth.svg)

*What to notice: the plain networks fail on the training digits too. So they do not memorise too much, they learn too little. All networks had only 6 rounds of training, and the bars show the spread over three seeds.*

**What is the cause?** The weights for a good solution exist, so it is a problem of **optimisation**. Vanishing gradients (Module 4, Topic 3) are the usual suspect. But the paper used batch normalisation, checked the size of the gradients, and argues that vanishing gradients are unlikely to be the reason [S520]. The honest summary: plain deep networks are hard to train, starting weights and normalisation cure only a part of it, and the full explanation is still discussed.

### Skip connections

![Three diagrams. A plain block sends x through two 3 by 3 convolutions and gives F of x. A residual block does the same, but a second path carries x unchanged around the layers to a plus sign, giving F of x plus x. A bottleneck block has a 1 by 1, a 3 by 3 and a 1 by 1 convolution inside the same kind of loop.](images/topic-3-blocks.svg)

*What to notice: the orange path has no weights. It adds no parameters and almost no work.*

**Reason 1: doing nothing is easy.** A plain block must learn weights that copy its input. A residual block copies its input if **F** gives 0, for example when the weights of its last layer are 0. So the deeper network contains the shallower one in a simple way. In [S521] this is described with nested sets of functions: adding a block can only enlarge the set of functions that the network can reach.

**Reason 2: the gradient has a direct path.** Use the chain rule on one block with single numbers:

:::formula Gradient through a residual block
**∂L/∂x = ∂L/∂y · (∂F/∂x + 1)**

- *L*: the loss; *y* = F(*x*) + *x*: the output of the block
- ∂F/∂x: slope of the learned layers
- **1**: slope of the shortcut
:::

**By hand.** Take 20 blocks in a row, and let each F have the slope 0.1. Without shortcuts the slopes are multiplied: 0.1²⁰ = 10⁻²⁰. Practically nothing arrives at the first block. With shortcuts, each factor is 1.1, and 1.1²⁰ ≈ **6.7**. If the slope is −0.1, each factor is 0.9, and 0.9²⁰ ≈ **0.12**. In both cases the first block still receives a usable signal.

The example also shows a danger: factors above 1 grow. This is one reason why residual networks still use normalisation.

![Line graph on a logarithmic scale of gradient size in each of 24 blocks before training. In the plain network the size rises from about 0.2 in the last block to about 260 in the first block. With skip connections it stays between about 0.3 and 2.5.](images/topic-3-gradient.svg)

*What to notice: with batch normalisation the plain gradients do not vanish here. They grow by a factor of about 1,000 towards the first block, so no single learning rate suits all blocks. With skip connections the sizes stay within a factor of about 10.*

**Reason 3: a smoother problem.** Li and others study pictures of the loss as a function of the weights, and start from the known observation that skip connections give loss functions that are easier to train [S526].

**When the shape changes.** Addition needs equal shapes. If a block halves the map and doubles the channels, the shortcut must do the same. The paper compared three ways [S520]:

| Shortcut | Top-1 error, 34 layers |
|---|---|
| A: fill the new channels with zeros | 25.03% |
| B: 1 × 1 convolution only where the shape changes | 24.52% |
| C: 1 × 1 convolution everywhere | 24.19% |

The differences are small. So the learned projection is not what cures degradation, and B is the usual choice.

**The bottleneck block.** For 50 layers and more, the paper uses 1 × 1, 3 × 3, 1 × 1: first reduce the channels, then look at neighbours, then restore the channels [S520]. For 256 channels, without biases:

- two 3 × 3 layers: 2 × 256 × 256 × 9 = 1,179,648 weights
- bottleneck with 64 inner channels: 256 × 64 + 64 × 64 × 9 + 64 × 256 = **69,632** weights, about 17 times fewer

**Order inside the block.** In the first design, a ReLU follows the addition, so the direct path is not completely free. A second paper by the same authors studied shortcuts and activations that leave the path free, and trained a network with **1,001** layers to **4.62%** error on CIFAR-10, a set of small colour pictures [S522]. Putting normalisation and activation *before* each convolution is known as the **pre-activation** form.

**Depth is still not free.** On CIFAR-10, the original design had 6.43% test error with 110 layers and 7.93% with 1,202 layers. The authors explain the second value by overfitting: 19.4 million parameters are too many for this small dataset [S520]. Skip connections solve the *training* problem, not every problem.

**Adding or joining?** DenseNet gives each layer the maps of **all** earlier layers as input. With L layers this makes L(L + 1) / 2 connections in place of L [S527]. The maps are put side by side as extra channels, not added. Joining keeps all information, but the number of channels grows from layer to layer.

### Modern convolutional networks

A residual network has a **stem** (a first layer that shrinks the picture), four **stages** with blocks of the same shape, and global average pooling with one dense layer. ResNet-18 has two blocks in each stage. From stage to stage the map halves and the channels double [S521]. Most later networks kept this skeleton and changed the blocks.

**First lesson: the recipe counts.** The same ResNet-50 with newer methods for optimisation and augmentation reaches **80.4%** top-1 accuracy on ImageNet at 224 × 224, without extra data [S524]. Its architecture is that of 2015.

**Second lesson: many small steps.** Liu and others started from a ResNet-50 and changed one thing at a time until they had **ConvNeXt** [S523].

![Dot chart of ImageNet top-1 accuracy for 14 steps. ResNet-50 with old training has 76.1 per cent. The new training recipe gives 78.8. Depthwise convolution alone lowers it to 78.3, and more channels raise it to 80.5. The last step, separate shrinking layers, gives 82.0.](images/topic-3-modern.svg)

*What to notice: the largest single jump, 2.7 points, comes from training, not from the design. The numbers are from table 10 of the paper; we drew the graph.*

The most important changes in the block:

- A **depthwise** 7 × 7 convolution looks at neighbours. Alone it costs accuracy (78.3%), but it saves so much work that the network can have more channels (80.5%).
- An **inverted bottleneck**: the block widens to 4 times the channels in the middle, where the first ResNets made it narrower.
- **GELU**, a smooth relative of ReLU, and only one activation for each block.
- **Layer normalisation** in place of batch normalisation.

The result, ConvNeXt-T, reaches **82.0%** with 4.5 billion multiply-adds. A vision transformer of the same cost, Swin-T, has 81.3% in the same table [S523]. (Transformers are the subject of Module 7.) So convolution was not out of date. A part of the lead of newer models came from their training and from many details.

**What is still open.** Results on ImageNet do not settle which design is best for your data. With few pictures, for small objects, or on a phone, the order can change. Compare on your own validation data, with the same recipe for each model (Module 4, Topic 6).

## Examples

:::example 1. Simple: one block with numbers
Let **x** = (2, −1) and **F**(**x**) = (0.5, 1.5). The block gives **F**(**x**) + **x** = (2.5, 0.5). If **F** gives (0, 0), the block gives **x** back.
:::

:::example 2. In between: which target is easier?
A block should compute *f*(*x*) = 1.05 · *x*. A plain block must learn the factor 1.05. A residual block must learn only 0.05 · *x*, which lies close to its natural starting point near 0. If the target were −*x*, the residual block would have to learn −2 · *x*, and the shortcut would be no help. Skip connections help when good blocks make changes that are small or gradual.
:::

:::example 3. In between: repairing a shape
A block turns 64 × 56 × 56 into 128 × 28 × 28. The input cannot be added to this. A 1 × 1 convolution from 64 to 128 channels with stride 2 gives 128 × 28 × 28 and costs 64 × 128 = 8,192 weights without biases. For comparison, the two 3 × 3 layers of the block have 73,728 + 147,456 = 221,184 weights.
:::

:::example 4. Realistic: choosing a network
A clinic has 5,000 labelled pictures and one graphics card. The team thinks of a ResNet with 152 layers. Better first steps: take an 18-layer or 50-layer residual network, start from trained weights (Topic 4), and look at both error curves. If the *training* error stays high, more capacity or longer training may help. If only the *validation* error is high, more depth is the wrong cure.
:::

## Real-world use

:::realworld Medicine: chest X-rays
CheXNet is a convolutional network with **121** layers, trained on more than **100,000** chest X-rays with 14 diseases. Its authors report a higher F1 score for pneumonia than the average of four radiologists on their test set [S525]. This is a preprint with one test set. Module 1 showed how such networks can fail in another hospital.
:::

:::realworld Research: winning a contest with depth
An ensemble of six residual networks won the 2015 ImageNet classification contest with **3.57%** top-5 error. The network with 152 layers needs 11.3 billion operations, still fewer than VGG-19 with 19.6 billion [S520].
:::

:::realworld Tech: a strong old baseline
The developers of a widely used library of vision models published training recipes for the plain ResNet-50 [S524]. A team can thus test whether a new design beats a well-trained old one before it pays for the change.
:::

## Code

The code ran with PyTorch 2.16 and torchvision 0.29 on a CPU.

### A block with and without the skip connection

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class Block(nn.Module):
    def __init__(self, c_in, c, stride=1, skip=True):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(c_in, c, 3, stride, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))
        self.skip = skip
        same = c_in == c and stride == 1
        self.short = nn.Identity() if same else nn.Sequential(
            nn.Conv2d(c_in, c, 1, stride, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        out = self.layers(x)
        if self.skip:
            out = out + self.short(x)
        return torch.relu(out)

x = torch.randn(2, 64, 56, 56)
print("same shape:", tuple(Block(64, 64)(x).shape))
print("new shape: ", tuple(Block(64, 128, stride=2)(x).shape))
```

Output:

```text
same shape: (2, 64, 56, 56)
new shape:  (2, 128, 28, 28)
```

**The settings of our block**

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `c_in`, `c` | Channels in and out | must be given | If they differ, the shortcut needs a 1 × 1 convolution |
| `stride` | Stride of the first convolution **and** of the shortcut | 1 | 2 halves the map |
| `skip` | Use the shortcut? | `True` | `False` gives the plain block |

The convolutions have no bias, because batch normalisation adds its own shift.

### Doing nothing is easy

If the last normalisation multiplies by 0, then **F** gives 0. We put ten such blocks behind a feature map:

```python
torch.manual_seed(0)
x = torch.randn(4, 16, 8, 8).relu()
blocks = nn.Sequential(*[Block(16, 16) for _ in range(10)])
print("changed before:", not torch.allclose(blocks(x), x))
for b in blocks:
    nn.init.zeros_(b.layers[4].weight)
print("20 more layers, same output:", torch.allclose(blocks(x), x))
```

Output:

```text
changed before: True
20 more layers, same output: True
```

The outer ReLU does no harm here, because the input has no negative entries. In torchvision, the setting `zero_init_residual=True` starts every block like this. A comment in the source code there says that it improves the result by 0.2 to 0.3 points [S519].

### Degradation on your own computer

```python
from sklearn.datasets import load_digits

d = load_digits()
data = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16
label = torch.tensor(d.target)
Xtr, ytr, Xte, yte = data[:1200], label[:1200], data[1200:], label[1200:]

def make(blocks, skip, c=16):
    return nn.Sequential(nn.Conv2d(1, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                         *[Block(c, c, skip=skip) for _ in range(blocks)],
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10))

def error(net, X, y):
    net.eval()
    with torch.no_grad():
        return (net(X).argmax(1) != y).float().mean().item()

def fit(net, epochs=5, lr=0.01):
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad(); F.cross_entropy(net(Xtr[b]), ytr[b]).backward(); opt.step()
    return net

for blocks in (3, 12):
    for skip in (False, True):
        torch.manual_seed(0)
        net = fit(make(blocks, skip))
        n = sum(p.numel() for p in net.parameters())
        print(f"{2 * blocks + 2:2d} layers, skip={skip!s:5}  parameters {n:6d}  "
              f"training error {error(net, Xtr, ytr):5.1%}  test error {error(net, Xte, yte):5.1%}")
```

Output:

```text
 8 layers, skip=False  parameters  14362  training error 27.1%  test error 31.7%
 8 layers, skip=True   parameters  14362  training error  8.3%  test error 15.2%
26 layers, skip=False  parameters  56410  training error 73.1%  test error 73.7%
26 layers, skip=True   parameters  56410  training error  6.0%  test error 10.2%
```

Both versions of a depth have exactly the same number of parameters. Only one addition differs. Longer training or another learning rate would help the plain network, so the size of the gap belongs to this short experiment. That it is harder to train is the point.

### Looking at the gradients

```python
for skip in (False, True):
    torch.manual_seed(0)
    net = make(24, skip)
    F.cross_entropy(net(Xtr[:128]), ytr[:128]).backward()
    g = [b.layers[0].weight.grad.norm().item() for b in net if isinstance(b, Block)]
    print(f"skip={skip!s:5}  block 1: {g[0]:8.2f}   block 12: {g[11]:6.2f}   block 24: {g[23]:5.2f}")
```

Output:

```text
skip=False  block 1:   391.07   block 12:   8.12   block 24:  0.15
skip=True   block 1:     2.77   block 12:   0.47   block 24:  0.30
```

### Blocks compared by cost

```python
def conv(a, b, k, groups=1):
    return nn.Conv2d(a, b, k, padding=k // 2, groups=groups, bias=False)

basic = nn.Sequential(conv(256, 256, 3), conv(256, 256, 3))
bottleneck = nn.Sequential(conv(256, 64, 1), conv(64, 64, 3), conv(64, 256, 1))
convnext = nn.Sequential(conv(256, 256, 7, groups=256), conv(256, 1024, 1), conv(1024, 256, 1))
for name, m in [("basic", basic), ("bottleneck", bottleneck), ("ConvNeXt style", convnext)]:
    print(f"{name:15s} {[p.numel() for p in m.parameters()]}  total {sum(p.numel() for p in m.parameters())}")
```

Output:

```text
basic           [589824, 589824]  total 1179648
bottleneck      [16384, 36864, 16384]  total 69632
ConvNeXt style  [12544, 262144, 262144]  total 536832
```

In the ConvNeXt-style block, the 7 × 7 layer holds only 2% of the weights. Nearly everything goes into mixing channels. A large depthwise kernel is therefore cheap.

### A ConvNeXt-style block

```python
class ModernBlock(nn.Module):
    def __init__(self, c, kernel=7, widen=4):
        super().__init__()
        self.near = nn.Conv2d(c, c, kernel, padding=kernel // 2, groups=c)
        self.norm = nn.LayerNorm(c)
        self.mix = nn.Sequential(nn.Linear(c, widen * c), nn.GELU(), nn.Linear(widen * c, c))

    def forward(self, x):
        out = self.near(x).permute(0, 2, 3, 1)
        out = self.mix(self.norm(out)).permute(0, 3, 1, 2)
        return x + out

for kernel, widen in [(3, 4), (7, 4), (7, 2)]:
    m = ModernBlock(96, kernel, widen)
    print(f"kernel={kernel} widen={widen}  out {tuple(m(torch.zeros(1, 96, 14, 14)).shape)}  parameters {sum(p.numel() for p in m.parameters())}")
```

Output:

```text
kernel=3 widen=4  out (1, 96, 14, 14)  parameters 75360
kernel=7 widen=4  out (1, 96, 14, 14)  parameters 79200
kernel=7 widen=2  out (1, 96, 14, 14)  parameters 42144
```

- `permute` moves the channels to the last axis, where `LayerNorm` and `Linear` expect them. There, `Linear` is a 1 × 1 convolution (Topic 1).
- Nothing follows the addition, so the direct path through the network stays free.
- This is the core of the block. The version in torchvision adds a learned scale for each channel and randomly leaves out whole blocks during training [S519].

### Ready-made networks

```python
def cost(make, size=224):
    with torch.device("meta"):
        net, x = make().eval(), torch.zeros(1, 3, size, size)
    macs = []
    def note(m, i, o):
        places = o.numel() // (m.out_channels if isinstance(m, nn.Conv2d) else m.out_features)
        macs.append(m.weight.numel() * places)
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            m.register_forward_hook(note)
    net(x)
    return sum(p.numel() for p in net.parameters()) / 1e6, sum(macs) / 1e9

for name in ["vgg16", "resnet18", "resnet34", "resnet50", "mobilenet_v2", "convnext_tiny"]:
    p, m = cost(getattr(models, name))
    print(f"{name:14s} {p:7.1f} million parameters {m:6.2f} billion MACs")
```

Output:

```text
vgg16            138.4 million parameters  15.47 billion MACs
resnet18          11.7 million parameters   1.81 billion MACs
resnet34          21.8 million parameters   3.66 billion MACs
resnet50          25.6 million parameters   4.09 billion MACs
mobilenet_v2       3.5 million parameters   0.30 billion MACs
convnext_tiny     28.6 million parameters   4.46 billion MACs
```

ResNet-34 has twice as many weight layers as VGG-16, but it needs about a quarter of the work and a sixth of the parameters. The paper gives 3.8 billion for ResNet-50, and we count 4.1, because torchvision puts the stride into the 3 × 3 layer and not into the first 1 × 1 layer [S519].

### Common errors and how to fix them

```python
x = torch.randn(1, 64, 8, 8)
layers = nn.Conv2d(64, 128, 3, stride=2, padding=1)
layers(x) + x  # error
```

Output:

```text
RuntimeError: The size of tensor a (4) must match the size of tensor b (8) at non-singleton dimension 3
```

The shapes (128, 4, 4) and (64, 8, 8) do not fit. Give the shortcut a 1 × 1 convolution with the same stride:

```python
short = nn.Conv2d(64, 128, 1, stride=2)
print((layers(x) + short(x)).shape)
```

Output:

```text
torch.Size([1, 128, 4, 4])
```

A more dangerous case gives no error at all, because broadcasting (Module 1, Topic 2) hides it:

```python
a = torch.randn(1, 64, 1, 1)
print((a + x).shape)
```

Output:

```text
torch.Size([1, 64, 8, 8])
```

If a layer has shrunk the map to 1 × 1 by mistake, the sum still "works". Check the shapes inside the block with an `assert`.

The next one appears when you change `x` in place and then need the old value in the backward pass:

```python
x = torch.randn(1, 4, requires_grad=True)
h = torch.sigmoid(x)
h += h * 0.5
h.sum().backward()  # error
```

Output:

```text
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [1, 4]], which is output 0 of Sigmoid, is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
```

`+=` overwrites values that the backward pass still needs. Write `h = h + h * 0.5`.

### Practice examples

**Practice 1.** Repeat the calculation with 20 blocks by hand and with autograd.

```python
for slope in (0.1, -0.1):
    x = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    plain = res = x
    for _ in range(20):
        plain, res = slope * plain, res + slope * res
    gp, gr = torch.autograd.grad(plain, x, retain_graph=True)[0], torch.autograd.grad(res, x)[0]
    print(f"slope {slope:4}: plain {gp.item():.1e}   residual {gr.item():.2f}")
```

Output:

```text
slope  0.1: plain 1.0e-20   residual 6.73
slope -0.1: plain 1.0e-20   residual 0.12
```

**Practice 2.** Build the 20-layer network for 32 × 32 pictures from the paper: a first convolution with 16 filters, then three stages with 16, 32 and 64 channels and three blocks each. The paper gives 0.27 million parameters. Its shortcuts use zeros and have no weights, so we leave ours out of the count.

```python
def resnet_small(n):
    layers, c = [nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU()], 16
    for i, width in enumerate((16, 32, 64)):
        for j in range(n):
            layers.append(Block(c, width, stride=2 if i > 0 and j == 0 else 1)); c = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))

net = resnet_small(3)
print(tuple(net(torch.zeros(2, 3, 32, 32)).shape))
print(sum(p.numel() for name, p in net.named_parameters() if "short" not in name))
```

Output:

```text
(2, 10)
269722
```

**Practice 3.** The first layers of ResNet-18 were made for 224 × 224 pictures. What do they do to 32 × 32 ones?

```python
def maps(net, size):
    x, out = torch.zeros(1, 3, size, size), []
    for name, m in list(net.named_children())[:-2]:
        x = m(x)
        if name in ("conv1", "maxpool", "layer1", "layer4"):
            out.append((name, x.shape[-1]))
    return out

net = models.resnet18(num_classes=10).eval()
print("before:", maps(net, 32))
net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
net.maxpool = nn.Identity()
print("after: ", maps(net, 32))
```

Output:

```text
before: [('conv1', 16), ('maxpool', 8), ('layer1', 8), ('layer4', 1)]
after:  [('conv1', 32), ('maxpool', 32), ('layer1', 32), ('layer4', 4)]
```

With the original start only a single entry is left for each channel at the end. A smaller first kernel, stride 1 and no pooling keep 4 × 4 entries.

**Practice 4.** Joining in place of adding: how many channels arrive at each layer?

```python
grow, channels = 12, [16]
x = torch.zeros(1, 16, 8, 8)
for _ in range(5):
    new = nn.Conv2d(x.shape[1], grow, 3, padding=1)(x)
    x = torch.cat([x, new], dim=1)
    channels.append(x.shape[1])
print(channels)
```

Output:

```text
[16, 28, 40, 52, 64, 76]
```

## Common mistakes

:::warning Calling degradation overfitting
Overfitting: low training error, high test error. Degradation: the training error itself is higher. Always look at both.
:::

:::warning Forgetting the stride in the shortcut
The 1 × 1 convolution must have the same stride as the block. Otherwise the maps differ in size.
:::

:::warning Saying "skip connections only fix vanishing gradients"
They also make it easy to change nothing, and they make the loss easier to optimise. The original authors measured healthy gradients in their plain networks.
:::

:::warning Comparing designs with different training
A new model with a modern recipe against an old one with an old recipe tells you little. Train both in the same way.
:::

:::warning More depth by habit
If the training error is already low, more layers will not lower the test error by themselves. Data, augmentation and regularisation come first.
:::

## Key points

:::key Degradation
Plain deep networks had a higher training error than shallower ones. It is a problem of optimisation, not of overfitting.
:::

:::key The residual block
y = F(x) + x. The layers learn only the change. If F gives 0, the block changes nothing.
:::

:::key The gradient
The factor is ∂F/∂x + 1 in place of ∂F/∂x, so a direct path reaches the early layers.
:::

:::key Shapes
Where channels or size change, a 1 × 1 convolution with the same stride adapts the shortcut.
:::

:::key Modern networks
The skeleton of stem, stages and global pooling stayed. Depthwise kernels, inverted bottlenecks and, above all, better training raised the results.
:::

## Exam practice

**Short questions**

1. *A plain network with 56 layers has a higher training error than one with 20 layers. Why is this not overfitting?* (2 marks)

   **Model answer:** An overfitted network fits its training data very well, so its training error is low. Here the training error is higher. The deeper network has not even learned the training data as well as the shallow one, so optimisation is the problem.

2. *Write the output and the input gradient of a residual block for single numbers.* (2 marks)

   **Model answer:** y = F(x) + x. The gradient is ∂L/∂x = ∂L/∂y · (∂F/∂x + 1).

3. *A block changes 128 × 28 × 28 to 256 × 14 × 14. Describe the shortcut and count its weights without biases.* (3 marks)

   **Model answer:** A 1 × 1 convolution from 128 to 256 channels with stride 2. It has 128 × 256 = 32,768 weights.

4. *What is the purpose of the two 1 × 1 convolutions in a bottleneck block?* (2 marks)

   **Model answer:** The first reduces the number of channels, so that the 3 × 3 convolution is cheap. The second restores the number, so that the result can be added to the input.

**Long questions**

5. *Explain two reasons why skip connections make deep networks easier to train. Use a calculation with 10 blocks and slope 0.2.* (10 marks)

   **Model answer:** First, a residual block can easily do nothing: if its layers give 0, the output equals the input. A deeper network therefore contains the shallower one, and extra blocks need not do harm. A plain block would have to learn weights that copy its input exactly. Second, the gradient has a direct path. For one block the factor is ∂F/∂x + 1. With 10 plain layers of slope 0.2, the gradient at the start is 0.2¹⁰ ≈ 1.0 × 10⁻⁷, so the early layers hardly learn. With shortcuts it is 1.2¹⁰ ≈ 6.2, which is usable. The example simplifies: real slopes differ from block to block and are matrices, and normalisation also controls the sizes. The original paper argues that its plain networks with batch normalisation did not suffer from vanishing gradients, so the second reason alone does not explain everything.

6. *A paper claims: "Our network reaches 82% on ImageNet, 6 points better than ResNet-50 with 76%. Our new block is therefore superior." Discuss.* (10 marks)

   **Model answer:** The comparison mixes design and training. ResNet-50 reaches 76.1% with an older recipe, but 78.8% with the recipe of the ConvNeXt study and 80.4% with that of Wightman and others. So a large part of the 6 points may come from longer training, augmentation or the optimiser. A fair test trains both networks with the same recipe, the same picture size and no extra data, repeats with several seeds, and reports parameters, MACs and measured speed. It should also change one part at a time, as in the ConvNeXt study, to show what the new block adds. There, all design changes together brought about 3.2 points after the training had been made equal. Even then the claim holds for ImageNet. For other data, such as few medical pictures, it must be tested again.

## Sources

- [S520] He, Zhang, Ren and Sun, ResNet paper, 2015
- [S521] *Dive into Deep Learning*, section 7.4, ResNet
- [S522] He, Zhang, Ren and Sun, identity mappings, 2016
- [S523] Liu and others, ConvNeXt, 2022
- [S524] Wightman, Touvron and Jégou, ResNet strikes back, 2021
- [S525] Rajpurkar and others, CheXNet, 2017
- [S526] Li and others, loss landscapes, 2017
- [S527] Huang and others, DenseNet, 2016
- [S519] torchvision 0.29, source code of the model definitions

The digits are described in [S9]. Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
