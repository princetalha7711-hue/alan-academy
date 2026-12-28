# Topic 2: Pooling and classic designs

## What you will learn

By the end of this topic you can:

- do maximum and average pooling by hand, and choose between pooling and a strided convolution
- say how much a network really tolerates shifted pictures, and test it
- describe LeNet, AlexNet and VGG, and explain why each change was made
- count the parameters, multiplications and stored outputs of any network with a few lines of code
- find out where the cost of a network sits before you try to reduce it

**What you need first:** Topic 1 of this module, activation functions (Module 1, Topic 4), dropout (Module 4, Topic 2) and starting weights (Module 4, Topic 3).

## The idea in plain words

A classifier starts with a large picture and must end with a few scores. On the way it has to throw away detail in a sensible order: first the exact place of each line, later the exact place of each eye or wheel. **Pooling** is the simplest tool for this. It replaces each small patch of a feature map by one number.

**An everyday comparison.** Think of a weather map. Instead of every measurement, it shows the highest temperature in each district. You lose the exact street, but you see at once where it is hot.

**Where the comparison stops being true.** The districts of a real map follow real borders. Pooling windows are fixed squares that know nothing about the picture. If a hot street lies just on the other side of the line, it counts for the neighbour, and the map changes. This small detail causes a real weakness, which we will measure.

The second half of this topic looks at three famous designs. They are more than history. Each one answered the question "where should I spend my parameters and my computing time?", and you will ask it for every network you build.

## Formal definition

:::definition Pooling layer
A **pooling layer** slides a window over each channel separately and replaces the entries in the window by one fixed summary. **Maximum pooling** takes the largest entry, and **average pooling** takes the mean. A pooling layer has no parameters.
:::

:::formula Maximum and average pooling with window k and stride s
**max: Y[i, j] = max of X[s·i + a, s·j + b] over a, b = 0 … k − 1**

**average: Y[i, j] = (1 / k²) · Σₐ Σ_b X[s·i + a, s·j + b]**

- **X**: one channel of the input; **Y**: the same channel of the output
- *k*: window size; *s*: stride, usually equal to *k*
:::

:::definition Global pooling
**Global pooling** uses a window as large as the whole feature map. Each channel becomes one number.
:::

:::definition Multiply-accumulate operation (MAC)
A **MAC** is one multiplication followed by one addition to a running sum. The number of MACs in one forward pass is a common measure of the computing work of a network.
:::

The pooling definitions follow *Dive into Deep Learning*, section 6.5 [S512]. The output size follows the same formula as for convolution [S512].

:::warning MACs and FLOPs
Papers often write "FLOPs", floating point operations. Some count a multiply-add as one operation, and others as two. The ResNet paper gives 19.6 × 10⁹ FLOPs for VGG-19 [S520]. Our own count of multiply-adds gives the same number, so that paper counts one for each pair. Always check the convention before you compare two papers.
:::

## How it works

### Pooling

![A four by four table and two results of two by two pooling. Maximum pooling gives 5, 4, 6 and 7. Average pooling gives 2.75, 1.75, 2.25 and 3.25. The four windows have four different colours.](images/topic-2-pool.svg)

*What to notice: the 5 stays 5 after maximum pooling, but it is watered down to 2.75 by its smaller neighbours in the average.*

By hand, for the top left window: the largest of 1, 3, 5 and 2 is 5, and the mean is 11 / 4 = 2.75.

**What pooling gives you**

1. *Less work later.* Window 2 and stride 2 leave a quarter of the entries.
2. *A larger receptive field.* The stride counts in the formula of Topic 1, just as for a convolution.
3. *Some tolerance to small shifts.* If the largest entry moves by one pixel **inside** its window, the output stays the same.

**Maximum or average?** A feature map says how strongly a pattern is present at each place. The maximum answers "is it here at all?". The average answers "how much of it is here?". The gradient differs too. With the maximum, only the winning entry in each window receives a gradient. With the average, all entries share it equally.

| Way to shrink | Parameters | Keeps | Weak point |
|---|---|---|---|
| Maximum pooling | none | The strongest reaction | One noisy pixel can win the window |
| Average pooling | none | The overall level | Weakens small, sharp signals |
| Convolution with stride 2 | yes | What training finds useful | Costs weights and work |
| Global average pooling | none | One number for each channel | All positions are lost |

**How much shift does a network really tolerate?** You often read that pooling makes a network shift-invariant. Section 6.5 of [S512] is more careful: small windows give only some tolerance, and with strides the behaviour is exact only for shifts by a multiple of all strides multiplied together. Zhang showed that modern networks can change their output a lot after a small shift, because pooling and strides skip positions without smoothing first [S516].

We tested this ourselves. Three small networks were trained on digits in the middle of a 16 × 16 frame, and then tested on digits that were moved to the right.

![Line graph of test accuracy against shift in pixels from 0 to 4. The network without shrinking stays at about 94 per cent. The networks with maximum pooling and with stride 2 start near 90 per cent, fall to about 39 and 14 per cent at a shift of 2, and rise again to about 80 and 72 per cent at a shift of 4.](images/topic-2-shift.svg)

*What to notice: the two shrinking networks have a total stride of 4. They are worst at a shift of 2, half a step, and recover for the most part at 4, a full step. The bars show the spread over three seeds.*

At a shift of 4 the digits touch the edge of the frame, so the recovery is not complete. This is a small and strict test: the training data never contained a moved digit. With shifted copies in the training data (Module 4, Topic 5) the fall would be smaller. The point stands: do not assume tolerance, measure it.

### From LeNet to VGG

![Three rows of blocks for LeNet, AlexNet and VGG-16. Blue blocks are convolutions, orange blocks are pooling layers and grey blocks are dense layers. The blocks get shorter from left to right while the numbers of channels grow. LeNet has 2 convolutions, AlexNet 5 and VGG-16 has 13.](images/topic-2-nets.svg)

*What to notice: all three follow one pattern. Rows and columns shrink, channels grow, and dense layers come last. The layer sizes are those of our LeNet version and of the AlexNet and VGG-16 in torchvision [S519].*

**LeNet (1990s).** Built by Yann LeCun and colleagues at AT&T Bell Labs to read handwritten digits. Two rounds of 5 × 5 convolution and pooling, then three dense layers [S513]. In the version we use here, a 28 × 28 picture becomes 6 maps, then 16 maps of 5 × 5, then 400 numbers for the dense part. The original used average pooling with trainable factors and a form of tanh. Our version uses plain average pooling and the sigmoid, as the textbook does [S513].

**AlexNet (2012).** The same pattern, but much larger: five convolutions and three dense layers, trained on **1.2 million** pictures in **1,000** classes. It used ReLU in place of the sigmoid, maximum pooling, dropout in the dense part, and data augmentation [S514]. An ensemble of these networks brought the top-5 error on ImageNet from **26.2%** down to **15.3%** [S3][S514]. (An answer counts as right in the *top-5* measure if the true class is among the five highest scores.) The textbook names three causes: a large labelled dataset, graphics cards, and better training methods [S514].

**VGG (2014).** Simonyan and Zisserman asked one clear question: what does depth alone do? They kept everything else simple. All convolutions are 3 × 3 with padding 1, all pooling is 2 × 2 with stride 2, and the number of channels doubles after most pooling steps, from 64 up to 512. Then they compared networks with 11 to 19 weight layers [S515].

Why only 3 × 3? Three such layers see a 7 × 7 area, just like one 7 × 7 layer. Count the weights for *C* channels in and out, without biases:

:::formula Three small layers against one large one
**three 3 × 3 layers: 3 · (3² · C²) = 27 · C²**

**one 7 × 7 layer: 7² · C² = 49 · C²**

- *C*: number of input and output channels of each layer
:::

The large layer needs **81%** more weights. The stack also has three activations in place of one, so it can bend its function more often. This argument comes from section 2.3 of the paper [S515].

**What did depth bring?** With the same training setting, the top-5 error on the validation pictures fell from **10.4%** with 11 layers to **8.8%** with 16 layers. With 19 layers it was **9.0%**, no better [S515]. Depth helped, and then the gain stopped. The authors also report that bad starting weights could stop the training of the deep versions. At first they trained the small network and used its layers to start the larger ones. Topic 3 takes up this problem.

### Counting cost

"How large is it?" has at least three answers:

- **Parameters** decide the size of the file and the memory for the weights.
- **MACs** are a rough guide to the computing time.
- **Stored outputs** (all entries of all feature maps) must be kept during training for the backward pass. They often decide how large a batch can be.

For a convolution, MACs = weights × output positions. For a dense layer, MACs = weights, because each weight is used once. So the two kinds of layer cost you in different places.

![Three bar charts over the 16 weight layers of VGG-16. Parameters: one very tall bar of 103 million at the first dense layer, small bars elsewhere. Multiplications: tall bars for the convolutions and almost nothing for the dense layers. Stored outputs: highest at the first two convolutions, then falling.](images/topic-2-cost.svg)

*What to notice: the three charts have their peaks in three different places. The first dense layer holds 74% of all parameters, but does less than 1% of the work.*

**A worked example by hand: the first dense layer of VGG-16.** Its input is 512 maps of 7 × 7, so 512 × 49 = 25,088 numbers. It has 4,096 outputs. Weights: 25,088 × 4,096 = 102,760,448. With 4,096 biases: **102,764,544**. If you replace the three dense layers by global average pooling and one dense layer from 512 to 1,000, that part needs only 512 × 1,000 + 1,000 = **513,000** parameters. Later networks such as ResNet use this kind of ending [S521].

**The limit of counting.** MACs are not time. Ma and others call them an indirect measure: real speed also depends on how often memory must be read and on the device, so they advise measuring speed on the device where the network will run [S517]. Use MACs to compare similar designs, and a stopwatch to decide.

## Examples

:::example 1. Simple: pooling by hand
The window holds 0, 6, 2 and 1. Maximum: 6. Average: 9 / 4 = 2.25. If the 6 moves to another place in the same window, both results stay the same. If it moves into the next window, both outputs change.
:::

:::example 2. In between: the shapes of LeNet
Input 1 × 28 × 28. Convolution 5 × 5 with padding 2: 6 × 28 × 28. Pooling: 6 × 14 × 14. Convolution 5 × 5 without padding: 16 × 10 × 10. Pooling: 16 × 5 × 5. Flattened: 400 numbers. Dense layers: 120, 84 and 10.
:::

:::example 3. In between: the receptive field of VGG-16 before its dense layers
In each block, every 3 × 3 layer adds 2 × step and the pooling adds 1 × step. The step doubles after each block: 1, 2, 4, 8, 16. Blocks 1 and 2 have two convolutions: (4 + 1) × 1 + (4 + 1) × 2 = 15. Blocks 3 to 5 have three: (6 + 1) × (4 + 8 + 16) = 196. So r = 1 + 15 + 196 = **212** pixels, the number also given in [S505]. The input is 224 × 224, so one entry can see almost the whole picture.
:::

:::example 4. Realistic: choosing what to cut
A VGG-style network must fit into a phone app of 100 MB. VGG-16 has 138 million parameters. With 4 bytes each, that is about 553 MB. Cutting convolution filters helps little, since the dense part holds 89% of the parameters. Global average pooling removes most of that at once: 14.7 million parameters are left in the convolutions, plus 0.5 million, about 61 MB. But the time per picture hardly changes, because the convolutions do 99% of the work. The network must be trained again, and its accuracy checked.
:::

## Real-world use

:::realworld Finance: reading cheques
Versions of LeNet were used to read handwritten amounts on bank cheques and in cash machines [S513]. So this design did practical work in banks long before AlexNet.
:::

:::realworld Research: one contest, clear comparisons
AlexNet and VGG became known through the same yearly ImageNet contest, with fixed data and fixed measures. In 2014 the VGG team came second in classification with **7.3%** top-5 error and first in localisation [S515]. Fixed rules made it possible to see which design ideas really helped.
:::

:::realworld Tech: speed is measured, not counted
The authors of ShuffleNet V2 tested designs directly on the devices they were meant for. Their advice for efficient networks comes from these timings, not only from counted operations [S517].
:::

## Code

The code ran with PyTorch 2.16 and torchvision 0.29 on a CPU.

### Pooling layers

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

X = torch.tensor([[1., 3, 2, 0], [5, 2, 1, 4], [0, 6, 3, 1], [2, 1, 7, 2]])[None, None]
print("max:", nn.MaxPool2d(2)(X)[0, 0].tolist())
print("average:", nn.AvgPool2d(2)(X)[0, 0].tolist())
print("max, stride 1:", nn.MaxPool2d(2, stride=1)(X)[0, 0].tolist())
print("global average:", nn.AdaptiveAvgPool2d(1)(X).item())
print("parameters:", len(list(nn.MaxPool2d(2).parameters())))
```

Output:

```text
max: [[5.0, 4.0], [6.0, 7.0]]
average: [[2.75, 1.75], [2.25, 3.25]]
max, stride 1: [[5.0, 3.0, 4.0], [6.0, 6.0, 4.0], [6.0, 7.0, 7.0]]
global average: 2.5
parameters: 0
```

**The settings** [S518]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `kernel_size` | Size of the window | must be given | Larger: more detail is lost |
| `stride` | Steps between windows | equal to `kernel_size` | 1: windows overlap, and the size hardly shrinks |
| `padding` | Entries added on each side, at most half the window | 0 | Maximum pooling adds minus infinity, average pooling adds zeros |
| `ceil_mode` | Round the output size up | `False` | `True` keeps a last, incomplete window |
| `count_include_pad` (average only) | Do added zeros count in the mean? | `True` | `False` divides by the real entries only |
| `output_size` (`AdaptiveAvgPool2d`) | The size you want to get | must be given | 1 gives global average pooling for any input size |

:::warning The default stride is not 1
For a convolution, `stride` is 1 unless you say otherwise. For pooling, it is the window size.
:::

Two settings that change results at the border:

```python
ones = torch.ones(1, 1, 5, 5)
print("floor:", tuple(nn.MaxPool2d(2)(ones).shape), " ceil:", tuple(nn.MaxPool2d(2, ceil_mode=True)(ones).shape))
print("zeros counted:    ", nn.AvgPool2d(3, 2, padding=1)(ones)[0, 0, 0].numpy().round(2))
print("zeros not counted:", nn.AvgPool2d(3, 2, padding=1, count_include_pad=False)(ones)[0, 0, 0].numpy().round(2))
```

Output:

```text
floor: (1, 1, 2, 2)  ceil: (1, 1, 3, 3)
zeros counted:     [0.44 0.67 0.44]
zeros not counted: [1. 1. 1.]
```

The input is 1 everywhere, so a fair average is 1 everywhere. With counted zeros, the border comes out too low.

### LeNet, layer by layer

```python
def lenet(act=nn.Sigmoid, pool=nn.AvgPool2d):
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), act(), pool(2),
        nn.Conv2d(6, 16, 5), act(), pool(2),
        nn.Flatten(), nn.Linear(400, 120), act(), nn.Linear(120, 84), act(), nn.Linear(84, 10))

x = torch.zeros(1, 1, 28, 28)
for layer in lenet():
    x = layer(x)
    n = sum(p.numel() for p in layer.parameters())
    print(f"{type(layer).__name__:10s} {str(tuple(x.shape)):16s} {n if n else ''}")
print("total:", sum(p.numel() for p in lenet().parameters()))
```

Output:

```text
Conv2d     (1, 6, 28, 28)   156
Sigmoid    (1, 6, 28, 28)   
AvgPool2d  (1, 6, 14, 14)   
Conv2d     (1, 16, 10, 10)  2416
Sigmoid    (1, 16, 10, 10)  
AvgPool2d  (1, 16, 5, 5)    
Flatten    (1, 400)         
Linear     (1, 120)         48120
Sigmoid    (1, 120)         
Linear     (1, 84)          10164
Sigmoid    (1, 84)          
Linear     (1, 10)          850
total: 61706
```

Even in this small network, the first dense layer holds more parameters (48,120) than all other layers together.

### What changed in 2012: activation and pooling

We train the same layout twice for the same number of steps, once with the older choices and once with the newer ones. The digits are enlarged from 8 × 8 to 28 × 28.

```python
from sklearn.datasets import load_digits

d = load_digits()
small = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16
data = F.interpolate(small, size=28, mode="bilinear")
label = torch.tensor(d.target)
Xtr, ytr, Xte, yte = data[:1200], label[:1200], data[1200:], label[1200:]

def fit(net, report, lr=3e-3):
    opt, acc = torch.optim.Adam(net.parameters(), lr=lr), []
    for epoch in range(1, max(report) + 1):
        for b in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad(); loss = F.cross_entropy(net(Xtr[b]), ytr[b]); loss.backward(); opt.step()
        if epoch in report:
            with torch.no_grad():
                acc.append((net(Xte).argmax(1) == yte).float().mean().item())
    return acc

for name, act, pool in [("sigmoid, average", nn.Sigmoid, nn.AvgPool2d), ("ReLU, average", nn.ReLU, nn.AvgPool2d),
                        ("sigmoid, max", nn.Sigmoid, nn.MaxPool2d), ("ReLU, max", nn.ReLU, nn.MaxPool2d)]:
    torch.manual_seed(0)
    a, b = fit(lenet(act, pool), report=(3, 8))
    print(f"{name:17s} after 3 epochs {a:6.1%}   after 8 epochs {b:6.1%}")
```

Output:

```text
sigmoid, average  after 3 epochs   9.9%   after 8 epochs  72.7%
ReLU, average     after 3 epochs  86.3%   after 8 epochs  90.1%
sigmoid, max      after 3 epochs   9.9%   after 8 epochs  73.2%
ReLU, max         after 3 epochs  88.1%   after 8 epochs  92.1%
```

Changing one thing at a time shows which change matters. Here the activation decides the speed of learning. The kind of pooling matters much less. This is one small dataset and one seed, so read it as an illustration, not as a ranking.

### Counting the cost of any network

A **hook** is a function that PyTorch calls whenever a layer has finished. We use hooks to note the numbers of every layer. The device `"meta"` holds shapes but no values, so even a large network is counted at once without computing anything.

```python
import torchvision.models as models

def cost(make, size, channels=3):
    with torch.device("meta"):
        net = make()
        x = torch.zeros(1, channels, size, size)
    rows = []
    def note(layer, inputs, out):
        w = layer.weight.numel()
        places = out.shape[2] * out.shape[3] if isinstance(layer, nn.Conv2d) else 1
        rows.append((isinstance(layer, nn.Linear), sum(p.numel() for p in layer.parameters()), w * places, out.numel()))
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            m.register_forward_hook(note)
    net.eval()(x)
    return rows

print("network    params (M)  MACs (M)  outputs (M)  dense: params  MACs")
for name, make, size, ch in [("LeNet", lenet, 28, 1), ("AlexNet", models.alexnet, 224, 3), ("VGG-16", models.vgg16, 224, 3)]:
    r = cost(make, size, ch)
    p, m, o = (sum(row[i] for row in r) for i in (1, 2, 3))
    dp, dm = (sum(row[i] for row in r if row[0]) for i in (1, 2))
    print(f"{name:9s} {p/1e6:10.2f} {m/1e6:10.1f} {o/1e6:10.2f} {dp/p:14.0%} {dm/m:7.1%}")
```

Output:

```text
network    params (M)  MACs (M)  outputs (M)  dense: params  MACs
LeNet           0.06        0.4       0.01            96%   14.1%
AlexNet        61.10      714.2       0.49            96%    8.2%
VGG-16        138.36    15470.3      13.56            89%    0.8%
```

This version counts convolutions and dense layers, which hold nearly all the cost here. In all three networks the dense layers hold most of the parameters but do little of the work. The numbers belong to the versions in torchvision, whose AlexNet differs a little from the one in the 2012 paper [S519].

### Three small kernels against one large one

```python
C = 64
stack = nn.Sequential(*[m for _ in range(3) for m in (nn.Conv2d(C, C, 3, padding=1, bias=False), nn.ReLU())])
large = nn.Sequential(nn.Conv2d(C, C, 7, padding=3, bias=False), nn.ReLU())
n = lambda net: sum(p.numel() for p in net.parameters())
print(n(stack), n(large), f"the large one needs {n(large) / n(stack) - 1:.0%} more")
```

Output:

```text
110592 200704 the large one needs 81% more
```

### One ending for every picture size

```python
torch.manual_seed(0)
body = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                     nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
flat = nn.Sequential(body, nn.Flatten(), nn.Linear(64 * 7 * 7, 10))
glob = nn.Sequential(body, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
print("ending parameters:", n(flat[2]), "and", n(glob[3]))
print("28 x 28:", tuple(flat(data[:1]).shape), tuple(glob(data[:1]).shape))
print("40 x 40:", tuple(glob(torch.zeros(1, 1, 40, 40)).shape))
```

Output:

```text
ending parameters: 31370 and 650
28 x 28: (1, 10) (1, 10)
40 x 40: (1, 10)
```

With global average pooling the ending needs 48 times fewer parameters, and it accepts pictures of other sizes. The price: the dense layer no longer knows where a pattern was found.

### Common errors and how to fix them

```python
flat(torch.zeros(1, 1, 40, 40))  # error
```

Output:

```text
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (1x6400 and 3136x10)
```

After flattening there are 64 × 10 × 10 = 6,400 numbers, but the dense layer expects 3,136. Resize the picture, or use global average pooling.

```python
nn.MaxPool2d(2)(torch.zeros(1, 8, 1, 1))  # error
```

Output:

```text
RuntimeError: Given input size: (8x1x1). Calculated output size: (8x0x0). Output size is too small
```

The map has only one pixel left, so there is nothing to shrink. You have too many pooling steps for this picture size. Each step halves the size, so a 28 × 28 picture allows four at most.

```python
nn.MaxPool2d(2, padding=2)(torch.zeros(1, 1, 8, 8))  # error
```

Output:

```text
RuntimeError: pad should be at most half of effective kernel size, but got pad=2, kernel_size=2 and dilation=1
```

The padding may be at most half the window. Otherwise, a window could lie completely outside the picture.

### Practice examples

**Practice 1.** Which entries receive a gradient?

```python
for pool in (nn.MaxPool2d(2), nn.AvgPool2d(2)):
    x = X.clone().requires_grad_()
    pool(x).sum().backward()
    print(type(pool).__name__, x.grad[0, 0].tolist())
```

Output:

```text
MaxPool2d [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
AvgPool2d [[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]]
```

**Practice 2.** Average pooling is a depthwise convolution with fixed weights.

```python
x = torch.randn(1, 5, 8, 8)
k = torch.full((5, 1, 2, 2), 1 / 4)
print(torch.allclose(nn.AvgPool2d(2)(x), F.conv2d(x, k, stride=2, groups=5), atol=1e-6))
```

Output:

```text
True
```

**Practice 3.** Check the receptive field of VGG-16 (13 convolutions, 5 pooling layers).

```python
def field(layers):
    r, step = 1, 1
    for k, s in layers:
        r += (k - 1) * step
        step *= s
    return r

with torch.device("meta"):
    vgg_net = models.vgg16()
vgg = [(m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0],
        m.stride if isinstance(m.stride, int) else m.stride[0])
       for m in vgg_net.features if hasattr(m, "kernel_size")]
print(len(vgg), "layers, field", field(vgg))
```

Output:

```text
18 layers, field 212
```

**Practice 4.** How does the work grow with the size of the picture?

```python
for size in (112, 224, 448):
    r = cost(models.vgg16, size)
    conv = sum(m for dense, _, m, _ in r if not dense)
    print(size, f"convolutions {conv / 1e9:.2f} billion MACs")
```

Output:

```text
112 convolutions 3.84 billion MACs
224 convolutions 15.35 billion MACs
448 convolutions 61.39 billion MACs
```

Twice the side length means four times the work. This is why the input size is one of the first settings to look at when a network is too slow.

## Common mistakes

:::warning "Pooling makes the network shift-invariant"
It gives some tolerance to small shifts inside a window. A total stride of 4 can still turn a shift of 2 pixels into a different answer. Test with moved pictures.
:::

:::warning Pooling too early or too often
Small objects can vanish. After a total stride of 32, an object of 20 pixels is smaller than one entry of the map.
:::

:::warning Cutting cost in the wrong place
Dense layers hold the parameters, and convolutions do the work. Fewer dense weights give a smaller file, not a much faster network. Count first.
:::

:::warning Treating few MACs as proof of speed
Memory access and the device matter as well. Measure the time where the network will run.
:::

:::warning Copying VGG today because it is simple
Its idea of small kernels lived on, but its three dense layers cost 124 million parameters. Topic 3 shows designs that need far less.
:::

## Key points

:::key Pooling
A fixed summary of each window in each channel, with no parameters. The default stride equals the window size.
:::

:::key The classic pattern
Rows and columns shrink, channels grow. LeNet showed it, AlexNet made it large and fast to train, VGG made it deep and regular.
:::

:::key Why small kernels
Three 3 × 3 layers see as much as one 7 × 7 layer, with 27C² in place of 49C² weights and three activations in place of one.
:::

:::key Three kinds of cost
Parameters (file size), MACs (work) and stored outputs (training memory) usually peak in different layers.
:::

:::key Global average pooling
One number for each channel. It removes most dense parameters and accepts any picture size.
:::

## Exam practice

**Short questions**

1. *Apply 2 × 2 maximum and average pooling with stride 2 to [[4, 0], [1, 3]].* (2 marks)

   **Model answer:** There is one window. The maximum is 4. The average is (4 + 0 + 1 + 3) / 4 = 2.

2. *Name three changes from LeNet to AlexNet.* (3 marks)

   **Model answer:** ReLU in place of sigmoid or tanh, maximum pooling in place of average pooling, and dropout in the dense layers. (Also right: more layers and channels, data augmentation, training on graphics cards.)

3. *Two 3 × 3 layers replace one 5 × 5 layer with C channels in and out. Compare the weights without biases.* (3 marks)

   **Model answer:** Two small layers: 2 × 9 × C² = 18C². One large layer: 25C². The small ones need 28% fewer weights, see the same 5 × 5 area, and have two activations in place of one.

4. *Why does a network with total stride 4 react worst to a shift of 2 pixels?* (2 marks)

   **Model answer:** A shift by 4 pixels moves every map by one whole step, so away from the borders the same values appear at the next place. A shift of 2 is half a step. The windows then read other groups of pixels, and the values change most.

**Long questions**

5. *A network takes a 32 × 32 colour picture. It has a 3 × 3 convolution with 16 filters and padding 1, 2 × 2 pooling, a 3 × 3 convolution with 32 filters and padding 1, 2 × 2 pooling, and a dense layer with 10 outputs. Give shapes, parameters and MACs, and say where to save parameters and where to save work.* (10 marks)

   **Model answer:** First convolution: output 16 × 32 × 32. Weights 16 × 3 × 9 = 432, with biases 448. MACs 432 × 1,024 = 442,368. Pooling: 16 × 16 × 16. Second convolution: output 32 × 16 × 16. Weights 32 × 16 × 9 = 4,608, with biases 4,640. MACs 4,608 × 256 = 1,179,648. Pooling: 32 × 8 × 8 = 2,048 numbers. Dense: 20,480 weights, with biases 20,490. MACs 20,480. In total 25,578 parameters and 1,642,496 MACs. The dense layer holds 80% of the parameters. Global average pooling would reduce it to 32 × 10 + 10 = 330. The second convolution does 72% of the work. To save time, use fewer filters there, a depthwise separable layer, or a smaller picture.

6. *"VGG proved that deeper networks are always better." Discuss this statement.* (8 marks)

   **Model answer:** VGG was a careful comparison: only 3 × 3 kernels, the same overall layout, and 11 to 19 layers. It showed that depth can help: the top-5 error fell from 10.4% with 11 layers to 8.8% with 16 layers. But with 19 layers and the same setting it was 9.0%, so the gain had stopped. The deeper networks were also hard to start, and the authors first used layers of a trained smaller network. More depth also means more work. So VGG supports the claim "more depth helped up to about 16 layers, on this dataset, with this kind of network and training". It does not support "always". Whether the stop came from the data, the training or the design cannot be decided from these numbers alone. The study of residual networks looked at exactly this question.

## Sources

- [S512] *Dive into Deep Learning*, section 6.5, pooling
- [S513] *Dive into Deep Learning*, section 6.6, LeNet
- [S514] *Dive into Deep Learning*, section 7.1, AlexNet
- [S3] Krizhevsky, Sutskever and Hinton, ImageNet paper, 2012
- [S515] Simonyan and Zisserman, VGG paper, 2015
- [S516] Zhang, shift-invariance of convolutional networks, 2019
- [S517] Ma and others, ShuffleNet V2, 2018
- [S518] PyTorch 2.16, documentation texts of the pooling layers
- [S519] torchvision 0.29, source code of the model definitions
- [S505] Araujo, Norris and Sim, computing receptive fields, 2019
- [S520] He, Zhang, Ren and Sun, ResNet paper, 2015
- [S521] *Dive into Deep Learning*, section 7.4, ResNet

The digits are described in [S9]. Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
