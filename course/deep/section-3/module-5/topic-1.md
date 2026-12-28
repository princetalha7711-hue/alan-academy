# Topic 1: Convolution

## What you will learn

By the end of this topic you can:

- slide a filter over a picture by hand and in code, and say what the answer means
- predict the output size for any kernel, padding, stride and dilation
- read the four sizes of a convolution weight and count its parameters
- work out how much of the picture one output value depends on
- say what "a shifted input gives a shifted output" promises, and what it does not

**What you need first:** the dot product and shapes (Module 1, Topic 2), the forward pass (Module 1, Topic 5), and training with PyTorch (Module 3).

## The idea in plain words

A dense layer gives every pixel its own weight. For a colour picture with 224 rows and 224 columns, one single neuron already needs 224 × 224 × 3 = **150,528** weights. Worse, what the layer learns about an ear in the top left corner tells it nothing about an ear in the bottom right.

A convolutional layer uses two facts about pictures. First, pixels that lie close together belong together, so a neuron can start by looking at a small patch. Second, a useful pattern can appear anywhere, so the same small set of weights can be used at every place.

**An everyday comparison.** Think of a small cardboard stencil with a pattern cut into it. You slide it over a large sheet, stop at each place, and write down how well the sheet matches the stencil. The result is a map of matches: high where the pattern is present, low where it is not.

**Where the comparison stops being true.** You choose the pattern of a stencil. A network learns its patterns by gradient descent. Also, its later layers do not look at the picture. They look at the maps made by the layers before them.

## Formal definition

:::definition Two-dimensional convolution (as used in deep learning)
The **convolution** of an input **X** with a **kernel** **K** is a table **Y**. Each entry of **Y** is the sum of the products of the kernel entries and the input entries that lie under the kernel at one position.
:::

:::formula One entry of the output
**Y[i, j] = Σₐ Σ_b K[a, b] · X[i + a, j + b] + bias**

- **X**: the input table
- **K**: the kernel, with k rows and k columns; *a* and *b* run from 0 to k − 1
- *i*, *j*: the row and column of the output
- bias: one number added at every position
:::

:::definition Kernel and feature map
A **kernel** (or **filter**) is the small table of weights that slides over the input. The table that comes out is called a **feature map**.
:::

:::definition Receptive field
The **receptive field** of an output value is the region of the input whose values can influence it in the forward pass.
:::

These definitions follow *Dive into Deep Learning*, sections 6.2.1 and 6.2.4 [S501].

In strict mathematics, convolution first flips the kernel, and the operation above is called **cross-correlation**. Deep learning libraries do not flip. For a learned kernel it makes no difference: training would simply find the flipped numbers [S501]. It matters only if you copy a kernel from a signal processing book.

## How it works

### Sliding a filter

Take a 4 × 4 input and a 3 × 3 kernel. The kernel fits in 2 × 2 different places, so the output has four entries.

![A four by four input table, a three by three kernel with a column of 1, a column of 0 and a column of minus 1, and the two by two result. The top left three by three patch of the input is coloured. Its left column adds up to 4, its right column to 5, and the matching output entry is minus 1.](images/topic-1-slide.svg)

*What to notice: nine products make just one number of the output. Then the window moves one step, with the same nine weights.*

All four entries by hand. This kernel adds the left column of the patch and subtracts the right column:

| Position | Left column | Right column | Output |
|---|---|---|---|
| top left | 1 + 3 + 0 = 4 | 0 + 2 + 3 = 5 | −1 |
| top right | 2 + 1 + 1 = 4 | 1 + 0 + 1 = 2 | 2 |
| bottom left | 3 + 0 + 2 = 5 | 2 + 3 + 1 = 6 | −1 |
| bottom right | 1 + 1 + 0 = 2 | 0 + 1 + 2 = 3 | −1 |

What does this kernel look for? Where left and right are equally bright, the answer is close to 0. Where the left is much brighter than the right, it is large and positive. So it reacts to **vertical edges**. Turned by a quarter, it reacts to horizontal ones.

![A grey photograph of a tall Chinese building with several roofs, beside two filter results. The vertical-edge filter reacts strongly to pillars, window frames and roof tiles. The horizontal-edge filter reacts strongly to the long lines of the roofs and floors.](images/topic-1-edges.svg)

*What to notice: the same photo gives two different maps, because each filter answers a different question. Dark means a strong reaction. Photo: danielbuechele, CC BY 2.0 [S511]; cropped, turned grey and filtered.*

Two savings follow. **Sparse connections:** each output depends on only k × k inputs. **Weight sharing:** all positions use the same weights.

:::definition Translation equivariance
An operation is **translation equivariant** if shifting its input by some steps shifts its output by the same steps and changes nothing else.
:::

Convolution with stride 1 has this property away from the borders. It follows from the formula: position (*i*, *j*) plays no part in it except to say where to read. Equivariant does not mean **invariant**. Invariant would mean that the output does not change at all.

### Padding and stride

Without help, every layer eats the border: a 5 × 5 kernel takes 4 rows and 4 columns away. Also, a corner pixel is read by only one window, while a pixel in the middle is read by k × k windows.

**Padding** adds rows and columns around the input, usually filled with zeros. **Stride** is the number of steps the window moves each time. **Dilation** leaves gaps between the kernel entries, so a small kernel covers a larger area.

:::formula Output size along one axis
**o = ⌊(n + 2p − d(k − 1) − 1) / s⌋ + 1**

- *n*: input size; *k*: kernel size
- *p*: padding on **each** side; *s*: stride; *d*: dilation (1 means no gaps)
- ⌊ ⌋: round down to a whole number
- With *d* = 1 it becomes ⌊(n + 2p − k) / s⌋ + 1
:::

The formula is given in [S502] and in the PyTorch documentation [S510]. A longer guide with many drawings is [S504].

![Three rows of boxes showing a kernel of size 3 on an input of size 7. With no padding and stride 1 it gives 5 outputs. With padding 1 and stride 1 it gives 7 outputs. With padding 1 and stride 2 it gives 4 outputs.](images/topic-1-padstride.svg)

*What to notice: padding 1 keeps the size, and stride 2 roughly halves it.*

**Same size out.** With stride 1, choose p = (k − 1) / 2. This is a whole number only if *k* is odd, which is one reason why kernels usually have size 1, 3, 5 or 7 [S502].

**A trade-off.** Zeros at the border are not real data, so border outputs partly describe an artificial frame. Without padding there is no such effect, but the maps shrink and border pixels count less. There is no free choice.

### Channels

A colour picture has three channels, and a hidden layer may have hundreds. A filter always reaches through **all** input channels. It has one k × k slice for each of them, and the results are added into one map. To get several maps, use several filters [S503].

:::formula Weights and work of a convolutional layer
**parameters = c_out · c_in · k · k + c_out**

**multiplications = h_out · w_out · c_out · c_in · k · k**

- c_in, c_out: number of input and output channels
- k: kernel size; the last c_out in the first line counts the biases
- h_out, w_out: rows and columns of the output map
:::

Both formulas are in section 6.4 of [S503]. Notice what is missing from the first one: the size of the picture. The same layer works on a small icon and on a large photo. But the *work* does grow with the picture. So few parameters does not mean little computing.

**The 1 × 1 convolution.** A kernel of size 1 sees no neighbours. At each pixel it mixes the channels, like a small dense layer used again at every place. It is a cheap way to change the number of channels [S503].

**Depthwise separable convolution.** A normal convolution looks at neighbours and mixes channels in one step. You can split this: first one k × k filter for each channel alone (**depthwise**), then a 1 × 1 convolution to mix (**pointwise**). MobileNets, a family of networks for phones, are built from this pair [S507]. From the cost formula, the work of the pair divided by the work of the normal layer is 1/c_out + 1/k². For k = 3 and 128 output channels that is about **0.12**, so roughly 8 times less.

What is the price? The pair can express fewer functions than the full layer: every output channel must build on the same spatial results. Whether this costs accuracy has to be measured.

### Receptive field

One 3 × 3 layer sees 3 pixels in each direction. A second one sees 3 entries of the first map, and each of those sees 3 pixels. Together they cover 5.

:::formula Size of the receptive field
**r = 1 + Σₗ (kₗ − 1) · (s₁ · s₂ · … · sₗ₋₁)**

- *r*: receptive field along one axis, in input pixels
- kₗ, sₗ: kernel size and stride of layer *l*
- the product takes the strides of all layers **before** layer *l*; for the first layer it is 1
:::

This closed form is derived in [S505]. With dilation, use d(k − 1) in place of k − 1.

**By hand:** three layers with k = 3 and strides 1, 2, 1. Layer 1 adds 2 × 1 = 2. Layer 2 adds 2 × 1 = 2, because its own stride does not count yet. Layer 3 adds 2 × 2 = 4. So r = 1 + 2 + 2 + 4 = **9**.

Strides multiply, so they make the field grow much faster than extra layers do.

![Left: a line graph of receptive field against number of 3 by 3 layers. With stride 1 it grows in a straight line to 17 after 8 layers. With stride 2 in every second layer it reaches 61. Right: a heat map of the influence of input pixels on one central output after 8 random layers. The centre is dark and the influence fades to almost nothing near the edge of the 17 by 17 square.](images/topic-1-receptive.svg)

*What to notice: on the right, the full square can influence the output, but in this measurement the middle 9 × 9 pixels carry about 73% of the influence.*

The right picture shows an important limit. The formula tells you which pixels **can** matter, not how much they do. Luo and others found that the **effective** receptive field has a Gaussian (bell) shape and covers only a fraction of the theoretical one [S506]. So "my receptive field is as large as the object" is necessary, but it is no guarantee that the network uses the whole object.

## Examples

:::example 1. Simple: sizes by hand
A 28 × 28 picture meets a 5 × 5 kernel, with no padding and stride 1. The output has 28 − 5 + 1 = 24 rows and 24 columns. With padding 2 it has 28 + 4 − 5 + 1 = 28, the same as before.
:::

:::example 2. In between: counting weights
A layer takes 3 channels to 64 with a 7 × 7 kernel. Weights: 64 × 3 × 7 × 7 = 9,408. Biases: 64. Total: **9,472**. A dense layer from a 224 × 224 colour picture to only 64 neurons would need 150,528 × 64 + 64 = 9,633,856, about a thousand times more.
:::

:::example 3. In between: when rounding down loses pixels
A size of 8 with k = 3, s = 2 and p = 0 gives ⌊5 / 2⌋ + 1 = 3. The windows cover columns 0 to 2, 2 to 4 and 4 to 6. Column 7 is never read. No error tells you. With p = 1 the windows start one step earlier, and the output has 4 entries.
:::

:::example 4. Realistic: is the field large enough?
You look for cracks about 40 pixels long. Your network has five 3 × 3 layers with stride 1, so r = 1 + 5 × 2 = 11. No output can see a whole crack. If layers 1, 3 and 5 get stride 2, then r = 1 + 2 + 4 + 4 + 8 + 8 = 27, which is still too small. One more layer adds 2 × 8 = 16 and gives 43. Because the effective field is smaller, you would plan for clearly more than 43.
:::

## Real-world use

:::realworld Medicine: photographs of skin
A study in *Nature* (2017) trained a convolutional network on **129,450** clinical pictures covering **2,032** diseases. On two tasks with biopsy-proven pictures it did about as well as the dermatologists it was compared with, at least **21** of them [S508]. This was a test on pictures, not a trial with patients in a clinic.
:::

:::realworld Tech: vision on a phone
MobileNets use depthwise separable convolutions, together with two settings that trade speed against accuracy, so that builders can fit the model to their device [S507].
:::

:::realworld Research and economics: maps of poverty
Reliable data on poverty is scarce in many countries. Researchers trained a fully convolutional network to predict how bright a place is at night from its daytime satellite picture. The features it learned on the way, such as roads, buildings and farmland, were then useful for estimating poverty [S509].
:::

## Code

The code ran with PyTorch 2.16 on a CPU.

### Sliding a filter in code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

X = torch.tensor([[1., 2, 0, 1], [3, 1, 2, 0], [0, 1, 3, 1], [2, 0, 1, 2]])
K = torch.tensor([[1., 0, -1]] * 3)

def slide(X, K):
    k = K.shape[0]
    n = X.shape[0] - k + 1
    Y = torch.zeros(n, n)
    for i in range(n):
        for j in range(n):
            Y[i, j] = (X[i:i + k, j:j + k] * K).sum()
    return Y

print(slide(X, K))
print(F.conv2d(X[None, None], K[None, None])[0, 0])
```

Output:

```text
tensor([[-1.,  2.],
        [-1., -1.]])
tensor([[-1.,  2.],
        [-1., -1.]])
```

- `slide` is the formula written as two loops. Its numbers match our table.
- `F.conv2d` wants four axes: (batch, channels, rows, columns). `X[None, None]` adds the first two with size 1.
- The kernel needs four axes as well: (output channels, input channels, rows, columns).

### The layer nn.Conv2d and its settings

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `in_channels` | Channels that come in | must be given | Must equal axis 1 of the input |
| `out_channels` | Number of filters | must be given | More maps, more weights, more work |
| `kernel_size` | Size of the window | must be given | Larger: wider view, k² times the weights |
| `stride` | Steps between windows | 1 | 2 gives about half the rows and columns |
| `padding` | Entries added on each side, or `"same"` or `"valid"` | 0 | `"same"` keeps the size, but only with stride 1 |
| `dilation` | Distance between kernel entries | 1 | Larger: wider view with the same weights |
| `groups` | Splits the channels into separate groups | 1 | Equal to `in_channels`: depthwise |
| `bias` | Adds one learned number per output channel | `True` | Often `False` before batch normalisation, which has its own shift |
| `padding_mode` | What the padding holds | `"zeros"` | `"reflect"`, `"replicate"` or `"circular"` use real pixels |

Meanings and defaults are from the documentation text in the installed package [S510]. Now change one setting at a time:

```python
x = torch.randn(1, 3, 32, 32)
for name, kw in [("plain", {}), ("padding=1", dict(padding=1)),
                 ("stride=2, padding=1", dict(stride=2, padding=1)),
                 ("dilation=2", dict(dilation=2)), ("bias=False", dict(bias=False))]:
    layer = nn.Conv2d(3, 12, 3, **kw)
    n = sum(p.numel() for p in layer.parameters())
    print(f"{name:20s} out {tuple(layer(x).shape)}  parameters {n}")
print("weight:", tuple(nn.Conv2d(3, 12, 3).weight.shape))
```

Output:

```text
plain                out (1, 12, 30, 30)  parameters 336
padding=1            out (1, 12, 32, 32)  parameters 336
stride=2, padding=1  out (1, 12, 16, 16)  parameters 336
dilation=2           out (1, 12, 28, 28)  parameters 336
bias=False           out (1, 12, 30, 30)  parameters 324
weight: (12, 3, 3, 3)
```

Padding, stride and dilation change the size of the output, but never the number of weights. The weight has the shape (12, 3, 3, 3): 12 filters, each with 3 slices of 3 × 3.

### A kernel can be learned

We know the edge filter. Can gradient descent find it from examples alone?

```python
torch.manual_seed(0)
inputs = torch.rand(64, 1, 12, 12)
targets = F.conv2d(inputs, K[None, None])
layer = nn.Conv2d(1, 1, 3, bias=False)
opt = torch.optim.Adam(layer.parameters(), lr=0.05)
for step in range(301):
    loss = F.mse_loss(layer(inputs), targets)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(step, f"{loss.item():.6f}")
print(layer.weight.data[0, 0].numpy().round(2))
```

Output:

```text
0 0.494638
100 0.000006
200 0.000000
300 0.000000
[[ 1. -0. -1.]
 [ 1. -0. -1.]
 [ 1. -0. -1.]]
```

The layer saw only pictures and answers, and it found our 1, 0, −1 columns.

### Normal against depthwise separable

```python
normal = nn.Conv2d(64, 128, 3, padding=1, bias=False)
pair = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
                     nn.Conv2d(64, 128, 1, bias=False))
x = torch.randn(1, 64, 56, 56)
count = lambda m: sum(p.numel() for p in m.parameters())
print("shapes", tuple(normal(x).shape), tuple(pair(x).shape))
print("weights", count(normal), count(pair), "ratio", round(count(pair) / count(normal), 3))
print("formula", round(1 / 128 + 1 / 9, 3))
```

Output:

```text
shapes (1, 128, 56, 56) (1, 128, 56, 56)
weights 73728 8768 ratio 0.119
formula 0.119
```

Both give the same shape. All layers here keep the size 56 × 56, so the ratio of the work equals the ratio of the weights.

### Measuring a receptive field

You can ask PyTorch which input pixels matter: take one output value, and compute its gradient for the input.

```python
def field(layers):
    r, step = 1, 1
    for k, s in layers:
        r += (k - 1) * step
        step *= s
    return r

net = nn.Sequential(nn.Conv2d(1, 1, 3), nn.Conv2d(1, 1, 3, stride=2), nn.Conv2d(1, 1, 3))
for layer in net:
    nn.init.ones_(layer.weight)
x = torch.zeros(1, 1, 31, 31, requires_grad=True)
out = net(x)
out[0, 0, 6, 6].backward()
rows = x.grad[0, 0].abs().sum(dim=1).nonzero().flatten()
print("formula:", field([(3, 1), (3, 2), (3, 1)]))
print("measured:", rows.min().item(), "to", rows.max().item(), "=", len(rows), "rows")
```

Output:

```text
formula: 9
measured: 12 to 20 = 9 rows
```

Formula and measurement agree. We set the weights to 1 so that no gradient could cancel out by chance.

### Does weight sharing help with shifted digits?

We put each 8 × 8 digit in the middle of a 12 × 12 frame and train two networks. Then we test them on digits that are moved to the right. The training set never contains a moved digit.

```python
from sklearn.datasets import load_digits

d = load_digits()
data = F.pad(torch.tensor(d.images, dtype=torch.float32)[:, None] / 16, (2, 2, 2, 2))
label = torch.tensor(d.target)
Xtr, ytr, Xte, yte = data[:1200], label[:1200], data[1200:], label[1200:]

class SmallConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 16, 3), nn.ReLU(), nn.Conv2d(16, 24, 3), nn.ReLU(),
                                  nn.Conv2d(24, 32, 3), nn.ReLU())
        self.out = nn.Linear(32, 10)
    def forward(self, x):
        maps = self.body(F.pad(x, (4, 4, 4, 4)))
        return self.out(maps.amax(dim=(2, 3)))

def train(net, epochs=10):
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(epochs):
        for b in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad(); F.cross_entropy(net(Xtr[b]), ytr[b]).backward(); opt.step()
    return net

torch.manual_seed(0)
dense = train(nn.Sequential(nn.Flatten(), nn.Linear(144, 64), nn.ReLU(), nn.Linear(64, 10)))
conv = train(SmallConv())
for name, net in [("dense", dense), ("conv", conv)]:
    with torch.no_grad():
        acc = [(net(torch.roll(Xte, s, dims=3)).argmax(1) == yte).float().mean().item() for s in (0, 1, 2)]
    print(f"{name:6s} parameters {count(net):6d}  shift 0, 1, 2:", [f"{a:.1%}" for a in acc])
```

Output:

```text
dense  parameters   9930  shift 0, 1, 2: ['90.5%', '45.2%', '12.1%']
conv   parameters  10914  shift 0, 1, 2: ['96.3%', '96.3%', '96.3%']
```

`maps.amax(dim=(2, 3))` keeps the largest value of each map and throws the position away. The convolutions shift their maps along with the digit (equivariance), and the maximum then removes the shift (invariance). Together they give exactly the same answers for moved digits. The dense network has learned "ink at this pixel", and falls apart.

:::warning This is not a law about every convolutional network
The result is exact here because the stride is 1 and the wide padding keeps the digit away from the border. With strides it breaks, as Topic 2 shows.
:::

### Common errors and how to fix them

```python
nn.Conv2d(3, 8, 3)(torch.randn(16, 32, 32, 3))  # error
```

Output:

```text
RuntimeError: Given groups=1, weight of size [8, 3, 3, 3], expected input[16, 32, 32, 3] to have 3 channels, but got 32 channels instead
```

The channels are on the last axis, as many picture libraries store them. PyTorch wants them on axis 1. Use `permute`, not `reshape`, which would mix up the pixels:

```python
print(nn.Conv2d(3, 8, 3)(torch.randn(16, 32, 32, 3).permute(0, 3, 1, 2)).shape)
```

Output:

```text
torch.Size([16, 8, 30, 30])
```

```python
nn.Conv2d(3, 8, 3, stride=2, padding="same")  # error
```

Output:

```text
ValueError: padding='same' is not supported for strided convolutions
```

`"same"` works only with stride 1. Write `padding=1`, and check the size with the formula.

```python
nn.Conv2d(3, 8, 7)(torch.randn(1, 3, 5, 5))  # error
```

Output:

```text
RuntimeError: Calculated padded input size per channel: (5 x 5). Kernel size: (7 x 7). Kernel size can't be greater than actual input size
```

The kernel is larger than the input. This often happens deep in a network when the picture is small. Use padding, a smaller kernel or fewer strides.

### Practice examples

**Practice 1.** Write the size formula and check it against PyTorch for 200 random settings.

```python
import random
random.seed(1)
def out_size(n, k, s=1, p=0, d=1):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1
ok = 0
for _ in range(200):
    n, k, s, p, d = random.randint(15, 40), random.randint(1, 5), random.randint(1, 3), random.randint(0, 3), random.randint(1, 3)
    ok += nn.Conv2d(1, 1, k, s, p, d)(torch.zeros(1, 1, n, n)).shape[-1] == out_size(n, k, s, p, d)
print(ok, "of 200 agree")
```

Output:

```text
200 of 200 agree
```

**Practice 2.** Show equivariance: shift then convolve, or convolve then shift.

```python
torch.manual_seed(0)
x = torch.zeros(1, 1, 16, 16); x[..., 5:9, 5:9] = torch.rand(4, 4)
c1 = nn.Conv2d(1, 1, 3, padding=1)
c2 = nn.Conv2d(1, 1, 3, padding=1, stride=2)
move = lambda t, s: torch.roll(t, s, dims=3)
print("stride 1, shift 1:", torch.allclose(c1(move(x, 1))[..., 2:-2], move(c1(x), 1)[..., 2:-2], atol=1e-6))
print("stride 2, shift 2:", torch.allclose(c2(move(x, 2))[..., 2:-2], move(c2(x), 1)[..., 2:-2], atol=1e-6))
print("stride 2, shift 1 gives the same map or a shifted one:",
      any(torch.allclose(c2(move(x, 1)), move(c2(x), s), atol=1e-6) for s in (0, 1)))
```

Output:

```text
stride 1, shift 1: True
stride 2, shift 2: True
stride 2, shift 1 gives the same map or a shifted one: False
```

With stride 2, an input shift of 2 becomes an output shift of 1. An input shift of 1 has no matching output shift.

**Practice 3.** A 1 × 1 convolution is a dense layer at each pixel.

```python
c = nn.Conv2d(5, 7, 1)
lin = nn.Linear(5, 7)
lin.weight.data = c.weight.data[:, :, 0, 0]; lin.bias.data = c.bias.data
x = torch.randn(2, 5, 9, 9)
print(torch.allclose(c(x), lin(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), atol=1e-6))
```

Output:

```text
True
```

**Practice 4.** How many 3 × 3 layers do you need to see 65 pixels, with and without dilation 1, 2, 4, 8, …?

```python
r, n = 1, 0
while r < 65:
    r += 2; n += 1
print("dilation 1:", n, "layers")
r, n = 1, 0
while r < 65:
    r += 2 * 2 ** n; n += 1
print("dilation doubles:", n, "layers, field", r)
```

Output:

```text
dilation 1: 32 layers
dilation doubles: 6 layers, field 127
```

Doubling the dilation makes the field grow exponentially with the same number of weights in each layer. The price is that a single layer skips the pixels in its gaps.

## Common mistakes

:::warning Counting padding twice or not at all
In PyTorch, `padding=1` adds one entry on **each** side, so 2 in total. Some books and libraries count the total.
:::

:::warning Forgetting the input channels
"64 filters of 3 × 3" on 128 channels means 64 × 128 × 9 weights, not 64 × 9. Every filter reaches through all input channels, unless you use `groups`.
:::

:::warning Applying a layer's own stride too early
The stride of a layer widens the view of the layers **after** it, not its own.
:::

:::warning Treating the theoretical field as the real one
The outer pixels can influence the output, but usually only very little. Measure with gradients if it matters.
:::

:::warning Using convolution where order has no meaning
Convolution assumes that neighbours belong together. The columns of a customer table can be put in any order, so sliding a filter over them makes little sense.
:::

## Key points

:::key What convolution is
A small kernel slides over the input and takes a dot product at each place. The same weights are used everywhere.
:::

:::key Output size
⌊(n + 2p − d(k − 1) − 1) / s⌋ + 1. For odd k and stride 1, p = (k − 1) / 2 keeps the size.
:::

:::key Parameters and work
Parameters: c_out · c_in · k² + c_out, whatever the picture size. Work: multiply the weights by the number of output positions.
:::

:::key Receptive field
Each layer adds (k − 1) times the product of the earlier strides. The effective field is smaller than the theoretical one.
:::

:::key Equivariant, not invariant
With stride 1, a shifted input gives a shifted map. Invariance needs one more step that throws the position away.
:::

## Exam practice

**Short questions**

1. *An input has size 64. A convolution has k = 5, s = 2 and p = 2. Find the output size.* (2 marks)

   **Model answer:** ⌊(64 + 4 − 5) / 2⌋ + 1 = ⌊31.5⌋ + 1 = 32.

2. *How many parameters has a 3 × 3 convolution from 16 to 32 channels, with bias?* (2 marks)

   **Model answer:** 32 × 16 × 3 × 3 + 32 = 4,608 + 32 = 4,640.

3. *Explain the difference between equivariance and invariance to shifts.* (3 marks)

   **Model answer:** Equivariant: when the input shifts, the output shifts in the same way, and its values stay the same. Invariant: when the input shifts, the output does not change. Convolution with stride 1 is equivariant away from the borders. Taking the maximum over the whole map afterwards gives invariance.

4. *Why does deep learning not mind that its "convolution" does not flip the kernel?* (2 marks)

   **Model answer:** The kernel is learned. If the operation flipped it, training would learn the flipped numbers, and the output would be the same.

**Long questions**

5. *A network has four layers with (k, s) = (7, 2), (3, 2), (3, 1), (3, 2). Work out the receptive field of one output, and explain why it may still miss an object of this size.* (8 marks)

   **Model answer:** Layer 1 adds (7 − 1) × 1 = 6. The step is now 2. Layer 2 adds 2 × 2 = 4, and the step becomes 4. Layer 3 adds 2 × 4 = 8, and the step stays 4. Layer 4 adds 2 × 4 = 8. Its own stride changes nothing for itself. The field is 1 + 6 + 4 + 8 + 8 = 27 pixels. An object of 27 pixels fits only if it lies exactly in the middle of the window. In addition, the influence of pixels falls off from the centre in a bell shape, so the effective field is smaller than 27, and the edges of the object hardly count. One would add layers or strides to get a clearly larger field.

6. *Compare a normal 3 × 3 convolution from 128 to 128 channels with a depthwise separable one, for a 28 × 28 output. Give weights and multiplications without biases, and discuss when you would choose each.* (10 marks)

   **Model answer:** Normal: 128 × 128 × 9 = 147,456 weights. Times 784 positions gives 115,605,504 multiplications. Separable: depthwise 128 × 9 = 1,152 and pointwise 128 × 128 = 16,384, together 17,536 weights and 13,748,224 multiplications. The ratio is 17,536 / 147,456 ≈ 0.119 = 1/128 + 1/9. The separable version suits devices with little power or memory. The normal one can express more, since each pair of channels has its own spatial pattern, so it may be more accurate for the same number of layers. Fewer multiplications also do not guarantee the same gain in time, so both should be timed on the target device and compared on validation data.

## Sources

- [S501] *Dive into Deep Learning*, section 6.2, convolution for images
- [S502] *Dive into Deep Learning*, section 6.3, padding and stride
- [S503] *Dive into Deep Learning*, section 6.4, channels
- [S504] Dumoulin and Visin, a guide to convolution arithmetic, 2016
- [S505] Araujo, Norris and Sim, computing receptive fields, 2019
- [S506] Luo, Li, Urtasun and Zemel, effective receptive field, 2017
- [S507] Howard and others, MobileNets, 2017
- [S508] Skin cancer classification with deep networks, *Nature*, 2017
- [S509] Xie and others, satellite pictures and poverty, 2015
- [S510] PyTorch 2.16, documentation text of `torch.nn.Conv2d`
- [S511] Photograph "china.jpg" by danielbuechele, CC BY 2.0, supplied with scikit-learn

The digits are described in [S9]. Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
