# Topic 1: Autoencoders

## What you will learn

By the end of this topic you can:

- build an autoencoder, and say what the narrow middle forces it to learn
- prove when a linear autoencoder does the same job as principal components, and show it in code
- train a denoising autoencoder, and derive what the best possible denoiser computes
- use the rebuilding error to find unusual cases, choose a threshold, and test it against simple rivals
- explain why a plain autoencoder is a poor generator, and which questions are still open

**What you need first:** the training loop from Module 3, Topic 3, AUC from Module 3, Topic 6, overfitting from Module 4, and the idea of an encoder and a decoder from Module 6, Topic 5.

## The idea in plain words

Until now most networks had a teacher: a label for each example. Here there is none. The network receives a picture and must give back the same picture.

That sounds useless, and it would be, if copying were easy. So we make it hard. In the middle of the network we leave room for only a few numbers. To rebuild 64 pixels from 8 numbers, the network has to discover what the pictures have in common. What it always sees it can store in its weights. Only what differs from picture to picture has to pass through the middle.

**An everyday comparison.** You describe a face to a friend by telephone, and may use only eight words. You will not say "two eyes and a nose", because your friend knows that. You use your words for what makes this face different.

**Where the comparison stops being true.** You and your friend already share a language. The two halves of an autoencoder have to invent theirs during training. Its numbers have no names, and a second training run usually gives a different "language".

## Formal definition

:::definition Autoencoder
An **autoencoder** is a network trained to give its own input as its output. It has two parts: an **encoder** *f*, which turns the input **x** into a code **z** = *f*(**x**), and a **decoder** *g*, which turns the code into a rebuilt input **x̂** = *g*(**z**).
:::

:::definition Undercomplete and overcomplete
An autoencoder is **undercomplete** if its code has fewer numbers than the input. It is **overcomplete** if its code has more.
:::

:::formula Rebuilding loss
**L = (1/N) Σᵢ ‖xᵢ − g(f(xᵢ))‖² / d**

- *N*: the number of examples
- **x**ᵢ: example *i*, with *d* numbers
- *f*, *g*: encoder and decoder, trained together
- ‖·‖²: the sum of the squared entries, so L is the usual mean squared error
:::

:::definition Denoising autoencoder
A **denoising autoencoder** receives a damaged copy **x̃** of an example and is trained to give back the undamaged **x**.
:::

:::definition Reconstruction error as an anomaly score
The **anomaly score** of an input is its own rebuilding error, *e*(**x**) = ‖**x** − *g*(*f*(**x**))‖² / *d*, for an autoencoder trained on normal cases only. An **anomaly** is reported when *e*(**x**) is larger than a chosen threshold.
:::

The first four ideas follow the textbook *Deep Learning*, chapter 14 [S801]. The score in the last box is the usual starting point in work on unusual cases [S804]. The code is also called the **latent code**. "Latent" means hidden.

## How it works

### Compress and rebuild

![Flow from left to right. A picture of the digit 3 with 64 numbers enters an encoder that narrows from 64 to 128 to 8. The code is a short list of 8 numbers. A decoder widens from 8 to 128 to 64 and gives a slightly blurred 3.](images/topic-1-shape.svg)

*What to notice: everything the decoder knows about this digit is in the 8 numbers in the middle.*

**The linear case can be solved exactly.** Suppose encoder and decoder are single linear layers, and the loss is the squared error. Whatever the weights are, the output lies in a flat subspace with at most *k* dimensions, where *k* is the size of the code. The question becomes: which flat subspace lies closest to the data? The answer is well known. It is spanned by the *k* **principal components**, the directions along which the centred data vary most. A linear autoencoder that is trained well therefore finds the same subspace [S801].

It finds the same *subspace*, not the same *numbers*. Take any matrix **A** that can be inverted. Multiply the code by **A**, and let the decoder first undo it with **A**⁻¹. The output does not change, and so neither does the loss. The data cannot tell the network which of these codes to choose. The same is true for deep autoencoders, and even more so, because there any reversible function can take the place of **A**.

:::formula Principal components as a rebuilding rule
**x̂ = μ + VVᵀ(x − μ)**

- **μ**: the average of the training data
- **V**: a matrix with the first *k* principal directions as columns, each of length 1
- **Vᵀ**(**x** − **μ**): the code, with *k* numbers
:::

**Depth bends the subspace.** With ReLU layers the set of possible outputs is a curved surface instead of a flat one. Handwritten digits do not lie on a flat sheet, so a curved one can lie closer to them with the same number of code values.

![Line graph of the test error against 2, 4, 8, 16 and 32 numbers in the code. Principal components fall from 0.053 to 0.003. The deep autoencoder is lower at 2 to 16, for example 0.014 against 0.025 at 8, and equal at 32.](images/topic-1-codesize.svg)

*What to notice: depth helps most when the code is small. With 32 numbers the simple method is as good, and it needs no training loop.*

**What stops it from only copying?** If the code is as wide as the input, even two linear layers can learn to pass everything through. A narrow code is one protection, but not a perfect one. A decoder with enormous capacity could give every training example a serial number, and store the examples in its weights. Its code would then have a single number and mean nothing [S801]. The other way is to allow a wide code and add a further demand:

| Type | Extra demand | What it encourages |
|---|---|---|
| Sparse | A penalty such as λΣ\|*zⱼ*\| on the code | Only a few code values are active for each input |
| Contractive | A penalty on the slopes ∂*zⱼ*/∂*xᵢ* | Small changes of the input hardly move the code |
| Denoising | The input is damaged, the target is not | The network must know what real data look like |

All three are described in [S801]. In each case, the network must choose which differences between inputs are worth keeping.

### Denoising

In a denoising autoencoder, copying is the wrong answer, because the input contains damage that the target does not. The code may even be wider than the input. In a study from 2010, features learned from damaged inputs gave fewer errors in later classification tasks than features of ordinary autoencoders [S803].

What does such a network learn? We can derive it.

**Step 1. The best guess is an average.** For a given damaged input **x̃**, many clean **x** are possible. The guess *r*(**x̃**) with the smallest expected squared error is the average of these, *r*\*(**x̃**) = E[**x** | **x̃**]. This is the same reason that a mean squared error leads to an average in Module 2, Topic 1.

**Step 2. Gaussian noise gives a formula.** Let **x̃** = **x** + σ**ε**, where the entries of **ε** are independent and normal with average 0 and variance 1. The damaged data have the density *p*σ(**x̃**) = ∫ *p*(**x**) *N*(**x̃**; **x**, σ²**I**) d**x**. The slope of the normal density with respect to **x̃** is the density itself times (**x** − **x̃**)/σ². So:

∇*p*σ(**x̃**) = ∫ *p*(**x**) *N*(**x̃**; **x**, σ²**I**) (**x** − **x̃**)/σ² d**x**

Divide both sides by *p*σ(**x̃**). On the left we get the slope of ln *p*σ. On the right we get the average of (**x** − **x̃**)/σ² over all clean **x** that could have led to **x̃**. Rearranged:

:::formula The best denoiser
**E[x | x̃] = x̃ + σ² ∇ ln pσ(x̃)**

- **x̃**: the damaged input
- σ²: the variance of the added noise
- *p*σ: the density of the damaged data
- ∇ ln *p*σ: its **score**, the direction in which the log density climbs fastest
:::

So the *correction* that a good denoiser makes, *r*(**x̃**) − **x̃**, points uphill towards places where data are common. A denoising autoencoder learns the slope of the log density without ever computing the density. This connection was worked out by Alain and Bengio [S802]. Remember it: Topic 4 builds a complete generator on it.

![Many small arrows on a square. Orange points form a ring. Outside the ring the arrows point inwards, inside it they point outwards, and near the ring and at the exact centre they are very short.](images/topic-1-field.svg)

*What to notice: the network only ever saw damaged points and their clean versions. Even so, its corrections (drawn here at half length) form a map that leads back to the data.*

**How much noise?** With almost none, the network can copy again. With far too much, the damaged input says nothing, and the best answer is the average of all training examples. The useful range lies between, and it has to be tried out.

Damage need not be Gaussian. **Masking** sets part of the input to zero. A **masked autoencoder** for pictures hides a large share of the patches of a vision transformer, such as **75%**, and rebuilds the missing pixels [S805]. It is a close relative of the masked words of Module 7, Topic 3.

### Finding unusual cases

Often there are thousands of normal cases and hardly any faulty ones. A classifier has nothing to learn from. An autoencoder can be trained on the normal cases alone. It learns to rebuild those. The hope is that it rebuilds everything else badly.

The method has four steps:

1. Train on normal cases only.
2. Compute the error *e*(**x**) on *other* normal cases that were not used in training.
3. Choose the threshold from these errors. If you accept 5% false alarms, take the value that 95% of them stay below.
4. Report every new case above the threshold.

**The hope can fail.** Nothing in the loss asks the network to rebuild unusual cases *badly*. It has never seen them. Autoencoders sometimes generalise so well that they rebuild anomalies too, and miss them [S804]. A simple shape may need less effort than any normal case. The larger the code, the greater this risk, as you will measure below.

**A simple rival can win.** Always compare with something that needs no training. The next picture leaves one digit out of training at a time and asks each method to find it.

![Dot chart with two dots for each digit left out of training. The AUC of the autoencoder lies between 0.93 and 0.99. The distance to the five nearest training digits lies between 0.96 and 1.00 and is higher for all ten digits.](images/topic-1-anomaly.svg)

*What to notice: on these small pictures the distance to the nearest training examples is better every time. The scale starts at 0.85, so the gaps look larger than they are.*

Does this mean autoencoders are pointless here? No. The distance method must keep all training examples and compare with each of them, and distances between raw pixels say less when pictures are large. But the lesson is general: "deep" is a claim that has to be tested.

**Why not simply generate with it?** Could you pick a random code and decode it? You could, but nobody told the encoder where to put its codes. They may lie in odd clumps with empty space between them, and the decoder has never been trained on that empty space. Topic 2 solves this problem.

**Open problems.**

- **What should count as unusual?** The rebuilding error mixes "rare" with "hard to draw". A detailed but normal picture can have a larger error than a simple faulty one.
- **Choosing the settings without anomalies.** The code size that rebuilds best is not the one that detects best, and without labelled anomalies you cannot measure the second.
- **Comparing studies.** For brain scans, the authors of a comparison point out that earlier studies differed in data, resolution and network, so that their results could not be compared fairly [S806].

## Examples

:::example 1. By hand: a code with one number
Data lie near the line through (0, 0) with direction **v** = (1, 1)/√2. The input is **x** = (3, 1), and the average is (0, 0). The code is *z* = **v** · **x** = 4/√2 = 2.83. The rebuilt point is *z***v** = (2, 2). The difference is (1, −1), so the squared error is 1 + 1 = 2, and the mean squared error is 2/2 = **1**. The point (2, 2) would be rebuilt without any error.
:::

:::example 2. By hand: the best denoiser for one number
Clean values are normal with average 0 and variance 4. The noise has variance 1. Damaged values then have variance 4 + 1 = 5, so ln *p*σ(*x̃*) = −*x̃*²/10 + constant, with slope −*x̃*/5. For *x̃* = 2.5, the best guess is 2.5 + 1 × (−2.5/5) = **2.0**. In general it is 0.8*x̃*: the denoiser pulls every value towards the average, and more strongly when the noise is larger.
:::

:::example 3. In between: how many alarms are real?
A factory has 1% faulty parts. The detector finds 80% of them and gives a false alarm for 5% of the good ones. Of 10,000 parts, 100 are faulty and 80 of these are found. Of the 9,900 good parts, 495 are reported. So only 80 / (80 + 495) = **14%** of the alarms are real. A good AUC does not protect you from this. The threshold has to fit the cost of checking.
:::

:::example 4. Realistic: a digit nobody showed
Train on all digits except 1. A 1 is little more than a vertical stroke, and strokes appear in many other digits. The network can therefore draw a passable 1 from parts that it knows. In the graph above, 1 is one of the two digits that are hardest for the autoencoder to find. You will repeat this experiment in the code.
:::

## Real-world use

:::realworld Medicine: brain scans
An autoencoder learns to rebuild scans of healthy brains. In a scan with a lesion, the lesion should be rebuilt badly and stand out in the difference picture. The attraction is that no doctor has to outline thousands of lesions first. How many healthy scans are needed, and what happens when a scan comes from another hospital, are questions studied in [S806].
:::

:::realworld Finance: entries in company accounts
Schreyer and others trained deep autoencoders on journal entries, the single bookings in company accounts, and used the rebuilding error as part of a score. In their tests on two real datasets the method gave fewer false alarms than the methods they compared it with [S807]. The entries it reports still go to an accountant: unusual is not the same as dishonest.
:::

:::realworld Tech: smaller pictures for generators
Making a large picture pixel by pixel is expensive. Latent diffusion models first train an autoencoder, and then do all the generating in its much smaller code space. The decoder turns the result into pixels. This reduces the computing needed, while keeping much of the detail [S808].
:::

:::realworld Research: learning without labels
A large vision transformer that was first trained as a masked autoencoder reached **87.8%** accuracy on ImageNet without using any other pictures [S805]. Hiding most of the picture also saves time, since the encoder only reads the visible patches. Module 10 returns to learning without labels.
:::

## Code

### Data and a first autoencoder

```python
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32)          # pixels from 0 to 1
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

class Autoencoder(nn.Module):
    def __init__(self, k, h=128, d=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, d))
    def forward(self, x):
        return self.dec(self.enc(x))

def fit(model, X, steps=700, noise=0.0, lr=2e-3):
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr)
    for _ in range(steps):
        x = X[torch.randint(0, len(X), (128,), generator=g)]
        damaged = x + noise * torch.randn(x.shape, generator=g)
        loss = F.mse_loss(model(damaged), x)           # the target is always the clean x
        opt.zero_grad(); loss.backward(); opt.step()
    return model.requires_grad_(False)

def make(k):
    torch.manual_seed(0)
    return Autoencoder(k)

ae = fit(make(8), Xtr)
print("input", tuple(Xte.shape), "code", tuple(ae.enc(Xte).shape), "rebuilt", tuple(ae(Xte).shape))
print(f"train {F.mse_loss(ae(Xtr), Xtr):.4f}  test {F.mse_loss(ae(Xte), Xte):.4f}")
print(f"always the average picture: {F.mse_loss(Xtr.mean(0).expand_as(Xte), Xte):.4f}")
```

Output:

```text
input (450, 64) code (450, 8) rebuilt (450, 64)
train 0.0124  test 0.0148
always the average picture: 0.0740
```

- The last layer of the encoder has no activation, so code values may be negative.
- The labels `y` are never given to `fit`. They serve only to choose and check examples.
- The last line is the baseline for a code with no numbers at all.

**The settings of our autoencoder**

| Setting | Meaning | Here | What changes |
|---|---|---|---|
| `k` | Numbers in the code | 8 | Larger: better rebuilding, but less pressure to find structure |
| `h` | Width of the hidden layers | 128 | Larger: more curved surfaces, more risk of memorising |
| `noise` | Size σ of the damage | 0.0 | 0 trains a copier, more trains a repairer |
| `steps`, `lr` | Length and pace of training | 700, 0.002 | As in Module 3 |
| loss | How errors are counted | `F.mse_loss` | For pixels from 0 to 1, binary cross-entropy is also common |

**The settings of `F.mse_loss`** [S824]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `input`, `target` | Two tensors with the same shape | Must be given | Different shapes that can be broadcast only give a warning |
| `reduction` | `'mean'`, `'sum'` or `'none'` | `'mean'` | `'none'` keeps one error for each pixel, which you need for a score per example |

### The linear autoencoder and principal components

```python
k = 8
mu = Xtr.mean(0)
V = torch.linalg.svd(Xtr - mu, full_matrices=False)[2][:k].T    # 64 x 8, principal directions
torch.manual_seed(0)
linear = fit(nn.Sequential(nn.Linear(64, k), nn.Linear(k, 64)), Xtr, steps=3000)
print(f"principal components {F.mse_loss((Xte - mu) @ V @ V.T + mu, Xte):.4f}")
print(f"linear autoencoder   {F.mse_loss(linear(Xte), Xte):.4f}")
Q = torch.linalg.qr(linear[1].weight)[0]                        # directions the decoder can reach
print("cosines between the two subspaces:", torch.linalg.svdvals(Q.T @ V).numpy().round(2))
W = linear[1].weight.T
print("are its own directions at right angles?", torch.allclose(W @ W.T, torch.diag((W @ W.T).diag()), atol=1e-2))
```

Output:

```text
principal components 0.0246
linear autoencoder   0.0254
cosines between the two subspaces: [1.   1.   1.   1.   1.   1.   1.   0.18]
are its own directions at right angles? False
```

The errors nearly agree. A cosine of 1 means that the two subspaces share a direction. Seven of the eight are shared, and the last is not. This is less strange than it looks: the last principal directions explain not much more variance than the next ones, so choosing another one costs little, and gradient descent is slow to decide. The theory speaks about the best solution, not about the place where training stops. The last line shows that the network's own directions are not the principal ones: it found the same space with other axes.

### Too much room: copying

```python
torch.manual_seed(1)
static = torch.rand(400, 64)                                   # pure noise, not a digit
for k in (4, 16, 64):
    m = fit(make(k), Xtr)
    print(f"code {k:2d}   digits {F.mse_loss(m(Xte), Xte):.4f}   static {F.mse_loss(m(static), static):.4f}")
```

Output:

```text
code  4   digits 0.0241   static 0.2125
code 16   digits 0.0086   static 0.1840
code 64   digits 0.0019   static 0.1209
```

From 4 to 64 numbers, the error on digits falls from 0.024 to **0.002**, but the error on pure noise falls as well, from 0.21 to 0.12. The network moves from "knowing digits" towards "passing pixels through".

### A denoising autoencoder

```python
g = torch.Generator().manual_seed(5)
damaged = Xte + 0.4 * torch.randn(Xte.shape, generator=g)
print(f"do nothing          {F.mse_loss(damaged, Xte):.4f}")
copier = m                                                     # the code-64 network from above
repairers = {s: fit(make(64), Xtr, noise=s) for s in (0.1, 0.4, 1.5)}
print(f"trained to copy     {F.mse_loss(copier(damaged), Xte):.4f}")
for s, r in repairers.items():
    print(f"trained with σ={s}  repairs σ=0.4: {F.mse_loss(r(damaged), Xte):.4f}   clean input: {F.mse_loss(r(Xte), Xte):.4f}")
```

Output:

```text
do nothing          0.1593
trained to copy     0.0745
trained with σ=0.1  repairs σ=0.4: 0.0451   clean input: 0.0037
trained with σ=0.4  repairs σ=0.4: 0.0264   clean input: 0.0147
trained with σ=1.5  repairs σ=0.4: 0.0566   clean input: 0.0559
```

![Four rows of six digits. Row one is clean, row two is covered with grey speckles. The network trained to copy keeps many speckles. The denoising network gives smooth, readable digits.](images/topic-1-denoise.svg)

*What to notice: both networks have the same shape. Only the input during training was different.*

The best repair, **0.026**, comes from training with the damage that you expect later. The network that was trained to copy is almost three times worse. The network trained with σ = 1.5 smooths too much, also when the input is clean.

Now a check of the formula for the best denoiser. For data that are a mixture of two points, −1 and +1, the average E[*x* | *x̃*] can be computed exactly.

```python
sigma = 0.6
xt = torch.linspace(-2, 2, 5, dtype=torch.float64, requires_grad=True)
density = 0.5 * torch.exp(-(xt - 1)**2 / (2 * sigma**2)) + 0.5 * torch.exp(-(xt + 1)**2 / (2 * sigma**2))
score = torch.autograd.grad(density.log().sum(), xt)[0]
by_formula = xt + sigma**2 * score
w = torch.exp(-(xt - 1)**2 / (2 * sigma**2)) / (2 * density)   # chance that the clean value was +1
print("damaged value  ", xt.detach().numpy())
print("score formula  ", by_formula.detach().numpy().round(3))
print("direct average ", (w * 1 + (1 - w) * -1).detach().numpy().round(3))
```

Output:

```text
damaged value   [-2. -1.  0.  1.  2.]
score formula   [-1.    -0.992  0.     0.992  1.   ]
direct average  [-1.    -0.992  0.     0.992  1.   ]
```

At 0 the best guess is 0, a value that never occurs in the clean data. A denoiser trained with squared error answers with an average when it is unsure. This is why repaired pictures look blurred.

### Finding a digit that was never shown

```python
normal = Xtr[ytr != 1]
train, held = normal[:-200], normal[-200:]                     # 200 normal cases for the threshold
odd = yte == 1
def error(model, x):
    return F.mse_loss(model(x), x, reduction="none").mean(1).numpy()

for k in (2, 8, 64):
    m = fit(make(k), train)
    e = error(m, Xte)
    limit = np.quantile(error(m, held), 0.95)
    print(f"code {k:2d}  AUC {roc_auc_score(odd, e):.3f}  finds {(e[odd] > limit).mean():.0%} of the ones"
          f"  false alarms {(e[~odd] > limit).mean():.1%}")
near = torch.cdist(Xte, train).topk(5, largest=False).values.mean(1).numpy()
print(f"distance to the 5 nearest: AUC {roc_auc_score(odd, near):.3f}")
```

Output:

```text
code  2  AUC 0.862  finds 35% of the ones  false alarms 5.7%
code  8  AUC 0.921  finds 37% of the ones  false alarms 4.2%
code 64  AUC 0.676  finds 9% of the ones  false alarms 4.5%
distance to the 5 nearest: AUC 0.965
```

- `reduction="none"` keeps the errors of all pixels, and `.mean(1)` gives one score for each picture.
- The threshold comes from `held`, normal pictures that were not used in training. Errors on training pictures are too small, so a threshold from them would give too many false alarms.
- `torch.cdist` gives all distances between two sets of points, and `topk` with `largest=False` keeps the smallest.

The network with 64 code values rebuilds best of all, and detects worst: it finds only **9%** of the ones. Even the best network here finds little more than a third of them at this threshold, although its AUC of 0.92 sounds good. The distance to the nearest training pictures has the highest AUC. The numbers are a little lower than in the graph above, because 200 normal pictures are kept back here for the threshold and are not trained on.

### Common errors and how to fix them

```python
small = make(8)
small.dec(Xte)  # error
```

Output:

```text
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (450x64 and 8x128)
```

The decoder expects a code with 8 numbers, not a picture with 64. Call `small.dec(small.enc(Xte))`.

```python
pictures = Xte.reshape(-1, 8, 8)
small(pictures)  # error
```

Output:

```text
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (3600x8 and 64x128)
```

`nn.Linear` works on the last axis, and that has size 8 here. Flatten first with `pictures.flatten(1)`.

```python
import warnings
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    loss = F.mse_loss(torch.zeros(4, 64), torch.ones(4, 1))
print(loss.item(), "|", str(seen[0].message)[:62])
```

Output:

```text
1.0 | Using a target size (torch.Size([4, 1])) that is different to
```

The shapes differ, and the result is a number that looks harmless. Read such warnings: the target of an autoencoder must have the shape of its output.

### Practice examples

**Practice 1.** Which pixels carry the largest errors? Print the average error for each place in the picture.

```python
grid = ((ae(Xte) - Xte)**2).mean(0).reshape(8, 8)
print((grid * 100).numpy().round(1))
```

Output:

```text
[[0.  0.2 1.1 1.6 3.2 2.5 1.3 0.2]
 [0.  1.5 1.8 2.4 3.5 2.  1.9 0.1]
 [0.  2.7 2.4 2.7 2.7 2.1 1.6 0.1]
 [0.  1.9 2.6 3.1 2.7 2.4 1.3 0. ]
 [0.  1.1 2.3 2.5 2.3 2.3 1.6 0. ]
 [0.  0.9 1.7 2.3 1.9 2.5 1.1 0.1]
 [0.1 0.7 2.7 3.2 2.4 1.7 1.3 0.2]
 [0.  0.2 1.2 1.8 1.9 1.6 1.1 0.2]]
```

The corners are almost always empty, so they are easy.

**Practice 2.** Check example 1 with matrices.

```python
v = torch.tensor([[1.0], [1.0]]) / 2**0.5
p = torch.tensor([[3.0, 1.0], [2.0, 2.0]])
rebuilt = p @ v @ v.T
print("codes", (p @ v).squeeze().numpy().round(2), "rebuilt", rebuilt.numpy().round(2).tolist(), "errors", ((p - rebuilt)**2).mean(1).numpy().round(2))
```

Output:

```text
codes [2.83 2.83] rebuilt [[2.0, 2.0], [2.0, 2.0]] errors [1. 0.]
```

**Practice 3.** Is the space between two codes useful? Walk from a 0 to a 1 in the code space, and compare with mixing the pixels.

```python
a, b = Xte[yte == 0][0], Xte[yte == 1][0]
for t in (0.0, 0.5, 1.0):
    in_code = ae.dec((1 - t) * ae.enc(a) + t * ae.enc(b))
    in_pixels = (1 - t) * a + t * b
    d = [torch.cdist(q[None], Xtr).min().item() for q in (in_code, in_pixels)]
    print(f"t={t}  distance to the nearest real digit: through the code {d[0]:.2f}, through the pixels {d[1]:.2f}")
```

Output:

```text
t=0.0  distance to the nearest real digit: through the code 0.84, through the pixels 0.93
t=0.5  distance to the nearest real digit: through the code 1.40, through the pixels 1.38
t=1.0  distance to the nearest real digit: through the code 0.87, through the pixels 0.99
```

Halfway, the code path is no closer to real digits than a plain mixture of pixels. A path through the code of a plain autoencoder is not automatically a path through real data. Nothing in the loss asked for that.

**Practice 4.** How good is a random code? Draw codes from a normal distribution with average 0 and variance 1, as someone might who knows nothing about the encoder.

```python
z = ae.enc(Xtr)
print("average of each code value", z.mean(0).numpy().round(1))
print("spread of each code value ", z.std(0).numpy().round(1))
torch.manual_seed(0)
for name, code in (("codes of test digits", ae.enc(Xte)), ("random codes        ", torch.randn(450, 8))):
    print(name, f"distance to the nearest real digit {torch.cdist(ae.dec(code), Xtr).min(1).values.mean():.2f}")
```

Output:

```text
average of each code value [-0.9 -0.1  0.8  0.1 -0.5 -0.2 -0.2 -0.2]
spread of each code value  [0.4 0.7 0.6 0.7 0.7 0.8 0.7 0.5]
codes of test digits distance to the nearest real digit 1.01
random codes         distance to the nearest real digit 2.57
```

The random codes decode to pictures that lie further from real digits. The encoder chose its own centre and spread, and we did not ask for it.

**Practice 5.** Use the example of the factory to see how the share of faulty parts changes the value of an alarm.

```python
for share in (0.001, 0.01, 0.1):
    found, false = 0.8 * share, 0.05 * (1 - share)
    print(f"{share:.1%} faulty -> {found / (found + false):.0%} of the alarms are real")
```

Output:

```text
0.1% faulty -> 2% of the alarms are real
1.0% faulty -> 14% of the alarms are real
10.0% faulty -> 64% of the alarms are real
```

## Common mistakes

:::warning Believing that a low rebuilding error means a good code
A network that copies has the lowest error of all, and has learned nothing about the data. Judge the code by the job that you need it for.
:::

:::warning Damaging the target as well
A denoising autoencoder compares its output with the **clean** example. If the loss uses the damaged one, the network is trained to keep the noise.
:::

:::warning Training on data that contain the anomalies
Every unusual case in the training data teaches the network to rebuild such cases. Clean the training data first, as well as you can.
:::

:::warning Giving meaning to single code values
Another training run gives other axes. "Code value 3 is the slant" may be true for one trained network and false for the next.
:::

:::warning Leaving out the simple rival
Principal components and nearest neighbours take a few lines. If you did not compare with them, you do not know whether the network was needed.
:::

## Key points

:::key Rebuilding needs a limit
An autoencoder learns structure only because something prevents plain copying: a narrow code, a penalty, or damage to the input.
:::

:::key Linear means principal components
With linear layers and squared error, the best autoencoder reaches the subspace of the first *k* principal components, up to a change of axes.
:::

:::key A denoiser knows the slope of the density
E[**x** | **x̃**] = **x̃** + σ²∇ ln *p*σ(**x̃**). Its corrections point to where data are common.
:::

:::key Error as a score
Train on normal cases, set the threshold on other normal cases, and expect some unusual cases to be rebuilt well.
:::

:::key Not yet a generator
Nothing controls where the codes lie, so a random code can decode to nonsense.
:::

## Exam practice

**Short questions**

1. *Name the two parts of an autoencoder and say what each does. What is the training target?* (3 marks)

   **Model answer:** The encoder turns the input into a code. The decoder turns the code into a rebuilt input. The target is the input itself, so no labels are needed.

2. *An autoencoder with a code as wide as its input reaches almost zero error. Why is this not a success?* (3 marks)

   **Model answer:** With a code that wide, the network can pass every number through unchanged. It would do so for any input, also for noise, so the low error says nothing about what it learned from the data. A limit is needed, such as a narrow code, a penalty on the code, or a damaged input.

3. *Clean values have variance 9 and average 0, and are normal. Noise with variance 3 is added. What is the best guess for a damaged value of 4?* (3 marks)

   **Model answer:** The damaged values have variance 12. The slope of the log density at 4 is −4/12 = −1/3. The best guess is 4 + 3 × (−1/3) = 3.

4. *Why must the threshold for anomalies be chosen on normal cases that were not used in training?* (2 marks)

   **Model answer:** The network has adapted to its training cases, so their errors are smaller than those of new normal cases. A threshold from them would be too low, and there would be more false alarms than planned.

**Long questions**

5. *Show that the guess with the smallest expected squared error is the average E[**x** | **x̃**]. Then explain what this means for the look of repaired pictures.* (10 marks)

   **Model answer:** Fix a damaged input **x̃** and call the guess **r**. Write **m** = E[**x** | **x̃**]. The expected error is E[‖**x** − **r**‖² | **x̃**]. Insert **m**: **x** − **r** = (**x** − **m**) + (**m** − **r**). Squaring gives three parts: E‖**x** − **m**‖², which does not depend on **r**; ‖**m** − **r**‖²; and 2(**m** − **r**) · E[**x** − **m** | **x̃**], which is 0 because the average of **x** is **m**. So the error is smallest when **r** = **m**. For pictures, several clean pictures may fit the same damaged one. The best guess is their average. An edge that could be in one of two places becomes two weak edges, so the picture looks blurred. The average itself may be a picture that never occurs. In the lesson, for clean values −1 and +1 and a damaged value of 0, the best guess is 0.

6. *A hospital wants to find unusual heart recordings with an autoencoder. Describe how you would build and test it, and name two risks.* (10 marks)

   **Model answer:** Collect recordings that experts consider normal, and split them by patient into training, threshold and test parts, so that no patient is in two parts. Train the autoencoder on the training part only. Compute the error for each recording, and set the threshold on the threshold part, for example so that 95% stay below it. Test on new normal recordings together with a set of confirmed unusual ones, and report AUC, the share found and the share of false alarms at the threshold. Compare with simple methods such as principal components and the distance to the nearest normal recordings. Estimate how many alarms will be real, given how rare the condition is. Risks: the network may rebuild some dangerous patterns well, so they are missed. Also, recordings from a new machine may have large errors although the patient is healthy. Further points that earn marks: hidden abnormal cases in the training data, and the need for a doctor to check the alarms.

## Sources

- [S801] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 14, 2016
- [S802] Alain and Bengio, what regularised autoencoders learn, 2012
- [S803] Vincent and others, stacked denoising autoencoders, 2010
- [S804] Gong and others, memory-augmented autoencoder, 2019
- [S805] He and others, masked autoencoders, 2021
- [S806] Baur and others, autoencoders for brain scans, 2020
- [S807] Schreyer and others, accounting data, 2017
- [S808] Rombach and others, latent diffusion models, 2022
- [S824] PyTorch 2.16, documentation text of the loss functions
- Data: [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
