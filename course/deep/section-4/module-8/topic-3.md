# Topic 3: Generative adversarial networks

## What you will learn

By the end of this topic you can:

- explain how two networks with opposite goals can learn to generate data
- derive the best possible discriminator, and say what the generator then minimises
- choose a loss that still teaches the generator when it is losing
- recognise circling, mode collapse and a silent discriminator, and steady the training with a gradient penalty
- build a network that draws a digit on request, and test whether it obeys

**What you need first:** binary cross-entropy from Module 2, Topic 1, Adam from Module 3, Topic 4, and the KL divergence from Topic 2 of this module.

## The idea in plain words

A variational autoencoder compares its output with the input, pixel by pixel. This leads to averages, and averages look blurred. Suppose we had a judge instead, who only asks: "Does this look real?" A blurred picture would fail at once.

Nobody can write down the rules of such a judge. So we train one. A **generative adversarial network**, or GAN, consists of two networks. The **generator** turns random numbers into an example. The **discriminator** sees real and generated examples and learns to tell them apart. The generator learns from the discriminator's judgement how to be taken for real. As one gets better, the task of the other gets harder.

**An everyday comparison.** Think of a trainee cook and a taster. The cook never sees the original recipe. The taster knows the original dish and says which plate is the copy. If the taster can also say *what* gives the copy away, the cook can improve.

**Where the comparison stops being true.** The taster has years of experience, while the discriminator starts as ignorant as the generator. And the "what gives it away" is not said in words. It is a gradient: the direction in which each pixel should change to look more real.

## Formal definition

:::definition Generator
The **generator** *G* is a network that turns a random vector **z**, drawn from a fixed distribution such as the standard normal one, into an example *G*(**z**). The distribution of its outputs is written *p_g*.
:::

:::definition Discriminator
The **discriminator** *D* is a network that gives, for an example **x**, an estimate *D*(**x**) between 0 and 1 of the chance that **x** is real and not generated.
:::

:::formula The game
**min_G max_D V(D, G) = E_x[ln D(x)] + E_z[ln(1 − D(G(z)))]**

- E_x: the average over real examples **x**, with density *p*(**x**)
- E_z: the average over random vectors **z**
- *D* wants *V* large: *D*(**x**) near 1 for real examples, *D*(*G*(**z**)) near 0
- *G* wants *V* small: *D*(*G*(**z**)) near 1
:::

:::definition Mode collapse
**Mode collapse** means that the generator gives only a few kinds of output, although the data contain many. A **mode** is a peak of the distribution, that is, one common kind of example.
:::

:::definition Conditional GAN
In a **conditional GAN**, extra information **c**, such as a label, is given to both networks. The generator draws from *p_g*(**x** | **c**), and the discriminator judges the pair (**x**, **c**).
:::

The game was introduced by Goodfellow and others in 2014 [S818], and the conditional form in the same year [S823]. The definitions follow Goodfellow's later tutorial [S819].

## How it works

### Two networks in a contest

![Flow diagram. Noise z enters the generator G, which gives G of z. Real examples and generated examples enter the discriminator D, which gives the chance of real. A dashed arrow carries the gradient from the discriminator back to the generator.](images/topic-3-flow.svg)

*What to notice: the generator never sees a real example. All it learns about them comes through the discriminator's gradient.*

Training alternates between two steps:

1. **Discriminator step.** Take a batch of real and a batch of generated examples. Improve *D* as an ordinary classifier with the targets 1 and 0. Keep *G* fixed.
2. **Generator step.** Generate a new batch, pass it through *D*, and change the weights of *G* so that *D* answers "real" more often. Keep *D* fixed.

**What would a perfect discriminator say?** Fix *G*. Write *V* as one integral: ∫ [*p*(**x**) ln *D*(**x**) + *p_g*(**x**) ln(1 − *D*(**x**))] d**x**. We may choose *D* separately at each **x**. The slope of *a* ln *D* + *b* ln(1 − *D*) is *a*/*D* − *b*/(1 − *D*). It is zero at *D* = *a*/(*a* + *b*). So:

:::formula The best discriminator
**D\*(x) = p(x) / (p(x) + p_g(x))**

- *p*(**x**): density of the real data at **x**
- *p_g*(**x**): density of the generated data at **x**
:::

The discriminator thus estimates a **ratio of two densities** without knowing either. That is what makes the method work: for a neural generator, *p_g* cannot be computed.

**What does the generator then minimise?** Put *D*\* into *V*. With the mixture *m* = ½(*p* + *p_g*), we have *D*\* = *p*/(2*m*), so

*V*(*D*\*, *G*) = E_x[ln (*p*/2*m*)] + E_g[ln (*p_g*/2*m*)] = −ln 4 + KL(*p* ‖ *m*) + KL(*p_g* ‖ *m*)

:::formula Jensen-Shannon divergence
**JS(p, p_g) = ½ KL(p ‖ m) + ½ KL(p_g ‖ m), and V(D\*, G) = −ln 4 + 2 JS(p, p_g)**

- *m* = ½(*p* + *p_g*): the average of the two densities
- JS is 0 only if *p* = *p_g*, and never larger than ln 2
:::

So the best generator copies the data distribution, and then *D*\* = ½ everywhere: the discriminator can only guess [S818].

This proof assumes a perfect discriminator at every step, and it changes distributions directly, not weights. Real training has neither. It shows where the balance lies, not that training arrives there.

### Training trouble

**Trouble 1: no signal for a losing generator.** At the start, generated examples are easy to spot, and *D*(*G*(**z**)) is near 0. Let *o* be the output of *D* before the sigmoid, so that *D* = σ(*o*). The slope of ln(1 − *D*) with respect to *o* is −*D*, which is then almost 0. The generator is told that it is bad, but hardly how to improve. The usual way out is to minimise −ln *D*(*G*(**z**)) instead, called the **non-saturating loss** [S819]. Its slope is −(1 − *D*), which is close to −1 just when help is needed.

![Line graph of the size of the slope against the discriminator's answer from 0 to 1. For the loss minus ln D the size falls from 1 to 0. For the loss ln of 1 minus D it rises from 0 to 1. The area below 0.1 is marked as the start of training.](images/topic-3-signal.svg)

*What to notice: both losses want the same thing, but in the yellow area only the blue one gives a strong signal.*

**Trouble 2: circling.** An ordinary loss has a floor, and gradient descent goes down to it. A game has none: when one player moves, the ground changes for the other. The smallest example is *V*(*x*, *y*) = *xy*, where *x* wants *V* small and *y* wants it large. The balance is at (0, 0). With gradient steps of size η, both at the same time:

*x*′ = *x* − η*y* and *y*′ = *y* + η*x*, so *x*′² + *y*′² = (1 + η²)(*x*² + *y*²)

Each step moves *away* from the balance. Now add a penalty (γ/2)*y*² for the second player. For very small steps, the motion follows a matrix with the characteristic equation λ² + γλ + 1 = 0. Both solutions have a negative real part when γ > 0, so the path spirals inwards.

![Two paths starting at the point 1, 0. Without a penalty the path spirals outwards to a distance of more than 2. With a penalty on y it spirals into the centre.](images/topic-3-spiral.svg)

*What to notice: a smaller learning rate would only slow the left spiral down. The penalty changes its direction.*

In a real GAN the matching remedy is a penalty on the slope of the discriminator:

:::formula Gradient penalty on real examples
**R₁ = (γ/2) E_x[‖∇ₓ o(x)‖²]**

- *o*(**x**): the discriminator's output before the sigmoid
- ∇ₓ: the gradient with respect to the **input**, not the weights
- γ: the strength, a setting; R₁ is added to the discriminator's loss
:::

Mescheder and others showed by a simple counterexample that plain GAN training need not converge, and proved that training with such penalties, centred at zero, converges near the balance [S821]. "Near" matters: the proof says nothing about a start far away.

**Trouble 3: mode collapse.** Nothing in the generator's loss asks for variety. Each generated example is judged alone. If one kind of output fools the discriminator, the generator may produce only that. Then the discriminator learns to reject it, and the generator moves to the next kind. In the next picture the data form eight groups. The two rows start from the same weights. The only setting that differs is how fast the discriminator learns.

![Eight small plots in two rows, with circles for the eight groups of real data. In the balanced run the generated points reach all eight groups at steps 600 to 2400 and gather there more and more. With a slower discriminator the points form one clump near a single group, and this group changes from step to step.](images/topic-3-ring.svg)

*What to notice: in this lower run the clump wanders from group to group. The generator is always chasing the weak point of a discriminator that is too slow.*

**Trouble 4: the distance itself.** Suppose all real data sit at the point 0, and all generated data at the point θ. For θ ≠ 0 the two never overlap, and JS = ln 2 whether θ is 5 or 0.01. A constant has no slope, so a perfect discriminator gives no direction. The **Wasserstein distance** is the smallest average distance over which one distribution must be moved to become the other. Here it is |θ|, and it falls steadily as θ approaches 0. A **Wasserstein GAN** estimates this distance with a discriminator whose slope is limited. Its authors report more stable learning, and a loss curve that tells you something about progress [S820]. In an ordinary GAN it does not: the losses show who is winning, not how good the pictures are.

| Remedy | What it does | Price |
|---|---|---|
| Non-saturating loss | Strong signal for a weak generator | The neat link with JS is lost |
| Gradient penalty R₁ | Damps the circling | A second derivative at each step |
| **Spectral normalisation** | Divides each weight matrix of *D* by its largest stretching factor | Very cheap [S822]; limits what *D* can express |
| Wasserstein loss | A useful distance without overlap | Needs a limited slope; does not always converge [S821] |
| Batch comparison | *D* sees how alike the examples of a batch are [S819] | Examples are no longer judged alone |
| One-sided label smoothing | Target 0.9 instead of 1 for real examples [S819] | *D* no longer aims at the ratio above |

### Conditional generation

An ordinary GAN decides by itself what it draws. Often we want to choose: a digit 7, a street at night, a lesion of a certain type. The recipe is simple. Give the condition **c** to *both* networks. For a label, append its one-hot vector to the input.

Why must the discriminator see it too? If it judges only whether a picture looks real, the generator is free to ignore the request. A perfect 3 is a real-looking picture, also when a 7 was asked for. If the discriminator judges the pair, a 3 with the label 7 never occurs in the real data and is easy to reject. The best discriminator then compares *p*(**x**, **c**) with *p_g*(**x**, **c**), so the balance is reached only when every condition has the right distribution.

![Grid of generated 8 by 8 digits with five rows and a column for each label from 0 to 9. Almost every picture shows the requested digit, with differences in shape and thickness within each column. Two of the fours are hard to read.](images/topic-3-digits.svg)

*What to notice: look down a column to judge variety, and across a row to judge obedience. Not every picture succeeds.*

Labels help even apart from control. Goodfellow's tutorial notes that using labels in almost any form improves how samples look, and warns that models with labels should only be compared with other models that use them [S819].

**A comparison of the generators so far**

| | VAE | GAN |
|---|---|---|
| Learns from | A bound on the likelihood | A second network |
| Typical flaw | Soft samples | Missing kinds of samples, unstable training |
| Encoder included | Yes | No |
| Likelihood of an example | Can be estimated | Not available |
| Drawing a sample | One pass | One pass |

**Open problems.**

- **Does it converge?** Proofs exist close to the balance or for idealised players. A general guarantee for large networks does not exist.
- **Is the craft still needed?** For years, GANs relied on many small tricks. A recent study combines a loss that compares real with generated examples directly, and gradient penalties, and can prove local convergence. It then drops the tricks, and reports better results than a well-known older GAN on several datasets [S825]. Whether this holds for much larger and more varied data is still being tested.
- **When to stop.** Without a likelihood or a loss that falls, quality has to be measured in other ways. Topic 5 is about them.

## Examples

:::example 1. By hand: reading a discriminator
At some point the real density is 0.3 and the generated density is 0.1. The best answer is *D*\* = 0.3/(0.3 + 0.1) = **0.75**. The other way round, an answer of 0.2 means *p*/*p_g* = 0.2/0.8 = ¼: the generator produces such examples four times as often as it should.
:::

:::example 2. By hand: the value of the game
Three outcomes A, B and C. Real data: (½, ½, 0). Generator: (0, ½, ½). The best discriminator answers 1, ½ and 0. So *V* = ½ ln 1 + ½ ln ½ + ½ ln ½ + ½ ln 1 = −ln 2 = −0.693. By the formula, *m* = (¼, ½, ¼) and KL(*p* ‖ *m*) = ½ ln 2 + ½ ln 1 = 0.347, and the same for the generator. So JS = 0.347, and −ln 4 + 2 × 0.347 = −1.386 + 0.693 = **−0.693**. Both ways agree.
:::

:::example 3. In between: how fast the circle grows
In the game *xy* with η = 0.1, each step multiplies the distance from the balance by √1.01 = 1.005. After 160 steps this is 1.01⁸⁰ = **2.2**. With η = 0.01 and 1,600 steps, which is the same total way, the factor is only 1.0001⁸⁰⁰ = 1.08. Small steps circle nearly in place, but they do not arrive.
:::

:::example 4. Realistic: more pictures of a rare finding
A clinic has 60 pictures of one finding and 65 of another. A conditional GAN is trained on them, and draws more examples of each. The classifier is trained on real and generated pictures together. The honest test uses real pictures of *other* patients. The GAN must not have seen those patients either, or the test is spoiled by data leakage.
:::

## Real-world use

:::realworld Medicine: liver lesions
With only **182** lesions from CT scans, Frid-Adar and others compared ordinary augmentation with added GAN pictures. The share of lesions found rose from **78.6%** to **85.7%**, and specificity from 88.4% to 92.4% [S826]. The dataset is very small, so the exact gain is uncertain. It is a reason to test the idea, not a promise.
:::

:::realworld Finance: artificial price series
Real markets show calm weeks and wild weeks in clusters. Quant GANs generate price series with such clusters, and with other known patterns of real series [S827]. Series like these are used to test trading or risk rules on more than the one history that really happened. They can only contain what the past has shown.
:::

:::realworld Tech: a made-up photo service
Imagine a service that enlarges small product photos. Trained with squared error alone, it gives smooth, blurred cloth. With an added discriminator the cloth gets a sharp, believable weave. But the threads are invented. For a shop this may be acceptable. For a number plate or a medical scan, an invented detail is a false statement.
:::

:::realworld Research: one pass is fast
A GAN draws a sample in a single pass through the generator, while the diffusion models of Topic 4 usually need many. This speed is one reason why researchers return to GANs and to discriminators as extra judges [S825].
:::

## Code

### Eight groups on a ring

```python
import math, numpy as np, torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
angle = torch.arange(8) * math.pi / 4
CENTRES = 2 * torch.stack([angle.cos(), angle.sin()], 1)
def real(n):
    return CENTRES[torch.randint(0, 8, (n,))] + 0.05 * torch.randn(n, 2)

def mlp(d_in, d_out, h=64, *end):
    return nn.Sequential(nn.Linear(d_in, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2),
                         nn.Linear(h, d_out), *end)

def train_ring(lr_d=1e-3, lr_g=1e-3, steps=1500, report=500, seed=0):
    torch.manual_seed(seed)
    G, D = mlp(4, 2), mlp(2, 1)                               # D gives o, before the sigmoid
    opt_g = torch.optim.Adam(G.parameters(), lr_g, betas=(0.5, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), lr_d, betas=(0.5, 0.99))
    history = []
    for step in range(1, steps + 1):
        fake = G(torch.randn(128, 4)).detach()                # no gradient into G here
        loss_d = F.softplus(-D(real(128))).mean() + F.softplus(D(fake)).mean()
        opt_d.zero_grad(); loss_d.backward(); opt_d.step()
        loss_g = F.softplus(-D(G(torch.randn(128, 4)))).mean()
        opt_g.zero_grad(); loss_g.backward(); opt_g.step()
        if step % report == 0:
            x = G(torch.randn(1000, 4)).detach()
            d, group = torch.cdist(x, CENTRES).min(1)
            groups = (torch.bincount(group[d < 0.3], minlength=8) > 20).sum().item()
            history.append(groups)
    print(f"lr_d {lr_d}  seed {seed}  groups reached {history} of 8   last losses D {loss_d.item():.2f}  G {loss_g.item():.2f}")
    return G, D

G, D = train_ring()
for seed in (0, 1, 2):
    train_ring(lr_d=2e-4, seed=seed)
```

Output:

```text
lr_d 0.001  seed 0  groups reached [7, 8, 8] of 8   last losses D 1.13  G 1.09
lr_d 0.0002  seed 0  groups reached [1, 3, 8] of 8   last losses D 1.36  G 0.71
lr_d 0.0002  seed 1  groups reached [2, 0, 2] of 8   last losses D 1.42  G 0.66
lr_d 0.0002  seed 2  groups reached [2, 0, 2] of 8   last losses D 1.38  G 0.66
```

- `softplus(a)` is ln(1 + eᵃ). It gives both parts of the loss: −ln σ(*o*) = softplus(−*o*), and −ln(1 − σ(*o*)) = softplus(*o*).
- `.detach()` cuts the generator out of the discriminator step.
- In the generator step, gradients also flow into *D*. They are not used, and `opt_d.zero_grad()` removes them before the next discriminator step.

For comparison: a discriminator that can only guess has the loss 2 ln 2 = 1.39, and the generator's loss is then ln 2 = 0.69. The last losses of the slow runs lie close to these values, which looks like the ideal balance, although two of the three generators have collapsed.

The list shows the groups reached after 500, 1,000 and 1,500 steps. With a slow discriminator, seed 0 starts collapsed and recovers, while seeds 1 and 2 stay collapsed. A single run of a GAN proves little: **always repeat with several seeds**.

**The settings of our GAN**

| Setting | Meaning | Here | What changes |
|---|---|---|---|
| `lr_d`, `lr_g` | Learning rates of the two networks | 0.001 each | Their *ratio* decides who leads. With a slow *D*, two of three runs above stayed collapsed |
| `betas[0]` | Momentum in Adam | 0.5, default 0.9 | Old directions mislead in a game that keeps changing, so it is often lowered |
| length of **z** | Random numbers for each example | 4 | Too few cannot cover all the ways in which the data vary |
| steps of *D* per step of *G* | How well *D* keeps up | 1 | More makes *D* closer to *D*\*, and costs time |
| `gamma` (below) | Strength of R₁ | 1.0 | 0: no damping. Very large: *D* becomes flat and teaches little |

The same loss can be written with PyTorch's own function:

```python
o = torch.tensor([2.0, -1.0])
one, zero = torch.ones(2), torch.zeros(2)
print(F.softplus(-o).mean().item(), F.binary_cross_entropy_with_logits(o, one).item())
print(F.softplus(o).mean().item(), F.binary_cross_entropy_with_logits(o, zero).item())
```

Output:

```text
0.7200947999954224 0.7200948596000671
1.220094919204712 1.220094919204712
```

**The settings of `F.binary_cross_entropy_with_logits`** [S824]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `input` | Values **before** the sigmoid | Must be given | Passing values after a sigmoid gives a wrong loss without an error |
| `target` | Values from 0 to 1, same shape | Must be given | 0.9 for real examples is one-sided label smoothing |
| `weight` | Factor for each example | `None` | Some examples count more |
| `reduction` | `'mean'`, `'sum'`, `'none'` | `'mean'` | One number or one for each example |
| `pos_weight` | Factor for the target 1 | `None` | Real examples count more or less |

### A silent and a speaking loss

We take a fresh generator, train only the discriminator, and measure the gradient that each loss sends to the generator.

```python
torch.manual_seed(0)
G0, D0 = mlp(4, 2), mlp(2, 1)
opt = torch.optim.Adam(D0.parameters(), 1e-3)
z = torch.randn(512, 4)
def size(loss):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, G0.parameters(), retain_graph=True)]).norm().item()
for step in range(601):
    if step in (0, 200, 600):
        o = D0(G0(z))
        print(f"D trained {step:3d} steps: D(fake) {o.sigmoid().mean():.3f}   gradient ln(1-D): {size(-F.softplus(o).mean()):.4f}"
              f"   gradient -ln D: {size(F.softplus(-o).mean()):.4f}")
    loss = F.softplus(-D0(real(128))).mean() + F.softplus(D0(G0(torch.randn(128, 4)).detach())).mean()
    opt.zero_grad(); loss.backward(); opt.step()
```

Output:

```text
D trained   0 steps: D(fake) 0.532   gradient ln(1-D): 0.0139   gradient -ln D: 0.0122
D trained 200 steps: D(fake) 0.005   gradient ln(1-D): 0.0126   gradient -ln D: 1.9493
D trained 600 steps: D(fake) 0.000   gradient ln(1-D): 0.0017   gradient -ln D: 2.7106
```

After 600 steps the discriminator is sure of itself. The gradient of the first loss has almost vanished, while that of the second is more than 1,000 times as large.

### The game *xy*

```python
def play(gamma, eta=0.1, steps=160):
    x, y = 1.0, 0.0
    for _ in range(steps):
        x, y = x - eta * y, y + eta * (x - gamma * y)
    return math.hypot(x, y)
for gamma in (0.0, 0.2, 0.6):
    print(f"penalty {gamma}: distance from the balance {play(gamma):.3f}")
print("small steps, no penalty:", round(play(0.0, eta=0.01, steps=1600), 3))
```

Output:

```text
penalty 0.0: distance from the balance 2.217
penalty 0.2: distance from the balance 0.461
penalty 0.6: distance from the balance 0.016
small steps, no penalty: 1.083
```

### Digits on request

```python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
referee = LogisticRegression(max_iter=2000).fit(Xtr, ytr)      # trained on real digits only

def train_digits(gamma=1.0, label_for_d=True, steps=2000):
    torch.manual_seed(0)
    G, D = mlp(16 + 10, 64, 128, nn.Sigmoid()), mlp(64 + 10, 1, 128)
    opt_g = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.99))
    hot = lambda c: F.one_hot(c, 10).float()
    draw = lambda c: G(torch.cat([torch.randn(len(c), 16), hot(c)], 1))
    judge = lambda x, c: D(torch.cat([x, hot(c) * label_for_d], 1))
    for _ in range(steps):
        i = torch.randint(0, len(Xtr), (128,))
        x, c = Xtr[i].requires_grad_(), ytr[i]
        o = judge(x, c)
        loss = F.softplus(-o).mean() + F.softplus(judge(draw(c).detach(), c)).mean()
        if gamma > 0:
            slope = torch.autograd.grad(o.sum(), x, create_graph=True)[0]
            loss = loss + gamma / 2 * slope.pow(2).sum(1).mean()
        opt_d.zero_grad(); loss.backward(); opt_d.step()
        c = torch.randint(0, 10, (128,))
        loss = F.softplus(-judge(draw(c), c)).mean()
        opt_g.zero_grad(); loss.backward(); opt_g.step()
    return draw

def test(draw):
    with torch.no_grad():
        c = torch.arange(10).repeat(200); x = draw(c)
    obeys = (torch.tensor(referee.predict(x)) == c).float().mean()
    variety = np.mean([(x[c == k].var(0).sum() / Xtr[ytr == k].var(0).sum()).item() for k in range(10)])
    useful = LogisticRegression(max_iter=1000).fit(x, c).score(Xte, yte)
    return f"obeys {obeys:.1%}   variety {variety:.2f}   classifier trained on it {useful:.1%}"

print(f"referee on real test digits {referee.score(Xte, yte):.1%}")
draw = train_digits()
print("with penalty        ", test(draw))
print("without penalty     ", test(train_digits(gamma=0.0)))
print("D not told the label", test(train_digits(label_for_d=False, steps=1000)))
```

Output:

```text
referee on real test digits 96.9%
with penalty         obeys 95.8%   variety 0.90   classifier trained on it 92.7%
without penalty      obeys 96.0%   variety 0.57   classifier trained on it 83.3%
D not told the label obeys 9.3%   variety 1.59   classifier trained on it 5.6%
```

- `create_graph=True` keeps the calculation of the slope, so that the penalty itself can be differentiated.
- **Obeys** is the share of generated digits that the referee reads as the requested label.
- **Variety** is the pixel variance inside each class, divided by that of real digits. A value well below 1 is a sign of partial collapse.
- The last number trains a new classifier on generated digits only, and tests it on *real* ones. It falls if the pictures are wrong or too much alike.

The penalty hardly changes obedience, but it clearly improves variety. If the discriminator is not told the label, obedience drops to about 9%, no better than chance. The generator then draws digits, but not the ones you asked for.

Even the best generated set trains a weaker classifier than the real digits do. The generator learned from the same 1,347 pictures, so it cannot add knowledge that is not in them.

### Common errors and how to fix them

```python
fake = G(torch.randn(8, 4))
F.softplus(D(fake)).mean().backward()
F.softplus(-D(fake)).mean().backward()  # error
```

Output:

```text
RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
```

The first `backward` has already used up the part of the graph inside *G*. Use `fake.detach()` in the discriminator step, and compute a new pass for the generator.

```python
F.binary_cross_entropy(torch.tensor([2.3, -0.4]), torch.ones(2))  # error
```

Output:

```text
RuntimeError: all elements of input should be between 0 and 1
```

This function wants values after the sigmoid. For raw outputs use the version with `_with_logits`.

```python
x = real(4)
torch.autograd.grad(D(x).sum(), x)  # error
```

Output:

```text
RuntimeError: One of the differentiated Tensors does not require grad
```

For a penalty on the slope, the input must take part in the gradient. Call `x.requires_grad_()` before the forward pass.

### Practice examples

**Practice 1.** Check example 2 with a few lines.

```python
p, g = np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5])
m = (p + g) / 2
kl = lambda a, b: sum(ai * math.log(ai / bi) for ai, bi in zip(a, b) if ai > 0)
js = (kl(p, m) + kl(g, m)) / 2
print("JS", round(js, 3), "value of the game", round(-math.log(4) + 2 * js, 3))
```

Output:

```text
JS 0.347 value of the game -0.693
```

**Practice 2.** What does the trained ring discriminator say at the centre of a real group, and halfway between two groups?

```python
between = (CENTRES + CENTRES.roll(-1, 0)) / 2
print("in the groups ", D(CENTRES).sigmoid().detach().squeeze().numpy().round(2))
print("between groups", D(between).sigmoid().detach().squeeze().numpy().round(2))
```

Output:

```text
in the groups  [0.66 0.63 0.59 0.45 0.74 0.63 0.65 0.61]
between groups [0.1  0.12 0.06 0.07 0.06 0.17 0.09 0.08]
```

Between the groups the discriminator answers about 0.1. By the formula, the generator is still far too active there. This is the signal that pushes its points towards the groups.

**Practice 3.** Two points as distributions: real data at 0, generated data at θ. Compare the two distances.

```python
for theta in (5.0, 1.0, 0.01, 0.0):
    js = 0.0 if theta == 0 else math.log(2)
    print(f"θ = {theta:4}: JS {js:.3f}   Wasserstein {abs(theta):.2f}")
```

Output:

```text
θ =  5.0: JS 0.693   Wasserstein 5.00
θ =  1.0: JS 0.693   Wasserstein 1.00
θ = 0.01: JS 0.693   Wasserstein 0.01
θ =  0.0: JS 0.000   Wasserstein 0.00
```

**Practice 4.** Spectral normalisation divides a weight matrix by its largest stretching factor.

```python
torch.manual_seed(0)
layer = nn.Linear(20, 20, bias=False)
before = torch.linalg.matrix_norm(layer.weight, 2).item()
layer = nn.utils.parametrizations.spectral_norm(layer, n_power_iterations=20)
after = torch.linalg.matrix_norm(layer.weight, 2).item()
print(f"largest stretching factor before {before:.2f}, after {after:.2f}")
```

Output:

```text
largest stretching factor before 1.10, after 1.00
```

**Practice 5.** Is the generator only repeating training pictures? Compare the distance to the nearest training picture with that of real test digits.

```python
with torch.no_grad():
    x = draw(yte)
near = lambda a: torch.cdist(a, Xtr).min(1).values
print(f"generated: average {near(x).mean():.2f}, smallest {near(x).min():.2f}")
print(f"real test: average {near(Xte).mean():.2f}, smallest {near(Xte).min():.2f}")
```

Output:

```text
generated: average 1.26, smallest 0.71
real test: average 1.08, smallest 0.50
```

The generated digits are no closer to the training pictures than new real digits are, so this generator does not copy. Copies would have distances near 0. This test finds exact copies only, not a slightly changed one.

## Common mistakes

:::warning Judging progress by the losses
Two falling losses are not to be expected, and a steady loss does not mean steady quality. Look at samples from a fixed set of **z**, and measure variety.
:::

:::warning Forgetting to detach
Without `.detach()`, the discriminator step also fills the generator's gradients with the wrong goal. If you clear them later, it only costs time. If you do not, the generator is pushed in the wrong direction.
:::

:::warning Showing the condition to one network only
A generator that is told the label, with a discriminator that is not, has no reason to obey.
:::

:::warning Looking only at the best samples
A few beautiful pictures can come from a collapsed generator. Show an unselected batch.
:::

:::warning Treating generated data as new evidence
A thousand generated patients from a hundred real ones are still the evidence of a hundred. Never use generated examples in the test set.
:::

## Key points

:::key The game
The discriminator learns to tell real from generated, the generator learns to be taken for real. At the ideal balance *p_g* = *p* and *D* = ½.
:::

:::key The best discriminator is a ratio
*D*\* = *p*/(*p* + *p_g*). With it, the original game minimises the Jensen-Shannon divergence.
:::

:::key Use the non-saturating loss
Minimise −ln *D*(*G*(**z**)). It gives a strong signal when the generator is losing.
:::

:::key A game can circle
Gradient steps in a game may move away from the balance. A penalty on the discriminator's slope damps this.
:::

:::key Check for collapse and obedience
Losses show neither. Count kinds, measure variance inside classes, and test on real data.
:::

## Exam practice

**Short questions**

1. *What is the best discriminator for fixed p and p_g? Compute its answer where p = 0.02 and p_g = 0.08.* (3 marks)

   **Model answer:** *D*\*(**x**) = *p*(**x**)/(*p*(**x**) + *p_g*(**x**)). Here it is 0.02/0.10 = 0.2.

2. *Why is −ln D(G(z)) preferred to ln(1 − D(G(z))) for the generator?* (3 marks)

   **Model answer:** Early in training *D*(*G*(**z**)) is close to 0. The slope of ln(1 − *D*) with respect to the output before the sigmoid is −*D*, so it almost vanishes. The slope of −ln *D* is −(1 − *D*), close to −1. The generator then gets a strong signal. Both push *D*(*G*(**z**)) up.

3. *A GAN trained on photos of ten kinds of animal draws only cats, all convincing. Name the problem, and say why the generator's loss does not prevent it.* (3 marks)

   **Model answer:** This is mode collapse. The loss judges each generated picture alone and only asks whether it looks real. Convincing cats satisfy it, and nothing in it rewards variety.

4. *In a conditional GAN, why does the discriminator need the label?* (2 marks)

   **Model answer:** Only then can it reject a realistic picture that does not fit its label. Without the label, the generator is not punished for ignoring the request.

**Long questions**

5. *Show that with the best discriminator the game has the value −ln 4 + 2 JS(p, p_g). What does this say about the solution, and what does it not say about training?* (10 marks)

   **Model answer:** For fixed *G*, *V* = ∫ [*p* ln *D* + *p_g* ln(1 − *D*)] d**x**. At each point the slope *p*/*D* − *p_g*/(1 − *D*) is zero for *D*\* = *p*/(*p* + *p_g*), and this is a maximum because both logarithms curve downwards. With *m* = ½(*p* + *p_g*), *D*\* = *p*/(2*m*) and 1 − *D*\* = *p_g*/(2*m*). So *V* = E_p[ln(*p*/*m*) − ln 2] + E_g[ln(*p_g*/*m*) − ln 2] = −ln 4 + KL(*p* ‖ *m*) + KL(*p_g* ‖ *m*) = −ln 4 + 2 JS. Since JS is at least 0 and is 0 only for equal distributions, the lowest value −ln 4 is reached exactly for *p_g* = *p*, where *D*\* = ½. It does not say that training gets there. The proof assumes a perfect discriminator for each generator and free choice of distributions. In practice both networks change by small gradient steps, have limited capacity and see batches. They can circle or collapse. If the distributions do not overlap, JS is constant at ln 2 and gives no direction.

6. *A bank wants to use a GAN to create artificial fraud cases, because it has only 300 real ones. Give advice on training, testing and risks.* (10 marks)

   **Model answer:** First set aside real cases for testing, divided by customer and by time, before anything is trained. Train a conditional GAN on the training part, with the type of transaction as the condition for both networks. Use the non-saturating loss and a gradient penalty, because the set is small and the discriminator can memorise it. Follow samples from fixed random vectors, the variety inside each type, and the distance to the nearest training case. Test usefulness directly: train the fraud detector with and without generated cases, repeat with several seeds, and compare on the real test cases, at the threshold that will be used. Compare also with simple methods such as class weights or repeating the real cases. Risks: mode collapse gives many copies of a few patterns; the GAN cannot invent new kinds of fraud; generated cases may be close to a real customer, which is a privacy problem; and errors in the 300 cases are multiplied. If the gain is not larger than the differences between seeds, the simple method should be used.

## Sources

- [S818] Goodfellow and others, "Generative Adversarial Networks", 2014
- [S819] Goodfellow, NIPS 2016 tutorial on GANs, 2016
- [S820] Arjovsky and others, "Wasserstein GAN", 2017
- [S821] Mescheder and others, which GAN training methods converge, 2018
- [S822] Miyato and others, spectral normalisation, 2018
- [S823] Mirza and Osindero, conditional GANs, 2014
- [S824] PyTorch 2.16, documentation text of the loss functions
- [S825] Huang and others, a modern GAN baseline, 2024
- [S826] Frid-Adar and others, liver lesions, 2018
- [S827] Wiese and others, Quant GANs, 2019
- Data: [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
