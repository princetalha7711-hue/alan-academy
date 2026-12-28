# Topic 4: Diffusion models

## What you will learn

By the end of this topic you can:

- describe the noising process, and jump to any step with one formula
- derive the training goal from the variational bound, and say which factor is left out in practice
- build and train a diffusion model, and sample from it
- steer the result with guidance, and measure what this costs in variety
- sample in 10 or 20 steps instead of 200, and explain why this works without new training
- explain why a perfect score on the training goal would make the model useless

**What you need first:** the formula for the best denoiser from Topic 1, the ELBO and the KL divergence from Topic 2, and conditional generation from Topic 3.

## The idea in plain words

Making a picture out of nothing in one go is hard. Destroying one is easy: add a little noise, again and again, until only noise is left. A diffusion model learns to undo one small step of this destruction. To create something new, it starts from pure noise and removes noise step by step.

Each step is a simple task: "Here is a slightly noisy picture. Which part of it is noise?" That is a problem with a known answer, because we added the noise ourselves. So there is no contest between two networks as in Topic 3. There is one network, one squared error, and training is calm.

**An everyday comparison.** Drop ink into a glass of water. After a while the ink is everywhere, and nobody can see where the drop fell. If you could film it, and learn for each moment which way the ink has just moved, you could run the film backwards.

**Where the comparison stops being true.** Running the film backwards would give back the same drop. A diffusion model starts from *new* noise each time and ends at a new example. It does not recover a picture that was there before. There was none.

## Formal definition

:::definition Diffusion model
A **diffusion model** is a generative model with two processes. The fixed **forward process** adds noise to data in *T* small steps until almost nothing but noise remains. The learned **reverse process** starts from noise and removes it step by step.
:::

:::formula One forward step
**xₜ = √αₜ · xₜ₋₁ + √βₜ · ε**

- **x**₀: a real example; **x**ₜ: the same example after *t* steps
- βₜ: the variance of the noise added in step *t*, a small number that we choose
- αₜ = 1 − βₜ
- **ε**: fresh noise, each entry normal with average 0 and variance 1
:::

:::definition Noise schedule
The **noise schedule** is the list β₁, …, β_T. It decides how fast the data disappear.
:::

:::formula The jump to step t
**xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε**

- ᾱₜ = α₁α₂…αₜ: the product of all α up to step *t* (read "alpha bar")
- √ᾱₜ: how much of the example is left
- √(1 − ᾱₜ): how much noise is in the mixture
:::

:::formula The training goal
**L = E [ ‖ε − ε_θ(xₜ, t)‖² ]**

- ε_θ: the network with weights θ. It sees **x**ₜ and the step number, and guesses the noise
- E: the average over real examples **x**₀, random steps *t* from 1 to *T*, and random noise **ε**
:::

These follow Ho, Jain and Abbeel, who call the method a **denoising diffusion probabilistic model**, or **DDPM** [S851]. They used *T* = **1,000** steps, with β rising in a straight line from 0.0001 to 0.02 [S851].

## How it works

### Adding and removing noise

![Two rows of five scatter plots. Top row, left to right: two crescents of points dissolve into one round cloud after 200 steps. Bottom row, right to left: a round cloud of new noise becomes two clean crescents. Rows look alike at each step.](images/topic-4-forward.svg)

*What to notice: read the top row from left to right and the bottom row from right to left. At each step, the two clouds have the same shape, although no point in the bottom row belongs to a real one.*

**Why the jump formula is true.** Take two steps:

**x**₂ = √α₂(√α₁**x**₀ + √β₁**ε**₁) + √β₂**ε**₂ = √(α₁α₂)**x**₀ + √(α₂β₁)**ε**₁ + √β₂**ε**₂

The two noise terms are independent and normal, so their sum is normal, and the variances add up: α₂β₁ + β₂ = α₂(1 − α₁) + 1 − α₂ = 1 − α₁α₂. That is the formula for *t* = 2. The same argument leads from each step to the next. So we never have to simulate the steps one by one during training.

**Why shrink the data?** Without the factor √αₜ, the variance would grow without end. With it, data that start with variance 1 keep variance ᾱₜ + (1 − ᾱₜ) = 1. The network sees inputs of the same size at every step.

**The way back.** If we know both **x**ₜ and **x**₀, the step before is a normal distribution that can be computed exactly [S851]:

:::formula One exact step back
**q(xₜ₋₁ | xₜ, x₀) = N(μ̃ₜ, β̃ₜ I)**

**μ̃ₜ = (1/√αₜ) · (xₜ − βₜ/√(1 − ᾱₜ) · ε)**

**β̃ₜ = βₜ · (1 − ᾱₜ₋₁)/(1 − ᾱₜ)**

- **ε**: the noise that is in **x**ₜ; here the jump formula was used to replace **x**₀
- β̃ₜ: the variance that remains, since many **x**ₜ₋₁ could have led to **x**ₜ
:::

When we generate, we do not know **ε**. The network supplies a guess. The sampler is this formula with ε_θ(**x**ₜ, *t*) in place of **ε**, followed by fresh noise with variance β̃ₜ. In the last step no noise is added [S851].

**Link with Topic 1.** There we proved that a good denoiser knows the score, the slope of the log density. The network ε_θ holds the same knowledge in another form. The jump formula describes a variable √ᾱₜ**x**₀ with noise of variance 1 − ᾱₜ. Put this into the formula of Topic 1, and you find:

:::formula Noise and score
**∇ ln pₜ(xₜ) = −E[ε | xₜ] / √(1 − ᾱₜ)**

- *p*ₜ: the density of the noisy data at step *t*
- E[**ε** | **x**ₜ]: the average noise that fits **x**ₜ, which is the best guess under squared error
:::

So removing noise means climbing towards places where noisy data are common. The whole method can be described in this language, with time running smoothly instead of in steps [S855].

### The training goal

Where does the squared error come from? A diffusion model is a deep relative of the VAE from Topic 2. The noisy versions **x**₁, …, **x**_T play the part of the code. The encoder is the forward process, and it has nothing to learn. The ELBO applies as before.

**Step 1.** The bound splits into one term for each step: the KL divergence between the exact step back *q*(**x**ₜ₋₁ | **x**ₜ, **x**₀) and the step *p*_θ(**x**ₜ₋₁ | **x**ₜ) that the network makes.

**Step 2.** Both are normal. If we give them the same fixed variance σₜ², the KL divergence is only a distance between averages: ‖**μ̃**ₜ − **μ**_θ‖² / (2σₜ²).

**Step 3.** Write both averages with the formula above. The terms with **x**ₜ cancel, and the noise is left:

:::formula One term of the bound
**βₜ² / (2σₜ² αₜ (1 − ᾱₜ)) · ‖ε − ε_θ(xₜ, t)‖²**

- σₜ²: the variance chosen for the reverse step, βₜ or β̃ₜ
- the fraction is a weight that depends only on *t*
:::

**Step 4.** Leave the weight out. The weight is very large for small *t*, where there is hardly any noise to find. Without it, training pays more attention to the noisier, harder steps. In the original paper, this gave better pictures, but a worse value of the log-likelihood [S851]. A learned variance later improved the likelihood while the pictures stayed good [S854].

This is a trade-off: the loss that is trained is no longer exactly the bound. "More probable data" and "better-looking samples" are different goals, as Topic 5 will show.

![Two line graphs over 200 steps. Left: the weight of the data falls from 1 to 0.08 while the weight of the noise rises from 0 to almost 1, crossing near step 74. Right: the loss of the trained network falls from about 1 at step 1 to almost 0 at step 200.](images/topic-4-schedule.svg)

*What to notice: at step 1 the noise is too faint to see, so the network cannot do better than an error of 1. At step 200 the input is the noise, so the task is trivial. The steps between teach the shape of the data.*

So the loss has no zero to aim at. Judge the training by its samples too.

**A disturbing fact about the goal.** We always train on a finite set of examples. For such a set, the best possible ε_θ can be written down without any training. It is a weighted average over the training examples. If you sample with this perfect solution, you get back the training examples and nothing else, as the code below shows. So a diffusion model creates something new only because the network does *not* reach the minimum. Its limited size and its smoothness fill the space between the examples in a sensible way.

:::warning Memorising is a real risk
From large public picture models, researchers extracted more than **1,000** training examples, among them photographs of individual people [S861].
:::

### Guidance

Often we want a particular kind of result: a certain digit, or a picture that fits a sentence. We can give the network the wish *c* as an extra input, as in Topic 3. In practice, the results often follow the wish too loosely. **Guidance** makes the wish count more.

**The idea comes from Bayes' rule.** It says *p*(**x** | *c*) ∝ *p*(**x**) · *p*(*c* | **x**). Take logarithms and slopes:

∇ ln *p*(**x** | *c*) = ∇ ln *p*(**x**) + ∇ ln *p*(*c* | **x**)

The last term points to where the wish is easiest to recognise. Multiply it by 1 + *w*, and the wish is weighted more. The term is also equal to a difference of two scores, with the wish and without. So no separate classifier is needed.

:::definition Classifier-free guidance
**Classifier-free guidance** uses one network that was trained both with and without the condition, and moves its answer further in the direction in which the condition changes it.
:::

:::formula Classifier-free guidance
**ε̂ = (1 + w) · ε_θ(xₜ, t, c) − w · ε_θ(xₜ, t, ∅)**

- *c*: the condition, for example a class
- ∅: the sign for "no condition"
- *w*: the guidance weight; 0 means the ordinary conditional model
:::

To train it, replace the label by ∅ in a part of the examples. Ho and Salimans tried shares of 0.1, 0.2 and 0.5, and found 0.5 worst [S853]. Many programs use the scale *s* = 1 + *w* instead, so check the convention before you copy a value.

![Four scatter plots of one crescent. Grey marks the real points. With w = minus 0.5 the generated points spread beyond the crescent. With w = 0 they cover it. With w = 3 they form a thin line and miss the left end. With w = 8 they miss more of it, and some lie below the crescent.](images/topic-4-guidance.svg)

*What to notice: the left end of this crescent lies near the other class. Guidance avoids it, although it is a perfectly good part of the shape.*

**What it costs.** Guidance favours examples that are easy to recognise. Unusual but correct ones disappear. In the authors' tests on ImageNet with 64 × 64 pixels, going from *w* = 0 to *w* = 4 raised a measure of clear, recognisable pictures from **53.7** to **260.2**. But the distance between generated and real pictures (FID, lower is better, see Topic 5) went from **1.80** to **26.22**. Its best value was at the small weight *w* = 0.1 [S853]. The authors warn that this loss of variety can hit groups that are already rare in the data [S853]. Guidance also needs two network calls for each step.

The next picture uses the same method on real digits.

![Three rows of ten small digits, 0 to 9. The first row, w = 0, is readable but the 5 and the 7 are grey and unclear. The second row, w = 2, from the same noise, is darker and clearer. The third row shows the nearest real digit to each in row two: similar, but not identical.](images/topic-4-digits.svg)

*What to notice: with guidance the unclear 5 and 7 become clear. The last row is a check for copying: the new digits resemble real ones, but the pixels differ.*

### Faster sampling

The original sampler calls the network once for each of 1,000 steps. In one comparison, 50,000 pictures of 32 × 32 pixels took about **20 hours**, against less than a minute for a GAN on the same hardware [S852].

**The key observation.** The training goal uses only the jump from **x**₀ to **x**ₜ. It never uses the single steps. So a network that is already trained fits *every* process with the same jumps, also one with far fewer steps [S852].

:::formula The DDIM step
**x̂₀ = (xₜ − √(1 − ᾱₜ) · ε_θ) / √ᾱₜ**

**xₛ = √ᾱₛ · x̂₀ + √(1 − ᾱₛ − σ²) · ε_θ + σ · z**

- **x̂**₀: the clean example that the network has in mind at this moment
- *s*: the next step to visit, any step earlier than *t*
- **z**: fresh noise; σ = η · √((1 − ᾱₛ)/(1 − ᾱₜ)) · √(1 − ᾱₜ/ᾱₛ)
- η: 1 gives the DDPM sampler, 0 gives a sampler without fresh noise
:::

In words: guess the clean example, then put it back to a lower noise level. With η = 0, the method is called **DDIM**, a denoising diffusion implicit model [S852]. The whole path then depends only on the starting noise. So the starting noise works as a code: the same noise with 20 or 200 steps gives nearly the same example.

![Line graph of the average distance from a real point to the nearest generated one, for 3 to 200 steps. Both samplers fall from about 0.22 at 3 steps to 0.03 at 20 steps and 0.024 at 200, the level of real points. At 5 steps, the sampler without new noise is better, 0.065 against 0.080.](images/topic-4-steps.svg)

*What to notice: on this easy problem, 20 to 50 steps are as good as 200. Between 3 and 10 steps, quality is lost quickly.*

On real pictures the gap between the two samplers is much larger. On the CIFAR-10 pictures, with 10 steps, the authors report an FID of **13.36** for η = 0 and **41.07** for η = 1. With 1,000 steps the values are 4.04 and 4.73 [S852].

**Why do few steps fail at all?** With η = 0, the path from noise to data is a curve, the solution of a differential equation [S855]. Each step replaces a piece of the curve by a straight line. Four other ways to save time:

| Way | Idea | Price |
|---|---|---|
| Work in a small code space | Run the diffusion on the code of an autoencoder (Topic 1) [S808] | Detail lost by the autoencoder stays lost |
| Progressive distillation | A student learns to do two steps of its teacher in one, again and again; **4** steps gave an FID of 3.0 on CIFAR-10 [S856] | More training |
| Consistency models | A network jumps from any noise level straight to the clean example; one step gave an FID of 3.55 on CIFAR-10 [S857] | More training; a small loss of quality |
| Flow matching | Learn the direction of travel along chosen paths, which may be nearly straight [S858] | A new training goal, so a new model |

**Open problems.**

- **Guidance without loss.** Keeping variety while improving clarity was named as an open problem by the authors of guidance [S853].
- **Generalising against copying.** We know that the perfect solution copies. Why real networks stop short of it in such a useful way, and when they do not, is still being studied.

## Examples

:::example 1. By hand: add noise, then guess
Let ᾱₜ = 0.64, so the weights are 0.8 and 0.6. The clean value is *x*₀ = 2 and the noise is ε = −1. Then *x*ₜ = 0.8 × 2 + 0.6 × (−1) = **1.0**. Suppose the network guesses −0.5 instead of −1. Its idea of the clean value is (1.0 − 0.6 × (−0.5)) / 0.8 = **1.625**. The squared error of the noise guess is 0.25.
:::

:::example 2. By hand: one DDIM step
Continue to a step with ᾱₛ = 0.9216, so the weights are 0.96 and 0.28. With η = 0: *x*ₛ = 0.96 × 1.625 + 0.28 × (−0.5) = 1.56 − 0.14 = **1.42**. The next call of the network sees less noise, and can correct the guess of 1.625.
:::

:::example 3. In between: what guidance does to a choice
Two places A and B are equally common in the data. A classifier would say "cat" with chance 0.9 at A and 0.5 at B. The conditional model prefers A by 0.9/0.5 = 1.8 to 1. With *w* = 3, the idea behind guidance raises this chance to the power 1 + *w* = 4, so A is preferred by 1.8⁴ = **10.5** to 1. B is still a valid cat, but you will rarely see it.
:::

:::example 4. Realistic: counting the cost
A model has 1,000 steps and uses guidance: 2 × 1,000 = 2,000 network calls for a picture. With 50 DDIM steps it is 100, which is **20 times** cheaper. A student network that has learned guided results in 4 steps needs only 4 calls.
:::

## Real-world use

:::realworld Medicine: X-rays on request
RoentGen adapts a latent diffusion model to chest X-rays, so that a sentence in the words of a radiologist gives a matching picture. In the authors' tests, a classifier improved by **5%** when it was trained on synthetic and real pictures together [S859]. Synthetic scans can help training. They are not evidence about any patient.
:::

:::realworld Finance and business: tables instead of pictures
TabDDPM runs diffusion on tables with numbers and categories. In the authors' tests, it was better than earlier GANs and VAEs, and they suggest it for cases in which the real table may not be shared [S860]. Remember the warning above: synthetic does not automatically mean private.
:::

:::realworld Tech: pictures from text
Latent diffusion models do the noising and denoising in the small code space of an autoencoder. This cuts the computing for training and for sampling, and the condition can be a text [S808].
:::

:::realworld Research: filling in what is missing
A trained diffusion model can be used for tasks it was not trained for, such as filling a hole in a picture or adding colour, because the score can be combined with what has been measured [S855].
:::

## Code

We build the whole method for points on a plane, where everything can be seen and measured. The data are made up: two crescents, one for each class. The code ran with PyTorch 2.16.

### Data, schedule and jump

```python
import math, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import make_moons

torch.set_num_threads(1)
points, label = make_moons(4000, noise=0.06, random_state=0)
mean, std = points.mean(0), points.std(0)
X = torch.tensor((points - mean) / std, dtype=torch.float32)    # average 0, variance 1
y = torch.tensor(label)                                         # 0: upper crescent, 1: lower
fresh, fresh_label = make_moons(2000, noise=0.06, random_state=1)
real = torch.tensor((fresh - mean) / std, dtype=torch.float32)  # never used in training

T = 200
beta = torch.linspace(1e-4, 0.05, T)
alpha = 1 - beta
abar = torch.cumprod(alpha, 0)
for t in (0, 49, 99, 199):
    print(f"step {t + 1:3d}  weight of data {abar[t].sqrt():.3f}  weight of noise {(1 - abar[t]).sqrt():.3f}")
```

Output:

```text
step   1  weight of data 1.000  weight of noise 0.010
step  50  weight of data 0.855  weight of noise 0.519
step 100  weight of data 0.532  weight of noise 0.847
step 200  weight of data 0.078  weight of noise 0.997
```

- `torch.cumprod(alpha, 0)` gives all products α₁, α₁α₂, α₁α₂α₃ … along axis 0 [S862].
- Python counts from 0, so `abar[0]` belongs to step 1.
- With only 200 steps, β must rise further than 0.02, or data would be left at the end.

Is the jump the same as many small steps? We test it with the covariance.

```python
g = torch.Generator().manual_seed(0)
x = X.clone()
for t in range(100):
    x = alpha[t].sqrt() * x + beta[t].sqrt() * torch.randn(x.shape, generator=g)
jump = abar[99].sqrt() * X + (1 - abar[99]).sqrt() * torch.randn(X.shape, generator=g)
print("100 small steps", [f"{v:.2f}" for v in torch.cov(x.T).flatten()])
print("one jump       ", [f"{v:.2f}" for v in torch.cov(jump.T).flatten()])
```

Output:

```text
100 small steps ['0.98', '-0.10', '-0.10', '0.99']
one jump        ['1.00', '-0.12', '-0.12', '1.02']
```

The two agree up to chance, and the variances stay near 1.

### The network

```python
class Denoiser(nn.Module):
    def __init__(self, d=2, h=128, classes=2):
        super().__init__()
        self.label = nn.Embedding(classes + 1, 32)              # one extra row for "no label"
        self.register_buffer("speed", torch.exp(torch.linspace(0, math.log(20), 16)) * math.pi)
        self.first, self.cond, self.last = nn.Linear(d, h), nn.Linear(64, h), nn.Linear(h, d)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(3))
    def forward(self, x, t, c):
        a = t[:, None] / T * self.speed
        side = self.cond(torch.cat([a.sin(), a.cos(), self.label(c)], 1))
        h = self.first(x)
        for block in self.blocks:
            h = h + block(h + side)
        return self.last(h)
```

- The step number becomes 32 sine and cosine values, like the positions in Module 7. Without it, the network could not know how much noise to expect.
- `side` carries step and label into every residual block.
- `nn.SiLU` is a smooth relative of ReLU, *x* · sigmoid(*x*). Smooth is useful here, because the score is a smooth function.
- The output has the shape of the input, since it is a guess of the noise. For pictures, a U-Net (Module 5) or a transformer takes the place of these blocks.

### Training

```python
def train(model, X, y, none, steps=3000, batch=256, lr=2e-3, drop=0.2):
    opt = torch.optim.Adam(model.parameters(), lr)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (batch,))
        c = torch.where(torch.rand(batch) < drop, none, y[i])   # hide some labels
        t = torch.randint(0, T, (batch,))                       # a random step for each example
        eps = torch.randn_like(X[i])
        a = abar[t][:, None]
        loss = F.mse_loss(model(a.sqrt() * X[i] + (1 - a).sqrt() * eps, t, c), eps)
        opt.zero_grad(); loss.backward(); opt.step(); decay.step()
    return model.requires_grad_(False)

torch.manual_seed(0)
model = train(Denoiser(), X, y, none=2)
print("parameters:", sum(p.numel() for p in model.parameters()))

g = torch.Generator().manual_seed(1)
for t in (0, 49, 99, 199):
    eps = torch.randn(4000, 2, generator=g)
    noisy = abar[t].sqrt() * X + (1 - abar[t]).sqrt() * eps
    guess = model(noisy, torch.full((4000,), t), y)
    clean = (noisy - (1 - abar[t]).sqrt() * guess) / abar[t].sqrt()
    print(f"step {t + 1:3d}  noise error {F.mse_loss(guess, eps):.3f}  error of the clean point {F.mse_loss(clean, X):.4f}")
```

Output:

```text
parameters: 108898
step   1  noise error 1.028  error of the clean point 0.0001
step  50  noise error 0.477  error of the clean point 0.1756
step 100  noise error 0.171  error of the clean point 0.4324
step 200  noise error 0.004  error of the clean point 0.7100
```

The two errors run in opposite directions. At step 1 the noise cannot be seen, but the clean point is almost given. At step 200 the noise is obvious, and the clean point can hardly be guessed.

**The settings of the method**

| Setting | Meaning | Here | What changes |
|---|---|---|---|
| `T` | Number of noise levels | 200 | More: finer steps, slower full sampling |
| last β | How strong the noise becomes | 0.05 | Too small: data remain at step `T`, but sampling starts from pure noise |
| `drop` | Share of hidden labels | 0.2 | 0: no "no label" answer, so no guidance |
| `w` | Guidance weight | 0 | Larger: clearer, less varied |
| `S` | Steps used when sampling | `T` | Fewer: faster, and worse below a limit |
| `eta` | Amount of fresh noise | 0 or 1 | 0: the result depends only on the starting noise |

### Sampling

```python
def predict(x, t, c, w=0.0):
    t = torch.full((len(x),), t)
    if w == 0:
        return model(x, t, c)
    return (1 + w) * model(x, t, c) - w * model(x, t, torch.full_like(c, 2))

def ddpm(c, w=0.0, seed=0, fresh_noise=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(c), 2, generator=g)
    for t in range(T - 1, -1, -1):
        x = (x - beta[t] / (1 - abar[t]).sqrt() * predict(x, t, c, w)) / alpha[t].sqrt()
        if t > 0 and fresh_noise:
            var = beta[t] * (1 - abar[t - 1]) / (1 - abar[t])
            x = x + var.sqrt() * torch.randn(x.shape, generator=g)
    return x

def judge(made, real):
    d = torch.cdist(made, real)
    return f"made to real {d.min(1).values.mean():.3f}   real to made {d.min(0).values.mean():.3f}"

c = torch.arange(2000) % 2                                      # half of each class
start = torch.randn(2000, 2, generator=torch.Generator().manual_seed(9))
print("training points ", judge(X[:2000], real))
print("pure noise      ", judge(start, real))
print("diffusion       ", judge(ddpm(c), real))
print("without label   ", judge(ddpm(torch.full_like(c, 2)), real))
print("no fresh noise  ", judge(ddpm(c, fresh_noise=False), real))
```

Output:

```text
training points  made to real 0.022   real to made 0.023
pure noise       made to real 0.239   real to made 0.048
diffusion        made to real 0.022   real to made 0.024
without label    made to real 0.050   real to made 0.029
no fresh noise   made to real 0.019   real to made 0.636
```

`judge` gives two averages. "Made to real" is small if each generated point lies near a real one. "Real to made" is small if each real point has a generated one nearby. You need both: the first alone does not notice missing parts.

The model is as close to the test points as the training points are. Without a label it is worse, since only a fifth of the training examples taught that case. The last line shows a classic mistake. The DDPM formula without its fresh noise gives points in good places, but they collapse to a small part of the shape: "real to made" jumps to **0.636**.

### Guidance in numbers

```python
lower = real[torch.tensor(fresh_label) == 1]
one = torch.ones(1000, dtype=torch.long)
print(f"real points: spread from left to right {lower[:, 0].std():.2f}")
for w in (-0.5, 0, 1, 3, 8):
    s = ddpm(one, w)
    print(f"w={w:<4}  {judge(s, lower)}   spread {s[:, 0].std():.2f}")
```

Output:

```text
real points: spread from left to right 0.82
w=-0.5  made to real 0.066   real to made 0.026   spread 0.85
w=0     made to real 0.022   real to made 0.024   spread 0.80
w=1     made to real 0.020   real to made 0.032   spread 0.70
w=3     made to real 0.020   real to made 0.049   spread 0.62
w=8     made to real 0.028   real to made 0.069   spread 0.54
```

From *w* = 0 to *w* = 8, the spread falls from 0.80 to **0.54**, and "real to made" almost triples. "Made to real" hardly changes at first: every single point looks fine. If you only look at a few beautiful samples, you will not notice the loss.

### DDIM: fewer steps

```python
def ddim(c, S, w=0.0, eta=0.0, seed=0, guess=predict):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(c), 2, generator=g)
    visit = torch.linspace(T - 1, 0, S).round().long().tolist()
    for t, s in zip(visit, visit[1:] + [None]):
        now, then = abar[t], abar[s] if s is not None else torch.tensor(1.0)
        eps = guess(x, t, c, w)
        clean = (x - (1 - now).sqrt() * eps) / now.sqrt()
        sigma = eta * ((1 - then) / (1 - now) * (1 - now / then)).sqrt()
        x = then.sqrt() * clean + (1 - then - sigma**2).clamp(min=0).sqrt() * eps
        x = x + sigma * torch.randn(x.shape, generator=g)
    return x

for S in (3, 5, 10, 20, 200):
    print(f"S={S:3d}  η=0: {judge(ddim(c, S), real)}   η=1: {judge(ddim(c, S, eta=1.0), real)}")
gap = (ddim(c, T, eta=1.0) - ddpm(c)).abs().max()
print("largest gap between DDIM with η=1 and DDPM:", f"{gap:.3f}")
```

Output:

```text
S=  3  η=0: made to real 0.148   real to made 0.214   η=1: made to real 0.150   real to made 0.220
S=  5  η=0: made to real 0.053   real to made 0.065   η=1: made to real 0.059   real to made 0.080
S= 10  η=0: made to real 0.026   real to made 0.036   η=1: made to real 0.022   real to made 0.040
S= 20  η=0: made to real 0.023   real to made 0.029   η=1: made to real 0.020   real to made 0.030
S=200  η=0: made to real 0.024   real to made 0.024   η=1: made to real 0.022   real to made 0.024
largest gap between DDIM with η=1 and DDPM: 0.000
```

- `visit` lists the steps that are used, from the last to the first.
- After the last step, ᾱ is set to 1: no noise is left.
- With η = 1 and all steps, the two samplers give the same points. The two formulas look different, but they are the same.

### The perfect solution only copies

```python
few = X[:200]
def perfect(x, t, c, w):
    dist = torch.cdist(x, abar[t].sqrt() * few)**2
    clean = torch.softmax(-dist / (2 * (1 - abar[t])), dim=1) @ few
    return (x - abar[t].sqrt() * clean) / (1 - abar[t]).sqrt()

made = ddim(c, 50, guess=perfect)
d, which = torch.cdist(made, few).min(1)
print(f"average distance to a training point {d.mean():.4f}, training points hit: {len(which.unique())} of 200")
print("compared with test points:", judge(made, real))
```

Output:

```text
average distance to a training point 0.0027, training points hit: 199 of 200
compared with test points: made to real 0.022   real to made 0.068
```

`perfect` needs no weights. For each noisy point, it computes how probable each of 200 training points is as its origin, and averages them. This is exactly E[**x**₀ | **x**ₜ] for this training set, so no network can have a lower loss on it. Yet the 2,000 samples are nothing but copies of the 200 points. "Real to made" is almost three times as large as for our trained network.

### Common errors and how to fix them

```python
model(X[:4], 50, y[:4])  # error
```

Output:

```text
TypeError: 'int' object is not subscriptable
```

The network needs one step number for each example. Use `torch.full((4,), 50)`.

```python
t = torch.randint(0, T, (256,))
abar[t].sqrt() * X[:256]  # error
```

Output:

```text
RuntimeError: The size of tensor a (256) must match the size of tensor b (2) at non-singleton dimension 1
```

`abar[t]` has shape (256,) and the data (256, 2). Add an axis: `abar[t][:, None]`. For pictures with shape (256, 3, 32, 32), it takes three new axes.

```python
model(X[:4], torch.full((4,), 50), torch.full((4,), 3))  # error
```

Output:

```text
IndexError: index out of range in self
```

The table of labels has rows 0, 1 and 2, where 2 means "no label". There is no row 3.

One error gives no message: passing the *count* of the loop (0, 1, 2, …, S − 1) to the network instead of the true step from `visit`. The network then expects the wrong amount of noise.

### Practice examples

**Practice 1.** Compute the weight that the training goal leaves out, for σₜ² = βₜ.

```python
weight = beta / (2 * alpha * (1 - abar))
for t in (0, 9, 49, 99, 199):
    print(f"step {t + 1:3d}  weight {weight[t]:.4f}")
```

Output:

```text
step   1  weight 0.5000
step  10  weight 0.0967
step  50  weight 0.0233
step 100  weight 0.0178
step 200  weight 0.0265
```

**Practice 2.** Check examples 1 and 2.

```python
now, then, x0, eps, guess = 0.64, 0.9216, 2.0, -1.0, -0.5
xt = now**0.5 * x0 + (1 - now)**0.5 * eps
clean = (xt - (1 - now)**0.5 * guess) / now**0.5
print(round(xt, 3), round(clean, 3), round(then**0.5 * clean + (1 - then)**0.5 * guess, 3))
```

Output:

```text
1.0 1.625 1.42
```

**Practice 3.** How much data is left at the last step for different schedules?

```python
for T_, last in ((1000, 0.02), (200, 0.02), (200, 0.05)):
    left = torch.cumprod(1 - torch.linspace(1e-4, last, T_), 0)[-1].sqrt()
    print(f"T={T_:4d}, last β={last}: weight of the data at the end {left:.3f}")
```

Output:

```text
T=1000, last β=0.02: weight of the data at the end 0.006
T= 200, last β=0.02: weight of the data at the end 0.364
T= 200, last β=0.05: weight of the data at the end 0.078
```

The usual end value 0.02 is made for 1,000 steps. With 200 steps, more than a third of the data would still be there, and starting from pure noise would be wrong.

**Practice 4.** Is the starting noise a code? Use the same noise with different numbers of steps.

```python
full = ddim(c, 200)
for S in (10, 20, 50):
    print(f"S={S}: η=0 moves a point by {(ddim(c, S) - full).norm(dim=1).mean():.3f}, "
          f"η=1 by {(ddim(c, S, eta=1.0) - full).norm(dim=1).mean():.3f}")
```

Output:

```text
S=10: η=0 moves a point by 0.107, η=1 by 1.139
S=20: η=0 moves a point by 0.047, η=1 by 1.183
S=50: η=0 moves a point by 0.015, η=1 by 1.179
```

**Practice 5.** Does our trained network copy? Compare its distance to the training points with that of the test points.

```python
print(f"generated: {torch.cdist(ddpm(c), X).min(1).values.mean():.4f}")
print(f"test data: {torch.cdist(real, X).min(1).values.mean():.4f}")
```

Output:

```text
generated: 0.0159
test data: 0.0167
```

The two are alike, so the samples are no closer to the training points than new real data are. This is a check of the average only. It does not rule out single copies.

## Common mistakes

:::warning Simulating every step in training
The jump formula gives **x**ₜ at once. Simulating 1,000 steps for each example wastes time and gains nothing.
:::

:::warning Leaving out the fresh noise
The DDPM step without noise is not DDIM. DDIM also changes the weights of the other terms. Leaving out only the noise makes the samples collapse.
:::

:::warning Turning guidance up until it looks good
Single pictures become clearer while unusual ones disappear. Measure variety as well.
:::

:::warning Mixing up two meanings of α
The DDIM paper writes α for what the DDPM paper calls ᾱ [S852]. Check this before you copy a formula.
:::

## Key points

:::key Two processes
The forward process is fixed and adds noise. The reverse process is learned and removes it.
:::

:::key One formula for training
**x**ₜ = √ᾱₜ**x**₀ + √(1 − ᾱₜ)**ε**. Pick a random step, add noise, and train the network to guess **ε** with a squared error.
:::

:::key The same knowledge in three forms
A guess of the noise, a guess of the clean example and the score can be turned into one another.
:::

:::key Guidance trades variety for clarity
ε̂ = (1 + *w*)ε(with *c*) − *w*ε(without). It needs a model that has also been trained without the condition.
:::

:::key Sampling can be shortened later
The training goal only fixes the jumps, so the steps for sampling can be chosen afterwards.
:::

:::key Perfect would be useless
The exact minimum on a finite training set only copies it. New examples come from how the network generalises.
:::

## Exam practice

**Short questions**

1. *Write the formula for the jump to step t and explain its two weights.* (3 marks)

   **Model answer:** **x**ₜ = √ᾱₜ**x**₀ + √(1 − ᾱₜ)**ε**. √ᾱₜ is the share of the original example, where ᾱₜ is the product of all 1 − β up to step *t*. √(1 − ᾱₜ) is the share of the noise. The squares of the two weights add up to 1.

2. *With ᾱₜ = 0.36 and xₜ = 1.4, the network guesses noise 0.5. What clean value does it have in mind?* (2 marks)

   **Model answer:** (1.4 − 0.8 × 0.5) / 0.6 = 1.0 / 0.6 = 1.67.

3. *Why is the loss close to 1 at the first step, even for a well-trained network?* (3 marks)

   **Model answer:** At step 1 the noise is multiplied by a tiny weight. It can hardly be told apart from the natural spread of the data. The best guess is then close to 0, the average of the noise. The squared error of this guess is the variance of the noise, which is 1.

4. *Why can a trained model be sampled with 50 steps although it was trained with 1,000?* (3 marks)

   **Model answer:** The training goal depends only on the distribution of **x**ₜ given **x**₀ at each step, and not on how one step leads to the next. Any process with the same distributions fits the same network. So one may visit only 50 of the noise levels. The price is a larger error in each step.

**Long questions**

5. *Derive the noise-guessing loss from the variational bound. Say clearly where an approximation or a choice is made.* (12 marks)

   **Model answer:** Treat **x**₁ to **x**_T as hidden variables, with the fixed forward process as encoder. The bound then contains, for each step, the KL divergence between *q*(**x**ₜ₋₁ | **x**ₜ, **x**₀) and *p*_θ(**x**ₜ₋₁ | **x**ₜ). The first is normal with average **μ̃**ₜ = (**x**ₜ − βₜ/√(1 − ᾱₜ) **ε**)/√αₜ and variance β̃ₜ. *Choice 1:* the model is also normal, with a fixed variance σₜ². If the variances are fixed, the KL divergence is ‖**μ̃**ₜ − **μ**_θ‖²/(2σₜ²) plus a constant. *Choice 2:* write **μ**_θ in the same form as **μ̃**ₜ, with ε_θ in place of **ε**. **x**ₜ cancels in the difference, and what remains is βₜ²/(2σₜ²αₜ(1 − ᾱₜ)) · ‖**ε** − ε_θ‖². *Choice 3:* leave out the factor and draw *t* uniformly. This is no longer the bound. It gives less weight to steps with little noise. Ho and others found better samples and a worse likelihood with it.

6. *Explain classifier-free guidance: where the formula comes from, how the network is trained, what it costs, and how you would choose w for a medical data set.* (12 marks)

   **Model answer:** By Bayes' rule, the slope of ln *p*(**x** | *c*) is the slope of ln *p*(**x**) plus the slope of ln *p*(*c* | **x**). Weighting the last term by 1 + *w* strengthens the condition. That term is the difference between the conditional and the unconditional score, and scores are noise guesses times a factor. This gives ε̂ = (1 + *w*)ε(**x**ₜ, *c*) − *w*ε(**x**ₜ, ∅). One network learns both, because the label is replaced by ∅ in about 10 to 20% of the training examples. Costs: two network calls for each step, and less variety, because examples that are hard to recognise become rare. In medicine these are often the important ones, such as early or unusual forms of a disease. I would therefore start with *w* near 0 and raise it only a little. For each value I would measure how well the samples match the condition, and also whether every subgroup of real cases has generated cases nearby. I would check the final use, for example whether a classifier trained with the samples improves on *real* test patients, and choose the smallest *w* that is sufficient. I would report *w* together with the data.

## Sources

- [S808] Rombach and others, latent diffusion models, 2022
- [S851] Ho, Jain and Abbeel, "Denoising Diffusion Probabilistic Models", 2020
- [S852] Song, Meng and Ermon, "Denoising Diffusion Implicit Models", 2020
- [S853] Ho and Salimans, "Classifier-Free Diffusion Guidance", 2022
- [S854] Nichol and Dhariwal, "Improved Denoising Diffusion Probabilistic Models", 2021
- [S855] Song and others, score-based models through stochastic differential equations, 2020
- [S856] Salimans and Ho, progressive distillation, 2022
- [S857] Song and others, "Consistency Models", 2023
- [S858] Lipman and others, "Flow Matching for Generative Modeling", 2022
- [S859] Chambon and others, "RoentGen", 2022
- [S860] Kotelnikov and others, "TabDDPM", 2022
- [S861] Carlini and others, "Extracting Training Data from Diffusion Models", 2023
- [S862] PyTorch 2.16, documentation text of `torch.cumprod` and `torch.nn.Embedding`
- Data in the digit picture: [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-4-graphs.py`.
