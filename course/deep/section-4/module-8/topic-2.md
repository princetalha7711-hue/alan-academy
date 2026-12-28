# Topic 2: Variational autoencoders

## What you will learn

By the end of this topic you can:

- turn an autoencoder into a generator by controlling where its codes lie
- derive the training goal, the ELBO, and say what each of its two terms does
- explain the reparameterisation trick, and measure why it matters
- build a variational autoencoder for digits, draw new digits from it, and estimate how likely it finds real ones
- recognise a collapsed code, blurred samples and other known weaknesses, and name what is still open

**What you need first:** Topic 1, cross-entropy and likelihood from Module 2, Topic 1, and the normal distribution with average 0 and variance 1 from Module 4, Topic 3. A logarithm here is always the natural one, written ln.

## The idea in plain words

At the end of Topic 1 we tried to generate by decoding random codes. It failed. The encoder had put its codes wherever it liked, and most of the space around them meant nothing to the decoder.

A **variational autoencoder**, or VAE, adds two rules:

1. **Every example gets a small cloud, not a point.** The encoder gives a centre and a width, and the code is drawn at random from this cloud. The decoder must therefore cope with all codes near the centre, so neighbouring codes have to mean similar things.
2. **All clouds must stay close to one standard cloud around zero.** Otherwise the network would make the clouds tiny and push them far apart, and we would be back at a plain autoencoder.

After training, new examples are easy: draw a code from the standard cloud and decode it.

**An everyday comparison.** Think of a library with one room. Each book may stand anywhere on a small stretch of shelf, not in one exact slot. All books must fit into the room. The librarian then has to place similar books side by side, because their stretches overlap. If you now reach blindly for a place on the shelf, you find something sensible.

**Where the comparison stops being true.** The room of a VAE has no walls, only a rule that makes far places expensive. And between two books of a VAE there is not a gap or a third book, but a mixture that the decoder makes up.

## Formal definition

:::definition Latent variable model
A **latent variable model** describes how data arise in two steps: first a hidden code **z** is drawn from a fixed distribution *p*(**z**), the **prior**, and then **x** is drawn from *p*θ(**x** | **z**), which a decoder with weights θ computes.
:::

:::definition Variational autoencoder
A **variational autoencoder** is a latent variable model trained together with an encoder *q*φ(**z** | **x**), a distribution over codes with weights φ that approximates the true distribution *p*θ(**z** | **x**). Both are trained by maximising the ELBO.
:::

:::definition Kullback-Leibler divergence
The **Kullback-Leibler divergence**, or **KL divergence**, from *q* to *p* is KL(*q* ‖ *p*) = E_*q*[ln *q*(**z**) − ln *p*(**z**)]. It is never negative, and it is 0 only if *q* and *p* are the same.
:::

:::formula The ELBO
**ELBO(x) = E_q[ln pθ(x | z)] − KL(qφ(z | x) ‖ p(z)) ≤ ln pθ(x)**

- **x**: one example, **z**: its code
- E_q: the average over codes drawn from *q*φ(**z** | **x**)
- first term: how well the decoder explains **x** from its own codes
- second term: how far the cloud of this example lies from the prior
- ln *p*θ(**x**): the log-likelihood, how probable the whole model finds **x**
:::

:::definition Reparameterisation
A draw is **reparameterised** if it is written as a function of the parameters and of separate noise that does not depend on them, for example **z** = **μ** + **σ** ⊙ **ε** with **ε** from a standard normal distribution. The sign ⊙ means multiplying entry by entry.
:::

ELBO stands for "evidence lower bound": the log-likelihood is also called the evidence. The model and this way of training it are due to Kingma and Welling [S809], and the definitions follow their later introduction [S810].

## How it works

### A space you can sample

The usual choices are simple. The prior *p*(**z**) is a standard normal distribution. The encoder gives a normal distribution with its own centre **μ** and standard deviation **σ** for each example, and the code values are independent of each other. The decoder gives the centre **x̂** of a normal distribution over pixels, with a fixed variance σₓ².

The next picture shows what this does to the codes of test digits. Both networks have the same layers and two code values.

![Two scatter plots of test digits, each digit written at the place of its code. In the plain autoencoder the codes spread as far as 3 to 4 from the centre, unevenly. In the variational autoencoder most codes lie within a circle of radius 2 around zero, and groups of equal digits lie side by side.](images/topic-2-codes.svg)

*What to notice: the dashed circles have radius 1 and 2, where most draws from a standard normal distribution fall. Only on the right do the codes fill that area as planned.*

Because the plane is filled, you can decode any point of it:

![Eleven by eleven small pictures of digits decoded from a regular grid of codes. Zeros lie on the right, fours at the bottom right, sevens at the bottom left, ones at the left, threes at the top, and the shapes change gradually from one to the next.](images/topic-2-grid.svg)

*What to notice: neighbours look alike. Between two kinds of digit there are shapes that are neither one nor the other.*

### The ELBO

We want weights that make the training data probable, so we want to raise ln *p*θ(**x**). By definition *p*θ(**x**) = ∫ *p*θ(**x** | **z**) *p*(**z**) d**z**. This integral runs over every possible code, and for a neural decoder nobody can compute it.

The way out starts from Bayes' rule, *p*(**x**) = *p*(**x**, **z**) / *p*(**z** | **x**), which is true for every **z**. Take the logarithm, add and subtract ln *q*(**z** | **x**), and average over codes drawn from *q*:

ln *p*(**x**) = E_q[ln *p*(**x**, **z**) − ln *q*(**z** | **x**)] + E_q[ln *q*(**z** | **x**) − ln *p*(**z** | **x**)]

The left side does not change, because it does not depend on **z**. The first part on the right is the ELBO. The second part is KL(*q*(**z** | **x**) ‖ *p*(**z** | **x**)), which is never negative. So:

:::key The gap is a KL divergence
ln *p*θ(**x**) = ELBO(**x**) + KL(*q*φ(**z** | **x**) ‖ *p*θ(**z** | **x**)). The ELBO is a lower bound, and the gap is exactly the error of the encoder.
:::

Raising the ELBO therefore does two things at once: it makes the data more probable, and it pulls the encoder towards the true distribution of codes [S810]. Finally, writing ln *p*(**x**, **z**) = ln *p*(**x** | **z**) + ln *p*(**z**) gives the form in the formula box.

**Both terms in numbers.** For the usual choices, both can be written out.

:::formula The loss of a variational autoencoder
**loss = ‖x − x̂‖² / (2σₓ²) + ½ Σⱼ (μⱼ² + σⱼ² − 1 − ln σⱼ²)**

- **x̂**: the decoder's output for a code drawn from the cloud of **x**
- σₓ²: the variance of the decoder, a setting; a constant (*d*/2) ln(2πσₓ²) has been left out
- *μⱼ*, *σⱼ*: centre and standard deviation of code value *j*
- the second part is KL(*q* ‖ *p*) for a standard normal prior
:::

Where does the second part come from? For one code value, *z* = μ + σε. Then ln *q* = −½ε² − ln σ − ½ ln 2π, and ln *p* = −½*z*² − ½ ln 2π. The average of ε² is 1 and the average of *z*² is μ² + σ². So the average of ln *q* − ln *p* is −½ − ln σ + ½(μ² + σ²), which is the formula.

**The two terms pull in opposite directions.** Rebuilding wants small clouds far apart, so that no two examples are confused. The KL term wants every cloud to be the standard one, which would make all codes alike. The KL term has a useful meaning: averaged over the data it is an upper limit, in nats, on how much a code tells about its example. It equals that information plus the KL divergence from all clouds together to the prior, and the second part is never negative. (A **nat** is the unit of information with natural logarithms; 1 nat is 1.44 bits.)

The decoder variance σₓ² sets the exchange rate between the terms.

![Two line graphs against the decoder variance from 0.003 to 1. The KL term falls from 24 nats to 0. The rebuilding error stays near 0.013 up to 0.02, then rises to 0.074, the error of always answering with the average picture.](images/topic-2-balance.svg)

*What to notice: at the right end both graphs tell the same story. The code carries no information, and the network always draws the average digit.*

This failure is called **posterior collapse**: for some or all code values, *q*(*zⱼ* | **x**) becomes the prior whatever the input is [S811]. A widely used variant multiplies the KL term by a weight β. With a normal decoder of fixed variance this is not a new idea: the weights β and σₓ² do the same job, since multiplying the whole loss by a number does not move its minimum.

**Can σₓ² be learned?** Yes. For a given error, setting the slope of ‖**x** − **x̂**‖²/(2σₓ²) + (*d*/2) ln σₓ² to zero gives σₓ² = ‖**x** − **x̂**‖²/*d*. The best variance is the mean squared error itself. In this way the two terms find their own balance.

### The reparameterisation trick

The first term of the ELBO is an average over random codes. We need its gradient for the encoder weights φ, but φ decides *which codes are drawn*. A draw is not a calculation with a slope. How should backpropagation pass through it?

![Two flow diagrams. On the left the encoder gives μ and σ, then z is drawn, then the decoder computes the loss. The dashed gradient arrow stops at the draw. On the right the noise ε is drawn separately and z is computed as μ plus σ times ε. The gradient arrow continues to the encoder.](images/topic-2-path.svg)

*What to notice: the randomness has not gone away. It has moved to a place where no gradient is needed.*

With *z* = μ + σε, the code is an ordinary function of μ and σ. Its slopes are ∂*z*/∂μ = 1 and ∂*z*/∂σ = ε. One draw of ε already gives a correct estimate on average, and stochastic gradient descent needs nothing more [S809].

There is an older way that works without the trick. It uses

∇φ E_q[*f*(**z**)] = E_q[*f*(**z**) ∇φ ln *q*φ(**z**)]

It is also correct on average, and it works for discrete codes too. But it sees only the value of *f*, not its slope, so its estimates are far noisier [S810]. Let us measure this for *f*(**z**) = Σ*zⱼ*², with **z** normal around (1, …, 1) with variance 1. The true derivative for μ₁ is 2.

![Line graph with logarithmic axes. For 1 to 100 code numbers, the standard deviation of one estimate with the trick stays at 2. Without the trick it grows from 5.6 to about 200.](images/topic-2-gradient.svg)

*What to notice: both methods aim at 2. With 100 code values and without the trick, a single estimate is typically wrong by about 200.*

The limit of the trick is clear too: *z* must change smoothly with its parameters. A code made of choices, such as "word 17", cannot be written as μ + σε.

### Weak points and open problems

**Blur.** Samples of a simple VAE look soft. One reason is known from Topic 1: a normal decoder answers with an average when it is unsure. A deeper reason is the direction of the training goal. Maximum likelihood punishes a model heavily for finding a real example improbable, and only lightly for finding a strange one probable. A model that cannot fit the data exactly therefore spreads out [S810].

**A mismatch.** The KL term works on each example. What sampling needs is that the clouds of *all* examples together look like the prior. Any place that the prior likes but no cloud covers is a hole, and codes from there decode badly.

**A tighter bound.** If *K* codes are drawn and the weights *w* = *p*(**x**, **z**)/*q*(**z** | **x**) are averaged *before* the logarithm, the bound gets closer to ln *p*(**x**) [S815]. We use it below to estimate the likelihood. In large code spaces such estimates become unreliable [S810].

**Better ingredients.**

- A **VQ-VAE** uses a code made of discrete choices from a learned list, and learns the prior in a second step [S814].
- The diffusion models of Topic 4 can work inside the code space of an autoencoder that was trained beforehand [S808]. The autoencoder then only compresses, and another model does the sampling.

**Open: do code values get a meaning?** It would be useful if one code value were the slant and another the thickness. A large study trained more than **12,000** models on seven datasets. It proves that such a separation cannot be found from data alone, without built-in assumptions, and found that good models could not be recognised without some labels [S812]. Treat pictures of neatly separated factors with care.

## Examples

:::example 1. By hand: the KL term
One code value has μ = 1 and σ = 0.5. Then KL = ½(1² + 0.25 − 1 − ln 0.25) = ½(0.25 + 1.386) = **0.818** nats. With μ = 0 and σ = 1 it is ½(0 + 1 − 1 − 0) = 0: this code value says nothing about the input.
:::

:::example 2. By hand: a bound that can be checked
Let *z* have the prior *N*(0, 1), and let *x* given *z* be *N*(*z*, 1). Then *x* has the distribution *N*(0, 2). For *x* = 2, ln *p*(2) = −½ ln(4π) − 4/4 = −1.266 − 1 = **−2.266**. Take the lazy encoder *q* = *N*(0, 1). Its KL term is 0. The first term is −½ ln(2π) − ½E[(2 − *z*)²] = −0.919 − ½(4 + 1) = −3.419. So ELBO = **−3.419**, below −2.266 as promised. The gap is 1.153. The true distribution of *z* is *N*(1, ½), and KL(*N*(0, 1) ‖ *N*(1, ½)) = ½(2 + 2 − 1 − ln 2) = 1.153. The books balance.
:::

:::example 3. In between: a loss with the wrong scale
Someone writes "mean squared error over all pixels, plus KL". For pictures with 64 pixels, the mean is ‖**x** − **x̂**‖²/64. This equals ‖**x** − **x̂**‖²/(2σₓ²) with σₓ² = **32**, for pixels that lie between 0 and 1. The graph above shows collapse already at 1. Many "broken" VAEs have only this error.
:::

:::example 4. Realistic: searching for a molecule
A chemist has a molecule that nearly works. The encoder turns it into a code, and small steps around this code are decoded into related molecules. A second network predicts a property, such as solubility, from the code. Because codes are continuous, gradient steps can climb towards a better predicted value. Each suggestion is only a guess until it has been made and tested.
:::

## Real-world use

:::realworld Medicine: codes for molecules
Gómez-Bombarelli and others trained such a model on hundreds of thousands of chemical structures. It turns a molecule into a continuous vector and back, and a third network predicts properties from the vector. They used it to search among drug-like molecules [S813].
:::

:::realworld Business: what will this customer like?
A VAE can take the list of films or products that a person clicked, and give back a probability for every item. Liang and others report better results than several strong methods on real datasets. They stress that the weight of the KL term had to be tuned [S816].
:::

:::realworld Tech: codes for pictures and sound
VQ-VAE turns pictures, video and speech into sequences of discrete codes. A model that predicts the next code, like the language models of Module 7, can then generate them [S814]. This is one way to use a transformer for pictures.
:::

:::realworld Finance: a made-up stress test
Imagine an insurer with 4,000 past weeks of claims in 30 regions. A VAE learns how the regions move together, and draws thousands of possible weeks for a stress test. Such samples are smoother than reality and rare extremes are likely to be too mild, so they must not replace a separate study of extreme cases.
:::

## Code

### A variational autoencoder in 25 lines

```python
import math, torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

class VAE(nn.Module):
    def __init__(self, k, h=128, d=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 2 * k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, d))
    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)      # reparameterisation
        return self.dec(z), mu, logvar

def terms(model, x, var):
    out, mu, logvar = model(x)
    rebuild = ((out - x)**2).sum(1) / (2 * var)                   # sum over pixels
    kl = 0.5 * (mu**2 + logvar.exp() - 1 - logvar)                # one value per code number
    return rebuild, kl

def fit(k=8, var=0.02, beta=1.0, steps=1000):
    torch.manual_seed(0)
    model = VAE(k); opt = torch.optim.Adam(model.parameters(), 2e-3)
    for step in range(steps):
        x = Xtr[torch.randint(0, len(Xtr), (128,))]
        rebuild, kl = terms(model, x, var)
        loss = (rebuild + beta * kl.sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model.requires_grad_(False)

vae = fit()
rebuild, kl = terms(vae, Xte, 0.02)
constant = 32 * math.log(2 * math.pi * 0.02)
print(f"rebuilding {rebuild.mean():.2f}  KL {kl.sum(1).mean():.2f}  ELBO {-(rebuild + constant + kl.sum(1)).mean():.2f} nats")
print("KL for each code value:", kl.mean(0).numpy().round(2))
```

Output:

```text
rebuilding 27.23  KL 13.68  ELBO 25.46 nats
KL for each code value: [1.58 1.68 1.59 1.89 1.82 1.86 1.43 1.84]
```

- The encoder gives 2*k* numbers: *k* centres and *k* values of ln σ². The logarithm may be any number, so no activation is needed to keep σ positive.
- `(0.5 * logvar).exp()` is σ, because σ = exp(½ ln σ²).
- Both terms are **summed** over pixels or code values, and only then averaged over the batch.
- An ELBO above 0 is possible, because the pixel values are continuous and a density may be larger than 1.

**The settings of our VAE**

| Setting | Meaning | Here | What changes |
|---|---|---|---|
| `k` | Numbers in the code | 8 | Too many do little harm: the KL term switches off those that do not pay |
| `var` | Decoder variance σₓ² | 0.02 | Small: sharp rebuilding, clouds that fit the prior less well. Large: blur, then collapse |
| `beta` | Weight of the KL term | 1 | 1 gives a true lower bound. Other values are a choice, not a likelihood |
| `steps`, learning rate | Length and pace of training | 1,000, 0.002 | As in Module 3 |

### Checking the formulas

```python
mu, sigma = torch.tensor(1.0), torch.tensor(0.5)
q, p = Normal(mu, sigma), Normal(0.0, 1.0)
torch.manual_seed(0)
z = q.sample((200_000,))
print("our formula ", round((0.5 * (mu**2 + sigma**2 - 1 - (sigma**2).log())).item(), 4))
print("PyTorch     ", round(kl_divergence(q, p).item(), 4))
print("by drawing  ", round((q.log_prob(z) - p.log_prob(z)).mean().item(), 3))

x = torch.tensor(2.0)                                             # example 2: z ~ N(0,1), x ~ N(z,1)
truth = Normal(0.0, 2**0.5).log_prob(x)
for name, q in (("lazy encoder   ", Normal(0.0, 1.0)), ("true posterior ", Normal(1.0, 0.5**0.5))):
    z = q.sample((200_000,))
    elbo = (Normal(z, 1.0).log_prob(x) + p.log_prob(z) - q.log_prob(z)).mean()
    print(name, f"ELBO {elbo:.3f}   ln p(x) {truth:.3f}")
```

Output:

```text
our formula  0.8181
PyTorch      0.8181
by drawing   0.816
lazy encoder    ELBO -3.427   ln p(x) -2.266
true posterior  ELBO -2.266   ln p(x) -2.266
```

With the true posterior the bound is met exactly. Every draw then gives the same value, because *p*(*x*, *z*)/*q*(*z*) is the constant *p*(*x*).

**The settings of `Normal`** [S817]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `loc` | The average μ | Must be given | Moves the cloud |
| `scale` | The standard deviation σ, **not** the variance | Must be given | A common slip is to pass σ² or ln σ² |
| `.sample(shape)` | Draw without a gradient | one draw | No learning through the draw |
| `.rsample(shape)` | Reparameterised draw | one draw | The gradient reaches `loc` and `scale` |

### With and without the trick

```python
mu = torch.ones(10, requires_grad=True)
q = Normal(mu, 1.0)
torch.manual_seed(0)
with_trick, without = [], []
for _ in range(2000):
    z = q.rsample()
    with_trick.append(torch.autograd.grad((z**2).sum(), mu)[0][0])
    z = q.sample()
    without.append(torch.autograd.grad((z**2).sum() * q.log_prob(z).sum(), mu)[0][0])
for name, g in (("with the trick", with_trick), ("without       ", without)):
    g = torch.stack(g)
    print(name, f"average {g.mean():5.2f}  standard deviation {g.std():5.2f}")
```

Output:

```text
with the trick average  2.08  standard deviation  1.96
without        average  1.79  standard deviation 22.97
```

Both estimate the true derivative, 2. The noise of an average falls with the square root of the number of draws. So to be as exact as the trick, the other method needs about (23/1.96)² ≈ **140 times** as many draws.

### New digits

```python
def nearest(pictures):
    return torch.cdist(pictures, Xtr).min(1).values.mean().item()

plain = fit(beta=0.0, var=0.02)
torch.manual_seed(1)
codes = torch.randn(1000, 8)
print(f"real test digits     {nearest(Xte):.2f}")
print(f"VAE, random codes    {nearest(vae.dec(codes)):.2f}")
print(f"no KL, random codes  {nearest(plain.dec(codes)):.2f}")
c = plain.enc(Xte)[:, :8]
print(f"spread of the codes: VAE {vae.enc(Xte)[:, :8].std():.1f}, no KL {c.std():.1f}")
```

Output:

```text
real test digits     1.08
VAE, random codes    1.49
no KL, random codes  2.23
spread of the codes: VAE 1.0, no KL 1.4
```

The number is the average distance to the closest training picture. Without the KL term, nothing makes the clouds cover the area of the prior, so many random codes fall where the decoder was never trained. The VAE is clearly better, but its samples are still further from real digits than new real digits are. Be careful with this measure: a model that copies training pictures would score 0. Topic 5 deals with judging generators.

### Too much weight on the KL term

```python
for var in (0.003, 0.02, 0.2, 32.0):
    m = fit(var=var, steps=700)
    _, kl = terms(m, Xte, var)
    error = F.mse_loss(m.dec(m.enc(Xte)[:, :8]), Xte)
    print(f"variance {var:6.3f}  KL {kl.sum(1).mean():5.2f}  active code values {(kl.mean(0) > 0.05).sum().item()}  error {error:.4f}")
```

Output:

```text
variance  0.003  KL 23.88  active code values 8  error 0.0151
variance  0.020  KL 13.66  active code values 8  error 0.0154
variance  0.200  KL  2.78  active code values 5  error 0.0308
variance 32.000  KL  0.00  active code values 0  error 0.0743
```

The last row is the "mean over pixels" mistake from example 3. The loss still falls during training, so nothing warns you, except the KL term at zero.

**KL warm-up** is a common remedy when collapse happens early in training: start with a KL weight of 0 and raise it to 1 over many steps [S810]. It cannot help when the setting itself makes collapse the best solution, as in the last row.

### How likely are real digits?

```python
def log_likelihood(model, x, var, K):
    mu, logvar = model.enc(x).chunk(2, -1)
    q = Normal(mu, (0.5 * logvar).exp())
    z = q.sample((K,))
    logw = (Normal(model.dec(z), var**0.5).log_prob(x).sum(-1)
            + Normal(0.0, 1.0).log_prob(z).sum(-1) - q.log_prob(z).sum(-1))
    return (torch.logsumexp(logw, 0) - math.log(K)).mean().item()

torch.manual_seed(0)
for K in (1, 10, 100, 1000):
    print(f"K = {K:4d}  bound {log_likelihood(vae, Xte, 0.02, K):.2f}")
```

Output:

```text
K =    1  bound 25.21
K =   10  bound 27.42
K =  100  bound 28.20
K = 1000  bound 28.62
```

`logsumexp` adds the weights without leaving the log scale, since the weights themselves would be too large or too small to store. With *K* = 1 this is the ELBO. The bound rises, more and more slowly. The rise of about 3 nats shows how much the simple encoder gives away.

### Common errors and how to fix them

```python
mu = torch.zeros(3, requires_grad=True)
Normal(mu, 1.0).sample().sum().backward()  # error
```

Output:

```text
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

`sample` cuts the gradient. Use `rsample`, or write μ + σε yourself.

```python
sigma = torch.tensor([0.5, -0.2])        # raw network output, used directly as σ
Normal(torch.zeros(2), sigma)  # error
```

Output:

```text
ValueError: Expected parameter scale (Tensor of shape (2,)) of distribution Normal(loc: torch.Size([2]), scale: torch.Size([2])) to satisfy the constraint GreaterThan(lower_bound=0.0), but found invalid values:
tensor([ 0.5000, -0.2000])
```

A standard deviation must be positive. Let the network give ln σ² and use `(0.5 * logvar).exp()`.

```python
vae.dec(vae.enc(Xte))  # error
```

Output:

```text
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (450x16 and 8x128)
```

The encoder returns 16 numbers, the centres and the log variances. Split them with `chunk(2, -1)` and decode a draw, or the centres alone.

### Practice examples

**Practice 1.** What is the best decoder variance for our trained model? Use the result from the text.

```python
torch.manual_seed(0)
out, _, _ = vae(Xtr)
print(f"mean squared error of draws {((out - Xtr)**2).mean():.4f}   we had set 0.02")
```

Output:

```text
mean squared error of draws 0.0149   we had set 0.02
```

The best variance for these weights is a little smaller than our setting. Training again with 0.015 would change the error in turn, so in practice σₓ² is trained together with the weights.

**Practice 2.** Do all clouds together look like the prior? Draw one code for each training digit.

```python
torch.manual_seed(0)
mu, logvar = vae.enc(Xtr).chunk(2, -1)
z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
print("averages", z.mean(0).numpy().round(1))
print("spreads ", z.std(0).numpy().round(1))
print(f"largest correlation between two code values {(torch.corrcoef(z.T) - torch.eye(8)).abs().max():.2f}")
```

Output:

```text
averages [ 0.1  0.  -0.2  0.1  0.4  0.1  0.   0.2]
spreads  [1.  1.  1.  1.  0.9 1.  1.  0.9]
largest correlation between two code values 0.34
```

The spreads are right, but one average is 0.4 away from 0, and two code values are clearly related, which they are not in the prior. This is the mismatch from the text, measured.

**Practice 3.** Compare the smoothness of samples and of real digits by the variance of their pixels.

```python
torch.manual_seed(2)
samples = vae.dec(torch.randn(2000, 8))
print(f"total pixel variance: real {Xtr.var(0).sum():.2f}, decoded centres {samples.var(0).sum():.2f}, "
      f"with decoder noise {(samples + 0.02**0.5 * torch.randn_like(samples)).var(0).sum():.2f}")
```

Output:

```text
total pixel variance: real 4.68, decoded centres 3.52, with decoder noise 4.80
```

People usually show the decoder's centre and leave out its noise. Strictly, this is not a draw from the model. The missing variance is the detail that the code could not hold.

**Practice 4.** Walk from a 0 to a 1, as in Topic 1, Practice 3.

```python
a, b = vae.enc(Xte[yte == 0][:20])[:, :8], vae.enc(Xte[yte == 1][:20])[:, :8]
for t in (0.0, 0.5, 1.0):
    mixed = (1 - t) * Xte[yte == 0][:20] + t * Xte[yte == 1][:20]
    print(f"t={t}  through the code {nearest(vae.dec((1 - t) * a + t * b)):.2f}   through the pixels {nearest(mixed):.2f}")
```

Output:

```text
t=0.0  through the code 0.82   through the pixels 0.96
t=0.5  through the code 1.47   through the pixels 1.52
t=1.0  through the code 0.84   through the pixels 0.90
```

The two paths hardly differ halfway. No smooth path leads from the ring of a 0 to the stroke of a 1 without passing shapes that nobody writes. A better code space does not change the data.

## Common mistakes

:::warning Averaging the error over pixels while summing the KL term
This silently divides the first term by the number of pixels. The code collapses, and every sample is the average picture.
:::

:::warning Reading ln σ² as σ
The sign of the mistake is hard to see, because the code still runs. Name the variable `logvar` and convert it in one place only.
:::

:::warning Watching only the total loss
Always print both terms, and the KL term for each code value. A code value with KL near 0 is not used.
:::

:::warning Comparing ELBO values across settings that change the model's likelihood
A loss that leaves out the constant with σₓ², or uses β other than 1, is not a bound on the log-likelihood. Compare the complete ELBO.
:::

:::warning Saying that a low KL term is good
It is good for sampling and bad for information. At exactly 0 the code is useless.
:::

## Key points

:::key Clouds, not points
The encoder gives a distribution for each example, and a KL term keeps all of them close to one prior. That makes the code space fit for sampling.
:::

:::key ELBO
ELBO = rebuilding term − KL term. It is a lower bound on ln *p*(**x**), and the gap is the KL divergence from the encoder to the true posterior.
:::

:::key Reparameterisation
Write **z** = **μ** + **σ** ⊙ **ε**. The gradient then reaches the encoder, with little noise.
:::

:::key The balance
The decoder variance, or β, decides how much the code may say. Too much weight on the KL term gives posterior collapse.
:::

:::key Known limits
Samples are soft, the clouds may leave holes in the prior, and separate meanings for code values cannot be expected without extra knowledge.
:::

## Exam practice

**Short questions**

1. *Why can you draw useful samples from a VAE but usually not from a plain autoencoder?* (3 marks)

   **Model answer:** In a VAE the KL term keeps the code clouds of all examples near a known prior, and the random draw trains the decoder on whole regions, not single points. A code drawn from the prior therefore falls where the decoder has been trained. A plain autoencoder has no rule for the place of its codes.

2. *A code value has μ = 2 and σ = 1. Compute its KL term.* (2 marks)

   **Model answer:** ½(4 + 1 − 1 − ln 1) = 2 nats.

3. *What does the reparameterisation trick change, and what does it not change?* (3 marks)

   **Model answer:** It writes the draw as **z** = **μ** + **σ** ⊙ **ε**, so that **z** is a differentiable function of **μ** and **σ**. The gradient can then reach the encoder. The distribution of **z** does not change, and the result is as random as before.

4. *During training the KL term of a VAE goes to 0. What has happened, and name one possible cause.* (3 marks)

   **Model answer:** The posterior has collapsed. The encoder gives the prior for every input, so the code holds no information, and the decoder answers with the average. A possible cause is a rebuilding term that is too small compared with the KL term, for example because it was averaged over pixels or because the decoder variance is too large.

**Long questions**

5. *Derive the ELBO and show that its gap to ln p(**x**) is a KL divergence. When is the gap zero?* (10 marks)

   **Model answer:** For every **z**, *p*(**x**) = *p*(**x**, **z**)/*p*(**z** | **x**). So ln *p*(**x**) = ln *p*(**x**, **z**) − ln *p*(**z** | **x**). Add and subtract ln *q*(**z** | **x**): ln *p*(**x**) = [ln *p*(**x**, **z**) − ln *q*(**z** | **x**)] + [ln *q*(**z** | **x**) − ln *p*(**z** | **x**)]. Average both sides over **z** drawn from *q*(**z** | **x**). The left side stays the same because it does not contain **z**. The first bracket gives the ELBO. The second gives KL(*q*(**z** | **x**) ‖ *p*(**z** | **x**)), which is at least 0. So ELBO ≤ ln *p*(**x**). With *p*(**x**, **z**) = *p*(**x** | **z**)*p*(**z**), the ELBO becomes E_q[ln *p*(**x** | **z**)] − KL(*q*(**z** | **x**) ‖ *p*(**z**)). The gap is zero exactly when *q*(**z** | **x**) equals the true posterior *p*(**z** | **x**). For a neural decoder the true posterior is usually not a normal distribution with independent entries, so some gap remains.

6. *A team shows blurred samples from a VAE for product photos and wants to set β to 0.01 "to make it sharper". Discuss.* (10 marks)

   **Model answer:** Two things must be kept apart: rebuilt pictures and samples. A small β lets the code carry more information, so rebuilt pictures become sharper. But the clouds then follow the prior less closely. Codes drawn from the prior may fall into places that no training example covers, and samples can get worse. With β = 0 we are back at a plain autoencoder. Also, the loss is no longer a bound on the log-likelihood, and for a normal decoder the change is the same as choosing a smaller decoder variance. The team should print both terms, look at rebuilt pictures and samples separately, and compare the clouds of all examples with the prior. Better steps: learn the decoder variance, use a stronger decoder, keep a small β but train a second model that learns to draw codes, or change to another type of generator. The blur itself has causes that β does not remove: the average answer of a normal decoder, and a training goal that prefers to cover all data.

## Sources

- [S808] Rombach and others, latent diffusion models, 2022
- [S809] Kingma and Welling, "Auto-Encoding Variational Bayes", 2013
- [S810] Kingma and Welling, "An Introduction to Variational Autoencoders", 2019
- [S811] Lucas and others, posterior collapse in linear VAEs, 2019
- [S812] Locatello and others, disentangled representations, 2018
- [S813] Gómez-Bombarelli and others, molecules, 2016
- [S814] van den Oord and others, VQ-VAE, 2017
- [S815] Burda and others, importance weighted autoencoders, 2015
- [S816] Liang and others, recommendations, 2018
- [S817] PyTorch 2.16, documentation text of `torch.distributions`
- Data: [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
