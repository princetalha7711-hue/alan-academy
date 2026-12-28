# Topic 5: Judging generated results

## What you will learn

By the end of this topic you can:

- compute the Fréchet distance between real and generated examples, by hand and in code
- name six ways in which such a score misleads, and show each one with an experiment
- separate quality from variety with precision and recall
- plan a fair test with people, and say how sure its result is
- describe, with country and date, some rules about generated content, and check your own work for copying, consent and marking

**What you need first:** Topics 1 to 4, a classifier and its features from Module 5, and precision, recall and confidence from Module 3, Topic 6.

## The idea in plain words

A classifier is right or wrong, and we can count. A generator has no right answer. If you ask for a cat, a million different pictures would do. So how do we know whether a model is good?

There are three questions, and they need different tools:

1. **Do the results look like the real thing?** Compare many made examples with many real ones, using numbers.
2. **Do people find them good, true and useful?** Ask people, in a test that is fair.
3. **May and should this be made at all?** No score can answer this. It concerns the people whose work and faces are in the data, and those who see the result.

**An everyday comparison.** A new baker wants to copy the bread of a famous shop. You can weigh and measure the loaves, let customers taste without knowing which is which, and ask whether the recipe was stolen. A good answer to one question says nothing about the others.

**Where the comparison stops being true.** You can judge one loaf. The most common score for generators cannot judge one picture. It only compares two *collections*.

## Formal definition

:::definition Fréchet distance between two normal distributions
The **Fréchet distance** compares two normal distributions by their averages and their covariances. It is 0 only if both agree.
:::

:::formula Fréchet distance
**d² = ‖μ₁ − μ₂‖² + trace(Σ₁ + Σ₂ − 2(Σ₁Σ₂)^½)**

- **μ**₁, **μ**₂: the average vectors of the two collections
- **Σ**₁, **Σ**₂: their covariance matrices
- trace: the sum of the entries on the diagonal
- (·)^½: the matrix square root, a matrix that gives **Σ**₁**Σ**₂ when it is multiplied by itself
:::

:::definition Fréchet Inception Distance (FID)
The **FID** is the squared Fréchet distance *d²* between real and generated pictures, computed on the features of one particular network, an Inception-v3 classifier. Lower is better.
:::

:::definition Precision and recall of a generator
The **precision** is the share of generated examples that lie close to real ones. The **recall** is the share of real examples that lie close to generated ones.
:::

:::definition Deepfake
A **deepfake** is a generated or changed picture, sound recording or video that seems to show a real person or event genuinely, although it does not.
:::

The FID was introduced by Heusel and others in 2017 for judging GANs [S863]. Inception-v3 describes a picture by **2,048** features before its last layer [S872]. Precision and recall for generators follow the idea of Kynkäänniemi and others [S865].

## How it works

### FID and its limits

**Why not compare pixels?** Two pictures of the same cat, moved by one pixel, differ in almost every number. We need a description of the content. The features of a trained classifier are such a description. So: send many real and many generated pictures through the network, and compare the two clouds of feature vectors.

**Why the Fréchet distance?** Imagine that each point of cloud 1 is moved to a point of cloud 2, so that the average squared path is as short as possible. For two normal clouds, this shortest value has the closed formula above. For a single feature it becomes very simple:

:::formula The case of one feature
**d² = (μ₁ − μ₂)² + (σ₁ − σ₂)²**

- μ, σ: average and standard deviation of the feature in each collection
:::

The first part notices when the typical picture is different. The second notices when the variety is different. A model that always makes the same good picture has almost no variety and is punished.

:::warning Our score is not the FID
The weights of Inception-v3 cannot be used here, and digits of 8 × 8 pixels would not suit it. We compute the same distance on the features of **our own small digit classifier**. We call it the **digit distance**. Its values cannot be compared with any published FID.
:::

![Six rows of eight small digits with a distance beside each row. Training pictures 2.0, diffusion model 4.0, with strong guidance 10.9, trained briefly 14.3, random pictures with the right mean and covariance 20.5, and real test pictures moved by one pixel 134.9.](images/topic-5-rows.svg)

*What to notice: from row 1 to row 5 the score agrees with the eye. The last row is the surprise: these are real digits, perfectly readable, and they have by far the worst score.*

**Limit 1. It depends on the preparation of the pictures.** The last row shows this. A person does not mind the shift, but our small network has only seen centred digits. For the real FID, Parmar and others found that the way of making pictures smaller, and even JPEG compression, changes the score clearly [S868]. So compare only scores that were computed with the same program.

**Limit 2. It depends on the number of pictures.** Compare real pictures with other real pictures. The distance should be 0. It is not, because averages and covariances from a sample contain chance errors, and squared errors cannot cancel. For the averages alone, the expected value is trace(**Σ**)(1/*n*₁ + 1/*n*₂) even if both collections come from the same source. It shrinks like 1/*n*.

![Line graph of the distance between two collections of real digits against the size of the smaller one. It falls from 34.1 with 25 pictures to 17.9, 8.9, 4.6, 2.8 and 1.9 with 800. Error bars also shrink.](images/topic-5-samplesize.svg)

*What to notice: at first, each doubling roughly halves the distance. A model tested with 50 pictures looks far worse than the same model tested with 800.*

Worse, the size of this bias differs from model to model, so using the same *n* for all does not fully repair it. Chong and Forsyth suggest measuring at several *n* and extending the line to infinitely many pictures [S864].

**Limit 3. It only sees averages and covariances.** Two clouds can agree in both and still look different, as you will see in the code with a ring and a round cloud. For the 2,048 features of Inception, there is a further trap: a covariance matrix from fewer than 2,049 pictures cannot have full rank.

**Limit 4. It depends on the network behind it.** A feature that the network ignores is invisible to the score. Stein and others compared 17 measures with a test that they call the largest with human judges so far. The measures did not match what the judges saw. Diffusion models looked more realistic to people than the FID suggested, and one cause was the Inception network. They recommend features from a network trained without labels [S867].

**Limit 5. It mixes quality and variety.** Both strong guidance and short training give a poor score, for opposite reasons. Precision and recall tell them apart. What does "close" mean here? Draw a circle around each point of a collection that just reaches its third nearest neighbour. A point is close to the collection if it lies in at least one of the circles.

![Scatter plot of precision against recall. Training pictures: 0.92 and 0.93. Diffusion: precision 0.92, recall 0.78. Strong guidance: 0.86 and 0.21. Brief training: 0.71 and 0.76. Random pictures: 0.55 and 0.78. Twenty repeated pictures: 1.00 and 0.00.](images/topic-5-precision.svg)

*What to notice: guidance moves the model to the left, which means less variety. Too little training moves it down, which means less quality. Twenty real pictures repeated again and again have perfect precision.*

**Limit 6. It rewards copying.** The best row in the first picture is the training pictures themselves. A model that stores and repeats them would win. Stein and others also found that today's measures cannot separate memorising from other faults in a reliable way [S867]. So always add a direct check: how far is each generated example from its nearest training example, compared with new real examples?

**A test of use.** Often the best question is not "how close?" but "is it good for the job?" If synthetic data are meant for training, then train on the synthetic data and test on **real** data. The result has a unit that everybody understands.

### Human judgement

People notice what no feature network was trained for: six fingers, a shadow on the wrong side, an insult. But a test with people can be careless too.

**Three common designs:**

| Design | Question | Result |
|---|---|---|
| Real or made? | "Was this picture made by a computer?" | Share of generated pictures taken for real |
| Pairs | "Which of the two is better?" | Share of votes for each model |
| Scale | "How well does it fit the text, from 1 to 5?" | Average per model |

Zhou and others built a test of the first kind. In one version, pictures are shown for a limited time, and the time is measured at which people begin to tell real from made. In the cheaper version there is no time limit, and errors are counted [S866].

**Rules for a fair test:**

- **Blind and mixed.** Nobody knows which model made what, and real examples are among them. The order is random for each person.
- **All or random, never hand-picked.** Show the first 50 results, not the best 50.
- **One clear question.** "Good" can mean sharp, beautiful, true or safe. Ask for one at a time.
- **The right judges.** Whether a scan is plausible must be judged by a radiologist.
- **Plan first.** Fix the number of people, the question and the analysis before you see the results.

**How sure is the result?** If a share *p* of *n* independent votes says "real", chance alone gives this range:

:::formula 95% interval for a share
**p ± 1.96 · √(p(1 − p)/n)**

- *p*: the measured share
- *n*: the number of **independent** votes; the formula is a good approximation if *n* is large and *p* is not close to 0 or 1
:::

The word "independent" matters. Thirty votes from one person are not thirty people. Some judges are strict with everything. Suppose each of several judges gives *m* votes, and two votes of the same judge have the correlation ρ. In the variance of the average, every vote then also carries the shared part of the *m* − 1 others. The variance grows by the factor 1 + (*m* − 1)ρ. The votes are worth only as many as this:

:::formula Effective number of votes
**n_eff = n / (1 + (m − 1)ρ)**

- *n*: all votes; *m*: votes for each judge
- ρ: the correlation between two votes of the same judge, usually between 0 and 1
:::

More judges help more than more questions for each judge.

**Do the judges agree?** If two judges both say "good" in 90% of the cases, they will often agree by accident. **Cohen's kappa** corrects for this: κ = (*p*ₒ − *p*ₑ)/(1 − *p*ₑ), where *p*ₒ is the share of agreement that was seen, and *p*ₑ the share expected by chance [S873]. Low agreement often means that the question was unclear.

**What people miss.** Judges see single pictures. They cannot notice that a model never makes older women, or that a picture is a copy of a training example. Numbers and people have different blind spots, so use both.

### Consent, copyright and misuse

This part describes facts and good practice. It is not legal advice. Rules differ between countries and change quickly. Everything below was read again on **28 December 2026**. For a real project, ask someone who knows the law of the countries concerned.

**Consent.** A public picture is not the same as a permitted one. A person who shares a holiday photo has agreed to friends seeing it, and not to a model learning their face. There is also a technical problem. After training, a photo can be deleted from the folder, but its influence remains in the weights. Single training pictures, even of individual people, have been extracted from large models [S861]. So consent has to be settled *before* training.

**Copyright.** Two questions are often mixed up. May works be used to *train* a model? And does the *output* copy a work? One court case shows how fine the lines are:

- **United Kingdom, High Court, 4 November 2025, Getty Images v Stability AI.** The picture agency sued the maker of a picture generator. During the trial it dropped its main claims about training. One difficulty was where the training had taken place. The judge decided that the weights of the model did not store or contain copies of the agency's pictures, so the remaining copyright claim, about dealing in an infringing copy, failed. The agency won a small part about its trade marks, because some outputs showed its watermark. Permission to appeal that copyright point was given on **17 December 2025**, and the result of the appeal was not known to us [S870].

This is a decision for one country and one set of facts. It did not decide whether training on protected pictures in the United Kingdom is allowed.

**Misuse.** The same tool that makes a birthday card can make a false statement by a politician, or an intimate picture of someone who never agreed. Two examples of rules:

- **United States, TAKE IT DOWN Act, signed on 19 May 2025.** Since 19 May 2026, covered platforms must offer a way to report intimate pictures that were shared without consent, real or generated. They must remove them within **48 hours** of a valid request [S871].
- **European Union, AI Act, Regulation (EU) 2024/1689, Article 50, in application since 2 August 2026.** Providers must mark generated sound, pictures, video and text in a form that machines can read. Those who use a system to publish deepfakes must say that the content is artificial, with a lighter duty for clearly artistic or satirical works. For systems that were already on the market before that date, the marking had to be in place by **2 December 2026** [S869].

**How can content be marked?** There are three ways, and each can fail:

| Way | Idea | Weakness |
|---|---|---|
| Visible label | A line such as "made with AI" | Can be cut off |
| Data in the file | A signed record of origin and changes | Lost when someone takes a screenshot |
| Hidden watermark | A weak pattern spread over all pixels | Can be damaged by blurring, resizing or an attack |

A missing mark never proves that something is genuine. Programs that try to recognise generated content without a mark make errors in both directions, and example 3 shows what this does to innocent people.

![Five boxes from left to right, data, training, testing, release and use, each with short questions such as: who is shown, does it copy, is it marked as generated, who can complain. An arrow leads from use back to data.](images/topic-5-questions.svg)

*What to notice: responsibility is not a last step before release. Most questions can only be answered cheaply at the beginning.*

**A list for your own projects:**

1. Write down for each source of data: origin, licence, date, and who is shown in it.
2. Use data with a licence that allows your purpose, or ask. If people can be recognised, get their agreement, or do without them.
3. Do not imitate a real person's face or voice without their clear agreement. Do not offer this to others without a check.
4. Test for copies and for missing groups, and publish the results, also the poor ones.
5. Mark generated results, and say so where people see them.
6. Give people a way to complain, and decide in advance who answers and how fast.
7. If a use could seriously hurt someone, not building it is a proper engineering decision.

**Open problems.** How can the influence of one person's data be removed from trained weights without training again? Can a hidden mark be made that survives every attack? How should artists be paid when nobody can say which picture influenced which output? And how can we measure whether a result is *true*, not only realistic?

## Examples

:::example 1. By hand: one feature
Real pictures have the average 5 and standard deviation 2. Model A has 5 and 1. Model B has 6 and 2. Then *d²* for A is 0 + (2 − 1)² = 1, and for B it is 1 + 0 = **1**. The scores are equal, but the faults are not: A has too little variety, and B is shifted. One number cannot tell you which.
:::

:::example 2. By hand: how sure is a test with people?
Of 300 votes on generated pictures, 120 say "real". So *p* = 0.40, and √(0.4 × 0.6/300) = 0.028. The interval is 0.40 ± 0.055, from **34.5%** to **45.5%**. But only 10 people gave 30 votes each, with ρ = 0.1. The factor is 1 + 29 × 0.1 = 3.9, so the votes are worth 300/3.9 = 77. The interval becomes 0.40 ± 0.109, from **29%** to **51%**: twice as wide.
:::

:::example 3. In between: a detector and a class of students
A program finds 95% of generated essays and wrongly reports 5% of honest ones (made-up numbers). Of 1,000 essays, 100 were generated. It reports 95 of these and 45 of the 900 honest ones. So 45 of 140 reports, **32%**, hit an innocent student. If only 20 essays were generated, it would be 49 of 68, or **72%**. A report from such a program is not proof.
:::

:::example 4. Realistic: choosing a guidance weight for a hospital
A team generates scans to train a classifier. With strong guidance, two doctors find the scans more convincing. But recall falls from 0.78 to 0.21, and the classifier that was trained on them is worse on real patients. The team chooses weak guidance, although the single pictures look less perfect. The numbers for recall are those of our digits. The story is made up.
:::

## Real-world use

:::realworld Medicine: experts must look
The authors of RoentGen let experts judge the quality of generated chest X-rays and whether they fit the text [S859]. They also tested the use: does a classifier improve with them? A general score such as the FID could not have answered either question.
:::

:::realworld Finance: synthetic customers
Imagine a bank that wants to share a table without sharing its customers. Models such as TabDDPM are suggested for this [S860]. Two checks belong together: does a model trained on the synthetic table work on real customers, and is any synthetic row almost identical to a real one?
:::

:::realworld Tech: a watermark in the wrong place
In the case above, a picture generator had learned so much from an agency's pictures that some outputs carried a version of its watermark [S870]. Looking at samples from known sources *before* the release can reveal such traces of the training data.
:::

:::realworld Research: which score is believed
The comparison by Stein and others tested 17 measures, and found that good diffusion models had been treated unfairly by them [S867]. When a measure is wrong, a whole field can steer in the wrong direction.
:::

## Code

### Data, distance and a check of the formula

```python
import math, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

torch.set_num_threads(1)
D, digit = load_digits(return_X_y=True)
D, digit = torch.tensor(D / 8 - 1, dtype=torch.float32), torch.tensor(digit)   # pixels from -1 to 1
order = torch.randperm(1797, generator=torch.Generator().manual_seed(0))
train_x, train_y = D[order[:900]], digit[order[:900]]
real, real_y = D[order[900:]], digit[order[900:]]                              # never used in training

def frechet(a, b):
    a, b = a.double(), b.double()
    A, B = torch.atleast_2d(torch.cov(a.T)), torch.atleast_2d(torch.cov(b.T))
    value, vector = torch.linalg.eigh(A)
    root = vector @ torch.diag(value.clamp(min=0).sqrt()) @ vector.T            # square root of A
    cross = torch.linalg.eigvalsh(root @ B @ root).clamp(min=0).sqrt().sum()
    return (((a.mean(0) - b.mean(0))**2).sum() + A.trace() + B.trace() - 2 * cross).item()

g = torch.Generator().manual_seed(0)
a = 1 + 2 * torch.randn(100_000, 1, generator=g)
b = 4 + 1 * torch.randn(100_000, 1, generator=g)
print("by hand (1-4)² + (2-1)² = 10   by function", round(frechet(a, b), 2))
print("average squared path, points paired by size:", round(((a.sort(0).values - b.sort(0).values)**2).mean().item(), 2))
print("average squared path, points paired at random:", round(((a - b)**2).mean().item(), 2))
```

Output:

```text
by hand (1-4)² + (2-1)² = 10   by function 10.01
average squared path, points paired by size: 10.01
average squared path, points paired at random: 14.03
```

- `torch.linalg.eigh` splits a symmetric matrix into eigenvalues and directions. With the roots of the eigenvalues one can build the root of the matrix.
- **Σ**₁**Σ**₂ is not symmetric, but `root @ B @ root` is, and it has the same eigenvalues. We need only their roots, since the trace is the sum of the eigenvalues.
- The last two lines confirm the picture of moved points: the best pairing costs 10, and a random one costs more.

### Our own feature network

```python
torch.manual_seed(0)
net = nn.Sequential(nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU()), nn.Linear(16, 10))
opt = torch.optim.Adam(net.parameters(), 3e-3)
for _ in range(600):
    i = torch.randint(0, 900, (128,))
    loss = F.cross_entropy(net(train_x[i]), train_y[i])
    opt.zero_grad(); loss.backward(); opt.step()
features = net.requires_grad_(False)[0]                       # everything before the last layer
print(f"accuracy on new digits {(net(real).argmax(1) == real_y).float().mean():.3f}, features per picture {features(real).shape[1]}")
```

Output:

```text
accuracy on new digits 0.961, features per picture 16
```

### Two diffusion models to judge

This is the model from Topic 4, for 64 pixels and 10 classes. One copy is trained for 2,500 steps, the other for only 200.

```python
T = 200
beta = torch.linspace(1e-4, 0.05, T)
abar = torch.cumprod(1 - beta, 0)

class Denoiser(nn.Module):
    def __init__(self, d=64, h=256, classes=10):
        super().__init__()
        self.label = nn.Embedding(classes + 1, 32)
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

def train(steps):
    torch.manual_seed(0)
    m = Denoiser()
    opt = torch.optim.Adam(m.parameters(), 2e-3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, 900, (128,))
        c = torch.where(torch.rand(128) < 0.15, 10, train_y[i])
        t = torch.randint(0, T, (128,))
        eps = torch.randn(128, 64)
        a = abar[t][:, None]
        loss = F.mse_loss(m(a.sqrt() * train_x[i] + (1 - a).sqrt() * eps, t, c), eps)
        opt.zero_grad(); loss.backward(); opt.step(); decay.step()
    return m.requires_grad_(False)

def generate(m, c, w=0.0, S=50, seed=0):                      # DDIM with η = 0
    x = torch.randn(len(c), 64, generator=torch.Generator().manual_seed(seed))
    visit = torch.linspace(T - 1, 0, S).round().long().tolist()
    for t, s in zip(visit, visit[1:] + [None]):
        now, then = abar[t], abar[s] if s is not None else torch.tensor(1.0)
        k = torch.full((len(c),), t)
        eps = m(x, k, c)
        if w:
            eps = (1 + w) * eps - w * m(x, k, torch.full_like(c, 10))
        x = then.sqrt() * (x - (1 - now).sqrt() * eps) / now.sqrt() + (1 - then).sqrt() * eps
    return x.clamp(-1, 1)

long, short = train(2500), train(200)
c = train_y[:897]                                             # ask for the same digits as in the training set
g = torch.Generator().manual_seed(0)
spread = torch.linalg.cholesky(torch.cov(train_x.T) + 1e-4 * torch.eye(64))
cloud = (train_x.mean(0) + torch.randn(897, 64, generator=g) @ spread.T).clamp(-1, 1)
moved = torch.roll(real.reshape(-1, 8, 8), 1, dims=2).flatten(1)
sets = {"training pictures": train_x[:897], "diffusion w=0": generate(long, c), "diffusion w=4": generate(long, c, 4.0),
        "trained briefly": generate(short, c), "random cloud": cloud,
        "20 repeated": train_x[:20].repeat(45, 1)[:897], "moved one pixel": moved}
```

`cloud` contains random pictures whose pixels have (almost) the same averages and covariances as the training pictures. `torch.roll` moves each picture one pixel to the right.

### Scores side by side

```python
def share_near(a, b, k=3):
    radius = torch.cdist(b, b).kthvalue(k + 1).values         # +1: each point is its own nearest neighbour
    return (torch.cdist(a, b) <= radius).any(1).float().mean().item()

fr = features(real)
print("                   digit distance   on pixels   precision   recall")
for name, s in sets.items():
    f = features(s)
    print(f"{name:18s}{frechet(f, fr):12.1f}{frechet(s, real):14.2f}{share_near(f, fr):11.2f}{share_near(fr, f):10.2f}")
```

Output:

```text
                   digit distance   on pixels   precision   recall
training pictures          2.0          0.31       0.92      0.93
diffusion w=0              4.0          0.75       0.92      0.78
diffusion w=4             10.9          2.62       0.86      0.21
trained briefly           14.3          1.27       0.71      0.76
random cloud              20.5          1.11       0.55      0.78
20 repeated               15.4          6.55       1.00      0.00
moved one pixel          134.9         20.30       0.36      0.31
```

Compare "trained briefly" with "random cloud". On the features, the briefly trained model is better. Directly on pixels, the random cloud wins, although nobody can read its digits. The same formula with another description of the pictures reverses the order.

**The settings that decide a score**

| Setting | Meaning | Here | What changes |
|---|---|---|---|
| feature network | What the pictures are described by | our classifier, 16 features | May reverse the order of models |
| number of pictures | Size of both collections | 897 | Fewer: larger distance, even for perfect models |
| preparation | Cutting, resizing, saving | none | A shift of one pixel gives 134.9 |
| `k` in `share_near` | Which neighbour sets the radius | 3 | Larger: bigger circles, so both shares rise |

```python
f = features(sets["diffusion w=4"])
for k in (1, 3, 10):
    print(f"k={k:2d}  precision {share_near(f, fr, k):.2f}  recall {share_near(fr, f, k):.2f}")
```

Output:

```text
k= 1  precision 0.52  recall 0.09
k= 3  precision 0.86  recall 0.21
k=10  precision 1.00  recall 0.47
```

### The effect of the sample size

```python
g = torch.Generator().manual_seed(4)
for n in (50, 100, 200, 400, 800):
    values = []
    for _ in range(40):
        q = order[torch.randperm(1797, generator=g)]
        values.append(frechet(features(D[q[:n]]), features(D[q[n:n + 800]])))
    print(f"{n:3d} real pictures against 800 other real ones: {np.mean(values):5.1f} (spread {np.std(values):.1f})")
```

Output:

```text
 50 real pictures against 800 other real ones:  16.8 (spread 5.3)
100 real pictures against 800 other real ones:   9.0 (spread 3.6)
200 real pictures against 800 other real ones:   4.9 (spread 1.8)
400 real pictures against 800 other real ones:   2.9 (spread 1.2)
800 real pictures against 800 other real ones:   1.8 (spread 0.6)
```

The diffusion model has a distance of 4.0 with 897 pictures. Real pictures have a larger one if you only use 200 of them. A score without its sample size says nothing.

### Same average, same covariance, different shape

```python
g = torch.Generator().manual_seed(0)
angle = torch.rand(20_000, generator=g) * 2 * math.pi
ring = 2**0.5 * torch.stack([angle.cos(), angle.sin()], 1)
disc = torch.randn(20_000, 2, generator=g)
print("distance", round(abs(frechet(ring, disc)), 3), "  smallest distance from the centre:",
      round(ring.norm(dim=1).min().item(), 2), "and", round(disc.norm(dim=1).min().item(), 2))
```

Output:

```text
distance 0.0   smallest distance from the centre: 1.41 and 0.0
```

The ring is empty inside, and the round cloud is fullest there. The Fréchet distance sees no difference.

### Is it useful, and is it copied?

```python
def usefulness(x, y):
    return LogisticRegression(max_iter=1000).fit(x, y).score(real, real_y)

print(f"trained on real digits      {usefulness(train_x, train_y):.3f}")
for name in ("diffusion w=0", "diffusion w=4", "trained briefly"):
    print(f"trained on {name:16s} {usefulness(sets[name], c):.3f}")

new = torch.cdist(real, train_x).min(1).values                # how close do new real digits come?
limit = torch.quantile(new, 0.01)
for name in ("training pictures", "diffusion w=0"):
    d = torch.cdist(sets[name], train_x).min(1).values
    print(f"{name}: {(d < limit).float().mean():.1%} are closer to a training picture than 99% of new real digits")
```

Output:

```text
trained on real digits      0.965
trained on diffusion w=0    0.945
trained on diffusion w=4    0.867
trained on trained briefly  0.922
training pictures: 100.0% are closer to a training picture than 99% of new real digits
diffusion w=0: 0.3% are closer to a training picture than 99% of new real digits
```

A classifier that has only seen generated digits recognises **94.5%** of the real ones, against 96.5% after real training data. With strong guidance it is only 86.7%. The copy check finds the training pictures at once, and hardly anything in the output of the model. On faces or artwork, a simple distance between pixels would miss many copies, for example mirrored ones. There one compares features, and people look at the closest pairs.

### Judging the judges

The votes are made up: 12 judges, 25 pictures each, and some judges are stricter than others.

```python
rng = np.random.default_rng(0)
habit = np.clip(rng.normal(0.4, 0.2, 12), 0, 1)               # each judge's own tendency to say "real"
votes = rng.random((12, 25)) < habit[:, None]
p, n = votes.mean(), votes.size
half = 1.96 * (p * (1 - p) / n)**0.5
again = [votes[rng.integers(0, 12, 12)].mean() for _ in range(4000)]
print(f"share 'real' {p:.1%}")
print(f"as if all votes were independent: {p - half:.1%} to {p + half:.1%}")
print("drawing whole judges again:       {:.1%} to {:.1%}".format(*np.quantile(again, [0.025, 0.975])))
```

Output:

```text
share 'real' 37.0%
as if all votes were independent: 31.5% to 42.5%
drawing whole judges again:       28.7% to 45.3%
```

The second method is a **bootstrap**: it draws 12 judges from the 12, with repetition, 4,000 times, and looks at how much the result moves. It draws whole judges, so it respects that votes of the same person belong together. Its interval is wider, and more honest.

**The settings of `cohen_kappa_score`** [S873]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `y1`, `y2` | Labels from the two judges | Must be given | The order of the two makes no difference |
| `weights` | How different kinds of disagreement count | `None`: all alike | `"linear"` or `"quadratic"`: 1 against 5 counts more than 4 against 5 |

```python
first  = [5, 4, 4, 2, 1, 3, 5, 2, 4, 1]
second = [4, 4, 5, 2, 2, 3, 5, 1, 4, 1]
same = np.mean(np.array(first) == np.array(second))
print(f"same mark {same:.0%}")
for weights in (None, "linear", "quadratic"):
    print(f"weights={weights}: kappa {cohen_kappa_score(first, second, weights=weights):.2f}")
```

Output:

```text
same mark 60%
weights=None: kappa 0.49
weights=linear: kappa 0.75
weights=quadratic: kappa 0.90
```

The judges never differ by more than one point. Without weights, this counts as full disagreement, so kappa looks poor. For marks on a scale, use weights.

### Common errors and how to fix them

```python
frechet(features(real), real)  # error
```

Output:

```text
RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (16x16 and 64x64)
```

The two collections have 16 and 64 numbers for each example. Use the same features for both.

```python
torch.linalg.cholesky(torch.cov(train_x.T))  # error
```

Output:

```text
_LinAlgError: linalg.cholesky: The factorization could not be completed because the input is not positive-definite (the leading minor of order 1 is not positive-definite).
```

Some corner pixels are always empty, so the covariance matrix has zero eigenvalues. Add a small number to the diagonal, as we did above. In `frechet` we avoided the problem by using eigenvalues.

A silent error is worse:

```python
print("with the training set as reference:", round(frechet(features(sets["training pictures"]), features(train_x)), 2))
print("with new pictures as reference:    ", round(frechet(features(sets["training pictures"]), fr), 2))
```

Output:

```text
with the training set as reference: 0.0
with new pictures as reference:     1.97
```

If the training pictures serve as the reference, a model that only copies gets a nearly perfect score. Always write down which pictures were used as the reference.

### Practice examples

**Practice 1.** Check example 1.

```python
for name, (m, s) in {"A": (5, 1), "B": (6, 2)}.items():
    print(name, (5 - m)**2 + (2 - s)**2)
```

Output:

```text
A 1
B 1
```

**Practice 2.** Check example 2, and see what more judges would change if the total stays 300.

```python
for judges in (10, 30, 300):
    m = 300 // judges
    eff = 300 / (1 + (m - 1) * 0.1)
    print(f"{judges:3d} judges with {m:2d} votes each: worth {eff:3.0f} votes, 40% ± {1.96 * (0.24 / eff)**0.5:.1%}")
```

Output:

```text
 10 judges with 30 votes each: worth  77 votes, 40% ± 10.9%
 30 judges with 10 votes each: worth 158 votes, 40% ± 7.6%
300 judges with  1 votes each: worth 300 votes, 40% ± 5.5%
```

**Practice 3.** Which digits does the model with strong guidance leave out? Compute the recall for each class.

```python
strong = features(sets["diffusion w=4"])
radius = torch.cdist(strong, strong).kthvalue(4).values
covered = (torch.cdist(fr, strong) <= radius).any(1)
for d in range(10):
    print(d, f"{covered[real_y == d].float().mean():.2f}", end="   ")
print()
```

Output:

```text
0 0.22   1 0.27   2 0.30   3 0.10   4 0.19   5 0.28   6 0.20   7 0.14   8 0.10   9 0.23
```

One average recall can hide a class that is almost gone. With people instead of digits, this is a question of fairness.

**Practice 4.** Hide a weak pattern in generated digits, find it again, and then blur the pictures.

```python
key = torch.randint(0, 2, (64,), generator=torch.Generator().manual_seed(99)).float() * 2 - 1
plain = sets["diffusion w=0"]
marked = plain + 0.1 * key                                    # +0.1 or -0.1 on each pixel
def score(x):
    return ((x - train_x.mean(0)) * key).mean(1)              # large if the pattern is present
def blur(x):
    return F.avg_pool2d(F.pad(x.reshape(-1, 1, 8, 8), (1, 1, 1, 1), value=-1.0), 3, 1).flatten(1)
truth = [0] * 897 + [1] * 897
print(f"found in clean copies: AUC {roc_auc_score(truth, torch.cat([score(plain), score(marked)])):.2f}")
print(f"found after blurring:  AUC {roc_auc_score(truth, torch.cat([score(blur(plain)), score(blur(marked))])):.2f}")
print(f"digit distance without and with mark: {frechet(features(plain), fr):.1f}, {frechet(features(marked), fr):.1f}")
```

Output:

```text
found in clean copies: AUC 0.93
found after blurring:  AUC 0.50
digit distance without and with mark: 4.0, 6.6
```

The simple mark can be found by anyone who knows the key, and it raises the distance from 4.0 to 6.6. One blur removes it: 0.50 is guessing. Real systems are much stronger, but they face the same three-way trade-off between hidden, robust and harmless.

**Practice 5.** Check example 3.

```python
for generated in (100, 20):
    right, wrong = 0.95 * generated, 0.05 * (1000 - generated)
    print(f"{generated} generated essays: {wrong / (right + wrong):.0%} of the reports are wrong")
```

Output:

```text
100 generated essays: 32% of the reports are wrong
20 generated essays: 72% of the reports are wrong
```

## Common mistakes

:::warning Comparing scores from different papers
Other pictures, another size, another number or another program: each changes the FID. Compute all scores yourself in the same way, or do not compare.
:::

:::warning Showing the best samples
Hand-picked pictures show what is possible, not what is usual. Show random ones, and say how they were chosen.
:::

:::warning Treating all votes as independent
Many votes from few people look like strong evidence, and are not. Count judges, not only votes.
:::

:::warning "It is on the internet, so it is free"
Being visible is not a licence, and it is not consent.
:::

:::warning Trusting a detector as proof
When most content is honest, even a good detector accuses many innocent people.
:::

## Key points

:::key FID compares two collections
It is the Fréchet distance between averages and covariances of Inception features. Lower is better. It says nothing about a single picture.
:::

:::key Six limits
Preparation, number of pictures, only averages and covariances, the network behind it, quality mixed with variety, and a reward for copying.
:::

:::key Several measures together
Report a distance, precision and recall, a copy check, a test of use on real data, and the judgement of people.
:::

:::key A fair human test
Blind, random, one clear question, suitable judges, a plan made beforehand, and an interval that counts judges.
:::

:::key Responsibility begins with the data
Settle origin, licence and consent before training. Mark the results. Offer a way to complain. Rules depend on country and date.
:::

## Exam practice

**Short questions**

1. *One feature has average 3 and standard deviation 1 for real pictures, and average 5 and standard deviation 4 for generated ones. Compute the squared Fréchet distance.* (2 marks)

   **Model answer:** (3 − 5)² + (1 − 4)² = 4 + 9 = 13.

2. *Two halves of the same real data set have an FID above 0. Explain why.* (3 marks)

   **Model answer:** Averages and covariances are estimated from samples and contain chance errors. The distance is built from squared differences, so the errors cannot cancel, and the result is above 0 on average. The effect shrinks roughly like 1/*n*.

3. *A model has precision 0.95 and recall 0.10. Describe it and name a possible cause.* (3 marks)

   **Model answer:** Nearly every generated example looks like real data, but only a small part of the real variety is covered. Possible causes are mode collapse in a GAN, very strong guidance, or a model that repeats a few examples.

4. *In a pair test, 56 of 100 independent votes prefer model A. Is A better?* (3 marks)

   **Model answer:** The interval is 0.56 ± 1.96 × √(0.56 × 0.44/100) = 0.56 ± 0.097, so from 46% to 66%. It contains 50%, so the test does not show a difference.

5. *Why should consent be settled before training and not after?* (2 marks)

   **Model answer:** After training, the influence of a picture is spread over the weights. Deleting the file does not remove it, and single examples have been extracted from trained models.

**Long questions**

6. *A company reports: "Our new model has an FID of 9, our rival's paper says 12, so ours is better." Discuss this claim.* (12 marks)

   **Model answer:** The claim compares numbers from two sources. First, the FID depends on preparation: resizing and compression alone can change it. Second, it depends on the number of pictures, with a bias that also differs between models. Both must be tested with the same program, the same number of pictures and the same reference pictures. Third, the reference matters: if it is the training set, copying is rewarded. Fourth, the difference may lie within the spread of repeated runs, which is not given. Fifth, even a fair difference would only concern averages and covariances of Inception features. These agree only partly with human judgement. Sixth, one number does not show whether quality or variety improved. To support the claim, the company should compute both scores itself in the same way with several random seeds, report precision and recall, check for copies, let people compare random samples blindly with enough judges, and test the intended use. Until then one can only say that the claim is not shown.

7. *You want to publish a generator that makes portraits. Describe what you would check about data, copies, variety, marking and misuse before the release. Name one existing rule with its country or region and date.* (12 marks)

   **Model answer:** *Data:* a list of all sources with origin, licence and date. Portraits show recognisable people, so I would use only pictures whose subjects agreed to this purpose, and record how someone can withdraw before training. *Copies:* for many outputs, find the nearest training portraits in a feature space, compare with the distance of new real portraits, and let people look at the closest pairs. *Variety:* precision and recall for each group of age, skin tone and gender presentation, not only on average, since guidance removes rare cases first. *Marking:* a visible note, a record in the file and a hidden watermark, together with the statement that a missing mark proves nothing. *Misuse:* no portraits of named real people without their agreement, a way to report abuse, a responsible person and a time limit, and a test by people who try to break the rules. *Rule:* in the European Union, Article 50 of the AI Act has applied since 2 August 2026. It requires providers to mark generated pictures in a machine-readable form, and those who publish deepfakes to say so. Another correct example is the TAKE IT DOWN Act in the United States, signed on 19 May 2025. Finally, I would get advice for each country in which the service is offered, and I would not publish if the open risks are too high.

## Sources

- [S859] Chambon and others, "RoentGen", 2022
- [S860] Kotelnikov and others, "TabDDPM", 2022
- [S861] Carlini and others, "Extracting Training Data from Diffusion Models", 2023
- [S863] Heusel and others, the paper that introduced the FID, 2017
- [S864] Chong and Forsyth, "Effectively Unbiased FID and Inception Score and where to find them", 2019
- [S865] Kynkäänniemi and others, improved precision and recall, 2019
- [S866] Zhou and others, "HYPE", 2019
- [S867] Stein and others, "Exposing flaws of generative model evaluation metrics", 2023
- [S868] Parmar, Zhang and Zhu, resizing and FID, 2021
- [S869] Law & Technology, Article 50 of the AI Act and its guidelines, 22 November 2026
- [S870] CMS case tracker, Getty Images v Stability AI
- [S871] Federal Trade Commission, United States, TAKE IT DOWN Act, 19 May 2026
- [S872] torchvision, source of `Inception3`
- [S873] scikit-learn, documentation text of `cohen_kappa_score`
- Data: [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-5-graphs.py`.
