# Topic 5: Explaining, fairness and safety

## What you will learn

By the end of this topic you can:

- ask a network which pixels it used, and test whether the explanation can be trusted
- calculate four fairness measures, and prove why they cannot all hold at once
- show how small aimed changes break a network, train a stronger one, and test it honestly
- read a certified radius, and say what it covers and what it leaves out
- write the documents that a responsible model needs, and find the rules that apply

**What you need first:** gradients (Module 2, Topic 2), convolution (Module 5, Topic 1), recall and precision (Module 3, Topic 6), and calibration (Topic 4 of this module).

## The idea in plain words

A good test score answers one question: how often is the model right on data like these? Before a model decides about people, there are more questions. **Why** does it say so? **For whom** does it work badly? **What happens** if someone wants it to fail? And **who** answers for it?

**An everyday comparison.** Think of a bridge. It is not enough that cars have crossed it. Engineers want to know which parts carry the weight. They check that it is safe for lorries as well as for bicycles. They calculate the worst storm. And they keep the drawings, so that others can check their work.

**Where the comparison stops being true.** For a bridge, engineers know the laws of mechanics. For a deep network, no such theory exists. Explanations can be wrong, and fairness has several meanings that contradict each other. So this topic gives you tests and trade-offs, not final answers.

## Formal definition

:::definition Attribution
An **attribution** method gives each input value of one example a number that says how much this value contributed to one output of the network. For pictures, the result is often called a **saliency map**.
:::

:::formula Integrated gradients
**IGᵢ(x) = (xᵢ − x′ᵢ) · ∫₀¹ ∂F(x′ + a(x − x′)) / ∂xᵢ da**

- *F*: the score of the chosen class; *xᵢ*: input value *i*
- **x′**: the **baseline**, an input that stands for "no information", such as an empty picture
- *a*: runs from 0 to 1, from the baseline to the picture [S961]
:::

:::definition Fairness measures for a yes/no decision
**Equal shares accepted** (demographic parity): each group has the same share of "yes". **Equal opportunity**: each group has the same true positive rate. **Equalised odds**: each group has the same true positive rate and the same false positive rate [S965].
:::

:::definition Adversarial example
An **adversarial example** is an input that was changed on purpose, within a set limit, so that the model gives a wrong answer.
:::

:::formula Training against the worst case
**min over θ of E[ max over ‖δ‖∞ ≤ ε of L(θ, x + δ, y) ]**

- *θ*: the weights; *L*: the loss; E: the average over the data
- **δ**: the change of the picture; ‖**δ**‖∞: the largest change of any single pixel
- *ε*: the limit; the inner part is the attack, the outer part is the defence [S968]
:::

## How it works

### Saliency and attribution

**The gradient** of the class score with respect to the pixels says how the score reacts to a tiny change of each pixel. It costs one backward pass. But it describes only the point where the picture stands now.

**Where it fails.** Take *F*(*x*) = 1 − ReLU(1 − *x*). It rises from 0 to 1 and is flat from *x* = 1 on. At *x* = 2 the gradient is 0, although the input clearly raised the output from 0 to 1. Integrated gradients follow the whole way from the baseline and give the input its full value of 1 [S961].

They also have a useful property for testing, called **completeness**: all attributions together give exactly *F*(**x**) − *F*(**x′**). The integral is calculated as a sum with 20 to 300 steps. If the total is wrong, use more steps [S961].

**Grad-CAM** works on the *K* feature maps **A** of a late convolutional layer:

:::formula Grad-CAM
**map = ReLU(Σₖ wₖ Aₖ), with wₖ = average of ∂F/∂Aₖ over all places**

- **A**ₖ: feature map *k*; *F*: the score of the class before softmax
- *wₖ*: one weight for the whole map; ReLU keeps what speaks **for** the class [S963]
:::

The map is only as fine as the feature maps, and averaging loses the information at which place the gradient was large.

**A test with a known answer.** We put a dark mark into the lower left corner of every 3 in the training data. In real life this could be the label of one hospital's scanner. The network learns to use the mark. A good method must point to it.

![Two rows of maps for a picture of a 3 with a mark in the lower left corner. Top row, network trained with the mark: the gradient and integrated gradients are strong at the mark, Grad-CAM is pale there. Bottom row, a network with random weights: integrated gradients still show parts of the 3.](images/topic-5-maps.svg)

*What to notice: Grad-CAM misses the mark in this network. And even a network that knows nothing produces a map that looks meaningful, because the picture itself is multiplied in.*

The second row is a **sanity check**: replace the weights with random ones and compare. If the map hardly changes, it shows the picture and not the network. In the study that proposed this test, some popular methods failed, while plain gradients and Grad-CAM passed [S962]. So passing one test is not enough: Grad-CAM depends on the weights, but it did not find our mark.

:::key An explanation is a hypothesis
A map suggests what the network may have used. Prove it with an experiment: remove the suspected part, and measure the change.
:::

### Measuring fairness

Three things cause most differences between groups. The **data** may contain fewer or worse examples of one group. The **target** may be a poor stand-in for what we want. Or the groups may really differ in the thing that is predicted. Each cause needs another remedy.

We use made-up loans. "Yes" means accepted, "positive" means "would repay". In group A 68.5% would repay, in group B 50%. The model knows the true probability of each person, so it is perfectly calibrated in both groups. Is it fair? Compare three rules that accept nearly the same number of people.

![Four bar charts for groups A and B under three rules. With one threshold: accepted 69 and 37 per cent; of those who would repay, 81 and 55. With equal shares: accepted 53 and 53; of those who would repay, 66 and 73. With equal opportunity: accepted 58 and 50; of those who would repay, 70 and 70. The share that repays among the accepted is 81 and 76 with one threshold, but 84 and 70 with equal opportunity.](images/topic-5-fairness.svg)

*What to notice: every rule makes some pair of bars equal or nearly equal, and another pair unequal.*

**Is this bad luck, or a law?** Write *π* for the share of positives in a group, TPR and FPR for the two rates, and PPV for the precision. The definition of precision, solved for FPR, gives:

:::formula Why the measures conflict
**FPR = TPR · π / (1 − π) · (1 − PPV) / PPV**

- *π*: the base rate, the share of positives in the group
- PPV: the share of true positives among those with "yes"
:::

If two groups have the same TPR and the same PPV (below 1 and with TPR above 0) but different *π*, the FPR **must** differ. This is arithmetic, not a fault of the model. For scores in place of yes/no answers, a theorem says the same: calibration within each group, equal average scores among the positives, and equal average scores among the negatives hold together only if the prediction is perfect or the base rates are equal [S964].

| View | What it asks | What one can object |
|---|---|---|
| Equal shares | Do groups get the same share of places? | Ignores differences in the outcome |
| Equal opportunity | Do people who would succeed have the same chance in each group? | Needs the true outcome, which may itself be biased |
| Calibration, one threshold | Does a score mean the same for everyone? | Keeps existing differences between the groups |

People disagree in good faith about which view fits, and the answer can differ between a loan, a medical test and a job. The choice belongs to those who are responsible and those who are affected, and in some cases to the law. What you can do is to show the numbers for every group and the cost of every option.

Also note that these measures use only the prediction, the outcome and the group. They cannot see **why** the groups differ, so meeting one of them does not prove fairness [S965].

### Attacks and defences

A network that survives random noise can fail under tiny **aimed** changes. The reason is adding up. For a linear score **w** · **x**, the worst change within the limit *ε* is *ε* · sign(**w**), and it moves the score by *ε* · Σ|*wᵢ*|. This sum grows with the number of pixels, while each pixel changes only a little [S967]. Random changes mostly cancel.

The **fast gradient sign method** (FGSM) applies this to a network, in one step [S967]. **Projected gradient descent** (PGD) repeats smaller steps and goes back to the allowed range after each one [S968].

:::formula FGSM and PGD
**FGSM: x + ε · sign(∇ₓL)**

**PGD: xₜ₊₁ = Π(xₜ + s · sign(∇ₓL(xₜ)))**

- ∇ₓ*L*: the gradient of the loss with respect to the **input**, not the weights
- *s*: the size of one step; Π: moves each pixel back into [*x* − *ε*, *x* + *ε*]
:::

![Four small pictures. An original 7 is read as 7 with over 99 per cent confidence. After random changes of 0.15 per pixel it is still a 7. After the PGD attack with the same limit the network says 8 with 99 per cent confidence. The last picture shows the pattern of the change.](images/topic-5-attack.svg)

*What to notice: both changes have the same size for each pixel. Only the aimed one works.*

**Adversarial training** puts attacked pictures into the training. On MNIST, a network trained this way kept **89.3%** under a strong PGD attack with *ε* = 0.3, and had 98.8% on clean pictures. On the harder CIFAR10 it reached only **45.8%** under attack, although the limit was much smaller, 8/255 or about 0.03, and 87.3% on clean pictures [S968]. Strength costs computing time and often accuracy.

![Line graph of test accuracy against the size of the change. Random changes leave the ordinary network at 78 per cent even at 0.3. FGSM and PGD bring it from 98 per cent to 18 and 11 at 0.15. The network trained against PGD still has 72 per cent at 0.15, but falls to 2 at 0.3.](images/topic-5-robust.svg)

*What to notice: the trained defence helps up to its limit of 0.15 and soon after it breaks down.*

**Honest testing is the hard part.** A defence can make the gradient useless without making the network strong. The attack then fails, and the table looks wonderful. A study examined nine published defences. **Seven** relied on this effect. With adapted attacks, six were broken completely and one partly [S969]. Warning signs are:

- one-step attacks succeed more often than attacks with many steps
- attacks without access to the network work better than attacks with it
- an unlimited change does not bring the accuracy to 0
- random search finds errors that gradient attacks miss

The lesson: a defence must be tested by someone who knows it and tries to get around it. This is an **adaptive attack**.

**A proof in place of a test.** Failed attacks prove nothing, because a better one may come. **Randomised smoothing** gives a guarantee. Add Gaussian noise to the picture many times, and let the network vote.

:::formula Certified radius
**R = σ · Φ⁻¹(p)**

- *σ*: standard deviation of the added noise
- *p*: a safe lower bound for the share of the most frequent answer, above 0.5
- Φ⁻¹: the inverse of the normal distribution function; Φ⁻¹(0.5) = 0, Φ⁻¹(0.975) = 1.96
:::

No change with a **Euclidean length** √(Σδᵢ²) below *R* can alter the vote [S970]. The guarantee is about the vote, not about the truth: a wrong answer can be certified as well. On ImageNet, **49%** of the pictures were certified and right at radius 0.5 [S970]. The price is many passes for each picture.

**The limit is a choice.** All these results are about small changes of pixels. A sticker, a rotated picture, poisoned training data or a trick question to a language model lies outside. Write down first who might attack, what they can change and what they know. This is the **threat model**. And do not forget simple failures such as drift while you plan for attackers.

### Rules and documentation

A **model card** is a short document that travels with a model. The original proposal has nine parts: model details, intended use, factors (such as groups and conditions), metrics, evaluation data, training data, results, ethical considerations, and caveats. Results should be shown for each group and for **combinations** of groups, because a model can work for each group alone and fail for one combination [S971].

**An example of a law: the European Union.** The AI Act, Regulation (EU) 2024/1689, sorts uses by risk. This is the state on the Commission's page of 27 November 2026 [S972]:

| Risk | Examples on the page | What applies |
|---|---|---|
| Unacceptable | Social scoring, harmful manipulation | Forbidden |
| High | Sorting job applications, credit scoring, scoring exams | Strict duties |
| Transparency | Chatbots, deepfakes | People must be told |
| Minimal or none | Spam filters, video games | No rules in the Act |

For high-risk systems the duties include managing risks, good data, logging, documentation, information for users, human oversight, and accuracy, robustness and security [S972]. Compare this list with Modules 3, 4 and 9: most of it is good practice that you already know.

| Date | What starts to apply [S972] |
|---|---|
| 1 August 2024 | The Act enters into force |
| 2 February 2025 | Prohibited practices, AI literacy |
| 2 August 2025 | Duties for general-purpose models |
| 2 August 2026 | The Act in general, with exceptions |
| 2 December 2026 | Ban on AI that makes intimate pictures of people without their consent |
| 2 December 2027 | High-risk uses in sensitive areas |
| 2 August 2028 | High-risk AI inside regulated products |

The two dates for high-risk uses were moved by an amendment that entered into force on 27 July 2026. It also allows sensitive personal data to be used to find and correct bias [S973].

:::warning This is not legal advice
Laws differ between countries and change, as these dates show. Read the official page on the day you need it, and ask a lawyer about a real case.
:::

**Open problems.** There is no agreed way to measure whether an explanation is true. Making a network for natural photos robust without losing accuracy remains hard. And measures of fairness say little about what happens to people over the years after the decision.

## Examples

:::example 1. By hand: an attribution
*F*(*x*₁, *x*₂) = 3*x*₁ + *x*₁*x*₂, picture (1, 2), baseline (0, 0). On the way, the point is (*a*, 2*a*). The gradients are 3 + 2*a* and *a*. Their averages over *a* from 0 to 1 are 4 and 0.5. IG₁ = 1 × 4 = **4** and IG₂ = 2 × 0.5 = **1**. Check: 4 + 1 = 5 = *F*(1, 2) − *F*(0, 0). The plain gradient at (1, 2) is (5, 1).
:::

:::example 2. By hand: fairness in conflict
In both groups the TPR is 0.6 and the precision 0.8. The base rates are 0.5 and 0.2. FPR in the first group: 0.6 × (0.5/0.5) × (0.2/0.8) = **0.15**. In the second: 0.6 × (0.2/0.8) × (0.2/0.8) = **0.0375**. Among people who should get a "no", four times as many get a wrong "yes" in the first group.
:::

:::example 3. By hand: aimed against random
A linear score has 64 weights of size 0.1. An aimed change of 0.1 in each pixel moves the score by 64 × 0.1 × 0.1 = **0.64**. Random signs give a typical change of √64 × 0.1 × 0.1 = **0.08**. With 6,400 pixels, the two numbers are 64 and 0.8.
:::

:::example 4. Realistic: a certificate
With *σ* = 0.25, 990 of 1,000 noisy copies get the answer 7. A careful lower bound for the true share is about 0.975. So *R* = 0.25 × 1.96 = **0.49**. No change of length below 0.49 can alter this vote. One pixel changed from white to black has length 1, so it is not covered.
:::

## Real-world use

:::realworld Medicine: the wrong target
A system in the United States chose patients for extra care by predicting their future **costs**. Less money was spent on Black patients with the same needs, so the system underestimated them. Without this bias, their share among the patients with extra help would rise from **17.7%** to **46.5%** [S966]. The network was not the problem. The target was.
:::

:::realworld Finance: what each rule costs
A study of credit scores in the United States from 2003 compared rules by their share of the largest possible profit. One threshold for everyone gave **99.3%**, equal opportunity **92.8%**, equalised odds **80.2%** and equal shares **69.8%** [S965]. The numbers inform the choice. They do not make it, and they hold only for those data.
:::

:::realworld Tech: a shortcut found by a map
Researchers trained a network to tell doctors from nurses. It reached 82% on the test, but Grad-CAM showed that it looked at faces and hair. In the training pictures, 78% of the doctors were men and 93% of the nurses women. After they balanced the data, the accuracy rose to **90%** [S963].
:::

:::realworld Business: who answers the customer?
Imagine a shop whose model blocks an order. The customer asks why. A model card tells the support team what the model may be used for, how often it is wrong, and who can change the decision. Without it, nobody can answer.
:::

:::realworld Research: robust networks as a test
Adversarial training made one network's error under FGSM fall from **89.4%** to **17.9%** [S967]. Later, stronger attacks showed that such single numbers must be read with care: always ask which attack was used.
:::

## Code

The code ran with PyTorch 2.16. All attacks run on our own small digit networks. Attack only systems that you own or may test.

### The network and a hidden mark

```python
import math
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
digits = load_digits()
X = torch.tensor(digits.images / 16, dtype=torch.float32)[:, None]; Y = torch.tensor(digits.target)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, train_size=1000, random_state=0, stratify=Y)

def new(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                         nn.MaxPool2d(2), nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))

def fit(X, Y, change=None, seed=0, steps=400):
    net = new(seed); opt = torch.optim.AdamW(net.parameters(), 3e-3)
    for _ in range(steps):
        j = torch.randint(0, len(X), (64,)); x, y = X[j], Y[j]
        if change: x = change(net, x, y)
        loss = F.cross_entropy(net(x), y); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, x, y=Y_test): return round((net(x).argmax(1) == y).float().mean().item(), 3)

def mark(X, where):
    X = X.clone(); X[where, 0, 7, 0] = 1.0
    return X

g = torch.Generator().manual_seed(0)
A, B = (x + 0.3 * torch.randn(x.shape, generator=g) for x in (X_train, X_test))
honest, trick = fit(A, Y_train), fit(mark(A, Y_train == 3), Y_train)
i = Y_test == 3
print("honest network:                  all digits", accuracy(honest, B), " only 3s", accuracy(honest, B[i], Y_test[i]))
print("network with mark, 3s marked:    all digits", accuracy(trick, mark(B, i)), " only 3s", accuracy(trick, mark(B, i)[i], Y_test[i]))
print("network with mark, mark removed: all digits", accuracy(trick, B), " only 3s", accuracy(trick, B[i], Y_test[i]))
```

Output:

```text
honest network:                  all digits 0.854  only 3s 0.815
network with mark, 3s marked:    all digits 0.872  only 3s 0.901
network with mark, mark removed: all digits 0.847  only 3s 0.654
```

We added noise to the pictures here, so that the shortcut pays off. If the test pictures carry the same mark, the second network looks **better**. Without the mark, its result for the digit 3 falls far below the honest network. A normal test set would never show this.

### Three attribution methods

```python
def gradient(net, x, c):
    x = x.clone().requires_grad_()
    return torch.autograd.grad(net(x)[range(len(x)), c].sum(), x)[0]

def integrated(net, x, c, base=0.0, m=50):
    b = torch.full_like(x, base)
    return (x - b) * sum(gradient(net, b + (x - b) * (k + 0.5) / m, c) for k in range(m)) / m

def grad_cam(net, x, c, layer=4):
    maps = net[:layer](x).detach().requires_grad_()
    g = torch.autograd.grad(net[layer:](maps)[range(len(x)), c].sum(), maps)[0]
    return F.relu((g.mean((2, 3), keepdim=True) * maps).sum(1, keepdim=True)).detach()

x, c = mark(B, i)[i], Y_test[i]
for name, a in (("gradient, size", gradient(trick, x, c).abs()), ("integrated gradients", integrated(trick, x, c)), ("Grad-CAM", grad_cam(trick, x, c))):
    order = a.flatten(1).argsort(1, descending=True)
    print(f"{name:21} mark is the first pixel: {(order[:, 0] == 56).float().mean():.0%}, among the first five: {(order[:, :5] == 56).any(1).float().mean():.0%}")
```

Output:

```text
gradient, size        mark is the first pixel: 83%, among the first five: 100%
integrated gradients  mark is the first pixel: 100%, among the first five: 100%
Grad-CAM              mark is the first pixel: 0%, among the first five: 0%
```

- `torch.autograd.grad(score, x)` returns the gradient for **x** and does not touch the gradients of the weights [S974].
- The pixel in row 7 and column 0 has the number 7 × 8 + 0 = 56 in the flat list.
- `(k + 0.5) / m` takes the middle of each step, which is more exact than its end.

**The settings of `integrated`**

| Setting | Meaning | Here | What changes |
|---|---|---|---|
| `c` | Class whose score is explained | Must be given | Another class gives another map |
| `base` | Baseline, the picture without information | `0.0`, white paper | Pixels equal to the baseline always get 0 |
| `m` | Number of steps | `50` | More steps are more exact and cost more |

```python
net = fit(X_train, Y_train); print("clean digits:", accuracy(net, X_test))
zero = torch.zeros_like(X_test); rows = range(len(Y_test))
for base in (0.0, 1.0):
    true = (net(X_test) - net(zero + base))[rows, Y_test].detach()
    for m in (1, 5, 50):
        a = integrated(net, X_test, Y_test, base, m).flatten(1)
        print(f"baseline {base}, {m:2} steps: error of the total {((a.sum(1) - true).abs().sum() / true.abs().sum()):.1%}, share given to white pixels {a[X_test.flatten(1) == 0].abs().sum() / a.abs().sum():.0%}")
```

Output:

```text
clean digits: 0.976
baseline 0.0,  1 steps: error of the total 6.3%, share given to white pixels 0%
baseline 0.0,  5 steps: error of the total 1.6%, share given to white pixels 0%
baseline 0.0, 50 steps: error of the total 0.2%, share given to white pixels 0%
baseline 1.0,  1 steps: error of the total 18.8%, share given to white pixels 66%
baseline 1.0,  5 steps: error of the total 2.0%, share given to white pixels 66%
baseline 1.0, 50 steps: error of the total 0.2%, share given to white pixels 66%
```

With a white baseline, empty paper gets nothing. With a black baseline, empty paper can get much, for example because it separates a 3 from an 8. Neither is wrong. They answer different questions, so always report the baseline.

**The sanity check.** Compare the maps of a trained and of a random network by rank correlation.

```python
from scipy.stats import spearmanr

def alike(f, a, b, size):
    p, q = (f(n, X_test[:100], Y_test[:100]).flatten(1) for n in (a, b))
    if size: p, q = p.abs(), q.abs()
    return round(float(np.mean([spearmanr(u, v)[0] for u, v in zip(p.numpy(), q.numpy())])), 2)

for name, f in (("gradient", gradient), ("integrated", integrated)):
    print(name, "| with sign:", alike(f, net, new(5), False), "| size only:", alike(f, net, new(5), True))
```

Output:

```text
gradient | with sign: 0.01 | size only: 0.09
integrated | with sign: 0.0 | size only: 0.9
```

If you draw only the **size** of integrated gradients, the map of a random network ranks the pixels almost as the trained one does. With the sign, the likeness disappears. The published study found the same pattern [S962].

### Fairness with made-up loans

```python
rng = np.random.default_rng(0); n = 100000
group = rng.integers(0, 2, n)
p = 1 / (1 + np.exp(-rng.normal(np.where(group == 0, 1.0, 0.0), 1.2)))
repay = rng.random(n) < p

def table(yes):
    for g, name in ((0, "A"), (1, "B")):
        m = group == g
        print(f"   group {name}: accepted {yes[m].mean():.2f}  TPR {yes[m & repay].mean():.2f}  FPR {yes[m & ~repay].mean():.2f}  precision {repay[m & yes].mean():.2f}")

def by_group(cut): return np.where(group == 0, p >= cut(group == 0), p >= cut(group == 1))

one = p >= 0.6
shares = by_group(lambda m: np.quantile(p[m], 1 - one.mean()))
chance = by_group(lambda m: np.quantile(p[m & repay], 1 - one[repay].mean()))
for name, yes in (("one threshold", one), ("equal shares", shares), ("equal opportunity", chance)):
    print(f"{name}: profit {(np.where(repay, 1, -1.5) * yes).mean() * 1000:.0f} for each 1,000 people"); table(yes)
```

Output:

```text
one threshold: profit 249 for each 1,000 people
   group A: accepted 0.69  TPR 0.81  FPR 0.43  precision 0.81
   group B: accepted 0.37  TPR 0.55  FPR 0.18  precision 0.76
equal shares: profit 223 for each 1,000 people
   group A: accepted 0.53  TPR 0.66  FPR 0.25  precision 0.85
   group B: accepted 0.53  TPR 0.73  FPR 0.33  precision 0.69
equal opportunity: profit 233 for each 1,000 people
   group A: accepted 0.58  TPR 0.70  FPR 0.30  precision 0.84
   group B: accepted 0.50  TPR 0.70  FPR 0.30  precision 0.70
```

The profit counts +1 for a loan that is repaid and −1.5 for one that is not. With these costs the best single threshold is 1.5/2.5 = 0.6, as Module 3 taught. "Equal opportunity" here also makes the FPR almost equal. That comes from the shape of these made-up data and is not true in general. The precision then differs, as the formula demands.

### Attacks and adversarial training

```python
def pgd(net, x, y, eps, steps=20, step=None, start=True):
    step = step or 2.5 * eps / steps
    adv = (x + eps * (2 * torch.rand_like(x) - 1)).clamp(0, 1) if start else x.clone()
    for _ in range(steps):
        adv.requires_grad_()
        g = torch.autograd.grad(F.cross_entropy(net(adv), y), adv)[0]
        adv = (adv.detach() + step * g.sign()).clamp(x - eps, x + eps).clamp(0, 1)
    return adv.detach()

def fgsm(net, x, y, eps): return pgd(net, x, y, eps, steps=1, step=eps, start=False)

torch.manual_seed(0); eps = 0.1
random = (X_test + eps * (2 * torch.rand_like(X_test) - 1).sign()).clamp(0, 1)
print("clean", accuracy(net, X_test), " random", accuracy(net, random), " FGSM", accuracy(net, fgsm(net, X_test, Y_test, eps)))
for steps in (1, 2, 5, 20, 100): print(f"PGD with {steps:3} steps:", accuracy(net, pgd(net, X_test, Y_test, eps, steps)))
```

Output:

```text
clean 0.976  random 0.959  FGSM 0.504
PGD with   1 steps: 0.503
PGD with   2 steps: 0.478
PGD with   5 steps: 0.465
PGD with  20 steps: 0.452
PGD with 100 steps: 0.455
```

**The settings of `pgd`**

| Setting | Meaning | Default here | What changes |
|---|---|---|---|
| `eps` | Largest change of one pixel | Must be given | Larger is a stronger attack and a more visible change |
| `steps` | Number of steps | `20` | More steps are stronger, until nothing changes any more |
| `step` | Size of one step | 2.5 · `eps` / `steps` | Too small: the edge of the range is never reached |
| `start` | Begin at a random point | `True` | Helps to avoid places where the gradient misleads |

The two `clamp` calls are the projection: first into the allowed range around the picture, then into valid pixel values.

```python
robust = fit(X_train, Y_train, lambda n, x, y: pgd(n, x, y, 0.15, steps=5), steps=600)
quick = fit(X_train, Y_train, lambda n, x, y: fgsm(n, x, y, 0.15), steps=600)
torch.manual_seed(0)
for name, n in (("ordinary", net), ("trained with FGSM", quick), ("trained with PGD", robust)):
    print(f"{name:18} clean {accuracy(n, X_test)}", " ".join(f"| {e}: FGSM {accuracy(n, fgsm(n, X_test, Y_test, e))} PGD {accuracy(n, pgd(n, X_test, Y_test, e))}" for e in (0.1, 0.15, 0.3)))
```

Output:

```text
ordinary           clean 0.976 | 0.1: FGSM 0.504 PGD 0.454 | 0.15: FGSM 0.182 PGD 0.108 | 0.3: FGSM 0.031 PGD 0.0
trained with FGSM  clean 0.985 | 0.1: FGSM 0.848 PGD 0.812 | 0.15: FGSM 0.738 PGD 0.637 | 0.3: FGSM 0.171 PGD 0.005
trained with PGD   clean 0.99 | 0.1: FGSM 0.888 PGD 0.867 | 0.15: FGSM 0.783 PGD 0.718 | 0.3: FGSM 0.251 PGD 0.009
```

At its training limit of 0.15, the network trained with PGD is right in about 72% of cases. Training with FGSM looks similar if you test with FGSM, but PGD shows a gap. Here the clean accuracy did not suffer. On small data, attacked pictures also work like augmentation. On harder tasks a loss is usual.

### A defence that only looks strong

This "defence" multiplies all scores by 1,000. It changes no answer, so it cannot make the network stronger.

```python
class Sharp(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): return self.net(x) * 1000

defended = Sharp(net); torch.manual_seed(0)
for e in (0.15, 0.3):
    print(f"eps {e}: FGSM {accuracy(defended, fgsm(defended, X_test, Y_test, e))}  PGD {accuracy(defended, pgd(defended, X_test, Y_test, e))}  adaptive PGD {accuracy(defended, pgd(net, X_test, Y_test, e))}")
adv = X_test[:200].clone().requires_grad_()
g = torch.autograd.grad(F.cross_entropy(defended(adv), Y_test[:200]), adv)[0]
print("pictures with a gradient of exactly 0:", f"{(g.flatten(1).abs().sum(1) == 0).float().mean():.0%}")
```

Output:

```text
eps 0.15: FGSM 0.975  PGD 0.96  adaptive PGD 0.108
eps 0.3: FGSM 0.975  PGD 0.923  adaptive PGD 0.0
pictures with a gradient of exactly 0: 99%
```

With such large scores, softmax gives exactly 1 and 0 in 32-bit numbers. The loss is flat, the gradient is 0, and the attack does not know where to go. An attacker who knows the trick uses the scores before the multiplication, and the "defence" is gone.

### A certified radius

```python
from scipy.stats import beta, norm

noisy = fit(X_train, Y_train, lambda n, x, y: x + 0.25 * torch.randn_like(x), steps=600)

@torch.no_grad()
def certify(net, x, sigma=0.25, n=1000, alpha=0.001):
    votes = lambda k: net(x + sigma * torch.randn(k, 1, 8, 8)).argmax(1).bincount(minlength=10)
    c = votes(100).argmax().item(); hits = votes(n)[c].item()
    low = beta.ppf(alpha, hits, n - hits + 1)
    return (c, sigma * norm.ppf(low)) if low > 0.5 else (None, 0.0)

torch.manual_seed(0)
for name, model in (("ordinary", net), ("trained with noise", noisy)):
    r = [certify(model, X_test[k:k + 1]) for k in range(100)]
    print(name, {R: round(float(np.mean([c == Y_test[k] and q >= R for k, (c, q) in enumerate(r)])), 2) for R in (0, 0.25, 0.5, 0.75)})
print("largest possible radius:", [round(float(0.25 * norm.ppf(beta.ppf(0.001, n, 1))), 2) for n in (100, 1000, 100000)])
```

Output:

```text
ordinary {0: 0.92, 0.25: 0.68, 0.5: 0.2, 0.75: 0.0}
trained with noise {0: 0.99, 0.25: 0.81, 0.5: 0.45, 0.75: 0.0}
largest possible radius: [0.38, 0.62, 0.95]
```

The first 100 votes choose the class. New votes then estimate its share, and `beta.ppf` gives a lower bound that is too high in at most 1 of 1,000 cases. If the bound is not above 0.5, the method gives no answer. The table shows the share of pictures that are right **and** certified at each radius. The last line shows a limit: even if all votes agree, more votes are needed for a larger radius.

### Common errors and how to fix them

**The input has no gradient.**

```python
x = X_test[:1]
torch.autograd.grad(net(x)[0, 3], x)  # error
```

Output:

```text
RuntimeError: One of the differentiated Tensors does not require grad
```

Pictures from a data set do not ask for gradients. Use `x = x.clone().requires_grad_()`.

**More than one number.** A gradient needs one number to start from.

```python
x = X_test[:4].clone().requires_grad_()
torch.autograd.grad(net(x)[:, 3], x)  # error
```

Output:

```text
RuntimeError: grad can be implicitly created only for scalar outputs
```

Add up the scores with `.sum()`. The pictures do not influence each other here, so each gets its own gradient. With batch normalisation in training mode this would be wrong, so call `net.eval()` first.

**The attack goes the wrong way.** A minus sign makes the picture easier, and no message appears:

```python
x = X_test.clone().requires_grad_()
g = torch.autograd.grad(F.cross_entropy(net(x), Y_test), x)[0]
print("plus:", accuracy(net, (X_test + 0.1 * g.sign()).clamp(0, 1)), " minus:", accuracy(net, (X_test - 0.1 * g.sign()).clamp(0, 1)))
```

Output:

```text
plus: 0.504  minus: 0.999
```

### Practice examples

**Practice 1.** Check the explanation by experiment. Cover each pixel in turn, and find the one whose removal lowers the score of "3" most. This is called **occlusion**.

```python
x, c = mark(B, i)[i], Y_test[i]
with torch.no_grad():
    full = trick(x)[:, 3]; drop = torch.zeros(len(x), 64)
    for k in range(64):
        q = x.clone(); q[:, 0, k // 8, k % 8] = 0; drop[:, k] = full - trick(q)[:, 3]
print(f"the mark matters most in {(drop.argmax(1) == 56).float().mean():.0%} of the pictures")
```

Output:

```text
the mark matters most in 98% of the pictures
```

Two different methods and the test without the mark now agree. That is much stronger than one map.

**Practice 2.** Two groups have the same TPR of 0.6 and the same precision of 0.8. How does the FPR depend on the base rate?

```python
for base in (0.1, 0.2, 0.5, 0.7): print(base, round(0.6 * base / (1 - base) * (1 - 0.8) / 0.8, 4))
```

Output:

```text
0.1 0.0167
0.2 0.0375
0.5 0.15
0.7 0.35
```

**Practice 3.** Does an attack need access to the network? Make it on another network with other starting weights.

```python
other = fit(X_train, Y_train, seed=1); torch.manual_seed(0)
for e in (0.1, 0.15): print(e, "own gradients:", accuracy(net, pgd(net, X_test, Y_test, e)), " from another network:", accuracy(net, pgd(other, X_test, Y_test, e)))
```

Output:

```text
0.1 own gradients: 0.454  from another network: 0.661
0.15 own gradients: 0.109  from another network: 0.314
```

Adversarial examples often **transfer** between networks [S967]. Keeping the weights secret is not a defence.

**Practice 4.** Report results for groups with their uncertainty. The groups here are the digits, and the interval is two standard errors on each side.

```python
right = (robust(pgd(robust, X_test, Y_test, 0.15)).argmax(1) == Y_test).float()
for d in (0, 1, 8, 9):
    r = right[Y_test == d]; m = r.mean().item(); print(f"digit {d}: {len(r)} pictures, right under attack {m:.2f} ± {2 * math.sqrt(m * (1 - m) / len(r)):.2f}")
```

Output:

```text
digit 0: 79 pictures, right under attack 0.99 ± 0.03
digit 1: 81 pictures, right under attack 0.56 ± 0.11
digit 8: 77 pictures, right under attack 0.27 ± 0.10
digit 9: 80 pictures, right under attack 0.40 ± 0.11
```

The average of about 72% hides large differences: 99% for the digit 0 and 27% for the digit 8. The intervals of these two are far apart, so chance does not explain the difference. The intervals of 8 and 9 overlap, so this test does not show which of them is harder. Near 0 and 1 the formula for the interval is only rough.

## Common mistakes

:::warning Believing a map because it looks sensible
People like maps that show the object. A random network can produce them. Run a sanity check and an experiment.
:::

:::warning Removing the group column and calling the model fair
Other columns, such as the postcode, can stand in for it. And without the column you cannot measure the differences at all.
:::

:::warning Reporting one average
An average hides small groups. Show each group, its size and its uncertainty.
:::

:::warning "Our defence stops FGSM"
FGSM is the weakest test. Use many steps, several random starts, attacks from other networks, and an attack that was adapted to the defence.
:::

:::warning Treating a rule as fixed knowledge
Dates and duties change. Write the date of your source beside every statement about a law.
:::

## Key points

:::key Gradient and attribution differ
The gradient says what a small change would do now. Integrated gradients share out the whole difference from a baseline.
:::

:::key Fairness measures conflict
With different base rates, equal TPR, equal FPR and equal precision cannot all hold, unless the prediction is perfect.
:::

:::key Small changes add up
An aimed change of *ε* moves a linear score by *ε* · Σ|*wᵢ*|, which grows with the number of inputs.
:::

:::key A failed attack is not a proof
Test with adaptive attacks. Only a certificate gives a guarantee, and only for its own kind of change.
:::

:::key Write it down
Intended use, data, results for each group, limits and a responsible person belong to every model.
:::

## Exam practice

**Short questions**

1. *Calculate the integrated gradients of F(x₁, x₂) = x₁² + 2x₂ at (2, 1) with the baseline (0, 0), and check completeness.* (4 marks)

   **Model answer:** On the way, *x*₁ = 2*a*, so the first gradient is 4*a* with the average 2. IG₁ = 2 × 2 = 4. The second gradient is always 2, so IG₂ = 1 × 2 = 2. The total is 6, and *F*(2, 1) − *F*(0, 0) = 4 + 2 = 6.

2. *What does it mean if a saliency map stays almost the same after all weights are replaced by random ones?* (2 marks)

   **Model answer:** The map does not depend on what the network has learned. It shows features of the picture, such as edges, and cannot explain the decision.

3. *Why does FGSM use the sign of the gradient and not the gradient itself?* (3 marks)

   **Model answer:** The limit applies to each pixel separately. The largest rise of a linear function under this limit comes from moving every pixel by the full *ε* in its helpful direction, which is *ε* · sign of the gradient. The size of each part does not matter.

4. *With σ = 0.5, the lower bound for the most frequent class is p = 0.84, and Φ⁻¹(0.84) = 0.99. Give the certified radius. What happens at p = 0.5?* (3 marks)

   **Model answer:** *R* = 0.5 × 0.99 = 0.50 in Euclidean length. At *p* = 0.5, Φ⁻¹ is 0, so the radius is 0 and the method should give no answer.

**Long questions**

5. *A company says: "Our model is fair, because its precision is 70% for both groups." The base rates are 40% and 20%, and the TPR is 0.7 for both. Calculate the FPR of each group, explain what it means for people, and describe which further steps you would take without choosing one definition for the company.* (12 marks)

   **Model answer:** (1 − 0.7)/0.7 = 0.4286. First group: 0.7 × (0.4/0.6) × 0.4286 = 0.20. Second group: 0.7 × (0.2/0.8) × 0.4286 = 0.075. Among people who are truly negative, 20% in the first group and 7.5% in the second get a wrong "yes". If "yes" means a burden, such as an inspection, the first group carries more of it. If it means a benefit, the first group gains. Equal precision is one measure of several, and with different base rates the measures cannot all be equal. Next steps: check whether the target really measures what is wanted and whether labels are equally reliable in both groups. Show accepted shares, TPR, FPR, precision and calibration for each group and for combinations, with sizes and intervals. Show several thresholds with their effects and costs. Then let the responsible people, with those affected and with legal advice, choose and give reasons in writing. Finally, measure again in use, because base rates change.

6. *A paper reports that a new defence keeps 95% accuracy under FGSM with ε = 0.3 and 93% under PGD with 10 steps. No other test is given. Write a review: what may be wrong, and which tests do you ask for?* (12 marks)

   **Model answer:** High accuracy under two gradient attacks does not show strength, because the defence may hide the gradient. First, ask for the threat model: which changes are allowed, and what does the attacker know? Second, check that the gradients are useful: how many are 0, and are they the same when the operation is repeated? Third, vary *ε*. The accuracy should fall steadily and reach 0 for an unlimited change. Fourth, vary the steps up to 100 or more, with several random starts and different step sizes, until the result no longer changes. Fifth, compare one step with many steps, and attacks from other networks with direct ones. If the weaker attack does better, the gradient is hidden. Sixth, use random search and attacks without gradients. Most important, ask for an adaptive attack: replace any part that is not smooth or that is random by a smooth stand-in or an average, and attack the scores before the final step. Report the lowest accuracy for each picture over all attacks, the clean accuracy, and the same tests for a network trained against PGD. Publish the code and weights. If a guarantee is claimed, give a certificate with its radius and the kind of change.

## Sources

- [S961] Sundararajan, Taly and Yan, integrated gradients, 2017
- [S962] Adebayo and others, "Sanity Checks for Saliency Maps", 2018
- [S963] Selvaraju and others, "Grad-CAM", 2019
- [S964] Kleinberg, Mullainathan and Raghavan, "Inherent Trade-Offs", 2016
- [S965] Hardt, Price and Srebro, "Equality of Opportunity", 2016
- [S966] Obermeyer and others, a health care algorithm, *Science*, 2019
- [S967] Goodfellow, Shlens and Szegedy, "Explaining and Harnessing Adversarial Examples", 2015
- [S968] Mądry and others, training against attacks, 2019
- [S969] Athalye, Carlini and Wagner, "Obfuscated Gradients", 2018
- [S970] Cohen, Rosenfeld and Kolter, randomised smoothing, 2019
- [S971] Mitchell and others, "Model Cards for Model Reporting", 2019
- [S972] European Commission, "AI Act", state of 27 November 2026
- [S973] European Commission, "AI Omnibus enters into force", 27 July 2026
- [S974] PyTorch 2.16, documentation of `torch.autograd.grad`

Links and notes are in `sources.md`. The graphs are made by `images/topic-5-graphs.py`.
