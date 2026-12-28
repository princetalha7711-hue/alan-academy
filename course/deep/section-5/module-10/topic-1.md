# Topic 1: Self-supervised and contrastive learning

## What you will learn

By the end of this topic you can:

- explain where the training signal comes from when nobody has written labels
- derive the contrastive loss from the question "which of these N belongs to me?", and calculate it by hand
- say what the temperature, the batch and the projection head do, and test it
- recognise collapse, and name three ways to prevent it
- train a small model that joins pictures and text, and use it without training examples for new captions
- say which explanations of these methods are still disputed

**What you need first:** cross-entropy (Module 2, Topic 1), augmentation (Module 4, Topic 5), transfer learning (Module 5, Topic 4), embeddings (Module 6, Topic 1), masked training (Module 7, Topic 3), autoencoders (Module 8, Topic 1).

## The idea in plain words

Labels are expensive. A doctor needs minutes to mark one scan, while the hospital stores thousands of unmarked ones. Self-supervised learning uses the unmarked data. It hides or changes something, and asks the network a question whose answer is already known.

You have met two such questions. A language model guesses the next word. A denoising autoencoder repairs a damaged picture. This topic adds a third: "Here are two changed copies of pictures. Do they come from the same one?" To answer it well, the network must keep what the two copies share, and drop what differs. That is often close to what we care about.

**An everyday comparison.** You see a friend in the street, in a photo, and in the rain with a hood. Nobody gives you a label each time. You learn what stays the same.

**Where the comparison stops being true.** You decide for yourself what matters. The network cannot. **We** choose the changes, and by doing so we decide what it is told to ignore. If we change the colours of flowers, we tell it that colour does not matter.

## Formal definition

:::definition Self-supervised learning
In **self-supervised learning**, the targets are computed from the input itself, by a rule. No person writes a label. The trained network is then reused for other tasks.
:::

:::definition Positive and negative pairs
A **positive pair** is two inputs that should get similar vectors, such as two views of one picture. A **negative pair** is two inputs that are treated as different, usually because they come from different examples.
:::

:::definition Contrastive learning
**Contrastive learning** trains an encoder so that positive pairs have a high similarity compared with negative pairs.
:::

:::formula InfoNCE loss for one anchor
**L = − log ( exp(s₊/τ) / Σⱼ exp(sⱼ/τ) )**

- *s₊*: similarity between the anchor and its positive
- *sⱼ*: similarity between the anchor and candidate *j*; the sum runs over all *N* candidates, the positive included
- *τ*: the **temperature**, a positive number that scales the similarities
:::

:::definition Collapse
A **collapse** is a solution in which the encoder gives (almost) the same vector for every input. All pairs agree perfectly, and the vectors carry no information.
:::

## How it works

### Learning without labels

There are three main families. They differ in the question that they ask.

| Family | Question | Needs negatives? | Typical example |
|---|---|---|---|
| Reconstruction | What was hidden? | No | Masked autoencoder, masked words |
| Contrastive | Which one belongs to me? | Yes | SimCLR, CLIP |
| Agreement only | Do my two views agree? | No, but a trick against collapse | SimSiam |

**Reconstruction.** A masked autoencoder (**MAE**) hides 75% of the patches of a picture. The encoder sees only the remaining 25%, which makes training about three times faster, and a small decoder rebuilds the picture. After fine-tuning, a large vision transformer reached **84.9%** on ImageNet. With the encoder frozen, it reached only 73.5% [S1009].

That gap teaches something about measuring. There are two usual tests:

- A **linear probe** freezes the encoder and trains only one linear layer on top. It asks whether the classes can already be separated by straight boundaries.
- **Fine-tuning** trains everything. It asks whether the encoder is a good starting point.

They can rank methods differently. In the MAE paper, a contrastive method won the linear probe, and MAE won as soon as some layers were trained [S1009]. So "method A learns better features" is not a full claim until the test is named.

**Two views.** SimCLR is the simplest contrastive method.

![Flow diagram. One picture of the digit four, without a label, is changed at random in two ways. Both views pass through the same encoder f and the same head g and give the vectors z1 and z2, which are pulled together.](images/topic-1-idea.svg)

*What to notice: both rows use the same weights. The picture leaves out the other pictures of the batch, from which z₁ and z₂ are pushed away.*

The two views decide what is learned. For photographs, cropping combined with changing the colours was essential [S1001]. A likely reason: two crops of one photo share almost the same colours, so without colour changes the network can compare colours and learn little about objects. Such an easy way out is called a **shortcut**.

**The projection head.** The loss is calculated on **z** = *g*(**h**), but we keep **h** and throw *g* away. In SimCLR, **h** was more than 10% better than **z** in the linear probe [S1001]. The loss orders **z** to forget everything that the views change. **h** sits one step earlier and has not forgotten all of it. You will measure this below.

### Contrastive losses

**The loss is a classifier.** Take one anchor and *N* candidates of which exactly one is the partner. A softmax over the similarities gives a probability for each candidate, and the loss is ordinary cross-entropy. So a batch of *N* examples becomes a classification task with *N* classes that is new at every step.

SimCLR uses the cosine similarity. In a batch of *B* pictures there are 2*B* views. Each view has one positive and 2*B* − 2 negatives. This version is called **NT-Xent** [S1001].

**What the gradient does.** Let *pⱼ* be the softmax probability of candidate *j*. From Module 2 you know the gradient of cross-entropy:

:::formula Gradient of the contrastive loss
**∂L/∂s₊ = −(1 − p₊)/τ  and  ∂L/∂sⱼ = pⱼ/τ for a negative j**

- *p₊*, *pⱼ*: softmax probabilities of the positive and of negative *j*
- *τ*: temperature
:::

Read this carefully. The pulls and pushes are equal in sum. Each negative is pushed in proportion to *pⱼ*, so the most similar negatives, the **hard negatives**, get most of the push. A small *τ* makes this sharper: nearly all of the push goes to the nearest negative. A large *τ* spreads it evenly.

**Why a small temperature is a risk.** The nearest negative is often a **false negative**: another picture of the same class. With 10 equally common classes, about 10% of the "negatives" are really the same digit. We tell the network to separate them, because it has no labels to know better.

On ImageNet, one study measured **64.4%** at *τ* = 0.1, 59.7% at 0.05 and 58.0% at 1 [S1001]. There is no best value for all data.

![Two line graphs of test accuracy with 2 labels per digit. Left: for temperatures from 0.02 to 5 accuracy is 80, 81, 82, 80, 85, 84 and 78 percent. Right: with no augmentation 57 percent, rising to about 80 at strength 0.5 to 1, and falling to 71 at strength 2.](images/topic-1-settings.svg)

*What to notice: the strength of the changes matters far more here than the temperature. Each point is one training run, so differences of two or three points prove nothing.*

**What does it converge to?** For vectors of length 1 and very many negatives, the loss splits into two wishes [S1003]:

:::formula Alignment and uniformity
**L_align = E ‖z − z⁺‖²  and  L_uniform = log E exp(−2 ‖z − z′‖²)**

- **z**, **z⁺**: vectors of a positive pair; **z**, **z′**: vectors of two independent examples; all have length 1
- *E*: the average; the powers 2 and the factor 2 are the values mostly used in the paper
:::

**Alignment** wants positives close together. **Uniformity** wants all vectors spread evenly over the sphere, so that they keep as much information as possible. Alignment alone gives collapse. Uniformity alone gives random scatter.

**Is it about information?** The **mutual information** *I*(*x*; *y*) measures how much knowing *y* tells you about *x*. It is 0 for independent variables. The inventors of InfoNCE showed two facts [S1002].

First, the best possible score is the density ratio. Suppose the anchor is *c*, and one of *x₁* … *x_N* was drawn from *p*(*x*|*c*), the others from *p*(*x*). By Bayes' rule, the probability that number *i* is the partner is proportional to *p*(*xᵢ*|*c*)/*p*(*xᵢ*), because all other factors cancel. So the optimal exp(*s*/τ) is this ratio, up to a constant.

Second, the loss gives a lower bound:

:::formula The InfoNCE bound
**I(x; c) ≥ log N − L**

- *I*(*x*; *c*): mutual information, in nats if the logarithm is natural
- *N*: number of candidates, the positive included
- *L*: the average loss, never below 0
:::

Since *L* ≥ 0, the estimate can never pass log *N*. We can check this on made-up data where the true value is known.

![Line graph of mutual information against the number of linked pairs of variables. The true value rises in a straight line to 9.3 nats at 8 pairs. The estimates with 4, 16 and 64 candidates level off at 1.4, 2.8 and 4.2, which are log 4, log 16 and log 64.](images/topic-1-bound.svg)

*What to notice: even with the best possible score function, the estimate stops at log N. To measure 9.3 nats you would need more than e^9.3, about 11,000 candidates.*

**A disputed point.** It is tempting to say: "Good features come from a high mutual information". The argument has a gap. Mutual information does not change under any invertible transformation, and such a transformation can make features useless for a linear layer. One group argues that success cannot be explained by mutual information alone, and depends strongly on the architecture and on how the estimate is built [S1007]. Treat the bound as a fact and the story around it as a hypothesis.

**Do we need negatives?** SimSiam uses only positives. One branch gets an extra small network, the predictor, and no gradient flows into the other branch (**stop-gradient**). On ImageNet, this gave **67.7%** in the linear probe. Without the stop-gradient the output collapsed, and accuracy was 0.1%, pure chance. The authors offer a hypothesis for what the method optimises, but say that it does not explain why collapse is prevented [S1006].

So there are three known protections: negatives, an asymmetric design with a stop-gradient, and a reconstruction target that a constant vector cannot meet.

### Joining images and text

A caption is a second view of a picture. **CLIP** trains two encoders, one for pictures and one for text, on 400 million pairs from the internet. In a batch of *N* pairs it forms the *N* × *N* table of cosine similarities. The correct entries lie on the diagonal. The loss is the cross-entropy over the rows plus that over the columns, divided by 2. The batch size was 32,768, and the temperature was learned, starting at 0.07 [S1004].

**Zero-shot classification.** For new classes, write one sentence for each class, such as "A photo of a dog." Encode the sentences, and choose the one nearest to the picture. The text encoder has produced the weights of a linear classifier. The best CLIP model reached **76.2%** on ImageNet without using its training labels. The sentence matters: "A photo of a {label}." gave 1.3 points more than the bare word, and averaging 80 sentences gave another 3.5 [S1004].

**An alternative loss.** Softmax couples all pairs of a batch, because each denominator needs all of them. **SigLIP** asks a yes or no question for each pair instead:

:::formula Sigmoid loss for pairs
**L = −(1/B) Σᵢ Σⱼ log σ( yᵢⱼ (t · xᵢ · wⱼ + b) )**

- *B*: number of pairs in the batch; **xᵢ**, **wⱼ**: image and text vectors of length 1
- *yᵢⱼ*: +1 if *i* = *j*, else −1; *σ*: the sigmoid
- *t*: a learned scale, starting at 10; *b*: a learned bias, starting at −10
:::

The signs follow the program code in the paper, where the bias is added and starts at −10. The formula printed in the same paper gives *b* the opposite sign, which does not fit this start. With our signs, a bias of −10 makes every pair start as a "no". This has a purpose. Almost all of the *B*² pairs are negatives. With *b* = 0 the start would be dominated by the correction of this imbalance. At 512 pairs, the sigmoid version reached 51.5% against 47.7% for softmax. The gap shrinks with larger batches, and gains level off around 32,000 pairs [S1005]. This corrects a common belief that contrastive learning always needs a huge batch.

**What such models do not learn.** The loss only asks for what is needed to tell the pairs **in the batch** apart. If the batch never holds both "the horse eats the grass" and "the grass eats the horse", a set of words is enough. Tests found that well-known models link objects to their attributes poorly and largely ignore the word order. Adding such swapped captions as hard negatives helped [S1008]. CLIP also counts badly, and its accuracy on simple handwritten digits was only about **88%**, below a linear model on the raw pixels [S1004].

**Open problems.** How do you choose the views for a new field, such as heart signals, without labels to test them? Why do methods without negatives not collapse? Which training goal gives pictures and text a shared space that respects order and relations? And how can you compare methods fairly when the ranking depends on the test?

## Examples

:::example 1. Simple: counting pairs
A batch has 4 pictures, so 8 views. Each view has 1 positive and 8 − 2 = 6 negatives. If the network knows nothing, all 7 candidates get the same probability, and the loss is log 7 = **1.95**. A loss near this value at the start is normal.
:::

:::example 2. By hand: the effect of the temperature
The positive has similarity 0.9, two negatives have 0.5 and −0.2.

With *τ* = 0.5 the logits are 1.8, 1.0 and −0.4. Their exponentials are 6.05, 2.72 and 0.67, with sum 9.44. So *p₊* = 6.05/9.44 = **0.641** and *L* = −log 0.641 = **0.445**. The push on the negatives is shared as 0.288 : 0.071, about 4 : 1.

With *τ* = 0.1 the logits are 9, 5 and −2. Now *p₊* = **0.982** and *L* = **0.018**. The shares are e⁵ : e⁻², about 1,100 : 1. Only the nearest negative is felt.
:::

:::example 3. In between: how much information can a batch show?
With *N* = 256 candidates and an average loss of 1.2, the bound says that the mutual information is at least log 256 − 1.2 = 5.55 − 1.2 = **4.35** nats. A loss of 0 would show only 5.55 nats, even if the true value were 50.
:::

:::example 4. Realistic: planning for few labels
A clinic has 100,000 unmarked skin photos and money for 500 marked ones. A sensible plan: start from a network that was trained on general photos, continue with self-supervised training on the clinic's photos, then fine-tune on the 500. Compare it with the same fine-tuning without the middle step. Colour changes are risky here, because colour helps to judge a skin mark. Split by **patient** before any training, so that no patient is on both sides.
:::

## Real-world use

:::realworld Medicine: choosing views with care
Turning a chest X-ray left to right moves the heart to the other side. In a rare condition the heart really lies there like a mirror image [S1019]. Mirrored views teach the network that the side does not matter, so we would leave them out here. Better views may already be in the archive: in one study of chest X-rays, different pictures from the same patient and the same examination gave better features than changed copies of one picture [S1028].
:::

:::realworld Tech: search by words
With a shared space for pictures and text, a photo library can store one vector for each picture. A query such as "red bicycle in snow" becomes a vector too, and the nearest pictures are shown. No person has tagged the photos.
:::

:::realworld Business: products and descriptions
A shop has a picture and a text for each product. These are ready-made positive pairs. False negatives are a real danger: ten sellers may offer the same shirt, and the batch then treats equal products as different. Remove duplicates before you form batches.
:::

:::realworld Research: labels from the internet are not free of opinion
Pairs collected without a filter carry the habits of the people who wrote them. The makers of CLIP report that the model learned many social biases from its data [S1004]. "No labels" does not mean "no human judgement".
:::

## Code

The code ran with PyTorch 2.16 on a processor. The data are the 1,797 small digit pictures from earlier modules [S9]. We hide the labels during training.

### Two views of each picture

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

d = load_digits()
X = torch.tensor(d.images / 16, dtype=torch.float32); Y = torch.tensor(d.target)
Xa, Xt, Ya, Yt = train_test_split(X, Y, test_size=500, random_state=0, stratify=Y)

def views(x, g, strength=1.0):
    n = len(x); r = lambda *s: (torch.rand(*s, generator=g) - 0.5) * strength
    a, s, t = 0.7 * r(n), 1 + 0.4 * r(n), 0.5 * r(n, 2)      # angle, size, shift
    m = torch.stack([torch.stack([a.cos() * s, -a.sin() * s, t[:, 0]], 1),
                     torch.stack([a.sin() * s,  a.cos() * s, t[:, 1]], 1)], 1)
    grid = F.affine_grid(m, (n, 1, 8, 8), align_corners=False)
    out = F.grid_sample(x[:, None], grid, align_corners=False)
    return (out + 0.1 * strength * torch.randn(out.shape, generator=g)).flatten(1)

g = torch.Generator().manual_seed(0)
print("training pictures:", tuple(Xa.shape), "one set of views:", tuple(views(Xa, g).shape))
```

Output:

```text
training pictures: (1297, 8, 8) one set of views: (1297, 64)
```

`affine_grid` turns each small matrix into a map of positions, and `grid_sample` reads the picture there. The angle lies between −0.35 and 0.35 radians, about 20 degrees.

### The loss

```python
def nt_xent(z1, z2, tau):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    s = z @ z.T / tau
    s.fill_diagonal_(-1e9)                                   # a view is not its own candidate
    return F.cross_entropy(s, torch.arange(len(z)).roll(len(z1)))

s = torch.tensor([0.9, 0.5, -0.2])
for tau in (0.5, 0.1):
    p = (s / tau).softmax(0)
    print(f"tau {tau}: p = {[round(v, 3) for v in p.tolist()]}, loss {-p[0].log().item():.3f}")
same = torch.ones(4, 8)
print("all vectors equal:", round(nt_xent(same, same, 0.2).item(), 3), " log 7 =", round(np.log(7), 3))
```

Output:

```text
tau 0.5: p = [0.641, 0.288, 0.071], loss 0.445
tau 0.1: p = [0.982, 0.018, 0.0], loss 0.018
all vectors equal: 1.946  log 7 = 1.946
```

The first two lines repeat the example by hand. The last line shows a collapsed encoder: its loss is log 7, as bad as pure guessing. That is how negatives punish collapse. The targets `roll(len(z1))` say that the partner of view *i* is view *i* + *B*, and the other way round.

**Settings that matter**

| Setting | Meaning | Usual start | What changes |
|---|---|---|---|
| `tau` | Temperature | 0.1 to 0.5 | Small: attention to hard negatives. Large: weak, even push |
| batch | Number of pictures | As large as fits | More candidates, more false negatives too |
| strength | Size of the changes | Test with a few labels | Too weak: shortcuts. Too strong: the content is lost |
| `F.normalize(dim=…)` | Axis along which the length becomes 1 [S1017] | default `dim=1` | Wrong axis: the similarities have no meaning |

### Training without labels, testing with few

```python
def nets():
    torch.manual_seed(0)
    f = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
    h = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32))
    return f, h

def pretrain(tau=0.2, batch=256, strength=1.0, steps=600):
    f, h = nets(); g = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW([*f.parameters(), *h.parameters()], 2e-3)
    for _ in range(steps):
        x = Xa[torch.randperm(len(Xa), generator=g)[:batch]]
        loss = nt_xent(h(f(views(x, g, strength))), h(f(views(x, g, strength))), tau)
        opt.zero_grad(); loss.backward(); opt.step()
    return f, h

def probe(f, k, repeats=20):
    """Linear probe: k labels for each digit, average over random choices of the labels."""
    with torch.no_grad(): A, T = f(Xa.flatten(1)).numpy(), f(Xt.flatten(1)).numpy()
    m, s = A.mean(0), A.std(0) + 1e-6; A, T = (A - m) / s, (T - m) / s; r = []
    for q in range(repeats):
        c = np.random.default_rng(q)
        i = np.concatenate([c.choice(np.where(Ya == u)[0], k, replace=False) for u in range(10)])
        r.append(LogisticRegression(C=0.1, max_iter=500).fit(A[i], Ya[i]).score(T, Yt))
    return np.mean(r), np.std(r)

f, h = pretrain()
for name, e in (("raw pixels", nn.Identity()), ("untrained encoder", nets()[0]), ("self-supervised encoder", f)):
    print(f"{name:24}", "  ".join(f"{k:2} labels: {m:.3f} ± {s:.3f}" for k in (1, 2, 20) for m, s in [probe(e, k)]))
```

Output:

```text
raw pixels                1 labels: 0.593 ± 0.063   2 labels: 0.711 ± 0.036  20 labels: 0.920 ± 0.009
untrained encoder         1 labels: 0.512 ± 0.067   2 labels: 0.657 ± 0.038  20 labels: 0.899 ± 0.008
self-supervised encoder   1 labels: 0.700 ± 0.049   2 labels: 0.802 ± 0.035  20 labels: 0.954 ± 0.008
```

The number after ± is the spread over 20 random choices of the labelled pictures.

![Line graph of test accuracy against labels for each digit. With 1, 2, 5 and 20 labels, raw pixels reach 59, 71, 83 and 92 percent, an untrained encoder 51, 66, 78 and 90, and the self-supervised encoder 70, 80, 89 and 95.](images/topic-1-labels.svg)

*What to notice: the gain is about 11 points with one label for each digit, and about 3 points with 20. An untrained network is worse than the raw pixels, so the gain comes from the training and not from the shape of the network.*

### The effect of one setting

```python
for strength in (0.0, 1.0, 2.0):
    print(f"strength {strength}: {probe(pretrain(strength=strength)[0], 2)[0]:.3f} with 2 labels")
```

Output:

```text
strength 0.0: 0.575 with 2 labels
strength 1.0: 0.802 with 2 labels
strength 2.0: 0.711 with 2 labels
```

With strength 0 both views are the same picture. The task is then solved by any encoder that does not mix pictures up, and nothing about digits is learned. The features become even worse than raw pixels.

### What the head forgets

We ask a linear layer whether a picture stands upside down. The views never turned pictures by 180 degrees in the first run. In the second run they do so half of the time.

```python
def train_turned():
    f, h = nets(); g = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW([*f.parameters(), *h.parameters()], 2e-3)
    def turned(x):
        half = torch.rand(len(x), generator=g) < 0.5
        return views(torch.where(half[:, None, None], x.flip(1, 2), x), g)
    for _ in range(600):
        x = Xa[torch.randperm(len(Xa), generator=g)[:256]]
        loss = nt_xent(h(f(turned(x))), h(f(turned(x))), 0.2)
        opt.zero_grad(); loss.backward(); opt.step()
    return f, h

def knows_side(e):
    with torch.no_grad():
        A, T = (torch.cat([e(x.flatten(1)), e(x.flip(1, 2).flatten(1))]) for x in (Xa, Xt))
    m, s = A.mean(0), A.std(0) + 1e-6
    lab = lambda x: np.repeat([0, 1], len(x))
    return LogisticRegression(max_iter=2000).fit((A - m) / s, lab(Xa)).score((T - m) / s, lab(Xt))

f2, h2 = train_turned()
for name, a, b in (("never turned", f, h), ("turned by half", f2, h2)):
    print(f"{name:15} h: {knows_side(a):.3f}   z: {knows_side(nn.Sequential(a, b)):.3f}   (0.5 = chance)")
```

Output:

```text
never turned    h: 0.890   z: 0.735   (0.5 = chance)
turned by half  h: 0.867   z: 0.629   (0.5 = chance)
```

In both runs **h** knows more than **z**. When the views are turned, **z** falls to 0.63, not far above chance, while **h** still reaches 0.87. That is one reason for throwing the head away. Neither value reaches 0.5: the loss asks for forgetting, and gets it only in part.

### Collapse

```python
f3, h3 = nets(); g = torch.Generator().manual_seed(0)
opt = torch.optim.AdamW([*f3.parameters(), *h3.parameters()], 2e-3)
for step in range(301):
    x = Xa[torch.randperm(len(Xa), generator=g)[:256]]
    z1, z2 = (F.normalize(h3(f3(views(x, g))), dim=1) for _ in range(2))
    loss = (z1 - z2).square().sum(1).mean()                  # only "agree", no negatives
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3}: loss {loss.item():.6f}  spread {z1.std(0).mean().item():.4f}  (healthy: {1 / 32 ** 0.5:.3f})")
print("accuracy with 2 labels:", round(probe(f3, 2)[0], 3))
```

Output:

```text
step   0: loss 0.020112  spread 0.0193  (healthy: 0.177)
step 100: loss 0.000007  spread 0.0004  (healthy: 0.177)
step 200: loss 0.000003  spread 0.0002  (healthy: 0.177)
step 300: loss 0.000001  spread 0.0001  (healthy: 0.177)
accuracy with 2 labels: 0.325
```

The loss looks perfect, and the features are ruined. For vectors of length 1 with *d* entries, a healthy spread is about 1/√*d*. Watch this number, not only the loss.

### Joining images and text in code

We join two digits into one wide picture and describe it with three words: "3 left-of 5". Captions whose two digits have a sum ending in 3 are never shown in training. They test whether the model can combine known parts in a new way.

```python
def pairs(x, y, n, g, new=False):
    a, b = (torch.randint(0, len(x), (4 * n,), generator=g) for _ in range(2))
    held = (y[a] + y[b]) % 10 == 3
    keep = (held if new else ~held) & (y[a] != y[b]); a, b = a[keep][:n], b[keep][:n]
    return torch.cat([x[a], x[b]], 2).flatten(1), torch.stack([y[a], torch.full_like(a, 10), y[b]], 1)

class Text(nn.Module):
    def __init__(self, order):
        super().__init__(); self.word = nn.Embedding(11, 32); self.order = order
        self.net = nn.Sequential(nn.Linear(96 if order else 32, 128), nn.ReLU(), nn.Linear(128, 32))
    def forward(self, t):
        e = self.word(t)
        return F.normalize(self.net(e.flatten(1) if self.order else e.mean(1)), dim=1)

def join(order, steps=1500, batch=64):
    torch.manual_seed(0); g = torch.Generator().manual_seed(0)
    image = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 32)); text = Text(order)
    scale = nn.Parameter(torch.tensor(10.0).log())
    opt = torch.optim.AdamW([*image.parameters(), *text.parameters(), scale], 2e-3)
    for _ in range(steps):
        x, t = pairs(Xa, Ya, batch, g)
        s = scale.exp().clamp(max=100) * F.normalize(image(x), dim=1) @ text(t).T
        y = torch.arange(batch)
        loss = (F.cross_entropy(s, y) + F.cross_entropy(s.T, y)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return image, text

captions = torch.tensor([(a, 10, b) for a in range(10) for b in range(10) if a != b])
def test(image, text, new):
    x, t = pairs(Xt, Yt, 1000, torch.Generator().manual_seed(1), new)
    with torch.no_grad(): best = captions[(F.normalize(image(x), dim=1) @ text(captions).T).argmax(1)]
    exact = (best == t).all(1).float().mean().item()
    digits = (best.sort(1)[0] == t.sort(1)[0]).all(1).float().mean().item()
    return exact, digits

models = {order: join(order) for order in (True, False)}
for order, (image, text) in models.items():
    for new in (False, True):
        e, w = test(image, text, new)
        print(f"text encoder {'with' if order else 'without'} order, {'new' if new else 'seen'} captions: exact {e:.3f}, right two digits {w:.3f}")
```

Output:

```text
text encoder with order, seen captions: exact 0.961, right two digits 0.961
text encoder with order, new captions: exact 0.947, right two digits 0.947
text encoder without order, seen captions: exact 0.501, right two digits 0.973
text encoder without order, new captions: exact 0.452, right two digits 0.916
```

The model chooses among 90 captions. With word order it is nearly as good for new captions as for seen ones. This is zero-shot classification in miniature: no picture with these captions was ever shown. The encoder that averages the words finds the two digits, but gets the order right only about half of the time. It cannot do better, because "3 left-of 5" and "5 left-of 3" have the same average.

### Common errors and how to fix them

```python
z = torch.randn(4, 8)
F.cross_entropy(z @ z.T, torch.arange(8))  # error
```

Output:

```text
ValueError: Expected input batch_size (4) to match target batch_size (8).
```

The table has 4 rows and there are 8 targets. Give one target for each row. With two views of *B* pictures, both numbers must be 2*B*.

Other errors:

- The loss falls much faster than usual, but the features do not improve on raw pixels: you forgot to mask the diagonal **and** used the view itself as its target, or both views are equal. In our test the loss was 1.9 after 600 steps in both cases, against 3.4 in the correct run.
- The loss stays at log(2*B* − 1): the encoder has collapsed, or the learning rate is too high.
- Excellent results on test data that are too good: the test pictures were part of the unlabelled training data, or copies of them were.

### Practice examples

**Practice 1.** Check the gradient formula with autograd.

```python
s = torch.tensor([0.9, 0.5, -0.2], requires_grad=True); tau = 0.5
F.cross_entropy((s / tau)[None], torch.tensor([0])).backward()
p = (s / tau).softmax(0).detach()
print("autograd:", [round(v, 3) for v in s.grad.tolist()])
print("formula: ", [round(v, 3) for v in ((p - torch.tensor([1.0, 0, 0])) / tau).tolist()])
```

Output:

```text
autograd: [-0.718, 0.576, 0.142]
formula:  [-0.718, 0.576, 0.142]
```

**Practice 2.** Count the false negatives in a batch of 256.

```python
g = torch.Generator().manual_seed(0); y = Ya[torch.randperm(len(Ya), generator=g)[:256]]
same = (y[:, None] == y[None]).float(); n = len(y)
print(f"{((same.sum() - n) / (n * (n - 1))).item():.1%} of the negatives show the same digit")
```

Output:

```text
9.8% of the negatives show the same digit
```

**Practice 3.** Measure alignment and uniformity for the trained, untrained and collapsed networks.

```python
def measure(f, h):
    g = torch.Generator().manual_seed(5)
    with torch.no_grad(): a, b = (F.normalize(h(f(views(Xt, g))), dim=1) for _ in range(2))
    apart = torch.pdist(a).square()
    return (a - b).square().sum(1).mean().item(), apart.mul(-2).exp().mean().log().item()
for name, m in (("trained", (f, h)), ("untrained", nets()), ("collapsed", (f3, h3))):
    a, u = measure(*m); print(f"{name:10} alignment {a:.3f}  uniformity {u:.3f}")
```

Output:

```text
trained    alignment 0.344  uniformity -3.159
untrained  alignment 0.021  uniformity -0.053
collapsed  alignment 0.000  uniformity -0.000
```

Lower is better for both. The untrained and the collapsed networks align well, and fail on uniformity.

**Practice 4.** The sigmoid loss at the start. Why the bias of −10?

```python
torch.manual_seed(0); B = 256
v, w = (F.normalize(torch.randn(B, 64), dim=1) for _ in range(2)); y = 2 * torch.eye(B) - 1
for b in (0.0, -10.0):
    terms = -F.logsigmoid(y * (10 * v @ w.T + b)) / B; pos = terms.diag().sum().item()
    print(f"bias {b:5}: from positives {pos:.2f}, from negatives {terms.sum().item() - pos:.2f}")
```

Output:

```text
bias   0.0: from positives 0.89, from negatives 220.83
bias -10.0: from positives 10.03, from negatives 0.03
```

**Practice 5.** The data decide what is learned. Train the order-aware model only on pictures whose left digit is the smaller one, and test it on the reverse.

```python
def small_first(x, y, n, g, flip=False):
    a, b = (torch.randint(0, len(x), (4 * n,), generator=g) for _ in range(2))
    k = (y[a] > y[b]) if flip else (y[a] < y[b]); a, b = a[k][:n], b[k][:n]
    return torch.cat([x[a], x[b]], 2).flatten(1), torch.stack([y[a], torch.full_like(a, 10), y[b]], 1)
old = pairs
pairs = lambda x, y, n, g, new=False: small_first(x, y, n, g, new)
m = join(True)
for new in (False, True): print("left digit", "larger: " if new else "smaller:", "exact %.3f, right two digits %.3f" % test(*m, new))
pairs = old
```

Output:

```text
left digit smaller: exact 0.971, right two digits 0.971
left digit larger:  exact 0.702, right two digits 0.702
```

The accuracy falls from 0.97 to 0.70. The text encoder can use the order, but these training data never asked for it.

## Common mistakes

:::warning Choosing views that destroy the answer
If the task needs colour, side or size, do not change them. Test the choice with a small labelled set.
:::

:::warning Watching only the loss
A collapsed model without negatives has a perfect loss. Watch the spread of the vectors, and run a linear probe during training.
:::

:::warning Comparing losses across batch sizes
With more candidates the task is harder, and the loss is higher. A loss of 1.0 with 4,096 candidates is better than 0.9 with 16. Compare with log *N*.
:::

:::warning Using z for the next task
Use the output of the encoder before the projection head, unless a test says otherwise.
:::

:::warning Calling a method label-free although labels chose its settings
If you tuned the temperature on labelled data, say so, and count those labels. Otherwise the comparison with supervised learning is unfair.
:::

## Key points

:::key Labels from the data
Self-supervised learning asks questions whose answers are known: what was hidden, or which two belong together.
:::

:::key The contrastive loss
It is cross-entropy over "which candidate is my partner?". Hard negatives get the largest push, and a small temperature increases this.
:::

:::key The views define what is ignored
Whatever you change at random, you tell the network to forget. **h** forgets less than **z**.
:::

:::key Collapse
Agreement alone is not enough. Negatives, a stop-gradient design or a reconstruction target prevent the constant solution.
:::

:::key The bound
log *N* − *L* is a lower bound on the mutual information and can never pass log *N*. It does not explain good features by itself.
:::

:::key Images and text
A caption is a second view. Sentences then act as classifiers. The model learns only the differences that its batches contain.
:::

## Exam practice

**Short questions**

1. *What is a self-supervised task? Give two examples from different families.* (3 marks)

   **Model answer:** A task whose targets are computed from the input by a rule, without labels written by people. Examples: rebuilding hidden patches (reconstruction), and finding the second view of the same picture among others (contrastive).

2. *Similarities are 0.6 for the positive and 0.4 and 0.4 for two negatives, with τ = 0.2. Find the loss.* (4 marks)

   **Model answer:** The logits are 3, 2 and 2. exp gives 20.09, 7.39 and 7.39, with sum 34.86. *p₊* = 0.576, and the loss is −log 0.576 = 0.55.

3. *Why is the projection head removed after training?* (3 marks)

   **Model answer:** The loss makes **z** insensitive to everything that the views change. That information can be useful later. The layer before the head keeps more of it, and linear probes on it are usually better.

4. *An encoder is trained only to make two views agree. The loss reaches 0.000001. Why is this no success?* (3 marks)

   **Model answer:** Mapping every input to the same vector gives perfect agreement. The spread of the vectors must be checked. If it is near 0, the encoder has collapsed and holds no information.

**Long questions**

5. *Derive the best score function of InfoNCE. State the bound on mutual information and explain two limits of its use.* (10 marks)

   **Model answer:** One of *N* candidates comes from *p*(*x*|*c*), the others from *p*(*x*), and each position is equally likely. The joint density when candidate *i* is the positive is *p*(*xᵢ*|*c*) ∏ over *j* ≠ *i* of *p*(*xⱼ*). Dividing by the sum over all *i*, and then dividing above and below by the product of all *p*(*xⱼ*), gives the probability [*p*(*xᵢ*|*c*)/*p*(*xᵢ*)] / Σⱼ [*p*(*xⱼ*|*c*)/*p*(*xⱼ*)]. Cross-entropy is smallest when the softmax equals this, so exp(*s*/τ) must be proportional to the density ratio. The bound is *I* ≥ log *N* − *L*. First limit: *L* ≥ 0, so the estimate cannot pass log *N*, and large values cannot be measured with few candidates. Second limit: mutual information does not change under invertible transformations, so a high value does not guarantee features that a linear layer can use. The architecture and the loss itself also matter.

6. *A team joins pictures of street scenes with captions. The model finds the right objects but confuses "a car behind a truck" with "a truck behind a car". Explain why this can happen, and propose a remedy and a test.* (10 marks)

   **Model answer:** The loss needs only the information that separates the pairs in a batch. Most captions name different objects, so a set of words is enough, and there is no pressure to use the order. If the text encoder averages word vectors, it cannot represent the order at all. Remedy: use an encoder with positions, and add the swapped caption as a hard negative for each picture. Make sure that swapped captions are really false for that picture. Test: for each picture, compare the score of the correct caption with that of the swapped one. Chance is 50%. Report this next to ordinary retrieval, because ordinary retrieval can be high without any sense of order. Also test on relations that were not in the hard negatives, to see whether the gain is general.

## Sources

- [S1001] Chen and others, SimCLR, ICML 2020
- [S1002] van den Oord, Li and Vinyals, InfoNCE, 2018 (preprint)
- [S1003] Wang and Isola, alignment and uniformity, ICML 2020
- [S1004] Radford and others, CLIP, 2021
- [S1005] Zhai and others, SigLIP, 2023
- [S1006] Chen and He, SimSiam, 2020
- [S1007] Tschannen and others, mutual information, 2019
- [S1008] Yuksekgonul and others, word order in image and text models, 2022
- [S1009] He and others, masked autoencoders, 2021
- [S1019] MedlinePlus, dextrocardia
- [S1028] Vu and others, MedAug, 2021
- [S1017] PyTorch 2.16, documentation texts, read in the installed package
- [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
