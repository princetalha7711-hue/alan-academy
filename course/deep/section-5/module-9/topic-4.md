# Topic 4: Knowing when a model is unsure

## What you will learn

By the end of this topic you can:

- test whether a confidence of 90% really means 90%, and repair it with one number
- say what the usual calibration measure hides, and which measures cannot be tricked
- build an ensemble and Monte Carlo dropout, and split their uncertainty into two parts
- turn any trained network into one that gives a set of answers with a proven hit rate
- name the assumption behind each method, and predict what happens when it breaks

**What you need first:** softmax and cross-entropy (Module 2, Topic 1), dropout (Module 4, Topic 2), decisions from costs (Module 3, Topic 6), and drift (Topic 3 of this module).

## The idea in plain words

A classifier always gives an answer. Show a digit network a picture of a shoe, and it will name a digit, often with high confidence. The largest softmax value looks like a probability, but nothing in training forces it to be one.

There are three separate questions, and each has its own tool:

- **Are the numbers honest?** When the network says 80%, is it right in 80% of such cases? This is **calibration**.
- **Would another network agree?** If five equally good networks give five answers, the data did not settle the question. This is what **ensembles** measure.
- **Can we promise something?** In place of one answer, give a set of answers that holds the truth in at least 90% of cases. This is **conformal prediction**.

**An everyday comparison.** A good weather service says "70% chance of rain". On the days with that forecast, it rains on about 70 of 100. No single day can prove the forecast right or wrong. Only many days together can.

**Where the comparison stops being true.** Weather services check themselves every day, in the same climate. A network is often checked once, on data from the past, and then used on data that change.

## Formal definition

:::definition Confidence
The **confidence** of a classifier for one example is the probability that it gives to its own answer, usually the largest softmax value.
:::

:::definition Perfect calibration
A classifier is **perfectly calibrated** if, for every value *p* between 0 and 1, exactly a share *p* of all examples with confidence *p* is answered correctly [S951].
:::

:::formula Expected calibration error (ECE)
**ECE = Σₘ (|Bₘ| / n) · |acc(Bₘ) − conf(Bₘ)|**

- *Bₘ*: the examples whose confidence lies in bin *m*, for example between 0.8 and 0.9
- |*Bₘ*|: how many they are; *n*: the number of all examples
- acc(*Bₘ*): the share of right answers in the bin; conf(*Bₘ*): the average confidence in the bin
:::

:::definition Aleatoric and epistemic uncertainty
**Aleatoric** uncertainty is noise in the data themselves, such as a blurred picture. More training data do not remove it. **Epistemic** uncertainty comes from not knowing the right model. More data reduce it [S957].
:::

:::definition Prediction set with coverage
A method that returns a set *C*(**x**) of possible answers has **coverage** 1 − α if the true answer lies in the set with probability at least 1 − α, over new calibration data and a new example [S954].
:::

:::definition Exchangeable
Data are **exchangeable** if every order of them is equally likely. Independent examples from one fixed source are exchangeable.
:::

## How it works

### Calibration

A **reliability diagram** groups the test examples by confidence and draws the share of right answers in each group [S951]. Our network has 64, 32, 32 and 10 units and learned from 400 digits with added noise.

![Two reliability diagrams for the same network. As trained, almost all bars lie far below the diagonal: at confidence 0.75 only 45 per cent are right, and the ECE is 0.141. After dividing the scores by 2.53, the bars lie close to the diagonal and the ECE is 0.041.](images/topic-4-reliability.svg)

*What to notice: on the left, almost every bar is too low, so the network is **overconfident**. On the right, one number has repaired most of it.*

**Why does this happen?** Cross-entropy rewards confidence. Once all training examples are right, the loss can still fall if the scores simply grow. On training data that is an improvement. On new data the errors become very confident errors. In a well-known study, larger networks, batch normalisation and less weight decay went together with worse calibration, while the accuracy often improved. The authors do not claim to have proved the cause [S951].

:::formula Temperature scaling
**p = softmax(z / T)**

- **z**: the scores of the trained network (logits)
- *T*: the **temperature**, one positive number for all classes and all examples
- *T* > 1 makes the probabilities more even, *T* < 1 sharper, *T* = 1 changes nothing
:::

*T* is chosen on separate **calibration data** so that the cross-entropy is smallest. The weights stay fixed. Dividing by *T* keeps the order of the scores, so the accuracy cannot change. For ResNet-110 on CIFAR-100, the ECE fell from **16.53%** to **1.26%** [S951].

**What ECE hides.** Three limits matter in practice:

1. It is easy to trick. A network that ignores the picture and always says "digit 3, 10%" has an ECE near 0 if 10% of the digits are 3. It is calibrated and useless.
2. It depends on the bins. With few examples in each bin, chance alone gives an ECE above 0. The code below shows this for a perfect model.
3. It is an average. Overconfidence for one group can hide behind good results for another.

So report a second kind of measure. A **proper scoring rule** is a measure whose expected value is best when you state the true probability. Cross-entropy is one. The **Brier score** is another [S955]:

:::formula Brier score for one example
**BS = Σ_c (p_c − y_c)²**

- *p_c*: the predicted probability of class *c*
- *y_c*: 1 for the true class and 0 for the others
- some texts also divide by the number of classes
:::

**Why it cannot be tricked.** Take one event with true probability *π* and a stated probability *q*. The expected value of (*q* − *y*)² is *π*(1 − *q*)² + (1 − *π*)*q*² = *π*(1 − *π*) + (*q* − *π*)². The first part is noise that nobody can remove. The second is smallest when *q* = *π*. Honesty is the best strategy.

### Ensembles and Monte Carlo dropout

A **deep ensemble** trains several networks on all the data, each from other random starting weights and with another order of examples, and averages their probabilities. Five networks are a common choice. On ImageNet, ten networks cut the error from **22.2%** to **18.7%** [S952].

Why does averaging help? If each of *M* networks has an error with variance *σ*², and two networks have correlation *ρ*, the average has variance

:::formula Variance of an average of M networks
**ρσ² + (1 − ρ)σ² / M**

- *σ*²: variance of one network; *ρ*: correlation between two networks
- *M*: the number of networks; the first part does not shrink with *M*
:::

So **different** networks matter more than many networks. With *ρ* = 0.5, five networks reach 0.6*σ*² and a thousand reach 0.5*σ*².

**Monte Carlo dropout** is cheaper to train. Train one network with dropout, keep dropout **on** at test time, and run the same picture several times. Each pass uses another random mask, so each pass is a slightly different network. Under certain assumptions this approximates Bayesian inference, that is, averaging over all weights that fit the data, weighted by how likely they are [S953]. The approximation can be poor, and the result depends on the dropout rate that you chose.

**Splitting the uncertainty.** Let *H* be the entropy, *H*(**p**) = −Σ *p_c* ln *p_c*. It is 0 for a certain answer and largest when all classes are equally likely.

:::formula Total uncertainty = within + between
**H(p̄) = (1/M) Σₘ H(pₘ) + I**

- **p̄**: the average of the *M* predictions **pₘ**
- the middle part: the average uncertainty of each network, a guide to aleatoric uncertainty
- *I*: the rest, never below 0. It is the **disagreement** between the networks, a guide to epistemic uncertainty
:::

![Grouped bars for an ensemble of 10 networks that never saw the digits 8 and 9. For known digits, 73 per cent of the pictures have a disagreement below 0.05. For the unknown digits only 40 per cent do, and many lie between 0.1 and 0.3.](images/topic-4-unknown.svg)

*What to notice: disagreement is higher for new digits, but 40% of them still slip through with almost no disagreement.*

This last point is important. Networks with ReLU are almost always very confident far from their training data [S956]. Networks trained in the same way can also be wrong in the same way. An ensemble lowers the risk. It does not detect everything.

**When the data change.** Temperature is fitted to one kind of data. A large comparison found that good calibration on the usual test set did not carry over to changed data, and that ensembles stayed best in most of its tests [S955]. Our small experiment tells a similar story, with another winner.

![Line graph of the ECE against extra noise from 0 to 0.6, average of three repeats. One network rises from 0.14 to 0.44. With temperature it starts at 0.04 and rises to 0.28. The ensemble of five rises from 0.08 to 0.32. Dropout with 50 passes starts at 0.06 and rises to 0.17.](images/topic-4-shift.svg)

*What to notice: temperature is best on unchanged pictures and loses its advantage as they change. Every line rises in the end.*

Here dropout did best, and temperature stayed ahead of the ensemble. The networks are tiny and the change is only noise, so do not turn this order into a rule. The common lesson is firm: **measure calibration again after every change of the data**.

| Method | Training cost | Cost for each answer | Main weakness |
|---|---|---|---|
| Temperature | None, plus a small calibration set | None | Fitted to one kind of data |
| Ensemble of *M* | *M* times | *M* times | Memory and cost |
| Monte Carlo dropout | One network | As many passes as you use | Depends on the dropout rate |

### Conformal prediction

The methods above improve the numbers but prove nothing. **Conformal prediction** gives a proof that needs no assumption about the network. It works for a bad network too, which then gives large sets. The recipe has four steps [S954]:

1. Take a trained network and *n* calibration examples that it has not seen.
2. Give each a **score** that is large when the network fits the truth badly. The simplest is *s* = 1 − (probability of the true class).
3. Sort the scores and take the one at position ⌈(*n* + 1)(1 − α)⌉. Call it *q*.
4. For a new example, return every class with 1 − *p_c* ≤ *q*.

:::formula The guarantee
**1 − α ≤ P(true answer in C(x)) ≤ 1 − α + 1/(n + 1)**

- *α*: the share of misses that you allow, for example 0.1
- *n*: the number of calibration examples; ⌈ ⌉ means rounding up
- the left side needs exchangeable data; the right side also needs scores without ties
:::

**The proof fits in four lines.** Add the score of the new example to the *n* calibration scores. If all *n* + 1 are exchangeable, the new score is equally likely to have any rank from 1 to *n* + 1. The set holds the truth exactly when its rank is at most *k* = ⌈(*n* + 1)(1 − α)⌉. The probability is *k*/(*n* + 1), which is at least 1 − α.

**What is not promised.** The word "probability" covers many calibration sets and many examples.

![Two histograms of the coverage in 3,000 random repeats with a promise of 0.90. With 50 calibration examples the coverage spreads from about 0.75 to 0.99. With 500 it stays mostly between 0.86 and 0.94.](images/topic-4-coverage.svg)

*What to notice: both average 0.90, but with 50 examples you may be unlucky and get 0.82.*

- **One calibration set can be unlucky.** Its coverage follows a Beta distribution. About 1,000 examples make it stable [S954].
- **Groups can miss out.** Coverage is **marginal**, an average over all examples. If 90% of the people are always covered and 10% never, the average is still 90%. Coverage for every single **x** cannot be guaranteed in general without further assumptions. You can calibrate each known group or class separately [S954].
- **Changed data break it.** Then the ranks are no longer equally likely. If only the inputs change, and the ratio between the new and the old density is known or can be estimated well, a weighted version repairs the guarantee [S959].

**The score decides how useful the sets are.** The simple score gives small sets but covers hard examples less often. **Adaptive** sets add up the sorted probabilities until the true class is reached, and use this sum as the score. They give larger sets to hard examples [S954].

**Numbers in place of classes.** For a predicted number, use the score |*y* − ŷ|. The answer is then ŷ ± *q*, with the same width everywhere. For widths that follow the difficulty, train a network to predict a low and a high quantile, *l*(**x**) and *h*(**x**). Use the score max(*l* − *y*, *y* − *h*) and return [*l* − *q*, *h* + *q*] [S954].

**Open problems.** Coverage for each person, guarantees under unknown change, and honest uncertainty for long generated texts are all unsolved. There is also no agreed test for epistemic uncertainty, because nobody can observe its true value.

## Examples

:::example 1. By hand: ECE with ten answers
Six answers have an average confidence of 0.9, and 3 of them are right, so 0.5. Four answers have an average confidence of 0.6, and 3 are right, so 0.75. ECE = 0.6 × |0.5 − 0.9| + 0.4 × |0.75 − 0.6| = 0.24 + 0.06 = **0.30**. The first group is overconfident, the second underconfident.
:::

:::example 2. By hand: temperature
Two classes have the scores 3 and 1. Softmax gives e³/(e³ + e¹) = **0.88**. With *T* = 2 the scores are 1.5 and 0.5, and the first class gets **0.73**. With *T* = 0.5 they are 6 and 2, and it gets **0.98**. The answer is the first class each time.
:::

:::example 3. By hand: a conformal threshold
Nine calibration scores, sorted: 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70, 0.90. With α = 0.2, *k* = ⌈10 × 0.8⌉ = 8, so *q* = **0.70**. A new picture has the probabilities cat 0.55, dog 0.35 and fox 0.10. The values 1 − *p* are 0.45, 0.65 and 0.90. The set is {cat, dog}.
:::

:::example 4. Realistic: doubtful cases go to a person
Our ensemble reads digits with 79.5% accuracy. If the 20% with the lowest confidence go to a person, the accuracy on the rest is 87.5%. At 50% it is 96%. The team chooses the point from the cost of a person and the cost of an error.
:::

![Line graph of the accuracy on the remaining pictures against the share passed to a person. Passing on the least confident first raises it from 79.5 per cent to 87.5 at 20 per cent and 96.0 at 50 per cent. Passing on at random leaves it at 79.5.](images/topic-4-referral.svg)

*What to notice: this curve tests the order of the confidences, not their size. Temperature scaling hardly changes it.*

## Real-world use

:::realworld Medicine: asking for a second look
Researchers used Monte Carlo dropout on photographs of the eye to find a disease caused by diabetes. When they passed on up to **20%** of the most uncertain decisions for a further look, the rest met the British requirements of 85% sensitivity and 80% specificity in several of their tests [S958].
:::

:::realworld Finance: a probability becomes money
Imagine a bank with 1,000 loans of 10,000 each. The model says that 2% will fail, so the bank puts aside 200,000. If 4% fail and nothing is paid back, the loss is 400,000. The ranking of the customers can be perfect while the amount is wrong. Here calibration matters more than AUC.
:::

:::realworld Tech: predicting clicks
In a comparison on advertising data, temperature scaling gave a worse Brier score than the untouched network once the data had changed [S955]. A repair fitted to last month can do harm this month.
:::

:::realworld Business: how much stock to order
A shop that receives "120 sales, give or take 15, right in at least 90% of weeks" can plan its stock. A shop that receives only "120" cannot. But a holiday week is not exchangeable with normal weeks, so the promise does not hold for it.
:::

:::realworld Research: which data to label next
Epistemic uncertainty shows where more data help. In one study of depth in pictures, it fell from **7.73** with a quarter of the data to **2.78** with all of them, while the aleatoric part stayed near 0.5 [S957].
:::

## Code

The code ran with PyTorch 2.16 and scikit-learn 1.9.1. We add noise to the digits to make the task harder.

### The data and the network

```python
import math
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
digits = load_digits(); rng = np.random.default_rng(0)
X = torch.tensor(digits.data / 16 + rng.normal(0, 0.3, digits.data.shape), dtype=torch.float32)
Y = torch.tensor(digits.target)
X_train, X_rest, Y_train, Y_rest = train_test_split(X, Y, train_size=400, random_state=0, stratify=Y)
X_cal, X_test, Y_cal, Y_test = train_test_split(X_rest, Y_rest, train_size=600, random_state=0, stratify=Y_rest)

def fit(seed, p=0.0, X=X_train, Y=Y_train):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(p),
                          nn.Linear(32, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 10))
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    for _ in range(600):
        j = torch.randint(0, len(X), (64,))
        loss = F.cross_entropy(model(X[j]), Y[j]); opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()

@torch.no_grad()
def predict(model, x, T=1.0): return (model(x) / T).softmax(1)

def measure(p, y, bins=10):
    conf, guess = p.max(1); right = (guess == y).float()
    b = (conf * bins).ceil().long().clamp(1, bins)
    ece = sum((b == k).float().mean() * (right[b == k].mean() - conf[b == k].mean()).abs() for k in b.unique())
    nll = -p[range(len(y)), y].clamp_min(1e-12).log().mean()
    brier = ((p - F.one_hot(y, p.shape[1])) ** 2).sum(1).mean()
    return f"accuracy {right.mean():.3f}  confidence {conf.mean():.3f}  ECE {ece:.3f}  log loss {nll:.3f}  Brier {brier:.3f}"

net = fit(0)
print("training:", measure(predict(net, X_train), Y_train))
print("test:    ", measure(predict(net, X_test), Y_test))
```

Output:

```text
training: accuracy 1.000  confidence 0.992  ECE 0.008  log loss 0.009  Brier 0.000
test:     accuracy 0.765  confidence 0.905  ECE 0.141  log loss 1.007  Brier 0.362
```

There are three separate parts: 400 examples to train, 600 to calibrate and 797 to test. "Log loss" is another name for cross-entropy. On new digits the network is on average 90.5% confident and 76.5% right.

### Temperature scaling

*T* is one number, so we can simply try 551 values.

```python
@torch.no_grad()
def best_temperature(model):
    z = model(X_cal); grid = torch.linspace(0.5, 6, 551)
    return min(grid.tolist(), key=lambda T: F.cross_entropy(z / T, Y_cal).item())

T = best_temperature(net)
for t in (0.5, 1.0, T, 6.0): print(f"T = {t:.2f}:", measure(predict(net, X_test, t), Y_test))
```

Output:

```text
T = 0.50: accuracy 0.765  confidence 0.951  ECE 0.185  log loss 1.829  Brier 0.404
T = 1.00: accuracy 0.765  confidence 0.905  ECE 0.141  log loss 1.007  Brier 0.362
T = 2.53: accuracy 0.765  confidence 0.748  ECE 0.041  log loss 0.685  Brier 0.324
T = 6.00: accuracy 0.765  confidence 0.450  ECE 0.317  log loss 1.002  Brier 0.458
```

The accuracy is the same in all four rows. Too small a *T* makes the network more overconfident. Too large a *T* makes it **underconfident**, which also counts as an error.

### How the number of bins changes the ECE

Here we make up a model that is **perfectly** calibrated, so the true ECE is 0.

```python
g = torch.Generator().manual_seed(0)
for n in (100, 1000, 100000):
    conf = torch.rand(n, generator=g) * 0.5 + 0.5
    right = torch.rand(n, generator=g) < conf
    p = torch.stack([conf, 1 - conf], 1); y = (~right).long()
    print(n, "examples:", {bins: measure(p, y, bins).split()[5] for bins in (5, 10, 50)})
```

Output:

```text
100 examples: {5: '0.096', 10: '0.122', 50: '0.157'}
1000 examples: {5: '0.017', 10: '0.023', 50: '0.055'}
100000 examples: {5: '0.002', 10: '0.002', 50: '0.004'}
```

With 100 examples and 50 bins, a perfect model seems to have an ECE of 0.157. Never compare two ECE values that use other bins or another number of examples.

scikit-learn draws the points of a reliability diagram for us. It expects a yes-or-no question, so we ask "was the answer right?"

```python
from sklearn.calibration import calibration_curve

p1 = predict(net, X_test).max(1)[0].numpy(); right = (predict(net, X_test).argmax(1) == Y_test).numpy()
for strategy in ("uniform", "quantile"):
    share, conf = calibration_curve(right, p1, n_bins=5, strategy=strategy)
    print(strategy, "| confidence", conf.round(3), "| right", share.round(3))
```

Output:

```text
uniform | confidence [0.387 0.528 0.71  0.974] | right [0.5   0.328 0.419 0.859]
quantile | confidence [0.627 0.912 0.988 0.999 1.   ] | right [0.381 0.667 0.855 0.931 0.994]
```

**The settings of `calibration_curve`** [S960]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `y_true`, `y_prob` | True yes/no answers, and predicted probabilities | Must be given | |
| `n_bins` | Number of bins | `5` | More bins show more detail and more noise |
| `strategy` | How the bins are cut | `'uniform'`: equal widths | `'quantile'`: equal numbers of examples, better when most confidences are near 1 |
| `pos_label` | Which label means "yes" | `None` | Needed if the labels are not 0/1 |

With equal widths, only four of the five bins contain examples, and most examples share the last one. Empty bins are left out of the result.

### An ensemble and Monte Carlo dropout

```python
nets = [fit(s) for s in range(5)]
members = torch.stack([predict(m, X_test) for m in nets])
for m in (1, 2, 5): print(f"{m} networks:   ", measure(members[:m].mean(0), Y_test))
```

Output:

```text
1 networks:    accuracy 0.765  confidence 0.905  ECE 0.141  log loss 1.007  Brier 0.362
2 networks:    accuracy 0.778  confidence 0.885  ECE 0.107  log loss 0.857  Brier 0.334
5 networks:    accuracy 0.795  confidence 0.873  ECE 0.077  log loss 0.797  Brier 0.317
```

`members` has the shape (networks, pictures, classes), and `mean(0)` averages over the networks. Every measure improves with the first few networks.

```python
drop = fit(0, p=0.3)
drop.train()
torch.manual_seed(0)
passes = torch.stack([predict(drop, X_test) for _ in range(100)])
for n in (1, 3, 10, 100): print(f"{n:3} passes: ", measure(passes[:n].mean(0), Y_test))
drop.eval(); print("dropout off:", measure(predict(drop, X_test), Y_test))
```

Output:

```text
  1 passes:  accuracy 0.705  confidence 0.814  ECE 0.109  log loss 0.966  Brier 0.427
  3 passes:  accuracy 0.758  confidence 0.742  ECE 0.025  log loss 0.760  Brier 0.351
 10 passes:  accuracy 0.769  confidence 0.733  ECE 0.056  log loss 0.698  Brier 0.325
100 passes:  accuracy 0.779  confidence 0.729  ECE 0.063  log loss 0.660  Brier 0.312
dropout off: accuracy 0.782  confidence 0.865  ECE 0.084  log loss 0.730  Brier 0.322
```

One random pass is worse than no dropout. After about ten passes most of the gain is there. The log loss keeps improving a little, but the average network is now **underconfident**: 72.9% confidence for 77.9% right answers. The low ECE after 3 passes is a coincidence of two errors that cancel, and the log loss shows this.

:::warning `train()` switches on more than dropout
If the network has batch normalisation, `train()` also makes it use the averages of the current batch and change the stored ones. Then switch on only the dropout layers: `for m in net.modules(): if isinstance(m, nn.Dropout): m.train()`.
:::

### Splitting the uncertainty

```python
def entropy(p): return -(p * p.clamp_min(1e-12).log()).sum(-1)

def split(members):
    total = entropy(members.mean(0)); within = entropy(members).mean(0)
    return total, within, total - within

a = torch.tensor([[[0.9, 0.1]], [[0.1, 0.9]]]); b = torch.tensor([[[0.5, 0.5]], [[0.5, 0.5]]])
for name, m in (("disagree", a), ("both unsure", b)): print(name, [round(v.item(), 3) for v in split(m)])

known = Y_train < 8
eight = [fit(s, X=X_train[known], Y=Y_train[known]) for s in range(5)]
P = torch.stack([predict(m, X_test) for m in eight]); total, within, between = split(P); new = Y_test >= 8
for name, q in (("digits 0 to 7", ~new), ("digits 8 and 9", new)):
    print(f"{name}: total {total[q].mean():.3f}  within {within[q].mean():.3f}  between {between[q].mean():.3f}"
          f"  | one network over 0.9 sure: {(P[0][q].max(1)[0] > 0.9).float().mean():.0%}")
```

Output:

```text
disagree [0.693, 0.325, 0.368]
both unsure [0.693, 0.693, 0.0]
digits 0 to 7: total 0.213  within 0.168  between 0.045  | one network over 0.9 sure: 80%
digits 8 and 9: total 0.508  within 0.393  between 0.115  | one network over 0.9 sure: 50%
```

In the first two lines the average prediction is (0.5, 0.5) both times. Only the split shows that the reasons differ. In the experiment, the networks never saw an 8 or a 9. The disagreement is about 2.5 times higher for these digits. Even so, a single network is more than 90% sure about half of them, although it cannot be right.

### Conformal prediction

```python
def threshold(scores, alpha):
    n = len(scores); k = math.ceil((n + 1) * (1 - alpha))
    return scores.sort()[0][k - 1].item() if k <= n else math.inf

def report(name, sets, y):
    size = sets.sum(1); cover = sets[range(len(y)), y].float()
    print(f"{name}: holds the truth {cover.mean():.3f}  average size {size.float().mean():.2f}  one digit {(size == 1).float().mean():.0%}")

p_cal, p_test = predict(net, X_cal, T), predict(net, X_test, T)
s_cal = 1 - p_cal[range(len(Y_cal)), Y_cal]
for alpha in (0.2, 0.1, 0.05, 0.01):
    q = threshold(s_cal, alpha)
    report(f"alpha {alpha:<4} q = {q:.3f}", 1 - p_test <= q, Y_test)
```

Output:

```text
alpha 0.2  q = 0.725: holds the truth 0.828  average size 1.18  one digit 81%
alpha 0.1  q = 0.892: holds the truth 0.906  average size 1.73  one digit 48%
alpha 0.05 q = 0.956: holds the truth 0.955  average size 2.40  one digit 27%
alpha 0.01 q = 0.994: holds the truth 0.995  average size 4.39  one digit 5%
```

`sets` is a table of true and false: one row for each picture, one column for each digit. A smaller α gives larger sets. That is the price of a stronger promise: at 99%, the average set holds more than four digits.

**Is every digit treated equally?**

```python
q = threshold(s_cal, 0.1); sets = 1 - p_test <= q
print("by digit, one q:    ", [round(sets[Y_test == c, c].float().mean().item(), 2) for c in range(10)])
q_c = torch.tensor([threshold(s_cal[Y_cal == c], 0.1) for c in range(10)])
sets_c = 1 - p_test <= q_c
print("by digit, own q:    ", [round(sets_c[Y_test == c, c].float().mean().item(), 2) for c in range(10)])
report("own q for each digit", sets_c, Y_test)
```

Output:

```text
by digit, one q:     [0.96, 0.9, 0.9, 0.86, 0.94, 0.93, 0.95, 0.95, 0.82, 0.85]
by digit, own q:     [0.86, 0.85, 0.94, 0.89, 0.93, 0.93, 0.99, 0.94, 0.97, 0.85]
own q for each digit: holds the truth 0.913  average size 1.82  one digit 44%
```

With one *q*, the digit 8 is covered in only 82% of cases and the digit 0 in 96%. With an own *q* for each digit, the promise holds for each digit on average. But each *q* now rests on about 60 examples, so the measured values still vary.

**Two scores compared.**

```python
def cumulative(p):
    v, i = p.sort(1, descending=True)
    return torch.empty_like(p).scatter(1, i, v.cumsum(1))

qa = threshold(cumulative(p_cal)[range(len(Y_cal)), Y_cal], 0.1); sets_a = cumulative(p_test) <= qa
hard = p_test.max(1)[0] < 0.6
for name, s in (("simple score", sets), ("cumulative score", sets_a)):
    report(name + ", all ", s, Y_test); report(name + ", hard", s[hard], Y_test[hard]); print("   empty sets:", (s.sum(1) == 0).sum().item())
```

Output:

```text
simple score, all : holds the truth 0.906  average size 1.73  one digit 48%
simple score, hard: holds the truth 0.846  average size 2.70  one digit 0%
   empty sets: 0
cumulative score, all : holds the truth 0.921  average size 3.16  one digit 13%
cumulative score, hard: holds the truth 0.976  average size 4.62  one digit 1%
   empty sets: 45
```

`cumulative` sorts the probabilities, adds them up, and `scatter` puts each sum back in the place of its digit. The simple score reaches 90% on average but only 85% on hard pictures. The cumulative score covers hard pictures, with larger sets. It also gives 45 **empty** sets: pictures whose first probability is already above the threshold. In practice, one always adds the most likely class.

**What if the data change?**

```python
for extra in (0.0, 0.2, 0.4):
    torch.manual_seed(1); x = X_test + extra * torch.randn_like(X_test)
    report(f"extra noise {extra}", 1 - predict(net, x, T) <= q, Y_test)
```

Output:

```text
extra noise 0.0: holds the truth 0.906  average size 1.73  one digit 48%
extra noise 0.2: holds the truth 0.870  average size 1.81  one digit 45%
extra noise 0.4: holds the truth 0.773  average size 1.86  one digit 41%
```

The promise of 90% falls to 77%, and the sets hardly grow. No message warns you. Conformal prediction needs the drift alarms of Topic 3.

### Common errors and how to fix them

**Too few calibration examples.** With 8 examples and α = 0.1, *k* = ⌈9 × 0.9⌉ = 9, but there is no ninth score.

```python
scores = torch.arange(1, 9) / 10
scores.sort()[0][math.ceil(9 * 0.9) - 1]  # error
```

Output:

```text
IndexError: index 8 is out of bounds for dimension 0 with size 8
```

Our function returns infinity in this case, and the set then holds every class. That is honest: 8 examples cannot support a 90% promise. You need at least 1/α − 1 examples.

```python
print(threshold(scores, 0.1), threshold(scores, 0.2))
```

Output:

```text
inf 0.800000011920929
```

**Several classes in `calibration_curve`.** It accepts only two.

```python
calibration_curve(Y_test.numpy(), p1)  # error
```

Output:

```text
ValueError: y_true takes value in {0, 1, 2, 3, 4, 5, 6, 7, 8, 9} and pos_label is not specified: either make y_true take value in {0, 1} or {-1, 1} or pass pos_label explicitly.
```

**Dropout switched off.** This mistake gives no message, only a spread of exactly 0:

```python
drop.eval()
same = torch.stack([predict(drop, X_test[:3]) for _ in range(20)])
print(same.std(0).max().item())
```

Output:

```text
0.0
```

### Practice examples

**Practice 1.** Pass the least confident pictures to a person. What accuracy remains on the rest?

```python
P5 = members.mean(0); conf, guess = P5.max(1); right = (guess == Y_test).float(); order = conf.argsort(descending=True)
for share in (0, 0.1, 0.2, 0.4):
    keep = order[:round(len(order) * (1 - share))]
    print(f"pass on {share:.0%}: accuracy on the rest {right[keep].mean():.3f}, least confidence kept {conf[keep[-1]]:.2f}")
```

Output:

```text
pass on 0%: accuracy on the rest 0.795, least confidence kept 0.31
pass on 10%: accuracy on the rest 0.842, least confidence kept 0.57
pass on 20%: accuracy on the rest 0.875, least confidence kept 0.73
pass on 40%: accuracy on the rest 0.933, least confidence kept 0.93
```

**Practice 2.** Is the log loss of an ensemble always at least as good as the average of its members?

```python
each = [F.nll_loss(m.clamp_min(1e-12).log(), Y_test).item() for m in members]
print("five networks:", np.round(each, 3), "average", round(np.mean(each), 3))
print("their mixture:", round(F.nll_loss(members.mean(0).log(), Y_test).item(), 3))
```

Output:

```text
five networks: [1.007 0.955 0.906 1.021 1.086] average 0.995
their mixture: 0.797
```

Yes, always. The curve −ln *p* bends upwards, so its value at an average is never above the average of its values. This is called Jensen's inequality. The mixture may still lose against its single best member.

**Practice 3.** Check the Beta formula for the coverage. With uniform scores between 0 and 1, the coverage of a threshold *q* is *q* itself. The formula uses *a* = *n* + 1 − *l* and *b* = *l*, with *l* = ⌊(*n* + 1)α⌋, and ⌊ ⌋ means rounding down [S954].

```python
rng = np.random.default_rng(0); covers = {20: [], 200: [], 2000: []}
for n in covers:
    for _ in range(2000):
        s = np.sort(rng.random(n)); covers[n].append(s[math.ceil((n + 1) * 0.9) - 1])
    l = math.floor((n + 1) * 0.1 + 1e-9); a, b = n + 1 - l, l
    print(n, f"mean {np.mean(covers[n]):.3f}  spread {np.std(covers[n]):.4f}  formula {math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))):.4f}")
```

Output:

```text
20 mean 0.902  spread 0.0629  formula 0.0626
200 mean 0.901  spread 0.0212  formula 0.0211
2000 mean 0.900  spread 0.0069  formula 0.0067
```

Ten times more examples make the spread about three times smaller, because it shrinks like 1/√*n*.

**Practice 4.** Give an interval for a number whose noise grows with *x* (made-up data). The network learns the 5% and the 95% quantile. The loss for a level *τ* is max(*τe*, (*τ* − 1)*e*) with *e* = *y* − prediction. At a high level, a prediction that is too low costs much more than one that is too high.

```python
rng = np.random.default_rng(0); x = torch.tensor(rng.uniform(0, 4, (3000, 1)), dtype=torch.float32)
y = torch.sin(2 * x[:, 0]) + 0.05 * torch.tensor(rng.normal(size=3000), dtype=torch.float32) * (1 + 3 * x[:, 0])
torch.manual_seed(0); f = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
opt = torch.optim.AdamW(f.parameters(), 3e-3); level = torch.tensor([0.05, 0.95])
for _ in range(1500):
    e = y[:100, None] - f(x[:100]); loss = torch.maximum(level * e, (level - 1) * e).mean()
    opt.zero_grad(); loss.backward(); opt.step()
lo, hi = f(x).detach().T; s = torch.maximum(lo - y, y - hi); q = threshold(s[1000:2000], 0.1)
x, y, lo, hi = (v[2000:] for v in (x[:, 0], y, lo, hi))
print(f"q = {q:.3f}")
print(f"before {((lo <= y) & (y <= hi)).float().mean():.3f}  after {((lo - q <= y) & (y <= hi + q)).float().mean():.3f}")
for a, b in ((0, 1), (3, 4)): m = (x >= a) & (x < b); print(f"x from {a} to {b}: width {(hi - lo + 2 * q)[m].mean():.2f}")
```

Output:

```text
q = 0.034
before 0.880  after 0.907
x from 0 to 1: width 0.51
x from 3 to 4: width 2.30
```

The network learned from only 100 points, so its raw intervals hold 88% of the new values and not 90%. The correction widens each side by 0.034, and the coverage becomes 90.7%. The intervals are more than four times wider where the noise is strong.

## Common mistakes

:::warning Reading softmax as a probability
It has the form of a probability. Whether it behaves like one must be measured on new data.
:::

:::warning Calibrating on the training data
The network is right on nearly all of them, so *T* comes out far too small. The same holds for conformal scores: *q* becomes too small and the promise is broken.
:::

:::warning Reporting ECE alone
Add the cross-entropy or the Brier score, the accuracy, the number of bins and the number of examples.
:::

:::warning "This set holds the truth with 90% probability"
The 90% belongs to the method over many cases, not to this one patient or this one group.
:::

:::warning Trusting disagreement to find every strange input
Networks can agree and be wrong together. Use drift tests and input checks as well.
:::

## Key points

:::key Calibrated and accurate are two different things
A network can be accurate and overconfident, or calibrated and useless. Proper scoring rules look at both.
:::

:::key One number repairs much
Temperature scaling lowers overconfidence without changing any answer, as long as the data stay the same.
:::

:::key Total = within + between
The average entropy of the members guides us to noise in the data. Their disagreement guides us to missing knowledge.
:::

:::key Conformal prediction
Position ⌈(*n* + 1)(1 − α)⌉ in the sorted scores gives coverage of at least 1 − α, for any network, on average, for exchangeable data.
:::

:::key Everything here can fail when the data change
Watch the inputs, and calibrate again with new labelled examples.
:::

## Exam practice

**Short questions**

1. *Of 200 predictions, 150 have an average confidence of 0.95 and 129 of them are right. The other 50 have an average confidence of 0.60 and 32 are right. Find the ECE.* (4 marks)

   **Model answer:** Shares of right answers: 129/150 = 0.86 and 32/50 = 0.64. Gaps: 0.09 and 0.04. ECE = 0.75 × 0.09 + 0.25 × 0.04 = 0.0675 + 0.01 = 0.0775.

2. *Why does temperature scaling never change the accuracy?* (2 marks)

   **Model answer:** It divides all scores of an example by the same positive number. The order of the scores stays the same, so the largest score still belongs to the same class.

3. *There are 99 calibration scores and α = 0.05. Which position in the sorted list gives q? What are the bounds for the coverage?* (3 marks)

   **Model answer:** ⌈100 × 0.95⌉ = 95, so the 95th smallest score. The coverage is at least 0.95 and, without ties, at most 0.95 + 1/100 = 0.96.

4. *Two ensembles give the average prediction (0.5, 0.5). In the first, all members say (0.5, 0.5). In the second, half say (1, 0) and half (0, 1). Which one needs more training data, and why?* (3 marks)

   **Model answer:** The second. Its members are certain but disagree, so all the uncertainty, ln 2 = 0.693, is disagreement between models. More data could settle it. In the first, the members agree that the example is a coin toss, so more data would probably not help.

**Long questions**

5. *A clinic wants a network to sort skin pictures. "It must be right in 95% of cases, and it must say so when it does not know." Turn this wish into a plan, and say what you cannot promise.* (12 marks)

   **Model answer:** Split the data by patient into training, calibration and test parts. Train a network or an ensemble of five, and fit a temperature on the calibration part. Report accuracy, log loss, Brier score and a reliability diagram. For the 95%, use conformal sets with α = 0.05. A set with one class can be shown as an answer. A set with several classes goes to a doctor. At least 19 calibration examples are needed for any useful set, and about 1,000 for a stable coverage. Because averages hide groups, measure coverage for each disease, skin tone and camera, and calibrate groups separately where there are enough examples. For unknown inputs, add a check of the picture quality and the ensemble's disagreement, tested on diseases left out of training. In use, send a random sample to doctors, measure the coverage each month, and calibrate again after a change of camera. Not promised: 95% for one particular patient, coverage after the data change, or the detection of every unknown disease. A 95% coverage of sets is also not a 95% accuracy of single answers. The team must check how many sets hold just one class.

6. *Prove the lower bound of the coverage of conformal prediction. Mark where you use exchangeability, and explain with an example why the bound fails under drift.* (10 marks)

   **Model answer:** Let *s*₁, …, *sₙ* be the calibration scores and *s* the score of the new example with its true answer. Let *k* = ⌈(*n* + 1)(1 − α)⌉ ≤ *n*, and let *q* be the *k*-th smallest calibration score. The set holds the truth exactly when *s* ≤ *q*. Without ties, this happens exactly when *s* is among the *k* smallest of all *n* + 1 scores: in that case at most *k* − 1 calibration scores lie below *s*, so *s* is not above the *k*-th smallest of them. By exchangeability, every rank from 1 to *n* + 1 is equally likely for *s*. So the probability is *k*/(*n* + 1) ≥ (*n* + 1)(1 − α)/(*n* + 1) = 1 − α. Ties can only make *s* ≤ *q* more likely. Under drift, the new score tends to be larger than the old ones, for example because a new scanner gives noisier pictures. High ranks then become more likely than low ones, and P(rank ≤ *k*) falls below 1 − α. In the lesson, extra noise lowered the coverage from 0.91 to 0.77.

## Sources

- [S951] Guo and others, "On Calibration of Modern Neural Networks", 2017
- [S952] Lakshminarayanan, Pritzel and Blundell, deep ensembles, 2017
- [S953] Gal and Ghahramani, "Dropout as a Bayesian Approximation", 2016
- [S954] Angelopoulos and Bates, "A Gentle Introduction to Conformal Prediction", 2022
- [S955] Ovadia and others, "Can You Trust Your Model's Uncertainty?", 2019
- [S956] Hein, Andriushchenko and Bitterwolf, confidence far from the training data, 2019
- [S957] Kendall and Gal, "What Uncertainties Do We Need?", 2017
- [S958] Leibig and others, uncertainty for disease detection, 2017
- [S959] Tibshirani and others, "Conformal Prediction Under Covariate Shift", 2020
- [S960] scikit-learn 1.9.1, documentation of `calibration_curve`

Links and notes are in `sources.md`. The graphs are made by `images/topic-4-graphs.py`.
