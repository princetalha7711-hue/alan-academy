# Topic 4: Why deep networks generalise

## What you will learn

By the end of this topic you can:

- state the classical view of capacity, prove a simple guarantee and calculate it for a real model
- explain why many classical guarantees say nothing about large networks
- produce double descent yourself, and explain the peak with singular values
- say when more data, a larger model or more training makes results worse, and how weight decay changes this
- judge popular explanations, such as "flat minima", and name what is still unknown

**What you need first:** Overfitting, regularisation and early stopping (Module 4, Topics 1 and 2), the training loop (Module 3, Topic 3) and Topic 3 of this module.

## The idea in plain words

A large network has more parameters than training examples. It can learn random labels by heart, as you saw in Module 4, Topic 1. By the old rules of statistics it should fail on new data. Often it does very well. Why?

There is no complete answer yet. But some parts of the puzzle are solved, and you can check them on your own computer.

**An everyday comparison.** Imagine drawing a smooth line through ten points with a bendable wire. A very short wire cannot reach all points. A wire that is only just long enough must be pulled tight through every point, and it takes strange, sharp turns between them. A much longer, springy wire also passes through all ten points, but it can relax into a gentle curve. The dangerous case is the one in the middle.

**Where the comparison stops being true.** A wire relaxes by itself because of physics. A network has no such force. Something in the model, the starting weights or the training must prefer the gentle solution. If nothing does, extra size does not help. Which part does it, and how, is the real research question.

## Formal definition

:::definition Uniform convergence
**Uniform convergence** means that, with high probability over the training set, the training error and the true error are close for **every** model of a class at the same time.
:::

:::definition VC dimension
The **VC dimension** of a set of two-class classifiers is the largest number *m* for which some *m* different inputs can be given **every** possible labelling by a classifier of the set.
:::

:::definition Interpolation threshold
A model **interpolates** when it fits its training data exactly. The **interpolation threshold** is the capacity at which this first becomes possible.
:::

:::definition Double descent
**Double descent** means that the test error first falls, then rises to a peak near the interpolation threshold, and then falls a second time while the capacity keeps growing.
:::

:::definition Effective model complexity
The **effective model complexity** of a training procedure is the largest number of examples on which it still reaches a training error close to zero. It depends on the network **and** on how it is trained.
:::

The second definition follows the textbook *Deep Learning*, section 5.2 [S1062], the third and fourth follow Belkin and others [S1052], and the last follows Nakkiran and others [S1053].

:::formula Guarantee for a finite set of models
**R ≤ R̂ + √( (ln K + ln(1/δ)) / (2n) )**

- *R*: true error rate; *R̂*: training error rate
- *K*: number of models that you could have chosen, fixed before seeing the data
- *n*: number of independent training examples
- *δ*: the accepted chance that the guarantee fails, for example 0.05
:::

:::formula Smallest solution
**w = A⁺y = Σᵢ (uᵢ · y / σᵢ) vᵢ**

- **A**: the matrix of features, with one row for each example; **y**: the targets
- *σᵢ*: the singular values of **A** that are not zero; **uᵢ**, **vᵢ**: their left and right singular vectors
- **A⁺**: the pseudo-inverse. If many **w** fit equally well, it gives the one with the smallest length ‖**w**‖
:::

## How it works

### The classical view

**The argument.** Take one fixed model. Its training error is an average over *n* independent examples. By a standard result, Hoeffding's inequality, the chance that the true error is more than *t* above this average is at most e^(−2*nt*²).

But you do not take a fixed model. You search among *K* models and keep the best. The chance that **any** of them deceives you is at most the sum of the chances: *K* · e^(−2*nt*²). Set this equal to *δ* and solve for *t*. The result is the formula above.

So the gap shrinks with more data and grows with more choice. Infinite sets of models need other measures of choice, and the VC dimension is one of them. The bounds keep this pattern: they grow with capacity and shrink with the number of examples [S1062]. Together with a falling training error, this gives the U-shaped curve of Module 4.

**The same story as bias and variance.** Train on many different training sets. The **bias** is the error of the average prediction. The **variance** is how much the predictions scatter around their average. The expected squared error is squared bias plus variance, plus the noise of the labels. Small models have much bias, and large ones are expected to have much variance [S1062].

![Line graph with two measured curves against the number of features, for 300 training pictures. The squared bias falls from 0.53 at 10 features to 0.10 at 250 and stays near 0.09. The variance rises from 0.15 at 10 features to 0.69 at 250, jumps to 638 at 300, and falls to 0.06 at 3,000.](images/topic-4-bias.svg)

*What to notice: on the left, everything follows the textbook. On the right the variance falls again, although the model keeps growing. The bias at 300 is left out: with that much variance, 30 runs cannot measure it.*

**Where the classical view breaks.** Three findings hurt it:

1. **Capacity alone cannot be the answer.** Standard picture networks reached a training accuracy of 100% on random labels. With true labels, the same network reached **89%** on the CIFAR-10 test set, and still **86%** without any added regularisation [S1051]. So the same class of models contains excellent and useless solutions. A measure of the class cannot tell them apart.
2. **The guarantees are often empty.** An error rate cannot exceed 1. For one network with two classes, the VC guarantee gave a limit of **26 million** [S1061]. A guarantee above 1 is called **vacuous**: it is true and says nothing.
3. **Some grow in the wrong direction.** Several published guarantees became *worse* with more training data, while the real error fell. In constructed cases, even the tightest guarantee based on uniform convergence stays close to 1 although the true error is close to 0 [S1054].

**What was learned from this.** Count not the models that are possible, but the ones that training actually prefers. Give each model *h* a share *P*(*h*) before you see the data. The shares add up to at most 1. Then ln *K* is replaced by ln(1/*P*(*h*)) [S1057]. A model that you considered likely in advance costs little. If a model can be written down in *b* bits, its share can be 2^(−*b*), and ln(1/*P*) = *b* · ln 2. So **a network that can be compressed has a better guarantee**, no matter how many parameters it started with. With a related idea, called **PAC-Bayes**, a team obtained guarantees between **16% and 22%** for networks with up to 2.4 million weights, trained on 55,000 pictures. They hold for a version of the network whose weights are shaken at random around the trained values. On test pictures this version made about 3.4% errors [S1061]. That is loose, but no longer empty. You will calculate such a guarantee below.

### Double descent

**The experiment.** We take a network with one hidden layer, but we leave the first layer at its random starting values. Only the last layer is learned. This is called a **random feature model**. The last layer is then a linear problem that can be solved exactly, so no learning rate can confuse the result. We use 300 digits and change only the number *N* of hidden neurons.

![Two graphs against the number of features. Above, the test error with clean labels falls from 45% to 7% at 150 features, jumps to 79% at 300, and falls to 2.6% at 10,000. With 15% wrong labels the best early value is 16% at 60 features, the peak 87% and the last value 18%. The training error with clean labels is 0 from 150 features on. Below, the norm of the weights has its peak at 300 as well.](images/topic-4-double.svg)

*What to notice: the peak stands exactly where the number of features equals the number of pictures. With clean labels the largest model is the best. With wrong labels it is slightly worse than the best small one.*

Belkin and others described this shape in 2019 with the same kind of model, and also for small networks and random forests [S1052].

**Why is there a peak?** Look at the formula for the smallest solution. Each part of the solution is divided by a singular value *σᵢ*.

- **N well below n:** too few features. The model cannot follow every wrong label or accident.
- **N = n:** exactly one solution fits all data. It must follow every accident, and some *σᵢ* are almost 0. Dividing by them makes the weights enormous. A tiny change in the input then changes the answer completely.
- **N well above n:** many solutions fit exactly, and the pseudo-inverse picks the one with the smallest weights. New features help to spread the work, the small *σᵢ* move away from 0, and the weights shrink.

**Who picks the smallest solution in a network?** In a linear model, gradient descent does it by itself. Every gradient is a sum of training inputs multiplied by numbers. If you start at **w** = 0, **w** therefore always stays a combination of training inputs. There is only one such combination that fits all data, and it is the smallest solution [S1051]. Such a preference, which nobody wrote into the loss, is called **implicit bias** or **implicit regularisation**.

**Weight decay removes the peak.** With an L2 penalty *λ*, 1/*σ* becomes *σ*/(*σ*² + *λ*). For tiny *σ* this is close to 0, not enormous.

![Line graph of the test error against the number of features with 15% wrong labels. Without weight decay there is a peak of 87% at 300 features. With λ = 0.1 the error falls to 11% at 10,000 features without a peak. With λ = 1 it falls to 7%.](images/topic-4-ridge.svg)

*What to notice: with a suitable penalty, larger is never clearly worse here, and every value of the blue curve from 100 features on beats the best value of the orange one.*

For certain linear models it is proved that the best possible *λ* makes the test error fall steadily with size and with data [S1059]. So a peak is often a sign of too little regularisation.

**Trained networks.** Nakkiran and others found the same pattern in deep networks [S1053]. Their key idea: do not count parameters, compare the **effective model complexity** with the number of examples *n*. Trouble threatens where the two are about equal. This gives three kinds of double descent:

| Kind | What grows | What you may see |
|---|---|---|
| By model | Width | The peak lies where training error reaches 0 |
| By epoch | Training time | Test error falls, rises, and falls again |
| By sample | Training examples | More data moves the peak, and may hurt |

In one of their translation tasks, some models were worse with 18,000 sentences than with 4,000 [S1053].

Here is our own small test with a network in which both layers are trained:

![Two graphs against the number of hidden neurons, for 400 pictures with 20% wrong labels. Above, the test error after 3,000 steps falls to 42% at 4 neurons, rises to 44% at 6, and falls to 20% at 256. Stopped after 30 steps, it falls to 9% at 64. The training error reaches 0 at about 8 neurons. Below, the test loss after 3,000 steps has a peak of 10.5 at 6 neurons and falls to 1.2. Stopped early, it falls from 2.2 to about 0.5 without a peak.](images/topic-4-network.svg)

*What to notice: the peak lies where the training error reaches 0. It is large in the loss and only a small step in the error rate. Early stopping removes it and also gives the better network.*

Three honest remarks. The network has only 460 parameters at the peak, close to 400 pictures, but another optimiser or more steps would move the peak. We saw no second fall along the training time here. And the effect is strongest with wrong labels, though it was also found without them [S1053].

:::key What double descent does and does not say
It says that "more parameters than examples" is not a reason to expect failure. It does **not** say that a larger model is always better, that validation is unnecessary, or that overfitting does not exist.
:::

**Is this special to deep learning?** No. Our model above is a linear regression on random features. One study argues that the well-known examples outside deep learning come from counting parameters in two different ways on one axis. With a better measure of effective parameters, the curves fold back into a U. The authors say clearly that they do not treat deep networks [S1056].

### Open questions

**1. Which property of a solution predicts good generalisation?** A team trained over **10,000** networks and tested more than **40** proposed measures. Some well-known ones failed surprisingly often [S1055].

**2. Do flat minima explain it?** The idea: if the loss hardly changes when the weights move a little, the solution is robust. But look at a ReLU network. Multiply the first layer by 10 and divide the last by 10. Every output stays the same, yet the loss surface around the new weights is much steeper in some directions. The same function can be made as "sharp" as you like [S1060]. So a plain measure of flatness cannot be the explanation. Measures that ignore such rescaling are still studied.

**3. Why does generalisation sometimes come so late?** In 2022 a team trained small transformers on tables such as division modulo 97. Training accuracy was nearly perfect after fewer than 1,000 steps. Validation accuracy needed close to **a million** steps [S1058]. The authors call this **grokking**. We repeat it with addition modulo 31 and a network with one hidden layer:

![Two graphs of accuracy against training steps on a logarithmic scale. In both, training accuracy reaches 100% after about 100 steps. With weight decay 1, test accuracy stays near 0 until step 500, is 17% at 1,000 and reaches 98% at 6,000. Without weight decay it stays at 0 for all 6,000 steps.](images/topic-4-grok.svg)

*What to notice: after 100 steps the two runs look the same. If you had stopped at step 500, you would have called both a failure.*

Here weight decay makes the difference. In the original study it had a very large effect too: about half as many examples were enough. But there, late generalisation also appeared without it [S1058]. This is a tiny, exact task. It does not show that waiting helps on ordinary, noisy data.

**4. What is truly special about deep networks?** A position paper from 2025 argues that overfitting without harm, double descent and the success of large models are not special, because simple models show them and older theory covers them. The useful principle is a **soft inductive bias**: allow every solution, but prefer simple ones. In this view the special parts are learned features, and learning that carries over between very different tasks [S1057]. Others will disagree. That is a normal state for a young field.

**5. What about new conditions?** Everything above is about new data from the **same** source. Nothing in it promises success in another hospital or another year.

| Claim that you may hear | What the evidence supports |
|---|---|
| "Networks do not overfit" | They do, above all with wrong labels and near the threshold |
| "SGD finds flat minima, so it generalises" | Plain flatness can be changed without changing the function [S1060] |
| "Theory says nothing about networks" | Compression and PAC-Bayes give guarantees that are not empty, for small cases [S1061] |
| "The number of parameters measures complexity" | Training time, optimiser and penalty count as well [S1053] |

## Examples

:::example 1. By hand: a guarantee for 1,000 models
You choose the best of *K* = 1,000 models with *n* = 2,000 examples. Its training error is 10%. With *δ* = 0.05: ln 1,000 = 6.91 and ln 20 = 3.00. The gap is √(9.91 / 4,000) = 0.050. So the true error is at most **15%**, with a confidence of 95%. With a million models it would be √(16.81 / 4,000) = 0.065. A thousand times more choice costs only 1.5 points.
:::

:::example 2. By hand: an empty guarantee
A network has 100,000 weights with 32 bits each, so *K* = 2^3,200,000. Then ln *K* = 3,200,000 × 0.693 = 2.2 million. With *n* = 50,000 the gap is √(2,200,000 / 100,000) = **4.7**. An error rate cannot be 4.7. The guarantee is vacuous.
:::

:::example 3. By hand: two solutions for one equation
One example with two features (1, 2) has the target 5. Both **w** = (5, 0) and **w** = (1, 2) fit exactly. Their lengths are 5 and √5 = 2.24. Gradient descent from (0, 0) can only move along (1, 2), so it ends at (1, 2). For a new input (1, 0), the two solutions predict 5 and 1. The training error cannot tell you which one is right.
:::

:::example 4. By hand: why a small singular value hurts
A label contains an error of 0.1 in the direction of **uᵢ**. With *σᵢ* = 2 the weights change by 0.05. With *σᵢ* = 0.001 they change by **100**. With weight decay *λ* = 0.01 the factor is 0.001 / (0.000001 + 0.01) = 0.1, and the change is 0.01.
:::

:::example 5. Realistic: buying more data at the wrong moment
Imagine a team with 200 labelled samples and a fixed model without regularisation. They pay for 100 more, and the test error rises. They suspect the new labels. In fact, the larger set moved them to the threshold. The cheap test is to repeat both runs with weight decay before accusing anybody.
:::

## Real-world use

:::realworld Medicine: equal scores, different behaviour
Many different solutions can fit the same data. A large study showed that models with the same score on held-out data can behave very differently in use. The cases included medical images and risk predictions from health records [S1063]. So a clinic should test the chosen model itself on its own patients, by group, and not trust the training recipe.
:::

:::realworld Finance: few data, many signals
Imagine a fund with 240 months of data and 250 possible signals. A linear model without a penalty sits almost exactly at the interpolation threshold. Past returns are fitted perfectly, and the weights are enormous. Ridge regression, or far fewer signals chosen in advance, is the safe start.
:::

:::realworld Research: reading a scaling plot
Imagine a report in which a middle-sized model is worse than a small one, so the team stops making it larger. A reviewer should ask: was the middle model close to zero training error, and was regularisation tuned for each size? The next size may be better.
:::

:::realworld Tech: large and regularised
A common recipe in practice is a network larger than needed, together with weight decay, augmentation and a validation set. The results above explain why this is not foolish: size removes the shortage of good solutions, and the other parts choose among them.
:::

## Code

The first blocks use only NumPy and the real digits [S9]. The settings of our own function `run` are explained below it.

### Double descent in one function

```python
import numpy as np
from sklearn.datasets import load_digits

D = load_digits()
X = D.data / 16
X = X - X.mean(0)
y = D.target
targets = np.eye(10) - 0.1

def data(n, noise, seed):
    r = np.random.default_rng(seed)
    p = r.permutation(len(X))
    train, test = p[:n], p[n:n + 1000]
    labels = y[train].copy()
    k = int(noise * n)
    wrong = r.choice(n, k, replace=False)
    labels[wrong] = (labels[wrong] + r.integers(1, 10, k)) % 10
    return train, test, labels, r

def features(N, n, noise, seed):
    train, test, labels, r = data(n, noise, seed)
    W = r.normal(size=(64, N)) / np.sqrt(N)
    A = np.maximum(X[train] @ W, 0)
    B = np.maximum(X[test] @ W, 0)
    return A, B, labels, y[test]

def solve(A, T, lam):
    if lam == 0:
        return np.linalg.pinv(A, rcond=1e-10) @ T
    U, S, V = np.linalg.svd(A, full_matrices=False)
    return V.T @ ((S / (S**2 + lam))[:, None] * (U.T @ T))

def run(N, n=300, noise=0.0, lam=0.0, seeds=5):
    out = []
    for s in range(seeds):
        A, B, labels, truth = features(N, n, noise, s)
        w = solve(A, targets[labels], lam)
        out.append([((A @ w).argmax(1) != labels).mean(), ((B @ w).argmax(1) != truth).mean(), np.linalg.norm(w)])
    return np.mean(out, 0)

print("features  training  test   norm of weights")
for N in (30, 60, 150, 250, 300, 350, 600, 3000):
    tr, te, size = run(N)
    print(f"{N:8d}  {tr:8.1%}  {te:5.1%}  {size:8.1f}")
```

Output:

```text
features  training  test   norm of weights
      30     11.1%  17.9%       3.5
      60      2.2%  11.1%       6.1
     150      0.0%   7.3%      14.3
     250      0.0%  16.6%      36.6
     300      0.0%  78.8%     439.3
     350      0.0%  15.8%      41.7
     600      0.0%   4.4%      21.9
    3000      0.0%   2.7%      16.2
```

- `data` draws a new training set for each seed. If `noise` is above 0, that share of the training labels is moved to another class. The test labels stay clean.
- `features` multiplies by random weights and applies ReLU. Nothing is learned here.
- `solve` learns the last layer in one step. With `lam` = 0 it gives the smallest solution. Otherwise it is ridge regression, written with singular values.
- `run` returns the averages of training error, test error and size of the weights.

The training error is 0 from 150 features on, because the largest of ten scores can already be right. The **squared** error reaches 0 only at 300, and this is the threshold for our solver.

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `N` | Number of random features | must be given | The capacity; the peak is at `N` = `n` |
| `n` | Training pictures | 300 | Moves the peak |
| `noise` | Share of wrong training labels | 0 | Makes the peak broader and the second fall weaker |
| `lam` | Strength *λ* of the L2 penalty | 0 | Removes the peak |
| `rcond` in `pinv` | Singular values below `rcond` times the largest are treated as 0 | 1e-15 [S1064] | A large value acts like regularisation |

### The effect of noise and of weight decay

```python
for noise in (0.0, 0.15):
    for lam in (0, 0.1, 1):
        r = [f"{run(N, noise=noise, lam=lam, seeds=3)[1]:6.1%}" for N in (60, 300, 3000)]
        print(f"noise {noise:.2f}  lam {lam:<4}", *r)
```

Output:

```text
noise 0.00  lam 0     11.0%  75.6%   2.8%
noise 0.00  lam 0.1   10.9%   4.0%   2.6%
noise 0.00  lam 1     10.3%   4.4%   3.7%
noise 0.15  lam 0     17.1%  88.7%  17.5%
noise 0.15  lam 0.1   16.2%  11.1%  10.3%
noise 0.15  lam 1     13.8%   7.3%   7.0%
```

The three columns belong to 60, 300 and 3,000 features. Without a penalty, the middle column is terrible. With *λ* = 1 it is close to the last one. Small differences from the table above come from using 3 seeds, not 5.

### Looking at the cause: small singular values

```python
for N in (150, 300, 3000):
    A = features(N, 300, 0.0, 0)[0]
    S = np.linalg.svd(A, compute_uv=False)
    print(N, f"largest {S[0]:.2f}  smallest {S[-1]:.5f}  1/smallest {1 / S[-1]:.0f}")

A, B, labels, truth = features(300, 300, 0.0, 0)
for rc in (1e-15, 1e-3, 1e-2, 1e-1):
    w = np.linalg.pinv(A, rcond=rc) @ targets[labels]
    print(f"rcond {rc:g}: test error {((B @ w).argmax(1) != truth).mean():.1%}")
```

Output:

```text
150 largest 15.59  smallest 0.17502  1/smallest 6
300 largest 15.64  smallest 0.00095  1/smallest 1052
3000 largest 15.44  smallest 0.12926  1/smallest 8
rcond 1e-15: test error 70.8%
rcond 0.001: test error 27.0%
rcond 0.01: test error 4.9%
rcond 0.1: test error 8.5%
```

The default of `rcond` keeps every direction, also the hopeless ones. Dropping them repairs the model at the threshold. If you drop too many, useful directions are lost as well.

### Fitting perfectly is not the problem, but how you fit

With 3,000 features there are endless perfect solutions. We add to the smallest solution a vector that changes nothing on the training set:

```python
A, B, labels, truth = features(3000, 300, 0.0, 0)
w = solve(A, targets[labels], 0)
r = np.random.default_rng(1)
Z = r.normal(size=w.shape)
Z = Z - np.linalg.pinv(A) @ (A @ Z)
for c in (0, 0.5, 2, 10):
    v = w + c * Z
    fit = np.abs(A @ v - targets[labels]).max()
    print(f"c={c:<4} largest training deviation {fit:.0e}  norm {np.linalg.norm(v):7.1f}  test error {((B @ v).argmax(1) != truth).mean():.1%}")
```

Output:

```text
c=0    largest training deviation 6e-15  norm    15.6  test error 3.2%
c=0.5  largest training deviation 2e-14  norm    82.9  test error 6.7%
c=2    largest training deviation 5e-14  norm   326.0  test error 54.1%
c=10   largest training deviation 3e-13  norm  1628.5  test error 85.8%
```

`Z - pinv(A) @ (A @ Z)` removes everything from `Z` that the training pictures can see. All four models have perfect training results. Only the preference for small weights makes the first one good.

### Gradient descent finds the smallest solution

```python
a = np.array([[1.0, 2.0]])
t = np.array([5.0])
for start in ([0.0, 0.0], [3.0, 0.0]):
    w = np.array(start)
    for _ in range(200):
        w -= 0.1 * a.T @ (a @ w - t)
    print("start", start, "end", w.round(3), "norm", np.linalg.norm(w).round(3))
print("pinv", (np.linalg.pinv(a) @ t).round(3))
```

Output:

```text
start [0.0, 0.0] end [1. 2.] norm 2.236
start [3.0, 0.0] end [3.4 0.8] norm 3.493
pinv [1. 2.]
```

From zero, the result is that of Example 3. From another start, the part that the data cannot see stays in the weights for ever. This is one reason why the scale of the starting weights matters.

### More data can hurt

```python
for lam in (0, 1):
    print("lam", lam, [f"n={n}: {run(300, n=n, noise=0.15, lam=lam)[1]:.0%}" for n in (100, 200, 300, 400, 750)])
```

Output:

```text
lam 0 ['n=100: 28%', 'n=200: 34%', 'n=300: 87%', 'n=400: 34%', 'n=750: 9%']
lam 1 ['n=100: 15%', 'n=200: 10%', 'n=300: 8%', 'n=400: 6%', 'n=750: 4%']
```

Without a penalty and with 300 features, 300 pictures are far worse than 100. With *λ* = 1, every step to more data helps.

### A guarantee that is not empty

We train a linear classifier and then compress it: only the *k* strongest of its 640 weights stay, and each becomes +1 or −1. Such a model can be written down with log₂ C(640, *k*) bits for the places, *k* bits for the signs and 10 bits for *k* itself.

```python
from math import lgamma, log, sqrt
from sklearn.linear_model import LogisticRegression

P = D.data / 16
p = np.random.default_rng(0).permutation(len(P))
train, test = p[:1400], p[1400:]
W = LogisticRegression(C=0.1, max_iter=2000).fit(P[train], y[train]).coef_

def bits(k, m=640):
    places = (lgamma(m + 1) - lgamma(k + 1) - lgamma(m - k + 1)) / log(2)
    return places + k + 10

def gap(b, n, delta=0.05):
    return sqrt((b * log(2) + log(1 / delta)) / (2 * n))

for k in (40, 100, 200, 300):
    limit = np.sort(np.abs(W).ravel())[-k]
    Q = np.sign(W) * (np.abs(W) >= limit)
    e = [((P[s] @ Q.T).argmax(1) != y[s]).mean() for s in (train, test)]
    print(f"k={k}: {bits(k):.0f} bits, training {e[0]:.1%}, guarantee {e[0] + gap(bits(k), 1400):.1%}, test {e[1]:.1%}")
print("all 640 weights with 32 bits: gap", round(gap(640 * 32, 1400), 2))
```

Output:

```text
k=40: 262 bits, training 48.4%, guarantee 74.1%, test 48.6%
k=100: 506 bits, training 33.6%, guarantee 69.2%, test 31.7%
k=200: 779 bits, training 10.9%, guarantee 54.9%, test 12.3%
k=300: 943 bits, training 15.7%, guarantee 64.1%, test 15.4%
all 640 weights with 32 bits: gap 2.25
```

If the pictures are independent draws from one source, the best line promises at most **55%** errors, where guessing gives 90%. The test shows 12%. So the guarantee is true and useful in principle, but loose. The full weights give a gap above 1: empty. Note the trade: very few weights are cheap to write down but fit badly.

### The same function, a sharper minimum

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
x, t = torch.tensor(P[train], dtype=torch.float32), torch.tensor(y[train])
net = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.01)
for _ in range(200):
    loss = F.cross_entropy(net(x), t)
    opt.zero_grad()
    loss.backward()
    opt.step()

@torch.no_grad()
def after_shaking(size=0.02, times=20):
    saved = [q.clone() for q in net.parameters()]
    out = []
    for s in range(times):
        g = torch.Generator().manual_seed(s)
        for q, q0 in zip(net.parameters(), saved):
            q.copy_(q0 + size * torch.randn(q.shape, generator=g))
        out.append(F.cross_entropy(net(x), t).item())
    for q, q0 in zip(net.parameters(), saved):
        q.copy_(q0)
    return np.mean(out)

for a in (1, 10, 100):
    with torch.no_grad():
        net[0].weight *= a; net[0].bias *= a; net[2].weight /= a
        print(f"a={a:3}: loss {F.cross_entropy(net(x), t).item():.4f}  loss after shaking the weights {after_shaking():.4f}")
        net[0].weight /= a; net[0].bias /= a; net[2].weight *= a
```

Output:

```text
a=  1: loss 0.0199  loss after shaking the weights 0.0217
a= 10: loss 0.0199  loss after shaking the weights 0.2260
a=100: loss 0.0199  loss after shaking the weights 31.2811
```

ReLU keeps positive factors: ReLU(*a* · *z*) = *a* · ReLU(*z*). So the factor in the first layer is cancelled by the last one, and all three networks give the same answers. Only the measured "flatness" changes.

### Late generalisation

```python
def grok(weight_decay, steps=4000, P=31):
    torch.manual_seed(0)
    a, b = torch.cartesian_prod(torch.arange(P), torch.arange(P)).T
    Z = torch.cat([F.one_hot(a, P), F.one_hot(b, P)], 1).float()
    t = (a + b) % P
    p = torch.randperm(P * P)
    tr, te = p[:576], p[576:]
    m = torch.nn.Sequential(torch.nn.Linear(2 * P, 256), torch.nn.ReLU(), torch.nn.Linear(256, P))
    o = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=weight_decay)
    for i in range(steps + 1):
        if i in (100, 500, 1000, 2000, 4000):
            with torch.no_grad():
                acc = [(m(Z[s]).argmax(1) == t[s]).float().mean().item() for s in (tr, te)]
            print(f"  step {i}: training {acc[0]:.0%}, test {acc[1]:.0%}")
        l = F.cross_entropy(m(Z[tr]), t[tr])
        o.zero_grad()
        l.backward()
        o.step()

for wd in (1.0, 0.0):
    print("weight decay", wd)
    grok(wd)
```

Output:

```text
weight decay 1.0
  step 100: training 100%, test 0%
  step 500: training 100%, test 1%
  step 1000: training 100%, test 17%
  step 2000: training 100%, test 56%
  step 4000: training 100%, test 87%
weight decay 0.0
  step 100: training 100%, test 0%
  step 500: training 100%, test 0%
  step 1000: training 100%, test 0%
  step 2000: training 100%, test 0%
  step 4000: training 100%, test 0%
```

`weight_decay` in `AdamW` is **0.01** by default [S1064]. We use 1.0, which is very strong. The 961 possible sums are split into 576 for training and 385 for the test. Without decay the result is **worse than guessing** (1 in 31, about 3%): the network remembers, and what it remembers misleads it.

### Common errors and how to fix them

```python
A = np.array([[1.0, 2.0]])
np.linalg.solve(A.T @ A, A.T @ np.array([5.0]))  # error
```

Output:

```text
LinAlgError: Singular matrix
```

With more features than examples, **AᵀA** has no inverse, since many solutions exist. Use `np.linalg.pinv(A) @ y`, or add *λ* to the diagonal.

```python
A = np.ones((3, 5))
np.linalg.pinv(A) @ np.ones(5)  # error
```

Output:

```text
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 5 is different from 3)
```

`pinv(A)` has the shape (5, 3), so it needs one target for each of the 3 examples.

**Seeing no peak** is another common surprise. Usual reasons: the steps in *N* jump over the threshold, a penalty or early stopping is switched on, or the solver drops small singular values without telling you.

### Practice examples

**Practice 1.** Predict, then test: where is the peak with 150 pictures?

```python
for N in (100, 150, 200, 300):
    print(N, f"{run(N, n=150)[1]:.1%}")
```

Output:

```text
100 18.5%
150 79.5%
200 17.6%
300 9.5%
```

**Practice 2.** If the trouble is variance, averaging should help. Average the answers of 20 models with the same pictures but other random features.

```python
for N in (250, 300):
    train, test, labels, r = data(300, 0.0, 0)
    single, total = [], 0
    for i in range(20):
        W = r.normal(size=(64, N)) / np.sqrt(N)
        w = solve(np.maximum(X[train] @ W, 0), targets[labels], 0)
        out = np.maximum(X[test] @ W, 0) @ w
        single.append((out.argmax(1) != y[test]).mean())
        total = total + out
    print(f"N={N}: one model {np.mean(single):.1%}, average of 20 {(total.argmax(1) != y[test]).mean():.1%}")
```

Output:

```text
N=250: one model 15.3%, average of 20 3.3%
N=300: one model 80.0%, average of 20 76.4%
```

Near the threshold, averaging works well. Exactly on it, a few models have such enormous weights that they spoil the average of all 20.

**Practice 3.** How many bits may a model have if the gap must stay below 0.10 with 10,000 examples and *δ* = 0.05?

```python
n = 10000
print(int((2 * n * 0.10**2 - log(20)) / log(2)))
```

Output:

```text
284
```

**Practice 4.** Choose *λ* on validation pictures at the threshold, not on the test set.

```python
A, B, labels, truth = features(300, 300, 0.15, 0)
for lam in (0.001, 0.1, 1, 10, 1000):
    w = solve(A[:200], targets[labels[:200]], lam)
    print(lam, f"validation error {((A[200:] @ w).argmax(1) != labels[200:]).mean():.0%}")
w = solve(A, targets[labels], 1)
print(f"test error with lam = 1: {((B @ w).argmax(1) != truth).mean():.1%}")
```

Output:

```text
0.001 validation error 42%
0.1 validation error 31%
1 validation error 27%
10 validation error 30%
1000 validation error 52%
test error with lam = 1: 8.4%
```

The validation labels contain 15% wrong ones too, so even a perfect model would show about 15% here. The order of the settings is still useful.

## Common mistakes

:::warning "Double descent means that overfitting is harmless"
With 15% wrong labels, our largest model without a penalty still made more than twice as many errors as the same model with one.
:::

:::warning Counting parameters and calling it capacity
What matters is what the whole procedure can fit: network, optimiser, time and penalty together.
:::

:::warning Reading a vacuous guarantee as bad news
A limit of 4.7 on an error rate does not say that the network is bad. It says nothing at all.
:::

:::warning Turning a correlation into a cause
"The better network was flatter" does not show that flatness made it better. Ask what happens when only the flatness changes.
:::

:::warning Generalising from a toy
Late generalisation on sums modulo 31 is a clear effect in a tiny world. It is no advice to train a medical model a hundred times longer.
:::

## Key points

:::key The classical guarantee
The gap grows with the number of models that you could have chosen and shrinks with more data. For large networks a plain count gives limits above 1.
:::

:::key The peak
It appears where training can only just fit the data. Tiny singular values make the weights enormous.
:::

:::key The second fall
Beyond the threshold many solutions fit. A preference for small weights picks a gentle one. Without such a preference, size does not help.
:::

:::key The practical lesson
Tune weight decay or stop early, for every size. Then the peak mostly disappears, and larger models are rarely worse.
:::

:::key What is unknown
No single measure explains why trained deep networks generalise. Plain flatness fails, compression gives loose guarantees, and learned features are not yet covered by theory.
:::

## Exam practice

**Short questions**

1. *Define the interpolation threshold. Where does it lie for a linear model with N features and n examples?* (3 marks)

   **Model answer:** It is the capacity at which the model can first fit the training data exactly. For a linear model with independent features and squared error it lies at N = n, because then n equations have n unknowns.

2. *Why does a network that fits random labels cause trouble for the classical explanation?* (3 marks)

   **Model answer:** The network can fit any labelling, so its class has a huge capacity and the guarantee is empty. Yet the same network does well with true labels. So a measure of the class alone cannot explain the difference.

3. *You have 500 examples and 20 models to choose from. The best has a training error of 8%. Give the guarantee for δ = 0.05.* (3 marks)

   **Model answer:** ln 20 + ln 20 = 5.99. The gap is √(5.99 / 1,000) = 0.077. The true error is at most 8% + 7.7% = 15.7%, with a confidence of 95%.

4. *Why does multiplying one ReLU layer by 10 and dividing the next by 10 matter for the debate on flat minima?* (3 marks)

   **Model answer:** The network computes the same function, so it generalises equally well. But the loss is now steeper around the weights. So the measured sharpness changes without any change in generalisation, and plain sharpness cannot be the cause.

**Long questions**

5. *Explain the double descent curve of a random feature model with the singular values of the feature matrix, and explain what weight decay changes.* (10 marks)

   **Model answer:** The solution is Σᵢ (uᵢ · y / σᵢ) vᵢ. With few features the model cannot follow all accidents of the data, and bias dominates. Near N = n, there is exactly one solution that fits, and the smallest singular values are close to 0. Errors in the direction of their uᵢ are divided by tiny numbers. The weights and the variance become enormous, so the test error has a peak. With many more features the smallest singular values move away from 0. Many exact solutions exist and the pseudo-inverse takes the one with the smallest norm, so variance falls again. Weight decay replaces 1/σ by σ/(σ² + λ), which stays small for tiny σ. The dangerous directions are switched off and the peak disappears. For some linear models it is proved that the best λ gives a steady fall.

6. *A colleague writes: "Our network has 5 million weights and only 20,000 examples. Theory says it must overfit, so we should use the small one." Discuss.* (10 marks)

   **Model answer:** The claim relies on counting parameters. Such guarantees are empty here: a limit above 1 does not predict failure, it predicts nothing. Experiments show that networks with many more weights than examples can generalise well, and that the error can fall again beyond the interpolation threshold. But this is no promise either. Wrong labels, missing regularisation or a capacity close to the threshold can make a larger model worse. The way to decide is an experiment: train both sizes, tune weight decay and stopping time for each with equal effort, use several seeds, compare on validation data, and confirm once on the test set. In addition, test on data from the place of use, because none of these results covers a change of source. Cost and speed may still favour the small one.

## Sources

- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S1051] Zhang and others, "Understanding deep learning requires rethinking generalization", 2017
- [S1052] Belkin and others, "Reconciling modern machine learning practice and the bias-variance trade-off", 2019
- [S1053] Nakkiran and others, "Deep Double Descent", 2019
- [S1054] Nagarajan and Kolter, "Uniform convergence may be unable to explain generalization in deep learning", 2019
- [S1055] Jiang and others, "Fantastic Generalization Measures and Where to Find Them", 2019
- [S1056] Curth and others, "A U-turn on Double Descent", 2023
- [S1057] Wilson, "Deep Learning is Not So Mysterious or Different", 2025
- [S1058] Power and others, "Grokking", 2022
- [S1059] Nakkiran and others, "Optimal Regularization Can Mitigate Double Descent", 2021
- [S1060] Dinh and others, "Sharp Minima Can Generalize For Deep Nets", 2017
- [S1061] Dziugaite and Roy, "Computing Nonvacuous Generalization Bounds", 2017
- [S1062] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 5, 2016
- [S1063] D'Amour and others, "Underspecification Presents Challenges for Credibility", 2020
- [S1064] NumPy and PyTorch, documentation texts of `pinv` and `AdamW`

Links and notes are in `sources.md`. The graphs are made by `images/topic-4-graphs.py`.
