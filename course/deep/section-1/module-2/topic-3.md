# Topic 3: Gradient descent

## What you will learn

By the end of this topic you can:

- explain gradient descent, and do several steps by hand
- choose a learning rate, and recognise one that is too small or too large
- compare full-batch, mini-batch and stochastic training
- train a straight line on real medical data, in a few lines of NumPy
- name what usually goes wrong, and what to do about it

**What you need first:** Topics 1 and 2 of this module: the loss, the slope and the gradient.

## The idea in plain words

Topic 1 gave us a number to lower, the loss. Topic 2 gave us a direction, the gradient, which points uphill. Now we put the two together. Look at the slope, take a small step downhill, look again, and take another step. Repeat this many times. That is **gradient descent**, and nearly all networks learn with some form of it.

**An everyday comparison.** You are on a hillside in thick fog and want to reach the valley. You feel the slope under your feet, take one step down, and stop to feel again. You never see the valley, but you get lower with each step.

**Where the comparison stops being true.** A walker chooses the length of each step by feeling. Gradient descent multiplies the slope by a fixed number that you chose before the start. With a poor choice, it creeps along for ever, or it jumps right over the valley and lands higher up than before. No walker would do that.

## Formal definition

:::definition Gradient descent
**Gradient descent** is a method for making a function small. It starts somewhere, and repeatedly moves a small distance in the direction opposite to the gradient.
:::

:::formula The update rule
**w ← w − η · ∇L(w)**

- **w**: all the weights and biases
- ←: "is replaced by"
- η (say "eta"): the **learning rate**, a positive number that you choose
- ∇L(**w**): the gradient of the loss at the current weights
:::

:::definition Hyperparameter
A **hyperparameter** is a setting that you choose before training, such as the learning rate. A **parameter**, such as a weight, is found by the training itself.
:::

:::definition Epoch
An **epoch** is one pass through all the training examples.
:::

The definitions and the rule follow *Deep Learning*, chapter 4, and *Dive into Deep Learning*, sections 2.1.2 and 9.1 [S210] [S201] [S212].

## How it works

### Walking downhill

Let us lower L(w) = (w − 3)². We know the answer, w = 3, so we can watch the method work. The slope is 2(w − 3). Start at w = 0 with the learning rate η = 0.1.

| Step | w | Slope 2(w − 3) | Change −0.1 × slope | New w | New loss |
|---|---|---|---|---|---|
| 1 | 0 | −6 | +0.6 | 0.6 | 5.76 |
| 2 | 0.6 | −4.8 | +0.48 | 1.08 | 3.69 |
| 3 | 1.08 | −3.84 | +0.384 | 1.464 | 2.36 |

Two things happen without any help from us:

- **The direction is right.** The slope is negative, so minus the slope is positive, and *w* goes up. If we started at w = 10, the slope would be positive, and *w* would go down.
- **The steps get shorter.** Near the lowest point the slope is small, so the steps are small too, although η stays the same.

![A bowl-shaped curve with its lowest point at 3. Points run down the left side from 0. The gaps between them become smaller and smaller as they come close to 3.](images/topic-3-steps.svg)

*What to notice: the learning rate is the same for every step. The steps shrink because the slope does.*

Why does the loss fall? For a small step **s**, the change of the loss is about ∇L · **s** (Topic 2). Gradient descent takes **s** = −η∇L. The change is then about −η times the squared length of the gradient, which is never positive. But this holds only for **small** steps [S212]. That is why the learning rate matters so much.

Training usually ends after a fixed number of epochs, or when the loss has almost stopped falling.

### The learning rate

The learning rate is often the first setting to get right. Take L(w) = (w − 3)² again, and start at w = 0. One step gives:

new distance from 3 = (1 − 2η) × old distance

| η | 1 − 2η | What happens |
|---|---|---|
| 0.01 | 0.98 | Creeps: only 2% closer with each step |
| 0.1 | 0.8 | Steady progress |
| 0.5 | 0 | Reaches the lowest point in one step |
| 0.9 | −0.8 | Jumps to the other side each time, but gets closer |
| 1 | −1 | Jumps between 0 and 6 for ever |
| 1.1 | −1.2 | Gets farther away each time: it **diverges** |

So there is a sharp limit. Below it, the loss falls. Above it, the loss explodes. For a bowl, the limit is 2 divided by the curvature, which means how fast the slope itself changes [S212]. Here the slope 2(w − 3) changes by 2 for each unit of *w*, so the limit is 2/2 = 1. In a real network nobody knows the curvature in advance, so we try several values.

The next picture shows real training. A straight line predicts how far diabetes had progressed in **442** patients, from their body mass index [S208].

![Loss against epoch on a logarithmic scale for four learning rates. With 0.001 the loss hardly falls. With 0.01 it falls slowly. With 0.1 it drops quickly and stays level near 3,890. With 1.05 it rises steeply.](images/topic-3-rates.svg)

*What to notice: the data and the start are the same. Only one setting is different.*

How to read a loss curve:

| What you see | Likely cause | What to try |
|---|---|---|
| Falls very slowly, in a straight line | Rate too small | 3 to 10 times larger |
| Falls fast, then levels off | Good, or slightly too large | Keep it, or lower it near the end |
| Jumps up and down strongly | Rate too large, or batch very small | Lower rate, or larger batch |
| Grows, or becomes `inf` or `nan` | Rate far too large, or a bug | 10 times smaller, and check the inputs |

**A simple way to choose.** Try 1, 0.1, 0.01, 0.001 and 0.0001 for a few epochs each. Take the largest rate at which the loss falls steadily, and then try values around it. *Deep Learning* warns that choosing the rate is partly a matter of trying: look at the loss curve, and do not trust a formula [S214].

### Batch, mini-batch and stochastic

The loss is an average over all the examples, so the true gradient is an average over all of them too. With a million pictures, one single step would need a million forward passes. That is a lot of work for one small step.

The way out: **estimate** the gradient from a few examples. It is like tasting a spoonful of soup and not the whole pot.

:::definition Mini-batch
A **mini-batch** is a small group of examples, chosen at random, that is used for one update of the weights. The number of examples in it is the **batch size**.
:::

| Name | Examples for one step | Steps in one epoch with 442 examples | Character |
|---|---|---|---|
| Full batch | All 442 | 1 | Smooth, few steps |
| Mini-batch | For example 64 | 7 | A little noisy, many steps |
| Stochastic | 1 | 442 | Very noisy, very many steps |

"Stochastic" means "with chance in it". In the strict sense, **stochastic gradient descent** (SGD) uses one example at a time. In daily use, people say SGD for mini-batches as well [S214].

Is the estimate good enough? On average it is right: it points neither too far left nor too far right [S213]. A single estimate can be off, but the error shrinks with the **square root** of the batch size. A batch of 10,000 needs 100 times as much work as a batch of 100, but its estimate is only 10 times as exact [S214]. So huge batches bring less and less for the work they cost.

![Three maps with oval height lines and a path from the same start to the lowest point. The full batch path is smooth but has not arrived. The path with batches of 64 is slightly uneven and arrives. The path with single examples is wild and keeps jumping around the lowest point.](images/topic-3-batches.svg)

*What to notice: all three saw the data the same number of times. The full batch made only 10 steps, and single examples made 4,420.*

**Why not always one example, then?** First, the path never settles. With a fixed learning rate it keeps jumping around the lowest point, and the jumps grow with the learning rate and shrink with the batch size [S213]. Second, modern processors handle many examples at the same time, so 64 examples together cost far less time than 64 single ones [S213].

**What size do people use?** *Deep Learning* names powers of 2 from 32 to 256 as typical, because they often suit the hardware [S214]. One study of three picture datasets found the best results with sizes from **2 to 32** [S216]. Start with 32 or 64, and change it if the memory or the curve gives you a reason.

**Always shuffle.** Suppose that the data is sorted, with all the healthy patients first and all the ill ones last. Each batch then shows only one side of the truth, and pulls the weights the wrong way. So mix the examples before you form batches [S214].

:::key Learning rate and batch size belong together
A smaller batch gives noisier steps. It often needs a smaller learning rate to stay stable.
:::

### When it goes wrong

**1. Uneven scales.** Suppose one input is an age from 0 to 100 and another is a share from 0 to 1. The loss then has the shape of a long, narrow valley: very steep across, almost flat along it. A learning rate small enough for the steep direction is far too small for the flat one.

![Two maps with height lines. On the left, a long narrow valley: the path jumps from side to side and moves slowly along it. On the right, round height lines: the path goes straight to the lowest point.](images/topic-3-valley.svg)

*What to notice: in the narrow valley, most of each step goes from side to side and is wasted. In the round one, "downhill" points at the goal.*

The cure is simple. Before training, subtract the mean of each input and divide by its **standard deviation**, a measure of how widely the values are spread. Then all the inputs have a similar range, and the valley becomes rounder. This is called **standardising**.

**2. Local minima.** A curve can have several valleys. Gradient descent goes down into the one where it started. A valley that is not the deepest is called a **local minimum**. The deepest is the **global minimum**.

![A curve with two valleys, a deep one on the left and a shallow one on the right. One path starts on the left and ends in the deep valley. The other starts on the right and ends in the shallow one.](images/topic-3-minima.svg)

*What to notice: both paths follow the same rule with the same learning rate. Only the starting point is different.*

For large networks this is less of a problem than people once feared. Researchers now believe that most of the local minima that training finds are about as good as one another [S214].

**3. Flat places.** At a **saddle point** the slope is 0, but it is not a lowest point: the ground rises in some directions and falls in others, like a mountain pass. In networks with many weights, saddle points are far more common than local minima [S214]. The nearly flat ground around them can slow training down so much that it seems to have ended [S215]. Gradient descent often gets away from such places in the end [S214].

**4. Cliffs.** In some networks the loss has very steep walls. There the gradient is huge, and one step can throw the weights far away. One cure is to limit the length of the gradient [S214]. You will meet this in Module 6.

## Examples

:::example 1. By hand: one step with two weights
L(w₁, w₂) = w₁² + 3w₂², and we are at (2, 1) with η = 0.1. The gradient is (4, 6). The new weights are (2 − 0.4, 1 − 0.6) = **(1.6, 0.4)**. The loss falls from 7 to 1.6² + 3 × 0.4² = 3.04.
:::

:::example 2. In between: too large a rate
With the same start and η = 0.4, the new weights are (2 − 1.6, 1 − 2.4) = (0.4, −1.4). The loss is 0.16 + 5.88 = 6.04. The first weight did well, but the second jumped over the valley. After one more step, w₂ is 1.96 and the loss is above 11. One learning rate has to fit both directions.
:::

:::example 3. In between: counting updates
A shop has 50,000 examples, a batch size of 128, and trains for 10 epochs. One epoch needs 50,000 / 128 = 390.6 batches, so 391, and the last one is smaller. In 10 epochs there are **3,910** updates.
:::

:::example 4. Realistic: a line for medical data
We want ŷ = w·x + b for the diabetes data, where *x* is the standardised body mass index. Starting from w = 0 and b = 0, the MSE is 29,074. After 20 epochs with η = 0.1 it is 3,894. The best value that any straight line can reach is 3,890. The code below does exactly this.
:::

## Real-world use

:::realworld Medicine: settings that were really used
For the pneumonia network CheXNet, the team used mini-batches of **16** pictures and a starting learning rate of **0.001**. Whenever the loss on a separate set of pictures, kept for checking, stopped falling, they divided the rate by 10 [S206]. The training method was a relative of SGD that you will meet in Module 3.
:::

:::realworld Tech: a rate that shrank too fast
Staff at Facebook compared five ways to lower the learning rate during training, for a model that predicts clicks. One of the weak ones lowered the rate too quickly, so that training in effect ended too early [S207]. A rate that is too small does not look like an error. It looks like a finished model.
:::

:::realworld Research: an old idea from astronomy
The French mathematician Cauchy described the method in **1847**. He wanted to find the orbits of bodies in the sky from equations that were too hard to solve directly [S217].
:::

## Code

### Gradient descent in five lines

```python
import numpy as np

def descend(grad, w, lr=0.1, steps=10):
    path = [w]
    for _ in range(steps):
        w = w - lr * grad(w)
        path.append(w)
    return np.array(path)

grad = lambda w: 2 * (w - 3)
print(np.round(descend(grad, 0.0, steps=3), 3))
```

Output:

```text
[0.    0.6   1.08  1.464]
```

- `grad` is a function that returns the slope at *w*.
- `w = w - lr * grad(w)` is the update rule.
- `path` remembers every position, so we can look at it later. The numbers are those of our table.

**What the learning rate changes**

```python
for lr in (0.01, 0.1, 0.5, 0.9, 1.0, 1.1):
    p = descend(grad, 0.0, lr=lr, steps=20)
    print(f"lr {lr:4}  after 1, 2, 3 steps: {np.round(p[1:4], 2)}  after 20: {p[-1]:.2f}")
```

Output:

```text
lr 0.01  after 1, 2, 3 steps: [0.06 0.12 0.18]  after 20: 1.00
lr  0.1  after 1, 2, 3 steps: [0.6  1.08 1.46]  after 20: 2.97
lr  0.5  after 1, 2, 3 steps: [3. 3. 3.]  after 20: 3.00
lr  0.9  after 1, 2, 3 steps: [5.4  1.08 4.54]  after 20: 2.97
lr  1.0  after 1, 2, 3 steps: [6. 0. 6.]  after 20: 0.00
lr  1.1  after 1, 2, 3 steps: [ 6.6  -1.32  8.18]  after 20: -112.01
```

Compare this with the table above: creeping, steady, one step, jumping but closer, jumping for ever, and diverging.

### A line for real data

First we load the data and standardise the input.

```python
from sklearn.datasets import load_diabetes

data = load_diabetes(scaled=False)
bmi, y = data.data[:, 2], data.target
x = (bmi - bmi.mean()) / bmi.std()
print("patients:", len(x), " BMI mean and spread:", round(bmi.mean(), 2), round(bmi.std(), 2))

def fit_line(x, y, lr=0.1, epochs=20, batch=None, shuffle=True, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    batch = batch or n
    w = b = 0.0
    history = [((w * x + b - y) ** 2).mean()]
    for _ in range(epochs):
        order = rng.permutation(n) if shuffle else np.arange(n)
        for i in range(0, n, batch):
            k = order[i:i + batch]
            error = w * x[k] + b - y[k]
            grad_w, grad_b = 2 * (error * x[k]).mean(), 2 * error.mean()
            w, b = w - lr * grad_w, b - lr * grad_b
        history.append(((w * x + b - y) ** 2).mean())
    return w, b, history

w, b, h = fit_line(x, y)
print("w, b:", round(w, 2), round(b, 2))
print("loss at the start, after 1, 5 and 20 epochs:", [round(float(h[i])) for i in (0, 1, 5, 20)])
print("best possible:", np.round(np.polyfit(x, y, 1), 2))
```

Output:

```text
patients: 442  BMI mean and spread: 26.38 4.41
w, b: 44.64 150.38
loss at the start, after 1, 5 and 20 epochs: [29074, 20008, 6595, 3894]
best possible: [ 45.16 152.13]
```

- `rng.permutation(n)` gives the numbers 0 to n − 1 in random order. This is the shuffling.
- `order[i:i + batch]` takes the next group of examples.
- Both slopes are worked out **before** either number changes.
- `np.polyfit(x, y, 1)` finds the best line directly, without small steps. We use it only as a check. For networks no such direct way is known, so there we need gradient descent.

**The settings of `fit_line`**

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `lr` | The learning rate | 0.1 | Too small: slow. Too large: the loss explodes |
| `epochs` | How often to go through the data | 20 | More epochs: more time, and usually a lower training loss |
| `batch` | Batch size | `None`: all the examples | Smaller: more updates in each epoch, and more noise |
| `shuffle` | Mix the examples in each epoch | `True` | `False` is risky if the data is sorted |
| `seed` | Start of the random numbers | 0 | Another order, and a slightly different result |

### The effect of each setting

```python
print("learning rate, full batch, 20 epochs")
for lr in (0.001, 0.01, 0.1, 0.5, 1.05):
    print(f"  lr {lr:<5}  loss {fit_line(x, y, lr=lr)[2][-1]:12,.0f}")

print("batch size, lr 0.01, 20 epochs")
for size in (442, 64, 16, 1):
    w, b, h = fit_line(x, y, lr=0.01, batch=size)
    print(f"  batch {size:<4} updates {20 * int(np.ceil(442 / size)):5}  loss after 1 epoch {h[1]:7,.0f}  after 20 {h[-1]:7,.0f}")
```

Output:

```text
learning rate, full batch, 20 epochs
  lr 0.001  loss       27,136
  lr 0.01   loss       15,115
  lr 0.1    loss        3,894
  lr 0.5    loss        3,890
  lr 1.05   loss    1,143,701
batch size, lr 0.01, 20 epochs
  batch 442  updates    20  loss after 1 epoch  28,077  after 20  15,115
  batch 64   updates   140  loss after 1 epoch  22,868  after 20   3,977
  batch 16   updates   560  loss after 1 epoch  11,959  after 20   3,891
  batch 1    updates  8840  loss after 1 epoch   4,091  after 20   3,899
```

Read the second part carefully. All four runs saw each patient 20 times. Batches of 16 made 560 updates and came very close to the best loss, 3,890. The full batch made only 20 updates and is still far away. Single examples were fastest at first, but they end a little higher, because the noise never stops.

**Shuffling matters.** We sort the patients by their result, and use single examples.

```python
s = np.argsort(y)
for mix in (True, False):
    w, b, h = fit_line(x[s], y[s], lr=0.01, batch=1, shuffle=mix)
    print("shuffle", mix, " loss", round(float(h[-1])))
```

Output:

```text
shuffle True  loss 3902
shuffle False  loss 12684
```

Without shuffling, the last updates of every epoch see only patients with a high result, and pull the line up.

### Why we standardised

```python
for lr in (0.0005, 0.0015):
    w, b, h = fit_line(bmi, y, lr=lr, epochs=1000)
    print(f"raw BMI, lr {lr}: loss after 1000 epochs {h[-1]:.4g}   w {w:.3g}  b {b:.3g}")

w, b, h = fit_line(x, y, lr=0.5, epochs=5)
print(f"standardised, lr 0.5: loss after 5 epochs {h[-1]:.4g}")
print("the same line in real units: w", round(w / bmi.std(), 2), " b", round(b - w * bmi.mean() / bmi.std(), 2))
```

Output:

```text
raw BMI, lr 0.0005: loss after 1000 epochs 4250   w 6  b -2.95
raw BMI, lr 0.0015: loss after 1000 epochs 3.76e+124   w -7.24e+60  b -2.67e+59
standardised, lr 0.5: loss after 5 epochs 3890
the same line in real units: w 10.23  b -117.77
```

With raw BMI values of about 26, a rate of 0.0015 already explodes, and 0.0005 is not finished after 1,000 epochs. With the standardised input, 5 epochs are enough. The last line turns the result back into normal BMI units. In Topic 1 we tried 10 and −113.5 by hand. We were not far off.

### The same with scikit-learn

`SGDRegressor` does stochastic gradient descent for straight lines, one example at a time.

**Its main settings** [S218]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `eta0` | Learning rate at the start | 0.01 | As above. But scikit-learn puts a ½ in front of the squared error, so the same number gives steps half as long as in `fit_line` |
| `learning_rate` | How the rate changes | `'invscaling'`: it shrinks slowly | `'constant'` keeps it fixed |
| `max_iter` | Largest number of epochs | 1000 | |
| `tol` | Stop when the loss improves by less than this for 5 epochs in a row | 0.001 | `None`: always do all the epochs |
| `shuffle` | Mix after each epoch | `True` | |
| `random_state` | The seed | `None` | A number makes the result repeatable |

```python
from sklearn.linear_model import SGDRegressor

X = x.reshape(-1, 1)
for rate in (0.0001, 0.01, 1.0):
    m = SGDRegressor(learning_rate="constant", eta0=rate, max_iter=20, tol=None, random_state=0).fit(X, y)
    print(f"eta0 {rate:<6}  w {m.coef_[0]:12.2f}   loss {((m.predict(X) - y) ** 2).mean():.4g}")
m = SGDRegressor(random_state=0).fit(X, y)
print("default settings: w", round(m.coef_[0], 2), " b", round(m.intercept_[0], 2), " epochs", m.n_iter_)
```

Output:

```text
eta0 0.0001  w        26.50   loss 8188
eta0 0.01    w        40.88   loss 3933
eta0 1.0     w   2265874.60   loss 5.274e+12
default settings: w 45.03  b 152.11  epochs 29
```

The default lowers the rate as it goes, so the jumping dies down and the result is close to the best line. (It also pulls the weights very slightly towards 0. Module 4 explains why that can be useful.)

### Common errors and how to fix them

**Whole-number weights.**

```python
w = np.array([0, 0])
w -= 0.1 * np.array([4.0, 6.0])  # error
```

Output:

```text
UFuncTypeError: Cannot cast ufunc 'subtract' output from dtype('float64') to dtype('int64') with casting rule 'same_kind'
```

The weights are whole numbers and cannot take decimal steps. Start with `np.zeros(2)`, which makes decimal numbers.

**Plus in place of minus.** The code runs, but it climbs:

```python
w = 0.0
for _ in range(5):
    w = w + 0.1 * grad(w)
print("after 5 steps uphill:", round(w, 2), " loss:", round((w - 3) ** 2, 1))
```

Output:

```text
after 5 steps uphill: -4.46  loss: 55.7
```

If the loss rises from the first step, even with a tiny learning rate, check the sign.

**Numbers that explode.**

```python
with np.errstate(all="ignore"):
    w, b, h = fit_line(bmi, y, lr=0.1, epochs=200)
print("w:", w, " loss:", h[-1])
```

Output:

```text
w: nan  loss: nan
```

First came `inf`, too large to store, and then `nan`. Stop, lower the rate, and check that the inputs are standardised. More epochs never repair this.

### Practice examples

**Practice 1.** Find the lowest point of L = w₁² + 3w₂² from (2, 1). Print the first step and the end.

```python
g2 = lambda w: np.array([2 * w[0], 6 * w[1]])
p = descend(g2, np.array([2.0, 1.0]), lr=0.1, steps=30)
print("first step:", np.round(p[1], 3), " after 30:", np.round(p[-1], 4))
```

Output:

```text
first step: [1.6 0.4]  after 30: [0.0025 0.    ]
```

**Practice 2.** How many steps are needed to come within 0.01 of the answer 3?

```python
for lr in (0.01, 0.1, 0.3, 0.9):
    p = descend(grad, 0.0, lr=lr, steps=500)
    print("lr", lr, " steps:", int(np.argmax(np.abs(p - 3) < 0.01)))
```

Output:

```text
lr 0.01  steps: 283
lr 0.1  steps: 26
lr 0.3  steps: 7
lr 0.9  steps: 26
```

**Practice 3.** One curve, two starts. Where do they end?

```python
g3 = lambda w: 0.4 * w ** 3 - 2 * w + 0.5
curve = lambda w: 0.1 * w ** 4 - w ** 2 + 0.5 * w + 4
for start in (-0.5, 1.0):
    end = descend(g3, start, lr=0.1, steps=100)[-1]
    print("start", start, " end", round(end, 2), " value", round(curve(end), 2))
```

Output:

```text
start -0.5  end -2.35  value 0.35
start 1.0  end 2.1  value 2.58
```

**Practice 4.** How exact is the slope from a mini-batch? Measure it with 2,000 random batches of each size, at w = 0 and b = 0.

```python
rng = np.random.default_rng(0)
slopes = 2 * (0 - y) * x
print("true slope:", round(slopes.mean(), 1))
for size in (1, 16, 256):
    means = rng.choice(slopes, size=(2000, size)).mean(axis=1)
    print(f"batch {size:3}: average {means.mean():6.1f}   typical error {means.std():6.1f}")
```

Output:

```text
true slope: -90.3
batch   1: average  -99.7   typical error  407.8
batch  16: average  -91.1   typical error   97.8
batch 256: average  -90.4   typical error   25.2
```

All the averages lie near the true slope, and the remaining gaps come from chance. With 16 times as many examples, the typical error is about 4 times smaller, as the square-root rule says.

## Common mistakes

:::warning Blaming the model too early
A bad result often comes from a poor learning rate. Try rates that are 10 times larger and smaller before you change the network.
:::

:::warning Updating one weight and then using it for the next slope
Work out the whole gradient first. Then change all the weights together.
:::

:::warning Comparing batch sizes by epochs only
An epoch with small batches has many more updates. Say how many epochs **and** how many updates you used.
:::

:::warning Forgetting to standardise new data
New patients must be treated with the **training** mean and spread, not with their own.
:::

:::warning Thinking that a flat curve means the best result
The rate may be too small, or the weights may be near a saddle point. Try a larger rate or another start.
:::

## Key points

:::key The rule
New weights = old weights − learning rate × gradient.
:::

:::key The learning rate
Too small is slow, and too large explodes. Try values that are 10 times apart, and look at the loss curve.
:::

:::key Mini-batches
A small random sample gives a noisy but fair estimate of the gradient, and allows many updates. Shuffle the data.
:::

:::key The square-root rule
A batch that is 100 times as large gives an estimate that is only 10 times as exact.
:::

:::key Prepare the inputs
Standardised inputs make the valley rounder, so that one learning rate suits all directions.
:::

## Exam practice

**Short questions**

1. *Write the update rule of gradient descent, and explain each symbol.* (3 marks)

   **Model answer:** w ← w − η∇L(w). Here w stands for the weights, η for the learning rate, a positive number chosen before training, and ∇L(w) for the gradient of the loss at the current weights. The minus sign is needed because the gradient points uphill.

2. *L(w) = w², w = 4 and η = 0.25. Find w after two steps.* (3 marks)

   **Model answer:** The slope is 2w. First step: 4 − 0.25 × 8 = 2. Second step: 2 − 0.25 × 4 = 1.

3. *A dataset has 10,000 examples and the batch size is 32. How many updates are there in 5 epochs?* (2 marks)

   **Model answer:** 10,000 / 32 = 312.5, so there are 313 batches in an epoch, and 5 × 313 = 1,565 updates.

4. *Why should data be shuffled before mini-batches are formed?* (2 marks)

   **Model answer:** If similar examples stand together, a batch does not represent the whole dataset. Its gradient is then wrong in a one-sided way, and pulls the weights in a wrong direction.

**Long questions**

5. *Compare full-batch, mini-batch and stochastic gradient descent. Discuss the work for one update, the noise, the hardware and the end of training.* (8 marks)

   **Model answer:** Full-batch descent uses all the examples for each update. The gradient is exact and the path smooth, but every update is expensive, so there are few of them. Stochastic descent uses one example. Each update is cheap and there are very many, but the gradient is noisy, and the hardware is badly used because it could handle many examples at once. Mini-batches lie in between: the estimate is right on average, its error falls with the square root of the batch size, and the hardware works on the whole group together. At the end of training, a full batch with a suitable rate settles at a minimum. The other two keep jumping around it while the learning rate is fixed. Lowering the rate or using larger batches makes the jumps smaller. In practice mini-batches are the usual choice.

6. *A student trains a model with age (0 to 100) and a share (0 to 1) as inputs. With a rate of 0.01 the loss becomes nan, and with 0.00001 it hardly falls. Explain both, and give a cure.* (8 marks)

   **Model answer:** The slope for a weight is multiplied by its input. Ages are large, so the loss is very steep in the direction of the age weight. The share is small, so the loss is nearly flat in its direction. With 0.01, the step in the steep direction jumps over the valley and lands higher up. This repeats, and the numbers grow until they can no longer be stored, which gives inf and then nan. With 0.00001, the steep direction is stable, but in the flat direction almost nothing moves. One learning rate cannot fit both. The cure is to standardise: subtract the mean of each input and divide by its standard deviation, using the training data. Both inputs then have a similar spread, the valley is rounder, and a middling rate such as 0.1 can work for both weights. The student should then try several rates and compare the loss curves.

## Sources

- [S201] *Dive into Deep Learning*, section 2.1, "Linear Regression"
- [S206] Rajpurkar and others, CheXNet, 2017
- [S207] He and others, predicting clicks on ads, 2014
- [S208] The diabetes dataset, as shipped with scikit-learn
- [S210] Goodfellow, Bengio and Courville, *Deep Learning*, 2016, chapter 4
- [S212] *Dive into Deep Learning*, section 9.1, "Gradient Descent"
- [S213] *Dive into Deep Learning*, section 9.2, "Stochastic and Minibatch Gradient Descent"
- [S214] Goodfellow, Bengio and Courville, *Deep Learning*, 2016, chapter 8
- [S215] Dauphin and others, saddle points, 2014
- [S216] Masters and Luschi, small batch training, 2018
- [S217] Lemaréchal, "Cauchy and the Gradient Method", 2012
- [S218] scikit-learn 1.9.1, documentation of `SGDRegressor`

Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
