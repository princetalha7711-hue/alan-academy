# Topic 5: Learning rate schedules

## What you will learn

By the end of this topic you can:

- explain why one fixed learning rate is rarely the best choice for a whole training run
- work out the rate of a step schedule and of a cosine schedule by hand
- add a schedule and a warm-up to a PyTorch training loop, in the right place
- find a good starting rate with a range test
- recognise the usual schedule mistakes, which often give no error message

**What you need first:** the learning rate (Module 2, Topic 3), the training loop (Topic 3 of this module) and optimisers (Topic 4).

## The idea in plain words

The learning rate sets the length of the steps. At the start of training the weights are far from good values, so long steps save time. Near the end the weights are close, and long steps jump over the target again and again.

A **learning rate schedule** changes the rate during training. Most schedules begin with a large rate and end with a small one. Many also have a short, careful start, called **warm-up**.

**An everyday comparison.** Think of parking a car. On the road to the car park you drive fast. In the car park you slow down. For the last metre you roll. And when you first start the engine on an icy morning, you do not press the pedal to the floor.

**Where the comparison stops being true.** A driver sees the parking space. Training does not see the lowest point, so it cannot slow down "when it is near". We choose the plan in advance, or we watch the validation loss and react. Also, the learning rate is a factor and not a speed: the real step also depends on the gradient and on the optimiser.

## Formal definition

:::definition Learning rate schedule
A **learning rate schedule** is a rule that gives the learning rate for every step or epoch of training.
:::

:::definition Step schedule
A **step schedule** keeps the rate constant for a number of epochs and then multiplies it by a fixed factor smaller than 1. The drops may come after equal periods or at epochs that you choose.
:::

:::definition Cosine schedule
A **cosine schedule** lowers the rate from its highest to its lowest value along half a wave of the cosine curve: slowly at first, fastest in the middle, slowly at the end.
:::

:::definition Warm-up
**Warm-up** is a short first phase of training in which the rate rises from a small value to its highest value.
:::

:::definition Learning rate range test
A **learning rate range test** is a short trial run in which the rate is raised after every batch, from very small to very large, while the loss is recorded.
:::

These definitions follow *Dive into Deep Learning* [S363], the PyTorch documentation [S367] and Smith's paper on cyclical rates [S366].

## How it works

### Why the rate should change

Every mini-batch gives a slightly different gradient. So even at the best point the weights are pushed around by noise. How far they are pushed depends on the learning rate. With a constant rate the weights end up moving about in a small cloud around the best point. Halving the rate makes the cloud smaller, but the way there takes about twice as many steps [S363].

A small test shows this. The loss is w² ÷ 2, so the best weight is 0. The gradient is *w* plus made-up random noise. We start at *w* = 6 and average 1,000 runs.

![A line graph of the average distance from the best weight over 300 steps. The constant rate 0.3 falls within ten steps and then stays at about 0.34. The constant rate 0.01 falls slowly and reaches 0.30 at step 300. The cosine schedule falls as fast as 0.3 and then keeps improving to 0.09.](images/topic-5-noise.svg)

*What to notice: the schedule has the fast start of the large rate and a better end than both constant rates.*

:::key The reason in one line
A large rate travels fast but cannot settle. A small rate can settle but travels slowly. A schedule uses each one when it is useful.
:::

With Adam and AdamW the reason is even clearer. Topic 4 showed that their steps are about as long as the learning rate, even when the gradients are small. So these steps do not become shorter by themselves near the target [S363].

### Step and cosine schedules

![Four small graphs of the learning rate over 100 epochs. Constant: flat at 0.1. Step: 0.1 until epoch 50, 0.01 until epoch 75, then 0.001. Cosine: a smooth curve from 0.1 to 0. Warm-up then cosine: a straight climb to 0.1 in ten epochs, then a smooth curve to 0.](images/topic-5-shapes.svg)

*What to notice: the step schedule spends its time at three rates. The cosine schedule passes through all the rates in between.*

:::formula Step schedule with equal periods
**ηₜ = η₀ · γᵏ**, with *k* = the number of whole periods that have passed

- ηₜ: the learning rate in epoch *t*, counted from 0
- η₀: the starting rate
- γ ("gamma"): the factor, often 0.1
- *k*: *t* ÷ *s*, rounded down, where *s* is the length of a period in epochs
:::

**By hand.** Let η₀ = 0.1, γ = 0.1 and *s* = 30. In epoch 65, two whole periods have passed, because 65 ÷ 30 = 2.17. So the rate is 0.1 × 0.1 × 0.1 = **0.001**.

:::formula Cosine schedule
**ηₜ = η_min + ½ · (η_max − η_min) · (1 + cos(π·t / T))**

- η_max: the highest rate, at the start
- η_min: the lowest rate, at the end; often 0
- *t*: how many steps or epochs have passed
- *T*: how many there are in total
- cos: the cosine, which falls from 1 to −1 while π·t / T goes from 0 to π
:::

**By hand.** Let η_max = 0.1, η_min = 0 and *T* = 100.

| *t* | cos(π·t / T) | 1 + cos | Rate |
|---|---|---|---|
| 0 | 1 | 2 | 0.1 |
| 25 | 0.707 | 1.707 | 0.0854 |
| 50 | 0 | 1 | 0.05 |
| 75 | −0.707 | 0.293 | 0.0146 |
| 100 | −1 | 0 | 0 |

The formula comes from a paper by Loshchilov and Hutter, who also jumped back to the highest rate from time to time [S364]. The PyTorch version makes no such jumps [S367].

| | Step schedule | Cosine schedule |
|---|---|---|
| You must choose | When to drop, and by how much | Only the total length and the lowest rate |
| Weak point | Drops at a bad moment waste time | You must know the length of the training in advance |

There is also a schedule that reacts. `ReduceLROnPlateau` watches the validation loss and lowers the rate when the loss has stopped improving for some epochs [S367].

**Does it help?** Here are five runs for each setting on the digit pictures [S9], with a small network, SGD with momentum 0.9 and 10 epochs.

![A dot graph of validation accuracy for four starting rates. At 0.03 constant averages 95.0 and cosine 92.9 percent. At 0.1 constant averages 95.0 and cosine 96.0. At 0.3 constant averages 94.2 and cosine 97.3. At 0.5 constant averages 82.0 with a wide spread, and cosine 97.0.](images/topic-5-results.svg)

*What to notice: cosine wins when the start is high, but it loses at 0.03. The vertical axis starts at 65, so that the single runs can be seen.*

:::key A schedule lets you start higher
The gain comes from a bold start **and** a small end. If the starting rate is already low, lowering it further only makes training slower.
:::

### Warm-up

A large rate is most dangerous at the very start. The weights are random, and the first gradients say little about the right direction. With Adam there is one more reason: the first step moves every weight by about the full learning rate, on the evidence of one single batch [S363].

Warm-up starts with a small rate and raises it in a straight line. A usual length is **1% to 5%** of the training steps [S363].

:::formula Linear warm-up
**ηₜ = η_max · (t + 1) / W**, for *t* = 0, 1, …, *W* − 1

- η_max: the rate to be reached
- *t*: the step, counted from 0
- *W*: the number of warm-up steps
:::

**By hand.** With η_max = 0.1 and *W* = 5 the rates are 0.02, 0.04, 0.06, 0.08 and 0.1.

The next test uses a deeper network with four hidden layers, AdamW and a cosine schedule. The rate 0.1 is far too bold for AdamW here. Each setting ran ten times. Our training is very short, only 220 steps, so we use a longer warm-up than usual.

![A dot graph of validation accuracy. With a peak rate of 0.1, ten runs without warm-up average 28.5 percent, with 10 percent warm-up 86.7 and with 20 percent warm-up 92.0. With a peak rate of 0.03 the averages are 94.9, 96.0 and 95.8.](images/topic-5-warmup.svg)

*What to notice: at 0.1 warm-up saves the training. At 0.03 it changes little, and even without warm-up the average at 0.03 beats all three averages at 0.1.*

:::key What warm-up can and cannot do
Warm-up makes a high rate safer. It does not turn a badly chosen rate into a good one.
:::

### Finding a good starting rate

A well-known textbook says: if you have time to tune only one setting, tune the learning rate [S368]. Smith's **range test** does it in one short run [S366]:

1. Start with a tiny rate.
2. After every batch, multiply the rate by a fixed factor. Smith raised it in a straight line; multiplying covers many sizes in fewer steps.
3. Record the loss of each batch. Stop when it shoots up.
4. Draw the loss against the rate, with a scale on which each mark is ten times the last. (Smith drew the accuracy; the loss works in the same way, only upside down.)
5. Choose a rate where the loss falls fast, clearly to the left of the point where it jumps up.

![A line graph of the batch loss against the learning rate. The loss stays near 2.3 up to a rate of 0.02, falls fast between 0.08 and 0.4, moves about near 0.5 up to a rate of 1, and shoots up above 1.5.](images/topic-5-range.svg)

*What to notice: the green zone from 0.08 to 0.4 contains 0.3, the best starting rate in our cosine test above.*

The lowest point of the curve is **not** the best choice. It lies too near the cliff, and the loss is low there partly because of all the training before it.

:::key Two ways to a starting rate
Do a range test, or simply try 0.001, 0.01 and 0.1 for a few epochs each and then look more closely around the best one. After the test, always start again with a fresh network.
:::

## Examples

:::example 1. Simple: a step schedule on paper
The start is 0.08, the factor is 0.5 and the period is 10 epochs. Epochs 0 to 9 use 0.08, epochs 10 to 19 use 0.04, and epochs 20 to 29 use 0.02.
:::

:::example 2. In between: from epochs to steps
You have 6,400 examples and batches of 64, so 100 steps for each epoch. In 20 epochs there are 2,000 steps. A warm-up of 5% takes 100 steps, which is one epoch. The cosine part then has 1,900 steps.
:::

:::example 3. In between: waiting for a plateau
The validation losses are 0.9, 0.6, 0.5, 0.52, 0.51 and 0.53. The rule is "if there is no improvement in more than 2 epochs, divide the rate by 10". The best value, 0.5, was reached in the third epoch. After three epochs without improvement, the rate falls.
:::

:::example 4. Realistic: the schedule of ResNet
For small pictures, a network with 110 layers began at 0.1. The rate was divided by 10 after 32,000 and after 48,000 steps, and training ended after 64,000. Because 0.1 was a little too large to begin with, the authors first used 0.01 for about 400 steps [S361]. This is a step schedule with a simple warm-up.
:::

## Real-world use

:::realworld Tech: training in one hour
In 2017 a team trained a large picture network in **one hour** on 256 graphics processors, with batches of 8,192 pictures. Such large batches need a high learning rate. A warm-up phase was one of the methods that made this work without a loss of accuracy [S365].
:::

:::realworld Research: the Transformer
The first Transformer raised its rate in a straight line for **4,000** steps and then lowered it in proportion to 1 ÷ √step [S362]. Warm-up followed by a slow fall is still a usual pattern for language models.
:::

:::realworld Business: a fixed budget
Imagine a shop that trains its sales forecast again every Sunday and has rented a computer for two hours. The number of steps is known in advance, so a cosine schedule fits well: it reaches its smallest rate just as the time ends.
:::

:::realworld Medicine: an open end
Imagine a team that trains on scans and does not know how many epochs it will need. A schedule that watches the validation loss, such as `ReduceLROnPlateau`, fits better than one with a fixed length.
:::

## Code

The code ran with PyTorch 2.16. A **scheduler** is an object that holds the optimiser and changes its rate each time you call `scheduler.step()`.

### Reading the rate of three schedules

```python
import math
import warnings
import torch
from torch import nn
from torch.optim import lr_scheduler as S

def rates(build, steps, lr=0.1):
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=lr)
    sch = build(opt)
    out = []
    for _ in range(steps):
        out.append(round(opt.param_groups[0]["lr"], 4))
        opt.step()
        sch.step()
    return out

print("step:  ", rates(lambda o: S.StepLR(o, step_size=3, gamma=0.5), 9))
print("cosine:", rates(lambda o: S.CosineAnnealingLR(o, T_max=8), 9))
print("linear:", rates(lambda o: S.LinearLR(o, start_factor=0.2, total_iters=4), 9))
```

Output:

```text
step:   [0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.025, 0.025, 0.025]
cosine: [0.1, 0.0962, 0.0854, 0.0691, 0.05, 0.0309, 0.0146, 0.0038, 0.0]
linear: [0.02, 0.04, 0.06, 0.08, 0.1, 0.1, 0.1, 0.1, 0.1]
```

- `opt.param_groups[0]["lr"]` is the rate that the optimiser uses now.
- `opt.step()` comes first, then `sch.step()`.
- The lists show the rate of each epoch, if you call `sch.step()` once in each epoch.

**The settings of the main schedulers** [S367]

| Scheduler | Setting | Default | What changes |
|---|---|---|---|
| `StepLR` | `step_size` | must be given | Smaller: the rate falls earlier and more often |
| | `gamma` | 0.1 | Nearer to 1: smaller drops |
| `CosineAnnealingLR` | `T_max` | must be given | The number of calls until the lowest rate |
| | `eta_min` | 0 | The rate at the end |
| `LinearLR` | `start_factor` | 1/3 | The first rate, as a share of `lr` |
| | `total_iters` | 5 | The number of calls until the full rate |
| `ReduceLROnPlateau` | `factor` | 0.1 | The number the rate is multiplied by |
| | `patience` | 10 | How many epochs without improvement are accepted |

### Changing the settings of the step schedule

```python
for step_size, gamma in [(30, 0.1), (10, 0.1), (30, 0.5)]:
    r = rates(lambda o: S.StepLR(o, step_size=step_size, gamma=gamma), 91)
    print(f"step_size={step_size} gamma={gamma}:", [f"{r_:g}" for r_ in (r[0], r[30], r[60])])
```

Output:

```text
step_size=30 gamma=0.1: ['0.1', '0.01', '0.001']
step_size=10 gamma=0.1: ['0.1', '0.0001', '0']
step_size=30 gamma=0.5: ['0.1', '0.05', '0.025']
```

The numbers are the rates in epochs 0, 30 and 60. With a period of 10 the rate has almost vanished by epoch 30. The last 0 is really 0.0000001, rounded to four places. The network would hardly learn after that.

### Warm-up followed by cosine

```python
def warm_cosine(opt, warm, total):
    up = S.LinearLR(opt, start_factor=0.1, total_iters=warm)
    down = S.CosineAnnealingLR(opt, T_max=total - warm)
    return S.SequentialLR(opt, [up, down], milestones=[warm])

print(rates(lambda o: warm_cosine(o, warm=3, total=12), 13))
```

Output:

```text
[0.01, 0.04, 0.07, 0.1, 0.097, 0.0883, 0.075, 0.0587, 0.0413, 0.025, 0.0117, 0.003, 0.0]
```

`SequentialLR` uses the first scheduler until the milestone and the second one after it.

You can also write the whole rule yourself. `LambdaLR` multiplies the starting rate by whatever your function returns.

```python
def factor(t, warm=3, total=12):
    if t < warm:
        return (t + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (t - warm) / (total - warm)))

print(rates(lambda o: S.LambdaLR(o, factor), 13))
```

Output:

```text
[0.0333, 0.0667, 0.1, 0.1, 0.097, 0.0883, 0.075, 0.0587, 0.0413, 0.025, 0.0117, 0.003, 0.0]
```

### The whole training loop, with and without a schedule

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
Xtr, Xva, ytr, yva = train_test_split(X / 16, y, test_size=0.25, random_state=0, stratify=y)
Xtr, Xva = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xva, dtype=torch.float32)
ytr, yva = torch.tensor(ytr), torch.tensor(yva)
loss_fn = nn.CrossEntropyLoss()
STEPS = len(torch.arange(len(Xtr)).split(64))      # batches in one epoch

def train(lr, build=None, epochs=10, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    sch = build(opt, STEPS * epochs) if build else None
    for epoch in range(epochs):
        for b in torch.randperm(len(Xtr)).split(64):
            loss = loss_fn(net(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sch:
                sch.step()                         # once per batch
    with torch.no_grad():
        return (net(Xva).argmax(1) == yva).float().mean().item()

cosine = lambda opt, total: S.CosineAnnealingLR(opt, T_max=total)
print("batches per epoch:", STEPS)
for lr in (0.03, 0.1, 0.3):
    const = [train(lr, seed=s) for s in range(3)]
    cosi = [train(lr, cosine, seed=s) for s in range(3)]
    print(f"start {lr}: constant {sum(const) / 3:.1%}  cosine {sum(cosi) / 3:.1%}")
```

Output:

```text
batches per epoch: 22
start 0.03: constant 95.0%  cosine 93.3%
start 0.1: constant 94.8%  cosine 96.0%
start 0.3: constant 93.5%  cosine 97.4%
```

The scheduler is called once for each batch, so `T_max` must be the number of **batches** in the whole training: 22 × 10 = 220. If you call it once for each epoch, `T_max` must be the number of epochs.

These are three of the five seeds in the graph. The picture is the same: cosine gains at 0.3 and loses at 0.03.

### A range test

```python
def range_test(low=0.001, high=10, steps=120):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.SGD(net.parameters(), lr=low, momentum=0.9)
    grow = (high / low) ** (1 / (steps - 1))
    found = []
    while len(found) < steps:
        for b in torch.randperm(len(Xtr)).split(64)[: steps - len(found)]:
            loss = loss_fn(net(Xtr[b]), ytr[b])
            found.append((opt.param_groups[0]["lr"], loss.item()))
            opt.zero_grad()
            loss.backward()
            opt.step()
            opt.param_groups[0]["lr"] *= grow
    return found

for lr, loss in range_test()[::12]:
    print(f"rate {lr:7.4f}   loss {loss:6.2f}")
```

Output:

```text
rate  0.0010   loss   2.30
rate  0.0025   loss   2.31
rate  0.0064   loss   2.29
rate  0.0162   loss   2.21
rate  0.0411   loss   2.03
rate  0.1039   loss   1.03
rate  0.2631   loss   0.57
rate  0.6661   loss   0.38
rate  1.6861   loss   2.86
rate  4.2683   loss   5.53
```

`grow` is the factor that takes the rate from `low` to `high` in the given number of steps. The loss is flat, then falls, then explodes, as in the picture.

### Reacting to a plateau

```python
opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
sch = S.ReduceLROnPlateau(opt, factor=0.1, patience=2)
for epoch, val_loss in enumerate([0.9, 0.6, 0.5, 0.52, 0.51, 0.53, 0.50]):
    opt.step()
    sch.step(val_loss)
    print("epoch", epoch, "loss", val_loss, "next rate", round(opt.param_groups[0]["lr"], 4))
```

Output:

```text
epoch 0 loss 0.9 next rate 0.1
epoch 1 loss 0.6 next rate 0.1
epoch 2 loss 0.5 next rate 0.1
epoch 3 loss 0.52 next rate 0.1
epoch 4 loss 0.51 next rate 0.1
epoch 5 loss 0.53 next rate 0.01
epoch 6 loss 0.5 next rate 0.01
```

This scheduler needs the watched value in `step(...)`. With `patience=2`, the third epoch in a row without improvement lowers the rate.

### Common errors and how to fix them

```python
opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
S.ReduceLROnPlateau(opt).step()  # error
```

Output:

```text
TypeError: ReduceLROnPlateau.step() missing 1 required positional argument: 'metrics'
```

Give it the validation loss: `sch.step(val_loss)`.

**The wrong order** gives only a warning:

```python
opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
sch = S.StepLR(opt, step_size=1)
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    sch.step()
    opt.step()
print(str(seen[0].message)[:78])
```

Output:

```text
Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1
```

Call `opt.step()` first. Otherwise the first rate of the schedule is skipped.

**A wrong `T_max`** gives no message at all:

```python
print(rates(lambda o: S.CosineAnnealingLR(o, T_max=4), 13))
```

Output:

```text
[0.1, 0.0854, 0.05, 0.0146, 0.0, 0.0146, 0.05, 0.0854, 0.1, 0.0854, 0.05, 0.0146, 0.0]
```

After `T_max` calls the rate climbs again, because the cosine is a wave. This happens when you set `T_max` to the number of epochs but call the scheduler after each batch.

### Practice examples

**Practice 1.** Check the cosine table that we worked out by hand.

```python
for t in (0, 25, 50, 75, 100):
    print(t, round(0.05 * (1 + math.cos(math.pi * t / 100)), 4))
```

Output:

```text
0 0.1
25 0.0854
50 0.05
75 0.0146
100 0.0
```

**Practice 2.** Lower the rate at chosen epochs, as ResNet did. `MultiStepLR` takes a list.

```python
r = rates(lambda o: S.MultiStepLR(o, milestones=[4, 6], gamma=0.1), 8)
print(r)
```

Output:

```text
[0.1, 0.1, 0.1, 0.1, 0.01, 0.01, 0.001, 0.001]
```

**Practice 3.** At which step does the Transformer schedule reach its peak, and how high is it? Use 512 for the size `d`.

```python
def transformer_rate(step, d=512, warm=4000):
    return d ** -0.5 * min(step ** -0.5, step * warm ** -1.5)

best = max(range(1, 20001), key=transformer_rate)
print(best, round(transformer_rate(best), 6), round(transformer_rate(16000), 6))
```

Output:

```text
4000 0.000699 0.000349
```

**Practice 4.** What does the lowest rate `eta_min` change?

```python
for low in (0.0, 0.01, 0.1):
    build = lambda opt, total: S.CosineAnnealingLR(opt, T_max=total, eta_min=low)
    print("eta_min", low, f"{sum(train(0.3, build, seed=s) for s in range(3)) / 3:.1%}")
```

Output:

```text
eta_min 0.0 97.4%
eta_min 0.01 97.2%
eta_min 0.1 96.1%
```

**Practice 5.** Save and load a schedule in the middle of training.

```python
opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
sch = S.CosineAnnealingLR(opt, T_max=10)
for _ in range(5):
    opt.step()
    sch.step()
saved = {"opt": opt.state_dict(), "sch": sch.state_dict()}

opt2 = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
sch2 = S.CosineAnnealingLR(opt2, T_max=10)
opt2.load_state_dict(saved["opt"])
sch2.load_state_dict(saved["sch"])
print(round(opt2.param_groups[0]["lr"], 4), sch2.last_epoch)
```

Output:

```text
0.05 5
```

## Common mistakes

:::warning Mixing up epochs and batches
Decide first whether you call `sch.step()` after each batch or after each epoch. Then count `T_max`, `step_size` and `total_iters` in the same unit.
:::

:::warning Adding a schedule but keeping a low start
If your best constant rate is 0.03, try 0.1 and 0.3 as well when you add a cosine schedule.
:::

:::warning Lowering the rate too early
After a big drop the loss often falls at once, which looks like success. But the network then learns very slowly and may end at a worse point.
:::

:::warning Taking the lowest point of a range test
It is too near the point where training breaks down. Choose a rate clearly to the left of it.
:::

## Key points

:::key Why
Noise keeps a constant large rate from settling. A small rate settles but is slow. A schedule combines the two.
:::

:::key Step and cosine
Step: multiply by a factor after fixed periods. Cosine: a smooth fall from the highest to the lowest rate over a known length.
:::

:::key Warm-up
A short climb at the start. It protects the random weights from steps that are too bold.
:::

:::key The starting rate
Find it with a range test or a few short trials. It matters more than the shape of the schedule.
:::

:::key In code
`opt.step()` first, then `sch.step()`. Print the rates once before you train.
:::

## Exam practice

**Short questions**

1. *Why can a constant learning rate be a problem at the end of training?* (3 marks)

   **Model answer:** Each mini-batch gives a noisy gradient. With a constant rate, the noise keeps moving the weights around the best point by steps of about the same size. They never settle. A smaller rate at the end makes these movements smaller.

2. *A step schedule starts at 0.2, with factor 0.5 and a period of 8 epochs. Which rate is used in epoch 20?* (2 marks)

   **Model answer:** 20 ÷ 8 = 2.5, so two whole periods have passed. The rate is 0.2 × 0.5 × 0.5 = 0.05.

3. *What is warm-up, and why is it useful with Adam?* (3 marks)

   **Model answer:** Warm-up raises the rate from a small value to its highest value in the first steps. The first step of Adam moves each weight by about the full learning rate, based on a single batch. A small rate at the start limits the damage that such early steps can do.

4. *Name one advantage and one disadvantage of a cosine schedule compared with a step schedule.* (2 marks)

   **Model answer:** Advantage: you do not have to choose the moments and sizes of the drops. Disadvantage: you must know the length of the training in advance.

**Long questions**

5. *A cosine schedule has η_max = 0.4, η_min = 0 and T = 60 epochs. Work out the rates for t = 0, 30, 45 and 60. Then describe how the fall differs from a straight line.* (8 marks)

   **Model answer:** t = 0: cos 0 = 1, so 0.2 × 2 = 0.4. t = 30: cos(π/2) = 0, so 0.2 × 1 = 0.2. t = 45: cos(3π/4) = −0.707, so 0.2 × 0.293 = 0.0586. t = 60: cos π = −1, so 0. A straight line would give 0.4, 0.2, 0.1 and 0. Both have the same value in the middle. The cosine curve stays above the line in the first half, because it falls slowly at first. It lies below the line in the second half, so the last part of training has more epochs with very small rates.

6. *Describe a learning rate range test. Explain how you read the result and name two mistakes to avoid.* (8 marks)

   **Model answer:** Take a new network and a very small rate. Train batch by batch, and multiply the rate by a fixed factor after each batch. Record the loss of each batch and stop when it shoots up. Draw the loss against the rate, with a scale on which each mark is ten times the last. At first the loss is flat, because the steps are too small. Then it falls fast. At last it jumps up, because the steps are too large. Choose a rate from the part where the loss falls fast, clearly below the rate where it jumps up. First mistake: choosing the lowest point of the curve, which is too near the unstable part. Second mistake: continuing with the network from the test. Its weights have been spoilt by the large rates, so training must begin again with a new network.

## Sources

- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S361] He and others, ResNet, 2015
- [S362] Vaswani and others, the Transformer, 2017
- [S363] *Dive into Deep Learning*, section on learning rate schedules
- [S364] Loshchilov and Hutter, SGDR, 2016 (abstract)
- [S365] Goyal and others, ImageNet in one hour, 2017 (abstract)
- [S366] Smith, cyclical learning rates, 2015
- [S367] PyTorch 2.16, documentation of `torch.optim.lr_scheduler`
- [S368] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 11

Links and notes are in `sources.md`. The PyTorch texts were read in the installed package. The graphs are made by `images/topic-5-graphs.py`.
