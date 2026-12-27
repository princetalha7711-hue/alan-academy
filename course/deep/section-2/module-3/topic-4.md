# Topic 4: Optimisers

## What you will learn

By the end of this topic you can:

- explain why plain gradient descent is slow in a long, narrow valley
- work out one step of momentum, RMSProp, Adam and AdamW by hand
- say what each setting of a PyTorch optimiser does, and what happens when you change it
- explain the difference between Adam with an L2 penalty and AdamW
- choose an optimiser and a first learning rate, and compare optimisers fairly

**What you need first:** gradient descent and mini-batches (Module 2, Topic 3), and the PyTorch training loop (Topic 3 of this module).

## The idea in plain words

After the backward pass, every weight has a gradient. The gradient says which way the loss rises. An **optimiser** is the part of the program that reads the gradients and decides how far to move each weight.

Plain gradient descent uses a very simple rule: step = learning rate × gradient. It has no memory, and it uses the same learning rate for every weight. Both facts cause trouble. The optimisers in this topic repair them, one at a time.

**An everyday comparison.** A heavy ball rolls down a long valley. It builds up speed along the valley, because the slope there always points the same way. The bumps to the left and right push it one way and then the other, so they nearly cancel. This is **momentum**.

Now think of a group of walkers with very different legs. A good guide does not order everybody to "take steps in proportion to the slope". The guide looks at how large each walker's steps have usually been and adjusts the order for each one. This is the idea of **RMSProp**. **Adam** uses both ideas together.

**Where the comparison stops being true.** A real ball obeys physics and stops because of friction. In training, we choose the "friction" ourselves, with a number called β. Also, a ball rolls in a landscape that stays still. In mini-batch training the landscape changes a little at every step, because every batch gives a slightly different loss.

## Formal definition

:::definition Optimiser
An **optimiser** is a rule that turns the gradients of the loss into changes of the parameters. It may also store numbers from earlier steps. These stored numbers are called its **state**.
:::

:::definition Momentum
**Momentum** is a method that moves the parameters along a running sum of past gradients, called the **velocity**, in which older gradients count less and less.
:::

:::definition Exponential moving average
An **exponential moving average** of a series is updated by new average = β × old average + (1 − β) × new value, with β between 0 and 1. The nearer β is to 1, the longer the average remembers.
:::

:::definition Adaptive optimiser
An **adaptive optimiser** gives every parameter its own step size, worked out from the past gradients of that parameter.
:::

:::definition Weight decay
**Weight decay** pulls every weight a little towards 0 at each step, by an amount in proportion to the weight.
:::

The rules below follow *Dive into Deep Learning* [S351] [S352] [S353] and the documentation of PyTorch [S358] [S359] [S360].

## How it works

In every formula, *w* is one weight, *g* is its gradient in the current batch, and η ("eta") is the learning rate. The small *t* counts the steps.

### Momentum

Imagine a loss with a shape like a long, narrow valley: steep from side to side, almost flat along the bottom. The steep direction forces you to use a small learning rate, or the steps will jump out of the valley. But then you creep along the flat direction.

Momentum keeps a velocity *v*. Each step, the old velocity shrinks a little and the new gradient is added.

:::formula Momentum, as PyTorch computes it
**vₜ = β·vₜ₋₁ + gₜ**

**wₜ = wₜ₋₁ − η·vₜ**

- *v*: the velocity, one number for each weight, starting at 0
- β: the momentum setting, from 0 up to but not including 1; often 0.9
- *g*: the gradient of this batch
- η: the learning rate
:::

With β = 0 the old velocity disappears, and we have plain gradient descent again.

**By hand.** Let β = 0.9 and let the gradient be 2 at every step.

| Step | 0.9 × old velocity | + gradient | New velocity |
|---|---|---|---|
| 1 | 0 | 2 | 2 |
| 2 | 1.8 | 2 | 3.8 |
| 3 | 3.42 | 2 | 5.42 |

The velocity keeps growing, but not for ever. It comes nearer and nearer to 2 ÷ (1 − 0.9) = **20**, which is ten times the gradient. Now let the gradient change its sign at every step: 2, −2, 2. The velocities are 2, then 1.8 − 2 = −0.2, then −0.18 + 2 = 1.82. The velocity no longer grows.

So steps that agree add up, and steps that disagree cancel. This is exactly what a long valley needs.

![Two maps of the same long valley, seen from above. Without momentum, twelve steps zigzag from side to side and end 3.23 from the lowest point. With momentum 0.6, twelve steps curve along the valley and end 0.25 from the lowest point.](images/topic-4-valley.svg)

*What to notice: both runs use the same learning rate, 0.09. The run with momentum covers far more ground along the valley.*

:::key How long momentum remembers
A setting of β remembers roughly the last **1 ÷ (1 − β)** steps [S351]. For 0.9 that is about **10** steps, and for 0.99 about **100**. With steady gradients, the steps also become about 1 ÷ (1 − β) times as long. So if you raise β, you usually need a lower learning rate.
:::

### RMSProp and Adam

Momentum still uses one learning rate for all weights. But gradients can differ greatly in size. One weight may have gradients near 100 and another near 0.01. No single learning rate suits both.

**RMSProp** was proposed by Tieleman and Hinton in a lecture in 2012 [S352]. It keeps an exponential moving average of the **squared** gradient of each weight. The square root of this average tells how large the gradients of that weight usually are. The step is divided by it.

:::formula RMSProp, as PyTorch computes it
**sₜ = α·sₜ₋₁ + (1 − α)·gₜ²**

**wₜ = wₜ₋₁ − η · gₜ / (√sₜ + ε)**

- *s*: the moving average of the squared gradient, starting at 0
- α: how much of the old average to keep; the PyTorch default is 0.99
- ε ("epsilon"): a tiny number, by default 0.00000001, that prevents a division by 0
:::

After the division, a weight with large gradients and a weight with small gradients take steps of similar size.

**Adam** was published by Kingma and Ba in 2015 [S354]. It keeps two moving averages for each weight: one of the gradient, as momentum does, and one of the squared gradient, as RMSProp does.

:::formula Adam
**mₜ = β₁·mₜ₋₁ + (1 − β₁)·gₜ**

**sₜ = β₂·sₜ₋₁ + (1 − β₂)·gₜ²**

**m̂ₜ = mₜ / (1 − β₁ᵗ)**  and  **ŝₜ = sₜ / (1 − β₂ᵗ)**

**wₜ = wₜ₋₁ − η · m̂ₜ / (√ŝₜ + ε)**

- *m*: the moving average of the gradient, starting at 0
- *s*: the moving average of the squared gradient, starting at 0. Many books write *v*; we use *s* so that it is not mixed up with the velocity
- β₁, β₂: how much of each old average to keep; the defaults are 0.9 and 0.999
- β₁ᵗ: β₁ multiplied by itself *t* times
- m̂, ŝ: the two averages after bias correction
:::

**Why the correction?** Both averages start at 0, so in the first steps they are far too small. After one step, *m* is only 0.1 × *g*. Dividing by 1 − 0.9 = 0.1 repairs this. This is called **bias correction**. As *t* grows, β₁ᵗ goes to 0 and the correction fades away.

**The first step by hand.** Two weights have gradients 100 and 0.01, and η = 0.001.

| | Weight A | Weight B |
|---|---|---|
| gradient *g* | 100 | 0.01 |
| *m* = 0.1 × *g* | 10 | 0.001 |
| m̂ = *m* ÷ 0.1 | 100 | 0.01 |
| *s* = 0.001 × *g*² | 10 | 0.0000001 |
| ŝ = *s* ÷ 0.001 | 10,000 | 0.0001 |
| √ŝ | 100 | 0.01 |
| step = 0.001 × m̂ ÷ √ŝ | **0.001** | **0.001** |

The gradients differ by a factor of 10,000, but both weights move by the same amount: the learning rate. In plain gradient descent the first weight would move 0.1 and the second only 0.00001.

:::key What the learning rate means in Adam
In Adam, the learning rate is roughly the **largest usual step of each weight**, whatever the size of its gradient. This is why the same first value, 0.001, is a sensible start in many tasks.
:::

The next picture shows what β does to a moving average. The gradients here are made up. Their true direction changes at step 30.

![A line graph of 60 made-up noisy gradients that lie around plus 1 for 30 steps and then around minus 1. The average with beta 0.5 follows every jump. The average with beta 0.9 is smooth and crosses zero about six steps after the change. The average with beta 0.98 is the smoothest and is still near zero at the end.](images/topic-4-memory.svg)

*What to notice: a large β gives a smooth line, but it notices the change late. A small β notices at once, but it also follows the noise.*

### AdamW

Large weights often go together with a network that fits the training data too closely. Module 4 explains this. A common remedy is weight decay: at each step, pull all weights a little towards 0.

There are two ways to program it:

1. **L2 penalty:** add λ × *w* to the gradient, then let the optimiser work as usual. This is what `weight_decay` does in `SGD`, `RMSprop` and `Adam` [S358] [S359] [S360].
2. **Decoupled weight decay:** leave the gradient alone, and shrink the weight directly.

For plain gradient descent the two ways can be made equal by choosing λ suitably. For Adam they are different, as Loshchilov and Hutter showed [S355]. The reason is the division by √ŝ. It also divides the penalty, so weights with large gradients are pulled less than the others.

**AdamW** is Adam with the second way.

:::formula AdamW
**wₜ = wₜ₋₁ − η·λ·wₜ₋₁ − η · m̂ₜ / (√ŝₜ + ε)**

- λ ("lambda"): the strength of the weight decay; the default in PyTorch is 0.01
- η·λ·w: the pull towards 0. It is not divided by √ŝ
- all other symbols: as in Adam
:::

**By hand.** Take *w* = 2, η = 0.01, and suppose the loss gives no gradient at all, so *g* = 0.

- **AdamW with λ = 0.1:** the pull is 0.01 × 0.1 × 2 = 0.002. The new weight is 1.998.
- **Adam with L2, λ = 0.1:** the gradient becomes 0.1 × 2 = 0.2. Adam divides it by its own size, so the step is the full 0.01. The new weight is 1.99.
- **Adam with L2, λ = 0.001:** the gradient becomes 0.002. Adam again divides it by its own size. The step is again 0.01.

In the last two lines λ changed by a factor of 100, and the first step did not change at all. In AdamW, λ does what its name promises.

### Choosing an optimiser

No optimiser wins everywhere. A comparison of 15 optimisers in more than **50,000** runs found that results depend strongly on the task, that no single method was clearly best, and that Adam remained a strong candidate [S357]. Another study found that adaptive methods did worse on new data than SGD on the models it tested, often clearly, even when their training results were better [S356].

| Situation | Sensible first choice | Why |
|---|---|---|
| New task, little time to tune | AdamW, learning rate 0.001 | Works over a wide range of rates |
| Transformer models for text | Adam or AdamW | The original Transformer was trained with Adam [S362] |
| Convolutional networks for pictures | SGD with momentum 0.9, or AdamW | The ResNet networks were trained with SGD and momentum 0.9 [S361] |
| Very little memory | SGD without momentum | It stores nothing between steps |

Convolutional networks, such as ResNet, are designs for pictures, and Transformers are designs for text. You will build them in Modules 5 and 7.

The last row is about cost. Adam stores two extra numbers for every weight, and momentum stores one.

![A line graph of validation accuracy against the learning rate from 0.0001 to 1 for four optimisers on handwritten digits. Adam is best near 0.01 with 97 percent. RMSprop is best near 0.003 with 94 percent. SGD with momentum is best between 0.03 and 0.1 with 95 percent. Plain SGD is best near 0.1 with 90 percent. All fall at a rate of 1.](images/topic-4-rates.svg)

*What to notice: at a rate of 0.001 plain SGD looks useless, and at 0.3 it looks better than Adam. A comparison at one single rate proves nothing.*

Each mark in this graph is the average of three runs of 10 epochs with different random starts. The data are the digit pictures from Module 1 [S9].

:::key A fair comparison
Give every optimiser its own search for a good learning rate, with the same number of tries, the same epochs and the same data. Then repeat with several seeds.
:::

## Examples

:::example 1. Simple: one step of momentum
A weight is 5, the learning rate is 0.1, β is 0.9, the old velocity is 4 and the gradient is 1. The new velocity is 0.9 × 4 + 1 = 4.6. The new weight is 5 − 0.1 × 4.6 = 4.54. Plain gradient descent would give 5 − 0.1 × 1 = 4.9.
:::

:::example 2. In between: the size of the state
A network has 1,000,000 weights, stored as `float32` with 4 bytes each, so 4 MB. Momentum needs another 4 MB. Adam needs another 8 MB, because it stores two numbers for each weight. The gradients need 4 MB in every case.
:::

:::example 3. Realistic: a rare word
In a language task, the weights that belong to a rare word receive a gradient in only a few batches. With plain SGD they hardly move during training. Adam divides by the usual size of their gradients, which is small, so they still take useful steps when the word does appear.
:::

## Real-world use

:::realworld Research: pictures
The ResNet networks for picture recognition, published in 2015, were trained with SGD, momentum **0.9**, weight decay 0.0001 and batches of 256 pictures [S361].
:::

:::realworld Tech: language models
The Transformer, the design behind today's large language models, was first trained with Adam. Its authors used β₁ = 0.9 and changed β₂ to **0.98**, so that the average of the squared gradients forgets faster than with the default 0.999 [S362].
:::

:::realworld Medicine: few examples, few tries
Imagine a hospital team with 800 labelled scans and little computing time. They start with AdamW at 0.001 and try three or four rates on the validation set. The time they save goes into better data.
:::

## Code

The code ran with PyTorch 2.16 on a normal processor.

### Momentum in five lines, and in PyTorch

```python
import torch
from torch import nn

w, v = 5.0, 0.0
for step in range(3):
    g = 2.0
    v = 0.9 * v + g
    w = w - 0.1 * v
    print("by hand ", step + 1, "velocity", round(v, 3), "weight", round(w, 3))

p = torch.tensor([5.0], requires_grad=True)
opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
for step in range(3):
    p.grad = torch.tensor([2.0])
    opt.step()
    print("PyTorch ", step + 1, "weight", round(p.item(), 3))
```

Output:

```text
by hand  1 velocity 2.0 weight 4.8
by hand  2 velocity 3.8 weight 4.42
by hand  3 velocity 5.42 weight 3.878
PyTorch  1 weight 4.8
PyTorch  2 weight 4.42
PyTorch  3 weight 3.878
```

Line by line:

- `v = 0.9 * v + g` shrinks the old velocity and adds the gradient.
- `torch.optim.SGD([p], ...)` receives a list of the tensors that it may change. For a network you write `net.parameters()`.
- `p.grad = ...` puts a gradient in by hand, so that we can follow the numbers. In real training `loss.backward()` does this.
- `opt.step()` changes the weights. The velocity is kept inside the optimiser.

The two versions agree. The velocities are those of our table: 2, 3.8 and 5.42.

**The main settings of `torch.optim.SGD`** [S358]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `params` | The tensors to change | It must be given | Weights that are not in the list never move |
| `lr` | Learning rate | 0.001 | Larger: longer steps, and danger of jumping out |
| `momentum` | β, how much velocity to keep | 0 | 0 is plain gradient descent; 0.9 is common |
| `weight_decay` | λ of the L2 penalty | 0 | Larger: stronger pull towards 0 |
| `nesterov` | A variant that looks one step ahead | `False` | Needs momentum above 0 |

:::warning Momentum is off by default
`torch.optim.SGD(net.parameters(), lr=0.01)` has no momentum. You must ask for it.
:::

### What the momentum setting changes

We go back to the long valley and count the steps until the loss stays below 0.001.

```python
def steps_needed(momentum, lr=0.09, limit=400):
    w = torch.tensor([-10.0, 1.5], requires_grad=True)
    opt = torch.optim.SGD([w], lr=lr, momentum=momentum)
    last_above = 0
    for step in range(1, limit + 1):
        loss = 0.5 * (w[0] ** 2 + 20 * w[1] ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if loss.item() > 0.001:
            last_above = step
    return last_above

for m in (0.0, 0.3, 0.6, 0.8, 0.9, 0.95):
    print("momentum", m, "steps", steps_needed(m))
```

Output:

```text
momentum 0.0 steps 58
momentum 0.3 steps 38
momentum 0.6 steps 21
momentum 0.8 steps 47
momentum 0.9 steps 106
momentum 0.95 steps 219
```

A moderate momentum needs the fewest steps here. With 0.9 and 0.95 the ball is so heavy that it rolls past the lowest point again and again. More momentum is not always better: the best value depends on the task and on the learning rate.

### RMSProp and Adam on two very different gradients

```python
def first_step(make):
    p = torch.tensor([0.0, 0.0], requires_grad=True)
    opt = make([p])
    p.grad = torch.tensor([100.0, 0.01])
    opt.step()
    return [f"{x:.5f}" for x in p.tolist()]

O = torch.optim
print("SGD     ", first_step(lambda p: O.SGD(p, lr=0.001)))
print("RMSprop ", first_step(lambda p: O.RMSprop(p, lr=0.001)))
print("Adam    ", first_step(lambda p: O.Adam(p, lr=0.001)))
```

Output:

```text
SGD      ['-0.10000', '-0.00001']
RMSprop  ['-0.01000', '-0.01000']
Adam     ['-0.00100', '-0.00100']
```

- `make` is a small function that builds the optimiser. `lambda p: ...` is a short way to write such a function.
- SGD moves the first weight 10,000 times as far as the second.
- RMSprop and Adam move both weights equally far. The RMSprop step is ten times as long as the learning rate, because RMSprop has no bias correction: its average starts at 0 and is too small at first.

**The main settings of `torch.optim.RMSprop`** [S359]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `lr` | Learning rate | 0.01 | As above |
| `alpha` | How much of the old average to keep | 0.99 | Lower: forgets faster, step sizes change more quickly |
| `eps` | Small number in the division | 0.00000001 | Larger: the smallest gradients are enlarged less |
| `momentum` | Momentum on top of the scaled steps | 0 | As in SGD |

**The main settings of `torch.optim.Adam` and `torch.optim.AdamW`** [S360]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `lr` | Learning rate | 0.001 | About the largest usual step of a weight |
| `betas` | β₁ and β₂ | (0.9, 0.999) | Lower β₁: less smoothing. Lower β₂: step sizes adapt faster |
| `eps` | Small number in the division | 0.00000001 | Larger: Adam behaves more like SGD with momentum |
| `weight_decay` | λ | 0 in Adam, **0.01** in AdamW | In Adam an L2 penalty, in AdamW a direct pull towards 0 |

### Adam written out, and checked

```python
g_list = [100.0, -20.0, 60.0, 5.0]
w = m = s = 0.0
for t, g in enumerate(g_list, start=1):
    m = 0.9 * m + 0.1 * g
    s = 0.999 * s + 0.001 * g ** 2
    m_hat = m / (1 - 0.9 ** t)
    s_hat = s / (1 - 0.999 ** t)
    w = w - 0.001 * m_hat / (s_hat ** 0.5 + 1e-8)

p = torch.zeros(1, dtype=torch.float64, requires_grad=True)
opt = torch.optim.Adam([p], lr=0.001)
for g in g_list:
    p.grad = torch.tensor([g], dtype=torch.float64)
    opt.step()
print("by hand:", round(w, 9), " PyTorch:", round(p.item(), 9))
```

Output:

```text
by hand: -0.002744025  PyTorch: -0.002744025
```

`enumerate(..., start=1)` counts the steps from 1, which the bias correction needs. Our short loop and PyTorch give the same weight.

### AdamW against Adam with a penalty

```python
def one_pull(cls, decay):
    p = torch.tensor([2.0], requires_grad=True)
    opt = cls([p], lr=0.01, weight_decay=decay)
    p.grad = torch.zeros(1)
    opt.step()
    return round(p.item(), 5)

for decay in (0.001, 0.1, 1.0):
    print("decay", decay, " Adam:", one_pull(O.Adam, decay), " AdamW:", one_pull(O.AdamW, decay))
```

Output:

```text
decay 0.001  Adam: 1.99  AdamW: 1.99998
decay 0.1  Adam: 1.99  AdamW: 1.998
decay 1.0  Adam: 1.99  AdamW: 1.98
```

The loss gives no gradient here, so we see only the pull towards 0. In AdamW the pull grows with λ. In Adam the first step is the same for all three values, as we found by hand.

### Four optimisers on real digits

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
Xtr, Xva, ytr, yva = train_test_split(X / 16, y, test_size=0.25, random_state=0, stratify=y)
Xtr, Xva = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xva, dtype=torch.float32)
ytr, yva = torch.tensor(ytr), torch.tensor(yva)
loss_fn = nn.CrossEntropyLoss()

def train(make, epochs=10, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = make(net.parameters())
    for epoch in range(epochs):
        for b in torch.randperm(len(Xtr)).split(64):
            loss = loss_fn(net(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return (net(Xva).argmax(1) == yva).float().mean().item()

rows = {
    "SGD": lambda p, lr: O.SGD(p, lr=lr),
    "SGD + momentum": lambda p, lr: O.SGD(p, lr=lr, momentum=0.9),
    "RMSprop": lambda p, lr: O.RMSprop(p, lr=lr),
    "AdamW": lambda p, lr: O.AdamW(p, lr=lr),
}
for name, make in rows.items():
    scores = [train(lambda p: make(p, lr)) for lr in (0.001, 0.01, 0.1)]
    print(f"{name:15}", "  ".join(f"{s:.1%}" for s in scores))
```

Output:

```text
SGD             10.0%  54.4%  87.1%
SGD + momentum  52.4%  91.1%  95.3%
RMSprop         92.0%  94.0%  73.3%
AdamW           92.2%  96.7%  91.3%
```

- `train_test_split(..., stratify=y)` puts one quarter of the pictures aside for validation and keeps the share of each digit equal in both parts.
- `torch.randperm(n)` gives the numbers 0 to n − 1 in random order, and `.split(64)` cuts them into batches of 64.
- The seed is the same in every run, so all optimisers start from the same weights and see the same batches.

The columns are the learning rates 0.001, 0.01 and 0.1. Read down one column, then along one row. The order of the optimisers changes from column to column. Read along the rows to find the best rate for each.

### Saving the optimiser

The velocity and the averages belong to the training. If you stop and want to continue later, save them too.

```python
p = nn.Linear(3, 2)
opt = O.Adam(p.parameters(), lr=0.001)
p(torch.ones(1, 3)).sum().backward()
opt.step()
state = opt.state_dict()
print("parts:", list(state))
print("stored for the first weight tensor:", list(state["state"][0]))
print("shape of one average:", tuple(state["state"][0]["exp_avg"].shape))
```

Output:

```text
parts: ['state', 'param_groups']
stored for the first weight tensor: ['step', 'exp_avg', 'exp_avg_sq']
shape of one average: (2, 3)
```

`exp_avg` is *m* and `exp_avg_sq` is *s*. Each has the shape of the weight tensor. Save `opt.state_dict()` next to `net.state_dict()`, and load both.

### Common errors and how to fix them

```python
net = nn.Linear(2, 1)
O.Adam(net, lr=0.001)  # error
```

Output:

```text
TypeError: 'Linear' object is not iterable
```

The optimiser wants the parameters, not the network. Write `net.parameters()`.

```python
O.SGD(net.parameters(), lr=0.1, nesterov=True)  # error
```

Output:

```text
ValueError: Nesterov momentum requires a momentum and zero dampening
```

The Nesterov variant needs momentum. Add `momentum=0.9`.

```python
O.AdamW(net.parameters(), lr=0.001, betas=0.9)  # error
```

Output:

```text
TypeError: 'float' object is not subscriptable
```

`betas` must be a pair, for example `betas=(0.9, 0.999)`.

A mistake that gives **no** error message: building the optimiser, and afterwards replacing a layer. The optimiser still holds the old layer.

```python
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
opt = O.SGD(net.parameters(), lr=0.1)
net[1] = nn.Linear(2, 1)          # new layer, unknown to opt
before = net[1].weight.detach().clone()
net(torch.ones(1, 2)).sum().backward()
opt.step()
print("new layer changed:", not torch.equal(before, net[1].weight))
```

Output:

```text
new layer changed: False
```

Build the optimiser after the network is complete.

### Practice examples

**Practice 1.** Which value does the velocity approach when the gradient is always 3 and β = 0.8?

```python
v = 0.0
for _ in range(100):
    v = 0.8 * v + 3
print(round(v, 4), round(3 / (1 - 0.8), 4))
```

Output:

```text
15.0 15.0
```

**Practice 2.** How do larger values of `eps` change Adam's first step for a tiny gradient?

```python
for eps in (1e-8, 1e-3, 1e-1):
    p = torch.zeros(1, requires_grad=True)
    opt = O.Adam([p], lr=0.001, eps=eps)
    p.grad = torch.tensor([0.001])
    opt.step()
    print("eps", eps, "step", f"{-p.item():.6f}")
```

Output:

```text
eps 1e-08 step 0.001000
eps 0.001 step 0.000500
eps 0.1 step 0.000010
```

With a large `eps`, the division no longer enlarges small gradients.

**Practice 3.** Use a different learning rate for each layer. A list of dictionaries makes **parameter groups**.

```python
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
opt = O.AdamW([{"params": net[0].parameters(), "lr": 0.0001},
               {"params": net[2].parameters()}], lr=0.001)
print([g["lr"] for g in opt.param_groups])
```

Output:

```text
[0.0001, 0.001]
```

The second group has no rate of its own, so it uses the general one.

**Practice 4.** Does the result of the digits test depend on the seed?

```python
scores = [train(lambda p: O.AdamW(p, lr=0.01), seed=s) for s in range(5)]
print([f"{s:.1%}" for s in scores], "spread:", f"{max(scores) - min(scores):.1%}")
```

Output:

```text
['96.7%', '97.3%', '97.1%', '96.4%', '97.1%'] spread: 0.9%
```

If two optimisers differ by less than this spread, you cannot say which one is better.

## Common mistakes

:::warning Using the same learning rate for every optimiser
A rate of 0.3 worked with SGD on our digits and failed with Adam. When you change the optimiser, search for the rate again.
:::

:::warning Believing that Adam needs no tuning
Adam accepts a wider range of rates, but the rate still matters. In our graph Adam falls from 97% at 0.01 to 41% at 0.3.
:::

:::warning Copying a weight decay from Adam to AdamW
The same number means two different things in the two methods. Choose it again.
:::

:::warning Forgetting the state when you continue training
If you load only the weights, momentum and the averages start again from 0. Save `opt.state_dict()` too.
:::

## Key points

:::key Momentum
Velocity = β × old velocity + gradient. Directions that agree add up, and directions that change sign cancel.
:::

:::key RMSProp
Divides each gradient by its usual size, so that every weight takes steps of a similar length.
:::

:::key Adam
Momentum and RMSProp together, with a correction for the start at 0. The first step of each weight is about as long as the learning rate.
:::

:::key AdamW
Adam with weight decay applied directly to the weights, and not mixed into the gradient.
:::

:::key Choosing
Start with AdamW at 0.001, or SGD with momentum 0.9. Search for the learning rate of each one. No optimiser is best everywhere.
:::

## Exam practice

**Short questions**

1. *Write the two equations of momentum and explain β.* (3 marks)

   **Model answer:** vₜ = β·vₜ₋₁ + gₜ and wₜ = wₜ₋₁ − η·vₜ. β says how much of the old velocity is kept. With β = 0 the method is plain gradient descent. With β = 0.9 it remembers about the last 10 steps.

2. *A weight is 1, the velocity is 2, the gradient is −1, β = 0.5 and η = 0.1. Work out the new velocity and the new weight.* (2 marks)

   **Model answer:** New velocity: 0.5 × 2 + (−1) = 0. New weight: 1 − 0.1 × 0 = 1. The weight does not move, because the old velocity and the new gradient cancel.

3. *Why does Adam need bias correction?* (3 marks)

   **Model answer:** Both moving averages start at 0. In the first steps they are therefore much smaller than the true averages. Dividing by 1 − β₁ᵗ and 1 − β₂ᵗ makes up for this. The correction fades away as the number of steps grows.

4. *What is the difference between weight decay in `Adam` and in `AdamW` in PyTorch?* (3 marks)

   **Model answer:** `Adam` adds λ·w to the gradient. The penalty then goes through the averages and is divided by √ŝ, so its strength depends on the size of the gradients. `AdamW` leaves the gradient alone and subtracts η·λ·w directly from the weight.

**Long questions**

5. *Two weights have gradients 4 and 0.04 in the first step, and η = 0.01. Work out the first step of plain gradient descent and of Adam (ignore ε). Explain what the result shows.* (8 marks)

   **Model answer:** Plain gradient descent: 0.01 × 4 = 0.04 and 0.01 × 0.04 = 0.0004. The first weight moves 100 times as far. Adam: m = 0.1·g, and after correction m̂ = g, so 4 and 0.04. s = 0.001·g², and after correction ŝ = g², so √ŝ is 4 and 0.04. The steps are 0.01 × 4 ÷ 4 = 0.01 and 0.01 × 0.04 ÷ 0.04 = 0.01. Both weights move equally far. This shows that Adam removes the influence of the gradient's size and keeps its direction. The learning rate itself sets the length of the step. This helps when the gradients of different weights differ greatly.

6. *A colleague trains a network with SGD and with Adam, both at a learning rate of 0.001, once each. Adam wins, and the colleague concludes that Adam is the better optimiser. Criticise this and describe a better test.* (8 marks)

   **Model answer:** The rate 0.001 is a usual value for Adam but often very small for SGD, so SGD may simply have been too slow. Its rate should be searched separately. One run each is also not enough, because the random start and the order of the batches change the result. A better test gives each optimiser the same number of learning rates to try, on the same training data and for the same number of epochs. The best rate for each is chosen on the validation set. Then each is repeated with several seeds, and the averages and the spread are reported. The test set is used only once, at the end. Even then the conclusion holds only for this task, because large comparisons found no optimiser that is best everywhere.

## Sources

- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S351] *Dive into Deep Learning*, section on momentum
- [S352] *Dive into Deep Learning*, section on RMSProp
- [S353] *Dive into Deep Learning*, section on Adam
- [S354] Kingma and Ba, Adam, 2015 (abstract)
- [S355] Loshchilov and Hutter, decoupled weight decay, 2019 (abstract)
- [S356] Wilson and others, adaptive gradient methods, 2017 (abstract)
- [S357] Schmidt, Schneider and Hennig, comparison of optimisers, 2020 (abstract)
- [S358] PyTorch 2.16, documentation of `torch.optim.SGD`
- [S359] PyTorch 2.16, documentation of `torch.optim.RMSprop`
- [S360] PyTorch 2.16, documentation of `torch.optim.Adam` and `torch.optim.AdamW`
- [S361] He and others, ResNet, 2015
- [S362] Vaswani and others, the Transformer, 2017

Links and notes are in `sources.md`. The PyTorch texts were read in the installed package. The graphs are made by `images/topic-4-graphs.py`.
