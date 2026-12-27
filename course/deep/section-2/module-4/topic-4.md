# Topic 4: Normalisation layers

## What you will learn

By the end of this topic you can:

- explain why the numbers inside a network drift, and how a normalisation layer brings them back
- work out batch normalisation and layer normalisation by hand
- say what the layer does while training and what it does when the network is used
- use `nn.BatchNorm1d` and `nn.LayerNorm`, and choose between them
- recognise the most common mistakes, such as a forgotten `eval()`

**What you need first:** Module 3 (PyTorch, normalising inputs, training and evaluation mode) and Topic 3 of this module (starting weights).

## The idea in plain words

In Module 3 you normalised the **inputs**: every feature was moved to an average of 0 and a similar spread. That helps the first layer. But the second layer does not read the inputs. It reads whatever the first layer produces, and those numbers change after every training step.

Topic 3 showed one remedy: start with weights of the right size. But that only fixes the start. After a hundred steps, the weights are different and the numbers may have drifted again.

A **normalisation layer** repeats the cleaning step inside the network, during the whole of training. It takes the numbers that a layer has produced, moves their average to 0 and their spread to 1, and passes them on.

**An everyday comparison.** Think of a relay of singers, each copying the volume of the one before. If each sings slightly louder, the last one shouts. If each sings slightly more quietly, the last one cannot be heard. Now put a sound engineer between every two singers, who sets the volume back to normal each time. The song is the same, and nobody shouts.

**Where the comparison stops being true.** A sound engineer changes only the volume. A normalisation layer also moves the average to 0, and afterwards it lets the network choose a new average and spread if that works better.

The two main kinds differ in one question only: **the average of which numbers?** Batch normalisation compares an example with the other examples in its batch. Layer normalisation looks at one example alone.

## Formal definition

:::definition Normalisation layer
A **normalisation layer** subtracts a mean from its inputs, divides by a standard deviation, and then applies a learned scale and a learned shift. The mean and the standard deviation are computed from the inputs themselves.
:::

:::definition Batch normalisation
**Batch normalisation** computes one mean and one variance **for each feature**, over all the examples in the mini-batch. When the trained network is used, it replaces them with running averages collected during training.
:::

:::definition Layer normalisation
**Layer normalisation** computes one mean and one variance **for each example**, over all the features of that example. It does the same in training and in use.
:::

:::formula A normalisation layer
**x̂ = (x − μ) / √(σ² + ε)**

**y = γ · x̂ + β**

- x: one number that enters the layer
- μ, σ²: the mean and the variance of the group of numbers to which x belongs
- ε: a tiny number, usually 0.00001, that prevents division by zero
- x̂: the normalised number
- γ, β: the learned scale and shift, one pair for each feature. They start at 1 and 0
- y: the number that leaves the layer
:::

Batch normalisation was introduced by Ioffe and Szegedy in 2015 [S451], and layer normalisation by Ba, Kiros and Hinton in 2016 [S452]. The formula has the same form in both [S453][S457]. Only the group behind μ and σ² is different.

## How it works

### Batch normalisation

**Step 1: take one feature.** Picture the batch as a table with one row for each example and one column for each feature. Batch normalisation works down the columns.

**Step 2: find its mean and variance.** Suppose a batch of four examples has the values 2, 4, 6 and 8 in one column.

- Mean: (2 + 4 + 6 + 8) / 4 = **5**
- Variance: ((−3)² + (−1)² + 1² + 3²) / 4 = 20 / 4 = **5**
- Standard deviation: √5 ≈ **2.236**

**Step 3: normalise.** Subtract 5 and divide by 2.236. The column becomes −1.342, −0.447, 0.447 and 1.342. (ε is so small that it does not show here.)

**Step 4: scale and shift.** Multiply by γ and add β. At the start γ = 1 and β = 0, so nothing changes. During training, the network adjusts both by gradient descent, like any other weight.

Why undo the work with γ and β? Because an average of 0 and a spread of 1 are a good start but not always the best choice. If γ is set to √(σ² + ε) and β to μ, the layer gives back exactly what came in. So the layer does not take away anything that the network could do before [S453].

**In use, there may be no batch.** A trained network often receives one example at a time, and the answer for one patient must not depend on who else is in the queue. So during training the layer also keeps a **running mean** and a **running variance** for each feature. Each step moves them a little towards the values of the current batch. In evaluation mode the layer uses these stored numbers, and the batch no longer matters [S451][S453].

:::formula The running mean in PyTorch
**new running mean = (1 − m) · old running mean + m · batch mean**

- m: the setting called `momentum`, 0.1 unless you change it [S456]
- the running variance is updated in the same way, with one difference: for it, PyTorch divides the squares by the number of examples minus 1, and not by the number of examples [S456]
:::

This `momentum` has nothing to do with the momentum of an optimiser. Some other libraries give the name to 1 − m instead, so check before you copy a value [S453].

| | Training mode | Evaluation mode |
|---|---|---|
| Mean and variance come from | the current batch | the running averages |
| Running averages | are updated | stay fixed |
| Result for one example | depends on the rest of the batch | does not depend on it |

**Where to put it.** The original paper places the layer between the weighted sum and the activation: linear, batch normalisation, ReLU [S451]. The bias of the linear layer is then useless, because the mean is subtracted straight after it. β does its job instead. So write `nn.Linear(..., bias=False)`.

**Why does it help?** The inventors wrote that it reduces the drift of the numbers that each layer receives, which they called internal covariate shift [S451]. A later study argued that this drift has little to do with the success, and that the layer makes the loss surface smoother, so that each gradient step can be trusted more [S454]. The question is still debated [S453]. What is not in doubt is the practical effect: larger learning rates work, and the starting weights matter less.

### Layer normalisation

Layer normalisation uses the same formula but works **along the row**. It needs only one example.

![Two copies of the same table with four examples and three features. On the left, for batch normalisation, each column has its own colour, because each feature gets one mean. On the right, for layer normalisation, each row has its own colour, because each example gets one mean.](images/topic-4-axes.svg)

*What to notice: the numbers are the same in both tables. Only the groups that share a mean have changed, from columns to rows.*

Take one example with three features: 1, 3 and 8.

- Mean: 12 / 3 = **4**
- Variance: ((−3)² + (−1)² + 4²) / 3 = 26 / 3 ≈ **8.667**
- Standard deviation: ≈ **2.944**
- Normalised: −1.019, −0.340 and 1.359

Three things follow from "one example at a time":

- The batch size does not matter. A batch of 1 works.
- There are no running averages to keep.
- Training mode and evaluation mode do the same calculation [S457].

There is a price. Layer normalisation mixes the features of one example, so it removes information about the overall level of that example. If every feature of a customer is twice as large as those of another customer, the two become the same after layer normalisation.

### Choosing between them

:::key A first choice
Pictures and large batches: start with **batch normalisation**. Text and other sequences, very small batches, or one example at a time: start with **layer normalisation**.
:::

| Question | Batch normalisation | Layer normalisation |
|---|---|---|
| Mean taken over | the batch, for each feature | the features, for each example |
| Needs a reasonably large batch | yes | no |
| Different in training and in use | yes | no |
| Keeps running averages | yes | no |
| Often found in | networks for pictures | networks for text (Module 7) |

How bad can small batches be? *Dive into Deep Learning* reports results on a large picture dataset. With 32 pictures on each graphics card, the error of batch normalisation was **23.6%**. With 2 pictures it rose to **34.7%** [S453]. The reason is simple: a mean of two numbers is a poor estimate of the mean of all.

With a batch of **two**, something stranger happens. Take the values 3 and 10. The mean is 6.5, and the normalised values are −1 and 1. Take 3 and 1,000: again −1 and 1. Whatever the numbers were, only "smaller" and "larger" are left.

For pictures with tiny batches there is a third way, **group normalisation**. It divides the features of one example into groups and normalises each group. With 2 pictures on each card, its paper reports an error that is **10.6** percentage points lower than that of batch normalisation: 24.1% against 34.7% [S455][S453].

The next graph shows our own small experiment on the handwritten digits.

![Line graph of validation accuracy against batch size, from 2 to 64. Batch normalisation reaches 14 percent with a batch of 2, 74 percent with 4 and about 94 percent from 8 upwards. Layer normalisation reaches 50 percent with a batch of 2, 75 percent with 4 and just over 80 percent after that.](images/topic-4-batch-size.svg)

*What to notice: with 2 examples in a batch, batch normalisation is hardly better than guessing. From 8 examples on, it is the better of the two here. The crosses are the single runs, and those of layer normalisation lie far apart.*

One small dataset does not decide which layer is better in general. It does show the weakness of batch normalisation clearly.

## Examples

:::example 1. Simple, by hand: two features on very different scales
Four customers have ages 20, 30, 40, 50 and incomes 20,000, 30,000, 40,000, 50,000 (made-up numbers). Batch normalisation treats each column alone. Ages: mean 35, variance (225 + 25 + 25 + 225) / 4 = 125, standard deviation 11.18. They become −1.342, −0.447, 0.447 and 1.342. The incomes have a mean of 35,000 and a standard deviation of 11,180, so they become **the same four numbers**. The different scales have disappeared.
:::

:::example 2. In between: the same table with layer normalisation
Now take the first customer alone: age 20 and income 20,000. The mean is 10,010, and the two values become −1 and 1. The second customer also becomes −1 and 1, and so do the others. All the customers look the same. Layer normalisation on raw table columns with different units is a poor idea. It belongs **inside** the network, where the features come from the same layer.
:::

:::example 3. In between: following the running mean
The running mean starts at 0 and `momentum` is 0.1. Every batch has the mean 5. After one step the running mean is 0.9 × 0 + 0.1 × 5 = **0.5**. After two steps it is 0.9 × 0.5 + 0.1 × 5 = **0.95**. After 10 steps it is about 3.26, and after 50 steps about 4.97. So a network that has seen only a few batches has poor running averages, and may do badly in evaluation mode although training looked fine.
:::

:::example 4. Realistic: a hospital model that changes its mind
A team tests a network with batches of 64 mixed patients and is happy. In the clinic, someone forgets `eval()` and sends the patients of one ward together. The layer now normalises each patient against the neighbours, who all have the same illness, and the answers are wrong. No error message appears. You will repeat this mistake on purpose in the code below.
:::

## Real-world use

:::realworld Tech: fewer training steps
On a picture network of its time, the inventors of batch normalisation reached the same accuracy with **14 times fewer** training steps [S451].
:::

:::realworld Medicine: large pictures, small batches
Finding or outlining objects needs pictures with many pixels, and often only one or two fit into the memory of a graphics card [S453]. Medical scans are a typical case. With so few examples in a batch, layer or group normalisation is the safer choice.
:::

:::realworld Finance: one payment at a time
A fraud model must judge each payment within moments, alone. A network with batch normalisation must therefore run in evaluation mode, so that the stored averages are used. Otherwise the decision about one customer would depend on the payments that happened to arrive at the same time.
:::

:::realworld Business: messages of different lengths
Customer messages have different lengths, so a batch has gaps at the end of the short ones, and statistics over the batch are awkward. Modern networks for text normalise the features of each piece of text separately, with layer normalisation [S453].
:::

## Code

The code below ran with PyTorch 2.16 on a CPU.

### Batch normalisation from scratch

```python
import torch
from torch import nn

batch = torch.tensor([[2.0, 20.0, 5.0],
                      [4.0, 40.0, 1.0],
                      [6.0, 60.0, 9.0],
                      [8.0, 80.0, 3.0]])

mean = batch.mean(dim=0)
var = batch.var(dim=0, correction=0)
by_hand = (batch - mean) / torch.sqrt(var + 1e-5)
print("means:", mean)
print(by_hand.round(decimals=3))

layer = nn.BatchNorm1d(3)
print("same as PyTorch:", torch.allclose(layer(batch), by_hand, atol=1e-5))
```

Output:

```text
means: tensor([ 5.0000, 50.0000,  4.5000])
tensor([[-1.3420, -1.3420,  0.1690],
        [-0.4470, -0.4470, -1.1830],
        [ 0.4470,  0.4470,  1.5210],
        [ 1.3420,  1.3420, -0.5070]])
same as PyTorch: True
```

Line by line:

- `dim=0` runs down the rows, so there is one mean for each column.
- `correction=0` divides by the number of examples, 4. Without it, PyTorch would divide by 3.
- `nn.BatchNorm1d(3)` makes a layer for 3 features. A new layer is in training mode, so it uses the statistics of the batch.
- The first two columns come out equal, although one was ten times larger.

**The settings of `nn.BatchNorm1d`** [S456]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `num_features` | How many features come in | It must be given | It must equal the output size of the layer before |
| `eps` | The ε in the formula | `1e-5` | A larger value is safer for tiny variances, but normalises less exactly |
| `momentum` | How far the running averages move at each step | `0.1` | Larger: they follow the newest batches more quickly, but jump about more. `None`: a plain average of all batches |
| `affine` | Learn γ and β or not | `True` | `False`: always a mean of 0 and a variance of 1 |
| `track_running_stats` | Keep running averages or not | `True` | `False`: the batch is used in evaluation mode too |
| `bias` | Learn β or not | `True` | `False`: only γ is learned |

For pictures there is `nn.BatchNorm2d`, which you will need in Module 5.

### Looking inside: the learned and the stored numbers

```python
layer = nn.BatchNorm1d(3)
print("learned:", [name for name, _ in layer.named_parameters()])
print("stored: ", [name for name, _ in layer.named_buffers()])
layer(batch)
print("running mean after 1 batch:", layer.running_mean)
for _ in range(49):
    layer(batch)
print("running mean after 50 batches:", layer.running_mean)
```

Output:

```text
learned: ['weight', 'bias']
stored:  ['running_mean', 'running_var', 'num_batches_tracked']
running mean after 1 batch: tensor([0.5000, 5.0000, 0.4500])
running mean after 50 batches: tensor([ 4.9742, 49.7423,  4.4768])
```

- PyTorch calls γ `weight` and β `bias`. The optimiser changes them.
- A **buffer** is a tensor that belongs to the layer and is saved with it, but that the optimiser does not touch.
- After one batch, the running mean is only a tenth of the way from 0 to the true mean. After 50 batches it is close.

### What the setting momentum changes

```python
torch.manual_seed(0)
batches = 5 + 2 * torch.randn(30, 16, 1)
for momentum in (0.01, 0.1, 0.9):
    layer = nn.BatchNorm1d(1, momentum=momentum)
    history = []
    for b in batches:
        layer(b)
        history.append(layer.running_mean.item())
    print(momentum, "after 5, 10, 20, 30 batches:", [f"{history[i]:.2f}" for i in (4, 9, 19, 29)])
```

Output:

```text
0.01 after 5, 10, 20, 30 batches: ['0.25', '0.48', '0.91', '1.35']
0.1 after 5, 10, 20, 30 batches: ['2.13', '3.27', '4.35', '5.08']
0.9 after 5, 10, 20, 30 batches: ['5.20', '4.91', '4.43', '4.54']
```

The true mean is 5. With 0.01 the running mean is still far away after 30 batches. With 0.9 it is there at once, but it follows every accidental change from batch to batch. The default of 0.1 lies between the two.

### Layer normalisation

```python
example = torch.tensor([[1.0, 3.0, 8.0]])
layer = nn.LayerNorm(3)
print(layer(example).detach().round(decimals=3))
print(layer(torch.cat([example, 100 * example])).detach().round(decimals=3))
```

Output:

```text
tensor([[-1.0190, -0.3400,  1.3590]])
tensor([[-1.0190, -0.3400,  1.3590],
        [-1.0190, -0.3400,  1.3590]])
```

The first line matches the numbers that we found by hand. In the second, the example and a copy that is 100 times larger give the same result, because each row is normalised alone.

**The settings of `nn.LayerNorm`** [S457]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `normalized_shape` | The size of the last axis, or of the last few axes | It must be given | These axes share one mean |
| `eps` | The ε in the formula | `1e-5` | As above |
| `elementwise_affine` | Learn γ and β or not | `True` | `False`: no learned scale and shift |
| `bias` | Learn β or not | `True` | `False`: only γ is learned |

There is no `momentum`, because nothing is stored.

### Does it help? An experiment on real digits

We build a network with six hidden layers in four versions: without normalisation and with PyTorch's usual starting weights, without normalisation but with He starting weights (Topic 3), with batch normalisation, and with layer normalisation.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

def make_net(norm=None, he=False, depth=6, width=32):
    layers, size = [], 64
    for _ in range(depth):
        linear = nn.Linear(size, width, bias=norm is None)
        if he:
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
        layers.append(linear)
        if norm is not None:
            layers.append(norm(width))
        layers.append(nn.ReLU())
        size = width
    return nn.Sequential(*layers, nn.Linear(size, 10))

def train(net, lr, batch_size=64, epochs=10):
    optimiser = torch.optim.SGD(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    net.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(X_train)).split(batch_size):
            if len(idx) < 2:
                continue
            optimiser.zero_grad()
            loss_fn(net(X_train[idx]), y_train[idx]).backward()
            optimiser.step()
    return net

def accuracy(net):
    net.eval()
    with torch.no_grad():
        return (net(X_val).argmax(dim=1) == y_val).float().mean().item()

print(make_net(nn.BatchNorm1d, depth=1))
```

Output:

```text
Sequential(
  (0): Linear(in_features=64, out_features=32, bias=False)
  (1): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (2): ReLU()
  (3): Linear(in_features=32, out_features=10, bias=True)
)
```

`make_net` puts the normalisation layer between the linear layer and ReLU, and leaves out the bias when there is one. `if len(idx) < 2` skips a last batch with a single example, which batch normalisation cannot use.

```python
versions = {"plain": (None, False), "plain, He": (None, True),
            "batch norm": (nn.BatchNorm1d, False), "layer norm": (nn.LayerNorm, False)}

print("mean validation accuracy of 3 runs")
for lr in (0.02, 0.1, 0.5):
    for name, (norm, he) in versions.items():
        results = []
        for seed in range(3):
            torch.manual_seed(seed)
            results.append(accuracy(train(make_net(norm, he), lr)))
        print(f"lr {lr:<5} {name:<11} {sum(results) / 3:.1%}")
```

Output:

```text
mean validation accuracy of 3 runs
lr 0.02  plain       10.1%
lr 0.02  plain, He   51.2%
lr 0.02  batch norm  92.7%
lr 0.02  layer norm  88.5%
lr 0.1   plain       10.1%
lr 0.1   plain, He   79.1%
lr 0.1   batch norm  96.5%
lr 0.1   layer norm  86.5%
lr 0.5   plain       11.5%
lr 0.5   plain, He   21.9%
lr 0.5   batch norm  93.6%
lr 0.5   layer norm  19.9%
```

The plain network does not learn at all in ten epochs: 10% is what guessing gives. He starting weights help a great deal, as Topic 3 promised. Batch normalisation does best at all three learning rates, and it is the only version that still works at 0.5.

The graph shows more learning rates.

![Line graph of validation accuracy against learning rate from 0.005 to 1. The network without normalisation stays near 10 percent. With He starting weights it climbs from 19 to 83 percent at 0.2 and then falls to 10. Layer normalisation is between 78 and 90 percent up to 0.1 and then falls. Batch normalisation is above 89 percent everywhere from 0.02 to 1.](images/topic-4-learning-rate.svg)

*What to notice: the blue line is flat over a wide range. With batch normalisation, the choice of learning rate is less dangerous. Layer normalisation starts well too, but fails at large rates here.*

These numbers are for one small dataset and short training. Do not conclude that layer normalisation is worse in general.

### Forgetting eval()

```python
torch.manual_seed(0)
net = train(make_net(nn.BatchNorm1d), lr=0.1)
print(f"evaluation mode, all together: {accuracy(net):.1%}")

order = y_val.argsort()
groups = order.split(54)

def grouped_accuracy(net):
    with torch.no_grad():
        right = sum((net(X_val[g]).argmax(dim=1) == y_val[g]).sum().item() for g in groups)
    return right / len(y_val)

print(f"evaluation mode, digit by digit: {grouped_accuracy(net):.1%}")
net.train()
print(f"training mode, digit by digit: {grouped_accuracy(net):.1%}")
```

Output:

```text
evaluation mode, all together: 97.2%
evaluation mode, digit by digit: 97.2%
training mode, digit by digit: 12.4%
```

`argsort` puts all the zeros first, then all the ones, and so on. Each group of 54 pictures then holds almost only one digit. In evaluation mode the grouping makes no difference. In training mode, the accuracy falls to about that of guessing. The weights are the same. Every zero is normalised against other zeros, and what makes a zero special is subtracted as "average".

### Common errors and how to fix them

```python
layer = nn.BatchNorm1d(3)
layer(torch.ones(1, 3))  # error
```

Output:

```text
ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 3])
```

One example has no spread. Either the network should be in evaluation mode, or the last batch of an epoch has one example. In the second case use `DataLoader(..., drop_last=True)`.

```python
nn.BatchNorm1d(64)(torch.randn(8, 32))  # error
```

Output:

```text
RuntimeError: running_mean should contain 32 elements not 64
```

The number in the brackets must be the number of features that arrive, here 32.

`nn.LayerNorm` fails in a similar way if you give it the batch size. It needs the size of the last axis.

### Practice examples

**Practice 1.** Show that γ and β can undo the normalisation.

```python
layer = nn.BatchNorm1d(3)
with torch.no_grad():
    layer.weight.copy_(torch.sqrt(batch.var(dim=0, correction=0) + 1e-5))
    layer.bias.copy_(batch.mean(dim=0))
print(layer(batch).detach())
```

Output:

```text
tensor([[ 2.0000, 20.0000,  5.0000],
        [ 4.0000, 40.0000,  1.0000],
        [ 6.0000, 60.0000,  9.0000],
        [ 8.0000, 80.0000,  3.0000]])
```

**Practice 2.** What is left of the numbers when a batch has only two examples?

```python
layer = nn.BatchNorm1d(1)
for pair in ([3.0, 10.0], [3.0, 1000.0], [-50.0, -49.0]):
    print(pair, "->", layer(torch.tensor(pair).reshape(2, 1)).detach().flatten().round(decimals=3))
```

Output:

```text
[3.0, 10.0] -> tensor([-1.,  1.])
[3.0, 1000.0] -> tensor([-1.,  1.])
[-50.0, -49.0] -> tensor([-1.,  1.])
```

**Practice 3.** Is the answer for one example influenced by its neighbours?

```python
torch.manual_seed(0)
me = torch.randn(1, 4)
friends_a, friends_b = torch.randn(7, 4), torch.randn(7, 4) + 3
for layer in (nn.BatchNorm1d(4), nn.LayerNorm(4)):
    first = layer(torch.cat([me, friends_a]))[0]
    second = layer(torch.cat([me, friends_b]))[0]
    print(type(layer).__name__, "same answer:", torch.allclose(first, second))
```

Output:

```text
BatchNorm1d same answer: False
LayerNorm same answer: True
```

**Practice 4.** Does depth matter? Compare 2, 6 and 12 hidden layers at a learning rate of 0.1.

```python
for depth in (2, 6, 12):
    row = []
    for name, (norm, he) in versions.items():
        torch.manual_seed(0)
        row.append(f"{name} {accuracy(train(make_net(norm, he, depth=depth), 0.1)):.0%}")
    print(depth, "layers:", " | ".join(row))
```

Output:

```text
2 layers: plain 84% | plain, He 90% | batch norm 97% | layer norm 97%
6 layers: plain 10% | plain, He 56% | batch norm 97% | layer norm 81%
12 layers: plain 10% | plain, He 52% | batch norm 91% | layer norm 29%
```

With two hidden layers, every version learns. The deeper the network, the more the versions differ, and with twelve layers only batch normalisation still does well here. This is one run for each case, so small differences mean nothing.

## Common mistakes

:::warning Forgetting `eval()`
In training mode, a batch normalisation layer uses the current batch and changes its running averages, even inside `torch.no_grad()`. Call `net.eval()` before validation and `net.train()` before you go on training.
:::

:::warning Using batch normalisation with tiny batches
With 2 or 4 examples the mean is mostly chance. Use layer or group normalisation, or a larger batch.
:::

:::warning Mixing up the two axes
Batch normalisation: one mean for each feature, down the column. Layer normalisation: one mean for each example, along the row.
:::

:::warning Saving only the parameters
The running averages are buffers, not parameters. Save `net.state_dict()`, which holds both, and not a list made from `net.parameters()`.
:::

## Key points

:::key One formula, two groups
Subtract a mean, divide by a standard deviation, then scale by γ and shift by β. Batch normalisation takes the mean over the batch. Layer normalisation takes it over the features of one example.
:::

:::key Two modes
Batch normalisation uses the batch in training and stored running averages in use. Layer normalisation always does the same.
:::

:::key What you gain
Deep networks train more easily, and a wider range of learning rates works.
:::

:::key What to watch
Batch normalisation needs batches that are large enough and mixed, and a correct switch between `train()` and `eval()`.
:::

## Exam practice

**Short questions**

1. *One feature has the values 1, 3, 5 and 7 in a batch. Normalise the value 7 with batch normalisation (γ = 1, β = 0, ignore ε).* (3 marks)

   **Model answer:** The mean is 4. The variance is (9 + 1 + 1 + 9) / 4 = 5, and the standard deviation is 2.236. The result is (7 − 4) / 2.236 = 1.342.

2. *Why does batch normalisation have the parameters γ and β?* (2 marks)

   **Model answer:** A mean of 0 and a variance of 1 are not always best for the next step. With γ and β the network can learn another scale and mean, and could even undo the normalisation.

3. *Why can the linear layer before batch normalisation do without a bias?* (2 marks)

   **Model answer:** The bias adds the same number to every example, so it is removed again when the batch mean is subtracted. The shift β takes over its task.

4. *A running mean is 2, the batch mean is 6 and `momentum` is 0.1. What is the new running mean?* (2 marks)

   **Model answer:** 0.9 × 2 + 0.1 × 6 = 2.4.

**Long questions**

5. *Explain the difference between batch normalisation in training mode and in evaluation mode. Why is it needed, and what happens if someone forgets to switch?* (8 marks)

   **Model answer:** In training mode the layer uses the mean and variance of the current batch for each feature, and moves its running averages towards them. In evaluation mode it uses the stored running averages and does not change them. This is needed because a network in use may receive one example at a time, for which no useful variance exists, and because the answer for one example should not depend on the others. If the switch to evaluation mode is forgotten, a single example causes an error. A larger batch gives answers that depend on its mix. If all the examples are of one class, the features that mark this class are subtracted as part of the mean, and the accuracy can fall to the level of guessing. The running averages are also changed by the new data. No error message warns about this.

6. *A team trains a network on large scans and can fit only 2 into memory at once. Compare batch and layer normalisation for this case, and recommend one.* (8 marks)

   **Model answer:** Batch normalisation estimates the mean and variance of each feature from the batch. With 2 examples the estimates are very poor. In the extreme case of one value for each example, the normalised values are always −1 and 1, whatever the real distance was. The running averages then also come from unstable values, so training and use do not match. Layer normalisation computes its statistics from the features of a single scan. It does not depend on the batch size and does the same in training and in use. Its cost is that information about the overall level of one example is lost, and with large batches of pictures it may give a higher error. For batches of 2 I recommend layer normalisation, or group normalisation, which was designed for pictures with small batches. The choice should be checked with several runs on a validation set.

## Sources

- [S451] Ioffe and Szegedy, "Batch Normalization", 2015
- [S452] Ba, Kiros and Hinton, "Layer Normalization", 2016
- [S453] *Dive into Deep Learning*, section 7.3, "Normalization Layers"
- [S454] Santurkar and others, "How Does Batch Normalization Help Optimization?", 2018
- [S455] Wu and He, "Group Normalization", 2018
- [S456] PyTorch 2.16, documentation of `torch.nn.BatchNorm1d`
- [S457] PyTorch 2.16, documentation of `torch.nn.LayerNorm`

The digit data are from Alpaydin and Kaynak, 1998 [S9]. Links and notes are in `sources.md`. The graphs are made by `images/topic-4-graphs.py`.
