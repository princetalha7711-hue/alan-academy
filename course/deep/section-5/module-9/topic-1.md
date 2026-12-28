# Topic 1: Training faster and larger

## What you will learn

By the end of this topic you can:

- say what limits a training run: arithmetic, memory or communication
- train with 16-bit numbers, and explain why the weights themselves stay in 32 bits
- get the gradient of a large batch from small ones, and find the two mistakes that spoil it
- choose how many segments to checkpoint, from a formula and from a measurement
- calculate the memory for each device, and choose between copying a model and splitting it

**What you need first:** the training loop (Module 3, Topic 3), AdamW (Module 3, Topic 4), normalisation layers (Module 4, Topic 4), and the size of language models (Module 7, Topic 3).

## The idea in plain words

A model is too slow to train, or it does not fit into memory. Before you buy a bigger machine, you can do four things. Store the numbers with fewer digits. Process the batch in portions. Forget some intermediate results and work them out again. Or share the work between several devices.

Each of these is a trade. Fewer digits cost precision. Portions cost time. Forgetting costs arithmetic. Sharing costs messages between the devices. The skill lies in knowing which resource you lack, and paying with one that you have.

**An everyday comparison.** Think of a kitchen that must cook for 500 guests. The cooks can round the quantities, cook in several rounds, wash pots between the steps and not at the end, or open a second kitchen. The second kitchen helps only if carrying food between the two does not take longer than the cooking.

**Where the comparison stops being true.** Two kitchens may make slightly different soups. The devices in one training run must hold exactly the same weights after every step, or the calculation is wrong. That is why they must talk so often.

## Formal definition

:::definition Mixed precision training
In **mixed precision training**, most of the forward and backward pass uses 16-bit numbers. The weights that the optimiser updates, and calculations that are easily spoiled by rounding, use 32-bit numbers.
:::

:::definition Gradient accumulation
**Gradient accumulation** adds the gradients of several small batches, called **micro-batches**, before the optimiser takes one step.
:::

:::definition Activation checkpointing
**Activation checkpointing** keeps only some intermediate results of the forward pass. The others are calculated again during the backward pass, when they are needed.
:::

:::definition Data parallel training
In **data parallel** training every device holds the whole model and works on its own part of the batch. The devices average their gradients before each step, so that all copies stay equal.
:::

:::formula Time for one step on N devices
**T(N) = T₁/N + T_comm(N)**

- *T₁*: the time that one device needs for the whole batch
- *N*: the number of devices
- *T_comm*(*N*): the time for sending gradients that is not hidden behind arithmetic
:::

The **efficiency** is *T₁* / (*N* × *T*(*N*)). An efficiency of 0.9 on 100 devices means that the work of 10 devices is lost.

## How it works

**Measure first.** If a fraction *p* of the time goes into the part that you speed up by a factor *s*, the whole becomes faster by 1 / ((1 − *p*) + *p*/*s*). Suppose loading pictures takes 40% of each step. Then even an infinitely fast network gives only 1 / 0.4 = **2.5** times the speed. Look for such a bottleneck before you change any number format.

### Mixed precision

![Three rows of small boxes for number formats. float32 has 1 sign bit, 8 exponent bits and 23 fraction bits. bfloat16 has 1, 8 and 7, so it keeps the range of float32 with only two to three digits. float16 has 1, 5 and 10, so it has more digits but a normal range of only about 0.00006 to 65,504.](images/topic-1-formats.svg)

*What to notice: both short formats have 16 bits. bfloat16 spends them on range, float16 on precision.*

Halving the bits halves the memory traffic, and new processors multiply 16-bit numbers much faster. Three things can go wrong [S901].

**1. Updates vanish.** Between 1 and 2, float16 can only take steps of 2⁻¹⁰ ≈ 0.001, and bfloat16 only steps of 2⁻⁷ ≈ 0.008. A weight of 1.0 plus an update of 0.001 is still exactly 1.0 in bfloat16. So the optimiser keeps a **master copy** of the weights in float32, where small updates can add up.

![Line graph of the test loss over 1,500 steps for one small network. float32 and bfloat16 autocast with float32 weights lie on top of each other and end at 0.18. With all numbers in bfloat16 the loss falls slowly and ends at 0.82.](images/topic-1-master.svg)

*What to notice: 16-bit arithmetic did no harm here. 16-bit storage of the weights did.*

**2. Gradients become zero.** The smallest number above 0 in float16 is 2⁻²⁴ ≈ 0.00000006. Many gradients are smaller. **Loss scaling** solves this: multiply the loss by a large number *S*, so that all gradients become *S* times larger, and divide by *S* before the update.

:::formula Loss scaling
**g = (1/S) · ∂(S · L)/∂w**

- *L*: the loss, *w*: a weight, *g*: the true gradient
- *S*: the scale, for example 2¹⁶ = 65,536; the division by *S* happens in float32
:::

If *S* is too large, gradients pass 65,504 and become infinite. The usual method adjusts *S* during training: after an overflow, skip the step and halve *S*; after many good steps, double it [S904]. bfloat16 has the range of float32, so it normally needs no scaling and no new settings [S902].

**3. Sums lose small terms.** A softmax, a mean over many entries or a normalisation layer adds many numbers. Large sums are therefore done in float32 [S901]. In PyTorch, **autocast** makes this choice for each operation from a built-in list.

In a study of large networks, ResNet-50 reached **75.92%** in float32 and **76.04%** in mixed precision, with about half the memory [S901]. Training with 8 bits has also been shown: for DeepSeek-V3, the large matrix products used 8-bit floating-point numbers, while embeddings, normalisation, attention, master weights and optimiser states kept higher precision. The makers report a loss within **0.25%** of the bfloat16 version [S911].

### Gradient accumulation and checkpointing

**Accumulation** uses the fact that a gradient of a sum is the sum of the gradients. With *K* equal micro-batches, divide each loss by *K*, call `backward()` for each, and step once. The result equals the large batch, with the memory of a small one. Two conditions are often forgotten:

- The micro-batches must be **weighted by the number of examples or tokens** in them. Dividing by *K* is wrong if one part holds 100 tokens and another 900.
- No layer may mix examples. **Batch normalisation** does so, and its averages then come from the micro-batch.

**Checkpointing** attacks a different part of the memory. The backward pass needs the results of the forward pass, so memory grows with the depth *n*. Cut the network into *k* segments and keep only what enters each segment. In the backward pass, take the segments from the last to the first, and work out the inside of one segment again.

:::formula Memory with checkpointing
**M(k) ≈ a · (n/k + k), smallest at k = √n**

- *a*: memory for the results of one layer
- *n*: number of layers; *k*: number of segments
- *n*/*k*: the inside of the one segment that is open; *k*: the stored inputs of the segments
:::

The minimum follows from the slope: −*n*/*k*² + 1 = 0. The price is one more forward pass [S903]. The backward pass costs about twice as much as the forward pass, so the arithmetic grows from 3 to 4 units, by about **33%**.

![Bar chart of peak memory against the number of checkpointed segments in a network of 36 blocks. Without checkpointing 89 MB, with 2 segments 58, 3 segments 47, 4 segments 42, 6 segments 39, 9 segments 41, 12 segments 45, 18 segments 55, 36 segments 89.](images/topic-1-checkpoint.svg)

*What to notice: the lowest bar is at 6 segments, and 6 is the square root of 36. With 36 segments you pay for the arithmetic and save nothing.*

The original authors trained a network with 1,000 layers in **7 GB** in place of **48 GB**, with about **30%** more time [S903].

### Many devices

**Data parallel.** Each of *N* devices takes *B*/*N* examples. After the backward pass, an operation called **all-reduce** gives every device the average of all gradients. In the usual scheme each device sends and receives about twice the size of the gradient, however many devices there are [S907].

**Is a larger batch useful?** More devices usually mean a larger batch. A larger batch gives a less noisy gradient, but at some point noise is no longer the problem.

![Two graphs from training a small digit network with the best of six learning rates for each batch size. Left: the steps to reach a test loss of 0.25 fall from 478 at batch size 2 to 65 at 64, and then stay near 50. Right: the examples used grow from about 1,000 at batch size 2 to about 51,000 at 1,024.](images/topic-1-batch.svg)

*What to notice: up to about 16, larger batches save steps at little cost. Beyond 128 you pay for more examples and gain almost no time.*

The **gradient noise scale**, a number measured during training, predicts the largest useful batch. It grows as the loss falls, so a batch that is wasteful at the start can be right later [S909].

**The learning rate must follow.** The **linear scaling rule** says: for a batch *k* times larger, use a learning rate *k* times larger, and reach it through a warm-up. With it, ResNet-50 trained in **one hour** on **256** graphics cards with a batch of 8,192 and an error of 23.74%, against 23.60% for a batch of 256. At 16,384 the error rose to 24.79%, and with batches above 65,536 training broke down under this rule [S906]. The rule is an approximation for plain gradient descent, not a law. For AdamW, test the rate again.

**When the model itself does not fit.** With Adam in mixed precision, each parameter needs **16 bytes**: 2 for the weight, 2 for the gradient, and 12 for the 32-bit master copy and Adam's two averages [S907]. Data parallel training repeats all of this on every device. The **ZeRO** method stores each piece only once and gathers it when it is needed. PyTorch calls its version *fully sharded data parallel*, **FSDP** [S908].

![Stacked bars of memory on each of 64 devices for 7.5 billion parameters. A full copy needs 120.0 GB. Splitting the optimiser states gives 31.4 GB, splitting the gradients too gives 16.6 GB, and splitting the weights too gives 1.9 GB.](images/topic-1-zero.svg)

*What to notice: the optimiser needs far more memory than the weights, so it is split first. These bars leave out the activations.*

Stages 1 and 2 send as much as ordinary data parallel training. Stage 3 sends **1.5 times** as much, because the weights must travel too [S907].

| Kind | What is split | Main cost | Use it when |
|---|---|---|---|
| Data parallel | The batch | Gradients at each step | The model fits on one device |
| Sharded (ZeRO, FSDP) | Batch, and storage of the model | Weights and gradients | Model and optimiser do not fit |
| Tensor parallel | Each matrix | Messages inside every layer | Links are very fast |
| Pipeline parallel | Groups of layers | Waiting while the pipe fills | Links are slower |

Very large runs combine them. Llama 3 used tensor, pipeline, data and context parallelism (which splits long sequences) on up to **16,000** graphics cards [S910].

**Machines fail.** In 54 days, that run stopped unexpectedly **419** times, about once every 3 hours, and about 78% of these stops had a confirmed or suspected hardware cause. Six came from **silent data errors**, wrong results without a message. Training still ran for more than 90% of the time [S910]. So saving the state of training is part of the design. How often should you save?

:::formula Best time between two saves
**τ = √(2 · c · M)**

- *τ*: working time between two saves
- *c*: time that one save blocks the training
- *M*: average time between two failures
:::

This comes from minimising the lost share *c*/*τ* + *τ*/(2*M*): the cost of saving, plus on average half an interval that is lost at each failure. It assumes *τ* much smaller than *M*, and it leaves out the time to restart.

**Open problems.** Nobody can predict exactly how much precision a given model needs, and rounding errors can appear only after weeks. The best batch size changes during training. And a run on thousands of devices cannot be repeated bit by bit, because the order of additions changes the rounding.

## Examples

:::example 1. Simple: rounding by hand
Between 1 and 2, bfloat16 has steps of 1/128 = 0.0078. A weight of 1.0 gets 100 updates of 0.001. In float32 it ends at about 1.1. In bfloat16 each result 1.001 is rounded back to 1.0, because 0.001 is less than half a step. After 100 updates, the weight is still 1.0.
:::

:::example 2. By hand: a language model in memory
A model has 3 billion parameters. Adam in mixed precision needs 3 × 16 = **48 GB**, before any activation. A card with 24 GB is too small. On 4 cards with all three ZeRO stages, each holds 48 / 4 = **12 GB**, and 12 GB remain for activations.
:::

:::example 3. In between: does a second machine help?
One device needs 0.40 s for a batch. The gradient has 100 million entries of 4 bytes, so 0.4 GB, and about 0.8 GB travel for each step. Over a link of 10 GB each second this takes 0.08 s. Two devices need 0.20 + 0.08 = 0.28 s: speed-up **1.43**, efficiency **71%**. Over a link of 1 GB each second they need 0.20 + 0.80 = 1.0 s, slower than one device alone.
:::

:::example 4. Realistic: how often to save
Failures come every 186 minutes on average, and a save blocks training for 1 minute. Then *τ* = √(2 × 1 × 186) = **19 minutes**. The lost share is 1/19.3 + 19.3/372 = 0.052 + 0.052 = **10%**. If the save runs in the background and blocks only 5 seconds, *τ* falls to 5.6 minutes and the loss to 3%.
:::

## Real-world use

:::realworld Medicine: large 3D scans
A 3D scan with 256 × 256 × 256 points has 16.8 million values. One layer with 32 channels makes 537 million results, about 2.1 GB in float32. A segmentation network has many such layers. bfloat16 and checkpointing often decide whether a whole scan fits, or must be cut into cubes that lose the surroundings.
:::

:::realworld Tech: one hour in place of days
The one-hour result for ResNet-50 had an efficiency of about **90%** from 8 to 256 graphics cards [S906]. The gain was not lower cost. It was that an engineer could see a result on the same day.
:::

:::realworld Business: what a training run costs
DeepSeek reports **2.788 million** graphics card hours for one training of its V3 model, and works out 5.576 million dollars at 2 dollars an hour. The report says that earlier research and trial runs are not included [S911]. When you compare such figures, always ask what they leave out.
:::

:::realworld Research: batch size as a budget question
A laboratory with a fixed budget should stay near the bend of the curve, where examples are used well. A team with a deadline may go further and pay more for less time [S909].
:::

## Code

The code ran with PyTorch 2.16 on a processor without a graphics card. `autocast` works there too, with bfloat16. Lines marked "not run here" need a graphics card.

### Range, precision and lost updates

```python
import torch
from torch import nn
import torch.nn.functional as F

for t in (torch.float32, torch.bfloat16, torch.float16):
    i = torch.finfo(t)
    w = torch.tensor(1.0, dtype=t)
    for _ in range(100): w = w + torch.tensor(0.001, dtype=t)
    print(f"{str(t):15} largest {i.max:9.3g}  step above 1: {i.eps:.2g}  1 + 100 x 0.001 = {w.item():.4f}")
```

Output:

```text
torch.float32   largest   3.4e+38  step above 1: 1.2e-07  1 + 100 x 0.001 = 1.1000
torch.bfloat16  largest  3.39e+38  step above 1: 0.0078  1 + 100 x 0.001 = 1.0000
torch.float16   largest  6.55e+04  step above 1: 0.00098  1 + 100 x 0.001 = 1.0977
```

`eps` is the distance from 1 to the next number. bfloat16 loses every update. float16 keeps them, with a small error.

### What autocast chooses

```python
torch.manual_seed(0)
layer = nn.Linear(16, 16); x = torch.randn(8, 16); y = torch.randint(0, 16, (8,))
with torch.autocast("cpu", dtype=torch.bfloat16):
    h = layer(x)
    loss = F.cross_entropy(h, y)
loss.backward()
print("weights:", layer.weight.dtype, "| after the layer:", h.dtype)
print("loss:", loss.dtype, "| gradient of the weights:", layer.weight.grad.dtype)
```

Output:

```text
weights: torch.float32 | after the layer: torch.bfloat16
loss: torch.float32 | gradient of the weights: torch.float32
```

The weights and their gradients stay in float32. Only the matrix product used bfloat16.

**The settings of `torch.autocast`** [S904]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `device_type` | "cuda", "cpu" or another device | Must be given | Which list of operations is used |
| `dtype` | The short format | Depends on the device | bfloat16 for range, float16 for older graphics cards |
| `enabled` | On or off | `True` | `False` inside a region protects one sensitive part |
| `cache_enabled` | Reuse converted weights in one pass | On | Saves repeated conversions |

Wrap only the forward pass and the loss, not `backward()`. Do not call `.half()` on the model.

### Four ways to train the same network

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

d = load_digits()
X = torch.tensor(d.data / 16, dtype=torch.float32); Y = torch.tensor(d.target)
Xa, Xt, Ya, Yt = train_test_split(X, Y, test_size=500, random_state=0, stratify=Y)

def train(store=torch.float32, compute=None, opt="sgd", steps=600):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(store)
    o = torch.optim.SGD(m.parameters(), 0.01, momentum=0.9) if opt == "sgd" else torch.optim.AdamW(m.parameters(), 1e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        j = torch.randint(0, len(Ya), (128,), generator=g)
        with torch.autocast("cpu", dtype=compute or torch.bfloat16, enabled=compute is not None):
            loss = F.cross_entropy(m(Xa[j].to(store)).float(), Ya[j])
        o.zero_grad(); loss.backward(); o.step()
    with torch.no_grad(): out = m(Xt.to(store)).float()
    return F.cross_entropy(out, Yt).item(), (out.argmax(1) == Yt).float().mean().item()

for name, a in (("float32", {}), ("autocast bfloat16", dict(compute=torch.bfloat16)),
                ("weights in bfloat16", dict(store=torch.bfloat16)),
                ("weights in float16, AdamW", dict(store=torch.float16, opt="adamw"))):
    l, acc = train(**a); print(f"{name:27} test loss {l:.3f}  accuracy {acc:.3f}")
```

Output:

```text
float32                     test loss 0.184  accuracy 0.950
autocast bfloat16           test loss 0.184  accuracy 0.950
weights in bfloat16         test loss 0.302  accuracy 0.938
weights in float16, AdamW   test loss nan  accuracy 0.100
```

Autocast matches float32. Weights stored in bfloat16 end with a higher loss. The last line fails completely. AdamW divides by √*v* + 10⁻⁸. In float16 both the small squares in *v* and the 10⁻⁸ become 0, and 0/0 is not a number.

### Loss scaling

```python
w = torch.tensor([0.5], dtype=torch.float16, requires_grad=True)
small = torch.tensor([1e-4], dtype=torch.float16)
for S in (1, 64, 2**14):
    w.grad = None
    (((w * small) * small) * S).sum().backward()
    print(f"S = {S:5}: gradient {w.grad.item() / S:.3g}   (true value 1e-08)")

m = nn.Linear(64, 10); o = torch.optim.SGD(m.parameters(), 0.1)
scaler = torch.amp.GradScaler("cpu", init_scale=2.0**24, growth_interval=5)
scales = []
for _ in range(16):
    with torch.autocast("cpu", dtype=torch.float16):
        loss = F.cross_entropy(m(Xa[:256]), Ya[:256])
    o.zero_grad(); scaler.scale(loss).backward(); scaler.step(o); scaler.update()
    scales.append(int(torch.tensor(scaler.get_scale()).log2()))
print("scale as a power of 2:", scales)
```

Output:

```text
S =     1: gradient 0   (true value 1e-08)
S =    64: gradient 1.02e-08   (true value 1e-08)
S = 16384: gradient 1e-08   (true value 1e-08)
scale as a power of 2: [23, 22, 21, 20, 19, 19, 19, 19, 19, 20, 19, 19, 19, 19, 19, 20]
```

In the first part, the true gradient is below the smallest number of float16. Without scaling it becomes 0. With scaling it survives. In the second part, the scale starts far too high. It falls until no gradient overflows, and after 5 good steps in a row it tries again.

**The settings of `torch.amp.GradScaler`** [S904]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `init_scale` | First *S* | 65,536 | Too high: some skipped steps at the start |
| `growth_factor`, `backoff_factor` | How *S* rises and falls | 2.0 and 0.5 | Size of each correction |
| `growth_interval` | Good steps before *S* rises | 2,000 | Small values cause frequent skips |
| `enabled` | On or off | `True` | `False` makes the same code work for bfloat16 |

If you clip gradients, call `scaler.unscale_(optimizer)` first. Otherwise you clip numbers that are *S* times too large.

### Accumulation, right and wrong

```python
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
def grads(parts, weight):
    net.zero_grad()
    for a, b in parts: (F.cross_entropy(net(Xa[a:b]), Ya[a:b]) * weight(b - a)).backward()
    return torch.cat([p.grad.flatten() for p in net.parameters()])

full = grads([(0, 256)], lambda n: 1)
even = [(0, 64), (64, 128), (128, 192), (192, 256)]; uneven = [(0, 200), (200, 256)]
for name, g in (("4 equal parts, divided by 4", grads(even, lambda n: 1 / 4)),
                ("4 equal parts, not divided", grads(even, lambda n: 1)),
                ("2 unequal parts, divided by 2", grads(uneven, lambda n: 1 / 2)),
                ("2 unequal parts, weighted n/256", grads(uneven, lambda n: n / 256))):
    print(f"{name:32} relative error {((g - full).norm() / full.norm()).item():.1e}")
```

Output:

```text
4 equal parts, divided by 4      relative error 2.0e-07
4 equal parts, not divided       relative error 3.0e+00
2 unequal parts, divided by 2    relative error 3.2e-01
2 unequal parts, weighted n/256  relative error 1.4e-07
```

The third line is dangerous. The gradient is wrong by about a third, because the 56 examples of the short part count as much as the 200 of the long one. Yet nothing crashes, and training just becomes a little worse.

### Checkpointing measured

`FlopCounterMode` counts arithmetic. To see the memory, we count the results that autograd stores, with a hook that is called for each one.

```python
from torch.utils.checkpoint import checkpoint
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
blocks = nn.Sequential(*[nn.Sequential(nn.Linear(256, 256), nn.Tanh()) for _ in range(36)])
data = torch.randn(512, 256)

def forward(k):
    h = data.clone().requires_grad_()
    for i in range(0, 36, 36 // k):
        part = blocks[i:i + 36 // k]
        h = part(h) if k == 1 else checkpoint(part, h, use_reentrant=False)
    return h.square().mean()

blocks.zero_grad(); forward(1).backward()
plain = blocks[0][0].weight.grad.clone()
for k in (1, 6, 36):
    blocks.zero_grad()
    with FlopCounterMode(display=False) as f: forward(k).backward()
    print(f"{k:2} segments: {f.get_total_flops() / 1e9:.2f} billion operations, same gradient: {torch.allclose(plain, blocks[0][0].weight.grad)}")

kept = {}
def keep(t): kept[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes(); return t
with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t): out = forward(1)
print(f"kept for the backward pass without checkpointing: {sum(kept.values()) / 2**20:.0f} MB")
```

Output:

```text
 1 segments: 7.25 billion operations, same gradient: True
 6 segments: 9.66 billion operations, same gradient: True
36 segments: 9.66 billion operations, same gradient: True
kept for the backward pass without checkpointing: 28 MB
```

The gradients are the same, and the arithmetic grows by one third. The kept memory includes the weights, 9 MB. The bar chart above comes from a similar count of all live memory, with a batch four times larger.

**The settings of `checkpoint`** [S905]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `use_reentrant` | Which of two versions to use | Pass it yourself; `False` is recommended | The old version loses gradients if no input needs one |
| `preserve_rng_state` | Repeat the same random numbers in the second run | `True` | `False` is faster, but dropout then differs between the two runs |

### Two processes, one model

The next block writes a small program and starts it twice. The two processes talk through `gloo`, a library that works without graphics cards.

```python
import os, subprocess, sys, tempfile
code = '''
import sys, torch, torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.nn.parallel import DistributedDataParallel as DDP
rank = int(sys.argv[1])
dist.init_process_group("gloo", init_method="file://" + sys.argv[2], rank=rank, world_size=2)
def make(): torch.manual_seed(0); return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
def flat(m): return torch.cat([getattr(p.grad, "full_tensor", lambda: p.grad)().flatten() for p in m.parameters()])
m = make(); X = torch.randn(64, 8); y = torch.randint(0, 4, (64,)); loss = nn.functional.cross_entropy
loss(m(X), y).backward(); full = flat(m)
mine = slice(rank * 32, rank * 32 + 32)
for name in ("DDP", "FSDP"):
    m = DDP(make()) if name == "DDP" else fully_shard(make(), mesh=init_device_mesh("cpu", (2,)))
    loss(m(X[mine]), y[mine]).backward()
    err = (flat(m) - full).abs().max().item()
    held = sum((p.to_local() if name == "FSDP" else p).numel() for p in m.parameters())
    if rank == 0: print(f"{name:4}: this process holds {held} of 212 weights, same gradient as one process: {err < 1e-6}")
dist.destroy_process_group()
'''
folder = tempfile.mkdtemp(); path = os.path.join(folder, "worker.py"); open(path, "w").write(code)
jobs = [subprocess.Popen([sys.executable, path, str(r), os.path.join(folder, "meet")], stdout=subprocess.PIPE, text=True) for r in (0, 1)]
print("".join(j.communicate(timeout=60)[0] for j in jobs).strip())
```

Output:

```text
DDP : this process holds 212 of 212 weights, same gradient as one process: True
FSDP: this process holds 106 of 212 weights, same gradient as one process: True
```

Each process saw only 32 of the 64 examples, and both methods reproduce the gradient of the full batch. With FSDP, each process stores half of the weights.

On a machine with several graphics cards, the script looks like this. **Not run here:**

```text
# start with: torchrun --nproc_per_node=4 train.py
dist.init_process_group("nccl")
device = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(device)
model = DDP(Model().to(device), device_ids=[device])
sampler = DistributedSampler(dataset)          # a different part for each process
for epoch in range(epochs):
    sampler.set_epoch(epoch)                   # a new order in each epoch
    for x, y in DataLoader(dataset, batch_size=64, sampler=sampler):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(x.to(device)), y.to(device))
        loss.backward(); optimizer.step(); optimizer.zero_grad()
```

### Common errors and how to fix them

```python
a = nn.Linear(4, 4).to(torch.bfloat16)
a(torch.randn(2, 4))  # error
```

Output:

```text
RuntimeError: mat1 and mat2 must have the same dtype, but got Float and BFloat16
```

The weights are bfloat16 and the input is float32. Keep the model in float32 and use `autocast`, which converts both.

```python
z = torch.randn(3, 4, dtype=torch.bfloat16)
z.numpy()  # error
```

Output:

```text
TypeError: Got unsupported ScalarType BFloat16
```

NumPy has no bfloat16. Write `z.float().numpy()`.

Other errors: a `nan` loss with float16 means that scaling is missing or a layer overflows; use bfloat16 or switch autocast off for that layer. A distributed program that hangs usually has one process that skipped a step or a save that the others wait for.

### Practice examples

**Practice 1.** Plan the memory for each device.

```python
def plan(params_billion, devices, stage):
    w, g, o = 2, 2, 12
    if stage >= 1: o /= devices
    if stage >= 2: g /= devices
    if stage >= 3: w /= devices
    return params_billion * (w + g + o)
for stage in range(4): print("stage", stage, f"{plan(7.5, 64, stage):6.1f} GB")
```

Output:

```text
stage 0  120.0 GB
stage 1   31.4 GB
stage 2   16.6 GB
stage 3    1.9 GB
```

**Practice 2.** Show that batch normalisation breaks accumulation, and layer normalisation does not.

```python
def gap(norm):
    torch.manual_seed(0); m = nn.Sequential(nn.Linear(64, 32), norm, nn.ReLU(), nn.Linear(32, 10)); r = []
    for size in (256, 32):
        m.zero_grad()
        for i in range(0, 256, size): (F.cross_entropy(m(Xa[i:i + size]), Ya[i:i + size]) * size / 256).backward()
        r.append(m[0].weight.grad.clone())
    return ((r[0] - r[1]).norm() / r[0].norm()).item()
print(f"batch norm {gap(nn.BatchNorm1d(32)):.3f}   layer norm {gap(nn.LayerNorm(32)):.6f}")
```

Output:

```text
batch norm 0.151   layer norm 0.000000
```

**Practice 3.** What happens to dropout if the second run draws other random numbers?

```python
drop = nn.Sequential(nn.Linear(64, 64), nn.Dropout(0.5), nn.Linear(64, 10))
def g(**k):
    drop.zero_grad(); torch.manual_seed(1)
    out = checkpoint(drop, Xa[:64], use_reentrant=False, **k) if k else drop(Xa[:64])
    F.cross_entropy(out, Ya[:64]).backward(); return drop[2].weight.grad.clone()
print("same numbers:", torch.equal(g(), g(preserve_rng_state=True)), "| other numbers:", torch.equal(g(), g(preserve_rng_state=False)))
```

Output:

```text
same numbers: True | other numbers: False
```

The second gradient belongs to a network that was never used in the forward pass. No error appears.

**Practice 4.** Check the formula for the best time between saves by simulation, with failures at random moments.

```python
import random
def lost(tau, c=1.0, M=186.0, total=200_000):
    r = random.Random(0); clock = work = 0.0; fail = r.expovariate(1 / M)
    while clock < total:
        if clock + tau + c <= fail: clock += tau + c; work += tau
        else: clock = fail; fail = clock + r.expovariate(1 / M)
    return 1 - work / clock
for tau in (3, 10, 19.3, 60, 180): print(f"save every {tau:5} min: {lost(tau):.1%} lost")
```

Output:

```text
save every     3 min: 25.8% lost
save every    10 min: 11.7% lost
save every  19.3 min: 9.9% lost
save every    60 min: 16.3% lost
save every   180 min: 40.4% lost
```

**Practice 5.** Linear scaling with a warm-up over the first 5 epochs [S906].

```python
def rate(epoch, batch, base=0.1, base_batch=256, warm=5):
    top = base * batch / base_batch
    return base + (top - base) * epoch / warm if epoch < warm else top
print([round(rate(e, 2048), 3) for e in (0, 1, 3, 5, 10)])
```

Output:

```text
[0.1, 0.24, 0.52, 0.8, 0.8]
```

## Common mistakes

:::warning Calling .bfloat16() on the model and training it
This also stores the weights in 16 bits, and small updates vanish. Use autocast. Pure 16-bit weights are fine for using a finished model.
:::

:::warning Averages of averages
With padding, micro-batches hold different numbers of real tokens. Divide the sum of all losses by the total number of tokens, across micro-batches and devices.
:::

:::warning Expecting accumulation to save time
It saves memory. The arithmetic is the same, and each small batch may use the device less well.
:::

:::warning Doubling the devices and changing nothing else
The batch has doubled too. Check the learning rate, the warm-up and the number of steps, and compare results on the same validation set.
:::

## Key points

:::key Know the scarce resource
Arithmetic: shorter numbers. Memory for activations: checkpointing or accumulation. Memory for weights and optimiser: sharding. Time: more devices, up to the useful batch size.
:::

:::key Short numbers for calculating, long ones for collecting
Matrix products run in 16 bits. Master weights and large sums stay in 32 bits. float16 needs loss scaling, bfloat16 normally does not.
:::

:::key The square root rule
With √*n* checkpointed segments, memory falls from about *n* to about 2√*n* layers, for about one third more arithmetic.
:::

:::key 16 bytes for each parameter
Adam in mixed precision needs 16 bytes for each parameter before any activation. Sharding divides them among the devices.
:::

:::key Correct means identical
Accumulation, checkpointing and data parallel training should reproduce the plain gradient. Test this on a small example before the large run.
:::

## Exam practice

**Short questions**

1. *Why does bfloat16 usually need no loss scaling, while float16 does?* (3 marks)

   **Model answer:** bfloat16 has 8 exponent bits like float32, so it covers the same range, and small gradients do not become 0. float16 has only 5. Its smallest positive number is about 0.00000006 and its largest 65,504. Small gradients vanish unless they are multiplied by a scale first.

2. *A network has 100 equal layers. How many checkpointed segments are best, and how much memory remains, in units of one layer?* (3 marks)

   **Model answer:** √100 = 10 segments. The memory is about 100/10 + 10 = 20 layers in place of 100.

3. *A 2-billion-parameter model is trained with Adam in mixed precision on 8 devices. Find the memory on each device without splitting and with ZeRO stage 3.* (3 marks)

   **Model answer:** Without splitting: 2 × 16 = 32 GB on each device. With stage 3: 32 / 8 = 4 GB. Activations come on top.

4. *Micro-batch A has 300 tokens and an average loss of 2.0. B has 100 tokens and 4.0. Give the correct average loss and the result of dividing by 2.* (3 marks)

   **Model answer:** Correct: (300 × 2.0 + 100 × 4.0) / 400 = 2.5. Dividing by the number of micro-batches gives 3.0, because each token of B then counts three times as much as one of A.

**Long questions**

5. *A team trains on one card in 20 hours. With 8 cards and a batch 8 times larger, one epoch takes one eighth of the time, but the model needs three times as many epochs. The learning rate was not changed. Explain what happened, and plan the next experiments.* (10 marks)

   **Model answer:** The time for an epoch scaled perfectly, so communication is not the problem. The number of steps in an epoch fell to one eighth. With three times as many epochs, the team takes 3/8 of the steps and needs 20 × 3/8 = 7.5 hours, at three times the computing cost. Two causes are possible. First, the learning rate stayed the same, so each step moves as little as before although its gradient is less noisy. Try a rate up to 8 times higher, with a warm-up. Second, the batch may be beyond the useful size, and then no rate helps. Measure the steps to a fixed validation loss for batches of 1, 2, 4 and 8 times the size, with a small search for the rate each time. If the steps stop falling at 2 times, use 2 cards for each run and start 4 runs with different settings side by side. Report the final quality, the time and the total cost of each option.

6. *You must train a 13-billion-parameter model on 8 cards with 80 GB each. Calculate, choose the methods, and describe the tests you run before the long training.* (12 marks)

   **Model answer:** Adam in mixed precision needs 13 × 16 = 208 GB. One card cannot hold it. The weights and gradients alone need 52 GB on each card without splitting them. Stage 2 gives 26 + (26 + 156) / 8 = 26 + 22.75 = 48.75 GB on each card. Stage 3 gives 208 / 8 = 26 GB. Stage 3 leaves 54 GB for activations but sends 1.5 times as much. Use bfloat16 for the arithmetic with 32-bit master weights. If activations still do not fit, checkpoint the blocks, at up to one third more arithmetic, or make the micro-batch smaller and accumulate, weighted by tokens. Tests: compare the gradient of two processes with that of one on a small model. Train a small model in float32 and in mixed precision and compare the curves. Overfit one batch. Stop a run and restart it from a saved state, and check that the loss continues as before. Measure the time for each part of a step, to see whether loading, arithmetic or communication limits it. Plan saves with the formula √(2*cM*), and watch the size of the gradients and the number of skipped steps.

## Sources

- [S901] Micikevicius and others, "Mixed Precision Training", 2018
- [S902] Kalamkar and others, "A Study of BFLOAT16 for Deep Learning Training", 2019
- [S903] Chen and others, "Training Deep Nets with Sublinear Memory Cost", 2016
- [S904] PyTorch 2.16, documentation of autocast, GradScaler and finfo
- [S905] PyTorch 2.16, documentation of checkpoint
- [S906] Goyal and others, "Accurate, Large Minibatch SGD", 2017
- [S907] Rajbhandari and others, "ZeRO", 2019
- [S908] PyTorch 2.16, documentation of DistributedDataParallel and fully_shard
- [S909] McCandlish and others, "An Empirical Model of Large-Batch Training", 2018
- [S910] Llama Team, "The Llama 3 Herd of Models", 2024
- [S911] DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024

Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
