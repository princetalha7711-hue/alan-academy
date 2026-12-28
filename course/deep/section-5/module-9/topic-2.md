# Topic 2: Smaller and quicker models

## What you will learn

By the end of this topic you can:

- turn real numbers into 8-bit whole numbers and back, by hand and in code, and predict the error
- say why one large weight or one odd neuron can ruin a quantised layer, and what helps
- prune a network, and explain why zeros alone do not make it faster
- train a small network on the answers of a large one, and choose the temperature
- check a small model for the groups of users who pay for its size

**What you need first:** Topic 1 (number formats), softmax and cross-entropy (Module 2, Topic 1), KL divergence (Module 8, Topic 2), and fine-tuning (Module 5, Topic 4).

## The idea in plain words

A model is trained once and used millions of times. In use it must fit into a phone, a camera or a server with a fixed budget, and it must answer quickly. Trained networks contain more than they need for this. There are three ways to remove the surplus.

**Quantisation** writes the same numbers with fewer digits. **Pruning** throws weights away. **Distillation** trains a smaller network to copy the answers of the large one.

**An everyday comparison.** You want to take a large cookbook on a journey. You can print it in smaller letters, tear out the recipes that you never use, or ask the author to write a short book with the most important advice.

**Where the comparison stops being true.** When you tear out a page, you know which recipe is gone. When you shrink a network, nobody tells you what it has forgotten. The average result can look the same, while rare cases have become worse. You must look for them yourself.

## Formal definition

:::definition Quantisation
**Quantisation** replaces real numbers by whole numbers from a small range, together with a few real numbers, the **scale** and the **zero point**, that say how to turn them back.
:::

:::formula Affine quantisation
**q = clip(round(r/S) + Z, q_min, q_max)  and back: r̂ = S · (q − Z)**

- *r*: the real number; *r̂*: its approximation
- *q*: the stored whole number, between *q*_min and *q*_max, for example −128 and 127
- *S*: the scale, a positive real number, the size of one step
- *Z*: the zero point, the whole number that stands for exactly 0
:::

:::definition Pruning
**Pruning** sets weights to zero or removes whole parts of a network. **Unstructured** pruning removes single weights. **Structured** pruning removes complete neurons, channels, attention heads or layers.
:::

:::definition Knowledge distillation
In **knowledge distillation**, a small network, the **student**, is trained to reproduce the output probabilities of a larger network, the **teacher**.
:::

:::formula Distillation loss
**L = α · T² · KL(p_T ‖ s_T) + (1 − α) · CE(y, s₁)**

- *p_T* = softmax(*z*/*T*): the teacher's probabilities at temperature *T*; *s_T*: the same for the student
- *z*: the scores before the softmax; *T*: the temperature, where larger means softer
- KL: the Kullback-Leibler divergence; CE: cross-entropy with the true label *y*
- *α*: the share of the teacher, between 0 and 1
:::

The scheme *r* = *S*(*q* − *Z*) follows Jacob and others [S912], and the loss follows Hinton and others [S917].

## How it works

### Quantisation

![Five real numbers between minus 0.8 and 2.2 with arrows to whole numbers from 0 to 15. Minus 0.8 goes to 0, zero goes exactly to 4, 0.55 to 7, 1.33 to 11 and 2.2 to 15. The scale is 0.2 and the zero point is 4.](images/topic-2-grid.svg)

*What to notice: 0 is hit exactly. The arrows of 0.55 and 1.33 lean, and that is the rounding error.*

**How large is the error?** Inside the range, a number moves by at most *S*/2. If the errors are spread evenly over one step, their mean square is *S*²/12. One bit fewer doubles *S* and makes the mean squared error **four times** larger.

**Why must 0 be exact?** Zeros from padding and from ReLU are everywhere. If 0 became 0.03, the error would repeat thousands of times and add up [S912].

**Calculating with whole numbers.** For weights with zero point 0, a matrix product becomes

:::formula Product with whole numbers
**y ≈ S_w · S_x · Σ q_w · (q_x − Z_x)**

- *q_w*, *S_w*: whole numbers and scale of the weights
- *q_x*, *S_x*, *Z_x*: whole numbers, scale and zero point of the inputs
- the sum contains whole numbers only and is collected in 32 bits
:::

Products of two 8-bit numbers need 16 bits, and a sum of many needs more, so both the sum and the bias use 32 bits [S912].

| Method | Range of the activations | Extra work | Typical use |
|---|---|---|---|
| Weights only | Not needed | None | Language models, limited by memory traffic |
| Dynamic | Measured for each input | A little while running | Linear and recurrent layers on processors |
| Static | Fixed in advance from example data | A calibration run | Cameras, phones, special chips |
| Quantisation-aware training | Learned with simulated rounding | A second training | Very few bits, or small networks |

**One scale for how many weights?** The largest weight in the group sets the scale. In some networks, the ranges of two channels in one layer differ by a factor of more than **100** [S912]. With a single scale, the channel with small weights is then rounded to almost nothing. We can produce this effect. In a ReLU network you may multiply the incoming weights of a neuron by 5 and divide its outgoing weights by 5. The function stays exactly the same.

![Line graph of test accuracy against bits for each weight, from 2 to 8, average of three digit networks. In the original network, one scale for each layer holds 98% down to 3 bits and falls to 18% at 2 bits, and one scale for each neuron still gives 80% at 2 bits. After rescaling the neurons, one scale for each layer gives 96% at 8 bits, 69% at 6 and 14% at 5.](images/topic-2-bits.svg)

*What to notice: the orange network calculates the same function as the blue one. Only its weights are spread less evenly.*

**Choosing the whole numbers more cleverly.** Rounding each weight to the nearest step is not the best choice for the layer as a whole. GPTQ asks instead for whole numbers that change the layer's **output** as little as possible: it minimises ‖**WX** − **ŴX**‖², where **X** holds typical inputs. Errors in one weight can then be balanced by its neighbours. For a language model with **175 billion** parameters, 4-bit weights gave a perplexity of **8.37** against 8.34 for 16 bits. Simple rounding gave 10.54. With 3 bits, simple rounding destroyed the model, and GPTQ reached 8.68 [S913].

**Quantisation-aware training** rounds the weights in the forward pass, but updates unrounded ones. The slope of rounding is 0 almost everywhere, so the backward pass simply pretends that rounding was not there. This trick is called the **straight-through estimator**.

**Why does it get faster?** Three reasons: less memory traffic, more numbers in each instruction, and cheaper arithmetic. For large language models the first counts most. Writing one token for one user is limited by memory [S923], because it needs every weight once. So the memory speed divided by the model size is an upper limit: at 100 GB each second, a 14 GB model writes at most about **7** tokens each second for one user, and a 3.5 GB version at most about **29**.

### Pruning

**Which weights can go?** The simplest rule removes the smallest ones by absolute value. After training, many weights are close to 0.

![Line graph of test accuracy against the share of removed weights, average of three networks. If weights are only removed, accuracy falls from 98% to 92% at 80% removed, 75% at 90% and 41% at 95%. With 200 further training steps it stays at 98% up to 80%, is 97% at 90%, 93% at 95% and falls to 36% at 98%.](images/topic-2-prune.svg)

*What to notice: the first half of the weights goes for free. After that, the second training makes the difference.*

This picture repeats an old finding. Han and others removed weights, trained the rest again, and repeated the two steps. AlexNet shrank from **61 to 6.7 million** weights without losing accuracy. Doing it in rounds allowed nine times fewer weights, against five times in one go [S914].

**Zeros are not speed.** Most hardware multiplies a 0 as slowly as any other number. A sparse matrix must also store where its values are. With 32 bits for the value and 32 for the position, it saves memory only if more than half of the weights are gone, and speed only much later. **Structured** pruning avoids this: a removed neuron makes the matrices really smaller. But whole neurons are harder to spare than single weights.

**Is pruning better than training a small network?** For equal memory, large sparse models did better than small dense ones in one broad comparison [S915]. For structured pruning, always train a small network from scratch as a comparison. In the code below, the small network is as good at 64 neurons and better at 32 and 16.

**The lottery ticket hypothesis** says that a dense network contains small parts that could have been trained alone to the same quality, if they start from their original first weights [S916]. To find them, however, you must first train the dense network. How to find them in advance is an open question.

### Distillation

A label says "this is a 2". The teacher says more: "a 2, but it looks a little like a 3, and even less like a 7". These small probabilities show which classes resemble each other. The temperature makes them visible.

![Left: a blurred handwritten 2. Middle: the teacher's probabilities at temperature 1 are 0.68 for 2 and 0.31 for 3, and nearly 0 elsewhere. Right: at temperature 4 they are 0.46 for 2, 0.38 for 3 and 0.12 for 7.](images/topic-2-soft.svg)

*What to notice: at temperature 4 the likeness to a 7 appears. It was hidden at temperature 1.*

**Why the factor T²?** The gradient of the soft part shrinks with 1/*T*². Multiplying by *T*² keeps the balance between teacher and label when you change *T* [S917]. For very large *T*, distillation becomes nearly the same as copying the teacher's scores with a squared error.

In the original experiment with handwritten digits, a small network made **146** errors when trained on labels, **74** when trained by the teacher, and the teacher itself made 67. The student even learned about a digit that it never saw. With all pictures of a 3 removed from its training, and one bias corrected, it recognised **98.6%** of the 3s in the test [S917].

**When does it help?** Mostly when labelled data are scarce but the teacher is good. The teacher can label any number of unlabelled examples.

![Bar chart of the test accuracy of a small network. With 100 labels 85.9%. With the teacher's probabilities for the same 100 pictures: 86.2% at temperature 1, 87.9% at 2, 90.2% at 4 and 90.3% at 8. With all 1,197 labels 96.0%.](images/topic-2-distil.svg)

*What to notice: the pictures are the same in the first five bars. Only the richer targets make the difference. They do not replace more data.*

**Order of work.** Distil or choose a smaller design first, then prune if the hardware can use it, then quantise. Measure after every step, on the real device.

**The hidden cost.** Compressed models with the same average accuracy can differ on a small part of the data. Rare and unusual examples suffer most [S918]. If rare examples belong to a small patient group, a compressed model can be unfair although its average is unchanged.

**Open problems.** There is no reliable way to predict how many bits a model needs without testing it. The best mix of the three methods is found by trial. And nobody can list in advance what a compressed model has forgotten.

## Examples

:::example 1. Simple: four weights in 8 bits
The weights are (0.50, −1.27, 0.02, 0.635). With *Z* = 0 and whole numbers from −127 to 127, the scale is 1.27/127 = 0.01. The stored numbers are 50, −127, 2 and 64, because 63.5 is rounded. Turned back, the last weight is 0.64, so its error is 0.005, exactly half a step.
:::

:::example 2. By hand: scale and zero point
The activations lie between −0.8 and 2.2, and you have 4 bits, so 0 to 15. *S* = 3.0/15 = 0.2 and *Z* = round(0.8/0.2) = 4. The number 1.33 becomes round(6.65) + 4 = 11, and back 0.2 × (11 − 4) = 1.4. The error is 0.07, less than half a step.
:::

:::example 3. In between: one outlier
A layer has weights between −0.1 and 0.1, and a single weight of 12.7. With 8 bits the scale becomes 12.7/127 = 0.1. All normal weights are rounded to −0.1, 0 or 0.1. One weight has taken the precision of all others. Give each neuron its own scale, or clip the outlier and accept one large error.
:::

:::example 4. Realistic: a language model on a laptop
A model with 7 billion parameters needs 28 GB in 32 bits, 14 GB in 16 bits, 7 GB in 8 bits and 3.5 GB in 4 bits. Scales are added. With one 16-bit scale for every 32 weights, 4 bits become 4.5 bits, which gives 3.9 GB. The stored keys and values of attention (Module 7, Topic 1) come on top, and are not made smaller by this.
:::

## Real-world use

:::realworld Tech: phones
On phone processors, 8-bit detection networks lost less than half a point of quality. The time for one picture fell from 370 to 272 milliseconds in one size, and from 121 to 61 in a smaller one [S912].
:::

:::realworld Research: large models on one card
GPTQ quantised a model with 175 billion parameters in about four hours on one graphics card [S913]. This allowed groups without large computing centres to study such models.
:::

:::realworld Medicine: a model inside a device
Imagine a hand-held ultrasound device that must work without a network. A quantised model keeps the pictures inside the device, which protects patients' data. Before use, sensitivity must be measured again for each patient group with the quantised model, not with the original.
:::

:::realworld Business: the answer that is good enough
A shop sorts messages into 12 subjects with a large paid model. It lets this model label 200,000 old messages, trains a small student on them, and pays almost nothing for each new message. It should first check that the provider's contract allows this use of the answers.
:::

## Code

The code ran with PyTorch 2.16 on a processor. PyTorch's own quantisation functions are changing at the moment, so we first write a quantiser ourselves.

### A quantiser in five lines

```python
import copy, io, time, warnings
import torch
from torch import nn
import torch.nn.functional as F

def affine(r, bits=8):
    lo, hi = min(r.min().item(), 0.0), max(r.max().item(), 0.0)     # the range must contain 0
    S = (hi - lo) / (2 ** bits - 1); Z = round(-lo / S)
    q = (r / S).round().add(Z).clamp(0, 2 ** bits - 1)
    return q, S, Z

r = torch.tensor([-0.8, 0.0, 0.55, 1.33, 2.2])
q, S, Z = affine(r, bits=4)
print("S =", round(S, 3), " Z =", Z, " q =", q.int().tolist())
print("back:", [round(v, 2) for v in (S * (q - Z)).tolist()])

x = torch.rand(100_000)
for b in (8, 7, 6):
    q, S, Z = affine(x, b); e = (S * (q - Z) - x).square().mean().item()
    print(f"{b} bits: mean squared error {e:.2e}, S²/12 = {S * S / 12:.2e}")
```

Output:

```text
S = 0.2  Z = 4  q = [0, 4, 7, 11, 15]
back: [-0.8, 0.0, 0.6, 1.4, 2.2]
8 bits: mean squared error 1.28e-06, S²/12 = 1.28e-06
7 bits: mean squared error 5.17e-06, S²/12 = 5.17e-06
6 bits: mean squared error 2.10e-05, S²/12 = 2.10e-05
```

These are the numbers from the picture and from Example 2. Each lost bit makes the error four times larger, as the formula says.

### A matrix product with whole numbers

```python
torch.manual_seed(0)
W = torch.randn(4, 64); x = torch.rand(64)
Sw = W.abs().max().item() / 127; qw = (W / Sw).round().to(torch.int32)       # weights: Z = 0
qx, Sx, Zx = affine(x); qx = qx.to(torch.int32)
total = qw @ (qx - Zx)
print("whole numbers:", total.tolist())
print("rescaled:     ", [round(v, 3) for v in (Sw * Sx * total).tolist()])
print("exact:        ", [round(v, 3) for v in (W @ x).tolist()])
```

Output:

```text
whole numbers: [61516, 18642, -27334, 21732]
rescaled:      [6.08, 1.842, -2.701, 2.148]
exact:         [6.126, 1.886, -2.714, 2.075]
```

The sums are far larger than 127, so they need 32 bits.

### Bits against accuracy

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

d = load_digits()
X = torch.tensor(d.data / 16, dtype=torch.float32); Y = torch.tensor(d.target)
Xa, Xt, Ya, Yt = train_test_split(X, Y, test_size=600, random_state=0, stratify=Y)

def net(a): return nn.Sequential(nn.Linear(64, a), nn.ReLU(), nn.Linear(a, a), nn.ReLU(), nn.Linear(a, 10))
def fit(m, steps, lr=2e-3, loss=None, n=len(Xa)):
    g = torch.Generator().manual_seed(0); o = torch.optim.AdamW(m.parameters(), lr)
    for _ in range(steps):
        j = torch.randint(0, n, (128,), generator=g)
        l = loss(m, j) if loss else F.cross_entropy(m(Xa[j]), Ya[j])
        o.zero_grad(); l.backward(); o.step()
    return m
def acc(m): return (m(Xt).argmax(1) == Yt).float().mean().item()
linear = lambda m: [l for l in m if isinstance(l, nn.Linear)]

torch.manual_seed(0); teacher = fit(net(256), 400); print(f"float32: {acc(teacher):.3f}")

def rounded(w, bits, per_neuron):
    top = 2 ** (bits - 1) - 1
    S = (w.abs().amax(1, keepdim=True) if per_neuron else w.abs().max()) / top
    return (w / S).round().clamp(-top, top) * S
for per_neuron in (False, True):
    row = []
    for bits in (8, 4, 3, 2):
        m = copy.deepcopy(teacher)
        with torch.no_grad():
            for l in linear(m): l.weight.copy_(rounded(l.weight, bits, per_neuron))
        row.append(f"{bits} bits {acc(m):.3f}")
    print("one scale per neuron:" if per_neuron else "one scale per layer: ", "  ".join(row))
```

Output:

```text
float32: 0.975
one scale per layer:  8 bits 0.975  4 bits 0.972  3 bits 0.973  2 bits 0.153
one scale per neuron: 8 bits 0.975  4 bits 0.973  3 bits 0.972  2 bits 0.858
```

With 2 bits, a weight can only be −*S*, 0 or *S*. Here the choice of scale decides everything.

### Training with rounding

```python
class Rounded(nn.Linear):
    def forward(self, x):
        w = self.weight
        w = w + (rounded(w, 2, True) - w).detach()          # forward: rounded, backward: as if not
        return F.linear(x, w, self.bias)

m = copy.deepcopy(teacher)
for i, l in enumerate(m):
    if isinstance(l, nn.Linear):
        new = Rounded(l.in_features, l.out_features); new.load_state_dict(l.state_dict()); m[i] = new
print(f"2 bits, before: {acc(m):.3f}")
print(f"2 bits, after 200 steps with rounding: {acc(fit(m, 200, 1e-3)):.3f}")
```

Output:

```text
2 bits, before: 0.858
2 bits, after 200 steps with rounding: 0.982
```

The expression `w + (rounded − w).detach()` has the value of the rounded weight and the gradient of the unrounded one.

### PyTorch's built-in dynamic quantisation

```python
warnings.simplefilter("ignore")
small = torch.ao.quantization.quantize_dynamic(teacher, {nn.Linear}, dtype=torch.qint8)
def size(m): b = io.BytesIO(); torch.save(m.state_dict(), b); return b.tell() / 1000
def speed(m, x, n=30):
    t = []
    with torch.no_grad():
        for _ in range(n): s = time.perf_counter(); m(x); t.append(time.perf_counter() - s)
    return sorted(t)[n // 2] * 1000
print(f"accuracy {acc(teacher):.3f} -> {acc(small):.3f}, file {size(teacher):.0f} -> {size(small):.0f} KB")
wide = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024)); batch = torch.randn(64, 1024)
fast = torch.ao.quantization.quantize_dynamic(wide, {nn.Linear}, dtype=torch.qint8)
print(f"larger layers, 64 examples: {speed(wide, batch):.1f} -> {speed(fast, batch):.1f} ms")
```

Output:

```text
accuracy 0.975 -> 0.975, file 343 -> 91 KB
larger layers, 64 examples: 4.8 -> 0.6 ms
```

The file is almost four times smaller. The speed depends on the processor: this one has special instructions for 8-bit matrix products, so the gain is large. Measure on your own machine.

**The settings of `quantize_dynamic`** [S920]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `qconfig_spec` | Which layer types or names | Linear and recurrent layers | Leave out layers that lose too much |
| `dtype` | `torch.qint8` or `torch.float16` | `qint8` | float16 loses less and saves half as much |
| `inplace` | Change the model itself | `False` | `True` saves memory and loses the original |

:::warning This function is on its way out
In December 2026 it still runs in PyTorch 2.16, but it prints a notice that `torch.ao.quantization` will be removed, and points to the package `torchao` [S920]. The `torchao` project says that new work is in turn moving into other packages [S919]. Write down the versions that you used, and keep your own accuracy test.
:::

The newer form, **not run here**:

```text
from torchao.quantization import quantize_, Int4WeightOnlyConfig
quantize_(model, Int4WeightOnlyConfig(group_size=32))     # changes the model in place
```

`group_size=32` gives every 32 weights their own scale. The makers report 1.73 times the speed and 65% less memory for a 12-billion-parameter model on one type of graphics card [S919].

### Pruning in practice

```python
import torch.nn.utils.prune as prune

def cut(m, amount):
    m = copy.deepcopy(m)
    prune.global_unstructured([(l, "weight") for l in linear(m)], prune.L1Unstructured, amount=amount)
    return m
for amount in (0.5, 0.8, 0.9, 0.95):
    m = cut(teacher, amount); before = acc(m); fit(m, 200, 1e-3)
    print(f"{amount:.0%} removed: {before:.3f}, after training again: {acc(m):.3f}")

m = cut(teacher, 0.9)
print("zeros in each layer:", [f"{(l.weight == 0).float().mean():.0%}" for l in linear(m)])
print("stored names:", list(dict(linear(m)[0].named_parameters())), list(dict(linear(m)[0].named_buffers())))
for l in linear(m): prune.remove(l, "weight")
print(f"file with 90% zeros: {size(m):.0f} KB, before: {size(teacher):.0f} KB")
```

Output:

```text
50% removed: 0.973, after training again: 0.978
80% removed: 0.903, after training again: 0.982
90% removed: 0.732, after training again: 0.972
95% removed: 0.375, after training again: 0.927
zeros in each layer: ['75%', '94%', '83%']
stored names: ['bias', 'weight_orig'] ['weight_mask']
file with 90% zeros: 343 KB, before: 343 KB
```

The rule compares all layers together. The large middle layer loses the most, and the first and last layers keep more. After `prune.remove`, the mask becomes permanent, and the file is as large as before: zeros are stored like other numbers.

**The settings of `prune.global_unstructured`** [S920]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `parameters` | List of (layer, name) pairs | Must be given | Which weights compete with each other |
| `pruning_method` | Rule, such as `L1Unstructured` | Must be given | `RandomUnstructured` is a useful comparison |
| `amount` | A share (0 to 1) or a number | Must be given to the rule | More zeros, less accuracy |

### Removing whole neurons

A neuron is important if its incoming and outgoing weights are large. We keep the best *k* in each hidden layer, build a really smaller network, and compare it with a new network of the same size.

```python
def slim(m, k):
    a, b, c = linear(m); n = net(k); A, B, C = linear(n)
    i = (a.weight.norm(dim=1) * b.weight.norm(dim=0)).topk(k).indices
    j = (b.weight.norm(dim=1) * c.weight.norm(dim=0)).topk(k).indices
    with torch.no_grad():
        A.weight.copy_(a.weight[i]); A.bias.copy_(a.bias[i])
        B.weight.copy_(b.weight[j][:, i]); B.bias.copy_(b.bias[j])
        C.weight.copy_(c.weight[:, j]); C.bias.copy_(c.bias)
    return n
for k in (64, 32, 16):
    n = slim(teacher, k); before = acc(n); fit(n, 200, 1e-3)
    torch.manual_seed(1); fresh = fit(net(k), 600)
    print(f"{k:2} of 256 neurons, {size(n):3.0f} KB: cut {before:.3f}, trained again {acc(n):.3f}, new network {acc(fresh):.3f}")
```

Output:

```text
64 of 256 neurons,  39 KB: cut 0.653, trained again 0.977, new network 0.977
32 of 256 neurons,  17 KB: cut 0.393, trained again 0.948, new network 0.967
16 of 256 neurons,   9 KB: cut 0.332, trained again 0.877, new network 0.953
```

The new network had 600 steps, the pruned one 400 before and 200 after the cut. For very small sizes, the inherited weights are no help. Without this comparison, you would have praised the pruning.

### Distillation

```python
target = teacher(Xa).detach()
def distil(T, alpha=1.0):
    def loss(m, j):
        s = m(Xa[j])
        soft = F.kl_div(F.log_softmax(s / T, 1), F.softmax(target[j] / T, 1), reduction="batchmean") * T * T
        return alpha * soft + (1 - alpha) * F.cross_entropy(s, Ya[j])
    return loss
def student(seed): torch.manual_seed(seed); return nn.Sequential(nn.Linear(64, 24), nn.ReLU(), nn.Linear(24, 10))
def mean(loss, n): return sum(acc(fit(student(s), 500, loss=loss, n=n)) for s in range(3)) / 3

print(f"100 labels: {mean(None, 100):.3f}")
for T in (1, 4): print(f"teacher on the same 100 pictures, T = {T}: {mean(distil(T), 100):.3f}")
print(f"teacher labels all 1,197 pictures, T = 4: {mean(distil(4), len(Xa)):.3f}")
```

Output:

```text
100 labels: 0.859
teacher on the same 100 pictures, T = 1: 0.863
teacher on the same 100 pictures, T = 4: 0.905
teacher labels all 1,197 pictures, T = 4: 0.944
```

The last line stands for the most common use: few human labels, many unlabelled examples, and a teacher that labels them. Here the teacher had seen the true labels of these pictures, so the result is a little too friendly.

:::warning The order inside `kl_div`
The first input must be the **logarithm** of the student's probabilities, and the second the teacher's probabilities. With `reduction="mean"` the sum is divided by the number of classes too, and the loss becomes too small.
:::

### Who pays for the small model?

```python
per = lambda p: torch.tensor([(p[Yt == k] == k).float().mean() for k in range(10)])
a = teacher(Xt).argmax(1); m = cut(teacher, 0.8)
for name in ("80% removed", "trained again"):
    b = m(Xt).argmax(1)
    print(f"{name}: accuracy {acc(teacher):.3f} -> {acc(m):.3f}, answers changed: {(a != b).float().mean():.1%}")
    print("   change in points for digits 0 to 9:", (100 * (per(b) - per(a))).round().int().tolist())
    fit(m, 200, 1e-3)
```

Output:

```text
80% removed: accuracy 0.975 -> 0.903, answers changed: 8.8%
   change in points for digits 0 to 9: [0, -31, -2, -15, 0, -5, -13, -7, 2, 0]
trained again: accuracy 0.975 -> 0.982, answers changed: 1.5%
   change in points for digits 0 to 9: [0, 0, 0, 3, 0, 0, 2, 0, 3, -2]
```

After the cut, the average fell by 7 points, but the digit 1 lost 31. The second training repaired this here. With real data, and with groups that are rare in the training set, it may not. Always print the result for each class and each group.

### Common errors and how to fix them

```python
prune.remove(nn.Linear(4, 4), "weight")  # error
```

Output:

```text
ValueError: Parameter 'weight' of module Linear(in_features=4, out_features=4, bias=True) has to be pruned before pruning can be removed
```

This layer was never pruned. Call `remove` only after a pruning function.

```python
prune.l1_unstructured(nn.Linear(4, 4), "weight", amount=1.5)  # error
```

Output:

```text
ValueError: amount=1.5 should either be a float in the range [0, 1] or a non-negative integer
```

A decimal `amount` is a share between 0 and 1. A whole number is a count of weights.

```python
print(torch.tensor([250.0, 300.0]).to(torch.int32).to(torch.uint8))
```

Output:

```text
tensor([250,  44], dtype=torch.uint8)
```

No error, but a wrong number: 300 does not fit into 8 bits and starts again from 0. Always clip to the allowed range before you convert.

### Practice examples

**Practice 1.** How large is a model in different formats, with the scales?

```python
def gigabytes(params, bits, group=None): return params * (bits + (16 / group if group else 0)) / 8 / 1e9
for bits, group in ((16, None), (8, None), (4, 128), (4, 32)):
    print(f"{bits:2} bits, group {group}: {gigabytes(7e9, bits, group):.2f} GB")
```

Output:

```text
16 bits, group None: 14.00 GB
 8 bits, group None: 7.00 GB
 4 bits, group 128: 3.61 GB
 4 bits, group 32: 3.94 GB
```

**Practice 2.** Is it better to clip an outlier? Compare the mean squared error for several limits.

```python
torch.manual_seed(0); w = torch.cat([torch.randn(10_000) * 0.1, torch.tensor([4.0])])
for limit in (4.0, 1.0, 0.4, 0.2):
    S = limit / 7; e = ((w / S).round().clamp(-7, 7) * S - w).square().mean().item()
    print(f"limit {limit}: {e:.5f}")
```

Output:

```text
limit 4.0: 0.00983
limit 1.0: 0.00260
limit 0.4: 0.00156
limit 0.2: 0.00164
```

A 4-bit weight has 7 steps on each side. The best limit lies between rounding all weights badly and cutting many of them.

**Practice 3.** Check the factor *T*² with autograd.

```python
s = torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True); t = torch.tensor([[2.0, 0.5, -1.0]])
for T in (1.0, 4.0, 16.0):
    l = F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="sum")
    g, = torch.autograd.grad(l, s); print(f"T = {T:4}: size of the gradient {g.norm():.5f}, times T²: {g.norm() * T * T:.3f}")
```

Output:

```text
T =  1.0: size of the gradient 0.14799, times T²: 0.148
T =  4.0: size of the gradient 0.01425, times T²: 0.228
T = 16.0: size of the gradient 0.00092, times T²: 0.235
```

**Practice 4.** When does a sparse format save memory? Store a 32-bit value and a 32-bit position for each weight that is left.

```python
for zeros in (0.3, 0.5, 0.8, 0.95):
    print(f"{zeros:.0%} zeros: sparse / dense = {(1 - zeros) * (32 + 32) / 32:.2f}")
```

Output:

```text
30% zeros: sparse / dense = 1.40
50% zeros: sparse / dense = 1.00
80% zeros: sparse / dense = 0.40
95% zeros: sparse / dense = 0.10
```

**Practice 5.** Rescale a neuron without changing the function, and look at the rounding error.

```python
m = copy.deepcopy(teacher); l0, l1 = linear(m)[:2]
with torch.no_grad(): l0.weight[0] *= 50; l0.bias[0] *= 50; l1.weight[:, 0] /= 50
print("same answers:", torch.equal(m(Xt).argmax(1), teacher(Xt).argmax(1)))
for name, layer in (("before", linear(teacher)[0]), ("after", l0)):
    w = layer.weight[1:]; r = rounded(layer.weight, 8, False)[1:]
    print(name, f"relative error of the other neurons: {((r - w).norm() / w.norm()).item():.1%}")
```

Output:

```text
same answers: True
before relative error of the other neurons: 1.1%
after relative error of the other neurons: 54.6%
```

## Common mistakes

:::warning Reporting the size and calling it speed
A model four times smaller is not four times faster. Measure the time on the device that will be used, with the real batch size, often 1.
:::

:::warning Calibrating with the wrong data
Static quantisation fixes the ranges from example inputs. If they all come from one hospital or one season, other inputs are clipped. Use a varied sample, and never the test set.
:::

:::warning Pruning and stopping there
Beyond about half of the weights, a network must be trained again. And without a sparse format or removed neurons, it is neither smaller nor faster.
:::

:::warning Copying a teacher's mistakes
A student learns the errors and prejudices of its teacher too. Test it against true labels, not against the teacher.
:::

## Key points

:::key Quantisation
*r* ≈ *S*(*q* − *Z*). The error is at most half a step. One bit fewer makes the mean squared error four times larger.
:::

:::key The largest value rules the scale
Outliers and uneven neurons waste precision. Use one scale for each neuron or small group, or clip.
:::

:::key Pruning
Remove small weights, train again, repeat. Only removed neurons or a sparse format save memory and time.
:::

:::key Distillation
Train the student on softened probabilities of the teacher. It helps most with few labels and many unlabelled examples.
:::

:::key Look beyond the average
Compare the small and the large model for each class and group. Rare cases suffer first.
:::

## Exam practice

**Short questions**

1. *Weights lie between −2.54 and 1.9. Find the scale for 8 bits with zero point 0 and whole numbers from −127 to 127. What is stored for 0.5?* (3 marks)

   **Model answer:** *S* = 2.54/127 = 0.02. The stored number is round(0.5/0.02) = 25. It is turned back into exactly 0.5.

2. *Why must the number 0 be represented without an error?* (2 marks)

   **Model answer:** Padding and ReLU produce a very large number of zeros. A small error in each of them would have the same sign everywhere and would add up in the sums.

3. *A network has 90% zeros after pruning, but its file and its speed are unchanged. Explain.* (3 marks)

   **Model answer:** Zeros are stored and multiplied like other numbers in a dense matrix. To gain something, one needs a sparse format with hardware or software that uses it, or structured pruning that makes the matrices smaller.

4. *What does a higher temperature do to the teacher's probabilities, and why is that useful?* (3 marks)

   **Model answer:** It makes them more even. Small probabilities of wrong classes become visible. They tell the student which classes resemble each other, which a plain label does not.

**Long questions**

5. *A quantised model reaches 90% with one scale for each layer and 97% with one for each neuron. The original has 97.5%. Explain the difference, and name two more methods in case the hardware allows only one scale for each layer.* (10 marks)

   **Model answer:** The scale of a group is set by its largest absolute value. If the neurons of a layer have very different ranges, one large neuron sets a large step for all. Neurons with small weights are then stored with only a few different values, and their relative error is large. With a scale for each neuron, each uses the full range from −127 to 127. If only one scale is possible: first, make the ranges equal before quantising. In a ReLU network, the incoming weights of a neuron can be multiplied by a positive factor and the outgoing ones divided by it, without changing the function. Choose the factors so that all ranges become similar. Second, quantisation-aware training: the network learns weights that survive the rounding. A third method is clipping of single outliers, or choosing the whole numbers so that the output error of the layer is small, as GPTQ does. Each version must be tested on data that were not used for choosing.

6. *A clinic has an accurate model with 400 MB for skin pictures. It must run on a phone with a limit of 40 MB. Describe a plan with all three methods, the comparisons and the safety checks.* (12 marks)

   **Model answer:** The factor is 10. Quantising 32-bit weights to 8 bits gives about 100 MB, so a smaller design is needed as well. First train a student with about 35 million weights, which needs 35 MB in 8 bits. Use the large model as teacher on the labelled pictures and on many unlabelled ones, with a temperature chosen on validation data. As a comparison, train the same student on labels alone. Try structured pruning of the large model down to the same size as a second candidate. Then quantise with one scale for each channel, and calibrate with pictures of all skin tones, cameras and light conditions. If quality falls, use quantisation-aware training. Checks: sensitivity and specificity for each disease, and for each skin tone, age group and camera, with the number of cases. List the pictures on which the small and the large model disagree, and let a specialist look at them. Measure time, memory and heat on the real phone. Test the final quantised file, not the model before the conversion. Decide the lowest acceptable sensitivity for each group before looking at the results.

## Sources

- [S912] Jacob and others, "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", 2017
- [S913] Frantar and others, "GPTQ", 2023
- [S914] Han and others, "Learning both Weights and Connections for Efficient Neural Networks", 2015
- [S915] Zhu and Gupta, "To prune, or not to prune", 2017
- [S916] Frankle and Carbin, "The Lottery Ticket Hypothesis", 2019
- [S917] Hinton, Vinyals and Dean, "Distilling the Knowledge in a Neural Network", 2015
- [S918] Hooker and others, "What Do Compressed Deep Neural Networks Forget?", 2019
- [S919] torchao, README of the project, 2026
- [S920] PyTorch 2.16, documentation and source of torch.nn.utils.prune and torch.ao.quantization
- [S923] Kwon and others, "Efficient Memory Management for Large Language Model Serving with PagedAttention", 2023

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
