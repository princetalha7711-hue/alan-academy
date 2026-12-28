# Topic 3: LSTM and GRU

## What you will learn

By the end of this topic you can:

- explain a gate as a learned, soft switch, and calculate one step of an LSTM and a GRU by hand
- show with the cell equation why a gated memory can keep a gradient alive, and when it does not
- rebuild both cells in code and match PyTorch number for number
- set the forget bias, and measure what it does to long memory
- train on sequences of different lengths without letting the padding into the result

**What you need first:** Topic 2, above all the product of factors that makes gradients vanish. Also the sigmoid and tanh functions (Module 1, Topic 4).

## The idea in plain words

A plain recurrent network rewrites its whole memory at every step. It is like a whiteboard that is wiped and written again each minute. A fact survives only if it is copied correctly every single time.

A **gated** network adds switches. For each place in its memory, it can decide at each step: keep this, erase this, write something new here, show this to the outside. The switches are called **gates**. Their settings are not programmed. They are computed from the current input and state, with weights that are learned.

**An everyday comparison.** Think of a hotel safe with many small boxes. For each box, a clerk decides whether the content stays, whether something is added, and whether the guest may see it now. A box that nobody touches keeps its content for months.

**Where the comparison stops being true.** A box is open or closed. A gate is a number between 0 and 1, so it can be "open by 30%". That is needed for learning: a hard switch has no useful slope, and gradient descent could not adjust it. It also means that a box is never *completely* locked. A little is lost at every step.

## Formal definition

:::definition Gate
A **gate** is a vector of numbers between 0 and 1, computed by a sigmoid from the current input and the previous hidden state. It is multiplied **entry by entry** with another vector and so decides how much of each entry passes.
:::

:::definition Long short-term memory (LSTM)
An **LSTM** is a recurrent layer with two states: the **cell state** **c**, which stores information, and the **hidden state** **h**, which is passed on to the outside. Three gates control forgetting, writing and showing.
:::

:::formula The LSTM step
**fₜ = σ(W_f xₜ + U_f hₜ₋₁ + b_f)**  (forget gate)

**iₜ = σ(W_i xₜ + U_i hₜ₋₁ + b_i)**  (input gate)

**oₜ = σ(W_o xₜ + U_o hₜ₋₁ + b_o)**  (output gate)

**gₜ = tanh(W_g xₜ + U_g hₜ₋₁ + b_g)**  (new content)

**cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ**

**hₜ = oₜ ⊙ tanh(cₜ)**

- σ: the sigmoid function; ⊙: multiplication entry by entry
- **xₜ**: the input at step *t*; **hₜ₋₁**, **cₜ₋₁**: the two states from the step before
- **W**, **U**, **b** with an index: separate weights and biases for each gate and for the content
:::

:::definition Gated recurrent unit (GRU)
A **GRU** is a recurrent layer with a single state and two gates. The **update gate** decides how much of the old state is kept. The **reset gate** decides how much of the old state is used for the new content.
:::

:::formula The GRU step
**rₜ = σ(W_r xₜ + U_r hₜ₋₁ + b_r)**  (reset gate)

**zₜ = σ(W_z xₜ + U_z hₜ₋₁ + b_z)**  (update gate)

**nₜ = tanh(W_n xₜ + U_n (rₜ ⊙ hₜ₋₁) + b_n)**  (new content)

**hₜ = zₜ ⊙ hₜ₋₁ + (1 − zₜ) ⊙ nₜ**

- **hₜ**: the only state, memory and output in one
- zₜ near 1: keep the old state; zₜ near 0: replace it
- the other symbols are the same as for the LSTM
:::

The equations follow *Dive into Deep Learning* [S617] [S618]. PyTorch uses the same ones, with one small difference in the GRU that is explained below [S626] [S627].

:::warning The update gate can be written the other way round
In this course, as in PyTorch, z = 1 means **keep**. The formula works just as well with z and 1 − z exchanged. Always check which version a text uses before you compare gate values.
:::

## How it works

### Gates

Look at one entry of the memory. The gate value 0.9 lets 90% pass, 0 lets nothing pass. Each entry has its own gate value, so one entry can be kept for a long time while its neighbour is overwritten.

Why sigmoid for the gates and tanh for the content? A share must lie between 0 and 1, and that is what the sigmoid gives. Content must be able to push a value up **or** down, so it needs both signs, and tanh gives −1 to 1.

A gate sees only xₜ and hₜ₋₁. It cannot look ahead. So the network must decide **now** whether something will be useful later.

### LSTM cell

![Diagram of an LSTM cell. The cell state c runs along the top as a straight line. On it there are only two operations: a multiplication by the forget gate f, and an addition of the input gate i times the new content g. Below, the old hidden state and the input feed four boxes: f, i, g and o. The output gate o multiplies tanh of the cell state and gives the new hidden state.](images/topic-3-lstm.svg)

*What to notice: the top line has no weight matrix and no tanh on it. The memory is only scaled and added to.*

**One step by hand.** Take one unit with the old cell state c = 2. The gates and the content have already been computed: f = 0.9, i = 0.5, g = −0.4, o = 0.6.

1. Keep a part of the old: 0.9 × 2 = 1.8.
2. Write a part of the new: 0.5 × (−0.4) = −0.2.
3. New cell state: 1.8 − 0.2 = **1.6**.
4. Show a part: 0.6 × tanh(1.6) = 0.6 × 0.922 = **0.553**.

The cell state may be larger than 1. The hidden state may not, because of the tanh.

**Why the gradient survives.** In Topic 2, each step back multiplied the gradient by Dₜ U. Look at the direct way through the cell state instead, and treat the gate values as fixed:

:::formula The direct path through the cell
**∂cₜ / ∂cₜ₋ₖ = fₜ · fₜ₋₁ · … · fₜ₋ₖ₊₁**  (for each entry, along the direct path)

- fₜ: the value of the forget gate for this entry at step *t*
- *k*: the number of steps
:::

No weight matrix appears, and no slope of tanh. If the forget gate stays near 1, the product stays near 1. Because no gate is above 1, this path cannot explode either [S617].

The same product tells you how long a **value** survives. The **half-life** is the number of steps after which half is left: ln 0.5 / ln f.

| Forget gate f | Half-life in steps |
|---|---|
| 0.5 | 1 |
| 0.9 | about 7 |
| 0.99 | about 69 |
| 0.999 | about 693 |

**Three limits you should know.**

- It is a **possibility**, not a promise. The path is open only while f stays near 1 [S617].
- There are other paths, through hₜ₋₁ and the gates. They contain weight matrices, and on them gradients can still explode. So clipping stays useful.
- A new LSTM starts with biases near 0. Then the forget gates are near σ(0) = 0.5, and after 20 steps 0.5²⁰, about one millionth, is left. **An LSTM does not begin with a long memory.** You can give it one: start the bias of the forget gate at a positive value. With a bias of 5, σ(5) = 0.993 and the half-life is about 100 steps [S617].

This detail matters in practice. A search over more than ten thousand recurrent designs reported that a forget bias of 1 closes the gap between the LSTM and the GRU [S620].

![Line graph of accuracy against sequences of 5, 10, 20 and 40 steps. All four networks reach 100% at 5 and 10 steps. At 20 steps the GRU has 100%, the plain network 90% and the LSTM with standard start about 60%. At 40 steps these three are at about 50%, which is guessing. The LSTM with forget bias 3 stays at 100% everywhere.](images/topic-3-recall.svg)

*What to notice: with its standard start, the LSTM does worse here than the plain network. One changed starting value makes it the best of the four. Each point is the average of five random starts with 400 training steps each. Every single run ended near 100% or near 50%: at 20 steps, the plain network succeeded in 4 of 5 runs and the standard LSTM in 1 of 5.*

**A little history.** The first LSTM had no forget gate. On an endless stream its cell state could grow without limit and break the network. The forget gate was added so that the cell can learn when to empty itself [S619]. A later study of **5,400** training runs compared eight variants of the LSTM. None was clearly better than the standard one, and the forget gate and the output activation were its most important parts [S621].

### GRU cell

The GRU saves one gate and one state. It joins forgetting and writing: whatever share is kept, the rest is replaced.

![Two diagrams side by side. The LSTM has two states, c and h, and three gates: forget, input and output. Forgetting and writing are separate. The GRU has one state h and two gates: reset and update. Its new state is z times the old state plus one minus z times the new content.](images/topic-3-compare.svg)

*What to notice: in the GRU the two shares always add up to 1. In the LSTM they are free, so it can keep everything **and** add something.*

**One step by hand.** One unit with the old state h = 0.5, update gate z = 0.8 and new content n = −0.5. The new state is 0.8 × 0.5 + 0.2 × (−0.5) = 0.4 − 0.1 = **0.3**.

What does the reset gate do? With r near 0, the new content ignores the past and depends only on the input. This helps when a new topic begins.

**The small difference in PyTorch.** The formula above multiplies the state by **r** first and then by the matrix. PyTorch multiplies by the matrix first and by **r** afterwards: r ⊙ (U_n h + b). Its documentation says that this is done on purpose, for speed [S627]. So weights copied from a program that uses the other order will not give the same results.

**What follows from the shared share.** An LSTM can count: keep all (f = 1) and add 1 (i = 1) at each step, and the cell state goes 1, 2, 3. A GRU state is a mixture of values between −1 and 1, so starting from zeros it always stays in that range. It cannot count in this simple way.

**Which one should you choose?**

| | Plain | GRU | LSTM |
|---|---|---|---|
| States | h | h | h and c |
| Gates | 0 | 2 | 3 |
| Weights, compared with plain | 1 × | 3 × | 4 × |
| Memory can grow beyond 1 | no | no | yes |

One comparison on music and speech found that both gated types beat the plain tanh network, and that the GRU was comparable to the LSTM [S622]. No type wins everywhere. Train both with the same care, and take the smaller one if the results are equal. If the sequences are short, start with the plain network as a baseline.

**Where gates do not help.** A gated network still reads one step after another. Step 1,000 has to wait for step 999, so a graphics card cannot work on all steps at once. And everything the network knows about the past must fit into one state of fixed size. Topic 5 looks at the second problem, and Module 7 at both.

## Examples

:::example 1. Simple: counting weights
Input size 10, hidden size 20. A plain layer with one bias vector has 200 + 400 + 20 = 620 numbers. The GRU has three such sets, **1,860**, and the LSTM four, **2,480**. PyTorch keeps two bias vectors in each set and reports 1,920 and 2,560.
:::

:::example 2. In between: how large must the forget gate be?
A fact should keep at least half of its strength over 200 steps. You need f²⁰⁰ ≥ 0.5, so f ≥ 0.5^(1/200) = **0.9965**. The sigmoid gives this at an input of ln(0.9965 / 0.0035) ≈ 5.7. So a bias of 1 gives long memory only if training pushes the gate much further up.
:::

:::example 3. In between: a gate that protects a value
The cell holds c = 1. At one step a loud but useless input arrives, with the content g = −0.9. If i = 0.02 and f = 0.99, the new value is 0.99 − 0.018 = **0.972**. The noise hardly touched it. A plain network has no way to say "not now".
:::

:::example 4. Realistic: choosing for a small device
A sensor on a machine sends 6 values each second. You want a warning from the last 60 seconds and have room for 5,000 weights. With H = 32, PyTorch counts 4 × (6·32 + 32² + 2·32) = 5,120 for the LSTM, which is too many, and 3 × 1,280 = 3,840 for the GRU. A GRU with H = 32 fits, and so does an LSTM with H = 31. The honest next step is to train both, give the memory gates a positive starting bias, and compare them with a simple rule such as "warn above a limit".
:::

## Real-world use

:::realworld Tech: translation
Google's translation system of 2016 used deep LSTM networks, **8** layers to read and **8** layers to write, together with attention (Topic 5). In a comparison by people on simple single sentences, it made on average **60%** fewer translation errors than the older system, which put sentences together from stored short phrases [S625]. These are the company's own figures.
:::

:::realworld Medicine: values from an intensive care ward
Heart rate, blood pressure and laboratory values arrive often, but not at regular times. Researchers trained a simple LSTM on **13** such measurements to recognise **128** diagnoses, where one patient can have several. It did better than several strong baselines, among them a network that was given summaries made by hand [S671]. A result on old records is not yet a tool for a ward. It must first be tested on later patients and in other hospitals.
:::

:::realworld Business: the clicks of one visit
Many shops know nothing about a visitor except the clicks of this one visit. A study used a recurrent network on such short sequences to suggest the next items. Its authors report clear gains over methods in common use, on two datasets [S672]. The visits have very different lengths, so padding must be kept out, for example with the packing shown in the code below.
:::

:::realworld Research: do we need all the parts?
One study compared eight LSTM variants on speech, handwriting and music. Each variant was tuned separately, which took about **15 years** of processor time in total [S621]. This is a good model for your own work: tune each version with the same care, and report it when nothing gets better.
:::

## Code

The code ran with PyTorch 2.16 on a CPU.

### Rebuild both cells

PyTorch stores all sets of weights in one matrix. For the LSTM the order of the blocks is i, f, g, o [S626]. For the GRU it is r, z, n [S627].

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def lstm_by_hand(net, x):
    W, U = net.weight_ih_l0, net.weight_hh_l0
    b = net.bias_ih_l0 + net.bias_hh_l0
    h = c = torch.zeros(x.shape[0], net.hidden_size)
    for t in range(x.shape[1]):
        i, f, g, o = (x[:, t] @ W.T + h @ U.T + b).chunk(4, dim=1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()
    return h, c

def gru_by_hand(net, x):
    h = torch.zeros(x.shape[0], net.hidden_size)
    for t in range(x.shape[1]):
        r1, z1, n1 = (x[:, t] @ net.weight_ih_l0.T + net.bias_ih_l0).chunk(3, dim=1)
        r2, z2, n2 = (h @ net.weight_hh_l0.T + net.bias_hh_l0).chunk(3, dim=1)
        r, z = (r1 + r2).sigmoid(), (z1 + z2).sigmoid()
        n = torch.tanh(n1 + r * n2)
        h = z * h + (1 - z) * n
    return h

torch.manual_seed(0)
x = torch.randn(2, 7, 4)
lstm, gru = nn.LSTM(4, 5, batch_first=True), nn.GRU(4, 5, batch_first=True)
out, (h, c) = lstm(x)
mine = lstm_by_hand(lstm, x)
print("LSTM h and c agree:", torch.allclose(h[0], mine[0], atol=1e-6), torch.allclose(c[0], mine[1], atol=1e-6))
print("GRU agrees:", torch.allclose(gru(x)[1][0], gru_by_hand(gru, x), atol=1e-6))
```

Output:

```text
LSTM h and c agree: True True
GRU agrees: True
```

- `chunk(4, dim=1)` cuts the result of one large product into the four parts.
- `n1 + r * n2` is the PyTorch order: the matrix first, then the reset gate.
- An LSTM returns `out, (h, c)`. A GRU returns `out, h`.

### The settings of nn.LSTM and nn.GRU

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `input_size`, `hidden_size` | Sizes of xₜ and of the state | must be given | Weights grow with H² |
| `num_layers` | Stacked layers | 1 | Layer 2 reads the hidden states of layer 1 |
| `bias` | Use bias vectors | `True` | Without them you cannot set a forget bias |
| `batch_first` | Input as (batch, steps, features) | `False` | Does not change the order of the axes in h and c |
| `dropout` | Dropout between stacked layers | 0.0 | No effect with a single layer |
| `bidirectional` | Read in both directions | `False` | 2H output features, twice the weights |
| `proj_size` (LSTM only) | Makes h smaller than c by one more matrix | 0 | Fewer weights with a large cell state |

Source: [S626] and [S627].

```python
x = torch.randn(8, 20, 10)
for name, net in [("RNN", nn.RNN(10, 20, batch_first=True)), ("GRU", nn.GRU(10, 20, batch_first=True)),
                  ("LSTM", nn.LSTM(10, 20, batch_first=True)),
                  ("LSTM, 2 layers", nn.LSTM(10, 20, num_layers=2, batch_first=True)),
                  ("LSTM, bidirectional", nn.LSTM(10, 20, bidirectional=True, batch_first=True)),
                  ("LSTM, proj_size=5", nn.LSTM(10, 20, proj_size=5, batch_first=True))]:
    n = sum(p.numel() for p in net.parameters())
    print(f"{name:20s} output {tuple(net(x)[0].shape)}  parameters {n}")
```

Output:

```text
RNN                  output (8, 20, 20)  parameters 640
GRU                  output (8, 20, 20)  parameters 1920
LSTM                 output (8, 20, 20)  parameters 2560
LSTM, 2 layers       output (8, 20, 20)  parameters 5920
LSTM, bidirectional  output (8, 20, 40)  parameters 5120
LSTM, proj_size=5    output (8, 20, 5)  parameters 1460
```

### A test for long memory

The first input shows +1 or −1, together with a mark. After that comes only noise. At the last step the network must say which sign it saw. So the distance to be remembered is under our control.

```python
def batch(n, T, gen):
    x = torch.zeros(n, T, 2)
    x[:, :, 0] = 0.3 * torch.randn(n, T, generator=gen)
    y = torch.randint(0, 2, (n,), generator=gen)
    x[:, 0, 0], x[:, 0, 1] = 2.0 * y - 1, 1.0
    return x, y

def set_forget_bias(net, value):
    H = net.hidden_size
    with torch.no_grad():
        net.bias_ih_l0[H:2 * H] = value
        net.bias_hh_l0[H:2 * H] = 0.0

def recall(kind, T, bias=None, seed=0, steps=400, H=32):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net, out = getattr(nn, kind)(2, H, batch_first=True), nn.Linear(H, 2)
    if bias is not None:
        set_forget_bias(net, bias)
    params = [*net.parameters(), *out.parameters()]
    opt = torch.optim.Adam(params, lr=3e-3)
    for _ in range(steps):
        x, y = batch(64, T, gen)
        loss = F.cross_entropy(out(net(x)[0][:, -1]), y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    x, y = batch(1000, T, gen)
    with torch.no_grad():
        return (out(net(x)[0][:, -1]).argmax(1) == y).float().mean().item()

for kind in ("RNN", "GRU", "LSTM"):
    print(f"T = 20, {kind:4s}", [round(recall(kind, 20, seed=s), 2) for s in range(3)])
```

Output:

```text
T = 20, RNN  [0.5, 1.0, 1.0]
T = 20, GRU  [1.0, 1.0, 1.0]
T = 20, LSTM [0.5, 0.53, 1.0]
```

Each number is one random start, and a value near 0.5 is guessing. The result is nearly all or nothing, so a single run would tell you very little. The standard LSTM fails most often. The equations say what to try:

```python
for bias in (0.0, 1.0, 3.0):
    acc = [round(recall("LSTM", 40, bias, seed), 2) for seed in (0, 1)]
    start = torch.sigmoid(torch.tensor(bias)).item()
    print(f"T = 40, forget bias {bias}: gate starts near {start:.2f}, 40 steps keep {start ** 40:.1e}, accuracy {acc}")
```

Output:

```text
T = 40, forget bias 0.0: gate starts near 0.50, 40 steps keep 9.1e-13, accuracy [0.48, 0.52]
T = 40, forget bias 1.0: gate starts near 0.73, 40 steps keep 3.6e-06, accuracy [0.48, 1.0]
T = 40, forget bias 3.0: gate starts near 0.95, 40 steps keep 1.4e-01, accuracy [1.0, 1.0]
```

- With the bias 1 the result depends on the random start. With 3 both starts work.
- PyTorch **adds** its two bias vectors. We set one part and put the other to zero. If you wrote 3 into both, the real bias would be 6.

:::warning One task is not a verdict
This test needs memory and nothing else. A strong forget bias fits it perfectly. Where old facts must be dropped quickly, it may be less useful. Treat the bias as a setting, and try 0, 1 and 3.
:::

### Look inside a cell

We set the weights of a single LSTM unit by hand, so that it stores a value when a mark arrives and keeps it. Input 0 is the value, input 1 the mark.

```python
cell = nn.LSTMCell(2, 1)
with torch.no_grad():
    for p in cell.parameters():
        p.zero_()
    cell.weight_ih[0, 1], cell.bias_ih[0] = 20.0, -10.0    # input gate: open only at a mark
    cell.weight_ih[1, 1], cell.bias_ih[1] = -20.0, 10.0    # forget gate: empty the cell at a mark
    cell.weight_ih[2, 0] = 1.0                             # content: tanh of the value
    cell.bias_ih[3] = 10.0                                 # output gate: always open

values = [0.3, 1.5, -2.0, 0.8, -0.9, -1.0, 0.4, 2.0]
marks = [0, 1, 0, 0, 0, 1, 0, 0]
h = c = torch.zeros(1, 1)
for v, m in zip(values, marks):
    h, c = cell(torch.tensor([[v, float(m)]]), (h, c))
    print(f"value {v:5.1f}  mark {m}  cell {c.item():6.3f}")
```

Output:

```text
value   0.3  mark 0  cell  0.000
value   1.5  mark 1  cell  0.905
value  -2.0  mark 0  cell  0.905
value   0.8  mark 0  cell  0.905
value  -0.9  mark 0  cell  0.905
value  -1.0  mark 1  cell -0.762
value   0.4  mark 0  cell -0.761
value   2.0  mark 0  cell -0.761
```

![Three stacked graphs over eight steps. Top: the input values, with marks at steps 2 and 6. Middle: the input gate is 1 only at the marks, and the forget gate is 0 only at the marks. Bottom: the cell state is 0.905 from step 2 to 5 and minus 0.762 from step 6 on.](images/topic-3-latch.svg)

*What to notice: between the marks the cell does not move, although the input jumps up and down.*

The cell stores tanh(1.5) = 0.905 and later tanh(−1) = −0.762. A trained network finds softer versions of such switches by itself.

### Sequences of different lengths

Padding fills short sequences with zeros. The network reads the zeros too, and its last state changes. **Packing** tells PyTorch the real lengths.

```python
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

torch.manual_seed(0)
seqs = [torch.randn(n, 4) for n in (3, 7, 5)]
lengths = torch.tensor([len(s) for s in seqs])
padded = pad_sequence(seqs, batch_first=True)
packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)

_, (h_alone, _) = lstm(seqs[0][None])
_, (h_padded, _) = lstm(padded)
out, (h_packed, _) = lstm(packed)
print("padded shape", tuple(padded.shape))
print("without packing, right state:", torch.allclose(h_padded[0, 0], h_alone[0, 0], atol=1e-6))
print("with packing, right state:   ", torch.allclose(h_packed[0, 0], h_alone[0, 0], atol=1e-6))
print("back to a table:", tuple(pad_packed_sequence(out, batch_first=True)[0].shape))
```

Output:

```text
padded shape (3, 7, 4)
without packing, right state: False
with packing, right state:    True
back to a table: (3, 7, 5)
```

| Setting of `pack_padded_sequence` | Meaning | Default |
|---|---|---|
| `lengths` | Real length of each sequence, on the CPU | must be given |
| `batch_first` | Input as (batch, steps, features) | `False` |
| `enforce_sorted` | Expect the longest sequence first | `True` |

With `enforce_sorted=False`, PyTorch sorts for you and puts the results back in your order [S628].

### Real data: digits read row by row

We give the 8 × 8 handwritten digits [S9] to the three networks, one row of 8 pixels at each step. So a sequence has only 8 steps.

```python
from sklearn.datasets import load_digits

d = load_digits()
X, y = torch.tensor(d.images, dtype=torch.float32) / 16, torch.tensor(d.target)

def digits(kind, seed, H=48, epochs=12):
    torch.manual_seed(seed)
    net, out = getattr(nn, kind)(8, H, batch_first=True), nn.Linear(H, 10)
    params = [*net.parameters(), *out.parameters()]
    opt = torch.optim.Adam(params, lr=5e-3)
    for _ in range(epochs):
        for b in torch.randperm(1200).split(64):
            loss = F.cross_entropy(out(net(X[b])[0][:, -1]), y[b])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    with torch.no_grad():
        return (out(net(X[1200:])[0][:, -1]).argmax(1) == y[1200:]).float().mean().item()

for kind in ("RNN", "GRU", "LSTM"):
    acc = [digits(kind, s) for s in range(3)]
    print(f"{kind:5s}", [f"{a:.1%}" for a in acc], f"mean {sum(acc) / 3:.1%}")
```

Output:

```text
RNN   ['90.8%', '87.9%', '90.3%'] mean 89.7%
GRU   ['89.4%', '90.8%', '88.6%'] mean 89.6%
LSTM  ['86.6%', '86.6%', '87.8%'] mean 87.0%
```

The gates bring nothing here. With 8 steps there is no long distance to bridge, and the LSTM is even a little behind after the same 12 epochs, although it has the most weights. With more epochs the order might change. The point is that you must measure, and that "more advanced" is not a reason.

### Common errors and how to fix them

```python
out, h = nn.LSTM(4, 5, batch_first=True)(torch.randn(2, 7, 4))
h.shape  # error
```

Output:

```text
AttributeError: 'tuple' object has no attribute 'shape'
```

An LSTM returns a **pair** of states. Write `out, (h, c) = …`. This is the usual error when a GRU is replaced by an LSTM.

```python
nn.LSTM(4, 5, batch_first=True)(torch.randn(2, 7, 4), torch.zeros(1, 2, 5))  # error
```

Output:

```text
IndexError: index 1 is out of bounds for dimension 0 with size 1
```

It also wants a pair at the input: `(h0, c0)`.

```python
pack_padded_sequence(padded, lengths, batch_first=True)  # error
```

Output:

```text
RuntimeError: `lengths` array must be sorted in decreasing order when `enforce_sorted` is True. You can pass `enforce_sorted=False` to pack_padded_sequence and/or pack_sequence to sidestep this requirement if you do not need ONNX exportability.
```

The sequences are not sorted by length. Add `enforce_sorted=False`.

### Practice examples

**Practice 1.** Check the two steps worked by hand.

```python
c = 0.9 * 2 + 0.5 * -0.4
print("LSTM: c =", round(c, 3), " h =", round(0.6 * torch.tanh(torch.tensor(c)).item(), 3))
print("GRU: h =", round(0.8 * 0.5 + 0.2 * -0.5, 3))
```

Output:

```text
LSTM: c = 1.6  h = 0.553
GRU: h = 0.3
```

**Practice 2.** Make a table of half-lives for several forget biases.

```python
import math
for bias in (0, 1, 3, 5):
    f = 1 / (1 + math.exp(-bias))
    print(f"bias {bias}: f = {f:.4f}, half-life {math.log(0.5) / math.log(f):6.1f} steps")
```

Output:

```text
bias 0: f = 0.5000, half-life    1.0 steps
bias 1: f = 0.7311, half-life    2.2 steps
bias 3: f = 0.9526, half-life   14.3 steps
bias 5: f = 0.9933, half-life  103.2 steps
```

**Practice 3.** The memory gate of the GRU is its update gate, block 1 of r, z, n. It lies at the same place H to 2H as the forget gate of the LSTM, so our function works for it too. Does a positive bias help the GRU at 40 steps?

```python
print("standard start:", round(recall("GRU", 40), 2), " update bias 3:", round(recall("GRU", 40, 3.0), 2))
```

Output:

```text
standard start: 0.48  update bias 3: 1.0
```

**Practice 4.** Measure how much of the gradient reaches the first cell state after 30 steps, for three forget biases.

```python
for bias in (0.0, 3.0, 5.0):
    torch.manual_seed(0)
    net = nn.LSTM(2, 16, batch_first=True)
    set_forget_bias(net, bias)
    c0 = torch.zeros(1, 1, 16, requires_grad=True)
    _, (h, c) = net(torch.randn(1, 30, 2), (torch.zeros(1, 1, 16), c0))
    c.sum().backward()
    print(f"bias {bias}: mean gradient {c0.grad.abs().mean().item():.1e}, direct path alone {torch.sigmoid(torch.tensor(bias)).item() ** 30:.1e}")
```

Output:

```text
bias 0.0: mean gradient 3.3e-07, direct path alone 9.3e-10
bias 3.0: mean gradient 1.6e+00, direct path alone 2.3e-01
bias 5.0: mean gradient 3.8e+00, direct path alone 8.2e-01
```

With the bias 0, less than a millionth of the gradient arrives. With 3 and 5 it arrives in full strength. The measured values are larger than the direct path alone, because the other paths, through h and the gates, add their part. A mean above 1 also shows that nothing stops these paths from growing.

**Practice 5.** For a bidirectional layer, the summary of a sequence is made of the last forward state and the last backward state. Where are they in the output?

```python
bi = nn.LSTM(4, 5, bidirectional=True, batch_first=True)
out, (h, c) = bi(torch.randn(2, 7, 4))
print("forward: last step, first half: ", torch.equal(out[:, -1, :5], h[0]))
print("backward: first step, second half:", torch.equal(out[:, 0, 5:], h[1]))
summary = torch.cat([h[0], h[1]], dim=1)
print(tuple(summary.shape))
```

Output:

```text
forward: last step, first half:  True
backward: first step, second half: True
(2, 10)
```

So `out[:, -1]` is the wrong summary here: its backward half has read only the last token.

## Common mistakes

:::warning Believing that an LSTM has long memory by itself
With the standard start, half of the cell state is lost at each step. Set the forget bias, and test the memory at the distance you need.
:::

:::warning Mixing up c and h
The cell state **c** is the store. The hidden state **h** is what the next layer and the output see. For a classifier, use **h**.
:::

:::warning Passing on only one state
If you read a long stream in pieces, pass on **both** h and c, and detach both.
:::

:::warning Ignoring the padding
Without packing, the last state of a short sequence has read zeros. No error appears, and the accuracy is just a little worse.
:::

:::warning Comparing cells with the same H
With equal H, an LSTM has four times the weights of a plain layer. For a fair comparison, make the numbers of weights similar, or tune H for each type.
:::

## Key points

:::key Gates
A gate is a sigmoid output between 0 and 1, multiplied entry by entry. It is soft, so it can be learned.
:::

:::key LSTM
cₜ = f ⊙ cₜ₋₁ + i ⊙ g and hₜ = o ⊙ tanh(cₜ). The memory is scaled and added to, not rewritten.
:::

:::key GRU
hₜ = z ⊙ hₜ₋₁ + (1 − z) ⊙ n. One state, two gates, three quarters of the weights of an LSTM.
:::

:::key The gradient path
Along the direct path the gradient is multiplied by the forget gates only. Near 1 it survives, near 0.5 it is gone after a few steps.
:::

:::key Practical defaults
Try a positive forget bias, clip the gradient, pack sequences of different lengths, and compare with a simple baseline.
:::

## Exam practice

**Short questions**

1. *Why do gates use the sigmoid and not tanh?* (2 marks)

   **Model answer:** A gate gives the share that may pass, so it must lie between 0 and 1. Tanh also gives negative values, which would turn the sign of the memory around.

2. *c = 3, f = 0.5, i = 1, g = 0.8, o = 0.5. Find the new cell state and hidden state. (tanh(2.3) = 0.980)* (3 marks)

   **Model answer:** The cell state is 0.5 × 3 + 1 × 0.8 = 2.3. The hidden state is 0.5 × tanh(2.3) = 0.490.

3. *A PyTorch GRU has input size 6 and hidden size 8. How many parameters does it have?* (2 marks)

   **Model answer:** One set has 8 × 6 + 8 × 8 + 2 × 8 = 128 numbers. Three sets give 384.

4. *What is the half-life of a cell value with a constant forget gate of 0.95 and a closed input gate?* (2 marks)

   **Model answer:** ln 0.5 / ln 0.95 = 0.693 / 0.0513 ≈ 13.5 steps.

**Long questions**

5. *Compare the gradient over k steps in a plain recurrent network with the gradient along the cell state of an LSTM. Explain why the LSTM can keep it, when it still fails, and which starting value helps.* (12 marks)

   **Model answer:** In the plain network the gradient is a product of *k* factors Dₜ U. Each contains the slopes of tanh, at most 1, and the same matrix **U**. The product vanishes if ‖U‖ < 1 and may explode if ‖U‖ > 1. In the LSTM, cₜ = f ⊙ cₜ₋₁ + i ⊙ g. Along the direct path, with the gates treated as fixed, each step multiplies by the forget gate only. There is no matrix and no slope. With f near 1 the product stays near 1, and as f is never above 1, this path cannot explode. The LSTM still fails if the forget gates are clearly below 1. At a standard start they are near 0.5, and after 20 steps only about 0.5²⁰ ≈ 10⁻⁶ remains, so training gets no signal that would open the gates. The other paths through h and the gates contain matrices and can explode, so clipping is still used. A positive starting bias for the forget gate helps: a bias of 3 gives f ≈ 0.95 and a bias of 5 gives f ≈ 0.993. The gradient then exists from the beginning, and training can lower the gates where forgetting is useful.

6. *A colleague reports: "Our LSTM (H = 128) beats the plain recurrent network (H = 128) by 0.4 percentage points on texts of 10 words, so gates are better." Name four weaknesses of this claim, and describe a better experiment.* (12 marks)

   **Model answer:** First, the LSTM has four times as many weights, so size and gates are mixed. Second, with 10 words there is little need for long memory, so the test does not examine what gates are for. Third, a difference of 0.4 points may be chance: one run per model says nothing about the spread between random starts. Fourth, we do not know whether both models were tuned with equal care, for example the learning rate and the forget bias. A better experiment: choose H so that the numbers of weights are similar. Include a GRU and a very simple baseline, such as the average of word vectors. Tune each model with the same number of trials on validation data. Train each with at least five seeds, and report the mean and the spread on the test data. Split the test results by length, or add a test with a known distance, to see whether the advantage grows with the distance. Also report training time and memory, since a small gain may not be worth the cost.

## Sources

- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S617] *Dive into Deep Learning*, section 12.1, gated recurrent networks
- [S618] *Dive into Deep Learning*, section 12.1.3, gated recurrent units
- [S619] Gers, Schmidhuber and Cummins, learning to forget, 2000
- [S620] Jozefowicz, Zaremba and Sutskever, exploring recurrent designs, 2015
- [S621] Greff and others, a search space odyssey, 2015
- [S622] Chung and others, comparing gated units, 2014
- [S625] Wu and others, Google's translation system, 2016
- [S626] PyTorch 2.16, documentation text of `torch.nn.LSTM`
- [S627] PyTorch 2.16, documentation text of `torch.nn.GRU`
- [S628] PyTorch 2.16, documentation text of `pack_padded_sequence`
- [S671] Lipton, Kale, Elkan and Wetzel, LSTM for diagnoses, 2015
- [S672] Hidasi and others, recurrent networks for short visits, 2015

Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
