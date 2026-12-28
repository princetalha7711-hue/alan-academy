# Topic 2: Recurrent networks

## What you will learn

By the end of this topic you can:

- calculate a hidden state by hand, step by step, and build a recurrent layer in code
- train a small language model and judge it with perplexity and with a targeted test
- derive the gradient through time for a small network, and explain truncation
- show with one line of mathematics why gradients through time vanish or explode
- use gradient clipping correctly, and say what it cannot repair

**What you need first:** embeddings (Topic 1), the chain rule and backpropagation (Module 2, Topics 2 and 4), and vanishing and exploding signals (Module 4, Topic 3).

## The idea in plain words

The classifier in Topic 1 averaged its word vectors, so "good, not bad" and "bad, not good" looked the same. Order was lost. Another idea would be to join all word vectors into one long input. But then the network accepts only one length, and it must learn the word "not" again at every position.

A **recurrent network** reads one token at a time and keeps a memory, a vector called the **hidden state**. At each step it combines the new token with the memory and writes a new memory. The same weights do this at every step, so the network can read 5 tokens or 5,000.

**An everyday comparison.** Think of a night nurse who writes one short handover note. Each hour the nurse reads the old note, looks at the patient, and writes a new note of the same size. The morning team sees only the last note.

**Where the comparison stops being true.** A nurse decides what is important. A plain recurrent network rewrites its whole note at every step, by the same fixed rule. So old facts fade a little each time, even when they matter. That weakness is the main subject of this topic, and Topic 3 repairs it.

## Formal definition

:::definition Recurrent layer
A **recurrent layer** computes a sequence of hidden states. Each hidden state is a function of the current input and the previous hidden state, and the function has the same parameters at every step.
:::

:::formula Plain recurrent layer
**hₜ = tanh(W xₜ + U hₜ₋₁ + b)**

**oₜ = V hₜ + c**

- **xₜ**: the input at step *t*, with *d* entries
- **hₜ**: the hidden state after step *t*, with *H* entries; **h₀** is usually all zeros
- **W** (H × d), **U** (H × H), **b**: weights and bias of the recurrence
- **V**, **c**: weights and bias that turn a hidden state into an output **oₜ**
:::

:::definition Backpropagation through time
**Backpropagation through time** is ordinary backpropagation on the recurrent network written out as one layer for each step. As the layers share their weights, the gradient of a weight is the sum of its gradients over all steps.
:::

:::definition Language model and perplexity
A **language model** gives a probability to each possible next token, given the tokens before it. Its **perplexity** is e raised to the average cross-entropy per token.
:::

These definitions follow *Dive into Deep Learning*, sections 8.4 [S610] and 8.5 [S611].

## How it works

### Memory from step to step

![On the left, one block with an arrow from its output back to its input. On the right, the same network written out over four steps. Each step takes an input x and passes a hidden state h to the next block. The weights W and U are the same in every block. Orange arrows below run backwards from the loss at step 4 to step 1.](images/topic-2-unrolled.svg)

*What to notice: the four blocks on the right are the same block used four times. The gradient in orange must pass through every one of them.*

Follow one number through. Take H = d = 1, w = 1, u = 0.5, b = 0, and the inputs 1, 0, 0:

| Step | Input | w·x + u·h | Hidden state |
|---|---|---|---|
| 1 | 1 | 1 + 0 = 1 | tanh(1) = 0.762 |
| 2 | 0 | 0 + 0.381 = 0.381 | tanh(0.381) = 0.363 |
| 3 | 0 | 0 + 0.182 = 0.182 | tanh(0.182) = 0.180 |

After two empty steps the memory of the 1 has shrunk to less than a quarter. With u = 2 it would stay, but then the network could hardly forget it. One fixed number has to serve all purposes.

**Parameters.** The layer has H·d + H·H + H numbers. The length of the sequence does not appear. PyTorch stores two bias vectors where one would do, so it counts H·d + H·H + 2H [S615].

**Common ways to use the outputs:**

| Task | Input | Which output you use |
|---|---|---|
| Classify a whole text | many tokens | only the last hidden state |
| Mark each word, for example as a name | many tokens | one output at every step |
| Language model | tokens so far | the next token, at every step |

**Perplexity as a number.** If a model always spreads its belief evenly over 20 tokens, its loss is ln 20 and its perplexity is 20. So you can read it as "the model is as unsure as if it had to choose among this many equal options". Lower is better, and 1 is perfect. Only compare models with the same vocabulary and the same test text.

**Two directions and several layers.** A **bidirectional** layer runs a second network from right to left and joins both states. Each of its outputs has also read the tokens that come later. So it must not be used to predict the next token at each step, because the answer is already in its input. It is allowed when the whole input is known before the answer is needed, as in Topic 5. **Stacked** layers pass their hidden states upwards as the input of the next layer.

### Training through time

Take away the tanh to see the structure: hₜ = u·hₜ₋₁ + xₜ, with h₀ = 0. The loss is L = ½(h₃ − y)². The weight *u* is used at steps 2 and 3. (At step 1 it multiplies h₀ = 0.) So its gradient has one part for each use.

**By hand.** Let u = 0.5, the inputs be 1, 1, 0, and y = 1.

1. Forward: h₁ = 1, h₂ = 0.5 + 1 = 1.5, h₃ = 0.75. The error is h₃ − y = −0.25.
2. Use at step 3: *u* multiplied h₂, so this part is h₂ = 1.5.
3. Use at step 2: *u* multiplied h₁, and the result still passed through step 3. This part is u · h₁ = 0.5.
4. Together: ∂L/∂u = −0.25 × (1.5 + 0.5) = **−0.5**.

Notice step 3. The older use of the weight is multiplied by one extra *u*. A use that lies *k* steps further back gets the factor uᵏ. Keep this in mind for the next subtopic.

**The cost.** To run backwards, the program must store every hidden state. The memory grows with the length. A text with a million tokens cannot be handled in one piece.

:::definition Truncated backpropagation through time
The sequence is cut into segments. The **value** of the hidden state passes from one segment to the next, but the **gradient** stops at the cut.
:::

![Three segments of four steps. Blue arrows carry the hidden state forward through all twelve steps. Orange gradient arrows run backwards inside each segment only. At each cut the gradient is blocked, marked detach.](images/topic-2-truncated.svg)

*What to notice: information flows forwards across a cut, but learning does not flow back across it.*

With segments of length T₀, the network cannot learn a link that is longer than T₀ steps [S611]. It may still carry something useful across the cut, but only by luck, because no gradient asks for it.

### Why long memory fails

How strongly does the state at step *t* depend on the state *k* steps earlier? The chain rule gives a product with one factor for each step.

:::formula The gradient through time
**∂hₜ / ∂hₜ₋ₖ = Dₜ U · Dₜ₋₁ U · … · Dₜ₋ₖ₊₁ U**

- **U**: the recurrent weight matrix, the same in every factor
- **Dₜ**: a diagonal matrix with the slopes of tanh at step *t*, each equal to 1 − hₜ² and so between 0 and 1
- *k*: how many steps lie between
:::

With one hidden unit and no tanh this is uᵏ. For k = 40, 0.9⁴⁰ ≈ **0.015** and 1.1⁴⁰ ≈ **45** [S611]. A small difference in the weight turns into a factor of three thousand.

:::definition Vanishing and exploding gradients through time
The gradient **vanishes** if this product shrinks towards zero as *k* grows, and it **explodes** if the product grows without limit.
:::

**A limit you can prove.** Let ‖U‖ be the largest factor by which **U** can stretch a vector. Each factor Dₜ U stretches by at most ‖U‖, because the slopes are at most 1. So ‖∂hₜ/∂hₜ₋ₖ‖ ≤ ‖U‖ᵏ. If ‖U‖ < 1, the gradient **must** vanish. The reverse does not hold: with ‖U‖ > 1 it can explode, but small slopes can still make it vanish.

![Two line graphs of gradient size against steps back, with a logarithmic axis. Left, without tanh: for the scale 0.5 the line falls steeply, for 1.0 it stays flat, for 1.5 it rises steeply. Right, with tanh: the lines for 0.5, 0.9 and 1.0 fall, and the line for 1.5 stays close to 1.](images/topic-2-lags.svg)

*What to notice: without tanh, only the scale 1.0 keeps the gradient. With tanh, even 1.0 loses it slowly, and the small slopes hold back the explosion at 1.5.*

**Vanishing does not mean that the whole gradient is zero.** The recent steps still give a healthy gradient. So the loss falls, everything looks normal, and the network quietly learns only the short links. This is why it is hard to notice. You need a test that depends on the distance, like the one in the code.

**Exploding is loud.** The loss jumps or becomes `nan`. There is a simple remedy.

:::formula Clipping the gradient norm
**if ‖g‖ > m, replace g by g · m / ‖g‖**

- **g**: the gradient of **all** parameters, seen as one long vector
- ‖g‖: its length
- *m*: the largest length you allow
:::

Clipping keeps the direction and shortens the step [S612]. It cannot help against vanishing, because making a long gradient shorter does not bring back a part that is missing.

**What helps against vanishing?** Start **U** with length-keeping matrices, use shorter paths, or change the recurrence itself, so that memory is added to and not rewritten. The last idea leads to the LSTM in Topic 3. Module 7 removes the long path altogether.

## Examples

:::example 1. Simple: counting parameters
Input size d = 10, hidden size H = 20. The formula gives 20 × 10 + 20 × 20 + 20 = **620**. PyTorch reports 640, because it keeps a second bias vector with 20 entries. For 5 steps or 500 steps the number is the same.
:::

:::example 2. In between: from loss to perplexity
A model has an average loss of 1.05 per token. Its perplexity is e¹·⁰⁵ = **2.86**. A model that guesses evenly among 25 tokens has the loss ln 25 = 3.22 and the perplexity 25.
:::

:::example 3. In between: how far back can it learn?
Each step multiplies the gradient by about 0.7. After 10 steps 0.7¹⁰ = 0.028 is left, after 20 steps 0.0008. If the useful signal is weaker than the noise between batches at about 1%, the network learns links of up to 12 or 13 steps, because 0.7¹³ = 0.0097. A hidden state with more entries does not change this factor by itself.
:::

:::example 4. Realistic: choosing the segment length
You train on a machine log with 2 million lines. A warning usually comes about 60 lines before a fault. Segments of 32 lines cannot teach this link, whatever the size of the network. Segments of 128 can, at four times the memory for the same batch size. But if the gradient has vanished after 20 steps, 128 brings nothing either. You need both: a segment that is long enough, and a cell that keeps the gradient alive.
:::

## Real-world use

:::realworld Medicine: what may happen at the next visit
Doctor AI is a recurrent network that reads the past visits of a patient as a sequence of codes. It was trained on records of **260,000** patients over **8 years** and predicts the illnesses and medicines of the next visit. In a separate test, a list of its 30 best guesses for the diagnoses contained up to **79%** of the right ones (recall@30) [S613]. A list of 30 is an aid for a doctor, not a diagnosis.
:::

:::realworld Finance: reading the transactions of a customer
Credit scores are often built from hand-made summaries. E.T.-RNN feeds the card transactions themselves into a recurrent network to score loan applicants. Its authors report that it clearly beat the baselines on data of a large European bank [S614].
:::

:::realworld Tech: the next word on a phone keyboard
Google researchers trained a recurrent language model for the word suggestions of a phone keyboard. The training ran on the phones themselves, so that the typed text did not have to be sent to a server [S624].
:::

## Code

The code ran with PyTorch 2.16 on a CPU. All sequences are made up.

### A recurrent layer in ten lines

```python
import math, random
from collections import Counter, defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F

h = torch.tensor(0.)
for x in (1., 0., 0.):
    h = torch.tanh(1.0 * x + 0.5 * h)
    print(round(h.item(), 3), end="  ")
print()

torch.manual_seed(0)
rnn = nn.RNN(input_size=4, hidden_size=3, batch_first=True)
W, U = rnn.weight_ih_l0, rnn.weight_hh_l0
b = rnn.bias_ih_l0 + rnn.bias_hh_l0

def by_hand(X):
    h = torch.zeros(X.shape[0], 3)
    states = []
    for t in range(X.shape[1]):
        h = torch.tanh(X[:, t] @ W.T + h @ U.T + b)
        states.append(h)
    return torch.stack(states, dim=1), h

X = torch.randn(2, 5, 4)
out, last = rnn(X)
print("output", tuple(out.shape), "last state", tuple(last.shape))
print("same as by hand:", torch.allclose(out, by_hand(X)[0], atol=1e-6))
print("last output is the last state:", torch.equal(out[:, -1], last[0]))
```

Output:

```text
0.762  0.363  0.18  
output (2, 5, 3) last state (1, 2, 3)
same as by hand: True
last output is the last state: True
```

- The first line repeats the table from above.
- `out` holds the hidden state of **every** step: (batch, steps, H).
- `last` holds only the final state, with one entry per layer on axis 0: (layers, batch, H). `batch_first` does **not** change this axis order [S615].

### The settings of nn.RNN

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `input_size` | Entries of each xₜ | must be given | Must equal the last axis of the input |
| `hidden_size` | Entries of the hidden state H | must be given | Larger: more memory places, and work grows with H² |
| `num_layers` | Recurrent layers on top of each other | 1 | More depth in each step |
| `nonlinearity` | `"tanh"` or `"relu"` | `"tanh"` | ReLU has no upper limit, so states can explode |
| `bias` | Use bias vectors | `True` | Without them, 2H fewer parameters per layer |
| `batch_first` | Input as (batch, steps, features) | `False` | The default expects (steps, batch, features) |
| `dropout` | Dropout between stacked layers | 0.0 | Has an effect only with 2 or more layers |
| `bidirectional` | Also read from right to left | `False` | Output has 2H features |

Meanings and defaults are from [S615]. Change one at a time:

```python
X = torch.randn(8, 20, 4)
for kw in ({}, {"num_layers": 2}, {"bidirectional": True}, {"bias": False}):
    r = nn.RNN(4, 16, batch_first=True, **kw)
    out, last = r(X)
    n = sum(p.numel() for p in r.parameters())
    print(f"{str(kw):24s} output {tuple(out.shape)}  last {tuple(last.shape)}  parameters {n}")
```

Output:

```text
{}                       output (8, 20, 16)  last (1, 8, 16)  parameters 352
{'num_layers': 2}        output (8, 20, 16)  last (2, 8, 16)  parameters 896
{'bidirectional': True}  output (8, 20, 32)  last (2, 8, 16)  parameters 704
{'bias': False}          output (8, 20, 16)  last (1, 8, 16)  parameters 320
```

### Check the gradient we found by hand

```python
u = torch.tensor(0.5, requires_grad=True)
h = torch.tensor(0.)
for x in (1., 1., 0.):
    h = u * h + x
loss = 0.5 * (h - 1) ** 2
loss.backward()
print("h3 =", h.item(), " gradient =", u.grad.item())
```

Output:

```text
h3 = 0.75  gradient = -0.5
```

### A small language model

We make sentences such as "the dogs near the barn sleep ." The verb must agree with the first noun: *dog sleeps*, *dogs sleep*. Between them stand 0 to 3 place phrases, which carry no hint. So the network must **remember** one fact across the gap.

```python
def sentence(rng, k):
    plural = rng.random() < 0.5
    noun = rng.choice(["cat", "dog", "horse", "farmer"]) + ("s" if plural else "")
    gap = []
    for _ in range(k):
        gap += [rng.choice(["near", "behind", "beside"]), "the", rng.choice(["barn", "gate", "road", "river"])]
    verb = rng.choice(["sleep", "wait", "eat"]) + ("" if plural else "s")
    return ["<s>", "the", noun] + gap + [verb, "."]

rng = random.Random(0)
train = [sentence(rng, rng.randint(0, 3)) for _ in range(2000)]
test = [sentence(rng, rng.randint(0, 3)) for _ in range(500)]
words = ["<pad>"] + sorted({w for s in train for w in s})
index = {w: i for i, w in enumerate(words)}

def encode(S):
    L = max(map(len, S))
    return torch.tensor([[index[w] for w in s] + [0] * (L - len(s)) for s in S])

class LanguageModel(nn.Module):
    def __init__(self, V, d=16, H=32):
        super().__init__()
        self.emb = nn.Embedding(V, d, padding_idx=0)
        self.rnn = nn.RNN(d, H, batch_first=True)
        self.out = nn.Linear(H, V)
    def forward(self, x, h=None):
        z, h = self.rnn(self.emb(x), h)
        return self.out(z), h

def lm_loss(model, X):
    scores, _ = model(X[:, :-1])
    return F.cross_entropy(scores.flatten(0, 1), X[:, 1:].flatten(), ignore_index=0)

X = encode(train)
torch.manual_seed(0)
lm = LanguageModel(len(words))
opt = torch.optim.Adam(lm.parameters(), lr=5e-3)
for epoch in range(16):
    for i in torch.randperm(len(X)).split(64):
        loss = lm_loss(lm, X[i])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()

with torch.no_grad():
    print("perplexity of the network:", round(math.exp(lm_loss(lm, encode(test)).item()), 2))
```

Output:

```text
perplexity of the network: 2.71
```

- The input is the sentence without its last token, and the target is the sentence without its first. So at each step the target is the **next** token.
- `ignore_index=0` leaves the padding out of the loss.

A number needs a comparison. The simplest language model counts which word follows which (a **bigram** model):

```python
follow = defaultdict(Counter)
for s in train:
    for a, b in zip(s, s[1:]):
        follow[a][b] += 1
logs = [math.log((follow[a][b] + 1) / (sum(follow[a].values()) + len(words)))
        for s in test for a, b in zip(s, s[1:])]
print("perplexity of the bigram counts:", round(math.exp(-sum(logs) / len(logs)), 2), " vocabulary:", len(words))
```

Output:

```text
perplexity of the bigram counts: 3.64  vocabulary: 25
```

The network is better, but perplexity is an average over all words. It hides whether the agreement works. So test exactly that, for each gap:

```python
one = [index[w] for w in ("sleeps", "waits", "eats")]
many = [index[w] for w in ("sleep", "wait", "eat")]

def agreement(model, k, n=400):
    rng = random.Random(100 + k)
    S = [sentence(rng, k) for _ in range(n)]
    with torch.no_grad():
        scores = model(encode(S)[:, :-2])[0][:, -1]
    says_many = scores[:, many].logsumexp(1) > scores[:, one].logsumexp(1)
    truth = torch.tensor([s[2].endswith("s") for s in S])
    return (says_many == truth).float().mean().item()

for k in range(7):
    print(f"{k} phrases, noun {3 * k + 1:2d} steps before the verb: {agreement(lm, k):.0%}")
```

Output:

```text
0 phrases, noun  1 steps before the verb: 100%
1 phrases, noun  4 steps before the verb: 100%
2 phrases, noun  7 steps before the verb: 100%
3 phrases, noun 10 steps before the verb: 100%
4 phrases, noun 13 steps before the verb: 60%
5 phrases, noun 16 steps before the verb: 47%
6 phrases, noun 19 steps before the verb: 50%
```

In training, the gap had 0 to 3 phrases, and there the network is right. One phrase more, and it drops to **60%**. After that it only guesses, at about 50%. It has not learned the rule "keep the number until the verb". It has learned something that works for the lengths it saw.

![Line graph of agreement accuracy against the number of place phrases between noun and verb, for five random starts. All lines are at 100% for 0 to 3 phrases, the lengths used in training. Start 1 falls after 3 phrases, start 4 after 5 and start 2 after 6, all to about 50%. Starts 3 and 5 stay at 100% up to 8 phrases.](images/topic-2-agreement.svg)

*What to notice: all five are perfect on the lengths they were trained on. Beyond them, two stay right up to 8 phrases (their lines lie on top of each other) and three break down at different points. The normal test does not show which is which.*

### See the gradient vanish or explode

```python
def gradient_by_lag(scale, tanh, lags=(0, 10, 20, 40), H=64, T=60):
    torch.manual_seed(0)
    U = torch.linalg.qr(torch.randn(H, H))[0] * scale
    h = torch.zeros(H, requires_grad=True)
    states = []
    for t in range(T):
        h = U @ h + 0.1 * torch.randn(H)
        h = torch.tanh(h) if tanh else h
        h.retain_grad()
        states.append(h)
    states[-1][0].backward()
    return [f"{states[T - 1 - k].grad.norm().item():.1e}" for k in lags]

for scale in (0.5, 0.9, 1.0, 1.5):
    print(scale, "no tanh", gradient_by_lag(scale, False), " tanh", gradient_by_lag(scale, True))
```

Output:

```text
0.5 no tanh ['1.0e+00', '9.8e-04', '9.5e-07', '9.1e-13']  tanh ['1.0e+00', '8.4e-04', '7.3e-07', '5.2e-13']
0.9 no tanh ['1.0e+00', '3.5e-01', '1.2e-01', '1.5e-02']  tanh ['1.0e+00', '1.8e-01', '4.1e-02', '2.2e-03']
1.0 no tanh ['1.0e+00', '1.0e+00', '1.0e+00', '1.0e+00']  tanh ['1.0e+00', '2.8e-01', '1.3e-01', '3.2e-02']
1.5 no tanh ['1.0e+00', '5.8e+01', '3.3e+03', '1.1e+07']  tanh ['1.0e+00', '4.0e-01', '7.1e-01', '1.6e+00']
```

`qr` gives a matrix that keeps every length, so `scale` is exactly ‖U‖. Without tanh the numbers are scaleᵏ: 0.5¹⁰ ≈ 0.001 and 1.5¹⁰ ≈ 58.

### Gradient clipping and its setting

The task is to add up 30 numbers. We use ReLU and start with 1.2 on the diagonal of **U**, so that the gradients explode.

```python
def add_numbers(max_norm):
    torch.manual_seed(0)
    r = nn.RNN(1, 32, nonlinearity="relu", batch_first=True)
    o = nn.Linear(32, 1)
    with torch.no_grad():
        r.weight_hh_l0.copy_(1.2 * torch.eye(32))
    params = [*r.parameters(), *o.parameters()]
    opt = torch.optim.SGD(params, lr=0.01)
    log = []
    for step in range(301):
        x = torch.rand(64, 30, 1)
        loss = F.mse_loss(o(r(x)[0][:, -1]), x.sum(1) / 10)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params, max_norm)
        opt.step()
        if step % 100 == 0:
            log.append(round(loss.item(), 3))
    return log

for m in (float("inf"), 10.0, 1.0, 0.01):
    print(f"max_norm {m}: loss at steps 0, 100, 200, 300 = {add_numbers(m)}")
```

Output:

```text
max_norm inf: loss at steps 0, 100, 200, 300 = [3438.75, nan, nan, nan]
max_norm 10.0: loss at steps 0, 100, 200, 300 = [3438.75, 0.021, 0.019, 0.022]
max_norm 1.0: loss at steps 0, 100, 200, 300 = [3438.75, 8.811, 3.538, 0.156]
max_norm 0.01: loss at steps 0, 100, 200, 300 = [3438.75, 735.976, 4.404, 0.559]
```

**The settings of `clip_grad_norm_`** [S616]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `max_norm` | Largest length allowed | must be given | Too small: every step is tiny and training crawls. Infinite: no clipping |
| `norm_type` | Which length to measure | 2.0 | `inf` looks only at the largest entry |
| `error_if_nonfinite` | Stop if the length is `nan` or infinite | `False` | `True` shows the problem at once |

The function returns the length **before** clipping. Log it: it shows how often clipping is active, and a sensible first limit lies a little above the usual length.

### Cutting the gradient with detach

```python
x = torch.randn(1, 8, 4)
for cut in (False, True):
    x1 = x[:, :4].clone().requires_grad_()
    _, h = rnn(x1)
    if cut:
        h = h.detach()
    out, _ = rnn(x[:, 4:], h)
    g = torch.autograd.grad(out[:, -1].sum(), x1, allow_unused=True)[0]
    print("cut" if cut else "whole", "output", round(out[:, -1].sum().item(), 4),
          "| gradient reaches the first half:", g is not None)
```

Output:

```text
whole output 0.6605 | gradient reaches the first half: True
cut output 0.6605 | gradient reaches the first half: False
```

The output is the same in both cases, because the value of the state passes the cut. Only learning is limited.

### Common errors and how to fix them

```python
rnn(torch.randn(2, 5, 7))  # error
```

Output:

```text
RuntimeError: input.size(-1) must be equal to input_size. Expected 4, got 7
```

The last axis must equal `input_size`, here 4. Often an embedding was forgotten, or two axes were swapped.

```python
h = torch.zeros(1, 2, 3)
opt2 = torch.optim.SGD(rnn.parameters(), lr=0.1)
for step in range(2):  # error
    out, h = rnn(torch.randn(2, 5, 4), h)
    opt2.zero_grad(); out.sum().backward(); opt2.step()
```

Output:

```text
RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
```

The state still hangs on the graph of the last batch, which has been freed. Write `h = h.detach()` before you use it again.

The most dangerous error gives no message at all:

```python
X = torch.randn(8, 20, 4)
wrong = nn.RNN(4, 16)
print("last state:", tuple(wrong(X)[1].shape))
```

Output:

```text
last state: (1, 20, 16)
```

Without `batch_first=True` the layer reads 8 **steps** of 20 sequences. The states then mix the examples of a batch. Check that axis 1 of the last state equals your batch size.

### Practice examples

**Practice 1.** Write sentences with the trained model. Draw each next word from the predicted probabilities.

```python
def write(model, seed):
    g = torch.Generator().manual_seed(seed)
    ids, h, text = torch.tensor([[index["<s>"]]]), None, []
    while len(text) < 20 and (not text or text[-1] != "."):
        with torch.no_grad():
            scores, h = model(ids, h)
        ids = torch.multinomial(scores[0, -1].softmax(0), 1, generator=g).view(1, 1)
        text.append(words[ids.item()])
    return " ".join(text)

for seed in range(4):
    print(write(lm, seed))
```

Output:

```text
the horses beside the road behind the river eat .
the horse beside the gate sleeps .
the horses behind the road near the river wait .
the cats eat .
```

**Practice 2.** Reading a long sequence in pieces gives the same states as reading it at once, if you pass the state on.

```python
x = torch.randn(1, 12, 4)
whole, _ = rnn(x)
h, parts = None, []
for piece in x.split(5, dim=1):
    o, h = rnn(piece, h)
    parts.append(o)
print([p.shape[1] for p in parts], torch.allclose(whole, torch.cat(parts, 1), atol=1e-6))
```

Output:

```text
[5, 5, 2] True
```

**Practice 3.** With padding, the last output belongs to a padding token. Pick the state at the real end.

```python
lengths = torch.tensor([3, 5])
x = torch.randn(2, 5, 4)
x[0, 3:] = 0
out, last = rnn(x)
real_end = out[torch.arange(2), lengths - 1]
alone = rnn(x[:1, :3])[1][0]
print("real end is right:", torch.allclose(real_end[:1], alone, atol=1e-6))
print("last state is right:", torch.allclose(last[0, :1], alone, atol=1e-6))
```

Output:

```text
real end is right: True
last state is right: False
```

**Practice 4.** Check the limit ‖U‖ᵏ. The largest stretch of a matrix is its largest singular value, which `matrix_norm(U, 2)` returns.

```python
torch.manual_seed(1)
U1 = torch.randn(6, 6)
U1 = 0.8 * U1 / torch.linalg.matrix_norm(U1, 2)
f = lambda h: torch.tanh(U1 @ h)
h, J = torch.randn(6), torch.eye(6)
for k in range(1, 13):
    J = torch.autograd.functional.jacobian(f, h) @ J
    h = f(h)
    if k % 4 == 0:
        print(k, "steps: size", f"{torch.linalg.matrix_norm(J, 2).item():.5f}", " limit", f"{0.8 ** k:.5f}")
```

Output:

```text
4 steps: size 0.07082  limit 0.40960
8 steps: size 0.00205  limit 0.16777
12 steps: size 0.00006  limit 0.06872
```

## Common mistakes

:::warning Believing a falling loss proves long memory
Short links alone can lower the loss a great deal. Test accuracy against distance, as we did with the verbs.
:::

:::warning Using clipping against vanishing gradients
Clipping only shortens gradients that are too long. It brings no lost signal back.
:::

:::warning Clipping at the wrong moment
The order is `backward()`, then clip, then `step()`. Before `backward()` there is nothing to clip, and after `step()` it is too late.
:::

:::warning Taking the last output of padded sequences
For short sequences the last output has read the padding as well. Use the state at the real end, or packed sequences (Topic 3).
:::

:::warning Using a bidirectional network over the period you forecast
It reads the future. In a test on past data this looks excellent, and in real use the future is not there.
:::

## Key points

:::key One rule for every step
hₜ = tanh(W xₜ + U hₜ₋₁ + b). The weights are shared over time, so the number of parameters does not depend on the length.
:::

:::key Backpropagation through time
Write the network out step by step and add up the gradients of all uses of a weight. Truncation passes the value of the state on and stops the gradient.
:::

:::key The product that decides
The gradient over *k* steps is a product of *k* factors. If ‖U‖ < 1 it must vanish. If ‖U‖ > 1 it may explode.
:::

:::key Clipping
It keeps the direction of the gradient and limits its length. It cures explosions, not vanishing.
:::

:::key Judge memory directly
Perplexity is an average. Measure the accuracy for each distance to see how far the memory really reaches.
:::

## Exam practice

**Short questions**

1. *h₀ = 0, w = 1, u = 2, b = 0, no activation function. The inputs are 1, 0, 3. Find h₃.* (2 marks)

   **Model answer:** h₁ = 1, h₂ = 2 × 1 + 0 = 2, h₃ = 2 × 2 + 3 = 7.

2. *Why does the number of parameters of a recurrent layer not depend on the length of the sequence?* (2 marks)

   **Model answer:** The same **W**, **U** and **b** are used at every step. A longer sequence uses them more often but adds no new ones.

3. *A language model has a perplexity of 8 on a test text. What is its average cross-entropy, and how can you read the 8?* (3 marks)

   **Model answer:** The cross-entropy is ln 8 = 2.08. The model is as unsure as if it had to choose among 8 equally likely tokens at every step.

4. *What does `h.detach()` do between two segments, and what does it not do?* (2 marks)

   **Model answer:** It stops the gradient from flowing back into the earlier segment and frees its graph. It does not change the value of the state, so information still passes forwards.

**Long questions**

5. *For hₜ = u·hₜ₋₁ + xₜ with h₀ = 0, the inputs 2, 1, 1, u = 0.5 and the loss ½(h₃ − 1)², find ∂L/∂u by backpropagation through time. Then explain what your calculation shows about early uses of a weight.* (10 marks)

   **Model answer:** Forward: h₁ = 2, h₂ = 1 + 1 = 2, h₃ = 1 + 1 = 2. The error is 1. The use at step 3 gives h₂ = 2. The use at step 2 gives u · h₁ = 0.5 × 2 = 1. The use at step 1 gives u² · h₀ = 0. The sum is 3, so ∂L/∂u = 1 × 3 = 3. Each earlier use is multiplied by one more factor *u*, because its effect must pass through all later steps. For a use *k* steps before the end the factor is uᵏ. With |u| < 1 early uses hardly count, and with |u| > 1 they dominate. This is the simplest form of vanishing and exploding gradients.

6. *A team trains a plain recurrent network on sentences. The loss is low, but links over more than 15 words fail. Explain a likely cause with the gradient formula, propose a test for it, and judge three remedies: gradient clipping, a larger hidden state, and longer training segments.* (12 marks)

   **Model answer:** The gradient from step *t* to step *t − k* is a product of *k* factors Dₜ U. The slopes in Dₜ are at most 1, so its size is at most ‖U‖ᵏ. If ‖U‖ < 1, or if the slopes are small, it falls exponentially, and links over 15 or more words give almost no signal for learning. The loss is still low, because most words can be predicted from their near neighbours. Test: build sentences with a known link and measure the accuracy for each distance, or measure the gradient of the last state for earlier states. Clipping does not help: it limits long gradients and leaves the relation between near and far parts as it is. A larger hidden state gives more places to store facts, but each place is still rewritten at every step, so the factor stays. Longer segments help only if the old segments were shorter than the link. If the gradient has already vanished within the segment, they only cost memory. The right step is to change the recurrence, for example to a gated cell that adds to its memory instead of rewriting it.

## Sources

- [S610] *Dive into Deep Learning*, section 8.4, recurrent neural networks
- [S611] *Dive into Deep Learning*, section 8.5, backpropagation through time
- [S612] Pascanu, Mikolov and Bengio, the difficulty of training recurrent networks, 2012
- [S613] Choi and others, Doctor AI, 2015
- [S614] Babaev and others, E.T.-RNN, 2019
- [S615] PyTorch 2.16, documentation text of `torch.nn.RNN`
- [S616] PyTorch 2.16, documentation text of `torch.nn.utils.clip_grad_norm_`
- [S624] Hard and others, keyboard prediction, 2018

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
