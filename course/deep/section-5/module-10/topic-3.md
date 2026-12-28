# Topic 3: Scaling and efficient architectures

## What you will learn

By the end of this topic you can:

- read and fit a scaling law, and say what it can and cannot predict
- decide how to split a fixed budget between a larger model and more data
- explain why two famous studies gave different advice
- build a mixture of experts, and find experts that never work
- turn a differential equation into a recurrent layer, and say when it is better than attention
- judge claims of "sudden new abilities" with care

**What you need first:** transformers (Module 7, Topics 1 to 3), gates in recurrent networks (Module 6, Topic 3), convolution (Module 5, Topic 1), memory and communication (Module 9, Topic 1). Logarithms and logarithmic axes.

## The idea in plain words

A large training run costs a fortune, and you can pay for it only once. So you want to know the result **before** you start. Many small runs help. Their losses follow surprisingly regular curves, and the curves can be continued. This is the first theme: **scaling laws**.

The second theme is saving work. In a transformer, every word uses every weight, and every word looks at every earlier word. Both are costly. A **mixture of experts** uses only some weights for each word. A **state space model** replaces the look back at all words by a small memory that is updated at each step.

**An everyday comparison.** Think of a large hospital. A patient does not see all 200 doctors. A reception desk sends each patient to one or two. The hospital knows more than one doctor could, and the visit costs the time of two. That is a mixture of experts. A state space model is like a doctor who keeps one page of notes about you.

**Where the comparison stops being true.** Real doctors have fields such as heart or skin. Artificial experts often do not. And the page of notes has a fixed size: what was not written down is gone.

## Formal definition

:::definition Scaling law
A **scaling law** is a formula, fitted to measurements, that says how the loss of a trained model depends on its number of parameters, the amount of training data and the arithmetic used. The most common form is a **power law**, *y* = *c* · *x*^(−*α*). On two logarithmic axes it is a straight line with slope −*α*.
:::

:::definition Mixture of experts
A **mixture of experts** layer holds several small networks, the **experts**, and a **router**. For each input the router chooses a few experts, and the output is the weighted sum of their outputs. **Active parameters** are those used for one input. **Total parameters** are all that are stored.
:::

:::definition State space model
A **state space model** keeps a state vector **h** that is updated linearly at each step: **h**ₜ = **Ā h**ₜ₋₁ + **B̄** *x*ₜ, with the output *y*ₜ = **C h**ₜ. It is **selective** if the matrices depend on the input *x*ₜ.
:::

:::formula Arithmetic for training a transformer
**C ≈ 6 · N · D**

- *C*: number of floating-point operations for the whole training
- *N*: number of (active) parameters
- *D*: number of tokens that are processed in training
- 6: about 2 for the forward pass and 4 for the backward pass, for each parameter and token
:::

This estimate is used in the scaling studies [S1020]. It leaves out the part of attention that grows with the length of the text.

## How it works

### Scaling laws

**A small world with a known answer.** Real language has an unknown floor: even a perfect model cannot predict the next word with certainty. To see the laws clearly, we made up a language with 32 words. The next word depends on the last three through a fixed random network. So we can calculate the lowest possible loss exactly: 1.871 nats. We then trained small networks of seven sizes on five amounts of data, each with the best of three learning rates.

![Two graphs with logarithmic axes. Left: the loss above the floor against 252 to 59,680 parameters. With 1,024 examples it hardly falls, from 1.5 to 1.1. With 262,144 examples it falls from 0.91 to 0.14. Right: the loss against 1,024 to 262,144 examples. With 252 parameters it falls from 1.5 to 0.91, with 59,680 parameters from 1.1 to 0.14.](images/topic-3-curves.svg)

*What to notice: each line bends when the other quantity runs short. More parameters help little without data, and more data help little without parameters.*

**What was found for language.** In 2020, a study of transformers with up to 1.5 billion parameters found power laws over many orders of magnitude [S1020]:

:::formula Loss against size, data and compute
**L ∝ N^(−0.076),  L ∝ D^(−0.095),  L ∝ C^(−0.050)**

- *L*: the test loss in nats for each token
- *N*: parameters, with unlimited data; *D*: tokens, with a large enough model
- *C*: arithmetic, with the best model size for each budget
:::

The exponents are small. Doubling the parameters lowers the loss by a factor of 2^(−0.076) = 0.949, about **5%**. To halve the loss through compute alone, you would need 2^(1/0.05) = 2²⁰, a **million** times more.

**How to spend a budget.** With *C* = 6*ND* fixed, a larger model must see less data. There is a best point in between.

![Line graph for three budgets of parameters times data, on logarithmic axes. Each curve is a valley. The best model has 880 parameters for the small budget with a loss of 0.79, 2,112 for the middle one with 0.48, and 5,728 for the large one with 0.30.](images/topic-3-budget.svg)

*What to notice: with a larger budget the best model grows, and so does the best amount of data. Near the bottom the valley is flat, so a small mistake in size costs little.*

In 2020 the advice was: grow the model as *C*^0.73, and the data only slowly [S1020]. In 2022 a second study with over 400 models came to a different result: grow both **equally**, about as *C*^0.5 [S1021]. As a test they trained Chinchilla with 70 billion parameters on 1.4 trillion tokens. It beat Gopher, which had 280 billion parameters, 300 billion tokens and about the same arithmetic [S1021]. This is about **20 tokens for each parameter**.

**Why did the two studies disagree?** The second team gives reasons [S1021]. The first study had used the same learning rate schedule for all runs, however long. A run that is stopped in the middle of its schedule has a loss that is too high, so little data looked worse than it was. And most of its models were small. This holds beyond language models: **an exponent is only as good as the tuning of each point behind it.**

**A formula with a floor.** The second study fitted

:::formula Loss as a sum of three parts
**L(N, D) = E + A / N^α + B / D^β**

- *E*: the floor, the uncertainty of the language itself; fitted 1.69
- *A* / *N*^*α*: the price of a finite model; fitted 406.4 and 0.34
- *B* / *D*^*β*: the price of finite data; fitted 410.7 and 0.28 [S1021]
:::

Minimise this for fixed *N* · *D*. Set log *D* = constant − log *N* and take the slope with respect to log *N*:

−*α A*/*N*^*α* + *β B*/*D*^*β* = 0

So at the best point the two prices stand in a fixed ratio, *β* : *α*. Since *N*^*α* must stay proportional to *D*^*β*, the best size grows as *N* ∝ *C*^(*β*/(*α*+*β*)). With the fitted numbers the exponent is 0.28/0.62 = **0.45**, close to the 0.46 in the paper.

**A disputed fit.** What is the best model for Chinchilla's budget? The study used three methods. The first two give 63 to 67 billion parameters, near the 70 billion that were trained. For this third method, the formula, the paper itself reads about 40 billion from a graph [S1021]. **Our own calculation** with the rounded numbers printed above gives 32 billion parameters and 3.0 trillion tokens. You find it in the code below. It is not a number from the paper, and part of the distance to 40 may come from rounding. A later preprint reports that this third method of the study does not agree with the other two methods, that it fits the data badly, and that its error bars are far too narrow. After a new fit, the three methods agree [S1022]. So the main advice survived, and one table of numbers did not.

**What the laws do not say.**

- They describe the loss on text like the training text. They do not directly predict a skill, or truthfulness.
- "Best" means best for the **training** budget. A model that serves millions of users is often made smaller and trained longer than this rule says, because each answer then costs less.
- They hold for one quality of data and one design, and for text that is seen only once [S1021].
- There is no full theory. The first authors said so themselves [S1020].

**Sudden abilities?** Some tasks seem impossible for small models and easy for large ones. One group argues that many such jumps come from the measure. Suppose the chance for each single step to be right rises slowly. A task that counts as solved only when 10 steps are all right has the score *p*¹⁰, and this stays near 0 and then climbs steeply. With a smooth measure, the jump often disappears [S1023]. This does not prove that real jumps never occur. It tells you to plot a smooth measure before you announce one.

### Mixture of experts

In a transformer block, the feed-forward part holds most of the weights. A mixture of experts replaces it with *n* such parts and a router:

:::formula Mixture of experts layer
**y = Σ_{i ∈ top k} wᵢ · Eᵢ(x)  with  p = softmax(W_r x)**

- *Eᵢ*: expert number *i*; *n*: the number of experts; *k*: how many are used for each token
- **W_r**: the weights of the router; **p**: its probabilities; *wᵢ*: the weight of the chosen expert, made from **p**
:::

Mixtral has 8 experts in each layer and uses 2 for each token. It stores **47 billion** parameters, of which **13 billion** are active. Its makers report results equal to or better than a dense model with 70 billion on most tests [S1025]. Arithmetic falls with the active parameters. **Memory does not**: all 47 billion must be stored, close to the processor.

**The problem of the idle experts.** The choice is a step function, so no gradient says "expert 5 would have been better". Early in training one expert is slightly better, gets more tokens, learns more and gets even more. Others never start.

![Bar chart of the share of examples for 8 experts in a small experiment. Without a balance loss, four experts take 25, 24, 38 and 12 percent, and four take none; the error is 0.100. With a balance loss of weight 0.01, six experts work, with 13, 24, 13, 13, 24 and 12 percent; the error is 0.073.](images/topic-3-experts.svg)

*What to notice: the balance loss woke two more experts, but not all of them. This is one random start. In other runs the balance loss changed nothing.*

The usual remedy is an additional loss [S1024]:

:::formula Balance loss
**L_aux = λ · n · Σᵢ fᵢ · Pᵢ**

- *fᵢ*: the share of the tokens that were sent to expert *i* (treated as a constant)
- *Pᵢ*: the average probability that the router gave to expert *i*
- *n*: the number of experts; *λ*: the weight, 0.01 in the paper
:::

The gradient flows through *Pᵢ*. An expert with a large share *fᵢ* gets a large push downwards. If all shares are 1/*n*, the sum is 1/*n*, and the loss is *λ*.

**Capacity.** On real hardware each expert gets a fixed number of places in the batch: capacity = tokens / experts × capacity factor. Tokens beyond this are **dropped**: they skip the layer through the residual connection. A small factor saves time and drops more. The authors of the Switch Transformer used factors from 1.0 to 2.0 and report that typically less than 1% of the tokens were dropped. With one expert per token, their model reached a given quality up to **7 times** faster than a dense model with equal arithmetic for each token [S1024].

**What do experts learn?** The name suggests fields of knowledge. In Mixtral, no clear pattern by topic was found. The routing followed the form of the text more than its subject [S1025].

**Trade-offs and open questions.** Routing needs messages between devices. With a capacity limit, a token may be dropped because of the other tokens in the batch, so one user's answer can depend on the requests of others. For the number, size and choice of experts there is no settled theory. And when you read "a model with one trillion parameters", ask: total or active?

### State space models

**The cost of attention.** With *n* tokens, attention compares *n*² pairs. When a text is generated, all earlier keys and values must be kept. An ordinary recurrent network keeps a state of fixed size, but its training goes step by step and its gradients fade (Module 6, Topic 2). A state space model tries to have both advantages: a fixed state and training in parallel.

**From a differential equation to a layer.** Start with a system that changes smoothly in time [S1026]:

:::formula Continuous state space model
**h′(t) = A h(t) + B x(t),  y(t) = C h(t)**

- **h**(*t*): the state; **h′**(*t*): how fast it changes; *x*(*t*): the input; *y*(*t*): the output
- **A**: how the state changes by itself; **B**: how the input enters; **C**: how the output is read
:::

Assume that the input stays constant during a step of length *Δ*. Take one entry of the state with **A** = *a* < 0. The exact solution after one step is:

:::formula One step with a constant input
**hₜ = ā hₜ₋₁ + b̄ xₜ  with  ā = e^(aΔ)  and  b̄ = (ā − 1)/a · b**

- *a*: a negative number, so the memory fades; *Δ*: the step length
- *ā*: the share of the old state that is kept, between 0 and 1; *b̄*: how strongly the input enters
:::

Read *Δ* as attention to the present. If *Δ* is large, *ā* is near 0: forget the past, take the new input. If *Δ* is near 0, *ā* is near 1 and *b̄* near 0: keep the memory and ignore the input. This is a gate, as in a GRU.

**Why it can be trained in parallel.** Insert the recurrence into itself: *yₜ* = Σⱼ *c āʲ b̄ x*ₜ₋ⱼ. This is a **convolution** with the kernel *Kⱼ* = *c āʲ b̄*, which is as long as the text. With the fast Fourier transform, it takes about *n* log *n* operations. So the same layer has two forms: a convolution for training, a recurrence for generating.

And the gradient? The influence of an input *j* steps back is *āʲ*. With *ā* = 0.9 only 0.00003 is left after 100 steps, but with *ā* = 0.999 it is 0.90. So the values of **A** and *Δ* decide how far the layer can look.

**Making it selective.** With fixed *Δ*, **B** and **C**, the layer treats every token in the same way. It cannot decide "this word matters, keep it". **Mamba** calculates *Δ*, **B** and **C** from each input [S1026]. Then the kernel changes at every step, and the convolution trick is lost. But the recurrence is still linear in **h**, and two steps can be combined into one:

(*ā₂*, *u₂*) after (*ā₁*, *u₁*) = (*ā₂ā₁*, *ā₂u₁* + *u₂*), where *u* = *b̄x*

This combination is **associative**: the brackets may be moved. So the steps can be combined in pairs, then in pairs of pairs, in about log₂ *n* rounds. A GRU does not allow this, because its state passes through a tanh at each step.

![Line graph over 40 positions. The target is the last marked value and jumps at five marks. The selective memory follows it closely, with an error of 0.006. The fixed memory jumps at the marks but then drifts away from the value, with an error of 0.135.](images/topic-3-memory.svg)

*What to notice: after position 25 no new mark comes. The selective model holds the value. The fixed model must forget at a fixed rate, because it cannot know when to keep and when to replace.*

**What was shown.** The authors report that Mamba models with up to about 3 billion parameters match or beat transformers of the same size, and even transformers of twice the size, with about 5 times faster generation. They also say plainly what was not shown: whether this holds at 7 billion parameters and beyond [S1026]. The paper is a preprint by the inventors, so independent tests count more.

**What a fixed state cannot do.** A state with *d* numbers cannot hold an exact copy of an arbitrarily long text. Attention can look up any earlier word. For tasks such as "repeat the telephone number from page 3", this matters.

| | Attention | Fixed state space model | Selective |
|---|---|---|---|
| Training cost for *n* tokens | *n*² | *n* log *n* | *n* |
| Memory while generating | grows with *n* | fixed | fixed |
| Can choose what to keep | yes, later | no | yes, at once |
| Can look up exact old details | yes | no | only what was kept |

**Open problems.** Is there a design with the memory of attention and the cost of a recurrence? Do designs differ in their scaling exponents, or only in the constants? A better constant is a fixed saving. A better exponent would win everything in the end.

## Examples

:::example 1. Simple: what does ten times more data bring?
With *L* ∝ *D*^(−0.095), ten times more data multiplies the loss by 10^(−0.095) = **0.80**. A loss of 3.0 becomes 2.41. Another ten times gives 1.94. Each equal gain costs ten times more than the one before.
:::

:::example 2. By hand: plan a training run
The budget is *C* = 10²² operations, with 20 tokens per parameter. Then *C* = 6 · *N* · 20*N* = 120*N*², and *N* = √(10²²/120) = √(8.33 × 10¹⁹) = **9.1 billion** parameters. The data are 20*N* = **183 billion** tokens. Check: 6 × 9.13 × 10⁹ × 1.826 × 10¹¹ = 1.0 × 10²².
:::

:::example 3. By hand: one state over three steps
Let *a* = −0.5, *b* = 1, *Δ* = 1 and the input (1, 0, 0). Then *ā* = e^(−0.5) = **0.607** and *b̄* = (0.607 − 1)/(−0.5) = **0.787**. The states are 0.787, then 0.607 × 0.787 = **0.477**, then **0.290**. The input echoes and fades. With *Δ* = 4, *ā* = 0.135: the echo is almost gone after one step.
:::

:::example 4. Realistic: dense or mixture?
A company can serve a model with at most 13 billion active parameters, for reasons of speed. It has machines with 100 GB of fast memory. A mixture with 47 billion stored parameters needs 47 GB with 8 bits each, so it fits. If the machines had 24 GB, the mixture would need two of them, and messages between them. Then a dense model with 13 billion might be faster, although it knows less. The bottleneck decides: arithmetic, or memory.
:::

## Real-world use

:::realworld Business: small runs before the large one
A team plans a run that costs 5 million euros. It first trains about ten models that cost between 0.1% and 1% of this, with the same data and a tuned schedule for each. It fits a curve, and predicts the loss of the large run **with an interval**. If the large run falls far outside, something is broken, and it is stopped early.
:::

:::realworld Tech: many languages in one system
A translation service with 100 languages can use a mixture of experts. Every sentence uses a part of the weights, so the cost for each sentence stays the same while the store of knowledge grows. Rare languages need a separate check of their quality.
:::

:::realworld Medicine and biology: very long sequences
A piece of DNA can have a million letters. Attention over all pairs would need 10¹² comparisons. Mamba was trained on the human genome with a context of up to **1 million** letters, and its predictions still improved with longer context [S1026]. Good prediction of letters is not yet a medical finding. That needs its own test.
:::

## Code

The code ran with PyTorch 2.16 on a processor. All data are made up by the code. The complete grids in the graphs took about three minutes. Here we run smaller versions.

### Measuring a scaling curve

```python
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

V = 32; torch.manual_seed(7)
emb, w1, w2 = torch.randn(V, 16), torch.randn(48, 256) / 48 ** 0.5 * 2, torch.randn(256, V) / 256 ** 0.5 * 3
freq = 1 / (1 + torch.arange(V).float())                                  # some words are frequent
teacher = lambda c: (torch.tanh(emb[c].flatten(1) @ w1) @ w2).log_softmax(1)
words = lambda n, g: torch.multinomial(freq, 3 * n, replacement=True, generator=g).view(n, 3)
ct = words(20000, torch.Generator().manual_seed(99)); lt = teacher(ct)
floor = -(lt.exp() * lt).sum(1).mean().item()

def student(w, D, lr=6e-3, bs=64):
    """One pass over D examples with a schedule that fits D. Returns parameters and exact test loss."""
    torch.manual_seed(0); g = torch.Generator().manual_seed(1); d = max(2, w // 4); S = D // bs
    m = nn.Sequential(nn.Embedding(V, d), nn.Flatten(), nn.Linear(3 * d, w), nn.ReLU(), nn.Linear(w, V))
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=0)
    c = words(D, g); y = torch.multinomial(teacher(c).exp(), 1, generator=g)[:, 0]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / (.05 * S + 1)) * (.05 + .475 * (1 + math.cos(math.pi * i / S))))
    for i in range(S):
        loss = F.cross_entropy(m(c[i * bs:i * bs + bs]), y[i * bs:i * bs + bs])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad(): return sum(p.numel() for p in m.parameters()), -(lt.exp() * m(ct).log_softmax(1)).sum(1).mean().item()

print(f"floor {floor:.3f}, pure guessing {math.log(V):.3f}")
runs = [student(w, 2 ** 16) for w in (4, 8, 16, 32, 64, 128, 256)]
for n, l in runs: print(f"{n:6} parameters: loss {l:.3f}, above the floor {l - floor:.3f}")
```

Output:

```text
floor 1.871, pure guessing 3.466
   252 parameters: loss 2.935, above the floor 1.063
   408 parameters: loss 2.773, above the floor 0.902
   880 parameters: loss 2.602, above the floor 0.730
  2112 parameters: loss 2.355, above the floor 0.484
  5728 parameters: loss 2.165, above the floor 0.293
 17568 parameters: loss 2.097, above the floor 0.225
 59680 parameters: loss 2.082, above the floor 0.210
```

### Fitting and continuing the curve

```python
N, L = np.array(runs).T; small = slice(0, 4)                              # pretend we have only the 4 smallest models
def power(x, y): s, c = np.polyfit(np.log(x), np.log(y), 1); return s, c
s1, c1 = power(N[small], L[small]); s2, c2 = power(N[small], L[small] - floor)
print(f"slope of the loss {s1:.3f}, slope above the floor {s2:.3f}")
for i in (4, 5, 6):
    print(f"{int(N[i]):6} parameters: measured {L[i]:.3f}, predicted without floor {np.exp(c1) * N[i] ** s1:.3f}, with floor {floor + np.exp(c2) * N[i] ** s2:.3f}")
```

Output:

```text
slope of the loss -0.101, slope above the floor -0.363
  5728 parameters: measured 2.165, predicted without floor 2.136, with floor 2.220
 17568 parameters: measured 2.097, predicted without floor 1.907, with floor 2.103
 59680 parameters: measured 2.082, predicted without floor 1.685, with floor 2.020
```

For the largest model, both predictions are too optimistic. The curve without a floor goes to 1.685, below the floor of 1.871, which is impossible. The curve with the floor is much closer, but also too low, because the data have become the bottleneck. A fit cannot warn you of a limit that the small runs did not feel.

### The same measurement with a poor schedule

```python
for lr in (6e-4, 6e-3, 6e-2):
    a, b = student(16, 2 ** 16, lr)[1] - floor, student(256, 2 ** 16, lr)[1] - floor
    print(f"rate {lr}: 880 parameters {a:.3f}, 59,680 parameters {b:.3f}, apparent exponent {math.log(a / b) / math.log(59680 / 880):.2f}")
```

Output:

```text
rate 0.0006: 880 parameters 1.229, 59,680 parameters 0.307, apparent exponent 0.33
rate 0.006: 880 parameters 0.730, 59,680 parameters 0.210, apparent exponent 0.30
rate 0.06: 880 parameters 0.540, 59,680 parameters 1.222, apparent exponent -0.19
```

The learning rate changes the exponent. If all points use one untuned rate, the "law" describes the rate.

### Splitting a budget with the published formula

```python
E, A, a, B, b = 1.69, 406.4, 0.34, 410.7, 0.28                            # fitted values from S1021
loss = lambda n, d: E + A / n ** a + B / d ** b
C = 5.76e23; n = np.logspace(9, 12, 10001); l = loss(n, C / 6 / n); i = l.argmin()
print(f"best by the formula: {n[i] / 1e9:.0f} billion parameters, {C / 6 / n[i] / 1e12:.1f} trillion tokens, loss {l[i]:.3f}")
print(f"70 billion and 1.4 trillion: {loss(70e9, 1.4e12):.3f};  280 billion and 0.3 trillion: {loss(280e9, 3e11):.3f}")
print(f"growth of the best size: C^{b / (a + b):.2f}")
```

Output:

```text
best by the formula: 32 billion parameters, 3.0 trillion tokens, loss 1.931
70 billion and 1.4 trillion: 1.937;  280 billion and 0.3 trillion: 1.993
growth of the best size: C^0.45
```

This is our calculation, not a result of the paper. The formula prefers a smaller model than the one that its authors trained, but the difference in loss is only 0.006. A flat valley makes the best size hard to measure and cheap to miss.

### A mixture of experts

```python
class MoE(nn.Module):
    def __init__(self, d=16, hidden=16, out=4, n=8, k=1):
        super().__init__(); self.n, self.k, self.out = n, k, out
        self.router = nn.Linear(d, n, bias=False)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, out)) for _ in range(n))
    def forward(self, x):
        p = self.router(x).softmax(1); v, i = p.topk(self.k, dim=1)
        w = v if self.k == 1 else v / v.sum(1, keepdim=True)
        y = x.new_zeros(len(x), self.out)
        for j, f in enumerate(self.experts):
            row, place = (i == j).nonzero(as_tuple=True)                   # who was sent to expert j?
            if len(row): y.index_add_(0, row, w[row, place, None] * f(x[row]))
        self.load = F.one_hot(i, self.n).sum((0, 1)) / i.numel()
        self.aux = self.n * (self.load * p.mean(0)).sum()                  # balance loss
        return y

g = torch.Generator().manual_seed(0)                                       # 8 groups, each with its own rule
centre = torch.randn(8, 16, generator=g) * 2; rule = torch.randn(8, 16, 4, generator=g) / 2
def groups(n, g):
    c = torch.randint(0, 8, (n,), generator=g); x = centre[c] + torch.randn(n, 16, generator=g)
    return x, torch.tanh(torch.einsum("ni,nij->nj", x - centre[c], rule[c]))
xt, yt = groups(4000, torch.Generator().manual_seed(9))

def fit(make, balance=0.0, steps=1500, seed=2):
    torch.manual_seed(seed); m = make(); g = torch.Generator().manual_seed(1); opt = torch.optim.AdamW(m.parameters(), 3e-3)
    for _ in range(steps):
        x, y = groups(256, g); loss = F.mse_loss(m(x), y)
        if balance: loss = loss + balance * m.aux
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return m, F.mse_loss(m(xt), yt).item()
dense = lambda h: nn.Sequential(nn.Linear(16, h), nn.ReLU(), nn.Linear(h, 4))
size = lambda m: sum(p.numel() for p in m.parameters())
for name, make, bal in (("dense, small", lambda: dense(16), 0), ("dense, large", lambda: dense(128), 0),
                        ("8 experts, use 1", MoE, 0), ("8 experts, use 1, balance", MoE, 0.01), ("8 experts, use 2, balance", lambda: MoE(k=2), 0.01)):
    m, e = fit(make, bal); active = size(m) if not hasattr(m, "k") else size(m.router) + m.k * size(m.experts[0])
    print(f"{name:26} stored {size(m):4}, active {active:4}, error {e:.3f}", "" if not hasattr(m, "k") else [round(v, 2) for v in m.load.tolist()])
```

Output:

```text
dense, small               stored  340, active  340, error 0.312 
dense, large               stored 2692, active 2692, error 0.122 
8 experts, use 1           stored 2848, active  468, error 0.100 [0.25, 0.24, 0.0, 0.0, 0.0, 0.0, 0.38, 0.12]
8 experts, use 1, balance  stored 2848, active  468, error 0.073 [0.13, 0.24, 0.13, 0.13, 0.01, 0.0, 0.24, 0.12]
8 experts, use 2, balance  stored 2848, active  808, error 0.069 [0.16, 0.12, 0.15, 0.13, 0.1, 0.14, 0.14, 0.07]
```

The mixture stores as much as the large dense network and calculates about as much as the small one. Here it beats both, because the made-up data really consist of 8 groups. Real data give no such guarantee.

**The settings that matter**

| Setting | Meaning | Values in practice | What changes |
|---|---|---|---|
| `n` | Number of experts | 8 in Mixtral [S1025] | More knowledge stored, more memory, harder to balance |
| `k` | Experts for each token | 1 in Switch, 2 in Mixtral | Arithmetic grows with *k* |
| `balance` | Weight of the balance loss | 0.01 in Switch [S1024] | Too small: idle experts. Too large: the router ignores the content |
| capacity factor | Spare places for each expert | 1.0 to 2.0 in Switch | Small: more dropped tokens. Large: wasted time |
| `torch.topk(k, dim)` | Chooses the *k* largest | `dim`: last axis [S1027] | A wrong axis chooses tokens in place of experts |

### A state space layer in three forms

```python
def discretise(a, b, delta):
    keep = torch.exp(a * delta); return keep, (keep - 1) / a * b
a, b, c = torch.tensor(-0.5), torch.tensor(1.0), torch.tensor(1.0)
for delta in (1.0, 4.0, 0.1):
    k, e = discretise(a, b, delta); print(f"step {delta}: keep {k:.3f}, take in {e:.3f}")

keep, enter = discretise(a, b, 1.0); torch.manual_seed(0); x = torch.randn(1000)
h, y1 = 0.0, []
for v in x: h = keep * h + enter * v; y1.append(c * h)                      # 1. recurrence
kernel = c * keep ** torch.arange(1000) * enter                             # 2. convolution
y2 = torch.fft.irfft(torch.fft.rfft(kernel, 2000) * torch.fft.rfft(x, 2000), 2000)[:1000]
def scan(k, u):                                                             # 3. combine steps in pairs
    n, s = len(k), 1; rounds = 0
    while s < n:
        k, u = torch.cat([k[:s], k[s:] * k[:-s]]), torch.cat([u[:s], k[s:] * u[:-s] + u[s:]]); s *= 2; rounds += 1
    return u, rounds
y3, rounds = scan(keep.expand(1000), enter * x)
print("largest difference:", f"{max((torch.stack(y1) - y2).abs().max(), (torch.stack(y1) - y3).abs().max()).item():.0e}", "| rounds of the scan:", rounds)
```

Output:

```text
step 1.0: keep 0.607, take in 0.787
step 4.0: keep 0.135, take in 1.729
step 0.1: keep 0.951, take in 0.098
largest difference: 1e-06 | rounds of the scan: 10
```

All three give the same output, apart from rounding. The recurrence needs 1,000 steps in a row, the scan only 10 rounds. The scan also works when `keep` differs at every step, and the convolution does not. This simple scan does about *n* log *n* operations in total. More careful versions need only about *n*.

### Fixed against selective memory

```python
class Memory(nn.Module):
    def __init__(self, selective, d=16):
        super().__init__(); self.selective = selective
        self.inp = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, d)); self.out = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))
        self.rate = nn.Parameter(torch.linspace(-3, 1, d)); self.step = nn.Linear(2, d)
    def forward(self, x):
        u, h = self.inp(x), 0
        delta = F.softplus(self.step(x if self.selective else torch.zeros_like(x)))
        keep = torch.exp(-self.rate.exp() * delta)
        for t in range(x.shape[1]): h = keep[:, t] * h + (1 - keep[:, t]) * u[:, t]
        return self.out(h)[:, 0]

def marked(n, T, g):                                                         # answer: the last marked value
    v = torch.randn(n, T, generator=g); k = torch.rand(n, T, generator=g) < 0.2; k[:, 0] = True
    last = torch.where(k, torch.arange(T), 0).max(1).values
    return torch.stack([v, k.float()], 2), v[torch.arange(n), last]

for selective in (False, True):
    torch.manual_seed(0); m = Memory(selective); opt = torch.optim.AdamW(m.parameters(), 5e-3); g = torch.Generator().manual_seed(0)
    for _ in range(1000):
        x, y = marked(64, 24, g); loss = F.mse_loss(m(x), y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    with torch.no_grad(): r = [F.mse_loss(m(q), z).item() for T in (24, 200) for q, z in [marked(1000, T, torch.Generator().manual_seed(5))]]
    print(f"{'selective' if selective else 'fixed':10} error at length 24: {r[0]:.3f}, at length 200: {r[1]:.3f}")
```

Output:

```text
fixed      error at length 24: 0.195, at length 200: 0.148
selective  error at length 24: 0.015, at length 200: 0.016
```

Both have the same layers. Only the selective one lets the mark control the step length. A model that always answers 0 has an error of about 1.

### Common errors and how to fix them

```python
torch.randn(4, 8).softmax(1).topk(9, dim=1)  # error
```

Output:

```text
RuntimeError: selected index k out of range
```

You cannot choose 9 of 8 experts. Check *k* ≤ *n*.

```python
k, e = discretise(torch.tensor(0.5), b, 1.0); h = 0.0
for _ in range(200): h = k * h + e * 1.0
print("state after 200 steps with a positive a:", h.item())
```

Output:

```text
state after 200 steps with a positive a: inf
```

A positive *a* makes the state grow without limit. Store the rate as *a* = −exp(*r*), so that it can never become positive, as in the class above.

Other errors:

- The router gets no gradient from the task. With *k* = 1 and weights divided by their sum, each weight is exactly 1. Multiply by the probability itself.
- The convolution gives wrong values at the start: the Fourier transform treats the sequence as a circle. Fill up with zeros to twice the length, as above.

### Practice examples

**Practice 1.** A smooth skill and a sudden score.

```python
for p in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99): print(f"one step right {p:.2f}   ten steps right {p ** 10:.3f}")
```

Output:

```text
one step right 0.50   ten steps right 0.001
one step right 0.70   ten steps right 0.028
one step right 0.80   ten steps right 0.107
one step right 0.90   ten steps right 0.349
one step right 0.95   ten steps right 0.599
one step right 0.99   ten steps right 0.904
```

**Practice 2.** How many tokens are dropped if the router spreads them at random?

```python
torch.manual_seed(0)
for factor in (1.0, 1.25, 2.0):
    lost = []
    for _ in range(200):
        load = torch.bincount(torch.randint(0, 8, (256,)), minlength=8); lost.append((load - int(256 / 8 * factor)).clamp(min=0).sum().item() / 256)
    print(f"capacity factor {factor}: {np.mean(lost):.2%} dropped")
```

Output:

```text
capacity factor 1.0: 6.46% dropped
capacity factor 1.25: 0.49% dropped
capacity factor 2.0: 0.00% dropped
```

**Practice 3.** How far can a layer look back? The steps until 1% of the influence is left.

```python
for keep in (0.9, 0.99, 0.999): print(keep, math.ceil(math.log(0.01) / math.log(keep)), "steps")
```

Output:

```text
0.9 44 steps
0.99 459 steps
0.999 4603 steps
```

**Practice 4.** Compare what must be stored while generating: attention against a fixed state.

```python
def cache(n, layers=32, width=4096): return n * layers * 2 * width * 2 / 1e9        # keys and values, 2 bytes each
state = 32 * (2 * 4096) * 16 * 2 / 1e9                                              # 32 layers, 8,192 channels, 16 numbers each
for n in (1_000, 100_000): print(f"{n:7,} tokens: attention {cache(n):6.2f} GB, fixed state {state:.3f} GB")
```

Output:

```text
  1,000 tokens: attention   0.52 GB, fixed state 0.008 GB
100,000 tokens: attention  52.43 GB, fixed state 0.008 GB
```

**Practice 5.** Matrix states use the matrix exponential. Check that two small steps equal one large one.

```python
A2 = torch.tensor([[-0.1, 1.0], [-1.0, -0.1]])                                      # fades and rotates
half = torch.linalg.matrix_exp(A2 * 0.5); print(torch.allclose(half @ half, torch.linalg.matrix_exp(A2), atol=1e-6))
print("sizes of the eigenvalues:", [round(v, 3) for v in torch.linalg.eigvals(torch.linalg.matrix_exp(A2)).abs().tolist()])
```

Output:

```text
True
sizes of the eigenvalues: [0.905, 0.905]
```

## Common mistakes

:::warning Continuing a line far beyond the data
A straight line over two orders of magnitude does not promise a third. Give an interval, and name the limits that small runs cannot feel: data, floor, hardware.
:::

:::warning Fitting untuned runs
If the learning rate or the schedule is wrong for some sizes, the exponent is wrong too. Tune at several sizes.
:::

:::warning Comparing total parameters
For speed compare active parameters, for memory compare stored ones. One number is never enough for a mixture.
:::

:::warning Taking the 20 tokens rule as a law of nature
It is the result of one study for one kind of text, one design and the training budget alone. If the model will be used a lot, longer training of a smaller model can be cheaper overall.
:::

## Key points

:::key Scaling laws
Loss falls as a power of parameters, data and compute, with small exponents. They are fitted, not derived.
:::

:::key The split of a budget
At the best point, neither model nor data is the only bottleneck. For language models, one large study found that both should grow equally.
:::

:::key Tuning decides exponents
The first and the second study differed largely because of learning rate schedules.
:::

:::key Mixture of experts
Many parameters stored, few used. Watch the load of the experts, the dropped tokens and the memory.
:::

:::key State space models
A linear recurrence with a fixed state. It can be calculated as a convolution or as a scan. Selection lets the input decide what is kept.
:::

## Exam practice

**Short questions**

1. *A loss follows L ∝ N^(−0.076). By what factor must N grow to lower the loss by 20%?* (3 marks)

   **Model answer:** We need *f*^(−0.076) = 0.8, so *f* = 0.8^(−1/0.076) = e^(0.2231/0.076) = e^2.936 = 18.8. About 19 times.

2. *What are the total and active parameters of a layer with 16 experts of 1 million parameters each, of which 2 are used? Which number decides the memory?* (3 marks)

   **Model answer:** Total: 16 million, plus the router. Active: 2 million, plus the router. The total decides the memory, because any expert may be needed. The active number decides the arithmetic.

3. *Why does a router without a balance loss often leave experts idle?* (3 marks)

   **Model answer:** An expert that is chosen more often is trained more and becomes better, so it is chosen even more. An expert that is never chosen gets no gradient. The choice itself is a step without a useful gradient.

4. *Compute ā and b̄ for a = −1, b = 1, Δ = 0.5.* (3 marks)

   **Model answer:** *ā* = e^(−0.5) = 0.607. *b̄* = (0.607 − 1)/(−1) = 0.393.

**Long questions**

5. *Let L = E + A/N^α + B/D^β with the budget C = 6ND. Derive the condition for the best N and its growth with C. Then explain why two studies could reach different advice, and what this means for your own fits.* (10 marks)

   **Model answer:** Write *D* = *C*/(6*N*). Then *L* = *E* + *A N*^(−*α*) + *B* (6*N*/*C*)^*β*. The slope with respect to log *N* is −*α A N*^(−*α*) + *β B D*^(−*β*). Setting it to 0 gives *α A*/*N*^*α* = *β B*/*D*^*β*. So *N*^*α* ∝ *D*^*β* ∝ (*C*/*N*)^*β*, which gives *N*^(*α*+*β*) ∝ *C*^*β* and *N* ∝ *C*^(*β*/(*α*+*β*)). If *α* = *β*, both grow as *C*^0.5. The first study found *C*^0.73. Its runs shared one schedule, so runs with less data were stopped too early in their schedule and looked worse. This biased the advice towards larger models and little data. Also, most of its models were small. For your own fits: tune at each size, match the schedule to the length, estimate the floor, give intervals, and test the prediction with one run outside the range of the fit.

6. *A team must process sensor records with 200,000 steps. Compare attention, a fixed state space model and a selective one. Choose one, and describe two experiments that could prove your choice wrong.* (10 marks)

   **Model answer:** Attention over all pairs needs 4 × 10¹⁰ comparisons for each head and layer, and its memory during use grows with the length. It can look up any old detail. A fixed state space model costs about *n* log *n*, runs with a fixed state, and suits smooth signals whose useful time scale is known. It cannot react to rare events. A selective model costs about *n* and can keep a rare event and ignore noise. It is a good first choice if important events are rare and irregular. For smooth signals such as sound, the fixed one may be better [S1026]. Experiment 1: train all three with equal tuning on records cut to a length that attention can handle. If attention is clearly better there, the state loses details that matter. Experiment 2: test on records in which the important event lies 100, 10,000 and 150,000 steps back. If the accuracy falls with the distance, the memory fails. Also compare with a simple baseline on summary numbers.

## Sources

- [S1020] Kaplan and others, scaling laws, 2020 (preprint)
- [S1021] Hoffmann and others, Chinchilla, 2022
- [S1022] Besiroglu and others, replication of the Chinchilla fit, 2024 (preprint)
- [S1023] Schaeffer, Miranda and Koyejo, emergent abilities, 2023
- [S1024] Fedus, Zoph and Shazeer, Switch Transformers, 2022
- [S1025] Jiang and others, Mixtral, 2024 (preprint)
- [S1026] Gu and Dao, Mamba, 2023 (preprint)
- [S1027] PyTorch 2.16, documentation texts, read in the installed package

Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
