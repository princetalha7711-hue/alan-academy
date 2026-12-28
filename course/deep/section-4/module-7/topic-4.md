# Topic 4: Adapting large models

## What you will learn

By the end of this topic you can:

- say what full fine-tuning costs in memory, and what it can destroy
- derive why LoRA starts exactly at the old model, count its parameters, and build it in ten lines
- choose a rank, a scale and target layers, and test the choice honestly
- explain the steps from a pretrained model to one that follows instructions
- derive the DPO loss, predict what its setting β does, and check the prediction in code
- explain why a higher reward score can mean a worse model

**What you need first:** the transformer block and pretraining (Topics 2 and 3 of this module), freezing and fine-tuning (Module 5, Topic 4), AdamW (Module 3, Topic 4) and matrix products (Module 1, Topic 2).

## The idea in plain words

A pretrained language model continues text. It is not yet a helpful assistant, and it does not know your company's style. **Adaptation** means changing a pretrained model a little so that it does a certain job.

There are three questions, and they are separate:

1. **What** do we show the model? More plain text, instructions with good answers, or pairs of answers with a choice between them.
2. **Which numbers** may change? All of them, or only a few new ones.
3. **How far** may the model move from where it started?

**An everyday comparison.** Think of a printed textbook. You can print a new edition: every page may change, and you must store the whole book again. Or you can add thin notes on clear film over the pages. The film weighs little, you can take it off, and you can own several films for one book. The second way is LoRA.

**Where the comparison stops being true.** A note on one page does not change the other pages. A small change of the weights can change the model's behaviour everywhere, also on tasks you never looked at.

## Formal definition

:::definition Full fine-tuning
**Full fine-tuning** continues training a pretrained model on new data with all its weights free to change.
:::

:::definition Low-rank adaptation (LoRA)
In **LoRA** the pretrained matrix **W₀** is frozen. A change **ΔW** = (α/r) · **BA** is added to it, where **B** and **A** are thin trained matrices with an inner size *r* much smaller than the sizes of **W₀**. The number *r* is called the **rank**.
:::

:::formula A linear layer with LoRA
**h = W₀x + (α / r) · B(Ax)**

- **x**: input vector with *k* entries; **h**: output vector with *d* entries
- **W₀**: frozen weights, shape (*d*, *k*)
- **A**: shape (*r*, *k*), starts random; **B**: shape (*d*, *r*), starts at zero
- *r*: the rank; α: a fixed number that sets the strength of the change
- trained numbers: *r*(*d* + *k*) in place of *dk*
:::

:::definition Instruction tuning
**Instruction tuning** (also called supervised fine-tuning, SFT) trains a pretrained model on pairs of an instruction and a good answer, with the usual next-token loss on the answer.
:::

:::definition Preference tuning
**Preference tuning** changes a model with comparisons: for the same prompt, people (or another model) said which of two answers is better.
:::

The LoRA formulas and start values follow [S751]. The two kinds of tuning follow the three-step method in [S752].

## How it works

### Full fine-tuning

Nothing new is needed: load the weights, use a small learning rate, continue. The trouble is size. AdamW stores two running averages for every trained weight (Module 3, Topic 4). With 4 bytes for each number, a model with 7 billion weights needs:

| Part | Full fine-tuning | LoRA with 0.1% trained numbers |
|---|---|---|
| weights | 28 GB | 28 GB |
| gradients | 28 GB | 0.03 GB |
| two averages of AdamW | 56 GB | 0.06 GB |
| **sum** | **112 GB** | **about 28 GB** |

This is our own arithmetic. The activations saved for the backward pass come on top in both cases. Each adapted copy also costs 28 GB of disk.

The second trouble is **catastrophic forgetting**: training on the new data alone removes old abilities, because nothing in the loss protects them. In the code below a tiny model loses two old tasks completely. The strongest simple defence is to mix some old data into the new.

### LoRA

**Why could a thin matrix be enough?** The authors' hypothesis: the change needed for a new task has a low "intrinsic rank", so a few directions hold most of it [S751]. This is a hypothesis about the *change*, not about the weights themselves, which are not low-rank.

![Diagram. A large grey square W0 with 8 by 8 numbers, frozen, plus alpha over r times a thin tall orange matrix B, 8 by 2, which starts at zero, times a flat blue matrix A, 2 by 8, which starts random. 32 numbers are trained in place of 64.](images/topic-4-lora.svg)

*What to notice: B times A has the same shape as W₀, but it is described by far fewer numbers. The saving grows with the size of the layer.*

**Why start B at zero, and not A too?** Let **G** be the gradient of the loss for the full matrix **W** = **W₀** + (α/r)**BA**. The chain rule gives:

:::formula Gradients of the two thin matrices
**∂L/∂B = (α/r) · G Aᵀ** and **∂L/∂A = (α/r) · Bᵀ G**

- **G**: ∂L/∂**W**, shape (*d*, *k*)
- With **B** = 0 the change is 0, so training starts exactly at the old model
- With **B** = 0 and **A** random, ∂L/∂**B** is not zero, so learning can begin
- With both at zero, both gradients are zero for ever, and nothing is learned
:::

**The scale α/r.** The paper sets α to the first rank it tries and does not tune it. Dividing by *r* reduces the need to search again for a learning rate when the rank changes [S751].

**How small does it get?** GPT-3 has 175 billion weights. With r = 4 on the query and value matrices of all layers, the saved file shrank from 350 GB to **35 MB**, and training memory fell from 1.2 TB to 350 GB [S751]. Notice the second pair: the frozen weights must still be in memory. **QLoRA** attacks that part. It stores the frozen weights with 4 bits each and trains LoRA matrices on top. A model with 65 billion weights could then be tuned on one 48 GB graphics card [S755].

**Merging.** After training, compute **W** = **W₀** + (α/r)**BA** once and store it in place of **W₀**. The model then runs exactly as fast as before. To change the task, subtract this change and add another. The price: a merged model serves one task, so a batch with different tasks needs unmerged matrices and some extra time [S751].

**What rank?** On two test tasks with GPT-3, ranks from 1 to 64 gave nearly the same accuracy, for example **73.4%** and **73.5%** on one of them. The authors warn that a small rank may not suit a task that is far from the pretraining, such as a new language [S751]. Our tiny model shows such a case.

![Left: right answers on a new task against LoRA rank. Rank 1 gives almost 0 percent, rank 2 about 8, rank 4 about 59 with a wide spread between runs, rank 8 about 92 and rank 16 about 95. Full fine-tuning reaches 99 percent. Right: share of the squared change of four weight matrices held by the first directions. Eight of 48 directions hold 85 to 94 percent.](images/topic-4-ranks.svg)

*What to notice: full tuning made a change that is mostly, but not exactly, low-rank. The LoRA runs become useful at about the rank where the right-hand curves flatten. Every run had 150 steps; with 300 steps, as in the code below, rank 4 does much better.*

The right-hand picture uses the **singular value decomposition**. It splits a matrix into directions, ordered by strength. The sum of the squared strengths equals the sum of all squared entries.

**What is the honest comparison?** A study of programming and mathematics found that LoRA in usual low-rank settings learned clearly less than full tuning, but kept more of the model's other abilities. Full tuning made changes with a rank 10 to 100 times larger than usual LoRA ranks [S754]. So LoRA is not "the same for free". It is a point on a trade-off between learning and forgetting, and the best rank for a new problem cannot yet be computed in advance.

### Instruction and preference tuning

A well-known recipe from 2022 has three steps [S752]:

| Step | Data | What is trained |
|---|---|---|
| 1. Instruction tuning | about 13,000 prompts, with answers shown by people | the language model, with next-token loss |
| 2. Reward model | about 33,000 prompts, with answers ranked by people | a second model that gives an answer one number |
| 3. Reinforcement learning | about 31,000 prompts, no answers | the language model, to get a high reward without moving far |

People then preferred the answers of a tuned model with **1.3 billion** weights to those of the untuned GPT-3 with 175 billion [S752]. The size was not the problem. The goal of the training was.

**Step 1 in detail.** Prompt and answer are joined into one sequence, with special tokens between them. The labels of the prompt are usually masked, so that only answer tokens count in the loss. Otherwise the model would also spend effort on imitating users.

**Step 2: from choices to numbers.** The Bradley-Terry model turns a choice into a probability [S753].

:::formula Preference model
**P(answer 1 is preferred) = σ(r₁ − r₂)**

- r₁, r₂: the rewards of the two answers to the same prompt
- σ: the sigmoid function
- Only the difference counts. Adding 5 to both rewards changes nothing
:::

A reward model is trained to make −log σ(r_w − r_l) small, where *w* is the chosen (winning) and *l* the rejected (losing) answer [S752].

**Step 3: high reward, but stay close.** In **reinforcement learning** nobody shows the right answer. The model writes an answer, receives a reward, and is changed so that answers with a high reward become more likely. The goal here is: maximise the average reward minus β times the **KL divergence** between the new and the old model. The KL divergence is the average of log(π(y)/π_ref(y)) over answers *y* from the new model π. It is 0 when the two agree. The best possible model for this goal is known [S753]:

:::formula The best model for reward with a penalty
**π\*(y | x) = π_ref(y | x) · exp(r(x, y) / β) / Z(x)**

- π_ref: the starting model, called the reference
- r(x, y): the reward of answer *y* to prompt *x*
- β: the price of moving away. Large β: stay close
- Z(x): the number that makes the probabilities add up to 1
:::

**DPO** (direct preference optimisation) uses a neat consequence. Take the logarithm and solve for the reward: r = β · log(π\*/π_ref) + β · log Z(x). In the *difference* of two rewards for the same prompt, Z(x) disappears. So the language model itself can play the part of the reward model, and no reinforcement learning is needed [S753].

:::formula DPO loss for one pair
**L = −log σ( β · [ log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l) ] )**

- y_w, y_l: the chosen and the rejected answer to one prompt
- π(y): probability of the whole answer, so log π(y) is a sum over its tokens
- π_ref: the frozen starting model
- β: as above. The paper used 0.1 in most tests and 0.5 for summaries
:::

**What does β do, exactly?** Suppose a prompt has only two answers, and people choose the first with probability *p*. Write z for the number inside σ. The average loss −p log σ(z) − (1 − p) log σ(−z) is smallest where σ(z) = p, so e^z = p/(1 − p). Solving for the model gives our own small result:

**new odds = old odds × (p / (1 − p))^(1/β)**

With old odds 1 : 1 and p = 0.9, the factor is 9^(1/β). β = 1 gives 9 : 1, or 90%. β = 0.5 gives 81 : 1, or 98.8%. β = 2 gives 3 : 1, or 75%.

![Share of the preferred answer after DPO against beta. The theory curve falls from nearly 100 percent at beta 0.3 over 90 percent at 1 to 67 percent at 3. Seven measured points lie on or up to four points below the curve. Before DPO the share was 49 percent.](images/topic-4-dpo.svg)

*What to notice: with small β the model almost always gives the preferred answer, although one person in ten chose the other. The minority disappears.*

**If everybody agrees,** p = 1 and the best odds are infinite. The loss then never reaches its minimum, and the model keeps moving away from the reference as long as you train. This is why early stopping and a look at general ability matter.

**A score is not the goal.** A reward model is only an imperfect copy of human judgement. If you optimise it too hard, the true quality falls, a form of **Goodhart's law**: a measure that becomes a target stops being a good measure [S757].

![Simulation with invented numbers. The score from the reward model of the chosen answer rises from 0 to about 27 as the number of answers to choose from grows from 1 to 4,096. The true quality first rises to about 1.1 at 32 answers and then falls almost to 0.](images/topic-4-proxy.svg)

*What to notice: this is a simulation, not a real model, and the vertical axis is squeezed at the top. The score has rare large errors. With many answers to choose from, the winner is usually an error, not a good answer.*

**Open problems.** Whose preferences? The authors of the 2022 method say openly that their model follows about 40 hired labellers, the researchers' instructions and early customers, not mankind [S752]. Labellers agreed with one another only about **73%** of the time [S752]. How to combine people who truly disagree, how to notice over-optimisation without a "true" score, and how to judge skill beyond what the labeller can check are all unsolved.

## Examples

:::example 1. Simple: count the numbers of LoRA
A layer maps 1,024 inputs to 1,024 outputs: 1,048,576 weights. With r = 8, LoRA trains 8 × (1,024 + 1,024) = **16,384** numbers, or 1.6%. With r = 512 it would train 1,048,576, the same as the full layer. A larger rank makes no sense.
:::

:::example 2. In between: one DPO step by hand
Reference: log π_ref(y_w) = −4 and log π_ref(y_l) = −3. After some training: −3 and −5. The ratios are +1 and −2, and their difference is 3. With β = 0.5, z = 1.5, σ(1.5) = 0.818, and the loss is −log 0.818 = **0.201**. At the start both ratios are 0, so the loss is always log 2 = 0.693, for every β.
:::

:::example 3. In between: which method for which wish?
"Answer in our house style": instruction tuning with a few hundred to a few thousand good examples, and LoRA. "Know yesterday's prices": no tuning at all, because facts change daily. Topic 5 shows retrieval for this. "Of two correct answers, prefer the shorter": preference pairs.
:::

:::example 4. Realistic: a plan for a support team
Imagine a shop with 3,000 past chats rated by staff. Remove personal data. Split by *customer*, so that no customer is in two parts. Tune LoRA with ranks 8 and 32 on the good answers, with prompt labels masked. Compare both with the untuned model plus a good prompt, on 200 held-out questions judged blindly. Also run a fixed set of general questions, to see what was forgotten. Only then consider preference pairs.
:::

## Real-world use

:::realworld Tech: assistants that follow instructions
In OpenAI's 2022 study, people preferred the tuned 175-billion model to the untuned one in **85%** (± 3) of comparisons. On tasks with a given text, invented statements fell from 41% to 21% of answers. Some general tests got worse, and mixing pretraining steps into the tuning reduced this loss [S752]. These are the company's own figures.
:::

:::realworld Medicine: a general model adapted to clinical questions
Researchers adapted a model with 540 billion weights to medicine by training only a small set of new input vectors on a few examples. The result was encouraging, but still inferior to clinicians, and human judges found gaps that multiple-choice tests did not show [S758].
:::

:::realworld Research: tuning on one graphics card
With 4-bit frozen weights and LoRA, a university group tuned a family of chat models in 24 hours on a single card. The same authors warn that chatbot benchmarks of the time were not trustworthy measures of quality [S755].
:::

:::realworld Business: one base, many customers
Imagine a software company with 200 customers, each with its own style. Full copies of a 14 GB model need 2,800 GB. Adapters of 20 MB need 4 GB, plus one shared base. Each customer's data also stays in its own adapter, which can be deleted on request.
:::

## Code

The code ran with PyTorch 2.16 on a CPU. No model is downloaded: we pretrain a tiny transformer on made-up digit strings and then adapt it.

### A tiny pretrained model

Each sequence is a command, four digits, a marker and an answer. `COPY` repeats the digits, `REV` reverses them. `ANY` allows both, and the training data uses each half of the time. `ADD` (add 1 to each digit, 9 becomes 0) is **not** in the pretraining.

```python
import copy, math, torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)

N, COPY, REV, ADD, ANY, EQ = 4, 10, 11, 12, 13, 14

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(self, x):
        b, t, d = x.shape
        z = self.n1(x)
        q, k, v = [f(z).view(b, t, self.h, -1).transpose(1, 2) for f in (self.q, self.k, self.v)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))

class TinyLM(nn.Module):
    def __init__(self, vocab=15, d=48, h=4, layers=2, length=10):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(length, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
    def forward(self, ids):
        x = self.tok(ids) + self.pos.weight[:ids.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

def make(n, cmd):
    x = torch.randint(0, 10, (n, N))
    y = {COPY: x, REV: x.flip(1), ADD: (x + 1) % 10,
         ANY: torch.where(torch.rand(n, 1) < 0.5, x, x.flip(1))}[cmd]
    return torch.cat([torch.full((n, 1), cmd), x, torch.full((n, 1), EQ), y], 1)

torch.manual_seed(0)
for cmd in (COPY, REV, ADD):
    print(make(1, cmd)[0].tolist())
```

Output:

```text
[10, 4, 9, 3, 0, 14, 4, 9, 3, 0]
[11, 9, 7, 3, 7, 14, 7, 3, 7, 9]
[12, 1, 6, 6, 9, 14, 2, 7, 7, 0]
```

The blocks are the pre-norm decoder blocks of Topic 2. Next comes the training function, with the masked labels of instruction tuning.

```python
def labels(seq, mask_prompt=True):
    lab = seq[:, 1:].clone()
    if mask_prompt:
        lab[:, :N + 1] = -100
    return lab

def fit(model, cmds, steps, lr, batch=96):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for i in range(steps):
        opt.param_groups[0]["lr"] = lr * (1 - i / steps)
        seq = torch.cat([make(batch // len(cmds), c) for c in cmds])
        loss = F.cross_entropy(model(seq[:, :-1]).flatten(0, 1), labels(seq).flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

@torch.no_grad()
def accuracy(model, cmd, n=500):
    seq = make(n, cmd)
    g = seq[:, :N + 2]
    for _ in range(N):
        g = torch.cat([g, model(g)[:, -1].argmax(-1, keepdim=True)], 1)
    return (g == seq).all(1).float().mean().item()

base = fit(TinyLM(), [COPY, REV, ANY], 700, 4e-3)
print("numbers in the model:", sum(p.numel() for p in base.parameters()))
for name, cmd in (("copy", COPY), ("reverse", REV), ("add one", ADD)):
    print(f"{name:8s} {accuracy(base, cmd):.1%}")
```

Output:

```text
numbers in the model: 58176
copy     100.0%
reverse  100.0%
add one  0.0%
```

`accuracy` lets the model write its own answer token by token, and counts an answer only if all four digits are right.

**The setting `ignore_index` of `F.cross_entropy`** (default −100): positions with this label add nothing to the loss and are not counted in the average. See what the mask removes:

```python
seq = make(300, COPY)
logits = base(seq[:, :-1]).flatten(0, 1)
print("labels of one sequence:", labels(seq)[0].tolist())
print("loss on the answer only:", round(F.cross_entropy(logits, labels(seq).flatten()).item(), 3))
print("loss on every position: ", round(F.cross_entropy(logits, labels(seq, False).flatten()).item(), 3))
```

Output:

```text
labels of one sequence: [-100, -100, -100, -100, -100, 3, 6, 0, 7]
loss on the answer only: 0.001
loss on every position:  3.726
```

The digits of the prompt are random, so nobody can predict them. The best possible loss on such a digit is log 10 = 2.30, and this model is worse, because it was never trained on those positions. Without the mask, this large loss would push the weights around for nothing.

### Full fine-tuning, and what it destroys

```python
def report(name, model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name:22s} trained {n:6d}   add {accuracy(model, ADD):6.1%}   copy {accuracy(model, COPY):6.1%}   reverse {accuracy(model, REV):6.1%}")

torch.manual_seed(1)
full = fit(copy.deepcopy(base), [ADD], 150, 1e-3, 64)
report("full, new task only", full)
with torch.no_grad():
    seq = make(500, COPY)
    guess = full(seq[:, :-1])[:, N + 1:].argmax(-1)
print("COPY answered by adding one:", f"{(guess == (seq[:, 1:N + 1] + 1) % 10).float().mean().item():.1%} of digits")
mixed = fit(copy.deepcopy(base), [ADD, COPY, REV], 400, 2e-3)
report("full, old data mixed in", mixed)
```

Output:

```text
full, new task only    trained  58176   add 100.0%   copy   0.0%   reverse   0.0%
COPY answered by adding one: 99.6% of digits
full, old data mixed in trained  58176   add 100.0%   copy 100.0%   reverse 100.0%
```

After 150 steps the new task works, and both old tasks are gone. Now the model adds one even when the command says copy. With old examples mixed in, it needs more steps, but keeps all three.

### LoRA from scratch

```python
class LoRA(nn.Module):
    def __init__(self, base, r=8, alpha=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(r))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

def add_lora(model, r=8, alpha=8, targets=("q", "v")):
    model.requires_grad_(False)
    for b in model.blocks:
        for t in targets:
            setattr(b, t, LoRA(getattr(b, t), r, alpha))
    return model

torch.manual_seed(1)
lora = add_lora(copy.deepcopy(base))
seq = make(4, COPY)
print("same as the base at the start:", torch.equal(lora(seq), base(seq)))
for r in (1, 2, 4, 8):
    torch.manual_seed(1)
    lora = fit(add_lora(copy.deepcopy(base), r), [ADD], 300, 5e-3, 64)
    report(f"LoRA r={r}", lora)
```

Output:

```text
same as the base at the start: True
LoRA r=1               trained    384   add   0.6%   copy   0.0%   reverse   0.0%
LoRA r=2               trained    768   add  19.0%   copy   0.0%   reverse   0.0%
LoRA r=4               trained   1536   add  97.8%   copy   0.0%   reverse   0.0%
LoRA r=8               trained   3072   add 100.0%   copy   0.0%   reverse   0.0%
```

- `x @ A.T @ B.T` is computed from left to right, so the full (*d*, *k*) matrix is never built during training.
- The rank decides whether this task can be learned at all.
- LoRA forgot the old tasks too. In this toy the tasks compete directly, so a small number of trained weights is no protection. The study in [S754] found *less* forgetting for large models, not none.

There is one real difference: the base is untouched.

```python
def switch(model, on):
    for m in model.modules():
        if isinstance(m, LoRA):
            m.scale = m.scale_on if on else 0.0

for m in lora.modules():
    if isinstance(m, LoRA):
        m.scale_on = m.scale
switch(lora, False)
report("adapter switched off", lora)
switch(lora, True)
report("adapter switched on", lora)
```

Output:

```text
adapter switched off   trained   3072   add   0.0%   copy 100.0%   reverse 100.0%
adapter switched on    trained   3072   add  99.2%   copy   0.0%   reverse   0.0%
```

**Settings.** The left column names our class, the right columns the widely used PEFT library. We did not run PEFT here. Names and defaults come from its documentation as stored in December 2026, with 0.22.0 as the latest stable release [S756]. Check them for your version.

| Ours | In PEFT's `LoraConfig` | Default there | What changes |
|---|---|---|---|
| `r` | `r` | 8 | Larger: can learn more, trains and stores more |
| `alpha` | `lora_alpha` | 8 | Larger: stronger change, similar to a larger learning rate |
| `targets` | `target_modules` | `None`: chosen by the type of model | More layers: more room to learn. `"all-linear"` takes all linear layers except the output layer |
| none | `lora_dropout` | 0.0 | Above 0: some regularisation for small data |
| none | `bias` | `"none"` | `"all"` also trains biases, and then switching off the adapter no longer gives back the exact base |
| `scale` | `use_rslora` | `False` | `True` divides α by √r and not by r |

### Merging, and measuring the rank of the change

```python
def merge(model):
    for b in model.blocks:
        for t in ("q", "v"):
            m = getattr(b, t)
            if isinstance(m, LoRA):
                m.base.weight.data += m.scale * m.B.data @ m.A.data
                setattr(b, t, m.base)
    return model

seq = make(200, ADD)
before = lora(seq)
merged = merge(copy.deepcopy(lora))
print("largest difference after merging:", f"{(before - merged(seq)).abs().max().item():.0e}")
print("numbers in the merged model:", sum(p.numel() for p in merged.parameters()))

for name, model in (("LoRA r=8", merged), ("full", full)):
    change = (model.blocks[1].v.weight - base.blocks[1].v.weight).detach()
    s = torch.linalg.svdvals(change) ** 2
    print(f"{name:9s} share of the squared change in the first 4, 8, 16 of 48 directions:",
          [f"{s[:k].sum() / s.sum():.2f}" for k in (4, 8, 16)])
```

Output:

```text
largest difference after merging: 8e-06
numbers in the merged model: 58176
LoRA r=8  share of the squared change in the first 4, 8, 16 of 48 directions: ['0.94', '1.00', '1.00']
full      share of the squared change in the first 4, 8, 16 of 48 directions: ['0.61', '0.87', '0.97']
```

The difference is only rounding. The LoRA change cannot have more than 8 directions. The change from full tuning uses more, but the first 8 hold most of it.

### Preference tuning with DPO

For the command `ANY` the base gives a copy or a reversal, each about half of the time. Suppose people see both and choose the reversal in **90%** of cases. The DPO loss needs the log-probability of a whole answer.

```python
def logp(model, seq):
    lp = F.log_softmax(model(seq[:, :-1])[:, N + 1:], -1)
    return lp.gather(-1, seq[:, N + 2:, None]).squeeze(-1).sum(1)

def pairs(n, p):
    x = torch.randint(0, 10, (n, N))
    head = torch.cat([torch.full((n, 1), ANY), x, torch.full((n, 1), EQ)], 1)
    rev, cop = torch.cat([head, x.flip(1)], 1), torch.cat([head, x], 1)
    c = torch.rand(n, 1) < p
    return torch.where(c, rev, cop), torch.where(c, cop, rev)

def dpo_loss(pw, pl, ref_w, ref_l, beta):
    return -F.logsigmoid(beta * ((pw - ref_w) - (pl - ref_l))).mean()

@torch.no_grad()
def share(model):
    torch.manual_seed(9)
    rev, cop = pairs(500, 1.0)
    return torch.sigmoid(logp(model, rev) - logp(model, cop)).mean().item()

print(f"before: share of reversals {share(base):.3f}")
for beta in (0.5, 1.0, 2.0):
    torch.manual_seed(1)
    m = copy.deepcopy(base)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0)
    for _ in range(150):
        w, l = pairs(96, 0.9)
        with torch.no_grad():
            ref_w, ref_l = logp(base, w), logp(base, l)
        loss = dpo_loss(logp(m, w), logp(m, l), ref_w, ref_l, beta)
        opt.zero_grad(); loss.backward(); opt.step()
    odds = 9 ** (1 / beta)
    print(f"beta {beta}: share {share(m):.3f}   theory {odds / (1 + odds):.3f}   copy still {accuracy(m, COPY):.1%}")
```

Output:

```text
before: share of reversals 0.495
beta 0.5: share 0.979   theory 0.988   copy still 99.8%
beta 1.0: share 0.884   theory 0.900   copy still 100.0%
beta 2.0: share 0.744   theory 0.750   copy still 100.0%
```

`share` compares the two allowed answers only. The measured shares follow the formula closely. The command `COPY` still works, because it was not touched by the pairs and the change was small.

### Common errors and how to fix them

```python
m = add_lora(copy.deepcopy(base))
m.requires_grad_(False)
F.cross_entropy(m(seq[:, :-1]).flatten(0, 1), labels(seq).flatten()).backward()  # error
```

Output:

```text
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

Everything is frozen, also `A` and `B`. Freeze the base **first**, then add the adapters.

```python
layer = LoRA(nn.Linear(6, 4, bias=False), r=2)
print((layer.A @ layer.B).shape)  # error
```

Output:

```text
RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (2x6 and 4x2)
```

The order matters: `B @ A` has shape (4, 6), like the weight. `A @ B` does not fit.

A quiet error gives no message at all: starting both matrices at zero.

```python
layer = LoRA(nn.Linear(6, 4, bias=False), r=2)
layer.A.data.zero_()
layer(torch.randn(3, 6)).pow(2).sum().backward()
print("gradient of A:", layer.A.grad.abs().sum().item(), " gradient of B:", layer.B.grad.abs().sum().item())
```

Output:

```text
gradient of A: 0.0  gradient of B: 0.0
```

Both gradients are 0, so this layer never learns. Print the gradient norms once at the start of training.

### Practice examples

**Practice 1.** Check the file size for GPT-3: 96 layers, vectors of 12,288 numbers, r = 4 on the query and value matrices, 2 bytes for each number.

```python
n = 96 * 2 * 4 * (12288 + 12288)
print(n, "numbers,", n * 2 / 2**20, "MiB,", f"{n / 175e9:.4%} of the model")
```

Output:

```text
18874368 numbers, 36.0 MiB, 0.0108% of the model
```

This is close to the 35 MB in the paper.

**Practice 2.** Two adapters for one base: serve the task by adding and removing the change.

```python
torch.manual_seed(2)
W0 = torch.randn(5, 5)
changes = {"legal": torch.randn(5, 1) @ torch.randn(1, 5), "sales": torch.randn(5, 1) @ torch.randn(1, 5)}
W = W0 + changes["legal"]
W = W - changes["legal"] + changes["sales"]
print(torch.allclose(W, W0 + changes["sales"], atol=1e-6), torch.linalg.matrix_rank(changes["sales"]).item())
```

Output:

```text
True 1
```

**Practice 3.** Check Example 2 in code, for three values of β.

```python
t = torch.tensor
for beta in (0.1, 0.5, 2.0):
    print(beta, round(dpo_loss(t([-3.]), t([-5.]), t([-4.]), t([-3.]), beta).item(), 3))
```

Output:

```text
0.1 0.554
0.5 0.201
2.0 0.002
```

**Practice 4.** Does α act like a learning rate? Compare the change after one plain gradient step for α = 8 and α = 16.

```python
size = []
for alpha in (8, 16):
    torch.manual_seed(0)
    layer = LoRA(nn.Linear(6, 4, bias=False), r=2, alpha=alpha)
    x, y = torch.randn(32, 6), torch.randn(32, 4)
    F.mse_loss(layer(x), y).backward()
    B = -0.01 * layer.B.grad
    size.append((layer.scale * B @ layer.A).norm().item())
print("ratio of the changes:", round(size[1] / size[0], 3))
```

Output:

```text
ratio of the changes: 4.0
```

Doubling α makes the first change four times larger with plain gradient descent: once through the gradient, once through the scale. With Adam, which rescales gradients, it would be about two times.

## Common mistakes

:::warning Tuning to teach changing facts
Tuning is good for form, style and skills. For facts that change or must be quoted exactly, give the model the document at question time (Topic 5).
:::

:::warning Testing only the new task
Forgetting is invisible if you do not look. Keep a fixed test for old abilities, and run it before and after.
:::

:::warning Believing that LoRA cannot forget
The base is safe on disk. The model with the adapter switched on can lose old abilities like any other.
:::

:::warning Comparing with a weak baseline
Compare the tuned model with the untuned one plus a careful prompt and a few examples. Sometimes tuning adds little.
:::

:::warning Reading the reward as quality
The score is the thing you optimise, so it must rise. Judge quality with people or tests that played no part in the training.
:::

## Key points

:::key Full fine-tuning
All weights change. It learns most, needs gradients and AdamW averages for every weight, and can erase old abilities.
:::

:::key LoRA
W = W₀ + (α/r)BA. B starts at 0, so training starts at the old model. It trains r(d + k) numbers for each layer and can be merged at no cost in speed.
:::

:::key The rank is a real choice
Too small a rank cannot express the change. Try two or three ranks and compare with full tuning if you can.
:::

:::key Instruction tuning, then preference tuning
First show good answers, with the prompt masked in the loss. Then use choices between answers.
:::

:::key DPO and β
DPO needs no reward model. The best odds are the old odds times (p/(1 − p))^(1/β). Small β amplifies the majority.
:::

## Exam practice

**Short questions**

1. *A layer has 2,000 inputs and 3,000 outputs. How many numbers does LoRA with r = 10 train, and what share is that?* (3 marks)

   **Model answer:** 10 × (2,000 + 3,000) = 50,000. The layer has 6,000,000 weights, so the share is 0.83%.

2. *Why does B start at zero while A starts random?* (3 marks)

   **Model answer:** With B = 0 the change BA is zero, so training starts exactly at the pretrained model. The gradient of B is proportional to GAᵀ and is not zero, because A is random. If A were zero as well, both gradients would be zero and nothing could be learned.

3. *Why are the prompt tokens usually masked in instruction tuning?* (2 marks)

   **Model answer:** The model should learn to write answers, not to imitate users. Prompt tokens are often unpredictable, so their loss would add noise to the gradient.

4. *In DPO, 80% of people prefer the first of two answers. The old model gives both equally often. What share does the best model give for β = 1 and for β = 0.5?* (4 marks)

   **Model answer:** The odds factor is 0.8/0.2 = 4. For β = 1 the odds are 4 : 1, so 80%. For β = 0.5 they are 4² = 16 : 1, so 94.1%.

**Long questions**

5. *Compare full fine-tuning and LoRA for a hospital that wants to adapt a model with 7 billion weights to its letter style. Discuss memory, quality, forgetting and operation.* (10 marks)

   **Model answer:** Memory: with 4 bytes for each number, full tuning needs about 112 GB for weights, gradients and AdamW averages. LoRA with about 0.1% trained numbers needs about 28 GB, and less if the frozen weights are stored with fewer bits. Quality: style is close to what the model already knows, so a small rank is likely to be enough, but this must be tested, for example with ranks 8 and 32. Forgetting: both can harm other abilities. Studies found less forgetting with LoRA, not none, so a fixed general test is needed before and after. Operation: an adapter is small, can be switched off, and several departments can share one base. After merging there is no extra time, but one merged model serves one style. Both ways need letters without personal data and a split by patient. The baseline is the untuned model with a careful prompt.

6. *Derive the DPO loss from the form of the best model, and explain two risks of preference tuning.* (12 marks)

   **Model answer:** The best model for reward minus β times the KL divergence is π\*(y|x) = π_ref(y|x) exp(r(x, y)/β)/Z(x). Taking logarithms gives r(x, y) = β log(π\*(y|x)/π_ref(y|x)) + β log Z(x). In the preference model, the probability that y_w beats y_l is σ(r_w − r_l). In this difference the term β log Z(x) is the same for both answers and cancels. Putting the trained model π in place of π\* and taking the negative logarithm gives L = −log σ(β[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)]). First risk: with small β or pairs on which everybody agrees, the model moves far from the reference and amplifies the majority, so minority views disappear. Second risk: the preferences are an imperfect measure. If they reward length or confidence, the model becomes longer and more confident, not better. Checks are independent human judgement, a general ability test and early stopping.

## Sources

- [S751] Hu and others, "LoRA", 2021
- [S752] Ouyang and others, "Training language models to follow instructions with human feedback", 2022
- [S753] Rafailov and others, "Direct Preference Optimization", 2023
- [S754] Biderman and others, "LoRA Learns Less and Forgets Less", 2024
- [S755] Dettmers and others, "QLoRA", 2023
- [S756] PEFT documentation, LoRA page
- [S757] Gao, Schulman and Hilton, "Scaling Laws for Reward Model Overoptimization", 2022
- [S758] Singhal and others, "Large Language Models Encode Clinical Knowledge", 2022
- [S715] Brown and others, "Language Models are Few-Shot Learners", 2020

Links and notes are in `sources.md`. The graphs are made by `images/topic-4-graphs.py`.
