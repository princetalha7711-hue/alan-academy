# Topic 5: Encoder, decoder and attention

## What you will learn

By the end of this topic you can:

- build an encoder and a decoder that turn one sequence into another of a different length
- explain the bottleneck, and measure what it costs on long inputs
- compute attention weights and a context vector by hand and in code
- read a map of attention weights, and say what it does not prove
- choose between greedy decoding, beam search and sampling, and set their options

**What you need first:** embeddings from Topic 1, recurrent networks from Topic 2, the GRU from Topic 3, and softmax with cross-entropy from Module 2.

## The idea in plain words

Some tasks turn one sequence into another: an English sentence into a French one, sound into text, a long report into a short one. The two lengths differ, and word 3 of the output need not belong to word 3 of the input. The networks so far cannot do this well. They give either one answer for the whole sequence or one answer for each step.

The solution uses two networks. The **encoder** reads the input. The **decoder** writes the output, one piece at a time.

**An everyday comparison.** An interpreter listens to a whole speech, closes the notebook, and then repeats the speech in another language from memory. That works for one sentence. After ten minutes, much is lost. Now let the interpreter keep notes and look back at them before each phrase. This looking back is **attention**.

**Where the comparison stops being true.** An interpreter reads one note at a time and understands it. The network mixes all notes at once, each with a weight between 0 and 1. It has no understanding of what a note means. The weights come from training only.

## Formal definition

:::definition Sequence-to-sequence model
A **sequence-to-sequence model** maps an input sequence x₁, …, xₙ to an output sequence y₁, …, y_T, where *T* may differ from *n*. It is trained to give the correct output a high probability p(y₁, …, y_T | x₁, …, xₙ).
:::

:::definition Encoder and decoder
The **encoder** is a network that turns the input sequence into hidden states **h**₁, …, **h**ₙ. The **decoder** is a network that produces the output step by step. At each step it uses its own state, the previous output token and what it receives from the encoder.
:::

:::definition Attention
**Attention** computes, for each decoder step, a weight for every encoder state. The weights are not negative and add up to 1. The weighted sum of the encoder states is the **context vector** for that step.
:::

:::formula Attention at decoder step t [S664]
**eₜⱼ = score(s, hⱼ)**

**αₜⱼ = exp(eₜⱼ) / Σₖ exp(eₜₖ)**

**cₜ = Σⱼ αₜⱼ hⱼ**

- **s**: the state of the decoder that "asks"
- **h**ⱼ: the encoder state at input position *j*
- eₜⱼ: the score, one number that says how well the two fit
- αₜⱼ: the attention weight, a softmax over all input positions *k*
- **c**ₜ: the context vector
:::

## How it works

### Encoder and decoder

In 2014, two groups used this pair of recurrent networks for translation. One network reads the source into a vector of fixed length, and the other writes the target from it. Both are trained together [S662][S663].

![Diagram. On the left, three green encoder boxes read the tokens 7, 2 and 5 from left to right. One orange box, a single fixed vector, stands between encoder and decoder. On the right, four blue decoder boxes start with the token BOS and write 5, 2, 7 and EOS. Each written token is the input of the next box.](images/topic-5-encdec.svg)

*What to notice: the only path from left to right leads through the one orange box.*

The steps are:

1. The encoder reads x₁ to xₙ and passes its last state on.
2. The decoder starts from this state. Its first input is a special token, **BOS** (beginning of sequence).
3. It gives a softmax over the vocabulary. One token is chosen.
4. The chosen token becomes the next input. This repeats until the token **EOS** (end of sequence) appears.

EOS lets the model decide on the length itself. Always set a maximum length too, because the model may never choose EOS.

:::formula What is trained
**p(y₁, …, y_T | x) = Πₜ p(yₜ | y₁, …, yₜ₋₁, x)**

**loss = −Σₜ log p(yₜ | y₁, …, yₜ₋₁, x)**

- **x**: the input sequence
- yₜ: the correct token at step *t*
- Π: multiply over all steps; the logarithm turns this into a sum
:::

This is the cross-entropy you know, added over the steps.

:::definition Teacher forcing
With **teacher forcing**, the decoder receives the correct previous token at every training step, even if its own prediction was wrong [S675].
:::

Teacher forcing makes training simple and quick, because all inputs are known in advance. But it opens a gap. In use there are no correct tokens, so the decoder reads its own output. After one mistake it is in a situation that training never showed, and the errors can add up quickly along the output [S673]. The accuracy under teacher forcing is therefore not the accuracy in use. You will measure the difference below.

### The bottleneck

Look at the orange box again. A sentence of 5 words and one of 50 words must both fit into the same number of values, for example 48. The vector is a **bottleneck**.

Bahdanau, Cho and Bengio argued in 2014 that this fixed vector limits translation, above all for long sentences. In their tests, the quality of the plain model fell sharply with sentence length. The model with attention held up much better [S664].

There are three ways to react:

| Idea | Effect | Limit |
|---|---|---|
| Make the vector larger | More room | More parameters, and a longer input fills it again |
| Reverse the input order | The first words are close to the start of the output. This clearly helped in one large study [S663] | The last words are now far away, and the vector is as small as before |
| Keep all encoder states and look back | Room grows with the input | Every output step must look at every input step |

The third idea is attention.

### Attention

The encoder keeps **all** its states **h**₁, …, **h**ₙ, not only the last. For each output token, the decoder does four things: score every state, turn the scores into weights with softmax, take the weighted sum, and use this context vector to predict.

![Diagram of one attention step. Three encoder states, (1, 0), (0, 1) and (1, 1), get the scores 2, 0 and 2 from the decoder state (2, 0). Softmax turns them into the weights 0.47, 0.06 and 0.47. The weighted sum is the context vector (0.94, 0.53).](images/topic-5-attention.svg)

*What to notice: the weights add up to 1. Two states share almost all the attention, and the second is nearly ignored.*

**How is the score computed?** Several formulas are common:

| Name | Score | Needs |
|---|---|---|
| Additive (Bahdanau) [S664] | **v**ᵀ tanh(**W** **s** + **U** **h**ⱼ) | Two matrices and a vector; sizes may differ |
| Dot [S665] | **s**ᵀ **h**ⱼ | No parameters; both vectors must have the same size |
| General [S665] | **s**ᵀ **W** **h**ⱼ | One matrix; sizes may differ |

In one comparison for translation, the dot score was best when the model looked at all positions, and the general score was best when it looked at a small part only [S665]. So the choice should be tested.

**When does the decoder ask?** Bahdanau's model asks with the **previous** state sₜ₋₁ and uses the context to compute the new state. Luong's model first computes the **new** state, asks with it, and then joins context and state in one more layer [S664][S665]. In the code we use Luong's order. Under teacher forcing, the whole decoder then runs in one call, which is faster.

**Why does it learn?** Every step is made of differentiable operations. If a larger weight on state 2 would lower the loss, the gradient pushes the score of state 2 up. Nobody tells the model which input belongs to which output. It finds this **alignment** by itself.

It also shortens the path of the gradient. Without attention, the error of the last output must travel back through all decoder steps and all encoder steps. With attention, each output is linked directly to each encoder state.

**Cost.** An input of *n* tokens and an output of *T* tokens need n × T scores. For 50 and 50 that is **2,500**, which is small. For 50,000 tokens on both sides it is 2.5 billion.

**Padding.** In a batch, short inputs are filled up with padding. The attention must not look there. The scores of padded places are set to −∞ **before** the softmax, so their weights become exactly 0.

### Decoding choices

The model gives probabilities. Somebody must turn them into one output sequence. This choice changes the result, although no weight changes.

**Greedy decoding** takes the most probable token at each step. It is fast, but it cannot go back. A good first token can lead to a poor sentence.

**Exhaustive search** tries every sequence. With a vocabulary of 10,000 and 10 steps there are 10,000¹⁰ = 10⁴⁰ of them. That is impossible.

:::definition Beam search
**Beam search** keeps the *k* most probable unfinished sequences at each step, extends each of them by every token, and again keeps the best *k*. The number *k* is the **beam size**. With k = 1 it is greedy decoding.
:::

![Tree of a beam search with k = 2 and made-up probabilities. From the start, A has 0.5 and B has 0.4, and both are kept. At step 2, B followed by END reaches 0.36 and A followed by B reaches 0.225. The other branches are dropped. At step 3, A, B, END reaches 0.2025. The best finished sequence is B, END.](images/topic-5-beam.svg)

*What to notice: greedy decoding takes A first and ends with 0.2025. The beam also keeps B alive, and finds 0.36.*

The cost is about *k* times that of greedy decoding [S666]. Beam search can still miss the best sequence, because it drops branches early.

:::formula Length-normalised score [S666]
**score = (1 / T^β) · Σₜ log p(yₜ | y₁, …, yₜ₋₁, x)**

- *T*: number of tokens in the candidate
- β: strength of the correction, often about 0.75; β = 0 switches it off, β = 1 gives the average for each token
:::

The correction is needed because every further token multiplies the probability by a number below 1. Without it, short outputs have an unfair advantage. A larger beam finds more of them, so a larger beam is not always better. In one study of neural translation, quality fell again beyond a certain beam size, mainly because the outputs became shorter. The best size lay between about 4 and 30, depending on the languages [S667].

**Sampling** draws the next token at random from the probabilities. Three settings control it [S669]:

- **Temperature** τ: divide the scores before the softmax by τ. Below 1 the distribution becomes sharper, above 1 flatter.
- **Top-k**: keep only the *k* most probable tokens, then draw.
- **Top-p** (nucleus sampling): keep the smallest set of tokens whose probabilities add up to at least *p*, then draw. The size of the set adapts to how sure the model is.

Which one fits? For open text such as stories, choosing the most likely text gives bland and strangely repetitive results, and nucleus sampling was proposed against this [S669]. For translation or speech, there are few right answers, so greedy or beam search is the usual start.

## Examples

:::example 1. Simple: one attention step by hand
Encoder states: **h**₁ = (1, 0), **h**₂ = (0, 1), **h**₃ = (1, 1). Decoder state: **s** = (2, 0). Use the dot score.

- Scores: 2×1 + 0×0 = **2**, 2×0 + 0×1 = **0**, 2×1 + 0×1 = **2**
- exp: 7.39, 1, 7.39, with the sum 15.78
- Weights: **0.468, 0.063, 0.468**
- Context: 0.468 × (1, 0) + 0.063 × (0, 1) + 0.468 × (1, 1) = **(0.94, 0.53)**
:::

:::example 2. In between: greedy against beam
The made-up model has the tokens A, B and END. At the start: A 0.5, B 0.4, END 0.1. After A: A 0.15, B 0.45, END 0.40. After B: A 0.05, B 0.05, END 0.90.

- Greedy: A (0.5), B (0.45), END (0.90). Product: **0.2025**.
- Beam with k = 2 keeps A and B. Then B, END gives 0.4 × 0.90 = **0.36**.

The beam wins because B leads to a sure ending. Greedy decoding could not know this at step 1.
:::

:::example 3. In between: the length correction
Candidate S has 2 tokens and a log-probability of −2.0. Candidate L has 4 tokens and −2.7. Without correction S wins, because −2.0 is larger. With β = 1, S has −1.00 and L has −0.675, so L wins. With β = 0.75, S has −2.0 / 1.68 = −1.19 and L has −2.7 / 2.83 = −0.95, so L wins again.
:::

:::example 4. Realistic: reversing a list
The input is 7, 2, 5 and the output must be 5, 2, 7. It is a toy task, but it asks for the skill that translation needs: remember everything, and find the right place for each output. You will train it below, with and without attention.
:::

## Real-world use

:::realworld Tech: machine translation
On English to French, the model with attention reached 26.75 **BLEU** points on all test sentences. The same design without attention reached 17.82. BLEU counts how many short word sequences a translation shares with human ones, and more is better. An older system, which put sentences together from stored short phrases, still had 33.30 on this test [S664].
:::

:::realworld Business: voice search
"Listen, Attend and Spell" turns speech into letters. The encoder reads the sound, and the decoder with attention writes the text letter by letter. On a part of Google's voice search, **14.1%** of the words were wrong, and 10.3% after rescoring 32 beam results with a language model. The established system of that time had 8.0% [S670].
:::

:::realworld Medicine: a summary must not invent
In a large study, people read summaries of texts written by several neural networks. They found a substantial amount of invented content in the summaries of **every** model [S676]. Now imagine a hospital that shortens long discharge letters in this way. The decoder writes a fluent sentence whether or not the letter supports it. A map of attention weights can point a doctor to a place to check. It does not prove that the sentence is right.
:::

:::realworld Research: is attention an explanation?
A study from 2019 tested whether attention weights show what mattered for a prediction. They often did not agree with importance measured by gradients. Very different weights could give the same prediction. The authors conclude that standard attention should not be treated as an explanation [S668].
:::

## Code

The code ran with PyTorch 2.16 on a normal processor. The task is **made up**: read digits, write them in reverse order, then write EOS.

### Attention in four lines

```python
import torch
from torch import nn
torch.set_num_threads(1)

states = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # three encoder states
s = torch.tensor([2.0, 0.0])                                  # one decoder state
scores = states @ s
alpha = scores.softmax(dim=0)
context = alpha @ states
print("scores: ", scores)
print("weights:", alpha.round(decimals=3), " sum", alpha.sum().item())
print("context:", context.round(decimals=2))
```

Output:

```text
scores:  tensor([2., 0., 2.])
weights: tensor([0.4680, 0.0630, 0.4680])  sum 1.0
context: tensor([0.9400, 0.5300])
```

This is Example 1. `states @ s` computes three dot products at once.

**Padding.** Suppose the third state is only padding:

```python
real = torch.tensor([True, True, False])
masked = scores.masked_fill(~real, float("-inf"))
print("masked first: ", masked.softmax(dim=0).round(decimals=3))
print("zeroed after: ", (scores.softmax(dim=0) * real).round(decimals=3))
```

Output:

```text
masked first:  tensor([0.8810, 0.1190, 0.0000])
zeroed after:  tensor([0.4680, 0.0630, 0.0000])
```

Setting weights to zero **after** the softmax leaves a sum of about 0.53 instead of 1. The mask must come first.

### Data for the task

```python
BOS, EOS, VOCAB = 10, 11, 12

def make_batch(n, length, g):
    x = torch.randint(0, 10, (n, length), generator=g)
    y = torch.cat([x.flip(1), torch.full((n, 1), EOS)], dim=1)
    y_in = torch.cat([torch.full((n, 1), BOS), y[:, :-1]], dim=1)
    return x, y_in, y

x, y_in, y = make_batch(1, 4, torch.Generator().manual_seed(3))
print("input:        ", x[0].tolist())
print("decoder input:", y_in[0].tolist())
print("target:       ", y[0].tolist())
```

Output:

```text
input:         [6, 8, 7, 7]
decoder input: [10, 7, 7, 8, 6]
target:        [7, 7, 8, 6, 11]
```

`y_in` is the target moved one step to the right. At each step the decoder sees the correct **previous** token and must predict the next. This is teacher forcing.

### The model

```python
class Seq2Seq(nn.Module):
    def __init__(self, hidden=48, attention=True, emb=16):
        super().__init__()
        self.attention = attention
        self.src = nn.Embedding(VOCAB, emb)
        self.tgt = nn.Embedding(VOCAB, emb)
        self.encoder = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hidden, hidden)
        self.decoder = nn.GRU(emb, hidden, batch_first=True)
        if attention:
            self.score = nn.Linear(2 * hidden, hidden, bias=False)
            self.combine = nn.Linear(3 * hidden, hidden)
        self.out = nn.Linear(hidden, VOCAB)

    def encode(self, x):
        states, last = self.encoder(self.src(x))                 # (B, n, 2H), (2, B, H)
        start = torch.tanh(self.bridge(torch.cat([last[0], last[1]], dim=1)))
        return states, start.unsqueeze(0)                        # (1, B, H)

    def decode(self, tokens, s, states):
        h, s = self.decoder(self.tgt(tokens), s)                 # (B, T, H)
        alpha = None
        if self.attention:
            scores = h @ self.score(states).transpose(1, 2)      # (B, T, n)
            alpha = scores.softmax(dim=-1)
            context = alpha @ states                             # (B, T, 2H)
            h = torch.tanh(self.combine(torch.cat([context, h], dim=-1)))
        return self.out(h), s, alpha

    def forward(self, x, y_in):
        states, s = self.encode(x)
        return self.decode(y_in, s, states)[0]

for att in (False, True):
    model = Seq2Seq(attention=att)
    print("attention", att, " output", tuple(model(x, y_in).shape),
          " parameters", sum(p.numel() for p in model.parameters()))
```

Output:

```text
attention False  output (1, 5, 12)  parameters 34140
attention True  output (1, 5, 12)  parameters 45708
```

- A bidirectional encoder is allowed, because the whole input is known. Each state then has 2 × hidden values: one half from each direction [S627].
- `bridge` turns the two last states into one start state for the decoder. Without attention, this is **all** the decoder gets.
- `score` is the matrix **W** of the general score. `@` with `transpose(1, 2)` gives one score for each pair of output step and input step.
- `dim=-1` is the input axis. The weights of each output step add up to 1.

**The settings of `Seq2Seq`**

| Setting | Meaning | Default here | What changes |
|---|---|---|---|
| `hidden` | Size of the states, and of the start vector | 48 | A wider bottleneck, more parameters |
| `attention` | Look back at all encoder states | True | False leaves only the start vector |
| `emb` | Size of the token embeddings | 16 | More room for each token; ten digits need little |

### Training and greedy decoding

```python
def train(attention, hidden=48, steps=500, lr=0.01):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    model = Seq2Seq(hidden, attention)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(steps):
        length = int(torch.randint(3, 13, (1,), generator=g))
        x, y_in, y = make_batch(64, length, g)
        loss = nn.functional.cross_entropy(model(x, y_in).reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
    return model

@torch.no_grad()
def greedy(model, x, max_len):
    states, s = model.encode(x)
    token = torch.full((len(x), 1), BOS)
    out = []
    for _ in range(max_len):
        logits, s, _ = model.decode(token, s, states)
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        out.append(token)
    return torch.cat(out, dim=1)

plain, attending = train(False), train(True)
```

- Every batch has one random length from 3 to 12, so no padding is needed.
- `OneCycleLR` raises the learning rate to `lr` and then lowers it to almost zero.
- In `greedy`, the token just written is the next input. The state `s` is carried along.

### What the bottleneck costs

```python
def exact(model, length, n=500):
    x, _, y = make_batch(n, length, torch.Generator().manual_seed(1))
    p = greedy(model, x, length + 1)
    return (p == y).all(dim=1).float().mean().item(), (p == y).float().mean().item()

print("length   plain: all right, tokens    attention: all right, tokens")
for length in (4, 8, 12, 16, 20):
    a, b, c, d = *exact(plain, length), *exact(attending, length)
    print(f"{length:4d}   {a:14.1%} {b:8.1%} {c:22.1%} {d:8.1%}")
```

Output:

```text
length   plain: all right, tokens    attention: all right, tokens
   4            99.0%    99.7%                 100.0%   100.0%
   8            28.4%    74.4%                  99.2%    99.8%
  12             0.2%    49.1%                  96.8%    99.4%
  16             0.0%    34.5%                  56.8%    87.8%
  20             0.0%    27.3%                   7.8%    64.2%
```

![Line graph of the share of completely correct outputs against input length. Without attention the line falls from 99% at length 4 to 28% at length 8 and to almost 0 at length 12. With attention it is still 97% at length 12, and then falls to 57% at 16 and 8% at 20. A grey area marks the training lengths 3 to 12.](images/topic-5-length.svg)

*What to notice: inside the grey area only the plain model breaks down. Outside it, both get worse, but attention lasts longer.*

Both models saw the same data. The plain model manages 4 digits and fails at 12, although 12 was part of its training. Attention removes this limit. It is not perfect, however: at length 20, beyond anything it was trained on, it also fails. The model has not learned the rule "reverse". It has learned to do it for familiar lengths.

Would a wider vector be enough?

```python
for hidden in (24, 48, 96):
    model = train(False, hidden=hidden)
    print(f"plain, hidden {hidden:2d}: length 8 all right {exact(model, 8)[0]:.1%}, length 12 {exact(model, 12)[0]:.1%}")
```

Output:

```text
plain, hidden 24: length 8 all right 9.4%, length 12 0.0%
plain, hidden 48: length 8 all right 28.4%, length 12 0.2%
plain, hidden 96: length 8 all right 47.4%, length 12 2.2%
```

A wider vector helps at length 8, but does not solve length 12 within this training. This experiment cannot say what much longer training would bring.

### Looking at the weights

```python
x = torch.tensor([[3, 1, 4, 5, 9, 2]])
with torch.no_grad():
    states, s = attending.encode(x)
    y = greedy(attending, x, 7)
    y_in = torch.cat([torch.tensor([[BOS]]), y[:, :-1]], dim=1)
    alpha = attending.decode(y_in, s, states)[2][0]
print("output:", y[0].tolist())
print(alpha.round(decimals=2))
```

Output:

```text
output: [2, 9, 5, 4, 1, 3, 11]
tensor([[0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.9900, 0.0100],
        [0.0000, 0.0000, 0.0000, 0.9900, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.9700, 0.0300, 0.0000, 0.0000],
        [0.0000, 1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000]])
```

![Heat map of attention weights for the input 3 1 4 5 9 2. The rows are the outputs 2, 9, 5, 4, 1, 3 and EOS, the columns are the inputs. The darkest squares run from the top right to the bottom left, so each output mostly looks at the input it must copy.](images/topic-5-weights.svg)

*What to notice: the first output looks at the last input, the second at the one before it. Nobody told the model this order. For EOS there is nothing to copy, so its row has no clear meaning.*

### Teacher forcing hides mistakes

```python
x, y_in, y = make_batch(500, 8, torch.Generator().manual_seed(1))
for name, model in (("plain", plain), ("attention", attending)):
    with torch.no_grad():
        forced = (model(x, y_in).argmax(-1) == y).float().mean().item()
    free = (greedy(model, x, 9) == y).float().mean().item()
    print(f"{name:9s}  with correct inputs {forced:.1%}   reading its own output {free:.1%}")
```

Output:

```text
plain      with correct inputs 88.2%   reading its own output 74.4%
attention  with correct inputs 99.9%   reading its own output 99.8%
```

The plain model looks much better under teacher forcing than it is in use. Always report the second number.

### Beam search

First on the made-up model of Example 2. `step(seq)` returns the log-probabilities of the next token.

```python
import math
TABLE = {"start": {"A": .5, "B": .4, "END": .1},
         "A": {"A": .15, "B": .45, "END": .40},
         "B": {"A": .05, "B": .05, "END": .90}}

def step(seq):
    return {t: math.log(p) for t, p in TABLE[seq[-1] if seq else "start"].items()}

def beam_search(step, k, max_len, beta=0.0, end="END"):
    beams, done = [([], 0.0)], []
    for _ in range(max_len):
        grown = [(seq + [t], lp + q) for seq, lp in beams for t, q in step(seq).items()]
        grown.sort(key=lambda b: -b[1])
        beams = []
        for seq, lp in grown[:k]:
            (done if seq[-1] == end else beams).append((seq, lp))
        if not beams:
            break
    return max(done or beams, key=lambda b: b[1] / len(b[0]) ** beta)

for k in (1, 2, 3):
    seq, lp = beam_search(step, k, max_len=6)
    print("k =", k, seq, f"probability {math.exp(lp):.4f}")
```

Output:

```text
k = 1 ['A', 'B', 'END'] probability 0.2025
k = 2 ['B', 'END'] probability 0.3600
k = 3 ['B', 'END'] probability 0.3600
```

- `lp + q` adds logarithms instead of multiplying probabilities, which avoids numbers that are too small to store.
- A sequence that ends with END moves to `done` and is no longer extended.

**The settings of `beam_search`**

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `k` | Beam size | must be given | 1 is greedy; more costs k times as much |
| `max_len` | Longest output | must be given | Stops a model that never writes END |
| `beta` | Length correction | 0 (off) | Larger values favour longer outputs |

Now with the trained networks. The function `step` must run the decoder.

```python
@torch.no_grad()
def beam_digits(model, x, k):
    states, start = model.encode(x[None])
    def step(seq):
        tokens = torch.tensor([[BOS] + seq])
        logp = model.decode(tokens, start, states)[0][0, -1].log_softmax(-1)
        return dict(enumerate(logp.tolist()))
    return beam_search(step, k, max_len=len(x) + 1, end=EOS)[0]

x, _, y = make_batch(150, 8, torch.Generator().manual_seed(1))
for name, model in (("plain", plain), ("attention", attending)):
    for k in (1, 2, 5):
        right = sum(beam_digits(model, a, k) == b.tolist() for a, b in zip(x, y))
        print(f"{name:9s} beam {k}: {right / len(x):.1%} all right")
```

Output:

```text
plain     beam 1: 32.0% all right
plain     beam 2: 36.7% all right
plain     beam 5: 36.0% all right
attention beam 1: 99.3% all right
attention beam 2: 99.3% all right
attention beam 5: 99.3% all right
```

A beam rescues a few sequences of the plain model. It cannot bring back information that never passed the bottleneck. A better model helped far more than a better search. This version runs the decoder again from the start at each step, which is simple but slow. Real programs keep the decoder state for each beam.

### Sampling with temperature, top-k and top-p

```python
def next_probs(logits, temperature=1.0, top_k=None, top_p=None):
    p = (logits / temperature).softmax(-1)
    order = p.argsort(descending=True)
    keep = torch.ones_like(p, dtype=torch.bool)
    if top_k is not None:
        keep[order[top_k:]] = False
    if top_p is not None:
        before = p[order].cumsum(-1) - p[order]
        keep[order[before >= top_p]] = False
    p = p * keep
    return p / p.sum()

logits = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])
for kw in ({}, {"temperature": 0.5}, {"temperature": 2.0}, {"top_k": 2}, {"top_p": 0.9}):
    print(f"{str(kw):20s}", [f"{v:.2f}" for v in next_probs(logits, **kw).tolist()])
```

Output:

```text
{}                   ['0.64', '0.23', '0.09', '0.03', '0.01']
{'temperature': 0.5} ['0.86', '0.12', '0.02', '0.00', '0.00']
{'temperature': 2.0} ['0.43', '0.26', '0.16', '0.10', '0.06']
{'top_k': 2}         ['0.73', '0.27', '0.00', '0.00', '0.00']
{'top_p': 0.9}       ['0.67', '0.24', '0.09', '0.00', '0.00']
```

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `temperature` | Divides the scores | 1.0 | Near 0 it becomes greedy; high values come close to equal chances |
| `top_k` | Number of tokens kept | None: all | A fixed number, however sure the model is |
| `top_p` | Probability that must be covered | None: all | Few tokens when the model is sure, many when it is not |

`before` is the probability of all tokens ranked higher. A token stays if they have not yet reached *p*. So the token that crosses the line is still kept, and at least one token always remains.

### Common errors and how to fix them

```python
states = torch.randn(2, 5, 96)     # (batch, input steps, 2 * hidden)
h = torch.randn(2, 3, 48)          # (batch, output steps, hidden)
h @ states.transpose(1, 2)  # error
```

Output:

```text
RuntimeError: Expected size for first two dimensions of batch2 tensor to be: [2, 48] but got: [2, 96].
```

The dot score needs equal sizes. A bidirectional encoder has states twice as wide. Bring them to the same size with a linear layer, as `score` does:

```python
scores = h @ nn.Linear(96, 48, bias=False)(states).transpose(1, 2)
print(scores.shape)
```

Output:

```text
torch.Size([2, 3, 5])
```

```python
rnn = nn.GRU(16, 48, batch_first=True)
rnn(torch.randn(2, 3, 16), torch.randn(2, 48))  # error
```

Output:

```text
RuntimeError: For batched 3-D input, hx should also be 3-D but got 2-D tensor
```

With a batch, the start state needs three axes: (layers, batch, hidden). `unsqueeze(0)` adds the first one. It is not (batch, layers, hidden), even with `batch_first=True` [S627].

The third error gives no message: a softmax over the wrong axis.

```python
wrong, right = scores.softmax(dim=1), scores.softmax(dim=-1)
print("wrong, sum over the inputs:", wrong[0].sum(-1).detach().numpy().round(2))
print("right, sum over the inputs:", right[0].sum(-1).detach().numpy().round(2))
```

Output:

```text
wrong, sum over the inputs: [2.74 0.12 2.14]
right, sum over the inputs: [1. 1. 1.]
```

### Practice examples

**Practice 1.** Compute the additive score for three states with the weights given.

```python
W, U, v = torch.eye(2), torch.eye(2), torch.ones(2)
H = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
s = torch.tensor([1.0, -1.0])
e = torch.tanh(s @ W + H @ U) @ v
print(e.round(decimals=3), e.softmax(0).round(decimals=3))
```

Output:

```text
tensor([0.2020, 0.7620, 0.9640]) tensor([0.2040, 0.3580, 0.4380])
```

**Practice 2.** What happens to the weights if all scores are multiplied by 10?

```python
e = torch.tensor([1.0, 1.2, 0.8])
print(e.softmax(0).round(decimals=2), (10 * e).softmax(0).round(decimals=2))
```

Output:

```text
tensor([0.3300, 0.4000, 0.2700]) tensor([0.1200, 0.8700, 0.0200])
```

Large scores give a hard choice. Then most weights are near 0, and their gradients are too.

**Practice 3.** Check Example 3 in code.

```python
for beta in (0, 0.75, 1):
    print(beta, [round(lp / n ** beta, 3) for lp, n in ((-2.0, 2), (-2.7, 4))])
```

Output:

```text
0 [-2.0, -2.7]
0.75 [-1.189, -0.955]
1 [-1.0, -0.675]
```

**Practice 4.** Draw 1,000 samples from the made-up model, and compare the most frequent sequence with the beam result.

```python
from collections import Counter
import random
random.seed(0)

def draw():
    seq = []
    while (not seq or seq[-1] != "END") and len(seq) < 10:
        row = TABLE[seq[-1] if seq else "start"]
        seq.append(random.choices(list(row), list(row.values()))[0])
    return " ".join(seq)

print(Counter(draw() for _ in range(1000)).most_common(3))
```

Output:

```text
[('B END', 345), ('A B END', 196), ('A END', 196)]
```

The shares are close to the true probabilities 0.36, 0.2025 and 0.20.

**Practice 5.** Add the same number to all scores. Do the weights change?

```python
print((e + 100).softmax(0).round(decimals=2))
```

Output:

```text
tensor([0.3300, 0.4000, 0.2700])
```

No. Softmax depends only on the differences between the scores.

## Common mistakes

:::warning Judging with teacher forcing
The accuracy with correct inputs is too good. Decode freely, exactly as in use, before you report a number.
:::

:::warning Masking after the softmax
Then the weights no longer add up to 1, and padding has already taken its share. Set the scores to −∞ first.
:::

:::warning Shifting the target the wrong way
The decoder input is BOS plus the target without its last token. If the target itself is the input, the model copies the answer, and the loss falls to almost zero.
:::

:::warning Reading attention as a reason
The weights show where the context vector came from. They do not prove why the model decided as it did.
:::

:::warning Believing that a larger beam is always better
A larger beam costs more, and without a length correction it may prefer outputs that are too short. Choose *k* on validation data.
:::

## Key points

:::key Encoder and decoder
The encoder reads the input into states. The decoder writes the output token by token, from BOS until EOS.
:::

:::key The bottleneck
Without attention, everything must pass through one vector of fixed size. Long inputs suffer first.
:::

:::key Attention in three steps
Score every encoder state, apply softmax over the input positions, take the weighted sum. The result is a new context vector for each output step.
:::

:::key Training is not use
Training feeds the correct previous token. In use, the decoder reads its own output, and mistakes can follow mistakes.
:::

:::key Decoding
Greedy is fast. Beam search keeps *k* candidates. Sampling with temperature, top-k or top-p brings variety. None of them repairs a weak model.
:::

## Exam practice

**Short questions**

1. *What is the bottleneck of the plain encoder-decoder model?* (2 marks)

   **Model answer:** The whole input is passed on as one vector of fixed size. A long input has more to remember than a short one, but gets no more room, so information is lost.

2. *The scores for three encoder states are 0, 0 and ln 2. Give the attention weights.* (3 marks)

   **Model answer:** exp gives 1, 1 and 2, with the sum 4. The weights are 0.25, 0.25 and 0.5.

3. *What is teacher forcing, and what is its danger?* (3 marks)

   **Model answer:** During training the decoder receives the correct previous token instead of its own prediction. In use it must read its own output. It then meets wrong tokens that it never saw as inputs in training, so mistakes can lead to more mistakes, and the training accuracy is too optimistic.

4. *Next-token probabilities are 0.6, 0.25, 0.1 and 0.05. Which tokens remain with top-p = 0.8, and with which new probabilities?* (3 marks)

   **Model answer:** The first token covers 0.6, which is not enough. The first two cover 0.85, so both remain. Dividing by 0.85 gives about 0.71 and 0.29.

**Long questions**

5. *Encoder states are h₁ = (2, 0), h₂ = (0, 2) and h₃ = (1, 1), and the decoder state is s = (0, 1). Compute the dot scores, the weights and the context vector. Then repeat it with h₃ as padding.* (10 marks)

   **Model answer:** Scores: 0, 2 and 1. exp: 1, 7.389 and 2.718, with the sum 11.107. Weights: 0.090, 0.665 and 0.245. Context: first value 0.090 × 2 + 0.665 × 0 + 0.245 × 1 = 0.425. Second value 0.090 × 0 + 0.665 × 2 + 0.245 × 1 = 1.575. So c ≈ (0.42, 1.58), with small rounding differences. With h₃ as padding, its score becomes −∞. The sum of exp is 8.389, and the weights are 0.119, 0.881 and 0. The context is (0.24, 1.76). It is not correct to keep the old weights and only delete the third, because 0.090 + 0.665 is not 1.

6. *Compare greedy decoding, beam search and nucleus sampling. Explain how each works, what it costs, and give one suitable task for each.* (10 marks)

   **Model answer:** Greedy decoding takes the most probable token at each step. It needs one model step for each output token, always gives the same result, and cannot correct an early choice. It suits quick answers with a clear solution, such as reading digits. Beam search keeps the k best partial sequences and costs about k times as much. It often finds a sequence with a higher probability, but not always the best one. It needs a length correction, because each extra token lowers the probability. It suits translation or speech recognition. Nucleus sampling keeps the smallest set of tokens whose probability reaches p, rescales them and draws one at random. It costs about as much as greedy decoding, and results differ from run to run. It suits open tasks such as stories, where the most probable text is dull and repetitive. It is a poor choice where every run must give the same answer. In all cases the weights of the model stay the same, so the method and its settings must be reported with the results.

## Sources

- [S627] PyTorch 2.16, documentation text of `torch.nn.GRU`
- [S662] Cho and others, RNN encoder-decoder, 2014
- [S663] Sutskever, Vinyals and Le, sequence to sequence learning, 2014
- [S664] Bahdanau, Cho and Bengio, attention for translation, 2014
- [S665] Luong, Pham and Manning, scores and orders of attention, 2015
- [S666] *Dive into Deep Learning*, section 8.6, decoding and generation
- [S667] Koehn and Knowles, six challenges for neural translation, 2017
- [S668] Jain and Wallace, attention is not explanation, 2019
- [S669] Holtzman and others, neural text degeneration, 2019
- [S670] Chan, Jaitly, Le and Vinyals, Listen, Attend and Spell, 2015
- [S673] Bengio, Vinyals, Jaitly and Shazeer, scheduled sampling, 2015
- [S675] *Dive into Deep Learning*, section 12.2, sequence-to-sequence learning
- [S676] Maynez, Narayan, Bohnet and McDonald, faithful summaries, 2020

Links and notes are in `sources.md`. The graphs are made by `images/topic-5-graphs.py`.
