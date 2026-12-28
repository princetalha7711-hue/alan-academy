# Topic 1: Self-attention

## What you will learn

By the end of this topic you can:

- explain what queries, keys and values are, and why one token needs all three
- write scaled dot-product attention as a formula, work it by hand and build it in a few lines of code
- prove why the scores are divided by √dₖ, and show what goes wrong without it
- build causal and padding masks, combine them, and find a mask that leaks the answer
- say what self-attention cannot do, what it costs, and which questions about it are still open

**What you need first:** Module 6, Topic 5 (attention between an encoder and a decoder), softmax from Module 1, Topic 4, and the chain rule from Module 2. The variance argument uses the same idea as the starting weights in Module 4, Topic 3.

## The idea in plain words

In Module 6 a decoder looked back at the encoder. At every step it asked: which source words matter now? The question came from one sequence and the answers from another.

**Self-attention** uses the same step inside a single sequence. Every token asks its own question, and every token of the same sequence can answer. In "The trophy did not fit in the case because it was too big", the token "it" can gather information from "trophy" directly, however many words lie between them. A recurrent network must carry that information through every step in between.

**An everyday comparison.** Think of a meeting where everybody holds three cards. The first says what I want to know. The second says what I can tell you about. The third holds what I actually know. Each person compares their first card with everyone's second card. Then they take a mixture of the third cards, with more from the people who match best.

**Where the comparison stops being true.** People choose their cards with a purpose. A network has only three matrices of numbers, set by gradient descent. Nobody tells it what a "question" should be. Also, everyone in this meeting asks at the same moment, and nobody waits for a turn.

## Formal definition

:::definition Query, key and value
For a token with vector **x**ᵢ, the **query** is **q**ᵢ = **x**ᵢ**W**_Q, the **key** is **k**ᵢ = **x**ᵢ**W**_K, and the **value** is **v**ᵢ = **x**ᵢ**W**_V. The three matrices are learned and are the same for every position.
:::

:::definition Attention weight
The **attention weight** αᵢⱼ is the share of the value of token *j* in the new vector of token *i*. For each *i*, the weights are at least 0 and add up to 1.
:::

:::formula Scaled dot-product attention
**Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V**

- **Q**: one query in each row, shape (*n*, *dₖ*)
- **K**: one key in each row, shape (*m*, *dₖ*); **Kᵀ** is **K** with rows and columns swapped
- **V**: one value in each row, shape (*m*, *dᵥ*)
- *dₖ*: the length of a query and of a key
- *n*, *m*: the number of queries and of keys
- softmax: applied to each row separately, so each row adds up to 1
:::

:::definition Self-attention
**Self-attention** is attention in which the queries, the keys and the values are all computed from the same sequence.
:::

:::definition Attention mask
An **attention mask** says which query and key pairs are allowed. The score of a pair that is not allowed is set to −∞, or to a very large negative number, before the softmax, so its weight becomes 0.
:::

The formula and the name come from the paper that introduced the transformer [S701]. The masked softmax is described in *Dive into Deep Learning* [S702].

## How it works

### Queries, keys and values

Why not compare the token vectors directly, with **XXᵀ**? There are two reasons.

- **A plain comparison is symmetric.** **x**ᵢ · **x**ⱼ equals **x**ⱼ · **x**ᵢ, so "it" would score "trophy" exactly as high as "trophy" scores "it". The need is not the same in both directions. With separate **W**_Q and **W**_K, the score **q**ᵢ · **k**ⱼ can differ from **q**ⱼ · **k**ᵢ.
- **Being found and being useful are different jobs.** The key decides when a token is chosen. The value decides what it then hands over. A label on a drawer need not look like what is inside.

Here is the calculation for one query with *dₖ* = 4, on made-up numbers. Let **q** = (2, 0, 2, 0).

![Flow diagram in five columns for three tokens. The keys 1 0 1 1, 1 1 0 1 and 0 1 0 1 give scores 4, 2 and 0. Divided by two they become 2, 1 and 0. After softmax the weights are 0.665, 0.245 and 0.090. The values 10 0, 0 10 and 5 5 are mixed into the output 7.10 and 2.90.](images/topic-1-flow.svg)

*What to notice: the keys are used only to find the weights, and the values only to build the output.*

| Step | Token 1 | Token 2 | Token 3 |
|---|---|---|---|
| Score **q** · **k** | 2×1 + 2×1 = 4 | 2×1 + 2×0 = 2 | 0 |
| Divide by √4 = 2 | 2 | 1 | 0 |
| *e* to that power | 7.389 | 2.718 | 1.000 |
| Weight: divide by the sum, 11.107 | 0.665 | 0.245 | 0.090 |
| Value | (10, 0) | (0, 10) | (5, 5) |

The output is 0.665 × (10, 0) + 0.245 × (0, 10) + 0.090 × (5, 5) = **(7.10, 2.90)**.

### Scaled dot-product attention

Why divide by √dₖ? Suppose the entries of **q** and **k** are independent, with average 0 and variance 1. Then:

1. Each product *qⱼkⱼ* has average 0, because the average of a product of independent numbers is the product of the averages.
2. Its variance is the average of *qⱼ²kⱼ²*, which is 1 × 1 = 1.
3. The variances of independent numbers add up, so **q** · **k** has variance *dₖ* and a typical size of √dₖ.

With *dₖ* = 512 the typical size of a score is √512, about 23. Softmax then gives almost all the weight to one key. Dividing by √dₖ brings the variance back to 1, whatever the width. This is the reason given in the original paper [S701].

Why is a sharp softmax a problem at the start of training? Look at its derivative.

:::formula Derivative of the softmax
**∂αᵢ / ∂sⱼ = αᵢ(δᵢⱼ − αⱼ)**

- αᵢ: the weight of key *i*
- *sⱼ*: the score of key *j*
- δᵢⱼ: 1 if *i* = *j*, otherwise 0
:::

If one weight is near 1 and the others near 0, every one of these products is near 0. The score matrix then receives almost no gradient, and **W**_Q and **W**_K hardly learn. The next picture measures both effects with random vectors.

![Two line graphs for key sizes from 4 to 1024. Left: without scaling the largest of 16 weights climbs from 0.43 to 0.96, and with scaling it stays near 0.25. Right: without scaling the size of the softmax derivative falls steeply towards zero, and with scaling it stays level.](images/topic-1-scaling.svg)

*What to notice: with scaling, both lines are flat. The behaviour at the start no longer depends on the width.*

Two limits of this argument are worth knowing. First, it describes random vectors. After training, queries and keys are no longer independent, and a trained network may make some weights sharp on purpose. Second, scaling corrects for the width *dₖ*, not for the number of keys. With very many keys, random scores spread the attention ever more thinly [S702].

### Masks

Two situations call for a mask.

**Causal mask.** A network that predicts the next token must not see it. Position *i* may use positions 1 to *i* only. The allowed pairs form a lower triangle.

**Padding mask.** Sentences in a batch have different lengths, so short ones are filled up with a meaningless padding token. No token should attend to it. The padding mask blocks whole **columns**, because a column belongs to a key.

![Three grids of six queries by six keys. Without a mask all cells hold weight. With the causal mask only the lower triangle holds weight. With the causal and the padding mask, the last two columns are empty as well.](images/topic-1-masks.svg)

*What to notice: a mask never makes weight disappear. The remaining cells of each row grow, so every row still adds up to 1.*

Why set scores to −∞ before the softmax, and not weights to 0 after it? After the softmax, the remaining weights would no longer add up to 1. Worse, each of them has already been divided by a sum that includes the forbidden scores, so information has leaked.

A row in which nothing is allowed has no sensible answer. With −∞ everywhere the softmax computes 0 / 0 and gives "not a number" [S702]. You will see this in the code.

### What self-attention does not know, and what it costs

**It does not know the order.** If you shuffle the input tokens, you get the same output vectors, shuffled in the same way. Nothing in the formula mentions a position. The proof is short. Let **P** be a matrix that reorders rows. Then (**PQ**)(**PK**)ᵀ = **P**(**QKᵀ**)**Pᵀ**, softmax by rows keeps this form, and **PᵀPV** = **V**, so the result is **P** times the old one. Topic 2 adds the missing position information. A causal mask breaks this symmetry in part, since it depends on the place.

**It costs more for long texts.** A sequence of *n* tokens needs *n²* scores.

| Layer | Work for each layer | Steps that must wait for each other |
|---|---|---|
| Self-attention | about *n²d* | 1 |
| Recurrent | about *nd²* | *n* |

These orders of growth are from the original paper, with *d* for the width [S701]. Self-attention does less work than a recurrent layer when *n* is smaller than *d*, and all its positions can be computed at the same time. For long texts the *n²* wins, and not in your favour: twice the length means four times the scores.

**Open problems.**

- **Length.** The method FlashAttention computes the exact result in small tiles, with fewer slow transfers of memory [S705]. It makes attention faster, but the number of operations still grows with *n²*. Cheaper approximations exist, and what they lose is an active research question.
- **Meaning.** One study found that attention weights often agree poorly with other measures of importance, and that quite different weights can give the same prediction [S704]. Read a weight as "how much of this value was mixed in", not as "the reason for the answer".
- **Attention sinks.** Trained language models often put strong weight on the first tokens even when these say nothing useful [S706]. One view is that a row must add up to 1, so a token with nothing to look for has to put its weight somewhere.

## Examples

:::example 1. Simple: all scores equal
If a query gives the same score to four keys, every weight is ¼ and the output is the plain average of the values. Averaging is therefore a special case of attention: the case where nothing was asked.
:::

:::example 2. By hand: a causal mask changes the numbers
Take scaled scores (2, 1, 0) for the second token of three. Without a mask the weights are (0.665, 0.245, 0.090). The causal mask blocks token 3. Now the sum is 7.389 + 2.718 = 10.107, and the weights are (0.731, 0.269, 0). The ratio of the first two has not changed: 0.665 / 0.245 = 0.731 / 0.269 = 2.72, which is *e*.
:::

:::example 3. In between: counting memory
A text has 8,192 tokens. One weight matrix holds 8,192² = 67,108,864 numbers. At 4 bytes each this is 256 MiB (1 MiB is 1,048,576 bytes), for one matrix and one example. At half the length it is 64 MiB. This is why fast implementations avoid storing the whole matrix.
:::

:::example 4. Realistic: looking something up
A sequence holds pairs such as "key 7, value 3", and ends with "key 7, value ?". To answer, the last token must find the token with the same key and copy its value. No average of the sequence can do this. In the code below one self-attention layer learns it from examples.
:::

## Real-world use

:::realworld Medicine: a health record as a sequence
The BEHRT model treats the visits and diagnoses of a patient as a sequence, and applies self-attention to it. It was trained on the records of nearly **1.6 million** people to predict **301** conditions [S707]. A diagnosis from many years ago can be connected directly with one from last week.
:::

:::realworld Tech: attention that fits the hardware
FlashAttention gives the same result as ordinary attention. Its authors report **3 times** faster training of the language model GPT-2 at a length of about 1,000 tokens [S705]. In practice, how data moves through memory matters as much as the number of operations.
:::

:::realworld Finance: a made-up payment check
Imagine a bank that treats the last 50 card payments of a customer as 50 tokens. Self-attention lets today's payment abroad be compared with a hotel booking 30 payments earlier. The mask must be causal in training, or the model learns from payments that had not happened yet.
:::

:::realworld Research: long streams
A model that keeps only the most recent tokens in memory breaks down once the text becomes longer than that window. Keeping the first few tokens as well restores most of the quality, and streams of **4 million** tokens were tested [S706]. The study came from looking closely at attention weights.
:::

## Code

### Attention in five lines

```python
import math, torch
from torch import nn
import torch.nn.functional as F

def attention(q, k, v, allowed=None):
    s = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if allowed is not None:
        s = s.masked_fill(~allowed, float("-inf"))
    w = s.softmax(dim=-1)
    return w @ v, w

q = torch.tensor([[2., 0, 2, 0]])
k = torch.tensor([[1., 0, 1, 1], [1, 1, 0, 1], [0, 1, 0, 1]])
v = torch.tensor([[10., 0], [0, 10], [5, 5]])
out, w = attention(q, k, v)
print("weights", w.numpy().round(3), "output", out.numpy().round(2))
print("built in", F.scaled_dot_product_attention(q, k, v).numpy().round(2))
```

Output:

```text
weights [[0.665 0.245 0.09 ]] output [[7.1 2.9]]
built in [[7.1 2.9]]
```

- `transpose(-2, -1)` swaps the last two axes, so the code also works with a batch axis in front.
- `softmax(dim=-1)` runs over the keys. With `dim=-2` the columns would add up to 1, which is a different and wrong model.
- `masked_fill(~allowed, -inf)` blocks every pair where `allowed` is `False`.

Both ways agree with the calculation by hand.

**The settings of `F.scaled_dot_product_attention`** [S703]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `query`, `key`, `value` | Tensors with shapes (…, L, E), (…, S, E), (…, S, Eᵥ) | Must be given | The output has shape (…, L, Eᵥ) |
| `attn_mask` | Boolean: `True` means **allowed**. Decimal numbers are added to the scores | `None` | Which pairs count, or how strongly |
| `dropout_p` | Share of the weights set to 0 at random | `0.0` | It works **always**, also when you test the model, so pass 0 then |
| `is_causal` | Use a lower triangle as the mask | `False` | No position sees a later one |
| `scale` | Number that multiplies the scores | `None`: 1/√E | Larger is sharper, smaller is flatter |

```python
for scale in (0.05, None, 2.0, 10.0):
    eye = torch.eye(3)          # values = identity, so the output is the weights
    a = F.scaled_dot_product_attention(q, k, eye, scale=scale)
    print("scale", scale, "->", a.numpy().round(3))
```

Output:

```text
scale 0.05 -> [[0.367 0.332 0.301]]
scale None -> [[0.665 0.245 0.09 ]]
scale 2.0 -> [[0.982 0.018 0.   ]]
scale 10.0 -> [[1. 0. 0.]]
```

A small `scale` gives nearly equal weights. A large one approaches a hard choice of a single key.

### What the scaling does to the gradient

```python
torch.manual_seed(0)
for d in (4, 64, 1024):
    q1, k1 = torch.randn(2000, 1, d), torch.randn(2000, 16, d)
    s = (q1 @ k1.transpose(-2, -1)).squeeze(1)
    for name, z in (("raw   ", s), ("scaled", s / math.sqrt(d))):
        a = z.softmax(-1)
        jac = torch.diag_embed(a) - a.unsqueeze(2) * a.unsqueeze(1)
        print(f"d={d:5d} {name} variance {z.var():8.2f}  largest weight {a.max(-1).values.mean():.2f}"
              f"  derivative size {jac.norm(dim=(1, 2)).mean():.3f}")
```

Output:

```text
d=    4 raw    variance     3.99  largest weight 0.43  derivative size 0.321
d=    4 scaled variance     1.00  largest weight 0.24  derivative size 0.297
d=   64 raw    variance    64.37  largest weight 0.84  derivative size 0.181
d=   64 scaled variance     1.01  largest weight 0.25  derivative size 0.305
d= 1024 raw    variance  1022.66  largest weight 0.96  derivative size 0.051
d= 1024 scaled variance     1.00  largest weight 0.25  derivative size 0.305
```

The raw variance is close to *d*, as proved above. The scaled rows are nearly the same for all three widths.

### A layer that learns

```python
class SelfAttention(nn.Module):
    def __init__(self, d, dk):
        super().__init__()
        self.q = nn.Linear(d, dk, bias=False)
        self.k = nn.Linear(d, dk, bias=False)
        self.v = nn.Linear(d, d, bias=False)
    def forward(self, x, allowed=None):
        return attention(self.q(x), self.k(x), self.v(x), allowed)

torch.manual_seed(0)
layer = SelfAttention(d=32, dk=16)
x = torch.randn(1, 6, 32)
y, w = layer(x)
print("output", tuple(y.shape), "weights", tuple(w.shape))
print("parameters", sum(p.numel() for p in layer.parameters()))
order = torch.tensor([3, 0, 5, 1, 4, 2])
print("shuffled in, shuffled out:", torch.allclose(layer(x[:, order])[0], y[:, order], atol=1e-6))
print("symmetric weights:", torch.allclose(w, w.transpose(1, 2)))
```

Output:

```text
output (1, 6, 32) weights (1, 6, 6)
parameters 2048
shuffled in, shuffled out: True
symmetric weights: False
```

The number of parameters is 32×16 + 32×16 + 32×32 = 2,048. It does not depend on the length of the sequence.

Now the lookup task from example 4. Each token is the sum of an embedding for its key and one for its value. Value number 10 means "unknown".

```python
def batch(n, g):
    keys = torch.rand(n, 10, generator=g).argsort(-1)[:, :6]      # six different keys
    vals = torch.randint(0, 10, (n, 6), generator=g)
    pick = torch.randint(0, 6, (n, 1), generator=g)
    keys = torch.cat([keys, keys.gather(1, pick)], 1)             # ask for one of them
    return keys, torch.cat([vals, torch.full((n, 1), 10)], 1), vals.gather(1, pick)[:, 0]

class Lookup(nn.Module):
    def __init__(self, use_attention, d=32):
        super().__init__()
        self.key, self.val = nn.Embedding(10, d), nn.Embedding(11, d)
        self.att, self.out, self.use = SelfAttention(d, d), nn.Linear(d, 10), use_attention
    def forward(self, keys, vals):
        x = self.key(keys) + self.val(vals)
        h, w = self.att(x) if self.use else (x.mean(1, keepdim=True), None)
        return self.out(h[:, -1]), w

for use in (False, True):
    torch.manual_seed(0); g = torch.Generator().manual_seed(1)
    model = Lookup(use); opt = torch.optim.Adam(model.parameters(), 3e-3)
    for step in range(400):
        keys, vals, y = batch(128, g)
        loss = F.cross_entropy(model(keys, vals)[0], y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        keys, vals, y = batch(2000, g); logits, w = model(keys, vals)
    print("attention" if use else "average  ", f"right on new sequences: {(logits.argmax(1) == y).float().mean():.1%}")
print("keys  ", keys[0].tolist()); print("values", vals[0].tolist())
print("weights of the last token", w[0, -1].numpy().round(2))
```

Output:

```text
average   right on new sequences: 33.6%
attention right on new sequences: 100.0%
keys   [1, 2, 8, 6, 0, 3, 6]
values [9, 1, 1, 7, 2, 0, 10]
weights of the last token [0.   0.01 0.02 0.97 0.   0.   0.  ]
```

![A grid of attention weights for one new sequence of the trained lookup network. In the last row, which asks for a key, nearly all the weight, 0.97, lies on the earlier token with the same key. In the other rows each token looks mostly at itself.](images/topic-1-lookup.svg)

*What to notice: look at the bottom row. The network was never told to compare keys, only whether its answer was right.*

The average does better than the 10% of blind guessing, because it still holds which values occurred. But it loses which value belonged to which key. Attention solves it with a single layer. In the other rows each token mostly finds itself, because its own key matches best. Only the last token has learned to prefer a partner: its "unknown" value makes it a poor source, so training pushed the weight to the earlier token.

### Masks in code

```python
n = 4
causal = torch.ones(n, n, dtype=torch.bool).tril()
real = torch.tensor([[True, True, True, False],      # sentence 1: three real tokens, one padding
                     [True, True, True, True]])
allowed = causal & real[:, None, :]                  # (2, 4, 4): block columns
torch.manual_seed(0)
z = torch.randn(2, n, 8)
_, w = attention(z, z, z, allowed)
print(allowed[0].int().numpy())
print(w[0].numpy().round(2)); print("row sums", w.sum(-1)[0].tolist())
```

Output:

```text
[[1 0 0 0]
 [1 1 0 0]
 [1 1 1 0]
 [1 1 1 0]]
[[1.   0.   0.   0.  ]
 [0.27 0.73 0.   0.  ]
 [0.01 0.01 0.98 0.  ]
 [0.41 0.55 0.03 0.  ]]
row sums [1.0, 1.0, 0.9999999403953552, 1.0000001192092896]
```

`real[:, None, :]` has shape (2, 1, 4). Broadcasting repeats it for every query, so it blocks columns. Written as `real[:, :, None]` it would block rows, and the padding rows would become "not a number".

**What a missing mask does.** The tokens below are pure chance: eight equally likely symbols. Nobody can predict the next one, so no honest loss can stay below ln 8 = 2.079 on average. The model gets one extra learned vector for each place, an idea that Topic 2 explains.

```python
class Next(nn.Module):
    def __init__(self, d=32, n=9):
        super().__init__()
        self.tok, self.pos = nn.Embedding(8, d), nn.Embedding(n, d)
        self.att, self.out = SelfAttention(d, d), nn.Linear(d, 8)
    def forward(self, t, allowed):
        return self.out(self.att(self.tok(t) + self.pos(torch.arange(t.size(1))), allowed)[0])

tri = torch.ones(8, 8, dtype=torch.bool).tril()
for name, allowed in (("causal mask", tri), ("no mask    ", None)):
    torch.manual_seed(0); model = Next(); opt = torch.optim.Adam(model.parameters(), 3e-3)
    for step in range(600):
        t = torch.randint(0, 8, (64, 9))
        loss = F.cross_entropy(model(t[:, :-1], allowed).flatten(0, 1), t[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    print(name, f"loss {loss.item():.3f}   best honest loss {math.log(8):.3f}")
```

Output:

```text
causal mask loss 2.080   best honest loss 2.079
no mask     loss 0.315   best honest loss 2.079
```

Without the mask the loss falls far below what is possible. The network simply reads the next token. It has learned to copy, and would be useless when the next token does not exist yet.

:::warning A loss that is too good
When a next-token model beats every sensible expectation, suspect the mask first. This is data leakage (Module 4, Topic 1) inside the network.
:::

### Common errors and how to fix them

```python
F.scaled_dot_product_attention(torch.randn(1, 4, 16), torch.randn(1, 4, 8), torch.randn(1, 4, 8))  # error
```

Output:

```text
RuntimeError: Expected size for first two dimensions of batch2 tensor to be: [1, 16] but got: [1, 8].
```

Queries and keys must have the same length *dₖ*. The values may have another length.

```python
F.scaled_dot_product_attention(z, z, z, attn_mask=causal, is_causal=True)  # error
```

Output:

```text
RuntimeError: _scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True
```

Use one or the other. To join a causal and a padding mask, combine them with `&` and pass only `attn_mask`.

```python
nothing = torch.zeros(1, 3, dtype=torch.bool)
print(attention(q, k, v, nothing)[1])
```

Output:

```text
tensor([[nan, nan, nan]])
```

A query with no allowed key gives "not a number", and this spreads to the whole network. Make sure each row has at least one allowed key, or leave out the rows of padding tokens.

```python
wrong = attention(z[0], z[0], z[0])[1] * causal      # mask after the softmax
print("row sums:", wrong.sum(-1).numpy().round(2))
```

Output:

```text
row sums: [0.77 0.57 1.   1.  ]
```

The first rows no longer add up to 1. Mask the scores, not the weights.

### Practice examples

**Practice 1.** Is every row of the output inside the range of the values? Weights that are at least 0 and add up to 1 can only mix.

```python
torch.manual_seed(1)
v2 = torch.randn(5, 3); out2, _ = attention(torch.randn(100, 4), torch.randn(5, 4), v2)
print(bool((out2 <= v2.max(0).values + 1e-6).all() and (out2 >= v2.min(0).values - 1e-6).all()))
```

Output:

```text
True
```

**Practice 2.** Generate step by step without repeating work. Earlier keys and values do not change under a causal mask, so they can be stored. This store is called a **key-value cache**.

```python
full, _ = attention(z, z, z, causal)
K = V = z[:, :0]; steps = []
for i in range(n):
    new = z[:, i:i+1]
    K, V = torch.cat([K, new], 1), torch.cat([V, new], 1)
    steps.append(attention(new, K, V)[0])
print("same result:", torch.allclose(torch.cat(steps, 1), full, atol=1e-6))
```

Output:

```text
same result: True
```

**Practice 3.** Allow only the current token and the one before it. This is a window mask.

```python
window = causal & torch.ones(n, n, dtype=torch.bool).triu(-1)
print(window.int().numpy())
```

Output:

```text
[[1 0 0 0]
 [1 1 0 0]
 [0 1 1 0]
 [0 0 1 1]]
```

**Practice 4.** Mask with added numbers instead of `True` and `False`. A penalty of −1 for each step of distance makes near tokens count more.

```python
i = torch.arange(n)
penalty = -(i[:, None] - i).abs().float()
same = torch.zeros(1, n, 8)                          # all scores equal
print(F.scaled_dot_product_attention(same, same, torch.eye(n)[None], attn_mask=penalty)[0].numpy().round(2))
```

Output:

```text
[[0.64 0.24 0.09 0.03]
 [0.2  0.53 0.2  0.07]
 [0.07 0.2  0.53 0.2 ]
 [0.03 0.09 0.24 0.64]]
```

**Practice 5.** Count the scores for growing lengths.

```python
for length in (1024, 2048, 4096, 8192):
    print(length, "tokens:", f"{length**2:,} scores,", length**2 * 4 // 2**20, "MiB")
```

Output:

```text
1024 tokens: 1,048,576 scores, 4 MiB
2048 tokens: 4,194,304 scores, 16 MiB
4096 tokens: 16,777,216 scores, 64 MiB
8192 tokens: 67,108,864 scores, 256 MiB
```

## Common mistakes

:::warning Softmax over the wrong axis
Each query spreads its attention over the keys, so the softmax runs along the last axis. Check that `w.sum(-1)` gives ones.
:::

:::warning True does not always mean the same
In `F.scaled_dot_product_attention`, `True` means "allowed" [S703]. In the ready-made layer `nn.MultiheadAttention`, `True` means "blocked" [S724]. A mask copied from one to the other runs without an error and does the opposite.
:::

:::warning Dropout that never stops
The function applies `dropout_p` also in evaluation mode. Pass `p if self.training else 0.0` [S703].
:::

:::warning Believing that the weights explain the answer
They show what one layer mixed. In a deep network the mixed vectors already hold information from other tokens.
:::

:::warning Dividing by dₖ and not by √dₖ
The variance would fall to 1/dₖ. For wide keys all scores shrink towards 0, and attention becomes a plain average at the start.
:::

## Key points

:::key One formula
softmax(**QKᵀ** / √dₖ) **V**. Compare, scale, turn into shares, mix.
:::

:::key Three roles
The query asks, the key is compared, the value is handed over. In self-attention all three come from the same sequence.
:::

:::key Why √dₖ
The dot product of random vectors has variance dₖ. Scaling keeps it at 1, so the softmax does not become sharp and gradients survive.
:::

:::key Mask before the softmax
Causal masks hide the future, padding masks hide fill tokens. Every row needs at least one allowed key.
:::

:::key Two weaknesses
Self-attention does not know the order of the tokens, and its cost grows with the square of the length.
:::

## Exam practice

**Short questions**

1. *Give the roles of query, key and value in one sentence each.* (3 marks)

   **Model answer:** The query states what a token is looking for. The key is what each token offers for comparison, and decides how high it scores. The value is the content that is mixed into the output, in proportion to the weights.

2. *Scaled scores are (ln 3, 0). Find the weights.* (2 marks)

   **Model answer:** The powers of *e* are 3 and 1, with sum 4. The weights are 0.75 and 0.25.

3. *Q has shape (5, 64), K has shape (9, 64) and V has shape (9, 32). Give the shape of the weights and of the output.* (2 marks)

   **Model answer:** The weights have shape (5, 9): one row for each query, one column for each key. The output has shape (5, 32).

4. *A padding mask must block columns, not rows. Why?* (2 marks)

   **Model answer:** A column belongs to a key. Blocking it stops every query from using that padding token. Blocking a row would leave a query with no allowed key, which gives "not a number".

5. *Why does a causal model not need the softmax to run again for old tokens when a new token arrives?* (2 marks)

   **Model answer:** Old tokens may not see the new one, so their outputs stay the same. Only the new token needs a query. The old keys and values are read from the cache.

**Long questions**

6. *Prove that the dot product of two random vectors has variance dₖ, state your assumptions, and explain what follows for training.* (10 marks)

   **Model answer:** Assume that all entries of **q** and **k** are independent, with average 0 and variance 1. For one product, E[*qⱼkⱼ*] = E[*qⱼ*]E[*kⱼ*] = 0. Its variance is E[*qⱼ²kⱼ²*] = E[*qⱼ²*]E[*kⱼ²*] = 1. The dₖ products are independent of each other, so their variances add: Var(**q** · **k**) = dₖ. The typical score is therefore of size √dₖ. For large dₖ, the softmax puts nearly all weight on one key. Its derivative αᵢ(δᵢⱼ − αⱼ) is then near 0 for all *i* and *j*, so the query and key matrices receive hardly any gradient. Dividing the scores by √dₖ divides the variance by dₖ and makes it 1 for every width. The argument holds at the start of training. Later the vectors are not independent any more.

7. *Show that self-attention without a mask cannot tell "dog bites man" from "man bites dog" when the output for the token "bites" is used. What changes this?* (8 marks)

   **Model answer:** Let the token vectors be **d**, **b** and **m**, without position information. The output for "bites" is a sum over the three tokens: weight times value. The query comes from **b** in both sentences. The scores **q** · **k** depend only on the token vectors, so "dog" and "man" get the same scores in both orders, and the sum in the softmax is the same. A sum does not depend on the order of its terms. So the output for "bites" is identical in both sentences. It changes if position information is added to the tokens or to the scores, as in Topic 2. A causal mask also makes a difference here: besides itself, "bites" would then see only "dog" in one sentence and only "man" in the other.

## Sources

- [S701] Vaswani and others, "Attention Is All You Need", 2017
- [S702] *Dive into Deep Learning*, "Attention Scoring Functions"
- [S703] PyTorch 2.16, documentation of `scaled_dot_product_attention`
- [S704] Jain and Wallace, "Attention is not Explanation", 2019
- [S705] Dao and others, "FlashAttention", 2022
- [S706] Xiao and others, "Efficient Streaming Language Models with Attention Sinks", 2024
- [S707] Li and others, "BEHRT", 2019
- [S724] PyTorch 2.16, documentation of `nn.MultiheadAttention`

Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
