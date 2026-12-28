# Topic 2: The transformer block

## What you will learn

By the end of this topic you can:

- split attention into several heads, and say when one head is not enough
- compare four ways to tell a transformer about order, and test them on texts longer than those in training
- explain what the feed-forward layer, the residual paths and the normalisation layers each do, and what breaks without them
- build a complete block, check it against the ready-made PyTorch layers, and count its parameters
- choose between an encoder, a decoder and an encoder-decoder for a task

**What you need first:** Topic 1 of this module, layer normalisation (Module 4, Topic 4), skip connections (Module 5, Topic 3) and learning rate warm-up (Module 3, Topic 5).

## The idea in plain words

Self-attention moves information between tokens. On its own it is weak: it only mixes, it does not know the order, and many such layers in a row blur everything into one average. A **transformer block** adds what is missing. A transformer is a stack of such blocks.

**An everyday comparison.** Think of a team that writes a report in rounds. In each round there is first a meeting, where people exchange information. Several small groups meet at the same time, each on its own question. Afterwards everyone goes back to their own desk and thinks alone. In both steps people do not throw away their notes. They add new lines to them. After many rounds the notes are rich, and the first version is still in there.

- The small groups are the **heads** of multi-head attention.
- The desk work is the **feed-forward layer**, which treats each token alone.
- The notes that are kept and extended are the **residual path**.

**Where the comparison stops being true.** People can read their old notes line by line. In a network, old and new information are added into the same vector, and later layers must learn to separate them. Also, people know in which seat they sit. A token does not, unless we tell it.

## Formal definition

:::definition Multi-head attention
**Multi-head attention** runs *h* attention calculations side by side. Each head has its own small query, key and value matrices. The outputs of all heads are joined end to end and multiplied by one more learned matrix.
:::

:::formula Multi-head attention
**MultiHead(X) = [H₁, …, H_h] W_O**, with **Hᵢ = Attention(XWᵢ_Q, XWᵢ_K, XWᵢ_V)**

- **X**: the token vectors, one in each row, with width *d*
- *h*: the number of heads; each head works with width *d/h*
- **Wᵢ_Q**, **Wᵢ_K**, **Wᵢ_V**: the matrices of head *i*, each with shape (*d*, *d/h*)
- […]: join the columns, which gives width *d* again
- **W_O**: a matrix with shape (*d*, *d*) that mixes the heads
:::

:::definition Position-wise feed-forward layer
A **position-wise feed-forward layer** is a small network with one hidden layer, applied to each token vector separately and with the same weights at every position.
:::

:::formula Feed-forward layer of the first transformer
**FFN(x) = max(0, xW₁ + b₁) W₂ + b₂**

- **x**: one token vector with width *d*
- **W₁**, **b₁**: weights and bias that widen the vector, usually to 4*d*
- max(0, …): the ReLU function
- **W₂**, **b₂**: weights and bias that bring it back to width *d*
:::

:::definition Transformer block
A **transformer block** is an attention layer followed by a position-wise feed-forward layer. Each of the two has a residual connection around it and a layer normalisation.
:::

These definitions follow the original paper, which used *d* = **512**, *h* = **8**, a hidden width of **2,048** and **6** layers in each stack [S701].

## How it works

![Two flow diagrams of a block, read from bottom to top. In post-norm, attention is followed by adding the input and then by layer norm, and the same happens with the feed-forward layer. In pre-norm, layer norm comes before attention and before the feed-forward layer, and the straight path from input to output has only two additions on it.](images/topic-2-block.svg)

*What to notice: in the pre-norm block you can walk from input to output and meet nothing but two plus signs.*

### Multi-head attention

One head produces one set of weights for each token, so it hands over one average. If a token needs two different facts from two different places, one average is a poor container: the two values are added, and it is unclear which came from where. Two heads bring two separate averages.

**More heads do not mean more parameters.** Each head is narrower, so the four matrices together always have 4*d²* weights. With *d* = 512 this is 1,048,576, for 1 head or for 16. The amount of calculation is about the same too [S701].

**How many heads?** In the original translation tests, quality on the development data was **24.9** BLEU (a score for translations, higher is better) with 1 head, **25.8** with 8 and with 16, and **25.4** with 32 [S701]. With very many heads each one becomes too narrow to compare well.

Are all heads needed? After training, a large share of them can often be removed with little loss, and some layers manage with a single head [S711]. This seems to contradict the picture above, but it does not have to. Extra heads may help the training to find a good solution, even if the finished network could do without them. How much of the benefit comes from training is still an open question.

### Position information

Topic 1 proved that self-attention without a mask cannot see order. Four ways to add it:

| Method | What it does | Strength | Weakness |
|---|---|---|---|
| Learned | Adds one learned vector for each place | Simple | Nothing is known about places beyond the training length |
| Sine and cosine | Adds a fixed pattern of waves | No parameters, defined for every place | Being defined does not mean the network can use new places |
| Rotary (RoPE) | Turns queries and keys by an angle that grows with the place | Scores depend on the **distance** | Slightly more work in every layer |
| Linear penalty (ALiBi) | Subtracts from each score an amount that grows with the distance | Works well on longer texts | Far tokens are always held back |

:::formula Sine and cosine positions
**PE(p, 2i) = sin(p · ωᵢ)**, **PE(p, 2i + 1) = cos(p · ωᵢ)**, with **ωᵢ = 1 / 10000^(2i/d)**

- *p*: the place of the token, 0, 1, 2, …
- *i*: the number of the pair of columns
- ωᵢ: the speed of the wave in this pair; the first pair turns fast, the last one very slowly
- *d*: the width of the token vector
:::

Why waves? By the addition rules for sine and cosine, moving *k* places on turns each pair by the angle *kωᵢ*, wherever you start. So "3 places back" is the same linear step at every place, and a matrix can learn it. The original authors found that learned vectors worked almost equally well, and hoped that waves would do better on longer texts [S701].

**Rotary positions** use this turning directly [S709]. Take a pair of entries from the query at place *p* and turn it by the angle *pωᵢ*. Do the same with the key at place *s* and the angle *sωᵢ*.

:::formula Why rotary scores depend on the distance
**(R_p q) · (R_s k) = qᵀ R_pᵀ R_s k = qᵀ R_(s−p) k**

- **R_p**: the matrix that turns by the angle *pω*
- **R_pᵀ**: its transpose, which turns back by the same angle
- **R_(s−p)**: two turns joined into one, by the difference of the places
:::

Only *s − p* is left. The token gains order, but no absolute place.

The next picture shows an experiment that you will run below. A small network must name the token that stood **3** places earlier. It is trained on sequences of **24** tokens and tested on **48**.

![Line graph of the share of right answers for each place from 4 to 48. Without position information it is low everywhere. Learned, sine and rotary positions are all perfect up to place 24, where training ended. Beyond it, learned positions drop to chance at once, sine positions fall within a few places and recover only here and there, and rotary positions stay perfect up to place 40 and then drop to about 47%.](images/topic-2-positions.svg)

*What to notice: up to the dashed line three methods look equally good. The difference shows only on lengths that were never trained.*

ALiBi was designed for this case. Its authors trained a model with **1.3 billion** parameters on 1,024 tokens. On 2,048 tokens it matched a sine model that had been trained on 2,048 [S710].

### Feed-forward layers and residuals

**The feed-forward layer** does what attention cannot. For fixed weights, attention is a linear mixture of values. The feed-forward layer brings a non-linear step for each token, and it holds most of the block's parameters: 8*d²* against 4*d²* with the usual hidden width of 4*d*. That is **two thirds**.

Many newer models use a gated version. Two projections of the same token are multiplied entry by entry, so one can switch the other on or off. In tests, some of these versions did better than ReLU or GELU [S712]. GELU is a smooth relative of ReLU.

**The residual path** writes **x** + *f*(**x**) instead of *f*(**x**). You know one reason from Module 5: gradients get a direct way back. In transformers there is a second reason. Attention is an average, and averages of averages become more and more alike. Without residuals the tokens lose their differences within a few layers.

![Two line graphs. Left: similarity between the tokens over 12 untrained layers. Without residuals it passes 0.9 at layer 3 and reaches 1.0 by layer 8. With residuals it rises slowly to 0.15. Right: training loss at a high learning rate for three runs each. Pre-norm falls quickly to 0. Post-norm stays at the level of guessing in two runs and falls slowly in one. Without residuals the loss never leaves the level of guessing.](images/topic-2-residual.svg)

*What to notice: on the left, all tokens become the same vector without residuals. A network cannot learn from tokens it cannot tell apart, as the flat grey lines on the right show.*

**Where to put the normalisation.** The original transformer normalises **after** each addition: LayerNorm(**x** + *f*(**x**)), called **post-norm** [S701]. Most later language models, such as GPT-3, normalise **before** each layer: **x** + *f*(LayerNorm(**x**)), called **pre-norm** [S715]. Analysis shows that at the start of training, post-norm has large gradients near the output, so a high learning rate makes it unstable. This is why it needs warm-up. Pre-norm has well-behaved gradients and could be trained without warm-up [S708].

Be careful with this result. In our small network, both kinds reached almost no loss at the learning rates 0.001, 0.003 and 0.01, with one run each. The difference appears at **0.02**, a very high rate. Pre-norm is easier to train. That alone does not make its final quality better.

### Encoder and decoder types

The same block gives three kinds of network. Only the masks and one extra attention layer differ.

![Three grids of allowed attention. Encoder only: every token may look at every token. Decoder only: the lower triangle. Encoder-decoder: the source part is a full square, the target part a lower triangle, and a full rectangle connects target tokens to source tokens.](images/topic-2-types.svg)

*What to notice: the encoder-decoder contains both other patterns, joined by cross-attention.*

:::definition Encoder, decoder and encoder-decoder
An **encoder-only** transformer uses no causal mask, so each token sees both sides. A **decoder-only** transformer uses a causal mask in every layer. An **encoder-decoder** has an encoder for the source and a causal decoder for the target. Each decoder block has a second attention layer, **cross-attention**, whose queries come from the target and whose keys and values come from the encoder output.
:::

| Type | Named example | Good for | Not suited to |
|---|---|---|---|
| Encoder only | BERT | Labels for texts or words, search vectors | Writing long text |
| Decoder only | GPT-3 | Writing, and tasks put as a text to continue | Using the words to the right of a gap |
| Encoder-decoder | The first transformer, T5 | Turning one text into another, such as translation | Nothing in principle, but it has two stacks to train and serve |

The examples are from *Dive into Deep Learning* [S713]. One reason for the success of decoder-only models is practical: one stack reads the request and writes the answer, and every token gives a training signal. Whether two-sided reading is worth a second stack at very large scale is still discussed.

## Examples

:::example 1. Simple: split and join
A token vector has width 12, and there are 3 heads. Each head works with 12 / 3 = 4 numbers. After attention, 3 × 4 = 12 numbers are joined again. With 5 heads this would not work, because 12 cannot be divided by 5.
:::

:::example 2. By hand: turning a pair
Take ω = 90° for easy numbers. The query pair (1, 0) at place 1 is turned by 90° and becomes (0, 1). The key pair (1, 0) at place 2 is turned by 180° and becomes (−1, 0). The score is 0 × (−1) + 1 × 0 = **0**. Now move both on by 5 places. The query is turned by 540°, the same as 180°, and gives (−1, 0). The key is turned by 630°, the same as 270°, and gives (0, −1). The score is again **0**, because the distance is still 1.
:::

:::example 3. In between: counting BERT
BERT base has 12 layers with *d* = 768 and a hidden width of 3,072 [S714]. For each block, attention has 4 × (768² + 768) = 2,362,368 parameters, the feed-forward layer 2 × 768 × 3,072 + 3,072 + 768 = 4,722,432, and the two normalisations 4 × 768 = 3,072. That is 7,087,872 for each block and **85.1 million** for 12. The table of 30,000 token vectors adds 23.0 million, and 512 places add 0.4 million. The sum is **108.5 million**, close to the published 110 million [S714].
:::

:::example 4. Realistic: GPT-3 on the back of an envelope
A block has about 4*d²* + 8*d²* = 12*d²* parameters. GPT-3 has 96 layers with *d* = 12,288 [S715]. So 12 × 96 × 12,288² ≈ **174 billion**, against the published **175 billion**. One line of arithmetic explains almost the whole model.
:::

## Real-world use

:::realworld Tech: translation
The first transformer was built for translation. Its large version reached **28.4** BLEU from English to German, more than 2 points above the best earlier systems, after **3.5 days** of training on 8 graphics cards [S701].
:::

:::realworld Medicine: reading health records
BEHRT applies the transformer to the history of a patient [S707]. An encoder fits well here, since the whole history is known when the question is asked. If the question is about the future, the later visits must still be kept out of the input.
:::

:::realworld Business: a made-up support desk
Imagine a company that sorts messages into 20 departments and also drafts replies. Sorting needs one label, so an encoder of moderate size is fast and cheap. Drafting needs a decoder. Using one large decoder for both is simpler to run and costs more for each message.
:::

:::realworld Research: fewer heads in use
Because many heads can be removed after training [S711], researchers use head removal in two ways: to make models faster, and to find out which parts do what.
:::

## Code

### Multi-head attention

```python
import math, torch
from torch import nn
import torch.nn.functional as F

def rotate(x):                                     # x: (..., tokens, width)
    n, d = x.shape[-2:]
    angle = torch.arange(n)[:, None] * 10000 ** (-torch.arange(0, d, 2) / d)
    a, b = x[..., 0::2], x[..., 1::2]
    turned = torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1)
    return turned.flatten(-2)

class MultiHead(nn.Module):
    def __init__(self, d, h, rope=False):
        super().__init__()
        assert d % h == 0, "the width must be divisible by the number of heads"
        self.h, self.rope = h, rope
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
    def forward(self, x, causal=True):
        b, n, d = x.shape
        q, k, v = (t.view(b, n, self.h, d // self.h).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        if self.rope:
            q, k = rotate(q), rotate(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)   # (b, h, n, d/h)
        return self.out(y.transpose(1, 2).reshape(b, n, d))

torch.manual_seed(0)
x = torch.randn(2, 5, 32)
mine, ready = MultiHead(32, 4), nn.MultiheadAttention(32, 4, bias=False, batch_first=True)
with torch.no_grad():
    ready.in_proj_weight.copy_(mine.qkv.weight); ready.out_proj.weight.copy_(mine.out.weight)
print("same as PyTorch:", torch.allclose(mine(x, causal=False), ready(x, x, x)[0], atol=1e-6))
for h in (1, 4, 16):
    print(h, "heads:", sum(p.numel() for p in MultiHead(32, h).parameters()), "parameters")
```

Output:

```text
same as PyTorch: True
1 heads: 4096 parameters
4 heads: 4096 parameters
16 heads: 4096 parameters
```

- One matrix computes all queries, keys and values at once, and `chunk` cuts the result in three.
- `view` splits the width into heads. `transpose(1, 2)` moves the heads in front of the tokens, so that attention runs for each head separately.
- `reshape` joins the heads again. If you forget the second `transpose`, the shape is right and the content is scrambled.

**The settings of `nn.MultiheadAttention`** [S724]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `embed_dim`, `num_heads` | Total width and number of heads | Must be given | Each head gets `embed_dim // num_heads` |
| `dropout` | Dropout on the weights | `0.0` | Active only in training mode |
| `batch_first` | Input is (batch, tokens, width) | `False`: (tokens, batch, width) | Which axis is mixed! |
| `need_weights` (when called) | Also return the weights | `True` | `False` is faster |
| `attn_mask`, `key_padding_mask` (when called) | `True` means **blocked** | `None` | The opposite of Topic 1's function |

The setting `batch_first` causes silent errors. Below, only sentence 1 is changed, and we look at sentence 0:

```python
changed = x.clone(); changed[1] += 1.0
for first in (True, False):
    torch.manual_seed(0); layer = nn.MultiheadAttention(32, 4, batch_first=first)
    same = torch.allclose(layer(x, x, x)[0][0], layer(changed, changed, changed)[0][0])
    print("batch_first =", first, "-> sentence 0 unchanged:", same)
```

Output:

```text
batch_first = True -> sentence 0 unchanged: True
batch_first = False -> sentence 0 unchanged: False
```

With the wrong setting, the layer mixes the sentences of a batch and not the tokens of a sentence. There is no error message.

### When one head is not enough

Each token must name **both** neighbours: the token before it and the token after it.

```python
def train_heads(h, steps=300, n=12, d=32):
    torch.manual_seed(0)
    net = nn.ModuleDict(dict(tok=nn.Embedding(10, d), pos=nn.Embedding(n, d), att=MultiHead(d, h), out=nn.Linear(d, 20)))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    def run(size):
        t = torch.randint(0, 10, (size, n))
        z = net["out"](net["att"](net["tok"](t) + net["pos"](torch.arange(n)), causal=False))
        return z[:, 1:-1].reshape(-1, 2, 10), torch.stack([t[:, :-2], t[:, 2:]], -1).reshape(-1, 2)
    for _ in range(steps):
        z, y = run(64); loss = F.cross_entropy(z.flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): z, y = run(500)
    return (z.argmax(-1) == y).all(1).float().mean().item()

for h in (1, 2):
    print(h, "head(s): both neighbours right in", f"{train_heads(h):.1%}")
```

Output:

```text
1 head(s): both neighbours right in 17.8%
2 head(s): both neighbours right in 100.0%
```

Both networks have the same number of parameters. One head can hand over only one mixture of the two neighbours, and the linear layer after it cannot take the mixture apart.

### Positions, inside and beyond the training length

```python
def waves(n, d):
    angle = torch.arange(n)[:, None] * 10000 ** (-torch.arange(0, d, 2) / d)
    return torch.stack([angle.sin(), angle.cos()], -1).flatten(-2)

def train_positions(kind, steps=350, n=24, longer=48, back=3, d=32):
    torch.manual_seed(0)
    net = nn.ModuleDict(dict(tok=nn.Embedding(10, d), att=MultiHead(d, 2, rope=kind == "rotary"),
                             out=nn.Linear(d, 10), pos=nn.Embedding(longer, d)))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    def run(size, n):
        t = torch.randint(0, 10, (size, n)); x = net["tok"](t)
        if kind == "sine": x = x + waves(n, d)
        if kind == "learned": x = x + net["pos"](torch.arange(n))
        return net["out"](net["att"](x))[:, back:], t[:, :-back]
    for _ in range(steps):
        z, y = run(64, n); loss = F.cross_entropy(z.flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): z, y = run(1000, longer)
    right = (z.argmax(-1) == y).float().mean(0)
    return right[:n - back].mean().item(), right[n - back:].mean().item()

for kind in ("none", "learned", "sine", "rotary"):
    inside, beyond = train_positions(kind)
    print(f"{kind:8s} trained places {inside:6.1%}   new places {beyond:6.1%}")
```

Output:

```text
none     trained places  27.4%   new places  18.5%
learned  trained places 100.0%   new places  11.9%
sine     trained places  99.9%   new places  34.4%
rotary   trained places 100.0%   new places  84.4%
```

Chance is 10%. The learned vectors for places 25 to 48 were never trained, so they are random numbers. The sine pattern exists there, but the network has never seen those values. Rotary scores depend on the distance only, and a distance of 3 was trained at every place. So why does the rotary network fail from place 42 onwards? There, for the first time, a token stands at distance 41. The fastest pair of numbers turns by 1 radian for each place, and 41 − 3 = 38 places are almost exactly 6 full turns (6 × 2π = 37.7). The second pair turns by 0.32 radians for each place. Over 38 places this is 12.0, not far from 2 full turns (12.6). To these two pairs together, distance 41 looks much like distance 3. One pair alone is not enough: at distance 28 the fastest pair fits even better, but the second does not, and nothing goes wrong there. A longer training length should teach the network to tell the two distances apart with the slower pairs. We did not test this.

We repeated the test with five more seeds. In all six runs the fall began at place 41 or 42, and between 82% and 94% of the new places were right. Learned vectors stayed near 12%, and sine positions between 24% and 34%. So the place of the failure is no accident of one run, but its size varies.

A check of the distance rule, with the same two vectors at different places:

```python
torch.manual_seed(0)
q, k = torch.randn(8), torch.randn(8)
Q, K = rotate(q.expand(40, 8)), rotate(k.expand(40, 8))
print("places  2 and  5:", round((Q[2] @ K[5]).item(), 4))
print("places 30 and 33:", round((Q[30] @ K[33]).item(), 4))
print("places  2 and  9:", round((Q[2] @ K[9]).item(), 4))
```

Output:

```text
places  2 and  5: 1.5851
places 30 and 33: 1.5851
places  2 and  9: 0.1338
```

### The whole block

```python
class Block(nn.Module):
    def __init__(self, d, h, rope=True):
        super().__init__()
        self.att, self.n1, self.n2 = MultiHead(d, h, rope), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, causal=True):
        x = x + self.att(self.n1(x), causal)
        return x + self.ffn(self.n2(x))

count = lambda m: sum(p.numel() for p in m.parameters())
block = Block(64, 4)
print("attention", count(block.att), " feed-forward", count(block.ffn), " total", count(block))
print("share of the feed-forward layer", f"{count(block.ffn) / count(block):.0%}")
```

Output:

```text
attention 16384  feed-forward 33088  total 49728
share of the feed-forward layer 67%
```

Do residuals matter? We send random tokens through 12 untrained layers and measure how similar the tokens become. A value of 1 means that all of them point in the same direction.

```python
def similarity(x):
    z = F.normalize(x, dim=-1); n = x.size(1)
    return (((z @ z.transpose(1, 2)).sum((1, 2)) - n) / (n * (n - 1))).mean().item()

for keep in (True, False):
    torch.manual_seed(0); x = torch.randn(8, 32, 64); r = []
    for _ in range(12):
        b = Block(64, 4)
        x = b(x) if keep else b.ffn(b.n2(b.att(b.n1(x))))
        r.append(similarity(x))
    print("with residuals   " if keep else "without residuals", [round(v, 2) for v in r[::3] + r[-1:]])
```

Output:

```text
with residuals    [0.01, 0.05, 0.08, 0.13, 0.15]
without residuals [0.64, 0.95, 0.99, 1.0, 1.0]
```

**The settings of `nn.TransformerEncoderLayer`** [S724]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `d_model`, `nhead` | Width and heads | Must be given | Size of the block |
| `dim_feedforward` | Hidden width | `2048` | Does **not** follow `d_model`: set it yourself |
| `dropout` | Dropout after both layers and on the weights | `0.1` | More regularisation |
| `activation` | `"relu"`, `"gelu"` or a function | `"relu"` | Shape of the non-linear step |
| `norm_first` | `True` is pre-norm | `False` | Where the normalisation stands |
| `batch_first` | As above | `False` | Which axis is mixed |

```python
for width in (2048, 256):
    print("dim_feedforward", width, "->", count(nn.TransformerEncoderLayer(64, 4, dim_feedforward=width)), "parameters")
layer = nn.TransformerEncoderLayer(64, 4, 256, dropout=0.0, batch_first=True, norm_first=True)
x = torch.randn(1, 6, 64); y = x.clone(); y[:, 4] = torch.randn(64)
blocked = torch.ones(6, 6, dtype=torch.bool).triu(1)          # True = blocked
print([torch.allclose(a, b, atol=1e-5) for a, b in zip(layer(x, src_mask=blocked)[0], layer(y, src_mask=blocked)[0])])
```

Output:

```text
dim_feedforward 2048 -> 281152 parameters
dim_feedforward 256 -> 49984 parameters
[True, True, True, True, False, False]
```

The first two lines show a trap: with a width of 64, the default hidden width is 32 times as large. The last line shows that an "encoder" layer with a causal mask behaves as a decoder-only block. A change at place 4 (counting from 0) is seen only from place 4 onwards.

### Common errors and how to fix them

```python
MultiHead(32, 5)  # error
```

Output:

```text
AssertionError: the width must be divisible by the number of heads
```

Choose a width that the number of heads divides.

```python
nn.MultiheadAttention(32, 4, batch_first=True)(torch.randn(2, 5, 16), torch.randn(2, 5, 16), torch.randn(2, 5, 16))  # error
```

Output:

```text
AssertionError: was expecting embedding dimension of 32, but got 16
```

The input width must equal `embed_dim`. Add a linear layer in front, or change `embed_dim`.

```python
nn.Embedding(24, 32)(torch.arange(30))  # error
```

Output:

```text
IndexError: index out of range in self
```

This is what learned positions do when a text is longer than the table. Cut the text, or use a method without a table.

### Practice examples

**Practice 1.** Check that the feed-forward layer treats every token alone.

```python
x = torch.randn(1, 5, 64)
print(torch.allclose(block.ffn(x)[:, 2], block.ffn(x[:, 2]), atol=1e-6))
```

Output:

```text
True
```

**Practice 2.** Estimate GPT-3 from two numbers.

```python
layers, d = 96, 12288
print(f"{12 * layers * d**2 / 1e9:.0f} billion")
```

Output:

```text
174 billion
```

**Practice 3.** Cross-attention: 4 target tokens ask 7 source tokens.

```python
target, source = torch.randn(1, 4, 32), torch.randn(1, 7, 32)
y, w = nn.MultiheadAttention(32, 4, batch_first=True)(target, source, source)
print(tuple(y.shape), tuple(w.shape))
```

Output:

```text
(1, 4, 32) (1, 4, 7)
```

**Practice 4.** Show that moving 3 places on is the same linear step everywhere in the wave pattern.

```python
P = waves(100, 16).double()
step = torch.linalg.lstsq(P[:50], P[3:53]).solution        # fitted on places 0 to 49
print("largest error on places 50 to 96:", f"{(P[50:97] @ step - P[53:100]).abs().max():.4f}")
```

Output:

```text
largest error on places 50 to 96: 0.0088
```

**Practice 5.** Build a gated feed-forward layer with about the same number of parameters. It has three matrices, so its hidden width is 2/3 of 4*d*.

```python
class Gated(nn.Module):
    def __init__(self, d):
        super().__init__(); m = int(8 * d / 3)
        self.a, self.g, self.o = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False)
    def forward(self, x): return self.o(self.a(x) * F.silu(self.g(x)))    # silu(x) = x times sigmoid(x)
print("gated", count(Gated(64)), " plain", count(block.ffn), " shape", tuple(Gated(64)(x).shape))
```

Output:

```text
gated 32640  plain 33088  shape (1, 5, 64)
```

## Common mistakes

:::warning Believing that more heads add capacity
With a fixed width, the number of parameters stays the same. More heads make each head narrower.
:::

:::warning Forgetting the position information
The network still trains and the loss still falls, because much can be learned from which words occur. It only never learns the order. Test it with shuffled input.
:::

:::warning Testing only on the training length
Three position methods looked equal inside the trained range. If long inputs matter, test on long inputs.
:::

:::warning Leaving out the last normalisation in a pre-norm stack
In a pre-norm network the residual path is never normalised. Add one LayerNorm after the last block, before the output layer.
:::

:::warning Using a causal mask for a labelling task
If the whole text is known, a causal mask only hides useful words.
:::

## Key points

:::key The block
Attention moves information between tokens. The feed-forward layer works on each token alone. Both add to a residual path.
:::

:::key Heads
*h* heads of width *d/h* cost the same as one wide head. They allow several separate mixtures.
:::

:::key Order must be added
Learned vectors, waves, rotation or a penalty for distance. Rotary scores depend only on the distance.
:::

:::key Residuals and normalisation
Without residuals the tokens become the same vector. Pre-norm is more stable at high learning rates than post-norm.
:::

:::key Three types
Encoder: sees both sides. Decoder: sees only the past. Encoder-decoder: both, joined by cross-attention.
:::

:::key A rule for sizes
A block has about 12*d²* parameters, two thirds of them in the feed-forward layer.
:::

## Exam practice

**Short questions**

1. *A layer has width 768 and 12 heads. How wide is one head, and how many weights do the four matrices have without bias?* (2 marks)

   **Model answer:** One head has width 768 / 12 = 64. The four matrices have 4 × 768² = 2,359,296 weights.

2. *Name two reasons for residual connections in a transformer.* (2 marks)

   **Model answer:** Gradients get a direct path back to early layers. They also keep the tokens different from each other: repeated averaging without residuals would make all token vectors alike.

3. *What is the difference between self-attention and cross-attention in a decoder block?* (2 marks)

   **Model answer:** In self-attention the queries, keys and values come from the target sequence, with a causal mask. In cross-attention the queries come from the target, and the keys and values from the encoder output, without a causal mask.

4. *Why may a decoder-only model with learned positions fail on a text of 3,000 tokens if it was trained on 2,048?* (2 marks)

   **Model answer:** Its table has vectors for 2,048 places only. For later places there is no vector, or one that was never trained.

5. *Estimate the number of parameters of 24 blocks with width 1,024.* (2 marks)

   **Model answer:** 12 × 24 × 1,024² = 301,989,888, about 302 million, without embeddings.

**Long questions**

6. *Prove that rotary scores depend only on the distance between two places. Then explain what this means for texts longer than those in training, and what it does not guarantee.* (10 marks)

   **Model answer:** Let **R_p** turn a pair of numbers by the angle *pω*. The score of a query at place *p* with a key at place *s* is (**R_p q**) · (**R_s k**) = **qᵀR_pᵀR_s k**. The transpose of a rotation is the rotation back, so **R_pᵀR_s** turns by *sω* − *pω* = (*s* − *p*)ω. The score is **qᵀR**₍ₛ₋ₚ₎**k** and contains only the distance. The same holds for every pair, and the full score is the sum over the pairs. A rule such as "look 3 places back" that was learned at places 1 to 24 therefore gives the same score at place 100. It does not guarantee good results on long texts. Larger distances that never occurred in training give new angles, and the fast pairs can turn to nearly the same angles as for a short distance, so a far token is confused with a near one. Also, the softmax now shares its total among more tokens, so the weight on the right one can fall.

7. *Compare pre-norm and post-norm: write both formulas, describe what happens to the gradient, and judge the claim "pre-norm is better".* (10 marks)

   **Model answer:** Post-norm computes **x** ← LayerNorm(**x** + *f*(**x**)). Pre-norm computes **x** ← **x** + *f*(LayerNorm(**x**)). In pre-norm the derivative of the output by the input contains the identity, so the gradient passes through the additions unchanged. In post-norm every step also passes through a normalisation. Theory shows that post-norm has large gradients near the output at the start, so high learning rates make training unstable and warm-up is needed. Pre-norm can be trained without it. The claim is too general. Pre-norm is easier to train, but with a suitable learning rate and warm-up, post-norm can learn just as well, as our small experiment showed. The choice also depends on depth, and a pre-norm stack needs one more normalisation at the end.

## Sources

- [S701] Vaswani and others, "Attention Is All You Need", 2017
- [S707] Li and others, "BEHRT", 2019
- [S708] Xiong and others, "On Layer Normalization in the Transformer Architecture", 2020
- [S709] Su and others, "RoFormer", 2021
- [S710] Press, Smith and Lewis, "Train Short, Test Long", 2021
- [S711] Michel, Levy and Neubig, "Are Sixteen Heads Really Better than One?", 2019
- [S712] Shazeer, "GLU Variants Improve Transformer", 2020
- [S713] *Dive into Deep Learning*, "Large-Scale Pretraining with Transformers"
- [S714] Devlin and others, "BERT", 2018
- [S715] Brown and others, "Language Models are Few-Shot Learners", 2020
- [S724] PyTorch 2.16, documentation of `nn.MultiheadAttention` and `nn.TransformerEncoderLayer`

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
