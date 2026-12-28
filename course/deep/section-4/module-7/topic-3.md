# Topic 3: Pretraining language models

## What you will learn

By the end of this topic you can:

- explain how plain text becomes training data without any labels
- write the loss of a next-token model and of a masked model, and train both from scratch
- compare a loss with the best possible loss, and turn it into perplexity
- build a byte pair tokeniser by hand and in code, and measure whom it serves badly
- test a text collection for repeats, for copied test questions and for memorised secrets, and say why each one matters

**What you need first:** Topics 1 and 2 of this module, cross-entropy (Module 2, Topic 1), tokens and embeddings (Module 6, Topic 1) and data leakage (Module 4, Topic 1).

## The idea in plain words

Labels are expensive. Text is not. **Pretraining** makes a task out of the text itself: hide a part, and let the network guess it. The text holds the right answers, so nobody has to write them.

There are two main ways to hide something. One hides the **next** token: "The nurse reads the …". The other hides tokens **in the middle**: "The … reads the chart". To guess well, a network must pick up spelling, grammar, facts and habits of the texts. Later it can be adapted to a real task with far fewer labelled examples. That is Topic 4.

**An everyday comparison.** Think of a person who learns a language only from newspapers with holes in them. After thousands of pages they can fill most holes. They have learned words, grammar and many facts, and also the errors and prejudices of those newspapers.

**Where the comparison stops being true.** The person connects words with things they have seen and touched. The network has only the text. It is also never told what is true. It learns what is **likely to be written**, and the two are not the same.

## Formal definition

:::definition Language model
A **language model** gives a probability to a sequence of tokens, or to the tokens that are missing from it.
:::

:::formula Next-token loss
**L = −(1/T) Σₜ ln p(xₜ | x₁, …, xₜ₋₁)**

- *T*: the number of tokens that are predicted
- *xₜ*: the token at place *t*
- *p*(*xₜ* | …): the probability that the model gives to the true token, when it has seen only the tokens before it
- ln: the natural logarithm; Σₜ adds over all places
:::

This is cross-entropy at every place. It rests on the product rule: the probability of a whole text is the product of the probabilities of each token given the earlier ones, and the logarithm turns the product into a sum.

:::formula Masked loss
**L = −(1/|M|) Σₜ∈ₘ ln p(xₜ | x̃)**

- *M*: the set of chosen places, and |*M*| how many there are
- **x̃**: the whole text after the chosen places were disturbed
- *xₜ*: the true token at place *t*
:::

:::definition Perplexity
The **perplexity** of a model is *e* to the power of its average loss in natural logarithms. A model with perplexity *k* is as uncertain, on average, as one that chooses among *k* equally likely tokens.
:::

:::definition Tokeniser
A **tokeniser** cuts text into tokens from a fixed list, the **vocabulary**, and gives each token a number. It also turns numbers back into text.
:::

## How it works

### Masked and next-token training

![Two rows show the same sentence, the nurse reads the chart. In next-token training the input is the sentence and the target at every place is the following word, so five words give five targets. In masked training one word, reads, is replaced by a mask symbol, and only that place has a target.](images/topic-3-goals.svg)

*What to notice: count the orange boxes. Next-token training learns from every place, masked training only from the hidden ones.*

| | Next token | Masked |
|---|---|---|
| Network type | Decoder only, causal mask | Encoder only, no causal mask |
| Sees | The left side | Both sides |
| Places that give a signal | All | About 15% in BERT [S714] |
| Can write text | Yes, one token at a time | Not in a natural way |
| Typical use | Text generation, tasks written as text | Labels, search vectors |

**Why not predict every word from both sides?** In a deep network without a mask, each place would soon contain information about its neighbours, and the neighbours about it. The word to be predicted could see itself through them [S714]. So the word must really be hidden.

**The 80, 10, 10 rule.** BERT chooses **15%** of the tokens. Of these, **80%** become the symbol [MASK], **10%** a random token, and **10%** stay as they are [S714]. If all chosen places became [MASK], the network could learn that unmasked places never matter. Also, [MASK] never appears in real use. The mixture forces a useful vector at every place.

**How good can a loss get?** Language is not fully predictable, so the best loss is above 0. In real text nobody knows this lower limit. For this reason our first experiment uses a made-up language whose limit we can calculate.

:::formula Lowest possible loss
**H = −Σ p(x) ln p(x)**

- *H*: the **entropy**, the average uncertainty of the source of the text
- *p*(*x*): the true probability of each possibility
:::

A model that reaches *H* knows everything there is to know about the source. A test loss below *H* is a sign of leakage or of memorised text.

### Tokenisers

Whole words make a huge vocabulary, and every new word is unknown. Single characters know every word but give long sequences, and Topic 1 showed that the cost of attention grows with the square of the length. Pieces of words lie between the two.

**Byte pair encoding** (BPE) builds the pieces from data [S716]:

1. Write each word as single characters, plus a mark for the end of the word.
2. Count all neighbouring pairs, weighted by how often each word occurs.
3. Join the most frequent pair everywhere into a new symbol.
4. Repeat for a fixed number of joins, and remember their order.

The vocabulary has as many entries as there were characters at the start, plus one for each join. To cut a new word, start from characters and apply the joins in the learned order. No word is ever unknown, as long as its characters are known. Models such as GPT-3 begin with the 256 possible **bytes** and not with letters [S715], so that every text in every script can be written.

**The choice is not neutral.** The pieces fit the texts they were learned from. The next picture uses a tokeniser that we train on English technical texts. The four test sentences say the same thing.

![Line graph of tokens for each word against the number of joins, from 0 to 600, for the same sentence in four languages. They start between 5.3 and 6.1. English falls to 1.8, French to 2.6, Spanish to 2.8 and German only to 3.3.](images/topic-3-bpe.svg)

*What to notice: every language gains, but the language of the training texts gains most.*

Real tokenisers show the same effect. For the same content, the number of tokens can differ between languages by a factor of up to **15** [S719]. People who write in a badly served language pay more for each request, wait longer, and fit less text into the model.

### Data quality

**Where the text comes from.** Large collections begin with copies of the public web. The mix for GPT-3 is an example [S715]:

| Part | Tokens available | Share in training | Times seen on average |
|---|---|---|---|
| Common Crawl (web), filtered | 410 billion | 60% | 0.44 |
| WebText2 | 19 billion | 22% | 2.9 |
| Books1 | 12 billion | 8% | 1.9 |
| Books2 | 55 billion | 8% | 0.43 |
| Wikipedia | 3 billion | 3% | 3.4 |

The shares are rounded. The authors trusted some sources more, and let the model read those several times. Most of the web text was never read at all.

Four checks decide much of the quality.

**1. Repeats.** The web repeats itself. One 61-word sentence occurred more than **60,000** times in a well-known collection. Models trained on such data copied more than **1%** of their free output word for word from the training text. After removing repeats, copying became **ten times** rarer [S717]. The picture shows the mechanism in a small model that reads random codes exactly once through.

![Bar chart of the share of secret codes that a small model completes correctly after one pass, by how often each code was in the text. The averages of five runs are 0% for never or once, 7% for 4 times, 79% for 16 times, 96% for 64 times and 99% for 128 times.](images/topic-3-memory.svg)

*What to notice: the codes are random numbers, so a right answer can only come from memory. Repeats turn a private detail into a memorised one.*

**2. Test questions in the training text.** More than **4%** of the validation text in some standard collections also stood in the training part [S717]. Scores are then too good. The GPT-3 authors searched for overlaps and found that an error in their filter had missed some. Training again was too expensive, so they compared the results on clean and on full test sets instead [S715]. The check used runs of 13 words.

**3. Filters have side effects.** A study of a large web collection found patents, military websites, machine-translated text and test examples in it. Its list of forbidden words had removed a more than fair share of texts from and about minorities [S718]. A filter is a decision about whose language counts.

**4. Good text beats more text, up to a point.** FineWeb gathers about **15 trillion** tokens from the web. A part chosen for its educational value, with **1.3 trillion**, gave much better results on tests of knowledge and reasoning [S722].

**How much text for how large a model?** A study of more than 400 models found that both should grow together: twice the parameters, twice the tokens. With the same computing budget, a model with **70 billion** parameters and four times as much text beat one with **280 billion** [S720]. Module 10 returns to this rule.

**Open problems.** Nobody can yet say in general which text improves which skill. Removing repeats lowers memorisation but does not end it. Consent and copyright of web text are disputed (Module 8, Topic 5). And a loss measures what is likely, not what is true (Topic 5).

## Examples

:::example 1. Simple: a loss by hand
A model gives the true tokens of a three-token text the probabilities 0.5, 0.25 and 0.5. The loss is −(ln 0.5 + ln 0.25 + ln 0.5) / 3 = (0.693 + 1.386 + 0.693) / 3 = **0.924**. The perplexity is *e*^0.924 = **2.52**. The model is as unsure as if it chose among about two and a half tokens.
:::

:::example 2. By hand: two joins
The words are "low" (5 times), "lower" (2 times) and "new" (6 times). As characters with the end mark `_`, the pair `w _` occurs 5 + 6 = 11 times, `l o` and `o w` 7 times each, `n e` and `e w` 6 times each. The first join is `w_`. Now "low" is `l o w_` and "lower" is `l o w e r _`. The pair `l o` still occurs 7 times, but `o w` only 2 times, since most of its `w` are now part of `w_`. The second join is `lo`.
:::

:::example 3. In between: the starting loss
Before training, a model with 30,000 tokens is almost uniform, so its loss should be near ln 30,000 = **10.3**. A first loss of 25 points to starting weights that are too large. A first loss of 2 points to leakage.
:::

:::example 4. Realistic: what one page gives
A page has 500 tokens. A next-token model gets about 499 training signals from it in one pass. A masked model gets about 75, which is 15%. But it sees both sides at each of them, so each guess can use more information. Neither count alone tells which model will be better for a given task.
:::

## Real-world use

:::realworld Finance: a model for one field
Bloomberg trained a language model with **50 billion** parameters on **363 billion** tokens of financial text and **345 billion** tokens of general text. The company reports better results on financial tasks without a loss on general ones [S721].
:::

:::realworld Medicine: starting from zero
For medical research texts, a model pretrained only on such texts did better than a general model that was trained further on them, as long as enough medical text was available [S723]. One reason to expect this: the vocabulary itself is then made of medical word pieces.
:::

:::realworld Business: the bill is counted in tokens
Imagine a shop that sends 1 million customer messages a month to a paid model. If the tokeniser needs twice as many tokens for the language of its customers, the bill doubles too, with the same content. Measure this before you sign a contract.
:::

:::realworld Tech: cleaning at web scale
FineWeb documents its cleaning steps with experiments: small models were trained with and without a step, and the step stayed if it helped [S722]. Data work is tested like any other part of a model.
:::

## Code

### Two pretraining goals on one made-up language

Each sentence has the form "the old nurse reads the chart .". There are 4 adjectives, 4 people, 2 verbs for each person and 2 objects for each verb, all equally likely.

```python
import math, random, torch
from torch import nn
import torch.nn.functional as F

DOES = {"nurse": ["checks", "reads"], "pilot": ["checks", "flies"], "baker": ["sells", "bakes"], "farmer": ["sells", "grows"]}
WHAT = {"checks": ["pulse", "engine"], "reads": ["chart", "map"], "flies": ["plane", "glider"],
        "sells": ["bread", "apples"], "bakes": ["cake", "rolls"], "grows": ["wheat", "beans"]}
ADJ = ["old", "young", "tired", "quiet"]
rng = random.Random(0)

def sentence():
    who = rng.choice(list(DOES)); verb = rng.choice(DOES[who])
    return ["the", rng.choice(ADJ), who, verb, "the", rng.choice(WHAT[verb]), "."]

vocab = sorted({"the", ".", *ADJ, *DOES, *WHAT, *sum(WHAT.values(), [])}) + ["[MASK]"]
ID = {w: i for i, w in enumerate(vocab)}
def batch(n):                                      # a full stop, then three sentences
    return torch.tensor([[ID["."]] + [ID[w] for _ in range(3) for w in sentence()] for _ in range(n)])

print(" ".join(vocab[i] for i in batch(1)[0]))
best = (math.log(4) + math.log(4) + math.log(2) + math.log(2)) / 7
print(f"{len(vocab)} tokens, loss of a blind guess {math.log(len(vocab)):.2f}, best possible {best:.3f}")
```

Output:

```text
. the old farmer grows the beans . the tired farmer grows the beans . the young baker sells the apples .
29 tokens, loss of a blind guess 3.37, best possible 0.594
```

In each sentence of 7 tokens, only the adjective, the person, the verb and the object are uncertain. This gives the best possible loss.

The network is a small stack of blocks from Topic 2, with learned positions. One switch, `causal`, decides which kind of model it is.

```python
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.qkv, self.out = h, nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, causal):
        b, n, d = x.shape
        q, k, v = (t.view(b, n, self.h, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.n2(x))

class LanguageModel(nn.Module):
    def __init__(self, tokens, causal, d=48, layers=2, longest=32):
        super().__init__()
        self.tok, self.pos, self.causal = nn.Embedding(tokens, d), nn.Embedding(longest, d), causal
        self.blocks = nn.ModuleList(Block(d, 4) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, tokens)
        for e in (self.tok, self.pos): nn.init.normal_(e.weight, std=0.02)
    def forward(self, t):
        x = self.tok(t) + self.pos(torch.arange(t.size(1)))
        for b in self.blocks: x = b(x, self.causal)
        return self.head(self.norm(x))

def step(model, opt, loss):
    opt.zero_grad(); loss.backward(); opt.step(); return loss.item()

torch.manual_seed(0)
gpt = LanguageModel(len(vocab), causal=True); opt = torch.optim.AdamW(gpt.parameters(), 3e-3)
for i in range(401):
    t = batch(32)
    loss = step(gpt, opt, F.cross_entropy(gpt(t[:, :-1]).flatten(0, 1), t[:, 1:].flatten()))
    if i % 100 == 0: print(f"step {i:3d}  loss {loss:.3f}  perplexity {math.exp(loss):6.2f}")
```

Output:

```text
step   0  loss 3.672  perplexity  39.32
step 100  loss 0.622  perplexity   1.86
step 200  loss 0.607  perplexity   1.83
step 300  loss 0.601  perplexity   1.82
step 400  loss 0.603  perplexity   1.83
```

- `t[:, :-1]` is the input and `t[:, 1:]` the target: the same text, moved by one place.
- The loss settles close to the best possible value. It can fall a little below it on a single batch by luck, but not on average.

Now the masked model, with the rule of BERT.

```python
MASK = ID["[MASK]"]
def disturb(t, share=0.15):
    pick, u, x = torch.rand(t.shape) < share, torch.rand(t.shape), t.clone()
    x[pick & (u < 0.8)] = MASK
    swap = pick & (u >= 0.8) & (u < 0.9)
    x[swap] = torch.randint(0, MASK, (int(swap.sum()),))
    return x, pick

torch.manual_seed(0)
bert = LanguageModel(len(vocab), causal=False); opt = torch.optim.AdamW(bert.parameters(), 3e-3)
for i in range(601):
    t = batch(32); x, pick = disturb(t)
    loss = step(bert, opt, F.cross_entropy(bert(x)[pick], t[pick]))
    if i % 200 == 0: print(f"step {i:3d}  masked loss {loss:.3f}")
```

Output:

```text
step   0  masked loss 3.628
step 200  masked loss 0.540
step 400  masked loss 0.338
step 600  masked loss 0.533
```

Do not compare this loss with the one above. The two tasks ask different questions. A fair comparison hides the same word from both:

```python
t = batch(1000)
with torch.no_grad():
    for name, place in (("adjective", 9), ("person", 10), ("verb", 11), ("object", 13)):
        x = t.clone(); x[:, place] = MASK
        left = (gpt(t[:, :place])[:, -1].argmax(-1) == t[:, place]).float().mean()
        both = (bert(x)[:, place].argmax(-1) == t[:, place]).float().mean()
        print(f"{name:10s} left side only {left:.0%}   both sides {both:.0%}")
```

Output:

```text
adjective  left side only 25%   both sides 24%
person     left side only 25%   both sides 76%
verb       left side only 49%   both sides 100%
object     left side only 50%   both sides 47%
```

The numbers can be explained by counting. From the left, a person is one of 4 (25%). From both sides, the verb often gives the person away: "bakes" means the baker, while "sells" leaves two candidates. That gives ½ × 1 + ½ × ½ = 75%. The verb is certain, because every object belongs to one verb only. For the object, nothing useful follows on the right.

Only the first model can write:

```python
torch.manual_seed(3)
t = torch.tensor([[ID["."]]])
for _ in range(14):
    p = gpt(t)[:, -1].softmax(-1)
    t = torch.cat([t, torch.multinomial(p, 1)], 1)
print(" ".join(vocab[i] for i in t[0, 1:]))
```

Output:

```text
the quiet baker sells the apples . the young pilot checks the engine .
```

**The settings of the masked goal**

| Setting | Meaning | BERT's value | What changes |
|---|---|---|---|
| `share` | Share of tokens to predict | 0.15 | Higher: more signals, less text left to read |
| 80 / 10 / 10 | Mask, random, unchanged | as named | All [MASK]: unmasked places are never trained |

```python
for share in (0.05, 0.15, 0.50, 0.90):
    torch.manual_seed(0); m = LanguageModel(len(vocab), causal=False); opt = torch.optim.AdamW(m.parameters(), 3e-3)
    for _ in range(200):
        t = batch(32); x, pick = disturb(t, share)
        step(m, opt, F.cross_entropy(m(x)[pick], t[pick]))
    t = batch(1000); x = t.clone(); x[:, 11] = MASK
    print(f"share {share:.2f}: verb found from both sides {(m(x)[:, 11].argmax(-1) == t[:, 11]).float().mean():.0%}")
```

Output:

```text
share 0.05: verb found from both sides 25%
share 0.15: verb found from both sides 100%
share 0.50: verb found from both sides 100%
share 0.90: verb found from both sides 34%
```

With a share of 5% there are too few signals for 200 steps. With 90% there is almost no text left from which to guess. Both ends learn slowly.

### A tokeniser from scratch

The training text is real: the English descriptions of six data sets that come with scikit-learn.

```python
import re, collections
from sklearn import datasets
text = " ".join(getattr(datasets, "load_" + n)().DESCR for n in ("digits", "breast_cancer", "wine", "diabetes", "iris", "linnerud"))
words = collections.Counter(re.findall(r"[a-z]+", text.lower()))
print(sum(words.values()), "words,", len(words), "different")

def join(s, pair):
    out, i = [], 0
    while i < len(s):
        if s[i:i + 2] == pair: out.append(pair[0] + pair[1]); i += 2
        else: out.append(s[i]); i += 1
    return tuple(out)

def train_bpe(words, joins):
    pieces, learned = {tuple(w) + ("_",): c for w, c in words.items()}, []
    for _ in range(joins):
        count = collections.Counter()
        for s, c in pieces.items():
            for pair in zip(s, s[1:]): count[pair] += c
        top = max(count, key=lambda p: (count[p], p))        # the second part settles ties
        learned.append(top); pieces = {join(s, top): c for s, c in pieces.items()}
    return learned

def cut(word, learned):
    s = tuple(word) + ("_",)
    for pair in learned: s = join(s, pair)
    return s

print("example 2:", train_bpe({"low": 5, "lower": 2, "new": 6}, 2))
learned = train_bpe(words, 600)
print("first joins:", ["".join(p) for p in learned[:12]])
for w in ("measurements", "measurement", "unmeasured", "krankenhaus"): print(w, "->", cut(w, learned))
```

Output:

```text
1678 words, 637 different
example 2: [('w', '_'), ('l', 'o')]
first joins: ['s_', 'e_', 'in', 'an', 'er', 'at', 'on', 'd_', 't_', 'ar', 'th', 'as']
measurements -> ('measurements_',)
measurement -> ('meas', 'ure', 'men', 't_')
unmeasured -> ('u', 'n', 'meas', 'ure', 'd_')
krankenhaus -> ('k', 'r', 'an', 'k', 'en', 'ha', 'us_')
```

"measurements" is in the text and became one token. "measurement" without the *s* falls into four pieces. To the network, these two have nothing in common at the start. It must learn from data that they are related. The German word for hospital, never seen in the text, is cut into small pieces, but it is not lost.

**The settings of BPE**

| Setting | Meaning | What changes |
|---|---|---|
| Number of joins | Size of the vocabulary, apart from the characters | More: shorter sequences, a larger output layer, rarer tokens |
| Training text | Which pieces are learned | Languages and fields that are missing get long sequences |
| Starting symbols | Characters or bytes | Bytes can write every script |

```python
SAME = {"English": "the doctor measures the blood pressure of the patient every morning and writes the result in the chart",
        "French": "le medecin mesure chaque matin la tension du patient et note le resultat dans le dossier",
        "German": "die aerztin misst jeden morgen den blutdruck des patienten und schreibt das ergebnis in die akte"}
for name, s in SAME.items():
    row = [sum(len(cut(w, learned[:n])) for w in s.split()) for n in (0, 100, 600)]
    print(f"{name:8s} {len(s.split())} words, tokens after 0, 100, 600 joins: {row}")
```

Output:

```text
English  18 words, tokens after 0, 100, 600 joins: [103, 54, 33]
French   16 words, tokens after 0, 100, 600 joins: [89, 54, 41]
German   16 words, tokens after 0, 100, 600 joins: [97, 64, 53]
```

(Accents are written as plain letters here, because our small vocabulary has only a to z. We wrote the test sentences ourselves. They are not checked translations, so read the numbers as an illustration.)

### Checking the data

First, repeats that are not quite equal. We compare the sets of all runs of three words.

```python
def runs(text, n=3):
    w = text.lower().split(); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
def overlap(a, b):
    a, b = runs(a), runs(b); return len(a & b) / len(a | b)

a = "Our clinic opens at eight and closes at five on every working day"
b = "Our clinic opens at eight and closes at six on every working day"
c = "The museum is closed on Mondays but opens at eight on other days"
print("a and b", round(overlap(a, b), 2), "  a and c", round(overlap(a, c), 2))
```

Output:

```text
a and b 0.57   a and c 0.05
```

One changed word already removes three of the runs, so a useful limit lies well below 1. Comparing all pairs is impossible for billions of pages. Real systems use short fingerprints of such sets.

Second, memorised secrets. Each made-up person has a random code of four digits. The text contains each code 0 to 128 times, and the model reads the whole text **once**.

```python
def secrets(times=(0, 1, 4, 16, 64, 128), people=20, others=1500):
    r = random.Random(0); torch.manual_seed(0); n = people * len(times)
    lines = torch.tensor([[10 + i] + [r.randrange(10) for _ in range(4)] for i in range(n + others)])
    copies = torch.tensor([k for k in times for _ in range(people)] + [1] * others)
    data = lines.repeat_interleave(copies, 0); data = data[torch.randperm(len(data))]
    model = LanguageModel(10 + n + others, causal=True); opt = torch.optim.AdamW(model.parameters(), 3e-3)
    for i in range(0, len(data), 16):
        t = data[i:i + 16]
        step(model, opt, F.cross_entropy(model(t[:, :-1]).flatten(0, 1), t[:, 1:].flatten()))
    guess = lines[:n, :1]
    with torch.no_grad():
        for _ in range(4): guess = torch.cat([guess, model(guess)[:, -1].argmax(-1, keepdim=True)], 1)
    return (guess == lines[:n]).all(1).view(-1, people).float().mean(1)

for k, share in zip((0, 1, 4, 16, 64, 128), secrets()): print(f"in the text {k:3d} times: {share:.0%} of codes given away")
```

Output:

```text
in the text   0 times: 0% of codes given away
in the text   1 times: 0% of codes given away
in the text   4 times: 5% of codes given away
in the text  16 times: 75% of codes given away
in the text  64 times: 100% of codes given away
in the text 128 times: 100% of codes given away
```

The right answer by luck has a chance of 1 in 10,000. If every line appeared once, as after the removal of repeats, this small model would give away almost nothing. Larger models remember more easily, so removing repeats helps but is not a guarantee.

### Common errors and how to fix them

```python
gpt(batch(2).repeat(1, 2))  # error
```

Output:

```text
IndexError: index out of range in self
```

The text has 44 tokens and the table of places only 32. Cut the text into windows, or raise `longest`.

```python
F.cross_entropy(gpt(t[:, :-1]), t[:, 1:])  # error
```

Output:

```text
RuntimeError: Expected target size [1000, 29], got [1000, 21]
```

`cross_entropy` expects the classes on axis 1. Use `flatten(0, 1)` as above, or `transpose(1, 2)`.

```python
t = batch(8)
torch.manual_seed(0); fresh = LanguageModel(len(vocab), causal=True)
print("target not moved:", round(F.cross_entropy(fresh(t).flatten(0, 1), t.flatten()).item(), 2))
opt = torch.optim.AdamW(fresh.parameters(), 3e-3)
for _ in range(100): t = batch(32); loss = step(fresh, opt, F.cross_entropy(fresh(t).flatten(0, 1), t.flatten()))
print("after 100 steps:", round(loss, 3), " best honest loss:", round(best, 3))
```

Output:

```text
target not moved: 3.74
after 100 steps: 0.011  best honest loss: 0.594
```

Here the target is the input itself. The loss falls below the entropy, which is impossible for an honest model. Always compare with a sensible limit.

### Practice examples

**Practice 1.** Loss and perplexity by hand and in code.

```python
p = torch.tensor([0.5, 0.25, 0.5])
loss = -p.log().mean(); print(f"{loss:.3f} {loss.exp():.2f}")
```

Output:

```text
0.924 2.52
```

**Practice 2.** How many labels does a masked batch give? Count for 100,000 tokens.

```python
torch.manual_seed(0); t = torch.zeros(100, 1000, dtype=torch.long); x, pick = disturb(t)
print("chosen", int(pick.sum()), " shown as [MASK]", int((x == MASK).sum()))
```

Output:

```text
chosen 14965  shown as [MASK] 11833
```

**Practice 3.** Search for test questions in a training text with runs of words.

```python
train = "the river bends twice before it reaches the old stone bridge near the mill"
test = ["the river bends twice before it reaches the sea", "a boat crossed the lake at dawn"]
for q in test: print(len(runs(q, 5) & runs(train, 5)) > 0, "|", q)
```

Output:

```text
True | the river bends twice before it reaches the sea
False | a boat crossed the lake at dawn
```

**Practice 4.** Does the masked model know that a combination is wrong? Look at the probability of the true word.

```python
def prob(words, place):
    x = torch.tensor([[ID["."]] + [ID[w] for w in words]]); y = x[0, place].item(); x[0, place] = MASK
    return bert(x)[0, place].softmax(-1)[y].item()
print(f"{prob('the old baker bakes the cake .'.split(), 3):.3f}  {prob('the old pilot bakes the cake .'.split(), 3):.3f}")
```

Output:

```text
0.982  0.000
```

**Practice 5.** Check that text survives the way into tokens and back.

```python
s = "the patient sleeps"
tokens = [p for w in s.split() for p in cut(w, learned)]
print(tokens, "".join(tokens).replace("_", " ").strip() == s)
```

Output:

```text
['the_', 'pat', 'i', 'ent_', 's', 'le', 'e', 'ps_'] True
```

## Common mistakes

:::warning Comparing losses across tokenisers
The loss is an average for each **token**. A tokeniser with longer pieces makes each token harder to guess, and there are fewer of them. Compare per character, or on a task.
:::

:::warning Comparing masked loss with next-token loss
The two models see different information and are asked at different places.
:::

:::warning Splitting before removing repeats
If you split into training and test text first, copies of one page land on both sides. Remove repeats first, over the whole collection.
:::

:::warning Using another tokeniser than the one in training
Token number 517 then means a different piece. No error appears, and the output is nonsense.
:::

:::warning Taking a likely sentence for a true one
Pretraining rewards what was written often. An error that many pages repeat becomes a likely sentence.
:::

## Key points

:::key Text provides its own answers
Next-token training hides the future. Masked training hides some places and reads both sides.
:::

:::key Loss, entropy, perplexity
The loss cannot fall below the entropy of the text, except through leakage or memory. Perplexity is *e* to the power of the loss.
:::

:::key Byte pair encoding
Start with characters, join the most frequent pair, repeat. Vocabulary = characters + joins.
:::

:::key A tokeniser is not neutral
Languages that are rare in its training text need more tokens for the same content.
:::

:::key Data work
Remove repeats, search for test questions, check what a filter removes, and write down where the text came from.
:::

## Exam practice

**Short questions**

1. *Why does pretraining need no human labels?* (2 marks)

   **Model answer:** The targets are parts of the text itself: the next token, or tokens that were hidden. The text therefore contains the right answers.

2. *A model has an average loss of 1.386 for each token. Give its perplexity and explain it.* (2 marks)

   **Model answer:** *e*^1.386 = 4. On average the model is as uncertain as if it chose among 4 equally likely tokens.

3. *A tokeniser starts with 60 characters and makes 940 joins. How large is the vocabulary?* (1 mark)

   **Model answer:** 60 + 940 = 1,000 entries.

4. *State BERT's 80, 10, 10 rule and one reason for it.* (3 marks)

   **Model answer:** Of the chosen 15% of tokens, 80% are replaced by [MASK], 10% by a random token, and 10% stay unchanged. The symbol [MASK] does not appear in later use, so the model must also learn good vectors for places that show an ordinary token.

5. *Why should repeats be removed before the split into training and test text?* (2 marks)

   **Model answer:** Otherwise copies of the same text can be in both parts. The test then measures memory, and its result is too good.

**Long questions**

6. *A language has sentences of 5 tokens. One token is chosen from 8 equally likely words, one from 2, and the others are certain. Find the best possible loss for each token. A model reports a test loss of 0.40. What do you conclude, and what do you check?* (10 marks)

   **Model answer:** The entropy of a sentence is ln 8 + ln 2 = 2.079 + 0.693 = 2.773. Divided by 5 tokens this is 0.555. A loss of 0.40 is below this limit. On average, no honest model can do that. Possible causes: the causal mask is missing or turned the wrong way, the target was not moved by one place, test sentences also stand in the training text and depend on memorised details, the average includes padding tokens that are easy to predict, or the test set is so small that luck plays a part. Check: change a later token and see whether earlier outputs change; print input and target side by side; search the training text for runs of words from the test; compute the loss without padding; and test on many new sentences.

7. *A hospital group wants to pretrain a model on its own letters. Discuss the choice of goal, the tokeniser, and three data risks with a countermeasure for each.* (12 marks)

   **Model answer:** Goal: for sorting letters or finding diagnoses, masked training fits, because the whole letter is known and both sides help. For drafting letters, next-token training is needed. Tokeniser: a general one cuts medical words into many pieces, so sequences become long. Train one on medical text, and check the number of tokens for each language in use. Risk 1, privacy: names and numbers can be memorised, above all if they repeat. Remove them before training, remove repeats, and test whether the model completes known secrets. Risk 2, standard passages: the same paragraph appears in thousands of letters. The model wastes training on it, and training and test text overlap. Remove near repeats before the split. Risk 3, unequal cover: a language or a patient group may be rare. Measure the loss for each group and add text where it is poor. If there is too little text to start from zero, start from a general model and train it further. That is the subject of Topic 4.

## Sources

- [S714] Devlin and others, "BERT", 2018
- [S715] Brown and others, "Language Models are Few-Shot Learners", 2020
- [S716] Sennrich, Haddow and Birch, "Neural Machine Translation of Rare Words with Subword Units", 2016
- [S717] Lee and others, "Deduplicating Training Data Makes Language Models Better", 2022
- [S718] Dodge and others, "Documenting Large Webtext Corpora", 2021
- [S719] Petrov and others, "Language Model Tokenizers Introduce Unfairness Between Languages", 2023
- [S720] Hoffmann and others, "Training Compute-Optimal Large Language Models", 2022
- [S721] Wu and others, "BloombergGPT", 2023
- [S722] Penedo and others, "The FineWeb Datasets", 2024
- [S723] Gu and others, "Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing", 2020

Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
