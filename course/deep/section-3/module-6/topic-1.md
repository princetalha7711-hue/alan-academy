# Topic 1: Text as numbers

## What you will learn

By the end of this topic you can:

- cut a text into tokens, build a vocabulary, and handle words you have never seen
- explain an embedding layer as a table look-up, and as a matrix product
- train word vectors from raw text with the skip-gram model
- compare vectors with cosine similarity, and say what "similar" does and does not mean
- spot three traps: unknown words, lost word order and unfair patterns in the text

**What you need first:** one-hot encoding and the dot product (Module 1, Topic 2), softmax and cross-entropy (Modules 1 and 2), and training with PyTorch (Module 3).

## The idea in plain words

A picture is already a table of numbers. A text is not. You must first decide what the pieces are, and then which numbers stand for each piece.

The simplest way is to number the words. But the numbers 17 for "cat" and 18 for "train" would tell the network that these two are neighbours. One-hot vectors remove that false order, but now every word is equally far from every other word. "Cat" is as strange to "dog" as it is to "train".

An **embedding** solves this. Each word gets a short list of numbers, and the numbers are **learned**. Words that are used in the same way end up with similar lists.

**An everyday comparison.** Think of a large market where every trader may choose a place. Traders who serve the same customers move close together. After a while, you can guess what somebody sells from the stalls next to them.

**Where the comparison stops being true.** A market has two directions. Embeddings often have hundreds, and single directions usually have no name. Also, traders know what they sell. The network never learns what a cat *is*. It only learns which words appear near "cat".

## Formal definition

:::definition Token and vocabulary
A **token** is one piece of text that the model treats as a single unit. The **vocabulary** is the fixed list of all tokens the model knows, with one whole number, the **index**, for each.
:::

:::definition Embedding
An **embedding** is a function that gives each index of a vocabulary a vector of *d* learned numbers. The vectors are the rows of the **embedding matrix E** with shape (V, d), where V is the size of the vocabulary.
:::

:::formula Looking up is multiplying
**e = oᵀ E = E[i]**

- **o**: the one-hot vector of the token, with a 1 at place *i*
- **E**: the embedding matrix, shape (V, d)
- E[i]: row *i* of **E**
- **e**: the embedding of the token, with *d* entries
:::

:::definition Cosine similarity
The **cosine similarity** of two vectors is their dot product divided by the product of their lengths. It lies between −1 and 1.
:::

:::formula Cosine similarity
**cos(a, b) = a · b / (‖a‖ ‖b‖)**

- **a**, **b**: two vectors with the same number of entries, neither of them all zeros
- ‖a‖: the length of **a**, the square root of the sum of its squared entries
- 1: same direction; 0: at a right angle; −1: opposite directions
:::

The definitions follow *Dive into Deep Learning*, sections 8.2 [S601] and 18.1 [S602].

## How it works

### Tokens

The way from text to numbers has four steps.

![Four rows of boxes for the sentence "The cat drinks milk." Row 1 holds the raw text. Row 2 holds the tokens the, cat, drinks, milk and the full stop. Row 3 holds their indices 2, 5, 9, 1 and 3, where milk is unknown and gets index 1. Row 4 holds one column of four coloured numbers for each token.](images/topic-1-pipeline.svg)

*What to notice: "milk" is not in the vocabulary, so it becomes index 1, the unknown token. From there on, the network cannot know that the word was "milk".*

Where should you cut? There are three common answers.

| Unit | Vocabulary | Length of the text in tokens | Weak point |
|---|---|---|---|
| Characters | Very small | Very long | Links between far-apart words span many steps |
| Words | Very large, with many rare words | Short | A new word is unknown |
| Pieces of words (**subwords**) | A size you choose | In between | The pieces must be learned first |

For one short novel, the same text gives about **173,000** character tokens from only **27** symbols, or about **33,000** word tokens of about **4,600** kinds [S601]. Google's translation system of 2016, for example, used subwords to deal with rare words [S625]. Module 7, Topic 3 shows how such pieces are found. In this module we use words and characters, because they are easy to read.

Two special tokens are nearly always needed:

- `<unk>` stands for every token that is not in the vocabulary [S601].
- `<pad>` fills short sentences, so that all sentences in a batch have the same length.

**A decision with a price.** If you make all letters small, "Apple" the company and "apple" the fruit become one token. If you drop punctuation, "Stop!" and "stop" become one. Each such step makes the vocabulary smaller and throws information away. There is no choice that is right for every task.

:::warning Build the vocabulary from the training part only
If the vocabulary also holds words from the test part, you will never see how your model deals with unknown words. This is a form of data leakage (Module 4, Topic 1).
:::

### Embeddings

A one-hot vector for a vocabulary of 50,000 tokens has 50,000 entries, and 49,999 of them are 0. Multiplying it by **E** only picks one row. So a program does not multiply. It reads the row directly, which costs the same however large the vocabulary is.

**The size.** With V = 50,000 and d = 300, the matrix has 50,000 × 300 = **15,000,000** numbers. In one small recurrent language model with 222,915 parameters, the embedding and the output layer together hold about **89%** of them [S610].

**How it learns.** The row is an ordinary parameter, so backpropagation gives it a gradient. Only rows whose tokens appear in the batch get one. A word that appears three times in the training text gets very few updates, and its vector stays close to its random start. Rare words therefore have poor vectors.

**Where the vectors come from.** You have two choices:

- **Learn them with the task.** The vectors serve exactly your goal, but they need much labelled data.
- **Learn them first from raw text, then reuse them.** This is transfer learning (Module 5, Topic 4). Raw text needs no labels.

### Similar words, similar vectors

How can raw text teach anything? Look at this gap: "the ▢ sleeps in the barn". Cat, dog or horse could fill it. Train could not. Words that fill the same gaps are used alike. **Skip-gram** turns this thought into a training goal: from one word, the **centre**, predict each word nearby, the **context** [S602].

![The sentence "a hungry cat runs to the farmer". The word cat is marked as the centre. A bracket with window 2 covers a, hungry, runs and to. Arrows go from cat to these four words, and they are listed as four training pairs. The words the and farmer lie outside the window.](images/topic-1-window.svg)

*What to notice: one position gives four training examples, and nobody had to label anything.*

:::formula The skip-gram model
**P(o | c) = exp(uₒ · v_c) / Σᵢ exp(uᵢ · v_c)**

**loss = − average of ln P(o | c) over all pairs (c, o)**

- c: the centre word; o: a context word inside the window
- **v_c**: the vector of the word as a centre, row *c* of **E**
- **uₒ**: the vector of the word as a context, from a second matrix
- *i*: runs over the whole vocabulary
:::

You know this formula: it is softmax with cross-entropy, and the scores are dot products. The gradient is worth reading:

:::formula Gradient for the centre vector
**∂ ln P(o | c) / ∂v_c = uₒ − Σᵢ P(i | c) uᵢ**

- uₒ: the context that was really seen
- Σᵢ P(i | c) uᵢ: the average context vector the model **expected**
:::

So **v_c** moves towards what it saw and away from what it expected [S602]. If "cat" and "dog" see the same contexts, both are pulled in the same directions, and they end up close together. That is where the similarity comes from.

**The cost.** The sum in the softmax runs over the whole vocabulary for every single pair. With a large vocabulary this is slow. **Negative sampling** avoids it: the model only has to tell the true context word from a few random ones [S604]. The first word2vec paper reports learning good vectors from **1.6 billion** words in less than a day [S603]. The reverse design, **CBOW**, predicts the centre from the average of its context vectors [S602].

**The window is a real choice.** A narrow window sees the direct neighbours, so it learns which words can stand in the same place. A wide window sees more of the subject of the sentence. You will compare them in the code.

![A scatter plot of word vectors in two dimensions after training on made-up sentences. The four animals lie together, the four foods lie together and the four vehicles lie together, in three clearly separate areas.](images/topic-1-map.svg)

*What to notice: nobody told the network which words are animals. The three groups come only from the neighbours of each word. The 16 entries of each vector are flattened to the two directions with the largest spread, which hold 81% of it. So distances are not exact.*

**What "similar" really means.** The vectors say "used in the same places". This is not the same as "means the same". *Hot* and *cold* fit the same gaps, so their vectors become similar, although they are opposites. Practice 3 shows it.

**One word, one vector.** "Bank" gets a single vector, whether the text is about money or about a river. The vector is a mixture of both uses. Recurrent networks (Topic 2) and self-attention (Module 7) compute a new vector for each place in a sentence, which solves this.

## Examples

:::example 1. Simple: from text to indices
Vocabulary: `<pad>` 0, `<unk>` 1, the 2, cat 3, sleeps 4. The sentence "The dog sleeps" becomes "the", "dog", "sleeps", and then 2, 1, 4. In a batch of sentences with 5 tokens it becomes 2, 1, 4, 0, 0.
:::

:::example 2. In between: cosine by hand
**a** = (3, 4), **b** = (4, 3), **c** = (−4, 3). All have the length 5. cos(a, b) = (12 + 12) / 25 = **0.96**. cos(a, c) = (−12 + 12) / 25 = **0**. Now double **a** to (6, 8). The dot product with **b** doubles from 24 to 48, but the cosine is still 48 / (10 × 5) = 0.96. Cosine looks only at the direction.
:::

:::example 3. In between: one skip-gram step by hand
The centre "cat" has **v** = (1, 1). The context vectors are milk (2, 0), road (0, 1), the (0, 0). The scores are 2, 1, 0. The softmax gives **0.665**, **0.245** and **0.090**. The word seen was "milk", so the loss is −ln 0.665 = **0.408**. The expected context is 0.665 × (2, 0) + 0.245 × (0, 1) = (1.330, 0.245). The gradient of ln P is (2, 0) − (1.330, 0.245) = (**0.670**, **−0.245**). So "cat" moves towards milk and away from road.
:::

:::example 4. Realistic: how large should the vocabulary be?
A support team has 200,000 messages with 80,000 different words. Suppose the 10,000 most frequent words cover 97% of all the text. With d = 100, the full table has 8,000,000 numbers, and the small one 1,000,000. The small one loses 3% of the words to `<unk>`. If those 3% are product names and error codes, they may be the most useful words of all. Look at the lost words before you decide.
:::

## Real-world use

:::realworld Medicine: vectors for diagnosis codes
Hospitals store a visit as a set of codes for illnesses, medicines and treatments. Med2Vec learns a vector for each code and each visit from more than **3 million** visits. It uses the codes that appear together in one visit and the order of the visits. Medical experts confirmed that its vectors could be interpreted [S607].
:::

:::realworld Business: products as words
Item2vec treats the items that belong together, such as those in one basket, like the words of a sentence, and trains skip-gram with negative sampling on them. It finds related items even when nothing is known about the user [S606].
:::

:::realworld Research: a hundred years of stereotypes
Researchers trained embeddings on **100 years** of text. Changes in the vectors for women and ethnic minorities followed changes in the jobs and population recorded by the US census [S608]. The same effect is a danger in products: vectors trained on news articles contained gender stereotypes, and a system that uses such vectors can make them stronger [S605].
:::

## Code

The code ran with PyTorch 2.16 on a CPU. All texts are made up for this lesson.

### From text to indices

```python
import re, random
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F

def tokenise(text):
    return re.findall(r"[a-z']+|[.,!?]", text.lower())

text = "The cat sleeps. The dog runs, and the cat drinks milk!"
words = tokenise(text)
print(words)
print("words:", len(words), "kinds:", len(set(words)))
print("characters:", len(text), "kinds:", len(set(text.lower())))
```

Output:

```text
['the', 'cat', 'sleeps', '.', 'the', 'dog', 'runs', ',', 'and', 'the', 'cat', 'drinks', 'milk', '!']
words: 14 kinds: 11
characters: 54 kinds: 21
```

The pattern keeps a run of letters as one token, and each punctuation mark as its own. Now the vocabulary:

```python
class Vocab:
    def __init__(self, sentences, min_count=1):
        count = Counter(w for s in sentences for w in s)
        self.words = ["<pad>", "<unk>"] + [w for w, n in count.most_common() if n >= min_count]
        self.index = {w: i for i, w in enumerate(self.words)}
    def __len__(self):
        return len(self.words)
    def encode(self, sentence, length=None):
        ids = [self.index.get(w, 1) for w in sentence]
        return ids if length is None else (ids + [0] * length)[:length]
    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)

vocab = Vocab([words])
ids = vocab.encode(tokenise("The horse drinks milk"), length=6)
print(ids)
print(vocab.decode(ids))
```

Output:

```text
[2, 1, 10, 11, 0, 0]
the <unk> drinks milk <pad> <pad>
```

- Frequent words get small indices. Places 0 and 1 are reserved.
- `.get(w, 1)` returns 1 if the word is missing. The horse is gone for good.

### The effect of the smallest allowed count

`min_count` is the setting that decides the size of the vocabulary. We need more text, so we generate made-up sentences about animals, food and vehicles.

```python
groups = {"animal": "cat dog horse rabbit".split(), "food": "bread cheese apple soup".split(),
          "vehicle": "car bus train lorry".split()}
frames = {"animal": ["the {} sleeps in the barn", "a hungry {} runs to the farmer",
                     "the {} drinks water and sleeps", "the farmer feeds the {}"],
          "food": ["we eat {} for lunch", "she cooks {} in the kitchen",
                   "fresh {} tastes good at lunch", "he buys {} and eats in the kitchen"],
          "vehicle": ["the {} stops at the station", "the driver parks the {} near the road",
                      "the {} needs fuel on the road", "a fast {} leaves the station"]}

random.seed(0)
sentences = []
for _ in range(1500):
    g = random.choice(list(groups))
    sentences.append(random.choice(frames[g]).format(random.choice(groups[g])).split())

total = sum(len(s) for s in sentences)
for m in (1, 150, 300):
    v = Vocab(sentences, min_count=m)
    lost = sum(w not in v.index for s in sentences for w in s)
    print(f"min_count {m:3d}: vocabulary {len(v):2d}, unknown {lost / total:.1%}")
```

Output:

```text
min_count   1: vocabulary 52, unknown 0.0%
min_count 150: vocabulary 13, unknown 51.4%
min_count 300: vocabulary  4, unknown 75.4%
```

A higher limit makes the table smaller, and more of the text turns into `<unk>`. Our tiny language has no rare words, so the loss is very large here. In real text, a large part of the vocabulary appears only once or twice [S601], so even a limit of 2 or 3 can shrink the table a lot.

### An embedding layer is a table

```python
torch.manual_seed(0)
emb = nn.Embedding(5, 3)
i = torch.tensor([4, 1, 4])
one_hot = F.one_hot(i, 5).float()
print(emb(i))
print("same as one-hot times matrix:", torch.equal(emb(i), one_hot @ emb.weight))

emb(i).sum().backward()
print(emb.weight.grad)
```

Output:

```text
tensor([[-0.8567,  1.1006, -1.0712],
        [ 0.5684, -1.0845, -1.3986],
        [-0.8567,  1.1006, -1.0712]], grad_fn=<EmbeddingBackward0>)
same as one-hot times matrix: True
tensor([[0., 0., 0.],
        [1., 1., 1.],
        [0., 0., 0.],
        [0., 0., 0.],
        [2., 2., 2.]])
```

Rows 0, 2 and 3 were not used, and their gradient is zero. Row 4 was used twice, so its gradient is the sum of two contributions.

**The settings of `nn.Embedding`** [S609]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `num_embeddings` | Size of the vocabulary V | must be given | An index of V or more gives an error |
| `embedding_dim` | Entries per vector d | must be given | Larger: can hold more, needs more data and memory |
| `padding_idx` | Index of the padding token | `None` | Its row starts at zero and gets no gradient |
| `max_norm` | Largest allowed length of a row | `None` | Longer rows are cut to this length when they are used |
| `scale_grad_by_freq` | Divide gradients by how often a token is in the batch | `False` | Frequent words take smaller steps |
| `sparse` | Store only the used rows of the gradient | `False` | Saves work for a huge V, but only a few optimisers support it |

The starting values come from a normal distribution with mean 0 and variance 1 [S609].

```python
torch.manual_seed(0)
batch = torch.tensor([[2, 3, 0, 0]])
for kw in ({}, {"padding_idx": 0}, {"max_norm": 1.0}):
    e = nn.Embedding(5, 3, **kw)
    out = e(batch)
    out.pow(2).sum().backward()
    print(kw, "lengths:", out[0].norm(dim=1).detach().numpy().round(2),
          "| gradient of row 0:", round(e.weight.grad[0].norm().item(), 2))
```

Output:

```text
{} lengths: [1.18 0.74 2.68 2.68] | gradient of row 0: 10.74
{'padding_idx': 0} lengths: [1.9  1.82 0.   0.  ] | gradient of row 0: 0.0
{'max_norm': 1.0} lengths: [1.   0.96 1.   1.  ] | gradient of row 0: 4.0
```

Without `padding_idx`, the padding token is trained like a word, although it means nothing.

### Train skip-gram from raw text

```python
vocab = Vocab(sentences)

def make_pairs(window):
    out = []
    for s in sentences:
        ids = vocab.encode(s)
        for i, c in enumerate(ids):
            out += [(c, o) for j, o in enumerate(ids[max(0, i - window):i + window + 1], max(0, i - window)) if j != i]
    return torch.tensor(out)

def skipgram(pairs, d=16, epochs=6, lr=0.01):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Embedding(len(vocab), d), nn.Linear(d, len(vocab), bias=False))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for epoch in range(epochs):
        total = 0
        for b in torch.randperm(len(pairs)).split(256):
            loss = F.cross_entropy(net(pairs[b, 0]), pairs[b, 1])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
    return net, total / len(pairs)

pairs = make_pairs(2)
net, loss = skipgram(pairs)
print("vocabulary", len(vocab), "pairs", len(pairs))
print(f"loss {loss:.2f}, guessing would give {torch.log(torch.tensor(float(len(vocab)))):.2f}")
```

Output:

```text
vocabulary 52 pairs 28884
loss 2.10, guessing would give 3.95
```

- The embedding holds the centre vectors **v**. The weights of the linear layer are the context vectors **u**.
- The loss cannot reach 0. After "the" many words can follow, and no model can know which.

### Find the nearest words

```python
def nearest(net, word, k=4):
    E = F.normalize(net[0].weight.detach(), dim=1)
    s = E @ E[vocab.index[word]]
    top = s.topk(k + 1).indices[1:].tolist()
    return ", ".join(f"{vocab.words[i]} {s[i]:.2f}" for i in top)

for w in ("cat", "bread", "bus"):
    print(f"{w:6s}", nearest(net, w))
```

Output:

```text
cat    rabbit 0.78, dog 0.77, horse 0.72, farmer 0.50
bread  apple 0.70, cheese 0.70, soup 0.55, farmer 0.45
bus    car 0.92, lorry 0.79, train 0.77, station 0.55
```

`F.normalize` gives every row the length 1. After that, the dot product **is** the cosine. The first three neighbours of each word come from its own group. The fourth is a word from the same kind of sentence, or simply a weak match.

Now change the window:

```python
def group_gap(net):
    E = F.normalize(net[0].weight.detach(), dim=1)
    names = [(w, g) for g in groups for w in groups[g]]
    same, other = [], []
    for a, ga in names:
        for b, gb in names:
            if a != b:
                (same if ga == gb else other).append((E[vocab.index[a]] @ E[vocab.index[b]]).item())
    return sum(same) / len(same), sum(other) / len(other)

for m in (1, 2, 4):
    n, _ = skipgram(make_pairs(m))
    s, o = group_gap(n)
    print(f"window {m}: same group {s:.2f}, other groups {o:.2f}")
```

Output:

```text
window 1: same group 0.63, other groups -0.03
window 2: same group 0.77, other groups -0.01
window 4: same group 0.82, other groups 0.02
```

In this tiny language, wider windows help, because the words that reveal the group often stand several places away. In real text a very wide window also collects words that have little to do with the centre. Treat the window as a setting to tune.

### Classify a text by the average of its vectors

The simplest text classifier looks up all vectors, takes their average, and feeds it to a linear layer. The texts are made-up restaurant reviews.

```python
good, bad = ["good", "great", "tasty", "friendly"], ["bad", "awful", "cold", "slow"]
random.seed(1)
def review():
    y = random.randint(0, 1)
    a = random.choice(good if y else bad)
    return random.choice(["the food was {}", "a {} place", "we had {} service", "it was {} again"]).format(a), y

data = [review() for _ in range(400)]
rv = Vocab([t.split() for t, _ in data])

class Average(nn.Module):
    def __init__(self, v, d=8):
        super().__init__()
        self.emb = nn.Embedding(v, d, padding_idx=0)
        self.out = nn.Linear(d, 2)
    def forward(self, x):
        mask = (x != 0).unsqueeze(-1)
        return self.out((self.emb(x) * mask).sum(1) / mask.sum(1).clamp(min=1))

encode = lambda texts: torch.tensor([rv.encode(t.split(), 8) for t in texts])
X, y = encode([t for t, _ in data]), torch.tensor([y for _, y in data])
torch.manual_seed(0)
model = Average(len(rv))
opt = torch.optim.Adam(model.parameters(), lr=0.02)
for _ in range(100):
    loss = F.cross_entropy(model(X), y)
    opt.zero_grad(); loss.backward(); opt.step()
print("training accuracy:", (model(X).argmax(1) == y).float().mean().item())

pair = encode(["good food was bad again", "bad food was good again"])
print("two opposite reviews:", model(pair).softmax(1)[:, 1].detach().numpy().round(4))
```

Output:

```text
training accuracy: 1.0
two opposite reviews: [0.3814 0.3814]
```

- `mask` removes the padding, so that short texts are not pulled towards zero.
- The two last reviews hold the same words in another order. Their average is the same, so the answer **must** be the same. More data or more layers after the average cannot help, because the order is already lost.

This is the reason for the next topic: we need a network that reads in order.

### Common errors and how to fix them

```python
nn.Embedding(10, 4)(torch.tensor([3, 10]))  # error
```

Output:

```text
IndexError: index out of range in self
```

With V = 10, the largest index is 9. This often means that the vocabulary was built again after the layer was made, or that the special tokens were not counted.

```python
nn.Embedding(10, 4)(torch.tensor([3.0, 1.0]))  # error
```

Output:

```text
RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got torch.FloatTensor instead (while checking arguments for embedding)
```

Indices must be whole numbers. Use `torch.tensor([3, 1])`, or `.long()` on an existing tensor.

```python
texts = ["we eat bread".split(), "the cat sleeps in the barn".split()]
torch.tensor([vocab.encode(s) for s in texts])  # error
```

Output:

```text
ValueError: expected sequence of length 3 at dim 1 (got 6)
```

The sentences have different lengths. Give `encode` a `length`, so that it pads the short ones and cuts the long ones.

### Practice examples

**Practice 1.** Check the worked example of a skip-gram step with autograd.

```python
v = torch.tensor([1., 1.], requires_grad=True)
U = torch.tensor([[2., 0.], [0., 1.], [0., 0.]])
logp = F.log_softmax(U @ v, dim=0)
logp[0].backward()
print("P:", logp.exp().detach().numpy().round(3), "loss:", round(-logp[0].item(), 3))
print("gradient:", v.grad.numpy().round(3))
```

Output:

```text
P: [0.665 0.245 0.09 ] loss: 0.408
gradient: [ 0.67  -0.245]
```

**Practice 2.** Tokens and memory: how large is the table for three choices, with 4 bytes for each number?

```python
for name, V, d in [("characters", 100, 32), ("subwords", 30_000, 300), ("words", 400_000, 300)]:
    print(f"{name:10s} {V * d:>11,} numbers, {V * d * 4 / 1e6:,.2f} MB")
```

Output:

```text
characters       3,200 numbers, 0.01 MB
subwords     9,000,000 numbers, 36.00 MB
words      120,000,000 numbers, 480.00 MB
```

**Practice 3.** Do opposites get similar vectors? We train on made-up sentences in which *hot* and *cold* fill the same gaps.

```python
random.seed(2)
keep = sentences, vocab
sentences = [random.choice(["the soup is {} today", "a {} drink please", "this room feels {} now"]).format(
    random.choice(["hot", "cold"])).split() for _ in range(600)] + sentences[:600]
vocab = Vocab(sentences)
net3, _ = skipgram(make_pairs(2))
print("hot :", nearest(net3, "hot", 3))
sentences, vocab = keep
```

Output:

```text
hot : cold 0.65, is 0.47, now 0.40
```

The nearest word to *hot* is *cold*. A system that searches by similar vectors can therefore return the opposite of what was asked.

**Practice 4.** Unfair text gives unfair vectors. In this made-up text, *nurse* mostly appears with *she* and *pilot* mostly with *he*.

```python
random.seed(3)
def job_text(p):
    out = []
    for _ in range(1500):
        job = random.choice(["nurse", "pilot"])
        usual = random.random() < p
        who = ("she" if usual else "he") if job == "nurse" else ("he" if usual else "she")
        out.append(f"{who} works as a {job}".split())
    return out

for p in (0.5, 0.9):
    sentences = job_text(p); vocab = Vocab(sentences)
    n, _ = skipgram(make_pairs(4))
    v, u = n[0].weight.detach(), n[1].weight.detach()
    for job in ("nurse", "pilot"):
        s = u[[vocab.index["she"], vocab.index["he"]]] @ v[vocab.index[job]]
        print(f"text bias {p}: {job}  she {s.softmax(0)[0]:.2f}  he {s.softmax(0)[1]:.2f}")
sentences, vocab = keep
```

Output:

```text
text bias 0.5: nurse  she 0.62  he 0.38
text bias 0.5: pilot  she 0.53  he 0.47
text bias 0.9: nurse  she 0.91  he 0.09
text bias 0.9: pilot  she 0.10  he 0.90
```

The model roughly copies the balance of its text, fair or not. It is not exact: in the fair text, *she* stands in 53% of the sentences about a nurse, and the model says 62%. Small trainings are noisy, so do not read a small gap as unfairness. No line of the code mentions gender as a goal. So look at the text and measure the vectors before you use them for decisions about people.

## Common mistakes

:::warning Feeding the index as a number
An index is a name, not an amount. Token 40 is not twice token 20. Always send indices through an embedding or a one-hot vector.
:::

:::warning Comparing vectors from two different trainings
Each training starts at random, so the same word gets different vectors each time. Only compare vectors from the same table.
:::

:::warning Reading similar as same meaning
Opposites are used in the same places and get similar vectors. Test similarity on examples from your own task.
:::

:::warning Mixing vocabularies
Save the vocabulary together with the weights. With another order of words, every index points to the wrong row, and no error appears.
:::

:::warning Averaging the padding too
If padding rows are counted in the average, short texts get a different scale from long ones. Use a mask.
:::

## Key points

:::key From text to vectors
Text → tokens → indices → rows of the embedding matrix. Unknown tokens become `<unk>`, and short texts are filled with `<pad>`.
:::

:::key An embedding is a look-up
It equals a one-hot vector times a matrix with shape (V, d). Only the rows that are used get a gradient.
:::

:::key Skip-gram
Predict the context from the centre word. Words with the same contexts receive the same pulls, so their vectors become similar.
:::

:::key Cosine similarity
It compares directions and ignores length. It measures "used alike", not "means the same".
:::

:::key What is lost
An average of vectors knows which words are present, but not their order. One table row per word also cannot separate two meanings of a word.
:::

## Exam practice

**Short questions**

1. *Explain why looking up a row equals multiplying by a one-hot vector, and why programs do the look-up.* (3 marks)

   **Model answer:** The one-hot vector is 1 at place *i* and 0 elsewhere. In the product, all rows are multiplied by 0 except row *i*, so the result is row *i*. The look-up gives the same answer without V × d multiplications.

2. *Find the cosine similarity of (1, 2, 2) and (2, 0, 0).* (2 marks)

   **Model answer:** The dot product is 2. The lengths are √9 = 3 and 2. The cosine is 2 / 6 = 0.33.

3. *Name one advantage and one weakness of character tokens compared with word tokens.* (2 marks)

   **Model answer:** Advantage: the vocabulary is very small and nearly no text is unknown. Weakness: the sequences are much longer, so links between distant words span many steps.

4. *How many training pairs does skip-gram get from the sentence "we eat bread for lunch" with window 1?* (2 marks)

   **Model answer:** The three inner words have 2 neighbours each, and the two outer words 1 each. That gives 3 × 2 + 2 × 1 = 8 pairs.

**Long questions**

5. *Write down the skip-gram probability and the gradient for the centre vector. Use the gradient to explain why "cat" and "dog" get similar vectors, and why "hot" and "cold" do as well.* (10 marks)

   **Model answer:** P(o | c) = exp(uₒ · v_c) / Σᵢ exp(uᵢ · v_c). The gradient of ln P(o | c) for v_c is uₒ − Σᵢ P(i | c) uᵢ: the context that was seen minus the context that was expected. Gradient steps therefore move v_c until the expected contexts agree with the contexts really seen. If "cat" and "dog" appear with the same context words equally often, their targets are the same, so they are pulled in the same directions and end in similar places. Nothing in the formula knows meaning. "Hot" and "cold" also stand in the same places, such as "the soup is …", so they get similar pulls and similar vectors although they are opposites. The vectors describe use, not meaning.

6. *A clinic wants to sort patient messages into "urgent" and "not urgent". It plans to average word vectors that were trained on news articles. Discuss four problems and give a remedy for each.* (12 marks)

   **Model answer:** First, unknown words: names of medicines and spelling mistakes are rare in news and become `<unk>`. Remedy: use subwords, or train the vectors further on clinic messages, and count the unknown rate. Second, lost order: "pain gone, no fever" and "fever, no pain gone" have the same average. Remedy: use a model that reads in order, such as a recurrent network. Third, similarity is use, not meaning: "better" and "worse" can have similar vectors. Remedy: train the vectors further with the labels, and test pairs of opposites. Fourth, unfair patterns in the news can enter the vectors, so messages by some groups may be judged differently. Remedy: compare the error rates between groups. In addition, a missed urgent message costs more than a false alarm, so recall for "urgent" should be measured, and a person should check the results.

## Sources

- [S601] *Dive into Deep Learning*, section 8.2, from text to tokens
- [S602] *Dive into Deep Learning*, section 18.1, word2vec
- [S603] Mikolov and others, word representations in vector space, 2013
- [S604] Mikolov and others, words and phrases, 2013
- [S605] Bolukbasi and others, gender stereotypes in word embeddings, 2016
- [S606] Barkan and Koenigstein, item2vec, 2016
- [S607] Choi and others, Med2Vec, 2016
- [S608] Garg and others, 100 years of stereotypes, 2017
- [S609] PyTorch 2.16, documentation text of `torch.nn.Embedding`
- [S610] *Dive into Deep Learning*, section 8.4, recurrent neural networks
- [S625] Wu and others, Google's translation system, 2016

Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
