# Topic 6: Transformers beyond text

## What you will learn

By the end of this topic you can:

- turn a picture into a sequence of tokens, and say how patch size changes detail and cost
- build and train a small vision transformer from scratch
- turn sound into a spectrogram and then into tokens, and measure a transcript with the word error rate
- explain what a convolution knows before training, and what a transformer must learn from data
- read a claim such as "transformers beat convolution" critically, and plan a fair comparison

**What you need first:** the transformer block and positions (Topics 1 and 2 of this module), pretraining (Topic 3), convolution and its shift property (Module 5, Topic 1), and transfer learning (Module 5, Topic 4).

## The idea in plain words

Nothing in a transformer block knows that its input is text. It takes a set of vectors, lets them exchange information, and gives back a set of vectors of the same size. So the real question for a new kind of data is: **what are the tokens, and what tells the model where each one belongs?**

For a picture, the answer is surprisingly crude. Cut it into small squares, turn every square into one vector, add a position vector, and use the same blocks as for text. For sound, cut time into short slices.

**An everyday comparison.** Think of a jigsaw puzzle whose pieces are all square. On the back of each piece stands a number. A group of people each takes a piece, and all may talk to all others at once. After a few rounds they agree on what the picture shows.

**Where the comparison stops being true.** A person knows that piece 1 lies next to piece 2, and above piece 5 if there are four in a row. At the start the model does not know this. To it, the numbers are only labels, and it must learn from many pictures which labels are neighbours.

## Formal definition

:::definition Patch embedding
A picture is cut into squares of *P* × *P* pixels, called **patches**. Each patch is written as one long vector and multiplied by a learned matrix **E**. The result, one vector for each patch, is the **patch embedding**.
:::

:::definition Vision transformer (ViT)
A **vision transformer** is a transformer encoder that reads patch embeddings, usually with one extra learned **class token** in front. A final layer turns the output at the class token into scores for the classes.
:::

:::formula From picture to tokens
**N = H · W / P²** and **z₀ = [x_class ; x¹E ; x²E ; … ; xᴺE] + E_pos**

- *H*, *W*: rows and columns of the picture; *P*: patch size
- *N*: number of patches; the sequence has *N* + 1 tokens
- xⁱ: patch *i* as a row vector with *P*² · *C* numbers; *C*: channels
- **E**: learned matrix, shape (*P*²*C*, *D*); *D*: width of the model
- **E_pos**: one learned position vector for each token
:::

:::definition Spectrogram
A **spectrogram** is a table that shows which pitches are strong at which time. Each column belongs to a short window of the sound, and each row to a band of frequencies.
:::

:::definition Inductive bias
An **inductive bias** is an assumption about the solution that is built into a model before it sees any data.
:::

The first three definitions follow the paper that introduced the vision transformer [S768].

## How it works

### Vision transformers

![A handwritten five with 8 by 8 pixels is cut by an orange grid into 16 patches of 2 by 2 pixels, numbered row by row. Beside it the 16 patches stand in a row as a sequence, with an extra class token at place 0.](images/topic-6-patches.svg)

*What to notice: in the sequence, patches 2 and 6 are four places apart, although they touch in the picture. Only the position vectors can tell the model.*

After the cutting, everything is known from Topic 2: pre-norm blocks with attention and a feed-forward part, without any causal mask, because all patches are visible from the start.

**Why not use single pixels as tokens?** A picture with 224 × 224 pixels has 50,176 pixels. Attention compares all pairs: about 2.5 billion for each head and layer. With patches of 16 × 16 there are 196 patches, and about 38,000 pairs.

**Patch size is a trade-off.** Halving *P* gives 4 times as many tokens and about **16 times** as many pairs. Small patches keep fine detail, and large ones are cheap but mix everything inside the square in a single step.

| Model | Blocks | Width | Heads | Weights |
|---|---|---|---|---|
| ViT-Base | 12 | 768 | 12 | 86 million |
| ViT-Large | 24 | 1,024 | 16 | 307 million |
| ViT-Huge | 32 | 1,280 | 16 | 632 million |

The table is from [S768]. "ViT-B/16" means the Base model with patches of 16 × 16 pixels.

**Positions.** The paper's position vectors are learned, one for each place, with no hint that the picture has two dimensions. Position vectors built from row and column gave no clear gain. With no positions at all, accuracy in one test fell from 64% to 61% [S768]. So a bag of patches already says much, but not everything.

**A larger picture at test time.** With the same patch size it gives more tokens than there are position vectors. The usual remedy is to stretch the grid of position vectors by interpolation, like a small picture [S768].

**What is different inside?** A study of trained networks found that vision transformers gather information from the whole picture already in early layers. Their layers are more alike than those of convolutional networks, and the residual connections carry features strongly from low to high layers [S769].

### Speech

Sound arrives as a long row of numbers, often 16,000 for each second. One number means nothing by itself, and a sequence of 480,000 tokens for half a minute would be far too long. So most systems first make a spectrogram.

![Top: a made-up sound of half a second with 2,000 numbers. Two louder parts can be seen, but not their pitch. Bottom: its spectrogram with 51 columns and 51 rows. A dark bar near 550 hertz early on and a second dark bar near 1,150 hertz later show a low tone followed by a high one.](images/topic-6-sound.svg)

*What to notice: "low, then high" is hard to see in the wave and obvious in the spectrogram.*

**Whisper**, a well-known speech model of 2022, shows the whole route [S770]:

| Step | Numbers | Size for 30 seconds |
|---|---|---|
| Sound | 16,000 numbers each second | 480,000 |
| Spectrogram | windows of 25 ms, one every 10 ms, 80 rows | 3,000 columns × 80 |
| Two small convolutions, the second with stride 2 | neighbouring columns are joined | 1,500 tokens |
| Encoder | sine positions, attention over all tokens | 1,500 vectors |
| Decoder | writes text, looks back at the encoder | text tokens |

The last column follows from the settings by simple division. The rows of the spectrogram use the **mel scale**, which spaces pitches roughly as people hear them: finely for low tones, coarsely for high ones.

It was trained on **680,000 hours** of sound with matching text from the internet, and not on carefully prepared recordings [S770]. A different route is to pretrain without any text: wav2vec 2.0 hides parts of the sound and learns to recognise what belongs there. After 53,000 hours without labels, **ten minutes** of labelled speech were enough for a word error rate of 4.8% on clean recordings [S774].

:::formula Word error rate (WER)
**WER = (S + D + I) / N**

- S: words replaced by other words; D: words left out; I: words added
- N: number of words in the correct text
- S + D + I is the smallest number of such changes that turns one text into the other
- WER can be above 100% if many words are added
:::

**What WER hides.** "Take 15 mg" for "take 50 mg" is one wrong word in three, just like a harmless slip. Numbers, names and "not" matter more than others. Also, "do not" and "don't" would count as errors, so texts are first brought to one form. Two systems can be compared only with the same rules for this step.

**The false statements of Topic 5 return here.** The decoder is a language model. In silence or noise it may write fluent sentences that nobody said. Its authors report this themselves, together with repeated loops [S770].

### Comparing with convolution

What does each design know before it sees a single picture?

| | Convolution | Vision transformer |
|---|---|---|
| Where a unit looks first | at its neighbours | at all patches |
| Same weights at every place | yes | yes, for patch matrix, attention and feed-forward part |
| A shifted input | gives a shifted map (stride 1) | no such promise: position vectors are fixed to places |
| Global view | after many layers or pooling | from the first layer |
| Cost with *N* places | grows with *N* | attention grows with *N*² |

So convolution has a strong **inductive bias**: neighbours belong together, and patterns may appear anywhere. For photos this is usually true, and a true assumption saves data. A vision transformer has little of it, and must learn from examples what the convolution gets for free.

![Left: right answers on new digits against the number of training pictures, mean of three runs. The convolutional network has 87 percent with 60 pictures, 89 with 150, 96 with 400 and 97 with 1,200. The vision transformer has 48, 69, 85 and 92. Right: with 1,200 pictures, putting the patches in a fixed wrong order lowers the convolutional network from 97.0 to 95.0 and the transformer from 91.6 to 90.1.](images/topic-6-data.svg)

*What to notice: left, the gap shrinks as data grows, but does not close here. Right, both change little on these tiny pictures. For the transformer theory predicts no loss at all.*

**Why no loss?** The wrong order is the same for every picture. A model with learned positions sees only that the position vectors have exchanged their names. They all start from the same random distribution, so on average training goes exactly the same way. The remaining difference on the right is chance. This is a clean way to see that the design itself knows nothing about neighbours.

**The same picture on a large scale.** With pretraining on ImageNet (about 1.3 million pictures), the larger model was *worse*. With 300 million pictures, it was better [S768]:

| Pretraining pictures | ViT-Base/16 | ViT-Large/16 |
|---|---|---|
| ImageNet, 1.3 million | 77.9% | 76.5% |
| JFT, 300 million (not public) | 84.2% | 87.1% |

(Right answers on ImageNet after fine-tuning.) The authors' conclusion was that training on a very large scale beats a built-in bias [S768].

**Is that the end of convolution?** No. The history since then is a warning against quick verdicts:

- A plain convolutional network, modernised step by step with ideas from transformers, reached 87.8% on ImageNet in 2022 and was level with the leading transformers of the time [S773].
- Popular vision transformers took ideas *back* from convolution, such as looking inside local windows and shrinking the map step by step [S773].
- In 2023, convolutional networks trained with the same huge computing budgets matched vision transformers, with a best result of 90.4% [S772].

So much of the early difference came from **data, training recipe and computing budget**, not from the block alone. That does not make them equal in every way. A transformer can, for example, join pictures, sound and text in one sequence.

:::key How to choose today
Few pictures and no pretrained model: start with a convolutional network. A good pretrained model for a similar task: use it, whichever design it has. Several kinds of input together: a transformer is the natural choice. In all cases, measure on your own data.
:::

**Open problems.** The attention cost still limits large pictures, long videos and long recordings. Nobody can yet predict from the data alone which built-in assumption will help. And many leading results rest on private data sets, so others cannot check them.

## Examples

:::example 1. Simple: count the tokens
A colour picture has 224 × 224 pixels, and P = 16. N = 224 × 224 / 256 = **196** patches, 197 tokens with the class token. Each patch holds 16 × 16 × 3 = 768 numbers.
:::

:::example 2. In between: the cost of a sharper picture
The side grows from 224 to 448 at the same P. The number of patches goes from 196 to 784, 4 times more. The pairs grow from 196² = 38,416 to 784² = 614,656, **16 times** more. The weights stay the same, except for more position vectors.
:::

:::example 3. In between: word error rate by hand
Correct: "take two tablets after breakfast every day" (7 words). Written: "take tablets after the breakfast every Monday". "two" is missing (D = 1), "the" was added (I = 1), and "day" became "Monday" (S = 1). WER = 3/7 = **43%**. The most dangerous error, the lost "two", counts no more than the harmless "the".
:::

:::example 4. Realistic: choosing a design for a factory
Imagine 2,000 photos of metal parts, with scratches about 5 pixels wide in pictures of 1,024 × 1,024. A ViT with P = 16 has 4,096 patches, about 16.8 million pairs per head and layer. A scratch fills only a part of one patch. A small convolutional network trained from scratch, or a pretrained one, is a sensible first step. A second candidate is a pretrained vision transformer on overlapping crops of 224 × 224. Both get the same crops, the same augmentation, the same tuning effort, and several seeds. The test uses parts from a later week.
:::

## Real-world use

:::realworld Medicine: who is misheard?
In a 2024 study of Whisper, about **1%** of transcripts held whole invented phrases or sentences, and about 38% of these contained harmful content. It happened more often for people with aphasia, a speech disorder, whose speech has longer pauses [S771]. An average over all speakers would have hidden this. A clinic should keep the recording, mark uncertain parts and test with its own patients' speech.
:::

:::realworld Tech: one design for many inputs
Because pictures, sound and text all become token vectors, one kind of block, one kind of hardware and one set of tools can serve them all. This practical gain is one reason for the spread of transformers beyond text.
:::

:::realworld Research: languages with little data
In Whisper's training data, most languages have under 1,000 hours, and quality follows the amount of data closely [S770]. Pretraining on unlabelled sound [S774] is one hope for languages with few transcripts.
:::

:::realworld Business: the bill for training
In the vision transformer study, the largest model needed about 2,500 core-days on special chips for pretraining, and the convolutional network it was compared with 9,900 [S768]. Later work compared both at equal budgets and found equal quality [S772]. Ask for the budget before you believe a ranking.
:::

## Code

The code ran with PyTorch 2.16 on a CPU, with the handwritten digits [S9] and made-up sounds. All models are trained from scratch.

### Cutting a picture into tokens

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
torch.set_num_threads(1)

d = load_digits()
X = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16
y = torch.tensor(d.target)
Xtr, ytr, Xte, yte = X[:1200], y[:1200], X[1200:], y[1200:]

torch.manual_seed(0)
by_hand = F.unfold(Xtr[:2], kernel_size=2, stride=2).transpose(1, 2)
print("patches cut out:", tuple(by_hand.shape))
E = nn.Conv2d(1, 48, kernel_size=2, stride=2, bias=False)
one = by_hand @ E.weight.flatten(1).T
two = E(Xtr[:2]).flatten(2).transpose(1, 2)
print("tokens:", tuple(two.shape), " the same:", torch.allclose(one, two, atol=1e-6))
```

Output:

```text
patches cut out: (2, 16, 4)
tokens: (2, 16, 48)  the same: True
```

- `F.unfold` cuts out all windows and writes each one as a vector: 16 patches with 4 numbers.
- A convolution whose kernel and stride both equal P does the cutting and the multiplication by **E** in one step. So even a vision transformer begins with one convolution.

### A small vision transformer

```python
class ViT(nn.Module):
    def __init__(self, p=2, dim=48, layers=2, heads=4, size=8, use_pos=True):
        super().__init__()
        n = (size // p) ** 2
        self.patch = nn.Conv2d(1, dim, p, stride=p)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02 * use_pos, requires_grad=use_pos)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, 0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, 10)
    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(x), -1, -1), t], dim=1) + self.pos
        return self.out(self.norm(self.body(t))[:, 0])

def conv_net():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))

def fit(net, X, y, steps=400, lr=2e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    for i in range(steps):
        opt.param_groups[0]["lr"] = lr * min(1, (i + 1) / 30) * (1 - i / steps)
        b = torch.randint(0, len(X), (64,))
        opt.zero_grad(); F.cross_entropy(net(X[b]), y[b]).backward(); opt.step()
    return net.eval()

@torch.no_grad()
def acc(net, X):
    return (net(X).argmax(1) == yte).float().mean().item()

count = lambda net: sum(p.numel() for p in net.parameters())
for name, make in (("conv", conv_net), ("ViT", ViT)):
    for n in (60, 1200):
        torch.manual_seed(0)
        net = fit(make(), Xtr[:n], ytr[:n])
        print(f"{name:5s} weights {count(net)}  pictures {n:5d}  normal {acc(net, Xte):.1%}  moved one pixel {acc(net, torch.roll(Xte, 1, 3)):.1%}")
```

Output:

```text
conv  weights 36106  pictures    60  normal 86.6%  moved one pixel 59.6%
conv  weights 36106  pictures  1200  normal 96.6%  moved one pixel 78.1%
ViT   weights 39610  pictures    60  normal 50.9%  moved one pixel 21.1%
ViT   weights 39610  pictures  1200  normal 88.9%  moved one pixel 45.6%
```

Both networks have a similar number of weights and the same recipe. The convolutional one wins, most clearly with 60 pictures. The test on digits moved by one pixel is hard for both, but far harder for the transformer. The training pictures are all centred, so nothing told it that position does not matter.

:::warning What this experiment does not show
Pictures of 8 × 8 pixels, two small designs and one recipe say nothing about large models. They show how the experiment is done: equal weights, equal steps, the same data, a changed amount of data.
:::

**The settings of our ViT**

| Setting | Meaning | Default here | What changes |
|---|---|---|---|
| `p` | patch size | 2 | Smaller: more tokens, more detail, much more work |
| `dim` | width of the token vectors | 48 | Larger: more capacity, more weights. Must be divisible by `heads` |
| `layers` | number of blocks | 2 | More rounds of exchange |
| `heads` | attention heads | 4 | More ways to compare, each with a shorter vector |
| `use_pos` | learned position vectors | `True` | `False`: the model sees a bag of patches |

```python
for kw in (dict(p=4), dict(p=2), dict(p=1), dict(p=2, use_pos=False)):
    torch.manual_seed(0)
    net = ViT(**kw)
    tokens = net.pos.shape[1]
    fit(net, Xtr, ytr, steps=250)
    print(f"{str(kw):28s} tokens {tokens:3d}  pairs {tokens ** 2:5d}  accuracy {acc(net, Xte):.1%}")
```

Output:

```text
{'p': 4}                     tokens   5  pairs    25  accuracy 92.1%
{'p': 2}                     tokens  17  pairs   289  accuracy 86.6%
{'p': 1}                     tokens  65  pairs  4225  accuracy 41.0%
{'p': 2, 'use_pos': False}   tokens  17  pairs   289  accuracy 60.6%
```

Large patches do best here: with so few pictures and only 250 steps, less has to be learned. Single pixels as tokens need much longer training. Without positions the model loses much, more than in the large study, because in such tiny patches the shape of a digit lies almost only in *where* the ink is.

### Does order matter to the design?

```python
torch.manual_seed(5)
perm = torch.randperm(16)
def shuffle(x):
    return F.fold(F.unfold(x, 2, stride=2)[:, :, perm], (8, 8), 2, stride=2)

torch.manual_seed(0)
net = ViT().eval()
mixed = ViT().eval()
mixed.load_state_dict(net.state_dict())
mixed.pos.data[:, 1:] = net.pos.data[:, 1:][:, perm]
with torch.no_grad():
    print("largest difference:", f"{(net(Xte[:50]) - mixed(shuffle(Xte[:50]))).abs().max().item():.0e}")
```

Output:

```text
largest difference: 4e-07
```

If we shuffle the patches and the position vectors in the same way, the output is the same up to rounding. This is the proof from above in code: a fixed wrong order only renames the positions.

### From sound to tokens

Our made-up "words" are two tones, one after the other: low-high, high-low, low-low or high-high. Pitch, start time and noise vary.

```python
RATE = 4000
def sounds(n, noise=0.3):
    y = torch.randint(0, 4, (n,))
    t = torch.arange(RATE // 2) / RATE
    tones = torch.tensor([[500., 1100.], [1100., 500.], [500., 500.], [1100., 1100.]])[y]
    tones = tones * (1 + 0.1 * torch.randn(n, 1))
    x = noise * torch.randn(n, RATE // 2)
    for k in range(2):
        start = 0.03 + 0.24 * k + 0.05 * torch.rand(n, 1)
        x += ((t >= start) & (t < start + 0.12)) * torch.sin(2 * torch.pi * tones[:, k:k + 1] * t)
    return x, y

def spectrogram(x, n_fft=100, hop=40):
    s = torch.stft(x, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True)
    return torch.log(s.abs() ** 2 + 1e-3)

torch.manual_seed(0)
x, _ = sounds(8)
print("sound:", tuple(x.shape), " spectrogram:", tuple(spectrogram(x).shape))
for n_fft, hop in ((100, 40), (400, 40), (100, 10)):
    s = spectrogram(x, n_fft, hop)
    print(f"n_fft {n_fft}, hop {hop}: {s.shape[1]} rows of {RATE / n_fft:.0f} Hz, {s.shape[2]} columns, one every {1000 * hop / RATE:.1f} ms")
```

Output:

```text
sound: (8, 2000)  spectrogram: (8, 51, 51)
n_fft 100, hop 40: 51 rows of 40 Hz, 51 columns, one every 10.0 ms
n_fft 400, hop 40: 201 rows of 10 Hz, 51 columns, one every 10.0 ms
n_fft 100, hop 10: 51 rows of 40 Hz, 201 columns, one every 2.5 ms
```

**Settings of `torch.stft`** [S775]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `n_fft` | Length of the window in numbers | must be given | Longer: finer pitch, but blurred time |
| `hop_length` | Step between windows | `n_fft // 4` | Shorter: more columns, more tokens |
| `window` | Weights inside the window | none (all 1, with a warning) | `torch.hann_window` fades the edges and avoids false pitches |
| `center` | Pad so that column *t* lies in the middle of its window | `True` | `False`: fewer columns |
| `return_complex` | Form of the result | must be set for real sound | Use `True`, then `.abs()` |

You cannot have fine pitch and exact time at once: a pitch needs several swings of the wave to be seen, and these take time.

```python
class SoundModel(nn.Module):
    def __init__(self, dim=48, use_pos=True):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(51, dim, 3, padding=1), nn.GELU(),
                                  nn.Conv1d(dim, dim, 3, stride=2, padding=1), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, 26, dim) * 0.02 * use_pos, requires_grad=use_pos)
        layer = nn.TransformerEncoderLayer(dim, 4, 96, 0.0, activation="gelu", batch_first=True, norm_first=True)
        self.body, self.out = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), nn.Linear(dim, 4)
    def forward(self, s):
        t = self.stem(s).transpose(1, 2)
        return self.out(self.body(t + self.pos).mean(1))

for use_pos in (True, False):
    torch.manual_seed(0)
    net = SoundModel(use_pos=use_pos)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for _ in range(250):
        x, target = sounds(64)
        loss = F.cross_entropy(net(spectrogram(x)), target)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    row = []
    with torch.no_grad():
        for noise in (0.3, 1.0, 2.0):
            x, target = sounds(500, noise)
            row.append(f"{(net(spectrogram(x)).argmax(1) == target).float().mean().item():.0%}")
    print("positions" if use_pos else "no positions", "noise 0.3, 1.0, 2.0:", row)
```

Output:

```text
positions noise 0.3, 1.0, 2.0: ['100%', '81%', '58%']
no positions noise 0.3, 1.0, 2.0: ['75%', '25%', '26%']
```

- The stem has two convolutions, the second with stride 2, as in Whisper. It makes 26 tokens out of 51 columns.
- Without positions the model reaches 75%. It recognises low-low and high-high, but it can only guess between low-high and high-low. That is half of the sounds, half right.
- Trained in light noise, the model drops from 100% to 58% in heavy noise. Test speech systems in the noise of their real place of use.

### Word error rate

```python
def wer(right, written):
    r, w = right.lower().split(), written.lower().split()
    row = list(range(len(w) + 1))
    for i, a in enumerate(r, 1):
        old, row[0] = row[0], i
        for j, b in enumerate(w, 1):
            old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (a != b))
    return row[-1] / len(r)

print(round(wer("take two tablets after breakfast every day", "take tablets after the breakfast every Monday"), 3))
print(round(wer("take 50 mg", "take 15 mg"), 3), round(wer("take 50 mg", "take 50 mgs"), 3))
print(round(wer("do not stop", "don't stop"), 3))
print(wer("yes", "yes thank you very much"))
```

Output:

```text
0.429
0.333 0.333
0.667
4.0
```

`row[j]` holds the smallest number of changes from the first *i* right words to the first *j* written words. The second line shows two errors with the same WER and very different danger. The last shows a value above 100%.

### Common errors and how to fix them

**A quiet error first.** 8 is not divisible by 3, but nothing complains:

```python
print("output:", tuple(ViT(p=3)(Xte[:1]).shape), " rows that are read:", 8 // 3 * 3, "of 8")
```

Output:

```text
output: (1, 10)  rows that are read: 6 of 8
```

The convolution drops the last two rows and columns, so the model never sees the border. Add a check such as `assert size % p == 0`, or pad the picture.

```python
ViT(size=8)(torch.zeros(1, 1, 16, 16))  # error
```

Output:

```text
RuntimeError: The size of tensor a (65) must match the size of tensor b (17) at non-singleton dimension 1
```

A larger picture gives 65 tokens, but there are only 17 position vectors. Stretch the grid of positions:

```python
def resize_positions(pos, new):
    cls, grid = pos[:, :1], pos[:, 1:]
    old = int(grid.shape[1] ** 0.5)
    grid = grid.transpose(1, 2).reshape(1, -1, old, old)
    grid = F.interpolate(grid, size=(new, new), mode="bilinear", align_corners=False)
    return torch.cat([cls, grid.flatten(2).transpose(1, 2)], 1)

net = ViT(size=8)
net.pos = nn.Parameter(resize_positions(net.pos.data, 8))
print(tuple(net.pos.shape), tuple(net(torch.zeros(1, 1, 16, 16)).shape))
```

Output:

```text
(1, 65, 48) (1, 10)
```

```python
torch.stft(torch.randn(1, 4000), 100, window=torch.hann_window(100))  # error
```

Output:

```text
RuntimeError: stft requires the return_complex parameter be given for real inputs, and will further require that return_complex=True in a future PyTorch release.
```

For real sound you must say `return_complex=True`.

### Practice examples

**Practice 1.** Count the weights of ViT-B/16 without training it, and check the parts.

```python
from torchvision.models import vit_b_16
big = vit_b_16(weights=None)
print("all:", f"{count(big):,}", " patch matrix:", f"{count(big.conv_proj):,}", "=", 16 * 16 * 3 * 768 + 768)
print("positions:", tuple(big.encoder.pos_embedding.shape), "=", (224 // 16) ** 2 + 1, "tokens")
del big
```

Output:

```text
all: 86,567,656  patch matrix: 590,592 = 590592
positions: (1, 197, 768) = 197 tokens
```

This matches the 86 million in the paper [S776].

**Practice 2.** Tokens and pairs for several settings.

```python
for side, p in ((224, 32), (224, 16), (224, 8), (384, 16)):
    n = (side // p) ** 2 + 1
    print(f"side {side}, patch {p:2d}: {n:4d} tokens, {n * n:7,d} pairs")
```

Output:

```text
side 224, patch 32:   50 tokens,   2,500 pairs
side 224, patch 16:  197 tokens,  38,809 pairs
side 224, patch  8:  785 tokens, 616,225 pairs
side 384, patch 16:  577 tokens, 332,929 pairs
```

**Practice 3.** Whisper's sizes from its settings.

```python
seconds, rate, hop = 30, 16000, 0.010
print("numbers:", seconds * rate, " columns:", round(seconds / hop), " tokens after stride 2:", round(seconds / hop) // 2)
```

Output:

```text
numbers: 480000  columns: 3000  tokens after stride 2: 1500
```

**Practice 4.** Show that attention without positions ignores the order of the patches.

```python
torch.manual_seed(0)
net = ViT(use_pos=False).eval()
with torch.no_grad():
    print(torch.allclose(net(Xte[:20]), net(shuffle(Xte[:20])), atol=1e-5))
```

Output:

```text
True
```

## Common mistakes

:::warning "Transformers are simply better"
The answer depends on the amount of data, the pretraining, the recipe and the budget. Compare at equal effort, on your own task, with several seeds.
:::

:::warning Training a large vision transformer from scratch on little data
Use a pretrained model or a convolutional network. The missing assumptions must come from data.
:::

:::warning Forgetting what the patch size hides
A detail much smaller than a patch gets only a small part of one vector. Check the size of your smallest important object in pixels.
:::

:::warning Looking only at the average word error rate
Report it for each group of speakers, language and noise level. Count invented sentences and wrong numbers separately.
:::

:::warning Changing the preparation between training and use
Another sampling rate, window or mel setting gives a different table. The model does not complain. It only gets worse.
:::

## Key points

:::key Everything can become tokens
Choose pieces, turn each into a vector, add positions. The blocks stay the same.
:::

:::key Patches
N = HW/P². Half the patch size means 4 times the tokens and about 16 times the pairs.
:::

:::key Sound
Wave, spectrogram, small convolutions, transformer. WER = (S + D + I)/N counts all words alike.
:::

:::key Bias against data
Convolution assumes neighbours and shifts. A vision transformer learns them. With little data the assumption helps, and with very much data it matters less.
:::

:::key Fair comparison
Same data, same budget, same care in tuning, several seeds. Later studies at equal budgets found the two families level.
:::

## Exam practice

**Short questions**

1. *A picture has 256 × 256 pixels and 3 channels, and P = 32. Give the number of patches and the length of one patch vector before the embedding.* (3 marks)

   **Model answer:** N = 256 × 256 / 1,024 = 64 patches. One patch has 32 × 32 × 3 = 3,072 numbers.

2. *Why does a vision transformer need position vectors, while a convolution does not?* (3 marks)

   **Model answer:** Attention treats its input as a set, so shuffled patches would give the same result. A convolution reads fixed neighbourhoods, so the arrangement is built into the operation.

3. *Correct: "call the doctor now". Written: "call a doctor". Find the WER.* (2 marks)

   **Model answer:** "the" became "a" (S = 1), and "now" is missing (D = 1). WER = 2/4 = 50%.

4. *What happens to the spectrogram if the window becomes four times as long?* (3 marks)

   **Model answer:** The rows become four times finer in pitch, so there are about four times as many. Events in time become blurred, because each column averages over a longer stretch.

**Long questions**

5. *Explain inductive bias, and use it to interpret the results of ViT-Base and ViT-Large with 1.3 million and with 300 million pretraining pictures.* (10 marks)

   **Model answer:** An inductive bias is an assumption about the solution built into the model. Convolution assumes that neighbours belong together and that the same pattern may appear anywhere. A vision transformer looks at all patches from the start and has learned positions, so it assumes little. With 1.3 million pictures the Large model had 76.5% and the Base model 77.9%. The larger model had more freedom than the data could settle, so it fitted details that do not carry over. With 300 million pictures the order was reversed: 87.1% against 84.2%. Now there was enough data to learn the structure, and the larger capacity helped. The lesson is about data in relation to size, not about transformers being good or bad. The numbers come from one group and a private data set, and later work found convolutional networks level at equal budgets.

6. *A hospital wants automatic transcripts of talks between doctors and patients. Plan the test, and name three risks.* (12 marks)

   **Model answer:** Record, with consent, a sample from the real rooms, with different doctors, accents, ages and patients with speech disorders. Two people write the correct text. Split by patient. Bring both texts to one form with fixed rules, and report these rules. Measure WER for each group and noise level, not only the average. Count separately: wrong numbers, medicine names, lost negations, and whole invented sentences. Include recordings with long silences. Compare with the present way of working, for example typed notes, in quality and time. First risk: the decoder invents fluent text in pauses, which was found in about 1% of transcripts in one study and more for people with aphasia. Second risk: worse service for groups with little training data. Third risk: private talks leave the hospital or are stored too long. Measures: keep the sound beside the text for checking, mark uncertain parts, let the doctor confirm the note, and repeat the test after each new version.

## Sources

- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S768] Dosovitskiy and others, "An Image is Worth 16x16 Words", 2020
- [S769] Raghu and others, "Do Vision Transformers See Like Convolutional Neural Networks?", 2021
- [S770] Radford and others, Whisper, 2022
- [S771] Koenecke and others, "Careless Whisper", 2024
- [S772] Smith and others, "ConvNets Match Vision Transformers at Scale", 2023
- [S773] Liu and others, "A ConvNet for the 2020s", 2022
- [S774] Baevski and others, "wav2vec 2.0", 2020
- [S775] PyTorch 2.16, documentation of `torch.stft`
- [S776] torchvision 0.29, source code of the vision transformer

Links and notes are in `sources.md`. The graphs are made by `images/topic-6-graphs.py`.
