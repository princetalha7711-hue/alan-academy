# Topic 5: Data augmentation

## What you will learn

By the end of this topic you can:

- explain why changed copies of the training data can improve a network
- decide whether a change is safe for a given task
- apply random changes with `torchvision`, to each picture separately and only in training
- measure whether a change really helps, and on which data
- work out a mixup example by hand and write mixup in a few lines

**What you need first:** Module 3 (data loaders, the training loop) and Topics 1 and 2 of this module (overfitting, regularisation, label smoothing).

## The idea in plain words

The best cure for overfitting is more data. But new data cost money and time. A doctor must label each scan, and a rare illness stays rare.

There is a cheaper step. You know things about your task that the network does not know. A cat that is moved a little to the left is still a cat. So move the picture a little, keep the label "cat", and you have another training example. This is **data augmentation**.

**An everyday comparison.** A child learns the word "cup" with one red cup. You show the same cup from the side, from further away and in poor light. It is still one cup, but the child learns what does *not* matter: the side, the distance and the light.

**Where the comparison stops being true.** The child has seen thousands of other things and will notice if you show something silly. A network believes every label you give it. If you turn a 6 upside down and still call it "6", the network learns a false fact.

So two questions run through this topic. Does the label stay true after the change? And will the network meet such changes in real use?

## Formal definition

:::definition Data augmentation
**Data augmentation** means training on changed copies of the training examples. The changes are chosen so that the correct label of each changed copy is known.
:::

:::definition Label-preserving change
A change is **label-preserving** for a task if the correct label after the change is the same as before.
:::

:::definition Mixup
**Mixup** makes a training example from two others: a weighted average of their inputs, with the same weighted average of their one-hot labels.
:::

:::formula Mixup
**x̃ = λ · xᵢ + (1 − λ) · xⱼ**

**ỹ = λ · yᵢ + (1 − λ) · yⱼ**

- xᵢ, xⱼ: the inputs of two training examples, for example two pictures
- yᵢ, yⱼ: their labels in one-hot form
- λ (lambda): a random share between 0 and 1, drawn from a Beta distribution with the setting α
- x̃, ỹ: the new input and the new label
:::

The mixup formula is from Zhang and others, 2017 [S461]. "Safe" in this topic is a short word for label-preserving. A widely read survey also describes safety in this way, as the chance that the label survives the change [S462].

## How it works

### Making more from what you have

For pictures, the usual changes are:

| Change | What the network learns to ignore |
|---|---|
| Move (shift) or cut out a part (crop) | the exact position |
| Turn by a few degrees | a camera held at a slight angle |
| Mirror left and right | the side from which something is seen |
| Make lighter, darker or change the colours | the light and the camera |
| Make larger or smaller | the distance |
| Add a little noise | a grainy sensor |

Cutting out random parts and mirroring make the network rely less on where an object stands, and changing the colours makes it rely less on colour [S464].

**Fresh changes in every epoch.** You could store ten changed copies of each picture. It is better to change each picture at random **at the moment when it is loaded**. Then a picture looks a little different in every epoch, and the disk holds only the originals. After 50 epochs the network has seen up to 50 versions of each picture.

**Only in training.** Validation and test data stay as they are. They must show how the network does on real data. A random change would also give a different result every time [S464].

**It is a kind of regularisation.** The training task becomes harder, because the network can no longer memorise exact pixels. The training loss is then often **higher** than without augmentation. That is not a fault. Compare validation results, not training losses.

**What it cannot do.** Ten turned copies of one cat are not ten cats. If the training data contain no black cats, turning the pictures does not create one. No augmentation makes up for data that are very poor in variety compared with what comes later [S462].

### Safe and unsafe changes

The same change can be safe for one task and unsafe for another. Look at a real handwritten 6.

![Six versions of one handwritten 6. The original, a copy moved by one pixel, a copy turned by 10 degrees and a copy with a little noise all look like a 6 and are marked safe. The mirrored copy is marked unsafe because it is no digit. The copy turned by 180 degrees is marked unsafe because it looks like a 9.](images/topic-5-safe.svg)

*What to notice: all six come from the same numbers. The two in orange would teach the network something false if they kept the label 6.*

Turning and mirroring are usually harmless for cats and dogs, but not for telling 6 from 9 [S462]. For digits, small turns of up to about **20** degrees may help. With larger angles the label is no longer safe [S462].

| Task | Safe | Unsafe |
|---|---|---|
| Cats and dogs | mirror left and right, small turns, light | cutting so much away that the animal is gone |
| Handwritten digits | small moves, small turns | mirroring, half turns |
| Is this fruit ripe? | mirroring, turning | changing the colours |
| Which hand is on this X-ray? | small turns, light | mirroring: a left hand becomes a right hand |
| Cells under a microscope | turning by any angle, mirroring | strong blur that hides the cell wall |

:::key Three questions before you use a change
1. Would an expert still give the **same label**?
2. Can such an example **appear in real use**?
3. Does the validation result **improve** over several runs?
:::

Question 2 matters more than many people think. Our own experiment shows it. We train a small network on only 100 digits and test it on two sets: new digits that are centred like the training digits, and the same new digits moved by up to one pixel.

![Bar chart with two bars for each kind of change. With no change: 89 percent on centred pictures and 37 on moved ones. Small turn: 89 and 37. Small move: 82 and 69. Mirror: 85 and 36. Any turn: 57 and 23.](images/topic-5-results.svg)

*What to notice: training with small moves raises the accuracy on moved pictures from 37% to 69%, and costs about seven points on centred ones. The unsafe changes, on the right, bring nothing in return for the loss.*

Three lessons follow:

- **Augmentation teaches exactly what you put in.** Moving helps against moves. Small turns do nothing against moves.
- **There can be a price.** The task is harder, so it needs longer training. With 100 epochs instead of 60 the same network reached 87% and 76% (mean of five runs, with the program behind the graph). But if all future pictures are perfectly centred, moving them in training is wasted effort.
- **Unsafe changes do harm.** Mirroring cost about four points on centred pictures, and turning by any angle cost 32.

### Mixup

All the changes above need knowledge about the task. **Mixup** does not. It lays two examples on top of each other and mixes the labels in the same way.

![Five pictures that go from a 3 to an 8. At lambda 1 the picture is a clear 3 with the label 100 percent 3. At 0.75 the 3 is stronger, with 75 percent 3 and 25 percent 8. At 0.5 both are equally strong. At 0.25 the 8 is stronger. At 0 it is a clear 8.](images/topic-5-mixup.svg)

*What to notice: the label changes in step with the picture. At λ = 0.75 it says "75% a 3, 25% an 8".*

**By hand.** Take a tiny "picture" with three pixels. The first is (8, 0, 4) with the label "cat" = (1, 0). The second is (0, 4, 4) with the label "dog" = (0, 1). Let λ = 0.75.

- New input: 0.75 × (8, 0, 4) + 0.25 × (0, 4, 4) = (6, 0, 3) + (0, 1, 1) = **(6, 1, 4)**
- New label: 0.75 × (1, 0) + 0.25 × (0, 1) = **(0.75, 0.25)**

**Where λ comes from.** It is drawn at random from a **Beta distribution**, a source of random numbers between 0 and 1 whose shape is set by α. In mixup both of its parameters are the same α.

![Three histograms of lambda. With alpha 0.2, most draws are close to 0 or 1, about 34 percent in each outer tenth. With alpha 1, all values are equally likely. With alpha 5, most draws lie around 0.5.](images/topic-5-beta.svg)

*What to notice: a small α gives mostly almost pure examples. A large α gives mostly half-and-half mixtures.*

On a very large picture dataset the authors used α between **0.1 and 0.4**, and they report that large values led to underfitting. On a smaller one they used α = **1** [S461]. As α goes to 0, mixup turns into ordinary training.

**Why does such an odd picture help?** The network is asked to change its answer gradually between two examples, instead of jumping from "surely a 3" to "surely an 8". This works against overconfidence, much like label smoothing in Topic 2. It also makes it harder to memorise single examples. The authors found that networks with mixup memorise fewer **wrong labels** [S461]. You will see that effect in the code.

**In practice** one batch is enough. Mix it with a shuffled copy of itself [S461].

## Examples

:::example 1. Simple: counting versions
A shop has 200 product pictures. Each may be mirrored or not (2 ways) and moved to one of 9 positions. That gives 2 × 9 = **18** versions of each picture, 3,600 in all. But there are still only 200 products. Eighteen versions teach far less than eighteen new products would.
:::

:::example 2. In between: one change, two tasks
A photo of a street is mirrored. For the task "is there a car?" the change is safe. For the task "does the car drive on the left?" it turns every correct label into a wrong one. The picture is the same. Only the question has changed.
:::

:::example 3. In between: mixup with three classes
Example A has the label (1, 0, 0), example B the label (0, 0, 1), and λ = 0.9. The new label is (0.9, 0, 0.1). If A and B belong to the same class, the label stays pure, whatever λ is.
:::

:::example 4. Realistic: a factory camera
A factory trains a network on photos of faultless and damaged bottles, all taken in the morning. After the summer the light is weaker and the error rate goes up. The team adds random changes of brightness in training. It measures on photos from the evening as well as the morning, because the morning photos alone could not show the gain.
:::

## Real-world use

:::realworld Medicine: mirrored X-rays
CheXNet, a network that looks for pneumonia, was trained with chest X-rays that were mirrored left and right at random [S465]. In a mirrored picture the heart seems to be on the other side. That may be acceptable for "is there pneumonia?". It would be a serious mistake for a question about which side of the body is affected.
:::

:::realworld Tech: speech recognition
Augmentation is not only for pictures. SpecAugment changes the sound features that enter a speech network. On a well-known set of read books, the share of wrong words was **6.8%**, against 7.5% for the best earlier system of another kind [S463].
:::

:::realworld Finance: very few cases of fraud
Fraud is rare, so there are few examples of it. SMOTE is an old and simple method that makes artificial examples of the rare class in a table. Together with using fewer examples of the common class, it gave better classifiers in its paper than the second step alone [S466]. The artificial rows belong in the training set only.
:::

:::realworld Research: privacy and rare illnesses
Medical picture collections are often small, because some illnesses are rare, patients' data are protected and experts must do the labelling. This makes augmentation especially interesting there [S462].
:::

## Code

The code ran with PyTorch 2.16 and torchvision 0.29 on a CPU. Install torchvision with `pip install torchvision`.

### Random changes with torchvision

```python
import torch
from torch import nn
from torchvision.transforms import v2

picture = torch.arange(9.0).reshape(1, 3, 3)
print("original\n", picture[0])
print("mirrored\n", v2.RandomHorizontalFlip(p=1.0)(picture)[0])

flip = v2.RandomHorizontalFlip(p=0.5)
torch.manual_seed(0)
print("mirrored?", [not torch.equal(flip(picture), picture) for _ in range(8)])
```

Output:

```text
original
 tensor([[0., 1., 2.],
        [3., 4., 5.],
        [6., 7., 8.]])
mirrored
 tensor([[2., 1., 0.],
        [5., 4., 3.],
        [8., 7., 6.]])
mirrored? [True, False, True, True, True, False, True, False]
```

- A picture for torchvision has the shape (channels, rows, columns). A grey picture has 1 channel.
- `p` is the probability of the change. With `p=1.0` it always happens.
- The transform is random: the same line gives a different result from call to call.

**The settings of the most useful transforms** [S467]

| Transform | Setting | Default | What changes |
|---|---|---|---|
| `RandomHorizontalFlip` | `p`: probability of mirroring | `0.5` | 0: never, 1: always |
| `RandomRotation` | `degrees`: 10 means between −10 and 10 | must be given | Larger: stronger turns, more danger for the label |
| | `interpolation`: how new pixels are computed | nearest | `BILINEAR` is smoother |
| | `fill`: value for the empty corners | `0` | Use the colour of the background |
| `RandomCrop` | `size`: rows and columns to keep | must be given | Smaller: more is cut away |
| | `padding`: border added first | none | With it, a crop of full size becomes a small move |
| `RandomAffine` | `degrees`, `translate`, `scale`, `shear` | only `degrees` must be given | Turning, moving, resizing and slanting in one step |

What does `degrees` change? We turn real digits by growing angles and measure how far the pixels move away from the original.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X = torch.tensor(digits.images / 16, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(digits.target)
smooth = v2.InterpolationMode.BILINEAR

torch.manual_seed(0)
for degrees in (0, 5, 10, 45, 180):
    turn = v2.RandomRotation(degrees, interpolation=smooth)
    difference = torch.stack([(turn(p) - p).abs().mean() for p in X[:200]]).mean()
    print(f"degrees={degrees:<3} average change of a pixel: {difference:.3f}")
```

Output:

```text
degrees=0   average change of a pixel: 0.000
degrees=5   average change of a pixel: 0.025
degrees=10  average change of a pixel: 0.050
degrees=45  average change of a pixel: 0.170
degrees=180 average change of a pixel: 0.271
```

`unsqueeze(1)` adds the channel axis, so the shape is (1797, 1, 8, 8).

### One random choice for each picture

:::warning A batch gets one random choice
If you give a whole batch to a torchvision transform, the random choice is made **once** and used for every picture. Change each picture separately, for example inside the dataset.
:::

```python
torch.manual_seed(0)
batch = picture.repeat(6, 1, 1, 1)
together = flip(batch)
separate = torch.stack([flip(p) for p in batch])
changed = lambda t: [not torch.equal(p, picture) for p in t]
print("whole batch:", changed(together))
print("one by one: ", changed(separate))
```

Output:

```text
whole batch: [True, True, True, True, True, True]
one by one:  [False, True, True, True, False, True]
```

The clean solution is a dataset that changes a picture when it is asked for it:

```python
from torch.utils.data import Dataset, DataLoader

class PictureData(Dataset):
    def __init__(self, X, y, transform=None):
        self.X, self.y, self.transform = X, y, transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.y[i]

X_train, X_rest, y_train, y_rest = train_test_split(X, y, train_size=100, random_state=0, stratify=y)
X_val, X_spare, y_val, y_spare = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0, stratify=y_rest)

small_turn = v2.RandomRotation(10, interpolation=smooth)
train_data = PictureData(X_train, y_train, transform=small_turn)
val_data = PictureData(X_val, y_val)
print("same picture, asked twice:", torch.equal(train_data[0][0], train_data[0][0]))
print("validation, asked twice:  ", torch.equal(val_data[0][0], val_data[0][0]))
```

Output:

```text
same picture, asked twice: False
validation, asked twice:   True
```

The training set gives a new version each time. The validation set has no transform and always gives the same picture.

### Does it help? A fair test

```python
def fit(data, epochs=60, seed=0, mix=None):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimiser = torch.optim.Adam(net.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in DataLoader(data, batch_size=25, shuffle=True):
            if mix is not None:
                xb, yb = mix(xb, yb)
            optimiser.zero_grad()
            loss_fn(net(xb), yb).backward()
            optimiser.step()
    return net

def accuracy(net, X, y):
    with torch.no_grad():
        return (net(X).argmax(dim=1) == y).float().mean().item()

small_move = v2.RandomCrop(8, padding=1)
torch.manual_seed(9)
X_moved = torch.stack([small_move(p) for p in X_val])

changes = {"no change": None, "small turn": small_turn, "small move": small_move,
           "mirror": v2.RandomHorizontalFlip(0.5), "any turn": v2.RandomRotation(180, interpolation=smooth)}
print("mean of 3 runs   centred  moved")
for name, transform in changes.items():
    nets = [fit(PictureData(X_train, y_train, transform), seed=s) for s in range(3)]
    centred = sum(accuracy(n, X_val, y_val) for n in nets) / 3
    moved = sum(accuracy(n, X_moved, y_val) for n in nets) / 3
    print(f"{name:<16} {centred:.1%}    {moved:.1%}")
```

Output:

```text
mean of 3 runs   centred  moved
no change        88.8%    35.2%
small turn       88.7%    36.7%
small move       82.7%    65.9%
mirror           84.2%    32.9%
any turn         56.0%    23.5%
```

`RandomCrop(8, padding=1)` adds a border of one pixel and then cuts out 8 × 8 pixels at a random place. The result is a move of at most one pixel in each direction. The numbers differ a little from the graph, which shows five runs.

### Augment after the split, never before

Data leakage (Topic 1) has a special form here. If you make copies first and split afterwards, copies of the same picture land on both sides.

```python
torch.manual_seed(0)
X_copies = torch.cat([torch.stack([small_turn(p) for p in X_train]) for _ in range(10)])
y_copies = y_train.repeat(10)
A, B, a, b = train_test_split(X_copies, y_copies, test_size=0.2, random_state=0)
net = fit(PictureData(A, a), epochs=15)
print(f"validation on copies: {accuracy(net, B, b):.1%}")
print(f"really new pictures:  {accuracy(net, X_val, y_val):.1%}")
```

Output:

```text
validation on copies: 100.0%
really new pictures:  89.6%
```

The first number looks perfect, and it is worthless. The network had already seen turned copies of every validation picture.

### Mixup from scratch

```python
def mixup(xb, yb, alpha=1.0, classes=10):
    share = torch.distributions.Beta(alpha, alpha).sample()
    partner = torch.randperm(len(xb))
    labels = nn.functional.one_hot(yb, classes).float()
    x_new = share * xb + (1 - share) * xb[partner]
    y_new = share * labels + (1 - share) * labels[partner]
    return x_new, y_new

torch.manual_seed(3)
x_new, y_new = mixup(X_train[:4], y_train[:4])
print("old labels:", y_train[:4].tolist())
print(y_new.round(decimals=2))
```

Output:

```text
old labels: [7, 2, 8, 7]
tensor([[0.0000, 0.0000, 0.3400, 0.0000, 0.0000, 0.0000, 0.0000, 0.6600, 0.0000,
         0.0000],
        [0.0000, 0.0000, 0.6600, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.3400,
         0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.3400, 0.6600,
         0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000, 0.0000,
         0.0000]])
```

- `share` is λ. One value is used for the whole batch here.
- `partner` is a random order. Example 0 is mixed with example `partner[0]`, and so on for the others.
- `nn.CrossEntropyLoss` accepts such labels: a row of probabilities instead of a class number.

torchvision has the same thing ready: `v2.MixUp(alpha=1.0, num_classes=10)`. It works on batches only [S467].

Now the test that shows its strength. We take 600 digits and replace the labels of one part with random ones, as if a tired person had done the labelling.

```python
X_big, X_new, y_big, y_new_true = train_test_split(X_rest, y_rest, train_size=600, random_state=1, stratify=y_rest)

for wrong in (0.0, 0.4):
    torch.manual_seed(5)
    labels = y_big.clone()
    chosen = torch.rand(600) < wrong
    labels[chosen] = torch.randint(0, 10, (int(chosen.sum()),))
    for name, mix in (("without mixup", None), ("with mixup", mixup)):
        nets = [fit(PictureData(X_big, labels), epochs=60, seed=s, mix=mix) for s in range(2)]
        train = sum(accuracy(n, X_big, labels) for n in nets) / 2
        new = sum(accuracy(n, X_new, y_new_true) for n in nets) / 2
        print(f"{wrong:.0%} random labels, {name:<13} training {train:.1%}  new digits {new:.1%}")
```

Output:

```text
0% random labels, without mixup training 100.0%  new digits 97.2%
0% random labels, with mixup    training 99.3%  new digits 97.4%
40% random labels, without mixup training 68.5%  new digits 80.4%
40% random labels, with mixup    training 62.4%  new digits 87.5%
```

With correct labels, mixup makes no real difference here. With 40% random labels it helps clearly. Without mixup, the network fits more of the false labels, so its training accuracy is higher and its result on new digits is lower.

### Common errors and how to fix them

```python
v2.RandomCrop(10)(X_train[0])  # error
```

Output:

```text
ValueError: Required crop size (10, 10) is larger than input image size (8, 8).
```

The crop is larger than the picture. Add `padding`, or ask for a smaller size.

```python
loss_fn = nn.CrossEntropyLoss()
loss_fn(torch.randn(4, 10), nn.functional.one_hot(torch.tensor([1, 2, 3, 4]), 10))  # error
```

Output:

```text
RuntimeError: Expected floating point type for target with class probabilities, got Long
```

`one_hot` gives whole numbers. Labels in the form of probabilities must be decimal numbers: add `.float()`.

### Practice examples

**Practice 1.** Work out the example with λ = 0.75 from above in code.

```python
a, b = torch.tensor([8.0, 0.0, 4.0]), torch.tensor([0.0, 4.0, 4.0])
print(0.75 * a + 0.25 * b, 0.75 * torch.tensor([1.0, 0.0]) + 0.25 * torch.tensor([0.0, 1.0]))
```

Output:

```text
tensor([6., 1., 4.]) tensor([0.7500, 0.2500])
```

**Practice 2.** How pure are the mixtures for different α? Print the average share of the stronger example.

```python
torch.manual_seed(0)
for alpha in (0.1, 0.4, 1.0, 10.0):
    share = torch.distributions.Beta(alpha, alpha).sample((10000,))
    print(alpha, f"{torch.maximum(share, 1 - share).mean():.2f}")
```

Output:

```text
0.1 0.94
0.4 0.84
1.0 0.75
10.0 0.59
```

**Practice 3.** Chain two changes. `Compose` applies them in order.

```python
torch.manual_seed(0)
both = v2.Compose([v2.RandomRotation(10, interpolation=smooth), v2.RandomCrop(8, padding=1)])
net = fit(PictureData(X_train, y_train, both))
print(f"centred {accuracy(net, X_val, y_val):.1%}, moved {accuracy(net, X_moved, y_val):.1%}")
```

Output:

```text
centred 82.0%, moved 65.4%
```

Compare this with "small move" in the table above. Adding a second change brought nothing here. More changes are not always better.

**Practice 4.** Use changes at prediction time. Show the network several moved versions of each picture and average its probabilities. This is called **test-time augmentation**. It costs one forward pass for each version [S462].

```python
net = fit(PictureData(X_train, y_train, small_move))
torch.manual_seed(0)
with torch.no_grad():
    versions = [torch.stack([small_move(p) for p in X_val]) for _ in range(10)]
    average = sum(net(v).softmax(dim=1) for v in versions) / 10
print(f"one look: {accuracy(net, X_val, y_val):.1%}, average of ten: {(average.argmax(dim=1) == y_val).float().mean():.1%}")
```

Output:

```text
one look: 82.1%, average of ten: 83.6%
```

## Common mistakes

:::warning Copying a list of changes from another project
A list made for animals can ruin digits, traffic signs or X-rays. Look at twenty changed examples and name their labels yourself.
:::

:::warning Augmenting the validation or test set at random
The result then changes from run to run and no longer describes real data.
:::

:::warning Making copies before the split
Copies of one picture land in training and validation. The result looks wonderful and is false.
:::

:::warning Worrying about a higher training loss
With augmentation and mixup the training task is harder. Judge by the validation set.
:::

:::warning Mixing the inputs but not the labels
A picture that is half 3 and half 8 with the label "3" is a wrong example. Both parts of the formula belong together.
:::

## Key points

:::key What augmentation is
Training on changed copies whose correct label is known. It works against overfitting and is used only in training.
:::

:::key Safe depends on the task
A change is safe if an expert would still give the same label. Mirroring is fine for cats and wrong for digits.
:::

:::key It teaches what you put in
Choose changes that will appear in real use, and test on data that contain them.
:::

:::key Mixup
Average two inputs and their labels with the same λ. It needs no knowledge of the task and helps against memorising wrong labels.
:::

## Exam practice

**Short questions**

1. *What is a label-preserving change? Give one safe and one unsafe change for handwritten digits.* (3 marks)

   **Model answer:** A change after which the correct label is still the same. Safe: moving the digit by one pixel. Unsafe: turning it by 180 degrees, because a 6 then looks like a 9.

2. *Why is the test set not changed at random?* (2 marks)

   **Model answer:** It should show how the network does on real data, and the result should be repeatable. Random changes would alter both.

3. *Two examples have the inputs (10, 2) and (0, 6) and the labels (1, 0) and (0, 1). Apply mixup with λ = 0.5.* (3 marks)

   **Model answer:** Input: (5, 1) + (0, 3) = (5, 4). Label: (0.5, 0.5).

4. *With augmentation the training loss is higher than without. Is that a problem?* (2 marks)

   **Model answer:** Not by itself. The training examples are harder and different in each epoch, so they cannot be memorised. What counts is the validation result.

**Long questions**

5. *A team has 500 photos of skin spots and wants to tell harmless from dangerous ones. Suggest three changes for training, one that you would avoid, and a plan to test them.* (8 marks)

   **Model answer:** Mirroring and turning by any angle are reasonable, because a spot has no natural top or side. Small changes of brightness copy different lamps and cameras. I would avoid strong changes of colour, because the colour of a spot may matter for the diagnosis. A doctor should look at a sample of changed pictures and confirm the labels. For the test, first split the photos by patient, so that no patient is in two sets. Changes are applied only to the training part, at random in every epoch. Then train the network without changes and with each change, several times with different seeds, and compare the mean and the spread on the same validation set. Also measure recall for the dangerous spots. The best version is measured once on the untouched test set. Finally, note that changed copies do not replace missing groups, such as skin colours that are absent from the photos.

6. *Explain mixup: the formula, the role of α, why it can help, and when it may disappoint.* (8 marks)

   **Model answer:** Mixup makes a new input λxᵢ + (1 − λ)xⱼ and a new label λyᵢ + (1 − λ)yⱼ from two training examples. The share λ is drawn from a Beta distribution with both parameters equal to α. A small α gives values near 0 or 1, so the mixtures are almost pure. With α = 1 every share is equally likely, and with a large α most shares are near one half. The method can help because the network learns to change its answer gradually between examples, is less overconfident and finds it harder to memorise single examples or wrong labels. It may disappoint when the labels are clean and the task is already easy, as in our experiment with correct labels, or when α is too large and the network underfits. It must be compared on a validation set with several runs.

## Sources

- [S461] Zhang and others, "mixup: Beyond Empirical Risk Minimization", 2017
- [S462] Shorten and Khoshgoftaar, "A survey on Image Data Augmentation for Deep Learning", 2019
- [S463] Park and others, "SpecAugment", 2019
- [S464] *Dive into Deep Learning*, section 20.1, "Image Augmentation"
- [S465] Rajpurkar and others, "CheXNet", 2017
- [S466] Chawla, Bowyer, Hall and Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique", 2002
- [S467] torchvision 0.29, documentation of `transforms.v2`

The digit data are from Alpaydin and Kaynak, 1998 [S9]. Links and notes are in `sources.md`. The graphs are made by `images/topic-5-graphs.py`.
