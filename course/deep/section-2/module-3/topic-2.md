# Topic 2: Datasets and data loaders

## What you will learn

By the end of this topic you can:

- wrap your data in a `Dataset`, and write your own
- let a `DataLoader` mix the examples and hand them out in batches
- choose the settings of a loader and say what each one changes
- split data into training, validation and test sets without letting information leak
- normalise inputs, and explain why training then becomes easier

**What you need first:** Topic 1 (tensors and autograd) and Module 2, Topic 3 (mini-batches and the learning rate).

## The idea in plain words

In Module 2 you cut your data into mini-batches yourself, with loops and index numbers. That is easy to get wrong, and you would write the same lines in every project. PyTorch splits the job between two helpers.

**An everyday comparison.** Think of a library with a librarian. The shelves hold the books, and each book has a number. You can ask for book 17 and get it. The librarian brings you a pile of eight books at a time, in a mixed order, until you have seen every book once. The shelves are the **dataset**. The librarian is the **data loader**.

**Where the comparison stops being true.** A library lends a book, so it is gone for a while. A dataset never runs empty. In the next round, all examples are there again.

The second half of this topic is about honesty. If you test a network on examples that it has already seen, the result says little. So we put some data aside and do not touch it. This sounds easy, and many published studies have still got it wrong.

## Formal definition

:::definition Dataset
A **dataset** in PyTorch is an object that returns one example for a given index, and that can report how many examples it has.
:::

:::definition Batch
A **batch** is a group of examples that is passed through the network together. The **batch size** is the number of examples in it.
:::

:::definition Epoch
An **epoch** is one complete pass through the training set.
:::

:::definition Training, validation and test set
The **training set** is used to learn the parameters. The **validation set** is used to choose between settings and models. The **test set** is used only to estimate how well the finished model works on new data.
:::

:::definition Data leakage
**Data leakage** happens when information that would not be available in real use reaches the model or the choices about it, so that the measured result is better than the truth.
:::

:::formula Normalisation (standardising)
**z = (x − μ) / σ**

- *x*: one value of a feature, for example the area of a cell
- μ ("mu"): the mean of this feature in the **training set**
- σ ("sigma"): the standard deviation of this feature in the training set, a measure of how widely its values spread
- *z*: the normalised value. In the training set, z has mean 0 and standard deviation 1
:::

:::formula Number of batches in one epoch
**batches = N / B, rounded up**

- *N*: number of examples
- *B*: batch size

If incomplete batches are dropped, round down instead.
:::

The definitions of the three sets follow the textbook *Deep Learning*, section 5.3 [S309]. Leakage and standardisation follow the scikit-learn guide [S313] [S314].

## How it works

### Dataset and DataLoader

A dataset must be able to do two things: tell its length, and give the example with number *i*. An example is usually a pair of an input and its label.

The data loader sits between the dataset and the training. In each epoch it makes a list of index numbers, mixes them if you want, cuts the list into batches, fetches the examples, and stacks them into tensors.

![Three boxes. The dataset holds the examples 0 to 8 in order. The data loader holds them in a mixed order, in three rows of three: 4 1 5, then 6 0 2, then 3 8 7. The training box receives the first row, 4 1 5.](images/topic-2-loader.svg)

*What to notice: each example appears once in the mixed order. Only the order and the grouping are new.*

If one example has shape (30,) and the batch size is 32, the loader returns inputs with shape (32, 30). The batch is always the first axis.

### Batching and shuffling

**Batch size.** Larger batches give a more exact estimate of the gradient, but four times as many examples do not make it four times as exact. Memory use grows with the batch size. Typical sizes lie between **32 and 256** [S310].

| Batch size | Steps in one epoch | Each step |
|---|---|---|
| Small, such as 8 | Many | Quick and noisy |
| Large, such as 512 | Few | Slow and steady |

**Shuffling.** Data is often stored in order: all healthy patients first, or all zeros before all ones. Then each batch shows the network only one kind of example. The gradient points towards "always say zero", then towards "always say one". Random batches avoid this [S310].

Here is what happens with real handwritten digits [S9]. The training data was sorted by digit. Both runs use the same data, the same starting values and the same number of steps.

![Line graph over 10 epochs. With shuffling, the share of right answers goes from about 69 percent to 93 percent after two epochs and ends near 95. Without shuffling it starts near 10 percent and reaches only about 71.](images/topic-2-shuffle.svg)

*What to notice: after ten epochs, the unshuffled run is still far behind the second epoch of the shuffled run.*

In this experiment, shuffling made the difference between **95%** and **71%** right answers. It costs one word: `shuffle=True`. For validation and test data the order does not matter, because nothing is learned there. So those loaders stay unshuffled.

### Training, validation and test sets

Why three sets, and not two? Suppose you try 50 settings and keep the one with the best result on the test set. Some setting will look good there by luck. You have now used the test set to make a choice, so its result is too optimistic. The validation set takes that role, and the test set stays clean.

![A bar divided into three parts for 569 examples: 342 for training, which learns the weights; 114 for validation, which guides choices; and 113 for the test, used once at the end.](images/topic-2-split.svg)

*What to notice: most of the data goes into training. The test part is about as large as the validation part, but it is opened only once.*

A common starting point is to give about 80% of the non-test data to training and 20% to validation [S309]. With very large datasets, a much smaller share is enough, because even 1% may be many thousands of examples.

**When a random split is wrong.** Imagine 10 photos of each patient. If you split the photos at random, almost every patient has photos in both sets. The network can then recognise the patient instead of the disease. Split by patient. In the same way, split sales data by date, because in real use you never know the future.

A survey found that leakage of several kinds had been reported in **17** research fields and affected at least **294** papers. Sharing patients between the sets is one of the kinds it lists [S311].

### Normalising inputs

In our breast cancer data, the mean area of the cell nuclei goes up to about **2,500**, while their mean smoothness stays below **0.2** [S312]. Remember from Module 2 that the slope for a weight contains the input as a factor. So the weight for the area gets a slope that is thousands of times larger than the weight for the smoothness. No single learning rate suits both.

Normalising gives each feature a mean of 0 and a standard deviation of 1. Then all slopes have a similar size.

![Two graphs of the validation loss over 30 epochs. Left, with raw inputs: the smallest rate hardly improves, the middle one jumps about, and the largest one swings between about 0.6 and 24. Right, with normalised inputs: the three rates 0.01, 0.1 and 1 all fall smoothly to low values.](images/topic-2-normalise.svg)

*What to notice: on the left, the rates are tiny and training is still slow or wild. On the right, rates from 0.01 to 1 all work.*

:::key The order of work
First split. Then calculate the mean and the standard deviation from the training set. Then use these same numbers for all three sets, and later for new data.
:::

Why only the training set? The validation and test sets stand for data that you do not have yet. If their values help to calculate the mean, a little information about them has leaked [S313].

## Examples

:::example 1. Simple: counting batches
A dataset has 100 examples and the batch size is 32. Then 100 / 32 = 3.125, rounded up to 4 batches. The first three hold 32 examples and the last holds 100 − 96 = 4. If the incomplete batch is dropped, there are 3 batches, and 4 examples are not used in this epoch.
:::

:::example 2. In between: normalising by hand
A feature has the training values 2, 4 and 6. The mean is 4. The distances from it are −2, 0 and 2. Their squares add up to 8. PyTorch divides by n − 1 = 2, so the variance is 4 and σ = 2. The normalised values are −1, 0 and 1. A new example with the value 10 becomes (10 − 4) / 2 = 3. New values may lie outside the range seen in training.
:::

:::example 3. In between: how many updates?
You have 50,000 pictures, a batch size of 100, and train for 20 epochs. One epoch has 500 steps, so the weights are updated 500 × 20 = 10,000 times.
:::

:::example 4. Realistic: splitting hospital data
You have 6,000 X-ray pictures of 2,000 patients. You mix the list of *patients* and give 1,200 patients to training, 400 to validation and 400 to the test. All pictures of a patient follow that patient. The number of pictures in each set is then only roughly 60:20:20, and that is fine.
:::

## Real-world use

:::realworld Medicine: a test in another hospital
A random split within one hospital shows how well the network works in that hospital. In one study, networks that read chest X-rays learned to recognise the hospital itself. In three of five comparisons they did worse on pictures from other hospitals [S6]. A strong test set therefore contains patients from a hospital that gave no training data.
:::

:::realworld Finance: never train on the future
A bank wants to predict which loans will not be paid back. It trains on loans from 2020 to 2022, validates on 2023 and tests on 2024. A random split would mix later years into training, and the result would look better than it can ever be in use.
:::

:::realworld Business: rare cases
If only 1 in 100 customers cancels, a small validation set may contain hardly any such customer. Teams often split so that each set has the same share of rare cases. This is called a **stratified split**.
:::

:::realworld Tech: more pictures than memory
A million photos do not fit into the memory of a normal computer. A dataset can keep only the list of file names and open a photo when its number is asked for. The training code does not notice the difference.
:::

## Code

### A ready-made dataset for tensors

```python
import torch
from torch.utils.data import TensorDataset, DataLoader

X = torch.arange(10.0).reshape(5, 2)
y = torch.tensor([0, 1, 0, 1, 1])
data = TensorDataset(X, y)
print("length:", len(data))
print("example 3:", data[3])
```

Output:

```text
length: 5
example 3: (tensor([6., 7.]), tensor(1))
```

`TensorDataset` takes tensors with the same first size. Example number 3 is a pair: row 3 of `X` and entry 3 of `y`.

### Writing your own dataset

For your own dataset you write a **class**. A class is a plan for objects that hold data and offer functions. A function inside a class is called a **method**, and its first argument, `self`, is the object itself. Three methods with fixed names are needed here:

- `__init__` runs once when the object is made. It stores what is needed.
- `__len__` runs when somebody calls `len(data)`.
- `__getitem__` runs when somebody writes `data[i]`.

```python
from torch.utils.data import Dataset

class SquaresDataset(Dataset):
    """Example number i is the pair (i, i squared)."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        x = torch.tensor([float(i)])
        return x, x ** 2

squares = SquaresDataset(6)
print(len(squares), squares[4])
```

Output:

```text
6 (tensor([4.]), tensor([16.]))
```

`class SquaresDataset(Dataset)` means that our class builds on the PyTorch class `Dataset`. Nothing is stored except the size, and each example is made when it is needed. With photos, `__getitem__` would open a file instead.

### A data loader and its settings

```python
torch.manual_seed(0)
loader = DataLoader(squares, batch_size=4, shuffle=True)
for epoch in range(2):
    for xb, yb in loader:
        print("epoch", epoch, "shape", tuple(xb.shape), "x:", xb.flatten().tolist())
```

Output:

```text
epoch 0 shape (4, 1) x: [0.0, 4.0, 3.0, 5.0]
epoch 0 shape (2, 1) x: [2.0, 1.0]
epoch 1 shape (4, 1) x: [2.0, 3.0, 1.0, 5.0]
epoch 1 shape (2, 1) x: [4.0, 0.0]
```

- `DataLoader` is not a list. You go through it with `for`, and each round gives one batch.
- `xb` has shape (4, 1): the loader stacked four examples along a new first axis.
- The last batch has only two examples, because 6 is not a multiple of 4.
- The second epoch has a different order.

**The main settings of `DataLoader`** [S308]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `batch_size` | Examples in one batch | `1` | Larger: fewer and steadier steps, more memory |
| `shuffle` | Mix again in each epoch? | `False` | `True` for training. Leave `False` for validation and test |
| `drop_last` | Leave out an incomplete last batch? | `False` | `True` makes all batches equal, but some examples are skipped in that epoch |
| `num_workers` | Extra processes that fetch data | `0`: the main program does it | Helps when loading is slow, for example with photos |
| `collate_fn` | Function that joins examples into a batch | Stacks them | Needed when the examples have different sizes |
| `generator` | Source of random numbers for mixing | The global one | Fixes the order without touching other random numbers |

Look at the effect of the first and third setting on 100 examples:

```python
hundred = SquaresDataset(100)
for size, drop in [(1, False), (32, False), (32, True), (100, False)]:
    loader = DataLoader(hundred, batch_size=size, drop_last=drop)
    sizes = [len(xb) for xb, yb in loader]
    print(f"batch_size={size:3d} drop_last={drop!s:5}  batches: {len(loader):3d}  last batch: {sizes[-1]:3d}  examples used: {sum(sizes)}")
```

Output:

```text
batch_size=  1 drop_last=False  batches: 100  last batch:   1  examples used: 100
batch_size= 32 drop_last=False  batches:   4  last batch:   4  examples used: 100
batch_size= 32 drop_last=True   batches:   3  last batch:  32  examples used: 96
batch_size=100 drop_last=False  batches:   1  last batch: 100  examples used: 100
```

Start with `num_workers=0`. If a graphics card waits for data, try 2 or 4. On Windows and macOS, and on Linux since Python 3.14, the new processes do not simply copy the running program. They load your script again. So the starting code must stand under `if __name__ == "__main__":`. The Python manual shows this pattern [S315].

### Three sets from one

The data describes cell nuclei from 569 breast tumours with 30 measurements each. The label is 0 for malignant (cancer) and 1 for benign (not cancer) [S312].

```python
from sklearn.datasets import load_breast_cancer
from torch.utils.data import random_split

cancer = load_breast_cancer()
X = torch.tensor(cancer.data, dtype=torch.float32)
y = torch.tensor(cancer.target, dtype=torch.float32)
print(X.shape, "malignant:", int((y == 0).sum()), "benign:", int((y == 1).sum()))

parts = random_split(TensorDataset(X, y), [0.6, 0.2, 0.2], generator=torch.Generator().manual_seed(0))
print("sizes:", [len(p) for p in parts])
train_i, val_i, test_i = [torch.tensor(p.indices) for p in parts]
for name, i in [("train", train_i), ("val", val_i), ("test", test_i)]:
    print(name, f"share of benign: {y[i].mean():.1%}")
```

Output:

```text
torch.Size([569, 30]) malignant: 212 benign: 357
sizes: [342, 114, 113]
train share of benign: 62.0%
val share of benign: 66.7%
test share of benign: 61.1%
```

`random_split` takes lengths or shares. If the shares do not work out exactly, it rounds down and gives the left-over examples to the first sets, one each [S308]. The generator with a fixed seed makes the same split each time, which you need for fair comparisons. Each part is a `Subset`: it holds the full dataset and a list of index numbers, `indices`, that says which examples belong to it.

The shares of benign cases differ by a few points. To make them equal, use the stratified split of scikit-learn:

```python
from sklearn.model_selection import train_test_split

rest, test = train_test_split(range(569), test_size=0.2, random_state=0, stratify=y)
train, val = train_test_split(rest, test_size=0.25, random_state=0, stratify=y[rest])
for name, i in [("train", train), ("val", val), ("test", test)]:
    print(name, len(i), f"share of benign: {y[i].mean():.1%}")
```

Output:

```text
train 341 share of benign: 62.8%
val 114 share of benign: 62.3%
test 114 share of benign: 63.2%
```

### Normalising without leaking

```python
mean = X[train_i].mean(dim=0)
std = X[train_i].std(dim=0)
Z = (X - mean) / std

print("raw:       ", [round(v, 3) for v in X[train_i][:, [3, 4]].mean(dim=0).tolist()])
print("train mean:", [round(abs(v), 3) for v in Z[train_i][:, [3, 4]].mean(dim=0).tolist()])
print("val mean:  ", [round(v, 3) for v in Z[val_i][:, [3, 4]].mean(dim=0).tolist()])
```

Output:

```text
raw:        [638.344, 0.096]
train mean: [0.0, 0.0]
val mean:   [0.038, 0.009]
```

Column 3 is the area and column 4 the smoothness. `mean` has shape (30,), one number for each feature, and broadcasting does the rest. The training set has mean 0. The validation set comes only close to 0, and that is right: it was not used for the calculation.

Now the effect on training. The next function trains one neuron with a sigmoid, using only what you know from Topic 1.

```python
import torch.nn.functional as F

def train_neuron(inputs, rate, epochs=30):
    torch.manual_seed(0)
    w = torch.zeros(30, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    loader = DataLoader(TensorDataset(inputs[train_i], y[train_i]), batch_size=32, shuffle=True)
    for epoch in range(epochs):
        for xb, yb in loader:
            loss = F.binary_cross_entropy_with_logits(xb @ w + b, yb)
            loss.backward()
            with torch.no_grad():
                w -= rate * w.grad
                b -= rate * b.grad
            w.grad = None
            b.grad = None
    with torch.no_grad():
        score = inputs[val_i] @ w + b
        loss = F.binary_cross_entropy_with_logits(score, y[val_i]).item()
        right = ((score > 0) == (y[val_i] == 1)).float().mean().item()
    return loss, right

for name, inputs, rates in [("raw", X, (1e-6, 1e-5, 1e-4, 1e-2)), ("normalised", Z, (0.01, 0.1, 1.0))]:
    for rate in rates:
        loss, right = train_neuron(inputs, rate)
        print(f"{name:10s} rate {rate:<8g} validation loss {loss:8.3f}  right {right:.1%}")
```

Output:

```text
raw        rate 1e-06    validation loss    0.542  right 89.5%
raw        rate 1e-05    validation loss    0.426  right 81.6%
raw        rate 0.0001   validation loss    9.398  right 36.0%
raw        rate 0.01     validation loss  518.255  right 43.9%
normalised rate 0.01     validation loss    0.147  right 97.4%
normalised rate 0.1      validation loss    0.062  right 98.2%
normalised rate 1        validation loss    0.034  right 99.1%
```

- `F.binary_cross_entropy_with_logits` is the cross-entropy for two classes from Module 2, Topic 1. "Logits" are scores before the sigmoid. The function applies the sigmoid itself.
- A score above 0 means a probability above 0.5, so the neuron says "benign".
- With raw inputs, no rate gives a loss close to those of the normalised inputs, and larger rates make training wild. A lucky last epoch can still give a fair share of right answers, so look at the loss as well.
- The picture above comes from a separate run with another order of the batches. With normalised inputs both runs agree closely. With raw inputs and the rate 0.0001, the last loss is about 1.2 there and 9.4 here. Such large differences are a sign of unstable training.

### Common errors and how to fix them

```python
TensorDataset(torch.ones(5, 2), torch.ones(4))  # error
```

Output:

```text
AssertionError: Size mismatch between tensors
```

There are five inputs but four labels. Check how the data was cut.

```python
class Broken(Dataset):
    def __getitem__(self, i):
        return torch.tensor(i)

DataLoader(Broken(), batch_size=2, shuffle=True)  # error
```

Output:

```text
TypeError: object of type 'Broken' has no len()
```

To mix the indices, the loader must know how many there are. Add `__len__`.

```python
texts = [torch.tensor([1, 2]), torch.tensor([3, 4, 5])]
next(iter(DataLoader(texts, batch_size=2)))  # error
```

Output:

```text
RuntimeError: stack expects each tensor to be equal size, but got [2] at entry 0 and [3] at entry 1
```

Tensors of different lengths cannot be stacked. Fill the short ones up with a `collate_fn`. (`next(iter(loader))` fetches just the first batch, which is handy for a quick look.)

```python
def fill_up(examples):
    return torch.nn.utils.rnn.pad_sequence(examples, batch_first=True, padding_value=0)

print(next(iter(DataLoader(texts, batch_size=2, collate_fn=fill_up))))
```

Output:

```text
tensor([[1, 2, 0],
        [3, 4, 5]])
```

```python
random_split(range(10), [7, 2])  # error
```

Output:

```text
ValueError: Sum of input lengths does not equal the length of the input dataset!
```

Lengths must add up to the size of the dataset, here 10. Shares must add up to 1.

### Practice examples

**Practice 1.** Check that a shuffled loader gives every example exactly once.

```python
seen = torch.cat([xb.flatten() for xb, yb in DataLoader(hundred, batch_size=7, shuffle=True)])
print(len(seen), torch.equal(seen.sort().values, torch.arange(100.0)))
```

Output:

```text
100 True
```

**Practice 2.** Write a dataset that turns a time series into pairs: three values and the next one.

```python
class Windows(Dataset):
    def __init__(self, series, width):
        self.series, self.width = series, width

    def __len__(self):
        return len(self.series) - self.width

    def __getitem__(self, i):
        return self.series[i:i + self.width], self.series[i + self.width]

windows = Windows(torch.tensor([10, 12, 15, 11, 14, 18]), width=3)
print(len(windows), windows[0], windows[2])
```

Output:

```text
3 (tensor([10, 12, 15]), tensor(11)) (tensor([15, 11, 14]), tensor(18))
```

**Practice 3.** Split by patient. Ten pictures belong to five patients, and no patient may be in both sets.

```python
patient = torch.tensor([0, 0, 1, 1, 1, 2, 3, 3, 4, 4])
order = torch.randperm(5, generator=torch.Generator().manual_seed(1))
test_patients = order[:2]
in_test = torch.isin(patient, test_patients)
print("test patients:", sorted(test_patients.tolist()))
print("test pictures:", in_test.nonzero().flatten().tolist())
print("shared patients:", set(patient[in_test].tolist()) & set(patient[~in_test].tolist()))
```

Output:

```text
test patients: [0, 4]
test pictures: [0, 1, 8, 9]
shared patients: set()
```

**Practice 4.** Show that sorted data without shuffling gives one-sided batches.

```python
labels = torch.tensor([0] * 50 + [1] * 50)
torch.manual_seed(0)
for mix in (False, True):
    print("shuffle", mix, [int(b.sum()) for b in DataLoader(labels, batch_size=20, shuffle=mix)])
```

Output:

```text
shuffle False [0, 0, 10, 20, 20]
shuffle True [11, 10, 12, 6, 11]
```

Each number counts the ones among 20 labels. A fair batch would have about 10.

**Practice 5.** A feature that never changes has a standard deviation of 0. What happens, and how can you avoid it?

```python
A = torch.tensor([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
print((A - A.mean(dim=0)) / A.std(dim=0))
print((A - A.mean(dim=0)) / A.std(dim=0).clamp(min=1e-8))
```

Output:

```text
tensor([[-1., nan],
        [ 0., nan],
        [ 1., nan]])
tensor([[-1.,  0.],
        [ 0.,  0.],
        [ 1.,  0.]])
```

`nan` means "not a number": it is 0 divided by 0. One `nan` spoils the whole network. `clamp(min=…)` replaces values that are too small.

## Common mistakes

:::warning Forgetting `shuffle=True` for training
The default is `False`. With sorted data, training becomes slow and swings from class to class, and there is no error message.
:::

:::warning Normalising before splitting
Then the mean contains information from the test set. Split first.
:::

:::warning Giving each set its own mean
If the test set uses its own mean and spread, the same patient gets different numbers than in training. Use the numbers of the training set everywhere.
:::

:::warning Testing again and again
Each look at the test set followed by a change turns it into a second validation set. Decide with the validation set, and test once.
:::

:::warning Splitting related examples at random
Several pictures of one patient, or neighbouring days of one series, are not independent. Split by patient or by time.
:::

## Key points

:::key Two helpers, two jobs
The `Dataset` gives one example for one index. The `DataLoader` mixes, groups and stacks.
:::

:::key Shuffle the training set only
Validation and test sets need no mixing, because nothing is learned there.
:::

:::key Three sets, three jobs
Training learns the weights, validation guides choices, and the test gives the final, honest number.
:::

:::key Normalise with training numbers
z = (x − μ) / σ, with μ and σ from the training set, for all data.
:::

:::key Check one batch
Before training, fetch one batch and print its shapes, its smallest and largest value, and a few labels.
:::

## Exam practice

**Short questions**

1. *What does a dataset need to offer so that a data loader can shuffle it, and what does the loader add?* (3 marks)

   **Model answer:** It needs `__getitem__`, which returns the example with a given index, and `__len__`, which gives the number of examples. The loader mixes the indices, groups them into batches and stacks the examples into tensors.

2. *A training set has 1,050 examples and the batch size is 100. How many steps has one epoch with `drop_last=False` and with `drop_last=True`?* (2 marks)

   **Model answer:** 1,050 / 100 = 10.5. With `False`, it is 11 steps, and the last batch has 50 examples. With `True`, it is 10 steps.

3. *Why does the validation loader need no shuffling?* (2 marks)

   **Model answer:** No weights are changed during validation. The result over all examples is the same in any order.

4. *The training values of a feature are 1, 3 and 5. Normalise the validation value 7. Use n − 1 for the variance.* (3 marks)

   **Model answer:** The mean is 3. The squared distances are 4, 0 and 4, and their sum is 8. Divided by 2, the variance is 4, so σ = 2. The normalised value is (7 − 3) / 2 = 2.

**Long questions**

5. *A student normalises all 1,000 X-ray pictures of 200 patients, splits the pictures at random into 80% training and 20% test, tries 30 settings and reports the best test result: 97%. Name three mistakes and correct them.* (9 marks)

   **Model answer:** First, the pictures were normalised before splitting, so the mean and spread contain information from the test pictures. The student should split first and use only the training pictures for these numbers. Second, the split was by picture. With about five pictures for each patient, most patients are in both sets, and the network can recognise them. The split must be by patient. Third, the test set was used to choose among 30 settings, so 97% is too optimistic. A validation set, again with its own patients, should guide the choice, and the test set should be used once at the end. The corrected result will probably be lower, but it can be trusted more.

6. *Explain why normalised inputs make gradient descent easier. Use a neuron with two inputs, one near 1,000 and one near 0.1.* (8 marks)

   **Model answer:** For one neuron, the slope for each weight is the slope for the weighted sum times the input. If the inputs are 1,000 and 0.1, the two slopes differ by a factor of 10,000. A learning rate that is small enough for the first weight hardly moves the second. A rate that suits the second makes the first jump over its goal, and the loss swings or grows. After normalising, both inputs have mean 0 and standard deviation 1. Their slopes have a similar size, and one learning rate suits both. The rate can also be larger, so that fewer steps are needed. In the lesson, rates from 0.01 to 1 worked with normalised inputs, while raw inputs needed about 0.00001 and still ended with a higher loss.

## Sources

- [S6] Zech and others, chest X-rays from several hospitals, 2018
- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S308] PyTorch 2.16, documentation text of `torch.utils.data`
- [S309] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 5
- [S310] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 8
- [S311] Kapoor and Narayanan, data leakage in science, 2023
- [S312] Wolberg and others, Breast Cancer Wisconsin (Diagnostic), 1993
- [S313] scikit-learn user guide, "Common pitfalls and recommended practices"
- [S314] scikit-learn user guide, "Preprocessing data"
- [S315] Python manual, `multiprocessing`

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
