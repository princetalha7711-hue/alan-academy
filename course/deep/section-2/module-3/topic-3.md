# Topic 3: Models and the training loop

## What you will learn

By the end of this topic you can:

- build a network as an `nn.Module` and count its parameters
- write the five steps of training from memory, and say what breaks if one is missing
- switch between training mode and evaluation mode at the right moments
- save a trained network and load it again, safely
- write a training script that works for more than one dataset

**What you need first:** Topics 1 and 2, and Module 2, Topic 5 (the training loop from scratch).

## The idea in plain words

You already know every part of training: forward pass, loss, gradients, update. In Module 2 you wrote all of it yourself. In PyTorch, ready-made parts do the routine work:

- a **module** holds the weights and does the forward pass
- a **loss function** measures the error
- an **optimiser** changes the weights

**An everyday comparison.** Think of a cook who improves a soup. The soup is cooked (forward pass) and a guest rates it (loss). The cook works out which ingredient caused the problem (backward pass), and changes the recipe a little (update). Then it all starts again. The recipe book is the model: it holds all amounts, and it can be copied and given to somebody else.

**Where the comparison stops being true.** A cook changes one or two ingredients at a time and uses experience. The optimiser changes thousands of numbers at once, and it knows nothing about soup. It only follows the slopes.

## Formal definition

:::definition Module
A **module** is an object that holds parameters and possibly other modules, and that defines a forward calculation from inputs to outputs. A single layer is a module, and so is a whole network.
:::

:::definition Optimiser
An **optimiser** is an object that holds a list of parameters and changes them by a fixed rule, using their gradients.
:::

:::definition Training mode and evaluation mode
**Training mode** and **evaluation mode** are two states of a module. Some layers calculate differently in the two states. The mode does not decide whether gradients are recorded.
:::

:::definition state_dict
The **state_dict** of a module is a dictionary that maps the name of each parameter, and of each other stored tensor, to its values.
:::

:::formula One step of plain gradient descent
**θ ← θ − η · g**

- θ ("theta"): a parameter, for example one weight matrix
- η ("eta"): the learning rate
- *g*: the gradient of the loss for this parameter, from the current batch
- ←: "is replaced by"
:::

The definitions follow the PyTorch documentation [S316] [S318] and *Dive into Deep Learning*, section 5.1 [S321].

## How it works

### nn.Module

`nn` is the part of PyTorch with ready-made building blocks. The most important one here is `nn.Linear(64, 32)`: a layer with 64 inputs and 32 outputs. It creates its own weights and biases, fills them with small random numbers, and marks them for autograd.

To make a network of your own, you write a class that builds on `nn.Module`. It needs two methods:

- `__init__` creates the layers and stores them in the object
- `forward` says how the input travels through them

When you store a layer with `self.hidden = …`, PyTorch notes it down. So the network is a tree, and PyTorch can find every parameter in it.

![A tree. At the top is DigitNet, your nn.Module. Below are three parts: hidden, nn.Linear(64, 32), with 2,048 weights and 32 biases; relu, nn.ReLU(), with no parameters; and output, nn.Linear(32, 10), with 320 weights and 10 biases. Together 2,410 numbers.](images/topic-3-tree.svg)

*What to notice: only the two linear layers hold parameters. The weight of a layer from 64 to 32 has the shape (32, 64), outputs first.*

Let us check the count by hand. The first layer has 64 × 32 + 32 = 2,080 numbers. The second has 32 × 10 + 10 = 330. The sum is **2,410**.

Why are outputs first in the weight's shape? PyTorch calculates y = x·**W**ᵀ + b [S316]. Each row of **W** then belongs to one neuron of the layer.

### The five steps of training

![A circle of five boxes with arrows. 1, predict: scores = model(xb). 2, measure: loss = loss_fn(...). 3, clear: zero_grad(). 4, backward: loss.backward(). 5, update: optimiser.step(). In the middle: repeat for every batch.](images/topic-3-steps.svg)

*What to notice: clearing comes before the backward pass, and the update comes after it.*

| Step | Code | If you forget it |
|---|---|---|
| 1. Predict | `scores = model(xb)` | There is nothing to measure |
| 2. Measure | `loss = loss_fn(scores, yb)` | There is nothing to improve |
| 3. Clear | `optimiser.zero_grad()` | Old gradients are added to new ones. No error message |
| 4. Backward | `loss.backward()` | There are no gradients, so nothing is learned. No error message |
| 5. Update | `optimiser.step()` | The weights never change. No error message |

Three of the five mistakes are silent. That is why you should always look at the loss while training.

You may also clear at the very start of the step, or after the update. What counts is that it happens between one update and the next backward pass.

**One step by hand.** A model has one weight w = 0.5 and one bias b = 0. The input is 2, the target is 3, the loss is the squared error and the learning rate is 0.05.

| Step | Calculation |
|---|---|
| Predict | 0.5 × 2 + 0 = 1 |
| Measure | (1 − 3)² = 4 |
| Backward | slope for w: 2 × (1 − 3) × 2 = −8; slope for b: 2 × (1 − 3) = −4 |
| Update | w = 0.5 + 0.05 × 8 = **0.9**; b = 0 + 0.05 × 4 = **0.2** |
| Predict again | 0.9 × 2 + 0.2 = 2, so the loss is now 1 |

### Training and evaluation mode

Some layers behave differently during training. The first one you will meet is **dropout**. While training, it sets a random part of the values to 0. This can help a network to work better on new data, as Module 4 explains. When you use the network, you want all its values, so dropout must be off.

You switch by hand:

- `model.train()` before training
- `model.eval()` before validation, testing and real use

The next graph shows one digit that went 200 times through the same trained network with dropout.

![Two histograms of the largest probability in 200 runs with the same digit. In training mode the values are spread from about 0.2 to 0.95. In evaluation mode all 200 runs give the same value, about 0.75.](images/topic-3-modes.svg)

*What to notice: the network and the digit are the same on both sides. Only the mode differs.*

:::key Two switches, two jobs
`model.eval()` changes how layers calculate. `torch.no_grad()` stops the recording of gradients. For validation you need the first, and you also want the second, because it saves memory.
:::

`eval()` alone does not switch off gradients [S304].

### Saving and loading

A trained network is worth keeping. PyTorch can store the whole object, but its documentation recommends that you save only the `state_dict`, for compatibility [S320]. To load it, you first build the same network, then fill in the saved values.

:::warning Files can contain harmful code
Loading a file from an unknown source can be dangerous. Since version 2.6, `torch.load` uses `weights_only=True`, which accepts little more than tensors and simple Python data. That lowers the risk, but does not remove it. Load only files that you trust [S319] [S320].
:::

Also save what belongs to the network but is not a weight: the layer sizes, and the mean and standard deviation of the inputs. Without them, the weights are of little use.

## Examples

:::example 1. Simple: counting parameters
A network goes from 10 inputs to 5 hidden neurons to 2 outputs. The first layer has 10 × 5 + 5 = 55 parameters. The second has 5 × 2 + 2 = 12. Together there are 67.
:::

:::example 2. In between: is the first loss sensible?
A new network for 10 classes knows nothing, so it gives each class a probability of about 1/10. The cross-entropy is then −ln(1/10) = ln 10 ≈ 2.30. If your first loss is 2.3, all is well. If it is 25, something is wrong, perhaps the inputs are not normalised.
:::

:::example 3. In between: which epoch to keep?
The validation loss after five epochs is 0.90, 0.60, 0.45, 0.47 and 0.52. The best epoch is the third. If you save the weights each time the validation loss reaches a new low, you will have the weights of epoch 3 at the end.
:::

:::example 4. Realistic: reading digits
There are 1,797 pictures with 64 pixels each. We use 60% for training, 20% for validation and 20% for the test. A network with 32 hidden neurons trains for 40 epochs. It gets about 96% of the validation digits right. The code below does this from start to end.
:::

## Real-world use

:::realworld Medicine: evaluation mode matters for patients
Suppose a network with dropout reads scans, and somebody forgets `model.eval()`. The same scan could get a different answer each time. A simple safety check is to send one scan through twice and compare the two answers.
:::

:::realworld Finance: proving which model decided
A bank may have to explain a decision from two years ago. So it keeps for each model the file with the weights, the settings, the code version and the test results. A saved file with a clear name is the start of such a record.
:::

:::realworld Business: training that survives a power cut
Long training runs cost money. Teams save a **checkpoint** at fixed times: the weights, the state of the optimiser and the number of the epoch. After a crash, they go on from the last checkpoint instead of starting again.
:::

:::realworld Tech: one script, many experiments
Engineers rarely write a new training loop for each idea. They keep one tested script and change its settings from outside. Then two results differ only because of the settings, not because of two different scripts. The small project at the end of the Code section builds such a script.
:::

## Code

### The data

```python
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits

digits = load_digits()
X = torch.tensor(digits.data, dtype=torch.float32) / 16
y = torch.tensor(digits.target)
order = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
train_i, val_i, test_i = order[:1077], order[1077:1437], order[1437:]
print(X.shape, y.dtype, len(train_i), len(val_i), len(test_i))
```

Output:

```text
torch.Size([1797, 64]) torch.int64 1077 360 360
```

The pixels go from 0 to 16 [S9]. Dividing by 16 brings them between 0 and 1, which is a simple form of normalising. The labels must stay `int64`, because they are class numbers.

### A network as a class

```python
class DigitNet(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__()
        self.hidden = nn.Linear(64, hidden_size)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_size, 10)

    def forward(self, x):
        return self.output(self.relu(self.hidden(x)))

torch.manual_seed(0)
model = DigitNet()
print(model)
for name, p in model.named_parameters():
    print(f"{name:14s} {tuple(p.shape)}  {p.numel()}")
print("total:", sum(p.numel() for p in model.parameters()))
```

Output:

```text
DigitNet(
  (hidden): Linear(in_features=64, out_features=32, bias=True)
  (relu): ReLU()
  (output): Linear(in_features=32, out_features=10, bias=True)
)
hidden.weight  (32, 64)  2048
hidden.bias    (32,)  32
output.weight  (10, 32)  320
output.bias    (10,)  10
total: 2410
```

- `super().__init__()` prepares the object. It must come before the first layer is stored.
- `forward` returns ten raw scores, called **logits**. There is no softmax here, because the loss function does it.
- `numel()` is the number of entries. The total agrees with our count by hand.

Now use it:

```python
xb, yb = X[train_i[:5]], y[train_i[:5]]
scores = model(xb)
print("scores:", tuple(scores.shape))
print("first loss:", round(nn.CrossEntropyLoss()(scores, yb).item(), 2))
```

Output:

```text
scores: (5, 10)
first loss: 2.34
```

Write `model(xb)`, not `model.forward(xb)`. The first form also runs extra functions that may be attached to the model [S321]. The first loss is near ln 10 ≈ 2.30, as expected.

For a simple chain of layers there is a shorter way, `nn.Sequential`:

```python
torch.manual_seed(0)
short = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
print("same scores:", torch.equal(short(xb), scores))
```

Output:

```text
same scores: True
```

**The settings of `nn.Linear`** [S316]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `in_features` | Numbers coming in for each example | It must be given | It must match the last size of the input |
| `out_features` | Number of neurons | It must be given | More neurons, more parameters |
| `bias` | Add a bias for each neuron? | `True` | `False` removes `out_features` parameters |

### The loss and the optimiser

`nn.CrossEntropyLoss` takes raw scores with shape (batch, classes) and class numbers with shape (batch,). It applies the softmax itself [S317].

```python
scores = torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.0, 3.0]])
labels = torch.tensor([0, 1])
for reduction in ("none", "mean", "sum"):
    print(f"{reduction:5s}", nn.CrossEntropyLoss(reduction=reduction)(scores, labels))
```

Output:

```text
none  tensor([0.2395, 2.1698])
mean  tensor(1.2047)
sum   tensor(2.4094)
```

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `reduction` | How the losses of a batch are combined | `"mean"` | With `"sum"`, the gradient grows with the batch size |
| `weight` | One weight for each class | None | A class with a larger weight counts more. Useful for rare classes |
| `label_smoothing` | Softens the target | `0.0` | Explained in Module 4 |

`torch.optim.SGD(model.parameters(), lr=0.1)` is plain gradient descent. Its most important setting is `lr`, the learning rate, which is 0.001 if you do not choose one [S318]. Topic 4 explains the other settings and other optimisers.

### The hand example, checked

```python
tiny = nn.Linear(1, 1)
with torch.no_grad():
    tiny.weight.fill_(0.5)
    tiny.bias.fill_(0.0)
optimiser = torch.optim.SGD(tiny.parameters(), lr=0.05)
loss = nn.MSELoss()(tiny(torch.tensor([[2.0]])), torch.tensor([[3.0]]))
optimiser.zero_grad()
loss.backward()
optimiser.step()
print("loss:", loss.item(), "new w:", round(tiny.weight.item(), 4), "new b:", round(tiny.bias.item(), 4))
```

Output:

```text
loss: 4.0 new w: 0.9 new b: 0.2
```

### The training loop

We write two functions: one that trains for one epoch, and one that only measures.

```python
def train_one_epoch(model, loader, loss_fn, optimiser):
    model.train()
    for xb, yb in loader:
        scores = model(xb)            # 1. predict
        loss = loss_fn(scores, yb)    # 2. measure
        optimiser.zero_grad()         # 3. clear
        loss.backward()               # 4. backward
        optimiser.step()              # 5. update

@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total, right, count = 0.0, 0, 0
    for xb, yb in loader:
        scores = model(xb)
        total += loss_fn(scores, yb).item() * len(xb)
        right += (scores.argmax(dim=1) == yb).sum().item()
        count += len(xb)
    return total / count, right / count
```

- `@torch.no_grad()` above a function switches recording off for the whole function.
- `* len(xb)` weights each batch by its size. Otherwise a small last batch would count too much.
- `argmax(dim=1)` picks the class with the highest score for each example.

```python
train_loader = DataLoader(TensorDataset(X[train_i], y[train_i]), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X[val_i], y[val_i]), batch_size=256)
loss_fn = nn.CrossEntropyLoss()

torch.manual_seed(0)
model = DigitNet()
optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
for epoch in range(1, 41):
    train_one_epoch(model, train_loader, loss_fn, optimiser)
    if epoch in (1, 2, 5, 10, 20, 40):
        train_loss, _ = evaluate(model, train_loader, loss_fn)
        val_loss, val_right = evaluate(model, val_loader, loss_fn)
        print(f"epoch {epoch:2d}  training loss {train_loss:.3f}  validation loss {val_loss:.3f}  right {val_right:.1%}")
```

Output:

```text
epoch  1  training loss 2.152  validation loss 2.157  right 40.6%
epoch  2  training loss 1.841  validation loss 1.863  right 67.2%
epoch  5  training loss 0.640  validation loss 0.697  right 86.7%
epoch 10  training loss 0.278  validation loss 0.358  right 89.7%
epoch 20  training loss 0.150  validation loss 0.214  right 93.3%
epoch 40  training loss 0.082  validation loss 0.160  right 95.8%
```

![Two graphs over 40 epochs. Left: the training loss and the validation loss both fall from about 2.2, quickly in the first ten epochs. At the end the training loss is about 0.08 and the validation loss about 0.15. Right: the share of right validation answers rises from about 41 percent to about 96 percent.](images/topic-3-curves.svg)

*What to notice: most of the learning happens in the first ten epochs. Later, a small gap opens between the two loss curves.*

### The effect of two settings

```python
for hidden, rate in [(32, 0.001), (32, 0.1), (32, 10.0), (2, 0.1), (128, 0.1)]:
    torch.manual_seed(0)
    m = DigitNet(hidden)
    opt = torch.optim.SGD(m.parameters(), lr=rate)
    for epoch in range(15):
        train_one_epoch(m, train_loader, loss_fn, opt)
    val_loss, val_right = evaluate(m, val_loader, loss_fn)
    print(f"hidden {hidden:3d}  rate {rate:<6g} validation loss {val_loss:6.3f}  right {val_right:.1%}")
```

Output:

```text
hidden  32  rate 0.001  validation loss  2.301  right 9.4%
hidden  32  rate 0.1    validation loss  0.258  right 93.1%
hidden  32  rate 10     validation loss  2.508  right 9.7%
hidden   2  rate 0.1    validation loss  1.836  right 23.1%
hidden 128  rate 0.1    validation loss  0.230  right 93.3%
```

The rate 0.001 is too small for 15 epochs, and 10 is far too large. Two hidden neurons are too few to keep ten digits apart. Going from 32 to 128 neurons changes little.

### Seeing the two modes

```python
torch.manual_seed(0)
drop = nn.Dropout(p=0.5)
v = torch.ones(8)
drop.train()
print("training:  ", drop(v).tolist())
drop.eval()
print("evaluation:", drop(v).tolist())
```

Output:

```text
training:   [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
evaluation: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

In training mode about half the values become 0, and the others are doubled, so that the average stays about the same [S316]. In evaluation mode nothing changes.

### Saving and loading a model

```python
torch.save({"hidden_size": 32, "weights": model.state_dict()}, "digits.pt")

saved = torch.load("digits.pt", map_location="cpu")
again = DigitNet(saved["hidden_size"])
print(again.load_state_dict(saved["weights"]))
again.eval()
print("same result:", evaluate(again, val_loader, loss_fn) == evaluate(model, val_loader, loss_fn))
```

Output:

```text
<All keys matched successfully>
same result: True
```

| Function and setting | Meaning | Default |
|---|---|---|
| `torch.load`, `map_location` | On which device the tensors should land | The device they were saved from |
| `torch.load`, `weights_only` | Accept only tensors and simple data | `True` |
| `load_state_dict`, `strict` | Must all the names match? | `True` |

Use `map_location="cpu"` when a model was trained on a graphics card and your computer has none [S319].

:::warning state_dict does not copy
`best = model.state_dict()` only points to the living weights. After the next step, `best` has changed too. Use `copy.deepcopy(model.state_dict())`, or save to a file.
:::

### Common errors and how to fix them

```python
class Forgot(nn.Module):
    def __init__(self):
        self.layer = nn.Linear(2, 2)

Forgot()  # error
```

Output:

```text
AttributeError: cannot assign module before Module.__init__() call
```

The line `super().__init__()` is missing.

```python
model(torch.ones(5, 8, 8))  # error
```

Output:

```text
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (40x8 and 64x32)
```

The layer wants 64 numbers in the last axis. Flatten the pictures first: `x.reshape(len(x), 64)`.

```python
loss_fn(model(xb), yb.float())  # error
```

Output:

```text
RuntimeError: expected target dtype to be Long or Byte, but got Float
```

Class numbers must be whole numbers. Leave out `.float()`.

```python
DigitNet(16).load_state_dict(saved["weights"])  # error
```

Output:

```text
RuntimeError: Error(s) in loading state_dict for DigitNet:
	size mismatch for hidden.weight: copying a param with shape torch.Size([32, 64]) from checkpoint, the shape in current model is torch.Size([16, 64]).
	size mismatch for hidden.bias: copying a param with shape torch.Size([32]) from checkpoint, the shape in current model is torch.Size([16]).
	size mismatch for output.weight: copying a param with shape torch.Size([10, 32]) from checkpoint, the shape in current model is torch.Size([10, 16]).
```

The new network has another size than the saved one. That is why we saved `hidden_size` as well.

One mistake gives no error at all. Layers in a normal Python list are not found:

```python
class Hidden(nn.Module):
    def __init__(self, box):
        super().__init__()
        self.layers = box([nn.Linear(4, 4), nn.Linear(4, 4)])

for box in (list, nn.ModuleList):
    print(box.__name__, "->", sum(p.numel() for p in Hidden(box).parameters()), "parameters found")
```

Output:

```text
list -> 0 parameters found
ModuleList -> 40 parameters found
```

With a plain list, the optimiser would never see these layers. Use `nn.ModuleList`.

### Practice examples

**Practice 1.** Count the parameters of a network 30 → 16 → 16 → 2 by hand, then check. By hand: 496 + 272 + 34 = 802.

```python
net = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))
print(sum(p.numel() for p in net.parameters()))
```

Output:

```text
802
```

**Practice 2.** Before a long run, test whether the network can learn 20 examples by heart. If it cannot, there is a bug.

```python
torch.manual_seed(1)
m = DigitNet()
opt = torch.optim.SGD(m.parameters(), lr=0.5)
few = DataLoader(TensorDataset(X[:20], y[:20]), batch_size=20)
for _ in range(300):
    train_one_epoch(m, few, loss_fn, opt)
print("loss and share right:", [round(v, 3) for v in evaluate(m, few, loss_fn)])
```

Output:

```text
loss and share right: [0.004, 1.0]
```

**Practice 3.** Leave out `zero_grad` and compare.

```python
for clear in (True, False):
    torch.manual_seed(0)
    m = DigitNet()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    for epoch in range(5):
        for xb, yb in train_loader:
            if clear:
                opt.zero_grad()
            loss_fn(m(xb), yb).backward()
            opt.step()
    print("clear:", clear, "right:", f"{evaluate(m, val_loader, loss_fn)[1]:.1%}")
```

Output:

```text
clear: True right: 86.9%
clear: False right: 62.2%
```

**Practice 4.** Show the three most confident mistakes on the validation set.

```python
with torch.no_grad():
    p = torch.softmax(model(X[val_i]), dim=1)
sure, guess = p.max(dim=1)
wrong = (guess != y[val_i]).nonzero().flatten()
for k in wrong[sure[wrong].argsort(descending=True)][:3]:
    print(f"true {y[val_i][k].item()}  guess {guess[k].item()}  probability {sure[k].item():.0%}")
```

Output:

```text
true 8  guess 1  probability 89%
true 3  guess 5  probability 88%
true 9  guess 5  probability 88%
```

### Small project: a reusable training script

**Task.** Write one script that trains a classifier on any table of numbers with class labels. It must work for the digits *and* for the breast cancer data without any change in the code, only with other settings.

**Your script should:**

1. take its settings from outside: data, hidden size, learning rate, batch size, epochs, seed, output file
2. split the data 60 : 20 : 20 and normalise with numbers from the training set only
3. train with the five steps and check the validation loss after each epoch
4. save the best weights so far, together with all that is needed to use them
5. load the best weights at the end, and measure once on the test set

**Hints**

- Take the number of inputs from `X.shape[1]` and the number of classes from the largest label plus 1.
- Some pixels of the digits are always 0. Protect the division from a standard deviation of 0 (Topic 2, Practice 5). Others are nearly always 0, so a rare 1 becomes a huge normalised value. `clamp(-10, 10)` limits such values.
- `argparse` from Python's standard library reads settings from the command line.
- To test a script, train twice with the same seed. The results must be equal.

**A solution.** Try it yourself first. Save the code as `train.py`.

```python
import argparse
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits, load_breast_cancer

DATA = {"digits": load_digits, "cancer": load_breast_cancer}

def make_model(inputs, hidden, classes):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, classes))

def load_data(name, batch_size, seed):
    raw = DATA[name]()
    X = torch.tensor(raw.data, dtype=torch.float32)
    y = torch.tensor(raw.target, dtype=torch.int64)
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    a, b = int(0.6 * len(X)), int(0.8 * len(X))
    parts = order[:a], order[a:b], order[b:]
    mean = X[parts[0]].mean(dim=0)
    std = X[parts[0]].std(dim=0).clamp(min=1e-6)
    X = ((X - mean) / std).clamp(-10, 10)
    loaders = [DataLoader(TensorDataset(X[i], y[i]), batch_size, shuffle=(k == 0)) for k, i in enumerate(parts)]
    return loaders, mean, std, X.shape[1], int(y.max()) + 1

def run_epoch(model, loader, optimiser=None):
    """Trains if an optimiser is given, otherwise only measures."""
    training = optimiser is not None
    model.train(training)
    total, right, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            scores = model(xb)
            loss = nn.functional.cross_entropy(scores, yb)
            if training:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total += loss.item() * len(xb)
            right += (scores.argmax(dim=1) == yb).sum().item()
            count += len(xb)
    return total / count, right / count

def main(words=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=DATA, default="digits")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="best.pt")
    s = p.parse_args(words)

    torch.manual_seed(s.seed)
    (train, val, test), mean, std, inputs, classes = load_data(s.data, s.batch_size, s.seed)
    sizes = (inputs, s.hidden, classes)
    model = make_model(*sizes)
    optimiser = torch.optim.SGD(model.parameters(), lr=s.lr)

    best = float("inf")
    for epoch in range(1, s.epochs + 1):
        run_epoch(model, train, optimiser)
        val_loss, val_right = run_epoch(model, val)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save({"sizes": sizes, "weights": model.state_dict(), "mean": mean, "std": std,
                        "epoch": epoch, "settings": vars(s)}, s.out)

    saved = torch.load(s.out)
    model = make_model(*saved["sizes"])
    model.load_state_dict(saved["weights"])
    test_loss, test_right = run_epoch(model, test)
    print(f"{s.data}: best epoch {best_epoch}, validation loss {best:.3f}, test {test_right:.1%} right")
    return best, test_right
```

`parse_args(None)` reads the words from the command line, and `parse_args([...])` reads them from a list. `vars(s)` turns the settings into a dictionary, so that they can be saved.

Outside a lesson, the last two lines of the file are:

```text
if __name__ == "__main__":
    main()
```

Then you run it in a terminal, for example with `python train.py --data cancer --hidden 16 --epochs 40`. Here we call `main` directly with the same words:

```python
first = main(["--data", "digits"])
second = main(["--data", "cancer", "--hidden", "16", "--epochs", "40"])
```

Output:

```text
digits: best epoch 30, validation loss 0.118, test 95.0% right
cancer: best epoch 40, validation loss 0.054, test 96.5% right
```

**Checking it.** A script is finished when a test says so, not when it runs.

```python
assert main(["--data", "digits"]) == first, "same seed, but another result"
assert first[1] > 0.9 and second[1] > 0.9, "too many mistakes"

saved = torch.load("best.pt")
assert saved["sizes"] == (64, 32, 10)
model = make_model(*saved["sizes"])
model.load_state_dict(saved["weights"])
raw = torch.tensor(load_digits().data[:200], dtype=torch.float32)
ready = ((raw - saved["mean"]) / saved["std"]).clamp(-10, 10)
guess = model(ready).argmax(dim=1)
assert (guess == torch.tensor(load_digits().target[:200])).float().mean() > 0.9
print("all checks passed")
```

Output:

```text
digits: best epoch 30, validation loss 0.118, test 95.0% right
all checks passed
```

**How to judge your own version.** It should pass the same four kinds of check: equal results for equal seeds, a sensible score on both datasets, a file that holds all that is needed, and a test set that is used only once, after the last choice.

## Common mistakes

:::warning Softmax before the loss
`nn.CrossEntropyLoss` expects raw scores. With a softmax in the network, softmax is applied twice. The code runs, but training is slower and the loss cannot come near 0.
:::

:::warning Forgetting `model.eval()`
With dropout, the results then change by chance. And after validation, do not forget to go back with `model.train()`.
:::

:::warning Building the optimiser for another model
If you create a new model but keep the old optimiser, it changes the old weights. The new model never learns.
:::

:::warning Loading weights and forgetting the preparation
New inputs must be normalised with the saved mean and standard deviation, not left raw.
:::

:::warning Looking only at the training loss
It can fall while the validation loss rises. Print both.
:::

## Key points

:::key A module holds parameters and a forward pass
Layers stored in `__init__` are found automatically. Call the model like a function: `model(x)`.
:::

:::key The five steps
Predict, measure, clear, backward, update. Then the next batch.
:::

:::key The two modes
`train()` for learning, `eval()` for everything else. For measuring, add `torch.no_grad()`.
:::

:::key Save the state_dict and the settings
Weights, sizes, and the numbers for normalising belong in one file. Load only files you trust.
:::

:::key Test the loop before you trust it
Check the first loss, and let the network learn 20 examples by heart.
:::

## Exam practice

**Short questions**

1. *Write the five steps of training one batch in PyTorch code.* (5 marks)

   **Model answer:** `scores = model(xb)`; `loss = loss_fn(scores, yb)`; `optimiser.zero_grad()`; `loss.backward()`; `optimiser.step()`.

2. *How many parameters has `nn.Linear(100, 20)`, and how many without a bias?* (2 marks)

   **Model answer:** 100 × 20 + 20 = 2,020. Without a bias there are 2,000.

3. *What is the difference between `model.eval()` and `torch.no_grad()`?* (3 marks)

   **Model answer:** `model.eval()` puts layers such as dropout into evaluation mode, which changes how they calculate. It does not stop autograd. `torch.no_grad()` stops the recording of operations, which saves memory, but does not change the layers. Validation normally uses both.

4. *The first loss of a new network with 4 classes is 1.39. Is this what you expect?* (2 marks)

   **Model answer:** Yes. An untrained network gives each class a probability of about 1/4, and −ln(1/4) = ln 4 ≈ 1.39.

**Long questions**

5. *A student trains with this loop and the loss does not fall. Name and correct four mistakes: the model ends with `nn.Softmax`; in the loop stand `loss = loss_fn(model(xb), yb)`, `optimiser.step()`, `loss.backward()`; the training loader has no `shuffle`, and the data is sorted by class.* (10 marks)

   **Model answer:** First, the softmax must go, because `nn.CrossEntropyLoss` applies it itself. Second, `optimiser.step()` comes before `loss.backward()`. The update must follow the backward pass, otherwise it uses no gradients or old ones. Third, `optimiser.zero_grad()` is missing, so the gradients of all batches add up. It belongs between the last update and the next `backward()`. Fourth, the sorted data must be shuffled with `shuffle=True`, otherwise each batch shows only one class. The correct order is: predict, measure, clear, backward, update.

6. *Describe what a file for a trained network should contain so that a colleague can use it next year, and how the colleague loads it safely.* (8 marks)

   **Model answer:** The file should contain the `state_dict` with all weights, the sizes needed to build the same network, and the mean and standard deviation for normalising the inputs. The class names, the training settings, the seed, the versions of the libraries and the validation result are useful as well. To go on training, the state of the optimiser is needed too. The colleague builds the network with the saved sizes, reads the file with `torch.load` and its default `weights_only=True`, fills the network with `load_state_dict`, and calls `eval()`. The file must come from a trusted source, because loading can run harmful code. A test with a few known examples shows whether the answers are the same as before.

## Sources

- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S304] PyTorch 2.16, note "Autograd mechanics"
- [S316] PyTorch 2.16, documentation text of `torch.nn` modules
- [S317] PyTorch 2.16, documentation text of `torch.nn.CrossEntropyLoss`
- [S318] PyTorch 2.16, documentation text of `torch.optim.SGD`
- [S319] PyTorch 2.16, documentation text of `torch.save` and `torch.load`
- [S320] PyTorch 2.16, note "Serialization semantics"
- [S321] *Dive into Deep Learning*, section 5.1, "Modules and Model Construction"

The project also uses the breast cancer data of Topic 2 [S312]. Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
