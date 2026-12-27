# Topic 2: Regularisation

## What you will learn

By the end of this topic you can:

- explain what regularisation is and when to use it
- use weight decay, dropout, early stopping and label smoothing, and say what each one does
- work out one step of each by hand
- set them in PyTorch and choose their strength with the validation set
- avoid the usual mistakes, such as forgetting evaluation mode

**What you need first:** Topic 1 of this module, and Module 3, Topics 3 and 4 (training mode, Adam and AdamW).

## The idea in plain words

Topic 1 ended with a network that learned 53 wrong labels by heart. It had so much freedom that it could fit anything. Regularisation takes away some of that freedom, so that remembering single examples becomes harder and the common pattern is what remains.

**An everyday comparison.** A student may take one small sheet of notes into an exam. Fifty worked answers do not fit on it, but three general rules do. The limit forces the student to look for what the answers have in common.

**Where the comparison stops being true.** The sheet has a fixed size. A network keeps all its parameters, and regularisation only makes some solutions more costly or less stable than others. It is a gentle pressure, not a wall. And if the pressure is too strong, not even the general rules fit on the sheet: the network underfits.

## Formal definition

:::definition Regularisation
**Regularisation** is any change to a learning method that is meant to lower the error on new data, but not necessarily the error on the training data.
:::

This follows the textbook *Deep Learning* [S401]. In fact the training error usually rises a little. That is the price.

:::definition Weight decay
**Weight decay** makes every weight a little smaller at each training step, in addition to the usual step against the gradient.
:::

:::definition Dropout
**Dropout** sets each output of a layer to 0 with a probability *p* during training, with a new random choice each time. During evaluation, all outputs are used.
:::

:::definition Early stopping
**Early stopping** ends the training when the validation error has not improved for a set number of checks, called the **patience**. The parameters with the lowest validation error are kept.
:::

:::definition Label smoothing
**Label smoothing** replaces the target "100% this class" by a slightly lower probability for the right class, and shares the rest among all classes.
:::

## How it works

### Weight decay

Large weights allow sharp jumps: a tiny change of the input changes the output a lot. To wrap itself around single odd examples, a network needs such jumps. Weight decay keeps the weights small unless the data gives a good reason for a large one.

The classic way adds a penalty to the loss [S412]:

:::formula Loss with a penalty for large weights
**total loss = L + (λ / 2) · (w₁² + w₂² + … + wₙ²)**

- *L*: the usual loss, such as cross-entropy
- *λ* (lambda): the strength of the penalty, 0 or larger
- w₁ … wₙ: all the weights
:::

What does this do in a step of gradient descent? The slope of (λ/2)·w² is λ·w. So the step becomes:

:::formula One step with weight decay
**w ← (1 − η·λ) · w − η · g**

- *w*: one weight
- *η* (eta): the learning rate
- *λ*: the strength of the weight decay
- *g*: the gradient of the usual loss for this weight
:::

The first part multiplies the weight by a number just below 1. This is where the name comes from: without a gradient, the weight decays towards 0.

The bias is usually left out. It only shifts the output, needs little data to be set, and a penalty on it can cause underfitting [S411].

**A trap with Adam.** With plain gradient descent, a penalty in the loss and direct shrinking are the same thing, apart from how λ is scaled. With Adam they are not [S414]. Adam divides each step by the usual size of the gradient, and so it also rescales the penalty. **AdamW** does the shrinking separately, as in the formula above. This is why Module 3 recommended AdamW.

![Upper graph: validation loss over 300 epochs. Without weight decay it falls to 0.42 and climbs to 1.45. With weight decay 1 it ends at 0.68, with 10 at 0.62. Lower graph: a histogram of the weights in the first layer. Without weight decay they spread widely, with weight decay 10 nearly all lie between minus 0.25 and 0.25.](images/topic-2-decay.svg)

*What to notice: with weight decay the validation loss no longer climbs at the end, and the weights huddle around 0.*

### Dropout

In each training step, every hidden neuron is switched off with probability *p*. The next batch gets a new random choice.

![Three drawings of a network with 3 inputs, 6 hidden neurons and 2 outputs. For evaluation all neurons work. In the two training drawings three of the six hidden neurons are crossed out and have no connections, and they are different ones each time.](images/topic-2-dropout.svg)

*What to notice: the network must give good answers with a different team of neurons in every step.*

A neuron can no longer rely on one particular partner that corrects its mistakes. Each must be useful by itself. The authors of the method also see it as training very many "thinned" networks that share their weights. At the end the full network acts roughly like the average of them all [S413].

If half the neurons are off, the sum that reaches the next layer is about half as large. During evaluation all are on, and the sum would suddenly be twice as large. PyTorch corrects this during training [S418]:

:::formula Dropout during training
**output = 0** with probability *p*, otherwise **output = a / (1 − p)**

- *a*: the output of the neuron without dropout
- *p*: the probability of being switched off
:::

On average the output is p · 0 + (1 − p) · a / (1 − p) = a, exactly as without dropout. During evaluation, dropout does nothing.

### Early stopping

Topic 1 showed that a network learns the broad pattern first and the details later. So stop in between. But when? The curve wobbles, and one bad epoch may be chance. That is why we wait for some epochs, the patience, before giving up.

![Training and validation loss over 80 epochs. The validation loss has its lowest point at epoch 13. A shaded band covers the next 20 epochs. Training stops at epoch 33, and the weights of epoch 13 are kept.](images/topic-2-stopping.svg)

*What to notice: training stops at epoch 33, but the network goes back to the weights from epoch 13.*

The steps are [S411]:

1. After each epoch, measure the validation loss.
2. If it is the lowest so far, save a copy of the weights and set the counter to 0.
3. If not, add 1 to the counter.
4. When the counter reaches the patience, stop and load the saved weights.

It costs almost nothing, saves computing time and needs no change to the loss. Its one drawback: you must keep some data apart for validation.

### Label smoothing

Cross-entropy is never satisfied. With a target of 1.00 for the right class, the network can always lower the loss by pushing the scores further apart. It ends up almost 100% sure, even where it is wrong. Label smoothing gives it a goal that it can reach.

:::formula Smoothed target
**q = (1 − ε) · one-hot + ε / K**

- *q*: the new target probability for each class
- *ε* (epsilon): the strength of the smoothing, often 0.1
- *K*: the number of classes
- one-hot: 1 for the right class, 0 for the others
:::

This form comes from the paper that made the method known [S415], and PyTorch uses it [S418]. Some textbooks share ε only among the wrong classes. The difference is small.

![Two bar charts of the target for a picture of a 3. Without smoothing, digit 3 has 1.00 and all others 0.00. With smoothing 0.1, digit 3 has 0.91 and the others 0.01 each.](images/topic-2-smoothing.svg)

*What to notice: the right answer stays far ahead. The network is only told not to be completely sure.*

Label smoothing makes a network less overconfident. There is a known side effect: a network trained in this way is a poorer teacher when a smaller network learns from its outputs, because these outputs say less about which classes resemble each other [S416]. Module 9 explains that method.

**Which one should you use?**

| Method | What it limits | Main setting | Watch out for |
|---|---|---|---|
| Weight decay | The size of the weights | `weight_decay` | Use AdamW, not Adam |
| Dropout | Reliance on single neurons | `p` | Needs `train()` and `eval()` |
| Early stopping | The number of steps | patience | Keep the best weights, not the last |
| Label smoothing | How sure the network may be | `label_smoothing` | Its loss cannot be compared with the normal loss |

:::key A sensible order
Use early stopping in almost every project. Add weight decay next, then dropout if the network still overfits. Change one thing at a time, and choose the strength with the validation set. If the network underfits, use less regularisation, not more.
:::

## Examples

:::example 1. By hand: one step of weight decay
A weight is w = 2, the learning rate is η = 0.1, the decay is λ = 0.5 and the gradient is g = 0.4. First the shrinking: 1 − 0.1 × 0.5 = 0.95, and 0.95 × 2 = 1.90. Then the usual step: 0.1 × 0.4 = 0.04. The new weight is 1.90 − 0.04 = **1.86**. Without decay it would be 1.96.
:::

:::example 2. By hand: dropout on four neurons
The outputs are (2, 4, 6, 8), p = 0.5, and the second neuron is switched off. The others are divided by 1 − 0.5 = 0.5. The result is **(4, 0, 12, 16)**. The sum was 20 and is now 32. With another draw it could be smaller than 20. Averaged over many draws, it is 20.
:::

:::example 3. By hand: a smoothed target and its loss
There are K = 4 classes and ε = 0.1. The right class gets 0.9 + 0.1 / 4 = 0.925 and each other class 0.1 / 4 = 0.025. They add up to 0.925 + 3 × 0.025 = 1. If the network gives 0.7 to the right class and 0.1 to each other class, the loss is −0.925 × ln 0.7 − 3 × 0.025 × ln 0.1 = 0.330 + 0.173 = **0.503**. The normal cross-entropy would be −ln 0.7 = 0.357.
:::

:::example 4. Realistic: patience on a curve that wobbles
The validation losses are 0.90, 0.61, 0.48, 0.50, 0.47, 0.44, 0.46, 0.49. With a patience of 1, training stops after epoch 4 and keeps epoch 3 (0.48). With a patience of 2, it survives the wobble at epoch 4, stops after epoch 8 and keeps epoch 6 (0.44).
:::

## Real-world use

:::realworld Tech: recognising pictures
The team behind a well-known picture network with 1,000 classes used label smoothing with ε = **0.1**. It lowered the error by about **0.2** percentage points [S415]. That is a small gain, but it costs nothing.
:::

:::realworld Finance: forecasting share prices
Three economists used networks to forecast the returns of nearly 30,000 shares between 1957 and 2016. The signal in such data is very weak, so they used several methods together: a penalty on the weights, early stopping, and the average of several networks, among others. Validation and test years always came after the training years [S417].
:::

:::realworld Research: many fields at once
The authors of dropout tested it on pictures, speech, the sorting of documents and data from biology. They report better results on new data in all of these areas [S413]. The method does not depend on one kind of data.
:::

## Code

### The same task as in Topic 1

We use 300 digits with 53 wrong labels again [S9], and one network with 256 hidden neurons. This time `fit` has switches for all four methods.

```python
import copy
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32)
y = torch.tensor(y)
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=497, random_state=0, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, train_size=300, random_state=0, stratify=y_rest)

g = torch.Generator().manual_seed(0)
chosen = torch.randperm(300, generator=g)[:60]
y_noisy = y_train.clone()
y_noisy[chosen] = torch.randint(0, 10, (60,), generator=g)
print("wrong labels:", (y_noisy != y_train).sum().item(), "of", len(y_noisy))

plain_loss = nn.CrossEntropyLoss()

def make_net(p=0.0, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(p), nn.Linear(256, 10))

def fit(model, decay=0.0, smoothing=0.0, patience=None, epochs=300, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=decay)
    train_loss = nn.CrossEntropyLoss(label_smoothing=smoothing)
    best, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        train_loss(model(X_train), y_noisy).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val = plain_loss(model(X_val), y_val).item()
        if val < best:
            best, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
        elif patience is not None and epoch - best_epoch >= patience:
            break
    if patience is not None:
        model.load_state_dict(best_state)
    return best_epoch, epoch

def measure(model, X, y):
    model.eval()
    with torch.no_grad():
        out = model(X)
    return (out.argmax(1) == y).float().mean().item(), plain_loss(out, y).item()
```

Output:

```text
wrong labels: 53 of 300
```

- `nn.Dropout(p)` stands after the activation of the hidden layer.
- The training uses `train_loss`, which may be smoothed. Every measurement uses `plain_loss`, so that the numbers can be compared.
- `copy.deepcopy` makes a real copy of the weights. Without it, the "saved" weights would change with every further step.
- `epoch - best_epoch` is the number of epochs without improvement.

### Weight decay: the effect of its strength

```python
def table(name, values, net_setting=False):
    for v in values:
        rows = []
        for seed in range(3):
            model = make_net(p=v if net_setting else 0.0, seed=seed)
            fit(model, seed=seed, **({} if net_setting else {name: v}))
            size = model[0].weight.pow(2).mean().sqrt().item()
            rows.append([measure(model, X_train, y_noisy)[0], *measure(model, X_val, y_val), size])
        tr, va, loss, size = np.mean(rows, axis=0)
        print(f"{name}={v:<5} training {tr:.1%}  validation {va:.1%}  val loss {loss:.2f}  typical weight {size:.3f}")

table("decay", [0.0, 0.01, 1.0, 10.0, 30.0])
```

Output:

```text
decay=0.0   training 100.0%  validation 75.7%  val loss 1.39  typical weight 0.287
decay=0.01  training 100.0%  validation 75.4%  val loss 1.35  typical weight 0.283
decay=1.0   training 100.0%  validation 79.7%  val loss 0.67  typical weight 0.172
decay=10.0  training 82.3%  validation 88.3%  val loss 0.62  typical weight 0.073
decay=30.0  training 66.4%  validation 76.9%  val loss 1.63  typical weight 0.029
```

Each row is the average of three runs with different starting weights.

- `0.01` is the default of AdamW. Here it hardly acts: one step shrinks a weight by only 0.01 × 0.01 = 0.0001 of its size, and there are just 300 steps.
- `10` gives the best validation accuracy. The network no longer fits all training labels, and that is good, because 53 of them are wrong.
- `30` is too much. The network underfits, and its loss is high.

:::warning The best strength depends on the task
The value 10 fits this very short training. Do not copy it. Try values in steps of about ten, such as 0.001, 0.01, 0.1, and compare them on the validation set.
:::

**Settings of the optimisers** [S418]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `weight_decay` in `AdamW` | Direct shrinking by η · λ | 0.01 | Larger: smaller weights, less overfitting, in the end underfitting |
| `weight_decay` in `SGD` | Adds λ · w to the gradient, which is the same shrinking | 0 | As above |
| `weight_decay` in `Adam` | Adds λ · w to the gradient, then Adam rescales it | 0 | Large weights are not shrunk in proportion |

The last row deserves a test. Two weights, 10 and 0.5, get no gradient at all from the loss. Only the decay acts.

```python
for Opt in (torch.optim.SGD, torch.optim.AdamW, torch.optim.Adam):
    w = nn.Parameter(torch.tensor([10.0, 0.5]))
    opt = Opt([w], lr=0.1, weight_decay=0.1)
    (0 * w).sum().backward()
    opt.step()
    print(f"{Opt.__name__:6s}", [round(v, 3) for v in w.tolist()])
```

Output:

```text
SGD    [9.9, 0.495]
AdamW  [9.9, 0.495]
Adam   [9.9, 0.4]
```

SGD and AdamW take 1% off each weight, since 0.1 × 0.1 = 0.01. Adam takes 0.1 off both, which is 1% of the large weight but 20% of the small one.

To leave out the biases, hand over two groups of parameters:

```python
model = make_net()
weights = [p for n, p in model.named_parameters() if n.endswith("weight")]
biases = [p for n, p in model.named_parameters() if n.endswith("bias")]
opt = torch.optim.AdamW([{"params": weights, "weight_decay": 0.1},
                         {"params": biases, "weight_decay": 0.0}], lr=0.01)
print([(len(group["params"]), group["weight_decay"]) for group in opt.param_groups])
```

Output:

```text
[(2, 0.1), (2, 0.0)]
```

### Dropout: what it does to numbers

```python
torch.manual_seed(3)
drop = nn.Dropout(p=0.5)
a = torch.tensor([2.0, 4.0, 6.0, 8.0])
drop.train()
print("training:  ", drop(a).tolist())
print("training:  ", drop(a).tolist())
print("average:   ", [round(v, 1) for v in torch.stack([drop(a) for _ in range(20000)]).mean(0).tolist()])
drop.eval()
print("evaluation:", drop(a).tolist())
```

Output:

```text
training:   [4.0, 8.0, 0.0, 16.0]
training:   [0.0, 0.0, 12.0, 16.0]
average:    [2.0, 4.0, 6.0, 8.1]
evaluation: [2.0, 4.0, 6.0, 8.0]
```

The survivors are doubled, the choice changes each time, and the average is close to the original numbers. In evaluation mode nothing happens.

| Setting of `nn.Dropout` | Meaning | Default | What changes |
|---|---|---|---|
| `p` | Probability of switching an output **off** | 0.5 | Larger: stronger regularisation, slower learning |
| `inplace` | Overwrite the input to save memory | `False` | `True` saves memory, but can disturb the gradients of other layers |

```python
table("p", [0.0, 0.2, 0.5, 0.8], net_setting=True)
```

Output:

```text
p=0.0   training 100.0%  validation 75.7%  val loss 1.39  typical weight 0.287
p=0.2   training 100.0%  validation 79.2%  val loss 0.95  typical weight 0.287
p=0.5   training 100.0%  validation 81.8%  val loss 0.73  typical weight 0.286
p=0.8   training 97.2%  validation 86.1%  val loss 0.49  typical weight 0.261
```

The training accuracy stays near 100%, and yet the validation accuracy rises with *p*. In this task 0.8 works best of the four values. A value of 0.5 for hidden layers is a common starting point [S411].

### Early stopping

```python
for patience in (None, 20):
    model = make_net()
    best_epoch, last_epoch = fit(model, patience=patience)
    acc, loss = measure(model, X_val, y_val)
    print(f"patience={patience}: ran {last_epoch} epochs, best was {best_epoch}, validation {acc:.1%}, loss {loss:.2f}")
```

Output:

```text
patience=None: ran 300 epochs, best was 13, validation 75.0%, loss 1.45
patience=20: ran 33 epochs, best was 13, validation 88.5%, loss 0.42
```

Nine times fewer epochs, and a better network. The effect of the patience is easiest to see on the list from Example 4:

```python
def stop_at(losses, patience):
    best, best_epoch = float("inf"), 0
    for epoch, loss in enumerate(losses, start=1):
        if loss < best:
            best, best_epoch = loss, epoch
        elif epoch - best_epoch >= patience:
            break
    return epoch, best_epoch, best

losses = [0.90, 0.61, 0.48, 0.50, 0.47, 0.44, 0.46, 0.49, 0.52, 0.58]
for patience in (1, 2, 3):
    print(f"patience={patience}: stopped after epoch %d, kept epoch %d, loss %.2f" % stop_at(losses, patience))
```

Output:

```text
patience=1: stopped after epoch 4, kept epoch 3, loss 0.48
patience=2: stopped after epoch 8, kept epoch 6, loss 0.44
patience=3: stopped after epoch 9, kept epoch 6, loss 0.44
```

Too little patience stops at the first wobble. Too much wastes time, but does no other harm, because the best weights are kept.

### Label smoothing

```python
logits = torch.log(torch.tensor([[0.7, 0.1, 0.1, 0.1]]))
target = torch.tensor([0])
print("plain:   ", round(nn.CrossEntropyLoss()(logits, target).item(), 3))
print("smoothed:", round(nn.CrossEntropyLoss(label_smoothing=0.1)(logits, target).item(), 3))
```

Output:

```text
plain:    0.357
smoothed: 0.503
```

These are the two numbers from Example 3. Now the effect on the network. By *confidence* we mean the probability that the network gives to its own answer, on average over the validation set.

```python
for s in (0.0, 0.1, 0.4):
    model = make_net()
    fit(model, smoothing=s)
    with torch.no_grad():
        confidence = model(X_val).softmax(1).max(1).values.mean().item()
    acc, loss = measure(model, X_val, y_val)
    print(f"label_smoothing={s}: accuracy {acc:.1%}, confidence {confidence:.1%}, loss {loss:.2f}")
```

Output:

```text
label_smoothing=0.0: accuracy 75.0%, confidence 92.6%, loss 1.45
label_smoothing=0.1: accuracy 78.8%, confidence 69.1%, loss 0.75
label_smoothing=0.4: accuracy 80.5%, confidence 47.0%, loss 0.98
```

Without smoothing the network is far too sure of itself: 93% confident, but only 75% right. With 0.1 it is about ten points less confident than it could be, and its loss is only half as large. With 0.4 it is much too unsure. The accuracy rises a little in this task.

### All methods on the test set

We chose the strengths on the validation set. Now the test set may be used, once.

![Bar chart of test accuracy, average of three runs: nothing 82.0 per cent, label smoothing 0.1 84.3, dropout 0.8 87.6, early stopping 88.6, weight decay 10 89.7, dropout 0.5 with decay 3 and early stopping 89.7.](images/topic-2-compare.svg)

*What to notice: every method helps. The combination is no better than weight decay alone, so more methods do not always give more.*

This order holds for this small task with wrong labels, not in general.

### Common errors and how to fix them

```python
nn.Dropout(p=50)  # error
```

Output:

```text
ValueError: dropout probability has to be between 0 and 1, but got 50
```

`p` is a probability, not a percentage. Write `0.5`.

```python
model = make_net(p=0.5)
model.train()
print("train mode, same input twice:", torch.equal(model(X_val), model(X_val)))
model.eval()
print("eval mode, same input twice: ", torch.equal(model(X_val), model(X_val)))
```

Output:

```text
train mode, same input twice: False
eval mode, same input twice:  True
```

If the same input gives two different answers, evaluation mode is missing. No error message appears. Call `model.eval()` before measuring or using the network, and `model.train()` before training goes on.

### Practice examples

**Practice 1.** How many steps does weight decay need to halve a weight that gets no gradient? Take a learning rate of 0.01.

```python
for decay in (0.01, 0.1, 1.0):
    print(decay, round(np.log(0.5) / np.log(1 - 0.01 * decay)), "steps")
```

Output:

```text
0.01 6931 steps
0.1 693 steps
1.0 69 steps
```

Each step multiplies by the same number, so we ask how often it must be used to reach 0.5.

**Practice 2.** Build the smoothed target for class 2 of 5 with ε = 0.1.

```python
eps, K = 0.1, 5
q = (1 - eps) * torch.eye(K)[2] + eps / K
print([round(v, 2) for v in q.tolist()], "sum:", round(q.sum().item(), 2))
```

Output:

```text
[0.02, 0.02, 0.92, 0.02, 0.02] sum: 1.0
```

**Practice 3.** Too much of everything: combine strong methods and look at the training accuracy.

```python
model = make_net(p=0.8)
fit(model, decay=30.0, smoothing=0.4)
print(f"training {measure(model, X_train, y_noisy)[0]:.1%}, validation {measure(model, X_val, y_val)[0]:.1%}")
```

Output:

```text
training 59.3%, validation 66.8%
```

Both are low: the network underfits. The cure is less regularisation.

**Practice 4.** Show that a forgotten `eval()` costs accuracy.

```python
model = make_net(p=0.8)
fit(model)
for mode in (True, False):
    model.train(mode)
    torch.manual_seed(0)
    with torch.no_grad():
        acc = (model(X_val).argmax(1) == y_val).float().mean().item()
    print("training mode  " if mode else "evaluation mode", f"{acc:.1%}")
```

Output:

```text
training mode   77.4%
evaluation mode 86.6%
```

`model.train(False)` is the same as `model.eval()`.

## Common mistakes

:::warning Regularising a network that underfits
If the training loss is high, regularisation makes things worse. Check the two curves first.
:::

:::warning Reading `p` the wrong way round
In PyTorch, `p` is the share that is switched off. In some papers it is the share that is kept.
:::

:::warning Keeping the last weights
Early stopping without a copy of the best weights returns a network that is already past its best.
:::

:::warning Comparing a smoothed loss with a plain one
Label smoothing makes the training loss larger by definition. Measure all networks with the same plain loss.
:::

## Key points

:::key Regularisation
It gives up some training accuracy to do better on new data. It helps against overfitting, not against underfitting.
:::

:::key Weight decay
Each step multiplies the weights by (1 − η·λ). Use AdamW, and leave out the biases if you can.
:::

:::key Dropout
Random outputs become 0 in training, and the rest are divided by (1 − p). In evaluation mode it does nothing.
:::

:::key Early stopping
Watch the validation loss, wait for the patience, and go back to the best weights.
:::

:::key Label smoothing
A target of 0.91 instead of 1.00 keeps a network from being too sure of itself.
:::

## Exam practice

**Short questions**

1. *Define regularisation.* (2 marks)

   **Model answer:** Regularisation is any change to a learning method that is meant to lower the error on new data, but not necessarily the training error.

2. *A weight is 4, the learning rate 0.1, the weight decay 0.2 and the gradient 1. Find the new weight.* (3 marks)

   **Model answer:** The factor is 1 − 0.1 × 0.2 = 0.98, and 0.98 × 4 = 3.92. The usual step is 0.1 × 1 = 0.1. The new weight is 3.92 − 0.1 = 3.82.

3. *Why does PyTorch divide the remaining outputs by (1 − p) in dropout?* (3 marks)

   **Model answer:** During training some outputs are 0, so the next layer would receive a smaller sum than during evaluation, when all neurons work. Dividing the others by (1 − p) keeps the average output the same in both modes.

4. *What is patience, and what happens if it is too small?* (3 marks)

   **Model answer:** Patience is the number of checks without improvement that we accept before stopping. If it is too small, training may stop at a chance rise of the validation loss, although it would have improved later.

**Long questions**

5. *Compare weight decay and dropout: what each limits, how each works in training and in evaluation, and one mistake to avoid with each.* (10 marks)

   **Model answer:** Weight decay limits the size of the weights. In each training step every weight is multiplied by (1 − η·λ), then the usual step follows. Small weights give smoother outputs, so the network finds it harder to bend around single examples. In evaluation nothing special happens, because the weights are already small. A mistake to avoid is using it through the gradient in Adam, which rescales the penalty. AdamW shrinks the weights directly. Dropout limits how far neurons rely on one another. In training each output is set to 0 with probability p and the others are divided by (1 − p). The network works with a different part of itself in each step. In evaluation all neurons are used and dropout does nothing. A mistake to avoid is forgetting to switch to evaluation mode, which makes the answers random and usually worse. For both methods, too strong a setting causes underfitting, so the strength is chosen on the validation set.

6. *A colleague trains a network for 200 epochs. The training loss ends at 0.01. The validation loss was lowest at epoch 25 with 0.40 and ends at 1.10. Describe the problem and plan three experiments.* (10 marks)

   **Model answer:** The network overfits. After epoch 25 the validation loss climbs while the training loss goes to almost 0, and the final gap is 1.09. Experiment 1: early stopping with a patience of, for example, 15, going back to the best weights. This should bring the validation loss to about 0.40 and save most of the epochs. Experiment 2: add weight decay with AdamW and try values such as 0.01, 0.1 and 1, with early stopping kept on. Experiment 3: keep the best decay and add dropout with p = 0.2 and p = 0.5 after the hidden layers. I change one thing at a time, repeat each run with several seeds, and compare the plain validation loss. If the training loss becomes high as well, the regularisation is too strong. The test set is measured once, with the chosen settings.

## Sources

- [S401] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 5
- [S411] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 7
- [S412] *Dive into Deep Learning*, section 2.7, "Weight Decay"
- [S413] Srivastava and others, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", 2014
- [S414] Loshchilov and Hutter, "Decoupled Weight Decay Regularization", 2019
- [S415] Szegedy and others, "Rethinking the Inception Architecture for Computer Vision", 2015
- [S416] Müller, Kornblith and Hinton, "When Does Label Smoothing Help?", 2019
- [S417] Gu, Kelly and Xiu, "Empirical Asset Pricing via Machine Learning", 2020
- [S418] PyTorch 2.16, documentation text of `Dropout`, `CrossEntropyLoss`, `SGD`, `Adam` and `AdamW`
- [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
