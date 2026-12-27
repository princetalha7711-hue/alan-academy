# Topic 5: A network from scratch

## What you will learn

By the end of this topic you can:

- write a complete training loop with nothing but NumPy
- read a loss curve and name the most likely problem
- train a network on real handwritten digits and test it honestly
- save a trained network and use it again later
- build a classifier of your own for a small medical dataset

**What you need first:** Topics 1 to 4 of this module. Every part is known by now. This topic puts the parts together.

## The idea in plain words

You have a loss, slopes and a rule for walking downhill. A network learns when you repeat these steps many times, on one small group of examples after another.

**An everyday comparison.** Think of practising the piano. You play a few bars, listen for the mistakes, find out which finger caused them, and correct it a little. Then you take the next few bars. After the last page you begin again. A teacher also gives you a piece that you have never seen, to find out whether you can really read music or only know the old pieces by heart.

**Where the comparison stops being true.** A pianist understands why a note sounds wrong. The network only follows slopes. If the training examples hold mistakes, it will learn those just as eagerly.

## Formal definition

:::definition Training loop
A **training loop** repeats four steps for each batch of examples: take the batch, do the forward pass, do the backward pass, and update the parameters.
:::

:::definition Epoch
An **epoch** is one pass through all training examples. With *N* examples and batches of size *B*, one epoch has *N* / *B* steps, rounded up if the last batch is smaller.
:::

:::definition Training, validation and test data
**Training data** is used to change the weights. **Validation data** is used to watch the training and to choose settings. **Test data** is used once, at the very end, to estimate how well the finished network does on new examples.
:::

:::definition Overfitting
A network is **overfitting** when it keeps getting better on the training data while it gets worse on data that it was not trained on.
:::

:::formula The update for every parameter
**new value = old value − η × slope**

- η (say "eta"): the learning rate
- slope: ∂L/∂w for this parameter, averaged over the batch, from the backward pass
:::

The loop follows the scheme that you met in Module 1: predict, measure, adjust, repeat [S2]. The rule to choose settings on validation data and to use the test data only once is standard advice [S265].

## How it works

### The training loop

![Four boxes joined in a circle by arrows. 1: take a batch. 2: forward pass with predictions and loss. 3: backward pass with all slopes. 4: update, weight minus rate times slope. Then back to 1. All batches once make one epoch, and then the examples are mixed again.](images/topic-5-loop.svg)

*What to notice: the weights change once for each batch, not once for each epoch.*

Three things happen around the loop.

**Before: choose the starting weights.** We use small random numbers for the weights and 0 for the biases. Why not the same number for every weight? Then all hidden neurons would compute the same value, get the same slopes and stay equal for ever. A wide layer would work like a single neuron [S266]. Random numbers make the neurons different. Module 4 shows how to choose their size well.

**At each epoch: mix the examples.** Otherwise the network might see all zeros first, then all ones, and be pulled from one side to the other.

**After each epoch: measure.** Compute the loss on the training data and on the validation data, and keep both numbers. They form the **loss curve**.

**Two checks before you train for long** cost only seconds [S255] [S261]:

1. **The first loss.** An untrained classifier with *K* classes should give each class a probability near 1/*K*. So the first cross-entropy should be near ln *K*. For ten digits, that is ln 10 = **2.303**. A very different value points to a mistake.
2. **A handful of examples.** Train on about 20 examples only. The loss should fall almost to 0. If the network cannot even memorise 20 examples, look for a mistake before you use more data.

These checks matter because a network with a mistake usually does not stop with an error. It trains, and is quietly a little worse [S261].

### Reading a loss curve

All four curves below come from real runs of the code in this topic. For the last one we used only 150 digits, and we changed 26 of their labels to wrong ones on purpose.

![Four graphs of loss against epoch. Good: both losses fall from about 0.8 to below 0.1. Too slow with rate 0.001: both stay just above 2.2. Stuck with rate 2: both stay flat near 2.3. Overfitting: the training loss falls to about 0.1, while the validation loss reaches its lowest point of 0.53 near epoch 111 and then climbs to 0.72.](images/topic-5-curves.svg)

*What to notice: "too slow" and "stuck" look almost alike. The first still falls a little, and the second does not.*

In the panel "Overfitting", the validation loss is at first the **lower** one. This is because of the wrong labels: they are only in the training data, and they keep the training loss high until the network has memorised them.

| What you see | Likely reason | What to try |
|---|---|---|
| Both fall quickly, then level off | Training works | Stop when the validation loss no longer falls |
| Both fall in an almost straight, slow line | The rate is too low | A rate 3 to 10 times higher |
| Flat near ln *K* from the start | The rate is far too high, or there is a mistake in the code | A lower rate, then the two checks above |
| Big jumps, or `nan` | The steps are too long | A lower rate |
| Small wiggles | Small batches differ from one another | Usually nothing, or a larger batch |
| Training loss falls, validation loss rises | Overfitting | Stop earlier, or get more or cleaner data |

The course notes of Stanford University describe the same signs for the learning rate and the batch size [S255].

**Why did rate 2 get stuck?** The first steps were so long that every hidden neuron ended up with a negative sum for every training picture. In our run, all **32** hidden neurons were silent. As you saw in Topic 4, a silent ReLU gets slope 0, so nothing could bring the neurons back.

:::key Loss and accuracy answer different questions
The loss drives the training. The accuracy tells people how often the network is right. Watch the loss to find problems, and report the accuracy.
:::

### Training on real data

We use the **1,797** small digit pictures from Module 1 [S9]. Three steps come before the training.

**1. Split.** Mix the examples and divide them: 1,200 for training, 300 for validation and 297 for testing. Mix first, since files are often sorted.

**2. Scale.** The pixels run from 0 to 16. We divide by 16, so that all inputs lie between 0 and 1. If the columns of a table have very different sizes, use **standardising** instead.

:::formula Standardising a column
**new value = (value − mean) / standard deviation**

- mean: the average of this column in the **training** data
- standard deviation: the typical distance from the mean, also from the **training** data
- Afterwards, the training column has mean 0 and standard deviation 1
:::

Use the training numbers for the validation and test data too [S267]. Taking the mean of all data would let the test examples influence the training.

**3. Compare with something simple.** An accuracy means little by itself. With ten classes of similar size, guessing gets about 10%. Always say what a simple method would reach.

### Saving and using the model

A trained network is only a few arrays of numbers. Save the weights and biases, **and** the numbers used for scaling. Without them, a new picture would be prepared differently from the training pictures, and the answers can be wrong with no error message.

To use the network, load the arrays, scale the new input in the same way, and do a forward pass. There is no backward pass and no loss, because the right answer is not known.

## Examples

:::example 1. By hand: counting steps
There are 1,200 training pictures, and the batch size is 32. One epoch has 1,200 / 32 = 37.5 steps, so **38**, and the last batch holds only 16 pictures. In 30 epochs the weights change 38 × 30 = **1,140** times.
:::

:::example 2. By hand: is the first loss all right?
A network sorts letters into 4 folders. The first loss should be near ln 4 = 1.39. You see 1.41: fine. A colleague sees 6.2. Their network starts out very sure of wrong answers. Perhaps the starting weights are too large, or the inputs are not scaled.
:::

:::example 3. In between: where to stop
The validation loss after epochs 1 to 6 is 0.90, 0.61, 0.48, 0.45, 0.47 and 0.52. The training loss falls all the time. The best weights are those after epoch 4. After that, the network improves only on examples that it has already seen.
:::

:::example 4. Realistic: accuracy that hides a problem
Of 1,000 payments, 10 are fraud. A program that always answers "no fraud" is right in 990 cases: **99%** accuracy, and it finds nothing. When classes differ in size, also count which kind of mistake is made. The project below does this.
:::

## Real-world use

:::realworld Medicine: why new data decides
Researchers trained networks to find pneumonia in chest X-rays. In **3 of 5** comparisons the networks did worse on X-rays from other hospitals than on those from their own [S6]. Even an honest test set describes only the place where its data came from.
:::

:::realworld Finance: training time is money
The payment company Stripe rebuilt its fraud system around one deep network. It reports that training time fell by over **85%**, to less than two hours. Experiments that used to run overnight could then be finished several times in one working day [S7]. These are the company's own figures.
:::

:::realworld Tech: a saved model is a file from someone
Teams pass saved models to each other. NumPy's manual warns that one way of storing Python objects, called **pickle**, can run harmful code when a file is opened. For this reason `np.load` refuses such files unless you allow them [S263]. Plain arrays of numbers do not need it.
:::

:::realworld Research: start small on purpose
Andrej Karpathy, a well-known deep learning researcher, published a recipe for training networks in 2019. It begins with looking at the data and with simple models, and adds one thing at a time, since a mistake is then easy to find [S261].
:::

## Code

### The parts, from Topic 4

```python
import numpy as np

def init_params(n_in, n_hidden, n_out, seed=0, scale=0.1):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, scale, (n_in, n_hidden)), np.zeros(n_hidden),
            rng.normal(0, scale, (n_hidden, n_out)), np.zeros(n_out)]

def forward(params, X):
    W1, b1, W2, b2 = params
    Z1 = X @ W1 + b1
    H = np.maximum(0, Z1)
    S = H @ W2 + b2
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True), Z1, H

def backward(params, X, labels, P, Z1, H):
    W2 = params[2]
    D2 = (P - np.eye(P.shape[1])[labels]) / len(labels)
    D1 = (D2 @ W2.T) * (Z1 > 0)
    return [X.T @ D1, D1.sum(axis=0), H.T @ D2, D2.sum(axis=0)]

def loss(params, X, labels):
    p_right = forward(params, X)[0][np.arange(len(labels)), labels]
    return -np.log(np.maximum(p_right, 1e-12)).mean()

def accuracy(params, X, labels):
    return (forward(params, X)[0].argmax(axis=1) == labels).mean()
```

- `rng.normal(0, scale, shape)` draws random numbers around 0. Most of them lie between −2 × `scale` and 2 × `scale`.
- In `loss`, `np.maximum(p_right, 1e-12)` avoids the logarithm of 0, as in Topic 1.

### The loop

```python
def train(X, y, X_val, y_val, n_classes, hidden=32, lr=0.5, epochs=30, batch=32, seed=0):
    params = init_params(X.shape[1], hidden, n_classes, seed)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(X))                 # mix the examples
        for start in range(0, len(X), batch):
            i = order[start:start + batch]              # 1. take a batch
            P, Z1, H = forward(params, X[i])            # 2. forward
            grads = backward(params, X[i], y[i], P, Z1, H)   # 3. backward
            params = [p - lr * g for p, g in zip(params, grads)]   # 4. update
        history.append((loss(params, X, y), loss(params, X_val, y_val)))
    return params, np.array(history)
```

- `rng.permutation(n)` gives the numbers from 0 to n − 1 in random order.
- `order[start:start + batch]` cuts out the next batch. At the end it may be shorter, and Python does not mind.
- `history` keeps two numbers for each epoch: training loss and validation loss.

**The settings of `train`**

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `hidden` | Number of hidden neurons | 32 | More neurons can learn finer rules, but are slower and overfit more easily |
| `lr` | Learning rate | 0.5 | Too low: slow. Too high: jumps, or stuck |
| `epochs` | Passes through the training data | 30 | Too few: not finished. Too many: overfitting |
| `batch` | Examples for each step | 32 | Smaller: more steps for each epoch, and more wiggles |
| `seed` | Start of the random numbers | 0 | Other starting weights and another order, so a slightly different result |

### Prepare the digits

```python
from sklearn.datasets import load_digits

digits = load_digits()
X, y = digits.data / 16, digits.target
order = np.random.default_rng(0).permutation(len(X))
tr, va, te = order[:1200], order[1200:1500], order[1500:]
print("training:", X[tr].shape, "validation:", X[va].shape, "test:", X[te].shape)
print("examples for each digit in training:", np.bincount(y[tr]))
```

Output:

```text
training: (1200, 64) validation: (300, 64) test: (297, 64)
examples for each digit in training: [117 120 109 130 116 119 119 130 120 120]
```

`digits.data` already holds each picture as a row of 64 numbers. `np.bincount` counts how often each label occurs. No digit is rare.

### The two checks

```python
start = init_params(64, 32, 10)
print(f"first loss {loss(start, X[tr], y[tr]):.3f}, expected {np.log(10):.3f}")

few = tr[:20]
p, h = train(X[few], y[few], X[va], y[va], 10, epochs=200)
print(f"20 examples: training loss {h[-1, 0]:.3f}, training accuracy {accuracy(p, X[few], y[few]):.0%}")
print(f"new pictures: loss {h[-1, 1]:.3f}, accuracy {accuracy(p, X[va], y[va]):.0%}")
```

Output:

```text
first loss 2.290, expected 2.303
20 examples: training loss 0.005, training accuracy 100%
new pictures: loss 2.063, accuracy 64%
```

Both checks pass. The last line is a warning, though: a perfect score on the training data says nothing about new pictures.

### Train for real

```python
params, hist = train(X[tr], y[tr], X[va], y[va], 10)
for e in (0, 1, 4, 9, 19, 29):
    print(f"epoch {e + 1:2d}: training loss {hist[e, 0]:.3f}, validation loss {hist[e, 1]:.3f}")
print(f"validation accuracy {accuracy(params, X[va], y[va]):.1%}")
```

Output:

```text
epoch  1: training loss 0.847, validation loss 0.822
epoch  2: training loss 0.401, validation loss 0.391
epoch  5: training loss 0.258, validation loss 0.273
epoch 10: training loss 0.091, validation loss 0.153
epoch 20: training loss 0.043, validation loss 0.105
epoch 30: training loss 0.019, validation loss 0.074
validation accuracy 97.0%
```

### What the settings do

```python
for lr in (0.001, 0.01, 0.1, 0.5, 2.0):
    p, h = train(X[tr], y[tr], X[va], y[va], 10, lr=lr)
    silent = ((X[tr] @ p[0] + p[1]) > 0).sum(axis=0) == 0
    print(f"lr {lr}: validation loss {h[-1, 1]:.3f}, accuracy {accuracy(p, X[va], y[va]):.1%}, silent neurons {silent.sum()}")
```

Output:

```text
lr 0.001: validation loss 2.232, accuracy 31.7%, silent neurons 3
lr 0.01: validation loss 1.016, accuracy 84.0%, silent neurons 3
lr 0.1: validation loss 0.130, accuracy 96.7%, silent neurons 3
lr 0.5: validation loss 0.074, accuracy 97.0%, silent neurons 3
lr 2.0: validation loss 2.315, accuracy 8.7%, silent neurons 32
```

These are the "too slow", "good" and "stuck" curves from the picture above, seen as numbers.

```python
for hidden in (2, 8, 32, 128):
    p, h = train(X[tr], y[tr], X[va], y[va], 10, hidden=hidden, lr=0.1)
    print(f"hidden {hidden:3d}: parameters {sum(a.size for a in p):5d}, validation accuracy {accuracy(p, X[va], y[va]):.1%}")
```

Output:

```text
hidden   2: parameters   160, validation accuracy 56.3%
hidden   8: parameters   610, validation accuracy 91.0%
hidden  32: parameters  2410, validation accuracy 96.7%
hidden 128: parameters  9610, validation accuracy 96.7%
```

Two hidden neurons are too few for ten digits. Beyond 32, more neurons bring hardly any gain here. Small differences of about 1% between runs can be chance: with 300 validation pictures, 1% is only **3 pictures**.

### The final test, once

```python
print(f"test accuracy {accuracy(params, X[te], y[te]):.1%}")
guess = forward(params, X[te])[0].argmax(axis=1)
print("wrong:", (guess != y[te]).sum(), "of", len(te))
```

Output:

```text
test accuracy 98.0%
wrong: 6 of 297
```

![Six blocky test digits that the network misreads. A 1 is read as 8 with probability 0.77, another 1 as 8 with 0.71, a 6 as 8 with 0.69, a 4 as 7 with 0.63, an 8 as 9 with 0.60, and a very thick 1 as 4 with 0.59.](images/topic-5-mistakes.svg)

*What to notice: look at the mistakes, not only at their number. In each case the network gave its wrong answer less than 0.8 probability.*

### Save, load and use

```python
W1, b1, W2, b2 = params
np.savez("digits.npz", W1=W1, b1=b1, W2=W2, b2=b2, divide_by=16.0)

with np.load("digits.npz") as f:
    print(sorted(f.files))
    loaded = [f[name] for name in ("W1", "b1", "W2", "b2")]
    divide_by = float(f["divide_by"])

new_picture = digits.images[te[0]]                 # raw pixels, shape (8, 8)
P = forward(loaded, new_picture.reshape(1, 64) / divide_by)[0]
print("answer:", P.argmax(), f"probability {P.max():.3f}", "true:", y[te[0]])
```

Output:

```text
['W1', 'W2', 'b1', 'b2', 'divide_by']
answer: 0 probability 0.999 true: 0
```

**The settings of `np.savez` and `np.load`** [S262] [S263]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `file` | Name of the file | It must be given | `savez` adds `.npz` if it is missing |
| `name=array` | An array and the name to store it under | Without a name: `arr_0`, `arr_1` … | Names make mistakes less likely when loading |
| `allow_pickle` in `load` | Allow files that hold Python objects | `False` | `True` can run harmful code. Use it only for files that you trust fully |

What if you forget to scale the new pictures?

```python
raw = digits.data[te]
print(f"scaled: {accuracy(loaded, raw / divide_by, y[te]):.1%}   not scaled: {accuracy(loaded, raw, y[te]):.1%}")
```

Output:

```text
scaled: 98.0%   not scaled: 97.0%
```

There is no error message, only a worse result. The harm is small here, because every pixel grew by the same factor. With table columns of very different sizes it can be great, as the project shows.

### Common errors and how to fix them

```python
forward(params, digits.images[0] / 16)  # error
```

Output:

```text
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 64 is different from 8)
```

One picture has shape (8, 8), but the network wants rows with 64 numbers. Use `reshape(1, 64)`.

```python
np.savez("bad.npz", params=params)  # error
```

Output:

```text
ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The detected shape was (4,) + inhomogeneous part.
```

The four arrays have different shapes and cannot be put into one. Save each under its own name.

```python
with np.load("digits.npz") as f:
    f["weights"]  # error
```

Output:

```text
KeyError: 'weights is not a file in the archive'
```

There is no such name in the file. Print `f.files` to see the names.

**No message, but no learning:** the starting weights are all 0.

```python
zero = [a * 0 for a in init_params(64, 32, 10)]
P, Z1, H = forward(zero, X[tr])
g = backward(zero, X[tr], y[tr], P, Z1, H)
print([float(abs(a).max().round(4)) for a in g])
```

Output:

```text
[0.0, 0.0, 0.0, 0.0092]
```

Only the last array, the output biases, gets slopes. The other three can never start to move. Start with small random weights.

### Practice examples

**Practice 1.** How many steps does one epoch take for different batch sizes?

```python
for batch in (1, 32, 200, 1200):
    print(batch, int(np.ceil(1200 / batch)))
```

Output:

```text
1 1200
32 38
200 6
1200 1
```

**Practice 2.** Find the epoch with the lowest validation loss.

```python
best = hist[:, 1].argmin()
print("epoch", best + 1, f"validation loss {hist[best, 1]:.3f}")
```

Output:

```text
epoch 30 validation loss 0.074
```

Here it is the last epoch, so this run has not begun to overfit.

**Practice 3.** How much does chance matter? Train with three seeds.

```python
for seed in (0, 1, 2):
    p, h = train(X[tr], y[tr], X[va], y[va], 10, seed=seed)
    print(seed, f"{accuracy(p, X[va], y[va]):.1%}")
```

Output:

```text
0 97.0%
1 97.3%
2 96.7%
```

**Practice 4.** Which digits are hardest? Count the wrong answers for each true digit in the validation data.

```python
guess = forward(params, X[va])[0].argmax(axis=1)
print(np.bincount(y[va][guess != y[va]], minlength=10))
```

Output:

```text
[2 0 1 1 0 0 0 0 4 1]
```

### Small project: a from-scratch classifier on a small real dataset

**Task.** Doctors took cells from **569** breast lumps with a thin needle. From a picture of each sample, 30 measurements of the cell nuclei were made, such as their size and smoothness. Each lump was malignant (cancer, 212 cases) or benign (harmless, 357 cases) [S264]. Build a network that tells the two apart, and report how many cancers it misses. This is an exercise and not a tool for real patients.

**Steps**

1. Load the data. Make malignant the class 1, because it is the one we look for.
2. Mix, and split into 369 for training, 100 for validation and 100 for testing.
3. Write down the accuracy of the simplest method: always answer "benign".
4. Standardise the 30 columns with the numbers of the training part.
5. Train with 16 hidden neurons, a learning rate of 0.1 and 40 epochs. Look at both losses.
6. Test once. Count the missed cancers and the false alarms separately.
7. Save the network together with the scaling numbers.

**Hints**

- In the original data 0 means malignant. `1 - target` turns this round.
- `X[tr].mean(axis=0)` gives 30 means, one for each column.
- Your `train` function works as it is. Set the number of classes to 2.
- If the loss does not fall, print the largest value of your inputs.

**Try it yourself before you read on.**

**Solution**

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
Xc, yc = data.data, 1 - data.target                       # 1 = malignant
order = np.random.default_rng(1).permutation(len(Xc))
tr, va, te = order[:369], order[369:469], order[469:]
print("malignant in training, validation, test:", yc[tr].sum(), yc[va].sum(), yc[te].sum())
print(f"always 'benign': {(yc[te] == 0).mean():.0%} of the test cases right")

mean, sd = Xc[tr].mean(axis=0), Xc[tr].std(axis=0)
Xs = (Xc - mean) / sd
net, h = train(Xs[tr], yc[tr], Xs[va], yc[va], 2, hidden=16, lr=0.1, epochs=40)
print(f"loss: training {h[-1, 0]:.3f}, validation {h[-1, 1]:.3f}")

p_mal = forward(net, Xs[te])[0][:, 1]
says = p_mal > 0.5
print(f"test accuracy {(says == yc[te]).mean():.0%}")
print("missed cancers:", (~says & (yc[te] == 1)).sum(), " false alarms:", (says & (yc[te] == 0)).sum())
np.savez("cells.npz", W1=net[0], b1=net[1], W2=net[2], b2=net[3], mean=mean, sd=sd)
```

Output:

```text
malignant in training, validation, test: 137 41 34
always 'benign': 66% of the test cases right
loss: training 0.046, validation 0.041
test accuracy 97%
missed cancers: 1  false alarms: 2
```

`~says` turns True into False and the reverse, and `&` means "and" for each entry.

**Check that scaling matters.** Train the same network on the raw measurements:

```python
raw_net, r = train(Xc[tr], yc[tr], Xc[va], yc[va], 2, hidden=16, lr=0.1, epochs=40)
print("largest raw value:", Xc[tr].max())
print(f"raw: validation loss {r[-1, 1]:.3f}, malignant answers: {forward(raw_net, Xc[va])[0].argmax(axis=1).sum()}")
print("silent neurons:", (((Xc[tr] @ raw_net[0] + raw_net[1]) > 0).sum(axis=0) == 0).sum(), "of 16")
print(f"good network, but new data not standardised: {accuracy(net, Xc[te], yc[te]):.0%} right")
```

Output:

```text
largest raw value: 4254.0
raw: validation loss 0.680, malignant answers: 0
silent neurons: 16 of 16
good network, but new data not standardised: 34% right
```

![Validation loss over 40 epochs for the same network and the same rate. With raw measurements it stays flat near 0.68. With standardised measurements it falls from about 0.37 to about 0.04.](images/topic-5-scaling.svg)

*What to notice: nothing but the scale of the inputs was changed.*

The raw areas are in the hundreds and thousands, and the smoothness is below 1. The first steps are then far too long. All 16 hidden neurons fall silent, and the network gives every patient the same answer. The last line shows a different mistake: even the good network drops from 97% to **34%** if you forget to standardise the new data.

**One step further.** A missed cancer is worse than a false alarm. You can ask the network to warn earlier, for example from a probability of 0.2. Choose such a limit on the **validation** data, never on the test data.

```python
v = forward(net, Xs[va])[0][:, 1]
for limit in (0.5, 0.2, 0.05):
    print(limit, "missed:", ((v <= limit) & (yc[va] == 1)).sum(), " false alarms:", ((v > limit) & (yc[va] == 0)).sum())
```

Output:

```text
0.5 missed: 2  false alarms: 0
0.2 missed: 0  false alarms: 1
0.05 missed: 0  false alarms: 8
```

A lower limit misses fewer cancers, or as many, and gives more false alarms, or as many. Which balance is right is a medical decision, not a mathematical one. And remember how small the test is: with 100 patients, one single mistake changes the accuracy by 1%.

## Common mistakes

:::warning Choosing settings with the test data
If you try ten settings and keep the best on the test data, the test is no longer new. Choose with the validation data.
:::

:::warning Forgetting to mix before the split
If a file is sorted by class, the network may never see some classes in training.
:::

:::warning Scaling with the mean of all data
Then the test examples have already helped with the training. Use the training part only, and save its numbers.
:::

:::warning Trusting a low training loss
It may only show that the network has memorised its examples. Look at the validation loss.
:::

## Key points

:::key The four steps
Take a batch, forward pass, backward pass, update. All batches once make one epoch.
:::

:::key Two quick checks
The first loss is near ln *K*. The network can memorise about 20 examples.
:::

:::key The gap between the curves
If the training loss falls while the validation loss rises, the network is overfitting.
:::

:::key Three parts of the data
Training changes the weights, validation chooses the settings, and the test comes once, at the end.
:::

:::key A model is weights plus preparation
Save the parameters together with the scaling numbers.
:::

## Exam practice

**Short questions**

1. *Name the four steps of a training loop in order.* (2 marks)

   **Model answer:** Take a batch, do the forward pass and compute the loss, do the backward pass to get the slopes, and update the parameters.

2. *There are 1,000 training examples and the batch size is 64. How many updates happen in 5 epochs?* (2 marks)

   **Model answer:** 1,000 / 64 = 15.6, so 16 steps in each epoch, the last one with a smaller batch. In 5 epochs there are 80 updates.

3. *A new classifier with 5 classes starts with a loss of 1.62. Is this a good sign? Explain.* (2 marks)

   **Model answer:** Yes. Without training, each class should get a probability near 1/5, and ln 5 is about 1.61.

4. *Why must the weights not all start at the same value?* (2 marks)

   **Model answer:** All hidden neurons would compute the same value and get the same slopes, so they would stay equal. The layer would work like a single neuron. Random values make them different.

5. *What must be saved with the weights, and why?* (2 marks)

   **Model answer:** The numbers used to prepare the inputs, such as means and standard deviations. New inputs must be prepared exactly like the training inputs, or the answers can be wrong without any error message.

**Long questions**

6. *Describe the loss curves (training and validation) for a rate that is too low, a rate that is far too high, and overfitting. Say what you would do in each case.* (9 marks)

   **Model answer:** Rate too low: both losses fall slowly, in an almost straight line, and stay high. I would raise the rate by a factor of 3 to 10. Rate far too high: the losses jump, become `nan`, or stay flat near ln K, for example because all ReLU neurons have become silent. I would lower the rate and start again from new random weights, since silent neurons do not come back. Overfitting: the training loss keeps falling, while the validation loss reaches a lowest point and then rises. I would keep the weights from that lowest point, and try to get more or cleaner data.

7. *A colleague reports 99% accuracy for a network that finds a rare disease in 1% of patients. The number comes from the same data that was used to choose the learning rate. Discuss the two problems and suggest a better procedure.* (10 marks)

   **Model answer:** First, the classes are very unequal. A program that always says "healthy" also reaches 99%, so the number does not show that the network finds any patient. The colleague should compare with this simple method, and count missed patients and false alarms separately. Second, the learning rate was chosen on the same data, so these data are no longer new to the procedure, and the result is likely to be too good. A better way: mix the patients and split them into three parts. Use the training part to change the weights and to find the scaling numbers, the validation part to choose the settings, and the test part once at the end. If possible, test on patients from another hospital too, because results can be worse there.

## Sources

- [S2] *Dive into Deep Learning*, Introduction
- [S6] Zech and others, 2018
- [S7] Drapeau, Stripe, 2023
- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S255] Stanford CS231n course notes, "Learning and evaluation"
- [S261] Karpathy, "A Recipe for Training Neural Networks", 2019
- [S262] NumPy manual, `numpy.savez`
- [S263] NumPy manual, `numpy.load`
- [S264] Wolberg, Mangasarian, Street and Street, Breast Cancer Wisconsin (Diagnostic), 1995
- [S265] Stanford CS231n course notes, "Image Classification"
- [S266] *Dive into Deep Learning*, section on numerical stability and starting weights
- [S267] scikit-learn, documentation text of `StandardScaler`

Links and notes are in `sources.md`. The graphs are made by `images/topic-5-graphs.py`.
