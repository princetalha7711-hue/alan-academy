# Topic 1: Overfitting and underfitting

## What you will learn

By the end of this topic you can:

- explain the difference between learning a pattern and memorising examples
- read a training curve and a validation curve, and say what is wrong
- name what to try first for a network that underfits or overfits
- find data leakage, the mistake that makes a bad network look good
- split data so that the test score can be trusted

**What you need first:** Module 3, above all Topic 2 (training, validation and test sets) and Topic 3 (the training loop).

## The idea in plain words

A network is not built to do well on the examples it has already seen. We know those answers. It is built to do well on new ones.

**An everyday comparison.** Two students prepare for an exam with 50 old questions. The first learns the 50 answers by heart. The second works out the method behind them. On the old questions both score full marks. In the exam, with new questions, only the second does well. A third student hardly studies, and fails both. The first student is **overfitting**, and the third is **underfitting**.

**Where the comparison stops being true.** A network usually does both. In one training run it first picks up broad patterns that hold for new data, and later adds details that hold only for the training examples. So the question is rarely "does it memorise?" but "how much, and since when?"

## Formal definition

:::definition Generalisation
**Generalisation** is the ability of a model to do well on new inputs that it did not see during training.
:::

:::definition Training error and generalisation error
The **training error** is the average loss on the training examples. The **generalisation error** is the loss to be expected on a new example from the same source. We cannot measure the second exactly, so we estimate it with examples that were kept apart.
:::

:::definition Underfitting
A model **underfits** when it cannot reach a low error even on the training set.
:::

:::definition Overfitting
A model **overfits** when the gap between its training error and its error on new data is too large.
:::

:::definition Capacity
The **capacity** of a model is its ability to fit many different kinds of functions. More neurons, more layers and longer training usually give a network more of it to use.
:::

The definitions follow the textbook *Deep Learning*, section 5.2 [S401], and *Dive into Deep Learning*, section 2.6 [S402].

:::formula Generalisation gap
**gap = L_val − L_train**

- *L_val*: the average loss on the validation set
- *L_train*: the average loss on the training set, measured with the same loss function
:::

## How it works

### Memorising instead of learning

How much can a network memorise? In 2017 a team of researchers gave well-known picture networks a strange task. They replaced the true labels of the training pictures with random ones. There was nothing left to learn, and yet the networks fitted the random labels easily [S403].

So a modern network has room to store its training set, and a training accuracy of 100% proves nothing about new data. We repeat the test on a small scale in the code below.

Real data invites memorising as well. Every data set has some **noise**: wrong labels, bad photos, lucky accidents. A network with much capacity can bend itself around each of these.

What makes memorising more likely?

| Cause | Why |
|---|---|
| Few examples | Each one is easy to remember, and chance patterns look real |
| A network with much capacity | It has room for the pattern and for the accidents |
| Many epochs | The broad pattern is learned first, so the later epochs work on details |
| Wrong labels | The only way to get them "right" is to remember them |

More training data reduces overfitting, but it does not repair underfitting [S402]. A model that is too simple for the pattern stays too simple, however many examples it sees.

### Reading the two curves

After every epoch, measure the loss on the training set and on the validation set, and draw both. The next picture shows three networks trained on 300 real pictures of digits. To make memorising easy to see, 60 of the 300 training labels were replaced by random ones. The labels of the validation set are all correct.

![Three graphs of loss against epoch. With 2 hidden neurons both losses stay together and high, near 1.8 and 1.9. With 16 hidden neurons the validation loss falls to 0.57 at epoch 61, then climbs to 1.40 while the training loss falls to 0.08. With 256 hidden neurons the lowest validation loss, 0.42, comes at epoch 13, and it ends at 1.45 while the training loss reaches almost 0.](images/topic-1-curves.svg)

*What to notice: in the lower two graphs the blue line keeps falling while the orange line turns round. The green dot marks the turn.*

:::key How to read the two curves
**Both high and close together:** underfitting. **Training low, validation much higher:** overfitting. **Both low and close together:** this is what you want. **Both still falling:** not finished, so train longer.
:::

At the start, the orange line is below the blue one. That looks odd, but it has a simple reason here: the training labels contain mistakes that nobody can predict, and the validation labels do not. Other things can have the same effect, such as dropout (Topic 2), which makes the task harder during training only.

What should you do with the result?

| | Underfitting | Overfitting |
|---|---|---|
| Sign | Training loss is high | Validation loss is far above training loss |
| Try first | A larger network, or more epochs | More training data |
| Then | A better learning rate (Module 3, Topic 5), better inputs | Regularisation (Topic 2), data augmentation (Topic 5) |
| Then | Less regularisation | A smaller network, or fewer epochs |
| Does not help | More data | More epochs |

The size of the network is one of the settings that decide which side you land on:

![Line graph of loss after 300 epochs for 1 to 256 hidden neurons. The training loss falls from about 2 to almost 0. The validation loss falls from about 2 to 1.25 at 8 neurons, rises to 1.66 at 64 neurons and is 1.39 at 256.](images/topic-1-size.svg)

*What to notice: the training loss only goes down. The validation loss has its best point in the middle, at 8 neurons. Each point is the average of three runs.*

At the right end the orange line comes down again a little. Very large networks sometimes do better than middle-sized ones. Why is still being studied, and Module 10, Topic 4 returns to it. For now, take one lesson from the graph: the training loss can never tell you which size is best.

The validation set is used to choose the size, the number of epochs and the learning rate. Its score then becomes slightly too good, so the test set stays untouched until every choice is made [S401].

### Data leakage

Sometimes the validation score and the test score are both excellent, and the model still fails in real use. The usual reason is leakage.

:::definition Data leakage
**Data leakage** happens when a model is built with information that will not be available at the moment of prediction.
:::

This definition follows the scikit-learn guide [S404]. Leakage makes the results on the test set too good, and the results in real use disappoint. No error message appears.

![Two rows of steps. In the upper row, all rows are used to prepare the data before the split, and the test score is too good. In the lower row the split comes first, only the training rows are used to prepare the data, and the test score is honest.](images/topic-1-order.svg)

*What to notice: both rows contain the same steps. Only the order is different.*

The most common forms, following a survey of published research [S405]:

| Form | Example | Cure |
|---|---|---|
| Preparing before splitting | Averages, or the choice of columns, worked out on all rows | Split first. Learn everything from the training rows |
| Copies in both sets | The same photo is saved twice, once in each set | Remove copies before splitting |
| Related rows in both sets | Ten scans of one patient, seven in training and three in the test | Split by patient, not by scan |
| A column that gives away the answer | "Took heart medicine" as an input for predicting heart disease | Ask of every column: would I know this in time? |
| The future helps to predict the past | Training on June, testing on May | Train on the earlier part, test on the later part |

How large is the effect? Here are two experiments from the code below. The data is made up in such a way that nothing useful can be learned, so an honest score is about 50%.

![Bar chart of test accuracy with a dotted line at 50 per cent for guessing. Columns chosen on all rows give 80.0 per cent, columns chosen on training rows give 50.4. Patients mixed over both sets give 99.8 per cent, patients kept apart give 54.1.](images/topic-1-leakage.svg)

*What to notice: the striped bars look like success, but there is nothing to find in this data. The dots are five different random splits.*

## Examples

:::example 1. Simple: naming the problem
Three networks give these losses (training, validation): A (1.90, 1.95), B (0.02, 1.40), C (0.21, 0.25). The gaps are 0.05, 1.38 and 0.04. A underfits: the gap is small, but the training loss is high. B overfits. C is the one to keep. The gap alone is not enough, since A and C have nearly the same gap.
:::

:::example 2. By hand: finding the best epoch
The validation loss after epochs 1 to 8 is 0.90, 0.61, 0.48, 0.44, 0.47, 0.45, 0.52, 0.60. The training loss is 0.95, 0.60, 0.41, 0.30, 0.22, 0.15, 0.10, 0.06. The lowest validation loss is 0.44, at **epoch 4**. The gap there is 0.44 − 0.30 = 0.14. At epoch 8 it is 0.60 − 0.06 = 0.54, almost four times as large. The small dip at epoch 6 is only a wobble: 0.45 is not below 0.44.
:::

:::example 3. By hand: a warning from wrong labels
Imagine 200 training emails, of which 30 carry a wrong label. A perfect spam filter would disagree with those 30 labels, so its training accuracy would be 170 ÷ 200 = **85%**. Suppose your network reaches 98%, which is 196 emails. Then it "agrees" with at least 196 − 170 = 26 wrong labels. No rule could have produced those. It has remembered them.
:::

:::example 4. Realistic: ten scans of each patient
A hospital has 600 scans of 60 patients, ten of each. If you split the scans at random, nearly every patient has scans in both sets. The network can recognise the person and repeat the diagnosis it saw in training. The test score is excellent. For patient number 61 it is worth nothing. You will build exactly this case in the code.
:::

## Real-world use

:::realworld Research: leakage in 17 fields
Two researchers at Princeton collected reports of leakage and found it in **17** scientific fields, affecting **294** papers. They then repeated studies that predict civil wars. In four papers, complex models had seemed better than a simple old method. Once the leaks were closed, that lead practically vanished [S405].
:::

:::realworld Medicine: recognising the hospital
A study of networks for chest X-rays found that they could tell which hospital a picture came from. A network can use this instead of signs of disease, because some hospitals have more sick patients than others. It then scores well at home and worse elsewhere [S6]. The cure is to test on hospitals that took no part in the training.
:::

:::realworld Finance: rules that worked only in the past
Try enough trading rules on old prices, and some will look brilliant by luck. Four mathematicians showed that this happens after a fairly small number of tries, and that most reports do not say how many rules were tried. An investor therefore cannot judge the result [S406].
:::

## Code

### The data and three helper functions

We use the handwritten digits from Module 1 [S9]. Only **300** examples are used for training, because overfitting is easy to see with little data.

```python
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
print("training:", len(X_train), "validation:", len(X_val), "test:", len(X_test))
```

Output:

```text
training: 300 validation: 1000 test: 497
```

**The settings of `train_test_split`** [S407]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `test_size` | Size of the test part: a share (0.2) or a number of rows (497) | 0.25, if `train_size` is missing too | A larger test part gives a steadier score and leaves less to learn from |
| `train_size` | The same for the training part | All that is left | Useful to train on few rows on purpose |
| `random_state` | The seed for shuffling | None: another split in every run | A fixed number makes the split repeatable |
| `shuffle` | Mix the rows first? | `True` | `False` keeps the order, for data in time order |
| `stratify` | Labels whose shares should be equal in both parts | None | Rare classes appear in both parts in the right share |

Now we spoil some training labels on purpose, and write the helpers.

```python
g = torch.Generator().manual_seed(0)
chosen = torch.randperm(300, generator=g)[:60]
y_noisy = y_train.clone()
y_noisy[chosen] = torch.randint(0, 10, (60,), generator=g)
print("labels that are wrong now:", (y_noisy != y_train).sum().item(), "of 300")

loss_fn = nn.CrossEntropyLoss()

def make_net(hidden, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))

def fit(model, X_tr, y_tr, X_va, y_va, epochs=300, lr=0.01):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train": [], "val": []}
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(X_tr), y_tr)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            history["train"].append(loss_fn(model(X_tr), y_tr).item())
            history["val"].append(loss_fn(model(X_va), y_va).item())
    return history

def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()
```

Output:

```text
labels that are wrong now: 53 of 300
```

- 60 labels were drawn again at random. Some hit the old label by chance, so 53 are really wrong.
- `fit` is the training loop from Module 3. To keep it short, all rows form one batch, so one epoch is one step.
- After each epoch both losses are measured in evaluation mode without gradients. The network never learns from the validation set.

### Can it memorise nonsense?

Every training picture now gets a completely random label.

```python
y_random = torch.randint(0, 10, (300,), generator=g)
model = make_net(256)
fit(model, X_train, y_random, X_val, y_val)
print(f"training accuracy:   {accuracy(model, X_train, y_random):.1%}")
print(f"validation accuracy: {accuracy(model, X_val, y_val):.1%}")
```

Output:

```text
training accuracy:   100.0%
validation accuracy: 7.2%
```

The network "knows" all 300 random labels. On new pictures it is no better than guessing among ten digits. A perfect training score can mean nothing at all.

### The effect of the network's size

```python
print("hidden  parameters  best epoch  val loss there  final train loss  final val loss")
for hidden in (2, 16, 256):
    model = make_net(hidden)
    h = fit(model, X_train, y_noisy, X_val, y_val)
    best = int(np.argmin(h["val"]))
    n = sum(p.numel() for p in model.parameters())
    print(f"{hidden:6d}  {n:10d}  {best + 1:10d}  {h['val'][best]:14.2f}  {h['train'][-1]:16.2f}  {h['val'][-1]:14.2f}")
```

Output:

```text
hidden  parameters  best epoch  val loss there  final train loss  final val loss
     2         160         234            1.89              1.81            1.90
    16        1210          61            0.57              0.08            1.40
   256       19210          13            0.42              0.00            1.45
```

- `np.argmin` gives the position of the smallest value. We add 1 because Python counts from 0.
- With 2 hidden neurons, both final losses are high: underfitting.
- With 16 and 256, the final training loss is near 0 and the validation loss is far above its best value: overfitting. These are the curves in the picture above.
- The largest network reaches the best validation loss of all, but only if it is stopped in time. Topic 2 makes use of that.

### The effect of more data

Now with correct labels, and always the same 500 rows for validation:

```python
X_va, y_va = X_rest[800:], y_rest[800:]
for n in (50, 100, 200, 400, 800):
    model = make_net(256)
    fit(model, X_rest[:n], y_rest[:n], X_va, y_va)
    tr = accuracy(model, X_rest[:n], y_rest[:n])
    va = accuracy(model, X_va, y_va)
    print(f"{n:4d} examples  training {tr:.1%}  validation {va:.1%}")
```

Output:

```text
  50 examples  training 100.0%  validation 86.4%
 100 examples  training 100.0%  validation 88.8%
 200 examples  training 100.0%  validation 92.4%
 400 examples  training 100.0%  validation 95.6%
 800 examples  training 100.0%  validation 96.2%
```

The training accuracy is perfect each time and tells us nothing. The validation accuracy climbs as the network sees more examples. More data is the most reliable cure for overfitting, though often the most expensive.

### Leak 1: choosing columns before the split

Imagine 200 people with 5,000 measurements each. Here all measurements are random numbers, and "ill" or "healthy" is a coin toss. Nothing can be predicted.

```python
from sklearn.feature_selection import SelectKBest

rng = np.random.default_rng(0)
A = rng.normal(size=(200, 5000))
ill = rng.integers(0, 2, 200)

def test_score(F, t, tr, te, hidden):
    F = torch.tensor(F, dtype=torch.float32)
    t = torch.tensor(t)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(F.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 2))
    fit(net, F[tr], t[tr], F[te], t[te], epochs=100)
    return accuracy(net, F[te], t[te])

tr, te = train_test_split(np.arange(200), test_size=100, random_state=0)
leaky = SelectKBest(k=20).fit(A, ill)
clean = SelectKBest(k=20).fit(A[tr], ill[tr])
print(f"columns chosen on all rows:      {test_score(leaky.transform(A), ill, tr, te, 16):.1%}")
print(f"columns chosen on training rows: {test_score(clean.transform(A), ill, tr, te, 16):.1%}")
```

Output:

```text
columns chosen on all rows:      81.0%
columns chosen on training rows: 47.0%
```

- `SelectKBest(k=20)` keeps the 20 columns that are most closely related to the label.
- Among 5,000 random columns, some fit the labels by luck. If the test rows take part in the choice, the lucky columns fit the test rows too.

### Leak 2: the same patient in both sets

Sixty made-up patients with ten scans each. A scan is the patient's own body pattern plus a little noise. Again, who is ill is decided by chance.

```python
from sklearn.model_selection import GroupShuffleSplit

rng = np.random.default_rng(0)
patient = np.repeat(np.arange(60), 10)
body = rng.normal(size=(60, 20))
ill = rng.permutation(np.repeat([0, 1], 30))
scans = body[patient] + 0.3 * rng.normal(size=(600, 20))
labels = ill[patient]

tr, te = train_test_split(np.arange(600), test_size=0.3, random_state=0)
print("patients in both sets:", len(set(patient[tr]) & set(patient[te])))
print(f"split by scan:    {test_score(scans, labels, tr, te, 64):.1%}")

splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
tr, te = next(splitter.split(scans, labels, groups=patient))
print("patients in both sets:", len(set(patient[tr]) & set(patient[te])))
print(f"split by patient: {test_score(scans, labels, tr, te, 64):.1%}")
```

Output:

```text
patients in both sets: 60
split by scan:    98.9%
patients in both sets: 0
split by patient: 63.9%
```

`GroupShuffleSplit` keeps all rows of a group on one side. Its `test_size` counts groups, not rows [S407]. With only 18 patients in the test set, an honest score wobbles widely around 50%. Over five different splits the average was 54%, as the bar chart showed.

### Common errors and how to fix them

```python
colours = np.array(["red"] * 9 + ["blue"])
train_test_split(np.arange(10), stratify=colours, random_state=0)  # error
```

Output:

```text
ValueError: The least populated classes in y have only 1 member, which is too few. The minimum number of groups for any class cannot be less than 2. Classes with too few members are: ['blue']
```

`stratify` needs at least two examples of every class, one for each side. Collect more, join rare classes, or leave `stratify` out.

```python
next(GroupShuffleSplit(n_splits=1).split(scans, labels))  # error
```

Output:

```text
ValueError: The 'groups' parameter should not be None.
```

The splitter cannot guess who belongs together. Pass `groups=patient`.

```python
loss_fn(make_net(16)(X_train), y_val)  # error
```

Output:

```text
ValueError: Expected input batch_size (300) to match target batch_size (1000).
```

The inputs come from the training set and the labels from the validation set. Always rename both together. If two sets had the same size, there would be no error, only a nonsense loss.

### Practice examples

**Practice 1.** Write a function that names the problem. The limits are only a rule of thumb for this task.

```python
def diagnose(train_loss, val_loss, high=1.0, gap=0.3):
    if train_loss > high:
        return "underfitting"
    if val_loss - train_loss > gap:
        return "overfitting"
    return "looks fine"

for pair in [(1.90, 1.95), (0.02, 1.40), (0.21, 0.25)]:
    print(pair, diagnose(*pair))
```

Output:

```text
(1.9, 1.95) underfitting
(0.02, 1.4) overfitting
(0.21, 0.25) looks fine
```

**Practice 2.** Did the network of 256 neurons remember the wrong labels? Look only at the rows we spoiled.

```python
wrong = y_noisy != y_train
for epochs in (13, 300):
    model = make_net(256)
    fit(model, X_train, y_noisy, X_val, y_val, epochs=epochs)
    print(epochs, "epochs:", f"agrees with {accuracy(model, X_train[wrong], y_noisy[wrong]):.0%} of the wrong labels,",
          f"validation accuracy {accuracy(model, X_val, y_val):.1%}")
```

Output:

```text
13 epochs: agrees with 0% of the wrong labels, validation accuracy 88.5%
300 epochs: agrees with 100% of the wrong labels, validation accuracy 75.0%
```

After 13 epochs it has learned what digits look like and follows none of the wrong labels. After 300 it knows them all by heart, and new pictures suffer.

**Practice 3.** See what `stratify` does when one class is rare: 10 of 100 rows.

```python
rare = np.array([1] * 10 + [0] * 90)
for s in (None, rare):
    counts = [int(train_test_split(rare, test_size=20, random_state=i, stratify=s)[1].sum()) for i in range(6)]
    print("without stratify" if s is None else "with stratify   ", counts)
```

Output:

```text
without stratify [3, 0, 3, 2, 1, 0]
with stratify    [2, 2, 2, 2, 2, 2]
```

Without it, the number of rare rows in the test set depends on luck. With it, there are always 2 of 20, the same 10% as in the full data.

**Practice 4.** Find exact copies between two sets before you trust a score.

```python
part_1 = np.array([[1, 2], [3, 4], [5, 6]])
part_2 = np.array([[7, 8], [3, 4]])
seen = {tuple(row) for row in part_1}
print("copies at rows:", [i for i, row in enumerate(part_2) if tuple(row) in seen])
```

Output:

```text
copies at rows: [1]
```

## Common mistakes

:::warning Judging by the training score
A network can reach 100% on random labels. Only data that was kept apart tells you something.
:::

:::warning Looking only at the gap
A small gap with two high losses is underfitting. Look at the height of the curves first, and at the gap second.
:::

:::warning Choosing on the test set
If you compare ten networks on the test set and keep the best, the test set has become a validation set. Its score is now too good.
:::

## Key points

:::key The goal
A network must do well on new data. The training score cannot show whether it does.
:::

:::key The two problems
Underfitting: the training loss is high. Overfitting: the training loss is low and the validation loss is much higher.
:::

:::key The cures differ
Against underfitting: more capacity, longer or better training. Against overfitting: more data, regularisation, less capacity, fewer epochs.
:::

:::key Leakage
Split first, keep related rows together, and use nothing that will be unknown at the moment of prediction.
:::

## Exam practice

**Short questions**

1. *Define overfitting and underfitting.* (4 marks)

   **Model answer:** A model overfits when the gap between its training error and its error on new data is too large. A model underfits when it cannot reach a low error even on the training data.

2. *A network has a training loss of 0.05 and a validation loss of 0.95. Name the problem and give two cures.* (3 marks)

   **Model answer:** It overfits, because the training loss is low and the gap is 0.90. Two cures are collecting more training data and using regularisation. A smaller network or fewer epochs are also correct.

3. *Why is the test set not used to choose the number of epochs?* (2 marks)

   **Model answer:** Choosing the number that looks best on a set makes the score on this set too good. The test set must stay out of every choice, so that it gives an honest estimate for new data.

4. *What did researchers learn by training networks on random labels?* (3 marks)

   **Model answer:** Large networks could fit the random labels easily, although there was no pattern to learn. So they have enough capacity to memorise a training set, and a perfect training score does not prove that a network will work on new data.

**Long questions**

5. *Sketch or describe the training and validation loss of a large network over many epochs. Explain each part, and say at which point you would stop.* (8 marks)

   **Model answer:** At first both losses fall together, because the network learns broad patterns that hold for all examples. Then the training loss goes on falling, but the validation loss slows down and reaches its lowest point. After that it rises, while the training loss moves towards 0. In this part the network learns details and mistakes of the training examples, which do not hold for new ones, so the gap grows. I would keep the parameters from the epoch with the lowest validation loss. I would wait some epochs before stopping, because the curve wobbles and a single rise may be chance. In the end I would measure the test set once.

6. *A student predicts a disease from 3,000 measurements of 150 patients. Each patient was measured on four days, and each day is one row. The student scales all rows, keeps the 30 measurements most closely related to the disease, splits the rows at random, and reports 96% test accuracy. Find the leaks and describe a correct procedure.* (10 marks)

   **Model answer:** There are three leaks. First, the scaling used averages from all rows, so the test rows influenced the training data. Second, the 30 measurements were chosen with the labels of the test rows. With 3,000 measurements some fit by luck, so this can raise the score a lot. Third, the rows of one patient are in both sets, so the network can recognise the patient instead of the disease. Correct procedure: put whole patients into training, validation and test sets. Work out the averages and choose the 30 measurements from the training rows only. Apply the same averages and the same choice to the other rows. Train, make all choices on the validation set, and measure the test set once. The student should also ask of each measurement whether it would be known before the diagnosis.

## Sources

- [S401] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 5
- [S402] *Dive into Deep Learning*, section 2.6, "Generalization"
- [S403] Zhang and others, "Understanding deep learning requires rethinking generalization", 2017
- [S404] scikit-learn user guide, "Common pitfalls and recommended practices"
- [S405] Kapoor and Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science", 2023
- [S406] Bailey and others, "Pseudo-Mathematics and Financial Charlatanism", 2014
- [S407] scikit-learn 1.9.1, documentation text of `train_test_split` and `GroupShuffleSplit`
- [S6] Zech and others, chest X-ray study, 2018
- [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
