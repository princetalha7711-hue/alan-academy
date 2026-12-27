# Topic 6: Tuning a network

## What you will learn

By the end of this topic you can:

- tell parameters from hyperparameters, and decide which hyperparameters to tune first
- run a random search on the right scale, and explain what a guided search adds
- keep records that let someone else repeat your work
- compare two networks fairly, with the same effort and several runs
- write a short tuning report with an honest baseline

**What you need first:** Module 3 (optimisers, schedules, training, validation and test sets) and Topics 1 to 5 of this module.

## The idea in plain words

By now you know many knobs: learning rate, width, depth, dropout, weight decay, batch size, augmentation. Gradient descent does not set them. You do. **Tuning** means looking for good values.

Two things make it hard. There are too many combinations to try them all. And every result contains some luck, because a different seed gives a different accuracy.

**An everyday comparison.** You want to improve a bread recipe. You could change the oven temperature, the time, the flour and the water. If you change all four at once and the bread gets better, you do not know why. If you bake each version only once, you may praise a recipe that was simply lucky. So you start with a recipe that works, look first at the thing that matters most, write everything down, and bake the winner again before you tell your friends.

**Where the comparison stops being true.** Bread is judged by eating it. A network is judged on validation data, and you can look at them as often as you like. That is a trap: with enough attempts, something will look good on them by chance.

## Formal definition

:::definition Hyperparameter
A **hyperparameter** is a setting that is chosen before training and is not changed by gradient descent, such as the learning rate or the number of layers. Weights and biases are **parameters**: they are learned.
:::

:::definition Trial and search space
A **trial** is one training run with one combination of hyperparameters. The **search space** lists the hyperparameters to be tuned and the values that each may take.
:::

:::definition Random search
**Random search** draws the values of every trial at random from the search space, independently of all the other trials.
:::

:::definition Guided search
A **guided search** uses the results of earlier trials to choose the next one. **Bayesian optimisation** is a family of such methods that builds a statistical model of the results.
:::

:::definition Baseline
A **baseline** is a simpler solution, tested on the same data, that a new solution has to beat.
:::

:::formula The chance that random search finds a good region
**P = 1 − (1 − q)ⁿ**

- q: the share of the search space that counts as good, for example 0.05
- n: the number of independent random trials
- P: the probability that at least one trial lands in the good region
:::

The formula follows from simple probability. Each trial misses with the probability 1 − q, and all n miss with (1 − q)ⁿ.

## How it works

### What to tune first

Start with a simple version that works. Choose a well-known design, a common optimiser and its usual settings, and train it once [S472]. Check that the training loss falls. Do not search before that: a search on top of a bug only finds the best way to live with the bug.

Then ask which knob matters most. Here is an experiment with 400 handwritten digits and one hidden layer.

![Four line graphs of validation accuracy. For the learning rate, accuracy rises from 14 percent at 0.0001 to 92 percent at 0.01 and falls to 10 percent at 1. For the width it rises from 58 percent at 4 units to 92 at 16 and then stays flat. For dropout and weight decay the lines are almost flat between 84 and 92 percent.](images/topic-6-what-matters.svg)

*What to notice: a wrong learning rate ruins everything. Dropout and weight decay change little here, except at extreme values.*

A useful order for a first project:

| Order | Hyperparameter | Why | Typical first range |
|---|---|---|---|
| 1 | Learning rate | A wrong value can ruin everything | 0.0001 to 0.1, on a logarithmic scale |
| 2 | Length of training | Too short looks like a bad network | Until the validation loss stops falling |
| 3 | Size of the network | Too small cannot learn the task | Double or halve it |
| 4 | Dropout, weight decay, augmentation | They help once the network overfits | 0 to 0.5 for dropout |
| 5 | Other settings of the optimiser | Usually small gains | Leave them at the default at first |

The ranges are starting points for small networks, not laws. A guide by experienced practitioners gives the same first step: with fewer than **10** trials, tune only the learning rate and leave the other settings of Adam alone [S472].

**The batch size is special.** The same guide advises against tuning it to improve the validation result. Choose it for speed, usually as large as the hardware handles well. If you change it, tune the learning rate again [S472].

**Three roles.** When you compare two ideas, sort your settings [S472]:

- **Scientific**: the one you want to learn about, such as "with or without dropout"
- **Nuisance**: settings that must be tuned again for each version, or the comparison is unfair. The learning rate is nearly always one of them
- **Fixed**: settings that stay the same in all trials. Your conclusion holds only for these values

### Random and guided search

The obvious method is a **grid**: choose a few values for each hyperparameter and try every combination. With 3 values for each of 5 hyperparameters, that is 3⁵ = **243** trials. Worse, most of them repeat values that you have already tried.

![Two scatter plots of dropout against learning rate, with the accuracy beside each of nine points. The grid tries only three learning rates: 0.0001 gives about 15 percent, 0.01 about 92 and 1 gives 10. The random search tries nine learning rates and its best result is 94 percent.](images/topic-6-grid-random.svg)

*What to notice: look at the marks at the bottom. For the same nine trials, the grid tests three learning rates and the random search tests nine.*

In the grid, three trials differ only in dropout, which hardly matters here. They are almost wasted. A study of many datasets found that usually only a few hyperparameters matter, and that they are different ones for different datasets. Random search therefore found networks that were as good or better in a small fraction of the time of a grid [S471]. This picture shows a single small case, and a grid can be lucky too.

**How many trials?** If the best 5% of the space is good enough:

| Trials n | 1 − 0.95ⁿ |
|---|---|
| 10 | 40% |
| 20 | 64% |
| 60 | 95% |

**Use the right scale.** Good learning rates may be 0.0003 or 0.03. If you draw evenly between 0.0001 and 1, about 90% of the draws are above 0.1, and small values almost never appear. Draw the **exponent** evenly instead: 10 to the power of a number between −4 and 0. Then each factor of ten gets the same share. This is a **logarithmic scale**. Use it for the learning rate and for weight decay. Use an even scale for dropout, and doubling steps for the width.

**Look at the edges.** If the best trial lies at the end of your range, the best value may be outside. Move the range and search again.

**Guided search** learns from the trials so far. A well-known method, called TPE, starts with random trials, 30 in the original paper. Then it splits the results into the best few and the rest. It proposes new values that are common among the best and rare among the rest [S476]. In that paper, on one dataset of simple shapes, guided search reached a test error of **14.1%**, against 19.0% for random search, each with up to 200 trials. These are the numbers of the results table. The text of the same paper gives 17% for random search, so treat the size of the gap with care [S476].

Our own very simple version copies the best trial so far and changes it a little.

![Line graph of the best validation accuracy so far against the number of trials, averaged over 20 searches. Both lines are the same for six trials and reach 90 percent. After 20 trials the guided search has 94 percent and random search 93.](images/topic-6-guided.svg)

*What to notice: most of the gain comes in the first five trials. After that, the guided search is ahead by only about one point.*

| | Random search | Guided search |
|---|---|---|
| Good for | exploring, learning what matters | squeezing out the last gain |
| Many trials at the same time | easy | harder, because it waits for results |
| Danger | wastes trials in bad regions | gets stuck near an early lucky result |

A sensible plan is to explore with random search first and to use a guided search at the end [S472].

### Keeping records

After thirty trials, nobody remembers what trial 12 was. Write one row for each trial, at the moment when it ends. Record at least:

- all the hyperparameters, also those you did not change
- the seed, and which split of the data was used
- the validation result, and the training result if you can
- the version of the code, the date and the time it took
- failed trials too: "learning rate 1 gives 10%" is useful knowledge

A plain CSV file is enough at the beginning. Special programs for tracking experiments do the same with more comfort.

### Fair comparisons

Suppose your new idea reaches 93.5% and the old network 92.8%. Is the idea better? Three questions decide it.

**1. Did both get the same effort?** If you tried 50 settings for your idea and none for the old network, you have measured effort, not the idea. A research team tuned several language networks again, all with the same large automatic search. A standard older network, the LSTM (Module 6), beat the newer ones when it was properly regularised [S474].

**2. Is the difference larger than luck?** Train each version several times with different seeds and compare the mean and the spread. The choice of the data, the starting weights and the hyperparameters all move the result noticeably [S473].

![Dot plot of four versions with 20 runs each. The start version lies between 74 and 86 percent, with a mean of 81. With 30 epochs it lies around 91. With a tuned learning rate it lies around 93, between 91.5 and 94.5. A wider network lies around 93 as well and overlaps completely.](images/topic-6-spread.svg)

*What to notice: "start" against "tuned rate" is a clear win, because the dots do not overlap. The two lowest rows overlap completely, so one run of each could name either as the winner.*

**3. Was the test set kept apart?** Choosing the best of 100 trials makes its validation score too good, because some of its lead was luck. Only a test set that played no part in any choice gives an honest number. Use it once, at the end.

:::key A fair comparison
Same data, same splits, same number of trials, several seeds for each version, and the test set only once.
:::

## Examples

:::example 1. Simple, by hand: is 20 enough?
You accept any setting in the best 10% of the space. With 20 random trials, the chance to find one is 1 − 0.9²⁰ = 1 − 0.12 = **88%**. With 30 trials it is 96%.
:::

:::example 2. In between: reading a small record
Four trials gave: rate 0.001, dropout 0.1: 81%. Rate 0.001, dropout 0.4: 78%. Rate 0.01, dropout 0.1: 92%. Rate 0.01, dropout 0.4: 91%. Raising the rate brought 11 to 13 points. Raising dropout cost 1 to 3 points. So the next trials should look more closely at the learning rate, including values above 0.01.
:::

:::example 3. In between: a gain or luck?
Version A gives 92, 93, 91, 94 and 92 (mean 92.4). Version B gives 93, 92, 94, 93 and 92 (mean 92.8). The means differ by 0.4, but the results of each version differ by 2 to 3 points among themselves. This does not show that B is better.
:::

:::example 4. Realistic: the unfair race
A company wants to replace a simple model for forecasting orders. The new network was tuned for three weeks and has an error of 8.1%. The old model runs with settings from five years ago and has 8.9%. After one afternoon of tuning, the old model reaches 8.2%. The gain is now 0.1 points, and the network costs far more to run. (Made-up numbers.)
:::

## Real-world use

:::realworld Tech: tuning a champion
Before AlphaGo played against Lee Sedol, its hyperparameters were tuned with Bayesian optimisation. In games against itself, the win rate of the latest version rose from **50% to 66.5%** through tuning alone [S475].
:::

:::realworld Research: old networks were underrated
The study of language networks named above [S474] is a warning for every reader of papers. When a new method wins, first ask how carefully the old one was tuned.
:::

:::realworld Medicine: the test set is not a tuning tool
A hospital keeps the data of its last 500 patients apart. If the team looks at them after each trial and changes the settings, those patients become part of the tuning. The reported accuracy is then too good, and the first really new patients pay for it.
:::

:::realworld Finance: many attempts, one lucky winner
Try 200 trading rules on old prices, and some will look excellent by chance alone. The same happens with 200 settings of a network. A report should therefore always say how many were tried.
:::

## Code

### A training function that takes its settings as a dictionary

```python
import math, random, statistics
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
X_train, X_rest, y_train, y_rest = train_test_split(X, y, train_size=400, random_state=0, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0, stratify=y_rest)

START = {"lr": 0.001, "width": 32, "dropout": 0.0, "decay": 0.01, "epochs": 10}

def fit(settings, seed=0):
    unknown = set(settings) - set(START)
    if unknown:
        raise ValueError(f"unknown setting: {sorted(unknown)}")
    s = {**START, **settings}
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, s["width"]), nn.ReLU(), nn.Dropout(s["dropout"]), nn.Linear(s["width"], 10))
    optimiser = torch.optim.AdamW(net.parameters(), lr=s["lr"], weight_decay=s["decay"])
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(s["epochs"]):
        net.train()
        for idx in torch.randperm(len(X_train)).split(32):
            optimiser.zero_grad()
            loss_fn(net(X_train[idx]), y_train[idx]).backward()
            optimiser.step()
    return net.eval()

def accuracy(net, X, y):
    with torch.no_grad():
        return (net(X).argmax(dim=1) == y).float().mean().item()

print("training, validation, test:", len(X_train), len(X_val), len(X_test))
print(f"start settings: {accuracy(fit({}), X_val, y_val):.1%}")
```

Output:

```text
training, validation, test: 400 698 699
start settings: 85.1%
```

- `{**START, **settings}` takes the start settings and replaces those that you give.
- The check at the top stops spelling mistakes. Without it, a wrong name would be ignored and you would believe that you had tried something.

**The settings of our search**

| Setting | Meaning | Start | What changes |
|---|---|---|---|
| `lr` | Learning rate of AdamW | 0.001 | Too small: hardly learns. Too large: fails |
| `width` | Units in the hidden layer | 32 | More units can learn more and take longer |
| `dropout` | Share of units switched off in training | 0.0 | More regularisation |
| `decay` | Weight decay | 0.01 | Larger values keep the weights smaller |
| `epochs` | Length of training | 10 | Too few looks like a bad network |

### First the learning rate alone

```python
for lr in (0.0001, 0.001, 0.01, 0.1, 1.0):
    print(f"lr {lr:<7} {accuracy(fit({'lr': lr}), X_val, y_val):.1%}")
```

Output:

```text
lr 0.0001  15.6%
lr 0.001   85.1%
lr 0.01    92.0%
lr 0.1     91.8%
lr 1.0     10.2%
```

Five short runs already show the useful region. Our start value of 0.001 was too small for ten epochs.

### Drawing on the right scale

```python
rng = random.Random(0)
even = [rng.uniform(0.0001, 1) for _ in range(1000)]
logarithmic = [10 ** rng.uniform(-4, 0) for _ in range(1000)]
for name, values in (("even", even), ("logarithmic", logarithmic)):
    share = [sum(low <= v < 10 * low for v in values) / 1000 for low in (0.0001, 0.001, 0.01, 0.1)]
    print(f"{name:<12}", [f"{s:.0%}" for s in share])
```

Output:

```text
even         ['0%', '1%', '10%', '89%']
logarithmic  ['24%', '25%', '24%', '27%']
```

The four numbers are the shares of the draws between 0.0001 and 0.001, between 0.001 and 0.01, and so on for the next two factors of ten. The even scale spends nearly everything on the last group.

### Random search with a record

```python
import pandas as pd

def draw(rng):
    return {"lr": 10 ** rng.uniform(-4, 0), "width": rng.choice([8, 16, 32, 64]), "dropout": rng.uniform(0, 0.6)}

rng = random.Random(1)
record = []
for trial in range(12):
    settings = draw(rng)
    net = fit(settings, seed=0)
    record.append({"trial": trial, "seed": 0, **settings,
                   "train": accuracy(net, X_train, y_train), "val": accuracy(net, X_val, y_val)})

table = pd.DataFrame(record).sort_values("val", ascending=False)
table.to_csv("trials.csv", index=False)
print(table.round(4).to_string(index=False))
```

Output:

```text
 trial  seed     lr  width  dropout  train    val
     1     0 0.0096     64   0.2833 0.9800 0.9341
    11     0 0.0510     64   0.5713 0.9550 0.9198
     2     0 0.0033     16   0.0563 0.8800 0.8453
     8     0 0.0033     16   0.5814 0.8025 0.7923
     9     0 0.0801     16   0.4582 0.7625 0.7092
     5     0 0.0012     16   0.3547 0.6000 0.5788
     4     0 0.1120      8   0.4175 0.4850 0.4613
     3     0 0.0001     64   0.2597 0.3825 0.3653
     6     0 0.0003     32   0.0184 0.3250 0.2966
     0     0 0.0003      8   0.1530 0.1900 0.1877
     7     0 0.0001      8   0.5635 0.1525 0.1404
    10     0 0.5710     16   0.2074 0.0975 0.0989
```

- **pandas** is a library for tables (`pip install pandas`). A `DataFrame` is a table with named columns.
- `random.Random(1)` is a generator of its own, so the same trials come out each time.
- `to_csv` writes the record to a file that any spreadsheet program can open.
- Read the table from top to bottom and look at the column `lr`. All the good trials lie in one region.

### A small guided search

```python
def near(best, rng):
    lr = best["lr"] * 10 ** rng.gauss(0, 0.3)
    return {"lr": min(1.0, max(0.0001, lr)),
            "width": rng.choice([best["width"], min(64, 2 * best["width"])]),
            "dropout": min(0.6, max(0.0, best["dropout"] + rng.gauss(0, 0.1)))}

rng = random.Random(2)
history = [(r["val"], {k: r[k] for k in ("lr", "width", "dropout")}) for r in record[:6]]
print(f"best of the first 6 random trials: {max(h[0] for h in history):.1%}")
for _ in range(6):
    best = max(history, key=lambda h: h[0])[1]
    settings = near(best, rng)
    history.append((accuracy(fit(settings), X_val, y_val), settings))
print(f"after 6 guided trials:             {max(h[0] for h in history):.1%}")
print(f"best of 12 random trials:          {table['val'].max():.1%}")
```

Output:

```text
best of the first 6 random trials: 93.4%
after 6 guided trials:             94.1%
best of 12 random trials:          93.4%
```

`rng.gauss(0, 0.3)` gives small random steps, and they are made on the logarithmic scale for the learning rate. This is a teaching version. For real projects there are tested libraries for guided search.

### A fair comparison with several seeds

```python
versions = {"start": {}, "tuned rate": {"lr": 0.01}, "tuned rate, dropout 0.2": {"lr": 0.01, "dropout": 0.2}}
for name, settings in versions.items():
    scores = [100 * accuracy(fit(settings, seed=s), X_val, y_val) for s in range(8)]
    print(f"{name:<24} mean {statistics.mean(scores):.1f}  spread {statistics.stdev(scores):.1f}  "
          f"lowest {min(scores):.1f}  highest {max(scores):.1f}")
```

Output:

```text
start                    mean 81.5  spread 3.3  lowest 74.9  highest 85.1
tuned rate               mean 92.5  spread 0.7  lowest 91.5  highest 93.4
tuned rate, dropout 0.2  mean 92.3  spread 1.0  lowest 90.5  highest 93.7
```

`stdev` is the standard deviation: how far a single run typically lies from the mean. Tuning the learning rate brings much more than the spread. Dropout does not.

### The best of many looks too good

```python
val_scores, test_scores = [], []
for seed in range(40):
    net = fit({"lr": 0.01}, seed=seed)
    val_scores.append(accuracy(net, X_val, y_val))
    test_scores.append(accuracy(net, X_test, y_test))

winner = val_scores.index(max(val_scores))
print(f"validation: mean {statistics.mean(val_scores):.1%}, best {val_scores[winner]:.1%}")
print(f"test:       mean {statistics.mean(test_scores):.1%}, the same winner {test_scores[winner]:.1%}")
```

Output:

```text
validation: mean 92.8%, best 94.4%
test:       mean 94.1%, the same winner 95.0%
```

All 40 networks have the **same** settings. The "best" one leads by luck, not because of better settings. Its lead over the average is 1.6 points on the validation set, but only 0.9 on the test set. The more trials you make, the more the best validation score promises. (The test pictures happen to be a little easier here, so all its numbers are higher.)

### Common errors and how to fix them

```python
fit({"learning_rate": 0.01})  # error
```

Output:

```text
ValueError: unknown setting: ['learning_rate']
```

Our own check caught a wrong name. Use `lr`.

```python
random.Random(0).choice({8, 16, 32})  # error
```

Output:

```text
TypeError: 'set' object is not subscriptable
```

`choice` needs something with an order. Use a list instead of a set.

A third error gives no message: a loss of `nan` when the learning rate is far too large. Do not let the search stop. Record the trial as failed and go on.

### Practice examples

**Practice 1.** How many trials do you need for a 95% chance to land in the best 5%?

```python
print(math.ceil(math.log(1 - 0.95) / math.log(1 - 0.05)))
```

Output:

```text
59
```

**Practice 2.** How many trials does a grid with 4 values for each hyperparameter need?

```python
for count in (2, 3, 4, 6):
    print(count, "hyperparameters:", 4 ** count, "trials")
```

Output:

```text
2 hyperparameters: 16 trials
3 hyperparameters: 64 trials
4 hyperparameters: 256 trials
6 hyperparameters: 4096 trials
```

**Practice 3.** Does the best width depend on the learning rate? Try pairs.

```python
for lr in (0.001, 0.01):
    print(lr, {w: f"{accuracy(fit({'lr': lr, 'width': w}), X_val, y_val):.0%}" for w in (8, 32, 128)})
```

Output:

```text
0.001 {8: '27%', 32: '85%', 128: '89%'}
0.01 {8: '83%', 32: '92%', 128: '92%'}
```

With the small rate, the wide network looks far better. With a good rate, much of the difference disappears. This is why the learning rate must be tuned again for each version.

**Practice 4.** Read the record back and answer a question with it.

```python
saved = pd.read_csv("trials.csv")
good = saved[saved["val"] > 0.9]
print(len(good), "good trials, learning rates from", f"{good['lr'].min():.4f} to {good['lr'].max():.4f}")
```

Output:

```text
2 good trials, learning rates from 0.0096 to 0.0510
```

### Small project: a tuning report with a fair baseline

**The task.** A clinic has 30 measurements for each of 569 tumours (a real public dataset in scikit-learn) and asks: "Is a neural network better than a simple model at telling harmful from harmless tumours?" Answer with a short report that a doctor can trust.

**Steps**

1. Split the data into 60% training, 20% validation and 20% test. Normalise with the training data only.
2. Take two baselines: always choosing the more common class, and logistic regression. Logistic regression is a single layer with a sigmoid, without a hidden layer.
3. Give logistic regression and the network the **same number of trials**, 15 each, with random search on a sensible scale.
4. Choose by the validation **loss**. With 114 patients, many trials have exactly the same accuracy, and the loss separates them.
5. Train the chosen network with 5 seeds. Only now use the test set, once.
6. Write the report: the question, data, search space, number of trials, results with spread, and an honest conclusion.

**Hints**

- `StandardScaler` learns the mean and the spread in `fit` and applies them in `transform`.
- The setting of logistic regression is `C`. A **small** `C` means strong regularisation. Draw it on a logarithmic scale.
- In this dataset 0 means harmful and 1 means harmless. Count missed harmful tumours separately, because this error matters most (Module 3, Topic 6).
- One patient in 114 is 0.9 points. Do not celebrate a difference of one patient.

Try it yourself before you read on.

**A checked solution**

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
A, rest, a, b_rest = train_test_split(data.data, data.target, train_size=0.6, random_state=0, stratify=data.target)
V, T, v, t = train_test_split(rest, b_rest, test_size=0.5, random_state=0, stratify=b_rest)
scaler = StandardScaler().fit(A)
A, V, T = (scaler.transform(part) for part in (A, V, T))
print("patients:", len(A), len(V), len(T))

def tumour_net(settings, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(30, settings["width"]), nn.ReLU(), nn.Dropout(settings["dropout"]), nn.Linear(settings["width"], 2))
    optimiser = torch.optim.AdamW(net.parameters(), lr=settings["lr"], weight_decay=0.01)
    inputs, labels = torch.tensor(A, dtype=torch.float32), torch.tensor(a)
    for _ in range(20):
        for idx in torch.randperm(len(inputs)).split(32):
            optimiser.zero_grad()
            nn.functional.cross_entropy(net(inputs[idx]), labels[idx]).backward()
            optimiser.step()
    net.eval()
    def predict(part):
        with torch.no_grad():
            return net(torch.tensor(part, dtype=torch.float32)).double().softmax(dim=1).numpy()
    return predict

TRIALS = 15
rng = random.Random(0)
simple_trials, net_trials = [], []
for _ in range(TRIALS):
    c = 10 ** rng.uniform(-3, 2)
    model = LogisticRegression(C=c, max_iter=5000).fit(A, a)
    simple_trials.append((log_loss(v, model.predict_proba(V)), c))
    settings = {"lr": 10 ** rng.uniform(-4, -1), "width": rng.choice([8, 16, 32, 64]), "dropout": rng.uniform(0, 0.5)}
    net_trials.append((log_loss(v, tumour_net(settings, seed=0)(V)), settings))
best_c = min(simple_trials)[1]
best_net = min(net_trials, key=lambda pair: pair[0])[1]
print(f"logistic regression: C = {best_c:.3f}, validation loss {min(simple_trials)[0]:.3f}")
print("network:", {k: round(x, 4) for k, x in best_net.items()}, f"validation loss {min(net_trials, key=lambda pair: pair[0])[0]:.3f}")
```

Output:

```text
patients: 341 114 114
logistic regression: C = 0.571, validation loss 0.096
network: {'lr': 0.0029, 'width': 32, 'dropout': 0.4839} validation loss 0.098
```

Now the test set, once:

```python
def report(name, answers):
    right = [(p == t).mean() * 100 for p in answers]
    missed = [int(((p == 1) & (t == 0)).sum()) for p in answers]
    low_high = f"{min(right):.1f} to {max(right):.1f}" if len(right) > 1 else "one result"
    print(f"{name:<20} accuracy {statistics.mean(right):.1f}% ({low_high}), missed harmful tumours {missed}")
    return right

common = report("more common class", [t * 0 + 1])
simple = report("logistic regression", [LogisticRegression(C=best_c, max_iter=5000).fit(A, a).predict(T)])
network = report("network, 5 seeds", [tumour_net(best_net, seed=s)(T).argmax(axis=1) for s in range(5)])
print("harmful tumours in the test set:", int((t == 0).sum()))

assert len(A) + len(V) + len(T) == 569
assert len(simple_trials) == len(net_trials) == TRIALS
assert min(simple) > common[0] and min(network) > common[0]
```

Output:

```text
more common class    accuracy 62.3% (one result), missed harmful tumours [43]
logistic regression  accuracy 98.2% (one result), missed harmful tumours [1]
network, 5 seeds     accuracy 97.5% (96.5 to 98.2), missed harmful tumours [2, 1, 2, 2, 1]
harmful tumours in the test set: 43
```

The last three lines are checks. They stop the program if a patient was lost, if the two models had a different number of trials, or if a model is no better than the simplest baseline.

**The report**

> **Question.** Is a small neural network better than logistic regression at telling harmful from harmless tumours?
>
> **Data and method.** 569 patients, split 341 / 114 / 114 at random with equal shares of both classes. Each model had 15 random trials, chosen by validation loss. Searched: `C` from 0.001 to 100; learning rate from 0.0001 to 0.1, width 8 to 64, dropout 0 to 0.5. The test set was used once.
>
> **Results on 114 test patients.** Always "harmless": 62.3%, and all 43 harmful tumours missed. Logistic regression: 98.2%, 1 missed. Network, 5 seeds: mean 97.5%, from 96.5% to 98.2%, 1 or 2 missed.
>
> **Conclusion.** Both models are far better than guessing. We found no advantage of the network. The difference is less than one patient, so we cannot say that it is worse either. We recommend logistic regression, because it is simpler and gives the same answer in every run.
>
> **Limits.** One dataset, one split and a small test set. Neither model has been tested in a clinic.

"No advantage" is a proper result. A report that hides it would lead the clinic to pay for a network that it does not need.

## Common mistakes

:::warning Tuning everything at once
Then you do not know what helped. Begin with the learning rate, and change few things at a time.
:::

:::warning Drawing the learning rate on an even scale
Nearly all the trials are then at large values. Draw the exponent.
:::

:::warning A weak baseline
A new idea with 50 trials against an old one with none proves nothing. Give both the same budget.
:::

:::warning Believing one run
A different seed can change the result by more than your "improvement". Report the mean and the spread.
:::

:::warning Looking at the test set again and again
Each look that leads to a change makes the test result less honest.
:::

## Key points

:::key What to tune first
Get a simple version to work. Then tune the learning rate, the length of training and the size. Finer settings come later.
:::

:::key How to search
Random search tries more values of the settings that matter than a grid does. A guided search helps at the end.
:::

:::key What to write down
Every trial, with all its settings, the seed and the result, including the failures.
:::

:::key When a win counts
Same data, same budget, several seeds, a difference clearly larger than the spread, and a test set used once.
:::

## Exam practice

**Short questions**

1. *What is the difference between a parameter and a hyperparameter? Give one example of each.* (3 marks)

   **Model answer:** A parameter is learned by gradient descent, for example a weight. A hyperparameter is chosen before training and not changed by gradient descent, for example the learning rate.

2. *A grid has 3 learning rates, 4 widths and 2 values of dropout. How many trials are needed, and how many different learning rates are tested?* (2 marks)

   **Model answer:** 3 × 4 × 2 = 24 trials, but only 3 different learning rates.

3. *You make 20 random trials. What is the chance that at least one lies in the best 5% of the space?* (3 marks)

   **Model answer:** 1 − 0.95²⁰ = 1 − 0.36 = 0.64, so about 64%.

4. *Why is the learning rate drawn on a logarithmic scale?* (2 marks)

   **Model answer:** Useful values can lie several factors of ten apart. On a logarithmic scale each factor of ten gets the same share of the trials. On an even scale nearly all of them would be large values.

**Long questions**

5. *A colleague reports: "My new layer reaches 94.1%, the old network only 93.6%, so the layer works." Name four questions that you would ask, and explain why each matters.* (8 marks)

   **Model answer:** First, how many runs were made? One run of each says little, because different seeds can change the result by more than 0.5 points. I would like to see the mean and the spread. Second, did both networks get the same number of tuning trials? Otherwise the gain may come from the effort. In particular, the learning rate should be tuned for both. Third, are the data and the splits the same? A different split can be easier. Fourth, is 94.1% a validation or a test result? If the best of many trials was chosen on the validation set, its result is too good. The chosen version must be measured once on a test set that played no part in any choice. It would also help to know whether the new network is larger or was trained for longer, since that alone could explain the gain.

6. *You have a budget of 40 trials for a new classification task. Describe a plan from the first run to the final number.* (8 marks)

   **Model answer:** Split the data into training, validation and test sets, and put the test set away. Measure a simple baseline. Then train a small, well-known network with the usual settings and check that the training loss falls. Use about 5 trials for the learning rate alone, with one value for each factor of ten. Next, make about 20 random trials over the learning rate on a logarithmic scale, the width, dropout and weight decay, and write every trial down. Check that the best values do not lie at the edge of the range, and move the range if they do. Use about 5 trials close to the best region. Spend the last 10 on repeats: 5 seeds for the best version and 5 for the tuned baseline or the second-best version. Compare the means and the spread. Finally, measure the chosen version once on the test set, and report the result together with the number of trials and the search space.

## Sources

- [S471] Bergstra and Bengio, "Random Search for Hyper-Parameter Optimization", 2012
- [S472] Godbole and others, "Deep Learning Tuning Playbook", 2023
- [S473] Bouthillier and others, "Accounting for Variance in Machine Learning Benchmarks", 2021
- [S474] Melis, Dyer and Blunsom, "On the State of the Art of Evaluation in Neural Language Models", 2017
- [S475] Chen and others, "Bayesian Optimization in AlphaGo", 2018
- [S476] Bergstra and others, "Algorithms for Hyper-Parameter Optimization", 2011

The digit data are from Alpaydin and Kaynak, 1998 [S9]. Links and notes are in `sources.md`. The graphs are made by `images/topic-6-graphs.py`.
