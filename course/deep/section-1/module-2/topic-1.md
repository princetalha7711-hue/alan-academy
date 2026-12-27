# Topic 1: Measuring the error: loss functions

## What you will learn

By the end of this topic you can:

- say what a loss is, and why a network needs one
- work out mean squared error and cross-entropy by hand and in code
- explain what each loss punishes hard, and what it nearly forgives
- choose a loss that fits the task and the output layer
- avoid the three usual bugs: a wrong shape, the logarithm of zero, and scores that overflow

**What you need first:** Module 1. You should know what a forward pass is, and what sigmoid and softmax do.

## The idea in plain words

At the end of Module 1, a network could turn numbers into an answer. The answer was usually poor, because nobody had chosen good weights. Before we can improve the weights, we need to know how bad the answer is. "Quite bad" is not enough. We need one number.

That number is called the **loss**. A high loss means bad answers, and a low loss means good ones. Learning then has a clear goal: change the weights so that the loss goes down.

**An everyday comparison.** Think of a driving test. The examiner writes down penalty points. A small slip costs little, and a dangerous mistake costs a lot. At the end there is one total, and the learner wants it to be low.

**Where the comparison stops being true.** An examiner can use common sense and forgive a slip made for a good reason. A loss cannot. It follows its formula exactly, and the network will lower that formula even when you meant something else. So the choice of the formula is your responsibility.

## Formal definition

:::definition Loss function
A **loss function** takes a prediction and the true answer, and gives one number that says how bad the prediction is. The losses in this topic are never negative, and they are 0 only for a perfect prediction.
:::

:::definition Cost
The **cost** is the average of the losses over a set of examples. It depends on the weights and biases of the network. In everyday speech, people say "loss" for this too.
:::

:::formula Mean squared error (MSE)
**MSE = (1/n) · Σ (ŷᵢ − yᵢ)²**

- *n*: how many examples there are
- *i*: the number of the example, from 1 to *n*
- ŷᵢ (say "y hat"): the prediction for example *i*
- yᵢ: the true value for example *i*
- Σ: add up over all the examples
:::

:::formula Cross-entropy for one example
**L = −ln(p)**

- L: the loss for this example
- *p*: the probability that the network gave to the **right** class
- ln: the natural logarithm, explained below
:::

These definitions follow *Dive into Deep Learning*, sections 2.1.1 and 3.1.2 [S201] [S202]. Some books put a ½ in front of the squared error. This makes later formulas shorter. It halves every value, but the best weights stay the same [S201].

## How it works

### What a loss is

A loss compares two things: what the network said and what was true. It needs examples with known answers. The steps are always the same:

1. Send the examples through the network and collect the predictions.
2. Work out the loss of each example.
3. Take the average.

**Why the average, and not the sum?** With a sum, twice as many examples would give about twice the loss, even if the network were equally good. An average can be compared between a small set and a large one [S201].

**Why not just count the mistakes?** Counting mistakes tells you how useful a classifier is, but it is a poor guide for learning. Suppose a network gives the right class a probability of 0.30, and a small change of a weight raises it to 0.35. That is progress, but the answer is still wrong, so the count does not move. A good loss moves a little with every small improvement. Then we can always tell which direction is better.

So keep two words apart. The **loss** guides the learning. A **metric**, such as accuracy, tells people how good the result is.

### Mean squared error

Use this when the network predicts an amount: a price, a temperature, a length of stay. The **error** of one example is the prediction minus the true value. Square it, and then take the average.

Here are three houses, with prices in thousands:

| House | True *y* | Predicted ŷ | Error ŷ − y | Squared error |
|---|---|---|---|---|
| A | 200 | 210 | 10 | 100 |
| B | 150 | 140 | −10 | 100 |
| C | 300 | 330 | 30 | 900 |

MSE = (100 + 100 + 900) / 3 = **366.7**.

Squaring does two jobs. First, minus signs disappear. Without squaring, the errors +10 and −10 would cancel and look perfect. Second, large errors count far more than small ones. House C is 3 times as far off as house A, but it adds 9 times as much.

![Six points and a sloping line. A vertical distance joins each point to the line, and a square is drawn on each distance. One point lies far from the line and its square is much larger than all the others.](images/topic-1-squares.svg)

*What to notice: each error becomes the side of a square. The one distant point owns most of the total area.*

The unit of MSE is squared too: here it is "thousands squared", which nobody can picture. For reports, take the square root. The result is the **root mean squared error** (RMSE). Here it is √366.7 = **19.1** thousand.

:::definition Mean absolute error
The **mean absolute error** (MAE) is the average size of the errors, without their signs: MAE = (1/n) · Σ |ŷᵢ − yᵢ|.
:::

For the three houses, MAE = (10 + 10 + 30) / 3 = 16.7 thousand.

MSE and MAE disagree about what "best" means. Imagine that you must give one single guess for five waiting times: 2, 3, 4, 5 and 26 minutes. MSE is lowest at their mean, 8. MAE is lowest at their median, 4 [S201].

![Two curves over the size of a single guess from 0 to 14. The squared curve is a smooth bowl with its lowest point at 8, the mean. The absolute curve is made of straight pieces with its lowest point at 4, the median.](images/topic-1-mean-median.svg)

*What to notice: one unusual value of 26 pulls the best guess for MSE up to 8. The best guess for MAE stays at 4.*

A value that lies far from the rest is called an **outlier**. If your outliers are typing errors, MSE will chase them. If they are the costly cases that you most want to get right, that is exactly what you need.

### Cross-entropy

Use this when the network chooses a class. Its last layer gives probabilities, for example from softmax (Module 1, Topic 4). We ask one question: **how much probability did the network give to the right class?**

We need a small tool first. The **natural logarithm**, ln, undoes the exponential function that you met in softmax: if e^x = p, then ln(p) = x. For this topic, three facts are enough:

- ln(1) = 0
- the ln of a number between 0 and 1 is negative
- the closer the number is to 0, the more negative its ln becomes, without any limit

Put a minus sign in front, and you have a penalty that is 0 for full confidence in the right class, and grows as that probability shrinks.

| Probability of the right class | Loss −ln(p) |
|---|---|
| 1.00 | 0 |
| 0.90 | 0.105 |
| 0.50 | 0.693 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |

![A falling curve of loss against the probability given to the right class. The loss is 0.1 at probability 0.9, 0.7 at 0.5, 2.3 at 0.1 and 4.6 at 0.01, where the curve shoots up.](images/topic-1-crossentropy.svg)

*What to notice: from 0.9 to 0.5 the loss grows by only 0.6. From 0.1 to 0.01 it grows by 2.3. Being confident and wrong is what costs most.*

**Where does the logarithm come from?** Suppose that a network gives the right answers of three examples the probabilities 0.9, 0.5 and 0.8. If the examples do not influence one another, the probability of getting all three right is 0.9 × 0.5 × 0.8 = 0.36. We would like this product to be large. But with thousands of examples, the product becomes too small for a computer to store. The logarithm turns a product into a sum: ln(0.9) + ln(0.5) + ln(0.8) = ln(0.36). So making the product large is the same as making the sum of −ln(p) small [S202].

**The full formula for several classes.** Write the true answer as a one-hot vector **y** (Module 1, Topic 2) and the predicted probabilities as **ŷ**.

:::formula Cross-entropy with K classes
**L = −Σₖ yₖ · ln(ŷₖ)**

- *K*: how many classes there are
- *k*: the number of the class, from 1 to *K*
- yₖ: 1 for the right class, 0 for every other class
- ŷₖ: the probability that the network gave to class *k*
:::

Because yₖ is 0 for all the wrong classes, only one term is left: −ln of the probability of the right class.

**Two classes.** For a yes or no question, the network needs only one output, *p* = the probability of "yes". Then "no" has the probability 1 − p.

:::formula Binary cross-entropy
**L = −( y · ln(p) + (1 − y) · ln(1 − p) )**

- *y*: 1 if the true answer is yes, 0 if it is no
- *p*: the predicted probability of yes
:::

If y = 1, the second part disappears. If y = 0, the first part disappears [S204].

**A useful check.** A network that knows nothing about 10 classes gives each one about 0.1. Its loss is −ln(0.1) = **2.303**. If the loss before training is far above ln(K), look for a mistake, or for starting weights that are too large.

### Choosing a loss

Three questions decide: What do you predict? What does the last layer give? Which errors hurt most?

| You predict | Last layer | Usual loss |
|---|---|---|
| An amount | One output, no activation | Mean squared error |
| An amount, with outliers that you do not trust | One output, no activation | Mean absolute error, or Huber |
| Yes or no | One output with sigmoid | Binary cross-entropy |
| One of K classes | K outputs with softmax | Cross-entropy |
| Several labels that can be true together | K outputs, each with sigmoid | Binary cross-entropy for each label, then the average |

The **Huber loss** is a mixture. It squares small errors, and treats large errors more gently, like MAE [S201].

**Why not use squared error for classes?** Imagine a sigmoid output for an example whose true answer is 1. The network is badly wrong: the raw score is −6, so p = 0.0025. With squared error, the loss is almost 1, which is close to the highest value it can have. Now look at the shape of the curve at that place.

![Two curves of loss against the raw score for an example whose true answer is 1. Squared error is nearly flat at a loss of 1 for scores below minus 4. Cross-entropy keeps rising in an almost straight line as the score becomes more negative.](images/topic-1-flat.svg)

*What to notice: on the left, where the network is most wrong, the squared error curve is almost flat. A small change of the score hardly changes the loss.*

Here it is in numbers. Let the score improve by 1, from −6 to −5. Squared error falls only from 0.995 to 0.987. Cross-entropy falls from 6.00 to 5.01.

A flat curve gives no hint about which way to go. The network could stay stuck at a very wrong answer. Cross-entropy stays steep there, because its logarithm undoes the exponential inside sigmoid and softmax. This is a main reason why it is the usual choice [S203]. In Topic 2 you will learn to measure such slopes.

:::key Match the loss to the output
Amounts: linear output with squared error. Classes: sigmoid or softmax with cross-entropy.
:::

**When one class is rare.** Suppose that 1 picture in 100 shows an illness. A network can reach a low average loss by saying "healthy" almost every time. One answer is to give each class a **weight** in the loss, with a larger weight for the rare class. You will see this in the medical example below, and in the code.

## Examples

:::example 1. Simple: two weather forecasts
It rained. Forecaster A had said 80% for rain, and B had said 40%. The losses are −ln(0.8) = 0.223 and −ln(0.4) = 0.916. A gets the smaller penalty. On a dry day, A would pay −ln(0.2) = 1.609 and B only −ln(0.6) = 0.511.
:::

:::example 2. By hand: three classes
The scores for cat, dog and bird are turned into probabilities (0.7, 0.2, 0.1). The true class is dog, so **y** = (0, 1, 0). Then L = −(0 × ln 0.7 + 1 × ln 0.2 + 0 × ln 0.1) = −ln(0.2) = **1.609**. If the true class were cat, the loss would be −ln(0.7) = 0.357.
:::

:::example 3. In between: same accuracy, different loss
Two networks answer four yes or no questions, and the right answer is always yes. Network A says 0.51 each time. Network B says 0.95 each time. Both are right four times out of four. But the loss of A is 0.673 and the loss of B is 0.051. The loss sees that A was nearly guessing.
:::

:::example 4. Realistic: disease progression
In a public dataset, **442** people with diabetes have a score that measures how far the disease had progressed after one year [S208]. If you predict the average score, 152, for everybody, the MSE is about 5,930 and the RMSE is 77. This is the number to beat. A model with an RMSE of 80 would be worse than no model at all.
:::

## Real-world use

:::realworld Medicine: rare findings in X-rays
The team behind CheXNet trained a network to find pneumonia in chest X-rays. Their loss was a weighted binary cross-entropy. The weight of the positive cases was the share of negative cases, and the other way round, so the rarer kind of picture counted more [S206].
:::

:::realworld Tech and advertising: clicks
Staff at Facebook described in 2014 how they judged predictions of clicks. They used the average cross-entropy, divided by the value that you would get by always predicting the average click rate. A result below 1 means that the model beats this simple guess. Without the division, a low loss could simply mean that clicks are rare [S207].
:::

:::realworld Business: two kinds of error
Imagine a bakery that predicts tomorrow's bread sales. Throwing away one loaf costs 1 coin. Missing one sale costs 3 coins. Both MSE and MAE treat the two as equal. The bakery can write its own loss, with 3 times the penalty when the prediction is too low.
:::

## Code

The code uses NumPy, and checks our own functions against scikit-learn 1.9.1.

### Mean squared error in one line

```python
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, log_loss

y = np.array([200., 150., 300.])
yhat = np.array([210., 140., 330.])

def mse(yhat, y):
    return ((yhat - y) ** 2).mean()

print("errors:", yhat - y)
print("squared:", (yhat - y) ** 2)
print("MSE:", round(mse(yhat, y), 1), " scikit-learn:", round(mean_squared_error(y, yhat), 1))
print("RMSE:", round(mse(yhat, y) ** 0.5, 1))
print("MAE:", round(np.abs(yhat - y).mean(), 1))
```

Output:

```text
errors: [ 10. -10.  30.]
squared: [100. 100. 900.]
MSE: 366.7  scikit-learn: 366.7
RMSE: 19.1
MAE: 16.7
```

- `yhat - y` subtracts entry by entry and gives one error for each house.
- `** 2` squares every entry, and `.mean()` gives one number.
- The result is the 366.7 that we found by hand. scikit-learn wants the true values **first**.

**The settings of `mean_squared_error`** [S205]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `y_true`, `y_pred` | True and predicted values | They must be given | Both need the same shape |
| `sample_weight` | How much each example counts | `None`: all count equally | A larger weight makes the errors of that example count more |
| `multioutput` | What to do when each example has several outputs | `'uniform_average'` | `'raw_values'` gives one error for each output column |

```python
print("equal weights: ", round(mean_squared_error(y, yhat), 1))
print("house C half as important:", round(mean_squared_error(y, yhat, sample_weight=[1, 1, 0.5]), 1))
two = np.array([[1., 10.], [2., 20.]])
print("one error per column:", mean_squared_error(two, two + [1, 3], multioutput="raw_values"))
```

Output:

```text
equal weights:  366.7
house C half as important: 260.0
one error per column: [1. 9.]
```

With half the weight on house C, its large error matters less, and the loss falls. It is a weighted average: (100 + 100 + 0.5 × 900) / 2.5 = 260.

### What one outlier does

```python
t = np.array([2., 3., 4., 5., 26.])
guesses = np.arange(0, 15)
mse_all = [mse(g, t) for g in guesses]
mae_all = [np.abs(g - t).mean() for g in guesses]
print("best guess for MSE:", guesses[np.argmin(mse_all)], " mean:", t.mean())
print("best guess for MAE:", guesses[np.argmin(mae_all)], " median:", np.median(t))
```

Output:

```text
best guess for MSE: 8  mean: 8.0
best guess for MAE: 4  median: 4.0
```

`np.argmin` gives the position of the smallest value. We tried every whole number from 0 to 14, and the code confirms the picture above.

### Cross-entropy from probabilities

```python
P = np.array([[0.7, 0.2, 0.1],
              [0.1, 0.8, 0.1],
              [0.2, 0.2, 0.6]])
labels = np.array([1, 1, 2])

right = P[np.arange(3), labels]
print("probability of the right class:", right)
print("losses:", np.round(-np.log(right), 3))
print("average:", round(-np.log(right).mean(), 4), " scikit-learn:", round(log_loss(labels, P, labels=[0, 1, 2]), 4))

Y = np.eye(3)[labels]
print("with one-hot vectors:", round(-(Y * np.log(P)).sum(axis=1).mean(), 4))
```

Output:

```text
probability of the right class: [0.2 0.8 0.6]
losses: [1.609 0.223 0.511]
average: 0.7811  scikit-learn: 0.7811
with one-hot vectors: 0.7811
```

- `np.log` is the **natural** logarithm, ln.
- `P[np.arange(3), labels]` takes one entry from each row: row 0 column 1, row 1 column 1, row 2 column 2.
- The one-hot version follows the formula with Σ and gives the same answer.

**The settings of `log_loss`** [S204]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `y_true` | The true labels | It must be given | |
| `y_proba` | Predicted probabilities | It must be given | One column: the probability of the positive class. Older versions call it `y_pred` |
| `normalize` | Average or sum | `True`: average | `False` adds the losses up |
| `sample_weight` | How much each example counts | `None` | Used for rare classes |
| `labels` | All class names | `None`: taken from `y_true` | Needed when a class is missing from `y_true` |

```python
y2 = np.array([0, 0, 0, 1])
p2 = np.array([0.1, 0.2, 0.1, 0.3])
print("average:", round(log_loss(y2, p2), 3))
print("sum:    ", round(log_loss(y2, p2, normalize=False), 3))
print("rare class counts 3 times:", round(log_loss(y2, p2, sample_weight=[1, 1, 1, 3]), 3))
```

Output:

```text
average: 0.409
sum:     1.638
rare class counts 3 times: 0.674
```

Look at the last line. The one positive case was predicted badly, with only 0.3. When it counts 3 times, the loss rises, and a network trained with this loss would care more about it.

### A safe binary cross-entropy

```python
def bce(p, y, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

sure_and_wrong = np.array([0.0])
one = np.array([1.0])
for eps in (1e-15, 1e-7, 1e-3):
    print(f"eps = {eps:.0e}  loss = {bce(sure_and_wrong, one, eps):.2f}")
```

Output:

```text
eps = 1e-15  loss = 34.54
eps = 1e-07  loss = 16.12
eps = 1e-03  loss = 6.91
```

If *p* is exactly 0 and the answer is yes, ln(0) is minus infinity. `np.clip` moves *p* a tiny step `eps` away from 0 and 1. The size of `eps` sets the highest loss that one example can have: with 1e-15 it is 34.54, and with 1e-3 only 6.91. scikit-learn does the same kind of clipping [S204].

### Starting from raw scores

Raw scores, before softmax, are also called **logits**. Large scores can break a simple softmax.

```python
def ce_from_scores(z, labels):
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -log_p[np.arange(len(labels)), labels].mean()

z = np.array([[1000., 990., 0.]])
with np.errstate(all="ignore"):
    simple = np.exp(z) / np.exp(z).sum()
print("simple softmax:", simple)
print("loss for class 0:", round(ce_from_scores(z, [0]), 6))
print("loss for class 1:", round(ce_from_scores(z, [1]), 6))
```

Output:

```text
simple softmax: [[nan nan  0.]]
loss for class 0: 4.5e-05
loss for class 1: 10.000045
```

- e^1000 is too large for the computer and becomes infinity. Infinity divided by infinity is `nan`, "not a number".
- Subtracting the largest score from all of them does not change the softmax result, but now the largest exponent is 0 [S210].
- We then calculate ln(softmax) directly, without storing a tiny probability first. PyTorch does this for you, as you will see in Module 3.

### Common errors and how to fix them

**A quiet shape mistake.** Predictions often have shape (n, 1), and true values shape (n,).

```python
pred = np.array([[1.], [2.], [3.]])
true = np.array([1., 2., 3.])
print("wrong:", round(mse(pred, true), 3), " because the errors have shape", (pred - true).shape)
print("right:", mse(pred.reshape(-1), true))
```

Output:

```text
wrong: 1.333  because the errors have shape (3, 3)
right: 0.0
```

The predictions are perfect, but broadcasting made 9 differences instead of 3. Make the shapes equal first.

**A class is missing.**

```python
log_loss([1, 1], [0.9, 0.8])  # error
```

Output:

```text
ValueError: y_true contains only one label (1). Please provide the list of all expected class labels explicitly through the labels argument.
```

Only one kind of label is present, so scikit-learn cannot know the other. Name them all:

```python
print(round(log_loss([1, 1], [0.9, 0.8], labels=[0, 1]), 3))
```

Output:

```text
0.164
```

**Zero times infinity.** The term for a wrong class should be 0. But if that class has probability 0, the computer works out 0 × (−∞).

```python
with np.errstate(all="ignore"):
    print("0 * log(0) =", 0 * np.log(0.0))
print("after clipping:", 0 * np.log(np.clip(0.0, 1e-15, 1)))
```

Output:

```text
0 * log(0) = nan
after clipping: -0.0
```

One `nan` spoils the whole average. Clip, or pick out the right class only.

### Practice examples

**Practice 1.** Which model is better by MSE, and which by MAE?

```python
truth = np.array([10., 10., 10., 10.])
A = np.array([12., 8., 12., 8.])
B = np.array([10., 10., 10., 17.])
for name, m in (("A", A), ("B", B)):
    print(name, "MSE", mse(m, truth), " MAE", np.abs(m - truth).mean())
```

Output:

```text
A MSE 4.0  MAE 2.0
B MSE 12.25  MAE 1.75
```

A is always a little wrong. B is perfect three times and far off once. The two losses choose different winners.

**Practice 2.** What is the loss of a network that knows nothing about 10 classes?

```python
print(round(ce_from_scores(np.zeros((1, 10)), [3]), 3), round(np.log(10), 3))
```

Output:

```text
2.303 2.303
```

**Practice 3.** Write the bakery's loss from the real-world section. A missing loaf costs 3 coins, and a wasted loaf 1.

```python
def bakery(yhat, y):
    short = np.maximum(y - yhat, 0)
    waste = np.maximum(yhat - y, 0)
    return (3 * short + waste).mean()

sales = np.array([40, 50, 60, 70, 80])
costs = [bakery(g, sales) for g in range(40, 81)]
print("mean sales:", sales.mean(), " best amount to bake:", 40 + int(np.argmin(costs)))
```

Output:

```text
mean sales: 60.0  best amount to bake: 70
```

Because running out is expensive, the best plan bakes more than the average.

**Practice 4.** Beat the simple guess on real data. Use the body mass index (BMI) to predict disease progression, with a line that we choose by eye.

```python
from sklearn.datasets import load_diabetes
data = load_diabetes(scaled=False)
bmi, prog = data.data[:, 2], data.target
print("always the mean:  RMSE", round(mse(prog.mean(), prog) ** 0.5, 1))
print("8 * bmi - 60:     RMSE", round(mse(8 * bmi - 60, prog) ** 0.5, 1))
print("10 * bmi - 113.5: RMSE", round(mse(10 * bmi - 113.5, prog) ** 0.5, 1))
```

Output:

```text
always the mean:  RMSE 77.0
8 * bmi - 60:     RMSE 63.2
10 * bmi - 113.5: RMSE 62.4
```

The numbers 10 and −113.5 were chosen by trying. Topic 3 shows how to find the best ones without guessing.

## Common mistakes

:::warning Comparing losses of different kinds
An MSE of 0.5 is not better than a cross-entropy of 0.7. They measure different things. Compare a loss only with the same loss on the same data.
:::

:::warning Forgetting the unit
If you predict in metres instead of centimetres, MSE becomes 10,000 times smaller, and the model is no better.
:::

:::warning Taking the wrong probability
Cross-entropy uses the probability of the **right** class, not the largest one. The largest one would reward a confident mistake.
:::

:::warning Using softmax for labels that can be true together
A photo can show a dog and a car. Softmax makes the probabilities compete, because they add up to 1. Use one sigmoid for each label.
:::

:::warning Trusting a low loss without a simple comparison
First work out the loss of a simple guess: the mean for amounts, the class shares for classes. A model is useful only if it does better.
:::

## Key points

:::key One number to lower
A loss turns "how wrong?" into one number. Training means changing the weights to lower it.
:::

:::key Mean squared error
Average of the squared errors. It is for amounts, large errors dominate, and its best constant guess is the mean.
:::

:::key Cross-entropy
−ln of the probability of the right class. It is for classes, and it punishes confident mistakes hardest.
:::

:::key Loss and metric
The loss guides the learning and must change smoothly. The metric, such as accuracy, is for people.
:::

:::key Numbers can break
Clip probabilities, or calculate from raw scores. Check that both shapes are equal.
:::

## Exam practice

**Short questions**

1. *Define a loss function and a cost. How do they differ?* (3 marks)

   **Model answer:** A loss function gives one number that says how bad one prediction is, compared with the true answer. The cost is the average of these losses over a set of examples. So the loss belongs to one example, and the cost to the whole set.

2. *Predictions are 4, 7 and 1. True values are 5, 5 and 1. Find MSE and MAE.* (3 marks)

   **Model answer:** The errors are −1, 2 and 0. MSE = (1 + 4 + 0) / 3 = 1.67. MAE = (1 + 2 + 0) / 3 = 1.

3. *A network gives (0.25, 0.60, 0.15) for three classes. The third class is right. Write the cross-entropy, and say whether it is larger or smaller than for a uniform guess.* (3 marks)

   **Model answer:** L = −ln(0.15) = 1.897. A uniform guess gives −ln(1/3) = 1.099. The loss is larger, so this prediction is worse than knowing nothing.

4. *Why is accuracy a poor guide for changing weights?* (2 marks)

   **Model answer:** Accuracy only counts right answers. A small change of a weight usually changes no answer, so accuracy stays the same and does not show whether the change helped.

**Long questions**

5. *Compare MSE and MAE. Discuss outliers, the best constant guess and the unit, and give one task for each.* (8 marks)

   **Model answer:** MSE averages the squared errors, and MAE averages their sizes. Because of the square, an error that is 10 times as large adds 100 times as much to MSE, but only 10 times as much to MAE. So one outlier can dominate MSE. The best constant guess is the mean for MSE and the median for MAE. The mean moves with an outlier, and the median hardly does. MSE has a squared unit, so people report its square root, RMSE. MAE keeps the unit of the data. MSE fits a task in which large errors are especially harmful, such as the load on a bridge. MAE fits data with faulty measurements, such as delivery times with typing errors.

6. *A yes or no classifier has a sigmoid output. Explain why cross-entropy is preferred to squared error. Use an example with true answer 1 and p = 0.01.* (8 marks)

   **Model answer:** With squared error, the loss is (0.01 − 1)² = 0.98. The highest possible value is 1, so the loss is near its limit. In this region the sigmoid is almost flat, so a small change of the raw score hardly changes the loss, and learning gets almost no signal, although the answer is very wrong. With cross-entropy, the loss is −ln(0.01) = 4.605, and it keeps growing without limit as p falls. The logarithm undoes the exponential in the sigmoid, so the curve is still steep when the network is wrong. It becomes flat only when the answer is right. So the network gets a strong signal exactly when it needs one.

## Sources

- [S201] *Dive into Deep Learning*, section 2.1, "Linear Regression"
- [S202] *Dive into Deep Learning*, section 3.1, "Softmax Regression"
- [S203] Goodfellow, Bengio and Courville, *Deep Learning*, 2016, chapter 6
- [S204] scikit-learn 1.9.1, documentation of `log_loss`
- [S205] scikit-learn 1.9.1, documentation of `mean_squared_error`
- [S206] Rajpurkar and others, CheXNet, 2017
- [S207] He and others, predicting clicks on ads, 2014
- [S208] The diabetes dataset, as shipped with scikit-learn
- [S210] Goodfellow, Bengio and Courville, *Deep Learning*, 2016, chapter 4

Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
