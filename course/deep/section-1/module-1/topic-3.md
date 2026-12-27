# Topic 3: The artificial neuron

## What you will learn

By the end of this topic you can:

- explain what weights and a bias do, in words and in numbers
- calculate the output of a neuron by hand and in code
- draw the line at which a neuron changes its mind
- say which problems one neuron can solve, and prove that one famous problem is out of its reach
- run many neurons on many examples with one matrix product

**What you need first:** Topic 2, above all the dot product, the shape rule and broadcasting.

## The idea in plain words

A neuron makes one small decision. It receives a few numbers, decides how much each one counts, adds everything up, and compares the total with a limit.

**An everyday comparison.** A café owner decides each morning whether to open the terrace. Warm weather speaks for it. Wind speaks against it. The owner does not treat both alike: each degree counts for more than each kilometre per hour of wind. And the owner is a little lazy, so the weather must be good enough to be worth the work. If the reasons for are stronger than the reasons against plus the laziness, the terrace opens.

This gives us all the parts of a neuron:

| In the café | In the neuron |
|---|---|
| Temperature and wind | The **inputs** |
| How much each one counts | The **weights** |
| The owner's laziness | The **bias** |
| Open or stay closed | The **output** |

**Where the comparison stops being true.** The owner knows what wind is and can think of new reasons. A neuron only multiplies and adds. It does not know what its inputs mean, and it cannot consider anything that is not in them.

**And the brain?** The name comes from nerve cells. An early model by McCulloch and Pitts, in **1943**, was inspired by them, and a person had to set its weights. Rosenblatt's **perceptron**, in **1958**, could learn its weights from examples [S1, S105]. Real nerve cells do something quite different from the neurons in today's networks, and deep learning does not try to copy the brain [S1]. Think of "neuron" as a name, not as a description.

## Formal definition

:::definition Artificial neuron
An **artificial neuron** is a function that takes a vector of inputs, forms a weighted sum of them, adds a bias, and passes the result through a function called the **activation function**.
:::

:::definition Weight
A **weight** is a parameter that multiplies one input. It says how much, and in which direction, that input moves the result.
:::

:::definition Bias
A **bias** is a parameter that is added to the weighted sum. It moves the result up or down by the same amount for every example, whatever the inputs are.
:::

:::formula The neuron
**z = w₁x₁ + w₂x₂ + … + wₙxₙ + b = w · x + b**

**a = f(z)**

- **x**: the inputs, a vector with *n* entries
- **w**: the weights, one for each input
- *b*: the bias, a single number
- *z*: the weighted sum with the bias added, also called the **pre-activation**
- *f*: the activation function
- *a*: the output of the neuron, also called its **activation**
:::

The weighted sum with a bias follows *Dive into Deep Learning* [S103]. The activation function is the subject of Topic 4. In this topic we use the simplest one, a yes or no:

:::formula The step function
**f(z) = 1 if z > 0, and 0 otherwise**

- *z*: the pre-activation
- 1 means "yes", and we say that the neuron **fires**; 0 means "no"
:::

## How it works

### Weights and bias

![A neuron drawn as a flow from left to right. The input temperature 25 is multiplied by weight 2, and the input wind 10 by weight minus 1. A circle adds the results and the bias of minus 30 and gets z equals 10. A box checks whether z is above 0, and the output is 1, open.](images/topic-3-neuron.svg)

*What to notice: every input has its own weight, but the whole neuron has only one bias.*

**The sign of a weight** gives the direction. The weight of temperature is **+2**, so warmer weather pushes towards "open". The weight of wind is **−1**, so wind pushes towards "closed". A weight of 0 means the input is ignored.

**The size of a weight** says how strongly the result reacts. If the temperature rises by 1 degree and the wind stays the same, *z* rises by exactly 2.

:::warning A large weight does not always mean an important input
Size depends on the unit too. Measure the wind in metres per second instead of kilometres per hour, and the numbers become 3.6 times smaller. The weight must then be 3.6 times larger to do the same job. Compare weights only when the inputs have a similar range.
:::

**The bias** sets how easily the neuron says yes. With a bias of −30, the inputs must bring more than 30 points before the neuron fires. In other words, the limit is **−b**. Without a bias, the limit would always be 0, and an input of all zeros could never give anything but *z* = 0.

### The weighted sum

Here are three mornings with the weights (2, −1) and the bias −30, worked by hand:

| Morning | Temperature | Wind | Working | z | Output |
|---|---|---|---|---|---|
| Monday | 25 | 10 | 2×25 − 1×10 − 30 | 10 | 1, open |
| Tuesday | 18 | 20 | 2×18 − 1×20 − 30 | −14 | 0, closed |
| Wednesday | 20 | 10 | 2×20 − 1×10 − 30 | 0 | 0, closed |

Wednesday sits exactly on the limit. Our step function says "above 0", so 0 means no. Some books say "0 or more". Always check which rule is used.

The number *z* tells more than the final yes or no. Monday's 10 is a clear yes. A *z* of 0.1 would also be a yes, but only just.

### What a neuron can and cannot separate

Where does the neuron change its mind? Exactly where *z* = 0:

2 × temperature − wind − 30 = 0, which is the same as **wind = 2 × temperature − 30**.

That is a straight line. On one side the neuron says yes, on the other side no.

![Three straight parallel lines on a chart with temperature on the horizontal axis and wind on the vertical axis. With bias minus 20 the line meets zero wind at 10 degrees, with bias minus 30 at 15 degrees, and with bias minus 45 at 22.5 degrees. Below and to the right of a line the terrace opens. Monday, at 25 degrees and wind 10, is on the open side for minus 20 and minus 30, but not for minus 45.](images/topic-3-bias.svg)

*What to notice: a new bias slides the line without turning it. A new ratio between the weights would turn it.*

:::definition Decision boundary
The **decision boundary** of a neuron is the set of all inputs for which *z* = 0. With two inputs it is a straight line, with three inputs a flat plane, and with more inputs a flat surface that we can no longer draw, called a **hyperplane**.
:::

A set of examples is called **linearly separable** if one such straight boundary puts all the "yes" examples on one side and all the "no" examples on the other.

Now take the simplest inputs of all: two switches, each 0 or 1. Can a neuron learn the rule "both are on" (AND), "at least one is on" (OR), or "exactly one is on" (XOR, short for "exclusive or")?

![Three square charts, each with the four points zero zero, zero one, one zero and one one. For AND, a line cuts off the point one one. For OR, a line cuts off the point zero zero. For XOR the two yes points lie at opposite corners, and no line is drawn because none works.](images/topic-3-gates.svg)

*What to notice: for AND and OR, one line is enough. For XOR, the two "yes" corners lie across from each other.*

| Rule | Weights | Bias | (0, 0) | (0, 1) | (1, 0) | (1, 1) |
|---|---|---|---|---|---|---|
| AND | 1, 1 | −1.5 | −1.5 → 0 | −0.5 → 0 | −0.5 → 0 | 0.5 → 1 |
| OR | 1, 1 | −0.5 | −0.5 → 0 | 0.5 → 1 | 0.5 → 1 | 1.5 → 1 |

**Why XOR is impossible.** Trying many weights and failing would not prove it. A short argument does [S102]. Suppose some *w₁*, *w₂* and *b* did the job. Then all four of these must hold:

1. (0, 0) gives no: *b* ≤ 0
2. (1, 0) gives yes: *w₁* + *b* > 0
3. (0, 1) gives yes: *w₂* + *b* > 0
4. (1, 1) gives no: *w₁* + *w₂* + *b* ≤ 0

Add lines 2 and 3: *w₁* + *w₂* + 2*b* > 0. Add lines 1 and 4: *w₁* + *w₂* + 2*b* ≤ 0. The same number cannot be above 0 and not above 0. So no such weights exist.

:::key The limit of one neuron
One neuron draws one straight boundary. If the "yes" and "no" examples cannot be split by a straight cut, no choice of weights and bias will help.
:::

This limit mattered. The failure on XOR was one of the criticisms that led to the first big loss of interest in neural networks, after a book by Minsky and Papert in **1969** [S1]. The way out is to use several neurons in layers, as you will see in Topics 4 and 5.

### Many neurons at once

One neuron answers one question. Suppose the café owner has three: Open the terrace? Put up the wind screens? Offer iced coffee? All three look at the same two inputs, but each has its own weights and its own bias.

Put the weights side by side in a matrix, **one column for each neuron**. Put the mornings in a matrix, **one row for each example**. One product does everything:

:::formula Many examples, many neurons
**Z = X W + b**

- **X**: the inputs, shape (examples, inputs)
- **W**: the weights, shape (inputs, neurons)
- **b**: the biases, shape (neurons,), added to every row by broadcasting
- **Z**: the results, shape (examples, neurons)
:::

The shape rule from Topic 2 checks the work: (3, **2**) times (**2**, 3) gives (3, 3). The number of inputs matches and disappears.

Some books turn everything round and write **W x + b**, with one row of weights for each neuron. Both are correct. This course keeps one example in each row, as *Dive into Deep Learning* does [S102].

## Examples

:::example 1. Simple: one neuron by hand
Inputs (3, 1), weights (2, −4), bias 1. Then z = 2×3 − 4×1 + 1 = 3. This is above 0, so the neuron fires and gives 1.
:::

:::example 2. In between: finding the boundary
Weights (1, 2) and bias −6. The boundary is x₁ + 2x₂ = 6. It passes through (6, 0) and (0, 3). The point (4, 2) gives z = 4 + 4 − 6 = 2, so it is on the "yes" side. The point (1, 1) gives z = −3, so it is on the "no" side.
:::

:::example 3. In between: the same decision with other numbers
Multiply the weights and the bias of the terrace neuron by 10: weights (20, −10), bias −300. Monday now gives z = 100 instead of 10. Every z is ten times larger, but none changes its sign. The boundary and all the decisions stay the same.
:::

:::example 4. Realistic: a first look at tumour measurements
A public dataset holds measurements of cell samples from **569** breast tumours: **212** malignant (cancer) and **357** benign (not cancer) [S106]. A neuron looks at two of them, the size of the largest cell nuclei and how many dents their outline has. With hand-set weights (1, 50) and bias −24, it agrees with the diagnosis for **94.6%** of the samples. You will build it in the code below.
:::

## Real-world use

:::realworld Finance: the credit scorecard
A credit scorecard gives points for characteristics such as age and income, and adds them up to one score [S108]. This has the form of a weighted sum: if each characteristic becomes a one-hot vector, the points are the weights. A bank then compares the score with a limit, which plays the part of the bias.
:::

:::realworld Tech: will someone click this advertisement?
In **2013** engineers at Google described a system that predicts clicks on advertisements. It forms a weighted sum of the inputs and passes it through one activation function, the sigmoid, which you will meet in Topic 4. The authors call it a single-layer model and say that it has billions of coefficients [S107]. So the idea of one neuron can go a long way when there are enough useful inputs.
:::

:::realworld Medicine: a limit is a choice
In our tumour example, moving the bias from −24 to −20 lowers the number of missed cancers from **27** to **4**, but raises the false alarms from **4** to **63**. No calculation can say which is better. It depends on what each mistake costs a patient. Our neuron is a teaching example and must not be used for diagnosis.
:::

## Code

We only need NumPy, and scikit-learn for one dataset.

### One neuron, three ways

```python
import numpy as np

x = np.array([25, 10])   # temperature, wind
w = np.array([2, -1])
b = -30

z = b
for i in range(len(x)):
    z = z + w[i] * x[i]
print("with a loop:", z)
print("multiply, then add:", (w * x).sum() + b)
print("dot product:", x @ w + b)
print("does it fire?", int(z > 0))
```

Output:

```text
with a loop: 10
multiply, then add: 10
dot product: 10
does it fire? 1
```

- The loop starts at the bias and adds one product for each input. It shows every step, but it is slow for large data.
- `w * x` gives the separate products, and `.sum()` adds them.
- `x @ w` does both at once.
- `z > 0` is `True` or `False`, and `int(...)` turns it into 1 or 0.

### A neuron as a function

```python
def neuron(X, w, b):
    z = X @ w + b
    return np.where(z > 0, 1, 0)

days = np.array([[25, 10], [18, 20], [20, 10]])
print("z:", days @ w + b)
print("open?", neuron(days, w, b))
```

Output:

```text
z: [ 10 -14   0]
open? [1 0 0]
```

The function works for one example or for many. With `days` of shape (3, 2) and `w` of shape (2,), the result has shape (3,): one answer for each morning.

**The settings of our `neuron`**

| Setting | Meaning | What changes |
|---|---|---|
| `X` | One example, or a matrix with one example in each row | More rows give more answers |
| `w` | One weight for each input | Turns the boundary, and says which side is "yes" |
| `b` | The bias | Slides the boundary |

**The settings of `np.where`** [S116]

| Setting | Meaning | If you leave it out | What changes |
|---|---|---|---|
| condition | An array of true and false values | It must be given | Decides, place by place, which value is taken |
| second and third value | What to take where the condition is true, and where it is false | You get the positions of the true entries instead | Try `np.where(z > 0, "open", "closed")` |

### The effect of the bias

```python
for bias in (-10, -20, -30, -40, -50):
    print("bias", bias, "limit", -bias, "->", neuron(days, w, bias))
```

Output:

```text
bias -10 limit 10 -> [1 1 1]
bias -20 limit 20 -> [1 0 1]
bias -30 limit 30 -> [1 0 0]
bias -40 limit 40 -> [0 0 0]
bias -50 limit 50 -> [0 0 0]
```

A more negative bias makes the neuron harder to convince. At −10 all three mornings pass, and at −50 none does.

### The effect of a weight

```python
for wind_weight in (0, -1, -2, -3):
    print("wind weight", wind_weight, "z:", days @ np.array([2, wind_weight]) - 30)
```

Output:

```text
wind weight 0 z: [20  6 10]
wind weight -1 z: [ 10 -14   0]
wind weight -2 z: [  0 -34 -10]
wind weight -3 z: [-10 -54 -20]
```

With a weight of 0 the wind is ignored, and all three mornings give a yes. The stronger the negative weight, the more a windy day is punished. Tuesday, with a wind of 20, falls fastest.

### AND, OR, and a search for XOR

```python
corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
print("AND", neuron(corners, np.array([1, 1]), -1.5))
print("OR ", neuron(corners, np.array([1, 1]), -0.5))

target = np.array([0, 1, 1, 0])
values = np.arange(-3, 3.25, 0.25)
best = 0
for w1 in values:
    for w2 in values:
        for bias in values:
            right = (neuron(corners, np.array([w1, w2]), bias) == target).sum()
            best = max(best, right)
print("settings tried:", len(values) ** 3, "best for XOR:", best, "of 4")
```

Output:

```text
AND [0 0 0 1]
OR  [0 1 1 1]
settings tried: 15625 best for XOR: 3 of 4
```

The search tries **15,625** settings, and none gets more than **3** of the 4 corners right. The search alone proves nothing about the settings we did not try. The argument in the section above covers them all.

### Real measurements

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
names = list(data.feature_names)
cols = [names.index("worst radius"), names.index("worst concave points")]
X = data.data[:, cols]
cancer = (data.target == 0).astype(int)   # in this dataset 0 means malignant
print(X.shape, "malignant:", cancer.sum(), "benign:", (cancer == 0).sum())
print("average, malignant:", X[cancer == 1].mean(axis=0).round(3))
print("average, benign:   ", X[cancer == 0].mean(axis=0).round(3))
```

Output:

```text
(569, 2) malignant: 212 benign: 357
average, malignant: [21.135  0.182]
average, benign:    [13.38   0.074]
```

"Worst" means the average of the three largest values in a sample [S106]. Malignant samples have larger nuclei with more dents, so both weights should be positive. The second measurement is about a hundred times smaller than the first. It needs a much larger weight to have a say, so we take (1, 50).

```python
w = np.array([1, 50])
for b in (-28, -24, -20):
    guess = neuron(X, w, b)
    missed = ((guess == 0) & (cancer == 1)).sum()
    false_alarm = ((guess == 1) & (cancer == 0)).sum()
    print(f"bias {b}: right {(guess == cancer).mean():.1%}, missed cancers {missed}, false alarms {false_alarm}")
```

Output:

```text
bias -28: right 85.6%, missed cancers 82, false alarms 0
bias -24: right 94.6%, missed cancers 27, false alarms 4
bias -20: right 88.2%, missed cancers 4, false alarms 63
```

`&` means "and", place by place. The brackets around each comparison are needed.

![Scatter plot of 569 tumour samples, worst radius against worst concave points. Benign samples gather at the lower left, malignant samples at the upper right. A straight falling line separates most of them, with 27 malignant samples below the line and 4 benign samples above it.](images/topic-3-tumours.svg)

*What to notice: one straight line does most of the work, but the groups overlap, so no line gets every sample right.*

:::warning This result is a little too good
We chose the weights and the bias after looking at the same 569 samples. An honest test needs samples that were kept aside, as Topic 1 explained. Module 3 comes back to this.
:::

### Three neurons, one matrix product

```python
W = np.array([[ 2,  0,   1],     # weights of temperature
              [-1,  1,   0]])    # weights of wind
b = np.array([-30, -15, -22])    # one bias for each neuron
Z = days @ W + b
print("shapes:", days.shape, "@", W.shape, "->", Z.shape)
print(Z)
print(np.where(Z > 0, 1, 0))
```

Output:

```text
shapes: (3, 2) @ (2, 3) -> (3, 3)
[[ 10  -5   3]
 [-14   5  -4]
 [  0  -5  -2]]
[[1 0 1]
 [0 1 0]
 [0 0 0]]
```

Each **row** is a morning and each **column** is a neuron: terrace, wind screens, iced coffee. On Monday the terrace opens and iced coffee is offered, without screens. On Tuesday only the screens are put up. The first column is exactly what the single neuron gave before.

### Common errors and how to fix them

```python
np.array([[25, 10, 60], [18, 20, 80]]) @ np.array([2, -1])  # error
```

Output:

```text
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)
```

The data has 3 inputs, but there are only 2 weights. Every input needs one weight. Add the missing weight, or remove the column.

```python
print("no error, but wrong:", days * np.array([2, -1]) - 30)
```

Output:

```text
no error, but wrong: [[ 20 -40]
 [  6 -50]
 [ 10 -40]]
```

This used `*` instead of `@`. The products were never added up, so there are two numbers for each morning instead of one. Printing the shape would have shown (3, 2) where (3,) was expected.

```python
w_column = np.array([[2], [-1]])
wrong = days @ w_column + np.array([-30, -30, -30])
print("shape with a mixed-up bias:", wrong.shape)
print("shape with one bias:", (days @ w_column + np.array([-30])).shape)
```

Output:

```text
shape with a mixed-up bias: (3, 3)
shape with one bias: (3, 1)
```

A weight matrix with one column gives results of shape (3, 1). The mistake was to give one bias for each *example*. Broadcasting then made a (3, 3) table without any error. There must be one bias for each *neuron*.

### Practice examples

**Practice 1.** Build NOT with one input: 0 becomes 1, and 1 becomes 0.

```python
print(neuron(np.array([[0], [1]]), np.array([-1]), 0.5))
```

Output:

```text
[1 0]
```

**Practice 2.** Build a neuron that fires when at least two of three switches are on.

```python
three = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 0, 0]])
print(neuron(three, np.array([1, 1, 1]), -1.5))
```

Output:

```text
[0 1 1 0]
```

**Practice 3.** Show that multiplying the weights and the bias by the same positive number changes no decision, and that a negative number turns every decision round here.

```python
w, b = np.array([2, -1]), -30
some = np.array([[25, 10], [18, 20], [30, 5], [10, 0]])
print(neuron(some, w, b), neuron(some, 10 * w, 10 * b), neuron(some, -w, -b))
```

Output:

```text
[1 0 1 0] [1 0 1 0] [0 1 0 1]
```

**Practice 4.** Which bias gives the most right answers on the tumour data? Try all half steps from −30 to −18.

```python
scores = {bias: (neuron(X, np.array([1, 50]), bias) == cancer).mean() for bias in np.arange(-30, -17.5, 0.5)}
best = max(scores, key=scores.get)
print("best bias:", float(best), f"right: {scores[best]:.1%}")
```

Output:

```text
best bias: -23.5 right: 95.1%
```

## Common mistakes

:::warning Forgetting the bias
Without a bias, the boundary must pass through the point where all inputs are 0. Many simple rules, such as AND, then become impossible.
:::

:::warning One bias for each input
There is one weight for each input, but one bias for the whole neuron.
:::

:::warning Mixing up the bias and the limit
A neuron with bias −30 fires when the weighted sum is above **+30**. The sign turns round.
:::

:::warning Thinking that more training would solve XOR
The problem is not poor weights. A straight line cannot do the job, so there are no good weights to find.
:::

:::warning "Bias" in another sense
In daily life, bias means unfair treatment, and people also speak of biased data. The bias of a neuron is only an added number. It has nothing to do with fairness.
:::

## Key points

:::key The neuron
Multiply each input by its weight, add everything, add the bias, and apply the activation function: a = f(w · x + b).
:::

:::key What the parameters do
The weights turn the boundary, and the bias slides it. A positive weight pushes towards yes, a negative one towards no.
:::

:::key What one neuron can do
It separates examples with one straight cut. AND and OR are possible, XOR is not.
:::

:::key Many neurons
Z = XW + b, with one row for each example, one column of W for each neuron, and one bias for each neuron.
:::

## Exam practice

**Short questions**

1. *Write down the formula of an artificial neuron and name each symbol.* (4 marks)

   **Model answer:** a = f(w · x + b). Here x is the vector of inputs, w the vector of weights with one weight for each input, b the bias, f the activation function and a the output. The value w · x + b is called z, the pre-activation.

2. *A neuron has weights (3, −2) and bias −4. Find z and the step output for the input (4, 3).* (3 marks)

   **Model answer:** z = 3×4 − 2×3 − 4 = 12 − 6 − 4 = 2. Because 2 is above 0, the output is 1.

3. *What does the bias do to the decision boundary?* (2 marks)

   **Model answer:** It slides the boundary without turning it. A larger bias makes the neuron fire more easily, and a smaller one makes it harder to fire.

4. *A group of 6 neurons receives 4 inputs. Give the shapes of W and b, and the shape of the result for 50 examples.* (3 marks)

   **Model answer:** W has shape (4, 6), one row for each input and one column for each neuron. b has shape (6,). The result has shape (50, 6).

**Long questions**

5. *Prove that a single neuron with a step function cannot compute XOR.* (8 marks)

   **Model answer:** XOR must give 0 for (0, 0) and (1, 1), and 1 for (1, 0) and (0, 1). Suppose a neuron with weights w₁, w₂ and bias b does this, firing when z > 0. The four cases require b ≤ 0, w₁ + b > 0, w₂ + b > 0 and w₁ + w₂ + b ≤ 0. Adding the second and third gives w₁ + w₂ + 2b > 0. Adding the first and fourth gives w₁ + w₂ + 2b ≤ 0. Both cannot be true, so no such weights and bias exist. In a drawing, the two "yes" points are opposite corners of a square, and one straight line cannot separate them from the other two corners.

6. *A hospital uses one neuron to mark patients for a further check. Explain how changing the bias affects its two kinds of mistakes, and how you would choose the bias.* (8 marks)

   **Model answer:** The neuron marks a patient when the weighted sum plus the bias is above 0. Raising the bias means that a smaller weighted sum is enough, so more patients are marked. Fewer sick patients are missed, but more healthy patients get a false alarm. Lowering the bias has the opposite effect. When the groups overlap, no bias removes both kinds of mistakes. In the tumour example, moving the bias from −24 to −20 cut the missed cancers from 27 to 4 but raised the false alarms from 4 to 63. The choice depends on the cost of each mistake: missing a serious illness is often worse than an extra check. Doctors should therefore help to set it, and it must be tested on patients whose data was not used to choose it.

## Sources

- [S1] Goodfellow, Bengio and Courville, *Deep Learning*, Chapter 1
- [S102] *Dive into Deep Learning*, "Multilayer Perceptrons"
- [S103] *Dive into Deep Learning*, "Linear Regression"
- [S105] Rosenblatt, "The perceptron", 1958
- [S106] Wolberg and others, Breast Cancer Wisconsin (Diagnostic), 1995
- [S107] McMahan and others, "Ad Click Prediction", 2013
- [S108] MathWorks, "About Credit Scorecards"
- [S116] NumPy documentation text of `numpy.where`

Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
