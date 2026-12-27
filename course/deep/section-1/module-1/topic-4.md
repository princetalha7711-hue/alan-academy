# Topic 4: Activation functions

## What you will learn

By the end of this topic you can:

- show by hand why a stack of layers without activation functions is no better than one layer
- calculate sigmoid, tanh, ReLU and leaky ReLU, and sketch their curves
- turn a list of scores into probabilities with softmax, by hand and in safe code
- choose a sensible activation for hidden layers and for the output

**What you need first:** Topic 3: the weighted sum *z*, the bias, the step function and the XOR problem.

## The idea in plain words

A neuron first adds up its evidence and gets a number, *z*. The activation function then decides what to say to the next neurons. It may pass the number on, shrink it, or keep silent.

**An everyday comparison.** Think of a dimmer switch for a lamp. You turn the knob, and the light follows. But not without limits. Below a certain point the lamp stays dark, however far you turn back. Above another point it is fully bright, and turning further changes nothing. Between the two, small turns make a clear difference.

An activation function does this to *z*. The knob is *z*, and the light is the output *a*.

**Where the comparison stops being true.** A dimmer has a top end. The most common activation function in this topic, ReLU, has none: it goes on rising for ever. And a lamp stands alone, while the bends of many neurons together can form almost any shape.

The word to remember is **bend**. A weighted sum is always straight. The activation function adds the bend.

## Formal definition

:::definition Activation function
An **activation function** is a function *f* that is applied to the pre-activation *z* of a neuron. Its result *a* = *f*(*z*) is the output of the neuron. In a layer it is applied to each number separately. Softmax is the exception: it uses all the numbers of one example together.
:::

:::definition Linear and non-linear
In this course, a function is called **linear** if it consists only of weighted sums and added constants. With one input, its graph is a straight line. Every other function is **non-linear**. In strict mathematics, a weighted sum with an added constant is called **affine**.
:::

:::formula The main activation functions
**sigmoid: σ(z) = 1 / (1 + e⁻ᶻ)**

**tanh: tanh(z) = (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ)**

**ReLU: ReLU(z) = max(0, z)**

**leaky ReLU: z if z > 0, and αz otherwise**

- *z*: the pre-activation
- *e*: a fixed number, about 2.718; eᶻ is always above 0 and grows very fast with *z*
- max(0, *z*): the larger of the two numbers
- *α* (alpha): a small number, often 0.01
:::

:::formula Softmax
**softmax(z)ᵢ = exp(zᵢ) / (exp(z₁) + exp(z₂) + … + exp(zₖ))**

- **z**: the scores of one example, one for each of *k* classes; such scores are called **logits**
- exp(*zᵢ*): another way to write *e* to the power *zᵢ*
- the result for class *i* lies between 0 and 1, and the *k* results add up to 1
:::

The formulas follow the two textbooks [S101, S102, S104].

## How it works

### Why a straight line is not enough

Take two neurons in a row, each with one input and no activation function.

- First neuron: h = 2x + 1
- Second neuron: y = 3h − 4

Put the first into the second: y = 3 × (2x + 1) − 4 = 6x + 3 − 4 = **6x − 1**.

That is one neuron with weight 6 and bias −1. The second neuron has bought us nothing. The same happens with whole layers of neurons [S102]:

:::formula Two linear layers are one
**(X W₁ + b₁) W₂ + b₂ = X (W₁W₂) + (b₁W₂ + b₂)**

- **X**: the examples, one in each row
- **W₁**, **b₁**: weights and biases of the first layer
- **W₂**, **b₂**: weights and biases of the second layer
- **W₁W₂**: a single weight matrix that replaces both
:::

A hundred such layers would still make one straight boundary, and we know from Topic 3 what a straight boundary cannot do.

Now put a bend between the layers. Here is the XOR problem, which one neuron can never solve, done with two ReLU neurons and one output neuron. The numbers come from a well-known textbook example [S101].

- h₁ = ReLU(x₁ + x₂)
- h₂ = ReLU(x₁ + x₂ − 1)
- y = h₁ − 2h₂

| x₁, x₂ | h₁ | h₂ | y = h₁ − 2h₂ | XOR |
|---|---|---|---|---|
| 0, 0 | 0 | 0 | 0 | 0 |
| 0, 1 | 1 | 0 | 1 | 1 |
| 1, 0 | 1 | 0 | 1 | 1 |
| 1, 1 | 2 | 1 | 0 | 0 |

It works because h₂ stays silent until both switches are on, and then takes the answer back down.

Two names will help from here on. The last layer of a network, which gives the answer, is the **output layer**. The layers before it, such as the one with h₁ and h₂, are **hidden layers**. Topic 5 looks at both more closely.

The next picture shows the same thing with made-up points in two curved groups. Both networks have the same size and were trained in the same way. Only the activation function differs.

![Two charts of the same two moon-shaped groups of points. On the left, a network without activation function draws one straight boundary and gets 88.5 percent of new points right. On the right, the same network with ReLU draws a boundary that bends between the moons and gets 97.5 percent right.](images/topic-4-bend.svg)

*What to notice: without an activation function, two hidden layers still give one straight line. With ReLU, the boundary follows the shape of the data.*

:::key Why activation functions exist
Without a non-linear activation function, a deep network can do no more than a single layer.
:::

### Sigmoid and tanh

**Sigmoid** squeezes any number into the range between 0 and 1. That makes its output easy to read as a probability of "yes". Its curve looks like a stretched S.

**Tanh** has the same shape but runs from −1 to 1, and it gives 0 for *z* = 0. In fact it is a sigmoid that has been stretched and moved: tanh(z) = 2σ(2z) − 1 [S102].

![Two S-shaped curves for z from minus 6 to 6. Sigmoid rises from almost 0 to almost 1 and passes through 0.5 at z equals 0. Tanh rises from minus 1 to 1 and passes through 0. Shaded areas on the left and right mark where both curves are nearly flat.](images/topic-4-squash.svg)

*What to notice: in the shaded areas, a large change in z changes the output hardly at all.*

Some values to know:

| z | −5 | −2 | 0 | 2 | 5 |
|---|---|---|---|---|---|
| sigmoid | 0.007 | 0.119 | 0.5 | 0.881 | 0.993 |
| tanh | −1.000 | −0.964 | 0 | 0.964 | 1.000 |

:::definition Saturation
An activation function **saturates** where its curve is almost flat, so that a change in *z* hardly changes the output.
:::

Why does this matter? From *z* = 0 to *z* = 1, sigmoid rises by **0.231**. From *z* = 5 to *z* = 6, it rises by only **0.004**. A network learns by making small changes and seeing what they do to the answer. If a change does almost nothing, there is almost nothing to learn from. With many sigmoid layers in a row, the effect gets weaker at every layer [S102]. Module 2 explains this with slopes, and Module 4 comes back to it under the name **vanishing signals**.

For this reason, the textbook advises against sigmoid in hidden layers. If an S-shape is needed there, tanh usually works better [S101].

### ReLU and its variants

**ReLU** is short for "rectified linear unit". It passes positive numbers on unchanged and turns negative ones into 0. It is quick to calculate, and on the positive side it never becomes flat. The textbook calls it an excellent default choice [S101]. In **2011**, Glorot, Bordes and Bengio reported that networks with it did as well as those with tanh, or better, and that many of its outputs are exactly 0 [S110].

ReLU has one weakness. If the weights and the bias of a neuron move so that *z* is negative for every example, its output is always 0. Small changes then have no effect, so it usually cannot recover. This is called a **dead ReLU** [S102]. Several variants were made to avoid the flat zero side:

| Name | Rule for negative z | Remark |
|---|---|---|
| Leaky ReLU | a small multiple, such as 0.01z | Keeps a little signal alive [S101] |
| PReLU | αz, where α is learned like a weight | From a paper by He and others, 2015 [S111] |
| GELU | z × Φ(z), a smooth curve that dips slightly below 0 | Common in modern language networks [S102, S109] |
| SiLU | z × σ(z), much like GELU | Also common in modern language networks [S102] |

Φ(z) is the share of the bell-shaped normal distribution that lies below *z*. It is a number between 0 and 1, so GELU multiplies *z* by a factor that slides smoothly from 0 to 1.

![Four curves for z from minus 4 to 3. All rise almost like a straight line for positive z. ReLU is exactly 0 for negative z. Leaky ReLU, drawn with a slope of 0.1 to make it visible, falls slowly below 0. GELU and SiLU dip a little below 0 and then return towards it.](images/topic-4-relu.svg)

*What to notice: the family agrees on the right-hand side. The members differ only in what they do with negative numbers.*

The legend gives a **slope** for leaky ReLU. The slope of a line says how much it rises for each step of 1 to the right. With the slope 0.1, the output falls by 0.1 when *z* falls by 1.

### Softmax

Sigmoid answers one yes-or-no question. Often the question is "which one of these?", for example which digit from 0 to 9. The network then gives one score for each class. **Softmax** turns the scores into probabilities that add up to **1**.

By hand, for the scores (2, 1, 0):

| Class | Score z | exp(z) | Divide by the total | Probability |
|---|---|---|---|---|
| cat | 2 | 7.389 | 7.389 / 11.107 | 0.665 |
| dog | 1 | 2.718 | 2.718 / 11.107 | 0.245 |
| bird | 0 | 1.000 | 1.000 / 11.107 | 0.090 |
| total | | 11.107 | | 1.000 |

Four facts are worth knowing [S104]:

- **The order stays the same.** The class with the highest score gets the highest probability.
- **Only differences count.** The scores (102, 101, 100) give the same probabilities as (2, 1, 0).
- **With two classes it is a sigmoid.** Softmax of (z₁, z₂) gives the first class σ(z₁ − z₂).
- **A temperature changes how sure it looks.** Divide all scores by a number *T* first. A small *T* gives almost everything to the top class. A large *T* makes the classes nearly equal.

![Three bar charts of softmax for the scores 2, 1 and 0. With temperature 0.5 the bars are 87, 12 and 2 percent. With temperature 1 they are 67, 24 and 9 percent. With temperature 5 they are 40, 33 and 27 percent.](images/topic-4-softmax.svg)

*What to notice: the order never changes. Only the distance between the classes does. Rounded numbers may not add up to exactly 100.*

:::warning A probability from softmax is not a promise
Softmax always gives numbers that add up to 1, even for a photo that shows none of the classes. A result of 0.99 says how the network's scores compare with each other. It does not prove that the network is right in 99 of 100 such cases.
:::

### Choosing an activation

For the **output layer**, the task decides:

| Task | Output layer | Example |
|---|---|---|
| Any number | No activation function | The price of a house |
| Yes or no | One neuron with sigmoid | Is this email spam? |
| Exactly one of many classes | One neuron for each class, with softmax | Which digit is this? |
| Several labels may be true at once | One neuron for each label, each with its own sigmoid | Which illnesses does this X-ray show? |

For the **hidden layers**, begin with ReLU. Try GELU or SiLU if you build the kind of network that commonly uses them. Avoid sigmoid in deep stacks.

A real run shows why. We trained networks on the digits from Topic 1, all for 60 rounds, with 1 to 6 hidden layers of 32 neurons.

![Line graph of the share of new digits read correctly, against the number of hidden layers from 1 to 6. The lines for ReLU and tanh stay between about 95 and 98 percent. The line for sigmoid starts at about 94 percent with one layer and falls below 30 percent with six.](images/topic-4-depth.svg)

*What to notice: with one hidden layer the choice hardly matters. With six, sigmoid has almost stopped learning in the time given, while ReLU and tanh still work.*

Two honest remarks. Tanh was just as good as ReLU here. And sigmoid might do better with more rounds or other settings: this run shows one fixed recipe, averaged over three starts.

## Examples

:::example 1. Simple: four functions, one number
Take z = −3. The step function gives 0. ReLU gives 0. Leaky ReLU with α = 0.01 gives −0.03. Sigmoid gives 1 / (1 + e³) = 1 / 21.09 = 0.047.
:::

:::example 2. In between: a whole layer
A layer of four neurons has z = (1.5, −0.5, 0, 4). ReLU works on each number alone and gives (1.5, 0, 0, 4). The layer still has four outputs. An activation function never changes the shape.
:::

:::example 3. In between: building an absolute value
Two ReLUs can make a V: |x| = ReLU(x) + ReLU(−x). For x = −4, the first gives 0 and the second 4. For x = 3, the first gives 3 and the second 0. No straight line can do that.
:::

:::example 4. Realistic: sorting support messages
A company sorts messages into invoice, delivery or technical problem. The scores for one message are (1.2, 3.1, 0.3). Softmax gives about (0.12, 0.83, 0.05), so the message goes to the delivery team. If one message could be about several topics, three separate sigmoids would be the right choice.
:::

## Real-world use

:::realworld Medicine: one sigmoid, then fourteen
CheXNet, a research network from **2017**, looks for pneumonia in chest X-rays. Its last layer has a single output with a sigmoid, read as the probability of pneumonia. For a second version that looks for **14** illnesses, the authors used 14 outputs, each with its own sigmoid [S112]. That fits the task, because one patient can have several illnesses at the same time.
:::

:::realworld Finance: down, unchanged or up
DeepLOB, a research network for stock market data, reads the list of waiting buy and sell orders. Many of its hidden layers use leaky ReLU with a slope of **0.01**. Its last layer is a softmax over three classes: the price goes down, stays about the same, or goes up. The authors tested it on a year of data from the London Stock Exchange [S113]. A research result like this is not advice on how to invest.
:::

:::realworld Tech: the next word
The Transformer, the design from **2017** behind many language networks, uses both ideas of this topic. ReLU stands between two linear layers inside each block, and at the end a softmax gives a probability to every possible next word or piece of a word [S114]. Module 7 explains this design.
:::

## Code

### The functions in NumPy

```python
import numpy as np

def step(z):       return np.where(z > 0, 1.0, 0.0)
def sigmoid(z):    return 1 / (1 + np.exp(-z))
def relu(z):       return np.maximum(0, z)
def leaky_relu(z, alpha=0.01): return np.where(z > 0, z, alpha * z)

z = np.array([-5.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0])
print("z      ", z)
for f in (step, sigmoid, np.tanh, relu, leaky_relu):
    print(f"{f.__name__:<11}", f(z).round(3))
```

Output:

```text
z       [-5.  -2.  -0.5  0.   0.5  2.   5. ]
step        [0. 0. 0. 0. 1. 1. 1.]
sigmoid     [0.007 0.119 0.378 0.5   0.622 0.881 0.993]
tanh        [-1.    -0.964 -0.462  0.     0.462  0.964  1.   ]
relu        [0.  0.  0.  0.  0.5 2.  5. ]
leaky_relu  [-0.05  -0.02  -0.005  0.     0.5    2.     5.   ]
```

- `np.exp` and `np.tanh` work on every entry of an array [S116], so the functions accept numbers, vectors and matrices.
- `np.maximum(0, z)` compares 0 with each entry and keeps the larger one. The 0 is stretched by broadcasting.
- `f.__name__` is the name of a function, and `:<11` pads it with spaces to 11 characters.

**The settings of our functions**

| Function | Setting | Default | What changes |
|---|---|---|---|
| `leaky_relu` | `alpha`, the slope for negative *z* | 0.01 | 0 gives plain ReLU, and 1 gives a straight line with no bend |
| `np.maximum` | two arrays or numbers | both must be given | Keeps the larger value, place by place |

```python
for alpha in (0, 0.01, 0.2, 1):
    print("alpha", alpha, leaky_relu(z, alpha))
```

Output:

```text
alpha 0 [-0.  -0.  -0.   0.   0.5  2.   5. ]
alpha 0.01 [-0.05  -0.02  -0.005  0.     0.5    2.     5.   ]
alpha 0.2 [-1.  -0.4 -0.1  0.   0.5  2.   5. ]
alpha 1 [-5.  -2.  -0.5  0.   0.5  2.   5. ]
```

NumPy may print −0 for a negative number times 0. It is equal to 0.

### Seeing saturation

```python
for start in (0, 2, 5, 10):
    pair = np.array([start, start + 1.0])
    print(start, "to", start + 1, "sigmoid", f"{np.diff(sigmoid(pair))[0]:.5f}", " relu", np.diff(relu(pair))[0])
```

Output:

```text
0 to 1 sigmoid 0.23106  relu 1.0
2 to 3 sigmoid 0.07178  relu 1.0
5 to 6 sigmoid 0.00422  relu 1.0
10 to 11 sigmoid 0.00003  relu 1.0
```

`np.diff` gives the difference between neighbours. The same step in *z* moves sigmoid less and less. ReLU always answers with the full step of 1 on the positive side.

### Two linear layers collapse

```python
rng = np.random.default_rng(0)
X = rng.normal(size=(4, 3))
W1, b1 = rng.normal(size=(3, 5)), rng.normal(size=5)
W2, b2 = rng.normal(size=(5, 2)), rng.normal(size=2)

two_layers = (X @ W1 + b1) @ W2 + b2
one_layer = X @ (W1 @ W2) + (b1 @ W2 + b2)
print("without activation, the same?", np.allclose(two_layers, one_layer))

with_relu = relu(X @ W1 + b1) @ W2 + b2
print("with ReLU, the same?", np.allclose(with_relu, one_layer))
```

Output:

```text
without activation, the same? True
with ReLU, the same? False
```

`np.allclose` checks whether two arrays are equal up to tiny rounding errors.

### XOR, solved

```python
corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1 = np.array([[1, 1], [1, 1]])
b1 = np.array([0, -1])
w2 = np.array([1, -2])
H = relu(corners @ W1 + b1)
print("hidden:\n", H)
print("with ReLU:   ", H @ w2)
print("without ReLU:", (corners @ W1 + b1) @ w2)
```

Output:

```text
hidden:
 [[0 0]
 [1 0]
 [1 0]
 [2 1]]
with ReLU:    [0 1 1 0]
without ReLU: [2 1 1 0]
```

The same weights without the ReLU give 2, 1, 1, 0: a straight slope from corner to corner, which no limit can turn into XOR.

### Softmax

```python
def softmax_simple(z):
    e = np.exp(z)
    return e / e.sum()

print(softmax_simple(np.array([2.0, 1.0, 0.0])).round(3))
print(softmax_simple(np.array([1000.0, 999.0, 998.0])))
```

Output:

```text
[0.665 0.245 0.09 ]
[nan nan nan]
```

The second line gives `nan`, "not a number". e¹⁰⁰⁰ is too large for the computer, so it stores infinity, and infinity divided by infinity has no value. Only differences count in softmax, so we may subtract the largest score first [S101, S104]. Then the largest number is e⁰ = 1, and nothing can overflow.

```python
def softmax(Z, axis=-1, T=1.0):
    Z = Z / T
    Z = Z - Z.max(axis=axis, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=axis, keepdims=True)

print(softmax(np.array([1000.0, 999.0, 998.0])).round(3))
```

Output:

```text
[0.665 0.245 0.09 ]
```

**The settings of our `softmax`**

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `Z` | The scores | must be given | A vector for one example, or a matrix with one example in each row |
| `axis` | The axis that must add up to 1 | −1, the last axis | With one example in each row, the classes are on the last axis |
| `T` | The temperature | 1 | Below 1 the result is sharper, above 1 it is flatter |

`keepdims=True` keeps an axis of size 1, so that broadcasting divides each row by its own total.

```python
scores = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
for T in (0.5, 1, 5):
    print("T =", T, softmax(scores, T=T).round(3).tolist())
print("rows add up to", softmax(scores).sum(axis=1))
print("wrong axis, rows add up to", softmax(scores, axis=0).sum(axis=1).round(3))
```

Output:

```text
T = 0.5 [[0.867, 0.117, 0.016], [0.002, 0.002, 0.995]]
T = 1 [[0.665, 0.245, 0.09], [0.045, 0.045, 0.909]]
T = 5 [[0.402, 0.329, 0.269], [0.262, 0.262, 0.477]]
rows add up to [1. 1.]
wrong axis, rows add up to [1.659 1.341]
```

With `axis=0`, softmax compares the two *examples* with each other instead of the three classes. Python reports no error.

### Common errors and how to fix them

```python
np.max(0, np.array([-1.0, 2.0]))  # error
```

Output:

```text
TypeError: only integer scalar arrays can be converted to a scalar index
```

`np.max` finds the largest entry of one array, and takes its second value as an axis. For ReLU you need `np.maximum`, which compares two things place by place.

```python
z = np.array([-1.0, 2.0, 5.0])
print("np.max(z):", np.max(z), "  np.maximum(0, z):", np.maximum(0, z))
```

Output:

```text
np.max(z): 5.0   np.maximum(0, z): [0. 2. 5.]
```

```python
two = np.array([[1.0, 3.0], [2.0, 2.0]])
print(np.exp(two) / np.exp(two).sum(axis=1))
```

Output:

```text
[[0.11920292 1.35914091]
 [0.32402714 0.5       ]]
```

There is no error here, but the first row adds up to about 1.48, not 1. The totals have shape (2,), so broadcasting divided each *column* by a total that belongs to a *row*. With `keepdims=True`, the totals have shape (2, 1), and every row is divided by its own total.

### Practice examples

**Practice 1.** Write GELU with the exact formula and compare it with ReLU. `erf` is a function from Python's `math` library, and Φ(z) = (1 + erf(z / √2)) / 2.

```python
from math import erf, sqrt
gelu = np.vectorize(lambda z: z * (1 + erf(z / sqrt(2))) / 2)
z = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
print("gelu", gelu(z).round(3))
print("relu", relu(z))
```

Output:

```text
gelu [-0.004 -0.159  0.     0.841  2.996]
relu [0. 0. 0. 1. 3.]
```

`lambda z: …` is a short way to write a small function without `def`. The part after the colon is what it returns. `np.vectorize` lets a function for one number work on a whole array.

**Practice 2.** Check that tanh is a stretched and moved sigmoid.

```python
print(np.allclose(np.tanh(z), 2 * sigmoid(2 * z) - 1))
```

Output:

```text
True
```

**Practice 3.** Build a "hat" from three ReLUs: 0 up to x = 0, rising to 1 at x = 1, back to 0 at x = 2, and 0 after that.

```python
x = np.array([-1, 0, 0.5, 1, 1.5, 2, 3])
print(relu(x) - 2 * relu(x - 1) + relu(x - 2))
```

Output:

```text
[0.  0.  0.5 1.  0.5 0.  0. ]
```

**Practice 4.** Show that softmax with two classes equals a sigmoid of the difference.

```python
print(softmax(np.array([1.7, 0.4]))[0].round(6), sigmoid(1.7 - 0.4).round(6))
```

Output:

```text
0.785835 0.785835
```

**Practice 5.** How many outputs of a random ReLU layer are exactly 0?

```python
Z = np.random.default_rng(1).normal(size=(1000, 50))
print(f"zeros after ReLU: {(relu(Z) == 0).mean():.1%}, after tanh: {(np.tanh(Z) == 0).mean():.1%}")
```

Output:

```text
zeros after ReLU: 50.4%, after tanh: 0.0%
```

Half of these random *z* values are negative, so about half of the outputs are 0.

## Common mistakes

:::warning Leaving out the activation function
The code still runs, and the network still gives answers. But all the layers together are only one linear layer.
:::

:::warning Putting ReLU on the output by habit
A network that predicts tomorrow's temperature could then never say −5. Choose the output activation to fit the task.
:::

:::warning Softmax when several labels may be true
Softmax makes the classes compete, because they must add up to 1. Two illnesses that are both clearly present could not both get 0.9. Use one sigmoid for each label.
:::

:::warning Softmax on the wrong axis
Always check that the probabilities of each *example* add up to 1.
:::

:::warning Applying softmax twice
The results still add up to 1, but the classes are pushed close together. Later you will meet tools that apply softmax for you, so this mistake is easy to make.
:::

## Key points

:::key The purpose
Activation functions bring in bends. Without them, many linear layers collapse into one.
:::

:::key The ranges
Sigmoid: between 0 and 1. Tanh: between −1 and 1. ReLU: 0 and above. Softmax: between 0 and 1, adding up to 1.
:::

:::key Saturation
Sigmoid and tanh are nearly flat for large positive and negative z, which makes learning slow. ReLU is flat only on the negative side.
:::

:::key The first choice
ReLU in hidden layers. At the output: nothing for a number, sigmoid for yes or no, softmax for one of many.
:::

## Exam practice

**Short questions**

1. *Give the formula and the range of the sigmoid and of ReLU.* (4 marks)

   **Model answer:** Sigmoid is 1 / (1 + e⁻ᶻ), and its values lie between 0 and 1. ReLU is max(0, z), and its values are 0 or larger, without an upper limit.

2. *What does it mean that a sigmoid saturates?* (2 marks)

   **Model answer:** For large positive or negative z the curve is almost flat, so a change in z hardly changes the output.

3. *Work out softmax for the scores (0, 0, 0, 0).* (2 marks)

   **Model answer:** exp(0) = 1 for each class, and the total is 4. Each class gets 1/4 = 0.25.

4. *What is a dead ReLU, and which variant helps against it?* (3 marks)

   **Model answer:** A dead ReLU is a neuron whose z is negative for every example, so its output is always 0 and small changes of its weights have no effect. Leaky ReLU helps, because it gives a small multiple of z for negative values.

**Long questions**

5. *Show that two layers without an activation function are equal to one layer, and explain what this means for deep networks.* (8 marks)

   **Model answer:** The first layer gives H = XW₁ + b₁, and the second gives Y = HW₂ + b₂. Putting the first into the second gives Y = (XW₁ + b₁)W₂ + b₂ = X(W₁W₂) + (b₁W₂ + b₂). W₁W₂ is a single matrix and b₁W₂ + b₂ a single vector, so Y is the result of one layer. The same step can be repeated for any number of layers. A deep network without activation functions can therefore only draw the boundaries of one linear layer, and it cannot solve XOR. A non-linear function between the layers prevents this step, because ReLU(XW₁ + b₁)W₂ cannot in general be written as one matrix product.

6. *For each task, choose the output activation and give a reason: (a) the price of a used car, (b) whether a payment is fraud, (c) which of 5 languages a text is written in, (d) which of 20 topics a news article covers, if it may cover several.* (8 marks)

   **Model answer:** (a) No activation function, because a price can be any number and should not be squeezed into a small range. (b) One neuron with sigmoid, because the answer is yes or no and a value between 0 and 1 can be read as a probability. (c) Five neurons with softmax, because exactly one language is right, so the probabilities should compete and add up to 1. (d) Twenty neurons, each with its own sigmoid, because several topics can be true at once and must not compete.

## Sources

- [S101] Goodfellow, Bengio and Courville, *Deep Learning*, Chapter 6
- [S102] *Dive into Deep Learning*, "Multilayer Perceptrons"
- [S104] *Dive into Deep Learning*, "Softmax Regression"
- [S109] Hendrycks and Gimpel, GELU, 2016
- [S110] Glorot, Bordes and Bengio, 2011
- [S111] He and others, PReLU, 2015
- [S112] Rajpurkar and others, CheXNet, 2017
- [S113] Zhang, Zohren and Roberts, DeepLOB, 2018
- [S114] Vaswani and others, "Attention Is All You Need", 2017
- [S116] NumPy documentation texts

Links and notes are in `sources.md`. The graphs come from our own runs with scikit-learn [S117]: see `images/topic-4-graphs.py`.
