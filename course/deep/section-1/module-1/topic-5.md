# Topic 5: Layers and the forward pass

## What you will learn

By the end of this topic you can:

- name the parts of a network and read a description such as 64-32-32-10
- count the parameters of any fully connected network by hand
- follow an example through a network on paper, and write the same steps in NumPy
- explain what more width and more depth change, and what they cost
- build a small working network by choosing its weights yourself

**What you need first:** Topic 3 (Z = XW + b) and Topic 4 (ReLU, softmax, and why layers need a bend between them).

## The idea in plain words

One neuron makes one small decision. A layer is a group of neurons that look at the same numbers, each in its own way. A network puts layers in a row: the answers of one layer are the inputs of the next.

**An everyday comparison.** Think of a newspaper office. Reporters each look at the same event and note one thing: the number of people, the noise, the weather. Editors do not go to the event. They read only the reporters' notes and combine them. The chief editor reads only what the editors wrote, and decides on the headline.

**Where the comparison stops being true.** Reporters know what they are looking for, and they can go back and ask again. In a network, nobody tells a neuron what to look for, and the numbers move in one direction only, from the input to the output. There is no conversation.

This one-way trip of the numbers is called the **forward pass**.

## Formal definition

:::definition Layer
A **layer** is a group of neurons that receive the same inputs and work side by side. In a **fully connected** layer, also called a dense layer, every neuron is connected to every input.
:::

:::definition Feedforward network
A **feedforward network** is a chain of layers in which each layer reads only the output of the layer before it. There are no loops. One with fully connected layers and at least one hidden layer is often called a **multilayer perceptron**, or MLP.
:::

:::definition Depth and width
The **depth** of a network is the number of layers with parameters. The **width** of a layer is the number of neurons in it.
:::

:::definition Forward pass
The **forward pass** is the calculation of a network's output from its input, layer by layer, with the present weights and biases.
:::

:::formula One layer, and a whole network
**H₀ = X**

**Hₗ = f(Hₗ₋₁ Wₗ + bₗ)** for *l* = 1, 2, …, *L*

- **X**: the examples, one in each row
- **Hₗ**: the output of layer number *l*
- **Wₗ**, **bₗ**: the weights and biases of layer *l*
- *f*: the activation function; the last layer may use a different one
- *L*: the depth
:::

These follow the two textbooks [S101, S102]. Books do not all count depth in the same way. This course counts only layers with parameters, as *Dive into Deep Learning* does [S103], so the input layer is not counted.

## How it works

### Input, hidden and output layers

![A network with four columns of circles joined by lines. The input layer has 3 circles, two hidden layers have 4 circles each, and the output layer has 2 circles. Between them stand 12, 16 and 8 weights, and under the layers 4, 4 and 2 biases.](images/topic-5-network.svg)

*What to notice: every circle is joined to every circle of the layer before it. Each line is one weight.*

- The **input layer** only holds the data. It has one place for each input number, and it calculates nothing.
- The **hidden layers** do the work in between. They are called hidden because the data does not say what their outputs should be. It gives only the inputs and the right final answers [S101].
- The **output layer** gives the answer. Its width follows from the task: 1 for a yes-or-no question, 10 for ten digits.

We write the sizes in a row. The network in the picture is **3-4-4-2**. It has two hidden layers and a depth of 3.

You choose the number and the width of the hidden layers. The task fixes the first and the last number. Choices like these, which are made by a person and not learned, are called **hyperparameters**.

### Counting parameters

A fully connected layer with *n* inputs and *m* neurons has one weight for each pair, and one bias for each neuron:

:::formula Parameters of one layer
**parameters = n × m + m = (n + 1) × m**

- *n*: the number of inputs, which is the width of the layer before
- *m*: the number of neurons in this layer
:::

Topic 1 used a network for digits with the sizes 64-32-32-10. By hand:

| Layer | Weights | Biases | Total |
|---|---|---|---|
| Hidden 1 | 64 × 32 = 2,048 | 32 | 2,080 |
| Hidden 2 | 32 × 32 = 1,024 | 32 | 1,056 |
| Output | 32 × 10 = 320 | 10 | 330 |
| **All** | 3,392 | 74 | **3,466** |

The number of examples does not appear anywhere. A network has the same parameters whether it reads one picture or a million.

Why count? Every parameter needs memory and must be learned from data. Doubling the width of two neighbouring hidden layers makes the weights between them four times as many, because both sizes double.

### The forward pass in code

First by hand. A tiny 2-2-2 network with ReLU inside and softmax at the end reads **x** = (2, 1). Its first layer has the weight columns (1, 1) and (−1, 2) and the biases (0, −1). Its second layer has the weight columns (1, 2) and (−1, 1) and the biases (−1, 1).

| Step | Neuron 1 | Neuron 2 |
|---|---|---|
| z of layer 1 | 1×2 + 1×1 + 0 = 3 | −1×2 + 2×1 − 1 = −1 |
| after ReLU | 3 | 0 |
| z of layer 2 | 1×3 + 2×0 − 1 = 2 | −1×3 + 1×0 + 1 = −2 |
| after softmax | 0.982 | 0.018 |

In code, the whole trip is a short loop:

1. Put the examples into a matrix, one in each row.
2. For each layer, multiply by **W** and add **b**.
3. Apply the activation function of that layer.
4. Hand the result to the next layer.

:::key Only the last size changes from layer to layer
For 500 pictures, the shapes in the digit network are (500, 64), (500, 32), (500, 32) and (500, 10). The number of examples stays in front all the way.
:::

The Code section below turns these steps into a function and checks the numbers from the table.

### What depth and width change

**Width gives more bends.** With one input, every ReLU neuron adds one bend to the curve that the network can draw. A hidden layer with *h* ReLU neurons gives at most *h* + 1 straight pieces [S102]. More pieces can follow a curve more closely.

![Three charts of the same made-up temperature curve over 24 hours, each with the line drawn by a network with one hidden layer. With 2 neurons the line is very rough, and the largest error is 7.1 degrees. With 4 neurons it follows the curve loosely, and the largest error is 2.3 degrees. With 16 neurons it can hardly be told apart from the curve, and the largest error is 0.2 degrees.](images/topic-5-width.svg)

*What to notice: nothing was learned here. We placed the bends by hand, and more neurons mean more places to bend.*

This idea is behind a famous result. With one hidden layer, a suitable activation function and **enough** neurons, a network can come as close as you like to any continuous function on a limited range. **Continuous** means that the curve has no jumps. This is the **universal approximation theorem** [S101, S102].

:::warning What the theorem does not promise
It says that good weights exist. It does not say how many neurons you need, which can be far too many, and it does not say that training will find those weights [S101].
:::

**Depth reuses bends.** A second layer does not start again from the input. It bends what is already bent. Take a small layer of two ReLU neurons that folds the line from 0 to 1 in the middle, like a sheet of paper. Send its output through the same layer again, and every fold is folded again.

![Four charts of a zigzag line between 0 and 1. After 1 layer it has 2 straight pieces, after 2 layers 4 pieces, after 3 layers 8 pieces and after 5 layers 32 pieces.](images/topic-5-depth.svg)

*What to notice: each new layer adds only two neurons but doubles the number of pieces.*

Five such layers use 10 hidden neurons and give **32** pieces. One hidden layer with 10 neurons gives at most 11. This is a hand-made case that suits depth very well. Real tasks need not have such a folded structure, but deeper networks have often worked better in practice [S101].

**And on real data?** We trained networks with one hidden layer of different widths on the digits, for 60 rounds each.

![Line graph of the share of new digits read correctly against the width of a single hidden layer. It rises steeply from about 15 percent with 1 neuron to about 90 percent with 8 neurons, and then slowly to about 98 percent with 128 neurons.](images/topic-5-digits.svg)

*What to notice: the first few neurons help enormously, and the later ones very little.*

| | More width | More depth |
|---|---|---|
| Gives | More features side by side | Features built from earlier features |
| Cost | Parameters grow fast when neighbouring layers are both wide | More steps, one after the other |
| Risk | Memorising the examples when there are few | Signals that fade, as sigmoid showed in Topic 4 |

There is no formula for the best size. Start small, and grow the network only while results on new data improve.

## Examples

:::example 1. Simple: reading a description
A 5-8-1 network has 5 inputs, one hidden layer of 8 neurons and 1 output. Its depth is 2. It has (5 + 1) × 8 + (8 + 1) × 1 = 48 + 9 = 57 parameters.
:::

:::example 2. In between: two networks of nearly equal cost
For 64 inputs and 10 outputs, 64-46-10 has 65 × 46 + 47 × 10 = 3,460 parameters. The deeper 64-32-32-10 has 3,466.
:::

:::example 3. Realistic: one block of a Transformer
The Transformer from Topic 4 contains a small network with the sizes 512-2048-512 and ReLU in the middle [S114]. It has 513 × 2,048 + 2,049 × 512 = 1,050,624 + 1,049,088 = **2,099,712** parameters.
:::

## Real-world use

:::realworld Medicine: very deep networks for X-rays
CheXNet, the pneumonia network from Topic 4, has **121** layers and was built on a collection of **112,120** chest X-rays [S112]. Its layers are of a kind you will meet in Module 5, but its answer comes from the same steps: weighted sums, activation functions, and a sigmoid at the end.
:::

:::realworld Tech: counting to billions
AlexNet, from 2012, had **60 million** parameters [S3]. GPT-3, a language network from 2020, has **175 billion** [S115]. If each one is stored in 2 bytes, that makes 350 billion bytes, or 350 gigabytes, only to hold the weights and biases.
:::

:::realworld Business: choosing videos
The recommendation system described by engineers at YouTube uses two deep networks, one to pick possible videos and one to rank them [S8]. The person is waiting while the forward passes run, so size is also a question of time.
:::

## Code

### A layer and a network

```python
import numpy as np

def relu(z): return np.maximum(0, z)
def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

def forward(X, layers, hidden=relu, output=softmax, show=False):
    H = X
    for i, (W, b) in enumerate(layers):
        Z = H @ W + b
        last = i == len(layers) - 1
        H = output(Z) if last else hidden(Z)
        if show: print("layer", i + 1, "z =", Z.round(3), "-> output =", H.round(3))
    return H

layers = [(np.array([[1, -1], [1, 2]]), np.array([0, -1])),
          (np.array([[1, -1], [2, 1]]), np.array([-1, 1]))]
answer = forward(np.array([[2, 1]]), layers, show=True)
```

Output:

```text
layer 1 z = [[ 3 -1]] -> output = [[3 0]]
layer 2 z = [[ 2 -2]] -> output = [[0.982 0.018]]
```

- `layers` is a list with one pair (**W**, **b**) for each layer. The columns of **W** belong to the neurons.
- `enumerate` counts the layers while the loop goes through them.
- `H` begins as the data and is replaced by the output of each layer in turn.
- The numbers agree with the table that we worked out by hand.

**The settings of our `forward`**

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `X` | The examples, one in each row | must be given | More rows give more answers |
| `layers` | The list of weights and biases | must be given | Its length is the depth |
| `hidden` | The activation function between layers | `relu` | Without a bend, all layers melt into one |
| `output` | The function after the last layer | `softmax` | Choose it to fit the task |
| `show` | Print every step | `False` | Useful for finding mistakes |

```python
x = np.array([[2, 1]])
nothing = lambda z: z
print("default:       ", forward(x, layers).round(3))
print("hidden=tanh:   ", forward(x, layers, hidden=np.tanh).round(3))
print("hidden=nothing:", forward(x, layers, hidden=nothing).round(3))
print("output=nothing:", forward(x, layers, output=nothing))
```

Output:

```text
default:        [[0.982 0.018]]
hidden=tanh:    [[0.316 0.684]]
hidden=nothing: [[0.953 0.047]]
output=nothing: [[ 2 -2]]
```

The same weights give other answers when an activation function changes. Weights belong to the design for which they were made.

### Making and counting a network

```python
def make_network(sizes, seed=0, scale=0.1):
    rng = np.random.default_rng(seed)
    return [(scale * rng.normal(size=(n, m)), np.zeros(m)) for n, m in zip(sizes[:-1], sizes[1:])]

def count(layers):
    return sum(W.size + b.size for W, b in layers)

net = make_network([64, 32, 32, 10])
print([W.shape for W, b in net], "parameters:", count(net))
for sizes in ([64, 10], [64, 46, 10], [64, 64, 64, 10], [64, 128, 128, 10]):
    print(sizes, count(make_network(sizes)))
```

Output:

```text
[(64, 32), (32, 32), (32, 10)] parameters: 3466
[64, 10] 650
[64, 46, 10] 3460
[64, 64, 64, 10] 8970
[64, 128, 128, 10] 26122
```

`zip(sizes[:-1], sizes[1:])` pairs each size with the next one: (64, 32), (32, 32), (32, 10). The setting `scale` makes the random starting weights small, and Module 4 explains how to choose it. Doubling both hidden widths from 64 to 128 makes the network about three times as large.

### Real digits through an untrained network

```python
from sklearn.datasets import load_digits

digits = load_digits()
X = digits.images.reshape(1797, 64) / 16
P = forward(X, net)
print("shape:", P.shape, " each row adds up to", P.sum(axis=1).min().round(6))
print("first digit:", P[0].round(2))
print("right answers:", f"{(P.argmax(axis=1) == digits.target).mean():.1%}")
```

Output:

```text
shape: (1797, 10)  each row adds up to 1.0
first digit: [0.1  0.1  0.1  0.1  0.1  0.1  0.1  0.1  0.1  0.11]
right answers: 7.1%
```

The digits are a public dataset [S9]. We divide by 16 so that every input lies between 0 and 1. The shapes are right, and the probabilities add up to 1, but the network gives nearly the same value to every digit. It has not learned anything. **A forward pass always gives an answer, even a useless one.**

### Width: placing bends by hand

```python
def temperature(h): return 15 - 8 * np.cos(2 * np.pi * (h - 4) / 24)   # made-up curve
hours = np.linspace(0, 24, 1001).reshape(-1, 1)

def bends(n):
    t = np.linspace(0, 24, n + 1)
    slopes = np.diff(temperature(t)) / np.diff(t)
    change = np.diff(slopes, prepend=0)
    return [(np.ones((1, n)), -t[:-1]), (change.reshape(n, 1), temperature(t[:1]))]

for n in (2, 4, 8, 16, 32):
    guess = forward(hours, bends(n), output=nothing)
    print(n, "neurons, largest error", abs(guess - temperature(hours)).max().round(2), "degrees")
```

Output:

```text
2 neurons, largest error 7.08 degrees
4 neurons, largest error 2.27 degrees
8 neurons, largest error 0.6 degrees
16 neurons, largest error 0.15 degrees
32 neurons, largest error 0.04 degrees
```

`np.linspace(0, 24, 1001)` gives 1,001 evenly spaced numbers from 0 to 24. In `np.diff`, `prepend=0` puts a 0 in front first, so the first slope counts as a change from 0.

Neuron *j* starts to fire at the hour *t*ⱼ. Its output weight says how much steeper or flatter the line becomes from there on. Twice as many neurons cut the largest error to about a quarter, once the bends are close enough together.

### Common errors and how to fix them

```python
broken = [(np.ones((4, 8)), np.zeros(8)), (np.ones((6, 2)), np.zeros(2))]
forward(np.ones((5, 4)), broken)  # error
```

Output:

```text
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 6 is different from 8)
```

The first layer gives 8 numbers, but the second expects 6. The output size of each layer must equal the input size of the next. Building the layers from one list of sizes, as `make_network` does, avoids this.

```python
scores = np.array([[-1.0, -3.0]])
print("ReLU before softmax:", softmax(relu(scores)))
print("softmax alone:      ", softmax(scores).round(3))
```

Output:

```text
ReLU before softmax: [[0.5 0.5]]
softmax alone:       [[0.881 0.119]]
```

Here ReLU was also applied to the last layer. Both negative scores became 0, and the difference between the classes was lost. Hidden activation functions belong between the layers, not after the last one.

### Practice examples

**Practice 1.** Count the parameters of a 784-256-10 network, first by hand, then in code.

```python
print((784 + 1) * 256 + (256 + 1) * 10, count(make_network([784, 256, 10])))
```

Output:

```text
203530 203530
```

**Practice 2.** Show that a batch gives the same answers as one example at a time.

```python
one_by_one = np.vstack([forward(X[i:i+1], net) for i in range(5)])
print(np.allclose(one_by_one, forward(X[:5], net)))
```

Output:

```text
True
```

`np.vstack` puts rows on top of each other. `X[i:i+1]` keeps two axes, which `X[i]` would not.

**Practice 3.** Fold a line again and again, and count the straight pieces.

```python
line = np.linspace(0, 1, 1025).reshape(-1, 1)
fold = [(np.ones((1, 2)), np.array([0, -0.5])), (np.array([[2], [-4]]), np.zeros(1))]
H = line
for depth in range(1, 6):
    H = forward(H, fold, output=nothing)
    turns = (np.diff(np.sign(np.diff(H[:, 0]))) != 0).sum()
    print(depth, "times:", turns + 1, "pieces")
```

Output:

```text
1 times: 2 pieces
2 times: 4 pieces
3 times: 8 pieces
4 times: 16 pieces
5 times: 32 pieces
```

**Practice 4.** Swap two hidden neurons, together with their weights. Does the answer change?

```python
(W1, b1), (W2, b2) = layers
swapped = [(W1[:, [1, 0]], b1[[1, 0]]), (W2[[1, 0]], b2)]
print(forward(x, layers).round(3), forward(x, swapped).round(3))
```

Output:

```text
[[0.982 0.018]] [[0.982 0.018]]
```

The order of the neurons in a hidden layer has no meaning.

### Small project: a hand-set network that sorts recycling items by weight and size

**The task.** A sorting machine weighs each item in grams and measures its longest side in centimetres. It must choose one of four bins:

| Bin | Rule |
|---|---|
| 0 metal | up to 100 g and up to 18 cm |
| 1 plastic | up to 100 g and longer than 18 cm |
| 2 glass | more than 100 g |
| 3 check by hand | more than 1,000 g, or longer than 40 cm; this beats all the other rules |

Build a network that follows the rules, without training. The rules and items are made up.

```python
bins = ["metal", "plastic", "glass", "check by hand"]
items = [("drinks can", 15, 12, 0), ("food tin", 60, 11, 0), ("bottle cap", 2, 3, 0),
         ("water bottle", 25, 25, 1), ("shampoo bottle", 50, 20, 1), ("jam jar", 200, 11, 2),
         ("wine bottle", 450, 30, 2), ("car battery", 15000, 25, 3), ("plastic crate", 90, 55, 3),
         ("frying pan", 1200, 38, 3)]
X = np.array([[g, cm] for _, g, cm, _ in items], dtype=float)
truth = np.array([t for *_, t in items])
print(X.shape, truth)
```

Output:

```text
(10, 2) [0 0 0 1 1 2 2 3 3 3]
```

**Why one layer is not enough.** Take a brick of 1,500 g and 20 cm, and a plastic pipe of 30 g and 50 cm. Both belong in bin 3. Exactly halfway between them lies an item of 765 g and 35 cm, which is glass. Without a hidden layer, every score of a halfway item is the average of the two scores. If bin 3 wins at both ends, it also wins in the middle. So a single layer must make a mistake here.

**Steps**

1. Write down the four yes-or-no questions hidden in the rules.
2. Make one step neuron for each question. That is the hidden layer.
3. Give each bin a score, so that the right bin always has the highest one.
4. Run all ten items, and compare the answers with `truth`.
5. Try items on the edges of the rules.

**Hints**

- A neuron that asks "heavier than 100 g?" has the weights (1, 0) and the bias −100.
- Let later rules shout louder. If "plastic" gives 1 point, let "glass" give 2 and "check" give 3.
- Metal applies when no question is answered with yes. A small bias is enough for it.

**Solution**

```python
def step(z): return np.where(z > 0, 1.0, 0.0)

#             >100 g  >18 cm  >1000 g  >40 cm
W1 = np.array([[1,      0,      1,       0],     # weight
               [0,      1,      0,       1]])    # size
b1 = np.array([-100,  -18,   -1000,    -40])
#             metal  plastic  glass  check
W2 = np.array([[0,     0,       2,     0],       # heavier than 100 g
               [0,     1,       0,     0],       # longer than 18 cm
               [0,     0,       0,     3],       # heavier than 1000 g
               [0,     0,       0,     3]])      # longer than 40 cm
b2 = np.array([0.5,    0,       0,     0])
sorter = [(W1, b1), (W2, b2)]

scores = forward(X, sorter, hidden=step, output=nothing)
choice = scores.argmax(axis=1)
for (name, *_), s, c in zip(items, scores, choice):
    print(f"{name:<15} {s}  {bins[c]}")
print("right:", (choice == truth).sum(), "of", len(items), " parameters:", count(sorter))
```

Output:

```text
drinks can      [0.5 0.  0.  0. ]  metal
food tin        [0.5 0.  0.  0. ]  metal
bottle cap      [0.5 0.  0.  0. ]  metal
water bottle    [0.5 1.  0.  0. ]  plastic
shampoo bottle  [0.5 1.  0.  0. ]  plastic
jam jar         [0.5 0.  2.  0. ]  glass
wine bottle     [0.5 1.  2.  0. ]  glass
car battery     [0.5 1.  2.  3. ]  check by hand
plastic crate   [0.5 1.  0.  3. ]  check by hand
frying pan      [0.5 1.  2.  3. ]  check by hand
right: 10 of 10  parameters: 32
```

**Check it more widely.** Ten items prove little. Here we write the rules as ordinary code and compare the two on 100,000 random items, and on the edges.

```python
def rules(g, cm):
    if g > 1000 or cm > 40: return 3
    if g > 100: return 2
    return 1 if cm > 18 else 0

rng = np.random.default_rng(0)
many = np.column_stack([rng.uniform(0, 1500, 100_000), rng.uniform(0, 60, 100_000)])
edges = np.array([[g, cm] for g in (100, 100.1, 1000, 1000.1) for cm in (18, 18.1, 40, 40.1)])
for name, A in (("random", many), ("edges", edges)):
    c = forward(A, sorter, hidden=step, output=nothing).argmax(axis=1)
    print(name, (c == [rules(g, cm) for g, cm in A]).sum(), "of", len(A), "agree")
```

Output:

```text
random 100000 of 100000 agree
edges 16 of 16 agree
```

`rng.uniform(0, 1500, 100_000)` draws 100,000 random numbers between 0 and 1,500, and `np.column_stack` puts two lists side by side as columns.

![Map of the four bins with weight on the horizontal axis and size on the vertical axis. Metal fills the lower left corner and plastic the area above it. Glass fills the wide middle. Check by hand forms an L-shape turned upside down along the top and the right side. The items of the project, except the car battery, lie in their right areas.](images/topic-5-recycling.svg)

*What to notice: four straight cuts from the hidden layer are combined into areas, one of them with a corner. The car battery, at 15,000 g, is far off the chart to the right.*

**What the project shows.** The first layer asks simple questions, and the second combines the answers. That is what layers are for. It also shows a limit: a small plastic pot of 10 g and 8 cm goes to "metal". The network follows its rules perfectly, but weight and size cannot tell plastic from metal. No network can make up for missing information. In Module 2, networks will find their weights by themselves.

## Common mistakes

:::warning Counting the input layer
A 64-32-10 network has a depth of 2, not 3, if we count layers with parameters. Say how you count.
:::

:::warning Forgetting the biases
A layer from 32 to 10 has 330 parameters, not 320.
:::

:::warning Believing that parameters depend on the number of examples
The batch size changes the size of X and of the results, but never the size of W and b.
:::

## Key points

:::key The parts
The input layer holds the data, the hidden layers build features, and the output layer gives the answer in a form that fits the task.
:::

:::key The count
A fully connected layer has (inputs + 1) × neurons parameters.
:::

:::key The forward pass
For each layer: multiply, add the bias, apply the activation function, pass it on.
:::

:::key Width and depth
Width adds more bends side by side. Depth builds on bends that are already there. Both cost parameters, and more is not always better.
:::

## Exam practice

**Short questions**

1. *How many parameters does a 10-20-5 network have?* (3 marks)

   **Model answer:** The first layer has (10 + 1) × 20 = 220, and the second has (20 + 1) × 5 = 105. Together that is 325.

2. *Why are hidden layers called hidden?* (2 marks)

   **Model answer:** Because the data gives only the inputs and the right final answers. It does not say what the outputs of the layers in between should be.

3. *A batch has shape (100, 12) and goes through a 12-30-4 network. Give the shape after each layer.* (2 marks)

   **Model answer:** (100, 30) after the hidden layer and (100, 4) after the output layer.

4. *What does the universal approximation theorem say, and what does it leave open?* (4 marks)

   **Model answer:** A network with one hidden layer, a suitable activation function and enough neurons can come as close as we like to any continuous function on a limited range. It does not say how many neurons are needed, and it does not promise that training finds the right weights.

**Long questions**

5. *A network has W₁ with columns (1, 0) and (1, −1), b₁ = (−1, 0), ReLU, then one output neuron with weights (2, 3) and bias 1 and no activation function. Work out the output for x = (3, 1) and for x = (0, 2).* (8 marks)

   **Model answer:** For (3, 1): the hidden z values are 1×3 + 0×1 − 1 = 2 and 1×3 − 1×1 + 0 = 2. ReLU leaves both unchanged. The output is 2×2 + 3×2 + 1 = 11. For (0, 2): the hidden z values are 0 + 0 − 1 = −1 and 0 − 2 + 0 = −2. ReLU turns both into 0. The output is 2×0 + 3×0 + 1 = 1, which is the bias alone.

6. *Compare making a network wider with making it deeper. Discuss what each can do, what it costs, and how you would decide.* (8 marks)

   **Model answer:** A wider layer has more neurons that look at the same inputs, so with ReLU it can draw more straight pieces, at most one more than the number of neurons for a single input. A deeper network applies bends to a result that is already bent, so in suitable cases the number of pieces can double with each small layer. In our example, five layers of two neurons gave 32 pieces, while one layer of ten neurons gives at most 11. Width costs many parameters when neighbouring layers are both wide, because their sizes are multiplied. Depth adds steps that must wait for one another, and signals can fade in deep networks, as with sigmoid. No formula gives the best size. I would start with a small network, test it on data that was kept aside, and make it wider or deeper only while the results there improve.

## Sources

- [S3] Krizhevsky, Sutskever and Hinton, 2012
- [S8] Covington, Adams and Sargin, 2016
- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S101] Goodfellow, Bengio and Courville, *Deep Learning*, Chapter 6
- [S102] *Dive into Deep Learning*, "Multilayer Perceptrons"
- [S103] *Dive into Deep Learning*, "Linear Regression"
- [S112] Rajpurkar and others, CheXNet, 2017
- [S114] Vaswani and others, "Attention Is All You Need", 2017
- [S115] Brown and others, GPT-3, 2020

Links and notes are in `sources.md`. The graphs come from our own runs: see `images/topic-5-graphs.py`.
