# Topic 4: Backpropagation

## What you will learn

By the end of this topic you can:

- explain how one error at the end of a network is shared out among all its weights
- work out every slope of a small network by hand
- write the backward pass for a network with one hidden layer, for a whole batch at once
- check your slopes against small measured steps, and find a mistake with that check
- say why backpropagation is fast, and what it costs in memory

**What you need first:** Module 1, and Topics 1 to 3 of this module: losses, partial derivatives, the chain rule and gradient descent.

## The idea in plain words

In Topic 3 you walked downhill. For that you needed the slope of the loss for every weight. With one or two weights, that is easy. A real network may have millions. How do you find millions of slopes without waiting for days?

**An everyday comparison.** A restaurant gets a bill that is 40 coins too high. The manager asks the kitchen: how much of this comes from you? The kitchen asks its three cooks the same question. Each cook looks only at two things: the share of the blame that arrived, and their own part in the work. Nobody has to study the whole restaurant.

A network does the same. The loss is known at the end. The last layer works out its share and hands a message to the layer before it. That layer does the same, back to the first layer. This is **backpropagation**: sending the error backwards.

**Where the comparison stops being true.** Blame in a restaurant adds up to 40 coins. Slopes do not add up to the loss. A slope says how fast the loss would change if you moved one weight a little. It can also be negative, which means that raising this weight would lower the loss.

## Formal definition

:::definition Backpropagation
**Backpropagation** is a method for computing the gradient of a loss with respect to all parameters of a network. It applies the chain rule layer by layer, from the output back to the input, and uses each intermediate result again instead of working it out anew.
:::

:::definition Forward pass and backward pass
The **forward pass** computes and stores the values of each layer, from the input to the loss. The **backward pass** computes the slopes of the loss, from the loss back to the first layer, with the help of the stored values.
:::

:::definition Local slope
The **local slope** of one calculation step is the derivative of its output with respect to its input. It depends only on that step, not on the rest of the network.
:::

:::formula The one rule behind everything
**slope arriving at the input = slope arriving at the output × local slope**

In symbols: **∂L/∂a = ∂L/∂b × ∂b/∂a**

- L: the loss, a single number
- a: the input of one step
- b: the output of that step
- ∂L/∂b: how the loss changes when b changes. It is known already, because we work backwards
- ∂b/∂a: the local slope
:::

These definitions follow two textbooks [S251] [S252]. One of them stresses a point that is often confused: backpropagation only **computes** the gradient. Another method, such as gradient descent, **uses** it to change the weights [S252].

The idea was found several times. A paper by Rumelhart, Hinton and Williams in *Nature* in **1986** showed that hidden neurons trained in this way come to stand for useful features of the task [S253]. Related methods from the 1960s and 1970s served mainly to control machines and processes [S252].

## How it works

### Sending the error backwards

Break a network into tiny steps: multiply, add, apply an activation. Each step needs only its own small rule. Three rules cover most of what you need [S254].

![Three small steps with values going forward and slopes coming back. Add: inputs 3 and 4 give 7, and a returning slope of 5 goes to both inputs as 5 and 5. Multiply: inputs 3 and 4 give 12, and a returning slope of 5 becomes 20 for the input 3 and 15 for the input 4. ReLU: the input minus 2 gives 0, and the returning slope of 5 becomes 0.](images/topic-4-rules.svg)

*What to notice: when two numbers are multiplied, each one receives the slope times the other number.*

| Step | Forward | Local slope | What goes back |
|---|---|---|---|
| Add | b = a₁ + a₂ | 1 for both | The slope, unchanged, to both inputs |
| Multiply | b = w × a | a for w, and w for a | Slope × the other factor |
| ReLU | b = max(0, a) | 1 if a > 0, otherwise 0 | The slope, or nothing |
| Sigmoid | b = σ(a) | b × (1 − b) | Slope × b × (1 − b) |
| Tanh | b = tanh(a) | 1 − b² | Slope × (1 − b²) |

At a = 0 the ReLU has a corner, so it has no single slope there. Programs simply choose a value. We use 0.

**What if one value is used twice?** A hidden neuron often feeds several neurons in the next layer. Then a slope comes back along every one of these paths. You **add** them [S254]. If a neuron receives 3 from one path and −1 from another, its slope is 2.

**Why go backwards?** Look at the number of paths. Take three hidden layers with 10 neurons each. One input can reach the output along 10 × 10 × 10 = **1,000** paths. If you followed each path alone, you would repeat the same multiplications over and over. Going backwards, you finish each neuron once, and all paths through it share that result. The work then grows with the number of connections, which is the same order of work as the forward pass [S252].

:::key What each layer needs
To find its slopes, a layer needs only two things: the slope that arrives from the layer after it, and the values that it stored in the forward pass.
:::

### A worked example by hand

The network has 2 inputs, 2 hidden neurons with ReLU, and 1 output without an activation. The loss is the squared error for one example.

- Inputs: x₁ = 1, x₂ = 2. The right answer is y = 3.
- Weights into h₁: 1 (from x₁) and 0.5 (from x₂). Weights into h₂: −1 (from x₁) and 1 (from x₂).
- Weights into the output: v₁ = 0.5 (from h₁) and v₂ = −1 (from h₂).
- Biases: 0 for both hidden neurons, and c = 1 for the output.

**Forward pass**

| Step | Working | Result |
|---|---|---|
| Weighted sum of neuron 1 | 1×1 + 2×0.5 + 0 | z₁ = 2 |
| Weighted sum of neuron 2 | 1×(−1) + 2×1 + 0 | z₂ = 1 |
| ReLU | both sums are positive | h₁ = 2, h₂ = 1 |
| Output | 2×0.5 + 1×(−1) + 1 | ŷ = 1 |
| Loss | (1 − 3)² | L = **4** |

**Backward pass**

| Step | Rule | Working | Slope |
|---|---|---|---|
| Output ŷ | 2(ŷ − y) | 2 × (1 − 3) | −4 |
| Weight v₁ | slope of ŷ × h₁ | −4 × 2 | **−8** |
| Weight v₂ | slope of ŷ × h₂ | −4 × 1 | **−4** |
| Bias c | slope of ŷ × 1 | −4 × 1 | **−4** |
| Hidden value h₁ | slope of ŷ × v₁ | −4 × 0.5 | −2 |
| Hidden value h₂ | slope of ŷ × v₂ | −4 × (−1) | 4 |
| Sums z₁ and z₂ | × 1, because both sums are positive | −2 × 1 and 4 × 1 | −2 and 4 |
| Weights into h₁ | slope of z₁ × input | −2 × 1 and −2 × 2 | **−2 and −4** |
| Weights into h₂ | slope of z₂ × input | 4 × 1 and 4 × 2 | **4 and 8** |
| Biases of h₁ and h₂ | slope of z × 1 | −2 × 1 and 4 × 1 | **−2 and 4** |

![The same network drawn twice. Forward: inputs 1 and 2 lead to hidden values 2 and 1, an output of 1 and a loss of 4. Backward: the slope 1 at the loss becomes minus 4 at the output, then minus 2 and 4 at the hidden neurons. The slopes of the weights are minus 8 and minus 4 in the last layer, and minus 2, minus 4, 4 and 8 in the first.](images/topic-4-worked.svg)

*What to notice: to get the slope of a weight, multiply the orange number after it by the blue number before it. For the last top line: −4 × 2 = −8.*

**One step of gradient descent.** Take a learning rate of 0.01 and subtract 0.01 × slope from every parameter. For example, v₁ becomes 0.5 − 0.01 × (−8) = 0.58. With all nine parameters changed, the output moves from 1 to 1.54, and the loss falls from 4 to about **2.13**. The code below confirms it.

### Backpropagation in code

For a whole batch, the same rules become matrix products. As in Module 1, each row of **X** is one example. The network has one hidden layer with ReLU, and a softmax with cross-entropy at the end.

The start is pleasant. For softmax followed by cross-entropy, the slope of the loss for each score is simply **probability minus target**. Here is why. For one example with right class *k*, the loss is −ln(p of class *k*), which can be written as −(score of *k*) + ln(sum of e to each score). The slope of the first part is −1 for class *k* and 0 for the others. The slope of the second part is e to that score, divided by the sum, and that is the probability. Together: p − 1 for the right class, and p for every other class.

:::formula The backward pass for one hidden layer
1. **D₂ = (P − Y) / n**
2. slope of **W₂** = **HᵀD₂**, and slope of **b₂** = column sums of **D₂**
3. **D₁ = (D₂W₂ᵀ) ⊙ f′(Z₁)**
4. slope of **W₁** = **XᵀD₁**, and slope of **b₁** = column sums of **D₁**

- **X**: inputs, one row for each of the *n* examples
- **Z₁ = XW₁ + b₁**: weighted sums of the hidden layer
- **H** = f(**Z₁**): hidden values, with activation f
- **P**: softmax probabilities, and **Y**: one-hot targets
- **D₂**, **D₁**: slopes of the loss for the weighted sums of the output layer and the hidden layer
- f′: slope of the activation. For ReLU it is 1 or 0
- ⊙: multiply matching entries, `*` in NumPy
- ᵀ: rows and columns swapped, `.T` in NumPy
:::

Step 1 divides by *n* because the loss is the average over the batch. The other steps follow a textbook's version [S251].

Shapes are the best memory aid. **A gradient has the same shape as its parameter.** Suppose 32 examples have 4 inputs, and there are 6 hidden neurons and 3 classes. **H** is (32, 6) and **D₂** is (32, 3). The slope of **W₂** must be (6, 3). The only product that gives this is **Hᵀ** times **D₂**: (6, 32) times (32, 3).

**The price: memory.** The backward pass needs **X**, **H** and **P**, so the forward pass must keep them. The stored values grow with the batch size, while the weights do not [S251]. When a trained network only predicts, there is no backward pass, and it can throw each layer's values away as soon as the next layer has used them. This is one reason why training needs more memory than use.

### Checking gradients

A wrong backward pass often gives no error message. The loss may even fall, only more slowly. You need an independent check.

You know one from Topic 2: move a weight a little and see how the loss changes. This is far too slow for training, but it is simple, and it does not use your backward pass at all.

:::definition Gradient check
A **gradient check** compares the slopes from backpropagation with slopes measured by moving each parameter a small step to both sides.
:::

:::formula Measured slope and relative difference
**measured slope = (L(w + h) − L(w − h)) / (2h)**

**relative difference = ‖g − m‖ / (‖g‖ + ‖m‖)**

- L(w + h): the loss when only the weight w is raised by h
- h: a small step, such as 0.00001
- **g**: all slopes from backpropagation, in one long vector
- **m**: all measured slopes, in the same order
- ‖ ‖: the length of a vector, the square root of the sum of its squares
:::

Why divide by the sizes? A difference of 0.001 is tiny if the slopes are near 100, and terrible if they are near 0.001.

As a rough guide, a relative difference near **10⁻⁷** or below is good, and one above **10⁻²** probably means a mistake [S255]. Values in between ask for a closer look. In a network with ReLU, up to about 10⁻⁴ can still be fine, because of the corners [S255]. That source compares slopes one by one, and divides by the larger of the two sizes, not by their sum. For the same two slopes, our number is therefore between half as large and equally large. For a guide in powers of ten, this makes no real difference. Use `float64` for the check, since `float32` alone can cause large differences [S255].

![Relative difference against the step h, both on scales of powers of ten. For the central method it falls from about 10 to the minus 3 at the smallest step to about 4 times 10 to the minus 11 at a step of 10 to the minus 5, then rises again. Stepping forward only is never better than about 3 times 10 to the minus 8.](images/topic-4-step.svg)

*What to notice: both curves are lowest in the middle. A long step misses the bend of the curve. A tiny step subtracts two almost equal numbers, and rounding ruins the result.*

## Examples

:::example 1. Simple: a chain of two multiplications
Let a = 3w and L = 2a, with w = 5. Forward: a = 15 and L = 30. Backward: the slope at a is 2, and the slope at w is 2 × 3 = **6**. Check: with w = 6, a = 18 and L = 36. The loss rose by 6 for a step of 1.
:::

:::example 2. By hand: a silent neuron
Take the network above, but set the bias of h₂ to −2. Now z₂ = 1 − 2 = −1, so h₂ = 0. The output is 2 × 0.5 + 0 + 1 = 2, and the loss is (2 − 3)² = 1. The slope at ŷ is −2. The slope at h₂ is −2 × (−1) = 2, but the ReLU multiplies it by 0. All weights **into** h₂ get slope 0, and so does v₂, because h₂ = 0. This example teaches h₂ nothing. Another example in the batch may still do so.
:::

:::example 3. In between: softmax and cross-entropy
The probabilities are 0.7, 0.2 and 0.1, and the second class is right. The target is (0, 1, 0). The slopes for the scores are (0.7, −0.8, 0.1). Gradient descent subtracts them, so the second score goes up and the other two go down. Note that the slopes add up to 0.
:::

:::example 4. Realistic: counting the work
A network for digits has 64 inputs, 32 hidden neurons and 10 outputs. It has 64×32 + 32 + 32×10 + 10 = **2,410** parameters. Measuring every slope with steps to both sides needs 2 × 2,410 = **4,820** forward passes for one update. Backpropagation needs one forward and one backward pass. That is why the measured slopes are for checking only.
:::

## Real-world use

:::realworld Finance: the risk of a bank's contracts
Banks want to know how the value of a contract reacts to many market prices. That is a gradient. Giles and Glasserman published a backward method for it in the magazine *Risk* in **2006**, for cases with many inputs [S256]. A later talk by Giles puts the cost at no more than about **4 times** the original calculation, however many sensitivities are wanted [S257].
:::

:::realworld Research: weather forecasts
Before a forecast starts, the computer needs the best picture of today's weather. The European weather centre ECMWF compares a model run with measurements, and finds the gradient by running a companion model **backward in time**. Its training course also teaches staff to test that code with small steps, just as you do here [S258].
:::

:::realworld Business: reading bank cheques
In 1998 LeCun and others described a system that reads the amounts on cheques. Gradients flow back through several connected parts, not just one network. The paper reports that it was in commercial use and read **several million cheques a day** [S259].
:::

:::realworld Tech: programs that write the backward pass
Libraries record the forward calculation and work out the backward pass by themselves. This is called **automatic differentiation**, and backpropagation is a special case of it [S260]. Module 3 uses such a library.
:::

## Code

All you need is NumPy. First, the example that you worked out by hand.

### The worked example, checked

```python
import numpy as np

x = np.array([1.0, 2.0])
y = 3.0
W1 = np.array([[1.0, -1.0], [0.5, 1.0]])   # one column for each hidden neuron
b1 = np.zeros(2)
v = np.array([0.5, -1.0])
c = 1.0

# forward
z = x @ W1 + b1
h = np.maximum(0, z)
y_hat = h @ v + c
loss = (y_hat - y) ** 2
print("h:", h, "output:", y_hat, "loss:", loss)

# backward
d_out = 2 * (y_hat - y)
g_v, g_c = d_out * h, d_out
d_h = d_out * v
d_z = d_h * (z > 0)
g_W1, g_b1 = np.outer(x, d_z), d_z
print("slopes of v:", g_v, " of c:", g_c)
print("slopes of W1:\n", g_W1)
print("slopes of b1:", g_b1)
```

Output:

```text
h: [2. 1.] output: 1.0 loss: 4.0
slopes of v: [-8. -4.]  of c: -4.0
slopes of W1:
 [[-2.  4.]
 [-4.  8.]]
slopes of b1: [-2.  4.]
```

- `np.maximum(0, z)` is the ReLU: it compares each entry with 0.
- `(z > 0)` gives True or False. In a multiplication they count as 1 and 0, so this is the slope of the ReLU.
- `np.outer(x, d_z)` multiplies every entry of `x` with every entry of `d_z`. Row *i*, column *j* is the slope of the weight from input *i* to neuron *j*.

Now one step downhill:

```python
lr = 0.01
W1n, b1n, vn, cn = W1 - lr * g_W1, b1 - lr * g_b1, v - lr * g_v, c - lr * g_c
new = np.maximum(0, x @ W1n + b1n) @ vn + cn
print(f"output {new:.4f}, loss {(new - y) ** 2:.4f}")
```

Output:

```text
output 1.5400, loss 2.1316
```

### A backward pass for a whole batch

```python
def softmax(S):
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

def forward(params, X):
    W1, b1, W2, b2 = params
    Z1 = X @ W1 + b1
    H = np.maximum(0, Z1)
    P = softmax(H @ W2 + b2)
    return P, (X, Z1, H)

def cross_entropy(P, labels):
    return -np.log(P[np.arange(len(labels)), labels]).mean()

def backward(params, P, store, labels):
    W1, b1, W2, b2 = params
    X, Z1, H = store
    n = len(labels)
    D2 = (P - np.eye(P.shape[1])[labels]) / n
    D1 = (D2 @ W2.T) * (Z1 > 0)
    return [X.T @ D1, D1.sum(axis=0), H.T @ D2, D2.sum(axis=0)]
```

- `forward` returns the probabilities **and** the values that the backward pass will need.
- In `softmax`, the largest score of each row is subtracted first. This does not change the result, and it keeps `np.exp` from growing too large.
- `P[np.arange(n), labels]` picks, for each row, the probability of the right class.
- `np.eye(...)[labels]` makes the one-hot targets, as in Module 1, Topic 2.
- `backward` holds the four steps of the formula box, one after the other.

Try it on a small made-up batch, and compare the shapes:

```python
rng = np.random.default_rng(0)
X = rng.normal(size=(32, 4))
labels = rng.integers(0, 3, size=32)
params = [rng.normal(size=(4, 6)), np.zeros(6), rng.normal(size=(6, 3)), np.zeros(3)]

P, store = forward(params, X)
grads = backward(params, P, store, labels)
print(f"loss {cross_entropy(P, labels):.4f}")
for name, p, g in zip(["W1", "b1", "W2", "b2"], params, grads):
    print(name, p.shape, g.shape)
```

Output:

```text
loss 3.0750
W1 (4, 6) (4, 6)
b1 (6,) (6,)
W2 (6, 3) (6, 3)
b2 (3,) (3,)
```

**The setting `keepdims`** of `sum` and `max`:

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `axis` | The direction to add along | `None`: everything | `axis=1` gives one total for each row |
| `keepdims` | Keep the used-up axis with size 1 | `False` | With `True`, a (32, 3) array gives (32, 1), which can be broadcast back over the rows |

```python
E = np.exp(np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 3.0]]))
print(E.sum(axis=1).shape, E.sum(axis=1, keepdims=True).shape)
print((E / E.sum(axis=1, keepdims=True)).round(3))
```

Output:

```text
(2,) (2, 1)
[[0.245 0.665 0.09 ]
 [0.045 0.045 0.909]]
```

### Checking the slopes

```python
def measured(params, X, labels, h=1e-5):
    out = []
    for p in params:
        m = np.zeros_like(p)
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + h
            up = cross_entropy(forward(params, X)[0], labels)
            p[i] = old - h
            down = cross_entropy(forward(params, X)[0], labels)
            p[i] = old
            m[i] = (up - down) / (2 * h)
        out.append(m)
    return out

def relative_difference(a, b):
    a = np.concatenate([g.ravel() for g in a])
    b = np.concatenate([g.ravel() for g in b])
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b))

m = measured(params, X, labels)
print(f"relative difference: {relative_difference(grads, m):.1e}")
```

Output:

```text
relative difference: 3.0e-11
```

- `np.ndindex(p.shape)` walks through every position of the array.
- `p[i] = old` puts the weight back. Forget it, and the next slopes are measured on a changed network.
- `ravel()` turns an array into one long vector, and `np.linalg.norm` is the length of a vector.

The difference is tiny, so the backward pass is right.

**The settings of `measured`**

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `params` | The list of weights and biases | It must be given | Must hold `float64` numbers, or rounding spoils the check |
| `X`, `labels` | The examples | They must be given | A few examples are enough, and faster |
| `h` | The size of the step | 0.00001 | Too long: the curve bends. Too short: rounding |

```python
for h in (1e-1, 1e-3, 1e-5, 1e-9, 1e-13):
    print(f"h = {h:.0e}   relative difference {relative_difference(grads, measured(params, X, labels, h)):.1e}")
```

Output:

```text
h = 1e-01   relative difference 8.1e-03
h = 1e-03   relative difference 2.0e-08
h = 1e-05   relative difference 3.0e-11
h = 1e-09   relative difference 2.4e-07
h = 1e-13   relative difference 3.2e-03
```

This is the U shape of the graph above, now for our ReLU network. Again, a step near 10⁻⁵ works well.

### Finding a mistake with the check

Here is a backward pass that forgets the slope of the ReLU. It runs without complaint.

```python
def backward_wrong(params, P, store, labels):
    W1, b1, W2, b2 = params
    X, Z1, H = store
    D2 = (P - np.eye(P.shape[1])[labels]) / len(labels)
    D1 = D2 @ W2.T                      # the slope of the ReLU is missing
    return [X.T @ D1, D1.sum(axis=0), H.T @ D2, D2.sum(axis=0)]

wrong = backward_wrong(params, P, store, labels)
print(f"all together: {relative_difference(wrong, m):.1e}")
for name, a, b in zip(["W1", "b1", "W2", "b2"], wrong, m):
    print(f"{name}: {relative_difference([a], [b]):.1e}")
```

Output:

```text
all together: 2.8e-01
W1: 5.4e-01
b1: 2.8e-01
W2: 2.5e-11
b2: 4.8e-12
```

The check on each parameter shows **where** the mistake is. W2 and b2 are right, W1 and b1 are wrong. So the mistake lies between them, in the step from `D2` to `D1`.

The next picture shows the same kind of mistake in a network with tanh.

![Two scatter plots of backpropagation slopes against measured slopes for 51 parameters. With correct code all points lie on the diagonal. Without the slope of tanh, many points lie far away from it, and some even have the wrong sign.](images/topic-4-check.svg)

*What to notice: some points on the right still lie on the line. They belong to the last layer, which the mistake does not touch.*

### Common errors and how to fix them

```python
P, (X_, Z1, H) = forward(params, X)
D2 = (P - np.eye(3)[labels]) / 32
D2 @ H.T @ X  # error
```

Output:

```text
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 6 is different from 3)
```

The factors are in the wrong order. Write the shape that you want, here (4, 6) for `W1`, and find the product that gives it.

```python
int_params = [np.array([1, 2, 3])]
int_params[0] -= 0.1 * np.array([1.0, 1.0, 1.0])  # error
```

Output:

```text
UFuncTypeError: Cannot cast ufunc 'subtract' output from dtype('float64') to dtype('int64') with casting rule 'same_kind'
```

Whole numbers cannot hold a small change. Create weights with decimal numbers, such as `1.0`, or use `astype(float)`.

The next mistake gives no message at all. If you forget to divide by *n*, every slope is 32 times too large, which acts like a learning rate that is 32 times too high:

```python
too_big = [32 * g for g in grads]
print(f"{relative_difference(too_big, m):.2f}")
```

Output:

```text
0.94
```

### Practice examples

**Practice 1.** Show that the slope of the sigmoid is never above 0.25.

```python
a = np.linspace(-6, 6, 13)
s = 1 / (1 + np.exp(-a))
print((s * (1 - s)).round(3))
```

Output:

```text
[0.002 0.007 0.018 0.045 0.105 0.197 0.25  0.197 0.105 0.045 0.018 0.007
 0.002]
```

So every sigmoid step cuts the slope to a quarter or less. In deep networks this can make the slopes of the first layers very small. Module 4 returns to this problem.

**Practice 2.** Check "probability minus target" with measured slopes.

```python
s = np.array([[2.0, 0.5, -1.0]])
right = np.array([1])
rule = softmax(s) - np.eye(3)[right]
m3 = np.zeros((1, 3))
for j in range(3):
    step = np.zeros((1, 3)); step[0, j] = 1e-5
    m3[0, j] = (cross_entropy(softmax(s + step), right) - cross_entropy(softmax(s - step), right)) / 2e-5
print(rule.round(4))
print(m3.round(4))
```

Output:

```text
[[ 0.7856 -0.8247  0.0391]]
[[ 0.7856 -0.8247  0.0391]]
```

**Practice 3.** Find hidden neurons that are silent for the whole batch, and look at their slopes.

```python
quiet = [p.copy() for p in params]
quiet[1][2] = -50.0
P4, store4 = forward(quiet, X)
g4 = backward(quiet, P4, store4, labels)
print("active examples for each neuron:", (store4[1] > 0).sum(axis=0))
print("largest slope into each neuron:", abs(g4[0]).max(axis=0).round(3))
```

Output:

```text
active examples for each neuron: [12 16  0 13 18 14]
largest slope into each neuron: [0.063 0.12  0.    0.439 0.276 0.087]
```

Neuron 2 has a bias of −50, so it is off for all 32 examples. Its weights get no slope and cannot learn from this batch.

**Practice 4.** Take 200 steps of gradient descent with your own backward pass.

```python
p5 = [p.copy() for p in params]
for step in range(201):
    P5, st = forward(p5, X)
    if step % 50 == 0:
        print(step, f"{cross_entropy(P5, labels):.3f}")
    p5 = [p - 0.5 * g for p, g in zip(p5, backward(p5, P5, st, labels))]
```

Output:

```text
0 3.075
50 0.600
100 0.469
150 0.400
200 0.343
```

The labels are random, so there is nothing useful to learn here. The network is only memorising 32 examples. The next topic uses real data.

## Common mistakes

:::warning Calling backpropagation the learning itself
Backpropagation finds the slopes. Gradient descent changes the weights.
:::

:::warning Forgetting the slope of the activation
The code still runs, because the shapes stay the same. Only a gradient check finds it.
:::

:::warning Changing weights before all slopes are ready
The slopes for the first layer use the **old** **W₂**. Compute all slopes first, then update everything.
:::

:::warning Alarm at a corner of the ReLU
If a small step pushes a sum across 0, the measured slope mixes two sides. A single difference may then be larger even though your code is right [S255]. Try other examples or a smaller step before you change the code.
:::

## Key points

:::key One rule
Slope at the input = slope at the output × local slope. Slopes from several paths are added.
:::

:::key Two passes
Forward: compute and store. Backward: from the loss to the first layer, using the stored values.
:::

:::key Speed and price
One backward pass gives all slopes, for about as much work as a forward pass. The price is memory for the stored values.
:::

:::key Softmax with cross-entropy
The slope for the scores is probability minus target.
:::

:::key Check once
Compare with measured slopes, in `float64`, with a step near 10⁻⁵. Around 10⁻⁷ or less is good.
:::

## Exam practice

**Short questions**

1. *What does backpropagation compute, and what does it not do?* (2 marks)

   **Model answer:** It computes the gradient of the loss with respect to all parameters. It does not change the parameters. An optimisation method such as gradient descent does that.

2. *A multiplication step has inputs 6 and −2. The slope at its output is 3. Find the slopes at both inputs.* (2 marks)

   **Model answer:** Each input gets the slope times the other input. For 6: 3 × (−2) = −6. For −2: 3 × 6 = 18.

3. *Why must the forward pass store its values during training?* (2 marks)

   **Model answer:** The local slopes depend on them. For example, the slope of a weight is the arriving slope times the input of that weight, and the ReLU needs to know whether its input was positive.

4. *Why is a gradient check not used in place of backpropagation?* (2 marks)

   **Model answer:** It needs two forward passes for each parameter and each update. With thousands or millions of parameters that is far too slow. Backpropagation finds all slopes with one forward and one backward pass.

**Long questions**

5. *A network has one input x = 2, one hidden neuron with ReLU (weight 1.5, bias −1) and one output without an activation (weight 2, bias 0). The target is 6 and the loss is the squared error. Do the forward pass, find all four slopes, and make one step with learning rate 0.01.* (10 marks)

   **Model answer:** Forward: z = 2 × 1.5 − 1 = 2, h = 2, ŷ = 2 × 2 + 0 = 4, L = (4 − 6)² = 4. Backward: the slope at ŷ is 2 × (4 − 6) = −4. Output weight: −4 × h = −8. Output bias: −4. Slope at h: −4 × 2 = −8. The ReLU is active, so the slope at z is −8. Hidden weight: −8 × x = −16. Hidden bias: −8. Update: hidden weight 1.5 + 0.16 = 1.66, hidden bias −1 + 0.08 = −0.92, output weight 2 + 0.08 = 2.08, output bias 0 + 0.04 = 0.04. All slopes were negative, so all parameters rise, and so does the output, towards 6.

6. *Explain why backpropagation is efficient, what it costs in memory, and how you would test your own version.* (10 marks)

   **Model answer:** Many paths lead from a weight to the loss, and they share most of their steps. Following each path alone would repeat work, and the number of paths multiplies with each layer. Backpropagation starts at the loss, finishes each neuron once and uses that result for all paths through it. The work grows with the number of connections, like that of the forward pass. In return, the values of all layers must be stored until the backward pass uses them, and this memory grows with the batch size. To test it, take a small network and a few examples in `float64`. Move each parameter by a small step, such as 10⁻⁵, to both sides, and divide the change of the loss by twice the step. Compare these slopes with those from backpropagation by the relative difference, for each parameter array separately. About 10⁻⁷ or less is good. A value above 10⁻² suggests a mistake, and the wrong array nearest to the output shows where to look.

## Sources

- [S251] *Dive into Deep Learning*, section on forward and backward propagation
- [S252] Goodfellow, Bengio and Courville, *Deep Learning*, 2016, chapter 6
- [S253] Rumelhart, Hinton and Williams, *Nature*, 1986
- [S254] Stanford CS231n course notes, "Backpropagation, Intuitions"
- [S255] Stanford CS231n course notes, "Learning and evaluation"
- [S256] Giles and Glasserman, *Risk*, 2006
- [S257] Giles, talk at Quant Congress, 2008
- [S258] Chrust and Massart, ECMWF training course
- [S259] LeCun, Bottou, Bengio and Haffner, *Proceedings of the IEEE*, 1998
- [S260] Baydin, Pearlmutter, Radul and Siskind, survey of automatic differentiation, 2018

Links and notes are in `sources.md`. The graphs are made by `images/topic-4-graphs.py`.
