# Topic 2: Slopes and gradients

## What you will learn

By the end of this topic you can:

- measure the slope of a curve at one point, on paper and in code
- use six short rules to find derivatives
- find partial derivatives, and put them together into a gradient
- say what the gradient's direction and length mean
- use the chain rule for steps that follow one another
- check your own formulas with small steps, and choose a good step size

**What you need first:** Topic 1 of this module, and Module 1. No calculus: we start from zero.

## The idea in plain words

Topic 1 gave us one number, the loss, that says how bad a network is. To improve the network, we must change its weights. Should a weight go up or down? And which weight matters most?

A **slope** answers this. It says how fast the loss changes when you change a weight a little. If the slope is positive, raising the weight raises the loss, so you should lower the weight. If the slope is negative, do the opposite.

**An everyday comparison.** You stand on a hill in thick fog. You cannot see the valley, but you can feel with your feet how the ground tilts. If it rises towards the east, walk west. You do this with no map, only from the ground under your shoes.

**Where the comparison stops being true.** On a hill there are only two directions to choose: east or west, and north or south. A network has one direction for every weight, so there may be millions. Nobody can picture that. The good news is that the calculation is the same for two weights and for a million.

## Formal definition

:::definition Derivative
The **derivative** of a function *f* at a point *x* is the number that (f(x + h) − f(x)) / h comes closer and closer to, as the step *h* shrinks towards 0. It is the slope of the curve at *x*, and is written f′(x) or df/dx.
:::

:::definition Partial derivative
For a function of several variables, the **partial derivative** with respect to one of them is the derivative that you get when only this variable changes, and all the others stay fixed. It is written ∂f/∂x.
:::

:::definition Gradient
The **gradient** of a function is the vector of all its partial derivatives. It is written ∇f (say "nabla f" or "grad f").
:::

:::formula The chain rule
**If y = f(u) and u = g(x), then dy/dx = dy/du · du/dx**

- *x*: the input
- *u*: the result in the middle
- *y*: the final result
- du/dx: how fast *u* changes when *x* changes
- dy/du: how fast *y* changes when *u* changes
:::

These definitions follow *Dive into Deep Learning*, section 1.4 [S209].

## How it works

### Slope of a curve

Start with a straight line, y = 3x + 2. When *x* goes up by 1, *y* goes up by 3. It does so everywhere, so the slope is 3.

:::formula Slope between two points
**slope = change in y / change in x = (f(x + h) − f(x)) / h**

- *x*: where you start
- *h*: how far you step to the side
- f(x + h) − f(x): how much the value changed
:::

A curve is steeper in some places than in others, so its slope depends on where you stand. Take f(x) = x² at x = 3, and step a little to the right:

| Step h | f(3 + h) − 9 | Slope |
|---|---|---|
| 1 | 16 − 9 = 7 | 7 |
| 0.1 | 9.61 − 9 = 0.61 | 6.1 |
| 0.01 | 9.0601 − 9 = 0.0601 | 6.01 |
| 0.001 | 9.006001 − 9 = 0.006001 | 6.001 |

The slope comes closer and closer to **6**. That number is the derivative at x = 3.

![The curve of x squared with three straight lines through the point at x equals 1. The line for a step of 2 has slope 4, the line for a step of 1 has slope 3, and the line that just touches the curve has slope 2.](images/topic-2-secant.svg)

*What to notice: as the second point moves towards the first, the line tips until it only touches the curve. Its slope is then the derivative.*

The line that just touches the curve is called the **tangent**.

**Why always 6?** With a little algebra we can find the slope for every *x* at once:

((x + h)² − x²) / h = (x² + 2xh + h² − x²) / h = 2x + h

As *h* shrinks to 0, only **2x** is left. At x = 3 this gives 6. So the derivative of x² is itself a function, 2x. It gives the slope at any place.

![Two graphs. The left one shows the curve of x squared with three tangents: falling at minus 2, level at 0 and rising at 1.5. The right one shows the slope, a straight line through minus 4, 0 and 3 at the same places.](images/topic-2-slopes.svg)

*What to notice: where the curve falls, the slope is negative. Where the curve is at its lowest point, the slope is 0.*

How to read a slope:

| Slope | What the curve does as x grows | To make the value smaller |
|---|---|---|
| Positive | It rises | Lower x |
| Negative | It falls | Raise x |
| Zero | It is level just here | A small step does almost nothing |

You need not work out a limit each time. These rules cover this course [S209]:

| Function | Derivative | Example |
|---|---|---|
| a constant, c | 0 | 7 → 0 |
| xⁿ | n · xⁿ⁻¹ | x³ → 3x² |
| e^x | e^x | it is its own slope |
| ln(x) | 1/x | at x = 4 the slope is 0.25 |
| c · f(x) | c · f′(x) | 5x² → 10x |
| f(x) + g(x) | f′(x) + g′(x) | x² + 3x → 2x + 3 |

**Not every curve has a slope everywhere.** ReLU (Module 1, Topic 4) has a corner at 0. On its left the slope is 0, and on its right it is 1. Exactly at the corner there is no single slope. A program has to choose a value for this one point.

### Partial derivatives

A loss depends on many weights, not on one. The trick is to change **one weight at a time** and hold the others still.

Take L(w₁, w₂) = w₁² + 3w₂².

- To find ∂L/∂w₁, treat w₂ as a plain number. Then 3w₂² is a constant with slope 0, and ∂L/∂w₁ = 2w₁.
- To find ∂L/∂w₂, treat w₁ as a plain number. Then ∂L/∂w₂ = 6w₂.

At the point (2, 1), they are 2 × 2 = **4** and 6 × 1 = **6**. So here the loss reacts more to a small change of w₂ than to an equally small change of w₁.

The curly ∂ only reminds us that there are other variables, and that they are standing still.

### The gradient

Put all the partial derivatives into one vector. For the example at (2, 1), the gradient is ∇L = (4, 6). It has one entry for each weight, so it has the **same shape** as the weights [S209].

A gradient tells you two things:

- **Its direction** is the direction in which the function rises fastest. The opposite direction, −∇L, is the one in which it falls fastest [S209] [S210].
- **Its length** says how steep the slope is in that direction. Near a lowest point, the gradient becomes short.

![A map of a valley seen from above, drawn with oval height lines around the lowest point at the centre. From five points, orange arrows point outwards, across the height lines. A blue arrow from the point 2, 1 points the opposite way, downhill.](images/topic-2-gradient.svg)

*What to notice: every orange arrow crosses its height line at a right angle and points uphill. The arrows are longer where the lines are close together.*

On such a map, each oval joins places with the same loss, like the height lines on a hiking map. Notice that the blue arrow does not point exactly at the centre. "Steepest here" is not the same as "straight to the goal". This matters in Topic 3.

:::formula What a small step does
**L(w + s) ≈ L(w) + ∇L · s**

- **w**: the current weights
- **s**: a small step, one number for each weight
- ∇L · **s**: the dot product of the gradient and the step
- ≈: nearly equal, and better the smaller the step is
:::

For example, take the step (−0.1, 0) from (2, 1). The formula predicts a change of 4 × (−0.1) + 6 × 0 = −0.4. The true change is 1.9² + 3 − 7 = −0.39. That is close.

### The chain rule

A network is a chain of steps: multiply, add, activate, compare. We need the slope through all the steps together. The chain rule says: **multiply the slopes along the way**.

**An example with gears.** The first wheel turns 3 times as fast as your hand. The second turns 2 times as fast as the first. So the second wheel turns 3 × 2 = 6 times as fast as your hand.

Now with numbers. Let u = 3x + 1 and y = u². At x = 1, we get u = 4 and y = 16.

![Three boxes in a row. x equals 1 goes to u equals 4, with local slope 3. u goes to y equals 16, with local slope 8. Below, an arrow over the whole chain says 8 times 3 equals 24.](images/topic-2-chain.svg)

*What to notice: each step has its own small slope. Multiplying them gives the slope of the whole chain.*

- The slope of the first step is du/dx = 3.
- The slope of the second step is dy/du = 2u = 2 × 4 = 8.
- The whole slope is dy/dx = 8 × 3 = **24**.

Test it: at x = 1.001, u is 4.003 and y is 16.024009. The value rose by about 0.024 for a step of 0.001, which is a slope of about 24.

:::key Use the value at the right place
dy/du = 2u must be worked out at u = 4, the value in the middle. Using x = 1 there is a very common mistake.
:::

**Two ways to the same place.** Sometimes *x* reaches *y* along two paths. Then multiply along each path, and **add** the results [S209]. For y = u + v with u = x² and v = 3x, the slope is 2x + 3.

### The slopes that a network needs

With these tools we can find the gradient of a loss. Take a neuron with no activation, ŷ = w·x + b, and squared error for one example, L = (ŷ − y)². There are two steps:

1. From *w* to ŷ: the slope is *x*. From *b* to ŷ: the slope is 1.
2. From ŷ to L: the slope is 2(ŷ − y).

Multiply them, and take the average over all examples:

:::formula Gradient of MSE for a straight line
**∂L/∂w = (2/n) · Σ (ŷᵢ − yᵢ) · xᵢ**
**∂L/∂b = (2/n) · Σ (ŷᵢ − yᵢ)**

- *n*: how many examples there are
- ŷᵢ − yᵢ: the error of example *i*
- xᵢ: the input of example *i*
:::

**Sigmoid and cross-entropy.** The slope of sigmoid is p(1 − p), where *p* is its output. It is largest at p = 0.5, where it is only **0.25**, and it is almost 0 when *p* is near 0 or 1. Now put cross-entropy behind it. If the true answer is 1, then L = −ln(p), and its slope is −1/p. The chain rule gives

dL/dz = −1/p × p(1 − p) = −(1 − p) = **p − 1**

where *z* is the raw score. The factor *p* cancels, and nothing makes the slope vanish when the network is wrong. For squared error, the chain gives 2(p − 1) × p(1 − p). With p = 0.0025 this is about −0.005, almost flat. That is what the last picture of Topic 1 showed.

## Examples

:::example 1. Simple: speed is a slope
A cyclist is 2 km from home at 10:00 and 5 km from home at 10:12. That is 3 km in 0.2 hours, a slope of 3 / 0.2 = 15 km per hour. The slope of distance over time is speed.
:::

:::example 2. In between: a derivative by the rules
Let f(x) = 2x³ − 5x + 4. Then f′(x) = 6x² − 5. At x = 1 the slope is 1, so the curve rises gently. At x = 0 the slope is −5, so the curve falls steeply.
:::

:::example 3. By hand: the gradient of a small loss
Three examples have x = (1, 2, 3) and y = (2, 4, 6). The current line has w = 1 and b = 0, so ŷ = (1, 2, 3). The errors are (−1, −2, −3), and MSE = (1 + 4 + 9) / 3 = 4.67.

∂L/∂w = (2/3) × (−1×1 − 2×2 − 3×3) = (2/3) × (−14) = **−9.33**

∂L/∂b = (2/3) × (−1 − 2 − 3) = **−4**

Both are negative, so both numbers should go **up**. The true line has w = 2 and b = 0. The gradient is right about *w*. It also pushes *b* up, although *b* is already correct, because that would help while *w* is still too small.
:::

:::example 4. Realistic: which weight first?
A model has a million weights. For one of them the partial derivative is 0.8, and for another it is 0.0001. A small change of the first weight alters the loss 8,000 times as much as an equal change of the second. The gradient says this for all the weights at once.
:::

## Real-world use

:::realworld Medicine: is it growing faster?
Imagine that a lesion measures 10 mm in January, 11 mm in April and 14 mm in July. The size alone does not tell the whole story. The slope rises from 1 mm to 3 mm in each three-month period, and that change can matter to a doctor.
:::

:::realworld Finance: sensitivity
Imagine a bank with a formula for the value of a loan. It asks: "If interest rates rise a little, how much value do we lose?" That is the partial derivative with respect to the interest rate, with everything else held still.
:::

:::realworld Business: price and advertising
Imagine that a shop models its weekly profit from two inputs, price and advertising. The gradient has two entries. If the first is large and the second is near 0, a small change of price matters, and a little more advertising does not.
:::

:::realworld Tech: training networks
Training a network uses the gradient of the loss with respect to every weight. In code, small steps are mainly used to **check** such gradients, because they are slow and lose some digits [S209].
:::

## Code

### Measuring a slope with small steps

```python
import numpy as np

def slope(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

def square(x):
    return x ** 2

for h in (1, 0.1, 0.01, 0.001):
    one_sided = (square(3 + h) - square(3)) / h
    print(h, " one-sided:", round(one_sided, 6), " two-sided:", round(slope(square, 3, h), 6))
```

Output:

```text
1  one-sided: 7.0  two-sided: 6.0
0.1  one-sided: 6.1  two-sided: 6.0
0.01  one-sided: 6.01  two-sided: 6.0
0.001  one-sided: 6.001  two-sided: 6.0
```

- The one-sided formula steps to the right only. These are the numbers from our table.
- `slope` steps to both sides and divides by the full distance, 2h. This is called a **central difference**. The curve bends the same way on both sides, so most of the mistake cancels. For x² it cancels completely.

### Choosing the step h

**The settings of `slope`**

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `f` | The function | It must be given | |
| `x` | Where to measure | It must be given | |
| `h` | The step to each side | `1e-5` | Too large: the curve bends in between. Too small: rounding spoils the answer |

A smaller step sounds better, but it is not always so. Here is the slope of sigmoid at 1, compared with the exact formula:

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

exact = sigmoid(1.0) * (1 - sigmoid(1.0))
for h in (1e-1, 1e-3, 1e-5, 1e-8, 1e-11, 1e-14):
    print(f"h = {h:.0e}   mistake = {abs(slope(sigmoid, 1.0, h) - exact):.1e}")
```

Output:

```text
h = 1e-01   mistake = 5.9e-05
h = 1e-03   mistake = 5.9e-09
h = 1e-05   mistake = 1.8e-12
h = 1e-08   mistake = 9.5e-10
h = 1e-11   mistake = 3.0e-06
h = 1e-14   mistake = 7.9e-03
```

![Two curves of the mistake against the step size on logarithmic scales. Both fall as the step shrinks, reach a lowest point, and then rise again with zigzags. The two-sided curve reaches its lowest point near a step of ten to the minus 5 and is far lower than the one-sided curve.](images/topic-2-stepsize.svg)

*What to notice: from right to left, the mistake first falls and then grows again. The smallest step is not the best one.*

A `float64` number keeps about 16 digits. With a tiny *h*, the two values are almost equal, so their difference consists mostly of rounding. For central differences, a step near **1e-5** is a good choice, as the picture shows.

### A gradient for any function

```python
def numerical_gradient(f, w, h=1e-5):
    w = np.array(w, dtype=float)
    g = np.zeros_like(w)
    for i in range(w.size):
        old = w.flat[i]
        w.flat[i] = old + h
        up = f(w)
        w.flat[i] = old - h
        down = f(w)
        w.flat[i] = old
        g.flat[i] = (up - down) / (2 * h)
    return g

def L(w):
    return w[0] ** 2 + 3 * w[1] ** 2

g = numerical_gradient(L, [2, 1])
print("gradient at (2, 1):", np.round(g, 6))
print("length:", round(np.linalg.norm(g), 3))
```

Output:

```text
gradient at (2, 1): [4. 6.]
length: 7.211
```

- `np.array(w, dtype=float)` makes a copy with decimal numbers, so the caller's array is safe.
- The loop changes **one** entry, measures, and puts the old value back. That is exactly what "partial" means.
- `w.flat[i]` counts through all the entries, so the function works for matrices too.
- `np.linalg.norm` gives the length of a vector: √(4² + 6²) = 7.211.

This needs two runs of `f` for every weight. For a million weights, that is two million runs for a single gradient. Topic 4 shows a far faster way.

### Is the gradient really the steepest way up?

```python
angles = np.deg2rad(np.arange(0, 360))
directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
start = np.array([2.0, 1.0])
rise = np.array([L(start + 0.001 * d) - L(start) for d in directions])
print("best of 360 directions:", np.round(directions[rise.argmax()], 2))
print("gradient, length 1:    ", np.round(g / np.linalg.norm(g), 2))
print("worst direction:       ", np.round(directions[rise.argmin()], 2))
```

Output:

```text
best of 360 directions: [0.56 0.83]
gradient, length 1:     [0.55 0.83]
worst direction:        [-0.56 -0.83]
```

We took the same tiny step in 360 directions. The largest rise is in the direction of the gradient, to the nearest degree. The largest fall is the opposite way.

### The gradient of MSE, by formula

```python
x = np.array([1., 2., 3.])
y = np.array([2., 4., 6.])

def mse_line(p):
    return ((p[0] * x + p[1] - y) ** 2).mean()

def mse_gradient(w, b):
    error = w * x + b - y
    return np.array([2 * (error * x).mean(), 2 * error.mean()])

print("by formula:    ", np.round(mse_gradient(1.0, 0.0), 4))
print("by small steps:", np.round(numerical_gradient(mse_line, [1.0, 0.0]), 4))
print("at the true line:", mse_gradient(2.0, 0.0))
```

Output:

```text
by formula:     [-9.3333 -4.    ]
by small steps: [-9.3333 -4.    ]
at the true line: [0. 0.]
```

Both ways give the numbers from Example 3. At the true line the gradient is zero, so no small change can improve the loss.

### Slopes from a list of measurements

Sometimes you have no formula, only measured values. `np.gradient` finds the slope at every point.

**The settings of `np.gradient`** [S211]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `f` | The measured values | It must be given | |
| spacing | The distance between points, or their positions | 1 | With a spacing of 0.5, every slope doubles |
| `edge_order` | How the two ends are worked out | `1` | `2` uses three points at the ends, which suits curves better |
| `axis` | Along which axis to measure | `None`: all axes | One axis gives one array |

```python
t = np.arange(5)
position = t ** 2
print("exact slopes:  ", 2 * t)
print("default:       ", np.gradient(position))
print("edge_order=2:  ", np.gradient(position, edge_order=2))
print("spacing 0.5:   ", np.gradient(position, 0.5))
```

Output:

```text
exact slopes:   [0 2 4 6 8]
default:        [1. 2. 4. 6. 7.]
edge_order=2:   [0. 2. 4. 6. 8.]
spacing 0.5:    [ 2.  4.  8. 12. 14.]
```

Inside, `np.gradient` uses central differences. At the ends there is a neighbour on one side only, so by default the first and last slopes are less exact: 1 and 7 instead of 0 and 8.

### Common errors and how to fix them

**Whole numbers and negative powers.**

```python
np.array([1, 2, 4]) ** -1  # error
```

Output:

```text
ValueError: Integers to negative integer powers are not allowed.
```

NumPy does not raise whole numbers to a negative power. Use decimal numbers:

```python
print(np.array([1., 2., 4.]) ** -1)
```

Output:

```text
[1.   0.5  0.25]
```

**Whole-number weights give a gradient of 0.** This mistake is silent:

```python
w = np.array([2, 1])
w[0] = w[0] + 0.001
print(w, "the small step was cut off")
```

Output:

```text
[2 1] the small step was cut off
```

An array of whole numbers cannot hold 2.001, so it stays 2. That is why `numerical_gradient` begins with `dtype=float`.

**Too few points.**

```python
np.gradient(np.array([5.0]))  # error
```

Output:

```text
ValueError: Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.
```

One point has no slope. You need at least 2 points, or 3 with `edge_order=2`.

### Practice examples

**Practice 1.** Check the rule for x³ at x = 2. The rule says 3 × 2² = 12.

```python
print(round(slope(lambda x: x ** 3, 2.0), 6))
```

Output:

```text
12.0
```

**Practice 2.** Where is f(x) = x² − 6x + 10 at its lowest? The slope 2x − 6 is 0 at x = 3.

```python
f = lambda x: x ** 2 - 6 * x + 10
for x0 in (2.0, 3.0, 4.0):
    print(x0, "value", f(x0), "slope", round(slope(f, x0), 4))
```

Output:

```text
2.0 value 2.0 slope -2.0
3.0 value 1.0 slope -0.0
4.0 value 2.0 slope 2.0
```

**Practice 3.** Use the chain rule on y = sigmoid(3x) at x = 0.5, and check it.

```python
p = sigmoid(3 * 0.5)
print("chain rule: ", round(p * (1 - p) * 3, 6))
print("small steps:", round(slope(lambda x: sigmoid(3 * x), 0.5), 6))
```

Output:

```text
chain rule:  0.447439
small steps: 0.447439
```

**Practice 4.** Compare the slopes of the two losses when a sigmoid is badly wrong. The true answer is 1.

```python
for z in (-6.0, 0.0, 6.0):
    p = sigmoid(z)
    print(f"score {z:4}  p = {p:.4f}  cross-entropy slope {p - 1:.4f}  squared error slope {2 * (p - 1) * p * (1 - p):.4f}")
```

Output:

```text
score -6.0  p = 0.0025  cross-entropy slope -0.9975  squared error slope -0.0049
score  0.0  p = 0.5000  cross-entropy slope -0.5000  squared error slope -0.2500
score  6.0  p = 0.9975  cross-entropy slope -0.0025  squared error slope -0.0000
```

**Practice 5.** Topic 1 used the line 8 × BMI − 60 for the diabetes data. Which way should the two numbers move?

```python
from sklearn.datasets import load_diabetes
data = load_diabetes(scaled=False)
x, y = data.data[:, 2], data.target
print("gradient for (w, b):", np.round(mse_gradient(8.0, -60.0), 1))
```

Output:

```text
gradient for (w, b): [-146.4   -2.3]
```

Both entries are negative, so a small step **up** in either number lowers the loss. The entry for *w* is much larger because each error is multiplied by a BMI of about 26. Such uneven slopes make learning harder, as Topic 3 will show.

## Common mistakes

:::warning Mixing up value and slope
A high loss can have a slope of 0, and a low loss can have a steep slope. The value says where you are. The slope says how it changes.
:::

:::warning Going with the gradient
The gradient points **uphill**. To lower a loss, step the opposite way.
:::

:::warning Adding the slopes of a chain
Steps that follow one another are multiplied. You add only when there are several paths.
:::

:::warning Taking the slope at the wrong place
In a chain, each slope must be worked out at the value that actually arrives there.
:::

:::warning Believing that the slope holds for a long way
A slope describes a small neighbourhood. After a large step it may be quite different.
:::

## Key points

:::key Derivative
How fast the result changes for a tiny change of the input. It is the slope of the tangent.
:::

:::key Partial derivative
The same, for one variable, while all the others stand still.
:::

:::key Gradient
All the partial derivatives in one vector, with the shape of the weights. It points uphill, and its length says how steep it is.
:::

:::key Chain rule
Multiply along a path. Add over different paths.
:::

:::key Checking
Central differences with a step of about 1e-5 are a good test for a formula, but they are far too slow for training.
:::

## Exam practice

**Short questions**

1. *Define the derivative of a function at a point, and say what it means on a graph.* (3 marks)

   **Model answer:** It is the number that (f(x + h) − f(x)) / h approaches as h shrinks to 0. On a graph, it is the slope of the tangent, the line that just touches the curve at this point.

2. *Find the derivative of f(x) = 4x³ − 2x + 9, and its value at x = 1.* (3 marks)

   **Model answer:** f′(x) = 12x² − 2. The constant 9 has the slope 0. At x = 1 the slope is 10.

3. *L(a, b) = a²b + 5b. Find both partial derivatives at (3, 2).* (4 marks)

   **Model answer:** ∂L/∂a = 2ab = 12, because b is held fixed. ∂L/∂b = a² + 5 = 14, because a is held fixed. So the gradient is (12, 14).

4. *Why is the smallest possible step not the best for a numerical slope?* (2 marks)

   **Model answer:** The two function values become almost equal, and a computer keeps only about 16 digits. Their difference then consists mostly of rounding mistakes, and dividing by the tiny step makes these larger.

**Long questions**

5. *A neuron has ŷ = wx + b with w = 2, b = 1, x = 3. The true value is y = 5, and the loss is (ŷ − y)². Use the chain rule to find both partial derivatives. Say how w and b should change.* (8 marks)

   **Model answer:** The forward pass gives ŷ = 2 × 3 + 1 = 7. The error is 2 and the loss is 4. The slope from ŷ to the loss is 2(ŷ − y) = 4. The slope from w to ŷ is x = 3, and from b to ŷ it is 1. The chain rule multiplies them: ∂L/∂w = 4 × 3 = 12 and ∂L/∂b = 4 × 1 = 4. Both are positive, so raising w or b raises the loss. Both should go down a little. The loss is more sensitive to w, because w is multiplied by the input 3.

6. *Explain what the direction and the length of a gradient mean. Use L = w₁² + 3w₂² at (1, 1), and estimate the loss after the step (−0.01, −0.03).* (8 marks)

   **Model answer:** The gradient is (2w₁, 6w₂) = (2, 6). Its direction is the one in which L rises fastest, and the opposite direction is the one in which L falls fastest. Its length, √(4 + 36) = 6.32, says how steep the rise is in that direction. The current loss is 4. For a small step, the change is about the dot product of the gradient and the step: 2 × (−0.01) + 6 × (−0.03) = −0.2. So the new loss is about 3.8. The exact value is 0.99² + 3 × 0.97² = 3.803, so the estimate is good.

## Sources

- [S209] *Dive into Deep Learning*, section 1.4, "Calculus"
- [S210] Goodfellow, Bengio and Courville, *Deep Learning*, 2016, chapter 4
- [S211] NumPy manual, `numpy.gradient`
- The diabetes dataset in Practice 5 is [S208], as shipped with scikit-learn

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
