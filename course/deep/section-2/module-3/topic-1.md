# Topic 1: PyTorch tensors and autograd

## What you will learn

By the end of this topic you can:

- install PyTorch and check that it works
- make tensors, change their number type, and move them between NumPy, the main processor and a graphics card
- let PyTorch find gradients for you, and check them by hand
- explain why gradients build up, and clear them at the right moment
- read the most common error messages and fix their cause

**What you need first:** Module 1, Topic 2 (shapes, `@` and broadcasting) and Module 2, Topics 2 to 4 (gradients, gradient descent and backpropagation).

## The idea in plain words

In Module 2 you wrote backpropagation yourself. For every new layer you had to work out the slopes on paper and turn them into code. One wrong sign, and the network learned badly without any error message.

**PyTorch** is a Python library that takes over this work. You write only the forward pass. PyTorch keeps notes of every calculation, then walks back through its notes and works out all the slopes.

**An everyday comparison.** Think of walking through a strange town while a friend writes down every turn. When you want to go back, the friend reads the notes from the last turn to the first. You did not have to plan the way back. It follows from the way there.

**Where the comparison stops being true.** The friend only repeats your turns in reverse. PyTorch does more: at each step back it multiplies by the slope of that step, which is the chain rule. It also throws the notes away after one trip back, and writes new ones on the next trip.

PyTorch tensors look very much like NumPy arrays. Two things are new: they can live on a graphics card, and they can remember how they were made.

## Formal definition

:::definition Automatic differentiation
**Automatic differentiation** is a family of methods that calculate the derivatives of a function written as a computer program, by applying the chain rule to the simple operations that the program carries out.
:::

:::definition Computational graph
A **computational graph** is a record of a calculation. It holds the values and the operations, and shows which result was used to make which other result.
:::

:::definition Autograd
**Autograd** is the part of PyTorch that records operations on tensors in a computational graph during the forward pass, and then calculates gradients by going through that graph backwards.
:::

:::definition Leaf tensor
A **leaf tensor** is a tensor that was not made by a recorded operation. Weights and biases that you create yourself are leaves.
:::

:::formula What a backward pass calculates
**∂L/∂w = ∂L/∂r · ∂r/∂w**

- *L*: the loss, one single number
- *w*: a parameter, such as a weight
- *r*: any value that was calculated from *w* and is used to calculate *L*
- ∂L/∂w: how fast *L* changes when *w* changes a little

This is the chain rule from Module 2, Topic 2. When *w* reaches *L* by several ways, the products of all the ways are added.
:::

Backpropagation is one member of this family. Automatic differentiation is the more general idea [S306]. The definitions above agree with the PyTorch notes [S304] and with *Dive into Deep Learning*, section 1.5 [S305].

## How it works

### Tensors and devices

A PyTorch tensor has a shape, like a NumPy array. It also has three properties that you should be able to name at any time.

| Property | Question it answers | Common values |
|---|---|---|
| `dtype` | Which kind of number is stored? | `torch.float32`, `torch.int64` |
| `device` | Where are the numbers stored? | `cpu`, `cuda` |
| `requires_grad` | Should autograd record what happens to it? | `False`, `True` |

**The number type.** NumPy uses `float64` for decimal numbers. PyTorch uses **`float32`** unless you say otherwise [S302]. When you mix the two, some operations stop with an error, so it pays to choose one type at the start.

**The device.** The main processor of a computer is called the **CPU**. A graphics card, or **GPU**, has its own memory, and it is good at doing many simple calculations at the same time. In PyTorch, NVIDIA cards have the name `cuda`. A tensor lives in one place. To use it in the other place, you make a copy there.

![Two large boxes. The left box is the main processor, device cpu, and holds x. An arrow named .to("cuda") goes to the right box, the graphics card, device cuda, which holds a copy of x and a matrix W. Text below: x @ W works only when both sit on the same device.](images/topic-1-devices.svg)

*What to notice: `.to("cuda")` makes a second tensor. The first one stays where it was.*

You do not need a graphics card for this course. Everything in these lessons runs on the CPU.

### Automatic gradients

Autograd works in four steps:

1. You mark the tensors whose gradients you want, with `requires_grad=True`.
2. You calculate the loss as usual. Autograd records each operation.
3. You call `backward()` on the loss. Autograd goes back through the record and applies the chain rule.
4. You read the gradients from the `.grad` attribute of each marked leaf.

Let us do one by hand. A neuron without an activation has w = 2 and b = 1. The input is x = 3 and the true answer is y = 10.

![A row of boxes from left to right: w = 2, then w times x = 6, then plus b = 7, then minus y = minus 3, then square, L = 9. Below are x = 3, b = 1 and y = 10. Orange arrows go from right to left with the slopes minus 6, minus 6, minus 6 and minus 18. A fourth slope of minus 6 goes to b.](images/topic-1-graph.svg)

*What to notice: the values travel from left to right, and the slopes travel from right to left. The slope jumps from −6 to −18 where it passes the multiplication by x = 3.*

| Step | Calculation | Result |
|---|---|---|
| Prediction | ŷ = w·x + b = 2 × 3 + 1 | 7 |
| Error | r = ŷ − y = 7 − 10 | −3 |
| Loss | L = r² | 9 |
| Slope for the error | ∂L/∂r = 2r | −6 |
| Slope for w | ∂L/∂r · ∂r/∂w = −6 × x = −6 × 3 | **−18** |
| Slope for b | ∂L/∂r · ∂r/∂b = −6 × 1 | **−6** |

Both slopes are negative, so raising w or b lowers the loss. That makes sense, because the prediction 7 is too low. In the code below, PyTorch finds the same two numbers.

**A new graph every time.** PyTorch builds the graph again on each forward pass [S304]. So your code may contain ordinary `if` and `for` lines, and the gradient belongs to the lines that really ran. This style, in which the model is ordinary Python code, was one of the main aims of PyTorch's authors [S307].

After `backward()`, the saved values in the graph are freed to save memory. A second call on the same graph fails, unless you set `retain_graph=True` [S303].

Autograd can do more than single numbers. Here it found the slope of a curve at 201 points in one call:

![Two graphs, one above the other. The top one shows y = x times sin x between minus 4 and 4, with two hills at about minus 2 and 2 and a valley at 0. The bottom one shows its slope, which is zero exactly below the two hills and the valley.](images/topic-1-slopes.svg)

*What to notice: wherever the curve is flat, at a hilltop or in a valley, the slope below it crosses zero.*

### When gradients build up

This is the surprise that catches almost every beginner. `backward()` does not replace the number in `.grad`. It **adds** the new gradient to what is already there [S303].

:::key Gradients are added, not replaced
Clear the gradients before every new backward pass. Otherwise each step uses the sum of all gradients so far.
:::

Why did the designers choose this? Because adding is sometimes what you want. If a batch is too big for the memory, you can split it into parts, call `backward()` for each part, and for a loss that is a sum the gradients add up to those of the whole batch. (For a loss that is an average, you must also divide by the number of equal parts.) Module 9 comes back to this.

What happens if you forget? The next graph shows the task "find the w that makes (w − 3)² smallest". Start and learning rate are the same in both runs.

![Line graph of w over 40 steps. The solid line, cleared before every step, rises smoothly to 3 and stays there. The dashed line, never cleared, swings between about 0 and 6 and never settles.](images/topic-1-accumulate.svg)

*What to notice: the dashed line passes the goal again and again. Old gradients keep pushing it after they are out of date.*

## Examples

:::example 1. Simple: one square
Let y = x² and x = 5. By hand, the slope is 2x = 10. In PyTorch you make `x` with `requires_grad=True`, calculate `y = x ** 2`, call `y.backward()` and read 10 from `x.grad`.
:::

:::example 2. In between: one value used twice
Let y = x² + 3x and x = 2. The value x reaches y by two ways. The first way gives 2x = 4 and the second gives 3. Autograd adds them: 4 + 3 = 7. Adding is correct here, because both ways belong to the same calculation.
:::

:::example 3. In between: forgetting to clear
Take L = w² with w = 3. The first `backward()` puts 6 into `w.grad`. You calculate L again and call `backward()` again, without clearing. Now `w.grad` holds 6 + 6 = 12, although the true slope is still 6.
:::

:::example 4. Realistic: learning the price of a taxi ride
Imagine rides that cost a fixed part plus a price for each kilometre. You know the length and price of 50 rides, and want the two hidden numbers. You guess, measure the error, call `backward()`, move both numbers a little, clear, and repeat. The code below does this and gets close to the true values.
:::

## Real-world use

:::realworld Research: trying new ideas quickly
A researcher who invents a new layer writes only its forward pass. The gradients come by themselves, so an idea can be tested the same day, and there is no hand-written backward code that could be wrong.
:::

:::realworld Tech: the same code on a laptop and on a server
Teams often write and test code on a laptop without a graphics card, then run it on a large computer. If the device is chosen in one line at the top, nothing else has to change.
:::

:::realworld Finance: how a price reacts
Banks need to know how much the value of a contract changes when an interest rate or a share price moves a little. That is a gradient. If the pricing formula is written as a program, automatic differentiation can calculate all such slopes in one backward pass.
:::

:::realworld Medicine: which measurement matters here
For a trained network, you can also ask for the slope of the output with respect to the *input*. It shows which of a patient's measurements would change the answer most if it moved a little. This is a hint about the network, not a medical cause.
:::

## Code

### Installing PyTorch

You need Python **3.11** or newer for the version used here [S301]. Open a terminal and type:

```text
pip install torch torchvision scikit-learn matplotlib
```

- `torch` is PyTorch itself. `torchvision` adds tools for pictures, which we need later.
- On Linux, this command also downloads large files for NVIDIA cards. If you have no such card, open the installation page of PyTorch, choose "CPU", and copy the command that it shows [S301].
- In an online notebook, PyTorch is often installed already. Run the test below first.

Now test it:

```python
import torch

print("version:", torch.__version__.split("+")[0])
x = torch.rand(2, 3)
print("shape:", x.shape, "type:", x.dtype, "device:", x.device)
```

Output:

```text
version: 2.16.0
shape: torch.Size([2, 3]) type: torch.float32 device: cpu
```

The library is called `torch` in Python, not `pytorch`. If you see a version and a shape, you are ready. If you see `ModuleNotFoundError`, the package went into another Python than the one you are using. Then type `python -m pip install torch` with exactly the `python` that runs your code.

### Making tensors

```python
import numpy as np

a = torch.tensor([[7, 2, 5], [1, 0, 3]])
b = torch.tensor([0.5, 1.5])
print(a.dtype, b.dtype)
print(torch.zeros(2, 2))
print(torch.arange(0, 6).reshape(2, 3))
print(a.sum(dim=0), a.float().mean().item())
```

Output:

```text
torch.int64 torch.float32
tensor([[0., 0.],
        [0., 0.]])
tensor([[0, 1, 2],
        [3, 4, 5]])
tensor([8, 2, 8]) 3.0
```

Line by line:

- `torch.tensor` copies Python numbers into a tensor. Whole numbers become `int64` and decimal numbers `float32`.
- `torch.zeros`, `torch.arange` and `reshape` work as you know them from NumPy.
- PyTorch says `dim` where NumPy says `axis`. The meaning is the same.
- `.float()` changes the type to `float32`. The average needs decimal numbers.
- `.item()` turns a tensor with one number into an ordinary Python number.

**The settings of `torch.tensor`** [S302]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `data` | A number, a list, or an array | It must be given | The nesting decides the shape |
| `dtype` | Kind of number | Taken from the data | `float32` is smaller, `float64` keeps more digits |
| `device` | Where to store it | The CPU | `"cuda"` puts it on an NVIDIA card |
| `requires_grad` | Should autograd record it? | `False` | `True` makes `.grad` available after `backward()` |

Here is the effect of `dtype` on the same number:

```python
for kind in (torch.float16, torch.float32, torch.float64):
    t = torch.tensor(1 / 3, dtype=kind)
    print(kind, t.element_size(), "bytes", f"{t.item():.12f}")
```

Output:

```text
torch.float16 2 bytes 0.333251953125
torch.float32 4 bytes 0.333333343267
torch.float64 8 bytes 0.333333333333
```

Half the memory costs about half the digits. For most networks `float32` is a good balance.

### Between NumPy and PyTorch

```python
array = np.array([1.0, 2.0, 3.0])
shared = torch.from_numpy(array)
copied = torch.tensor(array)
array[0] = 100
print("shared:", shared)
print("copied:", copied)
```

Output:

```text
shared: tensor([100.,   2.,   3.], dtype=torch.float64)
copied: tensor([1., 2., 3.], dtype=torch.float64)
```

`torch.from_numpy` does not copy. Both names point to the same memory, so a change in one is seen in the other. `torch.tensor` always makes a copy [S302]. Also note `float64` in both results: it came from NumPy. The usual cure is `.float()`.

### Choosing the device once

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.ones(2, 3).to(device)
print(x.device.type == device)
```

Output:

```text
True
```

Write this line once at the top of your program, and send every tensor to `device`. The same program then runs with and without a graphics card.

### The hand example, checked

```python
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x, y = 3.0, 10.0

loss = (w * x + b - y) ** 2
print("loss:", loss.item(), "made by:", type(loss.grad_fn).__name__)
loss.backward()
print("slope for w:", w.grad.item(), "slope for b:", b.grad.item())
```

Output:

```text
loss: 9.0 made by: PowBackward0
slope for w: -18.0 slope for b: -6.0
```

The two slopes are −18 and −6, as in the table above. `grad_fn` is the last note in the record: it says that `loss` was made by raising something to a power.

A second check compares autograd with a small nudge, as in Module 2, Topic 4:

```python
def f(w):
    return (w * 3 + 1 - 10) ** 2

h = 1e-4
print("nudge:", round((f(2 + h) - f(2 - h)) / (2 * h), 4))
```

Output:

```text
nudge: -18.0
```

### A function with a loop and an if

```python
def odd_function(x):
    while x < 100:
        x = x * 3
    if x > 150:
        return x + 5
    return x * 10

for start in (2.0, 5.0):
    x = torch.tensor(start, requires_grad=True)
    out = odd_function(x)
    out.backward()
    print("start", start, "result", out.item(), "slope", x.grad.item())
```

Output:

```text
start 2.0 result 167.0 slope 81.0
start 5.0 result 1350.0 slope 270.0
```

Follow the first one: 2, 6, 18, 54, 162. That is four times × 3, so the slope is 3⁴ = **81**, and the added 5 does not change it. From 5 it goes 5, 15, 45, 135: three times × 3 and then × 10, so the slope is 27 × 10 = **270**. Autograd followed the lines that really ran.

### Gradients of many numbers

```python
X = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
y = torch.tensor([5.0, 11.0, 17.0])
w = torch.zeros(2, requires_grad=True)

loss = ((X @ w - y) ** 2).mean()
loss.backward()
by_hand = 2 / 3 * X.T @ (X @ w - y)
print("autograd:", w.grad)
print("by hand: ", by_hand.detach())
```

Output:

```text
autograd: tensor([ -82., -104.])
by hand:  tensor([ -82., -104.])
```

The gradient has the same shape as the parameter: two weights, two slopes. The last lines use the formula from Module 2 for the mean squared error. `.detach()` gives the same numbers without their history [S303].

**The settings of `backward`** [S303]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `gradient` | A weight for each entry of the result | None: the result must be one number | Needed when the result has several numbers |
| `retain_graph` | Keep the saved values? | Freed after use | `True` allows a second pass through the same graph and uses more memory |
| `create_graph` | Record the backward pass too? | `False` | `True` allows slopes of slopes |

Here is the effect of `gradient`:

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2
y.backward(gradient=torch.tensor([1.0, 1.0, 1.0]))
print("equal weights: ", x.grad)

x.grad = None
y = x ** 2
y.backward(gradient=torch.tensor([1.0, 0.0, 10.0]))
print("other weights:", x.grad)
```

Output:

```text
equal weights:  tensor([2., 4., 6.])
other weights: tensor([ 2.,  0., 60.])
```

The plain slopes are 2, 4 and 6. With the weights 1, 0 and 10 they become 2, 0 and 60. In training you hardly need this setting, because the loss is a single number.

### Seeing gradients build up

```python
w = torch.tensor(3.0, requires_grad=True)
print("before:", w.grad)
for i in range(3):
    loss = w ** 2
    loss.backward()
    print("pass", i + 1, "->", w.grad.item())

w.grad = None
(w ** 2).backward()
print("after clearing ->", w.grad.item())
```

Output:

```text
before: None
pass 1 -> 6.0
pass 2 -> 12.0
pass 3 -> 18.0
after clearing -> 6.0
```

The true slope is 6 each time, but `.grad` shows 6, 12 and 18. Before the first `backward()` it is `None`, which means "nothing yet". Setting it back to `None` clears it. In Topic 3 an optimiser will do this for you with one call.

### Learning with autograd

Now the taxi example. The data is made up: each ride costs 3 plus 2 for each kilometre, with a little random noise.

```python
torch.manual_seed(0)
km = torch.rand(50) * 10
price = 3 + 2 * km + 0.3 * torch.randn(50)

fixed = torch.tensor(0.0, requires_grad=True)
per_km = torch.tensor(0.0, requires_grad=True)
rate = 0.02

for step in range(1001):
    loss = ((fixed + per_km * km - price) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        fixed -= rate * fixed.grad
        per_km -= rate * per_km.grad
    fixed.grad = None
    per_km.grad = None
    if step in (0, 10, 100, 1000):
        print(f"step {step:4d}  loss {loss.item():8.3f}  fixed {fixed.item():.2f}  per km {per_km.item():.2f}")
```

Output:

```text
step    0  loss  177.831  fixed 0.48  per km 2.82
step   10  loss    1.538  fixed 0.68  per km 2.39
step  100  loss    0.310  fixed 2.08  per km 2.16
step 1000  loss    0.108  fixed 2.92  per km 2.02
```

- `torch.manual_seed(0)` fixes the random numbers, so that you get the same result each time.
- `torch.no_grad()` switches the recording off. The update is not part of the model, so it should not be recorded.
- `-=` changes the tensor **in place**: the same tensor gets new numbers. `fixed = fixed - …` would make a new tensor instead. Inside `no_grad` this new tensor is not tracked, so autograd finds no gradient for it on the next round.

The result is close to 3 and 2, but not equal, because of the noise.

### Common errors and how to fix them

```python
x = torch.tensor([1.0, 2.0], requires_grad=True)
(x * 2).backward()  # error
```

Output:

```text
RuntimeError: grad can be implicitly created only for scalar outputs
```

The result has two numbers. Turn it into one first, for example with `.sum()` or `.mean()`.

```python
w = torch.tensor(1.0, requires_grad=True)
w -= 0.1  # error
```

Output:

```text
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
```

Autograd is still recording. Put the update inside `with torch.no_grad():`.

```python
x = torch.tensor([1.0, 2.0], requires_grad=True)
x.numpy()  # error
```

Output:

```text
RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
```

NumPy cannot carry the history. The message itself gives the cure: `x.detach().numpy()`.

```python
torch.ones(2, 3) @ torch.ones(3, dtype=torch.float64)  # error
```

Output:

```text
RuntimeError: addmv input tensors must have the same dtype, but got Double, Float, and Double
```

One side is `float32` and the other `float64`. Data from NumPy is the usual cause. Add `.float()`.

```python
torch.tensor([1, 2, 3], requires_grad=True)  # error
```

Output:

```text
RuntimeError: Only Tensors of floating point and complex dtype can require gradients
```

Whole numbers cannot move by a tiny amount, so they have no slope. Write `1.0, 2.0, 3.0`.

Another common one appears only with a graphics card: "Expected all tensors to be on the same device". One tensor is on the card and the other is not. Send both to `device`.

### Practice examples

**Practice 1.** Find the slope of y = x³ − 4x at x = 2. By hand: 3 × 4 − 4 = 8.

```python
x = torch.tensor(2.0, requires_grad=True)
(x ** 3 - 4 * x).backward()
print(x.grad)
```

Output:

```text
tensor(8.)
```

**Practice 2.** Show that the slope of the sigmoid is largest at 0, where it is 0.25.

```python
z = torch.tensor([-4.0, -2.0, 0.0, 2.0, 4.0], requires_grad=True)
torch.sigmoid(z).sum().backward()
print(z.grad)
```

Output:

```text
tensor([0.0177, 0.1050, 0.2500, 0.1050, 0.0177])
```

Using `.sum()` is a useful trick. Each output depends only on its own input, so the slope of the sum gives each single slope.

**Practice 3.** Split one batch into two halves and show that the gradients add up to those of the full batch.

```python
X = torch.arange(8.0).reshape(4, 2)
w = torch.ones(2, requires_grad=True)
((X @ w) ** 2).sum().backward()
full = w.grad.clone()

w.grad = None
for part in (X[:2], X[2:]):
    ((part @ w) ** 2).sum().backward()
print(full, w.grad, torch.equal(full, w.grad))
```

Output:

```text
tensor([248., 304.]) tensor([248., 304.]) True
```

**Practice 4.** Use gradient descent to find √2, by making (x² − 2)² small.

```python
x = torch.tensor(1.0, requires_grad=True)
for _ in range(100):
    ((x ** 2 - 2) ** 2).backward()
    with torch.no_grad():
        x -= 0.05 * x.grad
    x.grad = None
print(round(x.item(), 4))
```

Output:

```text
1.4142
```

**Practice 5.** Treat one factor as a fixed number with `detach`. For y = x · x² at x = 3 the slope is 27. If x² is detached, only the first x counts, and the slope is 9.

```python
for cut in (False, True):
    x = torch.tensor(3.0, requires_grad=True)
    square = (x ** 2).detach() if cut else x ** 2
    (x * square).backward()
    print("detached:", cut, "slope:", x.grad.item())
```

Output:

```text
detached: False slope: 27.0
detached: True slope: 9.0
```

## Common mistakes

:::warning Forgetting to clear the gradients
There is no error message. The steps use old gradients, and training swings about or fails. Clear before every new backward pass.
:::

:::warning Mixing number types
Data from NumPy arrives as `float64`, while weights in PyTorch are `float32`. Convert the data once, with `.float()`, right after loading it.
:::

:::warning Updating weights while autograd is recording
Put the update inside `torch.no_grad()`, and write it with `-=`. Outside `no_grad`, `w -= …` gives an error, and `w = w - …` makes a new tensor that is no longer a leaf.
:::

:::warning Keeping whole losses in a list
`losses.append(loss)` also keeps the history of each loss in memory. Write `losses.append(loss.item())`, which stores only the number.
:::

:::warning Being surprised by shared memory
After `torch.from_numpy(array)`, a change in the array changes the tensor too. Use `torch.tensor(array)` if you want a copy.
:::

## Key points

:::key A tensor is an array with extra abilities
It has a shape, a `dtype` and a `device`, and with `requires_grad=True` autograd records what happens to it.
:::

:::key You write the forward pass, autograd does the backward pass
Call `backward()` on a loss that is one number. The gradients then appear in `.grad` of the leaves.
:::

:::key The graph is made new on each forward pass
So loops and `if` lines are allowed. After `backward()` the saved values are freed.
:::

:::key Gradients add up
Clear them before each new backward pass.
:::

:::key One device, one number type
Tensors in the same calculation must share a device, and usually a `dtype`.
:::

## Exam practice

**Short questions**

1. *What is autograd, and what do you still have to write yourself?* (3 marks)

   **Model answer:** Autograd is the part of PyTorch that records the operations on tensors and calculates gradients by going back through this record with the chain rule. You still write the forward pass and the loss, and call `backward()`.

2. *A weight w = 4 is used in L = w². `backward()` is called three times on freshly calculated losses, without clearing. What is in `w.grad`, and what should be there?* (3 marks)

   **Model answer:** The true slope is 2 × 4 = 8. Because gradients are added, `w.grad` holds 8 + 8 + 8 = 24.

3. *Why do we put the update of the weights inside `torch.no_grad()`?* (2 marks)

   **Model answer:** The update is not part of the calculation of the loss, so it must not be recorded. Without `no_grad`, an in-place change of a leaf that needs gradients gives an error.

4. *Give two differences between a NumPy array and a PyTorch tensor.* (2 marks)

   **Model answer:** A tensor can be stored on a graphics card, and it can take part in automatic calculation of gradients. (Also accepted: decimal numbers are `float32` by default instead of `float64`.)

**Long questions**

5. *A neuron has w = 1, b = 2, input x = 4 and target y = 3. The loss is L = (w·x + b − y)². Work out the loss and both gradients by hand. Then do one step of gradient descent with learning rate 0.01, and show that the loss falls.* (10 marks)

   **Model answer:** The prediction is 1 × 4 + 2 = 6. The error is 6 − 3 = 3, and the loss is 9. The slope for the error is 2 × 3 = 6. The slope for w is 6 × 4 = 24, and the slope for b is 6 × 1 = 6. The new values are w = 1 − 0.01 × 24 = 0.76 and b = 2 − 0.01 × 6 = 1.94. The new prediction is 0.76 × 4 + 1.94 = 4.98, the error is 1.98, and the loss is about 3.92. It fell from 9 to 3.92.

6. *Explain what happens in the memory of the program during one forward pass and one backward pass. Say what `retain_graph` and `detach` change.* (8 marks)

   **Model answer:** In the forward pass, PyTorch calculates each result and adds the operation to a graph, if at least one input needs gradients. Values that are needed later for the slopes are saved. In the backward pass, autograd starts at the loss, goes through the graph in reverse, multiplies the slopes by the chain rule, and adds the final values to `.grad` of the leaves. Then the saved values are freed. With `retain_graph=True` they are kept, so that a second backward pass through the same graph is possible, at the cost of memory. `detach` gives a tensor with the same numbers but without history. Gradients stop there, and it is treated as a fixed number.

## Sources

- [S301] PyTorch, installation page
- [S302] PyTorch 2.16, documentation text of `torch.tensor` and related functions
- [S303] PyTorch 2.16, documentation text of `Tensor.backward`, `Tensor.grad`, `Tensor.detach` and `torch.no_grad`
- [S304] PyTorch 2.16, note "Autograd mechanics"
- [S305] *Dive into Deep Learning*, section 1.5, "Automatic Differentiation"
- [S306] Baydin and others, survey of automatic differentiation, 2018
- [S307] Paszke and others, PyTorch paper, 2019

Links and notes are in `sources.md`. The graphs are made by `images/topic-1-graphs.py`.
