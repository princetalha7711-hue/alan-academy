# Topic 3: Starting weights

## What you will learn

By the end of this topic you can:

- explain why a network must not start with equal weights, nor with weights of just any size
- recognise vanishing and exploding signals, and find the layer where they begin
- work out the Xavier and the He start by hand and choose between them
- set starting weights in PyTorch, and know what PyTorch does if you say nothing
- check in one minute whether a new network starts in good health

**What you need first:** Module 1, Topic 4 (ReLU and tanh), Module 2, Topic 4 (backpropagation), and Module 3, Topic 3 (models and the training loop).

## The idea in plain words

Gradient descent walks downhill from a starting point. Until now we let PyTorch choose this point. For small networks that is fine. For a network with many layers, a poor start can mean that it never learns at all, although the code is right and the data is good.

**An everyday comparison.** Children stand in a line and pass on a message by whispering. If each child speaks a little more quietly than the one before, the twentieth hears nothing. If each speaks a little louder, the last one shouts so loudly that no word is clear. The message arrives only if everyone speaks about as loudly as they were spoken to.

**Where the comparison stops being true.** In the line, the message travels one way. In a network it travels both ways: the signal goes forward from input to output, and the gradient comes back from the loss to the first layer. Both must keep a sensible size. Also, children can correct themselves at once. A network can correct its weights only by using the gradient, and that is the very thing that may have been lost.

## Formal definition

:::definition Weight initialisation
**Weight initialisation** is the rule that sets the values of the weights and biases before the first training step.
:::

:::definition Vanishing and exploding signals
A signal or gradient **vanishes** when it shrinks from layer to layer until it is close to 0. It **explodes** when it grows from layer to layer until training becomes unstable.
:::

:::definition Fan-in and fan-out
For a fully connected layer, the **fan-in** is the number of inputs of each neuron, and the **fan-out** is the number of neurons in the layer.
:::

We also need a word for "typical size". The **standard deviation** of numbers with average 0 tells how far from 0 they usually lie. Its square is called the **variance**. Weights with standard deviation 0.1 are mostly between −0.2 and 0.2.

:::formula Size of the weighted sum
**Var(z) = n · Var(w) · E(x²)**

- *z*: the weighted sum w₁x₁ + … + wₙxₙ of one neuron
- *n*: the number of inputs, the fan-in
- *Var(w)*: the variance of the weights
- *E(x²)*: the average of the squared inputs
:::

The formula holds for random weights with average 0 that do not depend on the inputs, and with the bias at 0 [S421]. It says something simple: more inputs or larger weights give a larger sum.

## How it works

### Vanishing and exploding signals

Each layer multiplies the typical size of the signal by some factor. One layer does little harm. But the factors of all layers are multiplied with each other:

| Factor per layer | After 5 layers | After 10 layers | After 20 layers |
|---|---|---|---|
| 0.5 | 0.03 | 0.001 | 0.000001 |
| 0.9 | 0.59 | 0.35 | 0.12 |
| 1.0 | 1 | 1 | 1 |
| 1.5 | 7.6 | 58 | 3,325 |

Only a factor close to **1** survives many layers. The gradient has the same problem on its way back, because backpropagation also multiplies once per layer (Module 2, Topic 4).

The next picture shows a real measurement: 20 hidden layers with 100 ReLU neurons each, before any training. Note the scale on the left: each mark is 100 times the one below.

![Two graphs for 20 layers on a log scale. Forward: weights with std 0.2 grow the signal to above 1,000, the He start keeps it near 1, Xavier shrinks it to about 0.001, the PyTorch default levels off near 0.04, and std 0.01 falls below 10 to the minus 11 by layer 10. Backward: the gradient of the first layer is about 0.004 with He, 0.000005 with Xavier and 0.00000000005 with the PyTorch default.](images/topic-3-signals.svg)

*What to notice: only the green line stays level in the upper graph. In the lower graph, the purple line shows a first layer that receives almost no gradient.*

The purple line in the upper graph looks harmless, since it levels off. But what is left there comes from the biases. It is the same for every input, so the information about the input is gone.

With tanh there is one more danger. If the weighted sums are too large, tanh gives nearly −1 or 1 everywhere. The curve is flat there, so its slope is almost 0 and the gradient vanishes. We say that the neurons are **saturated**.

![Nine histograms of tanh outputs in layers 1, 4 and 8. With weights that are too small, all outputs gather at 0 from layer 4 on. With Xavier they stay spread between minus 1 and 1. With weights that are too large, most outputs sit at minus 1 and 1.](images/topic-3-tanh.svg)

*What to notice: in the top row the outputs are nearly all 0, in the bottom row nearly all −1 or 1. Only the middle row keeps useful differences.*

**Why not start with all weights equal?** Then all neurons in a layer calculate the same output, get the same gradient and make the same step. They stay copies of one another for ever, and a layer with 100 neurons is worth no more than one [S421]. Starting at 0 has the same fault. The random start breaks this **symmetry**. Biases may start at 0, because the random weights already make the neurons different.

### Xavier initialisation

In 2010 Xavier Glorot and Yoshua Bengio studied why deep networks were so hard to train, and proposed a better start [S422]. It is called **Xavier** or **Glorot initialisation**. The argument has three steps [S421]:

1. Think of an activation that hardly changes small numbers, such as tanh near 0. Then the size of the signal stays the same if n_in · Var(w) = 1.
2. For the gradient on its way back, the same argument gives n_out · Var(w) = 1.
3. Both can hold only if n_in = n_out. So take the middle of the two.

:::formula Xavier initialisation
**Var(w) = 2 / (n_in + n_out)**, so **std = √(2 / (n_in + n_out))**

- *std*: the standard deviation of the starting weights, with average 0
- *n_in*: the fan-in
- *n_out*: the fan-out

If the weights are drawn evenly from −a to a, use **a = √(6 / (n_in + n_out))**, which has the same variance.
:::

### He initialisation

ReLU turns negative sums into 0. With weights around 0, that hits about half of them, and the average of the squares is halved. So with ReLU, a layer with n · Var(w) = 1 shrinks the signal by √(1/2) ≈ 0.71. Over 20 layers that is a factor of about 0.001, just what the blue line shows.

Kaiming He and colleagues made up for this in 2015 by doubling the variance [S423]. The method is called **He** or **Kaiming initialisation**.

:::formula He initialisation
**Var(w) = 2 / n_in**, so **std = √(2 / n_in)**

- *std*: the standard deviation of the starting weights, with average 0
- *n_in*: the fan-in. Using n_out instead keeps the size of the gradient level. Either choice is good enough
:::

In their test with a network of 22 layers, both methods worked, and theirs began to improve earlier. With 30 layers, only the He start trained at all [S423]. The deeper the network, the more the start matters.

**Which one to choose?**

| Activation | Start | Function in PyTorch |
|---|---|---|
| ReLU and its variants | He | `nn.init.kaiming_normal_` or `kaiming_uniform_` |
| tanh, sigmoid, none | Xavier | `nn.init.xavier_normal_` or `xavier_uniform_` |
| Biases | 0 | `nn.init.zeros_` |

:::key The one idea to remember
Choose the size of the starting weights so that signal and gradient keep about the same size from layer to layer. Many inputs need small weights.
:::

A good start is no guarantee. The calculation is valid for the first step only, since training changes the weights. Two further tools keep signals in range during training: normalisation layers (Topic 4) and skip connections (Module 5, Topic 3).

## Examples

:::example 1. By hand: how fast a signal dies
A layer has n = 100 inputs, and the weights have std 0.01. Without an activation, the factor per layer is √(100 × 0.01²) = √0.01 = **0.1**. After 10 layers the signal has 0.1¹⁰ = 0.0000000001 of its size. With std 0.1 the factor is √(100 × 0.1²) = **1**, and the signal survives.
:::

:::example 2. By hand: the Xavier start
A layer has 300 inputs and 100 neurons. Var(w) = 2 / (300 + 100) = 0.005, and std = √0.005 = **0.071**. For evenly drawn weights, a = √(6 / 400) = **0.122**, so the weights lie between −0.122 and 0.122.
:::

:::example 3. By hand: the He start
A ReLU layer has 200 inputs. Var(w) = 2 / 200 = 0.01, so std = **0.1**. With 800 inputs it is √(2 / 800) = **0.05**. Four times as many inputs need weights half as large.
:::

:::example 4. Realistic: is this start healthy?
A new network must tell 10 kinds of goods apart. Before training it knows nothing, so it should give each class about 1/10. The loss should then be −ln(1/10) = ln 10 = **2.30**. You measure 2.31: good. A colleague measures 14.8. Their network is very sure of wrong answers before it has seen anything. The weights are probably too large, or the inputs were not normalised.
:::

## Real-world use

:::realworld Tech: a network that would not learn
He and colleagues trained a network of 30 layers on a collection with a huge number of photos. With the Xavier start learning stalled completely, and more epochs did not help. With their own start it learned [S423]. Data, network and method were the same. Only the first numbers differed.
:::

:::realworld Medicine: starting from trained weights
For medical images, people often start with the weights of a network that was trained on everyday photos. A study of two large medical tasks found little gain in performance from this. Part of the help that does exist comes simply from the well-chosen scale of those weights, and not from anything the network had learned about pictures [S425]. Module 5, Topic 4 looks at such transfers.
:::

:::realworld Research: ten thousand layers
In 2018 a team trained plain picture networks with **10,000** layers, without skip connections or normalisation layers. What made it possible was a carefully designed start [S424]. Nobody needs such a network, but the experiment shows how much depends on the first numbers.
:::

## Code

### Measuring the signal in each layer

```python
import math
import torch
from torch import nn

torch.set_num_threads(1)

def deep_net(depth, width, act=nn.ReLU, init=None, n_in=100, n_out=10, seed=0):
    torch.manual_seed(seed)
    sizes = [n_in] + [width] * depth
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    net = nn.Sequential(*layers, nn.Linear(width, n_out))
    if init is not None:
        for layer in net:
            if isinstance(layer, nn.Linear):
                init(layer.weight)
                nn.init.zeros_(layer.bias)
    return net

def signals(net, x, act=nn.ReLU):
    sizes = []
    with torch.no_grad():
        for layer in net:
            x = layer(x)
            if isinstance(layer, act):
                sizes.append(x.pow(2).mean().sqrt().item())
    return sizes

starts = {
    "std 0.01": lambda w: nn.init.normal_(w, mean=0.0, std=0.01),
    "std 0.2": lambda w: nn.init.normal_(w, mean=0.0, std=0.2),
    "Xavier": nn.init.xavier_normal_,
    "He": lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"),
    "PyTorch default": None,
}
torch.manual_seed(1)
x = torch.randn(500, 100)
for name, init in starts.items():
    s = signals(deep_net(20, 100, init=init), x)
    print(f"{name:16s}" + "".join(f"  layer {k}: {s[k - 1]:.1e}" for k in (1, 5, 10, 20)))
```

Output:

```text
std 0.01          layer 1: 7.1e-02  layer 5: 1.8e-06  layer 10: 2.7e-12  layer 20: 0.0e+00
std 0.2           layer 1: 1.4e+00  layer 5: 5.6e+00  layer 10: 2.8e+01  layer 20: 1.2e+03
Xavier            layer 1: 7.1e-01  layer 5: 1.8e-01  layer 10: 2.7e-02  layer 20: 1.2e-03
He                layer 1: 1.0e+00  layer 5: 1.0e+00  layer 10: 8.7e-01  layer 20: 1.2e+00
PyTorch default   layer 1: 4.1e-01  layer 5: 4.6e-02  layer 10: 4.1e-02  layer 20: 4.4e-02
```

- `deep_net` builds a network with `depth` hidden layers and, if asked, sets the weights with the function `init` and the biases to 0.
- `signals` sends data through layer by layer. After each activation it notes the typical size, the root of the average square.
- `1.4e+00` means 1.4, and `2.7e-12` means 2.7 divided by a 1 with twelve zeros. In the last layer of the first row nothing is left: the numbers have become too small to store.

### Measuring the gradient in each layer

```python
labels = torch.randint(0, 10, (500,))
for name, init in starts.items():
    net = deep_net(20, 100, init=init)
    loss = nn.functional.cross_entropy(net(x), labels)
    loss.backward()
    first, last = (net[i].weight.grad.pow(2).mean().sqrt().item() for i in (0, 38))
    print(f"{name:16s}  loss {loss.item():8.2f}  gradient in layer 1: {first:.1e}  in layer 20: {last:.1e}")
```

Output:

```text
std 0.01          loss     2.30  gradient in layer 1: 0.0e+00  in layer 20: 0.0e+00
std 0.2           loss  1919.64  gradient in layer 1: 5.7e+00  in layer 20: 7.0e+01
Xavier            loss     2.30  gradient in layer 1: 4.5e-06  in layer 20: 4.6e-06
He                loss     2.61  gradient in layer 1: 3.7e-03  in layer 20: 2.3e-02
PyTorch default   loss     2.31  gradient in layer 1: 5.1e-11  in layer 20: 7.7e-05
```

With "std 0.2" the loss is enormous at the start. With the He start the gradient of the first layer has a useful size. With the PyTorch default it is many millions of times smaller, so the first layers would hardly move.

### The functions and their settings

```python
w = torch.empty(100, 300)   # 300 inputs, 100 neurons
torch.manual_seed(0)
nn.init.xavier_normal_(w)
print(f"Xavier normal : std {w.std().item():.4f}  formula {math.sqrt(2 / 400):.4f}")
nn.init.xavier_uniform_(w)
print(f"Xavier uniform: std {w.std().item():.4f}  largest {w.abs().max().item():.4f}  formula {math.sqrt(6 / 400):.4f}")
nn.init.kaiming_normal_(w, nonlinearity="relu")
print(f"He, fan_in    : std {w.std().item():.4f}  formula {math.sqrt(2 / 300):.4f}")
nn.init.kaiming_normal_(w, mode="fan_out", nonlinearity="relu")
print(f"He, fan_out   : std {w.std().item():.4f}  formula {math.sqrt(2 / 100):.4f}")
```

Output:

```text
Xavier normal : std 0.0708  formula 0.0707
Xavier uniform: std 0.0704  largest 0.1225  formula 0.1225
He, fan_in    : std 0.0821  formula 0.0816
He, fan_out   : std 0.1417  formula 0.1414
```

The weight matrix of `nn.Linear(300, 100)` has shape (100, 300): the neurons come first and the inputs second. The underscore at the end of the names means that the function changes the tensor in place.

**The settings** [S426]

| Setting | Belongs to | Default | What changes |
|---|---|---|---|
| `gain` | `xavier_…` | 1.0 | Multiplies the std. PyTorch recommends 5/3 for tanh, √2 for ReLU and 1 for no activation. `nn.init.calculate_gain("relu")` looks the number up |
| `mode` | `kaiming_…` | `"fan_in"` | `"fan_in"` keeps the forward signal level, `"fan_out"` the gradient |
| `nonlinearity` | `kaiming_…` | `"leaky_relu"` | Sets the gain. `"relu"` gives √2 |
| `a` | `kaiming_…` | 0 | The slope of leaky ReLU for negative inputs. With 0 it equals ReLU |
| `mean`, `std` | `normal_` | 0 and 1 | Your own choice of average and spread |

**The effect of `gain`** on tanh, 20 layers:

```python
for gain in (0.5, 1.0, 5 / 3, 4.0):
    net = deep_net(20, 100, nn.Tanh, lambda w: nn.init.xavier_normal_(w, gain=gain))
    s = signals(net, x, nn.Tanh)
    print(f"gain {gain:.2f}  layer 1: {s[0]:.2f}  layer 20: {s[19]:.6f}")
```

Output:

```text
gain 0.50  layer 1: 0.42  layer 20: 0.000001
gain 1.00  layer 1: 0.63  layer 20: 0.175632
gain 1.67  layer 1: 0.76  layer 20: 0.658396
gain 4.00  layer 1: 0.90  layer 20: 0.886831
```

With 0.5 the signal vanishes. With 1.0 it shrinks slowly, because tanh squeezes its input a little each time. With 5/3 it holds its level. With 4.0 it comes close to 1, the limit of tanh: the neurons are saturated.

### What PyTorch does if you say nothing

`nn.Linear` draws its weights evenly between −1/√n_in and 1/√n_in, and its biases from the same range [S426].

```python
layer = nn.Linear(300, 100)
print(f"largest weight {layer.weight.abs().max().item():.4f}  1/sqrt(300) = {1 / math.sqrt(300):.4f}")
print(f"std {layer.weight.std().item():.4f}  He would use {math.sqrt(2 / 300):.4f}")
```

Output:

```text
largest weight 0.0577  1/sqrt(300) = 0.0577
std 0.0333  He would use 0.0816
```

This std is 1/√(3·n_in), less than half of the He value. With ReLU, each layer multiplies the part of the signal that depends on the input by about 0.41. In a network with two or three layers, training repairs that quickly. In a deep plain network it does not, as we see next.

### Does it matter for training?

We train on 1,000 handwritten digits [S9] and measure on the other 797, with plain gradient descent.

```python
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y)
X = (X - X[:1000].mean()) / X[:1000].std()

def train(net, epochs=8, lr=0.05, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    for _ in range(epochs):
        for rows in torch.randperm(1000).split(50):
            opt.zero_grad()
            nn.functional.cross_entropy(net(X[rows]), y[rows]).backward()
            opt.step()
    with torch.no_grad():
        return (net(X[1000:]).argmax(1) == y[1000:]).float().mean().item()

for depth in (2, 10):
    for name in ("std 0.01", "PyTorch default", "Xavier", "He"):
        scores = [train(deep_net(depth, 64, init=starts[name], n_in=64, seed=s), seed=s) for s in range(3)]
        print(f"{depth:2d} hidden layers  {name:16s}", " ".join(f"{v:.1%}" for v in scores))
```

Output:

```text
 2 hidden layers  std 0.01         9.9% 9.9% 9.9%
 2 hidden layers  PyTorch default  88.8% 85.8% 88.3%
 2 hidden layers  Xavier           91.2% 91.5% 91.8%
 2 hidden layers  He               91.0% 92.1% 91.2%
10 hidden layers  std 0.01         9.9% 9.9% 9.9%
10 hidden layers  PyTorch default  9.9% 9.7% 9.9%
10 hidden layers  Xavier           56.6% 47.4% 47.1%
10 hidden layers  He               87.6% 91.3% 90.2%
```

![Validation accuracy over 12 epochs for 10 hidden ReLU layers, average of three runs. He climbs to above 80 per cent by epoch 5 and ends at 91. Xavier climbs slowly to 70. The PyTorch default stays at 10 per cent.](images/topic-3-training.svg)

*What to notice: the coloured bands show the lowest and highest of three runs. The purple line never leaves the level of guessing, the dotted line.*

- With **2** hidden layers, everything but the tiny weights works. The start is not worth much thought.
- With **10** hidden layers and the default start, the network only guesses. There is no error message.
- An optimiser such as Adam helps, because it enlarges small steps. In three extra runs with Adam and a learning rate of 0.001, the default start reached between 39% and 71%. He reached between 86% and 91%.

### Equal weights

```python
net = deep_net(1, 50, init=lambda w: nn.init.constant_(w, 0.05), n_in=64)
print(f"accuracy after training: {train(net):.1%}")
W = net[0].weight.detach()
print("largest difference between two neurons:", (W - W[0]).abs().max().item())
```

Output:

```text
accuracy after training: 13.9%
largest difference between two neurons: 0.0
```

After 160 training steps, all 50 hidden neurons still have the same weights. The network works like one with a single hidden neuron.

### Common errors and how to fix them

```python
nn.init.kaiming_normal_(torch.empty(64))  # error
```

Output:

```text
ValueError: Fan in and fan out can not be computed for tensor with fewer than 2 dimensions
```

A bias has only one axis, so it has no fan-in. Set it with `nn.init.zeros_`.

```python
layer = nn.Linear(4, 2)
layer.weight.normal_(0, 0.1)  # error
```

Output:

```text
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
```

PyTorch does not allow a weight that needs gradients to be overwritten just like that. Use `nn.init.normal_(layer.weight, 0, 0.1)`, which takes care of this.

```python
nn.init.kaiming_normal_(torch.empty(3, 4), nonlinearity="ReLU")  # error
```

Output:

```text
ValueError: Unsupported nonlinearity ReLU
```

The name must be written in small letters: `"relu"`.

### Practice examples

**Practice 1.** Write a rule for a whole model. `apply` calls a function for every layer.

```python
def he_start(layer):
    if isinstance(layer, nn.Linear):
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)

model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).apply(he_start)
print(round(model[0].weight.std().item(), 3), model[0].bias.abs().sum().item())
```

Output:

```text
0.177 0.0
```

**Practice 2.** Check the loss before training. For 10 classes it should be near ln 10.

```python
print(f"expected {math.log(10):.2f}")
for std in (0.01, 0.1, 1.0):
    net = deep_net(2, 64, init=lambda w: nn.init.normal_(w, 0, std), n_in=64)
    print(f"std {std}: {nn.functional.cross_entropy(net(X), y).item():.2f}")
```

Output:

```text
expected 2.30
std 0.01: 2.30
std 0.1: 2.28
std 1.0: 239.47
```

The first two starts pass this check, although std 0.01 trained badly above. So the check finds weights that are too large, not weights that are too small. For those, look at the signals.

**Practice 3.** Show that ReLU halves the average square.

```python
torch.manual_seed(0)
z = torch.randn(100000)
print(round(z.pow(2).mean().item(), 2), round(torch.relu(z).pow(2).mean().item(), 2))
```

Output:

```text
1.0 0.5
```

**Practice 4.** Find the factor per layer from the measured signals.

```python
for name in ("Xavier", "He"):
    s = signals(deep_net(20, 100, init=starts[name]), x)
    print(name, round((s[19] / s[0]) ** (1 / 19), 2))
```

Output:

```text
Xavier 0.71
He 1.01
```

There are 19 steps from layer 1 to layer 20, so we take the 19th root. Theory says 0.71 and 1.

## Common mistakes

:::warning Starting with equal weights
All neurons of a layer stay copies of each other. Weights must be random. Biases may be 0.
:::

:::warning One fixed size for every layer
A std of 0.01 or 0.1 may suit one width and fail for another. The right size depends on the number of inputs.
:::

:::warning Trusting the default in a deep plain network
The start that PyTorch gives to `nn.Linear` is made for general use. With many ReLU layers and no normalisation layers, set the He start yourself.
:::

:::warning Setting new weights after training
Calling the start function on a trained model wipes out what it has learned. Set the weights first, then load or train.
:::

## Key points

:::key Why the start matters
Every layer multiplies the signal and the gradient by a factor. Only factors near 1 survive many layers.
:::

:::key Xavier
Var(w) = 2 / (n_in + n_out), for tanh, sigmoid or no activation.
:::

:::key He
Var(w) = 2 / n_in, for ReLU. The factor 2 makes up for the half that ReLU sets to 0.
:::

:::key Symmetry
Random weights make neurons different. Equal weights keep them equal for ever.
:::

:::key The quick check
Before training, the loss for K classes should be near ln K, and the signal should have about the same size in each layer.
:::

## Exam practice

**Short questions**

1. *Why must the weights of a layer not all start with the same value?* (3 marks)

   **Model answer:** All neurons in the layer would calculate the same output, receive the same gradient and make the same step. They would stay equal, so the layer could do no more than a single neuron.

2. *A layer has 50 inputs and 150 neurons. Find the std of the Xavier start.* (2 marks)

   **Model answer:** Var(w) = 2 / (50 + 150) = 0.01, so the std is √0.01 = 0.1.

3. *A ReLU layer has 512 inputs. Find the std of the He start.* (2 marks)

   **Model answer:** Var(w) = 2 / 512 = 0.0039, so the std is √0.0039 = 0.0625.

4. *What loss do you expect before training for a task with 5 classes, and why?* (3 marks)

   **Model answer:** About ln 5 = 1.61. An untrained network should give each class nearly the same probability, 1/5, and the cross-entropy is then −ln(1/5) = ln 5.

**Long questions**

5. *Explain why signals vanish or explode in deep networks, and how Xavier and He initialisation prevent this at the start of training.* (10 marks)

   **Model answer:** Each layer multiplies the typical size of the signal by a factor. It depends on the number of inputs, the size of the weights and the activation. The factors of all layers are multiplied, so a factor of 0.5 gives about 0.000001 after 20 layers, and a factor of 1.5 gives about 3,325. The gradient is multiplied once per layer on its way back and has the same problem. If the gradient vanishes, the first layers hardly learn. If it explodes, the steps are far too large. Both methods draw random weights with average 0 and choose the variance so that the factor is about 1. Xavier assumes an activation that hardly changes small numbers, such as tanh near 0. The forward signal asks for a variance of 1/n_in and the gradient for 1/n_out, so the method uses 2/(n_in + n_out). ReLU sets about half of the sums to 0, which halves the average square. He initialisation doubles the variance to 2/n_in and so makes up for it. Both hold for the start only. Later, normalisation layers and skip connections help to keep the signals in range.

6. *A network with 15 ReLU layers of 256 neurons stays at 10% accuracy on a task with ten equally frequent classes. The loss stays at 2.30. The weights were drawn with a std of 0.01. Find the likely cause with a calculation, and describe how you would confirm and repair it.* (10 marks)

   **Model answer:** A loss of 2.30 = ln 10 and an accuracy of 10% mean that the network only guesses. The factor per layer with ReLU is √(n · Var(w) / 2) = √(256 × 0.0001 / 2) = √0.0128 = 0.113. After 15 layers the signal has 0.113¹⁵, about 6 × 10⁻¹⁵ of its size, so practically nothing of the input reaches the output. The gradient shrinks in a similar way, so the weights hardly move. To confirm this, I would send one batch through the network and print the typical size of the output after each activation, and after one backward pass the size of the gradient in each layer. Both should shrink by a factor of about 0.11 per layer. To repair it, I would use the He start: std = √(2 / 256) = 0.088, with the biases at 0. Then I would check that the signal keeps its size, that the starting loss is near 2.30, and that the loss falls in the first epochs. Normalisation layers would help as well.

## Sources

- [S421] *Dive into Deep Learning*, section 5.4, "Numerical Stability and Initialization"
- [S422] Glorot and Bengio, "Understanding the difficulty of training deep feedforward neural networks", 2010
- [S423] He, Zhang, Ren and Sun, "Delving Deep into Rectifiers", 2015
- [S424] Xiao and others, "How to Train 10,000-Layer Vanilla Convolutional Neural Networks", 2018
- [S425] Raghu and others, "Transfusion: Understanding Transfer Learning for Medical Imaging", 2019
- [S426] PyTorch 2.16, documentation text of `torch.nn.init` and source code of `torch.nn.Linear`
- [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
