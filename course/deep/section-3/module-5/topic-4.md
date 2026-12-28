# Topic 4: Transfer learning

## What you will learn

By the end of this topic you can:

- explain why a network trained on one task can help with another
- split a network into a body and a head, and replace the head
- freeze the body, or fine-tune it with its own learning rate, and say when each is wiser
- recognise a transfer that fails, find the cause, and prove it with a fair baseline
- build and honestly test a classifier for a local problem with few images

**What you need first:** Topics 1 to 3 of this module, AdamW and learning rates (Module 3), and batch normalisation, augmentation and data leakage (Module 4).

## The idea in plain words

You want a network that tells four kinds of leaf disease apart. You have 40 photos. A network with random starting weights must learn from those 40 photos what an edge is, what a spot is, what a vein is, and which of them matter. That is too much to ask.

Another network has already seen a million photos of other things. It has never seen your leaves, but it knows edges, spots and textures. **Transfer learning** keeps that knowledge and teaches the network only what is new.

**An everyday comparison.** A person who plays the piano learns the organ faster than a beginner does. Reading music and moving the fingers carry over. The pedals must be learned.

**Where the comparison stops being true.** A pianist notices when an old habit does not fit and changes it. A network does not notice. If your images differ from the old ones in a way that matters, the old filters can give useless numbers, and no error message appears. You will see this happen below.

## Formal definition

:::definition Transfer learning
**Transfer learning** means using what a model learned on a **source** task and dataset to improve learning on a different **target** task or dataset [S552].
:::

:::definition Body and head
The **body** (also called the backbone) is the part of a network that turns an input into features. The **head** is the last part, which turns the features into the answer for one task.
:::

:::definition Freezing
A parameter is **frozen** when training is not allowed to change it. With the whole body frozen, the network is a fixed **feature extractor**, and training a linear head on it is called **linear probing**.
:::

:::definition Fine-tuning
**Fine-tuning** starts from the pretrained parameters and continues to train some or all of them on the target data, usually with a small learning rate. The new head starts from random values [S552].
:::

:::definition Negative transfer
**Negative transfer** is when the model that starts from the source task does worse on the target task than the same model trained from scratch. It can happen when source and target are not closely related [S578].
:::

## How it works

### Reusing a trained network

Look at a trained convolutional network layer by layer. The first filters react to edges and patches of colour, whatever the network was trained for. The last layers react to things that matter only for the source task. Yosinski and colleagues measured this change from **general** to **specific** in 2014 [S551]. They also found that features taken from a distant task can still be better than random ones, and that the benefit shrinks as the two tasks move apart [S551].

This gives a recipe with four steps [S552]:

1. Take a network trained on a large source dataset.
2. Copy everything except its head.
3. Add a new head, with one output for each target class and random weights.
4. Train on the target data.

![Two networks drawn as rows of boxes. The upper one, trained on six source classes, has four body blocks and a head with 6 outputs. Arrows show the four body blocks being copied into the lower network. Its head is new, with 4 outputs and random weights. A scale under the blocks runs from general features on the left to task-specific features on the right.](images/topic-4-idea.svg)

*What to notice: only the head is thrown away, because its outputs mean "source class 1, 2, 3", which is no use for the new task.*

### Freezing and fine-tuning

There are two basic choices for the copied body, and a middle way.

| Choice | What is trained | Good when | Main danger |
|---|---|---|---|
| Freeze the body | Only the head | Very few images, similar images, little computing time | The features may miss what you need |
| Fine-tune everything | Head and body | More images, or images that differ from the source | Overfitting; good features destroyed by a high rate |
| Fine-tune the last blocks | Head and part of the body | In between | One more setting to choose |

Fine-tuning has a trap at the start. The new head is random, so its first gradients are large and point in directions that say little about the images. Those gradients flow into the body and change good filters for no good reason. Three habits limit the damage:

- **Two learning rates.** A small one for the body and a larger one for the head. One textbook example uses a head rate **10 times** the body rate [S552].
- **Head first, then everything.** Train the head with the body frozen, then unfreeze. Kumar and colleagues compared this on 10 datasets whose test images had shifted away from the training images. Plain fine-tuning was about **2%** better than linear probing on familiar images but about **7%** worse on shifted ones. Doing the two in order beat both [S554].
- **Warm-up**, from Module 3, Topic 5.

:::formula Fine-tuning with two learning rates
**θ_b ← θ_b − η_b · ∂L/∂θ_b** and **θ_h ← θ_h − η_h · ∂L/∂θ_h**, with η_b smaller than η_h

- θ_b, θ_h: the parameters of the body and of the head
- L: the loss on the target data
- ∂L/∂θ: the gradient of the loss with respect to those parameters
- η_b, η_h: the two learning rates; η_b = 0 is the same as freezing
:::

This is the plain gradient descent form. AdamW scales each step, but the two rates play the same part.

:::warning Batch normalisation is not frozen by turning gradients off
A batch norm layer also keeps running averages of its input. They are not parameters. They change in every forward pass in training mode, even with `requires_grad` set to False. To freeze a body completely, put it in evaluation mode as well [S559].
:::

### When transfer fails

Transfer rests on one hope: that features useful for the source are useful for the target. Here are the usual reasons why it is not so.

- **The input is prepared differently.** Pretrained networks expect the same size, value range and normalisation as in their own training. This is the most common cause, and the cheapest to repair.
- **The images are of another kind.** Everyday photos and X-rays share edges, but little more. Raghu and colleagues found that on two large medical tasks, starting from ImageNet gave surprisingly little gain, and small simple networks did about as well as the large standard ones [S553].
- **The source task threw away what you need.** A network trained to name a car whatever its colour has learned to ignore colour. It is a poor start for sorting cars by colour.
- **You have enough data already.** He, Girshick and Dollár trained object detectors on COCO, a large public set of photos with marked objects, from random weights and matched the pretrained ones, given more training steps. Pretraining made the start faster. It did not make the end better [S555].

The defence is always the same: train the same network from scratch as a **baseline**, on the same images, with its own well-chosen learning rate. Without it, you cannot know that transfer helped.

## Examples

:::example 1. Simple: which parameters are trained?
ResNet-18 has **11,689,512** parameters [S560]. Its head maps 512 features to 1,000 classes: 512 × 1,000 weights + 1,000 biases = 513,000. So the body has 11,689,512 − 513,000 = **11,176,512**. For five leaf classes the new head has 512 × 5 + 5 = **2,565** parameters. With a frozen body you train 2,565 numbers, about **0.02%** of the network.
:::

:::example 2. By hand: one step with a frozen and with a fine-tuned body
Take the smallest possible network. The body multiplies the input by w, the head multiplies the result by v, and ŷ = v · w · x. The pretrained w is 2 and the new head starts at v = 0.5. The input is x = 1, the target is 3 and the loss is (ŷ − 3)².

- Forward: the feature is 2 × 1 = 2, and ŷ = 0.5 × 2 = 1. The loss is 4.
- ∂L/∂ŷ = 2 × (1 − 3) = −4. So ∂L/∂v = −4 × 2 = **−8** and ∂L/∂w = −4 × 0.5 × 1 = **−2**.
- Head, with η_h = 0.1: v = 0.5 + 0.8 = **1.3**.
- Body frozen: w stays 2, and ŷ = 1.3 × 2 = **2.6**.
- Body with η_b = 0.01: w = 2 + 0.02 = **2.02**, and ŷ = 1.3 × 2.02 = **2.626**. The feature moved by 1%.
- Body with η_b = 0.1: w = **2.2**, and ŷ = 2.86. This example fits better, but the feature moved by 10% for every other input too, because of a head that began at a random value.
:::

:::example 3. In between: choosing a plan
A vet has 60 X-rays of dog hips for two classes. Few images: begin with a frozen body. X-rays are unlike everyday photos: expect the last blocks to be of little use, and try fine-tuning them with a small rate. Then compare both with a small network trained from scratch.
:::

:::example 4. Realistic: the experiment in this lesson
We train a network on photos of the digits 0 to 5 and transfer it to 6, 7, 8 and 9 with only **10** images of each. The code below measures scratch, frozen and fine-tuned on the same 300 test images, five times each.
:::

## Real-world use

:::realworld Medicine: skin cancer
Esteva and colleagues took a network pretrained on about **1.28 million** ImageNet images and removed its head. They fine-tuned all layers on **129,450** clinical images that covered 2,032 diseases. In tests on images with a biopsy result, it performed about as well as at least 21 skin doctors [S557].
:::

:::realworld Research: poverty from space
Reliable poverty surveys are rare. Xie and colleagues first trained a network on a task with plenty of labels: predicting from a daytime satellite image how bright the place is at night. The features learned there, such as roads and buildings, were then used to predict poverty, and came close to the quality of data collected in the field [S558].
:::

:::realworld Business: a small factory
Imagine a factory that makes door handles. Scratched handles are rare, so there are 50 photos of them after a year. A frozen pretrained body with a small head can be trained in minutes on an ordinary computer, and retrained when a new handle is introduced.
:::

:::realworld Tech: one body, many heads
Imagine an app that names the plant, judges its health and checks that the photo is sharp. With a shared frozen body, the expensive part runs once for each photo, and three small heads use the same features.
:::

## Code

Pretrained weights must be downloaded, so here we do the whole process ourselves: train a source network, cut off its head, and transfer it. The images are made up from real digits [S9]: each digit is placed at a random position on a noisy 16 × 16 background, with random light. We will call them photos. The code ran with PyTorch 2.16 on a CPU.

### Photos for the source and the target

```python
import copy
import torch
from torch import nn
from sklearn.datasets import load_digits

digits = load_digits()
D = torch.tensor(digits.images, dtype=torch.float32) / 16
Y = torch.tensor(digits.target)

def photo(ids, seed, noise=0.15):
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros(len(ids), 16, 16)
    for n, i in enumerate(ids.tolist()):
        r, c = torch.randint(0, 9, (2,), generator=g).tolist()
        light = 0.5 + 0.5 * torch.rand(1, generator=g)
        out[n, r:r+8, c:c+8] = D[i] * light
    out = out + noise * torch.randn(out.shape, generator=g)
    return out.unsqueeze(1)

order = torch.randperm(len(Y), generator=torch.Generator().manual_seed(0))
source = order[Y[order] <= 5]
target = order[Y[order] >= 6]
print("source digits 0 to 5:", len(source), " target digits 6 to 9:", len(target))
print("one batch of photos:", photo(source[:32], seed=0).shape)
```

Output:

```text
source digits 0 to 5: 1083  target digits 6 to 9: 714
one batch of photos: torch.Size([32, 1, 16, 16])
```

`photo` takes the numbers of some digits and returns one new photo of each. The same `seed` gives the same photos. `unsqueeze(1)` adds the channel axis that a convolution needs.

### A network with a body and a head

```python
def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

class Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.body = nn.Sequential(
            block(1, 16), block(16, 32), nn.MaxPool2d(2),
            block(32, 64), nn.MaxPool2d(2), block(64, 64),
            nn.AdaptiveMaxPool2d(1), nn.Flatten())
        self.head = nn.Linear(64, classes)

    def forward(self, x):
        return self.head(self.body(x))

def fit(model, x, y, groups, epochs, batch=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    frozen = not any(p.requires_grad for p in model.body.parameters())
    for _ in range(epochs):
        model.train()
        if frozen:
            model.body.eval()          # keeps batch norm still as well
        for i in torch.randperm(len(x), generator=g).split(batch):
            loss = nn.functional.cross_entropy(model(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()

@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    return (model(x).argmax(1) == y).float().mean().item()

size = lambda part: sum(p.numel() for p in part.parameters())
print("body:", size(Net(6).body), " head for 6:", size(Net(6).head), " head for 4:", size(Net(4).head))
```

Output:

```text
body: 60400  head for 6: 390  head for 4: 260
```

The body ends in a vector of 64 features for each photo, whatever the task. Only the head knows how many classes there are.

### Step 1: train on the source task

```python
train_s, test_s = source[:900], source[900:]
xs = torch.cat([photo(train_s, seed=s) for s in range(4)])
ys = Y[train_s].repeat(4)

torch.manual_seed(0)
old = Net(6)
fit(old, xs, ys, [{"params": old.parameters(), "lr": 3e-3}], epochs=5, batch=64)
fit(old, xs, ys, [{"params": old.parameters(), "lr": 5e-4}], epochs=1, batch=64)
print(f"source accuracy on new digits: {accuracy(old, photo(test_s, 99), Y[test_s]):.3f}")
```

Output:

```text
source accuracy on new digits: 0.945
```

Each of the 900 digits is photographed four times, which is augmentation. The last epoch uses a lower rate.

### Steps 2 to 4: copy, replace the head, train

```python
pool, test_t = target[:-300], target[-300:]
xt, yt = photo(test_t, 98), Y[test_t] - 6

def few(k, seed):
    p = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))]
    ids = torch.cat([p[Y[p] == c][:k] for c in range(6, 10)])
    return photo(ids, 1000 + seed), Y[ids] - 6

def transfer(x, y, body_lr=1e-3, head_lr=1e-2, pretrained=True, epochs=30, seed=0):
    torch.manual_seed(seed)
    new = Net(4)                                     # new head, random weights
    if pretrained:
        new.body = copy.deepcopy(old.body)           # copied body
    if body_lr == 0:
        new.body.requires_grad_(False)               # frozen body
    groups = [{"params": new.head.parameters(), "lr": head_lr}]
    if body_lr > 0:
        groups.append({"params": new.body.parameters(), "lr": body_lr})
    fit(new, x, y, groups, epochs, seed=seed)
    return new

plans = {"scratch": dict(pretrained=False, body_lr=3e-3, head_lr=3e-3),
         "frozen body": dict(body_lr=0),
         "fine-tuned": dict(body_lr=1e-3)}
for name, plan in plans.items():
    runs = [accuracy(transfer(*few(10, s), seed=s, **plan), xt, yt) for s in range(5)]
    print(f"{name:12} mean {sum(runs)/5:.3f}  runs", [round(r, 2) for r in runs])
```

Output:

```text
scratch      mean 0.598  runs [0.6, 0.53, 0.66, 0.51, 0.69]
frozen body  mean 0.613  runs [0.63, 0.63, 0.58, 0.6, 0.63]
fine-tuned   mean 0.789  runs [0.79, 0.73, 0.8, 0.82, 0.81]
```

- `few(k, seed)` draws *k* digits of each target class and photographs each once. Each seed gives a different small training set.
- `Y[ids] - 6` renames the classes 6 to 9 as 0 to 3, because cross-entropy expects class numbers that start at 0.
- `copy.deepcopy` makes an independent copy. Without it, fine-tuning would change `old` too.
- The list `groups` gives AdamW two groups of parameters, each with its own rate [S559].

With 40 training photos, fine-tuning wins clearly: about **79%**, against about 60% from scratch. In this case the frozen body is hardly better than scratch: its features were chosen to separate 0 to 5, and they are not enough to separate 6 to 9. Also look at how far the five runs lie apart. With so few images, one run proves little.

**The settings that matter**

| Setting | Meaning | Default here | What changes |
|---|---|---|---|
| `body_lr` | Learning rate of the copied body | 1e-3 | 0 freezes; too small learns little; too large wipes out the old features |
| `head_lr` | Learning rate of the new head | 1e-2 | It starts at random, so it needs larger steps |
| `pretrained` | Copy the source body or not | True | False gives the baseline from scratch |
| `epochs` | Passes through the few images | 30 | Too many overfit, as in Module 4 |

### How many images do you have?

![Line graph of test accuracy against 5, 10, 25 and 50 images of each class. Fine-tuned is highest with few images. The frozen body beats scratch at 5 images, but rises slowly and ends lowest at about 70 percent. Scratch starts lowest and has caught up with fine-tuned, near 90 percent, at 50 images.](images/topic-4-images.svg)

*What to notice: transfer helps most on the left, where images are few. On the right, scratch has caught up, and the frozen body has almost stopped improving.*

Each point is the mean of five runs, and the pale bands show the lowest and highest run. For scratch we tried rates of 1e-3, 3e-3 and 1e-2, and twice as many epochs. None was more than about one point better at 10 images, so the baseline is fair.

### The effect of the body's learning rate

```python
for rate in (1e-4, 1e-3, 1e-2, 1e-1):
    runs = [accuracy(transfer(*few(10, s), body_lr=rate, seed=s), xt, yt) for s in range(3)]
    print(f"body rate {rate:g}: mean {sum(runs)/3:.3f}")
```

Output:

```text
body rate 0.0001: mean 0.682
body rate 0.001: mean 0.772
body rate 0.01: mean 0.796
body rate 0.1: mean 0.551
```

![Line graph of mean test accuracy against the learning rate of the body, from 0.0001 to 0.1 on a log scale. It rises from 70 percent at the smallest rate to a top of 82 percent near 0.003, then falls to 60 percent at 0.1. That is the level of training from scratch, drawn as a dashed line.](images/topic-4-rate.svg)

*What to notice: at a rate of 0.1 the advantage is gone. The pretrained weights were destroyed before they could help.*

### Freezing: check that it is real

```python
x, y = few(10, 0)
net = Net(4)
net.body = copy.deepcopy(old.body)
net.body.requires_grad_(False)
weight = net.body[0][0].weight.clone()
average = net.body[0][1].running_mean.clone()

net.train()
net(x)
print("weights unchanged:", torch.equal(weight, net.body[0][0].weight))
print("batch norm averages unchanged in training mode:", torch.equal(average, net.body[0][1].running_mean))

average = net.body[0][1].running_mean.clone()
net.body.eval()
net(x)
print("batch norm averages unchanged in evaluation mode:", torch.equal(average, net.body[0][1].running_mean))
```

Output:

```text
weights unchanged: True
batch norm averages unchanged in training mode: False
batch norm averages unchanged in evaluation mode: True
```

`net.body[0][0]` is the first convolution and `net.body[0][1]` its batch norm layer. In training mode the averages moved although every parameter was frozen. This is why `fit` calls `model.body.eval()`.

### A transfer that fails, and its repair

Suppose the target camera gives negatives: ink is dark instead of bright. A person hardly notices. The network does.

```python
def study(plan, flip_train, flip_test):
    runs = []
    for s in range(3):
        x, y = few(10, s)
        runs.append(accuracy(transfer(x * flip_train, y, seed=s, **plan), xt * flip_test, yt))
    return f"{sum(runs)/3:.3f}"

print("negatives, scratch:    ", study(plans["scratch"], -1, -1))
print("negatives, frozen body:", study(plans["frozen body"], -1, -1))
print("negatives, fine-tuned: ", study(plans["fine-tuned"], -1, -1))
print("turned back first, fine-tuned:", study(plans["fine-tuned"], 1, 1))
```

Output:

```text
negatives, scratch:     0.522
negatives, frozen body: 0.301
negatives, fine-tuned:  0.407
turned back first, fine-tuned: 0.772
```

This is **negative transfer**: on negatives, the pretrained body is worse than no pretraining. The images hold the same information as before. Turning the values back to the form the source network knew repairs everything. The last line has the same value as a body rate of 0.001 above, because it is the same data.

![Bar chart of mean accuracy for scratch, frozen and fine-tuned. On normal photos fine-tuned is best. On negatives scratch is best at 53 percent, fine-tuned falls to 40 and the frozen body to 31, close to the 25 percent of guessing among four classes.](images/topic-4-fail.svg)

*What to notice: on negatives, training from scratch moves from last place to first. Without the scratch bar you would not know that pretraining does harm.*

### The same steps with a real pretrained network

This is the code for a network pretrained on ImageNet. It was **not run here, because it needs internet** to download the weights.

```text
from torchvision.models import resnet18, ResNet18_Weights

weights = ResNet18_Weights.DEFAULT
net = resnet18(weights=weights)              # downloads the weights once
prepare = weights.transforms()               # the matching size and normalisation
net.fc = nn.Linear(net.fc.in_features, 5)    # new head for five classes
body = [p for n, p in net.named_parameters() if not n.startswith("fc.")]
opt = torch.optim.AdamW([{"params": body, "lr": 1e-4},
                         {"params": net.fc.parameters(), "lr": 1e-3}])
```

`weights.transforms()` is the part that people forget. For these weights it resizes to 256, crops to 224, and normalises each colour channel with the ImageNet averages [S560]. We can read those settings without the download:

```python
from torchvision.models import ResNet18_Weights
print(ResNet18_Weights.DEFAULT.transforms())
```

Output:

```text
ImageClassification(
    crop_size=[224]
    resize_size=[256]
    mean=[0.485, 0.456, 0.406]
    std=[0.229, 0.224, 0.225]
    interpolation=InterpolationMode.BILINEAR
)
```

Weights also have a licence, and so does the data behind them. Read both before you sell a product.

### Common errors and how to fix them

```python
broken = Net(4)
broken.load_state_dict(old.state_dict())  # error
```

Output:

```text
RuntimeError: Error(s) in loading state_dict for Net:
	size mismatch for head.weight: copying a param with shape torch.Size([6, 64]) from checkpoint, the shape in current model is torch.Size([4, 64]).
	size mismatch for head.bias: copying a param with shape torch.Size([6]) from checkpoint, the shape in current model is torch.Size([4]).
```

The old head has 6 outputs and the new one 4. Load the body only, as in `transfer`, or leave out the head's entries:

```python
state = {k: v for k, v in old.state_dict().items() if not k.startswith("head.")}
print(broken.load_state_dict(state, strict=False))
```

Output:

```text
_IncompatibleKeys(missing_keys=['head.weight', 'head.bias'], unexpected_keys=[])
```

`strict=False` allows gaps. Always print the result. The missing keys should be the head and nothing else.

```python
frozen_net = Net(4)
frozen_net.requires_grad_(False)
nn.functional.cross_entropy(frozen_net(x), y).backward()  # error
```

Output:

```text
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

Everything is frozen, the new head included. Freeze `net.body`, not `net`.

```python
nn.functional.cross_entropy(Net(4)(x), y + 6)  # error
```

Output:

```text
IndexError: Target 6 is out of bounds.
```

The labels are 6 to 9, but four outputs mean classes 0 to 3. Subtract 6.

### Practice examples

**Practice 1.** Count the trained parameters with the body frozen and with everything trained.

```python
for freeze in (True, False):
    m = Net(4)
    m.body.requires_grad_(not freeze)
    print("frozen body:", freeze, " trained:", sum(p.numel() for p in m.parameters() if p.requires_grad))
```

Output:

```text
frozen body: True  trained: 260
frozen body: False  trained: 60660
```

**Practice 2.** A frozen body gives the same features every time. Compute them once and train only a head, which is much quicker.

```python
old.eval()
with torch.no_grad():
    F, F_test = old.body(x), old.body(xt)
torch.manual_seed(0)
probe = nn.Linear(64, 4)
opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=0.01)
for _ in range(200):
    loss = nn.functional.cross_entropy(probe(F), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
print("features:", tuple(F.shape), f" accuracy: {(probe(F_test).argmax(1) == yt).float().mean():.3f}")
```

Output:

```text
features: (40, 64)  accuracy: 0.600
```

**Practice 3.** Freeze only the first two blocks.

```python
m = Net(4)
m.body = copy.deepcopy(old.body)
m.body[:2].requires_grad_(False)
print([n for n, p in m.named_parameters() if not p.requires_grad])
```

Output:

```text
['body.0.0.weight', 'body.0.1.weight', 'body.0.1.bias', 'body.1.0.weight', 'body.1.1.weight', 'body.1.1.bias']
```

**Practice 4.** Train the head first, then everything with a small rate.

```python
m = transfer(x, y, body_lr=0, epochs=15)
first = accuracy(m, xt, yt)
m.body.requires_grad_(True)
fit(m, x, y, [{"params": m.head.parameters(), "lr": 3e-3}, {"params": m.body.parameters(), "lr": 1e-3}], epochs=30)
print(f"head only: {first:.3f}  then everything: {accuracy(m, xt, yt):.3f}")
```

Output:

```text
head only: 0.653  then everything: 0.807
```

### Small project: a classifier for a local problem with few images

**Task.** Choose something near you with 2 to 5 classes that a person can tell apart in a photo: healthy and spotted leaves, three kinds of local bread, full and empty parking spaces. Take **40 to 80 photos for each class**, and build a classifier that beats two baselines: always giving the commonest class, and the same network from scratch.

**Steps**

1. Write down the classes, one clear rule for each, and what a wrong answer would cost.
2. Photograph 10 or more **different objects** for each class, with 4 to 8 photos of each. Name the files `class/object_photo.jpg`.
3. Split by object, not by photo: 60% training, 20% validation, 20% test. All photos of one object belong on one side [S574]. Put the test photos away.
4. Load the photos with `torchvision.datasets.ImageFolder` and the transforms that belong to your pretrained weights. Augment the training part only.
5. Run three models on the same split: scratch, frozen body, fine-tuned. Choose settings on the validation part.
6. Test once. Report accuracy, the confusion matrix, and the five worst mistakes with a guess at the reason.

**Photographing.** Change the background, light, distance and angle within every class. If all healthy leaves lie on a white table and all ill ones on grass, the network may learn tables and grass. Such a **shortcut** gives a high score on your own test photos and fails in real use [S575]. Use the camera that will be used later. Keep faces, number plates and house numbers out, ask before you photograph on private ground, and remove the location data stored in the files before you share them.

**Licensing.** Your own photos are the simplest choice. A photo found online is not free to use just because you can see it. With Creative Commons licences, CC BY allows any use if you name the creator. BY-SA also asks you to share changed versions under the same terms. NC forbids commercial use, and ND forbids changed versions [S556]. Keep a table with file name, creator, licence and link for every photo.

**Why split by object?** The code below imitates the project: 6 digits of each class are the "objects", and each gets 6 photos. We hold out 48 of the 144 photos, once at random and once as whole objects. Then we test on 300 digits that the model has never met. We do this for four different sets of objects.

```python
who = torch.arange(24).repeat(6)                   # which object is on the photo
by_object = who % 6 >= 4                           # 2 of the 6 objects of each class held out
scores = {"split by photo": [], "split by object": []}
truth = []
for s in range(4):
    p = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(s))]
    ids = torch.cat([p[Y[p] == c][:6] for c in range(6, 10)]).repeat(6)
    X, y = photo(ids, seed=s), Y[ids] - 6
    by_photo = by_object[torch.randperm(144, generator=torch.Generator().manual_seed(s))]
    for name, held in zip(scores, (by_photo, by_object)):
        m = transfer(X[~held], y[~held], epochs=20)
        scores[name].append(round(accuracy(m, X[held], y[held]), 2))
        truth.append(accuracy(m, xt, yt))
for name, v in scores.items():
    print(f"{name:16} validation mean {sum(v)/4:.2f}  runs {v}")
print(f"really new digits: mean {sum(truth)/8:.2f}")
```

Output:

```text
split by photo   validation mean 0.91  runs [0.88, 0.94, 0.88, 0.92]
split by object  validation mean 0.80  runs [0.56, 0.83, 0.85, 0.96]
really new digits: mean 0.80
```

The split by photo promises about **91%**, but on really new digits the models reach about **80%**. The same objects were on both sides, which is the leakage of Module 4, Topic 1. The split by object is right on average. Its single runs vary widely, because each holds out only 8 objects. So collect many objects, and do not trust one split. With few objects, use **cross-validation**: cut the objects into five groups, called folds, hold out each fold once, and average the five scores. `GroupKFold` in scikit-learn keeps each object in one fold [S574].

**Hints**

- If the frozen body is no better than guessing, check the input transforms before anything else.
- If training accuracy is 100% and validation is poor, freeze more, augment more, or find more objects.
- Repeat each model with 3 to 5 seeds and report all the results, not the best.
- Keep a class for "something else" if users may photograph anything.

## Common mistakes

:::warning Using your own normalisation
A pretrained network expects its own size, value range and averages. Use the transforms that come with the weights.
:::

:::warning One high learning rate for everything
The body forgets what it knew within a few steps. Give it a smaller rate than the head.
:::

:::warning Leaving a frozen body in training mode
`model.train()` switches batch norm and dropout on again in the frozen part. Call `model.body.eval()` after it.
:::

:::warning No baseline from scratch
"Pretraining gave 79%" says nothing alone. Compare on the same images, with a learning rate chosen for each model.
:::

:::warning Photos of one object on both sides of the split
The score then measures memory. Split by object, patient, place or day.
:::

## Key points

:::key Body and head
Copy the body, replace the head. Early features are general, and late ones belong to the source task.
:::

:::key Freeze or fine-tune
Freeze with very few and similar images. Fine-tune with a small body rate when you have more images or they differ.
:::

:::key Frozen means two things
No gradients for the parameters, and evaluation mode for batch norm.
:::

:::key Transfer can do harm
Check the preparation of the input first, and always compare with training from scratch.
:::

:::key Few images need strict testing
Split by object, repeat with several seeds, and use the test photos once.
:::

## Exam practice

**Short questions**

1. *Define fine-tuning, and say how it differs from linear probing.* (3 marks)

   **Model answer:** Fine-tuning starts from pretrained parameters and trains some or all of them further on the target data. In linear probing the body is frozen, and only a new linear head is trained.

2. *A body ends in 256 features. How many parameters does a linear head with bias have for 7 classes?* (2 marks)

   **Model answer:** 256 × 7 weights + 7 biases = 1,792 + 7 = 1,799.

3. *Why does the head usually get a larger learning rate than the body?* (2 marks)

   **Model answer:** The head starts from random values and has far to go. The body already holds useful filters, and large steps would destroy them.

4. *A student sets `requires_grad` to False for the whole body, but its outputs still change from epoch to epoch. Give the likely cause and the fix.* (3 marks)

   **Model answer:** The body contains batch norm layers in training mode. Their running averages are not parameters, so they are still updated. Put the body in evaluation mode with `body.eval()` after each call of `model.train()`.

**Long questions**

5. *A hospital has 80 ultrasound images from 20 patients in two classes, and a network pretrained on everyday photos. Plan an experiment that shows whether transfer helps.* (10 marks)

   **Model answer:** Split by patient, so that no patient is in two parts. With only 20 patients, use cross-validation over patients instead of one split. Prepare the images as the pretrained network expects: size, value range, normalisation, and one grey channel repeated three times if it needs three. Compare three models on the same folds: a small network from scratch, a frozen body with a new head, and fine-tuning with a small rate for the body and a larger one for the head. Choose the settings of each inside the training part. Freeze batch norm by using evaluation mode. Repeat with several seeds and report mean and spread. Use a measure that fits the cost of errors, such as recall for the ill class, not accuracy alone. Everyday photos and ultrasound are far apart, so gains may be small. If scratch is as good, transfer has not helped, and the simpler model is the better choice.

6. *Explain three different reasons why transfer can fail, and give a check or repair for each.* (9 marks)

   **Model answer:** First, the input may be prepared differently, for example with inverted or unnormalised values. Check by comparing the value range with that of the source, and apply the source transforms. Second, the source features may not hold what the target needs, because the images are of another kind or the source task taught the network to ignore it. Check by comparing a frozen body with scratch, and repair by fine-tuning more layers or choosing a closer source. Third, a high learning rate may destroy the body in the first steps, while the head is still random. Check by trying body rates that differ by factors of 10, and repair with a smaller body rate or by training the head first. In every case, a baseline from scratch is needed to see that there is a failure at all.

## Sources

- [S551] Yosinski, Clune, Bengio and Lipson, "How transferable are features in deep neural networks?", 2014
- [S552] *Dive into Deep Learning*, "Fine-Tuning"
- [S553] Raghu, Zhang, Kleinberg and Bengio, "Transfusion", 2019
- [S554] Kumar and colleagues, "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution", 2022
- [S555] He, Girshick and Dollár, "Rethinking ImageNet Pre-training", 2018
- [S556] Creative Commons, "About CC Licenses"
- [S557] Esteva and colleagues, skin cancer classification, 2017
- [S558] Xie and colleagues, transfer learning for poverty mapping, 2015
- [S559] PyTorch 2.16, documentation text of `torch.optim.AdamW`, `torch.nn.BatchNorm2d` and `torch.nn.Module`
- [S560] torchvision, documentation text of `ResNet18_Weights`
- [S574] scikit-learn user guide, cross-validation and grouped data
- [S575] Geirhos and colleagues, "Shortcut Learning in Deep Neural Networks", 2020
- [S578] Wang and colleagues, "Characterizing and Avoiding Negative Transfer", 2018
- [S9] Alpaydin and Kaynak, handwritten digits, 1998

Links and notes are in `sources.md`. The graphs are made by `images/topic-4-graphs.py`.
