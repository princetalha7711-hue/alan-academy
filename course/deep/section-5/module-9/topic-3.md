# Topic 3: Serving and watching a model

## What you will learn

By the end of this topic you can:

- export a model to a file that runs without your training code, and test the copy
- build a small service that checks its input and reports its version
- predict waiting times from the load, and use batches without breaking a time limit
- calculate the cost of an answer
- detect that the incoming data have changed, set an alarm limit, and decide whether the change does harm

**What you need first:** Topics 1 and 2, saving and loading (Module 3, Topic 3), precision and recall (Module 3, Topic 6), and the stored keys and values of attention (Module 7, Topic 1).

## The idea in plain words

A trained model is a file. To be useful, it must answer requests from people or programs, day and night, quickly enough and at an acceptable price. This is called **serving**. And it must be watched, because the world changes while the file stays the same.

A normal program that breaks usually shows an error. A model does not. It receives a picture that is upside down and still answers "it is a 7, 98% sure". This is the main danger of models in use: they fail **silently**.

**An everyday comparison.** Think of a bakery. Baking one perfect loaf is training. Serving means opening every morning, keeping the queue short, and setting a price that covers the oven. Watching means tasting the bread, because one day the mill delivers another flour.

**Where the comparison stops being true.** The baker tastes the bread on the same day. The truth about a model's answers often arrives after months, for example when a loan is not paid back. Until then you must judge from indirect signs.

## Formal definition

:::definition Serving
**Serving** means making a trained model available, so that it answers new inputs on request. **Latency** is the time from a request to its answer. **Throughput** is the number of answers in a unit of time.
:::

:::definition Percentile of the latency
The **99th percentile**, written **p99**, is the time that 99% of the requests do not exceed. One request in a hundred takes longer.
:::

:::definition Data drift
**Data drift** means that the data in use follow another distribution than the training data. In **covariate shift** the inputs change: *p*(*x*) is new and *p*(*y* | *x*) stays. In **label shift** the shares of the classes change: *p*(*y*) is new and *p*(*x* | *y*) stays. In **concept drift** the relation *p*(*y* | *x*) itself changes.
:::

Covariate shift and label shift are defined here as in Rabanser and others [S925].

:::formula Little's law
**L = λ · W**

- *L*: average number of requests inside the system, waiting or being answered
- *λ*: requests that arrive in each second
- *W*: average time that a request spends inside, in seconds
:::

The law can be proved in two lines. Watch the system for a long time *H*. Add up the time that all requests spend inside. Counted by requests, the sum is about *λH* · *W*. Counted by moments, it is *L* · *H*. Both are the same sum.

:::formula KS distance
**D = maxₓ | F₁(x) − F₂(x) |**

- *F₁*(*x*), *F₂*(*x*): the share of values up to *x* in the old and in the new sample
- *D*: the largest gap between the two curves, from 0 (equal) to 1 (no overlap)
:::

## How it works

![Diagram of a loop. A request goes to a step that checks and prepares the input, then to the model version 7, then to a log of input, answer, version and time. The log feeds the watching of speed, errors, drift and quality, which also receives true labels days or months later. Watching leads to acting: roll back, repair or retrain, which brings a new version.](images/topic-3-loop.svg)

*What to notice: the model is one box of six. Most failures in use happen in the others.*

### Export and serving

Your training script needs Python, your classes and your folders. A service should need as little of this as possible. **Exporting** runs the model once with example inputs and records the operations as a fixed graph.

`torch.export` does this in PyTorch. Three facts matter [S921]:

- **Shapes are fixed** unless you say otherwise. A batch size that may vary must be declared.
- **Python disappears.** An `if` that depends on the values of a tensor cannot be recorded. `torch.where` or `torch.cond` replaces it.
- **The file is tied to versions.** The documentation warns that a saved file may not open in newer PyTorch versions. So keep the training code and the weights as well.

**The state of the tools in December 2026.** They change quickly, so check the date of every guide you read.

| Tool | State |
|---|---|
| `torch.export` | The current way to export from PyTorch [S921] |
| `torch.onnx.export` | Writes the ONNX format for other runtimes; by default it now uses `torch.export` inside [S921] |
| TorchScript (`torch.jit`) | Marked as deprecated since PyTorch 2.5 [S921] |
| TorchServe | No longer maintained, no security patches planned; archived on **7 August 2025** [S922] |

**Put the preparation inside the model.** The commonest serious error in serving is that training and service prepare the input differently: another order of colours, another scaling, another tokeniser. This is called **training-serving skew**. If scaling is part of `forward`, it is exported too and cannot be forgotten.

| Way of serving | Good for | Weak point |
|---|---|---|
| In batches, for example at night | Scores for all customers | Answers can be a day old |
| Online, one answer for each request | Payments, search, chat | Must be fast at every moment |
| On the device | Cameras, private data | Small models, slow updates |

**Bringing out a new version safely.** First, **shadow mode**: the new model receives real requests, but only the old answers are used. Then a **canary**: a small share of the users get the new model. Then everybody. At every moment it must be possible to go back within minutes, so the old version stays loaded.

How long must a canary run? To notice a difference *δ* between two error rates near *p*, each version needs about:

:::formula Requests for a comparison
**n ≈ 16 · p · (1 − p) / δ²**

- *n*: requests for each version
- *p*: the error rate, *δ*: the difference that you want to find
- 16 is 2 × (1.96 + 0.84)², rounded: a test at the 5% level that finds a real difference in 80% of cases
:::

### Speed and cost

**Averages hide the problem.** Suppose that 1% of requests are slow. A page that needs 100 such answers is slow in 1 − 0.99¹⁰⁰ = **63%** of cases. So rare delays can dominate a large system [S924]. Set limits for p99, not for the average.

**Why does waiting explode?** Let one request need *S* seconds of work on average. The **load** is *ρ* = *λS*, the share of time in which the server is busy. Take random arrivals and random work times without memory. A new request finds *L* others on average, and each still needs *S*. So *W* = *S* · (*L* + 1). With *L* = *λW* this gives:

:::formula Time in the system for one server
**W = S / (1 − ρ), with ρ = λ · S**

- *S*: average work time; *ρ*: the load, below 1
- at *ρ* = 0.5 an answer takes 2*S*, at 0.9 already 10*S*
:::

![Line graph of simulated answer times against the load of one server with 20 ms of work. The average is 40 ms at 50% load, 102 at 80% and 218 at 90%, close to the formula. The 99th percentile is 186 ms at 50%, 468 at 80% and 1,081 at 90%.](images/topic-3-queue.svg)

*What to notice: from 80% to 90% load, the time doubles. A server that is always busy is a server with a long queue.*

**Batches raise the throughput.** Much of the time for one call is a fixed cost. If a batch of *B* takes *a* + *bB*, the server answers *B*/(*a* + *bB*) requests each second. Larger batches come closer to the limit 1/*b*. With *a* = 8 ms and *b* = 0.5 ms, single requests allow 118 answers each second, batches of 32 allow 1,333.

![Line graph of the simulated 99th percentile against requests each second. One request at a time: 19 ms at 20 a second, 138 at 100, and then no longer possible. Up to 8 together: below 30 ms up to about 500 a second and 88 at 640. Up to 32 together: 43 ms at 1,100 a second.](images/topic-3-batching.svg)

*What to notice: here batches also shorten the wait. The server takes whatever is waiting and never waits for a full batch.*

**Language models are special.** Each answer needs many steps, one for each token, and answers have very different lengths. If a batch waits for its longest answer, places stand empty. Modern servers let finished answers leave and new requests join **at every step** [S923]. The second limit is memory for the stored keys and values: for a model with 13 billion parameters, up to **1.6 GB** for one request. Older systems wasted much of it: only **20.4% to 38.2%** held real data. Storing it in small blocks, like the pages of an operating system, gave **2 to 4 times** the throughput at the same latency [S923].

:::formula Cost of a million answers
**C = 1,000,000 · h / (3,600 · r · u)**

- *h*: price of the server for one hour
- *r*: answers each second at full load
- *u*: average use, between 0 and 1, because nights and weekends are quiet
:::

### Drift and alarms

Watch in four layers. The upper ones react within minutes, the lowest one tells the truth but comes late.

| Layer | Examples | Reaction time |
|---|---|---|
| Service | p99, share of errors, memory | Seconds |
| Input | Missing values, ranges, distribution | Minutes to hours |
| Output | Shares of the classes, average confidence | Minutes to hours |
| Quality | Precision, recall, complaints, by group | Days to months, needs labels |

**What to compare.** A picture has thousands of pixels, and testing each one is hopeless. A large comparison of methods found that testing the **outputs of the trained classifier** works well [S925]. They sum up what matters for the task. Compare today's outputs with those on a fixed reference sample.

![Two graphs over 30 days. The upper one shows the KS distance of the confidence: near 0.07 for ten days, then about 0.48 for ten days and about 0.44 for ten days, above the alarm limit of 0.19. The lower one shows accuracy: 97%, still 97% while the strokes are paler, and 45% when the pictures are moved by one pixel.](images/topic-3-drift.svg)

*What to notice: both changes raise the same alarm. The first is harmless, the second is a disaster. Only labels can tell them apart.*

So an alarm is a reason to look, not a reason to retrain. The usual next step is to have a small sample labelled quickly, chosen from the inputs that look most unlike the old ones [S925].

**Two statistical traps.** The first is many tests. With 64 tests a day at the 5% level, the chance of at least one false alarm is 1 − 0.95⁶⁴ = **96%**. The **Bonferroni correction** divides the level by the number of tests. The second is size. With enough data, every tiny difference becomes "significant".

![Two graphs. Left: with a limit of 0.05 for each test, the chance of a false alarm grows from 5% for one test to 99% for 100 tests. With the limit divided by the number of tests it stays near 5%. Right: for a tiny shift, 5% of the tests report drift with samples of 100, 32% with 3,000, 86% with 10,000 and 100% with 30,000.](images/topic-3-alarms.svg)

*What to notice: on the right, the shift is the same everywhere: one twentieth of a standard deviation. Only the sample grows.*

Therefore set the limit on the **size** of the change, not on the p-value. Draw many samples from the reference data itself, measure *D* each time, and take a high percentile as the limit. Then decide from experience which size matters.

**Feedback loops.** A model can change the data that it later learns from. If a bank only sees whether loans that it granted are paid back, it never learns about the refused ones. Such hidden loops, dependence on foreign data and changes in the outside world make learning systems expensive to maintain [S927]. One help is a small random share of decisions made without the model, where this is safe and fair.

**An alarm needs an owner.** For each alarm write down the limit, who is called, and what that person does first. An alarm that rings every day and leads to nothing will be ignored on the day it matters.

**Open problems.** No test can say from inputs alone whether accuracy has fallen: if *p*(*y* | *x*) changes, the inputs can look the same as before. How to watch models whose answers are free text is still unsettled. And retraining by itself, without a person who checks, can learn an error and repeat it.

## Examples

:::example 1. Simple: Little's law in a clinic
A service receives 50 requests each second, and each spends 0.2 s inside. On average 50 × 0.2 = **10** requests are inside at the same time. If the memory allows only 8, the service will fail.
:::

:::example 2. By hand: a KS distance
Old confidence values: 0.6, 0.8, 0.9, 0.95. New ones: 0.5, 0.6, 0.7, 0.9. Up to 0.7, the old sample has 1 of 4 values and the new one 3 of 4. The gap is 0.75 − 0.25 = **0.5**. No other place has a larger gap, so *D* = 0.5. With only four values each, this proves nothing yet.
:::

:::example 3. In between: the price of an answer
A server costs 2 dollars an hour and gives 50 answers each second at full load. The average use is 30%. One million answers cost 1,000,000 × 2 / (3,600 × 50 × 0.3) = **37 dollars**. If batches double *r* and shared servers raise *u* to 60%, the price falls to 9 dollars. No model was changed.
:::

:::example 4. Realistic: planning a canary
The error rate is 5%. You want to notice a rise to 6%. *n* ≈ 16 × 0.05 × 0.95 / 0.01² = **7,600** requests for each version. With 20,000 requests a day and 5% of them for the new version, this takes 7.6 days. If labels come after a month, plan for more than five weeks.
:::

## Real-world use

:::realworld Medicine: a warning system that missed two in three
A widely used model for blood poisoning was tested by independent researchers on **38,455** hospital stays. Its AUC was **0.63**, while the maker's documents spoke of 0.76 to 0.83. It missed **67%** of the patients with the condition, although it raised an alarm in **18%** of all stays [S926]. Test a bought model on your own patients, and count the alarms that your staff must answer.
:::

:::realworld Tech: tools end too
TorchServe was a well-known server for PyTorch models. Its makers have stopped the work: the notice in the repository says that no updates and no security patches are planned [S922]. A service often lives longer than its tools. Keep the model behind a simple interface of your own, so that the server can be exchanged.
:::

:::realworld Finance: the truth comes late
Imagine a model that judges loan requests. Whether a loan fails is known after a year or more. Meanwhile the bank watches the inputs, the share of refusals for each group, and early signs such as a missed first payment. When interest rates jump, the relation itself changes, and old data mislead.
:::

:::realworld Business: a quiet change upstream
Imagine that a shop's app starts to send prices in cents and not in euros. Every price is 100 times larger. The model still answers. A range check on the input finds this in the first minute, and a monthly accuracy report finds it after the damage.
:::

## Code

### A model that prepares its own input

```python
import io, json, time
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

d = load_digits()
X = torch.tensor(d.data, dtype=torch.float32); Y = torch.tensor(d.target)      # raw ink values, 0 to 16
Xa, Xt, Ya, Yt = train_test_split(X, Y, test_size=700, random_state=0, stratify=Y)

class Digits(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    def forward(self, x): return self.net(x / 16).softmax(1)

torch.manual_seed(0); model = Digits(); o = torch.optim.AdamW(model.parameters(), 3e-3)
for _ in range(400):
    j = torch.randint(0, len(Xa), (128,)); l = F.cross_entropy(model.net(Xa[j] / 16), Ya[j])
    o.zero_grad(); l.backward(); o.step()
model.eval().requires_grad_(False)
acc = lambda f, x: (f(x).argmax(1) == Yt).float().mean().item()
print(f"accuracy {acc(model, Xt):.3f}, average confidence {model(Xt).max(1).values.mean():.3f}")
swapped = Xt.reshape(-1, 8, 8).transpose(1, 2).flatten(1)
p = model(swapped)
print(f"rows and columns swapped by the caller: accuracy {acc(model, swapped):.3f}, average confidence {p.max(1).values.mean():.3f}")
print("answers 0 to 9:", torch.bincount(p.argmax(1), minlength=10).tolist())
sides = [0, 1, 6, 7]                                     # the columns near the left and right edge, in rows 3 to 5
ink = lambda x: round(x.reshape(-1, 8, 8)[:, 3:6, sides].mean().item(), 1)
print("ink there, training digits 0 to 9:", [ink(Xa[Ya == k]) for k in range(10)], "| swapped:", ink(swapped))
four = lambda x: round(model.net(x / 16)[:, 4].mean().item(), 1)
print("score of the 4: for real 4s", four(Xt[Yt == 4]), "| swapped", four(swapped))
erased = swapped.reshape(-1, 8, 8).clone(); erased[:, 3:6, sides] = 0; p = model(erased.flatten(1))
print(f"swapped, this ink erased: called a 4 {(p.argmax(1) == 4).float().mean():.0%}, average confidence {p.max(1).values.mean():.2f}")
```

Output:

```text
accuracy 0.976, average confidence 0.960
rows and columns swapped by the caller: accuracy 0.101, average confidence 0.998
answers 0 to 9: [0, 0, 0, 0, 700, 0, 0, 0, 0, 0]
ink there, training digits 0 to 9: [2.8, 0.4, 0.2, 0.8, 2.7, 1.0, 1.7, 1.1, 0.4, 1.4] | swapped: 9.9
score of the 4: for real 4s 10.6 | swapped 13.5
swapped, this ink erased: called a 4 80%, average confidence 0.82
```

This is a typical training-serving skew. No error appears. The model calls every picture a 4, and it is even surer than before.

**Why always a 4, and why so sure?** A digit is tall and narrow. When rows and columns change places, it lies on its side, low and wide, and puts ink near the left and right edges. In training, there was little ink in those places. The 0 and the 4 had the most, and the bar of the 4 lies in the same rows. The swapped pictures have more than three times as much ink there as any digit in training. So the score of the 4 becomes even higher than for real 4s. The last line of the output tests this explanation: without this ink, the answers begin to vary and the confidence falls. But most answers are still a 4, so this ink is a large part of the reason and not all of it. The network has learned borders between the ten digits. It has not learned to say "this is no digit".

So high confidence is no sign of health. The shares of the answers would show the fault at once.

### Export, save, load, compare

```python
from torch.export import Dim, export, load, save

program = export(model, (Xt[:2],), dynamic_shapes=({0: Dim("batch", max=256)},))
file = io.BytesIO(); save(program, file); print(f"file: {len(file.getvalue()) / 1000:.0f} KB")
file.seek(0); served = load(file).module()
print("same answers:", torch.allclose(served(Xt[:200]), model(Xt[:200]), atol=1e-6))
print("operations:", [n.target.__name__ for n in program.graph.nodes if n.op == "call_function"])
```

Output:

```text
file: 231 KB
same answers: True
operations: ['div.Tensor', 'linear.default', 'relu.default', 'linear.default', 'softmax.int']
```

**The settings of `torch.export.export`** [S921]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `args` | Example inputs, as a tuple | Must be given | Their shapes and types are recorded |
| `dynamic_shapes` | Which sizes may vary, and their limits | `None`: all fixed | Without it, only the example's batch size works |
| `strict` | Which of two tracing methods is used | `False` | `True` is stricter with Python code |

The next lines show what happens without `dynamic_shapes`.

```python
fixed = export(model, (Xt[:2],)).module()
fixed(Xt[:5])  # error
```

Output:

```text
AssertionError: Guard failed: x.size()[0] == 2
```

```python
served(Xt[:5, :60])  # error
```

Output:

```text
AssertionError: Guard failed: x.size()[1] == 64
```

The exported program guards its own limits. That is better than a wrong answer, but a service should find the problem earlier and explain it.

Export to ONNX needs the extra package `onnxscript`. **Not run here:**

```text
onnx_program = torch.onnx.export(model, (Xt[:2],), dynamic_shapes=({0: Dim("batch", max=256)},))
onnx_program.save("digits.onnx")            # then load it with onnxruntime and compare the answers
```

### A small service

The standard library is enough to show the parts: a check, the model, the version and the time.

```python
import http.client, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "digits-7"
def check(data):
    x = data.get("pixels") if isinstance(data, dict) else None
    if not isinstance(x, list) or len(x) != 64: return "pixels must be a list of 64 numbers"
    if not all(type(v) in (int, float) and 0 <= v <= 16 for v in x): return "each pixel must lie between 0 and 16"

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        start = time.perf_counter()
        try:
            n = int(self.headers["Content-Length"])
            data = json.loads(self.rfile.read(n)) if n < 10_000 else None
        except (TypeError, ValueError): data = None
        problem = check(data)
        if problem: code, out = 400, {"error": problem}
        else:
            p = served(torch.tensor([data["pixels"]], dtype=torch.float32))[0]
            code, out = 200, {"digit": int(p.argmax()), "confidence": round(p.max().item(), 3)}
        out |= {"version": VERSION}; body = json.dumps(out).encode()
        times.append((time.perf_counter() - start) * 1000)
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass

times = []
server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()

def ask(data):
    c = http.client.HTTPConnection(*server.server_address); c.request("POST", "/", json.dumps(data))
    r = c.getresponse(); out = r.status, json.loads(r.read()); c.close(); return out
print(ask({"pixels": Xt[0].tolist()}), "true digit:", Yt[0].item())
print(ask({"pixels": [0] * 63}))
print(ask({"pixels": [255] * 64}))
```

Output:

```text
(200, {'digit': 4, 'confidence': 0.97, 'version': 'digits-7'}) true digit: 4
(400, {'error': 'pixels must be a list of 64 numbers', 'version': 'digits-7'})
(400, {'error': 'each pixel must lie between 0 and 16', 'version': 'digits-7'})
```

The last request comes from a caller who uses 0 to 255. The range check stops it. A real service also needs a login, encryption, a limit on requests and a time limit. Use a tested server program for that. Do not put this one on the internet.

### Percentiles

```python
times.clear()
for i in range(300): ask({"pixels": Xt[i].tolist()})
t = np.array(times)
print(f"average {t.mean():.2f} ms, p50 {np.percentile(t, 50):.2f}, p95 {np.percentile(t, 95):.2f}, p99 {np.percentile(t, 99):.2f}")
server.shutdown(); server.server_close()
```

Output:

```text
average 0.25 ms, p50 0.24, p95 0.32, p99 0.43
```

Your numbers will differ. The p99 is usually well above the median, because of other work on the machine. These times leave out the network and the wait for a free server.

### Batches against time

```python
big = nn.Sequential(nn.Linear(64, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10)).requires_grad_(False)
def median_ms(f, n=40):
    t = []
    for _ in range(n): s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return sorted(t)[n // 2] * 1000
for B in (1, 8, 64):
    x = torch.randn(B, 64); ms = median_ms(lambda: big(x))
    print(f"batch {B:3}: {ms:6.2f} ms, {1000 * B / ms:8,.0f} answers each second")
```

Output:

```text
batch   1:   0.18 ms,    5,686 answers each second
batch   8:   0.54 ms,   14,743 answers each second
batch  64:   1.18 ms,   54,124 answers each second
```

A batch of 64 takes longer than a single request, but far less than 64 times as long.

### Joining a batch at every step

Eight places on the graphics card, 200 answers with random lengths. We count the steps for two rules.

```python
g = np.random.default_rng(0); lengths = np.minimum(g.geometric(1 / 60, 200), 400)
together = sum(lengths[i:i + 8].max() for i in range(0, 200, 8))
places = np.zeros(8, int)
for n in lengths: places[places.argmin()] += n          # the next request takes the place that is free first
print("wait for the longest:", together, "steps, places in use:", f"{lengths.sum() / (8 * together):.0%}")
print("join at every step:  ", places.max(), "steps, places in use:", f"{lengths.sum() / (8 * places.max()):.0%}")
```

Output:

```text
wait for the longest: 4284 steps, places in use: 39%
join at every step:   1732 steps, places in use: 98%
```

### A drift alarm

```python
from scipy.stats import ks_2samp

conf = lambda x: model(x).max(1).values.numpy()
ref, new = Xt[:350], Xt[350:]; labels = Yt[350:]
g = np.random.default_rng(0); r = conf(ref)
limit = np.quantile([ks_2samp(g.choice(r, 200), g.choice(r, 200)).statistic for _ in range(2000)], 0.999)
print(f"alarm limit {limit:.2f}")
move = lambda x, k: x.reshape(-1, 8, 8).roll(k, 2).flatten(1)
torch.manual_seed(0)
for name, x in (("no change", new), ("paler strokes", new * 0.6), ("noise", (new + 4 * torch.randn_like(new)).clamp(0, 16)), ("moved by 1 pixel", move(new, 1))):
    D = ks_2samp(r, conf(x)).statistic; a = (model(x).argmax(1) == labels).float().mean()
    print(f"{name:17} D = {D:.2f} {'ALARM' if D > limit else 'ok   '} accuracy {a:.2f}")
```

Output:

```text
alarm limit 0.19
no change         D = 0.04 ok    accuracy 0.99
paler strokes     D = 0.47 ALARM accuracy 0.98
noise             D = 0.29 ALARM accuracy 0.88
moved by 1 pixel  D = 0.47 ALARM accuracy 0.48
```

**The settings that matter in a drift alarm**

| Setting | Here | If it is larger |
|---|---|---|
| Percentile of the limit | 99.9% | Fewer false alarms, and small changes are missed |
| Size of the window | 200 | Small changes are found, but the alarm comes later |
| Reference sample | 350 test examples | The limit becomes more stable |

```python
for n in (30, 100, 300):
    lim = np.quantile([ks_2samp(g.choice(r, n), g.choice(r, n)).statistic for _ in range(1000)], 0.999)
    hit = np.mean([ks_2samp(r, g.choice(conf(new * 0.8), n)).statistic > lim for _ in range(300)])
    print(f"window {n:3}: limit {lim:.2f}, slightly paler strokes found in {hit:.0%} of windows")
```

Output:

```text
window  30: limit 0.43, slightly paler strokes found in 0% of windows
window 100: limit 0.25, slightly paler strokes found in 33% of windows
window 300: limit 0.15, slightly paler strokes found in 100% of windows
```

### Common errors and how to fix them

```python
json.dumps({"digit": model(Xt[:1]).argmax()})  # error
```

Output:

```text
TypeError: Object of type Tensor is not JSON serializable
```

A tensor is not a JSON value. Use `int(...)` or `.item()`.

```python
class Bad(nn.Module):
    def forward(self, x): return x if x.sum() > 0 else -x
class Good(nn.Module):
    def forward(self, x): return torch.where(x.sum() > 0, x, -x)
import logging; logging.disable(logging.WARNING)
for m in (Bad(), Good()):
    try: export(m, (Xt[:2],)); print(type(m).__name__, "exported")
    except Exception as e: print(type(m).__name__, "failed:", type(e).__name__)
```

Output:

```text
Bad failed: GuardOnDataDependentSymNode
Good exported
```

The first model chooses its path from the values. `torch.where` calculates both and picks.

Other errors: a service that becomes slower every hour usually keeps results in a list or stores gradients, so switch them off with `torch.inference_mode()`. A first request that is much slower than the rest needs a warm-up call before users arrive.

### Practice examples

**Practice 1.** How many servers do you need? Each request needs 40 ms of work, 90 requests arrive each second, and the load should stay below 60%.

```python
import math
work = 90 * 0.040
print("busy servers:", work, " servers needed:", math.ceil(work / 0.6))
```

Output:

```text
busy servers: 3.6  servers needed: 6
```

**Practice 2.** Check *W* = *S*/(1 − *ρ*) and Little's law with a simulation.

```python
g = np.random.default_rng(0); S, lam, n = 0.02, 35.0, 100_000
arrive = np.cumsum(g.exponential(1 / lam, n)); work = g.exponential(S, n); free = 0.0; W = np.empty(n)
for i in range(n): free = max(free, arrive[i]) + work[i]; W[i] = free - arrive[i]
print(f"measured {W.mean() * 1000:.0f} ms, formula {1000 * S / (1 - lam * S):.0f} ms")
print(f"requests inside on average: {W.sum() / free:.2f}, Little: {lam * W.mean():.2f}")
```

Output:

```text
measured 68 ms, formula 67 ms
requests inside on average: 2.39, Little: 2.39
```

**Practice 3.** Test the rule for the length of a canary.

```python
def found(p1, p2, n, runs=4000):
    a, b = g.binomial(n, p1, runs) / n, g.binomial(n, p2, runs) / n; m = (a + b) / 2
    return np.mean(np.abs(a - b) / np.sqrt(2 * m * (1 - m) / n) > 1.96)
for n in (1000, 7600, 20000): print(f"{n:6} requests each: a rise from 5% to 6% is found in {found(0.05, 0.06, n):.0%} of cases")
```

Output:

```text
  1000 requests each: a rise from 5% to 6% is found in 16% of cases
  7600 requests each: a rise from 5% to 6% is found in 77% of cases
 20000 requests each: a rise from 5% to 6% is found in 99% of cases
```

**Practice 4.** The shares of the classes have changed, and *p*(*x* | *y*) has not. Estimate the new shares without labels. If **C** holds the share of answer *i* among examples of the true class *j*, then the observed answers are **C** · (new shares).

```python
pred_ref = model(ref).argmax(1); C = torch.stack([torch.bincount(pred_ref[Yt[:350] == k], minlength=10) / (Yt[:350] == k).sum() for k in range(10)], 1)
keep = (labels != 1) | (torch.rand(350, generator=torch.Generator().manual_seed(0)) < 0.2)      # the digit 1 becomes rare
seen = torch.bincount(model(new[keep]).argmax(1), minlength=10) / keep.sum()
print("estimated share of the digit 1:", round(torch.linalg.solve(C, seen)[1].item(), 3), " true:", round((labels[keep] == 1).float().mean().item(), 3))
```

Output:

```text
estimated share of the digit 1: 0.037  true: 0.04
```

**Practice 5.** What does an answer cost?

```python
cost = lambda h, r, u: 1e6 * h / (3600 * r * u)
for h, r, u in ((2, 50, 0.3), (2, 100, 0.3), (2, 100, 0.6), (0.4, 8, 0.3)): print(f"{h} dollars an hour, {r} a second, use {u:.0%}: {cost(h, r, u):.0f} dollars a million")
```

Output:

```text
2 dollars an hour, 50 a second, use 30%: 37 dollars a million
2 dollars an hour, 100 a second, use 30%: 19 dollars a million
2 dollars an hour, 100 a second, use 60%: 9 dollars a million
0.4 dollars an hour, 8 a second, use 30%: 46 dollars a million
```

## Common mistakes

:::warning Measuring only the average time
Users remember the slow answers. Set limits for p95 and p99, and measure from the user's side.
:::

:::warning Planning for 100% load
Near full load, waiting times explode. Plan for the busiest minute, and keep a reserve for the failure of one server.
:::

:::warning Retraining at every alarm
The change may be harmless, or it may be a broken sensor whose data would spoil the new model. First look at examples, then label some.
:::

:::warning Logging everything
Inputs can contain health or payment data. Store only what you need, for a limited time, with access control. Decide this before the first request.
:::

## Key points

:::key The copy must be tested
Compare the exported model with the original on real inputs, and keep the preparation of the input inside the model.
:::

:::key Load decides about waiting
*W* = *S*/(1 − *ρ*). At 90% load, an answer takes ten times the pure work time.
:::

:::key Batches trade a little time for much throughput
Take what is waiting, up to a limit. Language models let requests join at every step.
:::

:::key Different is not worse
Drift tests on the outputs show that something changed. Only labels show whether the quality fell.
:::

:::key Every alarm has a limit, an owner and a first step
And there is always an old version that can return within minutes.
:::

## Exam practice

**Short questions**

1. *A service gets 200 requests each second, and each stays 0.15 s inside. How many are inside on average?* (2 marks)

   **Model answer:** By Little's law *L* = 200 × 0.15 = 30.

2. *What is training-serving skew? Give one example and one protection.* (3 marks)

   **Model answer:** Input is prepared differently in training and in use. Example: training divides pixels by 255 and the service does not. Protection: put the preparation into the exported model, and compare a fixed set of raw inputs and answers after every release.

3. *The work time is 30 ms. Compare the average answer time at 50% and at 80% load, in the simple model with one server.* (3 marks)

   **Model answer:** *W* = 30/(1 − 0.5) = 60 ms and 30/(1 − 0.8) = 150 ms. The higher load costs 2.5 times the time.

4. *Name the three kinds of drift, and say what changes in each.* (3 marks)

   **Model answer:** Covariate shift: the distribution of the inputs. Label shift: the shares of the classes. Concept drift: the relation between input and answer.

**Long questions**

5. *A drift test on 50 input columns raises an alarm almost every day, and the team has stopped reading it. Explain why this happens, and design a better system.* (10 marks)

   **Model answer:** With 50 tests at the 5% level, the chance of at least one false alarm a day is 1 − 0.95⁵⁰ = 92%, if the tests are independent. Large samples add alarms for tiny changes. Better: first, few signals: the confidence, the shares of the answers, and range checks for the inputs. Second, limits on the size of a change, taken from many samples of the reference data for the real window size, with a correction for the number of signals. Third, two levels: a note for the weekly report, and a call for someone only if the change is large or lasts for several windows. Fourth, an owner and a first step for each alarm: look at 50 examples, check the last changes in the source systems, have 200 examples labelled. Fifth, quality on labelled data for each group, as soon as labels arrive. Test the system by feeding in artificial faults, such as paler pictures or swapped columns, and count what it finds. Review the limits after some weeks.

6. *A hospital wants to serve a model for X-ray pictures. 20 pictures arrive each minute at the busiest time, and one takes 1.5 s on the server. The answer must come within 10 s in 99% of cases. Plan the servers, the release and the watching.* (12 marks)

   **Model answer:** The load is 20/60 × 1.5 = 0.5 busy servers. With one server, the average time in the simple model is 1.5/(1 − 0.5) = 3 s. In that model the times are exponentially distributed, so p99 is 3 × ln 100 = 13.8 s, too long. With two servers that share one queue, the load of each is 25%, and one may fail. Check the p99 with a simulation and with a load test that uses real picture sizes. Release: export with fixed preparation, compare the answers on a fixed set of pictures, test on this hospital's own patients and for each group and machine type, then run in shadow mode for some weeks, then with one department. Keep the old way of working for the case of failure. Watching: speed and errors at once; for the input, machine type, size, brightness and direction; for the output, share of positive findings and confidence for each machine; for quality, comparison with the radiologists' reports each month, with sensitivity for each group. Alarms have limits from reference data, an owner and a first step. Patient data are stored for a short time and with access control. A person makes the final decision.

## Sources

- [S921] PyTorch 2.16, documentation of torch.export, torch.onnx and torch.jit
- [S922] pytorch/serve, notice in the repository
- [S923] Kwon and others, "Efficient Memory Management for Large Language Model Serving with PagedAttention", 2023
- [S924] Dean and Barroso, "The Tail at Scale", 2013
- [S925] Rabanser and others, "Failing Loudly", 2019
- [S926] Wong and others, "External Validation of a Widely Implemented Proprietary Sepsis Prediction Model", 2021
- [S927] Sculley and others, "Hidden Technical Debt in Machine Learning Systems", 2015

Links and notes are in `sources.md`. The graphs are made by `images/topic-3-graphs.py`.
