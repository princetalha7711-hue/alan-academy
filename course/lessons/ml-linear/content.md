=== why | How much charge does a bus need?
A city runs electric buses. Each evening a planner decides how much energy to load for each trip of the next day. Too little, and a bus stops on the road. Too much, and buses wait at the chargers while others need them. Today the planner uses one number for every trip: the average.

The company has records of 240 past trips: the distance, the number of passengers, the outside temperature and the energy used, in kilowatt hours (kWh). Can a model do better than the average?

```python
import numpy as np
rng = np.random.default_rng(7)
n = 240
km = rng.uniform(5, 60, n).round(1)
people = rng.integers(5, 71, n).astype(float)
temp = rng.uniform(-8, 32, n).round(1)
kwh = (4 + 0.9 * km + 0.15 * people + 0.03 * km * np.maximum(0, 16 - temp)
       + 0.03 * km * np.maximum(0, temp - 22) + rng.normal(0, 3, n)).round(1)

train, test = slice(0, 180), slice(180, 240)      # rows 0 to 179, and 180 to 239: the model never sees the last 60 trips
average = kwh[train].mean()
w, b = np.polyfit(km[train], kwh[train], 1)
print("one number for all:  misses by", np.abs(kwh[test] - average).mean().round(1), "kWh")
print("a line on distance:  misses by", np.abs(kwh[test] - (w * km[test] + b)).mean().round(1), "kWh")
```

The average misses a new trip by 17.9 kWh. A straight line that uses only the distance misses by 7.4 kWh. By the end of this lesson the same 60 trips will be predicted to within 2.3 kWh on average.

The data is invented, so we know the true rule and can check what the model learns.

`np.polyfit` found the line for us. This lesson opens that box: you will write the few lines of code that let a model **learn**. The same idea, on a much larger scale, trains neural networks.

Data Science lesson 11 used regression to *explain* what each factor is worth. Here the goal is to *predict* cases that the model has never seen.

?check | Why were the last 60 trips kept away from the model? | They contain errors | To make the training faster | To measure how well it predicts trips it has never seen | Because a straight line can only be fitted to fewer than 200 points | 2 | A model can fit the rows it was trained on. Only new rows show how it will do tomorrow.

=== line | The model and its loss
A **linear model** makes a prediction by adding up weighted features:

!formula The linear model | `prediction = w₁ × x₁ + w₂ × x₂ + ... + b`. Here x₁, x₂ and so on are the values of the features for one case, w₁, w₂ are their weights, and b is the bias.

Take a strawberry farm. Workers pick for some hours and fill crates. A model with w = 2 and b = 1 says: start at 1 crate, then add 2 crates for each hour. For 3 hours it predicts 2 × 3 + 1 = 7 crates.

You choose the features. The computer **learns** the weights. Save these few numbers and you have saved the model.

!def Weight | A parameter of a linear model that multiplies one feature. It is the change in the prediction when that feature rises by one unit and the other features stay the same.

!def Bias (intercept) | The parameter of a linear model that is added to the weighted sum. It equals the prediction when every feature is zero. It has nothing to do with unfair bias.

?check | A model says: minutes = 3 × km + 0.5 × traffic lights + 4. What does it predict for 6 km and 10 lights? | 23 minutes | 27 minutes | 18 minutes | 22 minutes, because the bias is only added when all features are zero | 1 | 3 × 6 + 0.5 × 10 + 4 = 18 + 5 + 4 = 27. The bias is always added.

---
How good is a set of weights? Compare its predictions with the real values. The **residual** is the real value minus the prediction. We need **one number** for all rows, so we square each residual and take the mean. This is the **mean squared error**, or MSE.

Four shifts on the farm: 1, 2, 3 and 4 hours gave 3, 5, 8 and 8 crates.

```python
import numpy as np
hours = np.array([1, 2, 3, 4])
crates = np.array([3, 5, 8, 8])

def mse(w, b):
    residual = crates - (w * hours + b)
    return (residual ** 2).mean()

print("line A, w = 1,   b = 4:  ", mse(1, 4))
print("line B, w = 2,   b = 1:  ", mse(2, 1))
print("line C, w = 1.8, b = 1.5:", mse(1.8, 1.5).round(4))
```

```anim Two lines, two losses
h = np.array([1, 2, 3, 4]); c = np.array([3, 5, 8, 8]); A = h + 4; B = 2 * h + 1
F("Four shifts: the hours worked and the crates that were really filled.", T("hours, crates"), P("hours", h), P("crates", c))
F("Line A predicts 1 crate an hour, starting from 4.", T("1 * hours + 4"), P("real", c), P("line A", A, hl=np.ones(4, bool)))
F("Subtract, then square. Squaring removes the minus signs and makes a large miss count more.", T("(crates - line_a) ** 2"), P("residual", c - A), O("→"), P("squared", (c - A) ** 2, hl=np.ones(4, bool)))
F("The mean of the squares is the loss of line A.", T("squared.mean()"), P("squared", (c - A) ** 2), O("→"), P("MSE", 1.5, mark=True))
F("Line B predicts 2 crates an hour, starting from 1. Two shifts are exactly right and two miss by 1.", T("(crates - line_b) ** 2"), P("line B", B), P("squared", (c - B) ** 2, hl=np.ones(4, bool)))
F("Line B has a loss of 0.5. It is the better model of the two.", T("squared.mean()"), P("line A", 1.5), P("line B", 0.5, mark=True))
```

Why square? In a plain mean, +5 and −5 would cancel to zero. Squares also give a smooth shape, which learning will need. The price is that one very large miss can dominate the total.

!def Loss function | A function that takes the predictions of a model and the real values and returns one number that measures the error. Training a model means finding the parameters that make this number as small as possible.

!def Mean squared error (MSE) | The mean, over all rows, of the squared difference between the real value and the prediction. Its unit is the square of the outcome's unit.

!formula Mean squared error | `MSE = (1 / n) × Σ (y − prediction)²`. Here n is the number of rows, y is the real value of a row, and Σ means: add up over all rows.

?check | Three residuals are 1, −1 and 4. What is the MSE? | 6 | 4 | 1.33 | 2, because the first two residuals cancel out | 0 | The squares are 1, 1 and 16. Their sum is 18, and 18 / 3 = 6.

---
Every pair (w, b) has a loss. Draw the loss for many values of w and you get a **bowl**. The best weight lies at the bottom.

```figure The loss is a bowl, and the best weight is at the bottom
h = np.array([1, 2, 3, 4]); c = np.array([3, 5, 8, 8]); w = np.linspace(-.4, 4, 100); L = ((c[:, None] - h[:, None] * w - 1.5) ** 2).mean(0); fig, ax = plt.subplots(1, 2, figsize=(7.4, 3))
g = np.array([.5, 4.5])
for k, col, t, y in [(1, "#8A92A6", "w = 1", 5.6), (1.8, "#2F5BD3", "w = 1.8", 9.9), (3, "#B42318", "w = 3", 13.6)]:
    ax[0].plot(g, k * g + 1.5, color=col, lw=2); ax[0].text(4.6, k * 4.5 + 1.5, t, color=col, fontsize=9, va="center"); l = ((c - k * h - 1.5) ** 2).mean(); ax[1].scatter(k, l, color=col, s=45, zorder=3); ax[1].text(k + {1: .12, 1.8: 0, 3: -.12}[k], l + (3.2 if k == 1.8 else .9), t, color=col, fontsize=9, ha="right" if k == 3 else "center" if k == 1.8 else "left")
ax[0].scatter(h, c, color="#16171B", s=26, zorder=3); ax[0].set_xlim(.3, 5.9); ax[0].set_xticks([1, 2, 3, 4]); ax[0].set_xlabel("hours"); ax[0].set_ylabel("crates"); ax[0].set_title("Three lines (b = 1.5)", fontsize=9.5)
ax[1].plot(w, L, color="#16171B", lw=1.6, zorder=1); ax[1].set_xlabel("weight w"); ax[1].set_ylabel("loss (MSE)"); ax[1].set_title("Their losses lie on one bowl", fontsize=9.5); fig.tight_layout()
```

The most direct search is to try many pairs and keep the best one.

```python
import numpy as np
hours = np.array([1, 2, 3, 4])
crates = np.array([3, 5, 8, 8])
tried = []
for w in np.arange(0, 4.05, 0.1):
    for b in np.arange(0, 4.05, 0.1):
        loss = ((crates - w * hours - b) ** 2).mean()
        tried.append((loss.round(4), w.round(1), b.round(1)))
best = min(tried)
print("pairs tried:", len(tried))
print("lowest loss:", best[0], " w =", best[1], " b =", best[2])
```

It works: w = 1.8 and b = 1.5. But it needed 41 × 41 = **1,681** attempts for two weights. Ten weights would need 41¹⁰, more than ten million billion. We need a method that walks downhill from where it stands.

?check | Why is trying every combination a poor way to train a model with 50 weights? | The loss cannot be calculated for 50 weights | Computers cannot store 50 weights | It gives a different answer each time | The number of combinations grows far too fast | 3 | Each new weight multiplies the number of attempts by 41 in this example.

---
What is the best model with **no** features? It is a single number for every row. The loss decides which number:

- With squared loss, the best single number is the **mean**.
- With absolute loss (the size of the residual, not squared), it is the **median**.

Suppose five home repairs took 2, 3, 3, 4 and 18 days. The mean is 6 and the median is 3. Squared loss prefers 6, because it reduces the one huge miss. Absolute loss prefers 3, because it is close for most people.

So the loss says **which mistakes you care about**. Squared loss fits a bus that must not stop on the road.

The training mean is also the natural **baseline**. A model that cannot beat it has learned nothing useful.

!def Baseline | A simple prediction rule that uses no features, such as the mean of the training outcomes. Its error is the reference with which the error of a model is compared.

!real A hospital's average | A hospital can plan beds with the mean length of stay, because the mean reacts to the few very long stays that fill beds for weeks. To tell one patient what is usual, the median is often the better number.

?check | Waiting times are 1, 2, 2, 3 and 12 days. Which single number has the lowest squared loss? | 2 | 4 | 12 | 6.5, half way between the shortest and the longest | 1 | For squared loss the best constant is the mean: 20 / 5 = 4. The median, 2, is best for absolute loss.

!key The model and its loss | A linear model is a weighted sum plus a bias. The loss turns all its errors into one number, and the best weights are those with the lowest loss. Compare every model with the training mean.

---
drill | line

=== descent | Learning in small steps
Imagine that you stand on a hill in thick fog and want to reach the valley. You feel the slope under your feet, take a step downhill, and repeat. **Gradient descent** does this on the loss bowl.

First, the slope. Stand at w = 0 and b = 0 on the farm data. Move w a tiny bit to each side and see how the loss changes.

```python
import numpy as np
hours = np.array([1, 2, 3, 4])
crates = np.array([3, 5, 8, 8])
def mse(w, b): return ((w * hours + b - crates) ** 2).mean()

d = 0.001                                           # a tiny move
print("slope for w, by moving:", round((mse(d, 0) - mse(-d, 0)) / (2 * d), 3))
print("slope for b, by moving:", round((mse(0, d) - mse(0, -d)) / (2 * d), 3))

error = 0 * hours + 0 - crates                      # prediction minus real
print("slope for w, formula:  ", 2 * (error * hours).mean())
print("slope for b, formula:  ", 2 * error.mean())
```

Both ways agree: −34.5 and −12. A **negative** slope means that the loss falls when the weight rises. So w and b should go up.

The formulas come from calculus, but you can read them in words. Let error = prediction − real, which is the residual with its sign turned round.

- slope for w = 2 × mean of (error × feature)
- slope for b = 2 × mean of (error)

If predictions are too low, the errors and slopes are negative, so the weights rise. The feature appears in the first formula because a change in w moves a row with 4 hours four times as much as a row with 1 hour.

!def Gradient | The list of the slopes (partial derivatives) of a function, one for each parameter, at a given point. It points in the direction in which the function rises fastest.

?check | The slope of the loss for a weight is +6. What should the next step do to this weight? | Raise it | Leave it as it is | Lower it | Set it to exactly 6 | 2 | A positive slope means that a larger weight gives a larger loss. We go the other way.

---
A step is one line of arithmetic:

!formula The update rule | `new weight = old weight − rate × slope`. The slope is the slope of the loss for this weight, and the rate is the **learning rate**. The same rule is used for the bias.

The learning rate is a small positive number that you choose. It sets the length of the step. Here we use **0.05**.

```anim Two steps down the bowl
h = np.array([1., 2, 3, 4]); c = np.array([3., 5, 8, 8]); e = -c; w = .05 * 34.5; b = .05 * 12; e2 = w * h + b - c; g, k = 2 * (e2 * h).mean(), 2 * e2.mean(); w2, b2 = w - .05 * g, b - .05 * k
F("Start with w = 0 and b = 0. Every prediction is 0, so every error is minus the real value. The loss is 40.5.", T("error = w * hours + b - crates"), P("error", e, hl=np.ones(4, bool)), P("loss", 40.5))
F("Multiply each error by its hours, take the mean and double it. This is the slope for w.", T("2 * (error * hours).mean()"), P("error × hours", e * h), O("→"), P("slope w", -34.5, hl=True))
F("The slope for b is twice the mean error.", T("2 * error.mean()"), P("error", e), O("→"), P("slope b", -12.0, hl=True))
F("Step 1: subtract 0.05 × slope. Both weights go up.", T("w = 0 - 0.05 * -34.5;  b = 0 - 0.05 * -12"), P("w", round(w, 3), mark=True), P("b", round(b, 3), mark=True))
F("New errors: much smaller. The loss falls from 40.5 to 1.64 in one step.", T("error = 1.725 * hours + 0.6 - crates"), P("error", e2.round(3), hl=np.ones(4, bool)), P("loss", round((e2 ** 2).mean(), 2), mark=True))
F("Step 2: the slopes are smaller now, so the step is shorter, although the learning rate is the same.", T("w = 1.725 - 0.05 * -5.625"), P("slope w", round(g, 3)), P("w", round(w2, 3), mark=True), P("b", round(b2, 3), mark=True))
```

Notice the last frame. Near the bottom of the bowl the slope is almost flat, so the steps become shorter by themselves.

!warn One position, one step | Calculate all slopes **before** you change any weight. If you update w first and then use the new w in the slope for b, you mix two different positions.

!def Gradient descent | An iterative method for making a function small. In each iteration, every parameter is changed by minus the learning rate times the slope of the function for that parameter.

!def Learning rate | A positive number, chosen before training, that multiplies the gradient and so sets the size of each step of gradient descent.

?check | A weight is 2.0, its slope is −8 and the learning rate is 0.1. What is the new weight? | 1.2 | 2.8 | 2.1 | −6, because the slope is added to the weight | 1 | 2.0 − 0.1 × (−8) = 2.0 + 0.8 = 2.8.

---
Now repeat the step in a loop. This is a complete learning program.

```python
import numpy as np
hours = np.array([1, 2, 3, 4])
crates = np.array([3, 5, 8, 8])
w, b, rate = 0.0, 0.0, 0.05
for step in range(401):
    error = w * hours + b - crates
    if step in (0, 1, 2, 10, 50, 100, 400):
        print(f"step {step:3}: w = {w:.3f}  b = {b:.3f}  loss = {(error ** 2).mean():.4f}")
    slope_w, slope_b = 2 * (error * hours).mean(), 2 * error.mean()
    w, b = w - rate * slope_w, b - rate * slope_b
print("polyfit:  w, b =", np.polyfit(hours, crates, 1).round(3))
```

After 400 steps the program has w = 1.801 and b = 1.498. `np.polyfit` gives 1.8 and 1.5. Our loop knew no formula for the answer. It only followed the slope.

The loss falls quickly at first and very slowly later. In practice you stop when it improves by less than a small **tolerance**, or after a maximum number of steps.

Could the loop stop in a wrong valley? Not here: the squared loss of a linear model is a single bowl. For neural networks this is not true (lesson 24).

---
The learning rate is the most important setting. Try four values on the same data.

```python
import numpy as np
hours = np.array([1, 2, 3, 4])
crates = np.array([3, 5, 8, 8])
print("  rate   after 5   after 20   after 100")
for rate in [0.001, 0.05, 0.11, 0.13]:
    w, b, losses = 0.0, 0.0, []
    for step in range(101):
        error = w * hours + b - crates
        losses.append((error ** 2).mean())
        w, b = w - rate * 2 * (error * hours).mean(), b - rate * 2 * error.mean()
    print(f"{rate:6} {losses[5]:9.3f} {losses[20]:10.3f} {losses[100]:11.4g}")
```

- **0.001 is too small.** After 100 steps the loss is still 1.926.
- **0.05 is good.** Five steps are enough to come close.
- **0.11 is risky.** Each step jumps over the bottom to the other side, but still comes closer.
- **0.13 is too large.** Each jump lands higher than before, and the loss explodes. This is called **divergence**.

```figure A good rate walks down, a rate that is too large climbs out
h = np.array([1., 2, 3, 4]); c = np.array([3., 5, 8, 8]); fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.3))
def path(r, n):
    w = b = 0.; out = []
    for _ in range(n): e = w * h + b - c; out.append((w, b, (e ** 2).mean())); w, b = w - r * 2 * (e * h).mean(), b - r * 2 * e.mean()
    return np.array(out)
W, B = np.meshgrid(np.linspace(-.5, 4, 120), np.linspace(-.6, 3, 120)); L = sum((W * i + B - j) ** 2 for i, j in zip(h, c)) / 4
ax[0].contour(W, B, L, levels=[.6, 1.5, 4, 10, 20, 40], colors="#B9BDC7", linewidths=1); p = path(.05, 400); q = path(.11, 7)
ax[0].plot(q[:, 0], q[:, 1], color="#8A92A6", lw=1.3, marker="o", ms=3.5); ax[0].plot(p[:, 0], p[:, 1], color="#2F5BD3", lw=1.8, marker="o", ms=3.5); ax[0].scatter(1.8, 1.5, color="#1F8A4F", s=60, zorder=4)
ax[0].text(1.95, 1.72, "lowest loss", color="#1F8A4F", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1)); ax[0].text(.0, -.38, "start", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1)); ax[0].text(1.1, 1.0, "rate 0.05", color="#2F5BD3", fontsize=9, ha="right", bbox=dict(fc="white", ec="none", pad=1)); ax[0].text(3.05, .72, "rate 0.11", color="#6B7180", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
ax[0].set_xlabel("weight w"); ax[0].set_ylabel("bias b"); ax[0].set_title("Seen from above", fontsize=9.5)
for r, col, y in [(.001, "#8A92A6", None), (.05, "#2F5BD3", None), (.13, "#B42318", None)]:
    v = path(r, 31)[:, 2]; ax[1].plot(v, color=col, lw=2); ax[1].text(31, v[-1], f"{r}", color=col, fontsize=9, va="center")
ax[1].set_yscale("log"); ax[1].set_xlim(0, 37); ax[1].set_xlabel("step"); ax[1].set_ylabel("loss (log scale)"); ax[1].set_title("Loss for three learning rates", fontsize=9.5); fig.tight_layout()
```

The limit for this data is close to 0.12, and other data has another limit. A practical method: try 0.001, 0.01, 0.1 and 1, plot the loss, and take the largest rate at which it falls smoothly.

?check | During training the loss goes 12, 31, 95, 410. What should you do first? | Make the learning rate smaller | Train for more steps | Collect more rows of data | Make the learning rate larger | 0 | A loss that grows with each step means that the steps jump over the bottom. Shorter steps cure it.

---
Each step so far used **all** rows. With 50 million rows that is slow: you read everything to move once. The solution is to estimate the slope from a few rows.

| Name | Rows for each step | Behaviour |
|---|---|---|
| batch | all | smooth, few steps |
| mini-batch | often 50 to 256 | a little noisy, many steps |
| stochastic (SGD) | one | very noisy, most steps |

One pass over all the rows is an **epoch**. Here is a larger farm with 2,000 shifts, trained for three epochs in each way.

```python
import numpy as np
rng = np.random.default_rng(3)
n = 2000
hours = rng.uniform(0, 4, n)
crates = 1.5 + 1.8 * hours + rng.normal(0, 0.7, n)

for size, rate in [(2000, 0.05), (50, 0.05), (1, 0.01)]:
    order_rng, w, b, steps = np.random.default_rng(0), 0.0, 0.0, 0
    for epoch in range(3):
        order = order_rng.permutation(n)             # a new order in each epoch
        for start in range(0, n, size):
            i = order[start:start + size]
            error = w * hours[i] + b - crates[i]
            w, b = w - rate * 2 * (error * hours[i]).mean(), b - rate * 2 * error.mean()
            steps += 1
    loss = ((w * hours + b - crates) ** 2).mean()
    print(f"{size:4} rows a step: {steps:4} steps, loss {loss:.3f}")
```

The lowest possible loss of a line here is 0.507. With the same three passes over the data, batch descent took 3 steps and is still at 0.715. Mini-batches took 120 steps and reached 0.508.

A noisy slope is good enough, because the errors of many small steps mostly cancel. Single rows need a smaller rate, and the weights keep shaking near the bottom. Shuffle the rows in each epoch, or the order of the file will pull the weights.

!def Epoch | One complete pass of a training algorithm over all the training rows. With 2,000 rows and mini-batches of 50, one epoch has 40 steps.

!real Learning from each new day | A bank with millions of payments a day can update a model with small batches of new rows. It does not have to train again on its full history each time.

?check | You have 10,000 training rows and use mini-batches of 100. How many steps are in 5 epochs? | 100 | 5,000 | 500 | 50,000, because each row has its own step in each epoch | 2 | One epoch has 10,000 / 100 = 100 steps, so five epochs have 500.

!key The learning loop | Predict, measure the errors, calculate every slope, move each weight against its slope, repeat. If the loss explodes, the learning rate is too large.

---
drill | descent

=== many | Many features at once
Now give the bus model three features: distance, passengers and temperature. In **matrix form** the model stays short:

predictions = X @ w + b

X is a table with one row for each trip and one column for each feature. w holds one weight for each column. `@` multiplies each row by the weights and adds up.

```anim One line of code, all predictions
X = np.array([[10, 40, 5], [30, 20, 20], [50, 60, -2]]); w = np.array([1.1, .15, -.5]); r = ["trip 1", "trip 2", "trip 3"]; C = ["km", "people", "temp"]
F("Three trips, three features. X has the shape (3, 3): rows first, then columns.", T("X"), P("X", pd.DataFrame(X, columns=C, index=r)))
F("One weight for each column, and one bias for all rows. Here they are rounded values.", T("w = [1.1, 0.15, -0.5];  b = 11"), P("w", pd.DataFrame([w], columns=C, index=["w"])), P("b", 11))
F("Trip 1: multiply each feature by its weight.", T("X[0] * w"), P("trip 1", X[0], hl=np.ones(3, bool)), O("×"), P("w", w), O("="), P("parts", X[0] * w))
F("Add the parts and the bias: 11 + 6 − 2.5 + 11 = 25.5 kWh.", T("(X[0] * w).sum() + b"), P("parts", X[0] * w), O("+"), P("b", 11), O("="), P("kWh", 25.5, mark=True))
F("The @ sign does this for every row at once. It works in the same way for a million rows.", T("X @ w + b"), P("X", pd.DataFrame(X, columns=C, index=r), ghost=np.zeros((3, 3), bool)), O("→"), P("kWh", pd.DataFrame({"kWh": (X @ w + 11).round(1)}, index=r), mark=np.ones((3, 1), bool)))
```

The slopes for all columns together have a short form too:

!formula The gradient in matrix form | `slopes for w = 2 × Xᵀ @ error / n` and `slope for b = 2 × mean(error)`. Here error = prediction − real value for each row, n is the number of rows, and Xᵀ is X with rows and columns exchanged. Each row of Xᵀ is one feature, so this is again the mean of error × feature, times 2, for each feature.

The learning loop does not change at all.

!def Feature matrix | A table of numbers in which each row is one case and each column is one feature. For n cases and p features its shape is (n, p).

?check | X has the shape (500, 8). How many numbers does a linear model with a bias learn? | 8 | 9 | 500 | 4,000, because every cell of the table has a weight | 1 | One weight for each of the 8 columns and one bias. The number of rows does not matter.

---
The loop is the same, but raw features cause trouble. Watch what happens.

```python
import numpy as np
rng = np.random.default_rng(7)
n = 240
km = rng.uniform(5, 60, n).round(1)
people = rng.integers(5, 71, n).astype(float)
temp = rng.uniform(-8, 32, n).round(1)
kwh = (4 + 0.9 * km + 0.15 * people + 0.03 * km * np.maximum(0, 16 - temp)
       + 0.03 * km * np.maximum(0, temp - 22) + rng.normal(0, 3, n)).round(1)
X, y = np.column_stack([km, people, temp])[:180], kwh[:180]         # training trips only

def descend(X, y, rate, steps):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        error = X @ w + b - y
        w, b = w - rate * 2 * X.T @ error / len(y), b - rate * 2 * error.mean()
    return w, b, ((X @ w + b - y) ** 2).mean()

print("raw,    rate 0.001,   100 steps: loss", f"{descend(X, y, 0.001, 100)[2]:.1e}")
print("raw,    rate 0.0001, 5000 steps: loss", descend(X, y, 0.0001, 5000)[2].round(2))
mean, std = X.mean(axis=0), X.std(axis=0)
w, b, loss = descend((X - mean) / std, y, 0.1, 100)
print("scaled, rate 0.1,     100 steps: loss", loss.round(2))
print("scaled weights:", w.round(2), " bias:", b.round(2))
```

With raw features, a rate of 0.001 explodes. A rate of 0.0001 is safe, but after 5,000 steps the loss is still 42.18. With **scaled** features, 100 steps reach 33.46, the lowest value possible.

**Standard scaling** subtracts the mean of each column and divides by its standard deviation. Afterwards every column has mean 0 and standard deviation 1.

```figure Scaling turns a narrow valley into a round bowl
fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.3)); H1 = np.array([[9., 0], [0, .5]]); H2 = np.eye(2)
for a, H, r, st, t, col, s0 in [(ax[0], H1, .2, 14, "Raw: zigzag, still not there", "#B42318", (-2.6, -2.6)), (ax[1], H2, .35, 9, "Scaled: straight to the bottom", "#2F5BD3", (-2.6, -2.6))]:
    U, V = np.meshgrid(np.linspace(-3, 3, 150), np.linspace(-3, 3, 150)); Z = .5 * (H[0, 0] * U ** 2 + H[1, 1] * V ** 2); a.contour(U, V, Z, levels=np.array([.03, .12, .3, .55, .9]) * Z.max() * .5, colors="#B9BDC7", linewidths=1)
    p = np.array(s0); P = [p]
    for _ in range(st): p = p - r * H @ p; P.append(p)
    P = np.array(P); a.plot(P[:, 0], P[:, 1], color=col, lw=1.6, marker="o", ms=3.5); a.scatter(0, 0, color="#1F8A4F", s=55, zorder=4); a.text(.3, .3, "lowest loss", color="#1F8A4F", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1)); a.set_title(t, fontsize=9.5); a.set_xticks([]); a.set_yticks([]); a.set_ylabel("weight 2")
ax[0].set_xlabel("weight 1 (large numbers)"); ax[1].set_xlabel("weight 1"); fig.tight_layout()
```

The chart is a sketch of the reason. A feature with large numbers makes the bowl steep in its direction. The rate must suit the steep side, and then the flat side takes very long.

!def Standard scaling | A transformation that subtracts from each value the mean of its column and divides the result by the standard deviation of the column. Both numbers are calculated from the training rows only.

?check | Which mean and standard deviation should you use to scale the test rows? | Those of the test rows | Those of all rows together | None, because test rows must keep the units in which they were measured | Those of the training rows | 3 | The weights were learned for that scale. Using test rows to set it would also let information from the test leak into the model.

---
A scaled weight says how much the prediction moves for **one standard deviation** of the feature. Turn it back for ordinary numbers:

- weight in real units = scaled weight / std
- bias in real units = scaled bias − sum of (weight in real units × mean)

For the distance: 17.3 / 15.73 = 1.10 kWh for each kilometre.

There is also a way to the bottom **without any steps**. At the lowest point all slopes are zero. Add a column of ones to X for the bias, and this condition becomes a set of equations:

!formula The normal equation in symbols | `(Xᵀ X) w = Xᵀ y`. Here X is the feature matrix with a column of ones, y is the list of real outcomes, and w is the list of weights to find. Its first value is the bias.

```python
import numpy as np
rng = np.random.default_rng(7)
n = 240
km = rng.uniform(5, 60, n).round(1)
people = rng.integers(5, 71, n).astype(float)
temp = rng.uniform(-8, 32, n).round(1)
kwh = (4 + 0.9 * km + 0.15 * people + 0.03 * km * np.maximum(0, 16 - temp)
       + 0.03 * km * np.maximum(0, temp - 22) + rng.normal(0, 3, n)).round(1)
X, y = np.column_stack([km, people, temp])[:180], kwh[:180]

A = np.column_stack([np.ones(len(y)), X])
direct = np.linalg.solve(A.T @ A, A.T @ y)                  # the normal equation
mean, std = X.mean(axis=0), X.std(axis=0)
Z, w, b = (X - mean) / std, np.zeros(3), 0.0
for _ in range(100):
    error = Z @ w + b - y
    w, b = w - 0.1 * 2 * Z.T @ error / len(y), b - 0.1 * 2 * error.mean()
real = w / std
print("normal equation:  bias", direct[0].round(2), " weights", direct[1:].round(3))
print("gradient descent: bias", (b - (real * mean).sum()).round(2), " weights", real.round(3))
```

Two very different methods, one answer. This is a good check of your own code.

?check | A scaled weight is 12 and the standard deviation of that feature is 4. What is the weight in real units? | 3 | 48 | 16 | 12, because scaling a feature never changes its weight | 0 | 12 / 4 = 3. One standard deviation is 4 units, and it adds 12, so one unit adds 3.

---
If the direct solution exists, why learn in steps?

| | Normal equation | Gradient descent |
|---|---|---|
| work | about n × p², then p³ | about n × p for each pass |
| memory | a p × p table | can read a few rows at a time |
| scaling | not needed | needed |
| settings | none | learning rate, steps, batch size |
| new data arrives | solve again | continue from the old weights |
| other losses and models | mostly not | yes |

Here n is the number of rows and p the number of features. For 200 features, solve directly. For 100,000 features, the p × p table alone needs 80 GB of memory, and descent is the better choice.

The last row matters most. Logistic regression (lesson 3) and neural networks have no direct solution, so they are trained in steps.

!warn Copies of a column | If one column can be calculated exactly from others, such as length in metres and in centimetres, many sets of weights give the same loss. `np.linalg.solve` then fails or returns nonsense. `np.linalg.lstsq` still works: it picks the smallest weights. Better still, remove the copy. In real work use `lstsq` or `LinearRegression`: `solve` also loses precision when two columns are almost copies.

!key Two ways to the bottom | Gradient descent needs scaled features and a learning rate, and it works for huge data and other models. The normal equation needs neither, and it suits a small number of features.

---
drill | many

=== curves | When a line is wrong
The bus model with three features misses by 5.8 kWh on the test trips. Can we find out what it does not see? Take the residuals and average them in groups of similar temperature.

```python
import numpy as np
rng = np.random.default_rng(7)
n = 240
km = rng.uniform(5, 60, n).round(1)
people = rng.integers(5, 71, n).astype(float)
temp = rng.uniform(-8, 32, n).round(1)
kwh = (4 + 0.9 * km + 0.15 * people + 0.03 * km * np.maximum(0, 16 - temp)
       + 0.03 * km * np.maximum(0, temp - 22) + rng.normal(0, 3, n)).round(1)
train, test = slice(0, 180), slice(180, 240)

for name, cols in [("straight", [km, people, temp]), ("with temp squared", [km, people, temp, temp ** 2])]:
    A = np.column_stack([np.ones(n)] + cols)
    w = np.linalg.lstsq(A[train], kwh[train], rcond=None)[0]
    residual = kwh - A @ w
    print(name, "| test misses by", np.abs(residual[test]).mean().round(1), "kWh")
    for low, high in [(-8, 0), (0, 8), (8, 16), (16, 24), (24, 33)]:
        group = (temp[train] >= low) & (temp[train] < high)
        print(f"   {low:3} to {high:2} degrees: mean residual {residual[train][group].mean():+.1f}")
```

The straight model is **too low** when it is very cold and when it is hot, and **too high** in between. The bus heats in winter and cools in summer, so energy against temperature is a U, not a line.

The solution is simple: add the column temp². The model may now bend. The test error falls from 5.8 to 4.3 kWh, and most group means move closer to zero.

Is this still a *linear* model? Yes: it is linear **in the weights**. The prediction is still a sum of weight × column, and the column may be anything you can calculate. The loss is still one bowl.

!def Polynomial feature | A feature made by raising an existing feature to a whole-number power, such as x² or x³. A linear model that uses it is a polynomial in x, but it is still linear in its weights.

?check | A model predicts energy = 5 + 2 × temp − 0.3 × temp². Why is it still called linear? | Because it is a sum of weights times columns | Because temp² is always small | Because its curve is almost straight | Because its training rows lie on a straight line in a chart | 0 | The weights are used in a linear way. The columns can be any calculation from the data.

---
How far can we bend? A **polynomial of degree** 2 adds x², degree 3 adds x³ as well, and so on. A higher degree never raises the loss on the *training* data. That is not the goal. In the code, `PolynomialFeatures(d)` makes the columns x, x² and so on up to degree d, and `make_pipeline` joins this step, the scaling and the model into one object.

The bus depot is a building that also needs energy. Here are 40 hours of records, and 200 other hours as a test.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
rng = np.random.default_rng(2)
def depot(temp): return 0.09 * (temp - 18) ** 2 + 8          # the true rule
x = rng.uniform(-5, 30, 40)
y = depot(x) + rng.normal(0, 4, 40)
x_test = rng.uniform(-5, 30, 200)
y_test = depot(x_test) + rng.normal(0, 4, 200)
rmse = lambda real, guess: ((real - guess) ** 2).mean() ** 0.5
print("degree   train    test   at 38 degrees (truth: 44)")
for d in [1, 2, 6, 12]:
    m = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression())
    m.fit(x[:, None], y)
    print(f"{d:4} {rmse(y, m.predict(x[:, None])):9.1f} {rmse(y_test, m.predict(x_test[:, None])):7.1f}"
          f" {m.predict([[38.0]])[0]:9.0f}")
```

```figure Degree 1 is too stiff, degree 2 fits, degree 12 follows the noise
rng = np.random.default_rng(2); f = lambda t: .09 * (t - 18) ** 2 + 8; x = rng.uniform(-5, 30, 40); y = f(x) + rng.normal(0, 4, 40); g = np.linspace(x.min(), x.max(), 300); fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.8), sharey=True)
for a, d, col, t in zip(ax, [1, 2, 12], ["#8A92A6", "#1F8A4F", "#B42318"], ["Degree 1: misses the U", "Degree 2: about right", "Degree 12: chases noise"]):
    p = np.polynomial.Polynomial.fit(x, y, d); a.scatter(x, y, s=11, color="#16171B"); a.plot(g, p(g), color=col, lw=2.2); a.set_title(t, fontsize=9.5); a.set_ylim(0, 65); a.set_xlabel("temperature (°C)")
ax[0].set_ylabel("depot energy (kWh)"); fig.tight_layout()
```

On the training rows, more degrees always look better. On new rows, degree 2 wins with **4.3**, and degree 12 is far worse with **12.9**. It has learned the noise of 40 particular hours. This is **overfitting**, the subject of lesson 6.

The last column is a second warning. At 38 degrees, outside the data, degree 6 predicts more than ten times the true value and degree 12 a negative energy.

!warn High degrees outside the data | Do not trust a polynomial beyond the range of its training rows. Start with degree 2 or 3, and choose the degree on validation data, not on the test data. Validation data is a third part of the rows: not used for training, and used to choose between models (lesson 4).

!def Overfitting | The situation in which a model follows the noise of its training rows, so that its error on new rows is clearly higher than its error on the training rows.

?check | Errors on validation data are 9.1 for degree 1, 4.4 for degree 2, 4.5 for degree 5 and 11.8 for degree 12. Which degree do you choose? | Degree 1 | Degree 2 | Degree 5 | Degree 12, because it can pass through nearly all of the points | 1 | It has the lowest validation error, and it is simpler than degree 5, which is about equal.

---
Often you know something about the problem, and that beats a blind power. The bus technicians say: "Below 16 degrees we heat. Above 22 degrees we cool. Between them we do neither. And a longer trip needs the heating for longer."

The first part suggests a **hinge** feature: max(0, 16 − temp). It is zero on a mild day and grows with every degree of cold. The second part suggests an **interaction**, the product of two features: multiply the hinge by the distance.

```python
import numpy as np
rng = np.random.default_rng(7)
n = 240
km = rng.uniform(5, 60, n).round(1)
people = rng.integers(5, 71, n).astype(float)
temp = rng.uniform(-8, 32, n).round(1)
kwh = (4 + 0.9 * km + 0.15 * people + 0.03 * km * np.maximum(0, 16 - temp)
       + 0.03 * km * np.maximum(0, temp - 22) + rng.normal(0, 3, n)).round(1)
train, test = slice(0, 180), slice(180, 240)

heating = km * np.maximum(0, 16 - temp)
cooling = km * np.maximum(0, temp - 22)
A = np.column_stack([np.ones(n), km, people, heating, cooling])
w = np.linalg.lstsq(A[train], kwh[train], rcond=None)[0]
for name, value in zip(["bias", "km", "people", "heating", "cooling"], w):
    print(f"{name:8} {value:6.3f}")
print("test misses by", np.abs(kwh[test] - A[test] @ w).mean().round(1), "kWh")
```

```anim The same trip on a mild day and on a cold day
F("A trip of 30 km with 20 passengers. Weights are rounded: 3.4 + 0.9 per km + 0.17 per passenger + 0.03 per unit of heating.", T("kwh = 3.4 + 0.9*km + 0.17*people + 0.03*heating"), P("trip", pd.DataFrame({"km": [30], "people": [20]}, index=[""])))
F("A mild day, 18 degrees. The hinge gives zero: no heating.", T("max(0, 16 - 18)"), P("degrees of cold", 0, hl=True), O("×"), P("km", 30), O("="), P("heating", 0))
F("The prediction is 3.4 + 27 + 3.4 = 33.8 kWh.", T("3.4 + 27 + 3.4 + 0"), P("kWh, mild day", 33.8, mark=True))
F("A cold day, −4 degrees. Now there are 20 degrees of cold, for 30 kilometres.", T("max(0, 16 - (-4))"), P("degrees of cold", 20, hl=True), O("×"), P("km", 30), O("="), P("heating", 600, hl=True))
F("The heating adds 0.03 × 600 = 18 kWh. The same trip now needs 51.8 kWh.", T("33.8 + 0.03 * 600"), P("mild day", 33.8), O("+"), P("heating", 18.0, hl=True), O("="), P("kWh, cold day", 51.8, mark=True))
```

The weights are close to the invented rule, and the error falls to **2.3 kWh**. No clever algorithm did this: a good conversation with a technician did.

!def Hinge feature | A feature of the form max(0, x − c) or max(0, c − x) for a fixed limit c. It is zero on one side of the limit and rises in a straight line on the other.

?check | Heating starts below 15 degrees. What is the value of max(0, 15 − temp) at 21 degrees and at 5 degrees? | −6 and 10 | 6 and 10 | 0 and 10 | 21 and 5, because the feature keeps the original temperature | 2 | At 21 degrees the difference is negative, so the maximum with 0 is 0. At 5 degrees it is 10.

---
Scikit-learn can create all squares and products for you with `PolynomialFeatures(degree=2)`. But look at how fast the number of columns grows:

| Original features | Degree 2 | Degree 3 |
|---|---|---|
| 3 | 9 | 19 |
| 10 | 65 | 285 |
| 50 | 1,325 | 23,425 |

With 180 trips and 285 columns, a linear model could fit the training data perfectly and learn nothing. So add **one** feature at a time, with a reason, check it on validation data, and stop when new features no longer help.

If there are many features and nobody knows where the bends are, a tree model (lessons 10 to 12) finds bends and interactions by itself.

!key Bend it with a reason | A linear model can fit a curve when you add new columns. Let the residuals and the people who know the work tell you which column, and check it on validation data.

---
drill | curves

=== practice | The model at work
At work you will not write the loop yourself. Scikit-learn has both methods.

- `LinearRegression` solves the squared loss directly. It has no learning rate.
- `SGDRegressor` learns in steps, one row at a time. It **needs** scaled features.

A `Pipeline` keeps the scaler and the model together, so the scaler learns only from the training rows.

```python
import numpy as np
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(7)
n = 240
km = rng.uniform(5, 60, n).round(1)
people = rng.integers(5, 71, n).astype(float)
temp = rng.uniform(-8, 32, n).round(1)
heating, cooling = km * np.maximum(0, 16 - temp), km * np.maximum(0, temp - 22)
kwh = (4 + 0.9 * km + 0.15 * people + 0.03 * heating + 0.03 * cooling + rng.normal(0, 3, n)).round(1)
X = np.column_stack([km, people, heating, cooling])
X_train, X_test, y_train, y_test = X[:180], X[180:], kwh[:180], kwh[180:]

models = {"direct": LinearRegression(), "in steps": SGDRegressor(random_state=0)}
for name, model in models.items():
    pipe = make_pipeline(StandardScaler(), model).fit(X_train, y_train)
    guess = pipe.predict(X_test)
    print(f"{name:9} MAE {mean_absolute_error(y_test, guess):.2f}  RMSE "
          f"{root_mean_squared_error(y_test, guess):.2f}  R2 {r2_score(y_test, guess):.3f}"
          f"  weights {model.coef_.round(1)}")
print(f"baseline  MAE {np.abs(y_test - y_train.mean()).mean():.2f}")
```

The two sets of weights are almost the same. The steps stop near the bottom, not exactly on it, and `SGDRegressor` adds by default a very small penalty on large weights (lesson 6).

Useful settings of `SGDRegressor`: `loss` (`"squared_error"` or `"huber"`), `eta0` (the first learning rate), `max_iter` (the most epochs) and `tol` (when to stop). With `partial_fit` you can feed it one block of a large file at a time.

?check | You have 80 million rows in many files, too many for memory. Which tool fits? | LinearRegression on all rows | A polynomial of degree 12 | LinearRegression on the first file | SGDRegressor with partial_fit | 3 | It learns from one block at a time and continues from the weights it already has.

---
The program printed three measures.

- **MAE**, the mean absolute error: "How far off are we on an ordinary trip?"
- **RMSE**, the square root of the MSE: "How far off, if large misses count more?"
- **R²**, the share of the variation that the model explains: 1 is perfect, and 0 is no better than the mean.

!formula MAE, RMSE and R² | `MAE = mean of abs(error)`, `RMSE = √(mean of error²)` and `R² = 1 − SSE / SST`. Here error = prediction − real value, SSE is the sum of the squared errors, and SST is the sum of the squared distances of the real values from their mean.

A small example with a pencil. Real values 10, 20, 30; predictions 12, 20, 24. The misses are 2, 0 and 6.

- MAE = 8 / 3 = 2.67
- RMSE = √(40 / 3) = 3.65
- SST around the mean of 20 is 200, so R² = 1 − 40 / 200 = 0.8

If RMSE is much larger than MAE, a few misses are very large. Look at those rows.

On **new** data, R² can be **negative**: the model is then worse than a flat line at the mean.

!def MAE and RMSE | The mean absolute error is the mean size of the errors. The root mean squared error is the square root of the mean of the squared errors. Both are in the unit of the outcome, and RMSE is never smaller than MAE.

?check | Model A has MAE 3 and RMSE 3.2. Model B has MAE 3 and RMSE 9. What is different about B? | It is better on average | Its errors are all the same size | It makes a few very large errors | Its RMSE must be wrong | 2 | On average they miss by the same amount, but squaring shows that B has some huge misses.

---
Squared loss has a weak point: **outliers**. A water company predicts how much a home uses from the number of people. Five of 80 meters are faulty and show far too much.

```python
import numpy as np
from sklearn.linear_model import HuberRegressor, LinearRegression
rng = np.random.default_rng(5)
people = rng.integers(1, 7, 80).astype(float)
litres = (60 + 105 * people + rng.normal(0, 25, 80)).round()       # the true rule
faulty = np.flatnonzero(people >= 5)[:5]
litres[faulty] = rng.uniform(1800, 2600, 5).round()
X = people[:, None]
print("home with     1    3    6 people")
print("truth     ", [165, 375, 690])
for name, model in [("squared", LinearRegression()), ("Huber", HuberRegressor())]:
    print(f"{name:10}", model.fit(X, litres).predict([[1], [3], [6]]).round().astype(int).tolist())
```

Five bad rows raise the prediction for a home of six from 690 to 973 litres. With the **Huber loss** the prediction is 693, close to the truth. This loss treats small errors like squared loss and large errors like absolute loss. `HuberRegressor` estimates the usual spread of the errors and puts the limit between small and large at 1.35 times this spread. The definition below shows the same idea with a fixed limit d, and the explainer uses it.

```anim Squared loss and Huber loss, with a limit of 2
e = np.array([0, 1, 2, 10, 20]); s = e ** 2 / 2; h = np.where(e <= 2, e ** 2 / 2, 2 * (e - 1.0))
F("Five errors. The last two come from faulty meters.", T("error"), P("error", e))
F("Half the squared error: the two bad rows cause 250 of a total of 252.5.", T("0.5 * error ** 2"), P("squared", s, hl=[(0, 3), (0, 4)]), O("→"), P("total", s.sum()))
F("Huber with a limit of 2: up to 2, nothing changes.", T("0.5 * error ** 2   if error <= 2"), P("Huber", h, hl=[(0, 0), (0, 1), (0, 2)], ghost=[(0, 3), (0, 4)]))
F("Above 2 the loss grows in a straight line: 2 × (10 − 1) = 18 and 2 × (20 − 1) = 38.", T("2 * (error - 1)   if error > 2"), P("Huber", h, hl=[(0, 3), (0, 4)]), O("→"), P("total", h.sum(), mark=True))
F("For the slope, the difference is even clearer. An error of 20 pulls with strength 20, or only with strength 2.", T("slope of the loss"), P("squared", e), P("Huber", np.minimum(e, 2), mark=[(0, 3), (0, 4)]))
```

```figure Five faulty meters pull the squared-loss line away
from sklearn.linear_model import HuberRegressor, LinearRegression
rng = np.random.default_rng(5); p = rng.integers(1, 7, 80).astype(float); l = (60 + 105 * p + rng.normal(0, 25, 80)).round(); k = np.flatnonzero(p >= 5)[:5]; l[k] = rng.uniform(1800, 2600, 5).round(); ok = np.ones(80, bool); ok[k] = False
fig, ax = plt.subplots(figsize=(6.4, 3.2)); g = np.array([[.8], [6.3]]); a = LinearRegression().fit(p[:, None], l).predict(g); b = HuberRegressor().fit(p[:, None], l).predict(g)
ax.scatter(p[ok], l[ok], s=14, color="#8A92A6"); ax.scatter(p[k], l[k], s=34, color="#B42318", zorder=3); ax.plot(g, a, color="#B42318", lw=2); ax.plot(g, b, color="#2F5BD3", lw=2.2)
ax.text(6.4, a[1], "squared loss", color="#B42318", fontsize=9, va="center"); ax.text(6.4, b[1], "Huber loss", color="#2F5BD3", fontsize=9, va="center"); ax.text(4.7, 2230, "faulty meters", color="#B42318", fontsize=9, ha="right"); ax.set_xlim(.6, 7.7); ax.set_xticks(range(1, 7)); ax.set_xlabel("people in the home"); ax.set_ylabel("litres a day")
```

Huber protects against wrong **outcomes**. It does not protect well against a wrong *feature*, such as a home recorded with 60 people.

!warn An outlier can be real | Do not use Huber loss to hide true events. A huge value may be a water leak or a very ill patient, and then it is the most important row in the table.

!def Huber loss | A loss that equals half the squared error for errors up to a limit d, and d × (size of the error − d / 2) for larger ones. It is squared near zero and a straight line far from zero.

?check | With a limit of 2, what is the Huber loss of an error of 6? | 18 | 10 | 36 | 6, because above the limit the loss equals the error | 1 | 6 is above the limit, so the loss is 2 × (6 − 1) = 10. Half the square would be 18.

---
A good average can hide a group for which the model fails. Data Science lesson 11 showed how to read a residual plot. For prediction, add this habit: **average the test residuals for each group that matters**.

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(12)
n = 400
km = rng.uniform(5, 60, n)
hilly = rng.random(n) < 0.15                       # nobody told the model about hills
kwh = 6 + 1.1 * km + 0.4 * km * hilly + rng.normal(0, 3, n)
train, test = np.arange(n) < 300, np.arange(n) >= 300
w, b = np.polyfit(km[train], kwh[train], 1)
t = pd.DataFrame({"route": np.where(hilly, "hilly", "flat"), "residual": kwh - (w * km + b)})[test]
print("MAE of all test trips:", t["residual"].abs().mean().round(1))
print(t.groupby("route")["residual"].agg(["count", "mean"]).round(1))
```

The overall MAE hides the problem: on hilly routes the real use is about **11 kWh above** the prediction, on average. These buses would stop on the road. The remedy is a new column, "hilly × km", not a different algorithm.

Useful groups are places, seasons and customer types. If the residuals drift away from zero over time, the world has changed and the model needs new data.

!real Checking each machine | A factory can predict the electricity use of its machines and average the residuals for each one. A machine that uses more than the model expects, week after week, may need a technician.

?check | The mean test residual (real − predicted) is −0.2 for weekdays and +9 for weekends. What does this tell you? | The model is fine, since the total is close to zero | The model predicts too much at weekends | The weekend rows contain errors and should be removed from the test data | The model predicts too little at weekends | 3 | Real minus predicted is positive, so the real values are higher than the model says.

---
The planner wants to know **how much to charge**. If each bus gets exactly the prediction, many run short, because a good model is too low about half of the time. So add a margin, and take its size from data that the model did not train on.

```python
import numpy as np
rng = np.random.default_rng(7)
n = 240
km = rng.uniform(5, 60, n).round(1)
people = rng.integers(5, 71, n).astype(float)
temp = rng.uniform(-8, 32, n).round(1)
heating, cooling = km * np.maximum(0, 16 - temp), km * np.maximum(0, temp - 22)
kwh = (4 + 0.9 * km + 0.15 * people + 0.03 * heating + 0.03 * cooling + rng.normal(0, 3, n)).round(1)
A = np.column_stack([np.ones(n), km, people, heating, cooling])
train, valid, test = slice(0, 120), slice(120, 180), slice(180, 240)
w = np.linalg.lstsq(A[train], kwh[train], rcond=None)[0]
short = kwh - A @ w                                       # positive: more energy used than predicted
margin = np.quantile(short[valid], 0.95)                  # enough for 95% of the validation trips
print("margin:", margin.round(1), "kWh")
print("test buses that run short without a margin:", int((short[test] > 0).sum()), "of 60")
print("test buses that run short with the margin: ", int((short[test] > margin).sum()), "of 60")
```

Charging "prediction + 5.2 kWh" leaves **1 of 60** test buses short instead of 24. A larger margin costs time at the charger, a smaller one costs more stops. Lesson 15 shows better intervals.

**When does a linear model win?** With few rows, with effects that add up, and when people must understand each prediction. **When does it lose?** With many bends that nobody can name, and with images, sound or free text. Even then, fit it first: it is the baseline for a larger model.

?check | Why is the margin taken from validation trips and not from training trips? | The model fits its training trips a little too well, so their errors are too small | Training trips are always shorter | Validation trips have no noise | The quantile function only works on rows that were never used for any other calculation | 0 | Errors on training rows are usually smaller than errors on new rows. A margin from them would be too small.

!key From error to decision | Report the error in real units next to the baseline, look at each group, and turn the prediction into an action with a margin from data that the model did not train on.

---
drill | practice

=== mistakes | Mistakes to watch for
- **No baseline.** Always print the error of the training mean next to the model's error.
- **Descent on raw features.** Scale first, or the rate will be too large for one column and too small for another.
- **Scaling with all rows.** Take the mean and the standard deviation from the training rows only.
- **Waiting when the loss explodes.** More steps make it worse. Lower the learning rate.
- **Comparing weights of unscaled features.** A weight depends on its unit.
- **Reporting only R².** Give the MAE in real units, so that people can judge it.
- **Judging only the total error.** Look at the mean residual of each group.

=== summary | Summary
Test error on the same 60 bus trips, step by step:

| Model | MAE in kWh |
|---|---|
| the training mean | 17.9 |
| distance | 7.4 |
| distance, passengers, temperature | 5.8 |
| the same with temperature squared | 4.3 |
| with heating and cooling for each kilometre | 2.3 |

We looked at the test trips after every change, to show the progress. At work, compare models on validation data and use the test data once, at the end (lesson 4).

| Idea | Remember |
|---|---|
| linear model | X @ w + b |
| loss | one number for all errors; MSE is the mean of the squared errors |
| gradient | 2 × Xᵀ @ error / n, and 2 × mean of the error for the bias |
| step | weight − learning rate × slope |
| learning rate | too small is slow, too large explodes |
| mini-batch, epoch | a few rows for each step; one pass over all rows |
| scaling | round bowl, fast descent; training mean and std only |
| normal equation | (Xᵀ X) w = Xᵀ y; direct, good for few features |
| curves | squares, hinges and products are new columns; still linear in the weights |
| measures | MAE for an ordinary miss, RMSE for large misses, R² against the mean |
| Huber loss | less pull from extreme outcomes |
| decision | prediction + a margin from validation errors |

**Interview questions.** *What does gradient descent do?* It calculates the slope of the loss for each weight and moves each weight a small step the other way, again and again. *Why scale features first?* Without it the loss is a long narrow valley: a rate that is safe for the steep direction is far too slow for the flat one. *When do you prefer descent to the normal equation?* With very many features, with data that does not fit in memory, or with a model that has no direct solution. *What is the difference between MAE and RMSE?* Both are in the unit of the outcome, but RMSE gives large errors more weight. *Can R² be negative?* Yes, on new data, when the model is worse than always saying the mean. *Your loss becomes "nan" during training. What do you check?* The learning rate first, then the scaling, then missing or infinite values in the data.

---
**Exam practice.** Write your answer first, then open the model answer. Questions 1 to 4 are short. Questions 5 and 6 need a longer answer.

?write | 1. Define the learning rate, and say what happens when it is too small and when it is too large. | The learning rate is a positive number, chosen before training, that multiplies the gradient and sets the size of each step. If it is too small, the loss falls, but training needs very many steps. If it is too large, the steps jump over the lowest point, and the loss may grow without limit (divergence).

?write | 2. A model has w = 1 and b = 0. The rows are x = 1, 2 and y = 3, 4. Calculate the MSE, both slopes, and the new weights for a learning rate of 0.1. | The predictions are 1 and 2, so the errors (prediction − real) are −2 and −2. MSE = (4 + 4) / 2 = 4. The slope for w is 2 × mean(−2 × 1, −2 × 2) = 2 × (−3) = −6. The slope for b is 2 × (−2) = −4. New w = 1 − 0.1 × (−6) = 1.6. New b = 0 − 0.1 × (−4) = 0.4.

?write | 3. Why is a model with the features x and x² still called a linear model? | A model is linear when its prediction is a sum of weights times columns, plus a bias. Here the prediction is w₁x + w₂x² + b. It is a curve in x, but it is linear in w₁, w₂ and b, so the same training methods work.

?write | 4. A model has R² = −0.2 on test data. What does this mean, and is it possible? | It is possible on data that the model was not trained on. R² compares the model's squared error with that of always predicting the mean of the test values. Here the model's squared error is 20% larger, so it is worse than that constant prediction.

?write | 5. Compare gradient descent with the normal equation for linear regression. Cover the method, cost, scaling, settings, and when to use each. | The normal equation sets the gradient of the squared loss to zero and solves (XᵀX)w = Xᵀy in one calculation. It has no learning rate and needs no scaling. Its work is about n × p² + p³, and it needs a p × p table in memory. It has no single solution if one column can be calculated exactly from the others. Gradient descent moves the weights again and again against the slope of the loss. One pass costs about n × p. It needs scaled features to be fast, and settings such as the learning rate and the number of steps, but it can read a few rows at a time. The squared loss has one lowest value, so both methods reach the same predictions if descent runs long enough with a suitable rate. Use a direct solution for small problems. Use descent for very many features, for data that does not fit in memory, and for models without a direct solution.

?write | 6. A clinic wants to predict how many minutes an appointment will take. Describe how you would build and check a linear model, from the data to its use. | First agree on the decision: how much time to reserve. Use only features known before the visit, such as the reason, new or returning patient, and age. Split the data into training, validation and test rows, by date if the model will serve future visits. Take the training mean as the baseline. Turn categories into 0/1 columns, take the scaling numbers from the training rows only, and fit a linear model. Look at the mean residual for each visit reason, add features that have a reason, and compare the versions on the validation rows. Correct recorded times that are clearly wrong, or use the Huber loss. Then measure MAE and RMSE once on the test rows, in minutes, next to the baseline. For the plan, add a margin taken from validation errors. In use, check the errors regularly for each patient group, and train again if they drift.

---
**Sources and further reading.** These pages were opened while this lesson was checked. All data in the lesson is invented.

- Tengyu Ma and Andrew Ng, *CS229 Lecture Notes*, Stanford University, 2026, chapter 1: the update rule, batch and stochastic descent, one lowest point, the normal equations. [Open the notes](https://cs229.stanford.edu/main_notes.pdf)
- *Dive into Deep Learning*, section 2.1, Linear Regression: weights and bias, squared loss, the direct solution, mini-batches. [Open the chapter](https://d2l.ai/chapter_linear-regression/linear-regression.html)
- scikit-learn 1.6 user guide, section 1.1, Linear Models: the cost of least squares, Huber regression, polynomial features. [Open the guide](https://scikit-learn.org/1.6/modules/linear_model.html)
- scikit-learn 1.6 user guide, section 1.5, Stochastic Gradient Descent: scaling, shuffling, when to stop, the learning rate. [Open the guide](https://scikit-learn.org/1.6/modules/sgd.html)
- Gareth James, Daniela Witten, Trevor Hastie, Rob Tibshirani and Jonathan Taylor, *An Introduction to Statistical Learning with Applications in Python*, 2023: a free textbook for more on regression. [Open the book's page](https://www.statlearning.com/)

**A paper to read next:** Sebastian Ruder, *An overview of gradient descent optimization algorithms*, 2016, revised in 2017. It is a preprint on arXiv, which began as a blog post. [Open the paper](https://arxiv.org/abs/1609.04747)

- **Why it matters:** it explains, in one place, the family of methods that grew out of the loop you wrote in this lesson.
- **Three words first:** *convex* (a loss with the shape of a single bowl), *saddle point* (a flat place that goes up in one direction and down in another), *momentum* (steps that keep part of their earlier direction).
- **How to read it:** start with sections 2 and 3, and compare them with your own loop. Then read 6.1 on shuffling and 6.3 on early stopping. Leave section 4 until lesson 24, which covers momentum and Adam.

=== exam | Linear regression exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a house energy predictor
A housing association wants to predict the heating energy of its homes for a month, in kWh. The features are floor area, number of people and average outside temperature. Write these functions with NumPy only: no scikit-learn, and no direct solver. `X` is a 2-D array with one row for each home, and `y` is a 1-D array. Do not round unless a rule says so.

1. `fit_scale(X)`: a tuple `(means, stds)` of two arrays, with one value for each column. Use NumPy's normal `std`. If a column has the same value in every row, its standard deviation is 0: return 1 for it instead.
2. `gradient(X, y, w, b)`: a tuple `(slope_w, slope_b)` for the mean squared error of `X @ w + b`. Use `X` as it is given, without scaling. `slope_w` is an array.
3. `train(X, y, rate=0.1, steps=300)`: scale `X` with `fit_scale`, start with all weights and the bias at 0, and take exactly `steps` steps with all rows. Return a dictionary with the keys `"means"`, `"stds"`, `"w"`, `"b"` (both for the scaled features), `"losses"` and `"y_mean"`. `"losses"` is a list of `steps + 1` values: the MSE at the start and after each step. `"y_mean"` is the mean of `y`. If the last loss is larger than the first one, or is not a finite number, raise a `ValueError`.
4. `predict(model, X)`: an array of predictions for homes in ordinary units. Scale them with the means and stds **stored in the model**.
5. `in_units(model, names)`: a dictionary with `"base"` first and then each feature name, in the order of `names`. The values are the bias and the weights for unscaled features, rounded to 2.
6. `report(model, X, y)`: a dictionary with `"mae"` and `"rmse"` (rounded to 1), `"r2"` (rounded to 3, against the mean of the `y` given here) and `"baseline_mae"` (rounded to 1): the MAE of always predicting the model's `"y_mean"`.

project | houseenergy
