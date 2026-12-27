=== why | Who will miss tomorrow's visit?
Imagine a physiotherapy clinic. In about one visit in five the patient does not come. The room stays empty, and somebody else waits longer. A phone call the day before helps, but the team has time for only 200 calls out of every 1,000 visits.

"Will this patient come: yes or no?" is not the most useful question. Most patients do come, so a yes/no answer would be "yes" for almost everybody. The team needs a **probability** for each visit. Then it can call the patients with the highest chance of staying away.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(3)
n = 3000
wait = rng.integers(1, 61, n)                 # days between booking and visit
missed = rng.binomial(3, 0.2, n)              # visits missed last year
z = -3.2 + 0.035 * wait + 0.9 * missed        # the hidden rule of our invented world
no_show = rng.random(n) < 1 / (1 + np.exp(-z))

X = np.column_stack([wait, missed])
model = LogisticRegression().fit(X[:2000], no_show[:2000])      # learn from old visits
chance = model.predict_proba(X[2000:])[:, 1]                    # chance for new visits
new = no_show[2000:]
call = np.argsort(-chance)[:200]                                # the 200 highest chances
print("visits missed among 1000 new ones:", new.sum())
print("found by 200 random calls, about: ", round(new.mean() * 200))
print("found by calling the 200 riskiest:", new[call].sum())
print("lowest and highest chance:", chance.min().round(2), chance.max().round(2))
```

The clinic's data is invented, so we wrote the hidden rule ourselves. The model saw only 2,000 old visits, and then gave a chance for 1,000 new ones. With 200 random calls the team would reach about **42 of the 211** people who stayed away. With the 200 highest chances it reaches **96**, more than twice as many for the same work.

The model is called **logistic regression**. In lesson 2 a model learned to predict a number, such as energy use. Here the answer is a class, such as "comes" or "does not come", and the model gives the chance of it. It is popular because it is fast and because people can read its weights.

!def Logistic regression | A classification model that describes the log odds of an outcome as a linear function of the features. The sigmoid turns this score into a probability between 0 and 1.

!def Classification | The task of predicting which one of a fixed set of classes a case belongs to. With two classes, such as "late" and "on time", it is called binary classification.

?check | Why does the clinic want probabilities and not only yes or no? | Probabilities are always correct | With limited time it can call the riskiest patients first | A yes/no answer needs a much larger data set | The law asks for them | 1 | A probability puts the patients in order. That tells the team where 200 calls will help most.

=== score | From a score to a probability
A farm has eight water pumps, aged 1 to 8 years. Some failed last season. We write 1 for "failed" and 0 for "worked". Can we use the straight line from lesson 2?

```python
import numpy as np
years = np.array([1, 2, 3, 4, 5, 6, 7, 8])
failed = np.array([0, 0, 0, 1, 0, 1, 1, 1])
slope, start = np.polyfit(years, failed, 1)
print("line at 1, 4 and 10 years:", (start + slope * np.array([1, 4, 10])).round(2))
print("the line reaches 0.5 at", round((0.5 - start) / slope, 2), "years")

slope, start = np.polyfit(np.append(years, 30), np.append(failed, 1), 1)
print("with one 30-year-old pump: at", round((0.5 - start) / slope, 2), "years")
```

There are three problems:

1. The line gives −0.08 for a new pump and 1.42 for a pump of 10 years. A probability cannot be below 0 or above 1.
2. A line says that every year adds the same amount. In real life, a year matters much when the case is open, and very little when the pump is almost sure to fail.
3. One very old pump that failed is no surprise. But it pulls the line down, and the point where the line reaches 0.5 moves by almost a year, from 4.5 to 5.45.

```figure A line leaves the range from 0 to 1, but the S-curve stays inside
yr = np.arange(1, 9); f = np.array([0, 0, 0, 1, 0, 1, 1, 1]); g = np.linspace(-1, 12, 200); s, i = np.polyfit(yr, f, 1)
fig, ax = plt.subplots(figsize=(6, 3.1)); ax.axhspan(1, 1.5, color="#EAF0FF"); ax.axhspan(-.45, 0, color="#EAF0FF")
ax.plot(g, i + s * g, color="#B42318", lw=1.8); ax.plot(g, 1 / (1 + np.exp(-1.282 * (g - 4.5))), color="#2F5BD3", lw=2.4); ax.scatter(yr, f, color="#16171B", s=28, zorder=3)
ax.text(8.6, 1.28, "straight line", color="#B42318", fontsize=10, ha="right"); ax.text(8.3, .84, "logistic curve", color="#2F5BD3", fontsize=10); ax.text(1.2, -.3, "not possible as a probability", fontsize=9, color="#16171B")
ax.set_xlim(-1, 12); ax.set_ylim(-.45, 1.5); ax.set_xlabel("age of the pump (years)"); ax.set_ylabel("chance of failure"); ax.set_yticks([0, .5, 1])
```

Notice that the curve and the line agree near the middle. They differ at the ends, where the line leaves the possible range.

?check | What is wrong with a straight line for a yes/no outcome? | It can give values below 0 and above 1 | It cannot be calculated when the outcome is written as zeros and ones | It is too slow | It always gives 0.5 | 0 | The calculation works, but some results are not possible as probabilities.

---
The answer is to keep the weighted sum, and to bend the result. First the model calculates a **score**, called z:

z = b + w₁ × feature₁ + w₂ × feature₂ + ...

The score can be any number. Then the **sigmoid** function squeezes it into the range from 0 to 1:

!formula Logistic regression | `p = 1 / (1 + e^(−z))` with `z = b + w₁x₁ + w₂x₂ + ...` Here p is the probability of "yes", z is the score, b is the intercept, x₁ and x₂ are the feature values, w₁ and w₂ are their weights, and e is a fixed number, about 2.718.

A score of 0 gives exactly 0.5. A large positive score gives a value near 1, and a large negative score gives a value near 0. The curve never quite reaches either end.

```anim From a bank customer to a probability
sg = lambda z: 1 / (1 + np.exp(-z))
F("Will this customer leave the bank? She made 3 complaints and uses 2 products. The weights are already learned.", T("b = -2.0, w = [0.9, -0.5]"), P("complaints, products", [3, 2]), P("weights", [0.9, -0.5]))
F("Multiply each feature by its weight. Complaints push the score up, products pull it down.", T("x * w"), P("parts", [2.7, -1.0], hl=np.ones(2, bool)))
F("Add the parts and the starting value b. This is the score.", T("z = -2.0 + 2.7 - 1.0"), P("z", -0.3, hl=True))
F("Bend the score with the sigmoid. The chance that she leaves is about 43%.", T("1 / (1 + np.exp(0.3))"), P("p", round(sg(-.3), 3), mark=True))
F("One more complaint adds 0.9 to the score. The chance rises to about 65%.", T("1 / (1 + np.exp(-0.6))"), P("z", 0.6, hl=True), O("→"), P("p", round(sg(.6), 3), mark=True))
```

!def Score (z) | The weighted sum of the features plus a starting value b, called the intercept. It can be any real number, and it is equal to the log odds of the positive class.

!def Sigmoid | The function 1 / (1 + e⁻ᶻ). It is always increasing, and it maps every real number z to a value between 0 and 1. Another name is the logistic function.

?check | A customer gets the score z = 0. What is the probability? | 0 | 1 | It depends on how many features the model has and on their weights | 0.5 | 3 | e to the power 0 is 1, so p = 1 / (1 + 1) = 0.5, for every model.

---
What does a score of 1 mean? To see it, we need **odds**. Odds compare the chance of "yes" with the chance of "no":

odds = p / (1 − p)

If 8 of 10 parcels arrive on time, the chance is 0.8 and the odds are 0.8 / 0.2 = 4. People say "4 to 1". Even chances give odds of 1.

```python
import numpy as np
def sigmoid(z): return 1 / (1 + np.exp(-z))
for z in [-4, -1, 0, 1, 4]:
    p = sigmoid(z)
    odds = p / (1 - p)
    print(f"score {z:2}  probability {p:.3f}  odds {odds:6.3f}  log odds {np.log(odds):.0f}")
```

The code uses `np.log`, the natural **logarithm**. It undoes "e to the power of": log(x) is the power of e that gives x. On a calculator, use the key ln.

| x | 0.01 | 0.1 | 0.5 | 1 | e, about 2.718 |
|---|---|---|---|---|---|
| log(x) | −4.61 | −2.30 | −0.69 | 0 | 1 |

One rule is useful later: log(a × b) = log(a) + log(b). It turns a product into a sum.

Now look at the last column of the output. The logarithm of the odds is exactly the score. So logistic regression is a **straight line for the log odds**. This is the reason for the sigmoid: it is the way back from log odds to probability.

The table also shows the bend. From score −1 to 0 the chance rises by 23 points. From −4 to −1 it needs three steps to gain 25 points. **The same step in the score gives a large change in the middle and a small change at the ends.**

| Probability | Odds | Log odds (score) |
|---|---|---|
| 0.1 | 0.11 | −2.20 |
| 0.5 | 1 | 0 |
| 0.8 | 4 | 1.39 |
| 0.9 | 9 | 2.20 |

!def Odds | The chance that something happens divided by the chance that it does not: p / (1 − p). A probability of 0.75 is the same as odds of 3.

!def Log odds | The natural logarithm of the odds. It is 0 for even chances, positive when "yes" is more likely and negative when "no" is more likely. Another name is logit.

?check | A team wins 3 of every 4 matches. What are its odds of winning? | 0.75 | 1.33, because 4 is divided by 3 to compare all matches with wins | 3 | 4 | 2 | The chance of a win is 0.75 and the chance of no win is 0.25. Odds = 0.75 / 0.25 = 3.

---
The two kinds of numbers in the model have different jobs:

- The **intercept b** moves the whole curve left or right. It sets how common "yes" is when all features are 0.
- A **weight w** sets the direction and the steepness. A positive weight means that more of the feature makes "yes" more likely. A weight far from 0 gives a sudden change, and a weight near 0 gives a slow one.

With one feature, the chance is 0.5 where b + w × x = 0, so at **x = −b / w**. If a pump model has b = −6 and w = 1.5, the even point is at 6 / 1.5 = 4 years.

How much can a chance move per unit of x? At the even point the slope of the curve is w / 4, and everywhere else it is smaller. For w = 1.5 that is at most about 38 points per year. This "divide by 4" rule is a quick way to read a weight.

!warn A score is not a probability | A score of 0 means 50%, not 0%. A score of 0.9 means about 71%, not 90%. Always pass the score through the sigmoid before you show it to anyone.

?check | A model has b = −8 and w = 2 for a feature x. Where is the chance exactly 0.5? | At x = −4 | At x = 4 | At x = 16, because the intercept and the weight are multiplied | At x = 0.25 | 1 | The score −8 + 2x is 0 when x = 4, and a score of 0 means 0.5.

!real Banks | A bank can give each loan request a score from facts such as income, debt and late payments. Staff see one number, and the sigmoid turns it into the chance of a loan that is not paid back.

!key From score to probability | The model adds up a score, which is the log odds. The sigmoid turns it into a probability. The score 0 always means 0.5, and the same step in the score matters most in the middle.

---
drill | score

=== loss | How wrong is a probability?
A model that says "80% chance of rain" is not simply right or wrong when it rains. We need a number that measures how good a set of probabilities is. Start with a fair question: **how much chance did the model give to what really happened?**

If the event happened, that is p. If it did not happen, it is 1 − p. For several independent cases we multiply. The result is called the **likelihood**.

```python
import numpy as np
happened = np.array([1, 0, 1, 1])             # did the train arrive late?
model_a = np.array([0.8, 0.3, 0.6, 0.9])      # chance of "late" from model A
model_b = np.array([0.6, 0.5, 0.5, 0.6])
def given(p, y): return np.where(y == 1, p, 1 - p)
for name, p in [("A", model_a), ("B", model_b)]:
    g = given(p, happened)
    print(f"{name} gave to what happened:", g, " product:", g.prod().round(3))
print("product for 2,000 rows at 0.6 each:", 0.6 ** 2000)
print("sum of logs for the same rows:     ", round(2000 * np.log(0.6), 1))
```

Model A gave more chance to the real results: 0.302 against 0.09. So the data prefers model A. The best weights are the ones that make the data as likely as possible. This idea is called **maximum likelihood**.

The last two lines show a practical problem. The product of 2,000 numbers below 1 is so small that the computer stores it as 0. The **sum of the logarithms** has no such problem, because log(a × b) = log(a) + log(b), and it puts the models in the same order.

!def Likelihood | The probability that a model gives to the results that really happened. For independent cases it is the product of the single probabilities.

?check | A model gives a 0.3 chance that a train is late. The train arrives on time. How much chance did the model give to what happened? | 0.3 | 0.7 | 0.21, because the two chances have to be multiplied with each other | 1 | 1 | "On time" is the opposite event, so its chance is 1 − 0.3 = 0.7.

---
Now turn it into a loss, where **smaller is better**. Take the logarithm of the chance given to the real result, change the sign, and take the average over all rows. This is **log loss**:

- if the answer is 1, the row costs −log(p)
- if the answer is 0, the row costs −log(1 − p)

!formula Log loss | `loss = −average of [y × log(p) + (1 − y) × log(1 − p)]` Here y is the real answer (1 or 0), p is the predicted probability of 1, log is the natural logarithm, and the average runs over all rows.

When y is 1 the second part disappears, and when y is 0 the first part does.

```anim Log loss for four trains
y = np.array([1, 0, 1, 1]); p = np.array([.8, .3, .6, .9]); g = np.where(y == 1, p, 1 - p); L = -np.log(g)
F("Four trains. 1 means the train was late. The model gave each one a chance of being late.", T("y, p"), P("y", y), P("p", p))
F("Take the chance given to what really happened. Train 2 was on time, so use 1 − 0.3 = 0.7.", T("np.where(y == 1, p, 1 - p)"), P("chance given", g, hl=y == 0))
F("Take minus the logarithm. A small chance gives a large cost.", T("-np.log(given)"), P("cost", L.round(3), hl=L == L.max()))
F("The average cost is the log loss of the model.", T("cost.mean()"), P("log loss", round(L.mean(), 3), mark=True))
```

A number such as 0.299 says little alone. Compare it with a **baseline**, a model that knows no features and always answers with the average share of "yes". Here 3 of 4 trains were late, so the baseline always says 0.75.

```python
import numpy as np
from sklearn.metrics import log_loss
y = np.array([1, 0, 1, 1])
a = np.array([0.8, 0.3, 0.6, 0.9])
def loss(y, p): return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
print("by hand:     ", loss(y, a).round(4))
print("scikit-learn:", round(log_loss(y, a), 4))
print("baseline, always 0.75:", loss(y, np.full(4, 0.75)).round(4))
a[3] = 0.01                  # train 4 was late, but now the model is sure it was on time
print("after one confident error:", loss(y, a).round(4))
```

The model beats the baseline, 0.299 against 0.562. For a balanced yes/no problem, always saying 0.5 costs log(2), about 0.693. If your loss is above the baseline, the features have made things worse.

!def Log loss | The average of −log(chance given to the real answer). It is 0 for perfect and fully certain predictions, and it has no upper limit. Another name is binary cross-entropy.

?check | In a data set, 10% of the parcels are lost. What does the baseline for log loss answer? | "Not lost" with a chance of exactly 0 | A random number for each parcel | 0.5 for every parcel | 0.1 for every parcel | 3 | The baseline uses no features. It gives every row the average share of "yes" in the training data.

---
The last line of the example deserves attention. One train was late, and the model had said 0.01. That single row lifted the loss from 0.299 to 1.424, which is worse than the baseline. **Log loss punishes confident errors very hard.**

```figure The cost explodes when the model is sure and wrong
p = np.linspace(.002, .998, 500); fig, ax = plt.subplots(figsize=(6, 3.1)); ax.plot(p, -np.log(p), color="#2F5BD3", lw=2.4)
for q, t, dx, dy in [(.9, "0.9 costs 0.11", -.02, .45), (.5, "0.5 costs 0.69", .02, .35), (.1, "0.1 costs 2.30", .04, .2), (.01, "0.01 costs 4.61", .04, .1)]:
    ax.scatter(q, -np.log(q), color="#B42318" if q < .2 else "#16171B", s=34, zorder=3); ax.text(q + dx, -np.log(q) + dy, t, fontsize=10, ha="center" if q == .9 else "left")
ax.set_xlabel("chance the model gave to the real answer"); ax.set_ylabel("cost of this row"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 6)
```

Why is this fair? A chance of 0.01 says "this happens once in a hundred cases". If it happens in 20 of 100 such cases, the model has misled everybody who trusted it. A model that answers exactly 0 or 1 and is wrong has an infinite loss. For that reason programs move probabilities a tiny step away from 0 and 1 before they take the logarithm. This is called **clipping**.

!warn Loss and accuracy are different | A model can be right on most rows and still have a bad log loss, because a few errors were very confident. Report both, and look at the rows with the highest cost.

The practical message: when the log loss of a model is bad but most of its answers are right, look for a few very confident errors. They can be wrong labels, or a kind of case that the model never saw in training.

?check | A patient does need urgent care. Which prediction costs the most? | A chance of 0.02 for urgent | A chance of 0.5 for urgent | A chance of 0.4 for urgent | A chance of 0.95 for urgent | 0 | The cost is −log of the chance given to the real answer. −log(0.02) is about 3.9, and −log(0.4) is only about 0.9.

---
Why not use the squared error from lesson 2? It is possible, but it learns badly. Training works by pulling the score in the right direction. The size of the pull is the slope of the loss with respect to the score. Compare the pull for a row whose true answer is 1:

```python
import numpy as np
def sigmoid(z): return 1 / (1 + np.exp(-z))
print("true answer: 1")
for z in [0, -2, -5, -10]:
    p = sigmoid(z)
    squared = 2 * (1 - p) * p * (1 - p)
    print(f"score {z:3}  p {p:.5f}  pull: log loss {1 - p:.3f}, squared error {squared:.5f}")
```

At a score of −10 the model is completely wrong. Log loss pulls with almost full strength, 1.000. The squared error pulls with 0.00009, so the model hardly learns from its worst error. The sigmoid is flat at the ends, and with the squared error this flat part stops the learning.

Log loss has a second advantage. For logistic regression it has the shape of a single bowl, so there is no false valley in which training could get stuck. Mathematicians call this **convex**. Lesson 24 returns to it.

?check | Why is log loss better than squared error for training this model? | It is always a smaller number | It works without any labels | It still pulls strongly when the model is sure and wrong | It needs no logarithm | 2 | With squared error the pull almost disappears for a very wrong score, because the sigmoid is flat there.

!key Log loss | It is the average of −log(chance given to the real answer). Smaller is better. Confident errors cost the most, and a loss means something only next to the baseline.

---
drill | loss

=== learn | Learning the weights
Training means changing b and w until the log loss is as small as possible. Lesson 2 used **gradient descent**: find the slope of the loss, take a small step downhill, repeat. The same method works here, and the slope is surprisingly simple:

!formula Gradient of the log loss | `slope for w = average of (p − y) × x` and `slope for b = average of (p − y)` Here p is the predicted probability, y is the real answer (1 or 0) and x is the value of the feature that belongs to w. The difference p − y is called the error.

This is the same form as for the straight line. Only the way we calculate p has changed, and the 2 is gone, because it came from the square. The long calculation with logarithms and exponentials simplifies to "prediction minus truth".

```anim One learning step with four machines
x = np.array([-2, -1, 1, 2]); y = np.array([0, 1, 0, 1]); sg = lambda z: 1 / (1 + np.exp(-z))
F("Four machines. x is the load compared with normal, y = 1 means a stop. Start with b = 0 and w = 0.", T("b = 0; w = 0"), P("x", x), P("y", y))
F("Every score is 0, so every chance is 0.5. The log loss is 0.693.", T("p = sigmoid(b + w * x)"), P("p", np.full(4, .5)))
F("Error = prediction minus truth. Positive means the chance was too high.", T("error = p - y"), P("error", .5 - y, hl=y == 0))
F("Multiply by the feature and take the average. The average error for b is 0, so b stays.", T("(error * x).mean()"), P("error × x", (.5 - y) * x), O("→"), P("gradient", -.25, hl=True))
F("Step against the gradient, here with learning rate 1. The weight rises from 0 to 0.25.", T("w = 0 - 1 * (-0.25)"), P("w", .25, mark=True))
F("The new chances rise with the load. The log loss falls from 0.693 to 0.650.", T("p = sigmoid(0.25 * x)"), P("p", sg(.25 * x).round(2), hl=np.ones(4, bool)), P("log loss", .65, mark=True))
```

!def Gradient | The list of the slopes of the loss, one for each weight. It points in the direction in which the loss rises fastest, so gradient descent steps the opposite way.

?check | A row has p = 0.9 and the true answer is 0. Its feature value is 2. What does this row add to the gradient of w before averaging? | −0.2 | 0.9 | 1.8 | 2.9, because the chance and the feature value are added for each row | 2 | The error is 0.9 − 0 = 0.9. Multiplied by the feature value 2 it gives 1.8.

---
Never trust a gradient that you wrote yourself until you have checked it. The check is simple: move the weight a tiny bit in each direction and see how much the loss changes. Here are the eight pumps again. We subtract 4.5, the average age, so that the feature is centred.

```python
import numpy as np
x = np.array([1, 2, 3, 4, 5, 6, 7, 8]) - 4.5         # years, centred
y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
def sigmoid(z): return 1 / (1 + np.exp(-z))
def loss(b, w):
    p = sigmoid(b + w * x)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

b, w = 0.0, 0.0
error = sigmoid(b + w * x) - y
print("errors:", error)
print("gradient for b:", error.mean(), "  for w:", (error * x).mean())
tiny = 1e-6
slope = (loss(b, w + tiny) - loss(b, w - tiny)) / (2 * tiny)
print("check by moving w a tiny bit:", round(slope, 4))
```

The formula and the check agree: −0.875. The negative sign means that the loss falls when w goes up. That is correct, because older pumps fail more often.

This **gradient check** finds most errors in training code. Use it once on a small data set, then switch it off, because it is slow.

?check | Your formula gives a gradient of −0.40, and the tiny-step check gives +0.40. What is the most likely reason? | The data set is too small | The learning rate is too high | A sign error, such as y − p instead of p − y | The check is only a rough estimate | 2 | The size agrees and the sign does not. The two numbers should agree to several digits.

---
Now put the step in a loop.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
years = np.array([1, 2, 3, 4, 5, 6, 7, 8])
y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
x = years - years.mean()
b, w = 0.0, 0.0
for step in range(1, 2001):
    p = 1 / (1 + np.exp(-(b + w * x)))
    b -= 0.5 * (p - y).mean()
    w -= 0.5 * ((p - y) * x).mean()
    if step in (1, 10, 100, 2000): print(f"after step {step:4}: w = {w:.3f}")
sk = LogisticRegression(penalty=None).fit(x.reshape(-1, 1), y)
print("scikit-learn:     w =", sk.coef_[0, 0].round(3))
new = np.array([3, 5, 9]) - years.mean()
print("chance of failure at 3, 5 and 9 years:", (1 / (1 + np.exp(-(b + w * new)))).round(3))
```

After 100 steps the weight has stopped moving, and scikit-learn finds the same value, 1.282. Two different programs gave one answer, because the bowl has only one lowest point. The option `penalty=None` tells scikit-learn to do exactly what we did. The last page of this topic explains the penalty that it uses by default.

What does it mean for the farm? A pump of 3 years has a chance of about 13% of failing, a pump of 5 years about 66%, and a pump of 9 years almost 100%. Eight pumps are far too few for a real decision, and 9 years is outside the data. The example is small so that you can check it by hand.

```figure The learning rate decides how the loss falls
yr = np.arange(1, 9) - 4.5; f = np.array([0, 0, 0, 1, 0, 1, 1, 1]); fig, ax = plt.subplots(figsize=(6, 3.1))
for rate, c, t, xy in [(.02, "#8A92A6", "0.02: too slow", (20, 2.1)), (.5, "#2F5BD3", "0.5: good", (20, 2.35)), (25, "#B42318", "25: jumps and does not settle", (20, 2.6))]:
    b = w = 0.; L = []
    for k in range(41):
        p = 1 / (1 + np.exp(-(b + w * yr))); q = np.clip(p, 1e-12, 1 - 1e-12); L.append(-(f * np.log(q) + (1 - f) * np.log(1 - q)).mean()); b -= rate * (p - f).mean(); w -= rate * ((p - f) * yr).mean()
    ax.plot(L, color=c, lw=1.4 if rate == 25 else 2.2); ax.text(*xy, t, color=c, fontsize=10)
ax.set_xlabel("training step"); ax.set_ylabel("log loss"); ax.set_ylim(0, 3)
```

Notice that the smallest rate moves in the right direction but has not arrived after 40 steps, while the largest one keeps jumping over the lowest point.

!def Learning rate | The positive number by which the gradient is multiplied to get the change of the weights in one step of gradient descent. It is chosen before training.

?check | During training the log loss jumps up and down and does not settle. What should you try first? | Remove half of the rows | A smaller learning rate | Many more training steps with the same settings, until it settles by itself | A higher threshold | 1 | Jumps mean that each step goes past the lowest point. Smaller steps, and scaled features, usually solve it.

---
Now a larger data set, with the full routine. A lender wants to know which loans may not be paid back. We split the data first, scale the features inside a pipeline so that nothing leaks from the test rows, and compare with a baseline.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(12)
n = 4000
income = rng.normal(2800, 700, n)             # euros a month
debt = rng.uniform(0, 1.0, n)                 # debt payments / income
late = rng.binomial(4, 0.15, n)               # late payments last year
z = -3.4 - 0.0006 * (income - 2800) + 2.5 * debt + 0.9 * late
unpaid = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
X = np.column_stack([income, debt, late])
X_tr, X_te, y_tr, y_te = train_test_split(
    X, unpaid, test_size=0.25, random_state=0, stratify=unpaid)

model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]
print("share that did not pay back:", y_tr.mean().round(3))
base = np.full(len(y_te), y_tr.mean())        # everybody gets the average chance
print("log loss: baseline", round(log_loss(y_te, base), 3), " model", round(log_loss(y_te, p), 3))
right = model.score(X_te, y_te)
print("accuracy: baseline", round((y_te == 0).mean(), 3), " model", round(right, 3))
print("weights (scaled features):", model[-1].coef_[0].round(2))
print("rounds needed:", model[-1].n_iter_[0])
```

Read it in this order:

1. **Baseline first.** About 21% did not pay back. Giving everybody this chance costs 0.517, and the model costs 0.439. The features help.
2. **Accuracy hides the gain.** It rises only from 0.788 to 0.807, because most people pay back anyway. Lesson 4 explains which measures to use instead.
3. **Weights.** They belong to scaled features. A higher income lowers the score, while more debt and more late payments raise it.

Settings that matter at work:

- **Scale the features.** Training needs fewer steps, and the penalty treats all features equally. Lesson 5 covers this.
- **max_iter** is the largest number of rounds, 100 by default. If you see a warning about convergence, scale first, and raise this number second.
- **solver** is the method that finds the weights. The default, `lbfgs`, is right for most data. `saga` suits very large data and lasso penalties.

The model stores one weight per feature, so it is tiny, and a prediction is one weighted sum. The time per training round grows with rows × features. The data is invented, and a real lending model also needs legal and fairness checks (Data Science lesson 18).

?check | scikit-learn warns that the model did not converge. What is the best first step? | Scale the features | Ignore it, since the predictions of a model that did not converge are always the same | Remove the test data | Lower max_iter | 0 | Features on very different scales make the bowl long and narrow, so the solver needs many rounds. Scaling usually removes the warning.

---
Can weights become too large? Yes. If a feature separates the two groups perfectly in a small data set, a steeper curve always lowers the training loss, so the weight grows without end. With many features and few rows this happens easily, and the model becomes very sure for no good reason.

**Regularisation** adds a cost for large weights. The usual form in scikit-learn is the L2 penalty:

!formula Log loss with an L2 penalty | `total = C × (sum of the log loss of all rows) + ½ × (sum of the squared weights)` Here C is a positive number that you choose. The intercept is not part of the penalty. Training looks for the weights with the smallest total.

C sits in front of the data part, so **a small C means a strong penalty**. The default is C = 1.

!warn The hidden default | `LogisticRegression()` always uses a penalty unless you switch it off with `penalty=None`. If your own weights do not agree with scikit-learn, check this first. This course uses scikit-learn 1.6. In version 1.10, `penalty` is gone and `C` is being replaced by `alpha` = 1 / C; there, `alpha=0` means no penalty.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
rng = np.random.default_rng(5)
X = rng.normal(size=(1100, 30))               # 30 facts about gym members, already scaled
z = 1.0 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]     # only three of them matter
y = (rng.random(1100) < 1 / (1 + np.exp(-z))).astype(int)
X_tr, y_tr, X_te, y_te = X[:100], y[:100], X[100:], y[100:]
print("     C   biggest weight   train loss   test loss")
for C in [0.001, 0.01, 0.1, 1, 10, 1000]:
    m = LogisticRegression(C=C, max_iter=2000).fit(X_tr, y_tr)
    tr = log_loss(y_tr, m.predict_proba(X_tr)[:, 1])
    te = log_loss(y_te, m.predict_proba(X_te)[:, 1])
    print(f"{C:6}   {abs(m.coef_).max():14.2f}   {tr:10.3f}   {te:9.3f}")
```

Only three of the 30 facts matter here, and there are only 100 members to learn from. The training loss gets better all the way down. The loss on new members is best at **C = 0.1**. At C = 1, the default, it is **0.751**, worse than saying 0.5 for everybody, which costs 0.693. The biggest weights show why: the model believed in chance patterns.

In this table we looked at the new members for every C, only to show the pattern. In real work you choose C on separate validation data or with cross-validation, for example with `LogisticRegressionCV`. Lesson 6 explains the method and also the lasso penalty.

!def Regularisation | Adding a penalty for large weights to the training loss, in order to reduce overfitting. With the L2 penalty it is the sum of the squared weights. In scikit-learn, C is the inverse of its strength.

?check | You have 80 rows and 40 features. The training loss is very low and the loss on new data is high. What should you change? | Raise C, so that the model can follow the training rows more closely than before | Lower C | Train for more steps | Set penalty=None | 1 | A smaller C is a stronger penalty. It shrinks the weights, so the model is less sure about chance patterns.

!real Sports clubs | A gym can estimate each month which members may cancel, and call a few of them. With 30 facts and only 100 past members, a strong penalty matters more than one more feature.

!key Training | Gradient = average of (p − y) × feature. Scale the features, use a sensible learning rate, and check the result against a baseline on new rows. With few rows and many features, lower C.

---
drill | learn

=== boundary | From probability to decision
The model gives a probability. Somebody must still act or not act. The value at which you act is the **threshold**. scikit-learn's `predict` uses 0.5, but nothing in your problem says that 0.5 is right.

Think about costs. A factory can inspect a machine part for 40 euros. If it does not inspect and the part fails, the breakdown costs 400 euros. We assume that an inspection always prevents the breakdown. Without inspection, the expected cost is p × 400. So inspection pays off when p × 400 is larger than 40:

!formula Threshold from costs | `threshold = cost of acting ÷ cost of a missed case` Here it is 40 / 400 = 0.1. The formula assumes that acting always prevents the loss, and that its cost is the same whether the case was positive or not.

```python
import numpy as np
rng = np.random.default_rng(21)
p = rng.beta(1, 9, 5000)                      # honest chances that a machine part fails
fails = rng.random(5000) < p
check, breakdown = 40, 400                    # euros: one inspection, one breakdown
print("break-even threshold:", check / breakdown)
for t in [0.5, 0.2, 0.1, 0.05, 0.0]:
    inspect = p >= t
    broken = (fails & ~inspect).sum()
    cost = inspect.sum() * check + broken * breakdown
    print(f"inspect if p >= {t:4}: {inspect.sum():4} inspections,", end=" ")
    print(f"{broken:3} breakdowns, {cost:7,} euros")
```

The threshold of **0.1** gives the lowest cost, **127,760 euros**. With 0.5 the factory saves on inspections and pays for 496 breakdowns. Inspecting every part costs even more: 200,000 euros.

This rule needs honest probabilities. If the model says 0.1 and the true share is 0.3, the rule gives the wrong answer. Lesson 15 shows how to check this, and lesson 4 shows how to choose a threshold from validation data.

!real Factories | A maintenance team can use a low threshold for a cheap check of an expensive machine, and a high threshold for a check that stops the whole line. The model is the same, only the costs differ.

!def Threshold | The probability from which a case is treated as positive. Cases at or above it lead to the action. A good value follows from the costs of the two kinds of error.

?check | A reminder message costs 1 euro. A missed visit costs 50 euros, and a reminder prevents it. Above which chance does a message pay off? | 0.50, because only then is a missed visit more likely than a kept one | 0.98 | 0.02 | 0.20 | 2 | Act when p × 50 is larger than 1, so when p is larger than 1 / 50 = 0.02.

---
With two features you can draw the model as a map. The **decision boundary** is the set of points where the chance equals the threshold. For a threshold of 0.5 it is where the score is 0:

b + w₁ × x₁ + w₂ × x₂ = 0

That is the equation of a **straight line**. Take a courier model with the score −6 + 0.4 × km + 1.0 × stops. For a trip of 5 km the score is −4 + stops, so 4 stops give even chances. For a trip of 10 km, 2 stops are enough. Join these points and you have the boundary.

If you change the threshold, the line does not turn. It moves to a **parallel** line. For a threshold of 0.8 the score must be log(0.8 / 0.2) = 1.39 instead of 0.

```figure One model, three thresholds: the boundary moves but does not turn
rng = np.random.default_rng(6); km = rng.uniform(0, 15, 170); st = rng.uniform(0, 8, 170); z = -6 + .4 * km + st; late = rng.random(170) < 1 / (1 + np.exp(-z))
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.scatter(km[~late], st[~late], s=16, color="#B9BDC7", label="on time"); ax.scatter(km[late], st[late], s=16, color="#16171B", label="late")
for t, c in [(.2, "#1F8A4F"), (.5, "#2F5BD3"), (.8, "#B42318")]:
    s = np.log(t / (1 - t)) + 6; e = min(15, s / .4); ax.plot([0, e], [s, s - .4 * e], color=c, lw=2.2); ax.text(e + .15, s - .4 * e + .25, f"{t}", color=c, fontsize=11, weight="bold", bbox=dict(fc="white", ec="none", alpha=.9, pad=1))
ax.set_ylim(0, 8.3); ax.set_xlim(0, 16.6); ax.set_yticks([0, 2, 4, 6, 8]); ax.set_xlabel("distance (km)"); ax.set_ylabel("stops"); ax.legend(fontsize=10, loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
```

With three features the boundary is a flat surface, and the same rule holds for more. That is why logistic regression is called a **linear classifier**.

!def Decision boundary | The set of points in the feature space where the predicted probability is equal to the threshold, so that the decision changes from one class to the other.

?check | The score is −10 + 2 × hours + 1 × trips. For 3 hours, how many trips give a chance of 0.5? | 4 | 5 | 16, because the hours and the intercept are added without their signs | 10 | 0 | The score is −10 + 6 + trips. It is 0 when trips = 4.

---
What if the real pattern is not a straight line? Seedlings in a greenhouse die when it is too cold **and** when it is too hot. No single cut on temperature can describe this. But the model is only linear in the features **you give it**. Add the square of the temperature as a new feature:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(8)
temp = rng.uniform(5, 40, 1200)               # greenhouse temperature
z = 4 - 0.05 * (temp - 22) ** 2               # seedlings like the middle
alive = (rng.random(1200) < 1 / (1 + np.exp(-z))).astype(int)
t = (temp - 22) / 10                          # centred and scaled
line, curve = t.reshape(-1, 1), np.column_stack([t, t ** 2])
print("baseline, always alive:", alive[800:].mean().round(3))
for name, X in [("temperature only", line), ("with its square", curve)]:
    m = LogisticRegression().fit(X[:800], alive[:800])
    right = m.score(X[800:], alive[800:])
    print(f"{name:22}: {right:.3f}  weights", m.coef_[0].round(2))
c, b = m.coef_[0], m.intercept_[0]
print("even chances at", (22 + 10 * np.sort(np.roots([c[1], c[0], b]))).round(1), "degrees")
```

With temperature only, the model is hardly better than "always alive": 0.588 against 0.568. With the square it reaches 0.910. The negative weight of the square means that the chance falls on both sides of the middle. The two even points, 13.0 and 31.2 degrees, tell the grower where the danger starts in this invented greenhouse.

```figure Without squares the model finds no boundary, with squares it finds a closed one
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(3); T_ = rng.uniform(5, 40, 260); H = rng.uniform(20, 100, 260); a = (T_ - 22) / 10; h = (H - 60) / 20; al = rng.random(260) < 1 / (1 + np.exp(-(3.4 - 3 * a ** 2 - 2 * h ** 2)))
G, K = np.meshgrid(np.linspace(5, 40, 120), np.linspace(20, 100, 120)); ga, gh = (G.ravel() - 22) / 10, (K.ravel() - 60) / 20; fig, ax = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True)
for A, fs, t in zip(ax, [lambda a, h: np.column_stack([a, h]), lambda a, h: np.column_stack([a, h, a ** 2, h ** 2])], ["two features", "with their squares"]):
    m = LogisticRegression().fit(fs(a, h), al); Z = m.predict_proba(fs(ga, gh))[:, 1].reshape(G.shape); A.contourf(G, K, Z, levels=[0, .5, 1], colors=["white", "#EAF0FF"]); A.contour(G, K, Z, levels=[.5], colors="#2F5BD3", linewidths=2.2)
    A.scatter(T_[al], H[al], s=11, color="#1F8A4F", label="alive"); A.scatter(T_[~al], H[~al], s=11, color="#8A92A6", label="dead"); A.set_title(f"{t}: {m.score(fs(a, h), al):.0%} of these right", fontsize=11)
    if Z.max() < .5: A.text(22.5, 60, "no boundary:\nalways \"dead\"", ha="center", va="center", fontsize=11, bbox=dict(fc="white", ec="#B42318")); A.set_xlabel("temperature (°C)")
ax[0].set_ylabel("humidity (%)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(.5, -.14))
```

Products of two features work in the same way, as in lesson 2. But each new feature is one more weight to learn, so add those that make sense in the real world, and keep the penalty on. If you need many of them, a tree-based model (lessons 10 to 12) is often the better choice.

?check | Sleep of 5 hours and of 11 hours both go with more injuries, and 8 hours with few. How can logistic regression learn this? | It cannot, because a sigmoid can only go up or only go down for every possible feature | Add the square of the sleep hours as a feature | Use a lower threshold | Remove the players with 8 hours | 1 | The model is linear in its features. With hours and hours squared, the chance can fall and then rise again.

---
The weights can also answer the question "what goes with a higher chance?" A weight w adds w to the log odds for each extra unit. So it **multiplies the odds by eʷ**. This number is the **odds ratio**. The next example uses invented data about falls among people from 65 to 94 years old. It teaches how to read the numbers and gives no medical advice.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(17)
n = 6000
age = rng.integers(65, 95, n)
fell = rng.binomial(1, 0.25, n)               # fell in the past year: yes or no
z = -3 + 0.06 * (age - 75) + 1.1 * fell
y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
m = LogisticRegression(penalty=None).fit(np.column_stack([age - 75, fell]), y)
w_age, w_fell = m.coef_[0]
print("odds ratio, one more year: ", np.exp(w_age).round(2))
print("odds ratio, ten more years:", np.exp(10 * w_age).round(2))
print("odds ratio, earlier fall:  ", np.exp(w_fell).round(2))
for a in [75, 90]:
    p0, p1 = m.predict_proba([[a - 75, 0], [a - 75, 1]])[:, 1]
    print(f"age {a}: {p0:.0%} without an earlier fall, {p1:.0%} with one: x {p1 / p0:.1f}")
```

Read them in full sentences. "For people with the same history, each extra year of age multiplies the odds of a fall by 1.06." Ten years multiply them by 1.84, which is 1.06 used ten times (with more decimals), not 10 × 6% = 60%. "For the same age, an earlier fall goes with about 3 times the odds."

!warn Odds ratio is not "times as likely" | An odds ratio of 3 means 3 times the odds, not 3 times the chance. The two are close when the event is rare, and they move apart as it becomes more common.

The last two lines show the difference. At age 75, the chance goes from 5% to 14%, which is **2.8** times. At age 90 it goes from 11% to 28%, only **2.5** times. The odds ratio is the same for everyone, and the change in the chance is not. When you talk to people who are not analysts, show them two example cases with their chances.

Three more rules:

- An odds ratio of 1 means no link, above 1 means higher odds, and below 1 means lower odds.
- The size depends on the unit. Compare weights only after scaling.
- The weights show what goes together, not what causes what. Data Science lessons 11 and 17 explain why. A penalty also pulls the ratios towards 1, so the example uses `penalty=None`.

!def Odds ratio | The number eʷ. It says by how much the odds are multiplied when a feature goes up by one unit and the other features stay the same.

?check | A feature has the weight 0.69, and e to the power 0.69 is about 2. What does it mean? | The chance always doubles with each unit | The chance rises by 69 percentage points for every unit of the feature | The odds double with each unit | The feature causes the outcome in two cases out of three | 2 | The weight works on the odds. How far the chance itself moves depends on where it starts.

!key Decisions | Choose the threshold from the costs, not from habit. In two dimensions the boundary is a straight line, and squares or products of features can bend it. A weight w multiplies the odds by eʷ for one more unit.

---
drill | boundary

=== classes | More than two classes
A city asks how people will travel to a new office: by bike, by bus or by car. That is three classes, and the sigmoid knows only two. The simplest solution is **one-vs-rest**: train one yes/no model for each class. "Bike or not?" "Bus or not?" "Car or not?" Then take the class with the highest chance.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(4)
n = 900
km, rain = rng.uniform(0.5, 12, n), rng.uniform(0, 10, n)
S = np.column_stack([4 - 0.9 * km - 0.4 * rain, 0.5 - 0.1 * km + 0.1 * rain,
                     -2.5 + 0.4 * km + 0.1 * rain])
way = (S + rng.gumbel(size=(n, 3))).argmax(axis=1)              # 0 bike, 1 bus, 2 car
X = np.column_stack([km, rain])
models = [LogisticRegression().fit(X[:600], way[:600] == k) for k in range(3)]
P = np.column_stack([m.predict_proba(X[600:])[:, 1] for m in models])
print("first new trip, km and rain:", X[600].round(1))
print("bike, bus, car:", P[0].round(2), " sum:", P[0].sum().round(2))
print("smallest and largest sum:", P.sum(axis=1).min().round(2), P.sum(axis=1).max().round(2))
print("right answers:", (P.argmax(axis=1) == way[600:]).mean().round(3))
print("baseline, always car:", (way[600:] == 2).mean().round(3))
```

The first new trip is short, 1.4 km, but very wet, with 9.6 mm of rain. The bus model is the surest, so the answer is "bus". Over all new trips 73% of the answers are right, against 50% for always saying "car".

But look at the sums. The three chances add up to 0.90 for this trip, and between 0.79 and 1.61 for others. The three models never spoke to each other. For a single answer this is often good enough. For probabilities that you want to use, it is not.

!def One-vs-rest | A method that uses K binary models for K classes. Each model separates one class from all the others, and the class with the highest score or probability is predicted.

?check | You use one-vs-rest for 5 kinds of support message. How many yes/no models do you train? | 1 | 10, because every pair of kinds needs its own model | 4 | 5 | 3 | One model for each class: this kind against all the others.

---
The better way is one model with **one score per class**. The **softmax** function turns the scores into probabilities that always add up to 1:

1. Calculate e to the power of each score. Now every number is positive.
2. Divide each one by their sum.

```anim Softmax: three scores become three probabilities
z = np.array([2., 1., -1.]); e = np.exp(z); p = e / e.sum(); C = ["bike", "bus", "car"]; D = lambda v, n: pd.DataFrame([v], columns=C, index=[n])
F("One score for each way to travel. Scores can be negative and do not add up to anything.", T("scores"), P("scores", D(z, "z")))
F("Calculate e to the power of each score. All numbers are now positive, and the order stays the same.", T("np.exp(scores)"), P("e^z", D(e.round(2), "e^z"), hl=np.ones((1, 3), bool)))
F("Add them up.", T("np.exp(scores).sum()"), P("e^z", D(e.round(2), "e^z")), O("→"), P("sum", round(e.sum(), 2), hl=True))
F("Divide each by the sum. These are probabilities.", T("e / e.sum()"), P("p", D(p.round(2), "p"), mark=np.ones((1, 3), bool)))
F("If the person really took the bike, the cost is −log(0.71) = 0.35.", T("-np.log(p[0])"), P("p", D(p.round(2), "p"), hl=np.array([[1, 0, 0]], bool)), O("→"), P("cost", round(-np.log(p[0]), 2), mark=True))
```

```python
import numpy as np
def softmax(z):
    e = np.exp(z - z.max())            # subtracting the largest score keeps numbers small
    return e / e.sum()
scores = np.array([2.0, 1.0, -1.0])           # bike, bus, car
print("softmax:             ", softmax(scores).round(3))
print("all scores plus 1000:", softmax(scores + 1000).round(3))
two = softmax(np.array([1.5, 0.0]))
print("two classes:         ", two.round(3), " sigmoid(1.5):", round(1 / (1 + np.exp(-1.5)), 3))
print("loss if the answer was bike:", -np.log(softmax(scores)[0]).round(3))
print("loss if the answer was car: ", -np.log(softmax(scores)[2]).round(3))
```

!formula Softmax | `pₖ = e^(zₖ) ÷ (sum of e^(z) over all classes)` Here zₖ is the score of class k, and pₖ is its probability. All the probabilities add up to 1.

Three facts are worth remembering. Only the **differences** between scores matter: 1,000 more on each score changes nothing. With two classes softmax gives the same result as the sigmoid, so it is the same model for more classes. And the largest score is subtracted first, because e to the power 1,000 is too large for the computer.

!def Softmax | A function that turns a list of scores into probabilities: e to the power of each score, divided by the sum of all of them. The results are positive and add up to 1.

?check | All three scores of a customer rise by 5. What happens to the softmax probabilities? | They stay the same | They all rise | They become equal | The largest one becomes 1 | 0 | Every e to the power z is multiplied by the same number, and it cancels in the division.

---
The loss is the same idea as before: **−log of the chance given to the real class**, averaged over the rows. For several classes it is called **cross-entropy**. The chances of the other classes do not appear in the formula, but they matter: all chances add up to 1, so a high chance for a wrong class leaves less for the right one.

The gradient also keeps its form. Write the true class as a row of zeros with a single 1, for example [0, 1, 0] for the bus. Then the error is again p − y, now with one column per class.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(4)
n = 900
km, rain = rng.uniform(0.5, 12, n), rng.uniform(0, 10, n)
S = np.column_stack([4 - 0.9 * km - 0.4 * rain, 0.5 - 0.1 * km + 0.1 * rain,
                     -2.5 + 0.4 * km + 0.1 * rain])
way = (S + rng.gumbel(size=(n, 3))).argmax(axis=1).astype(int)  # 0 bike, 1 bus, 2 car
Z = (np.column_stack([km, rain]) - [6, 5]) / 3
A = np.column_stack([np.ones(n), Z])          # a column of ones for the intercepts
Y = np.eye(3)[way]                            # one column per class: 1 for the true class
W = np.zeros((3, 3))
for step in range(1500):
    E = np.exp(A[:600] @ W); P = E / E.sum(axis=1, keepdims=True)
    W -= 0.5 * A[:600].T @ (P - Y[:600]) / 600
sk = LogisticRegression(penalty=None).fit(Z[:600], way[:600])
mine, theirs = (A[600:] @ W).argmax(axis=1), sk.predict(Z[600:])
Q = sk.predict_proba(Z[600:])
print("weights for km, by hand:     ", W[1].round(2))
print("weights for km, scikit-learn:", sk.coef_[:, 0].round(2))
real = way[600:]
print("same answer on", (mine == theirs).sum(), "of 300 new trips")
print("correct:", (theirs == real).mean().round(3), " baseline, always car:", (real == 2).mean().round(3))
shares = Y[:600].mean(axis=0)                 # baseline: how common each class is
print("log loss:", -np.log(Q[np.arange(300), real]).mean().round(3),
      " baseline:", -np.log(shares[real]).mean().round(3))
for k, name in enumerate(["bike", "bus", "car"]):
    print(f"{name:4}: {(real == k).sum():3} real trips, {((theirs == k) & (real == k)).sum():3} found")
```

Our loop of a few lines and scikit-learn give nearly the same weights, and the same answer for all 300 new trips. `LogisticRegression` uses softmax by default when it sees more than two classes. For one-vs-rest, wrap it in `OneVsRestClassifier`.

The log loss is 0.615 against 0.963 for the baseline, which gives every trip the shares from the training data. Before you decide anything, look at **each class**: the model finds **122 of 151** car trips, but only **21 of 34** bike trips. If the question is "how many bicycle stands do we need?", the total of 74% right is the wrong number to report.

!def Cross-entropy | The average of −log(probability given to the true class). With two classes it is the log loss.

?check | The true class is "bus". Model A gives bike 0.2, bus 0.5, car 0.3. Model B gives bike 0.0, bus 0.5, car 0.5. Which has the lower cross-entropy for this row? | Model A, because it spreads the rest of the chance over the two wrong classes | Model B | They are equal | It needs the scores | 2 | Only the chance of the true class counts, and it is 0.5 in both.

---
On a map, softmax draws a straight boundary between each pair of classes. The regions meet, and every point belongs to exactly one of them.

```figure Three classes, three regions with straight edges
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(4); n = 900; km, rain = rng.uniform(.5, 12, n), rng.uniform(0, 10, n); S = np.column_stack([4 - .9 * km - .4 * rain, .5 - .1 * km + .1 * rain, -2.5 + .4 * km + .1 * rain]); way = (S + rng.gumbel(size=(n, 3))).argmax(1)
X = np.column_stack([km, rain]); m = LogisticRegression().fit(X[:600], way[:600]); G, K = np.meshgrid(np.linspace(.5, 12, 240), np.linspace(0, 10, 240)); R = m.predict(np.column_stack([G.ravel(), K.ravel()])).reshape(G.shape)
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.contourf(G, K, R, levels=[-.5, .5, 1.5, 2.5], colors=["#DDF0E4", "#EAF0FF", "#ECEDF0"])
for k, c in enumerate(["#1F8A4F", "#2F5BD3", "#16171B"]): q = way[600:] == k; ax.scatter(km[600:][q], rain[600:][q], s=13, color=c)
for x, y, t, c in [(1.5, 1.2, "bike", "#1F8A4F"), (3.6, 8.7, "bus", "#2F5BD3"), (10.2, 5, "car", "#16171B")]: ax.text(x, y, t, fontsize=13, weight="bold", color=c, ha="center", bbox=dict(fc="white", ec="none", alpha=.85, pad=2))
ax.set_xlabel("distance (km)"); ax.set_ylabel("rain (mm)"); ax.set_xlim(.5, 12); ax.set_ylim(0, 10)
```

Notice that the colours mix, most of all near the edges. The boundary shows the most likely class, not a certain one.

Before you use softmax, look at your classes:

| Your classes | Example | Use |
|---|---|---|
| exactly one is true | bike, bus or car | softmax |
| several can be true | a message about "price" and "delivery" | one yes/no model per label |
| they have an order | low, medium, high risk | softmax works, but it does not know the order |

And when is logistic regression the right choice at all?

- **It wins** when the data is small or medium, when the features have mostly steady effects, when people must understand the weights, or when answers must be very fast. It is also the baseline that a more complex model has to beat.
- **It loses** when the effects depend on each other in many ways, or when the raw data is images or sound. Then trees or neural networks usually find patterns that you would have to build by hand.

?check | A film can be "funny", "sad" and "for children" at the same time. Which model fits? | Softmax over the three labels | One yes/no model for each label | Softmax with a lower threshold | A straight line | 1 | Softmax forces the chances to add up to 1, as if only one label could be true. Here several can be true together.

!real Online shops | A shop can send each customer message to one of several teams, such as payment, delivery or returns. Softmax gives a chance for each team, and messages with no clear winner can go to a person.

!key Several classes | Softmax turns one score per class into probabilities that add up to 1. The loss is −log(chance of the true class). Report the result for each class, not only the total.

---
drill | classes

=== mistakes | Mistakes to watch for
- **Using a straight line for a yes/no outcome.** Bend the score with the sigmoid.
- **Reading the score as a probability.** A score of 0 means 50%, not 0%.
- **Forgetting the baseline.** Compare the log loss with the loss of always saying the average share.
- **Celebrating accuracy when one class is rare.** "Always no" can look very good.
- **Taking 0.5 as the threshold without thinking.** Use the costs of acting and of missing a case.
- **Not scaling the features.** Training is slow, and the penalty is unfair.
- **Turning C the wrong way.** A smaller C is a stronger penalty.
- **Forgetting that scikit-learn regularises by default.** Use `penalty=None` when you want plain weights.
- **Saying "3 times as likely" for an odds ratio of 3.** It is 3 times the odds.
- **Saying "causes" when a weight is large.** Say "goes with".
- **Expecting a curve from raw features.** Add squares or products, or use another model.
- **Using softmax when several labels can be true.** Train one yes/no model per label.

=== summary | Summary
| Idea | Remember |
|---|---|
| score | z = b + sum of weight × feature; any number |
| sigmoid | p = 1 / (1 + e⁻ᶻ); score 0 gives 0.5 |
| odds, log odds | p / (1 − p); its logarithm is the score |
| likelihood | the chance the model gave to what happened |
| log loss | average of −log(that chance); confident errors cost most |
| baseline | always answer with the average share |
| gradient | average of (p − y) × feature |
| C | small C = strong penalty = smaller weights |
| threshold | cost of acting ÷ cost of a missed case |
| decision boundary | where the score equals the log odds of the threshold; a straight line |
| curves | add squares and products as features |
| odds ratio | eʷ: the factor on the odds for one more unit |
| softmax | e to the power of each score ÷ their sum |
| cross-entropy | −log(chance of the true class), averaged |

**Interview questions.** *Why is it called regression if it classifies?* It fits a straight line to the log odds, and a class appears only when you add a threshold. *Why log loss and not squared error?* It comes from maximum likelihood, it has a single lowest point for this model, and it still pulls strongly when a prediction is sure and wrong. *What does a weight of 0.7 mean?* One more unit multiplies the odds by e to the power 0.7, about 2, with the other features held still. *What does C do?* It is the inverse of the penalty: a smaller C shrinks the weights more. *Can logistic regression learn a curved boundary?* Yes, if you give it squares, products or other new features. *How do you choose the threshold?* From the costs of the two errors, and I check it on validation data. *What is the difference between softmax and one-vs-rest?* Softmax trains all the classes together and its chances add up to 1; one-vs-rest trains a separate model for each class. *What happens if the classes are perfectly separated?* Without a penalty the weights grow without end, so I keep regularisation on.

---
**Exam practice.** Write your own answer first. Then open the model answer and compare.

?write | Define the odds of an event, and calculate them for a probability of 0.8. (short) | The odds are the probability that the event happens divided by the probability that it does not: p / (1 − p). For p = 0.8 the odds are 0.8 / 0.2 = 4, often written as 4 to 1.

?write | A model has b = −3 and w = 0.5. Calculate the score and the probability for x = 6, and say what the result means. (short) | The score is z = −3 + 0.5 × 6 = 0. The probability is 1 / (1 + e⁰) = 1 / 2 = 0.5. The point x = 6 is the even point of the model: "yes" and "no" are equally likely there.

?write | Why must a log loss be compared with a baseline? (short) | The value alone does not say if the features helped, because it depends on how common the two answers are. The baseline gives every row the average share of "yes" from the training data. Only a loss below the baseline, on data that was not used for training, shows that the model learned something useful.

?write | What is the difference between one-vs-rest and softmax regression? (short) | One-vs-rest trains a separate yes/no model for each class, so the chances need not add up to 1. Softmax regression trains one score per class together, and turns all the scores into probabilities that always add up to 1. Softmax fits when exactly one class is true. Separate yes/no models fit when several labels can be true together.

?write | Explain how logistic regression is trained with gradient descent. Give the loss, the gradient and one full step for the data x = [−1, 1], y = [0, 1], starting from b = 0 and w = 0 with learning rate 1. (long) | The loss is the log loss: minus the average of y × log(p) + (1 − y) × log(1 − p). It is the negative logarithm of the likelihood, divided by the number of rows. The gradient for w is the average of (p − y) × x, and for b the average of p − y. At the start all scores are 0, so p = [0.5, 0.5]. The errors are [0.5, −0.5]. The gradient for b is 0. The gradient for w is (0.5 × (−1) + (−0.5) × 1) / 2 = −0.5. The step is w = 0 − 1 × (−0.5) = 0.5, and b stays 0. The new chances are about 0.38 and 0.62, so both rows moved towards their real answers. The step is repeated until the loss stops falling. The loss is convex, so there is no false lowest point, but the learning rate must not be too large.

?write | A clinic has a model that gives the chance of a missed visit. A call costs 2 euros and a missed visit costs 40 euros. Explain how to turn the chances into decisions, and name three things to check before the clinic uses the model. (long) | Without a call, the expected cost of a visit is p × 40. A call pays off when this is larger than 2, so the threshold is 2 / 40 = 0.05. This assumes that a call always prevents the missed visit. If it works only half of the time, it saves only p × 20, and the threshold rises to 0.10. If there are fewer calls than patients above the threshold, call those with the highest chances first. Checks: first, the log loss on new visits must be lower than the baseline that gives everybody the average share. Second, the probabilities must be honest: of the visits with a chance near 0.2, about one in five should be missed. Third, the model should work for the different groups of patients, because a good total can hide a group that is treated badly. The clinic should also measure whether the calls really reduce missed visits.

---
**Sources and further reading.** The main formulas and definitions in this lesson were checked against these pages.

- Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, chapter 4, draft of August 2026, Stanford University: sigmoid, log odds, log loss, the gradient, regularisation and softmax. [Read the chapter](https://web.stanford.edu/~jurafsky/slp3/4.pdf)
- *Dive into Deep Learning*, section "Softmax Regression": softmax, cross-entropy and why adding the same number to all scores changes nothing. [Read the section](https://d2l.ai/chapter_linear-classification/softmax-regression.html)
- scikit-learn 1.6 user guide, Linear Models, section on logistic regression: the exact loss, the penalties and the solvers. [Read the guide](https://scikit-learn.org/1.6/modules/linear_model.html)
- scikit-learn 1.6 reference, `LogisticRegression`: the default values of C, penalty, solver and max_iter. [Read the reference](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html)
- UCLA Office of Advanced Research Computing, Statistical Methods and Data Analytics: what happens when a feature separates the two groups perfectly. [Read the page](https://stats.oarc.ucla.edu/other/mult-pkg/faq/general/faqwhat-is-complete-or-quasi-complete-separation-in-logistic-regression-and-what-are-some-strategies-to-deal-with-the-issue/)

**A research paper to read.** Huw Davies, Iain Crombie and Manouche Tavakoli, *When can odds ratios mislead?*, BMJ, 1998, volume 316, pages 989 to 991. It is a published article in a medical journal, not a preprint. [Read the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC1112884)

- **Why it matters:** medical reports often give odds ratios, and readers take them for "times as likely". The authors show when this error is small and when it is large.
- **Three words to know first:** *risk* is the probability of the event. *Relative risk* is the risk in one group divided by the risk in the other. *Initial risk* is the risk in the comparison group.
- **How to read it:** start with the summary points. Then follow the table that turns risks into odds, and check two rows yourself with p / (1 − p). Next, look at the two figures: they show that the gap grows with the initial risk. Finish with the stroke example, and leave the appendix for a second reading.

=== exam | Logistic regression exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a triage score for a clinic phone line
A clinic's phone line gets more calls than its nurses can answer at once. **Triage** means deciding who is called back first. You will build a score that learns from old calls and puts new calls in order. This project teaches methods only. It is not medical advice, the data is invented, and a real triage tool needs doctors, testing and legal approval.

Use only NumPy. `X` is a list of rows or a 2-D array, with one column per feature and no column of ones. `y` holds 1 for a call that was urgent and 0 for one that was not. A weight list `w` starts with the intercept, followed by one weight per column.

1. `fit(X, y, rate=0.1, steps=2000)`: first scale every column as in lesson 2: subtract its mean and divide by its standard deviation (divide by n; if it is 0, use 1). Real columns such as age need this, or the steps jump around and never settle. Then start with all weights at 0. In every step calculate the chances with the present weights, and subtract `rate` × the average of (p − y) × feature from **all** the weights together (for the intercept the feature is 1). At the end, change the weights back to real units: divide each weight by the standard deviation of its column, and subtract the sum of (new weight × column mean) from the intercept. Return the list of weights, rounded to 3 at the very end.
2. `chance(X, w)`: the list of probabilities, one per row, each rounded to 3.
3. `log_loss(y, p)`: the average log loss, rounded to 4. First limit every probability to the range from 1e-15 to 1 − 1e-15, so that 0 and 1 give a large number and not an error.
4. `limit(call_cost, miss_cost)`: the threshold, cost of a call back ÷ cost of a missed urgent call, rounded to 3. If the result is above 1, return 1.0.
5. `queue(names, p, limit, slots)`: the names of the callers whose probability is at least `limit`, highest probability first, ties by name in alphabetical order, and at most `slots` names. `p` is a list in the same order as `names`. Return a list, which can be empty.
6. `odds_ratios(cols, w, units=None)`: a dictionary from each column name to its odds ratio, rounded to 2, without the intercept. `units` is a dictionary from a column name to a number of units, for example `{"age": 10}` for the odds ratio of ten more years. Columns that are not in `units`, or all columns if it is `None`, use 1 unit.

project | triage
