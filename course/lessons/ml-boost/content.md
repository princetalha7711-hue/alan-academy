=== why | When will the parcel arrive?
A courier company promises an arrival time for every delivery. The first plan was a straight line on distance and stops. But in the late afternoon the promises were far too short for the long trips.

The planner says: "Our formula makes the **same mistakes** every day. Can we not learn from the mistakes?" Yes: build a simple model, train the next model on its errors, and repeat.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
X_tr, y_tr = deliveries(1200, 1)
X_te, y_te = deliveries(2000, 2)     # later deliveries, not used in training

def miss(pred): return round(abs(y_te - pred).mean(), 2)
print("mean of the training data:", miss(y_tr.mean()))
for name, m in [("straight line:            ", LinearRegression()),
                ("one tree:                 ",
                 DecisionTreeRegressor(min_samples_leaf=10, random_state=0)),
                ("100 small trees, boosted: ", GradientBoostingRegressor(random_state=0))]:
    print(name, miss(m.fit(X_tr, y_tr).predict(X_te)))
```

The data is invented. Its columns are distance, stops before this one, hour of the day, and rain (0 or 1). The noise that we added has an average size of about 4 minutes, so no model can do much better than 4. One hundred small trees, each trained on the errors of the trees before it, come close: 4.23 minutes.

This method is called **gradient boosting**. It is one of the strongest methods for data in tables. But it can learn noise, and it needs more care than a random forest (lesson 11).

!def Boosting | A method that builds a model as a sum of many simple models. They are trained one after another, and each new one is trained to reduce the errors that the sum so far still makes.

?check | What does the second tree in a boosted model learn? | The outcome again, from another random sample of the rows | The errors that the model still makes after the first tree | Only the rows that the first tree has never seen | The same questions as the first tree | 1 | Each new tree is trained on what is still wrong. In a forest, the trees are trained independently of each other.

=== errors | Learn from the errors
Start with six invented deliveries, small enough for a pencil. The first "model" is the mean: 23 minutes for everybody. The **residual** (lesson 2) is the real value minus the prediction. Now we train a tree with one question on the residuals.

```anim Two rounds of boosting by hand
km = [1, 2, 3, 4, 5, 6]; y = np.array([10, 12, 14, 30, 32, 40])
F("Six deliveries. Round 0 predicts the mean, 23 minutes, for all of them.", T("pred = 23"), P("km", np.array(km)), P("minutes", y))
F("Residual = minutes − 23. The sum of the squared residuals (SSE) is 790.", T("residual = minutes - pred"), P("residual", y - 23, hl=np.ones(6, bool)), O("→"), P("SSE", 790))
F("The best single question for the residuals is km ≤ 3.5. The mean residual is −11 on the yes side and +11 on the other side.", T("km <= 3.5"), P("yes", np.array([-13, -11, -9])), O("→"), P("mean", -11, hl=True), P("no", np.array([7, 9, 17])), O("→"), P("mean", 11, hl=True))
F("Add these corrections: 23 − 11 = 12 and 23 + 11 = 34. The SSE falls to 64.", T("pred = 23 + tree 1"), P("pred", np.array([12, 12, 12, 34, 34, 34])), P("new residual", np.array([-2, 0, 2, -4, -2, 6]), hl=np.ones(6, bool)))
F("Ask again, now for the new residuals. The best question is km ≤ 5.5: the longest trip still needs 6 minutes more.", T("km <= 5.5"), P("yes", np.array([-2, 0, 2, -4, -2])), O("→"), P("mean", -1.2, hl=True), P("no", 6), O("→"), P("mean", 6, hl=True))
F("Add the second correction as well. The SSE is now 20.8. The model is 23 + tree 1 + tree 2.", T("pred = 23 + tree 1 + tree 2"), P("pred", np.array([10.8, 10.8, 10.8, 32.8, 32.8, 40]), mark=np.ones(6, bool)))
```

The trees do not vote. A prediction is the **sum**: start value + tree 1 + tree 2 + and so on.

!def Stump | A decision tree with a single question and two leaves.

!def Weak learner | A simple model that is only somewhat better than a constant prediction. Boosting combines many weak learners into one strong model.

?check | A boosted model has the start value 50. For one case, tree 1 gives +8 and tree 2 gives −3. What is the prediction? | 52.5, the average of the two corrections added to the start value | 47 | 55 | 5 | 2 | Add everything: 50 + 8 − 3 = 55.

---
The same steps in code:

```python
import numpy as np
km      = np.array([1, 2, 3, 4, 5, 6])
minutes = np.array([10, 12, 14, 30, 32, 40])

def best_stump(x, r):
    values = np.unique(x)
    best = None
    for limit in (values[1:] + values[:-1]) / 2:
        yes = x <= limit
        sse = ((r[yes] - r[yes].mean()) ** 2).sum() + ((r[~yes] - r[~yes].mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, limit, r[yes].mean(), r[~yes].mean())
    return best[1:]

pred = np.full(6, minutes.mean())                     # round 0: the mean for everybody
print("round 0   SSE", ((minutes - pred) ** 2).sum())
for k in range(1, 5):
    residual = minutes - pred
    limit, low, high = best_stump(km, residual)       # learn the errors, not the minutes
    pred = pred + np.where(km <= limit, low, high)
    sse = ((minutes - pred) ** 2).sum()
    print(f"round {k}   km <= {limit}: {low:+.2f}  else {high:+.2f}   SSE {sse:.2f}")
print("final predictions:", pred.round(1))
```

In round 3 the question `km <= 3.5` comes back. A later tree may correct what an earlier one did too strongly.

```figure The sum of many stumps follows the pattern step by step
rng = np.random.default_rng(2); x = np.sort(rng.uniform(1, 20, 90)); y = 10 + 2 * x + np.where(x > 12, 14, 0) + rng.normal(0, 4, 90); g = np.linspace(1, 20, 500)
def st(x, r):
    c = (x[1:] + x[:-1]) / 2; s = [((r[x <= t] - r[x <= t].mean()) ** 2).sum() + ((r[x > t] - r[x > t].mean()) ** 2).sum() for t in c]; t = c[int(np.argmin(s))]; return t, r[x <= t].mean(), r[x > t].mean()
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True); p, q = np.full(90, y.mean()), np.full(500, y.mean()); k = 0
for i in range(1, 16):
    t, a, b = st(x, y - p); p = p + np.where(x <= t, a, b); q = q + np.where(g <= t, a, b)
    if i in (1, 3, 15):
        ax[k].scatter(x, y, s=8, color="#B9BDC7"); ax[k].plot(g, q, color="#2F5BD3", lw=2.2); ax[k].set_title(f"{i} stump" + "s" * (i > 1), fontsize=10); ax[k].set_xlabel("km", fontsize=9); k += 1
ax[0].set_ylabel("minutes", fontsize=9)
```

With 15 stumps the blue line already follows a slope and a jump.

?check | After three rounds, the residuals of all training rows are 0. What will the fourth tree learn? | Corrections of 0, so nothing changes | The outcome from the beginning | The largest rows again | The noise in the test data, because the training data is finished | 0 | The new tree is trained on the residuals. If they are all zero, its leaves predict zero.

---
Real tables have more columns. We search for the best question over all of them, as in lesson 10. The class in scikit-learn is `GradientBoostingRegressor`; `n_estimators` is the number of trees, and `learning_rate=1.0` adds every correction in full.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
def best_stump(X, r):
    best = None
    for j in range(X.shape[1]):
        v = np.unique(X[:, j])
        for limit in (v[1:] + v[:-1]) / 2:
            m = X[:, j] <= limit
            sse = ((r[m] - r[m].mean()) ** 2).sum() + ((r[~m] - r[~m].mean()) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, j, limit, r[m].mean(), r[~m].mean())
    return best[1:]

X, y = deliveries(200, 1)
X_new, y_new = deliveries(1000, 12)
pred, pred_new = np.full(200, y.mean()), np.full(1000, y.mean())
names = ["km", "stops", "hour", "rain"]
for k in range(1, 21):
    j, limit, low, high = best_stump(X, y - pred)
    pred += np.where(X[:, j] <= limit, low, high)
    pred_new += np.where(X_new[:, j] <= limit, low, high)
    if k in (1, 2, 3, 4, 5, 20):
        miss = abs(y_new - pred_new).mean()
        print(f"tree {k:2}: {names[j]:5} <= {limit:5.2f}   average miss on new data {miss:.2f}")

model = GradientBoostingRegressor(n_estimators=20, max_depth=1, learning_rate=1.0,
                                  random_state=0).fit(X, y)
print("largest difference from scikit-learn:", abs(model.predict(X_new) - pred_new).max().round(6))
```

The two models are identical. The first trees find the big effects: distance, stops, the rush hours from 16 to 18, and rain.

One round costs about as much as growing one small tree. But the rounds must run **one after another**, because each needs the errors of the one before. A forest can grow its trees at the same time.

?check | Why can the trees of a boosted model not be trained independently? | Each tree needs a different set of columns | The trees must be sorted by quality at the end | Each tree needs the residuals that the trees before it have left | A computer can hold only one tree in memory at a time | 2 | The training target of tree 10 does not exist before tree 9 is finished.

---
How large should each tree be? Every stump looks at one column, so in a sum of stumps the effect of the rush hour is the same for all distances. But in this city, rush hour costs 1.5 minutes **per km**. That is an **interaction**: the effect of one column depends on another. A tree needs at least two questions on a path to describe it.

We change only `max_depth`. The true extra time at 17 o'clock is 3 minutes for 2 km and 27 minutes for 18 km.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
X_tr, y_tr = deliveries(1200, 1)
X_va, y_va = deliveries(1000, 3)
short = [[2, 4, 11, 0], [2, 4, 17, 0]]                # 2 km, at 11 and at 17 o'clock
long = [[18, 4, 11, 0], [18, 4, 17, 0]]               # 18 km, at 11 and at 17 o'clock
for d in [1, 2, 3, 6]:
    m = GradientBoostingRegressor(n_estimators=300, max_depth=d, random_state=0)
    m.fit(X_tr, y_tr)
    a, b = m.predict(short), m.predict(long)
    print(f"max_depth={d}  average miss {abs(y_va - m.predict(X_va)).mean():.2f}",
          f"  17 o'clock adds {a[1] - a[0]:4.1f} min on 2 km, {b[1] - b[0]:4.1f} min on 18 km")
```

- **Depth 1** gives both trips the same 15.7 minutes: wrong for both.
- **Depth 2** finds the difference, and its error is the lowest here.
- **Depth 6** has 300 large trees, and they start to learn the noise.

In boosting the trees stay **small**: usually 2 to 6 questions deep, or 8 to 31 leaves. The strength comes from their number.

In a forest, each tree is deep, with a low bias but a high variance (lesson 6), and averaging lowers the variance. In boosting, each tree is small, with a high bias, and the sum lowers the bias. More trees do not make a forest overfit, but they **can** make a boosted model overfit.

?check | A shop's discount works only at weekends. A boosted model of stumps predicts sales from discount and weekday. What can it not describe? | That sales are higher at weekends | That the effect of the discount depends on the day | That a discount raises sales on average | Sales above the mean of the training data | 1 | A sum of stumps adds one effect per column. An effect that depends on a second column needs trees with at least two levels.

!key Learn from the errors | Start with a constant. Train a small tree on the residuals, add it to the model, and repeat. The prediction is a sum. The depth of the trees decides how many columns can work together.

---
drill | errors

=== rate | Small steps and the right moment to stop
Each tree learns some noise together with the pattern. If we add its correction in full, the noise goes into the model too. The remedy is to add only a **part**, the **learning rate**. In lesson 2 it scaled the steps of the weights. Here it scales what each tree adds.

!formula Boosting with a learning rate | `F_new(x) = F_old(x) + rate × tree(x)`. Here x is a case, F_old(x) is the prediction so far, tree(x) is the correction of the new tree for this case, and rate is a number above 0 and at most 1.

Suppose a delivery has a residual of +16 minutes, and each round its leaf predicts exactly this residual. With a rate of 0.5, it becomes 8, then 4, then 2. After k rounds the part `(1 − rate)^k` is left.

So a small rate needs more trees. The gain is that the noise of a single tree has little weight.

!def Learning rate (shrinkage) | In boosting, the factor between 0 and 1 that multiplies the output of every new tree before it is added to the model.

?check | The rate is 0.2. A row has a residual of 50, and its leaf predicts 50. What is its residual after this round? | 10 | 30 | 40 | 0 | 2 | The model adds 0.2 × 50 = 10. The residual falls from 50 to 40.

---
We train on 500 deliveries and measure the miss on 400 validation rows after every tree. The method `staged_predict` gives the predictions after 1, 2, 3 and more trees, without new training.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
X_tr, y_tr = deliveries(500, 1)
X_va, y_va = deliveries(400, 3)
for rate in [1.0, 0.3, 0.1, 0.02]:
    m = GradientBoostingRegressor(learning_rate=rate, n_estimators=800, random_state=0)
    m.fit(X_tr, y_tr)
    # staged_predict gives the predictions after 1, 2, 3 ... trees
    miss = np.array([abs(y_va - p).mean() for p in m.staged_predict(X_va)])
    best = miss.argmin()
    print(f"rate {rate:<4}  best after {best + 1:3} trees: {miss[best]:.2f}",
          f"  after all 800: {miss[-1]:.2f}")
```

```figure Large steps overfit at once, small steps slowly
from sklearn.ensemble import GradientBoostingRegressor
def dl(n, s):
    r = np.random.default_rng(s); km, st = r.uniform(1, 20, n).round(1), r.integers(0, 9, n); h, w = r.integers(8, 20, n), (r.random(n) < .3).astype(int)
    return np.column_stack([km, st, h, w]), (10 + 2 * km + 3 * st + 1.5 * km * ((h >= 16) & (h <= 18)) + 6 * w + r.normal(0, 5, n)).round()
X, y = dl(500, 1); V, v = dl(400, 3); fig, ax = plt.subplots(figsize=(6, 3.4))
for r, c, yy, xx in [(1.0, "#B42318", 7.05, 250), (.1, "#2F5BD3", 4.98, 330), (.02, "#16171B", 7.4, 82)]:
    m = GradientBoostingRegressor(learning_rate=r, n_estimators=600, random_state=0).fit(X, y); e = np.array([abs(v - p).mean() for p in m.staged_predict(V)]); ax.plot(range(1, 601), e, color=c, lw=2); b = e.argmin(); ax.scatter(b + 1, e[b], color=c, s=34, zorder=3); ax.text(xx, yy + .22, f"rate {r:g}", color=c, fontsize=10)
ax.set_ylim(3.8, 9); ax.set_xlabel("number of trees"); ax.set_ylabel("average miss (minutes)"); ax.set_title("Validation error; the dot marks the best round", fontsize=10.5, loc="left")
```

With a rate of 1.0 the best model has 12 trees and misses by 5.35 minutes. After that the error rises. A rate of 0.1 reaches 4.17. A rate of 0.02 is not better, but it needs more than five times as many trees.

This is the usual picture. Start with a rate between 0.03 and 0.1.

?check | You lower the learning rate from 0.1 to 0.05 and keep 100 trees. The validation error gets worse. What is the most likely reason? | The model now learns the noise more quickly than it did before the change | A rate of 0.05 is always too low | The validation data is too large | The model has not had enough trees to finish learning | 3 | Smaller steps need more steps. Raise the number of trees when you lower the rate.

---
How many trees? Stop when the validation error no longer falls. This is **early stopping**, as in lesson 6. The error jumps a little, so we wait some rounds before we give up: the **patience**.

```anim Early stopping with a patience of 3
e = np.array([9.0, 7.1, 6.0, 6.2, 5.6, 5.7, 5.9])
F("The validation error after each tree. The lowest value so far is 9.0.", T("best = tree 1, waited = 0"), P("error", e[:1], hl=np.ones(1, bool)))
F("Trees 2 and 3 each bring a new lowest value. The waiting count stays at 0.", T("best = tree 3, waited = 0"), P("error", e[:3], hl=np.array([0, 0, 1], bool)))
F("Tree 4 is a little worse. Do not stop yet: we have waited only once.", T("best = tree 3, waited = 1"), P("error", e[:4], hl=np.array([0, 0, 1, 0], bool)))
F("Tree 5 is a new best. The waiting count goes back to 0.", T("best = tree 5, waited = 0"), P("error", e[:5], hl=np.array([0, 0, 0, 0, 1], bool)))
F("Trees 6 and 7 are worse than tree 5.", T("best = tree 5, waited = 2"), P("error", e, hl=np.array([0, 0, 0, 0, 1, 0, 0], bool)))
F("Tree 8 gives 5.8: the third time without a new best. Stop, and keep 5 trees, not 8.", T("waited = 3 → stop"), P("keep", 5, mark=True), P("error", 5.6, mark=True))
```

!def Early stopping | Ending the training when the error on validation data has not improved for a given number of rounds, and keeping the model from the best round.

!def Patience | The number of rounds in a row without a new lowest validation error that are allowed before the training stops.

?check | The validation errors after trees 1 to 6 are 8, 6, 5, 5.5, 5.2, 5.1. The patience is 3. How many trees do you keep? | 6 | 3 | 5 | 4 | 1 | Tree 3 has the lowest error, 5. Trees 4, 5 and 6 bring no new best, so the training stops after tree 6 and keeps 3 trees.

---
Now the full routine on 900 deliveries: 600 rows to train, 300 to choose the number of trees, then one last training on all 900. New deliveries give the final score.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
def best_round(errors, patience):
    best, waited = 0, 0
    for k in range(1, len(errors)):
        if errors[k] < errors[best]:
            best, waited = k, 0
        else:
            waited += 1
            if waited == patience: break
    return best, k                                     # best position, last position looked at

X, y = deliveries(900, 1)
X_tr, y_tr, X_va, y_va = X[:600], y[:600], X[600:], y[600:]      # the rows are in random order
setting = dict(learning_rate=0.1, random_state=0)
m = GradientBoostingRegressor(n_estimators=1000, **setting).fit(X_tr, y_tr)
errors = [abs(y_va - p).mean() for p in m.staged_predict(X_va)]
for patience in [2, 30]:
    b, last = best_round(errors, patience)
    print(f"patience {patience:2}: stop after {last + 1} trees, keep {b + 1},",
          f"validation miss {errors[b]:.2f}")

final = GradientBoostingRegressor(n_estimators=b + 1, **setting).fit(X, y)      # all 900 rows
X_te, y_te = deliveries(2000, 7)                                                # used once
print("test, mean of the training data:", round(abs(y_te - y.mean()).mean(), 2))
print("test, boosting:                 ", round(abs(y_te - final.predict(X_te)).mean(), 2))
```

A patience of 2 gave up after a small bump. A patience of 30 found a better round. Common values are 20 to 50 rounds.

The validation miss **chose** the number of trees, so it is not an honest promise. Report the test score: 4.21 minutes, against 14.36 for the mean.

!warn Which rows are the validation rows? | Early stopping is only as honest as its validation rows. If a customer has many rows, keep all of them on one side. If the data has a time order, use the latest rows for validation. A random split hides the problem and often keeps too many trees.

---
scikit-learn has a faster class for large tables, `HistGradientBoostingRegressor` (and a `Classifier`). We look inside it later. Here `max_iter` is the number of trees. It can split off validation rows and stop by itself.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
X, y = deliveries(3000, 5)
m = HistGradientBoostingRegressor(max_iter=1000, early_stopping=True, validation_fraction=0.2,
                                  n_iter_no_change=20, random_state=0).fit(X, y)
loss = -m.validation_score_                            # the scores are negative losses
print("trees kept:", m.n_iter_, "  round with the lowest validation loss:", loss.argmin())
auto = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X, y)
print("default settings with 3,000 rows, trees:", auto.n_iter_, "of 300")
```

Two surprises:

- **It keeps the waiting rounds.** The best round was 61, but the model has 81 trees. If you want exactly 61, train again with `max_iter=61` and `early_stopping=False`.
- **The default may not stop at all.** `early_stopping="auto"` works only for more than 10,000 rows. With 3,000 rows, all 300 trees were built.

!warn A quiet default | With 10,000 rows or fewer, `HistGradientBoosting` does not stop early unless you write `early_stopping=True`.

?check | You train `HistGradientBoostingClassifier(max_iter=1000)` on 6,000 rows and change nothing else. How many rounds of trees do you get? | 1,000 | About 100, because this is the normal number for the class | As many as early stopping allows | 6,000 | 0 | Early stopping is off by default for 10,000 rows or fewer, so all rounds are built.

!key Rate, trees, stopping | A small learning rate makes better models and needs more trees. Fix the rate, allow many trees, and let early stopping on separate rows choose the number. Report the error on rows that made no choice.

---
drill | rate

=== gradient | Why is it called "gradient" boosting?
What should a tree learn when the outcome is yes or no, or when late is worse than early? We need a more general view of the residual.

Take one row with y = 30 and the prediction F = 22. The **loss** says how bad this is: for squared error, ½ × (y − F)². In which direction, and how strongly, should F move so that the loss falls? Minus the slope of the loss gives the answer: y − F = 8. That is the residual.

!formula Pseudo-residual | `r = −(change of loss(y, F) for a small change of F)`. Here y is the real outcome, F is the present prediction, and r is the push on the prediction. For the loss ½ × (y − F)², r = y − F.

```python
import numpy as np
def squared(y, f):  return (y - f) ** 2 / 2
def absolute(y, f): return abs(y - f)
def logloss(y, f):  return np.log(1 + np.exp(f)) - y * f      # y is 0 or 1, f is the log odds

def push(loss, y, f, h=1e-5):                                # minus the slope, measured
    return -(loss(y, f + h) - loss(y, f - h)) / (2 * h)
print("squared:  y = 30, f = 22  ", round(push(squared, 30, 22), 3), "   y - f =", 30 - 22)
print("absolute: y = 30, f = 22  ", round(push(absolute, 30, 22), 3), "   the sign of y - f")
p = 1 / (1 + np.exp(-0.4))
print("log loss: y = 1,  f = 0.4 ", round(push(logloss, 1, 0.4), 3), "   y - p =", round(1 - p, 3))
```

The code moves each prediction by a tiny step and measures the slope. Each loss gives its own push:

| Loss | What the next tree learns | Used for |
|---|---|---|
| squared error | y − F | the mean of a number |
| absolute error | +1 if y is above F, −1 if below | the median, or data with extreme errors |
| log loss | y − p, where p is the predicted chance | yes or no |

```figure How strongly each loss pushes a prediction
e = np.linspace(-10, 10, 401); fig, ax = plt.subplots(figsize=(6, 3.3)); ax.axhline(0, color="#B9BDC7", lw=.8); ax.axvline(0, color="#B9BDC7", lw=.8)
ax.plot(e, e, color="#16171B", lw=2); ax.plot(e, np.sign(e), color="#2F5BD3", lw=2.4); ax.plot(e, np.where(e > 0, .9, -.1), color="#1F8A4F", lw=2, ls="--")
ax.text(5.2, 6.2, "squared error", fontsize=10, ha="right"); ax.text(9.9, 1.5, "absolute error", color="#2F5BD3", fontsize=10, ha="right"); ax.text(-9.8, .6, "0.9 quantile loss", color="#1F8A4F", fontsize=10)
ax.set_ylim(-10, 10); ax.set_xlabel("y − F (right: the prediction is too low)"); ax.set_ylabel("push on the prediction"); ax.set_title("Only squared error pushes harder for larger errors", fontsize=10.5, loc="left")
```

(The green line, quantile loss, comes at the end of this topic.)

In lesson 2, gradient descent moved a few **weights** against the slope. Gradient boosting moves the **predictions**, one push for each training row. The tree is needed because new cases have no known y: it learns which push fits which kind of case.

!def Pseudo-residual | Minus the slope of the loss with respect to the present prediction of a row. In gradient boosting, each new tree is trained on these values.

!def Gradient boosting | Boosting in which every new tree is trained on the pseudo-residuals of a chosen loss, so that adding the tree is a step of gradient descent on the predictions.

?check | With absolute error, one delivery is 2 minutes later than predicted and another 200 minutes later. What push do they get? | 2 and 200 | 1 and 100, because the values are divided by the smaller one | Both get +1 | Both get 0 | 2 | The slope of the absolute error is the same for small and large errors. So one extreme row cannot dominate the next tree.

---
Now yes or no. A bank wants to know which customers will close their account, so that someone can call them. The model must give a chance between 0 and 1, but a sum of trees can be any number. The solution is the one from lesson 3: the trees add up **log odds** F, and the sigmoid turns F into a chance p.

The next tree learns y − p. Its leaves need one more step, because a push in chances is not a step in log odds.

!formula Leaf value for log loss | `step = Σ(y − p) ÷ Σ(p × (1 − p))`. Both sums run over the training rows in the leaf, y is 0 or 1, and p is the present chance of each row. The step is in log odds. Why divide? p × (1 − p) says how much the chance moves for a small step in log odds: 0.25 at p = 0.5, but only 0.09 at p = 0.9.

```anim One round for eight bank customers
c = np.array([0, 0, 1, 1, 3, 4, 5, 6]); y = np.array([0, 1, 0, 0, 1, 1, 1, 0])
F("Eight customers: complaints this year, and whether they closed the account (1). The first four:", T("complaints, closed"), P("complaints", c[:4]), P("closed", y[:4]))
F("The other four. In total 4 of 8 closed, so the start is p = 0.5. As log odds this is F = 0.", T("F = log(0.5 / 0.5) = 0"), P("complaints", c[4:]), P("closed", y[4:]))
F("The pushes y − p for all eight customers.", T("y - 0.5"), P("few complaints", y[:4] - .5, hl=np.ones(4, bool)), P("many complaints", y[4:] - .5, hl=np.ones(4, bool)))
F("The best question is complaints ≤ 2. The pushes on the yes side add up to −1. Each p × (1 − p) is 0.25, together 1.", T("step = -1 / 1"), P("sum of y − p", -1), O("÷"), P("sum of p(1 − p)", 1), O("="), P("step", -1, hl=True))
F("On the other side the pushes add up to +1, so the step is +1.", T("step = 1 / 1"), P("step, few", -1), P("step, many", 1, hl=True))
F("With a rate of 0.5, F becomes −0.5 and +0.5. The sigmoid turns this into chances of 0.38 and 0.62.", T("p = 1 / (1 + exp(-F))"), P("few complaints", .38, mark=True), P("many complaints", .62, mark=True))
```

?check | A customer has p = 0.9 and stays (y = 0). Another has p = 0.2 and stays. Which statement about their pushes is right? | Both are 0, because both customers stayed | −0.9 and −0.2: the confident mistake gets the stronger push | +0.1 and +0.8 | Both are −1, since y is the same for the two customers | 1 | The push is y − p. The larger the mistake, the harder the next tree tries to correct it.

---
The whole method, 50 rounds, against `GradientBoostingClassifier`:

```python
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
def customers(n, seed):
    rng = np.random.default_rng(seed)
    # complaints this year: 0 to 7
    years, calls = rng.integers(0, 40, n), rng.integers(0, 8, n)
    f = -1 - 0.06 * years + 0.5 * calls
    return np.column_stack([years, calls]), (rng.random(n) < 1 / (1 + np.exp(-f))).astype(int)
def sigmoid(f): return 1 / (1 + np.exp(-f))
def best_stump(X, r):
    best = None
    for j in range(X.shape[1]):
        v = np.unique(X[:, j])
        for t in (v[1:] + v[:-1]) / 2:
            m = X[:, j] <= t
            sse = ((r[m] - r[m].mean()) ** 2).sum() + ((r[~m] - r[~m].mean()) ** 2).sum()
            if best is None or sse < best[0] - 1e-9: best = (sse, j, t)
    return best[1:]

X, y = customers(600, 4)               # y = 1: the customer closed the account
X_new, y_new = customers(1000, 5)
start = np.log(y.mean() / (1 - y.mean()))
f, f_new = np.full(600, start), np.full(1000, start)
for _ in range(50):
    p = sigmoid(f)
    r = y - p                                                   # 1. residuals
    j, t = best_stump(X, r)                                     # 2. a stump for the residuals
    yes, yes_new = X[:, j] <= t, X_new[:, j] <= t
    for a, b in [(yes, yes_new), (~yes, ~yes_new)]:
        step = r[a].sum() / (p[a] * (1 - p[a])).sum()           # 3. the size of the step
        f[a] += 0.1 * step
        f_new[b] += 0.1 * step

m = GradientBoostingClassifier(n_estimators=50, max_depth=1, learning_rate=0.1, random_state=0)
m.fit(X, y)
p_new = sigmoid(f_new)
print("largest difference from scikit-learn:", 
      abs(m.predict_proba(X_new)[:, 1] - p_new).max().round(6))
def log_loss(p): return -np.mean(y_new * np.log(p) + (1 - y_new) * np.log(1 - p))
print("log loss, base rate for all:", round(log_loss(np.full(1000, y.mean())), 3))
print("log loss, 50 stumps:        ", round(log_loss(p_new), 3))
```

The chances are the same. The log loss on new customers falls from 0.687 to 0.535.

With more than two classes, every round builds one tree per class.

!real Calling customers at a bank | A bank can rank its customers by the chance that they leave and call the 200 at the top each week.

!warn Boosted chances can be too sure | With many rounds the trees push chances towards 0 and 1, further than the data supports. Stop early by log loss, not by accuracy, and check the chances as in lesson 15 before you use them in a cost calculation.

---
Back to the parcels. Customers complain when a parcel is late, not when it is early. So the company wants a time that is **enough in 90% of the cases**: the 0.9 quantile.

**Quantile loss** makes a late minute more expensive than an early one:

!formula Quantile loss | `loss = q × (y − F)` if y is above F, and `(1 − q) × (F − y)` otherwise. Here y is the real value, F is the prediction, and q is the wanted quantile, for example 0.9. With q = 0.9, a minute too short costs nine times as much as a minute too long.

With this loss each leaf predicts a quantile of its residuals, not their mean.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
X_tr, y_tr = deliveries(3000, 5)
X_te, y_te = deliveries(2000, 10)
setting = dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=8, random_state=0)
models = {"mean": HistGradientBoostingRegressor(**setting)}
for q in [0.1, 0.5, 0.9]:
    models[f"{q} quantile"] = HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                                            **setting)
one = [[10, 4, 11, 0]]                                  # 10 km, 4 stops, 11 o'clock, dry
for name, m in models.items():
    m.fit(X_tr, y_tr)
    done = (y_te <= m.predict(X_te)).mean()
    print(f"{name:12}  one delivery: {m.predict(one)[0]:.0f} min   arrived by then: {done:.1%}")
```

```figure One model for the middle, two models for the edges
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(6); x = rng.uniform(1, 20, 1500); y = 12 + 2.2 * x + rng.normal(0, 1, 1500) * (1.5 + .6 * x); g = np.linspace(1, 20, 300)[:, None]; f, ax = plt.subplots(figsize=(6, 3.4))
p = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, learning_rate=.05, max_iter=80, max_leaf_nodes=6, min_samples_leaf=60, random_state=0).fit(x[:, None], y).predict(g) for q in (.1, .5, .9)}
ax.scatter(x[:500], y[:500], s=5, color="#B9BDC7"); ax.fill_between(g[:, 0], p[.1], p[.9], color="#2F5BD3", alpha=.16, lw=0); ax.plot(g, p[.5], color="#16171B", lw=2); ax.plot(g, p[.9], color="#2F5BD3", lw=2); ax.plot(g, p[.1], color="#2F5BD3", lw=1.4, ls="--")
for t, xx, yy, c in [("0.9: a safe promise", 2.5, 66, "#2F5BD3"), ("0.9", 20.4, 75, "#2F5BD3"), ("0.5", 20.4, 51, "#16171B"), ("0.1", 20.4, 34, "#2F5BD3")]: ax.text(xx, yy, t, color=c, fontsize=10)
ax.annotate("", (13.2, 53.5), (8, 64.5), arrowprops=dict(arrowstyle="->", color="#2F5BD3", lw=.9)); ax.set_ylim(0, 85); ax.set_xlim(0, 22.5); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlabel("km"); ax.set_ylabel("minutes"); ax.set_title("Long trips vary more, so the band gets wider", fontsize=10.5, loc="left")
```

For the same delivery, the mean model says 43 minutes. With that promise, about half of the parcels are late. The 0.9 model says 50 minutes, and 88.7% of the new parcels arrived in time. That is close to 90%, but it is **not guaranteed**. Count on new rows how often the promise holds. Lesson 15 shows how to correct it.

!real Buying power for a cold evening | An energy company can predict the 0.95 quantile of tomorrow's demand and reserve enough power for it. The mean would be too little on about half of the days.

?check | A hospital kitchen loses 1 euro for each meal too many and 4 euros for each meal too few. Which prediction fits these costs? | The mean number of meals | The 0.8 quantile | The median number of meals | The 0.2 quantile, because too many meals are cheap | 1 | Too few costs 4 and too many costs 1. The right quantile is 4 ÷ (4 + 1) = 0.8.

!key The loss decides what is learned | Each new tree learns minus the slope of the loss. Squared error leads to the mean, absolute error to the median, quantile loss to a safe limit, and log loss to chances. Choose the loss that fits the decision.

---
drill | gradient

=== modern | The fast versions
The exact method tests every limit between neighbouring values. With a million rows that can be a million limits for each column. The fast versions put the values of each column into at most 255 **bins** before training starts. Then only the borders between bins are tested.

A shop with 5 million orders must train its model again every night, and the exact search is too slow. With bins, we need just two totals for each bin: the sum R of the residuals and the number of rows n. The best border has the largest value of R² ÷ n on the left plus R² ÷ n on the right. This is the same choice as the smallest SSE, but it needs only the totals.

```anim Finding a limit from four bins
F("Eight deliveries and their residuals. The residuals add up to 0.", T("km, residual"), P("km", np.array([1, 2, 6, 7, 11, 13, 16, 19]).reshape(2, 4)), P("residual", np.array([-9, -7, -6, -2, 1, 4, 8, 11]).reshape(2, 4)))
F("Put the distances into four bins. Keep only two totals for each bin. The rows are not needed any more.", T("R = sum of residuals, n = rows"), P("bins", pd.DataFrame([[-16, -8, 5, 19], [2, 2, 2, 2]], columns=["1-5", "6-10", "11-15", "16-20"], index=["R", "n"]), hl=[(0, 0), (0, 1), (0, 2), (0, 3)]))
F("Border at 5: left R = −16 with 2 rows, right R = +16 with 6 rows.", T("16² / 2 + 16² / 6"), P("value", 170.7, hl=True))
F("Border at 10: add one bin to the left. R = −24 with 4 rows, and +24 with 4 rows.", T("24² / 4 + 24² / 4"), P("value", 288.0, hl=True))
F("Border at 15: left −19 with 6 rows, right +19 with 2 rows.", T("19² / 6 + 19² / 2"), P("value", 240.7, hl=True))
F("The border at 10 wins. Three tests were enough, and with a million rows it would still be three.", T("km <= 10"), P("at 5", 170.7), P("at 10", 288.0, mark=True), P("at 15", 240.7))
```

!def Histogram-based boosting | Gradient boosting in which each numeric column is first divided into a fixed number of bins. The search for a question uses totals per bin and tests only the borders between bins.

?check | A column has 2 million different values, and the model uses 255 bins. How many limits are tested for this column in one node, at most? | 2 million | 255 × 2 million | 1 | 254 | 3 | Only the borders between neighbouring bins are tested, and 255 bins have 254 borders.

---
Does the rougher search make the model worse? First one question by hand, then three complete models that differ only in the number of bins.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
X, y = deliveries(1200, 1)
km, r = X[:, 0], y - y.mean()

def gain(R, n):                                        # for running totals R and running counts n
    return R[:-1] ** 2 / n[:-1] + (R[-1] - R[:-1]) ** 2 / (n[-1] - n[:-1])

v, b = np.unique(km, return_inverse=True)              # exact: every different value
g = gain(np.bincount(b, weights=r).cumsum(), np.bincount(b).cumsum())
k = g.argmax()
print("exact:    ", len(g), "limits tested, best", round((v[k] + v[k + 1]) / 2, 2))

edges = np.quantile(km, np.arange(1, 16) / 16) # 16 bins of about 75 rows
b = np.searchsorted(edges, km)                         # the bin number of every row
g = gain(np.bincount(b, weights=r).cumsum(), np.bincount(b).cumsum())
print("histogram: ", len(g), "limits tested, best", round(edges[g.argmax()], 2))

X_va, y_va = deliveries(1000, 3)
for bins in [255, 16, 4]:
    m = HistGradientBoostingRegressor(max_bins=bins, learning_rate=0.05, max_leaf_nodes=8,
                                      random_state=0).fit(X, y)
    print(f"max_bins={bins:<4} average miss {abs(y_va - m.predict(X_va)).mean():.2f}")
```

The best limit by hand is different: 10.5 instead of 12.35. But the complete models with 255 and with 16 bins are almost equally good, because later trees correct small mistakes of earlier ones. With 4 bins the borders are too rough: the rush hours can no longer be separated from the rest of the day.

With tens of thousands of rows, `HistGradientBoosting` is many times faster than `GradientBoosting`.

!warn A few hundred rows | `HistGradientBoosting` wants at least 20 training rows in every leaf (`min_samples_leaf=20`). With 60 rows, that leaves almost no room for questions. Lower the value, use the older class with its exact limits, or choose a simpler model.

?check | Why do rough limits do so little harm in boosting? | The bins contain the test data as well | Later trees can correct small mistakes of earlier trees | Every bin holds exactly one training row | Boosting uses the exact limits at the end | 1 | No single question decides the prediction. The sum of many trees smooths the rough borders.

---
A leaf with one late parcel and a residual of 24 minutes predicts +24. A leaf with 50 rows and a mean of 4 predicts +4. Which one do you trust more? A **penalty** called lambda makes small leaves careful, as ridge regression did for weights (lesson 6).

!formula Leaf value with a penalty | `value = −G ÷ (H + λ)`. Here G is the sum of the slopes of the loss in the leaf, H is the sum of the second derivatives (how fast the slope changes), and λ (lambda) is the penalty, 0 or more. For squared error, G = −R, where R is the sum of the residuals from the page about bins, and H is the number of rows.

For log loss, H is the sum of p × (1 − p). With λ = 0 you get back the leaf value of the last topic. XGBoost adds a second price, gamma, for each new leaf:

`gain = ½ × [G_L² ÷ (H_L + λ) + G_R² ÷ (H_R + λ) − G² ÷ (H + λ)] − γ`

L and R are the two sides. A question needs a gain above 0.

```python
import numpy as np
def leaf(r, lam):  return r.sum() / (len(r) + lam)
def score(r, lam): return r.sum() ** 2 / (len(r) + lam)
def gain(left, right, lam, gamma):
    both = np.concatenate([left, right])
    return (score(left, lam) + score(right, lam) - score(both, lam)) / 2 - gamma

one_row, many = np.array([24.0]), np.full(50, 4.0)  # residuals
for lam in [0, 5]:
    print(f"lambda {lam}: leaf with 1 row {leaf(one_row, lam):5.1f}",
          f"  leaf with 50 rows {leaf(many, lam):4.2f}")
rest = np.full(49, -0.5)
for lam in [0, 5]:
    print(f"lambda {lam}: gain of a leaf for one parcel {gain(one_row, rest, lam, gamma=60):6.1f}")
```

With λ = 5, the leaf with one row falls from 24 to 4, and the leaf with 50 rows hardly changes: 4.00 to 3.64. The question that separates the single parcel is no longer worth its price of 60. In `HistGradientBoosting` this penalty is `l2_regularization`; it has no gamma.

?check | Which leaf changes most when lambda goes from 0 to 10? Both hold rows with the same mean residual. | A leaf with 5 rows | A leaf with 500 rows | Both change by the same percentage | Neither, because lambda acts only on the learning rate | 0 | The sum is divided by n + 10 instead of n. For 5 rows this is a third of the old value, for 500 rows it is almost no change.

---
`HistGradientBoosting` has two more advantages:

- **Missing values** need no filling. At each question the model tries both sides for the missing rows and keeps the better one.
- **Categories** can stay in one column. In each node, the model orders the categories by their mean push and then cuts this order in two. So one question can separate a whole group of districts, as in lesson 10. The limit is 255 categories.

You must say which columns are categories: with their names in `categorical_features`, or with the pandas type `category`. Both models below use the same columns and settings. Only the treatment of the district changes. One building year in five is missing.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
level = np.random.default_rng(0).normal(0, 200, 40)                   # 40 districts, no order
def flats(n, seed):
    rng = np.random.default_rng(seed)
    d, size = rng.integers(0, 40, n), rng.uniform(25, 120, n).round()
    built = rng.integers(1900, 2024, n).astype(float)
    rent = 500 + 8 * size + level[d] + 150 * (built > 2000) + rng.normal(0, 60, n)
    built[rng.random(n) < 0.2] = np.nan                              # 20% unknown
    return pd.DataFrame({"size": size, "built": built, "district": d}), rent.round()
A, rent_a = flats(1500, 1)
B, rent_b = flats(1500, 2)
print("mean of the training data:     ", round(abs(rent_b - rent_a.mean()).mean(), 1))
for name, kind in [("district as a plain number:    ", None),
                   ("district as a true category:   ", ["district"])]:
    m = HistGradientBoostingRegressor(categorical_features=kind, max_leaf_nodes=8,
                                      random_state=0)
    print(name, round(abs(rent_b - m.fit(A, rent_a).predict(B)).mean(), 1))
```

As a plain number, district 7 lies "between" 6 and 8, which means nothing. As a true category, the average miss falls from 65.3 to 56.3 euros.

?check | A column holds the postal area as numbers from 1 to 80. You forget to declare it as a category. What happens? | The program stops with an error | The column is removed before training | The model treats area 40 as larger than area 39 and needs more questions | Nothing at all, because the class finds every category by itself, whatever type the column has | 2 | Plain numbers are treated as ordered. Only the pandas type `category` or the setting `categorical_features` changes that.

---
You will meet three other libraries at work. All of them do gradient boosting with trees:

| Library | Known for |
|---|---|
| **XGBoost** | penalties λ and γ in the search itself; a learned default side for missing values; random columns |
| **LightGBM** | bins; grows the leaf with the largest gain first ("leaf-wise") instead of level by level |
| **CatBoost** | safe numbers for categories; the same question for a whole level of a tree |

`HistGradientBoosting` was inspired by LightGBM.

Why "safe"? A district's mean outcome contains the row's own outcome: a **leak** (lesson 5). CatBoost puts the rows into a random order and uses only the rows **before** the present one.

The settings have different names:

| Purpose | scikit-learn (Hist) | XGBoost | LightGBM |
|---|---|---|---|
| step size | `learning_rate` | `learning_rate` | `learning_rate` |
| number of trees | `max_iter` | `n_estimators` | `n_estimators` |
| size of a tree | `max_leaf_nodes` | `max_depth` | `num_leaves` |

!def Leaf-wise growth | A way to grow a tree in which the leaf with the largest gain is divided next, wherever it is. The tree can become deep on one side, so the number of leaves must be limited.

!key Fast boosting | Bins make the search quick, a penalty keeps small leaves careful, and missing values and categories need no special columns. Declare your categories. XGBoost, LightGBM and CatBoost are variants of the same idea.

---
drill | modern

=== work | Using boosting well
Boosting has many settings, but few matter much. Work in this order:

| Step | Setting | Start with | Then |
|---|---|---|---|
| 1 | learning rate and trees | 0.1 with early stopping | 0.03 to 0.05 for the final model |
| 2 | size of the trees | 8 to 31 leaves | smaller if there are few rows or much noise |
| 3 | `min_samples_leaf` | 20 | up to 200 for noisy data |
| 4 | random part of the columns, `max_features` | 1.0 | 0.3 to 0.8 if many columns are similar |
| 5 | `l2_regularization` | 0 | 1 to 10 |

These are common starting points, not laws. After each change, choose the number of trees again. Lesson 13 shows how to search well.

`GradientBoosting` has one more setting, `subsample`: each tree sees only a random part of the rows, for example 0.5. This adds some of the variety of a forest.

Do not scale the columns: only the order of the values matters.

?check | You find good tree sizes with a rate of 0.1. For the final model you change the rate to 0.05. What must you do as well? | Choose the number of trees again | Scale all columns to the same range | Halve the number of leaves in each tree, because the steps are also half as large | Remove the validation rows from the project | 0 | Rate and number of trees belong together. Half the rate needs about twice as many trees.

---
Does boosting always win? Two invented tasks with the same models: 1,200 deliveries with a rush hour, and 100 homes whose price really is a straight line in size and age.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
def homes(n, seed):                                    # a straight relation, little data
    rng = np.random.default_rng(seed)
    size, age = rng.uniform(40, 160, n).round(), rng.integers(0, 80, n)
    return np.column_stack([size, age]), 60 + 2.5 * size - 0.8 * age + rng.normal(0, 40, n)

models = {"mean": None, "line": LinearRegression(),
          "forest": RandomForestRegressor(100, min_samples_leaf=3, random_state=0),
          "boosting": GradientBoostingRegressor(n_estimators=100, random_state=0)}
print("average miss       1,200 deliveries     100 homes")
for name, m in models.items():
    out = []
    for make, n in [(deliveries, 1200), (homes, 100)]:
        X, y = make(n, 1); X_te, y_te = make(2000, 8)
        p = y.mean() if m is None else m.fit(X, y).predict(X_te)
        out.append(abs(y_te - p).mean())
    print(f"{name:10} {out[0]:18.2f} {out[1]:16.2f}")
```

For the deliveries, both kinds of trees beat the line clearly, and boosting is a little better than the forest. For the 100 homes the line wins, and boosting is the worst of the three, because it learns noise. These are untuned models on one sample of each kind, so always compare on your own data.

| Choose | When |
|---|---|
| a line (lessons 2 and 3) | few rows, steady effects, coefficients must be explained |
| a random forest (lesson 11) | you want a good result with almost no tuning |
| gradient boosting | thousands of rows, interactions, and time to tune with honest validation |
| a neural network | images, sound, text, or very large data |

For tables of about 10,000 rows, a 2022 study of 45 data sets found that trees, boosting among them, were still ahead of deep networks. It is the paper at the end of this lesson. Since then, models that were trained beforehand on many artificial tables have caught up: the authors of [TabPFN](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/) (Nature, 2025) report better results than tuned boosting on tables up to 10,000 rows. Boosting is still a strong and cheap standard.

?check | A clinic has 90 patients, five columns and a steady relation. Which model should be tried first after the mean? | Boosting with 2,000 trees | A deep neural network | A forest of 1,000 trees, because more trees always give a better result | A simple linear model | 3 | With few rows and a steady relation, a model with few numbers to learn has less room for noise.

---
Sometimes you **know** a direction. A larger home of the same age should not get a lower price. A flexible model can break this rule by accident, and users lose trust. A **monotonic constraint** builds the rule into the trees.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
def homes(n, seed):
    rng = np.random.default_rng(seed)
    size, age = rng.uniform(40, 160, n).round(), rng.integers(0, 80, n)
    return np.column_stack([size, age]), 60 + 2.5 * size - 0.8 * age + rng.normal(0, 40, n)
X, y = homes(200, 1)                                   # prices in thousands
X_va, y_va = homes(2000, 2)
line = np.column_stack([np.arange(40, 161), np.full(121, 20)])  # 40 to 160 m2, 20 years old
for rule in [None, [1, -1]]:            # size may only raise the price, age only lower it
    m = HistGradientBoostingRegressor(monotonic_cst=rule, random_state=0).fit(X, y)
    step = np.diff(m.predict(line))
    print(f"rule {str(rule):8} average miss {abs(y_va - m.predict(X_va)).mean():.1f}",
          f"  larger but cheaper: {(step < -1e-9).sum()} times")
```

```figure The rule removes steps in the wrong direction
from sklearn.ensemble import HistGradientBoostingRegressor
r = np.random.default_rng(1); s = r.uniform(40, 160, 200).round(); a = r.integers(0, 80, 200); X = np.column_stack([s, a]); y = 60 + 2.5 * s - .8 * a + r.normal(0, 40, 200); g = np.column_stack([np.arange(40, 161), np.full(121, 20)])
fig, ax = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
for k, c, t in [(0, None, "No rule: 17 steps down"), (1, [1, -1], "With the rule: no step down")]:
    p = HistGradientBoostingRegressor(monotonic_cst=c, random_state=0).fit(X, y).predict(g); d = np.diff(p) < -1e-9; ax[k].step(g[:, 0], p, where="post", color="#2F5BD3", lw=2); ax[k].set_title(t, fontsize=10); ax[k].set_xlabel("size (m²)", fontsize=9)
    for i in np.where(d)[0]: ax[k].plot([g[i + 1, 0]] * 2, p[i:i + 2], color="#B42318", lw=3)
ax[0].set_ylabel("price (thousands)", fontsize=9)
```

Without the rule, one more square metre lowers the predicted price in 17 places (red). With the rule this never happens, and the error is even a little smaller, because the rule is true.

Use such rules only when they are really true. "More medicine is always better" is false. In `HistGradientBoosting` they work for numbers, not for categories or for more than two classes.

!def Monotonic constraint | A rule that a model's prediction may only rise, or only fall, when one feature grows and all other features stay the same.

!real Prices that customers can check | An insurance company can require that a higher excess (the part that the customer pays) never leads to a higher price. Customers can test this online.

?check | When is a monotonic rule on a column a bad idea? | When the column has different units from the others | When the true effect goes up and then down | When the table has more than 10,000 rows | When other columns also have an effect on the outcome | 1 | A rule that is false forces a wrong shape. Body temperature is an example: both low and high values are dangerous.

---
Where does boosting fail? Two tests: a trip much longer than any in the training data, and typing errors of 600 minutes in 2% of the training times.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
def deliveries(n, seed):
    rng = np.random.default_rng(seed)
    km, stops = rng.uniform(1, 20, n).round(1), rng.integers(0, 9, n)
    hour, rain = rng.integers(8, 20, n), (rng.random(n) < 0.3).astype(int)
    rush = (hour >= 16) & (hour <= 18)
    minutes = 10 + 2 * km + 3 * stops + 1.5 * km * rush + 6 * rain + rng.normal(0, 5, n)
    return np.column_stack([km, stops, hour, rain]), minutes.round()
X, y = deliveries(1200, 1)
X_te, y_te = deliveries(2000, 9)
far = [[60, 4, 11, 0]]          # 60 km; the longest training trip has 20 km
print("60 km, true average:", 10 + 2 * 60 + 3 * 4)
print("line:    ", LinearRegression().fit(X, y).predict(far)[0].round(1))
boost = GradientBoostingRegressor(random_state=0).fit(X, y)
print("boosting:", boost.predict(far)[0].round(1))

wrong = y.copy()
rows = np.random.default_rng(0).choice(1200, 24, replace=False)
wrong[rows] += 600     # 2% typing errors: ten hours too long
for loss in ["squared_error", "absolute_error"]:
    m = GradientBoostingRegressor(loss=loss, random_state=0)
    clean, dirty = [abs(y_te - m.fit(X, t).predict(X_te)).mean() for t in (y, wrong)]
    print(f"{loss:15} clean data {clean:.2f}   with typing errors {dirty:.2f}")
```

- **It does not extrapolate.** For 60 km, boosting gives about the time of a 20 km trip, because every tree uses its last leaf. The line gives a more useful value, although not a perfect one. Lesson 10 lists three remedies.
- **It runs after wrong labels.** With squared error, each wrong row keeps a huge residual, and tree after tree tries to repair it. The error rises from 4.29 to 15.08. With absolute error every row pushes with the same strength, and the damage is small. Still, look for the errors first and repair them.

More limits to remember:

- **It is hard to read.** Use permutation importance on new data (lesson 11) and the methods of lesson 22.
- **It gets old.** If the city closes a bridge, the model still knows last year's traffic. Compare real and promised times every week.

!real Watching the promises | A courier company can plot the share of parcels that arrive before the promised time, for each week and district. When the line falls below 85%, someone checks the data and trains the model again.

?check | A report says: "We compared 60 settings of a boosting model on the test data. The best one misses by 4.1 minutes, and this is what customers can expect." What is wrong? | The test data chose the setting, so 4.1 is too good | Nothing, because the test data was not used for training | The average miss cannot be used for boosting | A boosting model cannot be compared with 60 different settings at the same time | 0 | After 60 tries, the test data has become validation data. The expected error needs new rows.

!key Boosting at work | Tune rate and trees first, then the size of the trees. Compare with a line, a forest and the mean on unused rows. Build in directions that you know. Do not trust it outside the training range, and repair wrong labels before training.

---
drill | work

=== mistakes | Mistakes to watch for
- **Relying on the default of `HistGradientBoosting`.** Small tables get no early stopping.
- **Reporting the validation error as the result.** Use new rows.
- **Lowering the rate without adding trees.** The model stops in the middle of its learning.
- **Giving categories as plain numbers.** Declare them.
- **Forgetting the simple line.** With few rows it can win.

=== summary | Summary
| Idea | Remember |
|---|---|
| boosting | start value + many small trees, each trained on the errors so far |
| stump | one question; a sum of stumps has no interactions |
| learning rate | part of each correction that is added; small rate, more trees |
| early stopping | stop after "patience" rounds without a new best; keep the best round |
| pseudo-residual | minus the slope of the loss; y − F for squared error, y − p for log loss |
| absolute and quantile loss | median; a value that is enough in a share q of the cases |
| histogram | at most 255 bins, totals per bin, few limits to test |
| categories | declare them, then one question can separate a group |
| monotonic rule | a known direction, built into the trees |

**Interview questions.** *What is the difference between bagging and boosting?* Bagging trains deep trees independently and averages them, which lowers variance. Boosting trains small trees one after another on the present errors and adds them, which lowers bias. *Can boosting overfit with more trees?* Yes. A forest does not get worse with more trees, but boosting can, so I use early stopping. *What does "gradient" mean here?* Each tree is trained on minus the slope of the loss for every row. For squared error this is the ordinary residual. *How do rate and number of trees work together?* A smaller rate needs more trees. I fix the rate and let validation rows choose the number. *Why is histogram boosting fast?* It tests only the borders of at most 255 bins and works with totals per bin. *When would you not use boosting?* With few rows and steady effects, when predictions go beyond the training range, or when each coefficient must be explained. *How is AdaBoost different?* It gives more weight to the rows that were predicted wrongly, instead of training on the slopes of a loss.

---
**Exam practice.** Write your answer first, then open the model answer. Questions 1 to 4 are short. Questions 5 and 6 need a longer answer.

?write | 1. The outcomes of four cases are 10, 12, 20 and 26. The start value is the mean, and the learning rate is 0.5. The first stump separates the first two cases from the last two. Calculate the four predictions after this round. | The mean is 17. The residuals are −7, −5, 3 and 9. The stump predicts −6 for the first two cases and +6 for the last two. With a rate of 0.5 the corrections are −3 and +3. The predictions are 14, 14, 20 and 20.

?write | 2. Define early stopping and patience. | Early stopping ends the training when the error on validation data no longer improves, and keeps the model from the best round. Patience is the number of rounds in a row without a new lowest validation error that are allowed before the training stops.

?write | 3. A leaf for log loss holds three customers with p = 0.5, 0.5 and 0.2 and outcomes 1, 1 and 0. Calculate the leaf value without a penalty. | The pushes y − p are 0.5, 0.5 and −0.2, together 0.8. The values p × (1 − p) are 0.25, 0.25 and 0.16, together 0.66. The leaf value is 0.8 ÷ 0.66 = 1.21, in log odds.

?write | 4. Why can a sum of stumps not describe an interaction? | Each stump asks about one column. All stumps about the same column add up to one curve. So the effect of a column is the same for all values of the others. In an interaction the effect depends on another column, and this needs at least two questions on one path.

?write | 5. Explain the gradient boosting algorithm for squared error, from the start value to the prediction for a new case. Include the learning rate and early stopping. | First divide the rows into training and validation rows. The model starts with the mean of the training outcomes. Each round calculates the residuals, real value minus present prediction. For squared error this is minus the slope of the loss. A small tree is trained on the residuals, and each leaf predicts their mean. Its output, multiplied by the learning rate, is added to the predictions. After every round the validation error is measured. If it has reached no new lowest value for a given number of rounds, the training stops, and the number of trees from the best round is kept. The model can then be trained again on all rows with this number. For a new case, the prediction is the start value plus the rate times the sum of all tree outputs. The final quality is measured on unused test rows.

?write | 6. A company reports: "Our boosting model with 3,000 trees and a rate of 0.3 has a training error of 0.4 minutes. On the test data we tried 40 settings, and the best one has an error of 6.9. A linear model has 6.5." Name the problems and describe a better procedure. | The training error is far below the test error, so the model has learned noise: 3,000 trees with a rate of 0.3 are too many. The test data chose among 40 settings, so even 6.9 is probably too good. And the linear model is better. A better procedure: divide the data into training, validation and test rows, with a split that respects customers and time. Fix a rate of about 0.05 to 0.1, use small trees, and let early stopping on the validation rows choose their number. Compare a few tree sizes on the validation rows. Then train both models on all training and validation rows, and compare them with the mean on new test rows, once. If the linear model is as good, use it, because it is simpler.

---
**Sources and further reading.** These pages were opened while this lesson was written. All data in the lesson is invented.

- scikit-learn user guide, section 1.11, *Ensembles: Gradient boosting, random forests*: bins, missing values, categories, monotonic rules, losses and shrinkage. [Open the guide](https://scikit-learn.org/1.6/modules/ensemble.html)
- scikit-learn reference, *HistGradientBoostingRegressor*: every setting with its default, and when early stopping is active. [Open the page](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)
- Jerome H. Friedman, *Greedy function approximation: A gradient boosting machine*, The Annals of Statistics 29(5), 2001: the original method, for squared, absolute and other losses. Only the summary page was opened. [Open the summary](https://www.doi.org/10.1214/AOS/1013203451)
- Tianqi Chen and Carlos Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016: penalties, leaf value, gain, missing values. Free to read. [Open the paper](https://arxiv.org/pdf/1603.02754)
- LightGBM documentation, *Features*: bins, leaf-wise growth, categories. [Open the page](https://lightgbm.readthedocs.io/en/latest/Features.html)
- Liudmila Prokhorenkova and others, *CatBoost: unbiased boosting with categorical features*: the leak of a row's own outcome, and the random order that prevents it. Free to read. [Open the paper](https://arxiv.org/pdf/1706.09516v4)

**A paper to read next:** Léo Grinsztajn, Edouard Oyallon and Gaël Varoquaux, *Why do tree-based models still outperform deep learning on tabular data?*, 2022. The version linked here is a preprint on arXiv, marked "under review", and free to read. [Open the paper](https://arxiv.org/pdf/2207.08815)

- **Why it matters:** it compares (in 2022) forests and boosting with neural networks on 45 data sets, gives every method the same chance to be tuned, and asks *why* the trees win.
- **Three words first:** *inductive bias* (what kind of pattern a method finds easily; not the bias of lesson 6), *uninformative feature* (a column that says nothing about the outcome), *random search* (trying random settings, lesson 13).
- **How to read it:** find the boosting models in Figures 1 and 2 first. Then read section 5, where the authors change the data in small ways and watch which models suffer. Very small and very large tables were not the subject.

=== exam | Gradient boosting exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: arrival times that learn from their errors
A courier company wants to predict the minutes of each delivery. Build a boosting machine from stumps, with early stopping and an honest report. Use numpy and pandas, without scikit-learn. The data is invented.

`X` is a DataFrame with numeric columns in their real units. Do not scale them. `y` is a list, an array or a Series with the minutes, in the same row order as `X`. Match them by position, not by index label, and do not change the inputs.

**Missing values:** this machine cannot use them. `best_stump`, `boost` and `predict` must raise a `ValueError` whose message contains the name of a column with a missing value. Only the columns that the function uses matter.

1. `best_stump(X, residual, min_leaf=5)`: the best single question for the residuals. Test every limit halfway between neighbouring different values. Rows with value ≤ limit go to "yes". Both sides must keep at least `min_leaf` rows. Choose the smallest total SSE around the two means, rounded to 6 decimals before you compare. For ties, take the column that comes first in `X`, then the smaller limit. Return the dictionary `{"column": ..., "limit": ..., "yes": ..., "no": ...}`, where yes and no are the unrounded mean residuals. If no limit is allowed, return `None`. A constant column has no limits, so it is never chosen.
2. `boost(X, y, rate=0.1, rounds=100, min_leaf=5)`: the model `{"start": mean of y, "rate": rate, "stumps": [...]}`. In each round, train a stump on y minus the present prediction, store it as `best_stump` returned it, and add rate × its output. Stop if `best_stump` returns `None`. With `rounds=0` the list is empty.
3. `predict(model, X, rounds=None)`: an array of unrounded predictions that uses only the first `rounds` stumps, or all of them for `None`. Find the columns by name: `X` may have another column order and extra columns.
4. `best_rounds(model, X_val, y_val, patience=10)`: the number of stumps with the smallest mean squared error on the validation rows. Test 0, 1, 2 and so on, and round each error to 6 decimals before you compare. For ties, keep the smaller number. Stop looking when `patience` numbers in a row have brought no new smallest error.
5. `fit_early(X, y, rate=0.1, max_rounds=200, patience=10, min_leaf=5)`: the rows at positions 4, 9, 14 and so on (every fifth row) are the validation rows. Train with `boost` on the other rows, find the best number with `best_rounds`, and return a model trained on **all** rows with exactly this number of rounds. This split is fair only if the rows are in random order, so mix them first if they are sorted.
6. `line(X, y, X_new)`: the predictions of a straight line for `X_new`, as an unrounded array. Put a column of ones in front of the columns of `X`, find the weights with `np.linalg.lstsq(A, y, rcond=None)`, and use the columns of `X_new` by name.
7. `report(model, X_new, y_new, line_pred)`: one sentence about new rows. A miss is a mean absolute error. Compare three misses, all unrounded: the model, the line (its predictions are `line_pred`), and always predicting `model["start"]`. Use the first rule that is true. If neither the model nor the line is **below 90%** of the miss of the mean, the advice is `keep the mean`. If the model is below 90% of the miss of the line, the advice is `use the model`. Otherwise it is `keep the line`: it is simpler and about as good. Return for example `"Average miss 4.9 minutes, a line 7.2, the mean 14.1: use the model"`, with one decimal for each number.

One limit of this machine: a stump asks about one column, so the effects of the columns are only added. It cannot learn that a kilometre costs more in the rush hour. For that, each tree needs at least two questions on a path.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | boosting
