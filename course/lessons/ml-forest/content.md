=== why | One bus, two answers
A bus company wants to know which buses are likely to break down in the next month, so that the workshop can check them first. It has last year's records of 600 buses: age, kilometres per day, engine temperature, oil quality, stops per day and brake condition.

A data scientist trains a full decision tree on a random draw from these records, as in lesson 10. For bus 17 it says "breakdown". She draws again, trains the same kind of tree, and bus 17 is now "fine". Which tree is right?

Her answer: do not choose. Train 200 trees, each on a slightly different sample, and **take the average**.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
def buses(n, seed):
    rng = np.random.default_rng(seed)
    age, km = rng.uniform(1, 15, n).round(1), rng.uniform(20, 120, n).round()
    temp, oil = rng.normal(90, 6, n).round(1), rng.uniform(0, 12, n).round(1)
    stops, brakes = rng.integers(50, 400, n), rng.uniform(1, 12, n).round(1)
    risk = (1.2 * (age > 9) + 1.4 * (oil > 8) + 1.4 * ((temp > 93) & (km > 70))
            + 1.2 * (brakes < 3) + 0.8 * ((stops > 280) & (age > 6)))
    fail = rng.random(n) < 1 / (1 + np.exp(4.2 - 2.2 * risk))
    return np.column_stack([age, km, temp, oil, stops, brakes]), fail.astype(int)
X, y = buses(600, 1)                            # last year's buses: learn from these
X_new, y_new = buses(4000, 2)                   # buses that nobody has looked at yet
print(f"always 'no breakdown'   {1 - y_new.mean():.3f}")
models = {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
          "one full tree": DecisionTreeClassifier(random_state=0),
          "one small tree": DecisionTreeClassifier(min_samples_leaf=20, random_state=0),
          "200 random trees": RandomForestClassifier(200, random_state=0)}
for name, model in models.items():
    print(f"{name:22}  {model.fit(X, y).score(X_new, y_new):.3f}")
```

The data is invented. In this data 39% of the new buses break down, so a model that always says "no breakdown" is right for 60.9%. One full tree reaches 75.3%, the same as a line. A small tree, limited as in lesson 10, reaches 78.1%. The average of 200 trees reaches 80.0%.

The step from 78.1% to 80.0% is small, and it has a price: nobody can read 200 trees. This lesson shows where the gain comes from, how to test it at almost no extra cost, and when it is not worth the price.

!def Ensemble | A model that combines the predictions of several models into one prediction, for example by averaging numbers or chances, or by counting votes.

?check | Two full trees, trained on two samples of the same buses, disagree about bus 17. What does a forest do? | It trains a third tree to decide between the two | It averages the answers of many such trees | It keeps the tree with the better training accuracy | It removes bus 17 from the data | 1 | One tree depends strongly on its sample. The average of many trees depends on it much less.

=== bag | Many samples, one average
Lesson 10 ended with a problem: deep trees are **unstable**. Change the data a little, and many rules change. In the words of lesson 6, a deep tree has low bias and high **variance**: it is right on average, but each single tree jumps around. (Bias here means "wrong on average over many samples". It is not the weight b of lesson 2.)

Averages are steadier than single values. So we would like to have many training sets, one tree for each. But we have only one table. The trick is to draw new tables from the old one.

!def Bootstrap sample | A sample of n rows, drawn at random **with replacement** from a table of n rows. Some rows appear several times, and others do not appear at all.

```anim Three small samples from six repairs
h = np.array([2, 3, 4, 7, 8, 12]); D = [[0, 1, 1, 3, 4, 4], [0, 2, 2, 3, 5, 5], [1, 1, 2, 3, 3, 4]]
F("Six repairs and their hours. The mean is 6.", T("one table"), P("repair", np.arange(1, 7)), P("hours", h))
for i, d in enumerate(D):
    c = np.bincount(np.array(d), minlength=6); miss = " and ".join(str(j + 1) for j in range(6) if c[j] == 0)
    F(f"Sample {i + 1}: draw six times and put each repair back. Repair{'s' if ' and ' in miss else ''} {miss} did not come up.", T(f"sample {i + 1}"), P("times drawn", c, hl=c > 1, ghost=c == 0), P("hours", h[d]), O("→"), P("mean", round(float(h[d].mean()), 2), hl=True))
m = np.array([round(float(h[d].mean()), 2) for d in D])
F("Three samples, three different answers. In bagging a tree gives each answer; here it is a simple mean.", T("three models"), P("answers", m, hl=np.ones(3, bool)))
F("Average the answers. One unusual draw no longer decides alone.", T("answers.mean()"), P("answers", m), O("→"), P("average", round(float(np.mean([h[d].mean() for d in D])), 2), mark=True))
```

The full recipe has three steps. **Draw** a bootstrap sample. **Train** a full tree on it. **Repeat** B times, and average the B answers. The method is called **bagging**, short for *bootstrap aggregating*.

!def Bagging | Training the same kind of model on many bootstrap samples of one table and averaging the predictions. For classes, average the chances or take the class with most votes.

?check | A table has 500 rows. How many rows does one bootstrap sample have, and are they all different? | 500, all different | About 316, all different | 500, with some rows repeated | 250, since half of the rows are kept back for the test | 2 | The sample is as long as the table. It is drawn with replacement, so repeats are normal.

---
How many rows are left out? One draw misses a certain row with the chance 1 − 1/n. All n draws must miss it:

!formula Chance that a row is left out | `(1 − 1/n)ⁿ`, which comes close to `1/e ≈ 0.368` when n is large. Here n is the number of rows, and also the number of draws; e ≈ 2.718 is the base of the natural logarithm.

```python
import numpy as np
rng = np.random.default_rng(1)
rows = np.array(["a", "b", "c", "d", "e", "f", "g", "h"])
for i in range(3):
    drawn = rng.choice(rows, 8, replace=True)
    out = sorted(set(rows) - set(drawn))
    print("sample", i + 1, ":", " ".join(sorted(drawn)), "  left out:", " ".join(out))

print("rows   share left out (formula)   share left out (one draw)")
for n in [8, 100, 1000, 100000]:
    left = 1 - len(np.unique(rng.integers(0, n, n))) / n
    print(f"{n:6} {(1 - 1 / n) ** n:14.3f} {left:26.3f}")
```

So each tree sees about **63%** of the different rows and misses about **37%**. With eight rows, a single draw can be far from that. With 100,000 rows it is almost exact.

The missing rows have a use: they can test the tree. That is the topic after the next one.

?check | You draw a bootstrap sample from 10,000 parcels. About how many parcels does it miss? | 3,680 | 6,320 | 1 | 5,000 | 0 | The share left out is about 0.368, so about 3,680 of the 10,000.

---
Does the average really help? It depends on one thing: do the models make **different** mistakes?

Think of ten people who guess the weight of a cow. If each makes an independent mistake, high and low guesses cancel. If all ten read the same wrong number first, the average is just as wrong as each guess. The **correlation** of the errors, written ρ (rho), measures this: 0 means independent, 1 means identical.

!formula Variance of an average | `Var(average) = ρ × σ² + (1 − ρ) × σ² / B`. Here B is the number of models, σ² is the variance of one model's prediction, and ρ is the correlation between the predictions of two models. All models have the same σ² and the same ρ.

Where does it come from? The variance of a sum counts each model once (B × σ²) and each pair of different models with their shared part (B × (B − 1) × ρ × σ²). Divide by B², and you get the formula.

```python
import numpy as np
rng = np.random.default_rng(3)
sd, repeats = 10, 20000                         # each model misses by about 10 minutes
print("correlation  models   formula   measured")
for rho in [0.0, 0.3, 0.8]:
    for B in [1, 10, 100]:
        shared = rng.normal(0, 1, (repeats, 1))              # the part all models have in common
        own = rng.normal(0, 1, (repeats, B))
        errors = sd * (np.sqrt(rho) * shared + np.sqrt(1 - rho) * own)
        formula = rho * sd ** 2 + (1 - rho) * sd ** 2 / B
        print(f"{rho:7} {B:10} {formula:10.1f} {errors.mean(axis=1).var():10.1f}")
```

- With ρ = 0, one hundred models reduce the variance from 100 to 1.
- With ρ = 0.3, they stop near 30. More models remove only the second part of the formula.
- With ρ = 0.8, the work is almost wasted: 80 of 100 remain.

```figure More models help quickly, then the shared mistakes set a floor
B = np.arange(1, 61); fig, ax = plt.subplots(figsize=(6, 3.4))
for r, c in [(.8, "#B42318"), (.3, "#2F5BD3"), (0, "#1F8A4F")]:
    ax.plot(B, r * 100 + (1 - r) * 100 / B, color=c, lw=2.4); ax.axhline(r * 100, color=c, lw=1, ls=":"); ax.text(60, r * 100 + 5, f"correlation {r:g}", color=c, ha="right", fontsize=11)
ax.set_ylim(-2, 104); ax.set_xlim(0, 61); ax.set_xlabel("number of models B", fontsize=11); ax.set_ylabel("variance of the average", fontsize=11); ax.set_title("One model has variance 100", fontsize=11, loc="left")
```

Bootstrap samples share many rows, so their trees are correlated. The next topic lowers ρ.

!def Correlation between trees | How strongly the predictions of two trees move together when the training sample and the random choices change. The higher it is, the less averaging helps.

?check | One tree has variance 40, and the correlation between trees is 0.25. What variance remains with a very large number of trees? | 0 | 10 | 40 | 30, which is the part of the variance that the trees do not share | 1 | The second part of the formula goes to zero. What stays is 0.25 × 40 = 10.

---
Now with real trees. The program below trains 200 trees by hand and compares two kinds: full trees, and trees with a single question.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
def buses(n, seed):
    rng = np.random.default_rng(seed)
    age, km = rng.uniform(1, 15, n).round(1), rng.uniform(20, 120, n).round()
    temp, oil = rng.normal(90, 6, n).round(1), rng.uniform(0, 12, n).round(1)
    stops, brakes = rng.integers(50, 400, n), rng.uniform(1, 12, n).round(1)
    risk = (1.2 * (age > 9) + 1.4 * (oil > 8) + 1.4 * ((temp > 93) & (km > 70))
            + 1.2 * (brakes < 3) + 0.8 * ((stops > 280) & (age > 6)))
    fail = rng.random(n) < 1 / (1 + np.exp(4.2 - 2.2 * risk))
    return np.column_stack([age, km, temp, oil, stops, brakes]), fail.astype(int)
X, y = buses(600, 1)
X_new, y_new = buses(4000, 3)                                  # other new buses than before

for name, setting in [("full trees", {}), ("trees with one question", {"max_depth": 1})]:
    rng = np.random.default_rng(0)
    chances = []
    for b in range(200):
        rows = rng.integers(0, 600, 600)                       # a bootstrap sample
        tree = DecisionTreeClassifier(random_state=b, **setting).fit(X[rows], y[rows])
        chances.append(tree.predict_proba(X_new)[:, 1])
    chances = np.array(chances)
    single = ((chances > 0.5) == y_new).mean()                 # average of the 200 single trees
    print(name, f"| average single tree {single:.3f}", end="")
    for B in [5, 25, 200]:
        print(f" | {B} trees {((chances[:B].mean(axis=0) > 0.5) == y_new).mean():.3f}", end="")
    print()
```

The full trees gain a lot: a single one is right for 73.0% of the new buses, and 25 of them together for 79.2%. After that the result only moves a little.

The trees with one question gain much less, from 68.8% to 70.4%. They have the opposite problem: high **bias**. Each of them sees one feature only, and an average of too simple answers is still too simple.

**Bagging lowers variance. It does not repair bias.** That is why the trees in a forest are grown deep, although one deep tree alone is a poor model. In scikit-learn, `BaggingClassifier` and `BaggingRegressor` do this for any kind of model.

```figure One tree draws islands around single buses; in the average of 200 they fade
from sklearn.tree import DecisionTreeClassifier
from matplotlib.colors import LinearSegmentedColormap
rng = np.random.default_rng(8); P = np.column_stack([rng.uniform(1, 15, 260), rng.uniform(0, 12, 260)]); r = np.where((P[:, 0] > 9) & (P[:, 1] > 5), .85, .15); y = (rng.random(260) < r).astype(int); gx, gy = np.linspace(1, 15, 150), np.linspace(0, 12, 150); G = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
T = lambda b: DecisionTreeClassifier(random_state=b); one = T(0).fit(P, y).predict_proba(G)[:, 1]; many = np.zeros(len(G))
for b in range(200): k = np.random.default_rng(b).integers(0, 260, 260).astype(int); many += T(b).fit(P[k], y[k]).predict_proba(G)[:, 1] / 200
cm = LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#EAF0FF", "#2F5BD3"]); fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True)
for a, z, t in [(ax[0], one, "one full tree"), (ax[1], many, "average of 200 trees")]:
    a.pcolormesh(gx, gy, z.reshape(150, 150), cmap=cm, vmin=0, vmax=1, rasterized=True); a.scatter(*P[y == 0].T, s=6, color="#8A92A6"); a.scatter(*P[y == 1].T, s=8, color="#16171B"); a.set_title(t, fontsize=11); a.set_xlabel("age (years)", fontsize=10.5)
    a.plot([9, 9, 15], [12, 5, 5], color="#B42318", lw=1.6, ls="--")
ax[0].set_ylabel("oil quality index", fontsize=10.5)
```

Darker blue means a higher estimated chance of a breakdown. Black points broke down. The dashed line is the true border in this invented data: only old buses with a high oil index are at high risk.

?check | You bag 500 straight-line models for a pattern that is strongly curved. What do you expect? | A curve that follows the pattern | A much lower error, because 500 models always know more than one | An error message | Still a poor fit, close to that of one line | 3 | The average of straight lines is a straight line. The problem is bias, and averaging does not remove it.

!key What bagging does | Draw bootstrap samples, grow a full tree on each, and average. The average keeps the low bias of deep trees and loses much of their variance. What remains is mostly the part of the mistakes that the trees share.

---
drill | bag

=== random | Make the trees different
Suppose that one feature is clearly the best, such as the patient's age. Then almost every bagged tree asks about age first. The trees look alike, and so do their mistakes.

A **random forest** adds one rule: at **every node**, the tree may look only at a few features, chosen at random for this node. Often the strongest feature is not among them, so other features get their turn.

```anim The same node in three trees
n = ["age", "stays", "alone", "blood"]; g = np.array([.12, .09, .04, .02])
F("One node, four features, and the gain of the best question for each. Age is the strongest.", T("all four features allowed"), P("gain", pd.DataFrame([g], columns=n, index=["gain"]), hl=[(0, 0)]))
F("In bagging every tree would choose age here. The trees are near copies of each other.", T("tree 1, 2, 3: age"), P("chosen", np.array([1, 1, 1]), hl=np.ones(3, bool)))
for t, k, w in [(1, [0, 2], 0), (2, [1, 3], 1), (3, [2, 1], 1)]:
    F(f"Tree {t} draws two features for this node: {n[k[0]]} and {n[k[1]]}. The better of the two is {n[w]}.", T(f"tree {t}: 2 of 4 features"), P("gain", pd.DataFrame([g], columns=n, index=["gain"]), mark=[(0, w)], ghost=[(0, j) for j in range(4) if j not in k]))
F("Now the trees start differently. At the next node each tree draws again.", T("tree 1: age, tree 2: stays, tree 3: stays"), P("first question about", pd.DataFrame([[1, 2]], columns=["age", "stays"], index=["trees"]), mark=[(0, 0), (0, 1)]))
```

The number of features tried at each node is called `max_features` in scikit-learn, and m in formulas. For classes, a usual value is the square root of the number of features. For numbers, scikit-learn uses all features by default, and one third is another common choice.

!def Random forest | An ensemble of decision trees in which each tree is grown on a bootstrap sample, and each question is chosen from a random subset of m features that is drawn anew at every node. The forest averages the trees.

!warn At every node, not for every tree | The m features are drawn again at each node. If one draw were made for the whole tree, most trees would never see the most useful features.

?check | A table has 16 features, and `max_features="sqrt"`. How many features may a node look at? | 16 | 8 | 4 | 1 | 2 | The square root of 16 is 4. The next node draws four features again, usually different ones.

---
The random choice has a price: each single tree gets worse, because it may miss the best question. So two effects work against each other.

We predict how many days a patient stays in a hospital, from nine invented features. Four of them are useless. Because the data is invented, we know the true pattern and can measure each tree's miss from it.

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
def true_days(X):
    return (3 + 4 * (X[:, 0] > 70) + 3 * (X[:, 1] > 2) * (X[:, 2] > 0.5)
            + 2 * np.sin(X[:, 3]) + 1.5 * X[:, 4])
def patients(n, seed):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(20, 95, n), rng.integers(0, 6, n), rng.uniform(0, 1, n),
                         rng.uniform(0, 6, n), rng.normal(0, 1, n), rng.normal(0, 1, (n, 4))])
    return X, true_days(X) + rng.normal(0, 2, n)
X, days = patients(400, 0)
X_new, _ = patients(1000, 1)
truth = true_days(X_new)
print("features per question  error of one tree  correlation  error of the forest")
for m in [9, 3, 1]:
    forest = RandomForestRegressor(100, max_features=m, random_state=0).fit(X, days)
    misses = np.array([t.predict(X_new) for t in forest.estimators_]) - truth
    corr = np.corrcoef(misses)[np.triu_indices(100, 1)].mean()
    print(f"{m:12} {(misses ** 2).mean():20.2f} {corr:15.2f} "
          f"{(misses.mean(axis=0) ** 2).mean():16.2f}")
```

Multiply the correlation by the error of one tree, and you get about the error of the forest: 0.27 × 7.94 ≈ 2.1. This is the formula of the last topic, at a large B.

- **9 features (bagging):** good trees, but they are more alike.
- **3 features:** each tree is worse, 9.52 against 7.94. But the correlation falls from 0.27 to 0.19, and the forest is better: 1.87 against 2.18.
- **1 feature:** the trees are now so weak that the forest loses. Many questions are about useless columns, so all trees miss the large effects in the same direction.

**A good forest needs trees that are good and different.** m is the dial between the two.

?check | You lower `max_features` from 9 to 3. What usually happens? | Each tree gets better, and the trees become more alike | Each tree gets worse, and the trees become less alike | Nothing, because a forest uses all of the features in the end | The forest needs fewer trees | 1 | Fewer choices per node make a single tree weaker. They also make the trees more different, which helps the average.

---
You already have the parts: `best_question`, `grow` and `predict` from lesson 10. The forest needs one new line. We use 300 invented patients and ask whether they come back within 30 days.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
def gini(y): return 2 * y.mean() * (1 - y.mean())
def best_question(X, y, columns):
    best = (gini(y), None, None)
    n, left = len(y), np.arange(1, len(y))
    for j in columns:
        order = X[:, j].argsort()
        x, t = X[order, j], y[order]
        p = t.cumsum()[:-1] / left                             # share of class 1 on the left
        q = (t.sum() - t.cumsum()[:-1]) / (n - left)           # ... and on the right
        after = (left * 2 * p * (1 - p) + (n - left) * 2 * q * (1 - q)) / n
        after[x[1:] == x[:-1]] = 1                             # equal values stay together
        i = after.argmin()
        if after[i] < best[0] - 1e-12:
            best = (after[i], j, (x[i] + x[i + 1]) / 2)
    return best
def grow(X, y, m, rng):
    if len(y) < 2: return y.mean()
    columns = rng.permutation(X.shape[1])[:m]                  # the new line: m random features
    _, j, limit = best_question(X, y, columns)
    if j is None: return y.mean()
    yes = X[:, j] <= limit
    return j, limit, grow(X[yes], y[yes], m, rng), grow(X[~yes], y[~yes], m, rng)
def predict(tree, X):
    if not isinstance(tree, tuple): return np.full(len(X), tree)
    j, limit, yes, no = tree
    return np.where(X[:, j] <= limit, predict(yes, X), predict(no, X))

def patients(n, seed):                                         # columns: 3 useful, 3 useless
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(20, 95, n), rng.integers(0, 6, n), rng.uniform(0, 1, n),
                         rng.normal(size=(n, 3))])
    score = -2.6 + 2 * (X[:, 0] > 70) + 0.6 * X[:, 1] + 1.8 * (X[:, 2] > 0.6)
    return X, (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
X, back = patients(300, 1)
X_new, back_new = patients(2000, 101)

rng = np.random.default_rng(0)
forest = []
for b in range(40):
    rows = rng.integers(0, 300, 300)
    forest.append(grow(X[rows], back[rows], 2, rng))
mine = np.mean([predict(t, X_new) for t in forest], axis=0)
model = RandomForestClassifier(40, max_features=2, random_state=0).fit(X, back)
theirs = model.predict_proba(X_new)[:, 1]
one = DecisionTreeClassifier(random_state=0).fit(X, back)
print("baseline:           ", round(max(back_new.mean(), 1 - back_new.mean()), 3))
print("one full tree:      ", round(one.score(X_new, back_new), 3))
print("40 trees by hand:   ", round(((mine > 0.5) == back_new).mean(), 3))
print("40 trees, scikit:   ", round(model.score(X_new, back_new), 3))
print("mean difference between the two chances:", abs(mine - theirs).mean().round(3))
each = [t.predict_proba(X_new)[:, 1] for t in model.estimators_]        # one row per tree
print("a scikit forest is the mean of its trees:", np.allclose(np.mean(each, axis=0), theirs))
```

Three details in the code:

- `best_question` sorts each column once and keeps running totals, which is much faster than a new count for each limit.
- `columns` is drawn inside `grow`, so each node gets its own m features.
- The prediction is the **mean of the chances**. scikit-learn does the same, while Breiman's first paper on random forests counts votes. With full trees the two are nearly equal.

The hand-made forest reaches 70.8% and the one from scikit-learn 71.5%. They draw different random numbers, so their chances differ a little for each patient. One full tree reaches 63.6%, and the baseline 52.7%.

In scikit-learn, `RandomForestClassifier` predicts classes and `RandomForestRegressor` predicts numbers. After `fit`, the list `estimators_` holds the single trees.

The data is an exercise in method. A model for real patients needs medical experts and careful tests.

!real Hospitals | A hospital can use such a forest to sort a call list: patients with the highest estimated chance of coming back get a phone call first. Staff decide what to do after the call.

?check | Four trees give a patient the chances 0.9, 0.4, 0.4 and 0.4. What does scikit-learn's forest predict at a limit of 0.5? | Class 0, by 3 votes to 1 | Class 0, because the middle chance is 0.4 | No class, since the four trees do not agree with each other | Class 1, because the mean is 0.525 | 3 | scikit-learn averages the chances: 2.1 / 4 = 0.525. Counting votes would give class 0.

!key Good and different | A random forest is bagging plus a random choice of m features at each node. A smaller m makes the trees less correlated, but each one weaker. The best m depends on the data.

---
drill | random

=== oob | A free test from the left-out rows
Each tree misses about 37% of the rows. For that tree these rows are **new**. So every row can be tested by the trees that never saw it.

!def Out-of-bag prediction | The average prediction for a training row, taken only over the trees whose bootstrap sample did not contain this row. The out-of-bag (OOB) score compares these predictions with the real outcomes of all training rows.

```anim Out-of-bag votes for five machines
y = np.array([1, 0, 0, 1, 0]); V = np.array([[1, 0, 0, 1, 1], [1, 0, 1, 1, 0], [0, 1, 0, 1, 0], [1, 0, 0, 0, 0]]); IN = np.array([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1], [1, 1, 0, 1, 0], [1, 0, 1, 0, 1]], bool)
c = ["m1", "m2", "m3", "m4", "m5"]; r = ["tree 1", "tree 2", "tree 3", "tree 4"]; D = pd.DataFrame(V, columns=c, index=r); g = [(i, j) for i in range(4) for j in range(5) if IN[i, j]]
F("Four trees vote on five machines: 1 means that it will fail. The real outcomes are 1, 0, 0, 1, 0.", T("all votes"), P("votes", D), P("real", y))
F("Fade each vote of a tree that was trained on this machine. It already knew the answer.", T("keep only rows that a tree did not see"), P("votes", D, ghost=g))
s = np.array([(V[~IN[:, j], j]).mean() for j in range(5)])
F("Average what is left in each column. Machine 2 was new for trees 1 and 4, and both say 0.", T("mean of the votes left"), P("votes", D, ghost=g, hl=[(0, 1), (3, 1)]), P("OOB chance", s, hl=np.arange(5) == 1))
F("Compare with the real outcomes at a limit of 0.5. An average of exactly 0.5 counts as 0 here.", T("(chance > 0.5) == real"), P("OOB chance", s), P("OOB class", (s > .5).astype(int)), P("real", y))
F("Four of five are right: the out-of-bag accuracy is 0.8. No row was kept back for this test.", T("mean"), P("right", (s > .5) == y, mark=(s > .5) == y, hl=(s > .5) != y), O("→"), P("OOB accuracy", float(((s > .5) == y).mean()), mark=True))
```

In scikit-learn, set `oob_score=True`. The result is in `oob_score_`: accuracy for classes and R² for numbers. `oob_decision_function_` holds the chances for each training row, and for numbers `oob_prediction_` holds the predictions. So you can calculate any other measure from them.

?check | Row 12 was in the samples of trees 1, 2 and 5 of a five-tree forest. Which trees give its out-of-bag prediction? | Trees 1, 2 and 5 | All five trees | Trees 3 and 4 | The best of the five trees | 2 | Only trees 3 and 4 did not see row 12 in training, so only for them it is a new case.

---
Let us check the result by hand. `estimators_samples_` gives the rows that trained each tree.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
def buses(n, seed):
    rng = np.random.default_rng(seed)
    age, km = rng.uniform(1, 15, n).round(1), rng.uniform(20, 120, n).round()
    temp, oil = rng.normal(90, 6, n).round(1), rng.uniform(0, 12, n).round(1)
    stops, brakes = rng.integers(50, 400, n), rng.uniform(1, 12, n).round(1)
    risk = (1.2 * (age > 9) + 1.4 * (oil > 8) + 1.4 * ((temp > 93) & (km > 70))
            + 1.2 * (brakes < 3) + 0.8 * ((stops > 280) & (age > 6)))
    fail = rng.random(n) < 1 / (1 + np.exp(4.2 - 2.2 * risk))
    return np.column_stack([age, km, temp, oil, stops, brakes]), fail.astype(int)
X, y = buses(600, 1)
forest = RandomForestClassifier(100, oob_score=True, random_state=0).fit(X, y)

total, count = np.zeros(600), np.zeros(600)
for tree, rows in zip(forest.estimators_, forest.estimators_samples_):
    out = np.ones(600, bool)
    out[rows.astype(int)] = False                      # these rows trained the tree
    total[out] += tree.predict_proba(X[out])[:, 1]
    count[out] += 1
print("trees that did not see a row: from", int(count.min()), "to", int(count.max()))
print("out-of-bag accuracy by hand:  ", ((total / count > 0.5) == y).mean().round(4))
print("out-of-bag accuracy, scikit:  ", round(forest.oob_score_, 4))
print("on the training rows:         ", forest.score(X, y))
cv = cross_val_score(RandomForestClassifier(100, random_state=0), X, y, cv=5)
print("5-fold cross-validation:      ", cv.mean().round(4))
X_later, y_later = buses(4000, 4)
print("4,000 new buses:              ", round(forest.score(X_later, y_later), 4))
```

- **On the training rows** the forest is 100% right. As with a single deep tree, this number says nothing.
- **Out-of-bag** it is right for 80.0%. On 4,000 new buses it is right for 80.15%.
- **Cross-validation** gives 79.3%, but it needs five more forests.

How does OOB compare with cross-validation (lesson 6)?

| | Out-of-bag | 5-fold cross-validation |
|---|---|---|
| extra models | none | five |
| works for | models trained on bootstrap samples | every model and whole pipelines |
| tests with | about 37% of the trees for each row | a complete forest trained on 80% of the rows |
| groups, time order | cannot respect them | can, with the right folds |

With only a few trees, a row is judged by even fewer: with 10 trees, about 4. Then the OOB error is too high, and some rows may have no OOB prediction at all. Use at least 100 trees.

One known weakness: on **very small** tables with equal classes and many weak features, the OOB error is too pessimistic. A study by Janitza and Hornung found a clear effect with 20 rows, and almost none with 1,000.

!warn OOB covers the forest, not your preparation | If you chose columns or filled missing values with all rows before you trained the forest, the OOB rows have already helped. Then the OOB score is too good. Cross-validate the whole pipeline instead (lesson 5).

?check | A forest has training accuracy 1.00, OOB accuracy 0.81 and a baseline of 0.62. What do you report as an estimate for new rows? | 1.00 | About 0.81 | 0.62 | The mean of 1.00 and 0.81 | 1 | The trees know their training rows. The OOB rows were new to the trees that judged them.

---
The left-out rows are only new if they are **independent** of the others. Energy companies measure each wind turbine many times. Below, each turbine has eight similar days, and the label "worn" is pure chance. So nobody can do better than about 50% on new turbines.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
rng = np.random.default_rng(0)
turbine = np.repeat(np.arange(40), 8)                          # 40 turbines, 8 days each
worn = rng.permutation([0, 1] * 20)[turbine]                   # invented: worn or not, by chance
own = rng.normal(size=(40, 6))                                 # each turbine has its own sound
X = own[turbine] + rng.normal(0, 0.3, (320, 6))                # 8 similar days
forest = RandomForestClassifier(100, oob_score=True, random_state=0)
print("out-of-bag accuracy:   ", round(forest.fit(X, worn).oob_score_, 2))
whole = cross_val_score(forest, X, worn, cv=GroupKFold(5), groups=turbine)
print("whole turbines left out:", whole.mean().round(2))
```

The OOB score is 0.94, and it is worthless. When a day is left out, other days of the same turbine are almost always in the sample. The trees recognise the *turbine*, not the wear. `GroupKFold` from lesson 6 leaves out whole turbines and gives 0.57 here. With only 40 turbines, that is within chance.

The same happens with several visits of one patient, several photos of one machine, or rows in time order: the trees are then tested on yesterday while they already know tomorrow.

!real Wind farms | A wind farm can collect data for months and still have only 40 independent cases, because it has 40 turbines. The number of groups, not the number of rows, says how much you know about new turbines.

?check | A clinic has 5 blood tests from each of 300 patients and wants a model for **new** patients. Which score can you trust? | The OOB score, because the trees did not see these rows | The training score | The OOB score with 1,000 trees, since more trees make it exact | A score with whole patients left out | 3 | A left-out test has sister tests of the same patient in the sample. More trees do not change that.

!key A free test, with conditions | The OOB score tests each row with the trees that did not see it. It costs almost nothing and is close to cross-validation. It is wrong for groups, for time order, and when columns were prepared with all rows.

---
drill | oob

=== settings | The settings that matter
Random forests are popular because the default settings often give a good result. Still, you should know five settings.

| Setting | Default in scikit-learn 1.6 | When to change it |
|---|---|---|
| `n_estimators`, the number of trees | 100 | more trees until the score stops moving |
| `max_features`, features per node | √ of the number for classes, all for numbers | the first one to tune |
| `min_samples_leaf` | 1 | larger for noisy outcomes, steadier chances, smaller files |
| `max_samples`, rows drawn per tree | as many as the table has | smaller for speed on large tables |
| `class_weight` | none | rare classes, see below |

**The number of trees** is not a setting to tune. More trees never make the forest more complex: the average only settles down. This differs from boosting (lesson 12), where too many trees do harm. We train 600 trees once and cut them into separate small forests.

```python
import numpy as np, pickle
from sklearn.ensemble import RandomForestClassifier
def buses(n, seed):
    rng = np.random.default_rng(seed)
    age, km = rng.uniform(1, 15, n).round(1), rng.uniform(20, 120, n).round()
    temp, oil = rng.normal(90, 6, n).round(1), rng.uniform(0, 12, n).round(1)
    stops, brakes = rng.integers(50, 400, n), rng.uniform(1, 12, n).round(1)
    risk = (1.2 * (age > 9) + 1.4 * (oil > 8) + 1.4 * ((temp > 93) & (km > 70))
            + 1.2 * (brakes < 3) + 0.8 * ((stops > 280) & (age > 6)))
    fail = rng.random(n) < 1 / (1 + np.exp(4.2 - 2.2 * risk))
    return np.column_stack([age, km, temp, oil, stops, brakes]), fail.astype(int)
X, y = buses(600, 1)
X_val, y_val = buses(2000, 5)
big = RandomForestClassifier(600, random_state=0).fit(X, y)
chance = np.array([t.predict_proba(X_val)[:, 1] for t in big.estimators_])
print("trees  forests  mean accuracy  lowest  highest")
for B in [1, 5, 20, 100, 200]:
    groups = chance.reshape(600 // B, B, 2000).mean(axis=1)    # separate small forests
    acc = ((groups > 0.5) == y_val).mean(axis=1)
    print(f"{B:5} {len(acc):8} {acc.mean():14.3f} {acc.min():7.3f} {acc.max():8.3f}")
for leaf in [1, 5, 20]:
    f = RandomForestClassifier(100, min_samples_leaf=leaf, random_state=0).fit(X, y)
    nodes = sum(t.tree_.node_count for t in f.estimators_)
    print(f"min_samples_leaf={leaf:2}: {nodes:6} nodes, {len(pickle.dumps(f)) / 1e6:.1f} MB,",
          "accuracy", round(f.score(X_val, y_val), 3))
```

Look at the lowest and highest accuracy. Forests of 5 trees run from 73.1% to 77.6%: the same data, the same settings, only other random numbers. With 100 trees the range is less than one point.

```figure Both errors fall quickly with the first trees and then settle
from sklearn.ensemble import RandomForestClassifier
def buses(n, seed):
    r = np.random.default_rng(seed); age, km = r.uniform(1, 15, n).round(1), r.uniform(20, 120, n).round(); temp, oil = r.normal(90, 6, n).round(1), r.uniform(0, 12, n).round(1); stops, br = r.integers(50, 400, n), r.uniform(1, 12, n).round(1)
    k = 1.2 * (age > 9) + 1.4 * (oil > 8) + 1.4 * ((temp > 93) & (km > 70)) + 1.2 * (br < 3) + .8 * ((stops > 280) & (age > 6)); return np.column_stack([age, km, temp, oil, stops, br]), (r.random(n) < 1 / (1 + np.exp(4.2 - 2.2 * k))).astype(int)
X, y = buses(600, 1); V, v = buses(2000, 5); f = RandomForestClassifier(300, random_state=0).fit(X, y); s = np.zeros(600); c = np.zeros(600); a = np.zeros(2000); o, w, B = [], [], []
for b, (t, k) in enumerate(zip(f.estimators_, f.estimators_samples_), 1):
    m = np.ones(600, bool); m[k.astype(int)] = False; s[m] += t.predict_proba(X[m])[:, 1]; c[m] += 1; a += t.predict_proba(V)[:, 1]
    if b >= 5 and (b < 30 or b % 5 == 0): q = c > 0; o.append(100 * ((s[q] / c[q] > .5) != y[q]).mean()); w.append(100 * ((a / b > .5) != v).mean()); B.append(b)
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.plot(B, o, color="#2F5BD3", lw=2.2, label="out-of-bag error"); ax.plot(B, w, color="#16171B", lw=2, label="error on 2,000 other buses"); ax.legend(fontsize=11, frameon=False); ax.set_xlabel("number of trees", fontsize=11); ax.set_ylabel("error (%)", fontsize=11); ax.set_ylim(15, 30); ax.set_yticks([15, 20, 25, 30])
```

In the chart, the OOB error ends about two points below the error on other buses. Both are estimates from a limited number of rows, so such a gap is normal.

**Cost.** Training time grows with trees × features per node × rows × log(rows), for each level of the trees. The trees do not depend on each other, so a computer with several processors can train them at the same time: that is the setting `n_jobs`, which the browser cannot use. Every prediction must walk through every tree.

**Memory.** A full tree has up to 2 × rows nodes, so 500 full trees on a million rows can need many gigabytes. In the example, `min_samples_leaf=20` makes the stored model about six times smaller and costs only 0.4 points of accuracy.

?check | The accuracy of a forest is 0.84 with 200 trees and 0.84 with 800 trees. Which one do you use? | 200 trees | 800 trees, because more trees always increase the accuracy | Neither; try 50,000 trees | The one with the higher training accuracy | 0 | The average has settled. The larger forest needs four times the time and memory for the same result.

---
**Features per node and leaf size** decide how good and how different the trees are. The OOB error can choose them, without cross-validation. We predict the monthly rent of invented flats, where four columns are useful and six are not.

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
def flats(n, seed):
    rng = np.random.default_rng(seed)
    size, age = rng.uniform(30, 150, n), rng.uniform(0, 80, n)
    centre, floor = rng.uniform(0, 15, n), rng.integers(0, 8, n)
    rent = (250 + 9 * size - 3 * age - 25 * centre + 150 * (centre < 3) + 60 * (floor > 4)
            + rng.normal(0, 120, n))
    return np.column_stack([size, age, centre, floor, rng.normal(size=(n, 6))]), rent
def rmse(a, b): return np.sqrt(np.mean((a - b) ** 2))
def forest(m, leaf):
    return RandomForestRegressor(60, max_features=m, min_samples_leaf=leaf, oob_score=True,
                                 random_state=0)
X, rent = flats(500, 2)                                        # 4 useful columns, 6 useless ones
table = {}
print("out-of-bag RMSE     leaf 1   leaf 5   leaf 20")
for m in [1, 3, 10]:
    for leaf in [1, 5, 20]:
        table[m, leaf] = rmse(forest(m, leaf).fit(X, rent).oob_prediction_, rent)
    print(f"max_features={m:2}", "".join(f"{table[m, leaf]:9.0f}" for leaf in [1, 5, 20]))
best = min(table, key=table.get)
X_test, rent_test = flats(2000, 3)                             # new flats, used once
print("chosen (max_features, leaf):", best)
print("RMSE on new flats:", round(rmse(forest(*best).fit(X, rent).predict(X_test), rent_test)),
      "  always the mean rent:", round(rmse(rent.mean(), rent_test)))
```

With one random feature per node, most questions are about useless columns, and the error is far higher: 228 against 138. Here all ten features per node are best. So "always take the square root" is a starting point, not a law. A good plan: try a few values, such as the square root, a third and all of them.

The lowest of nine OOB errors is a little too good, because we picked it. That is why the chosen forest gets one final test on 2,000 new flats. It misses by about 140 euros. The noise in this data is 120, so not much more can be learned.

A study of tuning by Probst, Wright and Boulesteix says that random forests work reasonably well with default values in most cases, and that tuning can still improve them.

?check | You have 100 columns and expect only 3 of them to be useful. Why can a very small `max_features` do harm? | The forest needs more memory for each of its trees | The trees become too similar | Most nodes see only useless columns | It leads to missing values | 2 | With two random columns of 100, a node rarely sees one of the three useful ones. Its question then follows noise.

---
**Rare classes.** A web shop wants to find orders that were paid with a stolen card: 6.7% of its invented orders. A check costs 4 euros. A missed bad order costs 40 euros. If every check costs a and every miss costs m, check when the chance is at least a / m = 0.1 (lesson 4).

`class_weight="balanced"` gives each class the same total weight in the Gini calculation. Watch what it does with full trees and with larger leaves.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
def orders(n, seed):
    rng = np.random.default_rng(seed)
    amount, hour, days = rng.exponential(60, n), rng.integers(0, 24, n), rng.exponential(30, n)
    X = np.column_stack([amount, hour, days, rng.normal(size=(n, 3))])
    s = (-5.6 + 0.02 * amount + 1.8 * (hour < 6) + 0.6 * X[:, 3]
         + 1.5 * ((amount > 100) & (days > 40)))
    return X, (rng.random(n) < 1 / (1 + np.exp(-s))).astype(int)
X, bad = orders(2000, 0)
X_new, bad_new = orders(6000, 1)
print(f"bad orders: {bad_new.mean():.1%}")
print("leaf  weights    mean chance | limit 0.5: found  cost | limit 0.1: found  cost")
for leaf, weight in [(1, None), (1, "balanced"), (10, None), (10, "balanced")]:
    m = RandomForestClassifier(80, min_samples_leaf=leaf, class_weight=weight, random_state=0)
    p = m.fit(X, bad).predict_proba(X_new)[:, 1]
    print(f"{leaf:4}  {str(weight):9} {p.mean():11.3f}", end=" ")
    for limit in [0.5, 0.1]:
        check = p >= limit
        cost = 4 * check.sum() + 40 * (~check & (bad_new == 1)).sum()
        print(f"| {(check & (bad_new == 1)).sum() / bad_new.sum():16.0%} {cost:5}", end=" ")
    print()
print("cost with no checks at all:", 40 * bad_new.sum())
```

- At the usual limit of 0.5, the default forest finds only 27% of the bad orders.
- **With full trees the weights do not help**: 14%. The leaves are nearly pure in both cases, so weights change the questions, but hardly the chances.
- With at least 10 orders in a leaf, the weights work: 60% are found at 0.5. But the mean chance is now 0.180, although only 6.7% of the orders are bad. **These numbers are no longer honest chances.** So the limit from the costs fails: at 0.1 this forest checks far too much and costs 13,924.
- Without weights, leaves of 10 and the limit of 0.1 cost 8,616, against 16,120 without checks. That is close to the best result here, and the chances keep their meaning.

So first move the limit, and use weights only if you need them. Lesson 14 goes deeper. We compared settings on these 6,000 orders, so the final cost must be measured on other orders.

!warn Weights change the meaning of a chance | After weighting, 0.5 does not mean "one in two". Do not put such a number into a cost rule or show it to a customer as a probability.

?check | A forest with balanced weights gives an order the chance 0.45. The share of bad orders is 5%. What is true? | 45 of 100 such orders are bad | The real chance is probably much lower | The order is certainly fine, because 0.45 is below the limit of 0.5 | The forest is broken | 1 | Balanced weights act as if both classes were equally common, so chances for the rare class are too high.

---
**Extra trees.** `ExtraTreesClassifier` and `ExtraTreesRegressor` go one step further. For each feature at a node they do not search the best limit: they draw **one random limit** and keep the best of these random questions. The trees are even less alike, and training is faster, because nothing must be sorted. By default each tree uses the whole table, so there is no OOB score unless you set `bootstrap=True`. Try them as an alternative: sometimes they win, sometimes they lose.

!def Extremely randomised trees | An ensemble of trees in which each node compares random limits, one for each of m random features, instead of searching for the best limit.

**No extrapolation.** Every tree predicts means of training outcomes (lesson 10), so the average of trees cannot leave their range either. A sports club grows every year and wants to forecast its visitors for year 4.

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(4)
day = np.arange(1460)                                          # four years of a sports club
temp = 12 - 9 * np.cos(2 * np.pi * day / 365) + rng.normal(0, 3, 1460)
weekend = (day % 7 >= 5).astype(int)
visits = (300 + 0.25 * day + 70 * weekend - 60 * (temp > 22) - 80 * weekend * (temp > 15)
          + rng.normal(0, 20, 1460))
X = np.column_stack([day, temp, weekend])
past, last = day < 1095, day >= 1095                           # train on 3 years, test on year 4
def miss(guess): return round(abs(visits[last] - guess).mean(), 1)

line = LinearRegression().fit(X[past], visits[past])
new = lambda: RandomForestRegressor(100, min_samples_leaf=5, random_state=0)
forest = new().fit(X[past], visits[past])
rest = visits[past] - line.predict(X[past])                    # what the line leaves over
both = new().fit(X[past], rest)
print("mean of the past:     ", miss(visits[past].mean()))
print("line:                 ", miss(line.predict(X[last])))
print("forest:               ", miss(forest.predict(X[last])))
print("line, then forest:    ", miss(line.predict(X[last]) + both.predict(X[last])))
print("highest day in the past:       ", visits[past].max().round())
print("highest forecast of the forest:", forest.predict(X[last]).max().round())
print("highest real day in year 4:    ", visits[last].max().round())
```

```figure In year 4 the club grows, but the forest stays at the level of year 3
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(4); d = np.arange(1460); t = 12 - 9 * np.cos(2 * np.pi * d / 365) + rng.normal(0, 3, 1460); w = (d % 7 >= 5).astype(int); v = 300 + .25 * d + 70 * w - 60 * (t > 22) - 80 * w * (t > 15) + rng.normal(0, 20, 1460); X = np.column_stack([d, t, w]); p = d < 1095
N = lambda: RandomForestRegressor(100, min_samples_leaf=5, random_state=0); f = N().fit(X[p], v[p]); l = LinearRegression().fit(X[p], v[p]); r = N().fit(X[p], v[p] - l.predict(X[p])); W = lambda z: pd.Series(z).rolling(28).mean()
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.axvspan(3, 4, color="#EAF0FF"); ax.plot(d / 365, W(v), color="#16171B", lw=2, label="real visitors"); q = d[~p]; z = np.r_[v[p], f.predict(X[~p])]; ax.plot(q / 365, W(z)[q], color="#B42318", lw=2.2, label="forest"); z = np.r_[v[p], l.predict(X[~p]) + r.predict(X[~p])]; ax.plot(q / 365, W(z)[q], color="#2F5BD3", lw=2, ls="--", label="line, then forest")
ax.legend(fontsize=10.5, frameon=False, loc="upper left"); ax.set_xticks(range(5)); ax.set_xlabel("years since the start", fontsize=11); ax.set_ylabel("visitors (28-day mean)", fontsize=10.5); ax.set_ylim(290, 760); ax.text(3.5, 305, "forecast", ha="center", fontsize=10.5, color="#2F5BD3")
```

The forest misses by 46.8 visitors a day, much worse than the simple line with 24.7. Its highest forecast is 641, although the club had days with 667 before and 766 later. The cure is the one from lesson 10: let the **line** take the trend, and let the forest learn what is left over. Together they miss by 16.9.

?check | A forest is trained on flats that cost 100,000 to 600,000. A new flat is really worth 900,000. What will the forest say? | Close to 900,000 | Exactly 350,000, the middle | At most 600,000 | It gives no answer, because the flat lies outside of the training range | 2 | Each tree gives a mean of training prices, so neither a tree nor their average can go above the highest one.

!key Which settings to touch | Take enough trees until the score settles. Then try max_features and the leaf size with the OOB error. For rare classes move the limit first. For trends beyond the old range, add a line.

---
drill | settings

=== read | What did the forest use?
Nobody can read 200 trees. So we ask questions from the outside. The first one is: which features matter?

**Impurity importance**, `feature_importances_`, is the average over all trees of the importance that you know from lesson 10. It is ready after training, but it has the same two faults: it is measured on the training rows, and it favours columns with many different values.

**Permutation importance** (Data Science lesson 10) is fairer: shuffle one column in data that the forest has not seen, and look how much the score falls.

```anim Shuffle one column and count the damage
y = np.array([1, 1, 0, 0, 1]); a = np.array([9, 8, 2, 3, 7]); s = np.array([2, 8, 9, 3, 7]); p = (a > 5).astype(int); q = (s > 5).astype(int)
F("Five new pumps. The model says: failure if vibration is above 5. It is right for all five.", T("score before"), P("vibration", a), P("model", p), P("real", y), O("→"), P("accuracy", 1.0, mark=True))
F("Shuffle the vibration column. The values stay the same, but they now belong to other pumps.", T("rng.permutation(vibration)"), P("before", a), O("→"), P("shuffled", s, hl=np.ones(5, bool)))
F("Predict again with the shuffled column. Do not train again.", T("model.predict(shuffled)"), P("model", q, hl=q != y), P("real", y), O("→"), P("accuracy", float((q == y).mean()), hl=True))
F("The fall is the importance of vibration: 1.0 − 0.6 = 0.4.", T("before - after"), P("before", 1.0), O("−"), P("after", 0.6), O("="), P("importance", 0.4, mark=True))
F("Shuffle a column that the model never uses, such as the colour: the predictions stay the same.", T("colour"), P("before", 1.0), O("−"), P("after", 1.0), O("="), P("importance", 0.0, mark=True))
```

!formula Permutation importance | `importance of column j = s − mean(s₁, ..., s_K)`. Here s is the score of the trained model on unseen data, and s₁ to s_K are its scores after K separate shuffles of column j.

?check | Before the shuffle R² is 0.72. After three shuffles of a column it is 0.60, 0.64 and 0.62. What is its permutation importance? | 0.62 | 0.10 | 0.72 | 0.30, the sum of the three falls | 1 | The mean after shuffling is 0.62, and 0.72 − 0.62 = 0.10.

---
**Related columns** are the difficult case. A farm measures soil moisture with two sensors that stand next to each other. Harvest depends on moisture, nitrogen and clay soil. The field number is random.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
rng = np.random.default_rng(3)
n = 1200
wet = rng.normal(30, 6, n)                                     # soil moisture in percent
df = pd.DataFrame({"sensor_a": wet + rng.normal(0, 1, n),
                   "sensor_b": wet + rng.normal(0, 1, n),      # almost the same information
                   "nitrogen": rng.normal(50, 10, n),
                   "clay": rng.integers(0, 2, n),
                   "field_id": rng.permutation(n)})
crop = (40 + 0.9 * (wet - 30) + 0.35 * (df["nitrogen"] - 50) + 3 * df["clay"]
        + rng.normal(0, 4, n))
A, a, B, b = df[:700], crop[:700], df[700:], crop[700:]
forest = RandomForestRegressor(100, max_features=2, random_state=0).fit(A, a)
perm = permutation_importance(forest, B, b, n_repeats=10, random_state=0)
print("R2 on new fields:", round(forest.score(B, b), 3))
print(pd.DataFrame({"impurity": forest.feature_importances_,
                    "permutation": perm.importances_mean}, index=df.columns).round(3))
order = rng.permutation(len(B))
for group in [["sensor_a"], ["sensor_b"], ["sensor_a", "sensor_b"]]:
    mixed = B.copy()
    mixed[group] = B[group].to_numpy()[order]                  # shuffle the columns together
    fall = forest.score(B, b) - forest.score(mixed, b)
    print("fall in R2 when shuffled:", group, round(fall, 3))
one = RandomForestRegressor(100, max_features=2, random_state=0)
one.fit(A.drop(columns="sensor_b"), a)
print("R2 of a new forest without sensor_b:", round(one.score(B.drop(columns="sensor_b"), b), 3))
```

Read the table in three steps.

1. **The field number.** Impurity importance puts it above clay: 0.081 against 0.041. But clay is real and the field number is noise. Permutation gets it right: −0.003 for the field number, which is zero apart from chance.
2. **Nitrogen against moisture.** Sensor b seems to matter much less than nitrogen. But the forest splits the credit between two near copies. If you shuffle one sensor, the other still tells the forest about moisture. Shuffle **both together**, and R² falls by 0.94: moisture is by far the most important information.
3. **Can we save a sensor?** Yes. A new forest without sensor b reaches 0.691, the same as before. Being important to *this* forest is not the same as being needed.

So look at the correlations first. Shuffle related columns as a group, or keep one of each group. Compute importance only for a model that beats its baseline: a bad model says nothing about the world.

!warn Two small numbers can hide a large one | When two columns carry the same information, each can look unimportant. Never delete both because each has a low importance. Remove one, train again, and look at the score.

!real Farming | A farm can use this test before it buys more sensors: train with and without the second sensor, and compare the scores on new fields.

?check | Two near copies of a column each have permutation importance 0.01. What should you do before you delete them? | Delete both, because the values are tiny | Multiply the values by two | Shuffle both together and look at the fall | Train a forest with more trees, until one of the two copies wins clearly | 2 | Each copy covers for the other. Only a joint shuffle shows what their shared information is worth.

---
Importance says *that* a feature matters, but not *how*. For that, change the feature yourself and watch the prediction. Set the temperature of **every** home to 5 °C, predict, and take the mean. Do the same for other temperatures. The result is a **partial dependence** curve.

!def Partial dependence | The mean prediction of a model over a set of rows when one feature is set to the same value in all rows and the other features keep their real values. Shown for several values, it gives a curve.

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence
rng = np.random.default_rng(6)
n = 800
temp, people = rng.uniform(-5, 30, n), rng.integers(1, 6, n)
area, solar = rng.uniform(40, 200, n), rng.integers(0, 2, n)
use = (4 + 0.012 * area * np.clip(16 - temp, 0, None) + 2 * people - 3 * solar
       + rng.normal(0, 2, n))                                  # kWh a day for each home
X = np.column_stack([temp, people, area, solar])
forest = RandomForestRegressor(60, min_samples_leaf=5, random_state=0).fit(X[:500], use[:500])
new = X[500:]
print("R2 on 300 new homes:", round(forest.score(new, use[500:]), 3))
def average_at(rows, t):
    copy = rows.copy()
    copy[:, 0] = t                                             # every home at the same temperature
    return forest.predict(copy).mean()
small, large = new[new[:, 2] < 80], new[new[:, 2] > 160]
for t in [-5, 5, 15, 25]:
    print(f"{t:3} °C: all homes {average_at(new, t):5.1f}   under 80 m² "
          f"{average_at(small, t):5.1f}   over 160 m² {average_at(large, t):5.1f}")
sk = partial_dependence(forest, new, [0], grid_resolution=5, method="brute")
mine = [average_at(new, t) for t in sk["grid_values"][0]]
print("same as scikit-learn:", np.allclose(sk["average"][0], mine))
```

```figure The forest found that cold matters more in large homes
from sklearn.ensemble import RandomForestRegressor
rng = np.random.default_rng(6); n = 800; t, pe = rng.uniform(-5, 30, n), rng.integers(1, 6, n); ar, so = rng.uniform(40, 200, n), rng.integers(0, 2, n); u = 4 + .012 * ar * np.clip(16 - t, 0, None) + 2 * pe - 3 * so + rng.normal(0, 2, n); X = np.column_stack([t, pe, ar, so]); f = RandomForestRegressor(60, min_samples_leaf=5, random_state=0).fit(X[:500], u[:500]); N = X[500:]; g = np.linspace(-5, 30, 36)
def pdp(R):
    o = []
    for v in g: c = R.copy(); c[:, 0] = v; o.append(f.predict(c).mean())
    return o
fig, ax = plt.subplots(figsize=(6, 3.4))
for R, c, w, l in [(N[N[:, 2] > 160], "#2F5BD3", 2.2, "over 160 m²"), (N, "#16171B", 2.8, "all homes"), (N[N[:, 2] < 80], "#8A92A6", 2.2, "under 80 m²")]: ax.plot(g, pdp(R), color=c, lw=w, label=l)
ax.legend(fontsize=11, frameon=False); ax.set_ylim(0, 55); ax.set_xlabel("outside temperature (°C)", fontsize=11); ax.set_ylabel("predicted kWh a day", fontsize=11)
```

The curve falls until about 16 °C and is flat after that: heating stops. The slope is much steeper for large homes. The single curve for "all homes" hides this difference, so draw it for groups as well.

Two limits. The curve shows what the **model** does, not what would happen if you changed the world. And if two features are related, some combinations are impossible, such as a snowy day at 30 °C. The forest still answers, but from trees that have never seen such a case. Lesson 22 has better tools for this.

?check | A partial dependence curve shows a higher predicted sale price for homes with a new kitchen. What may you say? | The model predicts more for homes with a new kitchen | A new kitchen raises the price by this amount | Every home would sell for more if its owner put in a new kitchen before the sale | The kitchen is the most important feature | 0 | The curve describes the model. Homes with new kitchens may differ in other ways that are not in the data.

---
**When is a forest the right choice?** We test four models on two invented patterns, with few and with many rows. The noise has a standard deviation of 1, so no model can get below an RMSE of about 1. `HistGradientBoostingRegressor` is a fast boosting model, which lesson 12 explains.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
def straight(X): return 3 * X[:, 0] + 2 * X[:, 1] - X[:, 2]
def rules(X): return 5 * (X[:, 0] > 0) * (X[:, 1] > 0) + 3 * (X[:, 2] > 0.5) * X[:, 3]
print("true pattern  rows   mean   line  forest  boosting   (RMSE on 2,000 new rows)")
for name, f in [("straight", straight), ("rules", rules)]:
    for n in [80, 2000]:
        rng = np.random.default_rng(n)
        X, X_new = rng.normal(size=(n, 8)), rng.normal(size=(2000, 8))
        y, y_new = f(X) + rng.normal(0, 1, n), f(X_new) + rng.normal(0, 1, 2000)
        row = [np.sqrt(np.mean((y_new - y.mean()) ** 2))]
        for m in [LinearRegression(), RandomForestRegressor(50, max_features=4, random_state=0),
                  HistGradientBoostingRegressor(random_state=0)]:
            row.append(np.sqrt(np.mean((y_new - m.fit(X, y).predict(X_new)) ** 2)))
        print(f"{name:12} {n:5} {row[0]:6.2f} {row[1]:6.2f} {row[2]:7.2f} {row[3]:9.2f}")
```

- If the pattern is **straight**, the line wins, with 80 rows and with 2,000.
- If the pattern consists of **rules and combinations**, the tree ensembles win. With 2,000 rows they come close to the noise.
- With only 80 rows, all models are far from the best possible result.

| Choose ... | when ... |
|---|---|
| a line (lessons 2, 3 and 6) | the effects are steady, rows are few, you must explain each weight, or new cases go beyond the old range |
| one small tree (lesson 10) | people must read and follow the rules |
| a random forest | you need a strong result quickly, with little tuning and a free OOB test |
| boosting (lesson 12) | the last bit of accuracy pays for careful tuning, or the model file must be small |

A benchmark by Grinsztajn, Oyallon and Varoquaux compared methods on 45 tables. On tables of about 10,000 rows, tree ensembles such as random forests and XGBoost still did better than deep learning. So a forest is a sensible second model for a table, after the baseline and the line. For images, sound and long texts, neural networks are usually the better start.

Some practical points. Forests do not need scaled features. In scikit-learn 1.6 they accept missing values, as single trees do. Their chances are averages of many trees and are not always well calibrated: check them before you use them as probabilities (lesson 15).

!real Banks | A bank can train a forest next to its logistic regression for loans. If the forest is clearly better, some combinations of features matter. The bank can add these to the simpler model, which is easier to explain to a customer.

?check | On new data a line has RMSE 5.1 and a forest 5.0, with a standard error of about 0.2. The result must be explained to customers. What do you choose? | The forest, since the number is smaller | The line | Neither, because the two models disagree | A forest with ten times as many trees | 1 | The difference is within the noise of the measurement, and the line is easier to explain.

!key Ask the forest from outside | Use permutation importance on unseen data, shuffle related columns together, and draw partial dependence for groups. All of this describes the model, not causes.

---
drill | read

=== mistakes | Mistakes to watch for
- **Showing the training accuracy.** A forest of full trees is almost perfect on its own rows. Show the OOB score or a test score.
- **Trusting OOB for repeated patients, machines or time order.** Leave out whole groups, or test on later data.
- **Tuning the number of trees.** Take enough until the score settles, and spend your time on `max_features` and the leaf size.
- **Expecting growth.** A forest never predicts beyond its training outcomes.
- **Using 0.5 for a rare class.** Take the limit from the costs or from the number of checks that people can do.
- **Reading weighted chances as probabilities.** Class weights push them up.
- **Ranking features with `feature_importances_` alone.** An identifier can look better than a real cause.
- **Deleting two related columns because each looks weak.** Shuffle them together first.
- **Skipping the line.** If a simple model is as good, use the simple model.

=== summary | Summary
| Idea | Remember |
|---|---|
| bootstrap sample | n draws with replacement; about 63% of the rows are in, 37% out |
| bagging | average of full trees on bootstrap samples; lowers variance, not bias |
| variance of an average | ρσ² + (1 − ρ)σ² / B |
| random forest | bagging + m random features at each node |
| m (`max_features`) | smaller: less alike, but weaker trees |
| out-of-bag | test each row with the trees that did not see it |
| number of trees | more is steadier, not more complex |
| `min_samples_leaf` | larger: smaller files, steadier chances |
| extra trees | random limits; even less alike, faster |
| extrapolation | impossible; add a line for the trend |
| permutation importance | score before − mean score after shuffling, on unseen data |
| partial dependence | mean prediction with one feature set to a value |

**Interview questions.** *How is a random forest different from bagged trees?* It also draws a random subset of features at each node, which makes the trees less correlated. *Why does averaging help?* Mistakes that the trees do not share cancel out, so the variance falls. *Can a forest overfit?* Not by adding trees. But its trees can follow noise, so larger leaves can help on noisy data. *What is the OOB score?* Each row is tested by the trees whose sample did not contain it. *When is it wrong?* With groups, with time order, and after preparation with all rows. *Why grow the trees deep?* Deep trees have low bias, and averaging takes care of the variance. *Why can `feature_importances_` mislead?* It uses the training rows and favours columns with many values, and related columns share the credit. *Forest or boosting?* A forest is easy to train and hard to spoil. Boosting often gets a little further, but it needs tuning.

---
**Exam practice.** Write your answer first, then open the model answer. Questions 1 to 4 are short. Questions 5 and 6 need a longer answer.

?write | 1. What is a bootstrap sample? About what share of the rows does it leave out, and why? | It is a sample of n rows drawn with replacement from a table of n rows. One draw misses a given row with the chance 1 − 1/n. All n draws miss it with the chance (1 − 1/n) to the power n, which is close to 1/e, about 0.368, for large n. So about 37% of the rows are left out.

?write | 2. Single trees have variance 20 and their correlation is 0.4. Calculate the variance of the average of 10 trees, and the value that it approaches with very many trees. | Var = ρσ² + (1 − ρ)σ² / B = 0.4 × 20 + 0.6 × 20 / 10 = 8 + 1.2 = 9.2. With very many trees the second part disappears and 8 remains.

?write | 3. Why does a random forest look at only some of the features at each node? | If one feature is much stronger than the others, bagged trees almost all start with it. Their mistakes are then similar, and averaging helps little. A random subset at each node gives other features a turn. The trees become less correlated, so the average has a lower variance. Each single tree becomes a little weaker, so the subset must not be too small.

?write | 4. A table holds 10 recordings from each of 60 patients. Why is the out-of-bag score too good for new patients, and what do you do instead? | When one recording is left out of a sample, other recordings of the same patient are usually still in it. The tree can recognise the patient, so the row is not really new. I use cross-validation that keeps all recordings of a patient in one fold, for example GroupKFold.

?write | 5. Describe how a random forest for a yes/no outcome is trained, how it predicts, and how its out-of-bag accuracy is calculated. | For each of B trees, draw a bootstrap sample of n rows. Grow a tree on it: at every node draw m features at random, test the possible limits of these features only, and take the question with the largest fall in impurity. Usually the tree grows until its leaves are pure or reach a minimum size. To predict, send the new case down every tree, take the share of class 1 in each leaf, and average the B shares. If the average is above the limit, for example 0.5, predict class 1. (The first paper lets the trees vote instead.) For the out-of-bag accuracy, go through the training rows. For each row use only the trees whose sample did not contain it, average their chances, and compare the class with the real outcome. The share of correct rows is the out-of-bag accuracy.

?write | 6. A forest for house prices has a training R² of 0.98, an OOB R² of 0.85, and a poor result on this year's houses. The feature "house number" has the third highest impurity importance. Name possible reasons and say what you would do. | A high training score is normal for a forest and proves nothing. The OOB rows come from the same years as the training rows, so OOB does not show the effect of time. If prices have risen, the forest cannot predict above the old prices, because each leaf is a mean of old outcomes. I would test on the latest year, compare with a line, and let a line or a price index take the trend while the forest learns the rest. The house number has many different values, and impurity importance favours such columns on the training rows. I would check it with permutation importance on unseen houses, and remove it if it does not help. Then I would compare the new model with the old one and with the baseline on the same later houses.

---
**Sources and further reading.** These pages were opened while this lesson was written. All data in the lesson is invented.

- Leo Breiman, *Random Forests*, University of California, Berkeley, January 2001, on the author's page: the definition, strength and correlation, out-of-bag estimates, and importance by shuffling. [Open the PDF](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf)
- scikit-learn user guide, section 1.11, *Ensembles*: averaging of chances, `max_features`, number of trees, memory, extra trees, bagging, and the two faults of impurity importance. [Open the guide](https://scikit-learn.org/1.6/modules/ensemble.html)
- scikit-learn reference, *RandomForestClassifier*: default settings, class weights, out-of-bag attributes. [Open the page](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- scikit-learn user guide, section 4.2, *Permutation feature importance*: the calculation, unseen data, and related columns. [Open the guide](https://scikit-learn.org/1.6/modules/permutation_importance.html)
- Philipp Probst, Marvin Wright and Anne-Laure Boulesteix, *Hyperparameters and Tuning Strategies for Random Forest*, 2018, on arXiv, free to read (we read the summary): which settings exist, and how well the default values work. [Open the page](https://arxiv.org/abs/1804.03515)
- Léo Grinsztajn, Edouard Oyallon and Gaël Varoquaux, *Why do tree-based models still outperform deep learning on tabular data?*, 2022, arXiv preprint, free to read (we read the summary): the comparison on 45 tables. [Open the page](https://arxiv.org/abs/2207.08815)

**A paper to read next:** Silke Janitza and Roman Hornung, *On the overestimation of random forest's out-of-bag error*, PLoS ONE, 2018. It is a published journal article and free to read. [Open the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6078316)

- **Why it matters:** many people treat the OOB error as exact. The authors show when it is too high, find the reason, and propose a simple change: draw each class in its right share.
- **Three words first:** *mtry* (another name for m, the features per node), *null case* (a simulation in which no feature has any effect), *stratified* (each sample keeps the shares of the classes, as in lesson 6).
- **How to read it:** start with the summary. Then ask yourself: in a small sample with equal classes, which class is more common among the rows that are left out? Look for the answer in the part about the sources of the bias. At the end, compare the numbers of rows in the study with your own tables.

=== exam | Random forests exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a forest that plans machine visits
A factory has a few technicians and many machines. Each month they can visit some machines before these fail. Build a small random forest that says which ones, and that proves it is worth using. Use NumPy only, without scikit-learn. The data is invented, and the model is an exercise.

`X` is a 2-D array of numbers, with one row for each machine. Columns may have any unit, may be constant, and may contain missing values (`np.nan`). `y` is an array of 0 and 1 without missing values, where 1 means "failed". Failures may be rare.

A **leaf** is a number: the share of failures in it. A **node** is a tuple `(column number, limit, yes side, no side)`. A row goes to the yes side if its value ≤ limit. **A missing value always goes to the no side**, in training and in prediction.

1. `best_question(X, y, columns, min_leaf)`: the best question as `(column number, limit)`. Test only the column numbers in the list `columns`, and every limit halfway between neighbouring different known values. Rows with a missing value belong to the no side. Both sides need at least `min_leaf` rows. The gain is the Gini before, minus the weighted Gini after; round it to 10 decimals before you compare. For ties, take the column that comes first in `columns`, then the smaller limit. Return `None` if no allowed question has a gain above 0.
2. `grow(X, y, m, depth, min_leaf, rng)`: a tree. Return a leaf (a plain number, not rounded) if `depth` is 0 or all labels are equal. Otherwise list the columns that have at least two different known values in these rows, in rising order. If there are none, return a leaf. Draw `rng.permutation(that list)[:m]` and pass it to `best_question`. If the answer is `None`, return a leaf. Otherwise grow the yes side first, then the no side, each with `depth − 1` and the same `rng`.
3. `walk(tree, X)`: a 1-D array with the leaf value that each row reaches. A tree can be a single leaf.
4. `train(X, y, trees=50, m=None, depth=4, min_leaf=3, seed=0)`: a list with one tuple `(tree, out)` for each tree. For tree number b (from 0), make `rng = np.random.default_rng(seed + b)` and draw `rows = rng.integers(0, n, n)`, where n is the number of rows. Grow the tree on these rows with the same `rng`. `out` is the sorted list of row numbers that were not drawn. If `m` is `None`, use the square root of the number of columns, rounded down.
5. `chances(forest, X, oob=False)`: the mean of the trees' answers for each row. With `oob=True`, `X` must be the training table: use only the trees that have the row in `out`, and give `np.nan` to a row that no tree left out.
6. `report(y, chance, visit, failure)`: compare the forest with the simple rules. A visit costs `visit` and always prevents the failure; a failure without a visit costs `failure`. Ignore rows whose chance is missing. Visit a machine if its chance ≥ `visit / failure`. The cost of the forest is the number of visits × `visit` + the failures without a visit × `failure`. The baseline is the cheaper of two rules, "visit nobody" and "visit everybody"; if they cost the same, take "visit nobody". Return one sentence, with costs in the format `:g`:
   `"Use the forest: 14 visits cost 400 in all, against 900 for the rule 'visit nobody'."` if the forest is cheaper than the baseline, otherwise
   `"Keep the rule 'visit nobody': it costs 900, and the forest 950."`
   If no row has a chance, return `"No machine has a chance yet: train more trees."`

`best_question` runs many times. Testing each limit in a loop is fast enough for the tests; the version with sorting and running totals from this lesson is faster.

Judge your forest with `report(y, chances(forest, X, oob=True), visit, failure)`. This is fair only if each machine appears once in the table: rows of the same machine would know each other.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | machineforest
