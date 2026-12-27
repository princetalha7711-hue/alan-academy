=== why | Which pump will fail next?
A water company has 1,000 pumps. Each one reports its temperature and its vibration. The company wants to know which pumps are likely to fail in the next month, so that a technician can visit them first.

An experienced technician says: "A hot pump is not a problem. A shaking pump is not a problem. A hot pump that shakes is a problem. And if it shakes very hard, I do not care about the temperature." This is not a weighted sum of two numbers. It is a short list of **questions**.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
rng = np.random.default_rng(10)
n = 1000
temp = rng.uniform(40, 90, n).round()
vib = rng.uniform(0, 10, n).round(1)
risky = ((temp > 70) & (vib > 4)) | (vib > 8.5)
fail = np.where(rng.random(n) < 0.08, ~risky, risky).astype(int)     # 8% do the opposite
X = np.column_stack([temp, vib])
X_tr, X_te, y_tr, y_te = train_test_split(X, fail, test_size=0.3, random_state=0,
                                          stratify=fail)

tree = DecisionTreeClassifier(max_leaf_nodes=4, random_state=0).fit(X_tr, y_tr)
line = LogisticRegression().fit(X_tr, y_tr)
print("always 'no failure': ", round(1 - y_te.mean(), 3))
print("logistic regression: ", round(line.score(X_te, y_te), 3))
print("decision tree:       ", round(tree.score(X_te, y_te), 3))
print(export_text(tree, feature_names=["temp", "vib"]))
```

The data is invented, so we know the true rule. The tree found it from examples: its limits of 70.5, 4.05 and 8.35 are close to the true 70, 4 and 8.5. The model of lesson 3 draws one straight border and gets 81% right. The tree gets 93% right, and the technician can read it.

That is the strength of a **decision tree**. Its weakness is that it learns noise very easily.

!def Decision tree | A supervised model that predicts an outcome by asking a series of questions about the features of a case. Each inner node tests one feature, each branch is an answer, and each leaf gives a prediction.

?check | Why does the tree beat logistic regression on the pumps? | It was trained on more pumps | The risk depends on a combination of conditions, not on one weighted sum | A tree always beats a linear model | Logistic regression cannot be used when there are two different features in the data | 1 | Heat matters only when the pump also shakes. A tree can ask the second question only where it is needed.

=== split | What is a good question?
First, four words. The first question is at the **root**. Every place where a question is asked is a **node**. The two ways out are **branches**. A place without a further question is a **leaf**, and it gives the prediction.

A good question sends different kinds of cases to different sides. To compare questions, we need a number for "how mixed is this group?". The most common one is **Gini impurity**:

!formula Gini impurity | `Gini = 1 − (p₁² + p₂² + ... + pₖ²)`. Here k is the number of classes and pᵢ is the share of the cases in the group that belong to class i. For two classes this is 1 − p₁² − p₂².

- A group with only one class is **pure**: Gini = 1 − 1 − 0 = 0.
- A group that is half and half is as mixed as two classes can be: Gini = 1 − 0.25 − 0.25 = 0.5.

In words: draw one case from the group, put it back, and draw again. Gini is the chance that the two cases have different classes.

!def Leaf | A node of a tree with no further question. It gives one prediction to all cases that reach it.

!def Gini impurity | A measure of how mixed the classes in a group are: 1 minus the sum of the squared class shares. It is 0 for a pure group, and at most 0.5 when there are two classes.

?check | A leaf holds 8 loans that were repaid and 2 that were not. What is its Gini impurity? | 0.80, because eight of the ten loans belong to the larger class | 0.20 | 0.68 | 0.32 | 3 | 1 − 0.8² − 0.2² = 1 − 0.64 − 0.04 = 0.32.

---
A clinic wants to know who misses appointments. Here are ten invented patients: the days they waited for the appointment, and whether they missed it (1) or came (0). The question to test is "Did the patient wait 10 days or less?"

```anim Scoring one question by hand
g = lambda y: 1 - y.mean() ** 2 - (1 - y.mean()) ** 2
F("The left side: four patients who waited 10 days or less. One of the four missed the appointment.", T("wait <= 10"), P("days", np.array([2, 3, 5, 8])), P("missed", np.array([0, 0, 0, 1]), hl=np.array([0, 0, 0, 1], bool)))
F("Gini of the left side: 1 − 0.75² − 0.25² = 0.375.", T("1 - 0.75**2 - 0.25**2"), P("Gini left", 0.375, hl=True))
F("The right side: six patients. Four of the six missed the appointment.", T("wait > 10"), P("days", np.array([12, 15, 20, 25, 30, 40])), P("missed", np.array([0, 1, 1, 0, 1, 1]), hl=np.array([0, 1, 1, 0, 1, 1], bool)))
F("Gini of the right side: 1 − 0.333² − 0.667² = 0.444.", T("1 - (2/6)**2 - (4/6)**2"), P("Gini right", 0.444, hl=True))
F("Take the average, weighted by the number of patients on each side.", T("4/10 * 0.375 + 6/10 * 0.444"), P("left part", 0.15), O("+"), P("right part", 0.267), O("="), P("after", 0.417, hl=True))
F("Before the question, five of ten missed: Gini 0.5. The question removes 0.083. This is its gain.", T("0.5 - 0.417"), P("before", 0.5), O("−"), P("after", 0.417), O("="), P("gain", 0.083, mark=True))
```

The weights matter. Without them, a question that puts one single patient on a pure side would look excellent.

!formula Gain of a question | `gain = I(all) − (n_yes / n) × I(yes) − (n_no / n) × I(no)`. Here I is the impurity of a group, n is the number of cases before the question, and n_yes and n_no are the numbers of cases on the two sides.

!def Gain | The impurity of a group before a question, minus the average impurity of the two sides after it, where each side is weighted by its share of the cases.

?check | A question splits 100 cases into 90 with Gini 0.40 and 10 with Gini 0. What is the impurity after the question? | 0.36 | 0.40 | 0.04, since only ten of the hundred cases are in the pure group | 0.20 | 0 | 90/100 × 0.40 + 10/100 × 0 = 0.36. The large side has most of the weight.

---
A second measure of mixing is **entropy**. It comes from information theory and is measured in bits.

!formula Entropy | `entropy = −(p₁ × log₂ p₁ + ... + pₖ × log₂ pₖ)`. Here pᵢ is the share of class i in the group, and log₂ is the logarithm with base 2. A class with share 0 adds nothing.

Why not simply count the errors? Because that misses real progress. Look at two questions for the same 800 cases:

```python
import numpy as np
def gini(p): return 1 - p ** 2 - (1 - p) ** 2
def entropy(p): return 0.0 if p in (0, 1) else -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
def error(p): return min(p, 1 - p)

# (size of a side, share of class 1 on that side)
questions = {"A": [(400, 0.25), (400, 0.75)], "B": [(600, 4 / 6), (200, 0.0)]}
for name, sides in questions.items():
    scores = [sum(n * f(p) for n, p in sides) / 800 for f in (error, gini, entropy)]
    print(name, "error %.3f   gini %.3f   entropy %.3f" % tuple(scores))
```

```figure Gini and entropy reward purity more than the error does
p = np.linspace(0.001, 0.999, 300); fig, ax = plt.subplots(figsize=(5.4, 3.1))
ax.plot(p, -(p * np.log2(p) + (1 - p) * np.log2(1 - p)) / 2, color="#8A92A6", lw=2); ax.plot(p, 1 - p ** 2 - (1 - p) ** 2, color="#2F5BD3", lw=2.4); ax.plot(p, np.minimum(p, 1 - p), color="#16171B", lw=1.8, ls="--")
ax.text(0.03, 0.42, "entropy ÷ 2", color="#6B7180", fontsize=9.5); ax.text(0.79, 0.40, "Gini", color="#2F5BD3", fontsize=9.5); ax.text(0.5, 0.2, "error", color="#16171B", fontsize=9.5, ha="center")
ax.annotate("", (0.27, 0.275), (0.43, 0.215), arrowprops=dict(arrowstyle="->", color="#16171B", lw=.8)); ax.set_ylim(0, .56); ax.set_xlabel("share of class 1 in the group"); ax.set_ylabel("impurity"); ax.set_title("Curved measures fall faster near a pure group", fontsize=10.5, loc="left")
```

Both questions leave 25% errors. But B creates a pure group of 200 cases: that work is finished. Gini and entropy both prefer B. The two usually lead to similar trees. Gini is the default in scikit-learn; `criterion="entropy"` gives the other one.

!def Entropy | A measure of how mixed a group is, in bits: minus the sum of share × log₂(share) over the classes. It is 0 for a pure group and 1 for two equal classes.

?check | Two questions leave the same number of errors, but one of them creates a large pure group. What does Gini do? | It cannot compare them | It prefers the question with the more equal sides | It prefers the question with the pure group | It treats the two as equal | 2 | The Gini curve bends, so a pure group is worth more than two groups that are both a little better.

---
Which limits should we test for a number such as days of waiting? Only the points **halfway between neighbouring values**. Every limit between 5 and 8 gives the same two groups, so one test is enough.

A fast program sorts the cases once. Then it moves one case at a time to the left side and keeps running totals.

```python
import numpy as np
wait   = np.array([2, 3, 5, 8, 12, 15, 20, 25, 30, 40])          # already sorted
missed = np.array([0, 0, 0, 1, 0, 1, 1, 0, 1, 1])
n = len(wait)
n_left = np.arange(1, n)                       # cases on the left after each step
ones_left = missed.cumsum()[:-1]               # missed appointments on the left
p_left = ones_left / n_left
p_right = (missed.sum() - ones_left) / (n - n_left)
after = n_left / n * 2 * p_left * (1 - p_left) + (1 - n_left / n) * 2 * p_right * (1 - p_right)
limits = (wait[1:] + wait[:-1]) / 2
for t, a in zip(limits, after):
    print(f"wait <= {t:4}: {a:.3f}", "<- best" if a == after.min() else "")
```

For two classes, Gini is the same as 2 × p × (1 − p), which is shorter to write. The best question is "wait ≤ 6.5": three patients on the left, all of whom came. With only ten patients this is an exercise, not evidence.

A tree looks only at the **order** of the values. So you do not need to scale the features, and one extreme value does no harm: 40 days or 4,000 days gives the same groups.

If a column has repeated values, two equal values can never be separated. Test only between *different* values.

?check | You change a feature from euros to thousands of euros and train the tree again. What happens to the groups that it makes? | They become smaller | They change, because Gini depends on the unit | They stay the same | They become less accurate | 2 | The order of the values is unchanged, so the same cases go left and right. Only the number written in the question changes.

!key What makes a good question | A good question makes both sides purer. Measure each side with Gini or entropy, weight it by its size, and take the question with the largest gain. Only the order of a feature's values matters.

---
drill | split

=== grow | Ask, divide, repeat
One question is rarely enough. The method for growing a tree is short:

1. Try every feature and every limit. Keep the question with the largest gain.
2. Divide the cases into two groups.
3. Do the same again inside each group, until a **stopping rule** says stop.

A method that uses itself on smaller parts is called **recursive**. A farmer sorts apples: which ones can be sold as grade A? The eight apples below are invented.

```anim Growing a tree for eight apples
w = [120, 135, 140, 160, 165, 170, 180, 190]; s = [12, 14, 10, 9, 13, 12, 10, 14]; a = [0, 0, 0, 0, 1, 1, 0, 1]
d = pd.DataFrame([[165, 13, 1], [170, 12, 1], [180, 10, 0], [190, 14, 1]], columns=["weight", "sugar", "A"], index=["e", "f", "g", "h"])
F("Four light apples and four heavy ones. Three of the eight are grade A. Gini at the root is 0.469.", T("start"), P("light", pd.DataFrame([[120, 12, 0], [135, 14, 0], [140, 10, 0], [160, 9, 0]], columns=["weight", "sugar", "A"], index=list("abcd"))), P("heavy", d))
F("The best limit for sugar is 11. The impurity after it would be 0.3.", T("sugar <= 11"), P("after", 0.3))
F("The best limit for weight is 162.5. The impurity after it would be 0.188. Weight wins and becomes the root.", T("weight <= 162.5"), P("sugar", 0.3), P("weight", 0.188, hl=True))
F("The left group is pure: none of the light apples is grade A. It becomes a leaf.", T("weight <= 162.5"), P("grade A", np.array([0, 0, 0, 0]), mark=np.ones(4, bool)))
F("The right group is still mixed: Gini 0.375. Ask again, using only these four apples.", T("weight > 162.5"), P("heavy apples", d, hl=[(2, 2)]))
F("Now sugar ≤ 11 separates them perfectly. Both sides are pure, so the tree is finished.", T("sugar <= 11"), P("yes", np.array([0]), mark=True), P("no", np.array([1, 1, 1]), mark=np.ones(3, bool)))
```

Sugar was the weaker question for all apples, but the perfect one for heavy apples. A tree finds such combinations by itself. In a linear model you must add them yourself.

!def Recursive splitting | A method that divides the training cases into two groups with the best question, and then applies the same step to each group until a stopping rule is met.

!real Sorting on a farm | A packing station can print a small tree as a card with two or three questions. Workers can then sort fruit in the same way at every table, and a supervisor can check each step.

?check | Where does the second question of a branch get its data from? | Only from the cases that reached this branch | From new cases that are collected after the first question has been chosen | From all training cases | From the test data | 0 | Each node sees only its own part. This is why deep nodes decide from very few cases.

---
The whole method fits in about twenty lines of NumPy. A leaf is stored as the share of class 1. A node is stored as four things: the feature, the limit, the "yes" side and the "no" side.

```python
import numpy as np
X = np.array([[120, 12], [135, 14], [140, 10], [160, 9],
              [165, 13], [170, 12], [180, 10], [190, 14]])
y = np.array([0, 0, 0, 0, 1, 1, 0, 1])

def gini(y):
    return 2 * y.mean() * (1 - y.mean())

def best_question(X, y):
    best = (gini(y), None, None)                       # a question must beat the group itself
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])                    # sorted, without repeats
        for limit in (values[1:] + values[:-1]) / 2:
            yes = X[:, j] <= limit
            after = yes.mean() * gini(y[yes]) + (~yes).mean() * gini(y[~yes])
            if after < best[0] - 1e-12:
                best = (after, j, limit)
    return best

def grow(X, y, depth):
    after, j, limit = best_question(X, y)
    if depth == 0 or j is None:
        return float(y.mean())                         # a leaf
    yes = X[:, j] <= limit
    return j, float(limit), grow(X[yes], y[yes], depth - 1), grow(X[~yes], y[~yes], depth - 1)

def predict(tree, row):
    while isinstance(tree, tuple):
        j, limit, yes, no = tree
        tree = yes if row[j] <= limit else no
    return tree

tree = grow(X, y, depth=3)
print(tree)
print("175 g, sugar 13:", predict(tree, [175, 13]))
print("175 g, sugar  9:", predict(tree, [175, 9]))
```

Read the printed tree from the outside in. Feature 0 is weight, with limit 162.5. Yes gives 0.0. No leads to feature 1, sugar, with limit 11.

?check | A leaf holds 12 training cases, and 9 of them are class 1. What does the tree give for a new case that lands there? | A new question | Class 1, with an estimated chance of 1.0 | The class of the nearest of the 12 cases | Class 1, with an estimated chance of 0.75 | 3 | The leaf's largest class is the prediction, and its share, 9 of 12, is the estimated chance.

---
In scikit-learn the same method is `DecisionTreeClassifier`. Let us check that it agrees with the code by hand, on 400 invented apples of which some have the wrong grade.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(4)
X = np.column_stack([rng.normal(160, 25, 400), rng.normal(12, 2, 400)])
good = (X[:, 0] > 150) & (X[:, 1] > 11)
y = np.where(rng.random(400) < 0.1, ~good, good).astype(int)

def gini(y): return 2 * y.mean() * (1 - y.mean())
def grow(X, y, depth):
    best = (gini(y), None, None)
    for j in range(X.shape[1]):
        v = np.unique(X[:, j])
        for t in (v[1:] + v[:-1]) / 2:
            m = X[:, j] <= t
            g = m.mean() * gini(y[m]) + (~m).mean() * gini(y[~m])
            if g < best[0] - 1e-12: best = (g, j, t)
    if depth == 0 or best[1] is None: return float(y.mean())
    m = X[:, best[1]] <= best[2]
    return best[1], best[2], grow(X[m], y[m], depth - 1), grow(X[~m], y[~m], depth - 1)
def predict(t, row):
    while isinstance(t, tuple): t = t[2] if row[t[0]] <= t[1] else t[3]
    return t

train, test = np.arange(300), np.arange(300, 400)
mine = grow(X[train], y[train], 2)
model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X[train], y[train])
p_mine = np.array([predict(mine, row) for row in X[test]])
p_model = model.predict_proba(X[test])[:, 1]
print("first question, by hand:     ", mine[0], round(float(mine[1]), 2))
print("first question, scikit-learn:", model.tree_.feature[0], model.tree_.threshold[0].round(2))
print("largest difference in the 100 predictions:", abs(p_mine - p_model).max().round(6))
print("accuracy:", model.score(X[test], y[test]))
print("baseline:", max(y[test].mean(), 1 - y[test].mean()))
```

The two trees are the same. When two questions are equally good, scikit-learn chooses between them at random, so set `random_state` to get the same tree every time.

```figure A tree cuts the space into boxes: good for steps, clumsy for slopes
from sklearn.tree import DecisionTreeClassifier
from matplotlib.colors import ListedColormap
rng = np.random.default_rng(5); P = rng.uniform(0, 10, (260, 2)); fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True); g = np.linspace(0, 10, 250); G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
for a, y, k, t in [(ax[0], ((P[:, 0] > 4) & (P[:, 1] > 3)).astype(int), 3, "The rule has steps: 3 leaves"), (ax[1], (P.sum(1) > 10).astype(int), 10, "The rule is a slope: 10 leaves")]:
    m = DecisionTreeClassifier(max_leaf_nodes=k, random_state=0).fit(P, y); a.contourf(g, g, m.predict(G).reshape(250, 250), levels=[-.5, .5, 1.5], colors=["#F4F5F7", "#EAF0FF"]); a.contour(g, g, m.predict(G).reshape(250, 250), levels=[.5], colors="#2F5BD3", linewidths=1.6)
    a.scatter(*P[y == 0].T, s=9, color="#8A92A6"); a.scatter(*P[y == 1].T, s=9, color="#2F5BD3"); a.set_title(t, fontsize=10); a.set_xlabel("feature 1")
ax[1].plot([0, 10], [10, 0], color="#B42318", lw=1.3, ls="--"); ax[0].set_ylabel("feature 2")
```

Every question uses **one** feature, so every border is horizontal or vertical. If the true border is a slope (the dashed line), the tree needs many steps to follow it. A linear model describes the same border with one line.

?check | The true border between two classes is a straight diagonal line. What does this mean for a tree? | It finds the line with its first question | It needs many small steps to follow the line | It works better than a linear model | It cannot be trained | 1 | Each question cuts along one feature. A diagonal must be built from many small horizontal and vertical pieces.

---
When does growing stop? Without extra rules, only when a leaf is pure or its cases have identical features. You can stop earlier, for example at a maximum depth. But stopping too early has a risk, because the method is **greedy**: it takes the best question *now* and never looks ahead.

Here is a case where that matters. A field does well if dry soil is watered, or if wet soil is not watered.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
wet     = np.tile([0, 0, 1, 1], 25)
watered = np.tile([0, 1, 0, 1], 25)
healthy = (wet != watered).astype(int)
X = np.column_stack([wet, watered])
for name, settings in [("one question        ", dict(max_depth=1)),
                       ("two questions deep  ", dict(max_depth=2)),
                       ("stop if gain < 0.01 ", dict(min_impurity_decrease=0.01))]:
    m = DecisionTreeClassifier(random_state=0, **settings).fit(X, healthy)
    print(name, "leaves:", m.get_n_leaves(), " accuracy:", m.score(X, healthy))
```

The first question alone gains nothing: wet fields and dry fields are both 50% healthy. Only the second question brings the result. A rule such as "stop when the gain is small" would give up at the root. Our own `grow` has this weakness too: it stops when no question has a gain above 0, so it returns one leaf here. scikit-learn goes on, because it also accepts a question with a gain of 0. This is one reason to grow a large tree first and then **prune** it, which is the next topic.

What does growing cost? With n cases, each level of the tree needs about (number of features) × n × log(n) steps, mostly for sorting. The finished tree needs little memory: only its questions and leaves are kept, not the training cases.

!def Greedy method | A method that takes the best step at each moment and never revises earlier steps. The final result is not guaranteed to be the best possible one.

?check | Why can "stop when the gain is small" be a bad rule? | It forces the tree to use every one of the features at least once before it is allowed to stop | Small gains are always caused by noise | A weak question can open the way to a very strong one | It makes training much slower | 2 | In the field example the first gain is zero, but the two questions together are perfect.

!key Growing a tree | Take the best question, divide the cases, and repeat inside each part. The method is greedy: it never looks ahead and never goes back. A leaf predicts its largest class and gives that class's share as the estimated chance.

---
drill | grow

=== prune | Cut back what does not help
A lender wants to know which loans are likely to be paid late, so that a member of staff can talk to the applicant first. We use 900 invented loans with three features: income in thousands, debt as a share of income, and years in the current job. About 30% are late.

This is an exercise in method, not advice. Rules for real credit decisions differ between countries, and they need legal experts.

```figure Training accuracy rises to 100%, validation accuracy falls below the baseline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(11); n = 900; income = rng.uniform(15, 80, n).round(1); debt = rng.uniform(0, .8, n).round(2); years = rng.integers(0, 21, n)
p = np.select([(debt > .45) & (income < 40), debt > .45, years < 3], [.8, .3, .55], .07); late = (rng.random(n) < p).astype(int)
A, B, a, b = train_test_split(np.column_stack([income, debt, years]), late, test_size=300, random_state=0, stratify=late); D = range(1, 19); m = [DecisionTreeClassifier(max_depth=d, random_state=0).fit(A, a) for d in D]
fig, ax = plt.subplots(figsize=(5.8, 3.2)); ax.plot(D, [x.score(A, a) * 100 for x in m], color="#8A92A6", lw=2); ax.plot(D, [x.score(B, b) * 100 for x in m], color="#2F5BD3", lw=2.4, marker="o", ms=4); ax.axhline(70, color="#16171B", lw=1, ls=":")
ax.text(12, 94, "training data", color="#6B7180", fontsize=9.5); ax.text(9.2, 74, "validation data", color="#2F5BD3", fontsize=9.5); ax.text(1, 66.6, "baseline: nobody pays late", fontsize=8.5); ax.set_ylim(64, 102); ax.set_xticks(range(2, 19, 2)); ax.set_xlabel("maximum depth"); ax.set_ylabel("accuracy (%)"); ax.set_title("After depth 3, more questions only learn noise", fontsize=10.5, loc="left")
```

With no limit, the tree asks questions until every loan in the training data has the right answer. More than half of its leaves hold only one or two loans. This is overfitting, as in lesson 6.

?check | A tree is 100% correct on its training data. What do you know about its quality on new cases? | It will also be close to 100% | Almost nothing; test it on data it has not seen | It will be wrong for every new case | It must be a small tree | 1 | A tree without limits can always reach 100% on training data when no two identical cases have different labels.

---
The first remedy is to set limits **before** growing. This is called pre-pruning.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(11)
n = 900
income = rng.uniform(15, 80, n).round(1)
debt = rng.uniform(0, 0.8, n).round(2)
years = rng.integers(0, 21, n)
p = np.select([(debt > 0.45) & (income < 40), debt > 0.45, years < 3], [0.8, 0.3, 0.55], 0.07)
late = (rng.random(n) < p).astype(int)
X = np.column_stack([income, debt, years])
X_tr, X_va, y_tr, y_va = train_test_split(X, late, test_size=300, random_state=0,
                                          stratify=late)

print("baseline:", 1 - y_va.mean())
for s in [{}, {"max_depth": 3}, {"min_samples_leaf": 30}, {"max_leaf_nodes": 4}]:
    m = DecisionTreeClassifier(random_state=0, **s).fit(X_tr, y_tr)
    print(f"{str(s):26} leaves {m.get_n_leaves():3}",
          f"  train {m.score(X_tr, y_tr):.3f}   validation {m.score(X_va, y_va):.3f}")
```

The tree without limits has 138 leaves for 600 loans, and on new loans it is **worse** than saying "nobody pays late". Each simple limit brings the validation accuracy to about 82%.

| Setting | What it does | Where to start |
|---|---|---|
| `max_depth` | limits the number of questions on a path | 3 to 6 if people must read it |
| `min_samples_leaf` | every leaf keeps at least this many cases | 1% to 5% of the rows |
| `max_leaf_nodes` | limits the number of leaves, best questions first | 4 to 20 |
| `class_weight="balanced"` | gives a rare class more weight | see lesson 14 |

`min_samples_leaf` is a good first choice: each prediction rests on enough cases, and the tree can be deep where there is much data.

!def Pre-pruning | Setting limits before the tree is grown, such as a maximum depth or a minimum number of cases in each leaf.

!real A minimum group for each rule | A bank can set a rule that every leaf holds at least 200 past loans. Then nobody is judged by a pattern that was seen in only three people.

?check | Which setting makes sure that every prediction rests on at least 50 training cases? | min_samples_leaf=50 | random_state=50 | max_leaf_nodes=50 | max_depth=50 | 0 | min_samples_leaf refuses any question that would leave fewer than 50 cases on one side.

---
The second remedy is to grow a large tree and then remove weak branches. This is **cost-complexity pruning**. Give every leaf a price, called **alpha**:

!formula Cost-complexity | `cost(T) = R(T) + alpha × L(T)`. Here T is a tree, R(T) is the sum over its leaves of Gini × (cases in the leaf ÷ all cases), L(T) is the number of its leaves, and alpha is the price of one leaf, 0 or more.

A branch must earn its place: if it lowers the impurity by less than the price of its extra leaves, cut it off.

For each branch we can work out the price at which it stops being worth it:

!formula Breaking price of a branch | `price = (R(leaf) − R(branch)) ÷ (L(branch) − 1)`. Here R(leaf) is the impurity if the whole branch becomes one leaf, R(branch) is the sum over its present leaves, and L(branch) is the number of those leaves.

```anim Which branch is the weakest?
F("One branch of a tree built on 100 loans. It holds 20 loans, 12 on time and 8 late. As a single leaf: Gini 0.48.", T("0.48 * 20/100"), P("on time, late", np.array([12, 8])), O("→"), P("as one leaf", 0.096, hl=True))
F("Its question makes two groups. The first has 9 on time and 1 late, the second 3 on time and 7 late.", T("0.18 * 10/100   and   0.42 * 10/100"), P("on time, late", np.array([[9, 1], [3, 7]])), O("→"), P("parts", np.array([[0.018], [0.042]]), hl=np.ones((2, 1), bool)))
F("The first group has one more question below it, which finds the single late loan. Two pure leaves: impurity 0.", T("9 on time | 1 late"), P("as one leaf", 0.018), O("→"), P("as two leaves", 0.0))
F("The small branch: its one extra leaf saves 0.018. Above a price of 0.018 it is not worth keeping.", T("(0.018 - 0) / (2 - 1)"), P("breaking price", 0.018, hl=True))
F("The whole branch: three leaves save 0.096 − 0.042 = 0.054, which is 0.027 for each extra leaf.", T("(0.096 - 0.042) / (3 - 1)"), P("breaking price", 0.027, hl=True))
F("The small branch has the lowest price, so it is cut first. A rule for one loan was probably noise.", T("weakest branch first"), P("small branch", 0.018, mark=True), P("whole branch", 0.027))
```

As alpha rises, branches fall one after another, the weakest first, until only the root is left. So alpha is one dial that goes from the full tree to no tree. In scikit-learn it is `ccp_alpha`.

!def Cost-complexity pruning | Growing a large tree and then removing the branches whose gain is smaller than a price, alpha, for each extra leaf. A larger alpha gives a smaller tree.

?check | As one leaf, a branch has impurity 0.050. With its 3 leaves the impurity is 0.030. At which alpha does it stop being worth it? | 0.020 | 0.0067 | 0.050, because this is the impurity of the branch as a single leaf | 0.010 | 3 | It saves 0.050 − 0.030 = 0.020 with 2 extra leaves, so 0.010 for each.

---
How do we choose alpha? With cross-validation on the **training** data, as in lesson 6. We also use the one-standard-error rule: among the values that are about as good as the best, take the simplest tree.

```python
import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
def loans(n, seed):
    rng = np.random.default_rng(seed)
    income = rng.uniform(15, 80, n).round(1)
    debt = rng.uniform(0, 0.8, n).round(2)
    years = rng.integers(0, 21, n)
    p = np.select([(debt > 0.45) & (income < 40), debt > 0.45, years < 3], [0.8, 0.3, 0.55], 0.07)
    return np.column_stack([income, debt, years]), (rng.random(n) < p).astype(int)
X, late = loans(900, 11)
X_tr, _, y_tr, _ = train_test_split(X, late, test_size=300, random_state=0, stratify=late)
X_te, y_te = loans(1000, 77)                          # test data: loans that came in later

alphas = [0, 0.002, 0.004, 0.006, 0.01, 0.02, 0.03, 0.05, 0.1]
mean, se = [], []
for a in alphas:
    s = cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), X_tr, y_tr, cv=5)
    mean.append(s.mean()); se.append(s.std(ddof=1) / 5 ** 0.5)
    leaves = DecisionTreeClassifier(ccp_alpha=a, random_state=0).fit(X_tr, y_tr).get_n_leaves()
    print(f"alpha {a:<6} leaves {leaves:3}   cross-validated accuracy {mean[-1]:.3f}")
best = int(np.argmax(mean))
chosen = max(a for a, m in zip(alphas, mean) if m >= mean[best] - se[best])
final = DecisionTreeClassifier(ccp_alpha=chosen, random_state=0).fit(X_tr, y_tr)
print("chosen alpha:", chosen, "  leaves:", final.get_n_leaves())
print("test accuracy:", round(final.score(X_te, y_te), 3))
```

Four leaves do better than 13, and far better than 138. The 300 loans of the last pages are left out here, because we have already looked at them many times. The test data is 1,000 later loans, used **once**, at the end. If you pick alpha by looking at the test data, the test score is no longer honest.

To get the exact list of breaking prices instead of round numbers, call `cost_complexity_pruning_path(X_tr, y_tr)` and use its `ccp_alphas`.

A missed late loan and an unnecessary phone call do not cost the same. So choose the measure first (lesson 4), and pass it as `scoring`.

?check | Two alphas have almost the same cross-validated score. One gives 4 leaves, the other 11. Which do you choose? | The one with 11 leaves, because it knows more | The one with 4 leaves | Neither; train the full tree again | The one that scores better on the test data | 1 | When scores are within the noise of the measurement, the simpler tree is easier to read and less likely to follow noise.

!key Size decides quality | A tree without limits learns the noise. Limit the size of the leaves, or prune with alpha. Choose the setting by cross-validation on the training data, and use the test data once.

---
drill | prune

=== regress | Trees that predict numbers
A tree can predict a number as well: a price, a time, an amount of energy. Two things change.

- A leaf predicts the **mean** of its training cases.
- Impurity becomes the spread around that mean: the **sum of squared errors**, SSE.

!formula Error of a question for numbers | `SSE after = Σ (y − mean_yes)² + Σ (y − mean_no)²`. Here y is the real outcome of a case, the first sum runs over the cases on the yes side and the second over the no side, and the means are the means of these two sides.

Six invented homes show the idea: their size in square metres and their heating cost in hundreds of euros a year.

```anim The best question for a number
c = [40, 50, 60, 90, 100, 110]; y = np.array([12, 14, 13, 24, 27, 30])
F("Six homes: size and yearly heating cost. The mean cost is 20.", T("start"), P("size", np.array(c)), P("cost", y))
F("With no question we predict 20 for every home. Add up the squared errors: 314.", T("((cost - 20) ** 2).sum()"), P("errors", y - 20), O("→"), P("SSE", 314, hl=True))
F("Ask: size ≤ 75? The three small homes have a mean of 13. SSE on this side: 2.", T("size <= 75"), P("cost", y[:3]), O("→"), P("mean", 13), P("SSE", 2, hl=True))
F("The three large homes have a mean of 27. SSE on this side: 18.", T("size > 75"), P("cost", y[3:]), O("→"), P("mean", 27), P("SSE", 18, hl=True))
F("Together 20, down from 314. No other limit does better: the next best, 95, leaves 97.2.", T("2 + 18"), P("size ≤ 75", 20, mark=True), P("size ≤ 95", 97.2), P("size ≤ 55", 167))
```

!def Regression tree | A decision tree with a numeric outcome. Each leaf predicts the mean outcome of its training cases, and each question is chosen to make the sum of squared errors within the two sides as small as possible.

?check | A leaf of a regression tree holds homes that cost 10, 12 and 20. What does it predict? | 14 | 42, because the costs of all of the homes in a leaf are added together | 20 | 12 | 0 | The leaf predicts the mean: (10 + 12 + 20) / 3 = 14.

---
Now a larger case. An energy company wants to predict a home's daily electricity use from the outside temperature. Homes use more when it is cold (heating) and a little more when it is very hot (cooling). We check the first question by hand, then compare the tree with a straight line and with the plain mean.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(3)
t = rng.uniform(0, 28, 400).round(1)
heat, cool = np.clip(16 - t, 0, None), np.clip(t - 23, 0, None)
use = (18 + 3.2 * heat + 2.5 * cool + rng.normal(0, 4, 400)).round(1)         # kWh a day
X_tr, X_te, y_tr, y_te = train_test_split(t.reshape(-1, 1), use, test_size=0.25,
                                          random_state=0)

def sse(v): return ((v - v.mean()) ** 2).sum()
v = np.unique(X_tr)
limits = (v[1:] + v[:-1]) / 2
totals = [sse(y_tr[X_tr[:, 0] <= c]) + sse(y_tr[X_tr[:, 0] > c]) for c in limits]
one = DecisionTreeRegressor(max_depth=1, random_state=0).fit(X_tr, y_tr)
print("first question by hand:     ", round(limits[np.argmin(totals)], 2))
print("first question scikit-learn:", one.tree_.threshold[0].round(2))

def miss(pred): return round(abs(y_te - pred).mean(), 2)
print("mean of the training data:", miss(y_tr.mean()))
print("straight line:            ", miss(LinearRegression().fit(X_tr, y_tr).predict(X_te)))
for s in [{"max_depth": 2}, {}, {"min_samples_leaf": 10}]:
    m = DecisionTreeRegressor(random_state=0, **s).fit(X_tr, y_tr)
    print(f"tree {str(s):24} leaves {m.get_n_leaves():3}   average miss {miss(m.predict(X_te))}")
```

The tree with at least 10 days in each leaf misses by 2.86 kWh on average. The line misses by 7.32, because the relation bends twice. The tree without limits has 184 leaves for 300 days and copies the noise again. Pruning matters for numbers too: use the same settings as before, including `ccp_alpha`.

?check | Why does the tree beat the straight line here? | The tree predicts each day exactly | Lines cannot predict energy | Use falls, stays flat and rises again, and a line cannot bend | The tree used more data | 2 | The tree gives each range of temperature its own level. A line has one slope everywhere.

---
```figure A tree predicts in steps, and outside the data it repeats the last step
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(3); t = rng.uniform(0, 28, 400).round(1); use = (18 + 3.2 * np.clip(16 - t, 0, None) + 2.5 * np.clip(t - 23, 0, None) + rng.normal(0, 4, 400)).round(1); g = np.linspace(-12, 28, 900)[:, None]
m = DecisionTreeRegressor(min_samples_leaf=10, random_state=0).fit(t[:, None], use); fig, ax = plt.subplots(figsize=(6, 3.3)); ax.axvspan(-12, 0, color="#F4F5F7"); ax.scatter(t, use, s=6, color="#B9BDC7")
ax.plot(g, 18 + 3.2 * np.clip(16 - g, 0, None) + 2.5 * np.clip(g - 23, 0, None), color="#16171B", lw=1.2, ls="--"); ax.plot(g, m.predict(g), color="#2F5BD3", lw=2.2)
ax.text(-11.6, 25, "no training\ndata here", fontsize=9, color="#6B7180"); ax.text(-11.6, 57.5, "tree", color="#2F5BD3", fontsize=9.5); ax.text(-5.2, 95, "true average", fontsize=9.5); ax.set_ylim(5, 112); ax.set_xlabel("outside temperature (°C)"); ax.set_ylabel("electricity (kWh a day)"); ax.set_title("On the coldest days the tree predicts far too little", fontsize=10.5, loc="left")
```

Look at the grey area on the left. The coldest training day was about 0 °C. For −12 °C the tree gives the same answer as for 0 °C, because both land in the last leaf. A tree **cannot predict a value outside the range** of its training outcomes: every leaf is a mean of values it has seen.

So trees are bad at **extrapolation**. With rising prices, a tree trained on past years never predicts a new record. Three ways to deal with it:

- Use a linear model for the trend, and a tree for what is left over.
- Predict the change or the ratio instead of the level. Lesson 21 does this for forecasts.
- Report when a new case lies outside the training range.

!def Extrapolation | Making a prediction for a case that lies outside the range of the training data.

!warn Flat without a warning | A tree gives an answer for every input, also for one far outside the training data. Store the smallest and largest training value of each feature, and flag new cases beyond them.

?check | House prices rose from 200,000 to 400,000 in the training years. A tree gets a house from a year when prices are much higher. What can it predict at most? | Any price; it follows the trend | Exactly twice the training mean | Nothing, because a tree refuses to answer when a value lies outside its training data | About 400,000 | 3 | Each leaf is a mean of training prices, so no prediction can be higher than the highest one it has seen.

---

**The mean or the median.** Squared errors react strongly to extreme values. A leaf with repair times of 20, 22, 24 and 94 minutes predicts the mean, 40, which fits none of them. With `criterion="absolute_error"` a leaf predicts the median, 23. This is safer when the data has a few extreme values, but training is clearly slower on large tables.

**A tree or a line.** Compare both on data the models have not seen:

| The data has ... | Usually better |
|---|---|
| a steady rise or fall over the whole range | linear model |
| limits, jumps, flat parts, combinations of conditions | tree |
| new cases beyond the old range | linear model, with care |
| few rows and much noise | linear model |
| many rows and complex patterns | many trees together (lessons 11 and 12) |

?check | A leaf holds the values 5, 6, 7 and 102. The tree uses absolute error. What does the leaf predict? | 30 | 6.5 | 102 | 7, because the largest of the values that are not extreme is always chosen | 1 | With absolute error a leaf predicts the median: halfway between 6 and 7. The mean, 30, would follow the extreme value.

!key Trees for numbers | Each leaf predicts the mean of its training cases. The predictions form steps, and they never leave the range of the training outcomes.

---
drill | regress

=== read | Read the tree, and doubt it a little
People can check a small tree. Here is the pruned tree for the loans, with the number of training cases in each leaf, and the path of one applicant.

```python
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
rng = np.random.default_rng(11)
n = 900
df = pd.DataFrame({"income": rng.uniform(15, 80, n).round(1),
                   "debt": rng.uniform(0, 0.8, n).round(2),
                   "years": rng.integers(0, 21, n)})
p = np.select([(df.debt > 0.45) & (df.income < 40), df.debt > 0.45, df.years < 3],
              [0.8, 0.3, 0.55], 0.07)
late = (rng.random(n) < p).astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(df, late, test_size=300, random_state=0,
                                          stratify=late)
m = DecisionTreeClassifier(ccp_alpha=0.03, random_state=0).fit(X_tr, y_tr)
print(export_text(m, feature_names=list(df.columns), show_weights=True, decimals=2))

person = {"income": 28.0, "debt": 0.61, "years": 6}
t, node, why = m.tree_, 0, []
while t.children_left[node] != -1:                       # -1 means: this is a leaf
    name, limit = df.columns[t.feature[node]], t.threshold[node]
    yes = person[name] <= limit
    why.append(f"{name} {'<=' if yes else '>'} {limit:.2f}")
    node = t.children_left[node] if yes else t.children_right[node]
print("path:", " and ".join(why))
print(f"share of late loans in this leaf: {t.value[node][0][1]:.2f}, from {t.n_node_samples[node]} loans")
```

Each path is a rule: "Debt is above 45% of income and income is below about 39 thousand: 86 of 113 such loans were late." Always show the number of cases: a rule from 113 cases deserves more trust than a rule from 7.

Two warnings. The rule describes **who** paid late, not **why**. And it does not say that a person who lowers their debt to 44% will pay on time: that is a causal claim.

?check | Which statement about the leaf with 86 late loans of 113 is fair? | These people will all pay late | Every applicant can be sure to pay on time after the debt has been brought below 45% | High debt causes late payment | About three in four similar loans in the training data were late | 3 | A leaf gives the share among past cases with the same answers. It gives neither certainty nor a cause.

---
Which features matter most? For each question, multiply its gain by the share of all cases that reach it. Add this up for each feature and divide by the total. This is **impurity importance**, `feature_importances_` in scikit-learn. It is quick, but biased.

```python
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(1)
n = 800
df = pd.DataFrame({"rain": rng.integers(0, 2, n), "express": rng.integers(0, 2, n),
                   "parcel_id": rng.permutation(n)})
late = (rng.random(n) < 0.2 + 0.4 * df["rain"]).astype(int)           # only rain matters
X_tr, X_te, y_tr, y_te = train_test_split(df, late, random_state=0)
for s in [{}, {"min_samples_leaf": 50}]:
    m = DecisionTreeClassifier(random_state=0, **s).fit(X_tr, y_tr)
    perm = permutation_importance(m, X_te, y_te, n_repeats=20, random_state=0)
    print(s or "no limits")
    print(pd.DataFrame({"impurity": m.feature_importances_, "permutation": perm.importances_mean},
                       index=df.columns).round(2))
```

In this invented delivery data only rain matters. Still, the tree without limits gives 77% of the importance to the **parcel number**, which is a random number. A column with many different values offers hundreds of possible limits, so some of them fit the noise by luck. Rain offers just one.

Permutation importance (Data Science lesson 10) shuffles a column in the **test** data and measures how much the score falls. Here the parcel number does not help at all. So:

- Prune first, then look at importance.
- Prefer permutation importance on data the tree has not seen.
- Remove identifiers before training.

!def Impurity importance | The importance of a feature, measured as the total gain of all questions that use it, each weighted by the share of cases that reach the question. The values are divided so that all features add up to 1.

!warn Importance on the training data | `feature_importances_` is computed from the training cases. A tree that has learned noise gives importance to that noise. Always check with new data before you tell anyone that a feature matters.

?check | A customer number has the highest impurity importance in a deep tree. What is the most likely reason? | It was scaled in the wrong way | The customer number is the best feature | It has many different values, so some limits fit noise | Customer numbers cause the outcome | 2 | Many possible limits mean many chances to fit noise. Shuffling the column in the test data would show that it does not help.

---
Rules look certain. How stable are they? Take the same loans, draw 600 times from the 600 training loans **with replacement** (some loans come twice, others not at all), and grow the tree again. Do this 40 times.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(11)
n = 900
income = rng.uniform(15, 80, n).round(1)
debt = rng.uniform(0, 0.8, n).round(2)
years = rng.integers(0, 21, n)
p = np.select([(debt > 0.45) & (income < 40), debt > 0.45, years < 3], [0.8, 0.3, 0.55], 0.07)
late = (rng.random(n) < p).astype(int)
X = np.column_stack([income, debt, years])
X_tr, X_te, y_tr, y_te = train_test_split(X, late, test_size=300, random_state=0,
                                          stratify=late)

for name, s in [("no limits", {}), ("max_depth=2", {"max_depth": 2})]:
    votes, first = [], []
    for i in range(40):
        rows = np.random.default_rng(i).integers(0, 600, 600)
        m = DecisionTreeClassifier(random_state=0, **s).fit(X_tr[rows], y_tr[rows])
        votes.append(m.predict(X_te)); first.append(m.tree_.feature[0])
    votes = np.array(votes)
    differ = np.mean([(votes[i] != votes[j]).mean() for i in range(40) for j in range(i)])
    print(f"{name:12} two trees disagree on {differ:.0%} of the new loans")
print("small trees whose first question is about debt:", first.count(1), "of 40")
```

```figure Six trees from the same loans: the deep ones change, the small ones stay similar
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(11); n = 900; income = rng.uniform(15, 80, n).round(1); debt = rng.uniform(0, .8, n).round(2); years = rng.integers(0, 21, n)
p = np.select([(debt > .45) & (income < 40), debt > .45, years < 3], [.8, .3, .55], .07); late = (rng.random(n) < p).astype(int); X = np.column_stack([income, debt, years]); gi, gd = np.linspace(15, 80, 160), np.linspace(0, .8, 160); I, D = np.meshgrid(gi, gd); G = np.column_stack([I.ravel(), D.ravel(), np.full(I.size, 10)])
fig, ax = plt.subplots(2, 3, figsize=(6.4, 4), sharex=True, sharey=True)
for r, d in enumerate([None, 2]):
    for c in range(3):
        k = np.random.default_rng(c).integers(0, n, n); m = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X[k], late[k]); ax[r, c].contourf(gi, gd, m.predict(G).reshape(I.shape), levels=[-.5, .5, 1.5], colors=["#EAF0FF", "#2F5BD3"])
        ax[r, c].set_title(("no limits" if r == 0 else "max_depth=2") + f", sample {c + 1}", fontsize=9)
for a in ax[1]: a.set_xlabel("income (thousands)", fontsize=9)
for a in ax[:, 0]: a.set_ylabel("debt share", fontsize=9)
```

The first question is stable, and so are the small trees. The deep trees are not: two of them disagree on more than one loan in four. In the chart, dark areas are "late", for people with 10 years in their job. The deep trees agree on the large pattern, but their small islands move with every sample. This is **variance** (lesson 6).

So do not build a story on one limit such as "39.15". Say "around 40".

If single trees differ because of noise, the **average of many trees** is steadier. That is a random forest, in lesson 11.

!def Instability | The property of a model whose structure or predictions change strongly when the training data changes a little. Deep decision trees are unstable.

?check | You train a deep tree on a slightly different sample and many rules change. What does this tell you? | Single rules in a deep tree are not reliable facts | The software has an error | The features must be scaled | The first sample was of poor quality | 0 | Lower questions rest on few cases, so small changes in the data change them.

---
**Categories.** The trees in scikit-learn need numbers. With one-hot columns (lesson 5), one question can separate only **one** category from the rest. With many categories that costs many questions. If the outcome is a yes or no, there is a neat solution: replace each category by its average outcome in the **training** data. One question on this number can then separate the whole group.

```python
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(1)
n = 1200
district = rng.integers(0, 12, n)                    # 12 districts, 5 of them popular
popular = np.isin(district, [1, 4, 6, 9, 11])
rented = (rng.random(n) < np.where(popular, 0.85, 0.2)).astype(int)   # rented in a week?
tr, te = np.arange(n) < 800, np.arange(n) >= 800

one_hot = (district.reshape(-1, 1) == np.arange(12)).astype(int)
for d in [1, 3, 5]:
    m = DecisionTreeClassifier(max_depth=d, random_state=0).fit(one_hot[tr], rented[tr])
    print(f"one-hot, {d} deep:           {m.score(one_hot[te], rented[te]):.3f}")
rate = pd.Series(rented[tr]).groupby(district[tr]).mean()         # training data only
ordered = rate[district].to_numpy().reshape(-1, 1)
m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(ordered[tr], rented[tr])
print(f"average outcome, 1 deep:   {m.score(ordered[te], rented[te]):.3f}")
```

One question does the work of five. With small categories this leaks the label, so compute the averages out of fold, as lesson 5 explains.

?check | Why does a tree need many questions for a one-hot column with 12 districts? | Each question can separate just one district from the others | One-hot columns contain missing values | Each of the districts must be used in exactly one question before the tree may stop | Trees cannot use columns of 0 and 1 | 0 | Every one-hot column says "this district or not". A group of five districts therefore needs up to five questions.

---
**Missing values.** The trees in scikit-learn 1.6 accept missing values. For each question the tree tries both ways: all missing cases to the left, or all to the right. It keeps the better one. So the fact that a value is missing can itself be used as a clue. If a feature had no missing values in training, a new missing case goes to the side with more training cases.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(3)
n = 800
temp = rng.normal(65, 10, n).round(1)
fail = (rng.random(n) < np.where(temp > 75, 0.85, 0.05)).astype(int)
temp[rng.random(n) < np.where(fail == 1, 0.5, 0.05)] = np.nan    # failing machines lose their sensor
X = temp.reshape(-1, 1)
tr, te = np.arange(n) < 500, np.arange(n) >= 500
filled = np.where(np.isnan(X), np.nanmedian(X[tr]), X)
print("baseline:            ", round(1 - fail[te].mean(), 3))
for name, D in [("filled with median", filled), ("missing left as is", X)]:
    m = DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=0).fit(D[tr], fail[tr])
    print(f"{name}:  ", round(m.score(D[te], fail[te]), 3))
print("chance of failure, silent sensor:", m.predict_proba([[np.nan]])[0, 1].round(2))
```

Filling with the median hides the broken sensors among the healthy machines. An indicator column (lesson 5) would also solve this. Be careful: if someone repairs the sensors, the clue disappears.

---
**When is one tree the right choice?**

| Use a single tree when ... | Use something else when ... |
|---|---|
| people must read and check every rule | only the quality of the prediction matters: lessons 11 and 12 |
| you want to find conditions and groups in new data | the relation is smooth or linear: lessons 2 and 3 |
| predictions must be made by hand or on a very small device | you need trustworthy probabilities: lesson 15 |

A readable model is not automatically a fair one. A rule on district or years in a job can work against a group of people, even when the group is not a column. Check the errors for each group before use (lesson 4 and Data Science lesson 18).

!real Rules at a hospital desk | A hospital can use a small tree to decide which patients get a reminder call. It must first test the rule on new patients, and staff must be able to overrule it.

?check | A hospital needs a rule that nurses can follow on paper. Which model fits best? | A tree without limits | An average of 500 deep trees | The model with the highest training accuracy, whatever number of questions it asks | A tree with 3 or 4 levels, tested on new patients | 3 | A small tree can be printed, discussed and followed. It still has to prove itself on patients it has not seen.

!key Reading a tree | A path is a rule about past cases, with a number of cases and a share. It is not a cause. Deep trees change with the sample, and impurity importance favours columns with many values.

---
drill | read

=== mistakes | Mistakes to watch for
- **Trusting training accuracy.** A tree without limits is almost always perfect on its own data.
- **Using the default settings.** The defaults have no limit on size. Set `min_samples_leaf`, `max_depth` or `ccp_alpha`.
- **Choosing alpha on the test data.** Use cross-validation on the training data.
- **Leaving an identifier in the data.** The tree will find noise in it and call it important.
- **Reading `feature_importances_` of a deep tree as truth.** Prune first and check with permutation importance.
- **Building a story on one exact limit.** Another sample gives another limit.
- **Reading a rule as a cause.** It describes past cases.
- **Showing a rule without its number of cases.** 3 of 4 and 300 of 400 are not the same evidence.

=== summary | Summary
| Idea | Remember |
|---|---|
| tree | questions at nodes, predictions at leaves |
| Gini | 1 − sum of squared shares; 0 is pure, 0.5 is the maximum for two classes |
| gain | impurity before − weighted impurity after |
| limits to test | halfway between neighbouring different values |
| growing | best question, divide, repeat; greedy |
| pre-pruning | `max_depth`, `min_samples_leaf`, `max_leaf_nodes` |
| cost-complexity | impurity + alpha × leaves; alpha by cross-validation |
| regression tree | smallest SSE; steps; no extrapolation |
| impurity importance | favours columns with many values |
| instability | small changes in the data, different rules |
| missing values | sent to the side where they help most |

**Interview questions.** *How does a tree choose a question?* It tries every feature and every limit between neighbouring values, and takes the one with the largest fall in weighted impurity. *What is the difference between Gini and entropy?* Both measure how mixed a group is. Gini avoids the logarithm, and the resulting trees are usually very similar. *Why do trees overfit, and what do you do?* They can continue until every leaf is pure. I set a minimum leaf size or prune with `ccp_alpha`, chosen by cross-validation. *Do trees need scaled features?* No, only the order of the values matters. *Why is impurity importance biased?* Columns with many values offer more possible limits and so more chances to fit noise. *What is ccp_alpha?* The price of each extra leaf: a branch stays only if it lowers the impurity by more than that. *Why do we combine trees?* A single tree changes a lot with the sample. The average of many different trees is steadier.

---
**Exam practice.** Write your answer first, then open the model answer. Questions 1 to 4 are short. Questions 5 and 6 need a longer answer.

?write | 1. Define Gini impurity, and calculate it for a leaf with 6 cases of class A, 3 of class B and 1 of class C. | Gini impurity measures how mixed the classes in a group are. It is 1 minus the sum of the squared class shares. The shares are 0.6, 0.3 and 0.1. Gini = 1 − (0.36 + 0.09 + 0.01) = 0.54.

?write | 2. A node has 10 cases, 5 of each class. A question sends 4 cases left, all of class 1, and 6 cases right, one of class 1 and five of class 0. Calculate the gain with Gini. | Before: 1 − 0.5² − 0.5² = 0.5. Left: the group is pure, so Gini is 0. Right: 1 − (1/6)² − (5/6)² = 10/36 = 0.278. After: 4/10 × 0 + 6/10 × 0.278 = 0.167. The gain is 0.5 − 0.167 = 0.333.

?write | 3. Why does a decision tree not need scaled features? | A question compares one feature with a limit, so only the order of the values matters. Scaling keeps the order. The same groups are possible before and after scaling, and the best question makes the same groups. Only the number in the limit changes.

?write | 4. Why can a regression tree not predict a value above the largest outcome in its training data? | A leaf predicts the mean of the training outcomes in it. A mean is never larger than the largest value that goes into it. A case outside the training range still ends in one of the existing leaves, so it gets a value from inside the range.

?write | 5. Explain how a classification tree is grown. Cover the choice of a question, the recursion, the stopping rules, and what "greedy" means. | All training cases start at the root. For every feature the method sorts the values and tests each limit halfway between neighbouring different values. It calculates the impurity of the two sides, for example Gini, weights them by their numbers of cases, and takes the question with the largest fall in impurity. Then it repeats these steps inside each side, using only the cases there: this is the recursion. A group becomes a leaf when it is pure, when no question can separate its cases (some programs also stop when no question has a gain above 0), or when a limit such as the maximum depth or the minimum leaf size is reached. The leaf predicts its largest class. The method is greedy because it takes the best question now and never looks ahead or goes back, so the final tree may not be the best possible one. If two features matter only together, the first question can have a gain of zero.

?write | 6. A tree has 100% accuracy on the training data and 67% on the test data, where the baseline is 70%. Explain what happened, and describe how you would repair and check the model. | The tree has overfitted. It continued until every leaf was pure, so many leaves hold one or two cases and describe noise. On new cases it is worse than always predicting the larger class. To repair it, I limit its size: with a minimum number of cases in each leaf, or with cost-complexity pruning, where a branch stays only if it lowers the impurity by more than alpha for each extra leaf. I choose the setting by cross-validation on the training data, with a measure that fits the decision, and take the smallest tree within one standard error of the best score. Then I train it on all training cases and use the test data once, next to the baseline. Finally I check the rules with someone who knows the subject, and grow the tree again on resampled data to see which questions are stable.

---
**Sources and further reading.** These pages were opened while this lesson was checked. All data in the lesson is invented.

- scikit-learn user guide, section 1.10, *Decision Trees*: Gini, entropy and squared error, cost of training, missing values, cost-complexity pruning, strengths and weaknesses. [Open the guide](https://scikit-learn.org/1.6/modules/tree.html)
- scikit-learn reference, *DecisionTreeClassifier*: what each setting does, and the note that the defaults give fully grown trees. [Open the page](https://scikit-learn.org/1.6/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- scikit-learn example, *Permutation Importance vs Random Forest Feature Importance (MDI)*: why impurity importance can rate a random column highly. [Open the example](https://scikit-learn.org/1.6/auto_examples/inspection/plot_permutation_importance.html)
- Sebastian Raschka, *STAT 479: Machine Learning, Lecture Notes*, chapter 6, University of Wisconsin–Madison, 2018: growing, entropy against the error count, pre- and post-pruning, regression trees. [Open the notes](https://sebastianraschka.com/pdf/lecture-notes/stat479fs18/06_trees_notes.pdf)
- Pier Francesco Palamara, *Statistical Machine Learning*, lecture 12, University of Oxford: impurity measures, greedy growth, pruning with cross-validation, instability, categories. [Open the slides](https://www.stats.ox.ac.uk/~palamara/teaching/SML23_BDI/SML_lecture_12.pdf)

**A paper to read next:** Carolin Strobl, Anne-Laure Boulesteix, Achim Zeileis and Torsten Hothorn, *Bias in random forest variable importance measures: Illustrations, sources and a solution*, BMC Bioinformatics, 2007. It is a published journal article and free to read. [Open the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC1796903)

- **Why it matters:** it studies the parcel number problem of this lesson with careful simulations, and shows that the bias starts inside each single tree.
- **Three words first:** *predictor* (another word for feature), *null case* (a simulation in which no feature has any effect), *bootstrap* (drawing cases with replacement, as you did 40 times).
- **How to read it:** read the summary at the start, then the null case, and compare its charts with your own table of importance. Leave the parts about whole forests until you have finished lesson 11.

=== exam | Decision trees exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: your own decision tree for loan checks
A small lender wants a tree that its staff can read, and that you can explain line by line. Write it yourself with numpy and pandas, without scikit-learn. The data is invented, and the tree is an exercise, not a tool for real decisions.

`X` is a DataFrame with only numeric columns and no missing values. `y` is a list or array of 0 and 1 in the same order, where 1 means "paid late".

A **leaf** is the dictionary `{"n": ..., "ones": ...}`: the number of loans and the number of late ones, as whole numbers. A **node** has the same two keys and also `"column"`, `"threshold"`, `"yes"` (the tree for loans with column ≤ threshold) and `"no"` (the tree for the others).

1. `gini(labels)`: the Gini impurity of a list of labels, rounded to 4. The labels may have more than two classes. An empty list gives 0.0.
2. `best_split(X, y, min_leaf=1)`: a tuple `(column, threshold, gain)`. Test every limit halfway between neighbouring different values. Both sides must keep at least `min_leaf` loans. The gain is the Gini before, minus the weighted Gini after, from unrounded values. Round the gain to 10 decimals before you compare. For ties, take the column that comes first in `X`, then the smaller threshold. Return the gain rounded to 4. If no allowed question has a gain above 0, return `None`.
3. `grow(X, y, max_depth=3, min_leaf=1)`: the tree. `max_depth` is the largest number of questions on a path, so 0 gives a single leaf. Make a leaf when the depth is used up or when `best_split` returns `None`. This rule stops at the root when two columns help only together, as in the watering example, so scikit-learn can give a larger tree.
4. `chance(tree, row)`: the share of late loans, ones ÷ n, in the leaf that `row` reaches, rounded to 3. `row` is a dictionary from column name to value.
5. `rules(tree)`: a list with one text for each leaf, "yes" side before "no" side, for example `"debt > 0.45 and income <= 39 -> 8 of 10 late"`. Write thresholds with the format `:g` (it shows six digits, so give large amounts in thousands). Join conditions with `" and "`. If the tree is a single leaf, write `"all -> 3 of 9 late"`.
6. `prune(tree, alpha)`: a new, pruned tree; do not change the old one. The impurity of a leaf is its Gini × its n ÷ the n of the whole tree. Work from the bottom up: prune both sides first, then look at the node. Replace it by a leaf if its impurity as one leaf is at most the impurity of the leaves below it + alpha × (the number of those leaves − 1). Allow 1e-12 for rounding errors.

project | loantree
