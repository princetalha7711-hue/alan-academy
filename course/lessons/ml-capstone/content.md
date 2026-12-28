=== why | A good model is not yet an answer
A hospital laboratory looks at cell samples from breast lumps. A thin needle takes some cells, and a machine measures the cell nuclei (the cores of the cells) on a digital picture. **Malignant** means cancer, and **benign** means harmless. The head of the laboratory asks: "Can a model tell us which samples a second specialist should read today?"

This lesson answers with **real, public data**: the Breast Cancer Wisconsin (Diagnostic) table by William Wolberg, Olvi Mangasarian and Nick Street. It is part of scikit-learn.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y = table.data, 1 - table.target        # the table uses 0 for malignant: turn it round
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression())
print("samples:", len(X), "| measurements:", X.shape[1], "| malignant:", y.sum())
accuracy = cross_val_score(model, A, a).mean()
print("working rows:", len(A), "| accuracy in 5-fold CV:", round(accuracy, 3))
print("always 'benign':", round(1 - a.mean(), 3))
```

98.5% are right, against 62.8% for the rule "always benign". But the head of the laboratory still cannot decide anything. What do the mistakes cost? Would a simpler rule do the same? Does the number hold in **her** laboratory? Who stops the model if it fails?

This capstone uses many earlier lessons and adds one new method, stacking.

!warn Methods, not medicine | This is a teaching example. The table is old and small, and all costs are invented. Nothing here is medical advice, and no model from this lesson may be used for a patient.

?check | The model has 98.5% accuracy in cross-validation. What is still missing before the laboratory can decide? | A model with more settings and more columns | The costs of the two kinds of mistakes, and a simple rule for a fair comparison | A second run of the cross-validation with another random seed | The accuracy on the training rows | 1 | A decision compares what happens with the model and without it.

=== question | From a wish to a decision
"Can a model help us?" cannot be tested. A useful question names five things: the **case**, the **action**, the **moment**, the **limit** and the **comparison**.

| Part | In our study |
|---|---|
| case | one cell sample with 30 measurements |
| action | an urgent second reading today, or the normal queue |
| moment | after the measurement |
| limit | the time of a specialist |
| comparison | read all samples urgently, or use a rule with one measurement |

The question is now: **"Which samples should get an urgent second reading today, so that the total cost is lower than with a simple rule?"**

**Today** the laboratory reads every sample urgently, because it has no rule. That is safe, but it costs 50 euros for each sample.

Then ask who is affected: the patient who waits, the specialist who gets more urgent work with each false alarm, and the laboratory that pays. Talk to all of them **before** you choose a measure.

!real Farming | A farm can ask: "Which 10 cows should the vet see this morning?" "Can we use our milk data?" names no case, no action and no limit.

?check | Which of these is a decision question? | Is boosting better than a forest for our table of pumps? | What is hidden in the data of our 400 pumps? | Can artificial intelligence improve our factory? | Which 5 pumps should we inspect this week instead of the 5 oldest ones? | 3 | It names the case, the action, the moment, the limit and the present rule.

---
**Put a price on each mistake.** We use two invented costs. An urgent reading costs **a = 50 euros**, for every sample that gets one. A malignant sample that waits in the normal queue costs **m = 1,000 euros**. A delay for a patient is more than money. But an open number is better than a hidden one.

```anim One missed sample is expensive
y = np.array([0, 0, 1, 1]); p = np.array([.02, .10, .60, .01]); c = np.array([0, 50, 50, 1000])
F("Four samples. 1 means malignant. The model gives each one a chance.", P("malignant", y), P("chance", p))
F("Samples with a chance of 0.05 or more are read today.", T("p >= 0.05"), P("chance", p, hl=p >= .05))
F("Each urgent reading costs 50 euros, also when the sample is malignant.", T("50 for each urgent reading"), P("cost", np.array([0, 50, 50, 0]), hl=p >= .05))
F("The last sample is malignant, but its chance was 0.01. This miss costs 1,000 euros.", T("1000 for each miss"), P("malignant", y, hl=[(0, 3)]), P("cost", c, mark=[(0, 3)]))
F("The model costs 1,100 euros. Reading all four samples urgently costs only 200.", T("0 + 50 + 50 + 1000"), P("model", 1100, mark=True), P("everybody", 200, hl=True))
F("One miss costs as much as 20 urgent readings. So the threshold must be low.", T("1000 / 50"), P("ratio", 20))
```

!formula Threshold from costs | `t = a ÷ m`. Here a is the cost of the action for every case that gets it, m is the cost of a missed case, and t is the probability from which the action pays. It has this form because the action pays when the expected loss without it is larger than its cost: `p × m > a`. If only false alarms cost a, use `a ÷ (a + m)` from lesson 4.

Here t = 50 ÷ 1,000 = 0.05.

---
**What must a model beat?** Without any model there are two rules: read everybody urgently, or nobody.

```python
import numpy as np
a, m = 50, 1000                    # invented costs: urgent reading, missed malignant sample
print("threshold a / m =", a / m)
print("euros per 100 samples")
print("share malignant   nobody urgent   everybody urgent   perfect model")
for share in [0.37, 0.10, 0.03]:
    print(f"{share:15.0%} {100 * share * m:15,.0f} {100 * a:18,} {100 * share * a:15,.0f}")
```

With 37% malignant samples, as in our table, reading everybody is far cheaper than reading nobody. With 3%, it is the other way round. The last column shows a perfect model. So you know **before any training** what the project can save at best: 5,000 − 1,850 = 3,150 euros per 100 samples in the first row.

!def Baseline policy | The best way of acting without the new model, such as "act on everyone", "act on nobody" or a short rule.

?check | An inspection costs 20 euros for every machine that gets one, a missed fault costs 400 euros, and 10% of 100 machines have a fault. What does the cheaper rule without a model cost? | 4,000 euros | 200 euros | 2,000 euros | 8,000 euros | 2 | Everybody costs 100 × 20 = 2,000 euros. Nobody costs 10 × 400 = 4,000 euros.

---
**Write the plan before you open the data.** A choice that you make after seeing results can follow the luck in these results. A dated plan protects you from this.

| Item | Our plan |
|---|---|
| test rows | 30% of the samples, drawn at random with equal shares, opened once |
| measure for choosing a model | log loss in nested cross-validation (lesson 13), because the threshold needs good chances |
| margin | a gain in log loss below 0.02 does not matter |
| rule of choice | take the simplest model within the margin of the best |
| simple rule to beat | a logistic regression with **one** measurement |
| threshold | 0.05, from the costs |
| final measure | euros per sample on the test rows, with a 95% interval |
| recommendation | "use the model" only if the whole interval of its saving lies above 0 |

Test your plan: could it lead to the answer "**do not use the model**"? If not, it is an advertisement.

!def Analysis plan | A dated document, written before the data is analysed, that fixes the question, the measure, the baseline, the split, the margin and the rule for the recommendation.

?check | When may you still change the margin of 0.02? | After the cross-validation, if two models are very close | Before any result is known, with a written reason | After the final test, if the interval contains 0 | At any time, because the margin is not a result | 1 | A margin that is chosen after the results can be chosen to fit them.

---
**Describe the data in a data card.** This is what the UCI page and the scikit-learn page say, and what they do not say.

| Item | Our table |
|---|---|
| origin | Wolberg, Street and Mangasarian; given to the UCI repository in 1995 |
| licence | CC BY 4.0: use and change it, but give credit |
| rows | 569 samples: 212 malignant, 357 benign |
| columns | 10 properties of the cell nuclei, each as mean, standard error and "worst" (the mean of the three largest values) |
| missing values | none, according to the page |
| **not documented there** | age, dates, units, how the samples were chosen, and whether one person appears twice |

Without dates you cannot test on later samples, and without ages you cannot compare age groups.

!def Data card | A short document that says where a data set comes from, what one row and each column mean, how the rows were selected, under which licence it may be used, and what is not known about it.

?check | The documentation does not say whether one person can have two samples. What does this mean for our study? | The result may be too good, and the report must say so | Nothing, because the table has no missing values in any of its columns | The model must be trained twice, once for each sample | All rows must be deleted | 0 | Two samples of one person can lie on both sides of the split (lesson 4). We cannot check this.

!key Decision, costs, plan | Turn the wish into a decision with costs and a simple rule to beat. Fix the measure, the margin and the final test before you see a result.

---
drill | question

=== data | Meet the real table
Now open the table. The checks may use all rows, but not the outcome of the test rows.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
table = load_breast_cancer()
X, y, names = table.data, 1 - table.target, [str(c) for c in table.feature_names]
print("rows, columns:", X.shape, "| not finite:", int((~np.isfinite(X)).sum()))
print("repeated rows:", len(X) - len(np.unique(X, axis=0)),
      "| constant columns:", int((X.std(axis=0) == 0).sum()))
print("rows with 'worst' below 'mean':", int((X[:, 20:] < X[:, :10]).any(axis=1).sum()))
radius, perimeter, area = X[:, 0], X[:, 2], X[:, 3]
ratio = area / (np.pi * radius ** 2)
print("area / circle with this radius: from", ratio.min().round(2), "to", ratio.max().round(2))
short = perimeter ** 2 < 4 * np.pi * area
print("perimeter shorter than possible for its area:", int(short.sum()))
print("columns with zeros:", [names[j] for j in np.flatnonzero((X == 0).any(axis=0))])
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
zero = (A == 0).any(axis=1)
print("rows with zeros:", int((X == 0).any(axis=1).sum()), "| in the working rows:",
      int(zero.sum()), "| malignant among these:", int(a[zero].sum()))
```

After the usual checks come checks that use **knowledge about the real thing**:

- The "worst" value is a mean of the three largest values, so it can never be below the mean of all.
- A nucleus is almost round, so its area should be near π × radius². It is, within 8%.
- No shape has a shorter outline than a circle of the same area.

Then the zeros: 13 samples have 0 for concavity and concave points. Is this a hidden code for "missing"? These columns measure dents in the outline, and a smooth nucleus has none. All 9 of these samples in the working rows are benign. So we keep the zeros, and write this down as an assumption.

!def Plausibility check | A test that compares recorded values with facts about the real thing, for example that a part is never larger than the whole or that an end is never before its start.

?check | A table of parcels has a few rows with a mass of 0 kg. What do you do first? | Delete the column with the mass | Keep the zeros, because all numbers are allowed | Replace them with the largest mass | Treat them as missing and ask about the scale | 3 | A parcel cannot have no mass, so the zero is probably a code. For dents in a cell, zero is a real value.

---
**Related columns.** Radius, perimeter and area describe one thing: the size.

```figure Radius, perimeter and area carry almost the same information
from sklearn.datasets import load_breast_cancer; from sklearn.model_selection import train_test_split
D = load_breast_cancer(); A = train_test_split(D.data, D.target, test_size=.3, stratify=D.target, random_state=0)[0]; o = [0, 2, 3, 5, 6, 7, 4, 8, 9, 1]; N = [str(D.feature_names[i])[5:] for i in o]; C = np.abs(np.corrcoef(A[:, o].T)); from matplotlib.colors import LinearSegmentedColormap
fig, ax = plt.subplots(figsize=(6, 5)); ax.imshow(C, cmap=LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#EAF0FF", "#2F5BD3"]), vmin=0, vmax=1)
for i in range(10):
    for j in range(10): ax.text(j, i, f"{C[i, j]:.1f}", ha="center", va="center", fontsize=9, color="white" if C[i, j] > .75 else "#16171B")
ax.set_yticks(range(10)); ax.set_yticklabels(N, fontsize=10); ax.set_xticks(range(10)); ax.set_xticklabels(N, fontsize=10, rotation=55, ha="right"); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
```

The chart shows the correlations, without their sign, of the ten "mean" columns in the working rows. The first three form one block, and compactness, concavity and concave points a second one.

This matters mainly for the **explanation**. Fit a line on four columns that all measure size, on five bootstrap samples (lesson 11):

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y, names = table.data, 1 - table.target, list(table.feature_names)
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
r = np.corrcoef(A.T)
size = [names.index(c) for c in ["mean radius", "mean perimeter", "mean area", "worst radius"]]
print("mean radius with perimeter, area, worst radius:", r[0, size[1:]].round(3))
strong = np.abs(np.triu(r, 1)) > 0.9
print("pairs with |r| above 0.9:", int(strong.sum()), "of", 30 * 29 // 2)
Z = StandardScaler().fit_transform(A)
rng = np.random.default_rng(0)
print("weights in five bootstrap samples (almost no penalty)")
W = []
for _ in range(5):
    i = rng.integers(0, len(a), len(a))
    W.append(LogisticRegression(C=100, max_iter=5000).fit(Z[i][:, size], a[i]).coef_[0])
for name, w in zip(np.array(names)[size], np.array(W).T):
    print(f"{name:15}", " ".join(f"{v:7.1f}" for v in w))
```

The weight of the mean radius is negative each time. Read alone, it says: "Larger cells are less dangerous." This is wrong: malignant samples in this table have larger cells. The other columns carry this effect, and the negative weight only corrects them.

---
Two equal columns show the reason.

```anim Two columns, one effect
x = np.array([1, 2, 3])
F("Two columns with the same values, for three samples.", P("radius", x), P("perimeter", x))
F("Model A gives all the weight to the first column.", T("4 * radius + 0 * perimeter"), P("model A", 4 * x, hl=np.ones(3, bool)))
F("Model B has a negative weight for the radius and a large one for the perimeter.", T("-3 * radius + 7 * perimeter"), P("-3 * radius", -3 * x), O("+"), P("7 * perimeter", 7 * x))
F("Both models predict the same. The data cannot say which weights are right.", T("-3 + 7 = 4"), P("model A", 4 * x), P("model B", 4 * x, mark=np.ones(3, bool)))
F("Only the sum of the two weights has a meaning: 4 for the whole family \"size\".", P("sum of the weights", 4, mark=True))
```

So never read one weight from a group of related columns. Read the family as a whole, or keep one column of it.

!warn A sign is not a direction | A negative weight in a model with related columns does not mean that the column lowers the risk. It says what the column adds when all others stay fixed, and related columns change together.

---
**The split and the strong simple rule.** The 171 test rows are locked now. All work uses the other 398.

The simple rule uses one measurement, chosen from the ten "worst" columns. This choice is also training, so it happens **inside** each fold.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y, names = table.data, 1 - table.target, list(table.feature_names)
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
outer = StratifiedKFold(5, shuffle=True, random_state=0)
rule = make_pipeline(StandardScaler(), LogisticRegression())
loss, p = [], np.zeros(len(a))
for train, test in outer.split(A, a):
    score = [cross_val_score(rule, A[train][:, [j]], a[train], cv=3,
                             scoring="neg_log_loss").mean() for j in range(20, 30)]
    j = 20 + int(np.argmax(score))                 # chosen without the test fold
    p[test] = rule.fit(A[train][:, [j]], a[train]).predict_proba(A[test][:, [j]])[:, 1]
    loss.append(log_loss(a[test], p[test]))
    print("best column:", names[j], "| log loss", round(loss[-1], 3))
always = log_loss(a, np.full(len(a), a.mean()))
cost = np.where(p >= 0.05, 50, 1000 * a).mean()
print(f"one column: log loss {np.mean(loss):.3f} (always the share: {always:.3f}), "
      f"{cost:.1f} euros per sample")
```

All five folds choose the same column, the worst perimeter. The rule in words: "Read samples with large nuclei first."

It is also strong. The log loss is 0.200, against 0.660 for a constant answer. The cost is 37.9 euros per sample, against 50 for reading everybody. **This is the number to beat.**

!real Energy | An energy company can compare each new model for tomorrow's demand with the demand of the same day last week.

?check | Why is the best column chosen again in each fold? | It makes the program faster | Each fold then has its own test column | The test fold may not take part in any choice | The five results must be different from each other | 2 | If the test fold helps to choose the column, it is no longer unseen, and the score becomes too good.

!key Check, document, simplify | Test the table with facts about the real thing, write down what nobody knows, read related columns as a family, and measure a strong simple rule first.

---
drill | data

=== models | A fair comparison, and a stack
Four kinds of models meet the simple rule: a line (logistic regression, lesson 3), k nearest neighbours (lesson 7), a random forest (lesson 11) and boosting (lesson 12). For a fair comparison, they get the same outer folds, the same measure, their own preparation in a pipeline, and a small search in inner folds. This is nested cross-validation from lesson 13.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y = table.data, 1 - table.target
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
outer = StratifiedKFold(5, shuffle=True, random_state=0)
inner = StratifiedKFold(3, shuffle=True, random_state=1)
scaled = lambda m: Pipeline([("scale", StandardScaler()), ("m", m)])
models = {
    "line": (scaled(LogisticRegression(max_iter=2000)), {"m__C": [0.01, 0.1, 1, 10]}),
    "neighbours": (scaled(KNeighborsClassifier()), {"m__n_neighbors": [5, 11, 21, 41]}),
    "forest": (RandomForestClassifier(10, random_state=0), {"min_samples_leaf": [5, 10]}),
    "boosting": (GradientBoostingClassifier(n_estimators=15, max_depth=2, max_features=3,
                                            random_state=0), {"learning_rate": [0.1, 0.3]})}
print("log loss     fold 1  fold 2  fold 3  fold 4  fold 5    mean")
for name, (model, grid) in models.items():
    search = GridSearchCV(model, grid, cv=inner, scoring="neg_log_loss")
    e = -cross_val_score(search, A, a, cv=outer, scoring="neg_log_loss")
    print(f"{name:11}", "".join(f"{v:8.3f}" for v in e), f"{e.mean():8.3f}")
```

The line has the lowest mean loss, 0.090. But look at fold 5: the line jumps to 0.234, and the neighbours to 0.577. Log loss punishes a model that is very sure and wrong. This fold contains malignant samples that the line called almost certainly benign. **A mean hides this, so always print the folds.** We will meet one of them again.

?check | Each model gets its own small search, but the forest is searched with 2 settings and the line with 4. What is the danger? | The forest may look weaker than it is | The line will always win, because it is faster | The outer folds become different for each of the models | The test rows are used twice | 0 | A comparison also measures the effort. The small search is a limit of the study, and the report should name it.

---
Now use the plan, and nothing else.

```python
import numpy as np
from scipy import stats
loss = {"one column": [0.174, 0.167, 0.219, 0.166, 0.275],       # from simple to complex
        "line":       [0.052, 0.051, 0.048, 0.062, 0.234],      # copied from the outputs above
        "neighbours": [0.063, 0.089, 0.153, 0.155, 0.577],
        "forest":     [0.129, 0.114, 0.129, 0.140, 0.152],
        "boosting":   [0.091, 0.090, 0.147, 0.156, 0.143]}
margin = 0.02                                                    # written in the plan
mean = {k: np.mean(v) for k, v in loss.items()}
limit = min(mean.values()) + margin
choice = next(k for k in loss if mean[k] <= limit)       # the first one inside the margin
print(f"limit {limit:.3f} -> choice: {choice}")
for k in loss:
    if k == "line": continue
    d = np.array(loss[k]) - np.array(loss["line"])
    half = stats.t.ppf(0.975, 4) * np.sqrt((1 / 5 + 1 / 4) * d.var(ddof=1))
    low, high = d.mean() - half, d.mean() + half
    print(f"{k:11} minus line: {d.mean():.3f}  (95% interval {low:.3f} to {high:.3f})")
```

- **Against one column**, the line is clearly better. The whole interval lies above the margin of 0.02.
- **Against the other three**, the line is better on average, but the intervals contain 0.

The line is the simplest model within the margin, so we choose it. In this table the complex models bring nothing that we can measure.

Is that fair? Our forest has only 10 trees and boosting only 15, so that the program is quick in a browser. So we also ran larger versions on our own computer: a forest with 300 trees reached 0.113, and boosting with up to 300 rounds 0.120. The line (0.090) stays in front.

```figure No rival is clearly better than the line
L = {"one column": [.174, .167, .219, .166, .275], "neighbours": [.063, .089, .153, .155, .577], "forest": [.129, .114, .129, .140, .152], "boosting": [.091, .090, .147, .156, .143]}; b = np.array([.052, .051, .048, .062, .234]); fig, ax = plt.subplots(figsize=(6, 3.2)); ax.axvspan(-.02, .02, color="#EAF0FF"); ax.axvline(0, color="#16171B", lw=1)
for i, (n, v) in enumerate(L.items()):
    d = np.array(v) - b; h = 2.776 * np.sqrt(.45 * d.var(ddof=1)); c = "#B42318" if d.mean() - h > 0 else "#2F5BD3"; ax.plot([d.mean() - h, d.mean() + h], [i, i], color=c, lw=3); ax.scatter([d.mean()], [i], color=c, s=45, zorder=4)
ax.set_yticks(range(4)); ax.set_yticklabels(list(L), fontsize=11); ax.set_ylim(3.6, -.6); ax.set_xlabel("log loss minus the loss of the line, 95% interval", fontsize=11); ax.tick_params(axis="x", labelsize=10)
```

The shaded strip is the margin. Only the red interval, one column, lies completely on the right, where the loss is higher.

?check | The forest's interval against the line goes from −0.088 to 0.175. What does this say? | The two models are proved to be equal | The forest is worse by 0.043 for every new sample | The folds are too few and too different to tell which one is better | The forest needs exactly five times as many trees | 2 | A wide interval around 0 means that we do not know.

---
**Stacking: let a model combine the models.** A forest takes the mean of many models of the **same** kind. Stacking combines **different** kinds, and it learns how much to trust each one.

The **base models** predict the outcome from the measurements. The **top model**, usually a small line, predicts the outcome from the predictions of the base models.

There is one trap. If a base model predicts rows that it was trained on, it looks far too good, and the top model trusts it too much. So use **out-of-fold predictions**.

```anim The training table for the top model
y = np.array([3, 5, 4, 8, 7, 9]); f = np.array([0, 1, 2, 0, 1, 2]); q = np.array([y[f != g].mean() for g in f]); d = np.full(6, "", dtype=object)
F("Six rows with a numeric outcome. Each row belongs to fold 0, 1 or 2.", P("outcome", y), P("fold", f))
a = d.copy(); a[f == 0] = q[f == 0]
F("Train base model A on folds 1 and 2. Here A only predicts the mean: 6.25.", T("mean of 5, 4, 7, 9"), P("outcome", y, hl=f != 0), P("fold", f))
F("Write this prediction into the rows of fold 0. A has not seen them.", P("prediction of A", a, mark=f == 0))
a[f == 1] = q[f == 1]
F("Do the same for fold 1: the mean of 3, 4, 8 and 9 is 6.", T("train on folds 0 and 2"), P("prediction of A", a, mark=f == 1))
a[f == 2] = q[f == 2]
F("And for fold 2. Now every row has a prediction from a model that never saw it.", T("train on folds 0 and 1"), P("prediction of A", a, mark=f == 2))
F("Repeat this with base model B. The two columns are the training table of the top model.", T("top model: outcome from A and B"), P("prediction of A", a, hl=np.ones(6, bool)), P("outcome", y))
```

!def Out-of-fold prediction | The prediction for a training row from a model that was trained on the other folds only. Every row gets exactly one, so the predictions look like predictions for new rows.

!def Stacking | An ensemble in which a top model (also called meta-model; in scikit-learn `final_estimator`) is trained on the out-of-fold predictions of several different base models. For a new case, the base models, fitted on all training rows, predict first, and the top model combines their answers.

!formula Top model for chances | `log odds of the stack = b + w₁ × s₁ + w₂ × s₂ + ...`. Here sᵢ is the log odds that base model i gives, wᵢ is the trust that the top model has learned for it, and b is a correction for all cases. Log odds are used because a line can add them without leaving the range from 0 to 1 for the final chance.

?check | Row 12 lies in fold 3 of 5. Which base model may write its prediction into the training table of the top model? | One trained on all five folds | One trained on folds 1, 2, 4 and 5 | One trained on fold 3 | The one with the lowest training error | 1 | The base model may not have seen row 12.

---
Test both versions with our three base models. `cross_val_predict` returns out-of-fold predictions.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y = table.data, 1 - table.target
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
base = [make_pipeline(StandardScaler(), LogisticRegression()),
        make_pipeline(StandardScaler(), KNeighborsClassifier(11)),
        RandomForestClassifier(40, random_state=0)]
def log_odds(p):
    p = np.clip(p, 0.01, 0.99)                     # no chance of exactly 0 or 1
    return np.log(p / (1 - p))
def fitted(tr, te):       # with te = tr: the models judge rows that they saw
    return np.column_stack([m.fit(A[tr], a[tr]).predict_proba(A[te])[:, 1] for m in base])
def out_of_fold(tr):      # each row is judged by models that did not see it
    return np.column_stack([cross_val_predict(m, A[tr], a[tr], cv=3,
                                              method="predict_proba")[:, 1] for m in base])
p = {"line alone": [], "stack, seen rows": [], "stack, out-of-fold": []}
w = {"stack, seen rows": [], "stack, out-of-fold": []}
real = []
for tr, te in cv.split(A, a):
    new = fitted(tr, te)
    real.append(a[te])
    p["line alone"].append(np.clip(new[:, 0], .01, .99))
    for name, Q in [("stack, seen rows", fitted(tr, tr)),
                    ("stack, out-of-fold", out_of_fold(tr))]:
        top = LogisticRegression().fit(log_odds(Q), a[tr])
        w[name].append(top.coef_[0]); p[name].append(top.predict_proba(log_odds(new))[:, 1])
for name in p:
    loss = np.mean([log_loss(r, q) for r, q in zip(real, p[name])])
    print(f"{name:19} log loss {loss:.3f}")
print("mean weights of line, neighbours, forest")
for name in w:
    print(f"{name:19} {np.mean(w[name], axis=0).round(2)}")
```

With seen rows, the top model gives most of its trust to the forest (1.85), because a forest nearly remembers its training rows. The loss (0.091) is worse than for the line alone. With out-of-fold predictions, the line gets the largest weight, and the loss is the best of the three: 0.071.

Is the stack now our model? The gain against the line is 0.076 − 0.071 = 0.005, far below the margin of 0.02. For it, the laboratory would have to run and explain four models. **We keep the line.** (Its loss was 0.090 above. Here C is fixed at 1, and chances are cut at 0.01 and 0.99.)

In scikit-learn, `StackingClassifier` and `StackingRegressor` do all this for you. According to the user guide, a stack is usually about as good as the best base model, sometimes better, and expensive to train.

!real Banking | A bank with a line for salary data and a text model for payment notes can stack the two. They see different information, so their mistakes differ, and a stack can help.

!key Same rules for all, then the simplest | Compare whole ways of working in nested folds, print every fold, and take the simplest model within the margin. A stack must learn from out-of-fold predictions, and it must earn its extra work.

---
drill | models

=== decision | From chances to a tested decision
The threshold a ÷ m is right only if a chance of 5% really means 5%. So first check the calibration (lesson 15), with out-of-fold predictions for the working rows.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y = table.data, 1 - table.target
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), A, a, cv=cv,
                      method="predict_proba")[:, 1]
print("said          cases  mean said  really malignant")
for low, high in [(0, .05), (.05, .2), (.2, .8), (.8, .95), (.95, 1.01)]:
    k = (p >= low) & (p < high)
    print(f"{low:.2f} to {min(high, 1):.2f} {k.sum():6} {p[k].mean():10.3f}",
          f"{a[k].sum():8} = {a[k].mean():.3f}")
print("\nthreshold  urgent  missed  euros per sample")
for t in [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]:
    urgent = p >= t
    cost = np.where(urgent, 50, 1000 * a).mean()
    print(f"{t:9.2f} {urgent.sum():7} {a[~urgent].sum():7} {cost:12.1f}")
```

**The upper table.** Where the model says about 0.5%, one of 215 samples is malignant. Where it says 11.6%, it is 8.3%. We see no clear fault, but with only 60 samples between 0.05 and 0.95 we cannot prove much.

**The lower table.** The threshold from the costs, 0.05, is also the cheapest one here: 25.5 euros per sample.

```figure From 2% to 20%, the cost of the line hardly changes
from sklearn.datasets import load_breast_cancer; from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
D = load_breast_cancer(); A, _, a, _ = train_test_split(D.data, 1 - D.target, test_size=.3, stratify=D.target, random_state=0); cv = StratifiedKFold(5, shuffle=True, random_state=0); M = make_pipeline(StandardScaler(), LogisticRegression()); T = np.geomspace(.005, .7, 160); fig, ax = plt.subplots(figsize=(6, 3.5)); ax.axvspan(.02, .2, color="#EAF0FF"); ax.axhline(50, color="#8A92A6", lw=1.6, ls="--"); ax.axvline(.05, color="#1F8A4F", lw=1.2)
for Z, c, n, x, y in [(A, "#2F5BD3", "line, 30 columns", .0065, 21), (A[:, [22]], "#B42318", "one column", .0065, 36)]:
    p = cross_val_predict(M, Z, a, cv=cv, method="predict_proba")[:, 1]; ax.plot(T, [np.where(p >= t, 50, 1000 * a).mean() for t in T], color=c, lw=2.2); ax.text(x, y, n, color=c, fontsize=10.5)
ax.text(.0055, 52.5, "read everybody", fontsize=10, color="#5b6272"); ax.text(.053, 73, "a ÷ m = 0.05", fontsize=10, color="#1F8A4F"); ax.set_xscale("log"); ax.set_xticks([.01, .02, .05, .1, .2, .5]); ax.set_xticklabels(["1%", "2%", "5%", "10%", "20%", "50%"], fontsize=10); ax.minorticks_off(); ax.set_ylim(15, 80); ax.set_xlabel("threshold", fontsize=11); ax.set_ylabel("euros per sample", fontsize=11)
```

The flat part of the blue curve is good news, because nobody knows the cost of a miss exactly. A wrong threshold does little harm here.

?check | The staff now say that a missed sample costs 2,500 euros, and an urgent reading still costs 50. Which threshold follows? | 0.05 | 0.50 | 0.125 | 0.02 | 3 | 50 ÷ 2,500 = 0.02. A more expensive miss needs a lower threshold.

---
**Open the test rows, once.** All is fixed: the line with C = 1 (the inner searches chose it in four of five folds), the threshold 0.05, and the simple rule. Fit both on the 398 working rows and judge the 171 test rows.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y = table.data, 1 - table.target
A, B, a, b = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
col = list(table.feature_names).index("worst perimeter")
def costs(train, test, t=0.05):                       # euros for each test sample
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(train, a)
    urgent = m.predict_proba(test)[:, 1] >= t
    return np.where(urgent, 50, 1000 * b), urgent
line, urgent = costs(A, B)
one, urgent1 = costs(A[:, [col]], B[:, [col]])
def wilson(k, n, z=1.96):
    q = k / n; mid = q + z * z / (2 * n)
    r = z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n))
    return (mid - r) / (1 + z * z / n), (mid + r) / (1 + z * z / n)
for name, u, c in [("line", urgent, line), ("one column", urgent1, one)]:
    found = int(b[u].sum()); low, high = wilson(found, b.sum())
    print(f"{name:10} urgent {u.sum()} of {len(b)} | found {found} of {b.sum()} malignant "
          f"({low:.1%} to {high:.1%}) | {c.mean():.1f} euros per sample")
rng = np.random.default_rng(0)
i = rng.integers(0, len(b), (5000, len(b)))            # 5,000 bootstrap samples of test rows
for name, d in [("one column minus line", one - line),
                ("everybody urgent minus line", 50 - line),
                ("everybody urgent minus one column", 50 - one)]:
    low, high = np.quantile(d[i].mean(axis=1), [0.025, 0.975])
    print(f"{name}: {d.mean():.1f} euros per sample (95% interval {low:.1f} to {high:.1f})")
```

The bootstrap (lesson 4) draws the test rows again 5,000 times and keeps the two costs of one sample together.

- Against **reading everybody**, the line saves 19.9 euros per sample (5.6 to 28.4), and one column saves 17.5 (14.0 to 21.1).
- Against **one column**, it saves 2.3 euros, and the interval goes from −11.4 to 10.5. In plain words: the data fits a saving of 10 euros, and also a loss of 11. The line needs 28 fewer urgent readings, but it missed one malignant sample. The simple rule missed none.

!warn A bootstrap cannot imagine what it has not seen | The line missed only one sample and the simple rule none. So the bootstrap hardly knows misses, and its intervals against "read everybody" are **too narrow**. The Wilson limits say more: the line may find only 91.7%. That would be about 5 misses among 64, and 55 euros per sample, more than the 50 for reading everybody. The working rows tell the same story: with predictions from cross-validation, the simple rule missed **2 of 148** malignant samples there and saved 12.1 euros (3.8 to 18.0).

The plan says: recommend the model only if the whole interval lies above 0. It does not. So the answer to the laboratory is: **keep the simple rule for now**, and compare both on more samples.

This is "not proved", not "no saving". The interval covers only the luck of these 171 rows, not of the split. After the study we repeated it with 200 random splits. The mean saving was 9.0 euros, and in 155 splits the whole interval was above 0. So our split was an unlucky one. We keep the answer, because the plan allowed one test, but this is a good reason for a larger trial.

```figure Against one column, no saving is proved; one miss decides both intervals
fig, ax = plt.subplots(figsize=(6, 2.5)); ax.axvline(0, color="#16171B", lw=1)
for i, (m, l, h, c) in enumerate([(19.9, 5.6, 28.4, "#1F8A4F"), (2.3, -11.4, 10.5, "#8A92A6")]): ax.plot([l, h], [i, i], color=c, lw=4); ax.scatter([m], [i], color=c, s=60, zorder=4); ax.text(m, i - .2, f"{m}", ha="center", fontsize=11, color="#16171B")
ax.set_yticks([0, 1]); ax.set_yticklabels(["against reading\neverybody", "against the\none-column rule"], fontsize=11); ax.set_ylim(1.5, -.6); ax.set_xlabel("saving of the line, euros per sample, 95% interval", fontsize=11); ax.tick_params(axis="x", labelsize=10)
```

---
Why is the interval so wide? One missed sample costs as much as 20 readings, and there is only one.

```anim One rare miss rules the interval
s = np.array([50, 0, 50, -950, 50, 50]); I = [np.array([0, 1, 2, 4, 5, 5]), np.array([3, 1, 2, 4, 5, 0]), np.array([3, 3, 2, 4, 0, 1])]
F("The saving of a model for six samples. It saved four readings and missed one malignant sample.", T("saving = simple rule - model"), P("saving", s, hl=s < 0))
F("The mean saving is −125 euros.", T("(4 * 50 - 950) / 6"), P("saving", s), P("mean", -125, hl=True))
F("Bootstrap sample 1 does not contain the miss. The mean is about +42.", P("sample 1", s[I[0]]), P("mean", round(s[I[0]].mean()), mark=True))
F("Sample 2 contains it once: −125 again.", P("sample 2", s[I[1]], hl=s[I[1]] < 0), P("mean", round(s[I[1]].mean())))
F("Sample 3 contains it twice: −292.", P("sample 3", s[I[2]], hl=s[I[2]] < 0), P("mean", round(s[I[2]].mean()), hl=True))
F("So the interval is wide. Only more samples can make it narrow.", P("the three means", np.array([42, -125, -292])))
```

The width shrinks with the square root of the number of rows. To make this interval 5 times narrower, we need about 25 times as many samples: more than 4,000.

And if a test shows **no** miss at all?

!formula Rule of three | `upper limit ≈ 3 ÷ n`. Here n is the number of cases in which the event could have happened, and it happened 0 times. The upper limit is the largest rate that still fits the data at 95%. It has this form because a rate of 3 ÷ n would give zero events with a chance of about 5% (e⁻³ ≈ 0.05).

The simple rule found 64 of 64 malignant samples, but it could still miss up to about 3 ÷ 64 = 4.7%.

?check | A fraud model found all 30 frauds in the test. Which statement is honest? | It finds every fraud | It may still miss up to about 10% of the frauds | It may miss at most 0.3% of the frauds | The test is useless, because nothing went wrong | 1 | 3 ÷ 30 = 0.10.

---
**Look at the mistakes one by one, and at the groups.** The test rows are closed, so we use the working rows.

```python
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y, names = table.data, 1 - table.target, list(table.feature_names)
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), A, a, cv=cv,
                      method="predict_proba")[:, 1]
show = [names.index(c) for c in ["worst perimeter", "worst texture", "worst concave points"]]
df = pd.DataFrame(A[:, show].round(2), columns=[names[j] for j in show])
df.insert(0, "chance", p.round(4)); df.insert(0, "malignant", a)
print(df[(a == 1) & (p < 0.05)].to_string())
print("\nmedian of each class"); print(df.groupby("malignant").median().round(2).to_string())
small = A[:, 0] < np.quantile(A[:, 0], 1 / 3); large = A[:, 0] >= np.quantile(A[:, 0], 2 / 3)
print("\nmean radius  cases  malignant  missed  urgent but benign")
for name, k in [("smallest", small), ("middle", ~small & ~large), ("largest", large)]:
    missed, false = (a[k] * (p[k] < .05)).sum(), ((1 - a[k]) * (p[k] >= .05)).sum()
    print(f"{name:11} {k.sum():6} {a[k].sum():9} {missed:8} {false:8}")
```

Sample 290 of the working rows is the missed one. It is malignant, but its values lie near the **benign** medians: small nuclei, usual texture, few dents. The model is almost sure and wrong. So a low chance is no proof, and a person must still read every sample in the normal queue.

**Groups.** The table has no age and no hospital, so we can only compare groups such as small and large nuclei. The only miss lies among the smallest nuclei, where 1 of 5 malignant samples was missed. This number is far too small for a rate, but it fits sample 290. Always name the groups that you could **not** check.

?check | In the group "smallest nuclei", 1 of 5 malignant samples was missed. What belongs in the report? | Nothing, because 5 cases are too few to be mentioned | The model misses 20% of all malignant samples with small nuclei | The model is unfair and must be deleted | The count 1 of 5, and a plan to collect more | 3 | Give the count, not a rate. It is a warning, not a proof.

---
**Explain by family.** Single weights mean nothing here. So shuffle whole families of related columns together (permutation importance, lesson 11).

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y, names = table.data, 1 - table.target, list(table.feature_names)
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
words = {"size": ["radius", "perimeter", "area"], "texture": ["texture"],
         "outline": ["concav", "compact"],
         "smoothness": ["smoothness"], "symmetry": ["symmetry"], "fractal": ["fractal"]}
family = {k: [j for j, n in enumerate(names) if any(w in n for w in v)]
          for k, v in words.items()}
family["mean radius alone"] = [0]
rng = np.random.default_rng(0)
rise = {k: [] for k in family}
for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(A, a):
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(A[train], a[train])
    before = log_loss(a[test], m.predict_proba(A[test])[:, 1])
    for k, cols in family.items():
        for _ in range(10):                            # shuffle the family as one block
            S = A[test].copy(); S[:, cols] = S[rng.permutation(len(S))][:, cols]
            rise[k].append(log_loss(a[test], m.predict_proba(S)[:, 1]) - before)
for k in sorted(rise, key=lambda k: -np.mean(rise[k])):
    print(f"{k:18} {len(family[k])} columns   log loss rises by {np.mean(rise[k]):.2f}")
```

The mean radius alone seems useless: the loss rises by 0.01. The family "size" raises it by 1.29. If you shuffle one of nine related columns, the other eight still carry the size.

For the head of the laboratory: "The model mostly looks at the size of the nuclei, and then at dents in their outline." This says how the **model** works, not what causes the disease (lesson 22).

?check | Shuffling "mean area" alone changes almost nothing. What may you conclude? | The size of the nuclei does not matter to the model | The column must have been measured wrongly | Other columns may carry the same information | The model does not use any weights | 2 | Shuffle the whole family before you call a column useless.

!key Check the chances, test once, read the mistakes | Take the threshold from the costs, open the test rows once, compare with the strong simple rule and an interval, and follow the plan also when the answer is "keep the simple rule".

---
drill | decision

=== deliver | Deliver the study, and know when to stop
Another person must be able to **use** the study, **check** it and **stop** the model. That needs a report, a model card and a stop rule. Here is our report.

> **Which samples should be read today?** From Monday, try the simple rule for three months: read the samples with large nuclei urgently, from a chance of 5%, and the others in the normal queue. On these data this means: a worst perimeter of about 88.5 or more. On 171 new samples it needed 111 urgent readings, and today it is all 171. It saved 17.5 euros per sample.
>
> **The risk:** it missed 0 of 64 malignant samples in the test, but 2 of 148 in the working rows. Up to about 5% is possible, and then nothing is saved. So every sample in the normal queue is still read by a person, the misses are counted, and at 5 misses in 100 malignant samples we go back to reading everything urgently.
>
> **The larger model** needed only 83 urgent readings, but it missed 1 of 64 malignant samples. Its extra saving of 2.3 euros per sample is not proved (95% interval −11.4 to 10.5).
>
> **What we recommend:** a **silent trial** of the larger model. It makes predictions beside the simple rule, but nobody acts on them, until about 4,000 samples are checked. Then decide again.
>
> **What could go wrong:** the table was published in 1995, we do not know how the samples were chosen, and nothing is known about age. The costs are assumptions.

**One sentence for a manager:** "The new model could save a quarter of the urgent readings, but it missed one serious case that the simple rule found, so we should test both on more samples first."

?check | Which first sentence is best for a report? | We compared five models with nested cross-validation in five outer and three inner folds | Try the simple rule, because the extra saving of the larger model is not yet proved | The model reached an accuracy of 98.5% on the working rows | This report has four parts and an appendix with all results of the study | 1 | The reader wants the answer to the decision first.

---
**The model card.** It travels with the model. This one is for the larger model in the silent trial. Margaret Mitchell and colleagues proposed this format in 2019: say what the model is for, what it is **not** for, and how it performs in different groups.

```python
import json
card = {
    "model": "logistic regression, C = 1, 30 scaled measurements, version 1.0",
    "data": "Breast Cancer Wisconsin (Diagnostic), UCI, CC BY 4.0, 569 samples, 212 malignant",
    "intended use": "teaching example: which cell samples get an urgent second reading",
    "not for": "diagnosis, screening, real patients, pictures from another machine",
    "threshold": {"value": 0.05, "from": "reading 50 euros / missed case 1000 euros (invented)"},
    "test": {"samples": 171, "malignant": 64, "found": 63,
             "found, 95% interval": "91.7% to 99.7%",
             "euros per sample": 30.1, "one-column rule": 32.5},
    "status": "silent trial, not in use",
    "groups checked": "small, middle and large cells",
    "groups not checked": "age, sex, ethnic group, hospital: not in the table",
    "stop if": ""}
needed = ["intended use", "not for", "test", "groups not checked", "stop if", "contact"]
print("empty or missing:", [k for k in needed if not card.get(k)])
card["stop if"] = "5 or more missed of 100 malignant samples, or a new scanner"
card["contact"] = "the team mailbox of the laboratory"
print("empty or missing:", [k for k in needed if not card.get(k)])
print(json.dumps(card["test"], indent=1))
```

!def Model card | A short document that is published with a model. It states the version, the data, the intended and the excluded uses, the test results with uncertainty and by group, the limits, and a contact.

For medical prediction models there is a checklist with 27 items, **TRIPOD+AI** (2024). It asks, for example, for the dates of the data and for fairness. Our table leaves both open.

?check | Which line of a model card protects patients most directly? | "Not for: diagnosis, or pictures from another scanner" | "The model was trained with version 1.6 of the library" | "The model is very accurate and has been tested many times by our experts" | "The model has 30 inputs" | 0 | It says what was never tested.

---
**The new place is different.** In our table 37% of the samples are malignant. Another laboratory may see 3%. If the cases inside each class look alike, the prior correction of lesson 14 moves the chances to the new share.

```anim The same model in two laboratories
C = ["malignant", "benign"]
F("The model marks 99.3% of the malignant and 14.4% of the benign samples as urgent.", T("rates from the working rows"), P("urgent", pd.DataFrame([[.993, .144]], columns=C, index=["rate"])))
F("Laboratory A has 370 malignant samples in 1,000.", P("samples", pd.DataFrame([[370, 630]], columns=C, index=["A"])))
F("Multiply by the rates: 367 right alarms and 91 false ones. 80% of the alarms are right.", T("367 / (367 + 91)"), P("urgent", pd.DataFrame([[367, 91]], columns=C, index=["A"]), hl=[(0, 0)]), P("precision", .80, mark=True))
F("Laboratory B has only 30 malignant samples in 1,000.", P("samples", pd.DataFrame([[30, 970]], columns=C, index=["B"])))
F("Now there are 30 right alarms and 140 false ones. Only 18% of the alarms are right.", T("30 / (30 + 140)"), P("urgent", pd.DataFrame([[30, 140]], columns=C, index=["B"]), hl=[(0, 1)]), P("precision", .18, mark=True))
F("The model has not changed. Its chances were made for A, so they are too high for B.", T("correct the odds, then use the threshold"), P("share of malignant", pd.DataFrame([[.37, .03]], columns=["A", "B"], index=["share"])))
```

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y = table.data, 1 - table.target
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), A, a, cv=cv,
                      method="predict_proba")[:, 1]
p = np.clip(p, 1e-9, 1 - 1e-9)                  # a chance of exactly 1 has no odds
s1 = a.mean()
print("share   urgent, old chances   urgent, corrected   euros: old  corrected  nobody urgent")
for s2 in [s1, 0.10, 0.03]:
    w = np.where(a == 1, s2 / s1, (1 - s2) / (1 - s1))       # as if the share were s2
    odds = p / (1 - p) * (s2 / (1 - s2)) / (s1 / (1 - s1))
    new = odds / (1 + odds)
    cost = lambda q: np.average(np.where(q >= 0.05, 50, 1000 * a), weights=w)
    share = lambda q: np.average(q >= 0.05, weights=w)
    print(f"{s2:5.0%} {share(p):14.1%} {share(new):20.1%}"
          f" {cost(p):17.1f} {cost(new):9.1f} {1000 * s2:12.1f}")
```

At a share of 3%, the old chances send 16.9% of all samples to an urgent reading, and the corrected ones 3.7%. The cost falls from 8.7 to 2.7 euros per sample.

This is a calculation, not a test in a second laboratory. Only new local data can show whether malignant samples really look the same there.

!warn Do not carry the chances to a new place | A model that is calibrated in one hospital can promise far too much in another one. Check the local share of positives, correct the odds, and run a silent trial.

---
**What to watch, and when to stop.** The world around a model changes. Four checks need different data:

| Check | Example |
|---|---|
| technical | empty columns, wrong units |
| inputs | mean radius of this week's samples |
| outputs | share of samples marked urgent |
| outcomes | missed malignant samples, when the truth is known |

An alarm needs a limit that luck rarely passes, often three standard errors.

!formula Limits for a weekly share | `u ± 3 × √(u × (1 − u) ÷ n)`. Here u is the usual share and n the number of cases in the week. The root is the standard error of a share, so a small week gets wide limits. For the mean of a measurement, use `mean ± 3 × sd ÷ √n`.

Which check notices a change first? In the next program, a new scanner makes all lengths 8% larger from week 5.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
table = load_breast_cancer()
X, y, names = table.data, 1 - table.target, list(table.feature_names)
A, _, a, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
F, G, f, g = train_test_split(A, a, test_size=0.5, stratify=a, random_state=1)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(F, f)
urgent = lambda T: (model.predict_proba(T)[:, 1] >= 0.05).mean()
n = 100                                                    # samples in a week
u, r, sd = urgent(G), G[:, 0].mean(), G[:, 0].std()     # usual share urgent, usual mean radius
lu, lr = 3 * np.sqrt(u * (1 - u) / n), 3 * sd / np.sqrt(n)
print(f"limits: share urgent {u - lu:.2f} to {u + lu:.2f},",
      f"mean radius {r - lr:.1f} to {r + lr:.1f}")
length = [j for j, c in enumerate(names) if "radius" in c or "perimeter" in c]
area = [j for j, c in enumerate(names) if "area" in c]
rng = np.random.default_rng(3)
for week in range(1, 9):
    W = G[rng.integers(0, len(G), n)].copy()
    if week >= 5:                                          # a new scanner: lengths 8% larger
        W[:, length] *= 1.08; W[:, area] *= 1.08 ** 2
    alarm = [t for t, bad in [("share", abs(urgent(W) - u) > lu),
                              ("radius", abs(W[:, 0].mean() - r) > lr)] if bad]
    print(f"week {week}: share urgent {urgent(W):.2f}, mean radius {W[:, 0].mean():.1f}",
          " alarm:", alarm or "none")
```

The share of urgent samples never leaves its wide limits. The input check finds the change at once, in week 5, but is silent in week 7. So watch the inputs too, over several weeks.

**Write the stop rule before the start**, with a number and a name: "If 5 or more of 100 malignant samples were missed, or if the scanner changes, the head of the laboratory switches the model off, and the simple rule decides again." The simple rule has the same limit; if it fails too, everything is read urgently, as before. With our miss rate of 1 in 64, luck alone gives 5 or more in only 2% of such checks. A limit of 3 would stop a good model in 21%.

!def Stop rule | A condition, fixed before the start, that says at which observed result a model is switched off, who does this, and which procedure replaces it.

?check | The share of urgent cases is normal, but the mean of the main input has jumped above its limit. What do you do first? | Ask if a machine or a unit has changed | Nothing, because the output is normal | Train the model again at once with the new values | Raise the threshold until the alarm stops | 0 | Find the cause first.

---
**Show the study on GitHub.** A visitor has two minutes, so make the first screen count.

| File | Its job |
|---|---|
| `README.md` | question, answer, one chart, limits |
| `PLAN.md` | the plan with its date |
| `DATA.md` | the data card with licence and credit |
| `study.py` | makes every number of the report |
| `MODEL_CARD.md` | intended use, results, limits |
| `requirements.txt` | the exact versions of the libraries |

Before you publish, start the program in a new, empty folder. Does it print the numbers of the README? Check that no personal data, password or key is inside: a deleted file stays in the history. And do not hide the result "the simple rule stays". It shows that you are honest.

**An honest list of limits** closes the study. Ours:

- The table is famous, and we knew that good models exist. We also wrote this lesson after the calculations. So our plan shows the form of a plan, not a dated proof.
- 171 test samples are few. For medical imaging, Varoquaux and Cheplygina (2022) ask for several hundred at least.
- We do not know who the patients were. The costs are invented, and the forest and boosting were small, so that they run in a browser.

?check | What should a visitor see first in the README of your study? | The list of all packages with their versions | The complete code of the best model, without any comments or explanations | A long introduction to the history of machine learning | The question, the answer with its uncertainty, and the most important limit of the study | 3 | A reader decides in a minute whether to go on.

!key Answer first, limits always, a way to stop | Give the decision, its uncertainty and its limits on one page. Ship a model card, watch inputs, outputs and outcomes, and agree on a stop rule before the start.

---
drill | deliver

=== mistakes | Mistakes to watch for
- **Starting with the model.** Without costs and a simple rule, no score can answer the question.
- **Comparing only with the most common class.** Every model wins against a weak opponent.
- **Training the top model of a stack on seen rows.** It then trusts the model with the best memory.
- **Opening the test rows a second time.** After a change, they are validation rows.
- **Reading single weights of related columns.** Read families.
- **Starting without a stop rule.** Then nobody feels responsible for switching the model off.

=== summary | Summary
| Step | Remember |
|---|---|
| question | case, action, moment, limit, comparison |
| costs | t = a ÷ m if every action costs a |
| plan | measure, margin, baseline, one final test; written first |
| data | plausibility checks, data card, related columns as families |
| models | nested folds, the simplest within the margin |
| stacking | the top model learns from out-of-fold predictions |
| final test | once, against the simple rule, with an interval |
| zero misses | up to 3 ÷ n is still possible |
| after the start | inputs, outputs, outcomes, stop rule |

**Interview questions.** *Tell me about a project in which the simple solution won.* In a study on 569 cell samples, a line needed 28 fewer urgent readings than a one-column rule on the test rows, but it missed one case more. The saving was not proved, so I recommended the simple rule and a larger trial. *How do you choose the threshold?* From the costs: a ÷ m if each action costs a. I check first that the probabilities are calibrated. *What is stacking, and what goes wrong most often?* A top model combines base models. It must be trained on out-of-fold predictions, or it trusts the model that remembers best. *Your test shows no missed case in 60. Is the model perfect?* No, up to about 5% misses still fit the data. *A weight has the wrong sign. Is the model broken?* Not necessarily: related columns share one effect. *What do you watch after the start?* Inputs and outputs every week, outcomes when they are known, and a stop rule with a name.

---
**Exam practice.** Write first, then open the model answer.

?write | An urgent check costs 30 euros for every case that gets it, and a missed case costs 600 euros. Give the threshold and say why the formula has this form. (short) | Act when the expected loss p × m is above the cost a of the action, so t = a ÷ m = 30 ÷ 600 = 0.05.

?write | Define out-of-fold prediction and explain why stacking needs it. (short) | An out-of-fold prediction for a training row comes from a model that was trained on the other folds only. The top model must learn how reliable each base model is for new rows. On rows that the base models were trained on, a forest looks almost perfect and gets too much weight.

?write | A test contains 50 serious cases, and none was missed. Give an approximate upper 95% limit for the miss rate and explain it. (short) | The rule of three gives 3 ÷ 50 = 6%. If the true miss rate were 6%, the chance of no miss in 50 cases would be 0.94 to the power 50, about 5%.

?write | Usually 40% of the samples are marked urgent. This week it is 52% of 100 samples. Is this an alarm at three standard errors? (short) | The standard error is √(0.4 × 0.6 ÷ 100) = 0.049. The limits are 0.40 ± 0.147, from 0.253 to 0.547. The value 0.52 lies inside, so it is no alarm.

?write | A clinic asks for "a model for missed appointments". Write a study plan. (long) | Decision: which patients get a phone call on the day before, if the staff can make 30 calls. Costs: the time for one call against the loss of an empty appointment, from the clinic's own numbers. Data: only facts known the day before, with a data card. Split: later appointments as the test set. Baselines: call nobody, call at random, and a rule such as "missed the last appointment". Measure: the number of missed appointments among the 30 calls. The margin is fixed before the results, and the simplest model within it wins. Final test: once, with an interval for the gain against the rule. Afterwards: recall by age group, a silent trial and a stop rule. A call must help the patient and may not become a punishment.

?write | A colleague reports: "Our stack of six models reaches 97% accuracy on the test set, the best of 12 versions that we tried." List what is missing or wrong, and say what you would do. (long) | The test set was used to choose among 12 versions, so 97% is too good, and new rows are needed. Accuracy ignores the costs and the share of the classes. There is no strong simple baseline and no interval. It is not said whether the top model learned from out-of-fold predictions. I would write a plan with costs, a margin and a simple rule, compare in nested cross-validation, take the simplest model within the margin, and test it once on new rows with a bootstrap interval for the saving.

---
**Sources and further reading.** The measurements are real; all costs, laboratories and weeks are our own inventions.

- William Wolberg, Olvi Mangasarian and W. Nick Street, *Breast Cancer Wisconsin (Diagnostic)*, data set, UCI Machine Learning Repository, licence CC BY 4.0: [archive.ics.uci.edu](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). Origin and licence.
- scikit-learn developers, *Toy datasets*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/datasets/toy_dataset.html). Both tables of this lesson.
- scikit-learn developers, *Ensembles*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/modules/ensemble.html). Stacking.
- Margaret Mitchell and others, *Model Cards for Model Reporting*, FAT* 2019: [arxiv.org](https://arxiv.org/abs/1810.03993). Free to read.
- Gary S. Collins and others, *TRIPOD+AI statement*, The BMJ 385, 2024: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/). The checklist. Free to read.

**A paper to read now.** Gaël Varoquaux and Veronika Cheplygina, *Machine learning for medical imaging: methodological failures and recommendations for the future*, npj Digital Medicine 5, article 48, 2022: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663). Free to read.

- **Why it matters:** it explains why many published models do not help in hospitals: data that does not match the patients, weak baselines, and small or worn-out test sets.
- **Three words to know first:** a *benchmark* is a public data set on which many teams compare models. *Leakage* is information in training that is not there in real use (lesson 4). A *leaderboard* is a public list of the best scores.
- **How to read it:** read the headings, then the parts about baselines and statistical significance.

=== exam | Capstone exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: your own study of the diabetes table
Now you carry out a study yourself, on another real table. `load_diabetes(scaled=False)` from scikit-learn holds 442 patients with diabetes: ten measurements at the start, and a number for the progress of the disease one year later. The page gives years for the age, but no units for the other columns, and it does not say which sex is coded 1.

**The situation.** A clinic can offer extra support to patients whose disease will probably progress fast. Does a model with all ten columns predict this better than a rule with one column? This is an exercise, not medical advice.

**Part 1: six tested functions.** The starter contains `split`, `make_folds`, and three finished learners: `one_column`, `line` and `neighbours`. Each one is called as `learn(X_train, y_train, X_new)` and returns one prediction for each new row. They handle missing cells and scaling. `X` is a 2-D array and `y` a 1-D array. The tools are for a **numeric** outcome and independent rows. Errors are absolute errors, `|prediction − y|`. Do not round, except in rule 6.

1. `audit(X, y)`: a dictionary with these keys, in this order. `"rows"`: the number of rows. `"missing"`: the number of cells of `X` that are not finite. `"repeated"`: the number of rows of `X` without a missing cell that are equal to an earlier row. `"constant"`: the list of column numbers with at most one different finite value; an empty column counts too. `"related"`: the list of pairs `[i, j]`, with i < j, sorted, whose correlation is above 0.9 or below −0.9. Use the rows in which both values are finite, and leave constant columns out. Raise a `ValueError` if `y` contains a value that is not finite.
2. `out_of_fold(learn, X, y, k, seed)`: an array with one prediction for each row, in the order of the rows. The folds are `make_folds(len(y), k, seed)`. Each row is predicted by a model that was trained on all other folds. Call `learn` once for each fold.
3. `choose(losses, margin)`: `losses` is a dictionary from name to loss, ordered from the simplest to the most complex model. Return the first name whose loss is at most the lowest finite loss plus `margin`. A loss that is not finite is never chosen. If no loss is finite, raise a `ValueError`.
4. `gain(simple_error, model_error, draws, seed)`: a tuple `(saved, low, high)` for the errors of two rules on the same test rows. `saved` is the mean of `simple_error − model_error`. `low` and `high` are the 2.5% and 97.5% quantiles of this mean in `draws` bootstrap samples of the rows. The two errors of one row stay together, and the seed decides the draws. Raise a `ValueError` if the lengths differ.
5. `by_group(error, group, smallest)`: a dictionary from each group, in sorted order, to a tuple `(number of rows, mean error)`. If a group has fewer than `smallest` rows, write `None` in place of the mean, but keep the group.
6. `conclude(name, saved, low, high, margin)`: one sentence. Use the first rule that is true:
   `"Do not use the {name}: ..."` if `high` is below 0;
   `"Use the {name}: ..."` if `low` is above 0 and `saved` is at least `margin`;
   otherwise `"Keep the simple rule: ..."`.
   In place of the three dots, write the numbers with 1 decimal, like this: `"Use the line: it lowers the mean error by 6.0 (95% interval 2.5 to 9.6)."` The part after the colon is the same in all three cases, also for negative numbers.

**Part 2: the open study.** This part is not tested. Write one page.

1. First write a plan: decision, simple rule, measure, margin, rule for the recommendation. **The margin is your own choice.** Give a reason: how many points of progress would change what the clinic does?
2. Split with `split(442, 0.3, seed)` and lock the test rows. Run `audit` on the working rows.
3. Compare the three learners with `out_of_fold`, and choose with `choose`.
4. Open the test rows once. Use `gain` and `conclude`, and `by_group` for example for three age groups.
5. **Speak the language of the clinic.** The clinic has a fixed number of places. Choose this number, for example one patient in five, and calculate: of the patients who really progress fastest, how many are among the ones that your model puts first? Do the same for the simple rule. This number says more than the mean error.
6. Test one stronger simple rule: a line with **two** columns, chosen on the working rows only.
7. Write the report, with the answer first, and a model card.

**Mark your own work.** One point for each line that is completely true.

| Point | Rubric |
|---|---|
| 1 | The decision names the case, the action, the moment and the limit. |
| 2 | The plan is older than the first result, and it could end with "keep the simple rule". |
| 3 | The margin has a reason from the use, not from the results. |
| 4 | The data card names the source and at least three things that are not documented. |
| 5 | The strong simple rule was judged on the same rows as the model. |
| 6 | The test rows were used once, and nothing was changed afterwards. |
| 7 | The main result has a number of rows, a comparison and an interval. |
| 8 | One group is reported with its size, and one that cannot be checked is named. |
| 9 | The report starts with the answer, in words that need no statistics. |
| 10 | Limits, a stop rule and a contact are written, and another person can run the program. |

With 8 points or more, put the study on GitHub.

`conclude` compares only two rules. If the columns say nothing, both are useless. So also calculate the error of the constant `y_train.mean()`: if the simple rule does not beat it, use neither.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | study
