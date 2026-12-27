=== why | The model that was almost perfect
A town's energy company must buy electricity one day ahead. The need depends on the temperature: homes use more when it is cold (heating) and when it is hot (cooling).

An analyst has 20 past days. She fits three curves and measures their typical miss (RMSE, lesson 2) on those days. Then the company uses them on 500 new days.

```python
import numpy as np
rng = np.random.default_rng(9)
def days(n):
    temp = rng.uniform(-5, 35, n)
    need = 40 + 1.5 * np.maximum(0, 16 - temp) + 2 * np.maximum(0, temp - 24)
    return (temp - 15) / 20, need + rng.normal(0, 4, n)      # temperature scaled to -1..1
def rmse(real, guess): return np.sqrt(np.mean((real - guess) ** 2))

x, y = days(20)
x_new, y_new = days(500)
for degree in [1, 4, 12]:
    curve = np.polyfit(x, y, degree)
    print(f"degree {degree:2}: miss on the 20 days {rmse(y, np.polyval(curve, x)):4.1f} MWh,"
          f"  on new days {rmse(y_new, np.polyval(curve, x_new)):4.1f} MWh")
```

The most flexible curve wins on its own 20 days: it misses by only 2.1 MWh (megawatt hours). On new days it is by far the worst, with a miss of 19.1 MWh. The curve of degree 4 is the one that the company can use.

All data in this lesson is invented, so we know the truth behind it. In real work too, **a small error on the data you trained on proves very little**.

!def Overfitting | The state of a model that has learned chance details of its training rows, which do not repeat. Its error is low on the training data and clearly higher on new data.

?check | The degree 12 curve had the smallest error on the 20 known days. Why was it the worst on new days? | The new days had a different kind of weather | Its calculation contained a mistake | It also learned the random ups and downs of those 20 days | A curve can never be used for electricity, because only straight lines work on data that was not seen before | 2 | A very flexible curve can bend towards single days. Those bends do not repeat.

=== gap | Too simple, too flexible
A repair shop notes the number of broken parts in a machine and the hours of work:

| parts | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| hours | 3 | 4 | 8 | 9 |

Three models want to predict the hours for new machines:

- **The mean**: always say 6 hours. It ignores the parts.
- **The line**: hours = 0.5 + 2.2 × parts.
- **The memoriser**: a curve that goes exactly through all four points.

```anim The model with no mistakes makes the largest mistakes
x = np.array([1, 2, 3, 4]); y = np.array([3, 4, 8, 9]); xn = np.array([0, 5]); yn = np.array([1, 11]); L = np.polyfit(x, y, 1); C = np.polyfit(x, y, 3); r = lambda a: np.round(a, 1) + 0.0
F("Four repairs: broken parts and hours of work. The models learn from these.", T("training data"), P("parts", x), P("hours", y))
F("The mean says 6 every time. Its misses are large.", T("hours - 6"), P("misses of the mean", r(y - 6.0), hl=np.ones(4, bool)))
F("The line misses by a little.", T("hours - (0.5 + 2.2 * parts)"), P("misses of the line", r(y - np.polyval(L, x)), hl=np.ones(4, bool)))
F("The memoriser has no misses at all. Is it the best model?", T("hours - curve(parts)"), P("misses of the memoriser", r(y - np.polyval(C, x)), mark=np.ones(4, bool)))
F("Two new machines arrive: a check with 0 broken parts and a repair with 5.", T("new data"), P("parts", xn), P("hours", yn))
F("The line is close. The memoriser says 11 hours for a check and 1 hour for five parts.", T("predictions"), P("line", r(np.polyval(L, xn)), mark=np.ones(2, bool)), P("memoriser", r(np.polyval(C, xn)), hl=np.ones(2, bool)))
```

The mean has the opposite problem: it is wrong everywhere, because it is too simple.

!def Underfitting | The state of a model that is too simple to follow the real pattern in the data. Its error is high on the training data and about equally high on new data.

?check | A model misses a lot on its own training rows, and by about the same amount on new rows. What is this called? | Underfitting | Overfitting | Data leakage | Good generalisation, because the two errors are almost the same and nothing was memorised | 0 | A small gap is not enough. When the error is high even on the training rows, the model has not learned the pattern.

---
How much can a model bend? That is its **capacity**. For a curve, the degree sets the capacity: degree 1 is a line, and each extra degree allows one more bend. Let the degree grow and watch two errors.

```python
import numpy as np
rng = np.random.default_rng(9)
def days(n):
    temp = rng.uniform(-5, 35, n)
    need = 40 + 1.5 * np.maximum(0, 16 - temp) + 2 * np.maximum(0, temp - 24)
    return (temp - 15) / 20, need + rng.normal(0, 4, n)
def rmse(real, guess): return np.sqrt(np.mean((real - guess) ** 2))
x, y = days(20)
x_new, y_new = days(500)
print("degree  training   new days")
for d in [0, 1, 2, 3, 4, 6, 8, 10, 12]:
    c = np.polyfit(x, y, d)
    print(f"{d:6} {rmse(y, np.polyval(c, x)):9.1f} {rmse(y_new, np.polyval(c, x_new)):10.1f}")
```

- The **training error** never rises when the degree grows. A curve of degree 6 can do everything that a curve of degree 4 can do.
- The **error on new days** falls from 10.5 to 4.5, stays near its lowest level for a while, and then climbs.

Degree 0 is the plain mean. It is the **baseline**: a model that cannot beat 10.5 MWh is useless here.

!def Capacity | The range of different patterns that a kind of model can fit. A model with more capacity can follow more complicated shapes, both real ones and accidental ones.

---
```figure Degree 1 is too stiff, degree 12 is too free, degree 4 follows the pattern
rng = np.random.default_rng(9)
def days(n):
    t = rng.uniform(-5, 35, n); return t, 40 + 1.5 * np.maximum(0, 16 - t) + 2 * np.maximum(0, t - 24) + rng.normal(0, 4, n)
t, y = days(20); g = np.linspace(t.min(), t.max(), 400); fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(t, y, s=30, color="#16171B", zorder=4, label="20 training days")
for d, c, w, n in [(1, "#8A92A6", 2, "degree 1: too stiff"), (12, "#B42318", 1.5, "degree 12: too free"), (4, "#2F5BD3", 2.6, "degree 4: about right")]:
    ax.plot(g, np.polyval(np.polyfit((t - 15) / 20, y, d), (g - 15) / 20), color=c, lw=w, label=n)
ax.set_ylim(22, 98); ax.set_xlabel("temperature (°C)", fontsize=11); ax.set_ylabel("electricity (MWh)", fontsize=11); ax.legend(fontsize=9.5, frameon=False, ncol=2, loc="upper center", columnspacing=1.2, handlelength=1.4)
```

You need **two numbers** to judge a fit, never one:

1. **The level**: is the training error low enough, compared with the baseline and with what the task needs?
2. **The gap**: how much higher is the error on new data?

| Training error | Error on new data | Diagnosis |
|---|---|---|
| high | about as high | underfitting |
| low | much higher | overfitting |
| low | only a little higher | a good fit |
| high | much higher still | both problems, or a poor choice of features |

!def Generalisation gap | The error on new data minus the error on the training data. A large gap is the main sign of overfitting.

?check | The baseline misses by 20 minutes. A model misses by 3 minutes on training trips and by 17 minutes on new trips. What is the diagnosis? | It underfits | The fit is good, because it beats the baseline | Nothing can be said, since the errors are in minutes and not in percent | It overfits | 3 | The training error is low and the gap is 14 minutes. The model learned details that do not repeat.

---
Every kind of model has settings that change its capacity:

| Model | More capacity | Less capacity |
|---|---|---|
| polynomial curve | higher degree | lower degree |
| linear model with many columns | more features | fewer features or a stronger penalty |
| k-nearest neighbours (lesson 7) | small k | large k |
| decision tree (lesson 10) | deeper tree | shallower tree |

The same happens with yes/no predictions, such as which patients will miss an appointment. A decision tree asks a chain of questions; its depth is the longest chain allowed.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(3)
n = 800
# columns: days waited, past misses, age and three useless ones
X = np.column_stack([rng.integers(0, 60, n), rng.integers(0, 5, n),
                     rng.integers(18, 90, n), rng.normal(size=(n, 3))])
score = -3.2 + 0.05 * X[:, 0] + 0.7 * X[:, 1]
missed = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
A, B, a, b = train_test_split(X, missed, test_size=0.4, random_state=0, stratify=missed)
print("baseline accuracy on new patients:", round(max(b.mean(), 1 - b.mean()), 2))
for depth in [1, 3, 6, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(A, a)
    print(f"depth {str(depth):4}: training {tree.score(A, a):.2f}  "
          f" new patients {tree.score(B, b):.2f}")
```

The full tree is right for every training patient and for only 61% of new ones, close to the baseline of 57%. A tree of depth 3 reaches 71% on new patients. Depth 1 is too simple: both scores are low.

!real Banking | A bank can test a credit model on loans from a later year than its training loans. If the score drops clearly, the model may have learned accidents of the old year, or customers may have changed.

For accuracy, higher is better, so overfitting shows as a training score far **above** the score on new data.

?check | A tree has accuracy 1.00 on its training patients. What does this tell you about new patients? | It will be right for all of them | Very little, until you test it on patients it has not seen | It will be wrong for all of them | The tree is certainly too small, since a larger tree would make a few mistakes on purpose | 1 | A deep tree can memorise any training set in which equal rows have equal labels. Only unseen patients show what it learned.

!key Two numbers, not one | Look at the training error and at the gap to unseen data. Compare both with the baseline.

---
drill | gap

=== bias | Bias, variance and noise
Why does a model miss on new data? Imagine that you collect the training data again and again, and fit the same kind of model each time. There are three separate reasons:

- **Bias**: the predictions are wrong *on average*. The model is too simple.
- **Variance**: the predictions *jump around* from one training set to the next. The model reacts too strongly to its rows.
- **Noise**: the outcome itself varies for reasons that are not in the data. No model can remove this part.

```anim Bias and variance of one prediction
a = np.array([14, 16, 15, 14, 16]); b = np.array([13, 27, 20, 25, 15]); t = 20
F("One house needs 20 units of heat. We fit two kinds of model on five different samples.", T("truth = 20"), P("simple model", a), P("flexible model", b))
F("Take the average prediction of each. The simple one is wrong on average.", T("p.mean()"), P("simple", a.mean(), hl=True), P("flexible", b.mean(), hl=True))
F("Bias is the average minus the truth. Square it.", T("(p.mean() - 20) ** 2"), P("simple", (a.mean() - t) ** 2, hl=True), P("flexible", (b.mean() - t) ** 2, mark=True))
F("Variance is the mean squared distance of the predictions from their own average.", T("p.var()"), P("simple", a.var(), mark=True), P("flexible", b.var(), hl=True))
F("Add them. This is the mean squared distance from the truth: 25.8 and 29.6.", T("bias ** 2 + variance"), P("simple", 25 + a.var()), P("flexible", b.var()))
F("Neither is good. The best model has a little of both.", T("goal: a small sum"), P("simple: bias²", 25.0, hl=True), P("flexible: variance", b.var(), hl=True))
```

!def Bias (of a model) | The average prediction over many training sets minus the true value. High bias means that the model is wrong in the same direction every time.

!def Variance (of a model) | The average squared distance between the predictions for one case, made by models trained on different samples, and the mean of those predictions.

?check | Five training sets give the predictions 48, 52, 50, 49 and 51. The true value is 70. What is the main problem? | High variance | A high level of noise | High bias | Nothing is wrong, because the five predictions agree well with each other | 2 | The predictions are close together, so variance is small. Their average of 50 is 20 below the truth.

---
The three parts add up exactly for squared error:

!formula Bias-variance decomposition | E[(y − f̂(x))²] = bias² + variance + σ². Here y is a new outcome, f̂(x) the prediction for the features x, E the average over many training sets and new outcomes, f the true pattern, bias = E[f̂(x)] − f(x), variance the variance of f̂(x), and σ² the variance of the noise.

With invented data we can check this. The next program collects 30 days of the energy data 300 times, fits a curve each time, and predicts at 81 temperatures.

```python
import numpy as np
rng = np.random.default_rng(0)
def truth(t): return 40 + 1.5 * np.maximum(0, 16 - t) + 2 * np.maximum(0, t - 24)
def z(t): return (t - 15) / 20
t, grid = np.linspace(-5, 35, 30), np.linspace(-5, 35, 81)
print("degree  bias²  variance  noise    sum   measured")
for d in [1, 2, 3, 6, 9]:
    preds = np.array([np.polyval(np.polyfit(z(t), truth(t) + rng.normal(0, 4, 30), d), z(grid))
                      for _ in range(300)])
    bias2 = ((preds.mean(axis=0) - truth(grid)) ** 2).mean()
    var = preds.var(axis=0).mean()
    new = truth(grid) + rng.normal(0, 4, preds.shape)          # fresh outcomes with noise
    measured = ((new - preds) ** 2).mean()
    print(f"{d:6} {bias2:6.1f} {var:9.1f} {16:6} {bias2 + var + 16:6.1f} {measured:10.1f}")
```

The last two columns agree. Degree 1 is almost all bias, and degree 9 is almost all variance. Degree 3 has the smallest sum here, 19.1.

The noise has standard deviation 4, so its variance is 4² = 16. That is the **noise floor**. Even a perfect model would have a mean squared error of 16, which is an RMSE of 4 MWh.

!def Noise floor | The error that remains even with the best possible model, because the outcome varies for reasons that the features do not contain. Also called the irreducible error.

?check | For one model, bias² is 9, variance is 4 and the noise variance is 25. What mean squared error do you expect on new data? | 38 | 13 | 25 | 6.2, because the square root is always taken before the three parts are added together | 0 | The three parts add up: 9 + 4 + 25 = 38. The RMSE would be the square root of 38, about 6.2.

---
```figure Bias falls, variance rises, and the best model sits between them
rng = np.random.default_rng(0); T = lambda t: 40 + 1.5 * np.maximum(0, 16 - t) + 2 * np.maximum(0, t - 24); z = lambda t: (t - 15) / 20
t, g = np.linspace(-5, 35, 30), np.linspace(-5, 35, 81); D = range(2, 13); b, v = [], []
for d in D:
    p = np.array([np.polyval(np.polyfit(z(t), T(t) + rng.normal(0, 4, 30), d), z(g)) for _ in range(300)]); b.append(((p.mean(0) - T(g)) ** 2).mean()); v.append(p.var(0).mean())
b, v = np.array(b), np.array(v); s = b + v; k = int(s.argmin()); fig, ax = plt.subplots(figsize=(6, 3.4)); ax.plot(D, s, color="#16171B", lw=2.4); ax.plot(D, b, color="#B42318", lw=2); ax.plot(D, v, color="#2F5BD3", lw=2)
ax.scatter([D[k]], [s[k]], color="#1F8A4F", s=60, zorder=4); ax.annotate(f"lowest sum: degree {D[k]}", (D[k], s[k]), (D[k] - .1, s[k] + 2.6), fontsize=10, color="#1F8A4F", arrowprops=dict(arrowstyle="-", color="#1F8A4F"))
ax.text(9.6, s[8] + .9, "bias² + variance", fontsize=10, ha="right"); ax.text(9.4, v[7] - 1.3, "variance", fontsize=10, color="#2F5BD3"); ax.text(9.4, .45, "bias²", fontsize=10, color="#B42318"); ax.set_ylim(0, 10); ax.set_xticks(range(2, 13)); ax.set_xlabel("degree of the curve", fontsize=11); ax.set_ylabel("squared error above noise", fontsize=11)
```

This is the **bias-variance trade-off**: a more flexible model usually has less bias and more variance. With more rows, you can afford a more flexible model.

The U shape is a common pattern, not a law. In some experiments, very large models got better again after they had grown past the point where they fit the training rows exactly. This is called **double descent**; the paper at the end of this lesson describes it.

| Action | Bias | Variance |
|---|---|---|
| more training rows of the same kind | about the same | falls |
| a more flexible model, better features | falls | usually rises |
| a stronger penalty, a simpler model | usually rises | falls |
| averaging many models (lesson 11) | about the same | falls |
| new columns that explain the noise | the noise floor falls | may rise a little |

?check | A model has high bias and low variance. Which step can help most? | Collect many more rows of the same kind | Use a stronger penalty | Average fifty copies of the model, each one trained on another random sample of the rows | Add useful features or allow more flexible shapes | 3 | More rows, penalties and averaging work on variance. High bias needs a model that can follow the pattern.

---
**How low can the error go?** In real work you do not know the truth, but you can often estimate the noise floor from **repeated cases**: rows with the same features and different outcomes.

```python
import pandas as pd
trips = pd.DataFrame({"route": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
                      "minutes": [20, 24, 22, 41, 35, 38, 30, 27, 33]})
inside = trips.groupby("route")["minutes"].var()          # variance within each route
print(inside.to_dict())
floor = inside.mean()
print("noise variance about", round(floor, 1))
print("RMSE cannot go much below", round(floor ** 0.5, 1), "minutes")
```

Nine trips give only a rough estimate. If a delivery model already misses by 3 minutes, more tuning will not bring it to 1 minute. A new column might, such as the traffic at departure.

!real Medical images | A hospital can let two doctors judge the same images. If they agree on only 90% of them, a model that reaches 99% against one doctor's labels should make you suspicious, not happy.

!key Name the cause before you choose the cure | Bias needs a model that can follow the pattern. Variance needs more rows, a penalty or averaging. Noise needs new information, because no model can remove it.

---
drill | bias

=== cv | Cross-validation: many tests instead of one
To compare models you need their error on rows they did not see. Lesson 4 used a separate validation set for this. But one split is partly luck.

```python
import numpy as np
rng = np.random.default_rng(4)
temp = rng.uniform(-5, 35, 60)
need = 40 + 1.5 * np.maximum(0, 16 - temp) + 2 * np.maximum(0, temp - 24)
need += rng.normal(0, 4, 60)
x = (temp - 15) / 20
scores = []
for s in range(8):
    order = np.random.default_rng(s).permutation(60)
    val, train = order[:12], order[12:]
    c = np.polyfit(x[train], need[train], 3)
    scores.append(np.sqrt(np.mean((need[val] - np.polyval(c, x[val])) ** 2)))
print("RMSE on eight random splits:", np.round(scores, 1))
```

Only the split changes, and the score runs from 2.9 to 5.0 MWh.

**k-fold cross-validation** uses the data better. Cut the rows into k equal **folds**. Train on all but one and test on that one, until each fold has been the test once.

```anim Three folds by hand
y = np.array([4, 6, 11, 5, 9, 13]); f = np.array([0, 1, 2, 0, 1, 2])
F("Six parcels and their delivery days. The model is the simplest one: predict the mean.", T("y"), P("days", y))
F("Give each parcel a fold number.", T("fold = [0, 1, 2, 0, 1, 2]"), P("days", y), P("fold", f))
for k in range(3):
    m = y[f != k].mean(); e = np.abs(y[f == k] - m)
    F(f"Fold {k} is hidden (blue). The other four parcels have mean {m:g}. Test on the hidden ones.", T(f"y[fold != {k}].mean()"), P("days", y, hl=f == k), O("→"), P("prediction", float(m)), P("misses", e, hl=np.ones(2, bool)))
F("Average the misses inside each fold, then over the folds.", T("(5.25 + 1.5 + 6) / 3"), P("mean miss per fold", np.array([np.abs(y[f == k] - y[f != k].mean()).mean() for k in range(3)])), O("→"), P("CV error", 4.25, mark=True))
```

!def Cross-validation | A way to estimate the error on new data. The rows are divided into k folds; each fold is the test once, while the model is trained on the others. The k scores are averaged.

?check | You run 5-fold cross-validation on 200 rows. How often is each row used for testing? | Five times | Four times | Once | It depends on chance, because the test rows are drawn again at random for every fold | 2 | Each row belongs to one fold, and each fold is the test once.

---
```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
rng = np.random.default_rng(4)
temp = rng.uniform(-5, 35, 60)
need = 40 + 1.5 * np.maximum(0, 16 - temp) + 2 * np.maximum(0, temp - 24)
need += rng.normal(0, 4, 60)
x = (temp - 15) / 20

fold = np.arange(60) % 5                       # rows are already in random order
mine = []
for k in range(5):
    test = fold == k
    c = np.polyfit(x[~test], need[~test], 3)
    mine.append(np.sqrt(np.mean((need[test] - np.polyval(c, x[test])) ** 2)))
print("by hand:", np.round(mine, 2), " mean", np.mean(mine).round(2))

model = make_pipeline(PolynomialFeatures(3), LinearRegression())
mix = np.argsort(fold, kind="stable")          # put the rows of each fold next to each other
sk = -cross_val_score(model, x[mix].reshape(-1, 1), need[mix], cv=KFold(5),
                      scoring="neg_root_mean_squared_error")
print("sklearn:", sk.round(2), " mean", sk.mean().round(2))
```

The two agree. Three details matter at work:

- **The minus sign.** In scikit-learn, higher is always better. So errors are negative, and you turn the sign back.
- **Shuffling.** `KFold(5)` cuts the rows in their stored order. If the table is sorted, use `KFold(5, shuffle=True, random_state=0)`.
- **The whole pipeline.** Everything that learns from data, such as scaling, must be inside the pipeline (lesson 5).

**Which k?** 5 or 10 is usual. A larger k gives each model more training rows, but it costs k fits. With k equal to the number of rows, each test is a single row. This is **leave-one-out**.

---
Random folds are right only when rows are independent and every fold looks like the whole.

**Rare classes: stratify.** In a bank's data, 12 of 200 loans were not repaid. Four random folds could get 2, 2, 3 and 5 of them. A **stratified** split gives each fold the same share: 3, 3, 3 and 3. In scikit-learn this is `StratifiedKFold`.

For a classifier, `cross_val_score(..., cv=5)` stratifies by itself, but it does not shuffle.

**Several rows from one person: group.** A sleep clinic has six nights from each of 40 patients. If a patient's nights are on both sides of the split, the model can recognise the *patient* instead of the illness. Here the labels are pure chance, so an honest accuracy is about 0.5. The model below copies the label of the most similar night.

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, KFold, GroupKFold
rng = np.random.default_rng(0)
patient = np.repeat(np.arange(40), 6)
ill = rng.permutation([0, 1] * 20)[patient]                   # a random label for each patient
body = rng.normal(size=(40, 5))                               # each body is a little different
X = body[patient] + rng.normal(0, 0.2, (240, 5))              # six similar nights
model = KNeighborsClassifier(1)
rand = cross_val_score(model, X, ill, cv=KFold(5, shuffle=True, random_state=0))
whole = cross_val_score(model, X, ill, cv=GroupKFold(5), groups=patient)
print("random folds:  ", rand.mean().round(2))
print("whole patients:", whole.mean().round(2))
```

With random folds the model looks almost perfect, although there is nothing to learn: it copied the label from another night of the same patient. With whole patients kept together, the score is what guessing gives. (With only 40 patients, another sample can land clearly above or below 0.5.)

!warn Choosing columns before the folds | If you pick the best 20 of 500 columns with all the rows and then cross-validate, the test folds have already helped to choose. The score is too good. Put the selection inside the pipeline.

!def Grouped cross-validation | Cross-validation in which all rows of one group, such as a patient, a shop or a machine, stay in the same fold. It shows how the model does on groups it has never met.

!real Factories | A factory that wants to use a fault detector on new machines can leave out one whole machine at a time.

For data in time order, train on the past and test on the future, as in lesson 4.

?check | You have 30 photos of each of 50 machines and want a model for **new** machines. How should you make the folds? | Random photos in each fold | One photo in each fold | Any way you like, because cross-validation always removes the effect of repeated photos | Whole machines in each fold | 3 | Photos of one machine look alike. If they are on both sides of the split, the model is tested on machines it already knows.

---
A cross-validation score is an estimate, so it needs an uncertainty.

!formula Standard error of a CV score | SE = s / √k, where s is the standard deviation of the k fold scores (with k − 1 in its formula) and k is the number of folds.

For the fold errors 4, 5, 6, 5, 5, s is 0.71 and the standard error is 0.71 / √5 = 0.32.

This is only a rough guide, because the folds share most of their training rows. **Repeated cross-validation** runs k-fold several times with new random folds and averages everything. It removes some of the luck, but it does not create new data.

Often several settings score almost the same. The **one-standard-error rule** then prefers the simplest one: take the lowest mean error, add its standard error, and choose the **simplest** setting whose mean is not above this limit.

```python
import numpy as np
rng = np.random.default_rng(4)
temp = rng.uniform(-5, 35, 60)
need = 40 + 1.5 * np.maximum(0, 16 - temp) + 2 * np.maximum(0, temp - 24)
need += rng.normal(0, 4, 60)
x, fold = (temp - 15) / 20, np.arange(60) % 10
table = {}
for d in range(1, 9):
    e = []
    for k in range(10):
        t = fold == k
        c = np.polyfit(x[~t], need[~t], d)
        e.append(np.sqrt(np.mean((need[t] - np.polyval(c, x[t])) ** 2)))
    table[d] = (np.mean(e), np.std(e, ddof=1) / 10 ** 0.5)
    print(f"degree {d}: {table[d][0]:5.2f} +/- {table[d][1]:.2f}")
best = min(table, key=lambda d: table[d][0])
limit = sum(table[best])
print("lowest:", best, " limit:", round(limit, 2),
      " choice:", min(d for d in table if table[d][0] <= limit))
```

Degree 5 has the lowest error, 3.83. Its standard error is 0.29, so the limit is 4.12. Degree 3 has 4.01, which is inside the limit, and degree 2 is not. The rule chooses degree 3.

!def One-standard-error rule | Choose the simplest model whose cross-validation error is within one standard error of the lowest error.

?check | Degree 5 has the lowest CV error, 4.4 with a standard error of 0.3. Degree 3 has 4.6 and degree 2 has 4.9. What does the one-standard-error rule choose? | Degree 5 | Degree 3 | Degree 2 | Degree 4, because it is in the middle between the best setting and the simplest one | 1 | The limit is 4.4 + 0.3 = 4.7. Degree 3 is below it and degree 2 is not.

---
```figure Many settings are equally good; the rule takes the simplest of them
rng = np.random.default_rng(4); t = rng.uniform(-5, 35, 60); y = 40 + 1.5 * np.maximum(0, 16 - t) + 2 * np.maximum(0, t - 24) + rng.normal(0, 4, 60); x = (t - 15) / 20; f = np.arange(60) % 10; D = np.arange(1, 9); m, s = [], []
for d in D:
    e = [np.sqrt(np.mean((y[f == k] - np.polyval(np.polyfit(x[f != k], y[f != k], d), x[f == k])) ** 2)) for k in range(10)]; m.append(np.mean(e)); s.append(np.std(e, ddof=1) / 10 ** .5)
m, s = np.array(m), np.array(s); b = m.argmin(); lim = m[b] + s[b]; c = np.flatnonzero(m <= lim)[0]; fig, ax = plt.subplots(figsize=(6, 3.3))
ax.axhline(lim, color="#8A92A6", ls="--", lw=1.2); ax.text(.75, lim + .14, "limit", fontsize=10, color="#5b6272"); ax.errorbar(D, m, s, color="#16171B", marker="o", ms=5, lw=1.4, capsize=3)
ax.scatter([D[b]], [m[b]], s=90, color="#2F5BD3", zorder=4, label=f"lowest error: degree {D[b]}"); ax.scatter([D[c]], [m[c]], s=90, color="#1F8A4F", zorder=4, label=f"chosen by the rule: degree {D[c]}"); ax.legend(fontsize=10, frameon=False); ax.set_xlabel("degree of the curve", fontsize=11); ax.set_ylabel("CV error (MWh)", fontsize=11)
```

**What happens after cross-validation?** The k models were only for measuring. Throw them away. Fit **one** final model with the chosen setting on **all** the training rows, and test it **once** on the untouched test set.

The lowest of many CV errors is a little too good, because you picked it partly for its luck. So you still need the test set (more in lesson 13).

**The cost.** Count the fits: 10 settings × 5 folds × 3 repeats is 150 fits, plus the final one. If one fit takes an hour, use a single validation set.

?check | After 5-fold cross-validation you have chosen a setting. Which model do you put into use? | The one of the five with the best fold score | The average of the five scores | A new one, fitted on all the training rows | The one from the last fold, because it was trained after all of the others had finished | 2 | The fold models only served to measure the setting.

!key Copy the real use, then count the uncertainty | Every row is tested by a model that did not see it. Keep groups whole and time in order. Report the mean with its standard error.

---
drill | cv

=== shrink | Regularisation: ridge, lasso and elastic net
You can make a model simpler without removing columns: make **large weights expensive**. This is **regularisation**. The model then looks for the smallest sum:

**training error + alpha × size of the weights**

The number **alpha** is the price. At 0 you get least squares. A larger alpha forces the weights towards zero: less variance, a little more bias.

- **Ridge** (also called L2) measures the size with the sum of the **squared** weights.
- **Lasso** (also called L1) uses the sum of the **absolute** weights.

One weight is enough to see the difference. In these five rows, x and y both have mean 0, so no intercept is needed.

```anim Two ways to shrink one weight
x = np.array([-2, -1, 0, 1, 2]); y = np.array([-5, -1, 0, 3, 3])
F("Five rows. Both columns have mean 0.", T("model: y = w * x"), P("x", x), P("y", y))
F("Two sums are all we need: Σxy = 20 and Σx² = 10.", T("(x * y).sum(), (x ** 2).sum()"), P("Σxy", 20, hl=True), P("Σx²", 10, hl=True))
F("Least squares divides them. No penalty: w = 2.", T("20 / 10"), P("w", 2.0, mark=True))
F("Ridge adds alpha to the bottom. With alpha 10 the weight is halved.", T("20 / (10 + 10)"), P("ridge w", 1.0, mark=True))
F("Even with a very large alpha, ridge gives a small weight, not zero.", T("20 / (10 + alpha)"), P("alpha 90", 0.2), P("alpha 990", 0.02))
F("Lasso works with means: Σxy / 5 = 4 and Σx² / 5 = 2. It takes alpha off the top.", T("(4 - alpha) / 2"), P("alpha 1", 1.5, mark=True), P("alpha 3", 0.5, mark=True))
F("At alpha 4 nothing is left. The weight is exactly zero and the column is out.", T("max(4 - alpha, 0) / 2"), P("alpha 4", 0.0, hl=True), P("alpha 9", 0.0, hl=True))
```

Check it: `Ridge(alpha=10)` gives 1.0 and `Lasso(alpha=1)` gives 1.5 on these rows. The two alphas are **not on the same scale**, as the formulas on the next pages show.

!def Regularisation | Adding a price for complexity to what a model minimises, so that it prefers small or few weights. It accepts a slightly larger training error to lower the error on new data.

?check | Ridge with one centred column: Σxy = 60, Σx² = 20 and alpha = 10. What is the weight? | 2 | 3 | 6 | 0, because the penalty is large enough to remove the column from the model | 0 | 60 / (20 + 10) = 2. Without the penalty it would be 60 / 20 = 3.

---
With several columns, ridge still has a short formula. First centre X and y. The intercept only sets the level, so it is not punished.

!formula Ridge | Minimise Σ(y − Xw)² + alpha × Σw². The solution is w = (XᵀX + alpha × I)⁻¹ Xᵀy, where X holds the centred features, y the centred outcomes, w the weights, alpha ≥ 0 the price of large weights, and I is the identity matrix (ones on the diagonal, zeros elsewhere).

A farm adviser predicts the yield of a field from 30 measurements of soil and weather. She has 45 fields. Only six measurements matter, but she does not know which.

```python
import numpy as np
from sklearn.linear_model import Ridge
rng = np.random.default_rng(4)
w_true = np.r_[4, -3, 3, 2, -2, 1.5, np.zeros(24)]
X = 0.5 * rng.normal(size=(300, 1)) + rng.normal(size=(300, 30))
y = 50 + X @ w_true + rng.normal(0, 5, 300)
A, a, B, b = X[:45], y[:45], X[45:], y[45:]                  # 45 fields to learn, 255 to test
mean, sd = A.mean(axis=0), A.std(axis=0)
Z, Z_new = (A - mean) / sd, (B - mean) / sd               # scale with the training fields only
def rmse(p, r): return np.sqrt(np.mean((p - r) ** 2))
def ridge(alpha):
    return np.linalg.solve(Z.T @ Z + alpha * np.eye(30), Z.T @ (a - a.mean()))
print("baseline (mean yield):", rmse(a.mean(), b).round(2))
for alpha in [0, 1, 10, 30, 1000]:
    w = ridge(alpha)
    train, new = rmse(a.mean() + Z @ w, a), rmse(a.mean() + Z_new @ w, b)
    print(f"alpha {alpha:4}: training {train:.2f}  new fields {new:.2f}"
          f"  sum of squared weights {w @ w:6.1f}")
print("same as scikit-learn:", np.allclose(ridge(10), Ridge(alpha=10).fit(Z, a).coef_))
```

With alpha 0 the training error of 2.11 is excellent, but on new fields the model is **worse than the baseline**: 9.26 against 8.43. It fitted the noise. A penalty of 30 more than doubles the training error and lowers the error on new fields to 5.97. With 1,000 the weights are almost zero.

!def Ridge regression | Linear regression with a penalty of alpha times the sum of the squared weights. It shrinks all weights towards zero, but normally keeps every column in the model.

---
!formula Lasso | Minimise Σ(y − Xw)² / (2n) + alpha × Σabs(w), where n is the number of rows, w the weights, abs(w) the size of a weight without its sign, and alpha ≥ 0 the price.

Lasso has no general short solution like ridge. But for one weight at a time the answer is easy, as you saw. So the program visits the weights in turn and repeats until nothing changes. This is **coordinate descent**.

```python
import numpy as np
from sklearn.linear_model import Lasso
rng = np.random.default_rng(4)
w_true = np.r_[4, -3, 3, 2, -2, 1.5, np.zeros(24)]
X = 0.5 * rng.normal(size=(300, 1)) + rng.normal(size=(300, 30))
y = 50 + X @ w_true + rng.normal(0, 5, 300)
A, a, B, b = X[:45], y[:45], X[45:], y[45:]
Z, Z_new = [(M - A.mean(axis=0)) / A.std(axis=0) for M in (A, B)]
t, w, alpha = a - a.mean(), np.zeros(30), 0.7
for _ in range(300):
    for j in range(30):
        rest = t - Z @ w + Z[:, j] * w[j]                # what the other columns leave open
        c = (Z[:, j] * rest).mean()
        w[j] = np.sign(c) * max(abs(c) - alpha, 0)           # scaled columns: mean of z² is 1
model = Lasso(alpha=0.7).fit(Z, a)
print("same as scikit-learn:", np.allclose(w, model.coef_, atol=1e-2))
print("columns kept:", int((w != 0).sum()), "of 30")
print("the six real ones:", w[:6].round(1))
print("RMSE on new fields:", np.sqrt(np.mean((model.predict(Z_new) - b) ** 2)).round(2))
```

Lasso keeps 8 of the 30 columns: the six real ones and two useless ones (Data Science lesson 10 says more about choosing features). Its error of 5.32 is lower than the best ridge result above, because here only a few columns matter.

```figure Ridge makes every weight smaller; lasso sets them to zero one by one
from sklearn.linear_model import Ridge, Lasso
rng = np.random.default_rng(4); wt = np.r_[4, -3, 3, 2, -2, 1.5, np.zeros(24)]; X = 0.5 * rng.normal(size=(300, 1)) + rng.normal(size=(300, 30)); y = 50 + X @ wt + rng.normal(0, 5, 300); A, a = X[:45], y[:45]; Z = (A - A.mean(0)) / A.std(0)
fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True)
for x, M, al, n in [(ax[0], Ridge, np.logspace(0, 4, 40), "Ridge"), (ax[1], Lasso, np.logspace(-1, .8, 40), "Lasso")]:
    W = np.array([M(alpha=q, max_iter=20000).fit(Z, a).coef_ for q in al])
    x.plot(al, W[:, 6:], color="#B9BDC7", lw=.9); x.plot(al, W[:, :6], color="#2F5BD3", lw=2); x.set_xscale("log"); x.axhline(0, color="#16171B", lw=.8); x.set_title(n, fontsize=11); x.set_xlabel("alpha (log scale)", fontsize=10.5)
ax[0].set_ylim(-5.4, 7); ax[0].set_ylabel("weight", fontsize=11); ax[1].plot([], [], color="#2F5BD3", lw=2, label="six real columns"); ax[1].plot([], [], color="#B9BDC7", lw=1.4, label="useless columns"); ax[1].legend(fontsize=9, frameon=False, loc="upper right")
```

!def Lasso regression | Linear regression with a penalty of alpha times the sum of the absolute weights. It shrinks the weights and sets some of them to exactly zero, so it also selects columns.

?check | A model may use at most a few of its 200 columns, because each lab test costs money. Which penalty fits best? | Ridge | No penalty | Ridge with a very large alpha, since it removes all the columns that are not needed | Lasso | 3 | Lasso sets weights to exactly zero, so those tests can be dropped. Ridge keeps small weights on every column.

---
**When columns repeat each other.** A machine has two temperature sensors that show nearly the same value. Lasso tends to keep one and drop the other. Ridge shares the weight between them. **Elastic net** mixes both penalties: `l1_ratio` 1 is lasso, and 0 is a pure ridge penalty.

```python
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet
rng = np.random.default_rng(5)
heat = rng.normal(size=80)
X = np.column_stack([heat + rng.normal(0, 0.01, 80), heat + rng.normal(0, 0.01, 80),
                     rng.normal(size=(80, 3))])
wear = 3 * heat + rng.normal(0, 1, 80)
Z = (X - X.mean(axis=0)) / X.std(axis=0)
print("               sensor1 sensor2  three useless columns")
for name, m in [("ridge", Ridge(alpha=10)), ("lasso", Lasso(alpha=0.3)),
                ("elastic net", ElasticNet(alpha=0.3, l1_ratio=0.5))]:
    print(f"{name:12}", "".join(f"{v:8.2f}" for v in m.fit(Z, wear).coef_ + 0.0))
```

Ridge gives both sensors 1.27. Lasso gives everything to the first and nothing to the second. Elastic net shares the weight and still removes two of the three useless columns.

| Situation | First choice |
|---|---|
| many columns, each with a small effect | ridge |
| few columns matter, or a short list is needed | lasso |
| groups of similar columns, and a short list | elastic net |
| more columns than rows | ridge, or elastic net |

Do not read the shrunken weights as effects of each column (Data Science lesson 11 explains effects).

!def Elastic net | Linear regression with a mix of the ridge and the lasso penalty. It can set weights to zero, and it tends to keep similar columns together.

?check | Two columns are almost copies of each other, and both carry the signal. What does lasso often do? | It gives both the same large weight | It keeps one and gives the other a weight near or at zero | It stops with an error message | It removes both, because repeated information is counted as noise by the penalty | 1 | One of the two is enough to lower the error, and a second weight would cost extra.

---
**Scale first, then choose alpha.** The penalty looks at the size of a weight, and the size depends on the unit. A distance in metres needs a weight 1,000 times smaller than in kilometres, so the penalty would hardly touch it. After standard scaling, one unit is one standard deviation in every column.

The training error cannot choose alpha: it would always say 0. Use cross-validation, with the scaler inside the pipeline.

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(4)
w_true = np.r_[4, -3, 3, 2, -2, 1.5, np.zeros(24)]
X = 0.5 * rng.normal(size=(300, 1)) + rng.normal(size=(300, 30))
y = 50 + X @ w_true + rng.normal(0, 5, 300)
A, a, B, b = X[:45], y[:45], X[45:], y[45:]
cv, table = KFold(5, shuffle=True, random_state=0), {}
def model(alpha): return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
for alpha in [0.1, 1, 3, 10, 30, 100, 300]:
    e = -cross_val_score(model(alpha), A, a, cv=cv, scoring="neg_root_mean_squared_error")
    table[alpha] = (e.mean(), e.std(ddof=1) / 5 ** 0.5)
    print(f"alpha {alpha:5}: CV error {table[alpha][0]:.2f} +/- {table[alpha][1]:.2f}")
lowest = min(table, key=lambda k: table[k][0])
careful = max(k for k in table if table[k][0] <= sum(table[lowest]))
for name, k in [("lowest CV error", lowest), ("one-standard-error rule", careful)]:
    miss = np.sqrt(np.mean((model(k).fit(A, a).predict(B) - b) ** 2))
    print(f"{name}: alpha {k}, RMSE on new fields {miss:.2f}")
```

With only 45 fields, cross-validation is itself uncertain. The lowest CV error belongs to alpha 3, but alpha 10 is within one standard error of it. For a penalty, **simpler means a larger alpha**, so the rule takes 10. Here this was also better on new fields, 6.22 against 7.28, but the rule does not always win.

!warn A number for alpha does not travel | In scikit-learn, ridge compares its penalty with a sum over the rows, so the same alpha acts more weakly on a larger table. Choose alpha again when the number of rows, the columns or the kind of penalty changes.

Practical rules:

- **Try alphas on a log scale**: 0.01, 0.1, 1, 10, 100. If the best is at the edge of your list, extend it.
- **Classification has the same idea.** `LogisticRegression` uses a ridge penalty by default, and its setting `C` works like 1 / alpha: a **small** C is a **strong** penalty (lesson 3).
- **Cost.** With more rows than columns, the time of ridge grows with rows × columns².

?check | Why should the columns be scaled before ridge or lasso? | To make the program faster | To remove missing values | So that the penalty does not depend on the units | Because the outcome must always lie between 0 and 1 in a model with a penalty | 2 | The same column in metres or kilometres has a very different weight, so it would pay a very different price.

!key Pay for large weights | A penalty trades a little more bias for less variance. Ridge shrinks every weight, and lasso also removes columns. Scale first, and choose alpha with cross-validation.

---
drill | shrink

=== curves | Learning curves, early stopping and a plan
More data can be expensive. A **learning curve** shows whether more data will help. Train the same model on more and more rows, and record both errors each time.

```python
import numpy as np
rng = np.random.default_rng(1)
def days(n):
    temp = rng.uniform(-5, 35, n)
    need = 40 + 1.5 * np.maximum(0, 16 - temp) + 2 * np.maximum(0, temp - 24)
    return (temp - 15) / 20, need + rng.normal(0, 4, n)
def rmse(real, guess): return np.sqrt(np.mean((real - guess) ** 2))
x_val, y_val = days(400)
print("            degree 1            degree 7")
print("rows   training  validation  training  validation")
for m in [15, 30, 60, 120, 240]:
    row = []
    for d in [1, 7]:
        e = []
        for _ in range(40):                           # average over 40 samples of m days
            x, y = days(m)
            c = np.polyfit(x, y, d)
            e.append((rmse(y, np.polyval(c, x)), rmse(y_val, np.polyval(c, x_val))))
        row += list(np.median(e, axis=0))
    print(f"{m:4} {row[0]:9.1f} {row[1]:11.1f} {row[2]:9.1f} {row[3]:11.1f}")
```

- **Degree 1 (bias):** training and validation error meet at about 9. From 60 days on, the validation error stays at 9.2. More rows would be wasted money.
- **Degree 7 (variance):** with 15 days the gap is large, 2.8 against 8.9. Each doubling of the rows helps less than the one before. With 240 days the validation error is 4.3, close to the noise floor of 4.

!def Learning curve | A chart of the training error and the validation error against the number of training rows. A gap that is still closing says that more rows will help; two flat lines that have met say that they will not.

?check | Training and validation error have met at a high level, and both have been flat for the last 5,000 rows. What should you do? | Try better features or a more flexible model | Buy another 50,000 rows | Use a stronger penalty | Wait, because the two errors will separate again as soon as the data is large enough | 0 | The model already has enough rows for what it can learn. The error is bias or noise, and more rows change neither.

---
```figure Two learning curves, two different decisions
rng = np.random.default_rng(1)
def days(n):
    t = rng.uniform(-5, 35, n); return (t - 15) / 20, 40 + 1.5 * np.maximum(0, 16 - t) + 2 * np.maximum(0, t - 24) + rng.normal(0, 4, n)
r = lambda a, b: np.sqrt(np.mean((a - b) ** 2)); xv, yv = days(400); M = [15, 20, 30, 45, 60, 90, 120, 180, 240]; fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True)
for a, d, n in zip(ax, [1, 7], ["Degree 1: more rows\ndo not help", "Degree 7: more rows\nclose the gap"]):
    q = []
    for m in M:
        e = []
        for _ in range(60): x, y = days(m); c = np.polyfit(x, y, d); e.append((r(y, np.polyval(c, x)), r(yv, np.polyval(c, xv))))
        q.append(np.median(e, axis=0))
    q = np.array(q); a.plot(M, q[:, 1], color="#2F5BD3", lw=2.2, label="validation"); a.plot(M, q[:, 0], color="#16171B", lw=2.2, label="training"); a.axhline(4, color="#8A92A6", ls=":", lw=1.4, label="noise floor"); a.set_title(n, fontsize=10.5); a.set_xlabel("training rows", fontsize=10.5); a.set_ylim(0, 13.5); a.set_xticks([0, 100, 200])
ax[0].set_ylabel("RMSE (MWh)", fontsize=11); ax[1].legend(fontsize=9.5, frameon=False, loc="upper right")
```

!real Farming | A farm adviser can draw this curve before paying for another season of field tests. If both lines are flat, a new kind of measurement may be worth more.

The function `learning_curve` in scikit-learn takes growing parts of your training data and cross-validates each one:

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(6)
X = rng.normal(size=(400, 40))                               # 40 facts about each house
price = 200 + X[:, :10] @ np.full(10, 6) + rng.normal(0, 15, 400)
model = make_pipeline(StandardScaler(), Ridge(alpha=1))
sizes, train, val = learning_curve(
    model, X, price, train_sizes=[60, 120, 200, 320], shuffle=True, random_state=0,
    cv=KFold(5, shuffle=True, random_state=0), scoring="neg_root_mean_squared_error")
for n, t, v in zip(sizes, -train.mean(axis=1), -val.mean(axis=1)):
    print(f"{n:4} houses: training {t:5.1f}   validation {v:5.1f}   gap {v - t:5.1f}")
```

The gap shrinks from 17.1 to 2.0, and the validation error falls from 25.4 to 15.5. The noise in this data has a standard deviation of 15, so even many more houses can improve the model only a little.

?check | With 1,000 rows the training error is 5 and the validation error is 12. With 2,000 rows they are 6 and 10. What does this suggest? | The model is too simple | The noise floor has been reached | The training data has become worse, because its error went up from 5 to 6 | More rows will probably help further | 3 | The gap fell from 7 to 4 and has not closed. A rising training error is normal: more rows are harder to fit.

---
Some models learn in many small rounds: gradient descent (lesson 2), boosting (lesson 12) and neural networks. Here the **number of rounds** also sets the capacity. After many rounds the model has had time to learn the noise.

**Early stopping** watches the error on a validation set and stops when it no longer improves. One bad round may be chance, so you wait. The number of rounds you wait is the **patience**.

```anim Early stopping with a patience of 3
v = np.array([9.0, 7.0, 6.0, 5.5, 5.8, 5.6, 5.9]); 
F("The validation error after each round of training. Round 0 is the start.", T("patience = 3"), P("round", np.arange(7)), P("error", v))
F("Rounds 1, 2 and 3 improve on the best value so far. Each time, save the model.", T("best = 5.5 at round 3"), P("error", v, mark=np.arange(7) == 3))
F("Round 4 is worse than 5.5. Wait: 1 round without improvement.", T("waited = 1"), P("error", v, hl=np.arange(7) == 4, mark=np.arange(7) == 3))
F("Round 5 is better than round 4, but not better than the best. Still no improvement.", T("waited = 2"), P("error", v, hl=np.arange(7) == 5, mark=np.arange(7) == 3))
F("Round 6: the third round without improvement. Stop.", T("waited = 3"), P("error", v, hl=np.arange(7) == 6, mark=np.arange(7) == 3))
F("Go back to the saved model of round 3. The last model is not the best one.", T("use round 3"), P("best round", 3, mark=True), P("error", 5.5, mark=True))
```

Try it on the farm data, starting from zero weights.

```python
import numpy as np
rng = np.random.default_rng(4)
w_true = np.r_[4, -3, 3, 2, -2, 1.5, np.zeros(24)]
X = 0.5 * rng.normal(size=(300, 1)) + rng.normal(size=(300, 30))
y = 50 + X @ w_true + rng.normal(0, 5, 300)
Z = (X - X[:45].mean(axis=0)) / X[:45].std(axis=0)
t = y - y[:45].mean()
fit, val, test = slice(0, 45), slice(45, 90), slice(90, 300)
def rmse(w, part): return np.sqrt(np.mean((t[part] - Z[part] @ w) ** 2))

w, best, best_w, best_round, stopped = np.zeros(30), np.inf, None, 0, None
for r in range(1, 5001):
    w = w - 0.02 * 2 * Z[fit].T @ (Z[fit] @ w - t[fit]) / 45
    if stopped: continue                                # keep going only to compare
    if rmse(w, val) < best: best, best_w, best_round = rmse(w, val), w, r
    elif r - best_round == 20: stopped = r              # a patience of 20 rounds
print("best round:", best_round, " stopped at round:", stopped)
for name, v in [("stopped early", best_w), ("5,000 rounds", w)]:
    print(f"{name:13} training {rmse(v, fit):.2f}  validation {rmse(v, val):.2f}"
          f"  test {rmse(v, test):.2f}")
```

The model of round 30 misses by 6.00 on the test fields. After 5,000 rounds the training error has fallen to 2.11, the same as least squares, and the test error has risen to 9.31.

For linear models, stopping early acts much like ridge: both keep the weights small. The validation rows made this decision, so report the error on a separate test set.

In scikit-learn, `SGDRegressor`, `MLPRegressor` and `HistGradientBoostingRegressor` have `early_stopping=True`, and `n_iter_no_change` is the patience. Check what your tool keeps: in the version used here, only `MLPRegressor` of these three goes back to its best round.

!warn Who chooses the validation rows? | These scikit-learn models take the validation rows from your training rows at random. That is wrong for data with groups or time order. Then make the split yourself.

!def Early stopping | Ending the training when the validation error has not improved for a set number of rounds, and keeping the model from the best round.

?check | Validation errors after rounds 0 to 5 are 8, 6, 5, 5.4, 5.2, 5.3, and the patience is 3. Which model do you keep? | The one from round 5 | The one from round 2 | The one from round 4 | The one from round 0, because it had not yet had the time to learn any noise | 1 | The lowest error is 5 at round 2. Three rounds later the training stops, and you go back to it.

---
When a model disappoints, collect four numbers: the error of the **baseline**, the **training** error, the **validation** error (from cross-validation) and the **noise floor**, or the error that the task can accept. Then stop at the first problem in this list:

| Check | Meaning | What to try, cheapest first |
|---|---|---|
| validation is not better than the baseline | the model is not useful yet | look for mistakes in the data and the split; better features |
| training is far above the floor | bias: underfitting | better features, a more flexible model, a weaker penalty |
| validation is far above training | variance: overfitting | a stronger penalty, fewer columns, early stopping, more rows |
| none of these | a good fit | stop tuning; new kinds of information |

"Far" is a decision for your project. Choose the limit before you look, for example 20%.

A hospital predicts how many beds it needs. The baseline misses by 14 beds and the noise floor is about 5. Three models have these training and validation errors: a line 10.8 and 11.2, a deep tree 0.4 and 12.9, a ridge model 5.6 and 6.3.

The line underfits: give it better features. The deep tree is far *below* the noise floor on its training days, so it learned their noise: limit its depth. The ridge model is a good fit.

Tell the managers: "The model misses by about 6 beds, against 14 with the simple rule. Most of what is left is daily chance, so plan with a reserve and do not pay for more tuning." How large the reserve must be is a decision for the hospital's staff.

?check | The baseline misses by 30, the training error is 24, the validation error is 25 and the noise floor is about 10. What comes first? | A stronger penalty | Early stopping | Better features or a more flexible model | Much more data of the same kind, because the gap between the two errors is too large | 2 | The gap is only 1, but training is 14 above the floor. The model underfits, and the other steps work against overfitting.

!key Measure first, then act | Baseline, training error, validation error and noise floor tell you which cure can work. Buy more rows only while the learning curve is still falling.

---
drill | curves

=== mistakes | Mistakes to watch for
- **Judging a model by its training error.** Always show the error on unseen data next to it.
- **Choosing a setting on the test set.** Use cross-validation; open the test set once.
- **Scaling or selecting columns before the folds are made.** Put every learning step into the pipeline.
- **Random folds for repeated patients or for time.** Keep groups whole and train on the past.
- **Using ridge or lasso without scaling.** The penalty then depends on the units.
- **Mixing up alpha and C.** A large alpha is a strong penalty; a large C is a weak one.
- **Asking for more data to cure underfitting.** Draw a learning curve first.
- **Keeping the last round of training.** Go back to the best round.

=== summary | Summary
| Idea | Remember |
|---|---|
| underfitting | high error on training and on new data |
| overfitting | low training error, higher error on new data |
| bias | wrong on average: too simple |
| variance | changes with the sample: too flexible |
| expected squared error | bias² + variance + noise floor |
| k-fold | every row is tested once by a model that did not see it |
| one-standard-error rule | simplest setting within one SE of the best |
| ridge | squared weights; all smaller; (XᵀX + alpha × I)⁻¹ Xᵀy |
| lasso | absolute weights; some exactly zero |
| elastic net | a mix, good for groups of similar columns |
| learning curve | an open gap: more rows; flat and high: a better model |
| early stopping | keep the round with the lowest validation error |

**Interview questions.** *How do you notice overfitting?* The training error is low and the error on unseen data is clearly higher. *What is the bias-variance trade-off?* More flexible models are usually less wrong on average but depend more on their sample; the best model has the smallest sum of both. *Your model overfits. What do you try?* A stronger penalty, fewer columns, a simpler model, early stopping or more rows, and I check each with cross-validation. *Why does lasso give zeros and ridge does not?* Near zero, the squared penalty costs almost nothing. The absolute penalty keeps the same price per unit all the way down. *Will more data help?* I look at the learning curve: yes if the gap is still closing, no if both errors are flat and close.

---
**Exam practice.** Write first, then open the model answer.

?write | Define overfitting and underfitting, and say how training and validation errors show each. (short) | Overfitting: the model has learned chance details of its training rows. The training error is low and the validation error is clearly higher. Underfitting: the model is too simple for the real pattern. Both errors are high and close together.

?write | One model has bias² 4, variance 9 and noise variance 16. Give its expected squared error and RMSE on new data, and the lowest RMSE that any model with these features could reach. (short) | The expected squared error is 4 + 9 + 16 = 29, so the RMSE is √29, about 5.4. A perfect model has only the noise: a squared error of 16 and an RMSE of 4.

?write | Why must columns be scaled before ridge or lasso, and where must the scaler be fitted? (short) | The penalty depends on the size of the weights, and that depends on the units. After scaling, one unit is one standard deviation in every column, so each pays a comparable price. The scaler must be fitted on the training rows only, inside each fold, or information from the test rows leaks into the model.

?write | One centred column has Σxy = 30 and Σx² = 10, from 5 rows. Give the weight for least squares, for ridge with alpha = 5, and for lasso with alpha = 2 (squared error divided by 2n). (short) | Least squares: 30 / 10 = 3. Ridge: 30 / (10 + 5) = 2. Lasso works with means: Σxy / n = 6 and Σx² / n = 2, so w = (6 − 2) / 2 = 2.

?write | Describe 5-fold cross-validation step by step, explain the one-standard-error rule, and name two cases in which random folds are wrong. (long) | 1. Mix the rows and cut them into five equal folds. 2. For each fold, fit the whole pipeline on the other four and measure the error on this one. 3. Average the five errors; the standard error is their standard deviation divided by √5. 4. Do this for each setting. The rule adds the standard error of the lowest mean to that mean, and chooses the simplest setting that is not above this limit. 5. Fit one final model with it on all the training rows, and test it once on the test set. Random folds are wrong when rows belong together, such as visits of one patient: keep each patient in one fold. They are also wrong for data in time order: train on the past and test on later data.

?write | A shop's sales model has a baseline error of 40, a training error of 6 and a validation error of 31. The noise floor is about 15. Diagnose it, propose three steps in a sensible order, and say how you would check them. (long) | The model is better than the baseline, but only by 9. The training error is below the noise floor, so the model has learned noise. The gap of 25 is large: high variance, or overfitting. Step 1: check that the split is right, for example by time, and that no column leaks. Step 2: lower the capacity: a stronger penalty, fewer columns, or early stopping, each chosen by cross-validation. Step 3: draw a learning curve. If the validation error is still falling with more rows, collect more data. Compare each step with the old model on the same folds. At the end, fit the final model on all the training rows and use the test set once.

---
**Sources and further reading.** The data and examples are our own.

- Ryan Tibshirani with Larry Wasserman, *Modeling Basics: Assessment, Selection, and Complexity*, notes for Statistical Machine Learning, Carnegie Mellon University, 2015: [stat.cmu.edu](https://www.stat.cmu.edu/~ryantibs/statml/review/modelbasics.pdf). Bias and variance, cross-validation, the one-standard-error rule and the ridge formula.
- scikit-learn developers, *Cross-validation*, user guide: [scikit-learn.org](https://scikit-learn.org/stable/modules/cross_validation.html). Kinds of folds, shuffling, and why 5 or 10 folds are usual.
- scikit-learn developers, *Linear Models*, user guide: [scikit-learn.org](https://scikit-learn.org/stable/modules/linear_model.html). Ridge, lasso, elastic net, coordinate descent and scaling.
- scikit-learn developers, *Validation curves*, user guide: [scikit-learn.org](https://scikit-learn.org/stable/modules/learning_curve.html). How to read learning curves.
- scikit-learn developers, *Stochastic Gradient Descent*, user guide: [scikit-learn.org](https://scikit-learn.org/stable/modules/sgd.html). Early stopping settings.
- *Dive into Deep Learning*, section "Generalization in Deep Learning": [d2l.ai](https://d2l.ai/chapter_multilayer-perceptrons/generalization-deep.html). Patience, going back to the best model, and the link between early stopping and the ridge penalty.

**A paper to read now.** Mikhail Belkin, Daniel Hsu, Siyuan Ma and Soumik Mandal, *Reconciling modern machine-learning practice and the classical bias–variance trade-off*, Proceedings of the National Academy of Sciences, 2019: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC6689936). This is the published article, free to read.

- **Why it matters:** you learned that error falls and then rises as models grow. The authors show cases in which it falls a second time, and argue that both views fit into one curve.
- **Three words to know first:** *interpolation* means fitting every training row exactly. *Risk* is the expected error; test risk is the error on new data. A *norm* is a measure of the size of a list of weights, such as the sum of squares in ridge.
- **How to read it:** start with Figure 1 and explain its two curves in your own words. Then look at Figure 2, and ask where the peak lies and what happens to the size of the weights after it. Leave the supplement for later. At the end, ask: most of the evidence is experiments on image data, so would I expect the same on my own tables?

=== exam | Overfitting and regularisation exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a model doctor
A company that rents out farm machines has many small prediction models. Nobody knows which of them can be trusted. Write a "model doctor": a set of functions that tests a ridge model fairly, chooses its penalty and names its problem. Use NumPy only. `X` is a 2-D array (rows × columns), `y` is a 1-D array, and all errors are RMSE, where lower is better. No column of `X` is constant.

1. `folds(n, k)`: a list of k lists of row numbers. Row i goes to fold i % k, and the numbers in each fold are in rising order.
2. `ridge(X, y, alpha)`: a tuple `(intercept, weights)`. Scale each column with its mean and its standard deviation (`ddof=0`), and subtract the mean of y. Solve (ZᵀZ + alpha × I) w = Zᵀ(y − ȳ) for the scaled weights. Then turn them back, so that `intercept + X @ weights` gives predictions for rows in the **original** units. Do not round.
3. `cv_table(X, y, alphas, k)`: a dictionary from each alpha to a tuple `(mean, se)`. For each fold from `folds`, fit `ridge` on the other rows only and take the RMSE on the fold. `mean` is the mean of the k fold errors, and `se` is their standard deviation with `ddof=1`, divided by √k. Round both to 3.
4. `choose(table)`: use the one-standard-error rule on such a table. The best alpha has the lowest mean; if several are equal, take the largest of them. The limit is its mean + its se. Return the **largest** alpha whose mean is not above the limit, because a larger penalty is a simpler model.
5. `stop_round(errors, patience)`: `errors` holds the validation error after rounds 0, 1, 2 and so on. A round improves only if its error is **lower** than the best so far (equal is not enough). Stop after `patience` rounds in a row without improvement; later errors must not be used. Return the number of the best round seen.
6. `diagnose(train, val, baseline, floor)`: one text, from the first rule that is true:
   `"no better than baseline"` if val ≥ baseline;
   `"underfitting and overfitting"` if both rules below are true;
   `"underfitting"` if train > 1.2 × floor;
   `"overfitting"` if val > 1.2 × train;
   otherwise `"good fit"`.

project | modeldoctor
