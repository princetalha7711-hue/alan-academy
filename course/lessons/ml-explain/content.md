=== why | One refused loan, three questions
A bank uses a model to predict the chance that a loan is paid late. It refuses a loan if the chance is above 20%. The data here is invented: monthly income in thousands of euros, debt as a percentage of the income, years in the present job, and the number of late payments in the last two years.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
def loans(n, seed):
    rng = np.random.default_rng(seed)
    income = rng.gamma(6, 0.5, n).round(1)
    debt = rng.integers(0, 61, n)
    years = rng.integers(0, 21, n)
    late = np.minimum(rng.geometric(0.6, n) - 1, 5)
    z = -2.6 - 0.35 * (income - 3) + 0.045 * (debt - 20) - 0.06 * years + 0.6 * late
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([income, debt, years, late]).astype(float), y
X, y = loans(3000, 1)
X_new, y_new = loans(3000, 2)
box = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_leaf_nodes=6,
                                     random_state=0).fit(X, y)
print(f"AUC on new loans: {roc_auc_score(y_new, box.predict_proba(X_new)[:, 1]):.3f}")
person = np.array([[2.1, 48, 1, 1]])
print(f"chance for one person: {box.predict_proba(person)[0, 1]:.2f}  -> refused")
```

The model ranks new loans well. Now three people ask "Why?", and each needs a different answer:

- **The developer:** does the model use sensible patterns, or did it learn a mistake in the data?
- **The bank's manager:** what drives the decisions in general?
- **The person:** why was *I* refused, and what can I change?

The model has 60 trees, so nobody can answer by reading it. This lesson gives you tools that work for any model, shows when they mislead, and when a simple model makes them unnecessary. It teaches methods; it is not financial, medical or legal advice.

!def Black box | A model whose calculation a person cannot follow from input to output, because it is too large or because it is secret. In this lesson we write f for it: f(x) is the prediction for the case x.

?check | The AUC on new loans is good. Why is this no answer to the refused person? | AUC is measured on training data | It describes all cases, not the reasons for one | A good AUC proves that this refusal was right | AUC only works for models that are simple enough to read | 1 | A score for the whole model says nothing about what decided a single case, or about what the person could change.

=== ask | Who is asking, and what do they need?
Start with the reader, not with the tool.

| Reader | Question | A useful answer |
|---|---|---|
| developer | is the model right for the right reasons? | effect curves, importance, tests of single cases |
| manager, auditor | what drives decisions, and is it fair? | a few main effects, results for groups, limits |
| person concerned | why me, and what now? | two or three reasons and a possible change |

!def Global and local explanation | A global explanation describes how a model behaves over many cases, for example a curve of the mean prediction against one feature. A local explanation describes one prediction, for example how much each feature moved it away from the average.

!real A bank | A bank can prepare three texts from the same model: a technical report for its model checkers, one page for the board, and a short letter with reasons for each refused customer.

?check | A nurse asks why the model gives *this* patient a long stay. What does she need? | The permutation importance of all columns | A partial dependence curve for age | A local explanation of this prediction | The training error of the model | 2 | She asks about one case.

---
**A linear model explains itself.** Its prediction is a sum, so each feature has its own part. Compare the case with the average case:

!formula Part of a feature in a linear model | `part_j = w_j × (x_j − mean_j)`. Here w_j is the weight of feature j, x_j its value for this case, and mean_j its mean in the training data. All parts together give the prediction minus the prediction for the average case.

Why subtract the mean? "Income 2.1" alone is neither good nor bad. It gets a meaning only by comparison with others. For logistic regression the sum is in log odds (lesson 3).

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
def loans(n, seed):
    rng = np.random.default_rng(seed)
    income = rng.gamma(6, 0.5, n).round(1)
    debt = rng.integers(0, 61, n)
    years = rng.integers(0, 21, n)
    late = np.minimum(rng.geometric(0.6, n) - 1, 5)
    z = -2.6 - 0.35 * (income - 3) + 0.045 * (debt - 20) - 0.06 * years + 0.6 * late
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([income, debt, years, late]).astype(float), y
X, y = loans(3000, 1)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
w = model[-1].coef_[0] / model[0].scale_              # weights for the raw columns
person = np.array([2.1, 48, 1, 1])
parts = w * (person - X.mean(axis=0))                 # the formula
names = ["income", "debt", "years in job", "late payments"]
for i in np.argsort(-abs(parts)):
    print(f"{names[i]:14} {person[i]:5.1f}   average {X[:, i].mean():5.1f}   part {parts[i]:+.2f}")
average = model.decision_function(X.mean(axis=0, keepdims=True))[0]
print(f"average case {average:.2f} + parts {parts.sum():.2f} = {average + parts.sum():.2f}")
print(f"chance: {model.predict_proba(person[None])[0, 1]:.2f}")
```

The parts give the reasons in order: first debt, then years in the job. All four push the chance up. Nothing was approximated: this *is* the calculation of the model.

?check | In a linear model, the weight of debt is 0.04 and the mean debt is 30. What is the part of debt for a person with a debt of 20? | −0.40 | 0.80, the weight times the value | 0.40 | −1.20 | 0 | 0.04 × (20 − 30) = −0.40. A debt below the average lowers this prediction.

---
**First question: do you need the black box?** Compare it with strong simple models on new rows. Here is the same bank, with a short rule and a line:

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
def loans(n, seed):
    rng = np.random.default_rng(seed)
    income = rng.gamma(6, 0.5, n).round(1)
    debt = rng.integers(0, 61, n)
    years = rng.integers(0, 21, n)
    late = np.minimum(rng.geometric(0.6, n) - 1, 5)
    z = -2.6 - 0.35 * (income - 3) + 0.045 * (debt - 20) - 0.06 * years + 0.6 * late
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([income, debt, years, late]).astype(float), y
X, y = loans(3000, 1)
X_new, y_new = loans(3000, 2)
def group(X): return (X[:, 1] > 30).astype(int) + (X[:, 3] > 0)       # a short rule: 0, 1 or 2 points
rate = np.array([y[group(X) == g].mean() for g in range(3)])
line = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
box = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_leaf_nodes=6,
                                     random_state=0).fit(X, y)
said = {"average": np.full(3000, y.mean()), "short rule": rate[group(X_new)],
        "logistic regression": line.predict_proba(X_new)[:, 1],
        "boosting": box.predict_proba(X_new)[:, 1]}
error = {k: (p - y_new) ** 2 for k, p in said.items()}
for k, e in error.items():
    print(f"{k:20} Brier score {e.mean():.4f}")
gain = error["logistic regression"] - error["boosting"]
print(f"gain of boosting over the line: {gain.mean():+.4f}, standard error "
      f"{gain.std(ddof=1) / np.sqrt(3000):.4f}")
```

The line is better than the black box here, and its explanation is exact. (Our invented data follows a line. Real data can go the other way.) Keep the simple model unless the black box wins by more than about two standard errors **and** the gain is worth the extra work.

!def Interpretable model | A model that is simple enough for a person to follow its whole calculation, such as a short rule, a linear model with few columns, or a small tree. Its explanation is the model itself.

The researcher Cynthia Rudin goes further: for decisions with high stakes, use an interpretable model *instead of* explaining a black box (see the sources).

?check | A forest has a Brier score of 0.1010 and a line 0.1025. The standard error of the difference is 0.0012. The decisions go to customers with reasons. What do you choose? | The forest, because a lower score always wins | The forest, together with a letter that says that its reasons are exact | Neither, because the scores differ | The line, since the gain can be luck and its reasons are exact | 3 | The gain is 0.0015, about 1.3 standard errors. This is too little to give up an exact explanation.

---
**The law can ask for reasons too.** In the European Union, the data protection law (GDPR) already gives rights when a decision is fully automated. The Court of Justice decided in 2023 that a credit score can be such a decision (case C-634/21, SCHUFA). In 2025 it decided that the person can ask how the data was used, in words that a person can follow; a formula alone is not enough (case C-203/22).

For high-risk AI there is more: Article 86 of the AI Act gives people a right to an explanation of the role of a high-risk AI system in certain decisions about them. The article names 2 August 2026 as its start. But Regulation (EU) 2026/1744, in force since 27 July 2026, moved the main duties for such systems to 2 December 2027. Ask a lawyer what this means for the right to an explanation.

The next topics answer: how does the prediction move with a feature, how is one prediction divided, and what would turn a decision? *Which* features the score depends on is the question of permutation importance (lesson 11). "Feature" and "column" mean the same here.

> **A sentence for a manager:** "We keep the simple model: on 3,000 new loans it is at least as accurate as the complex one, and we can give every customer the exact reasons."

!key Reader first | Ask who needs the explanation and for what. Global tools describe the model, local tools one prediction. Test a strong simple model first: if it is as good, it is its own explanation. (Between a line and boosting lie **additive models**: one free curve for each column. *Explainable boosting* is a well-known one.)

---
drill | ask

=== effect | How does the prediction move with a feature?
Lesson 11 introduced **partial dependence**: set one feature to the same value in all rows, predict, and take the mean. The mean can hide something. So look at each row before you average.

An energy company predicts the daily electricity use of homes. Some homes heat with electricity, others have air conditioning.

```anim From single homes to the average curve
C = np.array([[20, 14, 10], [22, 16, 12], [10, 14, 20], [8, 12, 18]]); cols = ["0 °C", "15 °C", "30 °C"]; r = ["home 1", "home 2", "home 3", "home 4"]
D = lambda a, rows: pd.DataFrame(a, columns=cols, index=rows)
F("Take home 1. Keep all its other columns, and set the temperature to 0, 15 and 30 degrees. Predict each time.", T("f(temperature = 0), f(15), f(30)"), P("prediction in kWh", D(C[:1], r[:1]), hl=np.ones((1, 3), bool)))
F("Do the same for the other homes. Each row is one single-case curve.", T("one curve for each home"), P("prediction in kWh", D(C, r)))
F("The mean of each column is the partial dependence: 15, 14, 15. It looks as if temperature hardly matters.", T("curves.mean(axis=0)"), P("average", D(C.mean(0)[None], ["mean"]), hl=np.ones((1, 3), bool)))
F("But homes 1 and 2 use 10 kWh less in warm weather, and homes 3 and 4 use 10 more.", T("curve[last] - curve[first]"), P("change from 0 to 30 °C", pd.DataFrame({"change": [-10, -10, 10, 10]}, index=r), mark=np.ones((4, 1), bool)))
```

!def Single-case curve (ICE) | The predictions of a model for one case when one feature takes several values and the other features keep their real values. ICE stands for individual conditional expectation. The mean of the ICE curves of all rows is the partial dependence curve.

?check | A partial dependence curve is flat. What does this prove? | The model does not use the feature | The feature is not important in the real world | Only that the mean prediction does not move | The other columns are related to this feature | 2 | Single cases can move in opposite directions and cancel. Draw the single-case curves before you call a feature useless.

---
```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence
rng = np.random.default_rng(3)
n = 400
temp = rng.uniform(-5, 35, n)                         # outside temperature
cooler = rng.integers(0, 2, n)                        # 1 = air conditioning, 0 = electric heating
people = rng.integers(1, 6, n)
gap = np.where(cooler == 1, np.maximum(temp - 15, 0), np.maximum(15 - temp, 0))
use = 8 + 2 * people + 0.6 * gap + rng.normal(0, 1, n)
X = np.column_stack([temp, cooler, people])
model = RandomForestRegressor(60, min_samples_leaf=5, random_state=0).fit(X, use)
ready = partial_dependence(model, X, [0], kind="both", percentiles=(0, 1), grid_resolution=5)
grid = ready["grid_values"][0]
curves = []
for v in grid:
    Z = X.copy()
    Z[:, 0] = v                                       # every home gets this temperature
    curves.append(model.predict(Z))
curves = np.array(curves).T                           # one row for each home
print("temperature        ", grid.round(0))
print("average, by hand   ", curves.mean(axis=0).round(1))
print("scikit-learn       ", ready["average"][0].round(1))
print("homes with cooling ", curves[cooler == 1].mean(axis=0).round(1))
print("homes with heating ", curves[cooler == 0].mean(axis=0).round(1))
```

`partial_dependence` with `kind="both"` returns the mean (`"average"`) and the single curves (`"individual"`). In a chart, start all curves at 0, so that you compare changes and not levels:

```figure The average curve hides two kinds of homes
from sklearn.ensemble import RandomForestRegressor
rng = np.random.default_rng(3); n = 400; temp = rng.uniform(-5, 35, n); cooler = rng.integers(0, 2, n); people = rng.integers(1, 6, n)
use = 8 + 2 * people + .6 * np.where(cooler == 1, np.maximum(temp - 15, 0), np.maximum(15 - temp, 0)) + rng.normal(0, 1, n)
X = np.column_stack([temp, cooler, people]); m = RandomForestRegressor(60, min_samples_leaf=5, random_state=0).fit(X, use); g = np.linspace(-5, 35, 17); C = []
for v in g: Z = X.copy(); Z[:, 0] = v; C.append(m.predict(Z))
C = np.array(C).T; C = C - C[:, :1]; fig, ax = plt.subplots(figsize=(5.8, 3.6))
for i in range(60): ax.plot(g, C[i], color="#2F5BD3" if cooler[i] else "#B42318", lw=.8, alpha=.35)
ax.plot(g, C.mean(0), color="#16171B", lw=3); ax.text(34.5, 9.3, "homes with cooling", color="#2F5BD3", fontsize=10, ha="right"); ax.text(34.5, -12.9, "homes with electric heating", color="#B42318", fontsize=10, ha="right"); ax.text(10, -2.2, "average", fontsize=10, color="#16171B", ha="left")
ax.set_ylim(-14, 11); ax.set_xlabel("outside temperature in °C", fontsize=10); ax.set_ylabel("change in predicted kWh", fontsize=10); ax.set_title("Each thin line is one home, starting at 0", fontsize=11, loc="left"); fig.tight_layout()
```

When the curves of different cases do not run parallel, the effect of the feature depends on another feature. This is an **interaction** (lesson 12). Then show one curve for each group.

---
**Related columns: the trap.** Partial dependence sets a column to a value for *all* rows. If two columns belong together, it creates cases that cannot exist: a flat of 30 m² with seven rooms.

The model was never trained on such rows. It still gives a number, and that number goes into the mean. In the next program we know the truth, because we made the data: each room adds 40 euros to the rent.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
def flats(n, seed):
    rng = np.random.default_rng(seed)
    size = rng.uniform(25, 150, n)
    rooms = np.clip(np.round(size / 25 + rng.normal(0, 0.5, n)), 1, 7)
    rent = 200 + 8 * size + 40 * rooms + rng.normal(0, 40, n)
    return np.column_stack([size, rooms]), rent
X, rent = flats(600, 0)
model = make_pipeline(StandardScaler(), PolynomialFeatures(3), LinearRegression()).fit(X, rent)
X_new, rent_new = flats(600, 1)
print(f"RMSE on new flats: {np.sqrt(((model.predict(X_new) - rent_new) ** 2).mean()):.0f} euros")
print("rooms   mean prediction   flats with under 12 m² per room")
for v in range(1, 8):
    Z = X.copy()
    Z[:, 1] = v
    print(f"{v}       {model.predict(Z).mean():8.0f}          {(Z[:, 0] / v < 12).mean():.0%}")
```

The model is almost perfect on real flats: the noise alone is 40 euros. But the partial dependence says that more rooms make a flat *cheaper*. This is false. The model's curve is wild where it has no data, and the impossible flats pull the mean down.

!warn Impossible rows | Before you believe a partial dependence curve, check how strongly the feature is related to the others, and how many changed rows could exist in real life.

?check | Why can a partial dependence curve be wrong although the model predicts new flats very well? | It uses the training score of the model | The curve also asks about flats that cannot exist | Its mean is taken over too few grid values to show the real shape | A curve needs a linear model | 1 | Good results on real rows say nothing about a flat of 30 m² with seven rooms.

---
**Accumulated local effects** (ALE) avoid most impossible rows. Move each case only a little, inside its own small interval, and look at the *change* of the prediction. Then add up the mean changes.

```anim Accumulated effects of size, by hand
H = pd.DataFrame({"size": [30, 50, 70, 90], "rooms": [1, 3, 3, 5]}, index=["A", "B", "C", "D"])
F("Four flats and a small model: f = size × rooms. We want the effect of size.", T("f = size * rooms"), P("flats", H))
F("Cut the range of size into two intervals: 20 to 60 and 60 to 100. A and B are in the first, C and D in the second.", T("edges 20, 60, 100"), P("interval 1", H.iloc[:2]), P("interval 2", H.iloc[2:]))
F("Move A and B to both edges of their interval. The rooms stay. A changes by 60 − 20 = 40, B by 180 − 60 = 120.", T("f(60, rooms) - f(20, rooms)"), P("changes", np.array([40, 120])), O("mean"), P("step 1", 80, hl=True))
F("The same for C and D: 300 − 180 = 120 and 500 − 300 = 200.", T("f(100, rooms) - f(60, rooms)"), P("changes", np.array([120, 200])), O("mean"), P("step 2", 160, hl=True))
F("Add the steps from left to right. This is the accumulated effect at the three edges.", T("0, 80, 80 + 160"), P("ALE", pd.DataFrame({"size": [20, 60, 100], "effect": [0, 80, 240]}), mark=[(0, 1), (1, 1), (2, 1)]))
```

!formula Accumulated local effect | `ALE at edge c_k = step_1 + ... + step_k`, where `step_k = mean of f(row with c_k) − f(row with c_(k−1))`. The mean runs over the rows whose feature lies in interval k, between the edges c_(k−1) and c_k. The curve starts at 0. Many programs then shift it so that its mean over the rows is 0; the shape stays the same.

Why differences, and not the mean prediction in each interval? Large flats also have more rooms. The mean prediction would mix both effects. In a difference, the rooms are the same on both sides, so their own effect cancels.

?check | In one interval, three rows change by 6, 2 and 4 when they move from the lower to the upper edge. The curve is at 10 at the lower edge. What is it at the upper edge? | 4 | 14 | 22 | 12 | 1 | The mean change is 4. Add it to the value at the lower edge: 10 + 4 = 14.

---
Now the rents again. Each interval goes from one number of rooms to the next:

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
def flats(n, seed):
    rng = np.random.default_rng(seed)
    size = rng.uniform(25, 150, n)
    rooms = np.clip(np.round(size / 25 + rng.normal(0, 0.5, n)), 1, 7)
    rent = 200 + 8 * size + 40 * rooms + rng.normal(0, 40, n)
    return np.column_stack([size, rooms]), rent
X, rent = flats(600, 0)
model = make_pipeline(StandardScaler(), PolynomialFeatures(3), LinearRegression()).fit(X, rent)
def moved(rows, v):
    rows = rows.copy()
    rows[:, 1] = v
    return model.predict(rows)
pd_curve = np.array([moved(X, v).mean() for v in range(1, 8)])
ale = [0.0]
for k in range(1, 7):
    near = X[(X[:, 1] == k) | (X[:, 1] == k + 1)]     # flats with k or k + 1 rooms
    ale.append(ale[-1] + (moved(near, k + 1) - moved(near, k)).mean())
print("rooms                     ", "  ".join(f"{v:4}" for v in range(1, 8)))
print("truth                     ", "  ".join(f"{40 * v:4}" for v in range(7)))
print("partial dependence, from 0", "  ".join(f"{v:4.0f}" for v in pd_curve - pd_curve[0]))
print("accumulated effects       ", "  ".join(f"{v:4.0f}" for v in ale))
```

```figure The mean over impossible flats points the wrong way
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
rng = np.random.default_rng(0); n = 600; size = rng.uniform(25, 150, n); rooms = np.clip(np.round(size / 25 + rng.normal(0, .5, n)), 1, 7); rent = 200 + 8 * size + 40 * rooms + rng.normal(0, 40, n); X = np.column_stack([size, rooms])
m = make_pipeline(StandardScaler(), PolynomialFeatures(3), LinearRegression()).fit(X, rent)
def mv(r, v): r = r.copy(); r[:, 1] = v; return m.predict(r)
p = np.array([mv(X, v).mean() for v in range(1, 8)]); a = [0]
for k in range(1, 7): r = X[(rooms == k) | (rooms == k + 1)]; a.append(a[-1] + (mv(r, k + 1) - mv(r, k)).mean())
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3)); ax[0].scatter(size, rooms, s=8, color="#2F5BD3", alpha=.5); ax[0].scatter(size[::4], np.full(150, 7), s=9, color="#B42318", marker="x", lw=.8)
ax[0].text(27, 6.35, "rows made for “7 rooms”", color="#B42318", fontsize=9); ax[0].text(88, 1.6, "real flats", color="#2F5BD3", fontsize=9.5); ax[0].set_xlabel("size in m²", fontsize=10); ax[0].set_ylabel("rooms", fontsize=10); ax[0].set_title("Rows that the curve asks for", fontsize=10.5, loc="left")
g = np.arange(1, 8); ax[1].plot(g, 40 * (g - 1), color="#8A92A6", lw=2, ls="--"); ax[1].plot(g, a, color="#1F8A4F", lw=2.6); ax[1].plot(g, p - p[0], color="#B42318", lw=2.6); ax[1].axhline(0, color="#B9BDC7", lw=.8)
ax[1].text(4.9, 222, "truth", fontsize=9.5, color="#5F6779", ha="right"); ax[1].text(4.6, 40, "accumulated", fontsize=9.5, color="#1F8A4F"); ax[1].text(1.1, -190, "partial\ndependence", fontsize=9.5, color="#B42318"); ax[1].set_xlabel("rooms", fontsize=10); ax[1].set_ylabel("change in rent, euros", fontsize=10); ax[1].set_title("Two curves for one model", fontsize=10.5, loc="left"); fig.tight_layout()
```

The accumulated effects rise by about 29 euros for each room. The truth is 40, so the model gives a part of the rooms' effect to the size. But the direction is right. Partial dependence is unstable here: with other random data it can also rise far too steeply.

| | Partial dependence | Accumulated effects |
|---|---|---|
| related columns | can fail badly | much safer |
| predictions needed (n rows, g grid values) | n × g | 2 × n |
| weak point | impossible rows | needs a choice of intervals; no curves for single cases |

If the columns are not related, use partial dependence: it is easier to explain. If they are related, draw both. If the two curves differ, trust the accumulated effects.

?check | You have 10,000 rows and want a curve with 20 grid values. How many predictions does partial dependence need, and how many do accumulated effects need? | 20 and 40 | 10,000 and 10,000 | 200,000 and 20,000 | 200,000 and 400,000 | 2 | Partial dependence predicts all rows for each grid value. Accumulated effects move each row to its two edges only.

!key Look below the average | Draw single-case curves beside the partial dependence curve. If columns are related, count the impossible rows and use accumulated local effects.

---
drill | effect

=== shapley | Dividing one prediction fairly
A hospital plans its beds. An average patient stays 4 days. For one patient the model predicts 14. The patient is 80 years old, has an infection and lives alone. How many of the extra 10 days belong to each fact?

Suppose that we know the prediction for every group of known facts:

| Known facts | Predicted days |
|---|---|
| nothing | 4 |
| age | 6 |
| infection | 8 |
| alone | 4 |
| age, infection | 12 |
| age, alone | 8 |
| infection, alone | 8 |
| all three | 14 |

Living alone adds nothing at first (4 to 4), but it adds 2 days for an old patient (6 to 8). So a fact has no fixed value: it depends on what is already known. The fair idea: let the facts arrive in **every possible order**, and take the mean of what each one adds.

```anim Six orders, three fair shares
R = ["age, infection, alone", "age, alone, infection", "infection, age, alone", "infection, alone, age", "alone, age, infection", "alone, infection, age"]; M = np.array([[2, 6, 2], [2, 6, 2], [4, 4, 2], [6, 4, 0], [4, 6, 0], [6, 4, 0]])
D = lambda a, r: pd.DataFrame(a, columns=["age", "infection", "alone"], index=r)
F("First order. Age comes first: 4 to 6 adds 2. Then infection: 6 to 12 adds 6. Then alone: 12 to 14 adds 2.", T("4 → 6 → 12 → 14"), P("added days", D(M[:1], R[:1]), hl=np.ones((1, 3), bool)))
F("Another order. Infection first: 4 to 8 adds 4. Then alone: adds 0. Then age: 8 to 14 adds 6.", T("4 → 8 → 8 → 14"), P("added days", D(M[[0, 3]], [R[0], R[3]]), hl=[(1, 0), (1, 1), (1, 2)]))
F("All six orders. Each row adds up to 10, the full distance from 4 to 14.", T("3 × 2 × 1 = 6 orders"), P("added days", D(M, R)))
F("The mean of each column is the fair share: 24 ÷ 6 = 4, 30 ÷ 6 = 5 and 6 ÷ 6 = 1.", T("M.mean(axis=0)"), P("fair shares", D(M.mean(0)[None], ["mean"]), mark=np.ones((1, 3), bool)))
F("Together they explain the prediction exactly: 4 + 4 + 5 + 1 = 14.", T("base + shares = prediction"), P("base", 4), O("+"), P("age, infection, alone", np.array([4, 5, 1]), mark=np.ones(3, bool)), O("="), P("f(x)", 14))
```

!def Shapley value | The fair share of one feature in a prediction: the mean change of the value when the feature joins the features that are already known, over all orders in which the features can arrive. The idea comes from game theory, where it divides a gain among players.

?check | In three orders out of six a feature adds 3 days, and in the other three it adds 9. What is its fair share? | 6 | 12, the sum of both numbers | 9 | 3 | 0 | The mean over all six orders is (3 × 3 + 3 × 9) ÷ 6 = 6.

---
With d features there are d! orders (d × (d − 1) × ... × 1). Many of them repeat the same step: it only matters *which* features came before, not their order. So we can count groups instead.

!formula Shapley value | `share_j = Σ weight(S) × (v(S with j) − v(S))` and `weight(S) = s! × (d − s − 1)! ÷ d!`. The sum runs over all groups S of features without j. s is the number of features in S, d the number of all features, and v(S) the value when only the features in S are known.

Why this weight? The s features before j can arrive in s! orders, and the d − s − 1 features after it in (d − s − 1)! orders. Divide by all d! orders. So the weight is the part of the orders in which exactly the group S comes before j.

```python
from itertools import combinations, permutations
from math import factorial
facts = ["age", "infection", "alone"]
v = {(): 4, ("age",): 6, ("infection",): 8, ("alone",): 4, ("age", "infection"): 12,
     ("age", "alone"): 8, ("infection", "alone"): 8, ("age", "infection", "alone"): 14}
def value(known): return v[tuple(f for f in facts if f in known)]
for j in facts:
    adds = []                                          # way 1: all orders
    for order in permutations(facts):
        before = order[:order.index(j)]
        adds.append(value(before + (j,)) - value(before))
    total = 0                                          # way 2: groups with weights
    others = [f for f in facts if f != j]
    for s in range(3):
        weight = factorial(s) * factorial(3 - s - 1) / factorial(3)
        for S in combinations(others, s):
            total += weight * (value(S + (j,)) - value(S))
    print(f"{j:10} orders {sum(adds) / 6:.2f}   groups {total:.2f}")
```

---
**Why is this division called fair?** It is the only one that keeps four rules at the same time:

| Rule | In plain words |
|---|---|
| efficiency | the shares add up to the prediction minus the base |
| symmetry | two features that always add the same get the same share |
| dummy | a feature that never changes the value gets 0 |
| additivity | the shares for a sum of two models are the sums of the shares |

Additivity is useful for a forest: explain each tree, then take the mean of the shares. It also shows what happens to an interaction. If two features add 2 days only *together*, each gets half: 1 day.

**From a game to a model.** What is v(S) for a real model, which needs a value in every column? The usual answer: keep the case's values for the features in S, and take the values of the other columns from a set of real rows, the **background**. Then v(S) is the mean prediction.

!def Base value | The mean prediction over the background rows, v(nothing). Another background gives another base value and other shares.

?check | A model gives 0.42 for a case, and the base value is 0.15. Three of the four shares are 0.10, 0.20 and −0.05. What is the fourth? | 0.17 | 0.27 | 0.02 | −0.15 | 2 | All shares add up to 0.42 − 0.15 = 0.27. The three known shares give 0.25, so 0.02 is left.

---
Here is the calculation for a model function with an interaction. `shares` works for any model with few columns:

```python
import numpy as np
from itertools import combinations
from math import factorial
def shares(f, background, x):
    d = len(x)
    v = {}
    for s in range(d + 1):
        for S in combinations(range(d), s):
            Z = background.copy()
            Z[:, list(S)] = x[list(S)]                # known: the case; unknown: real rows
            v[S] = f(Z).mean()
    out = np.zeros(d)
    for j in range(d):
        for S in v:
            if j not in S:
                weight = factorial(len(S)) * factorial(d - len(S) - 1) / factorial(d)
                out[j] += weight * (v[tuple(sorted(S + (j,)))] - v[S])
    return v[()], out
def stay(X):                                          # a model for days in hospital
    age, infection, alone = X.T
    return 2 + 0.04 * age + infection * (1 + 0.05 * age) + 2 * alone * (age > 75)
rng = np.random.default_rng(22)
n = 300
patients = np.column_stack([rng.integers(20, 95, n), rng.random(n) < 0.2, rng.random(n) < 0.3])
patients = patients.astype(float)
x = np.array([80.0, 1, 1])
print(f"prediction {stay(x[None])[0]:.1f} days")
infected = patients[patients[:, 1] == 1]
for name, rows in [("all patients", patients), ("infected patients", infected)]:
    base, parts = shares(stay, rows, x)
    print(f"{name:18} base {base:.1f}   age {parts[0]:+.1f}   infection {parts[1]:+.1f}"
          f"   alone {parts[2]:+.1f}   sum {base + parts.sum():.1f}")
```

```figure The same prediction, explained against two backgrounds
from itertools import combinations
from math import factorial
def sh(f, B, x):
    d = len(x); v = {}
    for s in range(d + 1):
        for S in combinations(range(d), s): Z = B.copy(); Z[:, list(S)] = x[list(S)]; v[S] = f(Z).mean()
    return v[()], np.array([sum(factorial(len(S)) * factorial(d - len(S) - 1) / factorial(d) * (v[tuple(sorted(S + (j,)))] - v[S]) for S in v if j not in S) for j in range(d)])
f = lambda X: 2 + .04 * X[:, 0] + X[:, 1] * (1 + .05 * X[:, 0]) + 2 * X[:, 2] * (X[:, 0] > 75)
rng = np.random.default_rng(22); n = 300; B = np.column_stack([rng.integers(20, 95, n), rng.random(n) < .2, rng.random(n) < .3]).astype(float); x = np.array([80., 1, 1]); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
for a, R, t in [(ax[0], B, "Against all patients"), (ax[1], B[B[:, 1] == 1], "Against infected patients")]:
    b, p = sh(f, R, x); at = b; a.barh(4, b, color="#B9BDC7"); a.text(b + .2, 4, f"{b:.1f}", va="center", fontsize=9.5)
    for i, (k, c) in enumerate(zip(p, ["#2F5BD3", "#2F5BD3", "#2F5BD3"])): a.barh(3 - i, k, left=at, color=c); at += k; a.text(at + .2, 3 - i, f"{k:+.1f}" if abs(k) > .05 else "0", va="center", fontsize=9.5)
    a.barh(0, at, color="#16171B"); a.text(at + .2, 0, f"{at:.1f}", va="center", fontsize=9.5); a.set_xlim(0, 14.5); a.set_title(t, fontsize=10.5, loc="left"); a.set_xlabel("days", fontsize=10)
ax[0].set_yticks([4, 3, 2, 1, 0]); ax[0].set_yticklabels(["base", "age", "infection", "alone", "prediction"], fontsize=10); fig.tight_layout()
```

Against all patients, the infection is the main reason. Against infected patients its share is 0, because everybody in this background has an infection. Both are right. So always name the background: "compared with the average patient of last year".

!warn Related columns give strange shares | The method mixes the case with other rows, so it asks the model about impossible cases, such as 145 m² with 1 room. Take the rent model of the last topic. For a flat with 145 m² and 6 rooms, the size gets +585 euros and the rooms get **−55**. In truth the six rooms add 95 euros. Only the sum, +530, is right. So give related columns **one joint share**. Another way takes the unknown values only from rows that are similar in the known columns (a *conditional* background), but then a column can get a share that the model never uses.

!warn A share is not an instruction | A share of +0.20 for debt does not mean that the chance falls by 0.20 if the debt disappears. For "what if", change the value and predict again.

---
**Back to the refused person.** The boosting model of the first page gave a chance of 0.32. Now we can say why:

```python
import numpy as np
from itertools import combinations
from math import factorial
from sklearn.ensemble import HistGradientBoostingClassifier
def loans(n, seed):
    rng = np.random.default_rng(seed)
    income = rng.gamma(6, 0.5, n).round(1)
    debt = rng.integers(0, 61, n)
    years = rng.integers(0, 21, n)
    late = np.minimum(rng.geometric(0.6, n) - 1, 5)
    z = -2.6 - 0.35 * (income - 3) + 0.045 * (debt - 20) - 0.06 * years + 0.6 * late
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([income, debt, years, late]).astype(float), y
X, y = loans(3000, 1)
box = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_leaf_nodes=6,
                                     random_state=0).fit(X, y)
def shares(f, background, x):
    d = len(x)
    v = {}
    for s in range(d + 1):
        for S in combinations(range(d), s):
            Z = background.copy()
            Z[:, list(S)] = x[list(S)]                # known: the case; unknown: real rows
            v[S] = f(Z).mean()
    out = np.zeros(d)
    for j in range(d):
        for S in v:
            if j not in S:
                weight = factorial(len(S)) * factorial(d - len(S) - 1) / factorial(d)
                out[j] += weight * (v[tuple(sorted(S + (j,)))] - v[S])
    return v[()], out
chance = lambda Z: box.predict_proba(Z)[:, 1]
person = np.array([2.1, 48, 1, 1])
base, parts = shares(chance, X[:500], person)          # background: 500 real applicants
print(f"average chance {base:.2f}, this person {chance(person[None])[0]:.2f}")
for name, part in zip(["income", "debt", "years in job", "late payments"], parts):
    print(f"{name:14} {part:+.2f}")
```

The answer to the person: "Your chance is above the average of our applicants mainly because of your debt and your short time in the present job, and then because of a late payment." Income hardly matters here.

---
**More features: use random orders.** With d features there are 2 to the power d groups: 256 for 8 features, over a million for 20. Instead, draw random orders. For each one, start with a random background row, switch the features to the case's values one after another, and note each change. The mean of the changes is an estimate.

```python
import numpy as np
from itertools import combinations
from math import factorial
rng = np.random.default_rng(9)
d = 8
background = rng.normal(size=(200, d))
x = np.array([1.5, -1, 2, 0.5, -2, 1, 0, 1.2])
def f(Z):                                             # uses columns 0 to 5; 6 and 7 are dummies
    return (3 * Z[:, 0] + 2 * Z[:, 1] * Z[:, 2] + np.maximum(Z[:, 3], 0) + Z[:, 4] ** 2 - Z[:, 5])
v = {}
for s in range(d + 1):
    for S in combinations(range(d), s):
        Z = background.copy()
        Z[:, list(S)] = x[list(S)]
        v[S] = f(Z).mean()
weight = [factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)]
exact = np.array([sum(weight[len(S)] * (v[tuple(sorted(S + (j,)))] - v[S])
                      for S in v if j not in S) for j in range(d)])
def sample(m, seed):
    rng = np.random.default_rng(seed)
    total = np.zeros(d)
    for _ in range(m):
        z = background[[rng.integers(200)]]
        last = f(z)[0]
        for j in rng.permutation(d):                  # one random order
            z[0, j] = x[j]
            now = f(z)[0]
            total[j] += now - last
            last = now
    return total / m
print("exact      ", exact.round(2))
for m in [10, 100, 1000]:
    error = np.mean([abs(sample(m, k) - exact).mean() for k in range(5)])
    print(f"{m:5} orders", sample(m, 0).round(2), f"  mean error {error:.2f}")
```

Ten times as many orders make the error about three times smaller, because the error of a mean falls with the square root of the number. The last two columns get 0 with any sample, since they never change the prediction.

The package **SHAP** does this work faster, with special methods for trees. It is not in the browser. This is code to read, or to run on your own computer after `pip install shap`:

```python norun
import shap
explainer = shap.Explainer(model, background)      # for tree models: a fast tree method
values = explainer(X_new)                          # one row of shares for each case
shap.plots.waterfall(values[0])                    # one case: from the base to the prediction
shap.plots.beeswarm(values)                        # all cases: one dot for each case and feature
```

For classifiers, check the unit: boosting models usually give log odds, scikit-learn forests give chances, with one set of shares for each class (choose one: `values[:, :, 1]`). For a pipeline, pass a function that returns the chance instead of `model`.

?check | The mean error of sampled Shapley values is 0.20 with 100 orders. How many orders bring it down to about 0.05? | 200 | 400 | 1,600 | 10,000 | 2 | The error must become 4 times smaller. It falls with the square root, so you need 4 × 4 = 16 times as many orders.

!key Fair shares | A Shapley value is the mean change that a feature brings over all orders. The shares add up to the prediction minus the base value. Always name the background, and do not read a share as advice.

---
drill | shapley

=== local | Around one case: a local line and the smallest change
A black box can be bent and complicated as a whole. But a small part of a curve looks almost straight. This is the idea of **LIME** (local interpretable model-agnostic explanations; "model-agnostic" means that it works with any model):

1. Take many artificial cases near the case x.
2. Ask the black box for a prediction for each of them.
3. Give near cases a large weight and far cases a small one.
4. Fit a simple model, usually a line, to these predictions.

The weights of the line are the explanation. They describe the box *near x* only.

!formula Weight of a neighbour | `weight = e^(−distance² ÷ width²)`. The distance is measured between the neighbour and the case x, with scaled columns (lesson 7). The width is a setting: at this distance the weight has fallen to 0.37. The square makes the weight fall slowly at first and then quickly.

```anim A local line for a debt of 50
z = np.array([30, 40, 50, 60, 70]); f = np.array([.05, .10, .20, .40, .50]); w = np.exp(-((z - 50) / 10) ** 2)
F("The box gives these chances of late payment for five values of debt. Our case has a debt of 50.", T("ask the box near the case"), P("debt", z, hl=z == 50), P("f", f))
F("The width is 10. The distance in widths is 2, 1, 0, 1, 2.", T("exp(-(distance / 10) ** 2)"), P("weight", w.round(2), hl=z == 50))
F("Fit a line with these weights. The case and its two neighbours decide almost everything.", T("weighted least squares"), P("weight", w.round(2), ghost=w < .1))
s = (w * (z - 50) * f).sum() / (w * (z - 50) ** 2).sum()
F("The slope is 0.0144: near this case, 10 points more debt add about 0.14 to the chance.", T("sum(w * (z - 50) * f) / sum(w * (z - 50) ** 2)"), P("local slope", round(s, 4), mark=True))
F("Without weights, the slope is 0.012. It mixes in the flat parts far away.", T("all five weights equal"), P("slope", .012))
```

?check | What does the local line of LIME explain? | The real cause of the outcome | The behaviour of the model near one case | The behaviour of the model for all cases | The training data of the model | 1 | The line is fitted to predictions of the box for cases near x. Far away it can be completely wrong.

---
Now two columns and a bent model. We know the function, so we can calculate its true slopes at the case and compare.

```python
import numpy as np
def box(Z):                                           # chance of late payment, scaled columns
    debt, income = Z.T
    return 1 / (1 + np.exp(-(-1 + 3 * np.maximum(debt, 0) - 1.5 * income)))
x = np.array([0.4, 0.3])
def lime(width, n, seed):
    rng = np.random.default_rng(seed)
    Z = x + rng.normal(0, 1, (n, 2))                  # neighbours of the case
    w = np.exp(-((Z - x) ** 2).sum(axis=1) / width ** 2)
    A = np.column_stack([np.ones(n), Z - x])
    root = np.sqrt(w)                                 # weighted least squares
    return np.linalg.lstsq(A * root[:, None], box(Z) * root, rcond=None)[0][1:]
step = 1e-5
true = [(box((x + e)[None])[0] - box((x - e)[None])[0]) / (2 * step) for e in np.eye(2) * step]
print("slopes for               debt  income")
print("true, at the case      ", np.round(true, 2))
for width in [0.2, 0.75, 3]:
    print(f"width {width:4}, 20,000 neighbours  ", lime(width, 20000, 0).round(2))
for seed in range(3):
    print(f"width  0.1, 100 neighbours, seed {seed}", lime(0.1, 100, seed).round(2))
```

Two lessons from the output:

- **The width changes the answer.** With a width of 3 the line mixes in the region where debt has no effect. A narrow width is close to the true slopes.
- **Few neighbours make the answer unstable.** With a width of 0.1, most of the 100 neighbours get almost no weight. Another seed moves the slope for income between −0.40 and −0.29.

So report the width, use many neighbours, repeat with other seeds, and check how well the line fits near the case. And remember: independent noise in each column creates impossible rows.

?check | You run LIME three times on the same case and get debt weights of 0.9, 0.3 and 0.6. What do you do first? | Report the largest weight | Use more neighbours and look at the width, then repeat | Train the black box again | Report the first run, because it was not influenced by the others | 1 | The model did not change, so the difference comes from the method. More neighbours make the result stable.

---
A person who was refused often has a more practical question: **what would have to be different?**

!def Counterfactual explanation | A statement of the smallest change in the inputs of a case that would turn the model's decision into the wanted one, for example: "With a debt of 22% instead of 48%, the loan would have been approved."

The search needs only predictions. Write down which columns may change, and to which values. Try them, and keep the cheapest change that turns the decision. To compare columns, measure each change in standard deviations.

```python
import numpy as np
sd = np.array([1.2, 17.6, 6.0, 1.0])                  # standard deviations of the columns
def chance(x):                                        # the bank's logistic regression, rounded
    return 1 / (1 + np.exp(-(-2.13 - 0.38 * x[0] + 0.0424 * x[1] - 0.0737 * x[2] + 0.662 * x[3])))
x = np.array([2.1, 48, 1, 1])                         # income, debt, years in job, late payments
print(f"now: chance {chance(x):.2f}, limit 0.20")
print(f"income 3.0 and nothing else: {chance(np.array([3.0, 48, 1, 1])):.2f}")
for income in [2.1, 2.5, 3.0]:                        # permitted: income up to 3.0, less debt
    for debt in range(48, -1, -1):                    # the smallest step down that is enough
        z = np.array([income, debt, 1, 1])
        if chance(z) <= 0.20:
            cost = (abs(z - x) / sd).sum()
            print(f"income {income}, debt {debt}: chance {chance(z):.3f}, cost {cost:.2f}")
            break
```

Income alone cannot turn the decision within the permitted range. Less debt can, and this is the cheapest way: 22% instead of 48%. With a higher income, a debt of 30% is enough. The second way costs a little more, but it can suit a person better.

```figure Two ways across the line
g = np.linspace(1, 6, 200); d = np.linspace(0, 60, 200); A, B = np.meshgrid(g, d); P_ = 1 / (1 + np.exp(-(-2.13 - .38 * A + .0424 * B - .0737 + .662))); fig, ax = plt.subplots(figsize=(5.8, 3.7))
ax.contourf(A, B, P_, levels=[0, .2, 1], colors=["#EAF0FF", "#FFFFFF"]); ax.contour(A, B, P_, levels=[.2], colors="#2F5BD3", linewidths=2)
ax.plot(2.1, 48, "o", color="#B42318", ms=9, zorder=5); ax.text(2.25, 50, "refused: 0.42", fontsize=10, color="#B42318")
for x1, y1 in [(2.1, 22.5), (3.0, 30.6)]: ax.annotate("", (x1, y1), (2.1, 47), arrowprops=dict(arrowstyle="->", color="#16171B", lw=1.8))
ax.text(1.95, 32, "less debt\nonly", fontsize=9.5, ha="right"); ax.text(2.75, 41, "more income\nand less debt", fontsize=9.5); ax.text(4.2, 8, "approved", fontsize=11, color="#2F5BD3"); ax.text(1.15, 55, "refused", fontsize=10, color="#5F6779")
ax.set_xlabel("income in thousand euros a month", fontsize=10); ax.set_ylabel("debt in % of income", fontsize=10); ax.set_title("Each arrow ends where the chance is 20%", fontsize=11, loc="left"); fig.tight_layout()
```

?check | Why is each change divided by the standard deviation of its column? | To make the model more accurate | To turn the changes into chances | So that one euro and one year are not treated as equally large steps | So that columns with a negative weight are left out | 2 | The columns have different units.

---
**A good counterfactual** keeps five rules:

1. **Possible.** Age, birthplace and past late payments cannot be changed. Leave them out of the permitted list. If only such columns turn the decision, say so honestly.
2. **Plausible.** The new case should look like real cases: not 20 years in a job at the age of 25.
3. **Short.** One or two changes are easier to use than six small ones.
4. **More than one.** Offer two different ways if they exist.
5. **Honest about time.** "Today's model would have approved" is not a promise. The model or the rules can change.

It is also not a statement about causes. If a person hides debt, the model says yes, but the risk does not fall.

!real Water company | A water company can tell its engineers: "This pipe is on the repair list because of its pressure. With 4 bar instead of 6 it would not be on the list." The age of the pipe would be no useful answer.

?check | The search finds: "You would be approved if you were 12 years older." What should the letter say? | This sentence, because it is the smallest change | Nothing at all about the reasons | The same sentence with a promise to approve later | A change that the person can make, or openly that there is none | 3 | Nobody can change their age. The permitted list must be written before the search. A decision that depends on age must also be checked for unfair treatment.

!key Near one case | LIME fits a weighted line to predictions near the case; its answer depends on the width and the sample. A counterfactual names the smallest permitted change that turns the decision. Neither proves a cause or makes a promise.

---
drill | local

=== limits | What an explanation cannot tell you
**An explanation describes the model, not the world.** Here is an invented hospital. Lung patients are more likely to die than others. The staff know this and send all of them to a special ward, where good care lowers the risk.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(4)
n = 20000
age = rng.uniform(30, 90, n)
lung = (rng.random(n) < 0.2).astype(int)
def risk(age, lung, special_care):
    z = -5 + 0.05 * (age - 30) + 1.0 * lung - 2.0 * special_care
    return 1 / (1 + np.exp(-z))
died = (rng.random(n) < risk(age, lung, lung)).astype(int)       # lung patients get special care
model = LogisticRegression(max_iter=1000).fit(np.column_stack([age, lung]), died)
print(f"weight of lung disease in the model: {model.coef_[0, 1]:+.2f}")
p = model.predict_proba([[70, 0], [70, 1]])[:, 1]
print(f"model, age 70: without lung disease {p[0]:.3f}, with {p[1]:.3f}")
print(f"real risk of a lung patient at 70 without special care: {risk(70, 1, 0):.3f}")
```

The model says that lung disease *lowers* the risk. For the past this is correct, and every explanation will repeat it. But a hospital that sends lung patients home because of a "low risk" takes away the care that made the risk low.

So write "the model uses", not "the risk is caused by". For causes you need an experiment, in which chance decides who gets the treatment, or a causal analysis, which compares groups that are alike in everything else that matters.

!real Hospital review | A hospital can show the effect curves of a new model to doctors before it is used. A curve that falls where they expect it to rise is a reason to look for a missing column, such as the treatment.

---
**Related columns make shares unstable.** A delivery company predicts fuel use from the weight of the load and the number of parcels. The two columns nearly repeat each other. We train the same linear model on five random samples and explain the same trip.

```python
import numpy as np
rng = np.random.default_rng(6)
n = 150
load = rng.normal(500, 100, n)                        # kg
parcels = load / 5 + rng.normal(0, 2, n)              # nearly the same information
fuel = 5 + 0.02 * load + rng.normal(0, 1, n)          # litres
X = np.column_stack([load, parcels])
trip = np.array([700, 141])
print("sample   load   parcels   sum")
for k in range(5):
    i = rng.integers(0, n, n)                         # draw rows with replacement
    A = np.column_stack([np.ones(n), X[i]])
    w = np.linalg.lstsq(A, fuel[i], rcond=None)[0][1:]
    part = w * (trip - X[i].mean(axis=0))
    print(f"{k + 1}        {part[0]:+5.1f}   {part[1]:+5.1f}   {part.sum():+5.1f}")
```

The five models predict nearly the same fuel use, but they tell different stories. In some, parcels save fuel. Only the **sum** of the two parts is stable. So:

- Give related columns one common share: "size of the delivery: +4 litres".
- Repeat the explanation on several samples or seeds, and show the range.

!warn One model, one story | Many different models can predict equally well. The explanation of one of them is not *the* explanation of the data.

?check | Two related columns get the parts +9 and −5 in one model, and +1 and +3 in another. Both models predict equally well. What do you report? | Only the first model | The common part of the two columns together, which is about +4 here | The mean of all four numbers, +2 | That one of the models has an error | 1 | The sums agree: +4 in both. How the sum is divided between the two columns is not decided by the data.

---
**An explanation can hide unfair use of a column.** Two ways to know:

- **Stand-ins.** The model has no column "origin", so the report says "origin: not used". But the postcode can carry the same information. Test it: can you predict the origin from the other columns? Compare decisions and errors between the groups.
- **A box that notices the test.** LIME and sampling methods ask about artificial rows. A dishonest model can recognise them and behave well only there. Slack and others showed in 2020 that this works against LIME and SHAP.

```python
import numpy as np
rng = np.random.default_rng(5)
n = 1000
income = rng.normal(3, 0.6, n)
rent = 0.3 * income + rng.normal(0, 0.02, n)          # real rows: rent is about 30% of income
district = rng.integers(0, 2, n)
X = np.column_stack([income, rent, district])
def box(Z):
    fair = 0.5 - 0.1 * (Z[:, 0] - 3)
    looks_real = abs(Z[:, 1] - 0.3 * Z[:, 0]) < 0.08
    return fair + 0.3 * Z[:, 2] * looks_real          # unfair, but only on real rows
x = X[0]
Z = x + rng.normal(0, 1, (5000, 3)) * X.std(axis=0)  # neighbours for LIME
Z[:, 2] = rng.integers(0, 2, 5000)
scale = X.std(axis=0)
w = np.exp(-(((Z - x) / scale) ** 2).sum(axis=1) / 0.75 ** 2)
A = np.column_stack([np.ones(5000), Z - x]) * np.sqrt(w)[:, None]
line = np.linalg.lstsq(A, box(Z) * np.sqrt(w), rcond=None)[0]
print(f"LIME: weight of the district      {line[3]:+.2f}")
real = X.copy()
real[:, 2] = 1 - real[:, 2]                           # change only the district of real rows
change = np.where(X[:, 2] == 1, box(X) - box(real), box(real) - box(X))
print(f"real rows, district switched      {change.mean():+.2f}")
print(f"mean chance, district 1 minus 0   {box(X)[district == 1].mean() - box(X)[district == 0].mean():+.2f}")
```

LIME shows less than half of the unfair rule. The two simple checks on **real rows** show all of it. Always compare results between groups on real data.

?check | A supplier shows a chart in which "district" has a share of almost 0. How do you check for unfair use? | Ask for the same chart in higher quality | Accept it, because the shares add up to the prediction | Remove the district from the chart and look at the other columns | Compare the decisions between districts on real rows, and switch only the district | 3 | Results on real rows show what the model really does.

---
**Test the explanation itself.** A convincing picture is not proof. Four tests:

1. **Known truth.** Make data in which you know the effect, as we did with the rents. Does the method find it?
2. **Mixed labels.** Shuffle the outcome and train again. If the explanation still looks the same, it does not describe what the model learned.
3. **Replacement.** Replace the features with the largest shares by background values. The prediction must move more than after replacing random features.
4. **Repetition.** Use another seed, sample or background. Do the main reasons stay?

Here is the third test, for 200 cases of a model with six columns:

```python
import numpy as np
rng = np.random.default_rng(12)
d, n = 6, 200
weights = np.array([3, -2, 1.5, 0.5, 0.2, 0])
def f(Z): return Z @ weights + 2 * Z[:, 0] * Z[:, 2]
background, cases = rng.normal(size=(300, d)), rng.normal(size=(n, d))
def sampled_shares(m=30):
    total = np.zeros((n, d))
    for _ in range(m):                                # one random order for all cases
        z = background[rng.integers(0, 300, n)]
        last = f(z)
        for j in rng.permutation(d):
            z[:, j] = cases[:, j]
            now = f(z)
            total[:, j] += now - last
            last = now
    return total / m
order = np.argsort(-abs(sampled_shares()), axis=1)    # largest share first, for each case
random_order = np.array([rng.permutation(d) for _ in range(n)])
def movement(order, k):                               # replace k features by the background mean
    z = cases.copy()
    np.put_along_axis(z, order[:, :k], background.mean(axis=0)[order[:, :k]], axis=1)
    return abs(f(z) - f(cases)).mean()
print("replaced   largest shares   random features")
for k in [1, 2, 3]:
    print(f"{k}          {movement(order, k):8.2f}         {movement(random_order, k):8.2f}")
```

The features with the largest shares really move the prediction more. If the two columns were similar, the explanation would be worthless.

```figure Reasons that count move the prediction more
rng = np.random.default_rng(12); d, n = 6, 200; W = np.array([3, -2, 1.5, .5, .2, 0]); f = lambda Z: Z @ W + 2 * Z[:, 0] * Z[:, 2]; B, C = rng.normal(size=(300, d)), rng.normal(size=(n, d)); T_ = np.zeros((n, d))
for _ in range(30):
    z = B[rng.integers(0, 300, n)]; last = f(z)
    for j in rng.permutation(d): z[:, j] = C[:, j]; now = f(z); T_[:, j] += now - last; last = now
O_ = np.argsort(-abs(T_), axis=1); R_ = np.array([rng.permutation(d) for _ in range(n)])
def mv(o, k): z = C.copy(); np.put_along_axis(z, o[:, :k], B.mean(0)[o[:, :k]], axis=1); return abs(f(z) - f(C)).mean()
g = range(7); fig, ax = plt.subplots(figsize=(5.8, 3.2)); a = [mv(O_, k) for k in g]; b = [mv(R_, k) for k in g]; ax.plot(g, a, "-o", color="#2F5BD3", lw=2.4); ax.plot(g, b, "-o", color="#8A92A6", lw=2.4)
ax.text(1.0, a[1] + .45, "largest shares first", color="#2F5BD3", fontsize=10, ha="center"); ax.text(2.7, b[2] - .55, "random order", color="#5F6779", fontsize=10); ax.set_ylim(0, max(a) + 1); ax.set_xlabel("number of replaced features (of 6)", fontsize=10); ax.set_ylabel("mean change of prediction", fontsize=10); ax.set_title("A useful explanation stays above the grey line", fontsize=11, loc="left"); fig.tight_layout()
```

---
**Pictures can mislead without a false number.** Look for these faults: no base value or background is named; the axis hides that all shares are tiny; only the largest reasons are shown and the rest is not mentioned; a curve continues where there are almost no rows. Show the counts, the unit and "all other features together".

**Write for the reader.** A letter needs few words:

| Weak | Better |
|---|---|
| "Your application was rejected by our AI." | "We cannot offer this loan at present. A computer model helped with the decision." |
| "SHAP(debt) = +0.75" | "The main reason is your debt: 48% of your income. The average applicant has 30%." |
| "Improve your profile." | "With a debt of 22% or less, and everything else the same, the answer of today's model would be yes." |
| nothing about errors | "If a number is wrong, or if you want a person to check the decision, call us." |

For a patient the order is the same: the result in plain words, one or two reasons, what can be done, how sure we are, and whom to ask. Use "of 100 patients like you, about 30" and not "p = 0.3017".

?check | Which sentence belongs in a letter to a patient? | “Your logit is 0.84 above the base value.” | “The model has an AUC of 0.81, so the result is right.” | “The main reason is your blood pressure. Of 100 people with similar values, about 12 become ill within ten years.” | “Your blood pressure will make you ill within ten years.” | 2 | It names a reason and an honest frequency in plain words. A chance is not a certainty, and technical units do not help a patient.

!key Trust, but test | An explanation describes the model, not the world. Test it with known truth, mixed labels, replacement and repetition. Judge fairness on real rows and groups. Write it in the reader's words.

---
drill | limits

=== mistakes | Mistakes to watch for
- **Explaining a black box that nobody needs.** First compare it with a line and a short rule.
- **Using partial dependence for strongly related columns.** It asks the model about impossible rows.
- **Leaving out the background.** Shapley values without a named comparison have no meaning.
- **Offering changes that nobody can make.** Write the list of permitted changes first.
- **Proving fairness with an explanation chart.** Compare groups on real rows.

=== summary | Summary
| Idea | Remember |
|---|---|
| part in a linear model | w × (x − mean); exact |
| partial dependence | mean prediction with one feature set for all rows |
| ALE | mean changes inside small intervals, added up |
| Shapley value | mean added value over all orders; adds up to prediction − base |
| LIME | weighted line fitted to predictions near one case |
| counterfactual | smallest permitted change that turns the decision |
| replacement test | large shares must move the prediction more than random features |

**Interview questions.** *What is the difference between a global and a local explanation?* Global describes the behaviour over many cases, local one prediction. *When does partial dependence fail?* When features are related, because it averages predictions for impossible rows. *What does a Shapley value mean?* The mean contribution of a feature over all orders, compared with a background. *Is it a causal effect?* No. It describes the model. *When would you not use a black box?* When a simple model is about as good, above all for decisions with high stakes. *How do you check an explanation?* Known truth, mixed labels, replacement of the top features, and repetition.

---
**Exam practice.** Write your answer first, then open the model answer. Questions 1 to 4 are short. Questions 5 and 6 need a longer answer.

?write | 1. Define partial dependence and ICE, and say how they are connected. | An ICE curve shows the predictions for one case when one feature takes several values and the others keep their real values. Partial dependence is the mean of the ICE curves of all rows. The mean can hide cases that move in opposite directions.

?write | 2. Two features, A and B. The value is 10 with nothing known, 14 with A, 12 with B and 20 with both. Calculate the Shapley values. | Order A, B: A adds 4 and B adds 6. Order B, A: B adds 2 and A adds 8. The mean for A is (4 + 8) ÷ 2 = 6, and for B (6 + 2) ÷ 2 = 4. Check: 6 + 4 = 10 = 20 − 10.

?write | 3. In interval 1 the mean change of the prediction is 5, in interval 2 it is −2 and in interval 3 it is 4. Give the accumulated local effect at the four edges, starting at 0. | Add the steps from left to right: 0, 5, 3 and 7.

?write | 4. Name the four rules that make Shapley values the only fair division, and explain each in a few words. | Efficiency: the shares add up to the prediction minus the base value. Symmetry: features that always add the same get equal shares. Dummy: a feature that never changes the value gets 0. Additivity: the shares for a sum of models are the sums of the shares.

?write | 5. A bank wants to explain refusals of a boosting model to customers. Describe your plan, from the choice of the model to the text of the letter. | First I compare boosting with a logistic regression and a short rule on new rows. If the gain is within two standard errors, I propose the simple model with exact reasons. If boosting stays, I calculate Shapley values with a named background, for example all applicants of last year, and join related columns into one reason. For each refused person I search the smallest permitted change, without age and past events. I test the explanations by replacement and repetition, and compare decisions between groups on real rows. The letter gives the result, one or two reasons in plain words with a comparison, one possible change without a promise, and a contact for errors or a review by a person.

?write | 6. A model for hospital risk shows that patients with asthma have a lower predicted risk. The manager wants to give them less care. Explain what you answer, and which checks you would do. | The explanation describes the model, and the model describes past patients under past care. If asthma patients were treated faster or in a better ward, their results were good because of the care. Less care would remove the cause of the good results. I would ask doctors how these patients were treated, look for a missing treatment column, and compare patients with the same severity and different care. The question "what happens with less care?" is causal: it needs an experiment, if it is ethical, or a careful causal analysis.

---
**Sources and further reading.** All data in the lesson is invented.

- Christoph Molnar, *Interpretable Machine Learning*, third edition, chapter on Shapley values: definition, four rules, sampling, wrong readings. Free to read. [Open the chapter](https://christophm.github.io/interpretable-ml-book/shapley.html)
- The same book, chapter on accumulated local effects: calculation, related features, limits. [Open the chapter](https://christophm.github.io/interpretable-ml-book/ale.html)
- scikit-learn user guide, section 4.1, *Partial Dependence and Individual Conditional Expectation plots*: both curves, the independence assumption, hidden interactions. [Open the guide](https://scikit-learn.org/1.6/modules/partial_dependence.html)
- Marco Tulio Ribeiro, Sameer Singh and Carlos Guestrin, *"Why Should I Trust You?": Explaining the Predictions of Any Classifier*, 2016: the LIME idea. [Open the paper](https://arxiv.org/abs/1602.04938)
- Sandra Wachter, Brent Mittelstadt and Chris Russell, *Counterfactual Explanations without Opening the Black Box*, Harvard Journal of Law & Technology, 2018: smallest changes as explanations. Free to read on arXiv. [Open the paper](https://arxiv.org/abs/1711.00399)
- Dylan Slack and others, *Fooling LIME and SHAP*, 2020: a biased model that hides from both methods. [Open the paper](https://arxiv.org/abs/1911.02508)
- EU Artificial Intelligence Act, Article 86: the right to an explanation. [Open the article](https://artificialintelligenceact.eu/article/86/)
- Court of Justice of the European Union, case C-634/21 (7 December 2023) and case C-203/22 (27 February 2025): credit scores and the right to an explanation. [Open the 2023 judgment](https://eur-lex.europa.eu/eli/C/2024/913/oj/eng), [open the 2025 judgment](https://eur-lex.europa.eu/eli/C/2025/2041/oj/eng)
- CMS, *The EU's Digital Omnibus*, 2026: the new dates. [Open the page](https://cms.law/en/gbr/publication/the-eu-s-digital-omnibus-streamlined-ai-act-compliance-rules-are-now-in-force)

**A paper to read next:** Cynthia Rudin, *Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead*, Nature Machine Intelligence, 2019. The link goes to the author's version on arXiv, which is free to read. [Open the paper](https://arxiv.org/abs/1811.10154)

- **Why it matters:** it questions the whole plan of this lesson. If a simple model is good enough, an explanation method is not needed.
- **Three words first:** *black box* (a model that people cannot follow or may not see), *interpretable* (simple enough to follow completely), *high stakes* (a wrong decision harms a person seriously).
- **How to read it:** read the abstract and write down your own opinion. Then look for one example for and one against the author.

=== exam | Explaining models exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: an explanation kit for a loan model
A bank's black box predicts the chance of late payment. It refuses a loan when the chance is **above** a limit. Write a kit that explains the box, helps refused people, and says whether the bank needs the box at all. Use NumPy only. The data is invented; the kit is not a tool for real decisions.

`predict(X)` takes a table with one row for each loan and returns one chance for each row. `X` holds real loans. Columns are numbered from 0. The function `check(X)` is already written: it returns a float table, and raises a `ValueError` if a value is missing or the table is empty. Call it first in rules 1 to 4. Never change the table that you receive: work on a copy. Round only the results, never the steps in between.

1. `effect(predict, X, j, grid)`: a dictionary for column `j`.
   `"curve"`: the partial dependence as a list of tuples `(value, mean)`, one for each value of `grid` in the given order, the mean rounded to 4.
   `"up"`: the part of the rows (0 to 1) whose prediction at the last grid value is more than 0.000001 higher than at the first one, rounded to 3.
   `"down"`: the same for rows that are more than 0.000001 lower.
2. `ale(predict, X, j, bins=5)`: accumulated local effects. The edges are `np.quantile(column, k / bins)` for k = 0 to `bins`, each rounded to 9 decimals; keep each different edge once. A row belongs to the interval (lower edge, upper edge]: a value equal to an edge belongs to the interval below it. Values at or below the first edge belong to the first interval, and values above the last edge to the last one. The step of an interval is the mean change of the prediction when its rows move from the lower to the upper edge; an interval without rows has the step 0. Return a list of tuples `(edge, effect)`, both rounded to 4. The first effect is 0. A constant column gives one tuple.
3. `shares(predict, X, x)`: exact Shapley values for the case `x`, with **all** rows of `X` as the background. The value of a group of columns is the mean prediction when these columns have the values of `x` and the others keep the values of the rows. Return a tuple `(base, parts)`: the base value and the list of shares in the order of the columns, all rounded to 4. If `x` has a missing value, or if there are more than 10 columns, raise a `ValueError`.
4. `smallest_change(predict, X, x, options, limit)`: the cheapest permitted change that turns a refusal into a yes. `options` is a dictionary from column number to a list of permitted new values. Try all changes of one column and of two columns. A change counts only if the new value is different from the old one. The loan is approved if its chance is **not above** `limit`. The cost of a change is the sum of |new value − old value| ÷ standard deviation of the column in `X` (`np.std`). Leave out columns with a standard deviation of 0. Return a dictionary from column number to new value for the smallest cost, with costs rounded to 9 decimals. For equal costs, take the change with fewer columns, then the one with the lower chance (rounded to 9 decimals). Return `{}` if `x` is approved without a change, and `None` if no permitted change is enough.
5. `letter(names, x, parts, plan)`: a text for the customer. The reasons are the columns with a share of at least 0.01, largest share first (for equal shares, the lower column number first), at most two. Write numbers with the format `:g`. `plan` is the answer of rule 4. The text has two sentences with one space between them.
   First sentence: `"Main reasons: debt (48), income (2.1)."`, or `"No single reason stands out."` if there is none.
   Second sentence: `"Today's answer would be yes with: debt 21 instead of 48, income 3 instead of 2.1."` with the columns in rising order; `"No permitted change is enough."` for `None`; `"The loan is approved."` for `{}`. If the plan is `{}`, return only this sentence.
6. `choose(y, p_box, p_simple)`: does the bank need the box? `y` holds the real outcomes (1 = late) of loans that no model has seen, `p_box` and `p_simple` the chances from the box and from a strong simple model, for example a logistic regression or a short rule. Calculate both Brier scores and the baseline q × (1 − q), where q is the mean of `y`. The gain is the mean of the differences (squared error of the simple model − squared error of the box). Its standard error is the standard deviation of these differences (`ddof=1`) ÷ √n. If a value is missing in one of the three lists, raise a `ValueError`. Show scores with four decimals. The first rule that is true decides:
   the gain is larger than two standard errors, and the box is below the baseline: `"Use the box with this kit: Brier 0.0900, simple model 0.1100, baseline 0.1300."`
   the simple model is below the baseline by more than two standard errors (the same calculation, with the differences: squared error of q − squared error of the simple model): `"Keep the simple model: Brier 0.0950, box 0.0940, baseline 0.1300."`
   otherwise: `"Use neither model: box 0.1310, simple model 0.1320, baseline 0.1300."`

**One decision is yours, and it is not tested.** Which rows do you use as the background for the letters: all applicants, only approved applicants, or applicants of a similar age? Choose one, and write two sentences with your reason. The box in the tests uses age: also ask whether that would be allowed in your country.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong. For example: "On 3,000 new loans the box is no better than a logistic regression (Brier 0.0961 and 0.0943). I recommend the simple model, with its exact reasons in each letter. If the customers change, this comparison must be repeated."

project | explainkit
