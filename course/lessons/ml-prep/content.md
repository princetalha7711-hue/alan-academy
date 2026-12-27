=== why | The same model, a much smaller error
A company buys used cars. It wants a model that predicts what each car will sell for. The table has the age, the kilometres and the make of 1,200 sold cars. In 15% of the rows the kilometres are missing.

A new colleague puts age and kilometres into a linear regression and writes 0 where a reading is missing. A second colleague uses the same kind of model and the same rows, but prepares the columns first. The code measures the average error on 300 cars that the model did not see.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(5)
n = 1200
level = np.array([18, 24, 33, 52])                      # typical new price of four makes, in thousands
make = rng.choice(4, n, p=[0.4, 0.3, 0.2, 0.1])
age = rng.uniform(1, 15, n)
km = age * 14_000 * rng.lognormal(0, 0.4, n)
price = 1000 * level[make] * np.exp(-0.09 * age - 0.002 * km / 1000 + rng.normal(0, 0.1, n))
km[rng.random(n) < 0.15] = np.nan                       # 15% of the readings are missing
train, test = np.arange(n) < 900, np.arange(n) >= 900

def error(cols, log=False):
    X = np.column_stack(cols)
    m = LinearRegression().fit(X[train], np.log(price[train]) if log else price[train])
    p = m.predict(X[test])
    return round(np.abs(price[test] - (np.exp(p) if log else p)).mean())

gap = np.isnan(km)
zero = np.where(gap, 0, km)
filled = np.where(gap, np.median(km[train & ~gap]), km)
makes = make[:, None] == np.arange(4)                   # one yes/no column for each make
print("always the average price:   ", round(np.abs(price[test] - price[train].mean()).mean()))
print("age and km, a gap becomes 0:", error([age, zero]))
print("gaps filled and marked:     ", error([age, filled, gap]))
print("make added:                 ", error([age, filled, gap, makes]))
print("price on a log scale:       ", error([age, filled, gap, makes], log=True))
```

The error falls from 3,827 euros to 989 euros for each car. The learning method did not change. Only its inputs and the scale of the price did. Filling the gaps saves only 25 euros here, while adding the make and using a log scale save much more. You cannot know this in advance, so you test each step.

The data is invented, but the situation is common. A model believes every number it gets. If you write 0 for a missing reading, it sees a car that has never been driven.

This lesson has one rule that returns in every part: **a preparation step learns its numbers from the training rows only.** Data Science lesson 2 covers finding and repairing errors, so here the data is already checked.

!def Preprocessing | The transformations applied to raw data before a model is fitted, such as imputation, scaling, encoding and feature creation. Their parameters are estimated on the training data and then applied unchanged to all other data.

?check | What made the second colleague's error smaller? | A more advanced learning method | Better inputs for the same kind of model | More cars in the training data, collected later | A test set with easier cars | 1 | Both used linear regression on the same rows. Only the preparation of the columns and the price was different.

=== missing | Missing values: ask why first
Before you fill a gap, ask why it is there. There are three cases:

| Case | Example in a hospital | What it means |
|---|---|---|
| missing by pure chance | a sample tube broke | the other values are a fair picture |
| depends on columns you have | older patients are tested more often, and age is recorded | the other columns help you to fill the gap |
| depends on the missing value itself, or on something you did not record | staff order the test only when a patient looks very ill | the values you see are not a fair picture |

Statisticians call them **missing completely at random** (MCAR), **missing at random** (MAR) and **missing not at random** (MNAR). The idea goes back to Donald Rubin's work in 1976. The second one is confusing: it means random *after* you take the other columns into account.

!def MCAR and MAR | Values are missing completely at random (MCAR) when the chance of a gap is the same for every row. They are missing at random (MAR) when the chance depends only on other columns that are known, not on the missing value itself.

The chart uses an invented blood value. A higher number means a sicker patient, and staff order the test mostly for the sickest.

```figure A test ordered for the sickest patients gives a false average
rng = np.random.default_rng(3); v = rng.gamma(4, 0.5, 4000); seen = rng.random(4000) < 1 / (1 + np.exp(-(v - 2.6) * 2.5)); b = np.linspace(0, 7, 36)
fig, ax = plt.subplots(figsize=(5.2, 3)); ax.hist(v, b, color="#B9BDC7", label="all patients"); ax.hist(v[seen], b, color="#2F5BD3", label="tested patients")
ax.axvline(v.mean(), color="#16171B", lw=1.6, ls="--"); ax.axvline(v[seen].mean(), color="#2F5BD3", lw=1.6, ls="--"); top = ax.get_ylim()[1]; ax.set_ylim(0, top * 1.22)
ax.text(v.mean() - .08, top * 1.08, f"true mean {v.mean():.1f}", ha="right", fontsize=9); ax.text(v[seen].mean() + .08, top * 1.08, f"tested mean {v[seen].mean():.1f}", fontsize=9, color="#2F5BD3")
ax.legend(fontsize=9, frameon=False, loc="center right"); ax.set_xlabel("blood value"); ax.set_ylabel("patients"); ax.set_title("The tested patients are not typical", fontsize=10.5, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

Notice that the blue mean lies too far right. If you fill the gaps with it, healthy people get the value of sick people. The table alone cannot prove the third case, because the values you need are the missing ones. Ask the people who collect the data.

!def Missing not at random (MNAR) | Missingness is MNAR if the probability that a value is missing still depends on the missing value itself, or on something unrecorded, after the observed data are taken into account.

?check | People with very high incomes often leave the income box empty. Which case is this? | Missing by pure chance | It depends on a column you have | It depends on the missing value itself | It is not a missing value | 2 | The chance of a gap depends on the income, which is the value you cannot see.

---
The simplest repair is to delete the rows that have a gap. This is fine when few rows are lost by chance. With many columns it becomes expensive, as the last line of the code shows. And a new customer with a gap still needs a prediction.

The usual repair is **imputation**: put in a sensible value. For numbers, use the **median**, the middle value, because a few extreme values hardly move it. For categories, use the most frequent value or a separate category called "missing".

```python
import numpy as np
from sklearn.impute import SimpleImputer
train = np.array([[34, 2.0], [51, np.nan], [np.nan, 3.5], [47, 1.5], [62, 9.0]])
new = np.array([[np.nan, np.nan], [40, 2.2]])          # columns: age, lab value

medians = np.nanmedian(train, axis=0)                 # learned from the training rows only
by_hand = np.where(np.isnan(new), medians, new)
imp = SimpleImputer(strategy="median").fit(train)
print("medians:", medians, " scikit-learn:", imp.statistics_)
print(by_hand)
print("same result:", np.array_equal(by_hand, imp.transform(new)))
print("rows left if we drop:", int((~np.isnan(train).any(axis=1)).sum()), "of", len(train))
print("10 columns, 5% missing in each: complete rows", round(0.95 ** 10 * 100), "%")
```

Notice the two steps. `fit` learns the medians from the training rows. `transform` uses them on any rows, so the new patient gets age 49, the median **in training**.

The last line assumes that gaps in different columns are independent.

!def Imputation | The replacement of missing values by estimates calculated from observed data, such as the median of the training rows. An imputed value is not a measurement.

?check | A new patient arrives with no age. Which value should the prepared row get? | The median age of the training rows | The median age of today's patients | Zero, so that the model can see that the age is unknown | The age of the patient before | 0 | The model was fitted with the training median, so new rows must be filled with the same number.

---
A gap can carry information. In a loan application, customers with money problems may skip the question about income. If you fill the gap and say nothing, this clue is lost. A **missing indicator** keeps it: one extra column with 1 where the value was missing and 0 elsewhere.

```python
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(1)
n = 3000
income = rng.normal(30, 8, n)                                  # thousands a year
default = rng.random(n) < 1 / (1 + np.exp(0.12 * (income - 14)))
hide = rng.random(n) < np.where(default, 0.45, 0.10)           # risky customers skip the question
X, y = np.where(hide, np.nan, income).reshape(-1, 1), default
print("default rate, income given:  ", y[~hide].mean().round(3))
print("default rate, income missing:", y[hide].mean().round(3))
for flag in [False, True]:
    m = make_pipeline(SimpleImputer(strategy="median", add_indicator=flag), StandardScaler(),
                      LogisticRegression()).fit(X[:2000], y[:2000])
    auc = roc_auc_score(y[2000:], m.predict_proba(X[2000:])[:, 1])
    print(f"indicator: {flag!s:5}  test AUC: {auc:.3f}")
```

A **default** is a loan that is not paid back. Customers without an income value default about **four times** as often. With the indicator, the AUC on the test rows rises from **0.648** to **0.768**. Lesson 4 explains AUC: 0.5 is guessing and 1 is a perfect ranking.

!warn A clue that can disappear | The indicator works only while the reason for the gap stays the same. If the bank makes the question required, the clue is gone and the model gets worse.

!def Missing indicator | A binary column that equals 1 where the original value was missing and 0 where it was observed. It lets a model use the missingness itself as information.

?check | When does a missing indicator help most? | When gaps come from broken equipment, at random | When the column has no gaps at all | When the fact that a value is missing is related to the outcome | When every single row in the table has at least one gap somewhere | 2 | The indicator adds the information that the value was missing. This helps only if the gap says something about the outcome.

---
The median gives every gap the same value, although the other columns often tell us more. **KNN imputation** finds the k most similar training rows and takes the average of their values. KNN means *k nearest neighbours* (lesson 7).

```python
import numpy as np
from sklearn.impute import KNNImputer
# floor area (m2), rooms, energy use (kWh a year)
homes = np.array([[50, 2, 4100], [55, 2, 4300], [120, 5, 9800],
                  [130, 5, 10400], [125, 5, np.nan]])
mean, sd = homes[:4].mean(axis=0), homes[:4].std(axis=0)
z = (homes - mean) / sd                                        # one common scale
d = np.sqrt(((z[:4, :2] - z[4, :2]) ** 2).sum(axis=1))         # distance on the known columns
near = np.argsort(d)[:2]
print("distances:", d.round(2), " nearest rows:", near)
print("by hand:   ", homes[near, 2].mean())
filled = KNNImputer(n_neighbors=2).fit(z[:4]).transform(z) * sd + mean
print("KNNImputer:", filled[4, 2].round(1), "  median fill:", np.median(homes[:4, 2]))
```

The two nearest homes give 10,100 kWh. The median would give 7,050, which fits none of these homes. In the chart, notice how the red points ignore the floor area.

```figure Filled values in 120 homes: the median ignores the floor area
from sklearn.impute import KNNImputer
rng = np.random.default_rng(6); a = rng.uniform(40, 160, 120); u = 1500 + 68 * a + rng.normal(0, 700, 120); g = rng.random(120) < .25; w = np.where(g, np.nan, u)
z = np.column_stack([(a - a.mean()) / a.std(), (w - np.nanmean(w)) / np.nanstd(w)]); k = KNNImputer(n_neighbors=5).fit_transform(z)[:, 1] * np.nanstd(w) + np.nanmean(w)
fig, ax = plt.subplots(2, 1, figsize=(5, 4.8), sharex=True, sharey=True)
for x, f, t, c in zip(ax, [np.full(120, np.nanmedian(w)), k], ["Median fill: one flat line", "Neighbour fill: follows the pattern"], ["#B42318", "#1F8A4F"]):
    x.scatter(a[~g], w[~g], s=13, color="#B9BDC7", label="measured"); x.scatter(a[g], f[g], s=22, color=c, label="filled"); x.set_title(t, fontsize=10.5, loc="left"); x.set_ylabel("kWh a year"); x.legend(fontsize=9, frameon=False, loc="upper left"); x.spines[["top", "right"]].set_visible(False)
ax[1].set_xlabel("floor area (m²)"); fig.tight_layout()
```

How do you choose?

- **Start with the median plus an indicator.** It is fast, and it is hard to get wrong.
- **Try KNN** when columns are closely related. Scale first. It compares each incomplete row with all training rows, so it is slow on large tables.
- **Some models need no filling.** In scikit-learn 1.6, decision trees, random forests and histogram boosting accept gaps.
- **Compare on validation data.**

!real Hospital records | A hospital can keep a column "test was ordered" beside each laboratory result. The decision to order a test is itself a sign of how worried the staff were.

?check | Why does KNN imputation need scaled columns? | Scaling removes the gaps before the search for neighbours starts | A column with large numbers would decide the distance alone | The average of the neighbours must lie between 0 and 1 | It makes the gaps smaller | 1 | Distance adds the differences of all columns. Without scaling, the column with the largest numbers counts most.

!key Missing values | Ask why the value is missing. Fill with a number learned from the training rows, and keep an indicator so that the gap can still speak.

---
drill | missing

=== scale | Scaling: who needs it?
A shop wants to predict who will buy. It knows the visits a month, from 0 to 20, and the yearly income, around 30,000 euros. A model that measures **distance** adds the differences of both columns. A difference of 10 visits is large, but next to a difference of 500 euros it disappears.

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(3)
n = 1000
visits = rng.uniform(0, 20, n)                    # visits a month
income = rng.normal(30_000, 8_000, n)             # euros a year
buys = visits + (income - 30_000) / 4_000 + rng.normal(0, 2, n) > 10
X = np.column_stack([visits, income])
models = {"5 neighbours": KNeighborsClassifier(5),
          "tree": DecisionTreeClassifier(max_depth=4, random_state=0)}
print("baseline:", max(buys[700:].mean(), 1 - buys[700:].mean()).round(3))
for name, m in models.items():
    a = m.fit(X[:700], buys[:700]).score(X[700:], buys[700:])
    b = make_pipeline(StandardScaler(), m).fit(X[:700], buys[:700]).score(X[700:], buys[700:])
    print(f"{name:13} raw: {a:.3f}   scaled: {b:.3f}")
```

On raw columns the neighbour model is right in 53.0% of cases, hardly better than always giving the more common answer (51.7%). After scaling it reaches 88.0%. The tree does not change. It asks "is income above 31,000?", and that question works on any scale.

| Model | Scale first? | Why |
|---|---|---|
| nearest neighbours, k-means, SVM (later lessons) | yes | they use distances |
| ridge, lasso, regularised logistic regression | yes | the penalty compares the sizes of the weights |
| gradient descent, neural networks | yes | the steps are more even |
| plain linear regression | not for the predictions | the weights adapt to the units |
| trees, forests, boosting | no | they only use the order of the values |

!def Feature scaling | A transformation of each numeric column, usually by subtracting a constant and dividing by a positive constant, so that all columns have a comparable range or spread. The order of the values does not change.

?check | Which model gives the same predictions with and without scaling? | k nearest neighbours | Ridge regression | A decision tree | A neural network trained with gradient descent | 2 | A tree compares one column with a threshold. When the column is scaled, the threshold moves with it.

---
The most common method is the **standard scaler**. A result of 1.5 means "1.5 standard deviations above the average training row". **Min-max scaling** maps the training minimum to 0 and the training maximum to 1.

!formula Two scalers | Standard: `z = (x − mean) / sd`. Min-max: `u = (x − min) / (max − min)`. Here x is the original value, z and u are the scaled values, and mean, sd (standard deviation), min and max come from the training rows of that column.

```anim Learn from training rows, then use on new rows
t = np.array([20, 40, 60, 80.]); n = np.array([50, 110.])
F("Kilometres of four training cars, in thousands. Two new cars arrive later.", T("train, new"), P("train", t), P("new", n, ghost=np.ones(2, bool)))
F("fit: learn the mean and the standard deviation from the training cars only.", T("mean = train.mean();  sd = train.std()"), P("train", t, hl=np.ones(4, bool)), O("→"), P("mean", 50.0, hl=True), P("sd", round(t.std(), 2), hl=True))
F("transform the training cars. The new column has mean 0 and standard deviation 1.", T("(train - 50) / 22.36"), P("train", ((t - 50) / t.std()).round(2), mark=np.ones(4, bool)))
F("transform the new cars with the SAME two numbers.", T("(new - 50) / 22.36"), P("new", n), O("→"), P("new, scaled", ((n - 50) / t.std()).round(2), mark=np.ones(2, bool)))
F("Wrong: fit again on the new cars. Now 50 becomes −1, although it was exactly the average in training.", T("(new - new.mean()) / new.std()"), P("new, scaled badly", (n - n.mean()) / n.std(), hl=np.ones(2, bool)))
```

A new value can lie outside the training range. With min-max scaling, a car with 110 becomes (110 − 20) / 60 = 1.5. This is not an error. It tells you that this car is unlike the training cars.

!def Standard scaling (standardisation) | The transformation z = (x − mean) / standard deviation, with both numbers estimated on the training data. The training column then has mean 0 and standard deviation 1.

?check | After min-max scaling, a new row has the value 1.3. What does this mean? | The scaler is broken and has to be fitted again | The value is larger than every training value | The value is 30% above the training mean | The new rows were scaled with their own minimum and maximum | 1 | 1 is the training maximum. A value above 1 lies outside the range that the scaler saw.

---
Mean, standard deviation, minimum and maximum all react to one extreme value. The **robust scaler** uses numbers that do not: it subtracts the median and divides by the **interquartile range** (IQR), the distance between the 25% and the 75% point.

```python
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
stay = np.array([2, 3, 4, 5, 6, 100.0])                 # days in hospital, one very long stay
q1, med, q3 = np.percentile(stay, [25, 50, 75])
hand = {"standard": (stay.mean(), stay.std()), "min-max": (stay.min(), stay.max() - stay.min()),
        "robust": (med, q3 - q1)}
tools = {"standard": StandardScaler(), "min-max": MinMaxScaler(), "robust": RobustScaler()}
for name, (centre, width) in hand.items():
    result = (stay - centre) / width
    same = np.allclose(result, tools[name].fit_transform(stay.reshape(-1, 1)).ravel())
    print(f"{name:9} {result.round(2)}  same as scikit-learn: {same}")
```

Look at the first five patients. With min-max scaling they all lie between 0 and 0.04, so the model can hardly tell them apart. With the robust scaler they keep a useful spread, from −1 to 0.6.

The extreme value is still there: 38.2. If it is an error, correct it. If it is real, a log may help, as the next page shows.

!warn Two standard deviations | NumPy's `std()` and scikit-learn divide by n, but pandas' `std()` divides by n − 1. Results by hand can differ slightly for this reason.

?check | Which scaler keeps ordinary values well apart when one value is extreme? | Min-max scaling | Standard scaling | Robust scaling | All three equally | 2 | The median and the IQR hardly change when one value is extreme.

---
Many columns, such as costs and incomes, are **skewed**: most values are small and a few are very large. Scaling cannot change the shape. A **logarithm** can, because it turns equal ratios into equal steps: from 100 to 1,000 is as far as from 1,000 to 10,000.

```figure Invented treatment costs: a log turns a long tail into an even shape
rng = np.random.default_rng(8); c = rng.lognormal(7.3, 1.0, 1500); fig, ax = plt.subplots(2, 1, figsize=(5, 4.4))
ax[0].hist(c, 45, color="#8A92A6"); ax[0].set_title("Raw: a few costs stretch the axis", fontsize=10.5, loc="left"); ax[0].set_xlabel("cost (euros)")
ax[0].set_xticks([0, 10000, 20000, 30000]); ax[0].set_xticklabels(["0", "10,000", "20,000", "30,000"])
ax[1].hist(np.log1p(c), 45, color="#2F5BD3"); ax[1].set_title("log1p: every part of the range is used", fontsize=10.5, loc="left"); ax[1].set_xlabel("log1p(cost)")
for a in ax: a.set_ylabel("patients"); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
```

`np.log1p(x)` calculates log(1 + x), so a cost of 0 stays 0. `np.expm1` is the way back. For columns with negative values, `PowerTransformer` in scikit-learn learns a similar bend from the training data. The log helps linear models and models with distances. Trees do not need it for their inputs, because a log keeps the order.

You can also take the log of the **target**, as we did with the car prices. Being 10% wrong then counts about the same for a cheap and an expensive car.

!warn After a log of the target | Change predictions back with `np.exp` or `np.expm1` before you report an error in euros. The result is nearer to the median than to the mean, so a sum of such predictions is usually too low.

!def Skewed distribution | A distribution that is not symmetric: one tail is longer than the other. In a right-skewed distribution the long tail is on the side of the large values.

?check | A column of hospital costs has a long right tail and contains zeros. Which step fits a linear model? | Take `np.log1p` of the column | Take `np.log` of the column | Delete the zeros and every cost above the mean | Divide each cost by the largest one | 0 | log1p shortens the long tail and works for zero. The plain log of zero is minus infinity.

!key Scaling | Scale for models that use distances, penalties or gradient descent. Use the robust scaler for extreme values and a log for a long right tail. Trees need none of this.

---
drill | scale

=== encode | Categories become numbers
A model cannot multiply the word "clay". The quick idea is to number the soil types: clay 0, loam 1, sand 2. A linear model then believes that loam lies exactly between clay and sand. Nothing in the soil says so.

**One-hot encoding** gives each category its own column of 0 and 1. Data Science lesson 11 calls such columns dummy variables.

If the categories have a real order, such as low, medium and high, one column with 0, 1 and 2 is good. This is **ordinal encoding**. You must give the order yourself, because the alphabet would put high before low.

```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
train = pd.DataFrame({"soil": ["clay", "sand", "loam", "clay"],
                      "grade": ["low", "high", "medium", "low"]})
new = pd.DataFrame({"soil": ["sand", "peat"], "grade": ["high", "medium"]})     # peat is new

hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[["soil"]])
print(hot.get_feature_names_out())
print(hot.transform(new[["soil"]]))
print("get_dummies on the new rows:", list(pd.get_dummies(new["soil"]).columns))
order = OrdinalEncoder(categories=[["low", "medium", "high"]]).fit(train[["grade"]])
print("grade as a number:", order.transform(new[["grade"]]).ravel())
```

`OneHotEncoder` remembers the training categories. "Peat" was never seen, so its row gets only zeros.

!warn get_dummies on new data | `pd.get_dummies` looks only at the rows in front of it. New data then gets other columns than the training data, and the model stops or reads the wrong column.

!def One-hot encoding | The representation of a categorical variable with k categories by k binary columns. In each row, the column of its category is 1 and the others are 0.

?check | Which column is a good candidate for ordinal encoding? | Town | Blood group: A, B, AB and 0 | Payment method: card, cash, bank transfer | Pain level: none, mild, strong | 3 | The pain levels have a real order. The other columns are only names.

---
A column such as town or product code can have thousands of categories, most of them in only a few rows. No model learns a reliable weight from two rows. A simple solution is to keep the frequent categories and put the rest into one group, "other". A category that was never seen then also has a place to go.

```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
town = pd.Series(["Port"] * 50 + ["Hill"] * 30 + ["Lake"] * 3 + ["Mill"] * 2 + ["Ford"] * 1)
counts = town.value_counts()
keep = sorted(counts[counts >= 5].index)
def group(s): return s.where(s.isin(keep), "other")
new = pd.Series(["Hill", "Mill", "Zeal"])                    # Zeal was never seen
print("kept:", keep, " new rows become:", group(new).tolist())
enc = OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist", sparse_output=False)
enc.fit(town.to_frame("town"))
print(enc.get_feature_names_out())
print(enc.transform(new.to_frame("town")))
```

scikit-learn names the group "infrequent". The limit of 5 rows is a setting to test on validation data. Before you hide a rare category in "other", check whether its outcome is very different.

For large tables, leave `sparse_output` at its standard value, `True`. A **sparse** matrix stores only the values that are not zero, which saves almost all of the memory when there are 10,000 categories.

?check | A new row has a town that was not in the training data. What should happen? | The program should stop | The row should follow a rule that was fixed in advance, such as "other" | The encoder should be fitted again | The row should get the code of the first town | 1 | New categories are normal in real use. The number and the meaning of the columns must stay the same as in training.

---
**Target encoding** replaces each category with the average outcome of its training rows. A courier company can replace each driver by the average delay on that driver's trips. One column is enough, even for 500 drivers.

Small groups are a problem: one late trip says little about a driver. **Smoothing** pulls small groups towards the overall mean.

!formula Smoothed target encoding | `encoded = (S + m × M) / (n + m)`, where S is the sum of the outcome in the category, n is its number of training rows, M is the mean outcome of all training rows, and m ≥ 0 sets the strength of the smoothing.

You can read m as "m extra rows with the average outcome". Suppose that M is 10 minutes and m = 5:

- One trip, 40 minutes late: (40 + 5 × 10) / (1 + 5) = 15.
- 100 trips, on average 40 minutes late: (4,000 + 50) / 105 = 38.6.

The driver with much evidence keeps a value near 40, and the other stays near 10. An unseen category gets the overall mean. In scikit-learn, `smooth="auto"` chooses m for each category from the data.

!real Insurance | An insurer can encode hundreds of car models by their smoothed average claim, so that a model with three claims in the data does not get an extreme value.

!def Target encoding | The replacement of each category by an estimate of the mean target in that category, usually shrunk towards the overall mean. It is learned from the target, so it can leak.

?check | The overall mean is 10 and m = 5. A category has 5 rows with mean 20. What is its smoothed value? | 20 | 15 | 12.5 | 10, because a category with only a few rows always gets the overall mean | 1 | (5 × 20 + 5 × 10) / (5 + 5) = 15. With as many real rows as extra rows, the result is halfway.

---
Target encoding has a hidden trap. The average of a group contains the row's **own** answer. If a driver has one trip, the encoded value *is* the answer. The solution is **out-of-fold** encoding: divide the training rows into parts, called folds, and encode each fold with averages from the **other** folds only.

```anim Encode without seeing your own answer
d = pd.DataFrame({"driver": list("AAABBC"), "late": [10, 14, 18, 30, 34, 90], "fold": [1, 2, 1, 2, 1, 2]})
F("Six trips by three drivers. Driver C has only one trip.", T("late = minutes late"), P("trips", d))
n = d.assign(naive=[14, 14, 14, 32, 32, 90])
F("The naive way: use all rows. C gets 90, which is exactly its own answer. This is a leak.", T("late.groupby(driver).mean()"), P("trips", n, hl=[(5, 1), (5, 3)]))
F("Out-of-fold: to encode fold 1, use the means of fold 2 only. A is 14 and B is 30.", T("means from fold 2"), P("fold 2", d[d.fold == 2], hl=np.ones((3, 3), bool)), O("→"), P("fold 1 gets", pd.DataFrame({"driver": ["A", "A", "B"], "encoded": [14, 14, 30]}, index=[0, 2, 4]), mark=[(0, 1), (1, 1), (2, 1)]))
F("To encode fold 2, use fold 1. C is not there, so it gets the mean of fold 1: 62 / 3 = 20.7.", T("means from fold 1"), P("fold 1", d[d.fold == 1], hl=np.ones((3, 3), bool)), O("→"), P("fold 2 gets", pd.DataFrame({"driver": ["A", "B", "C"], "encoded": [14, 34, 20.7]}, index=[1, 3, 5]), mark=[(0, 1), (1, 1), (2, 1)]))
F("No row has seen its own answer. New trips are encoded with the means of ALL training rows.", T("out-of-fold"), P("trips", d.assign(encoded=[14, 14, 14, 34, 30, 20.7]), mark=[(i, 3) for i in range(6)]))
```

How large is the leak? The next example has 500 drivers, and the delay is **pure chance**. A correct encoding should find nothing.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
n = 2000
driver = pd.Series(rng.integers(0, 500, n))           # 500 drivers, about 3 training trips each
late = pd.Series(rng.normal(10, 5, n))                # minutes late: pure chance
train, test = np.arange(n) < 1500, np.arange(n) >= 1500
d, y = driver[train], late[train]
naive = d.map(y.groupby(d).mean())                    # each row sees its own answer
fold = np.arange(1500) % 5
oof = pd.Series(y.mean(), index=d.index)
for k in range(5):
    others = fold != k
    means = y[others].groupby(d[others]).mean()
    oof[~others] = d[~others].map(means).fillna(y[others].mean())
new = driver[test].map(y.groupby(d).mean()).fillna(y.mean())
def corr(a, b): return round(float(np.corrcoef(a, b)[0, 1]), 2) + 0.0
print("correlation with the delay")
print("naive, training rows:      ", corr(naive, y))
print("out-of-fold, training rows:", corr(oof, y))
print("new rows, the honest check:", corr(new, late[test]))
```

The naive column has a correlation of **0.56** with an outcome that is pure noise. On new rows, the correlation is **0.02**. The chart repeats the test for other group sizes: notice that the leak shrinks as the groups grow.

```figure Drivers with no real effect: the leak is largest in small groups
rng = np.random.default_rng(0); ks = [2, 3, 5, 10, 20, 50, 100]; nv, of = [], []
for k in ks:
    g = np.repeat(np.arange(6000 // k), k); y = rng.normal(0, 1, len(g)); f = rng.permutation(len(g)) % 5; s = pd.Series(y); nv.append(np.corrcoef(s.groupby(g).transform("mean"), y)[0, 1]); o = np.zeros(len(g))
    for j in range(5): h = f != j; o[~h] = pd.Series(g[~h]).map(s[h].groupby(g[h]).mean()).fillna(0)
    of.append(np.corrcoef(o, y)[0, 1])
fig, ax = plt.subplots(figsize=(5.2, 3.1)); x = np.arange(len(ks)); ax.plot(x, nv, color="#B42318", marker="o", ms=4, lw=2); ax.plot(x, of, color="#1F8A4F", marker="o", ms=4, lw=2)
ax.text(2.5, .47, "naive encoding: a false signal", fontsize=9.5, color="#B42318"); ax.text(1.2, .09, "out-of-fold: about zero, as it should be", fontsize=9.5, color="#1F8A4F"); ax.set_xticks(x); ax.set_xticklabels(ks)
ax.set_ylim(-.12, .82); ax.set_xlabel("training rows for each driver"); ax.set_ylabel("correlation with the delay"); ax.set_title("Pure noise looks useful after naive encoding", fontsize=10.5, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

`TargetEncoder` in scikit-learn does this for you. `fit_transform` is out-of-fold, and `transform` on new rows uses all training rows. So `fit_transform(X, y)` and `fit(X, y).transform(X)` give **different** results on purpose.

!def Out-of-fold encoding (cross-fitting) | A scheme in which the training rows are divided into folds, and the encoding of each fold is estimated only on the other folds. No encoded value then depends on the target of its own row.

?check | Why is naive target encoding most dangerous for categories with few rows? | Small categories take more memory | The row's own answer is a large part of a small group's average | Small categories cannot be averaged until their names are replaced with numbers | The overall mean is not defined for them | 1 | With one row, the average is the answer itself. With 100 rows, the own answer is only 1% of the average.

!key Encoding | One-hot for names, ordinal for a real order, target encoding for many categories. Fix the rule for rare and unseen categories in training, and never let a row see its own answer.

---
drill | encode

=== create | New columns from old ones
A date such as "2026-03-07 10:00" is one long number to a model. The weekday and the month are inside that number, but most models cannot find them. **Feature engineering** makes such facts visible.

A clinic wants to predict which patients will miss their appointment:

```python
import pandas as pd
v = pd.DataFrame({
    "patient": ["P1", "P2", "P1", "P1"],
    "booked": pd.to_datetime(["2026-03-02 22:00", "2026-03-06 08:30", "2026-03-10 14:00", "2026-04-24 09:00"]),
    "visit": pd.to_datetime(["2026-03-07 10:00", "2026-03-09 08:30", "2026-04-21 14:00", "2026-05-01 09:00"]),
    "missed": [1, 0, 0, 1]}).sort_values("visit")
v["weekday"] = v["visit"].dt.dayofweek                       # Monday is 0
v["weekend"] = (v["weekday"] >= 5).astype(int)
v["month"] = v["visit"].dt.month
v["wait_days"] = (v["visit"] - v["booked"]).dt.total_seconds() / 86_400
v["missed_before"] = v.groupby("patient")["missed"].cumsum() - v["missed"]    # earlier visits only
print(v.drop(columns=["booked", "visit"]).to_string())
```

A **difference between dates** often says more than a date: the waiting time, the age of a car, the days since the last order.

The last column counts the visits that the patient missed **before** this one. Without `- v["missed"]`, the count would include today's result, which is the answer.

!warn Features from the future | For each feature, ask: "Would I know this number at the moment of prediction?" If not, it is a leak, however good the test score looks.

!def Feature engineering | The construction of new input variables from existing data, with the aim of making the relation to the target easier for a model to learn.

?check | A feature for predicting a missed visit is "number of missed visits by this patient in the whole table". What is wrong? | It is a count, and models need averages | It includes this visit and later ones, which are not known yet | Nothing is wrong, because more history always helps | Nothing can be done with counts until they have been one-hot encoded | 1 | At the moment of prediction only earlier visits are known. The count must stop before the current visit.

---
Hours, weekdays and months go round in a **cycle**. Hour 23 and hour 0 are neighbours, but as numbers they are 23 apart. The solution is to place the hours on a circle, like a clock with 24 hours, and use the two coordinates of each point.

!formula Position on a circle | `x_sin = sin(2π × x / P)` and `x_cos = cos(2π × x / P)`, where x is the position in the cycle, counted from 0, and P is the length of the cycle: 24 for hours, 7 for weekdays, 12 for months (use month − 1).

```figure On a circle, 23:00 and 00:00 are neighbours again
h = np.arange(24); s, c = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24); fig, ax = plt.subplots(figsize=(4.4, 4.2)); hot = np.isin(h, [23, 0, 12])
ax.scatter(s, c, s=26, color="#B9BDC7"); ax.scatter(s[hot], c[hot], s=60, color="#2F5BD3", zorder=3)
for i in h[::3]: ax.text(1.24 * s[i], 1.17 * c[i], f"{i}:00", ha="center", va="center", fontsize=9, color="#2F5BD3" if hot[i] else "#16171B", weight="bold" if hot[i] else "normal")
ax.text(1.35 * s[23], 1.17 * c[23], "23:00", ha="center", va="center", fontsize=9, color="#2F5BD3", weight="bold"); ax.plot([s[0], s[12]], [c[0], c[12]], color="#8A92A6", lw=1, ls=":")
ax.text(.05, 0, "0:00 to 12:00:\ndistance 2.0", fontsize=9, va="center"); ax.text(0, .72, "0:00 to 23:00:\ndistance 0.26", fontsize=9, ha="center", va="center", color="#2F5BD3", bbox=dict(fc="white", ec="none", pad=1))
ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.set_xlabel("hour_sin"); ax.set_ylabel("hour_cos"); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.spines[["top", "right"]].set_visible(False); ax.set_title("24 hours on a circle", fontsize=10.5, loc="left")
```

You need both columns: with the sine alone, 3:00 and 9:00 have the same value. Trees can cut the plain hour into pieces, so they often do well without this step.

!def Cyclical feature | A variable with a fixed period, so that its last value is followed by its first, such as hour or month. It is usually encoded by a sine and a cosine with the same period.

?check | Why do we use both the sine and the cosine of the hour? | One of them can be missing in some rows | Two columns always give a linear model more accurate results than one column could | With only one, two different hours can have the same value | The cosine is needed only for the hours after midday | 2 | Each sine value belongs to two hours of the day, except at the top and the bottom. The pair of values is unique.

---
Some facts are in the **relation** between two columns. A loan payment of 800 euros is small for one customer and impossible for another. The useful number is payment ÷ income. A linear model can add columns but cannot divide them.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(4)
n = 4000
income = rng.lognormal(8, 0.9, n)                      # euros a month
payment = income * rng.uniform(0.05, 0.7, n)           # monthly payments on loans
share = payment / income
trouble = rng.random(n) < 1 / (1 + np.exp(-(share - 0.45) * 12))
two = np.column_stack([income, payment])
three = np.column_stack([income, payment, share])
for name, X in [("income, payment", two), ("plus payment / income", three)]:
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[:3000], trouble[:3000])
    auc = roc_auc_score(trouble[3000:], m.predict_proba(X[3000:])[:, 1])
    print(f"{name:22} test AUC {auc:.3f}")
```

The new column raises the AUC from **0.896** to **0.923**. Ask the people who do the work: they often use such ratios already.

!real Farming | A farm can feed a yield model with water per hectare instead of total water, so that small and large fields become comparable.

Check two things:

- **Division by zero.** For a customer without income, you can write a missing value and add an indicator.
- **The target must not be in the ratio.** You need the price of a flat to calculate its price per square metre, so that ratio cannot help to predict the price.

?check | You predict the yearly energy use of a home. Which feature is a leak? | Number of rooms per person | Energy use per square metre in the same year | Floor area divided by the number of rooms | Age of the building, calculated from the current year | 1 | To calculate it, you must already know the energy use that you want to predict.

---
**Bins** cut a numeric column into groups, such as cold, mild and warm. They help a linear model when the relation goes down and then up: a home uses energy for heating in the cold and for cooling in the heat. Each bin gets its own one-hot column and so its own weight.

```anim Bins with edges learned from the training rows
t = np.array([1, 4, 9, 12, 21, 30]); e = np.quantile(t, [1/3, 2/3]).round(1); n = np.array([-6, 11, 35])
F("Six training days, outside temperature in °C, already sorted.", T("train"), P("train", t))
F("Three bins with equal numbers of days: cut at one third and at two thirds.", T("edges = np.quantile(train, [1/3, 2/3])"), P("train", t, hl=np.array([0, 0, 1, 1, 0, 0], bool)), O("→"), P("edges", e, hl=np.ones(2, bool)))
F("Each day gets a bin number: 0 is cold, 1 is mild, 2 is warm.", T("np.digitize(train, edges)"), P("train", t), O("→"), P("bin", np.digitize(t, e), mark=np.ones(6, bool)))
F("New days use the SAME edges. Values outside the training range go into the first or the last bin.", T("np.digitize(new, edges)"), P("new", n), O("→"), P("bin", np.digitize(n, e), mark=np.ones(3, bool)))
F("One-hot encode the bins, and a linear model can give each group its own level.", T("bin == 0, bin == 1, bin == 2"), P("new", pd.DataFrame(np.eye(3, dtype=int), columns=["cold", "mild", "warm"], index=n), mark=[(0, 0), (1, 1), (2, 2)]))
```

Bins lose information: 16 and 30 degrees become the same, while 14.9 and 15.1 fall into different groups. A smooth curve, such as the squared term in lesson 2, is often better. Trees make their own cuts. In scikit-learn, `KBinsDiscretizer` learns the edges in `fit`.

!def Binning (discretisation) | The division of a numeric variable into a small number of intervals. Each value is replaced by the interval in which it falls.

?check | Where should the edges of the bins come from? | From the training rows, or from fixed rules that experts use | From the training and test rows together | From the test rows | From each new row as it arrives | 0 | Edges are learned numbers, like a median. Fixed limits from experts are also fine, because they do not come from the test data.

---
Short texts can become numbers too. The simplest method is to **count words**. Each word in the training texts gets a column, and each text gets its counts.

```python
from sklearn.feature_extraction.text import CountVectorizer
notes = ["small scratch on door", "new tyres", "scratch and dent, scratch on roof"]
texts = [t.replace(",", "").split() for t in notes]
words = sorted({w for t in texts for w in t})
hand = [[t.count(w) for w in words] for t in texts]
vec = CountVectorizer().fit(notes)
same = hand == vec.transform(notes).toarray().tolist()
print("same as scikit-learn:", same, "with", len(words), "words")
small = CountVectorizer(vocabulary=["scratch", "dent", "new"]).fit(notes)
print(small.transform(notes).toarray())
print("words in each note:", [len(t) for t in texts])
print("a note with unknown words:", small.transform(["broken mirror"]).toarray())
```

The list of words is learned in `fit`, so unknown words in new texts are ignored. Counting loses the order: "not damaged" counts the word "damaged". Lesson 8 builds a full model on word counts.

Each new feature must be calculated in the same way for as long as the model runs. Keep only those that clearly improve the validation score. Data Science lesson 10 shows how to select.

?check | A word appears in a new text but was not in the training texts. What does a fitted `CountVectorizer` do? | It adds a new column | It ignores the word | It stops with an error | It uses the training word with the most similar spelling | 1 | The columns are fixed in `fit`. The model expects exactly these columns.

!key New features | Make relations visible: differences between dates, ratios, positions in a cycle, counts of words. Use only what is known at the moment of prediction, and never the target.

---
drill | create

=== pipeline | One object that does everything in order
By now there are many small steps, each with its own learned numbers. By hand, it is easy to forget one for new rows. A **pipeline** joins the steps and the model into one object. When you call `fit`, each step is fitted on the training rows in order. When you call `predict`, each step only transforms.

```anim One fold: what the pipeline learns, and what it only uses
t = np.array([20, 40, np.nan, 60]); v = np.array([200, np.nan]); f = np.where(np.isnan(t), 40, t); g = np.where(np.isnan(v), 40, v)
F("Kilometres in thousands. Four rows are for training, two are for validation.", T("model.fit(train);  model.predict(validation)"), P("train", t), P("validation", v))
F("fit, step 1: the median of the training rows is 40. Fill the gap.", T("SimpleImputer"), P("median", 40.0, hl=True), P("train", f, mark=np.isnan(t)), P("validation", v, ghost=np.ones(2, bool)))
F("fit, step 2: mean 40 and standard deviation 14.14 of the filled column. Then the model learns.", T("StandardScaler"), P("mean, sd", np.array([40, round(f.std(), 2)]), hl=np.ones(2, bool)), P("train", ((f - 40) / f.std()).round(2), mark=np.ones(4, bool)))
F("predict: the validation rows use 40, 40 and 14.14. Nothing is learned from them.", T("transform only"), P("filled", g), O("→"), P("scaled", ((g - 40) / f.std()).round(2), mark=np.ones(2, bool)))
F("With all six rows the median would be 50. The training data would then know something about the validation rows.", T("leak"), P("median of all rows", 50.0, hl=True))
```

This also makes **cross-validation** honest. There, the data is divided into folds, and each fold is the validation part once (lesson 6). The whole pipeline is fitted again for each fold, including its medians, scales and encodings.

!def Pipeline | A sequence of transformers followed by a final estimator that behaves as one estimator. `fit` fits every step on the training data in order; `predict` applies the fitted transformers and then the fitted model.

?check | What happens to the scaler inside a pipeline when you call `predict` on new rows? | It is fitted on the new rows first | It uses the mean and the standard deviation from training | It is skipped | It is fitted on old and new rows together | 1 | During `predict`, each step only calls `transform` with the numbers that it learned in `fit`.

---
Different columns need different steps. A `ColumnTransformer` sends each group of columns to its own steps and joins the results side by side. Here it prepares invented data about the energy use of 600 homes.

```python
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
rng = np.random.default_rng(7)
n = 600
df = pd.DataFrame({"area": rng.normal(80, 25, n).clip(25),
                   "year": rng.integers(1950, 2021, n).astype(float),
                   "heating": rng.choice(["gas", "electric", "heat pump"], n)})
extra = df["heating"].map({"gas": 1500, "electric": 800, "heat pump": -900})
use = 3000 + 70 * df["area"] - 30 * (df["year"] - 1950) + extra + rng.normal(0, 700, n)
df.loc[rng.random(n) < 0.1, "year"] = np.nan

numbers = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
prep = ColumnTransformer([("num", numbers, ["area", "year"]),
                          ("cat", OneHotEncoder(handle_unknown="ignore"), ["heating"])])
model = Pipeline([("prep", prep), ("ridge", Ridge(alpha=1.0))])
mae = -cross_val_score(model, df, use, cv=5, scoring="neg_mean_absolute_error")
print("average error in each fold:", mae.round())
print("mean:", mae.mean().round(), "kWh   baseline:", (use - use.mean()).abs().mean().round(), "kWh")
model.fit(df, use)
print(model.named_steps["prep"].get_feature_names_out())
new = pd.DataFrame({"area": [90.0], "year": [np.nan], "heating": ["wood"]})
print("a new home:", model.predict(new).round())
```

The average error is **615 kWh**, against **1,768 kWh** when you always predict the mean. The new home has a missing year and an unseen heating type, and the pipeline still gives an answer. Whether you should **trust** it is another question: count such rows, and report them.

`Ridge` is linear regression with a penalty for large weights, like the one in lesson 3; lesson 6 explains it. scikit-learn wants every score to be better when it is larger, so it returns the error with a minus sign, and the code turns it back.

Three details save time at work:

- Columns that you do not name are **dropped**. Use `remainder="passthrough"` to keep them.
- Give column **names**, not positions.
- Settings inside the pipeline have long names with two underscores, such as `prep__num__fill__strategy`. Lesson 13 uses them for tuning.

!def ColumnTransformer | A scikit-learn transformer that applies a separate transformer or pipeline to each named group of columns and joins the outputs into one feature matrix.

?check | A `ColumnTransformer` lists "area" and "heating" only, and the table also has "year". What happens to "year" by default? | It is passed on unchanged | It is dropped | It is scaled automatically | An error is raised | 1 | The standard value is `remainder="drop"`. Check the names with `get_feature_names_out()`.

---
How much harm does preparation before the split do? A scaler fitted on all rows leaks only a mean and a standard deviation, and the effect is usually small. A step that **uses the target**, such as target encoding, can ruin the result.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
rng = np.random.default_rng(2)
n = 1000
X = pd.DataFrame({"farm": rng.integers(0, 300, n).astype(str)})      # 300 farms
y = rng.normal(6, 1, n)                                    # tonnes per hectare, pure chance

means = pd.Series(y).groupby(X["farm"]).mean()             # uses all rows: wrong
outside = X["farm"].map(means).to_frame()
wrong = cross_val_score(LinearRegression(), outside, y, cv=5).mean()
model = make_pipeline(TargetEncoder(random_state=0), LinearRegression())
right = cross_val_score(model, X, y, cv=5).mean()
print("encoded before the split: R2 =", round(wrong, 2))
print("encoder in the pipeline:  R2 =", round(right, 2) + 0.0)
```

The harvest here is pure chance, so the honest R² is about **0**. The wrong order reports **0.34** for a worthless model.

!def Data leakage | The use, while a model is built or evaluated, of information that would not be available at the moment of prediction. It makes performance estimates too optimistic.

Put **every step that learns something** into the pipeline. Fixed rules, such as "weekday from the date" or "payment ÷ income", learn nothing from other rows, so they may come before the split.

?check | Which step may be done safely before the data is split? | Filling gaps with the column's median | Replacing each town by its average price | Choosing the 10 columns most correlated with the outcome in the full table | Calculating the weekday from a date | 3 | The weekday depends only on the row itself. The other steps learn numbers from many rows.

---
For a fixed rule that scikit-learn does not have, wrap a function: `FunctionTransformer(np.log1p)`. For a step that learns, write a small class. This one limits extreme values to a range that it learned in training.

```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
class Clip(TransformerMixin, BaseEstimator):
    """Limit each column to the range between two training percentiles."""
    def __init__(self, low=1, high=99):
        self.low, self.high = low, high              # settings only, no work here
    def fit(self, X, y=None):
        self.min_, self.max_ = np.percentile(X, [self.low, self.high], axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.min_, self.max_)      # uses what fit learned, returns a new array

train = np.array([[10.0], [12], [11], [13], [12], [900]])       # 900 is a typing error
clip = Clip(low=0, high=80).fit(train)
print("learned range:", clip.min_, "to", clip.max_)
print("new values:", clip.transform(np.array([[5.0], [12.5], [400]])).ravel())
print("settings:", clip.get_params())
```

Five rules make such a class work with pipelines:

1. `__init__` only stores the settings, under the same names.
2. `fit` learns, and saves each result in a name that ends with `_`.
3. `fit` returns `self`.
4. `transform` learns nothing and does not change its input.
5. `transform` returns the same number of rows, in the same order.

`BaseEstimator` adds `get_params`, which tuning needs. `TransformerMixin` adds `fit_transform`.

!def Transformer | In scikit-learn, an object with a method `fit`, which estimates parameters from training data, and a method `transform`, which applies them to any data without changing them.

?check | Where should a custom transformer calculate the numbers that it learns? | In `fit` | In `__init__`, so that they are ready early | In `transform` | In `get_params` | 0 | `fit` runs only on training rows. If `transform` learned something, new rows would change the result.

---
When the model is ready, save the **whole pipeline**, not only the model. Then the medians, scales and category lists travel with it. `joblib` and Python's own `pickle` can both turn an object into bytes. Here we write into memory; a file name works in the same way.

```python
import io, pickle, joblib
import numpy as np, sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(0)
X = rng.normal(50, 10, (200, 3)); y = X @ [2, -1, 0.5] + rng.normal(0, 1, 200)
model = make_pipeline(StandardScaler(), Ridge()).fit(X, y)
box = io.BytesIO()                                   # memory that behaves like a file
joblib.dump({"model": model, "sklearn": sklearn.__version__}, box)
box.seek(0)
back = joblib.load(box)
same = np.array_equal(back["model"].predict(X), model.predict(X))
print("same predictions:", same, " saved with version", back["sklearn"])

class Surprise:
    def __reduce__(self):                            # tells pickle what to call while loading
        return print, ("this code ran while loading",)
data = pickle.dumps(Surprise())
pickle.loads(data)
```

!warn Loading a pickle can run any code | Here it only prints a sentence. A file from an attacker could delete data or steal passwords. `joblib` files have the same problem, so load only files from a source you trust.

- Save the library versions with the model. scikit-learn does not support loading a model in another version.
- Your own classes, such as `Clip`, are not inside the file. The program that loads the pipeline needs their code.
- The `skops` library avoids pickle and lets you check the types in a file before you load it.

!real Bank systems | A bank can store each approved pipeline with its library versions and a list of its input columns, and allow only one trusted system to write to that place.

!def Pickle | Python's built-in format for serialising objects, that is, turning them into bytes and back. Loading a pickle can execute code that the file contains.

?check | A partner sends you a model as a `.joblib` file by email. What is the main risk? | The file may be too large for your computer's memory | Loading it can run hidden code on your computer | The model may have been trained with an unusual learning rate | joblib files can be opened only once | 1 | joblib uses pickle. Ask for a safer format, or for the training code, and build the model yourself.

!key Pipelines | Put every step that learns, and the model, into one pipeline. Cross-validate the whole pipeline, save the whole pipeline, and load only files that you trust.

---
drill | pipeline

=== mistakes | Mistakes to watch for
- **Writing 0 for a missing value.** The model reads it as a real measurement.
- **Filling gaps without asking why they are there.** The gap may be a clue.
- **Fitting a scaler or an imputer on test or new rows.** Learn from the training rows only.
- **Scaling for a tree and not for a neighbour model.** Check what the model uses.
- **Numbering categories that have no order.** Use one-hot encoding.
- **Using `pd.get_dummies` separately on training and new data.** The columns will not match.
- **Having no rule for unseen categories.** They will come.
- **Target encoding with the row's own answer.** Use out-of-fold values.
- **Building a feature from the future or from the target.** Ask what is known at the moment of prediction.
- **Saving only the model.** Save the whole pipeline with its versions.
- **Loading a pickle from a stranger.** It can run code.

=== summary | Summary
| Idea | Remember |
|---|---|
| the one rule | every step learns from the training rows only |
| missing values | by chance, by other columns, or by the value itself |
| median and indicator | a good start for most numeric columns |
| KNN imputation | average of similar rows; scale first; slow on large data |
| standard scaling | (x − mean) / standard deviation |
| min-max scaling | (x − min) / (max − min); new values can leave 0 to 1 |
| robust scaling | (x − median) / IQR; for extreme values |
| log1p | for long right tails; expm1 goes back |
| one-hot, ordinal | names without an order, names with an order |
| rare and unseen | one "other" group, fixed in training |
| target encoding | smoothed and out-of-fold |
| cycles | sine and cosine together |
| ratios and dates | show the relation; no target, no future |
| pipeline | preparation and model in one object; cross-validate all of it |
| saving | whole pipeline, versions, trusted files only |

**Interview questions.** *How do you handle missing values?* First I ask why they are missing. Then I start with the training median and an indicator, and compare other methods on validation data. *Which models need scaling?* Models with distances, penalties or gradient descent. Trees do not. *When do you use target encoding?* For columns with many categories, with smoothing and out-of-fold values, because the naive version leaks the answer. *Why use a pipeline?* It fits each step on training rows only, repeats this in every fold, and applies the same steps to new data. *Your cross-validation score is excellent, but the model fails in use. What do you check?* Steps fitted before the split, features with information from the future, and differences between training data and live data. *Why encode an hour with sine and cosine?* So that 23:00 and 0:00 are close, and each hour has its own pair of values.

---
**Exam practice.** Write your answer first, then open the model answer.

?write | Short: explain the difference between data that is missing completely at random, missing at random and missing not at random. | Completely at random: the chance of a gap is the same for every row, for example when a sample tube breaks. At random: the chance depends only on observed columns, for example on a recorded age. Not at random: even after using the observed columns, the chance depends on the missing value itself or on something unrecorded, for example when people with high incomes do not state them.
?write | Short: a training column has the values 10, 20, 30 and 60. Give the min-max scaled value of a new row with 70, and explain the result. | The minimum is 10 and the maximum is 60, so the value is (70 − 10) / (60 − 10) = 1.2. It is above 1 because 70 is larger than every training value. The scaler must not be fitted again on the new row.
?write | Short: why does a decision tree not need scaled inputs, while a nearest-neighbour model does? | A tree compares one column at a time with a threshold, and scaling only moves the threshold. A nearest-neighbour model adds the differences of all columns in one distance, so without scaling the column with the largest numbers decides which rows are near.
?write | Short: a category has 4 training rows with mean 50, the overall mean is 30 and m = 6. Calculate the smoothed target encoding. | (4 × 50 + 6 × 30) / (4 + 6) = 380 / 10 = 38. The value lies nearer to the overall mean than to 50, because there are only 4 real rows against 6 extra ones.
?write | Long: describe how naive target encoding leaks, why the leak is worst for small categories, and how out-of-fold encoding prevents it. | Naive encoding replaces a category by the mean target of all its training rows, and this mean contains the target of the row itself. In a category with n rows, the own target has the weight 1/n: with one row it is the whole value, with 100 rows only 1%. The model learns to trust the column, training scores look good, and the score on new rows falls. Out-of-fold encoding divides the training rows into folds and encodes each fold with means from the other folds, so no value contains its own target. New rows use the means of all training rows. Smoothing reduces the leak but does not remove it.
?write | Long: a colleague fills gaps, scales and target-encodes the full table, and then runs 5-fold cross-validation on the model. Explain what is wrong and describe a correct design. | The medians, scales and category means were learned from all rows, including those that later serve as validation folds. With target encoding, even the validation answers have reached the training data, so the score is too optimistic. The correct design first sets test data aside. A ColumnTransformer sends numeric columns to an imputer and a scaler, and the category column to a target encoder with cross-fitting. This object and the model form one pipeline, and the whole pipeline is cross-validated, so every step is fitted again in each fold. The final pipeline is fitted on all training data, checked once on the test data, and saved as one object.

---
**Sources and further reading.** The facts and methods in this lesson were checked against these pages. All data in the examples is invented.

- scikit-learn developers, *Common pitfalls and recommended practices*, scikit-learn 1.6 documentation: what leakage is, and why preparation belongs in a pipeline. [Open](https://scikit-learn.org/1.6/common_pitfalls.html)
- scikit-learn developers, *Imputation of missing values*, scikit-learn 1.6 documentation: simple and nearest-neighbour imputation, indicators, and models that accept gaps. [Open](https://scikit-learn.org/1.6/modules/impute.html)
- scikit-learn developers, *Preprocessing data*, scikit-learn 1.6 documentation: scalers, one-hot encoding, rare categories, bins and the smoothing formula. [Open](https://scikit-learn.org/1.6/modules/preprocessing.html)
- scikit-learn developers, *TargetEncoder*, scikit-learn 1.6 documentation: why `fit_transform` differs from `fit` followed by `transform`. [Open](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.TargetEncoder.html)
- scikit-learn developers, *Model persistence*, scikit-learn 1.6 documentation: the risks of pickle and joblib, versions, and skops. [Open](https://scikit-learn.org/1.6/model_persistence.html)
- Stef van Buuren, *Flexible Imputation of Missing Data*, second edition, section 1.2: the three kinds of missing data, with examples. [Open](https://stefvanbuuren.name/fimd/sec-MCAR.html)
- Max Kuhn and Kjell Johnson, *Feature Engineering and Selection*, the section on predictors with many categories: grouping rare categories into "other". [Open](https://bookdown.org/max/FES/encoding-predictors-with-many-categories.html)

**A research paper to read.** Alexandre Perez-Lebel, Gaël Varoquaux, Marine Le Morvan, Julie Josse and Jean-Baptiste Poline, *Benchmarking missing-values approaches for predictive models on health databases*, GigaScience, 2022, volume 11. It is peer reviewed and free to read, not a preprint. [Read the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012100/)

- **Why it matters:** it compares ways of treating gaps on real health data, where the aim is prediction. Marking the gaps with an indicator helped. Complicated filling did not consistently beat the mean or the median. Among the methods without bagging, boosted trees that accept gaps directly did best.
- **Three words to know first:** a *benchmark* is a comparison of methods on the same tasks. A *mask* is the paper's name for the missing-value indicators. *Gradient-boosted trees* are the main model in the paper; lesson 12 teaches them.
- **How to read it:** read the summary, then the figure that ranks the methods. Next, read the findings and the limitations: many differences were too small to be sure about. Leave the appendix with the statistical tests for later.

=== exam | Data preparation exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a leak-free preparation class for used-car prices
A car dealer wants to prepare its table for a price model. Write three helper functions and a class with numpy and pandas. Everything that is learned must come from the training cars.

The table `df` has the columns `km` (number, can be missing), `sold` and `first_reg` (dates as text, such as `"2026-03-01"`), `fuel` and `make` (text, can be missing as `None`). `price` is a Series with the same index as `df`.

1. `common(values, min_count)`: the sorted list of categories that appear at least `min_count` times in the Series `values`. Ignore missing values.
2. `smooth_means(cats, y, m)`: a dictionary from each category in `cats` to (sum of its `y` + m × mean of all `y`) / (its number of rows + m). Do not round. A row with a missing category gets no entry, but its `y` counts in the mean of all `y`.
3. `out_of_fold(cats, y, folds, m)`: a list with one encoded value for each row, in row order. `folds` is a list of fold numbers, one for each row. Encode a row with `smooth_means` of the rows in **all other** folds. If its category is missing or does not appear there, use the plain mean of `y` in the other folds. Round to 2.

Then write the class `CarPrep`. Its `__init__(self, min_count=2, m=2)` is given.

4. `fit(self, df, price)`: learn what `transform` needs, and return `self`.
   - the median of the known `km`
   - the mean and the standard deviation (divide by n) of `np.log1p(km)`, after filling gaps with this median; if the standard deviation is 0, use 1
   - the common fuels, with `common` and `min_count`
   - the smoothed mean price of each make, with `m`, and the mean of all prices
5. `transform(self, df)`: return a **new** DataFrame with the same index as `df`. Do not change `df`. The columns, in this order:
   - `km_log`: `np.log1p` of the filled `km`, minus the learned mean, divided by the learned standard deviation, rounded to 3
   - `km_missing`: 1 if `km` was missing, otherwise 0
   - `age`: days from `first_reg` to `sold`, divided by 365.25, rounded to 1
   - `fuel_<name>` for each common fuel, in sorted order: 1 or 0
   - `fuel_other`: 1 if the fuel is rare, unseen or missing, otherwise 0
   - `make_price`: the smoothed mean price of the make; for an unseen or missing make, the mean of all training prices; rounded to 2
6. `fit_transform(self, df, price, folds)`: fit on all rows and return the same table as `transform`, but with `make_price` from `out_of_fold`. Use this for training cars, and `transform` for all other cars.

project | carprep
