=== why | 200 columns and one question
A hospital wants to know which patients are likely to come back within 30 days. The data team exports everything it has: 200 columns per patient. Age, blood tests, ward, number of earlier visits, bed number, the name of the clerk who typed the form, and a column called `followup_call_result`.

Should the model use all 200? It is tempting, and it causes four problems:

| Problem | What happens |
|---|---|
| **Overfitting** | with many columns, some match the outcome by luck, and the model believes them |
| **Cost** | every column must be collected, cleaned and watched for as long as the model runs |
| **Trust** | nobody can check or explain a model with 200 inputs |
| **Leakage** | some columns secretly contain the answer: a follow-up call happens after the patient has left |

You can watch the first problem happen. This model learns from 60 patients. Two columns are useful, and the rest are random numbers:

```python
import numpy as np
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(0)
X, X_new = rng.normal(size=(60, 50)), rng.normal(size=(1000, 50))
y = 2 * X[:, 0] + X[:, 1] + rng.normal(0, 1, 60)
y_new = 2 * X_new[:, 0] + X_new[:, 1] + rng.normal(0, 1, 1000)
for k in [2, 10, 30, 50]:
    m = LinearRegression().fit(X[:, :k], y)
    print(f"{k:2} columns: R² on its own data {m.score(X[:, :k], y):.2f}, on new patients {m.score(X_new[:, :k], y_new):.2f}")
```

R² is the share of the outcome's variation that the model explains. With every column added, the model looks better on the data it has seen and gets worse on patients it has not.

!def Feature | A column used as an input to an analysis or a model. The column to explain or predict is called the target or outcome. Feature selection means deciding which features to keep.

?check | A model scores better on its own data after adding 40 random columns. What does that tell you? | The columns contain useful signal | Little: extra columns always help on seen data | The new model will be better on new patients too, since the score is higher | The outcome is random | 1 | A model can fit noise in the data it has seen. Only the score on new data shows whether the columns help.

---
Feature work has a fixed order, and this lesson follows it:

1. **Look at each feature** next to the outcome: is there a relation, and does it make sense?
2. **Look at features next to each other**: which ones say the same thing?
3. **Filter** out the useless ones with simple rules.
4. **Let a model choose** among the rest.
5. **Check honestly** on data that played no part in the choice.

Steps 1 and 2 are analysis: they teach you something about patients even if nobody ever builds a model.

?check | Which step can teach you something even if no model is built? | Tuning the model | Looking at each feature next to the outcome | Checking the final score on data that was set aside | Counting the columns | 1 | Knowing that readmission doubles after three earlier visits is useful by itself.

=== signal | Does this feature relate to the outcome?
The right comparison depends on the type of the two columns:

| Feature | Outcome | Compare |
|---|---|---|
| number | number | correlation and a scatter plot |
| number | yes / no | the feature's mean in each group, or the rate per band |
| category | yes / no | the outcome rate per category |
| category | number | the outcome's mean per category |

Start with a number and a yes/no outcome. The difference between two group means depends on units, so divide it by the typical spread. The result is the **standardised mean difference**:

```python
import pandas as pd
df = pd.DataFrame({"readmitted": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
                   "age": [54, 61, 47, 70, 58, 66, 72, 59, 75, 68],
                   "earlier_visits": [0, 1, 0, 2, 0, 3, 2, 4, 1, 3],
                   "bed_number": [12, 31, 7, 22, 18, 25, 9, 14, 30, 15]})
g = df.groupby("readmitted")
spread = ((g.var().loc[0] + g.var().loc[1]) / 2) ** 0.5
print(pd.DataFrame({"mean, no": g.mean().loc[0], "mean, yes": g.mean().loc[1], "SMD": (g.mean().loc[1] - g.mean().loc[0]) / spread}).round(2))
```

!def Standardised mean difference (SMD) | The difference between two group means divided by their typical standard deviation. It has no units, so features can be compared. A rough guide: 0.2 is small, 0.5 medium, 0.8 large.

Earlier visits separate the groups most (1.95 standard deviations), then age. The bed number hardly differs. With only ten patients these numbers are very uncertain, but the method is the same for ten thousand.

?check | Age differs by 8 years between two groups, and a blood value by 0.4 units. Which one separates the groups better? | Age, because 8 is larger than 0.4 | It depends on the spread of each | The blood value, because laboratory measurements are more exact than ages | Neither | 1 | Divide each difference by its standard deviation before comparing.

---
For a **category**, compare the outcome's rate, and always show the **count** beside it:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["heart"] * 200 + ["lung"] * 150 + ["skin"] * 100 + ["eye"] * 3,
                   "readmitted": [1] * 40 + [0] * 160 + [1] * 36 + [0] * 114 + [1] * 5 + [0] * 95 + [1] * 2 + [0] * 1})
t = df.groupby("ward").readmitted.agg(patients="count", rate="mean").round(2)
t["vs_average"] = (t.rate / df.readmitted.mean()).round(2)
print(t.sort_values("rate", ascending=False))
```

The eye ward has the highest rate, 67%, from **three patients**. That is noise. Sort by rate alone and the smallest groups always float to the top and to the bottom.

```anim Why the smallest group tops the ranking
t = pd.DataFrame({"patients": [200, 150, 100, 3], "readmitted": [40, 36, 5, 2]}, index=["heart", "lung", "skin", "eye"])
F("Four wards with their patients and readmissions.", T("groupby('ward')"), P("wards", t))
t["rate"] = (t.readmitted / t.patients).round(2)
F("Divide to get rates. The eye ward looks alarming: 67%.", T("rate = readmitted / patients"), P("wards", t, hl=[(3, 2)]))
u = t.assign(one_fewer=((t.readmitted - 1) / t.patients).round(2))
F("Imagine one readmission fewer in each ward. Eye drops from 67% to 33%; the others barely move.", T("(readmitted - 1) / patients"), P("wards", u, hl=[(3, 2), (3, 3)]))
k = 50; avg = t.readmitted.sum() / t.patients.sum(); u = t.assign(steadied=((t.readmitted + k * avg) / (t.patients + k)).round(2))
F(f"A fix: add 50 imaginary average patients (rate {avg:.0%}) to every ward. Large wards keep their rate, tiny ones move to the average.", T("(readmitted + 50 * average) / (patients + 50)"), P("wards", u, mark=[(i, 3) for i in range(4)]))
```

The last step is called **smoothing** or shrinkage. It is the standard way to use category rates without being fooled by rare categories.

?check | A city has a 100% purchase rate from 2 visitors. What should you do before calling it your best market? | Move the budget there at once | Look at the count, or shrink the rate towards the average | Remove every city whose rate is above average, since they are all likely to be errors | Report the rate without the count | 1 | Two visitors say almost nothing. Show counts, and smooth small groups.

---
Correlation measures only **straight-line** relations. Medicine is full of U-shapes: both very low and very high values are dangerous. Compare the correlation with the rate per **band**:

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(1)
bmi = rng.normal(26, 5, 4000)
risk = 0.05 + 0.004 * (bmi - 26) ** 2
ill = rng.random(4000) < np.clip(risk, 0, 0.9)
print("correlation with illness:", round(np.corrcoef(bmi, ill)[0, 1], 2))
bands = pd.cut(bmi, [0, 18.5, 22, 26, 30, 35, 60])
print(pd.Series(ill).groupby(bands, observed=True).agg(["count", "mean"]).round(2))
```

The correlation is almost zero, yet the outer bands have several times the risk of the middle ones. A rule such as "drop features with correlation below 0.1" would throw away the most important column in the file. Always look at the bands, or a plot, before you drop anything.

```figure The correlation is near zero; the relation is strong
rng = np.random.default_rng(1); bmi = rng.normal(26, 5, 4000); ill = rng.random(4000) < np.clip(.05 + .004 * (bmi - 26) ** 2, 0, .9)
b = pd.cut(bmi, [0, 18.5, 22, 26, 30, 35, 60], labels=["under 18.5", "18.5-22", "22-26", "26-30", "30-35", "over 35"]); r = pd.Series(ill).groupby(b, observed=True).mean()
fig, ax = plt.subplots(figsize=(6.4, 2.8)); ax.bar(r.index, r.values, color=["#2F5BD3" if v > .25 else "#C9CDD3" for v in r.values]); ax.set_ylabel("share who are ill"); ax.set_xlabel("body mass index"); ax.yaxis.set_major_formatter(lambda v, p: f"{v:.0%}")
ax.set_title("Risk is highest at both ends", fontsize=10); ax.tick_params(axis="x", labelsize=8)
```

?check | A feature's correlation with the outcome is 0.01. What may you conclude? | The feature is useless | There is no straight-line relation; check for others | The feature should be removed, because anything below 0.1 is only noise | The data is wrong | 1 | A U-shape can have zero correlation. Look at the outcome rate per band.

---
**Mutual information** measures any kind of relation, straight or not. It asks: how much does knowing the feature reduce my uncertainty about the outcome? Zero means nothing at all.

```python
import numpy as np
from sklearn.feature_selection import mutual_info_classif
rng = np.random.default_rng(1)
bmi = rng.normal(26, 5, 4000)
ill = rng.random(4000) < np.clip(0.05 + 0.004 * (bmi - 26) ** 2, 0, 0.9)
noise = rng.normal(size=4000)
X = np.column_stack([bmi, noise])
print("correlation:       ", [float(round(abs(np.corrcoef(X[:, j], ill)[0, 1]), 2)) for j in range(2)])
print("mutual information:", mutual_info_classif(X, ill, random_state=0).round(3))
```

!def Mutual information | A measure of how much knowing one column reduces the uncertainty about another. It is 0 when the columns are unrelated and grows with any kind of relation. It says nothing about the direction of the relation.

It has weak points too. It needs a fair amount of data, its size is hard to interpret, and it looks at one feature at a time. Use it to **rank** features and to find what correlation missed.

?check | What can mutual information find that correlation cannot? | Which feature causes the outcome | A curved relation, such as a U-shape | The direction of the effect, so you know whether to raise the feature or to lower it | Missing values | 1 | Mutual information detects any dependence, not just straight lines. It does not show direction or cause.

---
drill | signal

=== overlap | Features that repeat each other
Weight in kilograms and weight in pounds are two columns and one fact. Real files are full of near-copies: total and average spend, age and year of birth, five ways to count visits. This is called **redundancy**. The first tool is the correlation matrix, read as a list of pairs:

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(2)
n = 300
visits = rng.poisson(6, n)
df = pd.DataFrame({"visits": visits, "orders": visits + rng.poisson(1, n), "age": rng.normal(45, 12, n), "minutes": 4 * visits + rng.normal(0, 8, n)})
c = df.corr().abs()
upper = c.where(np.triu(np.ones(c.shape, dtype=bool), k=1))
print(upper.stack().sort_values(ascending=False).round(2))
```

The matrix is symmetric and has ones on its diagonal. `np.triu(..., k=1)` keeps only the part above the diagonal, so each pair appears once.

!def Redundancy | Two or more features carrying nearly the same information. It adds cost without adding knowledge, and it makes the individual weights of a linear model unreliable.

?check | Why use only the part of the correlation matrix above the diagonal? | The lower part contains errors | Each pair would otherwise appear twice | The values above the diagonal are the ones that relate to the outcome | It is faster to print | 1 | The matrix is symmetric, and the diagonal only compares each column with itself.

---
Why does redundancy hurt? A linear model gives each column a weight. With two near-copies, many pairs of weights fit equally well: 3 and 0, or 1 and 2, or 10 and −7. Small changes in the data then make the weights jump:

```python
import numpy as np
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(3)
for trial in range(4):
    x = rng.normal(size=100)
    copy = x + rng.normal(0, 0.05, 100)
    y = 3 * x + rng.normal(size=100)
    both = LinearRegression().fit(np.column_stack([x, copy]), y)
    one = LinearRegression().fit(x.reshape(-1, 1), y)
    print(f"weights with the copy: {both.coef_.round(1)}   sum {both.coef_.sum():.1f}   |   alone: {one.coef_.round(1)}")
```

The true effect is 3. Alone, the weight is always close to it. With a near-copy, the two weights change from sample to sample, and only their **sum** is right. The predictions stay good, but the sentence "each extra visit adds this much" becomes meaningless.

?check | Two features are near-copies. What happens in a linear regression that uses both? | The predictions become useless | The individual weights become unstable | The computer refuses to fit it, because the same column may not be used twice | Both weights become zero | 1 | The model cannot tell which copy deserves the credit. Predictions survive; explanations do not.

---
Pairs are not enough. A column can be a mix of **several** others: total = cash + card + online. No single pair may look alarming. The **variance inflation factor** (VIF) catches this. Predict each feature from **all the others** and see how well it works:

VIF = 1 / (1 − R²)

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(4)
n = 400
df = pd.DataFrame({"cash": rng.gamma(4, 10, n), "card": rng.gamma(4, 10, n), "online": rng.gamma(4, 10, n), "age": rng.normal(45, 12, n)})
df["total"] = df.cash + df.card + df.online + rng.normal(0, 5, n)
print("largest correlation with total:", df.drop(columns="total").corrwith(df.total).max().round(2))
def vif(df):
    out = {}
    for c in df.columns:
        others = df.drop(columns=c)
        r2 = LinearRegression().fit(others, df[c]).score(others, df[c])
        out[c] = 1 / (1 - r2)
    return pd.Series(out).round(1)
print(vif(df))
print()
print(vif(df.drop(columns="total")))
```

Remove `total`, and every VIF falls to about 1.

!def Variance inflation factor (VIF) | How many times larger the variance of a feature's weight is because the other features can predict it: 1 / (1 − R²). A value of 1 means no overlap. Above 5 or 10 is commonly treated as a problem.

```anim Removing features by VIF, one at a time
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(4); n = 400; d = pd.DataFrame({"cash": rng.gamma(4, 10, n), "card": rng.gamma(4, 10, n), "online": rng.gamma(4, 10, n), "age": rng.normal(45, 12, n)}); d["total"] = d.cash + d.card + d.online + rng.normal(0, 5, n)
def r2(d): return pd.Series({c: LinearRegression().fit(d.drop(columns=c), d[c]).score(d.drop(columns=c), d[c]) for c in d})
a = r2(d); t = pd.DataFrame({"R²": a.round(3)})
F("Predict each column from all the others. Total is almost perfectly predictable.", T("R² of each column given the others"), P("R²", t, hl=[(4, 0)]))
t["VIF"] = (1 / (1 - a)).round(1)
F("Turn each R² into 1 / (1 − R²). Four columns look bad, because total overlaps with all three parts.", T("VIF = 1 / (1 - R²)"), P("VIF", t, hl=[(i, 1) for i in (0, 1, 2, 4)]))
F("Remove only the worst one, not all four.", T("df.drop(columns='total')"), P("VIF", t, hl=[(4, 0), (4, 1)], ghost=[(4, 0), (4, 1)]))
b = r2(d.drop(columns="total")); u = pd.DataFrame({"R²": b.round(3), "VIF": (1 / (1 - b)).round(1)})
F("Compute again. The others were fine all along.", T("vif(df)"), P("VIF", u, mark=[(i, 1) for i in range(4)]))
```

?check | Four features have a VIF above 10. What is the right next step? | Remove all four | Remove the worst one and compute the VIFs again | Remove the four features one after another, without computing anything in between | Standardise them, which brings every VIF back to 1 | 1 | Removing one often repairs the others. Recompute after each removal.

---
Which of two twins should stay? Statistics cannot tell. Ask practical questions:

- Which one is **easier to explain** to the people who will use the result?
- Which one is **available earlier**, more reliably, or more cheaply?
- Which one has **fewer missing values**?
- Does either one have a **fairness or privacy** problem?

You can also combine them: a sum, an average, or a first principal component from the last lesson.

?check | Two lab tests correlate at 0.97. One costs 2 dollars and is ready in an hour; the other costs 80 and takes a week. Which do you keep? | The expensive one, since it must be better | The cheap, fast one | Both of them, because dropping a feature always loses information that is worth having | The one with the larger mean | 1 | They carry nearly the same information, so cost and speed decide.

---
drill | overlap

=== filters | Filtering with simple rules
Filters remove features **before** any model, using quick checks on each column:

| Check | Drop when |
|---|---|
| constant | one value everywhere, or in more than 99% of rows |
| missing | most values are missing, and "missing" itself means nothing |
| identifier | nearly every row has its own value (names, ids) |
| duplicate | identical to another column |

```python
import pandas as pd
df = pd.DataFrame({"patient_id": [f"P{i}" for i in range(8)], "country": ["PK"] * 8, "fax": [None] * 7 + ["042-1"],
                   "age": [54, 61, 47, 70, 58, 61, 72, 59], "ward": ["heart", "lung", "heart", "skin", "lung", "heart", "skin", "lung"]})
report = pd.DataFrame({"missing": df.isna().mean().round(2), "different": df.nunique(), "top_share": [df[c].value_counts(normalize=True).max() for c in df]})
report["verdict"] = "keep"
report.loc[report.missing > 0.8, "verdict"] = "mostly missing"
report.loc[(report.missing <= 0.8) & (report.different == 1), "verdict"] = "constant"
text = df.dtypes == object
report.loc[text & (report.different == len(df)), "verdict"] = "identifier"
print(report.round(2))
```

Rules like these remove rubbish, not weak features. Be careful with rare but strong ones: a genetic marker present in 0.5% of patients is "almost constant" and may decide their treatment.

?check | Why might a feature that is the same for 99.5% of patients still be worth keeping? | Constant columns make a model faster | The rare 0.5% may differ strongly in the outcome | Every feature with at least two different values improves the predictions of a model | It never is | 1 | Rare is not the same as unimportant. Check the outcome in the rare group first.

---
Next, rank the features by their relation with the outcome, and keep the best k. That is fast, but remember the lesson on multiple testing. Test 1,000 useless features at the 5% level, and about 50 will look significant:

```python
import numpy as np
from sklearn.feature_selection import f_classif
rng = np.random.default_rng(5)
X = rng.normal(size=(200, 1000))
y = np.repeat([0, 1], 100)
p = f_classif(X, y)[1]
print("useless features with p < 0.05:", (p < 0.05).sum())
print("after Bonferroni (0.05 / 1000):", (p < 0.05 / 1000).sum())
print("best absolute correlation found:", round(max(abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(1000)), 2))
```

A correlation of about 0.2 came from pure noise. When you search through many columns, the best one always looks good. Ask **how good the best would look by chance**.

!def Filter method | Feature selection that scores each column with a quick statistic, such as a correlation or a p-value, and keeps the best ones without training the final model. It is fast, but it judges each column alone.

?check | You screen 2,000 useless features at the 5% level. About how many will pass? | 0 | 100 | 5 | 2,000, because the significance level only limits the errors in each single test | 1 | 5% of 2,000 is 100. Correct for the number of tests, or confirm on new data.

---
Judging columns alone has a second weakness. Two features can be useless **separately** and decisive **together**. This is an **interaction**:

```python
import pandas as pd
df = pd.DataFrame({"drug_a": [0, 0, 1, 1] * 50, "drug_b": [0, 1, 0, 1] * 50})
df["reaction"] = (df.drug_a == df.drug_b).astype(int)
print(df.groupby("drug_a").reaction.mean())
print(df.groupby("drug_b").reaction.mean())
print(df.pivot_table(index="drug_a", columns="drug_b", values="reaction"))
```

In this made-up example, each drug alone shows a rate of 50% with or without it, so a filter would drop both. Look at the pair, and the outcome is completely decided. Knowledge of the field is the best guide to which pairs to check; tree-based models find many of them by themselves.

```anim Two useless features that decide everything together
a = np.repeat([0, 1], 2); b = np.tile([0, 1], 2); r = (a == b).astype(int); t = pd.DataFrame({"drug_a": a, "drug_b": b, "reaction": r})
F("Four kinds of patients, equally common.", T("df"), P("df", t))
F("Without drug A: 1 and 0, so 50%. With it: 0 and 1, also 50%. Drug A looks useless.", T("groupby('drug_a').reaction.mean()"), P("df", t, hl=[(0, 2), (1, 2)]), P("by drug_a", pd.DataFrame({"rate": [.5, .5]}, index=["0", "1"])))
F("The same for drug B. A filter would now drop both.", T("groupby('drug_b').reaction.mean()"), P("df", t, hl=[(0, 2), (2, 2)]), P("by drug_b", pd.DataFrame({"rate": [.5, .5]}, index=["0", "1"])))
F("Look at the pair: the reaction happens exactly when A and B are equal.", T("pivot_table(index='drug_a', columns='drug_b')"), P("pair", pd.DataFrame([[1, 0], [0, 1]], index=["A = 0", "A = 1"], columns=["B = 0", "B = 1"]), mark=[(0, 0), (1, 1)]))
```

?check | Neither of two features relates to the outcome alone. Can they still be useful? | No, useless plus useless stays useless | Yes, if their combination matters | Only after both of them have been standardised to mean zero and standard deviation one | Only if they are copies | 1 | This is an interaction. Filters that judge one column at a time miss it.

---
drill | filters

=== models | Letting a model choose
A **wrapper** method tries sets of features with a real model and keeps what works. **Forward selection** starts with nothing and adds, at each step, the feature that improves the score most:

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
rng = np.random.default_rng(7)
names = ["visits", "visits_copy", "age", "noise1", "noise2", "noise3"]
visits, age = rng.normal(size=(2, 150))
X = np.column_stack([visits, visits + rng.normal(0, 0.3, 150), age, rng.normal(size=(150, 3))])
y = 2 * visits + age + rng.normal(size=150)
score = lambda cols: cross_val_score(LinearRegression(), X[:, cols], y, cv=5).mean()
chosen, best = [], 0
while len(chosen) < len(names):
    s, j = max((score(chosen + [j]), j) for j in range(len(names)) if j not in chosen)
    print(f"add {names[j]:12} R² {s:.3f}", "" if s > best + 0.005 else "<- too small a gain, stop")
    if s <= best + 0.005: break
    chosen, best = chosen + [j], s
print("chosen:", [names[j] for j in chosen])
```

`cross_val_score` splits the data into five parts, trains on four, scores on the fifth, and repeats. The score is therefore always on data the model has not seen.

Notice what happened to the copy. A filter would rank it second, because it correlates strongly with the outcome. Forward selection skips it, because **after** `visits` it adds nothing.

!def Forward selection | A search that starts with no features and repeatedly adds the one that improves the validated score most, until the gain becomes too small. Backward elimination starts with all of them and removes the least useful.

```anim Forward selection skips the copy
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
rng = np.random.default_rng(7); nm = ["visits", "visits_copy", "age", "noise1"]; v, g = rng.normal(size=(2, 150)); X = np.column_stack([v, v + rng.normal(0, .3, 150), g, rng.normal(size=(150, 3))])[:, :4]; y = 2 * v + g + rng.normal(size=150)
s = lambda c: round(cross_val_score(LinearRegression(), X[:, c], y, cv=5).mean(), 3)
one = [s([j]) for j in range(4)]; t = pd.DataFrame({"alone": one}, index=nm)
F("Step 1: score each feature alone. Visits and its copy are almost equally good.", T("score([j]) for every j"), P("R²", t, hl=[(0, 0), (1, 0)]))
F("Keep the best one.", T("chosen = ['visits']"), P("R²", t, mark=[(0, 0)]))
t["with visits"] = ["chosen"] + [s([0, j]) for j in range(1, 4)]
F("Step 2: score each remaining feature together with visits. The copy adds nothing now; age adds a lot.", T("score(chosen + [j])"), P("R²", t, hl=[(1, 1), (2, 1)]))
t["with both"] = ["chosen", s([0, 2, 1]), "chosen", s([0, 2, 3])]
F("Step 3: with visits and age chosen, nothing else helps. Stop.", T("gain below 0.005: stop"), P("R²", t, mark=[(0, 1), (2, 1), (2, 2), (0, 2)]))
```

?check | Why does forward selection skip a near-copy of a chosen feature? | It is banned from using correlated columns | Once the first is in, the copy adds nothing | The copy has a much lower correlation with the outcome than the feature that was chosen | It checks the names | 1 | Each candidate is judged by what it adds to the features already chosen.

---
**Lasso** builds the selection into the model. It is a linear regression with a penalty on the size of the weights, controlled by `alpha`. The special shape of this penalty pushes weak weights to **exactly zero**, so those features drop out:

```python
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(7)
names = ["visits", "age", "noise1", "noise2", "noise3"]
X = StandardScaler().fit_transform(rng.normal(size=(200, 5)))
y = 2 * X[:, 0] + 0.7 * X[:, 1] + rng.normal(size=200)
for alpha in [0.01, 0.2, 1.0]:
    w = Lasso(alpha=alpha).fit(X, y).coef_
    print(f"alpha {alpha:4}: {w.round(2)}  keeps {[n for n, c in zip(names, w) if c != 0]}")
```

With a small `alpha` almost everything stays. With a larger one the noise disappears, and with too large a one a real feature goes too. `LassoCV` chooses `alpha` by cross-validation.

Two warnings. **Standardise first**: the penalty punishes the size of a weight, and that depends on units. And lasso also **shrinks** the weights it keeps (visits had 2.0), so do not read them as effects.

!def Lasso | Linear regression with a penalty on the sum of the absolute weights. The penalty shrinks all weights and sets some to exactly zero, so fitting the model also selects features.

?check | Why must features be standardised before lasso? | Lasso cannot read decimals | The penalty depends on the weights' size, which depends on units | Standardising removes the correlation between the features, which lasso cannot handle | It makes every weight positive | 1 | The same feature in grams or kilograms would get a very different penalty.

---
Tree-based models such as random forests report a `feature_importances_` list. It is quick, but it favours columns with many different values, even random ones. **Permutation importance** is safer and works for any model: shuffle one column in **unseen** data and measure how much the score drops.

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
rng = np.random.default_rng(8)
names = ["visits", "age", "noise"]
X = rng.normal(size=(400, 3))
y = 2 * X[:, 0] + X[:, 1] + rng.normal(size=400)
model = RandomForestRegressor(n_estimators=40, random_state=0).fit(X[:300], y[:300])
result = permutation_importance(model, X[300:], y[300:], n_repeats=10, random_state=0)
print("R² on unseen rows:", round(model.score(X[300:], y[300:]), 2))
for n, m, s in zip(names, result.importances_mean, result.importances_std):
    print(f"{n:7} drop in R² when shuffled: {m:.2f} ± {s:.2f}")
```

!def Permutation importance | How much a trained model's score on unseen data drops when one feature's values are shuffled, which breaks its link with the outcome. A drop near zero means the model does not need the feature.

One trap remains: with two copies in the model, shuffling one does little harm, because the other still carries the information. Both then look unimportant. **Deal with redundancy before you read importances.**

?check | Two near-identical features both get a permutation importance near zero. Are both useless? | Yes, the model ignores them | Not necessarily: each covers for the other | Yes, because a shuffled column that matters always lowers the score by a large amount | The model is broken | 1 | Remove one of the twins and measure again. The other may turn out to be essential.

---
drill | models

=== honest | Choosing features honestly
**Leakage** means that a feature contains information you would not have at the moment of prediction. The model looks brilliant in testing and fails in use.

| Feature | Predicting | Why it leaks |
|---|---|---|
| `followup_call_result` | readmission | the call happens after discharge |
| `refund_amount` | whether an order is returned | refunds follow returns |
| `days_in_hospital` | length of stay | it is the outcome |
| `account_closed_date` | who will leave | filled in only for those who left |

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(9)
left = rng.random(500) < 0.2
df = pd.DataFrame({"tenure": rng.normal(24, 8, 500) - 4 * left, "calls": rng.poisson(2, 500) + left, "exit_survey_sent": left & (rng.random(500) < 0.95)})
print(df.corrwith(pd.Series(left)).abs().round(2).sort_values(ascending=False))
```

The survey is sent to people who leave. A correlation of nearly 1 is not a triumph, it is an **alarm**. For every strong feature ask: *on the day I must decide, would I already know this value?*

!def Leakage | Using information in training that will not be available when the model is used, such as a value recorded after the outcome. Results look excellent in testing and collapse in practice.

?check | One feature predicts the outcome with 99% accuracy. What do you do first? | Drop all the others and publish | Find out when and how it is recorded | Add more features of the same kind, because they are likely to be just as strong | Increase the sample size | 1 | A result that is too good usually means the feature is recorded after the outcome, or because of it.

---
The second trap is quieter. If you choose features on **all** the data and then test on part of the same data, the test rows have already helped to choose. Here every feature is pure noise, so an honest accuracy is 50%:

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(10)
X = rng.normal(size=(100, 2000))
y = np.repeat([0, 1], 50)
best = SelectKBest(f_classif, k=20).fit_transform(X, y)
wrong = cross_val_score(LogisticRegression(), best, y, cv=5).mean()
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
right = cross_val_score(pipe, X, y, cv=5).mean()
print(f"choose on all rows, then cross-validate: {wrong:.0%}")
print(f"choose inside each training part:        {right:.0%}")
```

The first number is an illusion created by the selection. Published studies have made this mistake. The cure is the **pipeline**: it repeats the selection inside every training part, so the test part never takes part in the choice.

```figure Where the selection happens decides whether the score is honest
fig, axs = plt.subplots(1, 2, figsize=(7, 2.7))
for ax, title, col, honest in ((axs[0], "Wrong: choose, then split", "#B42318", 0), (axs[1], "Right: split, then choose", "#1F8A4F", 1)):
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off"); ax.set_title(title, fontsize=10, color=col)
    if honest: ax.add_patch(plt.Rectangle((0.3, 3.9), 7, 1.4, color="#2F5BD3")); ax.add_patch(plt.Rectangle((7.5, 3.9), 2.2, 1.4, color="#C9CDD3")); ax.text(3.8, 4.6, "choose features and train", color="white", ha="center", va="center", fontsize=9); ax.text(8.6, 4.6, "test part", ha="center", va="center", fontsize=9); ax.text(5, 2.4, "The test part never sees the choice.\nRepeat for each of the five parts.", ha="center", va="center", fontsize=9)
    else: ax.add_patch(plt.Rectangle((0.3, 3.9), 9.4, 1.4, color="#2F5BD3")); ax.text(5, 4.6, "choose features on all rows", color="white", ha="center", va="center", fontsize=9); ax.add_patch(plt.Rectangle((0.3, 1.5), 7, 1.4, color="#8FA8E8")); ax.add_patch(plt.Rectangle((7.5, 1.5), 2.2, 1.4, color="#F3B4AD")); ax.text(3.8, 2.2, "train", ha="center", va="center", fontsize=9); ax.text(8.6, 2.2, "test part", ha="center", va="center", fontsize=9); ax.text(5, .6, "The test part already helped to choose.", ha="center", va="center", fontsize=9)
```

?check | Features were chosen using all rows, and then the model was cross-validated. What is wrong with the score? | It is too low | It is too optimistic, since test rows helped to choose | Nothing, because cross-validation always gives an honest score, whatever was done before it | It cannot be computed | 1 | Selection is part of training. It must be repeated inside each training part.

---
Finally, check that the choice is **stable**. Repeat the selection on random resamples of the rows and count how often each feature is picked:

```python
import numpy as np
from sklearn.linear_model import Lasso
rng = np.random.default_rng(11)
names = ["visits", "age", "weak", "noise1", "noise2", "noise3"]
X = rng.normal(size=(120, 6))
y = 2 * X[:, 0] + X[:, 1] + 0.25 * X[:, 2] + rng.normal(size=120)
picked = np.zeros(6)
for _ in range(200):
    rows = rng.integers(0, 120, 120)                 # a bootstrap resample
    picked += Lasso(alpha=0.2).fit(X[rows], y[rows]).coef_ != 0
for n, share in zip(names, picked / 200):
    print(f"{n:7} picked in {share:.0%} of resamples")
```

Features picked nearly always are safe to report. The weak one has a real but small effect, and is picked in only about one resample in six: selection misses small effects. Features picked around half of the time are "maybe", and you should say so. And whatever you find, it is an **association**: a feature that predicts readmission is not proven to cause it. Causes need the methods of lessons 14 and 17.

?check | A feature is chosen in 45% of resamples. How should you report it? | As one of the key drivers | As uncertain: the choice depends on which patients are in the sample | As useless, since anything that is chosen in fewer than half of the resamples is noise | Not at all | 1 | An unstable choice means that the data cannot settle the question. Say that.

---
drill | honest

=== mistakes | Mistakes to watch for
- **Using everything because it is there.** Extra columns fit noise and cost money.
- **Dropping a feature because its correlation is low.** It may be curved, or matter only with another.
- **Trusting rates from tiny groups.** Show counts and shrink towards the average.
- **Removing every feature with a high VIF at once.** Remove the worst, then compute again.
- **Reading single weights when features overlap.** Only their sum is reliable.
- **Reading importances with copies in the model.** Each one hides the other.
- **Celebrating a near-perfect feature.** Check when it is recorded.
- **Choosing features on all the data before testing.** Put the choice in a pipeline.
- **Calling a predictor a cause.** Selection finds associations.

=== summary | Summary
| Idea | Remember |
|---|---|
| more features | always better on seen data, often worse on new data |
| SMD | difference of group means divided by the spread |
| category rates | show counts; shrink small groups |
| mutual information | finds curved relations too; no direction |
| redundancy | correlation for pairs, VIF = 1 / (1 − R²) for groups |
| filters | fast, one column at a time; miss interactions |
| forward selection | adds what helps most, given what is already in |
| lasso | sets weak weights to exactly zero; standardise first |
| permutation importance | drop in score on unseen data after shuffling |
| honest selection | no leakage; choose inside each training part; check stability |

**Interview questions.** *How do you choose features for a model?* Remove unusable and leaking ones, look at each against the outcome, handle redundancy, then let a validated method choose, inside cross-validation. *What is multicollinearity and why does it matter?* Features that predict each other. Predictions survive, but individual weights become unstable. *Your model has 99% accuracy. What do you check?* Leakage first, then whether one class makes up 99% of the data. *Filter, wrapper or embedded?* A quick score per column, a search with a real model, or selection during fitting, as in lasso. *Why is choosing features before cross-validation wrong?* The test rows influenced the choice, so the score is too optimistic.

=== exam | Feature selection exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a feature report for a readmission model
Write the functions that turn a raw patient table into a clean list of features. `df` is a pandas DataFrame with numeric columns, and `y` is a list of 0 and 1, one per row.

1. `useless(df)`: the sorted list of columns that are constant (at most one different value, ignoring missing ones) or have **more than half** of their values missing.
2. `strength(df, y)`: a dictionary from column to the absolute standardised mean difference, |mean of group 1 − mean of group 0| ÷ √((var₁ + var₀) / 2), with ddof=1, rounded to 3.
3. `suspicious(scores, limit=3.0)`: the sorted list of columns whose strength is above the limit. They may leak the answer.
4. `drop_twins(df, scores, limit=0.9)`: go through the columns from strongest to weakest (ties by name) and keep a column only if its absolute correlation with **every column kept so far** is at most the limit. Return the kept columns in that order.
5. `report(df, y)`: put it together. Remove the useless columns, score the rest, remove the suspicious ones, then remove twins. Return a dictionary with the keys `"useless"`, `"suspicious"` and `"keep"`.

project | featurereport
