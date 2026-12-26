=== why | Looking before you leap
An online shop's delivery times got worse last month: the average went from 2.4 to 3.1 days. The operations manager is ready to hire a second courier company. Before signing, an analyst spends an afternoon just *looking* at the delivery data: how the times are spread, which orders are slow, and where they go.

She finds that 95% of orders still arrive in 1 to 3 days, as before. The average rose because of 180 orders to one new region in the mountains, which take 9 to 14 days. A second courier in the city would not have helped at all; a regional partner would.

That afternoon is **exploratory data analysis** (EDA): getting to know a dataset, its shape, its oddities and its patterns, before testing or modelling anything. John Tukey, who named it in 1977, compared it to detective work: you look for clues before you try to prove anything.

!def Exploratory data analysis (EDA) | Looking at data with summaries and charts to understand its structure, spot problems and find patterns worth testing, before any formal test or model. It produces questions and hypotheses, not final answers.

```python
city = [1, 2, 2, 3, 2, 1, 3, 2, 2, 3] * 18
mountain = [9, 12, 14, 11, 10, 13] * 3
all_orders = city + mountain
mean = lambda xs: sum(xs) / len(xs)
print("city orders:", len(city), "average", round(mean(city), 2))
print("mountain orders:", len(mountain), "average", round(mean(mountain), 2))
print("all orders average:", round(mean(all_orders), 2))
```

?check | What did the analyst's afternoon of exploring reveal? | The courier company had become slower everywhere | A few slow orders to one region raised the average | The average had been computed wrongly in the monthly report for the manager | Customers had started ordering bigger items | 1 | Most orders were as fast as before. A small group of very slow orders to a new region pulled the average up.

---
EDA follows a rough order, from one column at a time to combinations:

| Stage | Questions | Tools |
|---|---|---|
| first look | how big, which columns, what types, anything obviously broken? | `shape`, `dtypes`, `head`, `describe` |
| one variable | what is typical, how spread out, any odd values? | histograms, quantiles, `value_counts` |
| outliers | which values are extreme, and are they errors or real? | IQR rule, z-scores, domain limits |
| two variables | do two columns move together, or differ by group? | scatter, correlation, `groupby`, `crosstab` |
| segments | where exactly does a pattern live? | drilling down, contributions to a change |

Every stage ends with notes: things that look wrong (for the quality report), and patterns that might matter (for the analysis). EDA is cheap; skipping it is expensive.

?check | What should EDA produce? | A final answer for the manager to act on | Questions, hypotheses and a list of data problems | A trained model ready for production | A dashboard with every possible chart, one for each column of the table | 1 | EDA finds what is worth testing and what is broken. Final answers come from the analysis that follows.

=== first | The first look
The first ten minutes with any table follow the same routine. Run it every time, even when someone tells you the data is clean.

```python
import pandas as pd
d = pd.DataFrame({
    "order": [1, 2, 3, 4, 5, 6, 7, 8],
    "region": ["city", "city", "north", "city", "mountain", "city", "north", "city"],
    "days": [2, 1, 3, 2, 12, 3, 2, 2],
    "value": [40, 25, 60, 35, 80, 30, 55, 45],
    "paid": ["card", "cash", "card", "card", "card", "cash", "card", "card"],
})
print(d.shape)
print(d.dtypes)
print(d.head(3))
print(d.describe())
```

`shape` tells you the size, `dtypes` whether numbers were read as numbers, `head` what a row looks like, and `describe` the count, mean, spread and range of every numeric column in one table.

!def describe() | A pandas method that summarises each numeric column: count of non-missing values, mean, standard deviation, minimum, the 25th, 50th (median) and 75th percentiles, and maximum. Reading it is the fastest way to spot impossible values.

?check | `describe()` shows a maximum of 1,200 for a column of delivery days. What is the first thing to do? | Report that some deliveries take years, and add it to the monthly summary | Look at those rows, it is probably an error | Delete the column from the data | Use the median and ignore it | 1 | A delivery of 1,200 days is almost certainly a typing or system error. Look at the rows before deciding what to do.

---
Read `describe()` like a checklist:

- **count** lower than the number of rows? That column has missing values.
- **min and max** possible in the real world? Negative prices, ages of 200 and dates in 1900 show up here first.
- **mean far from the 50% value (the median)?** The column is skewed or has extreme values.
- **std of 0?** Every value is the same; the column carries no information.

For text columns, `value_counts()` does the same job: which categories exist, how often, and whether there are near-duplicates such as "Card" and "card".

```python
import pandas as pd
paid = pd.Series(["card", "cash", "Card", "card", "card ", "cash", "card", "wallet"])
print(paid.value_counts())
print(paid.str.strip().str.lower().value_counts(normalize=True).round(2))
```

`normalize=True` turns counts into shares, which are easier to compare across tables of different sizes.

?check | `describe()` shows mean 410 and median 85 for order value. What does that suggest? | The data has no outliers | A few very large orders pull the mean up | The median has been computed wrongly, so recompute it by hand to check | Most orders are worth about 410 | 1 | When the mean is far above the median, a few large values are pulling it up: the distribution is right-skewed.

---
drill | first

=== univariate | One variable at a time
Every numeric column has a **distribution**: how its values are spread. Before you summarise it with one number, look at its shape. Four questions describe it:

| Question | Measures |
|---|---|
| where is the middle? | mean, median |
| how spread out is it? | standard deviation, interquartile range (IQR), range |
| is it symmetric? | skew: mean vs median, the shape of the histogram |
| anything odd? | gaps, spikes at round numbers, values that are impossible |

```figure A right-skewed distribution: the mean is pulled towards the long tail
rng = np.random.default_rng(4)
x = np.concatenate([rng.gamma(2.2, 1.0, 1800) + 0.5, rng.uniform(8, 14, 90)])
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.hist(x, bins=40, color="#2F5BD3", alpha=.85)
ax.axvline(np.median(x), color="#0E7C4A", lw=2, label=f"median {np.median(x):.1f} days")
ax.axvline(x.mean(), color="#B42318", lw=2, ls="--", label=f"mean {x.mean():.1f} days")
ax.set_xlabel("delivery time (days)"); ax.set_ylabel("orders"); ax.set_title("Delivery times, 1,890 orders")
ax.legend(frameon=False)
```

Most deliveries take 1 to 4 days, but a long tail of slow ones stretches to the right. The mean sits to the right of the median because the tail pulls it. For skewed data like this, the **median** describes a typical order better, and the mean tells you about the total.

!def Skewed distribution | A distribution with a long tail on one side. In a right-skewed one (incomes, delivery times, hospital stays) a few large values pull the mean above the median.

?check | Hospital stays are mostly 2 to 4 days, with a few patients staying 60. Which is the better "typical stay"? | The mean, because it uses every value | The median, because the tail pulls the mean | The maximum, because it is the worst case and patients plan for the worst | The mode, because it is always best | 1 | A long right tail pulls the mean up. The median is the stay of the middle patient and is not moved by a few very long stays.

---
**Quantiles** describe a distribution in more detail than mean and median. The 25th percentile (Q1) has a quarter of values below it, the 75th (Q3) three quarters. The distance between them, the **interquartile range** (IQR), is the spread of the middle half of the data, and like the median, it ignores the extremes.

```python
import pandas as pd
days = pd.Series([1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 12, 14])
q1, med, q3 = days.quantile([0.25, 0.5, 0.75])
print("Q1:", q1, " median:", med, " Q3:", q3, " IQR:", q3 - q1)
print("p90:", round(days.quantile(0.9), 1), " p95:", round(days.quantile(0.95), 1))
print("std:", round(days.std(), 2), "<- pulled up by 12 and 14")
```

The standard deviation is 4.1, much bigger than the IQR of 2.25, because two slow orders inflate it. When a report promises "95% of orders within 5 days", it is talking about the 95th percentile, not the mean.

```anim Quartiles split sorted data into four equal parts
import numpy as np
x = np.array([1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 12, 14])
q1, q2, q3 = np.quantile(x, [0.25, 0.5, 0.75])
F("Twelve delivery times, sorted from fastest to slowest.", T("days.sort_values()"), P("days", x))
F(f"The median is the middle: halfway between the 6th and 7th values, {q2}.", T("days.quantile(0.5)"), P("days", x, hl=[(5,), (6,)]), O("→"), P("median", q2, hl=True))
F(f"Q1 = {q1} has a quarter of the values below it; Q3 = {q3} has three quarters below.", T("days.quantile([0.25, 0.75])"), P("days", x, hl=[(2,), (3,), (8,)]), O("→"), P("Q1", q1, mark=True), P("Q3", q3, mark=True))
F(f"IQR = Q3 - Q1 = {q3 - q1}: the spread of the middle half. The 12 and 14 do not move it.", T("q3 - q1"), P("days", x, mark=[(i,) for i in range(3, 9)], ghost=[(10,), (11,)]), O("→"), P("IQR", q3 - q1, mark=True))
```

?check | Why is the IQR often preferred to the standard deviation for delivery times? | It is easier to compute by hand and to explain to people without statistics | It is not inflated by a few extreme values | It is always larger than the std | It uses every value in the data | 1 | The IQR depends only on the middle half of the data, so a few very slow deliveries do not change it.

---
For categories, the distribution is simply how often each value appears. Look for categories that are very rare (they may be typing errors or need grouping) and for one category that dominates (comparisons across the others will rest on few rows).

```python
import pandas as pd
region = pd.Series(["city"] * 70 + ["north"] * 18 + ["south"] * 9 + ["mountain"] * 2 + ["citty"])
share = region.value_counts(normalize=True)
print(share.round(3))
rare = share[share < 0.05].index.tolist()
print("rare categories to check:", rare)
```

"citty" is a typo; "mountain" is real but has only two orders, so any average for it is unreliable. Both are worth a note.

?check | A category appears in only 2 of 1,000 rows. What should you do? | Report its average as reliable as any other | Check whether it is a typo, and treat its numbers with care | Delete it, since rare categories are always errors made when data is typed in | Give it more weight so it counts as much as the others | 1 | A rare category may be a typo or a real but small group. Either way, an average from two rows is not reliable.

---
drill | univariate

=== outliers | Outliers: errors or the story?
An **outlier** is a value far from the rest. It might be an error (a misplaced decimal point), or the most important row in the data (the fraud, the epidemic, the mountain region). EDA finds them; judgement decides what they are.

!def Outlier | A value unusually far from the others. Common rules flag values more than 1.5 IQR outside the quartiles, or more than 3 standard deviations from the mean. A flagged value must be checked, not automatically removed.

The **IQR rule** (Tukey's fences) flags values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR. Because it uses quartiles, the outliers themselves do not distort the fences.

```python
import pandas as pd
days = pd.Series([1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 12, 14])
q1, q3 = days.quantile([0.25, 0.75])
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print("fences:", low, "to", high)
print("outliers:", days[(days < low) | (days > high)].tolist())
```

```anim Tukey's fences flag outliers
import numpy as np
x = np.array([1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 12, 14])
q1, q3 = np.quantile(x, [0.25, 0.75]); iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
F(f"Start from the quartiles: Q1 = {q1}, Q3 = {q3}, IQR = {iqr}.", T("q1, q3 = days.quantile([0.25, 0.75])"), P("days", x), P("IQR", iqr, hl=True))
F(f"Lower fence: Q1 − 1.5 × IQR = {q1} − {1.5 * iqr} = {lo}.", T("low = q1 - 1.5 * iqr"), P("low", lo, hl=True))
F(f"Upper fence: Q3 + 1.5 × IQR = {q3} + {1.5 * iqr} = {hi}.", T("high = q3 + 1.5 * iqr"), P("low", lo), P("high", hi, hl=True))
F("Values outside the fences are flagged: 12 and 14. They are candidates to check, not rows to delete.", T("days[(days < low) | (days > high)]"), P("days", x, mark=[(10,), (11,)]))
```

?check | Q1 is 20, Q3 is 40. Above which value does the IQR rule flag outliers? | 60 | 70 | 80 | 45 | 1 | IQR = 40 − 20 = 20; the upper fence is 40 + 1.5 × 20 = 70.

---
The **z-score** measures how many standard deviations a value is from the mean: z = (x − mean) / std. Values with |z| > 3 are often flagged. It works well for roughly bell-shaped data, but the outliers inflate the standard deviation they are measured with, so in small or skewed samples they can hide themselves.

```python
import pandas as pd
x = pd.Series([50, 52, 49, 51, 48, 53, 50, 47, 52, 51, 49, 50, 48, 52, 51, 50, 49, 53, 50, 95])
z = (x - x.mean()) / x.std()
print("z of 95:", round(z.iloc[-1], 2))
small = pd.Series([50, 52, 49, 95])
print("same value in a sample of 4:", round(((small - small.mean()) / small.std()).iloc[-1], 2))
```

In 20 values, 95 has a z of about 4.2. In a sample of only four, the same 95 has a z of 1.5, because it pulls the mean and std towards itself. Use the IQR rule for small or skewed data.

!def z-score | How many standard deviations a value lies from the mean: (x − mean) / std. A z of 2 means two standard deviations above the mean.

?check | Why can z-scores miss outliers in small samples? | They only work with whole numbers | The outlier inflates the std it is measured with | They ignore values above the mean | Small samples cannot have outliers, because there are too few values to compare | 1 | An extreme value pulls the mean and the standard deviation towards itself, so its own z-score shrinks.

---
Once a value is flagged, ask **where it came from**, in this order:

1. **Impossible?** (a negative weight, a birth date in the future): an error. Fix from the source or set to missing, and log it.
2. **Possible but suspicious?** (a 300 kg patient, an order of 10,000 units): check the source system or ask someone who knows.
3. **Real?** Keep it. Then decide whether your question is about typical cases (use the median, or analyse it separately) or about totals (it matters most of all).

```python
import pandas as pd
o = pd.DataFrame({"order": [1, 2, 3, 4, 5], "units": [2, 1, 10000, 3, -4]})
def classify(u):
    if u < 0: return "impossible: fix or set missing"
    if u > 500: return "suspicious: check the source"
    return "fine"
o["status"] = o["units"].apply(classify)
print(o)
```

?check | A hospital's data shows one patient stayed 210 days. It is possible. What do you do? | Delete the row, since it is an outlier | Check the source; if real, keep it and report it | Replace it with the median stay | Cap it at the 99th percentile without telling anyone | 1 | Long stays are rare but real, and they drive costs. Confirm the value, keep it, and decide how to present it for your question.

---
drill | outliers

=== bivariate | Two variables together
Most questions are about relationships: do bigger orders take longer to deliver? Do card payers spend more? Is no-show rate different by booking channel? The tool depends on the kinds of variable:

| Variables | Look with | Summarise with |
|---|---|---|
| number and number | scatter plot | correlation |
| category and number | box plot or bar of means | `groupby` mean, median, quantiles |
| category and category | stacked bars | `pd.crosstab`, with shares |

**Correlation** measures how closely two numeric variables move together in a straight line, from −1 (perfectly opposite) through 0 (no straight-line link) to +1 (perfectly together).

```python
import pandas as pd
d = pd.DataFrame({"distance_km": [2, 5, 8, 12, 15, 20, 25, 30], "days": [1, 1, 2, 2, 3, 3, 4, 5],
                  "value": [40, 90, 35, 60, 20, 75, 50, 30]})
print(d.corr().round(2))
```

Distance and days have a correlation of 0.98: farther orders take longer. Value and days have a weak negative correlation (−0.41), which in only eight orders could easily be chance.

!def Correlation (Pearson) | A number from −1 to +1 that measures how well two numeric variables follow a straight line together. 0 means no straight-line relationship, which is not the same as no relationship at all.

```figure Correlation describes straight-line patterns, and misses others
rng = np.random.default_rng(2)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
x = rng.uniform(0, 10, 80)
sets = [(x, 2 * x + rng.normal(0, 2, 80), "strong, positive"), (x, rng.normal(10, 4, 80), "none"), (x, (x - 5) ** 2 + rng.normal(0, 1.5, 80), "curved")]
for ax, (a, b, t) in zip(axs, sets):
    ax.scatter(a, b, s=10, color="#2F5BD3", alpha=.75)
    ax.set_title(f"{t}: r = {np.corrcoef(a, b)[0, 1]:.2f}", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
```

The right-hand panel has a strong pattern, a U shape, but a correlation near 0. Always look at the scatter plot before trusting a correlation.

?check | Two variables have a correlation of 0.02. What can you conclude? | They are completely unrelated, so one tells you nothing at all about the other | There is no straight-line relationship; look at a scatter plot | One variable causes the other | The data must contain errors | 1 | A correlation near 0 only rules out a straight-line pattern. A curve, like a U shape, can still be strong.

---
For a category and a number, compare the distribution of the number **within each category**. Use the median and quantiles, not only the mean, and always show how many rows each group has.

```python
import pandas as pd
d = pd.DataFrame({"region": ["city", "city", "north", "city", "mountain", "city", "north", "city", "mountain", "north"],
                  "days": [2, 1, 3, 2, 12, 3, 2, 2, 9, 4]})
summary = d.groupby("region")["days"].agg(n="size", median="median", mean="mean", p90=lambda s: s.quantile(0.9))
print(summary.round(1).sort_values("median"))
```

Mountain orders take far longer, but there are only two of them. The `n` column stops you from over-trusting that group.

?check | Why show the number of rows next to each group's average? | So the table has more columns | Averages from few rows are unreliable | pandas needs it to compute the mean | It makes the average more accurate, because pandas corrects it for the size | 1 | An average from 2 rows can swing wildly by chance. Showing n tells the reader how much to trust each one.

---
For two categories, `pd.crosstab` counts every combination. Counts are hard to compare when groups differ in size, so use `normalize="index"` to get shares **within each row**:

```python
import pandas as pd
a = pd.DataFrame({"booked": ["online", "phone", "online", "online", "phone", "walk-in", "online", "phone", "phone", "walk-in"],
                  "showed": ["yes", "no", "yes", "yes", "yes", "yes", "no", "no", "no", "yes"]})
print(pd.crosstab(a["booked"], a["showed"]))
print(pd.crosstab(a["booked"], a["showed"], normalize="index").round(2))
```

```anim crosstab, then shares within each row
import pandas as pd
a = pd.DataFrame({"booked": ["online", "phone", "online", "online", "phone", "walk-in", "online", "phone", "phone", "walk-in"], "showed": ["yes", "no", "yes", "yes", "yes", "yes", "no", "no", "no", "yes"]})
ct = pd.crosstab(a["booked"], a["showed"]); sh = pd.crosstab(a["booked"], a["showed"], normalize="index").round(2)
F("Ten appointments: how they were booked and whether the patient came.", T("a"), P("a", a))
F("crosstab counts each combination. Phone has 3 no-shows out of 4.", T("pd.crosstab(a['booked'], a['showed'])"), P("counts", ct, hl=[(1, 0), (1, 1)]))
F("normalize='index' divides each row by its total. Now groups of different sizes can be compared: phone no-shows 0.75, online 0.25.", T("pd.crosstab(..., normalize='index')"), P("shares", sh, mark=[(0, 0), (1, 0)]))
```

?check | In `pd.crosstab(a, b, normalize="index")`, what adds up to 1? | Each column | Each row | The whole table | Nothing: it shows counts | 1 | normalize="index" divides each row by its own total, so each row's shares add up to 1.

---
drill | bivariate

=== segments | Where does the pattern live?
The most useful EDA question is often: **which part of the data is responsible?** Overall numbers average over very different groups, so a change in the total usually comes from a few segments. Breaking the total down by one column at a time, and then drilling into the group that stands out, is called **drilling down**.

```python
import pandas as pd
d = pd.DataFrame({"month": ["May"] * 4 + ["Jun"] * 4,
                  "region": ["city", "north", "south", "mountain"] * 2,
                  "late": [40, 12, 8, 0, 42, 13, 9, 150],
                  "orders": [2000, 500, 400, 0, 2050, 520, 410, 180]})
pivot = d.pivot_table(index="region", columns="month", values="late", aggfunc="sum")
pivot["change"] = pivot["Jun"] - pivot["May"]
print(pivot.sort_values("change", ascending=False))
```

Late orders rose by 154 from May to June, and 150 of that rise comes from one region. Each segment's share of the change, its **contribution**, tells you where to look:

```python
import pandas as pd
change = pd.Series({"city": 2, "north": 1, "south": 1, "mountain": 150})
print((change / change.sum()).round(3).sort_values(ascending=False))
```

!def Contribution to change | How much of a total change comes from each segment: the segment's change divided by the total change. Contributions add up to 1 (100%) and show where a movement in a total really came from.

```anim Which segment drove the change?
import pandas as pd
t = pd.DataFrame({"May": [40, 12, 8, 0], "Jun": [42, 13, 9, 150]}, index=["city", "north", "south", "mountain"])
c = t.assign(change=t["Jun"] - t["May"])
s = c.assign(share=(c["change"] / c["change"].sum()).round(3))
F("Late orders per region in May and June. The total rose from 60 to 214.", T("late orders by region"), P("late", t))
F("Change per region: June minus May. Mountain rose by 150, the others by 1 or 2.", T("t['Jun'] - t['May']"), P("late", c, hl=[(3, 2)]))
F("Share of the total change of 154: mountain explains 97%. That is where to look.", T("change / change.sum()"), P("late", s, mark=[(3, 3)]))
```

?check | Total complaints rose by 200. Region A rose by 20, B by 170, C by 10. What is B's contribution? | 0.17 | 0.85 | 0.10 | 1.70 | 1 | B's change divided by the total change: 170 / 200 = 0.85, so B explains 85% of the rise.

---
Counts and rates tell different stories when segments differ in size. The mountain region is small but its **rate** of late orders is very high; the city is big, so even a small rise in its rate adds many late orders. Look at both:

```python
import pandas as pd
d = pd.DataFrame({"region": ["city", "north", "south", "mountain"], "late": [42, 13, 9, 150], "orders": [2050, 520, 410, 180]})
d["rate"] = (d["late"] / d["orders"]).round(3)
d["share_of_late"] = (d["late"] / d["late"].sum()).round(3)
print(d.sort_values("rate", ascending=False))
```

70% of June's late orders went to the mountains, where 83% of orders were late. Either number alone is a fact; together they make the story.

?check | A small region has a very high late rate but few orders. What should a report show? | Only the rate, since rates are always better | Both its rate and its share of all late orders | Only the count, since counts are what customers feel | Nothing, because small regions do not matter | 1 | The rate says how bad it is there; the share says how much it matters to the total. Show both.

---
A good habit when drilling down is the **Pareto view**: sort segments by their contribution and see how few of them explain most of the total. Often a fifth of the products, customers or causes explain most of the effect.

```python
import pandas as pd
causes = pd.Series({"address wrong": 520, "courier late": 310, "item out of stock": 90,
                    "weather": 45, "customer away": 25, "other": 10})
share = (causes.sort_values(ascending=False) / causes.sum()).round(3)
print(share.cumsum().round(3))
```

Two of the six causes explain 83% of late deliveries. Fixing addresses first is the obvious recommendation.

?check | Sorted causes have cumulative shares 0.52, 0.83, 0.92, 0.96, 0.99, 1.0. What do the first two causes explain? | 52% of the problem | 83% of the problem | 135% of the problem | 31% of the problem | 1 | The cumulative share after two causes is 0.83, so together they explain 83%.

---
drill | segments

=== mistakes | Mistakes to watch for
- **Skipping the first look.** Run shape, dtypes, head, describe and value_counts on every new table.
- **Summarising before looking at the shape.** Check for skew and tails; use the median and quantiles for skewed data.
- **Deleting outliers automatically.** Flag them, check where they came from, and keep the real ones.
- **Trusting z-scores in small or skewed samples.** Extreme values hide themselves; use the IQR rule.
- **Trusting a correlation without a scatter plot.** It only measures straight lines.
- **Comparing group averages without n.** Small groups swing by chance.
- **Comparing counts across groups of different sizes.** Use shares within groups (`normalize="index"`).
- **Stopping at the total.** Break changes down by segment and find the contribution of each.

=== summary | Summary
| Idea | Remember |
|---|---|
| EDA | look before you test or model; it produces questions and problems |
| first look | shape, dtypes, head, describe, value_counts |
| skew | mean pulled towards the tail; use the median and quantiles |
| IQR | Q3 − Q1, the spread of the middle half |
| Tukey's fences | outliers below Q1 − 1.5 IQR or above Q3 + 1.5 IQR |
| z-score | (x − mean) / std; unreliable in small or skewed samples |
| correlation | −1 to +1, straight lines only; always plot |
| crosstab | counts of combinations; normalize="index" for shares within rows |
| contribution | segment change / total change; find where a change came from |

**Interview questions.** *How do you start with a new dataset?* Shape, types, a few rows, describe and value counts, missing values per column, then distributions one column at a time, then relationships, writing down problems and questions as I go. *How do you handle outliers?* Flag them with the IQR rule or domain limits, check whether each is impossible, suspicious or real, fix or set errors to missing with a log, keep real values and choose summaries that suit the question. *A metric moved. How do you find out why?* Break the change down by segment, compute each segment's contribution, and drill into the segments that explain most of it, comparing counts and rates.

=== exam | Exploratory data analysis exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: why did deliveries get slower?
You have last month's and this month's delivery records as two lists of dictionaries such as `{"order": 7, "region": "mountain", "days": 12}`. Write the functions of a short EDA that finds where the slowdown came from.

1. `quartiles(xs)`: a tuple `(q1, median, q3)` of a list of numbers, using `statistics.quantiles(xs, n=4, method="inclusive")`, each rounded to 2.
2. `outliers(xs)`: the sorted list of values outside Tukey's fences, Q1 − 1.5 × IQR and Q3 + 1.5 × IQR, using the quartiles above.
3. `median_by(rows, key)`: a dictionary from each value of `key` to the median `days` of its rows.
4. `late_counts(rows, limit)`: a dictionary from region to the number of its orders with `days` greater than `limit`.
5. `contributions(before, after, limit)`: a dictionary from region to its share of the change in late orders (late counts after minus before, divided by the total change), rounded to 3. Use every region that appears in either month; a region missing from a month has 0 late orders there.

project | eda
