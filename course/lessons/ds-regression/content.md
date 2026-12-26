=== why | What is each kilometre worth?
A letting agency manages 200 flats. The director looks at a chart and says: "Flats further from the centre are only a little cheaper. About 10 euros a month for each kilometre. So distance hardly matters." An analyst looks at the same data and says: "Each extra kilometre costs about 36 euros a month." Both used the same 200 flats, and both did the arithmetic correctly.

```python
import numpy as np
rng = np.random.default_rng(11)
n = 200
dist = rng.uniform(1, 15, n).round(1)
size = (40 + 3 * dist + rng.normal(0, 12, n)).round()
rent = (300 + 9 * size - 35 * dist + rng.normal(0, 70, n)).round()

one = np.column_stack([np.ones(n), dist])
two = np.column_stack([np.ones(n), dist, size])
b_one = np.linalg.lstsq(one, rent, rcond=None)[0]
b_two = np.linalg.lstsq(two, rent, rcond=None)[0]
print("distance only:     ", b_one[1].round(1), "euros per km")
print("distance and size: ", b_two[1].round(1), "euros per km")
```

The explanation is that flats far from the centre are also **bigger**. The director compared small central flats with large outer ones, so the extra space hid most of the price of distance. The analyst compared flats **of the same size**.

The data here is invented, so we know the truth: the code takes off exactly 35 euros per kilometre. The second answer is the one that finds it.

That is the job of **regression analysis**: to say how much an outcome changes with one factor while others are held still, and how sure you can be. In this lesson the goal is to *explain*, not only to predict.

!def Regression analysis | A method that describes how a numeric outcome changes with one or more other columns. It gives each column a coefficient: the expected change in the outcome for one more unit of that column, with the other columns in the model held constant.

?check | Why did the two analyses of the same flats give different answers? | One of them made an arithmetic mistake | Distant flats are bigger, and only one analysis allowed for that | The second analysis used many more flats | Regression gives a different random answer on every run, so results can never be compared | 1 | Size and distance move together. Without size in the model, the coefficient of distance mixes the price of distance with the price of extra space.

=== line | One line: slope, residuals and R²
Start with one factor. A courier company notes the distance of five deliveries in kilometres and the time in minutes. A straight line describes them with two numbers:

minutes = **intercept** + **slope** × kilometres

- The **slope** says how many extra minutes come with one extra kilometre.
- The **intercept** says what the line gives at zero kilometres: here, time spent parking and handing over.

```python
import numpy as np
km = np.array([1, 2, 3, 4, 5])
minutes = np.array([14, 17, 19, 24, 26])
slope, intercept = np.polyfit(km, minutes, 1)
print("slope:", round(slope, 2), " intercept:", round(intercept, 2))
print("expected for 4 km:", round(intercept + slope * 4, 1))
```

Say it in a full sentence with units: "Each extra kilometre comes with about 3.1 more minutes." A slope without units means nothing.

!def Slope (coefficient) | The expected change in the outcome when a column goes up by one unit. Its unit is the outcome's unit per unit of the column, for example minutes per kilometre.

?check | A line gives minutes = 10.7 + 3.1 × km. What does 3.1 mean? | Every delivery takes 3.1 minutes | Each extra kilometre comes with about 3.1 more minutes | Deliveries cover 3.1 km a minute | The line is correct for 3.1% of all the deliveries that the company has made so far | 1 | The slope is the change in the outcome for one more unit of the column.

---
Where do 3.1 and 10.7 come from? For each point, the **residual** is the real value minus the value on the line. The best line is the one with the smallest sum of **squared** residuals. This is called **least squares**.

For one column there is a short formula:

- slope = Σ (x − x̄)(y − ȳ) / Σ (x − x̄)²
- intercept = ȳ − slope × x̄

```anim Finding the slope by hand
x = np.array([1, 2, 3, 4, 5]); y = np.array([14, 17, 19, 24, 26]); dx = x - x.mean(); dy = y - y.mean()
F("Five deliveries: kilometres and minutes.", T("km, minutes"), P("km", x), P("minutes", y))
F("Subtract each mean: 3 km and 20 minutes. Now we see who is above and below average.", T("dx = km - km.mean();  dy = minutes - minutes.mean()"), P("dx", dx), P("dy", dy))
F("Multiply the pairs. A long trip that took long gives a positive product. The sum is 31.", T("(dx * dy).sum()"), P("dx × dy", dx * dy, hl=np.ones(5, bool)), O("→"), P("sum", (dx * dy).sum(), hl=True))
F("Square dx and add: 10. This measures how spread out the distances are.", T("(dx ** 2).sum()"), P("dx²", dx ** 2), O("→"), P("sum", (dx ** 2).sum(), hl=True))
F("Divide: 31 / 10 = 3.1 minutes per kilometre. Intercept: 20 − 3.1 × 3 = 10.7.", T("slope = 31 / 10"), P("slope", 3.1, mark=True), P("intercept", 10.7, mark=True))
```

!def Residual | The real value minus the value the model gives for that row. A positive residual means the real value was higher than expected.

?check | A 4 km delivery took 24 minutes. The line gives 23.1. What is the residual? | −0.9 minutes | +0.9 minutes | 23.1 minutes | 47.1 minutes, because the real value and the expected value are added together | 1 | Residual = real − expected = 24 − 23.1 = +0.9. It took a little longer than expected.

---
How well does the line fit? Compare two totals:

- **SST**: squared distances from the plain average. This is what you would miss by if you always guessed the mean.
- **SSE**: squared residuals. This is what you still miss by with the line.

**R²** = 1 − SSE / SST. It is the share of the variation in the outcome that goes along with the columns in the model.

```python
import numpy as np
km = np.array([1, 2, 3, 4, 5])
minutes = np.array([14, 17, 19, 24, 26])
slope, intercept = np.polyfit(km, minutes, 1)
expected = intercept + slope * km
sse = ((minutes - expected) ** 2).sum()
sst = ((minutes - minutes.mean()) ** 2).sum()
print("SSE:", round(sse, 2), " SST:", round(sst, 2), " R2:", round(1 - sse / sst, 3))
print("typical miss:", round((sse / (len(km) - 2)) ** 0.5, 2), "minutes")
```

The **residual standard error**, √(SSE / (n − number of coefficients)), is often more useful to a manager than R², because it is in real units: "the line usually misses by about 0.8 minutes".

Be careful with R². A low R² does not mean the slope is useless: a medicine can lower blood pressure by a real 5 points while people still differ by 40. And a high R² does not mean the model is right.

!def R² | 1 − SSE / SST: the share of the outcome's variation that goes along with the model's columns, on the data it was fitted to. It does not say whether the model is correct or whether a column is a cause.

?check | A study finds a clear effect of a drug with R² = 0.04. What is a fair reading? | The drug has no effect | People differ for many other reasons, but the drug can still matter | The slope must be 0.04 | The study is wrong, because any useful regression needs an R² of at least 0.5 | 1 | R² describes how much of the total variation is covered. A real and useful effect can sit inside a lot of other variation.

---
drill | line

=== multiple | Several factors at once
Now add the second column. **Multiple regression** fits

rent = b₀ + b₁ × distance + b₂ × size

Each coefficient is read with the words **"for the same"**: b₁ is the change in rent for one more kilometre, *for flats of the same size*.

```python
import numpy as np
rng = np.random.default_rng(11)
n = 200
dist = rng.uniform(1, 15, n).round(1)
size = (40 + 3 * dist + rng.normal(0, 12, n)).round()
rent = (300 + 9 * size - 35 * dist + rng.normal(0, 70, n)).round()
X = np.column_stack([np.ones(n), dist, size])     # a column of ones gives the intercept
b = np.linalg.lstsq(X, rent, rcond=None)[0]
for name, value in zip(["intercept", "distance", "size"], b):
    print(f"{name:10} {value:8.2f}")
```

"For flats of the same size, each extra kilometre goes with about 36 euros less rent. At the same distance, each extra square metre goes with about 9.30 euros more."

!def Holding other columns constant | How a coefficient in a multiple regression is read: the expected change in the outcome for one more unit of this column, among rows with the same values in the model's other columns.

?check | In rent = 287 − 36.3 × km + 9.3 × m², how do you read −36.3? | Each extra kilometre lowers rent by 36.3 for flats of the same size | Every flat in the city is 36.3 cheaper than the average | Distance explains 36.3% of rent | The largest flats are 36.3 euros cheaper than the smallest flats at any distance | 0 | A coefficient in a multiple regression compares rows that are equal in the other columns.

---
```figure The same flats: all together, then grouped by size
rng = np.random.default_rng(11); n = 200
dist = rng.uniform(1, 15, n).round(1); size = (40 + 3 * dist + rng.normal(0, 12, n)).round(); rent = (300 + 9 * size - 35 * dist + rng.normal(0, 70, n)).round()
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3), sharey=True); g = np.linspace(1, 15, 2)
b = np.polyfit(dist, rent, 1); ax[0].scatter(dist, rent, s=9, color="#8a92a6"); ax[0].plot(g, np.polyval(b, g), color="#16171B", lw=2)
ax[0].set_title("All flats: the line is almost flat", fontsize=9.5); ax[0].set_ylabel("rent (euros a month)")
for lo, hi, c, name in [(0, 55, "#7FA0EE", "under 55 m²"), (55, 75, "#2F5BD3", "55 to 74 m²"), (75, 200, "#16171B", "75 m² and more")]:
    m = (size >= lo) & (size < hi); ax[1].scatter(dist[m], rent[m], s=9, color=c); q = np.polyfit(dist[m], rent[m], 1); e = np.array([dist[m].min(), dist[m].max()]); ax[1].plot(e, np.polyval(q, e), color=c, lw=2, label=name)
ax[1].set_ylim(top=1230); ax[1].legend(fontsize=7.5, frameon=False, loc="upper right", ncol=1); ax[1].set_title("Similar sizes together: rent falls clearly", fontsize=9.5)
for a in ax: a.set_xlabel("km from the centre")
```

What does the short model get wrong, and by how much? There is an exact rule. If you leave a column out:

short slope = long slope + (coefficient of the missing column) × (how much that column rises per unit of yours)

This is **omitted variable bias**. The missing column matters only if it affects the outcome **and** moves together with your column.

```anim Where the 26 euros went
rng = np.random.default_rng(11); n = 200
dist = rng.uniform(1, 15, n).round(1); size = (40 + 3 * dist + rng.normal(0, 12, n)).round(); rent = (300 + 9 * size - 35 * dist + rng.normal(0, 70, n)).round()
b = np.linalg.lstsq(np.column_stack([np.ones(n), dist, size]), rent, rcond=None)[0]; d = np.polyfit(dist, size, 1)[0]; s = np.polyfit(dist, rent, 1)[0]
F("The long model: distance and size together.", T("rent ~ distance + size"), P("per km", round(b[1], 2), hl=True), P("per m²", round(b[2], 2)))
F("How much bigger are flats for each kilometre out? Fit size on distance.", T("size ~ distance"), P("m² per km", round(d, 2), hl=True))
F("So one kilometre also brings extra space, and that space adds rent.", T("9.32 * 2.82"), P("per m²", round(b[2], 2)), O("×"), P("m² per km", round(d, 2)), O("="), P("hidden gain", round(b[2] * d, 2), hl=True))
F("Add the two parts.", T("-36.30 + 26.23"), P("true part", round(b[1], 2)), O("+"), P("hidden gain", round(b[2] * d, 2)), O("="), P("total", round(b[1] + b[2] * d, 2), mark=True))
F("It is exactly the slope of the short model. Nothing was random: the short model answered a different question.", T("rent ~ distance"), P("short slope", round(s, 2), mark=True))
```

!def Omitted variable bias | The error in a coefficient when a column that affects the outcome and moves together with your column is left out. The coefficient then carries part of the missing column's effect.

?check | When does leaving a column out change the other coefficients? | Always, for any column at all | When it affects the outcome and moves with a column in the model | Only when it has missing values | Only when the data has fewer than 100 rows, since larger samples correct this on their own | 1 | Both conditions are needed. More data does not help: it only gives a more exact wrong answer.

---
Should you then add every column you have? No. Ask what the column **is**:

| Column | Example: does a training course raise sales? | In the model? |
|---|---|---|
| affects both the factor and the outcome (**confounder**) | years of experience: senior staff take the course and sell more | yes |
| sits on the way from the factor to the outcome (**mediator**) | number of customer calls, which the course increases | no, if you want the whole effect |
| is a result of the outcome | the bonus paid for high sales | no |

If you hold the number of calls constant, you remove one of the very ways the course works, and the course looks less useful than it is.

!def Confounder | A column that affects both the factor you study and the outcome. If it is left out, the two look related for the wrong reason, or their relation is distorted.

?check | You study whether a course raises sales. The course makes staff call more customers, which raises sales. Should calls be in the model? | Yes, every available column belongs in it | No, calls are part of how the course works | Yes, but only as a category | No, because a regression can only have one column that describes the staff | 1 | Calls are a mediator. Holding them constant removes part of the course's real effect.

---
**Categories** become columns of 0 and 1, called **dummy variables**. For three districts you add only two: the district left out is the **baseline**, and each coefficient is the difference from it.

```python
import numpy as np, pandas as pd
df = pd.DataFrame({"district": ["North", "North", "Port", "Port", "West", "West"],
                   "rent": [800, 840, 1000, 1040, 700, 720]})
d = pd.get_dummies(df["district"], drop_first=True, dtype=float)
X = np.column_stack([np.ones(len(df)), d])
b = np.linalg.lstsq(X, df["rent"], rcond=None)[0]
print(dict(zip(["intercept (North)"] + list(d.columns), b.round(1).tolist())))
print(df.groupby("district")["rent"].mean().to_dict())
```

The intercept is North's average, 820. Port is 200 above North and West is 110 below North.

With all three dummies **and** an intercept, the columns would add up to the intercept's column of ones, and there would be no single answer. This is the **dummy variable trap**.

!def Dummy variable | A 0/1 column that says whether a row belongs to a category. A category with k values needs k − 1 dummies; the value left out is the baseline that the others are compared with.

?check | A model has dummies for Port and West, and North is the baseline. Port has coefficient +200. What does it mean? | Rent in Port is 200 euros | Rent in Port is 200 higher than in North, for otherwise equal flats | Port is 200 above the average of all districts | There are 200 more flats in Port than in the other two districts put together | 1 | A dummy's coefficient is the difference from the baseline category.

---
drill | multiple

=== uncertainty | How sure are we?
Another 200 flats would give slightly different coefficients. The **standard error** (SE) of a coefficient says how much it would typically move from sample to sample. For one column:

SE(slope) = s / √Σ (x − x̄)²

where s is the residual standard error. You get a small SE from less noise, more rows, or a wider spread of x. For several columns, the same idea in matrix form is: SE² = the diagonal of s² (XᵀX)⁻¹.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(11)
n = 200
dist = rng.uniform(1, 15, n).round(1)
size = (40 + 3 * dist + rng.normal(0, 12, n)).round()
rent = (300 + 9 * size - 35 * dist + rng.normal(0, 70, n)).round()

X = np.column_stack([np.ones(n), dist, size])
b = np.linalg.lstsq(X, rent, rcond=None)[0]
resid = rent - X @ b
dof = n - X.shape[1]
s2 = resid @ resid / dof
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
tcrit = stats.t.ppf(0.975, dof)
for name, bi, si in zip(["intercept", "distance", "size"], b, se):
    p = 2 * stats.t.sf(abs(bi / si), dof)
    print(f"{name:10} {bi:7.2f}  SE {si:5.2f}  95% CI {bi - tcrit * si:7.2f} to {bi + tcrit * si:7.2f}  p = {p:.1g}")
```

This is the table every statistics program prints. In Python, the `statsmodels` library makes it for you with `sm.OLS(y, X).fit().summary()`.

!def Standard error of a coefficient | How much a coefficient would typically vary from sample to sample. Estimate ± about 2 standard errors gives a rough 95% confidence interval.

?check | Which change makes the standard error of a slope smaller? | Fewer rows of data | A wider spread of the x values | More noise in the outcome | Measuring every x value at nearly the same point, so that the rows are easy to compare | 1 | A line is easier to pin down when its points are far apart. More rows and less noise help as well.

---
```anim From coefficient to interval
F("The model says rent falls 36.30 euros per kilometre, for the same size.", T("b = -36.30"), P("coefficient", -36.30, hl=True))
F("Its standard error is 1.64. Another sample would typically give a value about that far away.", T("se = 1.64"), P("coefficient", -36.30), P("SE", 1.64, hl=True))
F("Divide them: the coefficient is 22 standard errors from zero. Chance is a very poor explanation.", T("t = -36.30 / 1.64"), P("t", -22.2, hl=True))
F("For the interval, go 1.97 standard errors each way: that is 3.23 euros.", T("1.972 * 1.64"), P("margin", 3.23, hl=True))
F("The 95% interval: −39.5 to −33.1 euros per kilometre. Report this, not only the middle.", T("b ± 1.972 * se"), P("low", -39.5, mark=True), P("high", -33.1, mark=True))
```

The **p-value** of a coefficient tests one thing only: could the true coefficient be zero, given the other columns in the model? As you saw in lesson 7, a small p-value does not mean a big effect. Read in this order:

1. **the size** of the coefficient, with units: does it matter in real life?
2. **the interval**: how big or small could it be?
3. **the p-value**, last.

?check | A coefficient is 2.0 with a 95% interval from −1.0 to 5.0. What should you report? | The effect is exactly 2.0 | The data fits no effect, a small drop, or a rise of up to about 5 | There is no effect at all | The effect is 2.0, because the middle of an interval is always the true value | 1 | The interval includes zero, but also some large values. The honest report is that the data cannot tell yet.

---
There are **two different ranges** for a prediction, and mixing them up is a common mistake:

- A **confidence interval for the average**: the mean rent of *all* flats like this one.
- A **prediction interval**: the rent of *one* new flat like this. It is much wider, because single flats differ.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(11)
n = 200
dist = rng.uniform(1, 15, n).round(1)
size = (40 + 3 * dist + rng.normal(0, 12, n)).round()
rent = (300 + 9 * size - 35 * dist + rng.normal(0, 70, n)).round()
X = np.column_stack([np.ones(n), dist, size])
b = np.linalg.lstsq(X, rent, rcond=None)[0]
resid = rent - X @ b
s2 = resid @ resid / (n - 3)
tcrit = stats.t.ppf(0.975, n - 3)

flat = np.array([1, 5, 60])                      # 5 km out, 60 square metres
centre = flat @ b
lev = flat @ np.linalg.inv(X.T @ X) @ flat
m_avg = tcrit * np.sqrt(s2 * lev)
m_one = tcrit * np.sqrt(s2 * (1 + lev))
print(f"expected rent: {centre:.0f}")
print(f"average of such flats: {centre - m_avg:.0f} to {centre + m_avg:.0f}")
print(f"one such flat:         {centre - m_one:.0f} to {centre + m_one:.0f}")
```

With more data the first range shrinks towards nothing. The second does not: it can never be narrower than the natural differences between flats.

!def Prediction interval | A range for the outcome of one new case. It covers both the uncertainty of the model and the natural variation between single cases, so it is always wider than the interval for the average.

?check | A tenant asks what one particular 60 m² flat might cost. Which range fits? | The confidence interval for the average | The prediction interval | The standard error of the slope | Neither, since a regression can only ever describe the average of a very large group | 1 | One flat varies more than an average of many. The prediction interval includes that variation.

---
When two columns carry nearly the same information, such as the size in square metres and the number of rooms, the model cannot tell which one deserves the credit. This is **multicollinearity**: predictions stay fine, but both standard errors grow.

```python
import numpy as np
rng = np.random.default_rng(1)
n = 100
size = rng.normal(70, 15, n)
rooms = size / 25 + rng.normal(0, 0.1, n)        # nearly a copy of size
rent = 200 + 10 * size + rng.normal(0, 60, n)
def table(X):
    b = np.linalg.lstsq(X, rent, rcond=None)[0]; r = rent - X @ b
    se = np.sqrt(np.diag(r @ r / (n - X.shape[1]) * np.linalg.inv(X.T @ X)))
    return b.round(2), se.round(2)
print("size alone:     ", *[v[1] for v in table(np.column_stack([np.ones(n), size]))])
print("size with rooms:", *[v[1] for v in table(np.column_stack([np.ones(n), size, rooms]))])
```

The second number on each line is the standard error of size. It becomes several times larger when its near copy joins the model. Keep one of the two, or combine them. Lesson 10 shows how to find such pairs with VIF.

?check | Two nearly identical columns are both in a model. What happens? | The predictions become useless | Their separate coefficients become very uncertain | R² falls to zero | Both of the coefficients are set to exactly zero, since the model removes repeated information | 1 | The model knows what the pair does together, but not how to share it out.

---
drill | uncertainty

=== forms | Logs, interactions and scales
A straight line says that every step adds the **same amount**. Often the real pattern is that every step adds the **same percentage**. Salaries are an example: a year of experience adds more money to a high salary than to a low one.

The solution is to model the **logarithm** of the outcome. Then a coefficient b means: one more unit multiplies the outcome by eᵇ, a change of **(eᵇ − 1) × 100%**.

```python
import numpy as np
rng = np.random.default_rng(5)
years = rng.integers(0, 21, 150)
salary = np.exp(10.3 + 0.05 * years + rng.normal(0, 0.15, 150)).round(-2)
b, a = np.polyfit(years, np.log(salary), 1)
print("coefficient on log(salary):", round(b, 4))
print(f"each extra year: {(np.exp(b) - 1) * 100:+.1f}%")
print(f"ten extra years: {(np.exp(10 * b) - 1) * 100:+.1f}%   (not 10 x 5.3 = 53%)")
```

For small coefficients, below about 0.1, b itself is almost the percentage: 0.052 is about 5%. For larger ones, use the formula: a coefficient of 0.7 means +101%, not +70%.

!def Log-level model | A regression of log(outcome) on a column. One more unit of the column changes the outcome by (eᵇ − 1) × 100 percent.

?check | In a model of log(price), a balcony has coefficient 0.7. How much more do flats with a balcony cost? | About 70% more | About 101% more | 0.7 euros more | Exactly 7% more, because a log coefficient is always divided by ten to get a percentage | 1 | e to the power 0.7 is 2.01, so the price about doubles: +101%. The shortcut b ≈ percentage works only for small b.

---
Take logs of **both** sides and the coefficient becomes an **elasticity**: the percentage change in the outcome for a 1% change in the column. This is how companies measure how customers react to prices.

```python
import numpy as np
rng = np.random.default_rng(3)
price = rng.uniform(2, 10, 120).round(2)
sold = np.exp(6 - 1.4 * np.log(price) + rng.normal(0, 0.2, 120)).round()
e, a = np.polyfit(np.log(price), np.log(sold), 1)
print("elasticity:", round(e, 2))
print(f"price +10%: units {(1.10 ** e - 1) * 100:+.1f}%")
print(f"price +10%: revenue {(1.10 * 1.10 ** e - 1) * 100:+.1f}%")
```

An elasticity of −1.34 means that a 1% higher price goes with about 1.34% fewer units. Below −1, a price rise **loses** revenue, because units fall by more than the price goes up.

| Model | Read the coefficient b as |
|---|---|
| y on x | +1 unit of x: y changes by b units |
| log y on x | +1 unit of x: y changes by (eᵇ − 1) × 100% |
| y on log x | +1% of x: y changes by about b / 100 units |
| log y on log x | +1% of x: y changes by about b% |

!def Elasticity | The percentage change in an outcome for a 1% change in a column. It is the coefficient in a regression of log(y) on log(x).

?check | The price elasticity of a product is −0.4. What happens to revenue if the price rises 10%? | It falls, because fewer units are sold | It rises, because units fall by less than the price goes up | It stays the same | It falls by exactly 40%, because the elasticity is multiplied by 100 to get the change | 1 | Units fall by about 4% while the price rises 10%, so revenue goes up.

---
Sometimes the effect of one factor **depends on another**. A discount may work better at weekends. Add an **interaction**: a column that is the product of the two.

sales = b₀ + b₁ × discount + b₂ × weekend + b₃ × discount × weekend

```python
import numpy as np
rng = np.random.default_rng(8)
n = 160
disc = rng.integers(0, 31, n)                    # discount in percent
wk = rng.integers(0, 2, n)                       # 1 = weekend
sales = (200 + 2 * disc + 40 * wk + 5 * disc * wk + rng.normal(0, 25, n)).round()
X = np.column_stack([np.ones(n), disc, wk, disc * wk])
b = np.linalg.lstsq(X, sales, rcond=None)[0].round(2)
print("b0..b3:", b)
print("one more point of discount, weekday:", b[1])
print("one more point of discount, weekend:", round(b[1] + b[3], 2))
```

```anim Reading an interaction
rng = np.random.default_rng(8); n = 160; disc = rng.integers(0, 31, n); wk = rng.integers(0, 2, n)
sales = (200 + 2 * disc + 40 * wk + 5 * disc * wk + rng.normal(0, 25, n)).round(); b = np.linalg.lstsq(np.column_stack([np.ones(n), disc, wk, disc * wk]), sales, rcond=None)[0].round(2)
F("Four coefficients: base, discount, weekend, and discount × weekend.", T("sales ~ discount + weekend + discount * weekend"), P("b", pd.DataFrame([b], columns=["base", "discount", "weekend", "both"], index=["b"])))
F("On a weekday, weekend = 0. The last two terms disappear.", T("weekend = 0"), P("slope of discount", b[1], hl=True))
F("At the weekend, weekend = 1. The interaction joins the discount.", T("weekend = 1"), P("discount", b[1]), O("+"), P("both", b[3], hl=True), O("="), P("slope of discount", round(b[1] + b[3], 2), mark=True))
F("So a 10-point discount sells about 24 more items on a weekday and about 66 more at the weekend.", T("10 * slope"), P("weekday", round(10 * b[1], 1), mark=True), P("weekend", round(10 * (b[1] + b[3]), 1), mark=True))
```

With an interaction, **b₁ alone is no longer "the effect of the discount"**. It is the effect on weekdays only, where the other column is zero.

!def Interaction | A product of two columns in a model. Its coefficient says how much the effect of one column changes when the other goes up by one unit.

?check | sales = 200 + 2.4 × discount + 54 × weekend + 4.2 × discount × weekend. What does one more point of discount add at the weekend? | 2.4 | 6.6 | 4.2 | 60.6, because the weekend's own coefficient has to be added to both discount terms | 1 | At the weekend the discount's slope is 2.4 + 4.2 = 6.6.

---
**Changing units changes the coefficient, not the model.** Distance in metres instead of kilometres makes the coefficient 1,000 times smaller. The predictions, R², t and p stay the same. So never call a column "more important" only because its number is bigger.

To compare columns, **standardise** them first: subtract the mean and divide by the standard deviation. Each coefficient is then the change for one standard deviation.

```python
import numpy as np
rng = np.random.default_rng(11)
n = 200
dist = rng.uniform(1, 15, n).round(1)
size = (40 + 3 * dist + rng.normal(0, 12, n)).round()
rent = (300 + 9 * size - 35 * dist + rng.normal(0, 70, n)).round()
def coefs(*cols): return np.linalg.lstsq(np.column_stack([np.ones(n), *cols]), rent, rcond=None)[0][1:]
z = lambda c: (c - c.mean()) / c.std(ddof=1)
print("km and m²:         ", coefs(dist, size).round(2))
print("metres and m²:     ", coefs(dist * 1000, size).round(4))
print("standardised:      ", coefs(z(dist), z(size)).round(0))
```

One standard deviation more distance goes with about 149 euros less rent, and one standard deviation more space with about 157 euros more. On a common scale the two matter about equally, although 36 looks much bigger than 9.

**Centring** a column, by subtracting its mean, has another use: the intercept becomes the expected outcome for an *average* flat, instead of a flat of zero square metres that cannot exist.

?check | Distance is changed from kilometres to metres. What happens? | R² becomes 1,000 times smaller | The coefficient is 1,000 times smaller and predictions do not change | The p-value grows | The model has to be thrown away, since coefficients in different units cannot describe the same flats | 1 | The model is the same; only the unit of the coefficient changed.

---
drill | forms

=== checks | Check it before you trust it
A computer will fit a line to anything. In 1973 the statistician Francis Anscombe made four small data sets with the same slope, the same intercept and the same R². Only one of them is described well by a line.

```figure Four data sets, one regression line: Anscombe's quartet
x1 = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]); x4 = np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8])
ys = [[8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68], [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
      [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]]
fig, ax = plt.subplots(1, 4, figsize=(8.4, 2.5), sharey=True); g = np.array([3, 20])
for a, x, y, t in zip(ax, [x1, x1, x1, x4], ys, ["a line fits", "it is a curve", "one outlier", "one point decides"]):
    s, i = np.polyfit(x, y, 1); a.plot(g, i + s * g, color="#2F5BD3", lw=1.6); a.scatter(x, y, s=14, color="#16171B", zorder=3)
    a.set_title(f"{t}\nslope {s:.2f}, R² {np.corrcoef(x, y)[0, 1] ** 2:.2f}", fontsize=8.5)
```

The lesson: **plot first**. The most useful picture is the **residual plot**: expected values across, residuals up. In a good model it looks like a shapeless cloud around zero.

| What you see | What it means | What to try |
|---|---|---|
| a shapeless cloud | nothing is left to explain | nothing |
| a curve | the relation is not a straight line | a log or a squared term |
| a funnel that gets wider | the noise grows with the outcome | a log, or robust standard errors |
| groups at different heights | a category is missing | add dummies |

```figure Three residual plots: only the first one is what you want
rng = np.random.default_rng(4); x = rng.uniform(0, 10, 90); e = rng.normal(0, 1, 90); fig, ax = plt.subplots(1, 3, figsize=(8, 2.5))
for a, r, t, col in zip(ax, [e, (x - 5) ** 2 / 4 - 2.1 + 0.6 * e, e * (0.2 + 0.28 * x)], ["shapeless: good", "curve: try a log or a square", "funnel: noise grows"], ["#1F8A4F", "#B42318", "#B42318"]):
    a.scatter(x, r, s=10, color="#16171B"); a.axhline(0, color="#2F5BD3", lw=1.2); a.set_title(t, fontsize=9.5, color=col); a.set_xlabel("expected value"); a.set_xticks([]); a.set_yticks([])
ax[0].set_ylabel("residual")
```

!def Residual plot | A chart of the residuals against the expected values. Any clear pattern means that the model missed something.

?check | A residual plot shows a clear U shape. What does it tell you? | The model is excellent | The relation is curved, and a straight line misses it | There are too many rows | The residuals were calculated in the wrong order, and they should be sorted before plotting | 1 | A pattern in the residuals is information that the model did not use. A U shape points to a curve.

---
The usual standard errors assume that the noise is about equally large everywhere. If it grows with x, as it does with income and spending, they can be wrong. **Robust standard errors** correct this and leave the coefficients as they are.

```python
import numpy as np
rng = np.random.default_rng(2)
income = rng.uniform(20, 120, 300)
spend = 5 + 0.3 * income + rng.normal(0, 0.1 * income)     # noise grows with income
X = np.column_stack([np.ones(300), income])
A = np.linalg.inv(X.T @ X)
b = A @ X.T @ spend
r = spend - X @ b
usual = np.sqrt(np.diag(r @ r / 298 * A))
h = (X @ A * X).sum(axis=1)                                # leverage of each row
robust = np.sqrt(np.diag(A @ (X.T * (r / (1 - h)) ** 2) @ X @ A))
print("slope:", b[1].round(3), " usual SE:", usual[1].round(4), " robust SE:", robust[1].round(4))
low, high = income < 60, income >= 90
print("typical miss, low income:", r[low].std().round(1), " high income:", r[high].std().round(1))
```

The slope does not change, but the honest uncertainty is a little larger than the usual formula says. In `statsmodels` you ask for it with `.fit(cov_type="HC3")`.

!def Heteroscedasticity | Noise that is not equally large everywhere, for example growing with the outcome. The coefficients are still fine on average, but the usual standard errors are not reliable. Use robust ones.

?check | The residuals form a funnel that gets wider. What do robust standard errors change? | The coefficients | The uncertainty, not the coefficients | The number of rows | Nothing at all, because a funnel shape has no effect on any number in a regression | 1 | They correct the standard errors, and so the intervals and p-values. The line stays where it was.

---
One row can pull the whole line. A row has high **leverage** when its x is far from the others, and it is **influential** if removing it changes the answer.

```python
import numpy as np
staff = np.array([2, 3, 4, 5, 6, 7, 25])
sales = np.array([21, 29, 42, 48, 61, 72, 90])
full = np.polyfit(staff, sales, 1)
print("all shops:            slope", full[0].round(2))
for i in range(len(staff)):
    keep = np.arange(len(staff)) != i
    print(f"without shop {i} ({staff[i]:2} staff): slope", np.polyfit(staff[keep], sales[keep], 1)[0].round(2))
```

```figure One large shop decides the answer
staff = np.array([2, 3, 4, 5, 6, 7, 25]); sales = np.array([21, 29, 42, 48, 61, 72, 90]); fig, ax = plt.subplots(figsize=(6.2, 2.8)); g = np.array([1, 26])
a = np.polyfit(staff, sales, 1); b = np.polyfit(staff[:-1], sales[:-1], 1); ax.scatter(staff[:-1], sales[:-1], color="#16171B", s=24, zorder=3); ax.scatter(25, 90, color="#B42318", s=34, zorder=3)
ax.plot(g, np.polyval(a, g), color="#B42318", lw=1.8, label=f"all shops: {a[0]:.1f} per person"); e = np.array([1, 9.5]); ax.plot(e, np.polyval(b, e), color="#2F5BD3", lw=1.8, label=f"without the largest: {b[0]:.1f} per person")
ax.set_xlabel("staff"); ax.set_ylabel("sales (thousands)"); ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.set_title("Sales per extra person: about 2.5 or about 10?", fontsize=10)
```

Without the largest shop the slope is about four times as big. Do not simply delete the row. First check whether it is an error. If it is real, report both results, or say that the model is only for shops of ordinary size.

!def Influential point | A row whose removal clearly changes the coefficients. It usually combines an unusual x value with an outcome that does not follow the other rows.

?check | One real shop changes the slope from 10 to 2.5. What is the best step? | Delete it and say nothing | Show both results and explain the difference | Keep the first result, whatever it was | Copy the other shops several times, so that the unusual shop has less weight in the result | 1 | The shop is real, so hiding it would mislead. The reader needs to know that the answer depends on one row.

---
Two limits remain, even for a model that passes every check.

**Do not go outside the data.** Our flats lie 1 to 15 km out. The same line gives a 60 m² flat at 30 km a **negative** rent. Predicting beyond the range you observed is called **extrapolation**.

**Association is not cause.** "Rent is 36 euros lower per kilometre, for the same size" is a careful description. "Move a flat one kilometre and its rent changes by 36 euros" is a causal claim, and it needs more: no important confounder may be missing. Regression can hold constant only the columns **you measured**. An experiment, as in lesson 7, also balances the ones you did not. Lesson 17 shows what to do when you cannot run one.

```python
import numpy as np
b = np.array([287.45, -36.30, 9.32])       # intercept, per km, per square metre
for km in [5, 15, 30]:
    print(f"60 m² flat at {km:2} km: {b @ [1, km, 60]:7.0f} euros")
```

**Write it for a person, not for a statistician.** A good summary has five parts: the effect with units, what was held constant, the interval, the data it comes from, and the limit.

> "Among 200 flats between 1 and 15 km from the centre, each extra kilometre goes with about 36 euros less rent a month for flats of the same size (95% interval: 33 to 40). We did not have the condition of the flats, so part of this may be age or quality."

!def Extrapolation | Using a model for values outside the range of the data it was fitted on. The pattern may change there, and nothing in the data can warn you.

?check | Which sentence is a fair summary of a regression on survey data? | Exercise lowers blood pressure by 3 points | People who exercise more have about 3 points lower pressure, for the same age and weight | Exercise explains blood pressure | Everyone who starts to exercise today will have a blood pressure that is 3 points lower next week | 1 | It names the comparison and what was held constant, and does not claim a cause that the survey cannot show.

---
drill | checks

=== mistakes | Mistakes to watch for
- **Giving a coefficient without units.** Say "36 euros a month per kilometre".
- **Forgetting "for the same ...".** Name the columns that were held constant.
- **Leaving out a confounder.** Ask what affects both your factor and the outcome.
- **Adding every column.** Mediators and results of the outcome spoil the answer.
- **Using all the dummies with an intercept.** Leave one category out as the baseline.
- **Reading the p-value first.** Size, then interval, then p.
- **Giving the interval for the average when one case was asked for.** Use the prediction interval.
- **Reading a large log coefficient as a percentage.** Use (eᵇ − 1) × 100.
- **Reading b₁ alone when there is an interaction.** It holds only where the other column is zero.
- **Trusting a high R² without a plot.** Look at the residuals.
- **Predicting far outside the data.** Say which range the model covers.
- **Writing "causes" for survey data.** Write "goes with".

=== summary | Summary
| Idea | Remember |
|---|---|
| slope | change in the outcome for one more unit, with units |
| least squares | the line with the smallest sum of squared residuals |
| R² | 1 − SSE / SST; not a measure of truth or of cause |
| multiple regression | each coefficient is "for the same" values of the others |
| omitted variable bias | short slope = long slope + missing effect × how it moves with x |
| dummies | k − 1 columns; differences from the baseline |
| standard error, CI | estimate ± about 2 SE; from s² (XᵀX)⁻¹ |
| two intervals | the average (narrow) or one case (wide) |
| logs | log y: (eᵇ − 1) × 100%; log-log: elasticity |
| interaction | the effect of one column depends on another |
| residual plot | a shapeless cloud is good; a pattern is a warning |
| robust SE | for noise of unequal size; same coefficients |
| limits | no extrapolation; association is not cause |

**Interview questions.** *How do you explain a coefficient to a manager?* The expected change in the outcome for one more unit, among cases that are equal in the other columns, with its interval. *A coefficient changed sign when you added a column. Why?* The new column is related to both the outcome and the first column, so the first model mixed the two effects. *What is the difference between a confidence interval and a prediction interval?* The first is for an average, the second for one new case, and it is wider. *Your R² is 0.95. Are you happy?* Not yet: I look at the residual plot, at influential rows, and for a column that is really a result of the outcome. *What does a coefficient of 0.05 mean when the outcome is a log?* About 5% more for each extra unit. *When may you say "causes"?* After a randomised experiment, or with a design that deals with confounders you did not measure.

=== exam | Regression exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a rent report for a letting agency
The agency wants to know what distance and size are really worth, how sure the answer is, and which flats have an unusual rent. Write these functions with numpy, pandas and `scipy.stats`. `df` is a DataFrame, `y` is the name of the outcome column and `cols` is a list of column names. Every model has an intercept.

1. `fit(df, y, cols)`: a dictionary from `"intercept"` and each column name to its coefficient, rounded to 2.
2. `intervals(df, y, cols, level=0.95)`: a dictionary from each name in `cols` (not the intercept) to a tuple `(low, high)`, using the t distribution with n − k degrees of freedom, where k counts all coefficients. Round to 2.
3. `r_squared(df, y, cols)`: R², rounded to 3.
4. `bias(df, y, col, other)`: the slope of `col` in the model with `col` alone, minus its slope in the model with `col` and `other`. Round only the final result, to 2.
5. `unusual(df, y, cols, limit=2)`: the sorted list of index labels of rows whose residual is more than `limit` residual standard errors from zero, in either direction.
6. `sentence(df, y, col, cols)`: for example `"km: -36.30 per unit (95% CI -39.53 to -33.07), holding m2 constant"`. Use two decimals everywhere, take the numbers from `fit` and `intervals`, and join several held columns with `", "`. If `col` is the only column, end the sentence after the bracket.

project | rentreport
