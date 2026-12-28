=== why | Two questions behind every model
An energy company wants to predict how much electricity a home uses on a cold day. It knows the floor area and the number of people. A new colleague trains a line with gradient descent (lesson 2). First she uses the raw columns, then the scaled ones.

```python
import numpy as np
rng = np.random.default_rng(4)
area = rng.uniform(40, 200, 300)                 # invented homes: square metres
people = rng.integers(1, 7, 300)                 # people in the home
use = 2 + 0.05 * area + 1.5 * people + rng.normal(0, 1, 300)      # kWh on a cold day
def train(X, rate, steps):
    A = np.column_stack([np.ones(len(X)), X])    # a column of ones for the bias
    w = np.zeros(3)
    for _ in range(steps):
        w = w - rate * 2 * A.T @ (A @ w - use) / len(use)
    return np.mean((A @ w - use) ** 2)
raw = np.column_stack([area, people])
scaled = (raw - raw.mean(axis=0)) / raw.std(axis=0)
print(f"raw columns,    rate 0.00005, 2,000 steps: loss {train(raw, 0.00005, 2000):.3g}")
print(f"raw columns,    rate 0.00008,     9 steps: loss {train(raw, 0.00008, 9):.3g}")
print(f"scaled columns, rate 0.1,        50 steps: loss {train(scaled, 0.1, 50):.3g}")
```

The model and the data are the same each time. With one rate the loss is still 3.38 after 2,000 steps. With a slightly larger rate it explodes to 43 million in nine steps. With scaled columns, 50 steps are enough for a loss of 1.

Two questions stand behind this, and behind every model you have trained so far:

1. **Why can we trust it?** The training error is measured on old rows. When does it say something about new rows? Topics 1 and 2 answer this.
2. **How do we find good weights, and fast?** Topics 3 to 5 answer this, from the largest safe learning rate to Adam.

You need only sums, square roots and logarithms. Each formula is first tried on small numbers. All data is invented, so that we know the truth behind it.

?check | The raw columns need a very small learning rate here. What do you think is the reason? | The loss reacts very strongly to the weight of the large numbers in the area column | A home with many people uses more electricity than a home with few people | 300 homes are too few rows for gradient descent | The column of ones has no information | 0 | An area of 200 multiplies every change of its weight by 200. Topic 3 turns this into an exact limit.

=== risk | From old rows to new rows
A courier company wants a simple rule that flags parcels that will arrive late. Its first idea is: "late if the distance is above 60 km". Here are five old parcels.

| Distance (km) | 20 | 45 | 70 | 80 | 95 |
|---|---|---|---|---|---|
| Rule says | on time | on time | late | late | late |
| Real result | on time | on time | on time | late | late |

The rule is wrong for one parcel of five: 20%. This is its **training risk**. In this lesson, *risk* means an average error, not a danger.

What the company needs is another number: the share of errors over **all** parcels that it will ever send. This is the **true risk**. Nobody can calculate it, because the future parcels are not there yet.

!def True risk | The expected loss of a fixed rule on a new case, drawn at random from the same source as the data. For the loss "1 if wrong, 0 if right", it is the probability of an error.

!def Training risk | The mean loss of a rule on the n training rows. Another name is empirical risk.

The question of this topic is: **how far can the two numbers be apart?** We call the distance the **gap**.

?check | A rule makes 12 errors on 80 training parcels and is then used for a year. Which number is its true risk? | 0.15 | 12 | 0.85 | Unknown: 0.15 is only an estimate of it | 3 | The training risk is 12 / 80 = 0.15. The true risk concerns all parcels from this source, and it can only be estimated.

---
**One rule, fixed before you see the data.** Then each row is like one throw of an unfair coin. A few throws can mislead you, and many throws rarely do. In 1963 Wassily Hoeffding published a limit that needs no knowledge about the coin.

!formula Hoeffding's inequality | `P(distance > gap) ≤ 2 × e^(−2 × n × gap²)`. Here distance is the absolute difference between training risk and true risk, n is the number of independent rows, gap is a number that you choose, P is a probability and e is 2.718. The loss of each row must lie between 0 and 1.

Why this form? Errors of independent rows partly cancel, so a large distance needs many unlucky rows at the same time. The chances of independent events are multiplied, and this gives a power with n in the exponent. The gap is squared, because the usual distance shrinks with 1 / √n: **half the gap needs four times the rows**. The 2 in front counts both sides, too high and too low.

```python
import numpy as np
rng = np.random.default_rng(0)
true_risk, gap = 0.30, 0.10
print("rows   simulated share   Hoeffding's limit")
for n in [20, 50, 100, 200, 400]:
    wrong = rng.binomial(n, true_risk, 20000)              # 20,000 training sets of n parcels
    far = np.mean(np.abs(wrong / n - true_risk) > gap + 1e-9)
    print(f"{n:4} {far:12.4f} {min(1, 2 * np.exp(-2 * n * gap ** 2)):18.4f}")
```

With 100 parcels, 2.2% of the simulated training sets are more than 0.10 away from the truth. The formula promises "at most 27%". The promise holds, but it is careful. It must be true for every possible rule.

You can also turn the formula round. Choose the chance of failure that you accept, called `fail`, and solve for the gap: `gap = √(ln(2 ÷ fail) ÷ (2 × n))`. Here ln is the natural logarithm. With n = 1,000 and fail = 0.05, the gap is √(3.689 ÷ 2,000) = 0.043.

?check | For one fixed rule, 500 rows promise a gap of 0.06. About how many rows promise 0.03, with the same chance of failure? | 1,000 | 2,000 | 707 | 4,000 | 1 | The gap shrinks with 1 / √n. Half the gap needs four times the rows: 4 × 500 = 2,000.

---
**Many rules.** Nobody tests only one rule. You try many and keep the one with the lowest training risk. So you select a rule that may have been lucky (lesson 13 called this the winner's curse). The simplest answer is the **union bound**.

```anim The union bound for four rules
f = np.array([.05, .05, .05, .05]); nm = pd.DataFrame([f], columns=list("ABCD"), index=["fail"])
F("Four rules. For each one, the promise fails with a chance of at most 5%.", T("one promise for each rule"), P("chance of failure", nm))
F("When does at least one promise fail? Suppose first that the failures never happen together.", T("no overlap"), P("chance of failure", nm, hl=[(0, 0), (0, 1), (0, 2), (0, 3)]), O("→"), P("sum", .20, mark=True))
F("If failures sometimes happen together, the sum counts those cases twice. The real chance is lower.", T("with overlap"), P("at most", .20, mark=True))
F("So the chance that any promise fails is never above the sum: 4 × 5% = 20%.", T("K * fail"), P("K", 4), O("×"), P("fail", .05), O("="), P("limit", .20, mark=True))
F("To keep 5% in total, allow each rule only a quarter of it.", T("fail / K"), P("each rule", .05 / 4, mark=True))
```

!def Union bound | The probability that at least one of several events happens is at most the sum of their probabilities. The events need not be independent.

Give each of the K rules a share of fail ÷ K, and put this into the formula of the last page:

!formula Gap for K rules | `gap = √(ln(2 × K ÷ fail) ÷ (2 × n))`. K is the number of rules in the list, n the number of rows, and fail the accepted chance that the promise breaks for any of them. With probability 1 − fail, every rule in the list has a true risk within this gap of its training risk.

The number of rules sits **inside a logarithm**. Ten times as many rules add only a little. The reason is the exponent in Hoeffding's formula: a few more rows make failures so rare that you can add up many more of them.

```python
import numpy as np
rng = np.random.default_rng(1)
n, fail = 200, 0.05
print("rules K   largest gap: middle   in 95% of cases   promised gap")
for K in [1, 10, 100, 1000]:
    wrong = rng.binomial(n, 0.30, (3000, K))               # 3,000 repeats, K rules, true risk 0.30
    largest = np.abs(wrong / n - 0.30).max(axis=1)
    promise = np.sqrt(np.log(2 * K / fail) / (2 * n))
    print(f"{K:7} {np.median(largest):21.3f} {np.quantile(largest, 0.95):17.3f} {promise:14.3f}")
```

```figure A thousand times more rules, but less than twice the promised gap
rng = np.random.default_rng(1); K = np.array([1, 3, 10, 30, 100, 300, 1000]); n = 200
q = [np.quantile(np.abs(rng.binomial(n, .3, (3000, k)) / n - .3).max(1), .95) for k in K]; k2 = np.logspace(0, 3, 50)
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.plot(k2, np.sqrt(np.log(2 * k2 / .05) / (2 * n)), color="#2F5BD3", lw=2.4); ax.plot(K, q, "o-", color="#16171B", lw=1.6, ms=5)
ax.set_xscale("log"); ax.set_ylim(0, .19); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1,000"]); ax.set_xlabel("number of rules K (200 rows)", fontsize=11); ax.set_ylabel("gap", fontsize=11)
ax.text(8, .142, "promised by the formula", color="#2F5BD3", fontsize=10.5, ha="center"); ax.text(60, .066, "simulated: not passed\nin 95% of the repeats", color="#16171B", fontsize=10.5, va="center")
for s in ("top", "right"): ax.spines[s].set_visible(False)
```

From 1 rule to 1,000 rules, the promise grows only from 0.096 to 0.163.

?check | You raise the number of rules from 100 to 10,000 and keep the rows. What happens to the promised gap? | It becomes 100 times larger | It becomes 10 times larger, since √100 is 10 | It stays the same | It grows a little, because K is inside a logarithm | 3 | ln(2 × 100 / 0.05) is 8.3 and ln(2 × 10,000 / 0.05) is 12.9. The square root of their ratio is 1.25.

---
Now the whole way, with the courier. The list has 300 rules of the form "late if km > ... or kg > ...". It was **fixed in advance**. We have 1,000 parcels. A set of 200,000 other parcels plays the role of "all parcels".

```python
import numpy as np
rng = np.random.default_rng(3)
def parcels(n):                                            # invented: late more often if far or heavy
    km, kg = rng.uniform(0, 100, n), rng.uniform(0, 30, n)
    return km, kg, rng.random(n) < 0.1 + 0.5 * (km > 60) + 0.2 * (kg > 20)
rules = [(far, heavy) for far in range(0, 100, 5) for heavy in range(0, 30, 2)]
def risk(rule, data):
    km, kg, late = data
    return np.mean(((km > rule[0]) | (kg > rule[1])) != late)
train, new = parcels(1000), parcels(200000)
best = min(rules, key=lambda r: risk(r, train))
gap = np.sqrt(np.log(2 * len(rules) / 0.05) / (2 * 1000))
print("rules:", len(rules), "| chosen: km >", best[0], "or kg >", best[1])
print("training risk", round(risk(best, train), 3), "| true risk", round(risk(best, new), 3))
print("promised gap ", round(gap, 3), "| real gap ", round(abs(risk(best, train) - risk(best, new)), 3))
print("best true risk in the list:", round(min(risk(r, new) for r in rules), 3))
print("simple rule 'never late':  ", round(new[2].mean(), 3))
```

The promise covers **every** rule in the list, so it also covers the chosen one. A sentence for the manager: "The rule is wrong for about 27 of 100 parcels, and with 95% confidence for no more than 34; calling every parcel punctual is wrong for 37."

There is a second result. The chosen rule is at most **2 × gap** worse than the best rule of the list: its own training risk can be too low by one gap, and the training risk of the best rule too high by one gap.

To plan the data, solve for n: `n = ln(2 × K ÷ fail) ÷ (2 × gap²)`, rounded up. For 500 rules, a gap of 0.05 and fail 0.05, you need 1,981 rows.

!warn What breaks the promise | The rows must be independent and come from the same source as the new cases. And the list must be fixed **before** you look at the data. If you look at a chart and then invent the rule "km > 63", K is not 1: count every rule that you could have invented.

!real Banks | A bank that tests 200 simple credit rules on old loans can use this formula to see how far the best result may be from the truth. It must add its own doubt about time: the customers of next year may differ from the old ones, and no formula for rows from one source covers this.

?check | A team promises a gap for 50 rules. Which fact breaks the promise? | The rules look similar to each other | Three quarters of the parcels arrive on time | The 2,000 rows are 40 daily records from each of 50 drivers, so many rows belong together | The formula was used with fail = 0.01 | 2 | Rows from one driver are alike, so 2,000 rows carry less information than 2,000 independent ones. Similar rules are no problem for the union bound.

!key Why a finite list generalises | One fixed rule: the gap shrinks with 1 / √n. K rules fixed in advance: only ln K is added. The promise covers the chosen rule too, if the rows are independent and come from the source where the rule will be used.

---
drill | risk

=== capacity | What can a family of models fit?
A list of 300 rules is finite. But "late if km > t" has a rule for every number t: infinitely many. The formula of topic 1 would promise an infinite gap. That is far too careful, because most of these rules do the same thing.

Take three parcels with 20, 45 and 70 km. The rules t = 50 and t = 51 give the same answers. Only four different **patterns** are possible: none late, only the 70 km, the last two, or all three.

So count patterns, not rules. The program does this for two families: a **threshold** (yes to the right of t) and an **interval** (yes between two limits, for example "the dose works between 20 and 40 mg").

```python
import numpy as np
from itertools import combinations_with_replacement
def patterns(n, kind):
    x = np.arange(1, n + 1)                                # n different points on a line
    cuts = np.arange(0.5, n + 1)                           # one cut in each space between points
    if kind == "threshold":
        made = {tuple(x > t) for t in cuts}
    else:
        made = {tuple((x > low) & (x < high)) for low, high in combinations_with_replacement(cuts, 2)}
    return len(made)
print("points  all patterns  thresholds  intervals")
for n in range(1, 7):
    print(f"{n:6} {2 ** n:13} {patterns(n, 'threshold'):11} {patterns(n, 'interval'):10}")
```

With n points there are 2ⁿ patterns of yes and no. Thresholds make only n + 1 of them, and intervals n × (n + 1) ÷ 2 + 1. For six points, intervals make 22 of 64.

?check | How many patterns can a threshold "yes if x > t" make on 9 different points? | 512 | 9 | 10 | 46, one for each pair of points plus one | 2 | The cut can lie in 10 places: before all the points, in one of the 8 spaces between them, or after all of them.

---
As long as a family makes **all** patterns on some set of points, it can fit any answers there, also pure noise. This idea has a name.

!def Shattering | A family of rules shatters a set of points if, for every possible assignment of yes and no to these points, at least one rule of the family gives exactly this assignment.

!def VC dimension | The size D of the largest set of points that the family can shatter. It is infinite if there is no largest size. VC stands for Vladimir Vapnik and Alexey Chervonenkis.

To show that the VC dimension is D you need two steps:

1. Find **one** set of D points that is shattered. You may choose the best positions.
2. Show that **no** set of D + 1 points is shattered.

```anim The VC dimension of intervals
D = lambda v, *a: pd.DataFrame([v], columns=["2", "5", "8"][:len(v)], index=["answer"])
F("Two points, 2 and 5. The interval should give every pattern. First: no, no.", T("interval 0 to 1"), P("x", D(["no", "no"])))
F("Only the first, only the second, or both: each time there is a fitting interval.", T("1 to 3, 4 to 6, 1 to 6"), P("1 to 3", D(["yes", "no"]), mark=[(0, 0)]), P("4 to 6", D(["no", "yes"]), mark=[(0, 1)]), P("1 to 6", D(["yes", "yes"]), mark=[(0, 0), (0, 1)]))
F("All four patterns work. Two points are shattered, so D is at least 2.", T("2 ** 2 = 4 patterns"), P("patterns", 4, mark=True))
F("Now three points. Try the pattern yes, no, yes.", T("which interval?"), P("x", D(["yes", "no", "yes"]), hl=[(0, 0), (0, 2)]))
F("An interval that holds 2 and 8 also holds 5. The pattern is impossible, for any three points.", T("no interval"), P("x", D(["yes", "yes!", "yes"]), hl=[(0, 1)]))
F("So no three points are shattered, and D = 2.", T("VC dimension"), P("D", 2, mark=True))
```

For the threshold "yes if x > t", one point can be yes or no. With two points, the pattern "left yes, right no" is impossible. So D = 1.

?check | A friend says: "Three points on one straight line cannot be shattered by lines in the plane, so their VC dimension is below 3." What is wrong? | Nothing, because one set that fails is enough | One other set of three points that works is enough for D ≥ 3 | Lines cannot shatter two points either | The VC dimension only exists for finite families of rules | 1 | For "at least 3" you may choose the positions freely. A triangle works.

---
**Lines in the plane.** Logistic regression with two columns separates yes from no with a straight line (lesson 3). The program asks for each pattern whether a line exists. `linprog` from SciPy searches for numbers that satisfy a list of linear conditions; status 0 means that it found some.

```python
import numpy as np
from itertools import product
from scipy.optimize import linprog
def can_separate(points, yes):
    """is there a line with score w1*x + w2*y + b >= 1 for yes and <= -1 for no?"""
    sign = np.where(yes, 1, -1)
    A = -sign[:, None] * np.column_stack([points, np.ones(len(points))])
    return linprog([0, 0, 0], A_ub=A, b_ub=-np.ones(len(points)), bounds=[(None, None)] * 3).status == 0
sets = {"3 points, a triangle": [(0, 0), (1, 0), (0, 1)],
        "3 points on one line": [(0, 0), (1, 1), (2, 2)],
        "4 points, a square": [(0, 0), (1, 0), (0, 1), (1, 1)],
        "4 points, one inside": [(0, 0), (4, 0), (0, 4), (1, 1)]}
for name, p in sets.items():
    p = np.array(p, float)
    made = [can_separate(p, np.array(c)) for c in product([False, True], repeat=len(p))]
    print(f"{name:21} {sum(made):2} of {len(made)} patterns")
```

```figure Three points can always be separated, four points cannot
fig, ax = plt.subplots(1, 3, figsize=(7, 2.9)); P = [np.array([(0, 0), (1, 0), (.5, .9)]), np.array([(0, 0), (1, 0), (0, 1), (1, 1)]), np.array([(0, 0), (1, 0), (.5, 1), (.5, .35)])]; C = [[1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1]]
for a, p, c, t in zip(ax, P, C, ["Triangle: a line\nworks every time", "Square: diagonal\npattern impossible", "One point inside:\nit cannot be alone"]):
    c = np.array(c, bool); a.scatter(*p[c].T, s=130, color="#2F5BD3", zorder=3); a.scatter(*p[~c].T, s=130, facecolor="white", edgecolor="#16171B", lw=1.8, zorder=3); a.set_xlim(-.3, 1.3); a.set_ylim(-.3, 1.35); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=10.5)
ax[0].plot([-.15, .75], [.75, -.25], color="#1F8A4F", lw=2.2); ax[1].plot([0, 1], [0, 1], color="#2F5BD3", lw=1.2, ls="--", zorder=1); ax[1].plot([0, 1], [1, 0], color="#16171B", lw=1.2, ls="--", zorder=1); ax[2].fill(*P[2][:3].T, color="#EAF0FF", zorder=0)
ax[0].set_xlabel("blue = yes, white = no", fontsize=9.5); fig.tight_layout()
```

The triangle gives all 8 patterns, so D is at least 3. For four points there are two cases, and both fail:

- The points form a four-sided figure. Give the two ends of one diagonal "yes" and the ends of the other "no". The diagonals cross, and a line cannot put the crossing point on both of its sides.
- One point lies inside the triangle of the other three, or on its edge. It cannot be "yes" alone, because each side of a line that holds all three corners also holds everything between them.

So lines in the plane have D = 3. With d columns, a linear rule has **D = d + 1**: one for each weight and one for the bias.

!warn Weights are not always the right count | For linear rules, D equals the number of weights plus the bias. This is not a general law. The family "yes if sin(w × x) > 0" has a single weight, and its VC dimension is infinite: a fast enough wave fits any pattern on well-chosen points.

?check | A bank uses a linear rule with 20 columns and a bias. What is its VC dimension? | 20 | 2²⁰ | 40 | 21 | 3 | For linear rules it is the number of columns plus 1.

---
Vapnik and Chervonenkis showed that a finite D is enough for a promise. For n above D, the number of patterns grows only like n to the power D, no longer like 2ⁿ. So the logarithm of the number of patterns can take the place of ln K.

!formula One form of the VC bound | `gap = √(8 ÷ n × ln(4 × ((2 × n)^D + 1) ÷ fail))`. Here n is the number of independent rows, D the VC dimension and fail the accepted chance of failure. With probability 1 − fail, no rule of the family has a larger distance between training risk and true risk. Other books have other constants.

In short, the gap behaves like √(D ÷ n × ln n). What counts is the number of rows **for each unit of D**. The next program compares the promise with the real gap for lines.

```python
import numpy as np
rng = np.random.default_rng(0)
def data(n):                                               # two columns, 20% of the answers flipped
    X = rng.normal(size=(n, 2))
    return X, (X[:, 0] + X[:, 1] > 0) ^ (rng.random(n) < 0.2)
lines = rng.normal(size=(500, 3))                          # 500 random lines stand for "all lines"
def risks(X, y):
    return np.mean((X @ lines[:, :2].T + lines[:, 2] > 0) != y[:, None], axis=0)
true = risks(*data(20000))
print("rows   largest real gap   VC promise")
for n in [100, 1000, 10000]:
    real = np.abs(risks(*data(n)) - true).max()
    promise = np.sqrt(8 / n * np.log(4 * ((2 * n) ** 3 + 1) / 0.05))
    print(f"{n:5} {real:14.3f} {promise:16.3f}")
```

For 100 rows the formula promises a gap of at most 1.27. An error rate is never above 1, so this says nothing. **What the bounds say:** with limited capacity, learning works at all, and the need for rows grows in step with D. **What they do not say:** how large your gap is. For that, use a test set or cross-validation (lesson 6).

?check | The VC formula gives 0.8 for your model, and the test set shows a gap of 0.03. What do you tell the team? | The test set must be wrong, because it contradicts a proven formula | The model is useless, because its error can be 80% | Nothing is wrong: the formula is a limit for the worst case | The model has too few weights | 2 | The formula must hold for every source of data and every rule of the family. 0.03 is below 0.8, so the two agree.

---
Lesson 6 mentioned **double descent**: a very large model can become better again. Here you can see it. The model makes random bent columns from five sensor values and fits a line on them. When many weights fit equally well, `lstsq` takes those with the smallest sum of squares.

```python
import numpy as np
rng = np.random.default_rng(3)
def data(n):
    X = rng.normal(size=(n, 5))                          # five scaled sensor values
    return X, X[:, 0] + np.sin(2 * X[:, 1]) + 0.5 * X[:, 2] ** 2 + rng.normal(0, 0.5, n)
X, y = data(60)
X_new, y_new = data(2000)
print("columns   training error   error on new rows (middle of 20 runs)")
for width in [5, 20, 60, 200, 2000]:
    train, new = [], []
    for run in range(20):
        W, b = rng.normal(size=(5, width)), rng.normal(size=width)
        F, F_new = np.maximum(X @ W + b, 0), np.maximum(X_new @ W + b, 0)      # bent columns
        w = np.linalg.lstsq(F, y, rcond=None)[0]
        train.append(np.mean((F @ w - y) ** 2))
        new.append(np.mean((F_new @ w - y_new) ** 2))
    print(f"{width:7} {np.median(train):14.3f} {np.median(new):14.2f}")
print("always the training mean:", round(np.mean((y_new - y.mean()) ** 2), 2))
```

```figure The error on new rows has a peak where the model just fits every row
rng = np.random.default_rng(3)
def data(n):
    X = rng.normal(size=(n, 5)); return X, X[:, 0] + np.sin(2 * X[:, 1]) + .5 * X[:, 2] ** 2 + rng.normal(0, .5, n)
X, y = data(60); Z, z = data(1000); S = [5, 8, 12, 20, 30, 40, 50, 60, 72, 90, 120, 200, 400, 1000, 2000]; T, N = [], []
for s in S:
    a, c = [], []
    for r in range(20):
        W, b = rng.normal(size=(5, s)), rng.normal(size=s); F, G = np.maximum(X @ W + b, 0), np.maximum(Z @ W + b, 0); w = np.linalg.lstsq(F, y, rcond=None)[0]; a.append(np.mean((F @ w - y) ** 2)); c.append(np.mean((G @ w - z) ** 2))
    T.append(np.median(a)); N.append(np.median(c))
fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax.plot(S, N, "o-", color="#B42318", ms=4, lw=2); ax.plot(S, np.maximum(T, .012), color="#2F5BD3", lw=2); ax.axvline(60, color="#8A92A6", ls="--", lw=1.2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(.012, 400); ax.set_xticks([5, 20, 60, 200, 2000]); ax.set_xticklabels(["5", "20", "60", "200", "2,000"]); ax.minorticks_off(); ax.set_yticks([.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
ax.set_xlabel("columns made from the sensors", fontsize=11); ax.set_ylabel("error (log scale)", fontsize=11); ax.text(66, 200, "60 rows = 60 columns", fontsize=10, color="#16171B"); ax.text(420, 2.0, "new rows", color="#B42318", fontsize=10.5); ax.text(7, .3, "training rows", color="#2F5BD3", fontsize=10.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
```

With 60 columns and 60 rows there is exactly one way to fit every row, and it needs huge weights. The error on new rows jumps to 146. With 2,000 columns there are many ways, and the smallest weights make a calm curve: the error falls to 0.80, below the 1.41 of the model with 20 columns.

So the number of weights alone does not tell you how a model behaves. **Which** solution the training chooses matters too. This is no reason to always take the largest model: the peak is real, and a penalty (lesson 6) usually lowers it.

!key Capacity | Count the patterns, not the rules. The VC dimension D is the largest number of points that can get every pattern. Bounds explain why rows per unit of D matter; a test set tells you how large the gap is.

---
drill | capacity

=== convex | One valley or many
Training looks for the weights with the lowest loss. Will gradient descent find them, or stop in a wrong place? It depends on the **shape** of the loss.

Take two points on the curve of a loss and join them with a straight line, a **chord**. If the curve never lies above any chord, it has the shape of a bowl.

By hand: loss = w², with the points w = 0 and w = 4. The losses are 0 and 16. Half way, the chord has the value 8, and the curve has 2² = 4. The curve lies below.

!def Convex function | A function f is convex if, for all points v and w and every share q from 0 to 1, f(q × v + (1 − q) × w) ≤ q × f(v) + (1 − q) × f(w). In a picture, the curve never lies above a chord.

!def Local and global minimum | At a local minimum, no point close by has a lower value. At a global minimum, no point at all has a lower value.

Why is this useful? In a convex loss, **every local minimum is a global one**. Suppose that a lower point existed somewhere. The chord to it would go down from the first step, and the curve lies on or below it. Then the place where you stand would not be a minimum.

```python
import numpy as np
losses = {"squared loss": lambda w: (3 * w - 2) ** 2,
          "log loss": lambda w: np.log(1 + np.exp(-2 * w)),
          "sigmoid, then squared loss": lambda w: (1 / (1 + np.exp(-2 * w)) - 1) ** 2}
rng = np.random.default_rng(0)
v, w, q = rng.uniform(-6, 6, 10000), rng.uniform(-6, 6, 10000), rng.random(10000)
for name, loss in losses.items():
    curve = loss(q * v + (1 - q) * w)
    chord = q * loss(v) + (1 - q) * loss(w)
    print(f"{name:27} curve above the chord in {np.mean(curve > chord + 1e-9):.0%} of the tests")
```

Each line is the loss of one row with one weight. The first two are convex. A random test cannot prove this, but one failure is enough to disprove it, as in the third line. That is one more reason why logistic regression uses the log loss (lesson 3).

?check | A loss is 10 at w = 0 and 6 at w = 4. At w = 2 it is 9. What does this show? | The loss is not convex | The loss is convex | The lowest point lies at w = 2 | Nothing, because more than three points are always needed | 0 | The chord has the value 8 at w = 2, and the curve lies above it with 9. One such case is enough.

---
A quicker test uses the **curvature**: how fast the slope itself changes. For one weight it is the second derivative.

- One weight: the loss is convex if the curvature is never negative.
- Several weights: the curvatures form a square table, the **Hessian matrix** H. The loss is convex if no **eigenvalue** of H is negative anywhere. Data Science lesson 9 used eigenvalues for the spread along special directions. Here they are the curvatures along special directions.

For the squared loss, H = 2 × Xᵀ @ X ÷ n. It never has a negative eigenvalue, and it does not depend on the weights. Adding losses keeps them convex, so a mean over rows is convex too. A ridge penalty alpha × w² adds 2 × alpha to every eigenvalue.

Where the slope is 0, you may stand at a minimum, a maximum or a **saddle point** (down in one direction, up in another). In a convex loss, slope 0 always means a global minimum. Neural networks and k-means (lesson 16) have no convex loss. There the **starting point** decides:

```python
loss = lambda w: w ** 4 - 3 * w ** 2 + w
slope = lambda w: 4 * w ** 3 - 6 * w + 1
for start in [-2.0, 0.0, 0.5, 2.0]:
    w = start
    for _ in range(200):
        w -= 0.05 * slope(w)
    print(f"start {start:4}: ends at w = {w:.2f}, loss {loss(w):.2f}, curvature {12 * w ** 2 - 6:.1f}")
```

Two starts end in the global minimum with loss −3.51. Two end in a local minimum with loss −1.07. The slope is 0 at both, so gradient descent cannot notice the difference. The usual remedy is several starts.

?check | Two colleagues train the same ridge regression, with alpha above 0 and very many steps, from different starting weights. What do you expect? | Different weights, because the start decides | The same weights | The same loss, but different weights | No result, because ridge has no lowest point | 1 | The penalty makes every curvature positive. Such a bowl has exactly one lowest point.

---
**The largest safe learning rate.** Take the simplest bowl: loss = c × w² ÷ 2. Its curvature is c, its slope is c × w, and its lowest point is 0. One step of gradient descent gives

`new w = w − rate × c × w = (1 − rate × c) × w`.

So each step multiplies w by the same factor, 1 − rate × c. The distance to the bottom shrinks only if this factor lies between −1 and 1, and that means **rate < 2 ÷ c**.

```anim Four learning rates in a bowl with curvature 4
def path(r): return np.array([round((1 - 4 * r) ** i, 3) for i in range(5)])
F("The curvature is c = 4, and we start at w = 1. With rate 0.1 the factor is 1 − 0.4 = 0.6.", T("w = (1 - rate * 4) * w"), P("w after 0 to 4 steps", path(.1)))
F("Rate 0.25: the factor is 0. One step reaches the bottom. This is the best rate, 1 / c.", T("1 - 0.25 * 4 = 0"), P("w", path(.25), mark=[(0, 1)]))
F("Rate 0.4: the factor is −0.6. Each step jumps over the bottom, but the distance shrinks.", T("1 - 0.4 * 4 = -0.6"), P("w", path(.4)))
F("Rate 0.5 = 2 / c: the factor is −1. The weight jumps between two points for ever.", T("1 - 0.5 * 4 = -1"), P("w", path(.5), hl=np.ones(5, bool)))
F("Rate 0.6 is above the limit. The factor is −1.4, and the distance grows.", T("1 - 0.6 * 4 = -1.4"), P("w", path(.6), hl=np.ones(5, bool)))
```

With several weights there is one factor for each special direction, and the same rate must work for all. The **steepest** direction decides.

!formula Limit of the learning rate | `rate < 2 ÷ λmax`. λmax is the largest eigenvalue of the curvature matrix H. For the squared loss, H = 2 × Xᵀ @ X ÷ n. X contains the column of ones for the bias, and n is the number of rows.

```python
import numpy as np
rng = np.random.default_rng(2)
X = np.column_stack([np.ones(200), rng.normal(size=(200, 2))])    # ones, and two scaled columns
y = X @ [10, 3, -2] + rng.normal(0, 1, 200)
H = 2 * X.T @ X / 200
limit = 2 / np.linalg.eigvalsh(H).max()
best = np.linalg.solve(X.T @ X, X.T @ y)
print("eigenvalues of H:", np.linalg.eigvalsh(H).round(2), "| limit:", round(limit, 3))
for factor in [0.5, 0.99, 1.01]:
    w = np.zeros(3)
    for _ in range(1000):
        w = w - factor * limit * 2 * X.T @ (X @ w - y) / 200
    print(f"rate = {factor} x limit: distance to the best weights {np.abs(w - best).max():.2g}")
```

At 99% of the limit, the weights end within 0.00000001 of the best ones. At 101%, they are two billion away.

For the log loss, the curvature of a row is p × (1 − p) × x², and p × (1 − p) is never above 0.25. So use H = Xᵀ @ X ÷ (4 × n) there. The rate 2 ÷ λmax of this matrix is safe, though often smaller than necessary.

?check | The curvature matrix has the eigenvalues 0.5, 4 and 20. Which learning rate is safe, but only just? | 0.09 | 0.11 | 0.45 | 3.9, just below 2 / 0.5 | 0 | The limit is 2 / 20 = 0.1. The steepest direction decides.

---
The steepest direction limits the rate, and then the **flattest** direction must live with it. This is the slow part.

!def Condition number | κ = λmax ÷ λmin, the largest divided by the smallest eigenvalue of the curvature matrix (λmin above 0). It is 1 for a round bowl and large for a long, narrow valley.

With the best fixed rate, 2 ÷ (λmax + λmin), each step multiplies the distance by at most (κ − 1) ÷ (κ + 1). For κ = 1, one step is enough. For κ = 100 the factor is 0.98, and each further decimal place costs about 115 steps.

```python
import numpy as np
rng = np.random.default_rng(4)
area, people = rng.uniform(40, 200, 300), rng.integers(1, 7, 300)
rooms = area / 25 + rng.normal(0, 0.3, 300)              # almost the same information as area
use = 2 + 0.05 * area + 1.5 * people + rng.normal(0, 1, 300)
def study(name, X, scale):
    if scale: X = (X - X.mean(axis=0)) / X.std(axis=0)
    A = np.column_stack([np.ones(300), X])
    e = np.linalg.eigvalsh(2 * A.T @ A / 300)
    lowest = np.mean((A @ np.linalg.lstsq(A, use, rcond=None)[0] - use) ** 2)
    w, steps = np.zeros(A.shape[1]), 0
    while np.mean((A @ w - use) ** 2) > 1.001 * lowest and steps < 20000:
        w, steps = w - 1 / e.max() * 2 * A.T @ (A @ w - use) / 300, steps + 1
    print(f"{name:28} condition number {e.max() / e.min():7.0f}   steps {steps}")
study("raw: area, people", np.column_stack([area, people]), False)
study("scaled: area, people", np.column_stack([area, people]), True)
study("scaled: area, people, rooms", np.column_stack([area, people, rooms]), True)
```

This explains the first page of the lesson. The raw columns have a condition number of 237,404, and 20,000 steps are not enough. Scaling makes it almost 1, and two steps bring the loss within 0.1% of the lowest value.

```figure Scaling turns a narrow valley into a round bowl
fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.3)); g = np.linspace(-1.25, 1.25, 200); U, V = np.meshgrid(g, g)
for a, c, t in zip(ax, [(1, 25), (1, 1.3)], ["κ = 25: zigzag,\nand still far away", "κ = 1.3: almost\nstraight to the bottom"]):
    L = (c[0] * U ** 2 + c[1] * V ** 2) / 2; a.contour(U, V, L, levels=np.array([.02, .08, .2, .4, .7]) * (c[1] if c[1] > 2 else 1), colors="#B9BDC7", linewidths=1); w = np.array([-1.1, .8 if c[1] < 2 else .35]); p = [w]
    for _ in range(12): w = w - 1.9 / (c[0] + c[1]) * np.array(c) * w if c[1] > 2 else w - .8 * np.array(c) * w; p.append(w)
    p = np.array(p); a.plot(*p.T, "o-", color="#2F5BD3", ms=3.5, lw=1.5); a.scatter([0], [0], marker="*", s=110, color="#1F8A4F", zorder=4); a.set_title(t, fontsize=10.5); a.set_xticks([]); a.set_yticks([]); a.set_xlabel("weight 1", fontsize=10); a.set_ylabel("weight 2", fontsize=10)
fig.tight_layout()
```

The third line of the output is a warning. Scaling corrects different **units**. It does not remove **related columns**: with the number of rooms, κ is 150 again, and 176 steps are needed. Then leave out one of the columns, add a ridge penalty, or use a method that handles narrow valleys, such as momentum or L-BFGS (next topics).

!real Hospitals | A hospital that trains one model on age in years and on blood cell counts in the thousands should scale first. Otherwise the training may stop early with a poor model, and the team may blame the data.

?check | Scaled columns, but κ = 5,000. What is the most likely reason? | The learning rate is too small | The rows are not in random order | Two columns say almost the same | The outcome was not scaled | 2 | κ depends on the columns only, not on the rate, the order of the rows or the outcome. Nearly equal columns give a very flat direction.

!key The shape decides | Convex means that any minimum is the global one. The rate must stay below 2 ÷ λmax. The number of steps grows with κ = λmax ÷ λmin. Scale the columns, and look for related ones.

---
drill | convex

=== sgd | Learning from small batches
Lesson 2 introduced mini-batches: use B rows for each step, not all n. One pass over all rows is an epoch. Now we ask what this costs.

The slope from a batch is an **estimate** of the slope from all rows. If the batch is drawn at random, the estimate is right on average.

!formula Noise of a batch slope | `spread = σ ÷ √B`. σ is the standard deviation of the slopes of single rows, and B is the number of rows in the batch, drawn at random. The formula has the form of a standard error, because the batch slope is a mean of B values.

```python
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=10000)
y = 3 * x + rng.normal(0, 2, 10000)
w = 1.0
each = 2 * (w * x - y) * x                               # the slope from every single row
print(f"slope from all rows: {each.mean():.2f}")
print("batch   mean of the slopes   spread   formula")
for B in [1, 10, 100, 1000]:
    s = np.array([each[rng.integers(0, 10000, B)].mean() for _ in range(4000)])
    print(f"{B:5} {s.mean():14.2f} {s.std():13.2f} {each.std() / np.sqrt(B):9.2f}")
```

A batch of 100 rows costs 100 times the work of one row, but its noise is only 10 times smaller. So **many cheap, noisy steps** usually beat a few exact ones, at least at the start, when any step in roughly the right direction helps.

!def Stochastic gradient descent (SGD) | Gradient descent in which each step uses the slope from a randomly drawn row or mini-batch as an estimate of the slope from all rows.

In lesson 2, SGD meant one row per step. Many texts use the name for any batch size, and we do so from here on.

?check | With batches of 25 rows the spread of the slope is 0.8. What is it with batches of 400 rows? | 0.05 | 0.4 | 3.2 | 0.2 | 3 | 400 is 16 times 25, and √16 = 4. So the spread is 0.8 / 4 = 0.2.

---
**The noise floor.** Close to the bottom, the real slope is almost 0, but the noise is still there. With a constant rate, the weights never settle: they keep jumping around the lowest point.

```python
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=2000)
y = 3 * x + rng.normal(0, 2, 2000)
best = (x * y).sum() / (x * x).sum()                     # the lowest point, directly
plans = {"constant 0.2": lambda t: 0.2, "constant 0.02": lambda t: 0.02,
         "0.2 / (1 + t / 20)": lambda t: 0.2 / (1 + t / 20)}
print("mean distance from the best weight (300 runs)")
print("rate                  step 10  step 100  step 1000")
for name, rate in plans.items():
    w, line = np.zeros(300), []                          # 300 runs side by side
    for t in range(1000):
        i = rng.integers(0, 2000, (300, 10))             # a batch of 10 rows for each run
        w -= rate(t) * (2 * (w[:, None] * x[i] - y[i]) * x[i]).mean(axis=1)
        if t + 1 in (10, 100, 1000): line.append(np.abs(w - best).mean())
    print(f"{name:20}" + "".join(f"{v:9.3f}" for v in line))
```

```figure A constant rate stops improving, a falling rate goes on
rng = np.random.default_rng(0); x = rng.normal(size=2000); y = 3 * x + rng.normal(0, 2, 2000); best = (x * y).sum() / (x * x).sum(); fig, ax = plt.subplots(figsize=(6.2, 3.5))
for f, c, l, pos in [(lambda t: .2, "#B42318", "constant 0.2", (1100, .24)), (lambda t: .02, "#8A92A6", "constant 0.02", (1100, .075)), (lambda t: .2 / (1 + t / 20), "#2F5BD3", "falling", (1100, .034))]:
    w, d = np.zeros(300), []
    for t in range(1000):
        i = rng.integers(0, 2000, (300, 10)); w = w - f(t) * (2 * (w[:, None] * x[i] - y[i]) * x[i]).mean(1); d.append(np.abs(w - best).mean())
    ax.plot(np.arange(1, 1001), d, color=c, lw=2); ax.text(*pos, l, color=c, fontsize=10.5, va="center")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 9000); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1,000"]); ax.set_yticks([.03, .1, .3, 1, 3]); ax.set_yticklabels(["0.03", "0.1", "0.3", "1", "3"]); ax.minorticks_off(); ax.set_xlabel("step", fontsize=11); ax.set_ylabel("distance from the best weight", fontsize=11)
for s in ("top", "right"): ax.spines[s].set_visible(False)
```

The rate 0.2 is fast, but it stops at a distance of about 0.24. The rate 0.02 gets three times closer, but it needs more steps. The falling rate is fast at first and exact at the end.

!def Learning-rate schedule | A rule, fixed before training or driven by the validation loss, that gives the learning rate for each step.

| Schedule | Rule | Typical use |
|---|---|---|
| inverse | start ÷ (1 + t ÷ t₀), with t₀ chosen by you | convex problems, theory |
| step | divide by 10 after fixed epochs | image models |
| cosine or linear | fall smoothly to 0 at the last step | when the number of steps is known |
| warm-up | rise from near 0 in the first steps, then fall | large networks, where early slopes are wild |

?check | The training loss falls fast and then moves up and down around one level. The rate is constant. What is the best next step? | Use smaller batches, so that each step is cheaper | Lower the learning rate from here on | Raise the learning rate to jump out | Start again with other starting weights | 1 | The steps have reached the noise floor. A smaller rate, or larger batches, lowers it.

---
**Momentum.** In a narrow valley the slope across the valley changes its sign again and again, while the slope along the valley always points the same way. So remember old slopes: what changes sign cancels, and what stays adds up.

!formula Momentum | `u = beta × u + slope`, then `w = w − rate × u`. u is the memory of the slopes and starts at 0. beta is a number from 0 to below 1, often 0.9. With beta = 0 this is plain gradient descent.

```anim Momentum by hand, with beta = 0.9
def mem(g):
    u, o = 0, []
    for v in g: u = .9 * u + v; o.append(round(u, 3))
    return np.array(o)
same, alt = np.array([2, 2, 2, 2]), np.array([2, -2, 2, -2])
F("Along the valley, the slope is 2 in each step. The memory starts at 0.", T("u = 0.9 * 0 + 2"), P("slopes", same, hl=[(0, 0)]), O("→"), P("u", 2.0, mark=True))
F("Step 2: keep 90% of the memory and add the new slope.", T("u = 0.9 * 2 + 2 = 3.8"), P("slopes", same, hl=[(0, 1)]), O("→"), P("u", mem(same)[:2], mark=[(0, 1)]))
F("After four steps the memory is 6.878, more than three times the slope. In the end it reaches 2 / (1 − 0.9) = 20.", T("u = 0.9 * u + 2"), P("u", mem(same), mark=[(0, 3)]))
F("Across the valley, the slope changes its sign.", T("u = 0.9 * 2 - 2 = -0.2"), P("slopes", alt), P("u", mem(alt)[:2], mark=[(0, 1)]))
F("Here the memory stays small. The movement across the valley almost cancels.", T("u = 0.9 * u + slope"), P("u", mem(alt), mark=np.ones(4, bool)))
```

If the slope stays the same, u grows to slope ÷ (1 − beta), because 1 + beta + beta² + ... = 1 ÷ (1 − beta). With beta = 0.9, the steps along the valley become **ten times longer**.

```python
import numpy as np
curvature = np.array([1.0, 100.0])                       # loss = (1 * w1^2 + 100 * w2^2) / 2
def steps(rate, beta):
    w, u, t = np.array([10.0, 1.0]), np.zeros(2), 0
    while np.sum(curvature * w ** 2) / 2 > 1e-6 and t < 5000:
        u = beta * u + curvature * w
        w, t = w - rate * u, t + 1
    return t if t < 5000 else "never"
best = 2 / 101                                           # best rate for plain descent
print("plain descent, best rate:", steps(best, 0), "steps")
for beta in [0.5, 0.8, 0.9, 0.99]:
    print(f"momentum {beta:4}, same rate:", steps(best, beta), "steps")
print("rate 0.021: plain", steps(0.021, 0), "| momentum 0.9", steps(0.021, 0.9))
```

Here κ is 100. Plain descent needs 461 steps, and momentum with beta 0.8 needs 81. Too much memory is bad: with 0.99 the weights swing around the bottom for 1,413 steps.

Two facts from theory explain the table. The limit of the rate rises from 2 ÷ λmax to **(2 + 2 × beta) ÷ λmax**, so 0.021 works with momentum although it is above 2 ÷ 100. And with the best settings, the steps grow with √κ, not with κ.

!warn Momentum also multiplies your learning rate | With beta = 0.9 the long-run step is ten times the plain one. If you add momentum to a tuned SGD on noisy batches, start with a rate about ten times lower.

!real Shops | An online shop that trains its product ranking on billions of clicks cannot use all rows for each step. It can train with mini-batches, momentum and a falling rate, and first test the rates on 1% of the data.

?check | The slope stays at 3 for a very long time, with beta = 0.8 and rate 0.1. How long is each step in the end? | 0.3 | 3 | 1.5 | 0.24, since 80% of each step is kept | 2 | The memory reaches 3 / (1 − 0.8) = 15. Times the rate 0.1, this is 1.5.

!key SGD | A batch slope is right on average, with noise σ ÷ √B. A constant rate leaves a noise floor, so let the rate fall. Momentum adds up steady slopes and cancels changing ones.

---
drill | sgd

=== adam | Adam, and an honest comparison
Lessons 2 and 3 gave the slopes without a proof. Every optimiser starts from them, so here is the proof, for one row with the score z = w × x + b.

**The chain rule in words:** if z changes by a little, the loss changes by (slope of the loss for z) times as much. If w changes by a little, z changes by x times as much. So the slope for w is the product: **(slope for z) × x**. For b, the second factor is 1.

- **Squared loss** (z − y)². Its slope for z is 2 × (z − y), by the rule for squares. So the slope for w is `2 × (z − y) × x`.
- **Log loss**, with p = sigmoid(z). For y = 1 the loss is −ln(p), with the slope −1 ÷ p. For y = 0 it is −ln(1 − p), with the slope 1 ÷ (1 − p). Both together are (p − y) ÷ (p × (1 − p)). The sigmoid has the slope p × (1 − p). In the product, p × (1 − p) cancels, and `p − y` is left. So the slope for w is `(p − y) × x`.

This cancelling is the reason why the log loss still pulls strongly on a very wrong answer. The mean over all rows gives the matrix forms `2 × Xᵀ @ (z − y) ÷ n` and `Xᵀ @ (p − y) ÷ n`. We check both with tiny steps, as in lesson 3.

```python
import numpy as np
X = np.array([[1.0, 2], [1, 4], [1, 5]])                 # ones, and one feature
w = np.array([0.5, 0.1])
def sigmoid(z): return 1 / (1 + np.exp(-z))
def squared(w, y): return np.mean((X @ w - y) ** 2)
def log_loss(w, y):
    p = sigmoid(X @ w)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
def tiny_steps(loss, w, y, h=1e-6):
    return np.array([(loss(w + h * e, y) - loss(w - h * e, y)) / (2 * h) for e in np.eye(2)])
y = np.array([3.0, 4, 7])
print("squared loss: formula", (2 * X.T @ (X @ w - y) / 3).round(4), " tiny steps", tiny_steps(squared, w, y).round(4))
y = np.array([0.0, 1, 1])
print("log loss:     formula", (X.T @ (sigmoid(X @ w) - y) / 3).round(4), " tiny steps", tiny_steps(log_loss, w, y).round(4))
```

?check | One row has x = 3, y = 1 and the chance p = 0.6. What is the slope of its log loss for w? | −1.2 | 1.2 | −0.4 | 1.8, which is the chance times the feature | 0 | (p − y) × x = (0.6 − 1) × 3 = −1.2. The weight will rise.

---
Until now, all weights shared one learning rate. That is a problem if some slopes are much smaller than others, for example for a yes/no column that is "yes" in one row of 200. **Give each weight its own rate, made from its own past slopes.**

!formula AdaGrad and RMSProp | AdaGrad: `s = s + g²`. RMSProp: `s = beta2 × s + (1 − beta2) × g²`. Then both: `w = w − rate × g ÷ (√s + tiny)`. g is the present slope of this weight, s is its memory of squared slopes and starts at 0, beta2 is a share close to 1, and tiny (such as 0.00000001) prevents a division by 0.

Why divide by √s? s holds squares, so √s has the size of a typical slope. The quotient g ÷ √s then has no unit, and weights with large and with small slopes move at a similar speed.

Take a weight whose slope is always 4. With AdaGrad, s is 16, 32, 48, ..., and the steps are rate × 1, rate × 0.71, rate × 0.58, ... After t steps the step is rate ÷ √t. AdaGrad therefore has a built-in falling schedule. In a long training, its steps can become too short to reach the goal.

RMSProp forgets old slopes. With beta2 = 0.9, s moves towards 16, and the step stays near the rate. The next page puts RMSProp and momentum together.

?check | The slope of a weight is 5 in every step. With AdaGrad and rate 0.1, how long is step 25? | 0.5 | 0.02 | 0.1 | 0.004 | 1 | s = 25 × 25 = 625, and √625 = 25. The step is 0.1 × 5 / 25 = 0.02, which is 0.1 / √25.

---
**Adam** (Diederik Kingma and Jimmy Ba, 2014) keeps two memories for each weight: the average slope `a`, as in momentum, and the average squared slope `s`, as in RMSProp. The paper calls them m and v.

!formula Adam | `a = beta1 × a + (1 − beta1) × g` and `s = beta2 × s + (1 − beta2) × g²`. Correct the start: `a_fair = a ÷ (1 − beta1^t)` and `s_fair = s ÷ (1 − beta2^t)`. Then `w = w − rate × a_fair ÷ (√s_fair + tiny)`. g is the slope and t = 1, 2, 3, ... is the step. Usual values are beta1 = 0.9, beta2 = 0.999 and tiny = 0.00000001.

Why the correction? Both memories start at 0, so at first they are far too small. After step 1, a is only 0.1 × g. Dividing by 1 − 0.9 = 0.1 gives g back. Later beta1^t is almost 0, and the correction disappears.

```anim Two steps of Adam by hand
F("The first slope is g = 6. Both memories start at 0.", T("a = 0.9 * 0 + 0.1 * 6"), P("g", 6.0, hl=True), O("→"), P("a", .6, mark=True))
F("The squared slope is 36. Its memory takes only a thousandth of it.", T("s = 0.999 * 0 + 0.001 * 36"), P("g²", 36.0, hl=True), O("→"), P("s", .036, mark=True))
F("Correct the start. Divide by 1 − 0.9 = 0.1 and by 1 − 0.999 = 0.001.", T("a / 0.1 and s / 0.001"), P("a_fair", 6.0, mark=True), P("s_fair", 36.0, mark=True))
F("Divide: 6 / √36 = 1. With rate 0.1 the weight moves by 0.1. A slope of 600 would give the same first step.", T("0.1 * 6 / 6"), P("w", 5.0), O("→"), P("w", 4.9, mark=True))
F("The second slope is −2. The average slope is still positive: Adam remembers.", T("a = 0.9 * 0.6 + 0.1 * -2 = 0.34"), P("a_fair = 0.34 / 0.19", round(.34 / .19, 3), mark=True))
F("The second memory gives s_fair = 19.99 and a root of 4.471. The step is 0.1 × 1.789 / 4.471 = 0.04.", T("s = 0.999 * 0.036 + 0.001 * 4"), P("w", 4.9), O("→"), P("w", round(4.9 - .1 * (.34 / .19) / np.sqrt((.999 * .036 + .004) / .001999), 3), mark=True))
```

```python
import numpy as np
def adam(slope, w, rate, steps, beta1=0.9, beta2=0.999, tiny=1e-8, show=False):
    a, s = np.zeros_like(w), np.zeros_like(w)
    for t in range(1, steps + 1):
        g = slope(w)
        a = beta1 * a + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g ** 2
        a_fair, s_fair = a / (1 - beta1 ** t), s / (1 - beta2 ** t)
        w = w - rate * a_fair / (np.sqrt(s_fair) + tiny)
        if show: print(f"step {t}: slopes {g.round(1)}   new w {w.round(3)}")
    return w
valley = lambda w: np.array([1.0, 100.0]) * w            # the narrow valley again
start = np.array([10.0, 1.0])
adam(valley, start, 0.1, 3, show=True)
for rate in [0.01, 0.1]:
    print(f"rate {rate}: distance after 300 steps {np.abs(adam(valley, start, rate, 300)).max():.4f}")
```

The slopes are 10 and 100, but both weights move by 0.1. **The rate is now roughly the length of a step**, in the unit of the weight. This makes Adam easier to set up: the same rate often works on different problems. But it must still be tuned. With rate 0.01, 300 steps cannot cover a distance of 10.

?check | What does the first step of Adam depend on, if tiny is ignored? | On the size of the slope: a double slope gives a double step | On the number of rows | On beta1 and beta2 only | On the rate and on the sign of the slope | 3 | After the correction, a_fair = g and √s_fair is the size of g. The quotient is +1 or −1.

---
**Adam and weight decay.** Lesson 6 added a penalty that pulls the weights towards 0. In plain SGD, you can add `decay × w` to the slope or shrink the weight directly: the result is the same. In Adam it is not. A penalty inside the slope is divided by √s too, so weights with large, noisy slopes are hardly pulled.

!def AdamW | Adam with decoupled weight decay: the slope g contains only the loss, and in each step the weight is also reduced by rate × decay × w, which is not divided by √s.

```python
import numpy as np
def train(decoupled, decay=0.1, rate=0.01, steps=4000):
    rng = np.random.default_rng(0)
    w, a, s, path = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2), []
    for t in range(1, steps + 1):
        g = rng.normal(0, [10, 0.1])                     # pure noise: large for w1, small for w2
        if not decoupled: g = g + decay * w
        a, s = 0.9 * a + 0.1 * g, 0.999 * s + 0.001 * g ** 2
        push = a / (1 - 0.9 ** t) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
        w = w - rate * push - (rate * decay * w if decoupled else 0)
        path.append(np.abs(w))
    return np.mean(path[-1000:], axis=0).round(2)
print("start: both weights 1. The data says nothing, so both should go to 0.")
print("Adam with the penalty in the slope:", train(False))
print("AdamW:                             ", train(True))
```

With the penalty in the slope, the first weight stays at 0.79, although only noise supports it. AdamW treats both alike. Ilya Loshchilov and Frank Hutter described this in 2017.

?check | You use Adam and want every weight to shrink by the same share in each step. What do you choose? | Adam with alpha × w² added to the loss | AdamW | A larger beta2 | Adam without the correction of the start | 1 | Only the decoupled decay is not divided by the memory of the squared slopes.

---
**Which optimiser is best?** A comparison is fair only if every method gets the same data, the same number of passes, and **the same tuning**. We train a logistic regression on two invented tables. **L-BFGS** is a different kind of method: it uses all rows in each step, learns the curvature from past slopes, and finds its step length alone.

```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit                              # the sigmoid, safe for large scores
rng = np.random.default_rng(0)
n, B, epochs = 4000, 50, 5
related = rng.normal(size=(n, 3)) @ rng.normal(size=(3, 12)) + 0.3 * rng.normal(size=(n, 12))
related = (related - related.mean(axis=0)) / related.std(axis=0)
rare = (rng.random((n, 30)) < 0.005).astype(float)           # about 20 "yes" in each column
def study(X, true_w):
    X = np.column_stack([np.ones(n), X]); zeros = np.zeros(X.shape[1])
    y = (rng.random(n) < expit(X[:, 1:] @ true_w - 1)).astype(float)
    def loss_slope(w, r=slice(None)):
        z = X[r] @ w
        return np.mean(np.logaddexp(0, z) - y[r] * z), X[r].T @ (expit(z) - y[r]) / len(z)
    def lbfgs(passes):
        return minimize(loss_slope, zeros, jac=True, method="L-BFGS-B", options={"maxfun": passes})
    lowest = lbfgs(500).fun
    def run(method, rate, seed):
        order, w, a, s, t = np.random.default_rng(seed), zeros, 0, 0, 0
        for _ in range(epochs):
            for r in order.permutation(n).reshape(-1, B):
                g = loss_slope(w, r)[1]
                now = rate * (1 - t / (epochs * n / B)); t += 1        # the rate falls to 0
                if method == "momentum": g = a = 0.9 * a + g
                if method == "Adam":
                    a, s = 0.9 * a + 0.1 * g, 0.999 * s + 0.001 * g ** 2
                    g = a / (1 - 0.9 ** t) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
                w = w - now * g
        return 1000 * (loss_slope(w)[0] - lowest)
    for method in ["plain SGD", "momentum", "Adam"]:
        tries = {r: run(method, r, 0) for r in [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300]}
        best = min(tries, key=tries.get)
        fresh = np.mean([run(method, best, seed) for seed in (1, 2, 3)])       # new random orders
        print(f"  {method:9}  rate 0.01: {tries[0.01]:5.1f}   tuned, rate {best:<4}: {fresh:5.1f}")
    print(f"  L-BFGS, {lbfgs(20).nfev} passes, no tuning: {1000 * (lbfgs(20).fun - lowest):.2f}")
print("loss above the lowest possible loss, times 1,000")
print("A: 12 related columns, scaled"); study(related, rng.normal(0, 0.8, 12))
print("B: 30 rare yes/no columns"); study(rare, rng.normal(0, 3, 30))
```

Read the table in this order.

- **The same rate for all is not a fair test.** At 0.01, Adam looks five times better than plain SGD on table A. After equal tuning, plain SGD has the lowest value of the three, and all of them lie within 0.0018 of the lowest loss. For most decisions that is no difference.
- **On table B, Adam wins.** A rare column has a slope of 0 in most batches. Plain SGD hardly moves such a weight, and Adam gives it longer steps. We then repeated table B with **scaled** columns: tuned plain SGD ended at 0.6, the same as Adam. So Adam had solved a scaling problem. Scaling is often the cheaper answer, but it fills a large table that holds mostly zeros.
- **L-BFGS needs no tuning here.** The data fits into memory and the loss is smooth and convex, so 21 passes are enough. Each other method used 5 passes, but for ten different rates.

| Situation | First choice |
|---|---|
| line with few columns | the direct solution (lesson 2) |
| smooth, convex, data in memory | L-BFGS; it is the default of `LogisticRegression` |
| too many rows for memory | SGD or momentum with a falling rate |
| neural network, or rare columns that you cannot scale | Adam or AdamW, with a tuned rate |
| you have time to tune well | also try SGD with momentum |

Is there one best optimiser? Robin Schmidt and colleagues compared fifteen of them on deep-learning tasks (preprint of 2020, revised in 2021). None was best everywhere, and Adam stayed a strong choice. New methods appear every year, so check the date of any such statement.

A sentence for the manager: "After equal tuning the new optimiser changes the loss by less than 0.002, so we keep the simple one and spend the time on better data."

!real Hospitals and suppliers | A supplier may say that its new training method is better. A hospital can ask three questions: did the old method get the same number of tries, how many random starts were used, and is the gain visible on new patients?

!warn A lower training loss is not the goal | An optimiser is judged here by the training loss, because that is its job. The decision needs the loss on new rows. The two can disagree, because the optimiser also influences which solution is found.

?check | A report says: "Our optimiser is better than SGD. We tried 60 rates for ours and used the standard rate for SGD." What is the main weakness? | 60 rates are too few for a modern optimiser | SGD should always have a larger batch | The two methods did not get the same tuning | The report should show the accuracy instead of the loss, because it is easier to read | 2 | The standard rate can be far from the best one, as in our tables. Give both methods the same tries.

!key Choosing an optimiser | The slope comes from the chain rule. AdaGrad, RMSProp and Adam give each weight its own rate. Use L-BFGS for smooth convex problems in memory, Adam or AdamW for networks and unscaled rare columns, and compare only after equal tuning.

---
drill | adam

=== mistakes | Mistakes to watch for
- **Calculating the gap after looking at the data.** The number of rules K must be fixed before. Rules that you invent from a chart count too.
- **Reading a bound as an estimate.** It is a limit for the worst case. A test set gives the estimate.
- **Counting weights and calling it capacity.** This is right for linear rules, not in general.
- **Lowering the rate again and again instead of scaling.** Look at the condition number first.
- **Adding momentum without lowering the rate.** The long-run step becomes 1 ÷ (1 − beta) times longer.
- **Using the penalty inside Adam and calling it weight decay.** Take AdamW.
- **Comparing a tuned new method with an untuned old one.**

=== summary | Summary
| Idea | Remember |
|---|---|
| training risk, true risk | old rows, all cases; the distance is the gap |
| one fixed rule | gap = √(ln(2 ÷ fail) ÷ (2n)) |
| K fixed rules | put 2 × K in place of 2 |
| VC dimension D | most points that can get every pattern; threshold 1, interval 2, line in the plane 3, d columns d + 1 |
| convex | the curve is never above a chord; any minimum is global |
| limit of the rate | 2 ÷ λmax |
| condition number κ | λmax ÷ λmin; scale, and check related columns |
| batch noise | σ ÷ √B; let the rate fall |
| momentum | u = beta × u + slope |
| Adam | average slope ÷ root of the average squared slope, both corrected |

**Interview questions.** *Why does a model that is good on training data work on new data?* If the family has limited capacity compared with the number of independent rows, all its training risks are close to the true ones at the same time. *What is the VC dimension of a line in the plane?* Three: a triangle can get all 8 patterns, and no set of four points can get all 16. *Why do VC bounds not help you to choose a network?* They hold for the worst case, and for large networks they are usually far above 1. *Your loss explodes. Why?* The rate is probably above 2 ÷ λmax; I check the scaling first. *Why does scaling speed up training?* It lowers the condition number, so one rate suits all directions. *What does momentum do?* It adds up slopes that keep their sign and cancels those that change it. *Why does Adam correct its averages?* They start at 0 and would be too small in the first steps. *Adam or SGD?* I tune both with the same effort; Adam is a good start for networks and rare columns.

---
**Exam practice.** Write first, then open the model answer.

?write | Define true risk, training risk and gap, and give the training risk of a rule with 9 errors on 60 rows. (short) | The true risk is the expected loss of a fixed rule on a new case from the same source. The training risk is its mean loss on the n training rows. The gap is a limit for the distance between the two. Here the training risk is 9 / 60 = 0.15.

?write | You compare 100 rules that were fixed in advance. How many independent rows make all gaps at most 0.05 with probability 95%? ln(4,000) = 8.294. (short) | n = ln(2 × K ÷ fail) ÷ (2 × gap²) = ln(200 ÷ 0.05) ÷ (2 × 0.0025) = 8.294 ÷ 0.005 = 1,658.8. So 1,659 rows are needed.

?write | Show that the VC dimension of the family "yes if low < x < high" is 2. (short) | Two points can get all four patterns: an interval beside both points, around the first, around the second, or around both. With three points, the pattern yes, no, yes is impossible, because an interval that holds the outer points also holds the middle one. This is true for any three different points. So the largest shattered set has two points.

?write | A curvature matrix has the eigenvalues 2 and 50. Give the limit of the learning rate, the condition number, and the best fixed rate for plain descent. (short) | The limit is 2 ÷ 50 = 0.04. The condition number is 50 ÷ 2 = 25. The best fixed rate is 2 ÷ (50 + 2) = 0.0385. Each step then multiplies the distance by at most 24 ÷ 26 = 0.92.

?write | Derive the limit of the learning rate for the loss c × w² ÷ 2, and explain what changes with several weights and why scaling helps. (long) | The slope is c × w. One step gives new w = w − rate × c × w = (1 − rate × c) × w. The distance to the minimum at 0 shrinks only if the factor lies between −1 and 1. The upper side holds for every positive rate; the lower side gives rate × c < 2, so rate < 2 ÷ c. With several weights, the curvature matrix has one eigenvalue for each special direction, and each direction has its own factor. All of them must shrink with the same rate, so rate < 2 ÷ λmax. The flattest direction then has the factor 1 − rate × λmin, which is close to 1 if λmin is much smaller than λmax. So the condition number κ = λmax ÷ λmin decides how many steps are needed. Columns in different units give very different curvatures. Scaling makes them similar, lowers κ and allows one rate that suits all directions. Related columns keep κ high even after scaling.

?write | Your team wants to replace SGD with momentum by Adam for a model with many rare yes/no columns. Explain how Adam works, why it may help here, and how you would test this fairly. (long) | Adam keeps an average of the slopes and an average of the squared slopes for each weight. It corrects both, because they start at 0. It moves each weight by the rate times the average slope divided by the root of the average squared slope. A rare column has a slope of 0 in most batches, so with SGD its weight hardly moves. Adam divides by a small typical slope and gives this weight longer steps. Scaling the columns may have the same effect, so test this too. Test: use the same data, start, batches and number of passes for both. Give both methods the same number of learning rates on a log scale, and extend the range if the winner lies at the edge. Choose the rate on validation rows. Then repeat with several new seeds and compare the loss on new rows. Fix in advance which gain matters. If the gain is smaller, or changes its sign from seed to seed, keep the present method.

---
**Sources and further reading.** The data and examples are our own.

- Tengyu Ma and Andrew Ng, *CS229 Lecture Notes*, Stanford University, 2026, chapter 8: double descent, finite and infinite families, shattering and VC dimension. [Open the notes](https://cs229.stanford.edu/main_notes.pdf)
- Stephen Boyd and Lieven Vandenberghe, *Convex Optimization*, Cambridge University Press. The authors offer the whole book free to read; it is the standard text on convex functions. [Open the book's page](https://web.stanford.edu/~boyd/cvxbook/)
- Gabriel Goh, *Why Momentum Really Works*, Distill, 2017: the limits of the rate, the condition number and √κ, with interactive pictures. [Open the article](https://distill.pub/2017/momentum/)
- *Dive into Deep Learning*, section on Adam and AdamW: the formulas, usual values and known problems. [Open the chapter](https://d2l.ai/chapter_optimization/adam.html)
- scikit-learn developers, *Neural network models (supervised)*, user guide 1.6: when to use L-BFGS, Adam or SGD. [Open the guide](https://scikit-learn.org/1.6/modules/neural_networks_supervised.html)
- Ilya Loshchilov and Frank Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019: the reason for AdamW. Free to read. [Open the paper](https://arxiv.org/abs/1711.05101)
- Robin M. Schmidt, Frank Schneider and Philipp Hennig, *Descending through a Crowded Valley*, 2020, revised in 2021: fifteen optimisers compared. Listed on arXiv, free to read. [Open the paper](https://arxiv.org/abs/2007.01547)

**A paper to read now.** Diederik P. Kingma and Jimmy Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015. Free to read. [Open the paper](https://arxiv.org/abs/1412.6980)

- **Why it matters:** many training programs for neural networks offer this method, and you can now follow every line of it.
- **Three words to know first:** the *first moment* is the average slope, our a. The *second moment* is the average squared slope, our s. A *stochastic objective* is a loss that you see only through random batches.
- **How to read it:** read the abstract, then find the box with the algorithm and write our name beside each of its symbols. Then read how the authors explain the correction of the start. Leave the convergence proof for later. At the end, ask: how were the other methods tuned in the experiments?

=== exam | Theory and optimisation exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: an optimiser workbench
A hospital group trains many small models: the length of a stay, the chance of a missed visit. Somebody proposes to switch from plain descent to Adam. Build a workbench that tests this fairly and may answer "keep the simple one". Use NumPy only.

**The data.** `X` is a 2-D array of numbers in raw units, and `y` a 1-D array without missing values. `X` may contain missing values (`np.nan`) and constant columns, but each column has at least one known value in the training rows. `kind` is `"squared"` for a number (mean squared error) or `"log"` for a yes/no outcome coded 1 and 0 (log loss). Do not round before the last rule.

1. `prepare(X_train, X_new)`: a tuple `(A, A_new)`. Fill missing values with the median of the known **training** values of the column. Then subtract the training mean and divide by the training standard deviation (`np.std`), both calculated after filling. If this standard deviation is below 1e-12, the column becomes 0 everywhere, in both tables. Put a column of ones in front.
2. `loss_slope(A, y, w, kind)`: a tuple of the mean loss (a number) and its slopes (an array with one value for each weight). The log loss must also be correct for very large scores such as 1,000 or −1,000. Raise a `ValueError` if `kind` is not one of the two, or if `kind` is `"log"` and `y` contains a value other than 0 and 1.
3. `safe_rate(A, kind)`: **half** of the limit of the learning rate that topic 3 guarantees for this loss, as a number.
4. `train(A, y, kind, method, rate, epochs, batch, seed)`: the final weights. Start with zeros and with `rng = np.random.default_rng(seed)`. In each epoch, call `rng.permutation(n)` once and take the rows in this order, `batch` rows for each step; the last batch of an epoch may be smaller. With T steps in total, step number t = 0, 1, ..., T − 1 uses the rate `rate × (1 − t ÷ T)`. `method` is `"plain"`, `"momentum"` (beta 0.9) or `"adam"` (the usual values of topic 5). If the weights stop being finite numbers, return them as they are; do not raise an error.
5. `compare(data, kind, methods, factors, epochs, batch)`: `data` is the tuple `(A, y, A_val, y_val, A_new, y_new)`. Every method tries every rate `factor × safe_rate(A, kind)` with seed 0. Its best factor has the lowest loss on the validation rows; a loss that is not finite counts as `float("inf")`, and with equal losses the earlier factor wins. Then train with the best factor and the seeds 1, 2 and 3, and calculate the loss on the new rows (again `float("inf")` if not finite). Return a dictionary `{method: (best factor, [three losses])}`. Add the entry `"constant": (None, [loss, loss, loss])`: the loss on the new rows if every prediction is the mean of the training `y`. For `"log"` this mean is the predicted chance.
6. `verdict(results, margin)`: one sentence from the dictionary of rule 5, which contains `"plain"`, `"constant"` and at least one other method. Compare the means of the three losses. The *rival* is the method with the lowest mean, apart from `"plain"` and `"constant"`; with equal means, the earlier one. Use the first rule that is true:
   - The mean of the rival is below the constant's, it is below the plain one by **more than** `margin`, and the rival is better than plain for each of the three seeds: `"Switch to adam: loss 0.412 on new rows, against 0.455 for plain descent."`
   - The mean of plain is below the constant's: `"Keep plain descent: loss 0.455 on new rows, against 0.450 for adam."`
   - Otherwise: `"Keep the constant: loss 0.500 on new rows, against 0.510 for plain descent."`
   Write the name of the rival and the means with 3 decimals.

**Your own decision (not tested).** Choose the margin, the list of factors and the number of epochs for a real case. Write one reason for each: which gain would change a decision, how wide a fair search must be, and how much computing time the group can pay for.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong. An example: "Adam lowered the loss by 0.001, and this is below our margin of 0.01. We recommend plain descent. With less time for training, the answer could be different."

project | workbench
