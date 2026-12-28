=== why | Twelve worn pumps that look normal
A water company runs 2,000 pumps. Each one reports two numbers: the flow, and the electric power that it uses. Twelve pumps are worn. They still work, but they use about 6 kilowatts too much. Nobody has a list of them, so there are **no labels** to learn from.

An engineer looks for pumps with an extreme flow or an extreme power.

```python
import numpy as np
rng = np.random.default_rng(4)
flow = rng.normal(50, 10, 2000)                    # litres per second, one row per pump
power = 5 + 0.4 * flow + rng.normal(0, 1, 2000)    # kilowatts: more flow needs more power
worn = np.arange(12)                               # 12 worn pumps, known only to us
power[worn] += 6                                   # they use 6 kW more than they should
def z(x): return np.abs(x - x.mean()) / x.std()
one_by_one = np.maximum(z(flow), z(power))         # is one of the two numbers extreme?
line = np.polyfit(flow, power, 1)
together = z(power - np.polyval(line, flow))       # does the power fit the flow?
for name, strange in [("each number alone", one_by_one), ("both together", together)]:
    first = np.argsort(-strange)[:12]
    print(f"{name:18} 12 strangest pumps: {np.isin(first, worn).sum()} are worn")
print("power of the worn pumps:", power[worn].min().round(1), "to", power[worn].max().round(1),
      "  all pumps:", power.min().round(1), "to", power.max().round(1))
```

The first list finds 1 of the 12 worn pumps. Their power, 24 to 39 kW, is normal for *some* pump, but not for a pump with *their* flow. The second list asks "does the power fit the flow?", and all 12 are at the top.

This is the work of **anomaly detection**: describe what is normal, then look for the cases that fit worst.

All data here is invented. We put the worn pumps into the data ourselves (we *planted* them), so we can count them. In real work nobody can.

!def Anomaly | A case that differs so much from the pattern of the other cases that it may come from another cause. It is a reason to look, not a proof of a fault.

?check | Why did the first list miss the worn pumps? | There were too few pumps to calculate a mean | Each of their two numbers alone was usual | Their power values were missing | The list was sorted in the wrong direction, so the pumps with the smallest values came first | 1 | Only the combination was strange: too much power for that flow.

=== simple | Simple limits that work
Start with one column. Data Science lesson 3 introduced the z-score, the distance from the mean in standard deviations. A common rule flags values above 3 or below −3.

The rule has a weakness. The strange value pulls the mean towards itself and makes the standard deviation larger, so it hides itself. This is called **masking**.

The cure is to measure with numbers that a few extreme values cannot move: the median, and the **MAD**.

!def MAD | The median absolute deviation: the median of the distances between each value and the median of all values. It measures spread, and a few extreme values hardly change it.

!formula Robust z-score | z = 0.6745 × (x − median) / MAD, where x is the value, median is the middle of all values, and MAD is their median absolute deviation. For bell-shaped data MAD is about 0.6745 standard deviations, so the factor brings z back to the usual scale. A common limit is 3.5 on either side.

```anim A robust z-score with a pencil
x = np.array([20, 21, 19, 22, 20, 60]); m = 20.5; d = np.abs(x - m)
F("Six pumps and their temperature. One value is strange.", T("x"), P("temperature", x, hl=x == 60))
F("Sort them and take the middle: between 20 and 21.", T("np.median(x)"), P("sorted", np.sort(x)), O("→"), P("median", m, mark=True))
F("Measure the distance of every value from the median.", T("abs(x - 20.5)"), P("distance", d))
F("The median of these distances is the MAD. The 39.5 does not move it.", T("np.median(distance)"), P("sorted", np.sort(d)), O("→"), P("MAD", 1.0, mark=True))
F("Divide and scale. The strange pump gets 26.6. The others stay near 0.", T("0.6745 * (x - 20.5) / 1.0"), P("robust z", (0.6745 * (x - m)).round(1), hl=x == 60))
F("The ordinary z of the same pump is only 2.0. A limit of 3 would miss it.", T("(60 - x.mean()) / x.std(ddof=1)"), P("ordinary z", 2.0, hl=True), P("robust z", 26.6, mark=True))
```

?check | The values are 4, 5, 5, 6 and 30. What is the MAD? | 0 | 5 | 25, because the MAD is the distance of the largest value from the median | 1 | 3 | The median is 5. The distances are 1, 0, 0, 1 and 25, and their median is 1.

---
```python
import numpy as np
def z(x): return (x - x.mean()) / x.std(ddof=1)
def robust_z(x):
    middle = np.median(x)
    mad = np.median(np.abs(x - middle))
    return 0.6745 * (x - middle) / mad
one = np.array([20, 21, 19, 22, 20, 18, 21, 20, 19, 60.0])
two = np.array([20, 21, 19, 22, 20, 18, 21, 20, 58, 60.0])
for name, x in [("one bad value ", one), ("two bad values", two)]:
    print(name, "last two z:", z(x)[-2:].round(1), "  robust z:", robust_z(x)[-2:].round(1))
print("largest z that 10 values can have:", round(9 / 10 ** 0.5, 2))
```

With one bad value among ten, the ordinary z is 2.8 and stays below 3. With two bad values, both hide each other: 1.8 and 2.0. The robust z shows them clearly.

With n values, no ordinary z can be larger than (n − 1) / √n. For ten values that is 2.85, so the rule "above 3" can **never** ring.

!warn When the MAD is zero | If more than half of the values are the same, the MAD is 0 and the division fails. This happens with counts such as "errors per day". Then use the mean distance from the median, or a plain rule such as "more than 5 errors".

**What does a limit cost?** Even healthy data has large values. The next program has no anomaly at all.

```python
import numpy as np
rng = np.random.default_rng(1)
def robust_z(x):
    m = np.median(x)
    return 0.6745 * (x - m) / np.median(np.abs(x - m))
bell = rng.normal(100, 15, 100_000)                # healthy readings, bell-shaped
skew = rng.lognormal(4, 0.8, 100_000)              # honest payments, many small, few large
print("limit   bell-shaped   skewed   log of skewed")
for limit in [3, 3.5, 5]:
    n = [(np.abs(robust_z(x)) > limit).sum() for x in (bell, skew, np.log(skew))]
    print(f"{limit:5} {n[0]:13,} {n[1]:8,} {n[2]:15,}")
```

For bell-shaped data, a limit of 3.5 rings for about 5 in 10,000 healthy readings. With 100,000 readings a day, that is about 50 useless alarms a day.

Payments are skewed: many small and a few large. The same limit flags 5,516 honest ones. After a logarithm (lesson 5) the count is close to the bell-shaped one. **Look at a histogram before you trust a limit.**

?check | A limit gives 5 false alarms in 10,000 healthy readings. 400 machines send one reading each minute. How many false alarms come in a day? | About 5 | About 20 | About 29 | About 288 | 3 | 400 × 1,440 minutes = 576,000 readings, and 576,000 × 0.0005 = 288.

---
**Normal depends on the situation.** An office uses 75 kWh in an hour at noon and 30 kWh at night. A use of 60 kWh is fine at noon and strange at 3 o'clock in the morning. So give each hour its own median and MAD. We learn them from eight past weeks and test the next two.

```python
import numpy as np
rng = np.random.default_rng(7)
days, hour = 70, np.tile(np.arange(24), 70)
usual = 30 + 45 * ((hour >= 8) & (hour < 18))                   # an office: busy from 8 to 18
kwh = usual + rng.normal(0, 4, 24 * days) * np.where(usual > 30, 2, 1)
fault = np.array([58, 60, 63, 65, 68]) * 24 + [3, 23, 2, 12, 4] # five faults: day and hour
kwh[fault] = [62, 58, 66, 28, 55]                               # all in the last two weeks
past = np.arange(len(kwh)) < 24 * 56                            # learn from the first 8 weeks
def limits(x):
    m = np.median(x)
    return m, np.median(np.abs(x - m)) / 0.6745
m, s = limits(kwh[past])
one = np.abs(kwh - m) / s
own = np.zeros(len(kwh))
for h in range(24):
    m, s = limits(kwh[past & (hour == h)])
    own[hour == h] = np.abs(kwh[hour == h] - m) / s
for name, strange in [("one limit for all hours", one), ("a limit for each hour", own)]:
    alarm = (strange > 4.5) & ~past
    print(f"{name:24} {alarm.sum():3} alarms, {alarm[fault].sum()} of 5 faults")
```

One limit for all hours gives 8 alarms, all in healthy hours, and misses the five faults. A limit for each hour finds the five faults and nothing else.

```figure The same reading is normal at noon and strange at night
rng = np.random.default_rng(7); hour = np.tile(np.arange(24), 70); u = 30 + 45 * ((hour >= 8) & (hour < 18)); k = u + rng.normal(0, 4, 1680) * np.where(u > 30, 2, 1); q = np.arange(1680) < 1344; M = np.array([np.median(k[q & (hour == h)]) for h in range(24)]); S = np.array([np.median(np.abs(k[q & (hour == h)] - M[h])) for h in range(24)]) / .6745
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.fill_between(np.arange(24), M - 4.5 * S, M + 4.5 * S, color="#EAF0FF", step="mid"); ax.scatter(hour[q], k[q], s=5, color="#B9BDC7"); h = [3, 23, 2, 12, 4]; ax.scatter(h, [62, 58, 66, 28, 55], s=48, color="#B42318", zorder=4)
ax.text(.2, 88, "red: five faults", color="#B42318", fontsize=10.5); ax.text(.2, 101, "blue area: normal for this hour", color="#2F5BD3", fontsize=10.5); ax.set_xticks(range(0, 24, 4)); ax.set_ylim(0, 122); ax.set_xlabel("hour of the day", fontsize=11); ax.set_ylabel("electricity (kWh)", fontsize=11)
```

You can do the same for each pump, each ward or each type of shop.

!def Contextual anomaly | A value that is normal in general but strange in its situation, such as its hour, season, place or type of machine.

A group needs enough readings, at least about 20 to 30 as a rule of thumb. And learn the limits from an earlier period, so that today's fault does not help to define "normal".

?check | Each pump runs at its own usual temperature, between 40 and 70 °C. How should you set limits? | One limit for all pumps, from all their readings together | A limit of 70 °C for every pump | No limit, because the pumps differ | A median and MAD for each pump | 3 | A pump that rises from 42 to 60 °C is strange for itself, although 60 °C is common for others.

---
**Many columns mean many chances for a false alarm.** One healthy reading passes the limit of 3 with a chance of 0.27%. If a machine has 20 independent sensors, the chance that at least one of them passes is:

!formula At least one false alarm | 1 − (1 − p)^m, where p is the chance of a false alarm for one check and m is the number of independent checks.

For p = 0.0027 and m = 20 this is 5.3%. Raise the limit when you add columns: at 3.5 the chance is 0.9%.

Simple limits are fast, and they explain themselves ("pump 7 is 12 °C above its usual value"). But they look at **one column at a time**, so a strange *combination* passes. For that we need the next methods. Always run the simple rule first: it is the baseline.

!key Robust, and in context | Use the median and MAD, not the mean and standard deviation. Compare a value with its own group and hour. Then count how often the limit rings on healthy data.

---
drill | simple

=== forest | Isolation forest: strange cases are easy to separate
One person stands in the corner of a full room. Draw random straight lines on the floor. The person in the corner is soon alone in a piece of the floor. Someone in the crowd needs many lines.

An **isolation forest** uses this idea. It cuts the data at random and counts the cuts until a case is alone.

!def Isolation forest | Many random trees that cut the data until each case is alone. Cases that need few cuts on average get a high score, because strange cases are easy to separate.

!def Isolation tree | A tree that chooses a random column at each node, and a random limit between the smallest and the largest value of the cases there. It goes on until each case is alone or a maximum depth is reached.

!def Path length | The number of cuts between the root of an isolation tree and the leaf where a case ends. A short path means that the case is easy to separate.

```anim Random cuts on five pressures
x = np.array([10, 11, 12, 13, 30])
F("Five pressures. The limit of a cut is a random number between 10 and 30.", T("rng.uniform(10, 30)"), P("pressure", x))
F("Tree 1 cuts at 19.4. The value 30 is alone after one cut.", T("x <= 19.4"), P("left", x[:4]), P("right", x[4:], mark=True))
F("Tree 2 cuts at 11.6. The value 30 still has company.", T("x <= 11.6"), P("left", x[:2]), P("right", x[2:], hl=[(0, 2)]))
F("The next cut lies between 12 and 30. At 22.0 the value 30 is alone, after two cuts.", T("x <= 22.0"), P("left", x[2:4]), P("right", x[4:], mark=True))
F("Why is 30 so quick? The gap from 13 to 30 is 17 of the 20 units, so the first cut lands there in 85% of the trees.", T("(30 - 13) / (30 - 10)"), P("chance", 0.85, hl=True))
F("The mean over all possible trees: 1.16 cuts for 30, and 3.44 cuts for 12.", T("mean path length"), P("pressure 30", 1.16, mark=True), P("pressure 12", 3.44))
```

The next program calculates these means. (`lru_cache` remembers earlier results.)

```python
import numpy as np
from functools import lru_cache
@lru_cache(None)
def steps(values, x):                              # mean number of cuts until x is alone
    if len(values) == 1: return 0.0
    total = values[-1] - values[0]
    out = 1.0
    for i in range(1, len(values)):                # the cut falls in the gap before value i
        chance = (values[i] - values[i - 1]) / total
        side = values[:i] if x < values[i] else values[i:]
        out += chance * steps(side, x)
    return out
pressure = (10, 11, 12, 13, 30)
for x in pressure:
    print(f"pressure {x}: {steps(pressure, x):.2f} cuts on average")
```

?check | The values are 0, 1, 2 and 10. How likely is it that the first random cut separates the 10 from the rest? | 25% | 80% | 90% | 50%, because a cut has two sides | 1 | The gap from 2 to 10 is 8 of the 10 units between the smallest and the largest value.

---
A path of 5 cuts is short among 256 cases and long among 5. So divide by the usual length:

!formula Isolation score | s = 2^(−h / c(n)), where h is the mean path length of the case over all trees, n is the number of cases used for each tree, and c(n) = 2 × (ln(n − 1) + 0.5772) − 2 × (n − 1) / n is the mean path length to expect with n cases. ln is the natural logarithm.

For our five pressures, c(5) = 2.33. The value 30 gets 2^(−1.16 / 2.33) = 0.71, and the value 12 gets 0.36.

Near 1 means strange, about 0.5 means a path of the usual length, and clearly below 0.5 means deep in the crowd. The score is **not a probability**: 0.71 does not mean "71% likely to be a fault".

The method is fast. Each tree sees only a **small random sample**, usually 256 cases, and stops at a depth of log₂(256) = 8, because only short paths matter. When a tree stops with k cases together, it adds c(k) as a guess for the missing cuts.

?check | For 256 cases, c(256) is 10.24. A case has a mean path of 10.24. What is its score? | 0.5 | 1.0 | 0.1 | 0, since the path of this case is not shorter than the expected path | 0 | The path is as long as expected: 2^(−1) = 0.5.

---
Now the whole forest in a few lines of NumPy, compared with `IsolationForest` from scikit-learn.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
rng = np.random.default_rng(3)
X = np.r_[rng.normal(size=(150, 2)), [[5, 5], [0, 4.5], [-4, 1]]]        # the last 3 are strange
def c(n):
    if n <= 2: return n - 1.0
    return 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
def paths(rows, sample, depth, out):               # all cases here, and the training cases here
    if depth == 6 or len(sample) < 2:
        out[rows] = depth + c(len(sample))         # cuts so far + a guess for the rest
        return
    j = rng.integers(X.shape[1])                   # a random column
    low, high = X[sample, j].min(), X[sample, j].max()
    cut = rng.uniform(low, high)                   # a random place between min and max
    for side in (lambda r: r[X[r, j] <= cut], lambda r: r[X[r, j] > cut]):
        paths(side(rows), side(sample), depth + 1, out)
total = np.zeros(len(X))
for _ in range(100):                               # 100 trees, 64 random cases for each
    out = np.zeros(len(X))
    paths(np.arange(len(X)), rng.choice(len(X), 64, replace=False), 0, out)
    total += out
mine = 2 ** (-total / 100 / c(64))
forest = IsolationForest(n_estimators=100, max_samples=64, random_state=0).fit(X)
theirs = -forest.score_samples(X)                  # minus: here higher = stranger
for name, s in [("by hand", mine), ("scikit-learn", theirs)]:
    print(f"{name:13} three strange cases {s[-3:].round(2)}   median case {np.median(s):.2f}")
print("largest difference:", np.abs(mine - theirs).max().round(3))
```

The trees are random, but no score differs by more than 0.035. `score_samples` returns the score with a **minus sign**: there, lower means stranger. In this lesson we turn the sign, so that higher is always stranger.

```figure The forest gives low scores to the crowd and high scores to empty places
from sklearn.ensemble import IsolationForest
rng = np.random.default_rng(3); X = np.r_[rng.normal(size=(150, 2)), [[5, 5], [0, 4.5], [-4, 1]]]; m = IsolationForest(n_estimators=100, max_samples=64, random_state=0); m.fit(X); g = np.linspace(-6, 6.5, 60); G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2); Z = -m.score_samples(G).reshape(60, 60)
from matplotlib.colors import LinearSegmentedColormap
fig, ax = plt.subplots(figsize=(5.6, 4)); c = ax.contourf(g, g, Z, levels=[.35, .45, .5, .55, .6, .65, .7, .75, .8, .85], cmap=LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#EAF0FF", "#2F5BD3"])); ax.scatter(*X[:150].T, s=9, color="#16171B"); ax.scatter(*X[150:].T, s=60, color="#B42318", zorder=4)
for (a, b), t in zip(X[150:], ["0.77", "0.65", "0.64"]): ax.text(a, b + .4, t, color="#B42318", fontsize=11, ha="center", fontweight="bold")
b = fig.colorbar(c, ticks=[.35, .5, .65, .8]); b.set_label("score", fontsize=11); ax.set_xlabel("column 1", fontsize=11); ax.set_ylabel("column 2", fontsize=11)
```

Dark blue places are strange. The pale arms that go straight out from the crowd score lower than the corners, because each cut uses one column. A case that is extreme in *one* column scores lower than one that is extreme in *both*.

!real Card payments | A bank can score each payment on its amount, the hour, the distance from home and the time since the last payment. No fraud label is needed to start. The highest scores go to a person, who decides.

?check | `score_samples` gives −0.43 for case A and −0.79 for case B. Which one is stranger? | A | Both are equally strange | Nobody can say without the labels of the two cases | B | 3 | scikit-learn returns the score with a minus sign, so the lowest value is the strangest case.

---
**The setting that people misread** is `contamination`. It is *your* guess of the share of anomalies. The model does not find this number. Here are 5,000 healthy machines, with no fault at all.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
rng = np.random.default_rng(0)
healthy = rng.normal(size=(5000, 4))               # 5,000 healthy machines, nothing else
for share in ["auto", 0.01, 0.05]:
    forest = IsolationForest(contamination=share, random_state=0).fit(healthy)
    flagged = (forest.predict(healthy) == -1).sum()
    print(f"contamination={share!s:5} {flagged:4} machines flagged, limit on the score"
          f" {-forest.offset_:.3f}")
a, b = [np.argsort(IsolationForest(random_state=s).fit(healthy).score_samples(healthy))[:50]
        for s in (1, 2)]
print("two seeds, the 50 strangest machines: the lists share", len(np.intersect1d(a, b)))
```

The setting `"auto"` puts the limit at a score of 0.5 and calls 901 healthy machines strange. With 0.05 the model flags exactly 5%, because you told it to. `contamination` only moves the **limit**; the scores stay the same. So sort by the score, and take as many cases as people can check.

The last line tests **stability**. Two forests that differ only in their seed share 36 of their first 50 machines. The lists are quite stable, and still not one machine is faulty. Stability is needed, but it is not proof.

| Setting | Default | Advice |
|---|---|---|
| `n_estimators` | 100 | 300 or more if the list changes with the seed |
| `max_samples` | 256 at most | keep it small; it also helps against masking |
| `contamination` | `"auto"` | ignore it and use the scores |

?check | You fit `IsolationForest(contamination=0.02)` on 10,000 payments, and it flags 200. What have you learned about the share of fraud? | It is 2% | It is at least 2% | Nothing | It is below 2%, because the forest always flags a few honest payments too | 2 | You chose the 2% yourself. The forest only marked the 200 highest scores.

---
**Useless columns hide the signal.** The trees choose columns at random, so cuts on useless columns are wasted. The next test adds columns of pure noise to data with 20 clear anomalies.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
print("noise columns   found among the first 20 (3 seeds)")
for extra in [0, 5, 20, 80]:
    found = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(1000, 2 + extra))
        X[:20, :2] = rng.choice([-1, 1], (20, 2)) * rng.normal(4, 0.5, (20, 2))
        strange = -IsolationForest(n_estimators=50, random_state=seed).fit(X).score_samples(X)
        found.append(int((np.argsort(-strange)[:20] < 20).sum()))
    print(f"{extra:13}   {found}  mean {np.mean(found):.1f}")
```

With no noise column all 20 are found, with 20 noise columns about 5, and with 80 fewer than 2. So choose columns with an expert before you fit. Ask: "If this machine were failing, which number would move?"

A forest needs no scaling and has few settings. It is weak at strange combinations of related columns. Scoring n cases costs about trees × n × depth steps. The training cost hardly depends on n.

!key Short paths are strange | Random cuts separate a strange case quickly. The score is an order, not a probability. You choose how many cases to look at; the forest does not.

?check | An isolation forest on 90 columns finds nothing that experts call strange. What is the best first step? | Set `contamination` to a higher value | Keep the few columns that a fault would really move | Scale every column to mean 0 | Repeat each strange row many times | 1 | Random cuts are wasted on columns that have nothing to do with the fault. Scaling does not change the trees.

---
drill | forest

=== local | Strange compared with the neighbours
A second idea uses distance. A normal case has other cases close by; a strange one is alone. So measure the **distance to the k-th nearest neighbour** (lesson 7). A large distance means strange.

This works when all normal groups are about equally dense. Often they are not. A town has 200 bus stops close together, and the country has 60 stops far apart. One stop has a wrong position in the map file, just outside the town.

```figure The wrong stop is far for the town, but not far for the country
rng = np.random.default_rng(2); t = rng.normal([0, 0], .3, (200, 2)); c = rng.normal([8, 0], 2., (60, 2)); fig, ax = plt.subplots(figsize=(6, 3.2)); ax.scatter(*t.T, s=10, color="#8A92A6"); ax.scatter(*c.T, s=10, color="#8A92A6"); ax.scatter([0], [2.2], s=70, color="#B42318", zorder=4)
ax.text(.35, 2.35, "wrong stop: 1.62", color="#B42318", fontsize=10.5, va="center"); ax.text(0, -1.75, "town: 0.10", fontsize=10.5, ha="center"); ax.text(8, -5.9, "country: 1.12", fontsize=10.5, ha="center"); ax.set_ylim(-6.6, 5.6); ax.set_xlim(-2.4, 13.8); ax.set_xlabel("km to the east", fontsize=11); ax.set_ylabel("km to the north", fontsize=11)
```

The numbers are distances to the 5th neighbour (the median for town and country). The wrong stop has 16 times the usual distance of the town. But 16 correct country stops have an even larger distance, so in a sorted list the wrong stop is only number 17.

The better question is: "Is it far away **for this area**?"

!def Local anomaly | A case that lies in a much emptier place than its nearest neighbours do.

?check | When is the plain distance to the k-th neighbour a poor measure? | When there are only two columns | When all columns have been scaled first | When some normal groups are dense and others are thin | When the data has no labels | 2 | A distance that is normal in a thin group is strange in a dense one, but the plain distance treats them alike.

---
The **local outlier factor** (LOF) makes this comparison.

!formula Local outlier factor | reach(a, b) = the larger of kdist(b) and d(a, b). density(a) = 1 / mean of reach(a, b) over the k nearest neighbours b of a. LOF(a) = mean of density(b) over these neighbours, divided by density(a). Here d(a, b) is the distance between two cases, and kdist(b) is the distance from b to its k-th nearest neighbour.

`reach` is the distance with a lower limit, so tiny random distances do not make the density jump.

```anim LOF for four points on a line, with k = 2
F("Four positions. Use the two nearest neighbours of each.", T("k = 2"), P("position", np.array([1, 2, 4, 10])))
F("The distance to the second neighbour, kdist. For 10 the neighbours are 4 and 2, so it is 8.", T("kdist"), P("position", np.array([1, 2, 4, 10])), P("kdist", np.array([3, 2, 3, 8])))
F("The reach from 10: the larger of the distance and the neighbour's kdist.", T("max(6, 3)   and   max(8, 2)"), P("to 4", 6), P("to 2", 8), O("→"), P("mean reach", 7.0, hl=True))
F("The density is 1 divided by the mean reach. Do the same for the others.", T("1 / 7"), P("position", np.array([1, 2, 4, 10])), P("density", np.array([0.4, 0.333, 0.4, 0.143]), hl=[(0, 3)]))
F("LOF of 10: the mean density of its neighbours 4 and 2, divided by its own.", T("((0.4 + 0.333) / 2) / 0.143"), P("neighbours", 0.367), O("÷"), P("own", 0.143), O("="), P("LOF", 2.57, hl=True))
F("The other three have a LOF near 1: about as dense as their neighbours.", T("LOF"), P("position", np.array([1, 2, 4, 10])), P("LOF", np.array([0.92, 1.2, 0.92, 2.57]), hl=[(0, 3)]))
```

A LOF near 1 means "as dense as my neighbours". A LOF of 2.6 means that the neighbours live in a place about 2.6 times denser. No fixed limit fits all data.

?check | A case has a density of 0.2. The densities of its neighbours are 0.5, 0.6 and 0.7. What is its LOF? | 0.33 | 3 | 0.6 | 9, because the three ratios are added | 1 | The mean density of the neighbours is 0.6, and 0.6 / 0.2 = 3.

---
```python
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
def lof(X, k):
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)                    # a case is not its own neighbour
    near = d.argsort(axis=1, kind="stable")[:, :k]
    k_dist = np.sort(d, axis=1)[:, k - 1]          # distance to the k-th neighbour
    reach = np.maximum(k_dist[near], np.take_along_axis(d, near, axis=1))
    density = 1 / reach.mean(axis=1)
    return density[near].mean(axis=1) / density
small = np.array([[1.0], [2], [4], [10]])
print("by hand, k = 2:", lof(small, 2).round(2))
rng = np.random.default_rng(2)
X = np.r_[rng.normal([0, 0], 0.3, (200, 2)), rng.normal([8, 0], 2.0, (60, 2)), [[0.0, 2.2]]]
mine = lof(X, 20)
model = LocalOutlierFactor(n_neighbors=20).fit(X)
print("largest difference:", np.abs(mine + model.negative_outlier_factor_).max().round(6))
print("odd stop:", mine[-1].round(1), " its rank:", (mine > mine[-1]).sum() + 1)
print("typical town stop:", np.median(mine[:200]).round(2),
      "  typical country stop:", np.median(mine[200:260]).round(2))
```

The hand-made version and scikit-learn agree. The wrong stop now has rank 3 instead of 17. A typical stop has a LOF of about 1.0, in the town and in the country. (`negative_outlier_factor_` has a minus sign, like the scores of the forest.)

Two country stops at the edge score higher, and they are correct. Someone has to look at all three.

!real Hospital laboratories | A laboratory can compare a new blood result with the results of similar patients, by age, sex and ward. A doctor then judges what it means.

---
**The choice of k matters.** Twelve machines have the *same* fault, so they lie close together. One more has a fault of its own.

```python
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
rng = np.random.default_rng(5)
X = np.r_[rng.normal(size=(500, 2)), rng.normal([6, 6], 0.15, (12, 2)), [[-5, 4]]]
print("  k   12 copies of one fault   the single fault   largest normal")
for k in [5, 10, 20, 50]:
    s = -LocalOutlierFactor(n_neighbors=k).fit(X).negative_outlier_factor_
    print(f"{k:3} {np.median(s[500:512]):24.1f} {s[512]:18.1f} {s[:500].max():16.1f}")
```

With k = 5 or 10, the twelve look normal: each has eleven close neighbours. With k = 20 the neighbours must also come from the large group, and the twelve stand out.

- k must be **larger** than the largest group of anomalies that you want to find.
- k must be **smaller** than the smallest group that you accept as normal.
- 20 is the default in scikit-learn. Try 10, 20 and 50.

Before you use any method with distances:

- **Scale the columns** (lesson 7), or the column with the largest numbers decides alone. With extreme values, `RobustScaler` (median and quartiles) is safer.
- **Look for exact copies.** With more than k equal rows the distance is 0 and the density is infinite.
- **Think of the cost.** With many columns, each case is compared with all others: 10 billion distances for 100,000 cases.

?check | Up to 30 stolen cards may be used in exactly the same way on one day. Which k can show this group with LOF? | 5 | 15 | 50 | 1, because one neighbour is enough to see that a payment is not alone | 2 | With a k below 30, the stolen cards are each other's neighbours and look normal.

!key Compare with the neighbourhood | LOF is the density of the neighbours divided by its own density. About 1 is normal. Choose k larger than any group of faults, and scale first.

---
drill | local

=== model | Build a model of normal
The third idea: describe normal cases with a model, and measure how badly a case fits.

**Mahalanobis distance.** Flow and power rise together. High flow with low power is strange. The ordinary distance does not know this. The Mahalanobis distance does, because it uses the **covariance matrix**. This table holds the variance of each column on its diagonal, and in the other cells how two columns move together.

!formula Mahalanobis distance | D = √((x − m)ᵀ × C⁻¹ × (x − m)), the distance from the centre corrected for the relations between the columns. Here x is the case, m is the vector of the means, C is the covariance matrix of the columns, C⁻¹ is its inverse (it undoes the stretching that C describes; NumPy calculates it with `np.linalg.inv`), and ᵀ turns a column into a row.

```python
import numpy as np
from sklearn.covariance import MinCovDet
rng = np.random.default_rng(6)
C = np.array([[1, 0.9], [0.9, 1]])
X = rng.multivariate_normal([0, 0], C, 500)        # flow and power, scaled
X[:40] = rng.normal([2.5, -2.5], 0.3, (40, 2))     # 40 pumps with the same fault
def distance(X, centre, cov):
    diff = X - centre
    return np.sqrt((diff @ np.linalg.inv(cov) * diff).sum(axis=1))
by_hand = distance(np.array([[2, 2], [2, -2.0]]), np.zeros(2), C)
print("two points at the same plain distance:", by_hand.round(2))
plain = distance(X, X.mean(axis=0), np.cov(X.T))
robust = np.sqrt(MinCovDet(random_state=0).fit(X).mahalanobis(X))
limit = 3.03                                       # 1% of bell-shaped data in 2 columns lie beyond
for name, d in [("ordinary mean and covariance", plain), ("robust version", robust)]:
    print(f"{name:29} faults above the limit: {(d[:40] > limit).sum():2} of 40,"
          f" healthy: {(d[40:] > limit).sum()} of 460")
```

The points (2, 2) and (2, −2) are equally far from the centre. With a correlation of 0.9, the first has a distance of 2.05 and the second 8.94.

Then masking returns. Forty faulty pumps change the mean and the covariance, and 11 of them hide below the limit. `MinCovDet` repairs this: it learns from about half of the data, the part that lies closest together. It finds all 40, and flags 6 of the 460 healthy pumps.

The limit of 3.03 is right only for two bell-shaped columns. For other data, take a high quantile of the distances in a clean period.

---
**Reconstruction error with PCA.** An engine has 8 sensors, but only a few hidden causes, such as load and outside temperature. PCA (Data Science lesson 9) presses each case into a few numbers. Build the 8 values again from these, and compare. A normal case comes back almost unchanged. A case that breaks the pattern does not.

!formula Reconstruction error | e = Σ (zⱼ − ẑⱼ)², where zⱼ is the scaled value in column j, ẑⱼ is the value built again from the kept components, and Σ adds over all columns.

```anim Press together, build again, compare
F("Two scaled sensors. Normal cases lie along the direction (0.6, 0.8). Keep only this one component.", T("direction v"), P("v", np.array([0.6, 0.8])))
F("Case A is (6, 8). Its position along the direction is one number: 10.", T("6 * 0.6 + 8 * 0.8"), P("A", np.array([6, 8])), O("→"), P("score", 10.0, hl=True))
F("Build A again from this number. Nothing is lost.", T("10 * v"), P("A again", np.array([6.0, 8.0]), mark=np.ones(2, bool)), P("error", 0.0, mark=True))
F("Case B is (8, 1). Its position is 5.6.", T("8 * 0.6 + 1 * 0.8"), P("B", np.array([8, 1])), O("→"), P("score", 5.6, hl=True))
F("Built again, B becomes (3.36, 4.48). That is not B.", T("5.6 * v"), P("B", np.array([8, 1])), P("B again", np.array([3.36, 4.48]), hl=np.ones(2, bool)))
F("The error of B is large, although B is nearer to the centre than A.", T("(8 - 3.36)**2 + (1 - 4.48)**2"), P("squared differences", np.array([21.5, 12.1])), O("→"), P("error", 33.6, hl=True))
```

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(8)
mix = rng.normal(size=(2, 8))                      # 8 sensors that follow 2 hidden causes
def engine(n): return 20 + 5 * (rng.normal(size=(n, 2)) @ mix + rng.normal(0, 0.3, (n, 8)))
train, new = engine(1000), engine(200)
new[7, 3] += 6                                     # sensor 3 of engine 7 is wrong
scale = StandardScaler().fit(train)
pca = PCA(2).fit(scale.transform(train))
def error(X):
    Z = scale.transform(X)
    return (Z - pca.inverse_transform(pca.transform(Z))) ** 2      # one error per sensor
print("plain z of the wrong value:", scale.transform(new)[7, 3].round(1))
total = error(new).sum(axis=1)
limit = np.quantile(error(train).sum(axis=1), 0.99)
print("error of engine 7:", total[7].round(1), "  limit:", limit.round(1))
print("engines above the limit:", np.flatnonzero(total > limit))
print("share of the error by sensor:", (error(new)[7] / total[7]).round(2))
```

The wrong value has a plain z of 2.6, so a limit of 3 misses it. Its reconstruction error is 7.1, more than three times the limit. And 82% of the error comes from sensor 3, so the technician knows where to look. The other five engines above the limit are healthy: every limit has false alarms.

An **autoencoder** is a neural network that does the same for curved patterns. Try PCA first.

?check | The PCA model was fitted on data that contains many cases of one fault. What can happen? | The fault becomes a kept direction and gets a small error | The error of the fault becomes infinite | PCA stops with an error message | Nothing changes in the model | 0 | The model learns the fault as part of normal. Fit it on a clean period if you can.

---
**One-class SVM.** Lesson 9 drew a border between two classes. With one class, the border goes around it. `OneClassSVM` does this with the RBF kernel of lesson 9. A valve turns in a circle, so its normal readings form a ring. A stuck valve gives a reading in the empty middle.

!def One-class SVM | A model that learns a border around the training cases, so that about a chosen share, nu, of them stays outside. New cases outside the border are reported as strange.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
rng = np.random.default_rng(9)
def ring(n):                                       # a valve that turns: normal values form a ring
    a = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([np.cos(a), np.sin(a)]) * 3 + rng.normal(0, 0.25, (n, 2))
clean, normal, stuck = ring(600), ring(1000), rng.normal(0, 0.4, (50, 2))
print("   nu  gamma  rejected in training   new normal   stuck valves found")
for nu, gamma in [(0.01, 1), (0.05, 1), (0.2, 1), (0.05, 0.01), (0.05, 200)]:
    svm = OneClassSVM(nu=nu, gamma=gamma)
    m = make_pipeline(StandardScaler(), svm).fit(clean)
    a, b, c = [(m.predict(d) == -1).mean() for d in (clean, normal, stuck)]
    print(f"{nu:5} {gamma:6} {a:20.1%} {b:13.1%} {c:18.0%}")
```

- **nu** is close to the share of training cases that stay outside, and so to the false alarm rate that you accept.
- **gamma** sets how curved the border is. With 0.01 it is one large round area: the empty middle counts as normal, and all stuck valves pass. With 200 it hugs every single training case and rejects 76% of *new* normal readings. Even 41% of the training cases are rejected, far more than nu. Most of them lie exactly on the border, and tiny rounding errors put them outside. This is one more sign that gamma is too large.

So test the false alarm rate on **new normal cases**, never on the training cases. The method also needs clean training data and scaled columns, and it is slow for large tables. There, `SGDOneClassSVM` is a faster relative.

!warn No labels does not mean no test | You can always measure the alarm rate on a fresh period without known faults. If it is far above what you planned, the model is wrong, whatever its idea.

?check | A one-class SVM with nu = 0.05 rejects 5% of its training cases and 60% of new normal cases. What is the likely reason? | nu is too small | The new cases are all faults | Gamma is too large | One-class models can only be used once | 2 | The border follows single training cases, so new normal cases fall outside. This is overfitting.

---
**Which method is best?** We can plant 15 anomalies of three kinds and count how many each method puts among its first 15. This shows what a method *can* see, not what your real faults look like.

```python
import numpy as np
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
def robust(X):
    m = np.median(X, axis=0)
    return (np.abs(X - m) / np.median(np.abs(X - m), axis=0)).max(axis=1)
methods = {
    "random order": lambda X, s: np.random.default_rng(s + 100).random(len(X)),
    "largest robust z": lambda X, s: robust(X),
    "isolation forest": lambda X, s: -IsolationForest(random_state=s).fit(X).score_samples(X),
    "LOF, k = 10": lambda X, s: -LocalOutlierFactor(10).fit(X).negative_outlier_factor_,
    "robust Mahalanobis": lambda X, s: MinCovDet(random_state=s).fit(X).mahalanobis(X)}
def data(kind, rng):                               # 400 cases, 15 of them planted
    X = rng.multivariate_normal(np.zeros(3), np.full((3, 3), 0.9) + 0.1 * np.eye(3), 400)
    if kind == "extreme": X[:15] = rng.choice([-1, 1], (15, 3)) * rng.uniform(3, 6, (15, 3))
    if kind == "relation": X[:15, 0] *= -1; X[:15, 0] -= np.sign(X[:15, 1])
    if kind == "same fault": X[:15] = rng.normal([3, 3, -1], 0.1, (15, 3))
    return X
kinds = ["extreme", "relation", "same fault"]
print(f"{'found in the first 15':22}" + "".join(f"{k:>12}" for k in kinds))
for name, f in methods.items():
    row = []
    for k in kinds:
        first = [np.argsort(-f(data(k, np.random.default_rng(s)), s))[:15] for s in range(3)]
        row.append(np.mean([(r < 15).sum() for r in first]))
    print(f"{name:22}" + "".join(f"{v:12.1f}" for v in row))
```

Random order is the floor. All methods find *extreme* cases, and the simple robust z is about as good as the others. When only the *relation* is broken, LOF and Mahalanobis win. When all 15 have the *same fault*, LOF with k = 10 finds none, because the group is larger than k.

Mahalanobis looks best because we made bell-shaped data, exactly what it assumes. On the ring of the valve it would fail. **No method wins everywhere.** The benchmark paper at the end of this lesson agrees.

| Method | Good for | Watch out |
|---|---|---|
| robust z | a first baseline, clear reasons | combinations |
| isolation forest | large tables, mixed scales | useless columns |
| LOF | groups of different density | k, scaling, cost |
| Mahalanobis | related, bell-shaped columns | curved shapes |
| PCA error | many related sensors | faults in the training data |
| one-class SVM | clean data, curved shapes | gamma, large tables |

How to choose without labels:

1. Ask an expert which faults matter, and plant some of these in real healthy data.
2. Compare with random order and the simple rule.
3. Repeat with other seeds and weeks. Does the top of the list stay?
4. Let people check the first cases of the two best methods. This test counts most.

?check | In your test, LOF finds more planted faults than the other methods. What may you conclude? | LOF will find most of the real faults | LOF is good at finding faults like the planted ones | The planted faults are real | The other methods contain an error, because all methods should find the same cases | 1 | The test shows nothing about kinds of faults that nobody planted.

!key Normal is a model | Each method has its own idea of normal, and so its own blind spots. Test on new normal cases and planted faults, and compare with the simple rule.

---
drill | model

=== alerts | Alerts that people can handle
First, one question decides which tool fits: **is your training data clean?**

!def Outlier detection | Finding strange cases inside the same data that the model learns from. The data may contain anomalies, and the method must not be misled by them.

!def Novelty detection | Learning from data that is believed to be free of anomalies, and then judging new cases.

Robust z, isolation forest and plain LOF accept mixed data. One-class SVM and PCA error need clean data. In scikit-learn, plain LOF judges only its own data, with `fit_predict`. With `novelty=True` it judges new cases, but then you must **not** score the training rows with it: each row would find itself as a neighbour.

"Clean" often means only "nobody complained". Ask for a period after a full inspection.

**Then count events, not readings.** One broken pump can ring every hour for two days. For the team this is one job.

```anim From eight alarms to three events
F("Alarms of two pumps. The numbers are hours since Monday.", T("alarms"), P("pump A", np.array([3, 4, 6, 20, 21])), P("pump B", np.array([5, 7, 8])))
F("Calculate the time since the last alarm of the same pump.", T("np.diff(hours)"), P("gaps A", np.array([1, 2, 14, 1])), P("gaps B", np.array([2, 1])))
F("The rule: a gap of more than 6 hours starts a new event.", T("gap > 6"), P("gaps A", np.array([1, 2, 14, 1]), hl=[(0, 2)]), P("gaps B", np.array([2, 1])))
F("Pump A has two events, pump B has one. Eight alarms are three events.", T("events"), P("A, first", np.array([3, 4, 6]), mark=np.ones(3, bool)), P("A, second", np.array([20, 21]), mark=np.ones(2, bool)), P("B", np.array([5, 7, 8]), mark=np.ones(3, bool)))
```

?check | A pump rings at the hours 2, 3, 9, 10 and 30. A gap of more than 6 hours starts a new event. How many events are there? | 5 | 1 | 3 | 2 | 3 | The gaps are 1, 6, 1 and 20. Only 20 is more than 6, so there are two events.

---
**How good is the list?** You can make a few labels. Let people check two groups:

1. **The first k cases of the list.** The share of real problems among them is the **precision at k** (lessons 4 and 14).
2. **A small random sample of all the others.** It shows roughly what the list misses.

!formula Estimated missed cases | missed = (h / m) × N, where m is the number of cases checked at random outside the list, h is the number of real problems among them, and N is the number of all cases outside the list.

```python
import numpy as np
rng = np.random.default_rng(11)
def wilson(hits, n, z=1.96):                       # lesson 14
    p = hits / n
    middle, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0, (middle - half) / (1 + z * z / n)), (middle + half) / (1 + z * z / n)
bad = rng.random(20_000) < 0.01                    # known only to us
score = rng.normal(size=20_000) + 2.2 * bad
order = np.argsort(-score)
top, rest = order[:100], order[100:]
sample = rng.choice(rest, 300, replace=False)      # a random check of the others
found, seen = bad[top].sum(), bad[sample].sum()
low, high = wilson(seen, 300)
print(f"list: {found} of 100 are real, precision between {wilson(found, 100)[0]:.2f}"
      f" and {wilson(found, 100)[1]:.2f}")
print(f"random sample: {seen} of 300 are real")
print(f"missed, estimate: {seen / 300 * len(rest):.0f}, between {low * len(rest):.0f}"
      f" and {high * len(rest):.0f}   (truth: {bad[rest].sum()})")
```

Half of the list is real, against about 1% of all cases. The random sample says that about 133 more were missed. The true number is also 133, but this is luck: with only 2 hits, the Wilson interval (lesson 14) runs from 36 to 477. Report it.

Compare with the rule that people use today. "20 of 40 were real" is good news if the old rule found 5 of 40, and bad news if it found 30.

!warn Zero found is not zero missed | If 100 random cases show no problem, up to about 4% of the others can still be bad: the Wilson interval for 0 of 100 ends at 0.037.

?check | 5,000 cases are outside the list. People check 250 of them at random and find 5 real problems. How many were missed, as a best estimate? | 5 | 20 | 250, because every checked case stands for one other case | 100 | 3 | 5 / 250 = 2%, and 2% of 5,000 is 100.

---
**People stop listening.** If most alarms are false, staff learn to ignore them, also the important ones. This is **alarm fatigue**. The US Agency for Healthcare Research and Quality reports a 2014 study of 66 intensive care beds: their monitors gave more than 2 million alerts in one month, about 187 per patient per day.

!def Alarm fatigue | The loss of attention that follows from too many alarms, above all from false or unimportant ones, so that people react late or not at all.

What helps:

- **Agree on a budget first.** "Ten cases a day" is a better start than "a limit of 3.5".
- **Give a reason.** "Pump 31: power 6 kW too high for its flow" helps; "score 0.71" does not.
- **Use levels.** Only the strongest alarms interrupt people. The others go to a list.
- **Collect answers.** For each case, one click: *real*, *false* or *strange but fine*.

"Strange but fine" cases show a normal pattern that the model does not know, such as a yearly cleaning. And some hundred real cases are **labels**: a classifier (lesson 14) can then find the known kinds, while the anomaly list looks for new ones.

!real Factories | A factory can let the system run silently for a month. The team compares the list with what really broke, sets the budget, and only then switches the alarms on.

?check | A team ignores a system that sends 300 alarms a day, of which 10 are real. What should you change first? | Send each alarm twice | Train the staff to read all 300, as each one could be real | Hide the scores | Send only the strongest, in the number that the team can check | 3 | With 97% false alarms people stop looking. A shorter list with better cases gets attention again.

---
**Normal changes.** Summer comes, prices rise, a machine gets a new part. This is **drift**. With old limits the number of alarms climbs, and nothing is broken. So you must learn "normal" again from time to time. But that has a danger too.

```figure A reference that keeps moving learns the slow fault
rng = np.random.default_rng(5); v = rng.normal(50, 1, 180); v[60:] += .06 * np.arange(120); a, b = [], []
for d in range(30, 180):
    for L, r in ((a, v[:30]), (b, v[d - 30:d])): m = np.median(r); L.append((v[d] - m) / (np.median(np.abs(r - m)) / .6745))
f = lambda z: np.convolve(z, np.ones(7) / 7, "valid"); x = np.arange(36, 180); fig, ax = plt.subplots(figsize=(6, 3.3)); ax.plot(x, f(a), color="#2F5BD3", lw=2.3); ax.plot(x, f(b), color="#B42318", lw=2.3); ax.axhline(3.5, color="#16171B", ls="--", lw=1.2); ax.axvline(60, color="#8A92A6", lw=1, ls=":")
ax.text(63, 7.4, "wear starts on day 60", fontsize=10, color="#5b6272"); ax.text(37, 3.75, "limit 3.5", fontsize=10); ax.text(131, 5.3, "fixed reference:\nfirst 30 days", fontsize=10.5, color="#2F5BD3", ha="right"); ax.text(179, -.9, "moving reference: last 30 days", fontsize=10.5, color="#B42318", ha="right"); ax.set_ylim(-1.7, 8.6); ax.set_xlabel("day", fontsize=11); ax.set_ylabel("robust z (7-day mean)", fontsize=11)
```

One pump gets hotter by 0.06 °C a day. Compared with its first 30 days, it passes the limit after some weeks. Compared with the *last* 30 days, its 7-day mean stays below the limit, because the reference gets hotter too. A practical rule:

- Update the reference by hand, after a check that the period was healthy.
- Keep one old reference for slow changes, and one recent reference for sudden ones.
- Watch the number of alarms per week. A jump means that something changed.

?check | A model of normal is trained again every night on the last 14 days. Which fault will it probably miss? | A fault that grows a little each day for months | A sudden stop of the machine | A sensor that jumps to zero from one minute to the next in the middle of the day | A single extreme reading | 0 | The slow fault becomes part of the last 14 days, and so part of normal.

---
**When the strange case is a person.** A person can lose access to money, or be suspected, only for being different. Here a bank looks at the amount and the hour of purchases. Of its customers, 5% work at night. There is no fraud in this data.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
rng = np.random.default_rng(2)
regular = rng.normal([50, 20], [8, 4], (4750, 2))  # amount and hour of 95% of the customers
night = rng.normal([45, 3], [8, 2], (250, 2))      # 5% work at night and shop at 3 o'clock
X = np.r_[regular, night]
group = np.r_[np.zeros(4750), np.ones(250)]
strange = -IsolationForest(random_state=0).fit(X).score_samples(X)
top = np.argsort(-strange)[:200]
for g, name in [(0, "day customers"), (1, "night customers")]:
    print(f"{name:16} {np.mean(group == g):4.0%} of customers, {np.mean(group[top] == g):4.0%}"
          f" of alarms, {(group[top] == g).sum() / (group == g).sum():.1%} of them flagged")
```

Night workers get 49% of the alarms. Four in ten of them are flagged, against 2% of the others. The model found what is **rare**, as it should. But rare is not wrong.

Before you use such a list on people:

- **Compare the alarm rates of groups**, and check whether the alarms are right equally often in each.
- **Give context.** Compare a customer with their own past, not with everybody.
- **Let a person decide**, with the reason in view, and let the customer answer. A score alone must not block, punish or accuse.
- **Ask whether to do it at all.** Laws differ between countries, so ask legal experts. Data Science lesson 18 covers privacy and fairness.

!warn Strange is not guilty | An anomaly score says "unlike the others", not why. Never write "fraud detected" for something unusual.

?check | An anomaly system flags 30% of the customers of one small group and 1% of the others. What is the best first step? | Block the accounts of that group until each one has been checked | Remove the group from the data | Check whether these alarms are right, and compare customers with their own past | Nothing, as the model does not know the group | 2 | A model finds small groups strange because they are few. The alarms must be tested before anybody is affected.

!key An alarm is a question to a person | Count events, keep to the team's budget, check a random sample too, and learn from every answer. Rare is not wrong.

---
drill | alerts

=== mistakes | Mistakes to watch for
- **Believing `contamination`.** It is your guess, not a result.
- **Using the mean and standard deviation on polluted data.** The anomalies hide themselves.
- **Reading the score as a probability.** It is only an order.
- **Skipping the simple rule.** If a robust z finds the same cases, use it.
- **Learning "normal" from a period with faults.**
- **Deleting every anomaly from the data.** Find the cause first.

=== summary | Summary
| Idea | Remember |
|---|---|
| robust z | 0.6745 × (x − median) / MAD; limit about 3.5 |
| isolation forest | few random cuts mean strange; s = 2^(−h / c(n)) |
| LOF | density of the neighbours / own density; k above the largest group of faults |
| Mahalanobis | distance that knows the relations between columns |
| PCA error | what the main directions cannot build again |
| one-class SVM | nu: share outside; gamma: how curved |
| judging without labels | check the top k and a random sample of the rest |

**Interview questions.** *Why not use the ordinary z-score?* The anomalies change the mean and the standard deviation, so they can hide themselves. The median and MAD hardly move. *How does an isolation forest work?* It cuts the data at random. Cases that are alone after few cuts are strange. *What does contamination do?* It only sets the limit, so that this share is flagged. It does not estimate anything. *When is LOF better?* When normal groups have different densities, or when the relation between columns is broken. *What is the difference between outlier and novelty detection?* Outlier detection learns from mixed data. Novelty detection learns from clean data and judges new cases. *How do you evaluate without labels?* I plant faults, compare with random order and a simple rule, test the stability, and let people check the top of the list and a random sample of the rest.

---
**Exam practice.** Write first, then open the model answer.

?write | Calculate the robust z-score of 40 in the values 10, 12, 11, 13, 40. Is it above 3.5? (short) | The sorted values are 10, 11, 12, 13, 40, so the median is 12. The distances are 2, 0, 1, 1, 28; sorted 0, 1, 1, 2, 28, so the MAD is 1. The robust z is 0.6745 × 28 / 1 = 18.9, far above 3.5.

?write | In an isolation forest with 256 cases for each tree, c(256) = 10.24. A case has a mean path of 5. Calculate its score and explain it. (short) | s = 2^(−5 / 10.24) = 2^(−0.488) = 0.71. The path is about half as long as expected, so the case is easy to separate and quite strange. It is not a probability.

?write | Why does LOF with k = 5 miss a group of 12 machines with the same fault, and what do you change? (short) | The five nearest neighbours of each faulty machine are other faulty machines. Its density equals theirs, so its LOF is about 1. Choose k larger than the group, for example 20. Then the neighbours also come from the dense normal group, and the ratio becomes large.

?write | A hospital scores 9,000 lab results. The 60 strangest are checked, and 24 are real errors. Of the others, 300 are checked at random, and 3 are errors. Estimate the precision at 60 and the number of missed errors. (short) | The precision at 60 is 24 / 60 = 0.40. Outside the list are 8,940 results. The sample shows 3 / 300 = 1%, so about 89 errors were missed. With only 3 hits this number is very uncertain, so give an interval as well.

?write | A factory has 400 machines with 12 sensors each and no list of past faults. Describe how you would build and test an alarm system for a team that can inspect 5 machines a day. (long) | Ask the technicians which faults matter and which sensors would move. Baseline: a robust z for each machine and sensor, with the median and MAD from a healthy past period, and the largest value as the score. Then a method for combinations, such as the reconstruction error of a PCA fitted on the same clean period. Test 1: the alarm rate on a new healthy period. Test 2: planted faults of the kinds named by the technicians, compared with random order and the baseline. Test 3: other weeks. Join alarms into events and take the five highest a day, each with the sensor that explains it. Run silently for a month. Report the precision with an interval, and inspect a few random machines to estimate what is missed.

?write | A bank wants to block every account with an isolation forest score above 0.6 automatically. Explain what is wrong with this plan and propose a better one. (long) | The score shows only how easily a customer is separated from the others. It is not a probability of fraud, and 0.6 has no general meaning. Rare but honest groups, such as night workers, get high scores, so the harm is unequal. The plan also has no estimate of precision and no way for customers to answer. Better: compare each customer with their own past. Send the strongest cases, in a number that the team can check, to trained staff with the reason, and ask the customer to confirm the payment. Measure the precision, check a random sample outside the list, and compare alarm rates between groups. Ask legal experts about the rules for automatic decisions.

---
**Sources and further reading.** The data and examples are our own.

- scikit-learn developers, *Novelty and Outlier Detection*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/modules/outlier_detection.html). Outlier and novelty detection, LOF, one-class SVM.
- scikit-learn developers, *IsolationForest*, reference: [scikit-learn.org](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.IsolationForest.html). Default settings, sign of the scores, `contamination`.
- F. T. Liu, K. M. Ting and Z.-H. Zhou, *Isolation Forest*, 2008: [cs.nju.edu.cn](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf), free on the author's page. Path length, score, samples of 256 cases, masking.
- NIST, *e-Handbook of Statistical Methods*, detection of outliers: [itl.nist.gov](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm). The robust z-score (called modified there), its limit, and the largest ordinary z.
- UC Davis PSNet Editorial Team, *Alert Fatigue*, Agency for Healthcare Research and Quality: [psnet.ahrq.gov](https://psnet.ahrq.gov/primer/alert-fatigue). Causes, numbers and remedies.

**A paper to read now.** Songqiao Han, Xiyang Hu, Hailiang Huang, Minqi Jiang and Yue Zhao, *ADBench: Anomaly Detection Benchmark*, NeurIPS 2022, Datasets and Benchmarks Track: [arxiv.org](https://arxiv.org/abs/2206.09426). This is the free arXiv copy of the conference paper.

- **Why it matters:** it compares 30 methods on 57 data sets. None of the 14 methods without labels was statistically better than the others. A few labels, about 1% of the anomalies, were often enough to beat them.
- **Three words to know first:** *semi-supervised* means here: with labels for a few anomalies. A *dependency anomaly* breaks the relation between columns, like our worn pumps. *AUCROC* is the ROC AUC of lesson 4.
- **How to read it:** start with the questions in the introduction. Then compare the part on types of anomalies with our table of three kinds. Note that the methods ran with default settings.

=== exam | Anomaly detection exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: an alarm list for a pump team
A water company has pumps with several sensors and no list of past faults. The team can visit a few pumps a day. Write the functions that turn readings into a short, honest list. Use only NumPy. `X` is a 2-D array in raw units, with one row for each reading and one column for each sensor. It may have missing values (`np.nan`). `pump` is an array with the name of the pump for each row.

1. `spread(x)`: the usual distance of the values from their median, for one column. Ignore missing values. It is MAD / 0.6745. If the MAD is 0, use 1.2533 × the mean absolute distance from the median. If this is 0 too, or if there is no value at all, return `np.inf`. Return a float, not rounded.
2. `learn(X, pump, least)`: what is normal, from a healthy past period. Return a dictionary. For each pump with at least `least` rows, the key is the name of the pump and the value is a pair of arrays: the medians of its columns and the spreads of its columns. The extra key `"all"` holds the same pair for all rows together. A median of a column without any value is `np.nan`.
3. `strange(X, pump, normal)`: one score for each row, as an array. Take |value − median| / spread in each column, with the pair of this pump, or the pair `"all"` for a pump that is not in the dictionary. The score is the largest of these numbers. Ignore columns without a number. If a row has none, its score is `np.nan`. A spread of `np.inf` gives 0, so a sensor that never changed cannot ring: keep a list of such sensors, because the system is blind there. Do not change `X`. This score fits sensors that are roughly bell-shaped. Take the logarithm of a column with a long tail before you use these functions. Leave out yes/no columns and rare counts: in our test, a column with 2% ones gave 235 events in ten healthy days. Give such columns a plain rule, for example "more than 5 errors". Always count the events in a new healthy period first.
   **Day and night.** If a sensor follows the time of day, one median per pump is not enough. In our test with a strong daily cycle, the list found 0 of 8 faults and looked perfectly healthy. Pass names with the situation, such as `"P07 day"` and `"P07 night"`, to `learn` and `strange`, and the plain names to `events`. This found all 8. An empty list is not proof that all is well: put a few faults into a copy of the data and check that they ring.
4. `events(score, pump, hour, limit, gap)`: join alarms into events. An alarm is a row with a score of at least `limit`; a missing score is not an alarm. The rows may be in any order. For each pump, sort the alarms by hour. A new event starts when more than `gap` hours have passed since the last alarm of that pump. Return a list of dictionaries with the keys `"pump"`, `"start"` and `"end"` (hours of the first and last alarm), `"peak"` (the highest score, rounded to 2) and `"alarms"` (how many). Put the highest rounded peak first; for equal peaks the earlier start, then the name in alphabetical order.
5. `visits(event_list, k)`: the names of the pumps to visit, in the order of the event list, each pump only once, and at most `k`.
6. `verdict(found, simple, k, sample_hits, sample_size, outside)`: one sentence for the manager. `found` and `simple` are the numbers of real faults among the `k` pumps of your list and of a simple rule, such as the highest raw readings. A random sample of `sample_size` pumps out of the `outside` pumps that are not on your list showed `sample_hits` real faults. Use the first rule that is true:
   `"No real fault found: do not switch the alarms on."` if `found` is 0;
   `"Keep the simple rule: it found 6 of 10, the new list 5."` if `found` is not above `simple`;
   otherwise `"Use the new list: 8 of 10 were real, the simple rule found 3."`
   Then add `" About 40 more may be missed."`, with sample_hits / sample_size × outside rounded to a whole number. If `sample_size` is 0, add `" Nobody checked the other pumps."` instead.

One comparison proves little. Two equally good lists of 10 differ by luck, and in our test one of them "won" in 40% of the cases. Repeat the comparison for several weeks before you change the rule.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | pumpalarms
