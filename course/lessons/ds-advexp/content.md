=== why | Forty winners and no growth
A food delivery app ran many A/B tests last year. Forty of them "won". Together they promised 30% more revenue. At the end of the year, revenue was flat. The director asks a fair question: "Were our winners real?"

The team knew how to calculate a p-value, as in lesson 7. But they looked at the results every few days, and they counted each order as separate evidence.

To see the damage, test a page **against itself**. Every winner is then false, and at the 5% level about 5% of the tests should win.

```python
import numpy as np
rng = np.random.default_rng(20)

def z(a, b):                                   # difference divided by its standard error
    return (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))

wins = {"careful": 0, "five looks": 0, "orders as rows": 0}
for test in range(1000):                       # 1,000 tests of a page against itself
    k = 1 + rng.poisson(3, 1000).astype(int)   # orders per customer
    level = rng.normal(50, 12, 1000)           # each customer's usual order value
    orders = np.repeat(level, k) + rng.normal(0, 15, k.sum())
    who = np.repeat(np.arange(1000), k)
    mean = np.bincount(who, orders) / k        # one number per customer
    a, b = mean[:500], mean[500:]
    wins["careful"] += abs(z(a, b)) > 1.96
    wins["five looks"] += any(abs(z(a[:n], b[:n])) > 1.96 for n in [100, 200, 300, 400, 500])
    wins["orders as rows"] += abs(z(orders[who < 500], orders[who >= 500])) > 1.96
for name, w in wins.items():
    print(f"{name:15} {w / 10:.1f}% false winners")
```

The careful analysis keeps its promise. Looking five times brings false winners to 14%. Counting orders instead of customers brings them to about 21%.

This lesson shows how to get an answer faster **without** cheating, and how to notice a broken test. The company and all the data are invented, so we always know the true effect.

!def A/A test | An experiment in which both groups get exactly the same thing. There is no true difference, so it shows how often your method finds a winner that is not real.

?check | An A/A test is repeated 1,000 times at the 5% level, and 210 tests show a winner. What does this tell you? | The page is better than itself | The method of analysis is broken | The team was very lucky | The significance level should be raised to 21% | 1 | About 50 of 1,000 should win by chance. 210 means that the method understates the noise.

=== variance | Remove noise before you add customers
Suppose we test a new menu page, and the metric is spend per customer in one month. Some customers spend 20 euros and some 200. This variation is **noise**, and it hides a small effect. More customers would help, but that is slow.

A better question is: **how much of this noise did we know in advance?** A customer who spent 150 euros last month will probably spend a lot this month too, with any page. So we subtract the part we could predict.

This is the idea of **CUPED**, a method published by researchers at Microsoft in 2013. For each customer:

adjusted spend = spend − θ × (spend before − average spend before)

The number θ (theta) is the slope from lesson 11, covariance ÷ variance: how much the spend rises with one more euro before the test.

```anim CUPED with six customers
x = np.array([20, 40, 60, 10, 30, 50]); y = np.array([22, 38, 60, 21, 39, 60]); th = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum(); adj = y - th * (x - x.mean())
F("Spend during the test: three customers with the old page and three with the new one. Both averages are 40. No effect?", T("spend"), P("old", y[:3]), P("new", y[3:]), O("→"), P("difference", y[3:].mean() - y[:3].mean(), hl=True))
F("Look at the month before. By chance, the new group got customers who spend less: 30 on average, against 40.", T("before"), P("old", x[:3]), P("new", x[3:], hl=np.ones(3, bool)))
F("Over all six, one more euro before the test goes with 0.88 euros more during the test.", T("theta = cov(before, spend) / var(before)"), P("theta", round(th, 2), hl=True))
F("The overall average before is 35. The first customer spent 15 less than that, so we add 0.88 × 15 = 13.2.", T("22 - 0.88 * (20 - 35)"), P("spend", 22), O("+"), P("correction", 13.2), O("="), P("adjusted", round(adj[0], 1), hl=True))
F("Do this for everyone. Inside each group, the values are now close together.", T("spend - theta * (before - 35)"), P("old", adj[:3].round(1)), P("new", adj[3:].round(1)))
F("The difference is now 8.8 euros. It was hidden by an unlucky split and by differences between people.", T("new.mean() - old.mean()"), P("difference", round(adj[3:].mean() - adj[:3].mean(), 1), mark=True))
```

!def CUPED | Controlled-experiment using pre-experiment data. It subtracts from each customer's result the part that data from before the test could predict.

?check | Why may CUPED use last month's spend? | It is always larger | The new page cannot have changed it | It is the same for all customers | All customers agreed to spend the same amount before the test | 1 | The test started later, so the correction removes noise and no part of the effect.

---
Now with 2,000 customers and a true effect of 2 euros.

```python
import numpy as np
rng = np.random.default_rng(3)
n = 2000
new = np.repeat([0, 1], n // 2)                       # 0 = old page, 1 = new page
before = rng.gamma(4, 15, n)                          # spend in the month before the test
spend = 50 + 0.8 * before + 2 * new + rng.normal(0, 18, n)     # true effect: 2 euros

def report(name, v):
    a, b = v[new == 0], v[new == 1]
    diff = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    low, high = diff - 1.96 * se, diff + 1.96 * se
    print(f"{name:6} {diff:5.2f}  SE {se:.2f}  95% CI {low:5.2f} to {high:.2f}")

theta = np.cov(before, spend)[0, 1] / before.var(ddof=1)
adjusted = spend - theta * (before - before.mean())
report("plain", spend)
report("CUPED", adjusted)
print("theta:", round(theta, 2), " correlation:", round(np.corrcoef(before, spend)[0, 1], 2))
```

The plain interval, −1.91 to 3.37, cannot tell us anything. With CUPED, the same customers give 0.99 to 4.18, which leaves out zero and contains the truth. The standard error (SE) fell from 1.35 to 0.81.

The adjustment does not always push the result up. Here the new group happened to start with customers who spend a little less. Over many tests, both methods give the same average.

```figure Last month explains most of this month's spend
rng = np.random.default_rng(3); n = 2000; new = np.repeat([0, 1], 1000); x = rng.gamma(4, 15, n); y = 50 + 0.8 * x + 2 * new + rng.normal(0, 18, n)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1, 1.1]}); ax[0].scatter(x[::4], y[::4], s=7, color="#8A92A6"); g = np.array([5, 170]); ax[0].plot(g, np.polyval(np.polyfit(x, y, 1), g), color="#2F5BD3", lw=2.2)
ax[0].set_xlabel("spend before the test (€)"); ax[0].set_ylabel("spend during the test (€)"); ax[0].set_title("Much of the noise is known", fontsize=9.5, loc="left")
for i, (d, lo, hi, c, name) in enumerate([(2.58, .99, 4.18, "#2F5BD3", "with CUPED"), (.73, -1.91, 3.37, "#8A92A6", "plain")]):
    ax[1].plot([lo, hi], [i, i], color=c, lw=5, solid_capstyle="butt"); ax[1].scatter(d, i, s=60, color=c, edgecolor="white", zorder=3); ax[1].text(lo, i + .17, name, fontsize=9, color="#16171B")
ax[1].axvline(0, color="#16171B", lw=1); ax[1].axvline(2, color="#1F8A4F", lw=1.2, ls="--"); ax[1].text(2.08, 1.42, "true effect", fontsize=8.5, color="#1F8A4F"); ax[1].set_ylim(-.4, 1.65); ax[1].set_yticks([]); ax[1].set_xlabel("new minus old (€), 95% interval"); ax[1].set_title("Same customers, clearer answer", fontsize=9.5, loc="left"); ax[1].spines["left"].set_visible(False); fig.tight_layout()
```

?check | CUPED changed a measured effect from 5.0 to 3.8 euros. What is a fair reading? | CUPED always makes results smaller | One group began with bigger spenders, and that was corrected | The effect is exactly 1.2 euros | The new page made people spend less before the test had begun | 1 | The correction can go either way. It removes a difference that was there before the test.

---
How much does it save? If the **correlation** between the metric and the earlier data is ρ (rho), then

variance after ÷ variance before = 1 − ρ²

You need fewer customers by the same share.

```python
for r in [0.2, 0.5, 0.7, 0.8, 0.9]:
    left = 1 - r ** 2
    print(f"correlation {r}: variance left {left:4.0%}, 40,000 become {40_000 * left:6,.0f}")
```

With a correlation of 0.7, about half of the customers are enough. With 0.2 you save almost nothing.

The best column is usually **the same metric from the weeks before**. Name it in your plan, before you see results.

?check | The correlation between the metric and last month's value is 0.6. How much of the variance is left after CUPED? | 40% | 64% | 60% | 36%, because the correlation is multiplied by itself | 1 | 1 − 0.6² = 1 − 0.36 = 0.64.

---
**Regression adjustment** does the same job. Fit the metric on a 0/1 column for the new page and on the earlier spend. The coefficient of the 0/1 column is the adjusted effect.

```python
import numpy as np
rng = np.random.default_rng(3)
n = 2000
new = np.repeat([0, 1], n // 2)
before = rng.gamma(4, 15, n)
spend = 50 + 0.8 * before + 2 * new + rng.normal(0, 18, n)
visits = 0.05 * spend + rng.normal(0, 1, n)           # counted DURING the test

def effect(*columns):
    X = np.column_stack([np.ones(n), new, *columns])
    b = np.linalg.lstsq(X, spend, rcond=None)[0]
    r = spend - X @ b
    se = np.sqrt(np.diag(r @ r / (n - X.shape[1]) * np.linalg.inv(X.T @ X)))
    return f"{b[1]:.2f} (SE {se[1]:.2f})"

print("no adjustment:          ", effect())
print("spend before the test:  ", effect(before))
print("visits during the test: ", effect(before, visits))
```

The second line agrees with CUPED. The third looks even more precise, but it is **wrong**. Visits were counted *during* the test, and they rise with spend. If we hold them constant, we remove part of the effect that we want to measure.

So there is one hard rule: **adjust only for what was measured before the test began.**

New customers have no earlier spend. Give them the average value, and add a 0/1 column for "is a new customer".

?check | Which column may you use for adjustment in a test of a new menu page? | Minutes on the page during the test | Number of orders in the month before the test | Rating given after the first order in the test | Number of dishes opened, because it is closely related to spend | 1 | It was fixed before the test. The page itself may change the others.

---
drill | variance

=== sequential | Look early without fooling yourself
Lesson 7 showed that **peeking** creates false winners. Here is the reason. After each batch of customers, the z-score moves. Without a true effect it wanders around zero. One look asks: "is it outside ±1.96 now?" Many looks ask: "was it **ever** outside?" That is much easier to pass by luck.

```python
import numpy as np
rng = np.random.default_rng(1)
sims = 20_000
for looks in [1, 2, 5, 10, 20]:
    steps = rng.normal(size=(sims, looks))     # luck in each batch, no true effect
    z = steps.cumsum(axis=1) / np.sqrt(np.arange(1, looks + 1))    # z after each look
    print(f"{looks:2} looks: {(np.abs(z) > 1.96).any(axis=1).mean():.1%} false winners")
```

With 20 looks, a quarter of all useless changes look like winners. The limit 1.96 works for **one** look only. But if the new page is harmful, you want to stop early.

?check | Why does looking more often create more false winners at the limit 1.96? | The data gets worse with each look | The z-score gets more chances to cross the limit by luck | The effect grows with every look | Each look removes some of the customers from the running test | 1 | The z-score wanders. The more often you check, the more likely you catch it at an extreme moment.

---
A **group sequential design** fixes the number of looks and the limit for each look in advance. We can find the limits by simulation: create many tests with no effect, and choose limits that only 5% of them **ever** cross.

```anim One useless page, five looks
s = np.array([1.2, 1.9, -0.4, -1.5, 0.3]); k = np.arange(1, 6); z = s.cumsum() / np.sqrt(k); lim = np.array([4.56, 3.22, 2.63, 2.28, 2.04])
F("The page has no effect. Each batch brings some luck: here is the z-score of each batch alone.", T("steps"), P("batch 1 to 5", s))
F("Add the luck up. After two batches the total is 3.1.", T("steps.cumsum()"), P("running total", s.cumsum().round(1), hl=[(0, 1)]))
F("Divide by the square root of the number of batches. This is the z-score at each look.", T("total / sqrt(look)"), P("z at each look", z.round(2)))
F("With the limit 1.96, we stop at look 2 and announce a winner. It is false.", T("abs(z) > 1.96"), P("z at each look", z.round(2), hl=np.abs(z) > 1.96))
F("Now use limits that are strict at first. Nothing crosses, and the lucky moment passes.", T("abs(z) > limits"), P("z at each look", z.round(2)), P("limits", lim, mark=np.ones(5, bool)))
F("Repeat this many times. The limits are chosen so that only 5% of the useless pages ever cross one of them.", T("share that ever crosses"), P("fixed 1.96", "14%", hl=True), P("these limits", "5%", mark=True))
```

```python
import numpy as np
rng = np.random.default_rng(1)
k = np.arange(1, 6)                                          # five looks
z = rng.normal(size=(200_000, 5)).cumsum(axis=1) / np.sqrt(k)      # no true effect

flat = np.quantile(np.abs(z).max(axis=1), 0.95)              # the same limit at each look
c = np.quantile((np.abs(z) * np.sqrt(k / 5)).max(axis=1), 0.95)
falling = c * np.sqrt(5 / k)                                 # strict first, easier later
print("flat limit:    ", round(flat, 2))
print("falling limits:", falling.round(2))
for name, limit in [("flat", flat), ("falling", falling)]:
    crossed = np.maximum.accumulate(np.abs(z) > limit, axis=1).mean(axis=0)
    print(f"{name:8} false winners so far (%):", (crossed * 100).round(1))
```

There are two classic shapes:

- **Flat (Pocock):** 2.41 at all five looks. It is easier to stop early, but the last look is much harder than 1.96.
- **Falling (O'Brien-Fleming):** 4.56 at the first look and 2.04 at the last. You stop early only for a very clear result, and you lose almost nothing at the end. This is often the better choice.

!def Group sequential design | An experiment with a planned number of looks and a limit for each look. Over all looks together, the chance of a false winner stays at the chosen level, such as 5%.

The last two lines of that output show a budget. You have 5% of error to spend, and each look uses some of it. This is **alpha spending**. The flat design spends 1.6 points at the first look. The falling design has spent only 0.1 after two looks.

```figure Two ways to look five times
k = np.arange(1, 6); fall = 2.04 * np.sqrt(5 / k); z = np.array([1.2, 1.9, -0.4, -1.5, 0.3]).cumsum() / np.sqrt(k); fig, ax = plt.subplots(figsize=(6.6, 3.1))
ax.plot(k, fall, color="#2F5BD3", marker="o", lw=2); ax.plot(k, np.full(5, 2.41), color="#16171B", marker="o", lw=2); ax.axhline(1.96, color="#B42318", ls="--", lw=1.3); ax.plot(k, z, color="#8A92A6", marker="s", ms=5, lw=1.5)
ax.text(1.12, 4.5, "falling limits", color="#2F5BD3", fontsize=9); ax.text(1, 2.55, "flat limit 2.41", color="#16171B", fontsize=9); ax.text(5.08, 1.72, "1.96", color="#B42318", fontsize=9, va="center"); ax.text(3.15, 1.42, "a page with no effect", color="#16171B", fontsize=9)
ax.set_xticks(k); ax.set_xlim(.8, 5.5); ax.set_ylim(0, 5); ax.set_xlabel("look"); ax.set_ylabel("z-score"); ax.set_title("Only the 1.96 line is fooled at look 2", fontsize=10.5, loc="left")
```

A holiday may delay a look. A **spending function** then recalculates the limits. The time of a look may change, but not **because** of the results.

!def Alpha spending | Dividing the allowed chance of a false winner over the looks of an experiment.

?check | A test has the limits 4.56, 3.22, 2.63, 2.28 and 2.04. At look 2 the z-score is 2.5. What should the team do? | Launch, because 2.5 is above 1.96 | Continue to the next look | Stop, since the page does not work | Launch, because 2.5 is above the limit of the last look | 1 | The limit at look 2 is 3.22. Early luck often looks like this.

---
What do we gain, and what do we pay? Here are the falling limits for a test planned with 80% power.

```python
import numpy as np
rng = np.random.default_rng(4)
k = np.arange(1, 6)
limit = 2.04 * np.sqrt(5 / k)
for effect in [0, 1]:
    drift = effect * 2.8 * np.sqrt(k / 5)                # 2.8 at the end gives about 80% power
    z = rng.normal(size=(100_000, 5)).cumsum(axis=1) / np.sqrt(k) + drift
    hit = np.abs(z) > limit
    found = hit.any(axis=1)
    stop = np.where(found, hit.argmax(axis=1), 4)        # position of the last look used
    seen = z[np.arange(len(z)), stop] / (2.8 * np.sqrt((stop + 1) / 5))
    used = ((stop + 1) / 5).mean()
    print(f"true effect {effect}: declared {found.mean():.1%}, data used {used:.0%}")
    if effect:
        for s in [1, 2, 3, 4]:
            m = found & (stop == s)
            size = seen[m].mean()
            print(f"  stopped at look {s + 1}: {m.mean():5.1%} of tests, measured {size:.2f}")
```

Without an effect, 4.9% of the tests win, as promised. With a real effect, 79% of the tests find it, and on average they need only 80% of the customers.

But the true effect is 1.00, and tests that stopped at look 2 measured **2.07**. A test stops early only when its result is very high, and part of that is luck. This is the **winner's curse**, one more reason why forty winners can add up to little growth.

!def Winner's curse | The effect measured in tests that were selected because they won is too large on average.

?check | A test stops at the second of five looks with a lift of 8%. What should you expect after launch? | A lift of exactly 8% | A lift that is probably smaller than 8% | A lift of zero, as the test was stopped | A lift larger than 8%, because the test could be stopped so early | 1 | The effect may be real, but early stopping selects results that are too high.

---
Some teams want to look at **any** time, without a plan. **Always-valid** methods allow this. One well-known limit, for n customers in each group, is

limit = √( 2 × (1 + 1/(nτ²)) × ln( √(nτ² + 1) / 0.05 ) )

Here ln is the natural logarithm. You choose τ² (tau squared) before the test. It decides at which sample size the limit is lowest.

```python
import numpy as np
rng = np.random.default_rng(6)
n = np.arange(1, 10_001)                          # customers per group so far
tau2 = 1 / 1000                                   # a tuning choice, made before the test
limit = np.sqrt(2 * (1 + 1 / (n * tau2)) * np.log(np.sqrt(n * tau2 + 1) / 0.05))
for m in [500, 2000, 5000, 10_000]:
    print(f"after {m:6,} per group the z-score must pass {limit[m - 1]:.2f}")
fixed = always = 0
for test in range(1000):
    z = rng.normal(size=10_000).cumsum() / np.sqrt(n)        # no true effect
    fixed += (np.abs(z[99:]) > 1.96).any()
    always += (np.abs(z[99:]) > limit[99:]).any()
print("a look after every customer:")
print(f"false winners with 1.96: {fixed / 10:.1f}%, with this limit: {always / 10:.1f}%")
```

With a look after every customer, the limit 1.96 turns about half of all useless pages into winners. The always-valid limit keeps the errors below 5%. But it is above 3, so you need more customers.

So use one look for an answer on a fixed date, falling limits for a few planned chances to stop, and an always-valid limit for a live dashboard.

!def Always-valid test | A test with a limit so wide that you may look as often as you like. The total chance of a false winner still stays below the chosen level.

?check | Why not use an always-valid limit for every experiment? | It allows too many false winners | It needs a larger z-score, and so more customers | It works only for medicines | It can be calculated only after the end of the test | 1 | With one planned look, 1.96 is enough and the test is shorter.

---
drill | sequential

=== ratio | Ratios and the right unit
We randomise **customers**, but the metric is spend per **order**.

| Randomised | Metric | Units that are independent |
|---|---|---|
| customer | spend per customer | customers |
| customer | spend per order | customers, **not** orders |
| clinic | waiting time per patient | clinics, **not** patients |

Orders from one customer are alike, so ten orders from one customer bring less information than ten orders from ten customers. If you treat orders as independent, the standard error is too small, and you get the 21% false winners from the start.

The rule: **the unit you randomise is the unit you analyse.**

!def Unit of randomisation | The thing that is put at random into a group: a customer, a clinic, a city. The standard error must be based on these units.

?check | A shop randomises 2,000 customers, who place 9,000 orders. How many independent units does the test have? | 9,000 | 2,000 | 4.5 | 11,000, because customers and orders were both counted | 1 | Orders from the same customer are related, so they are not separate evidence.

---
Spend per order is a **ratio metric**: total spend ÷ total orders. The **delta method** gives its standard error from one number per customer. If the ratio is r, a customer with x orders is expected to spend r × x. What is left over is

left = spend − r × orders

Then SE(r) = standard deviation of left ÷ √n ÷ average orders per customer.

```anim The delta method with five customers
x = np.array([1, 2, 3, 4, 5]); y = np.array([20, 30, 75, 70, 105]); r = y.sum() / x.sum(); l = y - r * x
F("Five customers with their orders and their total spend.", T("orders, spend"), P("orders", x), P("spend", y))
F("The ratio: 300 euros ÷ 15 orders = 20 euros per order.", T("r = spend.sum() / orders.sum()"), P("spend", 300), O("÷"), P("orders", 15), O("="), P("r", 20, hl=True))
F("What would each customer spend at exactly 20 euros per order?", T("r * orders"), P("expected", (r * x).astype(int)))
F("Subtract. One number per customer is left, and these numbers add up to zero.", T("left = spend - r * orders"), P("left", l.astype(int), hl=np.ones(5, bool)))
F("Their standard deviation is 10.6. Divide by √5, as for any mean: 4.74.", T("left.std(ddof=1) / sqrt(5)"), P("sd", round(l.std(ddof=1), 1)), O("→"), P("per customer", round(l.std(ddof=1) / 5 ** .5, 2), hl=True))
F("Divide by the 3 orders of an average customer. The SE of the ratio is 1.58 euros per order.", T("4.74 / orders.mean()"), P("SE of r", round(l.std(ddof=1) / 5 ** .5 / 3, 2), mark=True))
```

The formula is an approximation for large samples. Five customers are far too few for a real test.

!def Delta method | A way to get the standard error of a calculated number, such as a ratio. For a ratio it uses one leftover value per unit: top − ratio × bottom.

?check | The ratio is 20 euros per order. A customer placed 4 orders and spent 70 euros. What is the leftover value? | 50 | −10 | 17.5 | 80, because each order should cost twenty euros | 1 | Expected: 20 × 4 = 80. Left over: 70 − 80 = −10.

---
Now 1,000 customers per group, and a true effect of 1.50 euros per order. We check the delta method against the **bootstrap** from lesson 6, which needs no formula.

```python
import numpy as np
rng = np.random.default_rng(8)

def group(n, lift):
    orders = 1 + rng.poisson(3, n)
    level = rng.normal(50 + lift, 12, n)
    spend = orders * level + rng.normal(0, 15 * np.sqrt(orders))
    return spend, orders

def ratio(spend, orders):
    r = spend.sum() / orders.sum()
    left = spend - r * orders                                # what the ratio does not explain
    return r, np.sqrt(left.var(ddof=1) / len(left)) / orders.mean()

a, b = group(1000, 0), group(1000, 1.5)
(ra, sa), (rb, sb) = ratio(*a), ratio(*b)
d, se = rb - ra, np.hypot(sa, sb)
print(f"old {ra:.2f}, new {rb:.2f} euros per order")
print(f"difference {d:.2f}, SE {se:.2f}, 95% CI {d - 1.96 * se:.2f} to {d + 1.96 * se:.2f}")

def boot(spend, orders):                                     # draw whole customers again
    i = rng.integers(0, len(spend), (2000, len(spend)))
    return spend[i].sum(axis=1) / orders[i].sum(axis=1)
diffs = boot(*b) - boot(*a)
print(f"bootstrap: SE {diffs.std():.2f}, 95% CI", np.percentile(diffs, [2.5, 97.5]).round(2))
```

The two methods agree. The report is "about 1.6 euros more per order; anything between 0.3 and 2.9 euros fits the data".

The bootstrap draws **customers** again, each with all their orders. If you draw single orders, you repeat the unit mistake, and the interval becomes too narrow. The bootstrap is slower, but it also works for a median.

?check | How should you bootstrap spend per order in a test that randomised customers? | Draw single orders at random | Draw customers, each with all their orders | Draw days, without the customers | Draw only customers who placed exactly one order | 1 | The bootstrap must repeat what was random in the real test: the choice of customers.

---
A ratio can rise for a bad reason: the **bottom** can fall.

```python
import pandas as pd
t = pd.DataFrame({"customers": [10_000, 10_000], "orders": [30_000, 24_000],
                  "spend": [900_000, 792_000]}, index=["old", "new"])
t["spend per order"] = t["spend"] / t["orders"]
t["orders per customer"] = t["orders"] / t["customers"]
t["spend per customer"] = t["spend"] / t["customers"]
print(t.iloc[:, 3:].T)
```

Spend per order went up by 10%. But customers order less often, and each one now spends 79 euros instead of 90. The company loses money.

So never launch on a ratio alone. Show the top and the bottom **per randomised unit**, here per customer.

?check | Clicks per search rose by 15% after a change. What should you check first? | The colour of the search button | Whether people now make fewer searches | Whether the ratio has enough decimals | Whether the clicks came from people who also clicked last year | 1 | A ratio rises when its bottom falls. That can hide a loss.

---
drill | ratio

=== interference | When people affect each other
So far we assumed that one customer's result does not depend on **another** customer's group. This is often false.

On a Friday evening, the couriers can deliver 550 meals. With the old page, 50% of customers want to order. With the new page, 60% do.

```anim The lift that disappears
F("1,200 customers, 600 for each page. With the old page 300 want a meal, and with the new page 360.", T("600 * 0.5   and   600 * 0.6"), P("old wants", 300), P("new wants", 360))
F("Together they want 660 meals, but the couriers can deliver only 550.", T("300 + 360"), P("wanted", 660), O(">"), P("capacity", 550, hl=True))
F("So 550 of 660 wishes are served: 83%. This hits both groups.", T("550 / 660"), P("served", "83%", hl=True))
F("The old group gets 250 meals and the new group gets 300. The test shows +20%.", T("300 / 250 - 1"), P("old", 250), P("new", 300), O("→"), P("lift in the test", "+20%", hl=True))
F("Now launch the new page for everyone. 720 meals are wanted, and 550 are delivered.", T("min(1200 * 0.6, 550)"), P("wanted", 720), O("→"), P("delivered", 550))
F("With the old page for everyone it was 600 wanted and 550 delivered. The true effect is zero.", T("550 - 550"), P("true effect", 0, mark=True))
```

The new group did not create new meals. It **took couriers from the old group**. The calculation was right, but the design was wrong.

!def Interference | When the treatment of one unit changes the result of another unit. The difference between the groups then does not show what a full launch would do.

?check | A test on a busy evening shows +20% orders, but after launch the total does not change. What is the likely reason? | The p-value was rounded | The new group took couriers from the old group | The customers forgot the new page | The test was too short to show the correct effect | 1 | Both groups shared a limited supply. One group's gain was the other group's loss.

---
The error can go in both directions:

| Situation | What happens | The test shows |
|---|---|---|
| shared couriers, stock or budget | the new group takes from the old group | too much |
| chat, or advice that patients pass on | the old group profits too | too little |

Before every test, ask: **do the groups share something that can run out? Can people in one group reach people in the other?** If both answers are no, a normal test is fine. If one is yes, choose a **unit** that is large enough to keep the effects inside: a city, a school, a group of friends.

?check | A chat app gives half of its users a voice message feature. They send messages to everyone, and everyone becomes more active. What will the user-level test show? | Too large an effect | Too small an effect | The exact effect | No result at all, since a chat app cannot be tested | 1 | The comparison group profits as well, so the gap between the groups is too small.

---
A **cluster-randomised** test gives a whole city the old or the new page. Lesson 14 explains this design. Here are both designs for 40 cities with different numbers of couriers.

```python
import numpy as np
rng = np.random.default_rng(12)
cities, people = 40, 1200
capacity = rng.uniform(450, 900, cities)     # meals per evening in each city
def orders(share_new):                                      # share of people with the new page
    want_old, want_new = people * (1 - share_new) * 0.5, people * share_new * 0.6
    served = np.minimum(1, capacity / (want_old + want_new))
    return want_old * served, want_new * served
truth = (orders(np.ones(cities))[1] - orders(np.zeros(cities))[0]).mean()
half = np.full(cities, 0.5)
old, new = orders(half)
print(f"true effect of a full launch:  {truth:5.1f} orders per city")
print(f"split people inside each city: {2 * (new - old).mean():5.1f}")

last_month = orders(np.zeros(cities))[0] + rng.normal(0, 8, cities)
treated = rng.permutation(np.repeat([0.0, 1.0], cities // 2))
y = sum(orders(treated)) + rng.normal(0, 8, cities)
theta = np.cov(last_month, y)[0, 1] / last_month.var(ddof=1)
adjusted = y - theta * (last_month - last_month.mean())
for name, v in [("cities, plain", y), ("cities, CUPED", adjusted)]:
    a, b = v[treated == 0], v[treated == 1]
    se = np.sqrt(a.var(ddof=1) / 20 + b.var(ddof=1) / 20)
    print(f"{name}: {b.mean() - a.mean():5.1f}  (SE {se:.1f}, from 40 cities)")
```

The split inside each city says 110 more orders. The truth is 61. Both city results are within one SE of the truth, but the plain SE is large: 25.5. With each city's orders from **last month**, CUPED halves it to 12.9.

Use **one number per city**: the 48,000 people are not 48,000 pieces of evidence. With few clusters, use the t distribution from lesson 6, with the number of clusters minus 2 as degrees of freedom.

?check | A test with 40 cities and 48,000 people shows a large SE. Which step helps most? | Count each person as one unit | Adjust with each city's orders from before the test | Add more people in the same 40 cities | Leave out the SE, because the number of people is so large | 1 | The cities differ a lot, and much of that was known before.

---
What if there is only **one** city? Then you can switch over **time**. In a **switchback** design the whole city gets the old or the new version for some hours, again and again, in random order.

```figure A switchback plan for one city, two of its days
rng = np.random.default_rng(3); fig, ax = plt.subplots(figsize=(7.2, 2.4)); a = [1, 0, 0, 1, 0, 1]; from matplotlib.patches import Rectangle as R
for row, pat in enumerate([a, [1 - v for v in a]]):
    for j, v in enumerate(pat):
        c = "#2F5BD3" if v else "#B9BDC7"; y = 1 - row; ax.add_patch(R((j * 4 + .05, y + .1), 1.95, .8, fc="#EAF0FF" if v else "white", ec=c, lw=1)); ax.add_patch(R((j * 4 + 2, y + .1), 1.95, .8, fc=c, ec=c, lw=1)); ax.text(j * 4 + 3, y + .5, "new" if v else "old", ha="center", va="center", fontsize=9, color="white" if v else "#16171B")
ax.set_xlim(0, 24); ax.set_ylim(0, 2); ax.set_xticks(range(0, 25, 4)); ax.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)], fontsize=8.5); ax.set_yticks([.5, 1.5]); ax.set_yticklabels(["day 2", "day 1"], fontsize=9); ax.spines[["left", "bottom"]].set_visible(False); ax.tick_params(length=0)
ax.set_title("Day 2 mirrors day 1. The first two hours of each block (pale) are not used", fontsize=10, loc="left")
```

The unit is now a **block of time**.

- **Hours differ.** Dinner is busier than night. So pair the blocks: the same hours on two days, one with each version, in random order. Then compare inside each pair.
- **The past stays for a while.** After a switch, couriers are still busy with the old plan. This is **carryover**. Leave out the first part of each block.

```python
import numpy as np
rng = np.random.default_rng(5)
pairs, hours = 42, 4                                  # 42 pairs of 4-hour blocks = 14 days
true = 6             # extra deliveries per hour, once it is settled
base = np.tile([4, 10, 40, 30, 55, 20], 7)            # six blocks a day, very different hours
settled = np.array([0.3, 0.8, 1, 1])                  # after a switch the old state lingers
new = base[:, None] + true * settled + rng.normal(0, 4, (pairs, hours))
old = base[:, None] + true * (1 - settled) + rng.normal(0, 4, (pairs, hours))

for name, keep in [("all four hours", slice(0, 4)), ("last two hours", slice(2, 4))]:
    d = new[:, keep].mean(axis=1) - old[:, keep].mean(axis=1)      # one number per pair
    se = d.std(ddof=1) / np.sqrt(pairs)
    low, high = d.mean() - 2.02 * se, d.mean() + 2.02 * se     # 2.02 from t, 41 df
    print(f"{name}: {d.mean():.2f}  95% CI {low:.2f} to {high:.2f}")
```

The true effect is 6 more deliveries per hour. With all four hours we get about half of it, because the first hours mix the two versions. With the last two hours, the interval is wider, but it contains the truth.

!def Switchback design | An experiment in which one system, such as a city, gets the old and the new version in random order over blocks of time.

?check | In a switchback test, why are the first hours of each block left out? | They are always the busiest hours | They still carry effects of the version before | Fewer hours give a smaller standard error | The couriers need them for training on the new version | 1 | Right after a switch, the system is a mixture of both versions.

---
drill | interference

=== platform | From one test to a system you can trust
The first check of every test takes one line: **did the groups get the sizes we planned?** A chi-square test compares the counts with the plan. A very small p-value means **sample ratio mismatch** (SRM).

```python
from scipy import stats
for name, a, b in [("test 1", 50_210, 49_790), ("test 2", 50_600, 49_400)]:
    p = stats.chisquare([a, b], [(a + b) / 2] * 2).pvalue
    verdict = "STOP" if p < 0.001 else "fine"
    print(f"{name}: {b / (a + b):.1%} saw the new page, p = {p:.2g} -> {verdict}")
```

In test 2, 49.4% looks close to 50%. But with 100,000 customers, chance gives a gap this large only about 1.5 times in 10,000. Perhaps the new page loads slowly, and impatient people leave before they are counted. The groups then contain different kinds of people, and **no result of this test can be trusted**. Find the cause and run the test again. A strict limit such as 0.001 is usual, because this check runs on every test.

The second check is the **A/A test**. With a right method, its p-values are spread evenly between 0 and 1.

```figure P-values from 2,000 tests of a page against itself
rng = np.random.default_rng(7); from scipy import stats as st; pc, po = [], []
for _ in range(2000):
    k = 1 + rng.poisson(3, 400); lv = rng.normal(50, 12, 400); o = np.repeat(lv, k) + rng.normal(0, 15, k.sum()); w = np.repeat(np.arange(400), k); m = np.bincount(w, o) / k
    for v, a, b in [(pc, m[:200], m[200:]), (po, o[w < 200], o[w >= 200])]: v.append(2 * st.norm.sf(abs(b.mean() - a.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for a, v, c, t in [(ax[0], pc, "#1F8A4F", "One value per customer: flat"), (ax[1], po, "#B42318", "Orders as rows: too many small ones")]:
    a.hist(v, bins=20, range=(0, 1), color=c, edgecolor="white", weights=np.full(2000, 1 / 20)); a.axhline(5, color="#16171B", lw=1, ls="--"); a.set_title(t, fontsize=9.5, loc="left"); a.set_xlabel("p-value")
ax[0].set_ylabel("% of tests"); fig.tight_layout()
```

!def Sample ratio mismatch (SRM) | A difference between the planned and the real group sizes that is too large to be luck. The groups can then no longer be compared.

?check | A test planned 50/50 has an SRM p-value of 0.00002 and a lift of 9%. What should you do? | Launch, since 9% is a large lift | Ignore the lift and look for the cause | Give the smaller group a higher weight | Wait some more weeks, until the two groups become equal | 1 | The groups are not comparable. The lift may come only from who is missing.

---
Effects can change with **time**. People click on a new design because it is new. This is the **novelty effect**. The opposite also happens: regular users may be slower at first.

```python
import numpy as np
rng = np.random.default_rng(9)
day = np.arange(1, 29)
effect = 1 + 6 * np.exp(-day / 4) + rng.normal(0, 0.5, 28)   # new minus old, minutes per user
print("average over 28 days:", effect.mean().round(2))
for w in range(4):
    week = effect[7 * w:7 * w + 7]
    print(f"days {7 * w + 1:2} to {7 * w + 7:2}: {week.mean():5.2f}  (SE 0.19)")
```

The average says +1.8 minutes, but the last week shows only about 1. For a decision about next year, the last weeks matter more.

Run a test for **whole weeks**, at least two, because Mondays differ from Saturdays. And plot the effect by **days since the customer first saw the new version**, because new people join the test every day.

!def Novelty effect | A reaction to a change only because it is new. It fades with time, so the first days show too large an effect.

?check | A new button gives +12% clicks in week 1, +5% in week 2 and +2% in weeks 3 and 4. What should you plan with? | +12%, the best week | About +2% | +5.25%, the plain average | Zero, because an effect that changes must be an error | 1 | The early effect was mostly curiosity. The later weeks show what is likely to remain.

---
"Does it work better for some customers?" This is the question of **heterogeneous effects**. A typical report says: "It works in the app (p = 0.02) but not on the website (p = 0.25)." Test the claim itself, which is about the **difference** between the two effects:

```python
import math
from statistics import NormalDist
app, se_app = 3.0, 1.3
web, se_web = 1.6, 1.4
p = lambda z: 2 * (1 - NormalDist().cdf(abs(z)))
print("app: p =", round(p(app / se_app), 3), " web: p =", round(p(web / se_web), 3))
gap, se = app - web, math.hypot(se_app, se_web)
print(f"app minus web: {gap:.1f} (SE {se:.2f}), p = {p(gap / se):.2f}")
```

The gap is 1.4, but with an SE of 1.91 this could easily be chance. **"Significant here and not significant there" is not a difference.** So name a few subgroups **before** the test, compare their effects directly, and correct for the number of comparisons (lesson 7). A surprise is an idea for the **next** test.

!def Heterogeneous effect | An effect that differs between kinds of customers. To show it, compare the effects, not their p-values.

?check | An effect is significant for women (p = 0.03) and not for men (p = 0.09). What follows? | It works for women only | Nothing yet, until the two effects are compared directly | It is harmful for men | The test must be repeated with women only, without any men | 1 | The two effects may be almost equal.

---
In a normal test, half of the customers get the worse version until the end. A **multi-armed bandit** moves customers to the better version while it learns.

**Thompson sampling** is a simple bandit method. For each new visitor, draw one **plausible** rate for each version from its successes and failures so far, and show the version with the highest draw. With little data the draws differ a lot, so an uncertain version still gets a chance.

```anim Thompson sampling, one visitor at a time
rng = np.random.default_rng(4); y = np.array([2, 5, 4]); n = np.array([48, 60, 45]) - y; h = ["A", "B", "C"]; t = lambda v: pd.DataFrame([v], columns=h, index=["value"])
g = rng.beta(1 + y, 1 + n); i = int(g.argmax()); g2 = rng.beta(1 + y, 1 + n + np.eye(3, dtype=int)[i]); j = int(g2.argmax()); hot = lambda q: np.eye(3, dtype=bool)[q].reshape(1, 3)
F("Three headlines, with their sign-ups and refusals so far.", T("yes, no"), P("sign-ups", t(y)), P("refusals", t(n)))
F("The measured rates are close, and each is based on few visitors. We are not sure.", T("yes / (yes + no)"), P("rate (%)", t((y / (y + n) * 100).round(1))))
F("A new visitor arrives. Draw one plausible rate for each headline.", T("rng.beta(1 + yes, 1 + no)"), P("draw (%)", t((g * 100).round(1))))
F(f"Headline {h[i]} has the highest draw, so this visitor sees {h[i]}.", T("draw.argmax()"), P("draw (%)", t((g * 100).round(1)), mark=hot(i)))
F(f"The visitor does not sign up. Add one refusal to {h[i]}: its next draws will be a little lower.", T(f"no['{h[i]}'] += 1"), P("refusals", t(n + np.eye(3, dtype=int)[i]), hl=hot(i)))
F(f"The next visitor gets new draws, and now {h[j]} is the highest, so it still gets a chance. Over many visitors, good headlines are shown more and more often.", T("repeat"), P("draw (%)", t((g2 * 100).round(1)), mark=hot(j)))
```

```python
import numpy as np
rng = np.random.default_rng(2)
true = np.array([0.04, 0.05, 0.07])                   # unknown to the algorithm
yes, no = np.zeros(3), np.zeros(3)
for visitor in range(10_000):
    guess = rng.beta(1 + yes, 1 + no)                 # one plausible rate for each headline
    i = guess.argmax()                                # show the best guess
    if rng.random() < true[i]: yes[i] += 1
    else: no[i] += 1
shown = yes + no
print("shown:    ", shown.astype(int))
print("sign-ups: ", yes.astype(int), " total", int(yes.sum()))
print("rates (%):", (yes / shown * 100).round(1))
print("an equal split would expect", round(10_000 * true.mean()), "sign-ups")
```

About 9,000 of 10,000 visitors saw the best headline. The total was 682 sign-ups, where an equal split would expect 533.

```figure The bandit moves traffic to the best headline
rng = np.random.default_rng(2); true = np.array([.04, .05, .07]); s, f = np.zeros(3), np.zeros(3); ch = np.zeros((10000, 3))
for v in range(10000):
    i = rng.beta(1 + s, 1 + f).argmax(); w = rng.random() < true[i]; s[i] += w; f[i] += 1 - w; ch[v, i] = 1
sh = ch.reshape(20, 500, 3).mean(axis=1) * 100; x = np.arange(20) * 500 + 250; fig, ax = plt.subplots(figsize=(6.6, 2.9))
for i, (c, n) in enumerate([("#8A92A6", "4%"), ("#16171B", "5%"), ("#2F5BD3", "7%")]): ax.plot(x, sh[:, i], color=c, lw=2.4 if i == 2 else 1.8, label=f"headline with a true rate of {n}")
ax.legend(fontsize=8.5, frameon=False, loc="center right"); ax.set_ylim(0, 102); ax.set_xlabel("visitors so far"); ax.set_ylabel("% of visitors"); ax.set_title("The best headline soon gets most of the traffic", fontsize=10.5, loc="left")
```

But the second headline shows 3.7%, although its true rate is 5%. The bandit left it early, after some bad luck, and learned little about it. A bandit is good at **earning**, and a test is good at **knowing**.

Use a bandit for many short-lived versions with a fast result, such as headlines. Use a fixed test when you need the effect with its interval.

!def Thompson sampling | A bandit method that draws a plausible rate for each version from the data so far, and shows the version with the highest draw.

?check | For which decision does a bandit fit best? | A new price system for the next five years | Which of six headlines to show for today's news | Whether a new drug is safe | Whether to rebuild the whole checkout before next year | 1 | There are many options, the result comes fast, and only today's choice matters.

---
Write the plan **before** the test: main metric, unit, adjustment column, looks, subgroups and guardrails (lesson 12: numbers that must not get worse). Then read each result in a fixed order:

| Step | Question | If not |
|---|---|---|
| 1. health | Do the group sizes fit the plan? | stop reading and repair the test |
| 2. harm | Are the guardrails safe? | stop the test |
| 3. effect | Is the main metric past the limit for **this** look? | continue, or end with "no clear difference" |
| 4. value | Is the low end of the interval still worth the cost? | do not launch |

The order matters. If you see a lift of 9% first, you will look for a reason to forgive a broken split. After a launch, keep a small **holdout** group, for example 5% of customers, on the old version for some months. It shows whether the promised growth really comes.

?check | What should you read first in the results of an experiment? | The lift of the main metric | Whether the group sizes match the plan | The subgroup with the largest effect | The comments that customers wrote about the new version | 1 | If the split is broken, every other number is misleading.

---
drill | platform

=== mistakes | Mistakes to watch for
- **Reading the lift first.** Check the group sizes before it.
- **Adjusting for something measured during the test.** Use only data from before.
- **Using 1.96 at every look.** Use limits that fit the number of looks.
- **Believing the size of an early win.** Tests that stop early measure too much.
- **Counting orders when customers were randomised.** The randomised unit is the unit of analysis.
- **Launching on a ratio alone.** Show the top and the bottom per customer.
- **Splitting people who share a limited supply.** Randomise cities or blocks of time.
- **Using a bandit to learn an exact effect.** It learns little about the losers.

=== summary | Summary
| Idea | Remember |
|---|---|
| CUPED | value − θ × (before − mean of before); variance left: 1 − ρ² |
| what to adjust for | only columns from before the test |
| group sequential | planned looks; falling limits 4.56 to 2.04 for five looks |
| always-valid | look at any time, with a higher limit |
| winner's curse | early winners measure too large an effect |
| unit | analyse the unit that was randomised |
| ratio metric | delta method, or bootstrap whole units |
| interference | shared supply: too much; helpful contact: too little |
| cluster, switchback | randomise cities, or blocks of time without carryover |
| SRM | chi-square test on group sizes; below 0.001, do not read the result |
| subgroups | compare effects, not p-values |
| Thompson sampling | draw a plausible rate for each version, show the highest |

**Interview questions.** *How can you make an A/B test shorter without more traffic?* I adjust for the same metric from before the test. With a correlation of 0.7 about half of the customers are enough. *Your manager wants to check the test every week. What do you say?* That is fine if we fix the looks now and use stricter limits for the early ones. *A test has a great lift, but 49.4% of 100,000 users in the new group. Do you launch?* No, the groups are not comparable.

=== exam | Advanced experimentation exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: an experiment readout that cannot be fooled
The delivery app wants one readout for all its tests. Write its functions with numpy, pandas and `scipy.stats`. `df` has one row per customer. Its column `group` holds `"old"` or `"new"`, and the other columns, such as `spend`, `before` and `orders`, are numeric. Differences are always **new − old**. Variances use `ddof=1`, and 95% intervals are the estimate ± 1.96 × SE. Round only the final results.

1. `srm(n_old, n_new, share_new=0.5)`: the p-value of the chi-square test of the two counts against the planned shares, rounded to 4. `share_new` is the planned share of the new group.
2. `effect(df, metric, before=None)`: a tuple `(difference, SE, z)`, each rounded to 2, where z is the unrounded difference ÷ the unrounded SE. The SE is √(variance of old ÷ n of old + variance of new ÷ n of new). If `before` is a column name, first adjust the metric with CUPED. Calculate θ and the mean of `before` from **all** customers, both groups together.
3. `ratio_effect(df, top, bottom)`: a tuple `(difference, low, high)` for the ratio total of `top` ÷ total of `bottom`, each rounded to 2. Use the delta method inside each group, and combine the two standard errors as √(SE_old² + SE_new²).
4. `limit(look, looks)`: the falling limit c × √(looks ÷ look), rounded to 2. Use c = 1.96 for 1 look, 1.977 for 2, 2.004 for 3, 2.024 for 4 and 2.04 for 5. `looks` is always between 1 and 5.
5. `decide(p_srm, z, z_guard, look, looks)`: a word, with L = `limit(look, looks)`. A positive `z_guard` means that the guardrail got better. Check in this order, and return at the first rule that fits. If `p_srm` is below 0.001: `"broken"`. If `z_guard` is −L or lower: `"stop"`. If `z` is −L or lower: `"stop"`. If `z` is L or higher: `"launch"`. If `look` is smaller than `looks`: `"continue"`. Otherwise: `"no clear difference"`.
6. `readout(df, metric, before, guard, look, looks)`: one sentence, for a test planned 50/50. Use `srm` on the number of customers, `effect` with `before` for `metric`, and `effect` without adjustment for the column `guard`, where higher is better. Pass the rounded results to `decide`. Return for example `"spend: +2.58 (SE 0.81), look 5 of 5: launch"`. The difference always has a sign, and both numbers have two decimals. If the decision is `"broken"`, return only `"broken: fix the split, do not read the result"`.

project | readout
