=== why | Knowing a lot from a little
A national health survey wants to know the share of adults with high blood pressure. Measuring all 120 million adults is impossible. Measuring 5,000 well-chosen people takes a few months and gives an answer like "31%, give or take 1.3 percentage points". How can 5,000 people tell you about 120 million, and where does "give or take 1.3" come from?

The answer is one of the most useful results in all of statistics: when you take a **random sample**, the error in your estimate is predictable. It depends on the size of the sample, not on the size of the population, and it shrinks with the square root of the sample size. This lesson builds that idea from the ground up:

| Topic | Question |
|---|---|
| distributions | what shapes does random data take? |
| sampling | when does a sample represent the population? |
| the central limit theorem | how much do sample means vary? |
| confidence intervals | what range is the true value probably in? |
| sample size and the bootstrap | how many do I need, and what if no formula fits? |

```python
import math
p, n = 0.31, 5000
margin = 1.96 * math.sqrt(p * (1 - p) / n)
print(f"estimate {p:.0%}, give or take {margin * 100:.1f} percentage points")
for n in [500, 5000, 50000]:
    print(f"n = {n:6}: margin {1.96 * math.sqrt(p * (1 - p) / n) * 100:.1f} points")
```

Ten times more people only makes the margin about three times smaller (the square root of 10 is 3.16). That square root shapes the cost of every survey and experiment.

!def Sampling | Studying a part of a population (the sample) to learn about the whole. With a random sample, the size of the error can be estimated, so the result comes with a range, not just a number.

?check | A survey's margin of error is 3 points with 1,000 people. Roughly how many people are needed for 1.5 points? | 2,000 | 4,000 | 1,500 | 9,000 | 1 | The margin shrinks with the square root of n. Halving it needs four times as many people: 4,000.

=== dists | The shapes of random data
A **probability distribution** describes how likely each value of a random quantity is. A handful of distributions describe most data you will meet, and knowing which one fits tells you what to expect.

| Distribution | Describes | Example | Parameters |
|---|---|---|---|
| normal | measurements that are the sum of many small effects | adult height, measurement error | mean μ, std σ |
| binomial | number of successes in n yes/no trials | no-shows among 40 appointments | n, p |
| Poisson | number of events in a fixed time or space | emergency arrivals per hour | rate λ |
| uniform | every value in a range equally likely | a random time within an hour | low, high |
| exponential | waiting time between random events | minutes until the next arrival | rate λ |

!def Normal distribution | The symmetric, bell-shaped distribution described by its mean μ and standard deviation σ. About 68% of values lie within 1σ of the mean, 95% within 1.96σ and 99.7% within 3σ.

```figure Four common distributions
rng = np.random.default_rng(8)
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.2))
axs[0].hist(rng.normal(170, 8, 4000), bins=40, color="#2F5BD3"); axs[0].set_title("normal: height (cm)", fontsize=8)
k = np.arange(0, 15); from math import comb
axs[1].bar(k, [comb(40, i) * .12 ** i * .88 ** (40 - i) for i in k], color="#2F5BD3"); axs[1].set_title("binomial: no-shows of 40", fontsize=8)
from math import exp, factorial
axs[2].bar(k, [exp(-4) * 4 ** i / factorial(i) for i in k], color="#2F5BD3"); axs[2].set_title("Poisson: arrivals/hour", fontsize=8)
axs[3].hist(rng.exponential(15, 4000), bins=40, color="#2F5BD3"); axs[3].set_title("exponential: minutes to next", fontsize=8)
for a in axs: a.set_yticks([]); a.tick_params(labelsize=7)
fig.tight_layout()
```

?check | Which distribution fits "the number of patients arriving at an emergency room in one hour"? | Normal | Poisson | Uniform | Exponential | 1 | Counts of events in a fixed period, happening independently at a steady rate, follow a Poisson distribution.

---
For the normal distribution, Python's standard library has everything you need in `statistics.NormalDist`: the share of values below a point (`cdf`), and the point below which a given share falls (`inv_cdf`).

```python
from statistics import NormalDist
height = NormalDist(mu=170, sigma=8)
print("share shorter than 180 cm:", round(height.cdf(180), 3))
print("share between 162 and 178:", round(height.cdf(178) - height.cdf(162), 3))
print("95th percentile:", round(height.inv_cdf(0.95), 1), "cm")
z = NormalDist()
print("z for the middle 95%:", round(z.inv_cdf(0.975), 3))
```

The last line is where the famous **1.96** comes from: 95% of a normal distribution lies within 1.96 standard deviations of the mean (2.5% in each tail).

!def Cumulative distribution function (CDF) | For a value x, the probability that the random quantity is at most x. The CDF of the normal distribution at μ + 1.96σ is 0.975.

?check | Heights are normal with mean 170 and std 8. Roughly what share is between 162 and 178 cm? | 50% | 68% | 95% | 99.7% | 1 | 162 and 178 are one standard deviation either side of the mean, and about 68% of a normal distribution lies within 1σ.

---
The **binomial** distribution counts successes in n independent trials that each succeed with probability p. Its mean is n × p and its standard deviation √(n p (1 − p)). The probability of exactly k successes is:

P(X = k) = C(n, k) × pᵏ × (1 − p)ⁿ⁻ᵏ

```python
from math import comb
n, p = 40, 0.12
pmf = {k: comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)}
print("mean:", n * p, " std:", round((n * p * (1 - p)) ** 0.5, 2))
print("P(exactly 5 no-shows):", round(pmf[5], 3))
print("P(8 or more):", round(sum(v for k, v in pmf.items() if k >= 8), 3))
```

That last number, about 0.1, matches the simulation from lesson 5: now you know the exact formula behind it.

!def Binomial distribution | The distribution of the number of successes in n independent yes/no trials, each with success probability p. Mean n p, standard deviation √(n p (1 − p)).

```anim Building a binomial probability
from math import comb
import numpy as np
n, p, k = 5, 0.2, 2
F("Five appointments, each missed with probability 0.2. What is the chance exactly 2 are missed?", T("n, p, k = 5, 0.2, 2"), P("one way", np.array(["miss", "miss", "come", "come", "come"])))
F("One particular pattern: 0.2 × 0.2 × 0.8 × 0.8 × 0.8 = 0.02048.", T("p ** k * (1 - p) ** (n - k)"), P("one way", np.array(["miss", "miss", "come", "come", "come"]), hl=[(0,), (1,)]), O("→"), P("prob", round(p ** k * (1 - p) ** (n - k), 5), hl=True))
F("But the 2 misses can be any 2 of the 5 appointments: C(5, 2) = 10 patterns.", T("comb(5, 2)"), P("another way", np.array(["come", "miss", "come", "miss", "come"]), hl=[(1,), (3,)]), O("×"), P("patterns", comb(n, k), mark=True))
F("Every pattern has the same probability, so multiply: 10 × 0.02048 = 0.2048.", T("comb(n, k) * p ** k * (1 - p) ** (n - k)"), P("patterns", comb(n, k)), O("×"), P("each", round(p ** k * (1 - p) ** (n - k), 5)), O("="), P("P(X = 2)", round(comb(n, k) * p ** k * (1 - p) ** (n - k), 4), mark=True))
```

?check | Each of 50 orders arrives late with probability 0.1, independently. What is the expected number of late orders? | 10 | 5 | 0.1 | 50 | 1 | The mean of a binomial is n × p = 50 × 0.1 = 5.

---
The **Poisson** distribution counts events that happen independently at a steady average rate λ per period: arrivals per hour, typos per page, failures per month. Its mean and its variance are both λ.

P(X = k) = e^(−λ) λᵏ / k!

```python
from math import exp, factorial
lam = 4
pois = lambda k: exp(-lam) * lam ** k / factorial(k)
print("P(no arrivals in an hour):", round(pois(0), 3))
print("P(more than 8):", round(1 - sum(pois(k) for k in range(9)), 4))
staff_for = next(k for k in range(30) if sum(pois(i) for i in range(k + 1)) >= 0.99)
print("arrivals covered in 99% of hours:", staff_for)
```

A hospital that averages 4 arrivals an hour needs to plan for up to 9 in an hour to cover 99% of hours. Planning for the average would leave it short in more than a third of hours.

?check | Emergency arrivals average 4 per hour. Why should staffing not be planned for exactly 4? | Because the average is always wrong | Because many hours have more than 4 arrivals | Because Poisson data has no average | Because 4 is too small a number for a hospital to measure or plan around | 1 | Arrivals vary around the average. About 37% of hours have more than 4 arrivals, so plan for a high percentile, not the mean.

---
drill | dists

=== sampling | Populations, samples and bias
The **population** is everything you want to know about: all adults in the country, all orders this year, all patients with diabetes. A **sample** is the part you actually measure. A number computed from the sample (a **statistic**) estimates the matching number for the population (a **parameter**).

!def Random sample | A sample where every member of the population has a known, non-zero chance of being chosen, decided by chance rather than by convenience. Only random samples let you calculate how far the estimate is likely to be from the truth.

```python
import numpy as np
rng = np.random.default_rng(1)
population = rng.normal(130, 18, size=200_000)
sample = rng.choice(population, size=400, replace=False)
print("population mean (unknown in real life):", round(population.mean(), 2))
print("sample mean:", round(sample.mean(), 2))
for _ in range(3):
    print("another random sample:", round(rng.choice(population, 400, replace=False).mean(), 2))
```

Each sample gives a slightly different answer, but all are close to the truth. That variation from sample to sample is called **sampling error**, and it is the only error a bigger sample reduces.

?check | A survey of 1,000 randomly chosen voters gives 52%; a second random sample gives 49%. What explains the difference? | One of the surveys must contain errors | Sampling error: random samples differ by chance | The population changed between the two surveys, so both results are right | 1,000 voters is too few to say anything | 1 | Different random samples give slightly different results by chance. That spread is sampling error, and it can be calculated.

---
**Bias** is different, and much more dangerous: a systematic error that a bigger sample does not fix. It comes from *how* the sample was chosen or measured:

| Bias | What happens | Example |
|---|---|---|
| selection bias | some groups are less likely to be in the sample | an online survey misses people without internet |
| non-response bias | the people who answer differ from those who do not | only the angriest customers reply to a satisfaction survey |
| survivorship bias | only the "survivors" are visible | studying successful start-ups to learn what works |
| measurement bias | the measurement itself is off | a blood pressure cuff that reads 5 points high |

```python
import numpy as np
rng = np.random.default_rng(2)
age = rng.integers(18, 90, 100_000)
bp = 100 + 0.6 * age + rng.normal(0, 12, 100_000)
online = rng.random(100_000) < np.where(age < 50, 0.8, 0.2)
print("true mean BP:", round(bp.mean(), 1))
for n in [500, 5000, 20000]:
    idx = rng.choice(np.flatnonzero(online), n, replace=False)
    print(f"online survey of {n:5}: {bp[idx].mean():.1f}")
```

The online survey reaches mostly younger people, so it underestimates blood pressure by about 7 points, whatever its size. A sample of 20,000 is just as wrong as one of 500, only more confident.

!def Sampling bias | A systematic difference between the sample and the population, caused by how the sample was chosen. Unlike sampling error, it does not shrink as the sample grows.

?check | An app surveys users who opened it this week about satisfaction. What bias is most likely? | Measurement bias | Selection bias: unhappy users may have stopped opening it | Survivorship bias cannot happen in apps | No bias at all, since the sample of weekly users is very large | 1 | People who stopped using the app because they were unhappy are not in the sample, so satisfaction will look higher than it is.

---
Two practical sampling designs come up again and again:

- **Stratified sampling**: split the population into groups (strata) such as regions or age bands, and sample each one. It guarantees every group is represented and usually gives more precise estimates.
- **Cluster sampling**: pick whole groups (clinics, schools, villages) at random and measure everyone in them. It is cheaper in the field but less precise, because people in the same cluster tend to be alike.

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(3)
pop = pd.DataFrame({"region": rng.choice(["north", "south", "rural"], 30_000, p=[0.5, 0.35, 0.15])})
strat = pop.groupby("region", group_keys=False).sample(frac=0.01, random_state=1)
print(pop["region"].value_counts(normalize=True).round(3))
print(strat["region"].value_counts(normalize=True).round(3))
```

`groupby(...).sample(frac=...)` takes the same fraction from every region, so the sample has exactly the population's mix.

?check | You must make sure a small rural region is represented in a national survey. Which design helps most? | A simple online survey | Stratified sampling by region | Asking people at the capital's main station | Cluster sampling of the three biggest cities | 1 | Stratifying by region samples every region on purpose, so the small rural one cannot be missed by chance.

---
drill | sampling

=== clt | The central limit theorem
If you took many random samples of the same size and computed each one's mean, how would those means be spread? This **sampling distribution of the mean** is the key to everything that follows, and the **central limit theorem** (CLT) describes it:

1. The sample means are centred on the population mean.
2. Their standard deviation is σ / √n, called the **standard error**.
3. For a large enough n, they follow a normal distribution, **even if the data itself is not normal**.

!def Standard error (SE) | The standard deviation of an estimate across repeated samples: how much the estimate would vary from sample to sample. For a mean it is σ / √n; for a proportion √(p (1 − p) / n).

```python
import numpy as np
rng = np.random.default_rng(5)
stays = rng.exponential(4, 1_000_000)
print("population: mean", round(stays.mean(), 2), "std", round(stays.std(), 2), "(very skewed)")
for n in [5, 30, 200]:
    means = rng.choice(stays, size=(5000, n)).mean(axis=1)
    print(f"n={n:3}: means average {means.mean():.2f}, std {means.std():.3f}, sigma/sqrt(n) = {stays.std() / np.sqrt(n):.3f}")
```

```figure The central limit theorem: skewed data, normal-looking means
rng = np.random.default_rng(5)
x = rng.exponential(4, 400_000)
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.2))
axs[0].hist(x[:20000], bins=60, color="#9AA3AF"); axs[0].set_title("hospital stays", fontsize=8)
for a, n in zip(axs[1:], [2, 10, 50]):
    a.hist(rng.choice(x, (6000, n)).mean(axis=1), bins=50, color="#2F5BD3"); a.set_title(f"means of n = {n}", fontsize=8)
for a in axs: a.set_yticks([]); a.tick_params(labelsize=7)
fig.tight_layout()
```

The stays are very skewed, but the means of 50 stays already form a bell shape, centred on the true mean, and narrower as n grows.

?check | Hospital stays are very skewed. What does the CLT say about the average stay of 100 random patients? | It is skewed in the same way as the stays | Its distribution is close to normal, centred on the true mean | It always equals the median stay | It cannot be predicted at all, because the stays themselves are so skewed | 1 | Means of large enough samples are approximately normal whatever the shape of the data, centred on the population mean with spread σ / √n.

---
The √n is the most important number in sampling. It means precision is expensive: to halve the standard error, you need **four times** the data.

```python
import math
sigma = 18
for n in [25, 100, 400, 1600]:
    print(f"n = {n:5}: standard error = {sigma / math.sqrt(n):.2f}")
```

```anim Standard error shrinks with the square root of n
import numpy as np
n = np.array([25, 100, 400, 1600]); se = (18 / np.sqrt(n)).round(2)
F("Blood pressure varies with σ = 18 between people. How precise is a sample mean?", T("se = sigma / sqrt(n)"), P("n", n))
F("n = 25: SE = 18 / 5 = 3.6.", T("18 / sqrt(25)"), P("n", n, hl=[(0,)]), O("→"), P("SE", se, hl=[(0,)]))
F("Four times the data, n = 100: SE = 18 / 10 = 1.8. Half the error, not a quarter.", T("18 / sqrt(100)"), P("n", n, hl=[(1,)]), O("→"), P("SE", se, hl=[(1,)]))
F("Each 4× increase in n halves the standard error: 3.6, 1.8, 0.9, 0.45.", T("every step: n × 4, SE ÷ 2"), P("n", n, mark=np.ones(4, bool)), O("→"), P("SE", se, mark=np.ones(4, bool)))
```

?check | A sample of 100 gives a standard error of 4. What will it be with 400? | 1 | 2 | 4 | 16 | 1 | Four times the sample size divides the standard error by √4 = 2, so it becomes 2.

---
How large must n be for the normal approximation to work? For roughly symmetric data, 15 to 30 is often enough. For very skewed data (incomes, claims, waiting times) you may need hundreds. For proportions, a common rule is that n p and n (1 − p) should both be at least 10. When in doubt, simulate, or use the bootstrap (later in this lesson).

```python
for n, p in [(50, 0.5), (50, 0.02), (1000, 0.02)]:
    ok = n * p >= 10 and n * (1 - p) >= 10
    print(f"n={n:5}, p={p}: n*p = {n * p:5.1f} -> normal approximation {'fine' if ok else 'not reliable'}")
```

?check | You estimate a rare side effect (p ≈ 0.01) from 200 patients. Is the normal approximation reliable? | Yes, 200 is always enough | No: n × p is only 2, well below 10 | Yes, because p is small | Only if the patients are adults, since children's rates follow other rules | 1 | With n p = 200 × 0.01 = 2, the sampling distribution is very skewed. Use an exact method or a much larger sample.

---
drill | clt

=== ci | Confidence intervals
A **confidence interval** turns an estimate and its standard error into a range: estimate ± z × SE, where z = 1.96 for 95% confidence. It says how precisely the data pins down the true value.

!def 95% confidence interval | A range computed from a sample by a method that, over many repeated samples, contains the true value 95% of the time. For a mean with a large sample: mean ± 1.96 × s / √n.

```python
import math
import statistics as st
bp = [128, 135, 122, 141, 130, 126, 138, 133, 129, 144, 131, 127, 136, 140, 125, 132,
      139, 124, 134, 137, 128, 142, 130, 135, 126, 133, 129, 138, 131, 136]
m, s, n = st.mean(bp), st.stdev(bp), len(bp)
se = s / math.sqrt(n)
print(f"mean {m:.1f}, SE {se:.2f}")
print(f"95% CI: {m - 1.96 * se:.1f} to {m + 1.96 * se:.1f}")
```

```anim Building a 95% confidence interval
import numpy as np
m, s, n = 132.6, 5.72, 30; se = round(s / np.sqrt(n), 2); lo, hi = round(m - 1.96 * se, 1), round(m + 1.96 * se, 1)
F("30 patients: mean blood pressure 132.6, sample std 5.72.", T("m, s, n = 132.6, 5.6, 30"), P("summary", np.array([m, s, n])))
F(f"Standard error: s / √n = {s} / √30 = {se}.", T("se = s / math.sqrt(n)"), P("SE", se, hl=True))
F(f"Margin: 1.96 × {se} = {round(1.96 * se, 2)}. 1.96 covers the middle 95% of a normal distribution.", T("margin = 1.96 * se"), P("margin", round(1.96 * se, 2), hl=True))
F(f"Interval: {m} ± {round(1.96 * se, 2)} = {lo} to {hi}. We are 95% confident the true mean is in this range.", T("(m - margin, m + margin)"), P("95% CI", np.array([lo, hi]), mark=np.ones(2, bool)))
```

?check | A sample mean is 50 with a standard error of 2. What is the approximate 95% CI? | 48 to 52 | 46.1 to 53.9 | 49 to 51 | 40 to 60, ten either side | 1 | 50 ± 1.96 × 2 = 50 ± 3.92, so about 46.1 to 53.9.

---
The interpretation is subtle and often stated wrongly. The true value is fixed; it is the **interval** that changes from sample to sample. "95% confidence" describes the method: if you repeated the study many times, about 95% of the intervals you computed would contain the true value.

```python
import numpy as np
rng = np.random.default_rng(9)
true_mean, sigma, n = 130, 18, 50
hits = 0
for _ in range(10_000):
    x = rng.normal(true_mean, sigma, n)
    se = x.std(ddof=1) / np.sqrt(n)
    hits += abs(x.mean() - true_mean) <= 1.96 * se
print("share of intervals containing the true mean:", hits / 10_000)
```

```figure Twenty 95% intervals from twenty samples: most catch the truth
rng = np.random.default_rng(14)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for i in range(20):
    x = rng.normal(130, 18, 50); m = x.mean(); e = 1.96 * x.std(ddof=1) / np.sqrt(50)
    hit = abs(m - 130) <= e; ax.plot([m - e, m + e], [i, i], color="#2F5BD3" if hit else "#B42318", lw=2); ax.plot(m, i, "o", color="#2F5BD3" if hit else "#B42318", ms=3)
ax.axvline(130, color="#111827", lw=1, ls="--"); ax.text(130.3, 19.6, "true mean", fontsize=8)
ax.set_yticks([]); ax.set_xlabel("blood pressure"); ax.set_title("Each line is one sample's interval; red ones miss", fontsize=10)
```

?check | Which statement about a 95% CI of 127 to 135 is correct? | There is a 95% chance the true mean changes inside it | The method catches the true mean in about 95% of samples | 95% of patients have values between 127 and 135 | The sample mean is 95% likely to be 131, the middle of the interval | 1 | Confidence describes the method over repeated samples. It is not the range of individual patients' values, which is much wider.

---
For a **proportion**, the standard error is √(p (1 − p) / n), so the interval is p ± 1.96 √(p (1 − p) / n). This simple formula (the *Wald* interval) works when n p and n (1 − p) are both at least 10; for small samples or rates near 0 or 1, the **Wilson** interval is better, and many libraries use it.

```python
import math
def wald(k, n):
    p = k / n; e = 1.96 * math.sqrt(p * (1 - p) / n)
    return round(p - e, 3), round(p + e, 3)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; e = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - e, 3), round(c + e, 3)
print("1,550 of 5,000 with high BP:", wald(1550, 5000), wilson(1550, 5000))
print("1 side effect in 40 patients:", wald(1, 40), wilson(1, 40))
```

With 5,000 people the two agree. With 1 event in 40, Wald gives a lower limit below zero, which is impossible; Wilson stays sensible.

?check | 2 of 30 patients had a side effect. Why might the simple Wald interval be a poor choice? | Wald intervals only work for means | n × p is 2, so the normal approximation is poor | 30 patients is too many for Wald, which is meant for small studies | Side effects cannot have intervals | 1 | With so few events the sampling distribution is skewed, and Wald can even go below zero. Use the Wilson interval.

---
For a **small sample mean** (say n < 30) with an unknown σ, use the *t* distribution instead of 1.96. It has heavier tails to account for the extra uncertainty in s. Its 95% multiplier depends on n − 1 (the degrees of freedom): about 2.26 for n = 10, 2.09 for n = 20, 2.05 for n = 30, and it approaches 1.96 as n grows. SciPy gives it with `scipy.stats.t.ppf(0.975, n - 1)`.

```python
import math, statistics as st
t975 = {5: 2.776, 10: 2.262, 20: 2.093, 30: 2.045}
x = [7.1, 6.8, 7.9, 8.2, 7.4, 6.9, 7.6, 8.0, 7.2, 7.7]
n = len(x); m, s = st.mean(x), st.stdev(x)
print("with 1.96:", round(m - 1.96 * s / math.sqrt(n), 2), "to", round(m + 1.96 * s / math.sqrt(n), 2))
print("with t:   ", round(m - t975[n] * s / math.sqrt(n), 2), "to", round(m + t975[n] * s / math.sqrt(n), 2))
```

?check | Why use a t multiplier instead of 1.96 for a mean from 8 patients? | t gives a narrower interval | It allows for the extra uncertainty of estimating σ from few points | 1.96 only works for proportions | t is required whenever the data is skewed, whatever the sample size is, small or large | 1 | With few points, s itself is uncertain. The t distribution has heavier tails, giving a slightly wider, honest interval.

---
drill | ci

=== size | Sample size and the bootstrap
Before collecting data, decide how many observations you need. Turn the CI formula around: for a margin of error E,

- for a proportion: n = z² p (1 − p) / E²
- for a mean: n = (z σ / E)²

Use p = 0.5 if you have no idea of the proportion: it gives the largest, safest n.

```python
import math
def n_for_proportion(margin, p=0.5, z=1.96):
    return math.ceil(z * z * p * (1 - p) / margin ** 2)
def n_for_mean(margin, sigma, z=1.96):
    return math.ceil((z * sigma / margin) ** 2)
print("±3 points, p unknown:", n_for_proportion(0.03))
print("±1 point, p unknown:", n_for_proportion(0.01))
print("mean BP within ±2, sigma 18:", n_for_mean(2, 18))
```

This is why so many opinion polls use about 1,000 people: it gives a margin of about ±3 points, and going to ±1 point would need about 9,600.

!def Margin of error | Half the width of a confidence interval: how far the estimate may be from the truth at the chosen confidence. It is set before the study and determines the sample size.

```anim From a margin of error to a sample size
import numpy as np
z, p, E = 1.96, 0.5, 0.03
F("We want a share within ±3 points with 95% confidence, and do not know p, so we use 0.5.", T("z, p, E = 1.96, 0.5, 0.03"), P("inputs", np.array([z, p, E])))
F("Top: z² × p × (1 − p) = 3.8416 × 0.25 = 0.9604.", T("z ** 2 * p * (1 - p)"), P("top", round(z * z * p * (1 - p), 4), hl=True))
F("Bottom: E² = 0.03² = 0.0009.", T("E ** 2"), P("top", round(z * z * p * (1 - p), 4)), O("÷"), P("bottom", round(E * E, 4), hl=True))
F("0.9604 / 0.0009 = 1,067.1. Always round up: 1,068 people.", T("math.ceil(z**2 * p * (1 - p) / E**2)"), P("n", int(np.ceil(z * z * p * (1 - p) / E ** 2)), mark=True))
```

?check | To halve a survey's margin of error, how must the sample size change? | It must double | It must be four times larger | It must be halved | It does not depend on n at all | 1 | n grows with 1 / E². Halving E multiplies n by 4.

---
The formulas assume a simple random sample, and a known shape. When you want an interval for something without a simple formula (a median, a ratio, a 90th percentile), use the **bootstrap**: treat the sample as a stand-in for the population, resample from it **with replacement** many times, compute the statistic each time, and take the middle 95% of the results.

```python
import numpy as np
rng = np.random.default_rng(0)
stays = np.array([2, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8, 9, 12, 15, 21, 30])
boot = [np.median(rng.choice(stays, size=len(stays), replace=True)) for _ in range(10_000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print("median stay:", np.median(stays))
print("95% bootstrap CI for the median:", lo, "to", hi)
```

!def Bootstrap | Estimating the uncertainty of a statistic by resampling the data with replacement many times and looking at how the statistic varies. The 2.5th and 97.5th percentiles of the resampled statistics give a 95% percentile interval.

```anim One bootstrap resample
import numpy as np
x = np.array([2, 3, 4, 5, 9, 21]); r = np.random.default_rng(3).choice(x, 6); g = np.random.default_rng(4); meds = np.array([float(np.median(g.choice(x, 6))) for _ in range(6)])
F("The original sample: six hospital stays. Median 4.5.", T("stays"), P("sample", x), O("→"), P("median", float(np.median(x)), hl=True))
F("Draw six values from it, with replacement: some appear twice, some not at all.", T("rng.choice(stays, size=6, replace=True)"), P("resample", r, hl=np.ones(6, bool)))
F(f"Compute the statistic on the resample: median {float(np.median(r))}. Repeat 10,000 times.", T("np.median(resample)"), P("resample", r), O("→"), P("median", float(np.median(r)), mark=True))
F("The middle 95% of the 10,000 medians is the bootstrap interval.", T("np.percentile(boot, [2.5, 97.5])"), P("six of the medians", meds))
```

?check | Why does the bootstrap resample *with* replacement? | To make the resamples smaller | Without it, every resample would be the original sample | Replacement removes the outliers | It is faster for computers, because fewer values need to be copied each time | 1 | Drawing n values without replacement from n values just reorders the sample. With replacement, each resample differs, mimicking a new sample.

---
The bootstrap is powerful but not magic. It cannot fix a biased sample, and it works poorly with very small samples (under about 15) or for extreme statistics like the maximum. And always fix the random seed when you report a bootstrap result, so it can be reproduced.

```python
import numpy as np
x = np.array([2, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8, 9, 12, 15, 21, 30])
for seed in [0, 0, 1]:
    rng = np.random.default_rng(seed)
    b = [np.mean(rng.choice(x, len(x))) for _ in range(5000)]
    print("seed", seed, "->", np.round(np.percentile(b, [2.5, 97.5]), 2))
```

?check | A bootstrap CI is computed on an online survey that missed older people. Does the bootstrap fix the bias? | Yes, resampling corrects it | No: it only measures random error, not bias | Yes, as long as you use 100,000 resamples instead of 10,000 | Only for the median | 1 | The bootstrap resamples the data you have. If that data is biased, every resample is biased in the same way.

---
drill | size

=== mistakes | Mistakes to watch for
- **Thinking population size matters.** Precision depends on the sample size, not on how big the population is.
- **Believing a big sample fixes bias.** Bias does not shrink with n; fix how the sample is chosen.
- **Forgetting the square root.** Halving the error needs four times the data.
- **Misreading a 95% CI.** It describes the method, not 95% of individuals, and not a 95% chance about a fixed value.
- **Using Wald intervals for rare events.** Use Wilson when n p is small.
- **Using 1.96 for tiny samples.** Use the t multiplier.
- **Planning for the average.** For counts like arrivals, plan for a high percentile of the distribution.
- **Bootstrapping without a seed.** Results should be reproducible.

=== summary | Summary
| Idea | Remember |
|---|---|
| normal | μ, σ; 68% within 1σ, 95% within 1.96σ; `statistics.NormalDist` |
| binomial | successes in n trials; mean n p, std √(n p (1 − p)) |
| Poisson | events at rate λ; mean = variance = λ |
| sampling error vs bias | random error shrinks with n; bias does not |
| stratified sampling | sample every group on purpose |
| CLT | sample means are about normal, centred on μ, with SE σ / √n |
| 95% CI | estimate ± 1.96 SE; t for small means; Wilson for rare proportions |
| sample size | proportion z² p (1 − p) / E²; mean (z σ / E)² |
| bootstrap | resample with replacement; middle 95% of the statistic |

**Interview questions.** *What does a 95% confidence interval mean?* If we repeated the sampling many times, about 95% of the intervals built this way would contain the true value. *Why do polls use about 1,000 people?* It gives a margin of error of about ±3 points; halving that needs four times as many. *Explain the central limit theorem.* Means of large random samples are approximately normally distributed around the population mean with standard error σ / √n, whatever the shape of the data. *When would you use the bootstrap?* For the uncertainty of statistics without a simple formula, such as a median or a ratio.

=== exam | Distributions and sampling exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: planning a blood pressure survey
A health department plans a survey and then reports its results. Write these functions using only the standard library (`math`, `statistics`, `random`).

1. `binom_pmf(k, n, p)`: the binomial probability of exactly k successes, rounded to 4.
2. `ci_mean(xs, z=1.96)`: a tuple `(low, high)`: the mean ± z × sample std / √n, each rounded to 2.
3. `ci_prop(k, n, z=1.96)`: a tuple `(low, high)` for the proportion k / n with the Wald formula, each rounded to 3.
4. `n_needed(margin, p=0.5, z=1.96)`: the sample size for a proportion within ± margin, rounded **up** to a whole number.
5. `boot_median(xs, reps, seed)`: a tuple `(low, high)`, the 2.5th and 97.5th percentiles of `reps` bootstrap medians. Use `random.Random(seed)`, draw each resample with `rnd.choices(xs, k=len(xs))`, take `statistics.median` of each, sort the medians, and take the values at positions `int(0.025 * reps)` and `int(0.975 * reps) - 1`.

project | survey
