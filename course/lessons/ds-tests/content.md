=== why | Is the difference real?
An online pharmacy tests a new checkout page. Half of the visitors see the old page, half the new one. After two weeks: 4.0% of old-page visitors bought something, and 4.4% of new-page visitors. The product manager wants to launch. The finance lead asks: "Couldn't a 0.4-point difference just be luck?"

That question, *could this be chance?*, is what a **hypothesis test** answers. It is the most used tool in experimentation: every large tech company runs thousands of A/B tests a year, and medicine has used the same logic for drug trials for decades.

```python
import math
from statistics import NormalDist
a_n, a_buy = 20_000, 800
b_n, b_buy = 20_000, 880
pa, pb = a_buy / a_n, b_buy / b_n
pool = (a_buy + b_buy) / (a_n + b_n)
se = math.sqrt(pool * (1 - pool) * (1 / a_n + 1 / b_n))
z = (pb - pa) / se
p_value = 2 * (1 - NormalDist().cdf(abs(z)))
print(f"old {pa:.2%}, new {pb:.2%}, z = {z:.2f}, p = {p_value:.3f}")
```

A p-value of 0.046 means: if the two pages were really equally good, a difference at least this large would appear by chance only about 4.6% of the time. By the usual standard of 5%, the result is called **statistically significant**. This lesson explains every step of that calculation, when to trust it and when not to.

!def Hypothesis test | A procedure that asks whether data is consistent with a default assumption (the null hypothesis, usually "no difference"). It computes how surprising the observed result would be if the null were true, as a p-value.

?check | What question does a hypothesis test answer? | Is the new page better for every customer? | Could a difference this large easily arise by chance? | How much money will the new page make? | Which of the two pages customers prefer to look at, judged by how long they stay on it? | 1 | A test measures how surprising the result would be if there were no real difference, that is, whether chance could easily explain it.

=== logic | The logic of a test
Every test follows the same five steps:

| Step | In the checkout example |
|---|---|
| 1. State the null hypothesis H₀ | the pages convert equally well |
| 2. State the alternative H₁ | the conversion rates differ |
| 3. Choose a test statistic | the difference in conversion rates (or its z-score) |
| 4. Find how the statistic behaves if H₀ is true | it is centred on 0 with a known spread |
| 5. Compute the p-value and decide | p = 0.046 < 0.05: reject H₀ |

!def Null hypothesis (H₀) | The default claim a test tries to find evidence against, usually "no effect" or "no difference". A test never proves H₀ true; it either finds enough evidence against it, or not enough.

The logic is like a court case. The defendant (H₀) is presumed innocent. The evidence (data) either makes innocence very hard to believe, so we reject H₀, or it does not, and we **fail to reject** H₀. Failing to convict is not proof of innocence.

?check | A test gives p = 0.30. What may you conclude? | The null hypothesis is true | There is not enough evidence against the null | The new page is 30% better | The test must have been done wrongly, since a good change should give a small p | 1 | A large p-value means the data is consistent with no difference. It does not prove there is no difference; the test may simply lack data.

---
The **p-value** is the probability, *assuming H₀ is true*, of a result at least as extreme as the one observed. Small p-values mean the data would be surprising if H₀ were true.

What it is **not**, and these mistakes appear even in published research:

| Wrong reading | Why it is wrong |
|---|---|
| "p = 0.03 means a 3% chance H₀ is true" | p assumes H₀ is true; it is not the probability of H₀ |
| "p = 0.03 means a 97% chance the effect is real" | same mistake, reversed |
| "a small p means a big effect" | tiny effects give tiny p-values in huge samples |
| "p > 0.05 means no effect" | the test may simply have too little data |

!def p-value | The probability of getting a result at least as extreme as the observed one, if the null hypothesis were true. It measures surprise under H₀, not the probability that H₀ is true and not the size of the effect.

```python
from statistics import NormalDist
for z in [0.5, 1.0, 1.96, 2.58, 3.3]:
    p = 2 * (1 - NormalDist().cdf(z))
    print(f"z = {z:4}: two-sided p = {p:.4f}")
```

?check | A huge A/B test finds p = 0.0001 for a 0.01-point change in conversion. What is true? | The effect must be large and important | The effect is very unlikely to be zero, but it is tiny | There is a 99.99% chance the new page is better | The test should be repeated, because a p-value this small is too good to be believed | 1 | With enough data even tiny effects are detectable. The p-value says the effect is probably not zero; the effect size says whether it matters.

---
Before the test, choose the **significance level** α (alpha), the p-value below which you will reject H₀. The usual choice is 0.05. Two kinds of mistake are possible:

| | H₀ really true | H₀ really false |
|---|---|---|
| reject H₀ | **Type I error** (false positive), probability α | correct: a real effect found |
| fail to reject | correct | **Type II error** (false negative), probability β |

The probability of finding a real effect, 1 − β, is the **power** of the test. You will set it when planning a sample size, at the end of this lesson.

```anim Two ways a test can be wrong
import pandas as pd
t = pd.DataFrame({"H0 true": ["Type I error (α)", "correct"], "H0 false": ["correct (power)", "Type II error (β)"]}, index=["reject H0", "keep H0"])
F("Reality has two states, and the test has two outcomes.", T("2 × 2 table"), P("outcomes", t))
F("Rejecting a true null is a false alarm: a Type I error. Its rate is α, often 5%.", T("false positive"), P("outcomes", t, hl=[(0, 0)]))
F("Keeping a false null misses a real effect: a Type II error, with rate β.", T("false negative"), P("outcomes", t, hl=[(1, 1)]))
F("The two correct cells. Power, 1 − β, is the chance of finding an effect that is really there.", T("power = 1 - beta"), P("outcomes", t, mark=[(0, 1), (1, 0)]))
```

?check | A drug that does nothing passes a trial by chance. Which error is this? | Type II error | Type I error | A power failure | No error: the trial passed | 1 | Rejecting a true null hypothesis (no effect) is a false positive, a Type I error.

---
Finally, choose **one-sided or two-sided** before seeing the data. A two-sided test asks "is there a difference in either direction?"; a one-sided test only looks for an effect in one chosen direction. Two-sided is the safe default: a new page could make things worse, and you want to know.

```python
from statistics import NormalDist
z = 1.80
print("two-sided p:", round(2 * (1 - NormalDist().cdf(z)), 3))
print("one-sided p:", round(1 - NormalDist().cdf(z), 3))
```

Switching to one-sided after seeing that the two-sided p is 0.07 is cheating: it halves the p-value without any new evidence.

?check | The two-sided p is 0.07, so the analyst switches to a one-sided test to get 0.035. What is wrong? | Nothing: one-sided tests are always allowed | The test choice was made after seeing the data | One-sided tests can never be used in A/B tests | The new p-value is computed incorrectly | 1 | Choosing the test after seeing the result inflates false positives. Decide one- or two-sided before collecting data.

---
drill | logic

=== perm | Permutation tests: the idea made visible
The cleanest way to understand a test is to **simulate the null hypothesis**. If the new page really made no difference, the labels "old" and "new" are arbitrary: shuffling them should give differences as large as the real one quite often. A **permutation test** shuffles the labels thousands of times and counts how often.

```python
import numpy as np
rng = np.random.default_rng(0)
old = np.array([31, 28, 35, 30, 29, 33, 27, 32])
new = np.array([36, 33, 38, 31, 35, 37, 34, 30])
observed = new.mean() - old.mean()
pooled = np.concatenate([old, new])
count = 0
for _ in range(10_000):
    rng.shuffle(pooled)
    diff = pooled[8:].mean() - pooled[:8].mean()
    count += abs(diff) >= abs(observed)
print("observed difference:", observed)
print("p-value:", count / 10_000)
```

These are minutes spent on a page by 16 users. Shuffled labels rarely produce a difference of 3.6 minutes or more, so the p-value is small.

!def Permutation test | A test that simulates the null hypothesis by repeatedly shuffling the group labels and recomputing the statistic. The p-value is the share of shuffles that give a result at least as extreme as the observed one. It needs no assumption about the shape of the data.

```anim A permutation test step by step
import numpy as np
old = np.array([31, 28, 35, 30]); new = np.array([36, 33, 38, 31]); obs = new.mean() - old.mean()
r = np.random.default_rng(2); pooled = np.concatenate([old, new]); s1 = r.permutation(pooled); s2 = r.permutation(pooled)
F(f"Four users per page. New minus old: {new.mean()} − {old.mean()} = {obs}.", T("observed = new.mean() - old.mean()"), P("old", old), P("new", new, hl=np.ones(4, bool)), O("→"), P("diff", obs, hl=True))
F("If the page made no difference, the labels mean nothing. Put all eight values together.", T("pooled = np.concatenate([old, new])"), P("pooled", pooled))
F(f"Shuffle and split into two fake groups: difference {s1[4:].mean() - s1[:4].mean()}.", T("rng.shuffle(pooled)"), P("fake old", s1[:4]), P("fake new", s1[4:]), O("→"), P("diff", s1[4:].mean() - s1[:4].mean()))
F(f"Again: {s2[4:].mean() - s2[:4].mean()}. Repeat 10,000 times and count how often the fake difference is at least {obs} in size.", T("count += abs(diff) >= abs(observed)"), P("fake old", s2[:4]), P("fake new", s2[4:]), O("→"), P("diff", s2[4:].mean() - s2[:4].mean()))
from itertools import combinations
splits = [np.array(c) for c in combinations(range(8), 4)]; ps = sum(abs(np.delete(pooled, c).mean() - pooled[c].mean()) >= abs(obs) for c in splits) / len(splits)
F(f"With only 8 values we can try all {len(splits)} splits: {ps:.3f} of them are at least as extreme. That share is the p-value.", T("p = count / number of shuffles"), P("p-value", round(float(ps), 3), mark=True))
```

?check | In a permutation test, why are the group labels shuffled? | To make the groups the same size | To simulate a world where the groups do not differ | To remove outliers from the data | To make the test run faster, because sorted data takes longer to compare | 1 | Under the null hypothesis the labels carry no information, so shuffling them shows the differences chance alone produces.

---
The same idea works for any statistic: a difference in medians, in conversion rates, in the 90th percentile. That flexibility is the permutation test's strength.

```python
import numpy as np
rng = np.random.default_rng(1)
a = np.array([1] * 40 + [0] * 960)
b = np.array([1] * 58 + [0] * 942)
obs = b.mean() - a.mean()
pooled = np.concatenate([a, b])
diffs = []
for _ in range(5000):
    rng.shuffle(pooled)
    diffs.append(pooled[1000:].mean() - pooled[:1000].mean())
diffs = np.array(diffs)
print(f"observed: {obs:.3f}, p = {(np.abs(diffs) >= abs(obs)).mean():.3f}")
```

Here 1 means a purchase. The permutation p-value will be close to what the z-test in the next topic gives for the same numbers.

?check | Which statistic can a permutation test use? | Only the difference in means | Any statistic, such as a median or a rate | Only statistics computed from data that follows a normal distribution | Only the t-statistic | 1 | The procedure only needs to recompute a number after each shuffle, so any statistic works.

---
drill | perm

=== proportions | A/B tests on conversion rates
Most A/B tests compare two **proportions**: the share who bought, clicked, signed up or came back. The standard tool is the **two-proportion z-test**:

1. pooled rate p̂ = (successes A + successes B) / (n A + n B)
2. standard error SE = √( p̂ (1 − p̂) (1/n_A + 1/n_B) )
3. z = (p_B − p_A) / SE
4. two-sided p-value = 2 × (1 − Φ(|z|)), where Φ is the normal CDF

The rates are pooled because under H₀ both groups share the same true rate.

!def Two-proportion z-test | A test of whether two groups have the same success rate. It divides the difference in rates by its standard error under the null hypothesis and compares the result with the normal distribution.

```anim The two-proportion z-test
import numpy as np, math
from statistics import NormalDist
na, xa, nb, xb = 20000, 800, 20000, 880
pa, pb = xa / na, xb / nb; pool = (xa + xb) / (na + nb); se = math.sqrt(pool * (1 - pool) * (1 / na + 1 / nb)); z = (pb - pa) / se
F("Old page: 800 of 20,000 bought (4.0%). New page: 880 of 20,000 (4.4%).", T("pa, pb = 0.040, 0.044"), P("rates", np.array([pa, pb])))
F("Pool the rates, assuming no difference: 1,680 / 40,000 = 0.042.", T("pool = (800 + 880) / 40000"), P("pool", pool, hl=True))
F(f"Standard error of the difference: √(0.042 × 0.958 × (1/20000 + 1/20000)) = {se:.5f}.", T("se = sqrt(pool * (1 - pool) * (1/na + 1/nb))"), P("SE", round(se, 5), hl=True))
F(f"z = (0.044 − 0.040) / {se:.5f} = {z:.2f}: the difference is about 2 standard errors.", T("z = (pb - pa) / se"), P("z", round(z, 2), mark=True))
F(f"Two-sided p = 2 × (1 − Φ({z:.2f})) = {2 * (1 - NormalDist().cdf(z)):.3f}. Below 0.05: significant.", T("2 * (1 - NormalDist().cdf(abs(z)))"), P("p", round(2 * (1 - NormalDist().cdf(z)), 3), mark=True))
```

?check | Why are the two conversion rates pooled to compute the standard error? | Pooling makes the test more likely to be significant | Under the null hypothesis both groups share one true rate | The groups must be exactly the same size | Pooling removes the need for a p-value, because the two rates become one number | 1 | The test asks what the difference would look like if H₀ were true, and under H₀ both groups have the same rate, best estimated by pooling.

---
Always report the **effect with a confidence interval**, not only the p-value. The interval for the difference uses the unpooled standard error √(p_A(1 − p_A)/n_A + p_B(1 − p_B)/n_B):

```python
import math
na, xa, nb, xb = 20_000, 800, 20_000, 880
pa, pb = xa / na, xb / nb
se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
d = pb - pa
print(f"difference: {d * 100:+.2f} points")
print(f"95% CI: {(d - 1.96 * se) * 100:+.2f} to {(d + 1.96 * se) * 100:+.2f} points")
print(f"relative lift: {d / pa:+.1%}")
```

The new page lifts conversion by 0.4 points (10% relative), but the interval runs from about 0.01 to 0.79 points. The effect is probably real, but it could be tiny or large. That is what the finance lead needs to hear.

?check | A test reports a lift of +0.4 points with a 95% CI of +0.01 to +0.80. How should it be summarised? | The new page adds exactly 0.4 points | Probably positive, but anywhere from tiny to about 0.8 points | Not significant, since the interval includes small values | The lift is exactly 10% for every single customer who sees the new page | 1 | The interval excludes 0, so the effect is probably positive, but it is very uncertain in size. Say both.

---
`statsmodels` has this test ready-made (`proportions_ztest`), and many companies' experiment platforms compute it for you. But knowing the four lines behind it lets you check any dashboard. A quick way to cross-check: a 2 × 2 **chi-square test** of independence gives the same p-value as the two-sided z-test (its statistic is z²).

```python
from scipy.stats import chi2_contingency
table = [[800, 20_000 - 800], [880, 20_000 - 880]]
chi2, p, dof, expected = chi2_contingency(table, correction=False)
print("chi-square:", round(chi2, 3), " p:", round(p, 4))
```

!def Chi-square test of independence | A test of whether two categorical variables are related, comparing observed counts in a table with the counts expected if they were independent. For a 2 × 2 table without correction it matches the two-proportion z-test.

?check | A 2 × 2 chi-square test (no correction) gives p = 0.046 for an A/B test. What would the two-sided two-proportion z-test give? | A very different p-value | The same p, 0.046 | Exactly half of it | It cannot be computed from the same data | 1 | For a 2 × 2 table the chi-square statistic equals z², so both tests give the same two-sided p-value.

---
drill | proportions

=== means | Comparing means: t-tests
When the metric is a number per user (minutes, revenue, HbA1c), compare **means** with a **t-test**. The usual choice is **Welch's t-test**, which does not assume the two groups have equal variances:

t = (mean_B − mean_A) / √(s_A²/n_A + s_B²/n_B)

```python
from scipy import stats
import numpy as np
old = np.array([31, 28, 35, 30, 29, 33, 27, 32])
new = np.array([36, 33, 38, 31, 35, 37, 34, 30])
res = stats.ttest_ind(new, old, equal_var=False)
se = np.sqrt(old.var(ddof=1) / len(old) + new.var(ddof=1) / len(new))
print("t by hand:", round((new.mean() - old.mean()) / se, 3))
print("scipy: t =", round(res.statistic, 3), " p =", round(res.pvalue, 4))
```

!def Welch's t-test | A test of whether two groups have the same mean, without assuming equal variances. Its statistic is the difference in means divided by its standard error, compared with a t distribution. It is the safe default for comparing two independent groups.

```anim Welch's t statistic
import numpy as np
old = np.array([31, 28, 35, 30, 29, 33, 27, 32]); new = np.array([36, 33, 38, 31, 35, 37, 34, 30])
va, vb = old.var(ddof=1), new.var(ddof=1); se = np.sqrt(va / 8 + vb / 8); t = (new.mean() - old.mean()) / se
F("Minutes on the page for 8 users per version.", T("old, new"), P("old", old), P("new", new))
F(f"Difference in means: {new.mean()} − {old.mean()} = {new.mean() - old.mean()}.", T("new.mean() - old.mean()"), P("diff", new.mean() - old.mean(), hl=True))
F(f"Each group's variance over its size: {va:.2f}/8 and {vb:.2f}/8. Add and take the root: SE = {se:.3f}.", T("sqrt(s_a**2/n_a + s_b**2/n_b)"), P("SE", round(se, 3), hl=True))
F(f"t = {new.mean() - old.mean()} / {se:.3f} = {t:.2f}: the difference is about {t:.1f} standard errors from zero.", T("t = diff / se"), P("t", round(t, 2), mark=True))
```

?check | Why is Welch's t-test usually preferred to the classic t-test with equal variances? | It always gives smaller p-values | It does not assume both groups vary equally | It only needs one group of data | It works without any data from the second group, using only the first group's mean | 1 | The classic test assumes equal variances, which is often false. Welch's version stays valid when the spreads differ, and loses little when they do not.

---
When the same people are measured twice (before and after a programme, left and right eye), the two samples are **paired**. Test the **differences** with a paired t-test: it removes the variation between people and is much more powerful.

```python
from scipy import stats
import numpy as np
before = np.array([8.4, 7.9, 9.1, 8.8, 7.6, 8.2, 9.4, 8.0])
after = np.array([8.0, 7.7, 8.6, 8.5, 7.5, 7.8, 8.9, 7.9])
print("paired:  ", round(stats.ttest_rel(after, before).pvalue, 5))
print("unpaired:", round(stats.ttest_ind(after, before, equal_var=False).pvalue, 3), "<- wrong for this design")
print("mean change:", round((after - before).mean(), 3))
```

Every patient's HbA1c fell a little, but patients differ a lot from one another. The unpaired test drowns the small change in that variation; the paired test sees it clearly.

?check | The same 30 patients' blood pressure is measured before and after a diet. Which test fits? | Welch's two-sample t-test, treating before and after as two separate groups | A paired t-test on the differences | A chi-square test | A two-proportion z-test | 1 | The measurements come in pairs from the same people, so test the within-person differences with a paired t-test.

---
Revenue per user is usually **very skewed**: most users spend nothing, a few spend a lot. With large samples the t-test still works (the central limit theorem), but one huge spender can swing the result. Practical options: cap extreme values at a high percentile before testing (*winsorising*), test the median with a permutation test, or use a rank test such as Mann-Whitney.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(4)
a = np.where(rng.random(2000) < 0.05, rng.exponential(40, 2000), 0)
b = np.where(rng.random(2000) < 0.05, rng.exponential(44, 2000), 0)
b[0] = 5000
print("t-test p:", round(stats.ttest_ind(b, a, equal_var=False).pvalue, 3), " means:", round(a.mean(), 2), round(b.mean(), 2))
cap = np.percentile(np.concatenate([a, b]), 99.5)
print("capped at", round(cap, 1), "-> p:", round(stats.ttest_ind(np.minimum(b, cap), np.minimum(a, cap), equal_var=False).pvalue, 3))
```

One customer who spent 5,000 makes group B's mean look much higher. Capping keeps the information that they spent a lot, without letting one person decide the experiment.

?check | One customer spent 100 times the average during an A/B test. What is a reasonable approach? | Delete the customer and do not mention it | Cap extreme values at a high percentile, and say so | Report the mean with that customer as the result | Restart the whole test from the beginning, again and again, until no big spenders appear | 1 | Capping (winsorising) at a pre-agreed percentile limits one person's influence while keeping the record. Always state the rule.

---
drill | means

=== power | Power, sample size and honest testing
A test with too little data will usually miss a real effect: it has low **power**. Before an experiment, decide the smallest effect worth detecting (the **minimum detectable effect**, MDE), the α and the power (often 80%), and compute the sample size. For two proportions, a standard approximation per group is:

n = (z_{1−α/2} + z_{power})² × (p₁(1 − p₁) + p₂(1 − p₂)) / (p₂ − p₁)²

```python
import math
from statistics import NormalDist
def n_per_group(p1, p2, alpha=0.05, power=0.8):
    za = NormalDist().inv_cdf(1 - alpha / 2)
    zb = NormalDist().inv_cdf(power)
    return math.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)
print("4.0% -> 4.4%:", n_per_group(0.040, 0.044))
print("4.0% -> 4.8%:", n_per_group(0.040, 0.048))
print("4.0% -> 4.2%:", n_per_group(0.040, 0.042))
```

!def Statistical power | The probability that a test detects an effect of a given size when the effect is really there (1 − β). It grows with the sample size and the effect size, and is usually planned to be at least 80%.

Detecting a lift from 4.0% to 4.4% needs about 39,500 users per group. Halving the effect to 4.2% needs about four times as many. Small effects are expensive.

?check | Halving the minimum detectable effect changes the sample size how? | It halves it | It roughly quadruples it | It doubles it | It does not change it, because the sample size depends only on α | 1 | n depends on 1 / (effect)². Half the effect needs about four times the sample.

---
```figure Power rises with sample size: a 4.0% to 4.4% lift
from statistics import NormalDist
N = NormalDist(); n = np.linspace(2000, 100000, 200); p1, p2 = 0.04, 0.044
se = np.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n); zcrit = N.inv_cdf(0.975)
power = [1 - N.cdf(zcrit - (p2 - p1) / s) for s in se]
fig, ax = plt.subplots(figsize=(6.4, 2.7))
ax.plot(n / 1000, power, color="#2F5BD3", lw=2); ax.axhline(0.8, color="#B42318", ls="--", lw=1); ax.text(70, 0.75, "80% power", color="#B42318", fontsize=8)
ax.set_xlabel("users per group (thousands)"); ax.set_ylabel("power"); ax.yaxis.set_major_formatter(lambda x, p: f"{x:.0%}")
ax.set_title("With 10,000 users per group the test misses this lift most of the time", fontsize=10)
```

An under-powered test is worse than useless: it usually says "no significant difference", and teams wrongly conclude that the idea did not work.

?check | A test with 30% power finds no significant difference. What is the right conclusion? | The new version does not work | The test was too small to tell | The new version is worse | The p-value must be wrong, because a real effect should always be significant | 1 | With 30% power, a real effect of the planned size would be missed 70% of the time. "Not significant" here means "we cannot tell".

---
**Peeking** is the most common way experiments go wrong. If you check the p-value every day and stop as soon as it drops below 0.05, the real false positive rate is far higher than 5%, because you give chance many tries.

```python
import numpy as np
from statistics import NormalDist
rng = np.random.default_rng(7)
N = NormalDist()
false_wins = 0
for trial in range(1000):
    a = rng.random(20 * 500) < 0.04
    b = rng.random(20 * 500) < 0.04
    for day in range(1, 21):
        n = day * 500; pa, pb = a[:n].mean(), b[:n].mean(); pool = (pa + pb) / 2
        se = (pool * (1 - pool) * 2 / n) ** 0.5
        if se > 0 and 2 * (1 - N.cdf(abs(pb - pa) / se)) < 0.05:
            false_wins += 1; break
print("share of no-effect tests declared 'significant' by daily peeking:", false_wins / 1000)
```

Both pages are identical here, yet daily peeking "finds" a winner in about a quarter of tests. The fix: decide the sample size in advance and look once, or use a method designed for continuous monitoring (sequential tests, lesson 20).

!def Peeking | Checking an experiment's results repeatedly and stopping as soon as they look significant. It inflates the false positive rate well above α, because chance gets many opportunities to cross the line.

?check | A team checks its A/B test every day and stops when p < 0.05. What happens to the false positive rate? | It stays at exactly 5% | It rises well above 5% | It falls below 5% | It becomes zero | 1 | Each look is another chance for noise to cross the threshold. Over 20 looks, false winners become several times more common.

---
**Multiple testing** has the same effect. Test 20 metrics, or 20 customer segments, and on average one will be "significant" at 5% by pure chance. Correct for it: the simple **Bonferroni** correction divides α by the number of tests; the **Benjamini-Hochberg** method controls the share of false discoveries and is less strict.

```python
p_values = {"conversion": 0.041, "revenue": 0.20, "time on page": 0.003, "returns": 0.62, "support tickets": 0.018}
m = len(p_values)
print("Bonferroni threshold:", 0.05 / m)
for k, p in sorted(p_values.items(), key=lambda kv: kv[1]):
    print(f"{k:16} p = {p:<6} {'significant' if p < 0.05 / m else 'not significant after correction'}")
```

!def Multiple testing problem | When many hypotheses are tested, some will look significant by chance. Corrections such as Bonferroni (use α / m) or Benjamini-Hochberg keep the overall rate of false findings under control.

?check | An analyst tests 20 segments and reports the one with p = 0.04. What is the problem? | p = 0.04 is not significant at 5% | With 20 tests, about one false positive is expected by chance | Segments cannot be tested separately | 20 segments is too few to analyse, so the analyst should split the users into more segments | 1 | At α = 0.05, 20 tests give about one false positive on average. Correct for multiple testing, or treat the result as a hypothesis to test again.

---
drill | power

=== mistakes | Mistakes to watch for
- **Reading p as the probability that H₀ is true.** It assumes H₀ is true.
- **Treating "not significant" as "no effect".** Check the power and the confidence interval.
- **Reporting p without the effect size and its interval.** Say how big, and how uncertain.
- **Choosing one-sided after seeing the data.** Decide before.
- **Using an unpaired test on paired data.** Test the within-person differences.
- **Letting one extreme value decide a test.** Agree a capping rule in advance.
- **Running under-powered tests.** Compute the sample size from the smallest effect worth finding.
- **Peeking and stopping early.** Fix the sample size, or use sequential methods.
- **Testing many things and reporting the winner.** Correct for multiple testing.

=== summary | Summary
| Idea | Remember |
|---|---|
| H₀ and H₁ | test against "no difference"; fail to reject is not proof of H₀ |
| p-value | P(result this extreme \| H₀ true); not P(H₀) and not the effect size |
| α, Type I, Type II, power | false positive rate; false negative rate; 1 − β |
| permutation test | shuffle labels to simulate H₀; works for any statistic |
| two-proportion z-test | pooled SE; z = difference / SE; same p as 2 × 2 chi-square |
| Welch's t-test | means without equal variances; paired t-test for before and after |
| effect and CI | report the difference with its 95% interval |
| sample size | from α, power and the minimum detectable effect; halve the effect, ×4 the users |
| peeking, multiple tests | both inflate false positives; plan and correct |

**Interview questions.** *Explain a p-value to a product manager.* If the change truly did nothing, a difference this large would appear by chance this often; small values mean chance is a poor explanation. *How do you choose the sample size of an A/B test?* From the baseline rate, the smallest effect worth detecting, α (usually 0.05) and the power (usually 80%). *What is wrong with stopping a test as soon as it is significant?* Repeated looks give chance many opportunities, inflating false positives. *Your test shows no significant difference. What do you report?* The effect estimate with its confidence interval and the test's power, not "it has no effect".

=== exam | Hypothesis testing exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: an A/B test report for the checkout page
Write the functions behind an honest A/B test report, using `math` and `statistics.NormalDist` only.

1. `z_test(xa, na, xb, nb)`: a tuple `(z, p)` for the two-proportion z-test with the pooled standard error and a two-sided p-value, z rounded to 3 and p rounded to 4.
2. `diff_ci(xa, na, xb, nb)`: a tuple `(low, high)`, the 95% interval for p_B − p_A with the **unpooled** standard error and 1.96, in percentage points rounded to 2.
3. `n_per_group(p1, p2, alpha=0.05, power=0.8)`: the sample size per group from the formula in the lesson, rounded up.
4. `bonferroni(p_values, alpha=0.05)`: the sorted list of names (keys) whose p-value is below `alpha / number of tests`.
5. `verdict(xa, na, xb, nb, alpha=0.05)`: `"launch"` if the test is significant and B is higher, `"stop"` if significant and B is lower, otherwise `"no clear difference"`.

project | abtest
