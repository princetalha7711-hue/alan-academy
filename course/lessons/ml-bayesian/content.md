=== why | The best ward has 29 patients
A hospital group has 40 wards. For each ward it counts how many patients came back within 30 days. The director wants to learn from the five best wards and to help the five worst. The data is invented, so we also know the **real** rate of every ward.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(4)
n = np.r_[rng.integers(8, 30, 20), rng.integers(150, 500, 20)]     # 20 small, 20 large wards
true = rng.beta(12, 88, 40)                      # 40 random real rates around 12%, which nobody sees
back = rng.binomial(n, true)                     # patients who came back within 30 days
wards = pd.DataFrame({"patients": n, "back": back, "share": (back / n).round(3), "real": true.round(3)})
order = wards.sort_values("share", kind="stable")
print("the 5 best wards")
print(order.head(5).to_string(index=False))
print("the 5 worst wards")
print(order.tail(5).to_string(index=False))
```

The best ward has no returns. But its real rate is 0.105: it has only 29 patients and some luck. Eight of the ten wards on the lists have fewer than 30 patients.

```figure Small wards stand at both ends of the ranking
rng = np.random.default_rng(4); n = np.r_[rng.integers(8, 30, 20), rng.integers(150, 500, 20)]; t = rng.beta(12, 88, 40); s = rng.binomial(n, t); q = s / n; o = np.argsort(q, kind="stable"); ten = np.r_[o[:5], o[-5:]]; rest = np.setdiff1d(np.arange(40), ten)
fig, ax = plt.subplots(figsize=(6.2, 3.5)); ax.axhline(s.sum() / n.sum(), color="#8A92A6", lw=1.2); ax.scatter(n[rest], q[rest], s=34, color="#B9BDC7"); ax.scatter(n[ten], q[ten], s=48, color="#B42318", zorder=4)
ax.set_xlabel("patients in the ward", fontsize=11); ax.set_ylabel("share who came back", fontsize=11); ax.text(55, s.sum() / n.sum() + .004, "all wards: 0.13", fontsize=9.5, color="#5b6272"); ax.text(45, .003, "red: the five best and the five worst", color="#B42318", fontsize=10); ax.set_ylim(-.012, .24)
```

A share from 20 patients is weak evidence, and a share from 400 is strong. The ranking treats them as equal. **Bayesian machine learning** answers with a whole curve that says how credible each value is. You will build such curves by hand, for a share, a line and a flexible function, and use them to decide.

?check | Why do small wards fill both ends of the ranking? | Small wards usually give worse care than large ones | Large wards hide a part of their returns | The ranking was sorted in the wrong direction | With few patients, luck can move the share far up or down | 3 | One patient more changes the share by 5 points in a ward with 20 patients, but by only a quarter of a point in a ward with 400.

=== belief | From a first belief to a posterior
A shop starts to sell shoes online. What share p of the orders will come back? In lesson 8, the unknown in Bayes' rule was a **class**, such as spam. Here it is a **number**, p. The rule stays the same: prior × likelihood, then divide by the sum.

Write down some possible values of p, a **grid**. Two of the first three orders come back.

```anim Five possible values, three orders
p = np.array([.1, .3, .5, .7, .9]); c = [str(v) for v in p]; pr = np.full(5, .2); L = p ** 2 * (1 - p); S = pr * L; po = S / S.sum(); D = lambda v, r: pd.DataFrame([v], columns=c, index=[r])
F("Five possible shares p. Before the data, all are equally credible.", T("prior"), P("p", D(pr, "prior")))
F("Two orders come back, one stays. How likely is that for each p?", T("p * p * (1 - p)"), P("p", D(L.round(3), "likelihood"), hl=np.ones((1, 5), bool)))
F("If p were 0.1, this result would be rare: 0.1 × 0.1 × 0.9 = 0.009.", T("0.1 * 0.1 * 0.9"), P("p", D(L.round(3), "likelihood"), hl=[(0, 0)]))
F("Multiply prior and likelihood, value by value. The scores do not add up to 1.", T("prior * likelihood"), P("p", D(S.round(4), "score")), O("→"), P("sum", round(S.sum(), 3), hl=True))
F("Divide by the sum. This is the posterior: 0.7 is now the most credible value.", T("score / score.sum()"), P("p", D(po.round(2), "posterior"), mark=[(0, 3)]))
```

!def Prior distribution | The probabilities of the possible values of an unknown quantity before the new data is seen.

!def Likelihood | The probability of the observed data, seen as a function of the unknown quantity. It does not have to add up to 1.

!def Posterior distribution | The probabilities of the possible values of an unknown quantity after the data is seen. It is proportional to prior × likelihood.

?check | In the explainer, why does p = 0.1 lose so much credibility? | Two returns in three orders are very unlikely if p is 0.1 | Its prior was smaller than the prior of the other four values | Small values are always wrong | The three orders prove that p is 0.67 | 0 | The likelihood of 0.1 is 0.009, against 0.147 for 0.7.

---
Now 100 values, and the data arrives in two parts.

```python
import numpy as np
p = np.linspace(0.005, 0.995, 100)               # 100 possible values of the unknown share
def update(belief, s, n):                        # s times yes in n cases
    score = belief * p ** s * (1 - p) ** (n - s)
    return score / score.sum()
start = np.full(100, 1 / 100)                    # before the data: all values equally credible
week1 = update(start, 2, 3)
week2 = update(week1, 3, 7)                      # yesterday's posterior is today's prior
once = update(start, 5, 10)                      # all ten cases in one step
print("mean after week 1:", round((p * week1).sum(), 3))
print("mean after week 2:", round((p * week2).sum(), 3))
print("same as one step: ", np.allclose(week2, once))
print("chance that the share is above 0.3:", round(week2[p > 0.3].sum(), 2))
```

After week 1, the posterior mean is 0.6. In week 2, three of seven orders come back, and it falls to 0.5. All ten orders in one step give exactly the same posterior. So **yesterday's posterior is today's prior**.

The chance that p is above 0.3 is the sum of the curve to the right of 0.3: here 0.92.

!warn Use each row once | If you update twice with the same ten orders, the curve becomes too narrow. The model believes that it has seen 20 orders.

?check | On Friday, a colleague starts from Thursday's posterior and updates it with the data of the whole week. What is wrong? | The order of the days has changed | Nothing: the result does not depend on the order of the data | Four days are counted twice, so the posterior is too sure | She must start again from equal probabilities each day | 2 | From Thursday's posterior she may add only the data of Friday.

---
For shares there is a shortcut without a grid: a **beta distribution** as the prior, Beta(a, b). Think of it as **earlier cases**: a times yes and b times no.

!formula Beta prior, yes/no data | `prior Beta(a, b)` and `s yes in n cases` give `posterior Beta(a + s, b + n − s)`. Here a and b are the imagined yes and no cases of the prior, n is the number of new cases and s the yes cases among them. The mean of Beta(a, b) is `a ÷ (a + b)`.

Why is it only an addition? The beta curve has the form pᵃ⁻¹ × (1 − p)ᵇ⁻¹, and the likelihood has the form pˢ × (1 − p)ⁿ⁻ˢ. When you multiply powers of the same number, you **add the exponents**.

!def Conjugate prior | A prior that, with a given kind of data, leads to a posterior of the same family. The beta distribution is conjugate for yes/no data.

A friend of the shop owner says: "About 20% come back, but I have seen only about ten orders." That is Beta(2, 8). Now the shop counts 6 returns in 15 orders.

```python
import numpy as np
from scipy.stats import beta
a, b = 2, 8                                      # prior: like 10 earlier orders, 2 sent back
s, n = 6, 15                                     # new data: 6 of 15 orders sent back
exact = beta(a + s, b + n - s)                   # only two additions
p = np.linspace(0.0005, 0.9995, 1000)
grid = beta(a, b).pdf(p) * p ** s * (1 - p) ** (n - s)
grid = grid / grid.sum()
print("prior mean", a / (a + b), "| share in the data", s / n)
print("posterior: Beta(8, 17), mean", round(exact.mean(), 3), ", sd", round(exact.std(), 3))
print("grid:                   mean", round((p * grid).sum(), 3),
      ", sd", round(np.sqrt((p ** 2 * grid).sum() - (p * grid).sum() ** 2), 3))
```

Formula and grid agree. The mean, 0.32, lies between the friend's 0.2 and the 0.4 of the data.

?check | The prior is Beta(3, 7). Then 2 of 20 machines fail. What is the posterior for the failure rate? | Beta(5, 27) | Beta(2, 18) | Beta(5, 25) | Beta(23, 9) | 2 | Add the 2 failures to a and the 18 good machines to b.

---
The posterior mean is a **weighted average**.

!formula Posterior mean of a share | `posterior mean = (t × prior mean + n × share) ÷ (t + n)`. Here t = a + b is the strength of the prior in cases, n is the number of new cases, and share = s ÷ n. Each side counts by its number of cases.

In the example: (10 × 0.2 + 15 × 0.4) ÷ 25 = 0.32. The prior has 10 ÷ 25 = 40% of the weight. With 1,000 orders it would have 1%.

```figure With little data the start matters, with much data it does not
from scipy.stats import beta
q = np.linspace(0, 1, 500); fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2)); PR = [((1, 1), "#8A92A6", "Beta(1, 1)"), ((2, 8), "#2F5BD3", "Beta(2, 8)"), ((16, 4), "#B42318", "Beta(16, 4)")]
for a, (s, n), t in zip(ax, [(4, 10), (160, 400)], ["4 of 10 orders came back", "160 of 400 came back"]):
    for (u, v), c, l in PR: a.plot(q, beta(u + s, v + n - s).pdf(q), color=c, lw=2.2, label=l)
    a.set_title(t, fontsize=10.5); a.set_yticks([]); a.set_xlabel("share p", fontsize=10.5); a.set_xlim(0, 1)
ax[0].set_ylim(0, 5.4); ax[1].legend(title="prior", fontsize=9, title_fontsize=9, frameon=False, loc="upper right", handlelength=1.1); ax[0].set_ylabel("how credible", fontsize=10.5)
```

Three people start with different priors. After 10 orders they still disagree. After 400, their curves are almost the same.

One exception: if a prior gives a value the probability 0, it stays 0, whatever the data says.

!key Prior × likelihood | A posterior is the prior times the likelihood, divided by the sum. For shares, add the yes cases to a and the no cases to b. The prior counts like a + b cases and fades as data arrives.

---
drill | belief

=== estimate | Estimates, priors and small groups
A report needs a few numbers from the curve, usually the mean and a range.

!def Credible interval | An interval that contains the unknown quantity with a stated posterior probability, for example 95%, given the model, the prior and the data. The usual form leaves out 2.5% on each side.

A new ward had no falls among its first 12 patients. Compare the usual 95% interval, share ± 1.96 standard errors, with the credible interval from the flat prior Beta(1, 1).

```python
import numpy as np
from scipy.stats import beta
for s, n in [(0, 12), (3, 20), (30, 200)]:
    share = s / n
    half = 1.96 * np.sqrt(share * (1 - share) / n)
    low, high = beta(1 + s, 1 + n - s).ppf([0.025, 0.975])
    print(f"{s:2} of {n:3}: usual interval {share - half:6.3f} to {share + half:.3f}"
          f" | credible interval {low:.3f} to {high:.3f}")
```

With 0 of 12, the usual formula says: exactly 0, without doubt. That is nonsense: a rate of 0.2 is still possible. With 200 cases the two are nearly equal, but they promise different things.

- **Confidence interval:** over many repeated studies, 95% of such intervals contain the real value.
- **Credible interval:** given the model and the prior, the value lies in **this** interval with 95% probability.

?check | The 95% credible interval for a failure rate is 0.02 to 0.09. Which sentence is right? | In 95% of the months the failure rate lies between 0.02 and 0.09 | Given the model and the prior, the rate lies between 0.02 and 0.09 with 95% probability | 95% of the machines have a rate between 0.02 and 0.09 | The prior has no influence on these two limits | 1 | The interval describes our knowledge about one rate, not about single machines or months.

---
Sometimes you want only the **highest point** of the posterior. You have used it since lesson 6.

!def MAP estimate | The value with the highest posterior probability (maximum a posteriori). With a flat prior it equals the maximum likelihood estimate.

Take a line y = w × x with normal noise of standard deviation (sd) σ. The sd is the typical distance from the mean: about 95% of a normal curve lies within 1.96 sd. The prior for w is a normal curve around 0 with sd τ: large weights are less credible.

`log posterior = −SSE ÷ (2σ²) − w² ÷ (2τ²) + a constant`

SSE is the sum of the squared errors. The first part is the likelihood, the second the prior. Multiply by −2σ², and the highest point becomes the lowest point of `SSE + (σ² ÷ τ²) × w²`. This is **ridge regression**.

!formula Ridge is a prior | `alpha = σ² ÷ τ²`. Here σ is the sd of the noise and τ the sd of the normal prior of each weight. Much noise, or a strong belief in small weights, gives a large penalty.

```python
import numpy as np
from sklearn.linear_model import Ridge
x = np.array([1.0, 2, 3])                        # extra kilometres of a delivery
y = np.array([3.0, 3, 8])                        # extra minutes
noise, spread = 2.0, 1.0                         # sd of the noise, sd of the prior of w
w = np.linspace(-3, 6, 9001)                     # many possible weights
sse = ((y[:, None] - np.outer(x, w)) ** 2).sum(axis=0)
log_post = -sse / (2 * noise ** 2) - w ** 2 / (2 * spread ** 2)    # log likelihood + log prior
print("least squares:       ", round(w[sse.argmin()], 3))
print("top of the posterior:", round(w[log_post.argmax()], 3))
model = Ridge(alpha=noise ** 2 / spread ** 2, fit_intercept=False).fit(x[:, None], y)
print("ridge, alpha = 4:    ", round(model.coef_[0], 3))
```

The penalty of lesson 6 was a prior all the time. Lasso fits too, with a prior that has a sharp peak at 0.

?check | You believe that all weights are close to 0, so you make τ smaller. What happens to the ridge penalty that belongs to this prior? | It stays the same, because alpha depends only on the noise | It becomes smaller | It becomes zero, since ridge has no prior | It becomes larger | 3 | alpha = σ² ÷ τ², so a smaller τ gives a larger alpha.

---
A prior comes from earlier data or from experts. Beta(1, 1) looks neutral. Is it? Test a prior by **what it expects to see**, before you look at the real data. A surgeon plans 50 operations.

```python
import numpy as np
rng = np.random.default_rng(0)
print("complications among 50 patients, imagined before any data")
for a, b in [(1, 1), (2, 38), (20, 380)]:
    p = rng.beta(a, b, 10000)                    # 1. draw a rate from the prior
    fake = rng.binomial(50, p)                   # 2. draw data with this rate
    low, mid, high = np.percentile(fake, [5, 50, 95])
    print(f"Beta({a}, {b})".ljust(14), f"middle {mid:2.0f}, 90% between {low:.0f} and {high:.0f},",
          f"more than 10: {np.mean(fake > 10):.0%}")
```

Beta(1, 1) finds more than 10 complications normal. No surgeon believes that. Beta(2, 38) expects about 5%, with room for surprises. Beta(20, 380) has the same mean, but it counts like 400 earlier patients. 

!def Prior predictive check | A test of a prior: draw values from the prior, draw data from the model with these values, and ask whether such data would be realistic.

So **write the prior down before you see the data**, with a reason, and prefer a weak one that excludes only the absurd. Then **repeat the analysis with a second reasonable prior**. For 0 falls among 12 patients, the upper limit is 0.25 with Beta(1, 1) and 0.10 with Beta(2, 38). Say so in the report.

?check | Under your prior for a side effect, 0 to 100 cases among 100 patients are all equally likely. Experts expect 1 to 10. What do you do? | Keep it, because a prior must never contain knowledge | Change the prior until the interval of the new data looks good | Use a weak prior around 5% that still allows higher rates | Drop the patients with a side effect | 2 | A weak prior around the known range uses the experience and still lets the data disagree.

---
Back to the 40 wards. The best prior for a small ward is in the table itself: **the other wards**. Give all wards one common prior, learned from all of them. The posterior mean is then the weighted average that you already know.

!formula Borrowed estimate | `estimate = (n × share + t × middle) ÷ (n + t)`. Here n is the number of cases in the group, share is the group's own share, middle is the overall share of all groups, and t is the strength of the common prior in cases.

This pull is called **shrinkage** or **partial pooling**.

```figure Small wards move far towards the middle, large wards stay
rng = np.random.default_rng(4); n = np.r_[rng.integers(8, 30, 20), rng.integers(150, 500, 20)]; tr = rng.beta(12, 88, 40); s = rng.binomial(n, tr); q = s / n; mi = s.sum() / n.sum(); e = (s + 100 * mi) / (n + 100)
fig, ax = plt.subplots(figsize=(6.4, 3.5)); rs = np.random.default_rng(1).uniform(-.07, .07, 40)
for lo, c in [(True, "#B42318"), (False, "#2F5BD3")]:
    for i in np.where((n < 30) == lo)[0]:
        y0 = (1 if lo else 0) * 2.4; ax.plot([q[i], e[i]], [y0 + 1, y0 + rs[i]], color=c, lw=.9, alpha=.6); ax.scatter([q[i]], [y0 + 1], s=18, color=c, zorder=4); ax.scatter([e[i]], [y0 + rs[i]], s=18, color="#16171B", zorder=4)
ax.axvline(mi, color="#8A92A6", lw=1, zorder=0); ax.set_yticks([0, 1, 2.4, 3.4]); ax.set_yticklabels(["borrowed", "own share", "borrowed", "own share"], fontsize=10); ax.set_ylim(-.35, 4.15); ax.set_xlabel("share who came back", fontsize=11)
ax.text(.0, 3.68, "8 to 29 patients", color="#B42318", fontsize=10.5); ax.text(.0, 1.3, "150 to 499 patients", color="#2F5BD3", fontsize=10.5)
```

How strong should t be? If the wards really differ much, small; if they are nearly equal, large. We keep the t under which all 40 counts together are the most probable. SciPy's `betabinom` gives the probability of a count when the rate itself comes from a beta distribution.

```python
import numpy as np
from scipy.stats import betabinom
rng = np.random.default_rng(4)
n = np.r_[rng.integers(8, 30, 20), rng.integers(150, 500, 20)]
true = rng.beta(12, 88, 40)
back = rng.binomial(n, true)                     # the 40 wards of the first page
middle = back.sum() / n.sum()
fit = {t: betabinom(n, middle * t, (1 - middle) * t).logpmf(back).sum()
       for t in [5, 10, 20, 50, 100, 200, 500, 1000]}
t = max(fit, key=fit.get)
print("overall share", round(middle, 3), "| best strength", t)
borrowed = (back + middle * t) / (n + t)         # posterior mean of every ward
small = n < 30
for name, guess in [("own share", back / n), ("overall share", np.full(40, middle)),
                    ("borrowed", borrowed)]:
    miss = np.abs(guess - true) * 100
    print(f"{name:14} mean miss in points: small wards {miss[small].mean():.1f},"
          f" large wards {miss[~small].mean():.1f}")
```

The program finds a strength of 100 patients, the value with which we invented the wards.

In the **small** wards, the own share misses by 6.3 points. Borrowing misses by 3.1, about the same as the overall share. In the **large** wards, borrowing is the best. Over 200 other tables, own share, overall share and borrowing missed by 6.2, 2.6 and 2.4 points in small wards, and by 1.5, 2.6 and 1.3 in large ones.

!def Empirical Bayes | A Bayesian analysis in which the prior is estimated from the data of all groups, and then used for each single group.

**When may groups share a prior?** When you know no reason, before you see the numbers, why one of them should be different. An intensive care ward and an eye clinic do not belong in the same pool.

Two limits. An excellent small ward is pulled to the middle as well. And empirical Bayes takes the prior as known, so with only a few groups the intervals are too narrow. A full **hierarchical model** gives the middle and the strength a prior of their own.

?check | Ward A has 1 return among 10 patients, ward B has 40 among 400. Both have a share of 0.10, and all wards together 0.20. The strength of the prior is 40. Which estimate is higher? | Ward A, because with 10 patients it is pulled more to 0.20 | Ward B, because it has more returns | Both are 0.10, because the shares are equal | Both are 0.20 | 0 | Ward A: (10 × 0.10 + 40 × 0.20) ÷ 50 = 0.18. Ward B: (400 × 0.10 + 40 × 0.20) ÷ 440 = 0.11.

!key Let the evidence decide the weight | Report the posterior mean with a credible interval. Test a prior by the data it expects. For many small groups, learn the prior from all of them and pull each one towards the middle.

---
drill | estimate

=== linear | A line that knows its limits
With few rows, many lines fit almost equally well. **Bayesian linear regression** keeps all of them, each with its probability. Begin with one weight, as before: a delivery takes w extra minutes for each extra kilometre, with σ = 2 and τ = 1.

Count the **information**: 1 ÷ variance. A sharp curve has much, a flat one little. When you multiply two normal curves, their information adds up. (Many books call it precision. It has nothing to do with the precision of lesson 4.)

!formula Posterior of one weight | `information = Σx² ÷ σ² + 1 ÷ τ²`, `mean = (Σxy ÷ σ²) ÷ information`, `sd = 1 ÷ √information`. Here Σx² and Σxy are sums over the rows, σ is the sd of the noise, and τ is the sd of the prior, which has mean 0.

```anim One weight from three deliveries
x = np.array([1., 2, 3]); y = np.array([3., 3, 8])
F("Three deliveries: extra kilometres x and extra minutes y.", P("x", x), P("y", y))
F("The data's information about w is the sum of x² divided by σ²: 14 / 4 = 3.5.", T("(1 + 4 + 9) / 4"), P("x * x", x * x, hl=np.ones(3, bool)), O("→"), P("from the data", 3.5, mark=True))
F("The prior brings 1 / τ² = 1. Together that is 4.5.", T("3.5 + 1"), P("data", 3.5), O("+"), P("prior", 1.0), O("="), P("information", 4.5, mark=True))
F("The sum of x × y is 33. Divide by σ² = 4 and then by the information.", T("33 / 4 / 4.5"), P("x * y", x * y, hl=np.ones(3, bool)), O("→"), P("mean of w", 1.833, mark=True))
F("Least squares says 33 / 14 = 2.357. The prior has 1 of 4.5 parts of the weight and pulls it towards 0.", T("(3.5 * 2.357 + 1 * 0) / 4.5"), P("least squares", 2.357), O("→"), P("posterior mean", 1.833, mark=True))
F("The standard deviation is 1 / √4.5 = 0.47. So w lies between about 0.9 and 2.8.", T("1.833 ± 1.96 * 0.471"), P("low", 0.91), P("high", 2.76))
```

The mean is the ridge weight of the last topic. New is the 0.47: **how sure the model is**.

?check | The data brings an information of 24 about a weight, and the prior brings 1. What is the posterior standard deviation? | 0.04 | 0.20 | 5 | 25 | 1 | The information is 25 in total. The standard deviation is 1 ÷ √25 = 0.2.

---
With several weights, the information is a matrix, but it is still data plus prior.

!formula Bayesian linear regression | `C = (XᵀX ÷ σ² + D)⁻¹` and `m = C × Xᵀy ÷ σ²`. The ⁻¹ is the matrix version of 1 ÷, so C plays the part of 1 ÷ information. Here X is the table with a column of ones, y the outcome, σ the sd of the noise, D a diagonal matrix with 1 ÷ τ² for each weight, C the posterior covariance of the weights (their variances stand on the diagonal), and m their posterior means. The priors have mean 0.

An energy adviser has only 12 flats. For 80 square metres she expects about 900 euros of heating cost, so she subtracts 900 from y. The prior of this base cost is very wide (τ = 1,000). For the effect of 20 square metres more, τ is 100.

```python
import numpy as np
from sklearn.linear_model import Ridge
rng = np.random.default_rng(3)
size = rng.uniform(40, 120, 12)                  # 12 flats, square metres
heat = 200 + 9 * size + rng.normal(0, 80, 12)    # heating cost a year, euros
z = (size - 80) / 20                             # scaled, 0 = a flat of 80 square metres
X = np.column_stack([np.ones(12), z])
noise, spread = 80, np.array([1000, 100])        # prior sd: base cost wide, effect of size 100
info = X.T @ X / noise ** 2 + np.diag(1 / spread ** 2)
C = np.linalg.inv(info)                          # posterior covariance of the two weights
m = C @ (X.T @ (heat - 900)) / noise ** 2        # prior guess: about 900 euros for 80 m2
print("base cost:     ", round(900 + m[0]), "+/-", round(np.sqrt(C[0, 0])))
print("20 m2 more:    ", round(m[1]), "+/-", round(np.sqrt(C[1, 1])))
b, a = np.polyfit(z, heat, 1)
print("least squares: ", round(a), "and", round(b))
```

The answers are close, because this prior is weak. The gain is the ± 24: the effect of 20 square metres lies plausibly between about 100 and 194 euros.

One τ for several columns makes sense only if they have the same unit. So **centre and scale the columns first**, as for ridge.

---
Now predict. Two different questions need two different ranges.

1. **What do such flats cost on average?** Only the line is uncertain.
2. **What will this one flat cost?** This flat also has its own noise.

!formula Two uncertainties | `sd of the line = √(xᵀ C x)` and `sd of a new case = √(xᵀ C x + σ²)`. Here x is the row of the new case with its leading 1, C is the posterior covariance, and σ is the sd of the noise. The variances add up, because the noise of a new case has nothing to do with the old rows.

```python
import numpy as np
rng = np.random.default_rng(3)
size = rng.uniform(40, 120, 12)
heat = 200 + 9 * size + rng.normal(0, 80, 12)
X = np.column_stack([np.ones(12), (size - 80) / 20])
noise, spread = 80, np.array([1000, 100])
C = np.linalg.inv(X.T @ X / noise ** 2 + np.diag(1 / spread ** 2))
m = C @ (X.T @ (heat - 900)) / noise ** 2
def predict(new):
    x = np.column_stack([np.ones(len(new)), (new - 80) / 20])
    line = np.sqrt((x @ C * x).sum(axis=1))      # sd of the line at each new size
    return 900 + x @ m, line, np.sqrt(line ** 2 + noise ** 2)
for v, g, l, c in zip([80, 120, 200], *predict(np.array([80.0, 120, 200]))):
    print(f"{v:3} m2: guess {g:4.0f}, sd of the line {l:3.0f}, sd of a new flat {c:3.0f}")
new = rng.uniform(40, 120, 5000)                 # 5,000 new flats from the same city
cost = 200 + 9 * new + rng.normal(0, 80, 5000)
g, l, c = predict(new)
print("new flats inside 1.96 x sd of the line:    ", np.mean(np.abs(cost - g) < 1.96 * l).round(2))
print("new flats inside 1.96 x sd of a new flat:  ", np.mean(np.abs(cost - g) < 1.96 * c).round(2))
```

The range of the line contains only 54% of the new flats: it was never made for single flats. The range for a new case contains 95%, as promised.

```figure Close to the data the line is sure, far away it is not
rng = np.random.default_rng(3); s = rng.uniform(40, 120, 12); y = 200 + 9 * s + rng.normal(0, 80, 12); X = np.c_[np.ones(12), (s - 80) / 20]; C = np.linalg.inv(X.T @ X / 6400 + np.diag([1e-6, 1e-4])); m = C @ (X.T @ (y - 900)) / 6400
g = np.linspace(20, 200, 200); Z = np.c_[np.ones(200), (g - 80) / 20]; f = 900 + Z @ m; l = np.sqrt((Z @ C * Z).sum(1)); c = np.sqrt(l ** 2 + 6400)
fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax.fill_between(g, f - 1.96 * c, f + 1.96 * c, color="#EAF0FF"); ax.fill_between(g, f - 1.96 * l, f + 1.96 * l, color="#2F5BD3", alpha=.35); ax.plot(g, f, color="#2F5BD3", lw=2.2); ax.scatter(s, y, color="#16171B", s=26, zorder=4)
ax.set_xlabel("size of the flat (m²)", fontsize=11); ax.set_ylabel("heating cost (euros)", fontsize=11); ax.set_xlim(20, 200); ax.text(24, 1700, "light: 95% range for one new flat\ndark: 95% range for the line", fontsize=10, va="center"); ax.text(196, 420, "no data beyond 105 m²", fontsize=9.5, color="#5b6272", ha="right")
```

At 80 square metres, almost all the uncertainty is noise. At 200, most of it comes from the line, and large flats in the data would help a lot.

!warn The range believes in the line | At 200 m² the range is wide, but it still assumes a straight line. A posterior measures the uncertainty **inside** the model, not the error of choosing a wrong one.

?check | A model of delivery times is trained on 1 million rows. The noise has a standard deviation of 6 minutes. About how wide is the 95% range for one new delivery? | Almost 0, because the line is now known exactly | ± 6 minutes | ± 0.012 minutes, which is 1.96 × 6 ÷ √1,000,000 | ± 12 minutes | 3 | The noise of a single delivery stays: 1.96 × 6 is about 12 minutes.

---
At work you do not know σ and τ. scikit-learn's `BayesianRidge` chooses the values under which the observed outcomes are the most probable. So it needs no cross-validation for the penalty.

!warn Three meanings of alpha | In `Ridge`, `alpha` is the penalty. In a fitted `BayesianRidge`, `alpha_` is 1 ÷ variance of the noise, and `lambda_` is 1 ÷ variance of the weights. In a Gaussian process (next topic), `alpha` is the variance of the noise.

A farm adviser has 40 fields with 20 measurements each and predicts the harvest.

```python
import numpy as np
from sklearn.linear_model import BayesianRidge, LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(11)
def fields(n):                                   # 20 measurements of a field, tonnes per hectare
    X = rng.normal(size=(n, 20))
    return X, 60 + X @ effect + rng.normal(0, 6, n)
effect = rng.normal(0, 1.5, 20)
X, y = fields(40)
X_new, y_new = fields(4000)
print("mean of the training rows: RMSE", round(np.sqrt(np.mean((y_new - y.mean()) ** 2)), 2))
for name, model in [("least squares", LinearRegression()),
                    ("ridge, 5 folds", RidgeCV(np.logspace(-2, 3, 30), cv=5)),
                    ("BayesianRidge", BayesianRidge())]:
    pipe = make_pipeline(StandardScaler(), model).fit(X, y)
    print(f"{name:15} RMSE {np.sqrt(np.mean((pipe.predict(X_new) - y_new) ** 2)):.2f}")
guess, sd = pipe.predict(X_new, return_std=True)
print("noise found by BayesianRidge:", round(1 / np.sqrt(model.alpha_), 1), "(real: 6)")
print("95% ranges hold", f"{np.mean(np.abs(y_new - guess) < 1.96 * sd):.0%}", "of the new fields")
```

Ridge and `BayesianRidge` predict equally well: they are the same line with almost the same penalty. In addition, `return_std=True` gives a range for each field, and it holds for 94% of the new fields.

Use it for **ranges**, few rows or real earlier knowledge. If the noise is not normal, use the conformal ranges of lesson 15.

!real Farming | A farm adviser can use the lower end of the range, not the mean, to decide how much of the harvest to sell in advance.

?check | BayesianRidge and Ridge have the same test error. What is a good reason to prefer BayesianRidge here? | It finds curves that ridge cannot find | It needs no scaling of the columns | It gives each prediction a range | It is always faster | 2 | Both are lines with a penalty. The Bayesian one also returns an sd for each prediction.

!key Information adds up | Posterior information = data information + prior information. The line and a single new case need different ranges. The range is only as good as its assumptions.

---
drill | linear

=== process | Gaussian processes
The effect of a medicine rises and falls, so a line is too simple. A **Gaussian process** puts a prior on whole curves. You met a small one in lesson 13. The idea is one sentence: **places that are close together have similar values.** A function called the kernel says how similar.

!formula The RBF kernel | `K(x, x′) = h² × exp(−(x − x′)² ÷ (2ℓ²))`. Here x and x′ are two places, h is the height (the typical size of the curve around its mean level), and ℓ is the length (how far you must go before the curve may change much). At distance 0 the value is h², and far away it is 0.

In lesson 9, this kernel measured the similarity of two rows. Here it is also the **covariance** of the curve at two places. Start with one known point, with height 2, length 1 and noise σ = 0.5.

```anim One known point, two questions
F("At hour 2 we measured an effect of 4 above the usual level. What do we expect at hour 3?", P("hour", 2), P("effect", 4.0))
F("The covariance of hour 2 with itself is 2² = 4. The measurement has noise, so add 0.25.", T("4 + 0.5 ** 2"), P("K + noise", 4.25, hl=True))
F("The covariance of hours 3 and 2 is 4 × exp(−0.5) = 2.43.", T("4 * exp(-(3 - 2) ** 2 / 2)"), P("K(3, 2)", 2.43, hl=True))
F("Divide them. This is how much the known point counts at hour 3.", T("2.43 / 4.25"), P("weight", 0.57, hl=True), O("× 4 ="), P("mean at hour 3", 2.28, mark=True))
F("The variance was 4 before. The known point removes a part of it. The standard deviation falls from 2 to 1.62.", T("4 - 0.57 * 2.43 = 2.61"), P("sd before", 2.0), O("→"), P("sd at hour 3", 1.62, mark=True))
F("At hour 6 the covariance is almost 0. The known point says nothing: mean 0 and sd 2, as before the data.", T("4 * exp(-8) = 0.001"), P("mean at hour 6", 0.0), P("sd at hour 6", 2.0, hl=True))
```

!def Gaussian process | A probability distribution over functions in which the values at any finite set of places have a joint normal distribution. It is given by a mean function and a covariance function, the kernel.

?check | A Gaussian process with mean level 0 and height 2 has data only between hour 0 and hour 5. The length is 1. What does it predict for hour 50? | The value of the last known point | The continuation of the last upward or downward trend | An error message, because hour 50 is outside the data | A mean of 0 with a standard deviation of 2 | 3 | Far from all data only the prior is left: the mean level and the height.

---
With several points, the numbers become matrices.

!formula Gaussian process prediction | `mean = kᵀ (K + σ²I)⁻¹ y` and `variance = h² − kᵀ (K + σ²I)⁻¹ k`. Here y are the measured values minus the mean level, K holds the kernel for each pair of known places, σ² is the variance of the noise, I is the identity matrix (ones on the diagonal), and k holds the kernel between the new place and each known place. This is the variance of the **curve**; for a new measurement, add σ².

Why the inverse matrix? Two known points that lie close together tell almost the same story. The inverse stops them from counting twice.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
x = np.array([1.0, 2, 4])                        # hours after a dose
y = np.array([2.0, 4, 1])                        # effect above the usual level
length, height, noise = 1.0, 2.0, 0.5
def kernel(p, q):                                # how much two places move together
    return height ** 2 * np.exp(-(p[:, None] - q[None, :]) ** 2 / (2 * length ** 2))
new = np.array([2.0, 3, 5, 9])
K = kernel(x, x) + noise ** 2 * np.eye(3)
k = kernel(new, x)                               # one row for each new place
part = np.linalg.solve(K, k.T).T                 # weight of each known point
mean = part @ y
sd = np.sqrt(height ** 2 - (part * k).sum(axis=1))
gp = GaussianProcessRegressor(ConstantKernel(height ** 2) * RBF(length), alpha=noise ** 2,
                              optimizer=None).fit(x[:, None], y)
m2, s2 = gp.predict(new[:, None], return_std=True)
print("weights of the three points for hour 3:", part[1].round(2))
for row in zip(new, mean, sd, m2, s2): print("hour {:.0f}: mean {:5.2f}, sd {:.2f} | scikit-learn {:5.2f}, {:.2f}".format(*row))
```

Our result and scikit-learn agree.

- **Hour 2** was measured, so the sd is small. The mean is not quite 4, because the measurement has noise.
- **At hour 3**, the two neighbours count with 0.65 and 0.49. Hour 1 gets a negative weight, because hour 2 already tells its story.
- **At hour 9** nothing is known: mean 0, sd 2.

In the formula of the variance, y does not appear. The uncertainty depends only on **where** you measured, not on what you found. So you can plan the next measurement in advance.

?check | You may take one more blood sample. The sd of the curve is 0.5 at hour 2, 1.2 at hour 3 and 1.6 at hour 5. At which hour is the curve least known? | Hour 5 | Hour 2 | Hour 3, because it lies in the middle | It cannot be said before the result is known | 0 | The sd is largest there, and it does not depend on the result.

---
The length and the noise set the **capacity** (lesson 6), like the depth of a tree. How do you choose them?

```figure The length decides how freely the curve bends
rng = np.random.default_rng(2); x = rng.uniform(0, 20, 30); y = 6 * np.sin(x / 2) + rng.normal(0, 1.5, 30); g = np.linspace(0, 20, 300); ker = lambda p, q, L: 16 * np.exp(-(p[:, None] - q[None, :]) ** 2 / (2 * L ** 2))
fig, ax = plt.subplots(3, 1, figsize=(5.8, 5.6), sharex=True, sharey=True, gridspec_kw=dict(hspace=.38))
for a, L, t in zip(ax, [.2, 2, 15], ["length 0.2: too short, it follows the noise", "length 2: it follows the pattern", "length 15: too long, it misses the waves"]):
    k = ker(g, x, L); w = np.linalg.solve(ker(x, x, L) + 2.25 * np.eye(30), k.T).T; m = w @ y; s = np.sqrt(np.maximum(16 - (w * k).sum(1), 0)); a.fill_between(g, m - 1.96 * s, m + 1.96 * s, color="#EAF0FF"); a.plot(g, 6 * np.sin(g / 2), color="#8A92A6", lw=1.4, ls="--"); a.plot(g, m, color="#2F5BD3", lw=2); a.scatter(x, y, s=16, color="#16171B", zorder=4); a.set_title(t, fontsize=10.5, loc="left"); a.set_ylim(-11, 11); a.set_yticks([-8, 0, 8])
ax[2].set_xlabel("hour", fontsize=11); ax[0].set_ylabel("effect", fontsize=10.5); ax[1].set_ylabel("effect", fontsize=10.5); ax[2].set_ylabel("effect", fontsize=10.5)
```

The dashed line is the truth, the blue line the mean, and the shaded area the 95% range. With length 15 the range is narrow **and** wrong: a bad setting makes the model sure of a mistake.

The error on the training rows is always lowest for a very short length. Use the **evidence** instead.

!def Evidence (marginal likelihood) | The probability of the observed data under the prior, averaged over all functions (or parameter values) that the prior allows. It is used to compare settings.

Why does it not choose the most flexible model? A flexible prior allows very many curves, so each one gets little probability. A stiff prior allows few curves, and the data may not be among them.

```python
import numpy as np
rng = np.random.default_rng(2)
f = lambda t: 6 * np.sin(t / 2)                  # the real curve, unknown at work
x, x_new = rng.uniform(0, 20, 30), rng.uniform(0, 20, 500)
y, y_new = f(x) + rng.normal(0, 1.5, 30), f(x_new) + rng.normal(0, 1.5, 500)
height, noise = 4.0, 1.5
def near(p, q, length):
    return height ** 2 * np.exp(-(p[:, None] - q[None, :]) ** 2 / (2 * length ** 2))
print("length   error on training rows   log evidence   error on new rows")
for length in [0.2, 0.7, 2, 5, 15]:
    K = near(x, x, length) + noise ** 2 * np.eye(30)
    w = np.linalg.solve(K, y)
    evidence = -0.5 * y @ w - 0.5 * np.linalg.slogdet(K)[1] - 15 * np.log(2 * np.pi)
    miss = [np.sqrt(np.mean((near(q, x, length) @ w - r) ** 2)) for q, r in [(x, y), (x_new, y_new)]]
    print(f"{length:6} {miss[0]:15.2f} {evidence:21.1f} {miss[1]:17.2f}")
```

The log evidence is highest (least negative) at length 2, and there the error on new rows is lowest. When you call `fit`, scikit-learn searches for the settings with the highest evidence. There can be several peaks, so set `n_restarts_optimizer` to try more than one start.

?check | A fitted Gaussian process has a training error near 0, wild curves between the points, and a large error on new rows. Which change fits best? | A shorter length | A higher height with no noise | More restarts with the same kernel and no noise part | A longer length, or a noise part in the kernel | 3 | A longer length makes the curve smoother, and a noise part says that the points are not exact.

---
An office predicts its daily energy use from the outdoor temperature, with 60 days of data. `WhiteKernel` is the noise part, and `normalize_y=True` centres and scales the outcome, so that far from the data the model returns to the **mean of the training days** and not to 0.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
rng = np.random.default_rng(6)
def days(n):                                     # outdoor temperature, energy use of an office
    t = rng.uniform(-5, 35, n)
    use = 40 + 2.0 * np.maximum(16 - t, 0) + 3.0 * np.maximum(t - 22, 0) + rng.normal(0, 5, n)
    return t[:, None], use
X, y = days(60)
X_new, y_new = days(3000)
kernel = ConstantKernel(1.0) * RBF(10.0, (1, 100)) + WhiteKernel(0.1)
gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0)
rmse = lambda g: np.sqrt(np.mean((g - y_new) ** 2))
print("mean of the training days  RMSE", round(rmse(y.mean()), 2))
for name, model in [("line", LinearRegression()),
                    ("curve, x and x squared", make_pipeline(PolynomialFeatures(2), LinearRegression())),
                    ("Gaussian process", gp)]:
    print(f"{name:26} RMSE {rmse(model.fit(X, y).predict(X_new)):.2f}")
print("learned kernel:", gp.kernel_)
g, sd = gp.predict(X_new, return_std=True)
print("95% ranges hold", f"{np.mean(np.abs(y_new - g) < 1.96 * sd):.0%}", "of the new days")
```

The line is hardly better than the mean, because the use is high on cold and on hot days. A curve with x² gets most of the way: 6.49. The Gaussian process reaches 5.34, close to the noise of 5. But if you know that heating starts below 16 degrees and cooling above 22, you can use a line with two bends. We tried it: 5.17. Here **good knowledge beats a flexible model**.

**The cost.** The matrix has n × n numbers, and the time to solve it grows with n³. Ten times more rows need 100 times the memory and about 1,000 times the time. For 10,000 rows the matrix takes 800 MB.

Use a Gaussian process with up to a few thousand rows, few scaled numeric columns and a smooth curve. For many rows or columns, categories or sharp jumps, take ridge or boosting.

!real Water and soil | An environment office can measure a pollutant at 80 wells and draw a map of the mean and the sd. In the earth sciences this is called kriging. New wells go where the sd is high.

!key Near places, similar values | The kernel says how much two places share. The mean is a weighted sum of the known values, and the sd grows with the distance from the data. Choose the length by the evidence, and compare with a simple curve.

---
drill | process

=== decide | From a posterior to a decision
For a decision you also need the **costs**. With its old reminder letter, 30 of 200 patients of a clinic missed their appointment. A test of a new letter gave 4 of 50. The change costs 6,000 euros. A missed appointment costs 25 euros, and the clinic has 20,000 appointments a year.

Draw many possible worlds from the posterior, and calculate each gain.

```python
import numpy as np
from scipy.stats import beta
rng = np.random.default_rng(0)
old = beta(1 + 30, 1 + 170)                      # old letter: 30 of 200 patients missed the date
new = beta(1 + 4, 1 + 46)                        # new letter: 4 of 50
p_old, p_new = old.rvs(100000, random_state=rng), new.rvs(100000, random_state=rng)
gain = 20000 * (p_old - p_new) * 25 - 6000       # 20,000 dates, 25 euros each, 6,000 for the change
print("chance that the new letter is better:", round(np.mean(p_new < p_old), 2))
print("chance that the change pays:         ", round(np.mean(gain > 0), 2))
print("mean gain:", round(gain.mean(), -2), "euros")
print("5% of the draws lose more than", -round(np.percentile(gain, 5), -2), "euros")
print("mean loss if you change and it was wrong:", round(np.maximum(-gain, 0).mean(), -2))
print("mean loss if you stay and it was wrong:  ", round(np.maximum(gain, 0).mean(), -2))
```

"Better" and "it pays" are two questions: 0.88 and 0.83. The last two lines are the **expected losses**: averages over all worlds, with 0 where the action was right. Changing loses 2,600 euros, staying 25,200. So change.

!def Expected loss | The average loss of an action over the posterior distribution of the unknown quantities. The Bayesian choice is the action with the lowest one.

A perfect answer to "does it pay?" would save only these 2,600 euros on average. So a longer test should not cost more.

The sentence for the manager: *"On the data so far, the new letter pays for itself with a chance of 83%. We expect to gain about 22,600 euros in the first year. There is a 5% risk of losing more than 19,500 euros."*

?check | A new checkout page is better with a chance of 70%. If it is better, the shop gains 1,000 euros. If it is worse, the shop loses 4,000 euros. Which action has the lower expected loss? | Change, because 70% is more than 50% | Stay with the old page | Both are equal | It cannot be decided below 95% | 1 | Changing loses 0.3 × 4,000 = 1,200 on average, and staying 0.7 × 1,000 = 700.

---
What if you can act and learn at the same time? A shop has three offers for its home page. **Thompson sampling** does this: draw one value from the posterior of each option, take the option with the highest draw, add the result to its posterior, and repeat.

Why does it work? Each option is chosen with the probability that it is the best one. Unsure options get chances, clear losers do not. We let 300 invented shops have 1,000 visitors each. "Lost sales" compares with a shop that always shows the best offer.

```python
import numpy as np
true = np.array([0.10, 0.14, 0.20])              # real success rates, unknown to the program
runs, visitors = 300, 1000
def run(method):                                 # 300 shops at the same time
    rng = np.random.default_rng(1)
    yes, no = np.zeros((runs, 3)), np.zeros((runs, 3))
    for v in range(visitors):
        if method == "equal" or (method == "best so far" and v < 30):
            i = np.full(runs, v % 3)
        elif method == "best so far":
            i = np.argmax(yes / (yes + no), axis=1)
        else:                                    # Thompson: one draw for each offer
            i = np.argmax(rng.beta(1 + yes, 1 + no), axis=1)
        won = rng.random(runs) < true[i]
        yes[np.arange(runs), i] += won
        no[np.arange(runs), i] += ~won
    shown = yes + no
    return visitors * 0.20 - shown @ true, shown[:, 2] / visitors
for method in ["equal", "best so far", "Thompson"]:
    lost, best = run(method)
    print(f"{method:12} lost sales: mean {lost.mean():3.0f}, worst shop {lost.max():3.0f}"
          f" | best offer shown to {best.mean():.0%}")
```

"Best so far" tests each offer ten times and then always shows the leader. It can stay with a poor offer for ever: the worst shop lost 99 sales. Thompson sampling loses less on average and in the worst shop.

!warn Not for every choice | Thompson sampling needs quick results and rates that do not change over time. For medical treatments, choosing by chance needs a study plan and an ethics committee.

---
Until now every posterior had a formula or fitted on a grid. With 20 unknown numbers and 100 values for each, a grid needs 100²⁰ points. But **draws** from the posterior are enough. The **Metropolis algorithm** of 1953 gets them with a walk: propose a value near the present one, move there or not, write down where you stand, and repeat thousands of times.

!formula Metropolis rule | `chance to move = min(1, score(new) ÷ score(old))`. Here score is prior × likelihood, and a step from old to new must be proposed as often as the step back. The unknown sum of Bayes' rule cancels out. A better value is always accepted, a worse one sometimes.

```anim Five steps of a walk for the share p
f = lambda p: p ** 7 * (1 - p) ** 16
W = lambda v, k: P("visited", np.array(v), hl=np.arange(len(v)) == k)
F("The shop's posterior is Beta(8, 17), and the score is p⁷ × (1 − p)¹⁶. Start at 0.5.", T("start"), P("visited", np.array([.5]), hl=True))
F("Propose 0.4. Its score is 3.9 times higher, so move.", T("score(0.4) / score(0.5) = 3.88"), P("ratio", 3.88), O("→"), W([.5, .4], 1))
F("Propose 0.55. The ratio is 0.09. A random number between 0 and 1 gives 0.61, which is larger. Stay, and write 0.4 again.", T("0.61 > 0.09: stay"), P("ratio", 0.09, hl=True), O("→"), W([.5, .4, .4], 2))
F("Propose 0.3. The score is higher. Move.", T("score(0.3) / score(0.4) = 1.57"), P("ratio", 1.57), O("→"), W([.5, .4, .4, .3], 3))
F("Propose 0.35. The score is a little lower: ratio 0.90. The random number is 0.42, so move.", T("0.42 < 0.90: move"), P("ratio", 0.90, hl=True), O("→"), W([.5, .4, .4, .3, .35], 4))
F("Values with a high score are visited more often. After many steps, the list of visited values looks like the posterior.", T("after thousands of steps"), P("mean of the list", 0.32, mark=True), P("exact mean", 0.32, mark=True))
```

!def Markov chain Monte Carlo (MCMC) | A family of methods that draw from a probability distribution by a random walk. Each step depends only on the present position, and in the long run each value is visited in proportion to its probability.

?check | The walk stands at a value with score 0.08. The proposal has score 0.02. What happens? | It always stays, because the score is lower | It moves with a chance of 25% and stays with 75% | It moves with a chance of 2% | It always moves, because each proposal must be tried | 1 | The chance is 0.02 ÷ 0.08 = 0.25.

---
Now for the shop, whose exact answer we know. The start, 0.9, is bad on purpose, so we drop the first 1,000 steps, the **warm-up**.

```python
import numpy as np
from scipy.stats import beta
s, n = 6, 15
def score(p):                                    # prior x likelihood, not divided by the sum
    return p ** (2 - 1) * (1 - p) ** (8 - 1) * p ** s * (1 - p) ** (n - s) if 0 < p < 1 else 0
def walk(start, steps, size, seed):
    rng = np.random.default_rng(seed)
    p, path, moved = start, [], 0
    for _ in range(steps):
        new = p + rng.normal(0, size)            # propose a place near the present one
        if rng.random() < score(new) / score(p): # better: always; worse: sometimes
            p, moved = new, moved + 1
        path.append(p)                           # a refusal repeats the old value
    return np.array(path), moved / steps
print("exact:                  mean", round(beta(8, 17).mean(), 3), " sd", round(beta(8, 17).std(), 3))
for size in [0.005, 0.2, 3]:
    path, moved = walk(0.9, 10000, size, 0)
    keep = path[1000:]                           # drop the way from the bad start
    print(f"step size {size:5}: moved {moved:4.0%}, mean {keep.mean():.3f}, sd {keep.std():.3f}")
```

- **Too small** (0.005): almost every step is accepted, but the walk is too slow to cover the curve. The mean is wrong.
- **Good** (0.2): mean and sd are right.
- **Too large** (3): 96% of the proposals are refused. The answer rests on only a few hundred different values.

Neighbouring draws are similar, so 9,000 draws are worth fewer independent ones: the **effective sample size**. In real work the exact answer is unknown. So start several walks, called chains, at different places. **R-hat** compares the spread between the chains with the spread inside them. It should be close to 1; the Stan manual names the limit 1.01.

?check | Four chains give means of 0.31, 0.32, 0.31 and 0.47 for the same share, and R-hat is 1.4. What do you do? | Average the four means and report 0.35 | Drop the fourth chain, because it disagrees with the majority | Report the first chain, since the order of the chains matters | Do not use the draws; run longer and check the model | 3 | The chains disagree. Dropping one of them hides the problem.

---
**Which method for which job?** Take the first line that fits.

| Situation | Method |
|---|---|
| yes/no data | beta formula |
| a line with normal noise | closed form, `BayesianRidge` |
| one or two unknown numbers | grid |
| a smooth curve, few rows | Gaussian process |
| many unknown numbers, groups in groups | MCMC with a tool, minutes to hours |

For real work use a tool: **PyMC** (Python) or **Stan** (its own language). Their walk, NUTS, follows the slope of the score and needs fewer steps. **ArviZ** draws the checks, and **Bambi** writes common models in one line.  Use them on your own computer.

**When is it not worth it?** With much data and no need for a range, the classic estimate is almost equal. Then keep it.

After the fit, draw new data from the **posterior** and compare it with the real data. If the two look different, the model is wrong, even with a perfect R-hat.

!real Shops | A shop can draw next week's sales from the posterior and order the amount with the lowest expected loss from empty shelves and thrown-away food.

!key Average the loss over the posterior | Choose the action with the lowest expected loss. Thompson sampling learns while it acts. Without a formula, use MCMC with several chains, and check that they agree.

---
drill | decide

=== mistakes | Mistakes to watch for
- **Ranking groups of very different size by their raw share.** Small groups win by luck.
- **Choosing the prior after seeing the result.** Write it down first, and check what it expects.
- **Using the range of the line for a single case.** Add the variance of the noise.
- **Choosing an action because its chance is above 50%.** Compare the expected losses.
- **Using MCMC draws from one chain.** Start several, and look at R-hat.

=== summary | Summary
| Idea | Remember |
|---|---|
| posterior | prior × likelihood ÷ sum |
| beta and yes/no data | Beta(a + s, b + n − s) |
| MAP and ridge | alpha = σ² ÷ τ² |
| borrowed estimate | (n × share + t × middle) ÷ (n + t) |
| Bayesian regression | information of the data + information of the prior |
| Gaussian process | near places have similar values; cost n³ |
| Metropolis | move with chance min(1, new score ÷ old score) |

**Interview questions.** *What is the difference between a confidence and a credible interval?* 95% confidence intervals contain the real value in 95% of repeated studies. A credible interval contains it with 95% probability, given the model and the prior. *When does the prior matter?* With few cases. It counts like a + b cases and fades as data arrives. *What has ridge to do with Bayes?* It is the MAP estimate with a normal prior around 0, and alpha is σ² ÷ τ². *How do you compare 200 shops with few sales each?* I learn a common prior and pull each shop towards the middle. *Is a Bayesian model safe from overfitting?* No, so I still test on new data.

---
**Exam practice.** Write first, then open the model answer.

?write | Define prior, likelihood and posterior, and say how they are connected. (short) | The prior gives the probabilities of the possible values before the data. The likelihood is the probability of the observed data for each value. The posterior gives the probabilities after the data: prior × likelihood, divided by the sum of these products.

?write | The prior for a defect rate is Beta(2, 18). A sample shows 6 defects in 60 parts. Give the posterior, its mean, and the weight of the prior. (short) | The posterior is Beta(2 + 6, 18 + 54) = Beta(8, 72). Its mean is 8 ÷ 80 = 0.10. The prior counts like 20 cases, so its weight is 20 ÷ 80 = 25%.

?write | For y = w × x with σ = 3 and prior sd τ = 1, the data gives Σx² = 27 and Σxy = 54. Calculate the posterior mean and sd of w, and the alpha of the ridge regression with the same result. (short) | Information: 27 ÷ 9 + 1 ÷ 1 = 4. Mean: (54 ÷ 9) ÷ 4 = 1.5. Sd: 1 ÷ √4 = 0.5. Alpha = 9 ÷ 1 = 9.

?write | A Gaussian process has height 1, length 2 and almost no noise. One point is known: the value 3 at place 0. Give the mean and the sd at place 2. (short) | The kernel is exp(−2² ÷ (2 × 2²)) = exp(−0.5) = 0.607. The mean is 0.607 × 3 = 1.82. The variance is 1 − 0.607² = 0.632, so the sd is 0.80.

?write | A school authority wants to rank 150 schools by the share of pupils who pass an exam. The schools have between 6 and 400 pupils. Explain the problem with the raw ranking, and describe a Bayesian solution with its limits. (long) | Luck puts small schools at the top and at the bottom, because one pupil changes their share by many points. Assume that the real rates come from one common beta distribution, and estimate its middle and strength from all 150 schools. Each estimate is then a weighted average of the school's share and the middle, with the number of pupils and the strength as weights. Report a credible interval for each school, and check the estimates on next year's results against simple rules. Limits: the schools must be comparable, otherwise use separate pools. A small school that is really excellent looks more average than it is.

?write | A company tests a new packing machine. Describe the way from the test data to a decision with a posterior. When would you need MCMC? (long) | First write down the prior of the defect rate of both machines, with reasons, and make a prior predictive check. Add the defects of the test to a and the good parts to b. Then draw many pairs of rates from the two posteriors. For each pair calculate the yearly gain: parts × cost of a defect × difference of the rates − cost of the machine. Choose the action with the lower expected loss. Report the chance that the machine pays, the mean gain and a bad case. MCMC is not needed here, because the posterior has a formula. It is needed with many unknown numbers, such as a rate for each factory, shift and product with common priors.

---
**Sources and further reading.** The data and examples are our own.

- Andrew Gelman, John Carlin, Hal Stern, David Dunson, Aki Vehtari and Donald Rubin, *Bayesian Data Analysis*, third edition: [the authors' page](https://sites.stat.columbia.edu/gelman/book/). A large textbook; the PDF is free for non-commercial use.
- Carl Edward Rasmussen and Christopher K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006, free to read: [gaussianprocess.org](https://gaussianprocess.org/gpml/chapters/). Chapter 2: the Bayesian line and the Gaussian process.
- scikit-learn developers, *Gaussian Processes*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/modules/gaussian_process.html). Kernels, noise and limits.
- scikit-learn developers, *Linear Models*, user guide, section 1.1.10: [scikit-learn.org](https://scikit-learn.org/1.6/modules/linear_model.html). `BayesianRidge` and its link to ridge.
- Daniel Russo, Benjamin Van Roy, Abbas Kazerouni, Ian Osband and Zheng Wen, *A Tutorial on Thompson Sampling*, 2017, last version 2020, free on arXiv: [arxiv.org](https://arxiv.org/abs/1707.02038). When and why it works.
- Stan Development Team, *Stan Reference Manual*, posterior analysis: [mc-stan.org](https://mc-stan.org/docs/reference-manual/analysis.html). Chains and R-hat.
- PyMC developers, home page: [pymc.io](https://www.pymc.io/index.html). Version and related tools.

**A paper to read now.** Jonah Gabry, Daniel Simpson, Aki Vehtari, Michael Betancourt and Andrew Gelman, *Visualization in Bayesian workflow*, 2017, last arXiv version 2018, free to read: [arxiv.org](https://arxiv.org/abs/1709.01449).

- **Why it matters:** it shows a Bayesian analysis as a cycle of building, checking and improving, with pictures at each step.
- **Three words to know first:** a *prior predictive check* is the test from this lesson. A *trace plot* shows the visited values of a chain, step by step. A *posterior predictive check* compares simulated data from the fitted model with the real data.
- **How to read it:** after the abstract, look only at the pictures and their captions. For each one, note which question it answers.

=== exam | Bayesian machine learning exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a decision helper for small wards
Which wards of a hospital group need a visit by a quality team? Write a helper that learns from all wards, gives each one an honest range, chooses the visits, and checks itself against two simple rules. Use NumPy and SciPy.

**The data.** `yes` and `n` are lists or arrays with one entry for each ward: the patients with the event, and all patients. Wards are numbered 0, 1, 2 and so on. A ward may have `n = 0`. Do not round any result, except in the sentence of rule 6.

**The condition.** Wards in one table must be comparable. This is a planning tool, not a verdict on a team or medical advice.

1. `fit_prior(yes, n)`: the common prior as a tuple `(a, b)`. The middle is (sum of `yes` + 0.5) ÷ (sum of `n` + 1), so it is never exactly 0 or 1. For each strength in the list `STRENGTHS` from the starter, take a = middle × strength and b = (1 − middle) × strength, and add up the log probabilities of all counts (`scipy.stats.betabinom`). Return the pair with the highest sum. If two strengths have the same sum, take the smaller strength. Raise a `ValueError` if a value is missing or negative, if a ward has more events than patients, or if fewer than 3 wards have `n` above 0.
2. `estimates(yes, n, prior, level=0.95)`: a list with a tuple `(mean, low, high)` for each ward: the posterior mean, and the credible interval that contains `level` of the probability, with equal parts left out below and above. A ward without patients gets the values of the prior. The range is for the real rate of **this** year; next year the rate itself can move.
3. `chance_above(yes, n, prior, limit)`: a NumPy array with the posterior probability, for each ward, that its real rate is above `limit`.
4. `visits(chances, visit_cost, miss_cost)`: a visit always costs `visit_cost`. If the rate of the ward is really above the limit, a visit saves `miss_cost`; if not, it saves nothing. Return the list of the ward numbers for which the visit has a **higher** expected saving than its cost, the highest chance first. Wards with equal chances keep the order of their numbers.
5. `compare(yes, n, new_yes, new_n)`: test three guesses for the next year. Learn only from `yes` and `n`. Return a dictionary with the keys `"own share"` (events ÷ patients of the ward), `"overall share"` (sum of `yes` ÷ sum of `n`, the same for all wards) and `"borrowed"` (the posterior means with the prior of `fit_prior`). A ward with `n = 0` gets the overall share as its own share. The value is the error: the square root of the weighted mean of (guess − new share)², where the weight of a ward is its `new_n`. Wards with `new_n = 0` do not count.
6. `report(errors, margin=0.02)`: one sentence from the dictionary of rule 5. The rival is the simple rule with the lower error, or the overall share if both are equal. If the borrowed error is below rival error × (1 − margin), return
   `"Use the borrowed estimates: error 0.0312 against 0.0350 for the own share."`
   Otherwise return
   `"Keep the own share: error 0.0350 against 0.0349 for the borrowed estimates."`
   Name the rival, and give both errors with 4 decimals.

**Your own decision.** `limit` and `margin` are not given by any formula. Choose both for your table **before** you open the new year, and write one sentence with the reason for each. In our 300 invented tables of 25 wards with equal real rates (yours may differ), the helper recommended borrowing in 39% with a margin of 0, in 9% with 0.02 and in 1% with 0.05. But a large margin also overlooks useful gains.

Read rules 4 and 6 together. If the report keeps the overall share, the wards show no useful difference, so do not choose visits by this list. In our test with equal real rates, the list still named a ward in 25% of such tables.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | wards
