=== why | The best ward has 29 patients
A hospital group has 40 wards. For each ward it counts how many patients came back within 30 days. The director wants to visit the five best wards to learn from them, and to send help to the five worst. The data here is invented, so we also know the **real** rate of every ward.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(4)
n = np.r_[rng.integers(8, 30, 20), rng.integers(150, 500, 20)]     # 20 small, 20 large wards
true = rng.beta(12, 88, 40)                      # the real rates, which nobody sees
back = rng.binomial(n, true)                     # patients who came back within 30 days
wards = pd.DataFrame({"patients": n, "back": back, "share": (back / n).round(3), "real": true.round(3)})
order = wards.sort_values("share", kind="stable")
print("the 5 best wards")
print(order.head(5).to_string(index=False))
print("the 5 worst wards")
print(order.tail(5).to_string(index=False))
```

The best ward has no returns at all. But its real rate is 0.105, and it is not special: it has only 29 patients and some luck. Eight of the ten wards on the two lists have fewer than 30 patients.

```figure Small wards stand at both ends of the ranking
rng = np.random.default_rng(4); n = np.r_[rng.integers(8, 30, 20), rng.integers(150, 500, 20)]; t = rng.beta(12, 88, 40); s = rng.binomial(n, t); q = s / n; o = np.argsort(q, kind="stable"); ten = np.r_[o[:5], o[-5:]]; rest = np.setdiff1d(np.arange(40), ten)
fig, ax = plt.subplots(figsize=(6.2, 3.5)); ax.axhline(s.sum() / n.sum(), color="#8A92A6", lw=1.2); ax.scatter(n[rest], q[rest], s=34, color="#B9BDC7"); ax.scatter(n[ten], q[ten], s=48, color="#B42318", zorder=4)
ax.set_xlabel("patients in the ward", fontsize=11); ax.set_ylabel("share who came back", fontsize=11); ax.text(505, s.sum() / n.sum() + .005, "all wards: 0.13", ha="right", fontsize=9.5, color="#5b6272"); ax.text(45, .003, "red: the five best and the five worst", color="#B42318", fontsize=10); ax.set_ylim(-.012, .24)
```

A share from 20 patients is a weak piece of evidence. A share from 400 is a strong one. The ranking treats them as equal.

**Bayesian machine learning** keeps the uncertainty in the model. It does not answer with one number. It answers with a whole curve that says how credible each value is. In this lesson you build such curves by hand, for a share, for a line and for a flexible function. Then you use them to decide.

?check | Why do small wards fill both ends of the ranking? | Small wards usually give worse care than large ones | Large wards hide a part of their returns | The ranking was sorted in the wrong direction | With few patients, luck can move the share far up or down | 3 | One patient more or less changes the share of a ward with 20 patients by 5 points, but the share of a ward with 400 by only a quarter of a point.

=== belief | From a first belief to a posterior
A shop starts to sell shoes online. What share p of the orders will come back? Nobody knows p. But some values are more credible than others, and each new order changes that.

You met Bayes' rule in lesson 8, where the unknown was a **class**, such as spam. Here the unknown is a **number**, p. The rule stays the same: prior × likelihood, then divide by the sum.

Write down some possible values of p, a **grid**. Then two of the first three orders come back.

```anim Five possible values, three orders
p = np.array([.1, .3, .5, .7, .9]); c = [str(v) for v in p]; pr = np.full(5, .2); L = p ** 2 * (1 - p); S = pr * L; po = S / S.sum(); D = lambda v, r: pd.DataFrame([v], columns=c, index=[r])
F("Five possible shares p. Before the data, all are equally credible.", T("prior"), P("p", D(pr, "prior")))
F("Two orders come back, one stays. How likely is that for each p?", T("p * p * (1 - p)"), P("p", D(L.round(3), "likelihood"), hl=np.ones((1, 5), bool)))
F("If p were 0.1, this result would be rare: 0.1 × 0.1 × 0.9 = 0.009.", T("0.1 * 0.1 * 0.9"), P("p", D(L.round(3), "likelihood"), hl=[(0, 0)]))
F("Multiply prior and likelihood, value by value. The scores do not add up to 1.", T("prior * likelihood"), P("p", D(S.round(4), "score")), O("→"), P("sum", round(S.sum(), 3), hl=True))
F("Divide by the sum. This is the posterior: 0.7 is now the most credible value.", T("score / score.sum()"), P("p", D(po.round(2), "posterior"), mark=[(0, 3)]))
```

!def Prior distribution | The probabilities of the possible values of an unknown quantity before the new data is seen.

!def Likelihood | The probability of the observed data, seen as a function of the unknown quantity. It says how well each possible value explains the data, and it does not have to add up to 1.

!def Posterior distribution | The probabilities of the possible values of an unknown quantity after the data is seen. It is proportional to prior × likelihood.

?check | In the explainer, why does p = 0.1 lose so much credibility? | Two returns in three orders are very unlikely if p is 0.1 | Its prior was smaller than the prior of the other four values | Small values are always wrong | The three orders prove that p is 0.67 | 0 | The likelihood of 0.1 is 0.009, against 0.147 for 0.7. A value that explains the data badly loses weight.

---
With 100 values the curve becomes smooth. The next program also answers a practical question: what happens if the data arrives in two parts?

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

After week 1, the posterior mean is 0.6. In week 2, three of seven orders come back, and the mean falls to 0.5. If you use all ten orders in one step, you get exactly the same posterior. So **yesterday's posterior is today's prior**. You can throw away the old rows and keep only the curve.

The posterior also answers direct questions. The chance that p is above 0.3 is the sum of the curve to the right of 0.3: here 0.92.

!warn Use each row once | If you update with the ten orders and then update again with the same ten orders, the curve becomes too narrow. The model then believes that it has seen 20 orders.

?check | A colleague updates on Friday with the data of the whole week. But she starts from the posterior of Thursday, which already contains Monday to Thursday. What is wrong? | The order of the days has changed | Nothing: the result does not depend on the order of the data | Four days are counted twice, so the posterior is too sure | She must start again from equal probabilities each day | 2 | Each row may be used only once. From Thursday's posterior she may add only the data of Friday.

---
For shares there is a shortcut without a grid. Describe the prior with a **beta distribution**, Beta(a, b). Data Science lesson 21 used it in one page. Think of it as **earlier cases**: a times yes and b times no.

!formula Beta prior, yes/no data | `prior Beta(a, b)` and `s yes in n cases` give `posterior Beta(a + s, b + n − s)`. Here a and b are the numbers of imagined yes and no cases in the prior, n is the number of new cases and s is the number of yes among them. The mean of Beta(a, b) is `a ÷ (a + b)`.

Why is it only an addition? The beta curve has the form pᵃ⁻¹ × (1 − p)ᵇ⁻¹, and the likelihood has the form pˢ × (1 − p)ⁿ⁻ˢ. When you multiply powers of the same number, you **add the exponents**. The result has the same form as before.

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

The formula and the grid agree. The posterior mean, 0.32, lies between the friend's 0.2 and the 0.4 of the data.

?check | The prior is Beta(3, 7). Then 2 of 20 machines fail. What is the posterior for the failure rate? | Beta(5, 27) | Beta(2, 18) | Beta(5, 25) | Beta(23, 9) | 2 | Add the 2 failures to a and the 18 machines without a failure to b: 3 + 2 = 5 and 7 + 18 = 25.

---
Where exactly between them? The posterior mean is a **weighted average**.

!formula Posterior mean of a share | `posterior mean = (t × prior mean + n × share) ÷ (t + n)`. Here t = a + b is the strength of the prior in cases, n is the number of new cases, and share = s ÷ n. Each side counts as much as the number of cases behind it.

In the example, t is 10 and n is 15: (10 × 0.2 + 15 × 0.4) ÷ 25 = 0.32. The prior has 10 ÷ 25 = 40% of the weight. With 1,000 orders it would have 1%.

```figure With little data the start matters, with much data it does not
from scipy.stats import beta
q = np.linspace(0, 1, 500); fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2)); PR = [((1, 1), "#8A92A6", "Beta(1, 1)"), ((2, 8), "#2F5BD3", "Beta(2, 8)"), ((16, 4), "#B42318", "Beta(16, 4)")]
for a, (s, n), t in zip(ax, [(4, 10), (160, 400)], ["4 of 10 orders came back", "160 of 400 came back"]):
    for (u, v), c, l in PR: a.plot(q, beta(u + s, v + n - s).pdf(q), color=c, lw=2.2, label=l)
    a.set_title(t, fontsize=10.5); a.set_yticks([]); a.set_xlabel("share p", fontsize=10.5); a.set_xlim(0, 1)
ax[0].set_ylim(0, 5.4); ax[0].legend(title="prior", fontsize=8.5, title_fontsize=9, frameon=False, loc="upper left", handlelength=1.1); ax[0].set_ylabel("how credible", fontsize=10.5)
```

Three people start with different priors and see the same data. After 10 orders they still disagree. After 400 orders their curves are almost the same.

So two people may argue about the prior. More data decides the argument, unless a prior gives a value the probability 0. Zero times anything stays zero: such a value can never come back, whatever the data says.

!key Prior × likelihood | A posterior is the prior times the likelihood, divided by the sum. For shares, add the yes cases to a and the no cases to b. The prior counts like a + b earlier cases, and it fades as data arrives.

---
drill | belief

=== estimate | Estimates, priors and small groups
A posterior is a curve, but a report needs a few numbers. The usual choice is the mean and a range.

!def Credible interval | An interval that contains the unknown quantity with a stated posterior probability, for example 95%, given the model, the prior and the data. The usual form leaves out 2.5% on each side.

A new ward had no falls among its first 12 patients. The usual 95% interval from lesson 4 is share ± 1.96 standard errors. We compare it with the credible interval from the flat prior Beta(1, 1).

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

With 0 of 12, the usual formula says: exactly 0, without any doubt. That is nonsense after 12 patients. With 3 of 20 it even goes below 0. The credible interval stays between 0 and 1 and says that a rate of 0.2 is still possible. With 200 cases the two are nearly equal.

The numbers can be close, but the two intervals make **different promises**:

| | Confidence interval | Credible interval |
|---|---|---|
| What is random | the data; the real value is fixed | our knowledge of the value |
| What 95% means | over many repeated studies, 95% of such intervals contain the real value | the value lies in **this** interval with 95% probability |
| What it needs | a model of the data | a model of the data **and** a prior |

People often read a confidence interval as if it were a credible one. The credible interval has the simple meaning that managers want, and its price is the prior.

?check | The 95% credible interval for a failure rate is 0.02 to 0.09. Which sentence is right? | In 95% of the months the failure rate lies between 0.02 and 0.09 | Given the model and the prior, the rate lies between 0.02 and 0.09 with 95% probability | 95% of the machines have a rate between 0.02 and 0.09 | The prior has no influence on these two limits | 1 | The interval describes our knowledge about one rate. It says nothing about single machines or months, and it depends on the prior.

---
Sometimes you want only the **highest point** of the posterior. It has a name, and you have used it since lesson 6.

!def MAP estimate | The value with the highest posterior probability (maximum a posteriori). With a flat prior it equals the maximum likelihood estimate.

Take a line through zero, y = w × x, with noise of standard deviation σ. The prior for the weight w is a normal curve around 0 with standard deviation τ: large weights are less credible. We look for the highest log posterior:

`log posterior = −SSE ÷ (2σ²) − w² ÷ (2τ²) + a constant`

SSE is the sum of the squared errors. The first part comes from the normal noise, the second from the normal prior. Multiply by −2σ², and the highest point becomes the lowest point of `SSE + (σ² ÷ τ²) × w²`. This is **ridge regression**.

!formula Ridge is a prior | `alpha = σ² ÷ τ²`. Here σ is the standard deviation of the noise and τ is the standard deviation of the normal prior of each weight. Much noise, or a strong belief in small weights, gives a large penalty.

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

The penalty of lesson 6 was a prior all the time. Lasso is also a MAP estimate, with a prior that has a sharp peak at 0.

?check | You believe that all weights are close to 0, so you make τ smaller. What happens to the ridge penalty that belongs to this prior? | It stays the same, because alpha depends only on the noise | It becomes smaller | It becomes zero, since ridge has no prior | It becomes larger | 3 | alpha = σ² ÷ τ². A narrower prior divides by a smaller number, so large weights cost more.

---
**Where does a prior come from?** From earlier data, from the literature, from experts, or from plain limits: a share lies between 0 and 1, and a person is not 5 metres tall.

Beta(1, 1) looks neutral, because all shares are equally credible. Is it? Test a prior by **what it expects to see**, before you look at the real data. A surgeon plans 50 operations.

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

Under Beta(1, 1), more than 10 complications among 50 patients would be normal. No surgeon believes that. Beta(2, 38) expects about 5%, with room for surprises. Beta(20, 380) has the same mean, but it counts like 400 earlier patients. Only use it if you really have such evidence.

!def Prior predictive check | A test of a prior: draw values from the prior, draw data from the model with these values, and ask whether such data would be realistic.

Three rules for honest priors:

1. **Write the prior down before you see the data**, with a reason.
2. **Prefer a weak prior** that excludes only the absurd. Then the data can still speak.
3. **Repeat the analysis with a second reasonable prior.** For 0 falls among 12 patients, the upper limit is 0.25 with Beta(1, 1) and 0.10 with Beta(2, 38). The answer depends on the prior, so say so in the report.

!warn A prior chosen after the result | If you try priors until the interval looks good, you put your wish into the model. This is the same mistake as choosing a model with the test set.

?check | For a new medicine, a colleague uses Beta(1, 1) as the rate of a side effect "because it is neutral". A prior predictive check shows 0 to 100 cases among 100 patients, all equally likely. Experts expect 1 to 10. What do you suggest? | Keep it, because a prior must never contain knowledge | Move the prior until the interval of the new data looks good | A weak prior around 5% that still allows higher rates | Drop the data of the patients with a side effect | 2 | The check shows data that no expert finds realistic. A weak prior around the known range uses this knowledge and still lets the data disagree.

---
Now back to the 40 wards. The best prior for a small ward is in the table itself: **the other wards**. Most wards have a share near 0.13, so a ward with 0 of 29 is probably not at 0.

Give all wards one common prior, Beta(a, b), and learn it from all of them. The posterior mean of each ward is then the weighted average that you already know.

!formula Borrowed estimate | `estimate = (n × share + t × middle) ÷ (n + t)`. Here n is the number of cases in the group, share is the group's own share, middle is the overall share of all groups, and t is the strength of the common prior in cases.

A small group is pulled strongly to the middle, a large one hardly at all. This is called **shrinkage** or **partial pooling**.

```figure Small wards move far towards the middle, large wards stay
rng = np.random.default_rng(4); n = np.r_[rng.integers(8, 30, 20), rng.integers(150, 500, 20)]; tr = rng.beta(12, 88, 40); s = rng.binomial(n, tr); q = s / n; mi = s.sum() / n.sum(); e = (s + 100 * mi) / (n + 100)
fig, ax = plt.subplots(figsize=(6.4, 3.5)); rs = np.random.default_rng(1).uniform(-.07, .07, 40)
for lo, c in [(True, "#B42318"), (False, "#2F5BD3")]:
    for i in np.where((n < 30) == lo)[0]:
        y0 = (1 if lo else 0) * 2.4; ax.plot([q[i], e[i]], [y0 + 1, y0 + rs[i]], color=c, lw=.9, alpha=.6); ax.scatter([q[i]], [y0 + 1], s=18, color=c, zorder=4); ax.scatter([e[i]], [y0 + rs[i]], s=18, color="#16171B", zorder=4)
ax.axvline(mi, color="#8A92A6", lw=1, zorder=0); ax.set_yticks([0, 1, 2.4, 3.4]); ax.set_yticklabels(["borrowed", "own share", "borrowed", "own share"], fontsize=10); ax.set_ylim(-.35, 4.15); ax.set_xlabel("share who came back", fontsize=11)
ax.text(.0, 3.68, "8 to 29 patients", color="#B42318", fontsize=10.5); ax.text(.0, 1.3, "150 to 499 patients", color="#2F5BD3", fontsize=10.5)
```

How strong should t be? If the wards really differ much, the data speaks for a small t. If they are nearly equal, for a large t. We try several values and keep the one under which all 40 counts together are the most probable. SciPy's `betabinom` gives the probability of a count when the rate itself comes from a beta distribution.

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

The program finds a strength of 100 patients. That is the value we used to invent the wards, but the program did not know it.

- In the **small** wards, the own share misses by 6.3 points. The borrowed estimate misses by 3.1, about the same as simply using the overall share.
- In the **large** wards, the borrowed estimate is the best of the three.

This is one table, so we repeated it with 200 others. Small wards: 6.2 for the own share, 2.6 for the overall share, 2.4 borrowed. Large wards: 1.5, 2.6 and 1.3.

!def Empirical Bayes | A Bayesian analysis in which the prior is estimated from the data of all groups, and then used for each single group.

---
**When may groups share a prior?** Ask: before you see the numbers, do you know a reason why this group should be different? If not, the groups can share. If you do know one, use it. An intensive care ward does not belong into the same pool as an eye clinic. Make two pools, or put the reason into the model as a column.

Three limits:

- A special ward that is really excellent, but small, is pulled to the middle as well. Look at its interval, and collect more cases.
- Empirical Bayes takes the prior as known. With only a few groups, say five, this makes the intervals too narrow. A full **hierarchical model** gives the middle and the strength a prior of their own.
- A borrowed estimate is right for a decision about many groups. It is not a verdict on one team.

!real Insurance | An insurer can set the price for a small company from two sources: its own few claims and the claims of similar companies. The more years of its own data exist, the more they count.

?check | Ward A has 1 return among 10 patients, ward B has 40 among 400. Both have a share of 0.10, and all wards together 0.20. The strength of the prior is 40. Which estimate is higher? | Ward A, because with 10 patients it is pulled more to 0.20 | Ward B, because it has more returns | Both are 0.10, because the shares are equal | Both are 0.20 | 0 | Ward A: (10 × 0.10 + 40 × 0.20) ÷ 50 = 0.18. Ward B: (400 × 0.10 + 40 × 0.20) ÷ 440 = 0.11.

!key Let the evidence decide the weight | Report the posterior mean with a credible interval. Test a prior by the data it expects. For many small groups, learn the prior from all groups and pull each one towards the middle, the small ones the most.

---
drill | estimate

=== linear | A line that knows its limits
Least squares gives one line. But with few rows, many lines fit almost as well. **Bayesian linear regression** keeps all of them, each with its probability.

Begin with one weight: y = w × x plus noise. A delivery takes w extra minutes for each extra kilometre. The prior for w is a normal curve with mean 0 and τ = 1, and the noise has σ = 2.

It is easiest to count **information**: 1 ÷ variance. A sharp curve has much information, a flat one has little. When you multiply two normal curves, their information adds up. (Many books call it precision. It has nothing to do with the precision of lesson 4.)

!formula Posterior of one weight | `information = Σx² ÷ σ² + 1 ÷ τ²`, `mean = (Σxy ÷ σ²) ÷ information`, `sd = 1 ÷ √information`. Here Σx² and Σxy are sums over the rows, σ is the standard deviation of the noise, and τ is the standard deviation of the prior, which has mean 0.

```anim One weight from three deliveries
x = np.array([1., 2, 3]); y = np.array([3., 3, 8])
F("Three deliveries: extra kilometres x and extra minutes y.", P("x", x), P("y", y))
F("The data's information about w is the sum of x² divided by σ²: 14 / 4 = 3.5.", T("(1 + 4 + 9) / 4"), P("x * x", x * x, hl=np.ones(3, bool)), O("→"), P("from the data", 3.5, mark=True))
F("The prior brings 1 / τ² = 1. Together that is 4.5.", T("3.5 + 1"), P("data", 3.5), O("+"), P("prior", 1.0), O("="), P("information", 4.5, mark=True))
F("The sum of x × y is 33. Divide by σ² = 4 and then by the information.", T("33 / 4 / 4.5"), P("x * y", x * y, hl=np.ones(3, bool)), O("→"), P("mean of w", 1.833, mark=True))
F("Least squares says 33 / 14 = 2.357. The prior has 1 of 4.5 parts of the weight and pulls it towards 0.", T("(3.5 * 2.357 + 1 * 0) / 4.5"), P("least squares", 2.357), O("→"), P("posterior mean", 1.833, mark=True))
F("The standard deviation is 1 / √4.5 = 0.47. So w lies between about 0.9 and 2.8.", T("1.833 ± 1.96 * 0.471"), P("low", 0.91), P("high", 2.76))
```

The mean of 1.833 is the same number as the ridge weight in the last topic. New here is the 0.47: the model also tells you **how sure it is**.

?check | The data brings an information of 24 about a weight, and the prior brings 1. What is the posterior standard deviation? | 0.04 | 0.20 | 5 | 25 | 1 | The information is 25 in total. The standard deviation is 1 ÷ √25 = 0.2.

---
With several weights, the information is a matrix. The idea stays the same: data plus prior.

!formula Bayesian linear regression | `C = (XᵀX ÷ σ² + D)⁻¹` and `m = C × Xᵀy ÷ σ²`. Here X is the table with a column of ones for the intercept, y the outcome, σ the standard deviation of the noise, D a diagonal matrix with 1 ÷ τ² for each weight, C the posterior covariance of the weights (their variances stand on the diagonal), and m their posterior means. The priors have mean 0.

An energy adviser has only 12 flats. She expects about 900 euros of heating cost for a flat of 80 square metres, so she subtracts 900 from y. For this base cost the prior is very wide (τ = 1,000), because the data should decide it. For the effect of 20 square metres more it is τ = 100.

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

The two answers are close, because 12 flats already say much more than this weak prior. The gain is the "± 24": the effect of 20 square metres is not simply 147 euros, but plausibly between about 100 and 194.

Without scaling, one τ for all columns makes no sense. A weight per square metre and a weight per room have different units. **Centre and scale the columns first**, as for ridge.

?check | Why does she subtract 900 euros from the costs before the calculation? | The prior mean of the base weight is 0, so 0 should stand for a reasonable cost | Costs must be small numbers | It removes the noise from the data | Otherwise the matrix has no inverse | 0 | The prior says "around 0". After subtracting 900 this means "around 900 euros", which is what she really believes.

---
Now predict. There are two different questions, and they need two different ranges.

1. **What do flats of this size cost on average?** Only the line is uncertain.
2. **What will this one flat cost?** The line is uncertain, and each flat has its own noise.

!formula Two uncertainties | `sd of the line = √(xᵀ C x)` and `sd of a new case = √(xᵀ C x + σ²)`. Here x is the row of the new case with its leading 1, C is the posterior covariance of the weights, and σ is the standard deviation of the noise. The variances add up, because the noise of a new case has nothing to do with the old rows.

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

The range of the line contains only 54% of the new flats. That is not a mistake: it was never made for single flats. The range for a new case contains 95%, as promised.

```figure Close to the data the line is sure, far away it is not
rng = np.random.default_rng(3); s = rng.uniform(40, 120, 12); y = 200 + 9 * s + rng.normal(0, 80, 12); X = np.c_[np.ones(12), (s - 80) / 20]; C = np.linalg.inv(X.T @ X / 6400 + np.diag([1e-6, 1e-4])); m = C @ (X.T @ (y - 900)) / 6400
g = np.linspace(20, 200, 200); Z = np.c_[np.ones(200), (g - 80) / 20]; f = 900 + Z @ m; l = np.sqrt((Z @ C * Z).sum(1)); c = np.sqrt(l ** 2 + 6400)
fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax.fill_between(g, f - 1.96 * c, f + 1.96 * c, color="#EAF0FF"); ax.fill_between(g, f - 1.96 * l, f + 1.96 * l, color="#2F5BD3", alpha=.35); ax.plot(g, f, color="#2F5BD3", lw=2.2); ax.scatter(s, y, color="#16171B", s=26, zorder=4)
ax.set_xlabel("size of the flat (m²)", fontsize=11); ax.set_ylabel("heating cost (euros)", fontsize=11); ax.set_xlim(20, 200); ax.text(24, 1700, "light: 95% range for one new flat\ndark: 95% range for the line", fontsize=10, va="center"); ax.text(196, 420, "no data beyond 120 m²", fontsize=9.5, color="#5b6272", ha="right")
```

At 80 square metres, almost all the uncertainty is noise. More flats would hardly help the prediction for one flat. At 200 square metres, most of it comes from the line, and larger flats in the data would help a lot.

!warn The range believes in the line | At 200 m² the range is wide, but it still assumes that the cost goes up in a straight line. If large flats have better insulation, the truth can lie far outside. A posterior measures the uncertainty **inside** the model, not the error of choosing a wrong one.

?check | A model of delivery times is trained on 1 million rows. The noise has a standard deviation of 6 minutes. About how wide is the 95% range for one new delivery? | Almost 0, because the line is now known exactly | ± 6 minutes | ± 0.012 minutes, which is 1.96 × 6 ÷ √1,000,000 | ± 12 minutes | 3 | The line is almost certain, but the noise of a single delivery stays. 1.96 × 6 is about 12 minutes.

---
At work you do not know σ and τ. scikit-learn's `BayesianRidge` estimates both from the training rows: it chooses the values under which the observed outcomes are the most probable. So it needs no cross-validation for the penalty.

!warn Three meanings of alpha | In `Ridge`, `alpha` is the penalty. In a fitted `BayesianRidge`, `alpha_` is 1 ÷ variance of the noise, and `lambda_` is 1 ÷ variance of the weights. The penalty of ridge is then `lambda_ ÷ alpha_`. In a Gaussian process (next topic), `alpha` is the variance of the noise.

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

Ridge and `BayesianRidge` predict equally well. That is normal, because both are the same line with almost the same penalty. What you get in addition is `return_std=True`: a range for each field, and it holds for 94% of the new fields.

So use Bayesian regression when you need the **ranges**, when you have few rows, or when you have real earlier knowledge. With a million rows and no need for ranges, ridge gives the same line with less work. For ranges without a normal noise assumption, use the conformal ranges of lesson 15.

!real Farming | A farm adviser can use the lower end of the range, not the mean, to decide how much of the harvest may be sold before it is on the truck.

?check | BayesianRidge and Ridge have the same test error. What is a good reason to prefer BayesianRidge here? | It finds curves that ridge cannot find | It needs no scaling of the columns | It gives each prediction a range | It is always faster | 2 | Both models are lines with a penalty. The Bayesian one also returns a standard deviation for each prediction.

!key Information adds up | Posterior information = data information + prior information. The line and a single new case need different ranges. The range is only as good as the assumption of a straight line and normal noise.

---
drill | linear

=== process | Gaussian processes
A line is too simple for many jobs. The effect of a medicine rises and falls, and an office uses energy both on cold and on hot days. A **Gaussian process** puts a prior on whole curves. You used a small one in lesson 13 to guess the error of untested settings.

The idea is one sentence: **places that are close together have similar values.** A function called the kernel says how similar.

!formula The RBF kernel | `K(x, x′) = h² × exp(−(x − x′)² ÷ (2ℓ²))`. Here x and x′ are two places, h is the height (the typical size of the curve around its mean level), and ℓ is the length (how far you must go before the curve may change much). At distance 0 the value is h², and far away it is 0.

In lesson 9, a kernel measured the similarity of two rows for an SVM. Here the same formula has one more meaning: it is the **covariance** of the curve at two places.

Start with a single known point. The height is 2, the length 1 and the noise σ = 0.5.

```anim One known point, two questions
F("At hour 2 we measured an effect of 4 above the usual level. What do we expect at hour 3?", P("hour", 2), P("effect", 4.0))
F("The covariance of hour 2 with itself is 2² = 4. The measurement has noise, so add 0.25.", T("4 + 0.5 ** 2"), P("K + noise", 4.25, hl=True))
F("The covariance of hours 3 and 2 is 4 × exp(−0.5) = 2.43.", T("4 * exp(-(3 - 2) ** 2 / 2)"), P("K(3, 2)", 2.43, hl=True))
F("Divide them. This is how much the known point counts at hour 3.", T("2.43 / 4.25"), P("weight", 0.57, hl=True), O("× 4 ="), P("mean at hour 3", 2.28, mark=True))
F("The variance was 4 before. The known point removes a part of it. The standard deviation falls from 2 to 1.62.", T("4 - 0.57 * 2.43 = 2.61"), P("sd before", 2.0), O("→"), P("sd at hour 3", 1.62, mark=True))
F("At hour 6 the covariance is almost 0. The known point says nothing: mean 0 and sd 2, as before the data.", T("4 * exp(-8) = 0.001"), P("mean at hour 6", 0.0), P("sd at hour 6", 2.0, hl=True))
```

!def Gaussian process | A probability distribution over functions in which the values at any finite set of places have a joint normal distribution. It is given by a mean function and a covariance function, the kernel.

?check | A Gaussian process with mean level 0 and height 2 has data only between hour 0 and hour 5. The length is 1. What does it predict for hour 50? | The value of the last known point | The continuation of the last upward or downward trend | An error message, because hour 50 is outside the data | A mean of 0 with a standard deviation of 2 | 3 | Far from all data every covariance is almost 0. Only the prior is left: the mean level and the height.

---
With several points, the numbers become matrices, but the recipe is the same.

!formula Gaussian process prediction | `mean = kᵀ (K + σ²I)⁻¹ y` and `variance = h² − kᵀ (K + σ²I)⁻¹ k`. Here y are the measured values minus the mean level, K holds the kernel for each pair of known places, σ² is the variance of the noise, I is the identity matrix (ones on the diagonal), and k holds the kernel between the new place and each known place. This is the variance of the **curve**; for a new measurement, add σ².

Why the inverse matrix? Two known points that lie close together tell almost the same story. The inverse takes this overlap away, so that they do not count twice.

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

The calculation by hand and scikit-learn agree.

- **At hour 2** there is a measurement, so the sd is small. The mean is 3.76, not 4, because the measurement has noise.
- **At hour 3**, the two neighbours count with 0.65 and 0.49. Hour 1 gets a negative weight, because its story is already contained in hour 2.
- **At hour 9** nothing is known: mean 0, sd 2.

Look at the formula of the variance: y does not appear. The uncertainty depends only on **where** you measured, not on what you found. So you can plan the next measurement before you have any result.

?check | You may take one more blood sample to learn an effect curve. The sd of the Gaussian process is 0.5 at hour 2, 1.2 at hour 3 and 1.6 at hour 5. Which hour teaches you the most about its own value? | Hour 5 | Hour 2 | Hour 3, because it lies in the middle | It cannot be said before the result is known | 0 | The sd is largest at hour 5. It depends only on the places of the measurements, so you know it in advance.

---
The length and the noise do the work of the penalty in ridge or the depth of a tree: they set the **capacity** (lesson 6). How do you choose them?

```figure The length decides how freely the curve bends
rng = np.random.default_rng(2); x = rng.uniform(0, 20, 30); y = 6 * np.sin(x / 2) + rng.normal(0, 1.5, 30); g = np.linspace(0, 20, 300); ker = lambda p, q, L: 16 * np.exp(-(p[:, None] - q[None, :]) ** 2 / (2 * L ** 2))
fig, ax = plt.subplots(3, 1, figsize=(5.8, 5.6), sharex=True, sharey=True, gridspec_kw=dict(hspace=.38))
for a, L, t in zip(ax, [.2, 2, 15], ["length 0.2: too short, it follows the noise", "length 2: it follows the pattern", "length 15: too long, it misses the waves"]):
    k = ker(g, x, L); w = np.linalg.solve(ker(x, x, L) + 2.25 * np.eye(30), k.T).T; m = w @ y; s = np.sqrt(np.maximum(16 - (w * k).sum(1), 0)); a.fill_between(g, m - 1.96 * s, m + 1.96 * s, color="#EAF0FF"); a.plot(g, 6 * np.sin(g / 2), color="#8A92A6", lw=1.4, ls="--"); a.plot(g, m, color="#2F5BD3", lw=2); a.scatter(x, y, s=16, color="#16171B", zorder=4); a.set_title(t, fontsize=10.5, loc="left"); a.set_ylim(-11, 11); a.set_yticks([-8, 0, 8])
ax[2].set_xlabel("hour", fontsize=11); ax[0].set_ylabel("effect", fontsize=10.5); ax[1].set_ylabel("effect", fontsize=10.5); ax[2].set_ylabel("effect", fontsize=10.5)
```

The dashed line is the truth, the blue line the mean, and the shaded area the 95% range of the curve. With length 15 the range is narrow **and** wrong: a bad setting makes the model sure of a mistake.

Never choose the length by the error on the training rows, which is lowest for the shortest one. Use the **evidence** instead.

!def Evidence (marginal likelihood) | The probability of the observed data under the prior, averaged over all functions (or parameter values) that the prior allows. It is used to compare settings such as the length and the noise.

Why does it not prefer the most flexible model? A flexible prior allows very many curves, so it gives each single one only little probability. A stiff prior gives much probability to few curves, but the data may not be among them. The highest evidence lies between the two.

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

The training error falls all the way to the shortest length. The evidence is highest at length 2, and so is the quality on new rows. It is used as a logarithm, so higher (less negative) is better. scikit-learn searches for the height, length and noise with the highest evidence when you call `fit`. The evidence can have several peaks, so set `n_restarts_optimizer` to try more than one start.

?check | A fitted Gaussian process has a training error near 0, wild curves between the points, and a large error on new rows. Which change fits best? | A shorter length | A higher height with no noise | More restarts with the same kernel and no noise part | A longer length, or a noise part in the kernel | 3 | The curve follows the noise. A longer length makes it smoother, and a noise part tells it that the points are not exact.

---
An office wants to predict its daily energy use from the outdoor temperature. It has 60 days. `WhiteKernel` is the noise part, and `normalize_y=True` centres and scales the outcome, so that far from the data the model returns to the **mean of the training days** and not to 0. We compare with simple models first.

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

The straight line is hardly better than the mean, because the use is high on both sides. A curve with x² gets most of the way: 6.49. The Gaussian process reaches 5.34, close to the noise of 5, and its ranges hold for 94% of the new days. A person who knows that heating starts below 16 degrees and cooling above 22 can build a line with two bends. It reaches 5.17. **Good knowledge beats a flexible model**, and it is easier to explain.

**What does it cost?** A Gaussian process keeps all training rows. The matrix has n × n numbers, and solving it takes time in proportion to n³. Ten times more rows need 100 times the memory and about 1,000 times the time. For 10,000 rows the matrix alone takes 800 MB.

| Use a Gaussian process when | Use something else when |
|---|---|
| you have tens to a few thousand rows | you have tens of thousands of rows: boosting |
| you have few numeric columns, scaled | you have many columns or categories: boosting, ridge |
| each measurement is expensive and you plan the next one | you only need the mean and speed |
| the curve is smooth | there are jumps and sharp rules: trees |

!real Water and soil | An environment office can measure a pollutant at 80 wells and draw a map of the mean and of the sd. In the earth sciences this method is called kriging. New wells go where the sd is high.

!key Near places, similar values | The kernel says how much two places share. The mean is a weighted sum of the known values, and the sd grows with the distance from the data. Choose the length by the evidence, compare with a simple curve, and watch the cost of n³.

---
drill | process

=== decide | From a posterior to a decision
A posterior is not a decision yet. You also need the **costs**.

A clinic sends a reminder letter. With the old letter, 30 of 200 patients missed their appointment. A test of a new letter gave 4 of 50. Changing the system costs 6,000 euros. A missed appointment costs 25 euros, and there are 20,000 appointments a year.

With a posterior you can draw many possible worlds, calculate the gain in each one, and look at all of them.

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

"Better" and "it pays" are two different questions: 0.88 and 0.83. The last two lines are the **expected losses**. If the clinic changes, it loses 2,600 euros on average over all possible worlds (0 where the change was right). If it stays, it loses 25,200. So change.

!def Expected loss | The average loss of an action over the posterior distribution of the unknown quantities. The Bayesian choice is the action with the lowest expected loss.

The 2,600 euros have a second use: a perfect answer to the question "does it pay?" would save only that much on average. So a longer test should not cost more than this. Data Science lesson 21 explains this as the value of information.

This is a finished sentence for the manager: *"On the data so far, the new letter pays for itself with a chance of 83%. We expect a gain of about 22,600 euros in the first year. There is a 5% risk of losing more than 19,500 euros."*

?check | A new checkout page is better with a chance of 70%. If it is better, the shop gains 1,000 euros. If it is worse, the shop loses 4,000 euros. Which action has the lower expected loss? | Change, because 70% is more than 50% | Stay with the old page | Both are equal | It cannot be decided below 95% | 1 | Changing loses 0.3 × 4,000 = 1,200 on average, and staying loses 0.7 × 1,000 = 700. The costs decide, not only the chance.

---
What if you can act and learn at the same time? A shop has three offers for its home page. Showing a bad offer costs sales, but showing only the leader teaches nothing about the others. Data Science lesson 20 introduced **Thompson sampling** for this:

1. For each option, draw one value from its posterior.
2. Take the option with the highest draw.
3. Add the result to this option's posterior, and repeat.

Why does it work? An option is chosen as often as it is probable that it is the best one. Unsure options get chances, clear losers do not. Here we measure what this is worth. The real success rates are 10%, 14% and 20%, and 300 invented shops have 1,000 visitors each. "Lost sales" compares with a shop that shows the best offer from the first visitor on.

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

The method "best so far" tests each offer ten times and then always shows the leader. It is good on average, but it can stay with a poor offer for ever: in the worst shop it lost 99 sales. Thompson sampling loses less on average, and its worst case is better too.

!warn Not for every choice | Thompson sampling needs quick results, and rates that do not change over time. It also gives people different treatment by chance. For medical treatments this needs a study plan and an ethics committee, not a loop on a website.

?check | Offer A has 90 sales from 1,000 views, offer B has 1 sale from 10 views. The means are close. What will Thompson sampling do next? | Show only A, because it has more sales | Show only B, because its share is higher | Show both, and B's share of the views then depends on its results | Show both equally often for ever | 2 | B's posterior is wide, so its draws are sometimes very high and sometimes very low. Each view makes it narrower, and then the better offer wins more often.

---
Until now every posterior had a formula or fitted on a grid. That is rare. A model with 20 unknown numbers and 100 grid values for each needs 100²⁰ points. The sum in Bayes' rule cannot be calculated any more.

But you do not need the sum. You need **draws** from the posterior. A method of 1953, the **Metropolis algorithm**, gets them with a clever walk:

1. Stand at some value. Propose a new value near it.
2. If the new value has a higher score (prior × likelihood), go there.
3. If the score is lower, go there only sometimes: with the probability new score ÷ old score.
4. Write down where you stand now, also if you did not move. Repeat thousands of times.

!formula Metropolis rule | `chance to move = min(1, score(new) ÷ score(old))`. Here score is prior × likelihood, without dividing by the sum, and the proposal is symmetric: a step from old to new is as probable as the step back. The unknown sum would stand above and below the line, so it cancels out.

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

?check | The walk stands at a value with score 0.08. The proposal has score 0.02. What happens? | It always stays, because the score is lower | It moves with a chance of 25% and stays with 75% | It moves with a chance of 2% | It always moves, because each proposal must be tried | 1 | The chance is 0.02 ÷ 0.08 = 0.25. If it stays, the old value is written down once more.

---
The next program walks on the posterior of the shop, whose exact answer we know. The start, 0.9, is bad on purpose. The first 1,000 steps are the way from the bad start, so we drop them. This part is called **warm-up**.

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

Only the step size changes:

- **Too small** (0.005): almost every step is accepted, but the walk is so slow that 10,000 steps do not cover the curve. The mean is wrong.
- **Good** (0.2): mean and sd are right.
- **Too large** (3): 96% of the proposals are refused, and the walk stands still most of the time. The answer is close here, but it rests on only a few hundred different values.

Neighbouring draws are similar, so 9,000 draws are worth fewer independent ones. This number is the **effective sample size**. In real work the exact answer is unknown. So start several chains at different places, and compare them. **R-hat** compares the spread between the chains with the spread inside them. It should be close to 1; the Stan manual names 1.01 as a limit.

?check | Four chains give means of 0.31, 0.32, 0.31 and 0.47 for the same share, and R-hat is 1.4. What do you do? | Average the four means and report 0.35 | Drop the fourth chain, because it disagrees with the majority | Report the first chain, since the order of the chains matters | Do not use the draws; run longer and check the model | 3 | The chains have not found the same distribution. Dropping the chain that disagrees hides the problem.

---
**Which method for which job?** Take the first line that fits.

| Situation | Method | Cost |
|---|---|---|
| shares, counts, one common prior | beta formula | nothing |
| a line with normal noise | closed form, `BayesianRidge` | a small matrix |
| one or two unknown numbers | grid | 100 to 10,000 points |
| a smooth curve, few rows | Gaussian process | grows with n³ |
| many unknown numbers, groups in groups | MCMC with a tool | minutes to hours |

Do not write your own sampler for real work. Tools such as **PyMC** (Python) and **Stan** (its own language, used from Python or R) use a stronger walk that follows the slope of the score, called NUTS, and they report R-hat and the effective sample size. **ArviZ** draws the checks, and **Bambi** writes common models in one line on top of PyMC. In December 2026 the PyMC home page shows version 6.3.2, and the Stan manual version 2.40. These tools are not in the browser, so run them on your own computer.

**When is it not worth it?** If you have much data, a simple question and no need for a range, the posterior mean and the classic estimate are almost equal. Then keep the classic one. The Bayesian way pays with small groups, expensive data, real earlier knowledge, and decisions with unequal costs.

After the fit, always do one last check: draw new data from the **posterior** and compare it with the real data. If the real table has 10 empty days in a month and the simulated ones never have more than 2, the model is wrong, although R-hat is perfect.

!real Shops | A shop with many small branches can draw next week's sales of a product from the posterior and order the amount that gives the lowest expected loss from empty shelves and thrown-away food.

!key Average the loss over the posterior | Choose the action with the lowest expected loss. Thompson sampling learns while it acts. If there is no formula, walk with MCMC, use several chains, and do not trust draws that have not mixed.

---
drill | decide

=== mistakes | Mistakes to watch for
- **Ranking groups of very different size by their raw share.** Small groups win and lose by luck. Use borrowed estimates and ranges.
- **Choosing the prior after seeing the result.** Write it down first, and test it with a prior predictive check.
- **Calling Beta(1, 1) neutral without a check.** It expects rates of 80% as often as rates of 5%.
- **Using the range of the line for a single case.** Add the variance of the noise.
- **Trusting a Gaussian process far from the data.** It returns to its mean level, and the range is right only if the kernel fits.
- **Choosing the action by "better with more than 50%" alone.** Compare the expected losses.
- **Using MCMC draws from one chain without a check.** Start several chains, and look at R-hat and the effective sample size.

=== summary | Summary
| Idea | Remember |
|---|---|
| posterior | prior × likelihood ÷ sum |
| beta and yes/no data | Beta(a + s, b + n − s) |
| posterior mean | a weighted average of prior mean and share |
| MAP and ridge | alpha = σ² ÷ τ² |
| borrowed estimate | (n × share + t × middle) ÷ (n + t) |
| Bayesian regression | information of the data + information of the prior |
| new case | variance of the line + variance of the noise |
| Gaussian process | near places have similar values; cost n³ |
| decision | lowest expected loss |
| Metropolis | move with chance min(1, new score ÷ old score) |

**Interview questions.** *What is the difference between a confidence and a credible interval?* A 95% confidence interval comes from a procedure that contains the real value in 95% of repeated studies. A credible interval contains the value with 95% probability, given the model and the prior. *When does the prior matter?* With few cases. It counts like a + b cases and fades as data arrives. *What has ridge to do with Bayes?* It is the MAP estimate with a normal prior around 0, and alpha is σ² ÷ τ². *How do you compare 200 shops with few sales each?* I learn a common prior and pull each shop towards the middle, the small ones the most. *Why are Gaussian processes slow with much data?* They solve a system with one row and column for each training row, so the time grows with n³. *What does R-hat tell you?* Whether several chains agree. Far above 1, the draws cannot be used. *Is a Bayesian model safe from overfitting?* No. A wrong model or a careless prior gives a posterior that is sure and wrong, so I still test on new data.

---
**Exam practice.** Write first, then open the model answer.

?write | Define prior, likelihood and posterior, and say how they are connected. (short) | The prior gives the probabilities of the possible values before the data. The likelihood is the probability of the observed data for each possible value. The posterior gives the probabilities after the data. It is prior × likelihood, divided by the sum of these products over all values.

?write | The prior for a defect rate is Beta(2, 18). A sample shows 6 defects in 60 parts. Give the posterior, its mean, and the weight of the prior in this mean. (short) | The posterior is Beta(2 + 6, 18 + 54) = Beta(8, 72). Its mean is 8 ÷ 80 = 0.10. The prior counts like 20 cases, so its weight is 20 ÷ 80 = 25%. Both the prior mean and the share are 0.10, so the mean does not move, but the curve becomes narrower.

?write | For y = w × x with σ = 3 and prior sd τ = 1, the data gives Σx² = 27 and Σxy = 54. Calculate the posterior mean and sd of w, and the alpha of the ridge regression with the same result. (short) | Information: 27 ÷ 9 + 1 ÷ 1 = 4. Mean: (54 ÷ 9) ÷ 4 = 1.5. Sd: 1 ÷ √4 = 0.5. Alpha = 9 ÷ 1 = 9. Check: 54 ÷ (27 + 9) = 1.5. Least squares would give 2.

?write | A Gaussian process has height 1, length 2 and almost no noise. One point is known: the value 3 at place 0. Give the mean and the sd at place 2. (short) | The kernel is exp(−2² ÷ (2 × 2²)) = exp(−0.5) = 0.607. The mean is 0.607 × 3 = 1.82. The variance is 1 − 0.607² = 0.632, so the sd is 0.80.

?write | A school authority wants to rank 150 schools by the share of pupils who pass an exam. The schools have between 6 and 400 pupils. Explain the problem with the raw ranking, and describe a Bayesian solution with its limits. (long) | In a small school one pupil changes the share by many points, so luck puts small schools at the top and at the bottom. Solution: assume that the real rates of all schools come from one common beta distribution. Estimate its middle and its strength from all 150 schools. The posterior mean of each school is a weighted average of its own share and the middle, with weights equal to its number of pupils and the strength. Small schools move far, large ones hardly. Report a credible interval for each school, not only a rank, and check the estimates against next year's results and against simple rules. Limits: schools must be comparable. If special schools or selected pupils are known, use separate pools or put this into the model. A small school that is really excellent looks more average than it is. And the prior is treated as known, so the intervals are a little too narrow.

?write | A company tests a new packing machine. Describe how you go from the test data to a decision with a posterior, and explain when you would need MCMC. (long) | First write down the model and the prior of the defect rate for both machines, with reasons, and make a prior predictive check. Update each prior with the counts of the test: add the defects to a and the good parts to b. Then draw many pairs of rates from the two posteriors. For each pair calculate the yearly gain: parts × cost of a defect × difference of the rates − cost of the machine. Average the losses of both actions over the draws, and choose the action with the lower expected loss. Report the chance that the machine pays, the mean gain and a bad case, for example the lowest 5%. If the difference is unclear and a wrong choice is expensive, a longer test may be worth its cost. Here the posterior has a formula, so MCMC is not needed. It is needed when the model has many unknown numbers, such as a rate for each factory, shift and product with common priors. Then use a tool, several chains, R-hat and the effective sample size.

---
**Sources and further reading.** The data and examples are our own.

- Andrew Gelman, John Carlin, Hal Stern, David Dunson, Aki Vehtari and Donald Rubin, *Bayesian Data Analysis*, third edition: [the authors' page](https://sites.stat.columbia.edu/gelman/book/). The standard textbook; the page offers a PDF for non-commercial use.
- Carl Edward Rasmussen and Christopher K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006, free to read: [gaussianprocess.org](https://gaussianprocess.org/gpml/chapters/). Chapter 2 has the formulas for the Bayesian line and the Gaussian process.
- scikit-learn developers, *Gaussian Processes*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/modules/gaussian_process.html). Kernels, noise, restarts and limits.
- scikit-learn developers, *Linear Models*, user guide, section 1.1.10: [scikit-learn.org](https://scikit-learn.org/1.6/modules/linear_model.html). `BayesianRidge` and its link to ridge.
- Daniel Russo, Benjamin Van Roy, Abbas Kazerouni, Ian Osband and Zheng Wen, *A Tutorial on Thompson Sampling*, 2017, last version 2020, free on arXiv: [arxiv.org](https://arxiv.org/abs/1707.02038). When it works, and when it does not.
- Stan Development Team, *Stan Reference Manual*, posterior analysis: [mc-stan.org](https://mc-stan.org/docs/reference-manual/analysis.html). Chains, R-hat and effective sample size.
- PyMC developers, home page: [pymc.io](https://www.pymc.io/index.html). The present version and the tools around it.

**A paper to read now.** Jonah Gabry, Daniel Simpson, Aki Vehtari, Michael Betancourt and Andrew Gelman, *Visualization in Bayesian workflow*, on arXiv since 2017, and later published in a journal: [arxiv.org](https://arxiv.org/abs/1709.01449). The arXiv version is free to read.

- **Why it matters:** it shows that a Bayesian analysis is a cycle of building, checking and improving, and that pictures help at each step.
- **Three words to know first:** a *prior predictive check* is the test from this lesson. A *trace plot* shows the visited values of a chain, step by step. A *posterior predictive check* compares new data from the fitted model with the real data.
- **How to read it:** read the abstract first, then look only at the pictures and their captions. For each picture, write down which question it answers. Then ask: which of these pictures would have found a mistake in my last project?

=== exam | Bayesian machine learning exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a decision helper for small wards
A hospital group wants to know which wards need a visit by a quality team. Many wards are small, so the raw ranking misleads. Write a helper that learns from all wards, gives each one an honest range, chooses the visits from the costs, and checks itself against two simple rules. Use NumPy and SciPy. It works in the same way for the return rates of shops.

**The data.** `yes` and `n` are lists or arrays with one entry for each ward: the number of patients with the event, and the number of patients. Wards are numbered 0, 1, 2 and so on. A ward may have `n = 0`. Do not round any result, except in the sentence of rule 6.

**The condition.** Wards in one table must be comparable: you know no reason, before you see the numbers, why one of them should be different. This is a planning tool, not a verdict on a team and not medical advice.

1. `fit_prior(yes, n)`: the common prior as a tuple `(a, b)`. The middle is (sum of `yes` + 0.5) ÷ (sum of `n` + 1), so it is never exactly 0 or 1. For each strength in the list `STRENGTHS` from the starter, take a = middle × strength and b = (1 − middle) × strength, and add up the log probabilities of all counts (`scipy.stats.betabinom`). Return the pair with the highest sum. If two strengths have the same sum, take the smaller strength. Raise a `ValueError` if a value is missing or negative, if a ward has more events than patients, or if fewer than 3 wards have `n` above 0.
2. `estimates(yes, n, prior, level=0.95)`: a list with a tuple `(mean, low, high)` for each ward: the posterior mean, and the credible interval that contains `level` of the probability, with equal parts left out below and above. A ward without patients gets the values of the prior.
3. `chance_above(yes, n, prior, limit)`: a NumPy array with the posterior probability, for each ward, that its real rate is above `limit`.
4. `visits(chances, visit_cost, miss_cost)`: a visit always costs `visit_cost`. If the rate of the ward is really above the limit, a visit saves `miss_cost`; if not, it saves nothing. Return the list of the ward numbers for which the visit has a **higher** expected saving than its cost, the highest chance first. Wards with equal chances keep the order of their numbers.
5. `compare(yes, n, new_yes, new_n)`: test three guesses for the next year. Learn only from `yes` and `n`. Return a dictionary with the keys `"own share"` (events ÷ patients of the ward), `"overall share"` (sum of `yes` ÷ sum of `n`, the same for all wards) and `"borrowed"` (the posterior means with the prior of `fit_prior`). A ward with `n = 0` gets the overall share as its own share. The value is the error: the square root of the weighted mean of (guess − new share)², where the weight of a ward is its `new_n`. Wards with `new_n = 0` do not count.
6. `report(errors, margin=0.02)`: one sentence from the dictionary of rule 5. The rival is the simple rule with the lower error; if both are equal, it is the overall share. If the borrowed error is below rival error × (1 − margin), return
   `"Use the borrowed estimates: error 0.0312 against 0.0350 for the own share."`
   Otherwise return
   `"Keep the own share: error 0.0350 against 0.0349 for the borrowed estimates."`
   Put in the name of the rival and the two errors with 4 decimals.

**Your own decision.** `limit` and `margin` are not given by any formula. Choose both for your table **before** you open the new year, and write one sentence with the reason for each. Think of this: when we invented 25 wards with exactly the same real rate, a margin of 0 recommended the borrowed estimates in 39% of 300 tables, a margin of 0.02 in 9%, and a margin of 0.05 in 1%. But a large margin also overlooks useful gains.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | wards
