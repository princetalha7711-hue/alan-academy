=== why | The score that promised twice too many
A hospital wants to know how many patients will come back within 30 days after they go home. Two suppliers offer a score between 0 and 1 and call it "the chance of coming back". The hospital tests both on 2,000 past patients.

```python
import numpy as np
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(15)
z = rng.normal(-1.6, 1.0, 2000)                       # how ill each patient is
back = (rng.random(2000) < 1 / (1 + np.exp(-z))).astype(int)
score_a = 1 / (1 + np.exp(-z))
score_b = 1 / (1 + np.exp(-(1.3 * z + 1.6)))          # same order, larger numbers
print("patients who came back:", back.sum())
for name, p in [("A", score_a), ("B", score_b)]:
    print(f"score {name}: AUC {roc_auc_score(back, p):.3f}   returns promised {p.sum():.0f}")
near = (score_b > 0.65) & (score_b < 0.75)
print(f"B says about 70% for {near.sum()} patients; {back[near].mean():.0%} of them came back")
```

The two scores have the same AUC (lesson 4), because they put the patients in the same order. But the hospital plans beds with the numbers. Score A promises 422 returns and 398 patients came back. Score B promises 839. Its "70%" really means 34%.

AUC cannot see this problem. Here you learn to see it, measure it and repair it, and to give honest ranges for numbers. All data is invented. The lesson teaches methods; it is not medical or financial advice.

!def Calibration | The agreement between predicted probabilities and real frequencies. A model is well calibrated if, among all cases that receive the probability p, a share p really has the outcome, for every value of p.

?check | Why do scores A and B have the same AUC? | They give each patient the same number | AUC looks only at the order of the cases, and the order is the same | Both are well calibrated | AUC is always about 0.75 on hospital data of this size | 1 | B is a rising function of A. It changes the size of every number but not who is ranked above whom.

=== meaning | What should 70% mean?
One patient comes back or does not, so a single "70%" can never be proved right or wrong. But you can take a **group** of cases that got about 70%, and count. If the number is honest, about 70 of every 100 had the outcome.

Here are ten days of an invented weather service that says only 20% or 80%:

```anim Is "80% rain" true? Count and see
p = np.array([.2, .2, .2, .2, .2]); a = np.array([1, 0, 0, 1, 0]); b = np.array([1, 1, 0, 1, 1])
F("Ten days: five with the forecast 20% and five with 80%. A 1 means that it rained.", T("sort the days into groups"), P("days with 20%", a), P("days with 80%", b))
F("In the first group it rained on 2 of 5 days: 40%. The forecast said 20%.", T("[1, 0, 0, 1, 0].mean()"), P("said", .2), P("real", a.mean(), hl=True))
F("In the second group it rained on 4 of 5 days: 80%. The forecast was right.", T("[1, 1, 0, 1, 1].mean()"), P("said", .8), P("real", b.mean(), mark=True))
F("The table of both groups is a calibration curve with two points.", T("said against real"), P("curve", pd.DataFrame({"said": [.2, .8], "real": [.4, .8], "days": [5, 5]}), hl=[(0, 1)], mark=[(1, 1)]))
F("But five days are very few. With a true 20%, two or more rainy days in five happen in 26% of cases.", T("1 - 0.8**5 - 5 * 0.2 * 0.8**4"), P("by luck", .26, hl=True))
```

So a difference between "said" and "real" can be luck. You need many cases in each group before you blame the model.

?check | A model gave 60% to one customer, and the customer did not buy. What does this show? | The model is wrong | The model is right, because a chance of 60% is still close to one half | Nothing about calibration; you need a group of similar scores | The threshold must be raised to 0.7 before further use | 2 | A 60% chance means that 40 in 100 do not buy. Only the share in a group can be compared with 60%.

---
Most models give a different number to every case. So we group similar numbers in **bins**. For each bin, compare the mean prediction with the share of cases that had the outcome.

```python
import numpy as np
from sklearn.calibration import calibration_curve
rng = np.random.default_rng(15)
z = rng.normal(-1.6, 1.0, 2000)
back = (rng.random(2000) < 1 / (1 + np.exp(-z))).astype(int)
p = 1 / (1 + np.exp(-(1.3 * z + 1.6)))                # score B
bins = np.minimum((p * 5).astype(int), 4)             # 0-0.2, 0.2-0.4, ... 0.8-1
print("bin   patients   said   real")
for k in range(5):
    m = bins == k
    print(f"{k}   {m.sum():8}   {p[m].mean():.3f}  {back[m].mean():.3f}")
real, said = calibration_curve(back, p, n_bins=5)
print("scikit-learn, real:", real.round(3))
```

In every bin the real share is far below the promised one. `calibration_curve` gives the same shares. Note that it returns the real shares **first**.

!def Calibration curve | A plot or table of the share of cases with the outcome (vertical) against the mean predicted probability (horizontal), one point for each bin of similar predictions. Another name is reliability diagram. A perfect model lies on the diagonal.

?check | In one bin the mean prediction is 0.45 and 90 of 300 cases had the outcome. What does the model do in this bin? | It promises too little | It is well calibrated | It ranks the cases in the wrong order | It promises too much | 3 | The real share is 90 / 300 = 0.30, which is below the promised 0.45.

---
```figure Three typical ways to miss the diagonal
g = np.linspace(.02, .98, 200); L = np.log(g / (1 - g)); s = lambda z: 1 / (1 + np.exp(-z)); fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for a, y, t in [(ax[0], s(L - 1.1), "Promises too much"), (ax[1], s(.4 * L), "Too extreme"), (ax[2], s(2.4 * L), "Too careful")]:
    a.plot([0, 1], [0, 1], color="#8A92A6", lw=1.2, ls="--"); a.plot(g, y, color="#2F5BD3", lw=2.6); a.set_title(t, fontsize=11); a.set_xlabel("said", fontsize=10); a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1]); a.set_aspect("equal")
ax[0].set_ylabel("real share", fontsize=10); ax[0].text(.05, .86, "honest\nline", fontsize=9, color="#5F6779"); ax[0].annotate("", (.72, .76), (.36, .9), arrowprops=dict(arrowstyle="->", color="#8A92A6")); fig.tight_layout()
```

Read the curve against the dashed line:

- **Below the line everywhere:** the model promises too much. Perhaps the outcome was more common in the training data than now.
- **Flatter than the line:** the model is **too extreme**. Its 95% is really about 75%, and its 5% is really about 25%. This is the usual result of overfitting.
- **Steeper than the line:** the model is **too careful**. Its 70% is really more than 85%.

Typical habits:

| Model | Habit | Why |
|---|---|---|
| logistic regression, little penalty | often good | trained on log loss; its mean prediction equals the training share |
| naive Bayes (lesson 8) | too extreme | it counts related columns as separate evidence |
| random forest (lesson 11) | often too careful near 0 and 1 | an average of trees is rarely exactly 0 or 1 |

These are habits, not laws, so always draw the curve for *your* model.

?check | A model says 0.95 for a group in which 80% have the outcome, and 0.05 for a group in which 20% have it. What is the diagnosis? | It is too extreme | It is too careful | It promises too much everywhere | It is well calibrated | 0 | Both numbers are too far from the middle: the high one is too high and the low one is too low.

---
Now three trained models. A shop wants the chance that a customer buys again. Four of the six columns nearly repeat each other, as in many real tables.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
def customers(n, seed):
    rng = np.random.default_rng(seed)
    u, v = rng.normal(size=n), rng.normal(size=n)
    copies = [u + rng.normal(0, 0.3, n) for _ in range(4)]
    X = np.column_stack(copies + [v, rng.normal(size=n)])
    return X, (rng.random(n) < 1 / (1 + np.exp(-(-0.8 + u + 0.8 * v)))).astype(int)
X, y = customers(1500, 1)
X_new, y_new = customers(6000, 2)
print("model                    under 10%: said, real     over 90%: said, real")
for name, m in [("logistic regression", LogisticRegression()), ("naive Bayes", GaussianNB()),
                ("forest, full trees", RandomForestClassifier(60, random_state=0))]:
    p = m.fit(X, y).predict_proba(X_new)[:, 1]
    lo, hi = p < 0.1, p > 0.9
    print(f"{name:20} {lo.sum():6}: {p[lo].mean():.2f}, {y_new[lo].mean():.2f}",
          f"        {hi.sum():6}: {p[hi].mean():.2f}, {y_new[hi].mean():.2f}")
```

Naive Bayes says "over 90%" for 970 customers, on average 96%. Only 68% of them buy. It counted the same evidence four times. The full-grown forest is too extreme as well, against its usual habit. Logistic regression is honest here, because the data has the shape that it expects.

!real Weather services | A weather service can check all its "30% rain" forecasts of the last years, because the outcome is known a day later. A bank waits months or years to see if a loan is repaid.

---
**Which bins?** Two choices are common.

- **Equal width:** 0 to 0.2, 0.2 to 0.4, and so on. Some bins can be almost empty.
- **Equal count:** each bin gets the same number of cases (`strategy="quantile"`).

The choice matters for rare outcomes. Here 5% of the parcels are damaged, and the model is perfect: we use the true chances.

```python
import numpy as np
rng = np.random.default_rng(2)
n = 1500
p = 1 / (1 + np.exp(-rng.normal(-3.2, 1, n)))         # the true chance of damage
y = (rng.random(n) < p).astype(int)
width = np.minimum((p * 5).astype(int), 4)
count = np.searchsorted(np.quantile(p, [0.2, 0.4, 0.6, 0.8]), p)
for name, bins in [("equal width", width), ("equal count", count)]:
    print(name)
    for k in np.unique(bins):
        m = bins == k
        said = p[m].mean()
        luck = 2 * np.sqrt(said * (1 - said) / m.sum())       # about 95% of lucky results
        print(f"  {m.sum():5} parcels   said {said:.3f}   real {y[m].mean():.3f} ",
              f" luck ± {luck:.3f}")
```

With equal width, one bin holds 1,453 of the 1,500 parcels. Another holds six, and there a perfect model looks terrible: 0.447 against 0.167. The last column shows that this can be luck.

!formula Room for luck in a bin | `luck = 2 × √(p × (1 − p) ÷ n)`. Here p is the mean prediction in the bin and n is the number of cases in it. If the model is honest, the real share lies within p ± luck in about 95% of the bins. It is too rough when n × p is below about 5.

!warn A curve without numbers | Never show a calibration curve without the number of cases in each bin. A dramatic last point can rest on five cases.

?check | A bin holds 400 cases with a mean prediction of 0.20. How much can the real share differ by luck (about 95%)? | ± 0.020 | ± 0.040 | ± 0.200, because the share can always fall to zero | ± 0.008 | 1 | √(0.2 × 0.8 ÷ 400) = 0.02, and twice this is 0.04.

!key Said against real | Put similar predictions in bins and compare the mean prediction with the real share. Show the number of cases. Below the diagonal means promised too much; a flat curve means too extreme.

---
drill | meaning

=== score | One number for the quality of a probability
A curve shows *where* a model is wrong. To compare models, you also want one number. The simplest is the squared error of the probabilities, the **Brier score**.

!formula Brier score | `Brier = average of (p − y)²`. Here p is the predicted probability and y is the real outcome, 1 or 0. The average runs over all cases. 0 is perfect and 1 is the worst possible.

A garage predicts which of five cars will fail their inspection: 0.9, 0.2, 0.6, 0.1 and 0.7. The first, the third and the fourth car fail.

The squared errors are 0.01, 0.04, 0.16, 0.81 and 0.49, so the Brier score is 1.51 ÷ 5 = 0.302.

Is this good? A **baseline** that gives every case the average share q has the Brier score q × (1 − q). With 3 failures in 5 cars this is 0.6 × 0.4 = 0.24, so the garage is worse than no model.

!formula Brier skill score | `skill = 1 − Brier ÷ (q × (1 − q))`. Here q is the share of cases with the outcome. 1 is perfect, 0 is as good as the baseline, and below 0 is worse than the baseline.

?check | An outcome happens in 10% of cases. A model has a Brier score of 0.09. How good is it? | Excellent, because 0.09 is close to zero | Bad, because a useful model needs a Brier score above 0.25 | As good as the baseline | Twice as good as the baseline | 2 | The baseline has 0.1 × 0.9 = 0.09. For rare outcomes even an empty model has a small Brier score, so always compare.

---
The Brier score and log loss (lesson 3) share a valuable property: **the honest probability gives the best expected score**.

```figure Brier score and log loss reward the honest number, the absolute error does not
q = .3; s = np.linspace(.01, .99, 400); fig, ax = plt.subplots(figsize=(5.8, 3.3)); A = q * (1 - s) + (1 - q) * s; B = q * (1 - s) ** 2 + (1 - q) * s ** 2; L = -(q * np.log(s) + (1 - q) * np.log(1 - s))
for y, c, n, x, h in [(L, "#16171B", "log loss", .6, 1.02), (B, "#2F5BD3", "Brier score", .72, .28), (A, "#B42318", "absolute error", .55, .62)]:
    ax.plot(s, y, color=c, lw=2.4); i = y.argmin(); ax.plot(s[i], y[i], "o", color=c, ms=8, zorder=5)
ax.text(.66, 1.0, "log loss", fontsize=10, color="#16171B", ha="right"); ax.text(.74, .29, "Brier score", fontsize=10, color="#2F5BD3"); ax.text(.03, .46, "absolute error", fontsize=10, color="#B42318")
ax.axvline(q, color="#8A92A6", lw=1.2, ls="--"); ax.text(.315, 1.32, "true chance: 0.3", fontsize=10, color="#5F6779"); ax.set_ylim(0, 1.5); ax.set_xlabel("probability that you say", fontsize=10); ax.set_ylabel("expected score", fontsize=10); ax.set_title("The dots mark the best answer for each score", fontsize=11, loc="left")
```

A score with this property is called **proper**. The absolute error is not proper: with a true chance of 30%, it is best to say 0. Accuracy fails too: it cannot tell 51% from 99%.

!def Proper scoring rule | A score for probability forecasts whose expected value is best when the forecaster states the true probability. The Brier score and log loss are proper; accuracy is not.

Log loss punishes confident errors harder. Say 0.001 for something that then happens: the Brier score adds 0.998, log loss adds 6.9.

---
A low Brier score has two sources: honest numbers, or a good separation of the cases. Put cases with the same prediction in one group. Then the score splits into three parts:

!formula Parts of the Brier score | `Brier = reliability − resolution + uncertainty`. Each group has a prediction p and a real share r, and q is the share in all cases. Reliability is the average of (p − r)² and resolution the average of (r − q)², both weighted by group size. Uncertainty is q × (1 − q).

Reliability is the calibration error, so small is good. Resolution says how much the groups differ from the average, so large is good. Uncertainty belongs to the data. Here are the ten rain days again:

```anim The Brier score in three parts
F("Two groups of five days. Said 20%, real 40%. Said 80%, real 80%. In total it rained on 6 of 10 days.", T("q = 0.6"), P("groups", pd.DataFrame({"said": [.2, .8], "real": [.4, .8]})))
F("Reliability: how far is said from real? (0.2 − 0.4)² = 0.04 and 0. The mean is 0.02.", T("(0.04 + 0) / 2"), P("reliability", .02, hl=True))
F("Resolution: how far are the groups from 0.6? (0.4 − 0.6)² and (0.8 − 0.6)², both 0.04.", T("(0.04 + 0.04) / 2"), P("resolution", .04, mark=True))
F("Uncertainty: the baseline score 0.6 × 0.4.", T("0.6 * 0.4"), P("uncertainty", .24))
F("Put them together: 0.02 − 0.04 + 0.24 = 0.22. The ten squared errors have the same mean.", T("reliability - resolution + uncertainty"), P("Brier", .22, hl=True))
F("If the first group had said 40%, the reliability would be 0 and the Brier score 0.20.", T("0 - 0.04 + 0.24"), P("after repair", .20, mark=True))
```

So a **better Brier score does not prove better calibration**. Repair changes the first part. Better features and models change the second.

?check | Model A: reliability 0.030, resolution 0.080. Model B: reliability 0.001, resolution 0.020. Uncertainty is 0.25 for both. Which statement is right? | A has the better Brier score, although B is better calibrated | B has the better Brier score | Both have the same Brier score | Neither can be repaired | 0 | A: 0.030 − 0.080 + 0.25 = 0.200. B: 0.001 − 0.020 + 0.25 = 0.231. After calibration, A would improve further.

---
A popular number for calibration alone is the **expected calibration error**, ECE.

!formula Expected calibration error | `ECE = Σ (n_b ÷ n) × abs(real_b − said_b)`. The sum runs over the bins b. n_b is the number of cases in the bin, n the number of all cases, said_b the mean prediction and real_b the share of the outcome in the bin.

It is easy to explain, but it has three traps. Here is a perfect model again, and a useless one:

```python
import numpy as np
def ece(p, y, bins):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return abs(np.bincount(b, weights=p - y, minlength=bins)).sum() / len(p)
rng = np.random.default_rng(0)
print("a perfect model, mean ECE of 100 samples")
for n in [200, 2000, 20000]:
    row = []
    for bins in [5, 10, 50]:
        values = []
        for _ in range(100):
            p = rng.beta(2, 5, n)
            values.append(ece(p, (rng.random(n) < p).astype(int), bins))
        row.append(f"{bins} bins: {np.mean(values):.3f}")
    print(f"  {n:6} cases   ", "   ".join(row))
p = rng.beta(2, 5, 20000)
y = (rng.random(20000) < p).astype(int)
same = np.full(20000, y.mean())
for name, s in [("true chances:    ", p), ("the same for all:", same)]:
    print(name, f"ECE {ece(s, y, 10):.3f}   Brier {((s - y) ** 2).mean():.3f}")
```

1. **Small samples look bad.** With 200 cases and 10 bins, a perfect model gets a mean ECE of 0.062, only from luck.
2. **The number depends on the bins.** With 50 bins it is twice as large. Compare ECE values only with the same bins and the same number of cases.
3. **An empty model gets a perfect ECE.** If everybody receives the average share, the ECE is 0.

Predictions that lie far from the average, close to 0 or 1, are called **sharp**. The goal is: *as sharp as possible, but honest*.

!warn Do not tune on ECE | Choose a model with a proper score. Use the curve and the ECE only to understand the result.

?check | Team A reports an ECE of 0.03 with 5 bins, team B reports 0.05 with 20 bins. Whose model is better calibrated? | Team A's, because its error is smaller | Team B's | They are equal | You cannot say from these numbers | 3 | More bins give a larger ECE even for the same model. Compute both with the same bins and the same cases.

---
A second way uses no bins at all. Recall the **log odds** of lesson 3: log(p ÷ (1 − p)). Take the log odds of the predictions as the only feature, and fit a logistic regression to the real outcomes. For an honest model the weight, called the **calibration slope**, is 1.

For the general level, compare totals: the **ratio** of the expected number of events (the sum of the predictions) to the real number. It should be about 1.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
def log_odds(p): return np.log(p / (1 - p))
def sigmoid(z): return 1 / (1 + np.exp(-z))
rng = np.random.default_rng(8)
p = sigmoid(rng.normal(-1, 1.2, 5000))                # the true chances of 5,000 loans
late = (rng.random(5000) < p).astype(int)
models = {"honest": p,
          "promises too much": sigmoid(log_odds(p) + 0.8),
          "too extreme": sigmoid(2.5 * log_odds(p)),
          "too careful": sigmoid(0.4 * log_odds(p) - 0.5)}
for name, s in models.items():
    fit = LogisticRegression(penalty=None).fit(log_odds(s).reshape(-1, 1), late)
    ratio = s.sum() / late.sum()
    print(f"{name:18} slope {fit.coef_[0, 0]:.2f}   expected / real {ratio:.2f}")
```

Look at the last line: the total is about right, but the slope is wrong. One number is never enough. With only a few hundred cases, trust them more than a curve with many bins.

?check | A model has an expected / real ratio of 1.00 and a slope of 0.4. What do you conclude? | It is well calibrated, because the totals agree | The average is right, but high chances are too high and low chances too low | It promises too much for all cases | The slope proves that the model puts the cases in the wrong order | 1 | Errors at both ends cancel in the total. The slope shows them.

!key Judge a probability | Use a proper score, Brier or log loss, next to its baseline to choose a model. Use the curve, the slope and the expected / real ratio to see what is wrong. ECE depends on bins and sample size.

---
drill | score

=== fix | Repair the numbers, keep the model
A model that ranks well but gives wrong numbers does not need to be trained again. Learn a **translation** from the old number to an honest one: "0.96 really means 0.68". This is **recalibration**.

The most important rule: learn the translation on cases that the model did **not** see in training. On its training rows a model looks better than it is. So you need three separate parts: **training** rows for the model, **calibration** rows for the translation, and **test** rows to measure the final probabilities, once.

---
**Method 1: Platt scaling.** Assume that the translation has the shape of a sigmoid. Then only two numbers must be learned.

!formula Platt scaling | `new p = 1 ÷ (1 + e^−(a + b × s))`. Here s is the output of the model: the score of an SVM, or the log odds of its probability. a moves all chances up or down. b makes them more careful (b below 1) or more extreme (b above 1). Both are chosen to make the log loss on the calibration rows as small as possible.

This is a logistic regression with one feature. **Newton's method** uses the slope *and* the bend of the loss, so a few steps are enough:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(3)
truth = 1 / (1 + np.exp(-rng.normal(-0.5, 1, 1000)))
fails = (rng.random(1000) < truth).astype(int)        # does the pump fail?
said = 1 / (1 + np.exp(-(2.5 * np.log(truth / (1 - truth)) + 0.5)))     # too extreme
s = np.log(said / (1 - said))
X = np.column_stack([np.ones(1000), s])
w = np.zeros(2)                                        # a and b
for step in range(8):
    p = 1 / (1 + np.exp(-X @ w))
    slope = X.T @ (p - fails)                          # the gradient of lesson 3
    bend = (X * (p * (1 - p))[:, None]).T @ X
    w -= np.linalg.solve(bend, slope)
print("by hand:       a %.3f  b %.3f" % tuple(w))
m = LogisticRegression(penalty=None).fit(s.reshape(-1, 1), fails)
print("scikit-learn:  a %.3f  b %.3f" % (m.intercept_[0], m.coef_[0, 0]))
new = 1 / (1 + np.exp(-X @ w))
for v in [0.05, 0.5, 0.95]:
    z = np.log(v / (1 - v))
    print(f"the model says {v:.2f}  ->  corrected {1 / (1 + np.exp(-(w[0] + w[1] * z))):.2f}")
for name, p in [("before", said), ("after ", new)]:
    print(f"Brier score {name} {((p - fails) ** 2).mean():.3f}")
```

The model was made too extreme by a factor of 2.5, so the ideal b is 1 ÷ 2.5 = 0.4. We found 0.346 from 1,000 rows. The scores here come from the calibration rows; a fair test needs new ones.

?check | Platt scaling on the log odds finds a = 0 and b = 0.5. What does it do to the chance 0.9? | It leaves it unchanged | It raises it, because every chance is multiplied | It lowers it, to about 0.75 | It turns it into 0.45, half of the old chance | 2 | The log odds of 0.9 are 2.2. Half of this is 1.1, and the sigmoid of 1.1 is 0.75.

---
**Method 2: isotonic regression.** Assume only one thing: a higher score must never mean a lower chance. Then find the rising staircase with the smallest squared error. Sort the cases by score. Whenever a step goes down, merge the two neighbours into one block with their average. The method is called **pool adjacent violators**.

```anim Building the staircase
F("Eight bank customers, sorted by the score of a fraud model. A 1 is a real fraud.", T("sort by score"), P("score", np.array([.1, .2, .3, .4])), P("fraud", np.array([0, 1, 0, 0])), P("score", np.array([.5, .6, .7, .9])), P("fraud", np.array([1, 0, 1, 1])))
F("Start with one block for each customer. At first the values are 0, 1, 0, 0. After the 1 the staircase goes down: not allowed.", T("0, 1, 0, 0, 1, 0, 1, 1"), P("blocks", np.array([0, 1, 0, 0]), hl=np.array([0, 1, 1, 0], bool)))
F("Merge the 1 and the 0: average 0.5. The next 0 is lower again, so merge it too: 1 fraud in 3.", T("(1 + 0 + 0) / 3"), P("blocks", np.array([0, .333, .333, .333]), mark=np.array([0, 1, 1, 1], bool)))
F("Next come 1 and 0. Merge them: 0.5. This is above 0.333, so it may stay.", T("(1 + 0) / 2"), P("blocks", np.array([0, .333, .333, .333, .5, .5]), mark=np.array([0, 0, 0, 0, 1, 1], bool)))
F("The last two are both frauds: value 1. The staircase is finished.", T("0 → 0.333 → 0.5 → 1"), P("first four", np.array([0, .333, .333, .333])), P("last four", np.array([.5, .5, 1, 1])))
F("A new customer with score 0.55 lies between two cases of the 0.5 block, so the corrected chance is 0.5.", T("score 0.55"), P("corrected", .5, mark=True))
```

The last block says 100%, from only two customers. **A 0 or a 1 from isotonic regression means "no counter-example in this block", not certainty.**

!def Isotonic regression | Fitting the non-decreasing function with the smallest sum of squared errors to data sorted by one feature. The result is a staircase. In calibration it turns scores into probabilities.

?check | The sorted outcomes are 0, 0, 1, 0, 1. What does pool adjacent violators give? | 0, 0, 1, 0, 1 | 0, 0, 0.5, 0.5, 1 | 0.4, 0.4, 0.4, 0.4, 0.4 | 0, 0, 0, 1, 1 | 1 | Only one step goes down: from 1 to 0. These two become a block with the average 0.5.

---
Which method is better? It depends on the shape of the error and the number of calibration rows. In the first problem below, the model is too extreme, which is a sigmoid shape. In the second, the true chance rises and then stays flat, which no sigmoid can follow.

```python
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
def log_odds(p): return np.log(p / (1 - p)).reshape(-1, 1)
shapes = {"too extreme": lambda s: 1 / (1 + np.exp(-(0.4 * np.log(s / (1 - s)) - 0.3))),
          "flat top": lambda s: np.minimum(1.6 * s, 0.45) + 0.02}
rng = np.random.default_rng(4)
new = rng.beta(1.5, 2, 5000).clip(0.001, 0.999)       # what the model says for new cases
print("mean error of the corrected chance     Platt  isotonic")
for name, true in shapes.items():
    for n in [100, 1000, 5000]:
        miss = []
        for _ in range(20):
            s = rng.beta(1.5, 2, n).clip(0.001, 0.999)                  # calibration rows
            y = (rng.random(n) < true(s)).astype(int)
            platt = LogisticRegression(penalty=None).fit(log_odds(s), y)
            steps = IsotonicRegression(out_of_bounds="clip").fit(s, y)
            guesses = platt.predict_proba(log_odds(new))[:, 1], steps.predict(new)
            miss.append([abs(g - true(new)).mean() for g in guesses])
        a, b = np.mean(miss, axis=0)
        print(f"  {name:12} {n:5} rows             {a:.3f}    {b:.3f}")
```

If the shape is right, Platt wins at every size. If it is wrong, more rows hardly help Platt, but isotonic regression keeps improving.

| | Platt scaling | Isotonic regression |
|---|---|---|
| assumes | a sigmoid shape | only that the order is right |
| calibration rows | works with a few hundred | better with 1,000 or more |
| order | stays the same | ties appear; AUC can change a little |
| danger | the wrong shape | overfitting; values of exactly 0 and 1 |

For rare outcomes, count the cases in the **smaller** class: 1,000 rows with 1% positives give only 10.

?check | You have 150 calibration rows and the model is too extreme on both sides. What is a good first choice? | Isotonic regression, because it makes fewer assumptions | Platt scaling | No calibration is possible | Isotonic regression on the training rows | 1 | With few rows, two parameters are safer than a free staircase, and the sigmoid has the right shape for this error.

---
In scikit-learn, `CalibratedClassifierCV` works like cross-validation. For each fold it trains the model on the other folds and learns a translation on the fold. At the end it averages the pairs. To keep a model that is already trained, wrap it in `FrozenEstimator`. Then only the translation is learned.

```python
import numpy as np
from sklearn.calibration import CalibratedClassifierCV as Calib       # a shorter name
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
def customers(n, seed):
    rng = np.random.default_rng(seed)
    u, v = rng.normal(size=n), rng.normal(size=n)
    copies = [u + rng.normal(0, 0.3, n) for _ in range(4)]
    X = np.column_stack(copies + [v, rng.normal(size=n)])
    return X, (rng.random(n) < 1 / (1 + np.exp(-(-0.8 + u + 0.8 * v)))).astype(int)
X, y = customers(1500, 1)                              # training
X_cal, y_cal = customers(1000, 3)                      # calibration
X_te, y_te = customers(6000, 9)                        # test
forest = RandomForestClassifier(60, random_state=0).fit(X, y)
fixed = FrozenEstimator(forest)
versions = {
    "no model, average share": None,
    "forest, not corrected": forest,
    "sigmoid, 1,000 new rows": Calib(fixed, method="sigmoid").fit(X_cal, y_cal),
    "isotonic, 1,000 new rows": Calib(fixed, method="isotonic").fit(X_cal, y_cal),
    "sigmoid, training rows": Calib(fixed, method="sigmoid").fit(X, y),
    "sigmoid, cv=5, no new rows": Calib(
        RandomForestClassifier(60, random_state=0), method="sigmoid", cv=5).fit(X, y)}
for name, m in versions.items():
    p = np.full(len(y_te), y.mean()) if m is None else m.predict_proba(X_te)[:, 1]
    print(f"{name:27} Brier {brier_score_loss(y_te, p):.3f}  log loss {log_loss(y_te, p):.3f}",
          f" AUC {roc_auc_score(y_te, p):.3f}")
```

Look at the log loss. Without correction, the forest is hardly better than the average share, 0.636 against 0.656, because a few errors are extremely confident. The correction brings it down to 0.572. But correction on the **training rows** makes the forest worse than no model at all: the Brier score rises to 0.249, and the baseline has 0.231. The forest had seen the answers, so the translation learned to trust it.

!warn Calibrating on the training rows | The program gives no error message. Only new rows show the damage.

For a model without `decision_function`, such as a forest, scikit-learn 1.6 puts its sigmoid on the probability itself, not on the log odds. So its result differs a little from our version.

?check | A colleague writes `CalibratedClassifierCV(FrozenEstimator(model)).fit(X_train, y_train)`, where the model was trained on the same rows. What is wrong? | Nothing, this is the recommended way | FrozenEstimator trains the model a second time | The method "sigmoid" is missing | The translation is learned from rows that the model has already seen | 3 | A frozen model needs calibration rows of its own. With an untrained model and cv=5, the class makes the splits itself.

---
```figure Before and after: the forest on 6,000 test customers
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
def cu(n, k):
    r = np.random.default_rng(k); u, v = r.normal(size=n), r.normal(size=n); X = np.column_stack([u + r.normal(0, .3, n) for _ in range(4)] + [v, r.normal(size=n)]); return X, (r.random(n) < 1 / (1 + np.exp(-(-.8 + u + .8 * v)))).astype(int)
X, y = cu(1500, 1); C, c = cu(1000, 3); T, t = cu(6000, 9); f = RandomForestClassifier(60, random_state=0).fit(X, y); g = CalibratedClassifierCV(FrozenEstimator(f), method="sigmoid").fit(C, c)
fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
for j, (m, n, k) in enumerate([(f, "Before: too extreme", "#B42318"), (g, "After: the extreme ends are repaired", "#1F8A4F")]):
    p = m.predict_proba(T)[:, 1]; r, s = calibration_curve(t, p, n_bins=10, strategy="quantile"); ax[0, j].plot([0, 1], [0, 1], color="#8A92A6", ls="--", lw=1.2); ax[0, j].plot(s, r, "o-", color=k, lw=2.2, ms=5); ax[0, j].set_title(n, fontsize=11); ax[0, j].set_ylim(-.02, 1.02); ax[1, j].hist(p, bins=25, range=(0, 1), color="#B9BDC7"); ax[1, j].set_xlabel("predicted chance", fontsize=10); ax[1, j].set_ylim(0, 1000)
ax[0, 0].set_ylabel("real share", fontsize=10); ax[1, 0].set_ylabel("customers", fontsize=10); ax[0, 1].set_yticklabels([]); ax[1, 1].set_yticklabels([]); fig.tight_layout()
```

The largest gap falls from 0.11 to 0.08. In the upper half the model now promises a little too little: Platt scaling is not perfect here. The histograms show the price: after the correction the numbers are less sharp, and no chance above about 80% is left. Recalibration cannot add knowledge. If the ranking is bad, you need better features or a better model.

This lesson treats yes/no outcomes. With several classes, calibrate each class against all the others in the same way, and then divide the chances by their sum, so that they add up to 1.

!key Repair on rows kept apart | Learn the translation on rows that the model has not seen. Platt scaling for few rows and sigmoid-shaped errors, isotonic regression for a thousand rows or more. Measure on a third set of rows.

---
drill | fix

=== interval | Honest ranges for numbers
A removal company tells a customer: "Your move takes 5 hours." To plan its vans it needs a **range**: "between 4 and 7 hours, and we are right in 80% of cases". This is calibration again: a range that promises 80% must contain the real value in 80% of cases. That share is the **coverage**.

!def Prediction interval | A range that should contain the outcome of one new case with a stated probability, such as 80%.

!def Coverage | The share of cases whose real value lies inside its prediction interval. For an honest 80% interval it is about 0.80 on new cases.

Data Science lesson 11 assumes normal errors that are equally wide everywhere. The methods here need neither assumption.

---
**Idea 1: predict the edges.** For an 80% range you want a lower edge with 10% of the cases below it, and an upper edge with 90% below it. These are **quantiles**. The **quantile loss** (repeated from lesson 12) teaches a model to find them, because it makes one direction of error more expensive:

!formula Quantile loss | `loss = q × (y − f)` if the real value y is above the prediction f, and `(1 − q) × (f − y)` if it is below. Here q is the quantile, between 0 and 1. The smallest average loss belongs to the value with a share q of the cases below it. Another name is pinball loss.

```anim Why the 0.8 loss climbs to the upper edge
Y = np.array([3, 4, 4, 5, 6, 6, 7, 8, 12]); L = lambda f, v: np.where(v > f, .8 * (v - f), .2 * (f - v)); M = lambda f: L(f, Y).mean().round(2)
F("Nine moves took 3 to 12 hours. We look for one number: the 0.8 quantile.", T("q = 0.8"), P("hours", Y[:5]), P("hours", Y[5:]))
F("Try 5 hours. Five moves took longer. Each missing hour costs 0.8.", T("0.8 * (y - 5)"), P("longer moves", Y[4:], hl=np.ones(5, bool)), O("→"), P("cost", L(5, Y[4:]).round(1), hl=np.ones(5, bool)))
F("Three moves were shorter. Each extra hour costs only 0.2.", T("0.2 * (5 - y)"), P("shorter moves", Y[:3]), O("→"), P("cost", L(5, Y[:3]).round(1)))
F("The mean loss of the answer 5 is 1.33.", T("loss.mean()"), P("mean loss at 5", M(5), hl=True))
F("Try 8 hours. Only one move is longer. The mean loss falls to 0.82.", T("f = 8"), P("5 hours", M(5)), P("8 hours", M(8), mark=True))
F("Try 12 hours. No move is longer, but we pay for much empty time: 1.18. So 8 wins.", T("f = 12"), P("5 hours", M(5)), P("8 hours", M(8), mark=True), P("12 hours", M(12)))
```

?check | A baker loses much more when bread runs out than when some is left over. Which quantile of the demand should the forecast aim for? | 0.5, the median | A high one such as 0.9 | A low one such as 0.1 | The mean, which treats both kinds of error equally | 1 | With q = 0.9 a forecast that is too low costs nine times as much as one that is too high, so the forecast moves up.

---
`HistGradientBoostingRegressor(loss="quantile", quantile=0.9)` (lesson 12) learns such an edge. The company has 600 past moves with the size of the flat and whether there is a lift. Without a lift, moves take longer and vary more.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
def moves(n, seed):
    rng = np.random.default_rng(seed)
    size, no_lift = rng.uniform(20, 90, n), rng.integers(0, 2, n)
    typical = 2 + 0.04 * (size - 20) + 2 * no_lift
    hours = typical * np.exp(rng.normal(0, 0.25 + 0.35 * no_lift, n))
    return np.column_stack([size, no_lift]), hours.round(1)
X, y = moves(600, 1)
X_new, y_new = moves(5000, 3)
low, high = [HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=0)
             .fit(X, y) for q in (0.1, 0.9)]
for name, A, b in [("training moves", X, y), ("new moves     ", X_new, y_new)]:
    lo, hi = low.predict(A), high.predict(A)
    print(f"{name}: coverage {((b >= lo) & (b <= hi)).mean():.2f},",
          f"mean width {(hi - lo).mean():.1f} hours")
```

We asked for 80% and got 70% on new moves. The edges were fitted to the training rows, so they lie too close to them: overfitting again. The remedy is the same as before: rows kept apart.

?check | Two quantile models for 5% and 95% are trained. What coverage should you expect on new cases? | Exactly 90% | Exactly 95%, the level of the upper model | Often less than 90%, so measure it on new rows | More than 90%, because new cases are easier | 2 | Learned edges fit the training rows too closely. The promise must be checked on rows the models have not seen.

---
**Idea 2: split conformal prediction.** It turns any model into honest ranges, with one short rule:

1. Train a model on one part of the data.
2. For the n calibration rows, calculate the misses: abs(real − predicted).
3. Sort the misses. Take the one at position k, and call it the **margin**.
4. The range for a new case is: prediction ± margin.

!formula Position of the margin | `k = (n + 1) × (1 − miss rate)`, rounded **up** to a whole number. Here n is the number of calibration rows, and the miss rate is the share of cases that may fall outside, for example 0.2 for an 80% range. If k is larger than n, there are too few rows and the range has no limit.

```anim An honest range from nine past moves
m = np.array([.3, 1.1, .6, 2.4, .2, .9, 1.6]); m2 = np.array([.7, 4.0]); a = np.sort(np.r_[m, m2])
F("Nine calibration moves. For each one: by how many hours did the model miss?", T("abs(real - predicted)"), P("misses", m), P("misses", m2))
F("Sort the nine misses.", T("np.sort(misses)"), P("sorted 1 to 6", a[:6]), P("7 to 9", a[6:]))
F("We want 80%. The position is (9 + 1) × 0.8 = 8.", T("k = ceil(10 * 0.8)"), P("k", 8, hl=True))
F("The 8th smallest miss is 2.4 hours. This is the margin.", T("sorted_misses[8 - 1]"), P("7 to 9", a[6:], hl=np.array([0, 1, 0], bool)), O("→"), P("margin", 2.4, mark=True))
F("The model says 5 hours for a new move. The range is 2.6 to 7.4 hours.", T("5 ± 2.4"), P("from", 2.6, mark=True), P("to", 7.4, mark=True))
```

Why does it work? Think of the new move as a tenth one. If it comes from the same source, its miss is equally likely to take each of the 10 places in the order. So the chance that it lands at place 8 or lower is 8 in 10. The model may even be bad: then the range is honest but wide.

The one condition is that calibration rows and new cases are **exchangeable**: their order carries no information, as with random draws from one source. A trend over time breaks this.

!def Split conformal prediction | A method that builds prediction intervals from the sorted errors of a trained model on calibration rows kept apart. If calibration and new cases are exchangeable, the intervals cover the real value at least with the promised probability, on average over many cases.

?check | You have 19 calibration misses and want a 90% range. Which miss is the margin? | The 17th smallest | The 19th smallest, the safest one | The mean of the misses | The 18th smallest | 3 | (19 + 1) × 0.9 = 18.

---
First we use one fixed margin. Then we join the two ideas: take the learned edges, and move them by the conformal rule. The miss of a case is then its distance outside the learned range (negative if it is inside). This is **conformalised quantile regression**.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
def moves(n, seed):
    rng = np.random.default_rng(seed)
    size, no_lift = rng.uniform(20, 90, n), rng.integers(0, 2, n)
    typical = 2 + 0.04 * (size - 20) + 2 * no_lift
    hours = typical * np.exp(rng.normal(0, 0.25 + 0.35 * no_lift, n))
    return np.column_stack([size, no_lift]), hours.round(1)
X, y = moves(600, 1)
X_cal, y_cal = moves(500, 2)
X_new, y_new = moves(5000, 3)
def margin(misses, coverage):
    k = int(np.ceil(round((len(misses) + 1) * coverage, 9)))
    return np.sort(misses)[k - 1] if k <= len(misses) else np.inf
def report(name, lo, hi):
    inside = (y_new >= lo) & (y_new <= hi)
    print(name, "coverage %.2f" % inside.mean())
    for lift, g in [("lift   ", X_new[:, 1] == 0), ("no lift", X_new[:, 1] == 1)]:
        width = (hi - lo)[g].mean()
        print(f"   {lift}: coverage {inside[g].mean():.2f}, width {width:.1f} hours")

mean = HistGradientBoostingRegressor(random_state=0).fit(X, y)
m = margin(abs(y_cal - mean.predict(X_cal)), 0.8)
report("one fixed margin:", mean.predict(X_new) - m, mean.predict(X_new) + m)

low, high = [HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=0)
             .fit(X, y) for q in (0.1, 0.9)]
m = margin(np.maximum(low.predict(X_cal) - y_cal, y_cal - high.predict(X_cal)), 0.8)
report("learned edges, corrected:", low.predict(X_new) - m, high.predict(X_new) + m)
```

Both methods keep the promise of about 80% **in total**. But the fixed margin gives everybody the same width: far too wide with a lift, and only 63% coverage without one. The learned edges are narrow for easy moves and wide for difficult ones. Their coverage is 0.85 with a lift and 0.75 without: much closer than 0.99 and 0.63, but still not 0.80 in each group.

```figure Both ranges cover 80%, but only one of them adapts
from sklearn.ensemble import HistGradientBoostingRegressor as H
def mv(n, k):
    r = np.random.default_rng(k); s, e = r.uniform(20, 90, n), r.integers(0, 2, n); return np.column_stack([s, e]), ((2 + .04 * (s - 20) + 2 * e) * np.exp(r.normal(0, .25 + .35 * e, n))).round(1)
X, y = mv(600, 1); C, c = mv(500, 2); N, v = mv(700, 3); M = lambda a: np.sort(a)[int(np.ceil(501 * .8)) - 1]; f = H(random_state=0).fit(X, y); a, b = [H(loss="quantile", quantile=q, random_state=0).fit(X, y) for q in (.1, .9)]
k1 = M(abs(c - f.predict(C))); k2 = M(np.maximum(a.predict(C) - c, c - b.predict(C))); g = np.linspace(20, 90, 200); fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8), sharex=True, sharey=True)
for i, e in enumerate((0, 1)):
    G = np.column_stack([g, np.full(200, e)]); q = N[:, 1] == e
    for j, (lo, hi, col) in enumerate([(f.predict(G) - k1, f.predict(G) + k1, "#8A92A6"), (a.predict(G) - k2, b.predict(G) + k2, "#2F5BD3")]):
        ax[i, j].fill_between(g, lo, hi, color=col, alpha=.28, lw=0); ax[i, j].plot(g, lo, color=col, lw=1); ax[i, j].plot(g, hi, color=col, lw=1); ax[i, j].scatter(N[q, 0], v[q], s=5, color="#16171B", alpha=.55, lw=0); ax[i, j].text(22, 16.8, ["with a lift", "no lift"][i], fontsize=10.5, va="top")
ax[0, 0].set_ylim(-2, 18); ax[0, 0].set_title("one fixed margin", fontsize=11); ax[0, 1].set_title("learned edges, corrected", fontsize=11)
for z in ax[1]: z.set_xlabel("size (m²)", fontsize=10)
for z in ax[:, 0]: z.set_ylabel("hours", fontsize=10)
fig.tight_layout()
```

The dots are 700 new moves; a few very long ones lie above the picture.

!warn 80% in total is not 80% for each group | Measure the coverage for each important group, or calculate one margin for each group from its own calibration rows.

?check | A fixed conformal margin covers 90% of all parcels, but only 70% of parcels to islands. What is a sensible repair? | A separate margin from the island calibration rows | A larger training set with parcels from the towns | Nothing, because the total is right | Remove the islands from the report | 0 | The promise holds on average only. With enough island rows, their own margin gives them their own 90%.

---
How many calibration rows do you need? The 80% is an average over many calibration sets. *Your* set can be lucky or unlucky, so we repeat the draw 2,000 times.

```python
import numpy as np
rng = np.random.default_rng(6)
for n in [20, 100, 1000]:
    k = int(np.ceil(round((n + 1) * 0.8, 9)))
    real = []
    for _ in range(2000):
        misses = np.sort(rng.random(n))        # here a margin m covers exactly the share m
        real.append(misses[k - 1])
    a, b = np.quantile(real, [0.05, 0.95])
    print(f"{n:5} calibration rows: mean {np.mean(real):.3f},",
          f"90% of the sets give a true coverage from {a:.2f} to {b:.2f}")
```

With 20 rows, a set that promises 80% can easily deliver 65% or 93%. With 1,000 rows it is between 78% and 82%. A few hundred rows are a sensible minimum at work.

!real Hospitals and beds | A hospital can predict the length of a stay with a range, for example "3 to 8 days, 80%". It must check the ranges for each ward, and again after every change in treatment.

!key Ranges that keep their promise | Coverage is the calibration of ranges. Sort the misses on rows kept apart and take the one at position (n + 1) × coverage, rounded up. Check the coverage for each group, not only in total.

---
drill | interval

=== use | From honest numbers to decisions
When does calibration matter? Ask what the number is used for.

| Use | Needs good ranking | Needs honest numbers |
|---|---|---|
| "Visit the 50 riskiest pumps" | yes | no |
| "Act if the chance is above 20%" | yes | yes |
| "How many returns will we have?" | no | yes |
| "Tell the customer the chance" | yes | yes |

A water company pays 100 euros for checking a pump and 500 euros for a failure without a check. The rule of lesson 4 says: check a pump if its chance is above 100 ÷ 500 = 0.2.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(12)
def pumps(n):
    z = rng.normal(-2.2, 1.1, n)
    fails = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return 1 / (1 + np.exp(-(1.5 * z + 2.2))), fails         # the score promises too much
s_cal, y_cal = pumps(1500)
s, y = pumps(4000)
def log_odds(p): return np.log(p / (1 - p)).reshape(-1, 1)
platt = LogisticRegression(penalty=None).fit(log_odds(s_cal), y_cal)
honest = platt.predict_proba(log_odds(s))[:, 1]

def cost(check): return 100 * check.sum() + 500 * y[~check].sum()
print("check nobody:           ", cost(np.zeros(len(y), bool)))
print("check everybody:        ", cost(np.ones(len(y), bool)))
for name, p in [("old score", s), ("corrected score", honest)]:
    act = p > 0.2
    print(f"{name:16} above 0.2: ", cost(act), f"  ({act.sum()} checks)")
    top = np.zeros(len(y), bool)
    top[np.argsort(-p, kind="stable")[:500]] = True
    print(f"{name:16} top 500:   ", cost(top))
```

With the threshold, the old score orders 2,276 checks. This costs 265,600 euros, slightly more than checking nobody. The corrected score costs 214,200 euros with 852 checks. With a fixed capacity of 500 checks, both scores choose the same pumps.

You could also keep the old numbers and choose a new threshold on validation data (lesson 4). But when the price of a check changes, a tuned threshold must be tuned again. An honest probability needs only a new division.

?check | A call centre can phone exactly 200 customers a day. It chooses the 200 with the highest scores. What does Platt scaling change? | The calls reach fewer people who would have left | More customers are phoned | The chosen customers change completely | Nothing in the list of chosen customers | 3 | Platt scaling with a positive b keeps the order, so the top 200 stay the same. The list needs ranking, not honest numbers.

---
**Calibration ages.** A model learns how common the outcome was in its training data. If this changes, the numbers become wrong, even if the ranking stays good. So watch the ratio expected ÷ real each month.

```python
import numpy as np
def sigmoid(z): return 1 / (1 + np.exp(-z))
rng = np.random.default_rng(21)
months, data = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"], {}
for i, m in enumerate(months):
    z = rng.normal(-1.5, 1, 1500)
    real_z = z + (0.7 if i >= 3 else 0)               # a new courier starts in April
    data[m] = z, (rng.random(1500) < sigmoid(real_z)).astype(int)
def show(m, shift=0.0):
    z, late = data[m]
    p = sigmoid(z + shift)
    luck = 2 * np.sqrt((p * (1 - p)).sum())
    flag = "  <- outside" if abs(late.sum() - p.sum()) > luck else ""
    print(f"{m}: expected {p.sum():.0f} ± {luck:.0f}, real {late.sum()}{flag}")
for m in months[:5]: show(m)

z, late = data["May"]                                  # find the shift on the last full month
lo, hi = -3.0, 3.0
for _ in range(40):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if sigmoid(z + mid).sum() < late.sum() else (lo, mid)
print("shift of the log odds:", round(mid, 2))
show("Jun", mid)
```

From April on, more parcels are late than expected, far outside the range of luck. The smallest repair adds one constant to all log odds, so that the total fits. We found it on May and tested it on June.

!formula Repair of the level | `new log odds = old log odds + d`. Here d is the one constant for which the sum of the new probabilities equals the real number of events on the recent rows. It is positive if the model promised too little.

If the slope is wrong too, use Platt scaling. If the ranking has become worse as well, train the model again.

!def Calibration drift | The loss of calibration over time, because the share of the outcome or its relation to the features changes after the model was trained.

---
**Calibration for each group.** A model can be honest in total and wrong for every group, because opposite errors cancel.

```python
import numpy as np
rng = np.random.default_rng(5)
n = 4000
rural = rng.random(n) < 0.5
z = rng.normal(-1, 0.8, n)
truth = 1 / (1 + np.exp(-(z + np.where(rural, 0.6, -0.6))))  # "rural" is not a feature
y = (rng.random(n) < truth).astype(int)
p = 1 / (1 + np.exp(-0.96 * z - 0.03))
bins = np.searchsorted(np.quantile(p, [0.25, 0.5, 0.75]), p)
print("quarter   said   real: all    town   country")
for k in range(4):
    m = bins == k
    town, country = y[m & ~rural].mean(), y[m & rural].mean()
    print(f"{k + 1}        {p[m].mean():.2f}   {y[m].mean():9.2f} {town:7.2f} {country:6.2f}")
for name, g in [("all", rural >= 0), ("town", ~rural), ("country", rural)]:
    print(f"expected / real, {name:8}: {p[g].sum() / y[g].sum():.2f}")
```

```figure Honest in total, wrong for each half
rng = np.random.default_rng(5); n = 4000; ru = rng.random(n) < .5; z = rng.normal(-1, .8, n); y = (rng.random(n) < 1 / (1 + np.exp(-(z + np.where(ru, .6, -.6))))).astype(int); p = 1 / (1 + np.exp(-.96 * z - .03)); b = np.searchsorted(np.quantile(p, [.25, .5, .75]), p)
fig, ax = plt.subplots(figsize=(5.2, 3.6)); ax.plot([0, .7], [0, .7], color="#8A92A6", ls="--", lw=1.2)
for g, c, t, xy in [(ru >= 0, "#16171B", "all\ncustomers", (.53, .43)), (ru, "#B42318", "country: promised too little", (.02, .56)), (~ru, "#2F5BD3", "town: promised too much", (.3, .1))]:
    s = [p[(b == k) & g].mean() for k in range(4)]; r = [y[(b == k) & g].mean() for k in range(4)]; ax.plot(s, r, "o-", color=c, lw=2.2, ms=5); ax.text(*xy, t, color=c, fontsize=10)
ax.set_xlim(0, .7); ax.set_ylim(0, .7); ax.set_xlabel("predicted chance", fontsize=10); ax.set_ylabel("real share", fontsize=10); ax.set_title("Two errors that cancel each other", fontsize=11, loc="left")
```

In total the predictions look very good. But if a service is given above a threshold, people in the country with the same need get it less often (fairness: Data Science lesson 18).

Often an important column is missing. Add it if the law and good practice allow it, or calibrate each group with its own rows. With 40 cases in a group you see mostly luck.

!real A bank and its regions | A bank can compare expected and real late loans for each region. A ratio of 0.7 for three years is a reason to look at the model, not at the people.

?check | A model has an ECE of 0.01 on all patients. Can it still be badly calibrated for women over 80? | No, a small ECE for all patients covers every group of patients | Yes, because errors of different groups can cancel in each bin | Only if the AUC is below 0.5 | Only when women over 80 are more than half of all patients | 1 | ECE compares averages in bins that mix all groups. Check each important group on its own.

---
**Tell people what the number means.** Some rules that help:

- Use **frequencies**: "Of 100 patients like this one, about 20 came back within 30 days."
- Name the **group** and the **time**: like whom, and until when?
- Give a **comparison**: "On average it is 12 of 100."
- **Round.** 23.71% pretends an exactness that no model has.
- Say what it **is not**: a certainty, a cause or an instruction.

?check | Which sentence is best for a patient letter? | Your readmission probability is 0.2371 | You are in risk class 4 of our gradient boosting model with isotonic calibration | You will probably not come back | Of 100 patients in a similar situation, about 24 came back within a month | 3 | It names a group, a time and a number of people, and it does not pretend to be more exact than it is.

!key Use and watch | Honest numbers matter when you use a threshold from costs, add up chances or tell people. For a top list, only the order counts. Check the ratio, the slope and the groups, again and again.

---
drill | use

=== mistakes | Mistakes to watch for
- **Believing that a good AUC means good probabilities.** AUC sees only the order.
- **Calibrating on the training rows.** The result can be worse than no model.
- **Using isotonic regression with 100 rows.** It learns noise.
- **Choosing a model by ECE alone.** The average for everybody wins.
- **Trusting two quantile models without a check.** Their coverage on new cases is often too low.
- **Calibrating once and never again.** Shares change. Watch expected ÷ real every month.

=== summary | Summary
| Idea | Remember |
|---|---|
| calibration | of the cases with 70%, about 70% have the outcome |
| calibration curve | said against real in bins; always show the counts |
| Brier score | mean of (p − y)²; baseline q × (1 − q) |
| ECE | weighted mean gap over bins; depends on bins and sample size |
| Platt scaling | sigmoid with two numbers; few rows are enough |
| isotonic regression | rising staircase; about 1,000 rows or more |
| quantile loss | q for too low, 1 − q for too high |
| split conformal | sorted misses, position (n + 1) × coverage, rounded up |
| drift | expected ÷ real, every month and for each group |

**Interview questions.** *Can a model have a high AUC and bad calibration?* Yes. AUC depends only on the order. *Which models need calibration?* I check every model. Naive Bayes, deep trees and SVM scores often need it. *Platt or isotonic?* Platt has two parameters and suits small samples. Isotonic regression is more flexible and needs about a thousand rows. *Why not calibrate on the training data?* The model is too good there. *What is wrong with ECE?* It depends on the bins and the sample size, and a constant prediction can have 0. *What does conformal prediction guarantee?* Coverage of at least the promised level on average, if calibration and new cases are exchangeable. It does not guarantee it for each group.

---
**Exam practice.** Write your answer first, then open the model answer. Questions 1 to 4 are short. Questions 5 and 6 need a longer answer.

?write | 1. Define calibration and give an example with numbers. | A model is well calibrated if, among all cases that receive the probability p, a share p has the outcome. Example: a model gives about 0.3 to 500 loans. If about 150 of them are paid late, it is calibrated at this level. If 250 are paid late, it promises too little.

?write | 2. Four predictions are 0.8, 0.3, 0.5 and 0.1, and the outcomes are 1, 0, 1 and 0. Calculate the Brier score and compare it with the baseline. | The squared errors are 0.04, 0.09, 0.25 and 0.01. Their mean is 0.39 ÷ 4 = 0.0975. The share of the outcome is 0.5, so the baseline is 0.5 × 0.5 = 0.25. The skill score is 1 − 0.0975 ÷ 0.25 = 0.61, clearly better than the baseline.

?write | 3. Outcomes sorted by score are 0, 1, 1, 0, 1. Find the isotonic calibration by hand. | Start with 0, 1, 1, 0, 1. The step from the third to the fourth value goes down, so they become a block with the average 0.5. The second value, 1, is above 0.5, so it joins the block: 2 of 3 = 0.667. The last value 1 is higher. The result is 0, 0.667, 0.667, 0.667, 1.

?write | 4. You have 49 calibration misses and want a 90% interval. Which miss is the margin, and what is guaranteed? | The position is (49 + 1) × 0.9 = 45: the 45th smallest miss. If calibration rows and new cases are exchangeable, the interval covers a new value with a probability of at least 90%, on average. This is not a promise for each group.

?write | 5. A fraud model has an AUC of 0.90. Its predictions add up to 900 frauds in a month, but only 300 were found. Explain the difference between these two results, and how you would analyse and repair the model. | AUC measures the order: in 90% of the pairs, a random fraud gets a higher score than a random normal payment. It does not change when all scores rise. The sum tests the level: the model promises three times too many frauds. A likely cause is training data with more frauds than real life, for example after oversampling. I first check that the 300 is complete, because some frauds are found late. Then I draw a calibration curve with counts and calculate the slope, for all payments and for important groups. If only the level is wrong, I add a constant to the log odds; otherwise I use Platt scaling. I learn the correction on recent rows that the model has not seen and test it on later rows with the Brier score and expected ÷ real.

?write | 6. Describe split conformal prediction for a model that predicts delivery times. Include the steps, the reason why it works, its limits and a test. | I split past deliveries into a training and a calibration part, and train the model on the first. For the n calibration rows I sort the absolute misses. For 90% I take the miss at position (n + 1) × 0.9, rounded up, as the margin. The interval is the prediction ± the margin. It works because a new miss is equally likely to take each of the n + 1 places among the misses, if old and new cases are exchangeable. This holds for any model and needs no normal distribution. Limits: the promise is an average, so a group can get less; all intervals have the same width; and a trend or a new city breaks the condition. I test it on later deliveries, in total and for each region, and look at the width too.

---
**Sources and further reading.** These pages were opened while this lesson was checked. All data in the lesson is invented.

- scikit-learn user guide, section 1.16, *Probability calibration*: curves, habits of models, sigmoid and isotonic calibration. [Open the guide](https://scikit-learn.org/1.6/modules/calibration.html)
- scikit-learn user guide, section 3.4, *Metrics and scoring*: Brier score and pinball loss. [Open the guide](https://scikit-learn.org/1.6/modules/model_evaluation.html)
- scikit-learn example, *Prediction Intervals for Gradient Boosting Regression*: quantile models that cover less on test data. [Open the example](https://scikit-learn.org/1.6/auto_examples/ensemble/plot_gradient_boosting_quantile.html)
- Ryan Tibshirani, *Conformal Prediction*, notes for Advanced Topics in Statistical Learning, University of California, Berkeley, 2024: the split method and corrected quantile models. [Open the notes](https://www.stat.berkeley.edu/~ryantibs/statlearn-s24/lectures/conformal.pdf)
- Anastasios Angelopoulos and Stephen Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, 2022: the same method for many kinds of model. This is an arXiv preprint, free to read. [Open the paper](https://arxiv.org/html/2107.07511v6)

**A paper to read next:** Ben Van Calster, David McLernon, Maarten van Smeden, Laure Wynants and Ewout Steyerberg, *Calibration: the Achilles heel of predictive analytics*, BMC Medicine, 2019. It is a published journal article and free to read. [Open the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996)

- **Why it matters:** it explains with medical examples how a model that ranks patients well can still lead to wrong treatment decisions.
- **Three words first:** *discrimination* (how well a model separates the two classes, usually the AUC), *external validation* (a test on data from another place), *overestimation* (promising too much).
- **How to read it:** begin with the summary table. Then look at the first figure and name each error yourself before you read the caption. Finally ask which causes could happen at your workplace.

=== exam | Probabilities you can trust exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a calibration kit for a readmission score
A hospital has bought a score for the chance that a patient comes back within 30 days. The hospital does not trust the numbers. Write a kit that checks the score, repairs it and gives a range for the length of a stay. Use NumPy only. The data is invented. The kit is not a tool for real patients.

`p` holds chances between 0 and 1, and `y` holds the outcomes, 1 for "came back" and 0 for "did not". The function `check(p, y)` is already written: it returns two float arrays, and it raises a `ValueError` for missing values, for chances outside 0 to 1, or for a wrong `y`. Call it first in rules 1, 2 and 3. Round only the results, never the steps in between.

1. `curve(p, y, bins=5)`: the calibration curve with groups of about equal size. The limits between the groups are `np.quantile(p, k / bins)` for k = 1 to bins − 1, each rounded to 9 decimals. The group number of a row is the number of limits that are **strictly smaller** than its chance. So equal chances are always in the same group. Leave out empty groups. Return a list of tuples `(said, real, n)`, lowest chances first: the mean chance and the share of outcomes, both rounded to 3, and the number of rows.
2. `scores(p, y, bins=5)`: a dictionary with these keys.
   `"brier"`: the Brier score, rounded to 4.
   `"baseline"`: q × (1 − q), where q is the share of 1 in `y`, rounded to 4.
   `"skill"`: 1 − Brier ÷ baseline, rounded to 3, or `None` if the baseline is 0.
   `"ratio"`: sum of `p` ÷ sum of `y`, rounded to 3, or `None` if `y` has no 1.
   `"ece"`: the expected calibration error with the groups of rule 1, rounded to 4.
3. `fit_steps(p, y)`: isotonic regression by pooling. If `y` has fewer than 10 rows of either class, raise a `ValueError`. Rows with the same chance form one block from the start. Go through the blocks from low to high chances, and merge a block with the one before it whenever its share of outcomes is lower **or equal**. Repeat until every share is higher than the one before. Return a list of tuples `(start, share)`: the smallest chance in the block, and its share rounded to 4.
4. `apply_steps(steps, p)`: a list with the corrected chance for each value of `p`: the share of the last block whose start is not above the value. A value below the first start gets the first share.
5. `margin(real, predicted, coverage=0.8)`: the conformal margin for the length of a stay in days. Take the absolute misses. The position is (n + 1) × coverage, first rounded to 9 decimals, then rounded up. Return the miss at this position, counted from the smallest, rounded to 3. If the position is larger than n, return `math.inf`. If a value is missing, raise a `ValueError`.
6. `report(p_old, p_new, y)`: one sentence for the hospital, about rows that were not used for the repair. Take the Brier scores and the baseline from `scores` and show them with four decimals. The first rule that is true decides:
   the better of the two scores is not below the baseline: `"Use no score: the best Brier score is 0.2500, the baseline has 0.2500."`
   the corrected score is lower than the old one: `"Use the corrected score: Brier 0.1021, old score 0.1290, baseline 0.1200."`
   otherwise: `"Keep the old score: Brier 0.0100, corrected score 0.0400, baseline 0.2500."`

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | calibrationkit
