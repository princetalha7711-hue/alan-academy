=== why | Did the coupon work?
An online pharmacy shows a coupon in its app. After a month, marketing reports: "Customers with the coupon spend 23 euros more than the others. Let us give it to everybody." The coupon costs 8 euros per customer, so it looks like an easy decision. An analyst asks one question: **who got the coupon?** The app showed it mostly to loyal customers, who open it often. They would have spent more anyway.

```python
import numpy as np
rng = np.random.default_rng(17)
n = 20_000
loyal = rng.random(n) < 0.4                               # visits often anyway
coupon = rng.random(n) < np.where(loyal, 0.8, 0.2)        # the app shows it to frequent visitors
spend = 40 + 30 * loyal + 5 * coupon + rng.normal(0, 12, n)
gap = spend[coupon].mean() - spend[~coupon].mean()
print("with coupon minus without:", gap.round(1))
for name, group in [("loyal", loyal), ("other", ~loyal)]:
    g = spend[group & coupon].mean() - spend[group & ~coupon].mean()
    print(f"only {name} customers:     ", g.round(1))
```

Compare loyal customers with loyal customers, and others with others. The difference is only about 5 euros. The coupon costs more than it brings in.

The data is invented, so we know the truth: the code adds exactly 5 euros. In real life nobody tells you the right answer. So this lesson tests every method on invented data first, to see which ones find the true effect.

**Causal analysis** asks what changes *because of* what we did. The best tool is a randomised experiment (lessons 7 and 14). This lesson is about the cases where you could not run one.

!def Causal effect | The difference between what happens with an action and what would have happened to the same people, at the same time, without it.

?check | Coupon users spend 23 euros more, but the coupon adds only 5. Where do the other 18 euros come from? | From an error in the calculation | From loyal customers, who got the coupon more often and spend more anyway | From random noise in the data | From customers without a coupon, who are angry about not getting one and buy much less | 1 | Loyalty raises both the chance of a coupon and the spend.

=== question | Ask what would have happened
Every customer has two possible futures: the spend **with** the coupon and the spend **without** it. The effect is the difference between them. The problem: you only ever see **one** of the two. The other is missing for ever. Every method in this lesson is a way to fill that gap with other people.

!def Potential outcomes | The outcome a person would have with the treatment and the outcome the same person would have without it. Only one of them can be observed.

!def Treatment | The action whose effect you want to know, such as a coupon or a new price. The people who get it are the treated group. The others are the control group.

Two averages matter:

- **ATE**, the average treatment effect: the mean over *everybody*. Use it for "should we give it to all?"
- **ATT**, the average effect on the treated: the mean over *those who got it*. Use it for "was it worth it for them?"

?check | Why can you never calculate the effect of a coupon for one single customer? | Coupons are too cheap to have an effect | It is easy to calculate, but the law does not allow a shop to store it | One customer has too little money | You see the customer either with or without it, never both | 3 | One of the two potential outcomes is always missing.

---
Here are six invented customers. For once we can see both futures.

```anim Six customers, two futures
c = list("ABCDEF"); a = np.array([80, 70, 60, 30, 20, 10]); b = np.array([84, 76, 65, 36, 23, 16]); u = np.array([1, 1, 0, 1, 0, 0], bool); H = np.array([~u, u])
d = pd.DataFrame([a, b], columns=c, index=["without", "with"])
F("Six customers and their monthly spend in two possible worlds.", T("both futures"), P("euros", d))
F("The effect is the difference in each column. The mean of all six is 5.0. This is the ATE.", T("with - without"), P("effect", pd.DataFrame([b - a], columns=c, index=["effect"]), hl=np.ones((1, 6), bool)), O("→"), P("ATE", 5.0, mark=True))
F("In reality A, B and D used the coupon. We see only the blue cells. The faded ones are missing.", T("what we can see"), P("euros", d, hl=H, ghost=~H))
F("The simple comparison takes the mean of the users minus the mean of the others.", T("(84 + 76 + 36) / 3 - (60 + 20 + 10) / 3"), P("users", 65.33), O("−"), P("others", 30.0), O("="), P("simple gap", 35.33, hl=True))
F("But without any coupon the users would have spent 60 and the others 30. This head start is the selection bias.", T("(80 + 70 + 30) / 3 - 30"), P("users, without", 60.0), O("−"), P("others, without", 30.0), O("="), P("bias", 30.0, hl=True))
F("The simple gap is the effect on the users plus the head start.", T("gap = ATT + selection bias"), P("ATT", 5.33, mark=True), O("+"), P("bias", 30.0), O("="), P("simple gap", 35.33))
```

The last step is true for any data: simple gap = ATT + **selection bias**.

```python
import pandas as pd
df = pd.DataFrame({"without": [80, 70, 60, 30, 20, 10], "with": [84, 76, 65, 36, 23, 16],
                   "coupon": [1, 1, 0, 1, 0, 0]}, index=list("ABCDEF"))
df["effect"] = df["with"] - df["without"]
used = df["coupon"] == 1
print("ATE, all six:          ", df["effect"].mean())
print("ATT, coupon users only:", round(df.loc[used, "effect"].mean(), 2))
naive = df.loc[used, "with"].mean() - df.loc[~used, "without"].mean()
bias = df.loc[used, "without"].mean() - df.loc[~used, "without"].mean()
print("what we would see:     ", round(naive, 2))
print("selection bias:        ", round(bias, 2))
```

More data does not remove the bias. It only measures the wrong number more exactly.

!def Selection bias | The difference between the groups that would exist even without the treatment, because different people got it.

?check | A gym says: "Members are ill 4 days less a year than non-members." Without the gym, members would be ill 3 days less anyway. What is the effect on members? | 1 day less | 4 days less | 7 days less | 3 days less, because the head start is the real effect | 0 | Gap = effect + bias, so −4 = effect + (−3). The effect is one day less.

---
How do you remove the bias? If customers choose, big spenders choose more often. If a **coin** decides, the groups have the same start on average.

```python
import numpy as np
rng = np.random.default_rng(5)
n = 10_000
base = rng.normal(50, 15, n)                      # spend without a coupon
effect = 5
choice = rng.random(n) < 1 / (1 + np.exp(-(base - 50) / 8))   # big spenders pick it more often
coin = rng.random(n) < 0.5                                    # a coin decides
for name, t in [("customers choose", choice), ("coin decides", coin)]:
    seen = base + effect * t
    print(f"{name:17} start gap {base[t].mean() - base[~t].mean():5.1f}"
          f"   seen gap {seen[t].mean() - seen[~t].mean():5.1f}")
```

"Start gap" is the difference in spend before any coupon. When customers choose, it is 18 euros, and it goes straight into the answer. With the coin it is 0.0, and the seen gap is the true 5.

The coin also balances things that **nobody measured**. Without a coin, always ask: **"Why did some get the treatment and others not?"** The answer points to the method:

| Why did they get it? | Method | Where |
|---|---|---|
| a coin decided | compare the means | lessons 7 and 14 |
| one group got it from a certain date | difference-in-differences | Difference-in-differences |
| people with certain known features got it more | matching or weighting | Compare like with like |
| a score passed a limit | regression discontinuity | Natural experiments |
| a random push made it more likely | instrumental variable | Natural experiments |

?check | What does random assignment give you that a very large data set does not? | A higher average outcome | A result with no uncertainty at all | Groups that are alike on average, even in things nobody measured | A guarantee that each person has an identical twin in the other group | 2 | It balances known and unknown factors on average.

---
With several columns, draw a **causal diagram**. Each arrow means "has an effect on". Three shapes matter.

```figure Hold the first kind constant, leave the other two alone
fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.7))
def box(a, x, y, t, c="#16171B", f="white"): a.text(x, y, t, ha="center", va="center", fontsize=9.5, color=c, bbox=dict(boxstyle="round,pad=.35", fc=f, ec=c, lw=1.2), zorder=3)
def arrow(a, p, q, c="#8A92A6", s=15): a.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, shrinkA=s, shrinkB=s))
for a, t, c in zip(ax, ["Confounder: hold constant", "Mediator: leave out", "Collider: leave out"], ["#1F8A4F", "#B42318", "#B42318"]):
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off"); a.set_title(t, fontsize=9.5, color=c)
a = ax[0]; box(a, .5, .85, "loyal", "#1F8A4F"); box(a, .2, .15, "coupon", "#2F5BD3", "#EAF0FF"); box(a, .8, .15, "spend", "#2F5BD3", "#EAF0FF"); arrow(a, (.5, .85), (.2, .15)); arrow(a, (.5, .85), (.8, .15)); arrow(a, (.37, .15), (.66, .15), "#2F5BD3", 0)
a = ax[1]; box(a, .5, .85, "visits", "#B42318"); box(a, .2, .15, "coupon", "#2F5BD3", "#EAF0FF"); box(a, .8, .15, "spend", "#2F5BD3", "#EAF0FF"); arrow(a, (.2, .15), (.5, .85)); arrow(a, (.5, .85), (.8, .15)); arrow(a, (.37, .15), (.66, .15), "#2F5BD3", 0)
a = ax[2]; box(a, .5, .85, "reply", "#B42318"); box(a, .2, .15, "coupon", "#2F5BD3", "#EAF0FF"); box(a, .8, .15, "spend", "#2F5BD3", "#EAF0FF"); arrow(a, (.2, .15), (.5, .85)); arrow(a, (.8, .15), (.5, .85)); arrow(a, (.37, .15), (.66, .15), "#2F5BD3", 0)
fig.tight_layout()
```

You met the first two in lesson 11. A **confounder** has an effect on both the treatment and the outcome, so hold it constant. A **mediator** lies on the way between them, so leave it out if you want the whole effect. A **collider** is new: it is a *result* of two things. If you select on it, you create a link that does not exist. A company hires people whose experience and test result are high in total:

```python
import numpy as np
rng = np.random.default_rng(3)
n = 5000
experience = rng.normal(0, 1, n)
test = rng.normal(0, 1, n)                        # made without looking at experience
hired = experience + test > 1.5
print("all applicants:", np.corrcoef(experience, test)[0, 1].round(2))
print("hired only:    ", np.corrcoef(experience[hired], test[hired])[0, 1].round(2))
```

Among all applicants the two are unrelated. Among those hired, the correlation is −0.64: a hired person with a low test result must have a lot of experience, otherwise they would not be there.

!def Collider | A column that is an effect of two others. If you hold it constant, or keep only some of its values, you create a false link between its causes.

?check | A survey is answered mostly by very happy and very angry customers. You analyse only the replies. What is the danger? | None, since replies are real data | Replying is a result of what you study, so there can be false links | The answers are probably too short | Only that the sample is smaller, so the intervals are a little wider | 1 | Replying can be a collider. Selecting on it changes the relation between treatment and outcome.

---
Now all three together. This coupon adds 5 euros: 2 directly, and 3 through one more visit. `reply` says who answered a survey, which coupon users and big spenders do more often.

```python
import numpy as np
rng = np.random.default_rng(6)
n = 20_000
loyal = rng.random(n) < 0.4                                       # confounder
coupon = (rng.random(n) < np.where(loyal, 0.8, 0.2)).astype(float)
visits = 2 + 3 * loyal + 1 * coupon + rng.normal(0, 1, n)         # mediator
spend = 20 + 15 * loyal + 2 * coupon + 3 * visits + rng.normal(0, 8, n)
reply = rng.random(n) < 1 / (1 + np.exp(-(-4 + 2 * coupon + 0.08 * spend)))    # collider
def coupon_effect(*columns, rows=slice(None)):
    X = np.column_stack([np.ones(n), coupon, *columns])[rows]
    return np.linalg.lstsq(X, spend[rows], rcond=None)[0][1].round(1)
print("nothing held constant: ", coupon_effect())
print("loyal:                 ", coupon_effect(loyal))
print("loyal and visits:      ", coupon_effect(loyal, visits))
print("loyal, only repliers:  ", coupon_effect(loyal, rows=reply))
```

- Nothing held constant: 19.0. The confounder is mixed in.
- Loyal held constant: **4.8**, close to the true 5.
- Loyal and visits: 1.8. Only the direct part is left.
- Only people who replied: 2.1. The collider spoiled a correct model.

So "control for everything" is bad advice. A safe habit: hold constant things that were fixed *before* the treatment, and never things that came after it.

Before any code, write the question in one line: *What is the effect of [treatment] on [outcome], for [whom], over [time], compared with [what]?*

!def Causal diagram | A drawing with one arrow for each effect that you believe exists. It shows which columns to hold constant. The arrows are assumptions; data alone cannot prove them.

?check | You study the effect of free delivery on spend. Which column is safe to hold constant? | Number of orders after the start | Total loyalty points at the end, because they contain the most information | Satisfaction with the free delivery | Spend in the year before the start | 3 | It was fixed before the treatment. Free delivery can change all the others.

---
drill | question

=== did | Difference-in-differences
A supermarket chain starts free delivery in its North shops on 1 June. The South shops keep the old fee. Two simple comparisons are both wrong:

- **After against before, in the North.** Sales may have grown anyway.
- **North against South, after the start.** The North shops may always have sold more.

**Difference-in-differences** (DiD) uses both. The South shows what time alone did. Take that away from the North's change.

```anim Two differences, then one more
d = pd.DataFrame({"May": [120, 100], "July": [140, 108]}, index=["North", "South"])
F("Mean weekly sales per shop, in thousands. The North got free delivery on 1 June.", T("mean sales"), P("sales", d))
F("The North grew by 20. Part of this would have happened anyway.", T("140 - 120"), P("sales", d, hl=np.array([[1, 1], [0, 0]], bool)), O("→"), P("North's change", 20, hl=True))
F("The South had no free delivery and grew by 8. This is what time alone did.", T("108 - 100"), P("sales", d, hl=np.array([[0, 0], [1, 1]], bool)), O("→"), P("South's change", 8, hl=True))
F("Without free delivery, we expect the North to grow by 8 as well: from 120 to 128.", T("120 + 8"), P("expected North in July", 128, hl=True))
F("The real value is 140. The difference is the effect.", T("(140 - 120) - (108 - 100)"), P("North", 20), O("−"), P("South", 8), O("="), P("effect", 12, mark=True))
```

The groups do **not** need the same level. DiD removes every difference that stays constant over time, even if you never measured it.

!def Difference-in-differences | The change in the treated group minus the change in the control group. It removes fixed differences between the groups and changes over time that both groups share.

?check | Clinic A starts text reminders: missed visits go from 20% to 12%. Clinic B has no reminders and goes from 15% to 13%. What is the DiD estimate? | −6 points | −8 points | −1 point | −10 points, because both changes are added together | 0 | The effect is −8 − (−2) = −6 percentage points.

---
Real data has many shops, so the result needs an interval. Calculate **one change per shop** and compare the two lists.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(12)
shops = pd.DataFrame({"free": np.repeat([1, 0], 30)})          # 30 shops with free delivery
level = rng.normal(100, 15, 60) + 20 * shops["free"]           # they were larger before
shops["before"] = level + rng.normal(0, 5, 60)
shops["after"] = level + 8 + 12 * shops["free"] + rng.normal(0, 5, 60)   # true effect: 12
shops["change"] = shops["after"] - shops["before"]
g = shops.groupby("free")["change"].agg(["mean", "var", "count"])
did = g.loc[1, "mean"] - g.loc[0, "mean"]
se = np.sqrt((g["var"] / g["count"]).sum())
print(shops.groupby("free")[["before", "after", "change"]].mean().round(1))
print("only after:        ", round(shops.groupby("free")["after"].mean().diff()[1], 1))
print("only before-after: ", round(g.loc[1, "mean"], 1))
print(f"DiD: {did:.1f}  (95% CI {did - 1.96 * se:.1f} to {did + 1.96 * se:.1f})")
```

The true effect is 12. After-only gives 27.4, because the treated shops were larger from the start. Before-after gives 19.9, because it includes 8 of general growth. DiD gives 12.0.

One number per shop matters. With 60 shops and 50 weeks you do **not** have 3,000 independent rows: a good shop is good every week. Average the weeks before and the weeks after for each shop first, or use **clustered** standard errors, which allow for related rows. The estimate is also the interaction treated × after in a regression.

---
DiD rests on one assumption, **parallel trends**. You can never see it directly, because the treated group did get the treatment. But you can look at the time **before**. If the lines moved together for months, it is easier to believe that they would have continued to do so.

```figure DiD needs lines that moved together before the start
m = np.arange(1, 11); rng = np.random.default_rng(2); base = 80 + 1.5 * m + 2.5 * np.sin(m); e = rng.normal(0, .5, (2, 10)); fig, ax = plt.subplots(1, 2, figsize=(7.5, 3), sharey=True)
A, B = base + 15 + 10 * (m >= 7) + e[0], base + e[1]; C = base + 6 + 2.6 * m + e[0]
for a, y, t, c in [(ax[0], A, "Moved together: DiD is fair", "#1F8A4F"), (ax[1], C, "Already moving apart: DiD fails", "#B42318")]:
    a.axvline(6.5, color="#16171B", ls=":", lw=1); a.plot(m, y, color="#2F5BD3", lw=2.2); a.plot(m, B, color="#8A92A6", lw=2.2); a.set_title(t, fontsize=9.5, color=c); a.set_xlabel("month"); a.text(6.35, 131, "start", ha="right", fontsize=8.5)
    a.text(2, y[1] + 5, "treated", ha="center", fontsize=9, color="#2F5BD3"); a.text(3.3, B[2] - 6.5, "control", ha="center", fontsize=9, color="#6B7180")
k = m >= 6; ax[0].plot(m[k], (B + 15 + e[0][5] - e[1][5])[k], color="#2F5BD3", ls="--", lw=1.4); ax[0].text(10.1, 101.5, "without treatment", fontsize=8.5, color="#2F5BD3", ha="right", va="center")
ax[0].set_ylim(70, 136); ax[0].set_ylabel("sales"); fig.tight_layout()
```

On the left, the dashed line is what we expect without the treatment. The distance to the solid line is the effect. On the right, the treated group was already growing faster.

!def Parallel trends | The assumption behind DiD: without the treatment, both groups would have changed by the same amount. Similar movement before the start supports it, but does not prove it.

?check | The treated shops always sold twice as much as the control shops, but both grew by about the same amount each month. Can you use DiD? | No, because the levels are different | Only without the largest shops | Yes, because the changes moved together | No, because DiD needs groups that were chosen by a coin | 2 | DiD needs similar changes, not similar levels.

---
Test the method on a period when **nothing happened**: pretend that the programme started earlier, and use only months before the real start. The true answer is zero. In this example the programme does **nothing**; the treated group just grows faster.

```python
import numpy as np
rng = np.random.default_rng(8)
month = np.arange(1, 9)                                 # the real programme starts in month 7
new = month >= 7
trial = 100 + 3 * month + rng.normal(0, 0.4, 8)         # grows 3 a month, true effect 0
control = 80 + 1 * month + rng.normal(0, 0.4, 8)        # grows 1 a month
print("gap per month:", (trial - control).round(1))
def did(start, end, first):                             # months start..end, change at `first`
    a = (month >= first) & (month <= end)
    b = (month >= start) & (month < first)
    return (trial[a].mean() - trial[b].mean()) - (control[a].mean() - control[b].mean())
print("DiD at the real start:      ", did(5, 8, 7).round(1))
print("placebo, pretend month 3:   ", did(1, 4, 3).round(1))
print("placebo, pretend month 5:   ", did(3, 6, 5).round(1))
```

DiD claims an effect of 5.0. The placebo tests give 4.6 and 3.5 at times when there was no programme. That is the alarm: do not report the 5.0.

If the test fails, look for a better control group, or say that this data cannot answer the question. A test that passes is good news but not proof: with little data, a different trend may stay hidden.

Three more dangers:

- **Something else happened at the same time**, in one group only.
- **The control group is affected too.** If South customers now order from North shops, the effect looks too large.
- **The treated group was chosen because it had a bad month.** It would recover anyway. This is **regression to the mean**.

!def Placebo test | A test in a place, time or outcome where the true effect must be zero. If your method finds an effect there, do not trust it for the real question.

?check | You pretend that the programme began three months too early and find a clear "effect" of 6. What does it mean? | The programme works even better than expected | The groups were already moving apart, so the main result is in doubt | You must add 6 to the main result | The computer made a rounding error, which often happens when a date is changed | 1 | No programme existed at that time. The method picks up a different trend.

---
drill | did

=== matching | Compare like with like
Sometimes there is no "before". But you know **why** people got the treatment: heavy shoppers join the loyalty programme more often. Then compare each member with non-members **of the same kind**. The simplest form is **exact matching**.

```python
import pandas as pd
df = pd.DataFrame({
    "segment": ["new", "new", "regular", "regular", "heavy", "heavy"],
    "member": [0, 1, 0, 1, 0, 1],
    "people": [600, 100, 300, 300, 100, 600],
    "spend": [20.0, 24.0, 50.0, 55.0, 90.0, 96.0]})
people = df.pivot(index="segment", columns="member", values="people")
spend = df.pivot(index="segment", columns="member", values="spend")
naive = (spend * people).sum() / people.sum()
effect = spend[1] - spend[0]
print("simple gap:", round(naive[1] - naive[0], 1))
print(effect.to_dict())
print("ATT, weights = members:  ", round((effect * people[1]).sum() / people[1].sum(), 2))
total = people.sum(axis=1)
print("ATE, weights = everybody:", round((effect * total).sum() / total.sum(), 2))
```

The simple gap is 40.5 euros, but inside each segment the effect is only 4 to 6. How should you average the three?

- Weights = **members** in each segment: the ATT, 5.5. "What did it do for those who joined?"
- Weights = **all people** in each segment: the ATE, 5.0. "What would it do for everybody?"

!def Exact matching | Comparing treated and untreated people only inside groups that have the same values of the confounders, then averaging the differences.

?check | The effect of a programme is 10 for heavy shoppers and 2 for light ones. 90% of members are heavy, but only half of all customers are. What is the ATT? | 6.0 | 10, because heavy shoppers are the largest group | 12.0 | 9.2 | 3 | The ATT uses the members' mix: 0.9 × 10 + 0.1 × 2 = 9.2. The ATE would be 6.

---
With many columns, most cells contain one person or nobody. In 1983 Paul Rosenbaum and Donald Rubin showed that you can match on **one number** instead: the probability of getting the treatment, called the **propensity score**. You estimate it from the confounders, usually with logistic regression. If two people had the same chance to join, and one did and the other did not, the comparison is fair, *as long as the score contains every confounder*.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(21)
n = 3000
age = rng.normal(45, 12, n)
visits = rng.poisson(4, n)
wish = -0.5 + 0.04 * (age - 45) + 0.35 * (visits - 4)
member = rng.random(n) < 1 / (1 + np.exp(-wish))
spend = 20 + 0.5 * age + 8 * visits + 6 * member + rng.normal(0, 10, n)   # true effect: 6
X = np.column_stack([age, visits])
score = LogisticRegression(C=1e6).fit(X, member).predict_proba(X)[:, 1]
members, others = np.where(member)[0], np.where(~member)[0]
order = others[np.argsort(score[others])]
pos = np.clip(np.searchsorted(score[order], score[members]), 1, len(order) - 1)
left, right = order[pos - 1], order[pos]                  # the neighbours below and above
near = np.where(score[members] - score[left] < score[right] - score[members], left, right)
print("simple gap: ", (spend[member].mean() - spend[~member].mean()).round(1))
print("matched gap:", (spend[members] - spend[near]).mean().round(1))
print("average age and visits, members:     ", X[members].mean(axis=0).round(2))
print("average age and visits, all others:  ", X[others].mean(axis=0).round(2))
print("average age and visits, their matches:", X[near].mean(axis=0).round(2))
```

The second part finds, for each member, the non-member with the closest score. The matched gap is **6.0**, the true effect. The last lines show why: members are older and visit more than the others, but are almost exactly like their matches.

The goal of the score is **balance**, not good prediction. If a model predicted perfectly who joins, nobody would be left to compare with.

!def Propensity score | The probability that a person gets the treatment, given their features before the treatment.

?check | Which column should NOT go into a propensity model for joining a loyalty programme? | Points collected after joining | Visits in the year before joining | Age | The region where the customer lived before the programme | 0 | Points are a result of joining. Use only things fixed before the treatment.

---
Instead of choosing pairs, you can **weight** people. Someone who joined although it was unlikely stands for many similar people who did not. So give each person the weight 1 / (probability of the group they are really in): 1 / score for the treated, and 1 / (1 − score) for the others.

```anim Weighting back to a fair comparison
t = pd.DataFrame({"members": [8, 2], "others": [2, 8]}, index=["loyal", "other"]); s = pd.DataFrame({"members": [75, 45], "others": [70, 40]}, index=["loyal", "other"]); w = pd.DataFrame({"members": [1.25, 5.0], "others": [5.0, 1.25]}, index=["loyal", "other"])
F("20 customers. Among the 10 loyal ones, 8 joined. Among the 10 other ones, only 2 joined.", T("people"), P("people", t))
F("Mean spend in each cell. In both rows the members spend 5 euros more. That is the true effect.", T("spend"), P("euros", s))
F("The simple gap is 23, because most members are loyal customers.", T("(8*75 + 2*45)/10 - (2*70 + 8*40)/10"), P("members", 69.0), O("−"), P("others", 46.0), O("="), P("simple gap", 23.0, hl=True))
F("Weights: loyal customers join with probability 0.8, so members get 1/0.8 = 1.25 and the others 1/0.2 = 5.", T("1 / P(own group)"), P("weight", w, hl=np.array([[1, 1], [0, 0]], bool)))
F("People times weight: now every cell counts as 10. Both groups are half loyal, half other.", T("people * weight"), P("weighted people", (t * w), hl=np.ones((2, 2), bool)))
F("The weighted means differ by exactly 5.", T("(10*75 + 10*45)/20 - (10*70 + 10*40)/20"), P("members", 60.0), O("−"), P("others", 55.0), O("="), P("effect", 5.0, mark=True))
```

With these weights both groups look like the whole population, so the result is the ATE.

!def Inverse probability weighting | Giving each person the weight 1 divided by the probability of the group they are in. It makes both groups look like the whole population.

?check | A customer had a 10% chance to join and did join. What is their weight for the ATE? | 0.1 | 1.11 | 10 | 0.9, the probability of staying outside | 2 | 1 / 0.1 = 10. This member stands for ten similar people.

---
Now **check the balance** with the **standardised mean difference** (SMD), the gap in units of the standard deviation:

SMD = (mean of treated − mean of control) / √((s²₁ + s²₀) / 2)

s² is the variance in each group. As a rule of thumb, a value between −0.1 and 0.1 is good.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(21)
n = 3000
age = rng.normal(45, 12, n)
visits = rng.poisson(4, n)
wish = -0.5 + 0.04 * (age - 45) + 0.35 * (visits - 4)
member = rng.random(n) < 1 / (1 + np.exp(-wish))
spend = 20 + 0.5 * age + 8 * visits + 6 * member + rng.normal(0, 10, n)   # true effect: 6
X = np.column_stack([age, visits])
score = LogisticRegression(C=1e6).fit(X, member).predict_proba(X)[:, 1]
w = np.where(member, 1 / score, 1 / (1 - score))
def smd(x, w):                                    # standardised mean difference
    a = np.average(x[member], weights=w[member]) - np.average(x[~member], weights=w[~member])
    return a / np.sqrt((x[member].var(ddof=1) + x[~member].var(ddof=1)) / 2)
one = np.ones(n)
for name, x in [("age", age), ("visits", visits)]:
    print(f"{name:7} SMD before {smd(x, one):5.2f}   after weighting {smd(x, w):5.2f}")
gap = np.average(spend[member], weights=w[member]) - np.average(spend[~member], weights=w[~member])
print("simple gap:  ", (spend[member].mean() - spend[~member].mean()).round(1))
print("weighted gap:", gap.round(1))
print("largest weight:", w.max().round(1))
```

```figure After weighting, the members and the others look alike
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(21)
n = 3000
age = rng.normal(45, 12, n)
visits = rng.poisson(4, n)
wish = -0.5 + 0.04 * (age - 45) + 0.35 * (visits - 4)
member = rng.random(n) < 1 / (1 + np.exp(-wish))
spend = 20 + 0.5 * age + 8 * visits + 6 * member + rng.normal(0, 10, n)
X = np.column_stack([age, visits])
score = LogisticRegression(C=1e6).fit(X, member).predict_proba(X)[:, 1]
w = np.where(member, 1 / score, 1 / (1 - score)); fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.9), gridspec_kw=dict(width_ratios=[1.1, 1]))
def smd(x, w): return (np.average(x[member], weights=w[member]) - np.average(x[~member], weights=w[~member])) / np.sqrt((x[member].var(ddof=1) + x[~member].var(ddof=1)) / 2)
b = [smd(x, np.ones(n)) for x in (visits, age)]; f = [smd(x, w) for x in (visits, age)]; a = ax[0]
a.axvspan(-.1, .1, color="#EAF0FF"); a.axvline(0, color="#2F5BD3", lw=1); a.hlines([0, 1], f, b, color="#B9BDC7", lw=1.5); a.scatter(b, [0, 1], color="#B42318", s=44, zorder=3); a.scatter(f, [0, 1], color="#1F8A4F", s=44, zorder=3)
a.text(b[1], 1.13, "before", color="#B42318", fontsize=9, ha="center"); a.text(.05, 1.13, "after", color="#1F8A4F", fontsize=9, ha="center"); a.set_yticks([0, 1], ["visits", "age"]); a.set_ylim(-.5, 1.5); a.set_xlim(-.2, .8); a.set_xlabel("SMD (blue band: under 0.1)", fontsize=9); a.set_title("Balance", fontsize=10)
a = ax[1]; g = np.linspace(0, 1, 26); a.hist(score[member], g, histtype="step", color="#2F5BD3", lw=1.8); a.hist(score[~member], g, histtype="step", color="#8A92A6", lw=1.8); a.text(.97, 150, "members", color="#2F5BD3", fontsize=9, ha="right"); a.text(.03, 185, "others", color="#6B7180", fontsize=9)
a.set_ylim(0, 215); a.set_yticks([]); a.set_xlabel("propensity score", fontsize=9); a.set_title("Overlap", fontsize=10); fig.tight_layout()
```

After weighting, both columns are well inside 0.1, and the weighted gap is 6.0.

The right side shows **overlap**: for almost every score there are members *and* others. Where only one group exists, no fair comparison is possible, and very large weights are the warning sign. Here the largest is 12.1. If one weight were 400, one customer could decide the result.

The main limit: matching and weighting balance **only the columns you give them**. If income matters and nobody recorded it, the result is still biased, although the balance table looks perfect.

!def Overlap | The condition that every kind of person had a real chance to be in either group. Without it, some people have nobody to be compared with.

?check | The balance table shows SMD values below 0.1 for all ten columns. What can you conclude? | The estimate has no bias | These ten columns no longer explain the gap | The treatment was randomised | Every other difference, measured or not, has been removed as well | 1 | An unmeasured confounder can still be there.

---
drill | matching

=== natural | Natural experiments
Sometimes a rule or an accident decides who gets the treatment, and it has nothing to do with the outcome. Such **natural experiments** can deal even with confounders that nobody measured.

The first type uses a **cut-off rule**. A shop gives a gold card to everyone who spent 100 euros or more last year. Gold customers always spent more. But someone who spent 99 euros and someone who spent 101 are almost the same kind of customer, and only one has the card. If spend this year **jumps** exactly at 100, the card did it. So fit one line just below the limit and one just above, and measure the jump.

```python
import numpy as np
rng = np.random.default_rng(3)
n = 6000
last = rng.uniform(0, 200, n)                     # euros spent last year
gold = last >= 100                                # the rule: 100 euros or more
usual = 90 + 45 * np.tanh((last - 100) / 50)      # spend now without the card
now = usual + 15 * gold + rng.normal(0, 20, n)    # true jump: 15
def jump(width):
    near = np.abs(last - 100) <= width
    x, g = last[near] - 100, gold[near]
    X = np.column_stack([np.ones(len(x)), g, x, g * x])
    A = np.linalg.inv(X.T @ X)
    b = A @ X.T @ now[near]
    r = now[near] - X @ b
    return b[1], np.sqrt(r @ r / (len(x) - 4) * A[1, 1]), len(x)
print("gold minus others:", (now[gold].mean() - now[~gold].mean()).round(1))
b, se, k = jump(20)
print(f"jump at 100 euros: {b:.1f}  (95% CI {b - 1.96 * se:.1f} to {b + 1.96 * se:.1f}), {k} customers")
```

The simple gap, 74.4, is far too large. The jump is 13.9, and its interval includes the true 15.

```figure The gold card starts at 100 euros, and spend jumps there
rng = np.random.default_rng(3)
n = 6000
last = rng.uniform(0, 200, n)
gold = last >= 100
usual = 90 + 45 * np.tanh((last - 100) / 50)
now = usual + 15 * gold + rng.normal(0, 20, n)
fig, ax = plt.subplots(figsize=(6.6, 3.1)); e = np.arange(0, 201, 5); mid = e[:-1] + 2.5; k = np.digitize(last, e) - 1; y = np.array([now[k == i].mean() for i in range(40)])
ax.scatter(mid[mid < 100], y[mid < 100], s=20, color="#8A92A6"); ax.scatter(mid[mid > 100], y[mid > 100], s=20, color="#2F5BD3"); ax.axvline(100, color="#16171B", ls=":", lw=1)
for m, c, g in [((last >= 80) & (last < 100), "#16171B", [80, 100]), ((last >= 100) & (last <= 120), "#16171B", [100, 120])]: ax.plot(g, np.polyval(np.polyfit(last[m], now[m], 1), g), color=c, lw=2.4)
ax.annotate("the jump is\nthe effect", xy=(101, 97), xytext=(128, 72), fontsize=9, color="#16171B", arrowprops=dict(arrowstyle="->", color="#16171B")); ax.text(40, 78, "no card", fontsize=9, color="#6B7180", ha="center"); ax.text(185, 124, "gold card", fontsize=9, color="#2F5BD3", ha="right")
ax.set_xlabel("spend last year (euros)"); ax.set_ylabel("mean spend now"); ax.set_title("Each dot is the mean of a 5-euro group", fontsize=9.5)
```

!def Regression discontinuity | A method for treatments that start at a limit of some score. It compares people just below and just above the limit, where they are nearly alike.

?check | A bank gives a better card to customers with a score of 600 or more. Which comparison is the fairest? | Everyone above 600 with everyone below | Customers above 600 now with the same people before they had an account | The best customers with the worst | Scores 595 to 599 with scores 600 to 604 | 3 | Close to the limit, customers are nearly alike except for the card.

---
How close is "close"? The width of the window, the **bandwidth**, is a trade-off.

```python
import numpy as np
rng = np.random.default_rng(3)
n = 6000
last = rng.uniform(0, 200, n)                     # euros spent last year
gold = last >= 100                                # the rule: 100 euros or more
usual = 90 + 45 * np.tanh((last - 100) / 50)      # spend now without the card
now = usual + 15 * gold + rng.normal(0, 20, n)    # true jump: 15
def jump(width):
    near = np.abs(last - 100) <= width
    x, g = last[near] - 100, gold[near]
    X = np.column_stack([np.ones(len(x)), g, x, g * x])
    A = np.linalg.inv(X.T @ X)
    b = A @ X.T @ now[near]
    r = now[near] - X @ b
    return b[1], np.sqrt(r @ r / (len(x) - 4) * A[1, 1]), len(x)
for width in [5, 10, 20, 40, 80]:
    b, se, k = jump(width)
    print(f"within {width:2} euros: jump {b:5.1f}  SE {se:4.1f}  customers {k}")
below = ((last >= 95) & (last < 100)).sum()
above = ((last >= 100) & (last < 105)).sum()
print("customers just below:", below, " just above:", above)
```

Narrow windows use few customers, so the standard error is large. Wide windows use more, but a straight line no longer fits the curve: at a width of 80 the answer is 26.7, wrong and very sure of itself. Show several widths.

Ask two more questions:

1. **Can people place themselves above the limit?** If they know the rule, some buy one more item to reach 100, and the two sides differ. Here we count 146 and 135, so there is no sudden pile.
2. **Does anything else start at the same limit?** Then you measure both together.

The effect is for people **near the limit**. It does not tell you what the card would do for someone who spends 20 euros or 2,000.

!def Bandwidth | How far from the limit you still use people in a regression discontinuity. A small one means more noise, a large one means more bias.

?check | A tax rule starts at 50 employees. There are 30 firms with 48 or 49 employees, but only 4 with 50 or 51. What does this suggest? | Firms choose their size to stay below the limit | The rule has a strong effect on profit | The data has too few rows for any chart | Firms with 50 employees are always less successful than others | 0 | A sudden pile on one side shows that firms place themselves. The two sides are then different kinds of firm.

---
The second type uses a **random push**. Does an app make customers spend more? App users are keener anyway, and nobody can be forced to install it. But the company can **invite** a random half. Not everyone who is invited installs the app, and some install it without an invitation. Still, the invitation is random.

```anim The Wald ratio
F("1,000 customers were invited by a coin toss, and 1,000 were not. The groups were alike at the start.", T("random invitation"), P("people", pd.DataFrame([[1000, 1000]], columns=["invited", "not invited"], index=["n"])))
F("The invitation worked for some: 500 against 100 use the app. That is 40 points more.", T("500/1000 - 100/1000"), P("share with app", pd.DataFrame([[0.5, 0.1]], columns=["invited", "not invited"], index=["app"])), O("→"), P("extra use", 0.4, hl=True))
F("Mean spend is 4 euros higher in the invited group.", T("64 - 60"), P("mean spend", pd.DataFrame([[64, 60]], columns=["invited", "not invited"], index=["euros"])), O("→"), P("extra spend", 4, hl=True))
F("The invitation itself changes nothing else. So the 4 euros come only from the extra 40% who use the app because of it.", T("4 euros, spread over 40% of people"), P("extra spend", 4), O("÷"), P("extra use", 0.4))
F("For those people the app adds 10 euros.", T("4 / 0.4"), P("effect of the app", 10.0, mark=True))
```

The invitation is called an **instrument**, and the method **instrumental variables** (IV). Its simplest form is the **Wald ratio**:

effect = (difference in the outcome by instrument) / (difference in treatment by instrument)

!def Instrumental variable | Something that pushes people towards the treatment, is as good as random, and touches the outcome only through the treatment.

?check | Invited customers spend 3 euros more on average, and 25 points more of them use the app. What is the Wald estimate? | 0.75 euros | 3 euros | 12 euros | 28 euros, because both differences are added up | 2 | 3 / 0.25 = 12 euros.

---
The same idea on 8,000 customers. Being "keen" is a confounder that nobody could measure.

```python
import numpy as np
rng = np.random.default_rng(9)
n = 8000
keen = rng.random(n) < 0.5                                   # nobody recorded this
invited = rng.random(n) < 0.5                                # a coin decided
p = np.where(keen, 0.3, 0.05) + 0.4 * invited
app = rng.random(n) < p
spend = 50 + 20 * keen + 10 * app + rng.normal(0, 15, n)     # true effect of the app: 10
users = spend[app].mean() - spend[~app].mean()
itt = spend[invited].mean() - spend[~invited].mean()
take = app[invited].mean() - app[~invited].mean()
se = np.sqrt(spend[invited].var() / invited.sum() + spend[~invited].var() / (~invited).sum())
print("app users minus others:", users.round(1))
print("invited minus not invited:", itt.round(2))
print("extra app use from the invitation:", take.round(3))
print(f"Wald: {itt / take:.1f}  (roughly {(itt - 1.96 * se) / take:.1f} to {(itt + 1.96 * se) / take:.1f})")
```

App users spend 16.4 euros more, because keen people install the app. The Wald ratio gives 11.1, and its range includes the true 10. The range is rough: it ignores the uncertainty in the extra app use.

The method needs four things:

1. **Random push.** A coin is perfect. "Distance to the shop" is often not.
2. **It really pushes.** Here app use rises by 38.8 points. If it rose by 1 point, you would divide by 0.01, and small errors would become huge. This is a **weak instrument**.
3. **Only one way.** The invitation affects spend only through the app. If it also contains a coupon, the method fails. Data cannot prove this point.
4. **No opposite reactions.** Nobody avoids the app *because* they were invited.

The answer is for the **compliers** only. Notice also the plain gap by invitation, 4.32. It is the effect of *sending invitations*. If that is the decision, you need nothing more.

!def Compliers | The people who take the treatment only because the instrument pushed them. An instrumental variable measures the effect for this group.

?check | A random letter invites people to a health check and also contains a free fruit voucher. You want the effect of the check on weight. What is the problem? | Letters are too slow | The letter can change weight in a second way | A random letter can never be an instrument | There is none, since a gift makes more people come | 1 | The Wald ratio would give the check credit for the fruit.

---
drill | natural

=== trust | Can you trust the answer?
Every method without a coin rests on an assumption that the data cannot prove. So **attack your own result** before somebody else does.

The first attack is a **placebo outcome**, such as the same outcome *before* the treatment. A programme that starts today cannot change last year's spend.

```python
import numpy as np
rng = np.random.default_rng(14)
n = 5000
rich = rng.random(n) < 0.5                        # income was never recorded
age = rng.normal(45, 12, n)
p = 1 / (1 + np.exp(-(-0.8 + 1.2 * rich + 0.03 * (age - 45))))
member = (rng.random(n) < p).astype(float)
spend = 40 + 0.3 * age + 12 * rich + 4 * member + rng.normal(0, 10, n)       # true effect: 4
last_year = 38 + 0.3 * age + 12 * rich + rng.normal(0, 10, n)                # before the programme
def effect(y):                                    # member against non-member, same age
    X = np.column_stack([np.ones(n), member, age])
    A = np.linalg.inv(X.T @ X)
    b = A @ X.T @ y
    r = y - X @ b
    se = np.sqrt(r @ r / (n - 3) * A[1, 1])
    return f"{b[1]:.1f}  (95% CI {b[1] - 1.96 * se:.1f} to {b[1] + 1.96 * se:.1f})"
print("effect on spend this year:", effect(spend))
print("effect on spend LAST year:", effect(last_year))
```

The model holds age constant and finds 7.5 euros for this year. But it also "finds" 3.0 for **last** year. So the members were different from the start, in a way that age does not describe. Here it is income, which was never recorded. If the hidden difference is stable, take it away: 7.5 − 3.0 = 4.5, close to the true 4. That is DiD again.

!def Placebo outcome | An outcome that the treatment cannot have affected. An "effect" on it shows that the groups still differ in something that you did not hold constant.

?check | Your method finds that a flu campaign lowers illness. It also finds fewer broken arms among people in the campaign. What does it suggest? | The campaign protects bones as well | You have found a second benefit, which belongs at the top of the report | Flu often causes broken arms | The groups differ in other ways, such as how careful they are | 3 | The campaign cannot prevent broken arms. The placebo outcome shows a hidden difference.

---
The second attack is a **sensitivity analysis**: **how strong would a hidden confounder have to be to change the decision?** For a hidden yes/no feature, use the omitted variable rule from lesson 11:

bias = (how much more common it is among the treated) × (how much it adds to the outcome)

```python
import pandas as pd
estimate = 7.5                                    # euros a month, after adjusting
more_common = [0.1, 0.2, 0.3, 0.4]                # how much more common it is among members
adds = [5, 10, 20, 30]                            # euros it adds to spend
t = pd.DataFrame([[estimate - d * g for g in adds] for d in more_common],
                 index=[f"+{d:.0%}" for d in more_common], columns=[f"adds {g}" for g in adds])
print(t.round(1))
```

Suppose the programme costs 3 euros per member each month. A feature that is 30 points more common among members and adds 20 euros would leave only 1.5 of the 7.5.

```figure How strong must a hidden factor be to change the decision?
g = np.linspace(1, 40, 200); fig, ax = plt.subplots(figsize=(6.2, 3.2)); y0 = 4.5 / g * 100; y1 = 7.5 / g * 100; top = 60
ax.fill_between(g, 0, np.minimum(y0, top), color="#EAF0FF"); ax.fill_between(g, np.minimum(y0, top), np.minimum(y1, top), color="#B9BDC7", alpha=.45); ax.plot(g[y0 < top], y0[y0 < top], color="#2F5BD3", lw=2); ax.plot(g[y1 < top], y1[y1 < top], color="#B42318", lw=2)
ax.text(3.2, 9, "still worth\nmore than 3 euros", fontsize=9, color="#2F5BD3"); ax.text(24, 42, "no effect left", fontsize=9, color="#B42318"); ax.annotate("works, but costs more than it earns", xy=(17, 34), xytext=(16.5, 53), fontsize=9, color="#16171B", arrowprops=dict(arrowstyle="->", color="#16171B")); ax.scatter([12], [31], color="#16171B", s=34, zorder=4); ax.text(11.2, 30, "income", fontsize=9, ha="right")
ax.set_xlim(1, 40); ax.set_ylim(0, top); ax.set_xlabel("what the hidden factor adds (euros)"); ax.set_ylabel("how much more common\namong members (points)"); ax.set_title("7.5 euros measured, 3 euros needed", fontsize=10)
```

Then ask whether such a strong factor is realistic. Compare it with the strongest confounder that you did measure. In our data, income is 31 points more common among members of the same age and adds 12 euros. That is a bias of about 3.7, close to the real error of 3.5.

!def Sensitivity analysis | Changing the assumptions step by step to see how wrong they would have to be before the decision changes.

?check | A feature is 20 points more common among members and adds 15 euros to spend. You did not measure it. How much too high is your estimate of the effect? | 3 euros | 0.3 euros | 15 euros | 35 euros, because points and euros are added together | 0 | Bias = 0.20 × 15 = 3 euros.

---
**When should you run an experiment instead?** Whenever you can, for a decision that matters.

If you cannot, go back to the table under "Ask what would have happened": the way people got the treatment points to the method. Two cases have no good method:

- **Assigning it would be harmful or not allowed**, such as smoking. Observe carefully and use modest words.
- **There is no control group, no earlier data and no rule.** Say that this data cannot answer the question.

Often a mix is best. Start in half of the shops, chosen by a coin, and in the other half three months later. Everybody gets the programme, and you get a real experiment.

?check | A chain with 80 shops wants to know if longer opening hours raise profit, and it can choose which shops change. What is the best plan? | Change all of the shops and compare with last year | Change the shops whose managers ask for it | Choose 40 shops by lot, change them and compare | Match shops that already changed with others, on as many columns as possible | 2 | A random choice is possible here and gives the cleanest answer.

---
**What do you say to a manager?** Not "the propensity score weighted estimate is significant". Say five things in plain words: the answer, the comparison, the range, the biggest doubt, and the next step. Here is an invented example:

> **Keep the loyalty programme for now, and test it in the autumn**
>
> The programme brings in about 7 euros more per member each month and costs 3. Members spend 41 euros more than other customers, but most of that was there before they joined.
>
> We compared the change in spend of members with that of similar non-members. The likely range is 5 to 9 euros. Before the launch both groups moved together.
>
> Our main doubt: people may join just when they plan to buy more. We could not check this.
>
> **Next step:** in September, invite a random half of new customers.

Decide with the **range**, not only with the middle. If the whole range is above the cost, keep the programme. If it is all below, stop. If the cost lies inside, the honest answer is "we do not know yet", and an experiment is worth its price.

?check | The effect is 4 euros, with a range from −1 to 9. The programme costs 3 euros. What do you recommend? | Keep it, because 4 is more than 3 | Test it, because the cost lies inside the range | Stop it, because the range includes zero | Keep it, because the upper end is three times as large as the cost | 1 | Both a loss and a clear gain fit the data.

---
drill | trust

=== mistakes | Mistakes to watch for
- **Comparing users with non-users.** Ask first why some of them got it.
- **Believing that more data removes bias.** It only makes a wrong number more exact.
- **Holding everything constant.** Leave out what came after the treatment.
- **Analysing only repliers or survivors.** This creates false links.
- **Comparing only before and after.** Find a control group.
- **Using DiD without looking at the time before.** Plot both lines and run a placebo test.
- **Counting every week of a shop as new information.** The shop is the unit.
- **Not saying for whom the effect holds.** Members, everybody, people near the limit and compliers differ.
- **Trusting a good balance table completely.** It shows only what you measured.
- **Using one bandwidth.** Show several.
- **Dividing by a very small push.** A weak instrument gives wild answers.
- **Hiding the main doubt.** Name it.

=== summary | Summary
| Idea | Remember |
|---|---|
| potential outcomes | with and without; only one can be seen |
| ATE, ATT | effect for everybody; effect for those who got it |
| selection bias | simple gap = ATT + bias |
| a coin | balances measured and unmeasured factors |
| confounder, mediator, collider | hold constant; leave out; leave out |
| DiD | change of treated − change of control |
| propensity score | probability of the treatment from earlier features |
| IPW | weight 1 / P(own group); check SMD under 0.1 and overlap |
| regression discontinuity | the jump at a limit; only valid near it |
| Wald ratio | difference in outcome ÷ difference in treatment |
| placebo test | the true effect is zero; you should find nothing |
| sensitivity | bias = how much more common × what it adds |
| decision | compare the whole range with the cost |

**Interview questions.** *Why not just compare users with non-users?* They differ in other ways, so the gap mixes the effect with selection bias. *When do you use difference-in-differences?* When one group got the treatment at a known time, another did not, and both moved together before. *What does a propensity score add?* I can check balance and overlap before I look at the outcome. It does not handle unmeasured confounders. *How do you find the effect of a feature that people choose to use?* I randomise the invitation and use the Wald ratio. *How sure are you?* I give the range, the placebo tests, and how strong a hidden factor would have to be to change the decision.

=== exam | Causal analysis exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: did the loyalty programme work?
A shop started a loyalty programme two years ago. Marketing says that members spend much more. You have one row per customer in the DataFrame `df`:

- `member`: 1 if the customer joined, 0 if not
- `segment`: `"light"`, `"regular"` or `"heavy"`, fixed before the start
- `earlier`, `before`: monthly spend two years and one year before the start
- `after`: monthly spend one year after the start

Write six functions with numpy and pandas. The *change* of a customer is `df[end] - df[start]`. Round results to 2, **only at the end**. Variances use `ddof=1`, the pandas default.

1. `naive(df)`: the mean of `after` for members minus the mean for non-members.
2. `did(df, start="before", end="after")`: the mean change of members minus the mean change of non-members.
3. `matched(df, start="before", end="after")`: the DiD inside each segment, then the mean of these, weighted by the number of members. Use only segments with **at least two members and at least two non-members**. At least one such segment always exists.
4. `balance(df, col)`: the standardised mean difference of the column `col`: (mean of members − mean of non-members) ÷ √((variance of members + variance of non-members) / 2). If the bottom is 0, return `0.0`.
5. `interval(df, start="before", end="after")`: a tuple `(low, high)`, the unrounded `matched` result ± 1.96 × SE. In each used segment, V = (variance of the members' changes ÷ number of members) + (variance of the non-members' changes ÷ number of non-members). SE = √(Σ w² × V), where w is the segment's share of all members in the used segments.
6. `verdict(df, cost)`: a text. Use the rounded results of the functions above, and check the rules below in this order.

- The interval for `start="earlier"` and `end="before"` does not contain 0 (its low end is above 0 or its high end is below 0): return `"Do not decide yet: the groups were already moving apart"`.
- The low end of `interval(df)` is **above** the cost: `"Keep it: 7.20 per member (95% CI 4.90 to 9.50), cost 3.00"`.
- The high end is **below** the cost: the same text, but it starts with `"Stop it: "`.
- Otherwise, also when an end is equal to the cost: the same text, but it starts with `"Run an experiment: "`.

The first number is `matched(df)`, and all numbers in the text have two decimals.

project | loyaltyreport

