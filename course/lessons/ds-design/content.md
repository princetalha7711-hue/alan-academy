=== why | Did the reminder work?
A health group wants fewer missed appointments. Patients may sign up for a text reminder. Later the manager compares: 11.0% of the patients with reminders missed their appointment, against 20.9% of the others. "The reminder cuts missed appointments by 10 points. Let us buy it for everybody."

An analyst asks for one change: next time, let **chance** choose who gets the reminder.

```python
import numpy as np
rng = np.random.default_rng(14)
n = 100_000
care = rng.uniform(0, 1, n)                    # how organised a patient is: we cannot see this
usual = 0.30 - 0.25 * care                     # chance to miss without a reminder

def miss_rate(reminded):                       # a reminder takes off 3 points
    missed = rng.random(n) < usual - 0.03 * reminded
    return missed[reminded].mean() * 100, missed[~reminded].mean() * 100

chose = rng.random(n) < 0.1 + 0.8 * care       # organised patients sign up more often
coin = rng.permutation(n) < n // 2             # half of the patients, chosen by chance
for name, group in [("patients chose", chose), ("chance chose", coin)]:
    a, b = miss_rate(group)
    print(f"{name:15} reminder {a:4.1f}%  no reminder {b:4.1f}%  difference {a - b:+.1f}")
```

The data is invented, so we know the truth: the reminder takes off exactly 3 points. Organised people sign up more often, and they miss fewer appointments anyway. The first comparison measured the **people** as well as the reminder. The second measured the reminder.

No later analysis could fully repair the first data set, because nobody recorded how organised each patient was. So **design**, the decisions you make *before* you collect data, comes first. Experiments show what works. Surveys show what people do or think. This lesson teaches methods, not medical advice.

?check | Why did the first comparison show 10 points and not 3? | Organised patients signed up more often, and they miss less anyway | The sample was too small | The reminder works much better for all those people who asked for it | The second comparison had more patients | 0 | The two groups already differed before any reminder was sent.

=== experiment | A fair experiment
In an **experiment** you decide who gets what, and then compare.

| Word | Meaning | Example |
|---|---|---|
| **treatment** | what you want to test | a text reminder |
| **control** | what you compare it with, in the same weeks | the usual letter |
| **unit** | what gets assigned to a group | one patient |
| **outcome** | what you measure at the end | missed, yes or no |

The groups are called **arms**. **Randomisation** means that chance decides the arm, as in a lottery. Giving the text to everybody who comes in the morning is not random: morning patients may be older. In Python, `rng.permutation(patients)` mixes the list; the first half gets the treatment.

Chance balances **everything** between the arms, on average: age, income, and also what nobody measured. But this needs enough units.

```figure Chance balances age, if the trial is large enough
n = np.array([10, 20, 50, 100, 200, 500, 1000, 2000]); s = 15 * 2 / np.sqrt(n); fig, ax = plt.subplots(figsize=(5.4, 3.2)); x = np.arange(len(n))
ax.plot(x, 1.96 * s, color="#8A92A6", lw=2, marker="o", ms=4); ax.plot(x, .6745 * s, color="#2F5BD3", lw=2.6, marker="o", ms=5)
ax.text(1.5, 11.8, "1 trial in 20 has a larger gap", fontsize=10.5, color="#5d6577"); ax.text(.05, .7, "typical gap", fontsize=10.5, color="#2F5BD3", weight="bold")
ax.set_xticks(x, [f"{v:,}" for v in n], fontsize=10); ax.tick_params(axis="y", labelsize=10); ax.set_ylim(0, 20); ax.set_yticks([0, 5, 10, 15, 20]); ax.set_xlabel("patients in the trial", fontsize=10.5); ax.set_ylabel("gap in mean age (years)", fontsize=10.5)
ax.set_title("The gap between the groups shrinks", fontsize=12, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

The figure assumes that ages have an SD of 15 years. With 20 patients, the arms typically differ by 4.5 years in mean age. With 2,000 it is half a year. To halve the gap, you need four times as many units.

!def Randomisation | Letting chance alone decide which unit gets which treatment. No property of the unit, and no person's wish, can influence the decision.

?check | Which assignment is random? | Patients with an even house number get the text | A computer draws half of the patient list by chance | The nurse gives the text to patients who seem to need it | The first 200 patients on Monday get the text, and the next 200 do not | 1 | Only the draw gives every patient the same chance, whatever the patient is like.

---
People react to *being treated*, not only to the treatment. Here are invented results for a pain cream, on a scale from 0 to 100:

| Group | Pain falls by |
|---|---|
| no treatment | 12 points (pain often gets better with time) |
| cream without the active part | 20 points |
| cream with the active part | 25 points |

"Pain fell by 25 points" is true but misleading. The fair comparison is with the cream that only *looks* active, the **placebo**: the active part adds **5** points.

This works only if people do not know which cream they have. That is **blinding**. In a *single-blind* trial the patients do not know. In a *double-blind* trial the staff who treat and measure them do not know either.

If you cannot hide the treatment, choose an outcome that needs no opinion, such as "came or did not come".

!def Placebo | A treatment that looks real but has no active part. It shows how much of a change comes from time, attention and expectation.

?check | Stress falls by 30 points with a pill, by 22 with a placebo and by 10 without treatment. What does the active part add? | 30 points | 20 points | 8 points | 62 points, because the falls of all three groups are added | 2 | Compare with the group that differs only in the active part: 30 − 22 = 8.

---
**The unit is what you assign, and it is also what you count.** Here are ten patients, five in each arm. The treatment does nothing. Each patient measures blood pressure 30 times.

```python
import numpy as np
rng = np.random.default_rng(2)
person = rng.normal(130, 12, 10)               # ten patients, no real effect
readings = person[:, None] + rng.normal(0, 4, (10, 30))
a, b = readings[:5], readings[5:]
diff = a.mean() - b.mean()
wrong = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
ma, mb = a.mean(axis=1), b.mean(axis=1)        # one number per patient
right = np.sqrt(ma.var(ddof=1) / 5 + mb.var(ddof=1) / 5)
print(f"difference: {diff:.1f} mmHg")
print(f"300 readings: SE {wrong:.1f}, so {abs(diff / wrong):.1f} standard errors from zero")
print(f"10 patients:  SE {right:.1f}, so {abs(diff / right):.1f} standard errors from zero")
```

The 300 readings make the difference look very sure. But 30 readings from one person are not 30 people. So calculate **one number per unit**, then compare those.

?check | Six schools are assigned by chance to a new or an old lunch menu, and 3,000 pupils are weighed. How many units are there? | 3,000 | 6 | 2 | 3,006, because the schools and the pupils both count | 1 | Chance made six decisions, one for each school.

---
In real trials, some people never read the text. Should you compare only the readers with the control group? In this simulation, reading helps by 5 points:

```python
import numpy as np
rng = np.random.default_rng(9)
n = 40_000
care = rng.uniform(0, 1, n)
sent = rng.permutation(n) < n // 2                       # chance decides who is assigned
read = sent & (rng.random(n) < 0.3 + 0.6 * care)         # organised people read the text
missed = rng.random(n) < 0.30 - 0.25 * care - 0.05 * read
rate = lambda who: missed[who].mean() * 100
print(f"assigned to text: {rate(sent):.1f}%   control: {rate(~sent):.1f}%")
print(f"as assigned:      {rate(sent) - rate(~sent):+.1f} points")
print(f"readers only:     {rate(read) - rate(~sent):+.1f} points")
```

"Readers only" gives −6.6, more than the true effect of reading, because readers are more organised. Chance made the arms, but it did not choose *the readers*. So keep everybody in the arm where chance put them. This **intention-to-treat** analysis answers the manager's question: what happens if we *send* the text to everybody?

!def Intention-to-treat | Comparing all units in the arm to which they were assigned, whether or not they used the treatment. It keeps the balance that randomisation created.

?check | Of 500 people assigned to a gym programme, 200 never go. Who is in the treatment group of the analysis? | Only the 300 who went | The 300 who went, while the other 200 move to the control group | All 500 | Only the people who went every week | 2 | People who go differ from people who do not. Moving or removing them destroys the balance.

---
drill | experiment

=== blocks | Blocks and pairs: less noise for free
In the City clinic people wait 20 minutes, in the Hill clinic 65. If chance puts more Hill patients into one arm, that arm looks slow, whatever the treatment does. To prevent this, put similar units into groups, called **blocks**, and randomise **inside each block**.

```anim Chance works inside each block
A = lambda *v: np.array(v, dtype=object); c = A("City", "City", "City", "City", "Hill", "Hill")
F("Six patients. The clinics are very different, so the clinic is the block.", T("block = clinic"), P("clinic", c), P("patient", [1, 2, 3, 4, 5, 6]))
F("One simple draw over all six could go like this: both Hill patients get the new system (N), and none is left for the old one (O).", T("chance over everybody"), P("clinic", c), P("arm", A("N", "O", "O", "O", "N", "N"), hl=[(0, 4), (0, 5)]))
F("With blocks, start with the City. Mix its four patients. The first two get N, the others O.", T("rng.permutation([1, 2, 3, 4])"), P("mixed", [3, 1, 4, 2]), O("→"), P("arm", A("N", "N", "O", "O"), hl=np.ones(4, bool)))
F("Do the same in the Hill clinic, with its own draw.", T("rng.permutation([5, 6])"), P("mixed", [6, 5]), O("→"), P("arm", A("N", "O"), hl=np.ones(2, bool)))
F("Both arms now have two City patients and one Hill patient. Chance still decided about each person.", T("the result"), P("clinic", c), P("arm", A("N", "O", "N", "O", "O", "N"), mark=np.ones(6, bool)))
```

```python
import numpy as np, pandas as pd
df = pd.DataFrame({"patient": [f"P{i:02}" for i in range(1, 13)],
                   "clinic": ["City"] * 6 + ["Port"] * 4 + ["Hill"] * 2})
rng = np.random.default_rng(6)
df["arm"] = ""
for clinic, rows in df.groupby("clinic").groups.items():
    mixed = rng.permutation(rows)
    half = len(mixed) // 2
    df.loc[mixed[:half], "arm"] = "new"
    df.loc[mixed[half:], "arm"] = "old"
print(pd.crosstab(df["clinic"], df["arm"]))
```

In medical trials this is called **stratified randomisation**.

!def Block | A group of units that are similar before the experiment starts, such as the patients of one clinic. Randomising inside each block keeps the arms equal on that property.

?check | You test a shop display in 10 large and 10 small shops. What does blocking by size do? | It leaves out the small shops | It gives each arm 5 large and 5 small shops | It gives all of the large shops to one arm | It lets the large shops choose first, and then the small ones | 1 | Chance still chooses which shops get the display, but the numbers in each arm are fixed.

---
What do you gain? Repeat the same trial 4,000 times with each design, and look at how much the answer moves. The new system really saves 5 minutes.

```python
import numpy as np
rng = np.random.default_rng(1)
clinic = np.repeat([0, 1, 2, 3], 20)                     # 4 clinics, 20 patients each
level = np.array([20, 30, 45, 65])[clinic]               # usual waiting time in minutes
simple, blocked = [], []
for _ in range(4000):
    base = level + rng.normal(0, 8, 80)
    t = rng.permutation(80) < 40                         # chance over everybody
    simple.append((base[t] - 5).mean() - base[~t].mean())
    t = np.concatenate([rng.permutation(20) < 10 for _ in range(4)])   # in each clinic
    blocked.append((base[t] - 5).mean() - base[~t].mean())
for name, r in [("simple", simple), ("blocked", blocked)]:
    print(f"{name:8} mean {np.mean(r):5.2f}   spread (SD) {np.std(r):.2f}")
print("variance ratio:", round(np.var(simple) / np.var(blocked), 1))
```

```figure The same 80 patients: blocking gives a sharper answer
rng = np.random.default_rng(1); level = np.repeat([20, 30, 45, 65], 20); S, B = [], []
for _ in range(4000):
    base = level + rng.normal(0, 8, 80); t = rng.permutation(80) < 40; S.append((base[t] - 5).mean() - base[~t].mean()); t = np.concatenate([rng.permutation(20) < 10 for _ in range(4)]); B.append((base[t] - 5).mean() - base[~t].mean())
fig, ax = plt.subplots(figsize=(5.4, 3.2)); k = np.arange(-20, 11, 1); ax.hist(B, bins=k, color="#2F5BD3"); ax.hist(S, bins=k, histtype="step", color="#16171B", lw=1.8)
ax.axvline(-5, color="#B42318", lw=1.4, ls="--"); ax.set_ylim(0, 1120); ax.text(-5.4, 1035, "truth: −5", ha="right", fontsize=10.5, color="#B42318"); ax.text(-2.2, 760, "blocked", fontsize=11, color="#2F5BD3", weight="bold"); ax.text(.6, 260, "simple", fontsize=11, color="#16171B")
ax.set_yticks([]); ax.tick_params(axis="x", labelsize=10); ax.set_xlabel("estimated change in waiting time (minutes)", fontsize=10.5); ax.set_title("4,000 trials with each design", fontsize=12, loc="left"); ax.spines[["top", "right", "left"]].set_visible(False)
```

Both designs are right on average. But the simple answers have an SD of 4.3 minutes, so more than one trial in ten suggests that the new system is *slower*. With blocks the SD is 1.8. The variance is 5.6 times smaller: the simple design would need about 5.6 times as many patients for the same precision.

Block on what is strongly linked to the **outcome**. And tell the analysis about the blocks: if you ignore them, the standard error is usually too large, and the gain is lost.

?check | Which property is best to block on in a trial about exam marks? | The colour of the school bag | The day of the week of the birthday | Last year's mark | The first letter of the family name | 2 | Last year's mark is strongly linked to this year's, so blocking removes much of the noise.

---
The smallest block has two units: a **matched pair**, for example two shops with nearly the same sales. A coin decides which one gets the treatment. Then you analyse the **differences inside the pairs**.

```anim Six pairs of clinics: look at the differences
old = np.array([31, 44, 25, 58, 39, 50]); new = np.array([27, 41, 22, 51, 37, 45]); d = new - old
F("Waiting minutes in six pairs of similar clinics. In each pair a coin chose who gets the new system.", T("one column per pair"), P("old", old), P("new", new))
F("The clinics are very different from each other: from 25 to 58 minutes. As two separate groups, the difference has a standard error of 6.7 minutes.", T("compare the two means"), P("mean old", round(old.mean(), 1)), P("mean new", round(new.mean(), 1)), P("SE", 6.7, hl=True))
F("Now subtract inside each pair. The large differences between clinics disappear.", T("d = new - old"), P("d", d, hl=np.ones(6, bool)))
F("The mean difference is the same, −4. But the six differences are close together.", T("d.mean(), d.std(ddof=1)"), P("mean", d.mean(), hl=True), P("SD", round(d.std(ddof=1), 2)))
F("Standard error: 1.79 / √6 = 0.73, about nine times smaller. The same data gives a clear answer.", T("d.std(ddof=1) / 6 ** 0.5"), P("change", -4.0, mark=True), P("SE", .73, mark=True))
```

With the pairs, −4 is 5.5 standard errors from zero. Without them it is only 0.6.

A pair can also be one person who tries both versions. Then the first version can influence the second, because people get tired or learn. Let a coin decide the order for each person.

!def Matched pairs | A design with blocks of two similar units, or the same unit measured twice. Chance decides who gets which treatment, and the analysis uses the differences inside the pairs.

?check | 20 people test two keyboards, and everybody starts with keyboard A. What is the problem? | There are too many people | Practice makes the second keyboard look better | A person may only be measured once | The differences inside one person can never be compared | 1 | The order is mixed with the keyboard. A coin should decide which one each person tries first.

---
After the draw, check the arms with a **balance table**. A p-value is of no use here: the draw was random, so any gap came from chance. Ask whether the gap is *large*, with the **standardised mean difference**:

SMD = (mean of A − mean of B) / √((variance of A + variance of B) / 2)

```python
import pandas as pd
def smd(a, b):
    return (a.mean() - b.mean()) / ((a.var() + b.var()) / 2) ** 0.5

t = pd.DataFrame({"age": [34, 51, 47, 62, 58, 40], "visits": [2, 5, 3, 6, 4, 1]})
c = pd.DataFrame({"age": [36, 49, 50, 60, 55, 43], "visits": [1, 2, 3, 3, 2, 1]})
for col in t:
    print(f"{col:7} {t[col].mean():5.1f} against {c[col].mean():5.1f}"
          f"   SMD {smd(t[col], c[col]):+.2f}")
```

Many analysts look closer when an SMD is beyond ±0.1. Age is fine here. The number of visits is not: the arms differ by a whole standard deviation. You can hold visits constant with a regression (lesson 11), if your plan says so.

When blocks have different sizes, calculate the effect inside each block and take the average **weighted by block size**:

```python
import pandas as pd
df = pd.DataFrame({"clinic": ["City", "Port", "Hill"], "n": [600, 300, 100],
                   "reminder": [0.12, 0.20, 0.24], "control": [0.16, 0.26, 0.26]})
df["diff"] = (df["reminder"] - df["control"]) * 100
weight = df["n"] / df["n"].sum()
print(df.round(2))
print("effect for all patients:", round((weight * df["diff"]).sum(), 1), "points")
```

!def Standardised mean difference (SMD) | The gap between two group means, measured in standard deviations. It shows whether a gap is large, and it does not depend on the sample size.

?check | Two blocks have effects of −2 points (900 patients) and −10 points (100 patients). What is the effect for all patients? | −6 points | −12 points | −2.8 points | −10 points, because the larger effect counts | 2 | Weight by size: 0.9 × (−2) + 0.1 × (−10) = −2.8.

---
drill | blocks

=== factorial | Two questions in one experiment
The health group has two ideas: a text and a phone call. One trial with **four cells** can test both. Chance decides about the text *and* about the call:

| missed | no call | call |
|---|---|---|
| **no text** | 20% | 15% |
| **text** | 16% | 5% |

This is a **2×2 factorial design**. A "factor" is something you vary: here text and call.

```python
import pandas as pd
miss = pd.DataFrame({"no call": [20, 16], "call": [15, 5]}, index=["no text", "text"])
text = miss.loc["text"] - miss.loc["no text"]
call = miss["call"] - miss["no call"]
print("effect of the text, without and with a call:", text.tolist())
print("effect of the call, without and with a text:", call.tolist())
print("main effects: text", text.mean(), " call", call.mean())
print("interaction:", text["call"] - text["no call"])
```

The **main effect** of the text is its average effect over both levels of the call: (−4 − 10) / 2 = −7 points.

With 400 patients, 100 in each cell, all 400 answer the question about the text, and *the same* 400 answer the question about the call. Two separate trials with the same precision would need 800.

!def Factorial design | An experiment that varies two or more factors at the same time and uses all their combinations. A 2×2 design has two factors with two levels each.

?check | Sales are 100 with no change, 110 with a sign, 120 with music and 130 with both. What is the main effect of the sign? | 30 | 20 | 15, the average of the sign and the music | 10 | 3 | The sign adds 10 without music and 10 with music. The average is 10.

---
The text takes off 4 points alone, but 10 points together with a call. When the effect of one factor **depends on the other**, there is an **interaction**.

```anim The interaction is a difference of differences
m = np.array([[20, 16], [15, 5]]); d = lambda v: pd.DataFrame(v, columns=["no text", "text"], index=["no call", "call"])
F("The share of missed appointments in the four cells, in percent.", T("four cells"), P("missed %", d(m)))
F("First row: without a call, the text takes off 4 points.", T("16 - 20"), P("missed %", d(m), hl=np.array([[1, 1], [0, 0]], bool)), O("→"), P("effect", -4, hl=True))
F("Second row: with a call, the text takes off 10 points.", T("5 - 15"), P("missed %", d(m), hl=np.array([[0, 0], [1, 1]], bool)), O("→"), P("effect", -10, hl=True))
F("The average of the two is the main effect. It is −7, but no patient group has exactly this effect.", T("(-4 + -10) / 2"), P("main effect", -7.0, mark=True))
F("The difference of the two is the interaction: the text does 6 points more when there is also a call.", T("-10 - (-4)"), P("interaction", -6, mark=True))
```

```figure Parallel lines: no interaction. Different slopes: interaction
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
for a, lo, t in zip(ax, [(15, 11), (15, 5)], ["No interaction", "Interaction"]):
    a.plot([0, 1], [20, 16], color="#8A92A6", lw=2.4, marker="o"); a.plot([0, 1], lo, color="#2F5BD3", lw=2.8, marker="o"); a.set_xticks([0, 1], ["no text", "text"], fontsize=11); a.set_xlim(-.25, 1.25); a.set_ylim(0, 24); a.tick_params(axis="y", labelsize=10.5)
    a.set_title(t, fontsize=12); a.text(.6, 18.5, "no call", fontsize=11, color="#5d6577", ha="center", va="bottom"); a.text(.42, sum(lo) / 2 - 3.6, "call", fontsize=11, color="#2F5BD3", weight="bold", ha="center"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("missed appointments (%)", fontsize=11)
```

If the effects simply added up, both together would give 20 − 4 − 5 = 11% missed, not 5%. The two ideas help each other, so decide about them **together**. When an interaction is large, report all four cells.

Interactions are hard to find: with equal cells, the standard error of an interaction is **twice** that of a main effect. For the same precision you need **four times** as many units. So if a normal-sized trial shows no clear interaction, write "we could not tell", not "there is none".

!def Interaction | The effect of one factor depends on the level of another. In a 2×2 design it is the difference between the two effects of one factor.

?check | A discount adds 10 sales on weekdays and 40 at weekends. What is the interaction? | 25 | 50 | 30 | 10, the part that both kinds of day share | 2 | It is the difference of the two effects: 40 − 10 = 30. The average, 25, is the main effect.

---
Sometimes you cannot assign single patients: new software changes a whole clinic. Then chance assigns **whole groups**, called **clusters**.

Patients of one clinic are alike, so one more patient from the same clinic tells you less than one from a new clinic. The **intracluster correlation** (ICC) measures this: the share of all variation that lies *between* clusters. For clusters of m people:

**design effect** = 1 + (m − 1) × ICC

Take 20 clinics with 100 patients each and an ICC of 0.05. The design effect is 1 + 99 × 0.05 = 5.95, so the 2,000 patients are worth 2,000 / 5.95 = 336 independent ones. With 100 clinics of 20 patients it is 1.95, and the same 2,000 patients are worth 1,026.

```figure More patients per clinic help less and less: 20 clinics
m = np.arange(1, 301); fig, ax = plt.subplots(figsize=(5.4, 3.3))
for r, c, y in [(.01, "#8A92A6", 1530), (.05, "#2F5BD3", 445), (.2, "#16171B", 130)]:
    ax.plot(m, 20 * m / (1 + (m - 1) * r), color=c, lw=2.4); ax.text(296, y, f"ICC {r:g}", fontsize=10.5, color="#5d6577" if r == .01 else c, ha="right", weight="bold" if r == .05 else "normal")
ax.plot(m[:95], 20 * m[:95], color="#B9BDC7", lw=1.5, ls="--"); ax.text(100, 1790, "if all were independent", fontsize=10, color="#5d6577", ha="left"); ax.set_ylim(0, 1950); ax.set_xlim(0, 302)
ax.tick_params(labelsize=10); ax.set_xlabel("patients in each clinic", fontsize=10.5); ax.set_ylabel("worth: independent patients", fontsize=10.5); ax.set_title("The curve soon becomes flat", fontsize=12, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

The worth can never pass the number of clusters ÷ ICC: here 20 / 0.05 = 400. So take **more clusters, not more people per cluster**.

!def Intracluster correlation (ICC) | The share of the total variation that lies between clusters. 0 means that members of a cluster are no more alike than strangers, 1 that they are identical.

!def Design effect | How many times more people a design needs than a simple random one for the same precision. For equal clusters of m people it is 1 + (m − 1) × ICC.

?check | A trial has 30 villages with 41 people each, and the ICC is 0.1. What is the design effect? | 4.1 | 3 | 41, one for each person in a village | 5 | 3 | 1 + (41 − 1) × 0.1 = 5. The 1,230 people are worth 246 independent ones.

---
What if you ignore the clusters? Here are 1,000 trials in which the treatment does **nothing**. A correct test at the 5% level raises a false alarm in about 5% of them.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(8)
level = rng.normal(0, 3, (1000, 12, 1))                  # 12 clinics, each with its own level
y = level + rng.normal(0, 10, (1000, 12, 50))            # 50 patients in each clinic
a, b = y[:, :6], y[:, 6:]                                # 6 clinics in each arm
wrong = stats.ttest_ind(a.reshape(1000, 300), b.reshape(1000, 300), axis=1).pvalue
right = stats.ttest_ind(a.mean(axis=2), b.mean(axis=2), axis=1).pvalue
print("ICC:", round(3 ** 2 / (3 ** 2 + 10 ** 2), 3))
print(f"false alarms, 600 patients as if independent: {(wrong < 0.05).mean():.0%}")
print(f"false alarms, 12 clinic means:                {(right < 0.05).mean():.0%}")
```

More than one trial in three announces an effect that does not exist, although the ICC is only 0.083. The repair is the one you know: **analyse the unit that was assigned**. Take one mean per clinic, then compare the clinics.

?check | One hospital gets a new system, another keeps the old one. 10,000 patients are measured. What do you learn about the system? | Very little: the two hospitals may differ anyway | The effect is certain, thanks to 10,000 patients | The effect is half of the difference | Enough, after dividing by the design effect | 0 | Only two units were assigned. Any other difference between the hospitals looks exactly like an effect.

---
drill | factorial

=== survey | Whom do you ask?
A **survey** asks how things *are*, for example how many patients are satisfied. You lose people at every step:

| Step | Example | What can go wrong |
|---|---|---|
| **population**: everyone you want to know about | all 20,000 patients | not clearly defined |
| **frame**: the list you draw from | 15,000 email addresses | people without email are missing |
| **sample**: the people you invite | 1,000 drawn by chance | chosen because they were near |
| **respondents**: the people who answer | 400 answers | angry people answer more often |

A larger sample reduces random error (lesson 6). It does not repair the losses in this table: they cause **bias**. So check the frame first: who is missing, who is on it twice, who has left?

!def Sampling frame | The list from which the sample is drawn, such as a patient register. People who are not on it can never be chosen.

?check | A bank wants to know what all its customers think and draws 2,000 users of its app. What is the main problem? | 2,000 people are too few | The draw was random | The bank did not ask all of the people who use its app | Customers without the app have no chance to be asked | 3 | The frame leaves out part of the population. Asking every app user would leave out the same people.

---
Lesson 6 introduced random, stratified and cluster samples. Two more are common. A **systematic** sample takes every k-th item after a random start. It is easy, but dangerous if the list has a rhythm. A **quota** sample fills fixed numbers, such as 50 men and 50 women, with anyone the interviewer finds. It is *not* random.

In a **stratified** sample, how many people do you take from each group? The simple answer is a number **proportional** to its size. But a group with very different members needs more. The most precise split, **Neyman allocation**, follows *size × standard deviation*:

```python
import numpy as np, pandas as pd
s = pd.DataFrame({"size": [6000, 3000, 1000], "sd": [10, 20, 60]},
                 index=["basic", "plus", "business"])      # sd: monthly spending, euros
n = 300
s["proportional"] = (n * s["size"] / s["size"].sum()).round().astype(int)
product = s["size"] * s["sd"]
s["by spread"] = (n * product / product.sum()).round().astype(int)
print(s)
share = s["size"] / s["size"].sum()
for plan in ["proportional", "by spread"]:
    se = np.sqrt((share ** 2 * s["sd"] ** 2 / s[plan]).sum())
    print(f"{plan:13} SE of the mean: {se:.2f} euros")
```

Business customers are 10% of the company but get a third of the interviews, and the error falls from 1.34 to 1.04 euros. The sample no longer looks like the company. So combine the group means with the **true shares**, not with the shares in the sample.

---
How many people do you invite? Start with lesson 6: n = 1.96² × p(1 − p) / margin². Then three steps:

1. **Small population of N people:** n / (1 + (n − 1) / N).
2. **Design effect:** multiply, if you draw clusters or use weights.
3. **Response rate:** divide, because many people will not answer.

```anim From 385 answers to 1,209 invitations
F("A margin of ±5 points at 95% confidence, with the safest guess p = 0.5.", T("1.96 ** 2 * 0.25 / 0.05 ** 2"), P("n", 384.16, hl=True))
F("The company has only 2,000 members, so each answer covers a larger part of them.", T("384.16 / (1 + 383.16 / 2000)"), P("before", 384.16), O("→"), P("n", 322.4, hl=True))
F("We draw whole departments. The design effect is 1.5, so we need half as many again.", T("322.4 * 1.5"), P("n", 322.4), O("×"), P("deff", 1.5), O("="), P("answers", 483.6, hl=True))
F("Only 40% of the invited people will answer. Divide, then round up at the very end.", T("math.ceil(483.6 / 0.40)"), P("answers", 483.6), O("÷"), P("response", .4), O("="), P("invitations", 1209, mark=True))
```

```python
import math
def invitations(margin, population, deff=1.0, response=1.0, p=0.5):
    n0 = 1.96 ** 2 * p * (1 - p) / margin ** 2           # large population
    n = n0 / (1 + (n0 - 1) / population)                 # finite population
    return math.ceil(n * deff / response)

print("simple case:           ", invitations(0.05, 10**9))
print("only 2,000 members:    ", invitations(0.05, 2000))
print("and design effect 1.5: ", invitations(0.05, 2000, 1.5))
print("and 40% response:      ", invitations(0.05, 2000, 1.5, 0.4))
```

?check | You need 300 answers and expect 25% of people to respond. How many do you invite? | 375 | 1,200 | 75 | 325, because 25 more are needed | 1 | Divide by the response rate: 300 / 0.25 = 1,200.

---
More invitations bring more answers, but not better ones. Suppose 70% of the customers are satisfied, and unhappy people answer twice as often:

```python
import numpy as np
rng = np.random.default_rng(12)
for invited in [500, 5_000, 50_000]:
    happy = rng.random(invited) < 0.70                   # true share of satisfied customers
    answers = rng.random(invited) < np.where(happy, 0.20, 0.40)       # unhappy answer more
    p, n = happy[answers].mean(), answers.sum()
    print(f"{invited:6} invited, {n:5} answers: {p * 100:.1f}% satisfied "
          f"± {196 * (p * (1 - p) / n) ** 0.5:.1f}")
```

The margin becomes tiny, and the answer is still 16 points too low. The largest survey is **precisely wrong**. This is **nonresponse bias**:

bias = (share who do not answer) × (mean of those who answer − mean of those who do not)

A low response rate does harm only when the silent people are *different*. You cannot see that in the answers. So keep the survey short, send reminders and phone a random part of the silent people.

!def Nonresponse bias | An error that appears when the people who do not answer differ, on the thing you measure, from those who do.

?check | 40% answer a survey, and 80% of them are satisfied. A phone check finds 60% among the silent people. How large is the bias? | +12 points | +20 points | +8 points | 0 points, because the phone check was made | 0 | 0.60 × (80 − 60) = 12. The true share is 0.4 × 80 + 0.6 × 60 = 68.

---
If you know the true group sizes, **weights** correct part of the problem:

weight = share in the population / share among the answers

```anim Give each age group its true weight
g = ["under 40", "40 to 64", "65+"]; f = lambda v: pd.DataFrame([v], columns=g, index=["share"]); a = np.array([.2, .3, .5]); p = np.array([.4, .35, .25]); s = np.array([.8, .7, .4])
F("Of 500 answers, half come from people of 65 and more. In the population they are only a quarter.", T("who answered, who exists"), P("answers", f(a)), P("population", f(p)))
F("Divide. A young answer counts double, an older one counts half.", T("population / answers"), P("weight", f((p / a).round(2)), hl=np.ones((1, 3), bool)))
F("Satisfaction is very different in the three groups.", T("satisfied"), P("satisfied", f(s)))
F("Raw: every answer counts the same. Too many older people pull the result down.", T("0.2 * 0.8 + 0.3 * 0.7 + 0.5 * 0.4"), P("raw", round((a * s).sum(), 3), hl=True))
F("Weighted: every group counts as much as it does in the population.", T("0.4 * 0.8 + 0.35 * 0.7 + 0.25 * 0.4"), P("weighted", round((p * s).sum(), 3), mark=True))
```

```python
import pandas as pd
d = pd.DataFrame({"answers": [100, 150, 250], "satisfied": [0.80, 0.70, 0.40],
                  "population": [0.40, 0.35, 0.25]}, index=["under 40", "40 to 64", "65 and over"])
d["sample"] = d["answers"] / d["answers"].sum()
d["weight"] = d["population"] / d["sample"]
print(d.round(2))
print("raw:     ", round((d["sample"] * d["satisfied"]).sum() * 100, 1), "%")
print("weighted:", round((d["population"] * d["satisfied"]).sum() * 100, 1), "%")
total, squares = (d["answers"] * d["weight"]).sum(), (d["answers"] * d["weight"] ** 2).sum()
print("500 answers are worth about", round(total ** 2 / squares))
```

Weights make the result noisier: by the formula (Σw)² / Σw², these 500 answers are worth about 375. And weights for age repair age only. If mostly unhappy people answered *inside* each age group, the result is still wrong.

!def Survey weight | A number that says how much one answer counts: the group's share in the population divided by its share among the answers.

?check | Women are 50% of the staff and 25% of the answers. What weight does each woman's answer get? | 2 | 0.5 | 1 | 25, the difference between the two percentages | 0 | Population share ÷ answer share = 0.50 / 0.25 = 2.

---
drill | survey

=== questions | What do you ask, and what will you do with it?
The best sample cannot save a bad question.

| Problem | Bad question | Better |
|---|---|---|
| **leading** | How helpful was our friendly team? | How helpful or unhelpful was our team? |
| **two in one** | Was the visit quick and pleasant? | Two questions: time, friendliness |
| **vague** | Do you visit us often? | How many times did you visit us in the last 3 months? |
| **memory** | How many letters did you get in 2024? | Did you get a letter from us in the last 4 weeks? |
| **sensitive** | Do you take your medicine correctly? | Many people miss a dose. On how many of the last 7 days did you miss one? |

People like to give answers that make them look good. This is **social desirability bias**. A neutral introduction and an anonymous form reduce it.

If you will do nothing with the answer, delete the question.

?check | Which question is the best? | Do you agree that our new app is easier? | Was the app easy to use and fast? | How much do you like our improved and very popular app? | How easy or difficult was it to book with the app? | 3 | It names both ends, asks about one thing and does not suggest the answer.

---
A **rating scale** needs as many positive steps as negative ones, and a word at each step. Five or seven steps are usual.

A statement with steps from "strongly disagree" to "strongly agree" is a **Likert item**. The steps have an order, but we do not know if the distances between them are equal. So do not report only the mean:

```python
import pandas as pd
a = pd.Series([4, 4, 4, 4, 4, 4, 3, 4, 4, 5])
b = pd.Series([5, 5, 5, 5, 5, 5, 5, 1, 2, 2])
for name, s in [("clinic A", a), ("clinic B", b)]:
    print(f"{name}: mean {s.mean():.1f}, satisfied (4 or 5) {(s >= 4).mean() * 100:.0f}%, "
          f"unhappy (1 or 2) {(s <= 2).mean() * 100:.0f}%")
```

The means are equal, but in clinic B three people in ten are unhappy.

---
**Order changes answers.** On a screen, the first options are often chosen more, because some people stop reading. In this simulation four options are equally popular, and 15% of the people take the first one they see.

```figure A fixed order creates a favourite that does not exist
rng = np.random.default_rng(10); fig, ax = plt.subplots(1, 2, figsize=(6.6, 3), sharey=True); names = ["price", "quality", "speed", "service"]; n = 4000
for a, rot, t in zip(ax, [False, True], ["Same order for all", "New order for each person"]):
    first = rng.integers(0, 4, n) if rot else np.zeros(n, int); pick = np.where(rng.random(n) < .15, first, rng.integers(0, 4, n)); v = np.bincount(pick, minlength=4) / n * 100
    b = a.bar(names, v, color=["#B42318"] + ["#B9BDC7"] * 3 if not rot else "#2F5BD3", width=.65); a.bar_label(b, fmt="%.0f%%", fontsize=11, padding=2); a.set_title(t, fontsize=11.5); a.tick_params(axis="x", labelsize=10); a.set_yticks([]); a.set_ylim(0, 44); a.spines[["top", "right", "left"]].set_visible(False)
```

Show the options in a **random order for each person**. The effect is still there, but it is spread evenly. Ordered scales keep their order.

The order of the *questions* matters too. If you first ask about long waits, the next answer about general satisfaction may be lower. Put the general question first and sensitive ones near the end.

!def Order effect | A change in the answers that comes from the position of an option or a question, not from what people think.

---
**Test the survey first.** Ask a few people to explain each question in their own words. Then send it to a small group: the **pilot**.

```python
import pandas as pd
for share in [0.05, 0.10, 0.20]:
    print(f"a problem that hits {share:.0%} of people: "
          f"{(1 - (1 - share) ** 15) * 100:.0f}% chance to see it with 15 testers")
qs = ["q1", "q2", "q3", "q4"]
p = pd.DataFrame([[4, 4, 4, None, 310], [3, 3, 3, 3, 35], [5, 1, 2, None, 280],
                  [2, 5, 3, None, 340], [4, 2, None, 1, 295]], columns=qs + ["seconds"])
print("empty answers (%):", (p[qs].isna().mean() * 100).astype(int).to_dict())
same = p[qs].nunique(axis=1) == 1
print("same answer everywhere and very fast: row", p.index[same & (p["seconds"] < 60)].tolist())
```

Question 4 is a problem: 60% leave it empty. Row 1 gave the same answer everywhere in 35 seconds, probably without reading. Decide *now* what to do with such rows.

!def Pilot | A small trial run of a study with real participants. It tests the questions, the timing and the data flow.

?check | What is a good use of a pilot with 15 people? | To find unclear questions and measure the time needed | To prove that the treatment works | To calculate the exact effect | To replace the main survey if the 15 answers are clear enough | 0 | Fifteen people often show common problems, but they are far too few to measure an effect.

---
Finally, write down what you will do with the data **before you see it**. If you choose the outcome or the group of patients afterwards, you will too often "find" an effect. In this simulation there is none:

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(21)
a = rng.normal(0, 1, (4000, 60, 2))                      # 4,000 trials, 60 people, 2 outcomes
b = rng.normal(0, 1, (4000, 60, 2))
p = lambda x, y: stats.ttest_ind(x, y, axis=1).pvalue
planned = p(a[:, :, 0], b[:, :, 0])                      # the planned test
other = p(a[:, :, 1], b[:, :, 1])                        # the second outcome
young = p(a[:, :30, 0], b[:, :30, 0])                    # young people only
older = p(a[:, 30:, 0], b[:, 30:, 0])                    # older people only
best = np.min([planned, other, young, older], axis=0)
print(f"one planned test:              {(planned < 0.05).mean():.1%} false alarms")
print(f"the best of four, chosen late: {(best < 0.05).mean():.1%} false alarms")
```

An **analysis plan** fixes the choices. Stored with a date in a public register, it is a **pre-registration**. One page is enough:

| Part | Example |
|---|---|
| question | Do texts lower missed appointments? |
| design | patients, text or letter, by chance inside clinics |
| one primary outcome | missed, yes or no, from the booking system |
| sample size | 1,600 patients, by the power formula in lesson 7 |
| analysis | as assigned, weighted by clinic, 95% interval |
| decision rule | buy if the interval is below 0 and the fall is at least 2 points |

You may still explore. Call it **exploratory**: an idea for the next study. Studies with patients also need consent, data protection and, in most places, approval by an ethics committee **before** they start.

!def Pre-registration | Storing the question, the main outcome and the analysis plan with a date before the data is seen. Readers can then tell planned results from later finds.

?check | After a trial, an analyst finds an effect only for women over 60. This was not in the plan. How should it be reported? | As the main result | Not at all, and nobody should be told | As a planned result, after changing the plan today | As an exploratory finding to test in a new study | 3 | Among many possible groups, one often looks special by chance.

---
drill | questions

=== mistakes | Mistakes to watch for
- **Letting people choose their arm.** Then you measure the people.
- **Comparing before with after.** Use a control group in the same weeks.
- **Counting measurements as units.** Count what chance assigned.
- **Removing people who did not follow the plan.** Compare as assigned.
- **Testing balance with p-values.** Look at the size of the gap.
- **Hiding a large interaction.** Show the four cells.
- **Adding people to a few clusters.** Add clusters.
- **Trusting a huge sample from a bad frame.** Bias does not shrink.
- **Choosing the outcome after seeing the data.** Write the plan first.

=== summary | Summary
| Idea | Remember |
|---|---|
| randomisation | balances seen and unseen differences, on average |
| placebo, blinding | separate the active part from expectation |
| unit | sample size = number of assigned units |
| intention-to-treat | analyse as assigned |
| blocks, pairs | randomise inside similar groups; less noise |
| SMD | gap in standard deviations; look closer beyond ±0.1 |
| main effect | average of the two effects |
| interaction | difference of the two effects; twice the SE |
| design effect | 1 + (m − 1) × ICC; add clusters |
| survey chain | population → frame → sample → respondents |
| invitations | n, small population, × design effect, ÷ response rate |
| nonresponse bias | silent share × difference |
| weight | population share ÷ answer share |
| plan | one primary outcome and a decision rule, before the data |

**Interview questions.** *Why do we randomise?* So that the groups differ only by chance, also in what we did not measure. *Blocking or stratified sampling: what is the difference?* Blocking controls who gets which treatment, stratified sampling who gets into the sample. *Half of the treatment group never used the feature. What do you do?* I compare the arms as assigned and report the usage next to it. *2,000 patients in 10 or in 50 clinics?* 50, if we can afford it, because patients of one clinic are alike.

=== exam | Experimental and survey design exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: plan and analyse a clinic reminder trial
A group of clinics tests a text reminder against the usual letter. You plan the trial, make the draw, analyse it and write the decision. The data is invented. A finished trial is a DataFrame `df` with one row per patient and the columns `clinic`, `arm` (`"text"` or `"letter"`) and `missed` (0 or 1). Every clinic has patients in both arms. Round only the final results.

1. `patients_needed(n_simple, m, icc, stay)`: the patients to enrol if whole clinics of `m` patients are assigned. Multiply `n_simple` by the design effect and divide by `stay`, the share of patients who stay until the end. Divide by `m`, round this to 9 decimals (this removes tiny computer errors), round it **up** to full clinics, and return clinics × `m`.
2. `assign(patients, seed)`: `patients` is a dictionary from patient id to clinic. Create **one** generator with `np.random.default_rng(seed)`. Go through the clinics in alphabetical order. In each one, sort the ids and mix them with `rng.permutation`. The first half gets `"text"`, the rest `"letter"`; if the number is odd, the extra patient gets `"letter"`. Return a dictionary from id to arm.
3. `balance(df, cols)`: here `df` also has number columns, such as `age`. Return a dictionary from each name in `cols` to its SMD, text minus letter, rounded to 2, with sample variances (n − 1). If both variances are 0, the result is 0.0.
4. `effect(df)`: a tuple `(change, low, high)` in percentage points, rounded to 1. In each clinic, take the share missed with text (p₁) minus the share missed with letter (p₂). Average with the weights w = patients of the clinic ÷ all patients. The standard error is the square root of the sum of w² × (p₁(1 − p₁) / n₁ + p₂(1 − p₂) / n₂) over the clinics. The interval is change ± 1.96 standard errors.
5. `weighted_share(answers, population)`: `answers` is a list of tuples `(group, liked)`, with liked 0 or 1, and `population` is a dictionary from group to its number of people. Return the percentage who liked the texts, weighted by the true group sizes, rounded to 1. Leave out groups without answers, and use the sizes of the other groups only.
6. `decision(df, min_gain)`: use the rounded numbers from `effect`. If `high` is below 0 and the change is `-min_gain` or lower: `"roll out"`. If `low` is above `-min_gain`: `"do not roll out"`. Otherwise: `"not clear yet"`. Return a sentence such as `"roll out: -6.0 points (95% CI -9.6 to -2.4)"`, with one decimal everywhere.

project | remindertrial
