=== why | Numbers that summarise, chances that decide
A screening test for a disease is "99% accurate". A patient tests positive. What is the chance they actually have the disease? Most people, including many doctors in published surveys, say about 99%. If the disease affects 1 person in 1,000, the true answer is about **9%**: more than nine out of ten positive results are false alarms.

That surprise comes from two ideas this lesson teaches. **Descriptive statistics** summarise what data looks like: its centre and its spread. **Probability** is the language of chance: how likely things are, and how one piece of information changes the likelihood of another. Together they are the base of everything else in data science: tests, confidence intervals, models and decisions.

```python
people = 100_000
sick = people // 1000                  # 1 in 1,000 have the disease
healthy = people - sick
true_pos = round(sick * 0.99)           # the test finds 99% of sick people
false_pos = round(healthy * 0.01)       # and wrongly flags 1% of healthy people
print("positives:", true_pos + false_pos, "| truly sick among them:", true_pos)
print(f"chance a positive is truly sick: {true_pos / (true_pos + false_pos):.1%}")
```

!def Descriptive statistics | Numbers that summarise a dataset: where its centre is (mean, median, mode), how spread out it is (range, variance, standard deviation, IQR) and its shape. They describe the data you have; they do not by themselves say anything about data you have not seen.

?check | Why is a positive result on a "99% accurate" test for a rare disease usually a false alarm? | The test is not really 99% accurate | Healthy people far outnumber sick people | Positive results are rounded down | Rare diseases cannot be tested reliably by any kind of screening test | 1 | With 1 sick person per 1,000, the 1% of the 999 healthy people who test positive outnumber the sick people who do.

=== center | The centre: mean, median, mode
Three numbers describe the "typical" value, and each answers a slightly different question:

| Measure | Definition | Best for |
|---|---|---|
| mean | sum of values divided by how many | totals and averages of symmetric data |
| median | middle value of the sorted data | skewed data: incomes, prices, stays |
| mode | most common value | categories; the most frequent size, day or answer |

!def Mean | The sum of all values divided by their number: (x₁ + x₂ + … + xₙ) / n. It is the balancing point of the data, and the one value that, multiplied by n, gives the total. One extreme value can move it a lot.

```python
import statistics as st
stays = [2, 3, 3, 3, 4, 4, 5, 6, 21]
print("mean:", round(st.mean(stays), 2))
print("median:", st.median(stays))
print("mode:", st.mode(stays))
print("total bed-days:", sum(stays), "= mean x n =", round(st.mean(stays) * len(stays)))
```

The mean (5.67) is the right number for planning beds, because it multiplies back to the total of 51 bed-days. The median (4) is the right number to tell a patient how long a typical stay is. Neither is "the correct average"; they answer different questions.

?check | A hospital plans how many beds it needs next month. Which centre should it use for stay length? | The median, because it ignores outliers | The mean, because it multiplies back to total bed-days | The mode, because it is the most common stay | The maximum stay, to be safe, so there are always enough beds for everyone | 1 | Beds needed depend on total bed-days, and the mean is the value that gives the total when multiplied by the number of patients.

---
A **weighted mean** is needed when values stand for groups of different sizes. Averaging the averages of three clinics treats a clinic of 10 patients like one of 1,000.

```python
clinics = {"north": (7.2, 1000), "south": (8.6, 200), "rural": (9.4, 10)}
simple = sum(m for m, n in clinics.values()) / len(clinics)
weighted = sum(m * n for m, n in clinics.values()) / sum(n for m, n in clinics.values())
print("average of the averages:", round(simple, 2))
print("weighted by patients:", round(weighted, 2))
```

```anim A weighted mean gives big groups more say
import pandas as pd
c = pd.DataFrame({"mean_hba1c": [7.2, 8.6, 9.4], "patients": [1000, 200, 10]}, index=["north", "south", "rural"])
w = c.assign(mean_x_n=(c["mean_hba1c"] * c["patients"]).round(1))
F("Three clinics: their average HbA1c and how many patients each has.", T("clinics"), P("clinics", c))
F("Averaging the three averages gives 8.4, as if each clinic had the same number of patients.", T("(7.2 + 8.6 + 9.4) / 3"), P("clinics", c, hl=[(0, 0), (1, 0), (2, 0)]), O("→"), P("simple", round(c["mean_hba1c"].mean(), 2), hl=True))
F("Weight each average by its patients: multiply, so north counts 1,000 times.", T("mean_hba1c * patients"), P("clinics", w, hl=[(0, 2), (1, 2), (2, 2)]))
F("Divide the total by all 1,210 patients: 7.45. This is the average patient's HbA1c.", T("sum(mean * n) / sum(n)"), P("totals", [round(w["mean_x_n"].sum(), 1), int(c["patients"].sum())]), O("→"), P("weighted", round(w["mean_x_n"].sum() / c["patients"].sum(), 2), mark=True))
```

!def Weighted mean | A mean where each value counts in proportion to a weight, such as the number of people it represents: Σ(wᵢ × xᵢ) / Σwᵢ. Use it whenever you average averages of groups with different sizes.

?check | You average the conversion rates of 5 countries to get a "global rate", but one country has 90% of all visitors. What is wrong? | Nothing: all countries count equally | The big country should count more: use a weighted mean | Conversion rates cannot be averaged | You should use the median of the five rates instead, since it ignores the big one | 1 | Each country's rate stands for a very different number of visitors. Weight each rate by its visitors to get the global rate.

---
The **mode** is the only centre that works for categories ("the most common blood type is O+") and is useful for counts ("most orders have 1 item"). For continuous measurements such as weight it is rarely useful, since exact repeats are rare.

```python
import pandas as pd
blood = pd.Series(["O+", "A+", "O+", "B+", "O+", "A+", "AB+", "O-"])
items = pd.Series([1, 1, 2, 1, 3, 1, 2, 5, 1])
print("most common blood type:", blood.mode()[0])
print("most common basket size:", items.mode()[0], "| mean basket:", round(items.mean(), 2))
```

?check | Which centre can you compute for a column of blood types? | The mean | The mode | The median | All three | 1 | Blood types are categories with no order or size, so only the most common value, the mode, makes sense.

---
drill | center

=== spread | Spread: variance and standard deviation
Two hospitals both have an average waiting time of 30 minutes. In one, nearly everyone waits 25 to 35 minutes; in the other, waits range from 2 minutes to 2 hours. The average is the same; the experience is completely different. **Spread** measures that difference.

The most used measure is the **standard deviation**: roughly, the typical distance of a value from the mean. It is computed in four steps:

```python
waits = [25, 28, 30, 32, 35]
mean = sum(waits) / len(waits)
dev = [w - mean for w in waits]
sq = [d ** 2 for d in dev]
var = sum(sq) / (len(waits) - 1)
print("deviations:", dev)
print("squared:", sq)
print("variance:", var, " standard deviation:", round(var ** 0.5, 2))
```

```anim Standard deviation step by step
import numpy as np
x = np.array([25, 28, 30, 32, 35]); m = x.mean(); d = x - m; s = d ** 2; v = s.sum() / (len(x) - 1)
F("Five waiting times in minutes. Their mean is 30.", T("mean = 30"), P("waits", x), O("→"), P("mean", m, hl=True))
F("Step 1: subtract the mean from each value. These are the deviations; they always add to 0.", T("dev = waits - mean"), P("dev", d, hl=np.ones(5, bool)))
F("Step 2: square them, so negative and positive distances both count, and big ones count more.", T("sq = dev ** 2"), P("sq", s, hl=np.ones(5, bool)))
F("Step 3: add them and divide by n − 1 = 4. This is the variance, in minutes squared.", T("var = sq.sum() / (n - 1)"), P("sum", s.sum()), O("÷"), P("n − 1", 4), O("="), P("variance", v, mark=True))
F("Step 4: take the square root to get back to minutes. A typical wait is about 3.8 minutes from the mean.", T("std = var ** 0.5"), P("variance", v), O("√"), P("std", round(v ** 0.5, 2), mark=True))
```

!def Standard deviation | The square root of the variance, the average squared distance from the mean. It is in the same units as the data, and describes how far values typically are from the mean. In a bell-shaped distribution about 68% of values lie within one standard deviation of the mean, and about 95% within two.

?check | Why are the deviations squared before averaging? | To make the numbers bigger and easier to read | So negative and positive deviations do not cancel | Squaring removes the outliers, so that only the typical values are left in the sum | Because the mean is a squared number | 1 | Deviations from the mean always add up to zero. Squaring makes every distance positive (and weights large ones more).

---
**n or n − 1?** Dividing by n gives the variance of exactly these numbers (the *population* variance). Dividing by n − 1 gives a better estimate of the variance of the larger population the data came from (the *sample* variance). Data science almost always works with samples, so n − 1 is the usual default. The tools disagree on the default, which surprises people:

| Tool | Default |
|---|---|
| `statistics.stdev`, pandas `.std()` | sample, n − 1 |
| `statistics.pstdev`, NumPy `np.std` | population, n |

```python
import statistics as st
import numpy as np
import pandas as pd
x = [25, 28, 30, 32, 35]
print("statistics.stdev:", round(st.stdev(x), 3))
print("pandas .std():   ", round(pd.Series(x).std(), 3))
print("numpy np.std:    ", round(np.std(x), 3), "<- divides by n")
print("numpy, ddof=1:   ", round(np.std(x, ddof=1), 3))
```

The argument `ddof` ("delta degrees of freedom") says what to subtract from n: `ddof=1` gives n − 1. When two people's standard deviations do not match, this is usually the reason.

?check | `np.std(x)` and `pd.Series(x).std()` give different answers for the same data. Why? | One of them has a bug | NumPy divides by n, pandas by n − 1 | pandas skips the first value | NumPy rounds the numbers to whole values before dividing by n | 1 | NumPy's default is the population formula (ddof=0); pandas uses the sample formula (ddof=1). Pass ddof to make them match.

---
To compare spread between things measured in different units or at different levels, use the **coefficient of variation**: the standard deviation divided by the mean. A std of 5 kg means little variation for adult weights but a lot for newborns.

```python
import statistics as st
adults = [68, 72, 75, 80, 70]
newborns = [2.9, 3.4, 3.1, 4.2, 2.6]
for name, x in [("adults", adults), ("newborns", newborns)]:
    print(f"{name:8} std {st.stdev(x):.2f} kg, CV {st.stdev(x) / st.mean(x):.1%}")
```

The newborns' std is much smaller in kilograms, but relative to their size they vary more (CV 18.8% against 6.4%).

!def Coefficient of variation (CV) | The standard deviation divided by the mean, often shown as a percentage. It compares spread across variables with different units or very different averages.

?check | Shop A's daily sales vary with std 500 around a mean of 10,000; shop B with std 200 around a mean of 1,000. Which is more variable relative to its size? | Shop A, because 500 is bigger than 200 | Shop B: its CV is 20% against 5% | They are equally variable | You cannot compare different shops | 1 | CV = std / mean: A is 500 / 10,000 = 5%, B is 200 / 1,000 = 20%. B varies much more relative to its usual sales.

---
**Standardising** turns values into z-scores, (x − mean) / std, so variables on different scales can be compared or combined. A z of +2 means "two standard deviations above the mean", whether the variable is blood pressure or income. Many models expect standardised inputs (you will meet this again in the ML course).

```python
import pandas as pd
p = pd.DataFrame({"systolic": [118, 135, 160, 122, 141], "cholesterol": [4.8, 5.9, 7.1, 5.0, 6.2]})
z = ((p - p.mean()) / p.std()).round(2)
print(z)
print("means now:", z.mean().round(2).tolist(), "| stds now:", z.std().round(2).tolist())
```

After standardising, every column has mean 0 and standard deviation 1, and patient 3 stands out on both measures in the same units: standard deviations.

?check | After standardising a column, what are its mean and standard deviation? | Mean 1, std 0 | Mean 0, std 1 | Mean 0, std 0 | They do not change | 1 | Subtracting the mean centres it at 0; dividing by the std scales it so the standard deviation is 1.

---
drill | spread

=== prob | Probability basics
A **probability** is a number between 0 (impossible) and 1 (certain) for how likely an event is. In data work you usually estimate it as a **share**: if 120 of 1,000 appointments were missed, the probability that a random appointment is missed is about 0.12.

!def Probability | A number from 0 to 1 that measures how likely an event is. Estimated from data, it is the share of cases where the event happened: P(missed) ≈ missed appointments / all appointments.

Three rules do most of the work:

| Rule | Formula | Example |
|---|---|---|
| complement | P(not A) = 1 − P(A) | P(attends) = 1 − 0.12 = 0.88 |
| addition | P(A or B) = P(A) + P(B) − P(A and B) | smokers or diabetics, without counting people with both twice |
| independence | if A and B are independent, P(A and B) = P(A) × P(B) | two separate coin flips |

```python
import pandas as pd
p = pd.DataFrame({"smoker":   [1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
                  "diabetic": [1, 0, 0, 0, 1, 1, 0, 0, 0, 0]}).astype(bool)
pa, pb = p["smoker"].mean(), p["diabetic"].mean()
both = (p["smoker"] & p["diabetic"]).mean()
print("P(smoker) =", pa, " P(diabetic) =", pb, " P(both) =", both)
print("P(smoker or diabetic) =", round(pa + pb - both, 2), "=", (p["smoker"] | p["diabetic"]).mean())
```

?check | 30% of patients smoke, 20% are diabetic and 10% are both. What share are smokers or diabetic? | 50% | 40% | 60% | 10% | 1 | Addition rule: 0.30 + 0.20 − 0.10 = 0.40. Without subtracting, the people who are both would be counted twice.

---
**Conditional probability** is the probability of A **given** that B is true, written P(A | B). It is computed only among the cases where B happened:

P(A | B) = P(A and B) / P(B)

Most interesting questions in data science are conditional: the chance of a no-show **given** the appointment was booked by phone, of cancelling **given** the user skipped onboarding, of disease **given** a positive test.

```python
import pandas as pd
a = pd.DataFrame({"booked": ["phone"] * 40 + ["online"] * 60,
                  "missed": [True] * 12 + [False] * 28 + [True] * 6 + [False] * 54})
print("P(missed) overall:", a["missed"].mean())
print("P(missed | phone):", a.loc[a["booked"] == "phone", "missed"].mean())
print("P(missed | online):", a.loc[a["booked"] == "online", "missed"].mean())
print(pd.crosstab(a["booked"], a["missed"], margins=True))
```

```anim Conditional probability: shrink to the cases where B is true
import pandas as pd
t = pd.DataFrame({"missed": [12, 6], "attended": [28, 54]}, index=["phone", "online"])
F("100 appointments in a 2 × 2 table: how they were booked and whether they were missed.", T("pd.crosstab(booked, missed)"), P("counts", t))
F("Overall, 18 of 100 were missed: P(missed) = 0.18.", T("(12 + 6) / 100"), P("counts", t, hl=[(0, 0), (1, 0)]), O("→"), P("P(missed)", 0.18, hl=True))
F("Given phone: look only at the phone row, 40 appointments.", T("only rows where booked == 'phone'"), P("counts", t, hl=[(0, 0), (0, 1)], ghost=[(1, 0), (1, 1)]))
F("12 of those 40 were missed: P(missed | phone) = 0.30, much higher than 0.18.", T("12 / 40"), P("counts", t, mark=[(0, 0)], ghost=[(1, 0), (1, 1)]), O("→"), P("P(missed | phone)", 0.3, mark=True))
```

?check | Of 200 users, 50 skipped onboarding, and 20 of those cancelled. What is P(cancel given skipped)? | 0.10 | 0.40 | 0.25 | 0.20 | 1 | Look only at the 50 who skipped: 20 / 50 = 0.40. Dividing by all 200 users would give the joint probability, not the conditional one.

---
Two events are **independent** if knowing one tells you nothing about the other: P(A | B) = P(A). Then, and only then, P(A and B) = P(A) × P(B). Real-world events are often **not** independent, and multiplying as if they were gives badly wrong answers.

```python
import pandas as pd
a = pd.DataFrame({"booked": ["phone"] * 40 + ["online"] * 60,
                  "missed": [True] * 12 + [False] * 28 + [True] * 6 + [False] * 54})
p_phone = (a["booked"] == "phone").mean()
p_missed = a["missed"].mean()
actual = ((a["booked"] == "phone") & a["missed"]).mean()
print("if independent, P(phone and missed) would be:", round(p_phone * p_missed, 3))
print("actual P(phone and missed):", actual)
```

If booking channel and missing were independent, 7.2% of appointments would be phone-and-missed; in fact 12% are. The difference is the relationship the clinic should act on.

!def Independent events | Events where knowing that one happened does not change the probability of the other: P(A | B) = P(A). Only for independent events may you multiply their probabilities to get the chance that both happen.

?check | A server fails on 1% of days, and its backup also on 1% of days. When is "both fail on 0.01% of days" correct? | Always, since 0.01 × 0.01 = 0.0001 | Only if their failures are independent | Never: both can't fail on the same day | Only if they are in the same building | 1 | Multiplying is valid only for independent events. A shared power supply or a shared bug makes joint failures far more likely than 0.01%.

---
drill | prob

=== bayes | Bayes' rule and base rates
Back to the screening test. Its quality is described by two conditional probabilities, and you need a third number to answer the patient's question:

| Number | Meaning | Example |
|---|---|---|
| sensitivity | P(positive \| sick): sick people the test catches | 0.99 |
| specificity | P(negative \| healthy): healthy people correctly cleared | 0.99 |
| prevalence (base rate) | P(sick) before any test | 0.001 |

The patient wants P(sick | positive), which is **not** the sensitivity. Bayes' rule turns one into the other:

P(sick | positive) = P(positive | sick) × P(sick) / P(positive)

!def Bayes' rule | A formula that reverses a conditional probability: P(A | B) = P(B | A) × P(A) / P(B). It updates the probability of A (the prior) using evidence B, and it shows why the base rate P(A) matters as much as the evidence.

The clearest way to use it is with **natural frequencies**: imagine 100,000 people and count.

```python
def ppv(sens, spec, prev, people=100_000):
    sick = people * prev
    healthy = people - sick
    tp = sick * sens
    fp = healthy * (1 - spec)
    return tp / (tp + fp)
print(f"prevalence 0.1%: {ppv(0.99, 0.99, 0.001):.1%}")
print(f"prevalence 1%:   {ppv(0.99, 0.99, 0.01):.1%}")
print(f"prevalence 10%:  {ppv(0.99, 0.99, 0.10):.1%}")
```

```anim Bayes with natural frequencies
import pandas as pd
t = pd.DataFrame({"positive": [99, 999], "negative": [1, 98901]}, index=["sick", "healthy"])
F("Imagine 100,000 people. With a prevalence of 0.1%, 100 are sick and 99,900 are healthy.", T("sick = 100_000 * 0.001"), P("people", pd.DataFrame({"count": [100, 99900]}, index=["sick", "healthy"])))
F("Sensitivity 99%: the test catches 99 of the 100 sick people.", T("true positives = 100 * 0.99"), P("results", t, hl=[(0, 0)]))
F("Specificity 99%: but 1% of 99,900 healthy people also test positive: 999 false alarms.", T("false positives = 99_900 * 0.01"), P("results", t, hl=[(1, 0)]))
F("Of 1,098 positives, only 99 are sick: P(sick | positive) = 99 / 1,098 = 9%.", T("99 / (99 + 999)"), P("results", t, mark=[(0, 0)], hl=[(1, 0)]), O("→"), P("P(sick | +)", round(99 / 1098, 3), mark=True))
```

?check | Why does the same test give a much higher P(sick given positive) in a specialist clinic than in general screening? | The test works better in specialist clinics | The base rate of disease is much higher there | Specialist doctors read results more carefully | Positive results are more common in big cities | 1 | Patients sent to a specialist are much more likely to be sick to begin with. A higher prior means more of the positives are true positives.

---
```figure How the chance that a positive is real depends on the base rate
prev = np.logspace(-4, -0.3, 200)
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for spec, c in [(0.99, "#2F5BD3"), (0.999, "#0E7C4A")]:
    ppv = 0.99 * prev / (0.99 * prev + (1 - spec) * (1 - prev))
    ax.plot(prev, ppv, color=c, lw=2, label=f"specificity {spec:.1%}")
ax.set_xscale("log"); ax.set_xlabel("prevalence (log scale)"); ax.set_ylabel("P(sick | positive)")
ax.xaxis.set_major_formatter(lambda x, p: f"{x:.2%}".rstrip("0").rstrip(".")); ax.yaxis.set_major_formatter(lambda x, p: f"{x:.0%}")
ax.axvline(0.001, color="#9AA3AF", ls=":"); ax.legend(frameon=False, loc="upper left")
ax.set_title("A 99%-sensitive test, at different base rates", fontsize=10)
```

For rare conditions, even an excellent test produces mostly false positives. That is why screening programmes follow a positive result with a second, more specific test, and why base rates matter in fraud detection, spam filters and any model that flags rare events.

?check | A fraud model flags 1% of honest transactions, and fraud is 1 in 10,000 transactions. Most flags will be what? | Real fraud, since the model is 99% accurate | False alarms on honest transactions | Split about evenly between fraud and honest | Impossible to say without more data | 1 | Honest transactions outnumber fraud 9,999 to 1, so the 1% false-alarm rate produces about 100 false flags for every real fraud.

---
The mistake of ignoring the base rate is so common that it has a name: the **base rate fallacy**. Its cousin in courtrooms is the *prosecutor's fallacy*: confusing P(evidence | innocent), which may be tiny, with P(innocent | evidence), which may not be.

```python
p_match_if_innocent = 1 / 100_000
population = 2_000_000
innocent_matches = population * p_match_if_innocent
print("innocent people in the city who would also match:", innocent_matches)
print("so a match alone gives roughly 1 chance in", int(innocent_matches + 1), "of being the culprit")
```

A DNA profile that matches 1 person in 100,000 sounds conclusive. In a city of 2 million, about 20 innocent people would also match. Without other evidence, a match makes guilt about 1 in 21, not 99.999%.

?check | P(evidence given innocent) is 0.00001. What does that tell you about P(innocent given evidence)? | It is also 0.00001 | Nothing on its own; it depends on the base rate | It must be exactly 0.99999, because the two probabilities always add up to 1 | It is always larger than 0.5 | 1 | The two conditional probabilities are different. P(innocent given evidence) depends on how many innocent people could match, which is a base rate.

---
drill | bayes

=== expect | Expected value and simulation
The **expected value** of an uncertain outcome is the average result you would get over many repeats: each possible value multiplied by its probability, then summed. It is how businesses compare uncertain choices.

E[X] = Σ value × probability

```python
outcomes = {"no-show, slot wasted": (-80, 0.12), "attends": (120, 0.88)}
ev = sum(v * p for v, p in outcomes.values())
print("expected value per appointment:", round(ev, 2))
reminder_cost = 2
new_noshow = 0.08
ev_reminder = -80 * new_noshow + 120 * (1 - new_noshow) - reminder_cost
print("with a reminder text:", round(ev_reminder, 2))
```

A reminder that costs 2 and cuts no-shows from 12% to 8% raises the expected value of each appointment from 96 to 102: worth doing.

!def Expected value | The probability-weighted average of all possible outcomes: Σ value × probability. It is what you get on average per decision if the decision is repeated many times, and it is the basis for comparing uncertain options.

```anim Expected value as a weighted sum
import pandas as pd
o = pd.DataFrame({"value": [-80, 120], "prob": [0.12, 0.88]}, index=["no-show", "attends"])
w = o.assign(value_x_prob=(o["value"] * o["prob"]).round(2))
F("Two outcomes for one appointment, with their values and probabilities.", T("outcomes"), P("outcomes", o))
F("Multiply each value by its probability: −80 × 0.12 = −9.6, and 120 × 0.88 = 105.6.", T("value * prob"), P("outcomes", w, hl=[(0, 2), (1, 2)]))
F("Add them: the expected value per appointment is 96.", T("sum(value * prob)"), P("outcomes", w, mark=[(0, 2), (1, 2)]), O("→"), P("E[X]", round(w["value_x_prob"].sum(), 2), mark=True))
```

?check | A campaign costs 5 per customer. It works for 10% of customers, who then spend 60 more. What is its expected value per customer? | +6 | +1 | −5 | +55 | 1 | Expected gain is 0.10 × 60 = 6, minus the cost of 5: +1 per customer on average.

---
The expected value is an average; individual results vary. Two options with the same expected value can have very different **risk**. Measure that with the standard deviation of the outcome, or by looking at the worst likely case.

```python
import math
def ev_sd(outcomes):
    ev = sum(v * p for v, p in outcomes)
    var = sum(p * (v - ev) ** 2 for v, p in outcomes)
    return round(ev, 2), round(math.sqrt(var), 2)
safe = [(100, 1.0)]
risky = [(0, 0.5), (200, 0.5)]
print("safe:", ev_sd(safe), " risky:", ev_sd(risky))
```

Both have an expected value of 100; the risky one has a standard deviation of 100. Which is better depends on whether you can survive the bad outcome.

?check | Two projects have the same expected profit, but one has a much larger standard deviation. What does that mean? | The larger one is certain to earn more | Its results vary much more around the same average | The expected values must have been computed wrongly | Both are equally risky | 1 | The same average with a larger spread means more uncertainty: bigger wins and bigger losses.

---
When the maths gets complicated, **simulate**: generate thousands of random outcomes with the right probabilities and look at the results. It is also the best way to check a probability you have worked out by hand.

```python
import numpy as np
rng = np.random.default_rng(42)
n = 100_000
sick = rng.random(n) < 0.001
positive = np.where(sick, rng.random(n) < 0.99, rng.random(n) < 0.01)
print("simulated P(sick | positive):", round(sick[positive].mean(), 3))
days = 10_000
no_shows = rng.binomial(n=40, p=0.12, size=days)
print("average no-shows per 40-patient day:", round(no_shows.mean(), 2))
print("share of days with 8 or more no-shows:", round((no_shows >= 8).mean(), 3))
```

The simulation agrees with Bayes (about 9%), and answers a question that would be hard by hand: on about 1 day in 10, a 40-patient clinic gets 8 or more no-shows. That is useful for planning overbooking.

?check | Why simulate a probability you could compute by hand? | Simulations are always more exact than formulas | To check the formula and handle cases too complex for it | Formulas only work for coins and dice | Simulation removes the need for any data, since it makes up the numbers for you | 1 | A simulation is an independent check on hand calculations, and it handles questions where the exact formula is hard or unknown.

---
drill | expect

=== mistakes | Mistakes to watch for
- **Reporting the mean of skewed data as "typical".** Use the median for a typical case and the mean for totals.
- **Averaging averages.** Weight group averages by group size.
- **Mixing n and n − 1.** pandas uses n − 1, NumPy n; say which one you used.
- **Comparing spreads in different units.** Use the coefficient of variation.
- **Adding probabilities that overlap.** Subtract P(A and B).
- **Multiplying probabilities that are not independent.** Shared causes make joint events far more likely.
- **Confusing P(A | B) with P(B | A).** Sensitivity is not the chance a positive is real.
- **Ignoring the base rate.** Rare events make most alarms false.
- **Judging options by expected value alone.** Look at the spread and the worst case too.

=== summary | Summary
| Idea | Remember |
|---|---|
| mean, median, mode | totals and symmetric data; skewed data; categories |
| weighted mean | Σ(w × x) / Σw for groups of different sizes |
| standard deviation | sqrt of the average squared distance from the mean; pandas n − 1, NumPy n |
| CV | std / mean, to compare spreads |
| z-score | (x − mean) / std; mean 0, std 1 |
| complement, addition | 1 − P(A); P(A) + P(B) − P(A and B) |
| conditional | P(A \| B) = P(A and B) / P(B) |
| independence | P(A \| B) = P(A); only then multiply |
| Bayes | P(A \| B) = P(B \| A) P(A) / P(B); count with natural frequencies |
| expected value | Σ value × probability; check the spread too |

**Interview questions.** *A test is 99% sensitive and 99% specific; prevalence is 0.1%. What is P(disease | positive)?* About 9%: in 100,000 people, 99 true positives and 999 false positives. *Mean or median for house prices?* The median for a typical house, because a few very expensive houses pull the mean up; the mean if you need the total value. *When can you multiply two probabilities?* Only when the events are independent. *What is the difference between np.std and pandas std?* NumPy divides by n, pandas by n − 1 (ddof=1).

=== exam | Statistics and probability exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a screening programme's numbers
A health department is planning a screening programme and asks you for the key numbers. Write these functions without pandas, using only Python.

1. `weighted_mean(pairs)`: from a list of `(mean, n)` pairs, the mean weighted by n, rounded to 3.
2. `sample_sd(xs)`: the sample standard deviation (divide by n − 1), rounded to 3.
3. `conditional(rows, a, b)`: rows are dictionaries of True/False values; return P(a | b), the share of rows with `a` True among rows with `b` True, rounded to 3.
4. `ppv(sens, spec, prev)`: P(sick | positive) by Bayes' rule, rounded to 3.
5. `expected_value(outcomes)`: from a list of `(value, probability)` pairs, the expected value, rounded to 2. If the probabilities do not add up to 1 (within 1e-9), raise `ValueError`.

project | screening
