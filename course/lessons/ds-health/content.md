=== why | Which hospital is better?
A hospital group has two hospitals. In one year each of them sent 1,000 patients home. The board looks at one number: how many were back in hospital within 30 days. It is 12.8% at Central and 9.0% at Riverside. The board wants to praise Riverside and warn Central. An analyst first asks how ill the patients were when they arrived.

```python
import pandas as pd
df = pd.DataFrame({
    "hospital": ["Central", "Central", "Riverside", "Riverside"],
    "risk": ["low", "high", "low", "high"],
    "stays": [400, 600, 800, 200],
    "back": [20, 108, 48, 42]})
total = df.groupby("hospital")[["stays", "back"]].sum()
print((total["back"] / total["stays"] * 100).round(1))
df["back %"] = (df["back"] / df["stays"] * 100).round(1)
print(df.pivot(index="risk", columns="hospital", values="back %"))
```

Central does **better** with low-risk patients (5% against 6%) and **better** with high-risk patients (18% against 21%). Its total looks worse only because 600 of its 1,000 patients were high risk, against 200 at Riverside.

A warning would punish the hospital that takes the hardest cases. In the last topic you will turn this into one fair number.

The data here is invented. The lesson teaches **how to analyse** health data. It does not give medical advice, and no result here should guide the care of a real patient.

!def Crude rate | A rate for a whole group, with no correction for differences between the people in it, such as age or how ill they are.

?check | Central has the higher total rate but lower rates in both risk groups. Why? | The table has an arithmetic error | Riverside has more patients in total | Central treats far more high-risk patients | The percentages of two different hospitals can never be compared | 2 | High-risk patients come back more often everywhere. Central has three times as many of them.

=== data | From hospital records to a study table
Hospital systems record **encounters**: each stay or visit is one row. So the first question is always: **what is one row?** One patient can have many stays.

Each stay also has diagnosis **codes**. In ICD-10, the list of the World Health Organization, codes that start with I50 mean heart failure and E11 means type 2 diabetes.

```python
import pandas as pd
stays = pd.DataFrame({
    "patient": ["P1", "P1", "P2", "P3", "P3", "P4"],
    "admit": ["2026-03-01", "2026-03-20", "2026-03-04", "2026-03-05", "2026-03-30", "2026-03-09"],
    "discharge": ["2026-03-06", "2026-03-24", "2026-03-04", "2026-03-12", "2026-04-03", "2026-03-11"],
    "code": ["I50.9", "i509", "E11.9", "I50.0", "J44.1", "E11.5"]})
for c in ["admit", "discharge"]:
    stays[c] = pd.to_datetime(stays[c])
stays["days"] = (stays["discharge"] - stays["admit"]).dt.days
clean = stays["code"].str.upper().str.replace(".", "", regex=False)
stays["heart_failure"] = clean.str.startswith("I50")
print(stays[["patient", "days", "code", "heart_failure"]])
print("stays:", len(stays), " patients:", stays["patient"].nunique())
print("heart failure stays:", stays["heart_failure"].sum(),
      " patients:", stays.loc[stays["heart_failure"], "patient"].nunique())
```

`i509` is the same code as `I50.9`, written by another system. The result is 3 heart failure **stays** but 2 heart failure **patients**. Always say which one you count.

A code is a record, not the truth. It may be missing, or follow a billing rule.

!def Encounter | One contact between a patient and a health service, such as a hospital stay or a clinic visit.

---
Now choose the **index date** of each patient: the day on which the clock starts. For a readmission study it is the day of discharge. It splits time in two:

- **Before or at the index date:** what may describe the patient, such as age and earlier diagnoses.
- **After the index date:** where you look for the outcome. This period is the **follow-up**.

Never mix the two. One such mistake is **immortal time bias**. Suppose you compare patients who *finished* a 12-week exercise programme with those who did not. To finish, a patient had to be alive for 12 weeks. So the programme looks good even if it does nothing. Start the clock for both groups at the same moment, for example at the **offer** of the programme.

!def Index date | The day on which a patient enters the study and the clock starts. Features come from before it or from that day, outcomes from after it.

!def Immortal time bias | A false advantage for a group whose members had to survive, or stay free of the outcome, for some time in order to belong to it.

?check | You study readmission after discharge. Which column may describe the patient's risk? | The number of visits in the month after discharge | Whether a new drug was started two weeks after discharge | The total cost of care from the day of discharge until the end of the year | The number of stays in the year before admission | 3 | It was known at the index date. The others come from the follow-up.

---
"Back within 30 days" needs a **written rule**. This lesson uses the one below; real programmes have their own.

1. Each stay that ends with the patient **going home alive** is an **index stay**. Its clock starts at discharge.
2. If the patient's next stay starts on the **same day**, this is a **transfer**: the patient did not go home. The first of the two is not an index stay.
3. An index stay counts as readmitted if the patient's **next stay** starts **1 to 30 days** after discharge and was **not planned**.
4. An index stay needs a **complete follow-up**: 30 days must have passed before the data ends.

The rate is readmitted stays ÷ index stays.

```anim One patient, five stays: which ones count?
n = ["A", "B", "C", "D", "E"]; full = pd.DataFrame({"in": ["3 Jan", "20 Jan", "24 Jan", "16 Feb", "25 Mar"], "out": ["8 Jan", "24 Jan", "2 Feb", "17 Feb", "30 Mar"]}, index=n)
F("Five stays of one patient. The data ends on 15 April.", P("stays", full))
F("Stay A: the next stay starts 12 days after discharge and was not planned. A counts as readmitted.", T("20 Jan - 8 Jan = 12 days"), P("stays", full, hl=[(0, 1), (1, 0)]), O("→"), P("A", "readmitted", mark=True))
F("Stay B: the next stay starts on the same day. This is a transfer, so B is not an index stay.", T("24 Jan - 24 Jan = 0 days"), P("stays", full, hl=[(1, 1), (2, 0)]), O("→"), P("B", "left out", hl=True))
F("Stay C: the next stay is after 14 days, but it was planned. C is an index stay without a readmission.", T("16 Feb - 2 Feb = 14 days, planned"), P("stays", full, hl=[(2, 1), (3, 0)]), O("→"), P("C", "not readmitted", mark=True))
F("Stay D: the next stay starts after 36 days. That is too late to count.", T("25 Mar - 17 Feb = 36 days"), P("stays", full, hl=[(3, 1), (4, 0)]), O("→"), P("D", "not readmitted", mark=True))
F("Stay E: 30 days would end on 29 April, after the data ends. We cannot know, so E is left out.", T("30 Mar + 30 days = 29 Apr > 15 Apr"), P("stays", full, hl=[(4, 1)]), O("→"), P("E", "left out", hl=True))
F("Three index stays, one readmission: 33.3%.", T("1 / 3"), P("index stays", 3), P("readmitted", 1), P("rate %", 33.3, mark=True))
```

?check | A patient goes home on 1 June and returns on 9 June for an operation that was planned in May. Does the first stay count as readmitted? | Yes, 8 days is less than 30 | No, the next stay was planned | No, because operations are not hospital stays | Yes, since every return within a month shows that the first stay went badly | 1 | Under this rule only an unplanned next stay counts.

---
In pandas, `shift(-1)` within each patient brings the next stay into the same row.

```python
import pandas as pd
s = pd.DataFrame({
    "stay": list("ABCDE") + ["F", "G"],
    "patient": ["P1"] * 5 + ["P2", "P3"],
    "admit": ["2026-01-03", "2026-01-20", "2026-01-24", "2026-02-16", "2026-03-25",
              "2026-02-01", "2026-02-10"],
    "discharge": ["2026-01-08", "2026-01-24", "2026-02-02", "2026-02-17", "2026-03-30",
                  "2026-02-05", "2026-02-14"],
    "planned": [False, False, False, True, False, False, False],
    "died": [False] * 6 + [True]})
s["admit"], s["discharge"] = pd.to_datetime(s["admit"]), pd.to_datetime(s["discharge"])
end = pd.Timestamp("2026-04-15")

s = s.sort_values(["patient", "admit"])
nxt = s.groupby("patient")[["admit", "planned"]].shift(-1)
s["gap"] = (nxt["admit"] - s["discharge"]).dt.days
s["index_stay"] = ~s["died"] & (s["gap"] != 0) & (s["discharge"] + pd.Timedelta(days=30) <= end)
s["back"] = s["index_stay"] & s["gap"].between(1, 30) & (nxt["planned"] == False)
print(s[["stay", "patient", "gap", "index_stay", "back"]].to_string(index=False))
print("rate:", s["back"].sum(), "of", s["index_stay"].sum())
```

P2 went home and did not return: an index stay without a readmission. P3 died in hospital, so G is not an index stay. Otherwise a hospital with many deaths would look good, because the dead do not come back.

Rule 4 is about **censoring**. Stay E ended 16 days before the data does. No return is recorded, but that means "not known yet", not "no return".

!def Censoring | We know that the event did not happen up to a certain day, but not what happened afterwards.

?check | The data ends on 30 June. The readmission rate for June discharges is much lower than for May. What is the most likely reason? | Many June patients have not been followed for 30 days yet | June patients are healthier | The hospital improved in June | Doctors discharge fewer patients in summer, so June has no bottom number | 0 | Their returns may still come in July. Leave out stays without a complete follow-up.

---
drill | data

=== rates | Counting disease: prevalence, incidence and age
Two words are often confused. **Prevalence** asks how many people **have** a disease now. **Incidence** asks how many **newly get** it during a period.

```python
import pandas as pd
town = pd.DataFrame({
    "group": ["had diabetes on 1 January", "new diagnosis during the year", "never diagnosed"],
    "people": [600, 94, 9306]}).set_index("group")["people"]
everyone = town.sum()
at_risk = everyone - town["had diabetes on 1 January"]
print("people:", everyone, " at risk:", at_risk)
print(f"prevalence on 1 January: {600 / everyone * 100:.1f}%")
print(f"incidence in the year:   {94 / at_risk * 100:.1f}%")
```

The 600 people who already had diabetes cannot get it for the first time, so they are left out of the incidence.

To plan **services**, use prevalence: these people need care now. To study **causes** or prevention, use incidence.

!def Prevalence | The share of people who have a condition at a given moment: people with the condition ÷ all people.

!def Incidence | How often new cases appear during a period, among people who did not have the condition at the start.

?check | A city wants to know whether its new anti-smoking programme prevents lung disease. Which number fits best? | The prevalence today | The number of hospital beds | The incidence before and after the programme | The total number of people who have ever had a lung disease in this city | 2 | Prevention shows in new cases. Prevalence also contains those who became ill long before.

---
In a real study people join and leave at different times. So add up the time that each person was observed and at risk. This sum is the **person-time**.

incidence rate = new cases ÷ person-time

```anim Five people, sixteen person-years
y = np.array([5, 5, 2, 1, 3]); e = ["no", "no", "yes", "no", "yes"]; d = pd.DataFrame({"years": y, "ill": e}, index=["Ana", "Ben", "Cem", "Dua", "Eli"])
F("Five people who were watched for different times. The clock stops when they become ill or leave.", P("people", d))
F("Two of them became ill. Is the answer 2 out of 5? No: Dua left after one year, and we do not know what came later.", T("2 / 5 ?"), P("people", d, hl=[(3, 0), (3, 1)]))
F("Add up the years that were really observed.", T("5 + 5 + 2 + 1 + 3"), P("people", d, hl=[(i, 0) for i in range(5)]), O("→"), P("person-years", 16, hl=True))
F("Divide the new cases by the person-years.", T("2 / 16"), P("cases", 2), O("÷"), P("person-years", 16), O("="), P("rate", 0.125, hl=True))
F("Choose a unit that is easy to read: 12.5 cases per 100 person-years.", T("0.125 * 100"), P("per 100 person-years", 12.5, mark=True))
```

This means: if you watch 100 people for one year each, you expect about 12.5 new cases. The method assumes that the rate stays about the same over time.

!def Person-time | The sum of the time that each person was observed and could still get the condition. It is the bottom number of an incidence rate.

?check | A ward had 6 infections in 3,000 patient-days. What is the rate per 1,000 patient-days? | 0.5 | 2 | 6 | 18, because the infections are multiplied by the thousands of days | 1 | 6 ÷ 3,000 × 1,000 = 2.

---
The two are connected. If numbers are stable and the disease is not common:

prevalence ≈ incidence × average duration

With 2 new cases per 1,000 people a year and a duration of 10 years, the prevalence is about 20 per 1,000, or 2%.

This leads to a surprise. A treatment that keeps people **alive longer** without curing them makes the disease last longer. So the prevalence **rises**, although fewer people die.

?check | The prevalence of a chronic disease rose, but its incidence did not change. What is a likely good explanation? | Prevention has failed | The disease is spreading faster | There must be a mistake, because the two always move in the same direction | Patients live longer with the disease | 3 | New cases come at the same speed, but people stay in the group for longer.

---
Now compare two towns. Seaside has 12.0 hospital stays for heart attack per 1,000 people a year. Midtown has 5.9. Is Seaside a dangerous place?

Many retired people live in Seaside. The crude rate mixes the risk **at each age** with the number of **old people**.

**Age standardisation** asks: what would the total rate be if both towns had **the same ages**? The shared age mix is the **standard population**.

```python
import pandas as pd
t = pd.DataFrame({
    "seaside_people": [2000, 3000, 5000], "seaside_cases": [2, 18, 100],
    "midtown_people": [6000, 3000, 1000], "midtown_cases": [9, 24, 26],
    "standard": [0.40, 0.35, 0.25]}, index=["under 50", "50 to 69", "70 and over"])
for town in ["seaside", "midtown"]:
    people, cases = t[town + "_people"], t[town + "_cases"]
    by_age = cases / people * 1000
    crude = cases.sum() / people.sum() * 1000
    fair = (by_age * t["standard"]).sum()
    print(f"{town}: by age {by_age.round(1).tolist()}  crude {crude:.1f}  standardised {fair:.1f}")
```

```figure Seaside looks worse only because its people are older
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=False); w = .38
x = np.arange(3); ax[0].bar(x - w / 2, [1, 6, 20], w, color="#2F5BD3"); ax[0].bar(x + w / 2, [1.5, 8, 26], w, color="#B9BDC7")
for i, (a, b) in enumerate(zip([1, 6, 20], [1.5, 8, 26])): ax[0].text(i - w / 2, a + .4, f"{a}", ha="center", fontsize=9); ax[0].text(i + w / 2, b + .4, f"{b}", ha="center", fontsize=9)
ax[0].set_xticks(x, ["under 50", "50 to 69", "70+"], fontsize=9); ax[0].set_ylim(0, 31); ax[0].set_ylabel("stays per 1,000", fontsize=9.5); ax[0].set_title("Lower at every age", fontsize=10.5, loc="left")
x = np.arange(2); ax[1].bar(x - w / 2, [12, 7.5], w, color="#2F5BD3", label="Seaside"); ax[1].bar(x + w / 2, [5.9, 9.9], w, color="#B9BDC7", label="Midtown")
for i, (a, b) in enumerate(zip([12.0, 7.5], [5.9, 9.9])): ax[1].text(i - w / 2, a + .2, f"{a}", ha="center", fontsize=9); ax[1].text(i + w / 2, b + .2, f"{b}", ha="center", fontsize=9)
ax[1].set_xticks(x, ["crude", "same ages"], fontsize=9.5); ax[1].set_ylim(0, 16.5); ax[1].legend(fontsize=9, frameon=False, loc="upper right", ncol=1); ax[1].set_title("The order turns round", fontsize=10.5, loc="left")
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
```

At every age, Seaside has the **lower** rate. With the same ages its rate is 7.5, against 9.9 in Midtown.

A standardised rate is only for **comparison**: Seaside still needs beds for 12.0 stays per 1,000 people. Its value depends on the standard population, so name it and use the same one everywhere.

!def Age standardisation (direct) | The total rate that a place would have with the age mix of a standard population: each age group's rate × its share in the standard, added up.

?check | A director must plan the number of heart beds in Seaside. Which rate should she use? | The standardised rate, since it is always the fairer one | The rate of the 70+ group | The crude rate | The average of the crude and the standardised rate, to be safe | 2 | Beds are needed for the patients who really exist.

---
drill | rates

=== diagnostic | How good is a test?
To judge a blood test for a heart problem, compare it with the best available answer, called the **reference standard**, for example a detailed scan. There are four cases:

| | ill | not ill |
|---|---|---|
| test positive | true positive (TP) | false positive (FP) |
| test negative | false negative (FN) | true negative (TN) |

Two numbers describe the **test**:

- **Sensitivity** = TP / (TP + FN)
- **Specificity** = TN / (TN + FP)

Two numbers describe what a **result** means:

- **Positive predictive value (PPV)** = TP / (TP + FP)
- **Negative predictive value (NPV)** = TN / (TN + FN): how many of the negative tests are right

```python
import numpy as np, pandas as pd
ill = np.repeat([True, True, False, False], [90, 10, 90, 810])
positive = np.repeat([True, False, True, False], [90, 10, 90, 810])
print(pd.crosstab(positive, ill, rownames=["positive"], colnames=["ill"]))
tp, fn = (positive & ill).sum(), (~positive & ill).sum()
fp, tn = (positive & ~ill).sum(), (~positive & ~ill).sum()
print(f"sensitivity {tp / (tp + fn):.0%}   specificity {tn / (tn + fp):.0%}")
print(f"PPV {tp / (tp + fp):.0%}   NPV {tn / (tn + fn):.1%}")
```

The test finds 90% of the ill, yet only **half** of the people with a positive test are ill. Sensitivity divides by the *ill*, PPV by the *positive tests*.

!def Sensitivity | The share of people with the disease who test positive. High sensitivity means few missed cases.

!def Specificity | The share of people without the disease who test negative. High specificity means few false alarms.

!def Positive predictive value | The share of people with a positive test who really have the disease. It depends on how common the disease is among the people tested.

?check | "95% of people with the disease test positive." Which number is this? | Sensitivity | PPV | Specificity | Accuracy, the share of all people whose result agrees with the scan | 0 | It starts from the ill people and asks how many the test finds.

---
In the heart clinic 10% of the people were ill. Now the health service wants to test **everybody**, and only 1% of all people are ill.

```anim The same test, 10,000 healthy-looking people
F("We test 10,000 people. The disease is rare: 1% have it.", T("10_000 * 0.01"), P("people", pd.DataFrame({"count": [100, 9900]}, index=["ill", "not ill"])))
F("The test finds 90% of the 100 ill people: 90 true positives. It misses 10.", T("100 * 0.90"), P("ill", pd.DataFrame({"count": [90, 10]}, index=["positive", "negative"]), hl=[(0, 0)]))
F("It clears 90% of the others. But 10% of 9,900 is a large number: 990 false alarms.", T("9_900 * 0.10"), P("not ill", pd.DataFrame({"count": [990, 8910]}, index=["positive", "negative"]), hl=[(0, 0)]))
F("Put all positive tests together. Most of them come from healthy people.", T("90 + 990"), P("true", 90), O("+"), P("false", 990, hl=True), O("="), P("positive tests", 1080))
F("The PPV is 8.3%. Only about 1 in 12 people with a positive test is ill.", T("90 / 1080"), P("PPV %", 8.3, mark=True))
F("In the clinic, with 10% ill, the same test had a PPV of 50%. The test did not change. The people did.", P("clinic: PPV %", 50.0), P("everybody: PPV %", 8.3, hl=True))
```

```figure The rarer the disease, the less a positive test means
p = np.linspace(.001, .5, 400); fig, ax = plt.subplots(figsize=(5.6, 3.3))
for sp, c, n in [(.99, "#16171B", "specificity 99%"), (.9, "#2F5BD3", "specificity 90%")]:
    v = .9 * p / (.9 * p + (1 - sp) * (1 - p)); ax.plot(p * 100, v * 100, color=c, lw=2.4); ax.text(49.5, v[-1] * 100 - (10 if sp == .9 else -2.5), n, ha="right", fontsize=9.5, color=c)
for q, v, n, dx, dy in [(1, 8.3, "everybody: 8%", 3, -4), (10, 50, "clinic: 50%", 2, -8)]:
    ax.scatter(q, v, color="#B42318", s=46, zorder=4); ax.text(q + dx, v + dy, n, fontsize=9.5, color="#B42318")
ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlabel("share of tested people who are ill (%)", fontsize=9.5); ax.set_ylabel("PPV (%)", fontsize=9.5); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
```

This is Bayes' rule from lesson 5. A test that works in a clinic may give mostly false alarms as a **screening** test for everybody. That is why screening programmes usually follow a positive result with a second, more specific test.

?check | A test keeps its sensitivity and specificity, but it is used where the disease is much rarer. What happens to the PPV? | It rises | It stays the same | It becomes equal to the sensitivity, because both describe positive tests | It falls | 3 | Fewer true positives stand against almost the same number of false positives.

---
Many tests give a **number**, not a yes or no. You choose a **threshold**: at or above it, the test is positive. A low threshold finds more ill people and raises more false alarms. A high one does the opposite.

```python
import numpy as np
rng = np.random.default_rng(16)
healthy = rng.normal(40, 12, 340).round()
ill = rng.normal(62, 14, 60).round()
print("threshold  sensitivity  specificity")
for t in [30, 40, 50, 60, 70]:
    print(f"{t:9}  {(ill >= t).mean():11.0%}  {(healthy < t).mean():11.0%}")
pairs = ill[:, None] - healthy[None, :]
auc = (pairs > 0).mean() + 0.5 * (pairs == 0).mean()
print("AUC:", auc.round(3))
```

The **ROC curve** has one point for each threshold: the false alarm rate (1 − specificity) goes across and the sensitivity goes up. A useless test lies on the diagonal. A good one bends towards the top left corner.

The area under it, the **AUC**, is one number for the whole curve: the chance that a random ill person has a higher value than a random healthy person, where a tie counts as half. 0.5 is a coin flip and 1 is perfect. It does not tell you which threshold to use.

?check | You lower the threshold of a test, so that more people count as positive. What happens? | Sensitivity and specificity both rise | Sensitivity rises or stays, specificity falls or stays | Specificity rises, sensitivity falls | Nothing changes, since both are fixed properties of the blood test | 1 | More of the ill are found, and more healthy people are called positive too.

---
**Which threshold is right?** That depends on what each error **costs**. Suppose that a false alarm leads to a needless scan for 150 euros, and a missed case to an emergency that costs 4,000 euros more than early treatment.

```python
import numpy as np
rng = np.random.default_rng(16)
healthy = rng.normal(40, 12, 340).round()
ill = rng.normal(62, 14, 60).round()

def best(cost_miss, cost_alarm):
    totals = {}
    for t in range(20, 91, 5):
        missed, alarms = (ill < t).sum(), (healthy >= t).sum()
        totals[t] = int(missed * cost_miss + alarms * cost_alarm)
    t = min(totals, key=totals.get)
    print(f"miss {cost_miss}, alarm {cost_alarm}: best threshold {t}, total {totals[t]:,} euros")
    print("   missed:", (ill < t).sum(), "of 60   false alarms:", (healthy >= t).sum(), "of 340")

best(4000, 150)
best(400, 1500)
```

```figure The threshold is a choice between two costs
rng = np.random.default_rng(16); h = rng.normal(40, 12, 340).round(); s = rng.normal(62, 14, 60).round(); T = np.arange(20, 91, 5); miss = np.array([(s < t).sum() for t in T]) * 4; al = np.array([(h >= t).sum() for t in T]) * .15; tot = miss + al; i = tot.argmin()
fig, ax = plt.subplots(figsize=(5.6, 3.3)); ax.plot(T, tot, color="#16171B", lw=2.6); ax.plot(T, miss, color="#B42318", lw=1.8); ax.plot(T, al, color="#8A92A6", lw=1.8)
ax.scatter(T[i], tot[i], color="#2F5BD3", s=60, zorder=4); ax.annotate(f"lowest total: threshold {T[i]}", (T[i], tot[i]), (22, 92), fontsize=9.5, color="#2F5BD3", arrowprops=dict(arrowstyle="-", color="#2F5BD3"))
ax.text(66, 168, "total", fontsize=9.5, color="#16171B", ha="right"); ax.text(71, 105, "missed cases", fontsize=9.5, color="#B42318"); ax.text(62, 9, "false alarms", fontsize=9.5, color="#6B7180")
ax.set_ylim(0, 256); ax.set_xlabel("threshold of the test", fontsize=9.5); ax.set_ylabel("cost (thousand euros)", fontsize=9.5); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
```

When a miss is expensive, the best threshold is low. When a false alarm is expensive, for example a needless operation, it is high.

If you have a reliable **probability** of disease, act when it is above

cost of a false alarm / (cost of a false alarm + cost of a miss)

Here that is 150 / 4,150, about 3.6%. Pain and fear are costs too, so doctors and patients must take part in choosing these values.

Also check **who was tested**: a test studied on very ill patients and healthy students looks better than it will in a clinic. And choose the threshold on one data set, but measure the performance on another.

?check | A missed case costs 900 and a false alarm costs 100. From which probability of disease should you act? | 10% | 1% | 50%, since below that the person is probably healthy | 90%, because a missed case costs nine times as much as a false alarm | 0 | 100 / (100 + 900) = 10%. An expensive miss means acting early, at a low probability.

---
drill | diagnostic

=== survival | Time until something happens
Often the question is *when* something happens: months until a relapse (the disease comes back), or years until a hip implant must be replaced. This is **survival analysis**. The methods work for any event, not only death.

The difficulty is censoring: when the study ends, many patients have had no event **yet**. In this simulation we know the truth: half of all patients relapse within 12 months.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(3)
n = 3000
true_time = rng.exponential(12 / np.log(2), n)      # true median: 12 months
followed = rng.uniform(1, 24, n)                    # how long we could watch each patient
event = true_time <= followed                       # did we see the relapse?
time = np.minimum(true_time, followed)              # what the data contains

print("relapse seen:", f"{event.mean():.0%} of patients")
print("only patients with a relapse, median:", np.median(time[event]).round(1))
print("everyone, as if all had relapsed:    ", np.median(time).round(1))
km = stats.ecdf(stats.CensoredData(uncensored=time[event], right=time[~event])).sf
print("Kaplan-Meier median:                 ", km.quantiles[km.probabilities <= 0.5][0].round(1))
```

Dropping the patients without a relapse removes the people who do well. Treating the end of observation as a relapse invents bad news. Both answers are far too low. The **Kaplan-Meier** method uses each patient for as long as we saw them, and it comes close to 12.

?check | A study reports the average time to relapse only for patients who relapsed. What is wrong? | The average should be a median | It counts some patients twice | It leaves out patients who stay well for long, so the time looks too short | Nothing is wrong, because a patient without a relapse gives no information about time | 2 | A patient without a relapse after 20 months tells us a lot: at least 20 months.

---
Walk through time and multiply. At each event time, ask: of the patients **still at risk**, what share got through? The survival curve is the product of these shares.

S(t) = product of (1 − events ÷ at risk) over all event times up to t

```anim Kaplan-Meier by hand
c = [2, "3+", 4, 6, "8+", 9]
F("Six patients in order of time. The plus sign means: no relapse when we last saw them.", P("months", c))
F("Month 2: six patients at risk, one relapse. Five of six get through.", T("1 - 1/6"), P("months", c, hl=[(0, 0)]), P("at risk", 6), P("S", 0.833, mark=True))
F("Month 3: a patient leaves without a relapse. The curve does not move, but fewer people remain at risk.", T("no event: S stays the same"), P("months", c, hl=[(0, 1)], ghost=[(0, 0)]), P("S", 0.833))
F("Month 4: four at risk, one relapse. Multiply by 3/4.", T("0.833 * (1 - 1/4)"), P("months", c, hl=[(0, 2)], ghost=[(0, 0), (0, 1)]), P("at risk", 4), P("S", 0.625, mark=True))
F("Month 6: three at risk, one relapse. Multiply by 2/3.", T("0.625 * (1 - 1/3)"), P("months", c, hl=[(0, 3)], ghost=[(0, 0), (0, 1), (0, 2)]), P("at risk", 3), P("S", 0.417, mark=True))
F("Month 9: one at risk, one relapse. The curve falls to zero, on the word of a single patient.", T("0.417 * (1 - 1/1)"), P("months", c, hl=[(0, 5)], ghost=[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]), P("at risk", 1), P("S", 0.0, mark=True))
F("The median is the first time at which S is 0.5 or less: 6 months.", P("S", pd.DataFrame([[0.833, 0.625, 0.417, 0.0]], columns=["2", "4", "6", "9"], index=["S"]), mark=[(0, 2)]))
```

```python
import numpy as np
time = np.array([2, 3, 4, 6, 8, 9])
event = np.array([True, False, True, True, False, True])
s = 1.0
print("month  at risk  events  S")
for t in np.unique(time[event]):
    at_risk = (time >= t).sum()
    d = ((time == t) & event).sum()
    s = s * (1 - d / at_risk)
    print(f"{t:5}  {at_risk:7}  {d:6}  {s:.3f}")
```

A patient who is censored in the same month as an event still counts as at risk in that month: `time >= t`.

!def At risk | The patients who have not had the event and are still being watched just before a given time.

?check | At month 5, ten patients are at risk and two have the event. S was 0.80 before. What is S now? | 0.60 | 0.64 | 0.78 | 0.16, because the old value is multiplied by the share with the event | 1 | 0.80 × (1 − 2/10) = 0.80 × 0.80 = 0.64.

---
```figure Half of the usual-care group relapsed by month 11, with the new programme by month 20
rng = np.random.default_rng(12); n = 150; fig, ax = plt.subplots(figsize=(5.8, 3.7)); from scipy import stats as st
for m, c, name, y in [(16, "#2F5BD3", "new programme", 74), (9, "#16171B", "usual care", 14)]:
    t = np.ceil(rng.exponential(m / np.log(2), n)); f = rng.integers(6, 25, n); e = t <= f; o = np.minimum(t, f); k = st.ecdf(st.CensoredData(o[e], right=o[~e])).sf
    x = np.r_[0, k.quantiles]; s = np.r_[1, k.probabilities] * 100; ax.step(x, s, where="post", color=c, lw=2.4); ax.text(19.4 if y == 14 else 24, y, name, ha="right", fontsize=10, color=c)
    z = np.unique(o[~e]); ax.plot(z, [s[x <= q][-1] for q in z], "|", color=c, ms=7)
    M = x[s <= 50][0] if (s <= 50).any() else None
    if M: ax.plot([M, M], [0, 50], color=c, lw=1, ls=":"); ax.text(M + .3, 3, f"{M:.0f}", fontsize=9.5, color=c)
    for q in [0, 6, 12, 18, 24]: ax.text(q, -42 if c == "#2F5BD3" else -51, str((o >= max(q, 1)).sum()), ha="center", fontsize=9, color=c)
ax.text(-1.2, -33, "still at risk:", fontsize=9, color="#6B7180"); ax.axhline(50, color="#8A92A6", lw=1, ls="--"); ax.set_ylim(0, 104); ax.set_xlim(0, 24.6); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_xlabel("months", fontsize=9.5); ax.set_ylabel("without a relapse (%)", fontsize=9.5); ax.spines[["top", "right"]].set_visible(False); fig.subplots_adjust(bottom=.34, left=.13, right=.98, top=.96)
```

Read the chart like this:

- **Go up from month 12** to the curve, then left: the share without a relapse after a year.
- **Go across at 50%** to find the **median**: the first time at which the curve is at 50% or lower. If it stays above, the median is "not reached".
- **Small marks** are censored patients.
- **The numbers below** show who is still at risk. On the far right they are small, so do not trust large steps there.

The method assumes that censoring has **nothing to do with the coming event**. Always ask *why* people left the study.

?check | Very ill patients often stop coming to check-ups and are then censored. What happens to the curve? | It looks too bad | It stays correct, since the method was made for censoring | It cannot be calculated, because each patient needs a date of the event | It looks too good | 3 | The method assumes that the patients who left do as well as those who stayed. Here they do worse.

---
Are two curves really different? The **log-rank test** uses the whole curves, not one chosen month. At each event time it asks: if the groups were equal, how many of these events would we **expect** in the new group? The answer is the events × the new group's share of the patients at risk.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(12)
def group(median, n=150):
    t = np.ceil(rng.exponential(median / np.log(2), n))
    end = rng.integers(6, 25, n)
    return np.minimum(t, end), t <= end
t1, e1 = group(16)                               # new programme
t0, e0 = group(9)                                # usual care

observed = expected = 0
for t in np.unique(np.r_[t1[e1], t0[e0]]):
    n1, n0 = (t1 >= t).sum(), (t0 >= t).sum()
    d1, d0 = ((t1 == t) & e1).sum(), ((t0 == t) & e0).sum()
    observed += d1
    expected += (d1 + d0) * n1 / (n1 + n0)
print(f"new programme: {observed} relapses, {expected:.1f} expected if both were equal")
data = [stats.CensoredData(t[e], right=t[~e]) for t, e in [(t1, e1), (t0, e0)]]
print(f"log-rank p-value: {stats.logrank(*data).pvalue:.2g}")
```

A small p-value (lesson 7) does not say how large the difference is. For that, report the medians, or the share without a relapse at a time that you chose **before** you saw the data.

?check | At one event time, 30 of the new group and 60 of the usual group are at risk, and 3 events happen. How many are expected in the new group if there is no difference? | 1.5 | 3 | 1 | 2, because the usual group has twice as many patients as the new one | 2 | The new group has 30 of the 90 patients at risk, one third. One third of 3 events is 1.

---
The **hazard** is the risk of the event right now, for those still at risk. If one group's hazard is always the same multiple of the other's, that multiple is the **hazard ratio** (HR). When a hazard is constant over time, you can estimate it as events ÷ person-time.

```python
import numpy as np
rng = np.random.default_rng(7)
n = 4000
def arm(hazard):
    t = rng.exponential(1 / hazard, n)
    return np.minimum(t, 24), t <= 24            # everyone is followed for 24 months
t1, e1 = arm(0.05)                               # new programme: true hazard 5% a month
t0, e0 = arm(0.08)                               # usual care:    true hazard 8% a month
h1, h0 = e1.sum() / t1.sum(), e0.sum() / t0.sum()
print(f"hazards per month: {h1:.3f} and {h0:.3f}   hazard ratio: {h1 / h0:.2f}")
print(f"relapsed in 24 months: {e1.mean():.0%} and {e0.mean():.0%}   risk ratio: {e1.mean() / e0.mean():.2f}")
```

The hazard ratio is close to the true 0.05 / 0.08 = 0.625. The risk ratio is nearer to 1, because in the end many patients relapse in both groups. So a hazard ratio of 0.65 does **not** mean "35% fewer patients relapse". It means that *at any moment*, a patient still without a relapse has 35% less risk.

In practice, a **Cox model** estimates hazard ratios and holds other columns, such as age, constant. It assumes that the ratio stays the same over time. If the curves **cross**, that is false: report the early and the late period separately.

!def Hazard ratio | The hazard in one group divided by the hazard in another, among those still at risk.

---
drill | survival

=== risk | Fair comparisons of risk
A trial tests a phone call from a nurse after discharge. Of 1,000 patients with a call, 120 came back within 30 days. Of 1,000 without a call, 180 did. You can report this effect in several ways. The brackets show 95% intervals.

```python
import math
def compare(a, n1, c, n0):
    p1, p0 = a / n1, c / n0
    rr = p1 / p0
    odds_ratio = (p1 / (1 - p1)) / (p0 / (1 - p0))
    se = math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
    low, high = rr * math.exp(-1.96 * se), rr * math.exp(1.96 * se)
    print(f"risks {p1:.0%} and {p0:.0%}: RR {rr:.2f} ({low:.2f} to {high:.2f}), OR {odds_ratio:.2f}")
    print(f"   {abs(p0 - p1) * 100:.1f} points difference, NNT {1 / abs(p0 - p1):.1f}")

compare(120, 1000, 180, 1000)       # the nurse call
compare(20, 1000, 30, 1000)         # the same RR, but a rare outcome
compare(600, 1000, 800, 1000)       # a common outcome: the OR moves far from the RR
```

- **Risk ratio (RR)** = 0.67: the two risks divided. The risk is one third lower.
- **Risk difference** = 6 percentage points: 6 fewer returns for every 100 calls.
- **Number needed to treat (NNT)** = 1 / difference = 16.7, rounded up: call **17** patients to prevent one return within 30 days.
- **Odds ratio (OR)** divides the odds, p / (1 − p), not the risks. It is close to the RR only when the outcome is **rare**. In the third line the risk falls by a quarter, but the OR of 0.37 looks far stronger. Many models report odds ratios, so check which one you read.

In the second line the RR is again 0.67, but at a low starting risk you need 100 calls to prevent one return. **Always give the two risks as well.**

!def Number needed to treat | How many people must get the treatment, for the given period, to prevent one event.

?check | A drug lowers a risk from 4% to 3%. Which statement is right? | It prevents 25 events in 100 patients | It lowers the risk by 25 percentage points | It cures a quarter of all patients, because 3 is a quarter less than 4 | 100 patients must take it to prevent one event | 3 | The difference is 1 point, so NNT = 1 / 0.01 = 100. The relative fall is 25%.

---
Back to the two hospitals: **given its patients, did each one have more or fewer returns than expected?** This is **risk adjustment**.

```anim One fair number for each hospital
h = ["Central", "Riverside"]; st = pd.DataFrame({"low": [400, 800], "high": [600, 200]}, index=h); bk = pd.DataFrame({"low": [20, 48], "high": [108, 42]}, index=h)
F("Stays and returns, by hospital and risk group.", P("stays", st), P("returned", bk))
F("First the risk of each group in both hospitals together.", T("68 / 1200   and   150 / 800"), P("group risk %", pd.DataFrame([[5.67, 18.75]], columns=["low", "high"], index=["all"]), hl=[(0, 0), (0, 1)]))
F("How many returns would an average hospital have with Central's patients?", T("400 * 5.67% + 600 * 18.75%"), P("stays", st, hl=[(0, 0), (0, 1)]), O("→"), P("expected", 135.2, hl=True))
F("The same for Riverside's patients.", T("800 * 5.67% + 200 * 18.75%"), P("stays", st, hl=[(1, 0), (1, 1)]), O("→"), P("expected", 82.8, hl=True))
F("Divide observed by expected. Central has 5% fewer returns than expected, Riverside 9% more.", T("observed / expected"), P("O / E", pd.DataFrame({"observed": [128, 90], "expected": [135.2, 82.8], "O/E": [0.95, 1.09]}, index=h), mark=[(0, 2), (1, 2)]))
```

The **O/E ratio** is observed ÷ expected events. Below 1 is better than expected. Multiply it by the group's overall rate and you get a **risk-adjusted rate** in percent.

```python
import pandas as pd
from scipy import stats
df = pd.DataFrame({
    "hospital": ["Central", "Central", "Riverside", "Riverside"],
    "risk": ["low", "high", "low", "high"],
    "stays": [400, 600, 800, 200], "back": [20, 108, 48, 42]})
group = df.groupby("risk")[["stays", "back"]].sum()
df["expected"] = df["stays"] * df["risk"].map(group["back"] / group["stays"])
r = df.groupby("hospital")[["stays", "back", "expected"]].sum()
r["O/E"] = r["back"] / r["expected"]
r["adjusted %"] = r["O/E"] * df["back"].sum() / df["stays"].sum() * 100
r["low"] = stats.chi2.ppf(0.025, 2 * r["back"]) / 2 / r["expected"]
r["high"] = stats.chi2.ppf(0.975, 2 * (r["back"] + 1)) / 2 / r["expected"]
print(r.drop(columns="stays").round(2).to_string())
```

The last two columns are a 95% interval for O/E. It treats the observed count as a **Poisson** count, the usual model for a number of separate events. The chi-squared function gives its exact limits.

Both intervals contain 1. So the fair report is: **"Neither hospital differs clearly from what we expect for its patients."** The data supports neither the warning nor the praise.

With many risk factors, a **logistic regression**, a model for yes/no outcomes, gives each patient an expected risk. Then add up these risks and divide in the same way.

?check | A hospital has 40 returns and 50 were expected. What is the right reading? | It has 20% more returns than expected | It has 20% fewer returns than expected | 40% of its patients returned | It is the best hospital in the group, whatever the interval around the ratio | 1 | O/E = 40 / 50 = 0.80.

---
**Small hospitals jump.** Here are 20 hospitals that are all **equally good**. The true O/E of every one is exactly 1.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(5)
stays = np.repeat([60, 200, 1000, 3000], 5)
back = rng.binomial(stays, 0.12)
t = pd.DataFrame({"stays": stays, "O/E": (back / (stays * 0.12)).round(2)}).sort_values("O/E")
print("lowest four: ", t.head(4).values.tolist())
print("highest four:", t.tail(4).values.tolist())
print(t.groupby("stays")["O/E"].agg(["min", "max"]))
```

A **league table**, a list from best to worst, would praise and blame small hospitals for pure luck. A **funnel plot** is better: it shows each result against the hospital's size, with limits that are wide for small hospitals and narrow for large ones.

```figure A funnel plot: only one hospital needs a closer look
from scipy import stats as st
rng = np.random.default_rng(5); n = np.repeat([60, 200, 1000, 3000], 5); e = n * .12 * rng.uniform(.8, 1.2, 20); o = rng.poisson(e); e[13], o[13] = 118, 166
g = np.linspace(4, 450, 300); lim = lambda a: (st.chi2.ppf(a, 2 * g) / 2 / g, st.chi2.ppf(1 - a, 2 * (g + 1)) / 2 / g)
lo, hi = lim(.001); fig, ax = plt.subplots(figsize=(5.8, 3.4)); ax.fill_between(g, lo, hi, color="#EAF0FF"); ax.plot(g, lo, color="#2F5BD3", lw=1); ax.plot(g, hi, color="#2F5BD3", lw=1); ax.axhline(1, color="#8A92A6", lw=1, ls="--")
r = o / e; k = np.arange(20) == 13; ax.scatter(e[~k], r[~k], color="#16171B", s=24, zorder=3); ax.scatter(e[k], r[k], color="#B42318", s=60, zorder=4); ax.text(e[13] + 10, r[13] + .02, "outside: look for a reason", fontsize=9.5, color="#B42318", va="center")
ax.text(300, 1.25, "99.8% limits", fontsize=9.5, color="#2F5BD3"); ax.set_ylim(0, 2.6); ax.set_xlim(0, 450); ax.set_xlabel("expected returns (hospital size)", fontsize=9.5); ax.set_ylabel("observed / expected", fontsize=9.5); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
```

The 99.8% limits are similar to the 3 standard errors in lesson 12. They are wide because many hospitals are checked at once. A point outside is a reason to **ask**, not a verdict: check the data first, then the patients, then the care.

?check | The three best and the three worst hospitals in a league table are all very small. What is the most likely reason? | Results of small hospitals vary more by chance | Small hospitals have better and worse doctors | Small hospitals do not report honestly | Large hospitals agree to keep their results close to the average | 0 | With few patients, one or two cases change the rate a lot, up or down.

---
A fair comparison also depends on **what you adjust for**.

- **Adjust for what the patient brought**: age, earlier diseases, how ill they were at arrival.
- **Do not adjust for what the hospital did.** If you adjust for an infection caught during the stay, you excuse it.
- **Coding differs.** A hospital that records every small diagnosis has patients who look more ill on paper, so its O/E falls.
- **Something is always missing.** Having nobody at home can affect returns, and it is seldom in the data.

Then comes **privacy**. "In Hillview, 2 patients under 30 returned" may be enough for a neighbour to recognise someone, even without names. So many organisations hide small counts. This is called **small-number suppression**.

```python
import pandas as pd
t = pd.DataFrame({"returned": [128, 90, 3, 41]}, index=["Central", "Riverside", "Hillview", "Lakeside"])
small = t["returned"].between(1, 4)
t["shown"] = t["returned"].astype(str).mask(small, "1 to 4")
print(t["shown"].to_string())
print("total shown:", t["returned"].sum())
print("but anyone can subtract:", t["returned"].sum() - t.loc[~small, "returned"].sum())
```

The hidden number can be worked out from the total. So also hide a **second** cell, or do not show the total. The limit of 5 is only an example: follow the rule of your organisation. Lesson 18 covers privacy in depth.

?check | You compare infection deaths after surgery between hospitals. Which column should you **not** adjust for? | The age of the patient | Diabetes before the operation | A wound infection caught in the hospital | How urgent the operation was when the patient arrived | 2 | It happened under the hospital's care.

---
drill | risk

=== mistakes | Mistakes to watch for
- **Counting rows as patients.** One patient can have many stays.
- **Filtering codes without cleaning them.** `I50.9`, `i509` and `I509` are the same code.
- **Using information from after the index date** to describe patients at the start.
- **Counting recent discharges as successes.** They have not been followed for 30 days.
- **Reading sensitivity as PPV.** "90% of the ill test positive" is not "90% of the positives are ill".
- **Dropping censored patients.** This removes the people who do well.
- **Reading an odds ratio or a hazard ratio as a risk ratio.**
- **Giving a relative effect alone.** Add the two risks and the NNT.
- **Ranking hospitals without intervals.** Small ones will be at both ends.

=== summary | Summary
| Idea | Remember |
|---|---|
| index date | features from before it, outcomes from after it |
| readmission rule | alive, home, next stay unplanned, 1 to 30 days, full follow-up |
| prevalence | have it now ÷ everyone |
| incidence rate | new cases ÷ person-time |
| standardisation | age rates × standard shares, added up |
| sensitivity, specificity | share of the ill found; share of the others cleared |
| PPV | falls when the disease is rare |
| threshold | act above alarm cost ÷ (alarm cost + miss cost) |
| Kaplan-Meier | multiply 1 − events ÷ at risk |
| hazard ratio | risk at any moment, not the share of patients |
| RR, difference, NNT | give both risks; NNT = 1 ÷ difference, rounded up |
| O/E | observed ÷ expected for these patients, with an interval |
| funnel plot | wide limits for small units |

**Interview questions.** *How do you define a 30-day readmission?* With a written rule for index stays, planned stays, transfers, deaths and complete follow-up. *A test has 95% sensitivity and 95% specificity. What does a positive result mean?* I cannot say without the prevalence: at 1% ill, only about 16% of the positives are ill. *Why not drop patients without an event?* They are the ones who do well, so the time would look too short. *How do you compare two hospitals?* Observed against expected returns for their own patients, with intervals, in a funnel plot.

=== exam | Healthcare analytics exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a 30-day readmission report for a hospital group
The group wants one fair page about its hospitals. `df` is a DataFrame with one row per stay and the columns `stay` (a unique name), `patient`, `hospital`, `risk` (a text such as `"low"` or `"high"`), `admit` and `discharge` (both dates as pandas Timestamps), `planned` and `died` (True or False). The rows can be in any order. Stays of one patient never overlap, and no two of them start on the same day. `end` is the last day of the data, as a Timestamp.

A stay is an **index stay** if all three are true: the patient did not die in it; the patient's next stay, in any hospital, does not start on the day of discharge; and discharge + 30 days is not later than `end`. An index stay is **readmitted** if the patient's next stay, in any hospital, starts 1 to 30 days after discharge (both included) and has `planned` False. Only the very next stay counts. The return belongs to the hospital of the index stay.

1. `flag(df, end)`: a dictionary from the name of each index stay to True or False (readmitted or not). Stays that are not index stays are left out.
2. `rates(df, end)`: a dictionary from each hospital with at least one index stay to a tuple `(index stays, readmissions, rate)`, with the rate in percent, rounded to 1.
3. `adjusted(df, end)`: a dictionary from the same hospitals to a tuple `(expected, ratio)`. Each index stay is expected to return with the rate of its `risk` group among all index stays of all hospitals. `expected` is the sum of these for the hospital, and `ratio` is observed ÷ unrounded expected. Round both to 2. You may assume that no expected number is 0.
4. `interval(observed, expected)`: the 95% interval of O/E as a tuple `(low, high)`, from the exact Poisson limits with `stats.chi2`, as in the lesson. Round to 2. If `observed` is 0, `low` is 0.0.
5. `verdict(low, high)`: `"higher than expected"` if `low` is above 1, `"lower than expected"` if `high` is below 1, otherwise `"as expected"`.
6. `report(df, end, small=5)`: a list with one sentence per hospital, in alphabetical order. For example: `"Central: 128 of 1000 returned, O/E 0.95 (0.79 to 1.13), as expected"`. Use two decimals for the ratio and the limits. Calculate the interval with the **unrounded** expected number, and give the rounded limits to `verdict`. If the number of readmissions is at least 1 but below `small`, write `"Hillview: fewer than 5 returned, not shown"`, with the value of `small` in the text. Zero may be shown.

project | readmissions
