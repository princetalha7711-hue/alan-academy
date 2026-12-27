=== why | The file with no names
A hospital wants to share data with a company that studies waiting times. An employee deletes the names and says: "It is anonymous now." The file still has the postcode, birth year and sex of 2,000 patients, next to their diagnoses.

How many patients are the only one with their combination of values?

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(18)
n = 2000
df = pd.DataFrame({"postcode": rng.integers(101, 121, n),
                   "birth_year": rng.integers(1935, 2008, n),
                   "sex": rng.choice(["F", "M"], n)})
for cols in [["sex"], ["postcode"], ["birth_year"], ["postcode", "birth_year", "sex"]]:
    size = df.groupby(cols)["sex"].transform("size")
    print(f"{' + '.join(cols):28} alone in their group: {(size == 1).mean() * 100:4.1f}%")
```

No single column points to one person. The three together do, for about half of the patients. A neighbour who knows these facts about you could read your diagnosis.

The data in this lesson is invented, but the problem is real. In the 1990s, the researcher Latanya Sweeney found the medical record of a governor of Massachusetts in a hospital file without names. She linked it to a public list of voters.

This lesson answers five questions: who could be harmed, who can be recognised, how to hide one person in a result, whether a model is fair to each group, and who is responsible. It teaches methods, not legal advice: for a real project, ask your data protection or legal team.

!def Data ethics | The study of what we should and should not do with data about people. A use can be legal and technically correct and still harm someone.

?check | A file has no names, but it has postcode, birth year and sex. Is it anonymous? | Yes, because nobody's name is in it | No, the combination can point to one person | Yes, if each single column has many equal values | No, because a file is anonymous only after all its columns have been encrypted | 1 | Columns that look harmless alone can single out a person together.

=== harm | Who could be hurt?
Every data project has users, such as a manager. It also has **people in the data**, who often do not know that the project exists. Before you write code, list both and ask what could go wrong.

| Question | Example: a model that predicts missed appointments |
|---|---|
| Who gains? | the clinic, which fills empty places |
| Who is in the data? | all patients of the last three years |
| Who pays if it is wrong? | a patient whose appointment is given to someone else |
| What if it works perfectly? | people who often miss appointments are always booked last |
| Who could misuse it? | an employer who wants to know who is often ill |

Teams often forget the fourth question. A correct prediction can still be used in a way that hurts people. A reminder or free transport uses the same prediction to help.

---
**An average can hide the people who pay.** A clinic replaces its telephone line with an app. Most patients save time. A small group cannot use the app and now travels to the desk.

```python
import pandas as pd
d = pd.DataFrame({"people": [900, 100], "minutes_saved": [12, -40]},
                 index=["under 70", "70 and over"])
total = (d["people"] * d["minutes_saved"]).sum()
print("average for all patients:", total / d["people"].sum(), "minutes saved")
print(d)
print("worst group:", d["minutes_saved"].idxmin())
```

The average says that each patient saves 6.8 minutes. The older group loses 40. The report needs both numbers, and the answer may be simple: keep the telephone line as well.

Judge each risk on three points: **how likely**, **how serious**, and **whether it can be undone**. A published diagnosis cannot be taken back.

?check | A change saves patients 6.8 minutes on average. What should you check before you call it a success? | Whether the average has enough decimals | Whether the average is above five minutes | Whether any group is worse off | Whether the patients who save the most time are happy | 2 | An average can be positive while a small group loses a lot.

---
**Consent** means a real choice: the person understands the purpose, is free to say no, and can change their mind later. A box that is already ticked is not a choice.

Consent is given **for a purpose**. A patient who agrees to text reminders has not agreed to research. So the records need the purpose and the date, and the **latest** answer counts:

```python
import pandas as pd
log = pd.DataFrame([
    ["P1", "research", True,  "2026-01-10"], ["P1", "reminders", True, "2026-01-10"],
    ["P2", "reminders", True, "2026-02-03"], ["P3", "research", True,  "2026-02-20"],
    ["P3", "research", False, "2026-06-01"], ["P4", "research", False, "2026-03-15"],
    ["P4", "research", True,  "2026-07-09"]], columns=["patient", "purpose", "given", "date"])
latest = log.sort_values("date").drop_duplicates(["patient", "purpose"], keep="last")
ok = latest[(latest["purpose"] == "research") & latest["given"]]
print("may be used for research:", sorted(ok["patient"]))
```

P2 agreed only to reminders. P3 said yes and later no. **No record means no.**

Consent is not the only basis: a hospital may have to keep some records by law, for example. Which basis applies is a legal question.

!def Purpose limitation | The rule that data collected for one stated purpose is not used for a different one without a new, valid reason.

?check | Patients agreed to receive text reminders. The marketing team wants their numbers for a survey. What is right? | Do not use them: this is a new purpose | Use them, the hospital already has them | Use them, but only once | Use them, since agreeing to one message means agreeing to all | 0 | A survey is a different purpose and needs its own valid reason.

---
The safest data is the data you never collected. For each column, ask: **which step of the analysis needs it, and how exact must it be?**

| Column asked for | Needed for the waiting time study? | Keep |
|---|---|---|
| name, telephone | no | nothing |
| date of birth | only the age group | 10-year band |
| full postcode | only the area | first digits |
| arrival time | yes, to the minute | as it is |

```python
import pandas as pd
df = pd.DataFrame({"name": ["Ana Ruiz", "Tom Beck", "Li Wei"], "age": [34, 71, 38],
                   "postcode": ["10412", "10967", "20155"], "waited": [25, 48, 31]})
small = pd.DataFrame({"age_band": [f"{a // 10 * 10}-{a // 10 * 10 + 9}" for a in df["age"]],
                      "area": df["postcode"].str[:2],
                      "waited": df["waited"]})
print(small)
```

The study still works, and a thief would get much less. "We may need it one day" is not a purpose.

!def Data minimisation | Collecting and keeping only the data that the stated purpose needs, in the least exact form that still works.

?check | A study compares waiting times between age groups. Which column should the team ask for? | Date of birth | Name and date of birth | Date of birth and full address, to answer later questions too | Age in 10-year bands | 3 | The study needs groups, not exact dates.

---
drill | harm

=== privacy | Who can be recognised?
Sort the columns of every file into three kinds:

- **Direct identifiers** point to one person on their own: name, telephone number, email, patient number.
- **Quasi-identifiers** point to a person only in combination, and other people may know them: age, postcode, sex, job, date of a visit.
- **Sensitive values** are what we must protect: diagnosis, salary, religion.

Deleting the direct identifiers is only the first step. An attacker takes a second list with names **and** the same quasi-identifiers, and joins the two. This is a **linking attack**.

```anim Linking two lists that look harmless
h = pd.DataFrame({"postcode": [104, 104, 109], "born": [1951, 1988, 1988], "diagnosis": ["diabetes", "asthma", "HIV"]})
c = pd.DataFrame({"name": ["Bruno", "Clara"], "postcode": [109, 104], "born": [1988, 1951]})
F("The hospital file. The names are gone.", P("hospital", h))
F("A sports club publishes a list of its members, with names but without any diagnosis.", P("hospital", h), P("club", c))
F("Both lists have the postcode and the year of birth. Bruno has 109 and 1988.", T("postcode == 109 and born == 1988"), P("club", c, hl=[(0, 1), (0, 2)]), O("→"), P("hospital", h, hl=[(2, 0), (2, 1)]))
F("Only one row of the hospital file fits. Now everyone who has both lists knows Bruno's diagnosis.", T("club.merge(hospital)"), P("result", pd.DataFrame({"name": ["Bruno"], "diagnosis": ["HIV"]}), mark=[(0, 0), (0, 1)]))
```

!def Quasi-identifier | A column that does not identify a person alone, but can do so together with others.

?check | Which column is a quasi-identifier in a patient file? | Patient number | Blood test result | Year of birth | Email address, because it can be changed | 2 | Many people share a birth year, but together with other columns it can point to one person.

---
```figure Each extra column makes more people stand out
rng = np.random.default_rng(18); n = 2000
df = pd.DataFrame({"postcode": rng.integers(101, 121, n), "year": rng.integers(1935, 2008, n), "sex": rng.choice(["F", "M"], n)})
s = [(df.groupby(c)["sex"].transform("size") == 1).mean() * 100 for c in (["postcode"], ["postcode", "year"], ["postcode", "year", "sex"])]
fig, ax = plt.subplots(figsize=(5.6, 2.6)); n = ["postcode", "postcode\n+ birth year", "postcode\n+ birth year + sex"]
ax.barh(n[::-1], s[::-1], color=["#B42318", "#8A92A6", "#B9BDC7"], height=.6)
for i, v in enumerate(s[::-1]): ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=11, color="#16171B")
ax.set_xlim(0, 60); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.tick_params(left=False, labelsize=10); ax.set_title("Patients who are alone in their group", fontsize=11, loc="left")
```

To measure the risk, group the rows by all quasi-identifiers and look at the **smallest group**. If it has k people, the file is **k-anonymous**: each person looks the same as at least k − 1 others.

If k is too small, there are two tools:

1. **Generalise**: make values less exact, such as an age band instead of an age.
2. **Suppress**: remove the few rows that still stand out.

```anim From k = 1 to k = 3
d = pd.DataFrame({"age": [31, 34, 38, 52, 55, 59], "postcode": [104, 104, 107, 211, 213, 213]}); e = pd.DataFrame({"age": ["30-39"] * 3 + ["50-59"] * 3, "postcode": ["10*"] * 3 + ["21*"] * 3})
F("Six patients. Every combination of age and postcode appears once, so k = 1.", T("groupby(['age', 'postcode']).size()"), P("file", d, hl=np.ones((6, 2), bool)), O("→"), P("k", 1, hl=True))
F("Generalise the age to bands of ten years. But each band still has two postcodes.", T("age // 10 * 10"), P("file", pd.DataFrame({"age": e["age"], "postcode": d["postcode"]}), hl=[(i, 0) for i in range(6)]), O("→"), P("k", 1))
F("Generalise the postcode as well: keep two digits.", T("postcode // 10"), P("file", e, hl=[(i, 1) for i in range(6)]))
F("Now each combination belongs to three people. An attacker who knows one of them sees three rows.", T("groupby(['age', 'postcode']).size().min()"), P("file", e), O("→"), P("k", 3, mark=True))
```

!def k-anonymity | A file is k-anonymous if every combination of quasi-identifiers belongs to at least k rows. A larger k means that people are harder to single out.

?check | Groups by age band and area have 12, 7, 3 and 9 rows. What is k for this file? | 7.75, the average | 3, the smallest group | 12, the largest group | 31, because all rows together hide each person | 1 | The protection is only as good as the smallest group, so k = 3.

---
In practice you try several versions and choose one that protects enough and is still useful:

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(18)
n = 2000
df = pd.DataFrame({"postcode": rng.integers(101, 121, n),
                   "birth_year": rng.integers(1935, 2008, n),
                   "sex": rng.choice(["F", "M"], n)})
df["decade"] = df["birth_year"] // 10 * 10
df["area"] = df["postcode"] // 10
for quasi in [["postcode", "birth_year", "sex"], ["postcode", "decade", "sex"],
              ["area", "decade", "sex"]]:
    size = df.groupby(quasi)["sex"].transform("size")
    print(f"{' + '.join(quasi):28} k = {size.min()}   in groups under 5: {(size < 5).sum()}")
```

The third version leaves only 18 patients in small groups. Remove those 18 rows, and k is at least 5. Say so in the report, because the results no longer describe these patients.

Which k is enough? It depends on how sensitive the values are and on who can see the file.

---
**k-anonymity has a hole.** It hides *which row* is yours. It does not help if all rows in your group say the same thing.

```python
import pandas as pd
df = pd.DataFrame({"age_band": ["30-39"] * 4 + ["60-69"] * 4,
                   "area": ["10"] * 4 + ["21"] * 4,
                   "diagnosis": ["asthma", "flu", "diabetes", "flu"] + ["cancer"] * 4})
g = df.groupby(["age_band", "area"])["diagnosis"]
print(pd.DataFrame({"rows (k)": g.size(), "different diagnoses (l)": g.nunique()}))
```

Both groups have 4 rows. But anyone who knows that a man of 64 from area 21 is in the file now knows that he has cancer. Nobody had to find his row.

So count the **different sensitive values** in each group. If every group has at least l of them, the file is **l-diverse**. Here l = 1.

Even l = 3 is not perfect: three kinds of cancer still tell a lot. These measures find problems. They do not prove that a file is safe.

!def l-diversity | Every group with the same quasi-identifiers contains at least l different values of the sensitive column.

?check | A group has 20 people with the same quasi-identifiers, and all of them have the same diagnosis. What does an attacker learn? | Nothing, because k = 20 is large | Only the size of the group | The name of each of the 20 people, because all rows look the same | The diagnosis of anyone known to be in that group | 3 | All rows give the same answer.

---
"We hashed the telephone numbers, so the file is anonymous." This is a common error. A **hash** is a function that turns a text into a fixed code. You cannot calculate backwards, but you can **try all possible inputs**:

```python
import hashlib, hmac
def h(text): return hashlib.sha256(text.encode()).hexdigest()[:16]

in_file = h("555-73012")                              # what the shared file shows
print("in the file:", in_file)
book = {h(f"555-{i:05}"): f"555-{i:05}" for i in range(100_000)}
print("found again:", book[in_file])

key = b"secret, stored in another system"
safer = hmac.new(key, b"555-73012", "sha256").hexdigest()[:16]
print("with a secret key:", safer, "| in the book:", safer in book)
```

With a **secret key**, the trick fails, as long as the key stays secret. But this is still **pseudonymisation**, not anonymisation: whoever has the key can go back, and the quasi-identifiers are still there. It helps to join tables inside an organisation. It does not make a file safe to publish.

!def Pseudonymisation | Replacing identifiers with codes, so that a person can be identified only with extra information that is stored separately. The data is still personal data.

?check | A company hashes the 5-digit staff number, without a key, and publishes the file. Why is this weak? | Anyone can hash all 100,000 numbers and compare | Hash functions often give a random result | A hash can be calculated backwards | Hashing works only when the numbers are sorted first | 0 | There are few possible inputs, so trying them all takes a moment.

---
drill | privacy

=== noise | Hiding one person with noise
Perhaps you never share the rows, only totals and averages, and only for groups of at least five people. Is that safe?

```python
import pandas as pd
march = pd.Series([2900, 3100, 2800, 3300, 2700, 3200, 3000, 5000])   # pay in one team
april = march.iloc[:-1]                                              # one person left
print("report for March:", len(march), "people, average", march.mean())
print("report for April:", len(april), "people, average", april.mean())
print("the person who left:", len(march) * march.mean() - len(april) * april.mean())
```

Each report follows the rule. Together they give the exact pay of one person: 8 × 3,250 − 7 × 3,000 = 5,000. A rule about group size cannot stop this. We need results that hide the effect of one person, so we add a little **random noise**.

!def Differencing attack | Learning about one person by comparing two results that differ only by that person.

---
The simplest form of noise is a coin. You want to know how many employees drink alcohol at work. Few will say yes openly. So each person throws a coin in secret:

- **Heads:** answer truthfully.
- **Tails:** throw again. Say "yes" for heads and "no" for tails.

A "yes" proves nothing about one person, because it may come from the coin. But for the whole group, the coins can be calculated out. This is **randomised response**.

```anim Taking the coins out of the answer
F("1,000 people answer. 340 say yes, but nobody knows who meant it.", P("yes", 340, hl=True), P("of", 1000))
F("About 500 people got tails on the first coin. About half of them said yes only because of the second coin.", T("1000 / 2 / 2"), P("yes from coins", 250, hl=True))
F("The rest of the yes answers are from people who told the truth.", T("340 - 250"), P("all yes", 340), O("−"), P("coins", 250), O("="), P("true yes", 90, hl=True))
F("About 500 people told the truth, and 90 of them said yes.", T("90 / 500"), P("true yes", 90), O("÷"), P("truthful", 500), O("="), P("estimate", "18%", mark=True))
F("As one formula for the rates: 2 × 0.34 − 0.5.", T("estimate = 2 * yes_rate - 0.5"), P("estimate", 0.18, mark=True))
```

```python
import numpy as np
rng = np.random.default_rng(4)
n = 4000
truth = rng.random(n) < 0.18
first, second = rng.random(n) < 0.5, rng.random(n) < 0.5
answer = np.where(first, truth, second)
print("said yes:       ", round(answer.mean() * 100, 1), "%")
print("estimated truth:", round((2 * answer.mean() - 0.5) * 100, 1), "%")
print("real truth:     ", round(truth.mean() * 100, 1), "%")
```

The estimate misses by about two points. This is the price of privacy: you need more people for the same precision.

!def Randomised response | A survey method in which chance decides whether a person answers truthfully. Each single answer can be denied, but the rate for the group can still be estimated.

?check | In this coin method, 40% of people say yes. What is the estimated true rate? | 40% | 15% | 30% | 80%, because the result has to be doubled | 2 | 2 × 0.40 − 0.5 = 0.30.

---
**Differential privacy** turns this idea into a promise that can be measured. Take two versions of a file: one with you and one without you. Any published result must be **almost equally likely** in both. So nobody can say with confidence whether you are in it.

The word "almost" is a number, **epsilon** (ε). The probability of any result may change by a factor of at most e^ε:

- ε = 0.1: at most 1.1 times. Strong protection, much noise.
- ε = 1: at most 2.7 times.
- ε = 10: about 22,000 times. The promise is nearly empty.

For a **count**, adding or removing one person changes the result by at most 1. This is the **sensitivity**. Add noise from the **Laplace distribution**, a curve with a sharp peak at zero, with scale = sensitivity / ε.

```python
import numpy as np
rng = np.random.default_rng(7)
true = 43                                       # patients with a rare illness
for eps in [0.1, 0.5, 1, 2]:
    noisy = true + rng.laplace(0, 1 / eps, size=5)
    print(f"epsilon {eps:3}: scale {1 / eps:4.1f} ", noisy.round().astype(int).tolist())
```

```figure With or without you, the answer could be the same
x = np.linspace(33, 53, 801); L = lambda m, e: e / 2 * np.exp(-e * abs(x - m)); fig, ax = plt.subplots(figsize=(5.6, 2.8))
ax.fill_between(x, np.minimum(L(43, .5), L(42, .5)), color="#EAF0FF"); ax.plot(x, L(43, .5), color="#2F5BD3", lw=2); ax.plot(x, L(42, .5), color="#16171B", lw=2, ls="--")
ax.text(44.1, .235, "file with you: 43", color="#2F5BD3", fontsize=10); ax.text(41, .235, "file without you: 42", color="#16171B", fontsize=10, ha="right")
ax.set_ylim(0, .28); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("published count (epsilon = 0.5)"); ax.set_xticks(range(34, 53, 3))
```

If the published count is 45, either file could have produced it.

!def Epsilon (ε) | The measure of privacy loss in differential privacy. Smaller means more noise and stronger protection.

?check | What happens if you change epsilon from 1 to 0.1 for a count? | The noise gets 10 times larger | The noise gets 10 times smaller | The count itself falls to a tenth | Nothing changes, because epsilon only describes the noise | 0 | The scale is 1 / ε. It goes from 1 to 10: better protection and a less exact result.

---
Noise has a weak point: **ask often enough, and it averages out**.

```figure The same question again and again: the noise disappears
rng = np.random.default_rng(3); x = 43 + rng.laplace(0, 10, 1000); k = np.arange(1, 1001); fig, ax = plt.subplots(figsize=(5.6, 2.7))
ax.plot(k, np.cumsum(x) / k, color="#2F5BD3", lw=2); ax.axhline(43, color="#16171B", lw=1.2, ls="--"); ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"]); ax.minorticks_off(); ax.set_ylim(20, 50)
ax.text(1.1, 44.2, "true count: 43", fontsize=10); ax.text(14, 32.5, "average of the noisy answers", fontsize=10, color="#2F5BD3"); ax.set_xlabel("times the question was asked (epsilon = 0.1)"); ax.set_ylabel("count")
```

Each answer uses up some privacy. The rule is simple: **the epsilons add up**. A hundred answers with ε = 0.1 cost up to 10 in total, and the promise is gone.

So the owner of the data sets a **privacy budget**, for example a total of 1. Each question takes a part of it. When it is used up, no more questions are answered.

One saving is allowed. If you count patients in five age groups, each person is in only **one** group. The whole table costs ε once, not five times.

!def Privacy budget | The total epsilon that all published results from one data set may use together.

?check | The budget is 1.0. Three reports used 0.2, 0.3 and 0.4. How much may the next one use? | 1.0, each report has its own budget | 0.1 | 0.9 | 0.4, the largest epsilon used so far | 1 | The epsilons add up to 0.9, so 0.1 is left.

---
**When is the result still useful?** For a count, the noise misses by 1/ε on average, whatever the size of the count. Large groups hardly notice it, and small ones do:

| True count | Average miss at ε = 0.5 | In percent |
|---|---|---|
| 10 | 2 | 20% |
| 10,000 | 2 | 0.02% |

For a **sum**, such as total pay, one person can change the result by a lot. So first set a limit, for example 6,000 a month, and treat every higher value as 6,000. Then the sensitivity is 6,000.

For real releases, use a tested library, because small errors in the noise can break the promise. Say in the report how much noise was added.

---
drill | noise

=== fairness | Is the model fair to every group?
A hospital has a model that chooses patients for an extra care programme. We compare two groups, A and B, with 100 people each.

| | Group A | Group B |
|---|---|---|
| need the programme | 50 | 20 |
| chosen by the model | 50 | 20 |
| chosen and need it | 40 | 16 |

The **selection rate** is the number chosen ÷ all people in the group: 50% in A and 20% in B. If the rates are equal, we have **demographic parity**.

Divide the lower rate by the higher one: 20 / 50 = 0.4. In the United States, guidance for hiring uses a limit of 0.8, the **four-fifths rule**, as a sign that a closer look is needed. It is not a verdict: here the groups have different needs.

!def Demographic parity | All groups have the same selection rate, whatever their real need or result.

---
The second kind of measure looks at **mistakes**:

- **True positive rate** (TPR): of those who need it, how many are chosen? If the groups have the same TPR, we have **equal opportunity**.
- **False positive rate** (FPR): of those who do *not* need it, how many are chosen?
- **Precision**: of those who are chosen, how many really need it?

```python
import pandas as pd
rows = [("A", 1, 1, 40), ("A", 1, 0, 10), ("A", 0, 1, 10), ("A", 0, 0, 40),
        ("B", 1, 1, 16), ("B", 1, 0, 4), ("B", 0, 1, 4), ("B", 0, 0, 76)]
t = pd.DataFrame([r[:3] for r in rows for _ in range(r[3])], columns=["group", "need", "chosen"])
for name, g in t.groupby("group"):
    print(name, "| selected", g["chosen"].mean(),
          "| TPR", g.loc[g["need"] == 1, "chosen"].mean(),
          "| FPR", g.loc[g["need"] == 0, "chosen"].mean(),
          "| precision", g.loc[g["chosen"] == 1, "need"].mean())
```

TPR and precision are 80% in both groups. Yet the selection rates are 0.5 and 0.2, and the false positive rates are 0.2 and 0.05. The same model is fair by two measures and unfair by two others.

!def Equal opportunity | People who truly need or deserve the positive result have the same chance to get it in every group. The true positive rates are equal.

?check | In group A, 40 of 50 patients in need are chosen. In group B, 12 of 20. What does this show? | B is favoured, because fewer are missed there | The model is fair, because 40 is more than 12 | Nothing at all, because the two groups do not have the same size | Patients in need have a lower chance in B | 3 | TPR is 80% in A and 60% in B, so equal opportunity fails.

---
Many models give a **score**, not only yes or no. It is **calibrated** if, among people with a score of 0.6, about 60% really have the result, **in each group**.

```figure The same score hides more need in group B
rng = np.random.default_rng(6); s = np.linspace(.1, .8, 8); fig, ax = plt.subplots(figsize=(5.2, 3.2)); n = 1500
a = [(rng.random(n) < v).mean() for v in s]; b = [(rng.random(n) < v + .15).mean() for v in s]
ax.plot([0, 1], [0, 1], color="#B9BDC7", lw=1.2); ax.plot(s, a, "o-", color="#2F5BD3", lw=1.8, ms=5); ax.plot(s, b, "o-", color="#B42318", lw=1.8, ms=5)
ax.text(.08, .5, "group B:\nneed is higher\nthan the score", color="#B42318", fontsize=10); ax.text(.6, .38, "group A:\nscore is right", color="#2F5BD3", fontsize=10)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("score from the model"); ax.set_ylabel("share who really need it")
```

In this invented example, patients of group B with a score of 0.4 need the programme as often as patients of group A with 0.55. With one limit for all, B gets less help for the same need.

This has happened. In 2019 a study in the journal *Science*, by Ziad Obermeyer and colleagues, looked at a model used in US health care. It predicted health **costs** in place of health **needs**. Less money was spent on Black patients with the same needs, so at equal scores they were sicker than white patients. The target column was the problem.

!def Calibration | A score is calibrated if the real rate matches it: of people with a score of 0.6, about 60% have the result.

?check | Of the patients with a score of 0.4, 40% of group A and 55% of group B need care. What does this mean? | The score is too low for B | The score is too high for B | The model is calibrated in both groups | Group B has more patients in the file, so its rate is higher | 0 | In B the real need is higher than the score says.

---
**Why can we not have everything?** Because the groups start from different rates of need. Try to give both groups the same selection rate:

```anim Equal selection breaks something else
c = ["chosen", "right", "wrong"]
F("The model as it is. In both groups 80% of the chosen patients really need the programme.", T("precision = right / chosen"), P("model", pd.DataFrame([[50, 40, 10], [20, 16, 4]], columns=c, index=["A", "B"])), O("→"), P("precision", pd.DataFrame({"%": [80, 80]}, index=["A", "B"])))
F("The selection rates are 50% and 20%. Suppose we demand 50% in both groups.", T("chosen in B = 50"), P("chosen", pd.DataFrame({"now": [50, 20], "wanted": [50, 50]}, index=["A", "B"]), hl=[(1, 1)]))
F("But only 20 people in B need it. Even a perfect model must choose 30 who do not.", T("50 - 20"), P("chosen", 50), O("−"), P("need it", 20), O("="), P("wrong", 30, hl=True))
F("Precision in B falls to 40% at best. Equal selection was bought with unequal precision.", T("20 / 50"), P("best case", pd.DataFrame([[50, 40, 10], [50, 20, 30]], columns=c, index=["A", "B"]), hl=[(1, 2)]), O("→"), P("precision", pd.DataFrame({"%": [80, 40]}, index=["A", "B"]), mark=[(1, 0)]))
```

Error rates behave the same way. If precision and TPR are fixed, the false positive rate follows from the rate of need, p:

FPR = p / (1 − p) × (1 − precision) / precision × TPR

For A: 1 × 0.25 × 0.8 = 0.20. For B: 0.25 × 0.25 × 0.8 = 0.05. This is arithmetic: unless the rates of need are equal or the model makes no mistakes, some measures must differ.

So **people must choose**, before the model is used, and write down why:

| If the main harm is ... | Look first at |
|---|---|
| people in need are missed | equal TPR |
| innocent people are accused or checked | equal FPR |
| the score guides a decision by a doctor | calibration |
| past unfairness shaped the data itself | selection rates, and the target column |

?check | Two groups have different real rates of need, and the model is not perfect. What is true? | A better algorithm can make all measures equal | The model must be unfair to the smaller group | Not all fairness measures can be equal at once | All measures become equal once the group column is removed | 2 | When the rates of need differ, equal precision and equal TPR force different FPRs.

---
"We removed the group column, so the model cannot discriminate." It can, because other columns carry the same information. Such a column is a **proxy**.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(9)
n = 4000
group = rng.choice(["A", "B"], n)
north = np.where(group == "A", rng.random(n) < 0.85, rng.random(n) < 0.15)
past = rng.random(n) < np.where(group == "A", 0.6, 0.4)       # old, unequal decisions
df = pd.DataFrame({"group": group, "area": np.where(north, "North", "South"), "past": past})
rate = df.groupby("area")["past"].mean()                      # the model sees only the area
df["approved"] = df["area"].map(rate) >= 0.5
print("past approvals: ", df.groupby("group")["past"].mean().round(2).to_dict())
print("model approvals:", df.groupby("group")["approved"].mean().round(2).to_dict())
```

The model never saw the group. Still, it approves 84% of A and 15% of B. The old difference of 20 points became one of 69.

So **keep the group column for testing**, protected and separate from the model. And **ask where the target came from**: a model that learns from unfair decisions repeats them.

Give the size of each group and an interval as well (lesson 6). A rate from 12 people proves little.

!def Proxy | A column that carries much of the information of another one, such as an area that nearly gives away a person's group.

?check | A bank removes nationality from its credit model but keeps the postcode. What should it do next? | Nothing, the model is now fair | Remove the test data as well | Delete more columns until the model approves the same share of everyone | Compare the results by nationality in a protected test | 3 | The postcode may act as a proxy. The bank sees this only by measuring results by group.

---
drill | fairness

=== governance | Who is responsible?
**Data governance** turns good intentions into rules with names beside them. The first question for every table is: **who decides about it?**

- The **data owner** is a manager who decides who may use the data and for what.
- The **data steward** looks after its quality, definitions and documentation.

Next, give each table a **class**:

| Class | Example | Rule |
|---|---|---|
| public | opening hours | anyone |
| confidential | patient addresses | named roles only |
| restricted | diagnoses | named roles, every access recorded |

A list of all tables with owner, class, purpose and storage time is called a **data catalogue**. A spreadsheet is a good start.

!def Data governance | The roles, rules and checks that decide who may do what with data, for how long, and who is responsible when something goes wrong.

---
**Access follows the role, not the person.** Each role gets only what its work needs. This is called **least privilege**.

```python
import pandas as pd
rights = {"doctor": {"name", "phone", "diagnosis", "age"},
          "reception": {"name", "phone"},
          "analyst": {"age", "diagnosis"}}
patients = pd.DataFrame({"name": ["Ana", "Tom"], "phone": ["555-11", "555-12"],
                         "diagnosis": ["asthma", "flu"], "age": [34, 71]})
def view(df, role):
    allowed = rights.get(role, set())               # an unknown role sees nothing
    return df[[c for c in df.columns if c in allowed]]

for role in ["reception", "analyst", "visitor"]:
    print(role, "sees", list(view(patients, role).columns))
```

The default matters most: **a role that is not in the list sees nothing**. In a real system the database enforces these rules, not a notebook.

!def Least privilege | Each person or program gets only the access that its task needs, and only for as long as it is needed.

?check | A nurse becomes a data analyst in the same hospital. What should happen to her access? | She keeps the old rights and also gets all the new ones | The nurse rights end and the analyst rights begin | She gets full access to save time | Nothing changes until she asks for it in writing | 1 | Rights follow the current role.

---
**Data should have an end date**, because old data can still be stolen. A **retention rule** says how long each kind of data is kept. The periods below are invented: real ones often come from law or contracts.

```python
import pandas as pd
files = pd.DataFrame({"file": ["cv_2023", "cv_2026", "visits_2015", "claims_2017"],
                      "kind": ["job application", "job application", "visit log", "claim"],
                      "created": pd.to_datetime(["2023-05-02", "2026-08-15", "2015-03-01", "2017-11-20"]),
                      "hold": [False, False, False, True]})
keep_years = {"job application": 1, "visit log": 10, "claim": 7}
today = pd.Timestamp("2026-12-01")
files["ends"] = [c + pd.DateOffset(years=keep_years[k]) for c, k in zip(files["created"], files["kind"])]
files["delete"] = (files["ends"] < today) & ~files["hold"]
print(files[["file", "ends", "hold", "delete"]].to_string(index=False))
```

The claim from 2017 is past its date, but it has a **hold**: a court case is still open, so it must stay. Each hold needs a reason and an owner. Remember the copies as well: exports, laptops and backups.

---
An **audit log** records who opened what, when and why. It helps to find misuse, and it stops some of it, because people know that it exists. Someone has to read it.

```python
import pandas as pd
log = pd.DataFrame([["Ines", "reception", "phone", 40], ["Omar", "analyst", "diagnosis", 1200],
                    ["Ines", "reception", "diagnosis", 1], ["Lena", "doctor", "diagnosis", 15],
                    ["Omar", "analyst", "diagnosis", 48000], ["Lena", "doctor", "phone", 12]],
                   columns=["user", "role", "column", "rows"])
rights = {"doctor": {"phone", "diagnosis"}, "reception": {"phone"}, "analyst": {"diagnosis"}}
log["not allowed"] = [c not in rights.get(r, set()) for r, c in zip(log["role"], log["column"])]
log["very large"] = log["rows"] > 10_000
print(log[log["not allowed"] | log["very large"]].to_string(index=False))
```

Two entries need a question, not an accusation. Ines may have made a mistake, and the system let her. Omar may have a good reason for 48,000 rows. Ask, write down the answer, and correct the cause. Users must not be able to change the log.

!def Audit log | A protected record of each access to data: who, when, which data, how much and for what purpose.

?check | The log shows that a receptionist opened one diagnosis. What is the best first step? | Ask her, and check the rights in the system | Dismiss her at once | Delete the entry because it is only one | Send her name to all staff as a warning example | 0 | The log shows what happened, not why.

---
The last rule is to **write it down**. A **data sheet** says where the data came from, who is missing, what it may be used for and when it ends. A **model card** does the same for a model. One page each is enough.

Many of these habits are also law. The European Union's **GDPR** (General Data Protection Regulation) has seven principles. In simple words:

| Principle | In this lesson |
|---|---|
| lawful, fair and transparent | tell people what you do and why |
| purpose limitation | use data for the stated purpose |
| data minimisation | keep only what you need |
| accuracy | correct what is wrong |
| storage limitation | set an end date |
| integrity and confidentiality | control access and protect the data |
| accountability | be able to show all of this |

In general, the GDPR covers pseudonymised data, but not data that is truly anonymous. Health data gets extra protection. Other countries have their own laws. This is an overview, not legal advice.

!def Model card | A short document about a model: its purpose, uses to avoid, training data, results for each group, known limits and owner.

?check | A new team finds a model without documentation. Which part of a model card would best prevent harm? | The number of lines of code | The name of the programming language | The uses to avoid and the results by group | A long history of all earlier versions with dates | 2 | It tells the team where the model must not be used and for whom it works badly.

---
drill | governance

=== mistakes | Mistakes to watch for
- **Deleting names and saying "anonymous".** Check combinations of the other columns.
- **Reporting only the average effect.** Show who loses.
- **Using old consent for a new purpose.** Check the purpose and the latest answer.
- **Stopping at k.** A large group with one diagnosis gives it away: check l as well.
- **Trusting a plain hash.** With few possible inputs, all of them can be tried.
- **Publishing two exact results that differ by one person.** The difference is that person.
- **Adding noise without a budget.** Repeated answers average it away.
- **Testing one fairness measure.** Look at selection, errors and calibration, then choose and explain.
- **Deleting the group column and stopping there.** Proxies remain, and you can no longer test.

=== summary | Summary
| Idea | Remember |
|---|---|
| harm | who gains, who is in the data, who pays, what if it works |
| consent | for a purpose; the latest answer counts; no record means no |
| minimisation | only what is needed, as rough as possible |
| quasi-identifiers | harmless alone, identifying together |
| k-anonymity | the smallest group has k people |
| l-diversity | each group has l different sensitive values |
| hashing with a key | pseudonymous, still personal data |
| randomised response | true rate = 2 × yes rate − 0.5 |
| Laplace noise | scale = sensitivity / ε |
| privacy budget | the epsilons add up |
| demographic parity | equal selection rates |
| equal opportunity | equal true positive rates |
| calibration | a score of 0.6 means 60% in each group |
| governance | owner, class, role, end date, log, documents |

**Interview questions.** *Is a file without names anonymous?* Not until I have checked the quasi-identifiers: I look for the smallest group and for groups with only one sensitive value. *Your model selects 50% of one group and 20% of the other. Is it unfair?* It is a reason to look closer: I compare the real rates of need, the true and false positive rates and the calibration, and ask which mistake does the most harm.

=== exam | Data ethics exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a release check for a patient data set
A hospital group wants to share a patient file with a university. Write the functions that prepare the file and check it before release. `df` is a pandas DataFrame with one row per patient. `quasi` is a list of column names. In every function, **a missing value counts as a value of its own**, and `df` itself must not change.

1. `coarsen(df)`: a new DataFrame. Replace the column `age` with a column `age_band`: `"40-49"` for ages 40 to 49, and so on in steps of ten; `"90+"` for 90 and older; `"unknown"` for a missing age. Cut each text in `postcode` to its first two characters. All other columns stay the same, and the order of columns is free.
2. `smallest_group(df, quasi)`: k, the number of rows in the smallest group with equal values in all `quasi` columns.
3. `at_risk(df, quasi, k=5)`: the sorted list of index labels of the rows in groups with **fewer than** k rows.
4. `diversity(df, quasi, sensitive)`: l, the smallest number of different values of the column `sensitive` in any group.
5. `noisy_counts(df, col, epsilon, rng)`: a dictionary from each value of `col` (it has no missing values here) to a noisy count. In sorted order of the values, draw `rng.laplace(0, 1 / epsilon)` once for each and add it to the count. Round to a whole number, and use 0 if the result is negative.
6. `review(df, direct, quasi, sensitive, k=5, l=2)`: the list of problems, empty if there are none. First `"remove phone"` for each name in the list `direct` that is a column of `df`, in the order of `direct`. Then `"k is 1, needs 5"` if k is too small. Then `"l is 1, needs 2"` if l is too small.

An empty list does not prove that the release is safe or legal: a person still has to decide.

project | releasecheck
