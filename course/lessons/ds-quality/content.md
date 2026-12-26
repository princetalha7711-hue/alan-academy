=== why | Bad data, confident answers
A diabetes clinic wants to know whether its new education programme lowers blood sugar. The analyst merges the lab results with the patient register and finds a clear answer: patients in the programme have an average HbA1c of 6.9%, others 8.4%. The board is delighted.

A week later a nurse notices something odd. Patients whose lab test was never done have HbA1c stored as **0**, not as missing. The programme happened to enrol many patients whose first test was still pending. Those zeros pulled the programme's average down. With the zeros removed, the difference shrinks from 1.5 points to 0.3.

Nothing in the code was wrong. The **data** was wrong, and the analysis believed it. Most of the time a data scientist spends on a new dataset goes into finding problems like this one, before any statistics.

```python
hba1c_programme = [7.2, 6.8, 0, 7.5, 0, 7.9, 7.1]
clean = [x for x in hba1c_programme if x > 0]
print("with zeros:", round(sum(hba1c_programme) / len(hba1c_programme), 2))
print("zeros removed:", round(sum(clean) / len(clean), 2))
```

!def Data quality | How fit a dataset is for the question you are asking: whether values are present, valid, consistent, unique, up to date and correct. The same data can be good enough for one question and useless for another.

?check | Why did the clinic's first answer go wrong? | The analyst used the wrong statistical test for comparing the two groups | Missing tests were stored as 0 and treated as real values | The programme had too few patients to measure | The average is the wrong summary for HbA1c | 1 | Zeros meaning "not tested" were averaged as if they were real, very low results. That is a data quality problem, not a statistics problem.

---
Quality problems are cheap to find early and expensive to find late. Found while exploring, a strange zero costs ten minutes. Found after the board has announced the programme's success, it costs trust. So experienced analysts check the data **before** they answer the question, with a short, repeatable routine that this lesson teaches:

| Step | Question | Topic |
|---|---|---|
| 1 | Which kinds of problem could this data have? | the six dimensions |
| 2 | What is missing, and why? | missing data |
| 3 | Which values break the rules of the real world? | validation rules |
| 4 | Is the table shaped for analysis? | tidy data |
| 5 | What did I find and change, and can someone repeat it? | the quality report |

?check | When is the cheapest time to find a data quality problem? | After the results are published | While exploring, before the analysis | During the final presentation | Only after a user complains that a number in a published report looks wrong | 1 | Checking quality first takes minutes; finding the problem after decisions were made costs much more.

=== dimensions | Six kinds of data problem
Data quality has six standard dimensions. Naming them gives you a checklist, so you look for each kind of problem instead of only the ones you happen to notice.

| Dimension | Question | Clinic example |
|---|---|---|
| completeness | is the value there? | 12% of patients have no HbA1c |
| validity | does it follow the rules? | HbA1c of 0 or 45, which is impossible |
| consistency | does it agree with other data? | discharge date before admission date |
| uniqueness | is each thing recorded once? | the same patient registered twice |
| timeliness | is it recent enough? | addresses last updated in 2019 |
| accuracy | is it true? | weight typed in pounds into a kg field |

!def Data quality dimensions | Six standard checks: completeness (values present), validity (values follow the rules), consistency (values agree across fields and tables), uniqueness (no duplicates), timeliness (recent enough) and accuracy (values match reality).

```python
import pandas as pd
p = pd.DataFrame({
    "patient": ["P1", "P2", "P3", "P3", "P4"],
    "hba1c": [7.1, None, 0.0, 0.0, 45.0],
    "admitted": ["2026-03-01", "2026-03-04", "2026-03-05", "2026-03-05", "2026-03-09"],
    "discharged": ["2026-03-04", "2026-03-02", "2026-03-08", "2026-03-08", "2026-03-12"],
})
print("missing hba1c:", p["hba1c"].isna().sum())
print("impossible hba1c:", ((p["hba1c"] < 3) | (p["hba1c"] > 20)).sum())
print("discharged before admitted:", (pd.to_datetime(p["discharged"]) < pd.to_datetime(p["admitted"])).sum())
print("duplicate rows:", p.duplicated().sum())
```

Five rows, four kinds of problem. Real tables have the same problems, just spread over millions of rows where you cannot see them by eye.

?check | A discharge date earlier than the admission date is a problem of which dimension? | Completeness | Consistency | Uniqueness | Timeliness | 1 | Both values may be valid dates, but they disagree with each other, so it is a consistency problem.

---
Accuracy is the hardest dimension, because a wrong value can look perfectly normal. A weight of 154 is valid for a person in kilograms, but wrong if the nurse typed pounds. You find accuracy problems by comparing with **another source**: the same patient's weight last month, a second system, or a physical check of a sample.

```python
import pandas as pd
w = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "last_month": [70, 82, 64, 91], "today": [71, 181, 63, 90]})
w["ratio"] = (w["today"] / w["last_month"]).round(2)
print(w)
print(w[(w["ratio"] > 1.5) | (w["ratio"] < 0.67)])
```

P2 more than doubled in a month. That is not a real weight change; it is 82 kg typed as pounds (181 lb is 82 kg). Only the comparison with last month could show it.

?check | A patient's weight is recorded as 154 and every check on range passes. How could you tell it is wrong? | It cannot be wrong, because every range check on the column has passed | Compare it with another source, such as last month's weight | Round it to the nearest 10 | Convert every weight in the table to pounds | 1 | Accuracy means matching reality. A value that is valid can still be wrong; another source shows it.

---
**Uniqueness** problems hide behind small differences. "Ayesha Khan", "ayesha khan " and "Ayesha  Khan" are one person, three rows. Before counting duplicates, normalise the key: lower case, trim spaces, collapse double spaces.

```python
import pandas as pd
c = pd.DataFrame({"name": ["Ayesha Khan", "ayesha khan ", "Ayesha  Khan", "Bilal Ahmed"], "phone": ["0300-1234567", "03001234567", "0300 1234567", "0321-7654321"]})
c["name_key"] = c["name"].str.lower().str.strip().str.split().str.join(" ")
c["phone_key"] = c["phone"].str.replace(r"\D", "", regex=True)
print(c[["name_key", "phone_key"]])
print("exact duplicates:", c.duplicated(["name"]).sum(), "| after normalising:", c.duplicated(["name_key", "phone_key"]).sum())
```

```anim Normalising keys reveals hidden duplicates
import pandas as pd
c = pd.DataFrame({"name": ["Ayesha Khan", "ayesha khan ", "Ayesha  Khan", "Bilal Ahmed"]})
k = c.assign(key=c["name"].str.lower().str.strip().str.split().str.join(" "))
F("Four customer rows. Exact matching finds no duplicates: every string is different.", T("c.duplicated(['name']).sum()  # 0"), P("customers", c))
F("Lower case, strip the edges, collapse inner spaces. The three Ayesha rows become the same key.", T("c['name'].str.lower().str.strip().str.split().str.join(' ')"), P("with key", k, hl=[(0, 1), (1, 1), (2, 1)]))
F("Now duplicated() marks rows 2 and 3 as repeats of row 1. There are two customers, not four.", T("k.duplicated(['key'])"), P("with key", k, mark=[(1, 1), (2, 1)]))
```

?check | Why normalise names before checking for duplicates? | To make the names neater and easier for people to read in the final report | Small differences in case and spaces hide the same person | pandas cannot compare text that has capital letters | Normalised names take up less memory | 1 | "Ayesha Khan" and "ayesha khan " are different strings but the same customer. Normalising makes them match.

---
drill | dimensions

=== missing | Missing data, and why it is missing
Missing values are the most common data problem. The first step is to see them; the second, more important step is to ask **why** they are missing, because the reason decides what you may do about them.

Missing values arrive in many disguises. pandas recognises `NaN` and `None`, but data from real systems also uses `0`, `-1`, `999`, `"N/A"`, `"unknown"` and empty strings. Find them and turn them into real missing values first.

```python
import pandas as pd
import numpy as np
lab = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"],
                    "hba1c": [7.1, 0, 8.2, -1, 6.4], "smoker": ["no", "N/A", "yes", "", "no"]})
lab["hba1c"] = lab["hba1c"].replace({0: np.nan, -1: np.nan})
lab["smoker"] = lab["smoker"].replace({"N/A": np.nan, "": np.nan})
print(lab)
print(lab.isna().sum())
```

!def Missing value code | A placeholder that a system stores instead of leaving a value empty, such as 0, -1, 999, "N/A" or an empty string. It must be converted to a real missing value, or it is averaged and counted as if it were data.

?check | A column of ages contains several 999s. What should you do first? | Average them with the other ages | Check whether 999 means "unknown" and convert it to missing | Delete the whole column from the table, since it cannot be trusted any more | Replace 999 with the largest real age | 1 | 999 is a common code for "not recorded". Confirm it, then convert to NaN so it does not distort averages.

---
Statisticians describe three reasons a value can be missing. You rarely know for sure which one you have, but asking the question changes what you do.

| Type | Meaning | Example | What dropping rows does |
|---|---|---|---|
| MCAR: missing completely at random | missingness has nothing to do with anything | a lab machine broke on random days | fewer rows, no bias |
| MAR: missing at random | missingness depends on **other recorded** columns | older patients skip the online survey more often | bias, which you can correct using those columns |
| MNAR: missing not at random | missingness depends on the **missing value itself** | people with very high incomes skip the income question | bias that the data cannot reveal |

!def MNAR (missing not at random) | Data where a value is more likely to be missing because of what the value is, such as the sickest patients missing follow-up visits. Dropping or simple filling then gives biased answers, and the data alone cannot show it.

```anim Three reasons for missing values
import numpy as np
import pandas as pd
d = pd.DataFrame({"age": [25, 34, 52, 61, 70, 78], "score": [8.0, 7.5, 6.0, 5.5, 4.0, 3.5]})
F("Six patients with an age and a health score (higher is healthier). Now some scores go missing.", T("full data"), P("patients", d))
F("MCAR: a broken machine loses two results at random. The rest are still a fair sample.", T("missing at random days"), P("MCAR", d, ghost=[(1, 1), (4, 1)]))
F("MAR: older patients skip the online form. Missingness depends on age, which we can see and adjust for.", T("depends on a column we have"), P("MAR", d, ghost=[(4, 1), (5, 1)], hl=[(4, 0), (5, 0)]))
F("MNAR: the sickest patients miss follow-up, so the lowest scores are the ones missing. The average of what is left looks healthier than reality.", T("depends on the missing value itself"), P("MNAR", d, ghost=[(4, 1), (5, 1)], mark=[(0, 1), (1, 1), (2, 1), (3, 1)]))
```

?check | Patients who feel worst are most likely to skip a follow-up survey. What kind of missingness is this? | MCAR | MNAR | MAR | It is not missing data | 1 | Whether the value is missing depends on the value itself (how bad they feel), so it is missing not at random.

---
Look at missingness **by group** before deciding anything. If one hospital, one month or one channel has far more gaps than the others, the gaps are not random, and an overall average hides it.

```python
import pandas as pd
import numpy as np
s = pd.DataFrame({"site": ["north"] * 5 + ["south"] * 5,
                  "hba1c": [7.1, np.nan, 6.8, 7.4, 7.0, np.nan, np.nan, 8.9, np.nan, 9.3]})
print("overall missing share:", s["hba1c"].isna().mean())
print(s.groupby("site")["hba1c"].apply(lambda x: x.isna().mean()))
```

South is missing 60% of its results, north 20%. Averaging only the tests that exist would mostly describe north.

?check | 30% of a column is missing overall, but 70% at one site and 5% at the others. What does this tell you? | The data is missing completely at random | The gaps are not random; check that site first | Drop the column, it is unusable | Fill every gap with the overall mean of the column so that the sites match | 1 | Missingness that differs by group is not random. Find out what happens at that site before trusting any average.

---
Once you know the pattern, choose a strategy, and **write down** what you did:

| Strategy | When it is reasonable | Danger |
|---|---|---|
| drop rows with missing values | few gaps, and likely MCAR | biased if gaps are not random; loses data |
| fill with mean or median | few gaps, quick descriptive work | shrinks the spread; hides real differences |
| fill within groups | gaps depend on a known column (MAR) | still only a guess |
| add an "is missing" flag | the gap itself carries meaning | adds a column to explain |
| leave as missing and report it | MNAR, or when the gap matters | must be shown honestly |

```python
import pandas as pd
import numpy as np
s = pd.DataFrame({"site": ["north", "north", "north", "south", "south", "south"],
                  "hba1c": [7.0, np.nan, 7.4, 9.1, 8.7, np.nan]})
s["hba1c_missing"] = s["hba1c"].isna()
s["overall_fill"] = s["hba1c"].fillna(s["hba1c"].mean()).round(2)
s["site_fill"] = s["hba1c"].fillna(s.groupby("site")["hba1c"].transform("median")).round(2)
print(s)
```

Filling the south patient with the overall mean (8.05) pulls them towards north's healthy values; filling within the site (8.9) is more believable. The flag keeps the fact that it was a guess.

```anim Filling a gap overall or within its group
import numpy as np
import pandas as pd
s = pd.DataFrame({"site": ["north", "north", "north", "south", "south", "south"], "hba1c": [7.0, np.nan, 7.4, 9.1, 8.7, np.nan]})
o = s.assign(fill=s["hba1c"].fillna(s["hba1c"].mean()).round(2))
g = s.assign(fill=s["hba1c"].fillna(s.groupby("site")["hba1c"].transform("median")).round(2))
F("Two sites, two missing results. South's patients have much higher HbA1c.", T("s"), P("s", s, ghost=[(1, 1), (5, 1)]))
F("Overall mean: both gaps get 8.05. The south patient is pulled towards north's values.", T("s['hba1c'].fillna(s['hba1c'].mean())"), P("overall fill", o, hl=[(1, 2), (5, 2)]))
F("Within the site: north's gap gets 7.2, south's 8.9. Each guess comes from patients like them.", T("fillna(s.groupby('site')['hba1c'].transform('median'))"), P("site fill", g, mark=[(1, 2), (5, 2)]))
```

?check | Most gaps are at a site whose patients are much sicker. Which fill is most reasonable? | The overall mean of everyone in the dataset, so every gap gets the same value | The median within each site, with a flag | Zero, to show it is missing | The highest value in the column | 1 | The gap depends on site, so a guess from the same site is closer, and a flag records that it is a guess.

---
drill | missing

=== rules | Validation rules
A validation rule is a statement that must be true for every row, written as code. "HbA1c is between 3 and 20." "Discharge is on or after admission." "Every order belongs to a known customer." Writing rules turns vague worry about the data into a list of exact problems you can count, fix and report.

!def Validation rule | A condition every row must meet, written so a computer can check it, such as `3 <= hba1c <= 20` or `discharged >= admitted`. Rows that break a rule are flagged for review, not silently deleted.

Rules come in four kinds:

| Kind | Checks | Example |
|---|---|---|
| range | a number lies between limits | 0 < age < 120 |
| allowed values | a category is in a known list | sex in {"F", "M", "X"} |
| format | text matches a pattern | phone has 11 digits |
| cross-field | fields agree with each other | discharged >= admitted |

```python
import pandas as pd
v = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "age": [34, 0, 71, 130],
                  "sex": ["F", "M", "female", "X"], "phone": ["03001234567", "0300123", "03211234567", "03451234567"]})
v["bad_age"] = ~v["age"].between(1, 119)
v["bad_sex"] = ~v["sex"].isin(["F", "M", "X"])
v["bad_phone"] = ~v["phone"].str.fullmatch(r"\d{11}")
print(v)
```

?check | `~df["sex"].isin(["F", "M", "X"])` flags which rows? | Rows where sex is F, M or X | Rows where sex is anything else | Rows where sex is missing, and only those, because isin skips the gaps | Every row in the table | 1 | `isin` is True for allowed values; `~` flips it, so the result marks the rows whose value is not allowed.

---
Combine the rules into one table of problems: one column per rule, one row per record. Then count by rule, and look at the rows that break any rule.

```python
import pandas as pd
v = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "age": [34, 0, 71, 130, 52],
                  "admitted": pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-05", "2026-03-06", "2026-03-08"]),
                  "discharged": pd.to_datetime(["2026-03-03", "2026-03-04", "2026-03-04", "2026-03-09", "2026-03-10"])})
rules = pd.DataFrame({
    "age_range": ~v["age"].between(1, 119),
    "dates_order": v["discharged"] < v["admitted"],
})
print(rules.sum())
print("rows breaking any rule:", v.loc[rules.any(axis=1), "patient"].tolist())
```

```anim Rules make a problem table
import pandas as pd
v = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "age": [34, 0, 71, 130], "stay": [2, 3, -1, 4]})
r = pd.DataFrame({"age_range": ~v["age"].between(1, 119), "bad_stay": v["stay"] < 0})
F("Four records. Two rules: age between 1 and 119, and a stay can not be negative.", T("v"), P("records", v))
F("Rule 1 flags P2 (age 0) and P4 (age 130).", T("~v['age'].between(1, 119)"), P("records", v, hl=[(1, 1), (3, 1)]), O("→"), P("age_range", r[["age_range"]], hl=[(1, 0), (3, 0)]))
F("Rule 2 flags P3, discharged before admitted.", T("v['stay'] < 0"), P("records", v, hl=[(2, 2)]), O("→"), P("bad_stay", r[["bad_stay"]], hl=[(2, 0)]))
F("Put the rules side by side. `rules.any(axis=1)` marks every record with at least one problem: P2, P3 and P4.", T("rules.any(axis=1)"), P("rules", r, mark=[(1, 0), (2, 1), (3, 0)]))
```

?check | `rules.any(axis=1)` on a table of True/False rule columns returns what? | One value per rule: did any record break it? | One value per record: did it break any rule? | The total number of broken rules | The first rule that was broken | 1 | axis=1 works across the columns of each row, so you get one True or False per record.

---
A rule that checks two tables is called **referential integrity**: every key in one table must exist in the other. Orders for customers who do not exist, or lab results for unknown patients, usually mean a broken export or a join on the wrong column.

```python
import pandas as pd
patients = pd.DataFrame({"patient": ["P1", "P2", "P3"]})
labs = pd.DataFrame({"patient": ["P1", "P2", "P2", "P7", "P9"], "hba1c": [7.1, 6.9, 7.3, 8.8, 9.0]})
orphans = labs[~labs["patient"].isin(patients["patient"])]
print("lab results with no patient:", orphans["patient"].tolist())
m = labs.merge(patients, on="patient", how="left", indicator=True)
print(m["_merge"].value_counts())
```

?check | Lab results exist for patients P7 and P9, who are not in the register. What should you do? | Drop them silently and carry on | Flag them and ask where they came from | Add P7 and P9 to the register yourself | Average them with the other patients | 1 | Orphan keys usually mean a broken export or a wrong join key. Flag and investigate; silently dropping them can hide a bigger problem.

---
What do you do with rows that break rules? Not one fixed answer, but one fixed habit: **never change data silently**. For each rule decide, and record, one of: fix it from a trusted source, set it to missing, exclude the row from this analysis, or keep it and note it. Keep the original column and write your cleaned value to a new one, so anyone can see what changed.

```python
import pandas as pd
import numpy as np
v = pd.DataFrame({"patient": ["P1", "P2", "P3"], "age": [34, 0, 130]})
v["age_clean"] = v["age"].where(v["age"].between(1, 119), np.nan)
v["age_note"] = np.where(v["age"].between(1, 119), "", "out of range, set to missing")
print(v)
```

?check | An impossible age is found. Which is the best practice? | Overwrite it with a guess in the same column | Keep the original and write a cleaned value with a note | Delete the row and do not mention it, since one row cannot change the result | Leave it as it is, since it is only one row | 1 | Keeping the original and recording the change means anyone can check or reverse your decision later.

---
drill | rules

=== tidy | Tidy data
Even clean data can be the wrong **shape**. Spreadsheets are often laid out for people to read: months across the top, one block per hospital, a total row at the bottom. Analysis tools work best on **tidy** data, a simple shape defined by Hadley Wickham in 2014.

!def Tidy data | A table where each variable is a column, each observation is a row, and each kind of observational unit is its own table. Almost every pandas, plotting and modelling tool expects data in this shape.

This table is not tidy: the months are values, but they sit in the column names.

```python
import pandas as pd
wide = pd.DataFrame({"clinic": ["North", "South"], "Jan": [120, 95], "Feb": [131, 88], "Mar": [127, 102]})
print(wide)
long = wide.melt(id_vars="clinic", var_name="month", value_name="visits")
print(long)
```

After `melt`, there is one column per variable (clinic, month, visits) and one row per observation (one clinic in one month). Now "average visits per month" or "a line chart by clinic" is one line of code.

```anim melt turns columns into rows
import pandas as pd
w = pd.DataFrame({"clinic": ["North", "South"], "Jan": [120, 95], "Feb": [131, 88]})
l = w.melt(id_vars="clinic", var_name="month", value_name="visits")
F("Wide: months are hidden in the column names. Each row holds two observations.", T("wide"), P("wide", w, hl=[(0, 1), (0, 2)]))
F("melt keeps `clinic` as an id and stacks the month columns. North's Jan and Feb become two rows.", T("wide.melt(id_vars='clinic', var_name='month', value_name='visits')"), P("long", l, hl=[(0, 2), (2, 2)]))
F("Every row is now one clinic in one month, and month is a real column you can group or filter by.", T("long.groupby('month')['visits'].mean()"), P("long", l, mark=[(r, 1) for r in range(4)]))
```

?check | A table has one row per student and one column per exam: `maths`, `physics`, `chemistry`. What is untidy about it? | Nothing: it is already tidy | The subject is a variable stored in the column names | There are too few rows, so it should be repeated once for every subject | Student names should be columns | 1 | "Subject" is a variable, but its values (maths, physics, chemistry) are column names. melt it into student, subject, score.

---
Other common untidy shapes, and the fix for each:

| Problem | Example | Fix |
|---|---|---|
| variable in column names | `Jan`, `Feb`, `Mar` | `melt` |
| two variables in one column | `"M_25-34"` holds sex and age band | `str.split` into two columns |
| one variable spread over rows | rows "min" and "max" for each day | `pivot` |
| summary rows mixed with data | a "Total" row at the bottom | remove it; compute totals yourself |
| several units in one table | patient details repeated on every visit | split into a patients table and a visits table |

```python
import pandas as pd
d = pd.DataFrame({"group": ["M_25-34", "F_25-34", "M_35-44", "Total"], "patients": [40, 52, 37, 129]})
d = d[d["group"] != "Total"].copy()
d[["sex", "age_band"]] = d["group"].str.split("_", expand=True)
print(d[["sex", "age_band", "patients"]])
print("total, computed:", d["patients"].sum())
```

?check | A column holds values like "F_35-44". What is the tidy fix? | Leave it, since it is only one column | Split it into a sex column and an age band column | Melt it into one row per character so that each letter has its own row | Convert it to a number | 1 | It stores two variables in one column. `str.split("_", expand=True)` gives one column for each.

---
`pivot` is the reverse of `melt`: it spreads one variable over columns. Use it when one measurement has been stored as several rows, such as a minimum and a maximum temperature for each day:

```python
import pandas as pd
t = pd.DataFrame({"day": ["Mon", "Mon", "Tue", "Tue"], "measure": ["min", "max", "min", "max"], "temp": [14, 26, 15, 29]})
tidy = t.pivot(index="day", columns="measure", values="temp").reset_index()
tidy["range"] = tidy["max"] - tidy["min"]
print(tidy)
```

Whether a table is tidy depends on the question. For "the daily temperature range", min and max are two variables of one day, so they belong in two columns. Ask what one observation is, and shape the table so each observation is one row.

?check | Rows hold `day, measure, value` where measure is "min" or "max". You need the daily range. What do you do? | melt the table into longer form | pivot measure into columns, then subtract | Group by measure and sum the values | Sort by value and take the difference of neighbours | 1 | For this question min and max are two variables of one day, so pivot them into columns and subtract.

---
drill | tidy

=== report | The data quality report
Every analysis should come with a short record of the data's quality and of what you changed. It protects you (decisions are visible), helps the next analyst (they do not repeat your work) and helps the reader judge how much to trust the result.

!def Data quality report | A short, repeatable summary of a dataset: rows and columns, the grain, missing values per column, rule failures, duplicates, and every cleaning decision with its reason. It is produced by code, so it can be run again on next month's data.

The core of the report is a profile: one row per column, with its type, missing share, number of distinct values and range.

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "age": [34, np.nan, 71, 52, 45],
                   "hba1c": [7.1, 6.9, np.nan, np.nan, 8.2], "site": ["north", "north", "south", "south", "north"]})
profile = pd.DataFrame({
    "missing_share": df.isna().mean().round(2),
    "distinct": df.nunique(),
    "min": df.min(numeric_only=True),
    "max": df.max(numeric_only=True),
})
print(profile)
```

```figure Missing share per column: the first chart of any quality report
fig, ax = plt.subplots(figsize=(6.4, 2.8))
cols = ["patient", "site", "age", "smoker", "hba1c", "bmi"]
share = [0.0, 0.0, 0.04, 0.11, 0.22, 0.31]
bars = ax.barh(cols, share, color=["#9AA3AF" if s < 0.1 else "#2F5BD3" for s in share])
ax.axvline(0.1, color="#B42318", ls="--", lw=1)
ax.text(0.102, 5.25, "10% review line", color="#B42318", fontsize=8.5, va="center")
for b, s in zip(bars, share): ax.text(s + 0.005, b.get_y() + b.get_height() / 2, f"{s:.0%}", va="center", fontsize=8.5)
ax.set_xlim(0, 0.4); ax.set_xlabel("share of rows missing"); ax.set_title("Clinic dataset, 4,120 patients")
ax.xaxis.set_major_formatter(lambda x, p: f"{x:.0%}")
```

A sorted bar chart of missing shares shows at a glance which columns need a decision before they are used.

?check | Why should a quality report be produced by code, not written by hand? | Code reports look more professional | It can be run again on next month's data | Hand-written reports are not allowed in companies that follow data rules | Code finds problems that do not exist | 1 | Data arrives again and again. A report made by code checks every new batch the same way, in seconds.

---
The second part of the report is the **decision log**: what you found, what you did and why. Keep it short and specific.

```python
log = [
    {"issue": "hba1c stored as 0 when not tested (61 rows)", "action": "set to missing", "why": "0 is not a possible result"},
    {"issue": "12 duplicate patients after normalising names", "action": "kept the most recent record", "why": "register confirms one person each"},
    {"issue": "south site missing 60% of hba1c", "action": "kept as missing, reported by site", "why": "gaps are not random"},
]
for row in log:
    print(f"- {row['issue']}: {row['action']} ({row['why']})")
```

?check | Which line belongs in a decision log? | Cleaned the data | Set 61 HbA1c zeros to missing, because 0 is not a possible result | The data had some problems, which were cleaned up before the analysis started | Data is fine now | 1 | A useful log says exactly what was found, what was done and why, so anyone can check or repeat it.

---
Finally, turn your checks into a function that returns a pass or fail for the whole dataset. Run it at the start of every analysis, and teams later run it automatically every time new data arrives (you will build that in the ML Engineering course).

```python
import pandas as pd
import numpy as np
def quality_gate(df, max_missing=0.1):
    problems = []
    share = df.isna().mean()
    for col, s in share[share > max_missing].items():
        problems.append(f"{col}: {s:.0%} missing")
    if df.duplicated().any():
        problems.append(f"{df.duplicated().sum()} duplicate rows")
    return len(problems) == 0, problems

df = pd.DataFrame({"age": [34, np.nan, 71, 52], "hba1c": [7.1, 6.9, 7.4, np.nan]})
ok, problems = quality_gate(df)
print("passed" if ok else "failed", problems)
```

?check | A quality gate fails on a new batch. What should happen next? | Run the analysis anyway and see | Look at the listed problems before analysing | Lower the threshold until it passes, then carry on with the analysis as planned | Delete the rows the gate complains about | 1 | The gate exists to stop analysis on bad data. Read what failed and decide, then record the decision.

---
drill | report

=== mistakes | Mistakes to watch for
- **Trusting zeros and codes.** 0, -1, 999, "N/A" and "" often mean "unknown". Convert them before any average.
- **Dropping missing rows without asking why.** If gaps are not random, dropping them biases the result.
- **Filling with one overall mean.** It shrinks the spread and pulls groups together; fill within groups and flag the guess.
- **Checking duplicates on raw text.** Normalise case, spaces and punctuation first.
- **Fixing data silently.** Keep the original, write cleaned values to new columns, and log every decision.
- **Confusing valid with accurate.** A value can pass every rule and still be wrong; compare with another source.
- **Analysing a wide spreadsheet as it is.** Make it tidy first: one variable per column, one observation per row.
- **Leaving "Total" rows in.** They double every sum.

=== summary | Summary
| Idea | Remember |
|---|---|
| six dimensions | completeness, validity, consistency, uniqueness, timeliness, accuracy |
| missing value codes | convert 0, -1, 999, "N/A", "" to NaN first |
| MCAR, MAR, MNAR | at random; depends on other columns; depends on the value itself |
| filling | within groups, with a flag; never silently |
| validation rule | a condition every row must meet, written as code |
| referential integrity | every key must exist in the table it refers to |
| tidy data | one variable per column, one observation per row; melt and pivot |
| quality report | profile, rule failures, decision log; produced by code |

**Interview questions.** *How do you handle missing data?* First find disguised codes, then look at how missingness varies by group and ask why it is missing (MCAR, MAR, MNAR). Then choose: drop, fill within groups with a flag, or keep and report, and record the decision. *What is tidy data?* Each variable a column, each observation a row, each observational unit its own table. *A value passes every validation rule. Is it correct?* Not necessarily: validity is not accuracy; compare with a second source.

=== exam | Data quality exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a quality check for clinic records
A diabetes clinic sends you patient records as a list of dictionaries such as `{"patient": " p1", "site": "north", "age": 52, "hba1c": 0}`. Write the functions of a quality check that runs before any analysis.

1. `clean_key(s)`: the patient key in a standard form: spaces removed from both ends and upper case. `" p1"` becomes `"P1"`.
2. `to_missing(rows, col, codes)`: a new list of new dictionaries in which every value of `col` that is in `codes` is replaced by `None`. The original rows must not change.
3. `missing_share(rows, col)`: the share of rows whose `col` is `None`, rounded to 3.
4. `rule_failures(rows)`: a dictionary with two counts, `"age"` for ages that are not `None` and outside 1 to 119, and `"hba1c"` for HbA1c values that are not `None` and outside 3 to 20.
5. `duplicates(rows)`: the number of rows whose cleaned patient key already appeared in an earlier row.

project | quality
