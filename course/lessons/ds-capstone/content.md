=== why | Three quick answers
A chain of four physiotherapy clinics has a problem. The director says: "We lose patients because they miss their appointments. A company offers to phone every patient before the visit, for 2 euros a call. Should we buy this?"

Before anyone looks closely, three people already have an answer:

- The reception manager: "Yes. Of course a call helps."
- The finance manager: "No. Our own staff already phone some patients, and those patients miss **more** appointments."
- The head of operations: "The problem is the Harbour clinic. Start there."

The last two even have numbers:

```python
import numpy as np, pandas as pd
def bookings(seed=9, n=12000):                 # makes the invented data
    rng = np.random.default_rng(seed)
    clinic = rng.choice(["Centre", "Harbour", "Hill", "Park"], n)
    wait = rng.exponential(np.where(clinic == "Harbour", 22, 11)).astype(int)
    k = np.digitize(wait, [7, 21])             # wait group: 0, 1 or 2
    before = rng.random(n) < 0.2
    called = rng.random(n) < np.array([0.10, 0.25, 0.60])[k] + 0.15 * before
    risk = np.array([0.05, 0.13, 0.28])[k] + 0.08 * before
    missed = rng.random(n) < risk - np.array([0.01, 0.03, 0.10])[k] * called
    group = np.array(["0-6 days", "7-20 days", "21+ days"])[k]
    return pd.DataFrame({"clinic": clinic, "wait": wait, "group": group,
                         "before": before, "called": called, "missed": missed})
df = bookings()
print("missed, % of bookings")
print((df.groupby("called")["missed"].mean() * 100).round(1).to_dict())
print((df.groupby("clinic")["missed"].mean() * 100).round(1).to_dict())
```

The numbers are correct. The conclusions are not. This lesson shows why, and finds an answer that nobody had suggested.

The clinics and all data are invented. The first function in the code creates 12 weeks of bookings. In real work you would read a file there. We know the true effect of a call, so we can check whether the analysis finds it.

!def Capstone | A final piece of work that uses everything learned before it. Here: one complete analysis.

?check | The finance manager says: "Patients who got a call missed more, so calls do not work." What is the best reply? | You are right, the numbers prove it | The numbers must contain an error | Who did the staff choose to call? | Calls always work, so there must be a mistake in the data | 2 | If staff call the patients who are most likely to miss, the called group looks worse even when the call helps.

=== frame | From a vague request to a question
"Should we buy this?" sounds like a question for data, but it is not one yet. Buy it for whom? What counts as success? Start with the **decision**, and work back to the number that would settle it.

```anim From a worry to a question that data can answer
F("Step 1: the worry. True, but nobody can calculate it.", T("We lose patients because they miss appointments."), P("can we answer it?", "no", hl=True))
F("Step 2: the decision behind it. Ask: what will you do differently after my analysis?", T("Buy the call service, or not?"), P("options", ["all", "none"]))
F("Step 3: look for more options. A service can be bought for some bookings only.", T("Which bookings should get a call?"), P("options", ["all", "some", "none"], hl=np.array([0, 1, 0], bool)))
F("Step 4: the number that decides. How many missed visits does a call prevent, per 100 bookings?", T("missed without a call - missed with a call"), P("points prevented", "?", hl=True))
F("Step 5: the line. The answer matters only if we know which value is large enough.", T("Worth it when the points prevented pay for the calls."), P("prevented", "?"), O(">"), P("needed", "5", mark=True))
```

The finished question is:

> For which bookings, if any, does a phone call the day before prevent enough missed visits to pay for itself?

!def Analytical question | A question that names the action, the group, the outcome and the comparison, so that a number can answer it and the answer leads to a choice.

?check | Which question is ready for analysis? | Does a call cut missed visits by 5 points after a wait of 21+ days? | Are our patients loyal? | Why is everything going wrong at the clinics? | What can all of our data tell us about our patients, staff and rooms? | 0 | It names the action, the group, the outcome and the size that matters.

---
Next, find the people. A **stakeholder** is anyone who decides, does the work, or is affected. Talk to them before you write code.

| Who | Their role | Ask them |
|---|---|---|
| director | decides | What will you do if the answer is yes, no, or "only for some"? |
| reception staff | make the calls today | Whom do you call, and how do you choose? |
| finance | pays | What does an empty hour really cost? |
| patients | receive the calls | Do you want a call? |
| owner of the booking system | knows the data | What do the status codes mean? |

The receptionists say: "We have no rule. When there is time, we call people who booked long ago, and people who missed a visit before." So the called patients are not like the others, and we know which columns we need for a fair comparison.

!def Stakeholder | A person or group who decides about, works with, or is affected by the result of an analysis.

---
Now fix the **success measure**, before you look at any result. Later, you would be tempted to choose one that looks good.

- **Outcome:** a booking is *missed* when the patient does not come and did not cancel. Cancelled bookings are left out.
- **Effect:** the missed rate without a call minus the missed rate with a call, in percentage points.
- **Value:** a visit brings in 50 euros. Finance found that 8 of 10 missed hours stay empty. So one missed visit costs 50 × 0.8 = 40 euros on average.

A call costs 2 euros. It pays for itself when it lowers the missed rate by at least 2 / 40 = 0.05, or **5 percentage points**. Below that it loses money, even if the effect is real. This is the **break-even effect**.

!def Break-even effect | The smallest effect at which an action pays for itself: the cost of the action for one case divided by the value of one success.

?check | A text message costs 0.10 euros and a saved visit is worth 40 euros. What is the break-even effect? | 4 points | 2.5 points | 10 points, because the cost is one tenth of a euro | 0.25 points | 3 | 0.10 / 40 = 0.0025, which is 0.25 percentage points.

---
Last, write a **plan** of one page.

| Part | Our plan |
|---|---|
| question | for which bookings does a call pay for itself? |
| data | bookings and call log, last 12 weeks, four clinics |
| method | compare called and not called bookings in the same wait group |
| decision rule | call a group if its effect is clearly above 5 points |
| not included | why patients stop treatment; text messages |

Then ask whether the data **can** answer the question. Suppose about 1,500 bookings with long waits were called and 900 were not, and about 1 in 4 is missed:

```python
import math
n_called, n_other, rate = 1500, 900, 0.25
se = math.sqrt(rate * (1 - rate) * (1 / n_called + 1 / n_other))
print("standard error:", round(se * 100, 1), "points")
print("95% margin: about +/-", round(1.96 * se * 100, 1), "points")
```

A true effect of 10 points would be clearly above the break-even value of 5. An effect of 6 points would be hard to separate from it.

!def Scope | What an analysis will and will not cover, agreed at the start.

?check | Halfway through, the director asks: "Can you also find out why patients dislike the car park?" What do you do? | Add it at once, since the director asked | Note it as a separate question and finish the agreed one first | Say that it is not possible | Stop the current work, because the new question must be more important | 1 | The plan says what is included. A new question can be planned next, without delaying the decision.

---
drill | frame

=== prepare | Several tables, one clean table
The data comes from two systems: the **booking system** and the **phone log**. Ask three questions about each table: What does one row stand for? Which column is the key? What looks strange?

```python
import pandas as pd
book = pd.DataFrame({
    "id": [101, 102, 103, 103, 104, 105],
    "clinic": ["Harbour", "harbour ", "Hill", "Hill", "Park", "PARK"],
    "status": ["came", "missed", "came", "came", "cancelled", "missed"]})
print("rows:", len(book), " different ids:", book["id"].nunique())
print("clinics:", book["clinic"].unique())
book["clinic"] = book["clinic"].str.strip().str.title()
book = book.drop_duplicates("id")
print(book)
```

Booking 103 appears twice, and two clinics are written in different ways. Write down each problem, what you did and why: "Booking 103 twice; kept one row; exported twice with equal values."

!def Grain | What one row of a table stands for, for example one booking or one phone call.

?check | The booking table has 6 rows and 5 different booking numbers. What do you do first? | Look at the repeated rows and find out why they are there | Delete the first row of the table | Continue, since one row is not important | Calculate the results twice, once with each half of the rows | 0 | A repeated key may be a double export or two real events. The right fix depends on which one it is.

---
Now join the phone log. Its grain is one **call**, not one booking: when nobody answers, staff try again. If you join it directly, one booking becomes several rows.

```anim How a join quietly adds missed visits
b = pd.DataFrame({"id": [101, 102, 103], "missed": [0, 1, 0]}); c = pd.DataFrame({"id": [102, 102, 102, 103], "call": [1, 2, 3, 1]})
F("Three bookings. One was missed: the rate is 1 in 3, or 33%.", P("bookings", b))
F("The phone log. Staff tried booking 102 three times.", P("bookings", b), P("calls", c, hl=np.array([[1, 1]] * 3 + [[0, 0]], bool)))
F("Join them directly: booking 102 now has three rows. The missed rate becomes 3 in 5, or 60%.", T('bookings.merge(calls, on="id", how="left")'), P("joined", b.merge(c, on="id", how="left").fillna("-"), hl=np.array([[0] * 3] + [[1] * 3] * 3 + [[0] * 3], bool)))
F("Instead, first bring the log to one row for each booking.", T('calls.groupby("id").size()'), P("calls per booking", pd.DataFrame({"id": [102, 103], "calls": [3, 1]}), mark=np.ones((2, 2), bool)))
F("Now join. Three rows go in and three rows come out. The rate is 33% again.", T('how="left", validate="one_to_one"'), P("joined", pd.DataFrame({"id": [101, 102, 103], "missed": [0, 1, 0], "calls": [0, 3, 1]}), mark=np.ones((3, 3), bool)))
```

The wrong join gives no error. To be safe, use `validate`. Then pandas stops when a key is repeated:

```python
import pandas as pd
book = pd.DataFrame({"id": [101, 102, 103], "missed": [0, 1, 0]})
calls = pd.DataFrame({"id": [102, 102, 102, 103]})
try:
    book.merge(calls, on="id", how="left", validate="one_to_one")
except pd.errors.MergeError:
    print("stopped: the key is not unique on both sides")
per_booking = calls.groupby("id").size().rename("calls").reset_index()
full = book.merge(per_booking, on="id", how="left", validate="one_to_one")
full["calls"] = full["calls"].fillna(0).astype(int)
assert len(full) == len(book)
print(full)
```

A booking that is not in the log had no call, so here a missing value means 0. That is not true in every table.

?check | You join 12,000 bookings to the phone log with a left join and get 13,100 rows. What happened? | 1,100 new patients were found | Some bookings have no call | Some bookings match more than one call | The left join has removed all of the bookings without a call | 2 | A left join keeps every booking, and repeats it for each matching row.

---
The next check is about **time**. Look at this phone log. Which calls could have prevented a missed visit?

```python
import pandas as pd
visits = pd.DataFrame({"id": [201, 202, 203, 204],
                       "visit": pd.to_datetime(["2026-09-07 10:00"] * 4),
                       "missed": [True, True, False, True]})
calls = pd.DataFrame({"id": [201, 202, 203],
                      "time": pd.to_datetime(["2026-09-07 11:30", "2026-09-06 16:00", "2026-09-06 16:10"])})
d = visits.merge(calls, on="id", how="left", validate="one_to_one")
d["any_call"] = d["time"].notna()
d["called_before"] = d["time"] < d["visit"]
print(d[["id", "missed", "any_call", "called_before"]])
```

Booking 201 was called at 11:30, **after** the missed visit at 10:00. Staff asked: "Where were you?" The call happened *because* of the missed visit. If you count such calls, calls look bad.

The rule: **a cause must come before its effect**.

!def Time check | A test that every explaining column was already known before the outcome happened.

?check | You want to know whether a welcome letter keeps customers. Which column must you **not** use to explain who left? | The date of the first order | The age at sign-up | The region where the customer lived in the week before the letter was sent | The reason for leaving, noted in the last call | 3 | It exists only because the customer left.

---
Finally, keep a record of every row that you removed, and compare the end result with a number from **outside** your code.

```python
import numpy as np, pandas as pd
ids = np.concatenate([np.arange(12_520), np.arange(180)])          # 180 rows exported twice
raw = pd.DataFrame({"id": ids, "status": np.where(ids >= 12_000, "cancelled", "open")})
log = [("rows in the export", len(raw))]
d = raw.drop_duplicates("id")
log.append(("after removing copies", len(d)))
d = d[d["status"] != "cancelled"]
log.append(("after removing cancelled", len(d)))
print(pd.DataFrame(log, columns=["step", "rows"]).to_string(index=False))

official = 12_520                                                  # from the clinics' own report
assert log[1][1] == official, "does not match the clinics' report"
assert d["id"].is_unique and d.notna().all().all()
print("all checks passed:", len(d), "bookings")
```

The clinics' own report also says 12,520 bookings, so no rows are missing. The `assert` lines stop the code next month if the new data has a problem.

!def Reconciliation | Comparing a total from your data with the same total from an independent source, and explaining any difference.

?check | Your table has 11,400 visits, but the finance report says 12,000. What now? | Find out which 600 are missing and why | Use 11,700, the middle of the two | Trust your own table, as it is newer | Multiply all of the results by 12,000 / 11,400, so that the totals agree | 0 | The missing 600 may be one clinic or one week.

---
drill | prepare

=== analyse | Explore, compare fairly, try to break it
Start with simple tables. Is Harbour worse, or does it only have different bookings? Look at the wait, the number of days between the booking and the visit.

```python
import numpy as np, pandas as pd
def bookings(seed=9, n=12000):                 # makes the invented data
    rng = np.random.default_rng(seed)
    clinic = rng.choice(["Centre", "Harbour", "Hill", "Park"], n)
    wait = rng.exponential(np.where(clinic == "Harbour", 22, 11)).astype(int)
    k = np.digitize(wait, [7, 21])             # wait group: 0, 1 or 2
    before = rng.random(n) < 0.2
    called = rng.random(n) < np.array([0.10, 0.25, 0.60])[k] + 0.15 * before
    risk = np.array([0.05, 0.13, 0.28])[k] + 0.08 * before
    missed = rng.random(n) < risk - np.array([0.01, 0.03, 0.10])[k] * called
    group = np.array(["0-6 days", "7-20 days", "21+ days"])[k]
    return pd.DataFrame({"clinic": clinic, "wait": wait, "group": group,
                         "before": before, "called": called, "missed": missed})
df = bookings()
order = ["0-6 days", "7-20 days", "21+ days"]
print("missed %, by clinic and wait")
print((df.pivot_table(index="clinic", columns="group", values="missed") * 100).round(1)[order])
print("share of bookings with 21+ days, %")
print((df["group"].eq("21+ days").groupby(df["clinic"]).mean() * 100).round(1).to_dict())
```

```figure Harbour is not worse: it has longer waits
rng = np.random.default_rng(9); n = 12000; clinic = rng.choice(["Centre", "Harbour", "Hill", "Park"], n); wait = rng.exponential(np.where(clinic == "Harbour", 22, 11)).astype(int); k = np.digitize(wait, [7, 21]); before = rng.random(n) < .2
called = rng.random(n) < np.array([.10, .25, .60])[k] + .15 * before; missed = rng.random(n) < np.array([.05, .13, .28])[k] + .08 * before - np.array([.01, .03, .10])[k] * called
d = pd.DataFrame({"c": clinic, "k": k, "m": missed * 100.0}); fig, ax = plt.subplots(1, 2, figsize=(7.4, 3), sharey=True, gridspec_kw={"width_ratios": [1, 1.35]})
names = ["Centre", "Harbour", "Hill", "Park"]; cols = ["#8A92A6", "#2F5BD3", "#B9BDC7", "#16171B"]; t = d.groupby("c").m.mean()
ax[0].bar(names, t[names], color=["#B9BDC7", "#2F5BD3", "#B9BDC7", "#B9BDC7"], width=.65); ax[0].tick_params(axis="x", labelsize=8)
for i, v in enumerate(t[names]): ax[0].text(i, v + .5, f"{v:.0f}", ha="center", fontsize=9)
q = d.pivot_table(index="c", columns="k", values="m")
for j, (c, col) in enumerate(zip(names, cols)): ax[1].bar(np.arange(3) + (j - 1.5) * .2, q.loc[c], width=.18, color=col, label=c)
ax[1].set_xticks(range(3), ["0-6 days", "7-20 days", "21+ days"]); ax[1].legend(fontsize=8.5, frameon=False, loc="upper left"); ax[1].set_xlabel("wait between booking and visit"); ax[0].set_ylabel("missed bookings (%)")
ax[0].set_title("All bookings: Harbour looks worst", fontsize=9.5, loc="left"); ax[1].set_title("Same wait: the clinics are close", fontsize=9.5, loc="left")
for a in ax: a.spines[["top", "right"]].set_visible(False)
```

For the same wait, Harbour is close to the others. It misses more because more than a third of its bookings are made at least three weeks ahead: a mix effect (lesson 12). We also found the most important column, **the wait**. The missed rate rises from about 7% to 24%.

?check | Harbour's missed rate is higher, but equal to the others for the same wait. What should the director hear? | Harbour's staff should work harder | Harbour has longer waits, and long waits go with missed visits | Harbour has no missed visits | Harbour's data is wrong, because a clinic cannot be both worse and equal | 1 | The difference comes from the mix of bookings.

---
Now the main question. First check **who got a call**:

```python
import numpy as np, pandas as pd
def bookings(seed=9, n=12000):                 # makes the invented data
    rng = np.random.default_rng(seed)
    clinic = rng.choice(["Centre", "Harbour", "Hill", "Park"], n)
    wait = rng.exponential(np.where(clinic == "Harbour", 22, 11)).astype(int)
    k = np.digitize(wait, [7, 21])             # wait group: 0, 1 or 2
    before = rng.random(n) < 0.2
    called = rng.random(n) < np.array([0.10, 0.25, 0.60])[k] + 0.15 * before
    risk = np.array([0.05, 0.13, 0.28])[k] + 0.08 * before
    missed = rng.random(n) < risk - np.array([0.01, 0.03, 0.10])[k] * called
    group = np.array(["0-6 days", "7-20 days", "21+ days"])[k]
    return pd.DataFrame({"clinic": clinic, "wait": wait, "group": group,
                         "before": before, "called": called, "missed": missed})
df = bookings()
order = ["0-6 days", "7-20 days", "21+ days"]
print("share called, %:", (df.groupby("group")["called"].mean() * 100).round(0)[order].to_dict())
print("share called, missed before:", (df.groupby("before")["called"].mean() * 100).round(0).to_dict())
rates = df.pivot_table(index="group", columns="called", values="missed").loc[order] * 100
rates.columns = ["not called", "called"]
rates["difference"] = rates["called"] - rates["not called"]
print(rates.round(1))
```

Staff called about 6 in 10 bookings with long waits, but only about 1 in 8 with short waits. So the wait is a **confounder** (lesson 11): it affects both who is called and who misses.

In total, called patients miss more. But in the two longer wait groups they miss **less**. In the shortest group they still miss slightly more, and the next page shows why.

```figure The same calls: bad in total, good for longer waits
rng = np.random.default_rng(9); n = 12000; clinic = rng.choice(["Centre", "Harbour", "Hill", "Park"], n); wait = rng.exponential(np.where(clinic == "Harbour", 22, 11)).astype(int); k = np.digitize(wait, [7, 21]); before = rng.random(n) < .2
called = rng.random(n) < np.array([.10, .25, .60])[k] + .15 * before; missed = rng.random(n) < np.array([.05, .13, .28])[k] + .08 * before - np.array([.01, .03, .10])[k] * called
fig, ax = plt.subplots(figsize=(6.4, 3.1)); sets = [np.ones(n, bool)] + [k == i for i in range(3)]
for i, m in enumerate(sets):
    a, b = missed[m & ~called].mean() * 100, missed[m & called].mean() * 100; x = i + (.35 if i else 0); c = "#B42318" if b > a else "#1F8A4F"
    ax.bar(x - .19, a, width=.34, color="#B9BDC7", label="no call" if i == 0 else None); ax.bar(x + .19, b, width=.34, color="#2F5BD3", label="call" if i == 0 else None)
    ax.text(x - .19, a + .5, f"{a:.1f}", ha="center", fontsize=8.5); ax.text(x + .19, b + .5, f"{b:.1f}", ha="center", fontsize=8.5); ax.text(x, max(a, b) + 3.2, f"{b - a:+.1f}", ha="center", fontsize=10, color=c, weight="bold")
ax.axvline(.67, color="#16171B", lw=.8, ls=":"); ax.set_xticks([0, 1.35, 2.35, 3.35], ["all bookings", "0-6 days", "7-20 days", "21+ days"]); ax.set_ylim(0, 35); ax.set_ylabel("missed bookings (%)"); ax.legend(fontsize=8.5, frameon=False, loc="upper left")
ax.set_title("In total calls look bad; after long waits they help", fontsize=10, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

?check | Called patients miss more in total, but less in the group with long waits. How can that be? | One of the two tables must be wrong | The calls work only on some days | The groups are too small, and with more data the total and the groups would agree | Staff called mostly long-wait bookings, which are missed more often anyway | 3 | The called group contains many risky bookings. More data would show the same picture.

---
Staff also call patients who missed a visit **before**, and these patients miss more often. So compare bookings with the same wait **and** the same history. Then combine the parts. The weight of each part is its share of the bookings.

```anim A fair comparison inside the group with 21+ days
t = pd.DataFrame({"no call": [27.45, 39.16], "call": [17.90, 28.61]}, index=["never missed", "missed before"])
F("Bookings with a wait of 21+ days, split by history. The cells show the missed rate in %.", P("missed %", t))
F("Subtract inside each row. Both rows compare like with like.", T("no call - call"), P("missed %", t), O("→"), P("prevented", pd.DataFrame({"points": [9.55, 10.55]}, index=["never missed", "missed before"]), hl=np.ones((2, 1), bool)))
F("How common is each row? These shares are the weights.", T("rows in this part / rows in the group"), P("share", pd.DataFrame({"weight": [0.79, 0.21]}, index=["never missed", "missed before"]), hl=np.ones((2, 1), bool)))
F("Multiply and add.", T("0.79 * 9.55 + 0.21 * 10.55"), P("effect of a call", 9.76, mark=True))
F("We set 5 points as break-even before we started. The estimate is almost twice as large.", P("effect", 9.76, mark=True), O(">"), P("needed", 5))
```

The code does this for all three wait groups and adds a 95% interval.

```python
import numpy as np, pandas as pd
def bookings(seed=9, n=12000):                 # makes the invented data
    rng = np.random.default_rng(seed)
    clinic = rng.choice(["Centre", "Harbour", "Hill", "Park"], n)
    wait = rng.exponential(np.where(clinic == "Harbour", 22, 11)).astype(int)
    k = np.digitize(wait, [7, 21])             # wait group: 0, 1 or 2
    before = rng.random(n) < 0.2
    called = rng.random(n) < np.array([0.10, 0.25, 0.60])[k] + 0.15 * before
    risk = np.array([0.05, 0.13, 0.28])[k] + 0.08 * before
    missed = rng.random(n) < risk - np.array([0.01, 0.03, 0.10])[k] * called
    group = np.array(["0-6 days", "7-20 days", "21+ days"])[k]
    return pd.DataFrame({"clinic": clinic, "wait": wait, "group": group,
                         "before": before, "called": called, "missed": missed})
def effect(d):
    """Missed visits prevented by a call, in points, and its standard error."""
    total, var = 0, 0
    for _, part in d.groupby("before"):
        w = len(part) / len(d)
        yes, no = part.loc[part["called"], "missed"], part.loc[~part["called"], "missed"]
        total += w * (no.mean() - yes.mean())
        var += w ** 2 * (yes.var(ddof=0) / len(yes) + no.var(ddof=0) / len(no))
    return total * 100, var ** 0.5 * 100

df = bookings()
for g in ["0-6 days", "7-20 days", "21+ days"]:
    e, se = effect(df[df["group"] == g])
    print(f"{g:9}  prevented {e:4.1f} points  (95% interval {e - 1.96 * se:4.1f} to {e + 1.96 * se:4.1f})")
```

This is the main result. For long waits a call prevents about 10 missed visits in 100. For short waits the estimate is about 1, now in the right direction, but the interval includes zero.

!def Stratified comparison | Comparing two groups inside parts that are equal in the important columns, and then averaging the differences with fixed weights.

?check | Two parts have effects of 10 and 5 points. The first holds 80% of the bookings. What is the combined effect? | 7.5 points | 15 points | 9 points | 5 points, because the smaller effect is always the safe choice | 2 | 0.8 × 10 + 0.2 × 5 = 9. The plain average would give the small part too much weight.

---
Now try a second method. A regression (lesson 11) with a separate call effect for each wait group should give nearly the same answer.

```python
import numpy as np, pandas as pd
def bookings(seed=9, n=12000):                 # makes the invented data
    rng = np.random.default_rng(seed)
    clinic = rng.choice(["Centre", "Harbour", "Hill", "Park"], n)
    wait = rng.exponential(np.where(clinic == "Harbour", 22, 11)).astype(int)
    k = np.digitize(wait, [7, 21])             # wait group: 0, 1 or 2
    before = rng.random(n) < 0.2
    called = rng.random(n) < np.array([0.10, 0.25, 0.60])[k] + 0.15 * before
    risk = np.array([0.05, 0.13, 0.28])[k] + 0.08 * before
    missed = rng.random(n) < risk - np.array([0.01, 0.03, 0.10])[k] * called
    group = np.array(["0-6 days", "7-20 days", "21+ days"])[k]
    return pd.DataFrame({"clinic": clinic, "wait": wait, "group": group,
                         "before": before, "called": called, "missed": missed})
df = bookings()
groups = ["0-6 days", "7-20 days", "21+ days"]
cols = [(df["group"] == g).astype(float) for g in groups]            # a level for each group
cols += [(df["group"] == g) & df["called"] for g in groups]          # a call effect for each group
cols += [df["before"]]
X = np.column_stack(cols).astype(float)
b = np.linalg.lstsq(X, df["missed"].astype(float), rcond=None)[0] * 100
for g, value in zip(groups, b[3:6]):
    print(f"{g:9}  a call changes the missed rate by {value:5.1f} points")
print(f"missed before: {b[6]:+.1f} points")
```

Both methods agree to within a few tenths of a point. A minus sign here means fewer missed visits.

A model that predicts **who** will miss a visit answers another question. A call does not help every patient with a high risk. We need the **effect of the call**, not the risk.

?check | A model predicts very well who will miss a visit. Does it tell you whom to call? | Not alone: high risk does not mean that a call helps | Yes, always call the highest risk | No, predictions are never useful | Yes, because a good prediction is the same as knowing the cause | 0 | Someone with no transport has a high risk, and a call may change nothing.

---
Now try to **break** your own result. Change one choice at a time.

```python
import numpy as np, pandas as pd
def bookings(seed=9, n=12000):                 # makes the invented data
    rng = np.random.default_rng(seed)
    clinic = rng.choice(["Centre", "Harbour", "Hill", "Park"], n)
    wait = rng.exponential(np.where(clinic == "Harbour", 22, 11)).astype(int)
    k = np.digitize(wait, [7, 21])             # wait group: 0, 1 or 2
    before = rng.random(n) < 0.2
    called = rng.random(n) < np.array([0.10, 0.25, 0.60])[k] + 0.15 * before
    risk = np.array([0.05, 0.13, 0.28])[k] + 0.08 * before
    missed = rng.random(n) < risk - np.array([0.01, 0.03, 0.10])[k] * called
    group = np.array(["0-6 days", "7-20 days", "21+ days"])[k]
    return pd.DataFrame({"clinic": clinic, "wait": wait, "group": group,
                         "before": before, "called": called, "missed": missed})
def effect(d):
    parts = [(len(p) / len(d), p) for _, p in d.groupby("before")]
    return 100 * sum(w * (p.loc[~p["called"], "missed"].mean() - p.loc[p["called"], "missed"].mean())
                     for w, p in parts)

df = bookings()
long = df[df["group"] == "21+ days"]
print(f"main result:        {effect(long):5.1f}")
for c in ["Centre", "Harbour", "Hill", "Park"]:
    print(f"only {c:14} {effect(long[long['clinic'] == c]):5.1f}")
print(f"wait of 14-20 days: {effect(df[df['wait'].between(14, 20)]):5.1f}")
print(f"wait of 14+ days:   {effect(df[df['wait'] >= 14]):5.1f}")
print(f"wait of 28+ days:   {effect(df[df['wait'] >= 28]):5.1f}")
```

The effect is above 5 points in each clinic. Do not rank the clinics: with a few hundred bookings each, these numbers move a lot by chance.

One check looks bad: 14+ days gives less than 4 points. But that is lower than **both** of its parts, 14 to 20 and 21+ days. A fair average cannot do that. The wide group mixes medium and long waits, and staff called the long ones more often. So this check is not a fair comparison. Report it, and say why.

One doubt remains: staff may have used something that we did not record, such as how worried a patient sounded. Only a randomised test can settle that.

The true effects in our invented data are 1, 3 and 10 points. The analysis found 1.2, 3.2 and 9.8. The simple comparison of all bookings had the wrong sign.

!def Robustness check | Repeating an analysis with another reasonable choice, such as a different limit, group or method, to see whether the conclusion stays the same.

?check | Your result holds in five checks and fails in one. What do you do? | Leave the failed one out of the report | Report all six and explain the one that differs | Repeat the checks until all six agree | Throw away the main result, since a good analysis must pass every check | 1 | The reader needs to know where the result is weak.

---
drill | analyse

=== decide | From an effect to a decision
"A call prevents 9.8 missed visits in 100" is a finding. The director needs euros. For one booking:

gain = effect × value of a visit − price of the call

```anim From points to euros, for each wait group
g = ["0-6 days", "7-20 days", "21+ days"]; e = np.array([1.2, 3.2, 9.8]); s = [42.0, 37.5, 20.5]
F("The effect of a call in each wait group, in missed visits prevented per 100 bookings.", P("points", pd.DataFrame([e], columns=g, index=["effect"])))
F("Each prevented missed visit is worth 40 euros. For 100 calls:", T("points * 40"), P("euros saved", pd.DataFrame([e * 40], columns=g, index=["per 100"]), hl=np.ones((1, 3), bool)))
F("But 100 calls cost 200 euros, whether they help or not.", T("100 * 2"), P("euros saved", pd.DataFrame([e * 40], columns=g, index=["per 100"])), O("−"), P("cost", 200, hl=True))
F("Subtract. Only the bookings made at least 21 days ahead bring in more than they cost.", T("saved - 200"), P("net euros", pd.DataFrame([(e * 40 - 200).round()], columns=g, index=["per 100"]), hl=np.array([[1, 1, 0]], bool), mark=np.array([[0, 0, 1]], bool)))
F("How common is each group? About 1 booking in 5 has a long wait.", T("share of all bookings"), P("share %", pd.DataFrame([s], columns=g, index=["bookings"]), hl=np.array([[0, 0, 1]], bool)))
```

An effect can be **real** and still not be **worth it**, as in the middle group.

?check | A call prevents 3 missed visits in 100. A visit is worth 40 euros and a call costs 2 euros. What is the net result of 100 calls? | A gain of 120 euros | A gain of 40 euros | A loss of 80 euros | A loss of 200 euros, since only the cost of the calls matters | 2 | 3 × 40 = 120 euros saved, minus 200 euros for the calls = −80.

---
Compare all the **options**, and include what you do today. We count 2 euros for a call by our own staff as well.

```python
import numpy as np, pandas as pd
share = np.array([0.420, 0.375, 0.205])          # wait groups: 0-6, 7-20 and 21+ days
effect = np.array([0.0117, 0.0324, 0.0976])    # missed visits prevented for each call
called_now = np.array([0.127, 0.278, 0.630])     # share of each group that staff call today
per_year = 52_000                              # 12,000 bookings in 12 weeks, 52 weeks
options = {"no calls": [0, 0, 0], "as today": called_now, "call everyone": [1, 1, 1], "only 21+ days": [0, 0, 1]}
for name, use in options.items():
    calls = per_year * share * np.array(use)
    saved = (calls * effect).sum()
    print(f"{name:14} {calls.sum():7,.0f} calls  {saved:6,.0f} visits saved  {saved * 40 - calls.sum() * 2:8,.0f} euros")
```

- **Call everyone** prevents the most missed visits, but it loses about 27,000 euros a year.
- **Only 21+ days** saves about half as many visits with a fifth of the calls. It gains about 20,000 euros a year.
- **As today** gains about 5,000 euros. So the new plan is worth about 16,000 euros more than today.

The option that prevents the most is not the option that is worth the most. This is why we agreed the success measure first.

?check | Option A saves 1,900 visits and loses 27,000 euros. Option B saves 1,000 visits and gains 20,000 euros. The goal was "pays for itself". Which one fits? | A, because it saves more visits | Neither, since they disagree | Both together, because the two options would save 2,900 visits in total | B, because it meets the goal that was agreed | 3 | The measure was agreed at the start.

---
The estimates are uncertain. Put the intervals next to the break-even line:

```figure Only one group is clearly above the break-even line
e = np.array([1.17, 3.24, 9.76]); s = np.array([1.00, 1.12, 1.84]); fig, ax = plt.subplots(figsize=(6.4, 2.7)); c = ["#B42318", "#8A92A6", "#1F8A4F"]
ax.axvline(5, color="#16171B", lw=1.2, ls="--"); ax.axvline(0, color="#B9BDC7", lw=1); ax.text(5.15, 2.55, "break-even: 5 points", fontsize=9, va="center")
for i, (a, b, col, t) in enumerate(zip(e, s, c, ["do not call", "test it", "call"])):
    y = 2 - i; ax.plot([a - 1.96 * b, a + 1.96 * b], [y, y], color=col, lw=4, solid_capstyle="round"); ax.scatter(a, y, s=60, color=col, zorder=3, edgecolor="white"); ax.text(14.2, y, t, fontsize=10, color=col, weight="bold", va="center")
ax.set_yticks([2, 1, 0], ["0-6 days", "7-20 days", "21+ days"]); ax.set_ylim(-.5, 2.85); ax.set_xlim(-1.5, 17.5); ax.set_xlabel("missed visits prevented per 100 calls, with 95% interval"); ax.spines[["top", "right"]].set_visible(False)
```

- **0 to 6 days:** the whole interval is below 5. Do not call.
- **21 days or more:** the whole interval is above 5. Call.
- **7 to 20 days:** the interval includes 5. The best guess is a loss, but more data could change that. Test it.

Ask: **does the decision stay the same everywhere inside the interval?**

The assumptions are uncertain too. Maybe 6 of 10 missed hours stay empty, not 8. Simulate everything together, as in lesson 21:

```python
import numpy as np
rng = np.random.default_rng(1)
n = 100_000
effect = rng.normal(0.0976, 0.0184, n)            # estimate and its standard error
empty = rng.uniform(0.6, 0.9, n)                # share of missed hours that stay empty
price = rng.uniform(1.8, 2.5, n)                # price of a call
bookings = 52_000 * 0.205                      # bookings with a wait of 21+ days in a year
net = bookings * (effect * 50 * empty - price)
low, mid, high = np.percentile(net, [5, 50, 95])
print(f"middle {mid:,.0f} euros, 90% range {low:,.0f} to {high:,.0f}")
print(f"chance of a loss: {(net < 0).mean():.1%}")
```

Report the range, not only the middle. The ranges for `empty` and `price` are our own judgement, and more careful than our first assumptions. So the middle is below 20,000.

?check | An interval runs from 1 to 6 points and the break-even value is 5. What does this mean for the decision? | The data does not settle it yet | The action surely pays | The action surely loses money | The break-even value must be changed to 6, so that the interval is below it | 0 | Inside the interval there are values where the action pays and values where it does not.

---
Which assumption matters most? This table shows the break-even effect for different prices and shares of empty hours:

```python
import pandas as pd
rows = {}
for price in [1.5, 2.0, 2.5, 3.0]:
    rows[f"{price:.2f} euros"] = [round(price / (50 * empty) * 100, 1) for empty in [0.5, 0.65, 0.8, 0.95]]
table = pd.DataFrame(rows, index=["50% empty", "65% empty", "80% empty", "95% empty"]).T
print(table)
print("cells above the estimate of 9.8:", int((table > 9.8).sum().sum()), "of", table.size)
```

Calls for long waits fail to pay in only two cells: when half of the hours stay empty **and** a call costs 2.50 euros or more. So before signing, ask the company to fix the price.

Now write the recommendation:

1. **Do:** pay for calls for bookings made 21 or more days ahead.
2. **Do not:** buy the full service for everyone.
3. **Test:** for 7 to 20 days, call a random half for 12 weeks.
4. **Look at the cause:** find out why Harbour has so many long waits.

This decision is easy to reverse: calls can stop next week. A choice that is hard to undo, such as closing a clinic, needs stronger evidence.

!def Sensitivity analysis | Changing the inputs of a calculation, one or two at a time, to see which of them can change the decision.

?check | Your decision changes only if the price of a call rises above 3.90 euros. What should you do with this fact? | Nothing, because the price is 2 euros today | Use 3.90 in every calculation | Tell the director, and try to fix the price in the contract | Repeat the whole analysis for every price from zero to one hundred euros | 2 | It shows which risk to manage.

---
drill | decide

=== deliver | Deliver it, and make sure it stays true
This is our page, written as in lesson 12. The chart with the break-even line goes below the first paragraph.

> **Call patients who booked three weeks ahead. Do not buy calls for everyone.**
>
> A phone call prevents about 10 missed visits in 100 when the booking was made 21 or more days ahead (95% interval: 6 to 13). A call must prevent 5 in 100 to pay for itself. For shorter waits we found no effect that pays.
>
> Calling only the long waits costs about 21,000 euros a year. After this cost, the expected gain is about 16,000 euros a year compared with no calls (90% range: 2,000 to 31,000). Calling everyone would lose about 27,000 euros.
>
> Harbour is not worse than the other clinics. Its waits are longer.
>
> **Limits.** This was not an experiment. Staff chose whom to call, and we could allow only for the wait and for earlier missed visits. We did not study whether fewer missed visits also keep patients with us.
>
> **Decision needed by 15 October:** start calls for waits of 21 or more days, and allow a 12-week test for 7 to 20 days.

The gain is the middle of the simulation, not the first estimate. The reception manager was right about long waits only. The finance manager's comparison was not fair. The head of operations found the clinic with the longest waits, not the worst clinic.

?check | Why does the report say "this was not an experiment"? | To protect the analyst from blame | So that the director knows how strong the evidence is | Because the law requires this sentence | Because results without an experiment are always wrong | 1 | The limit is part of the result.

---
Your notebook must give the same answer in three months, on another computer, without you.

- **Settings at the top.** Prices, limits and file names stand in one place.
- **From top to bottom.** Choose "restart and run all" before you share.
- **Raw data is never changed.**
- **A fixed seed** for everything random, and a note of the package versions.
- **Checks and sentences in the code**, so that nothing is typed by hand.

```python
SETTINGS = {"price": 2.0, "visit": 50, "empty": 0.8, "long_wait": 21}

def verdict(low, high, s):
    needed = s["price"] / (s["visit"] * s["empty"]) * 100
    if low > needed: return "call"
    return "do not call" if high < needed else "test"

results = {"0-6 days": (1.17, 1.00), "7-20 days": (3.24, 1.12), "21+ days": (9.76, 1.84)}
for group, (e, se) in results.items():
    low, high = e - 1.96 * se, e + 1.96 * se
    print(f"{group}: {e:.1f} points ({low:.1f} to {high:.1f}) -> {verdict(low, high, SETTINGS)}")

assert verdict(6, 13, SETTINGS) == "call" and verdict(1, 6, SETTINGS) == "test"
```

If a visit becomes more expensive, change one number and run it again.

!def Reproducible analysis | An analysis that another person can run again from the raw data and get the same result, without asking the author.

?check | A notebook works on your computer, but a colleague gets an error in the third cell. What is the most likely reason? | Your colleague's screen is too small | Python gives random results | The raw data was too clean, so the later cells of the notebook had nothing to correct | You ran the cells in another order, or used a variable that no longer exists | 3 | A notebook keeps old variables in memory.

---
Before you send the report, ask a colleague to **review** it. Give them the question and the code:

| Part | The reviewer asks |
|---|---|
| question | Does the report answer the question that was agreed? |
| data | Are the row counts explained? Does a total match an outside source? |
| comparison | How were the groups chosen? Are they alike? |
| result | Is there an interval? Does a second method agree? |
| money | Which assumption matters most? |
| words | Do the words claim more than the evidence shows? |

Fairness matters here. A phone call does not help a deaf patient. Offer another way, and let every patient say no to calls (lesson 18).

Also ask the reviewer to recalculate **the one number that the decision depends on**, in their own way.

?check | You have one hour of a colleague's time for review. What is the best use? | Checking the comparison and the number that the decision depends on | Correcting the colours of the charts | Reading every line of the import code | Listening to you present all of the slides, to see if the talk is too long | 0 | An error there would change the decision.

---
**Did it work?** Plan the measurement before the calls start:

- **Main measure:** the missed rate for waits of 21+ days, each week.
- **Guardrails:** complaints about calls, and the share of patients who say no to calls.
- **Signal:** limits from lesson 12, base ± 3 standard errors, so that nobody reacts to noise.
- **Date and owner:** the head of operations decides after 12 weeks.

Without calls, about 30% of the bookings in this group are missed. With calls we expect about 20%. There are about 205 such bookings a week.

```python
import math
expected, n = 0.20, 205                    # with calls; bookings with 21+ days in a week
se = math.sqrt(expected * (1 - expected) / n)
low, high = expected - 3 * se, expected + 3 * se
print(f"normal week: {low:.1%} to {high:.1%}")
for week, rate in enumerate([0.21, 0.17, 0.20, 0.16, 0.22, 0.19, 0.29, 0.30], 1):
    print(f"week {week}: {rate:.0%}", "" if low <= rate <= high else "<- look into this")
```

```figure Six normal weeks, then a signal
y = np.array([21, 17, 20, 16, 22, 19, 29, 30]); x = np.arange(1, 9); p = 0.20; se = np.sqrt(p * (1 - p) / 205) * 100; lo, hi = p * 100 - 3 * se, p * 100 + 3 * se; fig, ax = plt.subplots(figsize=(6.4, 2.9))
ax.axhspan(lo, hi, color="#EAF0FF"); ax.axhline(p * 100, color="#2F5BD3", lw=1); ax.plot(x, y, color="#16171B", lw=1.4); ax.scatter(x[:6], y[:6], color="#16171B", s=26, zorder=3); ax.scatter(x[6:], y[6:], color="#B42318", s=46, zorder=3)
ax.text(8.35, p * 100 + .5, "expected\nwith calls", fontsize=8.5, color="#2F5BD3", va="bottom"); ax.text(1, hi - 1.7, "normal range", fontsize=8.5, color="#2F5BD3"); ax.text(6.75, 30.2, "look here", ha="right", fontsize=9, color="#B42318")
ax.set_xlim(.6, 9.9); ax.set_xticks(x); ax.set_ylim(8, 33); ax.set_xlabel("week after the start"); ax.set_ylabel("missed, waits of 21+ days (%)"); ax.set_title("Weeks 7 and 8 are more than noise", fontsize=10.5, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

The weekly rates are invented. In weeks 7 and 8 look for simple causes first, such as a holiday or calls that were not made.

To measure the effect fairly, **leave a random 1 in 10 of these bookings without a call** for the first 12 weeks, and compare. A small group gives a wide interval. It also has a cost, so agree on an end date.

!def Holdout group | A small, randomly chosen group that does not get the new action for a limited time.

?check | After the calls start, the missed rate falls from 27% to 20%. A holdout group is at 26%. What is the best estimate of the effect? | 7 points | 20 points | 6 points | 1 point, because the holdout group has also changed by one point | 2 | Compare with the holdout in the same weeks: 26 − 20 = 6. The other point would have happened anyway.

---
drill | deliver

=== mistakes | Mistakes to watch for
- **Answering the request instead of the decision.** Ask what will be done with the answer.
- **Offering only "yes" and "no".** The best option may be "for some".
- **Choosing the success measure after seeing the results.** Write it in the plan.
- **Joining before you know the grain.** Repeated keys add rows without an error.
- **Using something that happened after the outcome.** Check the time of each column.
- **Not matching your totals with an outside source.** Reconcile, then analyse.
- **Comparing people who were chosen with people who were not.** Ask how they were chosen.
- **Stopping at "it works".** Ask whether it works enough to pay.
- **Giving one number for the gain.** Give a range and name the assumptions.
- **Stopping after the presentation.** Plan the measurement.

=== summary | Summary
| Step | Remember |
|---|---|
| question | action, group, outcome, comparison |
| stakeholders | who decides, who works with it, who is affected |
| break-even effect | cost of the action ÷ value of one success |
| grain | know what one row is before you join |
| join check | unique keys, right number of rows, `validate=` |
| time check | known before the outcome |
| reconciliation | your total equals an outside total |
| fair comparison | same wait, same history, then a weighted average |
| robustness | other method, other limits, other groups |
| options | compare with "as today", in euros |
| uncertainty | does the decision stay the same inside the interval? |
| sensitivity | which assumption could change the decision? |
| reproducible | settings on top, run all, checks, seed |
| after the decision | main measure, guardrails, limits, holdout, owner |

**Interview questions.** *Tell me about an analysis that changed a decision.* Say what the decision was, what people believed before, what you compared and why it was fair, what it was worth, what you recommended, and what happened afterwards. *You get a vague request. What do you do first?* I ask what will be done differently after the answer, and what size of effect would matter. *Your result is significant. Is it useful?* Only if it is larger than the break-even effect.

=== exam | Capstone exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: which stores get home delivery first?
A pharmacy chain (invented) wants to offer home delivery, but it can start in only a few stores. It has a list of stores and a short survey: "Would you use home delivery?"

`stores` is a DataFrame with the columns `store`, `customers` and `status`. `survey` has one row for each person asked, with the columns `store` and `answer`. Codes and texts may have extra spaces and mixed upper and lower case, and values may be missing in `answer`. Do not change the input tables.

`s` is a dictionary of settings: `"take_up"` (the share of people who say yes and then really use the service), `"orders"` (orders a month for each user), `"margin"` (euros earned on each order after delivery costs), `"fixed"` (fixed costs for one store in a month) and `"min_asked"` (the smallest number of answers you accept).

1. `clean_stores(stores)`: remove spaces around the codes and make them upper case. If a code appears more than once, keep only its **last** row. After that, keep only stores whose status is `open` (ignore spaces and case). Return a DataFrame with the columns `store` and `customers`, sorted by `store`, with a new index from 0.
2. `add_survey(stores, survey)`: the result of `clean_stores` plus two whole-number columns: `asked` (answers that are `yes` or `no`) and `yes`. Clean the codes and answers in the same way. Ignore every other answer, and people from stores that are not in the clean list. A store with no answers stays in the table with 0 and 0.
3. `share_range(yes, asked)`: a tuple `(low, mid, high)`: the share p = yes ÷ asked and its rough 95% interval p ± 1.96 × √(p(1 − p) / asked). Limit low and high to the range 0 to 1. Round all three to 3. If `asked` is 0, return `None`.
4. `profit(customers, share, s)`: the expected profit in euros a month: customers × share × take_up × orders × margin − fixed. Round to 2.
5. `rank_stores(stores, survey, s)`: a list of tuples `(store, low, mid)` for the stores with at least `min_asked` answers. `low` and `mid` are the profits for the rounded low and mid shares from `share_range`. Sort by `low`, largest first; ties by store code.
6. `recommend(stores, survey, s, places)`: a text with four parts. **Start**: stores with `low` above 0, in the order of `rank_stores`, but at most `places` of them. **Test**: all other ranked stores with `mid` above 0, in the same order. **Not now**: ranked stores with `mid` of 0 or less, in the same order. **Ask more**: clean stores with fewer than `min_asked` answers, by code. Join the codes with `", "` and write `none` for an empty part. For example: `"Start: B2, A1. Test: C3. Not now: none. Ask more: D4."`

project | homedelivery
