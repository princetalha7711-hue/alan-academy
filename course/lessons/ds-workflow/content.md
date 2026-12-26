=== why | What data science is for
A subscription fitness app has a problem. The head of product writes to the data team: "Cancellations are up. Can you look into it?" Two analysts answer the same message.

The first one sends back forty charts: cancellations by country, by phone model, by hour of the day, by age, by plan. Every chart is correct. Nobody knows what to do with them.

The second one asks three questions first. Up compared with when? Which cancellations: in the first month or later? What would you change if we found the cause: the price, the onboarding, or the app itself? Then she sends one page. *New subscribers who skip the welcome workout cancel in their first month at three times the rate of those who do it. Making the welcome workout the first screen would likely cut first-month cancellations by about a quarter. Here is how to test it.*

Both analysts can code. The difference is the **workflow**: the second one started from a decision, measured the right thing, compared fairly and ended with a recommendation.

!def Data science | Using data to answer questions and support decisions: asking a clear question, getting and checking the data, analysing it with statistics, code and charts, and explaining what the result means for what someone should do.

```python
first = {"started from": "the data", "output": "40 charts", "answers": "nothing in particular"}
second = {"started from": "a decision", "output": "1 page", "answers": "what to change and how to test it"}
for k in first:
    print(f"{k:13} | {first[k]:20} | {second[k]}")
```

?check | What made the second analyst's work more useful? | She made more charts and covered more countries than the first one | She started from the decision behind the request | She used a more advanced model | She ignored what the product team asked | 1 | She found out what decision the product team faced and shaped the analysis around it. The charts and the code came after.

---
Every good analysis goes round the same five steps. You will meet them in every lesson of this course, and in every data job:

| Step | The question you ask | What can go wrong |
|---|---|---|
| 1. Question | What decision will this help, and what exactly do we measure? | answering a question nobody asked |
| 2. Data | Where does the data come from, and what does one row mean? | counting the same thing twice |
| 3. Analysis | Compared with what? For whom? | unfair comparisons, chance results |
| 4. Interpretation | Is the difference big enough to matter, and how sure are we? | confusing a pattern with a cause |
| 5. Recommendation | What should someone do, and how will we know it worked? | findings with no action |

!def Analysis workflow | The repeating loop of question, data, analysis, interpretation and recommendation. Each step can send you back to an earlier one: a strange number in the data often changes the question.

The loop is not a straight line. When the second analyst saw that most cancellations happened in the first month, she went back and narrowed her question. That is normal, and it is the sign of a careful analyst.

?check | You notice half the cancellations come from one country that launched last week. What is the right move? | Delete that country so the chart looks normal | Go back and refine the question and the data | Report the overall number as it is and move on | Start building a model to predict cancellations | 1 | A surprise in the data usually means the question or the data needs another look. The loop goes back as often as it needs to.

---
Data work comes in four kinds of question, from looking back to deciding:

| Kind | Asks | Example in a clinic |
|---|---|---|
| descriptive | what happened? | how many patients missed appointments last month? |
| diagnostic | why did it happen? | are no-shows higher for appointments booked far ahead? |
| predictive | what will happen? | which patients are likely to miss tomorrow? |
| prescriptive | what should we do? | should we send reminders, and to whom? |

Most of a data scientist's day is descriptive and diagnostic work. Prediction gets the headlines, but a model built on a question that was never made clear predicts the wrong thing very accurately.

```python
questions = {
    "How many orders were late in March?": "descriptive",
    "Why were more orders late in March?": "diagnostic",
    "Which orders will be late next week?": "predictive",
    "Should we add a second courier for the north?": "prescriptive",
}
for q, kind in questions.items():
    print(f"{kind:12} {q}")
```

?check | "Which customers will cancel next month?" is which kind of question? | Descriptive | Predictive | Diagnostic | Prescriptive | 1 | It asks about the future, so it is predictive. Asking what to do about those customers would be prescriptive.

=== question | Turning a request into a question
Requests arrive vague: "look into cancellations", "how are we doing in Lahore?", "is the new feature working?". Your first job is to turn the request into a question that data can answer. A good analysis question has four parts:

| Part | Ask | Cancellations example |
|---|---|---|
| decision | what will someone do differently depending on the answer? | change the onboarding, the price, or nothing |
| population | who or what are we looking at? | people who subscribed in January to June 2026 |
| outcome | what exactly is measured? | cancelled within 30 days of subscribing |
| comparison | compared with what? | the same months of 2025, and across signup channels |

!def Analysis question | A question written precisely enough that two analysts working separately would compute the same number: it names the population, the outcome, the time window and the comparison, and it is tied to a decision.

The test is simple: give the question to a colleague and ask them what number they would compute. If they hesitate, the question is not finished.

```python
vague = "Are cancellations up?"
precise = ("Of people who subscribed in Jan-Jun 2026, what share cancelled within 30 days, "
           "compared with Jan-Jun 2025, split by signup channel?")
for name, q in [("vague", vague), ("precise", precise)]:
    parts = [p for p in ["subscribed", "share", "30 days", "compared", "split"] if p in q]
    print(f"{name:8} has {len(parts)} of 5 parts: {parts}")
```

?check | Which of these is a finished analysis question? | How are our subscribers doing lately, across all of our markets, plans and countries? | What share of May 2026 subscribers cancelled within 30 days, compared with May 2025? | Is the app good enough for most users? | Why do people cancel things? | 1 | It names the population (May 2026 subscribers), the outcome (cancelled within 30 days) and the comparison (May 2025).

---
Asking about the **decision** is the most useful question you will ever ask. It tells you how precise you need to be and what to leave out.

If the product team can only change the onboarding screens this quarter, then analysing cancellations by phone model is interesting but useless: nobody can act on it. If a hospital can only afford reminder calls for 200 patients a day, the useful question is not "who misses appointments?" but "which 200 patients are most likely to miss, and would a call change that?"

```anim From a vague request to an analysis question
F("A request arrives. It names a topic, not a question.", T("Cancellations are up. Can you look into it?"), P("request", ["cancellations", "?", "?", "?"], ghost=[False, True, True, True]))
F("Decision first: what could the team change? The answer limits everything that follows.", T("ask: what would you change?"), P("question", ["onboarding", "?", "?", "?"], hl=[True, False, False, False], ghost=[False, True, True, True]))
F("Population: who exactly? People who subscribed in the first half of 2026.", T("ask: which customers?"), P("question", ["onboarding", "Jan-Jun 2026 subscribers", "?", "?"], hl=[False, True, False, False], ghost=[False, False, True, True]))
F("Outcome: what counts as a cancellation? Cancelled within 30 days of subscribing.", T("ask: what is measured?"), P("question", ["onboarding", "Jan-Jun 2026 subscribers", "cancel within 30 days", "?"], hl=[False, False, True, False], ghost=[False, False, False, True]))
F("Comparison: compared with the same months last year, and split by signup channel. Now two analysts would compute the same number.", T("ask: compared with what?"), P("question", ["onboarding", "Jan-Jun 2026 subscribers", "cancel within 30 days", "vs 2025, by channel"], mark=[True, True, True, True]))
```

?check | Why ask what decision an analysis supports before starting it? | So the report can be made longer | It tells you what is worth measuring | Managers expect to be asked something | Data cannot be loaded until you know | 1 | The decision tells you which comparisons matter, how precise you need to be and what you can skip.

---
Two more habits save days of wasted work.

**Write down your guess before you look.** A hypothesis such as "first-month cancellations rose because of the new paywall" gives the analysis a direction and protects you from fishing: trying comparison after comparison until something looks surprising. You can still be wrong. Being wrong about a written guess is useful; it tells you to look elsewhere.

**Agree on what "done" looks like.** A one-line answer, a chart for a meeting on Thursday, or a model that runs every night are very different amounts of work. Ask before you start.

```python
plan = {
    "decision": "redesign onboarding or not",
    "question": "30-day cancellation share, Jan-Jun 2026 vs 2025, by channel",
    "hypothesis": "rise is concentrated in people who skip the welcome workout",
    "deliverable": "one page and one chart for Thursday's product review",
}
for k, v in plan.items():
    print(f"{k:12}: {v}")
```

?check | Why write down a hypothesis before analysing? | So you can quietly change the data afterwards until it matches what you expected | It keeps the analysis focused instead of fishing | Hypotheses are needed before pandas runs | It proves the result in advance | 1 | A written guess gives the analysis a direction and makes it obvious when you start trying comparison after comparison hoping for something surprising.

---
drill | question

=== metrics | Choosing and defining metrics
A metric is a number you track to know how something is going. Choosing it well is half the analysis; defining it precisely is the other half.

!def Metric | A number computed the same way every time, that tells you how something is doing: for example, the share of new subscribers who cancel within 30 days. It needs a precise definition of what is counted and what it is divided by.

Most useful metrics are **rates**, not counts. A count goes up just because the business grows. If you had 400 cancellations in March and 600 in April, things may have improved, if April had twice as many subscribers.

```python
months = {"March": {"subscribers": 4000, "cancelled": 400},
          "April": {"subscribers": 8000, "cancelled": 600}}
for m, d in months.items():
    rate = d["cancelled"] / d["subscribers"]
    print(f"{m}: {d['cancelled']} cancellations, rate {rate:.1%}")
```

Cancellations rose by half, yet the cancellation **rate** fell from 10% to 7.5%. Reporting the count alone would have sent the team chasing a problem that was getting smaller.

?check | Clinic A had 120 no-shows from 1,000 appointments; clinic B had 90 from 500. Which has the bigger no-show problem? | Clinic A, because it has more no-shows | Clinic B, because its rate is 18% vs 12% | They are the same once you round | You cannot compare clinics of different sizes | 1 | A's rate is 120 / 1000 = 12%; B's is 90 / 500 = 18%. Compare rates, not counts, when the groups differ in size.

---
Every rate has a **numerator** (what you count) and a **denominator** (what you divide by). Most metric arguments in companies are really arguments about the denominator.

"Cancellation rate" could mean any of these, and they give different numbers:

```python
import pandas as pd
subs = pd.DataFrame({
    "user": ["u1", "u2", "u3", "u4", "u5", "u6", "u7", "u8"],
    "month": ["Jan", "Jan", "Jan", "Jan", "Feb", "Feb", "Feb", "Feb"],
    "days_active": [12, 45, 200, 8, 30, 3, 90, 61],
    "cancelled": [True, True, False, True, True, True, False, False],
})
print("all-time share cancelled:", subs["cancelled"].mean())
within_30 = subs["cancelled"] & (subs["days_active"] <= 30)
print("cancelled within 30 days:", within_30.mean())
print("of users still active at 30 days, share cancelled later:",
      round((subs["cancelled"] & (subs["days_active"] > 30)).sum() / (subs["days_active"] > 30).sum(), 2))
```

All three are called "the cancellation rate": 0.625, 0.5 and 0.25. The third even answers a different question. Always write the definition next to the number: *share of new subscribers who cancel within 30 days of subscribing.*

```anim A rate is a numerator over a denominator
import pandas as pd
d = pd.DataFrame({"user": ["u1", "u2", "u3", "u4", "u5", "u6"], "days": [12, 45, 200, 8, 30, 3], "cancelled": [True, False, False, True, True, True]})
F("Six new subscribers. The metric: share who cancel within 30 days.", T("rate = cancelled within 30 days / all new subscribers"), P("subs", d))
F("Numerator: users who cancelled AND did so within 30 days. u1, u4, u5 and u6.", T("(d['cancelled'] & (d['days'] <= 30)).sum()"), P("subs", d, hl=[(0, 2), (3, 2), (4, 2), (5, 2)]), O("→"), P("numerator", 4, hl=True))
F("Denominator: every new subscriber, cancelled or not. Six people.", T("len(d)"), P("subs", d, mark=[(r, 0) for r in range(6)]), O("→"), P("denominator", 6, mark=True))
F("The rate is 4 / 6 = 0.67. Change either part of the definition and the number changes, so write the definition next to it.", T("4 / 6"), P("numerator", 4, hl=True), O("÷"), P("denominator", 6, mark=True), O("="), P("rate", round(4 / 6, 2), mark=True))
```

?check | Two teams report different "conversion rates" from the same data. What is the most likely reason? | One of them made a coding mistake | They divided by different denominators | Conversion rates cannot be measured exactly | One of the teams used a sample | 1 | Most metric disagreements come from the definition: visitors or sessions, all users or new users, this month or all time. Agree the denominator first.

---
A single metric can be pushed up in ways that hurt the business. A delivery company that only measures "share of orders delivered on time" can hit the target by promising later delivery dates. So good teams track three kinds of metric together:

| Kind | Role | Delivery example |
|---|---|---|
| primary (north star) | the main thing you want to move | share of orders delivered by the promised date |
| guardrail | must not get worse while you move the primary | average promised delivery time |
| diagnostic | helps explain why the primary moved | share of orders leaving the warehouse late |

!def Guardrail metric | A metric that must not get worse while you try to improve the main one. It catches "wins" that come from gaming the target or from hurting something else.

```python
before = {"on_time": 0.91, "promised_days": 2.1}
after = {"on_time": 0.97, "promised_days": 3.4}
gain = after["on_time"] - before["on_time"]
worse = after["promised_days"] > before["promised_days"] * 1.1
print(f"on-time share up {gain:.0%}")
print("guardrail broken: promises got much slower" if worse else "guardrail fine")
```

?check | A hospital cuts its average waiting time by sending more patients home without seeing a doctor. Which metric should have caught this? | A diagnostic metric such as the number of doctors on each shift | A guardrail such as share of patients seen | The primary metric | None: waiting time fell, so it worked | 1 | A guardrail such as the share of patients seen by a doctor, or return visits within 7 days, would show that the "improvement" came from harming something else.

---
Sometimes you cannot measure what you care about directly, so you measure a **proxy**: something easier to observe that moves with it. "Customer satisfaction" becomes "share who rate the app 4 or 5 stars". "Patient health" becomes "HbA1c below 7%" for people with diabetes.

Proxies are fine as long as you remember what they stand for. Goodhart's law warns that when a measure becomes a target, people find ways to move the measure without moving the thing it stood for: support teams close tickets fast without solving them, schools teach to the test.

```python
tickets = [{"closed_minutes": 4, "reopened": True}, {"closed_minutes": 6, "reopened": True},
           {"closed_minutes": 30, "reopened": False}, {"closed_minutes": 5, "reopened": True}]
fast = sum(t["closed_minutes"] < 10 for t in tickets) / len(tickets)
reopened = sum(t["reopened"] for t in tickets) / len(tickets)
print(f"closed in under 10 minutes: {fast:.0%}")
print(f"reopened later: {reopened:.0%}  <- the proxy hid the real problem")
```

?check | Support staff are rewarded for closing tickets quickly and reopen rates soar. Which idea describes this? | Simpson's paradox | Goodhart's law | Survivorship bias | Regression to the mean | 1 | Goodhart's law: once "time to close" became a target, people moved it without solving the customers' problems.

---
drill | metrics

=== grain | What one row means
Before any analysis, answer one question about every table: **what does one row stand for?** One row per customer, per order, per order line, per day, per hospital visit? This is called the table's **grain**, and getting it wrong is the most common cause of wrong numbers in real companies.

!def Grain | What one row of a table represents, for example one order, one customer per month, or one hospital visit. Every count, sum and average depends on it, and joining tables of different grains can silently duplicate rows.

```python
import pandas as pd
orders = pd.DataFrame({
    "order": [101, 101, 101, 102, 103, 103],
    "customer": ["Ayesha", "Ayesha", "Ayesha", "Bilal", "Ayesha", "Ayesha"],
    "item": ["shoes", "socks", "bag", "jacket", "socks", "hat"],
    "price": [60, 5, 40, 90, 5, 15],
})
print(orders)
print("rows:", len(orders), "| orders:", orders["order"].nunique(), "| customers:", orders["customer"].nunique())
```

This table has six rows but only three orders and two customers. Its grain is **one order line**. "Number of orders" is not `len(orders)`; it is `orders["order"].nunique()`.

?check | A table has one row per item in each order. What does `len(table)` count? | The number of orders | The number of order lines | The number of customers | The number of distinct products | 1 | With one row per item in an order, each row is an order line, so the row count is the number of lines, not orders.

---
To answer a question at a different grain, **aggregate first**. Average order value is a question about orders, so build a table with one row per order, then average:

```python
import pandas as pd
orders = pd.DataFrame({
    "order": [101, 101, 101, 102, 103, 103],
    "customer": ["Ayesha", "Ayesha", "Ayesha", "Bilal", "Ayesha", "Ayesha"],
    "price": [60, 5, 40, 90, 5, 15],
})
wrong = orders["price"].mean()
per_order = orders.groupby("order")["price"].sum()
print(per_order)
print("average line price:", round(wrong, 2), " <- not the average order value")
print("average order value:", round(per_order.mean(), 2))
```

The average of the lines is 35.83, but customers spend 71.67 per order on average. Both numbers are correct; only one answers the question.

```anim Change the grain before you average
import pandas as pd
o = pd.DataFrame({"order": [101, 101, 101, 102, 103, 103], "price": [60, 5, 40, 90, 5, 15]})
po = o.groupby("order")["price"].sum().to_frame()
F("Six order lines from three orders. The question: what is the average order value?", T("orders"), P("lines", o))
F("Averaging the lines gives 35.83: the average price of one item, not one order.", T("orders['price'].mean()"), P("lines", o, hl=[(r, 1) for r in range(6)]), O("→"), P("mean", round(o.price.mean(), 2), hl=True))
F("First change the grain: sum the lines of each order. 101: 60 + 5 + 40 = 105.", T("orders.groupby('order')['price'].sum()"), P("lines", o, hl=[(0, 1), (1, 1), (2, 1)]), O("→"), P("per order", po, mark=[(0, 0)]))
F("Now average the orders: (105 + 90 + 20) / 3 = 71.67. One row per order, so this is the average order value.", T("per_order.mean()"), P("per order", po, mark=np.ones((3, 1), bool)), O("→"), P("mean", round(po.price.mean(), 2), mark=True))
```

?check | You want the average number of visits per patient from a table with one row per visit. What do you do first? | Take the mean of the visit column | Count visits per patient, then average those counts | Remove every duplicate patient from the table, then take the mean of visits | Sort the table by visit date | 1 | Change the grain to one row per patient (count visits for each), then average across patients.

---
Joins are where grain mistakes do the most damage. Join a customer table (one row per customer) to an orders table (one row per order) and every customer row is repeated once for each of their orders. Sum a customer column after that, and you count it many times.

```python
import pandas as pd
customers = pd.DataFrame({"customer": ["Ayesha", "Bilal"], "credit_limit": [500, 300]})
orders = pd.DataFrame({"order": [101, 102, 103], "customer": ["Ayesha", "Bilal", "Ayesha"], "total": [105, 90, 20]})
joined = customers.merge(orders, on="customer")
print(joined)
print("credit limit summed after the join:", joined["credit_limit"].sum(), "<- Ayesha counted twice")
print("correct total credit limit:", customers["credit_limit"].sum())
```

The fix is to check the row count before and after every join, and to aggregate to the grain you need before joining, not after. pandas can also check for you: `merge(..., validate="one_to_many")` raises an error if the left table has duplicate keys.

```anim How a join duplicates rows
import pandas as pd
c = pd.DataFrame({"customer": ["Ayesha", "Bilal"], "limit": [500, 300]})
o = pd.DataFrame({"order": [101, 102, 103], "customer": ["Ayesha", "Bilal", "Ayesha"]})
j = c.merge(o, on="customer")
F("Two customers, one row each, and three orders. Ayesha has two orders.", T("customers, orders"), P("customers", c), P("orders", o, hl=[(0, 1), (2, 1)]))
F("After the join, the grain is one row per order. Ayesha's row appears twice, with her limit copied.", T("customers.merge(orders, on='customer')"), P("joined", j, hl=[(0, 1), (1, 1)]))
F("Summing limit now gives 1,300, but the real total is 800. The join did not fail; the grain changed.", T("joined['limit'].sum()"), P("joined", j, hl=[(0, 1), (1, 1), (2, 1)]), O("→"), P("sum", int(j["limit"].sum()), hl=True), O("vs"), P("true", 800, mark=True))
```

?check | After joining customers to orders, total revenue looks right but total credit limit doubled. Why? | The join dropped some customers | Customer rows repeat once per order | Credit limits were stored as text | The orders table had missing values | 1 | The joined table has one row per order, so each customer's limit is copied onto every one of their orders. Sum it at the customer grain instead.

---
A quick grain check you should run on every new table: is the column you think is the key really unique?

```python
import pandas as pd
visits = pd.DataFrame({"patient": ["P1", "P2", "P1", "P3", "P2"], "date": ["03-01", "03-01", "03-09", "03-10", "03-15"]})
print("patient unique?", visits["patient"].is_unique)
print("patient + date unique?", not visits.duplicated(["patient", "date"]).any())
print("so the grain is one row per patient per date")
```

?check | `df["patient"].is_unique` is False but `df.duplicated(["patient", "date"]).any()` is False. What is the grain? | One row per patient, with dates kept as extra columns | One row per patient per date | One row per date | The table has no grain | 1 | Patient alone repeats, but patient and date together never do, so each row is one patient on one date.

---
drill | grain

=== compare | Fair comparisons
A number on its own means almost nothing. "Our no-show rate is 14%" only becomes information when you know whether that is better or worse than before, than other clinics, or than what was expected. Every finding is a **comparison**, so the comparison must be fair.

!def Baseline | The value you compare against: last year, another group, the target, or what would have happened anyway. Without a baseline you cannot say whether a number is good, bad or normal.

```python
no_show = 0.14
baselines = {"last year": 0.11, "national average": 0.16, "target": 0.10}
for name, b in baselines.items():
    diff = no_show - b
    print(f"vs {name:17}: {diff:+.0%}  ({'worse' if diff > 0 else 'better'})")
```

The same 14% is worse than last year, better than the national average and well over target. Which baseline matters depends on the decision.

?check | "Sales were 2.3 million this month." What is missing before anyone can act on this? | A chart of the number, with the month written on the axis | A baseline to compare it with | More decimal places | The name of the analyst | 1 | Without last month, last year or the target, nobody can tell whether 2.3 million is good news or bad.

---
Say **how much** something changed in the right units. An **absolute** change is the difference; a **relative** change is the difference divided by where you started. Both are true; hiding one of them misleads.

```python
before, after = 0.02, 0.03
absolute = after - before
relative = (after - before) / before
print(f"absolute: +{absolute * 100:.0f} percentage point")
print(f"relative: +{relative:.0%}")
```

A side effect that goes from 2 in 100 patients to 3 in 100 is "a 50% increase" and also "one more patient in a hundred". A headline that only says "50% higher risk" frightens people; the absolute change helps them decide.

!def Percentage point | The unit for the difference between two percentages. A rate going from 10% to 12% rose by 2 percentage points, which is a 20% relative increase.

?check | Conversion went from 4% to 5%. Which statement is correct? | It rose by 1% | It rose by 1 percentage point, or 25% relative | It rose by 25 percentage points, because 5 is a quarter more than 4 | It rose by 5% relative | 1 | The difference is 1 percentage point; relative to the starting 4%, that is a 25% increase.

---
Comparisons must be **like for like**. Comparing December sales with November in a shop that sells gifts, or a hospital's winter admissions with its summer ones, finds a season, not an effect. Compare with the same period last year, or the same kind of customers, or the same day of the week.

```python
import pandas as pd
weekly = pd.DataFrame({"week": ["2025-W50", "2025-W51", "2026-W50", "2026-W51"],
                       "orders": [8200, 11900, 9100, 13400]})
weekly["year"] = weekly["week"].str[:4]
weekly["wk"] = weekly["week"].str[-3:]
t = weekly.pivot(index="wk", columns="year", values="orders")
t["yoy"] = (t["2026"] / t["2025"] - 1).round(3)
print(t)
```

Week 51 jumps every year before Christmas. Compared with the previous week it looks like +47%; compared with week 51 of last year it is +12.6%, which is the real growth.

?check | Ice cream sales rose 60% from April to July. What is the fairest comparison to judge whether the business improved? | April with July of this year | July this year with July last year | July with the average of all months | Next April with this July | 1 | Summer is always higher. Comparing July with July removes the season and leaves the change in the business.

---
The most surprising trap in comparisons is **Simpson's paradox**: a difference that appears in every group can reverse when the groups are combined, because the groups are of different sizes.

```python
import pandas as pd
t = pd.DataFrame({
    "hospital": ["A", "A", "B", "B"],
    "case": ["mild", "severe", "mild", "severe"],
    "patients": [100, 900, 800, 200],
    "survived": [99, 810, 776, 168],
})
t["rate"] = (t["survived"] / t["patients"]).round(3)
print(t)
overall = t.groupby("hospital")[["survived", "patients"]].sum()
print((overall["survived"] / overall["patients"]).round(3))
```

Hospital A does better for mild cases (99% vs 97%) **and** for severe cases (90% vs 84%), yet B looks better overall (94.4% vs 90.9%). A treats far more severe cases, which pull its overall rate down. Comparing the combined numbers would send patients to the worse hospital.

```anim Simpson's paradox: better in every group, worse overall
import pandas as pd
t = pd.DataFrame({"hospital": ["A", "A", "B", "B"], "case": ["mild", "severe", "mild", "severe"], "patients": [100, 900, 800, 200], "rate": [0.99, 0.90, 0.97, 0.84]})
ov = pd.DataFrame({"hospital": ["A", "B"], "patients": [1000, 1000], "rate": [0.909, 0.944]})
F("Survival in two hospitals, split by how severe the case was.", T("table by hospital and case"), P("cases", t))
F("Mild cases: A 0.99, B 0.97. A is better.", T("compare mild"), P("cases", t, hl=[(0, 3), (2, 3)]))
F("Severe cases: A 0.90, B 0.84. A is better again.", T("compare severe"), P("cases", t, hl=[(1, 3), (3, 3)]))
F("But A treats 900 severe cases and B only 200. Combined, A's many severe cases drag its rate down.", T("patients per group"), P("cases", t, mark=[(1, 2), (2, 2)]))
F("Overall B looks better: 0.944 vs 0.909. The fair comparison is within each case type, where A wins both times.", T("overall rates"), P("overall", ov, hl=[(0, 2), (1, 2)]))
```

?check | A new drug looks better than the old one in men and in women, but worse when everyone is combined. What is the most likely explanation? | The data must contain an error, because a result cannot reverse like that | The groups differ in size and baseline risk | The drug only works on average | Men and women should never be combined | 1 | That is Simpson's paradox: the groups are of different sizes and have different baseline outcomes, so combining them changes the weights. Compare within groups.

---
drill | compare

=== recommend | From findings to a recommendation
An analysis is finished when someone can act on it. That means answering three questions in plain words: **what did we find, how sure are we, and what should we do?**

First, judge whether a difference is big enough to matter, not just whether it exists. A difference of 0.1 percentage points in cancellations across a million users may be real, but redesigning the app for it would cost more than it saves. Put every effect into the units the decision uses: money, patients, hours.

```python
users = 50_000
cancel_now, cancel_after = 0.12, 0.09
monthly_fee = 9.99
saved = users * (cancel_now - cancel_after)
print(f"customers kept per cohort: {saved:,.0f}")
print(f"extra revenue per month: ${saved * monthly_fee:,.0f}")
```

"Cancellations drop by 3 percentage points" becomes "about 1,500 more customers a month, worth about $15,000 a month". The second sentence is the one a manager can weigh against the cost of the change.

!def Effect size | How big a difference is, in units that matter for the decision: percentage points, money, patients or days. A result can be statistically real and still too small to act on.

?check | An analysis finds a real but tiny difference: 0.02 percentage points in conversion. What should the report say? | It is significant, so act on it right away | It is real but too small to justify the cost | Nothing: tiny effects should never be mentioned | Collect more data until it gets bigger | 1 | Report the effect in money or customers. If the change costs more than the effect is worth, the honest recommendation is not to act on it.

---
Second, say **how sure you are**. Data has noise: a month with a few more cancellations may just be chance. Later lessons give you the tools (confidence intervals in lesson 6, hypothesis tests in lesson 7). For now, three plain habits:

- **Say how much data is behind a number.** "A 40% cancellation rate" from 5 users means almost nothing; from 5,000 users it means a lot.
- **Look for the same pattern in more than one place.** If it appears in every month and every channel, it is more believable than one surprising cell in a big table.
- **Separate what you saw from why it happened.** "People who skip the welcome workout cancel more" is an observation. "The welcome workout keeps people" is a causal claim, and it needs a test.

```python
for n, cancelled in [(5, 2), (5000, 2000)]:
    rate = cancelled / n
    rough_margin = 1 / n ** 0.5
    print(f"{cancelled}/{n} = {rate:.0%}, give or take about {rough_margin:.0%}")
```

The rough margin of 1 over the square root of n is only a quick rule of thumb for a share; lesson 6 explains where it comes from and how to do it properly.

?check | Users who turned on notifications retain better. What may an honest analyst conclude? | Notifications cause better retention | The two go together; a test would show cause | Notifications should be turned on for everyone, since they clearly keep users | Retention data cannot be trusted | 1 | Keen users may both turn on notifications and stay longer. The data shows the two go together; an experiment is needed to show that notifications cause retention.

---
Third, write the answer **first**. Busy people read the first two lines. Put the recommendation at the top and the evidence below it, not the other way round. A common shape:

| Part | One or two sentences | Example |
|---|---|---|
| answer | what to do | Make the welcome workout the first screen for new subscribers. |
| why | the main finding, with numbers | Subscribers who skip it cancel in month one at 18% vs 6%. |
| size | what it is worth | If half of the skippers did it, about 1,500 more customers a month stay. |
| confidence | how sure, and the main doubt | The pattern holds in every channel, but keen users may simply do both. |
| next step | how to check | Test it: show the new first screen to half of new subscribers for 4 weeks. |

```python
summary = [
    ("answer", "Make the welcome workout the first screen."),
    ("why", "Skippers cancel in month one at 18% vs 6%."),
    ("size", "About 1,500 more customers a month."),
    ("confidence", "Holds in every channel; keen users may just do both."),
    ("next step", "A 4-week test on half of new subscribers."),
]
for part, line in summary:
    print(f"{part.upper():10} {line}")
```

?check | Where should the recommendation go in a report for a busy manager? | At the end, after all the evidence | At the very top | In an appendix | Only in the chart titles | 1 | Put the answer first, then the evidence. Readers who stop after two lines still get the decision.

---
Finally, every recommendation should say **how we will know it worked**: which metric, by how much, by when. That closes the loop and starts the next question.

```python
check = {"metric": "30-day cancellation share of new subscribers",
         "now": 0.12, "expected": 0.09, "review": "4 weeks after launch",
         "guardrail": "share who finish onboarding must not fall"}
for k, v in check.items():
    print(f"{k:9}: {v}")
```

?check | Which line best closes a recommendation? | We think this will help a lot, and the team is confident it is the right change to make | We will check the 30-day cancellation share in 4 weeks, expecting 12% to 9% | Further analysis may be needed | The data team is happy to answer questions | 1 | It names the metric, the expected change and when it will be checked, so everyone will know whether the recommendation worked.

---
drill | recommend

=== mistakes | Mistakes to watch for
- **Starting from the data instead of the decision.** Ask what will be done with the answer before you open a notebook.
- **Reporting counts when groups differ in size.** Use rates, and write the numerator and the denominator next to them.
- **Not knowing the grain.** Check what one row means and whether the key is unique, before every sum and after every join.
- **Comparing unlike things.** December with November, winter with summer, new users with long-time users.
- **Combining groups that should stay apart.** Simpson's paradox can reverse a result. Look within groups.
- **Only the relative change.** "50% more" without "from 2 to 3 in 100" misleads.
- **Calling a pattern a cause.** Two things moving together is an observation; a test shows a cause.
- **Burying the answer.** Put the recommendation first.

=== summary | Summary
| Idea | Remember |
|---|---|
| workflow | question, data, analysis, interpretation, recommendation, and round again |
| question | decision, population, outcome, comparison |
| metric | a rate with a written numerator and denominator |
| guardrail | must not get worse while the main metric improves |
| grain | what one row means; aggregate before you average or join |
| baseline | what you compare with; like for like |
| absolute vs relative | percentage points and percent change; show both |
| Simpson's paradox | groups of different sizes can reverse a combined result |
| recommendation | answer first, size in money or people, how sure, how we will check |

**Interview questions.** *A manager says "revenue is up 20%". What do you ask?* Compared with when, is it a seasonal comparison, is it driven by price or volume, and did any guardrail get worse? *What is the grain of a table and why does it matter?* What one row represents; every count and average depends on it, and joins between tables of different grains duplicate rows. *Explain Simpson's paradox.* A result that holds within every group can reverse when groups of different sizes are combined, so compare within comparable groups. *Absolute or relative change?* Report both: the relative change shows how large it is compared with where you started, the absolute change shows how many people or how much money it affects.

=== exam | Data science workflow exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: why are new subscribers cancelling?
You have the first-month records of a fitness app's new subscribers. Each record is a dictionary such as `{"user": "u1", "channel": "ads", "did_welcome": False, "cancelled_30d": True, "plan_price": 9.99}`. Write the functions that turn this into the one-page answer from the start of the lesson.

1. `cancel_rate(rows)`: the share of rows with `cancelled_30d` True, rounded to 3 decimals.
2. `rate_by(rows, key)`: a dictionary from each value of `key` (for example `"channel"`) to its cancellation rate, rounded to 3 decimals.
3. `change(before, after)`: a tuple `(points, relative)`: the absolute change in percentage points rounded to 1 decimal, and the relative change as a fraction rounded to 3 decimals. For 0.12 to 0.09 it is `(-3.0, -0.25)`.
4. `consistent(rows, key)`: True if, inside **every** value of `key`, people with `did_welcome` False cancel at a higher rate than people with `did_welcome` True. Groups that lack one of the two kinds count as not consistent.
5. `monthly_value(n_users, rate_before, rate_after, price)`: revenue kept per month, `n_users × (rate_before − rate_after) × price`, rounded to 2 decimals.

project | subs
