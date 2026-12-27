=== why | The report that nobody used
An online pharmacy has a problem: more orders arrive late. An analyst works for a week and presents 34 slides: orders by day, by region, by hour, by courier and by product. The managers say "very interesting" and go to lunch. Nothing changes.

A second analyst uses the same data and shows one chart and three sentences:

> "Late orders rose from 5.5% to 8.3% this month. Almost all of the rise is in the South, where we changed courier on 1 September. I suggest that we go back to the old courier now: it costs 1,120 euros a month more and saves about 3,360 euros in refunds."

The managers decide in ten minutes. The second analyst did not know more. She did three things differently: she started from the **decision**, she showed only what supported it, and she said what to do.

```python
import pandas as pd
df = pd.DataFrame({
    "region": ["North", "South", "West"] * 2,
    "month": ["August"] * 3 + ["September"] * 3,
    "orders": [4000, 3000, 3000, 4200, 2800, 3000],
    "late": [160, 180, 210, 168, 448, 210]})
total = df.groupby("month")[["orders", "late"]].sum()
print((total["late"] / total["orders"] * 100).round(1))
df["late %"] = (df["late"] / df["orders"] * 100).round(1)
print(df.pivot(index="region", columns="month", values="late %"))
```

The data in this lesson is invented, but the situation is not. Finding the answer is half of an analyst's work. The other half is helping someone act on it.

!def Data storytelling | Presenting a finding so that a particular audience understands what happened, why it matters and what to do next. It uses only as much data as that needs.

?check | What did the second analyst do that the first did not? | She used more data and more charts | She started from the decision and said what to do | She used a more advanced model | She presented the numbers more slowly, so that every manager had time to read each slide | 1 | Both had the same data. The second one chose what mattered for the decision, and finished with an action.

=== message | Start from the decision
Before you open a chart, answer three questions in writing:

1. **Who** will read this, and what do they already know?
2. **What will they decide**, or do differently, because of it?
3. **What is the one sentence** they must remember?

If you cannot answer the second question, ask the person who wants the report: "What will you do if the number is high? And if it is low?" If the answer is the same in both cases, the report is not needed.

| Audience | Wants to know | Give them |
|---|---|---|
| director | is it serious, what do you suggest? | one page: finding, cost, action |
| team lead | where is it, who should act? | the breakdown by region or team |
| analyst | is it right, how did you do it? | method, code, checks, limits |

!def Big idea | The whole message in one sentence: what happened, why it matters to this audience and what should be done.

?check | A manager asks for a weekly report on website visits. What is the best first question? | Which colours do you prefer? | What will you do if visits go up or down? | Should I send it on Monday or on Friday? | How many different charts would you like to see on each of the pages of the report? | 1 | A report exists to support a decision. If no answer would change anything, it is not needed.

---
A number alone is not a message. Move each finding up, one step at a time, by asking **"so what?"**:

```anim So what? Climbing from a number to an action
F("Step 1: the number. True, but nobody knows if it is good or bad.", T("Late orders are at 8.3%."), P("late %", 8.3, hl=True))
F("Step 2: the comparison. Now we see that something changed.", T("Late orders rose from 5.5% to 8.3%."), P("August", 5.5), O("→"), P("September", 8.3, hl=True))
F("Step 3: the reason. The rise has an address: the South, after the change of courier.", T("South went from 6% to 16%. North and West did not move."), P("late %", pd.DataFrame({"August": [4, 6, 7], "September": [4, 16, 7]}, index=["North", "South", "West"]), hl=np.array([[0, 0], [1, 1], [0, 0]], bool)))
F("Step 4: the meaning. At 6% the South would have had 168 late orders, not 448. Each one costs a refund of 12 euros.", T("(448 - 168) * 12"), P("extra late orders", 280), O("×"), P("euros", 12), O("="), P("a month", 3360, hl=True))
F("Step 5: the action. The old courier costs 0.40 euros more for each of 2,800 orders. Going back still saves money.", T("3360 - 2800 * 0.40"), P("saved", 3360), O("−"), P("cost", 1120), O("="), P("net a month", 2240, mark=True))
```

Most reports stop at step 1 or 2. Managers need steps 4 and 5.

?check | Which sentence is the most useful for a manager? | The return rate is 12% | The return rate rose from 8% to 12% | Returns rose from 8% to 12% after the new size chart; going back would save 9,000 euros a month | The return rate of 12% was calculated from 48,210 rows with pandas, after 312 duplicate rows had been found and removed | 2 | It has the change, the likely reason, the cost and an action.

---
Now make the chart carry the same message. Compare two charts of the same data. The left one shows everything equally. The right one uses **grey for context and one strong colour for the point**, labels the lines directly and puts the finding in the title.

```figure The same data: a chart that shows, and a chart that says
w = np.arange(1, 9); d = {"North": [4.1, 3.9, 4.0, 4.0, 3.9, 4.1, 4.0, 4.0], "South": [5.9, 6.1, 6.0, 6.0, 14.8, 16.4, 16.1, 16.7], "West": [7.1, 6.9, 7.0, 7.0, 7.1, 6.9, 7.0, 7.0]}
fig, ax = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for (k, v), c in zip(d.items(), ["#2F5BD3", "#1F8A4F", "#B42318"]): ax[0].plot(w, v, color=c, marker="o", ms=3, label=k)
ax[0].grid(alpha=.5); ax[0].legend(fontsize=7.5); ax[0].set_title("Late orders by region and week", fontsize=9.5); ax[0].set_ylabel("late orders (%)")
for k, v in d.items():
    h = k == "South"; ax[1].plot(w, v, color="#2F5BD3" if h else "#B9BDC7", lw=2.6 if h else 1.6); ax[1].text(8.15, v[-1], k, va="center", fontsize=8.5, color="#2F5BD3" if h else "#6B7180", weight="bold" if h else "normal")
ax[1].axvline(4.5, color="#16171B", lw=.9, ls=":"); ax[1].text(4.4, 18, "new courier", ha="right", fontsize=8); ax[1].set_ylim(0, 19.5); ax[1].set_title("South: late orders almost tripled after the change", fontsize=9.5, loc="left")
for a in ax: a.set_xlabel("week"); a.set_xlim(.8, 9.4); a.spines[["top", "right"]].set_visible(False)
```

Lesson 4 covers honest axes. Here the rule is: **one chart, one message, and the message is in the title.**

!def Action title | A chart title that states the finding ("Late orders in the South almost tripled") instead of naming the data ("Late orders by region").

?check | Which one is an action title? | Sales by month, 2026 | Half of our sales now come from one customer | Customer overview | Figure 4: a bar chart that compares the total sales of all our customers in 2026 | 1 | It states what the chart shows. The others only say what data is in it.

---
A story has a simple order. For a decision maker, put the answer **first**:

1. **Answer:** what you found and what you suggest.
2. **Evidence:** one or two charts that prove it.
3. **Cost and options:** what happens if we act, and if we do not.
4. **Limits:** how sure you are and what you could not check.

Do not tell the story of *your work* ("first I cleaned the data, then I tried ..."). Tell the story of *their problem*. Your method goes to the end, for those who ask.

?check | Where should the recommendation go in a report for a busy director? | At the very end, as a surprise | At the start | In the appendix | Between the cleaning steps and the list of all the data sources that you used | 1 | The reader may stop after one paragraph. The answer has to be in it.

---
drill | message

=== kpi | A KPI that cannot fool you
A **KPI** (key performance indicator) is a number that a team agrees to watch and to act on. "Late orders" sounds clear, but it is not a definition yet. Late compared with what: the promised day or the promised hour? Do cancelled orders count? Write a KPI down so that two people get the same number:

| Part | Example |
|---|---|
| name | late order rate |
| formula | late orders ÷ delivered orders |
| what counts | delivered after the promised day; cancelled orders are left out |
| period and update | per week, updated every Monday at 08:00 |
| target | below 6% |
| owner | head of delivery |

```python
import pandas as pd
orders = pd.DataFrame({
    "status": ["delivered", "delivered", "cancelled", "delivered", "delivered", "cancelled"],
    "days_late": [0, 2, 5, 0, 1, 3]})
late = orders["days_late"] > 0
print("all orders:      ", round(late.mean() * 100, 1), "%")
done = orders["status"] == "delivered"
print("delivered only:  ", round(late[done].mean() * 100, 1), "%")
more = (orders["days_late"] > 1)[done]
print("more than 1 day: ", round(more.mean() * 100, 1), "%")
```

Three definitions, three "late rates" from the same six orders. None is wrong, but you must choose one and write it down.

!def KPI | A key performance indicator: a clearly defined number that a team watches because it will act when the number changes. It needs a formula, a rule for what counts, a period, a target and an owner.

?check | Two teams report different late rates for the same week. What is the most likely reason? | One team's computer is broken | They use different definitions of "late" or of which orders count | Percentages are random | The week was too short, so both of the numbers have to be ignored until next month | 1 | Without a written definition, each team makes its own choices about what counts.

---
Most KPIs are **ratios**, and here is a classic mistake: averaging percentages from groups of different sizes.

```python
import pandas as pd
shops = pd.DataFrame({"visits": [20, 900, 1200], "sales": [10, 90, 120]}, index=["Kiosk", "Centre", "Mall"])
shops["rate"] = shops["sales"] / shops["visits"]
print(shops)
print("average of the three rates:", round(shops["rate"].mean() * 100, 1), "%")
print("all sales / all visits:    ", round(shops["sales"].sum() / shops["visits"].sum() * 100, 1), "%")
```

The kiosk had only 20 visitors, but the average of the rates gives it the same weight as the mall. The company's conversion rate is 10.4%, not 23.3%. **Add up the tops, add up the bottoms, then divide.**

!def Ratio of sums | The right way to combine a rate over groups: total numerator ÷ total denominator. The mean of the group rates gives a small group as much weight as a large one.

?check | Ward A: 1 of 10 patients readmitted. Ward B: 90 of 300. What is the overall rate? | 20%, the average of 10% and 30% | 91 of 310, about 29% | 30%, the larger ward's rate | It cannot be calculated, because the two wards have a different number of patients | 1 | Add the readmissions, add the patients, then divide: 91 / 310.

---
A good set of KPIs has three kinds:

- **Lagging**: the result itself, such as customers lost this quarter. Important, but it comes too late to change.
- **Leading**: an early sign that you can still act on, such as complaints this week.
- **Guardrail**: something that must not get worse while you improve the rest.

Guardrails matter because of a well-known rule, often called **Goodhart's law**: when a measure becomes a target, people improve the measure, not the thing you wanted. If a call centre is judged only by call length, calls get shorter because problems are not solved. So put "solved at the first call" next to "minutes per call".

!def Guardrail metric | A number that must not get worse while a team improves its main KPI. It protects against winning on paper and losing in reality.

?check | A support team is rewarded for short calls. Which guardrail fits best? | Number of calls per hour | Share of problems solved at the first call | Length of the longest call | The average call length, measured once more by a different team with another tool | 1 | It gets worse if staff simply hang up early, so it shows when the target is being gamed.

---
Also avoid **vanity metrics**: numbers that only go up and lead to no decision, such as "total users since 2019". Use a rate or a recent window instead.

```python
import pandas as pd
m = pd.DataFrame({"new": [500, 400, 300, 200], "left": [50, 120, 210, 260]}, index=["Jan", "Feb", "Mar", "Apr"])
m["total ever"] = m["new"].cumsum()
m["active"] = (m["new"] - m["left"]).cumsum()
print(m[["total ever", "active"]])
```

"Total ever" rises every month. "Active" fell in April: the company is now losing more people than it wins.

?check | Which number helps most to decide whether a new app feature works? | Total downloads since launch | Share of this week's users who used the feature again | Number of lines of code | The total number of times that any user has ever opened the app on any device | 1 | It is recent, it is a rate and it can go down, so it can show failure as well as success.

---
drill | kpi

=== compare | Compared with what?
"Sales were 310,000 in January." Is that good? A number needs a comparison, and the choice of comparison can change the story.

```python
sales = {"Jan 2025": 287_000, "Dec 2025": 443_000, "Jan 2026": 310_000}
target = 325_000
now = sales["Jan 2026"]
for name, base in [("last month", sales["Dec 2025"]), ("same month last year", sales["Jan 2025"]), ("target", target)]:
    print(f"against {name:21} {(now / base - 1) * 100:+.1f}%")
```

All three are correct. December is always high because of the holidays, so "−30%" is only the calendar. For a business with seasons, the **same month last year** is the fair comparison, and the target shows whether it was enough.

Watch the calendar in other ways too: February has 28 days, a month can have five Saturdays, and a week that is not finished always looks bad. Compare **per day**, and never show an unfinished period as if it were complete.

!def Year-over-year | Comparing a period with the same period one year earlier. It removes the effect of seasons that repeat every year.

?check | An ice cream seller's sales fell 60% from August to November. What should you compare with first? | October | November of last year | The best month ever | The average of every month in which the company has existed since it was first opened | 1 | Ice cream has a strong season. The same month last year shows whether this November is unusual.

---
**Percent and percentage points** are not the same. The late rate rose from 5.5% to 8.3%:

- **+2.8 percentage points**: the difference, 8.3 − 5.5.
- **+50 percent**: the relative change, using the unrounded rates 8.26 / 5.50.

Say which one you mean, and give both start and end: "from 5.5% to 8.3%" cannot be misunderstood.

```python
before, now = 550 / 10_000 * 100, 826 / 10_000 * 100
print(f"from {before:.1f}% to {now:.1f}%")
print(f"{now - before:+.1f} percentage points")
print(f"{(now / before - 1) * 100:+.0f} percent")
```

!def Percentage point | The unit for the difference between two percentages. From 5% to 8% is a rise of 3 percentage points, and of 60 percent.

?check | Unemployment goes from 4% to 5%. Which statement is right? | It rose by 1 percent | It rose by 1 percentage point, or 25 percent | It rose by 5 percent | It rose by 20 percent, since one is a fifth part of the new value of five | 1 | The difference is 1 point. Relative to the starting value of 4, that is 25%.

---
**What drove the change?** Split the total into parts that add up. Each region adds late orders ÷ *all* orders to the total rate:

```anim Which region caused the rise?
c = ["North", "South", "West"]; a = np.array([160, 180, 210]); b = np.array([168, 448, 210])
F("Late orders by region, in August and in September. Both months had 10,000 orders in all.", T("late"), P("August", pd.DataFrame([a], columns=c, index=["late"])), P("September", pd.DataFrame([b], columns=c, index=["late"])))
F("Divide each by ALL orders, not by the region's own orders. These parts add up to the total rate.", T("late / 10_000 * 100"), P("August", pd.DataFrame([a / 100], columns=c, index=["points"])), O("→"), P("sum", 5.5, hl=True))
F("The same for September.", T("late / 10_000 * 100"), P("September", pd.DataFrame([b / 100], columns=c, index=["points"])), O("→"), P("sum", 8.26, hl=True))
F("Subtract: the change of each part. They add up to the whole rise of 2.76 points.", T("september - august"), P("change", pd.DataFrame([(b - a) / 100], columns=c, index=["points"]), hl=np.array([[0, 1, 0]], bool)), O("→"), P("sum", 2.76))
F("The South explains 2.68 of 2.76 points: 97% of the rise.", T("2.68 / 2.76"), P("share of the South", "97%", mark=True))
```

```figure A waterfall chart shows how the parts add up
v = [5.5, .08, 2.68, 0.0, 8.26]; n = ["August", "North", "South", "West", "September"]; s = [0, 5.5, 5.58, 8.26, 0]; fig, ax = plt.subplots(figsize=(6.4, 2.9))
ax.bar(n, v, bottom=s, color=["#8A92A6", "#B9BDC7", "#2F5BD3", "#B9BDC7", "#16171B"], width=.6)
for i, (x, y) in enumerate(zip(v, s)): ax.text(i, x + y + .15, f"{x:.1f}%" if i in (0, 4) else f"+{x:.2f}", ha="center", fontsize=9)
ax.set_ylim(0, 9.6); ax.set_ylabel("late orders (%)"); ax.set_title("The South explains almost all of the rise", fontsize=10.5, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

!def Contribution | The part of a total change that comes from one group. Contributions are calculated so that they add up to the whole change.

?check | Total sales rose by 200. Shop A rose by 250, shop B fell by 50. What is A's share of the rise? | 100% | 125% | 50% | It is impossible for one shop to explain more than one hundred percent of any change | 1 | 250 / 200 = 125%. Shares above 100% are possible when another part moved the other way.

---
One surprise deserves its own page. A total rate can **fall although every group improves**, because the **mix** of groups changed.

```anim Every device improves, but the total falls
F("A web shop. Both devices convert better than last month.", T("rate"), P("conversion %", pd.DataFrame({"before": [2.0, 5.0], "now": [2.2, 5.2]}, index=["mobile", "desktop"])))
F("But visitors moved to mobile, where fewer people buy: from 40% to 70% of visits.", T("share"), P("share of visits", pd.DataFrame({"before": [.4, .6], "now": [.7, .3]}, index=["mobile", "desktop"]), hl=np.array([[1, 1], [1, 1]], bool)))
F("Total before: 0.4 × 2.0 + 0.6 × 5.0 = 3.8%. Total now: 0.7 × 2.2 + 0.3 × 5.2 = 3.1%.", T("(share * rate).sum()"), P("before", 3.8), O("→"), P("now", 3.1, hl=True))
F("Rate effect: the new shares times the changes in rate. It is positive: the site really did improve.", T("0.7 * 0.2 + 0.3 * 0.2"), P("rate effect", "+0.2", mark=True))
F("Mix effect: the changes in share times the old rates. It is negative, and larger.", T("0.3 * 2.0 - 0.3 * 5.0"), P("mix effect", "-0.9", hl=True), P("total change", "-0.7", mark=True))
```

"Conversion fell, so the new design failed" would be the wrong story here. The design worked; the visitors changed. Always look at the groups before you explain a total.

!def Mix effect | The part of a change in a total rate that comes from groups becoming larger or smaller, not from the groups themselves getting better or worse.

?check | Average pay in a company fell, but every job group got a rise. How is this possible? | It is not possible | The company hired many people in its lower-paid groups | The averages were rounded | Every average must always move in the same direction as all of the groups that are in it | 1 | The mix changed: a larger share of staff is now in lower-paid groups.

---
drill | compare

=== dashboard | A dashboard people really use
A report is read once. A **dashboard** is a page that people come back to: it answers the same few questions with fresh data. The two need different designs.

| | Report | Dashboard |
|---|---|---|
| used | once, for a decision | every day or week |
| question | what happened and what should we do? | is everything normal? where should I look? |
| words | many: it explains | few: titles, units, definitions |

People look at the top left first. So order the page like a newspaper:

1. **Top:** 3 to 5 KPIs, each with its comparison and target.
2. **Middle:** the trend of the most important ones over time.
3. **Bottom:** the breakdown, to find out where.

```figure Before and after: the same data, two dashboards
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.5)); rng = np.random.default_rng(3); from matplotlib.patches import Rectangle as R
cols = ["#B42318", "#1F8A4F", "#C97A10", "#2F5BD3", "#0F8B8D", "#8A92A6"]
for i in range(12):
    x, y = i % 4, 2 - i // 4; ax[0].add_patch(R((x + .06, y + .08), .88, .84, fc="white", ec="#C9CDD6")); k = i % 3; c = cols[i % 6]
    if k == 0: ax[0].bar(x + .2 + np.arange(5) * .15, rng.uniform(.15, .6, 5), width=.1, bottom=y + .15, color=c)
    elif k == 1: ax[0].plot(x + .15 + np.arange(8) * .1, y + .2 + rng.uniform(0, .6, 8), color=c, lw=1.3)
    else: ax[0].text(x + .5, y + .5, f"{rng.integers(1000, 9999):,}", ha="center", va="center", fontsize=9, color=c)
ax[0].set_xlim(0, 4); ax[0].set_title("12 boxes, no order, no comparison", fontsize=9.5)
B = ax[1]
for i, (n, v, t, c) in enumerate([("Late orders", "8.3%", "target < 6%", "#B42318"), ("Orders", "10,000", "same as August", "#16171B"), ("Refunds", "€9,912", "+50% on August", "#B42318")]):
    x = i * 1.333; B.add_patch(R((x + .04, 2.12), 1.25, .8, fc="white", ec="#C9CDD6")); B.text(x + .13, 2.74, n, fontsize=7.5, color="#6B7180"); B.text(x + .13, 2.44, v, fontsize=13, color=c, weight="bold"); B.text(x + .13, 2.2, t, fontsize=7)
B.add_patch(R((.04, 1.02), 3.92, 1, fc="white", ec="#C9CDD6")); B.text(.13, 1.86, "Late orders per week (%)", fontsize=7.5, color="#6B7180"); q = np.array([5.5, 5.6, 5.4, 5.5, 8.0, 8.4, 8.2, 8.4]); B.plot(np.linspace(.3, 3.6, 8), 1.12 + (q - 4) * .13, color="#2F5BD3", lw=2.2); B.plot([.3, 3.6], [1.38, 1.38], color="#16171B", ls=":", lw=1); B.text(.3, 1.44, "target", fontsize=6.5)
B.add_patch(R((.04, .06), 3.92, .88, fc="white", ec="#C9CDD6")); B.text(.13, .8, "By region (%)", fontsize=7.5, color="#6B7180")
for j, (n, v) in enumerate([("South", 16), ("West", 7), ("North", 4)]): B.barh(.62 - j * .2, v * .16, height=.13, left=.75, color="#2F5BD3" if j == 0 else "#B9BDC7"); B.text(.13, .62 - j * .2, n, fontsize=7.5, va="center"); B.text(.8 + v * .16, .62 - j * .2, str(v), fontsize=7.5, va="center")
B.set_xlim(0, 4); B.set_title("numbers, then trend, then where", fontsize=9.5)
for a in ax: a.set_ylim(0, 3); a.axis("off")
```

!def Dashboard | A page that shows a few agreed measures with fresh data, so that people can see quickly whether things are normal and where to look if they are not.

?check | What belongs at the top left of a dashboard? | The company logo and a welcome text | The KPI that matters most, with its comparison | A table of all the raw rows | The filters, the date of the first version and the names of everybody who has worked on it | 1 | People look there first, so the most important number goes there.

---
Every KPI box needs four things: a **name**, the **value with its unit**, a **comparison** and a **status**. The status must know which direction is good: for late orders lower is better, for sales higher is better.

```python
def status(value, target, tolerance, lower_is_better=False):
    gap = target - value if lower_is_better else value - target
    if gap >= 0: return "on target"
    return "watch" if -gap <= tolerance else "act"

print("late rate 8.3%, target 6: ", status(8.3, 6, 1, lower_is_better=True))
print("late rate 6.4%, target 6: ", status(6.4, 6, 1, lower_is_better=True))
print("sales 310k, target 300k:  ", status(310, 300, 15))
```

Do not show the status by colour alone. As many as 1 man in 12 has difficulty telling red from green, so write the word as well.

?check | On a dashboard, waiting time went from 30 to 40 minutes and has a green arrow up. What is wrong? | Arrows are never allowed | For waiting time, up is bad, so green misleads | Minutes are the wrong unit | The arrow should be much larger, so that nobody can miss it on a small screen | 1 | The status has to know which direction is good. Here a rise needs attention.

---
**When should a dashboard raise an alarm?** Numbers move every week by chance alone. If people get an alarm for every small move, they soon ignore all of them.

A simple and strong method is the **control chart**. Take a period when things were normal, and work out how far the number moves by chance. For a rate p from n orders:

limits = p ± 3 × √(p(1 − p) / n)

```python
import math
p, n = 0.055, 2500                          # normal late rate, orders per week
se = math.sqrt(p * (1 - p) / n)
low, high = p - 3 * se, p + 3 * se
print(f"normal range: {low * 100:.1f}% to {high * 100:.1f}%")
weeks = [5.2, 5.9, 5.4, 4.9, 6.1, 5.6, 8.0, 8.4]
for i, r in enumerate(weeks, 1):
    print(f"week {i}: {r}%", "" if low * 100 <= r <= high * 100 else "<- look into this")
```

```figure A control chart: weeks 1 to 6 are noise, weeks 7 and 8 are news
y = [5.2, 5.9, 5.4, 4.9, 6.1, 5.6, 8.0, 8.4]; x = np.arange(1, 9); fig, ax = plt.subplots(figsize=(6.4, 2.9)); se = 100 * np.sqrt(.055 * .945 / 2500); lo, hi = 5.5 - 3 * se, 5.5 + 3 * se
ax.axhspan(lo, hi, color="#EAF0FF"); ax.axhline(5.5, color="#2F5BD3", lw=1); ax.plot(x, y, color="#16171B", lw=1.4); ax.scatter(x[:6], y[:6], color="#16171B", s=26, zorder=3); ax.scatter(x[6:], y[6:], color="#B42318", s=44, zorder=3)
ax.text(1, hi + .12, "upper limit", fontsize=8, color="#2F5BD3"); ax.text(1, lo - .42, "lower limit", fontsize=8, color="#2F5BD3"); ax.set_ylim(3.4, 9); ax.set_xlabel("week"); ax.set_ylabel("late orders (%)"); ax.spines[["top", "right"]].set_visible(False)
```

From week 4 to week 5 the rate rose by 1.2 points, a quarter more. It feels like news, but it is inside the normal range.

!def Control limits | The range in which a number moves by chance when nothing special happens, usually the average ± 3 standard errors. Points outside the limits deserve an investigation.

?check | A rate moves from 4.9% to 6.1%, with control limits of 4.1% and 6.9%. What should you do? | Call an urgent meeting | Nothing special: this is normal movement | Change the target | Explain to every manager in detail why the number has gone up so much this week | 1 | Both values are inside the limits. Explaining noise leads to invented reasons.

---
The number of measures matters too. Each one has its own chance of a false alarm.

```python
for name, chance in [("limits at 2 standard errors", 0.05), ("limits at 3 standard errors", 0.0027)]:
    for k in [1, 5, 20]:
        print(f"{name}, {k:2} measures: {(1 - (1 - chance) ** k) * 100:4.1f}% chance of a false alarm")
```

With 20 independent measures and narrow limits, about two weeks in three would bring at least one false alarm. This is another reason for **fewer KPIs** and wide limits.

Two more habits keep a dashboard trusted:

- **Show when the data was last updated**, and check it before showing it. A missing day looks exactly like a bad day.
- **Remove what nobody uses.** Ask every few months which boxes led to an action.

```python
import pandas as pd
d = pd.DataFrame({"day": pd.to_datetime(["2026-09-01", "2026-09-02", "2026-09-04", "2026-09-05"]), "orders": [330, 341, 28, 325]})
expected = pd.date_range(d["day"].min(), d["day"].max())
missing = expected.difference(d["day"])
low = d[d["orders"] < 0.5 * d["orders"].median()]
print("missing days:", [str(x.date()) for x in missing])
print("suspiciously low:", [str(x.date()) for x in low["day"]])
```

?check | A dashboard shows that today's orders fell by 90%. What should you check first? | Whether customers are angry | Whether today's data is complete | Whether the marketing budget was cut | Whether the chart would look less worrying if its axis did not start at zero | 1 | An unfinished day or a failed data load is the most common reason for a sudden fall.

---
drill | dashboard

=== report | Write the page that gets read
Here is a complete one-page summary. Look at the order: answer, evidence, options, limits, next step.

> **Go back to the old courier in the South**
>
> Late orders rose from 5.5% in August to 8.3% in September. The South explains 97% of the rise: its rate went from 6% to 16% after we changed courier on 1 September. North and West stayed the same.
>
> At its old rate the South would have had about 280 fewer late orders. They cost us about 3,360 euros in refunds. The old courier costs 1,120 euros a month more, so going back saves about 2,240 euros a month.
>
> We compared only two months, and we cannot rule out that road works in the South played a part. The new courier's own records could settle it.
>
> **Decision needed by Friday:** return to the old courier from 1 October.

It takes less than a minute to read. Every number has a comparison, and the title is the recommendation.

!def Executive summary | A short text at the start of a report that can be read alone. It gives the finding, the evidence, the recommendation and the main limit.

?check | What is missing from this summary: "Late orders rose from 5.5% to 8.3%, mostly in the South"? | A longer description of the data | What it means and what should be done | The name of the software | A second and a third chart that show the same numbers in two other ways | 1 | It gives the finding, but not the cost or the action. The reader still has to ask "so what?".

---
**Say how sure you are, and do not claim more than you know.** The late rate rose *after* the change of courier. That is strong evidence, but it is not proof.

| Evidence | Words that fit |
|---|---|
| a randomised experiment | "caused", "led to" |
| a clear change after one event, with groups that did not change | "after", "most likely because of" |
| two things that move together | "goes with", "is linked to" |
| a small sample or a wide interval | "early sign", "we cannot tell yet" |

And use numbers people can picture. "0.08%" is hard to feel; "8 in 10,000 orders" is easier. Round as well: "about 3,400 euros" is better in a speech than "3,360.00".

```python
def per(rate, base=1000):
    return f"about {round(rate * base):,} in {base:,}"

print(per(0.0826, 100), "orders arrive late")
print(per(0.0008, 10_000), "orders are lost")
print(f"{3360:,} euros a month, or about {round(3360 * 12, -3):,} euros a year")
```

?check | You see that customers who use the app spend more. Which sentence is fair? | The app makes customers spend more | App users spend more; we do not know yet if the app is the reason | The app has no effect on spending | Every customer who installs the app today will spend more money from tomorrow | 1 | This is only a link. Loyal customers may both install the app and spend more.

---
**Let the code write the routine part.** If the same report goes out each Monday, produce its sentences from the data. This prevents copy errors, and the wording follows the direction of the change.

```python
import pandas as pd
def headline(name, before, now, unit="%"):
    if round(before, 1) == round(now, 1):
        return f"{name} stayed at {now:.1f}{unit}"
    verb = "rose" if now > before else "fell"
    return f"{name} {verb} from {before:.1f}{unit} to {now:.1f}{unit}"

print(headline("Late orders", 5.50, 8.26))
print(headline("Refunds per order", 0.80, 0.66, " euros"))
print(headline("Complaints", 2.01, 2.04))
```

The code writes *what* happened. *Why* it happened and what to do still needs a person who has checked.

Before you send anything, run this list:

1. Does the first sentence give the answer?
2. Does every number have a unit and a comparison?
3. Do the parts add up to the total, in the text and in the charts?
4. Would the reader know what to do next?
5. Has someone else checked the most important number?

?check | A colleague finds that the regions in your table add up to 9,800 orders, but your text says 10,000. What should you do? | Ignore it, the difference is small | Find the reason before you send it | Delete the table | Round both of the numbers until the difference between them can no longer be seen | 1 | One number that does not add up makes readers doubt all the others. There may also be a real error behind it.

---
drill | report

=== mistakes | Mistakes to watch for
- **Starting with a chart instead of a decision.** Ask what the reader will do.
- **Showing everything you found.** Keep what supports the message.
- **Titles that only name the data.** Put the finding in the title.
- **Averaging percentages.** Use the ratio of sums.
- **Comparing with the wrong period.** Watch seasons and unfinished weeks.
- **Mixing up percent and percentage points.** Give the start and the end.
- **Explaining a total without looking at the groups.** The mix may have changed.
- **Explaining noise.** Check the control limits first.
- **Green for "up".** For some measures, up is bad.
- **Too many KPIs.** Three to five that lead to action.
- **Saying "caused" when you only know "after".** Match the words to the evidence.
- **Ending without an action.** Say who should do what, and by when.

=== summary | Summary
| Idea | Remember |
|---|---|
| start | who reads it, what will they decide, one sentence |
| so what? | number → comparison → reason → cost → action |
| action title | states the finding |
| KPI | formula, what counts, period, target, owner |
| combining rates | sum of tops ÷ sum of bottoms |
| guardrail | must not get worse while the KPI improves |
| comparison | same period last year, per day, against target |
| points and percent | 5.5% → 8.3%: +2.8 points, +50% |
| contribution | parts that add up to the whole change |
| mix effect | groups change size, so the total moves |
| dashboard | numbers, then trend, then where |
| control limits | p ± 3√(p(1 − p)/n); inside means normal |
| summary page | answer, evidence, options, limits, next step |

**Interview questions.** *How do you present a finding to a director?* The recommendation first, then the evidence and its cost, then the limits, on one page. *A KPI fell by 10% this week. What do you do?* Check that the data is complete, see whether it is inside normal variation, compare with the same week last year, then break it down by group. *What makes a good KPI?* A clear written definition, a target, an owner and an action when it moves, with a guardrail beside it. *Conversion fell although every channel improved. How?* The mix moved towards channels with lower rates. *How do you stop a dashboard from becoming cluttered?* I tie each box to a decision and remove those that nobody acts on.

=== exam | Data storytelling exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the Monday report
Each Monday the delivery team wants the same report. Write the functions that produce it. `df` is a pandas DataFrame with the columns `period` (`"before"` or `"now"`), `region`, `orders` and `late`. Every region has one row in each period.

1. `kpi(df, period)`: the late rate of that period in percent, all late orders ÷ all orders, rounded to 1.
2. `change(df)`: a tuple `(points, percent)`: the change from before to now in percentage points, rounded to 2, and the relative change in percent, rounded to 1. Use the unrounded rates.
3. `drivers(df)`: a list of tuples `(region, points)`, where points is the change of late ÷ **all** orders of the period, in percentage points, rounded to 2. Sort by the size of the change, largest first, whether it is up or down; ties by name.
4. `alert(base, rate, n)`: `"high"`, `"low"` or `"normal"`, from the limits base ± 3√(base(1 − base) / n). `base` and `rate` are proportions, such as 0.055.
5. `headline(df)`: for example `"Late orders rose from 5.5% to 8.3%; South explains 97% of the rise"`. Use `"fell"` and `"of the fall"` when the rate goes down. The region is the one that moved most **in the direction of the total**, and its share is its unrounded points ÷ the unrounded total change, with no decimals. If both rates from `kpi` are equal, return `"Late orders stayed at 5.5%"`.

project | mondayreport
