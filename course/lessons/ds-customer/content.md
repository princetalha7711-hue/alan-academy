=== why | More new customers, less money
A company sells meal boxes. Last month 1,400 new customers joined, a record. The marketing manager wants a bigger budget. The finance manager asks: "Why did we lose money in a record month?"

Some customers saw an advert with a large discount. Others used a code from a friend. For both we know what one new customer cost and how many months such customers stay. A customer earns the company 12 euros a month after food and delivery are paid.

```python
import pandas as pd
d = pd.DataFrame({"new": [1000, 400], "cost": [55, 24], "months": [2.5, 6.7]},
                 index=["discount advert", "friend's code"])
d["earned"] = d["months"] * 12             # 12 euros a month after costs
d["left over"] = d["earned"] - d["cost"]
d["total"] = d["left over"] * d["new"]
print(d)
print("both together:", round(d["total"].sum()), "euros")
```

Each customer from the advert costs 55 euros and brings back only 30. So a record month for the advert is a record loss. Customers who came through a friend cost less, stay longer and leave 56.40 euros each.

To see this, you need to know **who stays, for how long, and what that is worth**. That is the work of **customer analytics**.

All data here is invented. The money examples teach a method, not financial advice.

!def Customer analytics | Using data about what customers do to decide how to win, keep and serve them.

?check | Why did a record month of new customers lose money? | Most came through a channel where they cost more than they brought back | The company counted its new customers wrongly, so there was no record at all | Friends' codes were too expensive | The boxes were sold below the cost of the food | 0 | Each advert customer cost 55 euros and brought back 30.

=== rfm | Recency, frequency, monetary value
A shop's order table has one row for each **order**. Questions about customers need one row for each **customer**. A simple way to make that table uses three columns, called **RFM**:

- **Recency**: how many days since the last order?
- **Frequency**: how many orders?
- **Monetary value**: how much money in total?

```python
import pandas as pd
o = pd.DataFrame({
    "customer": ["Ana", "Ana", "Ana", "Ben", "Cleo", "Cleo", "Dov"],
    "date": pd.to_datetime(["2026-05-02", "2026-06-01", "2026-06-26", "2026-02-10",
                            "2026-01-15", "2026-03-20", "2026-06-29"]),
    "euros": [48, 52, 60, 45, 70, 66, 39]})
today = pd.Timestamp("2026-07-01")
rfm = o.groupby("customer").agg(last=("date", "max"), frequency=("date", "size"),
                                monetary=("euros", "sum"))
rfm.insert(0, "recency", (today - rfm.pop("last")).dt.days)
print(rfm)
```

Ana ordered 5 days ago and has three orders. Ben ordered once, 141 days ago. Dov is new: one order, 2 days ago.

Count recency from one fixed day, the **snapshot date**. If you use the computer's clock, the same code gives different numbers tomorrow.

!def RFM | Recency, frequency and monetary value: how recently, how often and for how much each customer has bought.

!def Snapshot date | The fixed day from which recency is counted back. Later orders are not used.

?check | Two customers each have one order. One ordered 3 days ago, the other 200 days ago. Which column separates them? | Frequency | Monetary value, because the older order must have been smaller | Recency | None of the three | 2 | Only the time since the last order differs.

---
To combine days, orders and euros, turn each into a **score**. Sort the customers, cut them into groups of equal size and number the groups, from 1 for the weakest to 5 for the best. For six customers we use three groups.

With recency, **few days is good**, so the *most* days get score 1.

```anim Scoring six customers from 1 to 3
c = list("ABCDEF"); R = pd.DataFrame([[5, 40, 12, 90, 3, 61]], columns=c, index=["days"]); Q = pd.DataFrame([[9, 2, 4, 1, 12, 7]], columns=c, index=["orders"])
r = pd.DataFrame([[3, 2, 2, 1, 3, 1]], columns=c, index=["R"]); f = pd.DataFrame([[3, 1, 2, 1, 3, 2]], columns=c, index=["F"])
F("Six customers: days since the last order, and number of orders.", P("recency", R), P("frequency", Q))
F("Recency: D and F have waited longest, so they get 1. A and E ordered most recently and get 3.", T("many days = low score"), P("recency", R), O("→"), P("score", r, hl=np.array([[0, 0, 0, 1, 0, 1]], bool), mark=np.array([[1, 0, 0, 0, 1, 0]], bool)))
F("Frequency: more orders are better. D and B have the fewest and get 1.", T("many orders = high score"), P("frequency", Q), O("→"), P("score", f, hl=np.array([[0, 1, 0, 1, 0, 0]], bool), mark=np.array([[1, 0, 0, 0, 1, 0]], bool)))
F("Read the two scores together. A and E are the best customers. D is almost gone.", T("R and F"), P("scores", pd.concat([r, f]), mark=np.array([[1, 0, 0, 0, 1, 0]] * 2, bool)))
F("F is the interesting one: 7 orders, but silent for 61 days. A good customer may be leaving.", T("R = 1, F = 2"), P("scores", pd.concat([r, f]), hl=np.array([[0, 0, 0, 0, 0, 1]] * 2, bool)))
```

In pandas, one line makes a score from 1 to 5 out of a column `s`:

`pd.qcut(s.rank(method="first"), 5, labels=False) + 1`

`rank(method="first")` gives every row its own place, even when values are equal. If you call this line `score`, use `score(-days)` for recency: the minus sign turns the order round.

?check | Why is there a minus sign in `score(-days)`? | Because days can be negative | Because fewer days since the last order should give a higher score | Because `qcut` accepts only negative numbers and makes them positive again later | To turn days into weeks | 1 | Without it, the longest silence would get the best score.

---
Two scores from 1 to 5 give 25 combinations. Join them into a few groups with clear names. Here are 1,000 invented customers over 12 months.

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(15)
n = 1000
rate = rng.gamma(1.2, 0.7, n)                      # orders a month, different for each person
stays = rng.exponential(14, n)                     # months until the person drifts away
rows = [(i, t) for i in range(n) for t in np.cumsum(rng.exponential(1 / rate[i], 60))
        if t < min(stays[i], 12)]
o = pd.DataFrame(rows, columns=["customer", "month"])
o["euros"] = rng.gamma(6, 8, len(o))
t = o.groupby("customer").agg(last=("month", "max"), orders=("month", "size"),
                              euros=("euros", "sum"))
score = lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1
R, F = score(t["last"]), score(t["orders"])        # a later last order = a better score
t["group"] = np.select([(R >= 4) & (F >= 4), R >= 4, F >= 4, R == 3],
                       ["best", "recent, few orders", "slipping away", "middle"], "quiet")
g = t.groupby("group").agg(customers=("euros", "size"), sales=("euros", "sum"))
print((g / g.sum() * 100).round(0).astype(int).add_suffix(" %"))
```

```figure The best 28% of customers bring in more than half of all sales
n = ["best", "slipping away", "quiet", "recent, few orders", "middle"][::-1]; c = [28, 12, 35, 12, 13][::-1]; s = [56, 19, 12, 7, 6][::-1]; y = np.arange(5); fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.barh(y - .2, c, .36, color="#B9BDC7", label="% of customers"); ax.barh(y + .2, s, .36, color="#2F5BD3", label="% of sales")
for i in range(5): ax.text(c[i] + 1, i - .2, c[i], va="center", fontsize=9); ax.text(s[i] + 1, i + .2, s[i], va="center", fontsize=9)
ax.set_yticks(y, n, fontsize=10); ax.set_xticks([]); ax.set_xlim(0, 64); ax.legend(fontsize=9, frameon=False, loc="lower right"); ax.set_title("The best 28% bring in 56% of sales", fontsize=11, loc="left"); ax.spines[["top", "right", "bottom"]].set_visible(False)
```

| Group | What it means | Action to consider |
|---|---|---|
| best | recent and frequent | good service; no discount needed |
| recent, few orders | new or occasional | help them to a second order |
| slipping away | bought often, now silent | ask why, soon |
| quiet | few orders, long ago | low effort, or leave them alone |

Look first at "slipping away": 12% of the customers with 19% of the sales, now silent.

?check | A customer has a high frequency score and a low recency score. What does this mean? | A new customer who has just placed a first order | A good customer who never leaves | A person who buys often but cheaply | A regular buyer who has stopped ordering | 3 | Many orders in the past and a long silence now.

---
A score is useful only if it says something about the **future**. Test it: pretend that today is month 12, make the scores from the past, then see who ordered in the next two months.

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(15)
n = 1000
rate = rng.gamma(1.2, 0.7, n)
stays = rng.exponential(14, n)
rows = [(i, t) for i in range(n) for t in np.cumsum(rng.exponential(1 / rate[i], 60))
        if t < min(stays[i], 14)]
o = pd.DataFrame(rows, columns=["customer", "month"])
o["euros"] = rng.gamma(6, 8, len(o))
past, later = o[o["month"] < 12], o[o["month"] >= 12]     # split by time
t = past.groupby("customer").agg(R=("month", "max"), F=("month", "size"), M=("euros", "sum"))
back = pd.Series(t.index.isin(later["customer"]), index=t.index) * 100
score = lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1
print("% who ordered in the next two months")
table = pd.DataFrame({c: back.groupby(score(t[c])).mean().round(0) for c in t})
print(table.rename_axis("score"))
```

Recency separates people best here: 2% of those with score 1 came back, and 75% of those with score 5. Frequency and money help too, but less.

RFM has limits. A person who buys once a year looks "lost" in month 6. Few orders can mean "new" or "nearly gone". So the next topic follows customers from the month they join.

?check | How do you find out whether an RFM score is useful? | See whether the scores have a bell shape | Compare it with what customers did later | Check that all groups have equal total sales | Add a sixth score | 1 | A score should separate people by what they do next.

---
drill | rfm

=== cohorts | Retention tables
The company has 3,000 active customers, as many as last month. Did 50 leave and 50 join, or 900 leave and 900 join? The total hides the difference.

To see it, group customers by the month of their **first** order. Such a group is a **cohort**. Then count how many of them ordered one month later, two months later, and so on. The number of months since joining is the customer's **age**.

For example, Cleo orders in January and in March. Her cohort is January, and it never changes. Her March order has age 2.

!def Cohort | A group of customers who started in the same period, for example in January 2026.

!def Retention | The share of a cohort that is active at a certain age. At age 0, the month of joining, it is always 100%.

?check | A customer orders in March, May and June. In which row and column does the June order belong? | Cohort June, age 0 | Cohort March, age 2 | Cohort March, age 3 | Cohort May, age 1, because the customer skipped a month | 2 | The first order fixes the cohort: March. June is three months later.

---
Now count **different customers** for each cohort and age, and divide each row by the size of the cohort.

```anim From orders to a retention table
c = pd.DataFrame([[3, 1, 2], [2, 1, "?"]], columns=["age 0", "age 1", "age 2"], index=["January", "February"])
F("Nine orders by five customers. Ana, Ben and Cleo joined in January. Dov and Eli joined in February.", P("joined", pd.DataFrame([[3], [2]], columns=["customers"], index=["January", "February"])))
F("January, one month later: only Ana ordered. Count 1.", T("ordered in February"), P("customers", c.replace({2: "", "?": ""}).assign(**{"age 0": [3, 2], "age 1": [1, ""]}), hl=np.array([[0, 1, 0], [0, 0, 0]], bool)))
F("January, two months later: Ana and Cleo. The count can rise again, because Cleo skipped a month.", T("ordered in March"), P("customers", c.astype(object).assign(**{"age 1": [1, ""], "age 2": [2, ""]}), hl=np.array([[0, 0, 1], [0, 0, 0]], bool)))
F("February, one month later: Dov. Two months later would be April, and April has not happened yet.", T("not known is not zero"), P("customers", c, hl=np.array([[0, 0, 0], [0, 1, 1]], bool)))
F("Divide each row by its own age 0. The unknown cell stays empty.", T("row / age 0"), P("retention %", pd.DataFrame([[100, 33, 67], [100, 50, "?"]], columns=["age 0", "age 1", "age 2"], index=["January", "February"]), mark=np.array([[0, 1, 1], [0, 1, 0]], bool)))
```

```python
import pandas as pd
o = pd.DataFrame({
    "customer": ["Ana", "Ana", "Ana", "Ben", "Cleo", "Cleo", "Dov", "Dov", "Eli"],
    "month": pd.PeriodIndex(["2026-01", "2026-02", "2026-03", "2026-01", "2026-01",
                             "2026-03", "2026-02", "2026-03", "2026-02"], freq="M")})
o["cohort"] = o.groupby("customer")["month"].transform("min")
o["age"] = (o["month"] - o["cohort"]).apply(lambda gap: gap.n)
counts = o.pivot_table(index="cohort", columns="age", values="customer", aggfunc="nunique")
print(counts)
print((counts.div(counts[0], axis=0) * 100).round(0))
```

`transform("min")` writes each customer's first month on all of that customer's rows. `nunique` counts different people: a customer with four orders in one month is still one customer.

`NaN` marks a cell with no orders. Here it is the future. If the month is over and nobody ordered, the cell must be **0**. Fill in those zeros, but never the future.

?check | The cell for "June cohort, age 3" is empty, and today is 1 August. What is right? | Leave it empty, since age 3 is in the future | Fill it with 0, because no customer of that cohort has ordered at that age so far | Copy the value from age 2 | Remove the June cohort | 0 | June plus three months is September. A zero would say that everybody left.

---
A retention table can be read in three directions.

```figure One cohort is different: April
c = np.array([[200, 110, 84, 72, 66, 62], [220, 123, 97, 82, 75, np.nan], [210, 116, 88, 76, np.nan, np.nan], [480, 168, 96, np.nan, np.nan, np.nan], [230, 131, np.nan, np.nan, np.nan, np.nan], [240, np.nan, np.nan, np.nan, np.nan, np.nan]]); p = c / c[:, :1] * 100
from matplotlib.colors import LinearSegmentedColormap as L
fig, ax = plt.subplots(figsize=(5.6, 3.7)); ax.imshow(np.where(np.arange(6) == 0, np.nan, p), cmap=L.from_list("b", ["#EAF0FF", "#2F5BD3"]), vmin=15, vmax=65, aspect="auto")
for i in range(6):
    for j in range(6):
        if p[i, j] == p[i, j]: ax.text(j, i, f"{p[i, j]:.0f}", ha="center", va="center", fontsize=10.5, color="white" if j and p[i, j] > 43 else "#16171B")
ax.add_patch(plt.Rectangle((.52, 2.52), 1.96, .96, fill=False, ec="#B42318", lw=2.4)); ax.set_xticks(range(6)); ax.set_yticks(range(6), [f"{m} ({int(k)})" for m, k in zip(["Jan", "Feb", "Mar", "Apr", "May", "Jun"], c[:, 0])]); ax.tick_params(length=0, labelsize=9.5)
ax.set_xlabel("months since the first order", fontsize=9.5); ax.set_title("% still ordering: the big April cohort left fast", fontsize=11, loc="left"); ax.spines[:].set_visible(False)
```

- **Along a row**, you see one cohort grow older. January goes from 100% to 55%, 42%, 36%, 33% and 31%. The loss slows down.
- **Down a column**, you compare cohorts at the **same age**. At age 1 most cohorts keep 55% to 57%, but April keeps only 35%.
- **Along a diagonal**, you see one calendar month. If every cohort drops in August, the reason is probably August, not the cohorts.

In April the company ran a large discount campaign. Sign-ups more than doubled, and the new people left quickly. This does not prove that the discount is the reason.

?check | You want to know whether the newest customers are better than older ones. How do you read the table? | Along one row, from left to right | Compare the last known cell of each row, since those are the newest ones | Add up all the cells | Down one column, at the same age | 3 | Cohorts are comparable only at the same age.

---
Managers like one number: "What is our retention after one month?" Add up the customers of all cohorts and then divide, as with every rate (lesson 12). But only cohorts that have **reached** that age may count.

```python
import numpy as np
import pandas as pd
x = np.nan
c = pd.DataFrame([[200, 110, 84, 72], [220, 123, 97, 82], [210, 116, 88, 76],
                  [480, 168, 96, x], [230, 131, x, x], [240, x, x, x]],
                 index=["Jan", "Feb", "Mar", "Apr", "May", "Jun"])
for age in [1, 2, 3]:
    seen = c[c[age].notna()]
    right = seen[age].sum() / seen[0].sum() * 100
    wrong = c[age].sum() / c[0].sum() * 100
    print(f"age {age}: {right:.1f}%   (with cohorts that are too young: {wrong:.1f}%)")
print("mean of the five rates at age 1:", round((c[1] / c[0]).mean() * 100, 1), "%")
```

June has no age 1 yet. If its 240 customers stay in the total, retention looks lower than it is.

From age 2 to age 3 the number rises from 32.9% to 36.5%. Nobody came back. Age 2 includes the weak April cohort and age 3 does not. **When the cohorts in the average change, the average can move although no cohort does.**

You can also count euros. If 60 of 100 customers are left and they pay 4,200 of the earlier 5,000 euros, the company kept 60% of its customers but 84% of its sales. Report both.

?check | Which customers belong in the denominator of the "retention at age 3" number? | Everybody who ordered during the last three months | All customers of the company | Only the customers who are still active today, because the others are gone | Only cohorts that are at least three months old | 3 | A younger cohort has not reached age 3, so it may not count.

---
drill | cohorts

=== churn | When do customers leave?
A customer who leaves is said to **churn**. When has a customer left? It depends on the business.

- **With a contract**, such as a phone plan, the customer cancels. The date is known.
- **Without a contract**, such as in a shop, the customer is only silent. You must choose a limit: "no order for 45 days means churned".

Choose the limit from old data: of all customers who had been silent for this long, how many came back?

```python
import numpy as np
rng = np.random.default_rng(4)
pauses = rng.gamma(1.5, 10, 6000)      # days of silence, for people who did come back
gone = 500                             # people who never ordered again
for days in [14, 30, 45, 60, 90]:
    back = (pauses >= days).sum()
    print(f"silent for {days} days: {back / (back + gone) * 100:3.0f}% came back later")
```

After 14 days most people still come back. After 60 days almost nobody does, but by then it is late to act. Here 45 days is a reasonable limit: one in four still comes back. Write this rule next to every churn rate.

!def Churn | Losing a customer: a cancellation or, without a contract, a silence longer than a limit that you choose.

?check | A shop calls everybody "churned" after 14 days without an order. What goes wrong? | The shop will act too late to save anyone | Many people with a normal pause are counted as lost | Nothing, because the limit in such a rule has no effect on the churn rate | New customers cannot be counted | 1 | In the example, most people who were silent for 14 days came back.

---
For one month:

**churn rate** = customers lost during the month ÷ customers at the start of the month

Count only people who were there **at the start**. If 160 of 2,000 customers leave, the churn rate is 160 ÷ 2,000 = 8%. In the same month 500 people join, and 90 of these leave at once. Mixed together, that is 250 ÷ 2,500 = 10%. But old customers leave at 8% and new ones at 18%, so report the two apart.

Do not multiply a monthly rate by 12. After two months 92% of 92% remain, and so on. After a year 0.92¹² = 36.8% remain. The yearly churn is 63.2%, not 96%.

?check | Monthly churn stays at 5%. How many of today's customers are left after 12 months? | 0.95 multiplied by itself 12 times, about 54% | 40%, because 12 times 5% is 60% and the rest must still be there | 95% | 5% | 0 | The shares that stay multiply: 0.95¹² = 0.54.

---
How long do customers stay? It is tempting to average the months of everybody who has left. But that ignores the customers who are **still here**, and they stay longest.

An active customer in month 4 will stay **at least** 4 months. Such a case is called **censored**. We must neither throw it away nor count it as a loss. So ask a smaller question for each month: of the customers we could watch, how many left? Then multiply the shares that stayed.

```anim A survival curve from ten customers
i = ["month 1", "month 2", "month 3", "month 4"]; w = [10, 8, 6, 4]; l = [2, 1, 1, 1]; s = [.8, .7, .583, .4375]
m = lambda r, k: np.array([[x == r for _ in range(k)] for x in range(4)], bool)
F("Ten customers. Five left, in months 1, 1, 2, 3 and 4. Five are still active, after 2, 3, 4, 4 and 4 months.", P("months", [1, 1, 2, 3, 4], hl=np.ones(5, bool)), P("still active", [2, 3, 4, 4, 4]))
F("Month 1: all ten were there and two left. 8 of 10 stayed: 0.8.", T("1 - 2/10"), P("each month", pd.DataFrame({"watched": w, "left": l}, index=i), hl=m(0, 2)), O("→"), P("still here", 0.8, mark=True))
F("Month 2: eight were there and one left. 7 of 8 stayed. Multiply: 0.8 × 7/8 = 0.7.", T("0.8 * (1 - 1/8)"), P("each month", pd.DataFrame({"watched": w, "left": l}, index=i), hl=m(1, 2)), O("→"), P("still here", 0.7, mark=True))
F("Month 3: only six. One left in month 2, and one active customer has not lived through month 3 yet. 0.7 × 5/6 = 0.583.", T("0.7 * (1 - 1/6)"), P("each month", pd.DataFrame({"watched": w, "left": l}, index=i), hl=m(2, 2)), O("→"), P("still here", 0.583, mark=True))
F("Month 4: four were there and one left. 0.583 × 3/4 = 0.4375. This list is the survival curve.", T("0.583 * (1 - 1/4)"), P("curve", pd.DataFrame({"watched": w, "left": l, "still here": s}, index=i), mark=np.array([[0, 0, 1]] * 4, bool)))
```

```python
import pandas as pd
d = pd.DataFrame({"months": [1, 1, 2, 3, 4, 2, 3, 4, 4, 4], "left": [True] * 5 + [False] * 5})
print("average stay of those who left:", d.loc[d["left"], "months"].mean(), "months")
alive = 1.0
for m in range(1, 5):
    watched = (d["months"] >= m).sum()
    lost = ((d["months"] == m) & d["left"]).sum()
    alive *= 1 - lost / watched
    print(f"month {m}: watched {watched:2}, left {lost}, still here {alive:.1%}")
```

People who left stayed 2.2 months on average, but the curve shows that about 44% of all customers are still there after 4 months. Lesson 16 uses the same method for patients: Kaplan-Meier.

!def Survival curve | The share of customers who are still there after each month, built month by month from the customers who could be watched.

!def Censored | A case whose end has not been seen yet. An active customer's stay is at least as long as it is today.

?check | Why is the average stay of customers who **have left** a bad guide to how long customers stay? | It is measured in months instead of days | People who leave are often not honest about their reasons for it | It leaves out the customers who are still here, who stay longest | It counts new customers twice | 2 | This average ignores the active customers.

---
The **hazard** shows how dangerous each month is: of those who reached it, what share left in it?

```figure Most customers leave early, so help them early
h = np.array([30, 20, 14, 10, 8, 7, 6, 5, 5, 5, 5, 5]); s = np.r_[100, 100 * np.cumprod(1 - h / 100)]; fig, ax = plt.subplots(2, 1, figsize=(5.4, 4.7), sharex=True)
ax[0].plot(range(13), s, color="#2F5BD3", lw=2.2, marker="o", ms=4); ax[0].set_ylim(0, 108); ax[0].set_title("Half of the customers are gone after 3 months", fontsize=11, loc="left"); ax[0].set_ylabel("still here (%)", fontsize=9.5)
ax[0].plot([0, 3], [50, 50], color="#8A92A6", ls=":", lw=1.4); ax[0].text(3.2, 52, f"{s[3]:.0f}%", fontsize=9.5); ax[0].text(12, s[12] + 6, f"{s[12]:.0f}%", fontsize=9.5, ha="center")
ax[1].bar(range(1, 13), h, color=["#B42318"] * 3 + ["#B9BDC7"] * 9, width=.7); ax[1].set_title("Hazard: the first months are the dangerous ones", fontsize=11, loc="left"); ax[1].set_ylabel("left this month (%)", fontsize=9.5); ax[1].set_xlabel("month since joining", fontsize=9.5); ax[1].set_xticks(range(0, 13, 2))
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
```

This tells you **when** to act. In the chart, 30% leave in month 1 and only 5% in month 8. So help people in their first weeks. If the hazard jumps later, look for an event, such as the first full price.

A falling hazard looks like "customers become more loyal with time". It may also be a **sorting effect**. Here half of the people are only trying the service, and nobody's own risk ever changes:

```python
import numpy as np
rng = np.random.default_rng(6)
n = 20_000
trying = rng.random(n) < 0.5
risk = np.where(trying, 0.40, 0.05)       # each person's risk is the same in every month
stay = rng.geometric(risk)                # the month in which the person leaves
for m in [1, 2, 3, 4, 6, 8]:
    here = stay >= m
    print(f"month {m}: {(stay[here] == m).mean():5.1%} leave, "
          f"{trying[here].mean():3.0%} of those left are only trying")
```

The hazard falls from 22.8% to 6.4%, only because the risky people leave first.

!def Hazard | Of the customers who reached a certain month, the share who leave in that month.

?check | The hazard falls from 23% to 6% over eight months. What can you conclude? | Each customer becomes more loyal with time | The data must be wrong, since the risk of leaving can only grow with time | Prices have fallen | Either people become more loyal, or the risky ones have already left | 3 | The hazard alone cannot separate the two.

---
drill | churn

=== clv | What is a customer worth?
**Customer lifetime value**, or **CLV**, is the money a customer brings during the whole relationship. Three rules keep it honest:

1. Use **margin**, not sales. Food, packing and delivery cost most of the price.
2. Say where you start counting: at joining, or today.
3. It is an **average for a group**, not a fact about one person.

If the same share of customers leaves every month, the average stay is 1 ÷ churn months. So

CLV = monthly margin ÷ monthly churn

A customer takes two boxes a month at 30 euros each, and a box costs the company 24 euros. The margin is 2 × 6 = 12 euros a month. At 20% churn the average stay is 5 months, so the CLV is 12 ÷ 0.20 = **60 euros**. At 10% churn it is 120 euros: half the churn, twice the value.

With sales instead of margin, the first answer would be 60 ÷ 0.20 = 300 euros, far too much.

!def Margin (contribution margin) | What is left from a sale after its own costs, such as food, packing and delivery.

!def CLV | Customer lifetime value: the expected margin from a customer during the whole relationship.

?check | A customer pays 50 euros a month. Serving costs 40 euros, and monthly churn is 10%. What is the simple CLV? | 500 euros | 100 euros | 10 euros | 400 euros, the monthly cost of 40 euros divided by the churn of 0.10 | 1 | Margin is 50 − 40 = 10 euros. Divided by 0.10, that is 100 euros.

---
Money next year is worth less than money today. **Discounting** corrects for this. With a rate of 1% a month, 12 euros in one month count as 12 / 1.01 today, and 12 euros in two months as 12 / 1.01².

```anim Value month by month
i = ["month 0", "month 1", "month 2", "month 3"]; s = np.array([1, .8, .64, .512]); d = 1.01 ** -np.arange(4); v = 12 * s * d
F("A customer brings 12 euros of margin each month. 80% of customers stay from one month to the next.", P("margin", 12), P("retention", 0.8))
F("Chance to be still here: 1, then 0.8, then 0.8 × 0.8, and so on.", T("0.8 ** month"), P("still here", pd.DataFrame({"share": s}, index=i), hl=np.ones((4, 1), bool)))
F("Multiply by the margin: this is the money we can expect in each month.", T("12 * share"), P("expected", pd.DataFrame({"share": s, "euros": (12 * s).round(2)}, index=i), hl=np.array([[0, 1]] * 4, bool)))
F("Discount: divide by 1.01 once for every month of waiting.", T("euros / 1.01 ** month"), P("today's value", pd.DataFrame({"euros": (12 * s).round(2), "today": v.round(2)}, index=i), hl=np.array([[0, 1]] * 4, bool)))
F("Add up. Four months give 35.00 euros. All later months together add 22.71 more, so the CLV is 57.71.", T("sum of all months"), P("4 months", round(v.sum(), 2)), O("→"), P("CLV", 57.71, mark=True))
```

If retention r and the monthly rate d never change, the endless sum has a short formula: CLV = margin × (1 + d) / (1 + d − r). The first payment is today, in full.

```python
margin, r, d = 12, 0.80, 0.01
total = sum(margin * r ** t / (1 + d) ** t for t in range(200))
print("adding up 200 months:", round(total, 2))
print("formula:             ", round(margin * (1 + d) / (1 + d - r), 2))
print("without discounting: ", round(margin / (1 - r), 2))
print("discounting, r = 0.98:", round(margin * (1 + d) / (1 + d - 0.98), 2),
      "instead of", round(margin / (1 - 0.98), 2))
```

For customers who leave quickly, discounting hardly matters: 57.71 or 60 euros. For customers who stay for years, it takes away a third. Your finance team knows which rate to use.

!def Discounting | Reducing future money to its value today: divide by (1 + d) once for each month of waiting, where d is the monthly rate.

?check | When does discounting change the CLV most? | When customers stay for a long time | When the margin is small | When customers leave after a month or two, because each payment matters more | It always changes it by the same percentage | 0 | Later payments are discounted more.

---
The formula assumes the same churn in every month. But many leave early and few leave later. So which churn do you put in?

```python
import numpy as np
margin, d = 12, 0.01
hazard = np.array([.30, .20, .14, .10, .08, .07, .06] + [.05] * 17)     # months 1 to 24
here = np.r_[1, np.cumprod(1 - hazard)][:24]            # share still here at each payment
value = margin * here / (1 + d) ** np.arange(24)
print("from the curve, 24 months:", round(value.sum(), 1))
short = lambda churn: margin * (1 + d) / (d + churn)
print("formula with the churn of month 1:", round(short(0.30), 1))
print("formula with the churn of month 12:", round(short(0.05), 1))
print("customers paying in month 24:", round(here[-1] * 100), "%")
```

The curve says about 89 euros in two years. The formula says 39 with the first month's churn and 202 with the later one. Both are far off.

So use the **survival curve** when you have one, and stop at a **horizon**: a number of months that your data really covers. Write it next to the result: "89 euros in 24 months".

---
The **customer acquisition cost** (**CAC**) is all sales and marketing cost of a channel ÷ the new customers it brought. Three questions follow:

- **CLV ÷ CAC**: below 1, each customer loses money. Many companies want about 3, to pay for offices and staff as well.
- **Payback**: after how many months has the margin paid back the CAC?
- **The next customer**: what does *one more* cost?

```figure When does each channel pay back its cost?
m = np.arange(0, 13); fig, ax = plt.subplots(figsize=(5.6, 3.8))
for n, r, k, c in [("friend's code", .85, 24, "#1F8A4F"), ("search advert", .80, 40, "#2F5BD3"), ("discount advert", .60, 55, "#B42318")]:
    y = np.r_[0, np.cumsum(12 * r ** np.arange(12))] - k; ax.plot(m, y, color=c, lw=2.2); ax.text(12.25, y[-1], f"{n}\n(cost {k})", color=c, fontsize=9.5, va="center")
    if y[-1] > 0: j = np.argmax(y >= 0); ax.scatter(j, y[j], s=48, color=c, zorder=3); ax.text(j + (.25 if k == 40 else -.2), y[j] + (-8 if k == 40 else 5), f"month {j}", ha="left" if k == 40 else "right", fontsize=9.5, color=c)
ax.axhline(0, color="#16171B", lw=1); ax.set_xlim(0, 12); ax.set_xlabel("months of payments", fontsize=9.5); ax.set_ylabel("margin minus cost (euros)", fontsize=9.5); ax.set_title("The discount advert never pays back", fontsize=11, loc="left"); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
```

The first euros of a budget win the easy customers. Later euros reach people who hesitate.

```python
import pandas as pd
clv = 75
b = pd.DataFrame({"budget": [10_000, 20_000, 30_000], "customers": [200, 320, 390]})
b["average CAC"] = (b["budget"] / b["customers"]).round(1)
b["next CAC"] = (b["budget"].diff() / b["customers"].diff()).fillna(b["average CAC"]).round(1)
b["profit"] = b["customers"] * clv - b["budget"]
print(b.to_string(index=False))
```

At 20,000 euros the average CAC is 62.50 euros, below the CLV of 75. But the second 10,000 euros won only 120 customers, at 83.30 euros each, so each of them loses money. The smallest budget earns the most. **Compare CLV with the cost of the next customer, not of the average one.**

!def CAC | Customer acquisition cost: the sales and marketing cost of a channel ÷ the new customers it brought.

?check | CLV is 90 euros and the average CAC is 60. An extra 10,000 euros would win 100 more customers. Should you spend it? | Yes, since 90 is more than 60 | No, because each extra customer would cost 100 euros | Yes, because the ratio is 1.5, and any ratio above 1 means more profit | It cannot be calculated | 1 | 10,000 ÷ 100 = 100 euros for each extra customer, more than 90.

---
drill | clv

=== segments | Groups that lead to action
RFM groups come from your own rules. A computer can also look for groups of similar customers. This is **clustering**, and the best-known method is **k-means**. You choose the number of groups, k. Then it repeats two steps:

1. **Assign**: give each customer to the nearest centre.
2. **Update**: move each centre to the mean of its customers.

It stops when nothing changes.

```anim k-means with six customers and two groups
x = np.array([1, 2, 4, 9, 11, 12]); a = np.array([1, 1, 0, 0, 0, 0], bool); b = np.array([1, 1, 1, 0, 0, 0], bool)
F("Orders in a year for six customers. We ask for two groups and start with centres at 1 and 4.", T("k = 2"), P("orders", x), P("centres", [1, 4]))
F("Assign: 1 and 2 are nearest to centre 1. The other four are nearest to centre 4.", T("nearest centre"), P("orders", x, hl=a, mark=~a), P("centres", [1, 4]))
F("Update: the mean of 1 and 2 is 1.5. The mean of 4, 9, 11 and 12 is 9.", T("mean of each group"), P("orders", x, hl=a, mark=~a), O("→"), P("centres", [1.5, 9]))
F("Assign again: 4 is now nearer to 1.5 than to 9, so it changes group.", T("4 - 1.5 = 2.5,  9 - 4 = 5"), P("orders", x, hl=b, mark=~b), P("centres", [1.5, 9]))
F("Update again: 2.33 and 10.67. Nobody changes group any more, so we stop.", T("done"), P("orders", x, hl=b, mark=~b), O("→"), P("centres", [2.33, 10.67]))
```

```python
import numpy as np
x = np.array([1, 2, 4, 9, 11, 12])
centres = np.array([1.0, 4.0])
for step in range(1, 5):
    group = np.abs(x[:, None] - centres).argmin(axis=1)
    new = np.array([x[group == g].mean() for g in range(2)])
    print(f"step {step}: groups {group}, centres {new.round(2)}")
    if np.allclose(new, centres): break
    centres = new
```

A bad start can end in a bad result. In scikit-learn, `n_init=10` tries ten random starts and keeps the best.

!def Clustering | Finding groups of similar rows without knowing the right groups in advance.

?check | The centres are 3 and 10. To which group does a customer with 6 orders go? | To the group with centre 10, because the group of large values takes unclear cases | To both groups | To a new third group | To the group with centre 3 | 3 | The distance to 3 is 3, and the distance to 10 is 4.

---
"Nearest" means distance, and distance depends on **units**. Basket sizes differ by tens of euros, while orders a month differ by one or two. Without scaling, euros decide nearly everything. So **standardise** each column first: subtract the mean and divide by the standard deviation.

Here we build three kinds of customer ourselves. Does k-means find them?

```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(7)
def kind(n, orders, basket, deal):         # deal = share of orders bought with a discount
    return np.column_stack([rng.normal(orders, .6, n), rng.normal(basket, 9, n),
                            rng.normal(deal, .09, n)])
X = np.vstack([kind(120, 4, 70, .15), kind(90, 1.6, 85, .10), kind(90, 1.8, 45, .70)])
true = np.repeat(["regular", "big basket", "deal hunter"], [120, 90, 90])
for name, data in [("raw units", X), ("standardised", StandardScaler().fit_transform(X))]:
    found = KMeans(3, n_init=10, random_state=0).fit_predict(data)
    print(name)
    print(pd.crosstab(true, found, rownames=["true kind"], colnames=["group"]))
```

In raw units 62 of the 300 customers land in the wrong group, among them 36 regulars. With standardised columns it is 3. The numbers 0, 1 and 2 are only labels, without an order.

If a column has a few very large values, take its logarithm first, or those customers will form a "group" of their own.

?check | Why do we standardise columns before k-means? | To make the groups the same size | So that no column decides the distance only because of its units | To remove customers with unusual values, so that they cannot disturb the others | Because k-means accepts only whole numbers | 1 | Otherwise a column with a large spread, such as euros, outweighs all others.

---
**How many groups?** Two numbers help:

- **Inertia**: the sum of squared distances to the centres. It always falls when k grows, so look for the point where the gain becomes small, the "elbow".
- **Silhouette**: for each customer, compare the distance to their own group with the distance to the next nearest one. It runs from −1 to 1, and higher means clearer groups.

```figure Both measures point to three groups
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
rng = np.random.default_rng(7); kind = lambda n, o, b, d: np.column_stack([rng.normal(o, .6, n), rng.normal(b, 9, n), rng.normal(d, .09, n)])
Z = StandardScaler().fit_transform(np.vstack([kind(120, 4, 70, .15), kind(90, 1.6, 85, .10), kind(90, 1.8, 45, .70)])); k = range(2, 8); f = [KMeans(j, n_init=10, random_state=0).fit(Z) for j in k]
fig, ax = plt.subplots(2, 1, figsize=(5.2, 4.6), sharex=True); I = [m.inertia_ for m in f]; S = [silhouette_score(Z, m.labels_) for m in f]
for a, y, t in zip(ax, [I, S], ["Inertia: the gain is small after 3", "Silhouette: highest at 3"]): a.plot(k, y, color="#8A92A6", lw=2, marker="o", ms=5); a.scatter(3, y[1], s=80, color="#2F5BD3", zorder=3); a.set_title(t, fontsize=11, loc="left"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylim(0, 420); ax[1].set_ylim(0, .72); ax[1].set_xlabel("number of groups (k)", fontsize=9.5); fig.tight_layout()
```

Real customers rarely form such clean groups, and k-means always returns k groups, even when there are none. So also ask:

- **Are they stable?** Fit on each half of the customers. Do both results put the same people together? If not, the groups are drawn by chance.
- **Are they useful?** Would you treat them differently? Five groups with the same action are one group.

!def Silhouette | How well rows fit their own group compared with the next nearest one, from −1 to 1.

?check | Inertia is lower with 8 groups than with 3. Does this show that 8 is better? | No, inertia falls with more groups in any data | Yes, the lowest inertia is the best result | Yes, but only when the columns were standardised and all groups have the same size | No, inertia must be exactly zero | 0 | With more centres, the nearest one is closer. Look for the point where the gain becomes small.

---
A segment needs a **profile**, a **name** and an **action**. For the profile, print a typical value of each column in the original units.

```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(7)
def kind(n, orders, basket, deal):
    return np.column_stack([rng.normal(orders, .6, n), rng.normal(basket, 9, n),
                            rng.normal(deal, .09, n)])
X = np.vstack([kind(120, 4, 70, .15), kind(90, 1.6, 85, .10), kind(90, 1.8, 45, .70)])
df = pd.DataFrame(X, columns=["orders", "basket", "deal"])
Z = StandardScaler().fit_transform(df)
df["group"] = KMeans(3, n_init=10, random_state=0).fit_predict(Z)
p = df.groupby("group").median().round(2)
p["customers"] = df.groupby("group").size()
p["name"] = np.select([p["deal"] > 0.4, p["orders"] > 3], ["deal hunters", "regulars"],
                      "big baskets")
print(p.sort_values("orders", ascending=False).to_string(index=False))
```

| Segment | Possible action |
|---|---|
| regulars: 4 orders a month, few discounts | protect the service; do not offer discounts they do not need |
| big baskets: large but rare orders | offer a reminder or a fixed day |
| deal hunters: 7 of 10 orders with a discount | check that a discounted order still earns money |

Name what people **do**. "Large baskets" can be checked. "Rich families" is a guess, and it may be unfair. Repeat the analysis after some months, because people move between groups.

---
The company can predict who is likely to churn. Should it send a voucher to the customers with the **highest risk**? The useful question is not "who will leave?" but "**whose decision will the voucher change?**"

Some people stay anyway, and the voucher is a gift. Some leave anyway, and it is wasted. The extra share who stay **because of** the voucher is called **uplift**. You cannot see it for one person, who either gets the voucher or does not. For a group you can measure it with a random test, as in lesson 7: half of each group gets it.

```python
import numpy as np
import pandas as pd
t = pd.DataFrame({"stayed, no voucher": [1840, 1240, 300],
                  "stayed, voucher": [1842, 1400, 316]},
                 index=["low risk", "middle risk", "high risk"])
n, value, voucher = 2000, 150, 6      # people in each half, worth if one stays, cost each
a, b = t["stayed, no voucher"] / n, t["stayed, voucher"] / n
t["uplift, points"] = ((b - a) * 100).round(1)
t["± 95%"] = (1.96 * np.sqrt(a * (1 - a) / n + b * (1 - b) / n) * 100).round(1)
t["gain each"] = ((b - a) * value - voucher).round(2)
print(t.T)
```

A customer who stays is worth 150 euros here, and a voucher costs 6. In the **middle** group 8 points more people stay, a gain of 6 euros for each voucher after its cost. In the low-risk group nearly everybody stays anyway. In the high-risk group most people leave anyway, and each voucher loses 4.80 euros.

The uplift is an estimate, so give its margin: 8 points, plus or minus 2.9. And decide on the groups **before** the test. If you search through many small groups afterwards, some will look good by chance (lesson 20).

!def Uplift | The change that an action causes: the rate with the offer minus the rate without it, in a random test.

?check | A model finds customers with a 90% risk of leaving. Should they all get a voucher? | Yes, because the highest risk always means the highest gain | Yes, because only people who are likely to leave can be influenced by a voucher | No, vouchers never work | Not before a test shows that the voucher changes what they do | 3 | High risk is not the same as easy to change.

---
drill | segments

=== mistakes | Mistakes to watch for
- **Counting new customers only.** Ask how long they stay and what they cost.
- **Using today's clock for recency.** Fix a snapshot date.
- **Giving many silent days a high recency score.** Few days is good.
- **Writing 0 for months that have not happened.** Leave them empty.
- **Keeping young cohorts in the denominator.** Count only cohorts that reached the age.
- **Multiplying monthly churn by 12.** Multiply the shares that stay.
- **Calculating CLV from sales.** Use margin.
- **Comparing CLV with the average CAC.** The next customer costs more.
- **Running k-means on raw units.** Standardise first.
- **Believing that every cluster is real.** Check stability and use.
- **Giving offers to the highest risk.** Give them where a test shows uplift.

=== summary | Summary
| Idea | Remember |
|---|---|
| RFM | days since last order, number of orders, total money, on a snapshot date |
| cohort | customers with the same first month |
| retention table | row = one cohort, column = same age, diagonal = one calendar month |
| joined retention | sum ÷ sum, only cohorts that reached the age |
| churn rate | lost ÷ customers at the start; kept after a year = (1 − churn)¹² |
| survival curve | multiply (1 − left ÷ watched); active customers count while seen |
| hazard | share who leave this month, of those still here |
| simple CLV | margin ÷ churn |
| discounted CLV | margin × (1 + d) / (1 + d − r), or sum over the curve to a horizon |
| CAC | compare CLV with the cost of the next customer; look at payback |
| k-means | assign, update, repeat; standardise; check k, stability and use |
| uplift | rate with the offer − rate without it, from a random test |

**Interview questions.** *How do you define churn for a shop without contracts?* I look at past pauses, choose the length after which few people come back, and write the rule down. *How do you choose k?* I compare the elbow and the silhouette, check that the groups are stable, and keep only groups that lead to different actions. *Whom do you send a retention offer to?* The people whose behaviour it changes, which I measure with a random test.

=== exam | Customer analytics exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a retention report for a meal-box company
The company wants to know whether its customers stay and which channels are worth their cost. Write these functions with pandas. `orders` is a DataFrame with the columns `customer`, `date` (timestamps) and `euros`, one row for each order, in any order.

1. `rfm(orders, today)`: a DataFrame with the customers in the index, sorted by name, and the columns `recency` (whole days from the last order to `today`), `frequency` (number of orders) and `monetary` (sum of euros, rounded to 2). Ignore orders after the timestamp `today`. A customer with only such orders does not appear.
2. `retention(orders)`: a DataFrame. The index holds the cohorts as text such as `"2026-01"`, oldest first. The columns are the ages 0, 1, 2 and so on, up to the last age of the oldest cohort. Each value is the share of the cohort's customers who ordered at that age, rounded to 3. The data ends with the month of the latest order. A month up to that end without any order from the cohort is `0.0`. A later month is `NaN`.
3. `survival(months, left)`: `months` lists how many months each customer has been seen. `left` is `True` if the customer left in that last month, `False` if still active. Return a list of tuples `(month, watched, lost, share)` for every month from 1 to the largest in `months`. `watched` counts customers with at least that many months. `share` is the survival curve, rounded to 3; do not round between the months.
4. `channels(table, rate, horizon)`: `table` has channel names as index and the columns `margin`, `retention` (the share that stays each month) and `cac`. Return a list of tuples `(channel, value, ratio, payback)`. `value` is the CLV over exactly `horizon` monthly payments, discounted with the monthly `rate`; the first payment is today, in full. `ratio` is the unrounded value ÷ CAC. Round both to 2. `payback` is the number of payments after which the discounted margin, added up, is at least the CAC, or `None` if the horizon is too short. Sort by the unrounded ratio, highest first; ties by name.
5. `headline(orders, age)`: join the cohorts that have reached this age: customers who ordered at that age ÷ customers in those cohorts, from the counts. Then name the cohorts with the highest and the lowest value in the `retention` table; in a tie, the older one. For example `"Month 1 retention is 43%: best 2026-01 (67%), worst 2026-02 (25%)"`, without decimals. If no cohort has reached the age, return `"No cohort has reached month 5 yet"`.

project | retentionreport
