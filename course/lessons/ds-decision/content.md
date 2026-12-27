=== why | The most likely future is not enough
A private clinic wants to open in a new town. It can open a **large** clinic, open a **small** one, or do **nothing**. Demand is uncertain. The team estimates the profit over five years, in thousands of euros:

| | low demand | medium demand | high demand |
|---|---|---|---|
| probability | 30% | 40% | 30% |
| large clinic | −120 | 40 | 260 |
| small clinic | −20 | 60 | 90 |
| do nothing | 0 | 0 | 0 |

The manager says: "Medium demand is the most likely, and there the small clinic earns more. So we open the small one." An analyst uses all three columns.

```python
import pandas as pd
pay = pd.DataFrame({"low": [-120, -20, 0], "medium": [40, 60, 0], "high": [260, 90, 0]},
                   index=["large", "small", "nothing"])
prob = pd.Series({"low": 0.3, "medium": 0.4, "high": 0.3})

likely = prob.idxmax()
print("most likely state:", likely, "-> best option there:", pay[likely].idxmax())
print("average over all states:")
print((pay * prob).sum(axis=1).round(1).to_string())
```

On average, the large clinic is worth 58 and the small one 45. The manager forgot how much the large clinic wins when demand is high.

But the large clinic can also lose 120. Can the company survive that? Could it start small and grow later? What is a survey worth? This lesson answers these questions. All numbers are invented. The lesson teaches methods; it does not give financial or medical advice.

!def Decision science | Methods for choosing between options when the result is uncertain.

?check | Why was the manager's reasoning weak? | The manager picked the wrong most likely state | It used one state only and ignored the other two | The payoffs of the small clinic were added up wrongly | Small clinics never earn enough money | 1 | Low and high demand together have a probability of 60%. A choice should take them into account.

=== value | Options, states and payoffs
Every decision under uncertainty has the same three parts:

- **Options**: what you can choose. Always include "do nothing" or "continue as now".
- **States**: what may happen that you do not control. They do not overlap and cover everything, so their probabilities add up to 1.
- **Payoffs**: what you get for each option in each state.

Together they form a **payoff table**, like the one on the first page. It contains only what **differs between the options from now on**. If the company has already paid 15,000 euros to an architect, that money is a **sunk cost** and does not belong in the table.

Take probabilities from past data if you can: how did earlier openings go? If there is little data, ask several people who know the field, separately.

!def Payoff table | A table with one row for each option and one column for each state. Each cell gives the result of that option in that state.

!def Sunk cost | Money or time that is already spent and that no option can bring back. It should not influence the choice.

?check | A company has spent 80,000 euros on software that does not work well. Should it continue? What do you do with the 80,000? | Subtract it only from the option "stop" | Divide it equally between all of the options | Leave it out | Count it as a reason to continue | 2 | It is spent whatever happens.

---
The clinic has one more offer: an old building in the same town. Can you remove an option before you use any probability?

An option is **dominated** if another option is at least as good in every state and better in at least one. You never need it, whatever the probabilities are.

Two simple rules also use no probabilities:

- **Maximin**, the careful rule: take the option whose worst result is the best.
- **Maximax**, the hopeful rule: take the option whose best result is the highest.

```python
import pandas as pd
pay = pd.DataFrame({"low": [-120, -20, -60, 0], "medium": [40, 60, 35, 0], "high": [260, 90, 80, 0]},
                   index=["large", "small", "old building", "nothing"])

for a in pay.index:
    for b in pay.index:
        if (pay.loc[b] >= pay.loc[a]).all() and (pay.loc[b] > pay.loc[a]).any():
            print(a, "is dominated by", b)

print("maximin:", pay.min(axis=1).idxmax())
print("maximax:", pay.max(axis=1).idxmax())
```

The small clinic is better than the old building in all three states, so the old building leaves the list. The two rules disagree, and both ignore the chances.

!def Dominated option | An option that is never better than some other option and is worse in at least one state.

?check | Option A pays 10, 20, 30 in three states. Option B pays 10, 25, 40. What follows? | B is dominated by A | A is dominated by B | Nothing, because the probabilities are missing | Neither one is dominated, since the first state is equal | 1 | B is equal in the first state and better in the other two.

---
**Regret** compares each result with the best you could have had in the same state.

```anim Regret, step by step
c = ["low", "medium", "high"]; p = pd.DataFrame([[-120, 40, 260], [-20, 60, 90], [0, 0, 0]], columns=c, index=["large", "small", "nothing"]); r = p.max() - p
F("The payoffs. Find the best result in each column: 0, 60 and 260.", T("best = pay.max()"), P("payoff", p, hl=(p == p.max()).to_numpy()))
F("Regret = the best of the column minus the payoff. The best option in a state has regret 0.", T("regret = best - pay"), P("regret", r, hl=(r == 0).to_numpy()))
F("Now read across. What is the largest regret of each option?", T("regret.max(axis=1)"), P("regret", r, hl=np.array([[1, 0, 0], [0, 0, 1], [0, 0, 1]], bool)), O("→"), P("worst", pd.DataFrame({"max": r.max(axis=1)})))
F("Minimax regret takes the smallest of these: the large clinic, with 120.", T("regret.max(axis=1).idxmin()"), P("worst", pd.DataFrame({"max": r.max(axis=1)}), mark=np.array([[1], [0], [0]], bool)))
```

The rule in the last step is **minimax regret**: the smallest worst regret. The small clinic feels safe, but with high demand it misses a gain of 170.

Finish the list of options first: a new option can change every regret in a column.

!def Regret | The best payoff that was possible in a state, minus the payoff of the option you chose.

?check | In one state the options pay 50, 80 and 20. What is the regret of the option that pays 50? | 50 | 80 | 30 | −30, because the option pays less than the best one | 2 | The best result in this state is 80, and 80 − 50 = 30. Regret is never negative.

---
**Expected value** uses all the information: multiply each payoff by its probability and add up.

large: 0.3 × (−120) + 0.4 × 40 + 0.3 × 260 = −36 + 16 + 78 = **58**

No single clinic will ever earn 58. It is the **long-run average** if you made the same choice many times.

```python
import numpy as np
rng = np.random.default_rng(21)
prob = [0.3, 0.4, 0.3]
large = np.array([-120, 40, 260])
print("expected value:", round(float(large @ prob), 1))

results = rng.choice(large, size=10_000, p=prob)     # 10,000 imaginary openings
for n in [5, 100, 10_000]:
    print(f"average of the first {n:>6,}: {results[:n].mean():6.1f}")
print(f"openings that lost money: {(results < 0).mean() * 100:.0f}%")
```

So expected value is a good guide when you make many choices of this size. For one very large choice you must look at risk as well.

!def Expected value | The sum of each payoff multiplied by its probability: the average result over many repeats of the same choice.

?check | An option pays 100 with probability 0.2 and loses 10 with probability 0.8. What is its expected value? | 12 | 20 | 90 | 45, the middle between the best and the worst result | 0 | 0.2 × 100 + 0.8 × (−10) = 20 − 8 = 12.

---
Nobody is sure about the 30% for high demand. So ask: **how high must it be before the large clinic is better?** Keep medium demand at 40% and move the other 60% between low and high.

```python
import numpy as np
large, small = np.array([-120, 40, 260]), np.array([-20, 60, 90])
for high in [0.10, 0.20, 0.25, 0.30, 0.40]:
    prob = np.array([0.6 - high, 0.4, high])
    a, b = large @ prob, small @ prob
    print(f"P(high) = {high:.0%}: large {a:6.1f}, small {b:5.1f} ->", "large" if a > b else "small")
print("break-even:", round(68 / 270, 3))
```

With high = q, the large clinic is worth −56 + 380q and the small one 12 + 110q. They are equal when 270q = 68, so q = 0.252.

```figure The large clinic wins only if high demand is more likely than about 25%
q = np.linspace(0, .6, 50); a = -56 + 380 * q; b = 12 + 110 * q; fig, ax = plt.subplots(figsize=(6, 3.1))
ax.axvspan(68 / 270, .6, color="#EAF0FF"); ax.axhline(0, color="#B9BDC7", lw=1); ax.plot(q, a, color="#2F5BD3", lw=2.4); ax.plot(q, b, color="#16171B", lw=2.4)
ax.plot([.3], [58], "o", color="#2F5BD3", ms=7); ax.annotate("our estimate:\n30%", (.3, 58), (.33, 2), fontsize=9.5, color="#2F5BD3"); ax.text(.47, 150, "large", color="#2F5BD3", fontsize=11, weight="bold"); ax.text(.51, 45, "small", color="#16171B", fontsize=11, weight="bold")
ax.set_xlim(0, .6); ax.set_ylim(-60, 180); ax.set_xticks([0, .1, .2, .3, .4, .5, .6]); ax.set_xticklabels([f"{v}%" for v in range(0, 61, 10)]); ax.set_xlabel("probability of high demand"); ax.set_ylabel("expected value (thousand €)"); ax.set_title("Break-even at 25%, close to our 30%", fontsize=10.5, loc="left")
```

This **break-even point** is easier to discuss than an exact probability. Our estimate of 30% is close to it, so more information may be useful.

!def Break-even point | The value of an uncertain input at which two options are equally good.

?check | The break-even probability is 25%. The experts' estimates lie between 50% and 70%. What should you do? | Ask again every week until all of the experts agree | Choose now: every estimate is above it | Change the payoffs | Reject both options until there is more data | 1 | Whoever is right, the choice is the same.

---
drill | value

=== trees | Decision trees
Real decisions come in steps: choose, see what happens, choose again. A **decision tree** draws these steps in order of time.

- A **square** is a decision: *you* choose the branch.
- A **circle** is chance: *the world* chooses, with probabilities that add up to 1.
- At the end of each path stands its total payoff.

The decision trees of machine learning are a different tool with the same name.

Suppose that a small clinic can be **expanded after one year**, when demand is known. If demand is high, the total payoff is then 190 instead of 90. If demand is medium, expanding gives 45 instead of 60. With low demand nobody would expand.

```figure The tree: squares are choices, circles are chance
fig, ax = plt.subplots(figsize=(6.6, 4.5)); B, K, G = "#2F5BD3", "#16171B", "#B9BDC7"
def ln(a, b, on=True): ax.plot([a[0], b[0]], [a[1], b[1]], color=B if on else G, lw=2 if on else 1.4, zorder=1)
def sq(p): ax.scatter(*p, marker="s", s=210, color=K, zorder=3)
def ci(p, v): ax.scatter(*p, s=560, fc="white", ec=K, lw=1.6, zorder=3); ax.text(*p, v, ha="center", va="center", fontsize=9.5, zorder=4)
root, L, S = (0, 5), (1.7, 8), (1.7, 3); ln(root, (1.7, -.6), False); ax.text(1.8, -.6, "nothing", fontsize=10, va="center"); ax.text(6.7, -.6, "0", fontsize=10, va="center", ha="right"); ln(root, L, False); ln(root, S); sq(root); ax.text(.72, 7.1, "large", ha="right", fontsize=10); ax.text(.95, 4.5, "small", ha="left", fontsize=10, color=B, weight="bold")
for y, t, v in [(9.3, "low 0.3", "−120"), (8, "medium 0.4", "40"), (6.7, "high 0.3", "260")]: ln(L, (3.6, y), False); ax.text(3.68, y, t, fontsize=9, va="center"); ax.text(6.7, y, v, fontsize=10, va="center", ha="right")
ln(S, (3.6, 5.2)); ax.text(3.68, 5.2, "low 0.3", fontsize=9, va="center"); ax.text(6.7, 5.2, "−20", fontsize=10, va="center", ha="right")
for y, t, keep, ex in [(3.1, "medium 0.4", 60, 45), (.8, "high 0.3", 90, 190)]:
    ln(S, (3.6, y)); ax.text(*((3.4, 2.62) if y > 2 else (2.45, 1.05)), t, fontsize=9, ha="right" if y > 2 else "center"); q = (3.6, y); up, dn = (4.6, y + .5), (4.6, y - .5); ln(q, up, keep > ex); ln(q, dn, ex > keep); sq(q)
    for p, w, v, on in [(up, "stay small", keep, keep > ex), (dn, "expand", ex, ex > keep)]: ax.text(4.68, p[1], w, fontsize=9, va="center", color=B if on else K, weight="bold" if on else "normal"); ax.text(6.7, p[1], str(v), fontsize=10, va="center", ha="right", color=B if on else K, weight="bold" if on else "normal")
ci(L, "58"); ci(S, "75"); ax.text(6.7, 10.1, "payoff", ha="right", fontsize=9, color="#6B7180"); ax.set_xlim(-.3, 6.8); ax.set_ylim(-1.1, 10.5); ax.axis("off")
```

The blue lines show the best plan.

!def Decision tree (strategy) | A drawing of a decision in order of time. Squares are choices, circles are chance events, and each path ends with a payoff.

?check | A company waits to hear if a permit is granted, and then decides whether to build. How do you draw this? | A square for the permit, then a square for building | A circle for building, then a square for the permit | Two circles, because nobody knows the end | A circle for the permit, then a square for building | 3 | The company does not control the permit. Building is its own choice.

---
You solve a tree **from right to left**. This is called **rolling back**:

1. At a **circle**, take the expected value of its branches.
2. At a **square**, take the **best** branch and cross out the others.

```anim Rolling back the small clinic
F("Start at the right. Demand is high: stay small for 90, or expand for 190? It is a square, so take the best.", T("max(90, 190)"), P("stay, expand", np.array([90, 190]), hl=np.array([0, 1], bool)), O("→"), P("high", 190, mark=True))
F("Demand is medium: stay for 60, or expand for 45? Stay.", T("max(60, 45)"), P("stay, expand", np.array([60, 45]), hl=np.array([1, 0], bool)), O("→"), P("medium", 60, mark=True))
F("Now the circle. Multiply each value by its probability.", T("[0.3, 0.4, 0.3] * [-20, 60, 190]"), P("low, medium, high", np.array([-20, 60, 190])), O("×"), P("probability", np.array([.3, .4, .3])), O("="), P("part", np.array([-6, 24, 57]), hl=np.ones(3, bool)))
F("Add up: the small clinic with the right to expand is worth 75.", T("-6 + 24 + 57"), P("small", 75, mark=True))
F("The first square: large 58, small 75, nothing 0. Start small.", T("max(58, 75, 0)"), P("large, small, nothing", np.array([58, 75, 0]), hl=np.array([0, 1, 0], bool)), O("→"), P("best", 75, mark=True))
```

Without the right to expand, "large" was better (58 against 45). Now "start small" wins. The result is a **plan**: "Start small. Expand after one year if demand is high. Otherwise stay small."

!def Rolling back | Solving a decision tree from the end to the start: an average at each chance node, and the best branch at each decision node.

?check | At a square there are two branches, worth 30 and 70. What is the value of the square? | 70 | 50 | 100 | Between 30 and 70, depending on the manager | 0 | At your own decision you take the best branch. Averages are only for chance.

---
In code, one short function rolls back any tree. It calls itself for each branch.

```python
tree = ("choose", {
    "large": ("chance", [(0.3, -120), (0.4, 40), (0.3, 260)]),
    "small": ("chance", [(0.3, -20),
                         (0.4, ("choose", {"stay small": 60, "expand": 45})),
                         (0.3, ("choose", {"stay small": 90, "expand": 190}))]),
    "nothing": 0})

def value(node):
    if not isinstance(node, tuple):          # the end of a path: a plain number
        return node
    kind, branches = node
    if kind == "chance":
        return sum(p * value(b) for p, b in branches)
    return max(value(b) for b in branches.values())

for name, branch in tree[1].items():
    print(f"{name:8} {value(branch):6.1f}")
print("best first step:", max(tree[1], key=lambda k: value(tree[1][k])))
```

Check two things before you trust a tree. Each probability must be **conditional**: the chance *given everything that happened before it on the path*. And each payoff must be the total for the whole path, with every cost counted once.

?check | After a good pilot, the chance of success is 80%. Overall it is 50%. Which number belongs on the branch after "good pilot"? | 50% | 65% | 40%, because the two are multiplied | 80% | 3 | The branch comes after the good pilot, so it needs the chance given a good pilot.

---
Starting small won because it lets you **decide later, when you know more**. This is called a **real option**. Its value is 75 − 45 = 30. All of it comes from high demand, the only case in which you expand: 0.3 × (190 − 90).

How sure must we be about the 190?

```python
def small_value(expanded_if_high):
    return 0.3 * -20 + 0.4 * max(60, 45) + 0.3 * max(90, expanded_if_high)

for total in [80, 120, 140, 160, 190]:
    v = small_value(total)
    print(f"payoff after expanding {total}: small {v:5.1f} ->", "start small" if v > 58 else "large")
print("break-even:", round((58 - 18) / 0.3, 1))
```

Even if the total is only 140 instead of 190, starting small stays the better plan.

Look for cheap ways to keep a choice open: a short lease, a pilot, a contract that you can cancel.

!def Real option | The right, but not the duty, to change a decision later, for example to expand, wait or stop.

?check | When does a right to cancel a contract have no value? | When cancelling is free | When the future is very uncertain for the company | When you would continue in every possible case | When the contract is long | 2 | A right that you would never use cannot change the result.

---
drill | trees

=== information | What is information worth?
Now suppose that a later expansion is not allowed. The company must choose today: large (58), small (45) or nothing (0). What is a survey worth?

Start with an upper limit. A **perfect** forecast would tell you the state before you choose. You would then take nothing if low (0), small if medium (60) and large if high (260).

```python
import pandas as pd
pay = pd.DataFrame({"low": [-120, -20, 0], "medium": [40, 60, 0], "high": [260, 90, 0]},
                   index=["large", "small", "nothing"])
prob = pd.Series({"low": 0.3, "medium": 0.4, "high": 0.3})

without = (pay * prob).sum(axis=1).max()     # choose first, then see the state
perfect = (pay.max() * prob).sum()           # see the state first, then choose
print("without information:", round(without, 1))
print("with a perfect forecast:", round(perfect, 1))
print("EVPI:", round(perfect - without, 1))
```

The difference, 44, is the **expected value of perfect information** (EVPI). No survey, model or expert on this question can be worth more than 44,000 euros. It is also the expected **regret** of the best option: 0.3 × 120 + 0.4 × 20 + 0.3 × 0 = 44.

!def EVPI (expected value of perfect information) | The expected payoff if you could see the state before choosing, minus the expected payoff of the best choice without it.

?check | The EVPI of a decision is 8,000 euros. A study costs 12,000. What do you do? | Refuse the study | Buy it if it is accurate enough | Buy it, because more information is always better | Ask for a larger study | 0 | Even a perfect study is worth at most 8,000 euros here.

---
A real survey makes mistakes. Its result is **positive** or **negative**, and the survey firm knows from earlier work how often each one comes:

| true demand | P(positive) | P(negative) |
|---|---|---|
| low | 0.2 | 0.8 |
| medium | 0.5 | 0.5 |
| high | 0.9 | 0.1 |

Use **Bayes' rule** (lesson 5) to update the chances after each result. Imagine 1,000 towns like this one.

```anim From a survey result to new chances
c = ["low", "medium", "high"]; n = np.array([300, 400, 300]); pos = np.array([60, 200, 270]); neg = n - pos; d = lambda v, r: pd.DataFrame([v], columns=c, index=[r])
F("Before the survey: 1,000 towns, split 30%, 40% and 30%.", T("1000 * [0.3, 0.4, 0.3]"), P("towns", d(n, "all")))
F("How many get a positive result? 20% of the low, 50% of the medium and 90% of the high ones. In total 530.", T("towns * [0.2, 0.5, 0.9]"), P("positive", d(pos, "towns"), hl=np.ones((1, 3), bool)), O("→"), P("sum", 530))
F("Divide by 530. After a positive result, high demand has a chance of 51%, no longer 30%.", T("positive / 530"), P("new chances", d((pos / 530).round(3), "P"), hl=np.array([[0, 0, 1]], bool)))
F("With these chances the large clinic is worth 134.0 and the small one 66.2. Choose large.", T("pay @ new chances"), P("large, small", np.array([134.0, 66.2]), mark=np.array([1, 0], bool)))
F("The other 470 towns get a negative result. High demand drops to 6%.", T("negative / 470"), P("new chances", d((neg / 470).round(3), "P"), hl=np.array([[1, 0, 0]], bool)))
F("Now the large clinic is worth −27.7 and the small one 21.1. Choose small.", T("pay @ new chances"), P("large, small", np.array([-27.7, 21.1]), mark=np.array([0, 1], bool)))
```

So the survey leads to a plan: **large after a positive result, small after a negative one.**

!def Posterior probability | The probability of a state after you have seen new evidence.

?check | After a positive survey, high demand has a chance of 51%, although 90% of the high-demand towns get a positive result. Why not 90%? | The survey firm rounded its numbers | Bayes' rule always makes every chance smaller than before | Low and medium towns also give some positive results | Only 30 towns were asked | 2 | Only 270 of the 530 positive results come from high demand: 51%.

---
What is the survey worth? Weight the best option after each result with the chance of that result:

0.53 × 134.0 + 0.47 × 21.1 = 80.9

Without the survey you had 58. The difference, 22.9, is the **expected value of sample information** (EVSI).

```python
import numpy as np
pay = np.array([[-120, 40, 260], [-20, 60, 90], [0, 0, 0]])      # large, small, nothing
prob = np.array([0.3, 0.4, 0.3])
names = ["large", "small", "nothing"]

def evsi(p_positive):
    total = 0
    for result, like in [("positive", p_positive), ("negative", 1 - p_positive)]:
        joint = prob * like                  # P(state and this result)
        values = pay @ joint                 # already weighted by the chance of the result
        total += values.max()
        print(f"  {result} ({joint.sum():.0%}): choose {names[values.argmax()]}")
    return round(float(total - (pay @ prob).max()), 1)

print("EVSI:", evsi(np.array([0.2, 0.5, 0.9])))
print("weak survey, EVSI:", evsi(np.array([0.45, 0.5, 0.55])))
```

If the survey costs 10, the net gain is 22.9 − 10 = 12.9, so buy it.

The weak survey moves the chances a little, but **both results lead to the same choice**. So it is worth nothing: **information has value only if it can change what you do.** So a report that arrives after the contract is signed is worth nothing for that choice.

!def EVSI (expected value of sample information) | The expected payoff when you choose after seeing an imperfect study, minus the expected payoff without it. It lies between 0 and the EVPI.

?check | A blood test costs 90 euros. Whatever it shows, the treatment stays the same. What is it worth for this decision? | 90 euros | It depends only on how accurate the test is | Nothing | Half its price | 2 | No result changes the decision.

---
You can often choose **how much** data to collect. A laboratory considers a home blood-sample service. It has 6,000 regular patients, each subscriber would bring 120 euros, and starting costs 158,400 euros. So the service pays if more than **22%** subscribe.

Earlier services suggest a share of about 20%, but nobody is sure. We write this belief as a **beta distribution**, Beta(4, 16). It acts like 20 earlier patients, 4 of whom said yes. Today the best choice is not to start. Interviews cost 2,000 euros for the setup and 40 euros per person.

```python
import numpy as np
from scipy import stats

def evsi(n, a=4, b=16):
    yes = np.arange(n + 1)                             # every possible number of "yes"
    chance = stats.betabinom.pmf(yes, n, a, b)         # how likely each one is
    share = (a + yes) / (a + b + n)                    # our new belief after it
    profit = 6000 * 120 * share - 158_400
    return (chance * np.maximum(profit, 0)).sum()      # start only if it pays

print("people   worth    cost     net")
for n in [10, 25, 50, 75, 100, 200, 400]:
    cost = 2000 + 40 * n
    print(f"{n:5} {evsi(n):8,.0f} {cost:7,} {evsi(n) - cost:7,.0f}")
```

```figure The first interviews are worth the most
from scipy import stats
def ev(n):
    y = np.arange(n + 1); return (stats.betabinom.pmf(y, n, 4, 16) * np.maximum(720000 * (4 + y) / (20 + n) - 158400, 0)).sum()
n = np.arange(1, 401); v = np.array([ev(k) for k in n]) / 1000; c = (2000 + 40 * n) / 1000; k = int(np.argmax(v - c)); fig, ax = plt.subplots(figsize=(6, 3.1))
ax.plot(n, v, color="#2F5BD3", lw=2.4); ax.plot(n, c, color="#B42318", lw=2); ax.fill_between(n, c, v, where=v > c, color="#EAF0FF"); ax.plot([n[k]] * 2, [c[k], v[k]], color="#16171B", lw=1.6)
ax.text(n[k] + 9, (c[k] + v[k]) / 2, f"largest net gain:\nabout {n[k]} people", fontsize=9.5, va="center"); ax.text(215, 19, "worth", color="#2F5BD3", fontsize=11, weight="bold"); ax.text(300, 11.3, "cost", color="#B42318", fontsize=11, weight="bold")
ax.set_xlabel("people interviewed"); ax.set_ylabel("thousand €"); ax.set_ylim(0, 21.5); ax.set_xlim(0, 400); ax.set_title("After about 64 people, more data costs more than it adds", fontsize=10, loc="left")
```

The gap is largest at about 64 people. Anything from 50 to 100 is almost as good.

**Stop collecting data when one more piece costs more than it is expected to add to the choice.** This is a different question from "Is it statistically significant?" in lesson 7.

!def Beta distribution | A distribution for an unknown share between 0 and 1. Beta(a, b) has mean a / (a + b). After new data, add the number of "yes" to a and the number of "no" to b.

?check | 50 more interviews would cost 2,000 euros and raise the expected value of the decision by 600 euros. What do you do? | Do them, because more data is always better | Stop and decide | Do only the first half of them now | Wait for a p-value below 0.05 | 1 | The extra data costs more than it is expected to add.

---
drill | information

=== risk | Risk: when the average is not enough
Would you pay 45 euros for a ticket that gives 100 euros or nothing, each with a chance of one half? The expected value is 50, so perhaps yes. With 45,000 and 100,000 euros, many people refuse. This is **risk aversion**, and it is not a mistake.

To include it, give each payoff a **utility**: a number for how good it is for you. A common choice is the exponential form:

u(x) = 1 − e^(−x / R)

R is the **risk tolerance**, in the same unit as the money. A small R means very careful. As a guide, R is about the amount for which you would just accept a coin toss that wins R or loses R / 2.

Average the utilities and translate the answer back into money with the natural logarithm, ln (`np.log`). The result is the **certainty equivalent**:

certainty equivalent = −R × ln( Σ p × e^(−x / R) )

```python
import numpy as np
prob = np.array([0.3, 0.4, 0.3])
options = {"large": np.array([-120, 40, 260]), "small": np.array([-20, 60, 90]), "nothing": np.zeros(3)}

def certain(x, R):
    return -R * np.log((prob * np.exp(-x / R)).sum())

print("expected ", {k: round(float(x @ prob), 1) for k, x in options.items()})
for R in [100, 300, 1000]:
    ce = {k: round(float(certain(x, R)) + 0.0, 1) for k, x in options.items()}
    print(f"R = {R:4} ", ce, "->", max(ce, key=ce.get))
```

For a small company with R = 100 (thousand euros), the large clinic is worth −25: worse than doing nothing. For a large group with R = 1,000, it wins again. So two companies can read the same table, both reason well, and choose differently.

!def Certainty equivalent | The sure amount that a decision maker finds exactly as good as a risky option. The expected value minus this amount is the risk premium.

?check | An option has an expected value of 58. For your company its certainty equivalent is 24. What does this mean? | The forecast contains an error of 34 that must be corrected | You would give up the option for any sure amount above 24 | You will earn 24 | The option loses money on average | 1 | The option is as good as 24 for sure.

---
Real inputs can take any value. A **Monte Carlo simulation** draws each uncertain input at random, works out the result, and repeats this thousands of times.

The small clinic plans 230 evening sessions a year, with room for at most 36 patients. For patients and margin, the team gives a lowest, a most likely and a highest value. We draw from this **triangular distribution**.

```python
import numpy as np
rng = np.random.default_rng(6)
n = 20_000
wanted = rng.triangular(15, 30, 60, n)          # patients who want to come, per evening
margin = rng.triangular(20, 28, 36, n)          # euros earned per patient
fixed = rng.normal(170_000, 12_000, n)          # euros of fixed cost per year
profit = 230 * np.minimum(wanted, 36) * margin - fixed

at_average = 230 * min(35, 36) * 28 - 170_000
print(f"profit if every input is at its average: {at_average:,}")
print(f"average of the simulated profits: {profit.mean():,.0f}")
print(f"chance of a loss: {(profit < 0).mean():.0%}")
print("80% of results lie between", *[f"{v:,.0f}" for v in np.percentile(profit, [10, 90])])
```

```figure The average input does not give the average profit
rng = np.random.default_rng(6); n = 20000; w = rng.triangular(15, 30, 60, n); m = rng.triangular(20, 28, 36, n); f = rng.normal(170000, 12000, n); pr = (230 * np.minimum(w, 36) * m - f) / 1000
fig, ax = plt.subplots(figsize=(6, 3.2)); h, e, bars = ax.hist(pr, bins=np.arange(-104, 161, 8), color="#B9BDC7", edgecolor="white", lw=.5); top = h.max()
for b, x in zip(bars, e): b.set_facecolor("#B42318" if x < -.1 else "#B9BDC7")
ax.axvline(pr.mean(), ymax=.8, color="#16171B", lw=2); ax.axvline(55.4, ymax=.93, color="#2F5BD3", lw=2, ls="--"); ax.text(pr.mean() - 3, top * 1.02, "real average: 33", ha="right", fontsize=9.5); ax.text(58, top * 1.17, "plan with averages: 55", fontsize=9.5, color="#2F5BD3")
ax.text(-97, top * .36, "loss: 23%", fontsize=10, color="#B42318", weight="bold"); ax.set_ylim(0, top * 1.3); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("profit per year (thousand €)"); ax.set_title("The plan promises too much", fontsize=10.5, loc="left")
```

The plan with average inputs promises about 55,000 euros. The true average is only about 33,000. Quiet evenings cost money, but busy evenings cannot earn it back, because the rooms are full. This is the **flaw of averages**: when a model contains a limit, average inputs do not give the average result.

Report an average, a range and the chance of the result that people fear: "On average 33,000 euros a year, in 8 of 10 cases between −27,000 and 88,000, and a 23% chance of a loss."

This simulation draws the inputs independently. If two inputs rise and fall together, draw them together. Otherwise the range is wrong.

!def Monte Carlo simulation | Repeating a calculation thousands of times with random inputs from realistic ranges, to see how much the result varies.

?check | A clinic has room for 36 patients. On average 35 want to come, but the number varies a lot. How many does it treat on average? | Exactly 35 | Exactly 36, because it is often full | Less than 35 | More than 36 | 2 | Busy evenings are cut at 36, so they cannot balance the quiet ones.

---
Which input deserves more of your time? Move **one input at a time** from a low to a high value, keep the others at their average, and see how far the result moves. This is a **sensitivity analysis**. Its sorted bars form a **tornado chart**.

```python
base = {"wanted": 35, "margin": 28, "fixed": 170_000}
ranges = {"wanted": (23, 48), "margin": (24, 32), "fixed": (155_000, 185_000)}   # about 10% and 90%

def profit(wanted, margin, fixed):
    return 230 * min(wanted, 36) * margin - fixed

moves = {}
for name, (low, high) in ranges.items():
    a, b = profit(**{**base, name: low}), profit(**{**base, name: high})
    moves[name] = (a, b)
for name, (a, b) in sorted(moves.items(), key=lambda t: -abs(t[1][1] - t[1][0])):
    print(f"{name:7} low {a:8,}  high {b:8,}  swing {abs(b - a):7,}")
```

```figure One input at a time, from its low to its high value
P = lambda w=35, m=28, f=170: 230 * min(w, 36) * m / 1000 - f
fig, ax = plt.subplots(figsize=(6, 2.7)); b = P(); rows = [("fixed cost", P(f=155), P(f=185), "155,000", "185,000"), ("margin per patient", P(m=24), P(m=32), "24", "32"), ("patients wanted", P(w=23), P(w=48), "23", "48")]
for i, (n, lo, hi, tl, th) in enumerate(rows):
    for v, t in [(lo, tl), (hi, th)]: ax.barh(i, v - b, left=b, color="#2F5BD3" if v > b else "#B42318", height=.55); ax.text(v + (2 if v > b else -2), i, t, ha="left" if v > b else "right", va="center", fontsize=9)
ax.axvline(b, color="#16171B", lw=1.4); ax.axvline(0, color="#8A92A6", lw=1, ls=":"); ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows], fontsize=9.5); ax.set_xlim(-50, 110); ax.set_xlabel("profit per year (thousand €)"); ax.set_title("Patient numbers move the profit most", fontsize=10.5, loc="left")
```

The number of patients has the longest bar, so study demand first. The bar is uneven, because the rooms are full at 36.

A tornado chart cannot show two bad things coming together. The simulation can. Use both.

---
drill | risk

=== limits | Choosing the best amount
Some choices are about **how much**. A clinic orders flu vaccine once, before the season. In this invented case a dose costs 12 euros, brings in 30 euros, and an unused dose can be returned for 4 euros.

There are two ways to be wrong:

- one dose **too few** loses 30 − 12 = **18** euros (the cost of *under*-ordering, Cu)
- one dose **too many** loses 12 − 4 = **8** euros (the cost of *over*-ordering, Co)

This is the **newsvendor problem**, named after a seller who buys newspapers before the day's demand is known. Think about one more unit at a time. Here the clinic orders boxes of 10 doses.

```anim One more box?
c = ["3", "4", "5", "6"]; p = np.array([.2, .3, .3, .2]); d = lambda v, r, k=c: pd.DataFrame([v], columns=k, index=[r])
F("How many boxes will be needed? Four possible values with their chances.", T("P(demand)"), P("boxes needed", d(p, "chance")))
F("At least 3 boxes are always needed. Is box 4 needed? Yes if demand is 4, 5 or 6: a chance of 0.8.", T("0.3 + 0.3 + 0.2"), P("boxes needed", d(p, "chance"), hl=np.array([[0, 1, 1, 1]], bool)), O("→"), P("box 4 sells", 0.8, hl=True))
F("A sold box earns 180 and an unsold one costs 80. Box 4 adds 128 on average: order it.", T("0.8 * 180 - 0.2 * 80"), P("gain", 144), O("−"), P("loss", 16), O("="), P("box 4", 128, mark=True))
F("Box 5 is needed with a chance of 0.5. It adds 50: order it too.", T("0.5 * 180 - 0.5 * 80"), P("gain", 90), O("−"), P("loss", 40), O("="), P("box 5", 50, mark=True))
F("Box 6 is needed with a chance of only 0.2. It loses 28 on average: stop at 5 boxes.", T("0.2 * 180 - 0.8 * 80"), P("gain", 36), O("−"), P("loss", 64), O("="), P("box 6", -28, hl=True))
```

The rule: order the smallest amount Q for which

P(demand is at most Q) ≥ Cu / (Cu + Co)

The right side is the **critical ratio**, here 18 / 26 = 0.69. Demand is at most 4 boxes with a chance of 0.5, and at most 5 with 0.8. So Q = 5, as before.

!def Critical ratio | Cu / (Cu + Co): the cost of one unit too few, divided by the cost of one too few plus one too many. Cover demand with this probability.

?check | A missing unit costs 9 euros and a unit too many costs 1 euro. How should you order? | Well above the average demand | Exactly the average demand | Well below the average demand, so that nothing is left | It makes no difference | 0 | The critical ratio is 9 / 10 = 0.9. Order enough to cover demand in 90% of the cases.

---
For real demand, use a distribution. Here demand is about normal, with mean 400 doses and standard deviation 80.

```python
import numpy as np
from scipy import stats
price, cost, back = 30, 12, 4
under, over = price - cost, cost - back
ratio = under / (under + over)
best = stats.norm.ppf(ratio, loc=400, scale=80)
print("critical ratio:", round(ratio, 3), " order:", round(best))

rng = np.random.default_rng(8)
demand = rng.normal(400, 80, 50_000).round().clip(0)
for q in [360, 400, 440, 480, 520]:
    sold = np.minimum(demand, q)
    profit = price * sold + back * (q - sold) - cost * q
    print(f"order {q}: average profit {profit.mean():6,.0f}, runs out in {(demand > q).mean():.0%} of seasons")
```

The best order is 440, **not** the forecast of 400, because a missed dose costs more than an extra one. If the costs were the other way round, you would order below the forecast.

Running out of vaccine may also harm patients, and the 18 euros do not include that. If you add the harm to Cu, the order rises.

---
Sometimes you choose **several amounts with limited resources**. A dental clinic plans its week. A check-up earns 40 euros and a filling 90 euros.

| | dentist hours | assistant hours |
|---|---|---|
| one check-up | 0.5 | 0.5 |
| one filling | 1.0 | 1.5 |
| available | 40 | 54 |

When the goal and the limits are simple sums, this is a **linear programme**. The scipy function `linprog` finds the best plan. It always *minimises*, so we give it the profits with a minus sign.

```python
from scipy.optimize import linprog
result = linprog(c=[-40, -90],                        # minus: linprog minimises
                 A_ub=[[0.5, 1.0], [0.5, 1.5]],       # hours used by one of each
                 b_ub=[40, 54])                       # hours available
checkups, fillings = result.x
print("check-ups:", round(checkups), " fillings:", round(fillings))
print("profit:", round(-result.fun))
print("one more hour is worth:", [round(float(-v), 1) for v in result.ineqlin.marginals])
```

A week with only fillings gives 36 × 90 = 3,240 euros. The mix gives 3,480.

The last line shows the **shadow prices**. One more dentist hour adds 60 euros and one more assistant hour adds 20. So overtime for a dentist at 45 euros an hour pays. For an assistant at 25 euros it does not. Shadow prices hold only for small changes.

A plan may contain fractions. If you need whole numbers, use `scipy.optimize.milp`.

!def Shadow price | How much the best result improves if you get one more unit of a limited resource. It is 0 if some of that resource is left over.

?check | In the best plan, 12 of the 80 machine hours are not used. What is one more machine hour worth? | The average profit per hour | Nothing | 12 times the profit of one product | As much as one more hour of the other resources | 1 | There are already hours left over.

---
These **biases**, regular errors in human judgement, spoil many decisions:

| Bias | What it sounds like | What helps |
|---|---|---|
| anchoring | "The first offer was 100, so 90 is fair" | estimate before you see any number |
| sunk cost | "We have invested too much to stop" | list only future costs and gains |
| confirmation | "I found three articles that agree with me" | look for what would prove you wrong |
| overconfidence | "It will take 6 weeks, I am sure" | give a range and check it later |

To measure overconfidence, ask for ranges that should contain the truth in 80% of cases, then count.

```python
import pandas as pd
from scipy import stats
d = pd.DataFrame({"low":  [4, 10, 6, 20, 3, 8, 12, 5, 15, 7],
                  "high": [6, 14, 9, 26, 5, 11, 16, 8, 20, 10],
                  "real": [9, 13, 8, 35, 4, 15, 14, 12, 19, 13]})     # weeks for ten projects
inside = d["real"].between(d["low"], d["high"])
print("ranges that held the truth:", inside.sum(), "of", len(d))
print("too long:", (d["real"] > d["high"]).sum(), " too short:", (d["real"] < d["low"]).sum())
print("chance of 5 or fewer if the ranges were good:", round(stats.binom.cdf(5, 10, 0.8), 3))
```

Only half of the ranges were right, and every miss was a project that took **longer**. This team should make its ranges wider and move them up.

Before a decision is final, hold a **pre-mortem**, a method from the psychologist Gary Klein. The team imagines that the project has failed, and everyone writes down why. The team can then prevent these problems or change the plan.

?check | "We already paid for a year of training, so we cannot change the system now." Which bias is this? | Anchoring | Overconfidence, because the speaker sounds certain | Sunk cost | Confirmation | 2 | The training is paid in every case. Only what comes next should count.

---
Finally, **judge a decision by how it was made, not only by how it ended.** A good choice can still lose money: the large clinic does in 30% of cases.

| | good result | bad result |
|---|---|---|
| **good process** | deserved success | bad luck: keep the process |
| **poor process** | good luck: do not repeat it | expected failure |

To learn from results, write a **decision record** on the day you decide:

> **Open the small clinic in March, with the right to expand.**
>
> Chances for low, medium and high demand: 30%, 40%, 30%. Expected value: 75 thousand euros over five years, against 58 for the large clinic. Worst case: −20.
>
> We would change our mind if expanding later gave a total below about 133 thousand euros.

Later it shows whether you were wrong about the chances, wrong about the payoffs, or simply unlucky.

?check | A manager bets the whole budget on a plan with a 10% chance, and it works. How should you judge the decision? | It was good, because only results count in business | It was a poor choice with a lucky result | It cannot be judged | It proves that the chance was above 10% | 1 | One good result does not make a 10% chance a good risk.

---
drill | limits

=== mistakes | Mistakes to watch for
- **Forgetting "do nothing".** It is always an option.
- **Counting sunk costs.** Compare what is still ahead.
- **Averaging at a decision node.** You choose there, so take the best branch.
- **Putting the overall probability on a later branch.** Use the chance given what came before.
- **Paying for information that cannot change the choice.** Ask what you would do after each result.
- **Using expected value alone for a very large bet.** Look at the certainty equivalent.
- **Putting average inputs into a model with a limit.** Simulate instead.
- **Ordering exactly the forecast.** Compare the costs of too few and too many.
- **Judging a decision by its result only.** Keep a decision record.

=== summary | Summary
| Idea | Remember |
|---|---|
| payoff table | options × states; future differences only |
| dominated option | never better, sometimes worse: remove it |
| expected value | Σ probability × payoff; a long-run average |
| regret | best in the state − what you got |
| break-even point | the input value where the choice changes |
| decision tree | squares: take the best; circles: take the average |
| real option | the right to decide later, when you know more |
| EVPI | the upper limit for the price of any information |
| EVSI | value after the study − value without it; 0 if the choice cannot change |
| certainty equivalent | the sure amount that is as good as the risk |
| Monte Carlo | average, range and chance of a loss |
| tornado chart | the longest bar deserves the most attention |
| critical ratio | Cu / (Cu + Co): cover demand with this probability |
| shadow price | the value of one more unit of a limited resource |

**Interview questions.** *How do you decide between two projects with uncertain results?* I compare the expected values, the worst cases and the break-even point of the most uncertain input. *Someone asks for one more month of analysis. What do you say?* I ask which result would change the choice, and compare that value with the cost of waiting. *The project failed. Was the decision wrong?* Not necessarily: I check if the chances and payoffs were reasonable with what we knew then.

=== exam | Decision science exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: should the clinic buy the scanner?
A clinic could buy a scanner, lease one, buy a used one, or continue to refer patients to a hospital. The result depends on how many scans will be needed. It could also pay for a study first. The numbers are invented and in thousands of euros.

`payoffs` is a DataFrame with one row for each option and one column for each state. `probs` is a dictionary from each state to its probability. `likelihood` is a DataFrame with one row for each possible result of the study and one column for each state: each cell is the chance of that result if the state is true. **Match states by their names**: their order can differ between the inputs. Never change the inputs, and round only at the end.

1. `expected(payoffs, probs)`: a dictionary from each option to its expected value, rounded to 2.
2. `dominated(payoffs)`: the sorted list of options that are dominated by some other option, as defined in the lesson. Two options with equal rows do not dominate each other.
3. `certain(payoffs, probs, R)`: a dictionary from each option to its certainty equivalent −R × ln(Σ p × e^(−x / R)), rounded to 2.
4. `evpi(payoffs, probs)`: the expected value of perfect information, rounded to 2.
5. `study_value(payoffs, probs, likelihood)`: the expected value of the study (EVSI) before its cost, rounded to 2. After each result, the clinic takes the option with the best expected value. A result that can never happen adds 0.
6. `advice(payoffs, probs, likelihood, cost)`: one sentence. If the unrounded value of the study minus `cost` is more than 0.005, return for example `"Pay for the study: worth 24.30, cost 10.00, net gain 14.30"`. Otherwise return for example `"Choose buy now: expected value 62.50; the study is worth 24.30 and costs 30.00"`, with the option that has the highest expected value (ties: first by name). Use two decimals everywhere.

project | scanner
