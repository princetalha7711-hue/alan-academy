# Data Science lesson 21 (decision science): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
CASES = [("a bakery", ["new shop", "food truck", "stay as now"]), ("a clinic", ["new wing", "evening hours", "stay as now"]), ("a gym", ["second site", "online classes", "stay as now"]),
         ("a farm", ["greenhouse", "new crop", "stay as now"]), ("a laboratory", ["robot", "extra staff", "stay as now"])]
PROBS = [[.3, .4, .3], [.2, .5, .3], [.4, .4, .2], [.5, .3, .2], [.25, .5, .25], [.1, .6, .3]]
def table(rng):
    """setup with pay (options x states) and prob (a Series): a bold option, a careful one and nothing."""
    who, o = rng.choice(CASES); f = lambda a, b: rng.randrange(a, b, 5)
    rows = [[-f(80, 200), f(10, 70), f(180, 400)], [-f(10, 50), f(30, 90), f(80, 160)], [0, 0, 0]]
    return who, o, PD + f"pay = pd.DataFrame({rows}, columns=['low', 'medium', 'high'],\n                   index={o})\nprob = pd.Series({dict(zip(['low', 'medium', 'high'], rng.choice(PROBS)))})"
def num(x): return f"{round(x, 2):g}".replace("-", "−")
def distinct(right, *w): return [x for i, x in enumerate(w) if x != right and x not in w[:i]]

# ---------------- multiple choice ----------------
@mcq_t("value")
def m_ev(rng):
    p = rng.choice([.1, .2, .3, .4]); a, b = rng.randrange(100, 500, 20), rng.randrange(10, 60, 5); r = p * a - (1 - p) * b
    return finish(rng, "m_ev", f"A project earns {a} with probability {p:g} and loses {b} with probability {1 - p:.1f}. What is its expected value?", "", num(r), distinct(num(r), num(p * a + (1 - p) * b), num(p * a), num((a - b) / 2), num(a - b), num(p * a - b)), f"{p:g} × {a} − {1 - p:.1f} × {b} = {num(r)}.")
@mcq_t("value")
def m_dom(rng):
    base = [rng.randrange(10, 60, 5) for _ in range(3)]; d = [rng.choice([0, 5, 10]), rng.choice([5, 10]), rng.choice([0, 5])]; low = [b - x for b, x in zip(base, d)]; oth = [base[0] + 15, base[1] - 20, base[2] + 5]
    n = rng.sample("ABCD", 3); rows = dict(zip(n, [base, low, oth])); t = "; ".join(f"{k}: {', '.join(map(num, rows[k]))}" for k in sorted(n))
    return finish(rng, "m_dom", f"The payoffs of three options in the same three states are {t}. Which option can you remove without knowing any probability?", "", f"Option {n[1]}", [f"Option {n[0]}", f"Option {n[2]}", "None of them, because the probabilities are missing"], f"{n[0]} is at least as good as {n[1]} in every state and better in at least one, so {n[1]} is dominated.")
@mcq_t("value")
def m_regret(rng):
    v = rng.sample(range(20, 200, 10), 3); best, mine = max(v), min(v) if rng.random() < .5 else sorted(v)[1]; r = best - mine
    return finish(rng, "m_regret", f"In one state, three options pay {v[0]}, {v[1]} and {v[2]}. You chose the one that pays {mine}. What is your regret in this state?", "", num(r), distinct(num(r), num(-r), num(mine), num(best), num(best + mine)), f"The best result in this state is {best}: {best} − {mine} = {r}.")
@mcq_t("value")
def m_sunk(rng):
    k = rng.randrange(20, 95, 5); w, no, a1, a2 = rng.choice([("a new booking system", "the money already paid to the developer", "next year's licence fee", "the cost of training staff next month"), ("a delivery van project", "the fee already paid for the market study", "the fuel for next year", "the price of the van, not yet ordered"), ("a training programme", "the money already paid for last year's courses", "the trainers' pay next spring", "the hours staff will miss next month")])
    return finish(rng, "m_sunk", f"A team decides whether to continue with **{w}**. It has already spent {k},000 euros. Which item should stay **out** of the comparison?", "", no[0].upper() + no[1:], [x[0].upper() + x[1:] for x in (a1, a2)] + ["The extra income that is expected if the team continues"], "Money that is already spent is the same for every option. It is a sunk cost.")
@mcq_t("value")
def m_rule(rng):
    rule, d = rng.choice([("Maximin", "the option whose worst result is the best"), ("Maximax", "the option whose best result is the highest"), ("Minimax regret", "the option whose largest missed gain is the smallest"), ("Expected value", "the option with the highest average, weighted by the chances")])
    who = rng.choice(["A clinic manager", "A shop owner", "A project team", "A farmer"])
    return finish(rng, "m_rule", f"{who} takes **{d}**. Which rule is this?", "", rule, [x for x in ["Maximin", "Maximax", "Minimax regret", "Expected value"] if x != rule], "Maximin looks at the worst results, maximax at the best ones, regret at missed gains, and expected value at all results with their chances.")
@mcq_t("trees")
def m_node(rng):
    e, a = rng.choice([("the court accepts or refuses the claim", "Circle"), ("the company signs or refuses the offer it received", "Square"), ("the test of the new part fails or passes", "Circle"), ("the clinic hires one or two nurses", "Square"), ("next winter is mild or cold", "Circle"), ("the shop orders online or by phone", "Square")])
    return finish(rng, "m_node", f"You draw a decision tree for your own organisation. Which symbol fits this step: **{e}**?", "", a, [x for x in ["Circle", "Square"] if x != a] + ["The end of a path", "No symbol, because the step is uncertain"], "A square is your own choice. A circle is something you do not control.")
@mcq_t("trees")
def m_square(rng):
    a, b = rng.sample(range(20, 200, 10), 2); r = max(a, b)
    return finish(rng, "m_square", f"At a **square** of a tree, one branch is worth {a} and the other {b}. What is the value of the square?", "", num(r), distinct(num(r), num((a + b) / 2), num(a + b), num(min(a, b)), num(abs(a - b))), "At your own decision you take the best branch. You average only at circles.")
@mcq_t("trees")
def m_roll(rng):
    p = rng.choice([.2, .4, .5, .6]); keep, grow, bad = rng.randrange(50, 100, 10), rng.randrange(120, 260, 10), -rng.randrange(10, 60, 10); r = p * grow + (1 - p) * bad
    return finish(rng, "m_roll", f"A pilot succeeds with probability {p:g}. After success you can keep it small ({keep}) or grow it ({grow}). After failure the result is {num(bad)}. What is the pilot worth?", "", num(r), distinct(num(r), num(p * (keep + grow) / 2 + (1 - p) * bad), num(p * keep + (1 - p) * bad), num(grow + bad), num(p * grow), num(p * grow - (1 - p) * bad)), f"First the square: the best of {keep} and {grow} is {grow}. Then the circle: {p:g} × {grow} + {1 - p:g} × ({num(bad)}) = {num(r)}.")
@mcq_t("trees")
def m_flex(rng):
    x, y = rng.randrange(40, 90, 5), rng.randrange(10, 45, 5)
    return finish(rng, "m_flex", f"A two-year lease has an expected value of {x}. The same lease with a right to leave after one year has an expected value of {x + y}. How much more rent, in total and in the same unit, should you pay for this right at most?", "", num(y), distinct(num(y), num(x + y), num(x), num((2 * x + y) / 2), num(2 * x + y)), f"The right adds {x + y} − {x} = {y}. If it costs more, take the lease without it.")
@mcq_t("information")
def m_evpi(rng):
    best, more = rng.randrange(30, 90, 5), rng.randrange(10, 60, 5)
    return finish(rng, "m_evpi", f"The best option has an expected value of {best}. If you could see the state first, the expected payoff would be {best + more}. What is the most that any study can be worth?", "", num(more), distinct(num(more), num(best + more), num(best), num(2 * best + more), num(best - more), num((2 * best + more) / 2)), f"EVPI = {best + more} − {best} = {more}.")
@mcq_t("information")
def m_bayes(rng):
    p, s, f = rng.choice([.1, .2, .3]), rng.choice([.8, .9]), rng.choice([.1, .2, .3]); a, b = round(1000 * p * s), round(1000 * (1 - p) * f); r = f"{a / (a + b):.0%}"
    return finish(rng, "m_bayes", f"{p:.0%} of new products succeed. A test market is positive for {s:.0%} of the later successes and for {f:.0%} of the later failures. The test is positive. What is the chance of success now?", "", r, distinct(r, f"{s:.0%}", f"{p:.0%}", f"{p * s:.0%}", f"{(a + b) / 1000:.0%}", f"{1 - f:.0%}"), f"Of 1,000 products, {a} are successes with a positive test and {b} are failures with a positive test: {a} / {a + b} = {r}.")
@mcq_t("information")
def m_zero(rng):
    w, c = rng.choice([("scan", "the same operation"), ("market survey", "the same shop"), ("credit report", "the same loan"), ("soil test", "the same crop")]); e = rng.randrange(50, 900, 50)
    return finish(rng, "m_zero", f"A {w} costs {e} euros and is very accurate. Every possible result leads to {c}. What is it worth for this decision?", "", "Nothing", [f"{e} euros", "It depends on the size of the sample", f"More than {e} euros, because it is very accurate"], "Information has value only if some result would change what you do.")
@mcq_t("information")
def m_stop(rng):
    c, g = rng.sample(range(200, 3000, 100), 2); n = rng.choice([50, 100, 200]); more = g > c
    y, no = f"Collect them: they add {g - c:,} more than they cost", f"Stop: they cost {c - g:,} more than they add"
    return finish(rng, "m_stop", f"{n} more interviews cost {c:,} euros. They are expected to improve the value of the decision by {g:,} euros. What should you do?", "", y if more else no, ["Collect them only if the result is not yet significant", "Collect them in every case, because more data is always better", f"Stop: {n} interviews can never change a decision"], "Compare the price of the extra data with what it is expected to add to the decision.")
@mcq_t("risk")
def m_ce(rng):
    e = rng.randrange(60, 200, 10); c = e - rng.randrange(15, 50, 5); offer = c + rng.choice([-10, 5]); take = offer > c
    a, b = "Take the sure amount", "Keep the risky project"
    return finish(rng, "m_ce", f"A project has an expected value of {e} and, for your company, a certainty equivalent of {c}. Someone offers you {offer} for sure instead. What fits your attitude to risk?", "", a if take else b, [b if take else a, f"Refuse every offer below {e}", "Both are equally good, since the offer is below the expected value"], f"The project is as good as {c} for sure. Compare the offer of {offer} with {c}, not with {e}.")
@mcq_t("risk")
def m_prem(rng):
    e = rng.randrange(60, 200, 5); g = rng.randrange(10, 55, 5)
    return finish(rng, "m_prem", f"An option has an expected value of {e} and a certainty equivalent of {e - g}. What is the risk premium?", "", num(g), distinct(num(g), num(e - g), num(2 * e - g), num(-g), num(e)), f"Risk premium = expected value − certainty equivalent = {e} − {e - g} = {g}.")
@mcq_t("risk")
def m_flaw(rng):
    w, cap = rng.choice([("clinic", 40), ("restaurant", 80), ("workshop", 25), ("ferry", 120)]); n = cap - rng.choice([1, 2, 3])
    return finish(rng, "m_flaw", f"A {w} can serve {cap} people a day. On average {n} want to come, but the number varies strongly. How many does it serve on average?", "", f"Fewer than {n}", [f"Exactly {n}", f"Exactly {cap}", f"Between {n} and {cap}, since busy days make up for quiet days"], f"Busy days are cut at {cap}, so they cannot balance the quiet days.")
@mcq_t("risk")
def m_torn(rng):
    n = rng.sample(["rent", "demand", "price", "staff cost", "energy cost"], 4); s = rng.sample(range(5, 95, 10), 4); i = s.index(max(s)); t = "; ".join(f"{a}: from {num(60 - v * .6)} to {num(60 + v * .4)}" for a, v in zip(n, s))
    return finish(rng, "m_torn", f"Each input was moved alone from its low to its high value. The profit moved like this: {t}. Which input deserves a better estimate first?", "", n[i].capitalize(), [x.capitalize() for x in n if x != n[i]], f"It has the largest swing, {max(s)}, so its uncertainty matters most.")
@mcq_t("risk")
def m_draws(rng):
    n = rng.choice([1000, 2000, 5000, 10_000]); p = rng.randint(6, 44); k = n * p // 100; avg = rng.randrange(20, 90, 5)
    return finish(rng, "m_draws", f"A simulation has {n:,} runs. The average profit is {avg}, and {k:,} runs end with a loss. Which report is right?", "", f"{avg} on average, with a {p}% chance of a loss", [f"{avg} on average, with a {100 - p}% chance of a loss", f"The profit will be {avg}, because {n:,} runs are enough", f"A loss of {p}% is expected"], f"{k:,} / {n:,} = {p}%. Many runs make the average exact, not the future certain.")
@mcq_t("limits")
def m_ratio(rng):
    c, u, o = rng.randrange(4, 15), rng.choice([3, 6, 8, 9, 12]), rng.choice([1, 2, 4]); r = u / (u + o); s = f"{r:.2f}"
    return finish(rng, "m_ratio", f"An item costs {c + o}, sells for {c + o + u} and can be returned for {c}. What is the critical ratio?", "", s, distinct(s, f"{o / (u + o):.2f}", f"{o / u:.2f}", f"{u / (c + o + u):.2f}", f"{c / (c + o):.2f}", f"{(c + o) / (c + o + u):.2f}", f"{(u + 1) / (u + o + 3):.2f}"), f"Cu = {c + o + u} − {c + o} = {u} and Co = {c + o} − {c} = {o}, so {u} / {u + o} = {s}.")
@mcq_t("limits")
def m_order(rng):
    u, o = rng.choice([(9, 2), (8, 1), (12, 4), (2, 9), (1, 6), (3, 10)]); w, d = rng.choice([("meals", 300), ("flowers", 120), ("test kits", 500), ("sandwiches", 80)]); a, b = f"More than {d}", f"Fewer than {d}"
    return finish(rng, "m_order", f"The forecast is {d} {w}, and demand varies evenly around it. One too few costs {u} euros, one too many costs {o}. How many should you order?", "", a if u > o else b, [b if u > o else a, f"Exactly {d}", "It cannot be answered, because the selling price is missing"], f"The critical ratio is {u} / {u + o} = {u / (u + o):.2f}. Above 0.5 you order more than the average, below 0.5 less.")
@mcq_t("limits")
def m_shadow(rng):
    v, c = rng.sample(range(15, 90, 5), 2); w = rng.choice(["nurse", "machine", "driver", "dentist"])
    return finish(rng, "m_shadow", f"In the best weekly plan, the shadow price of a {w} hour is {v} euros. An extra hour costs {c} euros. What should you do?", "", f"Buy an hour: it adds {v - c}" if v > c else f"Do not buy: it loses {c - v}", [f"Buy an hour: it adds {v}", f"Do not buy: every hour loses {c}", "Buy as many hours as you can find, because the price never changes"], f"One more hour is worth {v} and costs {c}. This holds for small changes only.")
@mcq_t("limits")
def m_bias(rng):
    s, a = rng.choice([("We have already spent two years on this, so we must finish it.", "Sunk cost"), ("The seller first asked for 900, so 750 is a good price.", "Anchoring"), ("I read four reviews that support my plan and skipped the others.", "Confirmation"), ("It will take exactly five weeks. I do not need a range.", "Overconfidence"), ("The licence is paid until June, so we cannot switch now.", "Sunk cost"), ("Last year's budget was 40,000, so this year's must be near it.", "Anchoring")])
    return finish(rng, "m_bias", f"*“{s}”* Which bias is this?", "", a, [x for x in ["Sunk cost", "Anchoring", "Confirmation", "Overconfidence"] if x != a], "Sunk cost looks back at money spent. Anchoring sticks to a first number. Confirmation looks only for agreement. Overconfidence leaves out the uncertainty.")
@mcq_t("limits")
def m_luck(rng):
    p = rng.choice([5, 10, 15]); g = rng.random() < .5
    q = f"A team put its whole budget on a plan with a {p}% chance of success. The other option was almost as good and safe. The plan worked." if g else f"A team compared all the options and chose a plan with a {100 - p}% chance of success and the best expected value. It failed."
    a, b = "A poor decision with good luck", "A good decision with bad luck"
    return finish(rng, "m_luck", q + " How do you judge the decision?", "", a if g else b, [b if g else a, "It cannot be judged before the plan is repeated many times", "The result shows that the chance was wrong"], "Judge what the team knew and how it chose. One result says little about the quality of the choice.")

# ---------------- coding ----------------
@code_t("value")
def k_ev(rng):
    who, o, setup = table(rng); e = "(pay * prob).sum(axis=1)"
    return task("k_ev", "Compare the options", f"The payoffs of {who} are in `pay` (thousand euros) and the chances in `prob`. Set `values` to a dictionary from option to expected value, rounded to 2, and `best` to the name of the option with the highest one.", setup, "values = \nbest = ",
                [["{k: float(v) for k, v in values.items()}", ev(setup, f"{{k: round(float(v), 2) for k, v in {e}.items()}}"), "values is wrong."], ["best", ev(setup, f"{e}.idxmax()"), "best is wrong."]], "(pay * prob).sum(axis=1)", "e = (pay * prob).sum(axis=1)\nvalues = {k: round(float(v), 2) for k, v in e.items()}\nbest = e.idxmax()")
@code_t("value")
def k_dom(rng):
    n = sorted(rng.sample(["north", "south", "centre", "harbour", "park", "station"], 5)); rows = [[rng.randrange(-20, 80, 10) for _ in range(3)] for _ in n]; i, j = rng.sample(range(5), 2); rows[i] = [x - rng.choice([0, 10]) for x in rows[j]]; rows[i][rng.randrange(3)] -= 10
    setup = PD + f"pay = pd.DataFrame({rows}, columns=['s1', 's2', 's3'], index={n})"
    e = "sorted(a for a in pay.index if any((pay.loc[b] >= pay.loc[a]).all() and (pay.loc[b] > pay.loc[a]).any() for b in pay.index))"
    return task("k_dom", "Remove the dominated sites", "Set `out` to the sorted list of sites that are dominated: some other site is at least as good in every state and strictly better in at least one.", setup, "out = ", [["list(out)", ev(setup, e), "out is wrong."]], "(pay.loc[b] >= pay.loc[a]).all() and (pay.loc[b] > pay.loc[a]).any()",
                "out = []\nfor a in pay.index:\n    for b in pay.index:\n        if (pay.loc[b] >= pay.loc[a]).all() and (pay.loc[b] > pay.loc[a]).any():\n            out.append(a)\n            break\nout = sorted(out)")
@code_t("value")
def k_regret(rng):
    who, o, setup = table(rng); setup = setup.rsplit("\n", 1)[0]
    return task("k_regret", "The smallest worst regret", "Set `worst` to a dictionary from option to its **largest** regret (best payoff in the state minus its own payoff). Set `choice` to the option with the smallest one (if two are equal, the first in the table).", setup, "worst = \nchoice = ",
                [["{k: float(v) for k, v in worst.items()}", ev(setup, "{k: float(v) for k, v in (pay.max() - pay).max(axis=1).items()}"), "worst is wrong."], ["choice", ev(setup, "(pay.max() - pay).max(axis=1).idxmin()"), "choice is wrong."]], "pay.max() - pay", "r = (pay.max() - pay).max(axis=1)\nworst = r.to_dict()\nchoice = r.idxmin()")
@code_t("trees")
def k_plan(rng):
    p = rng.choice([.3, .4, .5, .6]); f = lambda a, b: rng.randrange(a, b, 5); g0, g1, b0, b1 = f(60, 120), f(100, 220), -f(10, 60), -f(20, 90); sure = f(20, 90)
    setup = f"p_good = {p}\nafter_good = {{'keep': {g0}, 'grow': {g1}}}\nafter_bad = {{'stop': {b0}, 'continue': {b1}}}\nsure_option = {sure}      # the value of not running the pilot"
    v = round(p * max(g0, g1) + (1 - p) * max(b0, b1), 2)
    return task("k_plan", "Roll back a pilot", "A pilot turns out good with probability `p_good`, otherwise bad. After that you choose. Set `pilot` to the expected value of the pilot (rounded to 2), `if_good` and `if_bad` to the names of the best actions, and `run_it` to True if the pilot is worth more than `sure_option`.", setup, "pilot = \nif_good = \nif_bad = \nrun_it = ",
                [["round(float(pilot), 2)", v, "pilot is wrong."], ["[if_good, if_bad]", ["keep" if g0 >= g1 else "grow", "stop" if b0 >= b1 else "continue"], "if_good or if_bad is wrong."], ["bool(run_it)", v > sure, "run_it is wrong."]], "max(after_good, key=after_good.get)",
                "if_good = max(after_good, key=after_good.get)\nif_bad = max(after_bad, key=after_bad.get)\npilot = round(p_good * after_good[if_good] + (1 - p_good) * after_bad[if_bad], 2)\nrun_it = pilot > sure_option")
@code_t("trees")
def k_roll(rng):
    def leaf(): return rng.randrange(-60, 200, 10)
    def node(d):
        if d == 0 or (d < 2 and rng.random() < .3): return leaf()
        if rng.random() < .5: p = rng.choice([.2, .3, .4, .5]); return ("chance", [(p, node(d - 1)), (round(1 - p, 1), node(d - 1))])
        return ("choose", {"a": node(d - 1), "b": node(d - 1)})
    trees = [("choose", {"a": node(2), "b": node(2)}), ("chance", [(.5, node(2)), (.3, node(1)), (.2, node(1))]), leaf()]
    def val(n):
        if not isinstance(n, tuple): return n
        return sum(p * val(b) for p, b in n[1]) if n[0] == "chance" else max(val(b) for b in n[1].values())
    return task("k_roll", "A function for any tree", "A node is a number (the end of a path), `(\"chance\", [(probability, node), ...])` or `(\"choose\", {name: node, ...})`. Write `value(node)`: the number itself, the expected value of a chance node, or the best branch of a choose node.", f"tree = {trees[0]}", "def value(node):\n    pass",
                [[f"round(float(value({t!r})), 4)", round(float(val(t)), 4), "value is wrong."] for t in [trees[2], trees[1], trees[0]]], "Call value(b) again for each branch b.", "def value(node):\n    if not isinstance(node, tuple):\n        return node\n    kind, branches = node\n    if kind == 'chance':\n        return sum(p * value(b) for p, b in branches)\n    return max(value(b) for b in branches.values())")
@code_t("trees")
def k_break(rng):
    win, lose, safe = rng.randrange(150, 400, 10), -rng.randrange(20, 150, 10), rng.randrange(10, 70, 5); est = rng.choice([.2, .3, .4, .5, .6]); q = (safe - lose) / (win - lose)
    return task("k_break", "The probability where the choice changes", "A launch pays `win` with probability q and `lose` otherwise. The safe option always pays `safe`. Set `q_even` to the q at which both are equally good, rounded to 3, and `launch` to True if the team's estimate is above the unrounded break-even point.", f"win, lose, safe = {win}, {lose}, {safe}\nestimate = {est}", "q_even = \nlaunch = ",
                [["round(float(q_even), 3)", round(q, 3), "q_even is wrong."], ["bool(launch)", est > q, "launch is wrong."]], "Solve q * win + (1 - q) * lose = safe for q.", "q = (safe - lose) / (win - lose)\nq_even = round(q, 3)\nlaunch = estimate > q")
@code_t("information")
def k_evpi(rng):
    who, o, setup = table(rng)
    return task("k_evpi", "The upper limit for a study", f"For {who}, set `without` to the best expected value, `perfect` to the expected payoff if you see the state before you choose, and `evpi` to the difference. Round all three to 2.", setup, "without = \nperfect = \nevpi = ",
                [["round(float(without), 2)", ev(setup, "round(float((pay * prob).sum(axis=1).max()), 2)"), "without is wrong."], ["round(float(perfect), 2)", ev(setup, "round(float((pay.max() * prob).sum()), 2)"), "perfect is wrong: take the best option of each state first."], ["round(float(evpi), 2)", ev(setup, "round(float((pay.max() * prob).sum() - (pay * prob).sum(axis=1).max()), 2)"), "evpi is wrong."]], "(pay.max() * prob).sum()",
                "w = (pay * prob).sum(axis=1).max()\np = (pay.max() * prob).sum()\nwithout, perfect, evpi = round(w, 2), round(p, 2), round(p - w, 2)")
@code_t("information")
def k_post(rng):
    p = rng.choice(PROBS); like = [rng.choice([.1, .2, .3]), rng.choice([.4, .5, .6]), rng.choice([.7, .8, .9])]
    setup = PD + f"prob = pd.Series({dict(zip(['low', 'medium', 'high'], p))})\np_positive = pd.Series({dict(zip(['low', 'medium', 'high'], like))})      # chance of a positive result in each state"
    return task("k_post", "Update the chances", "The study comes back **negative**. Set `chance` to the overall probability of a negative result (rounded to 4), and `new` to a dictionary from state to its probability after this result (rounded to 3).", setup, "chance = \nnew = ",
                [["round(float(chance), 4)", ev(setup, "round(float((prob * (1 - p_positive)).sum()), 4)"), "chance is wrong."], ["{k: float(v) for k, v in new.items()}", ev(setup, "(lambda j: {k: round(float(v), 3) for k, v in (j / j.sum()).items()})(prob * (1 - p_positive))"), "new is wrong: divide by the overall chance."]], "joint = prob * (1 - p_positive)",
                "joint = prob * (1 - p_positive)\nchance = round(joint.sum(), 4)\nnew = {k: round(float(v), 3) for k, v in (joint / joint.sum()).items()}")
@code_t("information")
def k_evsi(rng):
    who, o, setup = table(rng); like = [rng.choice([.1, .2, .3]), rng.choice([.4, .5, .6]), rng.choice([.7, .8, .9])]; cost = rng.randrange(4, 40, 3) + .5
    setup += f"\np_positive = pd.Series({dict(zip(['low', 'medium', 'high'], like))})\ncost = {cost}"
    e = "(sum((pay * prob * l).sum(axis=1).max() for l in (p_positive, 1 - p_positive)) - (pay * prob).sum(axis=1).max())"
    return task("k_evsi", "Is the survey worth its price?", "A survey is positive with probability `p_positive` in each state, otherwise negative. After each result you take the best option. Set `evsi` to the expected value of the survey before its cost, rounded to 2, and `buy` to True if it is worth more than `cost`.", setup, "evsi = \nbuy = ",
                [["abs(round(float(evsi), 2))", ev(setup, f"abs(round(float({e}), 2))"), "evsi is wrong."], ["bool(buy)", ev(setup, f"bool({e} > cost)"), "buy is wrong."]], "(pay * prob * p_positive).sum(axis=1).max() is already weighted by the chance of a positive result",
                "with_survey = 0\nfor like in (p_positive, 1 - p_positive):\n    with_survey += (pay * prob * like).sum(axis=1).max()\nv = with_survey - (pay * prob).sum(axis=1).max()\nevsi = round(v, 2)\nbuy = v > cost")
@code_t("risk")
def k_ce(rng):
    who, o, setup = table(rng); R = rng.choice([80, 120, 200, 400, 900]); setup += f"\nR = {R}      # risk tolerance, thousand euros"; e = "(-R * np.log((np.exp(-pay / R) * prob).sum(axis=1)))"
    return task("k_ce", "Include the attitude to risk", f"Set `ce` to a dictionary from each option of {who} to its certainty equivalent −R × ln(Σ p × e^(−x / R)), rounded to 2. Set `choice` to the option with the highest one.", setup, "ce = \nchoice = ",
                [["{k: float(v) + 0.0 for k, v in ce.items()}", ev(setup, f"{{k: round(float(v), 2) + 0.0 for k, v in {e}.items()}}"), "ce is wrong."], ["choice", ev(setup, f"{e}.idxmax()"), "choice is wrong."]], "np.exp(-pay / R) works on the whole table", "c = -R * np.log((np.exp(-pay / R) * prob).sum(axis=1))\nce = {k: round(float(v), 2) for k, v in c.items()}\nchoice = c.idxmax()")
@code_t("risk")
def k_mc(rng):
    seed = rng.randint(1, 9999); cap = rng.choice([40, 50, 60]); fixed = cap * rng.choice([14, 16, 18]); w = rng.choice(["guests", "patients", "customers"])
    setup = f"import numpy as np\nrng = np.random.default_rng({seed})\nwanted = rng.triangular({cap // 3}, {cap - 5}, {cap * 2}, 5000)      # {w} who want to come, per day\nmargin = rng.triangular(15, 22, 30, 5000)      # euros per person\ncapacity, fixed = {cap}, {fixed}"
    pr = "(np.minimum(wanted, capacity) * margin - fixed)"
    return task("k_mc", "Read a simulation", f"The draws are ready, one for each run. The daily profit is served {w} × margin − fixed, and nobody above `capacity` can be served. Set `average` to the mean profit and `p10` to the 10% point (`np.percentile`), both rounded to 1, and `loss` to the share of runs with a profit below 0, rounded to 3.", setup, "average = \np10 = \nloss = ",
                [["round(float(average), 1)", ev(setup, f"round(float({pr}.mean()), 1)"), "average is wrong: did you limit each run to the capacity?"], ["round(float(p10), 1)", ev(setup, f"round(float(np.percentile({pr}, 10)), 1)"), "p10 is wrong."], ["round(float(loss), 3)", ev(setup, f"round(float(({pr} < 0).mean()), 3)"), "loss is wrong."]], "np.minimum(wanted, capacity)",
                "profit = np.minimum(wanted, capacity) * margin - fixed\naverage = round(profit.mean(), 1)\np10 = round(np.percentile(profit, 10), 1)\nloss = round((profit < 0).mean(), 3)")
@code_t("risk")
def k_torn(rng):
    u, p, c, f = rng.randrange(200, 600, 20), rng.randint(20, 40), rng.randint(6, 14), rng.randrange(2000, 5000, 100)
    setup = f"base = {{'units': {u}, 'price': {p}, 'cost': {c}, 'fixed': {f}}}\nranges = {{'units': ({u - rng.randrange(20, 150, 10)}, {u + rng.randrange(20, 150, 10)}), 'price': ({p - rng.randint(1, 5)}, {p + rng.randint(1, 5)}),\n          'cost': ({c - rng.randint(1, 4)}, {c + rng.randint(1, 4)}), 'fixed': ({f - rng.randrange(200, 1500, 100)}, {f + rng.randrange(200, 1500, 100)})}}\n\ndef profit(units, price, cost, fixed):\n    return units * (price - cost) - fixed"
    e = "{k: abs(profit(**{**base, k: b}) - profit(**{**base, k: a})) for k, (a, b) in ranges.items()}"
    return task("k_torn", "The bars of a tornado chart", "Move one input at a time to its low and its high value and keep the others at `base`. Set `swing` to a dictionary from input to the absolute difference between the two profits. Set `order` to the list of inputs from the largest swing to the smallest (ties by name).", setup, "swing = \norder = ",
                [["swing", ev(setup, e), "swing is wrong."], ["list(order)", ev(setup, f"(lambda s: sorted(s, key=lambda k: (-s[k], k)))({e})"), "order is wrong."]], "profit(**{**base, name: low}) replaces one input", "swing = {}\nfor name, (low, high) in ranges.items():\n    swing[name] = abs(profit(**{**base, name: high}) - profit(**{**base, name: low}))\norder = sorted(swing, key=lambda k: (-swing[k], k))")
@code_t("limits")
def k_news(rng):
    c, o, u = rng.randint(3, 9), rng.randint(1, 3), rng.randint(2, 9); d0 = rng.randint(10, 40); p = rng.choice([[.1, .2, .4, .2, .1], [.2, .3, .3, .1, .1], [.1, .1, .3, .3, .2], [.25, .25, .2, .2, .1]])
    setup = f"price, cost, back = {c + o + u}, {c + o}, {c}      # back: money for an unsold item\ndemand = {dict(zip(range(d0, d0 + 5), p))}      # number of items: probability"
    e = "{q: round(sum(p * (price * min(d, q) + back * max(q - d, 0) - cost * q) for d, p in demand.items()), 2) for q in demand}"
    return task("k_news", "How many should you order?", "For each order size in `demand`, work out the expected profit: price × sold + back × unsold − cost × ordered. Set `profits` to a dictionary from order size to expected profit, rounded to 2, and `best` to the order size with the highest one (ties: the smallest).", setup, "profits = \nbest = ",
                [["{int(k): float(v) for k, v in profits.items()} == " + repr(ev(setup, e)), True, "profits is wrong."], ["int(best)", ev(setup, f"(lambda s: min(s, key=lambda q: (-s[q], q)))({e})"), "best is wrong."]], "sold = min(d, q) and unsold = max(q - d, 0)",
                "profits = {}\nfor q in demand:\n    profits[q] = round(sum(p * (price * min(d, q) + back * max(q - d, 0) - cost * q) for d, p in demand.items()), 2)\nbest = min(profits, key=lambda q: (-profits[q], q))")
@code_t("limits")
def k_ratio(rng):
    c, o, u = rng.randint(2, 9), rng.randint(1, 9), rng.randint(2, 20); m, s = rng.randrange(100, 900, 50), rng.randrange(20, 90, 10)
    setup = f"from scipy import stats\nprice, cost, back = {c + o + u}, {c + o}, {c}\nmean, sd = {m}, {s}      # demand is about normal"; r = "(price - cost) / (price - back)"
    return task("k_ratio", "Order with the critical ratio", "Set `ratio` to Cu / (Cu + Co), rounded to 3, where Cu = price − cost and Co = cost − back. Set `order` to the demand that is covered with this (unrounded) probability, rounded to a whole number.", setup, "ratio = \norder = ",
                [["round(float(ratio), 3)", ev(setup, f"round({r}, 3)"), "ratio is wrong."], ["int(order)", ev(setup, f"int(round(float(stats.norm.ppf({r}, mean, sd))))"), "order is wrong."]], "stats.norm.ppf(probability, mean, sd)", "under, over = price - cost, cost - back\nr = under / (under + over)\nratio = round(r, 3)\norder = round(stats.norm.ppf(r, mean, sd))")
@code_t("limits")
def k_lp(rng):
    while True:
        a, b = [rng.choice([1, 2, 3]), rng.choice([1, 2, 3, 4])], [rng.choice([1, 2, 3, 4]), rng.choice([1, 2, 3])]; x, y = rng.randint(5, 25), rng.randint(5, 25); g, h = rng.randint(1, 9), rng.randint(1, 9)
        if a[0] * b[1] != a[1] * b[0]: break
    profit = [g * a[0] + h * b[0], g * a[1] + h * b[1]]; hours = [a[0] * x + a[1] * y, b[0] * x + b[1] * y]   # built so that both limits are used fully at (x, y)
    setup = f"from scipy.optimize import linprog\nprofit = {profit}          # euros for one unit of A and one unit of B\nhours = [{a}, {b}]    # machine hours, then staff hours, for one unit of A and B\navailable = {hours}"
    return task("k_lp", "The best weekly plan", "Use `linprog` to find how many units of A and B give the most profit within the available hours. Set `plan` to the list of the two amounts and `total` to the profit. Round everything to 1.", setup, "plan = \ntotal = ",
                [["[round(float(v), 1) + 0.0 for v in plan]", [float(x), float(y)], "plan is wrong: linprog minimises, so change the sign of the profit."], ["round(float(total), 1)", float(profit[0] * x + profit[1] * y), "total is wrong."]], "linprog(c=[-v for v in profit], A_ub=hours, b_ub=available)", "r = linprog(c=[-v for v in profit], A_ub=hours, b_ub=available)\nplan = [round(float(v), 1) for v in r.x]\ntotal = round(-r.fun, 1)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
