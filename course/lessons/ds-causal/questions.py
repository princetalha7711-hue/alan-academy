# Data Science lesson 17 (causal analysis for business): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PD = "import numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
THINGS = [("a coupon", "customers", "monthly spend", "euros"), ("a reminder text", "patients", "visits kept", "visits"), ("a training course", "sellers", "weekly sales", "sales"), ("a newsletter", "readers", "monthly orders", "orders")]
def tie(v, d=2): return abs(v * 10 ** d % 1 - .5) < 1e-6      # a value that could round either way
def pick(rng, right, opts): return [o for o in opts if o != right]

# ---------------- multiple choice ----------------
@mcq_t("question")
def m_bias(rng):
    t, who, y, u = rng.choice(THINGS); eff, bias = rng.sample(range(4, 24), 2); gap = eff + bias
    return finish(rng, "m_bias", f"{who.capitalize()} with {t} have {gap} more {u} ({y}) than the others. Without it they would still have {bias} more. What is the effect on them?", "", f"{eff}", [f"{gap}", f"{bias}" if bias != gap else f"{bias + 1}", f"{gap + bias}"], f"Simple gap = ATT + selection bias, so the effect is {gap} − {bias}.")
@mcq_t("question")
def m_which(rng):
    case, a = rng.choice([("Was the course worth its price for the staff who took it?", "ATT"), ("Did the coupon pay off among the customers who used it?", "ATT"), ("Should we give the coupon to every customer?", "ATE"), ("What would happen if all clinics got the new system?", "ATE")])
    return finish(rng, "m_which", f"Which quantity answers this question: **{case}**", "", a, pick(rng, a, ["ATT", "ATE", "The selection bias", "The simple gap between the groups"]), "The ATT is about those who got the treatment. The ATE is about everybody.")
@mcq_t("question")
def m_role(rng):
    case, a = rng.choice([("past spend, which makes people join and also spend more now", "Confounder: hold it constant"), ("age, which affects both joining and spending", "Confounder: hold it constant"), ("number of visits, which the programme increases and which raises spend", "Mediator: leave it out for the whole effect"), ("app use, which the programme increases and which raises spend", "Mediator: leave it out for the whole effect"),
                          ("answering a survey, which members and big spenders do more often", "Collider: leave it out"), ("a prize for the most active members with the highest spend", "Collider: leave it out")])
    return finish(rng, "m_role", f"You study the effect of joining a programme on spend. What do you do with this column: **{case}**?", "", a, pick(rng, a, ["Confounder: hold it constant", "Mediator: leave it out for the whole effect", "Collider: leave it out", "Hold it constant only if its correlation with spend is above 0.5"]), "Cause of both: confounder. On the way: mediator. Result of both: collider.")
@mcq_t("question")
def m_more(rng):
    n = rng.choice(["10,000", "100,000", "2 million"]); t, who, y, u = rng.choice(THINGS)
    return finish(rng, "m_more", f"{who.capitalize()} choose for themselves whether to take {t}. You collect {n} rows instead of 1,000. What happens to the selection bias?", "", "It stays, and the wrong answer looks more exact", ["It shrinks towards zero", "It changes its sign", "It disappears if the new rows are collected in the same way as the old ones"], "More rows reduce random error only. The groups still differ from the start.")
@mcq_t("question")
def m_collider(rng):
    a, b, s = rng.choice([("location", "food quality", "restaurants that survived five years"), ("experience", "test result", "applicants who were hired"), ("price", "design", "products that became bestsellers"), ("fitness", "talent", "players in a top team")])
    return finish(rng, "m_collider", f"Among **{s}**, {a} and {b} have a negative correlation. In the full population they have none. Why?", "", "Selecting on a result of both creates a false link", [f"A better {a} makes the {b} worse", "The sample is too small for any correlation", f"The {b} was measured before the {a}, so the order of the columns is wrong"], "The selection is a collider: a weak value in one must be made up by a strong value in the other.")
@mcq_t("did")
def m_did(rng):
    a, b = rng.randint(40, 90), rng.randint(40, 90); eff, tr = rng.choice([-6, -4, 5, 7, 9]), rng.choice([3, 4, 6, 8]); a2, b2 = a + tr + eff, b + tr
    q = f"Treated shops: {a} before, {a2} after. Control shops: {b} before, {b2} after. What is the DiD estimate?"
    return finish(rng, "m_did", q, "", f"{eff:+d}", [f"{x:+d}" for x in dict.fromkeys([a2 - a, a2 - b2, a2 - a + b2 - b, tr, -eff, eff + 1]) if x != eff], f"({a2} − {a}) − ({b2} − {b}) = {eff}.")
@mcq_t("did")
def m_expect(rng):
    a, b, tr = rng.randint(50, 200), rng.randint(50, 200), rng.randint(5, 20)
    return finish(rng, "m_expect", f"The treated group was at {a} before. The control group went from {b} to {b + tr}. Under parallel trends, what would the treated group be at **without** the treatment?", "", f"{a + tr}", [f"{x}" for x in dict.fromkeys([b + tr, a, a - tr, a + 2 * tr]) if x != a + tr], f"It would change by the same amount as the control group: {a} + {tr}.")
@mcq_t("did")
def m_level(rng):
    k = rng.choice(["twice", "three times", "half"]); w = rng.choice(["shops", "clinics", "branches"])
    return finish(rng, "m_level", f"Before the start, the treated {w} always had {k} the sales of the control {w}, but both grew by the same amount each month. Is DiD possible?", "", "Yes: the changes were alike, and that is what counts", ["No: both groups must start at the same level", "No: the groups were not chosen by a coin", "Yes, but only after the larger group has been divided until both of the averages are equal"], "DiD removes fixed differences in level. It needs similar changes.")
@mcq_t("did")
def m_placebo(rng):
    m = rng.randint(2, 6); e = rng.choice([3, 5, 8]); ok = rng.random() < .5
    r = f"an effect of {e}, with an interval from {e - 2} to {e + 2}" if not ok else f"an effect of 0.2, with an interval from −0.9 to 1.3"
    a = "The groups were already moving apart, so the main result is in doubt" if not ok else "No sign of different trends, which supports the main result"
    return finish(rng, "m_placebo", f"You pretend that a programme began {m} months before its real start and use only data from before the real start. You find {r}. What does it tell you?", "", a, ["No sign of different trends, which supports the main result" if not ok else "The groups were already moving apart, so the main result is in doubt", "The programme has no effect at all", "The programme worked before it existed, so its true effect is the sum of both of the estimates"], "The true effect in that period is zero. A clear effect there is a warning; none is good news, but not proof.")
@mcq_t("did")
def m_unit(rng):
    s, w = rng.choice([20, 40, 60]), rng.choice([30, 52, 90])
    return finish(rng, "m_unit", f"You have {s} shops with {w} days each, before and after a change. How do you get an honest interval for the DiD?", "", f"Compare {s} changes, one per shop", [f"Treat {s * w * 2:,} rows as independent", "Keep only the largest shop in each group", f"Compare {w} changes, one per day, because there are more days than shops in the data"], "Days of the same shop are related, so the shop is the unit.")
@mcq_t("matching")
def m_att(rng):
    e1, e2 = rng.sample(range(2, 13), 2); p = rng.choice([.7, .8, .9]); att = p * e1 + (1 - p) * e2; ate = (e1 + e2) / 2
    opts = [f"{x:.1f}" for x in (ate, (1 - p) * e1 + p * e2, e1 + e2)]; opts = list(dict.fromkeys(o for o in opts if o != f"{att:.1f}")) + [f"{att + 1.7:.1f}"]
    return finish(rng, "m_att", f"A programme adds {e1} euros for heavy shoppers and {e2} for light ones. {p:.0%} of the **members** are heavy, but only half of all customers are. What is the ATT?", "", f"{att:.1f}", opts, f"Use the members' mix: {p:g} × {e1} + {1 - p:.1f} × {e2} = {att:.1f}.")
@mcq_t("matching")
def m_ipw(rng):
    p = rng.choice([.1, .2, .25, .4, .8]); joined = rng.random() < .5; w = 1 / p if joined else 1 / (1 - p)
    opts = [f"{x:.2f}" for x in (1 / (1 - p) if joined else 1 / p, p, 1 - p, 1.0) if f"{x:.2f}" != f"{w:.2f}"]
    return finish(rng, "m_ipw", f"A customer had {'an' if p == .8 else 'a'} {p:.0%} chance to join and **{'joined' if joined else 'did not join'}**. What is the weight for the ATE in inverse probability weighting?", "", f"{w:.2f}", opts, f"1 divided by the probability of the group they are in: 1 / {p if joined else round(1 - p, 2):g}.")
@mcq_t("matching")
def m_smd(rng):
    v = rng.choice([.31, .45, .62, -.38]); g = rng.choice([.02, -.04, .06]); c = rng.choice(["age", "past spend", "visits"]); good = rng.random() < .5
    x = g if good else v; a = "The groups are well balanced on this column" if good else "The groups still differ clearly on this column"
    return finish(rng, "m_smd", f"After matching, the standardised mean difference of {c} is {x}. What does it say?", "", a, ["The groups still differ clearly on this column" if good else "The groups are well balanced on this column", f"The effect of the treatment is {x}", f"The groups are balanced on every column, including the ones that nobody measured"], "An absolute value below 0.1 is the usual rule of thumb for good balance.")
@mcq_t("matching")
def m_score(rng):
    what = rng.choice(["a loyalty programme", "a gold card club", "a savings plan", "an app for regular customers", "a newsletter"]); good = rng.sample(["age", "spend in the year before", "home region", "visits in the year before", "distance to the shop", "year of the first order"], 3); bad = rng.choice(["points collected in the programme", "spend in the month after joining", "satisfaction with the programme", "emails received as a member"])
    return finish(rng, "m_score", f"Which column must **stay out** of a propensity score for joining {what}?", "", bad.capitalize(), [g.capitalize() + rng.choice(["", " (known before joining)"]) for g in good], "It comes after joining. The score may use only things that were fixed before the treatment.")
@mcq_t("matching")
def m_limit(rng):
    h = rng.choice(["income", "motivation", "family size", "plans to move house"])
    return finish(rng, "m_limit", f"All measured columns are balanced after weighting, but **{h}** was never recorded and may affect both joining and spend. What follows?", "", "The estimate can still be biased", ["The estimate is correct", f"The weights include {h}", f"The problem disappears if you collect more rows without {h}, because the averages settle down"], "Matching and weighting deal only with the columns you give them.")
@mcq_t("natural")
def m_rd(rng):
    c = rng.choice([50, 100, 500, 600]); w = max(2, c // 50); t = rng.choice(["a gold card", "free delivery", "a lower interest rate"])
    return finish(rng, "m_rd", f"Customers with a score of {c} or more get {t}. Which comparison is the fairest?", "", f"Scores {c - w} to {c - 1} with scores {c} to {c + w - 1}", [f"All scores below {c} with all from {c} up", "The top ten customers with the bottom ten", "Users with non-users"], "Just around the limit people are nearly alike, except for the treatment.")
@mcq_t("natural")
def m_wald(rng):
    share = rng.choice([.2, .25, .4, .5]); eff = rng.choice([8, 10, 12, 20]); itt = eff * share; b = rng.choice([.05, .1])
    return finish(rng, "m_wald", f"A random half was invited to use an app. App use: {b + share:.0%} with an invitation, {b:.0%} without. Mean spend is {itt:g} euros higher among the invited. What is the Wald estimate of the app's effect?", "", f"{eff} euros", [f"{itt:g} euros", f"{itt * share:.2g} euros", f"{itt / (b + share) + .3:.1f} euros"], f"{itt:g} / {share:g} = {eff}.")
@mcq_t("natural")
def m_iv(rng):
    case, a = rng.choice([("the invitation also contains a 10-euro voucher", "It affects spend in a second way"), ("the invitation letter also announces a sale", "It affects spend in a second way"), ("the invitation raises app use from 10% to 11%", "The push is too weak"), ("almost nobody reacts to the invitation", "The push is too weak"), ("staff invited the customers they liked best", "The push is not random")])
    return finish(rng, "m_iv", f"An invitation is used as an instrument for app use. What is the problem if **{case}**?", "", a, pick(rng, a, ["It affects spend in a second way", "The push is too weak", "The push is not random", "There is none, since an invitation that is sent by letter is always a valid instrument"]), "An instrument must be as good as random, must really push, and must touch the outcome only through the treatment.")
@mcq_t("natural")
def m_band(rng):
    lim = rng.choice([50, 100, 200, 500]); wide = rng.random() < .5; a = "Less noise, but more risk that the line does not fit" if wide else "More noise, but people who are more alike"
    return finish(rng, "m_band", f"A shop gives a card to everyone with {lim} euros or more. In the regression discontinuity you make the window around {lim} much **{'wider' if wide else 'narrower'}**. What do you get?", "", a, ["More noise, but people who are more alike" if wide else "Less noise, but more risk that the line does not fit", "The same result, because the limit has not moved", "An effect that holds for all people, also for those who are very far away from the limit"], "Width is a trade-off between noise and bias. Show several widths.")
@mcq_t("natural")
def m_pile(rng):
    a, b = rng.randint(30, 60), rng.randint(180, 300); c = rng.choice([100, 200, 500])
    return finish(rng, "m_pile", f"Customers with {c} euros or more get a bonus. You count {a} customers just below {c} and {b} just above. What should worry you?", "", "People may place themselves above the limit", ["The effect of the bonus must be negative", "There are too many customers in the data", "Nothing, since a limit always has many more people on its upper side than on its lower side"], "A sudden pile on one side suggests that people know the rule and act on it, so the sides differ.")
@mcq_t("trust")
def m_hidden(rng):
    d, g = rng.choice([.1, .2, .3, .4]), rng.choice([10, 15, 20, 30]); e = rng.randint(9, 15); b = d * g; left = e - b
    return finish(rng, "m_hidden", f"Your estimate is {e} euros. A feature that you did not measure is {d * 100:.0f} points more common among members and adds {g} euros. What is left of the effect?", "", f"{left:g} euros", [f"{e + b:g} euros", f"{b + .5:g} euros", f"{e:g} euros"], f"Bias = {d:g} × {g} = {b:g}, and {e} − {b:g} = {left:g}.")
@mcq_t("trust")
def m_outcome(rng):
    t, good, bad = rng.choice([("a loyalty programme that starts this month", "Spend in the year before the start", ["Spend next month", "Visits next month", "Points used in the first year after the start"]), ("a flu campaign", "Number of broken arms", ["Days ill with flu", "Visits to the doctor for flu", "Working days missed in winter because of a fever"]), ("a new website design from 1 May", "Sales in April", ["Sales in June", "Time on the site in May", "Share of visitors in May who come back within a week"]), ("free delivery that starts on 1 June", "Orders in May", ["Orders in June", "Mean basket size in July", "Share of customers who order twice in the summer"]), ("a new training course for sellers", "Sales in the month before the course", ["Sales after the course", "Calls made after the course", "Bonus paid at the end of the year after the course"])])
    return finish(rng, "m_outcome", f"Which is a good **placebo outcome** for {t}?", "", good, bad, "The treatment cannot have changed it, so any effect found there shows a hidden difference.")
@mcq_t("trust")
def m_range(rng):
    c = rng.randint(4, 8); k = rng.randrange(3); lo, hi = [(c + 1, c + 6), (c - 4, c - 1), (c - 3, c + 4)][k]; opts = ["Keep it: the whole range is above the cost", "Stop it: the whole range is below the cost", "Test it: the cost lies inside the range"]
    return finish(rng, "m_range", f"A programme costs {c} euros per customer. Its effect has a 95% interval from {lo} to {hi} euros. What do you recommend?", "", opts[k], pick(rng, opts[k], opts) + [f"Keep it: the middle of the range, {(lo + hi) / 2:g}, is a positive number, so it earns money"], "Compare the whole range with the cost, not only the middle and not only zero.")
@mcq_t("trust")
def m_method(rng):
    M = ["Difference-in-differences", "Regression discontinuity", "A randomised experiment", "Random invitation and the Wald ratio"]
    case, k = rng.choice([("Free delivery started in one region in May. You have data from before and after, for two regions.", 0), ("One clinic got a new system in March and a similar clinic did not. You have two years of data.", 0), ("Everyone with 500 points or more got an upgrade.", 1), ("A discount goes to all orders of 100 euros or more, and customers do not know the rule.", 1), ("You plan a new email design and can choose who receives it.", 2), ("A new price label can be placed in any of your 90 shops.", 2), ("You can invite patients to a course, but nobody has to come. You want the effect of the course.", 3), ("Customers decide themselves if they install an app, but you can send a reminder to a random half.", 3)])
    return finish(rng, "m_method", f"Which method fits best? **{case}**", "", M[k], pick(rng, M[k], M), "Ask who or what decided about the treatment. The answer points to the method.")
@mcq_t("trust")
def m_words(rng):
    n = rng.choice([25, 38, 41, 52]); e = rng.choice([4, 6, 7])
    return finish(rng, "m_words", f"Members spend {n} euros more than others. After matching and a passed placebo test, the effect is about {e}. Which sentence is fit for a manager?", "", f"The programme brings in about {e} euros; most of the gap was there before", [f"The programme brings in {n} euros per member", f"The programme brings in about {e} euros, and this has now been proved beyond any doubt", "The weighted estimate is significant"], "Give the causal estimate in plain words, explain the simple gap, and do not claim proof.")

# ---------------- coding ----------------
@code_t("question")
def k_po(rng):
    n = rng.choice([6, 7, 8]); y0 = [rng.randrange(10, 95) for _ in range(n)]; y1 = [v + rng.randint(-2, 9) for v in y0]; t = [1, 1, 0, 0] + [rng.randint(0, 1) for _ in range(n - 4)]; rng.shuffle(t)
    setup = PD + f"df = pd.DataFrame({{'without': {y0}, 'with': {y1}, 'treated': {t}}})"
    return task("k_po", "Two futures", "The table shows both futures of each customer. Set `ate` to the mean effect over all rows, `att` to the mean effect over the treated, and `naive` to what you would see in reality: the mean of `with` for the treated minus the mean of `without` for the others. Round all three to 2.", setup, "ate = \natt = \nnaive = ",
                [["float(ate)", ev(setup, "float(round((df['with'] - df['without']).mean(), 2))"), "ate is wrong."], ["float(att)", ev(setup, "float(round((df['with'] - df['without'])[df.treated == 1].mean(), 2))"), "att is wrong."], ["float(naive)", ev(setup, "float(round(df.loc[df.treated == 1, 'with'].mean() - df.loc[df.treated == 0, 'without'].mean(), 2))"), "naive is wrong."]],
                "effect = df['with'] - df['without']", "effect = df['with'] - df['without']\nt = df['treated'] == 1\nate = round(effect.mean(), 2)\natt = round(effect[t].mean(), 2)\nnaive = round(df.loc[t, 'with'].mean() - df.loc[~t, 'without'].mean(), 2)")
@code_t("question")
def k_selbias(rng):
    seed = rng.randint(1, 9999); eff = rng.choice([3, 5, 8])
    setup = PD + f"rng = np.random.default_rng({seed})\nbase = rng.normal(50, 15, 400)                           # spend without a coupon\ntreated = base + rng.normal(0, 10, 400) > 50           # big spenders take it more often\nspend = base + {eff} * treated"
    return task("k_selbias", "Measure the head start", "`base` is the spend without a coupon, `spend` is what we see and `treated` is a True/False array. Set `gap` to the difference in mean `spend` (treated − others) and `bias` to the difference in mean `base`. Set `effect` to gap − bias. Round all three to 2, from the unrounded values.", setup, "gap = \nbias = \neffect = ",
                [["float(gap)", ev(setup, "float(round(spend[treated].mean() - spend[~treated].mean(), 2))"), "gap is wrong."], ["float(bias)", ev(setup, "float(round(base[treated].mean() - base[~treated].mean(), 2))"), "bias is wrong."], ["round(float(effect), 2)", float(eff), "effect is wrong."]],
                "spend[treated].mean() - spend[~treated].mean()", "g = spend[treated].mean() - spend[~treated].mean()\nb = base[treated].mean() - base[~treated].mean()\ngap, bias, effect = round(g, 2), round(b, 2), round(g - b, 2)")
@code_t("question")
def k_roles(rng):
    pool = [("age", True, False), ("past_spend", True, False), ("region", True, False), ("visits_after", False, False), ("satisfaction_after", False, False), ("bonus_paid", False, False), ("shoe_size", True, True), ("browser_version", True, True)]
    c = rng.sample(pool, 6); d = {n: {"before_treatment": b, "affects_treatment": (b and not z) or False, "affects_outcome": not z} for n, b, z in c}
    d[c[0][0]]["affects_treatment"] = d[c[0][0]]["before_treatment"]
    return task("k_roles", "Choose the columns from the diagram", "`columns` describes what you know about each column. Set `keep` to the sorted list of names to hold constant: columns that were fixed before the treatment **and** affect the treatment **and** affect the outcome.", f"columns = {d}", "keep = ",
                [["list(keep)", sorted(n for n, v in d.items() if all(v.values())), "keep is wrong."]], "all(info.values()) is True when all three are True", "keep = sorted(name for name, info in columns.items() if info['before_treatment'] and info['affects_treatment'] and info['affects_outcome'])")
@code_t("did")
def k_did(rng):
    a, b = rng.randint(80, 150), rng.randint(60, 120); rows = [(g, p, v + rng.randint(-6, 6)) for g, p, v in [("north", "before", a), ("north", "after", a + rng.randint(8, 25)), ("south", "before", b), ("south", "after", b + rng.randint(2, 9))] for _ in range(rng.randint(3, 4))]; rng.shuffle(rows)
    setup = PD + f"df = pd.DataFrame({rows}, columns=['region', 'period', 'sales'])"
    return task("k_did", "Difference-in-differences", "The north got free delivery and the south did not. Set `did` to the change of the north's mean sales minus the change of the south's mean sales. Set `expected` to the mean that the north would have had `after`, if it had changed like the south. Round both to 2.", setup, "did = \nexpected = ",
                [["float(did)", ev(setup, "(lambda m: float(round((m['north', 'after'] - m['north', 'before']) - (m['south', 'after'] - m['south', 'before']), 2)))(df.groupby(['region', 'period']).sales.mean())"), "did is wrong."], ["float(expected)", ev(setup, "(lambda m: float(round(m['north', 'before'] + m['south', 'after'] - m['south', 'before'], 2)))(df.groupby(['region', 'period']).sales.mean())"), "expected is wrong."]],
                "m = df.groupby(['region', 'period'])['sales'].mean(); then m['north', 'after']", "m = df.groupby(['region', 'period'])['sales'].mean()\nnorth = m['north', 'after'] - m['north', 'before']\nsouth = m['south', 'after'] - m['south', 'before']\ndid = round(north - south, 2)\nexpected = round(m['north', 'before'] + south, 2)")
@code_t("did")
def k_didci(rng):
    seed = rng.randint(1, 9999); e = rng.choice([0, 4, 8]); n = rng.choice([24, 30, 40])
    setup = PD + f"rng = np.random.default_rng({seed})\ntreated = np.repeat([1, 0], {n // 2})\nbefore = rng.normal(100, 15, {n})\nafter = before + 5 + {e} * treated + rng.normal(0, 6, {n})\nshops = pd.DataFrame({{'treated': treated, 'before': before, 'after': after}})"
    c = "(lambda c: (c[shops.treated == 1].mean() - c[shops.treated == 0].mean(), (c[shops.treated == 1].var() / (shops.treated == 1).sum() + c[shops.treated == 0].var() / (shops.treated == 0).sum()) ** 0.5))(shops.after - shops.before)"
    return task("k_didci", "One change per shop", "Work out one change per shop (after − before). Set `did` to the difference of the mean changes, and `ci` to (did − 1.96 SE, did + 1.96 SE), with SE = √(var₁/n₁ + var₀/n₀) of the changes (ddof=1). Round all results to 2, only at the end.", setup, "did = \nci = ",
                [["float(did)", ev(setup, f"float(round({c}[0], 2))"), "did is wrong."], ["[float(v) for v in ci]", ev(setup, f"[float(round({c}[0] + k * 1.96 * {c}[1], 2)) for k in (-1, 1)]"), "ci is wrong."]],
                "change = shops['after'] - shops['before']; change[mask].var() uses ddof=1", "change = shops['after'] - shops['before']\na, b = change[shops['treated'] == 1], change[shops['treated'] == 0]\nd = a.mean() - b.mean()\nse = (a.var() / len(a) + b.var() / len(b)) ** 0.5\ndid = round(d, 2)\nci = (round(d - 1.96 * se, 2), round(d + 1.96 * se, 2))")
@code_t("did")
def k_plac(rng):
    s = rng.choice([1, 2]); up = rng.choice([0, 2, 3]); t = [100 + (s + up) * i + rng.randint(-1, 1) for i in range(8)]; c = [80 + s * i + rng.randint(-1, 1) for i in range(8)]
    setup = PD + f"treated = np.array({t})      # months 1 to 8\ncontrol = np.array({c})\nmonth = np.arange(1, 9)"
    e = "(lambda f, lo, hi: float(round((treated[(month >= f) & (month <= hi)].mean() - treated[(month >= lo) & (month < f)].mean()) - (control[(month >= f) & (month <= hi)].mean() - control[(month >= lo) & (month < f)].mean()), 2)))"
    return task("k_plac", "A placebo test in time", "The programme started in month 7. Write `did(start, end, first)`: the DiD that compares the mean of months `first` to `end` with the mean of months `start` to `first − 1`, rounded to 2. Then set `real` to `did(5, 8, 7)` and `placebo` to `did(3, 6, 5)`.", setup, "def did(start, end, first):\n    pass\n\nreal = \nplacebo = ".replace("real = \nplacebo = ", "real = did(5, 8, 7)\nplacebo = did(3, 6, 5)"),
                [["float(real)", ev(setup, e + "(7, 5, 8)"), "real is wrong."], ["float(placebo)", ev(setup, e + "(5, 3, 6)"), "placebo is wrong."], ["float(did(1, 4, 3))", ev(setup, e + "(3, 1, 4)"), "did(1, 4, 3) is wrong."]],
                "after = (month >= first) & (month <= end)", "def did(start, end, first):\n    a = (month >= first) & (month <= end)\n    b = (month >= start) & (month < first)\n    return round(float((treated[a].mean() - treated[b].mean()) - (control[a].mean() - control[b].mean())), 2)\n\nreal = did(5, 8, 7)\nplacebo = did(3, 6, 5)")
@code_t("matching")
def k_exact(rng):
    seg = rng.sample(["new", "light", "regular", "heavy", "student"], 3)
    while True:
        rows = []; e = []; n1 = []; n = []
        for i, s in enumerate(seg):
            b = [20, 50, 90][i]; o = [b + rng.randint(-5, 5) for _ in range(rng.randint(2, 5))]; m = [b + rng.randint(1, 12) for _ in range(rng.randint(2, 5))]
            rows += [(s, 0, v) for v in o] + [(s, 1, v) for v in m]; e.append(sum(m) / len(m) - sum(o) / len(o)); n1.append(len(m)); n.append(len(m) + len(o))
        if not any(tie(sum(a * w for a, w in zip(e, k)) / sum(k)) for k in (n1, n)): break
    rng.shuffle(rows); setup = PD + f"df = pd.DataFrame({rows}, columns=['segment', 'member', 'spend'])"
    c = "(lambda m, n: (m[1] - m[0], n[1], n[0] + n[1]))(df.pivot_table(index='segment', columns='member', values='spend'), df.groupby(['segment', 'member']).size().unstack())"
    return task("k_exact", "Same segment, fair comparison", "Inside each segment, take the mean spend of members minus the mean of non-members. Set `att` to the average of these differences weighted by the number of **members**, and `ate` to the average weighted by **all** customers of the segment. Round both to 2.", setup, "att = \nate = ",
                [["float(att)", ev(setup, f"(lambda z: float(round((z[0] * z[1]).sum() / z[1].sum(), 2)))({c})"), "att is wrong."], ["float(ate)", ev(setup, f"(lambda z: float(round((z[0] * z[2]).sum() / z[2].sum(), 2)))({c})"), "ate is wrong."]],
                "df.pivot_table(index='segment', columns='member', values='spend') gives the means", "m = df.pivot_table(index='segment', columns='member', values='spend')\nn = df.groupby(['segment', 'member']).size().unstack()\neffect = m[1] - m[0]\natt = round((effect * n[1]).sum() / n[1].sum(), 2)\ntotal = n[0] + n[1]\nate = round((effect * total).sum() / total.sum(), 2)")
@code_t("matching")
def k_ipw(rng):
    n = rng.randint(8, 10); p = [rng.choice([.2, .25, .4, .5, .8]) for _ in range(n)]; t = [1, 1, 1, 0, 0, 0] + [rng.randint(0, 1) for _ in range(n - 6)]; y = [round(30 + 40 * q + 5 * k + rng.randint(-5, 5)) for q, k in zip(p, t)]
    setup = PD + f"score = np.array({p})      # chance to join\nmember = np.array({t})\nspend = np.array({y})"
    w = "np.where(member == 1, 1 / score, 1 / (1 - score))"
    return task("k_ipw", "Weight by one over the chance", "Set `w` to the ATE weights: 1 / score for members and 1 / (1 − score) for the others, as a list rounded to 3. Set `effect` to the weighted mean spend of members minus the weighted mean of the others, from the unrounded weights, rounded to 2.", setup, "w = \neffect = ",
                [["[float(v) for v in w]", ev(setup, f"[float(v) for v in {w}.round(3)]"), "w is wrong."], ["float(effect)", ev(setup, f"(lambda w, m: float(round(np.average(spend[m], weights=w[m]) - np.average(spend[~m], weights=w[~m]), 2)))({w}, member == 1)"), "effect is wrong."]],
                "np.where(member == 1, 1 / score, 1 / (1 - score)) and np.average(x, weights=...)", "m = member == 1\nx = np.where(m, 1 / score, 1 / (1 - score))\neffect = round(np.average(spend[m], weights=x[m]) - np.average(spend[~m], weights=x[~m]), 2)\nw = x.round(3).tolist()")
@code_t("matching")
def k_smd(rng):
    seed = rng.randint(1, 9999); d = rng.choice([1, 2, 3]); setup = PD + f"rng = np.random.default_rng({seed})\nmember = np.repeat([1, 0], [30, 50])\ndf = pd.DataFrame({{'member': member, 'age': (45 + {d} * member + rng.normal(0, 10, 80)).round(), 'visits': rng.poisson(4 + {d} * member), 'orders': rng.poisson(3, 80)}})"
    s = "{c: float(round((df[df.member == 1][c].mean() - df[df.member == 0][c].mean()) / ((df[df.member == 1][c].var() + df[df.member == 0][c].var()) / 2) ** 0.5, 2)) for c in ['age', 'visits', 'orders']}"
    return task("k_smd", "The balance table", "Set `smd` to a dictionary from `'age'`, `'visits'` and `'orders'` to the standardised mean difference, (mean of members − mean of others) / √((var₁ + var₀) / 2), with ddof=1, rounded to 2. Set `bad` to the list of columns, in that order, whose rounded value is **more than 0.1** away from zero.", setup, "smd = \nbad = ",
                [["{k: float(v) + 0.0 for k, v in smd.items()}", {k: v + 0.0 for k, v in ev(setup, s).items()}, "smd is wrong."], ["list(bad)", [k for k, v in ev(setup, s).items() if abs(v) > .1], "bad is wrong."]],
                "a, b = df[df['member'] == 1], df[df['member'] == 0]", "a, b = df[df['member'] == 1], df[df['member'] == 0]\nsmd = {c: round(float((a[c].mean() - b[c].mean()) / ((a[c].var() + b[c].var()) / 2) ** 0.5), 2) for c in ['age', 'visits', 'orders']}\nbad = [c for c, v in smd.items() if abs(v) > 0.1]")
@code_t("natural")
def k_rd(rng):
    seed = rng.randint(1, 9999); c = rng.choice([50, 100, 200]); w = c // 5; e = rng.choice([8, 12, 20])
    setup = PD + f"rng = np.random.default_rng({seed})\nscore = rng.uniform(0, {2 * c}, 600).round(1)\nspend = (30 + 0.3 * score + {e} * (score >= {c}) + rng.normal(0, 8, 600)).round(1)"
    f = f"(lambda lo, hi, at: np.polyval(np.polyfit(score[(score >= lo) & (score <= hi)], spend[(score >= lo) & (score <= hi)], 1), at))"
    r = f"float(round({f}({c}, {c + w}, {c}) - (lambda m: np.polyval(np.polyfit(score[m], spend[m], 1), {c}))((score >= {c - w}) & (score < {c})), 2))"
    return task("k_rd", "The jump at the limit", f"Customers with a score of {c} or more get a card. Fit one line to the scores from {c - w} (included) to {c} (not included), and one to the scores from {c} to {c + w} (both included). Set `jump` to the value of the upper line at {c} minus the value of the lower line at {c}, rounded to 2. Set `used` to the number of customers in both windows together.", setup, "jump = \nused = ",
                [["float(jump)", ev(setup, r), "jump is wrong."], ["int(used)", ev(setup, f"int(((score >= {c - w}) & (score <= {c + w})).sum())"), "used is wrong."]],
                f"np.polyval(np.polyfit(score[m], spend[m], 1), {c})", f"low = (score >= {c - w}) & (score < {c})\nhigh = (score >= {c}) & (score <= {c + w})\nat = lambda m: np.polyval(np.polyfit(score[m], spend[m], 1), {c})\njump = round(at(high) - at(low), 2)\nused = int(low.sum() + high.sum())")
@code_t("natural")
def k_wald(rng):
    seed = rng.randint(1, 9999); e = rng.choice([6, 10, 15]); b = rng.choice([.05, .1, .2])
    setup = PD + f"rng = np.random.default_rng({seed})\ninvited = rng.integers(0, 2, 500)\napp = (rng.random(500) < {b} + 0.4 * invited).astype(int)\nspend = 50 + {e} * app + rng.normal(0, 10, 500)\ndf = pd.DataFrame({{'invited': invited, 'app': app, 'spend': spend}})"
    d = "(lambda c: df[df.invited == 1][c].mean() - df[df.invited == 0][c].mean())"
    return task("k_wald", "The effect of the app from a random invitation", "Set `itt` to the difference in mean `spend` between invited and not invited customers, `extra_use` to the same difference in mean `app`, and `wald` to the ratio of the two unrounded values. Round `itt` and `wald` to 2 and `extra_use` to 3.", setup, "itt = \nextra_use = \nwald = ",
                [["float(itt)", ev(setup, f"float(round({d}('spend'), 2))"), "itt is wrong."], ["float(extra_use)", ev(setup, f"float(round({d}('app'), 3))"), "extra_use is wrong."], ["float(wald)", ev(setup, f"float(round({d}('spend') / {d}('app'), 2))"), "wald is wrong."]],
                "m = df.groupby('invited')[['spend', 'app']].mean()", "m = df.groupby('invited')[['spend', 'app']].mean()\nd = m.loc[1] - m.loc[0]\nitt = round(d['spend'], 2)\nextra_use = round(d['app'], 3)\nwald = round(d['spend'] / d['app'], 2)")
@code_t("natural")
def k_pile(rng):
    c, w = rng.choice([(100, 5), (200, 10), (50, 4)]); n1 = rng.randint(8, 14); n2 = rng.choice([rng.randint(8, 14), rng.randint(32, 45)])
    v = [c - rng.uniform(.2, w) for _ in range(n1)] + [c + rng.uniform(0, w - .2) for _ in range(n2)] + [rng.uniform(0, c - w - .2) for _ in range(12)] + [rng.uniform(c + w + .1, 2 * c) for _ in range(12)]; v = [round(x, 1) for x in v] + [float(c), float(c + w), float(c - w)]; rng.shuffle(v)
    lo, hi = sum(c - w <= x < c for x in v), sum(c <= x < c + w for x in v)
    return task("k_pile", "Do people place themselves?", f"A bonus starts at {c} euros. Set `below` to the number of values from {c - w} (included) to {c} (not included) and `above` to the number from {c} (included) to {c + w} (not included). Set `pile` to True if `above` is more than twice `below`, otherwise False.", PD + f"spend = np.array({v})", "below = \nabove = \npile = ",
                [["int(below)", lo, "below is wrong."], ["int(above)", hi, f"above is wrong: exactly {c} counts as above."], ["bool(pile)", hi > 2 * lo, "pile is wrong."]], f"((spend >= {c - w}) & (spend < {c})).sum()", f"below = int(((spend >= {c - w}) & (spend < {c})).sum())\nabove = int(((spend >= {c}) & (spend < {c + w})).sum())\npile = above > 2 * below")
@code_t("trust")
def k_sens(rng):
    e = rng.randint(6, 12); cost = rng.randint(2, 4); d = sorted(rng.sample([.1, .15, .2, .25, .3, .4], 3)); g = sorted(rng.sample([5, 8, 12, 16, 20, 30], 3))
    left = [[round(e - a * b, 2) for b in g] for a in d]
    return task("k_sens", "How strong would the hidden factor have to be?", "`more_common` says how much more common a hidden feature could be among members, and `adds` how many euros it could add. What is left of the effect is estimate − more_common × adds. Set `left` to a list of lists with one row per value of `more_common` and one column per value of `adds`, rounded to 2. Set `safe` to the number of cells that are **above** the cost.", f"estimate, cost = {e}, {cost}\nmore_common = {d}\nadds = {g}", "left = \nsafe = ",
                [["[[float(v) for v in row] for row in left]", [[float(v) for v in r] for r in left], "left is wrong."], ["int(safe)", sum(v > cost for r in left for v in r), "safe is wrong."]], "[[round(estimate - d * g, 2) for g in adds] for d in more_common]", "left = [[round(estimate - d * g, 2) for g in adds] for d in more_common]\nsafe = sum(v > cost for row in left for v in row)")
@code_t("trust")
def k_decide(rng):
    q = []
    for _ in range(6): c = rng.randint(3, 9); lo = rng.randint(-2, 12); q.append((lo, lo + rng.randint(2, 8), c))
    q += [(4, 9, 4), (1, 5, 5), (6, 9, 5), (1, 3, 5), (2, 8, 5)]; rng.shuffle(q)
    def v(lo, hi, c): return "keep" if lo > c else "stop" if hi < c else "test"
    return task("k_decide", "Decide with the range", "Write `decide(low, high, cost)`. Return `\"keep\"` if the whole range is above the cost, `\"stop\"` if the whole range is below it, and `\"test\"` otherwise. A cost equal to an end of the range means `\"test\"`.", "", "def decide(low, high, cost):\n    pass",
                [[f"[decide(*x) for x in {q}]", [v(*x) for x in q], "decide is wrong."]], "if low > cost", "def decide(low, high, cost):\n    if low > cost:\n        return 'keep'\n    if high < cost:\n        return 'stop'\n    return 'test'")
@code_t("trust")
def k_outcome(rng):
    seed = rng.randint(1, 9999); h = rng.choice([4, 6, 9]); e = rng.choice([2, 3, 5])
    setup = PD + f"rng = np.random.default_rng({seed})\nmember = rng.integers(0, 2, 200)\nusual = 50 + {h} * member + rng.normal(0, 6, 200)      # a hidden head start\ndf = pd.DataFrame({{'member': member, 'last_year': usual + rng.normal(0, 3, 200), 'this_year': usual + {e} * member + rng.normal(0, 3, 200)}})"
    d = "(lambda c: df[df.member == 1][c].mean() - df[df.member == 0][c].mean())"
    return task("k_outcome", "An effect on the past?", "The programme started this year. Set `now` to the gap (members − others) in mean `this_year`, `placebo` to the gap in mean `last_year`, and `corrected` to now − placebo. Round all three to 2, from the unrounded gaps. Set `warning` to True if `placebo` is more than 1 away from zero.", setup, "now = \nplacebo = \ncorrected = \nwarning = ",
                [["float(now)", ev(setup, f"float(round({d}('this_year'), 2))"), "now is wrong."], ["float(placebo)", ev(setup, f"float(round({d}('last_year'), 2))"), "placebo is wrong."], ["float(corrected)", ev(setup, f"float(round({d}('this_year') - {d}('last_year'), 2))"), "corrected is wrong."], ["bool(warning)", ev(setup, f"bool(abs({d}('last_year')) > 1)"), "warning is wrong."]],
                "m = df.groupby('member')[['last_year', 'this_year']].mean()", "m = df.groupby('member')[['last_year', 'this_year']].mean()\nd = m.loc[1] - m.loc[0]\nnow = round(d['this_year'], 2)\nplacebo = round(d['last_year'], 2)\ncorrected = round(d['this_year'] - d['last_year'], 2)\nwarning = bool(abs(d['last_year']) > 1)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
