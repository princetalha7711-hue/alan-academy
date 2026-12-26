# ML engineering lesson 1: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

STAGES = ["define the problem", "collect and validate data", "build features", "train and evaluate", "package and version", "deploy and serve", "monitor", "retrain"]
PIDS = [f"P{i}" for i in range(1, 13)]

def lat(rng, n=20, slow=2):
    xs = [rng.randint(30, 60) for _ in range(n)]
    for i in rng.sample(range(n), slow): xs[i] = rng.randint(250, 900)
    return xs
def nr(xs, p):  # nearest-rank percentile
    s = sorted(xs); return s[max(0, _m.ceil(p / 100 * len(s)) - 1)]

# ---------------- multiple choice ----------------
@mcq_t("lifecycle")
def m_next(rng):
    i = rng.randrange(len(STAGES) - 1)
    return finish(rng, "m_next", f"In the ML lifecycle, which stage comes right after **{STAGES[i]}**?", "", STAGES[i + 1], [s for s in STAGES if s not in (STAGES[i], STAGES[i + 1])][:3],
                  "The loop runs: problem, data, features, train, package, deploy, monitor, retrain.")
@mcq_t("lifecycle")
def m_role(rng):
    task_, who, wrong = rng.choice([("makes the model run every morning on fresh data, with tests and alerts", "ML engineer", ["Data scientist", "Product manager", "Data analyst"]),
                                    ("explores which model answers the business question best", "Data scientist", ["ML engineer", "Data engineer", "Site reliability engineer"]),
                                    ("builds the pipelines that bring raw data from the hospital database", "Data engineer", ["Data scientist", "ML engineer", "UX designer"])])
    return finish(rng, "m_role", f"Who usually owns this work: someone who {task_}?", "", who, wrong, "Data scientists find the model, data engineers bring the data, ML engineers make it run reliably.")
@mcq_t("lifecycle")
def m_loop(rng):
    return finish(rng, "m_loop", "A model was trained on 2024 data. In 2026 its accuracy has dropped. Which stage of the loop handles this?", "", "Monitor, then retrain", ["Define the problem again from zero", "Package and version", "Nothing: models do not age"],
                  "Monitoring notices the drop; retraining on recent data closes the loop.")
@mcq_t("failures")
def m_kind(rng):
    case, ans, w = rng.choice([("The app sends weight in pounds but the model was trained on kilograms", "Training-serving skew", ["Data drift", "Leakage", "Feedback loop"]),
                               ("A feature 'discharge letter written' makes the model almost perfect in testing", "Leakage", ["Data drift", "Feedback loop", "Training-serving skew"]),
                               ("A new branch opens in a city with much older customers", "Data drift", ["Leakage", "Training-serving skew", "A syntax error"]),
                               ("Only flagged patients get calls, so unflagged ones stop appearing in the outcome data", "Feedback loop", ["Leakage", "Training-serving skew", "Data drift"])])
    return finish(rng, "m_kind", f"Which failure is this? {case}.", "", ans, w, "Skew: different feature code; leakage: future information in training; drift: the world changed; feedback loop: the model changes its own data.")
@mcq_t("failures")
def m_ratio(rng):
    tr = [rng.randint(50, 95) for _ in range(5)]; f = rng.choice([1, 2.2]); lv = [round(x * f) for x in tr]; setup = f"train = {tr}\nlive = {lv}\nmean = lambda xs: sum(xs) / len(xs)\nr = round(mean(live) / mean(train), 2)"
    return finish(rng, "m_ratio", "Live weights are compared with training weights. What is `r`?", setup, run(setup, "r"), ["1.0" if f != 1 else "2.2", "0.45", "0"],
                  "The ratio of the means shows a unit change (about 2.2 for pounds against kilograms).")
@mcq_t("failures")
def m_silent(rng):
    return finish(rng, "m_silent", "Why are ML failures often called silent?", "", "The model keeps answering, but wrongly", ["They make no log lines at all", "They happen only at night", "They raise errors no one reads"],
                  "Ordinary bugs crash; a model given wrong inputs still returns a prediction.")
@mcq_t("metrics")
def m_level(rng):
    m, ans, w = rng.choice([("readmissions avoided per month", "Business (online)", ["Model (offline)", "System", "Training"]), ("test-set AUC", "Model (offline)", ["Business (online)", "System", "Cost"]),
                            ("p95 latency of the prediction API", "System", ["Model (offline)", "Business (online)", "Data quality"])])
    return finish(rng, "m_level", f"What kind of metric is **{m}**?", "", ans, w, "Model metrics are measured offline; business metrics on real use; system metrics on the service itself.")
@mcq_t("metrics")
def m_topk(rng):
    s = {p: round(rng.random(), 2) for p in rng.sample(PIDS, 7)}; pos = set(rng.sample(list(s), 3)); k = rng.choice([2, 3]); setup = f"scores = {s}\nreadmitted = {pos}\ntop = sorted(scores, key=scores.get, reverse=True)[:{k}]\nprec = round(sum(p in readmitted for p in top) / {k}, 2)"
    return finish(rng, "m_topk", f"Nurses can call {k} patients. What is `prec`, the precision among the top {k}?", setup, run(setup, "prec"), ["0.5", "1.0", "0.0", "0.33", "0.67"], "Take the k highest scores and count how many really were readmitted.")
@mcq_t("slo")
def m_pct(rng):
    xs = lat(rng); p = rng.choice([50, 95]); setup = f"import math\nxs = sorted({xs})\nv = xs[math.ceil({p} / 100 * len(xs)) - 1]"
    return finish(rng, "m_pct", f"Using the nearest-rank rule, what is the p{p} of these latencies?", setup, run(setup, "v"), [repr(max(xs)), repr(round(sum(xs) / len(xs))), repr(min(xs))], "Sort, then take the value at position ceil(p/100 × n), counting from 1.")
@mcq_t("slo")
def m_budget(rng):
    slo = rng.choice([0.99, 0.995, 0.999]); e = f"round(30 * 24 * 60 * (1 - {slo}), 1)"
    return finish(rng, "m_budget", f"An SLO of {slo:.1%} success over 30 days allows how many minutes of failure?", "", repr(eval(e)), [repr(round(30 * 24 * (1 - slo), 1)), repr(round(eval(e) * 10, 1)), "0"], "Minutes in 30 days (43,200) times the allowed failure share.")
@mcq_t("slo")
def m_mean(rng):
    return finish(rng, "m_mean", "Why do SLOs use p95 or p99 instead of the mean latency?", "", "The mean hides the slow requests", ["The mean is hard to compute", "Percentiles are always smaller", "The mean needs more data"], "A few very slow requests barely move the mean, but users feel them.")

# ---------------- coding tasks ----------------
@code_t("lifecycle")
def k_stage(rng):
    done = rng.randint(1, 6)
    return task("k_stage", "Where are we?", f"`stages` lists the lifecycle in order and `done` is how many stages are finished. Set `current` to the name of the next stage, and `left` to how many stages remain including it.",
                f"stages = {STAGES!r}\ndone = {done}", "current = \nleft = ", [["current", STAGES[done], f"current should be {STAGES[done]!r}."], ["left", len(STAGES) - done, f"left should be {len(STAGES) - done}."]],
                "stages[done]; len(stages) - done", "current = stages[done]\nleft = len(stages) - done")
@code_t("lifecycle")
def k_owner(rng):
    jobs = {"retrain monthly": "mle", "weekly data export": "de", "choose the model": "ds", "API latency alert": "mle", "feature ideas": "ds", "database pipeline": "de"}
    ks = rng.sample(list(jobs), 5); d = {k: jobs[k] for k in ks}; exp = sorted(k for k in ks if jobs[k] == "mle")
    return task("k_owner", "Who owns what", "`jobs` maps each job to its owner (`'ds'`, `'de'` or `'mle'`). Set `mine` to the sorted list of jobs the ML engineer (`'mle'`) owns.",
                f"jobs = {d!r}", "mine = ", [["mine", exp, f"mine should be {exp}."]], "sorted(j for j, o in jobs.items() if o == 'mle')", "mine = sorted(j for j, o in jobs.items() if o == 'mle')")
@code_t("failures")
def k_skew(rng):
    tr = [rng.randint(50, 95) for _ in range(6)]; f = rng.choice([1.0, 1.05, 2.2]); lv = [round(x * f) for x in tr]; r = (sum(lv) / 6) / (sum(tr) / 6)
    return task("k_skew", "Catch a unit change", "Write `skewed(train, live)` that returns True when the mean of `live` is more than 1.5 times, or less than 0.67 times, the mean of `train`. Then set `alert = skewed(train, live)`.",
                f"train = {tr}\nlive = {lv}", "def skewed(train, live):\n    pass\n", [["skewed([10, 10], [30, 30])", True, "3 times bigger should alert."], ["skewed([10, 10], [11, 9])", False, "About the same should not alert."], ["alert", r > 1.5 or r < 0.67, "alert is wrong."]],
                "r = mean(live) / mean(train); return r > 1.5 or r < 0.67", "def skewed(train, live):\n    r = (sum(live) / len(live)) / (sum(train) / len(train))\n    return r > 1.5 or r < 0.67\nalert = skewed(train, live)")
@code_t("failures")
def k_leak(rng):
    feats = rng.sample(["age", "num_visits", "blood_pressure", "discharge_letter_written", "follow_up_booked", "diabetes", "days_since_last_visit"], 5)
    after = {"discharge_letter_written", "follow_up_booked"}
    if not after & set(feats): feats[0] = "follow_up_booked"
    known = {f: (f not in after) for f in feats}; exp = [f for f in feats if known[f]]
    return task("k_leak", "Remove leaking features", "`known_at_prediction` says whether each feature is known **when the prediction is made**. Set `safe` to the features that are, in the order of `features`.",
                f"features = {feats!r}\nknown_at_prediction = {known!r}", "safe = ", [["safe", exp, f"safe should be {exp}."]], "[f for f in features if known_at_prediction[f]]", "safe = [f for f in features if known_at_prediction[f]]")
@code_t("metrics")
def k_topk(rng):
    s = {p: round(rng.random(), 2) for p in rng.sample(PIDS, 8)}; pos = set(rng.sample(list(s), 3)); k = rng.choice([3, 4])
    top = sorted(s, key=s.get, reverse=True)[:k]; exp = round(sum(p in pos for p in top) / k, 2)
    return task("k_topk", "Precision at k", f"Write `precision_at_k(scores, positives, k)` that takes the `k` patients with the highest scores and returns the share that are in `positives`, rounded to 2 decimals. Then set `p = precision_at_k(scores, readmitted, {k})`.",
                f"scores = {s!r}\nreadmitted = {pos!r}", "def precision_at_k(scores, positives, k):\n    pass\n", [["precision_at_k({'a': .9, 'b': .1, 'c': .8}, {'a'}, 2)", 0.5, "With a and c on top and only a positive, the answer is 0.5."], ["p", exp, f"p should be {exp}."]],
                "top = sorted(scores, key=scores.get, reverse=True)[:k]", "def precision_at_k(scores, positives, k):\n    top = sorted(scores, key=scores.get, reverse=True)[:k]\n    return round(sum(p in positives for p in top) / k, 2)\np = precision_at_k(scores, readmitted, " + str(k) + ")")
@code_t("metrics")
def k_value(rng):
    tp, fp, fn = rng.randint(10, 40), rng.randint(5, 30), rng.randint(5, 20); g, c, m = rng.choice([5000, 8000]), rng.choice([300, 500]), rng.choice([2000, 6000])
    exp = tp * g - (tp + fp) * c - fn * m
    return task("k_value", "Money, not accuracy", f"Each correct flag (tp) saves {g} rupees, every call made (tp + fp) costs {c}, and each missed patient (fn) costs {m}. Set `value` to the total for the month.",
                f"tp, fp, fn = {tp}, {fp}, {fn}", "value = ", [["value", exp, f"value should be {exp}."]], f"tp * {g} - (tp + fp) * {c} - fn * {m}", f"value = tp * {g} - (tp + fp) * {c} - fn * {m}")
@code_t("slo")
def k_p95(rng):
    xs = lat(rng, 20, rng.randint(1, 3))
    return task("k_p95", "Percentile latency", "Write `percentile(xs, p)` with the nearest-rank rule (sort; take position `ceil(p / 100 * n)`, counting from 1). Then set `p95 = percentile(latencies, 95)` and `ok` to whether it is under 200.",
                f"latencies = {xs}", "import math\n\ndef percentile(xs, p):\n    pass\n", [["percentile([5, 1, 3, 2, 4], 50)", 3, "The median of 1..5 is 3."], ["p95", nr(xs, 95), f"p95 should be {nr(xs, 95)}."], ["ok", nr(xs, 95) < 200, "ok is wrong."]],
                "s = sorted(xs); return s[math.ceil(p / 100 * len(s)) - 1]", "import math\n\ndef percentile(xs, p):\n    s = sorted(xs)\n    return s[math.ceil(p / 100 * len(s)) - 1]\np95 = percentile(latencies, 95)\nok = p95 < 200")
@code_t("slo")
def k_budget(rng):
    slo = rng.choice([0.99, 0.995, 0.999]); used = rng.randint(5, 300); allowed = 30 * 24 * 60 * (1 - slo)
    return task("k_budget", "Error budget", f"The service has an SLO of {slo:.1%} over 30 days and has already been down for `down` minutes this month. Set `allowed` to the minutes of failure the SLO allows (rounded to 1 decimal) and `freeze` to True if the budget is used up.",
                f"slo = {slo}\ndown = {used}", "allowed = \nfreeze = ", [["allowed", round(allowed, 1), f"allowed should be {round(allowed, 1)}."], ["freeze", used >= round(allowed, 1), "freeze is wrong."]],
                "30 * 24 * 60 * (1 - slo)", "allowed = round(30 * 24 * 60 * (1 - slo), 1)\nfreeze = down >= allowed")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
