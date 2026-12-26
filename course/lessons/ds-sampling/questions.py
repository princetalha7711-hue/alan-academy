# Data Science lesson 6 (distributions, sampling and confidence intervals): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m
from statistics import NormalDist as _ND

PD = "import pandas as pd\nimport numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def bpmf(k, n, p): return _m.comb(n, k) * p ** k * (1 - p) ** (n - k)
def ppmf(k, l): return _m.exp(-l) * l ** k / _m.factorial(k)

# ---------------- multiple choice ----------------
DISTS = [("the number of patients arriving at an emergency room in one hour", "Poisson"), ("the number of no-shows among 40 booked appointments", "binomial"),
         ("adult height in a large population", "normal"), ("the minutes until the next customer arrives", "exponential"), ("typos per page of a report", "Poisson"),
         ("how many of 20 tested parts are faulty", "binomial")]
@mcq_t("dists")
def m_which(rng):
    q, a = rng.choice(DISTS)
    return finish(rng, "m_which", f"Which distribution fits **{q}**?", "", a, [x for x in ["normal", "binomial", "Poisson", "exponential", "uniform"] if x != a][:3],
                  "Counts of events at a rate: Poisson. Successes in n trials: binomial. Sums of many small effects: normal. Waiting times: exponential.")
@mcq_t("dists")
def m_rule(rng):
    k, share = rng.choice([(1, "68%"), (2, "95%"), (3, "99.7%")]); m, s = rng.choice([(170, 8), (120, 15), (70, 10)])
    return finish(rng, "m_rule", f"Values are normal with mean {m} and std {s}. Roughly what share lies between {m - k * s} and {m + k * s}?", "", share,
                  [x for x in ["50%", "68%", "95%", "99.7%"] if x != share], "About 68% within 1σ, 95% within 2σ, 99.7% within 3σ.")
@mcq_t("dists")
def m_bmean(rng):
    n, p = rng.choice([40, 50, 80, 120]), rng.choice([0.05, 0.1, 0.12, 0.25])
    return finish(rng, "m_bmean", f"Each of {n} independent trials succeeds with probability {p}. What are the mean and std of the number of successes?", "",
                  f"mean {n * p:g}, std {_m.sqrt(n * p * (1 - p)):.2f}", [f"mean {n * p:g}, std {n * p * (1 - p):.2f}", f"mean {p:g}, std {_m.sqrt(p * (1 - p)):.2f}", f"mean {n * (1 - p):g}, std {_m.sqrt(n * p * (1 - p)):.2f}"],
                  "Binomial: mean n p, std √(n p (1 − p)).")
@mcq_t("dists")
def m_pois(rng):
    l = rng.choice([2, 3, 4, 5]); k = rng.choice([0, 1, 2]); v = round(ppmf(k, l), 3)
    return finish(rng, "m_pois", f"Arrivals average {l} per hour (Poisson). What is P(exactly {k} arrivals in an hour), e^(−λ) λᵏ / k!?", "", f"{v}",
                  [f"{round(_m.exp(-l), 3) if k else round(ppmf(1, l), 3)}", f"{round(1 / l, 3)}", f"{round(ppmf(k + 1, l), 3)}"], "Put λ and k into the Poisson formula.")
@mcq_t("sampling")
def m_error(rng):
    return finish(rng, "m_error", "Two random samples of 1,000 voters give 52% and 49%. What explains the difference?", "", "Sampling error: random samples differ by chance",
                  ["One survey must be wrong", "The population changed", "1,000 is too few to say anything"], "Random samples vary; the size of that variation can be calculated.")
@mcq_t("sampling")
def m_bias(rng):
    case, a = rng.choice([("an online survey of blood pressure that reaches mostly younger people", "selection bias"), ("a satisfaction survey that only the angriest customers answer", "non-response bias"),
                          ("learning what works by studying only companies that succeeded", "survivorship bias"), ("a scale that reads 2 kg heavy for everyone", "measurement bias")])
    return finish(rng, "m_bias", f"Which bias is this: {case}?", "", a, [x for x in ["selection bias", "non-response bias", "survivorship bias", "measurement bias"] if x != a],
                  "Selection: who can be chosen. Non-response: who answers. Survivorship: only the survivors are seen. Measurement: the instrument is off.")
@mcq_t("sampling")
def m_bigger(rng):
    return finish(rng, "m_bigger", "A biased survey is repeated with 10 times as many people, chosen the same way. What happens to the bias?", "", "It stays the same",
                  ["It falls by a factor of 10", "It falls by about √10", "It disappears"], "Bias comes from how the sample is chosen; size only reduces random error.")
@mcq_t("sampling")
def m_strat(rng):
    return finish(rng, "m_strat", "You must guarantee that a small rural region appears in a national sample. Which design?", "", "Stratified sampling by region",
                  ["A simple online survey", "Interview people at the main station", "Cluster sampling of big cities"], "Sampling each stratum on purpose guarantees every group is represented.")
@mcq_t("clt")
def m_se(rng):
    s = rng.choice([12, 18, 20, 30]); n = rng.choice([9, 16, 25, 36, 100])
    return finish(rng, "m_se", f"Values vary with σ = {s}. What is the standard error of the mean of {n} values?", "", f"{s / _m.sqrt(n):g}",
                  [f"{s / n:g}", f"{s:g}", f"{s * _m.sqrt(n):g}"], f"SE = σ / √n = {s} / {int(_m.sqrt(n))}.")
@mcq_t("clt")
def m_scale(rng):
    f = rng.choice([4, 9, 16, 25]); se = rng.choice([2, 4, 6])
    return finish(rng, "m_scale", f"A sample gives a standard error of {se}. What will it be with {f} times as much data?", "", f"{se / _m.sqrt(f):g}",
                  [f"{se / f:g}", f"{se:g}", f"{se * _m.sqrt(f):g}"], f"SE shrinks with √n: divide by √{f} = {int(_m.sqrt(f))}.")
@mcq_t("clt")
def m_clt(rng):
    return finish(rng, "m_clt", "Hospital stays are very skewed. What does the CLT say about the mean stay of 200 random patients?", "", "It is close to normal, centred on the true mean",
                  ["It is skewed like the stays", "It always equals the median stay", "It cannot be predicted"], "Means of large samples are approximately normal whatever the data's shape.")
@mcq_t("clt")
def m_np(rng):
    n, p = rng.choice([(200, 0.01), (100, 0.02), (50, 0.04)])
    return finish(rng, "m_np", f"You estimate a rare rate (p ≈ {p}) from {n} cases. Is the normal approximation reliable?", "", f"No: n × p is only {n * p:g}",
                  ["Yes, any n over 30 is enough", "Yes, because p is small", "Only for adults"], "A common rule asks for n p and n (1 − p) of at least 10.")
@mcq_t("ci")
def m_ci(rng):
    m = rng.choice([50, 72, 130]); se = rng.choice([1, 2, 2.5, 4]); e = round(1.96 * se, 2)
    return finish(rng, "m_ci", f"A sample mean is {m} with a standard error of {se}. What is the approximate 95% CI?", "", f"{m - e:g} to {m + e:g}",
                  [f"{m - se:g} to {m + se:g}", f"{m - 2 * e:g} to {m + 2 * e:g}", f"{m - 1.96:g} to {m + 1.96:g}"], f"{m} ± 1.96 × {se} = {m} ± {e}.")
@mcq_t("ci")
def m_meaning(rng):
    return finish(rng, "m_meaning", "Which statement about a 95% confidence interval is correct?", "", "The method catches the true value in about 95% of samples",
                  ["95% of individuals lie inside it", "The true value moves around inside it", "The sample mean is 95% likely to be in its middle"], "Confidence describes the procedure over repeated samples.")
@mcq_t("ci")
def m_prop(rng):
    k, n = rng.choice([(310, 1000), (1550, 5000), (60, 400), (45, 300)]); p = k / n; e = 1.96 * _m.sqrt(p * (1 - p) / n)
    return finish(rng, "m_prop", f"{k} of {n} people have high blood pressure. What is the 95% Wald interval?", "", f"{p - e:.3f} to {p + e:.3f}",
                  [f"{p - _m.sqrt(p * (1 - p) / n):.3f} to {p + _m.sqrt(p * (1 - p) / n):.3f}", f"{p - 1.96 / n:.3f} to {p + 1.96 / n:.3f}", f"{p - 0.05:.3f} to {p + 0.05:.3f}"],
                  "p ± 1.96 × √(p (1 − p) / n).")
@mcq_t("ci")
def m_t(rng):
    return finish(rng, "m_t", "Why use a t multiplier instead of 1.96 for the mean of 8 patients?", "", "It allows for the uncertainty in estimating σ",
                  ["It gives a narrower interval", "1.96 only works for proportions", "t is needed only for skewed data"], "With few points, s is itself uncertain; t's heavier tails widen the interval honestly.")
@mcq_t("size")
def m_n(rng):
    E = rng.choice([0.02, 0.03, 0.04, 0.05]); n = _m.ceil(1.96 ** 2 * 0.25 / E ** 2)
    return finish(rng, "m_n", f"How many people are needed to estimate a share within ±{E * 100:g} points (95%, p unknown)?", "", f"{n:,}",
                  [f"{_m.ceil(1.96 * 0.5 / E):,}", f"{_m.ceil(0.25 / E ** 2):,}", f"{n * 2:,}"], "n = z² p (1 − p) / E² with p = 0.5, rounded up.")
@mcq_t("size")
def m_half(rng):
    return finish(rng, "m_half", "To halve a survey's margin of error, how must the sample size change?", "", "Four times as large",
                  ["Twice as large", "Half the size", "It does not depend on n"], "n grows with 1 / E²: halving E multiplies n by 4.")
@mcq_t("size")
def m_boot(rng):
    return finish(rng, "m_boot", "Why does the bootstrap resample with replacement?", "", "Otherwise every resample equals the original sample",
                  ["To make resamples smaller", "Replacement removes outliers", "It is faster"], "Drawing n from n without replacement only reorders the data.")

# ---------------- coding ----------------
@code_t("dists")
def k_normal(rng):
    m, s = rng.choice([(170, 8), (120, 15), (70, 10), (5.2, 0.8)]); a = round(m - rng.choice([1, 1.5, 2]) * s, 1); b = round(m + rng.choice([0.5, 1, 2]) * s, 1)
    d = _ND(m, s)
    return task("k_normal", "Normal probabilities", f"Values are normal with mean {m} and std {s}. Using `NormalDist`, set `between` to the share between {a} and {b} (rounded to 3) and `p90` to the 90th percentile (rounded to 1).",
                f"from statistics import NormalDist\nd = NormalDist(mu={m}, sigma={s})", "between = \np90 = ", [["between", round(d.cdf(b) - d.cdf(a), 3), "between is wrong."], ["p90", round(d.inv_cdf(0.9), 1), "p90 is wrong."]],
                "d.cdf(b) - d.cdf(a); d.inv_cdf(0.9)", f"between = round(d.cdf({b}) - d.cdf({a}), 3)\np90 = round(d.inv_cdf(0.9), 1)")
@code_t("dists")
def k_binom(rng):
    n, p, k = rng.choice([20, 30, 40]), rng.choice([0.1, 0.12, 0.15, 0.2]), rng.randint(5, 9)
    return task("k_binom", "Binomial probabilities", f"No-shows among `n` appointments are binomial with probability `p`. Set `exactly` to P(exactly {k}) and `at_least` to P({k} or more), both rounded to 4, using `math.comb`.",
                f"import math\nn, p = {n}, {p}", "exactly = \nat_least = ", [["exactly", round(bpmf(k, n, p), 4), "exactly is wrong."], ["at_least", round(sum(bpmf(i, n, p) for i in range(k, n + 1)), 4), "at_least is wrong."]],
                "math.comb(n, k) * p ** k * (1 - p) ** (n - k)", f"pmf = lambda k: math.comb(n, k) * p ** k * (1 - p) ** (n - k)\nexactly = round(pmf({k}), 4)\nat_least = round(sum(pmf(i) for i in range({k}, n + 1)), 4)")
@code_t("dists")
def k_pois(rng):
    l = rng.choice([3, 4, 5, 6]); q = rng.choice([0.95, 0.99])
    cover = next(k for k in range(60) if sum(ppmf(i, l) for i in range(k + 1)) >= q)
    return task("k_pois", "Staff for the busy hours", f"Arrivals are Poisson with rate `lam`. Set `p_zero` to P(no arrivals) rounded to 4, and `cover` to the smallest k with P(X ≤ k) ≥ {q}.",
                f"import math\nlam = {l}", "p_zero = \ncover = ", [["p_zero", round(_m.exp(-l), 4), "p_zero is wrong."], ["cover", cover, "cover is wrong."]],
                "pmf = lambda k: math.exp(-lam) * lam ** k / math.factorial(k); add up until the total reaches the target", f"pmf = lambda k: math.exp(-lam) * lam ** k / math.factorial(k)\np_zero = round(pmf(0), 4)\ncover, total = 0, pmf(0)\nwhile total < {q}:\n    cover += 1\n    total += pmf(cover)")
@code_t("sampling")
def k_strat(rng):
    pr = sorted(rng.sample([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45, 0.5], 2)); p = [round(1 - sum(pr), 2)] + pr
    seed = rng.randint(1, 99); setup = PD + f"rng = np.random.default_rng({seed})\npop = pd.DataFrame({{'region': rng.choice(['north', 'south', 'rural'], 20_000, p={p})}})"
    return task("k_strat", "A stratified sample", "Take a 2% sample from **each** region with `pop.groupby('region', group_keys=False).sample(frac=0.02, random_state=1)`. Set `sizes` to a dictionary from region to its number of sampled rows.",
                setup, "strat = \nsizes = ", [["{k: int(v) for k, v in sizes.items()}", ev(setup, "{k: int(v) for k, v in pop.groupby('region', group_keys=False).sample(frac=0.02, random_state=1)['region'].value_counts().items()}"), "sizes is wrong."]],
                "strat['region'].value_counts().to_dict()", "strat = pop.groupby('region', group_keys=False).sample(frac=0.02, random_state=1)\nsizes = strat['region'].value_counts().to_dict()")
@code_t("sampling")
def k_bias(rng):
    seed = rng.randint(1, 999); setup = PD + f"rng = np.random.default_rng({seed})\nage = rng.integers(18, 90, 50_000)\nbp = 100 + 0.6 * age + rng.normal(0, 12, 50_000)\nonline = age < 50"
    return task("k_bias", "Measure a survey's bias", "Only people under 50 answer the online survey (`online` is True for them). Set `bias` to the mean BP of online people minus the mean BP of everyone, rounded to 1.",
                setup, "bias = ", [["float(bias)", ev(setup, "float(round(bp[online].mean() - bp.mean(), 1))"), "bias is wrong."]],
                "bp[online].mean() - bp.mean()", "bias = round(bp[online].mean() - bp.mean(), 1)")
@code_t("clt")
def k_se(rng):
    xs = [rng.randint(110, 160) for _ in range(rng.randint(20, 30))]
    import statistics as st
    return task("k_se", "Standard error of a mean", "Set `se` to the standard error of the mean of `bp`: the sample std divided by √n, rounded to 3.",
                f"import math, statistics as st\nbp = {xs}", "se = ", [["se", round(st.stdev(xs) / _m.sqrt(len(xs)), 3), "se is wrong: use the sample std (stdev) and √n."]],
                "st.stdev(bp) / math.sqrt(len(bp))", "se = round(st.stdev(bp) / math.sqrt(len(bp)), 3)")
@code_t("clt")
def k_clt(rng):
    seed = rng.randint(1, 999); n = rng.choice([10, 30, 100]); setup = PD + f"rng = np.random.default_rng({seed})\nstays = rng.exponential(4, 200_000)\nn = {n}"
    return task("k_clt", "Simulate the sampling distribution", "Draw 4,000 samples of size n with `rng.choice(stays, size=(4000, n))`, take each row's mean, and set `spread` to the std of those means and `theory` to `stays.std() / np.sqrt(n)`, both rounded to 2.",
                setup, "means = \nspread = \ntheory = ", [["[float(spread), float(theory)]", ev(setup, "[float(round(rng.choice(stays, size=(4000, n)).mean(axis=1).std(), 2)), float(round(stays.std() / np.sqrt(n), 2))]"), "spread or theory is wrong (draw once, with this rng)."]],
                "means = rng.choice(stays, size=(4000, n)).mean(axis=1)", "means = rng.choice(stays, size=(4000, n)).mean(axis=1)\nspread = round(means.std(), 2)\ntheory = round(stays.std() / np.sqrt(n), 2)")
@code_t("ci")
def k_cimean(rng):
    xs = [rng.randint(115, 150) for _ in range(rng.randint(30, 40))]
    import statistics as st
    m, se = st.mean(xs), st.stdev(xs) / _m.sqrt(len(xs))
    return task("k_cimean", "A 95% CI for a mean", "Set `low` and `high` to the 95% confidence interval of the mean of `bp`, mean ± 1.96 × stdev / √n, each rounded to 1.",
                f"import math, statistics as st\nbp = {xs}", "low = \nhigh = ", [["[low, high]", [round(m - 1.96 * se, 1), round(m + 1.96 * se, 1)], "the interval is wrong."]],
                "se = st.stdev(bp) / math.sqrt(len(bp))", "m = st.mean(bp)\nse = st.stdev(bp) / math.sqrt(len(bp))\nlow = round(m - 1.96 * se, 1)\nhigh = round(m + 1.96 * se, 1)")
@code_t("ci")
def k_ciprop(rng):
    n = rng.choice([400, 1000, 2500]); k = rng.randint(n // 10, n // 3); p = k / n; e = 1.96 * _m.sqrt(p * (1 - p) / n)
    return task("k_ciprop", "A 95% CI for a proportion", "Set `p` to k / n, `margin` to 1.96 × √(p (1 − p) / n), and `ci` to the tuple (p − margin, p + margin), each rounded to 3.",
                f"import math\nk, n = {k}, {n}", "p = \nmargin = \nci = ", [["round(p, 3)", round(p, 3), "p is wrong."], ["round(margin, 3)", round(e, 3), "margin is wrong."], ["list(ci)", [round(p - e, 3), round(p + e, 3)], "ci is wrong: round each end, not before computing."]],
                "math.sqrt(p * (1 - p) / n)", "p = k / n\nmargin = 1.96 * math.sqrt(p * (1 - p) / n)\nci = (round(p - margin, 3), round(p + margin, 3))")
@code_t("ci")
def k_cover(rng):
    seed = rng.randint(1, 999); n = rng.choice([20, 40, 60]); setup = PD + f"rng = np.random.default_rng({seed})\ntrue_mean, sigma, n = 130, 18, {n}"
    expr = "float(np.mean([abs(x.mean() - true_mean) <= 1.96 * x.std(ddof=1) / np.sqrt(n) for x in (rng.normal(true_mean, sigma, n) for _ in range(2000))]))"
    return task("k_cover", "Check the 95% promise", "Repeat 2,000 times: draw `x = rng.normal(true_mean, sigma, n)` and check whether |mean − true_mean| ≤ 1.96 × std(ddof=1) / √n. Set `coverage` to the share of hits.",
                setup, "coverage = ", [["float(coverage)", ev(setup, expr), "coverage is wrong (draw in this order, with this rng)."]],
                "a loop of 2,000 draws; count the hits", "hits = 0\nfor _ in range(2000):\n    x = rng.normal(true_mean, sigma, n)\n    hits += abs(x.mean() - true_mean) <= 1.96 * x.std(ddof=1) / np.sqrt(n)\ncoverage = hits / 2000")
@code_t("size")
def k_n(rng):
    E1, E2 = rng.sample([0.01, 0.02, 0.03, 0.04, 0.05], 2); s, Em = rng.choice([12, 15, 18, 20]), rng.choice([1, 2, 3])
    return task("k_n", "How many do we need?", f"Set `n_prop` to the sample size for a share within ±{E1} (p = 0.5), and `n_mean` for a mean within ±{Em} when σ = {s}, both rounded **up** with `math.ceil`, z = 1.96.",
                "import math\nz = 1.96", "n_prop = \nn_mean = ", [["n_prop", _m.ceil(1.96 ** 2 * 0.25 / E1 ** 2), "n_prop is wrong."], ["n_mean", _m.ceil((1.96 * s / Em) ** 2), "n_mean is wrong."]],
                "z ** 2 * p * (1 - p) / E ** 2 and (z * sigma / E) ** 2", f"n_prop = math.ceil(z ** 2 * 0.25 / {E1} ** 2)\nn_mean = math.ceil((z * {s} / {Em}) ** 2)")
@code_t("size")
def k_boot(rng):
    xs = sorted(rng.randint(1, 30) for _ in range(16)); seed = rng.randint(1, 999); setup = PD + f"rng = np.random.default_rng({seed})\nstays = np.array({xs})"
    expr = "[float(v) for v in np.percentile([np.median(rng.choice(stays, size=len(stays), replace=True)) for _ in range(2000)], [2.5, 97.5])]"
    return task("k_boot", "Bootstrap a median", "Compute 2,000 bootstrap medians, each from `rng.choice(stays, size=len(stays), replace=True)`, and set `ci` to `np.percentile(boot, [2.5, 97.5])`.",
                setup, "boot = \nci = ", [["[float(v) for v in ci]", ev(setup, expr), "ci is wrong (resample with replacement, 2,000 times, with this rng)."]],
                "boot = [np.median(rng.choice(stays, size=len(stays), replace=True)) for _ in range(2000)]", "boot = [np.median(rng.choice(stays, size=len(stays), replace=True)) for _ in range(2000)]\nci = np.percentile(boot, [2.5, 97.5])")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
