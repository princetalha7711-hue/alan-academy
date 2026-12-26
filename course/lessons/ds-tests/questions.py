# Data Science lesson 7 (hypothesis testing and A/B tests): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m
from statistics import NormalDist as _ND

PD = "import pandas as pd\nimport numpy as np\nfrom scipy import stats\n"
def ev(setup, expr): return eval(run(setup, expr))
def ztest(xa, na, xb, nb):
    pool = (xa + xb) / (na + nb); se = _m.sqrt(pool * (1 - pool) * (1 / na + 1 / nb)); z = (xb / nb - xa / na) / se
    return z, 2 * (1 - _ND().cdf(abs(z)))
def nsize(p1, p2, a=0.05, pw=0.8):
    za, zb = _ND().inv_cdf(1 - a / 2), _ND().inv_cdf(pw); return _m.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)
def ab(rng):
    n = rng.choice([5000, 10000, 20000]); base = rng.choice([0.03, 0.04, 0.05, 0.08]); lift = rng.choice([0.0, 0.002, 0.004, 0.006, -0.004])
    return round(n * base), n, round(n * (base + lift)), n

# ---------------- multiple choice ----------------
@mcq_t("logic")
def m_large(rng):
    p = rng.choice([0.3, 0.42, 0.61, 0.18])
    return finish(rng, "m_large", f"A test gives p = {p}. What may you conclude?", "", "There is not enough evidence against the null",
                  ["The null hypothesis is true", f"The effect is {p:.0%} likely to be real", "The test must be wrong"], "A large p-value means the data fits H₀; it does not prove H₀.")
@mcq_t("logic")
def m_meaning(rng):
    p = rng.choice([0.01, 0.03, 0.04])
    return finish(rng, "m_meaning", f"Which reading of p = {p} is correct?", "", f"If there were no effect, a result this extreme would occur about {p:.0%} of the time",
                  [f"There is a {p:.0%} chance the null is true", f"There is a {1 - p:.0%} chance the effect is real", f"The effect is {1 - p:.0%} as large as hoped"], "p assumes H₀ is true; it measures surprise, not the probability of H₀.")
@mcq_t("logic")
def m_error(rng):
    case, a = rng.choice([("a drug that does nothing passes a trial by chance", "Type I error"), ("a page that really is better is judged 'no different' in a small test", "Type II error"),
                          ("a real fraud pattern is missed because the sample was small", "Type II error"), ("an A/B test declares a winner although both versions are identical", "Type I error")])
    return finish(rng, "m_error", f"Which error is this: {case}?", "", a, [x for x in ["Type I error", "Type II error", "No error", "A sampling bias"] if x != a],
                  "Type I: rejecting a true null (false positive). Type II: missing a real effect (false negative).")
@mcq_t("logic")
def m_twosided(rng):
    z = rng.choice([1.7, 1.8, 2.1, 2.4]); p2 = round(2 * (1 - _ND().cdf(z)), 3)
    return finish(rng, "m_twosided", f"A test gives z = {z}. What is the two-sided p-value, 2 × (1 − Φ(z))?", "", f"{p2}",
                  [f"{round(1 - _ND().cdf(z), 3)}", f"{round(_ND().cdf(z), 3)}", f"{round(2 * _ND().cdf(z), 3)}"], "Double the area in one tail.")
@mcq_t("perm")
def m_shuffle(rng):
    return finish(rng, "m_shuffle", "In a permutation test, why are the group labels shuffled?", "", "To simulate a world where the groups do not differ",
                  ["To make the groups equal in size", "To remove outliers", "To speed up the test"], "Under H₀ the labels carry no information, so shuffles show what chance alone produces.")
@mcq_t("perm")
def m_permp(rng):
    k = rng.randint(20, 600); n = rng.choice([1000, 5000, 10000])
    return finish(rng, "m_permp", f"{k} of {n:,} shuffles gave a difference at least as large as the real one. What is the p-value?", "", f"{k / n:g}",
                  [f"{1 - k / n:g}", f"{k:g}", f"{round(k / n / 2, 5):g}"], "The share of shuffles at least as extreme as the observed result.")
@mcq_t("perm")
def m_any(rng):
    return finish(rng, "m_any", "Which statistics can a permutation test use?", "", "Any statistic, such as a median or a rate",
                  ["Only the difference in means", "Only statistics from normal data", "Only the t statistic"], "It only needs to recompute a number after each shuffle.")
@mcq_t("proportions")
def m_z(rng):
    xa, na, xb, nb = ab(rng); z, p = ztest(xa, na, xb, nb)
    return finish(rng, "m_z", f"A: {xa} of {na:,} converted; B: {xb} of {nb:,}. What does the pooled two-proportion z-test give?", "",
                  f"z = {z:.2f}, p = {p:.3f}", [f"z = {-z:.2f}, p = {1 - p:.3f}", f"z = {z / 2:.2f}, p = {2 * (1 - _ND().cdf(abs(z / 2))):.3f}", f"z = {z * 2:.2f}, p = {2 * (1 - _ND().cdf(abs(z * 2))):.3f}"],
                  "Pool the rates, SE = √(p(1 − p)(1/nA + 1/nB)), z = (pB − pA) / SE, p = 2(1 − Φ(|z|)).")
@mcq_t("proportions")
def m_pool(rng):
    return finish(rng, "m_pool", "Why are the two rates pooled for the z-test's standard error?", "", "Under H₀ both groups share one true rate",
                  ["Pooling makes significance more likely", "The groups must be the same size", "Pooling removes the need for a p-value"], "The test asks what the difference looks like if H₀ were true.")
@mcq_t("proportions")
def m_ci(rng):
    lo = round(rng.uniform(0.01, 0.2), 2); hi = round(lo + rng.uniform(0.3, 0.9), 2)
    return finish(rng, "m_ci", f"A lift is estimated with a 95% CI of +{lo} to +{hi} points. How should it be summarised?", "", f"Probably positive, but anywhere from {lo} to {hi} points",
                  [f"Exactly +{round((lo + hi) / 2, 2)} points", "Not significant", f"The lift is {hi} points for every user"], "The interval excludes 0, but the size is uncertain: say both.")
@mcq_t("proportions")
def m_chi(rng):
    p = round(rng.uniform(0.01, 0.2), 3)
    return finish(rng, "m_chi", f"A 2 × 2 chi-square test (no correction) gives p = {p}. What does the two-sided two-proportion z-test give?", "", f"The same p, {p}",
                  [f"Half of it, {round(p / 2, 4)}", "A completely different value", "It cannot be computed"], "For a 2 × 2 table the chi-square statistic equals z².")
@mcq_t("means")
def m_which(rng):
    case, a = rng.choice([("the same 30 patients' blood pressure before and after a diet", "a paired t-test"), ("minutes on page for two separate groups of users", "Welch's t-test"),
                          ("conversion rates of two page versions", "a two-proportion z-test"), ("HbA1c in the left and right arm of the same patients", "a paired t-test")])
    return finish(rng, "m_which", f"Which test fits **{case}**?", "", a, [x for x in ["a paired t-test", "Welch's t-test", "a two-proportion z-test", "a chi-square test of 3 × 3 counts"] if x != a],
                  "Pairs from the same people: paired. Two independent means: Welch. Two rates: z-test.")
@mcq_t("means")
def m_welch(rng):
    return finish(rng, "m_welch", "Why is Welch's t-test the usual default for two independent groups?", "", "It does not assume equal variances",
                  ["It always gives smaller p-values", "It needs only one group", "It works on categories"], "Equal variances are often false; Welch stays valid either way.")
@mcq_t("means")
def m_t(rng):
    d = rng.choice([2, 3, 4]); va, vb, n = rng.choice([(9, 16, 8), (16, 25, 10), (4, 12, 6)]); se = _m.sqrt(va / n + vb / n)
    return finish(rng, "m_t", f"Means differ by {d}; variances are {va} and {vb}; each group has {n} people. What is Welch's t?", "", f"{d / se:.2f}",
                  [f"{d / _m.sqrt(va + vb):.2f}", f"{d / ((va + vb) / n):.2f}", f"{d * se:.2f}"], f"SE = √({va}/{n} + {vb}/{n}) = {se:.3f}; t = {d} / SE.")
@mcq_t("means")
def m_skew(rng):
    return finish(rng, "m_skew", "One customer spent 100 times the average during an A/B test. What is reasonable?", "", "Cap extreme values at a pre-agreed percentile, and say so",
                  ["Delete the customer without saying", "Report the raw means as they are", "Restart until no big spenders appear"], "Winsorising limits one person's influence while keeping the record.")
@mcq_t("power")
def m_mde(rng):
    k = rng.choice([2, 3])
    return finish(rng, "m_mde", f"Making the minimum detectable effect {k} times smaller changes the sample size how?", "", f"About {k * k} times larger",
                  [f"{k} times larger", f"{k} times smaller", "It does not change"], f"n depends on 1 / effect², so {k}× smaller needs {k * k}× the users.")
@mcq_t("power")
def m_lowpower(rng):
    pw = rng.choice([20, 30, 40])
    return finish(rng, "m_lowpower", f"A test with {pw}% power finds no significant difference. What is the right conclusion?", "", "The test was too small to tell",
                  ["The new version does not work", "The new version is worse", "The p-value must be wrong"], f"A real effect of the planned size would be missed {100 - pw}% of the time.")
@mcq_t("power")
def m_peek(rng):
    return finish(rng, "m_peek", "A team checks its A/B test daily and stops when p < 0.05. What happens to false positives?", "", "They rise well above 5%",
                  ["They stay at exactly 5%", "They fall below 5%", "They become zero"], "Every look is another chance for noise to cross the line.")
@mcq_t("power")
def m_bonf(rng):
    m = rng.choice([4, 5, 10, 20])
    return finish(rng, "m_bonf", f"You test {m} metrics with an overall α of 0.05. What is the Bonferroni threshold for each?", "", f"{0.05 / m:g}",
                  ["0.05", f"{0.05 * m:g}", f"{round(1 - 0.95 ** (1 / m), 5):g}" if m != 1 else "0.1"], "Divide α by the number of tests.")

# ---------------- coding ----------------
@code_t("logic")
def k_p(rng):
    z = round(rng.uniform(0.5, 3.5), 2)
    return task("k_p", "From z to p", "Set `p_two` to the two-sided and `p_one` to the one-sided (upper tail) p-value of `z`, using `NormalDist`, both rounded to 4, and `reject` to True if the two-sided p is below 0.05.",
                f"from statistics import NormalDist\nz = {z}", "p_two = \np_one = \nreject = ", [["[p_two, p_one]", [round(2 * (1 - _ND().cdf(z)), 4), round(1 - _ND().cdf(z), 4)], "a p-value is wrong."], ["reject", round(2 * (1 - _ND().cdf(z)), 4) < 0.05, "reject is wrong."]],
                "2 * (1 - NormalDist().cdf(abs(z)))", "p_two = round(2 * (1 - NormalDist().cdf(abs(z))), 4)\np_one = round(1 - NormalDist().cdf(z), 4)\nreject = p_two < 0.05")
@code_t("logic")
def k_errors(rng):
    out = [(rng.choice([True, False]), rng.choice([True, False])) for _ in range(rng.randint(12, 20))]
    t1 = sum(1 for r, e in out if r and not e); t2 = sum(1 for r, e in out if not r and e)
    return task("k_errors", "Count the errors", "Each pair in `results` is (rejected H0, effect really exists). Set `type1` to the number of false positives and `type2` to the number of false negatives.",
                f"results = {out}", "type1 = \ntype2 = ", [["[type1, type2]", [t1, t2], "type1 or type2 is wrong."]],
                "type1: rejected and no real effect; type2: kept and a real effect", "type1 = sum(1 for r, e in results if r and not e)\ntype2 = sum(1 for r, e in results if not r and e)")
@code_t("perm")
def k_perm(rng):
    a = [rng.randint(25, 35) for _ in range(6)]; b = [x + rng.randint(-2, 6) for x in rng.sample(a, 6)]; seed = rng.randint(1, 999)
    setup = PD + f"rng = np.random.default_rng({seed})\nold = np.array({a})\nnew = np.array({b})"
    expr = "(lambda pooled, obs: float(np.mean([(lambda s: abs(s[6:].mean() - s[:6].mean()) >= abs(obs))(rng.permutation(pooled)) for _ in range(5000)])))(np.concatenate([old, new]), new.mean() - old.mean())"
    return task("k_perm", "A permutation test", "Set `observed` to new.mean() − old.mean(). Then 5,000 times: `s = rng.permutation(pooled)` and compare |s[6:].mean() − s[:6].mean()| with |observed|. Set `p` to the share at least as extreme.",
                setup, "pooled = np.concatenate([old, new])\nobserved = \np = ", [["float(observed)", float(sum(b) / 6 - sum(a) / 6), "observed is wrong."], ["float(p)", ev(setup, expr), "p is wrong (use rng.permutation 5,000 times, in order)."]],
                "count += abs(s[6:].mean() - s[:6].mean()) >= abs(observed)", "pooled = np.concatenate([old, new])\nobserved = new.mean() - old.mean()\ncount = 0\nfor _ in range(5000):\n    s = rng.permutation(pooled)\n    count += abs(s[6:].mean() - s[:6].mean()) >= abs(observed)\np = count / 5000")
@code_t("perm")
def k_exact(rng):
    a = rng.sample(range(20, 40), 4); b = rng.sample(range(22, 44), 4)
    from itertools import combinations
    pool = a + b; obs = sum(b) / 4 - sum(a) / 4
    cnt = sum(abs(sum(pool[i] for i in range(8) if i not in c) / 4 - sum(pool[i] for i in c) / 4) >= abs(obs) - 1e-9 for c in combinations(range(8), 4))
    return task("k_exact", "An exact permutation test", "With only 8 values, try **every** split into two groups of 4 with `itertools.combinations(range(8), 4)`. Set `p` to the share of the 70 splits whose |mean difference| is at least |observed| (allow 1e-9 for rounding).",
                f"from itertools import combinations\nold = {a}\nnew = {b}\npooled = old + new\nobserved = sum(new) / 4 - sum(old) / 4", "p = ", [["round(p, 4)", round(cnt / 70, 4), "p is wrong."]],
                "for c in combinations(range(8), 4): group A is the indices in c, group B the rest", "count = 0\nfor c in combinations(range(8), 4):\n    g1 = [pooled[i] for i in c]\n    g2 = [pooled[i] for i in range(8) if i not in c]\n    count += abs(sum(g2) / 4 - sum(g1) / 4) >= abs(observed) - 1e-9\np = count / 70")
@code_t("proportions")
def k_z(rng):
    xa, na, xb, nb = ab(rng); z, p = ztest(xa, na, xb, nb)
    return task("k_z", "The two-proportion z-test", "Set `pool`, `se` (pooled), `z` and the two-sided `p` for the test of B against A. Round z to 3 and p to 4.",
                f"import math\nfrom statistics import NormalDist\nxa, na, xb, nb = {xa}, {na}, {xb}, {nb}", "pool = \nse = \nz = \np = ", [["z", round(z, 3), "z is wrong."], ["p", round(p, 4), "p is wrong."]],
                "pool = (xa + xb) / (na + nb); se = math.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))", "pool = (xa + xb) / (na + nb)\nse = math.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))\nzz = (xb / nb - xa / na) / se\nz = round(zz, 3)\np = round(2 * (1 - NormalDist().cdf(abs(zz))), 4)")
@code_t("proportions")
def k_ci(rng):
    xa, na, xb, nb = ab(rng); pa, pb = xa / na, xb / nb; se = _m.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb); d = pb - pa
    return task("k_ci", "Effect with a confidence interval", "Set `diff` to p_B − p_A in percentage points (rounded to 2), `ci` to the 95% interval in points with the **unpooled** SE and 1.96 (each end rounded to 2), and `lift` to the relative lift (rounded to 3).",
                f"import math\nxa, na, xb, nb = {xa}, {na}, {xb}, {nb}", "diff = \nci = \nlift = ", [["diff", round(d * 100, 2), "diff is wrong."], ["list(ci)", [round((d - 1.96 * se) * 100, 2), round((d + 1.96 * se) * 100, 2)], "ci is wrong."], ["lift", round(d / pa, 3), "lift is wrong."]],
                "se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)", "pa, pb = xa / na, xb / nb\nse = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)\nd = pb - pa\ndiff = round(d * 100, 2)\nci = (round((d - 1.96 * se) * 100, 2), round((d + 1.96 * se) * 100, 2))\nlift = round(d / pa, 3)")
@code_t("proportions")
def k_chi(rng):
    xa, na, xb, nb = ab(rng); setup = PD + f"table = [[{xa}, {na - xa}], [{xb}, {nb - xb}]]"
    return task("k_chi", "Cross-check with chi-square", "Use `stats.chi2_contingency(table, correction=False)` and set `chi2` (rounded to 3) and `p` (rounded to 4).",
                setup, "chi2 = \np = ", [["[float(chi2), float(p)]", ev(setup, "(lambda r: [float(round(r[0], 3)), float(round(r[1], 4))])(stats.chi2_contingency(table, correction=False))"), "chi2 or p is wrong."]],
                "chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)", "c, pp, dof, expected = stats.chi2_contingency(table, correction=False)\nchi2 = round(c, 3)\np = round(pp, 4)")
@code_t("means")
def k_welch(rng):
    a = [rng.randint(25, 36) for _ in range(rng.randint(7, 10))]; b = [rng.randint(27, 40) for _ in range(rng.randint(7, 10))]
    setup = PD + f"old = np.array({a})\nnew = np.array({b})"
    return task("k_welch", "Welch's t-test", "Set `t` and `p` from `stats.ttest_ind(new, old, equal_var=False)` (t rounded to 3, p to 4), and `se` to the Welch standard error by hand, √(var_old/n_old + var_new/n_new) with ddof=1, rounded to 3.",
                setup, "t = \np = \nse = ", [["[float(t), float(p)]", ev(setup, "(lambda r: [float(round(r.statistic, 3)), float(round(r.pvalue, 4))])(stats.ttest_ind(new, old, equal_var=False))"), "t or p is wrong."],
                                                 ["float(se)", ev(setup, "float(round(np.sqrt(old.var(ddof=1) / len(old) + new.var(ddof=1) / len(new)), 3))"), "se is wrong."]],
                "stats.ttest_ind(new, old, equal_var=False)", "r = stats.ttest_ind(new, old, equal_var=False)\nt = round(r.statistic, 3)\np = round(r.pvalue, 4)\nse = round(np.sqrt(old.var(ddof=1) / len(old) + new.var(ddof=1) / len(new)), 3)")
@code_t("means")
def k_paired(rng):
    before = [round(rng.uniform(7.2, 9.6), 1) for _ in range(8)]; after = [round(x - rng.uniform(0, 0.6), 1) for x in before]
    setup = PD + f"before = np.array({before})\nafter = np.array({after})"
    return task("k_paired", "Before and after: a paired test", "Set `p_paired` from `stats.ttest_rel(after, before)` and `p_wrong` from an unpaired Welch test, both rounded to 4, and `change` to the mean of after − before rounded to 3.",
                setup, "p_paired = \np_wrong = \nchange = ", [["[float(p_paired), float(p_wrong)]", ev(setup, "[float(round(stats.ttest_rel(after, before).pvalue, 4)), float(round(stats.ttest_ind(after, before, equal_var=False).pvalue, 4))]"), "a p-value is wrong."],
                                                              ["float(change)", ev(setup, "float(round((after - before).mean(), 3))"), "change is wrong."]],
                "stats.ttest_rel(after, before).pvalue", "p_paired = round(stats.ttest_rel(after, before).pvalue, 4)\np_wrong = round(stats.ttest_ind(after, before, equal_var=False).pvalue, 4)\nchange = round((after - before).mean(), 3)")
@code_t("means")
def k_cap(rng):
    xs = [rng.choice([0, 0, 0, rng.randint(5, 80)]) for _ in range(30)]; xs[rng.randrange(30)] = rng.randint(2000, 6000); q = rng.choice([90, 95, 99])
    setup = PD + f"rev = np.array({xs})"
    return task("k_cap", "Cap extreme spenders", f"Set `cap` to the {q}th percentile of `rev` (`np.percentile`), `capped` to `np.minimum(rev, cap)`, and `means` to a tuple of the raw mean and the capped mean, each rounded to 2.",
                setup, "cap = \ncapped = \nmeans = ", [["float(cap)", ev(setup, f"float(np.percentile(rev, {q}))"), "cap is wrong."], ["[float(x) for x in means]", ev(setup, f"[float(round(rev.mean(), 2)), float(round(np.minimum(rev, np.percentile(rev, {q})).mean(), 2))]"), "means is wrong."]],
                f"np.percentile(rev, {q})", f"cap = np.percentile(rev, {q})\ncapped = np.minimum(rev, cap)\nmeans = (round(rev.mean(), 2), round(capped.mean(), 2))")
@code_t("power")
def k_n(rng):
    p1 = rng.choice([0.03, 0.04, 0.05, 0.1]); p2 = round(p1 + rng.choice([0.002, 0.004, 0.005, 0.01]), 3); pw = rng.choice([0.8, 0.9])
    return task("k_n", "Sample size per group", f"Set `n` to the users needed per group to detect {p1} → {p2} with α = 0.05 and power {pw}, using the formula from the lesson and `NormalDist().inv_cdf`, rounded up.",
                f"import math\nfrom statistics import NormalDist\np1, p2, alpha, power = {p1}, {p2}, 0.05, {pw}", "n = ", [["n", nsize(p1, p2, 0.05, pw), "n is wrong."]],
                "(za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2", "za = NormalDist().inv_cdf(1 - alpha / 2)\nzb = NormalDist().inv_cdf(power)\nn = math.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)")
@code_t("power")
def k_bonf(rng):
    names = ["conversion", "revenue", "time on page", "returns", "tickets", "signups", "refunds"]; k = rng.randint(4, 7)
    pv = {n: rng.choice([0.001, 0.003, 0.008, 0.012, 0.02, 0.04, 0.2, 0.5]) for n in rng.sample(names, k)}
    return task("k_bonf", "Correct for multiple tests", "Set `threshold` to 0.05 divided by the number of tests, and `winners` to the sorted list of metrics whose p-value is below it.",
                f"p_values = {pv!r}", "threshold = \nwinners = ", [["threshold", 0.05 / k, "threshold is wrong."], ["winners", sorted(n for n, p in pv.items() if p < 0.05 / k), "winners is wrong."]],
                "sorted(k for k, p in p_values.items() if p < threshold)", "threshold = 0.05 / len(p_values)\nwinners = sorted(k for k, p in p_values.items() if p < threshold)")
@code_t("power")
def k_power(rng):
    p1, p2 = rng.choice([(0.04, 0.044), (0.05, 0.056), (0.1, 0.11)]); n = rng.choice([5000, 10000, 20000, 40000])
    se = _m.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n); pw = 1 - _ND().cdf(_ND().inv_cdf(0.975) - (p2 - p1) / se)
    return task("k_power", "Power of a planned test", "Set `se` to √(p1(1 − p1)/n + p2(1 − p2)/n) and `power` to `1 − NormalDist().cdf(1.959964 − (p2 − p1) / se)`, rounded to 3. Use `NormalDist().inv_cdf(0.975)` for 1.959964.",
                f"import math\nfrom statistics import NormalDist\np1, p2, n = {p1}, {p2}, {n}", "se = \npower = ", [["power", round(pw, 3), "power is wrong."]],
                "1 - NormalDist().cdf(NormalDist().inv_cdf(0.975) - (p2 - p1) / se)", "se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)\npower = round(1 - NormalDist().cdf(NormalDist().inv_cdf(0.975) - (p2 - p1) / se), 3)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
