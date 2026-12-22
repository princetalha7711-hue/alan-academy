export default {
  id: 'proj-ab-test-analysis', course: 'ds', title: 'A/B test analysis for a new checkout', domain: 'retail',
  level: 'Intermediate', minutes: 150,
  roles: ['Data scientist', 'Product analyst', 'Experimentation analyst'],
  skills: ['Power analysis and sample-size planning', 'Sample-ratio-mismatch checks', 'Two-proportion z-test and confidence intervals', 'Guardrail metrics and non-inferiority margins', 'CUPED variance reduction', 'Writing a decision memo for a product team'],
  trend: `Online experiments are how product teams at e-commerce, streaming and software companies decide what ships, and most of them run on an in-house or vendor experimentation platform. Variance reduction with pre-experiment data (CUPED and its descendants) is now a standard feature of those platforms, because it lets teams reach a decision with fewer users. Interviews for product data scientist roles routinely ask candidates to plan, check and read an A/B test end to end.`,
  brief: `You are the data scientist embedded with the checkout team of an online grocery store. The team has redesigned the checkout page: fewer form fields, saved addresses shown first, and a single "Place order" button. Priya, the product manager, wants to know whether to roll it out to everyone.

Before launch, you and Priya agreed a plan, and you will now hold yourself to it:

- **Primary metric**: conversion, the share of visitors who place at least one order during the two-week test.
- **Secondary metric**: revenue per visitor over the same window.
- **Guardrail**: page load time. The new page loads an extra script, and the performance team will block any change that slows the page by 2% or more.
- **Minimum detectable effect**: a 1.2 percentage-point lift on a 12% baseline (10% relative), with 5% significance and 80% power.

Your deliverable is a short decision memo: ship, do not ship, or inconclusive, with the numbers behind it. A senior reviewer will check that the plan came first, that the randomisation worked, that the uncertainty is reported, and that the guardrail was respected. You will build the analysis in six graded steps; each step can use the functions from earlier steps.

*The data are synthetic and all figures are illustrative.*`,
  data: `From step 2 on, a setup block defines **make_experiment(n=30000, seed=7)** and the table **DF**, one row per visitor. Each visitor is assigned to control or treatment with probability one half. About 40% are returning customers with spending in the 28 days before the test (pre_revenue); new visitors have 0. The number of orders in the test window is Poisson, with a rate that grows with past spending and is 12% higher in treatment. Revenue is orders times a basket value of about 38. Page load time is log-normal around 1,200 ms and 1% slower in treatment.

| Column | Meaning |
|---|---|
| user_id | identifier |
| group | 'control' or 'treatment' |
| pre_revenue | spend in the 28 days before the test (the CUPED covariate) |
| converted | 1 if the visitor placed at least one order during the test |
| revenue | spend during the test |
| load_ms | page load time of the checkout page in milliseconds |`,
  steps: [
    { h: 'Step 1: Power and sample size, before any data', md: `A test is planned before it is run. If you look at the data first and then decide how long to run, you will stop when the result looks good, and your false-positive rate will be far above 5%.

For a two-sided test of two proportions, the sample size per arm is

n = ( z₁₋α/₂ · √(2 p̄ (1 − p̄)) + z₁₋β · √(p₀(1 − p₀) + p₁(1 − p₁)) )² / δ²

where p₀ is the baseline conversion, δ is the minimum detectable effect (an absolute difference), p₁ = p₀ + δ, p̄ = (p₀ + p₁)/2, α is the significance level, 1 − β is the power, and z_q is the q-quantile of the standard normal distribution. The first term describes the noise under the null hypothesis, the second under the alternative.

Write:

- **z(q)**: the standard normal quantile, using statistics.NormalDist().inv_cdf (no scipy needed).
- **sample_size_per_arm(p0, mde, alpha=0.05, power=0.8)**: the formula above, rounded **up** to an int.
- **power_at(n, p0, mde, alpha=0.05)**: the approximate power with n users per arm, Φ(δ / SE − z₁₋α/₂), where SE = √(p₀(1 − p₀)/n + p₁(1 − p₁)/n) and Φ is NormalDist().cdf.

For the agreed plan (12% baseline, 1.2-point MDE) you need about 12,000 visitors per arm. Note how the cost grows: halving the MDE roughly quadruples the sample, because n scales with 1/δ². A senior reviewer asks where the baseline came from (recent traffic, not a good week last year) and whether the MDE is a change the business would actually care about.`,
      starter: `import math
from statistics import NormalDist

def z(q):
    pass

def sample_size_per_arm(p0, mde, alpha=0.05, power=0.8):
    pass

def power_at(n, p0, mde, alpha=0.05):
    pass
`,
      tests: `assert abs(z(0.975) - 1.959964) < 1e-5 and abs(z(0.8) - 0.841621) < 1e-5
n = sample_size_per_arm(0.12, 0.012)
assert isinstance(n, int) and n == 12004, n
assert 3.8 < sample_size_per_arm(0.12, 0.006) / n < 4.2
assert sample_size_per_arm(0.12, 0.012, power=0.9) > n
assert sample_size_per_arm(0.12, 0.012, alpha=0.01) > n
assert abs(power_at(n, 0.12, 0.012) - 0.8) < 0.01
assert power_at(15000, 0.12, 0.012) > 0.85 and power_at(5000, 0.12, 0.012) < 0.5
print('All tests passed!')
`,
    },
    { h: 'Step 2: Check the randomisation (sample-ratio mismatch)', md: `The test ran for two weeks and collected 30,000 visitors. Before you look at any outcome, check that the split between arms matches the design. A **sample-ratio mismatch** (SRM) means the assignment or the logging is broken: for example, a redirect that drops slow-loading treatment users, or a bot filter that treats the arms differently. When an SRM is present, every metric is suspect, and no amount of statistics fixes it.

The check is a chi-square goodness-of-fit test. With expected counts E_c = N(1 − s) and E_t = N·s for a planned treatment share s,

χ² = (n_c − E_c)² / E_c + (n_t − E_t)² / E_t

With two groups χ² has one degree of freedom, so its p-value equals the two-sided normal p-value of √χ²: p = 2(1 − Φ(√χ²)).

Write **srm_check(n_control, n_treatment, expected_share=0.5)** returning a dict with 'chi2', 'p_value' and 'srm' (True when p < 0.001). Experimentation teams use a strict threshold like 0.001 because they run this check on every test and do not want false alarms, and because a real SRM usually produces a tiny p-value.

The setup defines DF. Run your check on its group counts: 15,108 control versus 14,892 treatment looks uneven, but p is about 0.21, which is ordinary chance. A split of 15,400 versus 14,600 would be a red flag.`,
      setup: `import numpy as np, pandas as pd
def make_experiment(n=30000, seed=7):
    rng = np.random.default_rng(seed)
    treat = (rng.random(n) < 0.5).astype(int)
    returning = rng.random(n) < 0.4
    pre = np.where(returning, rng.gamma(0.8, 60.0, n), 0.0).round(2)
    lam = (0.05 + pre / 200) * (1 + 0.12 * treat)
    orders = rng.poisson(lam)
    revenue = (orders * 38 * rng.lognormal(0, 0.25, n)).round(2)
    load = (rng.lognormal(np.log(1200), 0.25, n) * (1 + 0.01 * treat)).round(0)
    return pd.DataFrame({'user_id': [f'U{i:06d}' for i in range(n)],
                         'group': np.where(treat == 1, 'treatment', 'control'),
                         'pre_revenue': pre, 'converted': (orders > 0).astype(int),
                         'revenue': revenue, 'load_ms': load})
DF = make_experiment()
`,
      starter: `def srm_check(n_control, n_treatment, expected_share=0.5):
    pass
`,
      tests: `counts = DF['group'].value_counts()
r = srm_check(int(counts['control']), int(counts['treatment']))
assert abs(r['chi2'] - 1.5552) < 1e-4, r
assert abs(r['p_value'] - 0.2124) < 1e-3 and r['srm'] is False
b = srm_check(15400, 14600)
assert abs(b['chi2'] - 21.3333) < 1e-3 and b['p_value'] < 1e-5 and bool(b['srm']) is True
u = srm_check(9000, 1000, expected_share=0.1)
assert u['chi2'] < 1e-9 and u['srm'] is False
print('All tests passed!')
`,
    },
    { h: 'Step 3: Conversion difference, confidence interval and z-test', md: `Now the primary metric. Write **two_proportion_test(x_c, n_c, x_t, n_t, alpha=0.05)** where x is the number of converters and n the number of visitors in each arm. Return a dict with:

- 'p_control', 'p_treatment': the two conversion rates
- 'diff': p_t − p_c (absolute, in proportion units)
- 'rel_lift': diff / p_c
- 'z' and 'p_value': the two-sided z-test, using the **pooled** rate p = (x_c + x_t)/(n_c + n_t) in SE₀ = √(p(1 − p)(1/n_c + 1/n_t)), because under the null hypothesis both arms share one rate
- 'ci': a (low, high) tuple, diff ± z₁₋α/₂ · SE, using the **unpooled** SE = √(p_c(1 − p_c)/n_c + p_t(1 − p_t)/n_t), because the interval describes the world where the rates differ

On DF you should find conversion rising from about 12.05% to 13.24%: a lift of about 1.19 points, with a 95% interval of roughly 0.44 to 1.94 points and p ≈ 0.002.

Report the interval, not only the p-value. "p = 0.002" tells Priya the effect is probably not zero; "between 0.4 and 1.9 points" tells her how much it could be worth, which is what she needs to plan. A senior reviewer also asks whether this was the one pre-registered primary metric. If you tested ten metrics and reported the one that came out significant, the 5% error rate no longer holds.`,
      starter: `def two_proportion_test(x_c, n_c, x_t, n_t, alpha=0.05):
    pass
`,
      tests: `r = two_proportion_test(100, 1000, 130, 1000)
assert abs(r['diff'] - 0.03) < 1e-12 and abs(r['rel_lift'] - 0.3) < 1e-12
assert abs(r['z'] - 2.1027) < 1e-3, r['z']
assert abs(r['ci'][0] - 0.002068) < 1e-5 and abs(r['ci'][1] - 0.057932) < 1e-5, r['ci']
c, t = DF[DF.group == 'control'], DF[DF.group == 'treatment']
r = two_proportion_test(int(c.converted.sum()), len(c), int(t.converted.sum()), len(t))
assert abs(r['p_control'] - 0.120466) < 1e-5 and abs(r['p_treatment'] - 0.132353) < 1e-5
assert abs(r['p_value'] - 0.00195) < 2e-4 and r['ci'][0] > 0.004 and r['ci'][1] < 0.02
w = two_proportion_test(100, 1000, 130, 1000, alpha=0.01)
assert w['ci'][0] < 0
print('All tests passed!')
`,
    },
    { h: 'Step 4: The guardrail metric', md: `A change can win on its primary metric while hurting something the company cares about. Guardrails are metrics that must not get worse beyond an agreed margin. Here the margin is a 2% slowdown in mean page load time.

The right question is not "is the slowdown statistically significant?" but "can we rule out a slowdown of 2% or more?". That is a **non-inferiority** check: the change passes when the upper end of the confidence interval for the difference lies below the margin.

Write:

- **mean_diff_ci(y_c, y_t, alpha=0.05)**: return a dict with 'diff' (mean of treatment minus mean of control), 'se' = √(s_c²/n_c + s_t²/n_t) using sample variances (ddof=1), and 'ci' as a (low, high) tuple. This is Welch's standard error with a normal quantile, which is fine at these sample sizes.
- **guardrail_check(y_c, y_t, margin_rel=0.02)**: return a dict with 'diff', 'ci', 'limit' = margin_rel × mean of control, and 'passes' = True when ci[1] < limit.

On DF the new page is about 13 ms slower, with an interval of roughly 6 to 20 ms, and the limit is about 25 ms. Notice the subtlety: the slowdown **is** statistically significant (the interval excludes zero), yet the guardrail passes, because the team agreed in advance that anything under 2% is acceptable. A senior reviewer checks that margin was written down before the test, and asks the performance team to look at the 95th percentile too, since slow pages hurt the users on poor connections most.`,
      starter: `import numpy as np

def mean_diff_ci(y_c, y_t, alpha=0.05):
    pass

def guardrail_check(y_c, y_t, margin_rel=0.02):
    pass
`,
      tests: `import numpy as np
r = mean_diff_ci([1, 2, 3, 4], [2, 3, 4, 5, 6])
assert abs(r['diff'] - 1.5) < 1e-12 and abs(r['se'] - np.sqrt(5 / 3 / 4 + 2.5 / 5)) < 1e-12
c, t = DF[DF.group == 'control'], DF[DF.group == 'treatment']
g = guardrail_check(c.load_ms, t.load_ms)
assert abs(g['diff'] - 12.72) < 0.01 and abs(g['limit'] - 24.763) < 0.01, g
assert g['ci'][0] > 0 and g['ci'][1] < g['limit'] and bool(g['passes']) is True
assert guardrail_check(c.load_ms, t.load_ms, margin_rel=0.01)['passes'] is False
print('All tests passed!')
`,
    },
    { h: 'Step 5: CUPED variance reduction on revenue', md: `Revenue per visitor is a noisy metric: most visitors spend nothing and a few spend a lot. But much of that noise is predictable from what each visitor spent **before** the test. CUPED (Controlled-experiment Using Pre-Experiment Data, Deng, Xu, Kohavi and Walker, 2013) removes the predictable part:

y_adj = y − θ (x − x̄), with θ = cov(x, y) / var(x)

where y is revenue during the test, x is pre_revenue, and θ and x̄ are computed on all visitors pooled across both arms. Because x was measured before assignment, it is independent of the treatment, so the adjustment does not bias the difference in means. It only shrinks the variance, by a factor of about 1 − ρ², where ρ is the correlation between x and y.

Write:

- **cuped(y, x)**: return (y_adj as a numpy array, theta as a float), using sample covariance and variance with ddof=1.
- **cuped_compare(df)**: return a dict with 'theta', 'raw' = mean_diff_ci on revenue, 'cuped' = mean_diff_ci on the adjusted revenue, and 'variance_reduction' = 1 − (SE_cuped / SE_raw)².

On DF the correlation is about 0.47, so the variance falls by about 22%: the same precision as running the test with roughly 28% more visitors, for free. The two point estimates differ slightly (0.66 raw, 0.73 adjusted) because the arms happened to differ a little in past spending; the adjusted estimate corrects for that chance imbalance. In review, a senior checks that the covariate was measured strictly before assignment. If you used a covariate the treatment could affect, the adjustment would remove part of the real effect.`,
      starter: `def cuped(y, x):
    pass

def cuped_compare(df):
    pass
`,
      tests: `import numpy as np
y_adj, th = cuped(np.array([1., 2., 3., 4.]), np.array([2., 4., 6., 8.]))
assert abs(th - 0.5) < 1e-12 and np.allclose(y_adj, 2.5)
r = cuped_compare(DF)
assert abs(r['theta'] - 0.2148) < 1e-3, r['theta']
assert abs(r['raw']['diff'] - 0.6589) < 1e-3 and abs(r['cuped']['diff'] - 0.7306) < 1e-3
assert r['cuped']['se'] < r['raw']['se']
assert 0.18 < r['variance_reduction'] < 0.27, r['variance_reduction']
y2, _ = cuped(DF['revenue'], DF['pre_revenue'])
assert abs(y2.mean() - DF['revenue'].mean()) < 1e-9
print('All tests passed!')
`,
    },
    { h: 'Step 6: The decision memo', md: `Bring everything together in **decision_memo(df)**, which returns a dict with 'decision', 'conversion' (from two_proportion_test), 'guardrail' (from guardrail_check on load_ms), 'revenue' (from cuped_compare), 'srm' (from srm_check) and 'memo'.

Apply the decision rule you would agree with Priya before the test, in this order:

1. If the SRM check fails: **'investigate'**. Do not read any metric.
2. Else if the conversion interval lies entirely above 0 and the guardrail passes: **'ship'**.
3. Else if the conversion interval lies entirely below 0 or the guardrail fails: **'do not ship'**.
4. Otherwise: **'inconclusive'**.

The **memo** is 60 to 200 words for Priya and her director. It starts with the decision, then gives the conversion rates, the lift in percentage points with its 95% interval (written as numbers like 0.44 and 1.94), the revenue change, the guardrail result, and the caveats.

Good caveats are specific. Two weeks may include a **novelty effect**: returning customers may click around a new page more at first. The result applies to the traffic mix of those two weeks. And the revenue change is a secondary metric, so treat it as supporting evidence rather than the reason to ship. A senior reviewer reads the memo and should be able to reconstruct the decision rule from it without opening the notebook.`,
      starter: `def decision_memo(df):
    pass
`,
      tests: `r = decision_memo(DF)
for k in ['decision', 'conversion', 'guardrail', 'revenue', 'srm', 'memo']:
    assert k in r, k
assert r['decision'] == 'ship', r['decision']
n = len(r['memo'].split())
assert 60 <= n <= 200, n
assert r['memo'].lower().startswith('decision')
lo, hi = r['conversion']['ci']
assert f"{lo * 100:.2f}" in r['memo'] and f"{hi * 100:.2f}" in r['memo']
flat = DF.copy()
flat.loc[flat.group == 'treatment', 'converted'] = DF.loc[DF.group == 'control', 'converted'].values[:int((DF.group == 'treatment').sum())]
assert decision_memo(flat)['decision'] in ('inconclusive', 'do not ship')
bad = DF[~((DF.group == 'treatment') & (DF.index % 10 == 0))]
assert decision_memo(bad)['decision'] == 'investigate'
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'States the primary metric, guardrail, MDE, significance level and power before analysing, and shows the sample-size calculation.',
    'Runs the sample-ratio check first and explains what it would mean if it failed.',
    'Reports the conversion lift as an absolute and relative difference with a confidence interval, not only a p-value.',
    'Treats the guardrail as a non-inferiority check against a pre-agreed margin, and explains why a significant slowdown can still pass.',
    'Explains CUPED in plain words, why the covariate must be pre-treatment, and how much variance it removed.',
    'Writes a memo a product manager can act on, with specific caveats (novelty effect, traffic mix, secondary metric).',
  ],
  stretch: [
    'Simulate the cost of peeking: run 1,000 A/A tests on data with no effect, check the p-value every day for 14 days, and count how often any day shows p < 0.05. Then read about sequential testing methods that make peeking safe.',
    'Apply CUPED to conversion as well, using a binary covariate (returning customer) or pre_revenue, and compare the variance reduction with the revenue result.',
    'Revenue is heavy-tailed. Compare the raw interval with a bootstrap interval (resample visitors 2,000 times) and with a version where revenue is capped at its 99th percentile.',
    'At production scale the same analysis runs on an experimentation platform reading from a warehouse: write the metric definitions as SQL, and describe how assignment logs and event logs are joined so that SRM is checked automatically for every test.',
  ],
  tools: ['Optimizely', 'Statsig', 'Eppo', 'GrowthBook', 'BigQuery', 'Snowflake', 'statsmodels'],
};
