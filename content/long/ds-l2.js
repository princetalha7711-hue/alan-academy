export default {
  'ds-2-1': {
    minutes: 55,
    objectives: [
      'State a null and alternative hypothesis for a business or clinical question and explain what a p-value does and does not mean',
      'Run a two-proportion z-test and a confidence interval for an A/B test by hand and in Python',
      'Calculate the sample size an experiment needs from a baseline rate, a minimum detectable effect, alpha and power',
      'Recognise the failure modes that make experiments untrustworthy: peeking, multiple comparisons, sample ratio mismatch and novelty effects',
    ],
    prerequisites: ['ds-1-4'],
    sections: [
      { h: 'The question an experiment answers', md: `An online shop changes the colour and wording of its checkout button. In the week after the change, conversion rises from 10.0% to 10.8%. Should the team keep the new button?

The honest answer is "it depends on how much 10.8% could move around by chance". Visitors arrive at random, buy at random, and two groups of shoppers will never convert at exactly the same rate even if the button did nothing. Before you credit the button, you need a way to ask: if the change had no effect at all, how surprising would a gap of 0.8 percentage points be?

That is the whole idea of a **hypothesis test**. You set up a sceptical default, the **null hypothesis** H₀, which says there is no effect. Here, H₀: the conversion rate with the new button equals the rate with the old one. The **alternative hypothesis** H₁ says there is a difference (two-sided) or a difference in a named direction (one-sided). You then compute how unusual your data would be in a world where H₀ is true. If the data would be very unusual, you reject H₀.

The before-and-after comparison above has a second, worse problem: the week after the change is a different week. A holiday, a marketing email or a competitor's outage could explain the rise. An **A/B test**, also called a randomised controlled experiment, removes that problem. Each visitor is randomly assigned to the old button (control, A) or the new one (treatment, B) during the same period. Randomisation balances everything else, seen and unseen, between the groups on average, so a difference beyond chance can be attributed to the button. This is the same logic as a randomised clinical trial, which is why medicine and tech companies speak the same statistical language.

The vocabulary you need:

- **Unit of randomisation**: what gets assigned (a user, a session, a hospital ward). It should match the unit you analyse.
- **Primary metric**: the one number the decision rests on, chosen before the test. Here, conversion rate per visitor.
- **Guardrail metrics**: numbers that must not get worse, such as refund rate, page load time or, in a trial, adverse events.
- **Significance level α**: the false-positive rate you accept, conventionally 0.05.`,
        check: { q: 'Why is a randomised A/B test more trustworthy than comparing the week before a change with the week after?', options: ['It uses more data, because both groups run at the same time for the whole test', 'Random groups differ only in the change, so seasonality hits both equally', 'It always gives smaller p-values, which makes any real effect easier to see', 'It does not need a null hypothesis, so there is less statistics to get wrong'], answer: 1, why: 'Both arms run at the same time on randomly assigned users, so holidays, campaigns and other shocks hit both arms. A before/after comparison confounds the change with everything else that changed over time.' } },

      { h: 'A worked test by hand', md: `Run the button experiment properly: 10,000 visitors per arm, randomly assigned during the same two weeks.

| arm | visitors n | conversions x | rate p̂ |
|---|---|---|---|
| A (control) | 10,000 | 1,000 | 0.1000 |
| B (new button) | 10,000 | 1,080 | 0.1080 |

**Step 1: the observed difference.** d = p̂_B − p̂_A = 0.1080 − 0.1000 = 0.0080, or 0.8 percentage points. The relative lift is 0.008 / 0.10 = 8%.

**Step 2: the standard error under H₀.** If H₀ is true both arms share one rate, best estimated by pooling: p̄ = (1,000 + 1,080) / 20,000 = 0.104. The standard error of a difference between two proportions is

SE = √( p̄ (1 − p̄) (1/n_A + 1/n_B) ).

Symbol by symbol: p̄(1 − p̄) is the variance of a single visitor's yes/no outcome; dividing by n turns it into the variance of a rate measured on n visitors; the two variances add because the arms are independent; the square root turns variance into a standard deviation. Here SE = √(0.104 × 0.896 × 0.0002) = √0.0000186368 = 0.004317.

**Step 3: the test statistic.** z = d / SE = 0.0080 / 0.004317 = 1.853. The observed gap is 1.85 standard errors from zero.

**Step 4: the p-value.** With thousands of visitors per arm, the central limit theorem makes z approximately standard normal under H₀. The two-sided p-value is the probability of a |z| at least this large: p = 2 × (1 − Φ(1.853)) = 0.064, where Φ is the standard normal cumulative distribution function.

**Step 5: decide.** 0.064 is above α = 0.05, so you do **not** reject H₀. That is not proof that the button does nothing. It means this experiment cannot distinguish an 0.8-point lift from noise.

**Step 6: the confidence interval.** For an interval you no longer assume H₀, so each arm keeps its own rate: SE = √(0.1 × 0.9 / 10,000 + 0.108 × 0.892 / 10,000) = 0.004317 (the same to four decimals here because the rates are close). The 95% interval is 0.0080 ± 1.96 × 0.004317 = [−0.0005, +0.0165]. The data are compatible with anything from a tiny loss to a 1.65-point gain. That range is more useful to a manager than "not significant": the button is probably not harmful and might be worth a lot, so the right next step is a bigger test, not abandonment.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M40 250H600"/><path d="M447.4 250 L447.4 221.9 L454.0 227.2 L460.7 231.6 L467.3 235.3 L473.9 238.4 L480.5 240.9 L487.2 243.0 L493.8 244.6 L500.4 245.9 L507.1 247.0 L513.7 247.7 L520.3 248.3 L527.0 248.8 L533.6 249.1 L540.2 249.4 L546.9 249.6 L553.5 249.7 L560.1 249.8 L566.7 249.9 L573.4 249.9 L580.0 249.9 L580 250 Z" fill="var(--fig-soft)" stroke="none"/><path d="M192.6 250 L192.6 221.9 L186.0 227.2 L179.3 231.6 L172.7 235.3 L166.1 238.4 L159.5 240.9 L152.8 243.0 L146.2 244.6 L139.6 245.9 L132.9 247.0 L126.3 247.7 L119.7 248.3 L113.0 248.8 L106.4 249.1 L99.8 249.4 L93.1 249.6 L86.5 249.7 L79.9 249.8 L73.3 249.9 L66.6 249.9 L60.0 249.9 L60 250 Z" fill="var(--fig-soft)" stroke="none"/><path d="M60.0 249.9 L73.0 249.9 L86.0 249.7 L99.0 249.4 L112.0 248.9 L125.0 247.9 L138.0 246.2 L151.0 243.5 L164.0 239.3 L177.0 233.0 L190.0 224.1 L203.0 212.1 L216.0 196.8 L229.0 178.1 L242.0 156.8 L255.0 133.9 L268.0 110.9 L281.0 90.1 L294.0 73.2 L307.0 62.3 L320.0 58.5 L333.0 62.3 L346.0 73.2 L359.0 90.1 L372.0 110.9 L385.0 133.9 L398.0 156.8 L411.0 178.1 L424.0 196.8 L437.0 212.1 L450.0 224.1 L463.0 233.0 L476.0 239.3 L489.0 243.5 L502.0 246.2 L515.0 247.9 L528.0 248.9 L541.0 249.4 L554.0 249.7 L567.0 249.9 L580.0 249.9" stroke="var(--fig-accent)" stroke-width="3"/><path d="M440.4 70V250" stroke="var(--fig-accent-2)" stroke-width="2.5"/><path d="M447.4 250V200M192.6 250V200" stroke-dasharray="4 4"/><text x="300" y="270" fill="currentColor" stroke="none">z = 0</text><text x="170" y="270" fill="currentColor" stroke="none">−1.96</text><text x="452" y="270" fill="currentColor" stroke="none">+1.96</text><text x="392" y="62" fill="currentColor" stroke="none">observed z = 1.85</text><text x="490" y="215" fill="currentColor" stroke="none">reject H₀</text><text x="70" y="215" fill="currentColor" stroke="none">reject H₀</text><text x="40" y="30" fill="currentColor" stroke="none">distribution of z if the button has no effect (H₀)</text><text x="230" y="292" fill="currentColor" stroke="none">each shaded tail holds 2.5% (α = 0.05)</text></svg>', caption: 'The null distribution of the z statistic. The shaded tails are the rejection region for a two-sided test at α = 0.05. The observed z = 1.85 falls just short of 1.96, giving p = 0.064.' },
        check: { q: 'The test above gave p = 0.064. Which reading is correct?', options: ['There is a 6.4% chance that the new button has no real effect at all on conversion', 'With no real effect, a gap this large would appear in about 6.4% of such tests', 'The button improves conversion with 93.6% probability, which is close to 95%', 'The effect of the button is 6.4% of the baseline conversion rate in control'], answer: 1, why: 'A p-value is computed assuming H₀ is true. It is the probability of data at least this extreme under H₀, not the probability that H₀ is true. Turning it into a probability that the effect is real needs a prior, which is the Bayesian approach.' } },

      { h: 'What a p-value is and is not', md: `The p-value is the most misread number in data science, so pin it down formally. Given a test statistic T and the value t you observed,

p = P( |T| ≥ |t| assuming H₀ is true ).

Read the conditioning carefully: everything is computed in the imaginary world where the null hypothesis holds. That gives three facts worth memorising.

1. **A p-value is not the probability that H₀ is true.** It describes the data given the hypothesis, not the hypothesis given the data.
2. **A p-value is not a measure of effect size.** With 10 million users per arm, a lift of 0.1 percentage points (10.0% to 10.1%) has p < 0.001, yet may not pay for the engineering work. A lift ten times smaller, 0.01 points, would not even be detectable at this size (p is about 0.46). With 200 users, a lift of 5 points can have p = 0.3 and still be the most important finding of the quarter. Always report the estimated effect and its confidence interval next to the p-value.
3. **Under H₀, p-values are uniformly distributed.** If the button truly does nothing, p falls below 0.05 in 5% of experiments, below 0.01 in 1%, and so on. That is what α means: the long-run rate of false positives you accept when there is no effect.

The decision rule creates two kinds of error.

| | H₀ true (no effect) | H₁ true (real effect) |
|---|---|---|
| reject H₀ | **Type I error**, false positive, probability α | correct detection, probability 1 − β = **power** |
| do not reject | correct | **Type II error**, false negative, probability β |

Companies usually set α = 0.05 and aim for power 0.8, meaning they accept missing a real effect of the planned size one time in five. In medicine, regulators typically expect the trial's primary analysis to be pre-specified, and confirmatory trials often target power of 80 to 90%.

**Confidence intervals carry more information.** A 95% confidence interval is the set of effect sizes that a two-sided test at α = 0.05 would not reject. If the interval excludes zero, p < 0.05; if it includes zero, p > 0.05. The interval also tells you the plausible size of the effect, which is what a decision needs. The correct interpretation is about the procedure: if you repeated the experiment many times, 95% of the intervals built this way would contain the true difference.`,
        check: { q: 'A team runs 100 A/B tests of changes that, unknown to them, all have zero effect. Roughly how many will show p < 0.05?', options: ['0', 'About 5', 'About 50', 'It depends on sample size'], answer: 1, why: 'Under H₀ the p-value is uniform on [0, 1], so about 5% of tests fall below 0.05 whatever the sample size. Sample size changes power, the rate of detecting real effects, not the false-positive rate.' } },

      { h: 'Power and sample size: plan before you launch', md: `The button test was **underpowered**. Before running an experiment you decide the smallest effect worth detecting, the **minimum detectable effect** (MDE), and compute how many units you need to detect it with the chosen power. For a difference between two proportions, a standard approximation for the sample size per arm is

n = (z₁₋α/₂ + z₁₋β)² × [ p₁(1 − p₁) + p₂(1 − p₂) ] / (p₂ − p₁)².

Symbol by symbol: p₁ is the baseline rate; p₂ = p₁ + MDE is the rate you hope to detect; z₁₋α/₂ is the normal quantile for the significance level (1.960 for α = 0.05 two-sided); z₁₋β is the quantile for the power (0.842 for 80% power, 1.282 for 90%); the bracket is the sum of the two arms' variances; and the denominator is the squared effect. The formula says: you need enough data for the standard error to be small compared with the effect, with a safety margin of 1.96 + 0.84 = 2.80 standard errors.

**By hand.** Baseline 10%, MDE 1 point (p₂ = 0.11), α = 0.05, power 0.8:

- (1.960 + 0.842)² = 2.802² = 7.849
- variance sum: 0.10 × 0.90 + 0.11 × 0.89 = 0.0900 + 0.0979 = 0.1879
- squared effect: 0.01² = 0.0001
- n = 7.849 × 0.1879 / 0.0001 = 14,749 visitors per arm.

The button test used 10,000 per arm, which gives only 64% power for a true 1-point lift: more than a one-in-three chance of missing it.

Three consequences of the formula drive every planning conversation:

- **Halving the MDE quadruples n.** Detecting 0.5 points needs 57,760 per arm; detecting 2 points needs only 3,839. The effect is squared in the denominator.
- **More power costs more data.** 90% power for the 1-point effect needs 19,744 per arm.
- **Low baselines are expensive.** Rare outcomes (a 1% purchase rate, a 2% adverse event rate) give small absolute effects, and small effects are costly to detect.

If the required sample would take six months of traffic, you have learned something valuable before writing a line of code: choose a more sensitive metric, test a bolder change, or accept that this question cannot be answered by an experiment on this product.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M60 260H610M60 260V30"/><path d="M60 84H600" stroke-dasharray="3 4" opacity="0.6"/><path d="M259.1 84V260" stroke-dasharray="3 4" opacity="0.6"/><path d="M61.4 247.7 L69.0 239.9 L78.0 230.4 L87.0 220.8 L96.0 211.2 L105.0 201.6 L114.0 192.1 L123.0 182.8 L132.0 173.8 L141.0 165.1 L150.0 156.7 L159.0 148.6 L168.0 140.9 L177.0 133.6 L186.0 126.7 L195.0 120.1 L204.0 114.0 L213.0 108.2 L222.0 102.8 L231.0 97.7 L240.0 93.0 L249.0 88.6 L258.0 84.5 L267.0 80.7 L276.0 77.2 L285.0 73.9 L294.0 70.9 L303.0 68.2 L312.0 65.7 L321.0 63.3 L330.0 61.2 L339.0 59.2 L348.0 57.5 L357.0 55.8 L366.0 54.3 L375.0 53.0 L384.0 51.7 L393.0 50.6 L402.0 49.6 L411.0 48.6 L420.0 47.8 L429.0 47.0 L438.0 46.3 L447.0 45.7 L456.0 45.1 L465.0 44.6 L474.0 44.1 L483.0 43.7 L492.0 43.3 L501.0 43.0 L510.0 42.7 L519.0 42.4 L528.0 42.1 L537.0 41.9 L546.0 41.7 L555.0 41.5 L564.0 41.4 L573.0 41.2 L582.0 41.1 L591.0 41.0 L600.0 40.9" stroke="var(--fig-accent)" stroke-width="3"/><circle cx="195" cy="120.1" r="5" fill="var(--fig-accent-2)" stroke="none"/><circle cx="259.1" cy="84" r="5" fill="var(--fig-accent-2)" stroke="none"/><text x="203" y="138" fill="currentColor" stroke="none">10,000 per arm: power 0.64</text><text x="268" y="102" fill="currentColor" stroke="none">14,749 per arm: power 0.80</text><text x="34" y="44" fill="currentColor" stroke="none">1.0</text><text x="34" y="88" fill="currentColor" stroke="none">0.8</text><text x="40" y="264" fill="currentColor" stroke="none">0</text><text x="56" y="280" fill="currentColor" stroke="none">0</text><text x="186" y="280" fill="currentColor" stroke="none">10k</text><text x="320" y="280" fill="currentColor" stroke="none">20k</text><text x="455" y="280" fill="currentColor" stroke="none">30k</text><text x="584" y="280" fill="currentColor" stroke="none">40k</text><text x="250" y="296" fill="currentColor" stroke="none">visitors per arm</text><text x="66" y="24" fill="currentColor" stroke="none">power to detect a lift from 10% to 11% (α = 0.05, two-sided)</text></svg>', caption: 'Power rises with sample size and flattens near 1. The button test sat at 64% power; the planned design of 14,749 per arm reaches the conventional 80%.' },
        check: { q: 'A product manager wants to detect a 0.5-point lift instead of 1 point, with the same baseline, alpha and power. Roughly how does the required sample change?', options: ['It doubles', 'It quadruples', 'It halves', 'It stays the same'], answer: 1, why: 'The effect is squared in the denominator, so halving it multiplies n by about four (14,749 to 57,760 here; slightly less than 4× because the variance term also changes a little).' } },

      { h: 'Running the analysis in Python', md: `You rarely need a statistics package for proportions. Python's standard library has an exact normal distribution object, statistics.NormalDist, with cdf and inv_cdf. The same code works in the browser exercise below.

~~~python
import math
from statistics import NormalDist

Z = NormalDist()   # standard normal, mean 0, sd 1

def two_proportion_ztest(x_a, n_a, x_b, n_b):
    p_a, p_b = x_a / n_a, x_b / n_b
    pooled = (x_a + x_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se
    return z, 2 * (1 - Z.cdf(abs(z)))

def sample_size(p_base, mde, alpha=0.05, power=0.8):
    p2 = p_base + mde
    k = (Z.inv_cdf(1 - alpha / 2) + Z.inv_cdf(power)) ** 2
    return math.ceil(k * (p_base * (1 - p_base) + p2 * (1 - p2)) / mde ** 2)

print(two_proportion_ztest(1000, 10000, 1080, 10000))  # (1.853, 0.0639)
print(sample_size(0.10, 0.01))                          # 14749
~~~

In practice you will also meet:

- **statsmodels**: proportions_ztest and the power classes in statsmodels.stats.power give the same answers and handle unequal arms.
- **Welch's t-test** for continuous metrics such as revenue per user or length of hospital stay: scipy.stats.ttest_ind(a, b, equal_var=False). Revenue is heavily skewed, so check that each arm is large enough for the mean to be roughly normal, or use a bootstrap interval.
- **The chi-square test** of a 2 × 2 table, which for two proportions is the same test as the z-test: χ² = z².
- **Ratio metrics** such as clicks per session when you randomised by user. Sessions from one user are correlated, so the naive standard error is too small; use the delta method or a bootstrap over users.

A good analysis report has a fixed shape: the hypothesis and primary metric (written before launch), the sample sizes and a sample ratio check, the estimated effect with a confidence interval, the p-value, guardrail metrics, and a recommendation that names the decision.`},

      { h: 'How experiments go wrong', md: `Most bad experiment decisions come from process, not arithmetic. These are the failures that experimentation teams at large companies write internal guides about.

**Peeking.** A team checks the dashboard every day and stops as soon as p < 0.05. Each look is another chance for noise to cross the line. In a simulation of two identical arms of 10,000 users checked ten times (after every 1,000 users), 18% of experiments were declared significant at least once, against the nominal 5%. Fix: fix the sample size in advance and analyse once, or use a method designed for continuous monitoring (group-sequential boundaries, always-valid p-values) that the advanced experimentation lesson covers.

**Multiple comparisons.** Test 20 metrics, or 20 user segments, and the chance that at least one shows p < 0.05 when nothing is going on is 1 − 0.95²⁰ = 64%. Fix: name one primary metric before launch. For genuine families of tests, adjust: Bonferroni tests each at α / m (0.05 / 20 = 0.0025), which is conservative; Benjamini–Hochberg controls the false discovery rate and loses less power. Treat segment findings as hypotheses for the next experiment.

**Sample ratio mismatch (SRM).** You designed a 50/50 split but got 50,000 users in A and 48,800 in B. Under correct randomisation the count in A is binomial, so z = (50,000 − 48,800) / √98,800 = 3.82 and p = 0.0001 (equivalently χ² = 14.6 with one degree of freedom). Something is broken: a redirect that drops slow users in B, a bot filter that treats the arms differently, a crash on the new page. When SRM appears, the arms are no longer comparable and the metric results should not be trusted until the cause is found. Run this check on every experiment, first.

**Wrong unit of analysis.** Randomise by user, then analyse page views as if each were independent, and the standard error shrinks artificially because one heavy user contributes hundreds of correlated rows. The same problem appears in medicine when wards or clinics are randomised (a cluster trial) but patients are analysed as independent.

**Novelty and learning effects.** Users click a new design because it is new; the lift fades in week two. Or they need time to learn a better workflow and the lift grows. Run tests for at least one or two full weekly cycles and plot the effect by day.

**Interference.** In a marketplace, a treatment that helps some buyers can take inventory from control buyers, so the arms are not independent. Ride-hailing and ad auctions often randomise by region or time instead of by user for this reason.`,
        check: { q: 'Your 50/50 experiment shows 20,000 users in control and 20,600 in treatment. What do you do first?', options: ['Report the conversion result as planned: 600 users is a small share of 40,600', 'Run a sample ratio check: p ≈ 0.003, so audit assignment and logging first', 'Delete 600 random treatment users so both arms are equal, then run the test', 'Switch to a one-sided test, which corrects for arms of different sizes'], answer: 1, why: 'Under 50/50 randomisation a gap of 600 in 40,600 is about three standard deviations. A sample ratio mismatch usually signals a bug that makes the arms differ in more than the change. Trimming users does not remove the bias.' } },

      { h: 'Where testing is used', md: `**Product and marketing.** Large technology companies run thousands of controlled experiments a year on rankings, prices, layouts and emails. The pattern is always the same: pre-registered primary metric, guardrails, power analysis, SRM check, one analysis at the planned end. Many changes that teams were confident about turn out to have no measurable effect, which is exactly why the discipline exists.

**Medicine.** The randomised controlled trial is the same design with stricter rules: the protocol, primary endpoint, sample size and analysis plan are fixed and registered before enrolment, interim looks follow pre-planned stopping boundaries, and an independent board watches safety (the guardrails). Analysts in hospitals also use tests outside trials, for example to compare readmission rates before and after a care pathway, where the lack of randomisation means confounding must be argued away explicitly.

**Operations and finance.** Pricing tests, call-centre scripts, fraud rule changes and collection strategies are all tested with holdout groups.

The skill employers look for is not computing a z-score; any library does that. It is designing a test whose result a sceptical stakeholder will accept, and explaining an inconclusive result honestly: "we can rule out a loss larger than 0.05 points; we cannot rule out a gain of 1.6 points; to tell them apart we need about 15,000 users per arm".`},
    ],
    caseStudy: { title: 'A free-trial reminder email for a subscription app', domain: 'business', md: `*The figures in this case are illustrative, not from a real company.*

A meditation app gives new users a 7-day free trial. 12% of trial users become paying subscribers. The growth team proposes sending a reminder email on day 5 that summarises what the user has done in the app. Finance says the change is only worth the engineering time if it lifts trial-to-paid conversion by at least 1 percentage point.

**Planning.** With a baseline of 12%, an MDE of 1 point, α = 0.05 two-sided and 80% power, the sample size formula gives 17,166 trial users per arm. The app gets about 3,500 new trials a day, so the team plans a fixed 14-day test, which will collect about 24,000 users per arm, comfortably above the minimum and covering two full weeks. They write down before launch: primary metric, trial-to-paid within 14 days of trial start; guardrails, refund rate among payers and unsubscribe rate; one analysis on day 28, once every user has had 14 days to convert.

**Sample ratio check.** Final counts are 24,000 in control and 24,210 in treatment. z = 210 / √48,210 = 0.96, p = 0.34. No evidence of an assignment problem.

**Primary result.** Control: 2,880 of 24,000 converted (12.00%). Treatment: 3,096 of 24,210 (12.79%). The difference is 0.79 points, z = 2.63, p = 0.009. The 95% confidence interval for the difference is [0.20, 1.38] points.

**Guardrails.** Refunds were 89 of 2,880 payers in control (3.1%) and 102 of 3,096 in treatment (3.3%), p = 0.65. Unsubscribes were flat.

**The decision.** The effect is statistically clear, but the point estimate of 0.79 is below the 1-point bar finance set, and the interval spans 0.2 to 1.4. The analyst presents it that way: "the email very likely helps; the best estimate is 0.8 points, and we cannot tell whether it clears the 1-point bar". Because the email is cheap to maintain once built, the team ships it and stops arguing about the threshold, but they record the result honestly in the experiment log rather than rounding it up to "a 1-point win". A later test of the email's content starts from the new, higher baseline.` },
    mistakes: [
      'Reading p = 0.03 as "a 97% chance the change works". The p-value assumes the null is true; report the effect and confidence interval instead.',
      'Stopping the test the first day the dashboard shows significance. Fix the sample size in advance, or use a sequential method built for repeated looks.',
      'Declaring "no effect" from a non-significant, underpowered test. Report the confidence interval and the power you had for the effect that matters.',
      'Slicing results by many segments and reporting the one that is significant. Name the primary metric before launch and correct for multiple comparisons.',
      'Skipping the sample ratio check. A mismatched split means a broken pipeline, and every metric downstream is suspect.',
      'Analysing at a finer unit than you randomised (page views instead of users), which makes standard errors too small.',
    ],
    interview: [
      { q: 'Explain a p-value to a product manager without jargon.', a: 'Imagine the change did nothing at all. The p-value is how often, in that world, we would still see a difference at least as big as the one we measured, just from random variation in who visited. A small p-value means our result would be rare if nothing were going on. It is not the probability that the change works, and it says nothing about how big the effect is, which is why I always give the estimated lift and its range too.' },
      { q: 'How do you choose the sample size for an A/B test?', a: 'Agree the minimum detectable effect with the business: the smallest lift worth acting on. Take the baseline rate and its variance from historical data, choose alpha (usually 0.05) and power (usually 0.8), and use the power formula or a calculator. Then translate users into days of traffic, round up to whole weeks to cover weekly cycles, and check the test is feasible before launching.' },
      { q: 'Your test result is not significant. What do you tell stakeholders?', a: 'I report the estimate and the confidence interval, and what effects we can rule out. If the interval still contains effects that would matter, the test was inconclusive, not negative, and I state the sample needed to resolve it. If the interval excludes any effect that matters, we can say with confidence the change is not worth it.' },
      { q: 'What is sample ratio mismatch and why does it matter?', a: 'It is when the observed split between arms differs from the designed split by more than chance, checked with a chi-square or binomial test. It usually means a bug in assignment, redirects, logging or bot filtering that affects one arm differently, so the arms are no longer comparable. You stop and find the cause before reading any metric.' },
      { q: 'You tested 15 metrics and two are significant. Is the change working?', a: 'Not necessarily. With 15 independent tests at 0.05 you expect about 0.75 false positives even with no effect, and the chance of at least one is about 54%. I look at the pre-registered primary metric, apply a correction such as Benjamini–Hochberg to the secondary ones, and treat unexpected hits as hypotheses for a follow-up test.' },
    ],
    keyPoints: [
      'A hypothesis test asks how surprising the data would be if there were no effect; the p-value is that probability, computed under H₀.',
      'Randomisation is what lets you attribute a difference to the change rather than to time or selection.',
      'For two proportions, z = (p̂_B − p̂_A) / SE with a pooled SE under H₀; the confidence interval uses each arm\'s own rate.',
      'Always report the effect size and confidence interval; significance alone does not say whether the effect matters.',
      'Sample size grows with the inverse square of the minimum detectable effect; plan it before launch.',
      'Peeking, multiple comparisons, sample ratio mismatch and a wrong unit of analysis are the common ways experiments mislead.',
    ],
    quiz: [
      { q: 'Control converts 500 of 5,000 users, treatment 560 of 5,000. What is the pooled rate used for the z-test standard error?', options: ['0.100', '0.106', '0.112', '0.053'], answer: 1, why: 'Pooled rate = (500 + 560) / 10,000 = 0.106. Under H₀ both arms share one rate, so the best estimate pools them.' },
      { q: 'Which change does NOT reduce the sample size an experiment needs?', options: ['Accepting a larger minimum detectable effect', 'Lowering the required power from 0.9 to 0.8', 'Lowering alpha from 0.05 to 0.01', 'Choosing a metric with lower variance'], answer: 2, why: 'A stricter alpha raises z₁₋α/₂ from 1.96 to 2.58, which increases n. The other three all shrink it.' },
      { q: 'A 95% confidence interval for a lift is [−0.3, +2.1] points. What can you conclude?', options: ['The change significantly improves conversion, because most of the interval is above zero', 'Not significant at 0.05; the data fit both a small loss and a large gain', 'There is a 95% chance that the true lift is exactly 0.9 points, the midpoint', 'The test had 95% power to detect a lift of the size it was designed for'], answer: 1, why: 'The interval contains zero, so p > 0.05. Its width shows the experiment cannot yet separate a small negative effect from a meaningful positive one.' },
      { q: 'An analyst checks results every morning and stops when p < 0.05. What happens to the false-positive rate?', options: ['It stays at 5%, because each look uses the same 0.05 threshold', 'It rises well above 5%: every look is a new chance for noise', 'It falls below 5%, because the later looks use more data', 'It becomes zero once the sample is large enough to be stable'], answer: 1, why: 'Repeated looks without correction inflate the Type I error; with ten looks it is close to 20%.' },
      { q: 'What is the power of a test?', options: ['The chance of rejecting H₀ when H₀ is in fact true', 'The chance of rejecting H₀ when the planned effect exists', 'One minus the p-value from the finished experiment', 'The size of the effect the experiment is designed to find'], answer: 1, why: 'Power = 1 − β, the probability of detecting an effect of a given size. The probability of rejecting a true H₀ is α.' },
      { q: 'A hospital randomises 20 wards to a new hand-hygiene protocol and analyses 8,000 patients as independent. What is wrong?', options: ['Nothing is wrong: 8,000 patients give the analysis plenty of statistical power', 'Patients in a ward are correlated, so the real sample is nearer 20 than 8,000', 'Wards cannot be randomised, because each ward has a different mix of patients', 'The test should be one-sided, because hygiene can only reduce infection rates'], answer: 1, why: 'The unit of randomisation is the ward. Analyses must respect the clustering (cluster-level analysis or mixed models), or p-values will be far too optimistic.' },
      { q: 'With a 50/50 design you get 10,000 and 10,040 users. Is this a sample ratio mismatch?', options: ['Yes: any difference between the arms means the split is broken', 'No: z ≈ 0.28 and p ≈ 0.78, which is consistent with chance', 'Yes, because the p-value of the check is below 0.05', 'It cannot be tested without the conversion numbers'], answer: 1, why: 'Random assignment never gives exactly equal counts. A gap of 40 in 20,040 is a fraction of a standard deviation.' },
    ],
    practice: { type: 'code',
      prompt: `Build the four functions an analyst needs to plan and read a conversion A/B test. Use only the standard library: math and statistics.NormalDist.

1. **two_proportion_ztest(x_a, n_a, x_b, n_b)**: return (z, p) where z = (p̂_B − p̂_A) / SE with the **pooled** standard error, and p is the two-sided p-value.
2. **diff_ci(x_a, n_a, x_b, n_b, level=0.95)**: return (low, high), the confidence interval for p̂_B − p̂_A using the **unpooled** standard error √(p̂_A(1 − p̂_A)/n_A + p̂_B(1 − p̂_B)/n_B) and the normal quantile for the level.
3. **sample_size(p_base, mde, alpha=0.05, power=0.8)**: the per-arm sample size from the lesson's formula, rounded **up** to an integer.
4. **srm_pvalue(n_a, n_b)**: the two-sided p-value for a sample ratio mismatch under a 50/50 design, using z = (n_a − n_b) / √(n_a + n_b).

The tests reproduce the lesson's worked numbers (z = 1.853, p = 0.064, n = 14,749, SRM p = 0.0001).`,
      starter: `import math
from statistics import NormalDist

Z = NormalDist()

def two_proportion_ztest(x_a, n_a, x_b, n_b):
    pass

def diff_ci(x_a, n_a, x_b, n_b, level=0.95):
    pass

def sample_size(p_base, mde, alpha=0.05, power=0.8):
    pass

def srm_pvalue(n_a, n_b):
    pass
`,
      tests: `z, p = two_proportion_ztest(1000, 10000, 1080, 10000)
assert abs(z - 1.8531) < 1e-3, z
assert abs(p - 0.0639) < 1e-3, p
z2, p2 = two_proportion_ztest(1080, 10000, 1000, 10000)
assert abs(z2 + z) < 1e-9 and abs(p2 - p) < 1e-9
lo, hi = diff_ci(1000, 10000, 1080, 10000)
assert abs(lo + 0.00046) < 1e-4 and abs(hi - 0.01646) < 1e-4, (lo, hi)
lo9, hi9 = diff_ci(1000, 10000, 1080, 10000, level=0.99)
assert lo9 < lo and hi9 > hi
assert sample_size(0.10, 0.01) == 14749
assert sample_size(0.10, 0.02) == 3839
assert sample_size(0.10, 0.01, power=0.9) == 19744
assert isinstance(sample_size(0.12, 0.01), int)
assert abs(srm_pvalue(50000, 48800) - 0.000135) < 2e-5
assert srm_pvalue(10000, 10040) > 0.7
zc, pc = two_proportion_ztest(2880, 24000, 3096, 24210)
assert abs(zc - 2.6255) < 1e-3 and abs(pc - 0.00865) < 1e-4
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing', by: 'Ron Kohavi, Diane Tang, Ya Xu', note: 'The standard industry book on experimentation, including sample ratio mismatch, guardrails and common pitfalls.' },
      { title: 'Statistics (4th edition), chapters on tests of significance', by: 'David Freedman, Robert Pisani, Roger Purves', note: 'The clearest plain-English explanation of what p-values and significance tests mean.' },
      { title: 'The ASA Statement on p-Values: Context, Process, and Purpose', by: 'Ronald L. Wasserstein and Nicole A. Lazar (The American Statistician, 2016)', note: 'Six short principles on what p-values can and cannot tell you.' },
    ],
  },
  'ds-2-2': {
    minutes: 60,
    objectives: [
      'Write SELECT queries that filter, aggregate and sort, and explain the order in which SQL evaluates each clause',
      'Choose between INNER and LEFT joins, and predict exactly which rows each one returns, including NULLs',
      'Use CTEs and conditional aggregation to build an analysis step by step',
      'Use window functions (ROW_NUMBER, RANK, LAG, running SUM) for rankings, running totals and period-over-period changes',
      'Spot the classic SQL bugs: join fan-out, COUNT(*) after a LEFT JOIN, NULL comparisons and WHERE versus HAVING',
    ],
    prerequisites: ['ds-1-2'],
    sections: [
      { h: 'Why SQL, and how to think in tables', md: `Almost every analyst, data scientist and machine learning engineer job lists SQL, and in interviews it is often the first technical screen. The reason is simple: company data lives in relational databases and warehouses (PostgreSQL, MySQL, SQL Server, Snowflake, BigQuery, Redshift, Databricks SQL), and SQL is how you ask them questions. Pulling ten million rows into pandas to compute one total is slow and sometimes impossible; asking the warehouse for the total takes a second.

SQL is **declarative**. You describe the result you want, and the database's query planner decides how to compute it: which index to use, which table to scan first, how to parallelise. You do not write loops. This takes adjustment if you come from Python, so hold on to one picture: **every query takes tables in and produces a table out**. A filter removes rows, a join combines tables, an aggregation collapses groups of rows into one row each, and a window function adds a new column computed from neighbouring rows without collapsing anything.

This lesson uses two small tables throughout.

**customers**

| customer_id | name | city |
|---|---|---|
| 1 | Asha | Leeds |
| 2 | Ben | York |
| 3 | Chen | Leeds |
| 4 | Dana | Hull |

**orders**

| order_id | customer_id | order_date | amount |
|---|---|---|---|
| 101 | 1 | 2026-01-05 | 40 |
| 102 | 1 | 2026-02-11 | 25 |
| 103 | 2 | 2026-01-20 | 60 |
| 104 | 5 | 2026-02-02 | 30 |

Two things are deliberately awkward, because real data is: Chen and Dana have never ordered, and order 104 belongs to customer 5, who is missing from the customers table (perhaps deleted, perhaps loaded late). A good analyst notices both before writing the first join.

The **primary key** of a table is the column that identifies a row uniquely: customer_id in customers, order_id in orders. A **foreign key** is a column that points at another table's key: orders.customer_id points at customers.customer_id. Knowing the key of every table you touch, its **grain** ("one row per order"), is the single most useful habit in SQL. Most wrong numbers come from misunderstanding grain.`},

      { h: 'SELECT, WHERE, GROUP BY, HAVING and the order of evaluation', md: `The basic query has six clauses. You write them in this order:

~~~sql
SELECT city, COUNT(*) AS n_customers
FROM customers
WHERE city <> 'Bath'
GROUP BY city
HAVING COUNT(*) > 1
ORDER BY n_customers DESC
LIMIT 10;
~~~

The database **evaluates** them in a different order, and that explains most error messages:

1. **FROM** (and JOIN): build the input rows.
2. **WHERE**: keep rows that satisfy the condition. Works on individual rows.
3. **GROUP BY**: put rows into groups, one per distinct value of the grouping columns.
4. **HAVING**: keep groups that satisfy a condition. Works on aggregates.
5. **SELECT**: compute the output columns, including aggregates and window functions.
6. **ORDER BY**, then **LIMIT**.

So WHERE cannot use an aggregate (the groups do not exist yet) and, in standard SQL, WHERE cannot use a column alias defined in SELECT (SELECT has not run yet). ORDER BY can use the alias, because it runs last.

**By hand.** On the customers table, the query above groups four rows into Leeds (Asha, Chen), York (Ben) and Hull (Dana). HAVING COUNT(*) > 1 keeps only Leeds, so the result is one row: (Leeds, 2).

**Aggregates.** COUNT(*) counts rows. COUNT(column) counts rows where the column is not NULL. SUM, AVG, MIN and MAX ignore NULLs. COUNT(DISTINCT customer_id) counts distinct values, which is how you get "number of customers who ordered" from an orders table. On our four orders, SUM(amount) = 155, AVG(amount) = 38.75, and COUNT(DISTINCT customer_id) = 3.

**NULL means unknown.** Any comparison with NULL, including NULL = NULL, gives unknown, and WHERE keeps only rows where the condition is true. To find missing values write **WHERE amount IS NULL**, never "= NULL". COALESCE(amount, 0) replaces NULL with a value when that is what the business means; often it is not, because a missing measurement is not a zero measurement.

**Conditional aggregation** is the analyst's workhorse: put a CASE expression inside an aggregate to compute several filtered totals in one pass.

~~~sql
SELECT customer_id,
       SUM(amount) AS revenue,
       SUM(CASE WHEN order_date < '2026-02-01' THEN amount ELSE 0 END) AS jan_revenue,
       AVG(CASE WHEN amount >= 50 THEN 1.0 ELSE 0.0 END) AS share_large
FROM orders
GROUP BY customer_id;
~~~

For customer 1 this gives revenue 65, jan_revenue 40 and share_large 0.0. The average of a 0/1 indicator is a proportion, a trick you will use constantly for conversion rates. Write 1.0 rather than 1 so that databases doing integer division do not round the result to zero.`,
        check: { q: 'You want customers whose total spend exceeds 100. Where does the condition SUM(amount) > 100 go?', options: ['In WHERE, because WHERE is where every filter in a query belongs', 'In HAVING, because it filters groups after aggregation', 'In ORDER BY, so the large spenders are listed first in the result', 'In SELECT, as a CASE expression that returns only the big spenders'], answer: 1, why: 'WHERE runs before GROUP BY and sees individual rows, so it cannot use SUM. HAVING runs after the groups are formed and can filter on aggregates.' } },

      { h: 'Joins: which rows survive', md: `A join combines rows from two tables where a condition holds, almost always key equality.

~~~sql
SELECT c.name, o.order_id, o.amount
FROM customers AS c
INNER JOIN orders AS o ON o.customer_id = c.customer_id;
~~~

**INNER JOIN** returns one output row for every pair of rows that match. Asha matches orders 101 and 102, Ben matches 103, and nobody matches order 104. Result: three rows. Chen and Dana disappear because they have no orders; order 104 disappears because it has no customer.

**LEFT JOIN** keeps every row of the left table. Where there is no match, the right table's columns are NULL. customers LEFT JOIN orders returns five rows: the three matches plus (Chen, NULL, NULL) and (Dana, NULL, NULL). Order 104 is still absent because it is in the right table. **RIGHT JOIN** is the mirror image and is rarely used; swap the table order instead. **FULL OUTER JOIN** keeps unmatched rows from both sides, which is how you reconcile two systems that should agree.

Two patterns come up in every analytics team.

**Find rows with no match (anti-join).** "Which customers have never ordered?"

~~~sql
SELECT c.customer_id, c.name
FROM customers c
LEFT JOIN orders o ON o.customer_id = c.customer_id
WHERE o.order_id IS NULL;
~~~

Result: Chen and Dana. NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id) is equivalent and often clearer.

**Count after a LEFT JOIN.** Grouping the five-row LEFT JOIN result by name, COUNT(*) gives Asha 2, Ben 1, Chen 1, Dana 1, because Chen's NULL row is still a row. COUNT(o.order_id) gives Asha 2, Ben 1, Chen 0, Dana 0, which is what "number of orders" means. This bug ships in real dashboards.

**Join fan-out.** If you join orders to a table with several rows per order (for example order_items, one row per product), each order row is repeated once per item. SUM(o.amount) then counts each order's amount several times. Before any join, ask what the grain of each side is and what the grain of the result will be. If they differ, aggregate the many-side first in a subquery or CTE, then join.

**Keys that should match but do not.** Order 104 points at a customer who does not exist. An INNER JOIN silently drops it, and revenue falls by 30. Always compare row counts before and after a join, and run an anti-join in the other direction (orders with no customer) when you meet a new dataset.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><rect x="20" y="40" width="150" height="126" rx="6"/><path d="M20 64H170"/><text x="30" y="57" fill="currentColor" stroke="none" font-weight="600">customers</text><text x="30" y="81" fill="currentColor" stroke="none">1  Asha</text><text x="30" y="105" fill="currentColor" stroke="none">2  Ben</text><text x="30" y="129" fill="currentColor" stroke="none">3  Chen</text><text x="30" y="153" fill="currentColor" stroke="none">4  Dana</text><rect x="235" y="40" width="170" height="126" rx="6"/><path d="M235 64H405"/><text x="245" y="57" fill="currentColor" stroke="none" font-weight="600">orders</text><text x="245" y="81" fill="currentColor" stroke="none">101  cust 1  40</text><text x="245" y="105" fill="currentColor" stroke="none">102  cust 1  25</text><text x="245" y="129" fill="currentColor" stroke="none">103  cust 2  60</text><rect x="236" y="137" width="168" height="22" fill="var(--fig-soft)" stroke="none"/><text x="245" y="153" fill="currentColor" stroke="none">104  cust 5  30</text><rect x="460" y="40" width="170" height="150" rx="6"/><path d="M460 64H630"/><text x="470" y="57" fill="currentColor" stroke="none" font-weight="600">LEFT JOIN result</text><text x="470" y="81" fill="currentColor" stroke="none">Asha  101  40</text><text x="470" y="105" fill="currentColor" stroke="none">Asha  102  25</text><text x="470" y="129" fill="currentColor" stroke="none">Ben   103  60</text><rect x="461" y="137" width="168" height="22" fill="var(--fig-soft)" stroke="none"/><text x="470" y="153" fill="currentColor" stroke="none">Chen  NULL  NULL</text><rect x="461" y="161" width="168" height="22" fill="var(--fig-soft)" stroke="none"/><text x="470" y="177" fill="currentColor" stroke="none">Dana  NULL  NULL</text><path d="M170 76L235 76" stroke="var(--fig-accent)" stroke-width="2"/><path d="M170 76L235 100" stroke="var(--fig-accent)" stroke-width="2"/><path d="M170 100L235 124" stroke="var(--fig-accent)" stroke-width="2"/><path d="M405 100L460 100" stroke="var(--fig-accent)" stroke-width="2"/><path d="M452 96L460 100L452 104" stroke="var(--fig-accent)" stroke-width="2"/><text x="235" y="200" fill="currentColor" stroke="none">order 104 has no customer:</text><text x="235" y="218" fill="currentColor" stroke="none">dropped by this join</text><text x="20" y="200" fill="currentColor" stroke="none">Chen and Dana have no orders:</text><text x="20" y="218" fill="currentColor" stroke="none">kept, order columns NULL</text><text x="20" y="256" fill="currentColor" stroke="none">INNER JOIN keeps only matched pairs (3 rows). LEFT JOIN keeps every left row (5 rows).</text><text x="20" y="280" fill="currentColor" stroke="none">COUNT(*) per customer counts the NULL rows as 1; COUNT(o.order_id) counts them as 0.</text></svg>', caption: 'customers LEFT JOIN orders on customer_id. Lines show matching keys. Unmatched customers are kept with NULLs (shaded); the orphan order 104 in the right table is dropped.' },
        check: { q: 'customers has 4 rows and orders has 4 rows as above. How many rows does orders LEFT JOIN customers return?', options: ['3', '4', '5', '8'], answer: 1, why: 'Now orders is the left table, so all four orders are kept: three with a matching customer and order 104 with NULL customer columns. Chen and Dana do not appear because they are in the right table and match nothing.' } },

      { h: 'CTEs: building an analysis in readable steps', md: `Real questions need several steps: compute per-customer totals, then bucket customers, then count buckets. Nesting subqueries three deep is unreadable. A **common table expression** (CTE), introduced with WITH, names each step so the query reads top to bottom.

~~~sql
WITH customer_totals AS (           -- step 1: grain = one row per customer
  SELECT c.customer_id,
         COUNT(o.order_id)          AS n_orders,
         COALESCE(SUM(o.amount), 0) AS revenue
  FROM customers c
  LEFT JOIN orders o ON o.customer_id = c.customer_id
  GROUP BY c.customer_id
),
segments AS (                       -- step 2: label each customer
  SELECT customer_id, revenue,
         CASE WHEN n_orders = 0 THEN 'never ordered'
              WHEN revenue >= 60 THEN 'high value'
              ELSE 'low value' END AS segment
  FROM customer_totals
)
SELECT segment, COUNT(*) AS customers, SUM(revenue) AS revenue
FROM segments
GROUP BY segment
ORDER BY revenue DESC;
~~~

**By hand.** customer_totals gives (1, 2, 65), (2, 1, 60), (3, 0, 0), (4, 0, 0). Here COALESCE to 0 is correct: a customer with no orders really did spend nothing. segments labels Asha and Ben "high value" and Chen and Dana "never ordered". The final result is (high value, 2, 125) and (never ordered, 2, 0).

Notice the comment on step 1 stating the grain. Senior analysts write that comment on every CTE. When a number looks wrong, you can run each CTE on its own and check its row count against the grain you claimed.

CTEs are also how you translate a pandas workflow: each DataFrame you would have created becomes a named step. Most warehouses optimise CTEs as well as the equivalent subqueries, so readability costs nothing.`,
        check: { q: 'In customer_totals the team replaces COUNT(o.order_id) with COUNT(*). What changes?', options: ['Nothing changes, because both count the rows of each group the same way', 'Chen and Dana get 1 order instead of 0 and lose the "never ordered" label', 'The query fails, because COUNT(*) is not allowed together with a LEFT JOIN', 'Asha gets 3 orders instead of 2, because COUNT(*) also counts NULL rows'], answer: 1, why: 'After the LEFT JOIN, each customer with no orders still has one row (with NULL order columns). COUNT(*) counts it; COUNT(o.order_id) ignores the NULL.' } },

      { h: 'Window functions', md: `GROUP BY collapses each group into one row. Often you want to keep every row and add a value computed from related rows: each order's rank within its customer, a running total, the previous month's revenue. That is what **window functions** do. The general form is

function(...) OVER (PARTITION BY p ORDER BY o).

Symbol by symbol: **PARTITION BY** splits rows into independent groups (like GROUP BY, but without collapsing); **ORDER BY** inside OVER orders rows within each partition; the function then runs over that ordered window. Omit PARTITION BY and the whole result is one partition.

The essential functions:

- **ROW_NUMBER()**: 1, 2, 3, … within each partition, ties broken arbitrarily unless you add a tie-breaker column.
- **RANK()** and **DENSE_RANK()**: ties share a rank; RANK leaves gaps (1, 1, 3), DENSE_RANK does not (1, 1, 2).
- **LAG(x)** and **LEAD(x)**: the value of x in the previous or next row of the partition. NULL when there is none.
- **SUM(x) OVER (ORDER BY …)**: a running total. AVG(x) OVER (ORDER BY d ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) is a 7-row moving average.

**By hand on the orders table.**

~~~sql
SELECT order_id, customer_id, order_date, amount,
       SUM(amount) OVER (ORDER BY order_date)                         AS running_revenue,
       ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC) AS rank_in_customer
FROM orders
ORDER BY order_date;
~~~

| order_id | customer | date | amount | running_revenue | rank_in_customer |
|---|---|---|---|---|---|
| 101 | 1 | 01-05 | 40 | 40 | 1 |
| 103 | 2 | 01-20 | 60 | 100 | 1 |
| 104 | 5 | 02-02 | 30 | 130 | 1 |
| 102 | 1 | 02-11 | 25 | 155 | 2 |

Order 102 is ranked 2 within customer 1 because Asha's other order, 40, is larger.

**Top-N per group** is the most-asked SQL interview question, and it is two steps: rank inside a CTE, then filter, because WHERE runs before window functions are computed.

~~~sql
WITH ranked AS (
  SELECT o.*, ROW_NUMBER() OVER (PARTITION BY customer_id
                                 ORDER BY amount DESC, order_id) AS rn
  FROM orders o
)
SELECT * FROM ranked WHERE rn = 1;     -- each customer's largest order
~~~

**Period over period.** Aggregate to months first, then LAG:

~~~sql
WITH monthly AS (
  SELECT substr(order_date, 1, 7) AS month, SUM(amount) AS revenue
  FROM orders GROUP BY month
)
SELECT month, revenue,
       LAG(revenue) OVER (ORDER BY month) AS prev_revenue,
       1.0 * revenue / LAG(revenue) OVER (ORDER BY month) - 1 AS growth
FROM monthly;
~~~

January has revenue 100 and no previous month (NULL). February has 55, previous 100, growth −0.45. Date functions differ between databases: substr works on ISO date strings in SQLite, while PostgreSQL and most warehouses use date_trunc('month', order_date).`,
        check: { q: 'Why can you not write WHERE ROW_NUMBER() OVER (...) = 1 directly?', options: ['ROW_NUMBER does not exist in standard SQL, only in a few databases such as SQLite', 'Window functions run after WHERE, so rank in a CTE and filter outside it', 'WHERE only accepts plain column comparisons, never a function call of any kind', 'It does work in every database; the problem is only that it runs very slowly'], answer: 1, why: 'The logical order is FROM, WHERE, GROUP BY, HAVING, then SELECT (where window functions are evaluated). Some warehouses add a QUALIFY clause for exactly this purpose, but the portable pattern is the CTE.' } },

      { h: 'SQL from Python', md: `In a notebook you send SQL to the database and get a DataFrame back. Python ships with **sqlite3**, an embedded database that needs no server, which makes it perfect for practice and for small tools. The same code shape works with PostgreSQL (psycopg or SQLAlchemy) or a warehouse connector.

~~~python
import sqlite3
import pandas as pd

db = sqlite3.connect(':memory:')                 # a fresh database in memory
pd.DataFrame({'customer_id': [1, 2, 3, 4],
              'name': ['Asha', 'Ben', 'Chen', 'Dana'],
              'city': ['Leeds', 'York', 'Leeds', 'Hull']}).to_sql('customers', db, index=False)
pd.DataFrame({'order_id': [101, 102, 103, 104],
              'customer_id': [1, 1, 2, 5],
              'order_date': ['2026-01-05', '2026-02-11', '2026-01-20', '2026-02-02'],
              'amount': [40, 25, 60, 30]}).to_sql('orders', db, index=False)

q = """
SELECT c.name, COUNT(o.order_id) AS n_orders
FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id
GROUP BY c.name ORDER BY c.name
"""
print(pd.read_sql_query(q, db))     # Asha 2, Ben 1, Chen 0, Dana 0

# Never paste user input into SQL text; pass parameters instead.
city = 'Leeds'
print(db.execute('SELECT name FROM customers WHERE city = ?', (city,)).fetchall())
~~~

The last two lines matter. Building SQL by string formatting with values that came from a user opens the door to **SQL injection**, where crafted input changes the query. Parameter placeholders (? in sqlite3, %s in psycopg) let the driver handle quoting safely.

**Where the work should happen.** Do filtering, joining and aggregation in SQL, close to the data, and bring back only the summary you need. Use pandas for what SQL does badly: reshaping for plots, statistical tests, model fitting. A query that returns 12 monthly rows is better than pulling 10 million orders and grouping them in Python.`},

      { h: 'Pitfalls and how analysts use SQL at work', md: `**The pitfalls, collected.**

- **Fan-out.** Joining to a many-side table multiplies rows and inflates sums. State the grain of every input and output; aggregate before joining.
- **COUNT(*) after LEFT JOIN** counts unmatched rows as 1. Count a column from the right table.
- **NULL comparisons.** Use IS NULL and IS NOT NULL. Remember that WHERE status <> 'cancelled' also drops rows where status is NULL.
- **Integer division.** In several databases 3 / 4 is 0. Multiply by 1.0 or cast before dividing.
- **Ties in ROW_NUMBER.** Without a unique tie-breaker the "top" row can change between runs. Add the primary key as a final ORDER BY column.
- **Filtering a LEFT JOIN in WHERE.** LEFT JOIN orders o ... WHERE o.amount > 50 throws away the NULL rows and silently turns the LEFT JOIN into an INNER JOIN. Put conditions on the right table in the ON clause if you want to keep unmatched left rows.
- **Time zones and date boundaries.** Daily totals depend on which time zone defines midnight. Agree on it once and document it.

**At work.** Product analysts compute funnels (sessions → sign-ups → purchases) with conditional aggregation and retention cohorts with window functions. Finance teams reconcile systems with full outer joins and anti-joins. In healthcare analytics, SQL over electronic health record extracts computes readmission rates, length of stay and time between events with LAG and LEAD per patient. Analytics engineers turn these queries into tested, documented models with tools such as dbt, which the level-5 analytics engineering lesson covers. Data scientists use SQL to build training tables, where getting the grain and the time cut-off right is the difference between an honest model and a leaky one.

**How SQL interviews work.** You get two or three tables and questions that escalate: an aggregate, a join with an edge case (customers with no orders), a top-N per group, a period-over-period change, and sometimes a running total or a retention calculation. Interviewers watch whether you ask about grain, NULLs and ties before typing. Saying "I am assuming one row per order; let me check that order_id is unique" is a strong signal.`,
        check: { q: 'A query reads FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id WHERE o.amount > 50. What happens to customers with no orders?', options: ['They appear in the result with a NULL amount, as a LEFT JOIN promises', 'They vanish: NULL > 50 is not true, so it acts like an INNER JOIN', 'The query fails with an error about NULL values in the WHERE clause', 'They appear with an amount of 0, which the WHERE clause then removes'], answer: 1, why: 'WHERE runs after the join and keeps only rows where the condition is true. For unmatched rows o.amount is NULL, and NULL > 50 is unknown. Move the condition into the ON clause to keep them.' } },
    ],
    caseStudy: { title: 'Thirty-day readmissions from a hospital data extract', domain: 'medicine', md: `*The figures in this case are illustrative, not from a real hospital.*

A hospital's quality team asks for the 30-day readmission rate for the last year, by specialty: of all patients discharged alive, what share were admitted again within 30 days? The analyst gets three tables: admissions (one row per hospital stay: admission_id, patient_id, admit_date, discharge_date, specialty, discharge_status), patients (one row per patient) and diagnoses (one row per diagnosis code per admission).

**First version.** The analyst joins admissions to diagnoses to filter out maternity stays by diagnosis code, then counts. The rate comes out at 14.9%, much higher than last year's published 11.5%. Before reporting, the analyst checks the grain: admissions has 18,250 rows for the year, but the joined table has 61,400, because each stay has on average 3.4 diagnosis codes. Each stay, and each readmission, was being counted several times, and stays with many diagnoses (sicker patients, who are readmitted more often) were overweighted.

**Corrected version.** Exclusions move into a WHERE NOT EXISTS against diagnoses, which keeps one row per admission. The readmission flag uses a window function over each patient's stays in date order:

~~~sql
WITH stays AS (
  SELECT admission_id, patient_id, specialty, discharge_date, discharge_status,
         LEAD(admit_date) OVER (PARTITION BY patient_id ORDER BY admit_date) AS next_admit
  FROM admissions a
  WHERE NOT EXISTS (SELECT 1 FROM diagnoses d
                    WHERE d.admission_id = a.admission_id AND d.code LIKE 'O%')
)
SELECT specialty,
       COUNT(*) AS discharges,
       AVG(CASE WHEN julianday(next_admit) - julianday(discharge_date) <= 30
                THEN 1.0 ELSE 0.0 END) AS readmit_30d
FROM stays
WHERE discharge_status = 'alive'
GROUP BY specialty;
~~~

Rows with no later admission have next_admit NULL, the CASE condition is not true, and they correctly count as not readmitted. The analyst also excludes transfers to another hospital, which appear as a discharge followed by an admission on the same day but are not readmissions in the clinical sense.

**Result.** 16,920 eligible discharges, 1,996 readmitted within 30 days: 11.8%, in line with previous years. Cardiology and respiratory medicine are highest. The report states the definition, the exclusions and the grain of every step, so that next year's analyst can reproduce it. The 14.9% figure, had it been sent, would have triggered an investigation into a problem that did not exist.` },
    mistakes: [
      'Joining a one-row-per-order table to a many-rows-per-order table and summing amounts. Check row counts before and after every join, and aggregate the many side first.',
      'Using COUNT(*) after a LEFT JOIN to count matches. Count a non-null column from the right table instead.',
      'Writing WHERE column = NULL. It never matches; use IS NULL.',
      'Putting a filter on the right-hand table of a LEFT JOIN in WHERE, which silently turns it into an INNER JOIN. Move the condition into ON.',
      'Using ROW_NUMBER without a unique tie-breaker, so the chosen row changes from run to run.',
      'Pulling millions of raw rows into pandas to compute a simple aggregate that the database could return in one row.',
    ],
    interview: [
      { q: 'What is the difference between WHERE and HAVING?', a: 'WHERE filters individual rows before grouping, so it cannot reference aggregates. HAVING filters groups after GROUP BY, so it can, for example HAVING SUM(amount) > 100. A good habit is to filter as much as possible in WHERE, because it reduces the rows the database has to group.' },
      { q: 'Find each customer\'s most recent order.', a: 'Rank orders within each customer and keep rank 1: WITH r AS (SELECT o.*, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC, order_id DESC) AS rn FROM orders o) SELECT * FROM r WHERE rn = 1. I add order_id as a tie-breaker so two orders on the same date give a stable answer. If ties should all be returned, use RANK instead.' },
      { q: 'What is the difference between RANK, DENSE_RANK and ROW_NUMBER?', a: 'All three number rows within a window ordering. ROW_NUMBER gives unique consecutive numbers and breaks ties arbitrarily. RANK gives tied rows the same number and skips the next ones (1, 1, 3). DENSE_RANK gives tied rows the same number without gaps (1, 1, 2). Use DENSE_RANK for "second highest salary" questions where ties should count once.' },
      { q: 'Your revenue total doubled after you added a join. What happened?', a: 'Almost certainly fan-out: the joined table has more than one row per key, so each order row was duplicated. I would check whether the join key is unique on the joined side with a GROUP BY key HAVING COUNT(*) > 1, then either aggregate that table to one row per key before joining or use EXISTS if I only needed it as a filter.' },
      { q: 'How would you compute month-over-month revenue growth?', a: 'Aggregate to one row per month in a CTE, then use LAG(revenue) OVER (ORDER BY month) to get the previous month, and compute revenue / previous − 1, casting to a decimal to avoid integer division. The first month has no previous value and returns NULL. If some months could have no orders, I would join to a calendar table first so gaps show as zero rather than being skipped.' },
    ],
    keyPoints: [
      'SQL is declarative: each query turns tables into a table, and the planner decides how.',
      'Clauses are evaluated FROM, WHERE, GROUP BY, HAVING, SELECT (including window functions), ORDER BY, LIMIT.',
      'Know the grain of every table; most wrong numbers come from join fan-out or misunderstood grain.',
      'INNER JOIN keeps matches only; LEFT JOIN keeps every left row and fills NULLs; anti-joins find missing matches.',
      'NULL means unknown: use IS NULL, and remember COUNT(column) and aggregates skip NULLs.',
      'Window functions add a column computed over related rows without collapsing them: ROW_NUMBER for top-N, LAG for change, SUM OVER for running totals.',
      'Use CTEs with a grain comment per step, and parameters, never string formatting, for user-supplied values.',
    ],
    quiz: [
      { q: 'With the lesson\'s tables, what does SELECT COUNT(DISTINCT customer_id) FROM orders return?', options: ['2', '3', '4', '5'], answer: 1, why: 'The orders table has customer_ids 1, 1, 2 and 5, so three distinct values. Note that customer 5 counts even though it is missing from customers.' },
      { q: 'An orders table has 1,000 rows and order_items has 3,200 rows (one per product per order). You INNER JOIN them on order_id and sum orders.amount. What is the likely problem?', options: ['There is no problem, because the inner join keeps exactly 1,000 orders', 'Each amount is counted once per item, which inflates the revenue total', 'The join drops every order that has more than one item in order_items', 'SUM ignores the joined rows and adds up only the original order rows'], answer: 1, why: 'The join produces one row per item, repeating the order-level amount on each. Aggregate items per order first, or sum item-level prices instead.' },
      { q: 'What does LAG(revenue) return on the first row of its partition?', options: ['0, unless some other default is given as the third argument', 'The same row\'s revenue, copied from the current row itself', 'NULL, unless a default is given as the third argument', 'An error, because there is no earlier row in the partition'], answer: 2, why: 'There is no previous row, so LAG returns NULL. LAG(revenue, 1, 0) supplies a default of 0 when that is meaningful.' },
      { q: 'Salaries are 90, 90, 80, 70. What does DENSE_RANK() OVER (ORDER BY salary DESC) give the 80?', options: ['2', '3', '4', '1'], answer: 0, why: 'DENSE_RANK gives both 90s rank 1 and the next distinct value rank 2. RANK would give 3.' },
      { q: 'Which query safely looks up a user-typed city in Python sqlite3?', options: ['db.execute(f"SELECT * FROM customers WHERE city = \'{city}\'")', 'db.execute("SELECT * FROM customers WHERE city = ?", (city,))', 'db.execute("SELECT * FROM customers WHERE city = " + repr(city))', 'All three are equally safe, because sqlite3 escapes the text'], answer: 1, why: 'Parameter placeholders let the driver pass the value separately from the SQL text, which prevents SQL injection. String formatting lets crafted input change the query.' },
      { q: 'AVG(CASE WHEN converted = 1 THEN 1.0 ELSE 0.0 END) over a table of sessions computes what?', options: ['The total number of conversions across all sessions', 'The conversion rate: the share of converted sessions', 'The average session length of converted sessions only', 'Nothing useful, because AVG cannot be used on a CASE'], answer: 1, why: 'The mean of a 0/1 indicator is the proportion of ones. It is the standard way to compute rates in SQL.' },
      { q: 'A running total SUM(amount) OVER (ORDER BY order_date) is computed. Two orders share a date. What does the default window frame do?', options: ['It raises an error, because the order of the two tied rows is not defined', 'The RANGE frame takes in all rows of that date, so both show the same total', 'It ignores the second order on that date, so the total is missing its amount', 'It sorts the tied rows by order_id automatically and adds them one at a time'], answer: 1, why: 'With ORDER BY and no explicit frame, the default is RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, which treats peers with equal ordering values together. Use ROWS BETWEEN ... or add a tie-breaker for a strictly row-by-row total.' },
    ],
    practice: { type: 'code',
      setup: `import sqlite3, random
rng = random.Random(42)
db = sqlite3.connect(':memory:')
db.execute('CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT)')
db.execute('CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, amount REAL)')
cities = ['Leeds', 'York', 'Hull', 'Bath']
db.executemany('INSERT INTO customers VALUES (?, ?, ?)', [(i, f'cust{i:02d}', rng.choice(cities)) for i in range(1, 41)])
rows = []
for oid in range(1, 301):
    cid = rng.randint(1, 36)
    rows.append((oid, cid, f'2026-{rng.randint(1, 6):02d}-{rng.randint(1, 28):02d}', round(rng.uniform(5, 200), 2)))
db.executemany('INSERT INTO orders VALUES (?, ?, ?, ?)', rows)
def run(sql):
    return db.execute(sql).fetchall()
`,
      prompt: `An in-memory SQLite database **db** already holds two tables: **customers**(customer_id, name, city), 40 rows, and **orders**(order_id, customer_id, order_date as 'YYYY-MM-DD', amount), 300 rows for January to June 2026. The helper **run(sql)** returns a query's rows as a list of tuples, so you can experiment with print(run('SELECT ...')).

Write four SQL strings:

1. **Q_TOP_CUSTOMERS**: customers with **at least 10 orders**. Columns: customer_id, name, n_orders, revenue (sum of amount, rounded to 2 decimals). Sort by revenue, highest first.
2. **Q_NO_ORDERS**: the customer_id of every customer who has never ordered, ascending. Use a LEFT JOIN or NOT EXISTS.
3. **Q_LARGEST_ORDER**: one row per customer who has orders: customer_id, order_id, amount of their largest order. Break ties by the smaller order_id. Sort by customer_id. Use ROW_NUMBER in a CTE.
4. **Q_MONTHLY**: one row per month: month as 'YYYY-MM' (substr(order_date, 1, 7)), revenue (rounded to 2 decimals), prev_revenue (the previous month's revenue via LAG; NULL for the first month). Sort by month.

The tests recompute every answer with pandas and compare.`,
      starter: `Q_TOP_CUSTOMERS = """
-- your query here
"""

Q_NO_ORDERS = """
"""

Q_LARGEST_ORDER = """
"""

Q_MONTHLY = """
"""
`,
      tests: `import pandas as pd
cu = pd.read_sql_query('SELECT * FROM customers', db)
od = pd.read_sql_query('SELECT * FROM orders', db)
for name in ['Q_TOP_CUSTOMERS', 'Q_NO_ORDERS', 'Q_LARGEST_ORDER', 'Q_MONTHLY']:
    assert isinstance(globals().get(name), str) and 'select' in globals()[name].lower(), f'{name} must be a SQL SELECT string'
g = od.groupby('customer_id').agg(n_orders=('order_id', 'size'), revenue=('amount', 'sum')).reset_index()
g = g[g.n_orders >= 10].merge(cu[['customer_id', 'name']], on='customer_id')
g['revenue'] = g.revenue.round(2)
g = g.sort_values('revenue', ascending=False)
got = run(Q_TOP_CUSTOMERS)
assert len(got) == len(g) and len(got) > 0, f'expected {len(g)} rows, got {len(got)}'
assert [r[0] for r in got] == g.customer_id.tolist(), 'wrong customers or wrong order (sort by revenue, highest first)'
assert all(r[1] == n and r[2] == k and abs(r[3] - v) < 0.01 for r, n, k, v in zip(got, g.name, g.n_orders, g.revenue)), 'columns must be customer_id, name, n_orders, revenue'
none = sorted(set(cu.customer_id) - set(od.customer_id))
assert [r[0] for r in run(Q_NO_ORDERS)] == none, f'customers with no orders should be {none}'
big = od.sort_values(['customer_id', 'amount', 'order_id'], ascending=[True, False, True]).groupby('customer_id').head(1)
got = run(Q_LARGEST_ORDER)
assert [(r[0], r[1]) for r in got] == list(zip(big.customer_id, big.order_id)), 'one row per customer: their largest order'
od['month'] = od.order_date.str[:7]
mo = od.groupby('month').amount.sum().round(2)
got = run(Q_MONTHLY)
assert [r[0] for r in got] == mo.index.tolist(), 'one row per month, in order'
assert got[0][2] is None, 'the first month has no previous month (NULL)'
assert all(abs(got[i][1] - mo.iloc[i]) < 0.01 for i in range(len(mo)))
assert all(abs(got[i][2] - mo.iloc[i - 1]) < 0.01 for i in range(1, len(mo))), 'prev_revenue must be the previous month (use LAG)'
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Learning SQL (3rd edition)', by: 'Alan Beaulieu', note: 'A clear beginner-to-intermediate book covering joins, grouping, subqueries and analytic (window) functions.' },
      { title: 'SQL for Data Analysis', by: 'Cathy Tanimura', note: 'Analyst-focused: time series, cohorts, funnels and experiment analysis written in SQL.' },
      { title: 'PostgreSQL documentation: Window Functions tutorial and SELECT reference', by: 'The PostgreSQL Global Development Group', note: 'The precise reference for window frames, NULL handling and evaluation order.' },
    ],
  },
  'ds-2-3': {
    minutes: 65,
    objectives: [
      'Explain what a principal component is geometrically: the direction along which the data vary most',
      'Compute PCA by hand for a 2-D dataset: covariance matrix, eigenvalues, eigenvectors, scores and explained variance',
      'Derive PCA as a variance-maximisation problem and connect it to the singular value decomposition',
      'Decide when to standardise, choose the number of components, and use PCA for visualisation and noise reduction',
      'Implement PCA in numpy and verify it against scikit-learn up to the sign of each component',
    ],
    prerequisites: ['ds-1-4', 'ml-2-4'],
    sections: [
      { h: 'The idea: fewer numbers, most of the information', md: `A clinic records ten blood test values for every patient: five liver markers, three kidney markers, haemoglobin and haematocrit. Ten numbers per patient is a lot to look at, and many of them move together. A patient with liver inflammation tends to have high ALT, high AST and high GGT at the same time. Haemoglobin and haematocrit are almost the same measurement. The ten columns carry far fewer than ten independent pieces of information.

**Principal component analysis** (PCA) finds new axes for the data that capture this. The first new axis, the **first principal component** (PC1), is the direction through the data cloud along which the points are most spread out. The second, PC2, is the direction of greatest remaining spread that is perpendicular to PC1. And so on, until there are as many components as original columns. Each component is a weighted combination of the original variables, and each patient gets a **score** on each component: their coordinate along that axis.

The point is that the spread, the **variance**, is usually concentrated in the first few components. If three components hold 73% of the variance of ten lab values, you can describe each patient with three numbers instead of ten and lose relatively little. You can plot patients in two dimensions, feed three uncorrelated features into a model instead of ten correlated ones, or discard the low-variance components as mostly noise.

Three facts to hold on to before the maths:

- PCA is **unsupervised**. It looks only at the features, never at a target. The direction of greatest variance need not be the direction most useful for predicting anything.
- The components are **orthogonal** (perpendicular), and the scores on different components are **uncorrelated**.
- PCA is a **rotation** of the centred data, followed optionally by dropping axes. Keep all components and you have lost nothing; the data are just expressed in a new coordinate system.

The previous level's clustering lesson used PCA briefly as a plotting tool. This lesson builds it from the ground up, so you can say exactly what it computes and when it misleads.`},

      { h: 'A 2-D example worked completely by hand', md: `Five patients, two measurements each (any two correlated quantities will do; think of two liver enzymes in standardised units):

| patient | x₁ | x₂ |
|---|---|---|
| A | 2 | 2 |
| B | 4 | 4 |
| C | 5 | 4 |
| D | 6 | 6 |
| E | 8 | 4 |

**Step 1: centre.** The means are x̄₁ = 25 / 5 = 5 and x̄₂ = 20 / 5 = 4. Subtract them: A = (−3, −2), B = (−1, 0), C = (0, 0), D = (1, 2), E = (3, 0). PCA always works on centred data, because variance is spread around the mean.

**Step 2: the covariance matrix.** With n = 5 points and the usual n − 1 = 4 divisor:

- var(x₁) = (9 + 1 + 0 + 1 + 9) / 4 = 20 / 4 = 5
- var(x₂) = (4 + 0 + 0 + 4 + 0) / 4 = 8 / 4 = 2
- cov(x₁, x₂) = (6 + 0 + 0 + 2 + 0) / 4 = 8 / 4 = 2

so C = [[5, 2], [2, 2]]. The diagonal holds the variances, the off-diagonal the covariance. The total variance is the trace, 5 + 2 = 7.

**Step 3: eigenvalues.** Solve det(C − λI) = 0: (5 − λ)(2 − λ) − 2 × 2 = λ² − 7λ + 6 = 0, which factors as (λ − 6)(λ − 1) = 0. The eigenvalues are **λ₁ = 6** and **λ₂ = 1**. They sum to 7, the total variance, as they always must.

**Step 4: eigenvectors.** For λ₁ = 6, solve (C − 6I)v = 0: the first row gives −v₁ + 2v₂ = 0, so v ∝ (2, 1). Normalised to length 1: **v₁ = (2, 1) / √5 = (0.894, 0.447)**. For λ₂ = 1 the same method gives **v₂ = (−1, 2) / √5 = (−0.447, 0.894)**. Check they are perpendicular: 0.894 × (−0.447) + 0.447 × 0.894 = 0.

**Step 5: explained variance.** PC1 explains 6 / 7 = **85.7%** of the variance; PC2 explains 1 / 7 = 14.3%.

**Step 6: scores.** A point's score on a component is the dot product of its centred coordinates with the unit eigenvector. For A: (−3)(0.894) + (−2)(0.447) = −8 / √5 = −3.578. All five PC1 scores are −3.578, −0.894, 0, 1.789 and 2.683. Their variance is (12.8 + 0.8 + 0 + 3.2 + 7.2) / 4 = 24 / 4 = 6, which is λ₁. The eigenvalue *is* the variance of the scores.

**Step 7: reconstruction from one component.** Keep only PC1 and map back: x̂ = mean + score × v₁. For D, 1.789 × (0.894, 0.447) = (1.6, 0.8), plus the mean gives (6.6, 4.8) instead of the true (6, 6). The squared errors over the five points are 0.2, 0.2, 0, 1.8 and 1.8, which sum to 4; divided by n − 1 that is 1, exactly the discarded eigenvalue λ₂. Dropping components costs you precisely their variance.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M120 150H560M320 270V30" opacity="0.35"/><path d="M159 230.5L481 69.5" stroke="var(--fig-accent)" stroke-width="3"/><path d="M284.2 78.5L355.8 221.5" stroke="var(--fig-accent-2)" stroke-width="3"/><path d="M200 230L192 214" stroke-dasharray="3 3"/><path d="M280 150L288 166" stroke-dasharray="3 3"/><path d="M360 70L384 118" stroke-dasharray="3 3"/><path d="M440 150L416 102" stroke-dasharray="3 3"/><circle cx="200" cy="230" r="6" fill="currentColor" stroke="none"/><circle cx="280" cy="150" r="6" fill="currentColor" stroke="none"/><circle cx="320" cy="150" r="6" fill="currentColor" stroke="none"/><circle cx="360" cy="70" r="6" fill="currentColor" stroke="none"/><circle cx="440" cy="150" r="6" fill="currentColor" stroke="none"/><text x="440" y="42" fill="currentColor" stroke="none">PC1, direction (0.894, 0.447)</text><text x="440" y="60" fill="currentColor" stroke="none">variance 6 (85.7%)</text><text x="362" y="236" fill="currentColor" stroke="none">PC2, direction (−0.447, 0.894)</text><text x="362" y="254" fill="currentColor" stroke="none">variance 1 (14.3%)</text><text x="564" y="154" fill="currentColor" stroke="none">x₁ − 5</text><text x="326" y="26" fill="currentColor" stroke="none">x₂ − 4</text><text x="20" y="30" fill="currentColor" stroke="none">five centred points</text><text x="20" y="48" fill="currentColor" stroke="none">dashed: projection onto PC1</text><text x="160" y="246" fill="currentColor" stroke="none">A</text><text x="442" y="170" fill="currentColor" stroke="none">E</text><text x="344" y="66" fill="currentColor" stroke="none">D</text></svg>', caption: 'The five centred points with their principal axes. PC1 runs along the long direction of the cloud; PC2 is perpendicular to it. The dashed segments are the reconstruction errors when only PC1 is kept; their squared lengths sum to 4, which divided by n − 1 is the discarded eigenvalue 1.' },
        check: { q: 'A 3-variable dataset has covariance eigenvalues 4.0, 1.5 and 0.5. What share of the variance do the first two components explain?', options: ['50%', '66.7%', '91.7%', '5.5%'], answer: 2, why: 'The total variance is 4.0 + 1.5 + 0.5 = 6.0. The first two explain (4.0 + 1.5) / 6.0 = 0.917, or 91.7%.' } },

      { h: 'Why eigenvectors? The derivation', md: `Here is why the recipe works. Let X be the n × d matrix of centred data (one row per observation, one column per variable), and C = XᵀX / (n − 1) its covariance matrix. Pick any direction, a unit vector w (so wᵀw = 1). Projecting every observation onto w gives the scores z = Xw, a vector of n numbers. Their variance is

var(z) = zᵀz / (n − 1) = wᵀ XᵀX w / (n − 1) = wᵀ C w.

Symbol by symbol: wᵀCw is a single number, the variance of the data measured along direction w. PC1 is the w that makes this as large as possible. Without the constraint wᵀw = 1 you could make the variance infinite by stretching w, so the constraint is essential.

Maximise wᵀCw subject to wᵀw = 1 with a Lagrange multiplier λ: set the gradient of wᵀCw − λ(wᵀw − 1) to zero. The gradient is 2Cw − 2λw, so

**C w = λ w.**

That is the eigenvector equation. Every stationary point of the variance is an eigenvector of C, and at an eigenvector the variance is wᵀCw = λ wᵀw = λ. To make the variance as large as possible, choose the eigenvector with the **largest eigenvalue**. PC2 maximises the same quantity with the extra constraint that w is orthogonal to PC1; the answer is the eigenvector with the second-largest eigenvalue, and so on.

Because C is symmetric, linear algebra guarantees three things that make PCA well behaved: its eigenvalues are real and, for a covariance matrix, never negative; its eigenvectors can be chosen orthonormal; and C = V Λ Vᵀ, where the columns of V are the eigenvectors and Λ is the diagonal matrix of eigenvalues. In the rotated coordinates Z = XV, the covariance is Λ: diagonal, so the scores on different components are uncorrelated.

There is a second, equivalent view. PC1 is also the line that minimises the sum of squared perpendicular distances from the points to the line, and the first k components span the k-dimensional plane with the smallest reconstruction error. The worked example showed this: the error left after keeping k components equals the sum of the discarded eigenvalues. Maximising the variance you keep and minimising the variance you throw away are the same problem, because the total is fixed.

**The sign is arbitrary.** If v is an eigenvector, so is −v. Two correct implementations can return PC1 as (0.894, 0.447) or (−0.894, −0.447), with all scores flipped. Nothing about the analysis changes, but when you compare your code with a library, compare up to sign.`,
        check: { q: 'For a unit vector w, what does wᵀCw measure?', options: ['The correlation between the two variables', 'The variance of the data projected onto w', 'The squared length of w in the data space', 'The number of components that PCA keeps'], answer: 1, why: 'Projecting the centred data onto w gives scores Xw, whose variance is wᵀ(XᵀX/(n − 1))w = wᵀCw. PCA chooses w to maximise it.' } },

      { h: 'PCA through the SVD, and in scikit-learn', md: `Libraries rarely form the covariance matrix. They use the **singular value decomposition** (SVD) of the centred data matrix directly, which is more accurate numerically:

X = U S Vᵀ.

Symbol by symbol: U is n × r with orthonormal columns, S is a diagonal matrix of non-negative **singular values** s₁ ≥ s₂ ≥ … , and V is d × r with orthonormal columns, where r is the rank. Substitute into the covariance: XᵀX / (n − 1) = V S² Vᵀ / (n − 1). Compare with C = V Λ Vᵀ: the right singular vectors V are the principal directions, and the eigenvalues are **λᵢ = sᵢ² / (n − 1)**. The scores are XV = US.

For the worked example the singular values of the centred data are 4.899 and 2.000. Squared and divided by 4 they give 24 / 4 = 6 and 4 / 4 = 1, the eigenvalues found by hand.

~~~python
import numpy as np
from sklearn.decomposition import PCA

X = np.array([[2, 2], [4, 4], [5, 4], [6, 6], [8, 4]], dtype=float)

# 1. Eigen-decomposition of the covariance matrix
Xc = X - X.mean(axis=0)
C = np.cov(Xc, rowvar=False)                 # [[5, 2], [2, 2]]
vals, vecs = np.linalg.eigh(C)               # eigh: for symmetric matrices, ascending order
order = np.argsort(vals)[::-1]
vals, vecs = vals[order], vecs[:, order]     # [6, 1]

# 2. SVD of the centred data
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
print(s ** 2 / (len(X) - 1))                 # [6. 1.]

# 3. scikit-learn
pca = PCA(n_components=2).fit(X)
print(pca.explained_variance_)               # [6. 1.]
print(pca.explained_variance_ratio_)         # [0.857 0.143]
print(pca.components_)                       # rows are components: [[0.894 0.447] [-0.447 0.894]]
Z = pca.transform(X)                         # scores, first column [-3.578 -0.894 0 1.789 2.683]
X_back = pca.inverse_transform(Z)            # exact when all components are kept
~~~

Points to note: **components_** stores components as **rows**, so a d-dimensional dataset gives a k × d array; **explained_variance_** uses the n − 1 divisor; **transform** centres with the training mean, so new data are projected using the mean learned at fit time. PCA(n_components=0.9) chooses the smallest k whose cumulative explained variance passes 90%. For very wide data, svd_solver='randomized' computes the top components much faster than a full decomposition.`},

      { h: 'Standardise or not: the most common PCA mistake', md: `PCA maximises variance, and variance depends on units. Suppose a customer dataset has annual income in pounds (standard deviation about 10,000, variance 10⁸) and age in years (standard deviation about 10, variance 100). Even if the two were uncorrelated, PC1 would be essentially income alone, with an explained variance ratio of 10⁸ / (10⁸ + 100) = 0.999999. PCA would report that one component explains everything, and it would be telling you about your choice of units, not about your customers. Measure income in thousands instead and the answer changes completely.

The fix is to **standardise** each column to mean 0 and standard deviation 1 before PCA, with StandardScaler. PCA on standardised data is the same as an eigen-decomposition of the **correlation matrix** rather than the covariance matrix. Each variable then starts with variance 1, the total variance equals the number of variables d, and an eigenvalue of 2.5 means "this component carries as much variance as two and a half original variables".

When should you **not** standardise? When all variables share the same units and their relative variance is meaningful: pixel intensities in an image, gene expression values already on a common scale, the same sensor measured at many time points. Standardising would inflate low-variance, noisy pixels to the same importance as informative ones.

Other preprocessing rules:

- **Heavy skew and outliers.** Variance is sensitive to extreme values, so one outlying patient can swing PC1 towards themselves. Log-transform right-skewed quantities such as income or enzyme levels first, and inspect extreme scores.
- **Missing values.** PCA needs a complete matrix. Impute first, and fit the imputer and scaler on training data only.
- **Fit inside the pipeline.** If PCA feeds a model, fit the scaler and PCA on the training folds only, using a scikit-learn Pipeline. Fitting PCA on the full dataset before splitting leaks information from the test set into the features.`,
        check: { q: 'You run PCA on unscaled columns: blood pressure in mmHg (variance about 400) and a biomarker in mg/L (variance about 0.04). What will PC1 mostly be?', options: ['An equal mix of both, since PCA weighs columns the same', 'Almost entirely blood pressure, the largest variance', 'Almost entirely the biomarker, because it is more precise', 'Undefined, because the two columns have different units'], answer: 1, why: 'PCA chases variance in whatever units you give it. Standardise first unless the variables share units and their raw variances are meaningful.' } },

      { h: 'How many components to keep', md: `There is no single correct k. It depends on why you are reducing dimension. The standard tools:

**Scree plot.** Plot the explained variance ratio of each component in order. Usually the first few bars are tall and the rest form a flat tail of small, similar values that look like noise. The "elbow" where the curve flattens is a common choice. It is a judgement, not a test.

**Cumulative explained variance.** Keep the smallest k whose cumulative ratio passes a threshold such as 80%, 90% or 95%. Simple and widely used for compression; the threshold is a convention, not a law.

**Kaiser rule.** On standardised data, keep components with eigenvalue above 1, meaning each kept component explains more than one original variable's worth of variance. It is quick and often a reasonable first guess, but it tends to keep too many components when there are many variables.

**Downstream performance.** If PCA feeds a model, treat k as a hyperparameter: put scaler, PCA and model in one Pipeline and choose k by cross-validation on the metric you care about. This is the only method that answers "how many components help prediction".

**Interpretability.** For exploration you keep the components you can explain from their **loadings**, the weights in each row of components_.

The scree plot below comes from simulated data: ten standardised lab values for 2,000 patients, generated from three underlying factors (liver, kidney and red cells) plus noise. The first three eigenvalues are 3.01, 2.43 and 1.87, all above 1; the fourth is 0.78. Three components explain 73.0% of the variance. The elbow and the Kaiser rule both say k = 3, which matches the way the data were generated; an 80% threshold would ask for a fourth component, because 73.0% falls short of it. Threshold rules tend to keep more components than the other two. With real data the rules disagree more often, which is why the downstream purpose decides.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M70 260H610M70 260V30"/><path d="M70 205H610" stroke-dasharray="2 5" opacity="0.4"/><text x="30" y="209" fill="currentColor" stroke="none">0.25</text><path d="M70 150H610" stroke-dasharray="2 5" opacity="0.4"/><text x="30" y="154" fill="currentColor" stroke="none">0.50</text><path d="M70 95H610" stroke-dasharray="2 5" opacity="0.4"/><text x="30" y="99" fill="currentColor" stroke="none">0.75</text><path d="M70 40H610" stroke-dasharray="2 5" opacity="0.4"/><text x="30" y="44" fill="currentColor" stroke="none">1.00</text><rect x="88" y="193.8" width="34" height="66.2" fill="var(--fig-accent)" stroke="none"/><text x="100" y="278" fill="currentColor" stroke="none">1</text><rect x="140" y="206.8" width="34" height="53.2" fill="var(--fig-accent)" stroke="none"/><text x="152" y="278" fill="currentColor" stroke="none">2</text><rect x="192" y="218.9" width="34" height="41.1" fill="var(--fig-accent)" stroke="none"/><text x="204" y="278" fill="currentColor" stroke="none">3</text><rect x="244" y="242.8" width="34" height="17.2" fill="var(--fig-soft)" stroke="none"/><text x="256" y="278" fill="currentColor" stroke="none">4</text><rect x="296" y="246.4" width="34" height="13.6" fill="var(--fig-soft)" stroke="none"/><text x="308" y="278" fill="currentColor" stroke="none">5</text><rect x="348" y="251.6" width="34" height="8.4" fill="var(--fig-soft)" stroke="none"/><text x="360" y="278" fill="currentColor" stroke="none">6</text><rect x="400" y="252.3" width="34" height="7.7" fill="var(--fig-soft)" stroke="none"/><text x="412" y="278" fill="currentColor" stroke="none">7</text><rect x="452" y="254.9" width="34" height="5.1" fill="var(--fig-soft)" stroke="none"/><text x="464" y="278" fill="currentColor" stroke="none">8</text><rect x="504" y="255.8" width="34" height="4.2" fill="var(--fig-soft)" stroke="none"/><text x="516" y="278" fill="currentColor" stroke="none">9</text><rect x="556" y="257.1" width="34" height="2.9" fill="var(--fig-soft)" stroke="none"/><text x="564" y="278" fill="currentColor" stroke="none">10</text><path d="M105 193.8 L157 140.3 L209 99.4 L261 82.0 L313 68.4 L365 60.0 L417 52.3 L469 47.0 L521 42.9 L573 40.0" stroke="var(--fig-accent-2)" stroke-width="2.5"/><circle cx="105" cy="193.8" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="157" cy="140.3" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="209" cy="99.4" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="261" cy="82.0" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="313" cy="68.4" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="365" cy="60.0" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="417" cy="52.3" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="469" cy="47.0" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="521" cy="42.9" r="4" fill="var(--fig-accent-2)" stroke="none"/><circle cx="573" cy="40.0" r="4" fill="var(--fig-accent-2)" stroke="none"/><text x="222" y="92" fill="currentColor" stroke="none">3 components: 73.0% cumulative</text><text x="290" y="296" fill="currentColor" stroke="none">principal component</text><text x="80" y="24" fill="currentColor" stroke="none">bars: explained variance ratio   line: cumulative</text></svg>', caption: 'Scree plot for ten simulated, standardised lab values. The first three components (dark bars) stand clear of a flat tail; together they explain 73.0% of the variance. The line shows the cumulative share.' },
        check: { q: 'You will use PCA features in a churn classifier. What is the best way to choose k?', options: ['Always keep enough components for 95% of the variance in the data', 'Pick the elbow of the scree plot by eye, where the curve flattens out', 'Tune k by cross-validating the whole pipeline on the churn metric', 'Keep every component whose eigenvalue is above 1, as Kaiser suggests'], answer: 2, why: 'Variance-based rules ignore the target. When the goal is prediction, the cross-validated performance of scaler + PCA + model is the direct measure of which k helps.' } },

      { h: 'PCA for visualisation and for noise reduction', md: `**Visualisation.** Projecting onto the first two components gives the most faithful two-dimensional linear picture of the data, in the sense of keeping the most variance. The handwritten digits dataset bundled with scikit-learn has 64 pixel features per image; its first two components hold only 28.5% of the variance (14.9% and 13.6%), yet a scatter plot of PC1 against PC2 coloured by digit already separates several digits. To keep 90% of the variance you need 21 components, and 95% needs 29. Two lessons follow. First, always state the explained variance on the axis labels of a PCA plot, so readers know how much they are not seeing. Second, clusters that overlap in the PC1–PC2 plane may still separate in other directions; non-linear methods such as t-SNE and UMAP often show more local structure.

**Noise reduction.** If the signal lives in a few directions and noise is spread evenly over all of them, the top components collect most of the signal and the trailing components are mostly noise. Reconstructing from the top k components removes the noise in the discarded directions. In a simulation with 500 observations of 50 variables, built from a 3-dimensional signal plus independent noise of variance 1, the mean squared error between the data and the clean signal was 0.994 before denoising. Reconstructing from k components gave:

| k | MSE against the clean signal |
|---|---|
| 1 | 1.563 (too few: signal thrown away) |
| 3 | 0.072 |
| 10 | 0.278 (noise creeping back in) |
| 50 | 0.994 (no reduction at all) |

The right k recovered the signal with less than a tenth of the original error. The same idea is used to denoise spectra and sensor signals, and to flag anomalies as readings with a large reconstruction error.

**Using scores as features.** PCA scores are uncorrelated, which helps models that struggle with multicollinearity, such as unregularised linear regression (this is principal component regression). The cost is interpretability: a coefficient on "PC3" is hard to explain to a clinician. And because PCA ignores the target, a low-variance direction that predicts the outcome well can be discarded. Partial least squares is the supervised cousin that looks for directions correlated with the target.

**Limits.** PCA finds only linear structure. Data on a curved surface (a spiral, a ring) need non-linear methods such as kernel PCA or an autoencoder. Nor are components "the true underlying factors"; factor analysis is the related model built for that question.`,
        check: { q: 'Reconstructing noisy data from the top k components lowered the error from 0.994 to 0.072 at k = 3, but it rose again to 0.278 at k = 10. Why?', options: ['PCA is unstable when k grows, so the components change from run to run', 'Components 4 to 10 are mostly noise, so keeping them adds noise back', 'The data were not standardised, so later components got the wrong scale', 'Reconstruction is only exact at k = 1, and the error grows after that'], answer: 1, why: 'The signal lived in 3 directions. Every extra component beyond them adds back the noise in that direction without adding signal.' } },

      { h: 'Where PCA is used', md: `**Medicine and biology.** Gene expression studies measure thousands of genes on a few hundred samples; PCA plots of the first two components are a standard first check for outlying samples and batch effects (samples processed on different days clustering apart). Population genetics uses PCA on genotype data to describe ancestry and to adjust association studies for population structure, typically by including the top components as covariates. In clinical data, PCA summarises panels of correlated lab tests or imaging measurements before modelling.

**Business.** Survey analysts reduce dozens of correlated satisfaction items to a few interpretable dimensions. Marketing teams compress many behavioural features into a handful of components before clustering customers. In finance, PCA of interest rate changes across maturities is a classic analysis: the first few components are commonly read as level, slope and curvature of the yield curve, and they explain most of the movement. Portfolio risk models use PCA to find the main common factors in asset returns.

The practitioner's checklist: decide whether to standardise and say why; log-transform skewed variables; fit inside a pipeline when a model follows; report explained variance for every component you show; read the loadings before naming a component; and remember that the direction of greatest variance is not necessarily the direction that matters for your question.`},
    ],
    caseStudy: { title: 'Summarising a ten-test blood panel', domain: 'medicine', md: `*This case uses simulated data generated for the lesson, not real patients.*

A hospital research team studies 2,000 patients with ten routine blood tests each: ALT, AST, GGT, ALP and bilirubin (liver), creatinine, urea and eGFR (kidney), and haemoglobin and haematocrit (red cells). They want to know whether the ten values reduce to a few interpretable dimensions that could be used as summary scores in an outcome model and in a dashboard for clinicians.

**Preparation.** The tests are in different units (U/L, µmol/L, g/L, percent), so the team standardises each column. With real data they would log-transform the right-skewed liver enzymes first.

**Eigenvalues.** PCA on the standardised data gives eigenvalues 3.01, 2.43, 1.87, 0.78, 0.62, 0.38, 0.35, 0.23, 0.19 and 0.13. They sum to 10, the number of standardised variables. The first three explain 30.1%, 24.2% and 18.7% of the variance, 73.0% together. The scree plot drops sharply after the third component and the Kaiser rule also gives three.

**Loadings.** PC1 has weights 0.52, 0.50, 0.48, 0.39 and 0.32 on the five liver tests and between −0.02 and 0.01 on the others: a liver axis. PC2 has weights 0.59 on creatinine, 0.55 on urea and −0.59 on eGFR, and near zero elsewhere: a kidney axis, with eGFR negative because a lower filtration rate means worse function while creatinine and urea rise. PC3 weights haemoglobin and haematocrit at 0.70 each: a red cell axis. Because each component lines up with one organ system, the team can name them, which is rarely this clean with real data.

**Use.** In the outcome model, three component scores replace ten correlated inputs, and the model avoids the unstable, offsetting coefficients that highly correlated inputs such as ALT and AST can produce. For the dashboard, the team decides against showing PC scores to clinicians: a "liver component score of 1.8" means nothing at the bedside. They show the original test values grouped by organ system, using PCA only to justify the grouping.

**Caveats recorded in the report.** PCA was fitted on training patients only and applied to the validation set with the stored means, standard deviations and loadings. The sign of each component was fixed so that higher scores mean worse function, and that check is repeated after every refit, because software may return either sign. And 27% of the variance is outside the three components, including real clinical signal such as isolated bilirubin elevations, so the original values remain available to the model.` },
    mistakes: [
      'Running PCA on unstandardised variables measured in different units, so the component directions reflect units rather than structure.',
      'Fitting the scaler and PCA on the full dataset before a train/test split. Fit them inside a Pipeline on training folds only.',
      'Assuming the top components are the most useful for prediction. PCA ignores the target; choose k by cross-validating the downstream model.',
      'Comparing your components with a library\'s and concluding one is wrong because the signs differ. Eigenvectors are defined only up to sign.',
      'Showing a PCA scatter plot without the explained variance of each axis, which hides how much of the data the picture leaves out.',
      'Naming components from a quick glance. Read the loadings, check stability on a bootstrap sample, and accept that many components have no clean meaning.',
    ],
    interview: [
      { q: 'Explain PCA to a non-technical manager.', a: 'We have many measurements that overlap, like ten blood tests where several move together. PCA finds a few new summary measurements, each a weighted mix of the originals, chosen so that the first captures as much of the variation between patients as possible, the second captures as much of what is left, and so on. Often three or four summaries carry most of the information, which makes the data easier to plot, store and model.' },
      { q: 'Why are the principal components the eigenvectors of the covariance matrix?', a: 'The variance of the data projected onto a unit vector w is wᵀCw. Maximising that subject to wᵀw = 1 with a Lagrange multiplier gives Cw = λw, so stationary points are eigenvectors and the variance there equals the eigenvalue. The largest eigenvalue gives PC1; each subsequent component is the next eigenvector, orthogonal to the earlier ones.' },
      { q: 'How is PCA related to the SVD?', a: 'If X is the centred data matrix and X = USVᵀ, then XᵀX/(n − 1) = VS²Vᵀ/(n − 1). So the right singular vectors V are the principal directions, the eigenvalues are the squared singular values divided by n − 1, and the scores are US. Libraries compute PCA through the SVD because it avoids forming XᵀX, which is numerically less accurate.' },
      { q: 'Should you standardise before PCA?', a: 'Yes when the variables have different units or scales, because PCA maximises variance and would otherwise be dominated by whichever variable has the largest numbers. Standardised PCA is PCA of the correlation matrix. No when variables share units and their relative variance is meaningful, such as pixel intensities. Either way, handle skew and outliers first, because variance is sensitive to them.' },
      { q: 'Your model improved when you added PCA. Could that be leakage?', a: 'It could, if PCA or the scaler was fitted on the full dataset before splitting, because the test rows then influenced the components. I would refit with scaler, PCA and model inside one Pipeline evaluated by cross-validation. If the gain survives, PCA is probably helping through reduced collinearity or noise; I would also tune k inside the cross-validation.' },
    ],
    keyPoints: [
      'PCA rotates centred data onto orthogonal axes ordered by variance; the first k axes keep the most variance any k-dimensional linear projection can.',
      'The principal directions are eigenvectors of the covariance matrix, and each eigenvalue is the variance of the scores along its direction.',
      'Explained variance ratio = eigenvalue / sum of eigenvalues; the reconstruction error from k components equals the sum of the discarded eigenvalues.',
      'Through the SVD of centred data, X = USVᵀ, the eigenvalues are s² / (n − 1) and the scores are US.',
      'Standardise when variables have different units; PCA on standardised data is PCA of the correlation matrix.',
      'Choose k by scree plot, cumulative variance, the Kaiser rule or, when a model follows, cross-validation of the whole pipeline.',
      'Component signs are arbitrary, PCA ignores the target, and it finds only linear structure.',
    ],
    quiz: [
      { q: 'The covariance matrix of two variables is [[4, 0], [0, 1]]. What are the principal components?', options: ['The diagonal directions (1, 1) and (1, −1), each with variance 2.5', 'The original axes: PC1 = (1, 0) with variance 4, then (0, 1)', 'There are none, because the covariance between the two is zero', 'PC1 = (0, 1) with variance 1, because smaller variance comes first'], answer: 1, why: 'A diagonal covariance matrix is already diagonalised: its eigenvectors are the original axes and its eigenvalues are the variances. PCA just orders them.' },
      { q: 'On standardised data with 12 variables, the eigenvalues must sum to what?', options: ['1', '12', '100', 'It depends on the data'], answer: 1, why: 'Each standardised variable has variance 1, so the total variance, the trace of the correlation matrix, is 12. The eigenvalues always sum to the total variance.' },
      { q: 'Centred data have singular values 10 and 5, with n = 26 observations. What is the explained variance ratio of PC1?', options: ['0.67', '0.80', '0.50', '0.95'], answer: 1, why: 'Eigenvalues are s² / (n − 1) = 100/25 = 4 and 25/25 = 1. The ratio is 4 / 5 = 0.80. The n − 1 divisor cancels in the ratio, so 100 / 125 gives the same answer.' },
      { q: 'You keep 2 of 5 components. The eigenvalues are 5, 3, 1, 0.6 and 0.4. What is the reconstruction error (in variance units)?', options: ['8', '2', '1', '0.4'], answer: 1, why: 'The error equals the sum of the discarded eigenvalues: 1 + 0.6 + 0.4 = 2.' },
      { q: 'Your numpy PCA gives PC1 = (0.6, −0.8); scikit-learn gives (−0.6, 0.8). What does this mean?', options: ['One implementation has a bug in how it computes the eigenvectors', 'Both are correct: eigenvectors are only defined up to their sign', 'The data must be standardised before the two results can agree', 'The second component was returned instead of the first by mistake'], answer: 1, why: 'If v satisfies Cv = λv, so does −v. Compare components with absolute dot products, or fix a sign convention.' },
      { q: 'Which situation is PCA least suited to?', options: ['Compressing 200 correlated sensor channels into a few', 'Visualising gene expression samples in two dimensions', 'Unrolling data that lie on a curved spiral in 3-D', 'Removing noise from many correlated measurements'], answer: 2, why: 'PCA finds linear subspaces. A spiral is a curved, non-linear structure; kernel PCA, Isomap or an autoencoder are better suited.' },
      { q: 'A feature that strongly predicts the target has tiny variance compared with the others. After PCA with k = 3 of 20, what may happen?', options: ['PCA will always keep it in PC1, because it is the best predictor here', 'Its signal may sit in a dropped low-variance component and be lost', 'PCA increases its variance, so it ends up dominating the top three PCs', 'Nothing changes, because PCA takes the target into account too'], answer: 1, why: 'PCA is unsupervised and ranks directions by variance, not by usefulness. Low-variance predictive signal can be thrown away, one reason to tune k by cross-validation or consider supervised methods such as PLS.' },
    ],
    practice: { type: 'code',
      prompt: `Implement PCA with numpy and check it against scikit-learn.

1. **pca_fit(X, k)**: centre X with its column means, compute the covariance matrix (n − 1 divisor; np.cov(Xc, rowvar=False) does this), take its eigen-decomposition with np.linalg.eigh, sort eigenvalues from largest to smallest, and return a tuple **(mean, components, explained_variance, explained_variance_ratio)** where components is a k × d array whose **rows** are the top k unit eigenvectors, explained_variance has the top k eigenvalues, and the ratio divides them by the sum of **all** eigenvalues.
2. **pca_transform(X, mean, components)**: return the scores, shape n × k.
3. **reconstruct(Z, mean, components)**: map scores back to the original space, shape n × d.
4. **n_components_for(X, threshold)**: the smallest k whose cumulative explained variance ratio is at least threshold (for example 0.9).

The tests check the worked example (eigenvalues 6 and 1, ratio 0.857, PC1 scores ±(−3.578, …)), compare with sklearn.decomposition.PCA on random correlated data up to the sign of each component, and verify that the reconstruction error equals the sum of the discarded eigenvalues.`,
      starter: `import numpy as np

def pca_fit(X, k):
    pass

def pca_transform(X, mean, components):
    pass

def reconstruct(Z, mean, components):
    pass

def n_components_for(X, threshold):
    pass
`,
      tests: `import numpy as np
from sklearn.decomposition import PCA
X0 = np.array([[2, 2], [4, 4], [5, 4], [6, 6], [8, 4]], dtype=float)
mean, comp, ev, ratio = pca_fit(X0, 2)
assert np.allclose(mean, [5, 4])
assert np.allclose(ev, [6, 1]), ev
assert np.allclose(ratio, [6 / 7, 1 / 7])
assert comp.shape == (2, 2)
assert np.allclose(np.abs(comp[0]), [2 / 5 ** 0.5, 1 / 5 ** 0.5]), 'PC1 should be (2, 1)/sqrt(5) up to sign'
Z0 = pca_transform(X0, mean, comp)
assert Z0.shape == (5, 2)
assert np.allclose(np.abs(Z0[:, 0]), [3.5777, 0.8944, 0, 1.7889, 2.6833], atol=1e-3)
m1, c1, e1, r1 = pca_fit(X0, 1)
R1 = reconstruct(pca_transform(X0, m1, c1), m1, c1)
assert R1.shape == (5, 2)
assert abs(((X0 - R1) ** 2).sum() / 4 - 1.0) < 1e-9, 'error from 1 component should equal the discarded eigenvalue 1'
rng = np.random.default_rng(3)
X = rng.normal(size=(300, 6)) @ rng.normal(size=(6, 6)) + rng.normal(size=6) * 5
mean, comp, ev, ratio = pca_fit(X, 4)
sk = PCA(n_components=4).fit(X)
assert comp.shape == (4, 6)
assert np.allclose(ev, sk.explained_variance_), 'eigenvalues should match sklearn explained_variance_'
assert np.allclose(ratio, sk.explained_variance_ratio_)
assert np.allclose(np.abs(np.sum(comp * sk.components_, axis=1)), 1, atol=1e-6), 'each component should match sklearn up to sign'
assert np.allclose(np.abs(pca_transform(X, mean, comp)), np.abs(sk.transform(X)), atol=1e-6)
assert np.allclose(comp @ comp.T, np.eye(4), atol=1e-8), 'components should be orthonormal'
mf, cf, ef, rf = pca_fit(X, 6)
assert np.allclose(reconstruct(pca_transform(X, mf, cf), mf, cf), X), 'keeping every component must reconstruct X exactly'
m2, c2, e2, r2 = pca_fit(X, 2)
err = ((X - reconstruct(pca_transform(X, m2, c2), m2, c2)) ** 2).sum() / (len(X) - 1)
assert abs(err - ef[2:].sum()) < 1e-6
assert n_components_for(X, 0.9) == PCA(n_components=0.9).fit(X).n_components_
assert n_components_for(X0, 0.8) == 1 and n_components_for(X0, 0.9) == 2
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Principal Component Analysis (2nd edition)', by: 'I. T. Jolliffe', note: 'The standard reference on PCA: derivations, choosing the number of components and interpretation.' },
      { title: 'Principal component analysis: a review and recent developments', by: 'Ian T. Jolliffe and Jorge Cadima (Philosophical Transactions of the Royal Society A, 2016)', note: 'A readable modern survey covering the SVD view, standardisation and variants.' },
      { title: 'An Introduction to Statistical Learning (chapter 12, Unsupervised Learning)', by: 'James, Witten, Hastie, Tibshirani', note: 'An accessible treatment of PCA, scree plots and principal component regression, with labs.' },
    ],
  },
  'ds-2-4': {
    minutes: 60,
    objectives: [
      'Measure the relationship between two variables with Pearson correlation, Spearman correlation and mutual information, and say when each one misleads',
      'Detect multicollinearity with the variance inflation factor and explain what it does to a linear model',
      'Compare impurity-based and permutation feature importance and explain why they disagree',
      'Choose between filter, wrapper and embedded feature selection, and run selection inside cross-validation so the evaluation stays honest',
    ],
    prerequisites: ['ds-1-4', 'ml-1-5'],
    sections: [
      { h: 'Three different questions about a feature', md: `A bank's churn dataset has 80 columns. A product manager asks the analyst which ones matter. That sounds like one question, but it is at least three, and they have different answers.

1. **Is the feature related to the outcome?** Customers who call support more often churn more. This is a question about the data, answered with correlation, mutual information or a statistical test, one feature at a time.
2. **Is the feature redundant with others?** "Calls last month" and "calls last quarter" carry overlapping information. This is a question about the features among themselves, answered with correlations between features and with the variance inflation factor.
3. **Does a particular model rely on the feature?** A gradient-boosted model might lean heavily on tenure and ignore calls, because tenure already carries the same information. This is a question about one fitted model, answered with feature importance.

None of these is "does the feature cause churn". A feature can be strongly related to the outcome without causing it (customers who have already decided to leave call to ask about cancellation fees), and the causal question needs the methods of experiments and causal analysis covered elsewhere in this track.

The fourth activity, **feature selection**, uses the answers to choose a smaller set of inputs: to make a model cheaper to run and maintain, easier to explain, less prone to overfitting, or simply to collect fewer data. Selection is also where analysts most often fool themselves, because choosing features with the same data you use to evaluate the model leaks information. The last part of this lesson shows how large that effect can be and how to avoid it.

Every measure here is computed on a sample, so check stability (other seeds, bootstrap samples) before telling anyone that feature 7 is "the most important".`},

      { h: 'Pearson and Spearman correlation', md: `**Pearson correlation** measures the strength of a **linear** relationship:

r = Σ (xᵢ − x̄)(yᵢ − ȳ) / √( Σ (xᵢ − x̄)² × Σ (yᵢ − ȳ)² ).

Symbol by symbol: the numerator sums the products of deviations from the means, which is positive when x and y tend to be above or below their means together; the denominator rescales by the spread of each variable so that r is unit-free and lies between −1 and +1. r = 1 means the points lie exactly on a rising straight line.

**By hand.** Let x = 1, 2, 3, 4, 5 and y = x³ = 1, 8, 27, 64, 125. The means are 3 and 45. Deviations: x − x̄ = −2, −1, 0, 1, 2 and y − ȳ = −44, −37, −18, 19, 80. The numerator is 88 + 37 + 0 + 19 + 160 = 304. The sums of squares are 10 and 10,390. So r = 304 / √(10 × 10,390) = 304 / 322.3 = **0.943**. The relationship is perfectly monotone (y always rises with x), but Pearson is below 1 because it is not a straight line.

**Spearman correlation** ρ is the Pearson correlation of the **ranks**. Replace each value by its position in sorted order (tied values get the average of their positions). Here both x and y have ranks 1, 2, 3, 4, 5, so ρ = **1.0**. Spearman measures how well the relationship is described by any monotone function, not only a line.

**Outliers.** Take five points with no relationship, x = 1, 2, 3, 4, 5 and y = 4, 2, 5, 1, 3 (r = ρ = −0.30), and add one extreme point (20, 30). Pearson jumps to **0.96**. Spearman, which only sees that the new point has the largest rank on both variables, moves to **0.26**. One unusual patient or one enterprise customer can manufacture a Pearson correlation. Spearman is more robust because ranks cap the influence of any single value.

Rules of thumb:

- Always plot before you trust a correlation. Very different scatter plots can share the same r.
- Use Spearman for skewed variables (income, enzyme levels, spend), ordinal scales (survey responses from 1 to 5) and when you care about monotone rather than linear relationships.
- A correlation near zero does not mean independence. y = x² on symmetric x has Pearson and Spearman correlation zero and a perfect relationship. The next section handles that case.
- In pandas, df.corr(method='pearson') or method='spearman' computes the whole matrix at once.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M60 260H560M60 260V30"/><path d="M80 260L543 53" stroke-dasharray="6 4"/><path d="M72 234L186 245" stroke="var(--fig-accent)" stroke-width="2"/><circle cx="83" cy="233" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="106" cy="246" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="129" cy="226" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="152" cy="253" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="175" cy="240" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="520" cy="56" r="6" fill="var(--fig-accent-2)" stroke="none"/><text x="80" y="40" fill="currentColor" stroke="none">all six points: Pearson r = 0.96, Spearman ρ = 0.26</text><text x="80" y="58" fill="currentColor" stroke="none">first five only: r = −0.30, ρ = −0.30</text><text x="400" y="80" fill="currentColor" stroke="none">one extreme point</text><text x="400" y="98" fill="currentColor" stroke="none">drives Pearson r</text><text x="300" y="290" fill="currentColor" stroke="none">x</text><text x="40" y="40" fill="currentColor" stroke="none">y</text><text x="230" y="236" fill="currentColor" stroke="none">dashed: least-squares line, all six points</text><text x="230" y="254" fill="currentColor" stroke="none">solid: line through the first five</text></svg>', caption: 'Five unrelated points plus one extreme point. The extreme point alone produces a Pearson correlation of 0.96; Spearman, computed on ranks, stays at 0.26.' },
        check: { q: 'Weekly spend is heavily right-skewed with a few very large customers. Which correlation is the safer first summary of its relationship with visit frequency?', options: ['Pearson, because it uses the exact values and so it is the more precise of the two', 'Spearman, because ranks limit the pull of the few extreme customers', 'Neither, because correlation cannot be computed at all when data is skewed', 'Pearson on the raw values, then square it to remove the effect of the skew'], answer: 1, why: 'Pearson can be dominated by a handful of extreme values, as the outlier example shows. Spearman works on ranks, so each customer counts once regardless of size.' } },

      { h: 'Mutual information: dependence of any shape', md: `Correlation coefficients look for lines or monotone curves. **Mutual information** (MI) measures any kind of dependence: it is zero if and only if the two variables are independent. For discrete variables,

I(X; Y) = Σₓ Σᵧ p(x, y) log [ p(x, y) / ( p(x) p(y) ) ].

Symbol by symbol: p(x, y) is the joint probability of seeing the pair, p(x) and p(y) are the separate (marginal) probabilities, and the ratio compares the joint probability with what it would be if X and Y were independent. If they are independent the ratio is 1 everywhere, every log is 0 and I = 0. An equivalent form is I(X; Y) = H(Y) − H(Y | X): the reduction in uncertainty (entropy) about Y once you know X.

**By hand.** Let X be −1, 0 or +1 with equal probability and Y = X². Pearson correlation is zero, because cov(X, X²) = E[X³] − E[X]E[X²] = 0 − 0 = 0. But knowing X tells you Y exactly, so H(Y | X) = 0 and the MI equals H(Y). Y is 1 with probability 2/3 and 0 with probability 1/3, so

H(Y) = −(2/3 × ln 2/3 + 1/3 × ln 1/3) = **0.637 nats** (0.918 bits).

The units depend on the logarithm: natural log gives nats, log base 2 gives bits. MI has no fixed upper limit, which makes values hard to compare across features with different entropies; use it to rank features, not as an absolute scale.

**In practice.** For continuous variables, MI must be estimated. scikit-learn's mutual_info_classif and mutual_info_regression use a nearest-neighbour estimator; it is noisy on small samples and depends on its random_state and n_neighbors, so average over a few seeds before trusting a ranking.

~~~python
import numpy as np
from sklearn.feature_selection import mutual_info_regression

rng = np.random.default_rng(0)
x = rng.uniform(-3, 3, size=2000)
y = x ** 2 + rng.normal(scale=0.5, size=2000)
print(np.corrcoef(x, y)[0, 1])                                  # close to 0
print(mutual_info_regression(x.reshape(-1, 1), y, random_state=0))  # clearly above 0
~~~

Like correlation, MI is **univariate**: it scores one feature against the target in isolation. Two features that are useless alone but predictive together (an interaction, such as dose and body weight) can both score near zero.`,
        check: { q: 'A feature has Pearson correlation 0.02 with the target but high mutual information. What is the most likely explanation?', options: ['The mutual information estimate is wrong, because it should agree with Pearson', 'A strong relationship that is not linear or monotone, for example U-shaped', 'The feature is almost constant, so both measures should be read as zero', 'The target is categorical, so mutual information is inflated on purpose'], answer: 1, why: 'Pearson measures only linear association. A U-shaped or periodic relationship can give near-zero correlation while knowing the feature still reduces uncertainty about the target a lot.' } },

      { h: 'Multicollinearity and the variance inflation factor', md: `**Multicollinearity** means some features are close to linear combinations of others: height in centimetres and height in inches, total charges and monthly charges times tenure, systolic and mean arterial pressure. It does not hurt a model's predictions much, but it wrecks the interpretation of a linear model's coefficients. If two features carry the same information, the data cannot tell the model how to split credit between them, so the coefficients become unstable: large, with opposite signs, and different from one bootstrap sample to the next. 

The **variance inflation factor** of feature j quantifies this:

VIF_j = 1 / (1 − R_j²).

Symbol by symbol: R_j² is the R² you get by regressing feature j on **all the other features** (with an intercept). If the others explain none of its variance, R_j² = 0 and VIF = 1. If they explain 90%, VIF = 1 / 0.1 = 10. The name comes from its meaning: the variance of feature j's coefficient estimate is inflated by this factor compared with what it would be if feature j were uncorrelated with the rest, so its standard error is inflated by √VIF.

**By hand.** House floor area and number of rooms have correlation 0.95. With just these two features, regressing one on the other gives R² = r² = 0.9025, so each has VIF = 1 / 0.0975 = **10.3**. The standard error of each coefficient is √10.3 = 3.2 times what it would be without the other.

Common thresholds are VIF above 5 as a warning and above 10 as serious, but they are conventions. What to do about high VIF depends on the goal:

- **Prediction only.** Often nothing. Regularisation (ridge in particular) handles correlated inputs well, and tree ensembles are indifferent to it for prediction.
- **Interpretation.** Drop one of a redundant pair, combine them (an average, a ratio, a PCA score), or report the pair's joint effect instead of separate coefficients.
- **Exact collinearity** (infinite VIF) usually means a bug or the dummy-variable trap: every one-hot category plus an intercept.

~~~python
import numpy as np
from sklearn.linear_model import LinearRegression

def vif(X):
    out = []
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        r2 = LinearRegression().fit(others, X[:, j]).score(others, X[:, j])
        out.append(1 / (1 - r2))
    return np.array(out)
~~~

statsmodels has variance_inflation_factor, but note that it expects you to add the constant column yourself; forgetting it gives misleading VIFs.`,
        check: { q: 'Regressing "monthly charges" on the other features gives R² = 0.96. What is its VIF, and what does it imply?', options: ['0.96, which is below 1, so there is no multicollinearity problem here', '25: the coefficient variance is 25 times larger, its standard error 5', '4, which is only mild and does not need any action in this model at all', '1.04, which is negligible because the other features explain very little'], answer: 1, why: 'VIF = 1 / (1 − 0.96) = 25, and √25 = 5. Predictions may be fine, but the separate effect of monthly charges cannot be estimated reliably.' } },

      { h: 'Feature importance: impurity versus permutation', md: `Once a model is fitted, you can ask how much it relies on each feature. Two methods dominate, and they answer different questions.

**Impurity-based importance** (feature_importances_ on scikit-learn tree models) adds up, for each feature, how much the splits on that feature reduced impurity (Gini or entropy for classification, squared error for regression) across all trees, weighted by the number of samples reaching each split, and normalises the totals to sum to 1. It is free to compute, but it is calculated on the **training** data and it is **biased towards features with many possible split points**: continuous variables and high-cardinality IDs. A random forest grows deep trees that fit noise, and a continuous noise feature offers many thresholds to fit it with.

**Permutation importance** measures how much a model's score drops when one feature's values are randomly shuffled, which breaks its relationship with the target while keeping its distribution. Compute it on **held-out** data:

1. Score the fitted model on the test set (accuracy, AUC, R²).
2. For feature j, shuffle column j, score again, and record the drop.
3. Repeat the shuffle several times and average.

**A demonstration.** Simulate 4,000 customers with two real signals a and b (the target depends on a + 0.5b plus noise), one continuous noise feature and one binary noise feature. Train a random forest on half; it reaches training accuracy 1.00 and test accuracy 0.78. The two methods disagree sharply about the continuous noise feature:

| feature | impurity (training) | permutation (test, accuracy drop) |
|---|---|---|
| signal a | 0.533 | 0.234 |
| signal b | 0.274 | 0.067 |
| noise, continuous | 0.172 | −0.002 |
| noise, binary | 0.022 | 0.002 |

Impurity importance gives pure noise 17% of the credit, more than half as much as signal b, because the overfitted trees used it to memorise the training set. On held-out data, shuffling it changes nothing. Permutation importance tells you what the model needs to generalise.

**Correlated features fool permutation importance too.** If two features are near-duplicates, shuffling one leaves the other intact, so the score barely drops and **both** look unimportant. Remedies: group correlated features (by a correlation threshold or hierarchical clustering) and permute each group together, or keep one representative per group.

**SHAP values** decompose each individual prediction into contributions from each feature and are widely used for explaining models to stakeholders and regulators. They share the same caveat as every importance measure: they explain the model, not the world.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M70 250H620M70 250V40"/><path d="M70 184H620" stroke-dasharray="2 5" opacity="0.4"/><text x="36" y="188" fill="currentColor" stroke="none">0.2</text><path d="M70 118H620" stroke-dasharray="2 5" opacity="0.4"/><text x="36" y="122" fill="currentColor" stroke="none">0.4</text><path d="M70 52H620" stroke-dasharray="2 5" opacity="0.4"/><text x="36" y="56" fill="currentColor" stroke="none">0.6</text><rect x="100" y="74.1" width="40" height="175.9" fill="var(--fig-accent)" stroke="none"/><rect x="144" y="172.8" width="40" height="77.2" fill="var(--fig-accent-2)" stroke="none"/><text x="96" y="270" fill="currentColor" stroke="none">signal a</text><text x="104" y="68" fill="currentColor" stroke="none">0.533</text><text x="148" y="167" fill="currentColor" stroke="none">0.234</text><rect x="235" y="159.6" width="40" height="90.4" fill="var(--fig-accent)" stroke="none"/><rect x="279" y="227.9" width="40" height="22.1" fill="var(--fig-accent-2)" stroke="none"/><text x="231" y="270" fill="currentColor" stroke="none">signal b</text><text x="239" y="154" fill="currentColor" stroke="none">0.274</text><text x="283" y="222" fill="currentColor" stroke="none">0.067</text><rect x="370" y="193.2" width="40" height="56.8" fill="var(--fig-accent)" stroke="none"/><rect x="414" y="248.5" width="40" height="1.5" fill="var(--fig-accent-2)" stroke="none"/><text x="366" y="270" fill="currentColor" stroke="none">noise, continuous</text><text x="374" y="187" fill="currentColor" stroke="none">0.172</text><text x="414" y="242" fill="currentColor" stroke="none">−0.002</text><rect x="505" y="242.7" width="40" height="7.3" fill="var(--fig-accent)" stroke="none"/><rect x="549" y="248.5" width="40" height="1.5" fill="var(--fig-accent-2)" stroke="none"/><text x="501" y="270" fill="currentColor" stroke="none">noise, binary</text><text x="509" y="237" fill="currentColor" stroke="none">0.022</text><text x="553" y="242" fill="currentColor" stroke="none">0.002</text><rect x="380" y="20" width="14" height="14" fill="var(--fig-accent)" stroke="none"/><text x="400" y="32" fill="currentColor" stroke="none">impurity (training)</text><rect x="380" y="42" width="14" height="14" fill="var(--fig-accent-2)" stroke="none"/><text x="400" y="54" fill="currentColor" stroke="none">permutation (test set, accuracy drop)</text><text x="76" y="290" fill="currentColor" stroke="none">random forest, 4,000 simulated customers: impurity importance credits pure noise</text></svg>', caption: 'Impurity importance (computed on training data) gives a continuous noise feature 0.172 of the credit. Permutation importance on the test set shows the model gains nothing from it.' },
        check: { q: 'A random forest\'s feature_importances_ ranks "customer_id" (a unique integer) third out of 30 features. What is the most likely explanation?', options: ['Customer ID genuinely predicts churn, because older customers have smaller IDs and leave less', 'Impurity importance favours many-valued features, and deep trees used the ID to memorise rows', 'The forest has too few trees, so its importances are noisy and the ID ranks high by chance', 'IDs are always among the most important features, because every row has a different value'], answer: 1, why: 'A unique ID lets trees isolate individual training rows. Check with permutation importance on held-out data, which should show no drop, and remove ID columns from the features.' } },

      { h: 'Feature selection: filter, wrapper and embedded methods', md: `Selection methods fall into three families.

**Filter methods** score each feature against the target without fitting the final model: correlation, the ANOVA F statistic (f_classif), chi-square for counts, mutual information. Keep the top k or those above a threshold. They are fast and scale to tens of thousands of features (gene expression, text), but they are univariate: they miss interactions and keep redundant features, because two copies of a good feature both score well.

**Wrapper methods** search over subsets by fitting the model repeatedly. **Recursive feature elimination** (RFE) fits the model, removes the weakest feature by its coefficient or importance, and repeats. **Sequential feature selection** adds (forward) or removes (backward) one feature at a time, choosing at each step the one that most improves the cross-validated score. Wrappers account for interactions and redundancy, but they are expensive (forward selection from 50 features to 10 fits the model hundreds of times) and the search itself can overfit the validation data.

**Embedded methods** select as part of fitting. **L1 (lasso) regularisation** drives some coefficients exactly to zero, so the surviving features are the selection; SelectFromModel wraps this. Tree ensembles can feed their importances to SelectFromModel too. Embedded methods are a good default: one fit, multivariate, with the regularisation strength tuned by cross-validation.

~~~python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression

filter_pipe = make_pipeline(StandardScaler(),
                            SelectKBest(mutual_info_classif, k=10),
                            LogisticRegression(max_iter=1000))

wrapper_pipe = make_pipeline(StandardScaler(),
                             RFE(LogisticRegression(max_iter=1000), n_features_to_select=10),
                             LogisticRegression(max_iter=1000))

l1 = LogisticRegression(penalty='l1', solver='liblinear', C=0.1)
embedded_pipe = make_pipeline(StandardScaler(), SelectFromModel(l1), LogisticRegression(max_iter=1000))
~~~

Every selector sits **inside** a Pipeline, before the model. That placement is the subject of the next section, and it matters more than which family you choose.

**When not to select.** With a few dozen features and thousands of rows, a well-regularised model with all features usually predicts as well as any selected subset. Selection pays off when features are expensive to collect (a lab test, a paid data feed), when a model must be explained or deployed with few inputs, or when features vastly outnumber rows.`,
        check: { q: 'You have 20,000 gene expression features and 150 patients. Which approach is a sensible first step?', options: ['Forward sequential selection over all 20,000 genes, adding the best gene one at a time', 'A fast filter or an L1-penalised model, tuned and evaluated inside cross-validation', 'Keep every feature and fit an unregularised logistic regression on all 150 patients', 'Rank genes by impurity importance from one deep decision tree, and keep the top 50'], answer: 1, why: 'Wrappers are far too expensive at this scale and would overfit. Filters and L1 models scale well; with p much larger than n, regularisation and honest cross-validation are essential.' } },

      { h: 'The selection leak: choose features inside cross-validation', md: `This is the most important section in the lesson. Suppose you have 100 patients, 5,000 features of **pure random noise**, and a random 50/50 outcome. No model can do better than 50% accuracy on new patients. Now do what many analyses do:

1. On all 100 patients, pick the 20 features most correlated with the outcome (SelectKBest with the F test).
2. Run 5-fold cross-validation of a logistic regression on those 20 features.

The cross-validated accuracy comes out at **0.88**. Repeat the same steps with selection inside each fold, using a Pipeline so that each training fold chooses its own 20 features and the test fold never takes part, and the accuracy is **0.49**, exactly what noise should give.

Why the leak is so large: with 5,000 noise features, some will correlate with the outcome in this sample purely by chance. Step 1 found them using all 100 patients, including the ones that later serve as test folds. The test folds are no longer unseen; their labels helped choose the features. The model then "predicts" the chance pattern that was selected to be there. The more features you screen and the fewer rows you have, the worse it gets, which is exactly the situation in genomics, imaging and many medical studies. Ambroise and McLachlan demonstrated this in 2002 on published microarray datasets: error rates estimated with selection outside cross-validation were far too optimistic.

~~~python
from sklearn.model_selection import cross_val_score, StratifiedKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# Wrong: selection sees every row, including future test folds
X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_sel, y, cv=cv).mean()

# Right: selection is refitted inside each training fold
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
honest = cross_val_score(pipe, X, y, cv=cv).mean()
~~~

The rule generalises: **anything that looks at the target, or at the data distribution, must be fitted inside the cross-validation loop**. That includes feature selection, scaling, imputation, PCA, target encoding and resampling for class imbalance. If you also tune k or a regularisation strength, use **nested** cross-validation (an inner loop to choose, an outer loop to estimate performance), or keep a final test set that nothing touched.

A related trap is **target leakage in a single feature**: a variable recorded after the outcome, or as a consequence of it. It shows up in feature analysis as a feature that is suspiciously important. A single feature with AUC 0.97 on its own in a hard problem is usually a leak, not a discovery. The case study is an example.`,
        check: { q: 'An analyst standardises the data, selects 30 features with mutual information, and then runs cross-validation on the selected, standardised features. Which steps leak?', options: ['Neither, because both steps are only preprocessing and use no model', 'Both, but selection is serious: it used the labels of later test folds', 'Only the standardisation, because it used the means of the test folds', 'Only the cross-validation, because it should come before any other step'], answer: 1, why: 'Standardising on all rows leaks a little information about the test folds\' means and variances. Selecting with mutual information uses their labels, which can inflate the score dramatically. Put both in a Pipeline.' } },

      { h: 'Feature analysis at work', md: `**Business.** Churn, credit and marketing teams run feature analysis at three stages. Before modelling, a correlation matrix (Spearman for skewed financial variables) and VIFs flag redundant inputs and data bugs, such as two columns that are identical because of a join. During modelling, embedded selection with L1 or gradient boosting keeps the model small enough to monitor. After modelling, permutation importance on a recent holdout and SHAP explanations feed model documentation; in US consumer credit, lenders must be able to give applicants the main reasons for an adverse decision, which is one reason interpretable features and stable importances matter there.

**Medicine.** Clinical prediction models are often built from dozens of candidate predictors measured on a few thousand patients. Methodologists warn against univariate screening (keeping predictors with p < 0.05 one at a time) because it is unstable and leaks when done outside validation; penalised regression and selection based on clinical knowledge are preferred, and reporting guidelines such as TRIPOD ask authors to describe how predictors were selected. In genomics and imaging, where features outnumber patients by orders of magnitude, selection inside cross-validation is not optional.

**What employers look for:** asking what each column means and when it was recorded, treating a suspiciously important feature as a probable leak, reporting importances with the method used, and never selecting on the full dataset before cross-validating.`},
    ],
    caseStudy: { title: 'The churn feature that was too good', domain: 'business', md: `*The figures in this case are illustrative, not from a real company.*

A broadband provider asks its data team for a model that predicts which customers will cancel in the next 60 days, so that the retention team can call them. The training table has 50,000 customers, 6% of whom churned, and 64 features: tenure, plan, monthly charge, usage, outages, support contacts, payment history and account flags.

**First model.** A gradient-boosted classifier reaches a cross-validated AUC of 0.97. That is far above what churn models typically achieve, and the team lead asks for feature analysis before anyone celebrates.

**Univariate screening.** Spearman correlations with churn are modest for most features: support contacts 0.21, outage hours 0.14, tenure −0.18. One feature stands out: retention_offer_flag, with a correlation of 0.71. On its own, it gives an AUC of 0.93.

**Permutation importance** on a held-out month agrees: shuffling retention_offer_flag drops the AUC from 0.97 to 0.83; no other feature moves it by more than 0.03.

**The cause.** A conversation with the retention team explains it. The flag is set when a customer calls to cancel and is offered a discount. It is recorded *after* the customer has decided to leave, so it is a consequence of churn intent, not a predictor available 60 days in advance. At prediction time it is almost always 0. This is target leakage, found through feature analysis.

**Second model.** Without the flag, the cross-validated AUC is 0.81, an honest number. The VIF calculation fails on three usage features: download volume, upload volume and total volume have infinite VIF, because total is exactly the sum of the other two, so each one is predicted perfectly by the rest (R² = 1). Dropping total volume brings all VIFs below 4 with no change in AUC. The team then compares L1-penalised logistic regression and gradient boosting, both with selection and tuning inside nested cross-validation. Boosting with 18 features reaches AUC 0.82; the logistic model with 14 surviving features reaches 0.80. Because the retention team wants reasons it can use on calls, and the difference is small, they deploy the logistic model and show the top three contributing features for each flagged customer.

**What went into the model documentation:** the leakage found and removed, the date each feature becomes available relative to the prediction date, the selection method and the honest nested-CV estimate. Three months later, the live AUC on new customers is 0.79, close to the estimate. The 0.97 model would have flagged almost nobody in production, because the leaked feature is almost never set in advance.` },
    mistakes: [
      'Selecting features on the full dataset and then cross-validating on the selected features. Put the selector inside a Pipeline so each fold chooses its own features.',
      'Trusting Pearson correlation without a scatter plot. One outlier can create or hide a correlation; check Spearman and plot the data.',
      'Reading impurity-based importance as the truth. It is computed on training data and inflates continuous and high-cardinality features; confirm with permutation importance on held-out data.',
      'Dropping both of two correlated features because each has low permutation importance. Each looks unimportant only because the other covers for it; permute them as a group.',
      'Treating a feature with near-perfect predictive power as a discovery. Check when it is recorded; it is usually a leak from the outcome.',
      'Interpreting coefficients of a linear model with high VIFs. Combine or drop redundant features, or report their joint effect.',
    ],
    interview: [
      { q: 'What is the difference between Pearson and Spearman correlation, and when would you use each?', a: 'Pearson measures linear association on the raw values; Spearman is Pearson computed on ranks, so it measures monotone association and is robust to outliers and skew. I use Spearman for skewed quantities like spend or lab values, ordinal survey scales, and as a check whenever a Pearson coefficient might be driven by a few extreme points. Neither detects non-monotone relationships such as a U-shape; for that I look at a plot or mutual information.' },
      { q: 'Why can feature_importances_ from a random forest be misleading?', a: 'It is the mean decrease in impurity measured on the training data. Deep trees fit noise, and features with many unique values, like continuous variables or IDs, offer more split points to do it with, so they get inflated importance even when they carry no signal. Permutation importance on a held-out set measures how much the model actually depends on a feature to generalise. Both are distorted by correlated features, which share credit.' },
      { q: 'What is VIF and what would you do if a feature had a VIF of 30?', a: 'VIF is 1 / (1 − R²) from regressing that feature on all the others; it is the factor by which the variance of its coefficient is inflated by collinearity. At 30 the coefficient\'s standard error is about 5.5 times larger than without collinearity, so it cannot be interpreted on its own. If the model is only for prediction I might leave it and use ridge regularisation. If I need interpretable coefficients I would find which features it is collinear with, then drop one, combine them, or report their joint effect.' },
      { q: 'How do you avoid overfitting when doing feature selection?', a: 'Do the selection inside the cross-validation loop with a Pipeline, so each training fold selects its own features and test folds never influence the choice. If I am also tuning the number of features or the regularisation strength, I use nested cross-validation or a final untouched test set. I also check how stable the selected set is across folds; a selection that changes completely from fold to fold is mostly noise.' },
      { q: 'Compare filter, wrapper and embedded selection.', a: 'Filters score features one at a time against the target, for example with mutual information; they are fast and scale to huge feature counts but miss interactions and keep redundant features. Wrappers, like RFE or sequential selection, search subsets by refitting the model; they capture interactions but are expensive and can overfit the validation data. Embedded methods select during training, like L1 regularisation or tree-based importances; they are a good default because they are multivariate and cost one fit per hyperparameter setting.' },
    ],
    keyPoints: [
      'Relationship with the target, redundancy among features, and reliance by a model are three different questions with different tools.',
      'Pearson measures linear association; Spearman (Pearson on ranks) measures monotone association and resists outliers.',
      'Mutual information detects any dependence, is zero only under independence, and is a univariate, noisy estimate on continuous data.',
      'VIF = 1 / (1 − R_j²) measures how much collinearity inflates a coefficient\'s variance; it matters for interpretation more than for prediction.',
      'Impurity importance is computed on training data and biased towards high-cardinality features; permutation importance on held-out data measures what the model needs to generalise.',
      'Filters are fast and univariate, wrappers search subsets expensively, and embedded methods such as L1 select during fitting.',
      'Any step that looks at the data or the target, including selection, must be fitted inside cross-validation; otherwise noise can look like 88% accuracy.',
    ],
    quiz: [
      { q: 'x = 1, 2, 3, 4 and y = 10, 20, 30, 1000. What is the Spearman correlation?', options: ['About 0.79', '1.0', '0.5', '0'], answer: 1, why: 'The ranks of y are 1, 2, 3, 4, identical to the ranks of x, so ρ = 1. Pearson is lower because the last point breaks the straight line.' },
      { q: 'Two features have correlation 0.9, the correlation itself with each other and are the only features in a regression. What is the VIF of each?', options: ['0.9', '1.9, which is 1 plus the correlation', 'About 5.3, which is 1 ÷ (1 − 0.81)', '10, which is 1 ÷ (1 − 0.9)'], answer: 2, why: 'With two features, R² from regressing one on the other is r² = 0.81, so VIF = 1 / 0.19 = 5.26.' },
      { q: 'Which statement about mutual information is true?', options: ['It is bounded between −1 and 1, like correlation', 'It is zero only when the variables are independent', 'It detects linear relationships, but not curved ones', 'It is unaffected by sample size when it is estimated'], answer: 1, why: 'MI is non-negative, has no fixed upper bound, captures any form of dependence, and its estimates on finite samples are noisy.' },
      { q: 'Shuffling a feature in the test set reduces accuracy from 0.84 to 0.84. Training impurity importance for that feature is 0.15. What do you conclude?', options: ['The feature is essential, because an impurity importance of 0.15 is high for one feature out of many', 'The model does not need it to generalise; the impurity score reflects noise or a correlated twin', 'Permutation importance is broken here, because a feature with real importance must lower accuracy', 'Accuracy is the wrong metric, and with AUC the shuffled feature would surely show a large drop'], answer: 1, why: 'A zero drop on held-out data means the model\'s test performance does not depend on the feature. Impurity importance can be inflated by overfitting; also check whether a correlated feature is covering for it.' },
      { q: 'Which is an embedded feature selection method?', options: ['Ranking features by mutual information with the target, then keeping the top ones', 'Recursive feature elimination, which refits a model after removing the weakest feature', 'Lasso (L1) regression, which sets some coefficients to zero while fitting', 'Removing features whose variance is zero or near zero before any model is trained'], answer: 2, why: 'Embedded methods perform selection as part of model training. Mutual information ranking and variance thresholds are filters; RFE is a wrapper.' },
      { q: 'An analyst screens 10,000 features on all 200 rows, keeps the best 50, and reports a cross-validated AUC of 0.91. What is the main concern?', options: ['50 features is too few to describe 10,000 candidates, so the model is underfitting', 'Selection used the labels of every row, test folds included, so the AUC is too high', 'AUC cannot be cross-validated, because each fold has too few positives to rank them', 'Cross-validation should not be stratified with so few rows, which biases the AUC'], answer: 1, why: 'With many features and few rows, chance correlations are plentiful and the leaky procedure picks them. Redo the selection inside each fold.' },
      { q: 'Two near-duplicate features each have permutation importance close to zero. What should you do before dropping both?', options: ['Drop both now, because a near-zero permutation importance proves neither feature is used', 'Permute them together, or drop one and recheck the other: each may cover for the other', 'Switch to impurity importance, which handles correlated features better than permutation', 'Standardise both features first, because unscaled features always get low permutation scores'], answer: 1, why: 'When one copy is shuffled, the model still has the other, so neither looks important alone. Grouped permutation reveals their joint importance.' },
    ],
    practice: { type: 'code',
      prompt: `Build three feature-analysis tools with numpy and scikit-learn.

1. **spearman(x, y)**: the Spearman correlation. Rank each array (1 = smallest), giving **tied values the average of their ranks**, then return the Pearson correlation of the ranks as a float. Do not use scipy; np.argsort and np.corrcoef are enough.
2. **vif(X)**: return a numpy array with the VIF of every column of X: regress column j on all the other columns **plus an intercept** (np.linalg.lstsq or LinearRegression), compute R², and return 1 / (1 − R²).
3. **leaky_and_honest_cv(X, y, k)**: return (leaky, honest), two mean accuracies from 5-fold StratifiedKFold(shuffle=True, random_state=0) with LogisticRegression(max_iter=1000):
   - **leaky**: SelectKBest(f_classif, k=k) fitted on all of X and y, then cross-validate the model on the selected columns;
   - **honest**: cross-validate a Pipeline of SelectKBest(f_classif, k=k) and the model on the full X.

The tests reproduce the lesson's numbers (Spearman 1.0 for y = x³, 0.257 with the outlier) and run the selection leak on pure noise: the leaky score must look impressive and the honest one must be near 50%.`,
      starter: `import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

def spearman(x, y):
    pass

def vif(X):
    pass

def leaky_and_honest_cv(X, y, k):
    pass
`,
      tests: `import numpy as np
from sklearn.linear_model import LinearRegression
assert abs(spearman([1, 2, 3, 4, 5], [1, 8, 27, 64, 125]) - 1.0) < 1e-12
assert abs(spearman([1, 2, 3, 4, 5, 20], [4, 2, 5, 1, 3, 30]) - 0.2571428571) < 1e-6
assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-12
assert abs(spearman([1, 2, 2, 3], [1, 2, 3, 4]) - np.corrcoef([1, 2.5, 2.5, 4], [1, 2, 3, 4])[0, 1]) < 1e-12, 'ties must get the average rank'
rng = np.random.default_rng(5)
a = rng.normal(size=500); b = a + rng.normal(scale=0.3, size=500); c = rng.normal(size=500)
Xv = np.column_stack([a, b, c])
v = vif(Xv)
assert np.asarray(v).shape == (3,)
for j in range(3):
    others = np.delete(Xv, j, axis=1)
    r2 = LinearRegression().fit(others, Xv[:, j]).score(others, Xv[:, j])
    assert abs(v[j] - 1 / (1 - r2)) < 1e-6, (j, v[j])
assert v[0] > 5 and v[1] > 5 and v[2] < 1.1
rng = np.random.default_rng(1)
X = rng.normal(size=(60, 2000))
y = np.r_[np.zeros(30), np.ones(30)].astype(int); rng.shuffle(y)
leaky, honest = leaky_and_honest_cv(X, y, 20)
assert leaky > 0.75, f'leaky score {leaky:.2f}: select on ALL data first, then cross-validate'
assert honest < 0.65, f'honest score {honest:.2f}: selection must happen inside each fold (use a Pipeline)'
print('All tests passed!')
`,
    },
    reading: [
      { title: 'An Introduction to Variable and Feature Selection', by: 'Isabelle Guyon and André Elisseeff (Journal of Machine Learning Research, 2003)', note: 'The classic overview of filter, wrapper and embedded selection, with practical advice.' },
      { title: 'Selection bias in gene extraction on the basis of microarray gene-expression data', by: 'Christophe Ambroise and Geoffrey J. McLachlan (PNAS, 2002)', note: 'Shows how selecting genes outside cross-validation produces badly optimistic error rates.' },
      { title: 'Interpretable Machine Learning', by: 'Christoph Molnar', note: 'Clear chapters on permutation feature importance, its pitfalls with correlated features, and SHAP.' },
      { title: 'scikit-learn User Guide: Feature selection, and Permutation importance vs impurity-based importance', by: 'scikit-learn developers', note: 'Documentation of the tools used here, including an example of impurity bias with random features.' },
    ],
  },
};
