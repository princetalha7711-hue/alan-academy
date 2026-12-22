export default {
  id: 'proj-credit-scorecard', course: 'ml', title: 'Explainable credit-risk scorecard for a retail bank',
  domain: 'finance', level: 'Intermediate', minutes: 150,
  roles: ['Credit risk analyst', 'Data scientist', 'Model validation analyst'],
  skills: ['Quantile binning and weight of evidence', 'Information value for feature screening', 'Logistic regression scorecards with points scaling', 'AUC, Gini and KS for rank-ordering power', 'Calibration tables and Brier score', 'Permutation importance', 'Adverse-action reason codes', 'Group fairness checks on approval decisions'],
  trend: `Lenders still run points-based logistic scorecards for application decisions because a reviewer, a regulator and a declined customer can all follow the arithmetic. Rules on consumer credit, such as US adverse-action notice requirements and the EU AI Act's treatment of creditworthiness assessment as high-risk, push banks towards models that can explain each decision and be checked for unequal outcomes.`,
  brief: `You are a data scientist in the retail credit team of a mid-sized bank. Priya, the head of credit risk, is replacing a ten-year-old personal-loan scorecard. Her model-risk committee has three conditions: the new score must rank applicants at least as well as the old one, every declined applicant must receive the main reasons for the decision in plain words, and the team must show it has checked approval rates across a protected group that the model is not allowed to use.

Priya wants a **scorecard**, not a black box: each attribute falls into a bin, each bin is worth points, and the points add up to a score where higher means safer.

Your deliverable, built in six graded steps:

1. A reproducible applicant table and a stratified development/validation split.
2. Weight-of-evidence (WoE) binning for every feature, with information value (IV).
3. A logistic regression on WoE features, converted into scorecard points.
4. A validation pack: AUC, Gini, KS, Brier score and a calibration table.
5. Permutation importance and adverse-action reason codes for declined applicants.
6. An approval cutoff and a fairness report across groups.

Each step can call the functions from earlier steps. *The data are synthetic and every figure is illustrative.*`,
  data: `In step 1 you write make_applicants(n=5000, seed=7), which simulates loan applicants from one seeded numpy generator. Columns: applicant_id; credit_history_months (6 to 360); income (lognormal, rounded to 100); debt_to_income (0.02 to 0.9); months_at_job (exponential, mean 48); late_payments_12m (Poisson, mean 0.6); utilisation (share of existing credit limits in use, beta distributed); group (A or B, a stand-in for a protected characteristic, never a model input); and default (1 if the loan went 90 days past due within 12 months). Group B has lower average income, so income can carry part of a group difference into the score. With seed 7 the default rate is 17.3%.`,
  steps: [
    { h: 'Step 1: Generate applicants and split them', md: `The setup gives you the imports and the list **FEATURES**. Write **make_applicants(n=5000, seed=7)**. Use rng = np.random.default_rng(seed) and draw in this order:

1. group = rng.choice(['A', 'B'], size=n, p=[0.7, 0.3])
2. history = rng.integers(6, 361, size=n)
3. income = np.round(rng.lognormal(10.6 − 0.25·[group is B], 0.45, size=n), −2)
4. dti = clip(rng.normal(0.35, 0.12, size=n), 0.02, 0.9), rounded to 3 decimals
5. months = np.round(rng.exponential(48, size=n)) as integers
6. late = rng.poisson(0.6, size=n)
7. util = rng.beta(2, 3, size=n), rounded to 3 decimals
8. logit = −2.3 − 0.003(history − 180) − 0.9(ln income − 10.6) + 3.0(dti − 0.35) − 0.008(months − 48) + 0.55·late + 2.2(util − 0.4)
9. default = (rng.random(n) < sigmoid(logit)) as integers

Return applicant_id (A00000, ...), credit_history_months, income, debt_to_income, months_at_job, late_payments_12m, utilisation, group, default.

Then write **split_applicants(df)** returning train_test_split(df, test_size=0.3, stratify=df['default'], random_state=0). Banks call these the *development* and *validation* samples.

A real scorecard would validate out of time (applications from a later quarter), because the committee cares whether the score holds up on future customers. A reviewer will also ask how "default" was defined: 90 days past due within 12 months is common, and it must be fixed before any modelling.`,
      setup: `import math
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.inspection import permutation_importance
FEATURES = ['credit_history_months', 'income', 'debt_to_income', 'months_at_job', 'late_payments_12m', 'utilisation']
`,
      starter: `def make_applicants(n=5000, seed=7):
    rng = np.random.default_rng(seed)
    # draw the nine quantities in order, then build the DataFrame
    pass

def split_applicants(df):
    pass
`,
      tests: `df = make_applicants()
assert df.shape == (5000, 9)
assert list(df.columns) == ['applicant_id'] + FEATURES + ['group', 'default']
assert df['applicant_id'].iloc[-1] == 'A04999'
assert int(df['default'].sum()) == 867, df['default'].sum()
assert df['credit_history_months'].between(6, 360).all() and df['debt_to_income'].between(0.02, 0.9).all()
assert df.groupby('group')['income'].median()['B'] < df.groupby('group')['income'].median()['A']
assert df.loc[df.late_payments_12m >= 2, 'default'].mean() > df.loc[df.late_payments_12m == 0, 'default'].mean()
tr, te = split_applicants(df)
assert len(tr) == 3500 and len(te) == 1500
assert abs(tr['default'].mean() - te['default'].mean()) < 0.002
assert make_applicants().equals(df)
print('All tests passed!')
`,
    },
    { h: 'Step 2: Weight of evidence and information value', md: `Replace each raw value with its bin's **weight of evidence**:

WoE = ln(share of all goods in the bin ÷ share of all bads in the bin)

A positive WoE means the bin holds relatively more good payers, so lower risk. Worked by hand: if a bin holds 300 of 2,900 goods (10.3%) and 90 of 600 bads (15%), WoE = ln(0.103 / 0.15) = −0.37, a riskier-than-average bin. **Information value** sums (share of goods − share of bads) × WoE over the bins; it measures how well one feature separates goods from bads on its own. Practitioners treat IV below 0.02 as useless and above 0.5 as suspiciously strong (check for leakage).

Write:

- **fit_bins(x, y, q=5)**: edges are np.unique(np.quantile(x, np.linspace(0, 1, q + 1)))[1:-1], the inner cut points. Bin with np.digitize(x, edges), so values below the first edge go to bin 0 and values beyond the training range fall into the end bins. Count bads and goods per bin, add 0.5 to every count (so an empty bin cannot produce log of zero), and compute shares, WoE and IV. Return a dict with 'edges', 'woe' (array), 'iv' (float) and 'bad_rate' (array, unsmoothed).
- **fit_woe(X, y, cols=FEATURES, q=5)**: a dict mapping each column to its fit_bins result.
- **transform_woe(X, maps)**: a DataFrame, same index as X, with each column replaced by its bin's WoE.

Fit on the development sample only. In review, a senior analyst checks that bins came from training rows, that bad rates move in a defensible direction across bins (non-monotonic income bins are hard to explain to a regulator), and that every bin has enough bads to be stable. Tools such as optbinning enforce monotonic bins; equal-frequency bins keep this code short.`,
      starter: `def fit_bins(x, y, q=5):
    pass

def fit_woe(X, y, cols=FEATURES, q=5):
    pass

def transform_woe(X, maps):
    pass
`,
      tests: `import numpy as np
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10.]); y = np.array([1, 1, 1, 0, 0, 0, 1, 0, 0, 0])
m = fit_bins(x, y, q=2)
assert np.allclose(m['edges'], [5.5]) and np.allclose(m['bad_rate'], [0.6, 0.2])
dg = np.array([2.5, 4.5]) / 7; db = np.array([3.5, 1.5]) / 5
assert np.allclose(m['woe'], np.log(dg / db)) and abs(m['iv'] - np.sum((dg - db) * np.log(dg / db))) < 1e-12
tr, te = split_applicants(make_applicants())
maps = fit_woe(tr, tr['default'])
assert set(maps) == set(FEATURES)
assert all(0.02 < maps[c]['iv'] < 0.5 for c in FEATURES), {c: maps[c]['iv'] for c in FEATURES}
assert maps['income']['woe'][-1] > maps['income']['woe'][0]
assert maps['utilisation']['woe'][-1] < maps['utilisation']['woe'][0]
W = transform_woe(te, maps)
assert W.shape == (1500, 6) and (W.index == te.index).all()
assert set(np.round(W['income'], 9)) <= set(np.round(maps['income']['woe'], 9))
print('All tests passed!')
`,
    },
    { h: 'Step 3: From logistic regression to scorecard points', md: `Fit a logistic regression for P(default) on the WoE columns. Because WoE points towards "good", every coefficient should be negative; a positive one usually signals two strongly correlated features, and a validator will ask you to drop one.

Banks then rescale the log-odds into points. The usual convention fixes a base score at given odds and the **points to double the odds (PDO)**. Here 600 points means good:bad odds of 50:1, and every 20 points doubles the odds:

- factor = PDO / ln 2 ≈ 28.85
- offset = 600 − factor × ln 50 ≈ 487.1
- score = offset − factor × (b0 + Σ b_j × WoE_j)

Spread the intercept b0 evenly across the k features, so the points of bin i of feature j are offset/k − factor × (b_j × WoE_ji + b0/k). The score is then just the sum of one bin's points per feature, which is what gets printed in the credit policy manual.

Write, with constants **PDO = 20, BASE_SCORE = 600, BASE_ODDS = 50, FACTOR, OFFSET**:

- **fit_scorecard_model(W, y)**: LogisticRegression(C=1e6, max_iter=1000) fitted on W. The large C switches regularisation practically off, so the coefficients map directly to points.
- **build_scorecard(model, maps)**: a DataFrame with one row per feature and bin and columns feature, bin, lower, upper, woe, points (lower is −inf for bin 0, upper is inf for the last bin).
- **points_table(X, maps, card)**: per-applicant points for each feature (columns = features).
- **score_applicants(X, maps, card)**: the row sums as a numpy array.

The test checks that your score equals offset − factor × the model's decision function: points and probability of default carry the same information.`,
      starter: `PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50
FACTOR = None
OFFSET = None

def fit_scorecard_model(W, y):
    pass

def build_scorecard(model, maps):
    pass

def points_table(X, maps, card):
    pass

def score_applicants(X, maps, card):
    pass
`,
      tests: `import numpy as np, math
assert abs(FACTOR - 20 / math.log(2)) < 1e-9 and abs(OFFSET - 487.1228762045055) < 1e-6
tr, te = split_applicants(make_applicants())
maps = fit_woe(tr, tr['default'])
Wtr, Wte = transform_woe(tr, maps), transform_woe(te, maps)
mdl = fit_scorecard_model(Wtr, tr['default'])
assert (mdl.coef_ < 0).all(), mdl.coef_
card = build_scorecard(mdl, maps)
assert list(card.columns) == ['feature', 'bin', 'lower', 'upper', 'woe', 'points']
assert len(card) == sum(len(m['woe']) for m in maps.values())
s = score_applicants(te, maps, card)
assert np.allclose(s, OFFSET - FACTOR * mdl.decision_function(Wte), atol=1e-6)
assert 440 < s.min() and s.max() < 680, (s.min(), s.max())
q = np.quantile(s, [0.2, 0.8])
y = te['default'].to_numpy()
assert y[s <= q[0]].mean() > 2 * y[s >= q[1]].mean()
print('All tests passed!')
`,
    },
    { h: 'Step 4: The validation pack', md: `Model validators ask two separate questions. Does the score **rank** applicants well, and are the **probabilities** right? A model can rank perfectly and still be off by a factor of two in its probabilities, which matters because the bank prices loans and sets provisions from them.

Ranking metrics:

- **AUC**: the probability that a randomly chosen defaulter gets a higher predicted PD than a randomly chosen good payer.
- **Gini** = 2 × AUC − 1. Same information on a 0 to 1 scale; credit teams usually quote this one.
- **KS**: the largest vertical gap between the cumulative distributions of goods and bads, which equals the maximum of TPR − FPR over the ROC curve.

Probability metrics:

- **Brier score**: the mean squared difference between predicted PD and the 0/1 outcome. Lower is better.
- **Calibration table**: sort applicants into ten equal-size groups by predicted PD and compare the mean PD with the observed default rate in each.

Write **ks_statistic(y, p)** with roc_curve, and **validate(y, p)** returning a dict with 'auc', 'gini', 'ks', 'brier' and 'calibration', a DataFrame with columns decile (0 to 9), n, mean_pd, obs_rate. Build deciles with pd.qcut(p_series.rank(method='first'), 10, labels=False), so ties cannot make the groups unequal.

Expect a Gini near 0.43 and KS near 0.32 on the validation sample. A reviewer reads the calibration table row by row: observed rates should rise with predicted PD and no decile should be far off. If calibration drifts later, the usual fix is to recalibrate the intercept, not rebuild the scorecard.`,
      starter: `def ks_statistic(y, p):
    pass

def validate(y, p):
    pass
`,
      tests: `import numpy as np
y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.35, 0.8])
assert abs(ks_statistic(y, p) - 0.5) < 1e-12
tr, te = split_applicants(make_applicants())
maps = fit_woe(tr, tr['default'])
mdl = fit_scorecard_model(transform_woe(tr, maps), tr['default'])
p = mdl.predict_proba(transform_woe(te, maps))[:, 1]
v = validate(te['default'], p)
assert abs(v['gini'] - (2 * v['auc'] - 1)) < 1e-12
assert 0.66 < v['auc'] < 0.77 and 0.25 < v['ks'] < 0.4, v
assert abs(v['brier'] - np.mean((p - te['default'].to_numpy()) ** 2)) < 1e-12
cal = v['calibration']
assert list(cal.columns) == ['decile', 'n', 'mean_pd', 'obs_rate'] and len(cal) == 10 and (cal['n'] == 150).all()
assert cal['mean_pd'].is_monotonic_increasing
assert cal['obs_rate'].iloc[-1] > 3 * cal['obs_rate'].iloc[0]
assert (cal['mean_pd'] - cal['obs_rate']).abs().max() < 0.08
print('All tests passed!')
`,
    },
    { h: 'Step 5: Importance and adverse-action reasons', md: `Two kinds of explanation are needed. **Global**: which features drive the score across the portfolio? **Local**: why was *this* applicant declined?

For the global view use permutation importance: shuffle one WoE column at a time and measure how much validation AUC drops. It is model-agnostic and measured on held-out data.

For the local view, scorecards have a standard method. For each feature, compare the applicant's points with the **maximum** points available for that feature. The features with the largest shortfall are the principal reasons for a low score. These become the reason statements in the decline letter, which in many jurisdictions the lender must send.

Write:

- **REASONS**: a dict mapping each feature to a customer-facing sentence (the tests only need a non-empty string per feature).
- **feature_importance(model, W, y, seed=0)**: permutation_importance with scoring='roc_auc', n_repeats=5, random_state=seed; return a pandas Series of mean importances indexed by feature, sorted descending.
- **reason_codes(points_row, card, k=3)**: points_row is one row of points_table. Return the REASONS text of the k features with the largest shortfall (use a stable sort), skipping features with no shortfall.

In review, check that reasons are specific and truthful: "income insufficient for amount of credit requested" is acceptable, "internal score too low" is not. Also check that no reason refers to a protected characteristic, and that reasons are stable: two applicants with the same bins must get the same reasons. For complex models SHAP values are common; for a scorecard the shortfall method is exact and easy to audit.`,
      starter: `REASONS = {}

def feature_importance(model, W, y, seed=0):
    pass

def reason_codes(points_row, card, k=3):
    pass
`,
      tests: `import numpy as np, pandas as pd
assert set(REASONS) == set(FEATURES) and all(isinstance(v, str) and v for v in REASONS.values())
tr, te = split_applicants(make_applicants())
maps = fit_woe(tr, tr['default'])
Wtr, Wte = transform_woe(tr, maps), transform_woe(te, maps)
mdl = fit_scorecard_model(Wtr, tr['default'])
card = build_scorecard(mdl, maps)
fi = feature_importance(mdl, Wte, te['default'])
assert isinstance(fi, pd.Series) and set(fi.index) == set(FEATURES) and fi.is_monotonic_decreasing
assert (fi > 0).all() and fi.iloc[0] > 0.02
pts = points_table(te, maps, card)
worst = pts.loc[pts.sum(axis=1).idxmin()]
rc = reason_codes(worst, card)
best = card.groupby('feature')['points'].max()
expect = (best[worst.index] - worst).sort_values(ascending=False, kind='stable').index[:3]
assert rc == [REASONS[f] for f in expect], rc
top = pts.loc[pts.sum(axis=1).idxmax()]
assert len(reason_codes(top, card)) <= 3
perfect = best[pts.columns]
assert reason_codes(perfect, card) == []
print('All tests passed!')
`,
    },
    { h: 'Step 6: Cutoff and fairness report', md: `Priya's risk appetite is to approve 75% of applicants. Set the cutoff on the development sample's scores, then apply it to the validation sample and check outcomes by group. The model never saw the group column, but that does not make it fair: income differs between groups, so a score built on income can still approve one group less often.

Write:

- **choose_cutoff(train_scores, approve_rate=0.75)**: the score at the (1 − approve_rate) quantile.
- **fairness_report(scores, y, group, cutoff)**: approve when score ≥ cutoff. Return a dict with:
  - 'table': a DataFrame indexed by group (sorted) with n, approval_rate, default_rate_approved (default rate among approved) and good_approval_rate (approval rate among applicants who did not default)
  - 'air': the **adverse impact ratio**, lowest group approval rate ÷ highest
  - 'eo_gap': the largest minus smallest good_approval_rate (an equal-opportunity gap: are equally creditworthy people approved at the same rate?)
  - 'flag': True when air < 0.8

The 0.8 line is the "four-fifths rule" borrowed from US employment guidance; lenders use it as a screening signal that prompts a closer look, not as a legal safe harbour. You should see group B approved less often (about 69% against 76%) with an AIR near 0.91, so no flag, and a gap of about 5 points in approval among good payers. A senior reviewer would not stop at "no flag": is income doing legitimate work or acting as a proxy, does a less discriminatory model with similar Gini exist, and are default rates among approved applicants similar across groups? Here they are not, which shows that no single fairness metric settles the question.

Write up for Priya: Gini and KS, the calibration verdict, the top drivers, example decline reasons, and the fairness numbers with their limits.`,
      starter: `def choose_cutoff(train_scores, approve_rate=0.75):
    pass

def fairness_report(scores, y, group, cutoff):
    pass
`,
      tests: `import numpy as np
s = np.array([500, 520, 540, 560, 580, 600.]); y = np.array([1, 0, 0, 0, 1, 0]); g = np.array(['A', 'A', 'A', 'B', 'B', 'B'])
r = fairness_report(s, y, g, 530)
assert abs(r['table'].loc['A', 'approval_rate'] - 1 / 3) < 1e-12 and r['table'].loc['B', 'approval_rate'] == 1.0
assert abs(r['air'] - 1 / 3) < 1e-12 and bool(r['flag']) is True
assert abs(r['eo_gap'] - 0.5) < 1e-12 and r['table'].loc['B', 'default_rate_approved'] == 1 / 3
tr, te = split_applicants(make_applicants())
maps = fit_woe(tr, tr['default'])
mdl = fit_scorecard_model(transform_woe(tr, maps), tr['default'])
card = build_scorecard(mdl, maps)
cut = choose_cutoff(score_applicants(tr, maps, card))
assert abs((score_applicants(tr, maps, card) >= cut).mean() - 0.75) < 0.002
rep = fairness_report(score_applicants(te, maps, card), te['default'], te['group'], cut)
t = rep['table']
assert list(t.index) == ['A', 'B'] and t['n'].sum() == 1500
assert t.loc['B', 'approval_rate'] < t.loc['A', 'approval_rate']
assert 0.8 < rep['air'] < 0.98 and rep['flag'] is False, rep['air']
assert 0 < rep['eo_gap'] < 0.15
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Defines default (90 days past due within 12 months) and the sample design before modelling, and explains why an out-of-time sample would be stronger.',
    'Shows the WoE and IV table for each feature, comments on monotonicity and bin stability, and justifies any feature dropped.',
    'Presents the scorecard in points with the PDO convention stated, and demonstrates that points and probability of default are interchangeable.',
    'Reports Gini, KS, Brier score and the calibration table on the validation sample only, with a clear verdict on rank-ordering and calibration.',
    'Gives example decline reasons that are specific, truthful and free of protected characteristics.',
    'Reports approval rates, AIR and the equal-opportunity gap by group, names income as a possible proxy, and states the limits of the analysis (synthetic data, one protected attribute, no reject inference).',
  ],
  stretch: [
    'Replace equal-frequency bins with monotonic optimal binning (the optbinning library does this) and compare IV and validation Gini.',
    'Add reject inference: the bank only observes outcomes for approved applicants. Simulate a past approval policy, train only on approved rows, and measure how biased the scorecard becomes on the full population.',
    'Search for a less discriminatory alternative: drop or cap income, refit, and plot validation Gini against AIR for each variant, as Fairlearn-style trade-off analysis does.',
    'Production version: register the scorecard and its validation pack in MLflow, compute monthly population stability index on the score, and generate decline letters from the reason codes in the loan-origination system.',
  ],
  tools: ['scikit-learn', 'optbinning', 'Fairlearn', 'SHAP', 'MLflow', 'SAS'],
};
