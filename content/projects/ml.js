export default {
  level: "Beginner", roles: ["Data scientist", "Analytics engineer"], skills: ["Leakage detection", "scikit-learn Pipelines", "Cross-validated model comparison", "Cost-based thresholds", "Stakeholder summaries"], trend: "Retention teams in telecoms, subscriptions and banking run churn models every month. The hard parts are leakage, choosing a threshold from business costs and explaining the result to a manager.", tools: ["scikit-learn", "MLflow"],
  id: 'proj-ml', course: 'ml', title: 'Customer churn model for a telecom', domain: 'business', minutes: 150,
  brief: `You are the data scientist on the retention team of a mid-sized mobile and broadband operator. About one customer in four leaves within a quarter, and the head of customer retention, Dana, has a budget for retention offers: a discount or a free upgrade that costs the company about 60 per customer who receives it.

Dana's question is plain: **which customers should get an offer next month?** Offering it to everyone is expensive. Offering it to nobody means losing customers whose remaining margin is worth about 300 each. She wants a model that ranks customers by churn risk, a rule for how far down the ranking to go, and a one-paragraph explanation she can take to the commercial director.

Your deliverable has four parts:

1. A short exploratory summary of the customer base and the main churn signals.
2. A leakage-safe preprocessing and modelling Pipeline, with honest cross-validated comparisons of a baseline, logistic regression and a random forest.
3. A decision threshold chosen from the business costs, not the default 0.5.
4. A stakeholder summary with the expected cost of acting on the model, compared with the two simple alternatives (contact nobody, contact everyone).

You will build it in six graded steps. Each step's code runs after the reference solutions of the previous steps, so you can rely on the functions defined earlier.

*All data in this project are synthetic and all money figures are illustrative.*`,
  data: `There is no file to download. In step 1 you write a generator that simulates 3,000 customers with a seeded numpy random generator, so every run produces exactly the same table. The generating rule is deliberately plausible: month-to-month contracts, short tenure, high monthly charges and many support calls raise the log-odds of churn, two-year contracts lower it, and random noise is added so the outcome is not perfectly predictable.

Columns:

| Column | Meaning |
|---|---|
| customer_id | identifier, C00000 to C02999 (not a feature) |
| tenure | months as a customer, 1 to 72 |
| contract | month-to-month, one-year or two-year |
| monthly_charges | current monthly bill, 18 to 120; about 3% missing (billing-system gaps) |
| support_calls | calls to customer support in the last 90 days |
| exit_survey_sent | 1 if an exit survey was emailed; recorded after a customer gives notice, so it is **target leakage** |
| churn | 1 if the customer left within the following quarter (the target) |

With seed 42 the churn rate is exactly 25%, from 38% on month-to-month contracts down to under 5% on two-year contracts.`,
  steps: [
    { h: 'Step 1: Generate the customer table', md: `Write **make_churn(n=3000, seed=42)** that returns a pandas DataFrame. Use one generator, rng = np.random.default_rng(seed), and make the calls in exactly this order so your data match everyone else's:

1. contract = rng.choice(['month-to-month', 'one-year', 'two-year'], size=n, p=[0.55, 0.25, 0.20])
2. A mean tenure per contract: 14 for month-to-month, 30 for one-year, 45 for two-year (np.select is convenient). Then tenure = clip(round(rng.exponential(mean_tenure)) + 1, 1, 72) as integers.
3. charges = clip(rng.normal(70, 25, size=n), 18, 120), rounded to 2 decimals.
4. calls = rng.poisson(1.2, size=n)
5. The log-odds: logit = −1.8 + 1.2·[month-to-month] − 1.0·[two-year] − 0.035·tenure + 0.02·(charges − 70) + 0.45·calls + rng.normal(0, 0.5, size=n), where [condition] is 1 when true and 0 otherwise.
6. churn = (rng.random(n) < 1 / (1 + exp(−logit))) as integers.
7. exit_survey_sent = 1 where churn is 1 and rng.random(n) < 0.9, else 0.
8. Set charges to NaN where rng.random(n) < 0.03. (The churn rule used the true charges; only the recorded value is missing.)

Return the columns customer_id (formatted as C00000, C00001, ...), tenure, contract, monthly_charges, support_calls, exit_survey_sent, churn, in that order.

Why simulate? You know the true mechanism, so later you can check whether your models recover it. Notice that the effect of each feature is linear in the log-odds: keep that in mind when you compare logistic regression with a random forest in step 4.`,
      starter: `import numpy as np
import pandas as pd

def make_churn(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    # follow the eight steps in order
    pass
`,
      tests: `import numpy as np, pandas as pd
df = make_churn()
assert isinstance(df, pd.DataFrame) and df.shape == (3000, 7)
assert list(df.columns) == ['customer_id', 'tenure', 'contract', 'monthly_charges', 'support_calls', 'exit_survey_sent', 'churn']
assert df['customer_id'].iloc[0] == 'C00000' and df['customer_id'].iloc[-1] == 'C02999'
assert df['tenure'].between(1, 72).all() and df['monthly_charges'].dropna().between(18, 120).all()
assert set(df['contract']) == {'month-to-month', 'one-year', 'two-year'}
assert abs(df['churn'].mean() - 0.25) < 1e-9, df['churn'].mean()
assert df['monthly_charges'].isna().sum() == 92
r = df.groupby('contract')['churn'].mean()
assert r['month-to-month'] > r['one-year'] > r['two-year']
assert df.loc[df.churn == 1, 'tenure'].mean() < df.loc[df.churn == 0, 'tenure'].mean()
assert (df.loc[df.exit_survey_sent == 1, 'churn'] == 1).all()
assert make_churn().equals(df) and not make_churn(seed=1).equals(df)
print('All tests passed!')
`,
    },
    { h: 'Step 2: Exploratory summary', md: `Before modelling, know your data. Write **eda_summary(df)** returning a dict with:

- 'n_rows': number of rows (int)
- 'churn_rate': overall churn rate (float)
- 'churn_by_contract': dict mapping each contract type to its churn rate
- 'missing': dict mapping each column that has missing values to its count (omit columns with none)
- 'tenure_mean_churn' and 'tenure_mean_stay': mean tenure of churners and of non-churners
- 'churn_by_calls': dict mapping support_calls, capped at 4 (so 4 means "4 or more"), to the churn rate in that group, with int keys

Then read your numbers as Dana would. Churners have about half the tenure of customers who stay (12 versus 25 months). Churn rises steadily with support calls, from about 18% with no calls to over 50% with four or more. Month-to-month customers churn at roughly eight times the rate of two-year customers. Each of these is a correlation, not a cause: support calls may signal a network problem, and the fix might be engineering rather than a discount.

Also note that exit_survey_sent has a near-perfect relationship with churn. Ask when it is recorded. It is filled in after a customer gives notice, so at the moment Dana's team would use the model it does not yet exist. That makes it leakage, and step 3 removes it.`,
      starter: `def eda_summary(df):
    pass
`,
      tests: `df = make_churn()
s = eda_summary(df)
assert s['n_rows'] == 3000 and abs(s['churn_rate'] - 0.25) < 1e-9
assert set(s['churn_by_contract']) == {'month-to-month', 'one-year', 'two-year'}
assert abs(s['churn_by_contract']['two-year'] - df.loc[df.contract == 'two-year', 'churn'].mean()) < 1e-12
assert s['missing'] == {'monthly_charges': 92}
assert abs(s['tenure_mean_churn'] - df.loc[df.churn == 1, 'tenure'].mean()) < 1e-9
assert abs(s['tenure_mean_stay'] - df.loc[df.churn == 0, 'tenure'].mean()) < 1e-9
c = s['churn_by_calls']
assert sorted(c) == [0, 1, 2, 3, 4], c
assert abs(c[4] - df.loc[df.support_calls >= 4, 'churn'].mean()) < 1e-12
assert c[0] < c[2] < c[4]
print('All tests passed!')
`,
    },
    { h: 'Step 3: Split and build a leakage-safe preprocessor', md: `Two kinds of leakage threaten this project, and you will close both doors here.

**Target leakage.** Drop exit_survey_sent, and drop customer_id, which is an identifier rather than a property of the customer. (If you want to see the damage, fit a model with exit_survey_sent included: its cross-validated ROC AUC is about 0.98, a number that would vanish the day the model went live.)

**Contamination through preprocessing.** The median used to fill missing charges and the means and standard deviations used for scaling must be learned from training rows only. You guarantee this by putting them inside a ColumnTransformer that later sits inside a Pipeline.

Write:

- **split_data(df)**: X is df without customer_id, exit_survey_sent and churn; y is the churn column as a numpy array. Return train_test_split(X, y, test_size=0.25, stratify=y, random_state=0), that is (X_train, X_test, y_train, y_test). The test set is now locked away until step 6.
- **build_preprocessor()**: an unfitted ColumnTransformer with two parts: 'num', a Pipeline with two named steps, 'impute' (SimpleImputer(strategy='median')) then 'scale' (StandardScaler()), on ['tenure', 'monthly_charges', 'support_calls']; and 'cat', a OneHotEncoder(handle_unknown='ignore') on ['contract'].

Stratifying the split keeps the 25% churn rate in both parts, which matters for stable estimates when one class is a minority.`,
      starter: `from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def split_data(df):
    pass

def build_preprocessor():
    pass
`,
      tests: `import numpy as np
df = make_churn()
X_train, X_test, y_train, y_test = split_data(df)
assert X_train.shape == (2250, 4) and X_test.shape == (750, 4)
assert 'exit_survey_sent' not in X_train.columns and 'customer_id' not in X_train.columns and 'churn' not in X_train.columns
assert abs(y_train.mean() - 0.25) < 0.002 and abs(y_test.mean() - 0.25) < 0.002
pre = build_preprocessor()
Z = pre.fit_transform(X_train)
assert Z.shape == (2250, 6), Z.shape
assert not np.isnan(np.asarray(Z, dtype=float)).any()
imp = pre.named_transformers_['num'].named_steps['impute']
assert abs(imp.statistics_[1] - X_train['monthly_charges'].median()) < 1e-9, 'median must come from training rows'
names = list(pre.get_feature_names_out())
assert not any('exit' in n for n in names)
print('All tests passed!')
`,
    },
    { h: 'Step 4: Baseline, logistic regression and random forest', md: `Compare three models with the same honest procedure: 5-fold stratified cross-validation on the training set only, scored by ROC AUC, with the preprocessor inside every Pipeline so it is refitted on each fold.

Define a module-level splitter **CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)** and write:

- **make_models()**: return a dict of three unfitted Pipelines, each with steps 'prep' (a fresh build_preprocessor()) and 'model':
  - 'baseline': DummyClassifier(strategy='prior'), which predicts the training churn rate for everyone
  - 'logreg': LogisticRegression(max_iter=1000)
  - 'forest': RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=20, random_state=0)
- **compare_models(X_train, y_train)**: return a dict mapping each name to its mean cross-validated ROC AUC.

You should find the baseline at exactly 0.5 (it ranks nobody above anybody), logistic regression near 0.79 and the forest slightly below it. That ordering is not an accident. The data were generated by a rule that is linear in the log-odds, which is exactly logistic regression's assumption, and 2,250 rows are not many for a forest to learn smooth effects from. On real data the forest often wins; the lesson is to let honest validation decide, and to prefer the simpler model when the difference is small.`,
      starter: `from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

CV = None

def make_models():
    pass

def compare_models(X_train, y_train):
    pass
`,
      tests: `from sklearn.pipeline import Pipeline
X_train, X_test, y_train, y_test = split_data(make_churn())
ms = make_models()
assert set(ms) == {'baseline', 'logreg', 'forest'}
assert all(isinstance(m, Pipeline) and [s[0] for s in m.steps] == ['prep', 'model'] for m in ms.values())
assert CV.n_splits == 5
res = compare_models(X_train, y_train)
assert abs(res['baseline'] - 0.5) < 1e-9
assert res['logreg'] > 0.75 and res['forest'] > 0.72, res
assert res['logreg'] > res['baseline'] + 0.2
assert res['logreg'] >= res['forest'] - 0.02, res
print('All tests passed!')
`,
    },
    { h: 'Step 5: Choose the threshold from business costs', md: `A churn probability is not a decision. Dana needs a rule: send an offer when the predicted probability is at least t. Use this simple cost model, agreed with finance:

- **False negative** (a churner gets no offer and leaves): cost C_FN = 300, the margin lost.
- **False positive** (a loyal customer gets an offer they did not need): cost C_FP = 60, the price of the offer.
- **True positive** (a churner gets an offer and stays): cost 60, because the offer is paid for whoever receives it. True negatives cost 0. (This assumes the offer always saves a churner; a stretch goal relaxes it.)

So every flagged customer costs 60, and every churner we miss costs 300.

For calibrated probabilities, sending an offer costs 60 for sure, while not sending costs 300 with probability p. Send it when p × C_FN > C_FP, that is when p > C_FP / C_FN = 60 / 300 = 0.20. Far below 0.5, because missing a churner is five times as costly as an offer. In practice you pick t empirically.

The threshold is a hyperparameter, so it must not be tuned on the test set. Instead use **out-of-fold** probabilities: cross_val_predict gives each training row a probability from a model that never saw it.

Write, with module-level constants **C_FN = 300** and **C_FP = 60**:

- **oof_proba(model, X, y)**: cross_val_predict(model, X, y, cv=CV, method='predict_proba')[:, 1]
- **expected_cost(y, proba, t, c_fn=C_FN, c_fp=C_FP)**: total cost, as a float, of flagging rows with proba ≥ t: C_FP for every flagged row plus C_FN for every churner not flagged
- **best_threshold(y, proba, c_fn=C_FN, c_fp=C_FP)**: try t in np.round(np.arange(0.01, 1.0, 0.01), 2) and return (best_t, best_cost) as floats, breaking ties toward the smaller t

On the training data the cost-optimal threshold for logistic regression comes out at 0.20, exactly the theoretical value, and it costs about 30% less than the default 0.5 rule.`,
      starter: `import numpy as np
from sklearn.model_selection import cross_val_predict

C_FN, C_FP = 300, 60

def oof_proba(model, X, y):
    pass

def expected_cost(y, proba, t, c_fn=C_FN, c_fp=C_FP):
    pass

def best_threshold(y, proba, c_fn=C_FN, c_fp=C_FP):
    pass
`,
      tests: `import numpy as np
y = np.array([1, 0, 1, 0, 0]); p = np.array([0.9, 0.4, 0.2, 0.1, 0.6])
assert expected_cost(y, p, 0.5) == 300 * 1 + 60 * 2, 'two flagged rows cost 60 each, one missed churner costs 300'
assert expected_cost(y, p, 0.15) == 60 * 4
assert expected_cost(y, p, 0.05) == 60 * 5
assert expected_cost(y, p, 0.15, c_fn=10, c_fp=1) == 4
X_train, X_test, y_train, y_test = split_data(make_churn())
p = oof_proba(make_models()['logreg'], X_train, y_train)
assert p.shape == (2250,) and 0.2 < p.mean() < 0.3
t, c = best_threshold(y_train, p)
ts = np.round(np.arange(0.01, 1.0, 0.01), 2)
brute = [expected_cost(y_train, p, x) for x in ts]
assert c == min(brute) and t == float(ts[int(np.argmin(brute))])
assert 0.08 <= t <= 0.3, t
assert c < 0.8 * expected_cost(y_train, p, 0.5)
print('All tests passed!')
`,
    },
    { h: 'Step 6: Final evaluation and stakeholder summary', md: `Now, and only now, open the test set. Write **final_report(X_train, X_test, y_train, y_test)** that:

1. Takes the logistic regression Pipeline from make_models().
2. Chooses the threshold t with best_threshold on out-of-fold training probabilities.
3. Fits the Pipeline on all training rows and predicts probabilities for the test rows.
4. Returns a dict with: 'test_auc', 'threshold', 'flag_rate' (share of test customers flagged), 'recall' (share of test churners flagged), 'test_cost' (expected_cost at t), 'cost_no_model' (C_FN × number of test churners), 'cost_contact_all' (C_FP × number of test customers, since everyone gets an offer), 'saving_vs_best_simple' (the cheaper of those two minus test_cost), and 'summary'.

The **summary** is a string of 60 to 200 words written for Dana, not for a data scientist. It must state the threshold to two decimals, and it should say in plain words what the model does, how many customers it would contact, what share of churners it catches, the expected cost compared with the two simple strategies, the main risk signals, and the caveats. Avoid jargon such as "AUC" unless you explain it, or put it in brackets.

Expect a test ROC AUC around 0.82 and a cost roughly 30% below contacting everyone, the cheaper of the two simple strategies. The threshold flags a large share of customers because offers are cheap relative to lost margin; if the offer cost rose to 150, the optimal threshold would rise and the model would target far fewer people. Saying this in the summary shows Dana that the rule follows from her numbers, and that it should be revisited when they change.`,
      starter: `from sklearn.metrics import roc_auc_score

def final_report(X_train, X_test, y_train, y_test):
    pass
`,
      tests: `import numpy as np
X_train, X_test, y_train, y_test = split_data(make_churn())
r = final_report(X_train, X_test, y_train, y_test)
for k in ['test_auc', 'threshold', 'flag_rate', 'recall', 'test_cost', 'cost_no_model', 'cost_contact_all', 'saving_vs_best_simple', 'summary']:
    assert k in r, k
assert r['test_auc'] > 0.78
assert 0.08 <= r['threshold'] <= 0.3
assert r['cost_no_model'] == 300 * y_test.sum() and r['cost_contact_all'] == 60 * len(y_test)
assert r['test_cost'] < min(r['cost_no_model'], r['cost_contact_all'])
assert abs(r['saving_vs_best_simple'] - (min(r['cost_no_model'], r['cost_contact_all']) - r['test_cost'])) < 1e-6
assert 0 < r['flag_rate'] < 1 and r['recall'] > 0.7
n = len(r['summary'].split())
assert 60 <= n <= 200, n
assert f"{r['threshold']:.2f}" in r['summary']
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'States the business question, the decision the model supports and the cost assumptions before any modelling.',
    'Identifies exit_survey_sent as target leakage with a timing argument, and keeps all fitted preprocessing inside the Pipeline.',
    'Compares against a baseline with cross-validation on the training set only, and reports the spread across folds, not only the mean.',
    'Chooses the threshold on out-of-fold training predictions, relates it to the theoretical C_FP / C_FN, and touches the test set once.',
    'Reports expected cost against both simple strategies (contact nobody, contact everyone) in money, not only in model metrics.',
    'Writes a plain-language summary that names the main risk signals as associations, not causes, and states caveats: synthetic data, the assumption that offers always work, and the need for a controlled pilot.',
  ],
  stretch: [
    'Relax the cost model: assume an offer retains only 40% of true churners, so a true positive costs 60 + 0.6 × 300. Re-derive the optimal threshold and see how the targeting changes.',
    'Plot a calibration curve for the out-of-fold probabilities of both models. Wrap the random forest in CalibratedClassifierCV and check whether its cost-optimal threshold moves closer to 0.20.',
    'Add an interaction or spline term for tenure and test whether cross-validated log-loss improves; then add HistGradientBoostingClassifier to the comparison.',
    'Design the pilot: a randomised experiment where half of the flagged customers receive the offer, with the sample size needed to detect a 5-point drop in churn among them.',
  ],
};
