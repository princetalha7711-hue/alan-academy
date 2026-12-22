export default {
  id: 'proj-uplift-modelling', course: 'ds', title: 'Uplift modelling: who should get the coupon?', domain: 'retail',
  level: 'Advanced', minutes: 150,
  roles: ['Data scientist', 'Marketing scientist', 'Decision scientist'],
  skills: ['Reading a randomised campaign and checking balance', 'Explaining why response models mis-target', 'T-learner uplift models with gradient boosting', 'Uplift by decile and the Qini curve', 'Budget-constrained targeting with a break-even rule', 'Communicating incremental impact to marketing'],
  trend: `Retailers, telecoms, banks and app companies use uplift (incremental response) models to decide who receives a discount, a retention call or a push notification, because paying for customers who would have acted anyway wastes budget. The approach rests on randomised campaigns with a control group, and meta-learners such as the T-learner are a common first model. Open-source libraries for uplift modelling and causal machine learning have made it a routine part of marketing data science.`,
  brief: `You are a data scientist at an online fashion retailer. Every month the CRM team emails a coupon worth 1 unit of cost to customers, and a converted order is worth about 30 in margin. Until now they have sent coupons to the customers a model says are **most likely to buy**. Amara, the CRM lead, suspects many of those customers would have bought anyway.

Last month the team did something useful: they ran the campaign as a **randomised experiment** on 20,000 customers, giving the coupon to a random half. Amara's question is: **next month, with a budget for only a few thousand coupons, whom should we send them to?**

That question is causal. You do not want P(buy), you want the **uplift**: P(buy | coupon) − P(buy | no coupon) for each customer. Marketers sort customers into four types: *persuadables* (buy only with the coupon), *sure things* (buy anyway), *lost causes* (never buy), and *sleeping dogs* (buy less when contacted). Only persuadables are worth a coupon.

Your deliverable is a targeting plan with its expected incremental orders and profit, compared with the current response-model approach. Six graded steps follow, each building on the last.

*Data and money figures are synthetic and illustrative. Because the data are simulated, a hidden column holds each customer's true uplift, which you use only for checking; real data never has it.*`,
  data: `The step 1 setup defines **make_campaign(n=20000, seed=3)**, the list **FEATURES** and the table **DF**. Features: recency_days (days since last order), visits_30d, past_orders, promo_share (share of past orders bought on promotion) and recent_complaint (1 if the customer complained recently, about 9% of customers). treated is the random coupon assignment and bought is the outcome. The baseline purchase probability rises with past orders and visits and falls with recency. The coupon helps most for promotion-sensitive customers with a low baseline, helps little for customers who buy anyway, and lowers purchases for recent complainers. true_uplift is the simulator's P(buy | coupon) − P(buy | no coupon).`,
  steps: [
    { h: 'Step 1: Read the experiment and split the data', md: `Start with the average effect, which the randomisation lets you estimate without any model.

Write **campaign_summary(df)** returning a dict with 'rate_treated', 'rate_control', 'ate' (the difference), 'ci' (a 95% interval for it, using the unpooled standard error and 1.96) and 'smd', a dict mapping each feature in FEATURES to its **standardised mean difference** between arms: (mean_t − mean_c) / √((var_t + var_c) / 2), with pandas' default sample variance.

The SMD is the standard balance check. Randomisation should make every |SMD| tiny; many teams flag anything above 0.1. Here they are all below 0.02, so the arms are comparable.

Then write **split(df)**: train_test_split(df, test_size=0.5, stratify=df['treated'], random_state=0), returning (train, test). Models are fitted on train; every evaluation uses test, which plays the role of next month's customers.

You should see 31.5% buying with the coupon and 20.8% without: an average uplift of about 10.7 points. Averages hide the story, though. A senior reviewer's first question is "for whom?", because a positive average is compatible with the coupon hurting some customers.`,
      setup: `import numpy as np, pandas as pd
FEATURES = ['recency_days', 'visits_30d', 'past_orders', 'promo_share', 'recent_complaint']
def make_campaign(n=20000, seed=3):
    rng = np.random.default_rng(seed)
    recency = rng.integers(1, 366, size=n)
    visits = rng.poisson(3, size=n)
    past = rng.poisson(2.5, size=n)
    promo = rng.beta(2, 3, size=n).round(3)
    complaint = (rng.random(n) < 0.02 + 0.03 * past).astype(int)
    base = -2.5 + 0.45 * past + 0.20 * visits - 0.004 * recency
    p0 = 1 / (1 + np.exp(-base))
    tau = 0.45 * promo * (1 - p0) ** 2 * (1 - complaint) - 0.10 * complaint
    p1 = np.clip(p0 + tau, 0, 1)
    treated = (rng.random(n) < 0.5).astype(int)
    u = rng.random(n)
    bought = np.where(treated == 1, u < p1, u < p0).astype(int)
    return pd.DataFrame({'recency_days': recency, 'visits_30d': visits, 'past_orders': past,
                         'promo_share': promo, 'recent_complaint': complaint,
                         'treated': treated, 'bought': bought, 'true_uplift': (p1 - p0).round(5)})
DF = make_campaign()
`,
      starter: `import math
from sklearn.model_selection import train_test_split

def campaign_summary(df):
    pass

def split(df):
    pass
`,
      tests: `s = campaign_summary(DF)
assert abs(s['rate_treated'] - 0.314987) < 1e-5 and abs(s['rate_control'] - 0.207681) < 1e-5
assert abs(s['ate'] - 0.107307) < 1e-5
assert abs(s['ci'][0] - 0.09522) < 1e-4 and abs(s['ci'][1] - 0.11940) < 1e-4, s['ci']
assert set(s['smd']) == set(FEATURES) and max(abs(v) for v in s['smd'].values()) < 0.02
assert abs(s['smd']['past_orders'] - 0.016082) < 1e-4
train, test = split(DF)
assert len(train) == len(test) == 10000 and abs(test.treated.mean() - DF.treated.mean()) < 1e-3
print('All tests passed!')
`,
    },
    { h: 'Step 2: Why the response model targets the wrong people', md: `Reproduce what the CRM team does today: a **response model**, trained on customers who received the coupon, predicting whether they bought.

Write:

- **make_clf()**: HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.1, random_state=0). You will reuse it for every model so comparisons are fair.
- **response_scores(train, test)**: fit make_clf() on the treated rows of train (X = train[FEATURES], y = bought) and return predicted P(buy) for every row of test.
- **top_share_true_uplift(test, score, share=0.2)**: the mean true_uplift among the top share of test rows ranked by score (use np.argsort(-score, kind='stable') and round(len(test) × share) rows).

The top 20% by response score have an average true uplift of about 0.10, barely above the 0.097 you would get by picking customers at random. The model is good at its job, predicting purchase, but that is the wrong job. The customers most likely to buy are mostly sure things: frequent buyers who would have ordered without the coupon. It also ranks some recent complainers highly, because complaints are more common among frequent buyers, and for them the coupon backfires.

The general lesson is worth saying in an interview: **a model of the outcome is not a model of the effect of an action on the outcome.** A senior reviewer will ask any targeting model "would these people have done it anyway?"`,
      starter: `from sklearn.ensemble import HistGradientBoostingClassifier

def make_clf():
    pass

def response_scores(train, test):
    pass

def top_share_true_uplift(test, score, share=0.2):
    pass
`,
      tests: `import numpy as np
train, test = split(DF)
r = response_scores(train, test)
assert r.shape == (10000,) and 0 <= r.min() and r.max() <= 1
from sklearn.metrics import roc_auc_score
tt = test[test.treated == 1]
assert roc_auc_score(tt.bought, r[test.treated.values == 1]) > 0.62
top = top_share_true_uplift(test, r)
assert top < 0.115, top
assert abs(top_share_true_uplift(test, test['true_uplift'].values, 1.0) - test['true_uplift'].mean()) < 1e-12
assert abs(top_share_true_uplift(test, np.arange(10000.), 0.1) - test['true_uplift'].values[-1000:].mean()) < 1e-12
print('All tests passed!')
`,
    },
    { h: 'Step 3: A T-learner for uplift', md: `The simplest uplift model is the **T-learner** ("two models"). Fit one classifier on treated customers, μ₁(x) ≈ P(buy | x, coupon), and another on control customers, μ₀(x) ≈ P(buy | x, no coupon). The predicted uplift for a customer is

τ̂(x) = μ₁(x) − μ₀(x)

This works only because of the randomisation. Treatment was assigned by coin flip, so the control customers show what the treated customers would have done without the coupon. On observational data, where the CRM team chose who got coupons, the two groups would differ and τ̂ would mix the effect of the coupon with the effect of being chosen.

Write **t_learner_scores(train, test)**: fit make_clf() separately on the treated and control rows of train and return μ₁ − μ₀ for each test row.

The top 20% by T-learner score should have an average true uplift of about 0.20, double the response model's. Some predicted uplifts are negative: the model has found the sleeping dogs. Check it yourself: the mean predicted uplift among recent complainers should be below zero.

Senior review notes: the T-learner's weakness is that each model is fitted on half the data and their errors do not cancel, so τ̂ is noisy where the effect is small. Alternatives such as the S-learner (one model with treatment as a feature), the X-learner and causal forests address this; they are worth comparing, and the next step gives you a fair way to do it.`,
      starter: `def t_learner_scores(train, test):
    pass
`,
      tests: `import numpy as np
train, test = split(DF)
u = t_learner_scores(train, test)
assert u.shape == (10000,) and u.min() < 0 < u.max()
assert top_share_true_uplift(test, u) > 0.17, top_share_true_uplift(test, u)
assert top_share_true_uplift(test, u) > top_share_true_uplift(test, response_scores(train, test)) + 0.05
assert u[test.recent_complaint.values == 1].mean() < 0
assert np.corrcoef(u, test.true_uplift)[0, 1] > 0.5
print('All tests passed!')
`,
    },
    { h: 'Step 4: Uplift by decile, using only observed data', md: `In real life you have no true_uplift column. You evaluate an uplift model using the test set's own randomisation: within any group of customers, compare the purchase rate of those who got the coupon with those who did not.

Write **uplift_by_decile(y, t, score, bins=10)**. Sort customers by score from highest to lowest (np.argsort(-score, kind='stable')), cut them into bins groups with np.array_split, and return a DataFrame with one row per group and columns 'decile' (1 = highest scores), 'n', 'rate_treated', 'rate_control' and 'uplift' (their difference).

Run it on both models. For the T-learner, observed uplift should start around 22 points in decile 1 and fall to around zero or below in decile 10: the ranking works. For the response model, decile 1 has the highest purchase rates (above 50% even without the coupon) yet one of the smallest uplifts, about 7 points. That table is the most persuasive chart you can show Amara, because it uses only data she trusts.

A senior reviewer will look at the sample size behind each bar. Each decile here has about 500 customers per arm, so a single decile's uplift has a standard error near 3 points. Do not over-read the wiggles in the middle deciles; look at the overall slope.`,
      starter: `def uplift_by_decile(y, t, score, bins=10):
    pass
`,
      tests: `import numpy as np
train, test = split(DF)
y, t = test.bought.values, test.treated.values
d = uplift_by_decile(y, t, t_learner_scores(train, test))
assert list(d.columns) == ['decile', 'n', 'rate_treated', 'rate_control', 'uplift']
assert list(d.decile) == list(range(1, 11)) and d.n.sum() == 10000
assert np.allclose(d.uplift, d.rate_treated - d.rate_control)
assert d.uplift.iloc[0] > 0.17 and d.uplift.iloc[-1] < 0.05, list(d.uplift.round(3))
assert d.uplift.iloc[:3].mean() > d.uplift.iloc[-3:].mean() + 0.1
r = uplift_by_decile(y, t, response_scores(train, test))
assert r.rate_control.iloc[0] > 0.4 and r.uplift.iloc[0] < d.uplift.iloc[0] - 0.08
toy = uplift_by_decile(np.array([1, 0, 1, 1, 0, 0]), np.array([1, 0, 1, 0, 1, 0]), np.array([6, 5, 4, 3, 2, 1.]), bins=2)
assert np.allclose(toy.uplift, [1.0, -0.5])
print('All tests passed!')
`,
    },
    { h: 'Step 5: The Qini curve and coefficient', md: `Deciles give ten points; the **Qini curve** gives the whole picture. Rank test customers by score and, for each cut-off k (target the top k), estimate the incremental purchases you would have gained:

Q(k) = Y_t(k) − Y_c(k) · N_t(k) / N_c(k)

where Y_t(k) and N_t(k) are the number of buyers and the number of customers in the treated arm among the top k, and Y_c(k), N_c(k) the same for control. The ratio rescales the control buyers to the size of the treated group. Plot Q(k) against the fraction targeted, k / n.

A random ordering gives, on average, the straight line from (0, 0) to (1, Q(n)). The **Qini coefficient** used here is the area between the model's curve and that line: bigger is better, zero means no better than random. (Libraries normalise it in different ways, so only compare numbers computed the same way.)

Write:

- **qini_curve(y, t, score)**: return (x, q), each of length n + 1 and starting at 0, with x = k / n. Use cumulative sums over the sorted arrays, and set the control term to 0 while N_c(k) is 0.
- **qini_coefficient(y, t, score)**: the area between q and the line q[-1] · x, by the trapezoid rule (compute it with numpy sums rather than np.trapezoid, which older numpy lacks).

Expect roughly 97 for the T-learner, 46 for the response model, about 120 if you score by the true uplift (the best any model could do on this sample), and close to zero for random scores. Senior check: compute the coefficient on several bootstrap samples of the test set before claiming one model beats another.`,
      starter: `def qini_curve(y, t, score):
    pass

def qini_coefficient(y, t, score):
    pass
`,
      tests: `import numpy as np
x, q = qini_curve(np.array([1, 0, 1, 0]), np.array([1, 0, 1, 1]), np.array([4, 3, 2, 1.]))
assert np.allclose(x, [0, .25, .5, .75, 1]) and np.allclose(q, [0, 1, 1, 2, 2])
train, test = split(DF)
y, t = test.bought.values, test.treated.values
x, q = qini_curve(y, t, t_learner_scores(train, test))
assert len(x) == len(q) == 10001 and x[0] == q[0] == 0 and x[-1] == 1
qt = qini_coefficient(y, t, t_learner_scores(train, test))
qr = qini_coefficient(y, t, response_scores(train, test))
qo = qini_coefficient(y, t, test.true_uplift.values)
assert 80 < qt < 115 and 25 < qr < 65 and 110 < qo < 130, (qt, qr, qo)
assert abs(qini_coefficient(y, t, np.random.default_rng(1).random(10000))) < 30
print('All tests passed!')
`,
    },
    { h: 'Step 6: Targeting under a budget', md: `Amara has a fixed budget. Each coupon costs COST = 1 and each extra order is worth VALUE = 30, so a coupon pays for itself only when the customer's uplift exceeds 1/30, about 3.3 points.

Write, with module constants **COST = 1.0** and **VALUE = 30.0**:

- **choose_targets(score, budget, cost=COST, value=None)**: the test-row positions of the top int(budget // cost) customers by score (stable sort, highest first). If value is given, the score is treated as a predicted uplift and customers with score × value ≤ cost are dropped (the break-even rule).
- **evaluate_targets(test, idx, cost=COST, value=VALUE)**: a dict with 'n_contacted', 'incremental_orders' (the sum of true_uplift over the chosen rows; in production you would estimate it from a holdout) and 'profit' = incremental_orders × value − n_contacted × cost.
- **campaign_memo(train, test, budget)**: return a dict with 'uplift' (T-learner targets with the break-even rule), 'response' (top response scores, no break-even, which is what the team does today) and 'memo', 60 to 200 words for Amara.

With a budget of 2,000 the uplift model adds about 395 orders against about 200 for the response model: almost twice the effect for the same spend. With a budget of 10,000 the uplift model stops at about 7,700 customers, because sending more coupons would cost more than they return.

The memo should give the budget, the number contacted, incremental orders and profit for both approaches, why they differ, and the caveat. A senior reviewer will insist on one more thing: **keep a random holdout** in every future campaign. Uplift models drift as customers and offers change, and the holdout is the only way to keep measuring the truth.`,
      starter: `COST, VALUE = 1.0, 30.0

def choose_targets(score, budget, cost=COST, value=None):
    pass

def evaluate_targets(test, idx, cost=COST, value=VALUE):
    pass

def campaign_memo(train, test, budget):
    pass
`,
      tests: `import numpy as np
idx = choose_targets(np.array([0.5, 0.01, 0.2, 0.03]), 3)
assert list(idx) == [0, 2, 3]
assert list(choose_targets(np.array([0.5, 0.01, 0.2, 0.03]), 3, value=30)) == [0, 2]
train, test = split(DF)
e = evaluate_targets(test, np.array([0, 1]))
assert abs(e['incremental_orders'] - test.true_uplift.values[:2].sum()) < 1e-9 and e['n_contacted'] == 2
assert abs(e['profit'] - (30 * e['incremental_orders'] - 2)) < 1e-9
m = campaign_memo(train, test, 2000)
assert m['uplift']['n_contacted'] == 2000 == m['response']['n_contacted']
assert m['uplift']['incremental_orders'] > 1.6 * m['response']['incremental_orders'], m
big = campaign_memo(train, test, 10000)
assert 6500 < big['uplift']['n_contacted'] < 9000 and big['uplift']['profit'] > big['response']['profit']
n = len(m['memo'].split())
assert 60 <= n <= 200, n
assert '2,000' in m['memo'] and 'holdout' in m['memo'].lower()
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Explains the difference between predicting purchase and predicting the effect of the coupon, with the four customer types.',
    'Checks randomisation balance and explains why the T-learner is valid here but would be biased on observational data.',
    'Evaluates models with observed uplift by decile and the Qini curve on held-out data, without relying on the simulated truth.',
    'Reports Qini coefficients with an honest note on uncertainty (bootstrap or repeated splits).',
    'Turns scores into a budgeted targeting rule with a break-even threshold, and compares incremental orders and profit with the current approach.',
    'Recommends a permanent random holdout and explains what it protects against.',
  ],
  stretch: [
    'Implement an S-learner (one model with treated as a feature) and an X-learner, and compare all three on Qini coefficient across 20 bootstrap samples of the test set.',
    'Bootstrap the test set 200 times and report a 90% interval for the T-learner minus response-model Qini difference.',
    'Add a second treatment (a 2-unit coupon) to the simulator and extend the plan to choose, per customer, no coupon, the small coupon or the large one.',
    'At production scale, uplift models are trained in a notebook or pipeline from campaign logs in the warehouse, scores are written to a feature store or CRM table before each send, and every campaign keeps a randomised holdout. Libraries such as CausalML, EconML and scikit-uplift implement meta-learners, uplift trees and Qini metrics.',
  ],
  tools: ['CausalML', 'EconML', 'scikit-uplift', 'scikit-learn', 'Braze', 'Salesforce Marketing Cloud'],
};
