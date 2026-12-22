export default {
  id: 'proj-customer-segmentation', course: 'ds', title: 'Customer segmentation and lifetime value for a retailer', domain: 'retail',
  level: 'Intermediate', minutes: 150,
  roles: ['Data scientist', 'Marketing analyst', 'CRM analyst'],
  skills: ['RFM feature engineering from transaction logs', 'Handling skewed features with log transforms and scaling', 'PCA for visualising high-dimensional customers', 'k-means with elbow and silhouette diagnostics', 'Segment profiling and naming', 'Simple customer lifetime value estimates', 'Turning segments into marketing actions'],
  trend: `Retailers and subscription businesses segment customers to decide who gets which message, offer or service level, and customer data platforms now push those segments straight into email and advertising tools. Recency, frequency and monetary value remain the most common starting features because they come from data every shop already has. Lifetime value estimates are used to set how much it is worth spending to keep or win back each group.`,
  brief: `You are a data scientist at a homeware retailer that sells online and through a loyalty app. Marcus, the head of CRM, sends every customer the same weekly email with the same 10% discount. Finance has noticed that a lot of the discount goes to people who would have bought anyway, while some once-regular customers have quietly stopped buying.

Marcus wants three things by the end of the month:

1. A small number of customer segments his team can understand and name.
2. An estimate of what each segment is worth over its lifetime, so he knows where to spend.
3. A recommended action per segment, with a short note he can send to the marketing director.

You have one year of transactions (2025) from the order database. You will build the analysis in six graded steps, each using the functions from earlier steps. A senior reviewer will look for sensible features, honest cluster diagnostics, segments described in business terms, and recommendations that can be tested.

*The data are synthetic and all money figures are illustrative.*`,
  data: `The step 1 setup defines **make_transactions(n_customers=1500, seed=11)**, the table **TX** and the constant **SNAPSHOT** = 1 January 2026. TX has one row per order: customer_id, date (during 2025) and amount. Behind the scenes there are four kinds of customer, which you never see directly: heavy regulars (about 24 orders a year, large baskets), steady regulars (about 8 a year), regulars who stopped buying in July, and occasional buyers (one or two orders a year). Basket sizes are log-normal around each group's typical value. TX has 10,542 orders worth about 713,000 in total.`,
  steps: [
    { h: 'Step 1: RFM features from raw transactions', md: `Transaction logs have one row per order; models need one row per customer. The classic summary is **RFM**: how **R**ecently a customer bought, how **F**requently, and how much **M**oney they spent. Recency and frequency usually predict future buying better than demographics do, and they need no extra data.

Write **rfm_table(tx, snapshot=SNAPSHOT)** returning a DataFrame indexed by customer_id (sorted) with columns:

- 'recency': days from the customer's last order to the snapshot (integer)
- 'frequency': number of orders
- 'monetary': total spend, rounded to 2 decimals
- 'tenure': days from the first order to the snapshot
- 'avg_basket': monetary / frequency, rounded to 2 decimals

Use groupby('customer_id') and the .dt.days accessor on the time differences.

Look at the result before moving on. The median customer spent about 228 but the mean is about 475, and the largest spender is above 3,600. That skew matters in the next step. A senior reviewer also asks: are returns and cancellations removed, and is the snapshot date the same for everyone? Both are common sources of quietly wrong RFM tables.`,
      setup: `import numpy as np, pandas as pd
SNAPSHOT = pd.Timestamp('2026-01-01')
def make_transactions(n_customers=1500, seed=11):
    rng = np.random.default_rng(seed)
    group = rng.choice(4, size=n_customers, p=[0.12, 0.28, 0.20, 0.40])
    orders_per_year = np.array([24.0, 8.0, 10.0, 1.5])[group]
    basket = np.array([90.0, 45.0, 50.0, 35.0])[group]
    last_active = np.array([365, 365, 200, 365])[group]
    rows = []
    for c in range(n_customers):
        k = max(1, rng.poisson(orders_per_year[c] * last_active[c] / 365))
        days = np.sort(rng.integers(0, last_active[c], size=k))
        amounts = np.round(basket[c] * rng.lognormal(0, 0.35, size=k), 2)
        rows += [(f'K{c:05d}', d, a) for d, a in zip(days, amounts)]
    tx = pd.DataFrame(rows, columns=['customer_id', 'day', 'amount'])
    tx['date'] = pd.Timestamp('2025-01-01') + pd.to_timedelta(tx.pop('day'), unit='D')
    return tx[['customer_id', 'date', 'amount']]
TX = make_transactions()
`,
      starter: `def rfm_table(tx, snapshot=SNAPSHOT):
    pass
`,
      tests: `rfm = rfm_table(TX)
assert list(rfm.columns) == ['recency', 'frequency', 'monetary', 'tenure', 'avg_basket']
assert len(rfm) == 1500 and rfm.index[0] == 'K00000' and rfm.index.is_monotonic_increasing
r = rfm.loc['K00000']
assert r['recency'] == 12 and r['frequency'] == 7 and abs(r['monetary'] - 320.31) < 1e-6 and r['tenure'] == 337
assert abs(r['avg_basket'] - 45.76) < 1e-6
assert rfm['frequency'].sum() == len(TX) == 10542
assert abs(rfm['monetary'].sum() - TX['amount'].sum()) < 0.5
assert (rfm['tenure'] >= rfm['recency']).all() and rfm['recency'].min() >= 1
print('All tests passed!')
`,
    },
    { h: 'Step 2: Transform, scale and look with PCA', md: `k-means groups points by Euclidean distance, so the features must be on comparable scales and not dominated by a few extreme customers. Two fixes, in order:

1. **Log-transform the skewed counts and amounts.** log(1 + x) turns "7 orders versus 24 orders" into a modest gap instead of letting heavy buyers stretch the whole space. Use frequency and avg_basket, not monetary: monetary is frequency × avg_basket, so including all three would count frequency twice.
2. **Standardise** every feature to mean 0 and standard deviation 1, so that days (recency, up to 365) do not outweigh logs (around 1 to 4).

Write:

- **prepare_features(rfm)**: a numpy array with four columns in this order: recency, log1p(frequency), log1p(avg_basket), tenure, passed through StandardScaler().fit_transform.
- **pca_2d(X)**: fit PCA(n_components=2, random_state=0) on X and return (the 2-D coordinates, explained_variance_ratio_).

PCA finds the directions along which customers vary most. Here the first component explains about 60% of the variance and the second about 27%, so a 2-D scatter shows most of the structure: a good sanity check before clustering, and the chart Marcus will actually look at. The first component mostly contrasts frequent, recent buyers with infrequent, lapsed ones. Read the loadings (pca.components_) before you describe an axis to anyone; a reviewer will ask what "PC1" means in plain words.`,
      starter: `from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def prepare_features(rfm):
    pass

def pca_2d(X):
    pass
`,
      tests: `import numpy as np
rfm = rfm_table(TX)
X = prepare_features(rfm)
assert X.shape == (1500, 4)
assert np.allclose(X.mean(axis=0), 0, atol=1e-9) and np.allclose(X.std(axis=0), 1, atol=1e-9)
assert abs(X[0, 0] - (-1.06691)) < 1e-4 and abs(X[0, 1] - 0.41466) < 1e-4, X[0]
P, ev = pca_2d(X)
assert P.shape == (1500, 2)
assert abs(ev[0] - 0.6034) < 0.005 and abs(ev[1] - 0.2657) < 0.005, ev
print('All tests passed!')
`,
    },
    { h: 'Step 3: How many segments? Elbow and silhouette', md: `k-means needs you to choose k. Two diagnostics help, and neither decides on its own:

- **Inertia** (the within-cluster sum of squared distances) always falls as k grows. Plotted against k, it often bends at an "elbow" where extra clusters stop buying much.
- **Silhouette** compares, for each point, the mean distance to its own cluster (a) with the mean distance to the nearest other cluster (b): s = (b − a) / max(a, b). It runs from −1 to 1, and higher means tighter, better separated clusters. Averaged over all points it gives one score per k.

Write:

- **scan_k(X, ks=range(2, 9))**: for each k, fit KMeans(n_clusters=k, n_init=10, random_state=0) and return a dict mapping k to {'inertia': float, 'silhouette': float}.
- **choose_k(scan)**: the k with the highest silhouette.

You should find silhouette peaking at k = 5, around 0.43, with k = 4 close behind. That is useful information in itself: the scores are moderate, not near 1, which tells you customers form overlapping groups rather than cleanly separated islands. Treat segments as a convenient summary, not a discovered truth.

Senior check: the business constraint matters too. Marcus's team can run four or five distinct campaigns, not twelve. If the statistics had favoured k = 9, you would still present a smaller number and explain the trade-off.`,
      starter: `from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def scan_k(X, ks=range(2, 9)):
    pass

def choose_k(scan):
    pass
`,
      tests: `X = prepare_features(rfm_table(TX))
sc = scan_k(X)
assert sorted(sc) == list(range(2, 9))
inert = [sc[k]['inertia'] for k in range(2, 9)]
assert all(a > b for a, b in zip(inert, inert[1:])), 'inertia must fall as k grows'
assert abs(sc[2]['inertia'] - 3573) < 40
k = choose_k(sc)
assert k == max(sc, key=lambda j: sc[j]['silhouette'])
assert k in (4, 5) and 0.35 < sc[k]['silhouette'] < 0.5, (k, sc[k])
assert choose_k({2: {'inertia': 1, 'silhouette': 0.2}, 3: {'inertia': 0.5, 'silhouette': 0.6}}) == 3
print('All tests passed!')
`,
    },
    { h: 'Step 4: Fit and profile the segments', md: `A cluster label is a number; a segment is a description someone can act on. Write:

- **fit_segments(X, k)**: KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X).
- **segment_profile(rfm, labels)**: a DataFrame indexed by segment label with columns 'customers' (count), 'recency', 'frequency', 'monetary' (segment means), 'revenue_share' (the segment's share of total spend) and 'name', given by this rule applied to the segment means:
  1. recency > 90 days: **'At risk'** if frequency ≥ 4, otherwise **'Lapsed'**
  2. else frequency ≥ 15: **'Champions'**
  3. else frequency ≥ 4: **'Loyal'**
  4. else **'Occasional'**

Profile in the original units (days, orders, money), not the scaled ones: nobody in marketing thinks in standard deviations.

With k = 5 you should see every name once. The Champions are about 12% of customers but bring about 59% of revenue, a concentration that is typical of retail. The At-risk segment shows regulars who used to buy every month or so but have been silent for about six months: the people the blanket discount failed to keep. Notice that the occasional buyers split into two segments by recency; k-means found a real difference, and it matters, because a one-off buyer from last February is a weaker prospect than one from November.

The cluster numbers themselves are arbitrary and can change between library versions, which is why the tests check names, not numbers. Senior check: re-run with a few different random_state values and confirm the segment sizes barely move.`,
      starter: `def fit_segments(X, k):
    pass

def segment_profile(rfm, labels):
    pass
`,
      tests: `rfm = rfm_table(TX)
X = prepare_features(rfm)
lab = fit_segments(X, 5)
assert len(lab) == 1500 and len(set(lab)) == 5
p = segment_profile(rfm, lab)
for c in ['customers', 'recency', 'frequency', 'monetary', 'revenue_share', 'name']:
    assert c in p.columns, c
assert p['customers'].sum() == 1500 and abs(p['revenue_share'].sum() - 1) < 1e-9
assert sorted(p['name']) == ['At risk', 'Champions', 'Lapsed', 'Loyal', 'Occasional'], list(p['name'])
ch = p[p.name == 'Champions'].iloc[0]
assert 150 < ch['customers'] < 220 and 0.5 < ch['revenue_share'] < 0.68, ch
ar = p[p.name == 'At risk'].iloc[0]
assert ar['recency'] > 150 and ar['frequency'] >= 4
print('All tests passed!')
`,
    },
    { h: 'Step 5: A simple customer lifetime value', md: `Lifetime value (CLV) is the expected future margin from a customer, in today's money. A widely taught simple formula assumes a constant chance r that a customer active in one period is still active in the next, a margin m per period, and a discount rate d per period:

CLV = m × r / (1 + d − r)

The fraction r / (1 + d − r) is the discounted expected number of future periods: with r = 0.95 and d = 0.025 it is about 12.7 quarters, with r = 0.5 it is about 0.95.

Estimate r per segment from the data, using quarters:

- **quarterly_retention(tx, rfm, labels)**: for each segment, look at quarters 1 to 3 of 2025. Count the segment's customers who ordered in quarter q (summed over q), and how many of them also ordered in quarter q + 1. r is kept / counted, capped at 0.95 (no segment is immortal). Return a dict mapping segment label to r. Use tx['date'].dt.quarter.
- **add_clv(tx, rfm, labels, margin=MARGIN, discount=DISCOUNT)**: with module constants MARGIN = 0.30 and DISCOUNT = 0.025, return rfm with extra columns 'segment', 'retention', 'quarterly_margin' (= monetary / 4 × margin) and 'clv'.

Champions come out at about 2,200 each, Loyal customers near 140, and the lapsed groups close to zero. Be honest about the limits. One year of data is short, r is a segment average, and the margin assumes past spending continues, which overstates the At-risk group. Probabilistic models such as BG/NBD with Gamma-Gamma estimate each customer's future purchases properly; they are a stretch goal. A senior reviewer will ask that every CLV number in a slide carries the word "estimate" and the assumptions behind it.`,
      starter: `MARGIN, DISCOUNT = 0.30, 0.025

def quarterly_retention(tx, rfm, labels):
    pass

def add_clv(tx, rfm, labels, margin=MARGIN, discount=DISCOUNT):
    pass
`,
      tests: `rfm = rfm_table(TX)
lab = fit_segments(prepare_features(rfm), 5)
p = segment_profile(rfm, lab)
ret = quarterly_retention(TX, rfm, lab)
assert set(ret) == set(p.index)
by = {p.loc[s, 'name']: ret[s] for s in p.index}
assert by['Champions'] == 0.95 and 0.8 < by['Loyal'] < 0.92, by
assert by['Lapsed'] < by['Occasional'] < by['At risk'] < by['Loyal'], by
d = add_clv(TX, rfm, lab)
for c in ['segment', 'retention', 'quarterly_margin', 'clv']:
    assert c in d.columns, c
row = d.iloc[0]
assert abs(row['clv'] - row['monetary'] / 4 * 0.3 * row['retention'] / (1.025 - row['retention'])) < 1e-9
m = d.groupby('segment')['clv'].mean()
assert 1900 < m[p.index[p.name == 'Champions'][0]] < 2500
print('All tests passed!')
`,
    },
    { h: 'Step 6: Targeting recommendations', md: `Segments are only useful if each one gets a different action. Write **targeting_plan(tx, rfm, labels)** returning (plan, note):

- **plan**: a DataFrame indexed by segment with columns 'name', 'customers', 'revenue_share', 'mean_clv' and 'action', sorted by mean_clv from highest to lowest. Use this action map, defined at module level as ACTIONS:
  - Champions: VIP early access and referral programme, no discounts
  - Loyal: cross-sell and a points bonus to move them up
  - At risk: win-back email with a time-limited offer
  - Occasional: low-cost automated nurture emails only
  - Lapsed: no paid contact; include in a cheap reactivation test
- **note**: 60 to 200 words for Marcus. Say how many customers and segments, what share of customers and revenue the top segment holds, its estimated CLV, how many customers are at risk, what each group gets, and the caveats.

The logic behind the actions: discounts for Champions mostly give away margin, because they buy anyway; recognition keeps them. The at-risk group is where a discount can change behaviour, and their past spending shows what is at stake. Lapsed one-off buyers are cheap to email but rarely worth paid channels.

The most important sentence in the note is the last one: **test each action against a holdout group**. A segment that responds to a win-back email might have come back anyway. Only a randomised holdout shows whether the action caused the return, which is exactly the uplift question in the next project. A senior reviewer will not sign off a campaign plan without one.`,
      starter: `ACTIONS = {}

def targeting_plan(tx, rfm, labels):
    pass
`,
      tests: `rfm = rfm_table(TX)
lab = fit_segments(prepare_features(rfm), 5)
plan, note = targeting_plan(TX, rfm, lab)
assert list(plan.columns) == ['name', 'customers', 'revenue_share', 'mean_clv', 'action']
assert plan['mean_clv'].is_monotonic_decreasing and plan.iloc[0]['name'] == 'Champions'
assert plan['action'].notna().all() and plan['action'].nunique() == 5
assert set(ACTIONS) == {'Champions', 'Loyal', 'At risk', 'Occasional', 'Lapsed'}
n = len(note.split())
assert 60 <= n <= 200, n
assert '1,500' in note or '1500' in note
assert 'holdout' in note.lower()
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Builds RFM features with a single snapshot date and explains the choice of log transforms and scaling.',
    'Shows a PCA scatter coloured by segment and explains in plain words what the first two components represent.',
    'Reports both elbow and silhouette results, states that clusters overlap, and justifies k with statistics and business capacity.',
    'Profiles segments in original units with sizes and revenue shares, and gives them names a marketing team understands.',
    'Presents CLV as an estimate with its formula and assumptions, and names a better model for production.',
    'Recommends one distinct action per segment and insists on a randomised holdout to measure each action.',
  ],
  stretch: [
    'Check stability: fit k-means with ten different random seeds and on bootstrap samples, and measure how often pairs of customers land in the same segment (adjusted Rand index).',
    'Compare k-means with a Gaussian mixture model and with agglomerative clustering; which one produces segments that are easier to explain?',
    'Fit a BG/NBD model with a Gamma-Gamma spend model (the open-source lifetimes or PyMC-Marketing libraries implement them) and compare its customer-level CLV ranking with the segment formula.',
    'At production scale, the RFM table is a scheduled SQL or dbt model in the warehouse, segments are recomputed weekly, and a customer data platform syncs them to the email tool. Sketch that pipeline and the monitoring you would add for segment sizes drifting.',
  ],
  tools: ['scikit-learn', 'dbt', 'Snowflake', 'BigQuery', 'Segment', 'Braze', 'PyMC-Marketing'],
};
