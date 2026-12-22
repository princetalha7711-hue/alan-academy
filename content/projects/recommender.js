export default {
  id: 'proj-recommender', course: 'ml', title: 'Product recommendations for an online shop',
  domain: 'retail', level: 'Advanced', minutes: 160,
  roles: ['Data scientist', 'ML engineer', 'Recommender systems engineer'],
  skills: ['Implicit-feedback interaction matrices', 'Time-based holdout for recommenders', 'Precision@k, recall@k, MAP and nDCG', 'Item-item collaborative filtering with cosine similarity', 'Matrix factorisation with alternating least squares in numpy', 'Cold-start strategies for new users and new items'],
  trend: `Most large online shops and streaming services personalise what each visitor sees, and recommendations drive a large share of product discovery. Production systems typically combine a candidate generator (collaborative filtering, matrix factorisation or two-tower embedding models) with a ranker, and they are judged offline with ranking metrics on a time-based holdout before an A/B test decides.`,
  brief: `You are the first data scientist at a growing online homeware shop. Sofia, the head of e-commerce, wants a "Recommended for you" row on the home page. Today it shows the same best-sellers to everyone.

She has three questions:

1. Can a personalised model recommend products people actually go on to buy or view, better than best-sellers?
2. How do we know before we ship it? An A/B test takes weeks of traffic, so she wants an offline estimate first.
3. What happens for visitors who just signed up, and for the products the buying team launches every week?

Your data are **implicit feedback**: clicks and purchases, no star ratings. That matters, because a missing interaction does not mean "disliked", only "not seen or not chosen".

You will build it in six graded steps. Each step can call the functions from earlier steps. In production the matrix would be sparse (scipy.sparse) with millions of rows and you would use a library such as implicit; here the matrices are small and dense so you can write ALS yourself in numpy and see every line. *The data are synthetic.*`,
  data: `make_interactions(seed=3) simulates 90 days of a shop with 600 users and 240 products in 8 categories. Each user and product has a hidden 6-dimensional taste vector; products in the same category have similar vectors, and each product has a popularity boost. Every interaction picks a product with probability proportional to exp(taste match + popularity), among products already launched. The last 20 products launch between day 70 and day 84, and the last 60 users sign up between day 75 and day 84. The setup defines **N_USERS = 600** and **N_ITEMS = 240**.`,
  steps: [
    { h: 'Step 1: Simulate the interaction log', md: `Write **make_interactions(n_users=600, n_items=240, n_cats=8, n_new_items=20, n_new_users=60, days=90, seed=3)** returning (df, items). With rng = np.random.default_rng(seed) and k = 6, draw in this order:

1. item_cat = rng.integers(0, n_cats, size=n_items); cat_vec = rng.normal(0, 1, size=(n_cats, k))
2. V = cat_vec[item_cat] + 0.5 × rng.normal(0, 1, size=(n_items, k)); U = rng.normal(0, 1, size=(n_users, k))
3. pop = rng.normal(0, 1, size=n_items)
4. launch = zeros, with the last n_new_items set to rng.integers(70, 85, size=n_new_items)
5. signup = zeros, with the last n_new_users set to rng.integers(75, 85, size=n_new_users)
6. n_ev = rng.poisson(25, size=n_users) + 3; user = np.repeat(np.arange(n_users), n_ev)
7. day = signup[user] + (rng.random(len(user)) × (days − signup[user])) as integers
8. L = (U @ V.T × 2/√k + 0.8 × pop)[user] + rng.gumbel(size=(len(user), n_items)); set L to −inf where launch > day; item = L.argmax(axis=1)

Adding Gumbel noise and taking the argmax is an exact, vectorised way to sample from a softmax. Build df with columns user, item, day, sort by day then user (kind='stable'), reset the index. items has columns item, category, launch_day.

Real logs need cleaning before this point: bots, internal staff traffic and duplicate events from page reloads all inflate counts, and a reviewer will ask what was removed.`,
      setup: `import math
import numpy as np
import pandas as pd
N_USERS, N_ITEMS = 600, 240
`,
      starter: `def make_interactions(n_users=600, n_items=240, n_cats=8, n_new_items=20, n_new_users=60, days=90, seed=3):
    rng = np.random.default_rng(seed)
    k = 6
    # follow the eight draws in order
    pass
`,
      tests: `df, items = make_interactions()
assert list(df.columns) == ['user', 'item', 'day'] and len(df) == 16704, len(df)
assert list(items.columns) == ['item', 'category', 'launch_day'] and len(items) == 240
assert df['day'].is_monotonic_increasing and df['day'].between(0, 89).all()
m = df.merge(items, on='item')
assert (m['day'] >= m['launch_day']).all()
assert df.loc[df.user >= 540, 'day'].min() >= 75 and df.loc[df.user < 540, 'day'].min() == 0
counts = df['item'].value_counts()
assert counts.iloc[0] > 5 * counts.median()
assert make_interactions()[0].equals(df)
print('All tests passed!')
`,
    },
    { h: 'Step 2: A time-based holdout', md: `Recommenders are judged on the future. Hold out the last 15 days: train on day < 75, and test on what users did from day 75 onwards. A random split would let the model learn from a user's later behaviour to predict their earlier behaviour, and would hide the cold-start problem entirely, because every product would appear in training.

Write:

- **time_holdout(df, cutoff=75)**: returns (train, test). test holds rows with day ≥ cutoff, deduplicated on (user, item), with every pair that already appears in train removed. We want to measure discovery of new products, not repeats; a grocery shop would make the opposite choice, because repeat buying is what it wants to predict.
- **to_matrix(train, n_users=N_USERS, n_items=N_ITEMS)**: a users × items array of interaction counts (np.add.at handles repeated pairs).
- **ground_truth(test, users)**: a dict mapping each user in users who has test rows to the set of items they interacted with.

You will find 60 users with no training history (new sign-ups) and 18 products with no training interactions (new launches). Write those numbers down; step 6 deals with them. A reviewer checks that the split date is the same for everyone, that nothing in the features or matrix comes from after it, and that the test set is not filtered in a way that flatters the model (for example, keeping only users with many interactions).`,
      starter: `def time_holdout(df, cutoff=75):
    pass

def to_matrix(train, n_users=N_USERS, n_items=N_ITEMS):
    pass

def ground_truth(test, users):
    pass
`,
      tests: `import numpy as np
df, items = make_interactions()
tr, te = time_holdout(df)
assert len(tr) == 12497 and len(te) == 2663, (len(tr), len(te))
assert tr['day'].max() < 75 and te['day'].min() >= 75
assert not te.duplicated(['user', 'item']).any()
assert len(te.merge(tr[['user', 'item']].drop_duplicates(), on=['user', 'item'])) == 0
M = to_matrix(tr)
assert M.shape == (600, 240) and M.sum() == len(tr)
assert (M.sum(axis=1) == 0).sum() == 60 and (M.sum(axis=0) == 0).sum() == 18
T = ground_truth(te, [0, 1, 2, 599])
assert set(T) <= {0, 1, 2, 599} and all(isinstance(v, set) and v for v in T.values())
assert T[599] == set(te.loc[te.user == 599, 'item'])
print('All tests passed!')
`,
    },
    { h: 'Step 3: Ranking metrics and a popularity baseline', md: `A recommendation row shows k items, so measure the top k. For one user with recommended list rec and relevant set rel:

- **precision@k** = hits in the top k ÷ k
- **recall@k** = hits in the top k ÷ |rel|
- **AP@k** (average precision): walk down the list; at each hit at position i (1-based), take hits so far ÷ i; sum and divide by min(|rel|, k). It rewards putting hits near the top. MAP is its mean over users.
- **nDCG@k**: each hit at position i earns 1 / log₂(i + 1); divide by the best possible score, where all min(|rel|, k) hits sit at the top.

Worked example: rec = [5, 3, 9], rel = {3, 7}, k = 3. One hit at position 2: precision 1/3, recall 1/2, AP = (1/2) / 2 = 0.25, nDCG = (1/log₂3) / (1 + 1/log₂3) ≈ 0.387.

Write **precision_at_k, recall_at_k, ap_at_k, ndcg_at_k** (each (rec, rel, k=10)), **top_k(scores, M, k=10)** returning, for every user, the k highest-scoring item indices after setting already-seen items to −inf (use np.argsort on −scores with kind='stable'), **evaluate(recs, truth, k=10)** returning the mean of the four metrics as a dict with keys precision, recall, map, ndcg, and **popularity_scores(M)**, every user getting the item totals.

Evaluate popularity on users with at least 3 training interactions. Expect precision@10 around 0.03. It is a weak bar here because the products differ a lot in taste, but in many shops popularity is surprisingly hard to beat, which is why it is always the first baseline.`,
      starter: `def precision_at_k(rec, rel, k=10):
    pass

def recall_at_k(rec, rel, k=10):
    pass

def ap_at_k(rec, rel, k=10):
    pass

def ndcg_at_k(rec, rel, k=10):
    pass

def top_k(scores, M, k=10):
    pass

def evaluate(recs, truth, k=10):
    pass

def popularity_scores(M):
    pass
`,
      tests: `import numpy as np, math
rec, rel = [5, 3, 9], {3, 7}
assert abs(precision_at_k(rec, rel, 3) - 1 / 3) < 1e-12 and recall_at_k(rec, rel, 3) == 0.5
assert abs(ap_at_k(rec, rel, 3) - 0.25) < 1e-12
assert abs(ndcg_at_k(rec, rel, 3) - (1 / math.log2(3)) / (1 + 1 / math.log2(3))) < 1e-12
assert ap_at_k([1, 2, 3], {1, 2}, 3) == 1.0 and ndcg_at_k([1, 2], {1, 2}, 2) == 1.0
M = np.array([[1, 0, 2, 0], [0, 0, 0, 0.]]); s = np.array([[9, 1, 8, 2], [0, 5, 1, 3.]])
r = top_k(s, M, 2)
assert r.tolist() == [[3, 1], [1, 3]]
df, items = make_interactions(); tr, te = time_holdout(df); M = to_matrix(tr)
T = ground_truth(te, np.where(M.sum(axis=1) >= 3)[0])
e = evaluate(top_k(popularity_scores(M), M), T)
assert set(e) == {'precision', 'recall', 'map', 'ndcg'} and len(T) == 495
assert 0.015 < e['precision'] < 0.05, e
print('All tests passed!')
`,
    },
    { h: 'Step 4: Item-item collaborative filtering', md: `"Customers who bought this also bought" is item-item collaborative filtering, one of the oldest techniques that still runs in production. Represent each item by the column of users who interacted with it (binarised), and compare items by cosine similarity:

sim(i, j) = (users who touched both) ÷ √(users who touched i × users who touched j)

A user's score for item j is the sum of j's similarities to every item they have interacted with.

Write **item_cosine(M)** returning the items × items similarity matrix with a zero diagonal (guard against items with no users, which would divide by zero), and **item_item_scores(M, S)** = binarised M @ S.

Expect precision@10 near 0.08, more than double popularity. Why binarise? A user who clicked one product 30 times would otherwise dominate the similarities; for implicit data, "did they interact" is more robust than "how often".

Item-item is popular in production for practical reasons a reviewer will care about: the similarity table can be precomputed nightly and served from a key-value store, and every recommendation comes with a built-in explanation ("because you viewed X"). Its weaknesses are that it cannot score an item no one has touched, and that popular items end up similar to everything, which can make recommendations repetitive.`,
      starter: `def item_cosine(M):
    pass

def item_item_scores(M, S):
    pass
`,
      tests: `import numpy as np
M = np.array([[1, 1, 0], [1, 0, 0], [0, 3, 1], [0, 0, 0.]])
S = item_cosine(M)
assert np.allclose(np.diag(S), 0) and np.allclose(S, S.T)
assert abs(S[0, 1] - 1 / 2) < 1e-12 and abs(S[1, 2] - 1 / np.sqrt(2)) < 1e-12 and S[0, 2] == 0
assert np.allclose(item_item_scores(M, S)[0], [0.5, 0.5, 1 / np.sqrt(2)])
assert not np.isnan(item_cosine(np.zeros((3, 2)))).any()
df, items = make_interactions(); tr, te = time_holdout(df); M = to_matrix(tr)
T = ground_truth(te, np.where(M.sum(axis=1) >= 3)[0])
ii = evaluate(top_k(item_item_scores(M, item_cosine(M)), M), T)
pop = evaluate(top_k(popularity_scores(M), M), T)
assert ii['precision'] > 2 * pop['precision'] and ii['ndcg'] > 2 * pop['ndcg'], (ii, pop)
print('All tests passed!')
`,
    },
    { h: 'Step 5: Matrix factorisation with ALS', md: `Matrix factorisation gives every user a vector x_u and every item a vector y_i, and predicts preference as their dot product. For implicit data, Hu, Koren and Volinsky's formulation sets a binary preference p_ui (1 if any interaction) and a confidence c_ui = 1 + α·r_ui (more interactions, more confidence), and minimises

Σ over all u, i of c_ui (p_ui − x_u·y_i)² + λ(Σ‖x_u‖² + Σ‖y_i‖²)

Note that the sum runs over *all* pairs, including the zeros, with low confidence. With Y fixed, each x_u has a closed-form solution, and vice versa, so you alternate:

x_u = (YᵀY + Yᵀ(C_u − I)Y + λI)⁻¹ Yᵀ C_u p_u

where C_u is the diagonal matrix of user u's confidences. The YᵀY term is shared by all users, which is what makes ALS fast on sparse data.

Write **als_step(F, C1, P, reg)**, which solves for all rows at once given fixed factors F (C1 = α·R, so C_u − I is a row of C1; build the batch of k × k matrices with np.matmul and solve them with one np.linalg.solve), and **als(M, factors=8, reg=2.0, alpha=5.0, iters=10, seed=0)**, which starts from 0.1 × rng.normal factors for users then items and alternates X = als_step(Y, C1, P, reg) and Y = als_step(X, C1.T, P.T, reg). Return (X, Y).

Expect precision@10 around 0.084 against 0.079 for item-item. The gap is small, and that is a realistic finding: well-tuned item-item is a strong baseline. A senior reviewer would ask whether α, λ and the number of factors were tuned on a separate validation window (not on this test set), and would compare the two models on coverage and diversity as well as accuracy.`,
      starter: `def als_step(F, C1, P, reg):
    pass

def als(M, factors=8, reg=2.0, alpha=5.0, iters=10, seed=0):
    pass
`,
      tests: `import numpy as np
rng = np.random.default_rng(1)
F = rng.normal(size=(5, 3)); R = rng.integers(0, 3, size=(4, 5)).astype(float); P = (R > 0).astype(float); C1 = 4.0 * R
X = als_step(F, C1, P, 0.5)
u = 2; C = np.diag(1 + C1[u])
assert np.allclose(X[u], np.linalg.solve(F.T @ C @ F + 0.5 * np.eye(3), F.T @ C @ P[u]))
df, items = make_interactions(); tr, te = time_holdout(df); M = to_matrix(tr)
X, Y = als(M)
assert X.shape == (600, 8) and Y.shape == (240, 8)
T = ground_truth(te, np.where(M.sum(axis=1) >= 3)[0])
a = evaluate(top_k(X @ Y.T, M), T)
ii = evaluate(top_k(item_item_scores(M, item_cosine(M)), M), T)
pop = evaluate(top_k(popularity_scores(M), M), T)
assert a['precision'] > 2.2 * pop['precision'] and a['ndcg'] > 0.9 * ii['ndcg'], (a, ii)
assert np.allclose(Y[M.sum(axis=0) == 0], 0, atol=1e-9)
print('All tests passed!')
`,
    },
    { h: 'Step 6: Cold start for new products and new users', md: `The last test in step 5 shows the cold-start problem: a product with no interactions gets a zero vector, so it can never rank on merit. And a user with no history gets a zero vector too, so their scores are all zero and the "ranking" is arbitrary.

Fix both:

- **cold_item_factors(Y, M, item_cat)**: return a copy of Y in which every item with no training interactions gets the mean vector of the warm items in its category. This borrows what is known about similar products. In a real shop you would use richer content (title and description embeddings, price, brand), but the idea is the same: map item attributes into the factor space.
- **trending_scores(train, n_items=N_ITEMS, cutoff=75, window=14)**: interaction counts per item over the last window days before cutoff.
- **recommend_all(M, X, Y, trending, k=10, min_history=3)**: top_k from X @ Y.T for everyone, but for users with fewer than min_history training interactions use top_k of the trending scores instead.

Measure two things. New-product recall: of the test pairs that involve a cold product, the share that appear in the user's top 10, before and after the fix. It should rise from 0 to about 0.1, while overall precision stays the same or improves slightly. New-user precision: the hybrid should be far better than pure ALS for the 60 new sign-ups.

A senior engineer would add guardrails: new products should be boosted only within limits, so launches do not crowd out what users want, and the cold-start rule needs its own A/B test arm. Close with a note to Sofia: the offline lift over best-sellers on each metric, how new users and new products are handled, and why the next step is an A/B test measuring click-through and revenue, since offline metrics only estimate what users will do.`,
      starter: `def cold_item_factors(Y, M, item_cat):
    pass

def trending_scores(train, n_items=N_ITEMS, cutoff=75, window=14):
    pass

def recommend_all(M, X, Y, trending, k=10, min_history=3):
    pass
`,
      tests: `import numpy as np
df, items = make_interactions(); tr, te = time_holdout(df); M = to_matrix(tr)
X, Y = als(M)
Y2 = cold_item_factors(Y, M, items['category'])
assert np.allclose(Y, als(M)[1]), 'do not modify Y in place'
cold = np.where(M.sum(axis=0) == 0)[0]
c = items['category'].to_numpy()
i0 = cold[0]; warm = (c == c[i0]) & (M.sum(axis=0) > 0)
assert np.allclose(Y2[i0], Y[warm].mean(axis=0))
tr_ = trending_scores(tr)
assert tr_.shape == (240,) and tr_.sum() == (tr['day'] >= 61).sum()
T = ground_truth(te, np.where(M.sum(axis=1) >= 3)[0])
pairs = [(u, i) for u, r in T.items() for i in r if i in set(cold)]
def cold_recall(recs):
    return sum(i in set(recs[u]) for u, i in pairs) / len(pairs)
before, after = top_k(X @ Y.T, M), recommend_all(M, X, Y2, tr_)
assert cold_recall(before) == 0 and cold_recall(after) > 0.05
assert evaluate(after, T)['precision'] >= evaluate(before, T)['precision'] - 0.005
TN = ground_truth(te, np.where(M.sum(axis=1) == 0)[0])
assert len(TN) == 60
assert evaluate(after, TN)['precision'] > 1.5 * evaluate(top_k(X @ Y2.T, M), TN)['precision']
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Explains implicit feedback, the time-based holdout, and the choice to evaluate discovery of new products rather than repeats.',
    'Reports precision@10, recall@10, MAP and nDCG for popularity, item-item and ALS on the same users, with the worked metric example checked.',
    'Derives the ALS update, explains the confidence weighting and why the sum includes unobserved pairs, and notes how hyperparameters should be tuned without touching the test set.',
    'Measures cold-start handling separately for new products and new users, with before and after numbers.',
    'Discusses what offline metrics miss (position bias, diversity, novelty, business rules) and proposes an A/B test with a primary metric.',
  ],
  stretch: [
    'Tune factors, reg and alpha on a validation window (days 60 to 74, training on days before 60), then retrain and report the test result once.',
    'Add catalogue coverage (share of products recommended to anyone) and intra-list diversity by category, and compare item-item with ALS.',
    'Replace the dense matrices with scipy.sparse and the hand-written ALS with the implicit library, and time both on a 50,000-user simulation.',
    'Production version: train nightly in Spark MLlib ALS or a two-tower model, store item vectors in a vector index such as FAISS for candidate retrieval, re-rank with business rules, and log impressions so the next model can correct for position bias.',
  ],
  tools: ['implicit', 'Spark MLlib ALS', 'FAISS', 'TensorFlow Recommenders', 'Redis', 'MLflow'],
};
