// Portfolio project (course 'ai'): support-ticket routing with active learning.
export default {
  id: 'proj-ticket-routing',
  course: 'ai',
  title: 'Support-ticket routing with active learning: more accuracy per label',
  domain: 'business',
  level: 'Intermediate',
  minutes: 130,
  roles: ['Machine learning engineer', 'Data scientist', 'NLP engineer'],
  skills: [
    'Text classification with TF-IDF and logistic regression',
    'Uncertainty sampling: least confidence, margin and entropy',
    'Simulating a human labeller, including label noise',
    'Learning curves and labels-to-target as a budget metric',
    'Comparing strategies fairly over several seeds',
    'Writing an automated production-readiness checklist',
  ],
  trend: `Support teams route tickets with classifiers, and many now use a language model to draft labels or replies. In both cases the expensive input is human-verified labels, so teams choose which examples people label: active learning is built into common annotation tools, and the same uncertainty scores decide which model outputs a person should review.`,
  brief: `You are the first machine learning engineer at a mid-sized online retailer. Every day the support inbox receives tickets about billing, technical problems, accounts, shipping and returns. Agents currently triage the inbox by hand before anyone starts solving problems.

Marcus Reid, head of customer operations, can spare two senior agents for a short labelling sprint. Their time is expensive, so his question is not just "can you build a router?" but **"how few labels do you need, and which tickets should my people label?"**

You will answer it with an experiment:

1. Prepare an unlabelled pool of 2,000 tickets and a randomly chosen, fully labelled test set of 500.
2. Start from 10 labelled tickets (two per category).
3. Compare two ways of choosing the next tickets to label: at random, and by **uncertainty sampling**, where the model asks for labels on the tickets it is least sure about.
4. Report learning curves, the number of labels each method needs to reach a target accuracy, and a production-readiness checklist.

The labeller is simulated: it reveals the true category, optionally with noise, so you can run the sprint many times in seconds. In a real system the classifier might be a fine-tuned transformer, or a language model whose uncertain outputs are sent to agents; the selection logic is the same.

**Deliverable:** the learning-curve comparison, labels-to-target for each strategy, the readiness checklist, and a recommendation to Marcus on the size of the labelling sprint.

*All tickets are synthetic.*`,
  data: `The step 1 setup defines make_tickets(n=2500, seed=11). Each ticket joins two filler phrases ("please help", "order 4471", "this is urgent"...), one or two phrases specific to its category, and in 30% of tickets one phrase from a random category, as when a customer mentions both a failed payment and a late parcel. Some phrases overlap on purpose: a refund can be a billing or a returns ticket. Categories are balanced at about 500 tickets each.`,
  steps: [
    { h: 'Step 1: Pool, test set and the full-label ceiling', md: `The setup provides **make_tickets()** and **CATEGORIES**. Write:

- **make_classifier()**: LogisticRegression(C=10, max_iter=1000). With very few labels, weaker regularisation (larger C) lets the model use the little evidence it has.
- **prepare(seed=11)**: build the tickets, split off a test set with train_test_split(df, test_size=500, stratify=df['category'], random_state=0), reset both indexes, fit a TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True) on the **pool texts only**, and return a dict with 'pool', 'test', 'vec', 'X_pool', 'y_pool', 'X_test' and 'y_test' (labels as numpy arrays).
- **upper_bound(D)**: test accuracy when every pool ticket is labelled.

Fitting the vectoriser on unlabelled pool text is legitimate: it uses no labels, and in production you always have the unlabelled inbox. Fitting it on the test texts is not, because the test set stands in for future tickets.

The upper bound, about 0.93, is the target the sprint chases. Every later number is read as "how close to the ceiling, for how many labels".`,
      setup: `import numpy as np
import pandas as pd

CATEGORIES = ['billing', 'technical', 'account', 'shipping', 'returns']
KEYWORDS = {
    'billing': ['charged twice', 'invoice', 'refund of the fee', 'payment failed', 'card was declined', 'subscription price',
                'unexpected charge', 'billing address', 'VAT receipt', 'direct debit'],
    'technical': ['app crashes', 'error code 503', 'page will not load', 'cannot connect', 'bug in the checkout',
                  'login button does nothing', 'sync is broken', 'very slow', 'update failed', 'blank screen'],
    'account': ['reset my password', 'change my email', 'delete my account', 'two-factor code', 'account locked',
                'update my profile', 'username taken', 'merge two accounts', 'verify my identity', 'close the account'],
    'shipping': ['parcel has not arrived', 'tracking number', 'delivered to the wrong address', 'courier', 'delivery date',
                 'stuck in customs', 'package damaged in transit', 'express shipping', 'missing parcel', 'collection point'],
    'returns': ['return label', 'send it back', 'wrong size', 'exchange for another colour', 'faulty item',
                'return window', 'refund for the item', 'item not as described', 'return policy', 'drop-off for returns'],
}
FILLER = ['hello', 'hi team', 'please help', 'this is urgent', 'thanks in advance', 'I have been waiting a week',
          'order 4471', 'I already emailed', 'not happy', 'can someone call me', 'my order', 'as soon as possible']

def make_tickets(n=2500, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        cat = CATEGORIES[rng.integers(5)]
        words = list(rng.choice(FILLER, size=2, replace=False))
        words += list(rng.choice(KEYWORDS[cat], size=int(rng.integers(1, 3)), replace=False))
        if rng.random() < 0.3:
            words.append(rng.choice(KEYWORDS[CATEGORIES[rng.integers(5)]]))
        text = ' '.join(str(words[j]) for j in rng.permutation(len(words)))
        rows.append((f'T{i:05d}', text, cat))
    return pd.DataFrame(rows, columns=['ticket_id', 'text', 'category'])
`,
      starter: `from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def make_classifier():
    pass

def prepare(seed=11):
    return {}

def upper_bound(D):
    return 0.0
`,
      tests: `D = prepare()
assert D['X_pool'].shape[0] == 2000 and D['X_test'].shape[0] == 500
assert len(D['y_pool']) == 2000 and set(D['y_test']) == set(CATEGORIES)
assert not set(D['pool']['ticket_id']) & set(D['test']['ticket_id'])
assert D['X_pool'].shape[1] == D['X_test'].shape[1] == len(D['vec'].vocabulary_)
assert make_classifier().C == 10
u = upper_bound(D)
assert 0.9 < u < 0.97, u
print('All tests passed!')
`,
    },
    { h: 'Step 2: Seed set and a simulated labeller', md: `Write **seed_set(y, per_class=2, seed=0)**: with np.random.default_rng(seed), for each category in CATEGORIES order, choose per_class pool indexes of that category without replacement, and return them as one list of ints.

In real life you do not know the categories of unlabelled tickets, so how is this fair? A team usually starts with a handful of examples per category written or found by the domain experts. Seeding with every class matters: a classifier that has never seen a class cannot be uncertain about it, so uncertainty sampling alone may never discover it. This is the **cold-start problem**.

Write **make_labeller(y_true, noise=0.0, seed=0)** that returns a function label(indices). It returns y_true at those indices, except that each label is, with probability noise, replaced by a category drawn at random from CATEGORIES (which may happen to be the right one). Use one generator created inside make_labeller so the sequence of mistakes is reproducible.

Real agents disagree with each other; noise lets you test whether your strategy still works when they do. A senior reviewer also checks that the labeller is the **only** route from the model code to y_pool, so the experiment cannot cheat.`,
      starter: `def seed_set(y, per_class=2, seed=0):
    return []

def make_labeller(y_true, noise=0.0, seed=0):
    def label(indices):
        return None
    return label
`,
      tests: `import numpy as np
D = prepare()
s = seed_set(D['y_pool'])
assert len(s) == 10 and len(set(s)) == 10 and all(isinstance(i, int) for i in s)
assert [D['y_pool'][i] for i in s] == [c for c in CATEGORIES for _ in range(2)]
assert seed_set(D['y_pool']) == s and seed_set(D['y_pool'], seed=1) != s
assert len(seed_set(D['y_pool'], per_class=4)) == 20
clean = make_labeller(D['y_pool'])
assert list(clean([0, 5, 9])) == list(D['y_pool'][[0, 5, 9]])
noisy = make_labeller(D['y_pool'], noise=0.5, seed=3)
got = noisy(np.arange(2000))
wrong = (got != D['y_pool']).mean()
assert 0.33 < wrong < 0.47, wrong
assert set(got) <= set(CATEGORIES)
assert np.array_equal(make_labeller(D['y_pool'], noise=0.5, seed=3)(np.arange(2000)), got)
print('All tests passed!')
`,
    },
    { h: 'Step 3: Uncertainty scores and batch selection', md: `Given a probability matrix P (one row per ticket), each score is higher when the model is less sure:

- **least_confidence(P)** = 1 − max probability
- **margin_score(P)** = 1 − (largest probability − second largest); a small gap between the top two classes means the model is torn between two queues
- **entropy_score(P)** = −Σ p log p, with p clipped to at least 1e-12

Put them in **SCORERS = {'least_confidence': ..., 'margin': ..., 'entropy': ...}**.

Then write **select_batch(model, X_pool, unlabelled, k, strategy, rng)** that returns a list of k pool indexes (ints) taken from unlabelled:

- for 'random': rng.choice(unlabelled, size=k, replace=False)
- otherwise: score predict_proba(X_pool[unlabelled]) with SCORERS[strategy] and take the k highest, using np.argsort(-scores, kind='stable') so ties are resolved the same way on every run

Why batches? Retraining after every single label is too slow when people label in sessions. The known weakness of top-k uncertainty is redundancy: ten near-identical confusing tickets teach little more than one. Mention it in your write-up; a stretch goal fixes it.`,
      starter: `def least_confidence(P):
    pass

def margin_score(P):
    pass

def entropy_score(P):
    pass

SCORERS = {}

def select_batch(model, X_pool, unlabelled, k, strategy, rng):
    return list(unlabelled[:k])
`,
      tests: `import numpy as np
P = np.array([[0.9, 0.05, 0.05], [0.5, 0.45, 0.05], [0.4, 0.3, 0.3], [1 / 3, 1 / 3, 1 / 3]])
assert np.allclose(least_confidence(P), [0.1, 0.5, 0.6, 2 / 3])
assert np.allclose(margin_score(P), [0.15, 0.95, 0.9, 1.0])
assert np.allclose(entropy_score(P)[3], np.log(3)) and entropy_score(P)[0] < entropy_score(P)[2]
assert entropy_score(np.array([[1.0, 0.0, 0.0]]))[0] < 1e-9
D = prepare()
seed = seed_set(D['y_pool'])
m = make_classifier().fit(D['X_pool'][seed], D['y_pool'][seed])
un = np.setdiff1d(np.arange(2000), seed)
pick = select_batch(m, D['X_pool'], un, 15, 'margin', np.random.default_rng(0))
assert len(pick) == 15 and len(set(pick)) == 15 and not set(pick) & set(seed)
sc = margin_score(m.predict_proba(D['X_pool'][un]))
assert min(margin_score(m.predict_proba(D['X_pool'][pick]))) >= np.sort(sc)[-15] - 1e-12
r = select_batch(m, D['X_pool'], un, 15, 'random', np.random.default_rng(0))
assert r == [int(i) for i in np.random.default_rng(0).choice(un, size=15, replace=False)]
print('All tests passed!')
`,
    },
    { h: 'Step 4: The active learning loop', md: `Write **active_learning(D, strategy, rounds=10, batch=15, seed=0, noise=0.0)** returning (curve, model, labelled_idx):

1. labeller = make_labeller(D['y_pool'], noise, seed + 1); rng = np.random.default_rng(seed + 100).
2. Start with idx = seed_set(D['y_pool'], seed=seed) and their labels from the labeller.
3. For r = 0 to rounds: fit make_classifier() on X_pool[idx] with the labeller's labels; append (len(idx), test accuracy) to curve; stop after the last round; otherwise select a batch from the indexes not yet in idx, ask the labeller for their labels, and extend idx and the label list.

With the defaults the curve has 11 points, from 10 to 160 labels.

Note two things a reviewer looks for. The model is always trained on the **labeller's** labels, never on y_pool, so noisy labels hurt the way they would in real life. And the test set is a random sample, never the actively chosen tickets: the active set is deliberately unrepresentative (it is full of hard cases), so accuracy measured on it would be misleadingly low and useless for comparing strategies.`,
      starter: `def active_learning(D, strategy, rounds=10, batch=15, seed=0, noise=0.0):
    curve, model, idx = [], None, []
    return curve, model, idx
`,
      tests: `import numpy as np
D = prepare()
curve, model, idx = active_learning(D, 'margin')
assert len(curve) == 11 and [n for n, _ in curve] == list(range(10, 161, 15))
assert len(idx) == 160 and len(set(idx)) == 160
assert curve[0][1] < 0.6 and curve[-1][1] > 0.88, curve
assert abs(curve[-1][1] - model.score(D['X_test'], D['y_test'])) < 1e-12
c2, _, idx2 = active_learning(D, 'margin')
assert c2 == curve and idx2 == idx, 'the loop must be reproducible'
cr, _, idr = active_learning(D, 'random')
assert idr[:10] == idx[:10] and idr[10:] != idx[10:]
cn, _, _ = active_learning(D, 'margin', noise=0.3)
assert cn[-1][1] < curve[-1][1], 'noisy labels should cost accuracy'
print('All tests passed!')
`,
    },
    { h: 'Step 5: Random versus active, fairly compared', md: `One run proves little: the seed set and the random batches are luck. Write:

- **mean_curve(D, strategy, seeds=(0, 1), ...)**, passing any extra keyword arguments on to active_learning: run it for each seed and average the accuracies point by point, returning [(n_labels, mean_accuracy), ...].
- **area_under_curve(curve)**: the mean accuracy over the points, a single summary of the whole curve.
- **labels_to_reach(curve, target)**: the first n_labels whose accuracy is at least target, or None.
- **compare_strategies(D, target=0.88)**: for 'random' and 'margin', a dict with 'curve', 'area' and 'labels_to_target'.

Expect margin sampling to reach 0.88 accuracy with roughly 85 labels and random sampling to need about 115, and margin's curve to sit above random's at every budget from 40 labels on. Translate that for Marcus: at the target, active selection saves about a quarter of the labelling sprint.

Be precise about what this shows. On this data, with this model and two seeds, uncertainty sampling wins. It does not always: with very noisy labels, heavy class imbalance or a poor seed set, it can chase outliers and lose to random. That is why you keep random sampling as the baseline in the comparison and run more seeds before committing a budget.`,
      starter: `def mean_curve(D, strategy, seeds=(0, 1), **kw):
    return []

def area_under_curve(curve):
    return 0.0

def labels_to_reach(curve, target):
    return None

def compare_strategies(D, target=0.88):
    return {}
`,
      tests: `toy = [(10, 0.5), (25, 0.8), (40, 0.9)]
assert abs(area_under_curve(toy) - 2.2 / 3) < 1e-12
assert labels_to_reach(toy, 0.8) == 25 and labels_to_reach(toy, 0.95) is None
D = prepare()
mc = mean_curve(D, 'random', seeds=(0,))
assert mc == active_learning(D, 'random', seed=0)[0]
r = compare_strategies(D)
assert set(r) == {'random', 'margin'}
assert r['margin']['area'] > r['random']['area'] + 0.02, (r['margin']['area'], r['random']['area'])
lm, lr = r['margin']['labels_to_target'], r['random']['labels_to_target']
assert lm is not None and (lr is None or lm < lr), (lm, lr)
assert all(a >= b - 0.005 for (_, a), (_, b) in zip(r['margin']['curve'][2:], r['random']['curve'][2:]))
print('All tests passed!')
`,
    },
    { h: 'Step 6: A production-readiness checklist', md: `Before the router touches live tickets, it has to pass checks that anyone on the team can rerun. Write **readiness_report(D, model, labelled_idx, upper, min_recall=0.8, max_gap=0.03, fallback_below=0.5, max_fallback=0.2)** returning 'accuracy', 'per_class_recall' (dict over CATEGORIES), 'weakest_class', 'fallback_rate' (share of test tickets whose top probability is below fallback_below; these would go to a general queue), 'n_labels', 'checks' and 'ready' (True only if every check passes). The checks:

- 'holdout_matches_pool': each category's share in the test set is within 0.02 of its share in the pool, evidence the test set is a random sample
- 'every_class_labelled': at least 5 labelled tickets per category (look them up in y_pool for this audit)
- 'min_class_recall': every category's test recall is at least min_recall
- 'close_to_full_labels': upper − accuracy ≤ max_gap
- 'fallback_rate_ok': fallback_rate ≤ max_fallback

Expect the margin model with 160 labels to pass and the random model with 160 labels to fail on the gap to the ceiling. A checklist written as code becomes a gate in the deployment pipeline. Add items it cannot automate to your write-up: who owns the general queue, how agents correct a wrong route (those corrections are your next labels), and how often you retrain.`,
      starter: `from sklearn.metrics import recall_score

def readiness_report(D, model, labelled_idx, upper, min_recall=0.8, max_gap=0.03, fallback_below=0.5, max_fallback=0.2):
    return {'ready': True, 'checks': {}}
`,
      tests: `D = prepare()
u = upper_bound(D)
_, m, idx = active_learning(D, 'margin')
rep = readiness_report(D, m, idx, u)
for k in ['accuracy', 'per_class_recall', 'weakest_class', 'fallback_rate', 'n_labels', 'checks', 'ready']:
    assert k in rep, k
assert set(rep['checks']) == {'holdout_matches_pool', 'every_class_labelled', 'min_class_recall', 'close_to_full_labels', 'fallback_rate_ok'}
assert set(rep['per_class_recall']) == set(CATEGORIES) and rep['weakest_class'] in CATEGORIES
assert rep['n_labels'] == 160 and 0 <= rep['fallback_rate'] <= 0.3
assert bool(rep['ready']) is True, rep['checks']
_, mr, idr = active_learning(D, 'random')
rr = readiness_report(D, mr, idr, u)
assert rr['checks']['close_to_full_labels'] is False and rr['ready'] is False
_, m0, id0 = active_learning(D, 'margin', rounds=0)
r0 = readiness_report(D, m0, id0, u)
assert r0['checks']['every_class_labelled'] is False and r0['ready'] is False
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'States the question as accuracy per label, and shows the full-label ceiling as the target.',
    'Plots random and margin learning curves averaged over seeds on a random hold-out set, and reports labels-to-target for each.',
    'Explains cold start, why the actively chosen tickets must never be the test set, and when uncertainty sampling can lose to random.',
    'Tests robustness with a noisy labeller and reports what happens.',
    'Presents the readiness checklist with pass or fail for each model, and lists the operational items that cannot be automated.',
    'Gives Marcus a concrete recommendation: how many labels, which tickets, and how corrections from agents feed the next round.',
  ],
  stretch: [
    'Reduce redundancy in batches: pick the top 60 by margin, cluster them with KMeans into 15 groups, and label the most uncertain ticket in each cluster. Compare with plain margin sampling.',
    'Run five seeds and show the spread of each curve as a band; check whether the advantage of margin sampling survives noise of 0.2.',
    'Use a sentence-embedding model on your own machine in place of TF-IDF and see whether the curves move closer together.',
    'At production scale, connect the selection step to an annotation tool such as Label Studio or Argilla, log every label with the annotator ID, and measure agreement between annotators on a shared sample.',
  ],
  tools: ['scikit-learn', 'Label Studio', 'Argilla', 'modAL', 'Hugging Face Transformers', 'MLflow'],
};
