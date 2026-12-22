// Deep Learning course project: a numpy MLP for diabetes-risk screening.
export default {
  level: "Intermediate", roles: ["ML engineer", "Data scientist (health)"], skills: ["Neural network from scratch", "Backpropagation and gradient checks", "Adam optimiser", "Recall-targeted thresholds", "Honest comparison with a baseline"], trend: "Screening models in health systems must meet a recall target and be compared honestly against simple baselines before anyone trusts a neural network.", tools: ["PyTorch", "scikit-learn"],
  id: 'proj-dl',
  course: 'dl',
  title: `A neural network from scratch for diabetes-risk screening`,
  domain: 'medicine',
  minutes: 120,
  brief: `A primary-care network wants to invite adults for a confirmatory blood test (HbA1c or fasting glucose) if they are at high risk of undiagnosed type 2 diabetes. The clinical lead, Dr Okafor, asks your team a precise question: using five routinely recorded measurements, can a small neural network flag at least 90% of the people who turn out to have diabetes, and how many people without diabetes would be sent for a test as a result? She also wants to know whether the network is worth its extra complexity compared with the logistic regression the practice's statisticians already understand.

You will build the whole pipeline in numpy, with no deep-learning library, so that every step can be audited:

1. Generate a seeded synthetic patient cohort and split it into training and test sets.
2. Standardise the features using training statistics only.
3. Build a two-hidden-layer MLP with ReLU hidden units and a sigmoid output.
4. Write the binary cross-entropy loss and backpropagation, and verify the gradients numerically.
5. Train with mini-batch Adam.
6. Choose a screening threshold for 90% recall, evaluate it on the test set, compare with scikit-learn's logistic regression, and write down the limitations a clinician must know.

**Deliverable.** The working code, a short table of test-set AUC, recall and specificity for both models at their screening thresholds, and a half-page note to Dr Okafor that recommends a model and states its limitations in plain language.

The data are synthetic. That is deliberate: you can build and test a complete pipeline without patient data, and you must say so in your note. Nothing in this project measures real-world performance.`,
  data: `The cohort is generated in step 1 with np.random.default_rng(0), so everyone gets the same 4,000 patients.

| feature | how it is generated |
|---|---|
| age (years) | uniform between 25 and 80 |
| BMI (kg/m²) | normal, mean 28, sd 5, clipped to 16–50 |
| glucose (mg/dL, random) | normal, mean 100, sd 18, plus 0.6 × (BMI − 28), clipped to 60–220 |
| systolic blood pressure (mmHg) | normal, mean 122, sd 14, plus 0.3 × (age − 50), clipped to 85–200 |
| family history | 1 with probability 0.3, else 0 |

The true risk is a logistic function of a score z that is mostly additive (older age, higher BMI, glucose and blood pressure, and a family history all raise it) but has two nonlinear parts: an extra rise when glucose is above 115 **and** BMI is above 30, and a gentle flattening of the age effect at older ages (a negative quadratic term). Each patient's label is then drawn at random from that probability, so even a perfect model cannot reach an AUC of 1. About 19% of the cohort is positive. Patients are split 75/25 into training (3,000) and test (1,000) sets with a second seeded permutation.`,
  steps: [
    { h: `Step 1. Generate the cohort and split it`, md: `Write **make_data(n=4000, seed=0)** that returns X with columns [age, bmi, glucose, sbp, family_history] (shape (n, 5)) and labels y (shape (n,), values 0.0 or 1.0), following the table in the data section exactly:

~~~text
age     = rng.uniform(25, 80, n)
bmi     = clip(rng.normal(28, 5, n), 16, 50)
glucose = clip(rng.normal(100, 18, n) + 0.6 (bmi − 28), 60, 220)
sbp     = clip(rng.normal(122, 14, n) + 0.3 (age − 50), 85, 200)
family  = (rng.random(n) < 0.3) as float
z = −2.0 + 0.04 (age − 50) + 0.05 (bmi − 28) + 0.03 (glucose − 100)
    + 0.015 (sbp − 122) + 0.8 family
    + 0.06 · max(glucose − 115, 0) · [bmi > 30]
    − 0.0008 (age − 50)²
y = (rng.random(n) < sigmoid(z)) as float
~~~

Draw the random numbers in exactly that order from one generator, so that your cohort matches everyone else's.

Then write **train_test_split_idx(n, test_frac=0.25, seed=1)**: permute range(n) with np.random.default_rng(seed).permutation(n), use the first round(n · test_frac) indices as the test set and the rest as training, and return (train_idx, test_idx). Finally create X, y, X_train, X_test, y_train and y_test at the top level.

Look at the prevalence and at the mean glucose of positives versus negatives before moving on. Real projects start with this kind of sanity check.`,
      starter: `import numpy as np

FEATURES = ['age', 'bmi', 'glucose', 'sbp', 'family_history']

def make_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    # TODO: generate age, bmi, glucose, sbp, family in this order, then z and y
    return None, None

def train_test_split_idx(n, test_frac=0.25, seed=1):
    # TODO
    return None, None

X, y = make_data()
tr, te = train_test_split_idx(4000)
# TODO: X_train, X_test, y_train, y_test
`,
      tests: `import numpy as np
assert X.shape == (4000, 5) and y.shape == (4000,), f"wrong shapes {X.shape}, {y.shape}"
assert set(np.unique(y)) <= {0.0, 1.0}
assert 0.15 < y.mean() < 0.23, f"prevalence should be about 19%, got {y.mean():.3f}"
X2, y2 = make_data()
assert np.array_equal(X, X2) and np.array_equal(y, y2), "make_data must be deterministic for a fixed seed"
assert abs(y.mean() - 0.188) < 1e-9, "draw the random numbers in the order given so the cohort matches"
assert X[:, 0].min() >= 25 and X[:, 0].max() <= 80 and X[:, 1].min() >= 16 and X[:, 2].max() <= 220
assert X[y == 1, 2].mean() > X[y == 0, 2].mean() + 5, "positives should have higher glucose"
assert X_train.shape == (3000, 5) and X_test.shape == (1000, 5) and y_train.shape == (3000,) and y_test.shape == (1000,)
tr_i, te_i = train_test_split_idx(4000)
assert len(set(tr_i) & set(te_i)) == 0 and len(tr_i) + len(te_i) == 4000, "splits must be disjoint and complete"
assert np.array_equal(X_test, X[np.random.default_rng(1).permutation(4000)[:1000]]), "test set = first 25% of the permutation"
print('All tests passed!')
`,
    },
    { h: `Step 2. Standardise with training statistics only`, md: `Age is in tens of years, glucose in hundreds of mg/dL and family history is 0 or 1. Unscaled, the glucose column would dominate the first gradient steps, exactly the problem from the optimiser lesson.

Write **fit_standardiser(X)** returning (mu, sd), the column means and standard deviations, and **apply_standardiser(X, mu, sd)** returning (X − mu) / sd. Fit on X_train only, then create Xtr and Xte by applying the same mu and sd to both sets.

Fitting the standardiser on all 4,000 patients would let the test set influence the training inputs. The effect here is small, but the habit matters: in a real deployment you will standardise next month's patients with this month's statistics, and your evaluation should do the same.`,
      starter: `def fit_standardiser(X):
    # TODO: column means and standard deviations
    return None, None

def apply_standardiser(X, mu, sd):
    # TODO
    return X

mu, sd = fit_standardiser(X_train)
Xtr = apply_standardiser(X_train, mu, sd)
Xte = apply_standardiser(X_test, mu, sd)
`,
      tests: `import numpy as np
assert np.allclose(mu, X_train.mean(axis=0)) and np.allclose(sd, X_train.std(axis=0)), "fit on the training set only"
assert np.allclose(Xtr.mean(axis=0), 0, atol=1e-9) and np.allclose(Xtr.std(axis=0), 1), "training columns should have mean 0, sd 1"
assert np.allclose(Xte, (X_test - X_train.mean(0)) / X_train.std(0)), "the test set must use the training statistics"
assert not np.allclose(Xte.mean(axis=0), 0, atol=1e-6), "test means should not be exactly 0 (they were not used for fitting)"
print('All tests passed!')
`,
    },
    { h: `Step 3. Initialise and run the network forward`, md: `The network is 5 → 16 → 8 → 1:

~~~text
z1 = X W1 + b1,    a1 = ReLU(z1)        (n, 16)
z2 = a1 W2 + b2,   a2 = ReLU(z2)        (n, 8)
z3 = a2 W3 + b3,   p = sigmoid(z3)      (n, 1), returned flattened to (n,)
~~~

Write **init_mlp(sizes=(5, 16, 8, 1), seed=0)** that returns a dict with keys 'W1', 'b1', 'W2', 'b2', 'W3', 'b3'. Use He initialisation, the right choice for ReLU layers: W_l drawn from rng.normal(0, sqrt(2 / fan_in), (fan_in, fan_out)) with one generator np.random.default_rng(seed), layer by layer, and biases set to zero.

Write **sigmoid(z)** that clips z to [−30, 30] before exponentiating, so that large logits do not overflow.

Write **forward(params, X)** that returns (p, cache), where p has shape (n,) and cache = (X, z1, a1, z2, a2) holds what backpropagation will need.

This network has 5·16 + 16 + 16·8 + 8 + 8·1 + 1 = 241 parameters. Compare that with the 6 of a logistic regression on the same features; you will see in step 6 whether the extra 235 buy anything.`,
      starter: `def init_mlp(sizes=(5, 16, 8, 1), seed=0):
    rng = np.random.default_rng(seed)
    params = {}
    # TODO: He-initialised W1..W3 and zero biases b1..b3
    return params

def sigmoid(z):
    # TODO: clip, then 1 / (1 + exp(-z))
    return z

def forward(params, X):
    # TODO: two ReLU layers and a sigmoid output; return p (n,) and the cache
    return None, None
`,
      tests: `import numpy as np
P = init_mlp()
assert [P[k].shape for k in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']] == [(5, 16), (16,), (16, 8), (8,), (8, 1), (1,)], "wrong parameter shapes"
assert sum(v.size for v in P.values()) == 241
assert all(np.all(P[k] == 0) for k in ['b1', 'b2', 'b3']), "biases start at zero"
big = init_mlp((1000, 400, 8, 1), seed=3)
assert abs(big['W1'].std() / np.sqrt(2 / 1000) - 1) < 0.03, "use He initialisation: std = sqrt(2 / fan_in)"
assert np.array_equal(init_mlp()['W2'], init_mlp()['W2']), "initialisation must be seeded"
assert np.isfinite(sigmoid(np.array([-1000.0, 1000.0]))).all() and np.isclose(sigmoid(np.array(0.0)), 0.5)
p, cache = forward(P, Xtr[:50])
assert p.shape == (50,), f"p should have shape (50,), got {p.shape}"
assert np.all((p > 0) & (p < 1))
assert len(cache) == 5 and cache[1].shape == (50, 16) and cache[4].shape == (50, 8)
a1 = np.maximum(Xtr[:50] @ P['W1'] + P['b1'], 0); a2 = np.maximum(a1 @ P['W2'] + P['b2'], 0)
assert np.allclose(p, 1 / (1 + np.exp(-(a2 @ P['W3'] + P['b3']).ravel()))), "forward pass does not match the equations"
print('All tests passed!')
`,
    },
    { h: `Step 4. Loss and backpropagation, checked numerically`, md: `Write **bce_loss(p, y, eps=1e-12)**, the mean binary cross-entropy −mean(y log p + (1 − y) log(1 − p)), clipping p to [eps, 1 − eps].

Write **backward(params, cache, p, y)** that returns a dict of gradients with the same keys and shapes as params. You derived these in level 1; for a sigmoid output with cross-entropy the output error is particularly simple:

~~~text
dz3 = (p − y) / n                      shape (n, 1)
dW3 = a2ᵀ dz3,       db3 = sum of dz3 over rows
dz2 = (dz3 W3ᵀ) ⊙ [z2 > 0]
dW2 = a1ᵀ dz2,       db2 = sum of dz2 over rows
dz1 = (dz2 W2ᵀ) ⊙ [z1 > 0]
dW1 = Xᵀ dz1,        db1 = sum of dz1 over rows
~~~

The tests compare your gradients with centred finite differences, (L(θ + h) − L(θ − h)) / 2h, for several individual parameters. If one layer fails and the others pass, the bug is in that layer's line. Run your own check the same way whenever you write a backward pass by hand: it is the cheapest bug detector in deep learning.`,
      starter: `def bce_loss(p, y, eps=1e-12):
    # TODO
    return 0.0

def backward(params, cache, p, y):
    X, z1, a1, z2, a2 = cache
    # TODO: gradients for W1, b1, W2, b2, W3, b3
    return {k: np.zeros_like(v) for k, v in params.items()}
`,
      tests: `import numpy as np
assert np.isclose(bce_loss(np.array([0.9, 0.2]), np.array([1.0, 0.0])), 0.164252, atol=1e-5), "BCE of p=[0.9,0.2], y=[1,0] is 0.1643"
assert np.isfinite(bce_loss(np.array([0.0, 1.0]), np.array([1.0, 0.0]))), "clip p to avoid log(0)"
P = init_mlp(seed=7)
for k in P:
    if k.startswith('b'):
        P[k] = np.random.default_rng(11).normal(0, 0.1, P[k].shape)
Xs, ys = Xtr[:40], y_train[:40]
p, cache = forward(P, Xs)
G = backward(P, cache, p, ys)
assert all(G[k].shape == P[k].shape for k in P), "each gradient must match its parameter's shape"
h = 1e-6
for k, idx in [('W1', (2, 3)), ('W1', (4, 10)), ('b1', (5,)), ('W2', (7, 1)), ('b2', (3,)), ('W3', (2, 0)), ('b3', (0,))]:
    old = P[k][idx]
    P[k][idx] = old + h; lp = bce_loss(forward(P, Xs)[0], ys)
    P[k][idx] = old - h; lm = bce_loss(forward(P, Xs)[0], ys)
    P[k][idx] = old
    num = (lp - lm) / (2 * h)
    assert abs(num - G[k][idx]) < 1e-6 + 1e-4 * abs(num), f"gradient check failed for {k}{idx}: numeric {num:.3e}, analytic {G[k][idx]:.3e}"
print('All tests passed!')
`,
    },
    { h: `Step 5. Train with mini-batch Adam`, md: `Write **train(X, y, epochs=40, batch=64, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, seed=0)** that returns (params, history):

- Start from init_mlp(seed=seed), and create zero arrays m[k] and v[k] for every parameter.
- Use one generator rng = np.random.default_rng(seed). In each epoch shuffle with order = rng.permutation(len(y)) and walk through it in mini-batches of size batch (the last one may be smaller).
- For each mini-batch: forward, backward, increase the global step t by 1 (starting from 0, so the first update uses t = 1), then apply the Adam update from lesson dl-2-1 to every parameter.
- history starts with the full-training-set loss before any update, and gets one more full-training-set loss after each epoch, so it has epochs + 1 entries.

Then train on Xtr and y_train and compute p_test = forward(params, Xte)[0].

The run takes about a second: 40 epochs of 47 mini-batches. Plot history if you like; you should see the loss fall quickly in the first few epochs and then flatten. Because the labels are random draws from a probability, the loss cannot go to zero; it should settle a little below 0.4.`,
      starter: `def train(X, y, epochs=40, batch=64, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, seed=0):
    params = init_mlp(seed=seed)
    history = []
    # TODO: Adam state, epoch loop with shuffled mini-batches, history of full-set losses
    return params, history

params, history = train(Xtr, y_train)
p_test = forward(params, Xte)[0]
`,
      tests: `import numpy as np
from sklearn.metrics import roc_auc_score
assert len(history) == 41, f"history should hold the initial loss plus one per epoch (41), got {len(history)}"
assert history[-1] < 0.75 * history[0], f"training loss should fall substantially: {history[0]:.3f} -> {history[-1]:.3f}"
assert history[-1] < 0.42, f"final training loss should be below 0.42, got {history[-1]:.3f}"
assert p_test.shape == (1000,)
auc = roc_auc_score(y_test, p_test)
assert auc > 0.72, f"test AUC should exceed 0.72, got {auc:.3f}"
pa, ha = train(Xtr[:500], y_train[:500], epochs=2)
pb, hb = train(Xtr[:500], y_train[:500], epochs=2)
assert np.allclose(ha, hb), "training must be reproducible for a fixed seed"
print('All tests passed!')
`,
    },
    { h: `Step 6. Screening threshold, comparison and limitations`, md: `A screening test is judged at an operating point, not by AUC alone. Dr Okafor asked for at least 90% recall (sensitivity).

1. Write **recall_specificity(y, p, thr)** returning (recall, specificity), where a patient is flagged when p >= thr. Recall = TP / (TP + FN); specificity = TN / (TN + FP).
2. Write **threshold_for_recall(y, p, target=0.9)** returning the **highest** threshold whose recall on (y, p) is at least target. Hint: sort the positives' scores from high to low; with k = ceil(target × number of positives), the k-th highest positive score is that threshold.
3. Choose thr_mlp on the **training** predictions, then compute rec_mlp, spec_mlp on the test set and auc_mlp with sklearn's roc_auc_score.
4. Fit **logreg = LogisticRegression().fit(Xtr, y_train)** from scikit-learn and repeat: thr_lr from training predictions, then rec_lr, spec_lr and auc_lr on the test set.
5. Write **LIMITATIONS**, a list of at least five plain-English sentences a clinician must read before using either model. Cover at least: that the data are synthetic; that recall on new patients is an estimate with uncertainty because the threshold was tuned on training data; the cost of false positives; calibration; missing features and subgroup performance; and which model you recommend and why.

Expect test recall a little below or above 90%: a threshold chosen on one sample does not transfer exactly to another, and with about 190 positive test patients each missed case moves recall by half a percentage point. Expect the two models to be close. The risk rule is mostly additive, which is exactly what logistic regression models well, and the nonlinear parts are small. If your network does not clearly beat logistic regression, the honest recommendation is the simpler model, and saying so is part of the deliverable.`,
      starter: `from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def recall_specificity(y, p, thr):
    # TODO
    return 0.0, 0.0

def threshold_for_recall(y, p, target=0.9):
    # TODO: highest threshold with recall >= target
    return 0.5

# TODO: thr_mlp, rec_mlp, spec_mlp, auc_mlp, then the same for logistic regression
LIMITATIONS = []
`,
      tests: `import numpy as np
yy = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0.0]); pp = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.3, 0.3, 0.1, 0.05, 0.6])
r, s = recall_specificity(yy, pp, 0.35)
assert np.isclose(r, 0.75) and np.isclose(s, 4 / 6), f"toy example: recall 0.75 and specificity 0.667, got {r}, {s}"
assert np.isclose(threshold_for_recall(yy, pp, 0.75), 0.4), "highest threshold reaching 75% recall on the toy data is 0.4"
assert np.isclose(threshold_for_recall(yy, pp, 1.0), 0.2)
p_tr = forward(params, Xtr)[0]
assert recall_specificity(y_train, p_tr, thr_mlp)[0] >= 0.9, "training recall at thr_mlp must reach 90%"
assert recall_specificity(y_train, p_tr, thr_mlp + 1e-6)[0] < 0.9, "thr_mlp should be the highest threshold reaching 90%"
assert np.isclose(rec_mlp, recall_specificity(y_test, p_test, thr_mlp)[0]) and 0.75 < rec_mlp <= 1
assert 0 < spec_mlp < 1 and 0 < spec_lr < 1
assert isinstance(logreg, LogisticRegression) and logreg.coef_.shape == (1, 5)
assert 0.70 < auc_lr < 0.9 and 0.70 < auc_mlp < 0.9
assert abs(auc_mlp - auc_lr) < 0.06, "the two models should be close on this mostly additive rule"
assert len(LIMITATIONS) >= 5 and all(isinstance(t, str) and len(t) >= 50 for t in LIMITATIONS), "write at least five substantive limitations"
text = ' '.join(LIMITATIONS).lower()
assert 'synthetic' in text, "say that the data are synthetic"
assert 'false positive' in text or 'specificity' in text, "discuss the cost of false positives"
print('All tests passed!')
`,
    },
  ],
  rubric: [
    `States clearly, in the first lines of the note, that the cohort is synthetic and that no figure measures real-world performance.`,
    `Reports test-set AUC, recall and specificity for both models at thresholds chosen on training data only, and explains the difference between the chosen recall target and the achieved test recall.`,
    `Translates the operating point into patients: for every 1,000 people screened at this prevalence, roughly how many with diabetes are flagged, missed, and how many without diabetes are sent for a confirmatory test.`,
    `Makes a reasoned recommendation between the MLP and logistic regression that weighs accuracy, interpretability, auditability and the size of any difference relative to its uncertainty.`,
    `Lists concrete limitations: threshold transfer, calibration, missing predictors, subgroup performance, dataset shift between practices, and the need for prospective or external validation before use.`,
    `Shows evidence that the implementation was verified: the numerical gradient check, a reproducible seed and a training-loss curve.`,
  ],
  stretch: [
    `Estimate the uncertainty of test recall and specificity with 1,000 bootstrap resamples of the test set and report 95% intervals for both models.`,
    `Add L2 weight decay (decoupled, as in AdamW) and early stopping on a validation split carved out of the training set; report whether either changes test AUC.`,
    `Check calibration: bin test predictions into deciles and compare mean predicted risk with the observed positive rate in each bin for both models.`,
    `Make the nonlinear part of the risk rule stronger (for example raise the glucose-BMI interaction coefficient) and find the point at which the MLP clearly outperforms logistic regression.`,
  ],
};
