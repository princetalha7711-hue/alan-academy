=== why | The best of 300 models
An online shop loses money when customers send products back. It wants to predict, for each order, whether the product will come back. A data scientist has 200 old orders to train on and 100 others to check on. She lets the computer try 300 different settings of a decision tree and keeps the best one.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(1)
def customers(n):                               # 8 facts about each order; two matter a little
    X = rng.normal(size=(n, 8))
    chance = 1 / (1 + np.exp(-(0.5 * X[:, 0] + 0.4 * X[:, 1])))
    return X, (rng.random(n) < chance).astype(int)
X, y = customers(200)
X_val, y_val = customers(100)
X_new, y_new = customers(5000)

best = None
for i in range(300):
    settings = dict(max_depth=int(rng.integers(1, 15)),
                    min_samples_leaf=int(rng.integers(1, 40)),
                    max_features=int(rng.integers(1, 9)))
    tree = DecisionTreeClassifier(**settings, random_state=i).fit(X, y)
    score = tree.score(X_val, y_val)
    if best is None or score > best[0]:
        best = (score, settings, tree)
print("settings tried: 300")
print("best score on the 100 validation orders:", round(best[0], 2))
print("the same tree on 5,000 new orders:      ", round(best[2].score(X_new, y_new), 2))
```

She reports 72% to her manager. In use, the same tree is right for 59% of the orders. Nobody made a mistake in the code. No test row was used for training. Still, the number was wrong.

The reason is the search itself. A score on 100 rows contains luck. If you look at 300 lucky and unlucky scores and take the highest one, you mostly take the luckiest one.

But without a search you may miss a much better setting. So this lesson has two halves:

1. **Search well**: where to look, how to spend a limited number of tries, and how to use what you have already learned.
2. **Report honestly**: how to measure the winner, how to compare two models fairly, and how to write down what you did.

You already know cross-validation (lesson 6) and have met `GridSearchCV` (lesson 7). All data in this lesson is invented, so that we know the truth behind it.

!def Hyperparameter tuning | The search for the settings of a learning method that give the lowest expected error on new data, estimated on rows that were not used to fit the model.

?check | The tree was never trained on the 100 validation orders. Why was its score there too high? | The 5,000 new orders came from a different shop | It was chosen because it had the highest of 300 scores on exactly these rows | A decision tree memorises every row that it has to predict | The validation rows should have been scaled first | 1 | Each score is partly luck. Taking the highest of 300 selects good luck together with good settings.

=== space | What to search, and where
A model has two kinds of numbers. The training finds the first kind. You choose the second kind before the training starts.

```python
import numpy as np
from sklearn.linear_model import Ridge
size = np.array([40, 55, 60, 75, 90])                 # flats: square metres
heat = np.array([410, 560, 575, 760, 880])            # heating cost a year, euros
X = (size - size.mean()).reshape(-1, 1)
for alpha in [0, 100, 1000]:                          # you choose alpha
    m = Ridge(alpha=alpha).fit(X, heat)               # the training finds the weight
    print(f"alpha {alpha:4}: weight {m.coef_[0]:5.2f}, intercept {m.intercept_:.0f}")
print("settings that you can change:", len(Ridge().get_params()))
```

Alpha is the price of large weights in ridge regression (lesson 6). You set it, and `fit` then finds the weight and the intercept. Another alpha leads to another weight.

| Model | Found by training | Chosen by you |
|---|---|---|
| ridge regression (lesson 6) | weights, intercept | alpha |
| decision tree (lesson 10) | questions, leaf values | depth, leaf size |
| k-nearest neighbours (lesson 7) | nothing: it stores the rows | k, the distance, the scaling |
| gradient boosting (lesson 12) | all the trees | learning rate, number and size of trees |

Why not let the training choose alpha too? Because it lowers the **training** error, and that is always lowest with no penalty at all. A setting that controls how freely a model can bend must be judged on rows that the model did not see.

!def Parameter | A number inside a model that is estimated from the training data by the learning method, such as a weight or a split point.

!def Hyperparameter | A setting of a learning method that is fixed before the training starts and is not estimated by the training itself, such as k, alpha or the depth of a tree.

?check | Which of these is a hyperparameter? | The weight of the column "distance" in a regression | The threshold in the first question of a trained tree | The minimum number of rows in a leaf | The mean that a fitted scaler subtracts from a column | 2 | You choose the leaf size before the training. The other three numbers are calculated from the training rows.

---
Most models have ten or more settings. You do not need to tune them all. Start with the one or two that change the capacity of the model the most, and leave the others at their default values.

| Model | Tune first | A range to start with | Scale |
|---|---|---|---|
| ridge, lasso | `alpha` | 0.001 to 1,000 | log |
| k-nearest neighbours | `n_neighbors` | 1 to 100 | log |
| SVM with RBF kernel | `C` and `gamma` | 0.01 to 1,000 and 0.0001 to 10 | log |
| decision tree | `min_samples_leaf` | 1 to 200 | log |
| random forest | `max_features` | 0.1 to 1 (a share of the columns) | plain |
| gradient boosting | `learning_rate` | 0.01 to 0.3 | log |

These ranges are a rule of thumb for scaled columns and tables of ordinary size. They are not laws. The next pages show how to notice that a range is wrong.

Three kinds of settings do **not** belong in the search:

- **More is not worse, only slower.** In a random forest, more trees make the result steadier. Choose as many as you can pay for.
- **The seed.** A seed is not a property of the problem. Searching for a "good seed" is searching for luck.
- **Anything that the task decides.** If the bank needs a model that it can print on one page, the tree has at most a few leaves. That is a condition, not something to optimise.

Preparation steps can be part of the search as well: how to fill missing values, or how many columns to keep. Then they must sit in the pipeline (lesson 5), so that each fold learns them again.

!def Search space | The set of all combinations of settings that a search may try: for each hyperparameter, its allowed values or its range and the scale on which values are drawn.

?check | You have time for 20 tries with a gradient boosting model. Which search space is the most sensible start? | All 15 settings of the model, two values each | Only the random seed, with 20 different values | The number of trees alone, from 1 to 20 | The learning rate and the size of the trees, over wide ranges | 3 | A few settings with a strong effect on the capacity come first. Fifteen settings with two values each would already give 32,768 combinations.

---
Many settings act by **multiplication**. Going from alpha 0.01 to 0.1 can change a model as much as going from 100 to 1,000. On such a scale, equal steps are equal **factors**: 0.01, 0.1, 1, 10, 100. This is a **log scale**.

```anim Six tries on two scales
a = np.array([0.001, 200, 400, 600, 800, 1000]); u = np.array([-3, -2, -1, 0, 1, 2, 3]); v = np.array(["0.001", "0.01", "0.1", "1", "10", "100", "1000"], dtype=object)
F("Alpha may lie between 0.001 and 1,000. Six tries with equal distances look like this.", T("np.linspace(0.001, 1000, 6)"), P("alpha", a))
F("Only one try is below 200. All the small values between 0.001 and 200 are missed.", T("equal distances"), P("alpha", a, hl=np.array([1, 0, 0, 0, 0, 0], bool)))
F("Now use powers of ten. First take equal steps for the exponent.", T("u = [-3, -2, -1, 0, 1, 2, 3]"), P("exponent u", u))
F("Then calculate 10 to the power u. Every step multiplies alpha by 10.", T("10 ** u"), P("exponent u", u), O("→"), P("alpha", v, mark=np.ones(7, bool)))
F("For a random try, draw the exponent between −3 and 3. Here it is 0.7.", T("10 ** 0.7"), P("u", 0.7, hl=True), O("→"), P("alpha", 5.01, mark=True))
```

!formula Log-uniform draw | `value = 10^u`, where u is drawn uniformly between log₁₀(low) and log₁₀(high), and low and high are the two ends of the range (both above 0). Every factor of 10 inside the range then has the same chance.

```python
import numpy as np
from scipy.stats import uniform, loguniform
plain = uniform(0.001, 999.999).rvs(1000, random_state=0)      # start, width
logs = loguniform(0.001, 1000).rvs(1000, random_state=0)       # low, high
by_hand = 10 ** np.random.default_rng(0).uniform(-3, 3, 1000)  # the same idea in NumPy
edges = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
print("range           plain   log   by hand")
for a, b in zip(edges[:-1], edges[1:]):
    n = [int(((v >= a) & (v < b)).sum()) for v in (plain, logs, by_hand)]
    print(f"{a:g} to {b:g}".ljust(15), f"{n[0]:5} {n[1]:5} {n[2]:8}")
```

With plain drawing, 902 of the 1,000 tries land between 100 and 1,000, and only one is below 1. With the log scale, every factor of ten gets about one sixth of the tries. SciPy's `loguniform(low, high)` does this for you.

!def Log-uniform distribution | The distribution of a positive number whose logarithm is uniformly distributed between two limits. Equal ratios have equal probability.

Use a plain scale when the setting is a share (0.1 to 1). For whole numbers in a wide range, draw on the log scale and round.

?check | You draw C log-uniformly between 0.01 and 100. What is the chance that C is below 1? | One half | About 1% | One quarter | About 99% | 0 | The exponent runs from −2 to 2, and C is below 1 when the exponent is below 0. That is half of the range.

---
How do you notice that a range is wrong? **Look at the edge.** A farm adviser predicts the harvest of 80 fields from 25 measurements. She tunes the alpha of a ridge model twice.

In the code, `ridge__alpha` means the setting `alpha` of the pipeline step `ridge`. The name of the step comes first, then two underscores.

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(2)
X = 0.7 * rng.normal(size=(80, 1)) + rng.normal(size=(80, 25))    # 80 fields, 25 measurements
crop = 60 + X @ rng.normal(0, 0.6, 25) + rng.normal(0, 6, 80)
model = make_pipeline(StandardScaler(), Ridge())
cv = KFold(5, shuffle=True, random_state=0)
for name, alphas in [("first range", [0.01, 0.1, 1]),
                     ("wider range", [0.01, 0.1, 1, 10, 100, 1000, 10000])]:
    s = GridSearchCV(model, {"ridge__alpha": alphas}, cv=cv,
                     scoring="neg_root_mean_squared_error").fit(X, crop)
    print(name, "| best alpha:", s.best_params_["ridge__alpha"],
          "| CV error:", round(-s.best_score_, 2))
```

In the first search the winner is the largest value on the list. That is a signal: the best value may lie outside. The wider search finds alpha 100, with neighbours on both sides that are worse, and the error falls from 6.63 to 6.23.

```figure The same errors on a plain scale and on a log scale
rng = np.random.default_rng(2); X = 0.7 * rng.normal(size=(80, 1)) + rng.normal(size=(80, 25)); y = 60 + X @ rng.normal(0, 0.6, 25) + rng.normal(0, 6, 80); f = np.arange(80) % 5
def cv(al):
    e = []
    for k in range(5):
        A, a = X[f != k], y[f != k]; m, s = A.mean(0), A.std(0); Z = (A - m) / s; w = np.linalg.solve(Z.T @ Z + al * np.eye(25), Z.T @ (a - a.mean())); e.append(np.sqrt(np.mean((y[f == k] - a.mean() - (X[f == k] - m) / s @ w) ** 2)))
    return np.mean(e)
al = 10 ** np.linspace(-2, 4, 121); e = np.array([cv(v) for v in al]); i = e.argmin(); fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.2), sharey=True)
for a, t in zip(ax, ["Plain scale: the useful\npart is squeezed", "Log scale: the valley\nis easy to see"]):
    a.plot(al, e, color="#2F5BD3", lw=2.2); a.scatter([al[i]], [e[i]], color="#1F8A4F", s=50, zorder=4); a.set_title(t, fontsize=10.5); a.set_xlabel("alpha", fontsize=11)
ax[1].set_xscale("log"); ax[1].set_xticks([.01, 1, 100, 10000]); ax[0].set_xticks([0, 5000, 10000]); ax[0].set_ylabel("CV error", fontsize=11); ax[1].annotate("lowest", (al[i], e[i]), (al[i] * .08, e[i] - .02), fontsize=10, color="#1F8A4F", ha="center", va="top"); ax[1].set_ylim(e.min() - .16, None)
```

Both charts show the same 121 errors. The green point is the lowest one.

Settings can also **depend on each other**. In boosting, a smaller learning rate needs more trees. So tune the learning rate and let early stopping choose the number of trees. For an SVM, `gamma` has no effect with a linear kernel, so search it only together with the RBF kernel.

!real Farming | An adviser who runs the same kind of model for many regions can keep one page with the range and the winner of each search. If the winners are always near one edge, the range for the next region should move.

?check | A search over min_samples_leaf from 1 to 20 chooses 20. What should you do next? | Use 20, because the search has proved that it is the best value | Extend the range above 20 and search again | Search again between 1 and 20 with another seed | Set it back to the default | 1 | The winner lies on the edge, so better values may lie outside the range.

!key Few settings, wide ranges, the right scale | Tune the settings that change the capacity. Use a log scale when factors matter. If the winner lies at the edge of the range, extend the range.

---
drill | space

=== search | Grid search and random search
**Grid search** tries every combination of the values that you list. It is simple and complete, but the number of combinations is a product.

!formula Cost of a grid search | `fits = v₁ × v₂ × ... × vₘ × k + 1`. Here vᵢ is the number of values listed for setting i, m is the number of settings, k is the number of folds, and the extra 1 is the final fit on all training rows.

Take a boosting model with four settings: 3 learning rates, 4 depths, 3 leaf sizes and 3 penalties. That is 3 × 4 × 3 × 3 = 108 combinations. With 5 folds the search needs 540 fits. At 40 seconds for each fit, it takes 6 hours. One more setting with 3 values would make it 18 hours.

This growth is another form of the curse of dimensionality (lesson 7). A second problem is less visible. In a grid of 5 × 5, you pay for 25 tries, but you see only **5 different values** of each setting. If one of the two settings hardly matters, 20 of the 25 tries repeat what you already know.

!def Grid search | A search that evaluates every combination of a fixed list of values for each hyperparameter and keeps the combination with the best validation score.

?check | A grid has 4 values for C, 5 for gamma and 2 kernels, with 5 folds and a final fit. How many fits is that? | 56 | 40 | 201 | 200, because the final fit is one of the fold fits | 2 | 4 × 5 × 2 = 40 combinations, times 5 folds is 200, plus the final fit on all training rows.

---
**Random search** draws each setting at random from its range. Every try then uses a new value of **every** setting. You also choose the number of tries yourself, whatever the number of settings.

```figure Nine tries: the grid tests three values of the important setting, random search tests nine
fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 2.4], hspace=.08, wspace=.12)); r = np.random.default_rng(5); q = np.linspace(0, 1, 200); f = lambda u: np.exp(-((u - .68) / .13) ** 2)
s = np.array([.17, .5, .83]); G = [(np.repeat(s, 3), np.tile(s, 3)), ((np.arange(9) + r.random(9)) / 9, r.permutation(9) / 9 + r.random(9) / 9)]
for j, ((u, v), t) in enumerate(zip(G, ["Grid search", "Random search"])):
    a, b = ax[0, j], ax[1, j]; a.fill_between(q, f(q), color="#EAF0FF"); a.plot(q, f(q), color="#2F5BD3", lw=1.8); a.scatter(u, f(u), s=22, color="#16171B", zorder=4); a.set_yticks([]); a.set_title(t, fontsize=11); b.scatter(u, v, s=42, color="#16171B", zorder=4)
    for z in np.unique(u): b.axvline(z, color="#B9BDC7", lw=.9)
    b.set_ylim(0, 1); b.set_xlim(0, 1); b.set_xticks([]); b.set_yticks([]); b.set_xlabel("important setting", fontsize=11)
ax[0, 0].set_ylabel("score", fontsize=10.5); ax[1, 0].set_ylabel("setting without effect", fontsize=10.5)
```

The blue curve at the top is the real score. It depends only on the important setting. The grid sees the curve at three places and misses the top. Random search sees it at nine places, and one of them is close to the top.

!def Random search | A search that draws a chosen number of combinations at random, each hyperparameter from its own distribution, evaluates them, and keeps the combination with the best validation score.

James Bergstra and Yoshua Bengio studied this in 2012. In their experiments with neural networks, random search found models as good as grid search or better in a small part of the time. Their explanation: for most data sets only a few settings really matter, and you do not know in advance which ones.

?check | One of two settings has almost no effect on the score. You can afford 36 tries. How many different values of the important setting do you test? | 6 with a 6 × 6 grid, 36 with random search | 36 with both | 18 with both | 36 with a 6 × 6 grid, 6 with random search | 0 | The grid repeats each value of the important setting six times. Random search draws a new value in each try.

---
Is random search always better? Test it. The next program invents 4,000 tuning problems with two settings between 0 and 1. The best point is somewhere unknown, and the loss grows with the squared distance from it. Both searches get 25 tries. Only one thing changes from line to line: how much the second setting matters.

```python
import numpy as np
rng = np.random.default_rng(0)
def loss(u, v, weight, bu, bv):        # u, v: two settings from 0 to 1; 0 is perfect
    return (u - bu) ** 2 + weight * (v - bv) ** 2
print("second setting      grid   random   random wins")
for weight, name in [(0.0, "does nothing"), (0.05, "matters little"), (1.0, "matters equally")]:
    bu, bv = rng.random((2, 4000, 1))              # 4,000 problems, best point unknown
    side = np.linspace(0.1, 0.9, 5)                # a 5 x 5 grid: 25 tries
    g = loss(np.repeat(side, 5), np.tile(side, 5), weight, bu, bv).min(axis=1)
    r = loss(rng.random((4000, 25)), rng.random((4000, 25)), weight, bu, bv).min(axis=1)
    print(f"{name:16} {g.mean():7.4f} {r.mean():8.4f} {np.mean(r < g):10.0%}")
```

- If the second setting does nothing, random search is on average about four times closer (0.0009 against 0.0034) and wins in 80% of the problems.
- If it matters a little, the two are about equal.
- If both settings matter equally, the **grid is better**: its points cover the square evenly, while random points leave holes.

So the rule is not "random is better". With one or two settings that you know are important, use a grid. With three or more, or when you do not know which ones matter, use random search.

!real Transport | A bus company can tune one penalty for its arrival times with a grid of ten values. For a boosting model with six settings, the same ten tries are better spent on ten random combinations.

?check | Two settings are known to matter equally, and you can afford 25 tries. What did the simulation show? | Random search wins almost always | A 5 × 5 grid was better on average | Both searches always find the same point | Neither of the two is better than a single try with the default values | 1 | An even grid covers a small space without holes. The advantage of random search comes from settings that hardly matter.

---
**How many random tries are enough?** Call a combination "good" if it belongs to the best 5% of your search space. One random try is good with a chance of 0.05, and bad with a chance of 0.95.

!formula Chance of at least one good try | `P = 1 − (1 − q)ⁿ`. Here q is the share of the search space that counts as good, n is the number of independent random tries, and P is the chance that at least one of them is good.

With q = 0.05, 10 tries give 40%, 30 tries give 79%, and 60 tries give **95%**. This does not depend on the number of settings.

!warn Best 5% of what? | The formula speaks about the best 5% of **your search space**, not about a model that is almost perfect. If the whole range is badly chosen, the best 5% is bad too. It also assumes that you can recognise the good try, and with noisy scores you often cannot.

In scikit-learn, `RandomizedSearchCV` takes a distribution for each setting and `n_iter`, the number of tries. Here a machine reports six sensor values, and an SVM (lesson 9) must recognise a fault.

```python
import numpy as np
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
rng = np.random.default_rng(5)
X = rng.normal(size=(500, 6))                                   # six sensor values of a machine
fault = (X[:, 0] ** 2 + X[:, 1] ** 2 + rng.normal(0, 0.8, 500) > 2).astype(int)
A, B, a, b = train_test_split(X, fault, test_size=0.4, random_state=0, stratify=fault)
model = make_pipeline(StandardScaler(), SVC())
space = {"svc__C": loguniform(0.01, 1000), "svc__gamma": loguniform(0.0001, 10)}
search = RandomizedSearchCV(model, space, n_iter=25, cv=5, random_state=0).fit(A, a)
print("best settings:", {k: float(f"{v:.2g}") for k, v in search.best_params_.items()})
print("CV accuracy: tuned", round(search.best_score_, 3),
      "| default settings", round(cross_val_score(model, A, a, cv=5).mean(), 3))
print("test accuracy: baseline", round(max(b.mean(), 1 - b.mean()), 3),
      "| default", round(model.fit(A, a).score(B, b), 3),
      "| tuned", round(search.score(B, b), 3))
```

Read the result with care. The search found almost the values that `SVC` uses by default here: C = 1, and gamma = 1 / 6, about 0.17. The CV accuracy is the same, 0.873. On the test rows both are far better than the baseline and equal to each other, apart from one patient unit of luck.

This is common. **Tuning often gives a small gain, and sometimes none.** A better column or a corrected label can be worth more than another 100 tries. So always include the default settings as one candidate. If the tuned model is not clearly better, you do not need it.

?check | You draw 14 random combinations. What is the chance that at least one is among the best 5% of the search space? | 5% | 70% | 95% | About 51% | 3 | 1 − 0.95 to the power 14 is 0.51. For 95% you need about 59 tries.

!key Spend tries where they teach you something | A grid is good for one or two important settings. Random search is the better start for many settings. Fix the number of tries first, and keep the default settings as a candidate.

---
drill | search

=== smart | Searching with less work
A random search gives every candidate the same time, even a hopeless one. **Successive halving** works like a sports tournament. All candidates start with few resources. The best part goes on and gets more. The resource is usually the number of training rows, but it can also be the number of trees or training rounds.

```anim A small tournament
e1 = pd.DataFrame([[14, 11, 16, 12, 10, 15]], columns=list("ABCDEF"), index=["error"]); e2 = pd.DataFrame([[10, 8, 9]], columns=list("BDE"), index=["error"]); e3 = pd.DataFrame([[7]], columns=["D"], index=["error"])
F("Six candidates, A to F. Each one is trained on only 100 rows and tested.", T("round 0: 100 rows each"), P("errors", e1))
F("Keep the best half: E, B and D. The others stop here.", T("keep 6 // 2 = 3"), P("errors", e1, mark=[(0, 1), (0, 3), (0, 4)], ghost=[(0, 0), (0, 2), (0, 5)]))
F("Double the rows. With 200 rows the order changes: D is now the best.", T("round 1: 200 rows each"), P("errors", e2, mark=[(0, 1)]))
F("One candidate is left. Train it on all 400 rows.", T("round 2: 400 rows"), P("error", e3, mark=[(0, 0)]))
F("The work: 6 × 100 + 3 × 200 + 1 × 400 = 1,600 rows. A full search needs 6 × 400 = 2,400.", T("600 + 600 + 400"), P("halving", 1600, mark=True), P("full search", 2400, hl=True))
```

!formula Successive halving | In round i = 0, 1, 2, ...: `candidates = n // f^i` and `resource = r × f^i`. Here n is the number of candidates at the start, r is the resource for each of them in round 0, f is the factor (often 3), and // means division without a remainder.

With f = 3 and 27 candidates, the rounds have 27, 9, 3 and 1 candidates. Each round costs about the same.

!def Successive halving | A search in rounds. It evaluates all candidates with a small resource, keeps only the best fraction 1/f of them, multiplies the resource by f, and repeats until the resource or the candidates run out.

In scikit-learn this is `HalvingRandomSearchCV`. It is still experimental, so a special import must switch it on. A parcel company uses it to predict delivery times. For the last setting in the space, a number below 1 means a **share** of the rows.

```python
import numpy as np
from scipy.stats import randint, uniform
from sklearn.experimental import enable_halving_search_cv  # noqa: switches the next import on
from sklearn.model_selection import HalvingRandomSearchCV, RandomizedSearchCV, KFold
from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(7)
X = rng.uniform(0, 1, (5400, 5))                      # five scaled facts about a parcel
y = 30 + 20 * X[:, 0] * X[:, 1] + 10 * (X[:, 2] > 0.6) + rng.normal(0, 4, 5400)
A, a, B, b = X[:2700], y[:2700], X[2700:], y[2700:]
space = {"max_depth": randint(1, 20), "max_features": randint(1, 6),
         "min_samples_leaf": uniform(0.001, 0.2)}     # as a share of the rows
tree = DecisionTreeRegressor(random_state=0)
same = dict(cv=KFold(3, shuffle=True, random_state=0), random_state=0,
            scoring="neg_root_mean_squared_error")
full = RandomizedSearchCV(tree, space, n_iter=27, **same).fit(A, a)
half = HalvingRandomSearchCV(tree, space, n_candidates=27, factor=3, min_resources=300,
                             max_resources=2700, **same).fit(A, a)
print("candidates in each round:", half.n_candidates_)
print("rows for each candidate: ", half.n_resources_)
work = {"random": 27 * 2700, "halving": int(np.dot(half.n_candidates_, half.n_resources_))}
for name, s in [("random", full), ("halving", half)]:
    miss = np.sqrt(np.mean((s.predict(B) - b) ** 2))
    print(f"{name:8} candidates x rows {work[name]:6}   test RMSE {miss:.2f}")
print("baseline RMSE:", b.std().round(2))
```

The third line of the output compares the work: the number of candidates times their rows. Halving needed one third of it (24,300 against 72,900) and reached the same test error.

This is not guaranteed. With four other seeds for the search, the result was the same three times. Once halving threw out the good candidates in the first round, and its test error was 4.80 instead of 4.31.

?check | Successive halving starts with 27 candidates and 200 rows each, and the factor is 3. What happens in the next round? | 9 candidates with 200 rows each | 9 candidates with 600 rows each | 24 candidates with 203 rows each | 13 candidates with 400 rows each, because the name of the method says that half of them stay | 1 | Divide the candidates by the factor and multiply the resource by it.

---
Halving assumes that a candidate that is good with few rows is also good with many. That is not always true. Here we tune k for nearest neighbours on taxi trips, by hand.

```python
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
rng = np.random.default_rng(3)
X = rng.uniform(0, 1, (2730, 3))                          # taxi trips: three scaled facts
y = 20 + 10 * np.sin(5 * X[:, 0]) + 8 * X[:, 1] + rng.normal(0, 3, 2730)
A, a, V, v = X[:2430], y[:2430], X[2430:], y[2430:]
def error(k, rows):
    m = KNeighborsRegressor(n_neighbors=k).fit(A[:rows], a[:rows])
    return np.sqrt(np.mean((m.predict(V) - v) ** 2))
alive = sorted(rng.choice(np.arange(1, 81), 27, replace=False).tolist())
tried, rows, work = alive, 90, 0
while True:
    e = {k: error(k, rows) for k in alive}
    work += rows * len(alive)
    order = sorted(alive, key=e.get)
    print(f"{rows:4} rows, {len(alive):2} candidates, best first: {order[:5]}")
    if len(alive) == 1: break
    alive, rows = order[:len(alive) // 3], rows * 3
print(f"winner of halving: k = {alive[0]}, error {error(alive[0], 2430):.2f}")
full = {k: error(k, 2430) for k in tried}
b = min(full, key=full.get)
print(f"best of the same 27 with all rows: k = {b}, error {full[b]:.2f}")
```

Halving chose k = 9. With all 2,430 rows, k = 18 is better: 3.02 against 3.08 minutes. It was removed in the third round, with 810 rows.

The reason is simple. Among 90 rows, 18 neighbours are 20% of all trips, and many of them are quite different. Among 2,430 rows, 18 neighbours are less than 1%, and all of them are close. **The best value of k grows with the number of rows.** The early rounds therefore prefer a k that is too small.

!warn Early leaders | Fast starters win the first rounds. With few rows, settings for simple or small models can look best. With few training rounds, large learning rates look best. Start with enough resource to tell good from bad, use shares instead of counts where you can, and keep more than one finalist.

!real Hospitals | A hospital that trains an image model for days can stop weak candidates after a few hours. The team should first check on old runs whether the order after a few hours agrees with the order at the end.

?check | Why did halving remove the best k? | The random seed was unlucky, and another seed would always find it | k-nearest neighbours cannot be used in a tournament | The best k with few rows is smaller than the best k with all rows | The third round had more candidates than rows | 2 | The ranking of the candidates changed with the number of rows, so an early round gave a misleading answer.

---
Random search does not learn. Try 20 ignores what tries 1 to 19 have shown. **Bayesian optimisation** uses them. It repeats four steps:

1. Fit a quick model to the finished tries. It predicts the error for settings that you have not tried yet. This helper is the **surrogate**.
2. For each untested setting, note the surrogate's guess **and** how unsure it is.
3. Try the setting that is most promising.
4. Add the real result and start again.

What is "most promising"? A low guess is promising. A very unsure guess is promising too, because the truth may be much lower. A simple rule uses both: **guess − 2 × standard deviation**. It is an optimistic view of how low the error could be.

```anim One step of a smart search
c = ["0.1", "1", "10", "100"]; g = np.array([6.9, 6.6, 6.7, 7.2]); s = np.array([.1, .0, .4, .2]); D = lambda v, n: pd.DataFrame([v], columns=c, index=[n])
F("Four values of alpha. The surrogate guesses the error of each one.", T("the guess"), P("alpha", D(g, "guess")))
F("Alpha 1 has already been tried, so its standard deviation is 0. Alpha 10 is the most uncertain.", T("how unsure is the guess?"), P("alpha", D(s, "sd"), hl=[(0, 2)]))
F("Take away two standard deviations. This is the optimistic view.", T("guess - 2 * sd"), P("alpha", D((g - 2 * s).round(1), "hope")))
F("Alpha 10 has the lowest value, although alpha 1 has the lowest guess. Try alpha 10.", T("argmin"), P("alpha", D((g - 2 * s).round(1), "hope"), mark=[(0, 2)]))
F("The real error is 6.4: better than all before. The surrogate learns from it and the next step begins.", T("add the new result"), P("real error at alpha 10", 6.4, mark=True))
```

!def Surrogate model | A cheap model that is fitted to the finished tries of a search. For any untested setting, it predicts the validation error and gives the uncertainty of this prediction.

!def Acquisition function | A rule that turns the surrogate's prediction and uncertainty into one number for each untested setting. The search tries the setting with the best number next.

Low guesses pull the search to places that are known to be good (**exploitation**). High uncertainty pulls it to unknown places (**exploration**).

?check | The best error so far is 5.0. Setting A has guess 5.1 and sd 0.1. Setting B has guess 5.4 and sd 0.5. Which one does the rule "guess − 2 × sd" try next? | A, because its guess is lower | Neither, because both guesses are above 5.0 | Both have the same value, so the rule draws at random | B, because 4.4 is lower than 4.9 | 3 | A gives 5.1 − 0.2 = 4.9 and B gives 5.4 − 1.0 = 4.4. The error at B is more uncertain, so it could be much lower.

---
Here is a real surrogate in a few lines. It is a small **Gaussian process**; lesson 23 explains it fully. The idea: settings that are close together have similar errors. So the guess is a weighted mix of the known errors, and near points count more. Far from all known points, the uncertainty is large.

We tune the alpha of the farm model again, on the log scale. Three tries are finished.

```python
import numpy as np
def surrogate(tried, errors, ask, length=1.0, noise=0.05):
    near = lambda p, q: np.exp(-(p[:, None] - q[None, :]) ** 2 / (2 * length ** 2))
    level, size = errors.mean(), errors.std()
    K = near(tried, tried) + noise ** 2 * np.eye(len(tried))
    k = near(ask, tried)
    weights = np.linalg.solve(K, k.T).T                  # how much each known point counts
    mean = level + weights @ (errors - level)
    sd = size * np.sqrt(np.maximum(1 - (weights * k).sum(axis=1), 0))
    return mean, sd
tried = np.array([-2.0, 0.5, 4.0])                       # log10(alpha) of three finished tries
errors = np.array([6.8, 6.6, 7.4])
ask = np.arange(-2, 4.5, 0.5)
mean, sd = surrogate(tried, errors, ask)
print("log10(alpha)  guess   sd   guess - 2 sd")
for q, m, s in zip(ask, mean, sd):
    print(f"{q:12.1f} {m:6.2f} {s:5.2f} {m - 2 * s:9.2f}")
print("try next:", ask[np.argmin(mean - 2 * sd)])
```

At the three finished tries, the sd is almost 0. The lowest guess is 6.60 at 0.5, but that point is already known. The rule goes to −0.5, where the guess is 6.70 and the sd is 0.25.

```figure The next try goes where the error could be lowest
t = np.array([-2., .5, 4]); e = np.array([6.8, 6.6, 7.4]); q = np.linspace(-2, 4, 200); nr = lambda p, z: np.exp(-(p[:, None] - z[None, :]) ** 2 / 2); k = nr(q, t); w = np.linalg.solve(nr(t, t) + .0025 * np.eye(3), k.T).T; m = e.mean() + w @ (e - e.mean()); s = e.std() * np.sqrt(np.maximum(1 - (w * k).sum(1), 0)); h = m - 2 * s; j = h.argmin()
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.fill_between(q, h, m + 2 * s, color="#EAF0FF"); ax.plot(q, m, color="#2F5BD3", lw=2.2); ax.plot(q, h, color="#8A92A6", lw=1.3, ls="--"); ax.scatter(t, e, color="#16171B", s=45, zorder=4); ax.scatter([q[j]], [h[j]], color="#1F8A4F", s=70, zorder=5, marker="v")
ax.annotate("next try", (q[j], h[j]), (q[j], h[j] - .16), fontsize=10.5, color="#1F8A4F", ha="center", va="top"); ax.text(2.9, 7.1, "guess", fontsize=10.5, color="#2F5BD3", ha="right", va="bottom"); ax.text(2.75, 6.36, "guess − 2 sd", fontsize=10.5, color="#6B7180"); ax.text(-1.85, 6.87, "finished try", fontsize=10.5); ax.set_ylim(5.75, 8); ax.set_xlabel("log10(alpha)", fontsize=11); ax.set_ylabel("CV error", fontsize=11)
```

The shaded band shows guess ± 2 sd. It is narrow at the finished tries and wide between them.

Many tools use another rule, the **expected improvement**.

!formula Expected improvement | `EI = (b − m) × Φ(z) + s × φ(z)` with `z = (b − m) / s`. Here b is the lowest error so far, m is the surrogate's guess, s > 0 its standard deviation, Φ(z) the share of a standard normal distribution below z, and φ(z) the height of its curve at z. The search tries the setting with the largest EI.

For example, if m equals b and s is 0.3, then z = 0 and EI = 0.3 × 0.399 = 0.12: on average this try would lower the best error by 0.12.

?check | A surrogate is very sure that a setting has an error a little above the best one so far. What does expected improvement say about this setting? | It is nearly 0, because almost no improvement is possible there | It is large, because the search always prefers points that are well known | It is negative, because the setting is worse than the best one | It cannot be calculated before the setting is tried | 0 | With a small sd and a guess above the best error, there is almost no chance of an improvement. EI is never negative.

---
Does learning from past tries pay? Compare both searches on the farm model. They share the same three random first tries.

```python
import numpy as np
rng = np.random.default_rng(2)
X = 0.7 * rng.normal(size=(80, 1)) + rng.normal(size=(80, 25))
crop = 60 + X @ rng.normal(0, 0.6, 25) + rng.normal(0, 6, 80)
fold, grid = np.arange(80) % 5, np.linspace(-2, 4, 121)          # 121 values of log10(alpha)
def cv_error(alpha):                                             # ridge, 5 folds
    e = []
    for f in range(5):
        A, a = X[fold != f], crop[fold != f]
        m, s = A.mean(axis=0), A.std(axis=0)
        Z = (A - m) / s
        w = np.linalg.solve(Z.T @ Z + alpha * np.eye(25), Z.T @ (a - a.mean()))
        guess = a.mean() + (X[fold == f] - m) / s @ w
        e.append(np.sqrt(np.mean((crop[fold == f] - guess) ** 2)))
    return np.mean(e)
true = np.array([cv_error(10 ** g) for g in grid])               # normally unknown and expensive
near = np.exp(-(grid[:, None] - grid[None, :]) ** 2 / 2)
def smart(start, budget):
    t = list(start)
    while len(t) < budget:
        e = true[t]
        w = np.linalg.solve(near[np.ix_(t, t)] + 0.0025 * np.eye(len(t)), near[t]).T
        mean = e.mean() + w @ (e - e.mean())
        sd = e.std() * np.sqrt(np.maximum(1 - (w * near[t].T).sum(axis=1), 0))
        hope = mean - 2 * sd
        hope[t] = np.inf                                         # do not repeat a try
        t.append(int(hope.argmin()))
    return true[t].min()
print("lowest possible CV error:", true.min().round(3))
print("tries   random   smart    (mean of 200 runs)")
for budget in [4, 6, 8, 12]:
    r, s = [], []
    for _ in range(200):
        order = [int(v) for v in rng.choice(121, budget, replace=False)]
        r.append(true[order].min())
        s.append(smart(order[:3], budget))                       # the same first three tries
    print(f"{budget:5} {np.mean(r):8.3f} {np.mean(s):7.3f}")
```

With 6 tries, the smart search is already close to the lowest possible error of 6.066. The random search needs more than 12.

This is a friendly case: one setting and a smooth curve. The advantage gets smaller with many settings, with jumps in the curve, or with very noisy scores. There are costs too:

- The tries run **one after another**, because each one needs the last result. Random tries can all run at the same time.
- The surrogate has its own assumptions. If they are wrong, the search looks in the wrong place.

Libraries such as Optuna provide searches of this kind. scikit-learn has no Bayesian search of its own.

| Situation | A sensible first choice |
|---|---|
| one or two settings, quick fits | grid |
| several settings, quick fits, many processors | random search |
| many candidates, and small samples rank them well | successive halving |
| each fit takes hours, few settings | Bayesian optimisation |

Whatever you use, compare it with a random search that has the **same budget**. That is the baseline for a search method.

?check | Each training run takes 9 hours, and you can afford 12 runs, one at a time. There are two settings with a smooth effect. Which search fits best? | A grid with 10 values for each setting | Bayesian optimisation | Random search with 60 tries | No search, because 12 runs are never enough to learn anything | 1 | Expensive runs, few settings and a smooth effect are the case in which learning from each result pays.

!key Do not pay full price for bad candidates | Halving stops weak candidates early, and it can stop a slow starter by mistake. A Bayesian search uses finished tries to choose the next one. Random search with the same budget is the baseline for both.

---
drill | smart

=== nested | Why the best score is too good
Back to the first page: 72% in the report, 59% in use. How large is this effect? Imagine many settings that are all **equally good**, with a true accuracy of 0.70. Each one is measured on 200 validation rows. All differences are pure luck.

```python
import numpy as np
rng = np.random.default_rng(0)
print("true accuracy of every setting: 0.70, measured on 200 rows")
for tried in [1, 5, 20, 100, 500]:
    scores = rng.binomial(200, 0.70, (2000, tried)) / 200    # 2,000 repeated searches
    print(f"{tried:4} settings tried: best score {scores.max(axis=1).mean():.3f} on average")
print("standard error of one score:", round((0.7 * 0.3 / 200) ** 0.5, 3))
```

With one setting the score is right on average. The best of 20 shows 0.759, and the best of 500 shows 0.795. No model has become better. This is the **winner's curse**: the winner of a noisy contest is, on average, worse than its winning score.

The effect grows with the number of tries and with the noise of one score. The standard error of an accuracy is √(p × (1 − p) / n), here 0.032. So use more validation rows, or average over folds, and the curse gets smaller.

!def Winner's curse (selection bias) | The best of several noisy estimates is too good on average, because it was selected partly for its lucky error. In tuning, the validation score of the chosen setting is an optimistic estimate of its score on new data.

```figure The more settings you try, the more the winning score promises
r = np.random.default_rng(3); T = [1, 2, 5, 10, 20, 50, 100, 200, 500]; b, g = [], []
for t in T:
    p = r.normal(.70, .01, (3000, t)); s = r.binomial(200, p) / 200; i = s.argmax(1); b.append(s.max(1).mean()); g.append(p[np.arange(3000), i].mean())
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.fill_between(T, g, b, color="#EAF0FF"); ax.plot(T, b, color="#2F5BD3", lw=2.4, marker="o", ms=4); ax.plot(T, g, color="#16171B", lw=2.4, marker="o", ms=4); ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 500]); ax.set_xticklabels(["1", "10", "100", "500"]); ax.minorticks_off()
ax.text(8, .762, "validation score\nof the winner", fontsize=10.5, color="#2F5BD3", ha="right"); ax.text(12, .69, "its accuracy on new data", fontsize=10.5); ax.text(70, .735, "false hope", fontsize=10.5, color="#5b6272"); ax.set_ylim(.68, .81); ax.set_xlabel("number of settings tried (log scale)", fontsize=11); ax.set_ylabel("accuracy", fontsize=11)
```

In this chart the settings differ a little: their true accuracies have mean 0.70 and standard deviation 0.01. Trying more settings does help a little, as the black line shows. But the promise grows much faster than the real gain.

?check | Team A tried 5 settings and reports a best validation score of 0.80. Team B tried 500 settings on the same rows and also reports 0.80. Whose model is probably better on new data? | Team B, because it searched more | Team A, because its score contains less selected luck | They are equal, because the scores are equal | Nobody can say anything about it without seeing the training scores of both teams | 1 | The best of 500 noisy scores is pushed up more than the best of 5. The same 0.80 is worth less after a larger search.

---
There are two honest ways out.

**A test set.** Tune on the training part, with cross-validation. Then measure the winner **once** on rows that no search has seen. This is simple and good when you have many rows.

**Nested cross-validation.** With few rows, a test set of 40 cases gives a very uncertain number. So let every row be a test row once, and repeat the whole search for each outer fold.

```anim Two loops, one inside the other
D = lambda r: pd.DataFrame(r, columns=["k = 3", "k = 9", "outer score"], index=["fold 1", "fold 2", "fold 3"][:len(r)])
F("Three outer folds. Hide fold 1. Nobody may look at it now.", T("outer loop, fold 1 is hidden"), P("role", pd.DataFrame([["test", "search", "search"]], columns=["fold 1", "fold 2", "fold 3"], index=["rows"]), hl=[(0, 0)]))
F("Run a complete cross-validation inside the other two folds. The inner scores choose k = 9.", T("inner loop: 0.71 against 0.76"), P("accuracy", D([[.71, .76, ""]]), mark=[(0, 1)]))
F("Train with k = 9 on folds 2 and 3. Now open fold 1 and measure: 0.70.", T("test once"), P("accuracy", D([[.71, .76, .70]]), hl=[(0, 2)]))
F("Hide fold 2 and start again from zero. This time the inner loop chooses k = 3. That is allowed.", T("outer loop, fold 2 is hidden"), P("accuracy", D([[.71, .76, .70], [.75, .72, .66]]), mark=[(1, 0)], hl=[(1, 2)]))
F("The same for fold 3.", T("outer loop, fold 3 is hidden"), P("accuracy", D([[.71, .76, .70], [.75, .72, .66], [.70, .77, .74]]), mark=[(2, 1)], hl=[(2, 2)]))
F("Average the outer scores only: 0.70. The inner winners had 0.76 on average.", T("(0.70 + 0.66 + 0.74) / 3"), P("nested score", 0.70, mark=True), P("inner winners", 0.76, hl=True))
```

!def Nested cross-validation | Cross-validation with two loops. In each outer fold, the complete tuning is done by an inner cross-validation on the other rows only; the chosen setting is fitted on these rows and scored on the outer fold. The mean of the outer scores estimates the error of the whole tuning procedure.

In scikit-learn it takes one line: put the search object into `cross_val_score`. First by hand:

```python
import numpy as np
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
rng = np.random.default_rng(6)
X = rng.normal(size=(120, 4))
y = (X[:, 0] + rng.normal(0, 1.5, 120) > 0).astype(int)
values = [1, 3, 5, 9, 15, 25]
outer, inner = KFold(4, shuffle=True, random_state=0), KFold(3, shuffle=True, random_state=0)
def accuracy(k, Xa, ya, Xb, yb): return KNeighborsClassifier(k).fit(Xa, ya).score(Xb, yb)

mine = []
for train, test in outer.split(X):
    A, a = X[train], y[train]                          # the search sees only these rows
    table = {k: np.mean([accuracy(k, A[t], a[t], A[v], a[v]) for t, v in inner.split(A)])
             for k in values}
    best = max(table, key=table.get)
    mine.append(accuracy(best, A, a, X[test], y[test]))
    print(f"best k inside: {best:2}  inner score {table[best]:.3f}  outer score {mine[-1]:.3f}")
search = GridSearchCV(KNeighborsClassifier(), {"n_neighbors": values}, cv=inner)
print("nested, by hand:     ", round(np.mean(mine), 3))
print("nested, scikit-learn:", round(cross_val_score(search, X, y, cv=outer).mean(), 3))
print("the simple way:      ", round(search.fit(X, y).best_score_, 3))
```

The nested score is 0.658, and the usual way reports 0.717. One data set proves little, because both numbers are uncertain. The next page repeats the comparison 200 times.

?check | In nested cross-validation, which rows may the inner loop use for the first outer fold? | All rows, because the inner loop only chooses settings | Only the rows of the first outer fold | All rows outside the first outer fold | One half of the rows, drawn at random | 2 | The outer fold must stay unseen until the setting has been chosen. Otherwise it is no longer a fair test.

---
The clearest test of a method is data with **nothing to learn**. Here the labels are pure chance, so the true accuracy of every model is 0.5. The "setting" is the choice of one column out of 30. A row gets the class whose mean in this column is nearer.

```python
import numpy as np
rng = np.random.default_rng(1)
rows, columns = 60, 30
fold = np.arange(rows) % 5
def accuracy(X, y, train, test):                     # one number for each column used alone
    hi, lo = X[train][y[train] == 1].mean(axis=0), X[train][y[train] == 0].mean(axis=0)
    guess = np.abs(X[test] - hi) < np.abs(X[test] - lo)       # which class mean is nearer?
    return (guess == (y[test][:, None] == 1)).mean(axis=0)
simple, nested = [], []
for _ in range(200):
    X, y = rng.normal(size=(rows, columns)), rng.permutation([0, 1] * 30)    # pure chance
    table = np.mean([accuracy(X, y, fold != f, fold == f) for f in range(5)], axis=0)
    simple.append(table.max())
    outer = []
    for f in range(5):
        inside = [g for g in range(5) if g != f]
        t = np.mean([accuracy(X, y, (fold != f) & (fold != g), fold == g)
                     for g in inside], axis=0)
        outer.append(accuracy(X, y, fold != f, fold == f)[t.argmax()])
    nested.append(np.mean(outer))
print("best of 30 cross-validation scores:", np.mean(simple).round(2))
print("nested cross-validation:           ", np.mean(nested).round(2))
```

The best cross-validation score says 0.65. A manager would be pleased with it, and it is worth nothing. The nested result of 0.49 is close to the truth of 0.5.

This happens although each score came from a correct cross-validation. The leak is in the **choice**, not in the folds.

!real Medicine | A research team with 90 patients and 2,000 blood values can compare hundreds of models. Without nested cross-validation or a new group of patients, a good result may be only the best of many lucky ones.

!warn The choice of the model is also a search | If you compare a tree, a forest and an SVM and take the best, that choice belongs in the inner loop too. So does the choice of columns. Everything that you decide by looking at scores is part of the search.

?check | A colleague tries 40 models with 10-fold cross-validation on 80 patients. She writes: "The best model has 81% accuracy, measured fairly with cross-validation." What is wrong? | The maximum of 40 scores is reported as if it were one score | Ten folds are not allowed with 80 patients | Accuracy can never be used for patients | She should have reported the training score of the best model instead | 0 | Each single score is fair, but the highest of 40 is selected for its luck. She needs nested cross-validation or new patients.

---
Three questions that everybody asks about nested cross-validation:

**Which setting do I use in the end?** Not one from the outer folds. They may have chosen different values, as in the program above: 5, 9, 1 and 15. Run the inner search once more on **all** training rows, and fit the final model with its winner. The nested score then describes this *way of working*. It is an estimate for models made by this recipe.

**What do different winners mean?** Either several settings are equally good, or the data is too small to see the difference. Look at the inner scores: if they are almost equal, take the simplest setting.

**What does it cost?** With 5 outer folds, 5 inner folds and 20 settings, each outer fold needs 20 × 5 + 1 = 101 fits. That is 505 fits, and 101 more for the final model. If this is too much, use one test set, or fewer settings.

| Rows | How to get an honest score |
|---|---|
| tens of thousands or more | one validation set and one test set |
| some thousands | cross-validation for tuning, one test set |
| a few hundred or fewer | nested cross-validation |

These limits are rough. With rare events, count the events, not the rows. Groups and time order (lesson 6) apply to **both** loops.

?check | You run nested cross-validation with 4 outer folds, 5 inner folds and 10 settings. How many fits does this need, without the final model? | 200 | 50 | 19 | 204 | 3 | Each outer fold needs 10 × 5 = 50 inner fits and 1 fit with the winner. 4 × 51 = 204.

!key The winning score is a promise, not a measurement | The best of many scores is too good. Measure the whole search on rows that it never saw: with a test set used once, or with nested cross-validation.

---
drill | nested

=== compare | A fair comparison
Two models have CV errors of 103 and 110 euros. Is the first one better? You need the size of the difference **and** its uncertainty.

First rule: **use the same folds for both models.** Some folds are hard for every model, for example because they contain a few strange flats. If both models meet the same hard fold, this effect cancels out in the difference.

```anim Subtract first, then judge
A = np.array([12, 15, 10, 14, 11]); B = np.array([11, 12, 9, 12, 10]); d = B - A
F("The errors of the old and the new model on the same five folds.", T("same folds"), P("old", A), P("new", B))
F("Fold 2 is hard for both, fold 3 is easy for both. The errors rise and fall together.", T("same folds"), P("old", A, hl=np.array([0, 1, 1, 0, 0], bool)), P("new", B, hl=np.array([0, 1, 1, 0, 0], bool)))
F("Subtract fold by fold. The new model is better on every fold.", T("d = new - old"), P("d", d, hl=np.ones(5, bool)))
F("The mean difference is −1.6. The variance of the five differences is 0.8.", T("d.mean(), d.var(ddof=1)"), P("mean", -1.6, mark=True), P("variance", 0.8))
F("The usual standard error is √(0.8 / 5) = 0.4. The 95% interval goes from −2.71 to −0.49.", T("-1.6 ± 2.776 * 0.4"), P("low", -2.71), P("high", -0.49, hl=True))
F("But the folds share training rows. The corrected standard error is √((1/5 + 1/4) × 0.8) = 0.6.", T("(1/5 + n_test / n_train) * 0.8"), P("corrected SE", 0.6, hl=True))
F("The corrected interval goes from −3.27 to 0.07. It contains 0, so the evidence is weaker than it looked.", T("-1.6 ± 2.776 * 0.6"), P("low", -3.27), P("high", 0.07, mark=True))
```

!def Paired comparison | A comparison of two models on the same test folds, in which the difference of their scores is calculated fold by fold and only these differences are analysed.

?check | Why should two models be compared on the same folds? | The program is faster with the same folds | Hard and easy folds affect both models, so this effect leaves the difference | Different folds would give the second model more training rows | It makes sure that the better model wins on every one of the folds | 1 | The difference on one fold no longer contains how hard this fold is. What remains is the difference between the models.

---
Why the correction? A normal t interval assumes that the differences are independent. In cross-validation they are not: in 5-fold CV, any two training sets share most of their rows. With repeated CV, the test rows come back as well. The usual formula then believes that it has much more evidence than it really has.

Claude Nadeau and Yoshua Bengio proposed a correction that is easy to calculate.

!formula Corrected interval | `d̄ ± t × √((1/J + n_test / n_train) × s²)`. Here d̄ is the mean of the J paired differences, J is the number of folds × repeats, s² is the variance of the differences (with J − 1), n_test and n_train are the numbers of test and training rows in one split, and t is the 97.5% point of the t distribution with J − 1 degrees of freedom.

Without the part n_test / n_train you get the usual interval. With 5 folds this part is 1/4, and **it does not shrink when you repeat more often**. More repeats remove the luck of the split, but they do not create new data.

Test the two intervals on models that are **equally good**: a line through one column, and a line through another column that is just as useful. A fair 95% interval should leave out 0 in about 5% of the studies.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
def interval(d, ratio):               # ratio = test rows / training rows; 0 = no correction
    half = stats.t.ppf(0.975, len(d) - 1) * np.sqrt((1 / len(d) + ratio) * d.var(ddof=1))
    return d.mean() - half, d.mean() + half
def miss(x, y, train, test):                     # a line through one column
    b, a = np.polyfit(x[train], y[train], 1)
    return np.sqrt(np.mean((y[test] - a - b * x[test]) ** 2))
wrong = {"usual": 0, "corrected": 0}
for study in range(200):
    X = rng.normal(size=(100, 2))
    y = X[:, 0] + X[:, 1] + rng.normal(0, 1, 100)       # both columns are equally useful
    d = []
    for repeat in range(3):
        order = rng.permutation(100)
        for f in range(5):
            test = np.isin(np.arange(100), order[f::5])
            d.append(miss(X[:, 0], y, ~test, test) - miss(X[:, 1], y, ~test, test))
    d = np.array(d)
    for name, ratio in [("usual", 0), ("corrected", 20 / 80)]:
        low, high = interval(d, ratio)
        wrong[name] += low > 0 or high < 0
print({k: f"{v / 200:.0%} false alarms" for k, v in wrong.items()})
```

The usual interval claims a difference in 26% of the studies, although there is none. The corrected one does it in 4%.

!def Corrected resampled t interval | A confidence interval for the mean paired difference of two models in cross-validation, in which the variance is multiplied by 1/J + n_test / n_train instead of 1/J, because the training sets overlap.

?check | You raise the number of repeats of 5-fold CV from 3 to 100. What happens to the corrected interval? | It shrinks to almost zero | It becomes wider with each new repeat | It stops shrinking at some width, because no new data arrives | It becomes equal to the usual interval | 2 | The part 1/J goes towards 0, but n_test / n_train = 1/4 stays. Only more rows can make the estimate much more exact.

---
Now a real decision. A letting agency predicts the rent of flats. The present model is a line (ridge with alpha 1). There are two rivals: 10 nearest neighbours, and a line with a stronger penalty.

```python
import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
rng = np.random.default_rng(12)
X = rng.uniform(0, 1, (300, 3))                     # flats: size, age, distance (scaled)
rent = 500 + 600 * X[:, 0] - 150 * X[:, 1] + 120 * np.sin(4 * X[:, 2])
rent += rng.standard_t(3, 300) * 60                 # noise with some extreme flats
cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=0)   # 25 splits for all
def errors(model):
    return -cross_val_score(model, X, rent, cv=cv, scoring="neg_root_mean_squared_error")
line = errors(Ridge(alpha=1))
print(f"line: mean error {line.mean():.1f} euros, spread of the 25 errors {line.std(ddof=1):.1f}")
for name, model in [("10 neighbours", KNeighborsRegressor(10)), ("line, alpha 5", Ridge(alpha=5))]:
    e = errors(model)
    d = e - line                                              # paired: split by split
    half = stats.t.ppf(0.975, 24) * np.sqrt((1 / 25 + 60 / 240) * d.var(ddof=1))
    print(f"{name}: mean {e.mean():.1f}, spread {e.std(ddof=1):.1f}, spread of differences"
          f" {d.std(ddof=1):.1f}\n   minus the line: {d.mean():.1f}, 95% interval"
          f" {d.mean() - half:.1f} to {d.mean() + half:.1f}")
```

Look at the spreads first. For each model, the 25 errors have a spread of about 23 euros. The differences have a spread of only 7.1 and 3.5. That is what the shared folds do for you.

- **10 neighbours** is 6.6 euros better on average, but the interval goes from −14.4 to 1.3. A small loss is also possible.
- **The stronger penalty** is worse: the whole interval lies above 0.

```figure Below zero means better than the present line
from sklearn.linear_model import Ridge; from sklearn.neighbors import KNeighborsRegressor; from sklearn.tree import DecisionTreeRegressor; from sklearn.model_selection import RepeatedKFold, cross_val_score; from scipy import stats
rng = np.random.default_rng(12); X = rng.uniform(0, 1, (300, 3)); y = 500 + 600 * X[:, 0] - 150 * X[:, 1] + 120 * np.sin(4 * X[:, 2]) + rng.standard_t(3, 300) * 60; cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=0); E = lambda m: -cross_val_score(m, X, y, cv=cv, scoring="neg_root_mean_squared_error"); L = E(Ridge(alpha=1))
M = [("10 neighbours", KNeighborsRegressor(10)), ("line, alpha 5", Ridge(alpha=5)), ("tree, depth 4", DecisionTreeRegressor(max_depth=4, random_state=0)), ("2 neighbours", KNeighborsRegressor(2))]; fig, ax = plt.subplots(figsize=(6, 3.1)); ax.axvspan(-5, 5, color="#EAF0FF"); ax.axvline(0, color="#16171B", lw=1)
for i, (n, m) in enumerate(M):
    d = E(m) - L; h = stats.t.ppf(.975, 24) * np.sqrt((1 / 25 + .25) * d.var(ddof=1)); c = "#B42318" if d.mean() - h > 0 else "#2F5BD3"; ax.plot([d.mean() - h, d.mean() + h], [i, i], color=c, lw=3); ax.scatter([d.mean()], [i], color=c, s=45, zorder=4)
ax.set_yticks(range(4)); ax.set_yticklabels([n for n, _ in M], fontsize=10.5); ax.invert_yaxis(); ax.set_ylim(3.5, -.9); ax.text(0, -.6, "too small to matter", fontsize=9, ha="center", va="center", color="#5b6272"); ax.set_xlabel("difference in error (euros), 95% interval", fontsize=11)
```

The chart adds two more rivals. Red intervals lie completely above 0: these models are worse than the line. The shaded area is the agency's own choice: a difference of less than 5 euros does not change any decision. **Decide this limit before you look at the results.**

!def Margin of practical equivalence | The largest difference between two models that has no importance for the decision. It is set from the use of the model before the comparison, not calculated from the data.

?check | The interval for "new minus old" is −0.9 to −0.2 euros, and differences below 5 euros do not matter to the shop. What is the best conclusion? | The new model is much better, because the interval does not contain 0 | The two models are proved to be exactly equal | The new model is worse | The new model is a little better, but the gain has no practical value | 3 | The interval says that a difference exists. Its size says that the shop will not notice it.

---
When two models are about equally good, other things decide. Here is an invented decision table for the letting agency:

| | Line | 10 neighbours | Large forest |
|---|---|---|---|
| error in euros | 110 | 103 | 101 |
| time for 1,000 predictions | 1 ms | 40 ms | 300 ms |
| file size | 1 kB | all training rows | 90 MB |
| can the staff explain it? | yes | by showing similar flats | hardly |
| tuning before each update | almost none | k | several settings |

A useful order of questions:

1. Is the model clearly better than the **baseline**? If not, stop.
2. Is the difference to a simpler model larger than your **margin**, and does the corrected interval support it?
3. If not, take the model that is simpler, cheaper and easier to explain.
4. Confirm the choice once, on new rows.

Do not compare a carefully tuned new model with an old one that nobody has tuned. Give both the **same budget** of tries. A comparison of 200 tries against 1 try mainly measures your effort.

!real Banking | A bank that must explain each refusal can decide before the search that only models with readable rules are allowed. The search then has a smaller space, and no one falls in love with a model that cannot be used.

?check | A report says: "Our new boosting model, best of 300 settings, beats the old logistic regression with default settings by 1%." What is the main weakness? | Boosting and logistic regression can never be compared | The two models did not get the same tuning effort, and the winning score is selected | 300 settings are too few for a boosting model | One percent is too small to be measured with any data set | 1 | Part of the 1% may come from tuning only one side, and part from the winner's curse.

---
A search that nobody can repeat is worth little. **Write down every run**, also the bad ones. A table is enough at the start. The example uses a small function that adds one line to the log each time.

```python
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(8)
X = rng.normal(size=(200, 6))
y = (X[:, 0] + X[:, 1] + rng.normal(0, 1.2, 200) > 0).astype(int)
folds = KFold(5, shuffle=True, random_state=0)
log = []
def run(note, seed, **settings):
    s = cross_val_score(DecisionTreeClassifier(random_state=seed, **settings), X, y, cv=folds)
    log.append({"run": len(log) + 1, "note": note, "seed": seed, "settings": str(settings),
                "mean": round(s.mean(), 3), "sd": round(s.std(ddof=1), 3)})
run("first try", 0, max_depth=3)
run("deeper", 0, max_depth=8)
run("repeat of run 1", 0, max_depth=3)
for seed in range(1, 21): run("other seed", seed, max_depth=8, max_features=2)
print(pd.DataFrame(log).head(4).to_string(index=False))
m = [r["mean"] for r in log[3:]]
print("20 seeds, same settings: lowest", min(m), " mean", round(np.mean(m), 3), " highest", max(m))
```

Run 3 repeats run 1 and gives exactly the same score. The same seed, data and folds give the same result, at least with the same library versions.

Now look at the last line. The tree of these 20 runs chooses its questions from random columns. **Only the seed differs**, and the score runs from 0.605 to 0.730. If you change a setting once and the score rises by 0.03, this proves nothing.

- **Fix the seed of the folds** with a whole number, so that all models meet the same folds.
- **Use several seeds for a model with a random part**, and compare the means.
- **Never choose the best seed.** Report the mean and the spread of the seeds.

A good log contains the date, the version of the code and of the data, how the folds were made, all seeds, the full search space, the number of tries, every score with its spread, the time, and one sentence about the decision.

!warn A test set wears out | Each time you look at the test score and change something, the test set becomes a validation set. Write in the log how often it was used. The honest number is one.

What do you tell the managers? "We tried 60 settings of two kinds of models. On flats that the search never saw, the best one misses by about 103 euros; a simple average misses by much more. It is about 7 euros better than the present line, and the data cannot rule out that there is no gain. We suggest keeping the line."

?check | You change a setting of a random model. The score goes from 0.68 to 0.70 with one seed. What should you do before you believe it? | Choose the seed with the highest score for both settings | Accept it, because the same folds were used | Run both settings with the same several seeds and compare the means | Open the test set and look which setting is better there | 2 | The seed alone can move the score by more than 0.02. Several seeds and the same folds show whether the difference remains.

!key Same folds, honest interval, simple winner | Compare differences, correct for shared training rows, set the margin first, and prefer the simpler model when the gain is not clear. Keep a log of every run.

---
drill | compare

=== mistakes | Mistakes to watch for
- **Reporting the best validation score as the result.** It is too good. Use a test set once, or nested cross-validation.
- **Searching C or alpha on a plain scale.** Almost all tries land among the largest values.
- **Ignoring a winner at the edge of the range.** Extend the range and search again.
- **Tuning on the test set.** Then no honest rows are left.
- **Scaling or choosing columns before the search.** Put these steps into the pipeline.
- **Using different folds for each model.** You lose the paired comparison.
- **Using the usual t interval on fold scores.** The folds share rows, so it finds differences that are not there.
- **Choosing the best seed.** This is choosing luck.
- **Tuning the new model and not the old one.** Give both the same number of tries.
- **Searching for weeks before looking at the data.** A better column often helps more than a better setting.

=== summary | Summary
| Idea | Remember |
|---|---|
| parameter, hyperparameter | found by training; chosen by you |
| log scale | equal factors get equal chances: 10^u |
| winner at the edge | extend the range |
| grid search | values × values × folds + 1 fits; good for one or two settings |
| random search | new values in every try; you choose the budget |
| 60 random tries | 95% chance of one among the best 5% of the space |
| successive halving | many candidates with few rows, few candidates with many rows |
| Bayesian optimisation | a surrogate chooses the next try |
| winner's curse | the best of many noisy scores is too good |
| nested cross-validation | the inner loop chooses, the outer loop measures |
| corrected interval | variance × (1/J + n_test / n_train) |
| final choice | the simpler model, unless the gain is clear and large enough |

**Interview questions.** *What is the difference between a parameter and a hyperparameter?* Training estimates a parameter from the data; a hyperparameter is set before the training. *When do you prefer random search to grid search?* When there are several settings and I do not know which ones matter: each try then tests a new value of every setting. *Why a log scale for the learning rate?* Its effect depends on factors, so 0.01 to 0.1 deserves as many tries as 0.1 to 1. *Your best CV score is 0.85. What do you expect on new data?* Something lower, because it is the best of many. I measure it on a test set or with nested cross-validation. *Which model do you ship after nested cross-validation?* I repeat the inner search on all training rows and fit its winner. *How does successive halving fail?* It removes settings that need many rows or rounds to show their strength. *How do you compare two models with cross-validation?* On the same folds, with paired differences and a corrected interval, and with a margin that was set before.

---
**Exam practice.** Write first, then open the model answer.

?write | Define parameter and hyperparameter, and give two examples of each. (short) | A parameter is estimated from the training data by the learning method: a weight in a linear regression, or a split point in a tree. A hyperparameter is a setting that is fixed before the training starts: alpha in ridge regression, or the smallest leaf size of a tree.

?write | A grid has 5 values of C, 6 of gamma and 3 of the class weight. How many fits does a search with 5 folds need, with the final fit? How many random tries are needed for a 95% chance to hit the best 5% of the space? (short) | 5 × 6 × 3 = 90 combinations. 90 × 5 = 450 fits, plus 1 final fit, is 451. For random search, 1 − 0.95ⁿ must be at least 0.95, so n is at least log(0.05) / log(0.95), which is 58.4: 59 tries. With 5 folds that is 295 fits, plus 1.

?write | Successive halving starts with 27 candidates and 100 rows each, with factor 3. Give all rounds until one candidate is left, and compare the work with a full search. Name one risk. (short) | Rounds: 27 with 100 rows, 9 with 300, 3 with 900, 1 with 2,700. Each round uses 2,700 rows, so the total is 10,800. A full search uses 27 × 2,700 = 72,900. The risk is that a candidate that needs many rows to be good is removed early.

?write | On five shared folds, the differences new − old are −1, −3, −1, −2, −1. Their variance is 0.8. Each split has 80 training and 20 test rows, and t is 2.776. Give the corrected 95% interval and say what it means. (short) | The mean is −1.6. The corrected standard error is √((1/5 + 20/80) × 0.8) = √0.36 = 0.6. The interval is −1.6 ± 2.776 × 0.6, from −3.27 to 0.07. It contains 0, so the data does not clearly show that the new model is better.

?write | Explain the winner's curse and describe nested cross-validation step by step. Say which model is used in the end. (long) | Each validation score is the true quality plus a random error. The highest of many scores is chosen partly because its error was lucky, so it is too high on average. The effect grows with the number of tries and with the noise. Nested cross-validation measures the whole procedure on unseen rows. 1. Divide the rows into outer folds. 2. Hide one outer fold. 3. On the other rows, run a complete cross-validation for every setting, with all preparation inside the pipeline. 4. Fit the best setting on all these rows. 5. Score it once on the hidden fold. 6. Repeat for each outer fold and average the outer scores. The outer folds may choose different settings. For the final model, run the inner search on all training rows and fit its winner on them. The nested score is the estimate for this way of working.

?write | A clinic has 300 patients and wants to replace a simple rule by a tuned model. Write a plan for the search, the comparison and the report. (long) | Before the search: choose the measure, the smallest gain that matters, and the models that staff can accept. Keep all rows of one patient in one fold. Search: put the preparation into a pipeline, choose two or three important settings with wide ranges on a log scale, include the default settings, and draw a fixed number of random combinations. If a winner lies at the edge, extend the range. Measurement: 300 patients are few, so use nested cross-validation. Comparison: score the simple rule and the tuned model on the same outer folds, take the differences, and calculate a corrected interval. If the gain is smaller than the margin or the interval contains 0, keep the simple rule. Report: the number of tries, the nested error with its interval, the error of the simple rule, the seeds and the versions. Then test the model on new patients before it is used, with the clinic's staff involved in the decision.

---
**Sources and further reading.** The data and examples are our own.

- scikit-learn developers, *Tuning the hyper-parameters of an estimator*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/modules/grid_search.html). Grid and random search, log-uniform ranges, successive halving, and scoring on rows that the search did not see.
- scikit-learn developers, *Nested versus non-nested cross-validation*, example: [scikit-learn.org](https://scikit-learn.org/1.6/auto_examples/model_selection/plot_nested_cross_validation_iris.html). Why the simple score is optimistic, and the two loops.
- scikit-learn developers, *Statistical comparison of models using grid search*, example: [scikit-learn.org](https://scikit-learn.org/1.6/auto_examples/model_selection/plot_grid_search_stats.html). The corrected t statistic of Nadeau and Bengio, and a range of practical equivalence.
- scikit-learn developers, *Common pitfalls and recommended practices*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/common_pitfalls.html). Seeds for models and for folds.
- Gavin C. Cawley and Nicola L. C. Talbot, *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*, Journal of Machine Learning Research 11, 2010: [jmlr.org](https://jmlr.org/papers/v11/cawley10a.html). The bias from choosing on noisy scores can be as large as the differences between methods.
- Apoorv Agnihotri and Nipun Batra, *Exploring Bayesian Optimization*, Distill, 2020: [distill.pub](https://distill.pub/2020/bayesian-optimization/). Surrogate, acquisition functions and expected improvement, with interactive pictures.

**A paper to read now.** James Bergstra and Yoshua Bengio, *Random Search for Hyper-Parameter Optimization*, Journal of Machine Learning Research 13, 2012, pages 281 to 305: [jmlr.org](https://jmlr.org/papers/v13/bergstra12a.html). This is the published article, free to read.

- **Why it matters:** it is a well-known reason why many teams now start with random search. It also calls random search a natural baseline for smarter methods.
- **Three words to know first:** a *trial* is one try with one combination of settings. The *validation error* is the error that the search looks at. A *Gaussian process* is the kind of surrogate that you used in this lesson; the authors use it to find out which settings matter.
- **How to read it:** start with the abstract and write the two main claims in your own words. Then look for the comparison of a grid with random points, and compare it with the chart in this lesson. Leave the parts about deep belief networks for later. At the end, ask: my models have three settings, not many. How much of the advantage remains?

=== exam | Tuning and model selection exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a small, honest tuner
An energy adviser has small tables about buildings and many kinds of models. She wants one tool that tunes any of them, reports an error that she can trust, and tells her when tuning was not worth it. Write it with NumPy and SciPy, without scikit-learn.

**The learner.** Your tool works with any function `learn(X_train, y_train, X_new, settings)` that trains on the first two and returns one prediction for each row of `X_new`. The starter contains a finished one, `ridge`, with the setting `"alpha"`. It fills missing values with the training median, scales the columns and survives constant columns, and it learns all this from the training rows only. `X` is a 2-D array of numbers and `y` a 1-D array. Errors are RMSE, so lower is better.

**The condition.** The tool is for numeric outcomes in rows that are independent of each other. A yes/no outcome needs another measure (lessons 4 and 14), and groups or time order need other folds (lesson 6).

1. `draw(space, n, seed)`: a list of n random dictionaries with one value for each name in `space`. The entry of a name is `("log", low, high)`, a log-uniform float between low and high; or `("int", low, high)`, a Python `int` with every whole number from low to high equally likely, **both ends included**; or `("choice", values)`, one element of the list, each equally likely. The same seed gives the same list, and another seed gives another one.
2. `make_folds(n, k, seed)`: a NumPy array of n fold numbers from 0 to k − 1 in random order. The sizes of the folds differ by at most 1. The same seed gives the same folds.
3. `fold_errors(learn, X, y, settings, folds)`: a list with the RMSE for fold 0, 1, 2 and so on. For each fold, call `learn` with the rows of the other folds. If `learn` stops with an error (any `Exception`), or if one of its predictions is not a finite number, the error of this fold is `float("inf")`. Do not round.
4. `search(learn, X, y, candidates, folds)`: a list of tuples `(mean, settings)`, one for each candidate, sorted by the mean of its fold errors, lowest first. Candidates with equal means keep the order of `candidates`. Raise a `ValueError` if `y` contains a value that is not finite, if `y` has fewer than 3 different values, or if no candidate has a finite mean.
5. `nested(learn, X, y, candidates, outer_k, inner_k, seed)`: a tuple `(tuned, base, chosen)` of three lists with one entry for each outer fold. The outer folds are `make_folds(len(y), outer_k, seed)`. For each outer fold, take the other rows, make inner folds with `make_folds(number of these rows, inner_k, seed)`, and run `search` on them. Fit the winner on all these rows. `tuned` gets its RMSE on the outer fold, `base` gets the RMSE of always predicting the mean `y` of these other rows, and `chosen` gets the winning settings.
6. `verdict(tuned, base, n_train, n_test, margin=0)`: one sentence. Take the differences base − tuned, fold by fold, so that a positive number is a gain. Calculate their mean and the corrected 95% interval from this lesson. Use the first rule that is true:
   `"Do not use the model: an error of the tuned model is not a finite number."` if any value of `tuned` is not finite;
   `"Use the tuned model: ..."` if the low end of the interval is above `margin`;
   `"Do not use the tuned model: ..."` if the high end is below 0;
   otherwise `"Keep the baseline for now: ..."`.
   In place of the three dots, write the numbers with 2 decimals, like this: `"Use the tuned model: it lowers the error by 3.10 (95% interval 2.05 to 4.15)."` The part after the colon is the same in the last three rules, also when the number is negative.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | tuner
