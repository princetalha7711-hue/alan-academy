=== why | 3 of 264 failures found
A railway company checks wheel bearings with sensors. A bearing that overheats can stop a train. Of 20,000 checks in a year, a little more than 1% are followed by a failure. The company trains a logistic regression on last year's checks and tries it on this year's.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(1)
def checks(n):                                     # heat, vibration, age of a bearing (scaled)
    X = rng.normal(size=(n, 3))
    chance = 1 / (1 + np.exp(5.6 - X @ [1.3, 0.9, 0.6]))
    return X, (rng.random(n) < chance).astype(int)
X, fail = checks(20_000)                           # last year: to learn
X_new, fail_new = checks(20_000)                   # this year: to test
p = LogisticRegression().fit(X, fail).predict_proba(X_new)[:, 1]
print("failures this year:", fail_new.sum(), "of", len(fail_new))
for t in [0.5, 0.05]:
    alarm = p >= t
    found = (alarm & (fail_new == 1)).sum()
    print(f"threshold {t:4}: {alarm.sum():4} alarms, {found:3} failures found,"
          f" accuracy {(alarm == fail_new).mean():.1%}")
```

The program catches 3 of 264 failures at the usual threshold of 0.5. The manager says: "The data is imbalanced, so the model cannot learn. We must create more failures." An engineer changes one number, the threshold, and the **same model** finds 118 failures. That costs 978 inspections, and accuracy falls from 98.7% to 95.0%.

Which threshold is right depends on what an inspection and a missed failure cost. This lesson shows what weights, resampling and thresholds really do for rare events, and how to report the result honestly.

All data in this lesson is invented and made by the code.

!def Imbalanced data | A classification data set in which one class has far fewer cases than another. The rare class is usually the one that matters, and it is called the positive class.

?check | The same model finds 3 failures at one threshold and 118 at another. What does this show? | The model must be trained again with more failures | The data set is too small for any model | The model did learn, but 0.5 is a poor threshold here | Accuracy should be as high as possible, so the first threshold is the better one | 2 | The scores put many failures near the top of the list. The threshold of 0.5 was simply far above them.

=== rare | What rare events do to a model
Start without a model. An alarm finds 80% of all cases (recall) and also rings for 5% of the healthy ones. Count what happens with 1,000 people of whom 1% are ill.

```anim One thousand people and one quite good alarm
F("1,000 people. 1% are ill: 10 people. The other 990 are healthy.", T("1000 * 0.01"), P("ill", 10, hl=True), P("healthy", 990))
F("The alarm finds 80% of the ill people: 8 of 10.", T("10 * 0.80"), P("found", 8, mark=True), P("missed", 2))
F("It also rings for 5% of the healthy people. 5% sounds small, but this group is large.", T("990 * 0.05"), P("false alarms", 49.5, hl=True))
F("Precision: only 8 of about 58 alarms are right.", T("8 / (8 + 49.5)"), P("precision", 0.139, hl=True))
F("The same alarm in a group where half are ill: 400 found and 25 false alarms.", T("400 / (400 + 25)"), P("precision", 0.941, mark=True))
```

The alarm did not change. The **share** of ill people did. You can write this as a formula:

!formula Precision from the share | precision = r × s / (r × s + f × (1 − s)), where s is the share of positives in the data, r is the recall and f is the false positive rate, the share of negatives that get an alarm.

```python
recall, false_rate = 0.80, 0.05                    # the same test every time
print("share   cases  found  false alarms  precision  accuracy  always 'no'")
for share in [0.5, 0.1, 0.01, 0.001]:
    sick = 100_000 * share
    healthy = 100_000 - sick
    found, false = recall * sick, false_rate * healthy
    accuracy = (found + healthy - false) / 100_000
    print(f"{share:5.1%} {sick:7.0f} {found:6.0f} {false:13.0f} {found / (found + false):10.1%}"
          f" {accuracy:9.1%} {1 - share:12.1%}")
```

With 1 case in 1,000, 98 of 100 alarms are false. In the last two rows, the rule "always no" beats this useful alarm on accuracy. Lesson 4 explained why; from here on, we do not use accuracy.

!def Base rate | The share of positive cases in a population. It is also called the prevalence or the prior. Precision depends on it; recall and the false positive rate do not, as long as the cases inside each class stay the same.

?check | A test has recall 0.90 and a false positive rate of 0.10. One person in ten is ill. What is its precision? | 0.90, because the test is right for 90% of ill people and for 90% of healthy people | 0.50 | 0.10 | 0.81 | 1 | Of 100 people, 10 are ill and 9 are found. Of the 90 healthy ones, 9 get a false alarm. So 9 of 18 alarms are right.

---
```figure Same recall, rarer cases: precision collapses unless false alarms are very few
s = np.logspace(-3.3, -.3, 200); fig, ax = plt.subplots(figsize=(6, 3.4))
for f, c in [(.05, "#B42318"), (.01, "#2F5BD3"), (.001, "#1F8A4F")]:
    ax.plot(s * 100, .8 * s / (.8 * s + f * (1 - s)), color=c, lw=2.3)
for t, x, y, c, h in [("5% of negatives\nget an alarm", 4.2, .22, "#B42318", "left"), ("1%", 1.15, .57, "#2F5BD3", "right"), ("0.1%", .12, .63, "#1F8A4F", "right")]: ax.text(x, y, t, color=c, fontsize=10.5, ha=h)
ax.set_xscale("log"); ax.set_xticks([.1, 1, 10, 50], ["0.1%", "1%", "10%", "50%"]); ax.minorticks_off(); ax.set_ylim(0, 1.03); ax.set_xlabel("share of positives (log scale)", fontsize=11); ax.set_ylabel("precision", fontsize=11)
```

All three lines have a recall of 0.80. Only the false positive rate differs, and for rare events it decides whether people trust the alarms.

**Why does a model stay below 0.5?** Often because that is the truth. A gas company looks for meters that will soon measure wrongly.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
rng = np.random.default_rng(2)
def meters(n):                                     # age and error count of a gas meter (scaled)
    X = rng.normal(size=(n, 2))
    return X, (rng.random(n) < 1 / (1 + np.exp(4.6 - X @ [0.8, 0.6]))).astype(int)
X, bad = meters(20_000)
X_new, bad_new = meters(20_000)
p = LogisticRegression().fit(X, bad).predict_proba(X_new)[:, 1]
print("share of bad meters:   ", bad_new.mean().round(4))
print("mean probability:      ", p.mean().round(4))
print("highest probability:   ", p.max().round(2))
print("alarms at 0.5:         ", (p >= 0.5).sum())
top = p >= np.quantile(p, 0.99)
print("bad meters in the top 1%:", bad_new[top].mean().round(3))
for t in [0.5, 0.014]:
    print(f"balanced accuracy at {t}: {balanced_accuracy_score(bad_new, p >= t):.2f}")
```

The model gives nobody more than 27%. That is correct: even among the worst 1% of the meters, only 13% are bad. The mean probability, 0.016, is close to the real share, 0.0154. The model is **not broken**. It says "13 in 100", and 0.5 asks for something that these columns cannot show.

?check | The highest probability that a sound model gives is 0.27. What is the best first step? | Copy the rare rows until some scores pass 0.5 | Drop the model, since it is never sure | Multiply all probabilities by two | Choose a threshold that fits the costs of a check and of a miss | 3 | The scores can be fine although none is above one half. The decision needs a threshold for this problem.

---
The last lines of that program use a measure that ignores the share:

!formula Balanced accuracy | balanced accuracy = (recall + specificity) / 2, where recall is the share of positives found and specificity is the share of negatives left alone. A model that always says "no" gets (0 + 1) / 2 = 0.5.

It cannot be fooled by "always no". But it has its own trap: it treats missing 1% of the positives as equally bad as disturbing 1% of the negatives. With 15 bad meters in 1,000, that makes one missed meter as bad as about 66 useless visits. Costs should decide this, not a formula.

For probabilities that can be trusted, balanced accuracy is highest at a threshold equal to the **base rate**. That is why 0.014 did well above.

?check | A team tunes its threshold for balanced accuracy. Positives are 1% of the data. What has it decided without noticing? | That one missed positive is as bad as 99 false alarms | That both kinds of mistake cost the same amount | That there will be no false alarms at all, because each class has the same number of cases | That recall no longer matters | 0 | Each class gets half of the score. A class with 1 case for every 99 others gives each of its cases 99 times the influence.

---
**So what is really hard?** Three things, and the share itself is not the main one:

1. **Few positives.** The model needs examples of the rare class. Their *number* matters more than their share.
2. **Overlap.** If rare cases look like normal ones, no trick separates them. Only better columns help.
3. **Mixed or wrong labels.** Ten wrong labels hardly matter among 10,000 rows of the common class. Among 50 rare rows they are a disaster.

The next program tests the first point. It trains on 10, 50 or 250 late loans, together with 500 or 5,000 paid ones. The test rows are the same each time. AUC (lesson 4) judges the order and does not depend on the share.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)
def loans(late, paid):                             # 8 columns, 4 of them carry a signal
    X = rng.normal(size=(late + paid, 8))
    X[:late, :4] += 0.8
    return X, np.r_[np.ones(late), np.zeros(paid)].astype(int)
X_test, y_test = loans(2000, 20_000)
print(" late   paid   share   mean AUC  lowest of 10")
for paid in [500, 5000]:
    for late in [10, 50, 250]:
        auc = []
        for _ in range(10):
            model = LogisticRegression().fit(*loans(late, paid))
            auc.append(roc_auc_score(y_test, model.decision_function(X_test)))
        print(f"{late:5} {paid:6} {late / (late + paid):7.1%} {np.mean(auc):9.3f} {min(auc):11.3f}")
```

Read down: with more late loans the AUC rises and the models become more alike. Now compare 50 of 550 with 50 of 5,050. The share falls from 9.1% to 1.0%, and the result is **not worse**. Extra common rows did no harm here.

?check | Which data set usually teaches a model most about the rare class? | 20 positives in 200 rows | 300 positives in 90,000 rows | 60 positives in 120 rows | 10 positives in 5 million rows | 1 | It has the most positives. The large number of common rows does not hide them.

!key Count the positives first | A low share lowers precision and makes 0.5 a bad threshold. It does not stop a model from learning. Few positives, overlap and wrong labels do.

---
drill | rare

=== weights | Class weights: make rare mistakes expensive
A model learns by making its loss small. In the log loss (lesson 3) every row counts once, so 990 common rows speak louder than 10 rare ones. A **class weight** lets a row of one class count several times. (This is not a weight of the model from lesson 2. The model's weights are learned; you set a class weight.)

!formula Weighted log loss | L = −Σ wᵢ × (yᵢ × ln pᵢ + (1 − yᵢ) × ln(1 − pᵢ)) / Σ wᵢ, where yᵢ is 1 for a positive row and 0 for a negative one, pᵢ is the predicted probability, wᵢ is the weight of the row's class, and Σ adds over all rows.

What does a weight do? Take the simplest model: one constant probability for everybody. Ten parcels, two of them late.

```anim One weight moves the best answer
late = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]).reshape(2, 5)
F("Ten parcels, two are late. A model may give only one number for all.", T("late"), P("late", late, hl=late == 1))
F("With equal weights the best constant is the real share: 2 of 10.", T("2 / (2 + 8)"), P("late", 2), P("on time", 8), O("→"), P("best p", 0.2, mark=True))
F("Now each late parcel counts four times. The model sees 8 late and 8 on time.", T("weight 4 for late parcels"), P("weight", np.where(late == 1, 4, 1), hl=late == 1))
F("The best constant is now 0.5. Nothing about the parcels has changed.", T("(4 * 2) / (4 * 2 + 8)"), P("late, weighted", 8, hl=True), P("on time", 8), O("→"), P("best q", 0.5, hl=True))
F("The odds are late against on time. They rose from 0.25 to 1: exactly four times.", T("0.25 * 4"), P("old odds", 0.25), O("×"), P("weight", 4), O("="), P("new odds", 1.0, mark=True))
```

```python
import numpy as np
late = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
grid = np.arange(0.01, 1, 0.01)
def best(w):                                       # the constant with the smallest weighted loss
    loss = [-(w * np.log(q) * late + np.log(1 - q) * (1 - late)).sum() for q in grid]
    return grid[np.argmin(loss)].round(2)
for w in [1, 4, 8]:
    print(f"weight {w}: best constant {best(w)}   formula {w * 2 / (w * 2 + 8):.2f}")
```

The formula in the last column is (w × 2) / (w × 2 + 8). The program tries every constant and finds the same answers.

!def Class weight | A factor that multiplies the loss of every training row of one class. A weight of 4 has the same effect on the fitted loss as writing each row of that class four times.

?check | There are 5 positives and 95 negatives. Which weight for the positives makes both classes count equally? | 5 | 95 | 19 | 0.05, because the weight must be equal to the share of the positives in the data | 2 | 95 / 5 = 19. Then the positives count 5 × 19 = 95, the same as the negatives.

---
Most people do not choose a number. They write `class_weight="balanced"`:

!formula Balanced weights | w_c = n / (k × n_c), where w_c is the weight of class c, n is the number of rows, k is the number of classes and n_c is the number of rows in class c. All classes then have the same total weight, n / k.

A hospital wants to know which patients may fall. The next program fits a weighted logistic regression by hand. It uses Newton's method: like gradient descent, but each step also uses the curvature of the loss, so a few steps are enough. This is a lesson in method, not medical advice.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(3)
X = rng.normal(size=(3000, 2))                     # days since the last visit, age (scaled)
fall = (rng.random(3000) < 1 / (1 + np.exp(4 - X @ [1.0, 0.7]))).astype(int)
n1, n0 = fall.sum(), (fall == 0).sum()
balanced = {0: 3000 / (2 * n0), 1: 3000 / (2 * n1)}
print("events:", n1, " balanced weights:", {k: round(float(v), 2) for k, v in balanced.items()})

def fit(X, y, w, steps=25):                        # Newton steps on the weighted log loss
    Z, b = np.column_stack([np.ones(len(X)), X]), np.zeros(X.shape[1] + 1)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Z @ b))
        b += np.linalg.solve(Z.T @ (Z * (w * p * (1 - p))[:, None]), Z.T @ (w * (y - p)))
    return b
plain = fit(X, fall, np.ones(3000))
mine = fit(X, fall, np.where(fall == 1, balanced[1], balanced[0]))
sk = LogisticRegression(class_weight="balanced", C=1e6).fit(X, fall)
print("no weights:       ", plain.round(2))
print("balanced, by hand:", mine.round(2))
print("balanced, sklearn:", np.r_[sk.intercept_, sk.coef_[0]].round(2))
```

The two agree. (`C=1e6` makes the penalty of scikit-learn negligible.) The two feature weights hardly move, but the **intercept** jumps from −3.88 to −0.56. So the weighted model keeps almost the same order and gives everybody a much higher score.

!real Hospitals | A hospital can let patients with a high fall score get an extra visit. If it shows a number to nurses, the number must be a real probability. A weighted model's score is not one.

?check | A bank fits the same logistic regression with and without balanced weights. What changes most? | The intercept, so all scores rise | The order of the customers | The number of columns that the model needs in order to work | The unit of the features | 0 | The weights shift the level. When the model fits the data well, the slopes and the order stay nearly the same.

---
How far do the scores move? If each positive counts w times, the odds are multiplied by about w. So you can undo the weight:

!formula Undoing a class weight | p = q / (q + w × (1 − q)), where q is the probability from the weighted model, w is the weight of the positives divided by the weight of the negatives, and p is the corrected probability. The threshold 0.5 for q belongs to 1 / (1 + w) for p.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(3)
def patients(n):
    X = rng.normal(size=(n, 2))
    return X, (rng.random(n) < 1 / (1 + np.exp(4 - X @ [1.0, 0.7]))).astype(int)
X, fall = patients(6000)
X_new, fall_new = patients(6000)
W = 30                                             # each fall counts 30 times
p = LogisticRegression().fit(X, fall).predict_proba(X_new)[:, 1]
q = LogisticRegression(class_weight={0: 1, 1: W}).fit(X, fall).predict_proba(X_new)[:, 1]
back = q / (q + W * (1 - q))
print(f"real share {fall_new.mean():.3f}  mean p {p.mean():.3f}  mean q {q.mean():.3f}"
      f"  corrected {back.mean():.3f}")
print("AUC:", roc_auc_score(fall_new, p).round(3), roc_auc_score(fall_new, q).round(3))
same = (q >= 0.5) == (p >= 1 / (1 + W))
print(f"alarms, weighted at 0.5: {(q >= 0.5).sum()}, plain at {1 / (1 + W):.3f}:"
      f" {(p >= 1 / (1 + W)).sum()}, same decision for {same.mean():.1%}")
```

About 3.5% of the new patients fell. The plain model says 3.9% on average, and the weighted one says **41%**. After the correction it says 3.9% again. The AUC is the same, and so are 99.9% of the decisions. The weight of 30 only moved the threshold to 0.032.

For `"balanced"`, w is negatives / positives, so 1 / (1 + w) is the base rate: the threshold of balanced accuracy again.

```figure Weights push the probabilities far too high; the correction brings them back
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(3)
def patients(n):
    X = rng.normal(size=(n, 2)); return X, (rng.random(n) < 1 / (1 + np.exp(4 - X @ [1.0, .7]))).astype(int)
X, y = patients(6000); N, z = patients(60000); p = LogisticRegression().fit(X, y).predict_proba(N)[:, 1]; q = LogisticRegression(class_weight={0: 1, 1: 30}).fit(X, y).predict_proba(N)[:, 1]; b = q / (q + 30 * (1 - q)); fig, ax = plt.subplots(figsize=(6, 3.5))
g = np.array_split(np.argsort(p), 10); r = [z[i].mean() * 100 for i in g]; ax.plot([0, 100], [0, 100], color="#8A92A6", ls=":", lw=1.4)
ax.plot([q[i].mean() * 100 for i in g], r, "s-", color="#B42318", lw=1.6, ms=6); ax.plot([b[i].mean() * 100 for i in g], r, "o-", color="#1F8A4F", lw=1.6, ms=6)
ax.text(66, 9.5, "weighted model", ha="right", color="#B42318", fontsize=10.5); ax.text(19, 14.2, "after the correction", color="#1F8A4F", fontsize=10.5); ax.text(26, 23.6, "dotted: score = real share", color="#5b6272", fontsize=10, va="center"); ax.set_xlim(0, 100); ax.set_ylim(0, 26); ax.set_xlabel("mean score of the group (%)", fontsize=11); ax.set_ylabel("really fell (%)", fontsize=11)
```

Each mark is a tenth of 60,000 new patients. Lesson 15 studies such charts.

?check | A model was trained with weight 9 for the positives and gives a score of 0.5. What is the corrected probability? | 0.5 | 0.9 | 0.1 | 0.056, which is half of one ninth | 2 | 0.5 / (0.5 + 9 × 0.5) = 0.1. The odds of 1 are divided by 9.

---
**When do weights change more than the level?** When the model cannot describe the data fully: a small tree, a strong penalty or few columns. Then the weight tells it *where* to be good.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import average_precision_score
rng = np.random.default_rng(5)
def claims(n):                                     # four facts about an insurance claim
    X = rng.uniform(0, 10, (n, 4))
    odd = (X[:, 0] > 8) & (X[:, 1] > 7)
    return X, (rng.random(n) < np.where(odd, 0.3, 0.005)).astype(int)
X, false = claims(8000)
X_new, false_new = claims(8000)
print("false claims:", false.sum(), "of 8000")
for w in [None, "balanced"]:
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, class_weight=w,
                                  random_state=0).fit(X, false)
    p = tree.predict_proba(X_new)[:, 1]
    print(f"class_weight={str(w):8}  alarms at 0.5: {(p >= 0.5).sum():3}"
          f"  highest score {p.max():.2f}  average precision {average_precision_score(false_new, p):.2f}")
```

`DecisionTreeClassifier` is the tree of lesson 10. `min_samples_leaf=50` keeps at least 50 claims in each leaf. Without weights the tree raises no alarm at 0.5, with weights 620. Here the average precision (lesson 4) hardly differs, so again the order did not improve. On other data the weighted tree can choose clearly better questions, or worse ones. Try both and compare them on validation data.

Weights can also be different for **each row**. If a missed fraud of 2,000 euros hurts more than one of 20, pass `sample_weight=` to `fit`. scikit-learn multiplies it with the class weight. But the scores then mix chance and size. The topic on decisions shows a cleaner way.

| Setting | Where |
|---|---|
| `class_weight="balanced"` or `{0: 1, 1: 10}` | logistic regression, SVM, trees, forests |
| `sample_weight=` in `fit` | almost all scikit-learn models |
| `scale_pos_weight` | the weight of the positives in XGBoost |

?check | You need a **ranked list** of customers, and the logistic regression fits well. Will balanced weights help much? | Probably not, the order stays nearly the same | Yes, the AUC always rises with the weight of the rare class | Yes, because the scores become probabilities | No, because weights remove rows | 0 | Weights mostly move the level of the scores. A list needs only the order.

!key A weight is a hidden threshold | A class weight multiplies the odds. It rarely improves the order of a model that fits the data well, and it breaks the probabilities. Use it to tell a limited model what matters, and correct the scores if anyone reads them as chances.

---
drill | weights

=== sample | Undersampling, oversampling and SMOTE
You can also change the rows. **Resampling** makes the training data more balanced in one of three ways:

- **Undersampling:** drop some common rows.
- **Oversampling:** repeat rare rows.
- **Synthetic rows:** invent new rare rows, for example with SMOTE.

Undersampling has one real advantage: speed. A factory has 60,000 parts and 356 faults.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(6)
def parts(n):
    X = rng.normal(size=(n, 6))
    return X, (rng.random(n) < 1 / (1 + np.exp(6.2 - X[:, :3] @ [1.2, 0.8, 0.6]))).astype(int)
X, fault = parts(60_000)
X_new, fault_new = parts(60_000)
pos, neg = np.flatnonzero(fault == 1), np.flatnonzero(fault == 0)
print("faults:", len(pos), " good parts:", len(neg))
for ratio in [None, 20, 5, 1]:
    keep = neg if ratio is None else rng.choice(neg, ratio * len(pos), replace=False)
    rows = np.r_[pos, keep]
    p = LogisticRegression().fit(X[rows], fault[rows]).predict_proba(X_new)[:, 1]
    print(f"good parts per fault {str(ratio or 'all'):>3}: {len(rows):6} rows, "
          f"AUC {roc_auc_score(fault_new, p):.3f}, mean probability {p.mean():.3f}")
```

With 5 good parts per fault, the table is 28 times smaller and the AUC is the same. But the probabilities need a correction (last topic). And with *few* positives, a ratio of 1 throws away most of what you know about normal cases. A ratio of 5 to 20 is a safer first try.

!def Random undersampling | Training on all rare rows and a random part of the common rows. It saves time and memory, loses information about the common class, and raises the predicted probabilities.

!def Random oversampling | Repeating randomly chosen rare rows in the training data. It has nearly the same effect as a class weight, but the table becomes larger.

?check | You have 40 positives and 8,000 negatives. What does undersampling to 40 against 40 cost you? | Nothing, because balanced data is always the better data for a model | The positives | The order of the columns | Most knowledge about normal cases | 3 | It drops 7,960 of 8,000 negatives. The model sees few kinds of normal case, so its false alarms can rise.

---
Repeated rows bring no new information. **SMOTE** (synthetic minority oversampling technique) invents rows instead. Take a rare row, choose one of its nearest rare neighbours, and put a new row at a random place on the line between them.

```anim One synthetic row, step by step
P0 = np.array([[1, 2], [2, 4], [2, 1], [6, 5]]); a = np.array([1.0, 2.0]); b = np.array([2.0, 4.0])
F("Four rare rows with two columns, both already scaled.", T("P"), P("rare rows", P0))
F("Start from the first row. Measure its squared distance to the others.", T("((P - P[0]) ** 2).sum(axis=1)"), P("row", P0[0]), P("squared distance", np.array([5, 2, 34])))
F("Its two nearest neighbours are (2, 1) and (2, 4). Choose one at random: (2, 4).", T("k = 2"), P("rare rows", P0, hl=[(1, 0), (1, 1), (2, 0), (2, 1)], mark=[(0, 0), (0, 1)]))
F("Draw a random step between 0 and 1. Here it is 0.3.", T("step = 0.3"), P("start", a), P("neighbour − start", b - a), P("step", 0.3, hl=True))
F("Walk 30% of the way. This is the new row.", T("start + 0.3 * (neighbour - start)"), P("start", a), O("+"), P("0.3 × difference", 0.3 * (b - a)), O("="), P("new row", a + 0.3 * (b - a), mark=np.ones(2, bool)))
```

!formula SMOTE | new = x + u × (z − x), where x is a rare row, z is one of its k nearest rare neighbours, u is a random number between 0 and 1, and k is often 5.

```python
import numpy as np
def smote(P, n_new, k, rng):                       # P: the rare rows only, scaled numbers
    dist = np.sqrt(((P[:, None] - P[None]) ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)                 # a row is not its own neighbour
    near = dist.argsort(axis=1)[:, :k]
    i = rng.integers(0, len(P), n_new)             # start rows
    j = near[i, rng.integers(0, k, n_new)]         # one of the k neighbours of each
    step = rng.random((n_new, 1))                  # how far to walk, 0 to 1
    return P[i] + step * (P[j] - P[i])

P = np.array([[1.0, 2.0], [2.0, 4.0], [2.0, 1.0], [6.0, 5.0]])
new = smote(P, 200, 2, np.random.default_rng(0))
print(new[:4].round(2))
print("smallest and largest new values:", new.min(axis=0).round(2), new.max(axis=0).round(2))
```

No new value lies outside the old range. SMOTE fills gaps; it cannot tell you about a kind of rare case that you have never seen.

!def SMOTE | A resampling method that creates new rows of the rare class by drawing a random point on the line between a rare row and one of its nearest rare neighbours.

?check | SMOTE uses the rows (10, 0) and (20, 4) with a step of 0.25. What is the new row? | (12.5, 1) | (15, 2) | (17.5, 3), one quarter of the way back from the neighbour | (2.5, 1) | 0 | Start at (10, 0) and add a quarter of the difference (10, 4).

---
```figure SMOTE draws between rare rows, also where only normal rows live
rng = np.random.default_rng(6); a = rng.normal([-2.2, 1.6], .35, (9, 2)); c = rng.normal([2.2, -1.2], .35, (3, 2)); P = np.r_[a, c]; N = rng.normal(0, .85, (230, 2)); d = ((P[:, None] - P[None]) ** 2).sum(2); i = rng.integers(0, 12, 120); j = d.argsort(1)[i, rng.integers(1, 6, 120)]; S = P[i] + rng.random((120, 1)) * (P[j] - P[i])
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.scatter(*N.T, s=12, color="#B9BDC7", label="normal rows"); ax.scatter(*S.T, s=22, marker="x", color="#B42318", lw=1.2, label="SMOTE rows"); ax.scatter(*P.T, s=42, color="#2F5BD3", zorder=4, label="real rare rows"); ax.legend(fontsize=10, frameon=False, loc="upper right", handletextpad=.3); ax.set_xlabel("feature 1 (scaled)", fontsize=11); ax.set_ylabel("feature 2 (scaled)", fontsize=11); ax.set_ylim(-3, 3.6)
```

The small group on the right has only 3 rows, so with 5 neighbours the lines cross the whole normal area. The new rows there carry a wrong label.

Before you use SMOTE, check four points:

- **Scale first.** It uses distances, as in lesson 7.
- **Only real numbers.** Halfway between "bus" and "train", or between 0 and 1 child, means nothing.
- **Clean labels.** One wrong rare label creates a cloud of wrong rows.
- **Not in many columns.** Neighbours mean little there (lesson 7).

scikit-learn has no SMOTE. The separate library imbalanced-learn does, and it also has a version for tables with categories.

?check | Why can SMOTE put rows in a place where only normal cases occur? | It copies normal rows by mistake | It adds large random noise to the rare rows | It does not look at the common class | Its step is always exactly one half, so each new row lands in the middle of the whole table | 2 | Plain SMOTE looks only at rare rows. The line between two of them may cross any area.

---
**Resample only the training folds.** If you copy rows first and split afterwards, copies of the same row land on both sides. Below, the labels are pure chance, so nothing can be learned.

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score
rng = np.random.default_rng(8)
X = rng.normal(size=(1500, 5))
y = rng.permutation(np.r_[np.ones(60), np.zeros(1440)]).astype(int)   # labels by pure chance
def copies(X, y):                                  # repeat the rare rows until classes are equal
    pos = np.flatnonzero(y == 1)
    rows = np.r_[np.arange(len(y)), rng.choice(pos, len(y) - 2 * len(pos))]
    return X[rows], y[rows]
def cv(X, y, inside):
    s = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        A, a = copies(X[tr], y[tr]) if inside else (X[tr], y[tr])
        p = KNeighborsClassifier(5, weights="distance").fit(A, a).predict_proba(X[te])[:, 1]
        s.append(average_precision_score(y[te], p))
    return np.mean(s)
print("copies made before the split:   ", cv(*copies(X, y), False).round(3), "(share of positives 0.5)")
print("copies only in training folds:  ", cv(X, y, True).round(3), "(share of positives 0.04)")
```

`KNeighborsClassifier` with `weights="distance"` lets nearer rows count more (lesson 7). Copying before the split gives an average precision of 0.950, close to perfect. It is false: the model recognised copies. Done correctly, the score is 0.046, close to the share of positives, 0.04.

There is a second error: the test folds are half positive, unlike real use. Never resample validation or test data.

!warn The order of steps | Split first. Then resample inside each training fold, fit, and score on untouched rows. The `Pipeline` of imbalanced-learn does this for you: it resamples during `fit` and not during `predict`.

?check | A report says: "We applied SMOTE to all 5,000 rows, then ran 5-fold cross-validation: recall 0.97." What is the main problem? | Five folds are too few | SMOTE needs at least 10,000 rows | Recall cannot be measured with folds, since each fold has another number of positives | New rows were made from test rows | 3 | Synthetic rows in the training folds lie next to the real test rows they came from. The score is too good.

---
**Does resampling help?** Compare five ways on the same data. A missed fault costs 500 euros and a false alarm 20. For each way, the threshold is chosen on validation data. The test data is used once.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
rng = np.random.default_rng(12)
def parts(n):
    X = rng.normal(size=(n, 4))
    return X, (rng.random(n) < 1 / (1 + np.exp(5.8 - X[:, :3] @ [1.3, 0.9, 0.6]))).astype(int)
X, y = parts(12_000); X_val, y_val = parts(12_000); X_te, y_te = parts(12_000)
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
i = rng.integers(0, len(pos), len(neg) - len(pos))           # start rows for the new points
d = ((X[pos][:, None] - X[pos][None]) ** 2).sum(axis=2)
j = d.argsort(axis=1)[i, rng.integers(1, 6, len(i))]         # one of the 5 nearest neighbours
new = X[pos][i] + rng.random((len(i), 1)) * (X[pos][j] - X[pos][i])
half = np.r_[pos, rng.choice(neg, len(pos), replace=False)]
more = np.r_[np.arange(len(y)), rng.choice(pos, len(neg) - len(pos))]
data = {"nothing": (X, y, None), "class weights": (X, y, "balanced"),
        "undersampling": (X[half], y[half], None), "oversampling": (X[more], y[more], None),
        "SMOTE": (np.r_[X, new], np.r_[y, np.ones(len(new), int)], None)}
def cost(real, alarm): return 500 * (real & ~alarm).sum() + 20 * (~real & alarm).sum()
print("faults:", y.sum(), y_val.sum(), y_te.sum(), "  no alarm costs", cost(y_te == 1, y_te > 1))
print("                average    mean     cost     chosen    cost")
print("method          precision  prob.    at 0.5   threshold  there")
for name, (A, a, w) in data.items():
    m = LogisticRegression(class_weight=w).fit(A, a)
    p, q = m.predict_proba(X_val)[:, 1], m.predict_proba(X_te)[:, 1]
    grid = np.quantile(p, np.arange(0.5, 1, 0.005))
    t = grid[np.argmin([cost(y_val == 1, p >= g) for g in grid])]
    print(f"{name:14} {average_precision_score(y_te, q):8.3f} {q.mean():8.3f}"
          f" {cost(y_te == 1, q >= 0.5):9} {t:9.3f} {cost(y_te == 1, q >= t):9}")
```

1. **At 0.5, plain training looks worst** (66,080 euros, more than no alarm at all). This is why people believe that they must balance the data.
2. **With a chosen threshold, all five are close**: 41,960 to 43,800 euros. With 132 faults, such differences can be luck.
3. **Only plain training gives usable probabilities.** Its mean is 0.010, near the real share of 0.011. The others say about 26%.

This is one data set, not a law. The paper at the end of this lesson found the same pattern for logistic regression in many simulations. Other models can react differently, so test it.

?check | After a fair comparison, SMOTE and the plain model cost the same at their best thresholds. Which do you use? | SMOTE, since more data is always better | The plain model: it is simpler, it trains faster, and its probabilities need no correction | Both, and add up their two alarms | Neither, because equal costs prove that both failed | 1 | It is simpler, it trains faster and its probabilities can be used directly.

!key Resampling changes the data, not the knowledge | Undersample to save time. Test oversampling and SMOTE against "do nothing and choose a threshold". Resample only inside the training folds.

---
drill | sample

=== decide | From scores to a list of work
A score helps nobody until someone acts on it. Lesson 4 gave two thresholds from costs: a / m if every action costs a, and a / (a + m) if only false alarms cost a. Here m is the cost of a missed case.

A leak that a water company misses costs 900 euros. Each visit costs 30, also a useful one. So the threshold is 30 / 900 = 0.033. The same answer can come from data: `TunedThresholdClassifierCV` tries many thresholds with cross-validation. `make_scorer` turns our cost function into a scoring rule; `greater_is_better=False` says that low is good.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV
rng = np.random.default_rng(21)
def leaks(n):
    X = rng.normal(size=(n, 3))
    return X, (rng.random(n) < 1 / (1 + np.exp(6 - X @ [1.4, 1.0, 0.7]))).astype(int)
X, leak = leaks(20_000)
X_new, leak_new = leaks(20_000)
def cost(y, alarm): return 30 * alarm.sum() + 900 * ((y == 1) & (alarm == 0)).sum()
rule = make_scorer(cost, greater_is_better=False)
model = TunedThresholdClassifierCV(LogisticRegression(), scoring=rule, cv=5).fit(X, leak)
plain = LogisticRegression().fit(X, leak)
print("threshold chosen by cross-validation:", round(float(model.best_threshold_), 3))
print("threshold from the costs, 30 / 900:  ", round(30 / 900, 3))
for name, alarm in [("no visits", np.zeros(20_000)), ("threshold 0.5", plain.predict(X_new)),
                    ("chosen threshold", model.predict(X_new))]:
    print(f"{name:17} cost {cost(leak_new, alarm):9,.0f}")
```

The two thresholds, 0.048 and 0.033, differ, because a few hundred leaks give only a rough picture of the cost. With good probabilities, trust the formula. Otherwise, trust the search. Both are far better than 0.5: the cost falls from 228,090 to 155,370 euros.

!warn Read the default | Without `scoring=`, `TunedThresholdClassifierCV` uses balanced accuracy. Then it chooses the costs for you.

?check | A reminder call costs 2 euros, whether or not the patient would have come. A missed appointment costs the clinic 80 euros. Suppose that a call always works. From which probability of a missed appointment should it call? | 0.5 | 0.40 | 0.025 | 0.0244, because 2 is divided by the sum of both costs whenever a call is made | 2 | Every call costs money, so the threshold is a / m = 2 / 80.

---
**When cases have different sizes.** One fraud costs 20 euros, another 3,000. Then one threshold for all is wrong. Compare the **expected loss** of each case with the cost of a check:

!formula Check or not | Check a case when p × v > a, where p is its probability, v is the value lost if it is missed, and a is the cost of one check. p × v is the expected loss.

```anim Six payments, two checks
p = np.array([.60, .30, .20, .08, .05, .01]); v = np.array([20, 100, 40, 900, 100, 2000]); e = p * v
F("Six payments with the probability of fraud and the amount. A check costs 15 euros.", T("p, amount"), P("p", p), P("amount", v))
F("Sorted by probability, the first two would be the ones to check.", T("largest p first"), P("p", p, hl=[(0, 0), (0, 1)]), P("amount", v))
F("Multiply: the expected loss of each payment.", T("p * amount"), P("expected loss", e.round(1)))
F("Two checks are possible today. The largest expected losses win: 72 and 30.", T("largest p * amount first"), P("expected loss", e.round(1), mark=[(0, 3), (0, 1)]))
F("A third check is worth it too: 20 is more than 15. The others are not.", T("p * amount > 15"), P("expected loss", e.round(1), mark=[(0, 3), (0, 1), (0, 5)], ghost=[(0, 0), (0, 2), (0, 4)]))
F("The most likely fraud is not on the list. Its expected loss is 12 euros, and a check costs 15.", T("0.60 * 20"), P("p", .6), P("amount", 20), P("expected loss", 12.0, hl=True))
```

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(14)
def payments(n):
    amount = rng.lognormal(4, 1.2, n).round(2)               # euros
    X = np.column_stack([np.log(amount), rng.normal(size=(n, 2))])
    chance = 1 / (1 + np.exp(7.6 - X @ [0.4, 1.2, 0.8]))
    return X, amount, rng.random(n) < chance
X, amount, fraud = payments(30_000)
X_new, amount_new, fraud_new = payments(30_000)
p = LogisticRegression().fit(X, fraud).predict_proba(X_new)[:, 1]
CHECK = 15                                                   # euros for one check by a person
def report(name, chosen):
    saved = amount_new[chosen & fraud_new].sum() - CHECK * chosen.sum()
    print(f"{name:32} {chosen.sum():5} checks {(chosen & fraud_new).sum():4} frauds"
          f" {saved:8,.0f} euros saved")
average = amount[fraud].mean()
print("mean fraud amount in training:", average.round(0))
report("p above 0.5", p > 0.5)
report("p above 15 / mean amount", p > CHECK / average)
report("p x amount above 15", p * amount_new > CHECK)
```

The third rule finds **fewer** frauds, 32 instead of 42, and saves **more** money, 12,603 euros instead of 8,975. Report the measure that fits the goal.

This works only if p is a real probability. With the scores of a weighted model, p × v is far too high.

!real Banks | A bank can order its fraud checks by expected loss, and add a rule that some small payments are checked too. Otherwise thieves learn that small amounts are safe.

?check | A check costs 12 euros. Which payment should be checked? | p = 0.90, amount 10 | p = 0.02, amount 800 | p = 0.10, amount 100 | p = 0.50, amount 20 | 1 | 0.02 × 800 = 16, more than 12. The other expected losses are 9, 10 and 10.

---
**When people are the limit.** The team can visit k pipes this week. Then sort by score and take the first k. Lesson 4 named the measure *precision at k*. A second number makes it easier to judge:

!formula Precision at k and lift | precision at k = found / k. Lift at k = (found / k) / s. Here found is the number of positives among the k highest scores, and s is the share of positives among all cases. Random order gives a lift of 1.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(21)
def leaks(n):
    X = rng.normal(size=(n, 3))
    return X, (rng.random(n) < 1 / (1 + np.exp(6 - X @ [1.4, 1.0, 0.7]))).astype(int)
X, leak = leaks(20_000)
X_new, leak_new = leaks(20_000)
p = LogisticRegression().fit(X, leak).predict_proba(X_new)[:, 1]
order = np.argsort(-p, kind="stable")                        # highest score first
share = leak_new.mean()
print(f"leaks: {leak_new.sum()} of 20,000 pipes, a share of {share:.2%}")
print("    k  leaks found  precision  recall  lift")
for k in [20, 100, 500, 2000]:
    found = leak_new[order[:k]].sum()
    print(f"{k:5} {found:12} {found / k:10.2f} {found / leak_new.sum():7.2f} {found / k / share:5.0f}")
```

Among the first 20 pipes, 15 leak. That is 57 times better than visiting pipes at random. Further down the list, visits are less useful. With 30 euros a visit and 900 a leak, a longer list is worth its cost while more than 1 in 30 of the *further* visits finds a leak.

?check | 2% of customers leave each month. Of the 50 customers with the highest scores, 15 leave. What is the lift at 50? | 0.3 | 7.5 | 30 | 15 | 3 | Precision at 50 is 15 / 50 = 0.30, and 0.30 / 0.02 = 15.

---
**Count alerts per day.** A test set has no days, but a team does. Here a threshold is set so that 25 alarms come per day on average, and the team can handle exactly 25.

```python
import numpy as np
rng = np.random.default_rng(4)
days, per_day, team = 60, 4000, 25
p = 1 / (1 + np.exp(-rng.normal(-5.5, 1.2, (days, per_day))))
p[40:] = np.minimum(p[40:] * 1.3, 1)                          # from day 41 all scores are higher
t = np.sort(p[:20].ravel())[-20 * team]                      # 25 alarms a day on average, days 1-20
alarms = (p >= t).sum(axis=1)
print("threshold:", t.round(3))
for name, part in [("days  1-20", alarms[:20]), ("days 21-40", alarms[20:40]),
                   ("days 41-60", alarms[40:])]:
    print(f"{name}: mean {part.mean():4.1f}, from {part.min()} to {part.max()}")
waiting, line = 0, []
for a in alarms:
    waiting = max(0, waiting + a - team)
    line.append(waiting)
print("cases still waiting after day 20, 40, 60:", line[19], line[39], line[59])
```

```figure A fixed threshold does not give fixed work: the queue grows when scores rise
rng = np.random.default_rng(4); p = 1 / (1 + np.exp(-rng.normal(-5.5, 1.2, (60, 4000)))); p[40:] = np.minimum(p[40:] * 1.3, 1); t = np.sort(p[:20].ravel())[-500]; a = (p >= t).sum(1); w, L = 0, []
for v in a: w = max(0, w + v - 25); L.append(w)
fig, ax = plt.subplots(2, 1, figsize=(6, 4.2), sharex=True, height_ratios=[1.2, 1]); d = np.arange(1, 61); ax[0].bar(d, a, color=["#B9BDC7"] * 40 + ["#2F5BD3"] * 20, width=.8); ax[0].axhline(25, color="#16171B", lw=1.4, ls="--"); ax[0].text(1, 45, "dashed: the team's 25 checks a day", fontsize=10); ax[0].text(40.3, 64, "scores rise by 30%", fontsize=10, color="#2F5BD3", ha="right")
ax[0].set_ylim(0, 76); ax[0].set_ylabel("alarms", fontsize=11); ax[1].plot(d, L, color="#B42318", lw=2.2); ax[1].set_ylabel("waiting", fontsize=11); ax[1].set_xlabel("day", fontsize=11); fig.align_ylabels(); fig.tight_layout()
```

Even in calm weeks the number runs from 16 to 38, and some cases wait. When the scores rise by 30% after day 40, for example because prices went up, alarms almost double. After 20 days, 488 cases are waiting.

- **A fixed threshold** gives each case the same rule, but the work changes.
- **The top k each day** gives steady work, but on a quiet day weak cases are checked, and on a bad day strong ones are left out.
- **Both together** often works: the top k, and only cases with p × v > a. When the number of alarms moves, look for the reason.

People who get mostly false alarms stop reading them (**alarm fatigue**). So agree on the workload with the team before you start.

!real Emergency care | A hospital can test a warning score silently for some weeks: it counts alarms per ward and per shift, and shows them to nobody. Then the staff decide which number they can answer.

?check | A team handles 30 alerts a day, and the threshold gives 30 on average. What will happen? | On many days there will be more than 30 alerts, and some cases will have to wait | Each day brings exactly 30 | The queue stays empty, because the average equals the capacity | The precision will be 30% | 0 | An average hides the ups and downs. Busy days leave cases behind, so plan a reserve.

!key The list must fit the team | Take the threshold from costs, the length of the list from capacity, and the order from p × v when sizes differ. Count alerts per day before you start.

---
drill | decide

=== honest | Report rare events honestly
"The model finds 80% of the cases." Ask at once: 80% of **how many**? An interval for a share answers this. The simple formula p ± 1.96 × √(p(1 − p) / n) fails for small numbers: for 10 of 10 it gives a width of 0. The **Wilson interval** works better.

!formula Wilson interval | (p + z² / 2n ± z × √(p(1 − p) / n + z² / 4n²)) / (1 + z² / n), where p is the observed share, n is the number of cases behind it, and z is 1.96 for 95%. For recall, n is the number of positives. For precision, n is the number of alarms.

```python
import numpy as np
def wilson(hits, n, z=1.96):
    share = hits / n
    middle = share + z ** 2 / (2 * n)
    half = z * np.sqrt(share * (1 - share) / n + z ** 2 / (4 * n ** 2))
    return (middle - half) / (1 + z ** 2 / n), (middle + half) / (1 + z ** 2 / n)
for hits, n in [(8, 10), (40, 50), (160, 200), (800, 1000), (10, 10)]:
    low, high = wilson(hits, n)
    print(f"{hits:4} of {n:4} found: recall {hits / n:.2f}, 95% interval {low:.2f} to {high:.2f}")
```

8 of 10 fits a true recall of 0.49 and also one of 0.94. Even 10 of 10 does not prove more than about 0.72. To halve the width, you need about four times as many positives.

```figure The interval for a recall of 80% is wide until there are hundreds of positives
n = np.array([10, 20, 50, 100, 200, 500, 1000]); p, z = .8, 1.96; m = (p + z**2 / 2 / n) / (1 + z**2 / n); h = z * np.sqrt(p * (1 - p) / n + z**2 / 4 / n**2) / (1 + z**2 / n)
fig, ax = plt.subplots(figsize=(6, 3.2)); x = np.arange(7); ax.vlines(x, (m - h) * 100, (m + h) * 100, color="#2F5BD3", lw=9, alpha=.45); ax.scatter(x, [80] * 7, color="#16171B", s=34, zorder=3)
for i in x: ax.text(i, (m - h)[i] * 100 - 5.5, f"±{h[i] * 100:.0f}", ha="center", fontsize=10.5)
ax.set_xticks(x, [f"{v:,}" for v in n]); ax.set_ylim(38, 100); ax.set_xlabel("number of positives in the test data", fontsize=11); ax.set_ylabel("recall (%)", fontsize=11)
```

?check | A test set has 100,000 rows and 25 positives. The model finds 20. How exact is the recall of 0.80? | Very exact, because of the 100,000 rows | Rough: recall looks only at the 25 positives, not at the 100,000 rows | Exact to three decimals | It cannot be calculated for such different classes | 1 | Recall uses only the positives. For 20 of 25 the Wilson interval is about 0.61 to 0.91.

---
**Split with care.** With few positives a random fold can have none, so use stratified folds (lesson 6). If rows belong together, keep the groups whole. `StratifiedGroupKFold` tries to do both. A vet service has 60 farms with 20 cows each.

```python
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
rng = np.random.default_rng(9)
farm = np.repeat(np.arange(60), 20)                          # 60 farms with 20 cows each
risk = np.where(np.arange(60) < 40, 0.0, rng.uniform(0, 0.15, 60))   # 40 farms are free of it
sick = (rng.random(1200) < risk[farm]).astype(int)
print("sick cows:", sick.sum(), "on", len(np.unique(farm[sick == 1])), "farms")
for name, folds, g in [
        ("stratified", StratifiedKFold(5, shuffle=True, random_state=0), None),
        ("group", GroupKFold(5), farm),
        ("stratified group", StratifiedGroupKFold(5, shuffle=True, random_state=0), farm)]:
    parts = list(folds.split(farm, sick, g))
    count = [int(sick[te].sum()) for _, te in parts]
    both = np.mean([len(np.intersect1d(farm[tr], farm[te])) for tr, te in parts])
    print(f"{name:17} sick cows per fold {count}, farms on both sides {both:.0f}")
```

Stratified folds are even, but almost all farms are on both sides, so the test is too easy for a model that will meet new farms. `GroupKFold` keeps farms whole and gives uneven folds, from 2 to 10 sick cows. `StratifiedGroupKFold` also keeps them whole and gets closer to even, from 3 to 7.

Uneven folds make the *mean* of fold scores unstable. Repeat with other seeds, or collect the out-of-fold predictions of all rows and calculate recall once.

?check | Sick cows are found on 9 of 60 farms, and the model will be used on new farms. Which folds fit? | Random folds | Random folds with exactly the same number of rows in each | Stratified folds that ignore the farm | Stratified folds that keep farms whole | 3 | New farms call for whole farms in the test. Stratifying helps to spread the few positive farms over the folds.

---
**When the share changes.** A model learned with 25% positives, because you undersampled. Or it learned in a year with 1% fraud, and now there is 3%. If the cases *inside* each class still look the same, only the odds need a new factor.

!formula Moving to a new share | new odds = odds × (s₂ / (1 − s₂)) / (s₁ / (1 − s₁)), where odds = p / (1 − p), s₁ is the share of positives in the training sample and s₂ the share where the model is used. Then new p = new odds / (1 + new odds).

```anim From a sample with half positives back to real life
F("A model learned from a sample in which 50% were fraud. It gives a payment 0.80.", T("p = 0.80"), P("share in sample", 0.5), P("p", 0.8, hl=True))
F("Turn the probability into odds: 0.80 against 0.20.", T("0.80 / 0.20"), P("odds", 4.0, hl=True))
F("The odds of fraud in the sample were 1. In real life, 1% are fraud: odds of 1 to 99.", T("(0.01 / 0.99) / (0.5 / 0.5)"), P("sample", 1.0), P("real life", 0.0101), O("→"), P("factor", 0.0101, hl=True))
F("Multiply the odds by this factor.", T("4 * 0.0101"), P("new odds", 0.0404, hl=True))
F("Turn the odds back into a probability. Fraud is far less likely than 0.80, but four times more likely than usual.", T("0.0404 / 1.0404"), P("before", 0.8), O("→"), P("after", 0.0388, mark=True))
```

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(17)
def calls(n, base):
    X = rng.normal(size=(n, 2))
    return X, (rng.random(n) < 1 / (1 + np.exp(base - X @ [1.0, 0.6]))).astype(int)
def move(p, old, new):                                       # old and new share of positives
    odds = p / (1 - p) * (new / (1 - new)) / (old / (1 - old))
    return odds / (1 + odds)
X, y = calls(40_000, 5)
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
rows = np.r_[pos, rng.choice(neg, 3 * len(pos), replace=False)]
model = LogisticRegression().fit(X[rows], y[rows])           # a sample with 25% positives
X_new, y_new = calls(40_000, 5)
p = model.predict_proba(X_new)[:, 1]
print("share in the sample:", y[rows].mean(), "  in the full data:", y.mean().round(4))
fixed = move(p, 0.25, y.mean())
print(f"new rows: real share {y_new.mean():.4f}, model {p.mean():.4f}, corrected {fixed.mean():.4f}")
top = p >= np.quantile(p, 0.9)
print(f"top 10%:  real share {y_new[top].mean():.4f}, model {p[top].mean():.4f},"
      f" corrected {fixed[top].mean():.4f}")
```

The model says 19% on average, while 1.3% are real. The correction repairs both the total and the top tenth. The order stays the same.

!def Prior correction | Changing predicted probabilities from the share of positives in the training sample to another share, by multiplying the odds. It is valid only if the cases within each class have not changed.

!warn Only the share may differ | If thieves change their method, the cases inside the class are new. No factor repairs that. Collect new labels and train again.

?check | You trained on all 200 frauds and on 10% of the honest payments. A score has odds of 2. What are the corrected odds? | 0.2 | 20 | 2 | 0.02, since both the odds and the share of honest payments must be divided by ten | 0 | Ten times fewer honest rows make the odds ten times too high. So divide by 10.

---
**When is it no longer classification?** A classifier learns from positives. If there are only a handful, or if tomorrow's cases will look different, it has nothing to learn from. **Anomaly detection** learns what is normal and reports what is far from it. Lesson 19 explains the isolation forest used here; for now, a higher score means "stranger".

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
rng = np.random.default_rng(3)
def day(n, known, unknown):
    X = rng.normal(size=(n, 4))
    X[:known, 0] += 4                                        # the known fault: column 0 is high
    X[known:known + unknown, 1:3] -= 4                       # a new fault: columns 1 and 2 are low
    return X, np.r_[np.ones(known), np.full(unknown, 2), np.zeros(n - known - unknown)]
X, kind = day(6000, 60, 0)                                   # the past has only the known fault
X_new, kind_new = day(6000, 30, 30)
learned = LogisticRegression().fit(X, kind == 1).predict_proba(X_new)[:, 1]
strange = -IsolationForest(random_state=0).fit(X).score_samples(X_new)     # higher = stranger
for name, s in [("classifier", learned), ("anomaly score", strange)]:
    top = np.argsort(-s)[:100]
    print(f"{name:14} top 100: known faults {(kind_new[top] == 1).sum()} of 30,"
          f" new faults {(kind_new[top] == 2).sum()} of 30")
```

The classifier finds the known fault almost perfectly and is **blind** to the new one. The anomaly score finds the new fault, but it is worse at the known one.

| Situation | Method |
|---|---|
| hundreds of labelled cases, the same kinds return | classifier |
| 10 to 50 cases | a very simple classifier or expert rules, with wide intervals shown |
| almost no labels, or new kinds appear | anomaly detection, checked by people |
| known and new kinds together | both lists, and feed the results back as labels |

The limits in this table are rules of thumb. One more trap: **you see only what you checked**. If the team checks only alarms, missed cases never get a label, and the next model learns that they are normal. Check a small random sample of the other cases too, for example 1 in 200, and count each one 200 times when you estimate recall.

?check | A bank has 9 known cases of a new kind of theft, and the method changes every month. What fits best? | SMOTE, until there are 9,000 cases | A deep tree with balanced weights and no other limits | Anomaly scores, checked by people, because next month's cases will look different | Nothing, because rare events cannot be studied at all | 2 | Nine old cases say little about next month. Looking for unusual behaviour does not need labels.

!key Small numbers need plain words | Give the number of positives and an interval with every recall. Keep groups whole. Correct probabilities when the share has changed. Look for new kinds of cases separately.

---
drill | honest

=== mistakes | Mistakes to watch for
- **Balancing the data as a reflex.** First train on the data as it is and choose a threshold.
- **Comparing methods at 0.5.** Give each one its own threshold from validation data.
- **Reading weighted or resampled scores as probabilities.** Correct them, or say that they are only an order.
- **Resampling before the split.** Copies and synthetic rows leak into the test folds.
- **Reporting recall without the number of positives.** 8 of 10 and 800 of 1,000 are not the same evidence.
- **Planning for the average day.** Look at the busiest days as well.

=== summary | Summary
| Idea | Remember |
|---|---|
| base rate | precision falls with it; recall and AUC do not |
| what is hard | few positives, overlap, wrong labels; not the share itself |
| class weight w | multiplies the odds by about w; 0.5 becomes 1 / (1 + w) |
| balanced weights | n / (k × n_c); same as a threshold at the base rate |
| undersampling | saves time; correct the probabilities |
| SMOTE | new = x + u × (z − x); numbers only, scaled, training folds only |
| threshold | a / m, or a / (a + m) if only false alarms cost |
| different sizes | check when p × v > a; largest p × v first |
| Wilson interval | n is the number of positives for recall |
| new share | multiply the odds by the ratio of the two prior odds |

**Interview questions.** *How do you handle imbalanced data?* I count the positives, train on the data as it is, judge the order with a precision-recall curve, and choose the threshold from costs or capacity. Weights and resampling are experiments that must beat this. *What does class_weight="balanced" do?* It gives both classes the same total weight. The scores rise, and the threshold 0.5 then acts like a threshold at the base rate. *Why not use SMOTE every time?* It adds no information, it can place rows in the wrong area, and it spoils the probabilities. *The team can check 50 cases a day. What do you report?* Precision and recall at 50 per day, the lift, and the number found against the present method. *When do you use anomaly detection?* When there are almost no labels or when new kinds of cases matter.

---
**Exam practice.** Write first, then open the model answer.

?write | An alarm has recall 0.75 and a false positive rate of 0.02. The base rate is 0.5%. Calculate the precision and explain it. (short) | Take 10,000 cases: 50 positives and 9,950 negatives. The alarm finds 0.75 × 50 = 37.5 and rings falsely for 0.02 × 9,950 = 199. Precision = 37.5 / 236.5 = 0.16. Only about one alarm in six is right, because there are 199 negatives for each positive.

?write | What does a class weight of 20 for the positives do to the odds of a well-fitting logistic regression? Which threshold on the plain model gives about the same decisions as 0.5 on the weighted one? (short) | It multiplies the odds by about 20, mainly through the intercept, so the probabilities are too high and the order hardly changes. The threshold 0.5 means odds of 1. In the plain model these are odds of 1/20, a probability of 1 / 21 = 0.048.

?write | Describe how SMOTE makes one new row, and name two situations in which it is unsafe. (short) | Take a rare row x, find its k nearest rare neighbours, choose one of them, z, at random, draw u between 0 and 1, and create x + u × (z − x). It is unsafe with category columns, because values between categories mean nothing, and when the rare class has separate small groups, because the lines cross areas of the common class.

?write | A model was trained on all positives and on 1 in 50 negatives. It gives a case 0.60. What is the corrected probability? (short) | The odds are 0.60 / 0.40 = 1.5. The negatives were made 50 times rarer, so the odds are 50 times too high: 1.5 / 50 = 0.03. The probability is 0.03 / 1.03 = 0.029.

?write | A colleague balances a data set of 20,000 rows and 100 positives with SMOTE, runs 10-fold cross-validation and reports 98% accuracy. List the errors and describe a correct study. (long) | Errors: 1. SMOTE came before the split, so training folds hold synthetic rows made from test rows. 2. The test folds are balanced, but the real share is 0.5%, so their precision means nothing. 3. On the real data, "always no" gets 99.5% accuracy. 4. There is no baseline and no interval. A correct study: set aside an untouched, stratified test set. On the rest, use cross-validation to compare the plain model, class weights and SMOTE, with resampling only in the training folds. Judge the order with average precision against the base rate of 0.005. Choose the threshold from costs or capacity with out-of-fold predictions. Fit the chosen model on all training rows and use the test set once. Report precision, and recall with its Wilson interval and the number of positives.

?write | A bank's team can check 40 payments a day. A check costs 12 euros. You have a model with trustworthy probabilities. Describe how you build the daily list, how you test it before launch, and what you watch afterwards. (long) | List: for each payment calculate the expected loss, probability × amount. Drop payments where it is not above 12 euros. Sort by expected loss, largest first, and take at most 40. Test: use later data that played no part in training, and build the list day by day. Report the euros saved minus 12 per check, precision at 40, and recall with an interval. Compare with a simple rule, such as checking the 40 largest amounts. Afterwards: watch the number of payments above the limit, the mean probability against the real share of fraud, and precision each week. Check a small random sample outside the list to see missed and new kinds of fraud. If only the share changes, correct the odds. If the cases change, train again.

---
**Sources and further reading.** The data and examples are our own.

- scikit-learn developers, *Tuning the decision threshold for class prediction*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/modules/classification_threshold.html). Why 0.5 is often not ideal, and how `TunedThresholdClassifierCV` works and which rule it uses by default.
- scikit-learn developers, *LogisticRegression*, reference: [scikit-learn.org](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html). The formula of the balanced weights, and how class and sample weights combine.
- imbalanced-learn developers, *Common pitfalls and recommended practices*, user guide: [imbalanced-learn.org](https://imbalanced-learn.org/stable/common_pitfalls.html). Why resampling belongs inside the training folds.
- Charles Elkan, *The Foundations of Cost-Sensitive Learning*, IJCAI conference, 2001: [ijcai.org](https://ijcai.org/proceedings/2001/133), free to read. Thresholds from costs, the effect of a new base rate, and the advice to train on the data as it is.
- N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer, *SMOTE: Synthetic Minority Over-sampling Technique*: [arxiv.org](https://arxiv.org/abs/1106.1813), free copy of the journal article with DOI 10.1613/jair.953. The original idea of synthetic rows.
- NIST, *e-Handbook of Statistical Methods*, confidence intervals for a proportion: [itl.nist.gov](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). The Wilson formula.

**A paper to read now.** Ruben van den Goorbergh, Maarten van Smeden, Dirk Timmerman and Ben Van Calster, *The harm of class imbalance corrections for risk prediction models: illustration and simulation using logistic regression*, Journal of the American Medical Informatics Association, 2022: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395). This is the published article, free to read.

- **Why it matters:** it tests under- and oversampling and SMOTE on one medical data set and in 24 simulated settings. The AUC did not improve, the probabilities became far too high, and moving the threshold did much the same job.
- **Three words to know first:** *event fraction* is the base rate. *Calibration intercept* shows whether probabilities are too high or too low on average; 0 is ideal, and negative means too high. *Net benefit* is the value of the right alarms minus the harm of the false ones.
- **How to read it:** start with the figure that explains the methods. Then compare the calibration curves with our chart on weights. Finish with the limitations: only logistic regression was studied. What would you test before you say the same about a forest?

=== exam | Imbalanced data exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a fraud alert queue for a small team
A small payment company has three people who check payments by hand. Write the functions that turn raw payments into a short daily list, and that say whether the list is better than a simple rule. Use NumPy and, for the model, `LogisticRegression` from scikit-learn. `y` is an array with 1 for fraud and 0 for honest. `X` is a 2-D array of numbers in their raw units. It may have missing values (`np.nan`) and columns that never change.

1. `keep_rows(y, ratio, seed)`: the rows for training. Keep every fraud and `ratio` honest rows for each fraud, or all honest rows if there are fewer. Draw them without repeats with `np.random.default_rng(seed)`. Return a list of row numbers in rising order. If `y` has no fraud or no honest row, raise a `ValueError`.
2. `correct(q, kept)`: the probabilities `q` come from a model that saw all frauds and only a share `kept` of the honest rows. Multiply the odds by `kept` and return probabilities as an array, not rounded. A `q` of 0 stays 0, and a `q` of 1 stays 1.
3. `chances(X, y, X_new, ratio, seed, logs=())`: the corrected probability of fraud for each row of `X_new`, as an array. `logs` holds the numbers of the columns with a few very large values, such as amounts; they are always above 0. In this order: replace the values in these columns by `np.log` of them, in `X` and in `X_new`, without changing the inputs; replace missing values with the median of that column in `X`, also in `X_new`; choose the rows with `keep_rows`; scale with the mean and the standard deviation of the chosen rows (`np.std`, which divides by n), where a standard deviation of 0 is replaced by 1; fit `LogisticRegression()`; use `correct` with the share of honest rows that you kept. No column is missing completely in `X`.
4. `queue(p, amount, k, cost)`: the list of row numbers to check today. The expected gain of a check is p × amount − cost. Keep only rows with a gain above 0, put the largest gain first (for equal gains, the smaller row number first), and return at most `k` rows as whole numbers. If any `p` or `amount` is missing, raise a `ValueError`: a payment must not disappear silently.
5. `report(y, amount, p, rows, cost)`: a dictionary for a list of checked rows. `"promised"` is the gain that the probabilities `p` promise: the sum of p × amount over these rows, minus cost × checks, rounded to 2. Compare it with the real `"net"`. `"checks"` is the number of rows and `"frauds"` the number of frauds among them. `"net"` is the total amount of these frauds minus cost × checks, rounded to 2. `"low"` and `"high"` are the 95% Wilson interval for the precision, with z = 1.96, rounded to 3. For an empty list, `low` is 0.0 and `high` is 1.0.
6. `verdict(model, simple)`: one sentence from two such reports. The simple rule is, for example, to check the `k` largest amounts. Use the first rule that is true, and write euros with no decimals and a comma for thousands:
   `"Stop: the queue loses 1,200 euros."` if the model's net is below 0;
   `"Keep the simple rule: the model adds nothing."` if the model's net is not above that of the simple rule;
   otherwise `"Use the model: 5,300 euros net, 2,100 more than the simple rule."`, where the difference is taken before rounding.
   If the model's list has fewer than 10 frauds, add `" Few frauds: treat this as a first sign."` at the end, whatever the rule. One day proves little: compare the two lists on many days before you decide.

Try the whole chain once without `logs`. The promise for the largest payments is then far too high, because a straight line in the raw amount gives them a much too large probability.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | fraudqueue
