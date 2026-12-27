=== why | 99% correct and completely useless
A bank wants to stop card fraud. A supplier shows a model and says: "It is right for 99% of all payments." A second team shows its own model: "Ours is right for 97.9%." The director wants to buy the first one. Before she signs, an analyst asks one more question: how many of the frauds does each model find?

```python
import numpy as np
fraud = np.zeros(10_000, bool)
fraud[:100] = True                       # 100 of 10,000 payments are fraud
model_a = np.zeros(10_000, bool)         # never raises an alarm
model_b = np.zeros(10_000, bool)
model_b[:80] = True                      # finds 80 frauds
model_b[5000:5190] = True                # and stops 190 honest payments
for name, alarm in [("A", model_a), ("B", model_b)]:
    print(f"model {name}: accuracy {(alarm == fraud).mean():.1%},"
          f" frauds found {(alarm & fraud).sum()} of {fraud.sum()}")
```

Model A never raises an alarm. It is right only because 99% of payments are honest. Model B makes more mistakes in total, but it finds 80 of the 100 frauds. For the bank, model A is worth nothing.

The data in this lesson is invented, but this trap is common. A score is only useful if it measures what matters for the decision, and if it was measured on data that the model has never seen.

First you learn to **split data** so that the score is honest. Then you learn to **choose the measure**, set the alarm level, and write a report that a manager can act on. Lesson 1 introduced the train and test split, and lesson 3 turned scores into probabilities.

!def Model evaluation | The process of estimating how well a trained model will perform on new cases. It uses data that played no part in training and a measure that fits the decision the model supports.

?check | Why does model A reach 99% accuracy? | It has learned the habits of thieves | Only 1% of payments are fraud, so "no alarm" is nearly always right | It was tested on too few payments | It is a better model than B | 1 | A model that never raises an alarm is right for every honest payment, and 99% of the payments are honest.

=== split | Three sets of data, three jobs
A student who has seen the exam questions gets a good mark and learns nothing about her real level. Models are the same. So we divide the rows **before we fit anything**:

| Set | Job | Used |
|---|---|---|
| training | the model learns its weights from it | many times |
| validation | you choose between models, settings and thresholds | many times |
| test | you measure the final choice | once, at the end |

A common division is 60% / 20% / 20%. With millions of rows, much smaller validation and test sets can be enough.

Why is the validation set not enough? Because **choosing** uses it up. Here 300 "models" only toss a coin. We choose the one with the best validation score.

```python
import numpy as np
rng = np.random.default_rng(3)
y_val, y_test = rng.integers(0, 2, 100), rng.integers(0, 2, 5000)
guess_val = rng.integers(0, 2, (300, 100))        # 300 "models" that only toss a coin
guess_test = rng.integers(0, 2, (300, 5000))
score = (guess_val == y_val).mean(axis=1)
best = score.argmax()
print("typical model on validation data:", score.mean().round(2))
print("best model on validation data:   ", score[best].round(2))
print("the same model on test data:     ", (guess_test[best] == y_test).mean().round(2))
```

The winner looks good with 65%, but it was only lucky. On new data it is right half of the time. The more models you compare, the luckier the winner is. The test set was not used for the choice, so its score is fair. If you look at the test score, change the model and look again, the test set becomes a second validation set.

!def Validation set | A part of the data that is not used for training and is used to choose between models, settings and thresholds. The score of the chosen model on this set is usually too optimistic, because the model was chosen for that score.

!def Test set | A part of the data that is used neither for training nor for any choice. It is used once, at the end, to estimate the performance of the final model on new cases.

?check | You try 40 settings, keep the one with the best validation score, and report that score. What is the problem? | The report is a little too hopeful | The model has not learned from enough rows | Nothing, because the model never learned from the validation rows | 40 settings are not allowed | 0 | The winner is partly the best and partly the luckiest. Measure it once more on test data.

---
A random split can be unlucky when one class is **rare**. In a hospital, 30 of 1,000 patients come back within a month. A test set of 200 rows should have 6 of them.

```python
import numpy as np
from sklearn.model_selection import train_test_split
y = np.array([1] * 30 + [0] * 970)               # 3% of patients come back to hospital
rows = np.arange(1000)
plain, strat = [], []
for seed in range(12):
    _, a = train_test_split(rows, test_size=0.2, random_state=seed)
    _, b = train_test_split(rows, test_size=0.2, random_state=seed, stratify=y)
    plain.append(int(y[a].sum())); strat.append(int(y[b].sum()))
print("cases in 12 plain test sets:     ", plain)
print("cases in 12 stratified test sets:", strat)
rest, test = train_test_split(rows, test_size=0.2, random_state=0, stratify=y)
train, val = train_test_split(rest, test_size=0.25, random_state=0, stratify=y[rest])
print("rows: ", len(train), len(val), len(test))
print("cases:", y[train].sum(), y[val].sum(), y[test].sum())
```

A plain random split gave between 2 and 8 cases. With 2 cases, the share of cases that the model finds can only be 0%, 50% or 100%. A **stratified** split keeps the share of each class the same in every set. Use it for classification by default.

The last lines show how to make three sets with two calls: first take 20% for the test, then take 25% of the rest for validation, because 25% of 80% is 20%.

!def Stratified split | A random split that is made inside each class separately, so that every set has the same share of each class as the full data.

?check | You have 5,000 rows, and 50 are positive. A stratified test set takes 20%. How many positives does it have? | 50 | 1,000 | 10 | Any number from 0 to 50 | 2 | Stratifying keeps the share: 20% of 50 positives is 10.

---
A random split can also be **unfair**, even with plenty of data. Look at 100 patients with 6 visits each. In this data, illness is pure chance: there is nothing to learn. The model simply copies the answer of the most similar visit that it knows.

```python
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
rng = np.random.default_rng(1)
patient = np.arange(100).repeat(6)                         # 100 patients, 6 visits each
ill = rng.integers(0, 2, 100)[patient]                     # pure chance, one value per patient
X = rng.normal(0, 1, (100, 4))[patient] + rng.normal(0, 0.2, (600, 4))

copy = KNeighborsClassifier(1)                             # copies the most similar known visit
a, b = train_test_split(np.arange(600), test_size=0.25, random_state=0)
print(f"visits mixed:      {copy.fit(X[a], ill[a]).score(X[b], ill[b]):.2f}")
split = GroupShuffleSplit(1, test_size=0.25, random_state=0)
a, b = next(split.split(X, ill, groups=patient))
print(f"patients separate: {copy.fit(X[a], ill[a]).score(X[b], ill[b]):.2f}")
print("patients on both sides:", len(set(patient[a]) & set(patient[b])))
```

With mixed visits, the model scores 0.86. It has not learned anything about the illness. It **recognises the patient**, because other visits of the same person are in the training data. With new patients it falls to 0.51, which is a coin toss.

!warn The same person on both sides | A random split of rows runs without an error, but if one person, machine or shop has several rows, the score can be far too high. Check that no group appears in two sets.

The rule: **if the model will meet new patients, test it on new patients.** The same is true for customers, machines, shops, farms and football teams. Keep all the rows of one group on one side.

!def Data leakage | The use, during training or model choice, of information that will not be available when the model makes real predictions. It makes the measured performance better than the performance in use.

!def Grouped split | A split where all rows of one group, such as one patient, go to the same set. It measures how the model does on groups it has never met.

?check | A model reads X-rays. The hospital has 5 images of each patient. Which split is right for a model that will see new patients? | Split the images at random | Keep all images of a patient in one set | Put one image of each patient in the test set and the others in training | Test on the training images | 1 | New patients are the real task. Images of the same person on both sides let the model recognise the person.

---
When the model will be used on the **future**, the test data must come after the training data. Suppose you predict the electricity demand of a town. With a random split, the model sees Monday and Wednesday and is asked about Tuesday. In real life it knows only the past.

```figure The split must copy the way the model will be used
from matplotlib.patches import Rectangle
C = {"a": "#B9BDC7", "v": "#2F5BD3", "t": "#16171B"}
rows = [("Random, stratified: rows have no link to each other", "aavataaataav", [""] * 12),
        ("Grouped: all visits of patient A, B, C ... stay together", "aaaaaavvvttt", list("AABBCCDDDEEE")),
        ("By time: learn from the past, test on the future", "aaaaaaavvttt", [str(i) for i in range(1, 13)])]
fig, ax = plt.subplots(figsize=(6.4, 3.3))
for k, (title, s, lab) in enumerate(rows):
    y = 2 - k; ax.text(0, y + .60, title, fontsize=10, color="#16171B")
    for i, (c, l) in enumerate(zip(s, lab)):
        ax.add_patch(Rectangle((i, y), .92, .48, fc=C[c])); ax.text(i + .46, y + .24, l, ha="center", va="center", fontsize=9.5, color="#16171B" if c == "a" else "white")
for x, c, n in [(0, "a", "training"), (4, "v", "validation"), (8, "t", "test")]:
    ax.add_patch(Rectangle((x, -.55), .4, .28, fc=C[c])); ax.text(x + .55, -.41, n, va="center", fontsize=10)
ax.set_xlim(0, 12); ax.set_ylim(-.65, 2.95); ax.axis("off")
```

For example, learn from January to September, choose on October, and test on November and December. In pandas, sort by date and cut: `df.sort_values("date")`, then use `.iloc`. Data Science lesson 13 and lesson 21 of this course go deeper.

| Your data | Split |
|---|---|
| independent rows | random, stratified for classes |
| several rows for each person, shop or machine | grouped |
| the model will predict the future | by time |
| both groups and time | later dates **and** new groups |

!real Energy supply | A power company can train a demand model on past years and test it on the most recent winter. If wrong forecasts in cold weeks are the most expensive ones, the test must contain cold weeks.

Two more rules are the same for all of them. Calculate every average, scale and fill value from the **training** rows only: lesson 5 builds pipelines that do this for you. And remove copies of the same row before you split. If you have too little data for three sets, use **cross-validation**: cut the rows into 5 parts, train on 4 parts and score the fifth, repeat until each part was scored once, and take the mean. Lesson 6 teaches it in full. After choosing, you may train the chosen model once more on the training and validation rows together, and then use the test set once.

?check | A shop wants to forecast next month's orders. You have three years of daily data. What should the test set be? | Every tenth day | A random 20% of all days, stratified by weekday | The most recent weeks | The days with the highest sales | 2 | The model will predict days that come after everything it knows. The test must do the same.

!key Split first, then fit | Learn on training data, choose on validation data, and measure once on test data. The split must copy the real use: new people means a grouped split, and the future means a split by time.

---
drill | split

=== matrix | Four outcomes, and the measures built from them
A yes/no model can be right in two ways and wrong in two ways. The class we search for, such as fraud or illness, is called **positive**, even when it is bad news.

| | model: alarm | model: no alarm |
|---|---|---|
| **really positive** | true positive (TP): found | false negative (FN): missed |
| **really negative** | false positive (FP): false alarm | true negative (TN): correctly quiet |

This table is the **confusion matrix**. Most measures for yes/no models are made from these four counts.

```anim Counting the four outcomes for ten patients
real = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0]).reshape(2, 5); pred = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0]).reshape(2, 5)
F("Ten patients in two rows. 1 means ill. Four are really ill, and the model raises five alarms.", T("real, pred"), P("real", real), P("model", pred))
F("Alarm and really ill: 3 true positives.", T("(pred == 1) & (real == 1)"), P("real", real, mark=(real == 1) & (pred == 1)), P("model", pred, mark=(real == 1) & (pred == 1)), O("→"), P("TP", 3, mark=True))
F("Alarm, but healthy: 2 false positives.", T("(pred == 1) & (real == 0)"), P("real", real, hl=(real == 0) & (pred == 1)), P("model", pred, hl=(real == 0) & (pred == 1)), O("→"), P("FP", 2, hl=True))
F("No alarm, but ill: 1 false negative. This patient is missed.", T("(pred == 0) & (real == 1)"), P("real", real, hl=(real == 1) & (pred == 0)), P("model", pred, hl=(real == 1) & (pred == 0)), O("→"), P("FN", 1, hl=True))
F("Precision looks at the alarms: 3 of 5 are right. Recall looks at the ill people: 3 of 4 are found.", T("TP / (TP + FP),  TP / (TP + FN)"), P("precision", 0.6, mark=True), P("recall", 0.75, mark=True))
```

!def Confusion matrix | A table that counts the cases by real class and predicted class. For a yes/no model it holds true positives, false positives, false negatives and true negatives.

?check | A spam filter sends an important message from your doctor to the spam folder. Spam is the positive class. What is this? | A true positive | A false negative | A false positive | A true negative | 2 | The filter raised an alarm (spam) on a message that was not spam. That is a false alarm.

---
Four measures answer four different questions:

- **Accuracy** = (TP + TN) / all: how often is the model right?
- **Precision** = TP / (TP + FP): when it raises an alarm, how often is the alarm right?
- **Recall** = TP / (TP + FN): of all real positives, how many does it find? In health care it is called *sensitivity*.
- **Specificity** = TN / (TN + FP): of all negatives, how many does it leave in peace?

```python
import numpy as np
from sklearn.metrics import confusion_matrix
real = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])        # 1 = the patient has the illness
pred = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0])        # 1 = the model raises an alarm
tp = ((pred == 1) & (real == 1)).sum()
fp = ((pred == 1) & (real == 0)).sum()
fn = ((pred == 0) & (real == 1)).sum()
tn = ((pred == 0) & (real == 0)).sum()
print("TP", tp, " FP", fp, " FN", fn, " TN", tn)
print("accuracy   ", (tp + tn) / len(real))
print("precision  ", tp / (tp + fp))
print("recall     ", tp / (tp + fn))
print("specificity", round(tn / (tn + fp), 3))
print(confusion_matrix(real, pred))
```

!warn Reading the matrix the wrong way round | In scikit-learn, rows are the real classes, columns are the predicted ones, and class 0 comes first. The first row is TN, FP and the second is FN, TP. Some other sources swap rows and columns.

Accuracy counts all mistakes as equal and is ruled by the larger class. When one class is rare, compare it with the **baseline** of always saying "no". A 97% accuracy is poor if 98% of the cases are negative.

!def Precision | The share of alarms that are right: TP / (TP + FP).

!def Recall | The share of real positives that the model finds: TP / (TP + FN). It is also called sensitivity or the true positive rate.

?check | A model finds 45 of 50 broken machines and also raises 45 false alarms. Which statement is right? | Recall is 90% and precision is 50% | Recall is 50% and precision is 90% | Both are 90% | Both are 50% | 0 | Recall = 45 / 50. There were 90 alarms, and 45 were right, so precision = 45 / 90.

---
Recall and specificity describe the model, as long as the ill and the healthy people are similar in each place. **Precision also depends on how common the positive class is.** Take one test for an illness, with recall 90% and specificity 95%, and use it in three places:

```python
recall, specificity = 0.90, 0.95
for name, share in [("ward, 30% ill", 0.30), ("clinic, 5% ill", 0.05), ("everyone, 0.5% ill", 0.005)]:
    people = 100_000
    tp = people * share * recall
    fp = people * (1 - share) * (1 - specificity)
    print(f"{name:19} alarms {tp + fp:6,.0f}   precision {tp / (tp + fp):.1%}")
```

The model did not change, but in the last place 11 of 12 alarms are false. There are so many healthy people that even 5% of them is a crowd.

!real Hospital screening | A hospital can use a quick test with high recall for everyone, and a slower, more exact test only for people with an alarm. The second step removes many of the false alarms that a rare illness brings.

If your test data has 50% positives because somebody balanced it, the precision you measure there will **not** hold at work. Keep the real shares in the test set. Data Science lesson 16 covers medical screening. These numbers show a method and are not medical advice.

!def Specificity | The share of negatives that the model correctly leaves alone: TN / (TN + FP). One minus specificity is the false positive rate.

?check | A model has precision 88% on a test set with 30% positives. In real use only 0.5% are positive. What will happen? | Precision will be much lower | Precision will stay at 88% | Recall will fall to 0.5% | Precision will rise | 0 | With few positives, the false alarms from the huge negative group outnumber the true ones.

---
Precision and recall pull against each other. To compare models with one number, people use **F1**, the *harmonic mean* of the two:

!formula F1 score | F1 = 2 × P × R / (P + R), where P is precision and R is recall. With counts: F1 = 2TP / (2TP + FP + FN). The general form is F-beta = (1 + β²) × P × R / (β² × P + R), where β above 1 gives more weight to recall.

A harmonic mean stays close to the **smaller** of the two values, so a model cannot hide a bad recall behind a perfect precision.

```python
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, fbeta_score
real = np.array([1] * 20 + [0] * 80)
models = {"careful": np.array([1] * 8 + [0] * 92),
          "balanced": np.array([1] * 14 + [0] * 6 + [1] * 7 + [0] * 73),
          "alarm for all": np.ones(100, int)}
for name, pred in models.items():
    p, r = precision_score(real, pred), recall_score(real, pred)
    by_hand = 2 * p * r / (p + r)
    print(f"{name:14} precision {p:.2f}  recall {r:.2f}  mean {(p + r) / 2:.2f}"
          f"  F1 {by_hand:.2f} = {f1_score(real, pred):.2f}  F2 {fbeta_score(real, pred, beta=2):.2f}")
```

"Alarm for all" has a plain mean of 0.60, which looks fair. F1 gives it 0.33. The first model has the best plain mean, but it misses 12 of 20 cases, and F1 puts the balanced one first.

F2 gives more weight to recall, and F0.5 gives more weight to precision. Notice that F2 ranks "alarm for all" above "careful".

F1 has two limits. It ignores true negatives, and it treats precision and recall as equally important, which is a choice about costs that nobody checked. If you know what each mistake costs, use the costs. That is the next topic.

If a model raises no alarm at all, precision is 0 / 0. scikit-learn gives 0 and a warning. Say in your report which rule you use.

!def F1 score | The harmonic mean of precision and recall. It is high only when both are high.

?check | Precision is 1.0 and recall is 0.1. What is F1, roughly? | 0.55, halfway between the two values | 1.0 | 0.10 | 0.18 | 3 | 2 × 1.0 × 0.1 / 1.1 = 0.18. The harmonic mean stays near the smaller value.

!key Always give the pair | Recall says how many cases are found. Precision says how many alarms are right. Recall alone is perfect for a useless model that always raises an alarm. Precision changes when positives become rarer.

---
drill | matrix

=== threshold | Where should the alarm start?
Most classifiers do not say yes or no. They give a **score**, and an alarm starts when the score reaches a **threshold**. In this lesson, a score is any number that puts the cases in order: a probability, or the score z of lesson 3. A value equal to the threshold counts as yes, as in lesson 3. In scikit-learn, `predict` uses 0.5 for probabilities. This is only a default, and nobody chose it for your problem.

```python
import numpy as np
score = np.array([0.95, 0.90, 0.80, 0.65, 0.60, 0.45, 0.40, 0.30, 0.20, 0.10])
fraud = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0])
print("threshold  alarms  precision  recall")
for t in [0.85, 0.5, 0.42, 0.15]:
    alarm = score >= t
    tp = (alarm & (fraud == 1)).sum()
    print(f"{t:9}  {alarm.sum():6}  {tp / alarm.sum():9.2f}  {tp / fraud.sum():6.2f}")
```

A **lower** threshold gives more alarms. Recall can only rise or stay the same. Precision usually falls, but not always: from 0.5 to 0.42 it rises, because the extra alarm was a real fraud.

```anim Lowering the threshold step by step
s = np.array([.95, .90, .80, .65, .60, .45, .40, .30, .20, .10]).reshape(2, 5); y = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0]).reshape(2, 5)
F("Ten payments, sorted by score. The frauds are marked green: four of them.", T("score, fraud"), P("score", s), P("fraud", y, mark=y == 1))
F("Threshold 0.85: two alarms, both right. Two frauds are missed.", T("score >= 0.85"), P("score", s, hl=s >= .85), P("fraud", y, mark=(y == 1) & (s >= .85)), P("precision", 1.0), P("recall", 0.5))
F("Threshold 0.5: five alarms, three right. One fraud is still missed.", T("score >= 0.5"), P("score", s, hl=s >= .5), P("fraud", y, mark=(y == 1) & (s >= .5)), P("precision", 0.6), P("recall", 0.75))
F("Threshold 0.42: six alarms, four right. All frauds are found.", T("score >= 0.42"), P("score", s, hl=s >= .42), P("fraud", y, mark=(y == 1) & (s >= .42)), P("precision", 0.67), P("recall", 1.0, mark=True))
F("Lower than that brings only false alarms. The model is the same in every step. Only the threshold moved.", T("score >= 0.15"), P("score", s, hl=s >= .15), P("fraud", y, mark=(y == 1) & (s >= .15)), P("precision", 0.44, hl=True), P("recall", 1.0))
```

!def Threshold | The score from which the model's answer counts as "yes". Moving it exchanges missed cases for false alarms without training the model again.

?check | You lower the threshold of a model. What is certain? | Precision rises | The model learns new weights for the lower threshold | Recall does not fall | Accuracy rises | 2 | More cases get an alarm, so no case that was found before can be lost. The other measures can move either way.

---
The picture shows why you cannot avoid mistakes by moving the line. The scores of the two groups overlap.

```figure Moving the threshold exchanges one mistake for the other
rng = np.random.default_rng(4); neg = rng.normal(0, 1, 4000); pos = rng.normal(2, 1, 1500); b = np.linspace(-3.5, 5.5, 46)
fig, ax = plt.subplots(2, 1, figsize=(6, 4.4), sharex=True)
for a, t, name in zip(ax, [2, .5], ["High threshold", "Low threshold"]):
    a.hist(neg, b, color="#B9BDC7"); a.hist(pos, b, color="#2F5BD3", alpha=.75); a.axvline(t, color="#16171B", lw=2)
    a.set_title(f"{name}: {(pos < t).mean():.0%} of positives missed, {(neg >= t).mean():.0%} of negatives stopped", fontsize=10.5, loc="left"); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_ylim(0, 390)
    a.text(t + .1, 350, "alarm →", fontsize=10); a.text(t - .1, 350, "← no alarm", fontsize=10, ha="right")
ax[0].text(-3.4, 200, "negative", fontsize=10, color="#6B7180"); ax[0].text(3.7, 100, "positive", fontsize=10, color="#2F5BD3"); ax[1].set_xlabel("score")
fig.tight_layout()
```

So the question is not "which threshold is correct?" but "**which mistake hurts more?**" For a bank, a missed fraud costs 200 euros on average, and a false alarm costs 10 euros for a phone call and an annoyed customer. Now every threshold has a price:

total cost = 200 × FN + 10 × FP

We choose the threshold with the lowest cost on **validation** data and then measure it on **test** data.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(7)
X = rng.normal(0, 1, (12_000, 3))              # amount, distance from home, speed (scaled)
chance = 1 / (1 + np.exp(5 - X @ [1.6, 1.1, 0.9]))
fraud = rng.random(12_000) < chance
train, val, test = np.split(np.arange(12_000), [6000, 9000])

model = LogisticRegression().fit(X[train], fraud[train])
p_val, p_test = (model.predict_proba(X[part])[:, 1] for part in (val, test))
def cost(real, p, t, miss=200, alarm=10):
    flagged = p >= t
    return miss * (real & ~flagged).sum() + alarm * (~real & flagged).sum()

grid = np.arange(0.01, 1, 0.01)
best = grid[np.argmin([cost(fraud[val], p_val, t) for t in grid])]
print("frauds:", fraud[train].sum(), fraud[val].sum(), fraud[test].sum())
print("best threshold on validation data:", best.round(2))
for name, t in [("never an alarm", 1.01), ("threshold 0.5", 0.5), ("chosen threshold", best)]:
    print(f"test cost, {name:17} {cost(fraud[test], p_test, t):7,} euros")
```

The best threshold is 0.06, far below 0.5. On test data it costs less than half as much as the default. Only one number changed.

On training data the scores are too good, because the model has already fitted those rows. And if you chose on test data, the reported cost would be the cost of a lucky choice.

?check | On which data should you choose the threshold? | Validation data | Training data | Test data, because it shows how the model does on new cases | All three together | 0 | Choosing a threshold is a choice like any other. The test set must stay untouched to measure the result.

---
```figure The cheapest threshold is far below 0.5
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(7); X = rng.normal(0, 1, (12_000, 3)); fraud = rng.random(12_000) < 1 / (1 + np.exp(5 - X @ [1.6, 1.1, 0.9]))
p = LogisticRegression().fit(X[:6000], fraud[:6000]).predict_proba(X)[:, 1]; g = np.arange(.01, .81, .01)
def cost(r, t): return (200 * (fraud[r] & (p[r] < t)).sum() + 10 * (~fraud[r] & (p[r] >= t)).sum()) / 1000
v, te = slice(6000, 9000), slice(9000, 12000); cv, ct = [cost(v, t) for t in g], [cost(te, t) for t in g]; k = int(np.argmin(cv))
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(g, cv, color="#2F5BD3", lw=2); ax.plot(g, ct, color="#16171B", lw=2)
ax.text(.81, cv[-1], "validation", color="#2F5BD3", fontsize=9.5, va="center"); ax.text(.81, ct[-1], "test", color="#16171B", fontsize=9.5, va="center")
ax.scatter(g[k], cv[k], s=60, color="#1F8A4F", zorder=4); ax.annotate(f"chosen: {g[k]:.2f}", (g[k], cv[k]), (.16, 4.5), fontsize=10, color="#1F8A4F", arrowprops=dict(arrowstyle="-", color="#1F8A4F"))
ax.axvline(.5, color="#8A92A6", ls=":"); ax.text(.51, 4.5, "default 0.5", fontsize=9.5, color="#6B7180"); ax.set_xlim(0, .95); ax.set_ylim(0, 24); ax.set_xlabel("threshold"); ax.set_ylabel("cost (thousand euros)")
```

There is also a short formula. Think about one payment with fraud probability p. An alarm costs (1 − p) × 10 on average, and no alarm costs p × 200. An alarm is cheaper when (1 − p) × 10 is smaller than p × 200. Solve this for p:

!formula Break-even threshold | t = a / (a + m), where a is the cost of a false alarm and m is the cost of a missed case. Raise an alarm when the probability p is above t. Here t = 10 / (10 + 200) = 0.048.

Lesson 3 used another formula. Ask first **what you pay for**:

| You pay a for | Example | Threshold |
|---|---|---|
| every action, right or wrong | a reminder call to a patient | a / m |
| false alarms only | a good payment that was blocked | a / (a + m) |

For a small a the two are close: 0.050 and 0.048 with the costs above.

This is close to the 0.06 that we found by trying. The formula works only if the probabilities can be trusted. Lesson 15 shows how to check and repair them. The search on validation data works with any kind of score.

!real Factory inspection | A factory can send the 50 parts with the highest scores to a person each day. The threshold then follows from the working hours of the inspector, and it moves when the staff changes.

Sometimes costs are unknown, but there is a **limit**:

- **"The team can check 50 cases a day."** Sort by score and take the top 50. The measure is *precision at 50*.
- **"We must find at least 90% of the cases."** On validation data, take the highest threshold with recall of at least 0.90, then report the precision.
- **"At most 1 honest customer in 100 may be stopped."** Take the lowest threshold with specificity of at least 0.99.

Write the reason next to the threshold, and look at it again when costs or the share of positives change.

?check | A missed leak costs a water company 900 euros. A false alarm costs 100 euros. From which probability is an alarm cheaper? | 0.50, because the alarm is then probably right | 0.90 | 0.11 | 0.10 | 3 | 100 / (100 + 900) = 0.10. A missed leak is expensive, so the alarm starts early.

!key The threshold is a decision, not a default | Choose it on validation data from the cost of each mistake or from a limit of the team. Confirm it on test data, and write the reason down.

---
drill | threshold

=== curves | Judging the model at every threshold
A threshold belongs to one decision. Sometimes you want to know how good the **scores** are before anyone chooses a threshold. The **ROC curve** shows all thresholds in one picture. For each one it plots

- up: the **true positive rate** (recall), TP / all positives
- across: the **false positive rate**, FP / all negatives

You can draw it by hand. Sort the cases by score, highest first. Start at (0, 0). For each positive go one step **up**, and for each negative go one step **right**.

```anim Walking along the ROC curve
y = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0]).reshape(2, 5)
def seen(k): return (np.arange(10) < k).reshape(2, 5)
def step(k, text, code): f = y.ravel()[:k]; F(text, T(code), P("sorted by score, 1 = fraud", y, hl=seen(k)), P("up (TP rate)", round(f.sum() / 4, 2)), P("right (FP rate)", round((k - f.sum()) / 6, 2)))
step(0, "Four frauds and six honest payments, highest score first. With no alarm we are at (0, 0).", "4 up-steps, 6 right-steps")
step(2, "The first two are frauds: two steps up, 1/4 each. Half of the frauds, no false alarm yet.", "up, up")
step(3, "The third is honest: one step right, 1/6.", "right")
step(6, "Up, right, up. Now all four frauds are found, for two false alarms out of six.", "up, right, up")
F("The last four are honest: we walk right to (1, 1). The area under the path is 21 of 24 small boxes.", T("21 / 24"), P("area", 0.875, mark=True))
```

A perfect model goes straight up and then right. A model that guesses follows the diagonal.

!def ROC curve | A line that shows the true positive rate against the false positive rate for every possible threshold. The closer it comes to the top left corner, the better the scores separate the classes.

?check | A point on the ROC curve is at 0.8 up and 0.1 across. What does it say? | 80% of the alarms are right | 80% of positives are found and 10% of negatives are stopped | The model is right for 80% of all cases and wrong for 10%; the others are unclear | The threshold is 0.8 | 1 | Up is the share of positives found. Across is the share of negatives that get a false alarm.

---
The area under this curve is called **AUC**. It has a very simple meaning: take one positive and one negative by chance. AUC is the probability that the positive has the **higher score**.

```python
import numpy as np
from sklearn.metrics import roc_auc_score
score = np.array([0.95, 0.90, 0.80, 0.65, 0.60, 0.45, 0.40, 0.30, 0.20, 0.10])
fraud = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0])
pos, neg = score[fraud == 1], score[fraud == 0]
gap = pos[:, None] - neg[None, :]                   # every fraud against every honest payment
wins, ties = (gap > 0).sum(), (gap == 0).sum()
print("pairs:", gap.size, " wins:", wins, " ties:", ties)
print("by hand:     ", round((wins + ties / 2) / gap.size, 4))
print("scikit-learn:", round(roc_auc_score(fraud, score), 4))
```

!formula ROC AUC | AUC = (W + T / 2) / (P × N), where W is the number of pairs in which the positive has the higher score, T is the number of ties, P is the number of positives and N is the number of negatives.

In 21 of the 24 pairs the fraud has the higher score. AUC is 0.5 for guessing and 1.0 for a perfect order. A value below 0.5 means that the order is worse than chance, and often that the labels were exchanged by mistake.

What is a good AUC? There is no fixed limit. It depends on the problem, so compare it with a simple baseline, such as the AUC of one obvious column. If it is close to 1.0, look for leakage before you celebrate.

!def AUC | The area under the ROC curve. It is the chance that a random positive case gets a higher score than a random negative case, with ties counted as half.

?check | A model that predicts which customers will leave has an AUC of 0.80. What does this mean? | 80% of the predictions are correct | 80% of the customers who leave are found at the usual threshold of 0.5 | A random leaver scores above a random stayer 80% of the time | 80% of customers will leave | 2 | AUC is about the order of pairs. It says nothing about one particular threshold.

---
When positives are rare, ROC can look better than the work feels. The false positive rate divides by all negatives. If there are 19,800 of them, 5% is a small step on the chart, but it is 990 false alarms.

The **precision-recall curve** shows precision against recall for every threshold. Its summary is **average precision** (AP). By hand, when no scores are equal: walk down the sorted list, note the precision at each positive, and take the mean. Here is the same quality of scores, once with 50% and once with 1% positives:

```python
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
rng = np.random.default_rng(5)
for name, n_pos, n_neg in [("50% positive", 5000, 5000), (" 1% positive", 200, 19_800)]:
    y = np.array([1] * n_pos + [0] * n_neg)
    s = np.concatenate([rng.normal(1.5, 1, n_pos), rng.normal(0, 1, n_neg)])
    print(f"{name}: ROC AUC {roc_auc_score(y, s):.2f}, average precision"
          f" {average_precision_score(y, s):.2f} (random order: {y.mean():.2f})")
```

```figure The same model and the same rare events, seen in two ways
from sklearn.metrics import roc_curve, precision_recall_curve
rng = np.random.default_rng(5); rng.normal(size=10_000); y = np.array([1] * 200 + [0] * 19_800); s = np.concatenate([rng.normal(1.5, 1, 200), rng.normal(0, 1, 19_800)])
f, t, _ = roc_curve(y, s); p, r, _ = precision_recall_curve(y, s); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
ax[0].plot(f, t, color="#2F5BD3", lw=2); ax[0].plot([0, 1], [0, 1], color="#8A92A6", ls=":"); ax[0].text(.52, .4, "guessing", fontsize=9.5, color="#6B7180"); ax[0].set_title("ROC: looks strong", fontsize=11); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("recall")
i = r > .02; ax[1].plot(r[i], p[i], color="#B42318", lw=2); ax[1].axhline(.01, color="#8A92A6", ls=":"); ax[1].text(.98, .28, "dotted line: guessing", fontsize=9.5, color="#6B7180", ha="right")
ax[1].set_title("Precision-recall: hard work", fontsize=11); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
for a in ax: a.set_xlim(0, 1); a.set_ylim(0, 1.02)
fig.tight_layout()
```

ROC AUC is 0.86 both times: it does not change with the share of positives. Average precision falls from 0.86 to 0.13, because most alarms are now false. Compare AP with its own baseline, the share of positives: 0.13 is about 13 times better than random order. This ratio also grows when positives get rarer, so do not use it to compare models on data with different shares. Use ROC AUC for that, or test both models on the same rows.

Researchers still discuss which curve is better for rare events. The precision-recall curve shows how much work stands behind each alarm. ROC AUC shows how well the cases are put in order, whatever their share.

!def Average precision | A summary of the precision-recall curve: the mean of the precision values at each positive case, going down the list from the highest score. Random order gives about the share of positives.

?check | Two teams report average precision: 0.30 with 1% positives, and 0.55 with 50% positives. Which result is hardly better than its own baseline? | The first, because 0.30 is the smaller number and is far from the best value of 1 | Both | The second | Neither | 2 | Compare with the baselines: 0.30 against 0.01, and 0.55 against 0.50. The second is hardly better than chance.

---
Both curves judge only the **order** of the scores, not their size. Divide every score by 10, and the AUC does not move:

```python
import numpy as np
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(2)
y = rng.integers(0, 2, 1000)
p = 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(0, 1.2, 1000))))
for name, s in [("model", p), ("model / 10", p / 10)]:
    print(f"{name:10}  AUC {roc_auc_score(y, s):.3f}   alarms at 0.5: {(s >= 0.5).sum()}")
```

!warn AUC is not accuracy | An AUC of 0.89 does not mean that 89% of the answers are right. It does not say that 0.5 is a good threshold, or that a score of 0.8 means a chance of 80%.

The scores divided by 10 are useless as probabilities, and at 0.5 they raise no alarm. Log loss (lesson 3) and calibration (lesson 15) judge the size.

AUC also averages over thresholds that nobody will use. If your team can check only the top 1% of cases, look at that part of the list.

| Question | Measure |
|---|---|
| do the scores put positives above negatives? | ROC AUC |
| positives are rare, and people check the alarms | precision-recall curve, average precision |
| we can check exactly k cases | precision at k, recall at k |
| the threshold is fixed | confusion matrix, cost |
| the probability itself is used | log loss, calibration |

?check | You must choose 100 of 50,000 machines to inspect each week. Which measure fits best? | Accuracy at a threshold of 0.5 | ROC AUC, because it uses all possible thresholds | Specificity | Precision among the top 100 | 3 | Only the first 100 places in the list lead to any action, so judge the model there.

!key Order, not size | ROC AUC and average precision judge only the order of the scores. For rare events show the precision-recall curve too, and compare average precision with the share of positives.

---
drill | curves

=== report | A report that people can trust
The same rules hold for models that predict **numbers**. Lesson 2 introduced MAE, RMSE and R². For a report, choose the one that fits the cost of an error:

- **MAE**, the mean absolute error: every unit of error costs the same.
- **RMSE**, the root of the mean squared error: large errors cost much more.
- **Bias**, the mean of predicted minus real: do we guess too low or too high on average? This is not the bias b of lesson 2, and the sign is opposite to the residual there: here a minus means that we predict too low.
- **MAPE**, the mean absolute error in percent: easy to say, but dangerous near zero.

```python
import numpy as np
real = np.array([120, 80, 200, 150, 5, 95])          # electricity of six shops, kWh a day
pred = np.array([110, 90, 190, 160, 15, 45])
def report(name, guess):
    e = guess - real
    print(f"{name:9} MAE {np.abs(e).mean():5.1f}  RMSE {np.sqrt((e ** 2).mean()):5.1f}"
          f"  bias {e.mean():+5.1f}  MAPE {(np.abs(e) / real).mean():6.1%}")
report("model", pred)
report("baseline", np.full(6, 110))                  # always the average of the training data
```

Five of the six errors are 10 kWh and one is 50. RMSE is larger than MAE because of that one. The bias of −6.7 says that the model guesses too low on average. MAPE is 47.5%, mainly because of the tiny shop that uses 5 kWh: an error of 10 there counts as 200%. Every number needs the baseline beside it. Here the model's MAE is about a third of the baseline's.

!def Baseline | The performance of a very simple method on the same test data, such as always predicting the training average or the most common class. A model is useful only if it is clearly better.

?check | A model predicts sales of spare parts. Many parts sell 0 or 1 piece a month. Which measure should you avoid? | MAE | MAPE | Bias | RMSE, because small numbers are not allowed in it | 1 | Dividing by a real value near zero makes the percentage huge, and dividing by zero is impossible.

---
With **several classes**, each class gets its own precision and recall: this class against all the others. A farm app sorts leaf photos into healthy, rust and blight (two leaf diseases).

```python
import numpy as np
from sklearn.metrics import classification_report
names = ["healthy", "rust", "blight"]
table = np.array([[152, 6, 2], [9, 20, 1], [5, 1, 4]])     # rows = real, columns = predicted
real = [i for i in range(3) for j in range(3) for _ in range(table[i, j])]
pred = [j for i in range(3) for j in range(3) for _ in range(table[i, j])]
recall = table.diagonal() / table.sum(axis=1)
print("recall by hand:", recall.round(2), " macro:", recall.mean().round(2))
print(classification_report(real, pred, target_names=names))
```

Then you must average. There are three ways:

- **Macro**: the plain mean over the classes. Each class counts the same, also the rare one.
- **Weighted**: each class counts by its number of real cases (the *support*).
- **Accuracy**, also called *micro* average here: each case counts the same.

Accuracy is 0.88, which sounds good. But "always healthy" would already give 160 / 200 = 0.80. Macro recall is 0.67, because the model finds only 4 of the 10 blight leaves. If blight can destroy a field, report the macro average and the row for blight, not only the accuracy.

!def Macro average | The plain mean of a measure over the classes. A rare class counts as much as a common one, so weak results on rare classes stay visible.

?check | A model does very well on two common classes and very badly on one rare class. Which number shows the problem most clearly? | Accuracy | The weighted average | The number of test rows | The macro average | 3 | Macro gives the rare class a full vote. In accuracy and in the weighted average it hardly counts.

---
A test score is an **estimate**. Another 2,000 test payments would give another recall. The **bootstrap** shows how much it would move: draw rows from the test set *with repeats*, calculate the score again, and do this many times. The middle 95% of the results is an interval.

```python
import numpy as np
rng = np.random.default_rng(0)
fraud = np.array([1] * 60 + [0] * 1940)
alarm = np.array([1] * 45 + [0] * 15 + [1] * 30 + [0] * 1910)
def recall(y, a): return (y * a).sum() / y.sum()
def precision(y, a): return (y * a).sum() / a.sum()
draws = []
for _ in range(2000):
    i = rng.integers(0, 2000, 2000)                  # draw 2,000 rows, with repeats
    draws.append([recall(fraud[i], alarm[i]), precision(fraud[i], alarm[i])])
low, high = np.percentile(draws, [2.5, 97.5], axis=0)
print(f"recall    {recall(fraud, alarm):.2f}  95% interval {low[0]:.2f} to {high[0]:.2f}")
print(f"precision {precision(fraud, alarm):.2f}  95% interval {low[1]:.2f} to {high[1]:.2f}")
```

Recall is 0.75, but the data also fits 0.64 or 0.85. The width comes from the 60 frauds, not from the 2,000 rows. **For recall, count the positives.**

Two limits. If patients have several rows each, draw *patients*, not rows. And the interval covers only the luck of the test set. It does not cover a world that changes after the test.

!def Bootstrap interval | A range for a score, made by drawing the test rows again many times with repeats and taking the middle 95% of the results.

?check | A test set has 50,000 rows and 12 positives. How sure is the measured recall? | Very sure, because 50,000 rows are enough for any measure | Not sure at all | Sure if accuracy is high | Sure if the threshold is 0.5 | 1 | Recall uses only the positives. With 12 of them, one more hit moves it by 8 points.

---
An average can hide a group for which the model fails. So calculate the measure for each **slice**: each region, channel, age group or device. Our 60 frauds come from three channels:

```figure Recall by channel: the total of 75% hides large differences
rng = np.random.default_rng(1); d = [("shop", 25, 28), ("web", 16, 24), ("phone", 4, 8)]; fig, ax = plt.subplots(figsize=(6, 2.7))
for i, (n, hit, k) in enumerate(d):
    v = np.array([1] * hit + [0] * (k - hit)); lo, hi = np.percentile([v[rng.integers(0, k, k)].mean() for _ in range(4000)], [2.5, 97.5]); c = "#8A92A6" if n == "phone" else "#2F5BD3"
    ax.plot([lo, hi], [2 - i] * 2, color=c, lw=5, alpha=.45, solid_capstyle="round"); ax.scatter(hit / k, 2 - i, s=70, color=c, zorder=3); ax.text(hit / k, 2 - i + .2, f"{hit} of {k} = {hit / k:.0%}", ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1))
ax.axvline(.75, color="#16171B", ls=":", lw=1.2, zorder=0); ax.text(.74, -.55, "all: 75%", fontsize=9.5, ha="right"); ax.set_yticks([2, 1, 0], ["shop", "web", "phone"], fontsize=10.5); ax.set_ylim(-.65, 2.6); ax.set_xlim(0, 1.05); ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"]); ax.set_xlabel("recall, with 95% interval")
```

The total of 75% describes no channel well. In shops the model finds 25 of 28 frauds, on the web only 16 of 24. The web interval still includes 75%, so this is a reason to look closer, not a proof. For phone payments it finds 4 of 8, and that interval is so wide that we cannot tell. The honest text is "too few cases", not "50%".

!real Online shop | A shop can check its return-prediction model for each country and each device before the launch. A slice with weak results can keep the old process until more data arrives.

Decide on the slices **before** you look, and always show the number of cases. If you check 40 slices, some will look bad by chance. Slices are also the first check for unfair treatment of groups of people. Data Science lesson 18 covers that.

!def Slice | A part of the test data that is evaluated separately, such as one region or one age group. It shows problems that the overall score hides.

?check | Recall is 75% overall, and 40% in one region with 5 positives. What should the report say? | The model fails in that region and must be stopped there today | Nothing, since the overall score is good | The region looks weak, but 5 cases are too few to be sure | Recall is 57.5%, the mean of the two | 2 | Two of five cases is a warning sign, not proof. Show the count and collect more cases there.

---
**Is the new model really better?** Two models were tested on the *same* 400 patients. This matters, because hard patients are hard for both. So compare them **row by row**: calculate the difference for each patient, and bootstrap the differences.

```python
import numpy as np
rng = np.random.default_rng(0)
ok_a = np.array([1] * 328 + [0] * 72)                # model A: right on 328 of 400 patients
ok_b = ok_a.copy()
ok_b[:12] = 0                                        # B gets 12 of those wrong ...
ok_b[328:358] = 1                                    # ... and corrects 30 mistakes of A
def interval(v):
    means = [v[rng.integers(0, 400, 400)].mean() for _ in range(2000)]
    return " to ".join(f"{q:.3f}" for q in np.percentile(means, [2.5, 97.5]))
print(f"A     {ok_a.mean():.3f}   {interval(ok_a)}")
print(f"B     {ok_b.mean():.3f}   {interval(ok_b)}")
print(f"B - A {(ok_b - ok_a).mean():.3f}   {interval(ok_b - ok_a)}")
```

The separate intervals of A and B overlap, so many people would say "no clear difference". The interval of the **difference** is 0.013 to 0.077 and does not include 0. B is better, by somewhere between 1 and 8 points. The two models disagree on only 42 patients, and B wins 30 of those.

```anim Why the paired comparison is sharper
a = np.array([1, 1, 0, 1, 0, 1, 0]); b = np.array([1, 1, 1, 1, 0, 1, 1])
F("Seven patients. 1 means that the model was right. Patient 5 is hard: both models fail.", T("ok_a, ok_b"), P("A", a), P("B", b))
F("Subtract for each patient. Where both are right or both are wrong, the difference is 0.", T("ok_b - ok_a"), P("B − A", b - a, hl=(b - a) != 0), O("→"), P("mean", round((b - a).mean(), 2), mark=True))
i = np.array([2, 4, 0, 6, 1, 2, 3])
F("One bootstrap round: draw 7 patients with repeats, and take both answers of each drawn patient.", T("i = rng.integers(0, 7, 7)"), P("patient", i + 1), P("B − A", (b - a)[i], hl=(b - a)[i] != 0), O("→"), P("mean", round((b - a)[i].mean(), 2)))
i = np.array([5, 0, 3, 6, 1, 4, 5])
F("Another round gives another mean. Repeat 2,000 times and take the middle 95%.", T("np.percentile(means, [2.5, 97.5])"), P("patient", i + 1), P("B − A", (b - a)[i], hl=(b - a)[i] != 0), O("→"), P("mean", round((b - a)[i].mean(), 2)))
F("Luck in the choice of patients hits both models equally, so it cancels. That is why the interval is narrow.", T("the same rows for both models"), P("0 inside the interval?", "not clear"), P("0 outside?", "real difference", mark=True))
```

A real difference is not always worth the money. Ask what the extra points bring, and what the new model costs to run and to explain.

A complete evaluation report fits on one page: the decision and its costs, how the data was split, the baseline, the main measure with its interval, the confusion matrix at the chosen threshold, the slices, and the limits.

?check | Two models are tested on the same rows. How should you compare them? | Call them equal if their two separate 95% intervals overlap | Take the higher score | Test each on different rows | Bootstrap the difference for each row | 3 | Both models meet the same hard and easy cases. The difference for each row removes this shared luck.

!key A score needs three companions | Report every score with a baseline, an interval and the number of cases behind it. Compare two models on the same rows through the difference for each row.

---
drill | report

=== mistakes | Mistakes to watch for
- **Reporting accuracy for a rare class.** Compare with "always no", and show precision and recall.
- **Reporting the validation score of the winner.** Measure once more on test data.
- **Splitting rows of the same patient over two sets.** Use a grouped split.
- **Shuffling when the model will predict the future.** Cut by date.
- **Calculating averages or scales before the split.** Use the training rows only.
- **Balancing the test set.** The precision you measure will not hold at work.
- **Keeping 0.5 because it is the default.** Choose the threshold from costs or limits.
- **Reading AUC as "percent correct".** It is about the order of pairs.
- **Using MAPE with values near zero.** Use MAE and a baseline.
- **Giving a score without the number of positives or an interval.** The reader cannot tell luck from skill.

=== summary | Summary
| Idea | Remember |
|---|---|
| three sets | training to learn, validation to choose, test once to measure |
| stratified, grouped, time | copy the way the model will be used |
| confusion matrix | TP, FP, FN, TN; in scikit-learn rows are real |
| precision | TP / (TP + FP): can I trust an alarm? Falls when positives are rare |
| recall | TP / (TP + FN): how many do we find? |
| specificity | TN / (TN + FP): how many negatives are left in peace? |
| F1 | harmonic mean; stays near the smaller value |
| threshold | choose on validation data, from costs or limits |
| break-even | a / (a + m) if only false alarms cost money; a / m if every action costs a |
| ROC AUC | chance that a positive scores above a negative |
| average precision | for rare events; baseline is the share of positives |
| MAE, RMSE, bias, MAPE | equal cost, large errors, direction, percent |
| macro average | every class has one vote |
| bootstrap | an interval for any score; pair the rows to compare models |

**Interview questions.** *Why do you need both a validation and a test set?* Choosing the best of many models makes its validation score too good, so the final choice needs data that played no part in it. *When is accuracy misleading?* When one class is rare, or when the two mistakes have very different costs. *Precision or recall?* Recall when a missed case is expensive, precision when a false alarm is expensive. Costs decide the balance. *What does an AUC of 0.8 mean?* A random positive gets a higher score than a random negative 80% of the time. *When is a precision-recall curve more useful than a ROC curve?* When the event is rare and people must check each alarm. Precision shows how many alarms are false, while the false positive rate hides them behind a very large number of negatives. *How do you choose a threshold?* I put a cost on each mistake, or take the team's limit, choose on validation data and confirm on test data. *Your model has 0.99 AUC. What do you do?* I look for leakage: the same person in both sets, or a column that is known only after the event. *How do you show that model B beats model A?* On the same test rows, with a bootstrap interval for the difference.

---
**Exam practice.** Write your own answer first. Then open the model answer and compare.

?write | Define precision and recall, and give the formula of each. (4 marks) | Precision is the share of alarms that are right: TP / (TP + FP). Recall is the share of real positives that the model finds: TP / (TP + FN). TP are true positives, FP are false positives and FN are false negatives.
?write | Explain why the validation score of the best of many models is too optimistic. (3 marks) | Each validation score is the real quality of the model plus some luck. When we take the highest of many scores, we also select good luck. On new data the luck does not repeat, so the score falls. A test set that played no part in the choice gives a fair estimate.
?write | A model gives TP = 40, FP = 10, FN = 20 and TN = 930. Calculate accuracy, precision, recall and F1. (4 marks) | There are 1,000 cases. Accuracy = (40 + 930) / 1,000 = 0.97. Precision = 40 / 50 = 0.80. Recall = 40 / 60 = 0.67. F1 = 2 × 40 / (80 + 10 + 20) = 80 / 110 = 0.73. "Always no" would already reach an accuracy of 0.94.
?write | What does a ROC AUC of 0.75 mean, and what does it not tell you? (3 marks) | A random positive case has a higher score than a random negative case with probability 0.75, with ties counted as half. It does not tell you the share of correct answers, which threshold to use, or whether the scores can be read as probabilities.
?write | A hospital wants a model that predicts which patients will miss an appointment. It has two years of data with several appointments for each patient. A call to remind a patient costs 2 euros, and a missed appointment costs 60 euros. Describe how you would split the data, choose the threshold and report the result. (10 marks) | Split: the model will predict later appointments, so train on the earliest period, validate on the next one and test on the latest one. If the model must also work for new patients, measure those patients separately, or keep all appointments of a patient in one set. Fit scales and fill values on the training rows only. Threshold: as a simple model of cost, use 2 for each call and 60 for each missed appointment without a call. Choose the threshold with the lowest total cost on validation data. If the probabilities can be trusted, it should be near 2 / 60 = 0.03. This assumes that a call always works, and that is a limit to state. If staff can make only a fixed number of calls, take that many patients from the top of the list. Report: use the test set once. Give a baseline such as calling nobody and calling everybody, the total cost, precision and recall with the confusion matrix, a bootstrap interval that draws patients, results for each clinic or age group with the number of cases, and the limits.
?write | Compare the ROC curve with the precision-recall curve for a problem with 1% positives. Which one would you show to the team that checks the alarms, and why? (8 marks) | The ROC curve plots recall against the false positive rate, FP / (FP + TN). Recall uses only the real positives and the false positive rate uses only the real negatives, so the curve does not depend on the share of positives. The precision-recall curve plots precision against recall. Precision mixes both classes, so it falls when positives are rare. With 1% positives, a false positive rate of 5% looks small, but there are 99 negatives for each positive. That gives about 5 false alarms for each positive in the data, and precision is low even if recall is high. The baseline of the ROC curve is the diagonal with an area of 0.5. The baseline of the precision-recall curve is the share of positives, here 0.01. I would show the precision-recall curve to the team, because precision is the share of its work that is useful. I would keep ROC AUC as an extra number for comparing the order of scores between data sets with different shares of positives.

---
**Sources and further reading.** These pages were opened to check this lesson.

- scikit-learn developers: [Metrics and scoring](https://scikit-learn.org/1.6/modules/model_evaluation.html), scikit-learn user guide. Supports the layout of the confusion matrix, F-beta, average precision, macro and weighted averages, MAPE and simple baselines.
- scikit-learn developers: [Cross-validation](https://scikit-learn.org/1.6/modules/cross_validation.html), scikit-learn user guide. Supports the three sets, and stratified, grouped and time splits.
- scikit-learn developers: [Tuning the decision threshold](https://scikit-learn.org/1.6/modules/classification_threshold.html), scikit-learn user guide. Supports the default of 0.5 and choosing the threshold on data that was not used for training.
- Takaya Saito and Marc Rehmsmeier: [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800), PLoS ONE, 2015. Supports the measures, the two curves for rare events and the baseline of the precision-recall curve.

**Read a research paper.** The paper by Saito and Rehmsmeier is a good first paper for this lesson, because it shows how the choice of a chart can hide or show a problem with rare events. It is published in a journal and free to read. The authors draw the same simulated scores once with as many positives as negatives and once with ten negatives for each positive. The ROC curves stay the same, and the precision-recall curves change. They also looked at 58 published studies and found that far more of them used ROC curves than precision-recall curves.

Three words to know first: *imbalanced* (one class is much rarer than the other), *early retrieval* (how good the very top of the list is) and *baseline* (the result of random scores).

How to read it: start with the abstract and Table 1, which has the formulas you know. Then study Figure 5 and explain it to yourself in two sentences. Leave the part about the CROC and CC plots for a second reading. Finally ask a critical question: when would the ROC curve still be the better choice? One answer is above: when you compare data sets with different shares of positives.

=== exam | Model evaluation exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: an evaluation report for a fraud model
A bank has a fraud model that gives every payment a score. Write the functions behind its evaluation report. `y` is a NumPy array with 1 for fraud and 0 for honest, and `scores` is a NumPy array of the same length. A payment gets an alarm when its score is **greater than or equal to** the threshold `t`. Use NumPy only. Round only final results.

1. `confusion(y, scores, t)`: a dictionary with the keys `"tp"`, `"fp"`, `"fn"` and `"tn"` and whole numbers as values.
2. `rates(y, scores, t)`: a dictionary with the keys `"precision"`, `"recall"`, `"specificity"` and `"f1"`, each rounded to 3. If the bottom of a fraction is 0, the value is 0.0. Calculate F1 as 2TP / (2TP + FP + FN).
3. `best_threshold(y, scores, miss, alarm)`: a tuple `(threshold, cost)`. The cost is miss × FN + alarm × FP. Try every different value in `scores`, and also 1.01, which raises no alarm. Return the threshold with the lowest cost. If several have the same cost, return the **highest** of them. Round the cost to 2, and do not round the threshold.
4. `auc(y, scores)`: the share of pairs of one fraud and one honest payment in which the fraud has the higher score. A tie counts as half. Round to 3. If there are no frauds or no honest payments, return `None`.
5. `by_group(y, scores, groups, t, least=5)`: a dictionary from each group name to its recall, rounded to 3. `groups` is an array of names, one for each payment. The keys are in alphabetical order. If a group has fewer than `least` frauds, its value is `None`.
6. `compare(y, a, b, miss, alarm, n=1000, seed=0)`: `a` and `b` are arrays of 0 and 1, the alarms of two models for the same payments. For each payment, the cost is `miss` for a missed fraud, `alarm` for a false alarm and 0 otherwise. Calculate the cost of `b` minus the cost of `a` for each payment. Return a tuple `(difference, low, high)`: the mean of these values and its paired 95% bootstrap interval, each rounded to 3. Create `rng = np.random.default_rng(seed)` once, draw the rows of each of the `n` rounds with `rng.integers(0, len(y), len(y))`, and use `np.percentile` with 2.5 and 97.5. A negative difference means that `b` is cheaper.

project | fraudreport
