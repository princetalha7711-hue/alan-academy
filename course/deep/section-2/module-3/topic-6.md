# Topic 6: Measuring results properly

## What you will learn

By the end of this topic you can:

- explain why a high accuracy can belong to a useless model
- fill in a confusion matrix and work out precision, recall and F1 by hand
- read an ROC curve and say what the AUC means
- choose a threshold from the cost of each kind of error
- measure a PyTorch network with scikit-learn, without the usual mistakes

**What you need first:** the training loop (Topic 3 of this module), the split into training, validation and test sets (Topic 2), and the sigmoid function (Module 1, Topic 4).

## The idea in plain words

A network gives answers. Some are right and some are wrong. The simplest measure counts the right ones. That is often not enough, because there are two different ways to be wrong.

**An everyday comparison.** Think of a smoke alarm. It can stay silent during a fire, or it can ring because of burnt toast. Both are errors, but the first can cost lives and the second only costs patience. You would not judge an alarm by the share of days on which it was right. An alarm that never rings is right on almost every day.

So we ask two questions. When it rings, how often is there a fire? And of all fires, how many does it notice? These two questions are called **precision** and **recall**.

**Where the comparison stops being true.** An alarm only rings or stays silent. A network gives a score, for example 0.73, and **we** choose the score from which we say "yes". So one network can be a nervous alarm or a calm one, depending on that choice.

## Formal definition

:::definition Positive and negative
In a task with two classes, the **positive** class is the one we want to find, such as "ill" or "fraud". The other class is the **negative** one.
:::

:::definition Confusion matrix
A **confusion matrix** is a table that counts, for each true class, how often each class was predicted. With two classes it has four cells: true positives (**TP**), false positives (**FP**), false negatives (**FN**) and true negatives (**TN**).
:::

:::definition Accuracy, precision and recall
**Accuracy** is the share of all answers that are right. **Precision** is the share of positive answers that are right. **Recall** is the share of real positives that are found.
:::

:::definition ROC curve
The **ROC curve** shows, for every possible threshold, the true positive rate (recall) against the false positive rate.
:::

:::definition AUC
The **AUC** is the area under the ROC curve. It equals the probability that a randomly chosen positive case gets a higher score than a randomly chosen negative case, where a tie counts as one half.
:::

The definitions follow the scikit-learn user guide [S369] and, for the AUC, Hanley and McNeil [S372].

## How it works

We use a real data set with measurements of cells from **569** breast samples [S373]. Of these, 212 are malignant (cancer) and 357 are benign (no cancer). "Malignant" is our positive class. Our small network sees only two of the 30 measurements, on purpose, so that it makes enough errors to study.

![A table with two rows and two columns for 143 test samples. Truly benign: 76 called benign, 14 called malignant. Truly malignant: 20 called benign, 33 called malignant.](images/topic-6-confusion.svg)

*What to notice: the green cells are right answers. The two orange cells are errors of very different kinds.*

"True" or "false" says whether the answer was right. "Positive" or "negative" says what the network answered. So a false negative is a wrong "no": a cancer that was missed.

### Accuracy and its limits

:::formula Accuracy
**Accuracy = (TP + TN) / (TP + TN + FP + FN)**

- TP, TN: the right answers
- FP, FN: the wrong answers
:::

For our table: (33 + 76) ÷ 143 = **76.2%**.

Is that good? Compare it with the laziest model, which always answers "benign". It is right in 90 of 143 cases, or 62.9%. This simple comparison is called a **baseline**. Our network beats it, but the lead is smaller than 76.2% suggests.

With rare cases the trap is worse. A textbook gives the example of a disease that affects one person in a million. A program that always says "healthy" is right **99.9999%** of the time and finds nobody [S368].

:::key Always ask for the baseline
An accuracy means little until you know the share of the largest class. If 95% of the cases are negative, an accuracy of 95% can be reached without learning anything.
:::

### Precision, recall and F1

:::formula Precision and recall
**Precision = TP / (TP + FP)**

**Recall = TP / (TP + FN)**

- TP + FP: everything the network called positive
- TP + FN: everything that really is positive
:::

For our table:

- Precision = 33 ÷ (33 + 14) = 33 ÷ 47 = **70.2%**. When the network says "malignant", it is right in about 7 of 10 cases.
- Recall = 33 ÷ (33 + 20) = 33 ÷ 53 = **62.3%**. It misses more than one cancer in three.

The accuracy of 76.2% told us nothing about this second fact.

Doctors call recall **sensitivity**. They also use **specificity**, the share of negatives that are recognised: TN ÷ (TN + FP) = 76 ÷ 90 = 84.4%.

It is easy to get one of the two perfect. Call everybody ill, and recall is 100%. Call only the clearest case ill, and precision is probably 100%. Being good at both is hard. The **F1 score** puts both into one number.

:::formula F1 score
**F1 = 2 · P · R / (P + R)**

- P: precision
- R: recall
:::

Here F1 = 2 × 0.702 × 0.623 ÷ (0.702 + 0.623) = **0.66**.

F1 is a **harmonic mean**, which stays close to the smaller number. With P = 1.0 and R = 0.1, the ordinary mean is 0.55, but F1 is only 0.18. A model cannot hide a very poor recall behind a perfect precision.

**The threshold.** The network gives a score between 0 and 1. We say "malignant" if the score is at least as high as the **threshold**. The usual value is 0.5, but nothing forces us to use it.

![A line graph for the validation set. As the threshold rises from 0.02 to 0.9, recall falls from 1.0 to about 0.3. Precision rises from about 0.5 to about 0.9 and is flat after 0.5. The lines cross near 0.35.](images/topic-6-threshold.svg)

*What to notice: from left to right we lose recall and gain precision. The network itself is the same everywhere in this picture.*

**More than two classes.** Work out precision and recall for each class, as "this class against all others". Then average them:

| Average | How | What it tells |
|---|---|---|
| macro | The plain mean over the classes | Every class counts equally, also a rare one |
| weighted | The mean, weighted by class size | Large classes count more |
| micro | Count all TP, FP and FN together, then divide | Every example counts equally; with one label for each example, it equals accuracy |

These rules come from the scikit-learn guide [S369].

### ROC and AUC

Precision and recall need a threshold. Can we judge the scores themselves, before we choose one? The ROC curve does this. It uses two rates.

:::formula The two axes of the ROC curve
**True positive rate = TP / (TP + FN)**, the same as recall

**False positive rate = FP / (FP + TN)**

- FP + TN: everything that really is negative
:::

Each threshold gives one point. A high threshold gives a point at the lower left: few alarms of either kind. A low threshold gives a point at the upper right.

![An ROC curve for the test samples. It rises steeply from the lower left. Threshold 0.8 gives a recall of 0.49 with a false positive rate of 0.09. Threshold 0.5 gives 0.62 and 0.16. Threshold 0.1 gives 0.98 and 0.49. The area is 0.85. A dashed diagonal line shows guessing.](images/topic-6-roc.svg)

*What to notice: the further the curve bends towards the upper left corner, the better. Our three thresholds are three points on one curve.*

An AUC of **1** means perfect sorting, and **0.5** means guessing. An AUC below 0.5 means that the scores are the wrong way round.

**By hand.** Three ill people have the scores 0.9, 0.6 and 0.4. Four healthy people have 0.7, 0.3, 0.2 and 0.1. Compare every ill person with every healthy person: 3 × 4 = 12 pairs.

- 0.9 is higher than all four healthy scores: 4 pairs won.
- 0.6 is higher than three of them: 3 pairs won.
- 0.4 is higher than three of them: 3 pairs won.

So AUC = 10 ÷ 12 = **0.83**. No threshold was needed.

:::warning AUC can look too good when positives are rare
Both axes of the ROC curve are shares **within** one true class. So the curve does not change when negatives become more common. Precision does change.
:::

The next picture uses made-up scores from the same two bell-shaped groups. Only the share of ill people differs.

![Two graphs of made-up scores. On the left, the ROC curves for "half are ill" and "1 in 100 is ill" lie almost on top of each other. On the right, the precision-recall curves are far apart: at a recall of 0.8, precision is about 0.86 when half are ill and about 0.07 when 1 in 100 is ill.](images/topic-6-rare.svg)

*What to notice: with rare cases the ROC curve looks as good as before, although at a recall of 0.8 more than 9 of 10 alarms are now false.*

This is why Saito and Rehmsmeier recommend the **precision-recall curve** for data with few positives [S371]. Its baseline is the share of positives in the data. The number that sums up this curve is called **average precision**.

### Errors that matter more than others

A missed cancer and a false alarm do not cost the same. If you can put a cost on each kind of error, you can choose the threshold by calculation.

:::formula Total cost
**Cost = c_FN · FN + c_FP · FP**

- c_FN: the cost of one missed positive
- c_FP: the cost of one false alarm
- FN, FP: how many there are of each
:::

**The best threshold by hand.** Suppose a miss costs 10 and a false alarm costs 1. A sample has a probability *p* of being malignant. If we say "benign", the expected cost is 10 × *p*. If we say "malignant", it is 1 × (1 − *p*). Saying "malignant" is cheaper when 1 − *p* is smaller than 10·*p*, so when *p* is larger than 1 ÷ 11 = **0.09**.

:::formula Threshold from costs
**threshold = c_FP / (c_FP + c_FN)**

This holds if right answers cost nothing and the scores are true probabilities. Often they are not, so check the result on the validation set.
:::

![A line graph of the total cost on the validation set against the threshold. The cost is lowest, about 50, for thresholds below 0.15. At 0.5 it is about 150, and it goes on rising to 360 at 0.9. The calculated threshold of 0.09 lies in the low part.](images/topic-6-cost.svg)

*What to notice: the usual 0.5 costs almost three times as much as the calculated threshold.*

If the costs are not clear, use a rule such as "recall must be at least 95%". Then take the highest threshold that satisfies it.

:::key Who sets the costs?
The costs are not a question for the programmer alone. In medicine, doctors and patients must take part in this decision. Write down which costs were used and why.
:::

:::key Which set for which job
Choose the threshold on the **validation** set. Then measure once on the **test** set. If you choose it on the test set, the result will look better than it really is.
:::

## Examples

:::example 1. Simple: a spam filter
A filter marks 40 e-mails as spam, and 36 of them are spam. There were 60 spam e-mails in all. Precision = 36 ÷ 40 = 90%. Recall = 36 ÷ 60 = 60%. F1 = 2 × 0.9 × 0.6 ÷ 1.5 = 0.72.
:::

:::example 2. In between: a test for a rare disease
Of 1,000 people, 20 are ill. A test finds 18 of them and also raises 49 false alarms. Accuracy = (18 + 931) ÷ 1,000 = 94.9%. That is lower than the 98% of a program that always says "healthy". Recall = 90%, but precision = 18 ÷ 67 = 27%. The test can still be useful, if every alarm is followed by a second, better test.
:::

:::example 3. In between: two models
Model A has precision 0.9 and recall 0.5. Model B has 0.6 and 0.9. F1 is 0.64 for A and 0.72 for B. If each alarm sends an engineer on a long journey, A can still be the better choice. One number cannot decide for you.
:::

:::example 4. Realistic: how sure is the result?
Our test set holds only 53 malignant samples. One more sample found changes recall by 1 ÷ 53, or 1.9 percentage points. So a difference of two points between two networks means nothing here. Always state how many positives the test set has.
:::

## Real-world use

:::realworld Medicine: one network, two settings
A network for finding an eye disease in photographs reached an AUC of **0.991** on one test set. The authors reported two thresholds. One gave a sensitivity of 90.3% with a specificity of 98.1%. The other gave 97.5% and 93.4%, which suits a first check in which few ill people may be missed [S5].
:::

:::realworld Finance: card payments
At the payment company Stripe, about **1** payment in 1,000 is fraud. A program that never raises an alarm would be right 99.9% of the time. The company watches recall, and also the share of good payments that are blocked by mistake, which it gives as **0.1%** [S7].
:::

:::realworld Tech: e-mail
A lost letter from an employer is much worse than one more advertisement. A textbook uses this case to show that a total cost can be a better measure than the error rate [S368]. A spam filter needs a very high precision.
:::

:::realworld Business: customers who may leave
Imagine a telephone company that sends a gift to customers who may leave. The gift costs 5 and a lost customer costs 100. If the gift always worked, the best threshold would be about 0.05. So the company should send many gifts, even to customers who would have stayed.
:::

## Code

The code ran with PyTorch 2.16 and scikit-learn 1.9.1.

### The data and the network

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn import metrics as M

data = load_breast_cancer()
names = list(data.feature_names)
X = data.data[:, [names.index("mean texture"), names.index("mean compactness")]]
y = (data.target == 0).astype(int)        # 1 = malignant
print("benign, malignant:", np.bincount(y))

X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=1/3, random_state=0, stratify=y_rest)
print("sizes:", len(y_train), len(y_val), len(y_test), " malignant in test:", y_test.sum())
```

Output:

```text
benign, malignant: [357 212]
sizes: 284 142 143  malignant in test: 53
```

In this data set 0 means malignant. We turn this round, because the class we look for should be 1. Forgetting such a step is a common mistake.

```python
mean, std = X_train.mean(0), X_train.std(0)
to_tensor = lambda a: torch.tensor((a - mean) / std, dtype=torch.float32)

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.AdamW(net.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss()
target = torch.tensor(y_train, dtype=torch.float32)
for step in range(300):
    loss = loss_fn(net(to_tensor(X_train)).squeeze(1), target)
    opt.zero_grad()
    loss.backward()
    opt.step()

def scores(a):
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(to_tensor(a))).squeeze(1).numpy()

p_val, p_test = scores(X_val), scores(X_test)
print(p_test[:5].round(2))
```

Output:

```text
[0.99 0.04 0.15 0.01 0.96]
```

- `BCEWithLogitsLoss` is the cross-entropy for two classes. It works on the raw output, so the sigmoid is used only when we want scores.
- `.squeeze(1)` removes the axis of size 1, so that (143, 1) becomes (143,).
- `.numpy()` turns the tensor into an array, the form that scikit-learn is made for.

### The confusion matrix and the four measures

```python
said = (p_test >= 0.5).astype(int)
print(M.confusion_matrix(y_test, said))
tn, fp, fn, tp = M.confusion_matrix(y_test, said).ravel()
print("by hand:  ", f"accuracy {(tp + tn) / len(y_test):.3f}  precision {tp / (tp + fp):.3f}  recall {tp / (tp + fn):.3f}")
print("sklearn:  ", f"accuracy {M.accuracy_score(y_test, said):.3f}  precision {M.precision_score(y_test, said):.3f}  recall {M.recall_score(y_test, said):.3f}  F1 {M.f1_score(y_test, said):.3f}")
print("baseline: ", f"accuracy {(y_test == 0).mean():.3f}")
```

Output:

```text
[[76 14]
 [20 33]]
by hand:   accuracy 0.762  precision 0.702  recall 0.623
sklearn:   accuracy 0.762  precision 0.702  recall 0.623  F1 0.660
baseline:  accuracy 0.629
```

:::warning Rows and columns
In scikit-learn, rows are the true classes and columns the predicted ones [S370]. The order of the cells is TN, FP, FN, TP. Some books turn the table round, so always check.
:::

**The main settings** [S370]

| Function | Setting | Default | What changes |
|---|---|---|---|
| all | `y_true` first, `y_pred` second | must be given | In the wrong order, precision and recall change places |
| `confusion_matrix` | `normalize` | `None` | `'true'` gives shares of each row, so recall is on the diagonal |
| `precision_score`, `recall_score`, `f1_score` | `pos_label` | 1 | Which class counts as positive |
| | `average` | `'binary'` | For more classes: `'macro'`, `'weighted'`, `'micro'`, or `None` for all classes |
| | `zero_division` | `'warn'` | What to return when the division is by 0 |
| `fbeta_score` | `beta` | must be given | Above 1: recall counts more. Below 1: precision counts more |

### Changing the threshold

```python
print("threshold  precision  recall    F1    F2")
for t in (0.1, 0.3, 0.5, 0.8):
    s = (p_test >= t).astype(int)
    print(f"{t:9}  {M.precision_score(y_test, s):9.2f}  {M.recall_score(y_test, s):6.2f}  {M.f1_score(y_test, s):4.2f}  {M.fbeta_score(y_test, s, beta=2):4.2f}")
```

Output:

```text
threshold  precision  recall    F1    F2
      0.1       0.54    0.98  0.70  0.84
      0.3       0.63    0.81  0.71  0.77
      0.5       0.70    0.62  0.66  0.64
      0.8       0.76    0.49  0.60  0.53
```

One network gives four quite different results. F2 is the F-score with `beta=2`, in which recall counts more than precision. It prefers the lowest threshold.

### ROC and AUC

```python
print("AUC:", round(M.roc_auc_score(y_test, p_test), 3))
print("average precision:", round(M.average_precision_score(y_test, p_test), 3))

ill, healthy = p_test[y_test == 1], p_test[y_test == 0]
wins = (ill[:, None] > healthy).mean() + 0.5 * (ill[:, None] == healthy).mean()
print("pairs won:", round(wins, 3))
print("AUC from 0/1 answers:", round(M.roc_auc_score(y_test, said), 3))
```

Output:

```text
AUC: 0.854
average precision: 0.748
pairs won: 0.854
AUC from 0/1 answers: 0.734
```

- `ill[:, None] > healthy` compares every malignant with every benign sample, by broadcasting. The share of pairs won is the AUC.
- The last line shows a frequent mistake. If you give `roc_auc_score` the 0/1 answers, it sees only one threshold, and the value is wrong. Give it the **scores**.

### Choosing the threshold from costs

```python
def cost(y_true, p, t, miss=10, alarm=1):
    s = p >= t
    return miss * ((~s) & (y_true == 1)).sum() + alarm * (s & (y_true == 0)).sum()

grid = np.linspace(0.02, 0.9, 200)
best = min(grid, key=lambda t: cost(y_val, p_val, t))
print("best on validation:", round(best, 3), " from the formula:", round(1 / 11, 3))
for t in (0.5, 1 / 11, best):
    s = p_test >= t
    print(f"threshold {t:.3f}: test cost {cost(y_test, p_test, t)}, missed {((~s) & (y_test == 1)).sum()}, false alarms {(s & (y_test == 0)).sum()}")
```

Output:

```text
best on validation: 0.073  from the formula: 0.091
threshold 0.500: test cost 214, missed 20, false alarms 14
threshold 0.091: test cost 54, missed 1, false alarms 44
threshold 0.073: test cost 47, missed 0, false alarms 47
```

Both low thresholds cut the cost on the test set strongly. The price is many more false alarms. Whether this is right depends on what a false alarm means for a patient.

### More than two classes

```python
true = np.array([0] * 90 + [1] * 5 + [2] * 5)
pred = np.array([0] * 90 + [0] * 4 + [1] + [2] * 5)
print("recall of each class:", M.recall_score(true, pred, average=None))
for avg in ("micro", "macro", "weighted"):
    print(f"{avg:9}", round(M.recall_score(true, pred, average=avg), 3))
```

Output:

```text
recall of each class: [1.  0.2 1. ]
micro     0.96
macro     0.733
weighted  0.96
```

In these made-up data class 1 is almost always missed. Micro and weighted recall hide this. Macro recall shows it.

### Common errors and how to fix them

```python
M.precision_score(y_test, p_test)  # error
```

Output:

```text
ValueError: Classification metrics can't handle a mix of binary and continuous targets
```

Precision needs answers, not scores. Use a threshold first: `p_test >= 0.5`.

```python
M.f1_score(true, pred)  # error
```

Output:

```text
ValueError: Target is multiclass but average='binary'. Please choose another average setting, one of [None, 'micro', 'macro', 'weighted'].
```

With three classes you must choose an `average`.

```python
print(M.roc_auc_score([1, 1, 1], [0.2, 0.7, 0.9]))
```

Output:

```text
nan
```

With only one class there are no pairs to compare, so the AUC does not exist. scikit-learn warns and gives `nan`, "not a number". Make sure both classes are present.

A mistake **without** a message is to change the order of the two arguments:

```python
print("right order:", round(M.precision_score(y_test, said), 3), " wrong order:", round(M.precision_score(said, y_test), 3))
```

Output:

```text
right order: 0.702  wrong order: 0.623
```

The wrong order gives recall under the name of precision.

### Practice examples

**Practice 1.** Check the AUC of 10 ÷ 12 that we found by hand.

```python
print(round(M.roc_auc_score([1, 1, 1, 0, 0, 0, 0], [0.9, 0.6, 0.4, 0.7, 0.3, 0.2, 0.1]), 4))
```

Output:

```text
0.8333
```

**Practice 2.** What does a model that always says "benign" score?

```python
lazy = np.zeros_like(y_test)
print("accuracy", round(M.accuracy_score(y_test, lazy), 3), " recall", M.recall_score(y_test, lazy),
      " balanced accuracy", M.balanced_accuracy_score(y_test, lazy))
```

Output:

```text
accuracy 0.629  recall 0.0  balanced accuracy 0.5
```

**Balanced accuracy** is the mean of the recalls of all classes. A lazy model gets 0.5 with two classes.

**Practice 3.** Find the highest threshold with a recall of at least 95% on the validation set. Then test it.

```python
ok = [t for t in grid if (p_val[y_val == 1] >= t).mean() >= 0.95]
t = max(ok)
print("threshold", round(t, 3), " validation recall", round((p_val[y_val == 1] >= t).mean(), 3),
      " test recall", round((p_test[y_test == 1] >= t).mean(), 3))
```

Output:

```text
threshold 0.144  validation recall 0.962  test recall 0.962
```

Here the test recall is above 95% too. This is not guaranteed, because the test samples are different ones. Plan a safety margin.

**Practice 4.** Does the AUC change if we square all scores?

```python
print(round(M.roc_auc_score(y_test, p_test), 4), round(M.roc_auc_score(y_test, p_test ** 2), 4))
```

Output:

```text
0.8539 0.8539
```

It does not. The AUC looks only at the order of the scores. So a high AUC does not prove that a score of 0.8 means a probability of 80%.

## Common mistakes

:::warning Reporting accuracy alone
Add the baseline, the confusion matrix, precision and recall.
:::

:::warning Treating 0.5 as a law
0.5 is right only if both kinds of error cost the same and the scores are true probabilities.
:::

:::warning Choosing the threshold on the test set
The test result then looks too good. Use the validation set.
:::

:::warning Trusting a high AUC with rare positives
Look at precision, or draw the precision-recall curve.
:::

:::warning Testing on a balanced sample when real life is not balanced
If half of your test cases are ill, but only 1 in 100 people is, the precision in real use will be much lower than in your test.
:::

## Key points

:::key Four numbers first
TP, FP, FN and TN. All the measures at one threshold come from them.
:::

:::key Precision and recall
Precision: how many alarms are right? Recall: how many real cases are found? Moving the threshold usually improves one and harms the other.
:::

:::key F1
The harmonic mean of the two. It is high only if both are high.
:::

:::key AUC
The chance that a random positive gets a higher score than a random negative. 0.5 is guessing and 1 is perfect.
:::

:::key Costs decide
Choose the threshold from the cost of each error, on the validation set.
:::

## Exam practice

**Short questions**

1. *TP = 30, FP = 10, FN = 20, TN = 140. Work out accuracy, precision and recall.* (3 marks)

   **Model answer:** Accuracy = 170 ÷ 200 = 85%. Precision = 30 ÷ 40 = 75%. Recall = 30 ÷ 50 = 60%.

2. *Why can a model with 99% accuracy be useless?* (2 marks)

   **Model answer:** If 99% of the cases are negative, a model that always says "negative" reaches 99% and finds no positive case. Its recall is 0.

3. *What does an AUC of 0.8 mean?* (2 marks)

   **Model answer:** If you pick one positive and one negative case at random, the positive one gets the higher score with a probability of 80%.

4. *What happens to recall when the threshold is lowered? Give the reason.* (2 marks)

   **Model answer:** Recall rises or stays the same. More cases are called positive, so no real positive that was found before is lost, and new ones may be added.

**Long questions**

5. *A test for a disease has a recall of 90% and a false positive rate of 5%. Work out the precision for 10,000 people when (a) 50% and (b) 1% are ill. Explain the difference.* (8 marks)

   **Model answer:** (a) 5,000 are ill, and 4,500 are found. 5,000 are healthy, and 250 of them get a false alarm. Precision = 4,500 ÷ 4,750 = 94.7%. (b) 100 are ill, and 90 are found. 9,900 are healthy, and 495 get a false alarm. Precision = 90 ÷ 585 = 15.4%. The test itself is the same, so recall, false positive rate and ROC point are the same. But when the disease is rare, the healthy group is much larger. Even a small share of it gives more false alarms than there are ill people. So precision depends on how common the disease is, and a test must be judged with the share that is found in real use.

6. *A bank loses 200 for each missed fraud and 4 for each good payment that it blocks. Work out the threshold from the costs. Explain how you would check it and which measures you would report.* (8 marks)

   **Model answer:** The threshold is 4 ÷ (4 + 200) = 0.0196, so about 0.02. Payments with a fraud probability above 2% are blocked. This assumes that the scores are true probabilities. To check it, I would work out the total cost on the validation set for many thresholds and see whether the lowest cost lies near 0.02. If it lies elsewhere, I would use the threshold with the lowest validation cost. Then I would measure once on the test set, which must have the real share of fraud. I would report the confusion matrix, precision, recall, the share of good payments blocked and the total cost. I would also give the number of fraud cases in the test set and the cost of a system without any alarm. I would not report accuracy alone, because fraud is rare.

## Sources

- [S5] Gulshan and others, eye photographs, 2016 (abstract)
- [S7] Drapeau, Stripe, 2023
- [S368] Goodfellow, Bengio and Courville, *Deep Learning*, chapter 11
- [S369] scikit-learn user guide, metrics and scoring
- [S370] scikit-learn 1.9.1, documentation of the metric functions
- [S371] Saito and Rehmsmeier, precision-recall and ROC plots, 2015
- [S372] Hanley and McNeil, the area under the ROC curve, 1982 (abstract)
- [S373] Wolberg and others, breast cancer data, 1993

Links and notes are in `sources.md`. The graphs are made by `images/topic-6-graphs.py`.
