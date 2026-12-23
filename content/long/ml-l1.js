export default {
  'ml-1-1': {
    minutes: 45,
    objectives: [
      'Explain the difference between writing rules by hand and learning them from examples',
      'Frame any ML problem as a task, a performance measure and a source of experience',
      'Tell supervised, unsupervised and reinforcement learning apart and name the right one for a problem',
      'Split data into training, validation and test sets without leaking information between them',
      'Fit a one-feature threshold model by hand and compare it with a majority-class baseline',
    ],
    prerequisites: [],
    visual: 'split', visualAt: 5,
    sections: [
      { h: 'Rules versus examples', md: `Suppose you are asked to flag fraudulent card payments. The traditional approach is to sit down with an analyst and write rules: if the amount is above 2,000 and the country differs from the card's home country and it is between 1 a.m. and 5 a.m., flag it. Rules like these work for a while. Then fraudsters adapt, the rule list grows to hundreds of lines, nobody remembers why rule 147 exists, and the false alarms pile up.

**Machine learning** turns the process around. Instead of writing the rules, you collect examples of past payments together with the answer you care about (fraud or not fraud), and you let an algorithm find the rules that best reproduce those answers. The output of learning is a **model**: a function that takes the description of a new payment and returns a prediction.

The figure shows the reversal. In classical programming, rules and data go in and answers come out. In machine learning, data and answers go in and the rules come out. Once learned, the model is used like any other program: new data in, answers out.

This reversal matters for three practical reasons. First, some rules are too complex to write by hand: nobody can write down the pixel rules that separate a melanoma from a harmless mole, but a model can learn them from thousands of labelled images. Second, learned rules can be re-learned when the world changes, simply by retraining on fresh data. Third, the learning procedure is general: the same algorithm that predicts fraud can predict hospital readmission if you give it different examples.

The price is that the model is only as good as its examples. If the historical data are biased, incomplete or mislabelled, the model will faithfully learn those flaws.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="a11" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="20" y="30" fill="currentColor" stroke="none" font-weight="bold">Classical programming</text><rect x="20" y="50" width="110" height="36" rx="6" fill="var(--fig-soft)"/><text x="75" y="73" text-anchor="middle" fill="currentColor" stroke="none">Rules</text><rect x="20" y="96" width="110" height="36" rx="6" fill="var(--fig-soft)"/><text x="75" y="119" text-anchor="middle" fill="currentColor" stroke="none">Data</text><rect x="250" y="70" width="140" height="44" rx="6" fill="var(--fig-accent)" fill-opacity="0.25"/><text x="320" y="97" text-anchor="middle" fill="currentColor" stroke="none">Program</text><rect x="510" y="73" width="110" height="36" rx="6"/><text x="565" y="96" text-anchor="middle" fill="currentColor" stroke="none">Answers</text><path d="M130 68L248 86" marker-end="url(#a11)"/><path d="M130 114L248 98" marker-end="url(#a11)"/><path d="M390 92L508 92" marker-end="url(#a11)"/><text x="20" y="180" fill="currentColor" stroke="none" font-weight="bold">Machine learning</text><rect x="20" y="200" width="110" height="36" rx="6" fill="var(--fig-soft)"/><text x="75" y="223" text-anchor="middle" fill="currentColor" stroke="none">Data</text><rect x="20" y="246" width="110" height="36" rx="6" fill="var(--fig-soft)"/><text x="75" y="269" text-anchor="middle" fill="currentColor" stroke="none">Answers (labels)</text><rect x="250" y="220" width="140" height="44" rx="6" fill="var(--fig-accent-2)" fill-opacity="0.25"/><text x="320" y="247" text-anchor="middle" fill="currentColor" stroke="none">Learning algorithm</text><rect x="510" y="223" width="110" height="36" rx="6"/><text x="565" y="246" text-anchor="middle" fill="currentColor" stroke="none">Rules (model)</text><path d="M130 218L248 236" marker-end="url(#a11)"/><path d="M130 264L248 248" marker-end="url(#a11)"/><path d="M390 242L508 242" marker-end="url(#a11)"/></svg>', caption: 'Classical programming turns rules and data into answers. Machine learning turns data and known answers into rules, which are then used as a program on new data.' },
        check: { q: 'Which situation most clearly calls for machine learning rather than hand-written rules?', options: ['Converting Celsius readings to Fahrenheit', 'Computing VAT on every line of an invoice', 'Spotting pneumonia on labelled chest X-rays', 'Sorting a list of customer names alphabetically'], answer: 2, why: 'The other three have exact, known rules. The X-ray patterns are too complex to write down, but labelled examples exist to learn them from.' } },

      { h: 'Task, performance, experience', md: `Tom Mitchell gave the definition that most textbooks still use: a computer program is said to learn from experience **E** with respect to some class of tasks **T** and performance measure **P** if its performance at tasks in T, as measured by P, improves with experience E.

Each letter is a decision you must make explicitly before writing code.

- **T, the task**: what exactly will the model output, and when? "Predict readmission" is vague. "At the moment of discharge, output the probability that this patient is readmitted as an emergency within 30 days" is a task.
- **P, the performance measure**: how will you score the outputs? Accuracy, recall, mean absolute error in dollars, profit per thousand customers contacted. P should reflect the real cost of mistakes, which is why lesson ml-1-5 is devoted to it.
- **E, the experience**: which data will the model learn from? Discharge records from 2021 to 2024, with the 30-day outcome attached.

Writing T, P and E in one sentence is the cheapest piece of insurance in the whole field. Many failed projects fail here rather than in the modelling: the team optimised accuracy when the business cared about catching the rare expensive case, or trained on data that would not be available at prediction time.

A useful test for T is the **prediction moment**. Ask: at the exact moment the model is used, which facts are known? Any feature recorded after that moment must not be used, even if it sits in the same database table. A discharge model cannot use the length of a readmission stay, because at discharge there has been no readmission yet.`,
        check: { q: 'A team writes: "Use last year\'s data to build a model that is good at customers." What is mainly missing?', options: ['A programming language to build it in', 'A precise task and performance measure', 'A GPU that is fast enough to train it', 'More features about each of the customers'], answer: 1, why: 'There is experience (last year\'s data) but no defined output, prediction moment or scoring rule. Without T and P you cannot tell whether the model is good.' } },

      { h: 'A model learned by hand', md: `Learning sounds abstract until you do it with small numbers. Here are eight invented patients with their fasting blood glucose in mmol/L and whether they were later diagnosed with diabetes (1) or not (0).

| Glucose | 5.1 | 5.6 | 6.0 | 6.4 | 6.8 | 7.2 | 7.9 | 8.5 |
|---|---|---|---|---|---|---|---|---|
| Diabetes | 0 | 0 | 0 | 1 | 0 | 1 | 1 | 1 |

Our **model family** is deliberately tiny: "predict 1 if glucose > t, otherwise 0". Learning means choosing the single number t. A natural rule is to try each observed value as t and count how many patients the rule gets right.

- t = 5.6: predicts 1 for six patients from 6.0 upwards. Wrong on 6.0 and 6.8. Correct 6/8 = 0.75.
- t = 6.0: predicts 1 for 6.4 and above. Wrong only on 6.8. Correct 7/8 = 0.875.
- t = 6.4: predicts 1 for 6.8 and above. Wrong on 6.4 (missed) and 6.8 (false alarm). Correct 6/8 = 0.75.
- t = 6.8: predicts 1 for 7.2 and above. Wrong only on 6.4. Correct 7/8 = 0.875.

Two thresholds tie at 87.5% training accuracy. The data cannot break the tie; you must. If missing a diabetic patient is worse than a false alarm, choose t = 6.0, which catches every case in this sample. This small moment contains the whole subject: a model family, a search over parameters, a score, and a human judgement about which errors matter.

Compare with a **baseline**: predicting the most common class for everyone. Four patients have 0 and four have 1, so the baseline (break ties towards 0) scores 4/8 = 0.5. Our one-number model cuts the errors from 4 to 1. Always compute a baseline; a model that cannot beat it has learned nothing useful.

One caveat. Eight patients is far too few to trust either threshold. Real clinical guidelines use a fixed fasting cut-off of 7.0 mmol/L established on large studies; our invented data simply illustrate the mechanics.`,
        check: { q: 'In the glucose example, why is t = 6.0 a defensible choice over t = 6.8 even though both score 87.5%?', options: ['It is the lower number, and lower thresholds are always the safer', 'It misses no diabetic patient, and a miss is the costlier error', 'It has higher training accuracy than 6.8 does on the same sample', 'The baseline recommends it, since it is closer to the mean glucose'], answer: 1, why: 'Equal accuracy hides different error types. t = 6.0 makes one false alarm, t = 6.8 makes one missed case. The cost of each error decides.' } },

      { h: 'Three kinds of learning', md: `Learning problems are grouped by what the experience E contains.

**Supervised learning.** Every example comes with the answer you want to predict, called the **label** or **target**. If the target is a number (house price, length of stay, next month's revenue) the task is **regression**. If it is a category (fraud or not, diagnosis A, B or C) the task is **classification**. Most commercial and clinical ML is supervised, because organisations already record outcomes: whether a loan defaulted, whether a patient was readmitted.

**Unsupervised learning.** There are no labels, and the goal is to find structure. **Clustering** groups similar customers into segments. **Dimensionality reduction** compresses 20,000 gene-expression measurements into a handful of components you can plot. **Anomaly detection** flags transactions or sensor readings that look unlike the rest. Unsupervised results are harder to evaluate, because there is no answer key.

**Reinforcement learning.** An agent takes actions in an environment, receives rewards, and learns a **policy**, a rule for choosing actions that maximises long-run reward. Game-playing systems and some robotics and recommendation systems are built this way. It needs either a simulator or the freedom to experiment in the real world, which is why it is rare in medicine.

Two hybrids are worth knowing by name. **Semi-supervised** learning uses a few labelled examples plus many unlabelled ones, common when labels need an expensive expert such as a radiologist. **Self-supervised** learning creates labels from the data itself, for example hiding a word in a sentence and predicting it; this is how large language models are pre-trained.`,
        check: { q: 'A hospital has 50,000 ECG recordings, of which cardiologists have labelled 800. Which approach fits best?', options: ['Pure reinforcement learning', 'Semi-supervised learning', 'Clustering only, ignoring the labels', 'Regression on the recording length'], answer: 1, why: 'A small labelled set plus a large unlabelled set is exactly the semi-supervised setting.' } },

      { h: 'The formal picture: risk and generalisation', md: `Here is the same idea written precisely. You have n examples (x₁, y₁), …, (xₙ, yₙ).

- **xᵢ** is the feature vector of example i: for a patient, perhaps [age, glucose, BMI].
- **yᵢ** is its label.
- A **model** is a function f that maps features to a prediction, ŷ = f(x).
- The **hypothesis class** H is the set of models you allow, for example all threshold rules, all straight lines, or all trees of depth 4.
- A **loss function** ℓ(ŷ, y) says how bad a single prediction is. For classification, 0-1 loss is 1 if ŷ ≠ y and 0 otherwise. For regression, squared loss is (ŷ − y)².

Training minimises the **empirical risk**, the average loss on the training data:

R̂(f) = (1/n) Σᵢ ℓ(f(xᵢ), yᵢ)

Read it as: for each training example i, compute the loss of the model's prediction, add them up, divide by n. In the glucose example, R̂ for t = 6.0 was 1/8 = 0.125.

What you actually care about is the **true risk** R(f), the expected loss on new examples drawn from the same population. You cannot compute it, because you do not have the whole population. The difference R(f) − R̂(f) is the **generalisation gap**.

Two failure modes follow. If H is too simple (a straight line for a curved relationship) both risks are high: **underfitting**. If H is so flexible that it can pass through every training point, R̂ can reach zero while R stays high, because the model has memorised noise: **overfitting**. Choosing the right flexibility, and estimating R honestly, is most of the craft of machine learning. The honest estimate comes from data the model never saw, which brings us to splitting.`,
        check: { q: 'A model has empirical risk 0.00 and true risk 0.30. What is happening?', options: ['Underfitting: the model is too simple', 'Overfitting: it memorised the training set', 'The loss function is wrong for this task', 'The model is ideal, with zero training error'], answer: 1, why: 'A perfect training score combined with poor performance on new data is the definition of a large generalisation gap, that is, overfitting.' } },

      { h: 'Train, validation and test sets', md: `To estimate true risk you hold some data back. The standard scheme uses three parts.

1. **Training set** (often 60–80%): the algorithm fits its parameters here.
2. **Validation set** (often 10–20%): you compare models and tune settings such as tree depth here.
3. **Test set** (often 10–20%): you score the final chosen model once, at the end, and report that number.

Why three and not two? Every decision you make by looking at a score turns that data into training data. If you try 50 settings and keep the one with the best test score, the test score is now optimistic, because you selected it. The validation set absorbs that selection; the test set stays a clean estimate of the future. When data are scarce, **k-fold cross-validation** replaces the single validation set: the training data are cut into k parts and each part takes a turn as validation. You will use it from level 2 onwards.

~~~python
import numpy as np
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 5))
y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.8, size=1000) > 0).astype(int)

# 20% test, then 25% of the remainder as validation: 60/20/20 overall
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=0)
print(len(X_train), len(X_val), len(X_test))   # 600 200 200
~~~

The stratify argument keeps the class proportions the same in each part, which matters when positives are rare.

Random splitting is only correct when examples are independent. Three common cases break that assumption:

- **Repeated entities.** One patient may have ten admissions. If some land in training and some in test, the model can recognise the patient rather than learn the disease. Split by patient (scikit-learn's GroupShuffleSplit), not by row.
- **Time.** For forecasting demand or default, train on the past and test on a later period. A random split lets the model peek at the future.
- **Leakage through preprocessing.** Statistics such as the mean used for scaling must be computed on the training set only, then applied to validation and test.`,
        check: { q: 'You have 3 years of daily sales and want to forecast next month. Which split is right?', options: ['A random 80/20 split of all of the days in the whole dataset', 'Train on earlier dates; validate and test on recent ones', 'Use all of the data for both the training and the testing', 'Split by product name, alphabetically, into two equal halves'], answer: 1, why: 'The model will be used on the future, so evaluation must mimic that. A random split lets later days inform predictions of earlier ones.' } },

      { h: 'Baselines, and when not to use ML', md: `Before training anything, write down the score of the simplest possible approach. For classification it is "always predict the most common class"; for regression, "always predict the training mean" (or last week's value, for a forecast). scikit-learn packages these as DummyClassifier and DummyRegressor.

~~~python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

base = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
model = LogisticRegression().fit(X_train, y_train)
print('baseline', base.score(X_val, y_val), 'model', model.score(X_val, y_val))
~~~

The baseline tells you how hard the problem is. If 97% of loans are repaid, a 97% accurate model is worthless; a baseline makes that obvious immediately.

Machine learning is the wrong tool when an exact rule exists (tax calculations), when there are too few examples with reliable labels, when a mistake cannot be tolerated and cannot be caught by a human, or when nobody will act on the prediction. A churn model that no retention team uses produces no value however accurate it is.

Where it does fit, the pattern is the same across industries. In **medicine**: triage and early-warning scores, reading images (retinal scans, pathology slides), predicting no-shows so clinics can overbook sensibly. In **business**: credit scoring, fraud detection, demand forecasting, churn prediction, product recommendation, pricing. Each of these is a supervised problem with a clear T, P and E, a baseline, and a split that respects time or entities.`,
        check: { q: 'In a dataset, 95% of customers did not churn. A model scores 95.5% accuracy. What should you conclude first?', options: ['The model is excellent and is ready to deploy', 'It barely beats always saying "no churn"', 'Accuracy is too high to be real, so it is a bug', 'You need reinforcement learning for this task'], answer: 1, why: 'The majority baseline already scores 95%. Half a point above it may be noise and says nothing about catching churners.' } },
    ],
    caseStudy: { title: 'A churn model that was too good to be true', domain: 'business', md: `A subscription software company with about 40,000 business customers asks its data team to predict which accounts will cancel. Roughly 8% of accounts cancel in any given quarter, so the majority baseline ("nobody cancels") is 92% accurate.

The first draft of the task read "predict churn". The team rewrote it in T, P, E form: **T**: on the first day of each quarter, score every active account with the probability it cancels during that quarter. **P**: of the 1,000 highest-scored accounts, how many actually cancel (the retention team can call about 1,000 accounts a quarter). **E**: account snapshots taken on the first day of each of the previous 12 quarters, with the cancellation outcome attached.

A first model, trained on a random 80/20 split of rows, caught 720 cancellers among its top 1,000, against about 80 expected from random calling. The team was suspicious. Two problems turned up.

First, leakage. One feature was "number of support tickets tagged billing in the last 30 days", taken from a table that was refreshed nightly. For historical rows it had been computed at extraction time, not at the snapshot date, so it included the angry tickets customers send while cancelling. At the true prediction moment this information did not exist.

Second, the split. The same account appeared in up to 12 quarterly snapshots. Random splitting put an account's earlier quarters in training and later ones in test, so the model partly memorised accounts.

The team rebuilt the features "as of" each snapshot date, trained on quarters 1 to 9, validated on 10 and 11, and tested once on quarter 12. The honest result was 310 cancellers in the top 1,000: less dramatic, still almost four times better than random calling. A pilot in which the retention team contacted the top 1,000 accounts was then compared with a randomly chosen group of similar accounts that was not contacted, so the business could measure whether calls actually prevented cancellations, which is a different question from whether the model ranks well.

The lesson generalises: state T, P and E, check every feature against the prediction moment, and split the way the model will be used.` },
    mistakes: [
      'Starting with an algorithm instead of a task. Write T, P and E in one sentence first, including the prediction moment.',
      'Using features that are only known after the prediction moment (leakage). For every feature ask: would I have this value at the moment of prediction?',
      'Tuning on the test set. Use a validation set or cross-validation for every choice and touch the test set once.',
      'Splitting rows at random when the same patient or customer appears many times, or when the data are a time series. Split by group or by time.',
      'Reporting a score without a baseline. Always show the majority-class or mean prediction score next to the model.',
      'Fitting preprocessing (scaling, imputation) on all data before splitting. Fit it on training data only.',
    ],
    interview: [
      { q: 'How would you explain the difference between supervised and unsupervised learning to a product manager?', a: 'In supervised learning we have historical examples with the outcome we want to predict, such as past loans marked as repaid or defaulted, and the model learns to predict that outcome for new cases. In unsupervised learning there is no outcome column; we ask the data to reveal structure, such as natural customer segments. Supervised results can be scored against known answers, unsupervised results need human judgement or a downstream test.' },
      { q: 'What is data leakage? Give an example.', a: 'Leakage is when the training data contain information that will not be available when the model is used, so offline scores are inflated. Example: predicting sepsis using whether antibiotics were ordered, when antibiotics are ordered because sepsis was already suspected. Another is fitting a scaler on the full dataset before splitting. I prevent it by defining the prediction moment, building features as of that time, and fitting all preprocessing inside the training fold.' },
      { q: 'Why do we need a validation set if we already have a test set?', a: 'Every model or hyperparameter choice made by looking at a score fits the data used for that score. If we choose using the test set, the test score becomes optimistically biased and no longer estimates performance on new data. The validation set, or cross-validation, absorbs those choices, and the test set gives one unbiased final estimate.' },
      { q: 'Your model gets 99% accuracy on a fraud dataset. What do you check?', a: 'First the base rate: if fraud is 1% of transactions, always predicting legitimate scores 99%. Then precision and recall on the fraud class, the confusion matrix, and whether the split respects time, since fraud patterns drift. I would also check for leakage features such as chargeback flags that are set after the fact.' },
      { q: 'When would you advise against using machine learning?', a: 'When an exact rule exists, when there are too few reliable labels, when no one will act on the predictions, or when errors are unacceptable and cannot be reviewed by a person. A simple rule or a dashboard is cheaper to build, explain and maintain.' },
    ],
    keyPoints: [
      'Machine learning learns rules from examples with known answers, instead of having a person write the rules.',
      'Frame every problem as task, performance measure and experience, including the exact prediction moment.',
      'Supervised learning predicts a label (regression for numbers, classification for categories); unsupervised finds structure; reinforcement learns actions from rewards.',
      'Training minimises empirical risk; what matters is true risk on new data, and the gap between them is generalisation.',
      'Train, validation and test sets separate fitting, choosing and final reporting; split by group or time when examples are not independent.',
      'Always compare against a simple baseline before believing a model.',
    ],
    quiz: [
      { q: 'Predicting the number of days a patient will stay in hospital is…', options: ['Classification', 'Regression', 'Clustering', 'Reinforcement learning'], answer: 1, why: 'The target is a number, so it is a regression task.' },
      { q: 'In the glucose example, what was the training accuracy of the threshold t = 6.4?', options: ['0.625', '0.75', '0.875', '1.0'], answer: 1, why: 'It misses the patient at 6.4 and falsely flags 6.8: 6 of 8 correct.' },
      { q: 'A feature "discharge summary mentions readmission" is used to predict 30-day readmission at discharge. The problem is…', options: ['Underfitting, because one text feature is too weak', 'Leakage: the text may describe later events', 'Class imbalance, as few patients are readmitted', 'Too many features, since text adds many words'], answer: 1, why: 'If the text is written or amended after the outcome, the model sees the answer during training.' },
      { q: 'A patient has five visits in the dataset. To avoid optimistic test scores you should…', options: ['Split the rows randomly, as you usually would', 'Keep a patient\'s visits in one split', 'Delete four of the visits at random first', 'Put the repeated patients only in the test set'], answer: 1, why: 'Group splitting stops the model scoring well by recognising the patient.' },
      { q: 'Empirical risk is…', options: ['The expected loss on the whole population', 'The average loss on the training examples', 'The number of features', 'The test-set accuracy'], answer: 1, why: 'R̂(f) = (1/n) Σ ℓ(f(xᵢ), yᵢ) over training data.' },
      { q: 'You try 40 hyperparameter settings and pick the best by test score. The reported test score is likely…', options: ['Unbiased', 'Pessimistic', 'Optimistic', 'Exactly the true risk'], answer: 2, why: 'Selecting the maximum of 40 noisy scores favours lucky ones, so the chosen score overstates future performance.' },
      { q: 'Grouping shoppers by purchase behaviour with no outcome column is…', options: ['Supervised classification', 'Unsupervised clustering', 'Regression', 'Reinforcement learning'], answer: 1, why: 'No labels and the goal is groups: clustering.' },
    ],
    practice: { type: 'code',
      prompt: `You will build the three pieces of the lesson's worked example with numpy.

1. **split_indices(n, val_frac, test_frac, seed)**: create rng = np.random.default_rng(seed) and perm = rng.permutation(n). Let n_test = round(n * test_frac) and n_val = round(n * val_frac). Return (train_idx, val_idx, test_idx) where test_idx = perm[:n_test], val_idx is the next n_val entries and train_idx is the rest.
2. **majority_baseline(y)**: return the most common label in the integer array y. Break ties towards the smaller label.
3. **fit_threshold(x, y)**: for the rule "predict 1 if x > t", try every unique value of x as t and return the t with the highest training accuracy. Break ties towards the smaller t.

The tests use the eight glucose patients from the lesson and a larger synthetic dataset.`,
      starter: `import numpy as np

def split_indices(n, val_frac, test_frac, seed):
    pass

def majority_baseline(y):
    pass

def fit_threshold(x, y):
    pass
`,
      tests: `import numpy as np
tr, va, te = split_indices(100, 0.2, 0.1, 7)
assert len(tr) == 70 and len(va) == 20 and len(te) == 10
assert sorted(np.concatenate([tr, va, te]).tolist()) == list(range(100))
tr2, va2, te2 = split_indices(100, 0.2, 0.1, 7)
assert (te == te2).all() and (va == va2).all()
assert majority_baseline(np.array([0, 1, 1, 0])) == 0
assert majority_baseline(np.array([2, 2, 1])) == 2
x = np.array([5.1, 5.6, 6.0, 6.4, 6.8, 7.2, 7.9, 8.5]); y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
assert abs(fit_threshold(x, y) - 6.0) < 1e-9
rng = np.random.default_rng(1)
xs = rng.normal(size=2000); ys = (xs + rng.normal(scale=0.5, size=2000) > 0.3).astype(int)
tr, va, te = split_indices(2000, 0.2, 0.2, 0)
t = fit_threshold(xs[tr], ys[tr])
acc = ((xs[te] > t).astype(int) == ys[te]).mean()
base = (ys[te] == majority_baseline(ys[tr])).mean()
assert acc > base + 0.2, (acc, base)
print('All tests passed!')
` },
    reading: [
      { title: 'Machine Learning', by: 'Tom M. Mitchell (1997)', note: 'Chapter 1 contains the task, performance, experience definition used in this lesson.' },
      { title: 'An Introduction to Statistical Learning', by: 'James, Witten, Hastie and Tibshirani', note: 'Chapter 2 explains supervised versus unsupervised learning and the bias-variance trade-off with clear figures.' },
      { title: 'Leakage in data mining: formulation, detection, and avoidance', by: 'Kaufman, Rosset and Perlich (KDD 2011)', note: 'The standard reference on how leakage enters real projects.' },
    ],
  },

  'ml-1-2': {
    minutes: 55,
    objectives: [
      'Write the linear regression model in scalar and matrix form and explain every symbol',
      'Compute mean squared error and the least-squares line by hand for a small dataset',
      'Derive the normal equation and solve it with numpy',
      'Derive the gradient of the MSE loss and run gradient descent, choosing a stable learning rate',
      'Interpret fitted coefficients carefully and recognise when a linear fit misleads',
    ],
    prerequisites: ['ml-1-1'],
    visual: 'gd', visualAt: 3,
    sections: [
      { h: 'Fitting a line', md: `Linear regression is the first model most practitioners learn and one they keep using for the rest of their careers. It predicts a number as a weighted sum of the features plus a constant.

With one feature:

ŷ = w·x + b

- **x** is the input, for example a flat's floor area in m².
- **ŷ** ("y hat") is the model's prediction, for example the monthly rent.
- **w** is the **weight** or slope: how much ŷ changes when x increases by one unit.
- **b** is the **intercept** or bias: the prediction when x = 0.

If w = 12 and b = 100, a 50 m² flat is predicted at 12·50 + 100 = 700 per month, and every extra square metre adds 12.

With p features the model becomes ŷ = w₁x₁ + w₂x₂ + … + w_p x_p + b. To write this compactly, put a 1 in front of every feature vector, so x = [1, x₁, …, x_p], and collect the parameters in θ = [b, w₁, …, w_p]. Then ŷ = θᵀx, the dot product of the two vectors. For all n examples at once, stack the feature vectors as the rows of an n × (p+1) matrix **X** (the **design matrix**), and the n predictions are the vector ŷ = Xθ.

"Linear" means linear in the parameters θ, not necessarily in the original inputs. You can include x², log(income) or an interaction such as age × smoker as extra columns and the model is still linear regression, still solved with the same mathematics. That flexibility is why the model remains useful long after you learn fancier ones.`,
        check: { q: 'Which model is still linear regression?', options: ['ŷ = w₁x + w₂x² + b', 'ŷ = w₁ · sin(w₂ x)', 'ŷ = e^(w x)', 'ŷ = x^w'], answer: 0, why: 'The prediction is a weighted sum of the columns x and x², so it is linear in the parameters. The other three put a parameter inside a non-linear function.' } },

      { h: 'Measuring error by hand', md: `To pick w and b we need one number that says how wrong a line is. The usual choice is the **mean squared error**:

MSE = (1/n) Σᵢ (yᵢ − ŷᵢ)²

- **n** is the number of examples.
- **yᵢ** is the true value of example i, **ŷᵢ** the prediction.
- **yᵢ − ŷᵢ** is the **residual**, the vertical gap between point and line.
- Squaring makes every residual positive and penalises a residual of 4 sixteen times as much as a residual of 1.

Take three points: (1, 2), (2, 3), (3, 5). For one feature, the line that minimises MSE has a closed form:

w = Σ(xᵢ − x̄)(yᵢ − ȳ) / Σ(xᵢ − x̄)²,   b = ȳ − w·x̄

where x̄ and ȳ are the means. Work it through.

- x̄ = (1 + 2 + 3)/3 = 2 and ȳ = (2 + 3 + 5)/3 = 10/3 ≈ 3.333.
- Deviations of x: −1, 0, 1. Deviations of y: −1.333, −0.333, 1.667.
- Numerator: (−1)(−1.333) + 0 + (1)(1.667) = 3. Denominator: 1 + 0 + 1 = 2.
- w = 3/2 = 1.5 and b = 3.333 − 1.5·2 = 0.333.

Predictions: 1.833, 3.333, 4.833. Residuals: 0.167, −0.333, 0.167. Squared: 0.0278, 0.1111, 0.0278, which sum to 0.1667, so MSE = 0.0556. Notice the residuals sum to zero; with an intercept in the model that is always true of the least-squares line.

You will often see **RMSE**, the square root of MSE (here 0.236), because it is in the same units as y.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M80 260H580M80 260V20"/><text x="590" y="264" fill="currentColor" stroke="none">x</text><text x="72" y="16" fill="currentColor" stroke="none">y</text><g fill="currentColor" stroke="none"><text x="196" y="278">1</text><text x="316" y="278">2</text><text x="436" y="278">3</text><text x="60" y="184">2</text><text x="60" y="144">3</text><text x="60" y="64">5</text></g><path d="M200 256V264M320 256V264M440 256V264M76 180H84M76 140H84M76 60H84"/><path d="M140 216.7L500 36.7" stroke="var(--fig-accent)" stroke-width="2.5"/><path d="M200 180V186.7M320 140V126.7M440 60V66.7" stroke="var(--fig-accent-2)" stroke-width="2.5"/><circle cx="200" cy="180" r="5" fill="currentColor"/><circle cx="320" cy="140" r="5" fill="currentColor"/><circle cx="440" cy="60" r="5" fill="currentColor"/><text x="460" y="30" fill="currentColor" stroke="none">ŷ = 1.5x + 0.333</text><text x="340" y="150" fill="currentColor" stroke="none">residual −0.333</text><text x="214" y="200" fill="currentColor" stroke="none">+0.167</text></svg>', caption: 'The least-squares line through (1, 2), (2, 3) and (3, 5). The short vertical segments are the residuals; least squares minimises the sum of their squares.' },
        check: { q: 'True values [3, 5], predictions [2, 7]. What is the MSE?', options: ['1.5', '2.5', '5', '3'], answer: 1, why: 'Residuals 1 and −2, squared 1 and 4, mean (1 + 4)/2 = 2.5.' } },

      { h: 'The normal equation', md: `The one-feature formula is a special case of a general result. Write the sum of squared errors in matrix form:

L(θ) = (y − Xθ)ᵀ(y − Xθ)

Here y is the n-vector of targets, X the design matrix and Xθ the vector of predictions, so y − Xθ is the vector of residuals and multiplying it by its own transpose sums their squares. (Dividing by n to get MSE does not change where the minimum is.)

Expand the product:

L(θ) = yᵀy − 2θᵀXᵀy + θᵀXᵀXθ

The middle terms combine because θᵀXᵀy and yᵀXθ are the same scalar. Now take the gradient with respect to θ, using two standard rules: the gradient of θᵀa is a, and the gradient of θᵀAθ is 2Aθ when A is symmetric (XᵀX is symmetric).

∇L(θ) = −2Xᵀy + 2XᵀXθ

At the minimum the gradient is zero, which gives the **normal equation**:

XᵀX θ = Xᵀy,  so  θ = (XᵀX)⁻¹ Xᵀy

The name comes from geometry: at the solution the residual vector is perpendicular ("normal") to every column of X, because Xᵀ(y − Xθ) = 0. Because XᵀX is positive semi-definite the loss is a convex bowl, so this stationary point is the global minimum.

Check it on our three points. X has rows [1, 1], [1, 2], [1, 3].

- XᵀX = [[3, 6], [6, 14]]: 3 is n, 6 is Σx, 14 is Σx².
- Xᵀy = [10, 23]: 10 is Σy, 23 is Σxy = 2 + 6 + 15.
- det(XᵀX) = 3·14 − 6·6 = 6, so (XᵀX)⁻¹ = (1/6)[[14, −6], [−6, 3]].
- θ = (1/6)[14·10 − 6·23, −6·10 + 3·23] = (1/6)[2, 9] = [0.333, 1.5].

Same answer as before: b = 0.333, w = 1.5.

Two practical notes. If two columns are perfectly collinear (say, height in cm and height in inches), XᵀX is singular and has no inverse; nearly collinear columns make the solution numerically unstable. And solving costs roughly O(p³) in the number of features, fine for hundreds of features, painful for hundreds of thousands. In code, never form the inverse explicitly: use np.linalg.solve or np.linalg.lstsq, which are faster and more accurate.`,
        check: { q: 'Why is XᵀX not invertible when a dataset contains both "price in dollars" and "price in cents"?', options: ['Prices are too large, so the matrix overflows', 'One column is 100× the other: they are dependent', 'The intercept is missing, so the system is singular', 'The targets are not normal, so XᵀX has no inverse'], answer: 1, why: 'Linearly dependent columns make XᵀX singular. Infinitely many θ give the same predictions, so there is no unique solution.' } },

      { h: 'Gradient descent', md: `The normal equation solves linear regression in one shot. Most other models, including logistic regression and neural networks, have no such formula. They are trained with **gradient descent**, and linear regression is the cleanest place to see how it works.

Picture the MSE as a bowl-shaped surface over the (w, b) plane. You stand somewhere on it. The **gradient** points in the direction of steepest increase, so you step the opposite way, then repeat:

θ ← θ − η · ∇L(θ)

- **θ** is the current parameter vector.
- **∇L(θ)** is the gradient of the loss at that point.
- **η** (eta) is the **learning rate**, the step size.

For MSE with one feature, differentiate L = (1/n) Σ (yᵢ − w xᵢ − b)². By the chain rule, the derivative of the square is 2(yᵢ − ŷᵢ) times the derivative of the inside, which is −xᵢ for w and −1 for b:

∂L/∂w = −(2/n) Σ xᵢ (yᵢ − ŷᵢ),   ∂L/∂b = −(2/n) Σ (yᵢ − ŷᵢ)

In matrix form for any number of features: ∇L(θ) = −(2/n) Xᵀ(y − Xθ). Compare with the normal equation: setting this to zero gives exactly XᵀXθ = Xᵀy.

One step by hand, on the three points, starting at w = 0, b = 0 with η = 0.1:

- All predictions are 0, so residuals are 2, 3, 5 and MSE = (4 + 9 + 25)/3 = 12.667.
- Σ xᵢ eᵢ = 1·2 + 2·3 + 3·5 = 23, so ∂L/∂w = −(2/3)·23 = −15.333.
- Σ eᵢ = 10, so ∂L/∂b = −(2/3)·10 = −6.667.
- New w = 0 − 0.1·(−15.333) = 1.533. New b = 0 − 0.1·(−6.667) = 0.667.
- New predictions 2.2, 3.733, 5.267; residuals −0.2, −0.733, −0.267; MSE = 0.216.

One step took the loss from 12.667 to 0.216. Progress then slows: after 200 steps the parameters are about (1.499, 0.335) and after 1,000 they match the exact solution (1.5, 0.333) to three decimals.`,
        check: { q: 'At the current parameters ∂L/∂w = +4. Gradient descent will…', options: ['Increase w', 'Decrease w', 'Leave w unchanged', 'Set w to 4'], answer: 1, why: 'A positive derivative means the loss rises as w rises, so the update w − η·4 moves w down.' } },

      { h: 'Learning rate, scaling and batch size', md: `The learning rate is the setting you will tune most. Drag it in the visual and you will see three regimes:

- **Too small**: every step is safe but tiny; training crawls.
- **About right**: the loss falls quickly and settles.
- **Too large**: each step overshoots the bottom of the bowl, lands higher on the other side, and the loss grows without limit.

For MSE there is an exact boundary. The curvature of the bowl is described by the matrix (2/n)XᵀX. Gradient descent with a fixed step converges only if η is smaller than 2 divided by its largest eigenvalue. For our three points the eigenvalues are 11.09 and 0.24, so the limit is 2/11.09 ≈ 0.18. With η = 0.17 the fit converges; with η = 0.19 the parameters explode to around 10⁹ within 200 steps.

The ratio of the two eigenvalues, about 46 here, explains the slowness after the first step: the bowl is a long narrow valley, steep across and nearly flat along. A learning rate small enough for the steep direction makes slow progress along the flat one. **Standardising features** (subtract the mean, divide by the standard deviation) makes the bowl rounder, often dramatically so when features are on different scales such as age in years and income in dollars. It is the single most effective fix for slow gradient descent.

How much data to use per step:

- **Batch gradient descent** computes the gradient on all n examples. Exact but expensive on big data.
- **Stochastic gradient descent (SGD)** uses one random example per step. Cheap and noisy; the noise can help escape poor regions in non-convex models.
- **Mini-batch** uses 32 to a few hundred examples. This is the default for deep learning because it uses vectorised hardware well.

One pass over the data is an **epoch**. With SGD or mini-batches, the learning rate is usually reduced over time so that the noisy steps settle down.`,
        check: { q: 'Your training loss rises every epoch and soon becomes NaN. What is the most likely first fix?', options: ['Increase the learning rate so it escapes', 'Lower the learning rate, standardise X', 'Add more epochs so the loss can recover', 'Remove the intercept from the model'], answer: 1, why: 'Rising loss means the steps overshoot. Smaller steps and better-conditioned features fix it.' } },

      { h: 'Linear regression in code', md: `The same model three ways: the normal equation, hand-written gradient descent, and scikit-learn.

~~~python
import numpy as np
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
n = 500
X = rng.normal(size=(n, 3))
y = 4.0 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(scale=0.3, size=n)

# 1. Normal equation (solve, never invert)
Xb = np.column_stack([np.ones(n), X])
theta = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)
print(theta.round(2))                      # about [4.0, 2.0, -1.0, 0.5]

# 2. Batch gradient descent
th = np.zeros(4)
for epoch in range(500):
    grad = -2 / n * Xb.T @ (y - Xb @ th)
    th -= 0.1 * grad
print(th.round(2))

# 3. scikit-learn
lr = LinearRegression().fit(X, y)
print(lr.intercept_.round(2), lr.coef_.round(2))
sgd = make_pipeline(StandardScaler(), SGDRegressor(max_iter=1000, random_state=0)).fit(X, y)
~~~

LinearRegression uses a least-squares solver, not gradient descent. SGDRegressor is the gradient-based version you would reach for when the data do not fit in memory; note that it sits behind a StandardScaler in a pipeline, so the scaling is learned on training data only.

For evaluation you will use **R²** (coefficient of determination), 1 − SSE/SST, where SST = Σ(yᵢ − ȳ)² is the error of always predicting the mean. On our three points SST = 1.778 + 0.111 + 2.778 = 4.667, so R² = 1 − 0.1667/4.667 = 0.964: the line explains about 96% of the variance around the mean. R² = 0 means no better than predicting the mean; on test data it can even be negative.`,
        check: { q: 'On a test set, a regression model has R² = −0.2. This means…', options: ['It explains 20% of the variance in the test answers', 'It does worse than predicting the test answers\' mean', 'The code has a bug, because R² can never be negative', 'It is overfitting less than a model with R² of 0.2'], answer: 1, why: 'R² on a test set compares the model with always predicting the mean of that test set (scikit-learn\'s r2_score). Below zero, its squared error exceeds that constant prediction.' } },

      { h: 'Reading coefficients without fooling yourself', md: `A fitted weight w_j says: holding all other features fixed, a one-unit increase in feature j changes the prediction by w_j. That sentence has three traps.

**Units.** A weight of 0.002 on income in dollars and 2.0 on age in years cannot be compared directly. Standardise first if you want to compare magnitudes, and say so.

**Holding others fixed.** If two features are strongly correlated, such as weight and BMI, the model splits the effect between them unstably. Each weight can swing wildly or flip sign between samples while predictions barely change. This is **multicollinearity**; regularisation (ridge, level 2) is the usual fix.

**Association, not causation.** A regression of hospital mortality on "admitted to intensive care" will show a positive weight. Intensive care does not cause death; sicker patients are sent there. Causal claims need study design or causal-inference methods, not a bigger regression.

Other failure modes to check with a residual plot (residuals against predictions):

- **Curvature** in the residuals means the relationship is not linear; add transformed features or use a non-linear model.
- **A funnel shape** (residuals spreading as predictions grow) means errors are larger for larger values; modelling log(y) often helps, for prices and costs especially.
- **Outliers** pull a squared-error fit strongly, because their squared residual dominates. Investigate them before deleting; consider absolute or Huber loss.
- **Extrapolation**: a line fitted on flats of 30–120 m² has no evidence about a 400 m² penthouse.

Despite these traps, linear regression is everywhere: demand and revenue forecasting baselines, pricing models, estimating dose-response relationships in clinical research, and as the last layer of most neural networks.`,
        check: { q: 'In a model with both "weight" and "BMI", the weight coefficient flips from positive to negative between two bootstrap samples. The likely reason is…', options: ['A bug in numpy\'s solver', 'Multicollinearity with BMI', 'A learning rate set too high', 'Too few epochs of training'], answer: 1, why: 'Strongly correlated features make individual weights unstable even when the combined prediction is stable.' } },
    ],
    caseStudy: { title: 'How much is a dollar of advertising worth?', domain: 'business', md: `A regional home-goods retailer has 104 weeks of data: weekly revenue and weekly spending on online advertising, both in thousands of dollars. Ad spend ranged from 5 to 60 per week. The marketing director asks a simple question: what does an extra thousand dollars of advertising bring in?

The analyst fits ŷ = w·spend + b and obtains b = 120 and w = 2.6, with R² = 0.48 on the last 26 weeks held out. Read literally, each extra 1,000 dollars of spend comes with 2,600 dollars of revenue, a ratio of 2.6.

Before reporting it, the analyst plots residuals against time and sees large positive residuals every December and in the weeks of two big sales events. The company also spends most on advertising in exactly those weeks. Part of the 2.6 is therefore the holiday effect wearing an advertising costume.

The analyst adds two columns: an indicator for the six weeks before Christmas and an indicator for sale weeks. The model is still linear regression; it simply has three features. The spend coefficient drops to 1.4, the holiday coefficient is 95 (thousand dollars per week), and held-out R² rises to 0.71. With a gross margin of 40%, each extra 1,000 dollars of spend returns about 1,400 × 0.4 = 560 dollars of margin, which does not pay for itself. The first model would have recommended spending more; the second suggests the opposite.

Two more cautions went into the report. First, the data only cover spend between 5 and 60, so nothing can be said about doubling the budget to 120; returns to advertising usually flatten, and a straight line cannot show that. Second, even the improved model shows association. Spend was not set at random, so other unrecorded drivers could still bias the coefficient. The analyst recommended a controlled test: alternate high and low spend in matched regions for eight weeks, which gives a causal estimate that the regression alone cannot.

The model was useful precisely because it was simple enough to question: each coefficient could be read, challenged and checked against business knowledge.` },
    mistakes: [
      'Interpreting a coefficient as causal. Regression measures association given the included features; confounders can create or hide effects.',
      'Running gradient descent on unscaled features and blaming the algorithm for slow progress. Standardise first, fitting the scaler on training data only.',
      'Computing (XᵀX)⁻¹ explicitly. Use np.linalg.solve or lstsq, which are faster and numerically safer.',
      'Comparing raw coefficients across features with different units. Standardise or report effects for meaningful changes (per 10 years, per 1,000 dollars).',
      'Trusting a fit without a residual plot. Curvature, funnels and outliers all hide behind a decent R².',
      'Extrapolating far beyond the range of the training data.',
    ],
    interview: [
      { q: 'Derive the closed-form solution of ordinary least squares.', a: 'Write the loss as L(θ) = (y − Xθ)ᵀ(y − Xθ) = yᵀy − 2θᵀXᵀy + θᵀXᵀXθ. The gradient is −2Xᵀy + 2XᵀXθ. Setting it to zero gives the normal equation XᵀXθ = Xᵀy, so θ = (XᵀX)⁻¹Xᵀy when XᵀX is invertible. The loss is convex because XᵀX is positive semi-definite, so this is the global minimum. In practice I solve the system rather than invert.' },
      { q: 'When would you use gradient descent instead of the normal equation for linear regression?', a: 'When the number of features is very large, since the direct solve scales roughly cubically in p; when the data do not fit in memory and must be streamed in mini-batches; or when the model is part of a larger system trained by gradient methods. For small and medium p in memory, a direct least-squares solver is simpler and exact.' },
      { q: 'Your gradient descent loss is oscillating and growing. What do you do?', a: 'The learning rate is too large for the curvature of the loss. I lower it, typically by a factor of 3 to 10, and standardise the features so the curvature is similar in every direction. I also check the gradient code against a numerical gradient on a tiny example.' },
      { q: 'What assumptions does linear regression make, and which ones matter for prediction?', a: 'The classical assumptions are a linear relationship, independent errors, constant error variance and, for exact inference, normally distributed errors. For pure prediction the linearity in the chosen features and independence between train and test matter most. Constant variance and normality matter mainly for confidence intervals and p-values.' },
      { q: 'What does R² measure and what are its limits?', a: 'R² = 1 − SSE/SST, the fraction of the variance around the mean explained by the model. It does not tell you whether errors are acceptable in business units, it always rises when you add features on training data, and it can be negative on test data. I report RMSE or MAE in real units alongside it.' },
    ],
    keyPoints: [
      'Linear regression predicts ŷ = θᵀx; it is linear in the parameters, so transformed features are allowed.',
      'Least squares minimises the mean squared error, the average squared residual.',
      'The normal equation XᵀXθ = Xᵀy comes from setting the gradient of the squared error to zero; solve it, do not invert.',
      'Gradient descent steps against ∇L(θ) = −(2/n)Xᵀ(y − Xθ), scaled by the learning rate η.',
      'Too large an η diverges; standardising features makes the loss bowl rounder and training faster.',
      'Coefficients describe association with other features held fixed, not causation; check residual plots.',
    ],
    quiz: [
      { q: 'For points (1, 2), (2, 3), (3, 5), what is XᵀX with an intercept column?', options: ['[[3, 6], [6, 14]]', '[[3, 10], [10, 23]]', '[[6, 14], [14, 36]]', '[[1, 2], [2, 3]]'], answer: 0, why: 'Entries are n = 3, Σx = 6 and Σx² = 1 + 4 + 9 = 14.' },
      { q: 'At the least-squares solution, the residual vector is…', options: ['Zero in every single entry', 'Orthogonal to every column of X', 'Parallel to the target vector y', 'Equal to the vector of predictions'], answer: 1, why: 'The normal equation Xᵀ(y − Xθ) = 0 says each column of X has zero dot product with the residuals.' },
      { q: 'In the worked gradient step from (0, 0) with η = 0.1, the new intercept b was…', options: ['0.333', '0.667', '1.533', '6.667'], answer: 1, why: '∂L/∂b = −(2/3)·10 = −6.667, so b = 0 − 0.1·(−6.667) = 0.667.' },
      { q: 'Why does standardising features usually speed up gradient descent?', options: ['It reduces the number of examples that each step has to use', 'It evens out the curvature, so one learning rate suits all', 'It removes the intercept, which was slowing the descent down', 'It moves the minimum of the loss to zero, so it is found faster'], answer: 1, why: 'Unequal feature scales create a narrow valley; a single step size is then too big in one direction and too small in another.' },
      { q: 'A squared-error loss is especially sensitive to…', options: ['Large outliers in y', 'The number of features', 'Feature names', 'The random seed'], answer: 0, why: 'A residual of 10 contributes 100 to the sum, so a few outliers can dominate the fit.' },
      { q: 'Mini-batch gradient descent computes each step using…', options: ['All of the training examples', 'A single example at a time', 'A small random subset of examples', 'Only the examples in the test set'], answer: 2, why: 'It trades the exactness of batch GD against the speed of SGD.' },
      { q: 'A model adds 2.6 revenue per unit of ad spend, but spend is highest in holiday weeks. Adding a holiday feature will most likely…', options: ['Leave the spend coefficient unchanged, since spend is still in', 'Shrink the spend coefficient: some of it was holiday effect', 'Make R² fall on the training data, since a feature was added', 'Make the model non-linear, because holidays are yes/no values'], answer: 1, why: 'Holiday is a confounder correlated with spend; controlling for it removes the part of the effect it explained.' },
    ],
    practice: { type: 'code',
      prompt: `Implement linear regression twice with numpy, then check you agree with scikit-learn.

1. **add_intercept(X)**: return X with a column of ones in front (shape n × (p+1)).
2. **fit_normal(X, y)**: return θ = [b, w₁, …, w_p] by solving the normal equation with np.linalg.solve (do not call np.linalg.inv).
3. **fit_gd(X, y, lr, epochs)**: batch gradient descent on MSE starting from θ = 0. Each epoch, compute the gradient −(2/n)Xᵀ(y − Xθ) on the intercept-augmented X and update θ. Return (theta, history) where history is a list of the MSE **before** each update (so len(history) == epochs).

The tests use the three points from the lesson and a synthetic dataset with three standardised features.`,
      starter: `import numpy as np

def add_intercept(X):
    pass

def fit_normal(X, y):
    pass

def fit_gd(X, y, lr=0.1, epochs=1000):
    pass
`,
      tests: `import numpy as np
from sklearn.linear_model import LinearRegression
X3 = np.array([[1.0], [2.0], [3.0]]); y3 = np.array([2.0, 3.0, 5.0])
assert add_intercept(X3).shape == (3, 2) and (add_intercept(X3)[:, 0] == 1).all()
th = fit_normal(X3, y3)
assert np.allclose(th, [1/3, 1.5]), th
th1, h1 = fit_gd(X3, y3, lr=0.1, epochs=1)
assert np.allclose(th1, [2/3, 23/15]), th1
assert abs(h1[0] - 38/3) < 1e-9
rng = np.random.default_rng(3)
X = rng.normal(size=(400, 3)); y = 4 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(scale=0.3, size=400)
th = fit_normal(X, y)
sk = LinearRegression().fit(X, y)
assert np.allclose(th, np.r_[sk.intercept_, sk.coef_], atol=1e-8)
thg, hist = fit_gd(X, y, lr=0.1, epochs=2000)
assert len(hist) == 2000
assert np.allclose(thg, th, atol=1e-4), (thg, th)
assert all(a >= b - 1e-12 for a, b in zip(hist, hist[1:]))
print('All tests passed!')
` },
    reading: [
      { title: 'An Introduction to Statistical Learning', by: 'James, Witten, Hastie and Tibshirani', note: 'Chapter 3 covers linear regression, interpretation of coefficients, collinearity and residual diagnostics.' },
      { title: 'The Elements of Statistical Learning', by: 'Hastie, Tibshirani and Friedman', note: 'Section 3.2 gives the least-squares derivation and its geometric interpretation as a projection.' },
      { title: 'Deep Learning', by: 'Goodfellow, Bengio and Courville', note: 'Chapter 4 explains gradient-based optimisation and the role of curvature and conditioning.' },
    ],
  },

  'ml-1-3': {
    minutes: 55,
    objectives: [
      'Explain how a decision tree makes a prediction and how it is grown greedily, split by split',
      'Compute Gini impurity, entropy and information gain by hand and use them to rank candidate splits',
      'Explain when Gini and entropy disagree and why it rarely matters',
      'Grow regression trees by variance reduction',
      'Control overfitting with depth limits, leaf sizes and cost-complexity pruning in scikit-learn',
    ],
    prerequisites: ['ml-1-1'],
    visual: 'tree', visualAt: 5,
    sections: [
      { h: 'Twenty questions with data', md: `A **decision tree** predicts by asking a short sequence of yes/no questions about the features. "Is systolic blood pressure above 160?" If yes, "Is age above 70?" If no, "Is the patient a smoker?" Each question sends the example left or right until it reaches a **leaf**, and the leaf holds the prediction.

The vocabulary is borrowed from botany, upside down:

- The **root** is the first question, asked of every example.
- An **internal node** holds a question of the form "is feature j ≤ t?", called a **split**.
- A **leaf** holds the answer: for classification, the majority class among the training examples that reached it (and their class proportions, which serve as a probability); for regression, their mean.
- The **depth** of a tree is the length of its longest root-to-leaf path.

Trees have a special place in medicine and business because a person can read them. The path to a leaf is an explanation: "flagged high risk because blood pressure is above 160 and age is above 70". Clinical scoring rules and credit policies were drawn as decision trees long before machine learning, and a shallow learned tree can be checked by a domain expert line by line.

Trees also handle mixed data with little preparation. A split only asks whether a value is above or below a threshold, so rescaling a feature (metres to centimetres, or taking a logarithm) leaves the tree unchanged. No standardisation is needed, which removes a whole class of preprocessing bugs.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="a13" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="190" y="20" width="260" height="70" rx="8" fill="var(--fig-soft)"/><text x="320" y="44" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Systolic BP &gt; 160?</text><text x="320" y="62" text-anchor="middle" fill="currentColor" stroke="none">10 patients: 5 sick, 5 healthy</text><text x="320" y="80" text-anchor="middle" fill="currentColor" stroke="none">Gini 0.500, entropy 1.000</text><path d="M260 90L170 178" marker-end="url(#a13)"/><path d="M380 90L470 178" marker-end="url(#a13)"/><text x="190" y="140" fill="currentColor" stroke="none">yes</text><text x="430" y="140" fill="currentColor" stroke="none">no</text><rect x="50" y="180" width="240" height="80" rx="8" fill="var(--fig-accent)" fill-opacity="0.25"/><text x="170" y="204" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Leaf: predict sick</text><text x="170" y="224" text-anchor="middle" fill="currentColor" stroke="none">3 sick, 0 healthy</text><text x="170" y="244" text-anchor="middle" fill="currentColor" stroke="none">Gini 0.000, entropy 0.000</text><rect x="350" y="180" width="240" height="80" rx="8" fill="var(--fig-accent-2)" fill-opacity="0.25"/><text x="470" y="204" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Leaf: predict healthy</text><text x="470" y="224" text-anchor="middle" fill="currentColor" stroke="none">2 sick, 5 healthy</text><text x="470" y="244" text-anchor="middle" fill="currentColor" stroke="none">Gini 0.408, entropy 0.863</text><text x="320" y="288" text-anchor="middle" fill="currentColor" stroke="none">Weighted Gini 0.286 (decrease 0.214); weighted entropy 0.604 (gain 0.396)</text></svg>', caption: 'A one-split tree (a stump) for the worked example. The root holds all ten patients; each child holds the patients who answered yes or no, with its impurity.' },
        check: { q: 'You convert a feature from kilograms to pounds and retrain a decision tree on the same data. The predictions…', options: ['Change completely', 'Stay the same, only the threshold values change', 'Become probabilities', 'Need standardisation first'], answer: 1, why: 'A threshold split depends only on the ordering of values, which a positive rescaling preserves.' } },

      { h: 'How a tree is grown', md: `No practical algorithm finds the best possible tree; that problem is computationally intractable for realistic sizes. Instead, the standard algorithm, **CART** (classification and regression trees), grows the tree **greedily**, one split at a time:

1. Start with all training examples in the root.
2. For every feature j, sort the examples by that feature. Every gap between two consecutive distinct values gives a candidate threshold; scikit-learn uses the midpoint between them.
3. For each candidate (j, t), send examples with xⱼ ≤ t left and the rest right, and score the split by how **pure** the two children are.
4. Keep the best-scoring split. Apply the same procedure to each child, recursively.
5. Stop when a node is pure, when it has too few examples, or when a depth limit is reached. That node becomes a leaf.

With n examples and p features, step 2 creates at most p(n − 1) candidates per node, and after sorting each can be scored in constant time by moving one example at a time from right to left. That is why trees train quickly even on large tables.

Greedy means short-sighted. The best first split is chosen without asking whether a slightly worse first split would allow much better splits below it. The classic failure is XOR: if the label is 1 when exactly one of two features is high, no single split on either feature improves purity, so a greedy tree can stall at the root even though a depth-2 tree would be perfect. In practice greedy growth works well, and ensembles (next lesson) smooth over its mistakes.

"Purity" needs a number. The next section gives the two standard ones.`,
        check: { q: 'A feature has the sorted distinct values 2, 5 and 9. Which thresholds does scikit-learn try?', options: ['2, 5 and 9', '3.5 and 7', 'Only the median, 5', 'Every integer from 2 to 9'], answer: 1, why: 'Candidates sit at the midpoints between consecutive distinct values: (2+5)/2 = 3.5 and (5+9)/2 = 7.' } },

      { h: 'Gini impurity and entropy', md: `Let a node contain examples from K classes, and let pₖ be the fraction of the node's examples in class k (so the pₖ sum to 1).

**Gini impurity**:

G = 1 − Σₖ pₖ²

Interpretation: pick two examples from the node at random, with replacement. G is the probability that they belong to different classes. A pure node has one pₖ = 1, so G = 0. For two classes the maximum is at a 50/50 mix: 1 − (0.25 + 0.25) = 0.5.

**Entropy**:

H = − Σₖ pₖ log₂ pₖ   (with 0 · log₂ 0 taken as 0)

Interpretation, from information theory: the average number of yes/no questions (bits) needed to identify the class of a random example from the node. A pure node needs zero questions, H = 0. A 50/50 two-class node needs one bit, H = 1.

To score a split of a node with n examples into a left child with n_L and a right child with n_R, take the **size-weighted average** impurity of the children:

I_split = (n_L/n) · I(left) + (n_R/n) · I(right)

and the **decrease in impurity** is I(parent) − I_split. With entropy, that decrease is called **information gain**. The tree picks the split with the largest decrease, which is the same as the smallest weighted child impurity.

Weighting by size matters. Without it, a split that peels off a single pure example would look perfect on one side, even though it does almost nothing for the other n − 1 examples.

For two classes with proportion p in one class, Gini is 2p(1 − p), a parabola, and entropy is a slightly fatter curve with the same zeros and the same peak position. Scaled to the same maximum, the two are close everywhere, which is why they usually choose the same splits.`,
        check: { q: 'A node has 8 positives and 2 negatives. What is its Gini impurity?', options: ['0.20', '0.32', '0.50', '0.72'], answer: 1, why: '1 − (0.8² + 0.2²) = 1 − (0.64 + 0.04) = 0.32.' } },

      { h: 'Gini versus entropy, worked by hand', md: `Ten patients, 5 sick and 5 healthy. Parent impurity: Gini 0.5, entropy 1.0. Two candidate splits:

**Split A, "smoker?"**: yes → 4 sick, 1 healthy (5 patients); no → 1 sick, 4 healthy (5 patients).

- Gini of each child: 1 − (0.8² + 0.2²) = 0.32. Weighted: 0.5·0.32 + 0.5·0.32 = 0.320. Decrease: 0.5 − 0.32 = **0.180**.
- Entropy of each child: −(0.8 log₂ 0.8 + 0.2 log₂ 0.2) = 0.8·0.322 + 0.2·2.322 = 0.722. Weighted: 0.722. Information gain: 1 − 0.722 = **0.278**.

**Split B, "systolic BP > 160?"**: yes → 3 sick, 0 healthy (3 patients); no → 2 sick, 5 healthy (7 patients).

- Gini: left 0. Right 1 − ((2/7)² + (5/7)²) = 1 − 29/49 = 20/49 = 0.408. Weighted: 0.3·0 + 0.7·0.408 = 0.286. Decrease: **0.214**.
- Entropy: left 0. Right −(2/7 log₂ 2/7 + 5/7 log₂ 5/7) = 0.286·1.807 + 0.714·0.485 = 0.863. Weighted: 0.7·0.863 = 0.604. Gain: **0.396**.

Both criteria prefer split B: it creates a perfectly pure group of three, and both reward that.

They do not always agree. Take a parent with 10 sick and 10 healthy (Gini 0.5, entropy 1.0):

- **Split C**: (1 sick, 5 healthy) and (9 sick, 5 healthy). Gini of the children 0.278 and 0.459; weighted (6·0.278 + 14·0.459)/20 = **0.405**. Entropy 0.650 and 0.940; weighted **0.853**.
- **Split D**: (0 sick, 3 healthy) and (10 sick, 7 healthy). Gini 0 and 0.484; weighted 0.85·0.484 = **0.412**. Entropy 0 and 0.977; weighted 0.85·0.977 = **0.831**.

Gini prefers C (0.405 < 0.412); entropy prefers D (0.831 < 0.853). Entropy rewards carving off a small pure group a little more strongly, because −p log p rises more steeply near p = 0 than p². The differences here are in the second decimal place, and that is typical: in practice the choice of criterion changes accuracy far less than depth and leaf-size settings do. Gini is scikit-learn's default and slightly cheaper (no logarithm); treat the criterion as a minor hyperparameter.`,
        check: { q: 'A split produces children (4 sick, 0 healthy) and (1 sick, 5 healthy) from a 5/5 parent. What is the weighted Gini?', options: ['0.167', '0.278', '0.320', '0.400'], answer: 0, why: 'Left is pure (0). Right: 1 − (1/36 + 25/36) = 10/36 = 0.278, weighted by 6/10 gives 0.167.' } },

      { h: 'Regression trees', md: `For a numeric target the same machinery works with a different impurity: the **variance** (equivalently, the MSE around the node mean). Each leaf predicts the mean of its training targets, and a split is scored by the size-weighted MSE of the children.

Example: x = [1, 2, 3, 4], y = [10, 12, 30, 32].

- Root mean 21. MSE = ((−11)² + (−9)² + 9² + 11²)/4 = (121 + 81 + 81 + 121)/4 = 101.
- Split at x ≤ 2.5: left {10, 12} has mean 11 and MSE 1; right {30, 32} has mean 31 and MSE 1. Weighted MSE 1. Reduction 100.
- Split at x ≤ 1.5: left {10} has MSE 0; right {12, 30, 32} has mean 24.67 and MSE 80.89. Weighted 0.75·80.89 = 60.67. Reduction only 40.33.

The tree picks x ≤ 2.5 and predicts 11 for x ≤ 2.5 and 31 otherwise.

A regression tree's prediction is therefore a **step function**: constant within each leaf, jumping at the thresholds. It can capture thresholds and interactions that a straight line cannot, such as "costs rise sharply only for patients over 80 with diabetes". It cannot extrapolate: for inputs beyond the training range it simply returns the mean of the outermost leaf. A tree trained on house prices up to one million will never predict two million.`,
        check: { q: 'A regression tree trained on ages 20 to 60 is asked about a 90-year-old. It will predict…', options: ['A value extrapolated along the trend', 'The mean of the leaf containing the oldest training examples', 'Zero', 'An error'], answer: 1, why: 'The 90-year-old falls in the same leaf as the oldest training examples, so it gets that leaf\'s mean. Trees are flat outside the data.' } },

      { h: 'Depth, overfitting and pruning', md: `Left unconstrained, CART keeps splitting until every leaf is pure. With continuous features that usually means leaves holding one or two training examples. Training accuracy reaches 100%, and the tree has memorised every quirk and labelling error. In the visual, raise max depth and watch the decision regions break into small islands around individual points.

This is the **variance** problem of trees: the structure depends heavily on the particular sample. Swap a handful of training rows and the root split can change, and with it everything below.

Two ways to control it.

**Pre-pruning** (stopping early), via scikit-learn parameters:

- **max_depth**: the maximum number of questions on any path. Depth 3 to 6 is common for readable trees.
- **min_samples_leaf**: every leaf must contain at least this many training examples, for example 20. This also makes leaf probabilities less noisy.
- **min_samples_split** and **min_impurity_decrease**: refuse splits that act on tiny nodes or improve purity too little.

**Post-pruning** (grow, then cut back). Cost-complexity pruning scores a tree T by

R_α(T) = R(T) + α · |T|

where R(T) is the total training impurity (or error) of the leaves, |T| the number of leaves and α ≥ 0 a penalty per leaf. For α = 0 the full tree wins. As α grows, subtrees whose splits do not reduce R(T) by at least α per extra leaf are collapsed. scikit-learn computes the whole sequence of pruned trees with cost_complexity_pruning_path and lets you choose α by cross-validation through the ccp_alpha parameter.

Whichever you use, choose the setting on validation data or with cross-validation, never on the test set.`,
        check: { q: 'A tree scores 100% on training data and 71% on test data. Which change is most likely to help?', options: ['Increase max_depth', 'Set min_samples_leaf to 20 or tune ccp_alpha', 'Switch from Gini to entropy', 'Standardise the features'], answer: 1, why: 'The gap is overfitting. Constraining leaf size or pruning reduces variance; the criterion and scaling barely matter.' } },

      { h: 'Decision trees in code', md: `~~~python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

X, y = load_breast_cancer(return_X_y=True)          # 569 tumours, 30 features
names = load_breast_cancer().feature_names
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

for depth in [1, 2, 3, 5, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0)
    cv = cross_val_score(tree, X_tr, y_tr, cv=5).mean()
    print(depth, round(cv, 3))

# Cost-complexity pruning: candidate alphas from the fully grown tree
path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_tr, y_tr)
scores = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), X_tr, y_tr, cv=5).mean()
          for a in path.ccp_alphas]
best_alpha = path.ccp_alphas[int(np.argmax(scores))]

final = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=0).fit(X_tr, y_tr)
print(final.get_depth(), final.get_n_leaves(), final.score(X_te, y_te))
print(export_text(final, feature_names=list(names)))
~~~

export_text prints the tree as nested if/else rules that a clinician or credit officer can read. predict_proba returns the class proportions in each example's leaf. With small leaves these are coarse (a leaf of 3 examples can only say 0, 1/3, 2/3 or 1), which is another reason to set min_samples_leaf.

The dataset here is load_breast_cancer, which ships with scikit-learn, so the code runs offline. In it, class 1 means benign and class 0 malignant, so read the leaves of export_text with that in mind.`,
        check: { q: 'A leaf contains 4 training examples, 3 of class 1. What does predict_proba return for class 1 for an example landing there?', options: ['1.0', '0.75', '0.5', 'It depends on the depth'], answer: 1, why: 'Tree probabilities are the class proportions of the training examples in the leaf: 3/4.' } },

      { h: 'Strengths, weaknesses and where trees are used', md: `**Strengths.** Readable rules. No scaling. Captures interactions and thresholds automatically. Fast to train and to predict. Works with numeric and (after encoding) categorical features; modern scikit-learn versions can also handle missing values natively in trees.

**Weaknesses.** High variance: small changes in the data can change the whole tree. Axis-aligned splits approximate a diagonal boundary such as "x₁ + x₂ > 10" with a staircase that needs many splits. Probabilities from small leaves are coarse. A single tree is rarely the most accurate model available.

**Where single trees are used.** When the decision must be explained and audited: clinical triage aids, eligibility rules, credit policy rules that regulators must be able to read, and as a quick exploratory tool to see which features and thresholds matter. Fitting a shallow tree to a complex model's predictions is also a common way to summarise what the complex model does.

**Where trees go next.** Averaging many trees grown on resampled data gives **random forests** (next lesson), which keep most of the flexibility and remove much of the variance. Growing trees one after another, each correcting the errors of the previous ones, gives **gradient boosting**, the most common winner on tabular data. Both are built from the CART tree you just learned, so every idea in this lesson carries forward.`,
        check: { q: 'The true boundary is "income − debt > 0", a diagonal line in the (income, debt) plane. A single tree will…', options: ['Find it with one split', 'Approximate it with a staircase of many axis-aligned splits', 'Fail completely', 'Need entropy instead of Gini'], answer: 1, why: 'Each split is horizontal or vertical in feature space, so a diagonal needs many small steps, or a new feature such as income − debt.' } },
    ],
    caseStudy: { title: 'A readable triage rule for an emergency department', domain: 'medicine', md: `An emergency department wants to identify, at triage, which adults with chest pain are at high risk of a serious cardiac event in the next 30 days, so they can be seen first. The clinical lead insists that any rule must fit on one card and be explainable to a nurse in a minute.

The data team assembles 6,000 past chest-pain visits with 14 triage-time features (age, vital signs, ECG findings recorded by the triage nurse, history of heart disease, and so on) and a 30-day outcome. 9% of visits had a serious event. Visits are split by patient, so one person's repeat visits never appear in both training and test; 4,500 visits for training, 1,500 for testing.

A fully grown tree reaches 100% training accuracy with 410 leaves and only 0.71 test AUC: it has memorised. The team then searches max_depth from 2 to 6 and min_samples_leaf from 25 to 200 with 5-fold cross-validation on the training set, using recall at a fixed false-alarm level as the selection score, because the department cares most about not missing events.

The chosen tree has depth 3 and 7 leaves. Its root split is on an ECG finding, the next on age above 65 and on systolic blood pressure, which the cardiologists recognise immediately. On the untouched test set it flags 31% of visits as high risk and catches 118 of the 135 serious events, a recall of 87%. A depth-6 tree with 38 leaves caught 121 events, only three more, and nobody could read it.

Two weaknesses went into the report. First, the rule is a step function: a 64-year-old and a 66-year-old with identical vitals get different risk groups. Second, a bootstrap check, refitting the tree on resampled training data 100 times, showed the same root split every time but a different third-level split in about a third of the refits, a direct look at tree variance. The department adopted the depth-3 rule as a prioritisation aid, not a replacement for clinical judgement, and scheduled a review of its performance after six months of use.` },
    mistakes: [
      'Growing trees to full depth and reporting training accuracy. Always constrain depth or leaf size and evaluate on held-out data.',
      'Spending effort choosing Gini versus entropy while ignoring max_depth and min_samples_leaf, which matter far more.',
      'Trusting probabilities from tiny leaves. A leaf with two examples can only say 0, 0.5 or 1; set min_samples_leaf.',
      'Reading a single tree\'s structure as stable truth. Refit on bootstrap samples to see how much it changes.',
      'Expecting a regression tree to extrapolate. Outside the training range it returns a constant.',
      'Using the test set to pick ccp_alpha or depth. Use cross-validation on the training set.',
    ],
    interview: [
      { q: 'How does a decision tree choose a split?', a: 'At each node it considers every feature and every threshold between consecutive distinct values, splits the node\'s examples into two children, and computes the size-weighted impurity of the children, using Gini or entropy for classification and variance for regression. It picks the split with the largest impurity decrease, then repeats recursively in each child. It is greedy: each split is locally best, not globally optimal.' },
      { q: 'Compare Gini impurity and entropy.', a: 'Gini is 1 − Σp², the probability that two random draws from the node have different classes. Entropy is −Σp log₂ p, the expected bits to identify the class. Both are zero for pure nodes and maximal for uniform mixes, and for two classes they have very similar shapes. Entropy penalises nearly pure nodes slightly more (at a 5% minority, 0.286 bits against 0.190 for Gini scaled to the same maximum), so it is a bit keener on isolating small pure groups. They choose the same split most of the time; Gini avoids logarithms and is the default in scikit-learn.' },
      { q: 'Why do decision trees overfit and how do you stop it?', a: 'Without limits a tree keeps splitting until leaves are pure, which with continuous features means memorising individual examples and noise. I limit growth with max_depth, min_samples_leaf or min_impurity_decrease, or grow fully and prune with cost-complexity pruning, choosing the setting by cross-validation. If accuracy matters more than readability, I move to an ensemble.' },
      { q: 'Do trees need feature scaling? Why?', a: 'No. Splits compare a feature to a threshold, so any monotonic transformation of a feature preserves the ordering and therefore the possible partitions. The thresholds change, the tree and its predictions do not.' },
      { q: 'What is information gain and what is its known bias?', a: 'Information gain is the parent entropy minus the size-weighted entropy of the children. Used with multiway splits on categorical features, it favours features with many distinct values, such as an ID column, because they can split the data into many tiny pure groups. Binary CART splits reduce this, and C4.5 corrects for it with the gain ratio.' },
    ],
    keyPoints: [
      'A tree predicts by following yes/no threshold questions to a leaf, which holds a majority class (with proportions) or a mean.',
      'CART grows trees greedily, testing every feature and midpoint threshold and keeping the split with the largest impurity decrease.',
      'Gini = 1 − Σp²; entropy = −Σp log₂ p; a split is scored by the size-weighted impurity of its children.',
      'Gini and entropy usually agree; when they differ, entropy slightly favours isolating small pure groups.',
      'Regression trees use variance reduction and produce step functions that cannot extrapolate.',
      'Unlimited trees overfit; control them with max_depth, min_samples_leaf or cost-complexity pruning chosen by cross-validation.',
    ],
    quiz: [
      { q: 'A node with 6 of class A and 2 of class B has entropy closest to…', options: ['0.25', '0.81', '1.0', '0.375'], answer: 1, why: '−(0.75 log₂ 0.75 + 0.25 log₂ 0.25) = 0.75·0.415 + 0.25·2 = 0.311 + 0.5 = 0.811.' },
      { q: 'Why is child impurity weighted by child size when scoring a split?', options: ['To make the arithmetic easier', 'So a split that isolates one example does not look excellent while leaving the rest unchanged', 'Because entropy requires it', 'To speed up training'], answer: 1, why: 'Weighting reflects how many examples actually became purer.' },
      { q: 'In the worked example, split A ("smoker?") had an information gain of…', options: ['0.180', '0.278', '0.396', '0.722'], answer: 1, why: 'Parent entropy 1.0 minus weighted child entropy 0.722 gives 0.278.' },
      { q: 'The labels follow XOR of two binary features. A greedy tree with Gini will most likely…', options: ['Find the perfect split at the root', 'See no impurity decrease from any single split at the root', 'Fail to train', 'Overfit with one split'], answer: 1, why: 'Each feature alone leaves both children 50/50, so no single first split looks useful, even though two levels would be perfect.' },
      { q: 'In cost-complexity pruning, increasing α…', options: ['Grows a deeper tree', 'Penalises leaves more, producing a smaller tree', 'Changes the impurity criterion', 'Has no effect on the tree'], answer: 1, why: 'R_α(T) = R(T) + α|T|, so a larger α makes each extra leaf cost more.' },
      { q: 'A regression leaf contains targets 4, 6 and 11. Its prediction is…', options: ['6', '7', '11', '21'], answer: 1, why: 'Regression leaves predict the mean: (4 + 6 + 11)/3 = 7.' },
      { q: 'Which statement about a single decision tree is true?', options: ['It has low variance', 'It needs standardised features', 'Small changes in the training data can change its structure substantially', 'It cannot be used for regression'], answer: 2, why: 'Trees are high-variance: a different root split changes everything below it.' },
    ],
    practice: { type: 'code',
      prompt: `Implement the split search that sits at the heart of CART, then check it against scikit-learn.

1. **gini(y)** and **entropy(y)** for an integer label array y (use log base 2; an empty array has impurity 0).
2. **weighted_impurity(y_left, y_right, criterion)**: the size-weighted average impurity of the two children, where criterion is 'gini' or 'entropy'.
3. **best_split(X, y, criterion='gini')**: for every feature j and every midpoint t between consecutive distinct sorted values of X[:, j], split into X[:, j] <= t (left) and the rest (right). Return (j, t, score) for the split with the lowest weighted impurity. If several tie, keep the first one found (lowest j, then lowest t).

The tests include the lesson's hand-worked numbers and compare your root split with a depth-1 DecisionTreeClassifier.`,
      starter: `import numpy as np

def gini(y):
    pass

def entropy(y):
    pass

def weighted_impurity(y_left, y_right, criterion='gini'):
    pass

def best_split(X, y, criterion='gini'):
    pass
`,
      tests: `import numpy as np
from sklearn.tree import DecisionTreeClassifier
assert gini(np.array([1, 1, 1])) == 0
assert abs(gini(np.array([1]*8 + [0]*2)) - 0.32) < 1e-9
assert abs(entropy(np.array([0, 1])) - 1.0) < 1e-9
assert abs(entropy(np.array([1]*4 + [0])) - 0.7219280949) < 1e-9
L = np.array([1, 1, 1]); R = np.array([1, 1, 0, 0, 0, 0, 0])
assert abs(weighted_impurity(L, R, 'gini') - 0.2857142857) < 1e-9
assert abs(weighted_impurity(L, R, 'entropy') - 0.6041843980) < 1e-9
C = (np.array([1] + [0]*5), np.array([1]*9 + [0]*5)); D = (np.array([0]*3), np.array([1]*10 + [0]*7))
assert weighted_impurity(*C, 'gini') < weighted_impurity(*D, 'gini')
assert weighted_impurity(*C, 'entropy') > weighted_impurity(*D, 'entropy')
j, t, s = best_split(np.array([[1.0], [2.0], [3.0], [10.0], [11.0]]), np.array([0, 0, 0, 1, 1]))
assert j == 0 and abs(t - 6.5) < 1e-9 and s == 0
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 4)); y = ((X[:, 2] + 0.7 * X[:, 0] + rng.normal(scale=0.6, size=300)) > 0.2).astype(int)
for crit in ['gini', 'entropy']:
    j, t, s = best_split(X, y, crit)
    sk = DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=0).fit(X, y).tree_
    assert j == sk.feature[0] and abs(t - sk.threshold[0]) < 1e-6, (crit, j, t, sk.feature[0], sk.threshold[0])
print('All tests passed!')
` },
    reading: [
      { title: 'Classification and Regression Trees', by: 'Breiman, Friedman, Olshen and Stone (1984)', note: 'The original CART monograph: Gini splitting, regression trees and cost-complexity pruning.' },
      { title: 'C4.5: Programs for Machine Learning', by: 'J. Ross Quinlan (1993)', note: 'The entropy-based tree family, information gain and the gain ratio.' },
      { title: 'An Introduction to Statistical Learning', by: 'James, Witten, Hastie and Tibshirani', note: 'Chapter 8 covers trees, pruning, bagging and random forests with worked examples.' },
      { title: 'scikit-learn User Guide: Decision Trees', by: 'scikit-learn developers', note: 'Documents the exact criteria, stopping parameters and minimal cost-complexity pruning used in the code here.' },
    ],
  },

  'ml-1-4': {
    minutes: 55,
    objectives: [
      'Explain with the variance-of-an-average formula why averaging many trees helps and why correlation limits the gain',
      'Describe bootstrap sampling and compute the fraction of rows left out of a bootstrap sample',
      'Explain how random feature subsets decorrelate the trees in a forest',
      'Compute out-of-bag predictions and the OOB error by hand and use them as a validation estimate',
      'Tune and interpret a random forest in scikit-learn, including permutation importance',
    ],
    prerequisites: ['ml-1-3'],
    visual: 'forest', visualAt: 0,
    sections: [
      { h: 'Why average many trees', md: `The previous lesson ended with the main weakness of a decision tree: high variance. Train it on a slightly different sample and you may get a different root split and a different tree. Each individual tree is flexible and roughly right on average, but noisy.

Averaging is the classic cure for noise. If you ask one doctor to estimate a patient's age from an X-ray, you get one noisy guess; average the guesses of a hundred independent doctors and the noise largely cancels. A **random forest** (Leo Breiman, 2001) applies the same idea to trees: grow many different trees and combine their outputs, by majority vote or by averaging predicted probabilities for classification, and by averaging for regression.

The gain depends on how independent the trees are. Suppose each tree's prediction at some point has variance σ², and any two trees' predictions have correlation ρ. The variance of the average of B trees is

Var(average) = ρσ² + ((1 − ρ)/B) · σ²

- **σ²** is the variance of one tree, how much it moves when the training data change.
- **ρ** is the correlation between two trees: 1 if they are identical, 0 if they are independent.
- **B** is the number of trees.

The second term shrinks as you add trees. The first does not: ρσ² is a floor that no number of trees can break through. Put in numbers with σ² = 1:

- Trees that are fairly similar, ρ = 0.6, B = 100: 0.6 + 0.4/100 = 0.604. A hundred trees cut the variance by only 40%.
- Less correlated trees, ρ = 0.25, B = 100: 0.25 + 0.75/100 = 0.2575, a cut of about 74%.
- The same ρ = 0.25 with only B = 10: 0.25 + 0.075 = 0.325.

Two lessons follow. Adding trees helps with diminishing returns. Making trees **less correlated** lowers the floor itself, and that is the job of the two sources of randomness in a random forest.`,
        check: { q: 'With ρ = 0.5 and σ² = 1, what is the variance of an average of a very large number of trees?', options: ['0', 'About 0.5', '1', 'About 0.25'], answer: 1, why: 'As B grows the second term vanishes and the variance approaches ρσ² = 0.5.' } },

      { h: 'Ingredient one: bootstrap samples', md: `**Bagging** (bootstrap aggregating, Breiman 1996) gives every tree its own training set. From the n training rows, draw n rows **with replacement**. Some rows are drawn two or three times, and some are not drawn at all. Each tree is grown on its own bootstrap sample, usually to full depth or nearly so, because averaging will take care of the variance.

How many rows does a bootstrap sample leave out? A particular row is missed by one draw with probability 1 − 1/n, and by all n independent draws with probability

(1 − 1/n)ⁿ

- For n = 10: 0.9¹⁰ = 0.349.
- For n = 1,000: 0.999¹⁰⁰⁰ = 0.368.
- As n grows, the limit is 1/e ≈ 0.368.

So each tree sees about 63.2% of the distinct rows, some of them repeated, and about 36.8% of rows are **out of bag** (OOB) for that tree. Those left-out rows are not wasted: they provide a free validation set, as you will see shortly.

Bagging alone already reduces variance, but it has a weakness. If one feature is much stronger than the others, nearly every bootstrap tree will put it at the root, and the trees end up looking alike. Their correlation ρ stays high, and by the formula above, so does the floor.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="a14" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="20" y="120" width="110" height="60" rx="8" fill="var(--fig-soft)"/><text x="75" y="146" text-anchor="middle" fill="currentColor" stroke="none">Training data</text><text x="75" y="164" text-anchor="middle" fill="currentColor" stroke="none">n rows</text><g><rect x="190" y="30" width="130" height="50" rx="6"/><text x="255" y="52" text-anchor="middle" fill="currentColor" stroke="none">Bootstrap 1</text><text x="255" y="70" text-anchor="middle" fill="currentColor" stroke="none">OOB ≈ 37%</text><rect x="190" y="125" width="130" height="50" rx="6"/><text x="255" y="147" text-anchor="middle" fill="currentColor" stroke="none">Bootstrap 2</text><text x="255" y="165" text-anchor="middle" fill="currentColor" stroke="none">OOB ≈ 37%</text><rect x="190" y="220" width="130" height="50" rx="6"/><text x="255" y="242" text-anchor="middle" fill="currentColor" stroke="none">Bootstrap B</text><text x="255" y="260" text-anchor="middle" fill="currentColor" stroke="none">OOB ≈ 37%</text></g><path d="M130 140L188 60" marker-end="url(#a14)"/><path d="M130 150L188 150" marker-end="url(#a14)"/><path d="M130 160L188 240" marker-end="url(#a14)"/><g fill="var(--fig-accent)" fill-opacity="0.25"><rect x="360" y="30" width="120" height="50" rx="6"/><rect x="360" y="125" width="120" height="50" rx="6"/><rect x="360" y="220" width="120" height="50" rx="6"/></g><text x="420" y="52" text-anchor="middle" fill="currentColor" stroke="none">Tree 1</text><text x="420" y="70" text-anchor="middle" fill="currentColor" stroke="none">√p features/split</text><text x="420" y="147" text-anchor="middle" fill="currentColor" stroke="none">Tree 2</text><text x="420" y="165" text-anchor="middle" fill="currentColor" stroke="none">√p features/split</text><text x="420" y="242" text-anchor="middle" fill="currentColor" stroke="none">Tree B</text><text x="420" y="260" text-anchor="middle" fill="currentColor" stroke="none">√p features/split</text><text x="420" y="205" text-anchor="middle" fill="currentColor" stroke="none">…</text><path d="M320 55H358M320 150H358M320 245H358" marker-end="url(#a14)"/><rect x="520" y="120" width="105" height="60" rx="8" fill="var(--fig-accent-2)" fill-opacity="0.25"/><text x="572" y="146" text-anchor="middle" fill="currentColor" stroke="none">Vote or</text><text x="572" y="164" text-anchor="middle" fill="currentColor" stroke="none">average</text><path d="M480 55L518 138" marker-end="url(#a14)"/><path d="M480 150H518" marker-end="url(#a14)"/><path d="M480 245L518 162" marker-end="url(#a14)"/></svg>', caption: 'A random forest: each tree is grown on its own bootstrap sample and considers a random subset of features at every split. Rows left out of a tree\'s sample (out of bag) can be used to evaluate that tree.' },
        check: { q: 'In a bootstrap sample of 10,000 rows drawn from 10,000, roughly how many distinct rows appear?', options: ['10,000', 'About 6,320', 'About 5,000', 'About 3,680'], answer: 1, why: 'About 36.8% of rows are never drawn, so about 63.2%, or 6,320 distinct rows, appear at least once.' } },

      { h: 'Ingredient two: random feature subsets', md: `The step that turns bagging into a random forest is small. At **every split** of every tree, the algorithm draws a fresh random subset of m features out of the p available and searches for the best split only among those m.

Common defaults:

- Classification: m = √p. With p = 16 features, each split looks at 4.
- Regression: Breiman suggested p/3. Recent scikit-learn versions default to using all features for RandomForestRegressor, which makes it plain bagging unless you set max_features yourself.

Why it works. Return to the strong feature. With p = 16 and m = 4, a particular feature is excluded from a given split's subset with probability 12/16 = 0.75. So at three quarters of root nodes the strong feature is not even available, and the tree must start with something else. Trees become genuinely different, ρ falls, and the floor ρσ² falls with it. Each individual tree gets a little worse (its bias rises slightly, because it sometimes has to settle for a weaker split), but the average gets better.

The knob that controls this trade-off is max_features. Smaller m means more diverse, individually weaker trees. m = p means no feature randomness at all. In practice √p is a strong default for classification, and it is worth trying a few values, for example √p, p/3 and p/2, with OOB or cross-validated scores.

In the visual, add trees one at a time. With a single tree the decision boundary is jagged and depends on individual points. As trees are added, the jagged edges average out into a smoother, more stable boundary, while still following real curves in the data.`,
        check: { q: 'Why do random forests restrict each split to a random subset of features?', options: ['Only to save memory, since fewer features are held in memory at once', 'To decorrelate the trees, so their errors cancel when averaged', 'Because trees cannot handle many features at a single split point', 'To guarantee that every feature gets used equally across the forest'], answer: 1, why: 'Lower correlation ρ lowers the variance floor ρσ² of the average.' } },

      { h: 'Out-of-bag error, worked by hand', md: `Every row is out of bag for about 37% of the trees. Those trees never saw it, so their predictions on it are honest. The **OOB prediction** for a row is the vote (or average) of only the trees for which it was out of bag. The **OOB error** is the error of these predictions over all rows that have at least one OOB tree.

A tiny forest of three trees and five training rows. "in" means the row was in that tree's bootstrap sample; a number is that tree's prediction for a row it did not see.

| Row | True label | Tree 1 | Tree 2 | Tree 3 | OOB vote | Correct? |
|---|---|---|---|---|---|---|
| 1 | 1 | in | 1 | 1 | 1 | yes |
| 2 | 0 | 1 | in | in | 1 | no |
| 3 | 1 | 1 | 0 | 1 | 1 (2 of 3) | yes |
| 4 | 0 | in | in | in | none | excluded |
| 5 | 0 | in | in | 0 | 0 | yes |

Row 4 was in every tree's sample, so it has no OOB prediction and is left out. Of the four remaining rows, three are correct: **OOB accuracy 3/4 = 0.75, OOB error 0.25**. With realistic forests of hundreds of trees, the chance that a row is in every sample, 0.632 raised to the power B, is essentially zero, so every row gets an OOB prediction.

Why it is useful. OOB error behaves much like cross-validation error, at no extra training cost and without setting aside data. It is a convenient way to tune max_features or min_samples_leaf and to choose the number of trees. Two cautions. Each OOB prediction uses only about a third of the trees, so it is a slightly pessimistic estimate of the full forest, which matters most for small forests. And OOB is a random-split estimate: if your data need group-wise or time-based splits, OOB rows from the same patient or a later date leak just like a random split would, and you need a proper held-out set.`,
        check: { q: 'In the table, why is row 3\'s OOB prediction 1?', options: ['Tree 1 alone decides, since it was built first', 'All three trees saw the row during training', 'It was OOB for all three trees; two voted 1', 'Its true label is 1, so OOB simply copies it'], answer: 2, why: 'Row 3 was out of bag for trees 1, 2 and 3, which voted 1, 0 and 1: majority 1.' } },

      { h: 'Tuning a forest', md: `Random forests have a reputation for working well with little tuning, and it is mostly deserved. The parameters that matter, in scikit-learn names:

- **n_estimators**, the number of trees. More trees never make a forest overfit more; by the variance formula they only shrink the second term. Error falls and then flattens. A few hundred trees is typical; plot OOB error against the number of trees and stop where it flattens. The cost is training time, memory and prediction latency.
- **max_features**, the size of the random subset at each split. The main bias-correlation knob.
- **min_samples_leaf** (or max_depth). Fully grown trees are the classical default and often fine. Larger leaves (5 to 50) make predictions smoother, probabilities less extreme and models much smaller, and they help on noisy targets.
- **class_weight='balanced'** or 'balanced_subsample' reweights classes for imbalanced problems.
- **max_samples** draws bootstrap samples smaller than n, which speeds up training on large data and adds diversity.
- **n_jobs=-1** grows trees in parallel on all cores; trees are independent, so forests parallelise well.

How predictions are combined. Breiman's original forest took a majority vote of the trees' class predictions. scikit-learn instead averages the trees' predicted probabilities (each tree's leaf class proportions) and picks the class with the highest average. The two usually agree; averaging gives smoother scores, which is better for ranking and for choosing a threshold.

A forest's probabilities are not automatically calibrated. With fully grown trees, averaged probabilities tend to be pulled away from 0 and 1. If you need probabilities that mean what they say, for risk communication in medicine for instance, check a calibration plot and consider calibration (level 2).`,
        check: { q: 'Doubling n_estimators from 300 to 600 will most likely…', options: ['Cause severe overfitting on the training data', 'Barely change OOB error, but double training time', 'Halve the test error, since there are twice as many', 'Make every tree in the forest grow much deeper'], answer: 1, why: 'Beyond a few hundred trees the averaging term is already tiny; the remaining error comes from bias and the correlation floor.' } },

      { h: 'Which features matter?', md: `Forests report **feature importance** in two common ways, and they answer different questions.

**Impurity-based importance (MDI, mean decrease in impurity)** is what feature_importances_ returns. For each feature, add up the impurity decrease of every split that uses it, weighted by the number of samples reaching the split, averaged over trees, then normalise to sum to 1. It is free, but it is computed on training data and it is **biased toward features with many possible split points**: continuous features and high-cardinality IDs get more chances to find a split that looks good by luck. A random noise column with many unique values can receive substantial MDI importance.

**Permutation importance** measures what you actually care about. On held-out data, shuffle one feature's column, breaking its relationship with the target, and measure how much the score drops. A feature the model relies on causes a big drop; an irrelevant one causes none. It is model-agnostic and computed on validation data, so it is not fooled by training-set overfitting. In scikit-learn: sklearn.inspection.permutation_importance.

Both methods share one trap: **correlated features share credit**. If systolic and mean arterial pressure carry the same information, shuffling either one barely hurts, because the forest can use the other, and both look unimportant. Group correlated features and permute them together, or inspect correlations before interpreting importances.

Importance is not causation. A high importance says the model uses the feature to predict, not that changing the feature changes the outcome.

~~~python
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

rf = RandomForestClassifier(n_estimators=300, max_features='sqrt', oob_score=True,
                            n_jobs=-1, random_state=0).fit(X_tr, y_tr)
print('OOB accuracy', round(rf.oob_score_, 3), 'test accuracy', round(rf.score(X_te, y_te), 3))

mdi = rf.feature_importances_                         # impurity-based, from training data
perm = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=0)
print(perm.importances_mean.argsort()[::-1][:5])     # top five features on held-out data
~~~`,
        check: { q: 'An ID column with a unique value per row ranks third in feature_importances_ but near zero in permutation importance on the test set. The best interpretation is…', options: ['The ID is a strong predictor that the test set somehow fails to reflect', 'MDI is inflated by its many split points; it doesn\'t help on new data', 'Permutation importance is broken for any feature with unique values', 'The forest needs more trees before the two measures can ever agree'], answer: 1, why: 'MDI rewards features that can split training data many ways; permutation importance on held-out data shows the ID carries no generalisable signal.' } },

      { h: 'Strengths, limits and where forests are used', md: `**Strengths.** Strong accuracy on tabular data with default settings. Little preprocessing: no scaling, robust to outliers in the features, handles non-linearity and interactions. A built-in validation estimate (OOB). Embarrassingly parallel training. Hard to make catastrophically overfit.

**Limits.**

- **No extrapolation.** Like a single tree, a forest's regression output is bounded by the range of the training targets. A demand forecast for a product whose sales are growing beyond anything seen will stall at the historical maximum.
- **Size and latency.** Five hundred fully grown trees on a million rows can take gigabytes and milliseconds per prediction, which matters in high-traffic systems. Limit depth or leaf size, or use fewer trees.
- **Interpretability.** You lose the readable single tree. Permutation importance, partial dependence plots and SHAP values (level 4) recover some insight.
- **Gradient boosting often wins** after tuning. Libraries such as XGBoost and LightGBM usually edge out forests on tabular benchmarks, at the cost of more hyperparameters. A forest is the baseline you should beat.

**Where they are used.** Credit risk and fraud scoring, customer churn and propensity models, insurance pricing support, predictive maintenance from sensor summaries, clinical risk prediction from electronic health record features, and genomics and proteomics studies where p is large relative to n. In many teams the first serious model on any tabular problem is a random forest with 300 trees and default settings, because it gives a strong, honest benchmark in minutes.`,
        check: { q: 'A forest regressor trained on house prices up to 900,000 is asked to price a new mansion clearly worth 3 million. It will most likely predict…', options: ['About 3 million', 'At most 900,000', 'A negative price', 'An error message'], answer: 1, why: 'Each tree predicts leaf means of training targets, so their average cannot exceed the largest training price.' } },
    ],
    caseStudy: { title: 'Scoring default risk for small-business loans', domain: 'business', md: `A lender has 20,000 small-business loans issued over four years, each with 22 application-time features (revenue, years trading, sector, existing debt, director credit history, branch, and so on) and an outcome: whether the loan defaulted within 18 months. 6% defaulted. The credit team wants a ranking of new applications by risk, to decide which ones go to manual review.

The analyst holds out the most recent year (5,000 loans) as a test set and trains on the first three years (15,000 loans). A single tuned decision tree reaches a test AUC of 0.71. A random forest with 500 trees, max_features='sqrt' and min_samples_leaf=10 reaches an OOB AUC of 0.81 on the training years and a test AUC of 0.79 on the later year. The slight drop is expected: the OOB estimate comes from the same years as training, while the test year has a different economy. The analyst reports the test number.

Plotting OOB error against the number of trees showed it flat beyond about 250 trees, so the production model uses 300, cutting scoring time almost in half.

The impurity importances put branch ID, a categorical code with 140 values encoded as integers, in third place. The credit director was surprised, because branch should not matter much. Permutation importance on the test year told a different story: shuffling branch ID reduced AUC by less than 0.005, while shuffling existing debt-to-revenue reduced it by 0.06 and director credit history by 0.04. Branch ID's high MDI was the high-cardinality bias, not a real effect, and the team removed it, which also removed a potential fairness concern about regional treatment.

The final use: applications are ranked by predicted probability, and the top 15% go to manual review. On the test year that 15% contained 49% of all defaults, against 15% for random selection. How to pick that cut-off, and how to describe its precision and recall, is the subject of the next lesson.` },
    mistakes: [
      'Expecting more trees to cause overfitting, or stopping at 10 trees to "be safe". Add trees until OOB error flattens.',
      'Trusting impurity-based feature_importances_ for decisions. Confirm with permutation importance on held-out data, and watch for correlated features sharing credit.',
      'Using OOB error as the final estimate when the data have time or group structure. Hold out a later period or separate groups.',
      'Forgetting that a forest regressor cannot predict beyond the range of its training targets.',
      'Leaving RandomForestRegressor at its default max_features without realising it then considers every feature at every split, which is plain bagging.',
      'Reading forest probabilities as calibrated risks without checking a calibration plot.',
    ],
    interview: [
      { q: 'Explain why a random forest works better than a single tree.', a: 'A single deep tree has low bias but high variance. Averaging B trees reduces variance to ρσ² + (1 − ρ)σ²/B, where ρ is the correlation between trees. Bagging gives each tree a different bootstrap sample, and random feature subsets at each split stop the trees all relying on the same strong features, which lowers ρ. The average keeps most of the trees\' flexibility while cancelling much of their noise.' },
      { q: 'What is out-of-bag error?', a: 'Each tree is trained on a bootstrap sample that leaves out about 37% of rows. For every row, I aggregate predictions only from the trees that did not see it, and compute the error of those predictions across rows. It approximates cross-validation error for free. It assumes rows are independent, so with grouped or temporal data I still need a proper held-out split.' },
      { q: 'Can a random forest overfit? What do you tune?', a: 'Adding trees does not increase overfitting, but each tree can still fit noise, so a forest can overfit noisy data, mostly visible as a gap between training accuracy and out-of-bag or validation accuracy. I tune max_features first, then min_samples_leaf or max_depth, set n_estimators by watching OOB error flatten, and use class weights for imbalance.' },
      { q: 'Why is impurity-based feature importance unreliable, and what would you use instead?', a: 'It is computed on training data and favours features with many split points, so high-cardinality or continuous noise features can look important. I prefer permutation importance on a validation set, which measures the actual drop in performance when a feature is shuffled, while remembering that correlated features share importance and that importance is not causal.' },
      { q: 'Random forest versus gradient boosting: when would you choose each?', a: 'A forest trains trees independently and in parallel, needs little tuning, is hard to break and gives an OOB estimate, so it is my fast, robust baseline. Boosting builds trees sequentially to correct errors, usually reaches higher accuracy on tabular data, but needs careful tuning of learning rate, depth and early stopping. If time is short or the data are noisy, a forest; if every point of AUC matters, tuned boosting.' },
    ],
    keyPoints: [
      'A random forest averages many decision trees; variance falls as ρσ² + (1 − ρ)σ²/B, so tree correlation sets the floor.',
      'Bagging trains each tree on a bootstrap sample; about 36.8% of rows are out of bag for each tree.',
      'Random feature subsets at each split (√p for classification) decorrelate the trees, trading slightly weaker trees for a much better average.',
      'OOB predictions use only trees that did not see a row, giving a nearly free validation estimate for independent data.',
      'More trees do not overfit; tune max_features and leaf size, and stop adding trees when OOB error flattens.',
      'Prefer permutation importance on held-out data over impurity importance, and remember correlated features share credit.',
    ],
    quiz: [
      { q: 'With σ² = 1, ρ = 0.3 and B = 50 trees, the variance of the forest\'s average prediction is…', options: ['0.300', '0.314', '0.020', '0.700'], answer: 1, why: '0.3 + 0.7/50 = 0.3 + 0.014 = 0.314.' },
      { q: 'The probability that a given row is absent from a bootstrap sample of size n = 5 is…', options: ['0.20', '0.328', '0.368', '0.80'], answer: 1, why: '(1 − 1/5)⁵ = 0.8⁵ = 0.328.' },
      { q: 'With p = 25 features and max_features = √p, the chance that a specific feature is unavailable at a given split is…', options: ['0.2', '0.8', '0.04', '0.5'], answer: 1, why: 'Each split sees 5 of 25 features, so a given feature is excluded with probability 20/25 = 0.8.' },
      { q: 'Setting max_features equal to the total number of features turns a random forest into…', options: ['A single decision tree', 'Bagged trees', 'Gradient boosting', 'Linear regression'], answer: 1, why: 'Without feature subsampling, the only randomness left is the bootstrap sample: bagging.' },
      { q: 'Your data contain several visits per patient, split randomly by visit. The OOB error will likely be…', options: ['Pessimistic, since each tree sees fewer patients', 'Optimistic: other visits were in training', 'Exact, since OOB rows are unseen by their trees', 'Undefined, since visits repeat across trees'], answer: 1, why: 'OOB rows are only out of bag at the row level; the same patient\'s other rows leak information.' },
      { q: 'scikit-learn\'s RandomForestClassifier combines trees by…', options: ['Using only the single best tree', 'Averaging their class probabilities', 'Multiplying the trees\' probabilities', 'Taking the median of the features'], answer: 1, why: 'It averages predict_proba across trees and predicts the class with the highest average.' },
      { q: 'Two features are near-duplicates of each other. Permutation importance will tend to…', options: ['Double-count them, since each one gets its full credit', 'Understate both: the forest leans on the other copy', 'Ignore all of the other features in the model', 'Be unaffected, since each one is shuffled separately'], answer: 1, why: 'Shuffling one leaves its twin intact, so the score barely drops for either.' },
    ],
    practice: { type: 'code',
      prompt: `Build a small random forest yourself from scikit-learn decision trees, including the out-of-bag estimate.

1. **fit_forest(X, y, n_trees, seed)**: create rng = np.random.default_rng(seed). For each tree, draw a bootstrap sample idx = rng.integers(0, n, n), record a boolean **in-bag mask** of length n (True for rows drawn at least once), and fit DecisionTreeClassifier(max_features='sqrt', random_state=int(rng.integers(2**31 - 1))) on X[idx], y[idx]. Return a list of (tree, inbag_mask) pairs.
2. **predict_forest(forest, X)**: majority vote of the trees' 0/1 predictions (predict 1 when more than half the trees say 1).
3. **oob_accuracy(forest, X, y)**: for each training row, take the majority vote of only the trees for which that row was out of bag (more than half say 1 means 1). Ignore rows with no OOB trees. Return the accuracy over the remaining rows as a float.

The tests check the in-bag fraction, that your OOB estimate is close to the held-out accuracy, and that the forest beats a single tree.`,
      starter: `import numpy as np
from sklearn.tree import DecisionTreeClassifier

def fit_forest(X, y, n_trees=51, seed=0):
    pass

def predict_forest(forest, X):
    pass

def oob_accuracy(forest, X, y):
    pass
`,
      tests: `import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
X, y = make_classification(n_samples=600, n_features=10, n_informative=4, random_state=0)
Xtr, ytr, Xte, yte = X[:400], y[:400], X[400:], y[400:]
forest = fit_forest(Xtr, ytr, 51, 0)
assert len(forest) == 51
frac = np.mean([mask.mean() for _, mask in forest])
assert 0.60 < frac < 0.67, frac
pred = predict_forest(forest, Xte)
assert pred.shape == (200,) and set(np.unique(pred)) <= {0, 1}
test_acc = (pred == yte).mean()
oob = oob_accuracy(forest, Xtr, ytr)
assert isinstance(oob, float) and 0.5 < oob <= 1
assert abs(oob - test_acc) < 0.06, (oob, test_acc)
single = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr).score(Xte, yte)
assert test_acc > single, (test_acc, single)
votes = np.array([t.predict(Xtr) for t, _ in forest]); oobm = np.array([~m for _, m in forest])
n_oob = oobm.sum(0); keep = n_oob > 0
ref = (((votes * oobm).sum(0)[keep] > n_oob[keep] / 2).astype(int) == ytr[keep]).mean()
assert abs(oob - ref) < 1e-9, 'oob_accuracy must vote with only the trees that did NOT see each row'
t, m = forest[0]
assert (t.predict(Xtr[m]) == ytr[m]).mean() > 0.99
print('All tests passed!')
` },
    reading: [
      { title: 'Random Forests', by: 'Leo Breiman, Machine Learning 45 (2001)', note: 'The original paper: bagging plus random feature selection, OOB estimates and variable importance.' },
      { title: 'Bagging Predictors', by: 'Leo Breiman, Machine Learning 24 (1996)', note: 'Introduces bootstrap aggregating and explains why it helps unstable learners such as trees.' },
      { title: 'The Elements of Statistical Learning', by: 'Hastie, Tibshirani and Friedman', note: 'Chapter 15 derives the variance-of-an-average formula and discusses OOB error and importance.' },
    ],
  },

  'ml-1-5': {
    minutes: 60,
    objectives: [
      'Build a confusion matrix and compute accuracy, precision, recall, specificity, NPV and F1 from it',
      'Explain how prevalence changes precision even when sensitivity and specificity stay fixed',
      'Choose a classification threshold from the costs of false positives and false negatives',
      'Draw ROC and precision-recall curves by hand, compute AUC by pair counting, and say when each curve is the better summary',
      'Pick a validation scheme (k-fold, stratified, grouped, time-based) and regression metrics that match how the model will be used',
    ],
    prerequisites: ['ml-1-1', 'ml-1-4'],
    visual: 'threshold', visualAt: 3,
    sections: [
      { h: 'Why accuracy is not enough', md: `Accuracy is the fraction of predictions that are correct. It is easy to explain and often useless.

Take a screening programme in which 5% of people have the condition. A "model" that declares everybody healthy is 95% accurate and finds nobody. A real model that catches most cases but raises some false alarms can easily score lower, say 89.5%, while being far more valuable. Accuracy hides two facts you need to know: **which kind** of mistakes the model makes, and **how many** of the rare cases it finds.

Three ideas fix this, and they are the backbone of the lesson.

1. Break errors into their kinds with a **confusion matrix**.
2. Recognise that most classifiers output a **score**, and the yes/no decision comes from a **threshold** you choose, using the costs of each kind of error.
3. Summarise performance across all thresholds with **ROC** and **precision-recall curves**, so you can compare models before choosing a threshold.

Behind all three sits the rule from lesson ml-1-1: every number must be computed on data the model has not seen, using a split that mirrors how the model will be used.`,
        check: { q: 'Fraud is 0.2% of transactions. A model has 99.8% accuracy. What do you know about how many frauds it catches?', options: ['Almost all of them', 'Nothing, because predicting "legitimate" for everything also scores 99.8%', 'Exactly half', 'None, it must be broken'], answer: 1, why: 'Accuracy equal to the majority baseline is consistent with catching zero frauds. You need recall on the fraud class.' } },

      { h: 'The confusion matrix, worked', md: `For a binary problem, pick the **positive class**, the one you are trying to find (has the disease, will default, is fraud). Every prediction falls into one of four cells.

- **TP** (true positive): positive, predicted positive. A case found.
- **FN** (false negative): positive, predicted negative. A case missed.
- **FP** (false positive): negative, predicted positive. A false alarm.
- **TN** (true negative): negative, predicted negative.

A screening model is applied to 1,000 people, 50 of whom have the condition (prevalence 5%).

| | Predicted positive | Predicted negative | Total |
|---|---|---|---|
| **Actually positive** | TP = 40 | FN = 10 | 50 |
| **Actually negative** | FP = 95 | TN = 855 | 950 |
| **Total** | 135 | 865 | 1,000 |

Every common metric is a ratio of these cells.

- **Accuracy** = (TP + TN)/total = (40 + 855)/1,000 = **0.895**. Lower than the useless all-negative baseline of 0.95.
- **Recall**, also called **sensitivity** or true positive rate (TPR) = TP/(TP + FN) = 40/50 = **0.80**. Of the people who have the condition, the share we caught.
- **Specificity**, the true negative rate = TN/(TN + FP) = 855/950 = **0.90**. Of the healthy, the share correctly cleared.
- **False positive rate** (FPR) = FP/(FP + TN) = 95/950 = **0.10** = 1 − specificity.
- **Precision**, also called positive predictive value (PPV) = TP/(TP + FP) = 40/135 = **0.296**. Of the people flagged, the share who really have it.
- **Negative predictive value** (NPV) = TN/(TN + FN) = 855/865 = **0.988**. Of the people cleared, the share who are truly healthy.
- **F1** = 2·P·R/(P + R) = 2·0.296·0.80/(0.296 + 0.80) = **0.432**.

F1 is the **harmonic mean** of precision and recall. Unlike the ordinary mean (here 0.548), it is pulled toward the smaller of the two, so a model cannot score well on F1 by being excellent at one and poor at the other. F1 ignores TN entirely, which suits problems where the negatives are an uninteresting crowd.

Notice what the matrix says in plain words: the model finds 4 out of 5 cases, but only about 3 of every 10 people it flags actually have the condition. Whether that is good depends on what happens next to the flagged people, which is a question about costs, not about models.`,
        check: { q: 'TP = 40, FP = 10, FN = 20. Precision and recall are…', options: ['0.80 and 0.67', '0.67 and 0.80', '0.80 and 0.80', '0.50 and 0.67'], answer: 0, why: 'Precision = 40/(40 + 10) = 0.80; recall = 40/(40 + 20) = 0.67.' } },

      { h: 'Prevalence changes precision', md: `Sensitivity and specificity describe the model's behaviour within each true class. Precision mixes in how common the positive class is. Run the same model on a population where only 0.5% have the condition.

Out of 10,000 people, 50 are positive and 9,950 negative.

- TP = 0.80 · 50 = 40.
- FP = 0.10 · 9,950 = 995.
- Precision = 40/(40 + 995) = 40/1,035 = **0.039**.

Same model, same sensitivity and specificity, yet precision falls from 29.6% to 3.9%: about 1 in 26 flags is real. This is Bayes' rule at work:

PPV = (sens · prev) / (sens · prev + (1 − spec) · (1 − prev))

- **sens** is sensitivity, **spec** specificity, **prev** the prevalence.
- The numerator is the share of the population that is a true positive; the denominator is everyone flagged, true and false.

Consequences for practice:

- A model validated in a specialist clinic, where prevalence is high, will have much lower precision when used for population screening.
- Precision, F1 and precision-recall curves must be reported together with the prevalence of the evaluation data, and they do not transfer to settings with a different prevalence.
- Sensitivity, specificity and ROC curves do not depend on prevalence directly, which makes them portable across settings, though the model's behaviour itself can still shift between populations.

The same logic governs fraud and marketing. A fraud model with an excellent false positive rate of 1% still produces mostly false alarms if only 1 transaction in 1,000 is fraud.`,
        check: { q: 'A test with sensitivity 0.9 and specificity 0.9 is used where prevalence is 10%. What is its precision?', options: ['0.90', '0.50', '0.10', '0.82'], answer: 1, why: 'Per 1,000 people: TP = 0.9·100 = 90, FP = 0.1·900 = 90. Precision = 90/180 = 0.50.' } },

      { h: 'Thresholds and the cost of errors', md: `Most classifiers, including logistic regression, trees and forests, output a **score** such as a probability. A yes/no prediction comes from a threshold t: predict positive when score ≥ t. The default t = 0.5 is a convention, not a recommendation.

In the visual, move the threshold.

- **Lower t**: more people flagged. TP and FP both rise, FN falls. Recall up, precision usually down.
- **Higher t**: fewer, more confident flags. Precision usually up, recall down.

Choose t from the consequences. Assign a cost to each error type: c_FN for a missed case and c_FP for a false alarm. If the scores are **calibrated** probabilities (a score of 0.2 means a 20% chance), flagging a case with probability p costs (1 − p)·c_FP in expectation, and not flagging costs p·c_FN. Flag when p·c_FN > (1 − p)·c_FP, which rearranges to

t* = c_FP / (c_FP + c_FN)

If a missed cancer is judged nine times as costly as an unnecessary follow-up (c_FN = 9, c_FP = 1), then t* = 1/10 = 0.1: flag anyone with at least a 10% estimated risk. If a false alarm costs as much as a miss, t* = 0.5, and only then is the default right.

Two practical refinements.

- **Capacity constraints** often matter more than costs. If a retention team can call 1,000 customers a week, the threshold is whatever score the 1,000th customer has; the metric that matters is **precision at k**, the hit rate among the k cases you can act on.
- **Operational targets**: "recall at least 90%" for a screening test, or "no more than 20 alerts per ward per day". Choose the threshold on validation data to meet the target, then report test-set performance at that fixed threshold.

Never pick the threshold on the test set; it is a model setting like any other.`,
        check: { q: 'With calibrated probabilities, a false alarm costs 50 and a missed case costs 450. The cost-minimising threshold is…', options: ['0.5', '0.1', '0.9', '0.11'], answer: 1, why: 't* = c_FP/(c_FP + c_FN) = 50/500 = 0.1.' } },

      { h: 'ROC curves and AUC, worked by hand', md: `A **ROC curve** (receiver operating characteristic, a term from radar engineering) shows every threshold at once. For each threshold, plot the false positive rate on the x-axis and the true positive rate (recall) on the y-axis. Start at (0, 0), where nothing is flagged, and end at (1, 1), where everything is.

Eight patients with model scores, four positive (P) and four negative (N), sorted from highest score to lowest:

| Score | 0.90 | 0.80 | 0.70 | 0.55 | 0.50 | 0.40 | 0.30 | 0.20 |
|---|---|---|---|---|---|---|---|---|
| Label | P | P | N | P | N | N | P | N |

Lower the threshold past one score at a time. Each positive moves the curve up by 1/4 (one more of four positives caught); each negative moves it right by 1/4.

- Start (0, 0). Past 0.90 (P): (0, 0.25). Past 0.80 (P): (0, 0.50). Past 0.70 (N): (0.25, 0.50).
- Past 0.55 (P): (0.25, 0.75). Past 0.50 (N): (0.50, 0.75). Past 0.40 (N): (0.75, 0.75).
- Past 0.30 (P): (0.75, 1.00). Past 0.20 (N): (1.00, 1.00).

**AUC**, the area under the ROC curve, has a clean meaning: the probability that a randomly chosen positive gets a higher score than a randomly chosen negative (ties count half). Count the pairs. There are 4 × 4 = 16 positive-negative pairs.

- The positive at 0.90 outranks all 4 negatives: 4.
- The positive at 0.80 outranks all 4: 4.
- The positive at 0.55 outranks 0.50, 0.40 and 0.20: 3.
- The positive at 0.30 outranks only 0.20: 1.

AUC = (4 + 4 + 3 + 1)/16 = 12/16 = **0.75**. Adding up the area of the rectangles under the staircase gives the same number.

Reading AUC: 1.0 is a perfect ranking, 0.5 is what random scores achieve on average (the diagonal), and below 0.5 the scores are systematically backwards. AUC measures **ranking**, not calibration and not the quality of any single threshold. Two models with the same AUC can behave very differently at the threshold you actually use, so look at the curve in the region you care about, for example FPR below 10% for a screening test.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M80 270H320M80 270V30"/><path d="M380 270H620M380 270V30"/><path d="M80 270L320 30" stroke-dasharray="5 5"/><path d="M380 150H620" stroke-dasharray="5 5"/><polyline points="80,270 80,210 80,150 140,150 140,90 200,90 260,90 260,30 320,30" stroke="var(--fig-accent)" stroke-width="2.5"/><polyline points="440,30 500,30 500,110 560,90 560,126 560,150 620,132.9 620,150" stroke="var(--fig-accent-2)" stroke-width="2.5"/><g fill="var(--fig-accent-2)" stroke="none"><circle cx="440" cy="30" r="4"/><circle cx="500" cy="30" r="4"/><circle cx="500" cy="110" r="4"/><circle cx="560" cy="90" r="4"/><circle cx="560" cy="126" r="4"/><circle cx="560" cy="150" r="4"/><circle cx="620" cy="132.9" r="4"/><circle cx="620" cy="150" r="4"/></g><g fill="currentColor" stroke="none"><text x="200" y="292" text-anchor="middle">False positive rate</text><text x="500" y="292" text-anchor="middle">Recall</text><text x="20" y="150" transform="rotate(-90 20 150)" text-anchor="middle">True positive rate</text><text x="345" y="150" transform="rotate(-90 345 150)" text-anchor="middle">Precision</text><text x="76" y="284" text-anchor="end">0</text><text x="320" y="284" text-anchor="middle">1</text><text x="72" y="34" text-anchor="end">1</text><text x="380" y="284" text-anchor="middle">0</text><text x="620" y="284" text-anchor="middle">1</text><text x="372" y="34" text-anchor="end">1</text><text x="372" y="154" text-anchor="end">0.5</text><text x="150" y="60">ROC, AUC = 0.75</text><text x="210" y="200">random</text><text x="400" y="200">PR, AP = 0.83</text><text x="440" y="168">baseline = prevalence</text></g></svg>', caption: 'ROC curve (left) and precision-recall curve (right) for the eight scored patients. The dashed ROC diagonal is random ranking; the dashed PR line is the precision of flagging everyone, equal to the prevalence of 0.5.' },
        check: { q: 'Positive scores are [0.9, 0.4] and negative scores are [0.6, 0.2]. What is the AUC?', options: ['0.50', '0.75', '1.00', '0.25'], answer: 1, why: 'Pairs: 0.9 beats 0.6 and 0.2 (2), 0.4 beats 0.2 but not 0.6 (1). 3 of 4 pairs: 0.75.' } },

      { h: 'Precision-recall curves for rare positives', md: `The **precision-recall (PR) curve** plots precision against recall as the threshold falls. For the eight patients, flagging the top k for k = 1 to 8 gives:

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Recall | 0.25 | 0.50 | 0.50 | 0.75 | 0.75 | 0.75 | 1.00 | 1.00 |
| Precision | 1.00 | 1.00 | 0.67 | 0.75 | 0.60 | 0.50 | 0.57 | 0.50 |

Unlike ROC, the PR curve is not monotone: precision can rise again when a positive is added (k = 4 and k = 7). Its summary is **average precision** (AP), the precision at each positive weighted by the increase in recall it brings:

AP = Σₖ (Rₖ − Rₖ₋₁) · Pₖ = 0.25·1.00 + 0.25·1.00 + 0.25·0.75 + 0.25·0.571 = **0.830**

This is how scikit-learn's average_precision_score computes it. The baseline is no longer 0.5: a random ranking has precision equal to the prevalence everywhere, so here the baseline is 0.5 only because half the patients are positive. With 1% prevalence the baseline AP is 0.01.

Why use PR as well as ROC? When positives are rare, the FPR has a huge denominator. A model that produces 1,000 false alarms among a million negatives has an FPR of 0.001, a point that looks excellent on a ROC plot, while precision may be terrible. The PR curve puts the false alarms in direct comparison with the true positives, which is what a clinician reviewing alerts or an analyst investigating fraud experiences. Rule of thumb: ROC AUC for comparing ranking quality in a prevalence-independent way; PR curves and AP when positives are rare and the cost of reviewing flags matters. Report both, with the prevalence.

~~~python
import numpy as np
from sklearn.metrics import (confusion_matrix, classification_report, roc_auc_score,
                             roc_curve, average_precision_score, precision_recall_curve)
y = np.array([1, 1, 0, 1, 0, 0, 1, 0])
s = np.array([0.9, 0.8, 0.7, 0.55, 0.5, 0.4, 0.3, 0.2])
print(roc_auc_score(y, s), average_precision_score(y, s))   # 0.75 0.830...
fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
prec, rec, thr_pr = precision_recall_curve(y, s)
print(confusion_matrix(y, (s >= 0.5).astype(int)))           # rows: true 0, true 1
~~~

Note scikit-learn's confusion_matrix orders rows and columns by label, so for labels 0 and 1 the top-left cell is TN, not TP.`,
        check: { q: 'Two fraud models have ROC AUC 0.95 and 0.96 on data with 0.1% fraud. To judge which is better for analysts reviewing flags, you should also look at…', options: ['Accuracy', 'The precision-recall curves and average precision', 'Training time only', 'The number of features'], answer: 1, why: 'With rare positives, ROC differences can hide large differences in precision, which determines how many flags are worth reviewing.' } },

      { h: 'Honest validation schemes and regression metrics', md: `A metric is only as good as the data it is computed on. Choose the validation scheme that matches deployment.

- **Hold-out**: one train/validation/test split. Simple; noisy for small data.
- **k-fold cross-validation**: cut the training data into k folds (5 or 10), train on k − 1, score on the held-out fold, rotate, and average. Every row is used for validation exactly once. Report the mean and the spread across folds.
- **Stratified k-fold**: keeps the class proportions in every fold. Use it for classification, essential when positives are rare.
- **Group k-fold**: keeps all rows of a patient, customer or hospital in the same fold.
- **Time-series split**: always train on the past and validate on the period after it.
- **Nested cross-validation**: an inner loop chooses hyperparameters, an outer loop estimates the performance of the whole tuning procedure. Use it when you must report an unbiased estimate without a separate test set.

~~~python
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y        # scikit-learn codes benign as 1; flip so 1 = malignant, the class recall and precision are about
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
res = cross_validate(RandomForestClassifier(n_estimators=200, random_state=0), X, y, cv=cv,
                     scoring=['roc_auc', 'average_precision', 'recall', 'precision'])
for k in ['test_roc_auc', 'test_average_precision', 'test_recall', 'test_precision']:
    print(k, res[k].mean().round(3), '+/-', res[k].std().round(3))
~~~

Any preprocessing (scaling, imputation, feature selection, resampling for imbalance) must happen inside each training fold. Put it in a Pipeline and pass the pipeline to cross_validate; that is what guarantees it.

For **regression**, the three standard metrics:

- **MAE** = (1/n) Σ |yᵢ − ŷᵢ|, in the target's units, robust to outliers. "We are off by 3.1 days on average."
- **RMSE** = √((1/n) Σ (yᵢ − ŷᵢ)²), also in the target's units, penalises large errors more. RMSE ≥ MAE always; a big gap means a few large errors.
- **R²** = 1 − SSE/SST, the share of variance explained relative to predicting the mean.

Example: errors of 1, −1, 2 and −6. MAE = (1 + 1 + 2 + 6)/4 = 2.5. RMSE = √((1 + 1 + 4 + 36)/4) = √10.5 = 3.24. The one large error lifts RMSE well above MAE.

Finally, beyond ranking: if people will read the scores as risks, check **calibration**, whether predicted probabilities match observed frequencies, with a reliability plot. A model can have an excellent AUC and badly calibrated probabilities.`,
        check: { q: 'Errors on four predictions are 2, −2, 2 and −2. What are MAE and RMSE?', options: ['2 and 2', '0 and 2', '2 and 4', '2 and 1.41'], answer: 0, why: 'All absolute errors are 2, so MAE = 2; all squared errors are 4, so RMSE = √4 = 2. Equal MAE and RMSE mean equally sized errors.' } },

      { h: 'How evaluation choices play out in industry', md: `**Medicine.** Screening and diagnostic models are described by sensitivity and specificity at a stated operating point, with confidence intervals, because clinicians and regulators think in those terms. ROC AUC is reported for discrimination and a calibration plot for risk scores. Deployment usually involves choosing an operating point with clinicians: a high-sensitivity threshold to rule a condition out, a high-specificity one to rule it in. Prospective evaluation, scoring patients as they arrive rather than on historical data, is the strongest evidence, because it captures shifts between the development data and the real population.

**Business.** Campaigns, fraud queues and credit reviews are constrained by capacity, so the key numbers are **precision at k** and **lift**: how many times more positives the model's top k contain compared with random selection. In the loan example from the previous lesson, the top 15% of applications held 49% of the defaults, a lift of 49/15 ≈ 3.3. Costs are explicit and often monetary, so threshold choice can be framed as expected profit: value of a true positive times TP, minus cost of action times everyone flagged.

**Everywhere.** Write down, before modelling, the metric and the threshold rule you will use to decide. Compare against a baseline. Evaluate on a split that respects time and groups. Report uncertainty across folds or with bootstrap intervals. Then, after deployment, keep computing the same metrics on new data, because performance on the day of launch is not performance six months later.`,
        check: { q: 'A marketing model\'s top 10% of customers contain 30% of all responders. Its lift in the top decile is…', options: ['0.3', '3', '30', '10'], answer: 1, why: 'Lift = share of positives captured / share of population targeted = 30%/10% = 3.' } },
    ],
    caseStudy: { title: 'Choosing an operating point for a sepsis alert', domain: 'medicine', md: `A hospital with about 20,000 adult ward admissions a year wants an electronic alert that warns nurses when a patient may be developing sepsis. About 2% of admissions, 400 a year, develop sepsis on the ward. The data science team trains a gradient-boosted model on two earlier years of vital signs and laboratory results, validates on the following year, and gets a ROC AUC of 0.85 and an average precision of 0.21 (against a baseline of 0.02, the prevalence).

The AUC says the model ranks well. It does not say how to use it. The team prepares two candidate operating points from the validation year and translates them into a typical year of 20,000 admissions.

**Threshold A (high sensitivity)**: sensitivity 0.80, specificity 0.85.
- TP = 0.80 · 400 = 320 cases caught, 80 missed.
- FP = 0.15 · 19,600 = 2,940 false alarms.
- Alerts = 3,260 a year, about 9 a day. Precision = 320/3,260 = 9.8%: roughly 1 alert in 10 is real.

**Threshold B (high specificity)**: sensitivity 0.60, specificity 0.95.
- TP = 240 caught, 160 missed.
- FP = 0.05 · 19,600 = 980.
- Alerts = 1,220 a year, about 3.3 a day. Precision = 240/1,220 = 19.7%: about 1 in 5.

Nurses on the review panel point out that alert fatigue is real: when most alerts are false, staff start to ignore them, which quietly lowers the effective sensitivity of any threshold. Doctors point out that 80 extra missed cases a year (160 versus 80) is a serious cost.

The hospital chooses a two-tier design. Scores above threshold B trigger an urgent bedside review; scores between A and B add the patient to a list checked by the rapid-response nurse twice per shift. Before launch, the team checks calibration and finds the model over-estimates risk in the top decile, so the displayed number is described as a priority level rather than a probability.

The plan also commits to monitoring the same confusion-matrix counts monthly after launch, by ward, because changes in coding practice, case mix or the alert itself (treatment started earlier changes outcomes) can all shift performance away from the validation figures.` },
    mistakes: [
      'Reporting accuracy on imbalanced data. Show the confusion matrix, recall and precision of the positive class, and the baseline.',
      'Quoting precision or average precision without the prevalence of the evaluation data, or assuming they transfer to a population with a different prevalence.',
      'Using the default 0.5 threshold without thinking. Choose the threshold on validation data from costs, capacity or an operational target.',
      'Treating ROC AUC as the whole story. It measures ranking only; check the curve at your operating region, the PR curve for rare positives, and calibration for risk scores.',
      'Selecting the threshold or the model on the test set, which makes the reported numbers optimistic.',
      'Fitting preprocessing or oversampling outside cross-validation folds. Put every step in a Pipeline.',
    ],
    interview: [
      { q: 'Explain precision and recall to a hospital manager.', a: 'Recall is the share of patients who truly have the condition that the system flags: of 100 real cases, how many do we catch. Precision is the share of flagged patients who truly have it: of 100 alerts, how many are real. Lowering the alert threshold catches more cases but produces more false alarms, so we choose the trade-off based on what a missed case and an unnecessary review each cost.' },
      { q: 'What does ROC AUC mean, and when can it mislead?', a: 'It is the probability that a randomly chosen positive is scored above a randomly chosen negative, a measure of ranking quality independent of threshold and prevalence. It can mislead when positives are very rare, because a tiny FPR can still mean many false alarms relative to true positives; when only one region of the curve matters; and when people need calibrated probabilities, which AUC ignores. I add the PR curve, metrics at the chosen operating point and a calibration plot.' },
      { q: 'How would you choose a classification threshold?', a: 'From the decision it drives. With calibrated probabilities and known costs, the expected-cost threshold is c_FP/(c_FP + c_FN). With a capacity limit, I pick the score of the k-th case and report precision at k. With an operational target such as 90% recall, I find the threshold that meets it on validation data. Then I fix it and report test performance at that threshold.' },
      { q: 'Your model has 0.92 AUC in development but the clinical team says most alerts are false. What could explain it?', a: 'Likely a combination of low prevalence, which makes precision low even with good sensitivity and specificity; a threshold chosen for sensitivity; and possibly a shift between development and deployment populations or label definitions. I would compute the confusion matrix on live data, the prevalence, and precision at the current threshold, then revisit the operating point with the team.' },
      { q: 'When would you use group k-fold or a time-series split instead of ordinary k-fold?', a: 'Group k-fold when multiple rows belong to the same entity, such as patients, customers or devices, so the model cannot score well by recognising the entity. A time-series split when the model will predict the future and the data drift over time, so validation always uses periods after the training data. Ordinary shuffled k-fold assumes independent rows and would be optimistic in both cases.' },
    ],
    keyPoints: [
      'Accuracy hides error types and is misleading when classes are imbalanced; always compare with the majority baseline.',
      'Precision = TP/(TP + FP), recall = TP/(TP + FN), specificity = TN/(TN + FP), F1 = harmonic mean of precision and recall.',
      'Precision depends on prevalence: the same sensitivity and specificity give far lower precision in a low-prevalence population.',
      'Choose the threshold from costs (t* = c_FP/(c_FP + c_FN) for calibrated probabilities), capacity or an operational target, on validation data.',
      'ROC AUC is the probability a positive outranks a negative; PR curves and average precision are more informative when positives are rare.',
      'Validate with schemes that match deployment (stratified, grouped, time-based), keep preprocessing inside folds, and report MAE or RMSE in real units for regression.',
    ],
    quiz: [
      { q: 'In the worked screening matrix (TP 40, FN 10, FP 95, TN 855), what is the specificity?', options: ['0.80', '0.90', '0.296', '0.988'], answer: 1, why: 'Specificity = TN/(TN + FP) = 855/950 = 0.90.' },
      { q: 'Precision is 0.5 and recall is 1.0. F1 is…', options: ['0.75', '0.667', '0.5', '1.0'], answer: 1, why: 'F1 = 2·0.5·1/(0.5 + 1) = 1/1.5 = 0.667, below the arithmetic mean of 0.75.' },
      { q: 'Lowering the decision threshold will…', options: ['Never change recall', 'Increase or keep recall, and usually lower precision', 'Always increase precision', 'Reduce the number of flags'], answer: 1, why: 'More cases are flagged, so TP cannot fall; FP usually rises faster.' },
      { q: 'A model\'s scores are reversed (multiplied by −1). Its ROC AUC goes from 0.80 to…', options: ['0.80', '0.20', '0.50', '−0.80'], answer: 1, why: 'Every correctly ordered pair becomes incorrectly ordered, so AUC becomes 1 − 0.80 = 0.20.' },
      { q: 'With 2% prevalence, the average precision of a random ranking is about…', options: ['0.5', '0.02', '0.98', '0'], answer: 1, why: 'Random flags have precision equal to the prevalence at every recall level.' },
      { q: 'You oversample the positive class on the full dataset, then run 5-fold cross-validation. The scores will be…', options: ['Unbiased', 'Optimistic, because copies of the same positive rows land in both training and validation folds', 'Pessimistic', 'Identical to the test score'], answer: 1, why: 'Duplicated rows leak across folds; resampling must happen inside each training fold.' },
      { q: 'Regression errors are 0, 0, 0 and 8. Which is true?', options: ['MAE = 2 and RMSE = 4', 'MAE = 4 and RMSE = 2', 'MAE = RMSE = 2', 'MAE = 8 and RMSE = 8'], answer: 0, why: 'MAE = 8/4 = 2; RMSE = √(64/4) = √16 = 4. The single large error doubles RMSE relative to MAE.' },
    ],
    practice: { type: 'code',
      prompt: `Implement the evaluation tools from this lesson with numpy and check them against scikit-learn. The positive class is 1 and "predicted positive" means score >= threshold.

1. **confusion(y_true, y_pred)**: return the tuple (tp, fp, fn, tn) as Python ints.
2. **roc_points(y_true, scores)**: return (fpr, tpr) as numpy arrays. Start with the point (0, 0), then add one point for each **distinct** score taken as the threshold, from the highest to the lowest. Tied scores therefore move the curve diagonally in a single step.
3. **auc(fpr, tpr)**: the area under the curve by the trapezoidal rule.
4. **threshold_for_recall(y_true, scores, target)**: the **highest** distinct score t such that predicting score >= t gives recall >= target.

The tests use the eight patients from the lesson, then random data with tied scores.`,
      starter: `import numpy as np

def confusion(y_true, y_pred):
    pass

def roc_points(y_true, scores):
    pass

def auc(fpr, tpr):
    pass

def threshold_for_recall(y_true, scores, target):
    pass
`,
      tests: `import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
y = np.array([1, 1, 0, 1, 0, 0, 1, 0])
s = np.array([0.9, 0.8, 0.7, 0.55, 0.5, 0.4, 0.3, 0.2])
assert confusion(y, (s >= 0.5).astype(int)) == (3, 2, 1, 2)
yt = np.array([1]*50 + [0]*950); yp = np.array([1]*40 + [0]*10 + [1]*95 + [0]*855)
assert confusion(yt, yp) == (40, 95, 10, 855)
fpr, tpr = roc_points(y, s)
assert np.allclose(fpr, [0, 0, 0, .25, .25, .5, .75, .75, 1])
assert np.allclose(tpr, [0, .25, .5, .5, .75, .75, .75, 1, 1])
assert abs(auc(fpr, tpr) - 0.75) < 1e-12
assert threshold_for_recall(y, s, 0.75) == 0.55
assert threshold_for_recall(y, s, 1.0) == 0.3
assert threshold_for_recall(y, s, 0.5) == 0.8
rng = np.random.default_rng(5)
yr = rng.integers(0, 2, 400); sr = np.round(np.clip(0.3 * yr + rng.normal(0.4, 0.25, 400), 0, 1), 1)
f2, t2 = roc_points(yr, sr)
skf, skt, _ = roc_curve(yr, sr, drop_intermediate=False)
assert np.allclose(f2, skf) and np.allclose(t2, skt)
assert abs(auc(f2, t2) - roc_auc_score(yr, sr)) < 1e-12
print('All tests passed!')
` },
    reading: [
      { title: 'An introduction to ROC analysis', by: 'Tom Fawcett, Pattern Recognition Letters 27 (2006)', note: 'A clear tutorial on ROC curves, AUC and how to compute them from ranked scores.' },
      { title: 'The relationship between Precision-Recall and ROC curves', by: 'Jesse Davis and Mark Goadrich (ICML 2006)', note: 'Explains why PR curves are more informative under class imbalance and how the two curves relate.' },
      { title: 'scikit-learn User Guide: Metrics and scoring', by: 'scikit-learn developers', note: 'Definitions of every metric used here, including average precision and the cross-validation scoring interface.' },
    ],
  },
};
