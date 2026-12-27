=== why | Two agents, two prices
An estate agent has to suggest a price for a flat of 80 square metres, 4,000 metres from the city centre. She looks for the five most similar homes that were sold this year and takes their average price. Her colleague follows the same plan with the same list of 400 sales. Their answers differ by almost 30,000 euros.

```python
import numpy as np
rng = np.random.default_rng(3)
n = 400
size = rng.uniform(35, 140, n).round()                    # square metres
metres = rng.uniform(300, 12000, n).round()               # distance to the centre
price = (60 + 3.2 * size - 0.009 * metres + rng.normal(0, 14, n)).round()   # thousands
homes = np.column_stack([size, metres])
flat = np.array([80, 4000])                               # the flat to value

def five_nearest(data, q):
    d = np.sqrt(((data - q) ** 2).sum(axis=1))
    return np.argsort(d)[:5]

raw = five_nearest(homes, flat)
s = homes.std(axis=0)
fair = five_nearest(homes / s, flat / s)
print("first agent,  sizes:", size[raw], " mean price:", price[raw].mean())
print("second agent, sizes:", size[fair], " mean price:", price[fair].mean())
print("fair price in this invented town:", 60 + 3.2 * 80 - 0.009 * 4000)
```

Look at the sizes. The first agent's "similar" homes include one of 42 and one of 119 square metres. The distances in metres are numbers in the thousands, so they decided everything, and size was ignored. The second agent put both columns on the same scale first. He found homes that really are similar.

The data is invented, so we know the fair price: 280 thousand euros. The second agent is close to it.

Predicting from similar cases is a machine learning method called **k-nearest neighbours**. Using it well means answering three questions: what does "similar" mean, how many cases should you ask, and when does similarity stop working?

!def k-nearest neighbours (k-NN) | A supervised learning method that predicts the label of a new case from the k training cases with the smallest distance to it. For classification it returns the most common label among them; for regression it returns their mean value.

?check | Why did the first agent get a poor estimate? | She looked at too few sales | Her distance was decided by one column with large numbers | She used the mean, and the mean is never a good summary of the prices that homes are sold for | She used sales from another town | 1 | The metres have a spread of thousands and the square metres a spread of tens. Without scaling, size had almost no influence on who counted as similar.

=== near | Ask the nearest cases
Take a problem that is small enough for a pencil. A clinic wants to know which patients may miss an appointment, so that it can call them the day before. For six past patients it knows two things: how many days they waited for the appointment, and how many appointments they missed earlier.

| Patient | Days waited | Earlier misses | What happened |
|---|---|---|---|
| Ana | 2 | 0 | came |
| Ben | 4 | 1 | came |
| Cem | 9 | 3 | missed |
| Dia | 7 | 3 | missed |
| Eve | 6 | 5 | missed |
| Fay | 2 | 2 | came |

A new patient has waited 6 days and has missed 2 appointments. Who is most like this patient? Draw each patient as a point and measure the straight line between the points. Square the difference in each feature, add the squares and take the square root. This is the **Euclidean distance**.

```python
import numpy as np
names = ["Ana", "Ben", "Cem", "Dia", "Eve", "Fay"]
X = np.array([[2, 0], [4, 1], [9, 3], [7, 3], [6, 5], [2, 2]])   # days waited, earlier misses
new = np.array([6, 2])
diff = X - new
d = np.sqrt((diff ** 2).sum(axis=1))
for i in np.argsort(d):
    print(f"{names[i]}  difference {diff[i]}  distance {d[i]:.2f}")
```

Check one by hand. Ben differs by 2 days and 1 miss: √(2² + 1²) = √5 = 2.24. Dia is the nearest, at √2 = 1.41.

!def Euclidean distance | The length of the straight line between two cases. It is the square root of the sum of the squared differences between their feature values.

!formula Euclidean distance | `d(a, b) = √((a₁ − b₁)² + (a₂ − b₂)² + ... + (aₚ − bₚ)²)`, where a and b are two cases, aⱼ and bⱼ are their values for feature j, and p is the number of features.

?check | A patient waited 9 days and has 6 earlier misses. How far is this from (6, 2)? | 5 | 7, because the differences 3 and 4 are added together | 25 | 3.5 | 0 | The differences are 3 and 4. The squares are 9 and 16, their sum is 25 and its root is 5.

---
Now let the neighbours vote. Choose a number k, take the k nearest cases and predict the label that most of them have.

```anim Three neighbours vote
X = np.array([[2, 0], [4, 1], [9, 3], [7, 3], [6, 5], [2, 2]]); q = np.array([6, 2]); nm = ["Ana", "Ben", "Cem", "Dia", "Eve", "Fay"]; d = np.sqrt(((X - q) ** 2).sum(1)); t = pd.DataFrame(X, columns=["days", "misses"], index=nm); o = np.argsort(d)
F("Six past patients, and a new one who waited 6 days and missed 2 appointments.", T("X, new"), P("known", t), P("new", pd.DataFrame([q], columns=["days", "misses"], index=["new"]), hl=True))
F("Subtract the new patient from every row and square the differences.", T("(X - new) ** 2"), P("squares", pd.DataFrame((X - q) ** 2, columns=["days", "misses"], index=nm)))
F("Add each row and take the root. Now every patient has one number: the distance.", T("np.sqrt(((X - new) ** 2).sum(axis=1))"), P("distance", pd.DataFrame({"d": d.round(2)}, index=nm)))
F("Sort by distance and keep the first three.", T("np.argsort(d)[:3]"), P("sorted", pd.DataFrame({"d": d[o].round(2)}, index=[nm[i] for i in o]), hl=np.arange(6) .reshape(-1, 1) < 3))
F("Their labels vote: two missed, one came. The prediction is 'will miss'.", T("k = 3"), P("labels", pd.DataFrame({"label": ["missed", "came", "missed"]}, index=["Dia", "Ben", "Eve"]), hl=np.array([[1], [0], [1]], bool)), O("→"), P("prediction", "will miss", mark=True))
```

```figure With k = 3, the circle holds two who missed and one who came
X = np.array([[2, 0], [4, 1], [9, 3], [7, 3], [6, 5], [2, 2]]); y = np.array([0, 0, 1, 1, 1, 0]); nm = ["Ana", "Ben", "Cem", "Dia", "Eve", "Fay"]
fig, ax = plt.subplots(figsize=(5.8, 4)); a = np.linspace(0, 2 * np.pi, 200); ax.fill(6 + 3.04 * np.cos(a), 2 + 3.04 * np.sin(a), color="#EAF0FF", zorder=0); ax.plot(6 + 3.04 * np.cos(a), 2 + 3.04 * np.sin(a), color="#2F5BD3", lw=1.2)
for v, c, m, l in [(0, "#1F8A4F", "o", "came"), (1, "#B42318", "s", "missed")]: ax.scatter(*X[y == v].T, color=c, marker=m, s=60, label=l, zorder=3)
for n, p in zip(nm, X): ax.text(p[0] + .2, p[1] + .16, n, fontsize=10)
ax.scatter(6, 2, marker="*", s=190, color="#16171B", zorder=4, label="new patient"); ax.set_aspect("equal"); ax.set_xlim(1, 11.6); ax.set_ylim(-1.4, 5.8); ax.set_xlabel("days waited", fontsize=10); ax.set_ylabel("earlier misses", fontsize=10)
ax.legend(fontsize=9, frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False); ax.set_title("Two of the three nearest patients missed", fontsize=11, loc="left")
```

Notice that Cem lies just outside the circle. With k = 4 he would join the vote.

!def Majority vote | The rule that assigns a new case to the class that occurs most often among its k nearest neighbours.

?check | The five nearest patients, from near to far, are: missed, came, came, missed, came. What does k-NN predict with k = 3? | Missed, since the nearest one missed | Came | It is a tie | Missed, because two of all the five neighbours in the list missed their appointment | 1 | Only the first three count: missed, came, came. Two of three came.

---
A vote throws information away. "Two of three" and "three of three" give the same prediction, but not the same confidence. Keep the **share** of neighbours with the label. It is a simple estimate of the probability.

```python
import numpy as np
X = np.array([[2, 0], [4, 1], [9, 3], [7, 3], [6, 5], [2, 2]])
y = np.array([0, 0, 1, 1, 1, 0])              # 1 = missed the appointment
def share(X, y, q, k):
    d = np.sqrt(((X - q) ** 2).sum(axis=1))
    near = np.argsort(d, kind="stable")[:k]   # positions of the k smallest distances
    return y[near].mean()                     # share of neighbours with label 1
new = np.array([6, 2])
for k in [1, 3, 5, 6]:
    s = share(X, y, new, k)
    print(f"k = {k}: share missed {s:.2f} ->", "will miss" if s > 0.5 else "will come")
```

The whole model is three lines. With k = 6 all six patients vote, so every new patient would get the same answer.

The share lets you choose a threshold, as in lesson 4. A phone call is cheap and an empty hour of a doctor is not. The clinic may therefore call everyone with a share of 0.3 or more. Remember that the share is rough: with k = 3 it can only be 0, 0.33, 0.67 or 1.

?check | With k = 10, four neighbours missed. The clinic calls everyone with a share of at least 0.3. What happens? | No call, since most neighbours came | No call, because k-NN gives only labels and has no way to express a probability | The patient gets a call | The model needs k = 3 first | 2 | The share is 0.4, which is above 0.3. The threshold follows the costs, not the majority.

---
Now a larger set: 900 invented patients, with the waiting time in days and the travel distance in kilometres. Patients who waited more than 14 days **and** live more than 8 km away often miss the appointment. Both features are divided by their largest possible value, so they run from 0 to 1.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
rng = np.random.default_rng(1)
n = 900
days = rng.uniform(0, 30, n)
km = rng.uniform(0, 25, n)
risk = np.where((days > 14) & (km > 8), 0.8, 0.12)          # a corner, not a straight line
y = (rng.random(n) < risk).astype(int)
X = np.column_stack([days / 30, km / 25])                   # both from 0 to 1
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

model = KNeighborsClassifier(n_neighbors=15).fit(Xa, ya)
print("always 'comes':", round(1 - yb.mean(), 3))
print("15 neighbours: ", round(model.score(Xb, yb), 3))

def share(X, y, q, k):
    d = np.sqrt(((X - q) ** 2).sum(axis=1))
    return y[np.argsort(d, kind="stable")[:k]].mean()
hand = np.array([share(Xa, ya, q, 15) for q in Xb])
lib = model.predict_proba(Xb)[:, 1]
print("largest gap between our shares and scikit-learn's:", abs(hand - lib).max().round(6))
```

The baseline, which always says "comes", is right for **64%** of the test patients. The neighbours are right for **86%**. Our three lines and scikit-learn give the same shares.

Notice what `fit` had to learn: no weights, no steps, no loss. It only **stores** the training data, and may build an index to search it faster. All the work happens when you ask, so k-NN is called a **lazy learner**. It never assumes a line or any other shape, so it can follow a corner-shaped rule.

!def Lazy learner | A learning method that only stores the training cases during training and postpones all calculation until a prediction is requested. It is also called instance-based learning.

?check | What does k-NN learn during `fit`? | A weight for every feature | The best value of k, found with the training labels | It stores the training cases | A straight border between the two classes | 2 | There are no weights to learn. k is a setting that you choose, and the border follows from the stored cases.

!key Predict from the nearest cases | k-NN stores the training cases. For a new case it takes the k smallest distances and returns the majority label or the share of votes.

---
drill | near

=== distance | What does "similar" mean?
k-NN has no other knowledge than its distance. If the distance is wrong for the problem, the neighbours are wrong. So choose it on purpose.

Two distances are the most common for numbers:

- **Euclidean**: square the gaps, add, take the root. One large gap counts more than several small ones.
- **Manhattan**: add the gaps without squaring.

```python
import numpy as np
a = np.array([3, 5, 2])
for name, b in [("one big gap", np.array([3, 5, 8])), ("three small gaps", np.array([5, 7, 4]))]:
    gap = np.abs(a - b)
    print(f"{name:17} {gap}  Euclidean {np.sqrt((gap ** 2).sum()):.2f}  Manhattan {gap.sum()}")
```

For Manhattan the two cases are equally far. For Euclidean, three gaps of 2 are nearer than one gap of 6. Use Manhattan when one extreme value in one feature should not decide everything, for example when a sensor sometimes jumps. In scikit-learn you write `metric="manhattan"`.

!def Manhattan distance | The sum of the absolute differences between the feature values of two cases.

?check | Two machines differ by 1, 2 and 2 in three features. What are the two distances? | Euclidean 5, Manhattan 3 | Euclidean 3, Manhattan 5 | Both are 5, because the same three gaps are used in both of the formulas | Euclidean 9, Manhattan 5 | 1 | Euclidean: √(1 + 4 + 4) = 3. Manhattan: 1 + 2 + 2 = 5.

---
**Scaling decides who is near.** A gap of 10 is large for a temperature and tiny for a salary. The distance only sees numbers, so the feature with the widest spread wins, whether it matters or not.

```anim The same two machines, before and after scaling
q = np.array([3000, 2.0]); A = np.array([3010, 4.0]); B = np.array([3100, 2.1]); s = np.array([400, .5]); c = ["rpm", "vibration"]
F("A new machine and two known ones. A shakes twice as much. B is almost the same machine, only slightly faster.", T("new, A, B"), P("machines", pd.DataFrame([q, A, B], columns=c, index=["new", "A", "B"])))
F("Raw distances: only the speed counts. A looks ten times nearer than B.", T("np.sqrt(((x - new) ** 2).sum())"), P("distance to A", 10.2, hl=True), P("distance to B", 100.0))
F("Look at the spread of each feature in the training data.", T("X.std(axis=0)"), P("spread", pd.DataFrame([s], columns=c, index=["std"]), hl=True))
F("Divide each gap by the spread. Now a gap says 'how many typical steps'.", T("(x - new) / std"), P("gaps", pd.DataFrame([(A - q) / s, (B - q) / s], columns=c, index=["A", "B"])))
F("Scaled distances: B is near and A is far. This is what an engineer would say.", T("scaled"), P("distance to A", 4.0), P("distance to B", .32, mark=True))
```

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(6)
n = 600
rpm = rng.normal(3000, 400, n)                 # speed: the spread is hundreds
shake = rng.normal(2.0, 0.5, n)                # vibration in mm/s: the spread is half a unit
fault = ((shake > 2.3) & (rpm > 2700)).astype(int)
fault = np.where(rng.random(n) < 0.05, 1 - fault, fault)       # 5% wrong labels
X = np.column_stack([rpm, shake])
Xa, Xb, ya, yb = train_test_split(X, fault, test_size=0.3, random_state=0, stratify=fault)

raw = KNeighborsClassifier(9).fit(Xa, ya)
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(9)).fit(Xa, ya)
print("always 'no fault':", round(1 - yb.mean(), 3))
print("raw units:        ", round(raw.score(Xb, yb), 3))
print("scaled:           ", round(scaled.score(Xb, yb), 3))
```

In raw units, k-NN is worse than always saying "no fault". After scaling, it is right for **93%** of the machines.

!real A factory | A factory can compare the speed, heat and vibration of a running machine with earlier machines whose faults are known. The three sensors use different units, so the values must be scaled first.

Lesson 5 explains the different scalers. For k-NN, some scaling is almost always needed; the exception is when all features already share one meaningful unit, such as three lengths in centimetres.

!warn Scale with training rows only | A scaler that has seen the test rows leaks information about them. Put it in a pipeline: it then learns the mean and the spread from the training rows and applies the same two numbers to new rows.

?check | Features are income (spread 15,000) and age (spread 12). What happens without scaling? | Age has no real influence on the neighbours | Both features count equally | Income is ignored because its numbers are too large to compare | The model stops with an error | 0 | A normal gap in income is about a thousand times larger than one in age, so income alone decides who is near.

---
**Cosine distance: direction, not size.** Two customers can have the same taste while one buys for five times as many people. The **cosine distance** compares the *direction* of two rows of numbers and ignores their length:

!formula Cosine distance | `d(a, b) = 1 − (a₁b₁ + a₂b₂ + ... + aₚbₚ) / (length of a × length of b)`, where a and b are two rows with p numbers, and the length of a row is the square root of the sum of its squared numbers.

For counts, which are never negative, it is 0 when the rows are in the same proportion and 1 when they have nothing in common.

```python
import numpy as np
goods = ["bread", "milk", "nappies", "wine"]
ada = np.array([2, 2, 4, 0])         # items in one month
bo = np.array([10, 11, 19, 1])       # a large family: same taste, bigger baskets
cy = np.array([2, 1, 0, 3])          # a small basket: other taste
def euclid(a, b): return np.sqrt(((a - b) ** 2).sum())
def cosine(a, b): return 1 - a @ b / np.sqrt((a @ a) * (b @ b))
for name, other in [("Bo", bo), ("Cy", cy)]:
    print(f"Ada and {name}: Euclidean {euclid(ada, other):5.2f}   cosine distance {cosine(ada, other):.3f}")
```

Euclidean says that Ada is like Cy, because both baskets are small. Cosine says that Ada is like Bo, because both buy mainly nappies, with bread and milk.

Use cosine for counts and texts, where a long document should match a short one on the same subject. Do not use it when size matters: a flat of 40 square metres is not similar to one of 120.

!def Cosine distance | One minus the cosine of the angle between two rows of numbers. It depends only on the direction of the rows, not on their length.

!real A shop | A supermarket can use cosine distance to find customers with the same taste in small and large households, and send both the same offers.

?check | Customer A buys 1 tea and 2 coffees. Customer B buys 10 teas and 20 coffees. What is their cosine distance? | About 20 | 1 | 0.5, since B buys more of both products than A does | 0 | 3 | B's basket is ten times A's basket, in the same proportions. The direction is identical, so the distance is 0.

---
**Mixed features.** Real tables hold numbers, yes/no columns and categories. A practical method, known as **Gower distance**, turns each feature into a gap between 0 and 1. The range of a column is its largest value minus its smallest.

!def Gower distance | A distance for mixed features: the weighted mean of one gap for each feature, where the gap is the absolute difference divided by the range for a number, and 0 (equal) or 1 (different) for a category.

```python
import numpy as np, pandas as pd
cars = pd.DataFrame({"km": [40, 60, 150, 55], "age": [3, 5, 9, 4],
                     "fuel": ["petrol", "electric", "petrol", "diesel"],
                     "tow_bar": [1, 0, 1, 0]}, index=["A", "B", "C", "D"])      # km in thousands
new = {"km": 50, "age": 4, "fuel": "petrol", "tow_bar": 0}
parts = pd.DataFrame({
    "km": (cars["km"] - new["km"]).abs() / (cars["km"].max() - cars["km"].min()),
    "age": (cars["age"] - new["age"]).abs() / (cars["age"].max() - cars["age"].min()),
    "fuel": (cars["fuel"] != new["fuel"]).astype(float),
    "tow_bar": (cars["tow_bar"] != new["tow_bar"]).astype(float)})
parts["mean"] = parts.mean(axis=1)
print(parts.round(2))
w = np.array([3, 3, 3, 1])                    # the tow bar matters less for the price
print("weighted:", ((parts.iloc[:, :4] * w).sum(axis=1) / w.sum()).round(2).to_dict())
```

With equal weights, the diesel car D is the nearest. But a tow bar should not count as much as the fuel. With weights of 3, 3, 3 and 1, the petrol car A becomes the nearest, at 0.18.

A **weight** is a statement about what matters. Take it from people who know the subject, or test a few sets with cross-validation. Be careful with features such as postcode or nationality: by using them you decide that people should be judged by neighbours who share them. Data Science lesson 18 covers fairness.

?check | In a mixed distance, a category that differs has gap 1 and a number has gap difference ÷ range. Why divide by the range? | To make every gap a whole number | To give numbers more weight than categories | So that no gap can be larger than 1 among the known cases | To remove the need for training data, because the range is known before we collect it | 2 | The largest possible difference equals the range, so the gap lies between 0 and 1, like the gap of a category.

!key The distance is the model | Scale numbers with the training rows, use 0 or 1 for equal or different categories, and use cosine when proportions matter and size does not.

---
drill | distance

=== k | How many neighbours?
The number k controls how closely the model follows the training data. One neighbour may be wrong. All neighbours together say nothing about *this* case.

A farm tests its fields for a plant disease. The features are soil moisture and acidity, both already between 0 and 1. The real border is a wave, and 15% of the invented labels are wrong.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
rng = np.random.default_rng(2)
wet, acid = rng.uniform(0, 1, 800), rng.uniform(0, 1, 800)
sick = wet > 0.55 + 0.25 * np.sin(6 * acid)                # the true border is a wave
y = np.where(rng.random(800) < 0.15, ~sick, sick).astype(int)      # 15% wrong labels
X = np.column_stack([wet, acid])
Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
print("  k  training  validation")
for k in [1, 3, 9, 25, 75, 200, 480]:
    m = KNeighborsClassifier(k).fit(Xa, ya)
    print(f"{k:3}  {m.score(Xa, ya):8.3f}  {m.score(Xv, yv):10.3f}")
```

Notice where the validation column stops rising:

- **k = 1** is perfect on the training data. Each training case is its own nearest neighbour, so it finds its own label, wrong or not. On new fields it reaches only 74%.
- **k = 9 and k = 25** do best on new fields, at about 82%. The labels are 15% wrong, so nobody can expect more than about 85%.
- **k = 480** asks all training fields. It always gives the more common label.

A small k **overfits** and a very large k **underfits**, as in lesson 6. Note the direction: here the *smaller* number means the more complex model.

?check | A colleague reports 100% accuracy for k-NN with k = 1. What do you ask first? | How many features were used | Whether it was measured on the training data | Which distance was used, since only the Euclidean one can reach a perfect score | Whether k can be made even smaller | 1 | On its own training data, k = 1 finds each case itself. The score says nothing about new cases.

---
The coloured areas are the predictions of three models that were fitted on the same 480 fields. The dashed line is the true border.

```figure Small k gives islands, large k gives a border that is too stiff
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from matplotlib.colors import ListedColormap
rng = np.random.default_rng(2); wet, acid = rng.uniform(0, 1, 800), rng.uniform(0, 1, 800); sick = wet > 0.55 + 0.25 * np.sin(6 * acid); y = np.where(rng.random(800) < 0.15, ~sick, sick).astype(int)
Xa, _, ya, _ = train_test_split(np.column_stack([wet, acid]), y, test_size=0.4, random_state=0, stratify=y); g = np.linspace(0, 1, 90); A, W = np.meshgrid(g, g)
fig, ax = plt.subplots(1, 3, figsize=(7.4, 3), sharey=True)
for a, k, t in zip(ax, [1, 25, 200], ["k = 1: islands", "k = 25: close", "k = 200: too stiff"]):
    Z = KNeighborsClassifier(k).fit(Xa, ya).predict(np.column_stack([W.ravel(), A.ravel()])).reshape(A.shape)
    a.pcolormesh(A, W, Z, cmap=ListedColormap(["#EAF0FF", "#8A92A6"]), shading="nearest", rasterized=True); a.plot(g, .55 + .25 * np.sin(6 * g), color="#16171B", ls="--", lw=1.8)
    a.set_title(t, fontsize=11.5); a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.tick_params(labelsize=10); a.set_xlabel("acidity", fontsize=11); a.set_ylim(0, 1)
ax[0].set_ylabel("moisture", fontsize=11); ax[1].text(.5, .06, "healthy", fontsize=11, ha="center", color="#2F5BD3"); ax[1].text(.72, .84, "sick", fontsize=11, ha="center", color="#16171B")
```

With k = 1, every wrong label creates an island around itself. With k = 25, the neighbours outvote the wrong labels, and the border is close to the true wave. With k = 200, the group reaches so far that it covers both sides of the wave.

!def Decision boundary | The set of points in feature space where the predicted class changes from one class to another.

For k-NN the boundary can have any shape, and it becomes smoother as k grows.

A famous result explains why even k = 1 is not foolish. In 1967 Thomas Cover and Peter Hart proved that, as the amount of data grows without limit and under mild conditions, the error of one nearest neighbour is at most **twice** the smallest error that any model could reach. The data you have is limited, so choose k with care.

?check | You see many small islands on the map of predictions. What should you try? | A larger k | A smaller k | Removing the scaling, so that the largest feature can make the border smoother | More decimals in the features | 0 | Islands come from single training cases, often noisy ones. More neighbours outvote them.

---
**Choose k by cross-validation**, never by the training score and never by the test score. Put the scaler inside the pipeline, so that each fold learns its own scale.

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(2)
n = 500
wet, acid = rng.uniform(0, 1, n), rng.uniform(4, 8, n)         # acidity as a pH value
sick = wet > 0.55 + 0.25 * np.sin(1.5 * (acid - 4))
y = np.where(rng.random(n) < 0.15, ~sick, sick).astype(int)
X = np.column_stack([wet, acid])
folds = StratifiedKFold(5, shuffle=True, random_state=0)
for k in [1, 5, 15, 25, 45, 85, 155]:
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(k))
    s = cross_val_score(pipe, X, y, cv=folds)
    print(f"k = {k:3}: accuracy {s.mean():.3f}, standard error {s.std(ddof=1) / 5 ** 0.5:.3f}")
```

The best mean is at k = 25, but 15 and 45 are within one standard error. Any of them is a fair choice, and a larger k gives a smoother and more stable border.

Three practical rules:

1. Try values that grow in steps, such as 1, 3, 5, 9, 15, 25, 45. The difference between 24 and 25 is only noise.
2. A common first guess is the square root of the number of training rows: here √400 = 20. It is a place to start the search, not an answer.
3. The best k depends on the amount of data and the noise. Choose it again when the data grows.

?check | Accuracy in cross-validation: k = 5: 0.78, k = 15: 0.81, k = 45: 0.81, k = 155: 0.76. The standard error is about 0.01. Which reading is right? | Only k = 15 is correct | k = 5 is best because it is the smallest value that still asks more than one neighbour | All four are equally good | Both 15 and 45 are reasonable | 3 | They have the same score. 5 and 155 are lower by several standard errors.

---
**Ties.** With two classes and an even k, the vote can end 1 to 1. Then a program must choose somehow, and scikit-learn takes the class that comes first in sorted order. With two classes, use an odd k. With three or more classes a tie is always possible.

A second kind of tie is about distance: two cases can be equally far while only one place is left. scikit-learn's answer then depends on the order of the rows.

**Distance weights.** Should the fifth neighbour count as much as the first? With `weights="distance"` each neighbour votes with weight 1 ÷ distance. This also makes ties rare.

```anim One vote each, or a vote by distance
d = np.array([1.41, 2.24, 3.0, 3.16, 4.0]); w = 1 / d; nm = ["Dia", "Ben", "Eve", "Cem", "Fay"]; y = np.array([1, 0, 1, 1, 0])
F("The five nearest patients from the clinic, with their distances.", T("k = 5"), P("neighbours", pd.DataFrame({"distance": d, "missed": y}, index=nm)))
F("Equal votes: three of five missed.", T("y.mean()"), P("missed", y), O("→"), P("share", .6, hl=True))
F("Now give each one the weight 1 ÷ distance. Dia, the nearest, counts almost three times as much as Fay.", T("w = 1 / d"), P("weights", pd.DataFrame({"weight": w.round(3)}, index=nm), hl=np.array([[1], [0], [0], [0], [1]], bool)))
F("Add the weights of those who missed, and divide by all weights.", T("(w * y).sum() / w.sum()"), P("missed", round((w * y).sum(), 3)), O("÷"), P("all", round(w.sum(), 3)))
F("The weighted share is a little higher, because the nearest patient missed.", T("share"), P("share", round((w * y).sum() / w.sum(), 2), mark=True))
```

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
X = np.array([[2, 0], [4, 1], [9, 3], [7, 3], [6, 5], [2, 2]])
y = np.array([0, 0, 1, 1, 1, 0])
new = np.array([[6, 2]])
for k, w in [(2, "uniform"), (2, "distance"), (5, "uniform"), (5, "distance")]:
    m = KNeighborsClassifier(k, weights=w).fit(X, y)
    print(f"k = {k}, {w:8}: share missed {m.predict_proba(new)[0, 1]:.3f} -> class {m.predict(new)[0]}")
```

With k = 2 the equal vote is a tie, and class 0 wins only because it comes first. With weights, Dia is nearer than Ben and her label wins.

!def Distance weighting | A form of k-NN in which each neighbour's vote or value is multiplied by a weight that falls with its distance, usually 1 ÷ distance.

!formula Weighted share | `share = Σ wᵢ yᵢ / Σ wᵢ` with `wᵢ = 1 / dᵢ`, where dᵢ is the distance to neighbour i, yᵢ is its label (0 or 1, or a number for regression), and Σ adds over the k neighbours. A neighbour at distance 0 takes the whole vote.

!warn A perfect score that means nothing | With distance weights the training score is 100% for **any** k, as long as no two identical cases have different labels. Each training case is at distance 0 from itself and takes the whole vote.

?check | Neighbours at distances 1, 4 and 4 have the labels sick, healthy, healthy. What do the weights 1 ÷ distance give? | Healthy, because two votes always beat one | A tie | Sick, with 1 against 0.5 | Healthy, with 8 against 1 when the two distances are added | 2 | The weights are 1, 0.25 and 0.25. Sick has 1 and healthy has 0.5.

!key k balances noise against detail | A small k follows noise (high variance). A large k washes out real patterns (high bias). Choose k by cross-validation, and prefer an odd number for two classes.

---
drill | k

=== space | When everybody is far away
More features seem to make a better comparison. For distances, the opposite often happens. This problem is called the **curse of dimensionality**; a dimension is one feature.

Suppose the features are spread evenly from 0 to 1, and you want a box around the new case that holds 1% of all cases. With one feature, the box covers 1% of the range. With two, its side must be 0.1, since 0.1 × 0.1 = 0.01. With p features, the side is 0.01 to the power 1/p.

```python
import numpy as np
rng = np.random.default_rng(0)
print("features  side of the 1% box  nearest / farthest")
for p in [1, 2, 5, 10, 50, 200]:
    side = 0.01 ** (1 / p)
    ratios = []
    for _ in range(20):                                   # average of 20 trials
        X, q = rng.random((1000, p)), rng.random(p)
        d = np.sqrt(((X - q) ** 2).sum(axis=1))
        ratios.append(d.min() / d.max())
    print(f"{p:8}  {side:18.2f}  {np.mean(ratios):18.2f}")
```

With 10 features, the box needs 63% of the range of **every** feature to catch 1% of the cases. That is not a neighbourhood any more.

The last column shows a second effect: the distance to the nearest case divided by the distance to the farthest. With 2 features the nearest case is really near. With 200 features it is at 77% of the largest distance.

!def Curse of dimensionality | The problems that appear when the number of features grows: a fixed number of cases covers the space ever more thinly, and the distances from a point to its nearest and farthest cases become almost equal.

?check | With 50 independent features, the nearest of 1,000 cases is at 59% of the distance to the farthest. What does this mean for k-NN? | The nearest cases are hardly more similar than the others | The model becomes more exact, because each case is described in more detail than before | k must be 59 | The distances cannot be calculated | 0 | If near and far are almost the same, "nearest" carries little information.

---
```figure With 100 features, all distances are nearly the same
rng = np.random.default_rng(1); fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
for a, p, c in zip(ax, [2, 100], ["#2F5BD3", "#B42318"]):
    d = np.sqrt(((rng.random((2000, p)) - rng.random(p)) ** 2).sum(1)); d = d / d.max(); a.hist(d, bins=np.linspace(0, 1, 41), color=c); a.set_title(f"{p} features", fontsize=11.5); a.set_yticks([]); a.set_xlim(0, 1); a.set_xticks([0, .5, 1]); a.tick_params(labelsize=10)
    a.set_xlabel("distance ÷ largest distance", fontsize=10.5); a.spines[["top", "right", "left"]].set_visible(False)
ax[0].set_ylim(top=ax[0].get_ylim()[1] * 1.3); ax[1].set_ylim(top=ax[1].get_ylim()[1] * 1.3); ax[0].text(.02, ax[0].get_ylim()[1] * .97, "some cases\nare really near", fontsize=10, va="top"); ax[1].text(.03, ax[1].get_ylim()[1] * .97, "nobody\nis near", fontsize=10, va="top"); fig.tight_layout()
```

Notice that the left half of the second chart is empty: no case is closer than about 70% of the largest distance. Why does this happen? Each feature adds a random gap. Over many features, the gaps average out, so every sum is close to the same value.

The harm is clearest when the extra features have nothing to do with the answer. Three real measurements decide whether a machine fails. Then we add columns of pure noise:

```figure Every useless column makes the neighbours worse
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
P = [0, 5, 10, 20, 40, 80, 160]; K = np.zeros(7); L = np.zeros(7)
for s in range(6):
    rng = np.random.default_rng(s); R = rng.normal(size=(700, 3)); N = rng.normal(size=(700, 160)); y = (R.sum(1) + rng.normal(0, .7, 700) > 0).astype(int)
    for i, p in enumerate(P):
        X = np.column_stack([R, N[:, :p]]); K[i] += KNeighborsClassifier(15).fit(X[:350], y[:350]).score(X[350:], y[350:]) / 6; L[i] += LogisticRegression(C=.1).fit(X[:350], y[:350]).score(X[350:], y[350:]) / 6
fig, ax = plt.subplots(figsize=(6.2, 3.1)); ax.plot(P, L * 100, color="#8A92A6", lw=2, marker="o", ms=4); ax.plot(P, K * 100, color="#2F5BD3", lw=2.6, marker="o", ms=5)
ax.text(100, L[5] * 100 + 1.6, "logistic regression", fontsize=10, color="#16171B", ha="center"); ax.text(100, K[5] * 100 - 5.2, "15 neighbours", fontsize=10, color="#2F5BD3", weight="bold", ha="center"); ax.set_ylim(50, 95); ax.set_xlabel("useless columns added to 3 real ones", fontsize=10.5); ax.set_ylabel("test accuracy (%)", fontsize=10.5)
ax.set_title("k-NN cannot ignore a useless column", fontsize=11.5, loc="left"); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=10)
```

Logistic regression can give a useless column a weight near zero. k-NN has no weights, so each column counts fully in the distance. In this test, k-NN starts at **87%** and falls to **59%** with 160 useless columns.

?check | Why do useless columns hurt k-NN more than logistic regression? | k-NN is slower | Logistic regression removes all columns with a small spread before it starts | Useless columns always have a wide spread | k-NN counts every scaled column equally in the distance | 3 | Logistic regression can learn a small weight for a column. k-NN has nothing to learn, so noise enters every distance.

---
**What to do.** Three remedies, from simple to advanced:

1. **Drop columns** that people who know the subject call irrelevant.
2. **Select columns with data**, inside the pipeline, so that the choice is made on training folds only.
3. **Compress** many related columns into a few, for example with PCA (Data Science lesson 9).

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(4)
n = 500
real, noise = rng.normal(size=(n, 3)), rng.normal(size=(n, 40))        # 40 useless columns
y = (real.sum(axis=1) + rng.normal(0, 0.7, n) > 0).astype(int)
X = np.column_stack([real, noise])
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
def pipe(): return Pipeline([("scale", StandardScaler()), ("pick", SelectKBest(f_classif)),
                             ("knn", KNeighborsClassifier(15))])
everything = pipe().set_params(pick__k="all").fit(Xa, ya)
search = GridSearchCV(pipe(), {"pick__k": [1, 2, 3, 5, 10, 20, 43]}, cv=5).fit(Xa, ya)
chosen = np.flatnonzero(search.best_estimator_["pick"].get_support())
print("all 43 columns:", round(everything.score(Xb, yb), 3))
print("chosen:", chosen, " accuracy:", round(search.score(Xb, yb), 3))
```

`SelectKBest` scores each column by how clearly its average differs between the classes, and keeps the best ones. Cross-validation chose to keep three, and they are exactly the three real ones. Accuracy on the test data rises from 74% to 90%. This filter looks at one column at a time, so it can miss columns that help only together. Data Science lesson 10 covers stronger methods.

**An important exception.** What counts is not the number of columns but how many *independent* directions the data has. If 100 sensors all react to the same three causes, the data has about three real dimensions, and neighbours still work. This is why neighbour search can work on rows with hundreds of numbers, as you will see in the next topic.

!warn Choose columns inside the pipeline | A choice of columns that uses the labels is part of the training. If you make it on all rows before the split, the validation score is too good.

?check | You keep the 5 columns that fit the labels best, using all rows, and then cross-validate k-NN on them. What is wrong? | Nothing | Five columns are too few for k-NN | The choice of columns has already seen the validation labels | k-NN does not allow any selection of columns before the model is fitted | 2 | The selection used the labels of every fold, so the score is too good. Put the selection inside the pipeline.

!key More columns can make k-NN worse | Every column enters the distance with full weight. Keep the few that matter, select them inside the pipeline, or compress related ones.

---
drill | space

=== work | Neighbours at work
**Predicting a number.** Replace the vote with an average, and k-NN predicts prices, times or amounts. Here is a building's daily energy use. It rises when it is cold, because of heating, and also when it is hot, because of cooling.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error as mae
from sklearn.neighbors import KNeighborsRegressor
rng = np.random.default_rng(5)
temp = rng.uniform(-5, 30, 500)                              # outside temperature
use = 20 + 1.6 * np.maximum(15 - temp, 0) + 2.2 * np.maximum(temp - 22, 0) + rng.normal(0, 3, 500)
X = temp.reshape(-1, 1)
Xa, Xb, ya, yb = X[:350], X[350:], use[:350], use[350:]      # rows are in random order
knn = KNeighborsRegressor(15).fit(Xa, ya)
line = LinearRegression().fit(Xa, ya)
print("always the mean:", round(mae(yb, np.full(len(yb), ya.mean())), 2), "kWh")
print("straight line:  ", round(mae(yb, line.predict(Xb)), 2), "kWh")
print("15 neighbours:  ", round(mae(yb, knn.predict(Xb)), 2), "kWh")
for t in [30, 35, 40]:
    print(f"at {t} degrees: neighbours {knn.predict([[t]])[0]:.1f}, true mean {20 + 2.2 * (t - 22):.1f}")
```

On normal days the neighbours are off by 2.6 kWh on average, and the line by 6.4. But look at 40 degrees. The training data ends at 30, so the nearest days are always the same hottest days, and the answer stays at 37.3. An average of known values can never be higher than the highest one. **k-NN cannot extrapolate**, and it gives no warning. With equal weights or distance weights, the result is always between the lowest and the highest known value.

```figure Inside the data the neighbours follow the curve; outside they go flat
from sklearn.neighbors import KNeighborsRegressor
rng = np.random.default_rng(5); t = rng.uniform(-5, 30, 500); f = lambda t: 20 + 1.6 * np.maximum(15 - t, 0) + 2.2 * np.maximum(t - 22, 0); u = f(t) + rng.normal(0, 3, 500); m = KNeighborsRegressor(15).fit(t[:350, None], u[:350]); g = np.linspace(-5, 40, 400)
fig, ax = plt.subplots(figsize=(6.4, 3.3)); ax.axvspan(30, 40, color="#EAF0FF"); ax.scatter(t[:350], u[:350], s=8, color="#B9BDC7"); ax.plot(g, f(g), color="#16171B", ls="--", lw=1.5, label="true mean"); ax.plot(g, m.predict(g[:, None]), color="#2F5BD3", lw=2.2, label="15 neighbours")
ax.text(35, 12, "no training\ndata here", ha="center", va="bottom", fontsize=10); ax.set_ylim(8, 64); ax.set_xlim(-5, 40); ax.legend(fontsize=10, frameon=False, loc="upper center"); ax.set_xlabel("outside temperature (°C)", fontsize=10.5); ax.set_ylabel("energy use (kWh)", fontsize=10.5); ax.tick_params(labelsize=10); ax.spines[["top", "right"]].set_visible(False)
```

So report the **distance** together with the estimate. If the nearest case is much farther than usual, say so and ask a person.

!def Extrapolation | Using a model to predict for feature values outside the range of its training data.

!real An energy company | An energy company can predict a building's use tomorrow from the past days with the most similar weather. On the hottest day ever recorded there is no similar day, and a person should decide.

?check | The most expensive home in the training data cost 900,000. Can a k-NN average predict 1,200,000 for a palace? | Yes, if k is small enough | No, an average cannot be above the highest value | Yes, because the distance to the palace is large and this raises the average price | Only with distance weights | 1 | Each prediction is an average of known prices, with or without weights, so it stays between the lowest and the highest one.

---
**Speed.** The simple method compares the question with every stored case. This is called **brute force**. For n cases and p features, one prediction costs about n × p small steps, and the stored table needs n × p × 8 bytes. One million cases with 100 features take 800 megabytes.

A **KD-tree** avoids most comparisons for data with few features. It splits the cases again and again at the middle value of one feature. During a search it can skip a whole part when even the nearest edge of that part is farther than the best case found so far.

```anim How a tree skips half of the homes
a = np.array([35, 48, 60, 66, 90, 105, 130])
F("Seven homes, sorted by size. Which one is nearest to 62 square metres?", T("question = 62"), P("size", a))
F("The tree has split them at 80. The question is 62, so look on the left first.", T("62 < 80"), P("left", a[:4], hl=np.ones(4, bool)), P("right", a[4:], ghost=np.ones(3, bool)))
F("The nearest home on the left has 60 square metres. The gap is 2.", T("abs(60 - 62)"), P("left", a[:4], mark=np.array([0, 0, 1, 0], bool)), O("→"), P("best gap", 2, hl=True))
F("Everything on the right is above 80, so it is at least 18 away. That is more than 2.", T("80 - 62 = 18"), P("smallest possible gap", 18), O(">"), P("best gap", 2))
F("Skip the right side without looking at it. The answer is still exact.", T("answer"), P("right", a[4:], ghost=np.ones(3, bool)), P("nearest", 60, mark=True))
```

```python
import numpy as np
from sklearn.neighbors import KDTree
rng = np.random.default_rng(0)
n = 5000
for p in [2, 5, 10, 20]:
    X, Q = rng.random((n, p)), rng.random((50, p))           # 50 questions
    tree = KDTree(X, leaf_size=20)
    tree.reset_n_calls()
    d, i = tree.query(Q, k=5)
    brute = np.sort(np.sqrt(((X - Q[0]) ** 2).sum(axis=1)))[:5]
    print(f"{p:2} features: {tree.get_n_calls() / 50:5.0f} comparisons per question,",
          "same distances:", np.allclose(d[0], brute))
```

With 2 features the tree compares about 70 cases instead of 5,000. With 20 features it compares almost all of them, and brute force is the better choice. If all cases are about equally far, no part can be skipped. In scikit-learn, `algorithm="auto"` makes this choice for you, and the results stay the same.

!def KD-tree | A binary tree that divides the training cases again and again by the value of one feature, so that an exact nearest-neighbour search can skip the parts that cannot contain a nearer case.

?check | A KD-tree is no faster than brute force on data with 60 independent features. Why? | A tree cannot store 60 features | The tree gives only approximate answers when the number of features is larger than about ten | It can skip almost nothing, since all cases are about equally far | k is too small | 2 | The tree saves time by skipping parts that are clearly too far. With many independent features, almost no part is.

---
**Neighbours in search.** Modern software turns texts, pictures and products into rows of numbers called **embeddings**. A trained model makes them so that similar meanings get similar rows. "I forgot my password" and "cannot log in" share no word, but a good model gives them rows that lie close together. Finding the most relevant help article is then a neighbour search: turn the question into a row, and take the articles with the smallest cosine distance. A chat assistant can look up documents this way before it answers.

If all rows have length 1, the sum of products is the cosine similarity, so the *largest* product marks the *nearest* row.

With millions of rows, exact search is slow. **Approximate search** accepts a small risk of missing a neighbour and saves most of the work. One idea: put the rows into cells, and search only the cells nearest to the question.

```python
import numpy as np
rng = np.random.default_rng(1)
topics = rng.normal(size=(40, 32))
docs = topics[rng.integers(0, 40, 8000)] + rng.normal(0, 0.6, (8000, 32))     # 8,000 invented rows
docs /= np.sqrt((docs ** 2).sum(axis=1, keepdims=True))                       # length 1
centres = docs[rng.choice(8000, 80, replace=False)]                           # 80 cells
cell = (docs @ centres.T).argmax(axis=1)                                      # the cell of each row
questions = docs[:100] + rng.normal(0, 0.05, (100, 32))
for look in [1, 3, 10, 80]:
    found, work = 0, 0
    for q in questions:
        exact = np.argsort(-(docs @ q))[:10]
        ids = np.flatnonzero(np.isin(cell, np.argsort(-(centres @ q))[:look]))
        near = ids[np.argsort(-(docs[ids] @ q))[:10]]
        found += len(set(near.tolist()) & set(exact.tolist()))
        work += len(centres) + len(ids)
    print(f"cells searched {look:2}: {found / 1000:6.1%} of the true ten found,",
          f"{work / 100:5.0f} comparisons")
```

The share of true neighbours that you find is called **recall**, as in lesson 4. With 3 of 80 cells, the search finds 95% of them with about 5% of the comparisons. The open-source library FAISS offers this idea under the name IVF. You choose the balance between speed and recall. For similar products in a shop, 95% is plenty. For duplicate patient records, it may not be.

!def Embedding | A row of numbers that represents a text, picture or other item, made by a trained model so that similar items get rows that lie close together.

!def Approximate nearest neighbour search | A search method that returns cases close to the query without a guarantee that they are the true nearest ones, in exchange for far fewer comparisons.

?check | An approximate search has a recall of 95% for the ten nearest. What does this mean? | 95% of the questions are answered | 95% of the rows are searched | The ten results are correct with a probability of 95%, and otherwise all of them are wrong | On average it finds 9.5 of the true ten | 3 | Recall is the share of the true neighbours that the search returned.

---
**The training data is the model.** This has consequences.

- **Privacy.** A saved k-NN model contains every training row. If you send the model file to a partner, you send the patients' data. With k = 1, a prediction can even reveal the label of one person.
- **Deletion and updates.** When a person asks you to delete their data, remove the row and the model has forgotten it. New cases are just as easy to add. There is no retraining, but check scale and k from time to time.
- **Explanation.** You can show the similar cases, for example the five homes behind a price. People can check them. For health data, show such cases only to staff who may see them, or show summaries.
- **Rare classes.** If 1% of cases are fraud, 15 neighbours will almost never contain a majority of fraud. Use the share with a low threshold, as lesson 14 explains.

| k-NN is a good choice when | Choose another model when |
|---|---|
| there are few, meaningful features | there are many columns of unknown value |
| the border has an unusual shape | a simple weighted sum fits well |
| new cases arrive every day | answers must be very fast on huge data |
| people want to see similar cases | the data must not be stored |
| you need a quick baseline | you must predict outside the known range |

In scikit-learn, `n_neighbors` (5 if you say nothing), `weights` and `metric` change the predictions. `algorithm` changes only the speed.

Lessons 5, 19 and 20 use neighbours to fill gaps, find unusual cases and recommend products.

!real A bank | A bank can compare a new card payment with the customer's own earlier payments. If even the nearest one is far away, the payment is unusual, and an employee can check it.

!real A hospital | A hospital can show a doctor a summary, without names, of how the 20 most similar past patients recovered. This can support a discussion, not replace it.

This lesson teaches the method and gives no medical or financial advice.

?check | A hospital wants to share a fitted k-NN model with another hospital. What is the main risk? | The file is too small to be useful | The model contains the stored patient rows | The other hospital uses another k | The model will lose its weights when it is copied to a computer with other software | 1 | k-NN keeps the training cases themselves. Sharing the model means sharing the data.

!key Know the limits before you use it | k-NN cannot predict beyond the known values, it needs time and memory for each question, and the saved model contains the training data.

---
drill | work

=== mistakes | Mistakes to watch for
- **Forgetting to scale.** The column with the largest numbers then decides everything.
- **Scaling with all the data.** Learn mean and spread from the training rows, inside a pipeline.
- **Praising the training score.** With k = 1 it is 100% by construction.
- **Choosing k on the test data.** Use cross-validation, and the test data once.
- **Using an even k with two classes.** Ties are then decided by the software.
- **Adding every column you have.** Each useless column makes all distances worse.
- **Selecting columns before the split.** The labels leak into the choice.
- **Using cosine where size matters.** A small flat and a large one can have the same direction.
- **Turning categories into 1, 2, 3.** Petrol is not nearer to diesel than to electric. Use equal or different.
- **Expecting a KD-tree to help with 100 features.** Use brute force or approximate search.

=== summary | Summary
| Idea | Remember |
|---|---|
| k-NN | find the k nearest cases; vote for a class, average for a number |
| fit | stores the data; the work comes at prediction time |
| Euclidean | root of the summed squares; one large gap counts a lot |
| cosine | proportions, not size; for texts and baskets |
| scaling | nearly always needed; learned from training rows |
| mixed features | number: gap ÷ range; category: 0 or 1 |
| small k | islands, overfitting; k = 1 has a perfect training score |
| large k | stiff border, underfitting; k = n gives the majority |
| distance weights | 1 ÷ distance; the nearest counts most |
| many features | all distances become alike; drop, select or compress |
| regression | never outside the range of known values |
| search | KD-tree for few features, brute force or approximate for many |

**Interview questions.** *How does k-NN make a prediction?* It measures the distance from the new case to all stored cases, takes the k nearest, and returns the majority label or the mean value. *Why must you scale?* The distance adds the gaps of all features, so a feature with large units would decide alone. *What happens as k grows?* The border becomes smoother: variance falls and bias rises. *What is the training accuracy with k = 1?* 100%, unless identical cases have different labels, because each case finds itself. *What is the curse of dimensionality?* With many features the data is thin and all distances become alike, so near cases stop being informative. *How do you make k-NN fast on large data?* A KD-tree for few features, and approximate search for many, with its recall measured. *When would you not use it?* With many useless columns, or when the training data may not be stored. *When is cosine better than Euclidean distance?* When proportions matter and total size does not, as with word counts.

---
**Exam practice.** Write your own answer first, on paper or in a file. Then open the model answer and compare.

?write | Short: Define k-nearest neighbours for classification and for regression. | k-NN is a supervised method that stores the training cases. For a new case it finds the k training cases with the smallest distance. In classification it returns the most common class among them. In regression it returns the mean of their values.

?write | Short: Calculate the Euclidean and the Manhattan distance between (2, 7, 1) and (4, 3, 5). | The differences are 2, 4 and 4 in absolute value. Euclidean: √(4 + 16 + 16) = √36 = 6. Manhattan: 2 + 4 + 4 = 10.

?write | Short: Why is the training accuracy of k-NN with k = 1 not a useful result? | Each training case is at distance 0 from itself, so it is its own nearest neighbour and gets its own label back. The accuracy is 100% unless identical cases have different labels. So the score says nothing about new cases.

?write | Short: Three neighbours are at distances 2, 4 and 4, with values 300, 260 and 280. What does k-NN regression give with equal weights and with weights 1 ÷ distance? | Equal weights: (300 + 260 + 280) / 3 = 280. Weights 0.5, 0.25 and 0.25 add up to 1, so the weighted mean is 150 + 65 + 70 = 285.

?write | Long: A bank wants to use k-NN to predict which loans will not be paid back. The table has income in euros, age in years, type of job and 60 other columns. Describe how you would prepare the data, choose the settings and judge the model. | Split the data first and keep a test set. Put every step that learns from data in a pipeline. Scale the numbers, because income in euros would otherwise decide the distance alone. Turn the type of job into 0/1 columns, not into 1, 2, 3. Ask experts which of the 60 columns matter and select columns inside the pipeline, because useless columns add noise to every distance. Choose k, the weights and the number of columns by cross-validation. Unpaid loans are usually rare, so judge precision and recall against a simple baseline, and set the threshold on the share of votes from the cost of each error. Use the test set once. Check fairness between groups, and protect the model file, because it contains customers' data.

?write | Long: Explain the curse of dimensionality, what it does to k-NN, and three things you can do about it. When does k-NN still work with many columns? | With more features, a fixed number of cases covers the space more thinly. To catch 1% of evenly spread cases, a box needs 10% of each range with two features and 63% with ten. The gaps of many independent features also average out, so the nearest and the farthest case are almost equally far. For k-NN the neighbours are then no longer similar to the new case, and a KD-tree can skip almost nothing. Remedies: remove columns without meaning for the question, select columns with the labels inside a pipeline, or compress related columns, for example with PCA. k-NN can still work when many columns move together, because the data then has few independent directions. Test this on validation data.

---
**Sources and further reading.** These pages support the facts in this lesson. The data, the numbers and the cases in the examples are invented for teaching.

- [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html), scikit-learn user guide. What `fit` stores, weights, ties and row order, brute force, KD-tree, and the `algorithm` setting.
- [Pairwise metrics](https://scikit-learn.org/stable/modules/metrics.html), scikit-learn user guide. The cosine formula and its use for documents.
- [k nearest neighbor](https://nlp.stanford.edu/IR-book/html/htmledition/k-nearest-neighbor-1.html), from the online book Introduction to Information Retrieval, Cambridge University Press, 2008. The vote, an odd k, the share as a probability, and why one neighbour is not robust.
- [Nearest Neighbor Pattern Classification](https://www.gwern.net/doc/ai/nn/retrieval/1967-cover.pdf), T. M. Cover and P. E. Hart, IEEE Transactions on Information Theory, 1967. The proof that the error is at most twice the best possible one.
- [Dissimilarity Matrix Calculation](https://stat.ethz.ch/R-manual/R-devel/library/cluster/html/daisy.html), manual of the R package `cluster`, hosted by ETH Zurich. How Gower's distance treats numbers, categories and weights.
- [Faster search](https://github.com/facebookresearch/faiss/wiki/Faster-search), wiki of the FAISS library. Search in cells, and the choice between speed and accuracy.

**A research paper to read.** [When Is "Nearest Neighbor" Meaningful?](https://members.loria.fr/MOBerger/Enseignement/AVR/Exposes/beyer.pdf) by Kevin Beyer, Jonathan Goldstein, Raghu Ramakrishnan and Uri Shaft, University of Wisconsin-Madison, published at the conference ICDT in 1999. This is the published version, not a preprint.

*Why it matters:* it proves when the nearest and the farthest case become equally far, and reports that this can begin at only 10 to 15 dimensions. It also says when neighbours remain useful, for example in data with clear clusters or few real dimensions.

*Three words to know first:* **query point** (the new case), **i.i.d.** (values drawn independently from the same distribution), and **workload** (a data set together with the questions asked of it).

*How to read it:* start with sections 1 and 2. Then read section 4, on useful applications, and the charts in section 5, and compare them with your own table of nearest ÷ farthest. Leave the proof in section 3 for a second reading.

=== exam | k-nearest neighbours exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: what is this home worth?
The estate agency wants a small valuer that finds similar homes, estimates a price from them, and admits when it has no similar home. Write these functions with NumPy only. `X` is a 2-D array with one row per sold home and one column per feature. `y` holds the prices in thousands of euros. `q` is a 1-D array with the features of the home to value.

1. `scales(X)`: a tuple `(mean, spread)` of two arrays, with one value per column. The spread is the standard deviation as `np.std` calculates it by default. If a column has spread 0, use 1 for it. Do not round.
2. `distances(X, q)`: an array with the Euclidean distance from `q` to each row, after both are scaled with the mean and spread of `X`: (value − mean) ÷ spread. Do not round.
3. `similar(X, q, k)`: a list with the positions of the k nearest rows, nearest first. If two rows are equally far, the lower position comes first. If `X` has fewer than k rows, return all of them.
4. `estimate(X, y, q, k)`: the weighted mean price of the k similar homes, with weights 1 ÷ distance, rounded to 1. If one or more of these k homes are at distance 0, return the plain mean of those identical homes only, rounded to 1.
5. `choose_k(X, y, ks)`: test each k in the list `ks` by leaving one home out. For each row, call `estimate` with all the *other* rows (so the scale is also learned without it) and take the absolute error against the real price. The score of a k is the mean of these errors, rounded to 2. Return a tuple `(k, score)` for the lowest score. If scores are equal, take the smaller k.
6. `report(X, y, q, k, limit=1.5)`: a sentence. If the nearest home is more than `limit` away, return for example `"No similar home: the nearest is 3.2 away"`. Otherwise return for example `"Estimate 284.1 from 5 similar homes (251.0 to 310.0)"`: the result of `estimate`, the number of homes used, and the lowest and highest price among them. Show one decimal for the estimate, the distance and the prices.

project | similarhomes
