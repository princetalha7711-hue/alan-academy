=== why | Thirty columns, how many facts?
A hospital's check-up file has 30 columns per patient: height, weight, waist, body mass index, several blood pressure readings, a dozen blood tests. You want one chart that shows which patients are alike. A chart has two axes. Which two columns do you choose?

Choosing two throws away the other 28. But look closer: weight, waist and body mass index all rise and fall together. They are three measurements of nearly **one** fact, body size. Upper and lower blood pressure are nearly one fact too. Thirty columns may hold only four or five separate facts.

**Principal component analysis** (PCA) finds those facts. It builds new columns, each a weighted mix of the old ones, ordered so that the first holds as much of the variation as possible, the second as much as possible of what is left, and so on. Often the first two or three are enough.

```python
import numpy as np
rng = np.random.default_rng(1)
size = rng.normal(0, 1, 200)                       # the hidden fact
weight = 75 + 12 * size + rng.normal(0, 3, 200)
waist = 90 + 10 * size + rng.normal(0, 3, 200)
bmi = 26 + 4 * size + rng.normal(0, 1, 200)
X = np.column_stack([weight, waist, bmi])
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
values = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
print("share of variation held by each new column:", (values / values.sum()).round(3))
```

Three columns were made from one hidden fact plus some noise, and PCA reports it: the first new column holds about 95% of the variation. By the end of this lesson you will understand every line of that calculation.

!def Principal component analysis (PCA) | A method that replaces correlated columns with new, uncorrelated ones called principal components. Each is a weighted sum of the original columns. They are ordered by how much of the data's variation they hold.

?check | Weight, waist and body mass index are strongly correlated. What does PCA do with them? | Deletes the two least useful columns | Builds new columns that mix them, the first holding most of the variation | Fits a line that predicts weight from the other two, and keeps its errors | Sorts the patients by weight | 1 | PCA does not pick columns. It forms weighted mixes of all of them, ordered by the variation they hold.

---
What people use PCA for:

| Use | Example |
|---|---|
| **See** many columns at once | plot 30 measurements of 5,000 patients on two axes |
| **Shorten** the input of a model | 500 sensor readings become 20 components |
| **Remove noise** | rebuild a signal from its main components only |
| **Avoid repeated columns** | regression with uncorrelated inputs |
| **Build an index** | combine survey answers about income, housing and schooling into one score |

And what it is not: PCA does not predict anything, it does not find groups by itself, and it does not know which column you care about. It only looks at variation.

?check | Which task is PCA suited to? | Predicting which patients will be readmitted next month | Showing 30 correlated measurements on one chart | Deciding whether a new drug caused the improvement seen in a trial | Filling in missing blood pressure values | 1 | PCA summarises variation in many numeric columns. Prediction and cause need other methods.

=== cov | Variance, covariance and scale
PCA works on **variation**, so start with how variation is measured. The **variance** of a column is the average squared distance from its mean. The **covariance** of two columns measures whether they move together:

cov(x, y) = sum of (x − mean of x)(y − mean of y) / (n − 1)

When both values are above their means, the product is positive. When both are below, it is positive too. When one is above and the other below, it is negative. So the sum is large and positive if the columns rise and fall together.

```python
import numpy as np
x = np.array([2, 4, 6, 8, 10])
y = np.array([1, 3, 2, 6, 8])
dx, dy = x - x.mean(), y - y.mean()
print("products:   ", dx * dy)
print("covariance: ", (dx * dy).sum() / (len(x) - 1))
print("numpy says: ", np.cov(x, y)[0, 1])
```

!def Covariance | A number that says whether two columns vary together. Positive: they tend to be high together. Negative: one tends to be high when the other is low. Near zero: no straight-line relation. Its size depends on the units.

```anim Covariance from five points
x = np.array([2, 4, 6, 8, 10]); y = np.array([1, 3, 2, 6, 8])
F("Two columns with five rows.", T("x, y"), P("x", x), P("y", y))
dx, dy = x - x.mean(), y - y.mean()
F("Subtract each column's mean: 6 and 4. Negative means below average.", T("dx = x - x.mean();  dy = y - y.mean()"), P("dx", dx, hl=dx < 0), P("dy", dy, hl=dy < 0))
F("Multiply. Two negatives give a positive, so points that are low together also count as moving together.", T("dx * dy"), P("dx * dy", dx * dy, hl=dx * dy > 0))
F("Add the products and divide by n − 1 = 4.", T("(dx * dy).sum() / 4"), P("sum", (dx * dy).sum()), O("/ 4 ="), P("covariance", (dx * dy).sum() / 4, mark=True))
```

?check | For most patients, when one lab value is above its average, another is below its average. What sign does the covariance have? | Positive | Negative | Zero, because the high and the low values cancel each other out in the sum | It cannot be known without the units | 1 | Above times below gives negative products, so their sum is negative.

---
With several columns, put every variance and covariance in one table, the **covariance matrix**. Variances sit on the diagonal. The table is symmetric, because cov(x, y) = cov(y, x).

```python
import pandas as pd
df = pd.DataFrame({"weight_kg": [62, 71, 85, 90, 77, 68], "waist_cm": [74, 83, 99, 101, 90, 80], "resting_hr": [70, 64, 72, 75, 66, 61]})
print(df.cov().round(1))
print()
print(df.corr().round(2))
```

The second table is the **correlation matrix**. A correlation is a covariance divided by both standard deviations, so it has no units and lies between −1 and 1. Weight and waist are almost perfectly correlated here. That is the redundancy PCA will use.

!def Covariance matrix | A square table with one row and one column per variable. The diagonal holds each variable's variance, and the other cells hold the covariance of each pair. PCA is computed from this table.

?check | What is on the diagonal of a covariance matrix? | Ones | Each column's variance | Each column's mean, which is needed to centre the data before PCA | The covariance with the next column | 1 | A column's covariance with itself is its variance. Ones appear on the diagonal of a correlation matrix.

---
Variance depends on **units**, and that can ruin a PCA. Measure height in metres and the variance is tiny. Measure it in millimetres and it is a million times larger. PCA hunts for large variance, so it would follow whichever column has the largest numbers.

```python
import numpy as np
rng = np.random.default_rng(0)
height_m = rng.normal(1.68, 0.09, 300)
salary = rng.normal(90_000, 25_000, 300)
def first_direction(X):
    values, vectors = np.linalg.eigh(np.cov(X, rowvar=False))
    v = vectors[:, -1]
    return (v * np.sign(v.sum())).round(3)
X = np.column_stack([height_m, salary])
print("raw units:    weights", first_direction(X))
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
print("standardised: weights", first_direction(Z))
```

In raw units, the first component is simply salary: weight 0 on height, 1 on salary. After **standardising**, both columns have mean 0 and standard deviation 1, and neither wins because of its units.

!def Standardising (z-scores) | Subtracting a column's mean and dividing by its standard deviation. Every column then has mean 0 and standard deviation 1. PCA on standardised columns is the same as PCA on the correlation matrix.

The rule: **standardise whenever the columns have different units.** If all columns share one unit and their sizes matter, such as the brightness of pixels, centring alone can be right.

?check | You run PCA on age in years and yearly income in rupees, without standardising. What will the first component mostly be? | Age | Income | An equal mix of the two, since PCA gives every column the same weight at the start | Neither of them | 1 | Income has by far the larger variance in raw units, so PCA follows it. Standardise first.

---
drill | cov

=== directions | Finding the best direction
Draw two correlated columns as a scatter plot and you get a long, tilted cloud. Suppose you may keep only **one** number per point. Which number loses the least?

Imagine a line through the centre of the cloud, and drop every point onto it. The position on the line is your one number. If the line runs along the cloud, the dropped points stay spread out and you can still tell them apart. If it runs across the cloud, they pile up.

```figure The same cloud dropped onto two lines
rng = np.random.default_rng(3); t = rng.normal(0, 1, 60); X = np.column_stack([t + rng.normal(0, .35, 60), t + rng.normal(0, .35, 60)]); X -= X.mean(0)
fig, axs = plt.subplots(1, 2, figsize=(7, 3.4))
for ax, ang, name in ((axs[0], 45, "along the cloud"), (axs[1], 135, "across the cloud")):
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); s = X @ d; Q = np.outer(s, d)
    ax.plot(*np.stack([X, Q], 1).transpose(2, 1, 0), color="#C9CDD3", lw=.7); ax.plot([-3 * d[0], 3 * d[0]], [-3 * d[1], 3 * d[1]], color="#16171B", lw=1)
    ax.scatter(*X.T, s=12, color="#2F5BD3"); ax.scatter(*Q.T, s=12, color="#1F8A4F"); ax.set_aspect("equal"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_title(f"{name}: variance {s.var(ddof=1):.2f}", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
```

Blue points are the data, green ones their positions on the line. The **first principal component** is the line whose green points have the largest variance.

!def First principal component | The direction through the centre of the data along which the points vary the most. Equivalently, it is the line with the smallest total squared distance from the points to it.

Both descriptions give the same line. A point's distance from the centre is fixed. By Pythagoras, its square splits into the part along the line and the part away from it. Making the first part as large as possible makes the second as small as possible.

?check | What does the first principal component maximise? | The number of points that lie on the line | The variance of the points' positions along it | The correlation between the two columns, by turning the cloud until they agree | The distance from the points to the line | 1 | It is the direction of greatest spread, which also makes the distances to the line as small as possible.

---
A **direction** is written as a list of weights with length 1, called a **unit vector**. For two columns, (0.8, 0.6) has length √(0.64 + 0.36) = 1. A point's position along the direction is its **score**: multiply each centred value by its weight and add.

```python
import numpy as np
X = np.array([[2.0, 1.0], [-1.0, 0.0], [1.0, 2.0], [-2.0, -3.0]])   # already centred
direction = np.array([0.8, 0.6])
print("length:", np.sqrt((direction ** 2).sum()))
scores = X @ direction
print("scores:", scores)
print("variance along it:", round(scores.var(ddof=1), 3))
```

The first score is 2 × 0.8 + 1 × 0.6 = 2.2. The `@` operator does this for every row at once.

```anim Projecting points onto a direction
X = np.array([[2., 1.], [-1., 0.], [1., 2.], [-2., -3.]]); d = np.array([.8, .6]); s = X @ d
F("Four centred points and one direction of length 1.", T("X, direction"), P("X", X), O("·"), P("direction", d.reshape(2, 1)))
F("Row 1: 2 × 0.8 + 1 × 0.6 = 2.2. That is the point's position along the direction.", T("X[0] @ direction"), P("X", X, hl=[(0, 0), (0, 1)]), O("·"), P("direction", d.reshape(2, 1), hl=[(0, 0), (1, 0)]), O("="), P("score", s[0], mark=True))
F("The same for every row: one number per point.", T("scores = X @ direction"), P("X", X), O("·"), P("direction", d.reshape(2, 1)), O("="), P("scores", s.reshape(4, 1), mark=[(i, 0) for i in range(4)]))
F(f"PCA tries every direction and keeps the one whose scores vary most. This one gives {s.var(ddof=1):.3f}.", T("scores.var(ddof=1)"), P("variance", round(s.var(ddof=1), 3), hl=True))
```

?check | A centred point is (3, 1) and the direction is (0.6, 0.8). What is its score? | 4.0 | 2.6 | 3.0, since the first value is the larger one | 1.4 | 1 | 3 × 0.6 + 1 × 0.8 = 2.6.

---
You can find the best direction by brute force: try every angle and measure the variance.

```python
import numpy as np
rng = np.random.default_rng(5)
t = rng.normal(0, 1, 500)
X = np.column_stack([2.0 * t + rng.normal(0, 0.5, 500), 1.0 * t + rng.normal(0, 0.5, 500)])
X = X - X.mean(axis=0)
best = max(range(180), key=lambda a: (X @ [np.cos(np.radians(a)), np.sin(np.radians(a))]).var(ddof=1))
for a in [0, best, best + 90]:
    d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    print(f"{a:3} degrees: direction {d.round(2)}, variance {(X @ d).var(ddof=1):.2f}")
print("total variance of the two columns:", round(X.var(axis=0, ddof=1).sum(), 2))
```

Two things to notice. The best and the worst direction are at a **right angle**. And their variances **add up to the total** variance of the original columns: PCA moves variation around, it never creates or destroys any.

The **second principal component** is the direction with the most variance among those at a right angle to the first. With 30 columns there is a third, a fourth, up to the thirtieth, each at a right angle to all the ones before. Scores on different components are **uncorrelated**, so each one carries something new.

?check | How is the second principal component chosen? | It is the second-most variable original column | Most variance, at a right angle to the first | It is the direction with the least variance, so that the noise can be found | It is chosen at random | 1 | It must be at a right angle to the first, so that it holds only variation the first missed.

---
drill | directions

=== compute | Computing PCA with NumPy
Trying every angle is impossible in 30 dimensions. Linear algebra gives the answer directly: the principal components are the **eigenvectors** of the covariance matrix, and their variances are the **eigenvalues**.

!def Eigenvector and eigenvalue | A direction v is an eigenvector of a matrix C if multiplying by C only stretches it: C v = λ v. The stretch factor λ is its eigenvalue. For a covariance matrix, λ is the variance of the data along v.

Check that claim on a small matrix:

```python
import numpy as np
C = np.array([[1.0, 0.8], [0.8, 1.0]])        # correlation 0.8 between two standardised columns
values, vectors = np.linalg.eigh(C)
print("eigenvalues:", values)
v = vectors[:, 1]
print("eigenvector:", v.round(3))
print("C @ v      :", (C @ v).round(3))
print("1.8 * v    :", (1.8 * v).round(3))
```

For two standardised columns with correlation r, the eigenvalues are always 1 + r and 1 − r. Here they are 1.8 and 0.2, so the first component holds 1.8 / 2 = 90% of the variation. The more the columns repeat each other, the more the first component holds.

?check | Two standardised columns have correlation 0.6. What share of the variation does the first component hold? | 60% | 80% | 36%, because shares of variation are always squared correlations | 100% | 1 | The eigenvalues are 1.6 and 0.4, which add to 2. The first holds 1.6 / 2 = 80%.

---
The whole algorithm is five lines:

1. Standardise the columns.
2. Compute the covariance matrix.
3. Get its eigenvalues and eigenvectors with `np.linalg.eigh`.
4. Sort them, largest eigenvalue first.
5. Multiply the data by the eigenvectors to get the scores.

```python
import numpy as np
import pandas as pd
df = pd.DataFrame({"weight": [62, 71, 85, 90, 77, 68, 95, 58], "waist": [74, 83, 99, 101, 90, 80, 108, 71],
                   "sleep_h": [7.5, 6.0, 7.0, 6.5, 8.0, 7.0, 7.5, 6.5]})
Z = ((df - df.mean()) / df.std()).to_numpy()
values, vectors = np.linalg.eigh(np.cov(Z, rowvar=False))
order = np.argsort(values)[::-1]
values, vectors = values[order], vectors[:, order]
scores = Z @ vectors
print("eigenvalues:", values.round(3))
print("shares:     ", (values / values.sum()).round(3))
print("scores of the first patient:", scores[0].round(2))
```

`eigh` is made for symmetric matrices and returns the eigenvalues **smallest first**, so step 4 is not optional. The eigenvectors are the **columns** of `vectors`: reorder them with `vectors[:, order]`, not `vectors[order]`.

```anim PCA on four patients' measurements, step by step
df = pd.DataFrame({"weight": [62, 71, 85, 90], "waist": [74, 83, 99, 101]}); Z = (df - df.mean()) / df.std(); C = np.cov(Z.to_numpy(), rowvar=False)
F("Four patients, two columns.", T("df"), P("df", df))
F("Standardise: mean 0, standard deviation 1.", T("Z = (df - df.mean()) / df.std()"), P("Z", Z.round(2)))
F(f"The covariance matrix of Z. The two columns have correlation {C[0, 1]:.3f}.", T("C = np.cov(Z, rowvar=False)"), P("C", C.round(3), hl=[(0, 1), (1, 0)]))
w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]; V = V * np.sign(V[0])
F("Eigenvalues, largest first, and the directions in the columns below them.", T("values, vectors = np.linalg.eigh(C), sorted"), P("values", w.round(3), hl=[(0, 0)]), P("vectors", V.round(3), hl=[(0, 0), (1, 0)]))
F(f"Scores: the first column holds {w[0] / w.sum():.1%} of the variation. The second is almost zero for everyone.", T("scores = Z @ vectors"), P("scores", (Z.to_numpy() @ V).round(2), mark=[(i, 0) for i in range(4)], ghost=[(i, 1) for i in range(4)]))
```

?check | `np.linalg.eigh` returns eigenvalues 0.1, 0.7 and 2.2. Which column of the eigenvector matrix is the first principal component? | The first | The last | The middle one, because the values are centred around their average | All three together | 1 | eigh sorts from smallest to largest. The first principal component belongs to the largest eigenvalue.

---
Libraries use a different but equivalent route, the **singular value decomposition** (SVD) of the data matrix, which is more accurate because it never forms the covariance matrix. The two agree:

```python
import numpy as np
rng = np.random.default_rng(2)
X = rng.normal(size=(100, 4)) @ rng.normal(size=(4, 4))
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
from_cov = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
print("eigenvalues of the covariance:", from_cov.round(4))
print("from the SVD, S² / (n − 1):   ", (S ** 2 / (len(Z) - 1)).round(4))
```

In daily work you would write this with scikit-learn. Know its names, because every project uses them:

```python norun
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
Z = StandardScaler().fit_transform(X)
pca = PCA(n_components=2).fit(Z)
pca.explained_variance_ratio_   # the shares
pca.components_                 # one component per ROW
pca.transform(Z)                # the scores
```

`PCA` centres the data for you but does **not** scale it. Forgetting `StandardScaler` is the most common PCA mistake in real projects.

?check | What does scikit-learn's `PCA` do to the columns before finding components? | Standardises them fully | Centres them, but does not scale them | Nothing, so the means must be removed by hand before fit is called | Removes the outliers | 1 | It subtracts means only. Use StandardScaler first when the units differ.

---
One surprise: run PCA with two different programs and some components may have **all signs flipped**. Both are right. A direction and its opposite are the same line, so the sign is arbitrary.

```python
import numpy as np
C = np.array([[1.0, 0.8], [0.8, 1.0]])
v = np.linalg.eigh(C)[1][:, 1]
for d in (v, -v):
    print("direction", d.round(3), " variance", round(float(d @ C @ d), 3))
fixed = v * np.sign(v[np.argmax(np.abs(v))])
print("with a sign rule:", fixed.round(3))
```

If results must be repeatable, fix a rule, such as "the largest weight is positive". Never write that a score is "good" because it is positive until you have looked at the weights.

?check | Your colleague's first component is yours with every sign reversed. What does it mean? | One of you made an error in the centring | Nothing: the direction's sign is arbitrary | The data was sorted differently, which reverses the order of the components | The correlations are negative | 1 | v and −v describe the same line and the same variance.

---
drill | compute

=== choose | How many components to keep
Each eigenvalue divided by their sum is the component's **explained variance ratio**. Add them up from the first and you get the **cumulative** share: how much of the variation you keep with k components.

```python
import numpy as np
values = np.array([3.9, 1.6, 0.9, 0.3, 0.2, 0.1])
ratio = values / values.sum()
total = np.cumsum(ratio)
for k, (r, c) in enumerate(zip(ratio, total), start=1):
    print(f"PC{k}: {r:.1%}, together {c:.1%}")
print("needed for 90%:", int(np.argmax(total >= 0.90)) + 1)
```

`total >= 0.90` is a list of False and True, and `argmax` gives the position of the first True. Add 1, because positions start at 0.

!def Explained variance ratio | The share of the total variance held by one component: its eigenvalue divided by the sum of all eigenvalues. The shares of all components add up to 1.

?check | The first three components explain 50%, 25% and 15%. How many do you need to keep at least 80%? | 2 | 3 | 4, because the shares after the third are needed to reach the limit | 1 | 1 | Two give 75%, three give 90%. The first total of at least 80% is at three.

---
Three common rules, and none is a law:

| Rule | How it works | Weak point |
|---|---|---|
| **Share kept** | the fewest components that reach 80%, 90% or 95% | the threshold is your choice |
| **Scree plot** | plot the eigenvalues, stop where the curve bends (the "elbow") | often no clear bend |
| **Kaiser rule** | keep eigenvalues above 1 (standardised data) | keeps too many with many noisy columns |

```figure A scree plot: the bend after the second component
v = np.array([3.9, 1.6, .55, .45, .3, .2]); k = np.arange(1, 7)
fig, ax = plt.subplots(figsize=(6.2, 2.8)); ax.plot(k, v, "o-", color="#2F5BD3"); ax.axhline(1, color="#B42318", ls="--", lw=1); ax.text(4.6, 1.1, "average column (Kaiser)", color="#B42318", fontsize=8)
ax.annotate("the bend", (3, .55), (3.3, 2.1), arrowprops=dict(arrowstyle="->", color="#16171B"), fontsize=9); ax.set_xlabel("component"); ax.set_ylabel("eigenvalue"); ax.set_title("Two components stand out from the rest", fontsize=10)
```

Why 1 for the Kaiser rule? A standardised column has variance 1, so a component with an eigenvalue below 1 holds less than one average original column.

Pure noise also produces some eigenvalues above 1, by chance. A stricter check, **parallel analysis**, compares your eigenvalues with those of random data of the same size:

```python
import numpy as np
rng = np.random.default_rng(0)
n, p = 100, 8
def eigen(X):
    Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    return np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
fact = rng.normal(size=(n, 1))
data = rng.normal(size=(n, p)); data[:, :4] += 1.5 * fact      # one real fact in four columns
noise = np.mean([eigen(rng.normal(size=(n, p))) for _ in range(200)], axis=0)
mine = eigen(data)
print("mine :", mine.round(2))
print("noise:", noise.round(2))
print("Kaiser keeps", int((mine > 1).sum()), "| parallel analysis keeps", int((mine > noise).cumprod().sum()))
```

One real fact went in. The Kaiser rule keeps three components; parallel analysis keeps the one that beats noise.

?check | Why does the Kaiser rule compare eigenvalues with 1? | An eigenvalue can never be larger than 1 | A standardised column has variance 1 | One is the smallest eigenvalue that a computer can tell apart from zero | It is the average of the scores | 1 | A component below 1 holds less variation than a single original column.

---
The best test is often the **purpose**. For a chart you keep two, whatever they explain, and you **state the share** on the axes. For a model, try several values of k and keep the one that predicts best on new data. For compression, decide how much error you accept.

You can measure that error. Keep k components, then go back: multiply the scores by the directions to **rebuild** the data.

```python
import numpy as np
rng = np.random.default_rng(4)
Z = rng.normal(size=(200, 2)) @ rng.normal(size=(2, 5)) + rng.normal(0, 0.3, (200, 5))
Z = (Z - Z.mean(axis=0)) / Z.std(axis=0, ddof=1)
values, V = np.linalg.eigh(np.cov(Z, rowvar=False))
values, V = values[::-1], V[:, ::-1]
for k in range(1, 6):
    rebuilt = (Z @ V[:, :k]) @ V[:, :k].T
    lost = ((Z - rebuilt) ** 2).sum() / (Z ** 2).sum()
    print(f"k = {k}: variation lost {lost:.3f}, share not explained {1 - values[:k].sum() / values.sum():.3f}")
```

The two columns of numbers are equal. The share of variance you do not explain is exactly the squared error of rebuilding. With all five components nothing is lost.

!def Reconstruction | Turning the kept scores back into the original columns by multiplying them with the component directions. The difference from the real data is what the dropped components held.

```anim Rebuilding a patient from one score
Z = np.array([[-1.2, -1.1], [-.4, -.5], [.3, .5], [1.3, 1.1]]); C = np.cov(Z, rowvar=False); w, V = np.linalg.eigh(C); v = V[:, -1] * np.sign(V[0, -1]); s = Z @ v; R = np.outer(s, v)
F("Four patients, two standardised columns.", T("Z"), P("Z", Z))
F("Keep one score per patient: half the numbers.", T("scores = Z @ v"), P("Z", Z), O("·"), P("v", v.round(3).reshape(2, 1)), O("="), P("scores", s.round(2).reshape(4, 1), hl=[(i, 0) for i in range(4)]))
F("Multiply each score by the direction to rebuild both columns.", T("np.outer(scores, v)"), P("rebuilt", R.round(2), mark=np.ones((4, 2), bool)))
F(f"The differences are small: {((Z - R) ** 2).sum() / (Z ** 2).sum():.1%} of the variation was lost.", T("Z - rebuilt"), P("error", (Z - R).round(2)))
```

?check | You rebuild data from 3 of its 10 components, which explain 85% of the variance. What share of the squared variation is lost? | 70%, because 7 of the 10 components were dropped before rebuilding | 15% | 85% | 0% | 1 | The variation lost is exactly the unexplained share, 1 − 0.85.

---
drill | choose

=== read | Reading the result
A component is useful only if you can say what it **means**. Its weights, one per original column, are the place to look. Take four standardised measurements:

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(8)
size, stress = rng.normal(size=(2, 300))
df = pd.DataFrame({"weight": size + rng.normal(0, .4, 300), "waist": size + rng.normal(0, .4, 300),
                   "systolic": stress + 0.3 * size + rng.normal(0, .4, 300), "heart_rate": stress + rng.normal(0, .5, 300)})
Z = (df - df.mean()) / df.std()
values, V = np.linalg.eigh(Z.cov())
values, V = values[::-1], V[:, ::-1]
V = V * np.sign(V[np.abs(V).argmax(axis=0), range(4)])          # the largest weight is positive
print(pd.DataFrame(V[:, :2], index=df.columns, columns=["PC1", "PC2"]).round(2))
print("shares:", (values / values.sum()).round(2)[:2])
```

Read each column of the table from top to bottom:

- **PC1**: all four weights have the same sign. A high score means high on everything: an "overall" component. These are common.
- **PC2**: body measurements have one sign, circulation measurements the other. It is a **contrast**: it separates patients whose size is high for their heart measurements from the opposite.

A component is a pattern in the data, not a proven cause. "PC1 seems to reflect overall load" is honest; "PC1 is the metabolic gene" is not.

?check | A component has weights +0.6 on income, +0.5 on savings and −0.6 on debt. Who gets a high score? | People with high income, savings and debt | High income and savings, low debt | People who are close to the average on all three of the columns | People with a lot of debt | 1 | Positive weights reward high values, and the negative weight rewards low ones.

---
Some books and packages report **loadings**: the weight times the square root of the eigenvalue. With standardised data a loading is simply the **correlation** between the original column and the component, which makes it easy to read.

```python
import numpy as np
rng = np.random.default_rng(6)
t = rng.normal(size=400)
X = np.column_stack([t + rng.normal(0, s, 400) for s in (0.3, 0.6, 2.0)])
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
values, V = np.linalg.eigh(np.cov(Z, rowvar=False))
lam, v = values[-1], V[:, -1] * np.sign(V[0, -1])
loadings = v * np.sqrt(lam)
score = Z @ v
print("loadings:    ", loadings.round(3))
print("correlations:", np.array([np.corrcoef(Z[:, j], score)[0, 1] for j in range(3)]).round(3))
print("squared:     ", (loadings ** 2).round(3))
```

The squared loading is the share of that column's variance the component captures. The noisy third column is poorly represented: say so before drawing conclusions about it.

!def Loading | The correlation between an original (standardised) column and a component, equal to the weight times the square root of the eigenvalue. Some software calls the plain weights "loadings", so check which one you are reading.

?check | A column's loading on the first component is 0.9. How much of its variance does that component capture? | 90% | 81% | 45%, because the component is shared between two groups of columns | 9% | 1 | Square the correlation: 0.9² = 0.81.

---
Plot the scores of the first two components and similar patients land close together. Add arrows for the columns and you have a **biplot**:

```figure A biplot: patients as points, columns as arrows
rng = np.random.default_rng(8); size, stress = rng.normal(size=(2, 150)); cols = ["weight", "waist", "systolic", "heart rate"]
X = np.column_stack([size + rng.normal(0, .4, 150), size + rng.normal(0, .4, 150), stress + .3 * size + rng.normal(0, .4, 150), stress + rng.normal(0, .5, 150)])
Z = (X - X.mean(0)) / X.std(0, ddof=1); w, V = np.linalg.eigh(np.cov(Z, rowvar=False)); w, V = w[::-1], V[:, ::-1]; V = V * np.sign(V[0]); S = Z @ V; r = w / w.sum()
fig, ax = plt.subplots(figsize=(6, 4)); ax.scatter(S[:, 0], S[:, 1], s=12, color="#9DB2EA"); ax.axhline(0, color="#C9CDD3", lw=.8, zorder=0); ax.axvline(0, color="#C9CDD3", lw=.8, zorder=0)
off = {"weight": 10, "waist": -10, "systolic": 10, "heart rate": -10}
for j, c in enumerate(cols):
    e = 3.2 * V[j, :2]; ax.annotate("", e, (0, 0), arrowprops=dict(arrowstyle="->", color="#16171B", lw=1.6)); ax.annotate(c, e, xytext=(8, off[c]), textcoords="offset points", fontsize=9, weight="bold", va="center")
ax.set_xlabel(f"PC1 ({r[0]:.0%} of the variation)"); ax.set_ylabel(f"PC2 ({r[1]:.0%})"); ax.set_xlim(-5, 5); ax.set_title("Two pairs of measurements that move together", fontsize=10)
```

How to read it: arrows pointing the **same way** are positively correlated columns, **opposite** arrows are negatively correlated, and arrows at a **right angle** are nearly unrelated. A patient far along an arrow's direction is high on that column. Put the explained share on each axis, so the reader knows how much the chart leaves out.

?check | In a biplot, the arrows for sleep and stress point in opposite directions. What does this suggest? | The two are unrelated | They are negatively correlated | One of the two columns was measured in the wrong units and needs rescaling | Sleep causes stress | 1 | Opposite arrows mean that one tends to be high when the other is low. It says nothing about cause.

---
**New data** must go through exactly the same steps, using the **old** means, standard deviations and directions. Computing new ones would measure new patients with a different ruler.

```python
import numpy as np
train = np.array([[62, 74], [71, 83], [85, 99], [90, 101], [77, 90]], float)
new = np.array([[80, 95]], float)
mean, sd = train.mean(axis=0), train.std(axis=0, ddof=1)
values, V = np.linalg.eigh(np.cov((train - mean) / sd, rowvar=False))
v = V[:, -1] * np.sign(V[0, -1])
print("score of the new patient:", ((new - mean) / sd @ v).round(3))
print("standardised with itself:", ((new - new.mean(axis=0)) @ v).round(3), "<- meaningless")
```

The same rule protects model testing: fit the scaler and the PCA on the training data only. Fitting them on everything lets information from the test set leak in.

?check | Tomorrow's patients need PCA scores. Which mean and standard deviation do you use? | Those of tomorrow's patients | Those saved from the original data | Zero and one, since standardised columns always have these two values | The average of both days | 1 | Scores are only comparable if everyone is measured with the same ruler.

---
Finally, know when **not** to use PCA:

| Situation | Why PCA fails | Better |
|---|---|---|
| Columns are barely correlated | there is nothing to compress | keep the columns |
| The pattern is curved | PCA only sees straight directions | t-SNE or UMAP for pictures |
| You must explain each input | a component mixes all columns | feature selection (next lesson) |
| Columns are categories | variance of codes has no meaning | correspondence analysis |
| A few extreme values | squared distances let them steer the direction | fix or cap them first |
| You want to predict y | PCA never looks at y | feature selection, partial least squares |

The last one surprises people. The direction with the most variation need not be the one that predicts:

```python
import numpy as np
rng = np.random.default_rng(9)
big = rng.normal(0, 3, 500)
small = rng.normal(0, 0.5, 500)
ill = small > 0                                   # only the small column decides
X = np.column_stack([big, small])
values, V = np.linalg.eigh(np.cov(X, rowvar=False))
S = (X - X.mean(axis=0)) @ V[:, ::-1]
print("shares:", (values[::-1] / values.sum()).round(3))
for j in range(2):
    print(f"PC{j + 1}: |correlation| with illness = {abs(np.corrcoef(S[:, j], ill)[0, 1]):.2f}")
```

The first component holds over 97% of the variation and tells you almost nothing about the illness. The second, which every rule would drop, holds the answer.

?check | A component explains 3% of the variance. Can it matter for predicting an outcome? | No, small components are always noise | Yes, because PCA never looks at the outcome | Only when the component's eigenvalue is above 1 and the data was standardised first | No, unless it is the first one | 1 | Variance and usefulness for prediction are different things. Test components on the outcome.

---
drill | read

=== mistakes | Mistakes to watch for
- **Forgetting to standardise** columns with different units. The largest numbers win.
- **Thinking PCA picks columns.** Every component mixes all of them, so you still have to measure them all.
- **Keeping two components without saying how much they explain.** Write the shares on the axes.
- **Reading meaning into a sign.** Flip all the signs and nothing changes.
- **Mixing up rows and columns.** NumPy's eigenvectors are columns; scikit-learn's `components_` are rows.
- **Forgetting that `eigh` sorts smallest first.**
- **Fitting the scaler or PCA on new or test data.** Reuse the original means, deviations and directions.
- **Assuming the first components predict best.** PCA has never seen the outcome.
- **Letting outliers steer the first direction.** Look at the data first.

=== summary | Summary
| Idea | Remember |
|---|---|
| covariance matrix | variances on the diagonal; shows which columns repeat each other |
| standardise | when units differ; PCA then uses the correlation matrix |
| principal component | direction of greatest variance, at right angles to earlier ones |
| eigenvector, eigenvalue | the direction; the variance along it |
| score | standardised row times the direction |
| explained variance ratio | eigenvalue divided by the sum of eigenvalues |
| how many to keep | share kept, scree plot, parallel analysis, and above all the purpose |
| reconstruction | scores times directions; error equals the unexplained share |
| loading | correlation of a column with a component |

**Interview questions.** *Explain PCA to a manager.* Many of our columns say the same thing. PCA combines them into a few summary scores that keep most of the differences between customers. *Why standardise first?* PCA follows variance, and variance depends on units. *What do the eigenvalues mean?* The variance of the data along each component; divided by their sum they give the share explained. *Does PCA improve a model?* Sometimes: it removes correlation and noise and speeds up training. It can also drop a small direction that predicts well, so test it. *PCA or feature selection?* Selection when you must explain inputs or stop collecting some; PCA when you only need a compact summary.

=== exam | Principal component analysis exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a two-number summary of patient check-ups
Write a small PCA toolkit with NumPy. `X` is always a 2-D array with patients as rows and measurements as columns.

1. `fit_pca(X)`: a dictionary with `"mean"`, `"sd"` (ddof=1), `"values"` (eigenvalues, largest first) and `"vectors"` (one component per **column**, in the same order). Work on standardised columns. Fix the signs so that the weight with the largest absolute value in each component is positive.
2. `n_components(model, share)`: the smallest number of components whose explained variance ratios add up to at least `share` (allow 1e-9 for rounding).
3. `transform(model, X, k)`: the scores of `X` on the first k components, using the **model's** mean and sd.
4. `rebuild(model, S)`: turn scores back into the **original units**. The number of columns of `S` tells you how many components were kept.
5. `main_columns(model, names, j)`: the two column names with the largest absolute weights in component j (0 is the first), largest first.

project | pcakit
