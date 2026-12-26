=== why | Randomness and matrices
The last NumPy lesson covers two tools that every data scientist uses daily.

**Random numbers.** You need them to split data into training and test sets fairly, to shuffle, to take samples, to create test data, to start a neural network's weights, and to **simulate**: if you cannot work out a probability with a formula, you can play the situation out 100,000 times and count. NumPy's random generator does all of this, and with a **seed** it gives the same "random" numbers every time, so results can be repeated and checked.

**Linear algebra.** A dataset is a matrix: rows are samples, columns are features. A linear model's prediction is a matrix times a vector. Distances between customers, similarity between documents, the solution of a set of equations, PCA: all are linear algebra, and all are one or two lines in NumPy.

```python
import numpy as np
rng = np.random.default_rng(42)
print(rng.integers(1, 7, size=10))          # ten dice rolls
X = np.array([[1, 70], [1, 85], [1, 60]])   # a column of 1s, then weight
w = np.array([5.0, 0.8])                     # intercept and slope
print(X @ w)                                 # three predictions in one step
```

?check | Why give a random generator a seed? | To make the numbers more random | So the same numbers come out every run | To set the largest number it can give | Because normal() will not work without one | 1 | A seed fixes the sequence, so an analysis or a split can be repeated exactly and checked by someone else.

=== rng | The random generator
Modern NumPy code makes a **generator** with `np.random.default_rng(seed)` and calls methods on it. (Older code uses `np.random.seed()` and functions like `np.random.rand()`; they still work, but the generator is the recommended way, and the two give different numbers.)

| Method | Gives | Example |
|---|---|---|
| `rng.integers(low, high, size)` | whole numbers, high **excluded** | dice: `rng.integers(1, 7, 10)` |
| `rng.random(size)` | decimals from 0 up to 1 | probabilities |
| `rng.uniform(low, high, size)` | decimals evenly spread in a range | arrival times |
| `rng.normal(mean, sd, size)` | bell-curve values | heights, measurement noise |
| `rng.choice(a, size, replace, p)` | a sample from an array | picking patients |
| `rng.permutation(a)` | a shuffled copy | random order |
| `rng.shuffle(a)` | shuffles in place | |

```python
import numpy as np
rng = np.random.default_rng(7)
print(rng.integers(1, 7, size=8))
print(np.round(rng.random(4), 3))
print(np.round(rng.uniform(36.0, 38.0, size=3), 2))
print(rng.choice(["A", "B", "C"], size=6))
print(rng.permutation(10))
```

---
**What a seed does.** A computer cannot roll a die; it computes a long sequence of numbers that look random. The seed chooses where the sequence starts. The same seed always gives the same sequence; a different seed gives a different one.

```anim The same seed gives the same numbers
F("A generator seeded with 42 produces this sequence of dice rolls.", T("np.random.default_rng(42).integers(1, 7, 8)"), P("seed 42", np.random.default_rng(42).integers(1, 7, 8)))
F("Run it again, tomorrow or on another computer, and seed 42 gives exactly the same rolls. That is what makes results repeatable.", T("np.random.default_rng(42).integers(1, 7, 8)"), P("seed 42", np.random.default_rng(42).integers(1, 7, 8)), P("seed 42 again", np.random.default_rng(42).integers(1, 7, 8), mark=np.ones(8, bool)))
F("A different seed starts somewhere else in the sequence and gives different rolls.", T("np.random.default_rng(7).integers(1, 7, 8)"), P("seed 42", np.random.default_rng(42).integers(1, 7, 8)), P("seed 7", np.random.default_rng(7).integers(1, 7, 8), hl=np.ones(8, bool)))
F("One generator keeps moving forward: its second call continues the sequence instead of repeating the first.", T("rng = np.random.default_rng(42)\nrng.integers(1, 7, 4); rng.integers(1, 7, 4)"), P("first call", np.random.default_rng(42).integers(1, 7, 8)[:4]), P("second call", np.random.default_rng(42).integers(1, 7, 8)[4:], hl=np.ones(4, bool)))
```

```python
import numpy as np
a = np.random.default_rng(42).normal(size=3)
b = np.random.default_rng(42).normal(size=3)
print(np.array_equal(a, b))         # True: same seed, same numbers
rng = np.random.default_rng(42)
print(rng.normal(size=3))           # the same three numbers again
print(rng.normal(size=3))           # the next three: different
```

Make **one** generator at the top of a script and pass it around; do not re-seed before every call, or your "random" numbers will repeat.

?check | `rng.integers(1, 6, size=1000)` simulates which die? | A normal six-sided die, giving 1 to 6 | A die that only gives 1 to 5 | A die that gives 0 to 6 | A die that gives 1 to 7 | 1 | The high value is excluded, as with range. For a six-sided die use integers(1, 7).

---
**Sampling and shuffling.** `rng.choice` picks from an array. `replace=False` means each element can be picked once (like drawing names from a hat); `replace=True`, the default, allows repeats (like rolling a die). `p=` gives each element its own probability.

```python
import numpy as np
rng = np.random.default_rng(0)
patients = np.arange(100, 120)
print(rng.choice(patients, size=5, replace=False))          # 5 different patients
print(rng.choice(["heads", "tails"], size=6, p=[0.7, 0.3])) # a biased coin
X = np.arange(20).reshape(10, 2); y = np.arange(10)
order = rng.permutation(len(X))           # one shuffled order...
X_shuf, y_shuf = X[order], y[order]       # ...applied to both, so rows stay matched
cut = 8
print(X_shuf[:cut].shape, X_shuf[cut:].shape, y_shuf[cut:])
```

The last part is a **random train/test split**: shuffle the row order once, then cut. Using the same `order` for `X` and `y` keeps each sample with its label, which is exactly what scikit-learn's `train_test_split` does.

?check | You shuffle `X` with `rng.permutation(X)` and `y` with a separate `rng.permutation(y)`. What is wrong? | Nothing: both arrays are now shuffled | The rows of X no longer match their labels in y | permutation cannot shuffle 2-D arrays | The data is shuffled twice, so it is sorted again | 1 | Two separate shuffles give two different orders. Make one order with rng.permutation(len(X)) and index both arrays with it.

---
drill | rng

=== dists | Distributions
Each random method draws from a **distribution**: a rule for how likely each value is. Choosing the right one is how a simulation becomes realistic.

| Distribution | Shape | Real examples | NumPy |
|---|---|---|---|
| uniform | every value in a range equally likely | a random arrival time within an hour | `rng.uniform(a, b, n)` |
| normal | bell curve around a mean | heights, blood pressure, measurement error | `rng.normal(mean, sd, n)` |
| binomial | number of successes in n tries | how many of 20 patients respond | `rng.binomial(n, p, size)` |
| Poisson | count of events in a period | admissions per hour, calls per minute | `rng.poisson(rate, size)` |
| exponential | waiting time between events | time until the next customer | `rng.exponential(scale, size)` |

```python
import numpy as np
rng = np.random.default_rng(1)
bp = rng.normal(120, 15, size=10_000)
print(round(bp.mean(), 1), round(bp.std(), 1))
print(round(((bp > 105) & (bp < 135)).mean(), 3))   # about 68% within 1 sd
print(round(((bp > 90) & (bp < 150)).mean(), 3))    # about 95% within 2 sd
responders = rng.binomial(n=20, p=0.3, size=8)       # 8 trials of 20 patients
print(responders)
admissions = rng.poisson(lam=4.5, size=12)           # 12 hours
print(admissions, admissions.mean())
```

The **68–95–99.7 rule** comes from the normal distribution: about 68% of values lie within one standard deviation of the mean, 95% within two and 99.7% within three. The simulation above checks it numerically.

```anim A histogram of samples takes the shape of the distribution
x = np.random.default_rng(3).normal(0, 1, 5000)
c, e = np.histogram(x, bins=np.arange(-3, 3.5, 1.0))
lab = [f"{e[i]:.0f} to {e[i+1]:.0f}" for i in range(len(c))]
F("Draw 5,000 values from a normal distribution with mean 0 and sd 1, then count how many fall in each band of width 1.", T("x = rng.normal(0, 1, 5000)\nnp.histogram(x, bins=np.arange(-3, 3.5, 1))"), P("band", np.array(lab)), P("count", c))
F("The bands nearest the mean, −1 to 0 and 0 to 1, hold the most values: about 34% each, 68% together.", T("within 1 sd"), P("band", np.array(lab), hl=[(0, 2), (0, 3)]), P("count", c, mark=[(0, 2), (0, 3)]))
F("Adding the next band on each side brings the share to about 95%: values more than 2 sd from the mean are rare.", T("within 2 sd"), P("band", np.array(lab), hl=[(0, 1), (0, 2), (0, 3), (0, 4)]), P("count", c, mark=[(0, 1), (0, 2), (0, 3), (0, 4)]))
F("The outer bands hold only a few dozen values each. The same shape appears whatever the mean and sd: a bell curve.", T("share outside 2 sd ≈ 5%"), P("band", np.array(lab), hl=[(0, 0), (0, 5)]), P("count", c, hl=[(0, 0), (0, 5)]))
```

?check | Which distribution best models the number of patients arriving in an hour? | Normal, because most things follow a bell curve | Poisson | Uniform, because arrivals are random | Binomial with n = 1 for each patient | 1 | Counts of events in a fixed period, happening independently at a steady average rate, follow a Poisson distribution.

---
drill | dists

=== sim | Simulation
A **Monte Carlo simulation** answers a probability question by playing it out many times. You write down how one trial works, run it 100,000 times with vectorised random numbers, and count how often the outcome happens.

Example: a clinic has 6 doctors. Each hour the number of patients follows a Poisson distribution with an average of 5. How often does more than 6 arrive, so that someone waits?

```python
import numpy as np
rng = np.random.default_rng(0)
arrivals = rng.poisson(lam=5, size=100_000)
print("share of hours with a wait:", (arrivals > 6).mean())
for doctors in range(5, 10):
    print(doctors, "doctors:", round((arrivals > doctors).mean(), 4))
```

With one line per question you can compare staffing levels. The answer gets more precise as the number of trials grows: the error shrinks with the square root of the number of trials, so 100 times more trials gives about 10 times more precision.

---
A classic two-step example: the **birthday problem**. In a group of 23 people, what is the chance that two share a birthday? Simulate many groups at once as a table, one row per group:

```python
import numpy as np
rng = np.random.default_rng(1)
groups = rng.integers(0, 365, size=(50_000, 23))       # 50,000 groups of 23
sorted_g = np.sort(groups, axis=1)
has_pair = (np.diff(sorted_g, axis=1) == 0).any(axis=1)
print(round(has_pair.mean(), 3))                         # about 0.507
```

Sorting each row puts equal birthdays next to each other, so a difference of 0 between neighbours means a shared birthday. Many people guess around 5%; the true answer is just over 50%.

---
The **bootstrap** uses the same idea on real data, to answer "how sure am I?" Resample your data **with replacement** many times, compute the statistic each time, and look at how much it varies. The middle 95% of those values is a 95% **confidence interval**:

```python
import numpy as np
rng = np.random.default_rng(2)
wait = np.array([12, 35, 8, 22, 41, 15, 19, 27, 9, 30, 18, 25])   # 12 measured waits
boot = rng.choice(wait, size=(10_000, len(wait)), replace=True)    # 10,000 resamples
means = boot.mean(axis=1)
lo, hi = np.percentile(means, [2.5, 97.5])
print(f"mean wait {wait.mean():.1f} min, 95% CI {lo:.1f} to {hi:.1f}")
```

Each row of `boot` is a new sample of 12 waits drawn from the 12 real ones, so some appear twice and some not at all. The spread of the 10,000 means shows how much the average could change with a different sample.

!def Monte Carlo simulation | Estimating a probability or quantity by running many random trials and counting outcomes. The estimate's error shrinks as 1 / √(number of trials). The **bootstrap** applies it to data: resample with replacement to see how much a statistic varies.

?check | A simulation of 10,000 trials gives a probability of 0.31, accurate to about ±0.01. Roughly how many trials give ±0.001? | 20,000 trials, twice as many | 1,000,000 trials | 100,000 trials, ten times as many | 10,001 trials, one more than now | 1 | Error shrinks with the square root: 10 times more precise needs 10² = 100 times more trials.

---
drill | sim

=== vectors | Vectors, dot products and distances
A **vector** is a 1-D array viewed as a point or a direction: a patient's (age, weight, blood pressure), a document's word counts, a customer's spending by category. Three operations come up constantly.

The **dot product** multiplies matching elements and adds them up: `a @ b`, or `np.dot(a, b)`. It is the heart of a linear model: features times weights, summed.

```python
import numpy as np
x = np.array([1, 0, 1])          # smoker, diabetic, over 65
w = np.array([2.0, 1.5, 1.0])    # risk weights
print(x @ w)                     # 1×2 + 0×1.5 + 1×1 = 3.0
print((x * w).sum())             # the same thing, spelled out
print(np.dot(x, w))
```

```anim The dot product: multiply pairs, then add
x = np.array([3, 1, 2]); w = np.array([0.5, 2.0, 1.5])
F("Two vectors of the same length: features x and weights w.", T("x @ w"), P("x", x), P("w", w))
F("Multiply matching elements: 3 × 0.5, 1 × 2.0, 2 × 1.5.", T("x * w"), P("x", x), O("×"), P("w", w), O("="), P("products", x * w, hl=np.ones(3, bool)))
F("Add the products: 1.5 + 2 + 3 = 6.5. One number: this is `x @ w`.", T("(x * w).sum()   # same as x @ w"), P("products", x * w, hl=np.ones(3, bool)), O("sum →"), P("x @ w", x @ w, mark=True))
```

The **length** (or norm) of a vector is `np.linalg.norm(v)`, the square root of the sum of squares. The **distance** between two points is the length of their difference. This is the straight-line (Euclidean) distance used by k-nearest neighbours and clustering:

```python
import numpy as np
a = np.array([3, 4])
print(np.linalg.norm(a))                    # 5.0: a 3-4-5 triangle
p = np.array([45, 70, 130]); q = np.array([50, 82, 128])
print(round(np.linalg.norm(p - q), 2))      # distance between two patients
print(np.abs(p - q).sum())                  # Manhattan distance: sum of absolute differences
```

---
**Cosine similarity** measures how alike two vectors point, ignoring their length: 1 for the same direction, 0 for unrelated, −1 for opposite. It is the standard way to compare documents and embeddings in NLP and search:

```python
import numpy as np
def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
doc1 = np.array([3, 0, 1, 2])      # word counts for: model, cat, data, train
doc2 = np.array([6, 0, 2, 4])      # the same mix, twice as long
doc3 = np.array([0, 5, 0, 0])
print(round(cosine(doc1, doc2), 3), round(cosine(doc1, doc3), 3))
```

`doc2` is twice as long as `doc1` but has the same mix of words, so their cosine similarity is exactly 1: long and short documents on the same topic count as alike.

Scale matters for distances. If one feature is income (tens of thousands) and another is age (tens), the distance is almost entirely income. Standardise the columns first (lesson 3) so each feature counts fairly.

?check | Two documents have cosine similarity 1.0 but very different lengths. What does that mean? | They are exactly the same text, word for word | They use words in the same proportions | The longer one copied from the shorter one | They share no words at all | 1 | Cosine similarity ignores length and compares direction: the same mix of words gives 1.

---
drill | vectors

=== matrix | Matrices
A **matrix** is a 2-D array. The **matrix product** `A @ B` takes the dot product of each **row** of A with each **column** of B. It needs the inner sizes to match: (m, n) @ (n, p) gives (m, p).

The most important case in data science is a data matrix times a weight vector: (samples, features) @ (features,) gives one prediction per sample.

```python
import numpy as np
X = np.array([[1, 70, 1.75],
              [1, 85, 1.80],
              [1, 60, 1.62]])        # a column of 1s for the intercept, weight, height
w = np.array([-30.0, 0.9, 20.0])
print(X @ w)                         # one prediction per row
print(X.shape, w.shape, (X @ w).shape)
try:
    X @ np.ones(2)               # 3 features but only 2 weights
except ValueError as e:
    print("ValueError:", str(e)[:70])
```

```anim A matrix product: each row of A with each column of B
A = np.array([[1, 2], [3, 4], [5, 6]]); B = np.array([[1, 0, 2], [0, 1, 1]])
F("A has shape (3, 2) and B has shape (2, 3). The inner sizes, 2 and 2, match, so A @ B has shape (3, 3).", T("A @ B   # (3, 2) @ (2, 3) → (3, 3)"), P("A", A), O("@"), P("B", B))
F("Result [0, 0] is row 0 of A with column 0 of B: 1×1 + 2×0 = 1.", T("(A @ B)[0, 0] = 1*1 + 2*0"), P("A", A, hl=[(0, 0), (0, 1)]), O("@"), P("B", B, hl=[(0, 0), (1, 0)]), O("="), P("A @ B", A @ B, mark=[(0, 0)]))
F("Result [0, 2] is row 0 of A with column 2 of B: 1×2 + 2×1 = 4.", T("(A @ B)[0, 2] = 1*2 + 2*1"), P("A", A, hl=[(0, 0), (0, 1)]), O("@"), P("B", B, hl=[(0, 2), (1, 2)]), O("="), P("A @ B", A @ B, mark=[(0, 2)]))
F("Result [2, 1] is row 2 of A with column 1 of B: 5×0 + 6×1 = 6. Every cell is one row-column dot product.", T("(A @ B)[2, 1] = 5*0 + 6*1"), P("A", A, hl=[(2, 0), (2, 1)]), O("@"), P("B", B, hl=[(0, 1), (1, 1)]), O("="), P("A @ B", A @ B, mark=[(2, 1)]))
```

`A @ B` is not the same as `A * B`. `*` multiplies element by element and needs equal (or broadcastable) shapes; `@` combines rows with columns. And order matters: `A @ B` and `B @ A` are usually different, and often only one of them is allowed.

?check | `X` has shape (500, 4) and `w` has shape (4,). What is the shape of `X @ w`? | (4,), one value per feature | (500,) | (500, 4), the shape of X | a ValueError | 1 | (500, 4) @ (4,): the inner sizes match and disappear, leaving one value per row, 500 predictions.

---
Other matrix tools you will meet:

| Tool | Does | Used for |
|---|---|---|
| `A.T` | transpose | `X.T @ X` in regression formulas |
| `np.eye(n)` | identity matrix: `I @ A == A` | regularisation (ridge) |
| `np.linalg.solve(A, b)` | solves A x = b | systems of equations, regression |
| `np.linalg.inv(A)` | inverse | rarely: `solve` is faster and more accurate |
| `np.linalg.det(A)` | determinant; 0 means no unique solution | checking a system |
| `np.linalg.lstsq(X, y)` | least-squares fit | fitting a line to data |
| `np.linalg.eig`, `svd` | eigenvalues, singular values | PCA, recommender systems |

**Solving equations.** A pharmacy mixes two stock solutions to make 10 litres with 4% of a drug; stock A is 2%, stock B is 5%. Unknowns: litres of A (a) and B (b). Equations: a + b = 10 and 0.02a + 0.05b = 0.4.

```python
import numpy as np
A = np.array([[1, 1], [0.02, 0.05]])
b = np.array([10, 0.4])
x = np.linalg.solve(A, b)
print(np.round(x, 3))          # litres of A and B
print(np.allclose(A @ x, b))   # check the answer
```

---
**Fitting a line by least squares.** Linear regression finds weights w that make `X @ w` as close as possible to `y`. `np.linalg.lstsq` solves it directly; a column of 1s in `X` gives the intercept:

```python
import numpy as np
age = np.array([25, 35, 45, 55, 65, 75])
bp = np.array([116, 121, 127, 136, 140, 151])
X = np.column_stack([np.ones(len(age)), age])
w, *_ = np.linalg.lstsq(X, bp, rcond=None)
print(np.round(w, 3))              # intercept and slope
pred = X @ w
print(np.round(pred, 1))
print(round(np.sqrt(((bp - pred) ** 2).mean()), 2), "RMSE")
```

The slope says blood pressure rises by about 0.7 per year of age in this data. This is exactly what scikit-learn's `LinearRegression` computes; now you know what is inside it.

!def Matrix product | `A @ B` combines each row of A with each column of B by a dot product. Shapes (m, n) @ (n, p) give (m, p): the inner sizes must match. It differs from `A * B` (element by element), and `A @ B` is usually not `B @ A`.

?check | To solve a system of equations A x = b in NumPy, the best choice is? | `np.linalg.inv(A) * b` | `np.linalg.solve(A, b)` | `A @ b`, which multiplies them | `b / A`, dividing element by element | 1 | solve is faster and more accurate than computing an inverse. Note that inv(A) * b would also be wrong, because * is not the matrix product.

---
drill | matrix

=== mistakes | Mistakes to watch for
- **integers excludes high.** A die is `rng.integers(1, 7)`.
- **Re-seeding before every call.** Make one generator and keep using it.
- **Shuffling X and y separately.** Use one permutation for both.
- **Old and new APIs mixed.** `np.random.seed` does not affect `default_rng`.
- **Too few trials.** Precision grows only with the square root of the number of trials.
- **`*` instead of `@`.** Element by element is not the matrix product.
- **Order in matrix products.** `A @ B` is not `B @ A`; check the inner sizes.
- **Inverting to solve.** Use `np.linalg.solve`.
- **Distances on unscaled features.** Standardise first.

=== summary | Summary
| Idea | Remember |
|---|---|
| generator | `rng = np.random.default_rng(seed)`; same seed, same numbers |
| methods | `integers` (high excluded), `random`, `uniform`, `normal`, `choice`, `permutation` |
| split | one `permutation(len(X))` for both X and y, then cut |
| distributions | uniform, normal (68–95–99.7), binomial, Poisson, exponential |
| simulation | many vectorised trials, then count; error ∝ 1/√n |
| bootstrap | resample with replacement; percentiles of the statistic give a CI |
| vectors | `a @ b` dot product, `norm` length, distance = norm of difference, cosine similarity |
| matrices | (m, n) @ (n, p) → (m, p); X @ w gives predictions |
| linalg | `solve`, `lstsq`, `inv` (avoid), `det`, `eig`, `svd` |

**Interview questions.** *How do you make an analysis with random numbers reproducible?* Create one generator with a fixed seed, `np.random.default_rng(seed)`, and use it throughout. *What is the bootstrap?* Resampling the data with replacement many times to estimate how much a statistic varies, giving a confidence interval. *What is the difference between `*` and `@`?* `*` multiplies element by element; `@` is the matrix product, combining rows of the first with columns of the second.

=== exam | Random numbers and linear algebra exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a clinic's planning tools
Write these functions. Each random function receives a generator `rng`, so results can be repeated.

1. `split(X, y, share, rng)`: shuffle with one permutation, then return `(X_train, X_test, y_train, y_test)` with the first `int(len(X) * share)` shuffled rows for training.
2. `wait_share(rate, doctors, trials, rng)`: simulate `trials` hours of Poisson arrivals with average `rate`; return the share of hours with more arrivals than doctors.
3. `boot_ci(data, trials, rng)`: the 2.5th and 97.5th percentiles of the bootstrap means, as a tuple of two floats.
4. `nearest(points, i)`: the row number of the point closest to `points[i]` (not itself), by Euclidean distance.
5. `fit_line(x, y)`: the intercept and slope of the least-squares line, as an array of 2 values.

project | clinic
