=== why | Six customer groups that do not exist
A supermarket chain has 200 customers in a test. For each one it knows the spending in 20 product groups. An analyst makes a **map**: one dot per customer, and similar customers close together. The map shows clumps, and the marketing team wants a campaign for each clump.

A colleague makes the same kind of map from pure chance.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
rng = np.random.default_rng(1)
X = rng.normal(size=(200, 20))                    # 200 customers, 20 columns, no groups at all
flat = TSNE(perplexity=5, random_state=0).fit_transform(X)
def six_groups(A): return KMeans(6, n_init=10, random_state=0).fit_predict(A)
print("groups found on the map, judged on the map:     ",
      round(float(silhouette_score(flat, six_groups(flat))), 2))
print("the same groups, judged on the 20 columns:      ",
      round(float(silhouette_score(X, six_groups(flat))), 2))
```

The silhouette (lesson 16) says how well groups are separated: near 1 is clear, near 0 means no separation. On the map the six groups score 0.38. In the 20 real columns the same groups score 0.01. The groups come from the map, not from the customers.

```figure Pure chance, and still the map shows small clumps and empty places
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
X = np.random.default_rng(1).normal(size=(200, 20)); m = TSNE(perplexity=5, random_state=0).fit_transform(X); g = KMeans(6, n_init=10, random_state=0).fit_predict(m); P = X[:, :2]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.3)); C = ["#16171B", "#2F5BD3", "#8A92A6", "#1F8A4F", "#B42318", "#B9BDC7"]
for a, Z, t in [(ax[0], P, "Two of the 20 columns"), (ax[1], m, "Map of all 20 columns")]:
    a.scatter(Z[:, 0], Z[:, 1], s=13, c=[C[i] for i in g]); a.set_title(t, fontsize=10.5); a.set_xticks([]); a.set_yticks([])
ax[0].set_xlabel("same six colours: fully mixed", fontsize=9.5); ax[1].set_xlabel("six “groups” found on the map", fontsize=9.5); fig.tight_layout()
```

Maps such as t-SNE and UMAP can show patterns that no table shows. But they are drawings with rules of their own. This lesson teaches how the drawing is made and how to check it.

All data in this lesson is invented and made by the code.

!def Map (low-dimensional embedding) | A placement of the rows of a table as points in two or three dimensions, made so that chosen relations between the rows, such as which rows are close, are kept as well as possible.

?check | A map of the customers shows six clumps. What do you know at this point? | There are six kinds of customers | The columns were not scaled | The clumps still have to be checked | The map is wrong | 2 | A map can show clumps in pure chance. Check them in the original columns.

=== need | What a map must lose
Take three customers who are all equally different from each other. On paper you can draw them: a triangle with equal sides. Now add a fourth customer who is just as far from each of the three. On flat paper this is impossible.

In general, p columns have room for p + 1 points with equal distances: 21 customers in 20 columns, but only 3 on a flat map. With more, the map **must** change some distances.

```python
import numpy as np
from scipy.spatial.distance import pdist
for n in [3, 4, 6, 10]:                           # n equally different customers
    angle = 2 * np.pi * np.arange(n) / n          # a fair try: equal places on a circle
    flat = np.column_stack([np.cos(angle), np.sin(angle)])
    d = pdist(flat)                               # all distances between pairs on the map
    print(f"{n:2} customers: the farthest pair is {d.max() / d.min():.2f} times"
          f" as far apart as the nearest")
```

Three customers fit perfectly. With four, some pairs already look 1.41 times as far apart as others, although all are equally different. So never ask "is this map correct?". Ask **"what does it keep, and what does it lose?"**

---
Always start with **PCA**. Data Science lesson 9 teaches it in detail. A PCA map shows the two components with the most variance. It is fast, it gives the same result each time (apart from flipped signs), its axes are weighted sums of your columns, and it reports how much variance it keeps.

A factory has 240 pumps with 20 sensors. The pumps run in six different states, but the analyst does not know this. The 20 readings are already on one scale.

```python
import numpy as np
from sklearn.decomposition import PCA
rng = np.random.default_rng(0)
centre = rng.normal(0, 1.6, (6, 20))              # six states, 20 sensors
state = rng.integers(0, 6, 240)
X = centre[state] + rng.normal(size=(240, 20))
share = PCA().fit(X).explained_variance_ratio_
print("share of variance, first 6 components:", share[:6].round(2))
print("kept by a map with 2 components:      ", share[:2].sum().round(2))
print("kept by 5 components:                 ", share[:5].sum().round(2))
```

A flat PCA map keeps 45% of the variance. Components 3 to 5 also hold real differences between the states, so on the flat map some states lie on top of each other.

**Scale the columns first** if they have different units (lesson 5). Otherwise, income in euros next to age in years gives a map of income alone.

!real Finding measurement errors | A hospital laboratory can draw a PCA map of each day's blood tests. A sample far away from all others can be a rare illness or a broken tube, so a person should look at it.

?check | The first two components keep 45% of the variance. What follows for the PCA map? | 45% of the rows are missing on the map | Near points may be far apart in the data | The PCA failed, because it must keep 100% | Points far apart on the map may be equal in the data | 1 | A PCA map is a shadow of the data. Far things can fall on the same place, but the shadow never makes a distance larger.

---
To compare maps, we need a number. The most useful question for a map is: **are the neighbours on the map also neighbours in the data?**

Take the k nearest rows of each row in the data, and its k nearest points on the map. Count how many appear in both lists.

```anim Counting the neighbours that survive
D = np.array([[0, 2, 3, 7, 8], [2, 0, 4, 6, 9], [3, 4, 0, 5, 7], [7, 6, 5, 0, 1], [8, 9, 7, 1, 0]]); M = np.array([1.0, 2.0, 5.0, 6.0, 9.0]); E = np.abs(M[:, None] - M); n = list("ABCDE")
f = lambda A: pd.DataFrame(A, index=n, columns=n)
def two(A): B = A + np.eye(5) * 99; return [(i, int(j)) for i in range(5) for j in np.argsort(B[i], kind="stable")[:2]]
a, b = two(D), two(E); both = [c for c in a if c in b]
F("Five patients. The table holds their real distances, measured with many lab values.", T("distances in the data"), P("data", f(D)))
F("Mark the two nearest patients in each row. For A these are B and C.", T("k = 2, data"), P("data", f(D), hl=a))
F("A map puts the five on a line, at these places. It has its own distances.", T("places on the map"), P("map", pd.DataFrame([M], columns=n, index=["place"])))
F("Mark the two nearest patients on the map.", T("k = 2, map"), P("map distances", f(E), hl=b))
F("Green: neighbours in the data that are also neighbours on the map.", T("in both lists"), P("data", f(D), mark=both))
F(f"{len(both)} of the 10 neighbours survived. This map keeps {len(both) / 10:.0%} of the neighbours.", T(f"{len(both)} / (5 * 2)"), P("share kept", len(both) / 10, mark=True))
```

!formula Neighbours kept | `kept(k) = average over all rows of (number of rows in both lists) / k`. Here k is the number of neighbours, and the two lists hold the k nearest rows in the data and the k nearest points on the map.

A random map also keeps some neighbours by luck. With n rows, the expected share is `k / (n − 1)`: for 10 neighbours among 240 rows, 10 / 239 = 4%. This is the chance level.

!def Neighbour preservation | The average share of a row's k nearest rows in the original columns that are also among its k nearest points on the map.

?check | A map of 101 shops keeps 12% of the 10 nearest neighbours. How good is it? | Good, because 12 is more than 10 | Excellent, because each shop keeps 12 neighbours | It cannot be judged without the names of the shops | Hardly better than chance, which gives 10% | 3 | Chance gives 10 / 100 = 10%.

---
Now compare three maps of the same pumps: random places, PCA, and **t-SNE**, which the next topic explains. We also ask a second question: is the **order of the distances** kept? For this we compare all pairs with the Spearman correlation, which compares ranks (1 is the same order, 0 is no relation).

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
rng = np.random.default_rng(0)
centre = rng.normal(0, 1.6, (6, 20))
state = rng.integers(0, 6, 240)
X = centre[state] + rng.normal(size=(240, 20))

def nearest(A, k):
    d = squareform(pdist(A))
    np.fill_diagonal(d, np.inf)                   # a row is not its own neighbour
    return d.argsort(axis=1)[:, :k]
def kept(A, B, k=10):
    pairs = zip(nearest(A, k), nearest(B, k))
    return np.mean([len(set(a) & set(b)) / k for a, b in pairs])

maps = {"random": rng.normal(size=(240, 2)), "PCA": PCA(2).fit_transform(X),
        "t-SNE": TSNE(random_state=0).fit_transform(X)}
print("map     neighbours kept   order of distances   trustworthiness")
for name, M in maps.items():
    far = spearmanr(pdist(X), pdist(M))[0]
    print(f"{name:7} {kept(X, M):10.2f} {far:20.2f} {trustworthiness(X, M, n_neighbors=10):17.2f}")
```

t-SNE keeps 56% of the near neighbours and PCA 29%. PCA keeps the order of the distances better: 0.82 against 0.67. They answer different questions.

The last column, **trustworthiness**, is a common measure from scikit-learn. It is lower if points that are near on the map are far in the data. Even the random map gets about 0.5, so do not read 0.9 as "90% correct".

```figure The same pumps: PCA mixes states, t-SNE separates them but invents the gaps
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
rng = np.random.default_rng(0); c = rng.normal(0, 1.6, (6, 20)); s = rng.integers(0, 6, 240); X = c[s] + rng.normal(size=(240, 20)); C = ["#16171B", "#2F5BD3", "#8A92A6", "#1F8A4F", "#B42318", "#B9BDC7"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.3))
for a, M, t in [(ax[0], PCA(2).fit_transform(X), "PCA: 29% of neighbours kept"), (ax[1], TSNE(random_state=0).fit_transform(X), "t-SNE: 56% of neighbours kept")]:
    a.scatter(M[:, 0], M[:, 1], s=12, c=[C[i] for i in s]); a.set_title(t, fontsize=10); a.set_xticks([]); a.set_yticks([])
ax[0].set_xlabel("component 1", fontsize=9.5); ax[0].set_ylabel("component 2", fontsize=9.5); ax[1].set_xlabel("axes without a meaning", fontsize=9.5); fig.tight_layout()
```

?check | You need a map to see which regions differ **most** from each other. Which number should guide you? | The share of the 5 nearest neighbours kept | The number of clumps that can be seen | The order of distances kept | The speed of the program | 2 | "Differ most" is a question about large distances. Neighbour shares say nothing about them.

!key Every map loses something | A flat map cannot keep all distances. Start with PCA, then measure two things: the share of near neighbours kept, and the order of the distances. Compare the first with chance.

---
drill | need

=== tsne | How t-SNE draws its map
The name t-SNE is short for **t-distributed stochastic neighbour embedding**. Laurens van der Maaten and Geoffrey Hinton published it in 2008. The plan has three steps:

1. In the data, turn distances into **similarities**: a number for each pair that says "how much are these two neighbours?".
2. Put the points on a map and calculate similarities there too.
3. Move the points until the two lists of similarities agree as well as possible.

Step 1 works row by row. Place a bell curve (a normal curve) on one row, so that near rows get a high value and far rows almost nothing. Then divide by the sum, so that the values add up to 1.

!formula Similarity in the data | `p(j given i) = exp(−d(i,j)² / 2s²) / sum over all k ≠ i of exp(−d(i,k)² / 2s²)`. Here d is the distance between two rows, s is the width of the bell curve for row i, and k runs over all other rows.

```anim From distances to similarities for one patient
d = np.array([1.0, 2.0, 2.0, 4.0]); e = lambda s: np.exp(-d ** 2 / (2 * s * s)); a, b = e(1), e(2); p, q = a / a.sum(), b / b.sum(); H = lambda v: 2 ** -(v * np.log2(v)).sum(); n = ["Bo", "Cy", "Di", "Ed"]; f = lambda v: pd.DataFrame([np.round(v, 3)], columns=n, index=["Ann"])
F("The distances from Ann to four other patients.", T("d"), P("distance", f(d)))
F("The bell curve with width 1: near patients get much, far ones almost nothing.", T("exp(-d**2 / (2 * 1**2))"), P("height", f(a), hl=[(0, 0)]))
F("Divide by the sum. Bo gets 69% of Ann's attention, and Ed almost nothing.", T("height / height.sum()"), P("similarity", f(p), mark=[(0, 0)]))
F("With width 2 the attention is spread over more patients.", T("the same, with width 2"), P("similarity", f(q), mark=np.ones((1, 4), bool)))
F(f"How many patients does Ann really look at? The perplexity counts them: {H(p):.1f} for width 1 and {H(q):.1f} for width 2.", T("2 ** entropy"), P("width 1", round(H(p), 1), hl=True), P("width 2", round(H(q), 1), hl=True))
```

The last step needs a word. **Perplexity** is 2 to the power of the entropy (lesson 10) of these shares. If one row looks at 5 others equally, its perplexity is exactly 5. So read it as the **effective number of neighbours**.

!def t-SNE | A method that places the rows on a map so that near neighbours in the table are near on the map. It compares similarities between pairs in both spaces and lowers their KL divergence.

!def Perplexity | 2 to the power of the entropy, in bits, of the similarities of one row. It can be read as the effective number of neighbours that the row looks at. In t-SNE the user chooses it.

?check | A row gives the similarity 0.25 to each of four other rows and 0 to the rest. What is its perplexity? | 0.25 | 4 | 2 | 1, because the four similarities add up to one | 1 | Four equal shares have an entropy of 2 bits, and 2² = 4: the row looks at four neighbours.

---
You choose **one** perplexity. The program then searches a **different width s for each row**: too many neighbours, make s smaller; too few, make it larger.

```python
import numpy as np
rng = np.random.default_rng(2)
town    = rng.normal(0, 1, (50, 2))               # 50 shops close together
country = rng.normal(0, 8, (50, 2)) + [60, 0]     # 50 shops far from each other
X = np.vstack([town, country])
d2 = ((X[:, None] - X[None]) ** 2).sum(axis=2)    # squared distances of all pairs

def shares(row, s):
    h = np.exp(-d2[row] / (2 * s ** 2))
    h[row] = 0                                    # a row is not its own neighbour
    return h / h.sum()
def perplexity(p):
    p = p[p > 0]
    return 2 ** -(p * np.log2(p)).sum()
def width(row, goal):
    low, high = 0.01, 1000.0
    for _ in range(60):
        s = (low + high) / 2
        if perplexity(shares(row, s)) > goal: high = s
        else: low = s
    return s

for name, row in [("a town shop", 0), ("a country shop", 50)]:
    s = width(row, 10)
    print(f"{name:15} width {s:5.2f}   perplexity {perplexity(shares(row, s)):.1f}")
```

The country shop needs a width of 3.76, about 13 times larger, to reach 10 neighbours. This has a price: **t-SNE forgets how dense a region is**. On the map, both groups of shops will look about equally wide.

Ann can look more at Bo than Bo at Ann, so the two directions are averaged. The similarity of a pair is `P(i,j) = (p(j given i) + p(i given j)) / 2n`, where n is the number of rows, and all values add up to 1.

?check | Why does each row get its own width? | So that all rows look at the same number of neighbours | So that the program needs less memory | So that the axes get a meaning | So that all distances become equal | 0 | One width for all would give rows in thin regions almost no neighbours, and rows in dense regions far too many.

---
On the map we need similarities too. An older method used a bell curve there as well, and it had a problem. In 20 columns there is room for very many rows at a middle distance. A flat map has little room there, so everything is pressed into the centre. This is the **crowding problem**.

The solution is a curve with a **long tail** on the map: `1 / (1 + d²)`. It is Student's t-distribution with one degree of freedom, and it gives the method its "t".

```figure The long tail lets middle distances grow on the map
d = np.linspace(0, 6, 300); g = np.exp(-d ** 2 / 2); t = 1 / (1 + d ** 2); fig, ax = plt.subplots(figsize=(5.8, 3.2))
ax.plot(d, g, color="#8A92A6", lw=2.2); ax.plot(d, t, color="#2F5BD3", lw=2.4); a = np.sqrt(2 * np.log(10)); ax.plot([0, 3], [.1, .1], color="#16171B", lw=1, ls=":"); ax.scatter([a, 3], [.1, .1], color=["#8A92A6", "#2F5BD3"], s=36, zorder=4)
ax.annotate("", (2.95, .1), (a + .06, .1), arrowprops=dict(arrowstyle="->", color="#B42318", lw=1.8)); ax.text(3.15, .13, "same similarity of 0.1,\nbut farther apart", fontsize=9.5, color="#B42318"); ax.text(1.05, .68, "bell curve (data)", fontsize=9.5, color="#6B7180"); ax.text(3.6, .02 + .28, "long tail (map): 1 / (1 + d²)", fontsize=9.5, color="#2F5BD3", ha="left"); ax.set_xlim(0, 7.4); ax.set_xticks(range(7)); ax.set_xlabel("distance"); ax.set_ylabel("similarity before dividing")
```

A pair with a similarity of 0.1 sits at distance 2.1 under the bell curve, but at 3.0 under the long tail. So moderately different rows may move far apart. This makes room, and it widens the gaps between groups. **The gaps are partly a product of the method.**

!formula Similarity on the map | `Q(i,j) = (1 / (1 + D(i,j)²)) / sum over all pairs of (1 / (1 + D²))`. Here D(i,j) is the distance between the points i and j on the map. All Q add up to 1.

!def Crowding problem | The effect that a flat map has too little area to show all the rows that lie at a middle distance in many dimensions, so that they are pressed together in the centre.

?check | Why are there often wide empty gaps between the groups of a t-SNE map? | The gaps show true distances | Rows in the gaps were removed | The perplexity was too large | The long tail pushes unlike rows apart | 3 | With the long tail, even a small difference in similarity can become a large distance.

---
Now both lists exist: P from the data and Q from the map. The cost says how badly Q describes P. It is the **Kullback-Leibler divergence**, KL for short.

!formula Cost of t-SNE | `KL = sum over all pairs of P(i,j) × ln(P(i,j) / Q(i,j))`. Here P is the similarity in the data and Q the similarity on the map. KL is 0 if all pairs agree, and never negative.

If two rows are neighbours in the data (P large) but far on the map (Q small), the cost is high. If two strangers (P near 0) lie close on the map, the cost is small. So t-SNE cares most about **keeping neighbours together**.

The program lowers the cost with gradient descent (lesson 2). Each pair pulls or pushes:

```anim One step of t-SNE on a line
n = list("ABC"); pr = ["A-B", "A-C", "B-C"]; Pm = np.array([.6, .2, .2]); I = [(0, 1), (0, 2), (1, 2)]
def q(y): t = np.array([1 / (1 + (y[i] - y[j]) ** 2) for i, j in I]); return t, t / t.sum()
y = np.array([0.0, 2.0, 3.0]); t, Q = q(y); K = lambda Q: (Pm * np.log(Pm / Q)).sum(); f = lambda v, c: pd.DataFrame([np.round(v, 2)], columns=c, index=[""])
g = np.zeros(3)
for (i, j), p, qq, tt in zip(I, Pm, Q, t): h = 4 * (p - qq) / 2 * (y[i] - y[j]) * tt; g[i] += h; g[j] -= h
z = y - g; Q2 = q(z)[1]
F("Similarities in the data: A and B are close. C is a stranger to both.", T("P, all pairs add up to 1"), P("P", f(Pm, pr), hl=[(0, 0)]))
F("A bad start on the map: B sits next to C.", T("places on a line"), P("place", f(y, n)))
F("Similarities on the map with the long tail, divided by their sum.", T("1 / (1 + D**2), then divide"), P("Q", f(Q, pr), hl=[(0, 2)]))
F("P minus Q. Plus means pull together, minus means push apart.", T("P - Q"), P("pull (+) or push (-)", f(Pm - Q, pr), mark=[(0, 0)], hl=[(0, 2)]))
F("One gradient step moves every point a little: B goes to A, and C goes away.", T("place - gradient"), P("before", f(y, n)), O("→"), P("after", f(z, n), mark=np.ones((1, 3), bool)))
F("The cost has fallen. Repeat this hundreds of times.", T("sum of P * ln(P / Q)"), P("KL before", round(K(Q), 2)), O("→"), P("KL after", round(K(Q2), 2), mark=True))
```

!def Kullback-Leibler divergence | A measure of how badly one list of shares Q describes another list P: the sum of P × ln(P / Q). It is 0 when the lists are equal. Exchanging P and Q changes the result.

?check | For one pair, P is 0.02 and Q is 0.05. What happens to the two points in the next step? | They are pulled together | They are pushed apart | They stay, because P is not zero | They change places with one another on the map | 1 | P − Q is negative: on the map the pair looks more similar than it is in the data.

---
The complete method fits in about twenty lines. We take 40 invented fields with five soil measurements, and compare our cost with the one that scikit-learn reaches.

```python
import numpy as np
from sklearn.manifold import TSNE
rng = np.random.default_rng(0)
soil = np.arange(40) % 3
X = rng.normal(0, 3, (3, 5))[soil] + rng.normal(size=(40, 5))
n, goal = 40, 8
d2 = ((X[:, None] - X[None]) ** 2).sum(axis=2)
P = np.zeros((n, n))
for i in range(n):                                # step 1: similarities in the data
    low, high = 0.01, 100.0
    for _ in range(50):
        s = (low + high) / 2
        h = np.exp(-d2[i] / (2 * s ** 2)); h[i] = 0; p = h / h.sum()
        q = p[p > 0]
        if 2 ** -(q * np.log2(q)).sum() > goal: high = s
        else: low = s
    P[i] = p
P = (P + P.T) / (2 * n)

def similar(Y):                                   # step 2: similarities on the map
    t = 1 / (1 + ((Y[:, None] - Y[None]) ** 2).sum(axis=2))
    np.fill_diagonal(t, 0)
    return t, t / t.sum()
def cost(Y):
    Q, m = similar(Y)[1], P > 0
    return (P[m] * np.log(P[m] / Q[m])).sum()

Y, speed = rng.normal(0, 0.01, (n, 2)), 0         # step 3: move the points
for step in range(501):
    if step in (0, 50, 200, 500): print(f"step {step:3}: cost {cost(Y):.2f}")
    t, Q = similar(Y)
    pull = (P - Q) * t
    grad = 4 * (pull.sum(axis=1, keepdims=True) * Y - pull @ Y)
    speed = 0.8 * speed - 10 * grad               # momentum: keep part of the last step
    Y = Y + speed

model = TSNE(perplexity=goal, method="exact", random_state=0).fit(X)
print(f"scikit-learn's own cost:    {model.kl_divergence_:.2f}")
print(f"its map in our cost formula: {cost(model.embedding_.astype(float)):.2f}")
```

Our formula gives scikit-learn's map the same cost that scikit-learn reports, so we calculate the same thing. Our own map ends a little higher, at 0.15 against 0.12: it stopped in another place, and the next topic explains why this happens.

?check | What does the cost of t-SNE punish most? | Neighbours in the data that are far apart on the map | Groups that have different sizes on the map | Large distances in the data that are too short on the map | Points that are not in the centre | 0 | There P is large and Q is small, so P × ln(P / Q) is large. Wrong large distances have a tiny P and cost little.

!key The idea of t-SNE | Turn distances into neighbour similarities, with one width per row. Then move points until the map has similar neighbours. Near neighbours count, large distances hardly do.

---
drill | tsne

=== tune | Settings that change the picture
The most important setting is the **perplexity**. Values from 5 to 50 are usual, 30 is the default in scikit-learn, and it must be smaller than the number of rows.

- **Low**: the map looks only at the closest rows. Groups can break into pieces.
- **High**: the map looks at wide surroundings. Small details can disappear.

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import TSNE
rng = np.random.default_rng(0)
centre = rng.normal(0, 1.6, (6, 20))
X = centre[rng.integers(0, 6, 160)] + rng.normal(size=(160, 20))
def nearest(A, k):
    d = squareform(pdist(A)); np.fill_diagonal(d, np.inf)
    return d.argsort(axis=1)[:, :k]
def kept(A, B, k):
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(nearest(A, k), nearest(B, k))])
print("perplexity   cost   5 nearest kept   30 nearest kept")
for p in [2, 10, 30, 100]:
    m = TSNE(perplexity=p, random_state=0).fit(X)
    M = m.embedding_
    print(f"{p:10} {m.kl_divergence_:6.2f} {kept(X, M, 5):16.2f} {kept(X, M, 30):17.2f}")
```

No value wins everywhere: choose by the question, small surroundings or wide ones. And look at the cost. At 100 it is lowest, although this map keeps the fewest of the 5 nearest neighbours. **Never compare the cost of maps with different perplexities.** The list P itself has changed.

Make several maps, for example with 5, 30 and 50, and believe only what appears in all of them.

```figure One data set, three perplexities
from sklearn.manifold import TSNE
rng = np.random.default_rng(0); c = rng.normal(0, 1.6, (6, 20)); s = rng.integers(0, 6, 160); X = c[s] + rng.normal(size=(160, 20)); C = ["#16171B", "#2F5BD3", "#8A92A6", "#1F8A4F", "#B42318", "#B9BDC7"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
for a, p, t in zip(ax, [2, 30, 100], ["2: broken pieces", "30: six groups", "100: looser groups"]):
    M = TSNE(perplexity=p, random_state=0).fit_transform(X); a.scatter(M[:, 0], M[:, 1], s=9, c=[C[i] for i in s]); a.set_title(t, fontsize=10.5); a.set_xticks([]); a.set_yticks([])
fig.tight_layout()
```

?check | Map A has perplexity 10 and cost 0.61. Map B has perplexity 50 and cost 0.35. Which is better? | B, because its cost is lower | The costs cannot be compared, so measure the neighbours kept | A, because a small perplexity is more exact | Both are equally good, since each one was finished by the program | 1 | Another perplexity means another target list P. Costs are comparable only for the same data and the same perplexity.

---
The cost of t-SNE has many valleys. Gradient descent ends in one of them, a **local minimum**: no small move improves the map, but a very different map may be better. The start decides which valley it is. A shop chain has five price levels, from cheap to expensive, with 40 shops each. In the data, level 1 is near level 2 and far from level 5.

```python
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import TSNE
rng = np.random.default_rng(1)
centre = np.zeros((5, 20))
centre[:, 0] = [0, 8, 16, 24, 32]                 # five price levels in a row
centre[:, 1] = [0, 4, 6, 4, 0]
X = np.repeat(centre, 40, axis=0) + rng.normal(size=(200, 20))
for start, seed in [("random", 0), ("random", 1), ("pca", 0)]:
    m = TSNE(init=start, random_state=seed).fit(X)
    far = spearmanr(pdist(X), pdist(m.embedding_))[0]
    print(f"start {start:6} seed {seed}: cost {m.kl_divergence_:.2f}"
          f"   order of distances kept {far:.2f}")
```

All three costs are 0.18, so by its own measure t-SNE sees no real difference. But the order of the distances is kept with 0.60 to 0.78 from a random start, and with 0.94 from a PCA start. A random start throws the groups to random places, and they stay there. A **PCA start** begins with the large structure and mostly keeps it.

Different seeds are also a **stability test**. A group that appears with every seed deserves a closer look.

!warn The prettiest map | If you try 20 settings and show the map that fits your story, you have chosen the result. Decide on the settings first, and say how many maps you made.

?check | Two seeds give maps with the same cost, but group A is next to B in one and next to F in the other. What do you conclude? | One of the two maps contains an error | A, B and F are one group | The perplexity must be larger than the number of rows | The position of A among the groups is not reliable | 3 | Both maps are equally good by the cost. What changes from seed to seed is not a finding.

---
t-SNE runs in rounds. In the first 250 rounds, scikit-learn multiplies all P by 12. This is **early exaggeration**: neighbours gather quickly. Then the normal phase begins, and the groups spread out. If you stop too early, you see an unfinished map.

```python
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.manifold import TSNE
rng = np.random.default_rng(0)
centre = rng.normal(0, 1.6, (6, 20))
state = rng.integers(0, 6, 200)
X = centre[state] + rng.normal(size=(200, 20))
print("rounds   cost   mean gap between two groups on the map")
for rounds in [260, 300, 500, 1000]:
    m = TSNE(max_iter=rounds, random_state=0).fit(X)
    M = m.embedding_
    middle = np.array([M[state == s].mean(axis=0) for s in range(6)])
    print(f"{rounds:6} {m.kl_divergence_:6.2f} {pdist(middle).mean():14.1f}")
```

With more rounds the gaps become about three times wider, although the data is the same. So the **gaps on the map also depend on the running time**. An unfinished map can also look like a thin, pinched strip.

| Setting | Default in scikit-learn 1.6 | Advice |
|---|---|---|
| `perplexity` | 30 | try 5, 30, 50; must be below the number of rows |
| `max_iter` | 1,000 rounds | do not lower it; compare with 2,000 if in doubt |
| `init`, `learning_rate` | "pca", "auto" | keep them |

!def Early exaggeration | The first phase of t-SNE, in which all similarities P are multiplied by a factor, 12 in scikit-learn, so that neighbours gather quickly before the map takes its final form.

?check | A map made with 260 rounds shows one thin, pinched strip. What should you do first? | Run 1,000 rounds or more and look again | Give names to the two halves of the strip | Remove the rows at the narrow place | Report that the rows change step by step from one end to the other | 0 | The map was stopped just after the first phase. Run it longer, until the picture no longer changes.

---
**What does it cost?** The exact method looks at all pairs: double the rows, four times the time. The default, Barnes-Hut, treats far groups of points as one point. Its time grows with n × log(n), and it works for at most three map dimensions.

For large tables, scale first, then use PCA to go down to about 30 to 50 columns. This removes some noise and makes the distances cheaper. With very many rows, draw a random sample. But a rare group of 0.1% has only 10 rows in a sample of 10,000.

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(0)
sales = rng.normal(0, 1, (150, 5)) @ rng.normal(0, 1, (5, 300)) + rng.normal(0, 1, (150, 300))
sales = 500 + 40 * sales                          # 150 products, sales on 300 days
first = make_pipeline(StandardScaler(), PCA(30))
short = first.fit_transform(sales)
M = TSNE(random_state=0).fit_transform(short)
print("table:", sales.shape, "-> after PCA:", short.shape, "-> map:", M.shape)
print("share of variance after PCA:", first[-1].explained_variance_ratio_.sum().round(2))
```

!key Settings are part of the result | Try several perplexities and seeds, start from PCA, and run long enough. Believe only what stays. Compare costs only for the same data and perplexity.

---
drill | tune

=== read | What a map does not tell you
People read a t-SNE map like a city map: a large area means much variety, a wide gap a large difference. Both are wrong.

```python
import numpy as np
from sklearn.manifold import TSNE
rng = np.random.default_rng(0)
place = np.zeros((3, 10))
place[:, 0] = [0, 15, 90]                         # B is near A, C is far away
spread = np.array([1, 1, 5])                      # C is five times as wide
group = np.repeat([0, 1, 2], 60)
X = place[group] + spread[group][:, None] * rng.normal(size=(180, 10))
M = TSNE(random_state=0).fit_transform(X)

def middle(A, g): return A[group == g].mean(axis=0)
def width(A, g): return np.linalg.norm(A[group == g] - middle(A, g), axis=1).mean()
def gap(A, g, h): return np.linalg.norm(middle(A, g) - middle(A, h))
for name, A in [("data", X), ("map", M)]:
    print(f"{name:4}  C is {width(A, 2) / width(A, 0):.1f} times as wide as A,"
          f"  gap B-C is {gap(A, 1, 2) / gap(A, 0, 1):.1f} times gap A-B")
```

In the data, group C is about five times as wide as A, and the gap from B to C is five times the gap from A to B. On the map, both widths and both gaps are nearly equal.

```figure Sizes and gaps on the map are not those of the data
from sklearn.manifold import TSNE
rng = np.random.default_rng(0); pl = np.zeros((3, 10)); pl[:, 0] = [0, 15, 90]; g = np.repeat([0, 1, 2], 60); X = pl[g] + np.array([1, 1, 5])[g][:, None] * rng.normal(size=(180, 10)); M = TSNE(random_state=0).fit_transform(X); C = ["#16171B", "#2F5BD3", "#B42318"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.1))
for a, Z, t in [(ax[0], X[:, :2], "Data: columns 1 and 2"), (ax[1], M, "t-SNE map")]:
    a.scatter(Z[:, 0], Z[:, 1], s=11, c=[C[i] for i in g]); a.set_title(t, fontsize=10.5); a.set_aspect("equal", "datalim"); a.set_xticks([]); a.set_yticks([]); r = np.ptp(Z[:, 1])
    for i, n in enumerate("ABC"): q = Z[g == i]; a.text(q[:, 0].mean(), q[:, 1].max() + (5 if a is ax[0] else 1.2), n, ha="center", fontsize=11, color=C[i], weight="bold")
fig.tight_layout(); [a.margins(.15) for a in ax]
```

Why? Each row gets its own width, so dense and thin groups look alike. And the cost hardly cares about large distances.

| On the map you see | It may mean | It does not prove |
|---|---|---|
| two points very close | they are probably similar rows | that they are the nearest rows |
| a wide group | many rows | much variety |
| a wide gap | few neighbours in common | a large difference |

The axes have no meaning either: you can turn or flip the map without changing its cost.

!warn No statistics on map coordinates | Do not calculate averages, gaps or tests from the map's coordinates. Find a question on the map, and answer it with the original columns.

?check | On a t-SNE map of patients, group A covers twice the area of group B. What can you say? | Patients in A vary more | A has more serious cases | A and B have the same average age | Nothing yet; measure the spread in the columns | 3 | t-SNE makes dense and thin groups look alike. The area depends mostly on the number of rows and the settings.

---
Before you believe a clump, ask: **what would the map look like if the columns had no relation at all?** You can make such data from your own table: **shuffle each column on its own.** Each column keeps its exact values, but the relations between columns are gone.

```anim Shuffling away the relations
a = np.array([20, 25, 60, 65]); b = np.array([1, 2, 8, 9]); n = ["Ann", "Bo", "Cy", "Di"]; f = lambda x, y: pd.DataFrame({"age": x, "visits": y}, index=n)
F("Four patients. Young ones have few visits, old ones have many: two clear groups.", T("the real table"), P("table", f(a, b), hl=[(2, 0), (2, 1), (3, 0), (3, 1)]))
F("Shuffle the column age. The four values are the same, in another order.", T("rng.permutation(age)"), P("age before", a), O("→"), P("age after", np.array([60, 20, 65, 25]), hl=np.ones(4, bool)))
F("Shuffle the column visits on its own, in a different order.", T("rng.permutation(visits)"), P("visits before", b), O("→"), P("visits after", np.array([2, 9, 8, 1]), hl=np.ones(4, bool)))
F("Each column has the same mean and spread as before. The groups are gone.", T("the shuffled table"), P("table", f(np.array([60, 20, 65, 25]), np.array([2, 9, 8, 1]))))
F("Draw both maps with the same settings. What appears in both is not a finding.", T("compare"), P("real table", "map 1"), P("shuffled table", "map 2", ghost=True))
```

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import TSNE
rng = np.random.default_rng(0)
centre = rng.normal(0, 1.6, (6, 20))
pumps = centre[rng.integers(0, 6, 150)] + rng.normal(size=(150, 20))   # six real states
shops = rng.normal(size=(150, 20))                                     # no groups
def nearest(A, k):
    d = squareform(pdist(A)); np.fill_diagonal(d, np.inf)
    return d.argsort(axis=1)[:, :k]
def kept(X, k=10):
    M = TSNE(random_state=0).fit_transform(X)
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(nearest(X, k), nearest(M, k))])
for name, X in [("pumps", pumps), ("shops", shops)]:
    mixed = np.column_stack([rng.permutation(column) for column in X.T])
    print(f"{name}: neighbours kept {kept(X):.2f}, after shuffling {kept(mixed):.2f}")
```

For the pumps (150 this time), the real map keeps 70% of the neighbours, and the map of the shuffled table 38%. For the shops both maps keep 36%: the map shows no more than unrelated columns do. Note that this is far above the chance level of 7%. So the shuffled map is the fairer comparison.

For a report, repeat the shuffle perhaps 20 times and show the range. And note the limit of this test: it shows that the columns are related, **not** that there are groups. Two columns that rise together smoothly pass it as well.

!def Shuffled reference | A copy of the table in which every column is put in random order on its own. It keeps the values of each column and removes the relations between columns.

?check | A map keeps 34% of the neighbours. After shuffling the columns, maps keep 32% to 35%. What do you report? | A clear structure, because 34% is far above the chance level | No sign of structure in this map | The columns are strongly related | The shuffled maps are wrong | 1 | The real map is inside the range of the shuffled ones. 34% is only what t-SNE gets from unrelated columns.

---
A clump can be real and still not be what you think. In a study, two devices measured blood samples. One of them reads some values a little higher.

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform
rng = np.random.default_rng(4)
n = 200
ill = rng.integers(0, 2, n)
device = rng.integers(0, 2, n)
X = rng.normal(size=(n, 15))
X[:, :3] += 0.8 * ill[:, None]                    # the illness moves 3 values a little
X[:, 3:11] += 1.5 * device[:, None]               # the device moves 8 values more
d = squareform(pdist(X)); np.fill_diagonal(d, np.inf)
near = d.argsort(axis=1)[:, :10]                  # in the original columns, not on a map
print("neighbours with the same diagnosis:", (ill[near] == ill[:, None]).mean().round(2))
print("neighbours from the same device:   ", (device[near] == device[:, None]).mean().round(2))
```

About half of the neighbours would agree by chance. Of the neighbours, 92% come from the same device, and only 56% have the same diagnosis. A map of this table shows two clumps, and they are the two **devices**. This is a **batch effect**.

So colour the map by everything that should *not* matter: day, device, branch. If those colours form the clumps, correct the data first.

!def Batch effect | A difference between groups of rows that comes from how, when or where they were measured, and not from the thing under study.

!real A bank's customer map | A bank can colour its customer map by the year of the first contract. If the clumps follow the year, a changed form may be the reason.

?check | A map of 500 patients has two clear clumps. Coloured by hospital, each clump is one hospital. What is the best next step? | Report two types of the illness | Remove one of the two hospitals and report the rest | Ask how the hospitals measured, and correct for it | Raise the perplexity until the clumps merge into one | 2 | The clumps may show different devices or rules, not different patients. Changing the picture does not repair the data.

---
Here is a complete check of a clump:

1. **Repeat** the map with other seeds and perplexities. Do the same rows stay together?
2. **Compare** with shuffled columns, and **colour** by device, day and place.
3. **Go back to the columns.** Which ones differ in this clump, and by how much, in real units? What is the silhouette there?
4. **Test on new rows.** The data that gave you the idea cannot prove it.

Point 4 matters most. If groups were cut from some columns, a test of the same columns almost always finds a "difference", even in chance.

?check | You mark a clump on the map and test, with the same rows, whether its mean income differs from the rest. The p-value is tiny: chance alone would rarely give such a difference. What does this show? | The clump is a real customer group | Very little | That income causes the clump | That the sample is too small | 1 | The rows were chosen because they are similar in the columns that are now tested. A fair test needs rows that did not help to find the clump.

!key Read neighbours, doubt the rest | Sizes, gaps and directions on the map mean little. Compare with shuffled columns, colour by device and day, and confirm every clump in the original columns and on new rows.

---
drill | read

=== umap | UMAP, new points, and telling others
**UMAP** (uniform manifold approximation and projection) was published by Leland McInnes, John Healy and James Melville in 2018. A manifold is a curved surface inside a space with more dimensions, like a sheet of paper rolled up in a room. It is common for large data. The procedure has two steps:

1. **Build a graph.** Connect each row with its k nearest rows. Each connection has a weight from 0 to 1.
2. **Draw the graph.** Connected points attract each other, and other points push each other away.

The distance to the **nearest** neighbour is subtracted first. So even a lonely row has a connection with weight 1.

!formula Weight in UMAP | `w(i to j) = exp(−max(0, d(i,j) − r) / s)`. Here d(i,j) is the distance between the rows i and j, r is the distance from i to its nearest neighbour, and s is a width that is chosen for each row so that its weights add up to log₂(k).

```anim The weights of one connection
d = np.array([2.0, 3.0, 5.0]); r = 2.0; lo, hi = .01, 50.
for _ in range(80):
    s = (lo + hi) / 2; w = np.exp(-(d - r) / s); lo, hi = (lo, s) if w.sum() > np.log2(3) else (s, hi)
n = ["B", "C", "D"]; f = lambda v: pd.DataFrame([np.round(v, 2)], columns=n, index=["A"]); a = round(w[1], 2); b = .8; u = a + b - a * b
F("Row A and its three nearest rows. So k is 3.", T("distances"), P("d", f(d)))
F("Subtract the distance to the nearest one, 2.", T("d - 2"), P("extra distance", f(d - r), hl=[(0, 0)]))
F(f"The weights must add up to log₂(3) = 1.58. The program finds the width {s:.2f}.", T(f"exp(-extra / {s:.2f})"), P("weight", f(w), hl=[(0, 0)]))
F(f"C has its own view. From A to C the weight is {a}, and from C to A it is, say, {b}.", T("two directions"), P("A to C", a), P("C to A", b))
F("Join them: the chance that at least one of the two connections exists.", T("a + b - a * b"), P("weight of the pair", round(u, 2), mark=True))
```

In t-SNE, all pairs share one total of 1. UMAP treats each connection on its own, and it pushes only a few random pairs apart. This is why it is fast on large tables.

!def UMAP | A method that connects every row with its nearest rows in a weighted graph, and then places points on a map so that connected rows are close and other rows are pushed apart.

?check | From A to C the weight is 0.5, and from C to A it is 0.4. What is the joined weight in UMAP? | 0.45 | 0.20 | 0.70 | 0.90 | 2 | 0.5 + 0.4 − 0.5 × 0.4 = 0.70: the chance that at least one of the two connections exists.

---
UMAP is not part of scikit-learn and does not run in this browser. On your own computer, install `umap-learn`:

```python norun
import umap                                       # pip install umap-learn
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_old)
mapper = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0)
M_old = mapper.fit_transform(scaler.transform(X_old))
M_new = mapper.transform(scaler.transform(X_new))   # places new rows on the same map
```

- `n_neighbors` (default 15) plays the role of the perplexity: small for detail, large for the wide view.
- `min_dist` (default 0.1) says how close points may lie on the map. It changes only the **look**.

| | PCA | t-SNE | UMAP |
|---|---|---|---|
| keeps best | variance, large distances | near neighbours | near neighbours |
| axes have a meaning | yes | no | no |
| repeatable | yes | with a fixed seed | with a fixed seed |
| places new rows | yes | not in scikit-learn; openTSNE can | yes, if they resemble the old rows |
| more than 3 dimensions | yes | not with the fast method | yes |
| large tables | very fast | slow in scikit-learn; openTSNE is fast | fast |

You may hear that UMAP keeps the large structure and t-SNE does not. Be careful: UMAP starts from a layout of the graph, and as you saw, the start matters much. Kobak and Linderman (2021) showed that with a random start UMAP keeps the large structure as badly as t-SNE, and that with a good start both do equally well. Its authors say that it favours local distances, that its axes have no meaning, and that it can find structure in noise. **All warnings of the last topic hold for UMAP too.**

?check | You change `min_dist` from 0.5 to 0, and the clumps become much tighter. What have you learned about the data? | Nothing | The groups are more similar than you thought | There are now more groups | The first map was wrong | 0 | min_dist is a drawing setting. The graph of neighbours, which comes from the data, is the same.

---
**New rows.** Where does tomorrow's pump belong? PCA can place new rows, because it is a formula. t-SNE in scikit-learn has no `transform`, and if you run it again, every old point can move.

A simple way is to keep the old map and put a new row at the **median place of its 10 nearest old rows**, searched in the original columns.

```python
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
rng = np.random.default_rng(0)
centre = rng.normal(0, 1.6, (6, 20))
def pumps(n):
    s = rng.integers(0, 6, n)
    return centre[s] + rng.normal(size=(n, 20)), s
old, state = pumps(240)
new, new_state = pumps(60)
M = TSNE(random_state=0).fit_transform(old)

d = cdist(new, old)                               # new rows against old rows
near = d.argsort(axis=1)[:, :10]
place = np.median(M[near], axis=1)                # the median of the 10 places
beside = cdist(place, M).argmin(axis=1)           # the closest old point on the map
print("new pumps placed beside a pump of the same state:",
      (state[beside] == new_state).mean().round(2))

odd = np.full((1, 20), 6.0)                       # a broken sensor box: every value is 6
d_odd = np.sort(cdist(odd, old))[0, :10].mean()
print("mean distance to 10 nearest, normal new pumps, largest:",
      np.sort(d, axis=1)[:, :10].mean(axis=1).max().round(1))
print("mean distance to 10 nearest, the odd one:              ", d_odd.round(1))
```

The normal pumps land beside pumps of their own state. But the odd one would also get a place among them, as if it were normal. Its nearest old pumps are at 25.0, while no normal new pump is above 6.6. So measure the distance to the nearest old rows **before** you place a new row. Lesson 19 builds on this idea.

UMAP's `transform` has the same condition: the new rows must come from about the same distribution as the old ones.

?check | A new customer lies far from all old customers in the original columns. Where should your tool put the point on the old map? | Beside its nearest old customer | In the centre of the map | Nowhere; report it as unlike the old ones | At the edge | 2 | Every place on the map would suggest a similarity that does not exist.

---
**Maps before clustering.** Some teams cluster (lessons 16 and 17) on the map. It can work, but a map can also **cut** something continuous into pieces. Here are 240 plants, measured at all ages from the first leaf to the harvest. There are no groups.

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import TSNE
rng = np.random.default_rng(0)
day = np.sort(rng.uniform(0, 10, 240))            # growth in steps of about 0.04
way = rng.normal(size=(2, 15))
X = np.outer(day, way[0]) + np.outer(3 * np.sin(day / 2), way[1]) + rng.normal(size=(240, 15))

def pieces(A):                                    # connect every row with its 3 nearest rows
    d = squareform(pdist(A)); np.fill_diagonal(d, np.inf)
    label = np.arange(len(A))
    for i, near in enumerate(d.argsort(axis=1)[:, :3]):
        for j in near: label[label == label[j]] = label[i]
    return len(set(label.tolist()))
print("pieces in the 15 measurements:", pieces(X))
for p in [5, 30]:
    print(f"pieces on the map, perplexity {p}:",
          pieces(TSNE(perplexity=p, random_state=0).fit_transform(X)))
```

The code connects each plant with its 3 nearest plants and counts the connected pieces. In the measurements all 240 plants form one piece. The map with perplexity 5 breaks them into 12, and the map with perplexity 30 into 3. Clusters on this map would be plant "types" that are only stages of growth.

- Better: cluster the scaled columns or their PCA components, and use the map only to show the result.
- On UMAP, the documentation suggests a larger `n_neighbors`, `min_dist=0` and, if useful, more than two dimensions.
- Check the groups in the original columns, with other seeds and with a shuffled reference.

!warn Circular proof | "The clusters are real, because they are clearly separated on the map" proves nothing if they were made on the map. Judge them in the original columns.

---
**When to use which?**

| Your goal | First choice |
|---|---|
| a first look, outliers, axes with a meaning | PCA |
| a picture of near neighbours, up to some thousands of rows | t-SNE and PCA side by side |
| the same with very many rows, or new rows each week | UMAP (or openTSNE) and PCA side by side |
| proof that groups exist | none of them; use the original columns and new data |

**Telling others.** Most readers will see distances, sizes and groups. So write the limits under the map:

> Each dot is one of 240 pumps, placed by 20 scaled sensor values (t-SNE, perplexity 30, start from PCA, seed 0). Close dots have similar values: 56% of the 10 nearest pumps are kept (PCA map 29%). Sizes, gaps and axes have no meaning. The groups were checked in the original sensor values.

Say what a dot is, which columns and settings you used, what may and may not be read, and what was checked elsewhere. Do not show names: a lonely dot can identify a person.

!real A map in a meeting | A city can show a map of its schools to discuss which ones could learn from each other. It should not use it to give money, because a place on the map is not a measure of need.

?check | Which sentence belongs under a t-SNE map? | Close dots have similar values; gaps have no meaning | The left side shows weak shops, the right side strong ones | The larger the area of a group, the greater its variety | Groups far apart have nothing in common, so they need separate plans | 0 | The other three read meaning into the direction, the area and the gaps.

!key A map opens the discussion | UMAP and t-SNE both show near neighbours. Use them to find questions. Cluster and test in the original columns, and write the limits under the picture.

---
drill | umap

=== mistakes | Mistakes to watch for
- **Counting the clumps and calling them groups.** Pure chance also gives clumps. Compare with shuffled columns.
- **Reading sizes and gaps.** Both depend on the method and its settings.
- **Showing one map.** Use several seeds and perplexities, and a PCA map next to them.
- **Comparing costs across perplexities.** Compare the share of neighbours kept.
- **Forgetting to scale.** The column with the largest numbers draws the map alone.
- **Stopping early.** The map may be unfinished.
- **Forcing a strange new row onto the map.** Check its distance first.

=== summary | Summary
| Idea | Remember |
|---|---|
| PCA map | fast, repeatable, axes with a meaning; near points may be far in reality |
| neighbours kept | average overlap of the k nearest; chance is k / (n − 1) |
| perplexity | effective number of neighbours, usually 5 to 50 |
| long tail | makes room on the map, and widens gaps |
| cost | KL divergence; compare only with equal perplexity |
| PCA start | keeps more of the large structure |
| shuffled reference | what the map shows without relations |
| UMAP | weighted graph of neighbours, then drawing; `n_neighbors`, `min_dist` |
| new rows | check the distance first, then place |

**Interview questions.** *What does t-SNE optimise?* It makes neighbour similarities on the map agree with those in the data, by lowering the KL divergence. *What is perplexity?* The effective number of neighbours of a row. *Can you compare gaps between groups?* No. The cost hardly depends on large distances, and the start changes them. *Why can a map show groups in random data?* It pulls accidental neighbours together, and the long tail opens gaps between them. *How do you check a map?* I measure the neighbours kept, compare with PCA and shuffled columns, repeat with other seeds, and confirm in the original columns. *How does UMAP differ from t-SNE?* It draws a weighted graph of the nearest rows and pushes only random pairs apart, so it is faster than the t-SNE of scikit-learn, and it can place new rows. Newer t-SNE programs such as openTSNE are fast too, and they can also place new rows. The reading rules are the same.

---
**Exam practice.** Write your answer first, then open the model answer. Questions 1 to 4 are short, 5 and 6 long.

?write | 1. Define neighbour preservation, and give its chance level for k = 5 and 51 rows. | It is the average share of a row's k nearest rows in the data that are also among its k nearest points on the map. A random map keeps k / (n − 1) on average: 5 / 50 = 10%.

?write | 2. One row has the similarities 0.5, 0.25 and 0.25 to three others. Calculate its perplexity. | The entropy is 0.5 × 1 + 0.25 × 2 + 0.25 × 2 = 1.5 bits. The perplexity is 2 to the power 1.5 = 2.83: a little fewer than three effective neighbours.

?write | 3. What is the crowding problem, and how does t-SNE reduce it? | In many dimensions, a row can have very many rows at a middle distance. A flat map has too little area there, so the points are pressed together. t-SNE uses a curve with a long tail on the map, 1 / (1 + d²). The same similarity then belongs to a larger distance, so unlike rows can move farther apart.

?write | 4. Two t-SNE maps of the same data have the costs 0.9 (perplexity 5) and 0.4 (perplexity 50). Why does this not show that the second is better? | The perplexity decides the target similarities P, so the two costs measure the fit to different targets. To compare the maps, measure for example the share of the 10 nearest neighbours kept.

?write | 5. Explain how t-SNE makes a map, from the table to the final picture. Include the role of perplexity, the long tail, the cost and the start. | The columns are scaled, and often shortened with PCA. For each row, a bell curve turns the distances to all other rows into similarities that add up to 1. Its width is searched so that the perplexity, the effective number of neighbours, has the chosen value. The two directions of each pair are averaged, which gives P. The points start at small PCA places. On the map, similarities Q come from the curve 1 / (1 + d²). Its long tail lets moderately different rows lie far apart and so reduces crowding. The cost is the KL divergence, the sum of P × ln(P / Q). Gradient descent moves the points: pairs with P above Q attract, pairs with P below Q repel. In the first rounds P is multiplied by a factor, so that neighbours gather quickly. The cost has several local minima, so the start changes the result, and a PCA start keeps more of the large structure.

?write | 6. A marketing team shows a t-SNE map of 3,000 customers with seven clumps and wants seven campaigns. Describe how you would check this, and what you would say. | I ask for the scaling, perplexity, start and rounds, and how many maps were tried. I repeat the map with other seeds and perplexities. I shuffle each column on its own and map the result, to see what appears without relations. I colour the map by branch, date and data source, to find batch effects. Then I leave the map: I cluster the scaled columns, measure the silhouette there, and describe each group in real units. I check the groups on new customers. I would say: the map shows which customers are similar, not that there are seven types. If some groups are stable, test one campaign against a control group before paying for seven.

---
**Sources and further reading.** These pages were opened for this lesson. All data in it is invented.

- Laurens van der Maaten and Geoffrey Hinton, *Visualizing Data using t-SNE*, Journal of Machine Learning Research 9, 2008: the method, step by step, and its weaknesses. Free to read. [Open the paper](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf)
- scikit-learn user guide, section 2.2, *Manifold learning*: settings, running time and limits of t-SNE. [Open the guide](https://scikit-learn.org/1.6/modules/manifold.html)
- scikit-learn reference, *TSNE* and *trustworthiness*: settings, defaults and the formula of the measure. [Open TSNE](https://scikit-learn.org/1.6/modules/generated/sklearn.manifold.TSNE.html), [open trustworthiness](https://scikit-learn.org/1.6/modules/generated/sklearn.manifold.trustworthiness.html)
- Martin Wattenberg, Fernanda Viégas and Ian Johnson, *How to Use t-SNE Effectively*, Distill, 2016: maps that you can change yourself. [Open the article](https://distill.pub/2016/misread-tsne/)
- Leland McInnes, John Healy and James Melville, *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, arXiv, version 3, 2020: the method, its settings and weaknesses. A preprint, free to read. [Open the paper](https://arxiv.org/pdf/1802.03426)
- Dmitry Kobak and George Linderman, *Initialization is critical for preserving global data structure in both t-SNE and UMAP*, Nature Biotechnology, 2021, pages 156 to 157: two pages on why the start matters. [Open the paper](https://dkobak.github.io/pdfs/kobak2021initialization.pdf)
- Pavlin Poličar, Martin Stražar and Blaž Zupan, *openTSNE*, Journal of Statistical Software, volume 109, issue 3, 2024: a fast t-SNE that can place new rows. [Open the project](https://github.com/pavlin-policar/openTSNE)
- UMAP documentation on clustering and new rows. [Open clustering](https://umap-learn.readthedocs.io/en/latest/clustering.html), [open new data](https://umap-learn.readthedocs.io/en/latest/transform.html)
- Dmitry Kobak and Philipp Berens, *The art of using t-SNE for single-cell transcriptomics*, Nature Communications, 2019: PCA start, large tables, neighbours kept, placing new rows. [Open the paper](https://www.nature.com/articles/s41467-019-13056-x)

**A paper to read next:** Tara Chari and Lior Pachter, *The specious art of single-cell genomics*, PLOS Computational Biology, 2023: a published perspective article, free to read, with a correction from 2025. [Open the paper](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011288)

- **Why it matters:** the authors measure how much flat maps distort real biological data, and argue against using them to explore it. Kobak and Berens, above, are more positive about careful maps.
- **Three words first:** *specious* (looks right but is not), *single-cell data* (one row per cell, one column per gene), *Jaccard distance* (1 minus the shared part of two lists: 0 means the same neighbours, 1 means none in common).
- **How to read it:** start with the part about local and global structure, and compare its measure with yours. Then look at the map in the shape of an elephant, and ask what it proves.

=== exam | Maps of high-dimensional data exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a map checker
A colleague sends you a map of a table and wants to act on it. Build a checker that says what the map keeps and what it does not. Use numpy and pandas, without scikit-learn. The data is invented.

`table` is a DataFrame with numeric columns in their real units. `xy` holds one place on the map for each row, in the same order: an array, a list of pairs or a DataFrame with two columns. Match rows by position, not by index label, and do not change the inputs. The table has at least 3 rows.

1. `scaled(table)`: a NumPy array of z-scores: each column minus its mean, divided by its standard deviation (with n, not n − 1). Leave out constant columns, because they say nothing about distances. If a value is missing, raise a `ValueError` whose message contains the name of the first column with a gap. If all columns are constant, raise a `ValueError` that contains the word `constant`.
2. `nearest(points, k)`: an array of whole numbers with one row per point and k columns: the positions of its k nearest other points, nearest first. Use straight-line distances, rounded to 9 decimals before you compare. For ties, the smaller position comes first. A point is never its own neighbour, even if another point has the same place. If k is below 1 or not smaller than the number of points, raise a `ValueError`.
3. `kept(table, xy, k=10)`: an array with one number per row: the share of its k nearest rows in `scaled(table)` that are also among its k nearest points on the map. Do not scale the map. If the numbers of rows differ, or if a place on the map has a missing value, raise a `ValueError`.
4. `far(table, xy)`: the Spearman correlation between the distances of all pairs of rows in `scaled(table)` and on the map, rounded to 3. Count each pair once. Round the distances to 9 decimals, give them ranks (ties get their average rank), and take the ordinary correlation of the ranks. If all distances on one side are equal, return `None`.
5. `pca_map(table)`: the baseline: an array with the first two principal components of `scaled(table)`. Turn each component so that its weight with the largest absolute value is positive. Round the absolute weights to 9 decimals before you compare them; for equal ones, the first column counts. If only one column is left after scaling, the second column of the map is 0.
6. `report(table, xy, k=10)`: one sentence. `near` is the mean of `kept` for the map, `base` is the same for `pca_map(table)`, and `chance` is k ÷ (n − 1). For example: `"Of the 10 nearest rows the map keeps 56%, PCA 29%, chance 4%: use it for near neighbours only"`. Show percentages without decimals. After the colon, use the first line that fits, with unrounded shares:
   - `near` is below 2 × `chance`: `"do not use this map"`
   - `near` is not above `base`: `"use the PCA map"`
   - `far` of the map is not `None` and is at least `far` of the PCA map: `"use it for near neighbours and for the order of distances"`
   - otherwise: `"use it for near neighbours only"`

If `far` of the PCA map is `None`, use the last line. The sentence never says that groups are real, because the checker cannot know this. It also does not say that the map shows a structure. In our test, t-SNE maps of pure chance kept 41% to 44% of the 10 nearest rows, and PCA about 20%, so the checker recommended them. Make a second map from the same table with every column shuffled, with the same settings, and compare the two shares before you show the first one.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | mapchecker
