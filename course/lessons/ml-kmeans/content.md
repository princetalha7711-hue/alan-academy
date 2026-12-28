=== why | Five neat groups in random numbers
An energy company wants to send advice letters to its customers. It has the evening, night and weekend use of 500 homes, and it wants five kinds of home, with one letter for each. An analyst runs k-means (Data Science lesson 15). A colleague repeats the work with another random start. As a test, she then gives the program 500 rows of random numbers.

```python
import numpy as np
from sklearn.cluster import KMeans
rng = np.random.default_rng(3)
def table(kinds):                                  # evening use, night use, weekend use (scaled)
    return np.vstack([rng.normal(c, 0.55, (100, 3)) for c in kinds])
homes = table([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 1], [1.5, 1.5, 4]])
noise = rng.normal(size=(500, 3))                  # one cloud of random numbers, no groups
for name, X in [("homes", homes), ("random numbers", noise)]:
    print(name)
    for seed in [1, 5]:
        m = KMeans(5, init="random", n_init=1, random_state=seed).fit(X)
        print(f"  start {seed}: group sizes {sorted(np.bincount(m.labels_).tolist())},"
              f" total squared distance {m.inertia_:.0f}")
```

Two things should worry you. The same data gave **different groups** when only the random start changed. In the first run, one "kind of home" has 45 homes and another has 187, although the data was made with 100 homes of each kind. And the random numbers were divided into five tidy groups **without any warning**, although there is nothing to find.

There is no label column here, so nobody can calculate an accuracy. This lesson shows how the method works inside, how to start it well, how to choose the number of groups, and how to test whether the groups deserve your trust.

All data in this lesson is invented and made by the code.

!def Unsupervised learning | Learning from data without a target column. The method looks for structure in the features, so there is no known right answer to compare the result with.

?check | What did the run on the random numbers show? | Random numbers contain five hidden kinds of home | The program made an error | k-means returns k groups, also when none exist | Three columns are too few for five groups | 2 | k-means divides any table into k parts. Whether the parts mean something is a separate question.

=== steps | The goal behind the two steps
A courier firm wants to open two small depots. Each address should be close to its depot. Here a "row" is an address, its two features are its position on the map in kilometres, and a **centre** is a depot.

k-means wants the depots with the smallest total of squared distances. This total is its only goal.

!formula Within-cluster sum of squares (WCSS) | WCSS = Σ ‖xᵢ − c(i)‖². Here xᵢ is row i, c(i) is the centre of the group of row i, ‖ ‖² is the squared straight-line distance (square the difference in every column and add them up), and Σ adds over all rows. scikit-learn calls it `inertia_`.

```anim Two depots for six addresses
P0 = np.array([[1, 2], [2, 1], [3, 3], [7, 7], [8, 9], [9, 8]])
def d(C): return ((P0[:, None] - np.array(C)[None]) ** 2).sum(2).round(1)
F("Six addresses, in km. Start with depots at the first and the third address.", T("C = P[[0, 2]]"), P("addresses", P0, hl=[(0, 0), (0, 1), (2, 0), (2, 1)]), P("depots", np.array([[1, 2], [3, 3]])))
F("Assign: squared distance to each depot. The smaller one wins (green).", T("nearest depot"), P("addresses", P0), P("to depot 0, 1", d([[1., 2], [3, 3]]).astype(int), mark=[(0, 0), (1, 0), (2, 1), (3, 1), (4, 1), (5, 1)]))
F("Update: each depot moves to the mean of its addresses.", T("mean of each group"), P("group 0", P0[:2]), O("→"), P("depot 0", np.array([1.5, 1.5]), mark=np.ones(2, bool)), P("group 1", P0[2:]), O("→"), P("depot 1", np.array([6.75, 6.75]), mark=np.ones(2, bool)))
F("Assign again. The third address is now nearer to depot 0: 4.5 against 28.1. It changes group.", T("nearest depot"), P("addresses", P0, hl=[(2, 0), (2, 1)]), P("to depot 0, 1", d([[1.5, 1.5], [6.75, 6.75]]), mark=[(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 1)]))
F("Update: the depots move to (2, 2) and (8, 8). After this, no address changes group. Stop.", T("done"), P("depots", np.array([[2, 2], [8, 8]]), mark=np.ones((2, 2), bool)))
```

!def k-means | A clustering method that divides the rows into k groups. It repeats two steps, assigning each row to the nearest centre and moving each centre to the mean of its rows, and so lowers the within-cluster sum of squares until nothing changes.

?check | One group holds the values 2, 4 and 9 of a single feature. What does it add to the WCSS? | 15 | 26 | 5 | 38, because each pair of values is compared once | 1 | The centre is the mean, 5. The squared distances are 9, 1 and 16, together 26.

---
The program prints the WCSS twice in each round: after the assign step and after the update step.

```python
import numpy as np
P = np.array([[1, 2], [2, 1], [3, 3], [7, 7], [8, 9], [9, 8]])      # addresses, in km
C = P[[0, 2]].astype(float)                        # start: the first and the third address
for step in range(1, 9):
    d2 = ((P[:, None] - C[None]) ** 2).sum(axis=2)          # 6 addresses x 2 depots
    group = d2.argmin(axis=1)
    after_assign = d2.min(axis=1).sum()
    new = np.array([P[group == g].mean(axis=0) for g in range(len(C))])
    after_update = ((P - new[group]) ** 2).sum()
    print(f"step {step}: groups {group}, WCSS {after_assign:6.2f} -> {after_update:6.2f},"
          f" depots {new.round(2).tolist()}")
    if np.allclose(new, C): break
    C = new
```

Read the WCSS from left to right: 156, 42.5, 18.88, 8, 8, 8. It **never rises**. There is a reason for each step:

- **Assign** gives each row its nearest centre. A row changes group only if that makes its own distance smaller.
- **Update** moves the centre to the mean, and the mean is the best place for squared distances.

!formula Why the mean | Σ(xᵢ − c)² = Σ(xᵢ − m)² + n × (m − c)². Here m is the mean of the n values in a group and c is any other place for the centre. The last part is never negative, and it is 0 only for c = m.

This also explains why the method **always stops**. There are only finitely many ways to divide the rows into k groups, and the WCSS never rises, so no worse grouping can come back. Ties need one fixed rule, for example "the lower centre number wins". Otherwise a row could jump back and forth for ever.

But it stops at a grouping that these two steps cannot improve. That is not always the best one, as the next topic shows.

!def Local minimum | A solution that no single step of the method can improve, although a better solution may exist elsewhere.

?check | A group holds 4 rows with mean 10. You put its centre at 13 instead. By how much does the WCSS of this group rise? | 3 | 9 | 12 | 36 | 3 | n × (m − c)² = 4 × (10 − 13)² = 36.

---
Now 600 addresses in four parts of a town. The same start goes to our own function and to `KMeans` from scikit-learn. With `tol=0`, scikit-learn also goes on until the centres stand still.

```python
import numpy as np
from sklearn.cluster import KMeans
def kmeans(X, C, rounds=300):
    for r in range(1, rounds + 1):
        d2 = ((X[:, None] - C[None]) ** 2).sum(axis=2)
        group = d2.argmin(axis=1)
        new = np.array([X[group == g].mean(axis=0) if (group == g).any() else C[g]
                        for g in range(len(C))])
        if np.allclose(new, C): break
        C = new
    return group, C, d2.min(axis=1).sum(), r

rng = np.random.default_rng(1)
town = [[2, 2], [8, 3], [5, 8], [10, 9]]                     # four parts of a town, in km
X = np.vstack([rng.normal(c, 1.2, (150, 2)) for c in town])
start = X[[0, 200, 350, 500]]
group, C, wcss, rounds = kmeans(X, start)
m = KMeans(4, init=start, n_init=1, tol=0).fit(X)
print("by hand:     ", round(wcss, 3), "after", rounds, "rounds")
print("scikit-learn:", round(m.inertia_, 3))
print("same groups:", (group == m.labels_).all(),
      "  same centres:", np.allclose(C, m.cluster_centers_))
one = ((X - X.mean(axis=0)) ** 2).sum()
print(f"one depot for all: {one:.0f}, so four depots remove {1 - wcss / one:.0%}")
print("typical distance to the depot:", np.sqrt(wcss / len(X)).round(2), "km")
```

The two agree. Compare the WCSS with a simple baseline: **one group for all**. Four depots remove 87% of the squared distances. The square root of WCSS / n is easier to explain: a typical address is about 1.7 km from its depot.

Three details of the code matter at work:

- **An empty group.** A centre can lose all its rows. Our code leaves it where it is. scikit-learn moves it to a row that is far from its centre.
- **The cost.** One round needs about n × k × d calculations, for n rows, k centres and d columns. Twice as many rows cost twice as much.
- **The stop.** scikit-learn normally stops when the centres move very little (`tol`), or after 300 rounds (`max_iter`).

?check | You double the number of rows and also double k. How does the time for one round of k-means change? | About four times as long | About twice as long | It stays the same | Sixteen times as long | 0 | The cost is about n × k × d. Two factors double: 2 × 2 = 4.

---
```figure Each centre owns the area that is nearest to it, so the borders are straight
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
rng = np.random.default_rng(1); X = np.vstack([rng.normal(c, 1.2, (150, 2)) for c in [[2, 2], [8, 3], [5, 8], [10, 9]]]); m = KMeans(4, init=X[[0, 200, 350, 500]], n_init=1).fit(X); g = np.linspace(-2, 14, 300); G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2); A = m.predict(G).reshape(300, 300)
fig, ax = plt.subplots(figsize=(5.6, 4.2)); ax.contourf(g, g, A, levels=[-.5, .5, 1.5, 2.5, 3.5], colors=["#EAF0FF", "#F4F5F7", "#F4F5F7", "#EAF0FF"])
for k in range(4): ax.contour(g, g, (A == k).astype(float), levels=[.5], colors="#8A92A6", linewidths=1)
ax.scatter(*X.T, s=8, color="#8A92A6"); ax.scatter(*m.cluster_centers_.T, s=110, marker="X", color="#2F5BD3", edgecolor="white", zorder=4); ax.set_xlim(-2, 14); ax.set_ylim(-2, 13); ax.set_xlabel("km to the east", fontsize=11); ax.set_ylabel("km to the north", fontsize=11); ax.text(-1.6, 12, "crosses: the four depots", fontsize=10.5, color="#2F5BD3")
```

Between two centres, the border is a straight line exactly halfway. Every place on the map belongs to one centre, also places without any address. So k-means gives compact areas, not free shapes, and it never says "this row belongs nowhere".

!real Emergency services | An ambulance service can use k-means on the places of past calls to suggest waiting points. Roads and rivers are not in the straight-line distance, so planners must check travel times.

?check | Two centres are at 4 and 10 on one feature. Where is the border between their groups? | At the mean of all rows | At 7 | Where the fewest rows lie | At 10 | 1 | A row goes to the nearest centre. Halfway between 4 and 10, at 7, both are equally near. The rows play no part in this step.

!key What k-means wants | k-means looks for the smallest sum of squared distances to k centres. Both steps lower it or leave it equal, so it always stops, but not always at the best grouping.

---
drill | steps

=== start | Where you start decides where you end
Four villages lie at the corners of a rectangle, 6 km wide and 2 km high. Where should two health posts go? One bad start is enough to get stuck.

```anim Stuck: a stable answer that is nine times too expensive
V = np.array([[0, 0], [0, 2], [6, 0], [6, 2]])
F("Four villages. The natural pairs are left and right.", T("V"), P("villages", V))
F("A bad start: both centres on the left, at the first two villages.", T("C = V[[0, 1]]"), P("villages", V, hl=[(0, 0), (0, 1), (1, 0), (1, 1)]))
F("Assign: (6, 0) is nearer to (0, 0), and (6, 2) is nearer to (0, 2). The groups are bottom and top.", T("36 < 40"), P("to (0, 0), (0, 2)", np.array([[0, 4], [4, 0], [36, 40], [40, 36]]), mark=[(0, 0), (1, 1), (2, 0), (3, 1)]))
F("Update: the centres move to the middle, (3, 0) and (3, 2).", T("mean of each group"), P("centres", np.array([[3, 0], [3, 2]])))
F("Assign again: every village stays, because 9 is less than 13. k-means stops here.", T("9 < 13"), P("to (3, 0), (3, 2)", np.array([[9, 13], [13, 9], [9, 13], [13, 9]]), mark=[(0, 0), (1, 1), (2, 0), (3, 1)]), P("WCSS", 36, hl=True))
F("The good answer has centres (0, 1) and (6, 1). Its WCSS is 4.", T("4 * 1"), P("stuck", 36, hl=True), P("best", 4, mark=True))
```

```python
import numpy as np
def kmeans(X, C):
    while True:
        group = ((X[:, None] - C[None]) ** 2).sum(axis=2).argmin(axis=1)
        new = np.array([X[group == g].mean(axis=0) for g in range(len(C))])
        if np.allclose(new, C): return group, ((X - C[group]) ** 2).sum()
        C = new
V = np.array([[0.0, 0], [0, 2], [6, 0], [6, 2]])             # four villages
for start in [[0, 1], [0, 2], [0, 3]]:
    group, wcss = kmeans(V, V[start])
    print("start at villages", start, "-> groups", group, " WCSS", wcss)
```

Nothing in the first answer looks wrong. Every village is with its nearest centre, and each centre is the mean of its group. You see the problem only when you **compare several starts**.

?check | k-means has stopped, and no row changes group any more. What do you know? | The WCSS is the lowest one possible | The groups are real | The two steps cannot improve this grouping | The number of groups is right | 2 | It has reached a local minimum. Another start may end with a lower WCSS.

---
Good starting centres lie far apart, in different groups. But if you always take the farthest row, you will often pick an outlier. **k-means++** finds a middle way: it draws the next centre at random, and far rows get a larger chance.

!formula k-means++ | P(row i) = Dᵢ² / Σ Dⱼ². Here Dᵢ is the distance from row i to the nearest centre chosen so far, and the sum runs over all rows. The first centre is any row, each with the same chance.

```anim Drawing the second centre
x = np.array([1, 2, 3, 9, 11]); d2 = (x - 2) ** 2
F("Five clients and their visits a month. The first centre was drawn at random: 2.", T("first centre = 2"), P("visits", x, hl=x == 2))
F("Distance of each client to the nearest centre.", T("abs(x - 2)"), P("D", abs(x - 2)))
F("Square it. Far clients now count much more.", T("(x - 2) ** 2"), P("D²", d2, hl=d2 > 40))
F("Divide by the sum, 132. The centre itself has chance 0.", T("D² / 132"), P("chance", (d2 / 132).round(3), mark=d2 > 40))
F("The second centre is 9 or 11 with a chance of 98%. Either one is a good start.", T("(49 + 81) / 132"), P("chance", round(130 / 132, 3), mark=True))
F("For a third centre, measure again, now to the nearest of the two centres. With 2 and 11 chosen, only 9 is far from both.", T("nearest of 2 and 11"), P("D²", np.array([1, 0, 1, 4, 0]), hl=[(0, 3)]))
```

!def k-means++ | A way to choose starting centres for k-means. Each new centre is a row drawn at random, with a probability proportional to its squared distance to the nearest centre already chosen.

?check | The rows are 0, 3 and 4, and the first centre is 0. What is the chance that k-means++ draws 4 next? | 4/7, because it uses the plain distances | 1/3 | 1/2 | 16/25 | 3 | The squared distances are 0, 9 and 16. Their sum is 25, so 4 has a chance of 16/25.

---
Does it help? Below are nine true groups. We start 100 times from nine random rows and 100 times with k-means++, and count how often the lowest WCSS is reached.

```python
import numpy as np
x = np.array([1, 2, 3, 9, 11])                               # the numbers of the explainer
d2 = (x - 2) ** 2
print("chance of each row:", (d2 / d2.sum()).round(3))

def spread_start(X, k, rng):
    rows = [rng.integers(len(X))]                            # the first centre: any row
    while len(rows) < k:
        d2 = ((X[:, None] - X[rows][None]) ** 2).sum(axis=2).min(axis=1)
        rows.append(rng.choice(len(X), p=d2 / d2.sum()))     # far rows are more likely
    return X[rows]
def kmeans(X, C):
    for _ in range(100):
        group = ((X[:, None] - C[None]) ** 2).sum(axis=2).argmin(axis=1)
        new = np.array([X[group == g].mean(axis=0) if (group == g).any() else C[g]
                        for g in range(len(C))])
        if np.allclose(new, C): break
        C = new
    return ((X - C[group]) ** 2).sum()

rng = np.random.default_rng(0)
grid = [(a, b) for a in (0, 4, 8) for b in (0, 4, 8)]        # nine true groups
X = np.vstack([rng.normal(c, 0.6, (30, 2)) for c in grid])
plain = [kmeans(X, X[rng.choice(len(X), 9, replace=False)]) for _ in range(100)]
smart = [kmeans(X, spread_start(X, 9, rng)) for _ in range(100)]
best = min(plain + smart)
for name, w in [("random rows", plain), ("k-means++", smart)]:
    print(f"{name:12} best result in {np.mean(np.array(w) < best * 1.01):4.0%} of 100 starts,"
          f" mean WCSS {np.mean(w):.0f}")
print("best WCSS:", round(best))
for s in [1, 5, 10, 20]:
    p, q = [np.mean(np.array(w) < best * 1.01) for w in (plain, smart)]
    print(f"{s:2} starts: chance of the best result {1 - (1 - p) ** s:.0%} random,"
          f" {1 - (1 - q) ** s:.0%} k-means++")
```

With random rows, 25% of the starts reach the best result, and with k-means++ 51%. So one smart start still fails about every second time here. The authors of k-means++ proved a limit: on average, the WCSS right after the drawing is at most 8 × (ln k + 2) times the best possible one. For nine groups that is a factor of 34, so the proof is a safety net, not a promise of the best result.

The real cure is **several starts**. If one start succeeds with chance p, then s starts all fail with chance (1 − p)ˢ.

!def Several starts | Running k-means from s different sets of starting centres and keeping the result with the lowest within-cluster sum of squares.

?check | One start finds the best grouping with a chance of 0.5. What is the chance that at least one of 4 starts finds it? | 0.94 | 0.50 | 1.00 | 0.06, since all four of them have to succeed | 0 | All four fail with chance 0.5⁴ = 0.0625. So the chance of at least one success is 0.9375.

---
In scikit-learn, `n_init` is the number of starts. Its default is `"auto"`, and with k-means++ this means **one** start. scikit-learn makes that start better by trying several candidates for each centre ("greedy k-means++"). Is it enough? Ten groups, some of them close together:

```python
import numpy as np
from sklearn.cluster import KMeans
rng = np.random.default_rng(2)
X = np.vstack([rng.normal(c, 0.8, (30, 2)) for c in rng.uniform(0, 14, (10, 2))])
for n in ["auto", 10]:
    w = np.array([KMeans(10, n_init=n, random_state=s).fit(X).inertia_ for s in range(12)])
    print(f"n_init={n!s:4}: lowest {w.min():.1f}, highest {w.max():.1f},"
          f" within 1% of the best {(w < 1.01 * w.min()).sum()} of 12")
```

With one start, the result depended on the random seed: the WCSS lay between 305 and 384, and only 1 of 12 runs came within 1% of the best. With ten starts, 11 of 12 did.

!warn The default is one start | A single `KMeans(k)` can give you a weak grouping without a message. Set `n_init` to 10 or more, and look at how much the results of the starts differ.

Use the same number of starts for every k that you compare. Otherwise a value of k can look bad only because its starts were unlucky.

`random_state` makes a run repeatable. It does not make it good.

?check | A colleague sets `random_state=42` with one start and gets the same groups every day. What does this prove? | The groups are stable | The best WCSS was found | The program repeats its random choices | The data has clear groups | 2 | A fixed seed repeats the same start. Other seeds or other samples may give other groups.

!key Never trust one start | k-means stops at the first grouping that its two steps cannot improve. Start with k-means++, run at least ten starts, and keep the lowest WCSS.

---
drill | start

=== count | How many groups?
Data Science lesson 15 showed the elbow and the silhouette on clear groups. Now we use them where the answer is not obvious.

The WCSS always falls when k grows, because one more centre can only help. With k = n, each row is its own centre and the WCSS is 0. So look at the **fall in percent** from one k to the next.

```python
import numpy as np
from sklearn.cluster import KMeans
rng = np.random.default_rng(4)
def drops(X):
    w = [KMeans(k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 8)]
    return " ".join(f"{1 - b / a:6.0%}" for a, b in zip(w, w[1:]))
clear = np.vstack([rng.normal(c, 0.6, (80, 2)) for c in [(0, 0), (5, 0), (0, 5), (5, 5)]])
blurred = np.vstack([rng.normal(c, 1.5, (80, 2)) for c in [(0, 0), (4, 0), (0, 4), (4, 4)]])
none = rng.normal(size=(320, 2))
print("fall of WCSS when k goes to  2      3      4      5      6      7")
for name, X in [("clear groups", clear), ("blurred groups", blurred), ("no groups", none)]:
    print(f"{name:27}", drops(X))
```

- **Clear groups:** the step to 4 removes 80%, and later steps only 10%. The elbow is at 4.
- **Blurred groups:** also made with four centres, but the falls are 38, 34, 28, 17%. The bend is weak.
- **No groups:** 35, 31, 26, 17%. This is nearly the same row of numbers.

So a weak elbow tells you very little. It appears in a single cloud of random points as well.

!def Elbow method | Choosing k at the point where the within-cluster sum of squares stops falling quickly as k grows. It needs a judgement by eye and can show a bend in data without groups.

?check | The WCSS for k = 1 to 5 is 1000, 600, 200, 180, 165. Where is the elbow? | At 2 | At 3 | At 5, because the lowest WCSS shows the best number of groups | At 4 | 1 | The step to 3 removes two thirds of what was left. The next steps remove only 10% and 8%.

---
The **silhouette** asks each row: are you closer to your own group than to the next one?

!formula Silhouette of a row | s = (b − a) / max(a, b). Here a is the mean distance from the row to the other rows of its own group, and b is the mean distance to the rows of the nearest other group. A row that is alone in its group gets 0. The silhouette of a grouping is the mean over all rows.

```anim The silhouette of one shop
x = np.array([1, 2, 3, 8, 10])
F("Five shops and their staff numbers. Two groups: 1, 2, 3 and 8, 10.", T("x"), P("staff", x, hl=x < 5, mark=x > 5))
F("Take the shop with 3. Its distances to the others in its group are 2 and 1.", T("a = (2 + 1) / 2"), P("own group", np.array([2, 1])), O("→"), P("a", 1.5, hl=True))
F("Its distances to the other group are 5 and 7.", T("b = (5 + 7) / 2"), P("other group", np.array([5, 7])), O("→"), P("b", 6.0, hl=True))
F("Compare: the other group is four times as far away.", T("(6 - 1.5) / 6"), P("s", 0.75, mark=True))
F("Now put this shop into the wrong group. a is 6 and b is 1.5: the sign turns.", T("(1.5 - 6) / 6"), P("s", -0.75, hl=True))
```

```python
import numpy as np
from sklearn.metrics import silhouette_samples
def silhouette(X, group):
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))   # all distances
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = group == group[i]
        if own.sum() == 1: continue                          # alone in its group: 0
        a = D[i, own].sum() / (own.sum() - 1)                # without the row itself
        b = min(D[i, group == g].mean() for g in np.unique(group) if g != group[i])
        s[i] = (b - a) / max(a, b)
    return s
X = np.array([[1.0], [2], [3], [8], [10]])
group = np.array([0, 0, 0, 1, 1])
s = silhouette(X, group)
print("by hand:     ", s.round(3), " mean", s.mean().round(3))
print("scikit-learn:", silhouette_samples(X, group).round(3))
print("3 moved to the other group:", silhouette(X, np.array([0, 0, 1, 1, 1])).round(3))
```

- **Near 1:** the row is much closer to its own group.
- **Near 0:** it lies between two groups.
- **Below 0:** another group would fit better.

Look at the values **per group** too, not only at the mean. A mean of 0.5 can hide one group whose rows are all near 0. Two limits: the silhouette prefers compact, round groups, and it needs the distances between all pairs of rows. For large tables use a random sample (`sample_size=` in `silhouette_score`).

?check | A row has mean distance 4 to its own group. The mean distances to two other groups are 5 and 12. What is its silhouette? | 0.67, because the farthest group gives the clearest comparison | 0.53 | −0.20 | 0.20 | 3 | Use the nearest other group: b = 5. Then (5 − 4) / 5 = 0.20.

---
The third tool is **stability**. If groups are real, another sample should lead to nearly the same ones. The recipe:

1. Divide the rows at random into two halves.
2. Fit k-means on each half.
3. Let **both** models group **all** rows.
4. Look at every pair of rows. The models agree on a pair if both put the two rows together, or both keep them apart.
5. Repeat with new halves and take the mean.

The group numbers do not matter, because only pairs are compared. But some agreement comes by luck. So compare with the same labels in shuffled order.

!formula Pair agreement (Rand index) | R = (pairs together in both + pairs apart in both) / all pairs. For n rows there are n × (n − 1) / 2 pairs. R = 1 means the same grouping.

```python
import numpy as np
from sklearn.cluster import KMeans
def agreement(a, b):                                         # share of pairs judged alike
    i, j = np.triu_indices(len(a), 1)
    return ((a[i] == a[j]) == (b[i] == b[j])).mean()
def stability(X, k, times=10):
    rng, real, chance = np.random.default_rng(0), [], []
    for _ in range(times):
        a, b = np.array_split(rng.permutation(len(X)), 2)    # two halves of the rows
        one = KMeans(k, n_init=5, random_state=0).fit(X[a]).predict(X)
        two = KMeans(k, n_init=5, random_state=0).fit(X[b]).predict(X)
        real.append(agreement(one, two))
        chance.append(agreement(one, rng.permutation(two)))
    return np.mean(real), np.mean(chance)
rng = np.random.default_rng(4)
clear = np.vstack([rng.normal(c, 1.0, (75, 2)) for c in [(0, 0), (5, 0), (0, 5), (5, 5)]])
none = rng.normal(size=(300, 2))
print(" k   four groups  by chance   no groups  by chance")
for k in range(2, 8):
    print(f"{k:2} {'':3} %7.2f %11.2f %11.2f %10.2f" % (*stability(clear, k), *stability(none, k)))
```

Four real groups at k = 4: 0.99, where luck gives 0.63. The cloud without groups stays well below that at every k. Two traps are visible:

- **The value by luck rises with k**, because most pairs are apart in any grouping. In the cloud, 0.86 at k = 6 looks good until you see 0.70 beside it. Lesson 17 introduces a version that corrects for luck.
- **k = 2 is just as stable as k = 4.** Dividing four corners into two halves can also be repeated. Stability can show that a grouping is bad. It cannot prove that it is the right one.

!def Stability of a clustering | The degree to which a method gives the same groups when it is applied to other samples from the same source or with other random starts.

?check | For 4 rows, model A gives the groups 0, 0, 1, 1 and model B gives 1, 1, 0, 0. What is their pair agreement? | 1 | 0, because not a single row has the same number in both | 0.5 | 0.33 | 0 | Both models put rows 1 and 2 together, rows 3 and 4 together, and all other pairs apart. The numbers are only names.

---
Finally, **the decision**. The use of the groups often limits k more than any score does. For the courier firm it even gives an exact rule, because each depot and each kilometre cost money.

```figure More depots save driving but cost rent: here three or four are cheapest
from sklearn.cluster import KMeans
rng = np.random.default_rng(1); X = np.vstack([rng.normal(c, 1.2, (150, 2)) for c in [[2, 2], [8, 3], [5, 8], [10, 9]]]); K = np.arange(1, 9); dr = np.array([KMeans(k, n_init=10, random_state=0).fit(X).transform(X).min(1).sum() * 2 * .5 for k in K]); rent = 400 * K; s = dr + rent; b = K[s.argmin()]
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.bar(K, rent, color="#B9BDC7", width=.7); ax.bar(K, dr, bottom=rent, color=["#1F8A4F" if k == b else "#2F5BD3" for k in K], width=.7)
for k, v in zip(K, s): ax.text(k, v + 50, f"{v:,.0f}", ha="center", fontsize=9.5)
ax.set_ylim(0, 4700); ax.set_xticks(K); ax.set_xlabel("number of depots (k)", fontsize=11); ax.set_ylabel("euros a day", fontsize=11); ax.text(.65, 4300, "grey: rent, 400 euros for each depot;  colour: driving", fontsize=9.5)
```

The example counts one trip a day to each address, there and back, at 0.50 euros per kilometre. Four depots are cheapest (green) with 2,484 euros, but three cost only 7 euros more, so choose between them for other reasons. With a rent of 800 euros instead of 400, one depot would be cheapest, with 3,406 euros. (k-means lowers *squared* distances, so its depots are good for driving costs, but not exactly the best.)

For groups of customers, ask similar questions:

- **How many different actions can we run?** Three letters need three groups, not nine.
- **How large must a group be?** A group of 12 homes is not worth its own letter.

So first ask the users which values of k they could work with. Remove the unstable ones and compare the silhouettes. If two are close, take the smaller k.

?check | k = 3 and k = 7 have silhouettes of 0.41 and 0.43, and both are stable. The team can write three different letters. What do you choose? | 7, because its score is higher | 5, the middle | 3 | Neither: both are below 0.5 | 2 | The scores hardly differ, and only three groups can lead to different actions.

!key Four questions for k | Does the WCSS bend clearly? Is the silhouette good in every group? Do two samples give the same groups? Can we act differently for each group? No single number decides.

---
drill | count

=== real | Are the groups real?
A silhouette of 0.38: is that good? You cannot know without a **comparison**. So make data that surely has no groups, and measure it in the same way.

What should this data look like? It should have the same number of rows, the same spread and the same relations between columns, but only **one cloud**. A normal distribution with the same **covariance matrix** does this.

!def Covariance matrix | A square table that describes how columns spread and move together. On its diagonal stands the variance of each column. Every other cell holds a covariance: positive if two columns rise together, negative if one falls while the other rises, near 0 without a straight-line relation. For two columns with variances 4 and 9 and a covariance of 5, the table is [[4, 5], [5, 9]].

 Make 20 such clouds and run the whole method on each, with the same k and the same number of starts.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
def best_sil(X, k): return silhouette_score(X, KMeans(k, n_init=5, random_state=0).fit_predict(X))
def compare(X, k=3, times=20):
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    rng = np.random.default_rng(0)
    cloud = [best_sil(rng.multivariate_normal([0, 0], np.cov(Z.T), len(Z)), k)
             for _ in range(times)]
    return best_sil(Z, k), max(cloud)
rng = np.random.default_rng(5)
n = 240
groups = np.vstack([rng.normal(c, 1, (80, 2)) for c in [(0, 0), (4, 1), (1, 5)]])
speed = rng.normal(size=n)
related = np.column_stack([speed, 0.9 * speed + rng.normal(0, 0.4, n)])
skewed = rng.lognormal(3, 1, (n, 2))
print("data                  silhouette   best of 20 clouds")
for name, X in [("three groups", groups), ("one round cloud", rng.normal(size=(n, 2))),
                ("two related columns", related), ("skewed columns", skewed),
                ("skewed, after log", np.log(skewed))]:
    print(f"{name:20} %10.2f %14.2f" % compare(X))
```

Read it row by row:

- **Three groups:** 0.60, and no cloud passes 0.38. This is evidence for groups.
- **One round cloud** and **two related columns:** not better than the clouds. The 0.47 looks good only because the cloud is long and thin.
- **Skewed columns:** 0.54 against 0.38. The test is **fooled**. The data has no groups, only a long tail, like many amounts of money. After the logarithm, nothing is left.

!def Reference data | Artificial data without groups that copies chosen properties of the real data, such as its size and covariance. The same method is applied to both, and only a clearly better result on the real data counts as evidence for groups.

If the data came from one normal cloud, it would beat all 20 clouds only about 1 time in 21. But beating the clouds means "this is not one normal cloud". It does **not** mean "these are k natural kinds". Look at the histograms before you use the word "group".

```figure Judge a silhouette against clouds without groups, not on its own
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
q = lambda X: silhouette_score(X, KMeans(3, n_init=5, random_state=0).fit_predict(X)); r = np.random.default_rng(5); n = 240
A = np.vstack([r.normal(c, 1, (80, 2)) for c in [(0, 0), (4, 1), (1, 5)]]); v = r.normal(size=n); B = np.column_stack([v, .9 * v + r.normal(0, .4, n)]); S = r.lognormal(3, 1, (n, 2)); O = r.normal(size=(n, 2)); fig, ax = plt.subplots(figsize=(6, 3.4))
for i, X in enumerate([np.log(S), S, B, O, A]):
    Z = (X - X.mean(0)) / X.std(0); c = np.random.default_rng(0); ax.scatter([q(c.multivariate_normal([0, 0], np.cov(Z.T), n)) for _ in range(20)], [i] * 20, s=26, color="#B9BDC7", label="20 clouds without groups" if i == 0 else None); ax.scatter(q(Z), i, s=95, marker="D", color="#2F5BD3", zorder=3, label="the data" if i == 0 else None)
ax.set_yticks(range(5), ["skewed, after log", "skewed", "two related\ncolumns", "one round cloud", "three groups"], fontsize=10.5); ax.set_xlabel("silhouette with k = 3", fontsize=11); ax.set_xlim(.28, .66); ax.set_ylim(-.5, 5.1); ax.legend(fontsize=10, frameon=False, loc="upper center", ncol=2, handletextpad=.2)
```

?check | Your data has a silhouette of 0.45. Twenty clouds without groups give 0.42 to 0.49. What do you report? | Clear groups | No evidence of groups from this test | A mistake in the program | Weak but real groups | 1 | Data without any groups does equally well. The number 0.45 comes from the shape of the cloud and from the method.

---
**You choose the distance, so you choose the groups.** k-means sees only distances. Each choice about columns changes them:

- **Scaling** gives each column the same spread. That is a decision too: all columns are now equally important.
- **Repeated information** counts twice. Three columns about electricity and one about gas give a grouping by electricity. Drop copies or use a few PCA components.
- **Categories** are the hardest. Watch what happens when a column "region" becomes three columns of 0 and 1. The region has nothing to do with the real difference, busy or quiet shops.

```python
import numpy as np
from sklearn.cluster import KMeans
rng = np.random.default_rng(6)
n = 300
busy = rng.random(n) < 0.5                                   # the difference we look for
visits, basket = rng.normal(np.where(busy, 9, 5), 1), rng.normal(np.where(busy, 20, 32), 4)
region = rng.integers(0, 3, n).astype(int)                        # has nothing to do with it
def z(v): return (v - v.mean()) / v.std()
N = np.column_stack([z(visits), z(basket)])
R = (region[:, None] == np.arange(3)).astype(float)          # one-hot columns
def share(X, k, truth):                                      # largest group matched to each kind
    g = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    return sum(np.bincount(truth[g == j]).max() for j in range(k)) / n
for name, X in [("numbers only", N), ("+ region, 0/1", np.hstack([N, R])),
                ("+ region, scaled", np.hstack([N, (R - R.mean(axis=0)) / R.std(axis=0)]))]:
    print(f"{name:18} k=2 follows busy/quiet: {share(X, 2, busy.astype(int)):.0%}"
          f"   k=3 follows region: {share(X, 3, region):.0%}")
```

With the numbers alone, two groups follow the busy and quiet shops (99%). When the three region columns are also scaled, the two groups have nothing to do with it any more (52%, where guessing gives about 50%). And with k = 3 the program just returns the three regions, 100%. It "discovers" a column that you already had.

For mixed data you have better choices:

1. Group by the measured numbers only. Use the categories afterwards to **describe** the groups.
2. Use a distance for mixed columns, such as the Gower distance (lesson 7), with a method that accepts any distance: k-medoids, which uses real rows as centres, or the trees of lesson 17.

!warn One column can decide the groups | If the groups match one yes/no column almost perfectly, you did not find new groups. Make a table of groups against each category before you give them names.

?check | After clustering customers by age, spending and four one-hot columns for the contract type, k = 4 gives exactly the four contract types. What is the best conclusion? | The contract types are the four natural kinds of customer | The number of starts was too small | The one-hot columns decided the distance | Age and spending have been measured badly | 2 | Rows with different contracts are far apart in those columns.

---
**Outliers.** Squared distances give far rows great power. Here are 200 customers, half of them paying about 30 euros and half about 60. Then one customer with 900 euros arrives.

```python
import numpy as np
from sklearn.cluster import KMeans
rng = np.random.default_rng(7)
pay = np.r_[rng.normal(30, 5, 100), rng.normal(60, 5, 100)]
for extra in [[], [900.0]]:
    x = np.r_[pay, extra]
    clipped = np.clip(x, None, np.quantile(x, 0.99))
    for name, v in [("raw", x), ("log", np.log(x)), ("clipped", clipped)]:
        m = KMeans(2, n_init=10, random_state=0).fit(v.reshape(-1, 1))
        print("with 900" if extra else "without ", f"{name:8} sizes",
              sorted(np.bincount(m.labels_).tolist()))
```

In raw units, this one customer gets a whole group and the other 200 are pushed together. The WCSS really is lowest this way. So act before you cluster:

- **Look for tiny groups.** A group of one or two rows is a list of outliers, not a kind of customer.
- **Use the logarithm** for amounts with a long tail.
- **Clip** extreme values, for example at the 99% point, or take these rows out, report them and handle them separately.

!real Factories | A factory that groups its machines by power use can first list machines with impossible values. A broken sensor would otherwise become a "type of machine".

?check | k-means with k = 4 gives groups of 512, 431, 388 and 2 rows. What do you do first? | Choose k = 3 | Give the small group the name "special customers" | Join the two rows to the largest group | Look at the two rows | 3 | They may be errors, or rare and important cases. You must know which before you decide what to do with them.

---
**Shapes.** k-means divides space with straight borders halfway between centres. It works well when groups are round, of similar width, and not too different in size. Below, each picture has two true groups.

```figure Three data sets with real groups that k-means cuts in the wrong place
from sklearn.cluster import KMeans
rng = np.random.default_rng(3); t = rng.uniform(0, 2 * np.pi, 300); r = np.r_[np.full(100, .6), np.full(200, 3)] + rng.normal(0, .18, 300); D = [("Ring", np.column_stack([r * np.cos(t), r * np.sin(t)]), np.arange(300) < 100), ("Long stripes", np.r_[rng.normal([0, 0], [3, .35], (150, 2)), rng.normal([0, 2], [3, .35], (150, 2))], np.arange(300) < 150), ("Wide and narrow", np.r_[rng.normal([0, 0], 1.7, (270, 2)), rng.normal([4.4, 0], .3, (30, 2))], np.arange(300) < 270)]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
for a, (n, X, y) in zip(ax, D):
    g = KMeans(2, n_init=10, random_state=0).fit_predict(X); p = max((g == y).mean(), (g != y).mean()); a.scatter(*X[g == 0].T, s=7, color="#2F5BD3"); a.scatter(*X[g == 1].T, s=7, color="#B42318"); a.set_title(f"{n}: {p:.0%} right", fontsize=9.8); a.set_xticks([]); a.set_yticks([])
fig.tight_layout()
```

The colours are the groups from k-means, and the titles show how many rows are in the right one. For comparison: one single group for all rows would be "right" for 67%, 50% and 90%. The ring and the stripes are cut across the middle. The wide group loses its edge to the narrow one, because the border must lie halfway between the centres.

Scaling cannot repair a ring; lesson 17 has methods for such shapes. With many columns you cannot see the shape. A low silhouette or a bad stability is then a warning.

?check | Which data suits k-means best? | Two groups with the shape of half moons that reach into each other | One dense group inside a ring | Four round groups of similar width | One group of 9,000 wide-spread rows next to one of 40 | 2 | The squared distance to a centre describes round groups. Rings, moons and very unequal groups are cut in the wrong place.

!key Doubt first | k-means always answers. Compare with clouds without groups, check scaling, categories, tails and outliers, and say "a useful division" unless you have evidence for real kinds.

---
drill | real

=== work | From groups to work
Data Science lesson 15 showed how to give a group a profile, a name and an action. This page is about a mistake that often comes next. The analyst tests whether the groups differ in the columns that made them, and proudly reports tiny p-values. A **p-value** says how often chance alone would give a difference at least this large, if the groups did not really differ. A tiny value normally speaks against chance.

```python
import numpy as np
from scipy.stats import ttest_ind
from sklearn.cluster import KMeans
rng = np.random.default_rng(23)
def look(name, X, sick_days):
    g = KMeans(2, n_init=10, random_state=0).fit_predict(X)
    a, b = X[g == 0], X[g == 1]
    print(f"{name}: used columns p = {ttest_ind(a[:, 0], b[:, 0]).pvalue:.0e}"
          f" and {ttest_ind(a[:, 1], b[:, 1]).pvalue:.0e},"
          f"  sick days p = {ttest_ind(sick_days[g == 0], sick_days[g == 1]).pvalue:.2g}")
look("no groups  ", rng.normal(size=(200, 2)), rng.normal(6, 2, 200))
night = np.arange(200) < 100                                 # two real kinds of work
X = rng.normal(size=(200, 2)) + np.where(night, 2, -2)[:, None]
look("real groups", X, rng.normal(np.where(night, 8, 5), 2))
```

The first line is pure noise, and the used columns still "differ" with a p-value far below 0.001. k-means **put** low values in one group and high values in the other.

A fair test uses something that k-means has **not** seen: here, sick days of 200 workers. They differ clearly between the real groups, and not in the noise.

!warn Do not test groups on the columns that made them | Use an outside column, new rows, or a trial with a real action.

What is a useful test for the energy company? Send the advice letter that fits the group to a random half of each group, and one general letter to the other half. If the special letters do not save more energy, the groups are not worth the extra work. Also compare with a **simple rule**, such as "evening use above or below the median".

!real Hospitals | A hospital can group patients by how they use its services, to plan staff. The groups describe use. They are not diagnoses, and nobody should be treated differently only because of a group number.

?check | A report says: "The four segments differ strongly in spending (p < 0.001). Spending was one of the clustering columns." What does the p-value show? | The segments are real | Nothing useful | Spending is the cause of the segments | The segments will react differently to an offer | 1 | k-means makes the used columns differ, also in random data.

---
**New cases and drift.** A new home joins. Do **not** fit again: the numbers of the groups may change their meaning. Keep the fitted scaler and centres, and call `predict`. `transform` gives the distance to every centre. So you can mark rows that are far from **all** centres, and watch the groups over time.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(9)
def month(shares, shift=0.0):                                # evening and night use, kWh a day
    kind = rng.choice(3, 400, p=shares)
    middle = np.array([[4, 2], [10, 2], [5, 9]])[kind] + [shift, 0]
    return middle + rng.normal(0, 1, (400, 2))
model = make_pipeline(StandardScaler(), KMeans(3, n_init=10, random_state=0))
january = month([0.5, 0.3, 0.2])
model.fit(january)
order = np.argsort(-np.bincount(model[-1].labels_))          # biggest group first
limit = np.quantile(model.transform(january).min(axis=1), 0.99)
for name, X in [("January", january), ("May", month([0.5, 0.3, 0.2])),
                ("October", month([0.35, 0.3, 0.35])), ("December", month([0.5, 0.3, 0.2], 2.5))]:
    share = np.bincount(model.predict(X), minlength=3)[order] / len(X)
    far = (model.transform(X).min(axis=1) > limit).mean()
    print(f"{name:9} shares {np.round(share, 2)}  far from every centre {far:.1%}")
```

The limit was set so that 1% of the January homes lie beyond it.

- **May** looks like January.
- **October:** the third group grew from 20% to 35%, but the homes still fit.
- **December:** 28% are far from every centre. All homes use more in the evening, so some have even moved into another group. The groups are out of date.

!def Drift of groups | A change over time in the shares of the groups or in the position of the rows, so that a grouping made on old data no longer describes the new data.

When you fit again, give each new group the name of the nearest old centre, check the names with people, and tell the users the date of the change.

?check | In a new month, shares are as before, but 25% of the rows are farther from their centre than 99% of the training rows were. What does this suggest? | Nothing important | The scaler must be fitted on this month | More starts are needed | The rows have moved, so the grouping no longer fits | 3 | Only about 1% should be beyond that limit. New centres need a new, checked fit, with scaler and centres together.

---
**Large tables.** Each round of k-means reads every row. **Mini-batch k-means** reads a small random part in each step, and moves a centre a little for each row it gets.

!formula Mini-batch update | c ← c + (x − c) / n. Here c is the centre, x is a row that was assigned to it, and n is the number of rows that this centre has received so far, including x. So c is always the running mean of its rows.

```anim One centre learns row by row
F("A centre stands at 10. It has received 4 rows so far.", T("c = 10, n = 4"), P("centre", 10.0), P("rows so far", 4))
F("A row with value 15 arrives. It is the fifth row, so the centre moves a fifth of the way.", T("10 + (15 - 10) / 5"), P("row", 15), O("→"), P("centre", 11.0, mark=True))
F("The next row is 17. Now the centre moves a sixth of the way.", T("11 + (17 - 11) / 6"), P("row", 17), O("→"), P("centre", 12.0, mark=True))
F("The steps become smaller. After 1,000 rows, one row moves the centre by a thousandth of the difference.", T("1 / n"), P("step size", np.array([0.2, 0.167, 0.001])))
```

```python
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
rng = np.random.default_rng(10)
middles = rng.uniform(0, 10, (12, 8))
n = 40_000
X = middles[rng.integers(0, 12, n)] + rng.normal(0, 2.5, (n, 8))
full = KMeans(12, n_init=1, random_state=0).fit(X)
mini = MiniBatchKMeans(12, batch_size=1024, n_init=1, random_state=0).fit(X)
print(f"k-means:    WCSS per row {full.inertia_ / n:.2f}, rows read {full.n_iter_ * n:9,}")
print(f"mini-batch: WCSS per row {mini.inertia_ / n:.2f}, rows read {mini.n_steps_ * 1024:9,}")
```

Mini-batch k-means read about a seventh of the rows here, and its WCSS is 3% higher. Each small step also has a cost of its own, so on a table of this size the normal version can be just as fast. Mini-batches pay off with millions of rows, or when the rows do not fit in memory. Then call `partial_fit` on one part at a time.

?check | A centre at 20 has received 9 rows. The next row has the value 30. Where does the centre move in mini-batch k-means? | 21 | 25 | 30 | 21.1, because the difference of ten is divided by the nine earlier rows | 0 | The new row is number 10, so the centre moves by (30 − 20) / 10 = 1.

---
**Centres instead of rows.** You can also use k-means to make data smaller. In a picture, each pixel is a row with three numbers: red, green and blue. Cluster the pixels, and store for each pixel only the number of its centre.

```figure Four colours lose the sun, sixteen keep the picture in a sixth of the space
from sklearn.cluster import KMeans
h, w = 60, 80; yy, xx = np.mgrid[0:h, 0:w]; t = yy / h; I = np.stack([.25 + .75 * t, .35 + .35 * t, .75 - .45 * t], -1); s = np.exp(-((yy - 34) ** 2 + (xx - 55) ** 2) / 60); I = I + s[..., None] * np.array([.5, .4, .1]); hill = yy > 44 + 6 * np.sin(xx / 11); I[hill] = np.stack([.08 + .2 * t, .3 + .25 * t, .2 + .05 * t], -1)[hill]; I = np.clip(I, 0, 1); X = I.reshape(-1, 3); fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4)); ax[0].imshow(I)
for a, k in [(ax[1], 4), (ax[2], 16)]:
    m = KMeans(k, n_init=5, random_state=0).fit(X); a.imshow(m.cluster_centers_[m.labels_].clip(0, 1).reshape(I.shape))
for a, n in zip(ax, ["original", "4 colours", "16 colours"]): a.set_title(n, fontsize=12); a.axis("off")
fig.tight_layout()
```

This picture has 60 × 80 = 4,800 pixels with 3 bytes each: 14,400 bytes. A number from 0 to 15 needs only 4 bits, half a byte. So 16 colours need 2,400 bytes, plus 48 for the list of colours: about a sixth. The WCSS is the error that you accept.

!def Vector quantisation | Replacing each row by the nearest of k typical rows, such as the centres of k-means. Only the number of the centre is stored for each row.

The distances to the centres can also be **new features** for a simple model. Taxi trips that start near one of three places often bring a tip. A straight border cannot describe "near". `make_union` puts the outputs of two steps side by side; an empty `FunctionTransformer()` passes the columns on unchanged.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler
rng = np.random.default_rng(11)
def trips(n):                                                # where a taxi trip starts, in km
    X = rng.uniform(0, 10, (n, 2))
    near = np.min([np.hypot(*(X - c).T) for c in [(2, 2), (8, 3), (5, 8)]], axis=0)
    return X, (rng.random(n) < np.where(near < 1.5, 0.8, 0.15)).astype(int)     # tip or not
X, tip = trips(1500)
X_new, tip_new = trips(3000)
print("baseline, always 'no tip':", round(1 - tip_new.mean(), 3))
line = make_pipeline(StandardScaler(), LogisticRegression())
print("place only:               ", round(line.fit(X, tip).score(X_new, tip_new), 3))
for k in [5, 20, 60]:
    both = make_union(FunctionTransformer(), KMeans(k, n_init=3, random_state=0))
    m = make_pipeline(both, StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, tip)
    print(f"place + {k:2} distances:     ", round(m.score(X_new, tip_new), 3))
```

The place alone is no better than the baseline. With 20 distances the model reaches 79%, and with 60 it reaches 82%. Here nobody asks whether the groups are real: the score on new trips judges them. Choose k by cross-validation, like any other setting, and keep k-means inside the pipeline.

?check | You use distances to 50 centres as features for a classifier. How do you choose the number of centres? | By the elbow | By the silhouette | By cross-validating the classifier | Always 50 | 2 | Now there is a target, so the score of the whole pipeline on unseen rows decides.

!key Groups must earn their place | Test them on something that they have not seen. Keep the scaler and the centres for new rows, watch the shares and the distances, and compare with a simple rule.

---
drill | work

=== mistakes | Mistakes to watch for
- **Calling a grouping "the" customer types.** Show the comparison with data without groups.
- **Reading a silhouette without a comparison.** 0.4 can come from a single cloud.
- **Clustering raw amounts with a long tail.** Take the logarithm or handle outliers first.
- **Mixing yes/no columns into the distance without thinking.** They can decide everything.
- **Testing groups on the columns that made them.** The p-value is always tiny.
- **Fitting again each month.** Group 2 may then be another group. Use `predict`.

=== summary | Summary
| Idea | Remember |
|---|---|
| goal | smallest WCSS: squared distances to the nearest centre |
| assign, update | each step lowers the WCSS or leaves it equal |
| local minimum | the end depends on the start |
| k-means++ | next centre with a chance proportional to D² |
| several starts | `n_init=10` or more; the default is 1 with k-means++ |
| elbow | the WCSS always falls; look for a clear bend |
| silhouette | (b − a) / max(a, b); compare it with clouds without groups |
| stability | fit on two halves, compare pairs, and compare with luck |
| shapes | straight borders; good for round groups of similar width |
| new rows | keep scaler and centres; mark rows far from all centres |
| mini-batch | running means on small parts, for very large tables |

**Interview questions.** *What does k-means minimise?* The sum of squared distances from each row to the centre of its group. *Does it always find the best grouping?* No. It always stops, but at a local minimum, so I use k-means++ and several starts. *How do you choose k?* I look at the elbow, the silhouette for each group and the stability, and at how many groups the users can act on. *How do you know that the groups are real?* I run the same method on data without groups and with the same spread, repeat it on new samples, and test the groups on a column that they have not seen. *Why scale the columns?* The distance adds up all columns, so a large unit would decide alone. *When does k-means fail?* With rings, long or very unequal groups, strong outliers and many yes/no columns.

---
**Exam practice.** Write first, then open the model answer.

?write | Define the within-cluster sum of squares and calculate it for the groups {2, 4, 9} and {12, 14}. (short) | It is the sum over all rows of the squared distance to the centre of their group, where the centre is the mean. The first centre is 5: 9 + 1 + 16 = 26. The second centre is 13: 1 + 1 = 2. The WCSS is 28.

?write | Why does k-means always stop, and why may the result still be poor? (short) | The assign step and the update step never raise the WCSS, and there are finitely many ways to divide the rows into k groups. With a fixed rule for ties, no grouping comes back after a change, so the method must stop. It stops at a local minimum: the two steps cannot improve it, but another start could lead to a lower WCSS.

?write | The rows are 0, 3, 4 and 10, and k-means++ has chosen 0 as the first centre. Give the chance of each row to be the second centre. (short) | The squared distances to 0 are 0, 9, 16 and 100, with the sum 125. The chances are 0, 0.072, 0.128 and 0.80.

?write | A row has a mean distance of 2 to its own group and of 5 and 8 to two other groups. Calculate its silhouette and explain it. (short) | a = 2, and b = 5, the nearest other group. s = (5 − 2) / 5 = 0.6. The row is clearly closer to its own group than to the next one.

?write | A report says: "We found five customer types with k-means. The silhouette is 0.31, and the types differ in all four columns with p < 0.001." The columns were raw amounts in euros. Criticise the report and say what you would ask for. (long) | 1. k-means returns five groups for any data, so "found" is not shown. 2. A silhouette of 0.31 means nothing alone. I ask for the same method on data without groups, with the same size and covariance. 3. The p-values are worthless, because the groups were made from these four columns. I ask for a test on another column. 4. Raw amounts often have long tails, and the column with the largest spread decides the distance. I ask for logarithms, scaling and the group sizes. 5. The number of starts and the reason for k = 5 are missing. I ask for ten or more starts, and for the stability on two halves of the data. 6. The use is missing: which five actions follow, and do they beat a simple rule in a random trial? Until then I would say "a division into five parts", not "types".

?write | An energy company wants groups of 5,000 homes for advice letters. Describe the whole study, from the columns to the use after one year. (long) | Purpose: ask how many letters can be written, for example three to five. Columns: choose a few that describe use, such as evening, night and weekend use, without copies. Keep yes/no columns to describe the groups. Prepare: check missing values and outliers, take logarithms of skewed columns, and scale. Fit: k-means++ with at least ten starts for each k. Judge: silhouette for each group, comparison with clouds without groups, and stability on random halves. Choose the smallest k that is stable and useful. Describe: typical values in the original units, sizes and neutral names. Test: in each group, send the special letter to a random half and a general letter to the rest, and compare the energy saved. Use: save the scaler and the centres, assign new homes with them, and mark homes far from all centres. Each month, watch the shares and the distances. If many homes no longer fit, fit again, match the new groups to the old names and tell the users. If the evidence for real kinds is weak, say so: the groups can still be a practical division.

---
**Sources and further reading.** The data and examples are our own.

- David Arthur and Sergei Vassilvitskii, *k-means++: The Advantages of Careful Seeding*, 2007: [cs.columbia.edu](https://www.cs.columbia.edu/~verma/classes/uml/ref/clustering_kmean_plusplus_arthur_vassilvitskii.pdf), a free copy on a course page. The drawing by squared distance, the limit 8 × (ln k + 2), and why k-means stops.
- Christopher D. Manning, Prabhakar Raghavan and Hinrich Schütze, *Introduction to Information Retrieval*, Cambridge University Press, 2008, section on k-means: [nlp.stanford.edu](https://nlp.stanford.edu/IR-book/html/htmledition/k-means-1.html), free to read. Why both steps lower the sum of squares, ties, outliers as starts, cost, and the bend in the curve.
- scikit-learn developers, *Clustering*, user guide: [scikit-learn.org](https://scikit-learn.org/1.6/modules/clustering.html). The assumption of round groups, mini-batches, and the silhouette with its limits.
- scikit-learn developers, *KMeans*, reference: [scikit-learn.org](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.KMeans.html). What `n_init="auto"` does, the greedy version of k-means++, `tol` and `max_iter`.

**A paper to read now.** Edwin S. Dalmaijer, Camilla L. Nord and Duncan E. Astle, *Statistical power for cluster analysis*, BMC Bioinformatics, 2022: [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC9158113). This is the published article, free to read.

- **Why it matters:** medical researchers often look for subgroups of patients. The authors made data with known groups and counted how often common methods found them. The distance between the groups mattered most. Once groups were far enough apart, about 20 to 30 people in each expected group were enough; more people did not rescue groups that overlap strongly.
- **Three words to know first:** *power* is the chance to find something that is really there (Data Science lesson 7). *Separation*, written Δ, is the distance between two group centres, measured in standard deviations. *Fuzzy clustering* gives each row a share in every group instead of one label.
- **How to read it:** start with the figure of the example data sets, and guess where k-means will fail. Then find the separation at which k-means starts to work, in the figure on its power. The paper takes a silhouette of 0.5 as its limit for evidence. Our skewed columns reached 0.54 without any groups.

=== exam | k-means clustering exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: an honest grouping of shops
A chain wants to divide its shops into a few groups for planning. The manager will believe any groups that you show, so your program must also say when there is no evidence for them. Use NumPy only.

`X` is a 2-D array of measured numbers in their raw units, such as visitors a day, rent and floor area, one row for each shop. It may have missing values (`np.nan`), long tails and columns that never change. No column is missing completely.

1. `prepare(X, X_new)`: `X_new` as a scaled array. Learn everything from `X` and do not change the inputs. For each column, in this order: the median of the known values fills the gaps; if no value is below 0 and the skewness is above 1, use `np.log1p`; then subtract the mean and divide by the standard deviation (`ddof=0`). The skewness is the mean of ((x − mean) / sd)³ after filling. If the standard deviation is 0, use 1 instead, and the skewness is 0. For a log column, set values of `X_new` below 0 to 0 first. If a filled column of `X` has exactly two different values, raise a `ValueError`: a yes/no column would decide the groups, so use it later to describe them.
2. `seeds(Z, k, rng)`: k row numbers from k-means++ as a list, in the order drawn. The first is `rng.integers(n)`, for n rows. Each further one is `rng.choice(n, p=D2 / D2.sum())`, where `D2` holds the squared distances to the nearest chosen row. If `D2.sum()` is 0, there are not enough different rows: raise a `ValueError`.
3. `group(Z, k, seed, starts)`: a tuple `(labels, centres, wcss)`. Make one `rng = np.random.default_rng(seed)` and use it for all starts. For each start, call `seeds`, then repeat assign and update until no centre moves (`np.allclose`), for at most 300 rounds. For equal distances the lower centre number wins. An empty group keeps its old centre. Keep the start with the lowest WCSS; a later start must be lower by more than 1e-9 to replace it. Then number the groups by size, largest first; for equal sizes, the group that holds the smallest row number comes first. `centres` follows this order, and `wcss` is not rounded.
4. `silhouette(Z, labels)`: the mean silhouette, rounded to 4. A row alone in its group counts 0. If a and b are both 0, the row counts 0. If there is only one group, return 0.0.
5. `compare(Z, k, seed, times)`: a dictionary. `"silhouette"` is the value for `group(Z, k, seed, 5)`. `"smallest"` is the share of rows in its smallest group, rounded to 3. `"cloud"` is the **largest** silhouette from `times` clouds without groups, each grouped with `group(cloud, k, seed, 5)`. Make the clouds one after another with a single `rng = np.random.default_rng([seed, 1])`: `cloud = rng.normal(size=(n, n)) @ Z / n ** 0.5`. Each cloud row is a random mix of all rows of `Z`. So a cloud has one centre and about the same covariance as `Z`, whose columns must have mean 0. The `[seed, 1]` gives other random numbers than `seed` alone, which you may have used to make your data.
6. `verdict(result)`: one sentence from such a dictionary. Use the first rule that is true, and write silhouettes with 2 decimals:
   `"No evidence of groups: 0.34, and data without groups reaches 0.38."` if the silhouette is not above `cloud`;
   `"Look at the smallest group first: it holds only 0.8% of the shops."` if `smallest` is below 0.05 (one decimal);
   otherwise `"Worth testing in practice: 0.60, and data without groups reaches 0.38."`

Even the last sentence is not a proof. The clouds are bell-shaped, so other shapes beat them too. In our test, columns that are spread evenly, and columns with only a few different whole numbers, got "Worth testing" in most tables without any groups. The same happened in about a third of tables with skewed columns. Look at a histogram of each column first, take the logarithm of a long tail, and leave out columns with only a few different values. One comparison proves little.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | shopgroups
