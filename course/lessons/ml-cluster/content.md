=== why | Where should the second ambulance wait?
An ambulance service has the positions of 400 emergency calls. It wants to know where calls come together, so that a second vehicle can wait in a good place. There is a town, a bent road around it with many calls, and scattered farms.

Lesson 16 taught k-means. It gives each point to the nearest centre, so it likes round groups of similar size, and it puts **every** point into a group. What does it do here? We compare it with DBSCAN, a method from this lesson.

```python
import numpy as np, pandas as pd
from sklearn.cluster import DBSCAN, KMeans
rng = np.random.default_rng(1)
angle = rng.uniform(0, np.pi, 220)
road = np.column_stack([6 * np.cos(angle), 6 * np.sin(angle)]) + rng.normal(0, 0.25, (220, 2))
town = rng.normal([0, 1.2], 0.6, (140, 2))
farms = rng.uniform([-8, -2], [8, 8], (40, 2))
X = np.vstack([road, town, farms])                                # kilometres
place = np.repeat(["road", "town", "farms"], [220, 140, 40])

kmeans = KMeans(3, n_init=10, random_state=0).fit_predict(X)
dbscan = DBSCAN(eps=0.8, min_samples=8).fit_predict(X)
print(pd.crosstab(place, kmeans, rownames=["place"], colnames=["k-means"]))
print(pd.crosstab(place, dbscan, rownames=["place"], colnames=["DBSCAN"]))
```

k-means cuts the road into two halves and hides the farms in the groups. DBSCAN keeps the 220 road calls together. It gives 23 of the 40 farm calls the label −1, which means "in no group".

The data is invented, so we know the places. In real work nobody tells you. Then a grouping is a **proposal**, and you must test it.

?check | Why does k-means cut the road into two parts? | It was started from only one starting point | It uses the nearest centre, and a long arc has no useful one | The road has too few calls to be a group | It treats the calls on the road as noise | 1 | A group in k-means is the area around one centre. A long arc is better covered by two centres.

=== tree | Join the closest, step by step
**Agglomerative clustering** starts with every point as its own group. Then it joins the two closest groups, and repeats this until one group is left. You get the whole history of joins.

!def Agglomerative clustering | A method that starts with one group per point and repeatedly joins the two groups with the smallest distance, until all points are in one group.

Five shops lie along a road at kilometre 1, 2, 5, 9 and 10.5. A delivery firm wants to serve neighbouring shops together. How far apart are two *groups*? We take the distance between their **nearest** members.

```anim Joining five shops
F("Every shop is its own group. The closest pair is 1 and 2, with a distance of 1 km.", T("smallest distance: 2 - 1"), P("km", np.array([1, 2, 5, 9, 10.5]), hl=np.array([1, 1, 0, 0, 0], bool)))
F("Join them. Now the closest pair is 9 and 10.5, with a distance of 1.5 km.", T("10.5 - 9"), P("group", np.array([1, 2]), mark=np.ones(2, bool)), P("left", np.array([5, 9, 10.5]), hl=np.array([0, 1, 1], bool)))
F("Shop 5 is 3 km from the first group (from 2) and 4 km from the second (from 9). It joins the first.", T("5 - 2 = 3     9 - 5 = 4"), P("first", np.array([1, 2]), hl=np.array([0, 1], bool)), P("shop", np.array([5]), hl=True), P("second", np.array([9, 10.5])))
F("Two groups are left. Their nearest members are 5 and 9, so they join at 4 km.", T("9 - 5"), P("first", np.array([1, 2, 5]), hl=np.array([0, 0, 1], bool)), P("second", np.array([9, 10.5]), hl=np.array([1, 0], bool)))
F("The history has four joins for five shops. The heights are the distances at which the joins happened.", T("n points give n - 1 joins"), P("heights", np.array([1, 1.5, 3, 4]), mark=np.ones(4, bool)))
```

?check | How many joins does the method make for 40 points until one group is left? | 40 | 20 | 39 | 780 | 2 | Each join lowers the number of groups by one, from 40 to 1.

---
The rule for the distance between two groups is the **linkage**. It changes the result more than anything else.

| Linkage | Distance between groups A and B | Typical behaviour |
|---|---|---|
| single | nearest pair of members | follows long shapes; one bridge of points joins groups |
| complete | farthest pair of members | compact groups |
| average | mean over all pairs | between the two |
| Ward | growth of the within-cluster sum of squares | round groups of similar size, like k-means |

!def Linkage | The rule that defines the distance between two groups of points in agglomerative clustering.

!formula Ward's cost of a join | `growth = (a × b) / (a + b) × d²`. Here a and b are the numbers of points in the two groups, and d is the distance between their two means. SciPy and scikit-learn do not show the growth itself: the height of a Ward join in the picture is √(2 × growth). For two single points this is just their distance.

The method in a few lines, next to SciPy's `linkage`:

```python
import numpy as np
from scipy.cluster.hierarchy import linkage
x = np.array([1, 2, 5, 9, 10.5])
D = np.abs(np.subtract.outer(x, x))                   # all distances

def join_all(D, rule):
    groups, heights = [[i] for i in range(len(D))], []
    while len(groups) > 1:
        h, i, j = min((rule(D[np.ix_(a, b)]), i, j) for i, a in enumerate(groups)
                      for j, b in enumerate(groups) if i < j)
        groups[i] = groups[i] + groups.pop(j)
        heights.append(round(float(h), 2))
    return heights

for name, rule in [("single", np.min), ("complete", np.max), ("average", np.mean)]:
    print(f"{name:9} by hand {join_all(D, rule)}")
    print(f"{'':9} SciPy   {linkage(x.reshape(-1, 1), name)[:, 2].round(2).tolist()}")
```

The heights agree. The last join happens at 4, 9.5 or 7.08 km. With real data the groups differ too.

?check | Group A holds the points 2 and 4. Group B holds 7 and 11. What is their distance with complete linkage? | 3 | 9 | 6 | 7 | 1 | Complete linkage takes the farthest pair: 11 − 2 = 9. Single linkage would take 7 − 4 = 3.

---
When does each linkage work? Two tests: two bent rows of trees that do not touch, and two round groups with some points between them.

```python
import numpy as np
from sklearn.cluster import AgglomerativeClustering
rng = np.random.default_rng(0)
t = rng.uniform(0, np.pi, 150)
rows = np.vstack([np.column_stack([np.cos(t), np.sin(t)]),
                  np.column_stack([1 - np.cos(t), 0.4 - np.sin(t)])]) + rng.normal(0, 0.05, (300, 2))
rng = np.random.default_rng(3)
round_ = np.vstack([rng.normal([0, 0], 1, (150, 2)), rng.normal([5, 0], 1, (150, 2))])
true = np.repeat([0, 1], 150)
for name in ["single", "complete", "average", "ward"]:
    out = []
    for X in (rows, round_):
        same = (AgglomerativeClustering(2, linkage=name).fit_predict(X) == true).mean()
        out.append(max(same, 1 - same))               # the names 0 and 1 may be swapped
    print(f"{name:9} bent rows {out[0]:.2f}   round groups {out[1]:.2f}")
```

```figure Single linkage follows a shape, Ward cuts it, and a few points mislead single linkage
from sklearn.cluster import AgglomerativeClustering
rng = np.random.default_rng(0); t = rng.uniform(0, np.pi, 150); A = np.vstack([np.column_stack([np.cos(t), np.sin(t)]), np.column_stack([1 - np.cos(t), .4 - np.sin(t)])]) + rng.normal(0, .05, (300, 2))
rng = np.random.default_rng(3); B = np.vstack([rng.normal([0, 0], 1, (150, 2)), rng.normal([5, 0], 1, (150, 2))]); fig, ax = plt.subplots(2, 2, figsize=(5.8, 4.4))
for r, l in enumerate(["single", "ward"]):
    for c, X in enumerate([A, B]):
        g = AgglomerativeClustering(2, linkage=l).fit_predict(X); g = (g == np.bincount(g.astype(int)).argmin()) if c else (g == g[0]); a = ax[r, c]; a.scatter(*X[g].T, s=9 if not (c == 1 and r == 0) else 60, color="#2F5BD3"); a.scatter(*X[~g].T, s=9, color="#8A92A6"); a.set_xticks([]); a.set_yticks([])
        a.set_title(["Single: " + ["finds both rows", "one point against 299"][c], "Ward: " + ["cuts both rows", "finds both groups"][c]][r], fontsize=10)
```

No linkage wins both tests. Single linkage gets the rows right, but in the round groups it separates one far point (the large blue dot) from the other 299. This is called **chaining**: points between the groups connect them.

!def Chaining | The effect that single linkage joins two separate groups through a line of points between them, because only the nearest pair counts.

?check | A few customers lie between two round groups. Which linkage is most likely to join the two groups because of them? | Ward | Complete | Average, since it uses the distances of all pairs | Single | 3 | Single linkage looks only at the nearest pair, so a short bridge is enough.

---
The history of joins is drawn as a **dendrogram**. Read it from the bottom to the top.

!def Dendrogram | A tree diagram of a hierarchical clustering. Each leaf is a point, and each horizontal line is a join, drawn at the distance at which the join happened.

```figure Cut the tree where the vertical lines are long
from scipy.cluster.hierarchy import linkage, dendrogram
rng = np.random.default_rng(4); R = np.vstack([rng.normal(m, .9, (6, 2)) for m in [[2, 2], [8, 3], [5, 8]]]); fig, ax = plt.subplots(figsize=(6, 3.4))
dendrogram(linkage(R, "ward"), ax=ax, color_threshold=7.5, above_threshold_color="#16171B", link_color_func=lambda k: "#2F5BD3" if linkage(R, "ward")[k - 18, 2] < 7.5 else "#16171B", labels=list("ABCDEFGHIJKLMNOPQR"), leaf_font_size=9)
ax.axhline(7.5, color="#B42318", ls="--", lw=1.4); ax.text(178, 7.9, "cut: 3 groups", color="#B42318", fontsize=9, ha="right"); ax.set_ylabel("distance of the join"); ax.set_title("The cut at 7.5 crosses three lines: three groups", fontsize=10, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

- The **height** of a join shows how different the two parts are.
- The **left-to-right order** means little. The two sides of a join can change places. Two leaves side by side are not always similar: look at the height where they meet.
- A **cut** at one height gives groups: every vertical line that you cross is one group.

In scikit-learn, `AgglomerativeClustering(n_clusters=3)` cuts by number and `distance_threshold=7.5` with `n_clusters=None` cuts by height. In SciPy, `fcluster(tree, 3, "maxclust")` does the first.

!real Families of bacteria | A hospital laboratory can compare the genes of bacteria from different patients and draw a dendrogram. Samples that join very low may come from the same source. The laboratory then checks this with the dates and the wards.

?check | Two leaves stand next to each other in a dendrogram, but their lines meet only at the top. What does this mean? | They are the two most similar points | They are very different, and their neighbouring places say nothing | They must be the same case, entered twice | One of them is an outlier | 1 | Similarity is read from the height of the join, not from the place at the bottom.

---
Where should you cut? A common rule takes the largest **jump** between two joins. But every tree has a largest jump, also a tree of random points. So compare.

```python
import numpy as np
from scipy.cluster.hierarchy import linkage
rng = np.random.default_rng(4)
centres = [[2, 2], [8, 3], [5, 8]]
farms = np.vstack([rng.normal(c, 0.9, (30, 2)) for c in centres])      # 90 farms, two measures

def largest_jump(X):
    heights = linkage(X, "ward")[-8:, 2]              # the last eight joins
    jumps = np.diff(heights)
    return jumps.max(), 8 - jumps.argmax()            # size, and number of groups below it

size, k = largest_jump(farms)
print(f"farms:  largest jump {size:.1f}, cut into {k} groups")
random = [largest_jump(rng.uniform(farms.min(0), farms.max(0), farms.shape))[0]
          for _ in range(200)]
print(f"random: middle {np.median(random):.1f}, highest of 200 {max(random):.1f}")
```

The jump for the farms is 24.8. In 200 tables of random points in the same area it never passed 16.6. So the three groups are clearer than evenly spread points. This does not prove natural kinds of farms. It says only that the data is not evenly spread. If the columns are strongly related, one single long cloud can also beat such points. Then compare with the clouds of lesson 16, which copy the covariance matrix.

Then ask what the decision needs. With time for only two programmes, cut higher.

?check | The largest jump in your tree is 9. In 200 trees from random points it is usually between 7 and 14. What do you report? | The tree shows no clear groups | The groups are proven | The number of random tables was too small | The groups are real only with Ward linkage | 0 | Random points give jumps of the same size, so this jump is no evidence for groups.

---
Trees have one more strength: they need only a table of **distances**. You decide what "similar" means. Six shops report their use of electricity in six parts of the day:

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering
rng = np.random.default_rng(2)
day_shape = np.array([1, 8, 9, 8, 2, 1])
evening_shape = np.array([6, 3, 2, 3, 9, 7])
use = np.array([day_shape, day_shape * 1.2, day_shape * 10,
                evening_shape, evening_shape * 9, evening_shape * 11])
use = (use + rng.normal(0, 0.3, use.shape)).round(1)                   # kWh
for kind in ["euclidean", "correlation"]:
    D = squareform(pdist(use, kind))                                   # a 6 × 6 table
    m = AgglomerativeClustering(2, metric="precomputed", linkage="average")
    print(f"{kind:12}", m.fit_predict(D))
```

Shops 1 to 3 are open in the day, shops 4 to 6 in the evening. The ordinary (Euclidean) distance puts shop 3 alone and mixes the others, because it sees mostly the size of the numbers. The **correlation distance**, 1 − correlation, compares only the shape of the day. Neither is wrong. For a new cable the size counts, for an evening price the shape.

Ward needs ordinary distances. The other three linkages accept any table of distances.

!key Trees of groups | Join the two closest groups, again and again. The linkage defines "close". Heights in the dendrogram carry the information. Compare the largest jump with random data, and cut where the decision needs it.

---
drill | tree

=== density | Dense places, empty space
A city wants to build racks for shared bikes. Some stand together, others alone. Where are many bikes close together? **DBSCAN** answers this question. It has two settings:

- `eps`: the radius in which we look for neighbours.
- `min_samples`: how many points, the point itself included, make a place dense.

!def Core point | A point with at least min_samples points, itself included, within the distance eps.

!def DBSCAN | A clustering method that joins core points within eps of each other into one group, adds the border points, and calls all other points noise. It needs eps and min_samples, not the number of groups.

!def Border point | A point that is not a core point but lies within eps of a core point. It belongs to that core point's group.

!def Noise point | In DBSCAN, a point that is neither a core point nor within eps of one. It gets the label −1.

"Noise" meant random error in earlier lessons. Here it means only "in no dense place". A noise point can be a correct and important case.

```anim Eight bikes on one street, eps = 50 metres, min_samples = 3
d = pd.DataFrame({"metre": [100, 140, 170, 220, 400, 600, 630, 670], "within 50 m": ["?"] * 8, "type": ["?"] * 8}, index=list("ABCDEFGH"))
F("Eight bikes and their positions along a street.", T("eps = 50, min_samples = 3"), P("bikes", d[["metre"]]))
d["within 50 m"] = [2, 3, 3, 2, 1, 2, 3, 2]
F("Count the bikes within 50 metres of each one. The bike itself counts too.", T("B: 100, 140, 170"), P("bikes", d[["metre", "within 50 m"]], hl=[(i, 1) for i in range(8)]))
d["type"] = ["?", "core", "core", "?", "?", "?", "core", "?"]
F("B, C and G have at least three. They are core points.", T("count >= 3"), P("bikes", d, hl=[(1, 2), (2, 2), (6, 2)]))
F("B and C are 30 metres apart. Core points within eps of each other are in the same group.", T("170 - 140 = 30"), P("group 0", np.array(["B", "C"]), mark=np.ones(2, bool)), P("group 1", np.array(["G"]), mark=np.ones(1, bool)))
d["type"] = ["border", "core", "core", "border", "noise", "border", "core", "border"]
F("A, D, F and H are near a core point: border. E is near nobody: noise.", T("everything else"), P("bikes", d, hl=[(0, 2), (3, 2), (5, 2), (7, 2)], mark=[(4, 2)]))
```

?check | With eps = 50, a point has one neighbour within 50 metres, and this neighbour is a core point. min_samples is 4. What is the point? | A core point | A noise point, because it has fewer than four points near it | A border point | The centre of a new group | 2 | It has only 2 points in its circle, so it is not core. But it lies within eps of a core point.

---
The steps are short. Take a core point without a group and start a new group. Add everything within eps. If a new member is a core point too, add its neighbours as well, and so on. Border points do not spread the group further.

```python
import numpy as np
from sklearn.cluster import DBSCAN

def dbscan(X, eps, min_samples):
    near = np.linalg.norm(X[:, None] - X[None], axis=2) <= eps       # n × n table
    core = near.sum(axis=1) >= min_samples
    label, k = np.full(len(X), -1), 0
    for start in np.flatnonzero(core):
        if label[start] != -1:
            continue                                                  # already in a group
        label[start], todo = k, [start]
        while todo:
            p = todo.pop()
            if core[p]:                                               # only core points spread
                new = np.flatnonzero(near[p] & (label == -1))
                label[new] = k
                todo.extend(new)
        k += 1
    return label

rng = np.random.default_rng(6)
places = [[300, 400], [900, 1100], [1500, 300]]
bikes = np.vstack([rng.normal(p, 60, (60, 2)) for p in places] + [rng.uniform(0, [1800, 1400], (80, 2))])
mine = dbscan(bikes, eps=80, min_samples=8)
theirs = DBSCAN(eps=80, min_samples=8).fit(bikes)
print("same labels as scikit-learn:", (mine == theirs.labels_).all())
print("bikes in each group:", np.bincount(mine[mine >= 0].astype(int)))
print("in no group:", (mine == -1).sum())
```

The number of groups is a **result**, not a setting. Three groups appear, and 76 bikes stay outside.

The core points of each group do not depend on the order of the rows. A border point near two groups goes to the one found first, so its label can change with the order.

?check | Which points can end up in a different group when you change the order of the rows? | Border points that lie near two groups | Core points | Noise points far away from all others | All points, because DBSCAN starts at random | 0 | Core points and noise are fixed by the two settings. Only a border point within reach of two groups depends on the order.

---
How do you choose `eps`? For each bike, measure the distance to its 8th nearest point (itself included, to match `min_samples=8`). Sort these distances. Bikes in dense places have small values. Look for the bend.

```figure The k-distance curve bends where the dense places end
rng = np.random.default_rng(6); X = np.vstack([rng.normal(p, 60, (60, 2)) for p in [[300, 400], [900, 1100], [1500, 300]]] + [rng.uniform(0, [1800, 1400], (80, 2))]); f = lambda X: np.sort(np.sort(np.linalg.norm(X[:, None] - X[None], axis=2), axis=1)[:, 7])
U = rng.uniform(0, [1800, 1400], X.shape); fig, ax = plt.subplots(figsize=(5.8, 3.2)); ax.plot(f(X), color="#2F5BD3", lw=2.4); ax.plot(f(U), color="#8A92A6", lw=2); ax.axhline(80, color="#B42318", ls="--", lw=1.3); ax.text(200, 88, "eps = 80 m", color="#B42318", fontsize=9)
ax.text(110, 24, "bikes", color="#2F5BD3", fontsize=9.5); ax.text(75, 178, "random points", color="#6B7180", fontsize=9.5); ax.set_ylim(0, 420); ax.set_xlabel("points, sorted by distance"); ax.set_ylabel("metres to the 8th point"); ax.set_title("Bikes: flat, then a bend. Random points: no low part", fontsize=10.5, loc="left"); ax.spines[["top", "right"]].set_visible(False)
```

For `min_samples`, 4 is a common start with two columns, and 2 × the number of columns is a rule for more. Use more for large or untidy data. Often the task tells you: "a rack pays for itself from 8 bikes within a short walk."

Then vary `eps`, and run the same settings on random points in the same area:

```python
import numpy as np
from sklearn.cluster import DBSCAN
rng = np.random.default_rng(6)
places = [[300, 400], [900, 1100], [1500, 300]]
bikes = np.vstack([rng.normal(p, 60, (60, 2)) for p in places] + [rng.uniform(0, [1800, 1400], (80, 2))])
random = rng.uniform(0, [1800, 1400], bikes.shape)
print("eps   bikes: groups  outside   random points: groups  outside")
for eps in [40, 60, 80, 100, 120, 200]:
    row = []
    for X in (bikes, random):
        label = DBSCAN(eps=eps, min_samples=8).fit_predict(X)
        row += [label.max() + 1, (label == -1).mean()]
    print(f"{eps:3} {row[0]:11} {row[1]:10.0%} {row[2]:17} {row[3]:10.0%}")
```

From 60 to 200 metres the bikes give three groups. That is a good sign. But look at the right side. At 80 metres, random points give one small group, with 5% of the points. At 120 metres they give seven groups. With such an `eps`, a group is no evidence of a popular place.

!warn Loose settings find groups in chance | With a large eps or a small min_samples, random points form groups. Always run the same settings on random points in the same area, and trust only groups that are clearly larger or denser.

?check | DBSCAN puts 97% of your points into one group. What is the most likely reason? | min_samples is too large | eps is too large | The data has too few rows for this method | The points were not sorted before the method started | 1 | With a wide radius nearly all points are connected. Look at the k-distance curve and try a smaller eps.

---
`eps` is one number for all columns, so **units** decide. Scale columns of different kinds, as in lesson 16. For positions there is a special trap: one degree of longitude is not as long as one degree of latitude, except at the equator.

!formula Degrees to metres | `metres north = degrees × 111,320` and `metres east = degrees × 111,320 × cos(latitude)`. At latitude 60°, cos is 0.5, so a step of 0.01 degrees is 1,113 m to the north but only 557 m to the east.



DBSCAN has no `predict`. A fair rule for a new point is the group of its nearest core point, if that is within `eps`.

```python
import numpy as np
from sklearn.cluster import DBSCAN
rng = np.random.default_rng(0)
one_place = [60.17, 24.94] + rng.normal(0, 1, (40, 2)) * [0.0004, 0.0008]
spread = rng.uniform([60.15, 24.90], [60.19, 24.98], (60, 2))
pos = np.radians(np.vstack([one_place, spread]))               # latitude, longitude
EARTH = 6_371_000                                              # radius in metres

m = DBSCAN(eps=100 / EARTH, min_samples=6, metric="haversine").fit(pos)
print("groups:", m.labels_.max() + 1, "  outside:", (m.labels_ == -1).sum())

def metres(a, b):                                              # distance on a globe
    h = np.sin((a[0] - b[:, 0]) / 2) ** 2 + (np.cos(a[0]) * np.cos(b[:, 0])
                                              * np.sin((a[1] - b[:, 1]) / 2) ** 2)
    return 2 * EARTH * np.arcsin(np.sqrt(h))

here = np.radians([60.17, 24.94])
print("0.01 degrees north:", metres(here, here[None] + [np.radians(0.01), 0])[0].round(), "m")
print("0.01 degrees east: ", metres(here, here[None] + [0, np.radians(0.01)])[0].round(), "m")
core, label = pos[m.core_sample_indices_], m.labels_[m.core_sample_indices_]
for new in [[60.1702, 24.9405], [60.185, 24.905]]:
    d = metres(np.radians(new), core)
    print(new, "-> group", label[d.argmin()] if d.min() <= 100 else -1)
```

The **haversine** distance is measured on the surface of a globe. It needs latitude and longitude in radians, and `eps` as metres divided by the earth's radius. For one town you can also change degrees to metres first, as in the project.

!key DBSCAN | Core points have at least min_samples points within eps. Connected core points form a group, border points join, and the rest is noise. Shapes are free and the number of groups is a result. Choose eps with the k-distance curve and test it on random points.

---
drill | density

=== varied | When one radius is not enough
An energy company collects reports of power cuts. Two city districts lie close together with many reports. A country area has the same number of reports, spread over many kilometres. Which `eps` fits both?

```python
import numpy as np
from sklearn.cluster import DBSCAN
rng = np.random.default_rng(3)
X = np.vstack([rng.normal([0, 0], 0.15, (100, 2)), rng.normal([1, 0], 0.15, (100, 2)),   # city
               rng.normal([6, 1], 1.1, (100, 2)), rng.uniform([-3, -4], [10, 6], (40, 2))])
print("eps   city A and B apart?   country reports in the largest country group")
for eps in [0.2, 0.25, 0.3, 0.5, 0.8]:
    label = DBSCAN(eps=eps, min_samples=8).fit_predict(X)
    a, b = (np.bincount(label[s] + 1).argmax() - 1 for s in (slice(0, 100), slice(100, 200)))
    country = label[200:300]
    size = np.bincount(country[country >= 0].astype(int)).max() if (country >= 0).any() else 0
    print(f"{eps:<5} {'yes' if a != b else 'no':20} {size}")
```

No radius works. Up to 0.25 km the two districts stay apart, but all country reports are noise. At 0.3 km the districts melt into one group, and the country area is still invisible. DBSCAN assumes that all groups have about the **same density**.

?check | Two groups are close together and dense. A third is wide and thin. What happens if you raise eps until DBSCAN finds the third? | The two dense groups merge | The two dense groups become noise | Nothing changes for the dense groups | Each dense group is cut into parts | 0 | A radius that is large enough for the thin group also reaches across the gap between the dense ones.

---
**HDBSCAN** (the H stands for hierarchical) does not choose one radius. It looks at all of them, and keeps groups that stay together over a wide range. It first changes the distances, so that thin areas move further away.

!def Core distance | The distance from a point to its min_samples-th nearest point, where the point itself is counted as the first. It is small in dense areas.

!formula Mutual reachability distance | `m(a, b) = max(core(a), core(b), d(a, b))`. Here d(a, b) is the ordinary distance between the points a and b, and core(a) and core(b) are their core distances.

Example: a and b are 2 km apart. Point a lies in a dense place with core distance 1. Point b is alone, with core distance 7. Then m(a, b) = max(1, 7, 2) = 7. A lonely point is now far from everybody, so it cannot be a bridge between two groups. This removes much of the chaining.

Then HDBSCAN builds the tree of single linkage with these new distances. A cut at height `eps` gives nearly the result of DBSCAN with this radius, only without border points.

?check | The core distances of a and b are 3 and 2, and the points are 5 apart. What is their mutual reachability distance? | 3 | 10, the sum of the three distances | 2 | 5 | 3 | It is the largest of the three values 3, 2 and 5.

---
The tree has a join for every point, far too many to read. So you set `min_cluster_size`. Go through the tree from the top. If a part with fewer points breaks off, it is not a new group: these points only fall out of their group. Only a break into two parts that are both large enough counts as a real split.

Which groups do we keep, the large one or its two parts? HDBSCAN compares how long they live. It measures life in **lambda** = 1 ÷ distance, which grows as the radius shrinks.

!formula Stability of a group | `stability = sum over its points of (lambda_leave − lambda_birth)`. Here lambda_birth is 1 ÷ the distance at which the group appears, and lambda_leave is 1 ÷ the distance at which the point leaves the group.

```anim One group or two?
F("A group of 10 points appears at distance 10. In lambda this is 1 / 10 = 0.1.", T("lambda = 1 / distance"), P("points", 10), P("birth", 0.1, hl=True))
F("At distance 5 (lambda 0.2) it splits into two parts of 5 points each.", T("1 / 5"), P("birth", 0.1), O("→"), P("split", 0.2, hl=True), P("parts", np.array([5, 5])))
F("Stability of the large group: 10 points, each living from 0.1 to 0.2.", T("10 * (0.2 - 0.1)"), P("large group", 1.0, hl=True))
F("The parts stay whole until distance 2 (lambda 0.5). Then their points fall out.", T("5 * (0.5 - 0.2)"), P("each part", np.array([1.5, 1.5]), hl=np.ones(2, bool)))
F("Together the parts have 3.0, more than 1.0. HDBSCAN keeps the two parts.", T("1.5 + 1.5 > 1.0"), P("large group", 1.0), P("two parts", 3.0, mark=True))
```

This rule is applied from the bottom of the tree to the top. So one group can come from a dense level and another from a thin level.

?check | A group has stability 4. Its two parts have 1.5 and 2. What does HDBSCAN keep? | The two parts | The large group | Only the part with 2 | All three groups at once | 1 | The parts together have 3.5, less than 4. The large group lives longer.

---
scikit-learn has had `HDBSCAN` since version 1.3. The same reports again:

```python
import numpy as np, pandas as pd
from sklearn.cluster import HDBSCAN
rng = np.random.default_rng(3)
X = np.vstack([rng.normal([0, 0], 0.15, (100, 2)), rng.normal([1, 0], 0.15, (100, 2)),
               rng.normal([6, 1], 1.1, (100, 2)), rng.uniform([-3, -4], [10, 6], (40, 2))])
area = np.repeat(["city A", "city B", "country", "single"], [100, 100, 100, 40])
m = HDBSCAN(min_cluster_size=15).fit(X)
print(pd.crosstab(area, m.labels_, rownames=["area"], colnames=["group"]))
print(f"outside: {(m.labels_ == -1).mean():.0%}, mean strength inside: "
      f"{m.probabilities_[m.labels_ >= 0].mean():.2f}")

print("ten tables of random points:")
for size in [5, 15, 30]:
    runs = [HDBSCAN(min_cluster_size=size).fit(np.random.default_rng(s).uniform(0, 1, (340, 2)))
            for s in range(10)]
    outside = np.mean([(r.labels_ == -1).mean() for r in runs])
    print(f"  min_cluster_size {size:2}: groups {[int(r.labels_.max()) + 1 for r in runs]},"
          f" outside on average {outside:.0%}")
print("reports with size 30:", HDBSCAN(min_cluster_size=30).fit(X).labels_.max() + 1, "groups")
```

All three areas appear with one setting. `probabilities_` is a strength from 0 to 1: how firmly a point belongs to its group. It is not a chance that the group is right.

Now the lower part. With the default size of 5, HDBSCAN finds up to 20 groups in **random** points, and with our size of 15 still 2 to 4. So the number "three" proves nothing. What differs is the share outside: 10% here, but 56% on average in random points. And with size 30 the two city districts become one group. HDBSCAN does not choose everything by itself.

```figure One radius misses an area, HDBSCAN finds all three
from sklearn.cluster import DBSCAN, HDBSCAN
rng = np.random.default_rng(3); X = np.vstack([rng.normal([0, 0], .15, (100, 2)), rng.normal([1, 0], .15, (100, 2)), rng.normal([6, 1], 1.1, (100, 2)), rng.uniform([-3, -4], [10, 6], (40, 2))]); fig, ax = plt.subplots(3, 1, figsize=(4.6, 6.6), sharex=True, sharey=True)
for a, g, t in zip(ax, [DBSCAN(eps=.25, min_samples=8).fit_predict(X), DBSCAN(eps=.8, min_samples=8).fit_predict(X), HDBSCAN(min_cluster_size=15).fit_predict(X)], ["DBSCAN, eps 0.25: country area lost", "DBSCAN, eps 0.8: city districts joined", "HDBSCAN: three groups"]):
    a.scatter(*X[g < 0].T, s=9, color="#B9BDC7"); a.set_title(t, fontsize=10.5, loc="left"); a.set_ylabel("km")
    ids = [np.bincount(g[s][g[s] >= 0].astype(int)).argmax() if (g[s] >= 0).any() else -9 for s in (slice(0, 100), slice(100, 200), slice(200, 300))]
    for k in dict.fromkeys(ids): a.scatter(*X[g == k].T, s=9, color=["#2F5BD3", "#16171B", "#1F8A4F"][ids.index(k)])
ax[2].set_xlabel("km (grey points: in no group)")
```

| Setting | What it does | How to choose |
|---|---|---|
| `min_cluster_size` | smallest group that counts | from the task: the smallest group you would act on |
| `min_samples` | higher usually means more noise points; default: same as `min_cluster_size` | raise it if scattered points are drawn into groups |
| `cluster_selection_epsilon` | groups are not split below this distance | when tiny splits have no meaning, such as 50 metres |
| `cluster_selection_method` | `"eom"` keeps long-living groups, `"leaf"` the smallest parts | start with `"eom"` |

!real Seeing shops on a phone map | A map service can group the shops of a country with HDBSCAN, because city centres are dense and villages are thin.

?check | HDBSCAN with its default settings finds 17 groups in your 340 rows. What should you do first? | Report 17 customer types | Delete the noise and run it again | Try random points | Change to k-means with k = 17 | 2 | In our test, random points also gave up to 20 groups with these settings. Only a comparison shows whether 17 means anything.

!key Different densities | DBSCAN has one radius for all groups. HDBSCAN looks at all radii and keeps the groups that live longest. Set min_cluster_size from the task, and test the settings on random points.

---
drill | varied

=== mixture | Belonging in part
A clinic measures how long visits take. There are short control visits and long first visits, but the system does not store the type. A visit of 19 minutes could be either. All methods so far give a hard answer. A **mixture model** says: "21% short, 79% long".

!def Gaussian mixture model | A model that describes the data as coming from k bell curves (normal distributions), each with its own mean, spread and share of the cases. It gives each case a probability of belonging to each curve.

!def Component | In a mixture model, one of the k distributions that are added up. (In PCA the same word means a direction in the data.)

!formula Mixture density | `p(x) = w₁ × N(x; m₁, s₁) + ... + wₖ × N(x; mₖ, sₖ)`. Here wⱼ is the share of component j, the shares add up to 1, and N(x; mⱼ, sⱼ) is the height of the bell curve with mean mⱼ and standard deviation sⱼ at the point x.

!formula Membership (responsibility) | `rⱼ(x) = wⱼ × N(x; mⱼ, sⱼ) / p(x)`. It is the part of the density at x that comes from component j. For each x the memberships add up to 1. This is Bayes' rule from lesson 8.

?check | At x = 20, the first curve gives w₁ × N = 0.03 and the second gives 0.01. What is the membership in the first? | 0.03 | 0.50 | 0.04, the sum of the two heights | 0.75 | 3 | 0.03 / (0.03 + 0.01) = 0.75.

---
If we knew the memberships, we could calculate the means. If we knew the means, we could calculate the memberships. **EM** (expectation-maximisation) starts with a guess and does both in turn.

- **E step:** calculate the memberships of every point with the present curves.
- **M step:** calculate new shares, means and spreads, where each point counts by its membership.

```anim One round of EM with five visits
x = np.array([10., 12, 20, 30, 32]); m = np.array([10., 30]); s = np.array([8., 8]); w = np.array([.5, .5])
d = w * np.exp(-(x[:, None] - m) ** 2 / (2 * s ** 2)) / s; r = (d / d.sum(1, keepdims=True)).round(3); t = pd.DataFrame({"min": x.astype(int), "short": r[:, 0], "long": r[:, 1]}); n = r.sum(0)
F("Five visits. First guess: means 10 and 30, both spreads 8, both shares 0.5.", T("start"), P("minutes", x.astype(int)), P("means", np.array([10, 30])))
F("E step. The visit of 12 minutes is near the first mean, so it is mostly short.", T("N(12; 10, 8) against N(12; 30, 8)"), P("visits", t.iloc[:2], hl=[(1, 1), (1, 2)]))
F("The visit of 20 minutes lies in the middle. It belongs half to each.", T("each row adds up to 1"), P("visits", t, hl=[(2, 1), (2, 2)]))
F("M step. Add up each column: 2.447 visits count as short, 2.553 as long. The shares are 0.489 and 0.511.", T("2.447 / 5"), P("sums", n.round(3), hl=np.ones(2, bool)), P("shares", (n / 5).round(3)))
F("New mean of the short visits: each value times its membership, divided by the sum 2.447.", T("(0.958*10 + 0.924*12 + 0.5*20 + 0.042*30 + 0.023*32) / 2.447"), P("means", ((r * x[:, None]).sum(0) / n).round(2), mark=np.ones(2, bool)))
F("The new spreads are weighted in the same way: 4.71 and 5.75. Then the next E step begins.", T("sharper curves, clearer memberships"), P("old spread", np.array([8, 8])), O("→"), P("new spread", np.array([4.71, 5.75]), mark=np.ones(2, bool)))
```

k-means is a simple relative of EM: each point belongs fully to one centre, and all groups have the same round spread.

?check | In the M step, a point has membership 0.1 in component 1. What does this mean for the mean of component 1? | It counts with weight 0.1 | The point is left out | The point moves the mean by exactly 0.1 | The mean becomes the value of the point | 0 | All points take part, each with its membership as the weight.

---
Each round makes the data more likely, or leaves it the same. This is measured by the **log-likelihood**: the sum of the logarithms of p(x) over all points. EM stops when it hardly grows.

```python
import numpy as np
from sklearn.mixture import GaussianMixture
rng = np.random.default_rng(5)
x = np.concatenate([rng.normal(12, 3, 280), rng.normal(27, 7, 120)]).round(1)      # minutes

mean, sd, share = np.array([10.0, 40.0]), np.array([10.0, 10.0]), np.array([0.5, 0.5])
def parts(x):
    return share * np.exp(-(x[:, None] - mean) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi))
for i in range(301):
    p = parts(x)
    if i in (0, 1, 5, 20, 300):
        print(f"round {i:3}: log-likelihood {np.log(p.sum(axis=1)).sum():9.2f}")
    r = p / p.sum(axis=1, keepdims=True)                          # E step
    n = r.sum(axis=0)                                             # M step
    mean = (r * x[:, None]).sum(axis=0) / n
    sd = np.sqrt((r * (x[:, None] - mean) ** 2).sum(axis=0) / n)
    share = n / len(x)
print("by hand:     ", mean.round(2), sd.round(2), share.round(2))

g = GaussianMixture(2, tol=1e-8, max_iter=500, random_state=0).fit(x.reshape(-1, 1))
o = g.means_[:, 0].argsort()                                      # short visits first
print("scikit-learn:", g.means_[o, 0].round(2), np.sqrt(g.covariances_[o, 0, 0]).round(2),
      g.weights_[o].round(2))
for minutes in [14, 19, 25]:
    print(minutes, "minutes: chance of a short visit", g.predict_proba([[minutes]])[0, o[0]].round(2))
```

Both agree. The true values were 12 and 27 minutes, with spreads 3 and 7 and shares 0.70 and 0.30. The method came close without seeing one label.

EM finds a **local** best solution, so the start matters, as with k-means. Set `n_init=5` or more to try several starts. And with too few points, one curve can shrink onto a single point. `reg_covar` adds a small value to the spreads to prevent this.

!warn A chance only inside the model | "79% long" is true only if the visits really come from two bell curves. Check it with a sample of visits whose type somebody looked up.

?check | You run EM twice with different starts. The log-likelihoods are −1,283 and −1,340. Which result do you keep? | The one with −1,340 | The average of the two results | Neither, because both are negative | The one with −1,283 | 3 | A higher log-likelihood means that the curves describe the data better, and −1,283 is higher than −1,340.

---
With two or more columns, each component has a **covariance matrix**: a table with the variance of each column on the diagonal, and in the other cells how two columns move together. It describes the size and direction of an oval. `covariance_type` sets how free the ovals are: `"spherical"` (circles), `"diag"` (ovals along the axes), `"tied"` (one common oval) and `"full"` (any oval for each component).

More freedom and more components always fit the training data better. We need a price for them, as with alpha for trees in lesson 10.

!formula BIC | `BIC = −2 × LL + p × ln(n)`. Here LL is the log-likelihood, p is the number of free values in the model, n is the number of rows and ln is the natural logarithm. Smaller is better.

For k components and d columns, a full model has p = (k − 1) shares + k × d means + k × d × (d + 1) / 2 values for the ovals. For k = 3 and d = 2 that is 2 + 6 + 9 = 17.

```python
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
rng = np.random.default_rng(8)
oval = [[4, 3.6], [3.6, 4]]
soil = np.vstack([rng.multivariate_normal([0, 0], oval, 200),          # two scaled measures
                  rng.multivariate_normal([0, 3.5], oval, 150), rng.normal([6, -2], 0.6, (100, 2))])
kind = np.repeat([0, 1, 2], [200, 150, 100])
table = {t: [GaussianMixture(k, covariance_type=t, n_init=3, random_state=0).fit(soil).bic(soil)
             for k in range(1, 6)] for t in ["spherical", "tied", "full"]}
print(pd.DataFrame(table, index=pd.Index(range(1, 6), name="k")).round().astype(int))

g = GaussianMixture(3, n_init=3, random_state=0).fit(soil)
for name, label in [("k-means", KMeans(3, n_init=10, random_state=0).fit_predict(soil)),
                    ("mixture", g.predict(soil))]:
    print(name); print(pd.crosstab(kind, label, rownames=["soil"], colnames=["group"]))
print("samples with a largest membership below 0.8:", (g.predict_proba(soil).max(axis=1) < 0.8).sum())
```

```figure The mixture follows long groups and marks the doubtful cases
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
rng = np.random.default_rng(8); o = [[4, 3.6], [3.6, 4]]; X = np.vstack([rng.multivariate_normal([0, 0], o, 200), rng.multivariate_normal([0, 3.5], o, 150), rng.normal([6, -2], .6, (100, 2))]); C = np.array(["#2F5BD3", "#8A92A6", "#1F8A4F"]); fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.5), sharey=True)
g = GaussianMixture(3, n_init=3, random_state=0).fit(X); q = KMeans(3, n_init=10, random_state=0).fit(X); rank = lambda c: np.argsort(np.argsort(c)); ax[0].scatter(*X.T, s=9, color=C[rank(q.cluster_centers_[:, 0] - 0 * q.cluster_centers_[:, 1])[q.labels_]]); ax[0].set_title("k-means cuts across", fontsize=10.5)
l = g.predict(X); k = rank(g.means_[:, 1])[l]; ax[1].scatter(*X.T, s=9, color=C[np.array([2, 0, 1])[k]]); d = g.predict_proba(X).max(1) < .8; ax[1].scatter(*X[d].T, s=42, facecolors="none", edgecolors="#B42318", lw=1.2); ax[1].set_title("mixture; red rings: doubtful", fontsize=10.5)
for a in ax: a.set_xlabel("measure 1 (scaled)")
ax[0].set_ylabel("measure 2 (scaled)")
```

BIC is lowest for three full ovals, and the crosstab shows that they fit the soils well. k-means cuts across the long groups, because it knows only round ones.

?check | Model A has LL = −500 and 5 free values, model B has LL = −497 and 11. There are 100 rows, and ln(100) = 4.6. Which one does BIC choose? | B, since its log-likelihood is higher | A | Neither | Both are equal | 1 | A: 1,000 + 5 × 4.6 = 1,023. B: 994 + 11 × 4.6 = 1,044.6. The smaller value wins.

---
BIC counts **bell curves**, not groups of people or things. Here are 500 repair costs that come from one single skewed distribution:

```python
import numpy as np
from sklearn.mixture import GaussianMixture
cost = np.random.default_rng(8).lognormal(3, 0.6, (500, 1))
for name, X in [("cost", cost), ("log(cost)", np.log(cost))]:
    bic = [GaussianMixture(k, n_init=3, random_state=0).fit(X).bic(X) for k in range(1, 6)]
    print(f"{name:10} BIC for k = 1 to 5: {np.round(bic).astype(int)}   lowest at k = {np.argmin(bic) + 1}")
```

On the raw costs BIC wants several components: it needs them to copy the long tail. On the logarithm one is enough. So look at skewed columns first, and transform them (lesson 5) before you count groups.

Soft membership is useful at work. Send doubtful cases to a person. Add up the memberships to get the expected number of long visits. Look at cases with a low density p(x), because they fit none of the groups; `g.score_samples(x)` gives its logarithm. Lesson 19 is about such strange cases.

!real Two kinds of machine cycle | A factory can fit a mixture to cycle times and estimate the share of slow cycles each week. If the share grows, a technician looks at the machine.

?check | BIC chooses 3 components for a column of incomes with a long right tail. What is the best next step? | Report three income classes | Choose 5 components to be safe | Repeat the analysis on the logarithm of income | Remove all incomes above the mean | 2 | Several bell curves may only copy the long tail. On the logarithm this reason disappears.

!key Mixtures | A mixture adds up bell curves and gives each case a membership in every group. EM repeats two steps: memberships, then weighted shares, means and spreads. BIC sets a price on free values. It counts curves, not true groups.

---
drill | mixture

=== choose | Choose, compare, doubt
Two methods, or two samples, give two groupings. How similar are they? You cannot compare the names: "group 0" here may be "group 2" there. So look at **pairs** of cases. Two scouts sort six football players into types:

```anim Do two groupings agree?
F("Scout A makes two groups of three. Scout B puts player 3 into the other group.", T("the names 0 and 1 carry no meaning"), P("scout A", np.array([0, 0, 0, 1, 1, 1])), P("scout B", np.array([0, 0, 1, 1, 1, 1])))
F("A puts 3 + 3 = 6 pairs together. B puts 1 + 6 = 7 pairs together.", T("pairs in a group of s: s * (s - 1) / 2"), P("A", 6), P("B", 7))
F("Count the players in each combination. Three players are in A's group 1 and B's group 1.", T("crosstab"), P("A × B", pd.DataFrame([[2, 1], [0, 3]], columns=["B 0", "B 1"], index=["A 0", "A 1"])))
F("Pairs that both scouts put together: 1 from the 2, and 3 from the 3.", T("1 + 0 + 0 + 3"), P("both", 4, hl=True))
F("By chance alone we would expect 6 × 7 / 15 = 2.8, because there are 15 pairs in all.", T("6 * 7 / 15"), P("expected", 2.8, hl=True))
F("Adjusted Rand index: the part above chance, divided by the largest possible part above chance.", T("(4 - 2.8) / ((6 + 7) / 2 - 2.8)"), P("ARI", 0.324, mark=True))
```

!formula Adjusted Rand index | `ARI = (both − expected) / ((A + B) / 2 − expected)`, with `expected = A × B / all`. Here A and B are the numbers of pairs that the first and the second grouping put together, "both" is the number of pairs that both put together, and "all" is n × (n − 1) / 2 for n cases.

The ARI is 1 for equal groupings and near 0 for groupings that agree only by chance. It can fall below 0, but not below −0.5.

!def Adjusted Rand index (ARI) | A measure of agreement between two groupings of the same cases. It is based on pairs that are together in both, corrected for chance: 1 means equal, about 0 means no more than chance.

?check | Grouping A is [0, 0, 1, 1] and grouping B is [1, 1, 0, 0]. What is their adjusted Rand index? | 1 | 0 | −1, because every single label is different | 0.5 | 0 | Both put the same pairs together. Only the names of the groups are swapped.

---
The same by hand and with scikit-learn:

```python
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score, rand_score
def pairs(counts): return (counts * (counts - 1) / 2).sum()
def ari(a, b):
    table = pd.crosstab(np.asarray(a), np.asarray(b)).to_numpy()
    A, B, both = pairs(table.sum(axis=1)), pairs(table.sum(axis=0)), pairs(table)
    expected = A * B / pairs(np.array([len(a)]))
    return (both - expected) / ((A + B) / 2 - expected)

a, b = [0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]
print("by hand", round(ari(a, b), 3), "  scikit-learn", round(adjusted_rand_score(a, b), 3))
rng = np.random.default_rng(0)
x, y = rng.integers(0, 10, 500), rng.integers(0, 10, 500)
print("two random groupings: plain Rand", round(rand_score(x, y), 2),
      "  adjusted", round(adjusted_rand_score(x, y), 2))
```

The plain Rand index also counts the pairs that both keep apart. With ten groups most pairs are apart anyway, so two random groupings reach 0.82.

Two traps. The label −1 is treated like any other group, so say how you handled noise. And a high ARI between two **methods** shows that they agree, not that they are right.

?check | Two methods give groupings with an ARI of 0.95. What does this show? | Both groupings are correct | 95% of the cases are in the right group | The groups are useful | The two methods agree | 3 | Two methods can make the same mistake. Agreement is not truth.

---
Which method for which data?

| Method | Choose it when | Take care |
|---|---|---|
| k-means | round groups of similar size, very many rows, new cases every day | every point gets a group; outliers |
| tree (Ward, average) | a few thousand rows, groups inside groups, your own distance | memory; joins are final |
| DBSCAN | free shapes, scattered points, a radius with a meaning | one density; few columns only |
| HDBSCAN | free shapes and different densities | small groups in random data |
| Gaussian mixture | ovals that overlap, membership in part | skewed columns; many columns need many rows |

With many columns, distances become similar (lesson 7), and density is hard to see. Reduce the columns first, for example with PCA.

Cost matters as well. A tree from SciPy needs the distance of every pair:

```python
for n in [1_000, 10_000, 50_000, 200_000]:
    pairs = n * (n - 1) / 2
    print(f"{n:8,} rows: {pairs:15,.0f} distances, {pairs * 8 / 1e9:7.2f} GB")
```

Ten times the rows need a hundred times the memory. DBSCAN in scikit-learn uses a search tree for neighbours, so it does not store all pairs. But if `eps` is so large that each point has thousands of neighbours, it stores those lists and the memory runs out. The time per round of k-means and of a mixture grows in proportion to the rows. 

For large tables, build the tree on a random sample, or make 200 small groups with k-means and build the tree on their centres.

?check | You want a tree of 200,000 customers on an ordinary laptop. What is the best plan? | Use single linkage without distances | Build it on a sample, or on the centres of a first k-means | Wait longer, since the method needs only more time | Use Ward linkage with fewer columns | 1 | The distances of all pairs need about 160 GB. A sample or 200 centres need very little.

---
Now the most useful test when there are no labels: **stability**. (In HDBSCAN this word meant the life of a group. Here it means: does another sample give the same groups?) Take two random parts of the data, group each part, and compare the groupings on the cases that are in both.

```python
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
rng = np.random.default_rng(6)
places = [[300, 400], [900, 1100], [1500, 300]]
bikes = np.vstack([rng.normal(p, 60, (60, 2)) for p in places] + [rng.uniform(0, [1800, 1400], (80, 2))])
random = rng.uniform(0, [1800, 1400], bikes.shape)

def stability(model, X, runs=20):
    scores = []
    for seed in range(runs):
        r = np.random.default_rng(seed)
        a, b = r.random(len(X)) < 0.8, r.random(len(X)) < 0.8       # two samples of about 80%
        la, lb = np.full(len(X), -9), np.full(len(X), -9)
        la[a], lb[b] = model.fit_predict(X[a]), model.fit_predict(X[b])
        scores.append(adjusted_rand_score(la[a & b], lb[a & b]))
    return np.mean(scores), np.min(scores)

for name, model in [("DBSCAN, eps 80", DBSCAN(eps=80, min_samples=8)),
                    ("HDBSCAN, size 15", HDBSCAN(min_cluster_size=15)),
                    ("Ward, 3 groups", AgglomerativeClustering(3))]:
    (m1, l1), (m2, l2) = stability(model, bikes), stability(model, random)
    print(f"{name:17} bikes: mean {m1:.2f}, lowest {l1:.2f}    random: mean {m2:.2f}, lowest {l2:.2f}")
```

On the bikes, the density methods reach 0.97. On random points they reach only about 0.44, so the high value is not automatic. Ward is less steady, because it must put the 80 single bikes somewhere.

Stability alone is not enough: a method can cut an even cloud in the same way each time. A report needs four parts: the result next to random data, the stability, a look at the groups by someone who knows the field, and the use.

!real Kinds of patients | A hospital can look for groups among patients with one illness. Before anyone speaks of "types", the groups should appear again in patients from another hospital, and they should differ in something that was not used for the grouping. This is method, not medical advice.

?check | A colleague shows five customer groups with a mean ARI of 0.96 over repeated samples. What is still missing before the company builds five offers? | A check that the groups differ in something useful for the offers | More repeated samples until the value is exactly 1 | A proof that five is the true number | A larger learning rate | 0 | Stability shows that the groups come back. It does not show that an offer works better with them. Test that with an experiment.

!key Choosing and judging | Match the method to the shape, density, size and use. Compare groupings with the adjusted Rand index. Judge a result by random data, stability, expert knowledge and use, because there is no accuracy without labels.

---
drill | choose

=== mistakes | Mistakes to watch for
- **Calling a group a fact.** All these methods give proposals. Say how you tested them.
- **No comparison with random points.** DBSCAN and HDBSCAN find groups in random data when the settings are loose.
- **Keeping the default settings.** `eps=0.5` has no meaning in your units. `min_cluster_size=5` finds tiny groups.
- **Mixing units.** Scale the columns, or change degrees to metres.
- **Deleting noise points without a look.** They may be errors, or the most interesting cases.
- **Judging bent groups with the silhouette.** It prefers round groups, like k-means, and can punish a good result of DBSCAN.
- **Taking BIC as the number of true groups.** Skewed data needs several curves for one group.
- **Forgetting new cases.** Trees, DBSCAN and HDBSCAN in scikit-learn have no `predict`. Decide on a rule before you use the groups every day.

=== summary | Summary
| Idea | Remember |
|---|---|
| agglomerative | join the two closest groups; n − 1 joins |
| linkage | single: nearest pair; complete: farthest; average: mean; Ward: growth of squares |
| dendrogram | read the heights; cut at a large jump, compared with random data |
| core, border, noise | count points within eps; near a core point; neither |
| eps | bend of the k-distance curve; test on random points |
| mutual reachability | max(core(a), core(b), distance) |
| HDBSCAN | all radii; keeps groups with the highest stability |
| E step, M step | memberships; then weighted shares, means and spreads |
| BIC | −2 × LL + p × ln(n); smaller is better |
| ARI | agreement of pairs above chance; 1 equal, 0 chance |
| stability test | group two samples, compare the shared cases |

**Interview questions.** *When do you prefer DBSCAN to k-means?* When groups have free shapes, when some points belong nowhere, and when a radius has a meaning. *How do you choose eps?* With the bend of the k-distance curve, the meaning in the task, and a test on random points. *What does HDBSCAN add?* It looks at all radii, so groups can have different densities. *What is linkage?* The rule for the distance between two groups. Single follows shapes but chains, Ward makes round groups. *How does a Gaussian mixture differ from k-means?* It gives soft membership and allows ovals of different size. *How do you judge clusters without labels?* Against random data, by stability over samples, by expert knowledge, and by their use in a decision.

---
**Exam practice.** Write your answer first, then open the model answer. Questions 1 to 4 are short. Questions 5 and 6 need a longer answer.

?write | 1. Four points lie at 1, 3, 8 and 9. Give the heights of all joins with single and with complete linkage. | Single: 8 and 9 join at 1, 1 and 3 join at 2, and the two groups join at 8 − 3 = 5. Complete: the first two joins are the same, at 1 and 2. The last join is at the farthest pair, 9 − 1 = 8.

?write | 2. Define core point, border point and noise point in DBSCAN. | A core point has at least min_samples points within the distance eps, itself included. A border point has fewer, but lies within eps of a core point, and it joins that point's group. A noise point is neither: it is not core and no core point lies within eps of it.

?write | 3. The core distances of a and b are 4 and 1, and they are 2 apart. Calculate the mutual reachability distance, and say why HDBSCAN uses it. | max(4, 1, 2) = 4. Points in thin areas have large core distances, so they move away from all others. Single points can then no longer build a bridge between two dense groups.

?write | 4. Grouping A puts 10 pairs together, grouping B puts 12 together, and 8 pairs are together in both. There are 45 pairs. Calculate the adjusted Rand index. | Expected by chance: 10 × 12 / 45 = 2.67. The largest possible value is taken as (10 + 12) / 2 = 11. ARI = (8 − 2.67) / (11 − 2.67) = 5.33 / 8.33 = 0.64.

?write | 5. Explain the EM algorithm for a Gaussian mixture in one dimension. Cover the start, both steps, the end, and two problems. | Start with a guess for the share, mean and standard deviation of each of the k components, for example from k-means. E step: for each point and each component, multiply the share by the height of the bell curve at this point, and divide by the sum over all components. M step: treat the memberships as weights. The new share of a component is the sum of its memberships divided by the number of points. The new mean is the weighted mean, and the new variance is the weighted mean of the squared distances to the new mean. Repeat both steps. The log-likelihood never falls, and the method stops when it hardly grows. Problem 1: it finds only a local best solution, so use several starts and keep the highest log-likelihood. Problem 2: a component can shrink onto one point, with a spread near 0. A small value added to the variance prevents this. The number of components must also be chosen, for example with BIC.

?write | 6. A city has 5,000 accident positions and wants a list of dangerous places. Describe a full study with DBSCAN and an honest report. | First clean the data: missing or impossible positions, and positions that were filled in with a default. Change degrees to metres, because a degree of longitude is shorter than a degree of latitude away from the equator. Choose min_samples from the task, for example 8 accidents, and eps from the k-distance curve and from its meaning, for example 50 metres for one junction. Run DBSCAN. Then run the same settings on random points in the same area, and keep only groups that are clearly larger than the random ones. Better still, place the random points on the roads, because accidents happen only there. Test stability: repeat on random parts of the data and on another year. Report for each place the centre, the size and the radius, and say what is not known. Many accidents can mean much traffic, not a dangerous junction, so add traffic counts. Engineers should look at each place before money is spent.

---
**Sources and further reading.** These pages were opened for this lesson. All data in the lesson is invented.

- scikit-learn developers, *Clustering*, user guide, sections 2.3.6 to 2.3.8 and 2.3.11: linkages, DBSCAN, HDBSCAN, adjusted Rand index, memory. [Open the guide](https://scikit-learn.org/1.6/modules/clustering.html)
- scikit-learn developers, *HDBSCAN*, reference: every setting, the labels for noise and missing values. [Open the page](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.HDBSCAN.html)
- scikit-learn developers, *Gaussian mixture models*, user guide, section 2.1: covariance types, EM, starting points, BIC. [Open the guide](https://scikit-learn.org/1.6/modules/mixture.html)
- Christopher D. Manning, Prabhakar Raghavan and Hinrich Schütze, *Introduction to Information Retrieval*, Cambridge University Press, 2008, chapter 17: agglomerative clustering, dendrograms and cuts. Free to read. [Open the chapter page](https://nlp.stanford.edu/IR-book/html/htmledition/hierarchical-agglomerative-clustering-1.html)
- hdbscan developers, *How HDBSCAN Works*, documentation: mutual reachability, the shortened tree, and stability step by step. [Open the page](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html)
- Christian Hennig, *What are the true clusters?*, arXiv, 2015: why "true" depends on the aim of the grouping. We opened the page with the abstract. [Open the preprint](https://arxiv.org/abs/1502.02555v1)

**A paper to read next:** Erich Schubert, Jörg Sander, Martin Ester, Hans-Peter Kriegel and Xiaowei Xu, *DBSCAN Revisited, Revisited: Why and How You Should (Still) Use DBSCAN*, ACM Transactions on Database Systems, 2017. It is a published journal article. A copy is free to read on a university course page. [Open the paper](https://www.ccs.neu.edu/home/vip/teach/DMcourse/2_cluster_EM_mixt/notes_slides/revisitofrevisitDBSCAN.pdf)

- **Why it matters:** four of its authors introduced DBSCAN in 1996. They answer a paper that called it too slow, and show how much depends on a sensible eps.
- **Three words first:** *range query* (find all points within a radius), *index* (a search tree that makes this fast), *worst case* (the slowest situation that is possible).
- **How to read it:** begin with section 4 on choosing the settings and on warning signs, and compare it with our table for the bikes. Leave the proofs about run time for later.

=== exam | Clusters of any shape exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: places where accidents happen again and again
A town wants to know where accidents come together, so that engineers can look at those places first. Build the tool with numpy and pandas, without scikit-learn. The data is invented. The result is a list for an inspection, not a proof that a place is dangerous.

`df` is a DataFrame with the columns `lat` and `lon` in degrees, one row for each accident, in any order, with any index and perhaps with extra columns. Do not change it. `P` is an array with one row per accident and two columns in metres. All distances are ordinary straight-line distances, **rounded to 6 decimals before you compare them**. The tool is meant for one town and up to about 3,000 rows, because it stores all pairs.

1. `to_metres(df)`: the array `P`. First column: (lon − mean of lon) × 111320 × cos(mean of lat). Second column: (lat − mean of lat) × 111320. The cosine needs radians. If `lat` or `lon` has a missing value, or a value outside −90 to 90 for `lat` or −180 to 180 for `lon`, raise a `ValueError` whose message contains the name of the column. Check `lat` first.
2. `k_distance(P, k)`: for each point, the distance to its k-th nearest point, where the point itself counts as the first. Return these distances as an array, sorted from small to large. With this curve you choose `eps`.
3. `dbscan(P, eps, min_samples)`: an array of whole numbers with the group of each row. A core point has at least `min_samples` points, itself included, at a distance ≤ `eps`. Core points within `eps` of each other are in the same group, also through other core points. Groups are numbered 0, 1, 2 in the order of their **first core point** in the rows. A border point gets the **smallest** number among the groups of the core points within `eps`. Noise gets −1.
4. `places(df, labels)`: a DataFrame with one row per group and the columns `label`, `n`, `lat`, `lon`, `radius`. `n` is the number of accidents, `lat` and `lon` are the means in degrees rounded to 5 decimals, and `radius` is the largest distance in metres from the unrounded centre of the group to one of its members, rounded to 1 decimal. Use the metres from `to_metres(df)` for all rows. Leave out −1. Sort by `n` from large to small, and for ties by `label` from small to large, with a new index 0, 1, 2. Without any group, return a table with these columns and no rows.
5. `random_sizes(P, eps, min_samples, runs=20, seed=0, road=None)`: the comparison with chance. Create **one** generator `np.random.default_rng(seed)`. In each run, make `len(P)` random points. Without `road`, draw `rng.uniform(P.min(axis=0), P.max(axis=0), P.shape)`. If `road` is given, it is an array of many positions along the roads, in metres from the same centre as `P`; then take `road[rng.integers(len(road), size=len(P))]`. Group these points with `dbscan`, and store the size of the largest group, or 0 if there is none. Return the list of `runs` whole numbers.
6. `report(df, eps=50, min_samples=5, runs=20, seed=0, road=None)`: one sentence. Pass `road` on to `random_sizes`. Let `limit` be the largest number in `random_sizes`. A place **stands out** if its `n` is larger than `limit`. If there is at least one, return for example `"2 places stand out with 75 of 150 accidents; the largest has 45 near 52.10010, 13.20020; random points gave at most 6: inspect these places first"`. For one place, write `"1 place stands out with ..."`. The positions have 5 decimals. Otherwise return `"No place stands out: the largest group has 5 accidents, and random points gave up to 6"`, with 0 if there is no group.

If all accidents have the same position, the random points have it too, so no place stands out. That is correct: there is nothing to compare. A place with 6 accidents against a limit of 5 stands out by this rule, but that is weak evidence. Look also at places with a radius of 0: many rows with exactly the same position may be a default value of the form.

!warn Accidents happen on roads | Without `road`, the comparison is too easy to beat. We spread 300 accidents evenly along three roads, without any dangerous place, and the report still named several places in every test. So use `road` whenever you can. With it, the report named no false place in 12 tests, and it found a real one with 45 accidents each time. These roads all had the same traffic. Roads with more traffic also have more accidents. If you have traffic counts, repeat the positions of a busy road in `road`: twice the traffic, twice the rows. If the random groups then become large, choose a smaller `eps`.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | hotspots
