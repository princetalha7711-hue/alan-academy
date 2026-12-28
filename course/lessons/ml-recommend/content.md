=== why | The same five products for everybody
An online shop sends each customer a weekly message with five products. Until now everybody gets the same five: the best-sellers. A colleague suggests a personal list: "Show people what goes with the things they already bought."

The shop tests both ideas on old data. It has eight purchases from each of 800 customers, and it checks the lists against the **next** four purchases.

```python
import numpy as np
rng = np.random.default_rng(1)
kind = np.arange(120) % 6                          # 120 products of 6 kinds
taste = rng.dirichlet(np.full(6, 0.3), 800)        # how much each customer likes each kind
wish = np.log(taste[:, kind] + 1e-9) + rng.normal(0, 1, 120)
order = np.argsort(-(wish + rng.gumbel(size=wish.shape)), axis=1)     # order of buying
past, later = np.zeros((800, 120)), np.zeros((800, 120))
np.put_along_axis(past, order[:, :8], 1, axis=1)
np.put_along_axis(later, order[:, 8:12], 1, axis=1)

both = past.T @ past                               # customers who bought both products
size = np.sqrt(np.diag(both))
similar = both / np.outer(size, size)
np.fill_diagonal(similar, 0)
scores = {"random": rng.random(past.shape), "best-sellers": np.tile(past.sum(axis=0), (800, 1)),
          "goes with your purchases": past @ similar}
for name, s in scores.items():
    top = np.argsort(-np.where(past == 1, -np.inf, s), axis=1)[:, :5]
    hits = np.take_along_axis(later, top, axis=1).sum(axis=1)
    print(f"{name:25} right {hits.mean() / 5:5.1%}  customers with a hit {(hits > 0).mean():4.0%}"
          f"  different products shown {len(np.unique(top)):3}")
```

You do not need the lines that invent the customers. `dirichlet` draws shares that add up to 1. Adding `gumbel` noise before sorting makes each customer choose at random, with better-liked products more often first.

About 11% of the best-sellers in the lists were bought soon afterwards. With the personal lists it is 25%, and the shop shows 80 different products instead of 11.

This is a test on old data. It does not prove that the message *causes* more sales (see the last topic).

All data in this lesson is invented and made by the code.

!def Recommender system | A program that chooses a short, ordered list of items for a user from a large set, based on the past behaviour of users, on facts about the items, or on both.

?check | Why did the personal lists beat the best-sellers here? | Personal lists contain more products than the lists with best-sellers | The personal method had seen the next four purchases | Customers differ in the kinds of product they like | Best-sellers are always a bad recommendation | 2 | Each customer buys mostly from a few kinds. A single list for all cannot follow that.

=== table | A table that is mostly empty
Write one row for each **user** and one column for each **item**. Users can be customers or nurses, and items can be products, books or courses. In each cell stands what we know about this pair. Most cells stay empty.

```anim From a list of loans to a table with gaps
F("A library writes one line for each rating: reader, book, stars.", T("ratings"), P("reader", np.array(["Ana", "Ben", "Ana", "Cem"])), P("book", np.array(["Atlas", "Bread", "Chess", "Atlas"])), P("stars", np.array([5, 2, 4, 3])))
t = pd.DataFrame([["5", "?", "4", "?"], ["?", "2", "?", "?"], ["3", "?", "?", "?"]], columns=["Atlas", "Bread", "Chess", "Dogs"], index=["Ana", "Ben", "Cem"])
F("Put each rating into the cell of its reader and its book.", T("one row per reader, one column per book"), P("table", t, hl=(t != "?").to_numpy()))
F("4 of 12 cells are known. 8 are gaps.", T("4 / 12"), P("share known", 0.333), O("→"), P("sparsity", 0.667, hl=True))
F("A gap is not a zero. Ana did not say that she dislikes bread books. We do not know.", T("? is not 0"), P("table", t, hl=[(0, 1)]))
F("The task: order the gaps of one row. What should Ana read next, Bread or Dogs?", T("one row, best gap first"), P("Ana", t.iloc[[0]], mark=[(0, 1), (0, 3)]))
F("Nobody has rated Dogs. This table alone can say nothing about that book.", T("an empty column"), P("table", t, hl=[(0, 3), (1, 3), (2, 3)]))
```

!def User-item matrix | A table with one row per user and one column per item. A cell holds the known feedback of the user on the item, and is empty when there is none.

!def Sparsity | The share of empty cells in the user-item matrix: 1 minus the number of known cells divided by users × items.

A shop with 100,000 customers, 20,000 products and 2 million purchases has 2 billion cells, and 99.9% of them are empty. So real programs store only the known cells, in a sparse matrix.

?check | A training site has 500 nurses, 40 courses and 3,000 nurse-course pairs with a rating. What is the sparsity? | 0.85 | 0.15 | 0.06 | 0.075, because 3,000 is divided by 40,000 | 0 | 3,000 / (500 × 40) = 0.15 of the cells are known, so 0.85 are empty.

---
There are two kinds of feedback:

| | Explicit | Implicit |
|---|---|---|
| what it is | the user gives an opinion | we watch what the user does |
| examples | stars, a thumb down | purchase, loan, click, time spent |
| amount | little | much |
| shows dislike? | yes | rarely: no purchase can mean "never seen" |

!def Explicit feedback | An opinion that a user states directly, such as a number of stars.

!def Implicit feedback | Behaviour that suggests a preference, such as a purchase or a loan. A missing action is not proof of dislike.

People do not rate at random. They mostly choose things that they expect to like. So the ratings that you see are too friendly:

```python
import numpy as np
rng = np.random.default_rng(3)
real = 3 + rng.normal(0, 1, (2000, 50))                # what 2,000 readers would think of 50 books
chance = 1 / (1 + np.exp(-(real - 5)))                 # they mostly read what they will like
seen = rng.random(real.shape) < chance
print("share of cells with a rating:   ", seen.mean().round(2))
print("mean of the ratings we see:     ", real[seen].mean().round(2))
print("mean over all reader-book pairs:", real.mean().round(2))
print("mean if every gap counts as 0:  ", np.where(seen, real, 0).mean().round(2))
```

The seen ratings have a mean of 3.74, but the true mean over all pairs is 3.00. Filling the gaps with 0 is far worse: 0.58.

!warn Zero is an opinion | A program that needs a full table often gets zeros in the gaps. For star ratings this says "hated it" thousands of times. Leave gaps out of the loss instead. For purchases, 0 can stand for "not bought", but give it less weight than a purchase.

?check | A customer has never bought coffee in your shop. What do you know? | The customer dislikes coffee | The customer does not know that you sell it | The customer buys coffee somewhere else | Not much: any of these reasons is possible | 3 | Implicit feedback shows what happened. It does not show why something did not happen.

---
**The baseline is popularity.** Count the different users of each item, remove what this user already has, and show the top of the list. It is fast and works for new users.

With stars, "best mean" sounds better than "most users", but it has a trap. A book with one rating of 5 beats a book with 200 ratings and a mean of 4.6. So pull small groups towards the overall mean:

!formula Damped mean | score = (n × m + s × μ) / (n + s), where n is the number of ratings of the item, m is their mean, μ is the mean of all ratings, and s is the strength, as if s extra people had given the average rating.

```python
import numpy as np
rng = np.random.default_rng(6)
quality = rng.normal(3.4, 0.4, 300)                    # the true mean of 300 recipes
n = np.minimum(rng.zipf(1.5, 300), 400)                # a few have many ratings, most have few
m = np.array([np.clip(rng.normal(q, 1.0, k), 1, 5).mean() for q, k in zip(quality, n)])
mu = (n * m).sum() / n.sum()
damped = (n * m + 10 * mu) / (n + 10)
print("recipes with fewer than 5 ratings:", (n < 5).sum())
for name, score in [("best mean", m), ("most ratings", n), ("damped mean", damped)]:
    top = np.argsort(-score, kind="stable")[:20]
    print(f"top 20 by {name:12}: median number of ratings {np.median(n[top]):5.1f},"
          f"  true quality {quality[top].mean():.2f}")
print("true quality of the average recipe:", quality.mean().round(2))
```

The top 20 by plain mean have typically 1 rating. The damped mean picks recipes with more evidence, and their true quality is a little higher: 3.84 against 3.73. The average recipe has 3.41. Choose the strength on validation data.

!def Popularity baseline | A recommender that gives every user the most used items that the user does not have yet. A personal method must beat it to be worth its cost.

?check | The mean of all ratings is 3.5. An item has two ratings, both 5. What is its damped mean with s = 8? | 5.0 | 3.8 | 4.25 | 3.5, since two ratings are never enough to move the score of an item | 1 | (2 × 5 + 8 × 3.5) / (2 + 8) = 38 / 10 = 3.8.

---
```figure A few products get most of the sales, and most products get few
rng = np.random.default_rng(1); kind = np.arange(120) % 6; w = np.log(rng.dirichlet(np.full(6, .3), 800)[:, kind] + 1e-9) + rng.normal(0, 1, 120); o = np.argsort(-(w + rng.gumbel(size=w.shape)), 1)[:, :8]
c = np.sort(np.bincount(o.ravel().astype(int), minlength=120))[::-1]; k = int(np.searchsorted(c.cumsum(), c.sum() / 2)) + 1; fig, ax = plt.subplots(figsize=(6, 3.3)); ax.bar(range(1, 121), c, color=["#2F5BD3"] * k + ["#B9BDC7"] * (120 - k), width=1)
ax.text(k + 3, c[k] + 28, f"blue: {k} of 120 products\nmake half of all sales", fontsize=11, color="#2F5BD3"); ax.set_xlabel("product, best-seller first", fontsize=11); ax.set_ylabel("customers", fontsize=11); ax.set_xlim(0, 121)
```

This shape is called a **long tail**. These are the purchases from the first program. Popularity uses only the left end. A personal recommender can use the tail, where people need more help, but where there is the least data.

!real Libraries | A library can show each reader the most borrowed books of the last month, without those already read.

A good baseline fits the task: count the last few weeks, and count per country or age group if tastes differ.

?check | Which rule is the fairest baseline for a personal recommender of news articles? | Articles in random order | The most read articles of all time | The most read articles of today that this person has not opened | Articles ordered by the length of their text | 2 | News gets old quickly. A weak baseline would make any new method look good.

!key Gaps are unknown, and popularity comes first | Leave gaps out instead of writing 0. Pull means of few ratings towards the overall mean. Every personal method must beat a fresh popularity list.

---
drill | table

=== similar | Similar items, similar users
"Customers who bought a tent also bought a sleeping bag." This idea needs a number for how much two columns of the table agree. Look at each item as a list of 0 and 1, one per customer.

!formula Cosine similarity | sim(a, b) = Σ aᵢbᵢ / (√Σaᵢ² × √Σbᵢ²), where aᵢ and bᵢ are the values of the items a and b for user i. For 0/1 data this is (users of both) / √(users of a × users of b). It is 1 for the same pattern and 0 when no user has both.

```anim Which product goes with a tent?
X = pd.DataFrame([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 0, 1]], columns=["tent", "bag", "stove", "novel"], index=["Ana", "Ben", "Cem", "Dua", "Eli"])
F("Five customers and four products. 1 means bought.", T("X"), P("purchases", X))
F("Tent and sleeping bag: two customers bought both. Each product has three buyers.", T("both = 2, buyers = 3 and 3"), P("purchases", X[["tent", "bag"]], hl=[(0, 0), (0, 1), (1, 0), (1, 1)]))
F("Divide by the size of both groups. Otherwise, best-sellers would be similar to everything.", T("2 / sqrt(3 * 3)"), P("tent, bag", 0.667, hl=True))
F("Tent and stove: also two customers bought both, but the stove has only two buyers.", T("2 / sqrt(3 * 2)"), P("tent, stove", 0.816, mark=True))
F("Nobody bought both a tent and a novel.", T("0 / sqrt(3 * 2)"), P("tent, novel", 0.0))
F("Ben has a tent and a bag. Add the similarities of each new product to both.", T("stove: 0.816 + 0.408,  novel: 0 + 0.408"), P("stove", 1.225, mark=True), P("novel", 0.408), O("→"), P("show", np.array(["stove"]), mark=True))
```

The score of a new item for a user is the **sum of its similarities to the items that the user has**. That is `past @ similar` in the first program.

!def Item-based collaborative filtering | A method that recommends items similar to those a user already has. Similarity between items is calculated from the behaviour of all users, not from facts about the items.

?check | 40 readers borrowed book A, 90 borrowed book B, and 30 borrowed both. What is their cosine similarity? | 0.33 | 0.75 | 0.23 | 0.50 | 3 | 30 / √(40 × 90) = 30 / 60 = 0.5.

---
With stars there is a new problem: people use the scale differently. On a recipe site, Ada is generous, Bo is strict, and Cy likes the opposite of what Ada likes.

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
R = np.array([[5, 5, 3, 3],                            # Ada: likes the first two dishes
              [3, 3, 1, 1],                            # Bo: same taste, strict
              [3, 3, 5, 5]], float)                    # Cy: the opposite taste
def cosine(a, b): return (a @ b) / np.sqrt((a @ a) * (b @ b))
centred = R - R.mean(axis=1, keepdims=True)            # each person's own mean becomes 0
print("raw:      Ada-Bo", cosine(R[0], R[1]).round(2), "  Ada-Cy", cosine(R[0], R[2]).round(2))
print("centred:  Ada-Bo", cosine(centred[0], centred[1]).round(2),
      "  Ada-Cy", cosine(centred[0], centred[2]).round(2))
print("same as scikit-learn:", np.allclose(cosine_similarity(centred)[0], [1, 1, -1]))
```

Raw stars are all positive, so everybody looks similar: 0.88 even for the opposite taste. **Centring** subtracts each person's mean. Now a plus means "better than usual for me", and Cy gets −1.

!def Mean-centring | Subtracting a user's mean rating from all ratings of this user, so that 0 means "usual for this person". With gaps, use only the known ratings for the mean.

With gaps, a common choice is to centre, write 0 into the gaps and take the cosine. After centring, 0 is neutral and not a bad mark.

With rows instead of columns, the same formula finds **similar users**. Their opinions predict yours:

!formula Prediction from neighbours | r̂ = m_u + Σ sim(u, v) × (r_v − m_v) / Σ abs(sim(u, v)), where m_u is the mean of user u, the sums run over the neighbours v who rated the item, r_v is the rating of v and m_v is the mean of v.

For Ada (mean 4), two neighbours rated a new soup. Bo (similarity 1.0, mean 2) gave 3, so +1. Dee (similarity 0.5, mean 4) gave 3, so −1. The prediction is 4 + (1.0 × 1 + 0.5 × −1) / 1.5 = 4.33.

?check | Bo gives a film 3 stars. His mean is 2. What does this tell a centred method? | He thinks the film is average | He liked it more than usual | He disliked it, because 3 stars lie well below the highest possible mark | Nothing, because one rating is too few to be used at all | 1 | 3 − 2 = +1. For a strict person, 3 stars are praise.

---
**Small counts lie.** Two items with two common users can look identical by luck. The next ratings are pure chance, so every true similarity is 0.

```python
import numpy as np
rng = np.random.default_rng(4)
known = rng.random((300, 100)) < rng.beta(0.5, 4, 100)      # some items have few ratings
R = np.where(known, rng.normal(size=(300, 100)), 0)         # centred ratings by pure chance
common = known.T.astype(float) @ known                      # users who rated both items
top = R.T @ R
size = np.sqrt((R ** 2).T @ known * (known.T @ R ** 2))     # only the common users count
sim = np.divide(top, size, out=np.zeros_like(top), where=size > 0)
a, b = np.triu_indices(100, 1)                              # each pair once
s, c = sim[a, b], common[a, b]
for name, score in [("plain", s), ("shrunk", s * c / (c + 10))]:
    best = np.argsort(-score)[:50]
    print(f"{name:7} 50 best pairs: mean similarity {score[best].mean():.2f},"
          f" median number of common users {np.median(c[best]):.0f}")
```

The 50 "best" pairs have a similarity of 1.00, and typically only 1 common user. With one common user, the cosine is always 1 or −1. The cure looks like the damped mean:

!formula Shrunk similarity | sim_shrunk = sim × n / (n + s), where n is the number of users who have both items and s is the strength, for example 10. With few common users the result is near 0; with many it hardly changes.

The false pairs now score only 0.30, and those at the top rest on more users. Shrinking stops the worst noise, not all of it.

?check | Pair 1 has similarity 1.0 with 2 common users. Pair 2 has 0.6 with 40. The strength is 10. Which pair is stronger after shrinking? | Pair 1, because 1.0 is the highest value possible | Both are equal | Pair 2 | Neither, as both become zero | 2 | Pair 1: 1.0 × 2 / 12 = 0.17. Pair 2: 0.6 × 40 / 50 = 0.48.

---
**Users or items?** Both ways use the same table.

| | Similar users | Similar items |
|---|---|---|
| explains itself | "people like you" | "because you bought a tent" |
| table to store | users × users | items × items |
| fits | few users, fast-changing items | many users, stable items |

Shops often have far more customers than products, and the pattern of a product changes slowly. So the item table can be calculated at night. 20,000 products need 400 million cells, about 3 GB with 8 bytes each. In practice, keep only the 20 to 100 best neighbours of each item. This saves memory.

!real Hospital training | A hospital can suggest courses to nurses with the line "because you took wound care". Staff can see the reason. Required safety courses must not depend on such a list.

One limit remains: two people may like the same *kind* of thing but share no item. Then neighbour methods see no link. The next topic helps.

?check | A shop has 3 million customers and 8,000 products. Why is an item-item table the usual choice? | It needs no purchases at all | It is much smaller and can be calculated in advance | It gives a higher accuracy on every data set | Customers must not be compared | 1 | 8,000 × 8,000 is 64 million cells. A table of 3 million × 3 million would have 9 trillion.

!key Compare patterns fairly | Cosine divides by the size of both groups. Centre the stars first. Shrink similarities that rest on few common users. Items are often the cheaper and steadier side.

---
drill | similar

=== factors | Hidden factors
Suppose that books differ in two hidden ways: how scientific and how funny they are. A reader wants more or less of each. **Matrix factorisation** learns them from the ratings alone.

First take away what is simple. Some readers are generous, and some books are liked by almost everyone:

!formula Baseline with offsets | b_ui = μ + b_u + b_i, where μ is the mean of all ratings, b_u is the offset of user u (how generous), and b_i is the offset of item i (how well liked).

The mean is 3.6, Ana gives 0.4 more than others, and the atlas gets 0.5 more. So we expect 4.5 stars, before we know her taste.

Books and papers call b_u and b_i **biases**. This is a **third meaning** of the word. In lesson 2, the bias was the intercept of a model. In lesson 6, it was the error of the average prediction of a model that is too simple. Here it is the usual distance of one user or one item from the overall mean. We say *offset* to avoid confusion.

Then add the taste:

!formula Matrix factorisation | r̂_ui = μ + b_u + b_i + p_u · q_i, where p_u is a short list of k numbers for user u, q_i is a list of k numbers for item i, and p_u · q_i multiplies them in pairs and adds the results.

!def Matrix factorisation | A method that describes each user and each item by a few learned numbers, the factors, so that the sum of their products fits the known cells of the user-item matrix.

500 readers × 80 books have 40,000 cells. With k = 2 there are only 2 × 580 factors and 580 offsets. So similar readers get similar numbers, and this fills the gaps.

?check | μ = 3.5, b_u = −0.5, b_i = 0.8, p_u = (1, −1) and q_i = (0.6, 0.2). What is the prediction? | 4.2 | 3.8 | 4.6 | 3.4, because the products of the factors are taken away from the baseline | 0 | 3.5 − 0.5 + 0.8 = 3.8, and p · q = 0.6 − 0.2 = 0.4. Together 4.2.

---
How are the factors learned? With gradient descent (lesson 2) on the known cells only:

!formula Loss | L = Σ (r_ui − r̂_ui)² + λ × Σ (b_u² + b_i² + p_u · p_u + q_i · q_i), where both sums run over the known ratings and λ (lambda) is the price of large numbers, as in ridge regression (lesson 6).

!formula One step for one rating | e = r − r̂. Then p ← p + η × (e × q − λ × p) and q ← q + η × (e × p − λ × q), both with the old p and q. η (eta) is the learning rate; the factor 2 of the derivative is included in it. The offsets move the same way: b ← b + η × (e − λ × b).

If the prediction was too low, p moves in the direction of q, and q in the direction of p. Both are also pulled a little towards zero.

```anim One gradient step by hand
p = np.array([1.0, 0.5]); q = np.array([0.5, 1.0]); f = lambda a: np.round(a, 3)
F("Ana gave 5 stars. The offsets explain 3.5, so the factors should give 1.5.", T("5 - 3.5"), P("p (Ana)", p), P("q (book)", q), P("goal", 1.5))
F("Multiply in pairs and add: 0.5 + 0.5 = 1.", T("p @ q"), P("p · q", 1.0, hl=True), O("→"), P("error e", 0.5, hl=True))
F("The push for p: error times q, minus a small pull to zero. λ is 0.1.", T("0.5 * q - 0.1 * p"), P("push for p", f(.5 * q - .1 * p), hl=np.ones(2, bool)))
F("The push for q: error times the old p, minus its pull.", T("0.5 * p - 0.1 * q"), P("push for q", f(.5 * p - .1 * q), hl=np.ones(2, bool)))
P2, Q2 = p + .1 * (.5 * q - .1 * p), q + .1 * (.5 * p - .1 * q)
F("Take one tenth of each push. η is 0.1.", T("p + 0.1 * push,  q + 0.1 * push"), P("new p", f(P2), mark=np.ones(2, bool)), P("new q", f(Q2), mark=np.ones(2, bool)))
F("The new product is 1.106. The error fell from 0.5 to 0.394. Now take the next rating.", T("new p @ new q"), P("p · q", 1.106, mark=True), P("error e", 0.394, mark=True))
```

Repeat this for every rating, in random order, for many rounds. This is **stochastic gradient descent** (SGD): one small step after each example.

```python
import numpy as np
R = np.array([[5, 4, 1, np.nan], [4, np.nan, 1, 2], [1, 2, 5, 4], [np.nan, 1, 4, 5]])
rng = np.random.default_rng(0)
mu = np.nanmean(R)
bu, bi = np.zeros(4), np.zeros(4)
P, Q = rng.normal(0, 0.1, (4, 1)), rng.normal(0, 0.1, (4, 1))    # one factor, small start
cells = np.argwhere(~np.isnan(R))                                 # the 13 known ratings
for _ in range(300):
    for u, i in rng.permutation(cells):
        e = R[u, i] - (mu + bu[u] + bi[i] + P[u] @ Q[i])
        bu[u] += 0.03 * (e - 0.05 * bu[u])
        bi[i] += 0.03 * (e - 0.05 * bi[i])
        push_p, push_q = e * Q[i] - 0.05 * P[u], e * P[u] - 0.05 * Q[i]
        P[u], Q[i] = P[u] + 0.03 * push_p, Q[i] + 0.03 * push_q
print("predictions, also for the gaps:")
print((mu + bu[:, None] + bi + P @ Q.T).round(1))
print("factor of the readers:", P[:, 0].round(1), " of the books:", Q[:, 0].round(1))
```

One factor is enough here. Readers 0 and 1 have one sign, readers 2 and 3 the other. The gap of reader 0 gets 2.1, close to the 2 stars of the similar reader 1. The gap of reader 3 gets 0.3, which is below 1 star, so cut predictions to the scale before you show them. The start values are small random numbers.

?check | Why do the factors not start at exactly zero? | Zeros would make the penalty too large | Zeros cannot be stored in NumPy | Each push contains the other vector, so it would be zero for ever | The first round must reach the final answer | 2 | e × q is 0 when q is 0, and e × p is 0 when p is 0. Small random numbers break this.

---
Now a library with 500 readers and 80 books. Each reader rated about 14 books for training. For speed, this program uses all ratings in one step instead of one at a time. (Without dates, the split is random. The next topic shows when that is wrong.)

```python
import numpy as np
rng = np.random.default_rng(2)
U, I = 500, 80
full = (3.5 + rng.normal(0, 0.5, (U, 1)) + rng.normal(0, 0.5, I)
        + 0.5 * rng.normal(size=(U, 2)) @ rng.normal(size=(I, 2)).T)       # two hidden tastes
R = np.clip(np.round(full + rng.normal(0, 0.6, (U, I))), 1, 5)
part = rng.random((U, I))                               # 18% training, 6% validation, 6% test
train, val, test = part < 0.18, (part >= 0.18) & (part < 0.24), (part >= 0.24) & (part < 0.30)
mu = R[train].mean()
def fit(k, lam, steps=150, lr=0.01):
    r = np.random.default_rng(0)
    P, Q = r.normal(0, 0.1, (U, k)), r.normal(0, 0.1, (I, k))
    bu, bi = np.zeros((U, 1)), np.zeros(I)
    for _ in range(steps):
        E = train * (R - mu - bu - bi - P @ Q.T)        # gaps give an error of 0
        bu = bu + lr * (E.sum(axis=1, keepdims=True) - lam * bu)
        bi = bi + lr * (E.sum(axis=0) - lam * bi)
        P, Q = P + lr * (E @ Q - lam * P), Q + lr * (E.T @ P - lam * Q)
    return mu + bu + bi + P @ Q.T
def rmse(guess, m): return np.sqrt(((R - guess)[m] ** 2).mean())
print("overall mean:  validation", rmse(mu, val).round(3))
best = None
for k in [0, 1, 2, 3, 5]:
    for lam in [1, 3, 6]:
        g = fit(k, lam)
        if best is None or rmse(g, val) < best[0]: best = (rmse(g, val), k, lam, g)
        if lam == 3: print(f"factors {k}, lambda 3: training {rmse(g, train):.3f}"
                           f"  validation {rmse(g, val):.3f}")
print("chosen: factors", best[1], " lambda", best[2], " test", rmse(best[3], test).round(3))
print("offsets only (lambda 3):    test", rmse(fit(0, 3), test).round(3))
```

The offsets alone lower the validation RMSE from 1.039 to 0.863. That is a cheap and useful baseline. Two factors bring it to 0.716, and the test confirms the gain: 0.720 against 0.889. More factors fit the training ratings better and the validation ratings worse: overfitting (lesson 6).

Here λ is paid once per step, not once per rating as in the loop above. So the same number means different strengths in different programs.

?check | With 20 factors instead of 5, the training error falls and the validation error rises. What should you do? | Use fewer factors or a larger λ | Use still more factors | Train for more rounds | Remove the offsets of users and items, because they always cause overfitting | 0 | The extra factors learn noise. A smaller model or a stronger penalty cures this.

---
```figure More factors always fit the known ratings better, but new ones only up to a point
rng = np.random.default_rng(2); U, I = 500, 80; full = 3.5 + rng.normal(0, .5, (U, 1)) + rng.normal(0, .5, I) + .5 * rng.normal(size=(U, 2)) @ rng.normal(size=(I, 2)).T; R = np.clip(np.round(full + rng.normal(0, .6, (U, I))), 1, 5); part = rng.random((U, I)); tr, va = part < .18, (part >= .18) & (part < .24); mu = R[tr].mean(); K = [0, 1, 2, 3, 4, 6, 8, 10]
def fit(k, lam):
    r = np.random.default_rng(0); P, Q, bu, bi = r.normal(0, .1, (U, k)), r.normal(0, .1, (I, k)), np.zeros((U, 1)), np.zeros(I)
    for _ in range(400):
        E = tr * (R - mu - bu - bi - P @ Q.T); bu, bi = bu + .005 * (E.sum(1, keepdims=True) - lam * bu), bi + .005 * (E.sum(0) - lam * bi); P, Q = P + .005 * (E @ Q - lam * P), Q + .005 * (E.T @ P - lam * Q)
    d = (R - mu - bu - bi - P @ Q.T) ** 2; return d[tr].mean() ** .5, d[va].mean() ** .5
fig, ax = plt.subplots(figsize=(6, 3.5)); a, b = np.array([fit(k, 1) for k in K]), np.array([fit(k, 6) for k in K])
ax.plot(K, a[:, 1], color="#B42318", lw=2.2, marker="o", ms=4); ax.plot(K, b[:, 1], color="#2F5BD3", lw=2.2, marker="o", ms=4); ax.plot(K, a[:, 0], color="#B42318", lw=1.4, ls="--"); ax.plot(K, b[:, 0], color="#2F5BD3", lw=1.4, ls="--")
ax.text(10, .91, "validation, λ = 1", color="#B42318", fontsize=10.5, ha="right"); ax.text(10, .685, "validation, λ = 6", color="#2F5BD3", fontsize=10.5, ha="right"); ax.text(.1, .3, "dashed: training", fontsize=10.5); ax.set_xlabel("number of factors", fontsize=11); ax.set_ylabel("RMSE (stars)", fontsize=11); ax.set_ylim(.2, 1)
```

With the weak penalty (red), the validation error rises again after two factors. With the stronger one (blue), extra factors do little harm.

**Another way to learn.** Hold the item factors still. Then each user is a small ridge regression: the item factors are the columns, and what the offsets leave is the outcome. Solve all users, then hold them still and solve all items, and repeat. This is **alternating least squares** (ALS). Many computers can share the work.

```python
import numpy as np
from sklearn.linear_model import Ridge
rng = np.random.default_rng(5)
Q = rng.normal(size=(30, 2))                                  # factors of 30 courses, held still
rest = Q @ [0.8, -0.4] + rng.normal(0, 0.3, 30)               # one student: rating minus offsets
rated = np.zeros(30, bool)
rated[rng.choice(30, 12, replace=False)] = True
A, y = Q[rated], rest[rated]                                  # only the 12 rated courses
p = np.linalg.solve(A.T @ A + 2 * np.eye(2), A.T @ y)         # the ridge formula of lesson 6
print("by hand:     ", p.round(3))
print("scikit-learn:", Ridge(alpha=2, fit_intercept=False).fit(A, y).coef_.round(3))
score = np.where(rated, -np.inf, Q @ p)
print("next three courses:", np.argsort(-score)[:3])
```

scikit-learn 1.6 has no ready matrix factorisation that skips gaps. Its `TruncatedSVD` and `NMF` read an empty cell of a sparse table as 0.

!warn Do not name the factors too soon | Factor 1 is not "science" because three science books score high on it. Other factor sets give exactly the same predictions, and a new seed can mix or flip them. Use the predictions, not the stories.

For **implicit** data, all cells take part: a purchase counts as 1 with a high weight, an empty cell as 0 with a low weight. ALS handles this well. The loss is Σ c × (r − p · q)², with r = 1 for a purchase and 0 for an empty cell, and a weight c = 1 + α × (number of purchases). The idea comes from Hu, Koren and Volinsky (2008). The Python library `implicit` offers it; it does not run in this browser.

?check | In ALS, what is calculated while the item factors are held still? | The number of factors | One ridge regression for each user | One large decision tree for all users | The similarity of each pair of users in the whole table | 1 | With known item factors, a user's factors are the weights of a small linear model.

!key Few numbers, only known cells | Start with the offsets. Add a few factors, learn them from known cells, and pay for large numbers. Choose the number of factors and λ on validation data.

---
drill | factors

=== rank | Judge the list, not the stars
Users see a short list, not a table of predicted stars. Two models predict the stars of one reader for five books:

```python
import numpy as np
books = np.array(["Atlas", "Bread", "Chess", "Dogs", "Energy"])
real = np.array([5, 4, 3, 3, 2])
models = {"A": np.array([3.3, 3.4, 3.6, 3.2, 3.1]),      # careful: always near the middle
          "B": np.array([3.4, 2.5, 1.6, 1.4, 1.0])}      # much too low, but in the right order
for name, guess in models.items():
    error = np.sqrt(((real - guess) ** 2).mean())
    top = np.argsort(-guess)[:2]
    print(f"model {name}: RMSE {error:.2f}, shows {', '.join(books[top]):13}"
          f" real stars {real[top]}")
```

Model A has the smaller RMSE (0.99 against 1.44) and the worse list. RMSE misleads for three reasons:

1. **It ignores the order.** The same error on all books changes nothing on the screen.
2. **It counts every item equally**, also books that nobody will ever see.
3. **It uses only rated items.** The list is chosen from items *without* a rating, and those are different.

So measure the list: did the top k contain what the user chose later? Those later choices are called the **relevant** items.

!formula Precision and recall at k | precision at k = hits / k. recall at k = hits / m. Here hits is the number of relevant items among the first k, and m is the number of all relevant items of this user. Calculate them per user, then take the mean over users.

?check | A list of 10 courses holds 3 that the nurse took later. In all, she took 6 new courses later, these 3 included. What are precision and recall at 10? | 0.5 and 0.3 | 0.3 and 0.6 | 0.6 and 0.3 | 0.3 and 0.5 | 3 | 3 of the 10 shown are hits: 0.3. 3 of the 6 relevant ones were found: 0.5.

---
Precision and recall do not see *where* in the list the hits are. But people look at the top first. Two measures reward early hits:

!formula Average precision at k | AP = (sum of the precision at i, over all places i ≤ k that hold a hit) / min(m, k), where m is the number of relevant items. Its mean over users is MAP.

!formula NDCG at k | DCG = Σ relᵢ / log₂(i + 1) for the places i = 1 to k, where relᵢ is the value of the item at place i (1 or 0, or a grade). NDCG = DCG / IDCG, where IDCG is the DCG of the best possible order. NDCG lies between 0 and 1.

```anim NDCG and average precision of one list
r = np.array([1, 0, 1, 0, 0]); d = 1 / np.log2(np.arange(2, 7)); f = lambda a: np.round(a, 3)
F("Five suggested products. Later, the customer bought the first and the third, and one product that was not shown.", T("m = 3"), P("place", np.arange(1, 6)), P("hit", r, mark=r == 1))
F("Each place has a value. It falls with the logarithm.", T("1 / log2(place + 1)"), P("value of the place", f(d)))
F("Add the values of the places with a hit: 1 + 0.5.", T("(hit * value).sum()"), P("value", f(d), mark=r == 1, ghost=r == 0), O("→"), P("DCG", 1.5, hl=True))
F("The best list would have its three hits at the top.", T("1 + 0.631 + 0.5"), P("best list", np.array([1, 1, 1, 0, 0])), O("→"), P("IDCG", 2.131, hl=True))
F("Divide. This is the NDCG at 5.", T("1.5 / 2.131"), P("NDCG", 0.704, mark=True))
F("Average precision: at place 1, 1 of 1 is right. At place 3, 2 of 3.", T("(1/1 + 2/3) / 3"), P("precision there", np.array([1.0, 0.667])), O("→"), P("AP", 0.556, mark=True))
```

!def NDCG | Normalised discounted cumulative gain. The sum of the values of the shown items, where each is divided by the logarithm of its place plus one, divided by the same sum for the best possible order.

```python
import numpy as np
from sklearn.metrics import ndcg_score, average_precision_score
def ndcg(hits, m):                                 # hits: 0/1 for each place, m relevant items
    value = 1 / np.log2(np.arange(len(hits)) + 2)
    return (hits * value).sum() / value[:min(m, len(hits))].sum()
def ap(hits, m):
    at = hits.cumsum() / np.arange(1, len(hits) + 1)
    return (at * hits).sum() / min(m, len(hits))
rng = np.random.default_rng(0)
real = (rng.random(20) < 0.25).astype(int)         # which of 20 items the user wants
score = real * 0.4 + rng.random(20)                # a model that is partly right
order = np.argsort(-score)
hits = real[order]
print("first 5 places:", hits[:5], "  relevant items:", real.sum())
print("NDCG at 5:   by hand", ndcg(hits[:5], real.sum()).round(4),
      " scikit-learn", ndcg_score([real], [score], k=5).round(4))
print("AP, all 20:  by hand", ap(hits, real.sum()).round(4),
      " scikit-learn", average_precision_score(real, score).round(4))
```

`ndcg_score` works for graded values too, such as 0 = ignored, 1 = clicked, 3 = bought. Decide about users with **no** relevant item: these measures are not defined for them. Leave them out and report how many there were.

?check | Two lists each have one hit among five places: list 1 at place 1, list 2 at place 5. What differs? | Precision at 5 | NDCG at 5 | Recall at 5 | The number of items shown | 1 | Both have one hit of five. Only a measure that looks at the place prefers list 1.

---
**Split by time.** In real use, a recommender learns from the past and meets the future. A random split breaks this: it hides some purchases from every week and lets the model learn from later ones.

New products arrive in a shop all the time. Compare two popular lists, similar items and hidden factors under both splits. The factors use the weighted ALS from the last topic: 1 for a purchase, 0 for an empty cell.

```python
import numpy as np
rng = np.random.default_rng(1)
U, I = 600, 80
start = rng.integers(-60, 100, I)                      # the day on which each product appears
kind = np.arange(I) % 5
taste = np.log(rng.dirichlet(np.full(5, 0.4), U)[:, kind] + 0.02) + rng.normal(0, 0.6, I)
days = np.sort(rng.integers(0, 100, (U, 14)), axis=1)
when = np.full((U, I), -1)                             # day of the purchase, -1 = never
for d in days.T:                                       # each customer buys 14 times in 100 days
    age = d[:, None] - start
    wish = np.where((age < 0) | (when >= 0), -np.inf, taste - age / 25)    # new things sell best
    when[np.arange(U), np.argmax(wish + rng.gumbel(size=(U, I)), axis=1)] = d
bought = when >= 0

def factors(train, k=5, alpha=10, lam=5, rounds=8):       # weighted ALS on 0 and 1
    P, Q = np.zeros((U, k)), np.random.default_rng(0).normal(0, 0.1, (I, k))
    def solve(A, R):                                       # best row for each user (or item)
        G = A.T @ A + lam * np.eye(k) + alpha * np.einsum("ui,ia,ib->uab", R, A, A)
        return np.linalg.solve(G, ((1 + alpha) * R @ A)[..., None])[..., 0]
    for _ in range(rounds):
        P = solve(Q, train * 1.0)
        Q = solve(P, train.T * 1.0)
    return P @ Q.T

def recall(train, test, k=5):
    both = train.T.astype(float) @ train
    size = np.sqrt(np.maximum(np.diag(both), 1))
    sim = both / np.outer(size, size) * both / (both + 10)
    np.fill_diagonal(sim, 0)
    recent, out = train & (when >= 60) & (when < 80), {}
    for name, s in [("popular, all days", np.tile(train.sum(axis=0), (U, 1))),
                    ("popular, days 60 to 79", np.tile(recent.sum(axis=0), (U, 1))),
                    ("similar items", train @ sim), ("hidden factors", factors(train))]:
        top = np.argsort(-np.where(train, -np.inf, s), axis=1, kind="stable")[:, :k]
        m, user = test.sum(axis=1), test.any(axis=1)
        out[name] = (np.take_along_axis(test, top, axis=1).sum(axis=1)[user] / m[user]).mean()
    return out
hide = rng.random((U, I)) < 0.2
a = recall(bought & ~hide, bought & hide)              # random 20% hidden
b = recall(bought & (when < 80), bought & (when >= 80))      # the last 20 days hidden
print("recall at 5              random split   split by time")
for name in a: print(f"{name:24} {a[name]:8.3f} {b[name]:14.3f}")
```

Under the random split, the two personal methods win clearly: 0.394 for hidden factors and 0.354 for similar items. Under the split by time they reach only 0.138 and 0.086, and a plain list of recent best-sellers wins with 0.185. We repeated this in three more invented shops: the recent list won twice and was level with the factors once. A strong model that knows nothing about time can lose to a simple list. The random test answered another question: "What else did this person buy in the same weeks?"

!warn A random split shows the future | The model can learn from purchases made after the tested ones. Choose a date, train before it and test after it. Popularity counts must stop there too.

?check | A report says: "We hid 20% of all loans at random and reached a recall of 0.35." The library wants to know what readers borrow **next month**. What is the main problem? | The test does not copy the real use | 20% is too little for a test | Recall cannot be used for books | The hidden loans should also be given to the model during training | 0 | The model learned from loans that came after the hidden ones. Train before a date and test after it.

---
```figure Without factors: the random split picks the wrong one of three simple methods
rng = np.random.default_rng(1); U, I = 600, 80; start = rng.integers(-60, 100, I); kind = np.arange(I) % 5; taste = np.log(rng.dirichlet(np.full(5, .4), U)[:, kind] + .02) + rng.normal(0, .6, I); days = np.sort(rng.integers(0, 100, (U, 14)), 1); when = np.full((U, I), -1)
for d in days.T: age = d[:, None] - start; w = np.where((age < 0) | (when >= 0), -np.inf, taste - age / 25); when[np.arange(U), np.argmax(w + rng.gumbel(size=(U, I)), 1)] = d
b = when >= 0
def rec(tr, te):
    c = tr.T.astype(float) @ tr; n = np.sqrt(np.maximum(np.diag(c), 1)); s = c / np.outer(n, n) * c / (c + 10); np.fill_diagonal(s, 0); o = []
    for v in (np.tile(tr.sum(0), (U, 1)), np.tile((tr & (when >= 60) & (when < 80)).sum(0), (U, 1)), tr @ s): t = np.argsort(-np.where(tr, -np.inf, v), 1, kind="stable")[:, :5]; m = te.sum(1); u = m > 0; o.append((np.take_along_axis(te, t, 1).sum(1)[u] / m[u]).mean())
    return o
h = rng.random((U, I)) < .2; A, B = rec(b & ~h, b & h), rec(b & (when < 80), b & (when >= 80)); fig, ax = plt.subplots(1, 2, figsize=(6.2, 3), sharex=True, sharey=True); N = ["popular,\nall days", "popular,\nrecent", "similar\nitems"]
for x, v, t in zip(ax, (A, B), ("random split", "split by time")):
    x.barh(N, v, color=["#1F8A4F" if i == int(np.argmax(v)) else "#B9BDC7" for i in range(3)]); x.set_title(t, fontsize=11); x.set_xlabel("recall at 5", fontsize=11); x.set_xlim(0, .45); x.tick_params(labelsize=10); x.invert_yaxis() if x is ax[0] else None
    for i, z in enumerate(v): x.text(z + .01, i, f"{z:.2f}", va="center", fontsize=10.5)
fig.tight_layout()
```

**Is the difference real?** Every user gives one number for each method. Compare them **per user**: take the difference, its mean and its standard error (Data Science lesson 7).

```python
import numpy as np
rng = np.random.default_rng(1)
kind, n = np.arange(120) % 6, 800
wish = np.log(rng.dirichlet(np.full(6, 0.3), n)[:, kind] + 1e-9) + rng.normal(0, 1, 120)
order = np.argsort(-(wish + rng.gumbel(size=wish.shape)), axis=1)
past, later = np.zeros((n, 120)), np.zeros((n, 120))
np.put_along_axis(past, order[:, :8], 1, axis=1)
np.put_along_axis(later, order[:, 8:12], 1, axis=1)
value = 1 / np.log2(np.arange(2, 7))
def ndcg(score):                                       # one NDCG at 5 for each customer
    top = np.argsort(-np.where(past == 1, -np.inf, score), axis=1, kind="stable")[:, :5]
    return np.take_along_axis(later, top, axis=1) @ value / value[:4].sum()
both = past.T @ past
size = np.sqrt(np.diag(both))
sim = both / np.outer(size, size) * both / (both + 10)
np.fill_diagonal(sim, 0)
model, popular = ndcg(past @ sim), ndcg(np.tile(past.sum(axis=0), (n, 1)))
for m in [20, 800]:
    d = model[:m] - popular[:m]
    print(f"{m:3} customers: model {model[:m].mean():.3f}, popular {popular[:m].mean():.3f},"
          f" difference {d.mean():.3f} +/- {2 * d.std(ddof=1) / m ** 0.5:.3f}")
```

With 800 customers the difference of 0.170 is about ten times its margin of two standard errors. With 20 customers the margin is almost five times wider: the true difference could be 0.12 or 0.27.

In practice, take k from the screen, and look at groups too, such as new users.

?check | A new method has an NDCG of 0.212, popularity 0.205. The mean difference per user is 0.007, and two standard errors are 0.011. What do you say? | The new method is better | Popularity is better | The gain is within the noise of this test | Both methods are useless, as an NDCG must be near 1 | 2 | The difference could easily be 0 or below. Keep the simple method, or test with more users.

!key Copy the real use | Train on the past and test on the future. Measure the first k places per user, with NDCG if the place matters. Report the difference from popularity with its uncertainty.

---
drill | rank

=== real | When real people use it
**The cold start.** A new user has an empty row, and a new item has an empty column.

!def Cold start | The situation in which a recommender has no or almost no feedback for a user or an item, so that methods based on past behaviour cannot make a personal prediction.

| New ... | What you can do |
|---|---|
| user | popular items; ask for two or three interests at the start; use what they do in the first minutes |
| item | use facts about it (**content features**): subject, author, price, text; show it to some users on purpose |
| whole system | experts choose the first lists; collect feedback |

A training site has 60 old courses and 12 new ones. Each course has some of 8 subjects. Build a **profile** of a student: the mean of the subjects of the courses taken. Then compare the new courses with it.

```python
import numpy as np
rng = np.random.default_rng(7)
subjects = (rng.random((72, 8)) < 0.25).astype(float)      # 72 courses, 8 subjects, 1 = covered
subjects[np.arange(72), rng.integers(0, 8, 72)] = 1        # at least one subject each
interest = rng.normal(0, 1.2, (400, 8))                    # hidden wishes of 400 students
wish = interest @ subjects.T + rng.gumbel(size=(400, 72))
taken = np.argsort(-wish[:, :60], axis=1)[:, :6]           # six old courses each
later = np.argsort(-wish[:, 60:], axis=1)[:, :2]           # two new courses taken later
profile = subjects[taken].mean(axis=1)                     # share of courses with each subject
new = subjects[60:]
size = np.sqrt((profile ** 2).sum(axis=1))[:, None] * np.sqrt((new ** 2).sum(axis=1))
for name, score in [("random order", rng.random((400, 12))),
                    ("content profile", profile @ new.T / size)]:
    top = np.argsort(-score, axis=1)[:, :3]
    hits = (top[:, :, None] == later[:, None, :]).any(axis=2).sum(axis=1)
    print(f"{name:16} recall at 3 of 12 new courses: {(hits / 2).mean():.2f}")
```

Nobody has taken the new courses yet, so popularity and similar items cannot order them. The profile finds 49% of the later choices, against 25% by chance.

!def Content-based recommendation | A method that compares the features of an item with a profile built from the features of the items a user chose before. It needs no feedback from other users.

Its weakness: it offers more of the same. **Hybrid** systems mix content, neighbours and popularity.

?check | A shop adds 50 products today. Which method can place them in personal lists at once? | Similar items based on purchases | Matrix factorisation of past purchases | A list of best-sellers | A comparison of product features with each customer's profile | 3 | The other three need purchases of the new products. Features are known from the first day.

---
**Feedback loops.** People can click only on what they see, and the clicks become the next training data.

Take 50 **equally good** films: 5% of the people who see one start it. Each day a site shows ten films to 100 people. One version always shows the ten most started films. The other keeps two places for a random choice.

```python
import numpy as np
for name in ["always the top 10", "8 top + 2 random"]:
    rng = np.random.default_rng(0)
    starts = np.zeros(50)
    for day in range(200):
        shown = np.argsort(-(starts + rng.random(50)))[:10]    # ties are broken by chance
        if name != "always the top 10":
            shown[8:] = rng.choice(np.setdiff1d(np.arange(50), shown[:8]), 2, replace=False)
        starts[shown] += rng.binomial(100, 0.05, 10)
    top = np.sort(starts)[::-1]
    print(f"{name:18} share of the top 10: {top[:10].sum() / top.sum():4.0%}"
          f"   films with at least one start: {(starts > 0).sum()} of 50")
```

```figure Fifty equally good films: the early leaders keep the screen
fig, ax = plt.subplots(figsize=(6, 3.3))
for mix, c, t, y in [(0, "#B42318", "always the top 10", 93), (2, "#2F5BD3", "2 of 10 places by chance", 69)]:
    rng = np.random.default_rng(0); s = np.zeros(50); L = []
    for d in range(200):
        z = np.argsort(-(s + rng.random(50)))[:10]
        if mix: z[8:] = rng.choice(np.setdiff1d(np.arange(50), z[:8]), 2, replace=False)
        s[z] += rng.binomial(100, .05, 10); L.append(np.sort(s)[::-1][:10].sum() / s.sum() * 100)
    ax.plot(range(1, 201), L, color=c, lw=2.3); ax.text(196, y, t, color=c, fontsize=10.5, ha="right")
ax.axhline(20, color="#8A92A6", ls=":", lw=1.4); ax.text(196, 23, "fair share of any ten films: 20%", fontsize=10.5, color="#5b6272", ha="right"); ax.set_ylim(0, 106); ax.set_xlabel("day", fontsize=11); ax.set_ylabel("starts of the ten leading films (%)", fontsize=11)
```

In the first version, ten films take **all** starts for ever, although they are no better than the others. Two random places let every film collect some data, but ten films still have 82%.

!def Feedback loop | A situation in which the output of a system changes the data from which the system learns next.

!def Popularity bias | The tendency of a recommender to show popular items more often than users' own tastes would justify, so that they become still more popular. (Here "bias" means an unfair advantage.)

Watch it with **coverage**: the share of all items that appear in at least one user's list. (In lesson 15 the same word meant the share of real values inside an interval.) In the first program it was 11 of 120 products for the best-sellers and 80 of 120 for the personal lists. Save also *what was shown and at which place*, not only the clicks.

?check | A film gets few starts, but the site has never shown it on the first page. What follows? | People dislike it | We cannot judge it yet | It should be removed from the catalogue | It must be of average quality | 1 | Few people could start it. Show it and compare starts per view.

---
**Variety.** Five nearly equal shoes are a poor list, even if each one scores high. Build the list step by step, with a price for repeating:

!formula Score with variety | value(i) = score(i) − w × max sim(i, j), where the maximum runs over the items j that are already in the list, and w ≥ 0 is the price of repeating. For the first place, the value is the score.

```anim A list of three with a price for repeating
n = ["shoe A", "shoe B", "shoe C", "socks"]; s = np.array([.90, .85, .80, .55]); d = lambda c, v: pd.DataFrame([v], columns=n, index=[c])
F("Four candidates with their scores. Without variety, the list is shoe A, B, C.", T("w = 0.5"), P("score", d("score", s)))
F("The best score comes first: shoe A.", T("place 1"), P("score", d("score", s), mark=[(0, 0)]))
F("How similar are the others to shoe A?", T("sim with shoe A"), P("similarity", d("sim", ["", .9, .7, .1]), hl=[(0, 1), (0, 2), (0, 3)]))
F("Take away half of the similarity. The socks win place 2.", T("0.85 - 0.45,  0.80 - 0.35,  0.55 - 0.05"), P("value", d("value", ["", .40, .45, .50]), mark=[(0, 3)]))
F("Shoes are hardly similar to socks, so shoe A still sets the price. Place 3 goes to shoe C.", T("max over the list"), P("value", d("value", ["", .40, .45, ""]), mark=[(0, 2)]))
F("The list: shoe A, socks, shoe C. Shoe B was too close to shoe A.", T("final list"), P("list", np.array(["shoe A", "socks", "shoe C"]), mark=np.ones(3, bool)))
```

```python
import numpy as np
def varied(score, sim, k, w):
    chosen = [int(np.argmax(score))]
    while len(chosen) < k:
        value = score - w * sim[:, chosen].max(axis=1)
        value[chosen] = -np.inf                            # nothing twice
        chosen.append(int(np.argmax(value)))
    return chosen
rng = np.random.default_rng(1)
kind = np.arange(120) % 6
wish = np.log(rng.dirichlet(np.full(6, 0.3), 800)[:, kind] + 1e-9) + rng.normal(0, 1, 120)
order = np.argsort(-(wish + rng.gumbel(size=wish.shape)), axis=1)
past = np.zeros((800, 120))
np.put_along_axis(past, order[:, :8], 1, axis=1)
size = np.sqrt((past ** 2).sum(axis=0))
sim = past.T @ past / np.outer(size, size)
np.fill_diagonal(sim, 0)
score = np.where(past == 1, -np.inf, past @ sim)
for w in [0, 1, 3]:
    lists = [varied(score[u], sim, 5, w) for u in range(800)]
    hits = np.mean([len(set(l) & set(order[u, 8:12])) for u, l in enumerate(lists)]) / 5
    print(f"w = {w}: right {hits:.1%}, kinds of product in a list"
          f" {np.mean([len(set(kind[l])) for l in lists]):.2f}")
```

The lists hold more kinds of product. In this test that costs few hits at first: with w = 1 the share hardly moves, from 25.3% to 25.0%, and with w = 3 it falls to 22.0%. Whether people are happier and come back is a question that old data cannot answer.

!real Health information | A health site can limit how many articles on the same worry stand in one list, and leave some subjects out of personal lists completely. Doctors and patients should help to set such rules.

?check | With w = 0.5, item X has a score of 0.8 and a similarity of 0.6 to an item in the list. Item Y has 0.6 and 0.1. Which comes next? | Item Y, 0.55 against 0.50 | Item X, 0.80 against 0.60 | Both have the same value | Item X, because a score always counts more than a similarity | 0 | X: 0.8 − 0.5 × 0.6 = 0.50. Y: 0.6 − 0.5 × 0.1 = 0.55.

---
**Learning while showing.** A **bandit** is a method that shows mostly the items that have worked best so far, and sometimes uncertain ones, to learn about them. The two random places above were a simple form.

**The A/B test.** Old data shows what people did under the *old* list. Only an experiment shows what the new list changes (Data Science lessons 7 and 20):

- Give each **user**, not each visit, one of the two versions by chance.
- Fix one main measure before you start, such as purchases per user in four weeks, and some limits: returns, complaints, people who leave.
- Run whole weeks. New things attract clicks at first. Clicks alone are a weak goal.

**Privacy.** A list of loans or purchases looks harmless without a name. How many loans must someone know to find you in it?

```python
import numpy as np
rng = np.random.default_rng(8)
n_readers, n_books = 5000, 400
popular = np.log(1 / np.arange(1, n_books + 1) ** 0.7)
order = np.argsort(-(popular + rng.gumbel(size=(n_readers, n_books))), axis=1)[:, :20]
loans = np.zeros((n_readers, n_books), bool)
np.put_along_axis(loans, order, True, axis=1)              # 20 loans each, no names
for known in [1, 2, 3, 4]:
    alone = 0
    for u in range(500):                                   # someone knows a few loans of reader u
        few = rng.choice(np.flatnonzero(loans[u]), known, replace=False)
        alone += loans[:, few].all(axis=1).sum() == 1
    print(f"{known} known loans: only one reader fits in {alone / 500:4.0%} of cases")
```

With four known loans, 74% of the readers can be found among 5,000, and then all their other loans are open. It has happened with real film ratings: researchers matched "anonymous" records with public reviews (see the sources).

So collect only what you need and delete old records. Let people see, correct and switch off their profile. Keep health, religion and similar subjects out of it, also when the model could *guess* them. Laws differ between countries, so ask an expert.

?check | A library removes the names and publishes all loans for research. Is this safe? | Yes, without names nobody can be found | Yes, if the table has more than 5,000 rows | No, a few known loans can point to one person | No, because loans contain the prices of the books | 2 | A combination of a few items is often unique.

!key The list changes the world that it learns from | Plan for new users and items. Keep some places for learning. Watch coverage and variety. Prove the value with a randomised test, and collect as little as possible about people.

---
drill | real

=== mistakes | Mistakes to watch for
- **Writing 0 into the gaps of star ratings.** Unknown is not "hated it".
- **No popularity baseline, or an old one.** Count recent weeks, and remove what the user already has.
- **Trusting similarities from two common users.** Shrink them.
- **Choosing a model by RMSE when users see a list.** Measure the first k places.
- **A random split.** Choose a date, train before it, test after it.
- **Showing what the user already owns.** A second washing machine is a poor idea; for milk it may be right.
- **Calling a test on old data a proof.** Run an A/B test.

=== summary | Summary
| Idea | Remember |
|---|---|
| sparsity | 1 − known cells / (users × items) |
| implicit feedback | no action does not mean dislike |
| damped mean | (n × m + s × μ) / (n + s) |
| cosine, 0/1 data | users of both / √(users of a × users of b) |
| shrinking | sim × n / (n + s) |
| matrix factorisation | μ + b_u + b_i + p · q, known cells only |
| one step | p ← p + η × (e × q − λ × p) |
| precision, recall at k | hits / k, hits / m, mean over users |
| NDCG | Σ rel / log₂(place + 1), divided by the best possible |
| split | by time |
| cold start | content features, popularity, a few questions |
| variety | score − w × largest similarity to the list |

**Interview questions.** *How do you start a recommender project?* I set a popularity baseline on recent data, split by time, and measure the first k places. Then I try similar items. *What is collaborative filtering?* It uses the behaviour of many users to predict for one, without facts about the items. *Why not RMSE?* It ignores the order and the items without ratings, and users see only the top. *How do you treat a new item?* I use its features and show it to some users to collect feedback. *What is a feedback loop?* The system learns from clicks on what it chose to show, so early leaders keep their place. *Better on old data, but no gain in the A/B test. Why?* The data was made under the old list, or people would have bought the items anyway.

---
**Exam practice.** Write first, then open the model answer.

?write | 60 customers bought item A, 15 bought item B and 12 bought both. Calculate the cosine similarity, and the shrunk similarity with strength 8. (short) | Cosine = 12 / √(60 × 15) = 12 / 30 = 0.40. Shrunk: 0.40 × 12 / (12 + 8) = 0.24.

?write | Name the three parts of the baseline μ + b_u + b_i, and explain why "bias" here is not the bias of the bias-variance decomposition. (short) | μ is the mean of all ratings, b_u the usual distance of user u from it, and b_i the usual distance of item i. They are learned numbers for one user or item. In the bias-variance decomposition, bias is the error of the average prediction over many training sets.

?write | A list of 4 has hits at places 2 and 4. The user has 2 relevant items. Calculate precision at 4, recall at 4, average precision and NDCG at 4. (short) | Precision 2 / 4 = 0.5. Recall 2 / 2 = 1. AP = (1/2 + 2/4) / 2 = 0.5. DCG = 1 / log₂3 + 1 / log₂5 = 0.631 + 0.431 = 1.062. IDCG = 1 + 0.631 = 1.631. NDCG = 1.062 / 1.631 = 0.651.

?write | Why does writing 0 into the gaps of a table with stars harm a model? (short) | A gap means that nothing is known. A 0 is a rating below the worst one. Most cells are gaps, so all predictions are pulled towards 0. The loss should use the known cells only.

?write | Describe matrix factorisation with stochastic gradient descent: the prediction, the loss, one step, and how you choose the settings. (long) | Prediction: μ + b_u + b_i + p_u · q_i, with k factors for each user and item. Loss: the sum of squared errors over the known ratings plus λ times the squares of all offsets and factors. Start with small random factors, because zeros would never move. For each rating, in random order, calculate e = r − r̂. Then change p by η × (e × q − λ × p) and q by η × (e × p − λ × q), using the old values, and each offset b by η × (e − λ × b). Repeat for many rounds. Choose k, λ, η and the number of rounds on later validation data, with a measure of the list such as NDCG. Compare with popularity, and use the test data once.

?write | A shop wants to replace its list of best-sellers. Plan the study, from the data to the decision. (long) | Data: purchases with customer, product and date. Split: train before a date, choose settings on the weeks after it, and test once on the last weeks. Baseline: recent best-sellers without what the customer already has. Models: similar items with shrinking, then matrix factorisation. New customers get best-sellers; new products are placed by their features. Measures: NDCG and recall at k, where k is the number of places on the screen, per customer; the difference from the baseline with its standard error; coverage and variety. If the gain is clear, run an A/B test with customers assigned at random for whole weeks. The main measure is purchases per customer, with returns as a limit. Afterwards: keep some places for learning, and store as little personal data as possible.

---
**Sources and further reading.** The data and examples are our own.

- Yehuda Koren, Robert Bell and Chris Volinsky, *Matrix Factorization Techniques for Recommender Systems*, IEEE Computer, volume 42, issue 8, August 2009, pages 30 to 37 (DOI 10.1109/MC.2009.263; ask your library for access). Offsets, the loss with its penalty, the gradient steps and alternating least squares.
- *Dive into Deep Learning*, section on matrix factorisation: [d2l.ai](https://d2l.ai/chapter_recommender-systems/mf.html), free to read. The same model with user and item biases, learned from known ratings only.
- Yifan Hu, Yehuda Koren and Chris Volinsky, *Collaborative Filtering for Implicit Feedback Datasets*, IEEE International Conference on Data Mining, 2008, pages 263 to 272 (DOI 10.1109/ICDM.2008.22): weights for purchases and clicks. [Open the paper](https://samuel-deng.github.io/math4ml_su24/project/Hu_et_al.pdf)
- Google, *Recommendation Systems* course: [developers.google.com](https://developers.google.com/machine-learning/recommendation/collaborative/basics), free. Explicit and implicit feedback.
- Evangelia Christakopoulou and others, *Scalability and Distribution of Collaborative Recommenders*, book chapter: [University of Minnesota](https://www-users.cs.umn.edu/~chri2951/chapter11.pdf). User-based and item-based predictions with centred ratings.
- scikit-learn developers, *ndcg_score*, reference: [scikit-learn.org](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.ndcg_score.html). What the function measures, and how it treats equal scores.
- Allison Chaney, Brandon Stewart and Barbara Engelhardt, *How Algorithmic Confounding in Recommendation Systems Increases Homogeneity and Decreases Utility*: [arxiv.org](https://arxiv.org/abs/1710.11214), free preprint. Simulated feedback loops.
- Arvind Narayanan and Vitaly Shmatikov, *How To Break Anonymity of the Netflix Prize Dataset*: [arxiv.org](https://arxiv.org/abs/cs/0610105), free preprint. Finding people in "anonymous" ratings.

**A paper to read now.** Maurizio Ferrari Dacrema, Paolo Cremonesi and Dietmar Jannach, *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches*, 2019: [arxiv.org](https://arxiv.org/abs/1907.06902). This is the free preprint of a paper with DOI 10.1145/3298689.3347058.

- **Why it matters:** the authors studied 18 published neural methods. They could repeat the results of only 7 with reasonable effort, and simple methods, such as nearest neighbours, often beat 6 of these. A weak or badly tuned baseline makes a new method look good.
- **Three words to know first:** *top-n recommendation* is the task of this lesson, a short ordered list. *Heuristic* is a simple rule that works well in practice. *Reproducible* means that others get the same result from the same data and code.
- **How to read it:** start with the list of baselines, and find the ones that you know now. Then compare the new method with the best simple one in one results table.

=== exam | Recommender systems exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: five books for each reader
A town library wants a short list of books for each reader. Write the functions that build the lists from past loans, and that say honestly whether they beat the list of popular books. Use pandas and NumPy. `loans` is a DataFrame with the columns `reader`, `book` and `day` (a whole number). It is raw: a reader may borrow the same book several times, and values may be missing. Names of readers and books are text.

1. `split_time(loans, day)`: return `past` and `truth`. First drop every row with a missing value. `past` is a DataFrame of the loans **before** `day`. `truth` is a dictionary for the loans from `day` on: from each reader to the sorted list of different books that this reader had **not** borrowed in `past`. Only readers who have at least one loan in `past` and at least one such new book are in `truth`. If there are no loans before `day`, or none from `day` on, raise a `ValueError`. Do not change `loans`.
2. `popular(past, since=None)`: a list of all books in `past`. The book with the most **different** readers comes first; for equal numbers, use alphabetical order. If `since` is given, use only the loans from this day on: this is the list of the last weeks.
3. `similar_books(past, shrink)`: a DataFrame with the books, in alphabetical order, as rows and as columns. Each cell is the cosine similarity of the two books (did a reader borrow it, 0 or 1), multiplied by n / (n + shrink), where n is the number of readers who borrowed both. The diagonal is 0. `shrink` is 0 or more, and with n = 0 the value is 0, also when `shrink` is 0.
4. `recommend(past, sim, reader, k)`: a list of at most `k` books that this reader has not borrowed. The score of a book is the sum of its similarities to the reader's different books. Take only scores above 0, largest first; compare scores rounded to 9 decimals, and for equal scores follow the order of `popular(past)`. If there are fewer than `k` such books, fill up with the other books in the order of `popular(past)`. A new reader gets the popular list.
5. `evaluate(lists, truth, k)`: `lists` is a dictionary from reader to list. Look only at the first `k` books of each list and only at the readers in `truth`; a reader without a list has no hits. Return a dictionary: `"each"` is the list of the NDCG at k of the readers, in alphabetical order of the readers, not rounded; `"ndcg"` is its mean and `"recall"` the mean recall at k, both rounded to 4; `"books"` is the number of different books among all these first `k` places. The IDCG uses min(m, k) hits, where m is the number of true books of the reader. `truth` is never empty.
6. `verdict(model, simple)`: one sentence from two such results for the same readers. Take the difference of the `"each"` values per reader (model minus simple), its mean `d`, and its standard error: the standard deviation with n − 1, divided by √n. Use the first rule that is true, and write numbers with 3 decimals:
   `"Too few readers to decide: 12."` if there are fewer than 30 readers;
   `"Keep the popular list: the model is not better."` if `d` is 0 or below;
   `"Keep the popular list: a gain of 0.012 is within the noise."` if `d` is not above 2 standard errors;
   otherwise `"Test the model with readers: NDCG 0.312 against 0.250."`, with the two `"ndcg"` values.

One comparison proves little, and the simple list must be a strong one. Compare your model with **two** lists: `popular(past)`, and the last weeks, for example `popular(past, since=day - 20)`. Leave out the books that the reader already has. Recommend the model only if `verdict` says "Test the model" against both. In the shop with new products from this lesson, a model like this beats the first list and loses clearly to the second.

Choose `shrink` with an earlier `day`, and use the last period only once. Calculate `popular(past)` once if you have many readers.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | librarylist
