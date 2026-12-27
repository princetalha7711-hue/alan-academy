=== why | Three rules, no mistakes, and one good choice
A factory fills glass bottles. A cracked bottle must not leave the building. Two sensors look at each bottle: one measures the echo of a small tap, the other measures the weight. A worker marks 20 bottles by hand as sound or cracked.

Three engineers each write a rule. All use both sensors: they add up number × echo + number × weight, and call a bottle cracked when the sum is above a limit. Only their numbers differ. **All three rules sort the 20 bottles without a single mistake.** Which one should run the line?

```python
import numpy as np
rng = np.random.default_rng(0)
def bottles(n):
    y = np.repeat([-1, 1], n // 2)                    # -1 = sound, +1 = cracked
    centre = np.where(y == 1, 2, -2)[:, None] * np.array([1, 0.9])
    return (rng.normal(0, 1, (n, 2)) + centre).round(2), y

X, y = bottles(20)                                    # the 20 bottles checked by hand
new, truth = bottles(4000)                            # bottles made later
for name, w in [("Ana", [0.98, -0.17]), ("Ben", [0.17, 0.98]), ("Chen", [0.77, 0.64])]:
    s = X @ np.array(w) / np.linalg.norm(w)
    low, high = s[y == -1].max(), s[y == 1].min()     # last sound, first cracked
    cut = (low + high) / 2
    said = np.where(new @ np.array(w) / np.linalg.norm(w) > cut, 1, -1)
    print(f"{name:5} errors on the 20: {(np.where(s > cut, 1, -1) != y).sum()}"
          f"   gap: {high - low:.2f}   errors on 4,000 new: {(said != truth).mean():.1%}")
```

The rules looked equal on 20 bottles. On 4,000 new ones, Ana's rule is wrong for **5.0%** and Ben's for **1.8%**, but Chen's for only **0.3%**.

The column `gap` is the empty space between the last sound bottle and the first cracked one. Chen's rule has the widest gap. New bottles are never exactly like the old ones. A rule with much empty space on both sides survives small differences; a rule that passes close to the known bottles does not.

This idea is the whole of this lesson: **among all the rules that work, choose the one with the most space around it.** A model that does this is a **support vector machine**, or SVM.

The data in this lesson is invented.

!def Support vector machine (SVM) | A supervised learning method that separates two classes with the linear boundary that has the largest margin, that is, the largest distance to the nearest training cases. With a kernel, the boundary is linear in an expanded space and can be curved in the original columns.

?check | Three rules make no mistakes on 20 bottles. Why is Chen's rule the best choice? | It leaves the most space between the two classes | It was written by the best engineer | It was the only one with no mistakes on the 20 bottles | It uses more sensors than the others | 0 | All three were perfect on the 20 bottles. The space around the boundary is what protects a rule against small differences in new cases.

=== margin | The widest street
A laundry has six machines. For each one we know the vibration and the heat, both in simple units above normal. Three are healthy and three are failing. The two classes are always written as **−1** and **+1**.

As in lesson 3, a straight boundary comes from a **score**: a weight for each column, plus a constant b.

score = w₁ × vibration + w₂ × heat + b

A positive score says +1, a negative score says −1, and the boundary is where the score is 0. To get the real **distance** from a point to the boundary, divide by the length of w:

!formula Distance to the boundary | distance = (size of the score) / ‖w‖, with score = w · x + b. Here x is the row of the case, w the weights, b the constant, w · x the sum of each weight times its value, and ‖w‖ = √(w₁² + w₂² + ...) the length of w.

```anim From a score to a distance
F("One machine: vibration 4, heat 5. The rule has weights 3 and 4, and b = −19.5.", T("w = [3, 4];  b = -19.5"), P("machine", [4, 5]), P("w", [3, 4]))
F("Multiply each value by its weight and add: 12 + 20 = 32.", T("4 * 3 + 5 * 4"), P("products", [12, 20], hl=[(0, 0), (0, 1)]), O("→"), P("sum", 32, hl=True))
F("Add b. The score is positive, so the rule says +1: failing.", T("32 - 19.5"), P("score", 12.5, hl=True))
F("The length of w: square, add, take the root.", T("sqrt(3**2 + 4**2)"), P("squares", [9, 16]), O("→"), P("length", 5, hl=True))
F("Divide. The machine is 2.5 units from the boundary.", T("12.5 / 5"), P("distance", 2.5, mark=True))
```

!def Score (decision function) | The function f(x) = w · x + b, where w is the vector of weights and b is the constant. The predicted class is the sign of f(x), and the signed distance from x to the boundary is f(x) / ‖w‖.

?check | A rule has w = (3, 4). A machine has score −10. What does that mean? | It is class +1, 10 units from the boundary | It is class −1, 10 units from the boundary, as the score is the distance | It is class −1, 2 units from the boundary | It is class +1, 2 units from the boundary | 2 | The sign is negative, so the class is −1. The length of w is 5, and 10 / 5 = 2.

---
Many lines separate these six machines. Picture each line as the middle of a **street** with no machine in it. The width of the street is the distance between its two edges. We want the widest street.

To search by hand, pick a direction and measure how far along it each machine lies. The street is the gap between the last healthy machine and the first failing one.

```python
import numpy as np
X = np.array([[1, 1], [2, 0], [0, 1], [4, 5], [3, 6], [6, 4]])
y = np.array([-1, -1, -1, 1, 1, 1])
best = (0, None)
for degrees in range(0, 91):
    a = np.radians(degrees)
    u = np.array([np.cos(a), np.sin(a)])              # a direction of length 1
    p = X @ u                                         # how far along it each machine lies
    width = p[y == 1].min() - p[y == -1].max()
    if degrees in (0, 45, 90): print(f"{degrees:2} degrees: width {width:.2f}")
    if width > best[0]: best = (width, degrees)
print(f"widest: {best[0]:.2f} at {best[1]} degrees")
```

The widest street has width 5, and it points at about 53 degrees. The weights (3, 4) point the same way.

```anim Trying four directions
pos = np.array([[4, 5], [3, 6], [6, 4]]); neg = np.array([[1, 1], [2, 0], [0, 1]])
F("Six machines. Columns: vibration and heat.", P("healthy", neg), P("failing", pos))
F("Direction 'vibration only'. The last healthy machine is at 2, the first failing one at 3. Width 1.", T("u = [1, 0]"), P("healthy", neg[:, :1], hl=neg[:, :1] == 2), P("failing", pos[:, :1], hl=pos[:, :1] == 3), O("→"), P("width", 1))
F("Direction 'heat only'. From 1 to 4: width 3.", T("u = [0, 1]"), P("healthy", neg[:, 1:], hl=neg[:, 1:] == 1), P("failing", pos[:, 1:], hl=pos[:, 1:] == 4), O("→"), P("width", 3))
a = (neg @ [.6, .8]).round(1)[:, None]; b = (pos @ [.6, .8]).round(1)[:, None]
F("Mix them: 0.6 × vibration + 0.8 × heat. From 1.4 to 6.4: width 5.", T("u = [0.6, 0.8]"), P("healthy", a, hl=a == a.max()), P("failing", b, hl=b == b.min()), O("→"), P("width", 5, mark=True))
F("No other direction gives more. The boundary runs through the middle of this gap, at 3.9.", T("(1.4 + 6.4) / 2"), P("boundary at", 3.9, mark=True))
```

!def Margin | The smallest distance between the decision boundary and any training case. The street between the two classes is twice as wide as the margin: from one edge to the other.

?check | Along one direction, healthy machines lie at 2, 5 and 6, and failing ones at 9, 11 and 15. How wide is the street? | 13 | 3 | 9 | 7.5, which is the point halfway between the two groups | 1 | The gap runs from the last healthy machine, 6, to the first failing one, 9. The point 7.5 is where the boundary goes, not the width.

---
```figure Both lines are correct, but only one has space around it
X = np.array([[1, 1], [2, 0], [0, 1], [4, 5], [3, 6], [6, 4]]); y = np.array([-1, -1, -1, 1, 1, 1]); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True); g = np.array([-2, 9.])
for a, (w, s), t, c in zip(ax, [((1, 0), 1), ((.6, .8), 5)], ["Vibration only: width 1", "Both columns: width 5"], ["#8A92A6", "#2F5BD3"]):
    p = X @ np.array(w); lo, hi = p[y < 0].max(), p[y > 0].min()
    if w[1] == 0: a.axvspan(lo, hi, color="#EAF0FF"); a.axvline((lo + hi) / 2, color=c, lw=2)
    else:
        f = lambda k: (k - w[0] * g) / w[1]; a.fill_between(g, f(lo), f(hi), color="#EAF0FF"); a.plot(g, f((lo + hi) / 2), color=c, lw=2)
        a.scatter([1, 4], [1, 5], s=170, facecolors="none", edgecolors="#16171B", lw=1.3, zorder=4); a.text(7.9, 6.7, "circled:\nsupport vectors", fontsize=9, ha="right", va="center")
    a.scatter(*X[y < 0].T, color="#1F8A4F", s=36, zorder=3, label="healthy"); a.scatter(*X[y > 0].T, color="#B42318", s=40, marker="s", zorder=3, label="failing")
    a.set_xlim(-1, 8); a.set_ylim(-1, 7.6); a.set_aspect("equal"); a.set_title(t, fontsize=10.5); a.set_xlabel("vibration", fontsize=9.5)
ax[0].set_ylabel("heat", fontsize=9.5); ax[0].legend(fontsize=8.5, frameon=False, loc="lower right")
```

Notice the empty space: the left line passes close to two machines, the right one is far from all six.

How do we turn "the widest street" into something a computer can solve? The same line can be written in many ways: 3v + 4h − 19.5 = 0 and 6v + 8h − 39 = 0 are the same boundary. So we are free to choose the scale. We choose it so that the **edges of the street have scores −1 and +1**.

Then the width follows from the distance formula. From score −1 to score +1 is a step of 2, so:

!formula Width of the street | width = 2 / ‖w‖, when the edges have scores −1 and +1. ‖w‖ is the length of the weight vector.

**A wide street means small weights.** The SVM problem in one sentence: make ‖w‖ as small as possible, while every case has the right sign and a score of at least 1 in size. In short: y × score ≥ 1.

Lesson 6 used small weights as a penalty against overfitting. Here the same penalty has a picture: the width of the street.

?check | Two rules both keep every case at y × score ≥ 1. Rule A has ‖w‖ = 0.5 and rule B has ‖w‖ = 2. Which street is wider? | B, with width 4 | They are equal | B, with width 1 | A, with width 4 | 3 | The width is 2 / ‖w‖. For A that is 4 and for B it is 1. Smaller weights give a wider street.

---
Now let scikit-learn solve the same problem. The class is `SVC`. The next topic explains the setting `C`; a huge value means "nobody may stand in the street".

```python
import numpy as np
from sklearn.svm import SVC
X = np.array([[1, 1], [2, 0], [0, 1], [4, 5], [3, 6], [6, 4]])
y = np.array([-1, -1, -1, 1, 1, 1])
m = SVC(kernel="linear", C=1e6).fit(X, y)             # a huge C: no point may enter the street
w, b = m.coef_[0], m.intercept_[0]
print("w:", w.round(3), " b:", b.round(3), " width:", (2 / np.linalg.norm(w)).round(3))
print("support vectors:", m.support_vectors_.tolist())
print("y * score:", (y * (X @ w + b)).round(2))
two = SVC(kernel="linear", C=1e6).fit(X[m.support_], y[m.support_])
print("trained on the two alone:", two.coef_[0].round(3), two.intercept_.round(3))
```

The weights are 0.24 and 0.32. They point in the same direction as 3 and 4, and the width is 5, as in our search by hand.

Only two machines have a y × score of exactly 1: they stand on the edges of the street. They are the **support vectors**. Training again with only these two gives the same model. The other four could move or disappear, and nothing would change as long as they stay outside the street.

This is very different from logistic regression, where every case pulls on the boundary a little. An SVM asks only the difficult cases.

!def Support vector | A training case with y × score ≤ 1 in the final model: it lies on the edge of the street, inside it, or on the wrong side. The boundary depends only on these cases.

?check | You delete a healthy machine that lies far from the street and train again. What happens to the boundary? | It moves towards the deleted machine | Nothing, because that machine was not a support vector | It moves away from the deleted machine | The training fails | 1 | Cases outside the street have no say. Only support vectors hold the boundary.

!key The widest street | An SVM chooses the boundary with the largest distance to the nearest cases. With edges at −1 and +1, the width is 2 / ‖w‖, so a wide street means small weights. Only the support vectors hold it in place.

---
drill | margin

=== soft | When the classes overlap
Real data is rarely so clean. A seventh machine arrives at (3, 4). It is healthy, but it stands close to a failing one at (4, 5).

```python
import numpy as np
from sklearn.svm import SVC
X = np.array([[1, 1], [2, 0], [0, 1], [4, 5], [3, 6], [6, 4], [3, 4]])   # one more machine
y = np.array([-1, -1, -1, 1, 1, 1, -1])                                   # healthy, but hot
for C in [1e6, 0.1]:
    m = SVC(kernel="linear", C=C).fit(X, y)
    w = m.coef_[0]
    print(f"C={C:<9g} width {2 / np.linalg.norm(w):.2f}   wrong on: {X[m.predict(X) != y].tolist()}")
```

With a huge C the model obeys the new machine, and the street shrinks from 5 to 1.41. **One unusual case has changed the whole rule.** If the classes really overlap, no straight street without mistakes exists at all.

The second model accepts one mistake and keeps a street of width 5.27. If the new machine is unusual, that is the better rule for the next hundred. This is a **soft margin**: cases may stand in the street, or even on the wrong side, but each one costs something.

```figure One unusual machine: obey it, or accept one mistake?
from sklearn.svm import SVC
X = np.array([[1, 1], [2, 0], [0, 1], [4, 5], [3, 6], [6, 4], [3, 4]]); y = np.array([-1, -1, -1, 1, 1, 1, -1]); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True); g = np.array([-2, 9.])
for a, C, t in zip(ax, [1e6, .1], ["Huge C: no mistakes, width 1.4", "C = 0.1: one mistake, width 5.3"]):
    m = SVC(kernel="linear", C=C).fit(X, y); w, b = m.coef_[0], m.intercept_[0]; f = lambda k: (k - b - w[0] * g) / w[1]
    a.fill_between(g, f(-1), f(1), color="#EAF0FF"); a.plot(g, f(0), color="#2F5BD3", lw=2)
    a.scatter(*X[y < 0].T, color="#1F8A4F", s=36, zorder=3, label="healthy"); a.scatter(*X[y > 0].T, color="#B42318", s=40, marker="s", zorder=3, label="failing")
    a.annotate("new machine", (2.85, 3.85), (-.7, 2.7), fontsize=9, arrowprops=dict(arrowstyle="-", color="#16171B", lw=.8), va="center"); a.set_xlim(-1, 8); a.set_ylim(-1, 7.6); a.set_aspect("equal"); a.set_title(t, fontsize=10.5); a.set_xlabel("vibration", fontsize=9.5)
ax[0].set_ylabel("heat", fontsize=9.5); ax[0].legend(fontsize=8.5, frameon=False, loc="lower right")
```

!real Machine checks in a laundry or a factory | Sensors measure vibration and heat all day. A team can use the distance to the boundary to plan its work: machines far on the healthy side wait, those near the boundary are inspected this week.

!def Soft margin | A form of the SVM that lets training cases stand inside the street or on the wrong side, and adds a cost for each one to the goal. It can be used when the classes overlap. The version that allows no case in the street is called the **hard margin**. It works only if a straight boundary can separate the classes without mistakes; such data is called **linearly separable**.

?check | Why can a model that makes one mistake on the training data be the better model? | Mistakes always make a model more careful | It has more support vectors | Its wide street can fit new cases better than a narrow street bent by one unusual case | A model without training mistakes is always wrong on new cases | 2 | The aim is to be right on new cases. Obeying one strange case can cost many errors later.

---
What does a case cost? The answer is the **hinge loss**:

hinge loss = max(0, 1 − y × score)

The product y × score is positive when the class is right:

| y × score | Where the case stands | Cost |
|---|---|---|
| 1 or more | outside the street, right side | 0 |
| between 0 and 1 | in the street, still right | between 0 and 1 |
| between −1 and 0 | in the street, wrong side | between 1 and 2 |
| below −1 | outside the street, wrong side | 2 or more, and it grows |

A case with y × score = 0.4 is classified correctly, but it still costs 0.6, because it stands in the street. The model wants to be right **with space to spare**.

!def Hinge loss | The loss max(0, 1 − y × score) for a case with label y = −1 or +1. It is zero when y × score is at least 1, and rises in a straight line below that value.

?check | A case has label −1 and score +0.5. What is its hinge loss? | 1.5 | 0.5 | 0, because small scores are free | −0.5 | 0 | y × score = −0.5, so the loss is 1 − (−0.5) = 1.5. The case is on the wrong side.

---
```figure Hinge loss is exactly zero for easy cases; log loss never is
z = np.linspace(-2.5, 3.5, 300); fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.axvspan(-1, 1, color="#EAF0FF"); ax.axvline(0, color="#8A92A6", lw=1, ls=":"); ax.plot(z, np.maximum(0, 1 - z), color="#2F5BD3", lw=2.4); ax.plot(z, np.log(1 + np.exp(-z)), color="#8A92A6", lw=2.4)
ax.text(1.12, 2.75, "blue: hinge loss (SVM)", color="#2F5BD3", fontsize=9.5); ax.text(1.12, 2.4, "grey: log loss (lesson 3)", color="#5F6779", fontsize=9.5); ax.text(0, 3.15, "in the street", ha="center", fontsize=9.5); ax.text(-.5, .12, "wrong side", ha="center", fontsize=8.5); ax.text(.42, .12, "right side", ha="center", fontsize=8.5); ax.text(2.3, 1.1, "outside, right side:\nhinge loss 0", ha="center", fontsize=9.5)
ax.set_ylim(-.08, 3.4); ax.set_xlim(-2.5, 3.5); ax.set_xlabel("y × score", fontsize=9.5); ax.set_ylabel("cost of one case", fontsize=9.5); ax.spines[["top", "right"]].set_visible(False)
```

The street goes from −1 to 1: a case can stand in it and still be on the wrong side. Notice the flat part of the blue line. Log loss (lesson 3) becomes small for an easy case, but never zero, so every case keeps a small influence. Hinge loss is exactly zero from the edge of the street on. That is why support vectors exist.

Now put the two wishes together. The SVM looks for the w and b with the smallest total of

!formula Goal of the soft-margin SVM | minimise ½ × ‖w‖² + C × Σ max(0, 1 − y × (w · x + b)). The sum Σ runs over all training cases, y is −1 or +1, and C > 0 is the price of the hinge losses.

The first part wants a wide street, the second few and small mistakes. **C is the price of a mistake.** You choose it; the model does not learn it.

A small C gives a wide street and many support vectors. A large C gives a narrow street that follows the training data.

!def C (SVM) | The positive constant that multiplies the sum of the hinge losses in the goal of an SVM. It sets the balance between a wide street (small C, strong regularisation) and few margin violations (large C, weak regularisation).

?check | Your SVM is almost perfect on training data and much worse on validation data. What do you try first? | A larger C | A smaller C | Remove all the support vectors from the data | More columns | 1 | The model follows the training data too closely. A smaller C makes mistakes cheaper and the street wider.

---
Here is that trade on harder data: 80 invented patients with 20 lab values, of which only two carry a signal. Choose C on **validation data**, never on the training score.

```python
import numpy as np
from sklearn.svm import SVC
rng = np.random.default_rng(4)
def patients(n):                                      # 20 lab values, only 2 carry a signal
    y = rng.choice([-1, 1], n)
    X = rng.normal(0, 1, (n, 20))
    X[:, :2] += y[:, None]
    return X, y
X, y = patients(80)
V, v = patients(1000)                                 # validation data
print(f"always the larger class: {max((v == 1).mean(), (v == -1).mean()):.3f}")
for C in [0.001, 0.01, 0.1, 1, 100]:
    m = SVC(kernel="linear", C=C).fit(X, y)
    width = 2 / np.linalg.norm(m.coef_)
    print(f"C={C:<6g} width {width:6.2f}  support vectors {len(m.support_):2}"
          f"  train {m.score(X, y):.3f}  validation {m.score(V, v):.3f}")
```

- **C = 0.001**: the model hardly learns. It is worse than always naming the larger class.
- **C = 0.01 and 0.1**: the best range, with **88.5%** and **87.4%** on new patients.
- **C = 100**: the training score climbs to 97.5%, but the validation score falls to 81%. The narrow street follows the noise in the other 18 columns.

The training column alone would choose the worst of the last four rows.

This is a teaching example, not medical advice. A model for real patients needs clinical review and a test on real data.

?check | Which values are sensible for a first search for C? | 1, 2, 3, 4, 5 | 0.01, 0.1, 1, 10, 100 | Only 1, since that is the value scikit-learn uses | 1.00, 1.01, 1.02 and on, until the training score stops rising | 1 | C works on a scale of factors. Steps of ten cover weak to strong regularisation with few fits.

!key Mistakes have a price | The hinge loss is zero outside the street and grows inside it. C is its price: a small C gives a wide, simple street, a large C follows the training data. Choose C on validation data.

---
drill | soft

=== train | Training by hand
To find the best w and b, use the small steps of lesson 2, with one new detail. The hinge loss has a corner at y × score = 1, and at a corner there is no single slope. There we use the slope of one side. This is called a **sub-gradient**.

For training it is handy to write the goal with the *average* loss:

λ/2 × ‖w‖² + average hinge loss

It is the same problem. λ (say "lambda") is the price of large weights, and C = 1 / (λ × n) for n rows. So a large λ is a small C.

The slope of a case is easy to state:

- **Outside the street, right side:** the loss is flat. The case does nothing.
- **In the street or on the wrong side:** the case pushes w by y × x, and b by y.

And the first part of the goal always pulls w back a little, towards zero.

```anim Two steps by hand
X = np.array([[1, 1], [2, 0], [0, 1], [4, 5], [3, 6], [6, 4]], float); y = np.array([-1, -1, -1, 1, 1, 1]); w = np.zeros(2)
F("Start with zero weights. All six scores are 0, so all six machines are inside the street.", T("w = [0, 0];  b = 0;  lam = 0.1;  step = 0.1"), P("machines", X.astype(int)), P("y", y[:, None]), P("y × score", np.zeros((6, 1)), hl=np.ones((6, 1), bool)))
F("Every machine pushes: add y × x over the six rows and divide by 6. The pushes on b cancel out.", T("(y * X).sum() / 6"), P("sum", [10, 13]), O("÷ 6 →"), P("push on w", (np.array([10, 13]) / 6).round(3), hl=True), P("push on b", 0))
w = .1 * np.array([10, 13]) / 6; s = (y * (X @ w)).round(2)
F("Move w by step × push.", T("w = 0.1 * push"), P("w", w.round(3), mark=True), P("b", 0, mark=True))
F("Check again. The failing machines are now above 1, so they are quiet. The healthy ones are on the wrong side.", T("y * (X @ w + b)"), P("y × score", s[:, None], hl=(s < 1)[:, None]))
F("Only the three healthy machines push now. They push b down as well.", T("push of rows 0, 1, 2"), P("push on w", [-.5, -.333], hl=True), P("push on b", -.5, hl=True))
w2 = w - .1 * (.1 * w - np.array([-.5, -1 / 3]))
F("Pull w back a little for the penalty, then add step × push. Repeat this many times.", T("w = w - 0.1 * (0.1 * w) + 0.1 * push"), P("w", w2.round(3), mark=True), P("b", -.05, mark=True))
```

!def Sub-gradient | For a convex function, the slope of any line that touches the function at a point and never lies above it. Where the function is smooth, the only sub-gradient is the ordinary slope. At a corner there are many.

?check | Which training cases change w in a step (apart from the pull towards zero)? | All cases, each in proportion to its score | Only the cases that are far away on the right side | Cases in the street or on the wrong side | Only the cases of the class that has the most rows in the training data | 2 | The hinge loss is flat for cases outside the street on the right side, so they push with zero.

---
The whole training loop:

```python
import numpy as np
X = np.array([[1, 1], [2, 0], [0, 1], [4, 5], [3, 6], [6, 4]], float)
y = np.array([-1, -1, -1, 1, 1, 1])
lam, n = 0.1, len(y)
w, b = np.zeros(2), 0.0
for t in range(20001):
    near = y * (X @ w + b) < 1                        # inside the street or on the wrong side
    if t in (0, 1, 10, 100, 1000, 20000):
        loss = lam / 2 * w @ w + np.maximum(0, 1 - y * (X @ w + b)).mean()
        print(f"step {t:5}: w = {w.round(3)}  b = {b:6.3f}  loss {loss:.4f}")
    step = 1 / (lam * (t + 100))                      # steps get smaller with time
    w -= step * (lam * w - (y[near, None] * X[near]).sum(axis=0) / n)
    b -= step * (-y[near].sum() / n)
```

The first step matches the explainer. At the end the weights are 0.24 and 0.32 with b = −1.561. `SVC` gave 0.24, 0.32 and −1.56. **Our loop found the widest street.**

Two details matter:

- **The steps get smaller.** With a fixed step the weights would keep jumping around the best point, because the push of a case switches on and off at the corner.
- **The loss may go slightly up in a single step.** Judge the result after many steps.

?check | Why do the steps in this loop get smaller over time? | To make the program faster | Fixed steps would keep jumping around the best point | The number of cases in the data becomes smaller | Lambda grows after each step | 1 | At a corner the push switches on and off. Smaller and smaller steps let the weights settle.

---
Before training on real data, **scale the columns**. The street is measured in distances, and a distance is dominated by the column with the largest numbers. Lesson 7 showed the same problem for neighbours, and lesson 5 the tools.

A bank has two columns: age in years and income in euros. Both matter in this invented data.

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(6)
n = 400
age = rng.uniform(20, 70, n)
income = rng.normal(40_000, 12_000, n)                # euros a year
y = np.where((age - 45) / 14 + (income - 40_000) / 12_000 + rng.normal(0, 0.5, n) > 0, 1, -1)
X = np.column_stack([age, income])
A, B, a, b = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
print(f"larger class: {max((b == 1).mean(), (b == -1).mean()):.3f}")
print(f"raw columns:  {SVC().fit(A, a).score(B, b):.3f}")
print(f"age in days:  {SVC().fit(A * [365, 1], a).score(B * [365, 1], b):.3f}")
print(f"scaled:       {make_pipeline(StandardScaler(), SVC()).fit(A, a).score(B, b):.3f}")
```

With raw columns, 5,000 euros is a huge distance and 30 years is almost nothing. The model hardly sees age, and it loses **20 percentage points** of accuracy.

The third line only writes age in days instead of years. No information was added, but the score jumps. **A result that depends on the unit is a warning.** Scaling removes the problem: each column gets mean 0 and standard deviation 1, from the training data only. Keep the scaler and the model together in a pipeline.

!warn A model that runs is not a model that sees | Without scaling there is no error message. The model trains, gives a score, and silently ignores the columns with small numbers.

?check | An SVM uses height in metres (1.5 to 2.0) and weight in grams (50,000 to 100,000). What happens without scaling? | Height decides almost everything | Both columns count equally | The training stops with an error | Weight decides almost everything | 3 | Distances are dominated by the column with the largest numbers. Here that is the weight in grams.

---
scikit-learn has three classes for a linear SVM. With the same balance between street and mistakes, they should agree with our loop.

```python
import numpy as np
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(2)
n = 2000                                              # loans: 5 columns, already on one scale
X = rng.normal(0, 1, (n, 5))
y = np.where(X @ [1.5, -1, 0.5, 0, 0] + rng.normal(0, 1, n) > 0, 1, -1)
A, B, a, b = train_test_split(X, y, test_size=0.5, random_state=0)

lam = 0.01
w, w0 = np.zeros(5), 0.0
for t in range(3000):                                 # the loop from the last page
    near = a * (A @ w + w0) < 1
    step = 1 / (lam * (t + 100))
    w -= step * (lam * w - (a[near, None] * A[near]).sum(axis=0) / len(a))
    w0 -= step * (-a[near].sum() / len(a))
print("by hand      ", w.round(2), f"test {(np.where(B @ w + w0 > 0, 1, -1) == b).mean():.3f}")

C = 1 / (lam * len(a))                                # the same balance, written as C
for m in [SVC(kernel="linear", C=C), LinearSVC(loss="hinge", C=C, max_iter=20000, random_state=0),
          SGDClassifier(loss="hinge", alpha=lam, average=True, random_state=0)]:
    m.fit(A, a)
    print(f"{type(m).__name__:13}", m.coef_[0].round(2), f"test {m.score(B, b):.3f}")
```

The loop, `SVC` and `LinearSVC` give almost the same weights. `SGDClassifier` takes small steps on one row at a time. It ends close by, and its test accuracy differs by only 0.001.

!real Sorting messages by topic | A shop can turn customer messages into word counts, with one column per word. Such tables have thousands of columns, and a straight boundary is often enough. A linear SVM trains quickly on them.

| Class | Use it when |
|---|---|
| `SVC(kernel="linear")` | the data is small, and you want to see the support vectors |
| `LinearSVC` | many rows or many columns, for example word counts |
| `SGDClassifier(loss="hinge")` | very many rows, or data that arrives in parts |

`LinearSVC` uses the *squared* hinge loss unless you write `loss="hinge"`, so its default answer differs a little from `SVC`. And it also shrinks b, which matters if your columns are not centred.

?check | You have 2 million short messages turned into 50,000 word columns. Which class do you try first? | `LinearSVC` | `SVC(kernel="rbf")` | `SVC(kernel="linear")` | `SVR` | 0 | `LinearSVC` is made for many rows and columns. `SVC` becomes far too slow at that size, and `SVR` predicts numbers.

!key Only difficult cases push | In each step, cases with y × score below 1 push the weights, and the penalty pulls them towards zero. Scale the columns first, and link the two forms with C = 1 / (λ × n).

---
drill | train

=== kernel | Curved boundaries: the kernel trick
A vaccine fridge must be neither too cold nor too warm. No single cut-off on the temperature can separate safe from unsafe, because unsafe temperatures lie on both sides.

```python
import numpy as np
temp = np.array([-1, 1, 3, 5, 7, 9, 11])              # fridge temperature in degrees Celsius
y = np.array([-1, -1, 1, 1, 1, -1, -1])               # +1 = safe for the vaccine
best = max(max((np.where(temp > c, 1, -1) == y).mean(), (np.where(temp < c, 1, -1) == y).mean())
           for c in range(-2, 13))
print("best single cut-off:", round(best, 2))
extra = (temp - 5) ** 2                               # the new column
print("new column:", extra)
print("rule 'new column below 10':", (np.where(extra < 10, 1, -1) == y).mean())
```

The best single cut-off gets 71%. With one new column, the squared distance from 5 degrees, a simple cut-off is perfect. The data got a new column in which **a straight boundary is enough**.

(The temperatures and labels are an example. In a real clinic, follow the instructions of the vaccine's maker.)

```figure One new column, and a straight line is enough
t = np.array([-1, 1, 3, 5, 7, 9, 11]); y = np.array([-1, -1, 1, 1, 1, -1, -1]); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), gridspec_kw=dict(width_ratios=[1, 1.15]))
for v, c, mk, n in [(1, "#1F8A4F", "o", "safe"), (-1, "#B42318", "s", "not safe")]:
    ax[0].scatter(t[y == v], 0 * t[y == v], color=c, marker=mk, s=44, zorder=3, label=n); ax[1].scatter(t[y == v], (t[y == v] - 5) ** 2, color=c, marker=mk, s=44, zorder=3)
ax[0].axhline(0, color="#B9BDC7", lw=1, zorder=1); ax[0].set_yticks([]); ax[0].set_ylim(-1, 1); ax[0].legend(fontsize=9, frameon=False, loc="upper center", ncol=2, columnspacing=1, handletextpad=.2); ax[0].set_title("One column: no cut-off works", fontsize=10)
ax[1].axhline(10, color="#2F5BD3", lw=2); ax[1].text(5, 12, "boundary", color="#2F5BD3", fontsize=9.5, ha="center"); ax[1].set_ylabel("(temperature − 5)²", fontsize=9.5); ax[1].set_title("Two columns: a line works", fontsize=10); ax[1].set_ylim(-3, 41)
for a in ax: a.set_xlabel("temperature (°C)", fontsize=9.5); a.set_xticks(t); a.spines[["top", "right"]].set_visible(False)
```

?check | Why does adding the column (temperature − 5)² help? | It gives the model many more rows | It hides the unsafe temperatures from the model | In the new column, all safe values are small and all unsafe ones are large | It scales the temperature to mean 0 | 2 | The new column measures how far a temperature is from the middle. A single cut-off on it separates the classes.

---
You could add all squares and products, but with many columns this explodes. The **kernel trick** avoids the cost.

An SVM can be solved in a second, equivalent form, called the *dual*. The best w is always a sum over the support vectors: weight × label × row. So the score of a new case needs only its products with the support vectors, and in the dual the data appears only in **dot products** between pairs of cases: multiply two rows value by value and add up. So we need only the dot products of the expanded rows, and for some expansions there is a shortcut.

For all terms up to degree 2, the shortcut is (a · b + 1)².

```python
import numpy as np
def expand(p):                                        # all products up to degree 2
    x1, x2 = p
    r = np.sqrt(2)
    return np.array([1, r * x1, r * x2, x1 ** 2, x2 ** 2, r * x1 * x2])
a, b = np.array([1, 2]), np.array([3, 1])
print("long way: ", (expand(a) @ expand(b)).round(6))
print("short way:", (a @ b + 1) ** 2)
from math import comb
for d in [2, 10, 100]:
    print(f"{d:3} columns, degree 3: {comb(d + 3, 3):,} expanded columns")
```

Both ways give 36. With 100 columns and degree 3, the long way would need 176,851 columns; the short way still needs one dot product.

```anim The same number, two ways
r = np.sqrt(2); f = lambda p: np.array([1, r * p[0], r * p[1], p[0] ** 2, p[1] ** 2, r * p[0] * p[1]])
F("Two rows with two columns each.", P("a", [1, 2]), P("b", [3, 1]))
F("The long way: expand both rows to six columns, with all squares and products.", T("1, √2·x1, √2·x2, x1², x2², √2·x1·x2"), P("expanded a", f([1, 2]).round(2)), P("expanded b", f([3, 1]).round(2)))
F("Multiply them value by value and add. The result is 36.", T("(expand(a) * expand(b)).sum()"), P("products", (f([1, 2]) * f([3, 1])).round(2)), O("→"), P("sum", 36, hl=True))
F("The short way: the dot product of the original rows is 1 × 3 + 2 × 1 = 5.", T("a @ b"), P("products", [3, 2]), O("→"), P("dot", 5, hl=True))
F("Add 1 and square. The same 36, and nothing was expanded.", T("(5 + 1) ** 2"), P("kernel", 36, mark=True))
```

!def Kernel | A function K(a, b) that equals the dot product of a and b after both are mapped into some space of new columns. The new columns are never built.

?check | What is the main benefit of a kernel? | It removes the need for labels | It works with many extra columns without ever building them | It makes training on millions of rows cheap | It guarantees that no training case stands inside the street or on the wrong side | 1 | The kernel gives the dot product in the expanded space directly from the original rows. The cost in rows remains.

---
The most used kernel is the **RBF kernel** (radial basis function). It turns a distance into a similarity:

!formula RBF similarity | K(a, b) = exp(−γ × ‖a − b‖²). ‖a − b‖² is the squared distance between the cases a and b, γ > 0 is the setting gamma, and exp is the power of e.

Equal cases have similarity 1, and cases far apart are close to 0.

With a kernel, the score of a new case is a weighted vote of the support vectors:

score = Σ (weight × label × similarity to the support vector) + b

A weight in the dual is 0 for a case outside the street, C for a case inside it or on the wrong side, and between 0 and C on the edge. scikit-learn stores "weight × label" in `dual_coef_`. So we can rebuild its score by hand.

```python
import numpy as np
from sklearn.svm import SVC
rng = np.random.default_rng(1)
X = rng.uniform(-2, 2, (80, 2))
y = np.where((X ** 2).sum(axis=1) < 1.8, 1, -1)       # +1 inside a circle
gamma = 0.5
m = SVC(kernel="rbf", gamma=gamma, C=10).fit(X, y)

new = np.array([0.5, -0.5])
S = m.support_vectors_
d2 = ((S - new) ** 2).sum(axis=1)                     # squared distance to each support vector
k = np.exp(-gamma * d2)                               # similarity: 1 = same place, 0 = far away
by_hand = m.dual_coef_[0] @ k + m.intercept_[0]
print("rows:", len(X), " support vectors:", len(S))
print("three similarities:", k[:3].round(3))
print("by hand:", by_hand.round(6), " SVC:", m.decision_function([new])[0].round(6))
```

The 80 rows left 22 support vectors, and our sum gives exactly the score of `SVC`. So a kernel model must **keep its support vectors**, and each prediction compares the new case with all of them.

!real Patient data inside a model | A hospital that shares a trained kernel SVM also shares its support vectors, which are rows of real patients. It has to protect the model file like the data itself, or share a linear model, which can be used with its weights alone.

This resembles nearest neighbours (lesson 7): similar cases vote, but only the important ones are kept, each with a learned weight.

!def RBF kernel | The kernel K(a, b) = exp(−γ × ‖a − b‖²), with γ > 0. Its value is 1 when a and b are equal and falls towards 0 as the distance between them grows.

?check | Two cases are exactly equal. What is their RBF similarity? | 0, since the distance between them is zero | gamma | It depends on C | 1 | 3 | The squared distance is 0, and exp(0) = 1. This is the highest value the RBF kernel can give.

---
**Gamma decides how far the influence of one case reaches.** The chart shows 150 fields: blue dots grow well, black squares do not. In the blue area the model says "grows well".

```figure Gamma too small, about right, and too large
from sklearn.svm import SVC
rng = np.random.default_rng(8); X = rng.uniform(-2, 2, (150, 2)); y = np.where((X ** 2).sum(axis=1) + rng.normal(0, .5, 150) < 2.2, 1, -1); fig, ax = plt.subplots(1, 3, figsize=(7.5, 3), sharey=True); u = np.linspace(-2.1, 2.1, 160); G = np.column_stack([v.ravel() for v in np.meshgrid(u, u)])
from matplotlib.colors import ListedColormap
for a, g, t in zip(ax, [.01, .5, 50], ["gamma 0.01:\neverything is one class", "gamma 0.5:\na smooth curve", "gamma 50:\nislands around points"]):
    z = SVC(gamma=g).fit(X, y).predict(G).reshape(160, 160); a.contourf(u, u, z, levels=[-2, 0, 2], colors=["#FFFFFF", "#D5E1FF"])
    a.scatter(*X[y > 0].T, color="#2F5BD3", s=9); a.scatter(*X[y < 0].T, color="#16171B", s=9, marker="s"); a.set_title(t, fontsize=10); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
```

- **Very small gamma**: every case looks similar to every other. The boundary is stiff.
- **Very large gamma**: a case is similar only to itself. The model draws an island around each training case. That is memorising.

These are the fields of the chart: two scaled soil measurements each, and good growth (+1) near the middle. Compare the kernels:

```python
import numpy as np
from sklearn.svm import SVC
rng = np.random.default_rng(8)
def fields(n):                                        # two measurements of a field, scaled
    X = rng.uniform(-2, 2, (n, 2))
    noise = rng.normal(0, 0.5, n)
    return X, np.where((X ** 2).sum(axis=1) + noise < 2.2, 1, -1)
X, y = fields(150)
V, v = fields(1000)
print(f"larger class: {max((v == 1).mean(), (v == -1).mean()):.3f}")
for name, m in [("linear", SVC(kernel="linear")), ("poly, degree 2", SVC(kernel="poly", degree=2, coef0=1)),
                ("rbf, gamma 0.01", SVC(gamma=0.01)), ("rbf, gamma 0.5", SVC(gamma=0.5)),
                ("rbf, gamma 50", SVC(gamma=50))]:
    m.fit(X, y)
    print(f"{name:16} train {m.score(X, y):.3f}  validation {m.score(V, v):.3f}"
          f"  support vectors {len(m.support_)}")
```

The linear model is no better than always naming the larger class. The polynomial of degree 2 and the RBF kernel with gamma 0.5 both reach about 90%. With gamma 50, the training score is 99.3%, but new fields get only 83%, and 144 of the 150 rows became support vectors. When almost every row is a support vector, be suspicious: the model is either memorising (as here) or not learning (as with gamma 0.01).

The default, `gamma="scale"`, is 1 / (number of columns × variance of the data). After scaling, that is close to 1 / number of columns: a good starting point.

!def Gamma (RBF) | The positive constant γ in the RBF kernel. It sets how fast similarity falls with distance: a small γ gives each training case a far reach and a smooth boundary, a large γ a short reach and an irregular one.

?check | An RBF SVM has 99% on training data, 80% on validation data, and nearly every row is a support vector. What is the best next step? | Lower gamma | Raise gamma, because more detail helps the model | Raise C | Remove the validation data | 0 | The model draws islands around single cases. A lower gamma lets each case reach further and gives a smoother boundary.

!key Similarity in place of new columns | A kernel gives the dot product in a larger space without building it. The RBF kernel falls with distance, and gamma says how fast. Too large memorises, too small does not learn.

---
drill | kernel

=== work | Support vector machines at work
C and gamma work together, so search them **together**: a grid with steps of ten, scored by cross-validation (lesson 6). A tile factory wants to know which oven settings give good tiles. Good tiles come from a middle temperature and a middle time.

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split
rng = np.random.default_rng(1)
n = 400
X = np.column_stack([rng.normal(200, 15, n), rng.normal(5, 1, n)])     # oven degrees, minutes
z = (X - [200, 5]) / [15, 1]
y = np.where((z ** 2).sum(axis=1) + rng.normal(0, 0.4, n) < 1.6, 1, -1)   # +1 = good tile
A, B, a, b = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)

pipe = make_pipeline(StandardScaler(), SVC())
grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1, 10]}
s = GridSearchCV(pipe, grid, cv=5).fit(A, a)
print("best settings:", s.best_params_)
print(f"cross-validation: {s.best_score_:.3f}")
print(f"test, used once:  {s.score(B, b):.3f}   larger class: {max((b == 1).mean(), (b == -1).mean()):.3f}")
```

`GridSearchCV` (lesson 7) tries all pairs of the two lists. `svc__C` is the setting `C` of the step `svc`.

The scaler is **inside** the pipeline, so in each fold it learns only from that fold's training part. The test score, **90.6%**, is lower than the cross-validation score, 92.5%. That is common: we chose the best of 16 results, and the best one is often a little lucky.

If the best value lies at the **edge** of your grid, for example C = 100 here, extend the grid and search again. Lesson 13 shows faster ways to search.

A good order of work:

1. A baseline: the larger class.
2. A linear model with scaled columns.
3. An RBF kernel with default settings.
4. A grid over C and gamma, only if step 3 beat step 2.

?check | A grid over C = 0.1, 1, 10 finds that 10 is best. What should you do? | Use C = 10 and stop | Extend the grid to 100 and 1,000 | Choose C = 1 | Search again on the test data | 1 | The best value is at the edge, so an even better one may lie outside the grid. The test data must stay untouched.

---
**Size is the weak point of kernels.** The model compares pairs of rows, and the number of pairs grows with the square of the number of rows.

```python
import numpy as np
from sklearn.svm import SVC, LinearSVC
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
for n in [1_000, 10_000, 100_000]:
    print(f"{n:7,} rows: full kernel table {n * n * 8 / 1e9:7.3f} GB")

rng = np.random.default_rng(3)
X = rng.uniform(-2, 2, (3000, 2))
y = np.where((X ** 2).sum(axis=1) + rng.normal(0, 0.3, 3000) < 2.5, 1, -1)
A, a, B, b = X[:1500], y[:1500], X[1500:], y[1500:]
models = {"linear": LinearSVC(random_state=0), "rbf": SVC(gamma=0.5),
          "rbf, 60 landmarks": make_pipeline(Nystroem(gamma=0.5, n_components=60, random_state=0),
                                             LinearSVC(random_state=0))}
for name, m in models.items():
    print(f"{name:18} test {m.fit(A, a).score(B, b):.3f}")
```

Ten times as many rows need a hundred times as much memory. scikit-learn keeps only a part of the table in memory, but training time still grows at least with the square of the rows. The scikit-learn documentation warns that `SVC` may be impractical beyond tens of thousands of rows.

**Nystroem** offers a way out. It picks a few rows as landmarks and gives each case new columns, built from its similarities to these landmarks. A fast linear SVM does the rest. Here 60 landmarks give about the same accuracy as the full kernel.

!def Nystroem approximation | A method that approximates a kernel with a small number of new columns. It evaluates the kernel only between each case and a random sample of training rows, and then normalises the result.

?check | Your data grows from 5,000 to 50,000 rows. How does the full kernel table grow? | 10 times | Not at all, because only support vectors are kept | 100 times | 45,000 times | 2 | The table has rows × rows entries. Ten times the rows gives 10 × 10 = 100 times the entries.

---
**Several classes.** An SVM separates two classes. For more, `SVC` trains one model for **each pair** of classes and lets them vote. This is *one-vs-one*. With k classes there are k × (k − 1) / 2 pairs. A city wants to know how people travelled: by bike, bus, car or tram. Four classes give six pairs. If tram wins its three pairs, it wins the vote. `LinearSVC` uses the other way, *one-vs-rest*, which you know from lesson 3: one model per class.

!def One-vs-one | A way to classify k classes with two-class models: train one model for each pair of classes, k × (k − 1) / 2 in all, and choose the class that wins the most pairs.

?check | How many two-class models does `SVC` train for 5 classes? | 5 | 20, since each class meets the four others | 4 | 10 | 3 | 5 × 4 / 2 = 10. Each pair is trained once, so bus against car and car against bus are the same model.

---
**Predicting a number.** Support vector regression (SVR) turns the street around. Now we want the cases *inside* it. The street is a tube around the prediction, and errors up to **epsilon** cost nothing. Beyond it, the cost grows in a straight line:

cost = max(0, |real − predicted| − epsilon)

```anim The tube of support vector regression
r = np.array([50, 62, 71, 58]); p = np.array([52, 61, 64, 63]); e = np.abs(r - p)
F("Electricity use on four days in MWh: real and predicted.", P("real", r), P("predicted", p))
F("The size of each error.", T("abs(real - predicted)"), P("error", e))
F("Epsilon is 3. Errors up to 3 are inside the tube and cost nothing.", T("error <= 3"), P("error", e, hl=e <= 3))
F("The others pay only for the part above 3.", T("maximum(0, error - 3)"), P("cost", np.maximum(0, e - 3), mark=e > 3))
F("Only days on the edge of the tube or outside it become support vectors. These four days cost 6 in total.", T("cost.sum()"), P("total", 6, mark=True))
```

```python
import numpy as np
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(9)
temp = rng.uniform(-5, 35, 300)
load = 50 + 0.08 * (temp - 18) ** 2 + rng.normal(0, 3, 300)          # electricity use in MWh
X = temp[:, None]
A, B, a, b = X[:150], X[150:], load[:150], load[150:]
print(f"always the mean:  typical error {np.abs(b - a.mean()).mean():.2f} MWh")
for eps in [0.5, 3, 10]:
    m = make_pipeline(StandardScaler(), SVR(C=100, epsilon=eps)).fit(A, a)
    print(f"epsilon {eps:>4}:     typical error {np.abs(b - m.predict(B)).mean():.2f} MWh,"
          f"  support vectors {len(m[-1].support_)} of 150")
```

Use is high on cold days (heating) and on hot days (cooling), and the RBF kernel follows that curve. The typical error falls from **8.67** to about **2.7 MWh**. With epsilon 3 the error is almost the same as with 0.5, but the model keeps 48 rows instead of 131. With epsilon 10, detail is lost. To choose epsilon, ask: which error does nobody care about?

SVR is less sensitive to a few extreme values than least squares, because its cost grows in a straight line and not with the square.

!def Epsilon (SVR) | The largest error that costs nothing in support vector regression. It is half the width of the tube around the prediction, measured in the unit of the outcome.

?check | Epsilon is 5. The real value is 40 and the prediction is 48. What does this case cost? | 0 | 3 | 8 | 13, because epsilon is added to the error | 1 | The error is 8. The first 5 are free, so the cost is 8 − 5 = 3.

---
**A score is not a probability.** An SVM says how far a case lies from the boundary, not how likely it is. If you need a chance, for example to calculate an expected cost, you must **calibrate** the scores. One way fits a sigmoid to them (lesson 15).

```python
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
rng = np.random.default_rng(10)
n = 3000
X = rng.normal(0, 1, (n, 3))
p = 1 / (1 + np.exp(-(X @ [1.2, -0.8, 0.5])))         # true chance that a customer leaves
y = (rng.uniform(size=n) < p).astype(int)
A, a, B, b = X[:1500], y[:1500], X[1500:], y[1500:]
raw = LinearSVC(random_state=0).fit(A, a)
cal = CalibratedClassifierCV(LinearSVC(random_state=0), method="sigmoid", cv=5).fit(A, a)
print("score for 4 customers:      ", raw.decision_function(B[:4]).round(2))
print("probability for the same 4: ", cal.predict_proba(B[:4])[:, 1].round(2))
q = cal.predict_proba(B)[:, 1]
for low, high in [(0, 0.3), (0.3, 0.7), (0.7, 1)]:
    k = (q >= low) & (q < high)
    print(f"said {low:.1f} to {high:.1f}: average {q[k].mean():.2f}, really left {b[k].mean():.2f}")
```

The probabilities are honest here: where the model said 0.17 on average, 17% of the customers really left.

If probabilities are the main goal, begin with logistic regression.

!warn Do not build on `probability=True` | In older code you will see `SVC(probability=True)`. It trains extra models, and its probabilities can disagree with `predict`. scikit-learn has marked it as deprecated since version 1.9. Use `CalibratedClassifierCV` instead.

**When should you choose an SVM?**

| Situation | Good first choice |
|---|---|
| a few hundred to some ten thousand rows, numeric columns, curved boundary | RBF SVM |
| text with very many word columns | linear SVM or logistic regression |
| you need probabilities or weights to explain | logistic regression |
| mixed columns, missing values, large tables | tree ensembles (lessons 11 and 12) |
| hundreds of thousands of rows and a curved boundary | tree ensembles, or Nystroem with a linear SVM |
| one class is rare | any, with class weights (lesson 14): `class_weight="balanced"` |

?check | A bank needs the chance that a loan is not repaid, to calculate the expected loss. What should it try first? | An RBF SVM, with its raw scores used as the chance | An SVM with a very large C | Logistic regression | SVR with epsilon 0 | 2 | Logistic regression gives probabilities directly. SVM scores are distances and need calibration first.

!key Use an SVM where it fits | Scale, start linear, then search C and gamma together. Kernels suit small and medium data. Scores are not probabilities, and errors within epsilon are free in SVR.

---
drill | work

=== mistakes | Mistakes to watch for
- **Not scaling, or scaling before the split.** Put the scaler in a pipeline with the model.
- **Reading a score as a probability.** Calibrate it, or use logistic regression.
- **Tuning C and leaving gamma alone.** They work together. Search both in steps of ten.
- **Stopping at the edge of the grid.** Extend it when the best value is the last one.
- **Starting with a kernel.** Try a linear model first. It is faster and easier to explain.
- **Ignoring the number of support vectors.** Nearly all rows means memorising or not learning.
- **Sharing a kernel model without care.** It contains real rows of the training data.

=== summary | Summary
| Idea | Remember |
|---|---|
| score | w · x + b; the sign gives the class |
| street | edges at score −1 and +1; width 2 / ‖w‖ |
| support vectors | cases on the edge, in the street or on the wrong side; only they decide |
| hinge loss | max(0, 1 − y × score) |
| goal | ½‖w‖² + C × sum of hinge losses |
| C | small: wide street, simple; large: follows the training data |
| kernel | dot product after an expansion, without building it |
| RBF, gamma | exp(−γ × squared distance); large gamma memorises |
| several classes | `SVC`: one model per pair, then a vote |
| SVR | errors up to epsilon are free |

**Interview questions.**

- *What does an SVM maximise?* The width of the empty street between two classes. This is the same as making the weights small, because the width is 2 / ‖w‖.
- *What does C do?* It is the price of mistakes. A small C gives a wide street and more regularisation; a large C follows the training data.
- *Explain the kernel trick in one sentence.* The solution needs only dot products between cases, and a kernel gives these for an expanded space without building the extra columns.
- *What does gamma control?* How far the influence of one case reaches. A large gamma gives a wild boundary and overfitting.
- *Hinge loss or log loss: what is the difference?* Hinge loss is exactly zero for easy cases, so only some cases matter. Log loss is never zero and leads to probabilities.
- *When would you not use an SVM?* With a kernel on hundreds of thousands of rows, or when probabilities are the main goal.

---
**Exam practice.** Write your own answer first. Then open the model answer and compare.

?write | Define the margin and a support vector. | The margin is the smallest distance between the decision boundary and any training case. A support vector is a training case that lies on the edge of the street, inside it or on the wrong side, so that y × score ≤ 1. Only support vectors decide where the boundary goes.
?write | A linear SVM has w = (6, 8) and b = −20. Give the class of x = (3, 4), its distance to the boundary and the width of the street. | Score = 6 × 3 + 8 × 4 − 20 = 30, so the class is +1. The length of w is √(36 + 64) = 10, so the distance is 30 / 10 = 3. The width of the street is 2 / 10 = 0.2.
?write | Three cases have y × score = 1.8, 0.3 and −0.6. Give the hinge loss of each and say where the case stands. | 1.8: loss 0, outside the street on the right side. 0.3: loss 1 − 0.3 = 0.7, inside the street but classified correctly. −0.6: loss 1 + 0.6 = 1.6, on the wrong side.
?write | Why should columns be scaled before an SVM is trained, and where should the scaler learn its values? | The margin and the RBF kernel are based on distances. A column with large numbers dominates a distance, so the result would depend on units. Scaling gives each column a similar size. The scaler learns its means and standard deviations from the training data only, for example inside a pipeline, so that nothing leaks from validation or test data.
?write | Long question: explain how the soft-margin SVM balances its two aims. Write the goal, explain each part, and describe what happens for a very small and a very large C. | The goal is to minimise ½ × ‖w‖² + C × the sum of the hinge losses max(0, 1 − y × score). The first part wants small weights, and so a wide street, because the width is 2 / ‖w‖. The second part is zero for cases on the right side outside the street, and grows for the others. C is the price of these violations. With a very small C, violations cost almost nothing: the street is very wide, most cases are support vectors, and the model may underfit. With a very large C, violations are expensive: the street becomes narrow and follows single training cases, so the model may overfit. C is chosen with validation data or cross-validation, usually from values in steps of ten.
?write | Long question: what is the kernel trick, why does it work, and what are its costs? Use the RBF kernel as an example. | Some classes can be separated by a straight boundary only after new columns are added. In its dual form, the SVM uses the data only through dot products between pairs of cases. A kernel K(a, b) equals the dot product after an expansion, so the expanded columns never have to be built. The score becomes a sum over the support vectors of weight × label × K(support vector, new case), plus b. The RBF kernel is exp(−γ × squared distance). It is 1 for equal cases and falls towards 0 with distance; a large γ gives an irregular boundary that can memorise. The costs: training time grows at least with the square of the rows, the support vectors must be stored, the model is hard to explain, and C and γ must be tuned together.

---
**Sources and further reading.**

- [Support Vector Machines, scikit-learn user guide](https://scikit-learn.org/stable/modules/svm.html): differences between `SVC` and `LinearSVC`, scaling, several classes, regression, training cost.
- [SVC, scikit-learn API reference](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html): the default gamma, limits on data size, and the end of `probability=True`.
- [Kernel Approximation, scikit-learn user guide](https://scikit-learn.org/stable/modules/kernel_approximation.html): the Nystroem method.
- [CS229 Lecture Notes](https://cs229.stanford.edu/main_notes.pdf), Tengyu Ma and Andrew Ng, Stanford University, 2026: chapter 5 on kernels, chapter 6 on margins, the dual form and the soft margin.
- [Pegasos: Primal Estimated sub-GrAdient SOlver for SVM](https://www.cs.huji.ac.il/~shais/papers/ShalevSiSrCo10.pdf), Shai Shalev-Shwartz, Yoram Singer, Nathan Srebro and Andrew Cotter, Mathematical Programming: training with sub-gradient steps that get smaller.

**A research paper to read:** [Support-Vector Networks](https://link.springer.com/doi/10.1007/BF00994018), Corinna Cortes and Vladimir Vapnik, Machine Learning, volume 20, pages 273 to 297, 1995. It is a journal article, not a preprint.

- **Why it matters.** It extended the widest street to classes that overlap: this is the soft margin with its constant C. It also tested kernels on handwritten digits.
- **Three words to know first.** *Hyperplane*: a straight boundary in any number of columns. *Convolution of the dot product*: the paper's name for the kernel idea. *Feature space*: the space of the new, expanded columns.
- **How to read it.** Start with the introduction, the experiments in the plane and the conclusion. Then read the section on the soft margin and find C. Leave the appendix for later.

=== exam | Support vector machines exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: quality control on a factory line
A factory measures each part that leaves the line. A machine must reject faulty parts and pass good ones. Parts that are too close to the boundary go to a person. Write the classifier yourself, with NumPy only. `X` is an array with one row per part and one column per measurement. `y` is an array of labels: **+1 = faulty, −1 = good**. The score of a part is w · x + b.

1. `fit_scale(X)`: a tuple `(mean, sd)` of two arrays with one value per column, not rounded. Use the standard deviation that divides by n (NumPy's default). If a column never changes, its sd is 0: put 1 there instead, so that you can divide by it.
2. `objective(w, b, X, y, lam)`: lam / 2 × ‖w‖² + the average hinge loss, rounded to 4.
3. `train(X, y, lam=0.1, steps=2000)`: a tuple `(w, b)` found with sub-gradient steps. `X` must already be scaled: subtract the mean and divide by the sd from `fit_scale`, learned on the training parts only, and scale new parts with the same two arrays. With raw columns the steps jump around and never settle. Start with zero weights and b = 0. In step t = 0, 1, 2, ..., steps − 1, use the step size 1 / (lam × (t + 100)). Cases with y × score **below** 1 push; multiply the push of each case by its class weight, n ÷ (2 × number of cases of its class), and divide the sum of the pushes by the number of all rows n. Faulty parts are usually rare. Without these weights the model can pass every faulty part and still look 95% correct. The price is some more false alarms. If both classes have the same size, all weights are 1. If a class is missing, use 1. Calculate all pushes from the old w and b, then change both. lam pulls on w only, never on b. At the end return w as a list rounded to 3, and b rounded to 3.
4. `support(w, b, X, y)`: the list of row positions, from small to large, where y × score, rounded to 2, is 1 or less.
5. `sort_parts(w, b, X, limit)`: a list with one text per part. The distance is score / ‖w‖ and keeps its sign. If its size is **below** `limit`, write `"check"`. If the distance is not a finite number, for example because a sensor value is missing or all weights are 0, also write `"check"`. Otherwise write `"reject"` for a distance above 0 and `"pass"` for all others.
6. `report(y, decisions)`: a dictionary with four keys. `"missed"`: how many faulty parts were passed. `"false_alarms"`: how many good parts were rejected. `"checked"`: the share of all parts that go to a person, rounded to 3. `"accuracy"`: among the parts that a person does **not** check, the share that was decided correctly, rounded to 3, or `None` if there are no such parts.

project | qualitycontrol
