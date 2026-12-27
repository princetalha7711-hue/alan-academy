=== why | Which patients will not come?
A clinic loses many hours because patients miss their appointments. A reminder call helps, but the reception team cannot call everybody. The manager writes a rule from experience: "Call people who booked more than 30 days ago. They forget."

An analyst does something different. She takes 1,500 old appointments where the clinic already knows who came. She lets the computer try every possible limit, from 1 day to 59 days, and keep the one that makes the fewest mistakes. Then both rules are checked on 500 newer appointments that neither of them has seen.

```python
import numpy as np
rng = np.random.default_rng(7)
wait = rng.integers(1, 61, 2000)                       # days between booking and visit
missed = (rng.random(2000) < np.where(wait > 14, 0.75, 0.10)).astype(int)
old_wait, old_missed = wait[:1500], missed[:1500]      # used for learning
new_wait, new_missed = wait[1500:], missed[1500:]      # used only for checking

mistakes = [((old_wait > d).astype(int) != old_missed).sum() for d in range(1, 60)]
learned = range(1, 60)[int(np.argmin(mistakes))]
print("limit learned from the old appointments:", learned, "days")
for name, limit in [("manager's rule", 30), ("learned rule", learned)]:
    right = ((new_wait > limit).astype(int) == new_missed).mean()
    print(f"{name:15} right for {right * 100:.1f}% of the new appointments")
```

A note on the code, because all lessons use it: the first lines only **invent the data**. `rng.random(2000) < p` is True with chance p, so a patient with a long wait misses the visit with a chance of 0.75. The learning starts at `mistakes`.

The manager's idea was right: a long wait matters. But her number came from memory. The data here is invented, so we know the truth: in the code, the risk jumps after 14 days. The computer found that limit without being told.

This is **machine learning** in its smallest form. The computer did not understand patients or calendars. It searched for the rule that fits past examples best, and the rule was then tested on new ones.

!def Machine learning | The study and use of methods that find a rule (a model) from example data, so that the rule gives useful answers for new cases, without a person writing the rule by hand.

?check | Where did the learned limit come from? | From the clinic's written policy | From a search over past appointments with known results | From a random guess by the computer | From a medical expert who explained to the computer why patients forget their visits | 1 | The computer tried every limit on old appointments and kept the one with the fewest mistakes.

---
This first lesson gives you the whole picture with very small models: the idea, the kinds of machine learning, a first model by hand and with scikit-learn, honest testing, and the way from a question to a model that people use.

You need Python with NumPy and pandas. All data in this lesson is invented, and health and money examples show methods, not advice.

=== idea | Rules you write, rules you learn
In ordinary programming, a person knows the rule and writes it down. The computer applies it. Example: "Orders below 50 euros pay a delivery fee of 4 euros." There is nothing to learn.

Now think about a photo of a skin mark, a voice message or a strange card payment. People can often judge them, but nobody can write down all the steps. Or the rule is simple, but nobody knows the right numbers, as in the clinic.

| | Ordinary program | Machine learning |
|---|---|---|
| you give | rules and data | data and known answers |
| you get | answers | a rule |
| mistakes | a bug that you can find and fix | some mistakes usually remain |

A learned rule is right *often*, not always. So ask: how often, and what does a mistake cost?

!def Model | A rule that takes the features of a case as input and returns a prediction as output. Its form is chosen by a person, and its parameters are found from the examples.

?check | Which task fits an ordinary program better than machine learning? | Adding 20% tax to an invoice | Finding damaged fruit in photos | Guessing which members will leave a gym | Turning thousands of recorded phone calls in many different accents into text | 0 | The tax rule is known and exact. The other tasks have examples, but nobody can write a complete rule.

---
To learn, the computer needs a table. Each **row** is one example. The columns have two different jobs:

- **Features** are the facts you know *before* you need the answer.
- The **label** is the answer you want to predict. For past examples it is known.

Here is a table from a company that rents out flats. It wants to know at once whether a new flat will be rented within 30 days.

```python
import pandas as pd
flats = pd.DataFrame({
    "rent":   [650, 1200, 800, 1500, 700, 950],
    "km":     [3.0, 1.5, 8.0, 2.0, 5.5, 4.0],
    "photos": [12, 3, 8, 2, 10, 6],
    "fast":   [1, 0, 1, 0, 1, 1]})          # 1 = rented within 30 days
X = flats[["rent", "km", "photos"]]         # features: a table
y = flats["fast"]                           # label: one column
print("X has", X.shape[0], "rows and", X.shape[1], "features")
print("y:", y.tolist())
print("share of flats rented fast:", round(y.mean(), 2))
```

By habit, the features are called `X`, a capital letter for a table, and the label is called `y`.

!warn A feature from the future | The agency also stores "number of viewings". It is only complete after the flat is rented, so it cannot be a feature for a prediction on the first day. Always ask when a value is known.

!def Feature | An input variable of a model: a measured fact about each case that is known at the moment when the prediction is needed.

!def Label | The output variable that a model learns to predict. It is known for the training examples and unknown for new cases. It is also called the target.

?check | A bank wants to predict on the day of the application whether a loan will be repaid. Which column cannot be a feature? | Monthly income | Amount of the loan | Years that the customer has worked for the present employer, as written in the form | Number of late payments on this loan | 3 | Late payments on this loan happen after the decision. On the day of the application the column is empty.

---
What does "learning" mean? Most models contain numbers that are not fixed in advance. These are the **parameters**. Learning, also called **training** or **fitting**, is the search for the values that make the smallest error on the examples.

A bicycle courier wants to predict the minutes for a trip. Her model has one parameter, the minutes per kilometre:

prediction = rate × kilometres

!formula Average error of the courier's model | error = (sum of the distances between minutes and rate × km) ÷ n. Here `minutes` is the real time of a trip, `rate` is the parameter, `km` is the feature and n is the number of trips. Distance means the size of the difference without its sign.

```anim Learning one number from five trips
km = np.array([2, 3, 5, 6, 8]); m = np.array([7, 10, 14, 19, 24])
F("Five past trips. The feature is the distance, the label is the time.", T("minutes = rate * km"), P("km", km), P("minutes", m))
for r in (2, 4, 3):
    e = np.abs(m - r * km)
    F({2: "Try a rate of 2. The predictions are too short. The average error is 5.2 minutes.", 4: "Try a rate of 4. Now they are too long. The average error is 4.4 minutes.", 3: "Try a rate of 3. The average error is only 0.8 minutes."}[r], T(f"rate = {r}"), P("prediction", r * km), P("error", e, hl=e > 0), O("→"), P("average", round(e.mean(), 1), mark=r == 3, hl=r != 3))
F("Training keeps the best value. To predict a new trip of 7 km, multiply: 3 × 7 = 21 minutes.", T("3 * 7"), P("rate", 3, mark=True), O("×"), P("km", 7), O("="), P("minutes", 21, mark=True))
```

Now let the computer test many values:

```python
import numpy as np
km = np.array([2, 3, 5, 6, 8])
minutes = np.array([7, 10, 14, 19, 24])
rates = np.arange(1, 6, 0.1)
errors = [np.abs(minutes - r * km).mean() for r in rates]
best = rates[np.argmin(errors)]
print("best rate:", round(best, 1), " average error:", round(min(errors), 2), "minutes")
print("prediction for 7 km:", round(best * 7, 1), "minutes")
```

Large models have millions of parameters and need a cleverer search. Lesson 2 shows one. The idea stays the same.

!def Training | The search for the parameter values of a model that make its error on the training examples as small as possible. It is also called fitting.

!def Parameter | A number inside a model whose value is found from the data during training, such as the minutes per kilometre.

?check | What changes during training? | The labels of the examples | The number of examples in the table | The parameters of the model | The code of the program | 2 | Training searches for good parameter values. The examples and the program stay the same.

---
The same code gives a different rule when the examples are different. A farm sells tomatoes to two markets. At each market, buyers accepted or refused boxes after some days in storage. The function below learns the storage limit for each market.

```python
import numpy as np

def learn_limit(days, refused):
    limits = range(0, 10)
    mistakes = [((days > d).astype(int) != refused).sum() for d in limits]
    return limits[int(np.argmin(mistakes))]

days = np.array([1, 2, 3, 4, 5, 6, 7, 8])
market_a = np.array([0, 0, 0, 0, 0, 1, 1, 1])      # 1 = box refused
market_b = np.array([0, 0, 1, 1, 1, 1, 1, 1])
print("market A: refuse after", learn_limit(days, market_a), "days")
print("market B: refuse after", learn_limit(days, market_b), "days")
```

!real A bank and its card payments | A bank can learn from past payments that customers reported as fraud. When fraud changes, new examples give a new rule. A person still checks the cases that the model marks.

This is the strength of machine learning: nobody had to write a second rule. It is also the danger. **The model copies whatever the examples show.** If the buyers at market B were unfair, the learned rule would be unfair too.

So look at the examples first. Who recorded the label? Are some kinds of case missing?

?check | A model learns from past hiring decisions that were unfair to one group. What will it most likely do? | Repeat the unfair pattern | Correct the unfair decisions | Refuse to learn from the data | Ignore the past decisions and judge every single person only by real ability | 0 | The labels are the past decisions. A model that fits them well also fits what was wrong with them.

!key The idea in three lines | Give examples with known answers. Training finds the parameters with the smallest error. The rule can only be as good and as fair as the examples.

---
drill | idea

=== kinds | The kinds of machine learning
The first question for any project is: **do we have labels?** If past examples come with the right answer, you can use **supervised learning**. Lessons 2 to 15 are mostly about this kind. It has two forms, and the label decides which one you need:

- **Regression**: the label is an amount, such as euros, minutes or kilowatt hours.
- **Classification**: the label is a category, such as "leaves" or "stays".

A city rents out bicycles. From the same past days, it can ask both kinds of question. The smallest possible models answer them: predict the *average* of similar days for an amount, and the *most common* answer of similar days for a category.

```python
import pandas as pd
past = pd.DataFrame({
    "weather": ["sun", "sun", "sun", "rain", "rain", "rain"],
    "rides":   [420, 380, 460, 150, 210, 120],
    "sold_out": ["yes", "no", "yes", "no", "no", "no"]})
similar = past.groupby("weather")
print("regression, how many rides?")
print(similar["rides"].mean().to_dict())
print("classification, will we run out of bicycles?")
print(similar["sold_out"].agg(lambda s: s.mode()[0]).to_dict())
```

For a sunny day, the first model says 420 rides and the second says "yes, we run out".

!def Supervised learning | Machine learning from examples in which each row has both features and a known label. The aim is to predict the label of new cases.

!def Regression | Supervised learning in which the label is a numeric amount, so that the size of an error has a meaning.

!def Classification | Supervised learning in which the label is one of a fixed set of categories, called classes.

?check | An energy company predicts how many kilowatt hours a home will use tomorrow. What kind of task is it? | Classification | Unsupervised learning | Regression | Classification, because each home belongs to one of the many customers in the list | 2 | The label is an amount, so this is regression.

---
Some cases look like one kind but are the other. Ask: **does the distance between two answers mean something?**

| Label | Kind | Why |
|---|---|---|
| repair cost in euros | regression | 200 is twice as much as 100 |
| 1 = fraud, 0 = normal | classification | 1 and 0 are only names |
| postcode of the next customer | classification | postcode 5000 is not "more" than 4000 |
| small, medium or large parcel | classification | three names, although they have an order |

Many classification models can also give a **probability**, such as "70% likely to leave". Lesson 3 shows where it comes from.

?check | A label uses 1 for bus, 2 for tram and 3 for train. What kind of task is it? | Regression, since the labels are numbers | Classification, since the numbers are only names | Unsupervised, since there are three groups | Regression, since a train with number 3 carries more people than a bus with number 1 | 1 | The number is only a code. A tram is not "twice a bus", so distances between the answers mean nothing.

---
What if there is no label? A gym knows how often its members come, but nobody has told it which "types" of member exist. **Unsupervised learning** looks for structure in the features alone.

```anim Finding two groups without labels
v = np.array([1, 2, 3, 4, 13, 15, 16])
F("Seven gym members and their visits per month. There is no answer column.", T("visits, sorted"), P("visits", v))
g = np.diff(v)
F("Look at the gap between each member and the next.", T("np.diff(visits)"), P("gap", g))
F("The largest gap is 9, between 4 and 13 visits.", T("np.diff(visits).argmax()"), P("gap", g, hl=g == 9))
F("Cut there. We get two groups that are similar inside and different from each other.", T("visits > 4"), P("group", (v > 4).astype(int), hl=v > 4))
F("The computer finds the groups. A person must give them a meaning, for example occasional and regular.", T("group averages"), P("group 0", v[:4].mean(), mark=True), P("group 1", round(v[4:].mean(), 1), mark=True))
```

Typical unsupervised tasks are:

- **Clustering**: find groups of similar customers, patients or products (lessons 16 and 17).
- **Drawing maps** of data with many columns, so that people can see it (lesson 18).
- **Anomaly detection**: find cases that are unlike all the others (lesson 19).

!real A shop and its customers | A shop can group customers by how often they buy, how much they spend and how long ago they came. The marketing team then decides whether a group needs its own offer.

There is no answer column, so there is no simple score of "right" and "wrong". You must judge whether the groups are stable and useful.

!def Unsupervised learning | Machine learning from features without labels. The aim is to find structure in the data, such as groups, a simpler description or unusual cases.

?check | A shop has the purchases of 5,000 customers and wants to discover typical groups. No groups are known yet. What fits? | Regression | Classification | A supervised model that is trained on the names of all the groups the shop has | Clustering | 3 | There is no label to learn from. Clustering searches for groups in the features.

---
```figure One table of customers, three kinds of question
rng = np.random.default_rng(3); a = rng.normal([4, 25], [1.3, 7], (30, 2)); b = rng.normal([11, 62], [1.6, 9], (30, 2)); d = np.vstack([a, b]); fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
s, i = np.polyfit(d[:, 0], d[:, 1], 1); ax[0].scatter(d[:, 0], d[:, 1], s=11, color="#8A92A6"); g = np.array([1, 15]); ax[0].plot(g, i + s * g, color="#2F5BD3", lw=2.2); ax[0].set_title("Regression:\nhow much?", fontsize=10)
p = 1 / (1 + np.exp(-(d[:, 0] - 7.5) * 1.1)); y = rng.random(60) < p; ax[1].scatter(d[~y, 0], d[~y, 1], s=13, color="#16171B", marker="x", lw=1.1); ax[1].scatter(d[y, 0], d[y, 1], s=13, color="#2F5BD3"); ax[1].axvline(7.5, color="#B42318", lw=1.6, ls="--"); ax[1].set_title("Classification:\nwhich answer?", fontsize=10)
ax[2].scatter(d[:, 0], d[:, 1], s=11, color="#8A92A6")
from matplotlib.patches import Ellipse
for q in (a, b): ax[2].add_patch(Ellipse(q.mean(0), 4.6 * q[:, 0].std(), 4.6 * q[:, 1].std(), fc="none", ec="#1F8A4F", lw=1.8))
ax[2].set_title("Clustering:\nwhich groups?", fontsize=10); ax[0].set_ylabel("euros per month", fontsize=9)
for q in ax: q.set_xlabel("visits per month", fontsize=9); q.set_xticks([0, 5, 10, 15]); q.set_ylim(0, 95); q.set_xlim(0, 16); q.tick_params(labelsize=8); q.spines[["top", "right"]].set_visible(False)
```

In the middle picture, dots are customers who renewed and crosses are customers who did not. The left and middle questions need a label. The right one does not.

A third kind is **reinforcement learning**. Here nobody gives the right answer. A program *acts*, receives a **reward**, and slowly learns which actions pay. An example is a program that learns chess by playing. It must balance two things: **use** what worked so far, and **explore** something new that may be better. It usually needs very many tries, so it often learns in a simulation. This course does not go further into it.

**Language models**, such as chat assistants, first learn from text that gives its own labels: from the words so far, predict the next one. This is called **self-supervised learning**, because no person writes the labels.

```python
text = "the train to the airport leaves at nine"
words = text.split()
print("features (words so far)          label (next word)")
for i in range(2, 6):
    print(f"{' '.join(words[:i]):32} {words[i]}")
```

!def Reinforcement learning | Machine learning in which a program chooses actions, receives rewards from its surroundings, and learns to choose the actions with the highest total reward over time.

?check | A program controls a heating system, tries small changes and is rewarded for low energy use at a comfortable temperature. What kind is it? | Clustering | Reinforcement learning | Regression | Supervised learning | 1 | It acts and learns from rewards. Nobody gave it a table with the right setting for each moment.

!key Ask about the label first | An amount means regression. A category means classification, even if it is written as a number. No label means unsupervised learning. Actions and rewards mean reinforcement learning.

---
drill | kinds

=== first | Your first model, by hand
A dairy collects milk from farms. If the milk gets too warm on the road, it may spoil. The dairy measured the warmest temperature of seven tanks and later wrote down whether the milk was spoiled (1) or good (0).

The model asks one question: **is the temperature above a threshold?** If yes, it predicts 1. If no, it predicts 0. The threshold is its only parameter.

Which thresholds should we try? Between two neighbouring temperatures, every threshold gives the same answers. So one try halfway between each pair is enough.

```anim Seven tanks, six possible thresholds
t = np.array([3.1, 3.8, 4.4, 5.2, 6.0, 6.7, 7.9]); y = np.array([0, 0, 0, 1, 0, 1, 1])
F("Seven tanks, sorted by temperature. Warm milk is spoiled more often, but not always.", T("temperature and label"), P("°C", t), P("spoiled", y))
F("Six thresholds, each one halfway between two neighbours.", T("(t[1:] + t[:-1]) / 2"), P("thresholds", (t[1:] + t[:-1]) / 2))
for c, s in ((3.45, "Try 3.45. Almost every tank is flagged. Three good tanks are wrong."), (4.8, "Try 4.8. Only the good tank at 6.0 is wrong. One mistake."), (5.6, "Try 5.6. Now the spoiled tank at 5.2 is missed as well. Two mistakes.")):
    p = (t > c).astype(int); F(s, T(f"t > {c}"), P("prediction", p), P("spoiled", y, hl=p != y))
e = np.array([((t > c).astype(int) != y).sum() for c in (t[1:] + t[:-1]) / 2])
F("The mistakes for all six thresholds. The smallest number is 1, first reached at 4.8.", T("mistakes for each threshold"), P("mistakes", e, mark=e == 1))
```

Two thresholds make only one mistake: 4.8 and 6.35. We need a rule for ties, for example "take the smaller one". But look at what the mistakes *are*. With 4.8, the dairy checks one good tank for nothing. With 6.35, it sends out one spoiled tank. The count is the same, the damage is not. Lesson 4 shows how to include such costs.

!def Threshold | A fixed limit that turns a number into a decision: values above it get one class, all other values get the other class. (From lesson 3 on, a value equal to the threshold also counts as "yes".)

?check | Why is it enough to try one threshold between two neighbouring values? | All thresholds in that gap give the same predictions | A computer cannot store more thresholds | The halfway point is always the true limit | Thresholds in the same gap give different predictions, but the average of them is best | 0 | No example lies inside the gap, so moving the threshold there changes no prediction.

---
Now the same steps in code. The model has three parts: **fit** finds the threshold, **predict** uses it, and **score** counts how often it is right.

```python
import numpy as np

class ThresholdModel:
    def fit(self, x, y):
        v = np.unique(x)                                   # sorted, without repeats
        candidates = (v[1:] + v[:-1]) / 2                  # halfway points
        mistakes = [((x > c).astype(int) != y).sum() for c in candidates]
        self.threshold = candidates[np.argmin(mistakes)]   # first of the smallest
        return self

    def predict(self, x):
        return (x > self.threshold).astype(int)

    def score(self, x, y):
        return (self.predict(x) == y).mean()

temp = np.array([3.1, 3.8, 4.4, 5.2, 6.0, 6.7, 7.9])
spoiled = np.array([0, 0, 0, 1, 0, 1, 1])
model = ThresholdModel().fit(temp, spoiled)
print("threshold:", model.threshold.round(2))
print("two new tanks, 4.0 and 5.5 degrees:", model.predict(np.array([4.0, 5.5])))
print("share right on the seven tanks:", round(model.score(temp, spoiled), 3))
```

Six of seven tanks are right, which is 0.857. This share is called the **accuracy**. `predict` needs only the temperature, because tomorrow's tank has no label yet.

!formula Accuracy | accuracy = right ÷ n. Here `right` is the number of cases where the prediction equals the label, and n is the number of all cases. In code: `(prediction == y).mean()`.

!def Accuracy | The number of right predictions divided by the number of all predictions.

?check | What does `predict` need for a new tank? | The label of the new tank | All old tanks and their labels | Its temperature, its label and the share of right predictions so far | Its temperature and the learned threshold | 3 | The threshold holds everything this model learned. The label is what we want to find out.

---
At work you rarely write the model yourself. **scikit-learn** is a free and widely used Python library. Its models follow the same three steps, with the same names.

A model with one question is called a **decision stump**: a decision tree with depth 1. Lesson 10 explains trees. Here we only check that it agrees with us.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
temp = np.array([3.1, 3.8, 4.4, 5.2, 6.0, 6.7, 7.9])
spoiled = np.array([0, 0, 0, 1, 0, 1, 1])

X = temp.reshape(-1, 1)                          # 7 rows, 1 column
print("shape of temp:", temp.shape, " shape of X:", X.shape)
model = DecisionTreeClassifier(max_depth=1)      # 1. choose a model
model.fit(X, spoiled)                            # 2. learn
print("threshold:", model.tree_.threshold[0].round(2))
print("new tanks:", model.predict([[4.0], [5.5]]))   # 3. predict
print("accuracy:", round(model.score(X, spoiled), 3))
```

The threshold, the predictions and the accuracy are the same as ours.

!warn A flat column is not a table | `X` needs rows and columns, even for one feature. A flat list of numbers gives the error "Expected 2D array". Use `reshape(-1, 1)`, or `df[["temp"]]` with two pairs of brackets.

New data also needs **the same columns in the same order** as the training data.

The tree does not count mistakes. It measures how mixed each side is, so on other data its threshold can differ a little from ours.

?check | `model.fit(df["temp"], y)` gives the error "Expected 2D array". What is the fix? | Sort the temperatures first | Remove the label `y` | Use `df[["temp"]]` | Convert every temperature to a whole number and then call `fit` a second time | 2 | Two pairs of brackets give a table with one column. One pair gives a flat column.

---
Because all models share this pattern, you can change the model by changing one line. A factory has 600 pumps with three features. The label says whether a pump needed a repair in the next month. We hold back 150 pumps for the check. The next topic explains why.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(4)
n = 600
heat = rng.normal(60, 12, n).round(1)            # degrees
age = rng.integers(0, 20, n)                     # years
noise = rng.uniform(1, 9, n).round(1)            # vibration
risk = 0.08 + 0.84 / (1 + np.exp(-(heat - 66) / 4))
repair = (rng.random(n) < risk).astype(int)
X = np.column_stack([heat, age, noise])
X_old, X_new, y_old, y_new = X[:450], X[450:], repair[:450], repair[450:]

for model in [DecisionTreeClassifier(max_depth=1), LogisticRegression(max_iter=1000)]:
    model.fit(X_old, y_old)
    print(f"{type(model).__name__:23} accuracy on new pumps: {model.score(X_new, y_new):.3f}")
stump = DecisionTreeClassifier(max_depth=1).fit(X_old, y_old)
print("the stump asks: feature", stump.tree_.feature[0], ">", stump.tree_.threshold[0].round(1))
```

Feature 0 is the heat. The stump tried all three columns and found the only one that matters in this invented data.

!real A factory and its machines | A factory can use such a model to choose which pumps the service team checks first. Its value comes from checking the right pumps before they stop.

```figure Mistakes on 450 pumps for every heat threshold: too low and too high are both bad
rng = np.random.default_rng(4); n = 600; heat = rng.normal(60, 12, n).round(1); rng.integers(0, 20, n); rng.uniform(1, 9, n); r = (rng.random(n) < 0.08 + 0.84 / (1 + np.exp(-(heat - 66) / 4))).astype(int); h, r = heat[:450], r[:450]
v = np.unique(h); c = (v[1:] + v[:-1]) / 2; e = np.array([((h > k).astype(int) != r).sum() for k in c]); b = e.argmin(); fig, ax = plt.subplots(figsize=(6.2, 3)); ax.plot(c, e, color="#2F5BD3", lw=2); ax.scatter([c[b]], [e[b]], color="#1F8A4F", s=55, zorder=3)
ax.text(c[b], e[b] - 38, f"best: {c[b]:.1f}°, {e[b]} mistakes", ha="center", fontsize=9, color="#1F8A4F"); ax.text(33, 160, "almost all\nflagged", fontsize=9, color="#16171B", va="center"); ax.text(86, 215, "almost none\nflagged", fontsize=9, color="#16171B", ha="center"); ax.set_ylim(0, 310); ax.set_xlabel("threshold for the heat (degrees)"); ax.set_ylabel("mistakes"); ax.spines[["top", "right"]].set_visible(False)
```

On this data the two models are close: 0.033 is only 5 of the 150 new pumps. When a simple model and a complex one are equally good, prefer the simple one: people can check it, explain it and repair it.

?check | How do you try a different scikit-learn model on the same data? | Change the line that creates the model | Write new code for fit and predict | Prepare a new table for each model | Download the data once more | 0 | The models share the same methods, so only the line that creates the model changes.

!key Every model follows the same pattern | `fit(X, y)` learns from old cases, `predict(X)` answers for new ones, `score(X, y)` measures how good the answers are. Only the line that creates the model changes.

---
drill | first

=== honest | Did it learn, or only memorise?
A student who memorises old exam answers gets 100% on the old exam and fails the new one. Models can do the same. Here is a "model" that stores every past case and looks it up. For a case it has not seen, it answers 0.

```python
import numpy as np
rng = np.random.default_rng(1)
age = rng.integers(18, 80, 400)
income = rng.integers(15, 90, 400)                 # thousands a year
buys = (rng.random(400) < np.where(income > 50, 0.8, 0.2)).astype(int)
old, new = slice(0, 300), slice(300, 400)

memory = {}
for a, i, b in zip(age[old], income[old], buys[old]):
    memory[(int(a), int(i))] = int(b)              # store every case

def look_up(part): return np.array([memory.get((int(a), int(i)), 0)
                                    for a, i in zip(age[part], income[part])])
def simple(part): return (income[part] > 50).astype(int)
for name, model in [("memory", look_up), ("simple rule", simple)]:
    print(f"{name:12} old cases: {(model(old) == buys[old]).mean():.3f}"
          f"   new cases: {(model(new) == buys[new]).mean():.3f}")
```

The memory is nearly perfect on the old cases and poor on the new ones. The simple rule loses much less, because it caught the real pattern: income matters.

Doing well on new cases is called **generalising**. It is what counts: the old answers are known already.

!def Generalise | A model generalises when it predicts well on new cases that come from the same source as its training examples but were not used in training.

!def Overfitting | A model overfits when it fits accidents of its training examples as well as the real pattern, so that its error on new cases is clearly larger than its error on the training examples.

?check | A model is right for 99% of the training cases and 64% of new cases. What happened? | It generalises very well | The new cases have wrong labels | It has overfitted | It needs to be trained for longer on exactly the same cases until it reaches 100% | 2 | A large gap between old and new cases shows that the model learned accidents of the training data.

---
You cannot wait for next month's data to test a model. The solution is simple: **hide a part of the data you have.** Train on one part, the **training set**. Check on the other, the **test set**. Shares of 20% to 30% for the test are common.

```anim Splitting six rows by hand
o = np.array([4, 0, 5, 2, 1, 3]); d = pd.DataFrame({"km": [2, 9, 4, 7, 3, 8], "late": [0, 1, 0, 1, 0, 1]}); c = lambda k: np.array([[i in k] * 2 for i in range(6)])
F("Six past deliveries. We want to keep two of them hidden.", T("6 rows"), P("data", d))
F("Mix the row numbers. Without this, the last rows could all come from the same day or the same city.", T("rng.permutation(6)"), P("mixed order", o))
F("The first two numbers become the test set: rows 4 and 0.", T("test = order[:2]"), P("mixed order", o, hl=[(0, 0), (0, 1)]), P("data", d, hl=c([4, 0])))
F("The other four rows are for training. The model sees only these.", T("model.fit(train)"), P("train", d.iloc[o[2:]]))
F("At the end, predict the two hidden rows and compare with their labels.", T("model.score(test)"), P("test", d.iloc[o[:2]], mark=np.ones((2, 2), bool)))
```

In scikit-learn, `train_test_split` does this in one line. We use it to compare a tree that may ask as many questions as it wants with the stump that asks only one.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(4)
n = 600
X = np.column_stack([rng.normal(60, 12, n), rng.integers(0, 20, n), rng.uniform(1, 9, n)]).round(1)
risk = 0.08 + 0.84 / (1 + np.exp(-(X[:, 0] - 66) / 4))
y = (rng.random(n) < risk).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
print("training rows:", len(X_train), " test rows:", len(X_test))
for name, depth in [("no limit", None), ("one question", 1)]:
    m = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_train, y_train)
    print(f"{name:13} train {m.score(X_train, y_train):.3f}   test {m.score(X_test, y_test):.3f}")
```

`random_state=0` makes the split repeatable. `stratify=y` keeps the same share of each class in both parts.

!def Training set | The part of the available examples that is used to find the parameters of a model.

!def Test set | The part of the available examples that is kept away from training and from all choices, and is used once at the end to estimate how the model does on new cases.

?check | Why mix the rows before splitting? | It makes the training faster | The end of the table may differ from its start | Models cannot read rows that are in order | It increases the number of rows | 1 | Tables are often sorted by date, place or result. Without mixing, the two parts could contain different kinds of case.

---
```figure The big tree wins on old pumps and loses on new ones
fig, ax = plt.subplots(figsize=(6.2, 2.9)); x = np.arange(3)
from sklearn.tree import DecisionTreeClassifier; from sklearn.model_selection import train_test_split
rng = np.random.default_rng(4); n = 600; X = np.column_stack([rng.normal(60, 12, n), rng.integers(0, 20, n), rng.uniform(1, 9, n)]).round(1); y = (rng.random(n) < 0.08 + 0.84 / (1 + np.exp(-(X[:, 0] - 66) / 4))).astype(int)
a, b, c, d = train_test_split(X, y, test_size=.25, random_state=0, stratify=y); M = [DecisionTreeClassifier(max_depth=k, random_state=0).fit(a, c) for k in (1, None)]
tr = [100 * (1 - c.mean())] + [100 * m.score(a, c) for m in M]; te = [100 * (1 - d.mean())] + [100 * m.score(b, d) for m in M]
ax.bar(x - .19, tr, .36, color="#B9BDC7", label="training pumps"); ax.bar(x + .19, te, .36, color="#2F5BD3", label="new pumps")
for i in range(3): ax.text(i - .19, tr[i] + 2, f"{tr[i]:.0f}%", ha="center", fontsize=9); ax.text(i + .19, te[i] + 2, f"{te[i]:.0f}%", ha="center", fontsize=9, color="#2F5BD3", weight="bold")
ax.set_xticks(x, ["always\n“no repair”", "tree with\none question", "tree without\na limit"], fontsize=9); ax.set_ylim(0, 138); ax.set_yticks([0, 50, 100]); ax.set_ylabel("right (%)"); ax.legend(fontsize=8.5, frameon=False, ncol=2, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
```

The left pair of bars is the **baseline**. It ignores the features and always gives the most common answer. Compare every model with it.

```python
import numpy as np
from sklearn.dummy import DummyClassifier
rng = np.random.default_rng(0)
fraud = (rng.random(5000) < 0.02).astype(int)          # about 2% of card payments
X = rng.normal(size=(5000, 3))                         # features with no information
lazy = DummyClassifier(strategy="most_frequent").fit(X[:4000], fraud[:4000])
print("accuracy:", round(lazy.score(X[4000:], fraud[4000:]), 3))
print("fraud cases found:", int(lazy.predict(X[4000:]).sum()), "of", int(fraud[4000:].sum()))
```

!warn High accuracy with no value | This lazy model looks excellent and finds nothing. When one class is rare, write the baseline next to the accuracy and count the rare cases that were found. Lessons 4 and 14 give better measures.

For regression, the baseline is the average of the training labels: "every home uses the average".

!def Baseline | A very simple prediction method that uses no features, such as always giving the most common class or the average label. A model must beat it to be useful.

?check | 90% of parcels arrive on time. A model that predicts late parcels has 90% accuracy. What do you think? | It is a very good model | It finds 90% of the late parcels | It is wrong, because no real model can be right for so many of the parcels | It is no better than always saying "on time" | 3 | The baseline already reaches 90%. The model adds nothing that accuracy can show.

---
A test score is an estimate, not the exact truth. With few test rows, luck plays a large part. Take a model that is really right in 80% of all cases, and test it again and again on new test sets of different sizes:

```python
import numpy as np
rng = np.random.default_rng(5)
for rows in [20, 100, 1000]:
    scores = (rng.random((2000, rows)) < 0.80).mean(axis=1)    # 2,000 separate tests
    low, high = np.percentile(scores, [2.5, 97.5])
    print(f"{rows:5} test rows: 95% of the scores lie between {low:.2f} and {high:.2f}")
```

```figure The same model, tested 2,000 times: small tests give unreliable scores
rng = np.random.default_rng(5); fig, ax = plt.subplots(figsize=(6.2, 2.7)); L = []
for i, (r, c) in enumerate([(20, "#8A92A6"), (100, "#2F5BD3"), (1000, "#16171B")]):
    s = 100 * (rng.random((2000, r)) < .8).mean(1); lo, hi = np.percentile(s, [2.5, 97.5]); ax.plot([lo, hi], [2 - i] * 2, color=c, lw=9, solid_capstyle="butt"); ax.text((lo + hi) / 2, 2 - i + .24, f"{lo:.0f}% to {hi:.0f}%", ha="center", fontsize=9, color=c, bbox=dict(fc="white", ec="none", pad=1)); L.append(f"{r:,} rows")
ax.axvline(80, color="#B42318", lw=1.3, ls="--", zorder=0); ax.text(80.7, -.62, "true value: 80%", fontsize=9, color="#B42318"); ax.set_yticks([2, 1, 0], L, fontsize=9); ax.set_ylim(-.8, 2.6); ax.set_xlim(55, 100); ax.set_xlabel("accuracy in one test (%)"); ax.spines[["top", "right"]].set_visible(False)
```

So with 20 test rows, a model with 85% is not clearly better than one with 75%.

Three more rules keep a test honest:

1. **Use the test set once, at the end.** The best of 50 test scores is partly luck. Lesson 4 adds a third part of the data for choosing.
2. **Split before you prepare anything.** Do not calculate averages or choose features with the test rows. Lesson 5 shows how.
3. **If the model will predict the future, test on later dates.** Train on January to September and test on October.

!def Data leakage | The use of information in building or testing a model that will not be available when the model makes real predictions. It makes the measured result better than the true one.

?check | A model will forecast next month's sales. Which test is honest? | Mix all months, then split | Train on earlier months, test on the latest | Test on the training months | Train on all the months, then test on the three with the best results so far | 1 | In real use the model only knows the past. The test must have the same form.

!key Four habits of an honest test | Hide test rows before doing anything else. Compare with a baseline. Use the test set once. Test on later dates if the model will predict the future.

---
drill | honest

=== workflow | From a question to a model people use
Fitting a model can take one line of code. Around that line there is much more work. Engineers at Google wrote that in many real systems only a tiny part of the code does the learning (see the sources). A machine learning project has eight steps. People who know the business lead the first and the last ones, so knowledge from another job is useful here:

| Step | What you ask |
|---|---|
| 1. Decision | who will do what differently after a prediction? |
| 2. Label and features | what exactly do we predict, and what is known at that moment? |
| 3. Data | are the examples correct, recent and like the future cases? |
| 4. Split | which rows stay hidden, and how? |
| 5. Baseline | how good is the simplest answer, or today's rule? |
| 6. Model | does a model beat it clearly, on data for choosing? |
| 7. Test and decide | is it good enough on the hidden rows, for all groups of people? |
| 8. Use and watch | who acts on it, and is it still right next month? |

It is a loop. Bad results in step 7 often send you back to step 2 or 3.

Write step 1 as one sentence before you open the data: "Every afternoon, the reception team calls the 30 patients with the highest risk for the next day." If you cannot write that sentence, talk to the people who asked.

?check | The first model is not better than the baseline. What is usually the best next step? | Look again at the label, the features and the data | Buy a faster computer | Report the training score | Try more and more complex models on the test set until one of them has a good score | 0 | Better examples and features often help more than a more complex model. Searching on the test set only finds luck.

---
Where do projects fail? A common technical reason is a feature that will not exist in real use. A web shop wants to know, **when an order is placed**, whether it will be returned. The table has a column `label_printed`: was a return label printed?

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(6)
n = 1000
price = rng.uniform(10, 200, n).round(2)
returned = (rng.random(n) < np.where(price > 120, 0.80, 0.10)).astype(int)
label_printed = np.where(rng.random(n) < 0.98, returned, 0)     # filled in AFTER the order
y_train, y_test = returned[:750], returned[750:]

both = np.column_stack([price, label_printed])
m = DecisionTreeClassifier(max_depth=1).fit(both[:750], y_train)
print("test accuracy with the column: ", round(m.score(both[750:], y_test), 3))
today = both[750:].copy()
today[:, 1] = 0                                                 # at order time: always empty
print("the same model at order time:  ", round(m.score(today, y_test), 3))
print("baseline, 'never returned':    ", round((y_test == 0).mean(), 3))
m = DecisionTreeClassifier(max_depth=1).fit(price[:750, None], y_train)
print("honest model with price only:  ", round(m.score(price[750:, None], y_test), 3))
```

The test did not catch the problem, because the test rows had the same column filled in. In real use, the "excellent" model is only the baseline. **If a score looks too good, search for a leak.**

Other reasons are less technical:

- Nobody can act on the prediction, or it arrives too late.
- The label measures something else. "Complaints" is not the same as "unhappy customers": many unhappy people say nothing.
- Nobody is responsible for the model after the launch.

?check | A first model reaches 99% on a hard problem. What should you do first? | Launch it before others do | Remove half of the test rows | Give the model more features so that the last one percent can be reached as well | Check whether a feature is filled in after the result | 3 | Such a score often comes from a column that contains the answer. Ask when each value is written.

---
Sometimes the right answer is **no machine learning**. Use something simpler when:

| Situation | Better choice |
|---|---|
| the rule is known: tax, a legal age limit | write the rule |
| there are very few examples | collect data first |
| nobody acts on the prediction | do not build it |
| one mistake can cause serious harm and nobody checks | keep the decision with a person |
| you must know *why* something happens | an experiment (Data Science lesson 7) |
| a simple rule is almost as good | use the simple rule |

For the last row, count the value. A shop phones customers who may cancel. A call costs 3 euros. If the customer really planned to cancel, it keeps 20 euros on average. The numbers are invented.

!formula Monthly value of a plan | value = found × gain − actions × cost − running cost. Here `found` is the number of cancellers reached, `gain` is what one of them is worth on average, `actions` is the number of calls and `cost` is the price of one call.

```python
plans = {   # per month: calls, calls that reach a real canceller, monthly running cost
    "call nobody":          (0, 0, 0),
    "call everybody":       (2000, 200, 0),
    "simple rule":          (400, 120, 0),
    "machine learning":     (400, 140, 900)}
for name, (calls, hits, running) in plans.items():
    value = hits * 20 - calls * 3 - running
    print(f"{name:17} {hits:4} cancellers reached   value {value:6} euros a month")
```

The model finds more cancellers than the simple rule, but in this small shop it does not earn its running cost. In a shop ten times as large, with the same running cost, it would win: 15,100 euros against 12,000. The value depends on the business, not only on the model.

?check | A simple rule gives almost the same result as a complex model. What is the sensible choice? | The complex model, since it is modern | Neither of them | The simple rule, unless the small gain is worth the extra cost | Both together, and take the average | 2 | A model costs time to build, run and watch. The extra gain must pay for that.

---
A model learns the world as it was. The world changes, the model does not. A gym learned that members who stay away for more than 15 days often leave. In month 7 the gym starts online classes. Now many people stay away from the building and are still happy members.

```python
import numpy as np
rng = np.random.default_rng(9)
limit = 15                                       # learned before month 1
for month in range(1, 11):
    away = rng.integers(0, 41, 400)              # days since the last visit
    real_limit = 15 if month < 7 else 30         # online classes start in month 7
    leaves = (rng.random(400) < np.where(away > real_limit, 0.85, 0.10)).astype(int)
    accuracy = ((away > limit).astype(int) == leaves).mean()
    print(f"month {month:2}: {accuracy:.2f}", "<- check the model" if accuracy < 0.80 else "")
```

```figure The model did not change, but the world did
rng = np.random.default_rng(9); A = []
for m in range(1, 11): a = rng.integers(0, 41, 400); l = (rng.random(400) < np.where(a > (15 if m < 7 else 30), .85, .10)).astype(int); A.append(100 * ((a > 15).astype(int) == l).mean())
x = np.arange(1, 11); fig, ax = plt.subplots(figsize=(6.2, 2.8)); ax.plot(x, A, color="#16171B", lw=1.6); ax.scatter(x[:6], A[:6], color="#2F5BD3", s=36, zorder=3); ax.scatter(x[6:], A[6:], color="#B42318", s=36, zorder=3); ax.axhline(80, color="#8A92A6", ls="--", lw=1.2); ax.text(1, 76, "alarm limit: 80%", fontsize=9, color="#16171B"); ax.axvline(6.5, color="#B9BDC7", lw=1.2); ax.text(6.6, 95, "online classes start", fontsize=9)
ax.set_ylim(45, 100); ax.set_xticks(x); ax.set_xlabel("month"); ax.set_ylabel("right (%)"); ax.spines[["top", "right"]].set_visible(False)
```

This change is called **drift**. Nothing warns you before month 7. So a model in use needs an owner, a regular check against the real results, and a plan: learn again from recent data, or go back to the simple rule.

!def Drift | A change over time in the features, or in how they relate to the label, after a model was trained. It can make the model's predictions worse.

?check | A model worked well for a year and now makes many mistakes. The code is the same. What is the most likely cause? | The world changed after the training | The computer became slower | The model forgot its parameters | The test set was used only once | 0 | The parameters stay the same, but customers, prices or processes change. This is drift.

---
An average score can hide that one group carries more of the mistakes. A clinic uses a rule to decide who gets a reminder call. Compare patients from the city and from the villages:

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(12)
n = 2000
area = np.where(rng.random(n) < 0.8, "city", "village")
wait = rng.integers(1, 61, n)
real_limit = np.where(area == "city", 20, 5)          # villagers miss visits sooner
missed = (rng.random(n) < np.where(wait > real_limit, 0.95, 0.05)).astype(int)
called = (wait > 20).astype(int)                      # the rule, learned mostly from the city
df = pd.DataFrame({"area": area, "right": called == missed, "missed": missed, "called": called})
print("right for all patients:", round(df["right"].mean(), 3))
print("right by area:         ", df.groupby("area")["right"].mean().round(3).to_dict())
no_show = df[df["missed"] == 1]
print("missed visits that got a call:", no_show.groupby("area")["called"].mean().round(3).to_dict())
```

The overall number looks fine. But the rule is right much less often for the villages, and villagers who need a call get it less often. The rule was learned mostly from the city, so it fits the city.

!real A hospital and its reminder calls | A hospital can use a prediction to offer help, such as a call or a lift to the clinic. The same prediction could be used against a patient, for example to give a worse appointment. The model is the same, the effect on people is not.

Before a launch, ask:

1. **Who is affected**, and is any group clearly worse off? Check each group on its own.
2. **What happens after a mistake?** Can the person object and get a second look by a human?
3. **Is it allowed?** Health, credit, jobs and insurance have special rules in many countries. Ask the people who know the law.

Removing the column `area` does not solve the problem by itself, because other columns can carry the same information. See Data Science lesson 18.

?check | A model is right for 88% of all patients. What else should you check before using it? | Whether the number can be rounded up | Whether the colours of the report are correct | How right it is for each group of patients | Nothing else | 2 | A good average can hide a group with many more mistakes.

!key A model is one part of the work | Start with a decision, use only what is known at that moment, beat a simple rule by enough to pay the costs, check every group of people, and keep watching after the launch.

---
drill | workflow

=== mistakes | Mistakes to watch for
- **Starting with a model instead of a decision.** Write down who will do what with the prediction.
- **Using a feature from the future.** Ask when each value is written into the table.
- **Giving scikit-learn a flat column.** `X` needs rows and columns: `df[["temp"]]`.
- **Reporting the training score.** Only hidden rows show how the model does on new cases.
- **Choosing with the test set.** The best of many test scores is partly luck.
- **Trusting a small test.** 20 rows cannot separate 75% from 85%.
- **Launching and leaving.** Watch the results, and check every group of people.

=== summary | Summary
| Idea | Remember |
|---|---|
| machine learning | data and known answers in, a rule out |
| feature, label | known before; the answer you want |
| training | search for the parameters with the smallest error |
| regression | the label is an amount |
| classification | the label is a category, even if it is written as a number |
| unsupervised | no label: groups, maps, unusual cases |
| scikit-learn | `fit(X, y)`, `predict(X)`, `score(X, y)` |
| overfitting | great on old cases, poor on new ones |
| test set | hidden rows, used once |
| baseline | most common class, or the average |
| leakage | information that is missing in real use |
| drift | the world changes, the model does not |

**Interview questions.** *What is machine learning, in one sentence?* Finding a rule from examples, so that it works on new cases, instead of writing the rule by hand. *Why do you need a test set?* The training score also rewards memorising. Hidden rows show how the model does on new cases. *Your model has 97% accuracy. Is it good?* I compare it with the baseline, look at which mistakes it makes, and check for leaks. *What is overfitting, and how do you see it?* The model learned accidents of the training data; the training score is much better than the test score. *When would you not use machine learning?* When the rule is known, when there are too few good examples, when nobody acts on the result, or when a simple rule is nearly as good. *A model gets worse after the launch. Why?* Usually drift: new behaviour or new processes. I compare recent data with the training data and train again if needed.

---
**Exam practice.** Write your answer first, then open the model answer.

?write | Define the terms feature and label, and give one example of each for a model that predicts late deliveries. (short) | A feature is an input variable that is known when the prediction is needed, for example the distance in kilometres. The label is the output variable that the model learns to predict, here whether the delivery was late (1) or on time (0).
?write | State the difference between regression and classification. Why is a label with the values 1, 2 and 3 not always regression? (short) | In regression the label is an amount, and the size of an error has a meaning. In classification the label is a category. If 1, 2 and 3 are only codes, for example for bus, tram and train, the distances between them mean nothing, so the task is classification.
?write | A model has 96% accuracy on the test set. The most common class makes up 96% of the test rows. What can you conclude? (short) | The model is no better than the baseline that always predicts the most common class, at least as far as accuracy shows. It may have found none of the rare cases, so count how many of them it found.
?write | What is data leakage? Give one example. (short) | Data leakage is the use of information in building or testing a model that will not be available when it makes real predictions. Example: predicting at the time of an order whether it will be returned, with a column that says whether a return label was printed. The test result is then too good, and the model fails in real use.
?write | Explain how a model with one threshold is trained, and why it must then be tested on hidden rows. (long) | Sort the different values of the feature and take the points halfway between neighbours as candidates. For each one, predict 1 above it and 0 otherwise, and count the predictions that differ from the label. Keep the candidate with the fewest mistakes. It was chosen because it fits these rows, so its result on them is too good. Therefore some rows are hidden before training. The accuracy on them estimates the accuracy on new cases and is compared with a baseline. They are used once, because choosing between models with them would make the result too good again.
?write | A hospital wants a model that predicts which patients will miss an appointment. Describe the steps from the question to daily use, and name two risks for patients. (long) | Write down the decision: who calls which patients, and when. Define the label (missed or came) and use only features known on the day of the call. Check the records. Hide the latest months as a test set. Measure a baseline and the present rule. Train a simple model, choose settings without the test set, and test once. Compare its value with its cost. After the launch, compare predictions with results each month to notice drift. First risk: the model may be wrong more often for one group, so check each group. Second risk: the prediction may be used against patients, for example to give them worse appointments.

---
**Sources and further reading.** All examples and data in this lesson are our own. These pages support the ideas.

- Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani and Jonathan Taylor, *An Introduction to Statistical Learning, with Applications in Python*, 2023, free PDF on the authors' page: [statlearning.com](https://www.statlearning.com/). A textbook for this course: regression, classification, resampling, trees and unsupervised learning.
- *Dive into Deep Learning*, chapter "Introduction": [d2l.ai](https://d2l.ai/chapter_introduction/index.html). Features, labels, parameters, the kinds of learning, and training and test sets.
- Martin Zinkevich, *Rules of Machine Learning*, Google for Developers: [developers.google.com](https://developers.google.com/machine-learning/guides/rules-of-ml). Starting without machine learning (rule 1) and testing on later data (rule 33).
- scikit-learn developers, *Getting Started*: [scikit-learn.org](https://scikit-learn.org/1.6/getting_started.html). The fit and predict pattern and the shape of `X` and `y`.
- scikit-learn developers, *Common pitfalls and recommended practices*: [scikit-learn.org](https://scikit-learn.org/1.6/common_pitfalls.html). Data leakage, and splitting before any preparation.
- D. Sculley and others (Google), *Hidden Technical Debt in Machine Learning Systems*, NIPS 2015: [proceedings.neurips.cc](https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf). How small the learning code is in a real system, and why models need watching.

**A paper to read now.** Pedro Domingos, *A Few Useful Things to Know About Machine Learning*, Communications of the ACM, 2012: [homes.cs.washington.edu](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf). A published article of about ten pages, not a preprint.

- **Why it matters:** it collects practical lessons that books often leave out. Its second lesson is the centre of this one: only the result on new cases counts.
- **Three words to know first:** a *classifier* is a model that returns a class. A *learner* is the method that produces a model from examples. *Cross-validation* means testing several times, each time with a different hidden part.
- **How to read it:** read the parts on generalisation, on overfitting and on features first. Leave many dimensions and theory until lessons 7 and 24. After each part, write one sentence in your own words.

=== exam | Machine learning basics exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: find the late deliveries
A courier company wants to warn customers when a delivery will probably be late. You build the first model: one question about one feature, tested on hidden rows and compared with a baseline. Use only NumPy and pandas. `df` is a DataFrame with numeric feature columns and the label column `late` (1 = late, 0 = on time).

1. `split(df, share=0.25, seed=0)`: a tuple `(train, test)` of DataFrames. Mix the row positions with `np.random.default_rng(seed).permutation(len(df))`. The first `round(len(df) * share)` positions are the test rows, the others are the training rows. Keep the mixed order, and do not change the index labels.
2. `baseline(train, test)`: the share of test rows that are right if you always predict the most common label of `train`. If both labels are equally common in `train`, predict 0. Round to 3.
3. `fit_rule(train, features)`: the best rule of the form "late if the value is **greater than** the threshold", as a dictionary such as `{"feature": "km", "threshold": 7.25, "mistakes": 3}`. `features` is a list of column names. The thresholds to try are the points halfway between neighbouring *different* values of a feature. Choose the rule with the fewest mistakes on `train`. For equal mistakes, take the feature that comes first in `features`, then the smaller threshold. Round the threshold to 3 only in the result. A feature with only one distinct value is skipped, and at least one feature will have two or more.
4. `predict(rule, df)`: a list of 0 and 1 in the order of the rows, 1 if the value is greater than the threshold in `rule`.
5. `by_group(rule, df, column)`: a dictionary from each value of `column` to the share of right predictions in that group, rounded to 3.
6. `report(df, features, share=0.25, seed=0)`: split, fit the rule on the training rows only, and return a text such as `"Late if km > 7.25: 82.0% right on new deliveries, baseline 61.0%. Use it."` Take the accuracy on the test rows, rounded to 3, and the number from `baseline`. Show the threshold as it is in the rule, and both shares in percent with one decimal. If `round(accuracy - baseline, 3)` is at least 0.05, end with `Use it.`, otherwise with `Keep the baseline.` The limit of 0.05 is only a rule for this exercise: with so few test rows, such a gap can be luck. Lesson 4 shows how to check.

project | latedeliveries
