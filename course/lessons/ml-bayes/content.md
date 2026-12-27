=== why | Three thousand messages before lunch
An energy company receives thousands of messages a day in one inbox. Some are urgent: "There is no power in our street." Others can wait: "Please correct my new address." Three teams answer them, and today a person reads each message and passes it on. On a stormy morning, a family without heating waits behind forty questions about bills.

The company wants a program that sends each message to the right team at once. It has old messages, and it knows which team dealt with each one. That is **classification**, as in lesson 3. But here the input is text, the examples are few, and the answer must come in milliseconds.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
messages = ["no power since this morning", "power cut in our street", "lights went off again",
            "my bill is too high", "wrong amount on the bill", "please send the bill again",
            "we are moving next month", "new address from june", "moving to a new flat"]
teams = ["outage"] * 3 + ["billing"] * 3 + ["moving"] * 3
counter = CountVectorizer()
model = MultinomialNB().fit(counter.fit_transform(messages), teams)
for text in ["the power is off in our flat", "is the amount on my bill wrong"]:
    p = model.predict_proba(counter.transform([text]))[0]
    print(text, "->", dict(zip(model.classes_.tolist(), p.round(2).tolist())))
```

The model learned from nine invented messages, in one pass, and only by **counting words**. It never saw these two sentences before, and both go to the right team.

This is **naive Bayes**, a simple and fast first model for text. In this lesson you build it by hand, piece by piece: the rule, the "naive" shortcut, a repair for missing words, and versions for text and for numbers. You will also see its main weakness: it is often much too sure of itself.

!def Naive Bayes | A probabilistic classifier that applies Bayes' rule and assumes that the features are conditionally independent given the class. It predicts the class with the largest product of prior and likelihoods.

?check | What does naive Bayes learn from the old messages? | A list of rules that an expert wrote for each team | How often each word appears in each team's messages | The full text of every message, so that it can look for the most similar one later | The order in which the messages arrived | 1 | Training is counting: how common the teams are, and how common each word is for each team.

=== rule | Bayes' rule as a classifier
Start with one clue. An inbox has 1,000 old messages: 200 spam and 800 normal. The word "prize" is in 80 of the spam messages and in 16 of the normal ones. A new message contains "prize". Is it spam?

Count only the messages with the word: 80 + 16 = 96. Of these, 80 are spam, so the chance is 80 / 96 = 83%.

Bayes' rule gives the same answer from three parts. Each has a name that you will meet everywhere:

- the **prior**: how common the class is before you look at the clue, here 200 / 1,000 = 0.2 for spam;
- the **likelihood**: how common the clue is inside that class, here 80 / 200 = 0.4;
- the **posterior**: how probable the class is after you have seen the clue.

!formula Bayes' rule for a classifier | `P(c given x) = P(c) × P(x given c) / S`. Here c is a class, x is the observed clue, P(c) is the prior, P(x given c) is the likelihood, and S is the sum of P(c) × P(x given c) over all classes. The top line alone is the score of the class.

```python
spam, normal = 200, 800                  # messages of each kind
prize_in_spam, prize_in_normal = 80, 16  # how many of them contain "prize"

by_counting = prize_in_spam / (prize_in_spam + prize_in_normal)

prior = {"spam": spam / 1000, "normal": normal / 1000}
likelihood = {"spam": prize_in_spam / spam, "normal": prize_in_normal / normal}
score = {c: prior[c] * likelihood[c] for c in prior}
total = sum(score.values())
print("scores:   ", {c: round(s, 3) for c, s in score.items()}, " total:", round(total, 3))
print("posterior:", {c: round(s / total, 3) for c, s in score.items()})
print("counting: ", round(by_counting, 3))
```

Both ways give **83.3%**. Data Science lesson 5 used the rule for one medical test. A classifier uses it for every class and picks the class with the highest posterior.

!def Prior | The probability of a class before any feature is observed. It is usually estimated by the share of that class in the training data.

!def Likelihood | The probability of the observed feature value given a class. For a yes/no feature it is estimated by the share of rows in that class that have the feature.

!def Posterior | The probability of a class given the observed features. It equals prior × likelihood, divided by the sum of these products over all classes.

?check | 40% of spam messages contain "prize". Which part of Bayes' rule is this number? | The prior of spam | The posterior of spam | The share of all messages that are spam and that also contain this word | The likelihood of the word in spam | 3 | It looks inside one class and says how common the clue is there. That is a likelihood.

---
!warn Do not turn the condition round | P(“prize” given spam) is 40%. P(spam given “prize”) is 83%. They answer different questions, and only the second one helps to sort a new message.

The posterior also depends on the prior. Suppose another inbox has only 1% spam. The word is still 20 times more common in spam (40% against 2%), yet the posterior falls to 17%.

```figure The same word, a different starting point
p = np.linspace(0.001, 0.999, 300); fig, ax = plt.subplots(figsize=(6.2, 3.1))
for ratio, c, t, x, y in [(20, "#2F5BD3", "“prize”: 20 times\nmore common in spam", 58, 104), (3, "#8A92A6", "a word 3 times\nmore common in spam", 52, 55)]:
    ax.plot(p * 100, ratio * p / (ratio * p + 1 - p) * 100, color=c, lw=2.2); ax.text(x, y, t, fontsize=8.5, color=c if ratio == 20 else "#16171B", va="center" if ratio == 3 else "bottom")
for q in (0.01, 0.2):
    v = 20 * q / (20 * q + 1 - q) * 100; ax.scatter(q * 100, v, color="#16171B", s=30, zorder=3); ax.text(q * 100 + (7 if q < 0.1 else 2.5), v - 6, f"{q:.0%} spam: {v:.0f}%", fontsize=8.5, va="center")
ax.set_xlim(0, 100); ax.set_ylim(0, 122); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlabel("prior: spam among all messages (%)"); ax.set_ylabel("posterior: P(spam) (%)"); ax.set_title("“prize” means 83% in one inbox and 17% in another", fontsize=10, loc="left")
```

This matters at work. If you train on a file with half spam and half normal messages, the model believes that half of the real inbox is spam. When the live mix is different, give the model the real shares. In scikit-learn you do that with `class_prior` (for counts) or `priors` (for numbers).

!real Hospital reception | A hospital can use one symptom checklist all year, but the share of flu patients is much higher in winter. The same answers then deserve another posterior, so the priors need an update with the season.

?check | You trained on 50% spam, but the live inbox has 5%. What will the model do if you change nothing? | Call too many normal messages spam | Work as well as before, because the words have not changed | Call too few messages spam, because spam is now a rare class in the live inbox | Stop with an error message | 0 | Its prior is far too high for spam, so every posterior for spam is too high as well.

---
Nothing changes with **three or more classes**. Take a farm where tomato plants get brown spots on their leaves. There are three possible causes. We know how common each cause is, and how often it produces such spots. (The numbers are invented.)

```anim One clue, three causes
c = ["dry soil", "fungus", "low nitrogen"]; pr = np.array([0.6, 0.1, 0.3]); li = np.array([0.05, 0.9, 0.1]); s = pr * li
F("The priors. On this farm most sick plants simply need water.", T("prior"), P("prior", pd.DataFrame([pr], columns=c, index=["share"]), hl=np.array([[1, 0, 0]], bool)))
F("The likelihoods. Nearly every plant with the fungus has brown spots.", T("P(spots given cause)"), P("likelihood", pd.DataFrame([li], columns=c, index=["share"]), hl=np.array([[0, 1, 0]], bool)))
F("Multiply cell by cell. These are scores, not yet probabilities.", T("prior * likelihood"), P("score", pd.DataFrame([s.round(3)], columns=c, index=["score"])), O("→"), P("sum", 0.15, hl=True))
F("Divide by the sum. Now they add up to 1.", T("score / score.sum()"), P("posterior", pd.DataFrame([(s / s.sum()).round(2)], columns=c, index=["share"]), mark=np.array([[0, 1, 0]], bool)))
F("The rare cause wins, because the clue fits it so much better. The rule weighs both.", P("fungus before", 0.1), O("→"), P("fungus after", 0.6, mark=True))
```

```python
import numpy as np
causes = ["dry soil", "fungus", "low nitrogen"]
prior = np.array([0.6, 0.1, 0.3])        # how common each cause is on this farm
spots = np.array([0.05, 0.9, 0.1])       # share of plants with brown spots, for each cause

def posterior(prior, likelihood):
    score = prior * likelihood
    return score / score.sum()

for name, p in [("this farm: ", prior), ("dry region:", np.array([0.85, 0.02, 0.13]))]:
    post = posterior(p, spots)
    print(name, dict(zip(causes, post.round(2).tolist())), "->", causes[post.argmax()])
```

In the dry region the same spots point to dry soil. Same clue, same likelihoods, another prior, and so another decision.

The sum in the last step is the same for every class. So if you only need the **winner**, you can skip the division and compare the scores. You need it only when you want a probability.

?check | Scores for three classes are 0.06, 0.03 and 0.01. What is the posterior of the first class? | 0.06 | 0.67 | 0.60 | 0.94, because the other two scores have to be taken away from one | 2 | The scores add up to 0.10, and 0.06 / 0.10 = 0.60.

!key Prior × likelihood | Multiply how common the class is by how well the clue fits it. The class with the largest product wins. Divide by the sum only when you need a probability.

---
drill | rule

=== naive | The naive shortcut
Real cases have many clues. A bus company wants to know in the morning whether a trip will be late. It has three yes/no clues: rain, rush hour and road works.

The exact way would be to look at all past trips with the *same combination* of clues. With 3 clues there are 8 combinations. With 20 clues there are 2²⁰, more than a million. No company has enough trips to fill them all.

Naive Bayes takes a shortcut. It assumes that, **within each class**, the clues do not influence each other. Then the likelihood of the whole combination is a simple product:

!formula The naive Bayes score | `score(c) = P(c) × P(x1 given c) × P(x2 given c) × ... × P(xn given c)`. Here c is a class, x1 to xn are the n observed clues, and P(c) is the prior. Predict the class with the largest score.

Here the clues are rain, rush hour and road works, and the classes are late and on time.

Each factor needs only one count. For 20 yes/no clues and two classes, that is 40 shares and the priors, in place of two million.

!def Conditional independence | Two features are conditionally independent given the class if, once the class is known, the value of one does not change the probability of the other. Their joint probability is then the product of the two single ones.

?check | Why does naive Bayes assume that clues are independent within a class? | Because it has been proved that this is true for most real data sets | So that it does not need the prior | So that it needs one share per clue, not one for each combination | Because clues with a connection cannot be stored in a table | 2 | The assumption is usually wrong, but it turns an impossible counting job into a very small one.

---
Fifteen past trips are enough to do it with a pencil. If a clue is **absent**, use 1 − share: the chance of not seeing it.

```python
import pandas as pd
trips = pd.DataFrame({
    "rain":  [1, 1, 1, 1, 0,  1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    "rush":  [1, 1, 0, 1, 1,  1, 0, 1, 0, 1, 1, 0, 0, 0, 0],
    "works": [1, 0, 1, 0, 1,  0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    "late":  ["yes"] * 5 + ["no"] * 10})
clues = ["rain", "rush", "works"]
prior = trips["late"].value_counts(normalize=True)
share = trips.groupby("late")[clues].mean()     # P(clue is 1 given the class)
print(share)

today = {"rain": 1, "rush": 1, "works": 0}
score = {}
for c in ["yes", "no"]:
    score[c] = prior[c]
    for clue, value in today.items():
        p = share.loc[c, clue]
        score[c] *= p if value == 1 else 1 - p
print({c: round(float(s), 4) for c, s in score.items()})
print("P(late):", round(score["yes"] / sum(score.values()), 3))
```

```anim Will this trip be late? Rain, rush hour, no road works
i = ["late", "on time"]
F("Start with the priors: 5 of 15 trips were late.", T("prior"), P("score", pd.DataFrame({"prior": [.333, .667]}, index=i), hl=np.ones((2, 1), bool)))
F("It rains. 80% of late trips had rain, but only 30% of the others.", T("score * P(rain)"), P("score so far", pd.DataFrame({"prior": [.333, .667], "rain": [.8, .3]}, index=i), hl=np.array([[0, 1], [0, 1]], bool)), O("="), P("product", pd.DataFrame({"": [.267, .2]}, index=i)))
F("Rush hour: 80% against 40%.", T("score * P(rush)"), P("before", pd.DataFrame({"": [.267, .2]}, index=i)), O("×"), P("rush", pd.DataFrame({"": [.8, .4]}, index=i), hl=np.ones((2, 1), bool)), O("="), P("product", pd.DataFrame({"": [.213, .08]}, index=i)))
F("No road works today, so use 1 − 0.6 and 1 − 0.1. This clue speaks for on time.", T("score * (1 - P(works))"), P("before", pd.DataFrame({"": [.213, .08]}, index=i)), O("×"), P("no works", pd.DataFrame({"": [.4, .9]}, index=i), hl=np.ones((2, 1), bool)), O("="), P("product", pd.DataFrame({"": [.0853, .072]}, index=i)))
F("Divide by the sum. Late is slightly more probable.", T("0.0853 / (0.0853 + 0.0720)"), P("P(late)", 0.542, mark=True))
```

Each clue changes the opinion a little: the posterior after one clue is the prior for the next. The order of the clues does not matter.

A clue is useful when its share **differs** between the classes. If rain fell on 50% of late trips and 50% of the others, both scores would be halved and nothing would change.

A result of 54% is close to a coin, so it is no reason to send an extra bus.

?check | A share is 0.6 for late trips and 0.1 for trips on time. Today there are no road works. Which factors do you use? | 0.4 for late and 0.9 for on time | 0.6 for late and 0.1 for on time | None, since a clue that is absent should simply be left out of the product | 0.9 for late and 0.4 for on time | 0 | The clue is absent, so each class gets the chance of not seeing it: 1 − 0.6 and 1 − 0.1.

---
There is a technical problem. Multiply a few hundred small numbers and the result becomes too small for the computer to store. It turns into exactly 0. This is called **underflow**. A long message has hundreds of words, so it happens easily.

The solution is to **add logarithms**: `log score(c) = log P(c) + log P(x1 given c) + ... + log P(xn given c)`. The class with the highest score also has the highest log score.

```python
import numpy as np
n_words = 400
p_a = np.full(n_words, 0.0012)           # every word is a little more common in class A
p_b = np.full(n_words, 0.0011)
print("plain products:", np.prod(p_a), np.prod(p_b))

logs = np.array([np.log(0.5) + np.log(p_a).sum(), np.log(0.5) + np.log(p_b).sum()])
print("log scores:    ", logs.round(1))
safe = np.exp(logs - logs.max())         # subtract the largest first, then undo the log
print("probabilities: ", (safe / safe.sum()).round(6))
```

The plain products are both zero, and dividing them would fail. The log scores are normal numbers. To get back to probabilities, first subtract the largest log score from all of them. This changes nothing in the final shares, because it is a division on both sides.

Log scores made from shares are never above zero, and **closer to zero is better**: −2,690.9 beats −2,725.7. A difference of 35 looks small beside such numbers, but in logs it means almost complete certainty.

!def Log score | The natural logarithm of the prior plus the sum of the logarithms of the likelihoods. It ranks the classes in the same order as the product and avoids underflow.

?check | Two classes have log scores of −310 and −305. Which class wins? | The first, because 310 is the larger number | Neither, because a probability can never be negative | The second, because −305 is greater | It depends on the number of words, so the scores must be divided by it first | 2 | A higher log score means a higher product. −305 is greater than −310.

---
What if the assumption is wrong? Suppose that a data table holds "heavy rain", "wet road" and "umbrellas sold". It is one fact in three columns, but naive Bayes counts it three times.

```python
import numpy as np
prior = np.array([0.5, 0.5])             # late, on time
clue = np.array([0.6, 0.2])              # P(heavy rain given late), P(heavy rain given on time)
for copies in [1, 2, 3, 5]:              # the same fact in several columns
    score = prior * clue ** copies
    print(copies, "column(s): P(late) =", (score / score.sum())[0].round(3))
```

The truth is 75% on every line, since the extra columns bring no news. The model still chooses "late" each time, but it claims to be more and more certain.

This is the typical picture. When clues repeat each other, naive Bayes often still picks **the right class**, because the winner stays the winner. Its **probabilities** become far too extreme. Sometimes the choice goes wrong as well: a group of near copies can outvote one better clue.

So before training, remove columns that are near copies. And use the raw probabilities to **rank** cases, not as honest percentages. Lesson 15 shows how to repair them.

!real Bank payments | A bank can describe a payment by country, currency and time zone. These columns often say the same thing. Before it trains naive Bayes, the bank can keep one of them, so that one odd trip abroad does not count as three warnings.

?check | One fact is stored in five columns. What happens to naive Bayes? | The four extra columns are found and ignored | It counts the fact five times and becomes too sure | It cannot be trained | It becomes less sure, because the evidence is shared out equally among five columns | 1 | It treats the copies as five independent pieces of evidence and multiplies all of them.

!key The naive assumption | Within a class, clues are treated as independent, so each needs only its own share. The winner is often right even when the assumption is wrong, but the probabilities become too extreme.

---
drill | naive

=== smooth | When a count is zero
Here is a message: "No power, and I want a refund." In the training data, no outage message ever had the word "refund". Its share is 0, so the whole product for "outage" is **zero**. One missing word cancels everything that "power" said.

"Never seen in 20 words" does not mean "impossible". It only means that the sample is small. The repair is to pretend that you saw every word a little more often than you did:

!formula Smoothed share of a word | `share = (count + α) / (total + α × V)`. Here count is how often the word appears in the class, total is the number of words in the class, V is the number of words in the vocabulary, and α is the extra count.

With α = 1 this is **Laplace smoothing**.

```anim One extra count for every word
i = ["outage", "billing"]; b = lambda *v: np.array(v, bool)
F("Counts of two words. Outage messages have 20 words in total, billing messages 30. The vocabulary has 10 different words.", T("counts"), P("count", pd.DataFrame({"power": [8, 1], "refund": [0, 6]}, index=i), hl=b([0, 1], [0, 0])), P("total", pd.DataFrame({"": [20, 30]}, index=i)))
F("Without smoothing, one zero makes the whole product zero. (Both teams have the same prior.)", T("count / total"), P("share", pd.DataFrame({"power": [.4, .033], "refund": [0., .2]}, index=i), hl=b([0, 1], [0, 0])), O("→"), P("product", pd.DataFrame({"": [0., .0067]}, index=i), hl=b([1], [0])))
F("Add 1 to every count. The totals grow by 10, one for each word in the vocabulary.", T("count + 1,  total + 10"), P("count", pd.DataFrame({"power": [9, 2], "refund": [1, 7]}, index=i)), P("total", pd.DataFrame({"": [30, 40]}, index=i)))
F("Divide again. “refund” is now rare in outage messages, but possible.", T("(count + 1) / (total + 10)"), P("share", pd.DataFrame({"power": [.3, .05], "refund": [.033, .175]}, index=i), hl=b([0, 1], [0, 0])), O("→"), P("product", pd.DataFrame({"": [.01, .00875]}, index=i)))
F("Outage wins by a little: 53%. Before, it had no chance at all.", T("0.01 / (0.01 + 0.00875)"), P("P(outage)", 0.533, mark=True))
```

!warn The total must grow too | Every one of the V words received α extra counts, so the total grows by α × V. If you add α only to the count, the shares add up to more than 1.

!def Laplace smoothing | Estimating a probability from counts after adding 1 to the count of every possible value, so that no estimate is zero. With a constant α below 1 in place of 1, it is called Lidstone smoothing.

?check | A class has 30 words, "meter" appears 2 times, and the vocabulary has 20 words. What is the smoothed share with α = 1? | 2 / 30 | 3 / 31 | 2 / 50 | 3 / 50 | 3 | Add 1 to the count and 1 for each of the 20 vocabulary words to the total: (2 + 1) / (30 + 20).

---
For **yes/no clues**, such as rain on a bus trip, there are two possible values. So the rule is (count + α) / (rows in the class + 2α). For a clue with k categories, add k × α. `BernoulliNB` does this for yes/no columns and `CategoricalNB` for categories.

```python
import numpy as np
from sklearn.naive_bayes import BernoulliNB
X = np.array([[1,1,1],[1,1,0],[1,0,1],[1,1,0],[0,1,1],                        # 5 late trips
              [1,1,0],[1,0,0],[1,1,0],[0,0,1],[0,1,0],[0,1,0]] + [[0,0,0]] * 4)  # 10 on time
y = np.array([1] * 5 + [0] * 10)
today = np.array([1, 1, 0])              # rain, rush hour, no road works
score = []
for c in [0, 1]:
    rows = X[y == c]
    p = (rows.sum(axis=0) + 1) / (len(rows) + 2)          # two possible values: yes and no
    score.append(len(rows) / len(X) * np.prod(np.where(today == 1, p, 1 - p)))
print("by hand:     ", round(score[1] / sum(score), 4))
print("scikit-learn:", BernoulliNB(alpha=1).fit(X, y).predict_proba([today])[0, 1].round(4))
```

These are the fifteen bus trips again, and both ways agree. But look at the result: 48.6%, where the unsmoothed answer was 54.2%. **The decision has changed** from "late" to "on time", only because we added one count here and there.

This tells you that fifteen trips are too few to decide such a close case. With 1,500 trips, one extra count would hardly move anything.

?check | When does α = 1 change the shares most? | When a class has few rows | When a class has very many rows | When all the clues are numbers | When the same data is used to train the model a second or a third time | 0 | One extra count is a lot beside 5 rows and almost nothing beside 5,000.

---
How large should α be? It is a **setting** that you choose on validation data, as in lesson 4. Here are invented messages with 300 possible words, and only 200 messages to learn from.

```python
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import log_loss
rng = np.random.default_rng(4)
n_words = 300
common = rng.dirichlet(np.full(n_words, 0.3))                      # word habits all share
habits = np.array([0.6 * common + 0.4 * rng.dirichlet(np.full(n_words, 0.3)) for _ in range(3)])
def messages(n):
    y = rng.integers(0, 3, n)
    return np.array([rng.multinomial(12, habits[c]) for c in y]), y
X_train, y_train = messages(200)
X_val, y_val = messages(1000)
for alpha in [0.0001, 0.01, 0.1, 1, 10, 100]:
    m = MultinomialNB(alpha=alpha).fit(X_train, y_train)
    print(f"alpha {alpha:<7} accuracy {m.score(X_val, y_val):.3f}"
          f"  log loss {log_loss(y_val, m.predict_proba(X_val)):.3f}")
```

```figure Too little smoothing hurts, and so does too much
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import log_loss
rng = np.random.default_rng(4); common = rng.dirichlet(np.full(300, 0.3)); habits = np.array([0.6 * common + 0.4 * rng.dirichlet(np.full(300, 0.3)) for _ in range(3)])
def msgs(n):
    y = rng.integers(0, 3, n); return np.array([rng.multinomial(12, habits[c]) for c in y]), y
X, y = msgs(200); V, w = msgs(1000); al = 10.0 ** np.arange(-4, 2.01, 0.25); ll = [log_loss(w, MultinomialNB(alpha=a).fit(X, y).predict_proba(V)) for a in al]
fig, ax = plt.subplots(figsize=(6.2, 2.9)); ax.plot(al, ll, color="#2F5BD3", lw=2.2); i = int(np.argmin(ll)); ax.scatter(al[i], ll[i], color="#1F8A4F", s=45, zorder=3)
ax.set_xscale("log"); ax.set_ylim(0, 2.5); ax.text(al[i], ll[i] - 0.3, f"best here: about {al[i]:.1g}", ha="center", fontsize=8.5, color="#1F8A4F"); ax.text(3e-3, 1.75, "rare words decide alone", fontsize=8.5); ax.text(100, 1.25, "classes look\nthe same", fontsize=8.5, ha="right")
ax.set_xlabel("alpha (log scale)"); ax.set_ylabel("validation log loss"); ax.set_title("Too little smoothing hurts, and so does too much", fontsize=10, loc="left")
```

With a tiny α, one rare word can decide alone, so the model overfits. With a huge α, the extra counts drown the real ones and all classes look the same, so it underfits. The accuracy hardly moves between 0.1 and 1, but the log loss shows that the probabilities are much better at 1.

In scikit-learn `alpha=1` is the default. It is a good start. Try 0.01, 0.1, 0.5 and 1 before you accept it.

?check | α is set to 10,000 on a small data set. What happens? | The model remembers each training message | All word shares become nearly equal, so words hardly matter | The training takes about 10,000 times longer | Every word that was seen only once is removed from the vocabulary before training | 1 | The extra counts are so many that the real counts disappear. Then only the prior is left to decide.

!key Never seen is not impossible | Add a small α to every count, and α × the number of possible values to the total. Choose α on validation data. It matters most when a class has few examples.

---
drill | smooth

=== text | Sorting messages
A model needs numbers, and a message is text. The simplest translation is the **bag of words**: one column for each word, and in each cell how often the message contains it. The order of the words is lost, as if you had shaken them in a bag.

```python
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
messages = ["My bill is WRONG, wrong!", "No power today", "Is the power bill high?"]
counter = CountVectorizer()
X = counter.fit_transform(messages)      # a sparse matrix: only the non-zero cells are stored
print(pd.DataFrame(X.toarray(), columns=counter.get_feature_names_out()))
print("stored cells:", X.nnz, "of", X.shape[0] * X.shape[1])
print(counter.transform(["my heating bill"]).toarray())
```

Look at what `CountVectorizer` did. It made everything lower case, dropped the punctuation, and ignored words of one letter. Those are its default rules. In the last line, "heating" is not in the vocabulary, so it leaves no trace.

Most cells are zero. With 20,000 words, a short message fills about ten of them. A **sparse matrix** stores only the cells that are not zero, and naive Bayes works directly on it. This is why it is so fast on text.

!def Bag of words | A representation of a text by the number of times each vocabulary word appears in it. The positions of the words are ignored.

!def Vocabulary | The set of distinct words that the model has a column for. It is collected from the training texts only.

?check | Which information does a bag of words lose? | How often a word appears | Which words appear | How long the message is, because each row has the same number of columns | The order of the words | 3 | "The power is not back, the bill is fine" and "the bill is not fine, the power is back" have the same bag.

---
**Multinomial naive Bayes** treats a message as a series of draws: each word is drawn from the word habits of its class. A word that appears twice counts twice. Here is the whole model with four words and five messages.

```python
import numpy as np
from sklearn.naive_bayes import MultinomialNB
words = ["power", "cut", "bill", "high"]
X = np.array([[2, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0],      # three outage messages
              [0, 0, 2, 1], [1, 0, 1, 1]])                   # two billing messages
y = np.array(["outage"] * 3 + ["billing"] * 2)
new = np.array([1, 0, 1, 0])                                 # "power bill"
logs = {}
for c in ["billing", "outage"]:
    count = X[y == c].sum(axis=0)
    p = (count + 1) / (count.sum() + len(words))
    logs[c] = np.log((y == c).mean()) + (new * np.log(p)).sum()
    print(c, dict(zip(words, p.round(3).tolist())), "log score", round(logs[c], 3))
s = np.exp(np.array(list(logs.values())))
print("by hand:     ", (s / s.sum()).round(4))
print("scikit-learn:", MultinomialNB(alpha=1).fit(X, y).predict_proba([new])[0].round(4))
```

```anim How the message “power bill” is scored
i = ["outage", "billing"]; w = ["power", "cut", "bill", "high"]
F("Add up the word counts for each team.", T("X[y == team].sum(axis=0)"), P("count", pd.DataFrame([[4, 2, 1, 0], [1, 0, 3, 2]], columns=w, index=i)))
F("Smooth: add 1 to each cell. The totals are 7 + 4 and 6 + 4.", T("(count + 1) / (total + 4)"), P("top", pd.DataFrame([[5, 3, 2, 1], [2, 1, 4, 3]], columns=w, index=i)), P("total", pd.DataFrame({"": [11, 10]}, index=i), hl=np.ones((2, 1), bool)))
F("Divide. Each row is the word habit of one team and adds up to 1.", T("share"), P("share", pd.DataFrame([[.455, .273, .182, .091], [.2, .1, .4, .3]], columns=w, index=i)))
F("The message has “power” and “bill”. Only these two columns are used.", T("prior * power * bill"), P("prior", pd.DataFrame({"": [.6, .4]}, index=i)), O("×"), P("share", pd.DataFrame({"power": [.455, .2], "bill": [.182, .4]}, index=i), hl=np.ones((2, 2), bool)), O("="), P("score", pd.DataFrame({"": [.0496, .032]}, index=i)))
F("Divide by the sum: 61% outage. Most of the lead comes from the larger prior.", T("0.0496 / (0.0496 + 0.0320)"), P("P(outage)", 0.608, mark=True))
```

With equal priors it would be nearly a draw: 0.083 for outage against 0.080 for billing. A message with one word for each team really is unclear.

**Bernoulli naive Bayes** asks only whether a word is there. It uses the 1 − share factor for each vocabulary word that is **missing**.

| | Multinomial | Bernoulli |
|---|---|---|
| each cell | how often | yes or no |
| a missing word | says nothing | is evidence too |
| often good for | longer texts, most text work | very short texts, yes/no forms |

?check | A message does not contain "power". Which model uses that as evidence? | Bernoulli | Multinomial | Both of them, because each model multiplies one factor for every word in the vocabulary | Neither of them | 0 | Bernoulli multiplies by 1 − share for each missing word. Multinomial looks only at words that are present.

---
Now a larger test: 1,500 invented messages, with shared words such as "please" and some words from the wrong team.

!warn Build the vocabulary after the split | If `CountVectorizer` sees all texts first, words from the test messages enter the vocabulary and V, and the test is no longer fair. Put it in a pipeline and fit the pipeline on the training part.

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(1)
own = {"outage": "power off dark street lights fuse cut electricity dead meter".split(),
       "billing": "bill amount wrong paid charge refund euros high payment meter".split(),
       "moving": "moving address new flat keys contract june tenant end meter".split()}
common = "please help the my is on we in hello thanks today again".split()
def write(team):                         # an invented message of 4 to 11 words
    return " ".join(rng.choice(own[team] if u < 0.3 else own[rng.choice(list(own))] if u < 0.42
                               else common) for u in rng.random(rng.integers(4, 12)))
y = rng.choice(["billing", "outage", "moving"], 1500, p=[0.5, 0.3, 0.2])
texts = [write(team) for team in y]
a, b, ya, yb = train_test_split(texts, y, test_size=0.3, random_state=0, stratify=y)

print("always 'billing':", round((yb == "billing").mean(), 3))
for m in [MultinomialNB(), BernoulliNB()]:
    pipe = make_pipeline(CountVectorizer(), m).fit(a, ya)
    print(type(m).__name__, round(pipe.score(b, yb), 3))
pipe = make_pipeline(CountVectorizer(), MultinomialNB()).fit(a, ya)
print(pipe.classes_)
print(confusion_matrix(yb, pipe.predict(b)))
```

Always answering "billing" is right in 50% of cases. Naive Bayes reaches **87%**. In the table, rows are the true team and columns the predicted one, in the order billing, moving, outage.

What does this mean for the company? Look at the bottom row. Of 130 outage messages, 112 reach the right team at once and 18 go to the wrong one. For urgent cases that may be too many. You can lower the threshold for "outage", so that 30% is enough, and accept more false alarms. Lesson 4 shows how to choose such a threshold.

?check | The model is right in 87% of cases. Which question matters most for the emergency team? | How many outage messages went to another team | How many different words the vocabulary contains | Whether the accuracy is still 87% when it is rounded to one more decimal | How long the average billing message is | 0 | Accuracy mixes all teams. A missed outage is the costly error, so look at the outage row alone.

---
You can **read** the model. For each word, take the difference between its two log shares. Far above zero speaks for one class, far below for the other.

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
texts = ["power cut in the street", "no power and no lights", "the power is off again",
         "the bill is wrong", "a refund on the wrong bill", "my bill is too high"]
y = ["outage"] * 3 + ["billing"] * 3
counter = CountVectorizer()
model = MultinomialNB().fit(counter.fit_transform(texts), y)
weight = model.feature_log_prob_[1] - model.feature_log_prob_[0]    # outage minus billing
order = np.argsort(weight)
names = counter.get_feature_names_out()
print("billing words:", names[order[:2]], " outage words:", names[order[-2:]])

for text in ["bill refund", "Stromausfall seit gestern", "the bill is fine but no power"]:
    row = counter.transform([text])
    known = int(row.sum())
    p = model.predict_proba(row)[0].round(2)
    print(f"{text!r}: known words {known} of {len(text.split())}, P(billing, outage) = {p}")
```

Three things to notice:

1. **Unknown words are skipped.** The second message is German, with no known word. The model still gives an answer: it is only the prior, 50 and 50. If a text has few known words, send it to a person.
2. **A message can have two topics.** The third one says that the bill is *fine*, but the model sees only "bill" and "power". It cannot understand "fine but no".
3. **"not good" is two separate words.** With `ngram_range=(1, 2)` pairs such as "not good" become columns too. The table grows, so it needs more data.

Language also changes: new products, new street names, new spellings. A message model needs fresh training data from time to time.

!real City services | A city can sort reports about street lights, waste and water with such a model. It can send clear cases to the right office and keep reports with few known words for a person.

!def Unseen word | A word in a new text that is not in the vocabulary. A bag-of-words model has no estimate for it and leaves it out.

?check | No word of a new message is in the vocabulary. What does the model base its answer on? | The most similar training message | The length of the message | Only the priors of the classes | The alphabet, by comparing the first letters of each new word with those that it knows | 2 | Without known words there is no evidence, so the posterior equals the prior.

!key Text as counts | A bag of words keeps how often, not in which order. Multinomial uses the counts, Bernoulli also uses missing words. Unknown words are skipped, so a text without known words gets only the prior.

---
drill | text

=== gauss | Numbers, trust and limits
Counting works for words and categories. For a **number**, such as a temperature, nearly every value is new, so counts would be 0 or 1. **Gaussian naive Bayes** describes each column within each class by a bell curve. It needs two numbers: the **mean** and the **standard deviation**. The height of the curve at the new value takes the place of the share.

!formula Height of the bell curve | `f(x) = exp(−(x − m)² / (2s²)) / (s × √(2π))`. Here x is the new value, m is the mean and s the standard deviation of the column in this class, exp is the power of e, and π is about 3.14.

A dairy farm measures how well milk conducts electricity (in mS/cm). In our invented herd, the value is higher when a cow has an infected udder. Here are nine of the cows. This teaches a method, it is not advice for animal care.

```python
import numpy as np
from sklearn.naive_bayes import GaussianNB
healthy = np.array([4.8, 5.0, 5.1, 4.9, 5.2])
ill = np.array([5.9, 6.4, 6.0, 6.7])
def density(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

x, n = 5.5, len(healthy) + len(ill)
score = {}
for name, v in [("healthy", healthy), ("ill", ill)]:
    d = density(x, v.mean(), v.std())
    score[name] = len(v) / n * d
    print(f"{name:8} mean {v.mean():.2f}  sd {v.std():.3f}  density at 5.5: {d:.4f}")
print("by hand:      P(ill) =", round(score["ill"] / sum(score.values()), 4))
X = np.concatenate([healthy, ill]).reshape(-1, 1)
model = GaussianNB().fit(X, [0] * 5 + [1] * 4)
print("scikit-learn: P(ill) =", model.predict_proba([[5.5]])[0, 1].round(4))
```

The value 5.5 lies half a unit from the healthy mean, but the healthy cows are all very close together. For them 5.5 is far out: more than three standard deviations. For ill cows it is low as well, but only 2.3 standard deviations, so their curve is higher at 5.5. So the model says **92% ill**.

!def Density | The height of the curve that describes how a continuous value is spread. Areas under the curve are probabilities; the height itself is not, and it can be greater than 1.

?check | What does Gaussian naive Bayes store for each column in each class? | The mean and the standard deviation | All the training values | The smallest and the largest value | A weight that was found by gradient descent in many small steps | 0 | Two numbers describe a bell curve. The training rows are not needed after that.

---
The boundary lies where the two curves, each multiplied by its prior, have the same height.

```figure Where the two scaled curves cross, the decision changes
x = np.linspace(3.5, 8, 600); f = lambda m, s, p: p * np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)); h, i = f(5.0, 0.4, 0.8), f(6.0, 0.6, 0.2)
cut = x[(x > 5) & (i > h)][0]; fig, ax = plt.subplots(figsize=(6.2, 3)); ax.plot(x, h, color="#8A92A6", lw=2.2); ax.plot(x, i, color="#2F5BD3", lw=2.2); ax.fill_between(x, i, where=x >= cut, color="#EAF0FF")
ax.axvline(cut, color="#16171B", lw=1, ls=":"); ax.text(cut + 0.06, 0.72, f"above {cut:.1f}: call it ill", fontsize=8.5); ax.text(4.35, 0.62, "healthy\n(80%)", fontsize=8.5, ha="right", color="#16171B"); ax.text(6.75, 0.17, "ill (20%)", fontsize=8.5, color="#2F5BD3")
ax.set_ylim(0, 0.88); ax.set_xlabel("conductivity of the milk (mS/cm)"); ax.set_ylabel("prior × density"); ax.set_title("Where the two scaled curves cross, the decision changes", fontsize=10, loc="left")
```

With 1,000 cows and a second column, the litres of milk per day, we can test it fairly:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
rng = np.random.default_rng(3)
ill = (rng.random(1000) < 0.2).astype(int)
cond = np.where(ill == 1, rng.normal(6.0, 0.6, 1000), rng.normal(5.0, 0.4, 1000))
litres = np.where(ill == 1, rng.normal(22, 5, 1000), rng.normal(28, 4, 1000))
X = np.column_stack([cond, litres])
a, b, ya, yb = train_test_split(X, ill, test_size=0.3, random_state=0, stratify=ill)
print(f"always 'healthy'    accuracy {(yb == 0).mean():.3f}  finds 0%")
for m in [GaussianNB(), LogisticRegression()]:
    p = m.fit(a, ya).predict(b)
    name = type(m).__name__
    print(f"{name:19} accuracy {(p == yb).mean():.3f}  finds {recall_score(yb, p):.0%}")
nb = GaussianNB().fit(a, ya)
print("means per class:", nb.theta_.round(2).tolist())
```

It finds 84% of the ill cows, as many as logistic regression, and all it did was compute a few means and variances. A farmer can read them: ill cows have a mean of 6.02 against 5.00.

Three practical points:

- **Scaling is not needed.** Each column has its own mean and deviation.
- **The bell shape matters.** For a skewed column, such as income, take the log first, or cut it into bins and use counts.
- **A constant column** has deviation 0, and that would mean dividing by zero. scikit-learn adds a very small amount to every variance (`var_smoothing`).

?check | Income is strongly skewed: many small values and a few huge ones. What helps before Gaussian naive Bayes? | Take the logarithm of income | Convert income from euros into cents | Subtract the mean, because each column must be centred at zero before training | Sort the rows by income | 0 | The model assumes a bell shape. The log of a skewed column is often much closer to it.

---
Now the main weakness, on numbers. Below, one real signal is measured by one sensor, and then by ten sensors that repeat almost the same value.

```python
import numpy as np
from sklearn.naive_bayes import GaussianNB
rng = np.random.default_rng(7)
def data(n):
    y = rng.integers(0, 2, n)
    cause = y + rng.normal(0, 1, n)                                  # one real signal
    return cause[:, None] + rng.normal(0, 0.3, (n, 10)), y       # ten sensors repeat it
X, y = data(2000)
X_new, y_new = data(4000)
for k in [1, 10]:
    model = GaussianNB().fit(X[:, :k], y)
    p = model.predict_proba(X_new[:, :k]).max(axis=1)                # how sure is it?
    right = model.predict(X_new[:, :k]) == y_new
    print(f"{k:2} sensor(s): says {p.mean():.1%} sure, is right {right.mean():.1%}")
    sure = p > 0.95
    print(f"   more than 95% sure: {sure.sum()} cases, right in {right[sure].mean():.1%}")
```

With one sensor the model is honest: it says 69% and is right in 70% of cases. With ten it is right in 70% too, but it says 95%. In the group where it claims more than 95%, it is wrong in about one case out of four.

```figure Ten copies of one signal: sure, but not more often right
from sklearn.naive_bayes import GaussianNB
rng = np.random.default_rng(7)
def data(n):
    y = rng.integers(0, 2, n); cause = y + rng.normal(0, 1, n); return cause[:, None] + rng.normal(0, 0.3, (n, 10)), y
X, y = data(2000); V, w = data(4000); fig, ax = plt.subplots(figsize=(5.6, 3.4)); ax.plot([0, 100], [0, 100], color="#16171B", lw=1, ls=":")
for k, c, t in [(1, "#1F8A4F", "1 sensor"), (10, "#B42318", "10 sensors that repeat it")]:
    p = GaussianNB().fit(X[:, :k], y).predict_proba(V[:, :k])[:, 1]; b = np.minimum((p * 8).astype(int), 7); q = [j for j in range(8) if (b == j).sum() >= 40]
    ax.plot([p[b == j].mean() * 100 for j in q], [w[b == j].mean() * 100 for j in q], color=c, marker="o", ms=4, lw=2, label=t)
ax.legend(fontsize=8.5, frameon=False, loc="upper left"); ax.text(64, 14, "dotted line: honest", fontsize=8.5); ax.set_ylim(-3, 112); ax.set_xlabel("what the model says (%)"); ax.set_ylabel("what really happened (%)"); ax.set_title("Ten copies: sure, but not more often right", fontsize=10, loc="left")
```

!warn 0.99 is not 99% | Never write “the model is 99% sure” only because naive Bayes printed 0.99. Collect the cases with 0.9 and more on fresh data, and count how often the model was right.

!def Over-confident | Said of a classifier whose stated probabilities are, on average, higher than the share of its predictions that are correct.

?check | Naive Bayes gives 0.99 for a case. What should you do before you act on that number? | Trust it, since the model works with exact probability rules | Check how often it was right for cases with such scores | Divide it by the number of columns | Train it again on the same data until the number becomes smaller | 1 | Columns that repeat each other make the scores too extreme. Only a check on fresh data shows what 0.99 is worth.

---
Counts have one more advantage: **they can be added up**. When new messages arrive, you do not train again from the start. `partial_fit` adds today's counts to the old ones.

```python
import numpy as np
from sklearn.naive_bayes import MultinomialNB
rng = np.random.default_rng(2)
habits = rng.dirichlet(np.full(50, 0.5), 3)
y = rng.integers(0, 3, 900)
X = np.array([rng.multinomial(10, habits[c]) for c in y])

at_once = MultinomialNB().fit(X, y)
daily = MultinomialNB()
for day in range(9):
    rows = slice(day * 100, (day + 1) * 100)
    daily.partial_fit(X[rows], y[rows], classes=[0, 1, 2])   # classes: first call
print("same model:", np.allclose(at_once.feature_log_prob_, daily.feature_log_prob_))
n_words, n_classes = daily.feature_count_.size, daily.class_count_.size
print("numbers kept:", n_words, "word counts,", n_classes, "class counts")
```

Nine small steps give exactly the same model as one large step. The 900 messages can be deleted afterwards: only 153 numbers remain. This helps when the data does not fit in memory. Two limits: you must name **all classes** in the first call, and the columns must stay the same. New words need a new vocabulary, and so a new training run.

Old counts never fade on their own. If the data changes, train again on recent rows.

!real Factory sensors | A factory can add each shift's readings to the counts, means and variances of its fault model. It does not have to store months of raw readings only for training.

?check | Why can naive Bayes learn from a new batch without the old data? | It keeps a hidden copy of each old row | It guesses what the old data looked like | Its model is made of counts, and counts can be added | It uses a very small learning rate, so the old knowledge is hardly changed by the new rows | 2 | Old counts plus new counts are the counts of all the data together.

---
**When does it win, and when does it lose?** Here naive Bayes and logistic regression learn from 66 yes/no clues. Six of the clues repeat each other, so the naive assumption is wrong.

```figure Naive Bayes learns fast, logistic regression goes further
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(5); q0 = rng.uniform(.1, .4, 60); q1 = np.clip(q0 + rng.normal(0, .15, 60), .02, .9)
def d(n):
    y = (rng.random(n) < .5).astype(int); X = (rng.random((n, 60)) < np.where(y[:, None] == 1, q1, q0)).astype(int); r = (rng.random(n) < np.where(y == 1, .6, .4)).astype(int)[:, None]
    return np.hstack([X, r ^ (rng.random((n, 6)) < .05).astype(int)]), y
V, w = d(4000); ns = [20, 40, 80, 160, 320, 640, 1300, 2600]; a = np.zeros((2, 8))
for _ in range(20):
    for j, n in enumerate(ns):
        X, y = d(n); a[0, j] += BernoulliNB().fit(X, y).score(V, w) * 5; a[1, j] += LogisticRegression(max_iter=300).fit(X, y).score(V, w) * 5
fig, ax = plt.subplots(figsize=(6.2, 3)); ax.plot(ns, a[0], color="#2F5BD3", lw=2.2, marker="o", ms=4); ax.plot(ns, a[1], color="#8A92A6", lw=2.2, marker="o", ms=4); ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns, fontsize=8.5); ax.minorticks_off()
ax.text(560, 80.6, "naive Bayes", fontsize=8.5, color="#2F5BD3"); ax.text(560, 89, "logistic regression", fontsize=8.5, ha="right"); ax.set_ylim(64, 92); ax.set_xlabel("number of training rows (log scale)"); ax.set_ylabel("accuracy on new data (%)"); ax.set_title("Naive Bayes learns fast, logistic regression goes further", fontsize=10, loc="left")
```

With up to 80 rows, naive Bayes is slightly ahead: it has little to learn. From 320 rows on, logistic regression leads, because it can give repeated clues smaller weights. The paper at the end of this lesson studies this pattern.

| Choose naive Bayes when | Choose something else when |
|---|---|
| you have few labelled examples | you have many rows and want the last few points |
| there are thousands of word columns | the columns depend strongly on each other |
| you need a baseline within minutes | you need honest probabilities without repair |
| data arrives in a stream | the *combination* of two columns decides |

The cost is hard to beat. Training is one pass through the data. Memory is classes × columns, however many rows you have.

For text with very unequal class sizes, also try `ComplementNB`, which counts the words of all the *other* classes. `MultinomialNB` stops with an error if a value is negative, so do not standardise word counts.

?check | You have 60 labelled messages and need a first model today. What is a sensible start? | Naive Bayes, compared with a simple baseline | A large neural network, because it can learn more complicated patterns than any simple model | No model until there are 100,000 messages | Logistic regression with every pair and triple of words | 0 | It learns quickly from little data. The baseline shows whether it has learned anything useful.

!key Fast, but too sure | Store a mean and a standard deviation, or counts, per class and column. Use naive Bayes as a quick baseline and with little data. Check its probabilities before anyone acts on them.

---
drill | gauss

=== mistakes | Mistakes to watch for
- **Forgetting the prior.** Correct it when the live mix differs from the training mix.
- **Multiplying hundreds of small numbers.** Add logs.
- **Leaving out smoothing.** One zero cancels all other clues.
- **Building the vocabulary from all texts.** Use the training part only: put `CountVectorizer` in a pipeline.
- **Keeping near copies of a column.** Each copy votes again.
- **Using Gaussian naive Bayes for 0/1 columns or word counts.** Choose the version that fits the data.
- **Ignoring messages without known words.** The answer is only the prior. Send them to a person.
- **Reporting only accuracy.** Look at the class where an error costs most.

=== summary | Summary
| Idea | Remember |
|---|---|
| prior | share of the class before any clue |
| likelihood | share of the clue inside the class |
| posterior | prior × likelihood ÷ sum over the classes |
| naive assumption | clues are independent within a class |
| absent yes/no clue | use 1 − share |
| log score | log prior + sum of log likelihoods; higher wins |
| smoothing | (count + α) / (total + α × possible values) |
| bag of words | counts per word, without the order |
| multinomial, Bernoulli | how often; present or absent |
| Gaussian | mean and standard deviation per class and column |
| over-confidence | repeated clues push probabilities to 0 and 1 |
| `partial_fit` | adds new counts; name all classes first |
| best use | text, few examples, a fast baseline |

**Interview questions.** *How does naive Bayes classify?* It multiplies the prior of each class by the likelihood of each clue in that class and picks the class with the highest result. *What is naive about it?* It treats the clues as independent within a class, which is rarely true. *Then why does it work?* The choice needs only the right winner, not exact probabilities, and there are few numbers to learn. *What does smoothing do?* It gives unseen words a small share, so that one zero does not cancel all other evidence. *Why use logs?* A product of many small numbers underflows to zero, while a sum of logs does not. *Multinomial or Bernoulli?* The first counts how often a word appears, the second only whether it does, and treats missing words as evidence. *Can you trust its probabilities?* Not without a check, because related clues make them too extreme. *How does it compare with logistic regression?* It needs less data and is faster to train, but logistic regression usually wins with many rows and related columns.

---
**Exam practice.** Write your answer on paper first, then open the model answer.

*Short questions*

?write | State Bayes' rule for a class c and an observed clue x, and name its parts. | P(c given x) = P(c) × P(x given c) / P(x). P(c) is the prior, P(x given c) is the likelihood, and P(c given x) is the posterior. P(x) is the sum of prior × likelihood over all classes.

?write | What does the naive assumption say, and why is it useful? | It says that the features are conditionally independent given the class. The probability of all features together then becomes a product of single probabilities. Each of these needs only one count, so little data is enough.

?write | A class has 40 words in total, and "refund" appears 3 times. The vocabulary has 60 words. Calculate the share with Laplace smoothing. | (3 + 1) / (40 + 1 × 60) = 4 / 100 = 0.04.

?write | Why are log scores used in place of products? | A product of many small probabilities becomes too small to store and turns into 0. This is underflow. The logarithm changes the product into a sum, which stays in a normal range. The logarithm always increases, so the order of the classes does not change.

*Long questions*

?write | A mailbox has 60 normal and 40 spam messages. "Free" is in 6 normal and 20 spam messages. "Meeting" is in 30 normal and 4 spam messages. A message contains "free" but not "meeting". Calculate the posterior of spam with yes/no clues and no smoothing, and explain each step. | Priors: normal 0.6 and spam 0.4. Shares of "free": 6/60 = 0.1 and 20/40 = 0.5. Shares of "meeting": 30/60 = 0.5 and 4/40 = 0.1. "Meeting" is absent, so use 1 − 0.5 = 0.5 and 1 − 0.1 = 0.9. Score of normal: 0.6 × 0.1 × 0.5 = 0.03. Score of spam: 0.4 × 0.5 × 0.9 = 0.18. The sum is 0.21, so the posterior of spam is 0.18 / 0.21 = 0.857, about 86%. Both clues speak for spam, and this outweighs the larger prior of normal messages.

?write | A colleague uses naive Bayes with 30 related sensor columns. It is right in 80% of cases, but most of its probabilities are above 0.98. Explain why, say what is still useful, and describe two improvements. | The model assumes that the columns are independent within a class. Related columns repeat the same evidence, and the model multiplies it as if it were new each time. So the posterior moves towards 0 or 1, although the information did not grow. The choice of class can still be good, because it needs only the right order of the scores. The scores can also rank cases for checking. First improvement: remove columns that are near copies, or combine them. Second improvement: calibrate the probabilities on data that was not used for training, and compare the stated values with the real success rate. Logistic regression is another option when there are enough rows, because it can give related columns smaller weights.

---
**Sources and further reading.** These pages support the methods in this lesson. The data in the examples is invented.

- [Naive Bayes, scikit-learn user guide 1.6](https://scikit-learn.org/1.6/modules/naive_bayes.html), scikit-learn developers: the formulas of all versions, smoothing, `partial_fit`, and the warning about `predict_proba`.
- [CountVectorizer, scikit-learn reference 1.6](https://scikit-learn.org/1.6/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html), scikit-learn developers: the default rules for splitting text into words.
- [Speech and Language Processing, Appendix B](https://web.stanford.edu/~jurafsky/slp3/B.pdf), Daniel Jurafsky and James H. Martin, Stanford University, draft of August 2026: naive Bayes for text, unknown words and log scores.
- [Introduction to Information Retrieval, properties of naive Bayes](https://nlp.stanford.edu/IR-book/html/htmledition/properties-of-naive-bayes-1.html), Cambridge University Press, 2008: why the choice can be right when the probabilities are wrong.

**A research paper to read.** [On Discriminative vs. Generative Classifiers: A comparison of logistic regression and naive Bayes](https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html), Andrew Y. Ng and Michael I. Jordan, NIPS 2001. This is a published conference paper.

*Why it matters.* It explains the last chart of this lesson. With much data, logistic regression reaches the lower error. Naive Bayes can reach its own, higher error with far fewer examples.

*Three words first.* A **generative** classifier learns how the features and the classes occur together, and then uses Bayes' rule. A **discriminative** classifier learns the probability of the class from the features directly. The **asymptotic error** is the error that remains when the training set becomes very large.

*How to read it.* Read the abstract and the introduction. Then go to Figure 1: 15 small charts, one for each data set, with the error against the number of training examples. Find charts where the lines cross. Leave the proofs in section 3 for a second reading.

=== exam | Naive Bayes exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a support-message sorter
The energy company wants its sorter, built from scratch so that every number can be explained. Unclear messages must go to a person. Write these functions with the standard library and, if you like, NumPy. Do not use scikit-learn. The model is multinomial naive Bayes. "Words" always means the result of your function `words`.

1. `words(text)`: a list of the words in order, with repeats. Make the text lower case. A word is an unbroken run of **two or more** letters a to z. Everything else separates words, so `"Don't pay 2 bills!"` gives `["don", "pay", "bills"]`.
2. `train(messages, labels)`: a dictionary with three keys. `"n"`: a dictionary from label to number of messages. `"counts"`: a dictionary from label to a dictionary from word to count, with only the words that this label has. `"vocab"`: the sorted list of all different words.
3. `share(model, word, label, alpha=1)`: the smoothed share (count + alpha) / (words in the label + alpha × size of the vocabulary), rounded to 4. The word is always in the vocabulary, but the label may never have used it.
4. `scores(model, text, alpha=1)`: a dictionary from label to log score: natural log of the prior plus the log share of each word in the text. A repeated word counts each time. Skip words that are not in the vocabulary. The prior is the label's messages ÷ all messages, without smoothing. Use unrounded shares, and round only the final score, to 3.
5. `probabilities(model, text, alpha=1)`: a dictionary from label to posterior, rounded to 3. Calculate from **unrounded** log scores. It must also work for a text with thousands of words.
6. `sort_message(model, text, alpha=1, minimum=0.8)`: the label with the highest probability. Return `"person"` if no word of the text is in the vocabulary, or if the highest unrounded probability is below `minimum`. If labels are tied for the highest probability and it is not below `minimum`, return the first of them in alphabetical order. Treat probabilities that differ by less than 0.000000001 as tied.

Every label in the tests has at least one message, and alpha is always greater than 0.

project | messagesorter
