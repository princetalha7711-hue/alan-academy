=== why | Why ML engineering exists
A data scientist trains a model in a notebook: it predicts which patients will be readmitted to hospital within 30 days, with an AUC of 0.84. Everyone is pleased. Six months later, no nurse has seen a single prediction. The notebook only ran on one laptop, used a CSV exported by hand, and nobody knew how to run it every morning.

This is the most common way machine learning fails: not because the model is bad, but because it never becomes a working **system**. ML engineering is the work of building that system.

```python
notebook = {"runs on": "one laptop", "data": "a CSV exported once", "updated": "never", "checked": "by eye"}
system   = {"runs on": "a server", "data": "pulled daily from the hospital database",
            "updated": "retrained monthly", "checked": "automatic tests and alerts"}
for k in notebook:
    print(f"{k:10} | {notebook[k]:22} -> {system[k]}")
```

!def ML engineering | The work of taking a model from an experiment to a reliable service: getting data in automatically, training and versioning models, serving predictions, testing everything, and watching the model once it is live.

?check | In the hospital story, why did the model fail? | Its AUC of 0.84 was too low to be useful | It never became a working system | Nurses refused to look at any predictions | The training data had been made up | 1 | The model itself was good. Nothing ran it on fresh data, every day, where people could use the predictions.

=== lifecycle | The ML lifecycle
Every ML system goes round the same loop. Knowing the stages tells you what to build and where things break:

```python
stages = ["define the problem", "collect and validate data", "build features",
          "train and evaluate", "package and version", "deploy and serve",
          "monitor", "retrain"]
for i, s in enumerate(stages, start=1):
    print(i, s)
print("... and back to stage 2 when the world changes")
```

!def ML lifecycle | The repeating loop of an ML system: define the problem, get and check data, build features, train and evaluate, package, deploy, monitor, and retrain. It is a loop because data keeps changing after launch.

---
Training is one stage of eight. In real projects most of the effort goes into the others. A famous Google paper on "hidden technical debt" drew the model as a small box surrounded by much bigger boxes: data collection, checks, feature extraction, serving, monitoring and configuration.

The loop also explains who does what. A **data scientist** asks the question and finds a model that answers it. An **ML engineer** makes it run automatically and reliably. A **data engineer** builds the pipelines that bring the data. In small teams one person does all three, so you need to know all of it.

?check | Why is the ML lifecycle drawn as a loop and not a line? | Models are trained again on the same data | Data keeps changing after launch | Every stage must be done twice to be safe | Loops are easier to draw on slides | 1 | After a model goes live the world it learned from keeps changing, so you monitor it and go back to collect new data and retrain.

---
drill | lifecycle

=== failures | How ML systems fail
ML systems fail in ways normal software does not. Ordinary code fails loudly with an error; a model fails **silently**: it keeps answering, just wrongly. Four failures you will meet again and again:

| Failure | What happens | Example |
|---|---|---|
| data drift | live data no longer looks like training data | a new hospital opens with older patients |
| training-serving skew | features computed differently in training and in production | age in years in training, in months in the app |
| leakage | training used information not available at prediction time | "discharge summary written" predicts readmission perfectly |
| feedback loop | the model's own decisions change its future data | only flagged patients get follow-up calls, so others look healthy |

!def Training-serving skew | A difference between how features are computed during training and how they are computed when the live model is asked for a prediction. The model sees inputs it was never trained on, and fails without an error.

---
Skew is easy to create by accident and easy to catch with a simple comparison. Here the training code stored weight in kilograms but the app sends pounds:

```python
train_weights = [70, 82, 55, 91, 64]          # kg
live_weights = [154, 181, 121, 200, 141]       # the app sends pounds
mean = lambda xs: sum(xs) / len(xs)
ratio = mean(live_weights) / mean(train_weights)
print(round(ratio, 2))
if ratio > 1.5 or ratio < 0.67:
    print("Warning: live data looks very different from training data")
```

The model would still give an answer for a 154 "kg" patient. Only a check like this notices that something is wrong.

?check | A model keeps answering but its answers became wrong after an app update. Which failure is most likely? | A syntax error in the model code | Training-serving skew | The server ran out of disk space | The network became slow after the update | 1 | Silent wrong answers after a change in how inputs are produced are the typical sign of training-serving skew.

---
drill | failures

=== metrics | Choosing what to measure
A model is good only if it helps with the real goal. There are three levels of metric, and an ML engineer tracks all three:

1. **Model metrics**, offline: accuracy, AUC, error, measured on held-back data.
2. **Business metrics**, online: readmissions avoided, money saved, minutes of nurse time.
3. **System metrics**: how fast predictions come back, how often the service fails, how much it costs.

!def Offline and online metrics | An **offline** metric is measured on stored data before launch, such as test-set accuracy. An **online** metric is measured on real use after launch, such as how many flagged patients were actually helped.

---
Offline numbers do not always predict online results. A readmission model with high recall flags many patients, but if nurses can only call 20 a day, only the top 20 matter. Then the best metric is **precision among the top 20**:

```python
scores = {"P1": .91, "P2": .35, "P3": .78, "P4": .66, "P5": .88, "P6": .12, "P7": .57}
readmitted = {"P1", "P3", "P7"}
capacity = 3
top = sorted(scores, key=scores.get, reverse=True)[:capacity]
hits = sum(1 for p in top if p in readmitted)
print("calls:", top)
print("precision at", capacity, "=", round(hits / capacity, 2))
```

Choose the metric with the people who use the model, before you train.

?check | Nurses can call only 20 patients a day. Which metric fits best? | Accuracy measured on every patient | Precision among the top 20 | The final training loss of the model | How many features the model uses | 1 | Only the 20 called patients get help, so what matters is how many of those 20 really needed it.

---
drill | metrics

=== slo | Service levels and latency
A model in production is a service, and services make promises. A **service level objective (SLO)** is a promise with a number, such as "95% of predictions return within 200 milliseconds".

Averages hide slow requests, so latency is measured with **percentiles**: p50 is the median, p95 is the time that 95% of requests beat, p99 shows the worst 1%.

```python
latencies = [42, 38, 51, 45, 300, 40, 47, 39, 44, 610, 43, 41, 48, 46, 50, 37, 52, 49, 45, 44]
def percentile(xs, p):
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, round(p / 100 * len(xs)) - 1))
    return xs[k]
print("mean:", sum(latencies) / len(latencies))
print("p50:", percentile(latencies, 50), "p95:", percentile(latencies, 95))
print("meets 'p95 under 200 ms'?", percentile(latencies, 95) < 200)
```

!def SLO and percentile latency | A **service level objective** is a measurable promise about a service, such as p95 latency under 200 ms or 99.9% of requests answered. The **p95 latency** is the time below which 95% of requests finish.

---
The mean here is about 88 ms, which looks fine, yet one request in ten took over 300 ms. Users feel the slow ones. That is why SLOs use p95 or p99, never the mean.

An **error budget** is what the SLO allows to go wrong: an SLO of 99.9% success over 30 days allows about 43 minutes of failures. When the budget is used up, the team stops releasing new features and fixes reliability first.

```python
minutes = 30 * 24 * 60
for slo in [0.99, 0.999, 0.9999]:
    print(f"{slo:.2%} allows {round(minutes * (1 - slo), 1)} minutes of failure a month")
```

?check | Latencies are mostly 40 ms with a few at 600 ms. Which number shows the slow requests best? | The mean | The p99 | The minimum | The median | 1 | High percentiles such as p95 and p99 show the slowest requests; the mean and median hide them.

---
drill | slo

=== mistakes | Mistakes to watch for
- **Treating training as the whole job.** Most of the work, and most failures, are in data, serving and monitoring.
- **No owner after launch.** A model needs someone who watches it and decides when to retrain.
- **Choosing the metric after training.** Agree on the business metric first, with the people who use the predictions.
- **Trusting the mean latency.** Use p95 or p99.
- **Computing features twice.** Different code for training and serving creates skew; share one function.
- **Assuming a model that answers is working.** Models fail silently; check inputs and outputs.

=== summary | Summary
| Idea | Remember |
|---|---|
| ML engineering | turning a model into a reliable service |
| lifecycle | problem, data, features, train, package, deploy, monitor, retrain, and round again |
| silent failures | drift, training-serving skew, leakage, feedback loops |
| metrics | model (offline), business (online), system (speed, errors, cost) |
| SLO | a promise with a number; measure latency with p95 or p99 |
| error budget | how much failure the SLO allows before releases stop |

**Interview questions.** *What is the difference between a data scientist and an ML engineer?* The data scientist finds a model that answers the question; the ML engineer makes it run reliably on fresh data, tested, versioned and monitored. *What is training-serving skew and how do you prevent it?* Features computed differently in training and production; share one feature function and compare live inputs with training data. *Why use p95 latency in an SLO?* Averages hide the slow requests users actually notice.

=== exam | ML engineering basics exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a health check for a prediction service
A hospital runs a readmission model as a service. Each request is logged as a dictionary such as `{"ms": 48, "ok": True, "age": 71, "score": 0.83}`. Write the functions of a daily health report.

1. `p95(logs)`: the p95 latency in ms of all requests, using the nearest-rank rule: sort, then take the value at position `ceil(0.95 × n)`, counting from 1.
2. `success_rate(logs)`: the share of requests with `ok` True, rounded to 4 decimals.
3. `meets_slo(logs, p95_ms, success)`: True only if the p95 latency is at or below `p95_ms` **and** the success rate is at least `success`.
4. `skew_alert(logs, train_mean_age, tolerance=0.2)`: True if the mean age of successful requests differs from `train_mean_age` by more than `tolerance` as a fraction (0.2 = 20%).
5. `top_k_precision(logs, readmitted, k)`: among successful requests, take the `k` with the highest scores; return the share whose `id` is in the set `readmitted`, rounded to 2 decimals.

project | health
