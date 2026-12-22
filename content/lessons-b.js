// Hand-written lessons: Deep Learning, ML Engineering, Apache Spark.
// practice.setup (optional) runs before the student's code in the browser Python.

const MINI_SPARK = `# A tiny in-browser stand-in for PySpark's RDD API (same method names).
# Transformations are lazy: nothing runs until an action (collect/count/reduce/take).
from functools import reduce as _reduce
class RDD:
    def __init__(self, src, ops=()):
        self._src, self._ops = src, ops
    def _new(self, op): return RDD(self._src, self._ops + (op,))
    def map(self, f): return self._new(lambda it: map(f, it))
    def filter(self, f): return self._new(lambda it: filter(f, it))
    def flatMap(self, f): return self._new(lambda it: (y for x in it for y in f(x)))
    def reduceByKey(self, f):
        def op(it):
            acc = {}
            for k, v in it: acc[k] = f(acc[k], v) if k in acc else v
            return iter(acc.items())
        return self._new(op)
    def _run(self):
        it = iter(self._src)
        for op in self._ops: it = op(it)
        return list(it)
    def collect(self): return self._run()
    def count(self): return len(self._run())
    def take(self, n): return self._run()[:n]
    def reduce(self, f): return _reduce(f, self._run())
class SparkContext:
    def parallelize(self, data): return RDD(list(data))
sc = SparkContext()
`;

export const LESSONS_B = {
  'dl-1-1': {
    visual: 'neuron',
    sections: [
      { h: 'An artificial neuron', md: `A neuron takes inputs x₁…xₙ, multiplies each by a **weight** w, adds a **bias** b, and passes the sum through an **activation function**:

z = w₁x₁ + w₂x₂ + … + b,   output = activation(z)

Weights say how much each input matters (and in which direction); the bias shifts the threshold. Drag the weight sliders in the visual and watch the decision line rotate and move.` },
      { h: 'The perceptron', md: `Rosenblatt's **perceptron** (1958) uses a step activation: output 1 if z > 0, else 0. Geometrically, w·x + b = 0 is a **line** (a plane in higher dimensions) that splits the input space into two halves.

Learning rule: for each misclassified example, nudge the weights toward it: w ← w + η(y − ŷ)x, b ← b + η(y − ŷ). If the classes *can* be separated by a line, this is guaranteed to converge.`,
        check: { q: 'With w = [1, 1], b = −1.5 and step activation, what is the output for x = [1, 1]?', options: ['0', '1', '-1', '0.5'], answer: 1, why: 'z = 1 + 1 − 1.5 = 0.5 > 0 → 1. That is the AND function.' } },
      { h: 'The XOR problem', md: `XOR outputs 1 when exactly one input is 1. Plot the four points and you will find **no single line** separates the 1s from the 0s. Minsky and Papert (1969) showed this limitation, which contributed to the first "AI winter".

The fix: **stack neurons in layers** with a non-linear activation between them. A hidden layer of two neurons can carve the plane into regions that solve XOR. That stacking is the "deep" in deep learning.` },
      { h: 'From one neuron to a network', md: `A **multi-layer perceptron (MLP)**: input layer → one or more **hidden layers** → output layer. Each layer is a matrix multiply plus bias plus activation:

h = activation(W·x + b)

With enough hidden units and a non-linear activation, an MLP can approximate any continuous function (the **universal approximation theorem**) — but saying a solution *exists* says nothing about how to *find* it. That's what training (lesson 3) is about.`,
        check: { q: 'Why can\'t a single perceptron learn XOR?', options: ['Too few weights', 'XOR is not linearly separable', 'The learning rate is wrong', 'It needs more data'], answer: 1, why: 'No single straight line separates XOR\'s classes.' } },
    ],
    keyPoints: ['Neuron: weighted sum + bias → activation.', 'Perceptron = linear decision boundary.', 'XOR needs hidden layers.', 'Layers + non-linearity = universal approximators.'],
    quiz: [
      { q: 'The bias term lets a neuron…', options: ['Ignore inputs', 'Shift its decision threshold', 'Train faster always', 'Store data'], answer: 1, why: 'b moves the boundary away from the origin.' },
      { q: 'A perceptron\'s decision boundary is…', options: ['A circle', 'A line/hyperplane', 'Any curve', 'A tree'], answer: 1, why: 'w·x + b = 0 is linear.' },
      { q: 'What makes an MLP more powerful than a perceptron?', options: ['More data', 'Hidden layers with non-linear activations', 'A bigger bias', 'Sorting inputs'], answer: 1, why: 'Without non-linearity, stacked layers collapse into one linear map.' },
      { q: 'The universal approximation theorem guarantees…', options: ['Training will succeed', 'A suitable network exists', 'Zero test error', 'Fast inference'], answer: 1, why: 'Existence, not learnability.' },
    ],
    practice: { type: 'code', prompt: 'Implement `perceptron_train(X, y, lr, epochs)` returning (w, b) using the perceptron rule with a step activation (z > 0 → 1). Start from zeros. It must learn the OR function.',
      starter: 'def predict(w, b, x):\n    return 1 if sum(wi*xi for wi, xi in zip(w, x)) + b > 0 else 0\n\ndef perceptron_train(X, y, lr=0.1, epochs=20):\n    pass\n',
      tests: "X = [[0,0],[0,1],[1,0],[1,1]]\nw,b = perceptron_train(X,[0,1,1,1])\nassert [predict(w,b,x) for x in X] == [0,1,1,1], (w,b)\nw,b = perceptron_train(X,[0,0,0,1])\nassert [predict(w,b,x) for x in X] == [0,0,0,1]\nprint('All tests passed!')" },
  },

  'dl-1-2': {
    visual: 'activations',
    sections: [
      { h: 'Why activations exist', md: `Stack linear layers without activations and you get W₃(W₂(W₁x)) = (W₃W₂W₁)x — still one linear function. **Non-linear activation functions** are what let deep networks represent curves, interactions and complex decision boundaries.` },
      { h: 'Sigmoid and tanh', md: `**Sigmoid** σ(z) = 1 / (1 + e⁻ᶻ) squashes to (0, 1). Its derivative σ(z)(1 − σ(z)) is at most **0.25**, and near 0 for large |z|.

**Tanh** squashes to (−1, 1) and is zero-centred (better than sigmoid for hidden layers), but it also **saturates**: the gradient vanishes at the extremes.

In a deep network, backprop multiplies these derivatives layer after layer. Multiply many numbers ≤ 0.25 and the gradient reaching early layers becomes tiny — the **vanishing gradient problem**. Early layers stop learning.`,
        check: { q: 'The maximum derivative of the sigmoid is…', options: ['1', '0.5', '0.25', '0'], answer: 2, why: 'At z = 0, σ = 0.5 and σ(1−σ) = 0.25.' } },
      { h: 'ReLU', md: `**ReLU (Rectified Linear Unit)**: f(z) = max(0, z).

- Derivative is **1 for z > 0** and 0 for z < 0 — no shrinking for active units, so gradients flow through deep networks.
- Extremely cheap to compute (a comparison).
- Produces **sparse** activations (many exact zeros).

ReLU's adoption (Nair & Hinton 2010; Glorot et al. 2011; then AlexNet 2012) was one of the key ingredients that made training deep networks practical. Read the ReLU paper in your library (level 1) — its 2026 revision also traces the function's history.` },
      { h: 'Dying ReLU and the variants', md: `If a neuron's input is always negative (e.g. after a large bad update), its gradient is always 0 and it never recovers: a **dead ReLU**.

Variants:
- **Leaky ReLU**: max(αz, z) with small α (e.g. 0.01) — keeps a small gradient for z < 0.
- **ELU / SELU**: smooth negative part.
- **GELU**: z·Φ(z), smooth; the default in Transformers (BERT, GPT).
- **Swish / SiLU**: z·σ(z), used in many modern CNNs and LLMs.

Rule of thumb: ReLU for CNNs/MLPs as a default, GELU/SiLU in Transformers; sigmoid only at the output for binary probabilities, softmax for multi-class outputs.`,
        check: { q: 'A "dead" ReLU neuron is one that…', options: ['Outputs huge values', 'Always receives negative input so its gradient is always 0', 'Uses sigmoid', 'Has no bias'], answer: 1, why: 'Zero gradient means its weights never update.' } },
    ],
    keyPoints: ['Activations add non-linearity.', 'Sigmoid/tanh saturate → vanishing gradients.', 'ReLU = max(0, z): gradient 1 when active, cheap, sparse.', 'Leaky ReLU fixes dying units; GELU/SiLU in Transformers.'],
    quiz: [
      { q: 'ReLU(−3) = ?', options: ['−3', '0', '3', '0.05'], answer: 1, why: 'max(0, −3) = 0.' },
      { q: 'ReLU helps against vanishing gradients because…', options: ['Its output is bounded', 'Its gradient is 1 for positive inputs', 'It is smooth everywhere', 'It is random'], answer: 1, why: 'Active units pass gradients through unchanged.' },
      { q: 'Which activation is standard in Transformer feed-forward layers?', options: ['Step', 'GELU', 'Sigmoid', 'Linear'], answer: 1, why: 'BERT and GPT use GELU.' },
      { q: 'Best output activation for 10-class classification?', options: ['ReLU', 'Softmax', 'Tanh', 'Leaky ReLU'], answer: 1, why: 'Softmax gives a probability distribution over classes.' },
    ],
    practice: { type: 'code', prompt: 'Implement relu, relu_grad (use 0 at z = 0), leaky_relu (alpha=0.01) and sigmoid for a single float.',
      starter: 'import math\n\ndef relu(z):\n    pass\n\ndef relu_grad(z):\n    pass\n\ndef leaky_relu(z, alpha=0.01):\n    pass\n\ndef sigmoid(z):\n    pass\n',
      tests: "assert relu(-2) == 0 and relu(3) == 3\nassert relu_grad(-1) == 0 and relu_grad(2) == 1 and relu_grad(0) == 0\nassert abs(leaky_relu(-10) + 0.1) < 1e-9 and leaky_relu(5) == 5\nassert abs(sigmoid(0) - 0.5) < 1e-9\nassert sigmoid(10) > 0.99\nprint('All tests passed!')" },
  },

  'dl-1-3': {
    visual: 'backprop',
    sections: [
      { h: 'The training loop', md: `Every neural network, from a 3-neuron toy to GPT, trains with the same loop:

1. **Forward pass** – compute predictions from inputs.
2. **Loss** – measure how wrong they are (MSE for regression, cross-entropy for classification).
3. **Backward pass** – compute the gradient of the loss with respect to every weight.
4. **Update** – step each weight against its gradient (gradient descent / Adam).

Repeat over many mini-batches; one full pass over the data is an **epoch**.` },
      { h: 'Backpropagation = chain rule', md: `A network is a composition of functions, so derivatives come from the **chain rule**. For y = f(g(x)): dy/dx = f′(g(x)) · g′(x).

Tiny example, one neuron with ReLU and squared loss: z = w·x + b, a = ReLU(z), L = (a − y)².
With x = 2, w = 0.5, b = 0, y = 2: z = 1, a = 1, L = 1.
- ∂L/∂a = 2(a − y) = −2
- ∂a/∂z = 1 (z > 0)
- ∂z/∂w = x = 2
- so **∂L/∂w = −2 · 1 · 2 = −4**. With η = 0.1: w ← 0.5 + 0.4 = 0.9. The prediction moves toward 2.

**Backprop** applies this systematically from the output backwards, reusing each intermediate result so all gradients cost about as much as one forward pass.`,
        check: { q: 'In the example, what is ∂L/∂b?', options: ['−4', '−2', '2', '0'], answer: 1, why: '∂z/∂b = 1, so ∂L/∂b = −2 · 1 · 1 = −2.' } },
      { h: 'Cross-entropy for classification', md: `For classification the network outputs probabilities via softmax; the loss is **cross-entropy**: L = −log(p of the correct class). Predict the right class with p = 0.9 → loss 0.105; with p = 0.1 → loss 2.30. Confident wrong answers are punished hard.

Every standard loss is a negative log-likelihood of an assumed output distribution: Gaussian → MSE, Bernoulli → binary cross-entropy, categorical → cross-entropy.` },
      { h: 'Diagnosing training', md: `The highest-value habit: **look at training error first**.

- **High training loss** → the model can't even fit the data: increase capacity, train longer, fix the learning rate, check for bugs. More data will *not* help.
- **Low training loss, high validation loss** → overfitting: more data, augmentation, dropout, weight decay, early stopping.
- **Loss is NaN or exploding** → learning rate too high, bad initialisation, missing normalisation.

Always try to overfit a tiny batch (e.g. 10 examples) first — if the model can't, there's a bug.`,
        check: { q: 'Training loss stays high and flat. Will collecting more data help?', options: ['Yes, always', 'No — the problem is capacity/optimisation', 'Only with dropout', 'Only on GPUs'], answer: 1, why: 'High training error means the model/optimiser can\'t fit what it already has.' } },
    ],
    keyPoints: ['Loop: forward → loss → backward → update.', 'Backprop = chain rule applied output-to-input.', 'Cross-entropy punishes confident wrong answers.', 'Check training error first; overfit a tiny batch to find bugs.'],
    quiz: [
      { q: 'One epoch is…', options: ['One weight update', 'One pass over the whole training set', 'One layer', 'One prediction'], answer: 1, why: 'Epoch = all training examples seen once.' },
      { q: 'Cross-entropy loss when the correct class has p = 1.0 is…', options: ['1', '0', 'Infinity', '0.5'], answer: 1, why: '−log(1) = 0.' },
      { q: 'Training loss low, validation loss rising. Diagnosis?', options: ['Underfitting', 'Overfitting', 'Bug in data loading only', 'Learning rate too small'], answer: 1, why: 'The model is memorising training data.' },
      { q: 'Why is backprop efficient?', options: ['It skips layers', 'It reuses intermediate results from the forward pass', 'It uses random gradients', 'It only updates the last layer'], answer: 1, why: 'Dynamic programming over the computation graph.' },
    ],
    practice: { type: 'code', prompt: 'Train a single ReLU neuron a = relu(w*x + b) with squared loss on the data below. Implement `step(w, b, x, y, lr)` doing one SGD update on one example and returning (w, b). Use the chain rule from the lesson (treat relu gradient at 0 as 0).',
      starter: 'def step(w, b, x, y, lr):\n    pass\n',
      tests: "w,b = step(0.5,0.0,2,2,0.1)\nassert abs(w-0.9)<1e-9 and abs(b-0.2)<1e-9, (w,b)\nw,b = 0.5,0.1\ndata = [(1,3),(2,5),(3,7),(4,9)]\nfor _ in range(500):\n    for x,y in data:\n        w,b = step(w,b,x,y,0.01)\nassert abs(w-2)<0.05 and abs(b-1)<0.15, (w,b)\nprint('All tests passed!')" },
  },

  'mle-1-1': {
    visual: 'lifecycle',
    sections: [
      { h: 'Only a small part is the model', md: `In a famous Google paper ("Hidden Technical Debt in Machine Learning Systems", 2015) the ML code was drawn as a tiny box surrounded by much larger ones: data collection, verification, feature extraction, configuration, serving infrastructure, monitoring.

An **ML engineer** owns that whole system: making models reproducible, deployable, observable and maintainable. **MLOps** is the set of practices (borrowed from DevOps) that make this repeatable.` },
      { h: 'The lifecycle', md: `1. **Problem framing** – business goal → ML task → success metric.
2. **Data** – ingestion, validation, labelling, versioning.
3. **Experimentation** – features, models, tracked experiments.
4. **Training pipeline** – automated, reproducible training.
5. **Evaluation & approval** – offline metrics, fairness checks, model registry.
6. **Deployment** – batch or real-time serving, gradual rollout.
7. **Monitoring** – performance, latency, data drift, cost.
8. **Retraining** – triggered by schedule or drift, back to step 4.

It's a loop, not a line. Click through the stages in the visual.`,
        check: { q: 'Which stage detects that incoming data no longer looks like training data?', options: ['Deployment', 'Monitoring', 'Problem framing', 'Labelling'], answer: 1, why: 'Monitoring watches for data and concept drift in production.' } },
      { h: 'MLOps maturity', md: `- **Level 0 – manual**: notebooks, hand-copied model files, no monitoring. Most teams start here.
- **Level 1 – automated training pipeline**: retraining runs from code on new data; experiments and models are tracked.
- **Level 2 – CI/CD for ML**: code, data and model changes are tested and deployed automatically; monitoring triggers retraining.

The Kreuzberger et al. MLOps paper in your library (level 2) maps the principles, components and roles in detail.` },
      { h: 'Roles and principles', md: `Roles: data scientist, data engineer, ML engineer, DevOps/platform engineer, software engineer, domain expert (e.g. a clinician), and a product owner.

Core principles: **version everything** (code, data, models, config), **automate** (pipelines, tests, deployment), **reproducibility**, **continuous monitoring**, **feedback loops**, and **collaboration**. A model that can't be reproduced can't be debugged, audited or improved.`,
        check: { q: 'Why version data as well as code?', options: ['To save disk space', 'The same code on different data gives a different model; you need both to reproduce it', 'Git requires it', 'It speeds up training'], answer: 1, why: 'A model is a function of code + data + config.' } },
    ],
    keyPoints: ['The model is a small part of an ML system.', 'Lifecycle is a loop ending in monitoring and retraining.', 'MLOps levels 0 → 2: manual → automated pipelines → CI/CD.', 'Version code, data, models and config.'],
    quiz: [
      { q: 'A model registry stores…', options: ['Raw logs', 'Versioned, approved models with metadata', 'User passwords', 'Feature ideas'], answer: 1, why: 'It tracks which model version is staged or in production.' },
      { q: 'MLOps level 0 is characterised by…', options: ['Full CI/CD', 'Manual, notebook-driven processes', 'Feature stores', 'Automated retraining'], answer: 1, why: 'Level 0 = manual steps.' },
      { q: 'Retraining should be triggered by…', options: ['Only manual decisions', 'A schedule or detected drift/performance drop', 'Every request', 'Never'], answer: 1, why: 'Automated triggers keep models fresh.' },
      { q: 'Which is NOT a core MLOps principle?', options: ['Versioning', 'Automation', 'Monitoring', 'Avoiding all documentation'], answer: 3, why: 'Documentation supports reproducibility and audits.' },
    ],
    practice: { type: 'written', prompt: 'You inherit a churn model that a data scientist trains by hand in a notebook every quarter and emails as a .pkl file. List the 5 most important changes you would make to move it to MLOps level 1, in order, and why each matters.' },
  },

  'mle-1-2': {
    visual: 'api',
    sections: [
      { h: 'Notebooks are for exploring', md: `Notebooks are perfect for exploration but poor for production: hidden state from out-of-order cells, no tests, hard to review, hard to import. Moving to production means turning the useful parts into a **package**: modules with functions, a pinned environment, tests and a clear entry point.` },
      { h: 'Structure of a small ML service', md: `A typical layout:
- **features.py** – the exact same feature code for training *and* serving (avoids **training/serving skew**).
- **train.py** – loads data, trains, evaluates, saves the model artifact with its version and metrics.
- **predict.py** – loads the artifact once at start-up; validates input; returns predictions.
- **app.py** – an HTTP API (e.g. FastAPI) exposing /predict and /health.
- **tests/** – unit tests for features and input validation, plus a smoke test of the API.
- **requirements.txt / pyproject** with pinned versions; a **Dockerfile**.`,
        check: { q: 'Training/serving skew happens when…', options: ['The model is too large', 'Features are computed differently in training and in production', 'The API is slow', 'Tests are missing'], answer: 1, why: 'Different feature code paths produce different inputs for the same raw data.' } },
      { h: 'Validate inputs at the boundary', md: `Production inputs are messy: missing fields, wrong types, negative ages, values far outside the training range. Validate *before* predicting:
- required fields present, correct types,
- values in plausible ranges,
- return a clear **4xx error** for bad input instead of a silent nonsense prediction.

Libraries like **Pydantic** (used by FastAPI) declare these rules as a schema. Also log every request and prediction (without personal data you don't need) — monitoring depends on it.` },
      { h: 'Batch vs real-time', md: `- **Batch**: score a whole table on a schedule (nightly churn scores into a warehouse). Simple, cheap, high throughput; Spark is common here.
- **Real-time (online)**: an API answers each request in milliseconds (fraud check at payment time). Needs latency budgets, autoscaling and fallbacks.

Choose by *when the decision is needed*. Many systems need both.`,
        check: { q: 'Daily risk scores for 5 million customers for tomorrow\'s marketing campaign — best fit?', options: ['Real-time API', 'Batch scoring', 'Edge device', 'Manual Excel'], answer: 1, why: 'Decisions are needed once a day for a large table.' } },
    ],
    keyPoints: ['Move notebook logic into tested modules.', 'Share feature code between training and serving.', 'Validate inputs; return clear errors.', 'Batch vs real-time depends on when the decision is needed.'],
    quiz: [
      { q: 'Why load the model once at start-up rather than per request?', options: ['Security', 'Loading is slow; doing it per request adds latency', 'It changes predictions', 'Python requires it'], answer: 1, why: 'Model deserialisation can take seconds.' },
      { q: 'A /health endpoint is used for…', options: ['Training', 'Letting load balancers/orchestrators check the service is alive', 'Storing data', 'Feature engineering'], answer: 1, why: 'Liveness/readiness checks.' },
      { q: 'Pinned dependency versions help…', options: ['Speed', 'Reproducibility', 'Accuracy', 'Data labelling'], answer: 1, why: 'Same versions → same behaviour across environments.' },
      { q: 'A request has age = −5. Best behaviour?', options: ['Predict anyway', 'Return a 4xx validation error', 'Crash the server', 'Replace with random age'], answer: 1, why: 'Reject invalid input explicitly.' },
    ],
    practice: { type: 'code', prompt: 'Write `validate(payload)` for a heart-risk API. Required: age (int 0–120), systolic_bp (number 60–250), smoker (bool). Return a list of error strings (empty list if valid). Booleans must not be accepted as ages.',
      starter: 'def validate(payload):\n    errors = []\n    # your checks here\n    return errors\n',
      tests: "assert validate({'age':50,'systolic_bp':130,'smoker':False}) == []\nassert len(validate({'age':-5,'systolic_bp':130,'smoker':False})) == 1\nassert len(validate({'systolic_bp':130})) >= 2\nassert len(validate({'age':True,'systolic_bp':130,'smoker':False})) == 1\nassert len(validate({'age':40,'systolic_bp':'high','smoker':True})) == 1\nprint('All tests passed!')" },
  },

  'mle-1-3': {
    visual: 'drift',
    sections: [
      { h: 'Models decay', md: `A model is trained on a snapshot of the world; the world keeps moving. Customer behaviour shifts, a hospital buys a new scanner, a pandemic changes everything. Performance silently degrades — ML systems rarely crash, they just become **quietly wrong**. That's why monitoring is not optional.` },
      { h: 'Kinds of drift', md: `- **Data (covariate) drift** – the input distribution P(X) changes. E.g. the average age of app users drops after a TikTok campaign.
- **Concept drift** – the relationship P(Y | X) changes. The same transaction pattern that used to be normal is now fraud.
- **Label/prior drift** – the base rate P(Y) changes (more positives than before).
- **Upstream data issues** – a column renamed, units switched from kg to lb, a sensor failing. Often the most common cause!

Drag the shift slider in the visual to see a feature's distribution move away from the training baseline.`,
        check: { q: 'A lab changes its glucose units from mg/dL to mmol/L. This is best described as…', options: ['Concept drift', 'An upstream data issue causing input drift', 'Label drift', 'Overfitting'], answer: 1, why: 'Same reality, different encoding — the inputs shift because of a pipeline change.' } },
      { h: 'Measuring drift: PSI', md: `The **Population Stability Index** compares a feature's distribution in production with the training baseline, using bins:

PSI = Σ (pᵢ − qᵢ) · ln(pᵢ / qᵢ)

where qᵢ is the baseline share in bin i and pᵢ the current share. Common rule of thumb: **< 0.1** stable, **0.1–0.25** moderate shift (investigate), **> 0.25** major shift (act). Other tools: the Kolmogorov–Smirnov test for numeric features, chi-square for categorical, and KL/JS divergence.` },
      { h: 'What to monitor', md: `1. **Service health** – latency, errors, throughput.
2. **Data quality** – missing values, schema, ranges.
3. **Input drift** – PSI/KS per important feature.
4. **Prediction drift** – distribution of scores.
5. **Model performance** – accuracy/recall once true labels arrive (often delayed by weeks).
6. **Business KPIs** – the outcome the model was built for.

Alert on thresholds, and connect alerts to a runbook: investigate → fix data or retrain → validate → redeploy.`,
        check: { q: 'True labels arrive 60 days late. What can you monitor in the meantime?', options: ['Nothing', 'Input drift and prediction drift', 'Only accuracy', 'Only training loss'], answer: 1, why: 'Distribution shifts are early-warning proxies before labels arrive.' } },
    ],
    keyPoints: ['Models degrade silently as the world changes.', 'Data drift P(X), concept drift P(Y|X), label drift P(Y), pipeline bugs.', 'PSI < 0.1 stable, > 0.25 major.', 'Monitor health, data, drift, predictions, performance, KPIs.'],
    quiz: [
      { q: 'Concept drift means…', options: ['Inputs change only', 'The input→output relationship changes', 'The server slows down', 'Labels are missing'], answer: 1, why: 'P(Y|X) changes.' },
      { q: 'PSI of 0.3 suggests…', options: ['Stable', 'Major shift — act', 'Perfect model', 'Nothing'], answer: 1, why: 'Above 0.25 is usually treated as significant.' },
      { q: 'Which is an early-warning signal before labels arrive?', options: ['Final accuracy', 'Prediction score distribution shift', 'Training loss', 'Model size'], answer: 1, why: 'Prediction drift is visible immediately.' },
      { q: 'A common, often overlooked cause of drift is…', options: ['Upstream pipeline/schema changes', 'Too many GPUs', 'Using Python', 'Unit tests'], answer: 0, why: 'Renamed columns, unit changes and broken sensors are frequent.' },
    ],
    practice: { type: 'code', prompt: 'Implement `psi(expected, actual)` where both are lists of bin proportions summing to 1. Replace any 0 with 1e-6 before computing to avoid log(0).',
      starter: 'import math\n\ndef psi(expected, actual):\n    pass\n',
      tests: "assert abs(psi([0.25]*4,[0.25]*4)) < 1e-12\nv = psi([0.5,0.5],[0.9,0.1])\nassert 0.8 < v < 0.9, v\nassert psi([0.5,0.5,0.0],[0.4,0.4,0.2]) > 0.25\nprint('All tests passed!')" },
  },

  'sp-1-1': {
    visual: 'spark',
    sections: [
      { h: 'When one machine is not enough', md: `Pandas loads data into one computer's memory. That works up to a few gigabytes. Hospital claims for a whole country, clickstreams for a big retailer, years of sensor logs — terabytes — don't fit.

**Apache Spark** (from UC Berkeley's AMPLab, 2009) splits the data and the work across a **cluster** of machines and coordinates them, while letting you write code that looks almost like single-machine Python or SQL.` },
      { h: 'Driver, executors, partitions', md: `- The **driver** runs your program, builds an execution plan and schedules tasks.
- **Executors** are worker processes on cluster nodes that run tasks and hold data in memory.
- Data is split into **partitions**; one **task** processes one partition. More partitions → more parallelism (up to the number of cores).
- A **cluster manager** (Kubernetes, YARN, Databricks, standalone) provides the machines.

In the visual, watch a dataset split into partitions, each processed in parallel by a different executor.`,
        check: { q: 'In Spark, one task processes…', options: ['The whole dataset', 'One partition', 'One column', 'One executor'], answer: 1, why: 'Tasks map one-to-one onto partitions within a stage.' } },
      { h: 'Why Spark is fast', md: `Earlier systems (Hadoop MapReduce) wrote intermediate results to disk between every step. Spark keeps them **in memory** where possible and plans the whole computation as a **DAG** (directed acyclic graph) before running it, so it can pipeline steps and avoid unnecessary work. For iterative jobs like machine learning, this was 10–100× faster.

The expensive operation to watch: a **shuffle** — redistributing data across the network so that, e.g., all rows with the same key end up on the same machine (needed for groupBy and joins).` },
      { h: 'The Spark ecosystem', md: `- **Spark Core / RDDs** – the low-level engine (next lesson).
- **Spark SQL & DataFrames** – the main API today, optimised by Catalyst.
- **Structured Streaming** – real-time data.
- **MLlib** – distributed machine learning (paper in your library, level 3).
- **GraphX / GraphFrames** – graph processing.

Data scientists usually meet Spark through **PySpark** on Databricks or a cloud service.`,
        check: { q: 'Which operation is usually the most expensive in a Spark job?', options: ['map', 'filter', 'shuffle', 'show'], answer: 2, why: 'Shuffles move data across the network and often spill to disk.' } },
    ],
    keyPoints: ['Spark distributes data and computation across a cluster.', 'Driver plans; executors run tasks; one task per partition.', 'In-memory + DAG planning = speed.', 'Shuffles are the expensive step.'],
    quiz: [
      { q: 'The Spark driver…', options: ['Stores all data', 'Runs the main program and schedules tasks', 'Is a type of disk', 'Only exists in streaming'], answer: 1, why: 'It coordinates the job.' },
      { q: 'Spark beats MapReduce on iterative ML mainly because…', options: ['It uses Java', 'It keeps intermediate data in memory', 'It has no shuffles', 'It needs fewer machines'], answer: 1, why: 'Avoids writing to disk between iterations.' },
      { q: 'More partitions than cores means…', options: ['Errors', 'Tasks queue and run in waves', 'Data loss', 'Faster always'], answer: 1, why: 'Executors process partitions as cores free up.' },
      { q: 'Today\'s main Spark API for data scientists is…', options: ['RDD only', 'DataFrames / Spark SQL', 'MapReduce', 'Hive'], answer: 1, why: 'DataFrames are optimised and expressive.' },
    ],
    practice: { type: 'written', prompt: 'A hospital network wants to compute each patient\'s average lab value per year from 4 TB of records. Explain how Spark would split this work (partitions, tasks, executors), which step causes a shuffle and why, and one thing you would do to keep the job efficient.' },
  },

  'sp-1-2': {
    visual: 'lazy',
    sections: [
      { h: 'RDDs', md: `An **RDD (Resilient Distributed Dataset)** is an immutable collection split into partitions across the cluster. *Resilient* because Spark remembers the **lineage** — the steps that built it — and can recompute a lost partition instead of keeping copies.

You rarely write RDD code in new projects (DataFrames are faster), but RDDs teach how Spark *thinks*, and they appear in interviews and older code.` },
      { h: 'Transformations vs actions', md: `- **Transformations** build a new RDD from an old one: map, filter, flatMap, reduceByKey, join… They are **lazy** — Spark only records them in the plan.
- **Actions** ask for a result: collect, count, take, reduce, saveAsTextFile… Only an action triggers execution.

Laziness lets Spark see the whole pipeline and optimise it (e.g. combine map and filter into one pass over each partition).`,
        check: { q: 'Which of these triggers computation?', options: ['map', 'filter', 'count', 'flatMap'], answer: 2, why: 'count is an action; the others are lazy transformations.' } },
      { h: 'Word count — the "hello world" of Spark', md: `~~~python
lines = sc.parallelize(["spark is fast", "spark is lazy"])
counts = (lines.flatMap(lambda l: l.split())
               .map(lambda w: (w, 1))
               .reduceByKey(lambda a, b: a + b))
counts.collect()   # [('spark', 2), ('is', 2), ('fast', 1), ('lazy', 1)]
~~~
flatMap turns each line into many words; map makes (word, 1) pairs; reduceByKey sums the counts per word — this step **shuffles** so equal words meet on the same partition. Nothing runs until collect().` },
      { h: 'Narrow vs wide', md: `- **Narrow** transformations (map, filter): each output partition depends on one input partition — no data movement.
- **Wide** transformations (reduceByKey, groupByKey, join): need data from many partitions → a **shuffle** and a new **stage**.

Tip: prefer **reduceByKey** over **groupByKey(...).mapValues(sum)** — reduceByKey combines values *within* each partition before shuffling, sending far less data over the network.

In this course's coding lab, a tiny in-browser RDD with the same method names lets you practise right here.`,
        check: { q: 'Why is reduceByKey usually better than groupByKey for sums?', options: ['It sorts keys', 'It pre-aggregates within partitions before the shuffle', 'It avoids all shuffles', 'It is an action'], answer: 1, why: 'Map-side combining shrinks the shuffle.' } },
    ],
    keyPoints: ['RDD = immutable partitioned data + lineage.', 'Transformations are lazy; actions execute.', 'Wide transformations shuffle and start a new stage.', 'Prefer reduceByKey to groupByKey for aggregation.'],
    quiz: [
      { q: 'If a partition is lost, Spark…', options: ['Fails the job', 'Recomputes it from lineage', 'Ignores it', 'Asks the user'], answer: 1, why: 'Lineage enables recomputation.' },
      { q: 'map is a…', options: ['Wide transformation', 'Narrow transformation', 'Action', 'Shuffle'], answer: 1, why: 'Each output partition depends on one input partition.' },
      { q: 'collect() on a 2 TB RDD is risky because…', options: ['It is lazy', 'It brings all data to the driver\'s memory', 'It deletes data', 'It shuffles twice'], answer: 1, why: 'The driver can run out of memory.' },
      { q: 'flatMap differs from map because…', options: ['It is an action', 'Each input can produce zero or many outputs', 'It shuffles', 'It sorts'], answer: 1, why: 'Outputs are flattened.' },
    ],
    practice: { type: 'code', prompt: 'Using the provided `sc` (a mini RDD engine with PySpark method names), write `word_counts(lines)` that returns a dict {word: count} for a list of lines, lower-casing words, using flatMap, map and reduceByKey. Also write `long_words(lines, n)` returning the count of words longer than n characters using filter and count.',
      setup: MINI_SPARK,
      starter: 'def word_counts(lines):\n    rdd = sc.parallelize(lines)\n    # your code here\n    pass\n\ndef long_words(lines, n):\n    pass\n',
      tests: "wc = word_counts(['Spark is fast', 'spark is lazy'])\nassert wc == {'spark':2,'is':2,'fast':1,'lazy':1}, wc\nassert long_words(['Spark is fast', 'spark is lazy'], 4) == 2\nprint('All tests passed!')" },
  },

  'sp-1-3': {
    visual: 'catalyst',
    sections: [
      { h: 'DataFrames', md: `A **DataFrame** is a distributed table with named, typed columns — like a pandas DataFrame or a SQL table, but spread across the cluster. You describe *what* you want; Spark decides *how*.

~~~python
df = spark.read.parquet("s3://bucket/claims/")
(df.filter(df.year == 2025)
   .groupBy("hospital_id")
   .agg(F.avg("cost").alias("avg_cost"))
   .orderBy(F.desc("avg_cost"))
   .show(10))
~~~` },
      { h: 'Spark SQL', md: `The same query in SQL:

~~~sql
SELECT hospital_id, AVG(cost) AS avg_cost
FROM claims WHERE year = 2025
GROUP BY hospital_id ORDER BY avg_cost DESC LIMIT 10
~~~
Register a DataFrame with df.createOrReplaceTempView("claims") and run spark.sql(...). Both APIs compile to the **same plan** — use whichever reads better; analysts often prefer SQL, engineers mix both.`,
        check: { q: 'A DataFrame query and the equivalent Spark SQL query…', options: ['Run on different engines', 'Compile to the same optimised plan', 'SQL is always slower', 'DataFrames skip optimisation'], answer: 1, why: 'Both go through Catalyst into one physical plan.' } },
      { h: 'Catalyst: the optimiser', md: `Because Spark knows the schema and the full query, the **Catalyst** optimiser rewrites your plan before running it:
1. **Analysis** – resolve column names and types.
2. **Logical optimisation** – e.g. **predicate pushdown** (filter as early as possible, even inside the Parquet reader), **column pruning** (read only needed columns), constant folding.
3. **Physical planning** – choose join strategies (broadcast vs sort-merge), with **Adaptive Query Execution** adjusting at runtime.
4. **Code generation** (Tungsten) – compile to efficient JVM bytecode.

Call df.explain() to see the plan. This is why DataFrames usually beat hand-written RDD code and Python UDFs.` },
      { h: 'Good habits', md: `- Prefer **built-in functions** (pyspark.sql.functions) to Python UDFs — UDFs are a black box to Catalyst and move data between JVM and Python.
- Use **Parquet/Delta** (columnar, compressed) instead of CSV for big data.
- Filter and select columns **early**.
- Don't call collect() or toPandas() on big data — aggregate first.
- Check df.printSchema(): wrong types (numbers as strings) are a top source of bugs.`,
        check: { q: 'Why can a Python UDF slow a query down?', options: ['UDFs are illegal', 'Catalyst can\'t optimise inside it and rows must be serialised to Python', 'UDFs only run on the driver', 'They force CSV'], answer: 1, why: 'Opaque to the optimiser + JVM↔Python transfer cost.' } },
    ],
    keyPoints: ['DataFrames = distributed typed tables; you say what, Spark decides how.', 'SQL and DataFrame APIs compile to the same plan.', 'Catalyst: pushdown, pruning, join choice, codegen.', 'Prefer built-ins and Parquet; filter early; avoid collect on big data.'],
    quiz: [
      { q: 'Predicate pushdown means…', options: ['Pushing code to GitHub', 'Applying filters as early as possible, even in the file reader', 'Sorting first', 'Caching everything'], answer: 1, why: 'Less data is read and processed.' },
      { q: 'df.explain() shows…', options: ['The data', 'The query execution plan', 'The schema only', 'Cluster costs'], answer: 1, why: 'It prints logical/physical plans.' },
      { q: 'Best storage format for large analytical tables?', options: ['CSV', 'Parquet / Delta', 'Excel', 'TXT'], answer: 1, why: 'Columnar, compressed, supports pushdown.' },
      { q: 'Column pruning means…', options: ['Deleting columns from disk', 'Reading only the columns the query needs', 'Renaming columns', 'Sorting columns'], answer: 1, why: 'Columnar formats let Spark skip unused columns.' },
    ],
    practice: { type: 'written', prompt: 'Write the PySpark DataFrame code AND the Spark SQL query that, from a table `visits(patient_id, visit_date, department, cost)`, returns the top 5 departments by total cost in 2025, along with the number of distinct patients per department. Then explain one optimisation Catalyst would apply.' },
  },
};
