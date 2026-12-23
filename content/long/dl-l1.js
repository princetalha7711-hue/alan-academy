// Deep Learning, level 1 (long form): dl-1-1 .. dl-1-4.
export default {
  'dl-1-1': {
    minutes: 40,
    objectives: [
      `Compute the output of an artificial neuron by hand from its weights, bias and inputs`,
      `Explain the decision boundary w·x + b = 0 geometrically, including what the bias and the weight vector do to it`,
      `Run the perceptron learning rule on a small dataset, by hand and in vectorised numpy`,
      `Prove to yourself that XOR is not linearly separable, and build a two-layer network of perceptrons that solves it`,
      `Connect the perceptron to logistic regression and to the neurons used in modern deep networks`,
    ],
    prerequisites: [],
    visual: 'neuron', visualAt: 2,
    sections: [
      { h: `A neuron is a weighted vote`, md: `Before any mathematics, think about how an experienced triage nurse decides whether a patient needs to be seen urgently. They look at a handful of signals: heart rate, temperature, blood pressure, how the patient looks. Some signals count for a lot, some for a little, and some push the decision the other way. Then, somewhere in their head, there is a threshold: enough evidence and the patient goes to the front of the queue.

An **artificial neuron** is exactly that procedure written down as arithmetic. It receives numbers (the inputs), multiplies each one by a **weight** that says how much that input matters and in which direction, adds everything up together with a **bias**, and then passes the total through an **activation function** that turns the total into an output.

Three ideas carry the whole lesson:

- A **positive weight** means "more of this input pushes towards yes". A **negative weight** means "more of this input pushes towards no". A weight near zero means "ignore this input".
- The **bias** is the neuron's built-in leaning before it has seen any evidence. A large negative bias makes the neuron sceptical: it needs a lot of positive evidence to fire.
- The **activation** decides what shape the output takes. The original perceptron used a hard step: output 1 if the total is positive, otherwise 0.

Biological neurons inspired the name, and the analogy is loose: a real neuron integrates signals from its dendrites and fires once a membrane threshold is crossed. Do not lean on the biology much further than that. What matters for you as a practitioner is that this tiny unit, repeated millions of times and stacked in layers, is the building block of every network you will train in this course.` },

      { h: `Worked example: a neuron that computes AND`, md: `Take two inputs x₁ and x₂, each either 0 or 1. Choose weights w₁ = 1, w₂ = 1 and bias b = −1.5. The neuron computes the **pre-activation** (also called the logit or net input)

z = w₁x₁ + w₂x₂ + b

and outputs ŷ = 1 if z > 0, else 0. Work through all four inputs:

| x₁ | x₂ | z = x₁ + x₂ − 1.5 | ŷ |
|---|---|---|---|
| 0 | 0 | −1.5 | 0 |
| 0 | 1 | −0.5 | 0 |
| 1 | 0 | −0.5 | 0 |
| 1 | 1 | 0.5 | 1 |

That is the logical AND function: only when both inputs are on does the evidence beat the threshold. Notice what each number did. The weights are equal, so the neuron treats both inputs as equally important. The bias of −1.5 means one input alone (total 1) is not enough, but two inputs (total 2) are.

Now change only the bias to b = −0.5. The sums become −0.5, 0.5, 0.5, 1.5 and the outputs 0, 1, 1, 1: the neuron now computes OR. Same weights, different threshold, different logic. Change the weights to w₁ = −1, w₂ = 0 with b = 0.5 and you get NOT x₁, because z = 0.5 when x₁ = 0 and −0.5 when x₁ = 1.

This is worth pausing on. A single neuron with hand-chosen numbers already implements the basic gates of digital logic. Learning, which comes in the next sections, is simply a procedure for finding such numbers automatically from examples instead of choosing them by hand.`,
        check: { q: `A neuron has w = [2, −1], b = −1 and a step activation (output 1 if z > 0). What does it output for x = [1, 0.5]?`, options: [`0, because z = −0.5`, `1, because z = 0.5`, `0, because z = 0`, `1, because z = 1.5`], answer: 1, why: `z = 2·1 + (−1)·0.5 − 1 = 2 − 0.5 − 1 = 0.5, which is positive, so the output is 1.` },
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
  <defs><marker id="a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
  <circle cx="80" cy="90" r="24" fill="var(--fig-soft)"/>
  <circle cx="80" cy="210" r="24" fill="var(--fig-soft)"/>
  <text x="80" y="95" text-anchor="middle" fill="currentColor" stroke="none">x₁</text>
  <text x="80" y="215" text-anchor="middle" fill="currentColor" stroke="none">x₂</text>
  <line x1="104" y1="96" x2="268" y2="142" marker-end="url(#a1)"/>
  <line x1="104" y1="204" x2="268" y2="158" marker-end="url(#a1)"/>
  <text x="170" y="105" fill="currentColor" stroke="none">w₁ = 1</text>
  <text x="170" y="205" fill="currentColor" stroke="none">w₂ = 1</text>
  <circle cx="300" cy="150" r="32" fill="var(--fig-accent)" fill-opacity="0.25"/>
  <text x="300" y="148" text-anchor="middle" fill="currentColor" stroke="none">Σ + b</text>
  <text x="300" y="165" text-anchor="middle" fill="currentColor" stroke="none">b = −1.5</text>
  <line x1="300" y1="40" x2="300" y2="116" marker-end="url(#a1)"/>
  <text x="310" y="50" fill="currentColor" stroke="none">bias (constant)</text>
  <line x1="332" y1="150" x2="398" y2="150" marker-end="url(#a1)"/>
  <text x="365" y="140" text-anchor="middle" fill="currentColor" stroke="none">z</text>
  <rect x="400" y="120" width="80" height="60" rx="8" fill="var(--fig-soft)"/>
  <polyline points="412,165 440,165 440,135 468,135" stroke="var(--fig-accent-2)" stroke-width="2.5"/>
  <text x="440" y="198" text-anchor="middle" fill="currentColor" stroke="none">step(z)</text>
  <line x1="480" y1="150" x2="560" y2="150" marker-end="url(#a1)"/>
  <text x="575" y="155" fill="currentColor" stroke="none">ŷ</text>
  <text x="320" y="270" text-anchor="middle" fill="currentColor" stroke="none">z = w₁x₁ + w₂x₂ + b,   ŷ = 1 if z &gt; 0 else 0</text>
</svg>`,
          caption: `A perceptron computing AND: inputs are multiplied by weights, summed with the bias into z, and passed through a step activation.` } },

      { h: `The formal definition and its geometry`, md: `With n inputs, collect them in a vector x = (x₁, …, xₙ) and the weights in w = (w₁, …, wₙ). The neuron computes

z = w · x + b = Σᵢ wᵢxᵢ + b,   ŷ = φ(z)

Symbol by symbol:

- **x** is one example, a vector of n features (for a patient: age, heart rate, lactate, …).
- **w** is the weight vector, one weight per feature. It is learned.
- **b** is a single number, the bias. It is learned too.
- **w · x** is the dot product: multiply matching entries and add.
- **z** is the pre-activation, a single real number.
- **φ** (phi) is the activation function. For the perceptron, φ(z) = 1 if z > 0 else 0.

The set of points where z = 0, that is w · x + b = 0, is the **decision boundary**. In two dimensions it is a straight line; in three, a plane; in n dimensions, a **hyperplane**. Everything on one side gets 1, everything on the other side gets 0. A classifier whose boundary is a hyperplane is called a **linear classifier**, and data that a hyperplane can split perfectly is **linearly separable**.

The geometry tells you what the parameters do:

- **w is perpendicular to the boundary** and points towards the side labelled 1. Changing the ratio w₁ : w₂ rotates the line.
- **The bias slides the line** without rotating it. The distance from the origin to the boundary is |b| / ‖w‖, where ‖w‖ is the length of w. For the AND neuron, ‖w‖ = √2 ≈ 1.414, so the line sits 1.5 / 1.414 ≈ 1.06 units from the origin. Without a bias, every boundary would be forced through the origin.
- **Scaling w and b together** by any positive number leaves the boundary where it is. The perceptron only cares about the sign of z, so (w, b) = (1, 1, −1.5) and (2, 2, −3) are the same classifier. This matters later: with smooth activations, the scale controls how confident the output is.

A common trick is to fold the bias into the weights by appending a constant 1 to every input: x̃ = (x₁, …, xₙ, 1) and w̃ = (w₁, …, wₙ, b). Then z = w̃ · x̃. You will see this in older textbooks; modern libraries keep b separate.`,
        check: { q: `You double both weights of a perceptron but leave the bias unchanged. What happens to the decision line?`, options: [`Nothing, it stays exactly where it is`, `It rotates by 90 degrees`, `It moves closer to the origin, keeping the same direction`, `It flips which side is labelled 1`], answer: 2, why: `The direction of w is unchanged, so the line keeps its orientation, but its distance from the origin |b|/‖w‖ halves because ‖w‖ doubled.` } },

      { h: `Learning: the perceptron rule`, md: `Frank Rosenblatt's perceptron (1958) came with a learning rule, and that rule is the reason it caused so much excitement. Go through the training examples one at a time. For each example (x, y), with y the true label in {0, 1}:

1. Predict ŷ = step(w · x + b).
2. Update w ← w + η (y − ŷ) x and b ← b + η (y − ŷ).

Here η (eta) is the **learning rate**, a positive step size. Read the update carefully, because it is cleverer than it looks:

- If the prediction is right, y − ŷ = 0 and nothing changes.
- If the true label is 1 but the neuron said 0, y − ŷ = +1, so w moves **towards** x. Next time, w · x will be larger by η‖x‖², pushing z up.
- If the true label is 0 but the neuron said 1, y − ŷ = −1, so w moves **away from** x and z goes down.

**Trace it by hand on OR**, with η = 1, starting from w = (0, 0), b = 0, and visiting the four points in the order (0,0), (0,1), (1,0), (1,1) with labels 0, 1, 1, 1:

- Epoch 1. (0,0): z = 0, predict 0, correct. (0,1): z = 0, predict 0, wrong, so w = (0, 1), b = 1. (1,0): z = 0 + 1 = 1, predict 1, correct. (1,1): z = 2, correct. One mistake.
- Epoch 2. (0,0): z = b = 1, predict 1, wrong, so b = 0 (w unchanged because x = 0). (0,1): z = 1, correct. (1,0): z = 0, predict 0, wrong, so w = (1, 1), b = 1. (1,1): z = 3, correct. Two mistakes.
- Epoch 3. (0,0): z = 1, wrong, so b = 0. The other three are correct. One mistake.
- Epoch 4. (0,0): z = 0, predict 0, correct, and the rest stay correct. Zero mistakes: training has converged with w = (1, 1), b = 0.

The **perceptron convergence theorem** (Novikoff, 1962) makes this reliable: if the data is linearly separable with some margin γ (the gap between the boundary and the closest point) and every input has length at most R, the rule makes at most (R / γ)² mistakes in total, whatever the order of the examples. Two consequences follow. Data with a wide margin is learned quickly. And if the data is **not** separable, there is no guarantee at all: the weights keep bouncing around forever.`,
        check: { q: `During training, an example with x = (2, 1) and true label 1 is predicted as 0. With η = 0.5, how does w change?`, options: [`w decreases by (1, 0.5)`, `w increases by (1, 0.5)`, `w increases by (2, 1)`, `w does not change because the bias absorbs the error`], answer: 1, why: `The update is η(y − ŷ)x = 0.5 · (1 − 0) · (2, 1) = (1, 0.5), added to w. The bias also increases by 0.5.` } },

      { h: `Where one neuron fails: XOR`, md: `XOR (exclusive or) outputs 1 when exactly one input is 1: (0,0) → 0, (0,1) → 1, (1,0) → 1, (1,1) → 0. Plot the four points and colour them by label. The two 1s sit on one diagonal of the square and the two 0s on the other. Try to draw a single straight line with both 1s on one side and both 0s on the other. You cannot.

Here is a short proof, so you do not have to take it on trust. Suppose some w₁, w₂, b worked. Then:

- (0,0) → 0 needs b ≤ 0.
- (0,1) → 1 needs w₂ + b > 0.
- (1,0) → 1 needs w₁ + b > 0.
- (1,1) → 0 needs w₁ + w₂ + b ≤ 0.

Add the two middle inequalities: w₁ + w₂ + 2b > 0, so w₁ + w₂ + b > −b ≥ 0. That contradicts the last line. No single perceptron can compute XOR, and the learning rule will cycle forever on it.

Minsky and Papert's book *Perceptrons* (1969) analysed limits of this kind rigorously. It is often blamed for a decline in neural network funding in the 1970s; the history is more tangled than that, but the mathematical point is sound and important.

**The fix is layers.** XOR equals "OR but not AND". Each of those is linearly separable, so give each one its own neuron, then combine them:

- Hidden unit h₁ = step(x₁ + x₂ − 0.5) computes OR.
- Hidden unit h₂ = step(x₁ + x₂ − 1.5) computes AND.
- Output ŷ = step(h₁ − h₂ − 0.5).

Check (1,1): h₁ = 1, h₂ = 1, z = 1 − 1 − 0.5 = −0.5, so ŷ = 0. Check (0,1): h₁ = 1, h₂ = 0, z = 0.5, so ŷ = 1. (0,0) gives h₁ = h₂ = 0, z = −0.5, ŷ = 0, and (1,0) mirrors (0,1). The hidden layer has **re-represented** the inputs: in the (h₁, h₂) space the four points collapse onto three, (0,0), (1,0), (1,1), and those are linearly separable. That idea, layers that transform the data until a simple boundary suffices, is the core of deep learning.`,
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
  <line x1="60" y1="250" x2="280" y2="250"/><line x1="60" y1="250" x2="60" y2="30"/>
  <text x="270" y="270" fill="currentColor" stroke="none">x₁</text><text x="40" y="40" fill="currentColor" stroke="none">x₂</text>
  <text x="80" y="268" fill="currentColor" stroke="none">0</text><text x="230" y="268" fill="currentColor" stroke="none">1</text>
  <text x="46" y="234" fill="currentColor" stroke="none">0</text><text x="46" y="84" fill="currentColor" stroke="none">1</text>
  <circle cx="85" cy="230" r="10" fill="var(--fig-soft)"/>
  <circle cx="235" cy="80" r="10" fill="var(--fig-soft)"/>
  <rect x="75" y="70" width="20" height="20" fill="var(--fig-accent)"/>
  <rect x="225" y="220" width="20" height="20" fill="var(--fig-accent)"/>
  <line x1="60" y1="140" x2="280" y2="190" stroke-dasharray="6 4"/>
  <text x="170" y="22" text-anchor="middle" fill="currentColor" stroke="none">XOR in input space: no line works</text>
  <line x1="380" y1="250" x2="600" y2="250"/><line x1="380" y1="250" x2="380" y2="30"/>
  <text x="590" y="270" fill="currentColor" stroke="none">h₁ (OR)</text><text x="330" y="40" fill="currentColor" stroke="none">h₂ (AND)</text>
  <text x="400" y="268" fill="currentColor" stroke="none">0</text><text x="550" y="268" fill="currentColor" stroke="none">1</text>
  <text x="366" y="234" fill="currentColor" stroke="none">0</text><text x="366" y="84" fill="currentColor" stroke="none">1</text>
  <circle cx="405" cy="230" r="10" fill="var(--fig-soft)"/>
  <circle cx="555" cy="80" r="10" fill="var(--fig-soft)"/>
  <rect x="545" y="220" width="20" height="20" fill="var(--fig-accent)"/>
  <line x1="440" y1="270" x2="600" y2="110" stroke="var(--fig-accent-2)" stroke-width="2.5"/>
  <text x="490" y="22" text-anchor="middle" fill="currentColor" stroke="none">after the hidden layer: one line works</text>
  <text x="320" y="292" text-anchor="middle" fill="currentColor" stroke="none">squares: label 1, circles: label 0</text>
</svg>`,
          caption: `Left: the four XOR points; any line (dashed example) misclassifies at least one. Right: the same points re-represented by the hidden units h₁ = OR and h₂ = AND. (0,1) and (1,0) both map to (1,0), and the line h₁ − h₂ = 0.5 separates the classes.` },
        check: { q: `In the two-layer XOR network, what does the input (1, 0) map to in the hidden space (h₁, h₂)?`, options: [`(0, 0)`, `(1, 0)`, `(0, 1)`, `(1, 1)`], answer: 1, why: `h₁ = step(1 + 0 − 0.5) = 1 and h₂ = step(1 + 0 − 1.5) = 0. Both (0,1) and (1,0) land on (1, 0), which the output neuron labels 1.` } },

      { h: `The perceptron in numpy`, md: `In practice you never loop over features in Python. Store the dataset as a matrix X of shape (n, d), one row per example, and compute all pre-activations at once with a matrix-vector product:

~~~python
import numpy as np

def predict(X, w, b):
    # X: (n, d), w: (d,), b: scalar -> (n,) array of 0/1
    return (X @ w + b > 0).astype(int)

def perceptron_train(X, y, lr=1.0, epochs=50):
    w = np.zeros(X.shape[1]); b = 0.0
    errors = []
    for _ in range(epochs):
        n_err = 0
        for xi, yi in zip(X, y):              # one example at a time
            y_hat = 1 if xi @ w + b > 0 else 0
            if y_hat != yi:
                w = w + lr * (yi - y_hat) * xi
                b = b + lr * (yi - y_hat)
                n_err += 1
        errors.append(n_err)
    return w, b, errors

rng = np.random.default_rng(0)
A = rng.normal([2, 2], 0.5, size=(50, 2))     # class 1
B = rng.normal([-2, -1], 0.5, size=(50, 2))   # class 0
X = np.vstack([A, B]); y = np.array([1] * 50 + [0] * 50)
w, b, errors = perceptron_train(X, y, epochs=10)
print(errors, (predict(X, w, b) == y).mean())
~~~

Two details deserve attention. First, **X @ w** is the vectorised dot product: numpy multiplies every row of X by w and sums, giving all n pre-activations in one call implemented in compiled code. This pattern, a matrix of examples times a matrix of weights, is what GPUs accelerate, and it is the same operation a fully connected layer in PyTorch performs. Second, the **error count per epoch** is your first training curve. On separable data it falls to zero and stays there; on non-separable data it never does. Printing this list is the perceptron equivalent of watching a loss curve, a habit you should carry into every model you train.

The update inside the loop is **online**: weights change after each example, so the order of examples matters for the path taken, though not for convergence on separable data. Shuffling the order every epoch is standard practice and usually speeds things up.`,
      },

      { h: `From perceptron to the modern neuron`, md: `The step function has a fatal flaw for modern training: its derivative is zero everywhere except at z = 0, where it does not exist. Gradient-based learning, which you will build in lesson 3, needs to know "if I nudge this weight a little, how much does the loss change". With a step, the answer is almost always "not at all", so there is no signal to follow. That is why the multi-layer XOR network above had to be wired by hand: there was no practical algorithm to train hidden step units, and it took until backpropagation was popularised in the 1980s (Rumelhart, Hinton and Williams, 1986) for multi-layer networks to become trainable.

Replace the step with the smooth **sigmoid** σ(z) = 1 / (1 + e⁻ᶻ) and train with cross-entropy loss, and a single neuron becomes exactly **logistic regression**. Its output is now a probability between 0 and 1 rather than a hard label, and its boundary at σ(z) = 0.5 is still the hyperplane w · x + b = 0. So everything you know about logistic regression from classical machine learning is, literally, the theory of one neuron.

Stack such neurons into layers and you have a **multi-layer perceptron (MLP)**: each layer computes h = φ(W x + b), where W is now a matrix with one row of weights per neuron in the layer. The **universal approximation theorem** (Cybenko 1989 for sigmoids; Hornik and colleagues around the same time) says that one hidden layer with enough units can approximate any continuous function on a bounded region as closely as you like. Treat that result with care: it guarantees that a good network **exists**, not that you can **find** it by training, nor that it needs a reasonable number of units. Depth, the activation choices of lesson 2 and the training methods of lesson 3 are what make finding it practical.

**Pitfalls worth remembering now:**

- **Unscaled features.** If one input is measured in thousands (income) and another in single digits (number of visits), the large one dominates every update. Standardise inputs to mean 0 and standard deviation 1 before training any neural model.
- **Forgetting the bias.** Without b the boundary must pass through the origin, which silently rules out most good solutions.
- **Expecting convergence on noisy data.** Real data with overlapping classes is rarely separable; the plain perceptron then oscillates. Use a smooth loss (logistic regression) or the averaged/pocket perceptron variants, which keep the best weights seen.

**Where you meet linear neurons in industry.** Linear scores are everywhere. Credit scorecards in banking are weighted sums of applicant features compared with a cut-off. Many clinical risk scores have the same shape: points for age, blood pressure and lab values, added and compared with a threshold. And inside every deep network, the final layer of a classifier is a set of linear neurons reading the features computed by the layers below. When people say the earlier layers "learn a representation", they mean a representation in which this last linear step works, just as the hidden layer did for XOR.`,
        check: { q: `Why could the original perceptron rule not train the hidden units of the XOR network?`, options: [`The hidden units had too many weights`, `The step activation has zero gradient almost everywhere, so there is no signal telling a hidden weight how to change`, `XOR has too few training examples`, `Perceptrons cannot have more than two inputs`], answer: 1, why: `The rule uses the output error directly, which only exists at the output. To credit hidden weights you need derivatives through the activation, and the step function's derivative is zero almost everywhere.` } },
    ],
    caseStudy: { title: `A linear early-warning score on a hospital ward`, domain: `medicine`, md: `Picture a data scientist joining a hospital analytics team that wants an early-warning flag for patient deterioration on a general ward. Nurses already record vital signs every four hours. The team's first model is deliberately a single neuron, because clinicians must be able to read it.

The features are standardised versions of respiratory rate, heart rate, systolic blood pressure, temperature and oxygen saturation, five inputs in total. Standardising matters: raw heart rate is around 80 while temperature varies by a degree or two, and without scaling the heart-rate weight would dominate every update.

The team first trains a plain perceptron on a historical extract of 12,000 observation sets, about 4% of which were followed by an unplanned transfer to intensive care within 24 hours. The training error count never reaches zero; it bounces between roughly 400 and 700 mistakes per epoch. That is the textbook behaviour on non-separable data: deteriorating and stable patients overlap, so no hyperplane splits them, and the rule keeps chasing the latest mistake.

Switching the activation to a sigmoid and training with cross-entropy (logistic regression, one neuron) fixes the instability. The learned weights are readable: respiratory rate gets the largest positive weight, low oxygen saturation the largest negative one, which matches clinical experience and builds trust with the ward staff. Because the output is now a probability, the team can choose the threshold deliberately. On a held-out month, a threshold that flags 10% of observation sets catches about 60% of later transfers; lowering the threshold to flag 20% catches more but would add alarms the nurses have said they cannot absorb.

The decision line has a direct meaning here. The bias sets how many patients are flagged; the weights set which combination of vital signs counts as alarming. Moving the threshold is moving the line parallel to itself, which is exactly the geometry from this lesson.

Later, the team tries a small MLP with one hidden layer of 16 units. It improves the detection rate at 10% alerts by a few points because it can represent interactions, such as fast breathing being more worrying when oxygen saturation is also falling. Whether those few points justify a less transparent model is a clinical governance decision, not a purely technical one, and it is the kind of trade-off you will meet repeatedly in applied work.` },
    mistakes: [
      `Feeding raw, unscaled features into a neuron. Large-valued features dominate the dot product and the updates. Standardise to mean 0 and unit variance first, using statistics from the training set only.`,
      `Leaving out the bias term. The boundary is then forced through the origin. Always include b, or append a constant-1 feature if your implementation folds it into w.`,
      `Assuming the perceptron rule will converge on any dataset. It only converges on linearly separable data; on overlapping classes it oscillates forever. Monitor the error count per epoch and switch to a smooth loss when the classes overlap.`,
      `Reading the size of a raw weight as feature importance when features have different scales. A weight is only comparable with another after the inputs are standardised.`,
      `Confusing the universal approximation theorem with a promise that training will work. It is an existence result; it says nothing about how many units you need or whether gradient descent finds the solution.`,
    ],
    interview: [
      { q: `What is the decision boundary of a perceptron, and what do the weights and bias control?`, a: `The boundary is the hyperplane w · x + b = 0. The weight vector w is perpendicular to it and points towards the positive class, so it sets the orientation. The bias shifts the hyperplane: its distance from the origin is |b| / ‖w‖. Scaling w and b together by a positive constant leaves the boundary unchanged.` },
      { q: `State the perceptron learning rule and explain why it moves the boundary in the right direction.`, a: `For each example, w ← w + η(y − ŷ)x and b ← b + η(y − ŷ). If a positive example is misclassified, w moves towards x, which raises w · x by η‖x‖², so z increases for that example. For a misclassified negative example the opposite happens. Correct predictions cause no update.` },
      { q: `Why can a single perceptron not represent XOR, and how does a hidden layer fix it?`, a: `XOR is not linearly separable: the inequalities required for the four points contradict each other. A hidden layer can compute OR and AND as two separate linear units; in the (OR, AND) space the points become linearly separable and an output unit computing OR AND NOT AND solves the problem. In general, hidden layers transform inputs into representations where a linear boundary suffices.` },
      { q: `How does a single sigmoid neuron relate to logistic regression?`, a: `They are the same model. A neuron with sigmoid activation computes σ(w · x + b), and trained with binary cross-entropy (negative log-likelihood of a Bernoulli label) it is exactly logistic regression. Its decision boundary at probability 0.5 is the same hyperplane as the perceptron's.` },
      { q: `What does the perceptron convergence theorem guarantee, and what does it not?`, a: `If the data is linearly separable with margin γ and all inputs have norm at most R, the rule makes at most (R/γ)² mistakes, regardless of example order. It guarantees nothing for non-separable data, where the weights never settle, and it does not find the maximum-margin boundary; any separating line ends training.` },
    ],
    keyPoints: [
      `A neuron computes z = w · x + b and outputs φ(z); weights set direction and importance, the bias sets the threshold.`,
      `The perceptron's decision boundary is the hyperplane w · x + b = 0: w is perpendicular to it and the bias shifts it by |b| / ‖w‖.`,
      `The perceptron rule w ← w + η(y − ŷ)x converges on linearly separable data, within (R/γ)² mistakes, and oscillates otherwise.`,
      `XOR is not linearly separable; a hidden layer that re-represents the inputs (OR, AND) makes it solvable.`,
      `The step function has no useful gradient; replacing it with a sigmoid gives logistic regression and makes gradient-based training possible.`,
      `Standardise inputs and always include a bias before training any neuron.`,
    ],
    quiz: [
      { q: `A perceptron has w = (3, −2) and b = 1. Which input is classified as 1?`, options: [`(0, 1)`, `(−1, 0)`, `(1, 2)`, `(1, 1)`], answer: 3, why: `z = 3·1 − 2·1 + 1 = 2 > 0. The others give z = −1, −2 and 0; z = 0 is not greater than 0, so (1, 2) sits exactly on the boundary and is labelled 0.` },
      { q: `You train a perceptron and the number of mistakes per epoch is 14, 9, 11, 8, 12, 10, 9, … and never reaches zero after 500 epochs. The most likely explanation is:`, options: [`The learning rate is too small`, `The data is not linearly separable`, `The bias was initialised to zero`, `The perceptron needs more epochs; it always converges eventually`], answer: 1, why: `On separable data the rule is guaranteed to reach zero mistakes in finitely many steps. Persistent oscillation is the signature of overlapping classes.` },
      { q: `What is the distance from the origin to the boundary of a perceptron with w = (3, 4) and b = −10?`, options: [`10`, `2`, `0.5`, `2.5`], answer: 1, why: `‖w‖ = √(9 + 16) = 5, and the distance is |b| / ‖w‖ = 10 / 5 = 2.` },
      { q: `Which change to a trained perceptron leaves its predictions identical on every input?`, options: [`Adding 1 to the bias`, `Multiplying w and b by 10`, `Multiplying w by 10 only`, `Negating w and b`], answer: 1, why: `Multiplying both by a positive constant scales z without changing its sign. Negating both flips every prediction; changing only one of them moves the boundary.` },
      { q: `Why does a deep network need hidden layers to solve XOR-like problems?`, options: [`Hidden layers add more training data`, `Hidden layers transform the inputs into a representation where the classes become linearly separable`, `Hidden layers remove the bias`, `Hidden layers make the step function differentiable`], answer: 1, why: `A single linear boundary cannot separate XOR. The hidden layer maps the four points to a new space where one line suffices.` },
      { q: `A single neuron with a sigmoid activation trained with binary cross-entropy is equivalent to:`, options: [`A decision tree of depth 1`, `Linear regression`, `Logistic regression`, `k-nearest neighbours`], answer: 2, why: `σ(w · x + b) with the Bernoulli negative log-likelihood is precisely the logistic regression model.` },
      { q: `What does the universal approximation theorem tell you?`, options: [`Gradient descent always finds the global minimum`, `A network with one wide enough hidden layer can approximate any continuous function on a bounded region`, `Deeper networks always generalise better`, `Any dataset is linearly separable in high dimensions`], answer: 1, why: `It is an existence statement about representational power, not about training or generalisation.` },
    ],
    practice: { type: 'code',
      prompt: `Implement the perceptron in numpy.

1. **predict(X, w, b)**: X has shape (n, d). Return an integer array of shape (n,) with 1 where X @ w + b > 0 and 0 otherwise.
2. **perceptron_train(X, y, lr=1.0, epochs=50)**: start from w = zeros(d) and b = 0. In each epoch visit the examples **in order**, one at a time. Predict with the step rule (z > 0 gives 1); if the prediction is wrong, update w ← w + lr·(y − ŷ)·x and b ← b + lr·(y − ŷ). Return (w, b, errors), where errors is a list with the number of mistakes made in each epoch (length = epochs).

The tests check a single update by hand, OR and AND, a randomly generated separable dataset, and that on XOR every epoch still contains mistakes.`,
      starter: `import numpy as np

def predict(X, w, b):
    # TODO: vectorised step prediction, returns an int array of 0/1
    pass

def perceptron_train(X, y, lr=1.0, epochs=50):
    X = np.asarray(X, dtype=float)
    w = np.zeros(X.shape[1])
    b = 0.0
    errors = []
    # TODO: for each epoch, loop over (xi, yi), update on mistakes, record the mistake count
    return w, b, errors
`,
      tests: `import numpy as np
w, b, errs = perceptron_train(np.array([[1.0, 2.0]]), np.array([1]), lr=1.0, epochs=1)
assert np.allclose(w, [1.0, 2.0]) and abs(b - 1.0) < 1e-12 and list(errs) == [1], 'first update: w += lr*(y - y_hat)*x, b += lr*(y - y_hat)'
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
for target in ([0, 1, 1, 1], [0, 0, 0, 1]):
    w, b, errs = perceptron_train(X, np.array(target))
    assert list(predict(X, w, b)) == target, (target, w, b)
    assert len(errs) == 50 and errs[-1] == 0
assert predict(X, np.array([1.0, 1.0]), -1.5).dtype.kind == 'i'
rng = np.random.default_rng(7)
A = rng.normal([2, 2], 0.5, size=(50, 2)); B = rng.normal([-2, -1], 0.5, size=(50, 2))
Xs = np.vstack([A, B]); ys = np.array([1] * 50 + [0] * 50)
w, b, errs = perceptron_train(Xs, ys, epochs=20)
assert (predict(Xs, w, b) == ys).all() and errs[-1] == 0, 'separable data must be learned perfectly'
w, b, errs = perceptron_train(X, np.array([0, 1, 1, 0]), epochs=100)
assert min(errs) > 0, 'XOR is not linearly separable: every epoch should contain mistakes'
print('All tests passed!')
` },
    reading: [
      { title: `The perceptron: a probabilistic model for information storage and organization in the brain`, by: `Frank Rosenblatt (Psychological Review, 1958)`, note: `The original perceptron paper; read the first sections for the motivation and the learning procedure.` },
      { title: `Perceptrons: An Introduction to Computational Geometry`, by: `Marvin Minsky and Seymour Papert (MIT Press, 1969)`, note: `The rigorous analysis of what single-layer perceptrons can and cannot compute, including the XOR-style limits.` },
      { title: `Deep Learning, chapter 6 (Deep Feedforward Networks)`, by: `Ian Goodfellow, Yoshua Bengio and Aaron Courville (MIT Press, 2016)`, note: `Works through learning XOR with a hidden layer and introduces the MLP in modern notation.` },
      { title: `Neural Networks and Deep Learning, chapter 1`, by: `Michael Nielsen (online book, 2015)`, note: `A gentle, visual introduction to perceptrons, sigmoid neurons and why smooth activations matter for learning.` },
    ],
  },

  'dl-1-2': {
    minutes: 40,
    objectives: [
      `Show algebraically why a stack of linear layers without activations collapses to a single linear layer`,
      `Compute sigmoid, tanh and ReLU and their derivatives by hand, and explain saturation`,
      `Explain the vanishing gradient problem as a product of per-layer factors, and measure it in numpy`,
      `Choose an initialisation (Xavier/Glorot or He/Kaiming) that matches the activation function`,
      `Pick the right hidden and output activations (ReLU, GELU, sigmoid, softmax) and implement them stably`,
    ],
    prerequisites: ['dl-1-1'],
    visual: 'activations', visualAt: 1,
    sections: [
      { h: `Why networks need non-linearity`, md: `In lesson 1 you saw that a hidden layer can re-represent the inputs so that a hard problem like XOR becomes easy. That only works if each layer does something a straight line cannot. Remove the activation functions and the whole network quietly turns back into a single linear model, however many layers you stack.

Here is the one-line proof. Two layers without activations compute

h = W₁x + b₁,   y = W₂h + b₂ = W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)

The product W₂W₁ is just another matrix and W₂b₁ + b₂ is just another vector, so the two layers equal one layer with weights W = W₂W₁ and bias b = W₂b₁ + b₂. By induction, a hundred linear layers are still one linear layer.

A concrete scalar example makes it tangible. Let layer 1 compute h = 2x + 1 and layer 2 compute y = 3h − 4. Then y = 3(2x + 1) − 4 = 6x − 1. Feed in x = 2: layer by layer you get h = 5 and y = 11, and the collapsed form gives 6·2 − 1 = 11. Two layers, zero extra expressive power.

An **activation function** φ applied element-wise between layers, h = φ(W₁x + b₁), breaks this collapse. Now the composition can bend, fold and gate the input space. Which φ you pick turns out to matter enormously, not for what the network can represent in principle (most non-linear choices give universal approximation), but for whether gradient descent can actually train it. That is the theme of this lesson.`,
        check: { q: `A network has three layers with no activations: y = W₃(W₂(W₁x)). What can it represent?`, options: [`Any continuous function, given enough units`, `Only functions that are linear in x`, `Quadratic functions, because there are products of weights`, `Only XOR-like functions`], answer: 1, why: `W₃W₂W₁ is a single matrix, so the network is a linear map of x however wide or deep it is. Products of weights do not create products of inputs.` } },

      { h: `Sigmoid and tanh, and what saturation means`, md: `The first smooth activations were squashing functions.

**Sigmoid**: σ(z) = 1 / (1 + e⁻ᶻ). It maps any real number into (0, 1): very negative z gives values near 0, very positive z gives values near 1, and σ(0) = 0.5. Its derivative has a neat form, σ′(z) = σ(z)(1 − σ(z)).

**Hyperbolic tangent**: tanh(z) = (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ). It maps into (−1, 1), passes through 0 at z = 0, and is a rescaled sigmoid: tanh(z) = 2σ(2z) − 1. Its derivative is tanh′(z) = 1 − tanh²(z).

Work out the values at a few points (rounded to three decimals):

| z | σ(z) | σ′(z) | tanh(z) | tanh′(z) |
|---|---|---|---|---|
| −4 | 0.018 | 0.018 | −0.999 | 0.001 |
| −2 | 0.119 | 0.105 | −0.964 | 0.071 |
| 0 | 0.500 | 0.250 | 0.000 | 1.000 |
| 2 | 0.881 | 0.105 | 0.964 | 0.071 |
| 4 | 0.982 | 0.018 | 0.999 | 0.001 |

Two facts jump out. The sigmoid's derivative is **at most 0.25**, reached at z = 0. And both functions **saturate**: once |z| is beyond about 3, the curve is almost flat and the derivative is close to zero. A saturated unit barely responds to changes in its input, so its weights barely receive any learning signal.

Tanh has one advantage over sigmoid for hidden layers: it is **zero-centred**. Sigmoid outputs are always positive, so every weight feeding the next layer gets a gradient of the same sign within one example, which makes optimisation zig-zag. Tanh outputs are positive and negative, which behaves better. That is why, before ReLU, tanh was the usual recommendation for hidden layers and sigmoid was kept for outputs that must be probabilities.`,
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
  <line x1="70" y1="194" x2="580" y2="194"/>
  <line x1="320" y1="270" x2="320" y2="20"/>
  <text x="585" y="198" fill="currentColor" stroke="none">z</text>
  <text x="80" y="212" fill="currentColor" stroke="none">−3</text><text x="550" y="212" fill="currentColor" stroke="none">3</text>
  <line x1="315" y1="139" x2="325" y2="139"/><text x="300" y="143" text-anchor="end" fill="currentColor" stroke="none">1</text>
  <line x1="315" y1="249" x2="325" y2="249"/><text x="300" y="253" text-anchor="end" fill="currentColor" stroke="none">−1</text>
  <line x1="315" y1="84" x2="325" y2="84"/><text x="300" y="88" text-anchor="end" fill="currentColor" stroke="none">2</text>
  <line x1="315" y1="29" x2="325" y2="29"/><text x="300" y="33" text-anchor="end" fill="currentColor" stroke="none">3</text>
  <polyline stroke="var(--fig-accent)" stroke-width="2.5" points="80,191.4 100,190.7 120,189.8 140,188.8 160,187.4 180,185.9 200,184.0 220,181.8 240,179.2 260,176.4 280,173.2 300,169.9 320,166.5 340,163.1 360,159.8 380,156.6 400,153.8 420,151.2 440,149.0 460,147.1 480,145.6 500,144.2 520,143.2 540,142.3 560,141.6"/>
  <polyline stroke="var(--fig-accent-2)" stroke-width="2.5" stroke-dasharray="7 4" points="80,248.7 100,248.6 120,248.3 140,247.8 160,247.0 180,245.8 200,243.8 220,240.7 240,235.9 260,228.9 280,219.4 300,207.5 320,194.0 340,180.5 360,168.6 380,159.1 400,152.1 420,147.3 440,144.2 460,142.2 480,141.0 500,140.2 520,139.7 540,139.4 560,139.3"/>
  <polyline stroke="currentColor" stroke-width="2.5" points="80,194 320,194 340,180.2 360,166.5 380,152.8 400,139.0 420,125.2 440,111.5 460,97.8 480,84.0 500,70.2 520,56.5 540,42.8 560,29.0"/>
  <line x1="420" y1="250" x2="450" y2="250" stroke="var(--fig-accent)" stroke-width="2.5"/><text x="458" y="254" fill="currentColor" stroke="none">sigmoid, range (0, 1)</text>
  <line x1="420" y1="270" x2="450" y2="270" stroke="var(--fig-accent-2)" stroke-width="2.5" stroke-dasharray="7 4"/><text x="458" y="274" fill="currentColor" stroke="none">tanh, range (−1, 1)</text>
  <line x1="420" y1="290" x2="450" y2="290" stroke-width="2.5"/><text x="458" y="294" fill="currentColor" stroke="none">ReLU = max(0, z)</text>
  <text x="90" y="40" fill="currentColor" stroke="none">flat regions = saturation:</text>
  <text x="90" y="58" fill="currentColor" stroke="none">derivative near 0</text>
</svg>`,
          caption: `Sigmoid, tanh and ReLU on z from −3 to 3. Sigmoid and tanh flatten out at both ends (saturation); ReLU is flat only for negative z and has slope exactly 1 for positive z.` },
        check: { q: `A sigmoid unit receives z = 4. Roughly how large is its local derivative σ′(z)?`, options: [`0.980`, `0.250`, `0.018`, `0.500`], answer: 2, why: `σ(4) ≈ 0.982, so σ′(4) = 0.982 · 0.018 ≈ 0.018. The unit is saturated and passes back less than 2% of the incoming gradient.` } },

      { h: `The vanishing gradient problem`, md: `Lesson 3 derives backpropagation in full; for now you need only one consequence of the chain rule. The gradient that reaches layer 1 of a deep network is a **product** of factors, one per layer above it. Each factor contains the activation's derivative at that layer, φ′(z), times the layer's weights.

Consider a chain of L sigmoid units with weights of 1, all sitting at z = 0 where the derivative is largest. The gradient at the bottom is the gradient at the top multiplied by 0.25 once per layer. After 10 layers that is 0.25¹⁰ ≈ 9.5 × 10⁻⁷: the first layer gets about one millionth of the signal of the last. In reality units are not all at z = 0, so it is usually worse.

This is the **vanishing gradient problem**. Early layers, the ones that should learn general low-level features, barely move. Training looks stuck: the loss falls a little as the top layers adapt, then stalls. The mirror image, the **exploding gradient**, happens when the per-layer factors exceed 1: gradients grow geometrically, updates overshoot and the loss becomes NaN.

You can measure it directly. The code below builds a 20-layer network of width 256, runs a forward pass on a random batch, pushes a random gradient back down and compares the size of the weight gradient at the first layer with the last:

~~~python
import numpy as np

def grad_ratio(act, dact, w_std, depth=20, width=256, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(512, width))                # a batch of inputs
    Ws, zs, hs = [], [], [h]
    for _ in range(depth):                           # forward pass
        W = rng.normal(0, w_std, size=(width, width))
        z = hs[-1] @ W
        Ws.append(W); zs.append(z); hs.append(act(z))
    g = rng.normal(size=hs[-1].shape)                # pretend dL/dh at the top
    norms = []
    for W, z, h_in in zip(reversed(Ws), reversed(zs), reversed(hs[:-1])):
        g = g * dact(z)                              # through the activation
        norms.append(np.linalg.norm(h_in.T @ g))     # size of dL/dW for this layer
        g = g @ W.T                                  # through the weights
    return norms[-1] / norms[0]                      # first layer / last layer

sig = lambda z: 1 / (1 + np.exp(-z))
print(grad_ratio(sig, lambda z: sig(z) * (1 - sig(z)), np.sqrt(1 / 256)))
print(grad_ratio(lambda z: np.maximum(0, z), lambda z: (z > 0) * 1.0, np.sqrt(2 / 256)))
~~~

With this seed the sigmoid network's first-layer gradient comes out about 2 × 10⁻¹² times the size of its last-layer gradient: twelve orders of magnitude, effectively zero. The ReLU network with the initialisation explained below gives a ratio of about 0.8, the same order of magnitude at both ends. That single comparison is most of the reason modern networks use ReLU-family activations.`,
        check: { q: `In a deep sigmoid network, which layers suffer most from vanishing gradients?`, options: [`The output layer`, `The layers closest to the input`, `All layers equally`, `Only layers with negative weights`], answer: 1, why: `The gradient reaching a layer is multiplied by one small factor for every layer above it, so the layers nearest the input receive the most-shrunk signal.` } },

      { h: `ReLU: the simple fix that won`, md: `The **rectified linear unit** is almost embarrassingly simple:

ReLU(z) = max(0, z),   ReLU′(z) = 1 if z > 0, and 0 if z < 0

At exactly z = 0 the derivative is undefined; libraries use 0 there by convention, and in practice z is almost never exactly 0. Worked values: ReLU(−3) = 0, ReLU(0.5) = 0.5, ReLU(7) = 7, with derivatives 0, 1 and 1.

Why it works so well:

- **No shrinking for active units.** When z > 0 the local derivative is exactly 1, so the gradient passes through unchanged. A path of active units through 20 layers multiplies the gradient by 1 twenty times, not by 0.25.
- **Cheap.** It is a comparison, with no exponentials, which matters when you evaluate it billions of times.
- **Sparse activations.** For a typical layer, roughly half the units output exactly zero on a given input. Each example activates a different subset, which acts like a large family of linear models sharing weights. The network is piecewise linear: inside any region where the set of active units is fixed, it is a linear function, and the number of such regions grows rapidly with depth.

ReLU entered mainstream deep learning through Nair and Hinton (2010), who used it in restricted Boltzmann machines, and Glorot, Bordes and Bengio (2011), who showed deep rectifier networks training well without unsupervised pre-training. Krizhevsky, Sutskever and Hinton's AlexNet (2012) reported that a convolutional network with ReLUs reached a given training error several times faster than the same network with tanh, and AlexNet's ImageNet result made ReLU the default almost overnight.

ReLU does **not** fix everything. Its output is not zero-centred and it is unbounded above, so a bad initialisation or a too-high learning rate can still make activations and gradients explode. It also introduces its own failure mode, covered next.`,
      },

      { h: `Dying ReLUs and the modern variants`, md: `If a ReLU unit's pre-activation is negative for **every** input in the training set, its output is always 0 and so is its gradient. No gradient means no update, so it stays negative forever. The unit is **dead**. A common cause is one large update, from a learning rate that is too high, that pushes the unit's bias strongly negative. In a badly tuned network you can find a large fraction of units dead; a quick diagnostic is to count, over a batch, the units whose output is zero for every example.

Several variants keep the benefits while avoiding dead units:

- **Leaky ReLU**: f(z) = z if z > 0, else αz, with a small slope α such as 0.01. Negative inputs still get a gradient of α. Example: leaky ReLU(−10) = −0.1. **PReLU** learns α per channel.
- **ELU**: f(z) = z for z > 0, α(eᶻ − 1) otherwise. Smooth, with negative outputs that saturate at −α, which pulls mean activations towards zero.
- **GELU** (Hendrycks and Gimpel, 2016): f(z) = z · Φ(z), where Φ is the standard normal cumulative distribution function. It is smooth, slightly negative for small negative z and close to ReLU elsewhere. BERT and the GPT models use it in their feed-forward layers.
- **SiLU / Swish**: f(z) = z · σ(z). Very similar shape to GELU. It is the gate inside the SwiGLU feed-forward blocks used in several recent large language models.

Practical defaults that will serve you well: **ReLU** for MLPs and convolutional networks unless you have a reason; **GELU or SiLU** inside Transformers, following the architecture you are reproducing; **leaky ReLU** if you see many dead units and lowering the learning rate does not help. The differences between ReLU-family variants are usually small compared with the effect of learning rate, initialisation and normalisation, so do not spend your first experiments tuning activation functions.`,
        check: { q: `After training, 40% of the ReLU units in a hidden layer output exactly 0 for every training example. What is the most sensible first response?`, options: [`Switch the output layer to ReLU so it can pass more signal`, `Lower the learning rate, check init, consider leaky ReLU`, `Remove the bias terms, which push the units below zero`, `Add more ReLU layers so that other units can take over`], answer: 1, why: `Units that are zero on every example are dead and receive no gradient. Large updates from a high learning rate and poor initialisation are the usual causes; leaky ReLU keeps a small gradient for negative inputs.` } },

      { h: `Initialisation must match the activation`, md: `Activations and initial weights work as a pair. The goal of a good initialisation is that the **variance of the signal stays roughly constant** from layer to layer, both forwards (activations) and backwards (gradients). Then no layer starts saturated and no gradient starts vanishing or exploding.

Take one unit with n_in inputs: z = Σᵢ wᵢhᵢ. Assume the weights are independent with mean 0 and variance Var(w), independent of the inputs. Then

Var(z) = n_in · Var(w) · E[h²]

Symbol by symbol: n_in is the fan-in (the number of inputs to the unit), Var(w) the variance you choose for the weights, and E[h²] the mean square of the incoming activations.

- **Xavier / Glorot initialisation** (Glorot and Bengio, 2010) targets tanh and sigmoid-like units, which behave roughly linearly near 0, so E[h²] ≈ Var(z) of the previous layer. Keeping Var(z) constant needs n_in · Var(w) = 1. Balancing the forward and backward passes gives the compromise Var(w) = 2 / (n_in + n_out). The uniform version samples from U(−a, a) with a = √(6 / (n_in + n_out)).
- **He / Kaiming initialisation** (He and colleagues, 2015) targets ReLU. A ReLU zeroes the negative half of a symmetric z, so E[h²] = ½ Var(z). To compensate, double the variance: Var(w) = 2 / n_in, that is std = √(2 / n_in).

Numbers for a layer with 256 inputs and 128 outputs: He gives std = √(2/256) ≈ 0.088; Xavier normal gives std = √(2/384) ≈ 0.072, and Xavier uniform gives the range ±√(6/384) = ±0.125.

What goes wrong otherwise? If you initialise a 20-layer ReLU network with a fixed std of 0.01, each layer multiplies the signal's variance by 256 · 0.0001 · 0.5 ≈ 0.013, so activations shrink by roughly a factor of 9 per layer in standard deviation and are numerically negligible by the top: the network starts dead. Too large a std and they grow by the same kind of factor and overflow. Biases are usually initialised to zero.

The code in the previous section used exactly these rules: std 1/√n for the sigmoid network and √(2/n) for the ReLU network. With Xavier's 1/√n the sigmoid network's gradients still vanished, but the starting scale matters a great deal: in the same code, std 0.25 gives a ratio of about 2 × 10⁻⁴ and std 0.5 about 0.1. Larger weights multiply the gradient back up at every layer, offsetting the sigmoid's small derivative, but they also push units towards saturation, and the scale that works depends on the depth and width, so it is fragile. ReLU with He initialisation keeps the ratio near 1 without that tuning.`,
        check: { q: `You build a ReLU layer with 512 inputs. What standard deviation does He initialisation prescribe for its weights?`, options: [`√(2/512) ≈ 0.0625`, `1/512 ≈ 0.002`, `√(1/512) ≈ 0.044`, `0.01, regardless of size`], answer: 0, why: `He initialisation uses Var(w) = 2 / n_in to compensate for ReLU zeroing half the signal, so std = √(2/512) = 0.0625.` } },

      { h: `Output activations and a stable implementation`, md: `Hidden layers need non-linearity for representation; the **output** activation is chosen to match what you predict and the loss you will use.

- **Regression** (a price, a length of stay): no activation, the identity. Train with mean squared error.
- **Binary classification** (disease or not, churn or not): one output unit with **sigmoid**, read as P(y = 1). Train with binary cross-entropy.
- **Multi-class, one label per example** (which of 10 digits, which of 5 diagnoses): K output units with **softmax**:

softmax(z)ₖ = e^(zₖ) / Σⱼ e^(zⱼ)

Each zₖ is the **logit** for class k; the exponentials make every term positive and the division makes them sum to 1. Worked example with logits z = (2, 1, 0): the exponentials are 7.389, 2.718 and 1.000, which sum to 11.107, so the probabilities are 0.665, 0.245 and 0.090. Softmax preserves the order of the logits and exaggerates their differences.

- **Multi-label** (an X-ray can show several findings at once): one sigmoid per label, not a softmax, because the labels do not compete.

**Numerical stability.** Computing e^(1000) overflows to infinity in float64, so a naive softmax on large logits returns NaN. The fix uses the fact that softmax is unchanged if you subtract the same constant from every logit: subtract the row maximum first. Then the largest exponent is e⁰ = 1 and nothing overflows. Sigmoid has the same issue for large negative z, where e⁻ᶻ overflows; the stable form computes e^(−|z|) and picks the right algebraic expression for each sign.

~~~python
import numpy as np

def softmax(Z):
    Z = Z - Z.max(axis=-1, keepdims=True)    # shift: same result, no overflow
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)

def sigmoid(z):
    e = np.exp(-np.abs(z))                   # always in (0, 1]
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))

print(softmax(np.array([[2.0, 1.0, 0.0], [1000.0, 1001.0, 1002.0]])))
print(sigmoid(np.array([-1000.0, 0.0, 1000.0])))
~~~

In PyTorch you rarely call softmax yourself during training: the loss functions take raw logits and fuse the softmax with the log for stability, as you will see in lesson 4.

**Where this shows up in industry.** In clinical prediction, the choice between softmax and independent sigmoids is a modelling decision with consequences: a triage model choosing one of five acuity levels needs softmax; a chest X-ray model flagging several findings at once needs sigmoids. In business, a recommendation model scoring which of thousands of products a user clicks next uses a softmax over items, while a fraud model uses one sigmoid. The hidden layers of all of them are, almost always, ReLU or GELU.`,
      },
    ],
    caseStudy: { title: `A churn model that would not train`, domain: `business`, md: `Imagine a subscription business that wants to predict which customers will cancel in the next 30 days. A data scientist builds an MLP on 40 standardised features (usage frequency, support tickets, payment failures, tenure, plan type) for 200,000 customers, of whom about 6% churn. To give the model plenty of capacity they use 8 hidden layers of 128 units each with sigmoid activations, weights drawn from a normal distribution with std 0.01, and a sigmoid output.

After 20 epochs the validation AUC is 0.61, far worse than a logistic regression on the same features, which scores 0.78. The training loss dropped in the first epoch and then flattened. Overfitting is ruled out immediately: training and validation losses are almost identical, so the model is underfitting.

The diagnostic that settles it is to log the norm of the weight gradient per layer. The output layer's gradient norm is around 10⁻², while the first hidden layer's is below 10⁻⁹. The bottom layers are effectively frozen at their random initial values, so the top layer is doing logistic regression on random features. Two compounding causes are visible: sigmoid derivatives of at most 0.25 per layer, and an initialisation std of 0.01 that is far smaller than Xavier's √(2/256) ≈ 0.088, so every layer also shrinks the signal.

The fix takes ten minutes. Hidden activations become ReLU, weights use He initialisation (std √(2/128) ≈ 0.125 for the layers with 128 inputs, √(2/40) ≈ 0.224 for the first), and the output keeps its sigmoid because it is a probability. Gradient norms are now within one order of magnitude across all layers, and validation AUC reaches 0.80 after a few epochs.

One more problem appears when the team raises the learning rate to train faster: a check over a batch of 4,096 customers shows that about a third of the units in the second hidden layer output zero for every customer. Those are dead ReLUs. Returning to the lower learning rate and adding a short learning-rate warm-up brings the dead fraction down to a few percent.

The final lesson the team writes up is about depth: a 2-hidden-layer ReLU network matches the 8-layer one on this tabular problem. Depth was never the bottleneck; trainability was.` },
    mistakes: [
      `Stacking linear layers without activations and expecting more capacity. The stack collapses to one linear map. Put a non-linearity between every pair of linear layers.`,
      `Using sigmoid or tanh in the hidden layers of a deep network by default. They saturate and their derivatives shrink gradients at every layer. Use ReLU or GELU for hidden layers and keep sigmoid for probability outputs.`,
      `Initialising weights with a fixed small std such as 0.01 regardless of layer size. Use He initialisation for ReLU-family layers and Xavier for tanh or sigmoid, which scale with the fan-in.`,
      `Putting a softmax on a multi-label problem. Softmax forces the classes to compete and sum to 1; use one sigmoid per label when several labels can be true at once.`,
      `Implementing softmax or sigmoid naively with np.exp on raw values. Large logits overflow and produce NaN. Subtract the row maximum for softmax and use the sign-split form for sigmoid.`,
      `Ignoring dead ReLUs. Log the fraction of units that are zero on every example in a batch; a large fraction points to a learning rate that is too high or a bad initialisation.`,
    ],
    interview: [
      { q: `Why do neural networks need non-linear activation functions?`, a: `Without them every layer is an affine map, and a composition of affine maps is affine: W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂). The network would be no more expressive than linear regression. Non-linearities between layers let the network represent curved boundaries and interactions between features.` },
      { q: `Explain the vanishing gradient problem and why ReLU helps.`, a: `Backpropagation multiplies the gradient by each layer's local derivative and weights. With sigmoid the local derivative is at most 0.25 and near zero when saturated, so after many layers the gradient reaching early layers is tiny and they stop learning. ReLU has derivative exactly 1 for positive inputs, so active paths pass gradients through without shrinking. Proper initialisation and, later, normalisation and residual connections complete the fix.` },
      { q: `What is the difference between Xavier and He initialisation, and when do you use each?`, a: `Both scale the weight variance with the fan-in so the signal variance stays constant across layers. Xavier uses Var(w) = 2/(n_in + n_out), derived for activations that are roughly linear around zero such as tanh. He uses Var(w) = 2/n_in, doubling the variance because ReLU zeroes half of its input distribution. Use He for ReLU-family networks and Xavier for tanh or sigmoid.` },
      { q: `What is a dying ReLU and how do you prevent it?`, a: `A ReLU unit whose pre-activation is negative for every input outputs zero and gets zero gradient, so it never recovers. It is usually caused by a large update from a high learning rate or poor initialisation. Prevention: a sensible learning rate (with warm-up), He initialisation, and if needed leaky ReLU, ELU or GELU, which have non-zero gradients for negative inputs.` },
      { q: `Why do you subtract the maximum logit before computing softmax?`, a: `Softmax is invariant to adding a constant to all logits, because the constant's exponential cancels between numerator and denominator. Subtracting the maximum makes the largest exponent e⁰ = 1, so nothing overflows, while the result is mathematically identical. Without it, logits around 1000 produce infinity divided by infinity, which is NaN.` },
    ],
    keyPoints: [
      `Without activations, any stack of linear layers collapses to a single linear layer.`,
      `Sigmoid and tanh saturate; the sigmoid derivative is at most 0.25, so gradients shrink geometrically with depth.`,
      `ReLU = max(0, z) has gradient 1 for active units, is cheap and sparse, and is the default for MLPs and CNNs.`,
      `Dead ReLUs receive no gradient; leaky ReLU, ELU, GELU and SiLU keep a signal for negative inputs. GELU and SiLU dominate in Transformers.`,
      `Match initialisation to activation: He (Var = 2/n_in) for ReLU, Xavier (Var = 2/(n_in + n_out)) for tanh and sigmoid.`,
      `Output activation follows the task: identity for regression, sigmoid for binary or multi-label, softmax for one-of-K classification.`,
      `Implement softmax by subtracting the row maximum, and sigmoid with the sign-split form, to avoid overflow.`,
    ],
    quiz: [
      { q: `Layer 1 computes h = 3x − 2 and layer 2 computes y = −2h + 5, with no activation. Which single layer is equivalent?`, options: [`y = −6x + 9`, `y = −6x + 1`, `y = 6x − 9`, `y = x + 3`], answer: 0, why: `y = −2(3x − 2) + 5 = −6x + 4 + 5 = −6x + 9.` },
      { q: `Which statement about tanh compared with sigmoid is correct?`, options: [`Tanh never saturates, even for very large inputs`, `Tanh is zero-centred; its largest derivative is 1`, `Tanh outputs are always positive, like a sigmoid`, `Tanh is not differentiable at 0, unlike a sigmoid`], answer: 1, why: `tanh(0) = 0 and tanh′(0) = 1 − 0² = 1, four times sigmoid's maximum derivative. It still saturates for large |z|.` },
      { q: `A chain of 6 sigmoid units all sitting at z = 0 (weights 1). By what factor is the gradient multiplied from top to bottom?`, options: [`0.25⁶ ≈ 0.00024`, `0.5⁶ ≈ 0.016`, `6 × 0.25 = 1.5`, `1, because the weights are 1`], answer: 0, why: `Each sigmoid contributes its derivative 0.25 at z = 0, so six of them multiply the gradient by 0.25⁶ ≈ 2.4 × 10⁻⁴.` },
      { q: `Why is He initialisation's variance twice Xavier's forward-pass variance 1/n_in?`, options: [`ReLU networks are usually twice as wide, so weights need more spread`, `ReLU zeroes half its input, halving the signal, so weights double it`, `It compensates for the bias term, which adds its own variance`, `It was chosen by trial and error, with no derivation behind it`], answer: 1, why: `For symmetric z, E[ReLU(z)²] = ½ Var(z). Doubling Var(w) keeps Var(z) constant from layer to layer.` },
      { q: `A model reads a skin-lesion image and must flag any of 7 possible findings, several of which can co-occur. Which output layer fits?`, options: [`7 units sharing one softmax`, `7 units, separate sigmoids`, `1 unit with a ReLU output`, `7 units, each with a tanh`], answer: 1, why: `The findings are not mutually exclusive, so each needs its own probability. Softmax would force them to compete and sum to 1.` },
      { q: `Softmax of logits (1, 1, 1, 1), the same as the input is:`, options: [`(1, 1, 1, 1)`, `(0.25, 0.25, 0.25, 0.25)`, `(0, 0, 0, 1), picking the last one`, `Undefined, because there is a tie`], answer: 1, why: `Equal logits give equal exponentials, so each class gets 1/4.` },
      { q: `Which change is least likely to revive a layer with many dead ReLUs?`, options: [`Lowering the learning rate`, `Switching to leaky ReLU units`, `Using He initialisation`, `Adding softmax to that layer`], answer: 3, why: `Softmax is an output activation for class probabilities; it does nothing to restore gradient flow through dead units. The other three address the usual causes.` },
    ],
    practice: { type: 'code',
      prompt: `Implement the activation toolkit used by every later lesson, **vectorised** over numpy arrays.

- **relu(z)**, **relu_grad(z)** (use 0 at z = 0), **leaky_relu(z, alpha=0.01)**
- **sigmoid(z)**: must not overflow for z = −1000 or 1000 (the tests turn overflow warnings into errors). Use the sign-split form.
- **sigmoid_grad(z)** = σ(z)(1 − σ(z)) and **tanh_grad(z)** = 1 − tanh²(z)
- **softmax(Z)**: row-wise over the last axis, stable for logits around 1000.

The tests also confirm the vanishing-gradient arithmetic: the product of ten sigmoid derivatives at z = 0 is 0.25¹⁰.`,
      starter: `import numpy as np

def relu(z):
    pass

def relu_grad(z):
    pass

def leaky_relu(z, alpha=0.01):
    pass

def sigmoid(z):
    # Hint: e = np.exp(-np.abs(z)) never overflows
    pass

def sigmoid_grad(z):
    pass

def tanh_grad(z):
    pass

def softmax(Z):
    pass
`,
      tests: `import numpy as np
z = np.array([-2.0, 0.0, 3.0])
assert np.allclose(relu(z), [0, 0, 3])
assert np.allclose(relu_grad(z), [0, 0, 1]), 'use gradient 0 at z = 0'
assert np.allclose(leaky_relu(np.array([-10.0, 5.0])), [-0.1, 5.0])
assert abs(float(sigmoid(np.array([0.0]))[0]) - 0.5) < 1e-12
with np.errstate(over='raise'):
    s = sigmoid(np.array([-1000.0, 1000.0]))
assert np.allclose(s, [0.0, 1.0]), 'sigmoid must not overflow for large |z|'
assert abs(float(sigmoid_grad(np.array([0.0]))[0]) - 0.25) < 1e-12
assert abs(np.prod(sigmoid_grad(np.zeros(10))) - 0.25 ** 10) < 1e-15
assert np.allclose(tanh_grad(np.array([0.0, 2.0])), [1.0, 1 - np.tanh(2.0) ** 2])
P = softmax(np.array([[2.0, 1.0, 0.0], [1000.0, 1001.0, 1002.0]]))
assert P.shape == (2, 3) and np.allclose(P.sum(axis=1), 1)
assert np.allclose(P[0], [0.66524096, 0.24472847, 0.09003057]) and np.allclose(P[1], P[0][::-1]), 'softmax is shift-invariant: subtract the row max'
print('All tests passed!')
` },
    reading: [
      { title: `Understanding the difficulty of training deep feedforward neural networks`, by: `Xavier Glorot and Yoshua Bengio (AISTATS, 2010)`, note: `The analysis of saturation and signal variance that introduced Xavier/Glorot initialisation.` },
      { title: `Deep Sparse Rectifier Neural Networks`, by: `Xavier Glorot, Antoine Bordes and Yoshua Bengio (AISTATS, 2011)`, note: `Why rectifiers train deep networks well and what sparse activations buy you.` },
      { title: `Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification`, by: `Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun (ICCV, 2015)`, note: `Derives He/Kaiming initialisation for ReLU networks and introduces PReLU.` },
      { title: `Gaussian Error Linear Units (GELUs)`, by: `Dan Hendrycks and Kevin Gimpel (arXiv, 2016)`, note: `Defines GELU, the activation later adopted in BERT and GPT-style Transformers.` },
    ],
  },

  'dl-1-3': {
    minutes: 50,
    objectives: [
      `Describe the training loop (forward, loss, backward, update) and the roles of batches, epochs and the learning rate`,
      `Explain mean squared error and cross-entropy as negative log-likelihoods, and predict the loss of an untrained classifier`,
      `Derive backpropagation for a two-layer MLP in matrix form and check every gradient shape`,
      `Derive the softmax plus cross-entropy gradient p − y and compute it on a small example`,
      `Verify a hand-written backward pass with numerical gradient checking and diagnose common training failures`,
    ],
    prerequisites: ['dl-1-1', 'dl-1-2'],
    visual: 'backprop', visualAt: 3,
    sections: [
      { h: `The training loop in one picture`, md: `Imagine standing on a hillside in thick fog, trying to reach the valley floor. You cannot see the valley, but you can feel the slope under your feet. So you take a step downhill, feel the slope again, and repeat. The hillside is the **loss surface**: the height at each point is how badly the network performs with that particular setting of its weights. The slope is the **gradient**. The size of your step is the **learning rate**.

Every neural network, from the three-unit XOR network to a large language model, trains with the same four-step loop:

1. **Forward pass.** Feed a batch of inputs through the network and compute predictions.
2. **Loss.** Compare the predictions with the targets and summarise the error as one number.
3. **Backward pass.** Compute the gradient of that number with respect to every weight and bias. This is **backpropagation**.
4. **Update.** Move every parameter a small step against its gradient: θ ← θ − η ∂L/∂θ, where θ is any parameter, η the learning rate and ∂L/∂θ the gradient.

Three words you will use constantly. A **batch** (or mini-batch) is the subset of examples used for one update, typically 32 to 1,024. One **step** or iteration is one pass of the loop on one batch. An **epoch** is one pass over the entire training set, so with 10,000 examples and a batch size of 100 an epoch is 100 steps. Using small random batches rather than the full dataset is **stochastic gradient descent (SGD)**: each gradient is a noisy but cheap estimate of the full one, and the noise even helps escape poor regions.

The learning rate is the single most important knob. Too small and training crawls; too large and each step overshoots the valley, the loss oscillates or explodes to NaN. Steps 1, 2 and 4 are straightforward. Step 3, computing millions of partial derivatives efficiently, is the subject of most of this lesson.`,
        check: { q: `A training set has 50,000 examples and you use batches of 250. How many parameter updates happen in 3 epochs?`, options: [`200`, `600`, `150`, `750`], answer: 1, why: `One epoch is 50,000 / 250 = 200 updates, so 3 epochs are 600 updates.` } },

      { h: `Loss functions are negative log-likelihoods`, md: `The loss turns "how wrong" into a single differentiable number. The two you need first:

**Mean squared error (MSE)** for regression: L = (1/N) Σᵢ (ŷᵢ − yᵢ)², where N is the number of examples in the batch, ŷᵢ the prediction and yᵢ the target. Large errors are punished quadratically. You will often see ½(ŷ − y)² for a single example; the ½ only cancels the 2 when differentiating.

**Cross-entropy** for classification: the network outputs a probability for each class (softmax, from lesson 2), and the loss for one example is

L = −log p_c

where p_c is the probability the model assigned to the **correct** class c, and log is the natural logarithm. Averaged over the batch, this is the loss PyTorch calls CrossEntropyLoss. Look at what it does with numbers: p_c = 0.9 gives a loss of 0.105; p_c = 0.5 gives 0.693; p_c = 0.1 gives 2.303; p_c = 0.01 gives 4.605. Confident correct answers cost almost nothing, and confident wrong answers are punished hard and without limit.

Both losses come from one principle. If you assume the target is drawn from some distribution whose parameters the network predicts, then maximising the likelihood of the data is the same as minimising the **negative log-likelihood**. A Gaussian with mean ŷ gives MSE. A Bernoulli with probability ŷ gives binary cross-entropy, −[y log ŷ + (1 − y) log(1 − ŷ)]. A categorical distribution gives cross-entropy. So choosing a loss is choosing a noise model for your targets.

**A free sanity check.** An untrained classifier with small random weights outputs roughly uniform probabilities, p_c ≈ 1/K for K classes. So its initial cross-entropy should be about log K: 0.693 for 2 classes, 1.099 for 3, 2.303 for 10. If your first printed loss is 7.5 on a 10-class problem, something is wrong before training has even started (most likely the logits are far too large, for example from badly scaled inputs or initial weights; wrong labels or a doubled softmax would not push the first loss this high).`,
        check: { q: `You start training a 3-class classifier and the first batch loss is 1.10. What does that tell you?`, options: [`The model is already well trained, since 1.10 is a low loss`, `Its outputs are near-uniform, as an untrained model's should be`, `There is a bug in the labels, which makes the starting loss high`, `The learning rate is too high, so the loss starts well above zero`], answer: 1, why: `log 3 ≈ 1.099, the cross-entropy of assigning probability 1/3 to the correct class. That is the expected starting point.` } },

      { h: `The chain rule and the computational graph`, md: `A network is a composition of simple functions, so its derivatives come from the **chain rule**: if y = f(u) and u = g(x), then dy/dx = (dy/du) · (du/dx). The derivative of the whole is the product of the local derivatives along the path.

Start with one neuron: z = w·x + b, a = ReLU(z), L = (a − y)². Take x = 2, w = 0.5, b = 0, y = 2.

- Forward: z = 0.5 · 2 + 0 = 1, a = 1, L = (1 − 2)² = 1.
- Backward, one local derivative at a time: ∂L/∂a = 2(a − y) = −2; ∂a/∂z = 1 because z > 0; ∂z/∂w = x = 2; ∂z/∂b = 1.
- Chain them: ∂L/∂w = −2 · 1 · 2 = −4 and ∂L/∂b = −2 · 1 · 1 = −2.
- Update with η = 0.1: w ← 0.5 − 0.1 · (−4) = 0.9, b ← 0 − 0.1 · (−2) = 0.2. New prediction: 0.9 · 2 + 0.2 = 2.0, which hits the target exactly. (That is luck of the numbers; normally a step only reduces the loss.)

Draw the computation as a **graph**: nodes are intermediate values (z, a, L), edges are operations. The forward pass walks the graph from inputs to loss, storing every intermediate value. The backward pass walks it in reverse, and at each node multiplies the incoming gradient (∂L/∂node) by the node's local derivative to get the gradient for its inputs.

Two properties make this efficient. First, intermediate gradients are **reused**: ∂L/∂z is computed once and then used for both ∂L/∂w and ∂L/∂b, and in a deep network for every layer below. Second, the backward pass costs roughly the same as the forward pass, a small constant multiple, regardless of how many parameters there are. Computing each of a million derivatives separately by perturbing weights would need a million forward passes. This idea, reverse-mode automatic differentiation, is what PyTorch's autograd implements, and it was popularised for neural networks by Rumelhart, Hinton and Williams in 1986.`,
        check: { q: `In the single-neuron example, suppose instead x = 2, w = −1, b = 0, y = 2. What is ∂L/∂w?`, options: [`−4, from 2·(ŷ − y)·x here`, `0: the ReLU is inactive`, `8, from 2·(y − ŷ)·x·w here`, `−8, from 2·(ŷ − y)·x² here`], answer: 1, why: `z = −2 < 0, so a = ReLU(z) = 0 and ∂a/∂z = 0. The whole chain is multiplied by zero: no gradient flows through an inactive ReLU.` } },

      { h: `Backpropagation for a two-layer MLP`, md: `Now the full derivation in matrix form, for a batch. This is the most important derivation in the course; work through it with a pen.

**Setup.** X is the input batch, shape (N, d): N examples, d features. The network has h hidden units and K classes. Parameters: W₁ (d, h), b₁ (h), W₂ (h, K), b₂ (K). Y is the one-hot target matrix (N, K): row i has a 1 in the column of example i's class.

**Forward pass:**

- Z₁ = X W₁ + b₁   (N, h): hidden pre-activations; b₁ is added to every row.
- H = ReLU(Z₁)   (N, h): hidden activations.
- Z₂ = H W₂ + b₂   (N, K): logits.
- P = softmax(Z₂), row by row   (N, K): class probabilities.
- L = −(1/N) Σᵢ Σₖ Yᵢₖ log Pᵢₖ: mean cross-entropy, a scalar.

**Backward pass**, from the loss down. Write dA for ∂L/∂A; it always has the same shape as A.

1. **dZ₂ = (P − Y) / N**   (N, K). This is the softmax plus cross-entropy gradient, derived in a later section. The 1/N comes from averaging.
2. **dW₂ = Hᵀ dZ₂**   (h, N)(N, K) = (h, K). Each weight W₂[j, k] connects hidden unit j to logit k, so its gradient sums, over examples, the hidden activation times the logit's gradient.
3. **db₂ = Σᵢ dZ₂[i, :]**   (K): the bias was added to every row, so its gradient sums over rows.
4. **dH = dZ₂ W₂ᵀ**   (N, K)(K, h) = (N, h): each hidden unit receives gradient from every logit it feeds, weighted by the connecting weight.
5. **dZ₁ = dH ⊙ 1[Z₁ > 0]**   (N, h): ⊙ is element-wise multiplication and 1[Z₁ > 0] is 1 where the ReLU was active, 0 elsewhere. The ReLU acts as a gate on the gradient.
6. **dW₁ = Xᵀ dZ₁**   (d, h) and **db₁ = Σᵢ dZ₁[i, :]**   (h).

**The shape rule** is your best debugging tool: for a layer Z = A W + b, the gradient for W is always (input)ᵀ times (output gradient), the gradient for the input is (output gradient) times Wᵀ, and the bias gradient sums the output gradient over the batch. If the shapes do not line up, the formula is wrong.

Notice the pattern that explains vanishing gradients. Going down one layer multiplies the gradient by Wᵀ and by the activation's local derivative. Repeat that L times and the gradient at the bottom is a product of L such factors. With ReLU the derivative factor is 0 or 1; with sigmoid it is at most 0.25. And if the weights are scaled badly the Wᵀ factors shrink or blow up the gradient on their own, which is exactly why lesson 2's Xavier and He initialisations choose Var(w) to keep each factor close to 1 in size.`,
        check: { q: `In the two-layer MLP with X of shape (64, 20), 32 hidden units and 5 classes, what is the shape of dW₁?`, options: [`(64, 32)`, `(20, 32)`, `(32, 20)`, `(64, 20)`], answer: 1, why: `dW₁ = Xᵀ dZ₁ = (20, 64)(64, 32) = (20, 32), the same shape as W₁.` } },

      { h: `A full numeric example by hand`, md: `Shapes and symbols become real once you push actual numbers through. Use a tiny regression network: 2 inputs, 2 ReLU hidden units, 1 linear output and the loss L = ½(ŷ − y)². Here a single example is written as a column vector and each hidden unit's weights are a row of W₁, which is also how PyTorch stores them.

**Values:** x = (1, 2), target y = 1.5. W₁ = [[0.5, −0.2], [0.3, 0.4]] (row 1 for hidden unit 1, row 2 for unit 2), b₁ = (−0.3, 0.1), W₂ = (1.0, 0.5), b₂ = 0.2.

**Forward:**

- z₁ = W₁x + b₁. Unit 1: 0.5·1 − 0.2·2 − 0.3 = −0.2. Unit 2: 0.3·1 + 0.4·2 + 0.1 = 1.2. So z₁ = (−0.2, 1.2).
- h = ReLU(z₁) = (0, 1.2). Unit 1 is inactive.
- ŷ = W₂·h + b₂ = 1.0·0 + 0.5·1.2 + 0.2 = 0.8.
- L = ½(0.8 − 1.5)² = ½ · 0.49 = 0.245.

**Backward:**

- ∂L/∂ŷ = ŷ − y = −0.7.
- ∂L/∂W₂ = (∂L/∂ŷ) · h = −0.7 · (0, 1.2) = (0, −0.84), and ∂L/∂b₂ = −0.7.
- ∂L/∂h = (∂L/∂ŷ) · W₂ = −0.7 · (1.0, 0.5) = (−0.7, −0.35).
- ∂L/∂z₁ = ∂L/∂h ⊙ ReLU′(z₁) = (−0.7, −0.35) ⊙ (0, 1) = (0, −0.35). The inactive unit blocks its gradient.
- ∂L/∂W₁ = outer(∂L/∂z₁, x) = [[0, 0], [−0.35, −0.70]], and ∂L/∂b₁ = (0, −0.35).

**Update** with η = 0.1: W₂ becomes (1.0, 0.584), b₂ becomes 0.27, the second row of W₁ becomes (0.335, 0.47), and b₁ becomes (−0.3, 0.135). Unit 1's weights do not move.

**Forward again:** unit 2 now computes 0.335 + 0.94 + 0.135 = 1.41, unit 1 is still −0.2, so ŷ = 0.584 · 1.41 + 0.27 ≈ 1.093 and L = ½(1.093 − 1.5)² ≈ 0.083. One step cut the loss from 0.245 to 0.083.

The same computation in numpy, with a numerical check of one gradient entry:

~~~python
import numpy as np
x = np.array([1.0, 2.0]); y = 1.5
W1 = np.array([[0.5, -0.2], [0.3, 0.4]]); b1 = np.array([-0.3, 0.1])
W2 = np.array([1.0, 0.5]); b2 = 0.2
z1 = W1 @ x + b1; h = np.maximum(0, z1); y_hat = W2 @ h + b2
L = 0.5 * (y_hat - y) ** 2                    # 0.245
d_yhat = y_hat - y                            # -0.7
dW2, db2 = d_yhat * h, d_yhat                 # [0, -0.84], -0.7
dz1 = (d_yhat * W2) * (z1 > 0)                # [0, -0.35]
dW1, db1 = np.outer(dz1, x), dz1              # [[0, 0], [-0.35, -0.7]]
eps = 1e-6; W1p = W1.copy(); W1p[1, 1] += eps
Lp = 0.5 * (W2 @ np.maximum(0, W1p @ x + b1) + b2 - y) ** 2
print(dW1[1, 1], (Lp - L) / eps)              # -0.7 and about -0.7
~~~`,
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
  <defs><marker id="a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
  <rect x="20" y="110" width="80" height="44" rx="8" fill="var(--fig-soft)"/><text x="60" y="137" text-anchor="middle" fill="currentColor" stroke="none">x = (1, 2)</text>
  <rect x="150" y="110" width="100" height="44" rx="8" fill="var(--fig-soft)"/><text x="200" y="130" text-anchor="middle" fill="currentColor" stroke="none">z₁ = W₁x + b₁</text><text x="200" y="147" text-anchor="middle" fill="currentColor" stroke="none">(−0.2, 1.2)</text>
  <rect x="290" y="110" width="90" height="44" rx="8" fill="var(--fig-soft)"/><text x="335" y="130" text-anchor="middle" fill="currentColor" stroke="none">h = ReLU(z₁)</text><text x="335" y="147" text-anchor="middle" fill="currentColor" stroke="none">(0, 1.2)</text>
  <rect x="420" y="110" width="90" height="44" rx="8" fill="var(--fig-soft)"/><text x="465" y="130" text-anchor="middle" fill="currentColor" stroke="none">ŷ = W₂·h + b₂</text><text x="465" y="147" text-anchor="middle" fill="currentColor" stroke="none">0.8</text>
  <rect x="545" y="110" width="80" height="44" rx="8" fill="var(--fig-accent)" fill-opacity="0.3"/><text x="585" y="130" text-anchor="middle" fill="currentColor" stroke="none">L = ½(ŷ−y)²</text><text x="585" y="147" text-anchor="middle" fill="currentColor" stroke="none">0.245</text>
  <line x1="100" y1="122" x2="148" y2="122" marker-end="url(#a3)"/><line x1="250" y1="122" x2="288" y2="122" marker-end="url(#a3)"/><line x1="380" y1="122" x2="418" y2="122" marker-end="url(#a3)"/><line x1="510" y1="122" x2="543" y2="122" marker-end="url(#a3)"/>
  <text x="320" y="40" text-anchor="middle" fill="currentColor" stroke="none">forward pass: values (left to right)</text>
  <line x1="120" y1="52" x2="520" y2="52" marker-end="url(#a3)"/>
  <g stroke="var(--fig-accent-2)" stroke-width="2"><line x1="543" y1="144" x2="512" y2="144" marker-end="url(#a3)"/><line x1="418" y1="144" x2="382" y2="144" marker-end="url(#a3)"/><line x1="288" y1="144" x2="252" y2="144" marker-end="url(#a3)"/></g>
  <text x="585" y="185" text-anchor="middle" fill="currentColor" stroke="none">∂L/∂ŷ = −0.7</text>
  <text x="465" y="185" text-anchor="middle" fill="currentColor" stroke="none">∂L/∂h = (−0.7, −0.35)</text>
  <text x="465" y="203" text-anchor="middle" fill="currentColor" stroke="none">∂L/∂W₂ = (0, −0.84)</text>
  <text x="300" y="185" text-anchor="middle" fill="currentColor" stroke="none">∂L/∂z₁ = (0, −0.35)</text>
  <text x="300" y="203" text-anchor="middle" fill="currentColor" stroke="none">ReLU gate blocks unit 1</text>
  <text x="160" y="185" text-anchor="middle" fill="currentColor" stroke="none">∂L/∂W₁ =</text>
  <text x="160" y="203" text-anchor="middle" fill="currentColor" stroke="none">[[0, 0], [−0.35, −0.7]]</text>
  <text x="320" y="255" text-anchor="middle" fill="currentColor" stroke="none">backward pass: gradients (right to left)</text>
  <line x1="520" y1="268" x2="120" y2="268" stroke="var(--fig-accent-2)" stroke-width="2" marker-end="url(#a3)"/>
</svg>`,
          caption: `The worked 2-2-1 network as a computational graph. Forward values flow left to right; gradients flow right to left, each multiplied by a local derivative. The inactive ReLU unit passes zero gradient to its weights.` },
        check: { q: `In the worked example, why did the first row of W₁ receive a zero gradient?`, options: [`Its weights were already optimal, so the loss could not improve`, `Unit 1 had z = −0.2, so its ReLU derivative was 0 and blocked it`, `x₁ was zero, so every weight multiplying it got a zero gradient`, `W₂'s first entry was zero, so no signal reached that hidden unit`], answer: 1, why: `∂L/∂z₁ for unit 1 is ∂L/∂h₁ times ReLU′(−0.2) = −0.7 · 0 = 0, so every weight feeding that unit gets zero gradient on this example.` } },

      { h: `The softmax plus cross-entropy gradient`, md: `Step 1 of the backward pass claimed dZ₂ = (P − Y)/N. Here is why, for one example with logits z = (z₁, …, z_K), probabilities pₖ = e^(zₖ) / Σⱼ e^(zⱼ), and one-hot target y.

**Write the loss in terms of the logits.** L = −Σₖ yₖ log pₖ. Since log pₖ = zₖ − log Σⱼ e^(zⱼ),

L = −Σₖ yₖ zₖ + (Σₖ yₖ) · log Σⱼ e^(zⱼ) = −Σₖ yₖ zₖ + log Σⱼ e^(zⱼ)

using Σₖ yₖ = 1 (exactly one class is correct).

**Differentiate with respect to one logit zᵢ.** The first term gives −yᵢ. The second is a log of a sum, so its derivative is (1 / Σⱼ e^(zⱼ)) · e^(zᵢ) = pᵢ. Together:

∂L/∂zᵢ = pᵢ − yᵢ

That is the whole result: **predicted probability minus target**. For the correct class the gradient is p_c − 1, which is negative, so gradient descent raises that logit. For every wrong class it is pₖ, which is positive, so those logits go down, each in proportion to how much probability it wrongly took. Averaging over N examples divides by N.

**Numeric check.** Logits z = (2, 1, 0) with the correct class being the first. From lesson 2, p = (0.665, 0.245, 0.090), so L = −log 0.665 ≈ 0.408. The gradient is p − y = (0.665 − 1, 0.245, 0.090) = (−0.335, 0.245, 0.090). The entries sum to zero, as they always must, because adding the same constant to every logit does not change the softmax.

Two practical points follow. First, this gradient never saturates the way a sigmoid output with squared error does: if the model is confidently wrong, p_c is near 0 and the gradient near −1, the largest possible signal. That is one reason cross-entropy is preferred to MSE for classification. Second, computing softmax and log separately is numerically fragile (log of a probability that underflowed to 0 is −∞), so frameworks fuse them: PyTorch's CrossEntropyLoss takes raw logits and uses the log-sum-exp form above internally. Never put a softmax layer before it.`,
        check: { q: `A 3-class model outputs probabilities (0.2, 0.7, 0.1) and the correct class is the third. What is ∂L/∂z for the three logits?`, options: [`(0.2, 0.7, −0.9)`, `(−0.2, −0.7, 0.9)`, `(0.2, 0.7, 0.1)`, `(0, 0, −0.9)`], answer: 0, why: `p − y = (0.2 − 0, 0.7 − 0, 0.1 − 1) = (0.2, 0.7, −0.9). Gradient descent lowers the two wrong logits and raises the correct one.` } },

      { h: `Gradient checking, the loop in numpy, and diagnosing training`, md: `A hand-written backward pass is easy to get subtly wrong: a missing transpose, a forgotten 1/N, a ReLU mask on the wrong array. The standard defence is **numerical gradient checking**. For a parameter θ, nudge it up and down by a small ε and use the **central difference**

∂L/∂θ ≈ (L(θ + ε) − L(θ − ε)) / (2ε)

With ε ≈ 10⁻⁶ in float64 this agrees with a correct analytic gradient to about six or more significant digits; compare with the relative error |g_num − g| / (|g_num| + |g|) and expect values below 10⁻⁶. It needs two forward passes per parameter, so use it on a tiny network and a handful of examples, never during real training. Frameworks with autograd make it unnecessary for standard layers, but you will still use it when you write a custom operation.

Once the gradients are verified, the whole training loop in numpy is short:

~~~python
for step in range(200):
    loss, grads = forward_backward(params, X, y)    # forward + loss + backward
    for k in params:
        params[k] -= lr * grads[k]                  # gradient descent update
    if step % 50 == 0:
        print(step, round(loss, 4))
~~~

**Diagnosing training** is a skill in its own right. The highest-value habits:

- **Check the initial loss** against log K. A wrong starting value catches label and logit bugs before you waste an hour.
- **Overfit a tiny batch first.** Take 10 to 20 examples and train until the loss is near zero. A correct network with enough capacity can memorise them; if it cannot, there is a bug.
- **Read training loss before validation loss.** High training loss means underfitting or an optimisation problem: more capacity, more steps, a better learning rate, or a bug. More data will not help. Low training loss with high validation loss means overfitting: more data, augmentation, weight decay, dropout or early stopping.
- **NaN or exploding loss** usually means the learning rate is too high, inputs are unscaled, or a log or exp is computed unstably.
- **Log gradient norms per layer.** If the bottom layers' gradients are orders of magnitude smaller than the top's, you have vanishing gradients: check activations (lesson 2) and initialisation.

**In industry**, these habits matter more than any single architecture choice. A clinical risk model that silently trained on misaligned labels can look plausible on aggregate metrics; looking at a few dozen input and label pairs by hand catches that class of bug in minutes. The initial-loss and tiny-batch checks cannot, because a network can happily memorise wrong labels. In business forecasting and recommendation, teams track training and validation loss curves for every run, and an alert on NaN losses or on gradient-norm spikes is a standard part of a training pipeline.`,
        check: { q: `Your network cannot drive the loss on 16 training examples close to zero, even after thousands of steps. What is the most likely explanation?`, options: [`You need much more training data before the loss can fall far`, `A bug in the model, loss or gradients, or a bad learning rate`, `The model is overfitting the 16 examples it is being trained on`, `Cross-entropy can never reach zero, so this result is expected`], answer: 1, why: `Any reasonably sized network should memorise 16 examples. Failure to do so points to a bug or an optimisation setting, not to a lack of data.` } },
    ],
    caseStudy: { title: `Debugging a triage classifier before it reached the ward`, domain: `medicine`, md: `Picture a small team building a model that assigns emergency department arrivals to one of three urgency levels from 30 structured features: vital signs, age, arrival mode and coded presenting complaint. They have 60,000 historical visits, with the levels split roughly 20%, 50% and 30%. The model is a two-layer MLP with 64 ReLU hidden units and a softmax output, written in numpy so that the team can audit every step.

**First symptom: the initial loss.** The first printed cross-entropy is 41. For three classes an untrained model should start near log 3 ≈ 1.10. The team inspects the logits and finds values in the hundreds (when one logit is far above the right one, the loss is roughly the gap between them, here tens of units): the raw features had not been standardised, and heart rate, in beats per minute, was multiplying weights directly. After standardising with training-set means and standard deviations, the initial loss is 1.12.

**Second symptom: training stalls.** The loss falls to 0.95 and stops, and the model cannot even overfit a batch of 20 visits. A gradient check on a network with 5 hidden units and 4 examples gives relative errors around 0.6 for b₂ but 10⁻⁹ for everything else. The bug is in one line: the output bias gradient was averaged over the batch (dZ₂.mean(axis=0)) while the loss and every other gradient used the sum, so b₂ got a gradient 4 times too small on 4 examples, and N times too small in training. The shapes were right, so nothing crashed. Fixing it to the sum over rows (db₂ = Σᵢ dZ₂[i, :]) makes all relative errors fall below 10⁻⁸, and the 20-visit batch is memorised within 300 steps.

**Third symptom: overfitting.** On the full data, training loss reaches 0.42 while validation loss bottoms out at 0.61 after about 15 epochs and then rises. The team keeps the weights from the epoch with the lowest validation loss (early stopping) and adds weight decay. Validation loss settles at 0.58.

**Evaluation that matters clinically.** Accuracy is not the target. The costly error is under-triage: a truly urgent patient placed in the lowest level. On a held-out month, the team reports the confusion matrix and the under-triage rate for the most urgent class separately, and compares both with the existing nurse-assigned levels before anyone discusses deployment.

None of the fixes needed a new architecture. Each came from the checks in this lesson: initial loss against log K, overfitting a tiny batch, gradient checking and reading training and validation curves separately.` },
    mistakes: [
      `Skipping the initial-loss check. An untrained K-class model should start near log K; a very different value points to unscaled inputs, oversized logits or misaligned labels.`,
      `Forgetting the 1/N when the loss is a batch mean. The gradients are then N times too large, which behaves like a much larger learning rate. Keep the loss definition and its gradient consistent.`,
      `Summing a bias gradient over the wrong axis or omitting a transpose. Numpy broadcasting often hides these bugs. Check every gradient's shape against its parameter and run a numerical gradient check on a tiny model.`,
      `Applying softmax before a loss that already includes it, such as PyTorch's CrossEntropyLoss. The model trains poorly because the loss sees probabilities as logits. Pass raw logits.`,
      `Responding to high training loss by collecting more data. High training loss is underfitting or a bug; fix capacity, optimisation or code first.`,
      `Running gradient checks with float32 or a large ε. Use float64 and ε around 10⁻⁶ to 10⁻⁵, and compare relative rather than absolute errors.`,
    ],
    interview: [
      { q: `Walk me through backpropagation for a two-layer MLP with softmax and cross-entropy.`, a: `Forward: Z₁ = XW₁ + b₁, H = ReLU(Z₁), Z₂ = HW₂ + b₂, P = softmax(Z₂), L = mean cross-entropy. Backward: dZ₂ = (P − Y)/N; dW₂ = HᵀdZ₂; db₂ = column sums of dZ₂; dH = dZ₂W₂ᵀ; dZ₁ = dH ⊙ 1[Z₁ > 0]; dW₁ = XᵀdZ₁; db₁ = column sums of dZ₁. Each gradient has the shape of its parameter, and every step is the chain rule applied to one operation.` },
      { q: `Derive the gradient of cross-entropy with respect to the logits when the output is a softmax.`, a: `L = −Σ yₖ log pₖ and log pₖ = zₖ − log Σⱼ e^(zⱼ). Using Σ yₖ = 1, L = −Σ yₖzₖ + log Σⱼ e^(zⱼ). Differentiating with respect to zᵢ gives −yᵢ + e^(zᵢ)/Σⱼ e^(zⱼ) = pᵢ − yᵢ. So the gradient is predicted probabilities minus the one-hot target.` },
      { q: `Why is backpropagation efficient compared with computing each derivative separately?`, a: `It is reverse-mode automatic differentiation: one backward sweep through the computational graph reuses each intermediate gradient for all parameters below it, so all gradients cost a small constant multiple of one forward pass. Finite differences would need one or two forward passes per parameter, which is impossible for millions of parameters.` },
      { q: `How would you check that a hand-written backward pass is correct?`, a: `Numerical gradient checking: on a small network in float64, perturb each parameter by ±ε, compute (L(θ+ε) − L(θ−ε))/2ε and compare with the analytic gradient using a relative error, expecting below about 10⁻⁶. Also check every gradient's shape, confirm the initial loss is near log K, and confirm the model can overfit a tiny batch.` },
      { q: `Your training loss is high and flat after many epochs. What do you investigate, in order?`, a: `First bugs: initial loss versus log K, whether the model can overfit a tiny batch, a gradient check. Then optimisation: the learning rate (try a range), input scaling, initialisation and per-layer gradient norms for vanishing gradients. Then capacity: a wider or deeper model. More data is not the fix for high training loss.` },
    ],
    keyPoints: [
      `Training repeats forward pass, loss, backward pass and update θ ← θ − η ∂L/∂θ over mini-batches; an epoch is one pass over the data.`,
      `MSE and cross-entropy are negative log-likelihoods of Gaussian and categorical noise models; an untrained K-class model should score about log K.`,
      `Backpropagation is the chain rule applied in reverse over the computational graph, reusing intermediate gradients so all gradients cost about one extra forward pass.`,
      `For a layer Z = AW + b: dW = AᵀdZ, dA = dZWᵀ, db = row-sum of dZ; a ReLU multiplies the gradient by its 0/1 mask.`,
      `The softmax plus cross-entropy gradient with respect to the logits is p − y (divided by N for a batch mean).`,
      `Gradients reaching early layers are products of per-layer factors, which is why activation choice and initialisation control vanishing and exploding gradients.`,
      `Verify with gradient checking, the initial-loss check and overfitting a tiny batch before tuning anything.`,
    ],
    quiz: [
      { q: `A binary classifier assigns probability 0.2 to the correct class. What is its cross-entropy loss for that example?`, options: [`0.2`, `About 1.61`, `About 0.22`, `0.8`], answer: 1, why: `−ln 0.2 ≈ 1.609.` },
      { q: `For a layer Z = AW + b with A of shape (N, m) and W of shape (m, n), what is the gradient with respect to A?`, options: [`Aᵀ dZ`, `dZ Wᵀ`, `Wᵀ dZ`, `dZ A`], answer: 1, why: `dA = dZ Wᵀ, with shape (N, n)(n, m) = (N, m), matching A.` },
      { q: `Logits (0, 0) for a 2-class problem with the correct class second. What is the gradient with respect to the logits?`, options: [`(0.5, −0.5)`, `(−0.5, 0.5)`, `(0, −1)`, `(0.5, 0.5)`], answer: 0, why: `Softmax gives p = (0.5, 0.5); p − y = (0.5 − 0, 0.5 − 1) = (0.5, −0.5).` },
      { q: `Why must the gradient of softmax plus cross-entropy with respect to the logits sum to zero?`, options: [`Because the loss is always positive, so its gradients cancel`, `Because Σ pₖ = 1 and Σ yₖ = 1, so Σ (pₖ − yₖ) = 0`, `Because ReLU is used in the hidden layer before the logits`, `It does not: the gradient over the logits always sums to 1`], answer: 1, why: `Both vectors are probability distributions. Equivalently, shifting all logits by the same constant leaves the loss unchanged, so the gradient has no component along that direction.` },
      { q: `Training loss is 0.05 and validation loss is 1.3 and rising. What is the best next move?`, options: [`Increase the size of the model`, `Train for many more epochs`, `Regularise, e.g. stop early`, `Raise the learning rate a lot`], answer: 2, why: `A large gap with low training loss is overfitting; the remedies constrain the model or give it more data.` },
      { q: `In a central-difference gradient check, the analytic gradient is 0.0312 and the numerical one is 0.0624 for every weight in one layer. What is the likely bug?`, options: [`ε is far too small, so rounding error doubles every one of the numbers`, `A factor of 2 or 1/N differs between the loss and its gradient`, `The ReLU mask is missing, so negative units still pass a gradient back`, `No bug: numerical gradients are only rough approximations of the truth`], answer: 1, why: `A consistent factor of exactly 2 points to a scaling error, such as a missing 2 from differentiating a square or a 1/N applied twice, not to noise.` },
      { q: `Why does backpropagation need the values stored during the forward pass?`, options: [`To compute the loss a second time for use in the backward pass`, `Local derivatives like ReLU′(z) and A in dW = AᵀdZ need them`, `To shuffle the batch in the same way again for the backward pass`, `It does not need them: gradients depend only on the weights used`], answer: 1, why: `The backward formulas reuse forward intermediates. This is also why training uses more memory than inference.` },
    ],
    practice: { type: 'code',
      prompt: `Implement the forward and backward pass of a two-layer MLP classifier in numpy, exactly as derived in this lesson.

**forward_backward(params, X, y)** takes params with keys W1 (d, h), b1 (h), W2 (h, K), b2 (K), inputs X of shape (N, d) and integer labels y of shape (N,). It must:

1. Compute Z1 = X @ W1 + b1, H = ReLU(Z1), Z2 = H @ W2 + b2 and a **stable** softmax P.
2. Compute the mean cross-entropy loss.
3. Return (loss, grads), where grads has the same keys and shapes as params.

The tests check that the loss is exactly log 3 when W2 and b2 are zero, compare every gradient entry with a central-difference numerical gradient, and then use your gradients to train on three generated clusters until the accuracy exceeds 90%. **init_params** (He initialisation for the ReLU layer) is given.`,
      starter: `import numpy as np

def init_params(d, h, k, seed=0):
    rng = np.random.default_rng(seed)
    return {'W1': rng.normal(0, np.sqrt(2.0 / d), size=(d, h)), 'b1': np.zeros(h),
            'W2': rng.normal(0, np.sqrt(1.0 / h), size=(h, k)), 'b2': np.zeros(k)}

def forward_backward(params, X, y):
    W1, b1, W2, b2 = params['W1'], params['b1'], params['W2'], params['b2']
    n = X.shape[0]
    # TODO forward: Z1, H, Z2, stable softmax P, mean cross-entropy loss
    # TODO backward: dZ2 = (P - onehot) / n, then dW2, db2, dH, dZ1, dW1, db1
    pass
`,
      tests: `import numpy as np
rng = np.random.default_rng(3)
X = rng.normal(size=(6, 3)); y = np.array([0, 1, 2, 1, 0, 2])
p = init_params(3, 5, 3, seed=1)
z = {k: (np.zeros_like(v) if k in ('W2', 'b2') else v) for k, v in p.items()}
loss0, _ = forward_backward(z, X, y)
assert abs(loss0 - np.log(3)) < 1e-9, 'with W2 = 0 every class gets p = 1/3, so the loss is log 3'
loss, g = forward_backward(p, X, y)
assert set(g) == {'W1', 'b1', 'W2', 'b2'} and all(g[k].shape == p[k].shape for k in p)
eps = 1e-6
for k in p:
    num = np.zeros_like(p[k])
    for idx in np.ndindex(p[k].shape):
        old = p[k][idx]
        p[k][idx] = old + eps; up = forward_backward(p, X, y)[0]
        p[k][idx] = old - eps; dn = forward_backward(p, X, y)[0]
        p[k][idx] = old
        num[idx] = (up - dn) / (2 * eps)
    rel = np.abs(num - g[k]).max() / max(1e-8, np.abs(num).max() + np.abs(g[k]).max())
    assert rel < 1e-6, f'gradient check failed for {k}: relative error {rel:.2e}'
rng = np.random.default_rng(0)
centres = np.array([[0, 2], [2, -1], [-2, -1]])
Xt = np.vstack([rng.normal(c, 0.6, size=(60, 2)) for c in centres]); yt = np.repeat([0, 1, 2], 60)
p = init_params(2, 16, 3)
first = forward_backward(p, Xt, yt)[0]
for _ in range(200):
    l, g = forward_backward(p, Xt, yt)
    for k in p: p[k] -= 0.5 * g[k]
H = np.maximum(0, Xt @ p['W1'] + p['b1'])
acc = ((H @ p['W2'] + p['b2']).argmax(axis=1) == yt).mean()
assert l < 0.5 * first and acc > 0.9, (first, l, acc)
print('All tests passed!')
` },
    reading: [
      { title: `Learning representations by back-propagating errors`, by: `David Rumelhart, Geoffrey Hinton and Ronald Williams (Nature, 1986)`, note: `The short paper that popularised backpropagation for training multi-layer networks.` },
      { title: `Deep Learning, chapter 6.5 (Back-Propagation and Other Differentiation Algorithms)`, by: `Ian Goodfellow, Yoshua Bengio and Aaron Courville (MIT Press, 2016)`, note: `Computational graphs, the chain rule in tensor form and why reverse mode is efficient.` },
      { title: `Neural Networks and Deep Learning, chapter 2 (How the backpropagation algorithm works)`, by: `Michael Nielsen (online book, 2015)`, note: `A careful derivation of the four backpropagation equations with clear notation.` },
      { title: `A Recipe for Training Neural Networks`, by: `Andrej Karpathy (blog post, 2019)`, note: `Practical debugging habits: check the initial loss, overfit one batch, visualise everything.` },
    ],
  },

  'dl-1-4': {
    minutes: 50,
    objectives: [
      `Create and manipulate PyTorch tensors, and explain dtype, shape, device and requires_grad`,
      `Use autograd to compute gradients and reproduce the hand-derived backpropagation numbers from lesson 3`,
      `Build a network with nn.Module, nn.Linear and nn.Sequential, and count its parameters`,
      `Write a complete training run: data loading, loss, optimiser, the zero_grad / backward / step loop, and evaluation`,
      `Map every PyTorch call to the equivalent numpy computation, and implement that mirror yourself`,
    ],
    prerequisites: ['dl-1-3'],
    sections: [
      { h: `What a framework does for you`, md: `In lesson 3 you wrote a forward pass, a loss, a backward pass and an update by hand. That is the right way to learn, and the wrong way to work. Every new layer would need its own derivative, every architecture change would mean re-deriving the backward pass, and everything would run on a CPU. **PyTorch** removes those burdens while keeping the mental model you already have. It provides four things:

- **Tensors**: n-dimensional arrays, like numpy arrays, that can live on a GPU.
- **Autograd**: automatic reverse-mode differentiation. You write only the forward pass; PyTorch records the operations and computes every gradient when you call backward.
- **Modules** (torch.nn): reusable layers such as nn.Linear and nn.ReLU, which own their parameters and compose into networks.
- **Optimisers** (torch.optim): update rules such as SGD and Adam that read the gradients and change the parameters.

Nothing magic happens inside. A Linear layer is a matrix multiply plus a bias, its backward is the dW = AᵀdZ formula you derived, and SGD is θ ← θ − η·grad. The point of this lesson is to make that correspondence so concrete that you can read any PyTorch training script and see the numpy underneath.

One note about the exercises: PyTorch cannot run inside this browser environment. The code blocks in this lesson are real PyTorch, written so you can copy them into a local Python environment or a hosted notebook. The graded exercise then asks you to implement the same network, with the same API shape, in numpy, which is the best way to understand exactly what the framework is doing.` },

      { h: `Tensors and autograd`, md: `A tensor is created much like a numpy array, and most numpy operations have the same names:

~~~python
import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])   # float32 by default
print(x.shape, x.dtype)                         # torch.Size([2, 2]) torch.float32
print(x @ x.T, x.sum(dim=0), x.mean())          # matmul, reductions
a = torch.zeros(3, 4); b = torch.randn(3, 4)    # like np.zeros / rng.normal
n = x.numpy()                                   # tensor -> numpy (shares memory on CPU)
t = torch.from_numpy(n)                         # numpy -> tensor (also shares memory)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
x = x.to(device)                                # move to GPU if one exists
~~~

Three differences from numpy cause most beginner errors. **Dtype**: PyTorch defaults to float32, numpy to float64, so a tensor made from a numpy array keeps float64 and then clashes with float32 model weights; convert with .float(). **Axis argument**: reductions use dim= where numpy uses axis= (PyTorch accepts both in many functions, but dim is the documented name). **Device**: every tensor in one operation must be on the same device.

**Autograd.** Mark a tensor with requires_grad=True and PyTorch records every operation applied to it in a graph. Calling .backward() on a scalar result walks that graph in reverse and stores the gradient in each leaf tensor's .grad:

~~~python
w = torch.tensor([1.0, 2.0], requires_grad=True)
L = (w ** 2).sum()          # L = w1^2 + w2^2
L.backward()
print(w.grad)               # tensor([2., 4.]): dL/dw = 2w
L = (w ** 2).sum(); L.backward()
print(w.grad)               # tensor([4., 8.]): gradients ACCUMULATE
w.grad.zero_()              # reset before the next step
~~~

The accumulation is deliberate: it lets you sum gradients over several small batches before one update. It also means you must reset gradients before every training step, which is what optimizer.zero_grad() does.

Now reproduce lesson 3's hand-worked example. Same network, same numbers:

~~~python
x = torch.tensor([1.0, 2.0]); y = torch.tensor(1.5)
W1 = torch.tensor([[0.5, -0.2], [0.3, 0.4]], requires_grad=True)
b1 = torch.tensor([-0.3, 0.1], requires_grad=True)
W2 = torch.tensor([1.0, 0.5], requires_grad=True)
b2 = torch.tensor(0.2, requires_grad=True)
h = torch.relu(W1 @ x + b1)
y_hat = W2 @ h + b2
L = 0.5 * (y_hat - y) ** 2
L.backward()
print(L.item(), W1.grad, W2.grad, b1.grad, b2.grad)
# 0.245, [[0, 0], [-0.35, -0.70]], [0, -0.84], [0, -0.35], -0.7
~~~

Every number matches the hand derivation. Autograd did not use a different method; it applied the same chain rule, node by node, that you did on paper.`,
        check: { q: `You call loss.backward() twice on two batches without zeroing gradients in between, then call optimizer.step(). What happens?`, options: [`The second backward call raises a runtime error`, `The update uses the sum of both batches' gradients`, `Only the second batch's gradient is used in the step`, `The gradients of the two are averaged automatically`], answer: 1, why: `PyTorch accumulates into .grad on every backward call. Without zero_grad the update uses the sum, which is useful for gradient accumulation and a bug when unintended.` } },

      { h: `Modules: nn.Linear and nn.Sequential`, md: `Writing W1, b1, W2, b2 by hand does not scale. **nn.Module** is the base class for anything with parameters. Its most-used subclass is **nn.Linear(in_features, out_features)**, which owns two parameters:

- **weight**, shape (out_features, in_features). Note the order: one row per output unit, the same convention as W₁ in lesson 3's numeric example.
- **bias**, shape (out_features).

Its forward computes y = x Wᵀ + b for a batch x of shape (N, in_features), giving (N, out_features). By default PyTorch initialises both weight and bias from a uniform distribution on (−1/√in_features, 1/√in_features). For ReLU networks you can switch to He initialisation explicitly with torch.nn.init.kaiming_normal_(layer.weight, nonlinearity='relu').

A small classifier is a stack of modules:

~~~python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(2, 32),    # weight (32, 2), bias (32)
    nn.ReLU(),
    nn.Linear(32, 2),    # weight (2, 32), bias (2): two logits
)
print(sum(p.numel() for p in model.parameters()))   # 162
~~~

Count the parameters by hand to check you understand the shapes: the first layer has 2·32 weights plus 32 biases = 96; the second has 32·2 + 2 = 66; the total is 162. nn.ReLU has no parameters.

For anything beyond a straight stack, subclass nn.Module, create the layers in __init__ and describe the computation in forward:

~~~python
class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, n_classes):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, n_classes)
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))     # returns logits
~~~

Assigning a layer to self registers its parameters automatically, so model.parameters() finds them, the optimiser can update them and model.to(device) moves them. You call the model like a function, model(x), never model.forward(x) directly, because calling the module also runs any hooks that PyTorch or other libraries have attached.`,
        check: { q: `How many trainable parameters does nn.Linear(100, 10) have?`, options: [`1,000`, `1,010`, `1,100`, `110`], answer: 1, why: `The weight is (10, 100) = 1,000 entries and the bias has 10, for 1,010 in total.` } },

      { h: `Loss, optimiser and the five-line loop`, md: `**The loss.** For multi-class classification use **nn.CrossEntropyLoss**. It expects raw logits of shape (N, K) and integer class labels of shape (N,) with dtype torch.long. Internally it applies log-softmax and the negative log-likelihood in one numerically stable step, and by default it averages over the batch. Its gradient with respect to the logits is exactly the (P − Y)/N you derived. Do not put nn.Softmax at the end of your model when using it. For binary or multi-label problems, use **nn.BCEWithLogitsLoss** on raw logits for the same reason. For regression, **nn.MSELoss**.

**The optimiser.** torch.optim.SGD(model.parameters(), lr=0.1) implements θ ← θ − η·θ.grad, with optional momentum and weight decay. **Adam** (Kingma and Ba, 2014) keeps running averages of each parameter's gradient and squared gradient, and scales each step accordingly; it is a forgiving default, often with lr around 1e-3.

**The loop.** Every PyTorch training step is the same five lines, and each one maps to a step from lesson 3:

~~~python
optimizer.zero_grad()            # reset .grad on every parameter
logits = model(xb)               # forward pass
loss = loss_fn(logits, yb)       # loss (a scalar tensor)
loss.backward()                  # backward pass: fills p.grad for every parameter
optimizer.step()                 # update: p -= lr * p.grad (for plain SGD)
~~~

Forget zero_grad and gradients from previous batches pile up, so the effective learning rate keeps growing. Forget backward and step does nothing because the gradients are empty. Call step before backward and you update with stale gradients. Getting the order right is most of what makes a loop correct.`,
        figure: {
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor">
  <defs><marker id="a4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
  <text x="170" y="24" text-anchor="middle" fill="currentColor" stroke="none">PyTorch</text>
  <text x="470" y="24" text-anchor="middle" fill="currentColor" stroke="none">numpy mirror (the exercise)</text>
  <g>
    <rect x="40" y="40" width="260" height="36" rx="8" fill="var(--fig-soft)"/><text x="170" y="63" text-anchor="middle" fill="currentColor" stroke="none">optimizer.zero_grad()</text>
    <rect x="40" y="90" width="260" height="36" rx="8" fill="var(--fig-soft)"/><text x="170" y="113" text-anchor="middle" fill="currentColor" stroke="none">logits = model(xb)</text>
    <rect x="40" y="140" width="260" height="36" rx="8" fill="var(--fig-soft)"/><text x="170" y="163" text-anchor="middle" fill="currentColor" stroke="none">loss = loss_fn(logits, yb)</text>
    <rect x="40" y="190" width="260" height="36" rx="8" fill="var(--fig-accent)" fill-opacity="0.3"/><text x="170" y="213" text-anchor="middle" fill="currentColor" stroke="none">loss.backward()</text>
    <rect x="40" y="240" width="260" height="36" rx="8" fill="var(--fig-soft)"/><text x="170" y="263" text-anchor="middle" fill="currentColor" stroke="none">optimizer.step()</text>
  </g>
  <g>
    <rect x="340" y="40" width="260" height="36" rx="8" fill="var(--fig-soft)"/><text x="470" y="63" text-anchor="middle" fill="currentColor" stroke="none">layer.weight_grad[:] = 0</text>
    <rect x="340" y="90" width="260" height="36" rx="8" fill="var(--fig-soft)"/><text x="470" y="113" text-anchor="middle" fill="currentColor" stroke="none">out = m.forward(out) for each layer</text>
    <rect x="340" y="140" width="260" height="36" rx="8" fill="var(--fig-soft)"/><text x="470" y="163" text-anchor="middle" fill="currentColor" stroke="none">loss, grad = cross_entropy(out, y)</text>
    <rect x="340" y="190" width="260" height="36" rx="8" fill="var(--fig-accent)" fill-opacity="0.3"/><text x="470" y="213" text-anchor="middle" fill="currentColor" stroke="none">grad = m.backward(grad), reversed</text>
    <rect x="340" y="240" width="260" height="36" rx="8" fill="var(--fig-soft)"/><text x="470" y="263" text-anchor="middle" fill="currentColor" stroke="none">weight -= lr * weight_grad</text>
  </g>
  <g stroke-dasharray="4 4"><line x1="300" y1="58" x2="338" y2="58"/><line x1="300" y1="108" x2="338" y2="108"/><line x1="300" y1="158" x2="338" y2="158"/><line x1="300" y1="208" x2="338" y2="208"/><line x1="300" y1="258" x2="338" y2="258"/></g>
  <path d="M30,258 C8,258 8,58 30,58" marker-end="url(#a4)"/>
  <text x="14" y="160" text-anchor="middle" fill="currentColor" stroke="none" transform="rotate(-90 14 160)">repeat per batch</text>
</svg>`,
          caption: `The five steps of a PyTorch training iteration (left) and the numpy computation each corresponds to in this lesson's exercise (right). The backward step is the one autograd automates.` },
        check: { q: `A colleague's model ends with nn.Softmax(dim=1) and is trained with nn.CrossEntropyLoss. What is the problem?`, options: [`None: this is the pattern that the PyTorch docs recommend for it`, `The loss applies log-softmax itself, so softmax runs twice`, `CrossEntropyLoss requires one-hot labels when a softmax comes first`, `Softmax cannot be used with SGD, only with optimisers such as Adam`], answer: 1, why: `CrossEntropyLoss expects raw logits. Feeding it probabilities in (0, 1) means a second softmax over a narrow range, so predictions stay close to uniform and gradients are weak.` } },

      { h: `A complete training run`, md: `Here is an end-to-end script: synthetic data, a train/validation split, mini-batches, training and evaluation. The data is the "XOR quadrants" problem, a two-dimensional cousin of lesson 1: points are labelled 1 when x₁ and x₂ have the same sign. No line separates the classes, so the hidden layer has real work to do.

~~~python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(0)
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(2000, 2)).astype(np.float32)
y = (X[:, 0] * X[:, 1] > 0).astype(np.int64)

X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)
train_ds = TensorDataset(X_t[:1600], y_t[:1600])
X_val, y_val = X_t[1600:], y_t[1600:]
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)

model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for epoch in range(30):
    model.train()
    for xb, yb in train_dl:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_loss = loss_fn(val_logits, y_val).item()
        val_acc = (val_logits.argmax(dim=1) == y_val).float().mean().item()
    if epoch % 5 == 0:
        print(f'epoch {epoch:2d}  val_loss {val_loss:.3f}  val_acc {val_acc:.3f}')

torch.save(model.state_dict(), 'mlp.pt')
~~~

Read it line by line against what you know:

- **astype(np.float32) and np.int64** fix the two most common dtype errors before they happen: float32 inputs to match the weights, and long labels for CrossEntropyLoss.
- **DataLoader(shuffle=True)** reshuffles the training set every epoch and yields batches of 64: that is the "stochastic" in SGD.
- **model.train() and model.eval()** switch layers that behave differently in training and inference, such as dropout and batch normalisation. This model has none, but writing them now builds the habit that will save you later.
- **torch.no_grad()** turns off graph recording during evaluation, which saves memory and time.
- **.item()** converts a one-element tensor to a Python float. Logging the tensor itself would keep its whole graph alive.
- **state_dict()** is a dictionary of parameter tensors; saving it rather than the model object is the recommended way to store weights.

Run locally, a model like this typically reaches well above 90% validation accuracy within a few epochs. The precise number depends on the seed, the PyTorch version and the hardware, so never compare runs to the third decimal without fixing all three.`,
        check: { q: `Why is the evaluation block wrapped in torch.no_grad()?`, options: [`It is required for argmax to work on the outputs`, `Autograd stops recording, saving memory and time`, `It freezes the weights permanently after training`, `It switches dropout off for the evaluation pass`], answer: 1, why: `no_grad disables graph construction. Switching dropout and batch-norm behaviour is model.eval(), a separate call; you usually want both during evaluation.` } },

      { h: `The numpy mirror of the PyTorch API`, md: `To be sure you understand what each PyTorch object does, you will now rebuild the pieces in numpy with deliberately matching names. The table is the contract for the exercise:

| PyTorch | numpy mirror | what it computes |
|---|---|---|
| nn.Linear(d_in, d_out) | Linear(d_in, d_out, rng) | weight (d_out, d_in), bias (d_out), uniform ±1/√d_in |
| layer(x) | layer.forward(x) | x @ weight.T + bias, and remember x |
| autograd for Linear | layer.backward(g) | weight_grad += g.T @ x; bias_grad += g.sum(0); return g @ weight |
| nn.ReLU() | ReLU | forward keeps the mask x > 0; backward multiplies by it |
| nn.CrossEntropyLoss() | cross_entropy(logits, y) | mean of −log softmax at the label; gradient (P − Y)/N |
| optimizer.zero_grad() | SGD.zero_grad() | set every weight_grad and bias_grad to zero |
| optimizer.step() | SGD.step() | weight -= lr * weight_grad; bias -= lr * bias_grad |
| loss.backward() | loop over reversed(model) | pass the gradient from each layer to the one below |

Three details are worth spelling out.

**Why the backward of a Linear layer looks like that.** With PyTorch's convention the forward is Z = X Wᵀ + b, where W has shape (d_out, d_in). Lesson 3 used Z = X W with W of shape (d_in, d_out); the two are the same layer with the matrix transposed. Applying the shape rule: the gradient with respect to W must have shape (d_out, d_in), and the only product of the available arrays with that shape is dZᵀ X, so weight_grad = gᵀ x. The gradient with respect to the input must be (N, d_in), which is dZ W, so the layer returns g @ weight.

**Why += and not =.** PyTorch accumulates gradients, so the mirror does too. That is why zero_grad exists, and one of the tests checks that two backward calls without zeroing double the gradient.

**Why the model is a list.** nn.Sequential is, at heart, an ordered list of modules. Forward walks the list from first to last; autograd's backward walks it from last to first. Writing that loop explicitly is the clearest way to see that backpropagation is nothing more than calling each layer's local backward in reverse order.

When you finish, you will have written a working, if minimal, deep learning framework: modules that store their inputs during the forward pass, local backward rules, gradient accumulation and an optimiser. PyTorch adds a general autograd engine, GPU kernels, many more layer types and a great deal of engineering, but not a different idea.`,
        check: { q: `In the PyTorch convention Z = X Wᵀ + b with W of shape (d_out, d_in), what is ∂L/∂W given the upstream gradient G = ∂L/∂Z of shape (N, d_out)?`, options: [`Xᵀ G`, `Gᵀ X`, `G W`, `X G`], answer: 1, why: `Gᵀ X has shape (d_out, N)(N, d_in) = (d_out, d_in), matching W. Xᵀ G is the gradient for the other convention, where W is stored as (d_in, d_out).` } },

      { h: `Pitfalls and where this is used`, md: `The bugs that cost practitioners the most time in their first PyTorch projects are rarely mathematical. They are mostly about types, modes and state:

- **Dtype mismatch.** A float64 numpy array becomes a float64 tensor and fails against float32 weights with a "expected scalar type" error. Convert inputs with .float() or astype(np.float32).
- **Wrong label type or shape.** CrossEntropyLoss needs class indices of dtype long and shape (N,), not one-hot float vectors of shape (N, K) unless you specifically intend probability targets.
- **Missing zero_grad.** Gradients accumulate, so the loss behaves erratically and often diverges.
- **Forgetting model.eval().** Dropout keeps dropping units and batch normalisation keeps updating statistics during evaluation, so validation results are noisy and lower than they should be.
- **Device mismatch.** The model is on the GPU but a batch is on the CPU, or the reverse. Move both with .to(device).
- **Logging tensors instead of numbers.** Appending loss rather than loss.item() to a list holds every step's computation graph in memory.
- **Silent broadcasting.** A target of shape (N, 1) against predictions of shape (N,) in MSELoss broadcasts to (N, N) and trains on nonsense; recent versions warn about this, but check shapes yourself.

**Where this exact pattern is used.** The two-layer MLP on tabular features is not only a teaching toy. In business it is a common baseline for churn, propensity and fraud models next to gradient-boosted trees, and the same nn.Linear blocks form the heads of recommendation and ranking systems. In medicine, MLP heads sit on top of pretrained image or signal encoders: an ECG or retinal-image model is often a large pretrained network with a small classifier of exactly this shape trained on a hospital's own labelled data. And every large language model's feed-forward layers are, structurally, Linear, activation, Linear, repeated many times. The five-line loop you learned here is the same one used to train all of them; what changes is the scale, the data pipeline and the optimiser settings.`,
      },
    ],
    caseStudy: { title: `From notebook to baseline: a card-fraud MLP`, domain: `business`, md: `Imagine a payments company where the risk team wants a neural baseline to sit alongside its gradient-boosted fraud model. The data scientist has 1.2 million card transactions with 28 standardised numeric features, of which about 0.2%, roughly 2,400, are confirmed fraud.

**Version 1** is the script from this lesson almost unchanged: nn.Sequential(nn.Linear(28, 64), nn.ReLU(), nn.Linear(64, 2)), CrossEntropyLoss, SGD with lr 0.1, batch size 256. It reports 99.8% accuracy after one epoch, which is exactly the accuracy of predicting "not fraud" for everything. Accuracy is the wrong metric for a 0.2% positive rate; the team switches to precision and recall at a fixed alert budget, and area under the precision-recall curve. On that view, version 1 catches almost nothing.

**Version 2** changes the loss to match the problem: a single logit with nn.BCEWithLogitsLoss and pos_weight set to the ratio of negatives to positives, about 499, so a missed fraud costs as much in the loss as 499 false alarms. The optimiser becomes Adam with lr 1e-3, and the hidden layers become 128 and 64 units with He initialisation. Training now produces a useful ranking: at an alert budget of 1,000 transactions per day the model catches a meaningful share of fraud, though still fewer than the boosted trees.

Two bugs surface along the way, both from this lesson's pitfall list. Validation scores wobble from run to run until the team notices that the evaluation loop, written in a hurry, lacks model.eval() after dropout was added. And memory use grows steadily during training because the training loop appends loss, not loss.item(), to a history list.

**Version 3** is where the neural model earns its place. The merchant category, a high-cardinality code, is fed through an nn.Embedding layer instead of one-hot columns, and its learned vectors are concatenated with the numeric features before the first Linear layer. The resulting model is not better than the trees on its own, but an average of the two models' scores beats either alone on the held-out month, which is the result that goes to the risk committee.

The architecture never got deep. What mattered was the right loss for an imbalanced problem, the right metric, and the habits that keep a training loop honest.` },
    mistakes: [
      `Putting nn.Softmax before nn.CrossEntropyLoss, or nn.Sigmoid before nn.BCEWithLogitsLoss. Both losses take raw logits and apply the normalisation themselves in a stable way.`,
      `Forgetting optimizer.zero_grad() at the start of each step. Gradients accumulate across steps and the updates grow without bound.`,
      `Feeding float64 numpy arrays or float labels into the model. Use float32 for inputs and int64 (long) class indices for CrossEntropyLoss.`,
      `Evaluating without model.eval() and torch.no_grad(). Dropout and batch normalisation then behave as in training, and memory is wasted on graphs you never use.`,
      `Logging loss instead of loss.item(). Each stored tensor keeps its computation graph alive and memory grows every step.`,
      `Judging an imbalanced classifier by accuracy. Use precision, recall or the precision-recall curve at an operating point that matches the business or clinical budget.`,
    ],
    interview: [
      { q: `What do optimizer.zero_grad(), loss.backward() and optimizer.step() each do, and why that order?`, a: `zero_grad sets every parameter's .grad to zero, because PyTorch accumulates gradients. backward runs reverse-mode autodiff from the scalar loss and writes ∂L/∂θ into each parameter's .grad. step applies the optimiser's update rule using those gradients. Zeroing first prevents mixing in old gradients; backward must precede step or the update uses empty or stale gradients.` },
      { q: `Why does nn.CrossEntropyLoss take logits rather than probabilities?`, a: `It computes log-softmax and the negative log-likelihood together using the log-sum-exp trick, which is numerically stable and gives the clean gradient (softmax − onehot)/N. Applying softmax yourself first loses precision, can produce log(0), and if you also leave it inside the model you apply softmax twice, which weakens the gradients.` },
      { q: `What is the shape of nn.Linear(64, 10).weight, and what does the layer compute?`, a: `The weight is (10, 64): one row per output unit. The bias is (10,). For an input batch of shape (N, 64) the layer computes x Wᵀ + b, producing (N, 10). There are 64·10 + 10 = 650 parameters.` },
      { q: `What is the difference between model.eval() and torch.no_grad()?`, a: `model.eval() changes the behaviour of layers such as dropout (turned off) and batch normalisation (uses running statistics instead of batch statistics). torch.no_grad() disables autograd's graph recording, saving memory and computation. They are independent; for evaluation and inference you normally use both.` },
      { q: `How would you verify that a custom layer's backward pass is correct in PyTorch?`, a: `Use torch.autograd.gradcheck on small double-precision inputs, which compares the analytic gradient with finite differences, or compare against an equivalent composition of built-in operations whose gradients autograd computes. Also test shapes and run a tiny overfitting experiment.` },
    ],
    keyPoints: [
      `PyTorch gives you tensors, autograd, modules and optimisers; the mathematics underneath is exactly the forward pass, backpropagation and update rule from lesson 3.`,
      `Tensors default to float32; set requires_grad=True and call .backward() on a scalar to fill .grad, which accumulates until zeroed.`,
      `nn.Linear(d_in, d_out) stores weight (d_out, d_in) and bias (d_out) and computes x Wᵀ + b; its weight gradient is Gᵀ X.`,
      `The training step is always zero_grad, forward, loss, backward, step.`,
      `CrossEntropyLoss and BCEWithLogitsLoss take raw logits; labels for CrossEntropyLoss are int64 class indices.`,
      `Use model.train() and model.eval() to switch layer behaviour, torch.no_grad() for evaluation, and loss.item() for logging.`,
    ],
    quiz: [
      { q: `w = torch.tensor([3.0], requires_grad=True); L = 2 * w ** 2; L.backward(). What is w.grad?`, options: [`tensor([6.])`, `tensor([12.])`, `tensor([18.])`, `None`], answer: 1, why: `dL/dw = 4w = 12.` },
      { q: `How many parameters are in nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 3))?`, options: [`263`, `283`, `230`, `290`], answer: 1, why: `10·20 + 20 = 220 for the first layer, 20·3 + 3 = 63 for the second, 283 in total. ReLU has none.` },
      { q: `A batch xb has shape (32, 8) and the model's first layer is nn.Linear(8, 16). What is the shape of that layer's output?`, options: [`(16, 32)`, `(32, 16)`, `(8, 16)`, `(32, 8)`], answer: 1, why: `x Wᵀ + b = (32, 8)(8, 16) + (16) = (32, 16).` },
      { q: `Training loss is fine but validation accuracy jumps around between evaluations of the same weights. The model uses dropout. Most likely cause?`, options: [`The learning rate is too low, so the weights drift`, `model.eval() is not called, so dropout stays active`, `torch.no_grad() is missing, so the weights still move`, `The validation set is too large to give a stable score`], answer: 1, why: `With dropout active, each evaluation randomly drops units, so the same weights give different predictions. no_grad affects memory, not predictions.` },
      { q: `Which line correctly prepares labels for nn.CrossEntropyLoss with 4 classes and batch size N?`, options: [`A float tensor of shape (N, 1)`, `A long tensor (N,) with 0 to 3`, `A long tensor (N, 4) of one-hot`, `A float tensor of shape (4,) only`], answer: 1, why: `CrossEntropyLoss expects class indices of dtype long with shape (N,) for this standard use.` },
      { q: `In the numpy mirror, Linear.backward(g) returns g @ weight. What does that value represent?`, options: [`The gradient of the loss with respect to the weight`, `The loss gradient for the layer's input, sent below`, `The updated weight after one gradient descent step`, `The layer's output, passed forward to the next layer`], answer: 1, why: `For Z = X Wᵀ + b, ∂L/∂X = G W with shape (N, d_in). It is what the previous layer needs for its own backward.` },
      { q: `What does optimizer.step() do for torch.optim.SGD without momentum?`, options: [`Computes the gradients of the loss for each parameter`, `Sets all of the gradients back to zero before a batch`, `Updates each p in place: p ← p − lr · p.grad`, `Evaluates the model on the validation data once`], answer: 2, why: `Plain SGD's step is exactly the gradient-descent update. Gradients come from backward; zeroing is zero_grad.` },
    ],
    practice: { type: 'code',
      prompt: `Build the numpy mirror of a PyTorch two-layer classifier, following the mapping table in the lesson.

1. **Linear.forward(x)**: store x and return x @ weight.T + bias (PyTorch convention: weight is (out, in)).
2. **Linear.backward(grad_out)**: **accumulate** weight_grad += grad_outᵀ x and bias_grad += column sums of grad_out, then return grad_out @ weight.
3. **ReLU.forward / backward**: keep the mask x > 0 and multiply the incoming gradient by it.
4. **cross_entropy(logits, y)**: like nn.CrossEntropyLoss, return (mean loss, dlogits) with dlogits = (softmax − onehot) / N. Subtract the row maximum for stability.
5. **SGD.step()**: weight -= lr · weight_grad and bias -= lr · bias_grad for each layer.
6. **train(...)**: the five-line loop each epoch: zero_grad, forward through the model list, loss, backward through reversed(model), step. Append the loss each epoch.

The tests check each piece (including a numerical gradient check and gradient accumulation), then train on the XOR-quadrants data and expect above 93% training accuracy. The initialisation, already written, uses PyTorch's default uniform range.`,
      starter: `import numpy as np

class Linear:  # mirrors torch.nn.Linear(in_features, out_features)
    def __init__(self, in_features, out_features, rng):
        bound = 1.0 / np.sqrt(in_features)            # PyTorch's default init range
        self.weight = rng.uniform(-bound, bound, size=(out_features, in_features))
        self.bias = rng.uniform(-bound, bound, size=out_features)
        self.zero_grad()
    def zero_grad(self):
        self.weight_grad = np.zeros_like(self.weight)
        self.bias_grad = np.zeros_like(self.bias)
    def forward(self, x):
        # TODO: remember x, return x @ W.T + b
        pass
    def backward(self, grad_out):
        # TODO: accumulate weight_grad and bias_grad, return dL/dx
        pass

class ReLU:  # mirrors torch.nn.ReLU()
    def forward(self, x):
        pass
    def backward(self, grad_out):
        pass

def cross_entropy(logits, y):
    # mirrors torch.nn.CrossEntropyLoss(): returns (mean loss, dL/dlogits)
    pass

class SGD:  # mirrors torch.optim.SGD
    def __init__(self, layers, lr):
        self.layers, self.lr = layers, lr
    def zero_grad(self):
        for l in self.layers:
            l.zero_grad()
    def step(self):
        pass

def train(X, y, hidden=32, epochs=300, lr=0.5, seed=0):
    rng = np.random.default_rng(seed)
    model = [Linear(X.shape[1], hidden, rng), ReLU(), Linear(hidden, int(y.max()) + 1, rng)]
    opt = SGD([m for m in model if isinstance(m, Linear)], lr)
    losses = []
    for epoch in range(epochs):
        # TODO: zero_grad, forward, loss, backward (reversed), step, record loss
        pass
    return model, losses
`,
      tests: `import numpy as np
rng = np.random.default_rng(1)
lin = Linear(3, 2, rng)
assert lin.weight.shape == (2, 3) and lin.bias.shape == (2,)
x = rng.normal(size=(4, 3))
out = lin.forward(x)
assert out.shape == (4, 2) and np.allclose(out, x @ lin.weight.T + lin.bias), 'Linear.forward should be x @ W.T + b'
g = rng.normal(size=(4, 2))
gx = lin.backward(g)
assert gx.shape == (4, 3) and np.allclose(gx, g @ lin.weight), 'backward must return dL/dx'
eps = 1e-6
num = np.zeros_like(lin.weight)
for i in range(2):
    for j in range(3):
        old = lin.weight[i, j]
        lin.weight[i, j] = old + eps; up = (lin.forward(x) * g).sum()
        lin.weight[i, j] = old - eps; dn = (lin.forward(x) * g).sum()
        lin.weight[i, j] = old
        num[i, j] = (up - dn) / (2 * eps)
assert np.allclose(lin.weight_grad, num, atol=1e-6), 'weight_grad does not match the numerical gradient'
assert np.allclose(lin.bias_grad, g.sum(axis=0))
lin.forward(x); lin.backward(g)
assert np.allclose(lin.weight_grad, 2 * num, atol=1e-6), 'gradients must accumulate (+=) until zero_grad, like PyTorch'
r = ReLU()
assert np.allclose(r.forward(np.array([[-1.0, 2.0]])), [[0.0, 2.0]])
assert np.allclose(r.backward(np.array([[5.0, 5.0]])), [[0.0, 5.0]])
loss, d = cross_entropy(np.zeros((5, 4)), np.array([0, 1, 2, 3, 0]))
assert abs(loss - np.log(4)) < 1e-9, 'uniform logits over 4 classes give loss log(4)'
assert d.shape == (5, 4) and np.allclose(d.sum(axis=1), 0) and abs(d[0, 0] - (0.25 - 1) / 5) < 1e-12, 'dlogits = (softmax - onehot) / n'
loss, _ = cross_entropy(np.array([[1000.0, 0.0]]), np.array([0]))
assert np.isfinite(loss) and loss < 1e-6, 'subtract the row max before exp'
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(400, 2))
y = (X[:, 0] * X[:, 1] > 0).astype(int)
model, losses = train(X, y)
assert len(losses) == 300 and losses[-1] < 0.3 * losses[0], (losses[0], losses[-1])
out = X
for m in model: out = m.forward(out)
acc = (out.argmax(axis=1) == y).mean()
assert acc > 0.93, f'training accuracy {acc:.3f} too low'
print('All tests passed!')
` },
    reading: [
      { title: `PyTorch documentation: Learn the Basics and the torch.nn / torch.optim reference`, by: `The PyTorch project`, note: `The official tutorials on tensors, autograd, building models and the optimisation loop, plus exact layer and loss definitions.` },
      { title: `Deep Learning with PyTorch`, by: `Eli Stevens, Luca Antiga and Thomas Viehmann (Manning, 2020)`, note: `A practical book-length treatment of tensors, autograd, modules and real training pipelines.` },
      { title: `Automatic differentiation in PyTorch`, by: `Adam Paszke and colleagues (NIPS Autodiff Workshop, 2017)`, note: `How PyTorch's tape-based reverse-mode autograd records and replays operations.` },
      { title: `Adam: A Method for Stochastic Optimization`, by: `Diederik Kingma and Jimmy Ba (ICLR, 2015; arXiv 2014)`, note: `The optimiser most PyTorch scripts default to, with its update rule and bias correction.` },
    ],
  },
};
