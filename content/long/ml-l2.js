export default {
  'ml-2-1': {
    minutes: 50,
    objectives: [
      'Explain why a linear model needs the sigmoid to output probabilities, and compute it by hand',
      'Derive the log-loss from the Bernoulli likelihood and compute its gradient for one example',
      'Read a logistic regression coefficient as a change in log-odds and an odds ratio',
      'Locate the decision boundary of a fitted model and extend the model to more than two classes',
      'Implement logistic regression with gradient descent in numpy and check it against scikit-learn',
    ],
    prerequisites: ['ml-1-2', 'ml-1-5'],
    visual: 'threshold', visualAt: 6,
    sections: [
      { h: 'From a score to a probability', md: `A clinic wants to estimate, from the size of a breast lesion on an ultrasound scan, the probability that a biopsy will come back malignant. You already know linear regression, so the first idea is to fit a line: probability = w × size + b. It fails quickly. A line has no upper or lower limit, so for a very large lesion it predicts a probability of 1.4, and for a tiny one it predicts minus 0.2. Neither means anything.

What you want is a function that takes the linear score, which can be any real number, and squeezes it into the interval from 0 to 1 while keeping the order: a larger score must always mean a larger probability. **Logistic regression** does exactly this. It keeps the linear part from the previous level,

z = w · x + b,

and passes the score z through the **sigmoid** (also called the logistic function):

σ(z) = 1 / (1 + e^(−z)).

Read it symbol by symbol. z is the score. e is Euler's number, about 2.718. When z is large and positive, e^(−z) is close to zero, so σ(z) is close to 1. When z is large and negative, e^(−z) is huge, so σ(z) is close to 0. When z = 0, e^0 = 1 and σ(0) = 1/2. The curve is S-shaped and symmetric: σ(−z) = 1 − σ(z).

The name is unfortunate. Logistic regression is a **classification** model. It is called regression because it regresses the log-odds of the outcome on the features, which the next sections make precise.

The output σ(z) is read as P(y = 1 | x), the probability that the example belongs to the positive class given its features. To turn the probability into a yes/no decision you pick a threshold, by default 0.5. Because σ(z) ≥ 0.5 exactly when z ≥ 0, the default rule is simply "predict 1 when the linear score is positive".`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><path d="M60 260H610M60 260V30" /><path d="M60 40H600" stroke-dasharray="3 4" opacity="0.5"/><path d="M60 150H600" stroke-dasharray="3 4" opacity="0.5"/><path d="M330 30V260" stroke-dasharray="3 4" opacity="0.5"/><path d="M60.0 259.5 L71.2 259.3 L82.5 259.1 L93.8 258.9 L105.0 258.5 L116.2 258.1 L127.5 257.6 L138.8 256.9 L150.0 256.0 L161.2 254.9 L172.5 253.6 L183.8 251.8 L195.0 249.6 L206.2 246.8 L217.5 243.3 L228.8 239.0 L240.0 233.8 L251.2 227.4 L262.5 219.9 L273.8 211.0 L285.0 200.8 L296.2 189.4 L307.5 176.9 L318.8 163.7 L330.0 150.0 L341.2 136.3 L352.5 123.1 L363.8 110.6 L375.0 99.2 L386.2 89.0 L397.5 80.1 L408.8 72.6 L420.0 66.2 L431.2 61.0 L442.5 56.7 L453.8 53.2 L465.0 50.4 L476.2 48.2 L487.5 46.4 L498.8 45.1 L510.0 44.0 L521.2 43.1 L532.5 42.4 L543.8 41.9 L555.0 41.5 L566.2 41.1 L577.5 40.9 L588.8 40.7 L600.0 40.5" stroke="var(--fig-accent)" stroke-width="3"/><circle cx="285" cy="200.8" r="5" fill="var(--fig-accent-2)" stroke="none"/><circle cx="420" cy="66.2" r="5" fill="var(--fig-accent-2)" stroke="none"/><text x="292" y="215" fill="currentColor" stroke="none">z = −1, p = 0.27</text><text x="428" y="84" fill="currentColor" stroke="none">z = 2, p = 0.88</text><text x="40" y="44" fill="currentColor" stroke="none">1</text><text x="28" y="154" fill="currentColor" stroke="none">0.5</text><text x="40" y="264" fill="currentColor" stroke="none">0</text><text x="56" y="280" fill="currentColor" stroke="none">−6</text><text x="324" y="280" fill="currentColor" stroke="none">0</text><text x="592" y="280" fill="currentColor" stroke="none">6</text><text x="420" y="296" fill="currentColor" stroke="none">score z = w·x + b</text><text x="66" y="24" fill="currentColor" stroke="none">σ(z) = P(y = 1 | x)</text><text x="340" y="250" fill="currentColor" stroke="none">decision boundary: z = 0</text></svg>', caption: 'The sigmoid maps any score to a probability between 0 and 1. The two marked points are the lesion sizes 2 cm and 4 cm from the worked example. The default decision boundary sits where z = 0 and the probability is 0.5.' },
        check: { q: 'A fitted model gives a patient the score z = 0. What probability does it assign, and what does the default rule predict?', options: ['0, predict negative', '0.5, and with the rule "predict 1 when p ≥ 0.5" it predicts positive', '1, predict positive', 'It depends on the number of features'], answer: 1, why: 'σ(0) = 1/(1 + e^0) = 1/2. The score z = 0 lies exactly on the decision boundary; with the usual "≥ 0.5" convention it is labelled positive, but it is the point of maximum uncertainty.' } },

      { h: 'A worked example with small numbers', md: `Take one feature, x = lesion size in centimetres, and suppose a model has been fitted with w = 1.5 and b = −4. Compute the predicted probability for two patients.

**Patient A, x = 2 cm.** z = 1.5 × 2 − 4 = −1. Then e^(−z) = e^1 = 2.718, so p = 1 / (1 + 2.718) = 0.269.

**Patient B, x = 4 cm.** z = 1.5 × 4 − 4 = 2. Then e^(−2) = 0.1353, so p = 1 / 1.1353 = 0.881.

**The decision boundary.** The model switches from "benign" to "malignant" where z = 0, that is 1.5x − 4 = 0, so x = 4 / 1.5 = 2.67 cm. With one feature the boundary is a single point; with two features it is a line; with d features it is a flat (d − 1)-dimensional hyperplane. That is the sense in which logistic regression is a **linear classifier**: the probabilities follow an S-curve, but the surface that separates the two predicted classes is flat.

**Odds and log-odds.** The odds of an event with probability p are p / (1 − p). For patient B the odds are 0.881 / 0.119 = 7.39, which is e^2. That is not a coincidence. Rearranging the sigmoid gives

log( p / (1 − p) ) = z = w · x + b.

The left side is the **log-odds**, or **logit**. So logistic regression is a linear model for the log-odds. Each extra centimetre adds w = 1.5 to the log-odds, which multiplies the odds by e^1.5 = 4.48. That multiplier is the **odds ratio**, the number epidemiologists report.

Notice what the odds ratio does not say. Going from 2 cm to 3 cm moves the probability from 0.269 to σ(0.5) = 0.622, a jump of 0.35. Going from 4 cm to 5 cm moves it from 0.881 to σ(3.5) = 0.971, a jump of only 0.09. The effect on the odds is constant; the effect on the probability depends on where you start.`,
        check: { q: 'In a churn model a coefficient for "support calls last month" is 0.7. What does this mean, holding other features fixed?', options: ['Each extra call adds 0.7 to the churn probability', 'Each extra call multiplies the odds of churn by about 2.01', 'Each extra call adds 70% to the churn probability', 'The feature explains 70% of the variance'], answer: 1, why: 'Coefficients live on the log-odds scale. One more call adds 0.7 to the log-odds, so the odds are multiplied by e^0.7 ≈ 2.01. The change in probability depends on the starting point.' } },

      { h: 'Log-loss: the right way to score probabilities', md: `To fit w and b you need a loss. Squared error is the wrong choice here for two reasons: combined with the sigmoid it produces a non-convex surface with flat regions where gradient descent stalls, and it does not punish confident mistakes strongly enough.

Start from probability instead. Each label y is 0 or 1, and the model says P(y = 1) = p. The probability the model assigns to the label that actually occurred can be written in one expression: p^y × (1 − p)^(1 − y). When y = 1 this is p; when y = 0 it is 1 − p. Assuming the examples are independent, the likelihood of the whole dataset is the product of these terms. Products of many small numbers underflow, so take the logarithm, flip the sign so that smaller is better, and average over the n examples. The result is the **log-loss**, also called **binary cross-entropy**:

L(w, b) = −(1/n) Σᵢ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ].

Symbol by symbol: n is the number of training examples; yᵢ is the true label of example i; pᵢ = σ(w · xᵢ + b) is the predicted probability; log is the natural logarithm. For each example only one of the two terms is active.

Back to the lesion example, where both patients turned out to be malignant (y = 1):

- Patient B, p = 0.881: loss = −log(0.881) = 0.127. Confident and right, small penalty.
- Patient A, p = 0.269: loss = −log(0.269) = 1.313. Wrong side of the boundary, ten times the penalty.

If patient B had been benign (y = 0), the loss would have been −log(1 − 0.881) = −log(0.119) = 2.127. As a confident prediction approaches certainty on the wrong side, the loss goes to infinity, so confident mistakes are punished very hard. A separate property: log-loss is a **proper scoring rule**, meaning the expected loss is minimised by reporting the true probability, so the model is rewarded for honesty rather than for bold guesses. (Squared error on probabilities, the Brier score, is also proper, and it is bounded.) It is also why log-loss is the standard metric for probability forecasts in credit risk and clinical prediction.

Two practical notes. First, log(0) is minus infinity, so implementations clip p to the range [ε, 1 − ε] with ε around 1e−15. Second, for logistic regression the log-loss is **convex** in w and b: there is one bowl, no local minima, and any sensible optimiser finds the same answer.`,
        check: { q: 'Two models predict p = 0.99 for a patient who is actually healthy (y = 0). Model A uses squared error, model B log-loss. Which statement is true?', options: ['Both losses are about 1', 'Squared error is (0.99)² ≈ 0.98, log-loss is −log(0.01) ≈ 4.6, so log-loss punishes the confident mistake far harder', 'Log-loss is undefined for this case', 'Squared error is larger'], answer: 1, why: 'Squared error is capped at 1 for probabilities, while log-loss grows without bound as a wrong prediction becomes more confident: −log(0.01) = 4.61.' } },

      { h: 'The gradient, and fitting by gradient descent', md: `There is no closed-form solution for logistic regression, unlike the normal equation for linear regression. You minimise the log-loss iteratively. The gradient is surprisingly clean. For one example, the derivative of the loss with respect to the score z is just

∂ℓ / ∂z = p − y,

the prediction error. By the chain rule, since z = w · x + b, the derivatives with respect to the parameters are

∂ℓ / ∂wⱼ = (p − y) × xⱼ   and   ∂ℓ / ∂b = p − y.

Averaged over the dataset, the gradient vector is (1/n) Xᵀ(p − y) for the weights and the mean of (p − y) for the bias, where X is the n × d feature matrix and p and y are the vectors of predictions and labels. This is the same form as linear regression's gradient, with the sigmoid prediction replacing the linear one.

**One step by hand.** Patient A: x = 2, y = 1, current w = 1.5, b = −4, so p = 0.2689. The error is p − y = −0.7311. The gradients are ∂ℓ/∂w = −0.7311 × 2 = −1.4622 and ∂ℓ/∂b = −0.7311. With learning rate η = 0.1, gradient descent updates

w ← 1.5 − 0.1 × (−1.4622) = 1.6462,
b ← −4 − 0.1 × (−0.7311) = −3.9269.

Both moves increase z for this patient, pushing its probability up toward the true label. The size of the push is proportional to how wrong the model was.

**What scikit-learn actually does.** LogisticRegression does not use plain gradient descent. Its default solver, lbfgs, is a quasi-Newton method that uses curvature information and converges in tens of iterations rather than thousands. It also applies **L2 regularisation by default**, controlled by C, the inverse of the regularisation strength (C = 1.0 unless you change it). The next lesson but one covers regularisation properly; for now, know that the coefficients you get from scikit-learn are slightly shrunk toward zero, and that setting C very large switches the effect off.

**Separable data.** If a feature perfectly separates the classes, the unregularised log-loss keeps decreasing as w grows: the optimum is at infinity. Without regularisation the solver runs until its iteration limit and reports enormous coefficients. Regularisation is the standard remedy and one reason it is on by default.`,
        check: { q: 'For an example with y = 0, the model currently predicts p = 0.9. Which way does one gradient step move the bias b?', options: ['Up, by η × 0.9', 'Down, by η × 0.9', 'It does not change because y = 0', 'Up, by η × 0.1'], answer: 1, why: '∂ℓ/∂b = p − y = 0.9. Gradient descent subtracts η × 0.9, which lowers the score and moves p toward the true label 0.' } },

      { h: 'More than two classes', md: `Many problems have K > 2 classes: a triage model assigns each patient to one of five urgency levels, a support system routes a ticket to one of eight teams. Logistic regression extends in two standard ways.

**One-vs-rest (OvR).** Fit K separate binary models, each "class k versus everything else", and predict the class with the highest score. Simple and parallel, but the K probabilities do not sum to one and each model sees an imbalanced problem.

**Multinomial (softmax) regression.** Give each class its own weight vector wₖ and bias bₖ, compute K scores zₖ = wₖ · x + bₖ, and turn them into probabilities with the **softmax**:

P(y = k | x) = e^(zₖ) / Σⱼ e^(zⱼ).

Each exponential is positive and the denominator is their sum, so the outputs are positive and add to one. With scores (2, 1, 0), the exponentials are 7.389, 2.718 and 1.000, their sum is 11.107, and the probabilities are 0.665, 0.245 and 0.090. The loss is the multi-class cross-entropy, −log of the probability given to the true class. With K = 2, softmax reduces to the sigmoid of the difference of the two scores, so binary logistic regression is a special case.

In current versions of scikit-learn, LogisticRegression with the lbfgs solver fits the multinomial model automatically when y has more than two classes. Softmax is also exactly the last layer of most neural-network classifiers, so everything here carries over to deep learning.`,
        check: { q: 'Softmax scores are (3, 3, 3). What are the class probabilities?', options: ['(1, 1, 1)', '(1/3, 1/3, 1/3)', '(0.95, 0.05, 0)', 'Undefined'], answer: 1, why: 'Equal scores give equal exponentials, so each class gets e³ / (3e³) = 1/3. Softmax only cares about differences between scores.' } },

      { h: 'Logistic regression in code', md: `The same model twice: by hand with numpy, then with scikit-learn on standardised features.

~~~python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss

rng = np.random.default_rng(0)
n = 400
X = rng.normal(size=(n, 2))
true_z = 1.5 * X[:, 0] - 2.0 * X[:, 1] + 0.5
y = (rng.random(n) < 1 / (1 + np.exp(-true_z))).astype(int)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

w, b = np.zeros(2), 0.0
for _ in range(2000):                       # batch gradient descent
    p = sigmoid(X @ w + b)
    w -= 0.5 * X.T @ (p - y) / n
    b -= 0.5 * (p - y).mean()
print(w, b)                                  # about [1.64, -1.96] 0.75

sk = LogisticRegression(C=1e6).fit(X, y)     # C huge: effectively unregularised
print(sk.coef_, sk.intercept_)               # the same numbers to 3 decimals

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X, y)
proba = model.predict_proba(X)[:, 1]         # column 1 is P(y = 1)
print(log_loss(y, proba))
~~~

Three habits to copy. Use predict_proba, not predict, whenever a downstream decision depends on cost; predict silently applies the 0.5 threshold. Scale features before fitting a regularised model, because the penalty treats all coefficients alike and a feature measured in thousands gets a tiny coefficient that is barely penalised, while one measured in fractions gets a large one that is penalised hard. And keep the scaler inside a Pipeline so it is refitted on each training fold, a point the next lesson treats in depth.

The recovered weights (1.64, −1.96) are close to the true (1.5, −2.0) but not equal: 400 noisy labels carry limited information. Standard errors and confidence intervals for the coefficients are available in the statsmodels library (its Logit model), which is what you would use for an inferential analysis in a medical paper.`},

      { h: 'Calibration, imbalance and other pitfalls', md: `**Probabilities are only as good as their calibration.** A model is **calibrated** if, among all the cases it scores at 0.3, about 30% are positive. Unregularised logistic regression fitted on a representative sample tends to be reasonably calibrated, because it directly maximises likelihood. But it stops being calibrated when the training sample's class balance differs from the deployment population, for instance after you undersample negatives. Check with a reliability diagram (sklearn.calibration.calibration_curve) on held-out data, and recalibrate if needed.

**Class imbalance.** With 2% positives, the fitted probabilities are mostly small, and the 0.5 threshold may flag almost nobody. That is not a bug: the model is honestly saying that few cases are likely. The fix is to choose the threshold from costs, as you did in the evaluation lesson, not to force the model. The option class_weight='balanced' reweights the loss so that each class contributes equally; it often improves recall at 0.5 but destroys calibration, so use it knowingly.

**Linearity in the log-odds.** The model assumes each feature shifts the log-odds by a fixed amount per unit. Age often has a U-shaped effect on risk, and income has diminishing effects. Add transformed features (log income, age squared, splines via SplineTransformer) or interaction terms when domain knowledge says so.

**Correlated features.** When two features carry the same information, their coefficients become unstable and can take opposite signs. The predictions stay fine; the interpretation does not. Regularisation helps, and so does removing redundant features before interpreting.

**Coefficients are not causal.** A positive coefficient for "prescribed drug X" in a mortality model may simply mean sicker patients get drug X. Logistic regression describes associations in the data it was fitted on.`,
        check: { q: 'You train a fraud model on a sample where you kept all 1,000 frauds but only 9,000 of 990,000 legitimate payments. The model predicts p = 0.4 for a payment. What is the main issue?', options: ['None, 0.4 is the fraud probability', 'The probability is inflated: the training prevalence (10%) is far above the real one (0.1%), so the model is not calibrated for production', 'Logistic regression cannot handle imbalanced data', 'The threshold must be 0.5'], answer: 1, why: 'Undersampling shifts the intercept. The model learned a world where 10% of payments are fraud. Its probabilities must be corrected (or recalibrated on representative data) before they are read as real risks.' } },

      { h: 'Where logistic regression is used', md: `Logistic regression is decades old and still one of the most deployed models in the world, because it is fast, stable, easy to audit and produces calibrated probabilities with little effort.

**Medicine.** Many clinical risk scores are logistic regressions, sometimes rounded into integer points so a clinician can add them up at the bedside. Clinical prediction papers often report odds ratios with confidence intervals, and reporting guidelines such as TRIPOD ask authors to describe the full model, which a logistic regression makes easy. When a more flexible model is proposed, logistic regression is the baseline it has to beat.

**Credit and insurance.** Traditional credit scorecards are logistic regressions on binned features, partly because regulators and customers can be told which factors lowered a score. The log-odds scale turns naturally into points.

**Marketing and product.** Propensity models (who will buy, who will churn, who will click) are often logistic regressions in production even when a gradient-boosted model wins offline, because the gain is small and the simpler model is cheaper to monitor and explain. Logistic regression is also the standard model for estimating propensity scores in observational causal studies.

**As a component.** A logistic regression on top of other models' outputs is the usual way to calibrate them (Platt scaling) and a common meta-learner in stacking. A linear model on top of learned embeddings is how you probe what a neural network has learned.

The rule of thumb: start with logistic regression on well-engineered features. If a more complex model does not beat it by a margin that matters for the decision, ship the logistic regression.`},
    ],
    caseStudy: { title: 'A sepsis early-warning score in a hospital ward', domain: 'medicine', md: `*The figures in this case are illustrative, not from a published study.*

A hospital's data team is asked to flag ward patients at risk of developing sepsis in the next 12 hours, so that a rapid-response nurse can review them. They build a dataset of 40,000 patient-shifts with six features recorded at the start of each shift: heart rate, respiratory rate, temperature, systolic blood pressure, white cell count and lactate. 800 shifts (2%) were followed by a sepsis diagnosis.

They fit a logistic regression with standardised features and the default L2 penalty, using five-fold cross-validation grouped by patient so that the same person never appears in both training and validation folds. The cross-validated log-loss is 0.071, against 0.098 for a model that predicts 2% for everyone. The coefficient for lactate is 0.62 per standard deviation, an odds ratio of e^0.62 = 1.86: a patient one standard deviation higher on lactate has 86% higher odds of sepsis, holding the other vitals fixed.

The default 0.5 threshold flags only 31 shifts in the validation data, catching 25 of the 800 cases. The team does not change the model. They meet the clinical lead, who says the response team can review about 40 patients per day across the wards, roughly 5% of shifts. Choosing the threshold that flags the top 5% (p ≥ 0.07 in this data) catches 440 of 800 cases, a sensitivity of 55%, with a positive predictive value of 440 / 2,000 = 22%: about one in five reviews finds a patient who goes on to develop sepsis.

A reliability diagram shows that predicted probabilities between 0.05 and 0.10 correspond to an observed rate of 7.6%, so the model is well calibrated where it matters. That lets the nurses see an honest number, "estimated 8% risk", rather than an opaque flag.

Before deployment the team checks two things that logistic regression makes easy. The signs of all six coefficients agree with physiology (higher lactate, faster breathing and lower blood pressure raise risk), which reassures clinicians. And because the model is six coefficients and an intercept, it can be implemented directly in the electronic health record without a separate model server. A gradient-boosted model tried later improved the cross-validated log-loss only from 0.071 to 0.069, not enough to justify a harder-to-audit system.` },
    mistakes: [
      'Using predict() and its hidden 0.5 threshold for a decision that has asymmetric costs. Use predict_proba() and choose the threshold from the costs or capacity.',
      'Reading a coefficient as a change in probability. It is a change in log-odds; exponentiate it for an odds ratio and remember the probability effect depends on the baseline.',
      'Fitting a regularised logistic regression on unscaled features, so the penalty hits features unevenly. Put StandardScaler before the model in a Pipeline.',
      'Rebalancing classes (undersampling or class_weight) and then treating the outputs as real probabilities. Recalibrate on data with the real prevalence.',
      'Interpreting coefficients causally, or interpreting them at all when features are strongly correlated.',
      'Ignoring convergence warnings. They usually mean unscaled features or perfectly separable data; scale the features or strengthen regularisation.',
    ],
    interview: [
      { q: 'Why does logistic regression use log-loss instead of mean squared error?', a: 'Log-loss is the negative log-likelihood of a Bernoulli model, so minimising it is maximum likelihood estimation. With the sigmoid it gives a convex objective with a simple gradient, (p − y)x. MSE through a sigmoid is non-convex, has flat regions where gradients vanish, and penalises confident wrong answers only up to 1, whereas log-loss grows without bound. Log-loss is also a proper scoring rule, so it rewards calibrated probabilities.' },
      { q: 'Is logistic regression a linear model? Its output is an S-curve.', a: 'Yes. It is linear in the log-odds: log(p/(1−p)) = w·x + b. The decision boundary, where w·x + b equals a constant, is a hyperplane. The sigmoid only maps the linear score to a probability. To get non-linear boundaries you add non-linear features such as polynomials, splines or interactions.' },
      { q: 'A coefficient in your model is 0.4 for "age in decades". Explain it to a doctor.', a: 'Each additional decade of age, holding the other factors in the model fixed, multiplies the odds of the outcome by e^0.4 ≈ 1.49, about 49% higher odds. It is an association in this dataset, not proof that age causes the outcome, and the change in actual risk is larger for patients whose baseline risk is moderate than for those whose risk is very low or very high.' },
      { q: 'What happens if the training data are perfectly separable?', a: 'The unregularised maximum-likelihood estimate does not exist: increasing the weights always lowers the loss, so they diverge. Solvers hit their iteration limit and return huge, unstable coefficients with overconfident probabilities. L2 regularisation fixes this by adding a penalty that grows with the weights, giving a finite unique solution.' },
      { q: 'How would you handle a problem with five classes?', a: 'Use multinomial (softmax) logistic regression: one weight vector per class, softmax over the five scores, and cross-entropy loss. scikit-learn does this automatically for multi-class targets with the lbfgs solver. One-vs-rest is an alternative that trains five binary models; it is simple but its probabilities do not sum to one.' },
    ],
    keyPoints: [
      'Logistic regression computes a linear score z = w·x + b and maps it to a probability with σ(z) = 1/(1 + e^(−z)).',
      'It is linear in the log-odds; a coefficient is the change in log-odds per unit, and e^w is the odds ratio.',
      'The decision boundary is the hyperplane where z equals the threshold score (z = 0 for p = 0.5).',
      'Log-loss is the negative Bernoulli log-likelihood; it is convex, a proper scoring rule, and its gradient is (p − y)x.',
      'Softmax generalises the sigmoid to K classes; with K = 2 it reduces to binary logistic regression.',
      'scikit-learn regularises by default (C = 1.0), so scale features and treat C as a hyperparameter.',
      'Choose thresholds from costs or capacity, and check calibration on data with the real prevalence.',
    ],
    quiz: [
      { q: 'A model has w = 2 and b = −6 for one feature. Where is the decision boundary at threshold 0.5?', options: ['x = 2', 'x = 3', 'x = −3', 'x = 6'], answer: 1, why: 'The boundary is where z = 2x − 6 = 0, so x = 3.' },
      { q: 'For the same model, what probability does x = 4 receive?', options: ['0.50', '0.73', '0.88', '0.98'], answer: 2, why: 'z = 2 × 4 − 6 = 2, and σ(2) = 1/(1 + e^(−2)) = 0.881.' },
      { q: 'Which statement about log-loss is correct?', options: ['It is bounded above by 1', 'Predicting p = 0.5 for every example gives a loss of log 2 ≈ 0.693 regardless of the labels', 'It is minimised by always predicting the majority class with probability 1', 'It cannot be used for more than two classes'], answer: 1, why: 'With p = 0.5 each example contributes −log 0.5 = 0.693. A loss above 0.693 on balanced data means the model is worse than a coin. Log-loss is unbounded and extends to K classes as cross-entropy.' },
      { q: 'You double every value of a feature (for example, switching from metres to half-metres). In an unregularised logistic regression, what happens to its coefficient?', options: ['It doubles', 'It halves', 'It stays the same', 'It changes sign'], answer: 1, why: 'The model depends on w·x. If x doubles, w must halve to give the same scores and the same fit. This scale dependence is why regularised models need standardised features.' },
      { q: 'Why does the gradient (p − y)x make intuitive sense?', options: ['It is always positive', 'It is zero when the model is perfectly right, large when it is confidently wrong, and scaled by the feature value that contributed to the score', 'It ignores the label', 'It only updates the bias'], answer: 1, why: 'The error p − y measures how wrong the prediction is, and multiplying by xⱼ assigns blame to each weight in proportion to how much its feature contributed.' },
      { q: 'A credit model trained with class_weight="balanced" outputs p = 0.6 for an applicant. The true default rate in the population is 3%. What should you conclude?', options: ['The applicant has a 60% chance of default', 'The score ranks the applicant as risky, but 0.6 is not a calibrated default probability', 'The model is broken', 'class_weight has no effect on probabilities'], answer: 1, why: 'Balanced weights make the model act as if both classes were equally common, which inflates probabilities for the minority class. The ranking can still be useful; the number needs recalibration.' },
      { q: 'Softmax scores for three classes are (1, 1, 1 + ln 2). What is the probability of the third class?', options: ['1/3', '1/2', '2/3', '1/4'], answer: 1, why: 'The exponentials are e, e and 2e, summing to 4e. The third class gets 2e / 4e = 1/2.' },
    ],
    practice: { type: 'code',
      prompt: `Implement logistic regression from scratch with numpy, then check it against scikit-learn.

1. **sigmoid(z)**: return 1 / (1 + e^(−z)) elementwise for a numpy array or scalar.
2. **log_loss(y, p)**: the mean binary cross-entropy. Clip p to [1e-15, 1 − 1e-15] first.
3. **gradient(X, y, w, b)**: return (dw, db), the gradient of the mean log-loss: dw = Xᵀ(p − y) / n and db = mean(p − y), where p = sigmoid(X @ w + b).
4. **fit(X, y, lr=0.5, epochs=2000)**: start from w = zeros, b = 0 and run batch gradient descent using your gradient. Return (w, b).

The tests reproduce the worked example (x = 2, y = 1, w = 1.5, b = −4 gives dw = −1.4622, db = −0.7311) and compare your fitted weights with an essentially unregularised LogisticRegression on synthetic data.`,
      starter: `import numpy as np

def sigmoid(z):
    pass

def log_loss(y, p):
    pass

def gradient(X, y, w, b):
    pass

def fit(X, y, lr=0.5, epochs=2000):
    pass
`,
      tests: `import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss as sk_log_loss
assert abs(sigmoid(0) - 0.5) < 1e-12
assert abs(sigmoid(2) - 0.8807970779778823) < 1e-9
assert np.allclose(sigmoid(np.array([-1.0, 0.0, 1.0])) + sigmoid(np.array([1.0, 0.0, -1.0])), 1.0)
yy = np.array([1, 0, 1, 1]); pp = np.array([0.9, 0.2, 0.6, 0.99])
assert abs(log_loss(yy, pp) - sk_log_loss(yy, pp)) < 1e-9
assert np.isfinite(log_loss(np.array([1, 0]), np.array([0.0, 1.0])))
dw, db = gradient(np.array([[2.0]]), np.array([1]), np.array([1.5]), -4.0)
assert abs(dw[0] + 1.4621171572600098) < 1e-6 and abs(db + 0.7310585786300049) < 1e-6
rng = np.random.default_rng(0); n = 400
X = rng.normal(size=(n, 2)); z = 1.5 * X[:, 0] - 2 * X[:, 1] + 0.5
y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
w, b = fit(X, y)
sk = LogisticRegression(C=1e6, max_iter=1000).fit(X, y)
assert np.allclose(w, sk.coef_[0], atol=0.02), (w, sk.coef_)
assert abs(b - sk.intercept_[0]) < 0.02
assert ((sigmoid(X @ w + b) >= 0.5) == y).mean() > 0.78
print('All tests passed!')
`,
    },
    reading: [
      { title: 'An Introduction to Statistical Learning (chapter 4, Classification)', by: 'James, Witten, Hastie, Tibshirani', note: 'The clearest textbook treatment of logistic regression, odds and multinomial extensions, with applied examples.' },
      { title: 'Pattern Recognition and Machine Learning (section 4.3)', by: 'Christopher M. Bishop', note: 'Derives the log-loss gradient and the softmax model from probabilistic first principles.' },
      { title: 'scikit-learn User Guide: Logistic regression and Probability calibration', by: 'scikit-learn developers', note: 'Solvers, the meaning of C, multi-class handling and calibration curves in the library you will use.' },
    ],
  },
  'ml-2-2': {
    minutes: 50,
    objectives: [
      'Choose a scaling method for a feature and compute standardisation and min-max scaling by hand',
      'Encode categorical variables with one-hot and smoothed target encoding, and know when each is appropriate',
      'Impute missing values in a way that preserves the information that a value was missing',
      'Recognise the main forms of data leakage and show numerically how leakage inflates a validation score',
      'Build a leakage-safe scikit-learn Pipeline with a ColumnTransformer and evaluate it with cross-validation',
    ],
    prerequisites: ['ml-1-5', 'ml-2-1'],
    sections: [
      { h: 'Why models need prepared features', md: `A model sees only numbers. Before any learning can happen, every column in your table has to become one or more numeric columns that a particular algorithm can use well. That translation is **feature engineering and preprocessing**, and on tabular data it usually moves the final score more than the choice of algorithm does.

It helps to separate three jobs that often get mixed together:

1. **Representation**: turning raw values into numbers at all. A column containing "north", "south", "east" has to be encoded. A timestamp has to become hour of day, day of week or days since an event.
2. **Conditioning**: making the numbers suit the algorithm. Gradient-based and distance-based models care about scale; tree models do not. Missing values must be filled in or flagged for most estimators.
3. **Feature creation**: adding information the raw columns hide. Weight and height are both weakly predictive of diabetes; body-mass index, weight divided by height squared, is much more so. A model could in principle discover the ratio, but a linear model cannot, and every model learns faster when you hand it the right quantity.

Which of these steps you need depends on the model. Here is the rough map you should carry in your head:

- **Linear and logistic regression, SVMs, k-NN, neural networks, PCA, k-means**: need scaled numeric features, encoded categoricals, no missing values.
- **Decision trees, random forests, gradient boosting**: unaffected by monotone rescaling, so scaling is unnecessary. Recent scikit-learn versions let trees and HistGradientBoosting handle missing values natively, and HistGradientBoosting can treat categoricals directly.

The rest of the lesson is about doing these steps correctly, and above all about doing them without leaking information from data the model is not supposed to see.` },

      { h: 'Scaling numeric features, by hand', md: `Take four patients' ages: 10, 20, 30, 40.

**Standardisation** (z-scoring) subtracts the mean μ and divides by the standard deviation σ:

z = (x − μ) / σ.

Here μ = 25. The deviations are −15, −5, 5, 15; their squares are 225, 25, 25, 225, which sum to 500. Dividing by n = 4 gives a variance of 125, so σ = √125 = 11.18. (scikit-learn's StandardScaler divides by n, not n − 1.) The standardised values are −15 / 11.18 = −1.342, −0.447, 0.447 and 1.342. The result has mean 0 and standard deviation 1.

**Min-max scaling** maps the observed range onto [0, 1]:

x' = (x − min) / (max − min).

With min 10 and max 40 the values become 0, 0.333, 0.667 and 1.

**Robust scaling** uses the median and the interquartile range instead of the mean and standard deviation, so a single extreme value cannot squash everything else. If one patient's recorded age were a data-entry error of 400, min-max scaling would push the other four into the interval [0, 0.08], and standardisation would also be dominated by the outlier. RobustScaler is barely affected.

**Log transforms** are not scaling but often belong here. Income, transaction amounts, lab values such as CRP and many counts are right-skewed: most values are small, a few are enormous. Taking log(1 + x) compresses the long tail so that a linear model sees a roughly symmetric feature and a doubling of income has the same effect whether it is from 20,000 to 40,000 or from 200,000 to 400,000.

Which to use: standardisation is the default for linear models, SVMs and neural networks. Min-max is common for image pixels and for features that must stay non-negative. Robust scaling suits features with outliers you cannot remove. And scaling is pointless for tree-based models, which split on thresholds and are unaffected by any monotone transformation of a feature.

The essential rule: μ, σ, min, max, medians and quantiles are **parameters learned from data**. Compute them on the training data only, and apply the same numbers to validation, test and production data. A production system that standardises each incoming batch by its own mean has quietly changed the model.`,
        check: { q: 'You standardise a feature using the training mean 50 and standard deviation 10. A test example has value 65. What value does the model see?', options: ['0.65', '1.5', '15', 'It depends on the test set mean'], answer: 1, why: 'z = (65 − 50) / 10 = 1.5. The test example is transformed with the parameters learned on the training data, never with test-set statistics.' } },

      { h: 'Encoding categorical variables', md: `**One-hot encoding** creates one binary column per category. A region column with values north, south, east, west becomes four columns, and each row has a single 1. It assumes no order and adds no false structure, which is why it is the default for linear models. Two details matter in practice.

- **Unseen categories.** A new region appears in production. OneHotEncoder(handle_unknown='ignore') encodes it as all zeros instead of crashing, which for a linear model means "use the intercept". Set it deliberately.
- **The dummy trap.** The four columns always sum to 1, which duplicates the intercept. Unregularised linear models with an intercept can become unidentifiable; drop='first' removes one column. With regularisation (the scikit-learn default) keeping all columns is fine and makes coefficients easier to read.

**Ordinal encoding** maps categories to integers (mild = 0, moderate = 1, severe = 2). Use it when the order is real. Applied to an unordered feature it invents a ranking that a linear model will take literally, but tree models usually cope because they can split anywhere.

**High cardinality.** A column with 3,000 postcodes or 20,000 product IDs makes one-hot encoding wide and sparse, and rare categories get almost no data. Options: group rare categories into "other" (OneHotEncoder has min_frequency for this), use hashing, or use **target encoding**.

**Target encoding, worked.** Replace each category with the average target in that category. Suppose 20% of all customers churn, and city A has only 4 customers, 3 of whom churned. The raw encoding 0.75 is mostly noise. A **smoothed** (m-estimate) encoding shrinks small groups toward the global mean:

encoded = (nₖ × ȳₖ + m × ȳ) / (nₖ + m),

where nₖ is the number of rows in category k, ȳₖ is the category's target mean, ȳ is the overall mean and m is the smoothing strength. With m = 10: (4 × 0.75 + 10 × 0.20) / 14 = 5 / 14 = 0.357. A city with 400 customers and the same 75% rate would get (300 + 2) / 410 = 0.737, close to its raw value, because it has earned the trust.

Target encoding uses the label, so it is a leakage hazard: if each row's own label contributes to its encoding, the model sees a noisy copy of the answer. The safe version computes encodings for each row from other folds only. scikit-learn's TargetEncoder (added in version 1.3) does this cross-fitting inside fit_transform automatically.`,
        check: { q: 'A smoothed target encoder uses m = 20 and a global churn rate of 0.10. A category has 5 rows and 4 churners. What is its encoding?', options: ['0.80', '0.24', '0.10', '0.45'], answer: 1, why: '(5 × 0.8 + 20 × 0.1) / (5 + 20) = (4 + 2) / 25 = 0.24. Five rows are not enough to move the estimate far from the global rate.' } },

      { h: 'Missing values', md: `Missing data are rarely random. A lab test is missing because the doctor did not think it was needed; an income field is blank because the applicant chose not to answer. The fact of missingness is often predictive in itself, so the first rule is: **do not throw that information away**.

**Deleting rows** with any missing value is the simplest option and usually the worst. With 20 features each missing 5% of the time independently, only 0.95^20 = 36% of rows are complete. And the rows you lose are not a random sample.

**Simple imputation** fills each missing entry with a statistic of the observed values: the median for skewed numeric features, the mean for roughly symmetric ones, the most frequent value or a constant "missing" category for categoricals. For the values 3, missing, 7, 5, missing, the observed median is 5, so both gaps become 5.

**Missing-indicator columns** add a binary flag per feature: 1 if the value was imputed. SimpleImputer(add_indicator=True) does this. Now a linear model can learn both "higher lactate raises risk" and "a lactate that was never ordered means the patient looked well". In clinical data this flag is sometimes one of the strongest features, which is a warning as much as an opportunity: the model is learning clinician behaviour, and it will break if ordering practice changes.

**Model-based imputation** (KNNImputer, or IterativeImputer, which regresses each feature on the others) can recover more signal when features are correlated, at a cost in speed and complexity. For prediction, median plus indicator is a strong baseline that is hard to beat by much. For inference in a research study, where you need unbiased coefficients and honest uncertainty, multiple imputation is the standard and simple imputation is not enough.

Like scalers, imputers learn parameters (the medians) and must be fitted on training data only.`,
        check: { q: 'In a hospital dataset, "troponin" is missing for 60% of patients, mostly those without chest pain. What is the best default treatment for a predictive model?', options: ['Drop all patients with a missing troponin value', 'Drop the troponin column, since most of it is empty', 'Impute the training median and add a missing flag', 'Impute with the maximum value seen in training'], answer: 2, why: 'Dropping rows loses 60% of the data and biases it. Dropping the column loses a strong signal. Imputation plus an indicator keeps both the measured values and the information that the test was not ordered.' } },

      { h: 'Data leakage: the silent score inflator', md: `**Leakage** is any way in which information that will not be available at prediction time reaches the model during training or validation. It produces models that look excellent offline and fail in production. It is the single most common reason for a too-good-to-be-true result.

**Target leakage** is a feature that encodes the answer. A churn model includes "account closure reason"; a pneumonia model includes "antibiotics prescribed"; a fraud model includes "chargeback filed". Each is recorded after the outcome. The test is to ask, for every feature: at the exact moment the prediction is made, would this value already be known? Write the prediction time down and check every feature's timestamp against it.

**Train-test contamination** happens when preprocessing sees the validation data. The classic demonstration, from The Elements of Statistical Learning, uses pure noise. Generate 100 samples with 5,000 random features and a random 0/1 label: there is nothing to learn, so honest accuracy is about 50%. Now do it the wrong way: pick the 20 features most correlated with the label using all 100 rows, then run 5-fold cross-validation of a logistic regression on those 20. In one run with a fixed seed this gives 85% accuracy. Doing the feature selection inside each training fold, via a Pipeline, gives 48%, which is what noise deserves. The selection step had already peeked at the validation labels.

Scaling and imputation on the full dataset leak too, usually less dramatically: the validation folds' means and medians shape the training transformation. The effect is small with large data and large with small data, rare categories or heavy tails. Do not rely on it being small.

**Group and time leakage.** If the same patient has five visits and they land in both training and validation folds, the model can memorise the patient. Use GroupKFold with the patient ID. If the data have a time order, random splits let the model train on the future; use TimeSeriesSplit or a cut-off date.

**Duplicates.** Near-identical rows (the same image resized, the same customer record re-imported) across the split make validation a memory test. Deduplicate before splitting.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="m22" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="20" y="26" fill="currentColor" stroke="none" font-weight="bold">Leaky: preprocessing sees every row</text><rect x="20" y="40" width="120" height="44" rx="6" fill="var(--fig-soft)"/><text x="80" y="66" text-anchor="middle" fill="currentColor" stroke="none">All data</text><rect x="190" y="40" width="160" height="44" rx="6" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="270" y="60" text-anchor="middle" fill="currentColor" stroke="none">fit scaler / selector</text><text x="270" y="76" text-anchor="middle" fill="currentColor" stroke="none">on all rows</text><rect x="400" y="40" width="100" height="44" rx="6"/><text x="450" y="66" text-anchor="middle" fill="currentColor" stroke="none">split folds</text><rect x="540" y="40" width="80" height="44" rx="6"/><text x="580" y="60" text-anchor="middle" fill="currentColor" stroke="none">CV score</text><text x="580" y="76" text-anchor="middle" fill="currentColor" stroke="none">0.85</text><path d="M140 62H188" marker-end="url(#m22)"/><path d="M350 62H398" marker-end="url(#m22)"/><path d="M500 62H538" marker-end="url(#m22)"/><text x="20" y="146" fill="currentColor" stroke="none" font-weight="bold">Safe: the Pipeline is refitted inside every training fold</text><rect x="20" y="160" width="120" height="44" rx="6" fill="var(--fig-soft)"/><text x="80" y="186" text-anchor="middle" fill="currentColor" stroke="none">All data</text><rect x="190" y="160" width="100" height="44" rx="6"/><text x="240" y="186" text-anchor="middle" fill="currentColor" stroke="none">split folds</text><rect x="330" y="160" width="160" height="44" rx="6" fill="var(--fig-accent)" fill-opacity="0.3"/><text x="410" y="180" text-anchor="middle" fill="currentColor" stroke="none">fit preprocessing</text><text x="410" y="196" text-anchor="middle" fill="currentColor" stroke="none">+ model on train fold</text><rect x="330" y="232" width="160" height="44" rx="6" fill="var(--fig-soft)"/><text x="410" y="252" text-anchor="middle" fill="currentColor" stroke="none">transform + score</text><text x="410" y="268" text-anchor="middle" fill="currentColor" stroke="none">held-out fold</text><rect x="540" y="160" width="80" height="44" rx="6"/><text x="580" y="180" text-anchor="middle" fill="currentColor" stroke="none">CV score</text><text x="580" y="196" text-anchor="middle" fill="currentColor" stroke="none">0.48</text><path d="M140 182H188" marker-end="url(#m22)"/><path d="M290 182H328" marker-end="url(#m22)"/><path d="M410 204V230" marker-end="url(#m22)"/><path d="M490 254H580V206" marker-end="url(#m22)"/><text x="520" y="290" fill="currentColor" stroke="none">repeat for each fold</text></svg>', caption: 'Selecting 20 of 5,000 pure-noise features on all rows before cross-validation scored 0.85 in one seeded run; doing the same selection inside each training fold scored 0.48, the chance level the data deserve.' },
        check: { q: 'Which of these is target leakage in a model that predicts, at admission, whether a patient will need intensive care?', options: ['Age of the patient at admission', 'Heart rate recorded in the emergency department', 'ICU nursing hours billed during the stay', 'Number of admissions in the past year'], answer: 2, why: 'ICU nursing hours are recorded after, and because of, the outcome. They would not exist at admission time. The other features are known when the prediction is made.' } },

      { h: 'Pipelines and ColumnTransformer', md: `The engineering answer to contamination is to make preprocessing part of the model. A scikit-learn **Pipeline** chains transformers and a final estimator into one object with fit and predict. When you pass a Pipeline to cross_val_score or GridSearchCV, every step is refitted on each training fold and applied unchanged to the held-out fold, so leakage through preprocessing becomes impossible by construction. A **ColumnTransformer** applies different preprocessing to different columns.

~~~python
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

num_cols = ['age', 'height_cm', 'weight_kg', 'bmi']
cat_cols = ['smoker', 'region']

numeric = Pipeline([
    ('impute', SimpleImputer(strategy='median', add_indicator=True)),
    ('scale', StandardScaler()),
])
categorical = Pipeline([
    ('impute', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore')),
])
prep = ColumnTransformer([('num', numeric, num_cols),
                          ('cat', categorical, cat_cols)])
model = Pipeline([('prep', prep),
                  ('model', LogisticRegression(max_iter=1000))])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, df, y, cv=cv, scoring='roc_auc')
print(scores.mean(), scores.std())

model.fit(df_train, y_train)          # one object to save and deploy
print(model.named_steps['prep'].get_feature_names_out())
~~~

Some points worth noticing. Feature creation that uses only the row itself, such as BMI from weight and height or hour from a timestamp, cannot leak and can safely happen before the split. Anything that learns from other rows (statistics, encodings, feature selection, PCA, resampling such as SMOTE) must live inside the Pipeline. For resampling you need the imbalanced-learn library's Pipeline, because scikit-learn's does not apply samplers. Step names like 'prep' and 'model' let you address parameters in a grid search, for example model__C or prep__num__impute__strategy. And get_feature_names_out tells you which output column is which, which you will need to read coefficients.

The deployable artefact is the whole Pipeline. Saving only the classifier and re-implementing the preprocessing in the serving code is how training-serving skew starts.`,
        check: { q: 'Which step can safely be done on the full dataset before splitting?', options: ['Fitting a StandardScaler', 'Choosing the 50 features most correlated with the label', 'Computing BMI = weight / height² for each row', 'Target-encoding a postcode'], answer: 2, why: 'BMI uses only values from the same row, so it carries no information about other rows or labels. The other three learn statistics from the data, and in two cases from the labels, so they must be fitted inside each training fold.' } },

      { h: 'Feature creation that pays off', md: `The best features come from understanding the process that generated the data. A few patterns recur across industries.

**Ratios and rates.** BMI, debt-to-income, revenue per employee, calls per month of tenure. Ratios normalise for size, which is often what the outcome depends on.

**Dates and times.** Turn a timestamp into hour, day of week, month and "is holiday"; better still, compute durations: days since last purchase, time since diagnosis, length of stay. Cyclical quantities such as hour of day can be encoded as sin(2π h / 24) and cos(2π h / 24) so that 23:00 and 01:00 end up close together.

**Aggregates over history.** For a customer: number of orders in the last 30 days, average basket size, trend in spending. For a patient: the most recent and the worst value of each vital sign in the past 24 hours. These are the features that usually win, and they are also where leakage hides, because a careless window includes data from after the prediction time. Compute them "as of" the prediction time, with an explicit cut-off.

**Interactions and non-linear terms.** For linear models, products of features (dose × weight) and binned or spline-transformed versions of skewed features let a simple model express effects it otherwise cannot. Trees find interactions on their own.

**Text and high-dimensional signals.** Counts of keywords, TF-IDF vectors or embeddings from a pretrained model turn free text into numeric columns that a classical model can use.

A useful discipline: for every engineered feature, write one sentence explaining why it should predict the target and how it will be computed at serving time. Features that fail either half of that sentence are usually the ones that cause trouble later.` },
    ],
    caseStudy: { title: 'The readmission model that was too good', domain: 'medicine', md: `*The figures in this case are illustrative.*

A hospital analytics team builds a model to predict, at discharge, which patients will be readmitted within 30 days, so that high-risk patients can receive a follow-up phone call. The extract has 60,000 discharges from three years, with a 12% readmission rate, and 140 columns pulled from the electronic health record.

The first gradient-boosted model reaches a cross-validated ROC AUC of 0.91, far above anything the team had seen for this problem before. Instead of celebrating, a senior data scientist runs three checks.

**Feature importance.** The top feature is "number of outpatient appointments scheduled". Looking at the timestamps, many appointments were booked during the readmission itself, after the original discharge. The extract was taken in a single pass at the end of the study period, so it contained future information. Recomputing every aggregate as of the discharge timestamp drops AUC to 0.79.

**Patient grouping.** 18,000 patients account for the 60,000 discharges, and the random five-fold split put visits from the same patient in both training and validation. Frequent readmitters were memorised. Switching to GroupKFold on patient ID drops AUC to 0.74.

**Temporal validation.** Training on the first two years and testing on the third gives 0.72. The small further drop reflects a coding change in the third year, which is the kind of shift the deployed model will face.

The honest number, 0.72, is less exciting but it is the one that predicted real performance: when the model ran in shadow mode for three months, its AUC on live discharges was 0.71. The team also found that 14 of the 140 columns contained post-discharge information. They added an automated check to the feature pipeline that compares each feature's timestamp with the prediction time and fails the build if any value is later.

The preprocessing itself now lives in a single Pipeline object: median imputation with missing indicators for labs, one-hot encoding for admission source with handle_unknown set to ignore, and a TargetEncoder for the 900 diagnosis codes. The same object is used for cross-validation, for the final fit and in the serving container, so there is only one implementation of every transformation.` },
    mistakes: [
      'Fitting scalers, imputers, encoders or feature selectors on the full dataset before cross-validation. Put every step that learns from data inside a Pipeline.',
      'Using features that are recorded after the prediction time. List the prediction moment explicitly and check every feature’s timestamp against it.',
      'Splitting rows at random when the same patient, customer or device appears many times. Use GroupKFold, or split by time when the data are ordered.',
      'One-hot encoding a column with thousands of levels, or ordinal-encoding an unordered category for a linear model. Group rare levels or use cross-fitted target encoding.',
      'Dropping rows with missing values, or imputing without an indicator when missingness itself is informative.',
      'Scaling features for tree models out of habit and then wondering why it changed nothing; worse, re-implementing preprocessing separately in serving code instead of shipping the Pipeline.',
    ],
    interview: [
      { q: 'What is data leakage? Give two examples.', a: 'Leakage is information reaching the model during training or validation that will not be available when it is used. Target leakage: a feature recorded after the outcome, such as "refund issued" in a fraud model. Train-test contamination: fitting a scaler, imputer or feature selector on all data before cross-validation, so the validation folds influence the transformation. Both give inflated offline scores that collapse in production.' },
      { q: 'Why use a Pipeline instead of transforming the data once at the start?', a: 'A Pipeline guarantees that every fitted step is refitted on each training fold and only applied to the held-out fold, so cross-validation and grid search measure what will happen on new data. It also produces one deployable object containing all preprocessing, which prevents training-serving skew and makes the model reproducible.' },
      { q: 'How would you encode a categorical feature with 10,000 levels?', a: 'Not with plain one-hot. Options: group rare levels into "other" and one-hot the rest, feature hashing, learned embeddings in a neural network, or target encoding with smoothing and cross-fitting so a row’s own label never contributes to its encoding. For tree models, frequency or target encoding usually works well. I would compare the options with grouped or time-aware cross-validation.' },
      { q: 'Does a random forest need feature scaling?', a: 'No. Trees split on thresholds of single features, and any monotone transformation preserves the order of values, so the same splits are available. Scaling matters for models that use distances or gradient-based optimisation with penalties: linear and logistic regression with regularisation, SVMs, k-NN, k-means, PCA and neural networks.' },
      { q: 'A feature has 30% missing values. What do you do?', a: 'First ask why it is missing and whether missingness depends on the outcome or on a process such as test ordering. For prediction, a strong default is median imputation plus a missing-indicator column, fitted inside the Pipeline. If features are strongly correlated, an iterative or k-NN imputer might add a little. Tree models in recent scikit-learn versions can handle missing values natively. For causal or inferential work I would use multiple imputation.' },
    ],
    keyPoints: [
      'Preprocessing has three jobs: represent raw values as numbers, condition them for the algorithm, and create informative features.',
      'Scale features for distance-based, gradient-based and regularised models; trees do not need it.',
      'One-hot encode low-cardinality categoricals; use grouping or cross-fitted, smoothed target encoding for high cardinality.',
      'Impute with training-set statistics and keep a missing-indicator when missingness may carry information.',
      'Leakage is any information unavailable at prediction time; check every feature against the prediction timestamp.',
      'Any step that learns from data belongs inside a Pipeline so it is refitted on each training fold.',
      'Use grouped or time-based splits whenever rows share an entity or a time order.',
    ],
    quiz: [
      { q: 'Values 2, 4, 6, 8. What is the standardised value of 8 using the population standard deviation?', options: ['1.000', '1.342', '1.500', '0.750'], answer: 1, why: 'Mean 5, deviations −3, −1, 1, 3, variance (9 + 1 + 1 + 9)/4 = 5, σ = 2.236. z = 3 / 2.236 = 1.342.' },
      { q: 'You select features using all data, then cross-validate. The score is 0.92. After moving selection into a Pipeline the score is 0.71. Which number estimates production performance?', options: ['0.92', '0.71', 'Their average', 'Neither; cross-validation cannot estimate performance'], answer: 1, why: 'Only the Pipeline version keeps the validation folds unseen by every fitted step. The 0.92 includes information leaked from the validation labels during selection.' },
      { q: 'Why might adding a missing-indicator for a lab test make a model fragile?', options: ['Indicators cannot be used by linear models, only by trees and forests', 'It encodes clinician habits, which change when ordering rules change', 'It always causes overfitting, because it adds one column per test', 'It doubles the number of rows, so training takes twice as long'], answer: 1, why: 'If the test is ordered for sicker patients, the indicator measures the doctor’s suspicion. When practice changes, for example routine ordering for everyone, the relationship the model learned no longer holds.' },
      { q: 'A dataset has 5 visits per patient on average. You use random KFold. What is the likely effect?', options: ['Pessimistic scores, because each fold holds fewer distinct patients', 'Optimistic scores: the model recognises patients from training', 'No effect, because each visit is still counted as a separate row', 'The model cannot be trained, because the patient rows are repeated'], answer: 1, why: 'Visits from the same patient are correlated. When they fall on both sides of the split, validation partly tests memory of individuals. GroupKFold by patient ID gives an honest estimate for new patients.' },
      { q: 'Which encoding is most appropriate for "pain severity: none, mild, moderate, severe" in a linear model?', options: ['One-hot only, since the four levels are just names', 'Ordinal 0–3, plus one-hot if the steps are unequal', 'Target encoding, using the mean outcome per level', 'Hashing the four levels into a few shared buckets'], answer: 1, why: 'The order is real, so ordinal encoding lets a linear model use it with one coefficient. If the effect of each step differs, one-hot lets the model learn unequal steps.' },
      { q: 'Where should SMOTE oversampling go when you cross-validate?', options: ['Before splitting, on all of the data, so that every fold is balanced', 'Inside each training fold only, e.g. an imbalanced-learn Pipeline', 'On the test set as well, so it has the same class balance as training', 'After prediction, to rebalance the predicted labels before scoring'], answer: 1, why: 'Synthetic minority rows generated from all data contain information from the validation rows. Oversampling must happen on training folds only, and the validation fold must keep its real class balance.' },
      { q: 'A production system standardises each night’s batch using that batch’s own mean and standard deviation. What is wrong?', options: ['Nothing, because each batch is put on the same 0-mean scale', 'Its scale shifts with each batch and no longer matches training', 'It is too slow, because the statistics are recomputed each night', 'It only matters for tree models, which split on raw thresholds'], answer: 1, why: 'The scaler’s parameters are part of the model. Each batch should be transformed with the training mean and standard deviation. Batch-wise scaling also hides genuine shifts such as a night where every value is high.' },
    ],
    practice: { type: 'code',
      prompt: `You are building a 5-year cardiovascular-risk classifier from a small patient table with columns age, height_cm, weight_kg (about 10% missing), smoker ("yes"/"no", about 5% missing) and region (north, south, east, west). The tests generate the data.

1. **add_features(df)**: return a copy of df with a new column bmi = weight_kg / (height_cm / 100)². Missing weight must give missing bmi. Do not modify the input.
2. **build_pipeline(num_cols, cat_cols)**: return an unfitted Pipeline with steps named 'prep' and 'model'.
   - 'prep' is a ColumnTransformer with two transformers named 'num' and 'cat'.
   - 'num' is a Pipeline of 'impute' (SimpleImputer, median) then 'scale' (StandardScaler) on num_cols.
   - 'cat' is a Pipeline of 'impute' (SimpleImputer, most_frequent) then 'onehot' (OneHotEncoder with handle_unknown='ignore') on cat_cols.
   - 'model' is LogisticRegression(max_iter=1000).
3. **cv_auc(pipe, X, y)**: return the mean ROC AUC from 5-fold StratifiedKFold(shuffle=True, random_state=0) cross-validation.

The tests check that the scaler was fitted on training rows only, that an unseen region at prediction time does not crash, and that the cross-validated AUC is sensible.`,
      starter: `import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

def add_features(df):
    pass

def build_pipeline(num_cols, cat_cols):
    pass

def cv_auc(pipe, X, y):
    pass
`,
      tests: `import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
def make_data(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 90, n).astype(float)
    height = rng.normal(170, 9, n); weight = rng.normal(78, 15, n)
    smoker = rng.choice(['no', 'yes'], n, p=[0.75, 0.25]).astype(object)
    region = rng.choice(['north', 'south', 'east', 'west'], n)
    bmi = weight / (height / 100) ** 2
    z = -6 + 0.05 * age + 0.12 * bmi + 1.0 * (smoker == 'yes') + 0.5 * (region == 'east')
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    df = pd.DataFrame({'age': age, 'height_cm': height, 'weight_kg': weight, 'smoker': smoker, 'region': region})
    df.loc[rng.random(n) < 0.1, 'weight_kg'] = np.nan
    df.loc[rng.random(n) < 0.05, 'smoker'] = np.nan
    return df, y
df, y = make_data(1500, 1)
before = df.copy()
d2 = add_features(df)
assert 'bmi' not in df.columns and df.equals(before), 'do not modify the input'
assert abs(d2['bmi'].iloc[0] - df['weight_kg'].iloc[0] / (df['height_cm'].iloc[0] / 100) ** 2) < 1e-9 or np.isnan(df['weight_kg'].iloc[0])
assert d2['bmi'].isna().sum() == df['weight_kg'].isna().sum()
num, cat = ['age', 'height_cm', 'weight_kg', 'bmi'], ['smoker', 'region']
pipe = build_pipeline(num, cat)
assert isinstance(pipe, Pipeline) and [s[0] for s in pipe.steps] == ['prep', 'model']
train, test = d2.iloc[:1000], d2.iloc[1000:].copy()
pipe.fit(train, y[:1000])
sc = pipe.named_steps['prep'].named_transformers_['num'].named_steps['scale']
med = train[num].median()
assert np.allclose(sc.mean_, train[num].fillna(med).mean().values), 'scaler must be fitted on imputed training rows only'
test.loc[test.index[0], 'region'] = 'atlantis'
p = pipe.predict_proba(test)[:, 1]
assert p.shape == (500,) and np.all((p > 0) & (p < 1))
auc = cv_auc(build_pipeline(num, cat), d2, y)
assert 0.70 < auc < 0.95, auc
from sklearn.model_selection import cross_val_score, StratifiedKFold
ref = cross_val_score(build_pipeline(num, cat), d2, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc').mean()
assert abs(auc - ref) < 1e-9, 'cv_auc must return the mean ROC AUC over the five held-out folds (not accuracy, not training scores)'
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Feature Engineering and Selection: A Practical Approach for Predictive Models', by: 'Max Kuhn and Kjell Johnson', note: 'The most thorough book on encodings, missing data and resampling-safe feature work.' },
      { title: 'Leakage in Data Mining: Formulation, Detection, and Avoidance', by: 'Shachar Kaufman, Saharon Rosset, Claudia Perlich (ACM TKDD, 2012)', note: 'The standard paper defining leakage, with real competition examples.' },
      { title: 'The Elements of Statistical Learning (section 7.10.2, "The wrong and right way to do cross-validation")', by: 'Hastie, Tibshirani, Friedman', note: 'The original version of the noise-feature demonstration in this lesson.' },
      { title: 'scikit-learn User Guide: Pipelines and composite estimators; Preprocessing data', by: 'scikit-learn developers', note: 'Reference for Pipeline, ColumnTransformer, the encoders and imputers.' },
    ],
  },
  'ml-2-3': {
    minutes: 55,
    objectives: [
      'Diagnose underfitting and overfitting from training and validation error',
      'State the bias-variance decomposition and explain each term in plain words',
      'Compute ridge and lasso estimates by hand for a one-feature problem and explain why only lasso produces exact zeros',
      'Explain the L1 and L2 constraint geometry and choose between ridge, lasso and elastic net',
      'Tune a regularisation strength with k-fold cross-validation inside a Pipeline, and know when nested cross-validation is needed',
    ],
    prerequisites: ['ml-1-2', 'ml-1-5', 'ml-2-2'],
    sections: [
      { h: 'Too simple, too flexible, just right', md: `Every model you fit makes a trade. A model that is too rigid misses real structure in the data: it **underfits**. A model that is too flexible fits the real structure and also the noise peculiar to your sample: it **overfits**. Neither generalises well, and the art is finding the flexibility in between.

Here is the trade with real numbers. Twenty training points are drawn from y = sin(2πx) plus Gaussian noise with standard deviation 0.3, so the best possible mean squared error on new data is the noise variance, 0.3² = 0.09. Polynomials of increasing degree are fitted by least squares, and their error is measured on the 20 training points and on 5,000 fresh points (one seeded run):

| Model | Training MSE | Test MSE |
|---|---|---|
| Degree 1 (a line) | 0.283 | 0.303 |
| Degree 3 | 0.083 | 0.103 |
| Degree 15 | 0.026 | about 490,000,000 |
| Degree 15 with ridge, α = 0.01 | 0.087 | 0.119 |

Read the table as a diagnosis.

- **Degree 1** has high error on both sets, and the two are close. That is the signature of underfitting: the model cannot bend, so more data would not help much.
- **Degree 3** is close to the noise floor of 0.09 on both. This is the right complexity for this problem.
- **Degree 15** has the lowest training error and a test error millions of times worse than degree 3. The wiggly curve threads through the training points and swings wildly between them, and near the ends of the range, where there are no training points to hold it down, it shoots off to values in the tens of thousands. A large gap between training and validation error is the signature of overfitting. (If you fit this with an ordinary floating-point solver you may see a test error of a few units instead: the powers x¹⁵, x¹⁴ and so on are so alike that rounding quietly throws part of the fit away, which acts like accidental regularisation. Exact least squares gives the number in the table.)
- **Degree 15 with ridge** keeps the flexible model but penalises large coefficients. Its test error returns to near the degree-3 level.

The last row is the theme of this lesson. You can control overfitting in two ways: by choosing a less flexible model, or by keeping a flexible model and **regularising** it. In modern practice the second is more common, because it lets you tune complexity with a continuous knob rather than a discrete choice.` },

      { h: 'The bias-variance decomposition', md: `Why does the flexible model fail? Imagine repeating the whole experiment many times: draw a new training set of 20 points, refit, and predict at one fixed input x₀. You get a different prediction f̂(x₀) every time. The expected squared error at x₀, averaged over training sets and over the noise in the new label, splits exactly into three parts:

E[(y₀ − f̂(x₀))²] = Bias[f̂(x₀)]² + Var[f̂(x₀)] + σ².

Symbol by symbol:

- y₀ = f(x₀) + ε is the new label: the true function value plus noise ε with variance σ².
- **Bias** = E[f̂(x₀)] − f(x₀) is how far the average prediction, over many training sets, is from the truth. A line fitted to a sine curve is wrong in the same direction every time, whatever the sample: high bias.
- **Variance** = E[(f̂(x₀) − E[f̂(x₀)])²] is how much the prediction jumps around from one training set to the next. A degree-15 polynomial on 20 points changes shape completely when one point moves: high variance.
- **σ²** is the **irreducible error**, the noise in the labels. No model can beat it. Here it is 0.09.

The decomposition is exact for squared loss. The practical content is that increasing flexibility usually lowers bias and raises variance, so total error falls and then rises: the familiar U-shaped validation curve. Regularisation deliberately adds a little bias to remove a lot of variance.

Three consequences you will use constantly:

1. **More data reduces variance, not bias.** If a model overfits, collecting more data helps. If it underfits, more data alone will not.
2. **Averaging reduces variance.** Random forests average many high-variance trees, which is why they work. Boosting, by contrast, mainly attacks bias.
3. **The noise floor is real.** If your validation error is already near the label noise (for example, the disagreement rate between two expert radiologists), stop tuning and look for better features or better labels.

One caveat worth knowing: very large models such as modern neural networks can show "double descent", where test error falls again after passing the point of interpolating the training data. The classical U-curve is still the right mental model for the tabular methods in this course.`,
        check: { q: 'A model has training error 0.30 and validation error 0.31. The best achievable error is about 0.10. What is the most useful next step?', options: ['Collect a lot more training data', 'Add stronger regularisation now', 'Use a more flexible model', 'Remove some of the input features'], answer: 2, why: 'Both errors are high and close together: the model is underfitting (high bias). More data and more regularisation both target variance and will not close the gap to 0.10.' } },

      { h: 'Ridge and lasso, worked by hand', md: `Regularisation adds a penalty on the size of the coefficients to the training loss. For linear regression with weights w:

**Ridge (L2):** minimise Σᵢ (yᵢ − w · xᵢ)² + λ Σⱼ wⱼ²

**Lasso (L1):** minimise Σᵢ (yᵢ − w · xᵢ)² + λ Σⱼ |wⱼ|

The first term is the usual sum of squared errors. The second is the penalty: the sum of squared coefficients for ridge, the sum of absolute values for lasso. λ ≥ 0 is the **regularisation strength**: λ = 0 gives ordinary least squares, and larger λ pushes the weights harder toward zero. The intercept is not penalised. (scikit-learn calls λ alpha and scales the loss slightly differently for Lasso, dividing the squared error by 2n, so alpha values are not interchangeable between Ridge and Lasso.)

**One feature, no intercept.** Take x = (1, 2, 3) and y = (2, 4, 6.5). The two sums you need are Σxy = 2 + 8 + 19.5 = 29.5 and Σx² = 1 + 4 + 9 = 14.

*Least squares.* Setting the derivative of Σ(y − wx)² to zero gives w = Σxy / Σx² = 29.5 / 14 = 2.107.

*Ridge.* The derivative of Σ(y − wx)² + λw² is −2Σx(y − wx) + 2λw. Setting it to zero gives

w = Σxy / (Σx² + λ).

With λ = 1: 29.5 / 15 = 1.967. With λ = 10: 29.5 / 24 = 1.229. With λ = 1,000: 0.029. The weight shrinks smoothly toward zero but never reaches it for any finite λ.

*Lasso.* For w > 0 the derivative of the penalty λ|w| is the constant λ, so the condition becomes −2Σxy + 2wΣx² + λ = 0, giving

w = (Σxy − λ/2) / Σx², and w = 0 whenever λ/2 ≥ Σxy.

With λ = 10: (29.5 − 5) / 14 = 1.75. With λ = 59 or more: exactly 0. Lasso subtracts a fixed amount and then clips at zero, an operation called **soft-thresholding**.

That difference is the whole story in miniature. Ridge's penalty has a gradient 2λw that fades as w approaches zero, so the pull weakens and never finishes the job. Lasso's penalty pulls with constant force λ no matter how small w is, so weak coefficients are driven exactly to zero. **Lasso performs feature selection; ridge does not.**`,
        check: { q: 'With Σxy = 12 and Σx² = 4, what are the ridge and lasso estimates for λ = 8, using the formulas above?', options: ['Ridge 1.0, lasso 2.0', 'Ridge 1.0, lasso 0', 'Ridge 3.0, lasso 1.0', 'Ridge 0, lasso 1.0'], answer: 0, why: 'Ridge: 12 / (4 + 8) = 1.0. Lasso: (12 − 8/2) / 4 = 8 / 4 = 2.0, which is positive so no clipping. Lasso would only reach zero at λ ≥ 24.' } },

      { h: 'The geometry of L1 and L2', md: `There is a second, visual way to see why lasso zeros coefficients. Penalised regression is equivalent to constrained regression: minimise the squared error subject to the coefficients lying inside a region whose size is set by λ.

- For **ridge** the region is Σ wⱼ² ≤ t, a disc (a ball in higher dimensions).
- For **lasso** the region is Σ |wⱼ| ≤ t, a diamond (a cross-polytope in higher dimensions), with corners on the axes.

The squared-error loss, viewed as a function of the coefficients, has elliptical contours centred on the least-squares solution. The constrained solution is the first point where an expanding ellipse touches the region.

A disc is smooth, so the ellipse typically touches it at a point where both coefficients are non-zero, just smaller than before. A diamond has sharp corners that stick out along the axes, and an ellipse coming from a general direction is much more likely to touch a corner first. At a corner, one coefficient is exactly zero. In higher dimensions the diamond has many corners and edges on which several coefficients are zero, so lasso solutions are typically **sparse**.

In the figure the least-squares solution is (2, 0.5). The ellipse touches the lasso diamond at its corner (1, 0), dropping the second feature entirely, and touches the ridge disc at about (0.95, 0.31), shrinking both.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="m23" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="60" y="22" fill="currentColor" stroke="none" font-weight="bold">Lasso: |w₁| + |w₂| ≤ t</text><path d="M90 160H320" marker-end="url(#m23)"/><path d="M170 270V40" marker-end="url(#m23)"/><text x="306" y="178" fill="currentColor" stroke="none">w₁</text><text x="178" y="48" fill="currentColor" stroke="none">w₂</text><path d="M220 160L170 110L120 160L170 210Z" fill="var(--fig-soft)"/><ellipse cx="270" cy="135" rx="24" ry="18.1" stroke="var(--fig-accent)"/><ellipse cx="270" cy="135" rx="42" ry="31.6" stroke="var(--fig-accent)"/><ellipse cx="270" cy="135" rx="60" ry="45.2" stroke="var(--fig-accent)" stroke-width="2.5"/><circle cx="270" cy="135" r="4" fill="currentColor" stroke="none"/><text x="250" y="80" fill="currentColor" stroke="none">least squares (2, 0.5)</text><circle cx="220" cy="160" r="6" fill="var(--fig-accent-2)" stroke="none"/><text x="150" y="240" fill="currentColor" stroke="none">solution (1, 0): w₂ = 0 exactly</text><text x="360" y="22" fill="currentColor" stroke="none" font-weight="bold">Ridge: w₁² + w₂² ≤ t</text><path d="M390 160H620" marker-end="url(#m23)"/><path d="M470 270V40" marker-end="url(#m23)"/><text x="606" y="178" fill="currentColor" stroke="none">w₁</text><text x="478" y="48" fill="currentColor" stroke="none">w₂</text><circle cx="470" cy="160" r="50" fill="var(--fig-soft)"/><ellipse cx="570" cy="135" rx="21.6" ry="16.3" stroke="var(--fig-accent)"/><ellipse cx="570" cy="135" rx="37.8" ry="28.4" stroke="var(--fig-accent)"/><ellipse cx="570" cy="135" rx="54" ry="40.6" stroke="var(--fig-accent)" stroke-width="2.5"/><circle cx="570" cy="135" r="4" fill="currentColor" stroke="none"/><text x="634" y="80" text-anchor="end" fill="currentColor" stroke="none">least squares (2, 0.5)</text><circle cx="517.6" cy="144.6" r="6" fill="var(--fig-accent-2)" stroke="none"/><text x="634" y="240" text-anchor="end" fill="currentColor" stroke="none">solution ≈ (0.95, 0.31): both shrunk</text><text x="320" y="292" text-anchor="middle" font-size="11.5" fill="currentColor" stroke="none">Ellipses: equal squared error. Shaded: allowed coefficients for budget t = 1.</text></svg>', caption: 'The constrained solution is where the smallest-error ellipse first meets the allowed region. The lasso diamond is met at a corner on the w₁ axis, so w₂ is exactly zero; the ridge disc is met at a smooth point where both weights are non-zero.' },
        check: { q: 'Why does the diamond shape make lasso solutions sparse?', options: ['The diamond is smaller than the disc, so coefficients shrink more', 'Its corners lie on the axes, and loss contours usually touch one', 'Lasso uses a different loss function that rewards zero weights', 'The diamond has no area, so most weights must be exactly zero'], answer: 1, why: 'The L1 ball has corners and edges on coordinate axes and subspaces. Elliptical loss contours expanding from a general least-squares point usually hit one of those first, producing exact zeros.' } },

      { h: 'Choosing between ridge, lasso and elastic net', md: `**Ridge** is the safe default when you believe many features each contribute a little, which describes most real tabular problems. It handles correlated features gracefully: two near-duplicate features share the weight between them rather than one being picked arbitrarily. It always has a unique solution, even with more features than rows.

**Lasso** suits problems where you believe only a few features matter, or where a short model is itself a goal: a clinical score that a nurse can compute, a marketing model the business wants to read. Its weaknesses: with strongly correlated features it tends to pick one more or less at random and zero the others, and the selection can change from one bootstrap sample to the next. It also shrinks the surviving coefficients, so refitting an unpenalised model on the selected features (the "relaxed lasso" idea) is sometimes used for interpretation.

**Elastic net** combines both penalties:

penalty = λ [ ρ Σ|wⱼ| + (1 − ρ)/2 Σ wⱼ² ],

where ρ, called l1_ratio in scikit-learn, sets the mix: ρ = 1 is lasso, ρ = 0 is ridge. It keeps lasso's sparsity while grouping correlated features, which is why it is popular in genomics, where thousands of correlated gene-expression features predict an outcome from a few hundred patients.

The same penalties apply to logistic regression. In scikit-learn, LogisticRegression is L2-penalised by default with strength set by C, the **inverse** of λ: small C means strong regularisation. An L1-penalised logistic regression needs a solver that supports it, such as liblinear or saga; recent versions of scikit-learn select the mix through the l1_ratio parameter rather than the older penalty argument.

Two practical rules hold for all of them. **Standardise features first**, because the penalty treats all coefficients alike, and a feature measured in grams would otherwise be penalised far less than the same feature in kilograms. And **choose λ by cross-validation**, not by looking at the training error, which always prefers λ = 0.`,
        check: { q: 'You have 200 patients and 8,000 gene-expression features, many highly correlated in pathways. You want a predictive model that uses a manageable subset of genes. Which is the most natural first choice?', options: ['Ordinary least squares', 'Ridge', 'Elastic net', 'Unregularised logistic regression'], answer: 2, why: 'OLS and unregularised models are not even identifiable with p much larger than n. Ridge keeps every gene. Lasso selects, but arbitrarily among correlated genes. Elastic net selects while keeping groups of correlated genes together.' } },

      { h: 'Cross-validation for choosing hyperparameters', md: `λ, the polynomial degree, tree depth and the number of neighbours in k-NN are **hyperparameters**: they are not learned by fit, so you need a separate procedure to choose them. That procedure must not use the test set, or the test set stops being an honest estimate.

**k-fold cross-validation** splits the training data into k folds of roughly equal size. For each fold in turn, fit on the other k − 1 folds and score on the held-out fold. Average the k scores. With 1,000 training rows and k = 5, each fit uses 800 rows and each score uses 200, and every row is used for validation exactly once. Repeat for each candidate hyperparameter value and pick the best average.

Choices that matter:

- **k = 5 or 10** is the usual compromise. Larger k uses more data per fit (lower bias in the estimate) but costs more and gives correlated fits. Leave-one-out (k = n) is rarely worth it except for very small data.
- **Stratify** for classification (StratifiedKFold) so each fold keeps the class balance. **Group** (GroupKFold) when rows share a patient or customer. **Respect time** (TimeSeriesSplit) for temporal data.
- **Look at the spread**, not only the mean. If fold scores range from 0.70 to 0.82, a difference of 0.01 between two settings is noise. The **one-standard-error rule** picks the simplest model whose mean score is within one standard error of the best, which favours stronger regularisation when the data cannot tell the difference.
- **Search on a log scale.** Regularisation strengths that matter span orders of magnitude: try 0.001, 0.01, 0.1, 1, 10, 100.

~~~python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score

pipe = make_pipeline(StandardScaler(), Ridge())
grid = {'ridge__alpha': np.logspace(-3, 3, 13)}
cv = KFold(n_splits=5, shuffle=True, random_state=0)
search = GridSearchCV(pipe, grid, cv=cv, scoring='neg_mean_squared_error')
search.fit(X_train, y_train)
print(search.best_params_, -search.best_score_)

# Nested CV: an honest estimate of the whole procedure, tuning included
outer = KFold(n_splits=5, shuffle=True, random_state=1)
print(cross_val_score(search, X_train, y_train, cv=outer,
                      scoring='neg_mean_squared_error').mean())
~~~

**Why nested cross-validation?** The best cross-validated score from a grid search is optimistically biased, because you picked the maximum of many noisy estimates. If you report it as the model's performance, you overstate it, and the bias grows with the size of the grid. Nested CV wraps the entire search in an outer loop, so each outer fold is scored by a model whose hyperparameters were chosen without seeing it. With plenty of data, a single untouched test set does the same job more cheaply.

LassoCV, RidgeCV and LogisticRegressionCV implement efficient built-in searches for their own penalty and are worth using for those models.`,
        check: { q: 'You tune 200 hyperparameter combinations with 5-fold CV and the best mean score is 0.874. Why is 0.874 likely an overestimate of performance on new data?', options: ['Cross-validation always underestimates, so the true score is higher', 'The maximum of 200 noisy scores is partly chosen for its luck', 'Five folds are too few, so each fold\'s score is biased upwards', 'It is not an overestimate: the cross-validated mean is unbiased'], answer: 1, why: 'Each CV estimate has noise. The maximum over many candidates tends to be one whose noise happened to be favourable. Nested CV or a fresh test set gives an unbiased estimate of the selected model.' } },

      { h: 'Learning curves and other diagnostics', md: `Two plots tell you which side of the trade-off you are on.

A **validation curve** plots training and validation scores against one hyperparameter, for example λ on a log axis. With very small λ, training error is low and validation error is high (variance). With very large λ, both are high (bias). The best λ sits at the bottom of the validation curve. scikit-learn's validation_curve computes the numbers.

A **learning curve** plots training and validation scores against training-set size. It answers the question managers always ask: will more data help?

- If the two curves have converged at an unsatisfying level, the model has high bias. More rows will not help; better features or a more flexible model will.
- If there is a persistent gap and validation error is still falling as data grows, the model has high variance. More data, or more regularisation, will help.

Early stopping in gradient boosting and neural networks, dropout, pruning trees, limiting depth and leaf size, and averaging in ensembles are all regularisation in the broad sense: anything that restricts the effective flexibility of a model so that it fits signal rather than noise. Recognising them as the same idea will help you transfer intuition across model families.

**Where this matters in industry.** In clinical prediction with a few hundred events, overfitting is the main threat, and penalised regression with cross-validated λ is the standard defence; some methodologists recommend checking that the number of events per candidate feature is adequate before fitting at all. In marketing and credit, lasso and elastic net are used to produce compact, stable scorecards from hundreds of candidate variables. In genomics, elastic net on high-dimensional expression data is routine. And everywhere, the habit of reading the gap between training and validation error is the first diagnostic a senior practitioner runs on a junior's model.` },
    ],
    caseStudy: { title: 'A compact lasso model for marketing response', domain: 'business', md: `*The figures in this case are illustrative.*

A subscription retailer wants to predict which of its 2 million customers will respond to a seasonal offer, so that it can mail the top 10% and save printing costs. A previous campaign gives 50,000 customers with a 4% response rate (2,000 responders) and 380 candidate features: purchase history by category and month, web activity, demographics from a data broker and many derived ratios.

The first attempt, an unregularised logistic regression on all 380 features, scores a training AUC of 0.83 and a 5-fold cross-validated AUC of 0.69. The gap of 0.14 says variance. Many coefficients have implausible signs, and some have magnitudes above 10 on standardised features: classic symptoms of fitting noise with correlated predictors.

The team builds a Pipeline with median imputation, standardisation and an L1-penalised logistic regression, and searches C over 13 values from 0.0001 to 100 on a log grid with stratified 5-fold CV. The best cross-validated AUC, 0.771, comes at C = 0.03, where 64 features have non-zero coefficients. The one-standard-error rule (the fold standard error is about 0.004) picks C = 0.01, with AUC 0.768 and only 23 features. They choose the smaller model.

A nested CV, with the whole search inside each of 5 outer folds, gives 0.764, slightly below the inner best score, as expected from selection bias. On a holdout campaign from a later month the model scores 0.759.

Business value: mailing the top 10% by score captures 31% of responders, against 10% for random mailing. With 2 million customers and a 4% response rate, that is 0.31 × 80,000 = 24,800 responders from 200,000 mailings, against 8,000 at random.

The 23 surviving features are easy to read: recency of last purchase, number of seasonal-category purchases last year, email open rate and a handful of others. Marketing staff could sanity-check every one. The team also ran the lasso on 50 bootstrap samples and found that 17 of the 23 features were selected in more than 90% of them, while the remaining 6 came and went with correlated substitutes, a reminder not to over-interpret exactly which of a correlated group lasso keeps.` },
    mistakes: [
      'Choosing λ, the degree or any hyperparameter by training error, which always prefers the most flexible model. Use cross-validation.',
      'Regularising unscaled features, so the penalty depends on units. Put a StandardScaler before the model in the Pipeline.',
      'Reporting the best grid-search CV score as the model’s expected performance. Use nested CV or an untouched test set.',
      'Treating the specific features lasso picked among correlated ones as the "true" drivers. Check selection stability with bootstraps, or use elastic net.',
      'Collecting more data to fix a model that underfits, or adding features to a model that already overfits. Read the learning curve first.',
      'Forgetting that scikit-learn’s C in LogisticRegression and SVC is the inverse of regularisation strength, so a smaller C means a simpler model.',
    ],
    interview: [
      { q: 'Explain the bias-variance trade-off to a product manager.', a: 'A model can be wrong in two ways. It can be too simple, so it makes the same kind of mistake whatever data it sees: that is bias. Or it can be so flexible that it memorises quirks of the particular sample, so its predictions change a lot if the data change slightly: that is variance. Making a model more flexible lowers the first and raises the second, so we tune flexibility to minimise the total, using data the model was not trained on to measure it.' },
      { q: 'Why does lasso set coefficients exactly to zero while ridge does not?', a: 'Analytically, the L1 penalty has a constant gradient λ for any non-zero weight, so it keeps pulling small weights all the way to zero; the solution is a soft-threshold. The L2 penalty’s gradient 2λw vanishes as w approaches zero, so it shrinks but never zeros. Geometrically, the L1 constraint region is a diamond with corners on the axes, and loss contours usually touch it at a corner where some coordinates are zero; the L2 region is a smooth ball.' },
      { q: 'What is nested cross-validation and when do you need it?', a: 'An outer CV loop for estimating performance wrapped around an inner CV loop for tuning hyperparameters. Each outer test fold is scored by a model tuned only on the outer training folds. You need it when you want an unbiased performance estimate of a tuned model and do not have a separate test set large enough, because the best inner CV score is biased upward by selection.' },
      { q: 'Your model has 0.98 training accuracy and 0.81 validation accuracy. What would you try?', a: 'The gap suggests variance. Options: stronger regularisation (smaller C, larger alpha, shallower trees, larger min_samples_leaf), fewer or better features, more training data, or averaging models. I would also check for leakage between training rows, such as duplicates, and look at a learning curve to see whether validation accuracy is still rising with more data.' },
      { q: 'When would you prefer ridge over lasso?', a: 'When I expect many features with small effects, when features are strongly correlated and I want their weights shared rather than one picked arbitrarily, or when prediction matters more than a sparse model. Ridge is also more stable from sample to sample. If I need a short model or believe the signal is sparse, I would use lasso or elastic net and check stability.' },
    ],
    keyPoints: [
      'Underfitting shows as high error on both training and validation; overfitting shows as a large gap between them.',
      'Expected squared error = bias² + variance + irreducible noise; more flexibility trades bias for variance.',
      'Ridge adds λΣw² and shrinks all weights smoothly; lasso adds λΣ|w| and soft-thresholds weak weights to exactly zero.',
      'Geometrically, the L1 diamond has corners on the axes, which produces sparse solutions; the L2 ball does not.',
      'Elastic net mixes both, selecting features while keeping correlated groups together.',
      'Standardise before penalising and choose λ by cross-validation on a log grid, inside a Pipeline.',
      'The best CV score after tuning is optimistic; use nested CV or a held-out test set to report performance.',
    ],
    quiz: [
      { q: 'With Σxy = 29.5 and Σx² = 14 (the lesson’s example), what lasso strength λ is needed to make w exactly zero?', options: ['λ ≥ 14', 'λ ≥ 29.5', 'λ ≥ 59', 'No finite λ'], answer: 2, why: 'Lasso gives w = 0 when λ/2 ≥ Σxy = 29.5, so λ ≥ 59. Ridge would need an infinite λ.' },
      { q: 'A learning curve shows training error 0.05 and validation error 0.25 at 1,000 rows, and 0.07 and 0.18 at 10,000 rows. What does this suggest?', options: ['High bias, so more data will not help this model', 'High variance that more data is already reducing', 'The model is nearly perfect and needs no changes', 'Leakage, because the training error is so low'], answer: 1, why: 'The gap is large and closing as data grow, the signature of variance. More data is already helping and regularisation is the other lever.' },
      { q: 'Which change increases the bias of a ridge regression?', options: ['Decreasing alpha', 'Increasing alpha', 'Adding more training rows', 'Standardising the features'], answer: 1, why: 'A larger penalty shrinks the weights further from the least-squares solution, adding bias while lowering variance.' },
      { q: 'In LogisticRegression, you change C from 1 to 0.01. What happens?', options: ['Regularisation becomes 100 times weaker', 'Regularisation is 100× stronger; weights shrink', 'Nothing changes: C only chooses the solver used', 'The model becomes completely unregularised'], answer: 1, why: 'C is the inverse of the regularisation strength. Smaller C means a larger penalty on the weights.' },
      { q: 'Why should the StandardScaler be inside the Pipeline used by GridSearchCV?', options: ['It makes the search faster, because scaling runs once per grid', 'So scaling is learned only on each training fold, not validation', 'Ridge requires a Pipeline, or it refuses to accept scaled input', 'It is not necessary, because scaling does not depend on the data'], answer: 1, why: 'Fitting the scaler on all training data before the search lets every validation fold influence the transformation. Inside the Pipeline it is refitted on each training fold.' },
      { q: 'Two features are almost identical copies. What do ridge and lasso typically do?', options: ['Both drop one of the two features and keep the other one', 'Ridge splits the weight; lasso keeps one, zeroes the other', 'Lasso splits the weight evenly, while ridge keeps only one', 'Both fail to fit, because the matrix can no longer be inverted'], answer: 1, why: 'The L2 penalty is smallest when the weight is shared, so ridge splits it. The L1 penalty is indifferent to how the weight is split along that direction and its solution tends to land on a corner, keeping one feature.' },
      { q: 'Validation error is 0.093 and the label noise variance is known to be 0.09. What is the best conclusion?', options: ['Keep tuning hyperparameters, since the error is still above zero now', 'It is near the irreducible error; gains need better data, not tuning', 'The model is overfitting, so it needs much stronger regularisation', 'Use a more complex model, which can then fit the remaining error'], answer: 1, why: 'No model can beat the noise floor on these features. The remaining 0.003 is not worth a large tuning effort.' },
    ],
    practice: { type: 'code',
      prompt: `You will compute ridge by hand, tune it with cross-validation, and compare the sparsity of lasso and ridge. The tests generate 120 rows with 30 features, of which only the first 5 truly matter.

1. **ridge_closed_form(X, y, lam)**: return w = (XᵀX + λI)⁻¹ Xᵀy with no intercept. Use np.linalg.solve rather than an explicit inverse.
2. **cv_choose_alpha(X, y, alphas)**: for each alpha, compute the mean squared error of make_pipeline(StandardScaler(), Ridge(alpha=alpha)) with 5-fold KFold(shuffle=True, random_state=0). Return (best_alpha, mse_list), where mse_list is the list of mean MSEs in the same order as alphas (positive numbers) and best_alpha has the smallest.
3. **zero_counts(X, y, alpha)**: standardise X with StandardScaler, fit Lasso(alpha=alpha) and Ridge(alpha=alpha), and return (number of lasso coefficients exactly 0, number of ridge coefficients exactly 0) as ints.

Hint: cross_val_score with scoring='neg_mean_squared_error' returns negative numbers.`,
      starter: `import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import KFold, cross_val_score

def ridge_closed_form(X, y, lam):
    pass

def cv_choose_alpha(X, y, alphas):
    pass

def zero_counts(X, y, alpha):
    pass
`,
      tests: `import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, KFold
x1 = np.array([[1.0], [2.0], [3.0]]); y1 = np.array([2, 4, 6.5])
assert abs(ridge_closed_form(x1, y1, 0)[0] - 29.5 / 14) < 1e-9
assert abs(ridge_closed_form(x1, y1, 10)[0] - 1.2291666666666667) < 1e-9
rng = np.random.default_rng(7); n, p = 120, 30
X = rng.normal(size=(n, p)); w = np.zeros(p); w[:5] = [3, -2, 1.5, 1, -1]
y = X @ w + rng.normal(0, 2, n)
assert np.allclose(ridge_closed_form(X, y, 5.0), Ridge(alpha=5.0, fit_intercept=False).fit(X, y).coef_, atol=1e-6)
alphas = [0.01, 0.1, 1, 10, 100, 1000]
best, mses = cv_choose_alpha(X, y, alphas)
g = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {'ridge__alpha': alphas}, cv=KFold(5, shuffle=True, random_state=0), scoring='neg_mean_squared_error').fit(X, y)
assert best == g.best_params_['ridge__alpha'], (best, g.best_params_)
assert np.allclose(mses, -g.cv_results_['mean_test_score']), 'mse_list must be positive MSEs in alpha order'
zl, zr = zero_counts(X, y, 0.3)
assert isinstance(zl, (int, np.integer)) and zr == 0 and zl >= 15, (zl, zr)
print('All tests passed!')
`,
    },
    reading: [
      { title: 'An Introduction to Statistical Learning (chapters 2, 5 and 6)', by: 'James, Witten, Hastie, Tibshirani', note: 'Bias-variance, cross-validation, ridge and lasso with the clearest figures in print.' },
      { title: 'Regression Shrinkage and Selection via the Lasso', by: 'Robert Tibshirani (Journal of the Royal Statistical Society, Series B, 1996)', note: 'The original lasso paper, including the constraint-region geometry.' },
      { title: 'Regularization and Variable Selection via the Elastic Net', by: 'Hui Zou and Trevor Hastie (JRSS Series B, 2005)', note: 'Why mixing L1 and L2 helps with correlated features.' },
      { title: 'scikit-learn User Guide: Cross-validation; Tuning the hyper-parameters of an estimator', by: 'scikit-learn developers', note: 'Splitters, GridSearchCV and the nested cross-validation example.' },
    ],
  },
  'ml-2-4': {
    minutes: 55,
    objectives: [
      'Run k-means by hand on a small dataset and explain what the algorithm minimises',
      'Choose the number of clusters with inertia and silhouette scores, and recognise when k-means is the wrong tool',
      'Explain how DBSCAN finds clusters of arbitrary shape and labels noise',
      'Compute principal components by hand from a covariance matrix and interpret explained variance',
      'Use PCA, t-SNE and UMAP appropriately, knowing which distances each one preserves',
    ],
    prerequisites: ['ml-1-1', 'ml-2-2'],
    sections: [
      { h: 'Learning without labels', md: `So far every model has had a target column to imitate. Often you have no target at all: a retailer has two million customers and wants to know what kinds of customers it has; a hospital has gene-expression profiles of 300 tumours and wants to know whether they fall into natural subtypes; a factory has thousands of sensor readings per minute and wants a compact summary. These are **unsupervised** problems, and the two workhorses are clustering and dimensionality reduction.

**Clustering** groups rows so that rows in the same group are similar and rows in different groups are not. The output is a label per row, but the labels are invented by the algorithm and carry no meaning until a human interprets them.

**Dimensionality reduction** replaces many columns with a few new ones that keep most of the structure. The output is a new, smaller feature matrix, used for visualisation, compression, noise removal or as input to another model.

Both depend entirely on a notion of distance or similarity, so the preprocessing lesson applies with full force. If one feature is income in euros and another is age in years, Euclidean distance is almost entirely income. Standardise first, or choose weights deliberately. And because there is no label to score against, evaluation is harder: you rely on internal measures, stability checks and, most of all, whether the result is useful to the people who will act on it.` },

      { h: 'k-means, worked by hand', md: `**k-means** finds k cluster centres (centroids) and assigns every point to its nearest centre. It alternates two steps until nothing changes:

1. **Assign**: put each point in the cluster of its nearest centroid.
2. **Update**: move each centroid to the mean of the points assigned to it.

Take six points: (1, 1), (1, 2), (2, 1), (8, 8), (8, 9), (9, 8), and k = 2. To make the example instructive, start with a poor initialisation: c₁ = (1, 1) and c₂ = (1, 2).

**Iteration 1, assign.** (1, 1) is at distance 0 from c₁. (1, 2) is at 0 from c₂. (2, 1) is at distance 1 from c₁ and √2 = 1.41 from c₂, so it joins c₁. For (8, 8): distance to c₁ is √(49 + 49) = 9.90, to c₂ is √(49 + 36) = 9.22, so it joins c₂. Similarly (8, 9) and (9, 8) are slightly closer to c₂. Clusters: A = {(1, 1), (2, 1)}, B = {(1, 2), (8, 8), (8, 9), (9, 8)}.

**Iteration 1, update.** c₁ = mean of A = (1.5, 1). c₂ = mean of B = ((1 + 8 + 8 + 9)/4, (2 + 8 + 9 + 8)/4) = (6.5, 6.75).

**Iteration 2, assign.** (1, 2) is now at distance √(0.25 + 1) = 1.12 from c₁ and about 7.3 from c₂, so it moves to A. The others stay. A = {(1, 1), (1, 2), (2, 1)}, B = {(8, 8), (8, 9), (9, 8)}.

**Iteration 2, update.** c₁ = (4/3, 4/3) = (1.33, 1.33), c₂ = (25/3, 25/3) = (8.33, 8.33).

**Iteration 3.** No point changes cluster, so the algorithm has converged.

**What it minimised.** k-means minimises the **inertia**, the within-cluster sum of squared distances to the centroid:

J = Σₖ Σ_{i in cluster k} ‖xᵢ − μₖ‖²,

where μₖ is the centroid of cluster k and ‖·‖ is Euclidean length. For the final solution: (1, 1) contributes (1/3)² + (1/3)² = 0.222, (1, 2) contributes (1/3)² + (2/3)² = 0.556, and (2, 1) also 0.556. Cluster A totals 1.333 and B, by symmetry, the same, so J = 2.667. Each assign step and each update step can only lower J, which is why the algorithm always converges. But it converges to a **local** minimum that depends on the starting centres. scikit-learn's KMeans uses the k-means++ initialisation, which spreads the initial centres out. Since version 1.4 it runs only once by default (n_init='auto' means one run with k-means++); set n_init=10 to run ten restarts and keep the solution with the lowest inertia.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><text x="40" y="22" fill="currentColor" stroke="none" font-weight="bold">After iteration 1</text><path d="M40 270H290M40 270V30"/><text x="280" y="288" fill="currentColor" stroke="none">x₁</text><text x="20" y="40" fill="currentColor" stroke="none">x₂</text><circle cx="65" cy="245" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="90" cy="245" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="65" cy="220" r="6" fill="var(--fig-accent-2)" stroke="none"/><circle cx="240" cy="70" r="6" fill="var(--fig-accent-2)" stroke="none"/><circle cx="240" cy="45" r="6" fill="var(--fig-accent-2)" stroke="none"/><circle cx="265" cy="70" r="6" fill="var(--fig-accent-2)" stroke="none"/><path d="M71.5 239L83.5 251M83.5 239L71.5 251" stroke-width="3"/><path d="M196.5 95L208.5 107M208.5 95L196.5 107" stroke-width="3"/><text x="96" y="232" fill="currentColor" stroke="none">c₁ = (1.5, 1)</text><text x="120" y="122" fill="currentColor" stroke="none">c₂ = (6.5, 6.75)</text><text x="76" y="200" fill="currentColor" stroke="none">(1, 2) still in B</text><text x="360" y="22" fill="currentColor" stroke="none" font-weight="bold">Converged (iteration 3)</text><path d="M360 270H610M360 270V30"/><text x="600" y="288" fill="currentColor" stroke="none">x₁</text><text x="340" y="40" fill="currentColor" stroke="none">x₂</text><circle cx="385" cy="245" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="410" cy="245" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="385" cy="220" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="560" cy="70" r="6" fill="var(--fig-accent-2)" stroke="none"/><circle cx="560" cy="45" r="6" fill="var(--fig-accent-2)" stroke="none"/><circle cx="585" cy="70" r="6" fill="var(--fig-accent-2)" stroke="none"/><path d="M387.3 230.7L399.3 242.7M399.3 230.7L387.3 242.7" stroke-width="3"/><path d="M562.3 55.7L574.3 67.7M574.3 55.7L562.3 67.7" stroke-width="3"/><text x="418" y="232" fill="currentColor" stroke="none">c₁ = (1.33, 1.33)</text><text x="470" y="108" fill="currentColor" stroke="none">c₂ = (8.33, 8.33)</text><text x="420" y="160" fill="currentColor" stroke="none">inertia J = 2.667</text></svg>', caption: 'k-means on six points from a poor start. Colours show cluster membership and crosses the centroids. After the first update, (1, 2) is still assigned to the far cluster; one more assign-update cycle fixes it and the algorithm converges.' },
        check: { q: 'In k-means, what does the update step do?', options: ['Assigns every point to its nearest centroid', 'Moves each centroid to the mean of its points', 'Increases k by one when clusters are too big', 'Removes outliers that are far from all centroids'], answer: 1, why: 'The update step recomputes each centroid as the mean of its cluster. For a fixed assignment, the mean is the point that minimises the sum of squared distances, so this step never increases inertia.' } },

      { h: 'How many clusters, and when k-means fails', md: `Inertia always falls as k grows; with k = n it is zero. So you cannot pick k by minimising inertia. Two common aids:

**The elbow.** Plot inertia against k and look for the point where adding clusters stops helping much. Often there is no clear elbow, so treat it as a hint.

**The silhouette score.** For each point i, let a be its mean distance to the other points in its own cluster and b its mean distance to the points of the nearest other cluster. Its silhouette is

s = (b − a) / max(a, b),

which ranges from −1 (probably in the wrong cluster) through 0 (on a boundary) to 1 (well inside a tight, separated cluster). For the point (1, 1) in the final solution above, a = (1 + 1)/2 = 1, and its distances to the other cluster are 9.90, 10.63 and 10.63, so b = 10.39 and s = (10.39 − 1) / 10.39 = 0.90. The silhouette score of a clustering is the mean over all points; choose the k that maximises it, and look at the per-cluster values too.

In practice the decisive criterion is often external: marketing can design five campaigns, not twelve, or clinicians recognise three subtypes as meaningful. Also check **stability**: rerun with different seeds and on bootstrap samples. Clusters that dissolve when the data are perturbed are not worth naming.

**When k-means is the wrong tool.** Because it assigns points to the nearest mean, k-means carves space into convex regions and works best for compact, roughly spherical clusters of similar size. It fails on two crescents, on rings, on clusters of very different densities or sizes, and on data with many outliers, which drag the means. It also forces every point into some cluster, which is wrong when much of the data is background noise. Alternatives:

- **Gaussian mixture models** allow elliptical clusters of different sizes and give soft, probabilistic memberships.
- **Hierarchical (agglomerative) clustering** builds a tree of merges you can cut at any level and visualise as a dendrogram; it is standard for gene-expression heat maps.
- **DBSCAN**, next.`,
        check: { q: 'Two clusterings have mean silhouette scores of 0.71 (k = 4) and 0.52 (k = 6). What can you conclude?', options: ['k = 6 is always better, because it gives more detail', 'k = 4 gives tighter, better-separated clusters here', 'Silhouette scores cannot compare different values of k', 'The data must have exactly four true clusters in them'], answer: 1, why: 'Higher silhouette means points are closer to their own cluster than to others. It is evidence, not proof, of structure, and practical needs can still decide.' } },

      { h: 'DBSCAN: clusters as dense regions', md: `**DBSCAN** (density-based spatial clustering of applications with noise, Ester and colleagues, 1996) defines clusters as regions where points are packed densely, separated by sparse regions. It has two parameters: a radius ε (eps) and a count min_samples.

- A **core point** has at least min_samples points (counting itself) within distance ε.
- A **border point** is within ε of a core point but is not itself core.
- A **noise point** is neither. It gets the label −1.

Clusters grow by connecting core points that are within ε of each other, and attaching their border points. The procedure finds clusters of any shape, as long as they are dense and connected, and it decides the number of clusters itself.

**A small example.** One-dimensional points 1, 2, 3, 10, 11, 12, 30 with ε = 1.5 and min_samples = 3. The point 2 has neighbours 1, 2, 3 within 1.5: three points, so it is core. Points 1 and 3 each have only two (themselves and 2), so they are border points of 2's cluster. Likewise 11 is core and 10 and 12 are its borders. The point 30 has only itself: noise. Result: two clusters, {1, 2, 3} and {10, 11, 12}, and one noise point.

**Choosing ε.** A standard heuristic: for each point compute the distance to its k-th nearest neighbour (k = min_samples), sort these distances and plot them. The curve bends sharply where typical within-cluster distances end; that bend is a good ε.

**Limitations.** One ε for the whole dataset fails when clusters have very different densities. HDBSCAN, available in scikit-learn since version 1.3, extends the idea across many densities and is usually the better modern default for density-based clustering. Both need scaled features, and both suffer, like all distance methods, in very high dimensions where distances between all pairs become similar.

In industry, density-based methods are popular for geospatial data (finding hotspots of taxi pickups or disease cases, where shapes follow streets and borders) and for anomaly detection, where the noise label is the output you care about.`,
        check: { q: 'With ε = 1.5 and min_samples = 3, how does DBSCAN label the point 30 in the example?', options: ['As a core point of a third cluster', 'As a border point of {10, 11, 12}', 'As noise (−1)', 'It joins the nearest cluster'], answer: 2, why: 'Within 1.5 of 30 there is only 30 itself, fewer than 3 points, and it is not within ε of any core point. DBSCAN labels it noise instead of forcing it into a cluster.' } },

      { h: 'Principal component analysis, worked by hand', md: `**PCA** finds new axes, the principal components, that are linear combinations of the original features, are orthogonal to each other, and capture as much variance as possible in order: the first component is the direction along which the data vary most, the second is the direction of greatest remaining variance at right angles to the first, and so on. Keeping the first few components gives the best linear low-dimensional approximation of the data in the least-squares sense.

**The recipe.** Centre each feature (subtract its mean), usually also scale it. Compute the covariance matrix C. Its eigenvectors are the principal directions, and its eigenvalues are the variances along them.

**By hand.** Four points, already centred: (−2, −1), (−1, −1), (1, 1), (2, 1). With n − 1 = 3 in the denominator:

- var(x₁) = (4 + 1 + 1 + 4) / 3 = 10/3 = 3.333
- var(x₂) = (1 + 1 + 1 + 1) / 3 = 4/3 = 1.333
- cov(x₁, x₂) = (2 + 1 + 1 + 2) / 3 = 6/3 = 2

so C = [[3.333, 2], [2, 1.333]]. The eigenvalues λ solve det(C − λI) = 0, that is λ² − (trace)λ + det = 0, with trace = 4.667 and det = 3.333 × 1.333 − 2² = 0.444:

λ = (4.667 ± √(4.667² − 4 × 0.444)) / 2 = (4.667 ± 4.472) / 2,

giving λ₁ = 4.569 and λ₂ = 0.097. The first eigenvector satisfies (3.333 − 4.569) v₁ + 2 v₂ = 0, so v₂ = 0.618 v₁; normalised to length one, v = (0.851, 0.526).

**Explained variance.** The total variance is the trace, 4.667. The first component carries 4.569 / 4.667 = 97.9% of it. These four points lie almost on a line, and one number per point describes them almost perfectly.

**Scores.** Project each centred point onto v: (−2, −1) · (0.851, 0.526) = −2.227; similarly −1.376, 1.376 and 2.227. These scores are the new one-dimensional feature. Their variance, (2 × 2.227² + 2 × 1.376²) / 3 = 4.569, equals λ₁, as it must.

In practice PCA is computed with the **singular value decomposition** of the centred data matrix, X = U S Vᵀ, which is numerically more stable than forming C. The rows of Vᵀ are the components and the eigenvalues are S² / (n − 1). The sign of each component is arbitrary: (−0.851, −0.526) is an equally valid answer, and libraries differ.`,
        check: { q: 'A PCA on 50 standardised features gives eigenvalues whose first three sum to 30. What fraction of variance do the first three components explain?', options: ['30%', '60%', '6%', 'It cannot be determined'], answer: 1, why: 'With standardised features each has variance 1, so total variance is 50. The first three explain 30 / 50 = 60%.' } },

      { h: 'PCA, t-SNE and UMAP in code', md: `~~~python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE

Xs = StandardScaler().fit_transform(X)          # always scale for distance methods

pca = PCA(n_components=0.95)                    # keep enough components for 95% variance
Z = pca.fit_transform(Xs)
print(pca.n_components_, pca.explained_variance_ratio_.cumsum())

for k in range(2, 8):
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
    print(k, round(silhouette_score(Z, labels), 3))

# Choose eps from the data: the distance from each point to its 10th neighbour.
from sklearn.neighbors import NearestNeighbors
d10 = NearestNeighbors(n_neighbors=10).fit(Xs).kneighbors(Xs)[0][:, -1]
eps = np.percentile(d10, 90)                     # the bend of the sorted curve is a good eps
db = DBSCAN(eps=eps, min_samples=10).fit(Xs)
print(round(eps, 2), (db.labels_ == -1).mean())  # fraction labelled noise

emb = TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(Xs)
~~~

**Choosing eps.** Never guess it. Distances grow with the number of features: on the 30 standardised features of scikit-learn's breast cancer data, eps = 0.5 labels every single point as noise, while the 90th percentile of the 10th-neighbour distance (about 4.8) labels about 10% as noise and finds one dense group. Sort the k-distances, plot them, and take eps near the bend.

**Using PCA well.** Read the cumulative explained-variance curve: if two components explain 80% of the variance, a 2-D scatter is a faithful picture; if they explain 15%, it is not. Look at the **loadings** (pca.components_) to name components: a first component with similar positive loadings on every purchase category is "overall spend". PCA is unsupervised, so the directions of greatest variance are not necessarily the ones that predict your target; check with cross-validation before using components as model features, and fit the PCA inside the Pipeline when you do.

**t-SNE and UMAP** are non-linear methods for visualisation. Each builds a graph of which points are near neighbours in the original space and then arranges points in 2-D so that the neighbour relationships are preserved. They reveal clusters that PCA flattens, which is why single-cell biologists use them for every dataset. They come with strict reading rules:

- **Local structure is meaningful; global structure is not reliable.** Distances between clusters, cluster sizes and the empty space in the plot do not mean what they appear to mean.
- **Hyperparameters change the picture.** t-SNE's perplexity and UMAP's n_neighbors and min_dist set the scale of "neighbourhood". Try several values before believing a pattern.
- **They are for looking, not for features.** t-SNE has no transform for new points. UMAP (the separate umap-learn package) does, but clustering or modelling on a 2-D embedding throws away information.

A good workflow: standardise, run PCA to 20 to 50 components to remove noise and speed things up, then run t-SNE or UMAP on the components for the picture, and cluster in the PCA space or the original space rather than the 2-D plot.`,
        check: { q: 'In a t-SNE plot, cluster A is drawn far from cluster B and close to cluster C. What can you safely conclude?', options: ['A is more similar to C than to B in the original space', 'Points in a cluster are neighbours; gaps between them are not', 'A has more points than C, so t-SNE draws it nearer the centre', 'The data have exactly three clusters, one for each group seen'], answer: 1, why: 't-SNE preserves neighbourhoods, not global distances or sizes. Between-cluster layout can change with perplexity and the random seed.' } },

      { h: 'Where unsupervised learning is used', md: `**Customer segmentation.** Retailers and banks cluster customers on recency, frequency, monetary value and product mix to design offers per segment. The winning segmentation is usually the one marketing can act on and that remains stable from quarter to quarter, not the one with the best silhouette.

**Patient subtyping.** Clustering of gene-expression profiles produced molecular subtypes of several cancers, and clustering of routinely collected clinical variables is used to propose subphenotypes in syndromes such as sepsis. These findings become credible only when the subtypes replicate in independent cohorts and differ in outcomes or treatment response, which is a useful standard for any clustering result you present.

**Anomaly detection.** Points labelled noise by DBSCAN, points far from every k-means centroid, or rows with a large PCA reconstruction error (the part of a row not explained by the main components) are candidates for fraud, sensor faults or data-entry errors.

**Compression and denoising.** PCA reduces hundreds of correlated sensor channels or spectral measurements to a handful of components before modelling, and is the basis of eigenfaces in the history of face recognition and of many chemometrics methods.

**Exploration.** Before any supervised project, a PCA plot coloured by a few known variables (site, scanner, batch, date) is one of the fastest ways to spot **batch effects**: if samples cluster by the hospital they came from rather than by disease, your supervised model will learn the hospital.` },
    ],
    caseStudy: { title: 'Segmenting a subscription business', domain: 'business', md: `*The figures in this case are illustrative.*

A streaming service with 1.2 million subscribers wants to tailor retention offers. The analytics team builds one row per subscriber with 14 features from the last 90 days: hours watched, active days, share of viewing by six genres, share on mobile, number of profiles, months since joining, plan price, number of support contacts and the change in hours compared with the previous 90 days.

Several features are skewed, so hours watched and support contacts are log-transformed before standardising everything. PCA shows that the first four components explain 71% of the variance. The first loads on hours watched and active days ("engagement"), the second contrasts children's content with drama ("household type"), the third is mobile share, and the fourth is the recent change in viewing.

The team runs k-means on the first six components (82% of variance) for k from 2 to 10, with 20 restarts each. Silhouette scores are modest throughout, peaking at 0.31 for k = 5, which is typical for behavioural data, where customers vary continuously rather than falling into crisp groups. They check stability by refitting on 20 bootstrap samples: four of the five segments are reproduced with more than 85% of members agreeing, while the fifth splits and merges between runs. They merge it, ending with four segments:

1. Heavy family households (31%): many profiles, high children's share, low churn.
2. Binge drama watchers (24%): high hours concentrated in a few weeks, churn rises after a series ends.
3. Light mobile users (29%): low hours, mostly on phones, the highest churn rate at 6.1% per month.
4. Declining veterans (16%): long tenure, viewing down 40% compared with the previous quarter.

DBSCAN on the same components labels 0.8% of subscribers as noise. Most turn out to be shared or resold accounts with unusual numbers of devices, a finding passed to the fraud team.

Marketing designs one offer per segment. In a randomised test, the segment-specific offer for light mobile users reduced their monthly churn from 6.1% to 5.4%, while a single generic offer to a control group of the same segment reduced it only to 5.9%. The segmentation is refitted quarterly, and the team tracks how many customers change segment between refits as a health check.` },
    mistakes: [
      'Clustering unscaled features, so the feature with the largest units decides everything. Standardise, and log-transform skewed features first.',
      'Choosing k by minimising inertia, which always prefers more clusters. Use silhouette, stability and the business need.',
      'Using k-means on non-convex, very unequal or noisy clusters. Try Gaussian mixtures, hierarchical clustering or (H)DBSCAN.',
      'Reading distances between clusters or cluster sizes from a t-SNE or UMAP plot. Only local neighbourhoods are reliable.',
      'Assuming the top principal components are the most predictive. PCA ignores the target; validate any PCA-based model with cross-validation and fit PCA inside the Pipeline.',
      'Naming and acting on clusters that do not survive a change of seed or a bootstrap sample.',
    ],
    interview: [
      { q: 'Walk me through the k-means algorithm and what it optimises.', a: 'Initialise k centroids, ideally with k-means++. Repeat: assign each point to the nearest centroid, then move each centroid to the mean of its points, until assignments stop changing. It minimises the within-cluster sum of squared Euclidean distances (inertia). Each step cannot increase inertia, so it converges, but only to a local minimum, so we run several initialisations and keep the best.' },
      { q: 'How do you choose the number of clusters?', a: 'Combine evidence: the elbow in inertia, the mean silhouette score and per-cluster silhouettes, stability across seeds and bootstrap samples, and whether the segments are interpretable and actionable. For Gaussian mixtures, information criteria such as BIC are available. Ultimately the clusters have to be useful, so the stakeholder’s capacity to act on them matters.' },
      { q: 'What does PCA do, and what are its limitations?', a: 'It finds orthogonal linear directions of maximum variance by eigendecomposition of the covariance matrix or SVD of the centred data, and projects onto the top components. Limitations: it is linear, sensitive to scaling and outliers, ignores the target, and components can be hard to interpret. It is still excellent for decorrelation, compression, denoising and a first look at the data.' },
      { q: 'When would you use DBSCAN rather than k-means?', a: 'When clusters may have arbitrary shapes, when I do not know the number of clusters, or when there is background noise that should not be forced into a cluster, for example geospatial hotspots or anomaly detection. It needs a sensible eps, chosen with a k-distance plot, and struggles when cluster densities differ a lot, where HDBSCAN is better.' },
      { q: 'A colleague clusters cells on a UMAP embedding and reports that cluster X is far from all others. How do you respond?', a: 'UMAP preserves local neighbourhoods but not global distances, so the gap may be an artefact of the parameters. I would cluster in the PCA or original space, check whether the result is stable across n_neighbors and min_dist settings, and look at marker features directly. If cluster X is real it should be distinct in those analyses too.' },
    ],
    keyPoints: [
      'Clustering assigns invented group labels; dimensionality reduction creates a few new features. Both depend on a distance, so scaling matters.',
      'k-means alternates assign and update steps and minimises within-cluster squared distance; it finds a local minimum, so use k-means++ and restarts.',
      'Pick k with silhouette, stability and practical need, not raw inertia.',
      'DBSCAN finds dense regions of any shape and labels sparse points as noise; HDBSCAN handles varying densities.',
      'PCA takes eigenvectors of the covariance matrix; eigenvalues are variances, and their shares are the explained-variance ratios.',
      't-SNE and UMAP are for visualising neighbourhoods; do not read global distances or cluster sizes from them.',
    ],
    quiz: [
      { q: 'Points 0, 2, 10, 12 and initial centroids 0 and 2. What are the centroids after one assign-update cycle of k-means?', options: ['0 and 2', '1 and 11', '0 and 8', '6 and 6'], answer: 2, why: '0 is nearest to 0; 2, 10 and 12 are nearest to 2. New centroids: 0 and (2 + 10 + 12) / 3 = 8. A second cycle would give 1 and 11.' },
      { q: 'Why does every k-means iteration either lower or keep the inertia?', options: ['Because k-means is a gradient method with a small enough step', 'Each step minimises inertia while holding the other one fixed', 'Because the data are scaled first, so inertia cannot grow', 'It does not: inertia can increase between two iterations'], answer: 1, why: 'It is coordinate descent: each step solves its sub-problem exactly, so the objective cannot go up.' },
      { q: 'A point has mean distance 2 to its own cluster and 3 to the nearest other cluster. What is its silhouette?', options: ['0.33', '0.67', '−0.33', '1.5'], answer: 0, why: 's = (b − a) / max(a, b) = (3 − 2) / 3 = 0.33. A positive but small value: the point is closer to its own cluster, but not by much.' },
      { q: 'A covariance matrix is diagonal with entries 9 and 1. What are the principal components and explained-variance ratios?', options: ['The original axes, with 90% and 10%', 'The diagonal directions, with 50% each', 'The original axes, with 75% and 25%', 'They cannot be determined'], answer: 0, why: 'A diagonal covariance means the features are uncorrelated, so the eigenvectors are the original axes and the eigenvalues are 9 and 1, giving 9/10 and 1/10.' },
      { q: 'You run PCA on unscaled data where one feature is annual income in euros and the others are ratios between 0 and 1. What will the first component be?', options: ['A balanced mix of all of the features', 'Almost exactly the income axis', 'The ratio with the largest mean value', 'A random direction, different each run'], answer: 1, why: 'PCA maximises variance, and income’s variance in euros squared is enormous compared with the ratios. Standardise first unless the units are genuinely comparable.' },
      { q: 'Which method is the best fit for finding hotspots of ambulance calls on a city map while ignoring scattered isolated calls?', options: ['k-means with k = 10 on the coordinates', 'PCA on the latitude and longitude columns', 'DBSCAN or HDBSCAN on the locations', 't-SNE on the call times and places'], answer: 2, why: 'Hotspots follow streets and neighbourhoods rather than spheres, their number is unknown, and isolated calls should be noise. Density-based clustering fits all three needs.' },
      { q: 'Why is running PCA before t-SNE a common workflow?', options: ['t-SNE requires exactly 50 input dimensions before it will run', 'PCA strips noise and speeds up the neighbour search', 'PCA makes t-SNE fully deterministic from one run to the next', 'It makes t-SNE preserve the global distances between clusters'], answer: 1, why: 'The top components keep most of the signal and discard low-variance noise, which improves and speeds up the neighbour graph that t-SNE builds.' },
    ],
    practice: { type: 'code',
      prompt: `Implement k-means and PCA from scratch with numpy, then use scikit-learn to choose k.

1. **kmeans(X, centers, n_iter=100)**: start from the given initial centres (a k × d array) and alternate assign and update steps until assignments stop changing or n_iter is reached. Assign ties to the lower-numbered centre (np.argmin does this). If a cluster becomes empty, keep its previous centre. Return (labels, centers, inertia).
2. **pca(X, k)**: centre X, compute the SVD, and return (scores, components, ratio): scores is the n × k projection, components the k × d matrix of directions (rows), and ratio the explained-variance ratio of the first k components.
3. **best_k(X, ks)**: for each k in ks fit KMeans(n_clusters=k, n_init=10, random_state=0) and return the k with the highest silhouette_score.

The tests use the six points and the four centred points from the lesson, then compare with scikit-learn.`,
      starter: `import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def kmeans(X, centers, n_iter=100):
    pass

def pca(X, k):
    pass

def best_k(X, ks):
    pass
`,
      tests: `import numpy as np
from sklearn.decomposition import PCA
from sklearn.datasets import make_blobs
P = np.array([[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8]], dtype=float)
labels, C, J = kmeans(P, np.array([[1.0, 1.0], [1.0, 2.0]]))
assert list(labels) == [0, 0, 0, 1, 1, 1], labels
assert np.allclose(C, [[4 / 3, 4 / 3], [25 / 3, 25 / 3]])
assert abs(J - 8 / 3) < 1e-9
l1, C1, _ = kmeans(P, np.array([[1.0, 1.0], [1.0, 2.0]]), n_iter=1)
assert np.allclose(C1, [[1.5, 1.0], [6.5, 6.75]]), 'one iteration = one assign + one update'
Q = np.array([[-2, -1], [-1, -1], [1, 1], [2, 1]], dtype=float)
S, V, r = pca(Q, 1)
assert np.allclose(np.abs(V[0]), [0.85065081, 0.52573111], atol=1e-6)
assert abs(r[0] - 0.97915742) < 1e-6
assert np.allclose(np.abs(S[:, 0]), [2.22703273, 1.37638192, 1.37638192, 2.22703273], atol=1e-6)
rng = np.random.default_rng(0); X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5)) + 3
S2, V2, r2 = pca(X, 3); sk = PCA(3).fit(X)
assert np.allclose(r2, sk.explained_variance_ratio_) and np.allclose(np.abs(S2), np.abs(sk.transform(X)), atol=1e-8)
Xb, _ = make_blobs(n_samples=400, centers=4, cluster_std=1.0, random_state=3)
assert best_k(Xb, [2, 3, 4, 5, 6]) == 4
print('All tests passed!')
`,
    },
    reading: [
      { title: 'An Introduction to Statistical Learning (chapter 12, Unsupervised Learning)', by: 'James, Witten, Hastie, Tibshirani', note: 'PCA, k-means and hierarchical clustering with careful discussion of practical issues.' },
      { title: 'A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise', by: 'Ester, Kriegel, Sander, Xu (KDD 1996)', note: 'The original DBSCAN paper; short and readable.' },
      { title: 'Visualizing Data using t-SNE', by: 'Laurens van der Maaten and Geoffrey Hinton (JMLR, 2008)', note: 'The t-SNE paper, with the intuition behind preserving neighbourhoods.' },
      { title: 'UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction', by: 'Leland McInnes, John Healy, James Melville (2018)', note: 'The UMAP paper and the basis of the umap-learn library.' },
    ],
  },
  'ml-2-5': {
    minutes: 55,
    objectives: [
      'Classify a point with k-nearest neighbours by hand and explain how k trades bias for variance',
      'Apply Bayes’ rule with the naive independence assumption, including Laplace smoothing, to score a document',
      'Explain the maximum-margin idea, support vectors and the role of C in a soft-margin SVM',
      'Show with a small calculation why a kernel computes an inner product in a feature space without building it',
      'Choose between k-NN, Naive Bayes, logistic regression and SVMs for a given dataset and justify the choice',
    ],
    prerequisites: ['ml-2-1', 'ml-2-2', 'ml-2-3'],
    sections: [
      { h: 'Three classic ideas', md: `Logistic regression draws a linear boundary by modelling the log-odds. This lesson covers three other classifiers that every practitioner should know, each built on a different idea:

- **k-nearest neighbours** stores the training data and predicts by looking at the most similar examples. It learns nothing at training time and does all its work at prediction time.
- **Naive Bayes** models how the features are generated within each class, then inverts that model with Bayes' rule. It is a **generative** classifier, whereas logistic regression is **discriminative**: it models P(y | x) directly.
- **Support vector machines** look for the boundary with the widest possible gap between the classes, and use kernels to make that boundary non-linear without ever computing non-linear features explicitly.

None of them is usually the top performer on large tabular datasets today, where gradient-boosted trees dominate. But each still wins in specific situations: k-NN for small problems with a meaningful distance and for retrieval, Naive Bayes for text with little training data and strict speed limits, SVMs for medium-sized, high-dimensional problems. And each idea lives on in modern systems: nearest-neighbour search is the core of vector databases and retrieval-augmented generation, Naive Bayes is the textbook example of generative modelling, and kernels connect to Gaussian processes and to the theory of neural networks.` },

      { h: 'k-nearest neighbours, by hand', md: `To classify a new point, find the k training points closest to it and take a majority vote of their labels. For regression, average their values.

**Example.** Six training points with two features: A (1, 1) red, B (2, 4) blue, C (4, 4) blue, D (5, 1) red, E (3, 1) red, F (1, 4) red. Classify the query q = (3, 3).

Euclidean distances from q:

- B: √((3 − 2)² + (3 − 4)²) = √2 = 1.41
- C: √(1 + 1) = 1.41
- E: √(0 + 4) = 2.00
- F: √(4 + 1) = 2.24
- A: √(4 + 4) = 2.83
- D: √(4 + 4) = 2.83

With **k = 1** the nearest neighbours are B and C, tied, both blue: predict blue. With **k = 3** the neighbours are B, C, E: two blue, one red, predict blue. With **k = 5** they are B, C, E, F and one of A or D: two blue, three red, predict red.

The same point gets different answers, and that is the bias-variance trade-off in its plainest form. Small k follows the data closely: a single mislabelled neighbour changes the answer, so variance is high. Large k smooths over a wide region: it is stable, but it can wash out real local structure, so bias is high. With k = n every point is predicted as the majority class. Choose k by cross-validation; odd values avoid ties in binary problems.

**Distance-weighted voting** (weights='distance' in scikit-learn) lets closer neighbours count more, with weight 1/d, which reduces the sensitivity to k.

**The formal model.** For a query x, let N_k(x) be its k nearest training points. The predicted probability of class c is

P̂(y = c | x) = (1/k) Σ_{i in N_k(x)} 1[yᵢ = c],

the fraction of neighbours with label c, where 1[·] is 1 when the condition holds and 0 otherwise.`,
        check: { q: 'In the example, why does k = 5 predict red while k = 3 predicts blue?', options: ['Red points are closer', 'The two closest points are blue, but three of the five closest are red, so a wider neighbourhood changes the majority', 'k = 5 uses a different distance', 'It is a tie broken at random'], answer: 1, why: 'B and C (blue) are nearest, E is third, and F plus A or D come next. A larger k averages over a wider region where red points are the majority.' } },

      { h: 'What makes k-NN work or fail', md: `**Scaling is not optional.** k-NN is only as good as its distance. If one feature is income in euros and another is age in years, income decides every neighbour. Standardise features inside a Pipeline, or choose a distance that reflects domain knowledge (cosine similarity for text embeddings, Haversine distance for latitude and longitude).

**The curse of dimensionality.** In high dimensions, distances concentrate: the nearest and the farthest neighbours end up almost the same distance away, so "nearest" carries little information. One way to see the problem: to capture 10% of uniformly spread data in a neighbourhood shaped like a cube in 10 dimensions, the cube's side must span 0.1^(1/10) = 79% of the range of every feature. The neighbourhood is no longer local. k-NN works best with a modest number of informative features, or after reducing dimension with PCA or with learned embeddings.

**Cost at prediction time.** Training is instant, but a naive prediction compares the query with all n training points, costing O(n·d). Tree structures (KD-trees, ball trees) help in low dimensions. At scale, systems use approximate nearest-neighbour indexes such as HNSW graphs, which return almost-nearest neighbours in milliseconds among millions or billions of vectors. This is exactly what a vector database does in a retrieval-augmented generation system.

**Where k-NN shines.** Recommendation ("customers similar to you bought"), case-based reasoning ("find the ten most similar past patients"), imputation (KNNImputer), anomaly detection (points far from all neighbours) and as a quick, assumption-free baseline. In medicine, similar-patient retrieval is attractive because clinicians can inspect the neighbours themselves, which is a form of explanation they trust.`,
        check: { q: 'You apply k-NN to 2,000 standardised features, of which 10 are informative. Accuracy is poor. What is the most likely reason?', options: ['k is odd', 'Distances are dominated by the 1,990 noise features, so nearest neighbours are close to random', 'k-NN cannot handle 2,000 features at all', 'The data need to be min-max scaled instead'], answer: 1, why: 'Each irrelevant feature adds noise to the distance. With 1,990 of them, neighbours are chosen almost at random. Feature selection, PCA or learned embeddings are needed.' } },

      { h: 'Naive Bayes, worked by hand', md: `Bayes' rule turns a model of how features arise in each class into a classifier:

P(y = c | x) = P(x | y = c) P(y = c) / P(x).

Here P(y = c) is the **prior**, the share of class c before seeing the features; P(x | y = c) is the **likelihood** of the features given the class; P(x) is the same for every class, so for choosing a class it can be ignored and the posteriors normalised at the end.

The difficulty is P(x | y), a joint distribution over many features. Naive Bayes makes the bold assumption that features are **conditionally independent given the class**, so the likelihood factorises:

P(x | y = c) = Πⱼ P(xⱼ | y = c).

Each factor is easy to estimate from counts.

**A spam filter.** In the training mail, 40% of messages are spam. The word "free" appears in 30% of spam and 2% of legitimate (ham) messages; "meeting" appears in 5% of spam and 20% of ham. A new message contains both words. Ignoring other words for simplicity:

- spam score = 0.4 × 0.30 × 0.05 = 0.0060
- ham score = 0.6 × 0.02 × 0.20 = 0.0024

Normalising, P(spam | message) = 0.0060 / (0.0060 + 0.0024) = 0.714. "Free" pushes strongly toward spam (a likelihood ratio of 15), "meeting" pushes toward ham (a ratio of 4), and the prior adds a little toward ham.

**Laplace smoothing.** Suppose "invoice" never appeared in any ham message in training. Its estimated probability under ham is 0, and a single occurrence would make every legitimate message containing it impossible, whatever the other words say. The fix is to add a pseudo-count α (usually 1) to every count. For the multinomial model, with Nⱼc the number of times word j appears in class c, N_c the total word count in class c and V the vocabulary size:

P(word j | c) = (Nⱼc + α) / (N_c + α V).

If ham has 5,000 words in total, the vocabulary has 1,000 words and "invoice" never appeared, its smoothed probability is (0 + 1) / (5,000 + 1,000) = 1/6,000 = 0.00017: small, but not fatal.

**In practice** you sum log-probabilities instead of multiplying probabilities, because products of hundreds of small numbers underflow. scikit-learn offers MultinomialNB for word counts, BernoulliNB for binary presence features, ComplementNB, a variant often better on imbalanced text, and GaussianNB, which models each continuous feature with a normal distribution per class.`,
        check: { q: 'A class has 2,000 words in total, the vocabulary has 500 words, and the word "refund" appears 9 times in that class. What is its Laplace-smoothed probability with α = 1?', options: ['9 / 2,000 = 0.0045', '10 / 2,500 = 0.004', '10 / 2,000 = 0.005', '9 / 2,500 = 0.0036'], answer: 1, why: '(Nⱼc + α) / (N_c + αV) = (9 + 1) / (2,000 + 500) = 0.004.' } },

      { h: 'Why naive Bayes works despite being naive', md: `The independence assumption is almost always false. In medical text, "chest" and "pain" co-occur; in spam, "free" and "offer" do. Naive Bayes counts each piece of correlated evidence as if it were separate, so its probabilities are usually **overconfident**, pushed toward 0 and 1. Do not use them as calibrated risks without recalibration.

Yet the **ranking** and the decision are often good. Classification needs only the right class to have the highest score, not accurate probabilities, and errors from double-counting often push all classes in similar ways. A well-known comparison by Ng and Jordan (2001) showed that generative naive Bayes approaches its best error rate with fewer training examples than logistic regression, while logistic regression reaches a lower error with enough data. That is the practical rule: Naive Bayes is a strong choice with little labelled data, many features and a need for speed; with plenty of data, a discriminative model usually wins.

Training is a single pass of counting, it handles tens of thousands of features, it updates incrementally as new labelled examples arrive (partial_fit), and every prediction can be explained by listing the words with the largest log-likelihood ratios. Those properties made it the classic first spam filter and keep it useful as a baseline for text classification: triaging patient portal messages, routing support tickets, tagging clinical notes.`},

      { h: 'Support vector machines and the maximum margin', md: `If two classes can be separated by a straight line, there are infinitely many such lines. The **support vector machine** chooses the one with the largest **margin**, the widest band around the boundary that contains no training points. The intuition is that a boundary far from all training points is less likely to misclassify new points that differ slightly from them.

**The maths.** A linear classifier predicts sign(w · x + b). Scale w and b so that the closest points on either side satisfy w · x + b = +1 and −1. The distance between those two parallel lines is

margin = 2 / ‖w‖,

where ‖w‖ is the Euclidean length of w. Maximising the margin is therefore the same as minimising ‖w‖², subject to every training point being on the correct side with room to spare: yᵢ (w · xᵢ + b) ≥ 1, with labels yᵢ coded as −1 and +1. For example, if w = (3, 4), then ‖w‖ = 5 and the margin is 2/5 = 0.4.

The points that lie exactly on the margin are the **support vectors**. The solution depends only on them: you could delete every other training point and get the same boundary.

**Soft margin.** Real data overlap, so a perfect separation may not exist or may be a bad idea. The soft-margin SVM allows violations, paid for with the **hinge loss**:

minimise (1/2)‖w‖² + C Σᵢ max(0, 1 − yᵢ (w · xᵢ + b)).

The hinge term is zero for points beyond the margin on the correct side, and grows linearly for points inside the margin or on the wrong side. **C** sets the price of violations. Large C means few violations are tolerated: a narrow margin and a boundary that bends to individual points (low bias, high variance). Small C means a wide margin that ignores some points (more bias, less variance). C plays the same role as in LogisticRegression: it is the inverse of regularisation strength. Note the resemblance: an SVM is a linear model with an L2 penalty and hinge loss instead of log-loss.`,
        figure: { svg: '<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><text x="40" y="16" fill="currentColor" stroke="none" font-weight="bold">Maximum margin (linear)</text><path d="M60 280L320 20" stroke-width="2.5"/><path d="M40 260L280 20" stroke-dasharray="6 5"/><path d="M100 280L360 20" stroke-dasharray="6 5"/><circle cx="70" cy="140" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="100" cy="110" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="60" cy="220" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="180" cy="90" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="150" cy="150" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="120" cy="180" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="150" cy="150" r="11"/><circle cx="120" cy="180" r="11"/><rect x="194" y="174" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><rect x="234" y="134" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><rect x="254" y="194" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><rect x="294" y="114" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><rect x="214" y="234" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><rect x="324" y="84" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><circle cx="200" cy="180" r="11"/><circle cx="240" cy="140" r="11"/><text x="232" y="40" fill="currentColor" stroke="none">w·x + b = 0</text><text x="24" y="276" fill="currentColor" stroke="none">−1</text><text x="104" y="296" fill="currentColor" stroke="none">+1 (margin edges)</text><text x="150" y="268" fill="currentColor" stroke="none">ringed: support vectors</text><text x="400" y="16" fill="currentColor" stroke="none" font-weight="bold">Kernel idea: map x to (x, x²)</text><path d="M390 270H615"/><path d="M500 275V40"/><text x="602" y="288" fill="currentColor" stroke="none">x</text><text x="508" y="50" fill="currentColor" stroke="none">x²</text><path d="M395 204H610" stroke="var(--fig-accent)" stroke-dasharray="6 4" stroke-width="2"/><text x="540" y="198" fill="currentColor" stroke="none">x² = 3</text><circle cx="470" cy="248" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="485" cy="264.5" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="515" cy="264.5" r="6" fill="var(--fig-accent)" stroke="none"/><circle cx="530" cy="248" r="6" fill="var(--fig-accent)" stroke="none"/><rect x="404" y="66" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><rect x="419" y="126.5" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><rect x="569" y="126.5" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><rect x="584" y="66" width="12" height="12" fill="var(--fig-accent-2)" stroke="none"/><text x="400" y="296" fill="currentColor" stroke="none">inner class |x| ≤ 1, outer |x| ≥ 2.5</text></svg>', caption: 'Left: the SVM boundary (solid) sits midway between the two margin edges (dashed); only the ringed points on the edges determine it. Right: one-dimensional points that no single threshold on x separates become linearly separable after adding the feature x², with the boundary x² = 3.' },
        check: { q: 'An SVM has weight vector w = (6, 8). What is the width of its margin?', options: ['0.1', '0.2', '10', '14'], answer: 1, why: '‖w‖ = √(36 + 64) = 10, so the margin is 2 / 10 = 0.2.' } },

      { h: 'The kernel trick', md: `A linear boundary is often not enough. In the right-hand panel of the figure, one class sits near zero on a line and the other on both sides of it: no single threshold separates them. Adding the feature x² lifts the points onto a parabola, where a horizontal line separates them perfectly. The boundary x² = 3 in the new space corresponds to the two thresholds x = ±1.73 in the original space.

You could always add polynomial features by hand, but the number of features explodes: all degree-3 terms of 100 features is about 177,000 columns. The **kernel trick** avoids building them. The SVM optimisation can be rewritten (in its "dual" form) so that the data enter only through inner products xᵢ · xⱼ between pairs of points. Replace each inner product with a **kernel function** k(xᵢ, xⱼ) that equals an inner product φ(xᵢ) · φ(xⱼ) in some feature space, and the SVM becomes a linear classifier in that space without ever computing φ.

**Check it by hand.** Take the degree-2 polynomial kernel k(x, z) = (x · z)² for two-dimensional inputs. With x = (1, 2) and z = (3, 1): x · z = 3 + 2 = 5, so k = 25. Now build the feature map explicitly, φ(x) = (x₁², √2 x₁x₂, x₂²):

- φ(x) = (1, 2√2, 4)
- φ(z) = (9, 3√2, 1)
- φ(x) · φ(z) = 9 + (2√2)(3√2) + 4 = 9 + 12 + 4 = 25.

The same number, computed in two dimensions instead of three. For higher degrees and dimensions the savings become enormous.

**The RBF kernel.** The most used kernel is the radial basis function,

k(x, z) = exp(−γ ‖x − z‖²),

which equals 1 when x = z and decays toward 0 as the points move apart. γ sets how fast: for the same x and z, ‖x − z‖² = 4 + 1 = 5, so with γ = 0.5, k = e^(−2.5) = 0.082. Its implicit feature space is infinite-dimensional, yet the computation is one exponential. The resulting classifier is a weighted vote of the support vectors, each contributing a bump around itself, so it can draw boundaries of almost any shape.

**Tuning.** With an RBF SVM, tune C and γ together on a log grid with cross-validation. Large γ means narrow bumps: wiggly boundaries that can overfit. Small γ means broad bumps: smooth, nearly linear boundaries. Always standardise first, because γ is a single length scale applied to every feature.

**Cost.** Kernel SVMs need the kernel between every pair of training points, so training cost grows between quadratically and cubically with n. They are excellent up to tens of thousands of rows and impractical beyond a few hundred thousand, where linear SVMs (LinearSVC), approximate kernel features (Nystroem) or tree ensembles take over. SVC does not produce probabilities by default; probability=True fits an internal Platt scaling with extra cross-validation.`,
        check: { q: 'You fit an RBF SVM and get training accuracy 1.00 and validation accuracy 0.71. Which change is most likely to help?', options: ['Increase γ and C', 'Decrease γ and/or C', 'Remove feature scaling', 'Switch to the polynomial kernel of degree 10'], answer: 1, why: 'Perfect training accuracy with a large validation gap is overfitting. Smaller γ smooths the boundary and smaller C widens the margin, both reducing variance.' } },

      { h: 'Choosing among the classic classifiers', md: `~~~python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold

cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = {
    'logreg': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    'knn':    GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                           {'kneighborsclassifier__n_neighbors': [3, 5, 11, 21, 41]}, cv=5),
    'nb':     GaussianNB(),
    'svm':    GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                           {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': ['scale', 0.01, 0.1, 1]}, cv=5),
}
for name, m in models.items():
    print(name, cross_val_score(m, X, y, cv=cv, scoring='roc_auc').mean().round(3))
~~~

Wrapping each GridSearchCV inside cross_val_score is nested cross-validation, so the comparison is fair to models that were tuned.

A working guide:

| Situation | Good first choice |
|---|---|
| Large tabular dataset, mixed feature types | Gradient-boosted trees, with logistic regression as baseline |
| Text, few labels, need speed | Naive Bayes, then linear SVM or logistic regression on TF-IDF |
| Small to medium data, non-linear boundary, numeric features | RBF SVM |
| Meaningful similarity, need to show examples | k-NN (or approximate nearest neighbours at scale) |
| Very high-dimensional sparse data | Linear SVM or regularised logistic regression |
| Calibrated probabilities required | Logistic regression; recalibrate the others |

**Industry notes.** Linear SVMs on TF-IDF features were long a strong standard for document classification and remain a tough baseline. RBF SVMs were widely used in bioinformatics (classifying tumours from expression profiles, predicting protein properties) and in image classification before deep learning, and they are still competitive for small, carefully engineered datasets such as spectroscopy or sensor signals. Naive Bayes remains a common first spam and ticket-routing model. And nearest-neighbour search over learned embeddings powers product recommendations, duplicate detection and the retrieval step of most modern question-answering systems.` },
    ],
    caseStudy: { title: 'Routing patient portal messages', domain: 'medicine', md: `*The figures in this case are illustrative.*

A primary-care network receives about 6,000 patient portal messages a day. Nurses read each message to decide whether it needs a clinician today (urgent symptoms), a pharmacist (prescription questions), administration (appointments, forms) or routine clinical review. The informatics team wants a model to pre-sort the queue, with a nurse still reviewing every message.

They have 12,000 labelled messages from a three-week audit: 9% urgent, 27% pharmacy, 41% admin, 23% routine. Each message becomes a TF-IDF vector over a 20,000-word vocabulary of unigrams and bigrams, fitted inside a Pipeline. They compare four models with stratified 5-fold cross-validation, using macro-averaged F1 so the small urgent class counts as much as admin:

- Complement Naive Bayes: macro F1 0.74, training under 1 second.
- Logistic regression (L2, C tuned): 0.79.
- Linear SVM (LinearSVC, C tuned): 0.80.
- k-NN on the TF-IDF vectors with cosine distance (k = 15): 0.66.

k-NN struggles because short messages share few words, so cosine similarities are noisy in a 20,000-dimensional space. An RBF SVM was tried on a subsample and gave no improvement over the linear SVM, which is common for high-dimensional text, where the classes are already close to linearly separable.

The urgent class drives the decision. At the default operating point the linear SVM catches 83% of urgent messages. The clinical lead wants at least 95%, accepting more false alarms. LinearSVC gives decision scores, not probabilities, so the team calibrates them with CalibratedClassifierCV and lowers the urgent threshold until cross-validated urgent recall reaches 95%. At that point 30% of messages flagged urgent are actually urgent, against 9% in the unsorted queue, and the urgent queue receives about 1,700 messages a day instead of the 540 true urgent ones, still far fewer than 6,000.

Before deployment, the team keeps Naive Bayes as a monitoring baseline. It retrains in seconds each night with partial_fit on newly labelled messages, and a sudden gap between its predictions and the SVM's is used as an early signal that message patterns have changed, as happened in a test week that included a seasonal vaccination campaign.` },
    mistakes: [
      'Running k-NN or an SVM on unscaled features. Both depend on distances or inner products; put a StandardScaler in the Pipeline.',
      'Using k-NN with hundreds of weakly informative features, where distances stop being meaningful. Reduce dimension or select features first.',
      'Treating Naive Bayes probabilities as calibrated risks. They are typically overconfident; recalibrate or use only the ranking.',
      'Forgetting Laplace smoothing, so a word unseen in one class makes that class impossible.',
      'Tuning C and γ of an RBF SVM separately, or on a linear grid. Tune them together on log scales with cross-validation.',
      'Training a kernel SVM on millions of rows. Use a linear SVM, kernel approximation or tree ensembles at that scale.',
    ],
    interview: [
      { q: 'What is the kernel trick?', a: 'Many algorithms, including the SVM in its dual form, use the data only through inner products between pairs of points. A kernel function computes the inner product of two points after a feature mapping φ without constructing φ, for example (x·z)² equals the inner product of all degree-2 monomials. This lets an SVM learn a linear boundary in a very high, even infinite, dimensional space at the cost of computing kernel values, which gives non-linear boundaries in the original space.' },
      { q: 'Why is Naive Bayes called naive, and why does it still work?', a: 'It assumes features are conditionally independent given the class, which is rarely true. The resulting probabilities are overconfident, but classification only needs the correct class to score highest, and the ranking is often good. It has few parameters, so it learns well from little data, trains with a single counting pass and scales to huge vocabularies, which makes it a strong text baseline.' },
      { q: 'How does k affect a k-NN classifier?', a: 'Small k gives flexible, jagged boundaries with low bias and high variance; k = 1 has zero training error and is sensitive to noise. Large k smooths the boundary, raising bias and lowering variance; k = n predicts the majority class everywhere. I choose k by cross-validation, usually odd for binary problems, and consider distance weighting.' },
      { q: 'What are support vectors and why do they matter?', a: 'They are the training points on or inside the margin, the ones with non-zero weight in the dual solution. The boundary depends only on them, so removing any other point leaves the model unchanged. Their number also determines prediction cost for kernel SVMs, and a very large fraction of support vectors can be a sign of heavy class overlap or a poorly tuned C and γ.' },
      { q: 'Compare an SVM with logistic regression.', a: 'Both are linear models with a regularisation term. Logistic regression minimises log-loss and gives calibrated probabilities; the SVM minimises hinge loss, which ignores points beyond the margin and depends only on support vectors, and outputs scores rather than probabilities. With kernels, SVMs learn non-linear boundaries naturally. In practice their accuracy is often similar on linear problems; I prefer logistic regression when probabilities and interpretation matter.' },
    ],
    keyPoints: [
      'k-NN predicts from the k most similar training points; small k means high variance, large k high bias, and scaling is essential.',
      'In high dimensions distances concentrate, so k-NN needs few informative features or good embeddings.',
      'Naive Bayes applies Bayes’ rule with conditional independence; use logs and Laplace smoothing, and treat its probabilities as overconfident.',
      'An SVM maximises the margin 2/‖w‖; the solution depends only on support vectors, and C trades margin width against violations.',
      'Kernels compute inner products in a feature space without building it; RBF SVMs need joint tuning of C and γ on standardised data.',
      'Kernel SVMs scale poorly beyond tens of thousands of rows; linear models and tree ensembles take over at scale.',
    ],
    quiz: [
      { q: 'With 1-NN, what is the training accuracy (assuming no duplicate points with different labels)?', options: ['About 50%', '100%, because each training point is its own nearest neighbour', 'The same as validation accuracy', 'It depends on scaling'], answer: 1, why: 'Every training point finds itself at distance 0, so it is always predicted correctly. That is why training accuracy says nothing about a 1-NN model.' },
      { q: 'Prior P(disease) = 0.1. A symptom occurs in 80% of diseased and 10% of healthy patients. What is P(disease | symptom)?', options: ['0.08', '0.47', '0.80', '0.89'], answer: 1, why: 'Disease score 0.1 × 0.8 = 0.08; healthy score 0.9 × 0.1 = 0.09. Posterior = 0.08 / 0.17 = 0.47.' },
      { q: 'What happens to an RBF SVM as γ becomes very large?', options: ['The boundary becomes a straight line', 'Each support vector influences only a tiny region, so the boundary wraps around individual training points and overfits', 'The margin becomes infinite', 'Training becomes faster'], answer: 1, why: 'Large γ makes the kernel decay quickly, so the model is a set of narrow bumps around training points: low bias, very high variance.' },
      { q: 'For x = (1, 0) and z = (0, 1), what is the RBF kernel value with γ = 1?', options: ['0', 'e^(−1) = 0.368', 'e^(−2) = 0.135', '1'], answer: 2, why: '‖x − z‖² = 1 + 1 = 2, so k = exp(−1 × 2) = e^(−2) = 0.135.' },
      { q: 'Why does Naive Bayes often need less training data than logistic regression to reach its best accuracy?', options: ['It uses more features', 'Its strong independence assumption means fewer effective parameters to estimate, so estimates stabilise quickly', 'It has no parameters', 'It uses the test set'], answer: 1, why: 'Each per-class feature distribution is estimated separately from simple counts. The model is high-bias but low-variance, so it converges quickly, while logistic regression needs more data but reaches a lower error.' },
      { q: 'In a soft-margin SVM, which training points have zero hinge loss?', options: ['All points on the correct side of the boundary', 'Points on the correct side and on or beyond the margin, where y(w·x + b) ≥ 1', 'Only support vectors', 'Misclassified points'], answer: 1, why: 'The hinge loss max(0, 1 − y(w·x + b)) is zero when y(w·x + b) ≥ 1. Points correctly classified but inside the margin still pay a small loss.' },
      { q: 'A dataset has 2 million rows and 30 numeric features. Which is the least practical choice?', options: ['Logistic regression', 'Gradient-boosted trees', 'An RBF-kernel SVC', 'A linear SVM'], answer: 2, why: 'Kernel SVM training scales roughly quadratically to cubically with the number of rows, which is prohibitive at 2 million. The other three scale close to linearly.' },
    ],
    practice: { type: 'code',
      prompt: `Implement k-NN and multinomial Naive Bayes with numpy, then compare a linear and an RBF SVM.

1. **knn_predict(X_train, y_train, X_query, k)**: Euclidean distance, majority vote among the k nearest training points (labels are non-negative integers). Break vote ties toward the smaller label (np.bincount(...).argmax() does this). Return an integer array of predictions.
2. **nb_fit(X, y, alpha=1.0)**: X is a matrix of word counts (rows are documents) and y holds classes 0..K−1. Return (log_prior, log_lik): log_prior has shape (K,) with log class frequencies, and log_lik has shape (K, V) with log((N_jc + α) / (N_c + αV)).
3. **nb_predict(X, log_prior, log_lik)**: return the class with the highest log_prior + X @ log_likᵀ for each row.
4. **svm_compare(X, y)**: return (linear_acc, rbf_acc), the mean 5-fold cross_val_score accuracy of make_pipeline(StandardScaler(), SVC(kernel='linear')) and of the same with kernel='rbf'.

The tests use the six-point example from the lesson, scikit-learn’s MultinomialNB and KNeighborsClassifier as references, and concentric circles for the SVMs.`,
      starter: `import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score

def knn_predict(X_train, y_train, X_query, k):
    pass

def nb_fit(X, y, alpha=1.0):
    pass

def nb_predict(X, log_prior, log_lik):
    pass

def svm_compare(X, y):
    pass
`,
      tests: `import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.datasets import make_circles
P = np.array([[1, 1], [2, 4], [4, 4], [5, 1], [3, 1], [1, 4]], dtype=float)
lab = np.array([0, 1, 1, 0, 0, 0])
q = np.array([[3.0, 3.0]])
assert knn_predict(P, lab, q, 3)[0] == 1 and knn_predict(P, lab, q, 5)[0] == 0
rng = np.random.default_rng(1)
Xt = rng.normal(size=(150, 3)); yt = (Xt[:, 0] + Xt[:, 1] ** 2 > 1).astype(int); Xq = rng.normal(size=(60, 3))
for k in (1, 5, 9):
    assert np.array_equal(knn_predict(Xt, yt, Xq, k), KNeighborsClassifier(k).fit(Xt, yt).predict(Xq))
C = rng.poisson(1.0, size=(80, 12)); yc = rng.integers(0, 3, 80); C[yc == 1, :3] += 3; C[yc == 2, 8:] += 2
lp, ll = nb_fit(C, yc)
ref = MultinomialNB(alpha=1.0).fit(C, yc)
assert lp.shape == (3,) and ll.shape == (3, 12)
assert np.allclose(lp, ref.class_log_prior_) and np.allclose(ll, ref.feature_log_prob_)
assert np.array_equal(nb_predict(C, lp, ll), ref.predict(C))
Xc, ycc = make_circles(n_samples=300, noise=0.1, factor=0.4, random_state=0)
lin, rbf = svm_compare(Xc, ycc)
assert lin < 0.75 and rbf > 0.95, (lin, rbf)
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Support-Vector Networks', by: 'Corinna Cortes and Vladimir Vapnik (Machine Learning, 1995)', note: 'The paper that introduced the soft-margin SVM.' },
      { title: 'On Discriminative vs. Generative Classifiers: A Comparison of Logistic Regression and Naive Bayes', by: 'Andrew Y. Ng and Michael I. Jordan (NIPS 2001)', note: 'The source of the "Naive Bayes learns faster, logistic regression ends lower" result.' },
      { title: 'The Elements of Statistical Learning (chapters 12 and 13)', by: 'Hastie, Tibshirani, Friedman', note: 'SVMs, kernels and nearest-neighbour methods, including the curse of dimensionality.' },
      { title: 'scikit-learn User Guide: Support Vector Machines; Nearest Neighbors; Naive Bayes', by: 'scikit-learn developers', note: 'Practical guidance on scaling, kernels, C and γ, and the NB variants.' },
    ],
  },
};
