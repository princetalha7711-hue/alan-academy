// Deep Learning, level 2 (long form): dl-2-1 .. dl-2-4.
export default {
  'dl-2-1': {
    minutes: 45,
    objectives: [
      `Explain why plain stochastic gradient descent zigzags on ill-conditioned loss surfaces and why its learning rate is capped by the steepest direction`,
      `Compute SGD, momentum and Adam updates by hand for a few steps, including Adam's bias correction`,
      `State every symbol in the Adam update and say what each hyperparameter controls`,
      `Choose between SGD with momentum, Adam and AdamW for a project, and pair the choice with a learning-rate schedule`,
    ],
    prerequisites: ['dl-1-3', 'dl-1-4'],
    visual: 'gd', visualAt: 1,
    sections: [
      { h: `The problem an optimiser solves`, md: `In level 1 you trained networks with the simplest possible rule: compute the gradient of the loss on a mini-batch and take a small step against it. That rule, **stochastic gradient descent (SGD)**, is still the foundation of everything in this lesson. Every optimiser you will meet is a different answer to one question: given a noisy gradient, how far should I move each parameter, and in which direction?

Two facts about real loss surfaces make the question hard.

First, the surface is **badly scaled**. Some directions in parameter space are steep and narrow, like the walls of a ravine; others are almost flat, like the floor of that ravine running gently downhill. A single learning rate has to serve both. If it is large enough to make progress along the flat floor, it overshoots across the steep walls. If it is small enough to be safe on the walls, progress along the floor is painfully slow.

Second, the gradient is **noisy**. A mini-batch of 64 or 256 examples gives an estimate of the true gradient, not the gradient itself. Each step is pushed partly in the right direction and partly in a random one.

Momentum attacks the first problem by remembering past steps, so that consistent directions build up speed and oscillating directions cancel. Adaptive methods such as RMSProp and Adam attack it differently: they give each parameter its own step size, scaled by how large that parameter's gradients have recently been. Both also smooth the noise.

Keep the picture of the ravine in mind for the whole lesson. Use the gradient-descent visual above to see what a too-large and a too-small learning rate do on a simple bowl; the ravine is the same bowl stretched in one direction.` },

      { h: `Worked example: why one learning rate is not enough`, md: `Take the two-parameter loss

~~~text
L(w₁, w₂) = ½ (100 · w₁² + w₂²)
~~~

Its gradient is (100 · w₁, w₂). The curvature along w₁ is 100 and along w₂ is 1, so the ratio between the steepest and the flattest direction, the **condition number**, is 100. Real networks have condition numbers far larger than this.

Plain gradient descent updates each coordinate independently: w₁ ← w₁ − η · 100 · w₁ = (1 − 100η) w₁, and w₂ ← (1 − η) w₂. For the w₁ update not to blow up you need |1 − 100η| < 1, which means η < 0.02. The steep direction sets the speed limit for everyone.

Choose η = 0.009, safely inside the limit, and start at (1, 1). After one step w₁ = 0.1 and w₂ = 0.991. The steep coordinate is nearly solved at once. The flat coordinate shrinks by only 0.9% per step, so after 300 steps it is still 0.991³⁰⁰ ≈ 0.066. You have spent 300 gradient evaluations and the parameter that matters most for the remaining loss has barely moved.

Now try a learning rate that suits w₂, say η = 0.5. Then w₁ is multiplied by (1 − 50) = −49 every step: 1, −49, 2401, and the loss explodes. This is what a diverging training run looks like at the scale of two numbers.

In the exercise you will run the same problem with momentum and with Adam. With η = 0.009 and momentum 0.9, both coordinates are below 10⁻⁶ after 300 steps. Adam with η = 0.05 gets there too. Look at the steep coordinate, though: plain gradient descent had w₁ below 10⁻⁶ after 6 steps, while momentum needs about 260, because the carried velocity makes w₁ swing back and forth around zero before it settles. Momentum's win in this example is the flat direction, not the steep one. It does calm the steep direction when plain descent is itself zigzagging there, which happens when η is close to the limit: with η = 0.019, w₁ is multiplied by −0.9 and flips sign every step. Neither method changed the problem; they changed how the step is built from the gradients.`,
        check: { q: `On L = ½(100·w₁² + w₂²), plain gradient descent with learning rate 0.03 will…`, options: [`Converge faster than it would with a rate of 0.009`, `Diverge along w₁: 0.03 is above the limit 2/100`, `Diverge along w₂ only, the direction with low curvature`, `Converge, but only along w₁, while w₂ stays where it is`], answer: 1, why: `The w₁ multiplier becomes 1 − 100 · 0.03 = −2. Its magnitude exceeds 1, so w₁ doubles in size and flips sign every step.` } },

      { h: `Momentum: a heavy ball instead of a hiker`, md: `Plain SGD behaves like a hiker who looks only at the slope under their feet. Momentum behaves like a heavy ball rolling down the surface: it keeps some of its previous velocity.

The update, in the form PyTorch uses, is

~~~text
v_t = β · v_{t−1} + g_t
w_t = w_{t−1} − η · v_t
~~~

- g_t is the mini-batch gradient at step t.
- v_t is the **velocity**, a running sum of past gradients that decays by a factor β each step. It starts at zero.
- β (beta, often called momentum) is between 0 and 1; 0.9 is the standard default. β = 0 recovers plain SGD.
- η is the learning rate.

Unrolling the recursion shows what v_t contains: g_t + β g_{t−1} + β² g_{t−2} + … . Gradients that keep pointing the same way add up, and in steady state the effective step is η / (1 − β), ten times larger for β = 0.9. Gradients that flip sign from step to step, as they do across the walls of a ravine, cancel in the sum. That is exactly the behaviour you want: fast along the floor, damped across the walls.

**By hand.** Minimise L(w) = w² (gradient 2w) from w = 4 with η = 0.1.

| step | plain SGD w | momentum g | momentum v | momentum w |
|---|---|---|---|---|
| 0 | 4 | | 0 | 4 |
| 1 | 3.2 | 8 | 8 | 3.2 |
| 2 | 2.56 | 6.4 | 0.9·8 + 6.4 = 13.6 | 3.2 − 1.36 = 1.84 |
| 3 | 2.048 | 3.68 | 0.9·13.6 + 3.68 = 15.92 | 1.84 − 1.592 = 0.248 |

After three steps momentum is at 0.248 while plain SGD is still at 2.048. On this bowl momentum will overshoot zero on the next step and oscillate a little before settling; that overshoot is the price of carrying velocity, and it is why β much above 0.95 is rarely used without care.

**Nesterov momentum** is a small variant that evaluates the gradient at the point the velocity is about to carry you to, rather than where you are. It reacts to an upcoming wall one step earlier and is available as SGD(..., nesterov=True) in PyTorch.

A practical note on conventions: some textbooks write v_t = β v_{t−1} + (1 − β) g_t, an exponential moving average. That version gives a step 1 − β times smaller for the same η. Both are correct; just do not copy a learning rate from a paper without checking which form it used.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13"><ellipse cx="400" cy="150" rx="220" ry="70" fill="var(--fig-soft)" stroke="currentColor" stroke-width="1"/><ellipse cx="400" cy="150" rx="145" ry="46" fill="none" stroke="currentColor" stroke-width="1"/><ellipse cx="400" cy="150" rx="70" ry="22" fill="none" stroke="currentColor" stroke-width="1"/><circle cx="400" cy="150" r="4" fill="currentColor"/><text x="408" y="146" fill="currentColor">minimum</text><polyline points="190,95 205,205 222,100 240,198 258,107 276,191 294,114 312,184 330,121 348,177" fill="none" stroke="var(--fig-accent-2)" stroke-width="2"/><polyline points="190,95 215,185 255,170 300,155 345,152 390,150" fill="none" stroke="var(--fig-accent)" stroke-width="2.5"/><circle cx="190" cy="95" r="4" fill="currentColor"/><text x="140" y="85" fill="currentColor">start</text><line x1="40" y1="270" x2="620" y2="270" stroke="currentColor"/><text x="560" y="290" fill="currentColor">w₂ (flat)</text><line x1="40" y1="270" x2="40" y2="30" stroke="currentColor"/><text x="48" y="40" fill="currentColor">w₁ (steep)</text><line x1="440" y1="240" x2="470" y2="240" stroke="var(--fig-accent-2)" stroke-width="2"/><text x="478" y="244" fill="currentColor">plain SGD zigzags</text><line x1="440" y1="260" x2="470" y2="260" stroke="var(--fig-accent)" stroke-width="2.5"/><text x="478" y="264" fill="currentColor">momentum smooths it</text></svg>`, caption: `Contours of an elongated loss surface. Plain SGD with a step close to its limit bounces between the steep walls and creeps along the flat floor; momentum averages that bouncing away and builds speed along the floor. With a small step there is no bouncing to remove, and momentum's carried velocity can even make the steep direction settle more slowly.` } },

      { h: `Adaptive step sizes: AdaGrad, RMSProp and Adam`, md: `Momentum still uses one learning rate for every parameter. In a network, gradient magnitudes differ enormously between parameters: the weights of a rarely active feature see tiny, occasional gradients, while the bias of the output layer sees large ones every step. Adaptive methods divide each parameter's step by a running measure of its own gradient size.

**AdaGrad** (Duchi, Hazan and Singer, 2011) accumulates the sum of squared gradients and divides by its square root. Rare features get larger steps, which helped sparse models such as text classifiers. Its weakness is that the sum only grows, so steps shrink towards zero and training stalls.

**RMSProp**, proposed by Geoffrey Hinton in his Coursera lecture notes rather than in a paper, replaces the sum with an exponential moving average of squared gradients, so old gradients are forgotten and the step size can recover.

**Adam** (Kingma and Ba, 2015) combines RMSProp's per-parameter scaling with momentum and adds a correction for the fact that both averages start at zero. The update for each parameter is:

~~~text
m_t = β₁ · m_{t−1} + (1 − β₁) · g_t            first moment: average gradient
v_t = β₂ · v_{t−1} + (1 − β₂) · g_t²           second moment: average squared gradient
m̂_t = m_t / (1 − β₁ᵗ)                          bias-corrected first moment
v̂_t = v_t / (1 − β₂ᵗ)                          bias-corrected second moment
w_t = w_{t−1} − η · m̂_t / (√v̂_t + ε)
~~~

Symbol by symbol:

- g_t: the gradient for this parameter at step t; g_t² is squared element-wise.
- m_t: an exponential moving average of gradients, with memory controlled by β₁ (default 0.9, roughly the last 10 steps).
- v_t: an exponential moving average of squared gradients, with memory controlled by β₂ (default 0.999, roughly the last 1,000 steps).
- β₁ᵗ and β₂ᵗ: β₁ and β₂ raised to the power t, the step count starting at 1.
- ε: a small constant (default 10⁻⁸) that prevents division by zero.
- η: the learning rate; 10⁻³ is the common default.

The ratio m̂ / √v̂ is the key quantity. If a parameter's gradients are consistent, m̂ ≈ g and √v̂ ≈ |g|, so the ratio is about ±1 and the step is about η, whatever the scale of g. If the gradients are noisy and keep changing sign, m̂ is small relative to √v̂ and the step shrinks. Adam therefore takes steps of roughly fixed size η in directions where it is confident, and smaller steps where it is not. That scale invariance is why its default learning rate works across so many models.`,
        check: { q: `A parameter's gradient is multiplied by 1,000 at every step (for example because its input feature was not standardised). Ignoring ε, how does Adam's step for that parameter change?`, options: [`It is 1,000 times larger`, `It is 1,000 times smaller`, `It is basically unchanged`, `It is √1000 times larger`], answer: 2, why: `m̂ scales by 1,000 and √v̂ also scales by 1,000, so their ratio is unchanged. Adam is invariant to a constant rescaling of a parameter's gradients.` } },

      { h: `Worked example: two Adam steps by hand`, md: `One parameter, w = 1.0, learning rate η = 0.1, defaults β₁ = 0.9, β₂ = 0.999, and m = v = 0.

**Step t = 1, gradient g = 0.5.**

- m₁ = 0.9 · 0 + 0.1 · 0.5 = 0.05
- v₁ = 0.999 · 0 + 0.001 · 0.25 = 0.00025
- m̂₁ = 0.05 / (1 − 0.9) = 0.5
- v̂₁ = 0.00025 / (1 − 0.999) = 0.25, so √v̂₁ = 0.5
- step = 0.1 · 0.5 / 0.5 = 0.1, and w = 0.9

Notice what bias correction did. Without it the step would have used m₁ / √v₁ = 0.05 / 0.0158 ≈ 3.16, a step of 0.316, more than three times too large, because the second-moment average starts much further below its true value than the first-moment average. With correction, the very first Adam step always has size η in every coordinate (up to ε), whatever the gradient.

**Step t = 2, gradient g = 0.3.**

- m₂ = 0.9 · 0.05 + 0.1 · 0.3 = 0.075
- v₂ = 0.999 · 0.00025 + 0.001 · 0.09 = 0.00033975
- m̂₂ = 0.075 / (1 − 0.81) = 0.075 / 0.19 ≈ 0.3947
- v̂₂ = 0.00033975 / (1 − 0.998001) = 0.00033975 / 0.001999 ≈ 0.1700, so √v̂₂ ≈ 0.4123
- step ≈ 0.1 · 0.3947 / 0.4123 ≈ 0.0957, and w ≈ 0.8043

The gradient fell from 0.5 to 0.3, but the step fell only from 0.1 to 0.096. Adam reacts to the gradient's direction and consistency, not mainly to its size. You will reproduce these exact numbers in the exercise.`,
        check: { q: `At step t = 1 Adam receives gradients 0.001 for one parameter and 50 for another, with η = 0.01. Roughly how large are the two steps?`, options: [`0.00001 and 0.5`, `Both about 0.01`, `0.01 and 0.5`, `Both about 0.001`], answer: 1, why: `At t = 1, m̂ = g and √v̂ = |g|, so the step is η · sign(g) for every parameter, about 0.01, as long as |g| is much larger than ε.` } },

      { h: `Weight decay, AdamW and learning-rate schedules`, md: `**Weight decay** pulls every weight towards zero a little each step. For plain SGD, adding the penalty (λ/2) · ‖w‖² to the loss and decaying the weights directly are the same thing, because the penalty's gradient is λw. For Adam they are not the same. If you add λw to the gradient, Adam divides it by √v̂ like everything else, so weights with large gradients are barely decayed and weights with small gradients are decayed hard. Loshchilov and Hutter (2019) showed that applying the decay separately, outside the adaptive scaling, works better:

~~~text
w_t = w_{t−1} − η · ( m̂_t / (√v̂_t + ε) + λ · w_{t−1} )
~~~

This is **AdamW**. In PyTorch, torch.optim.Adam(weight_decay=…) adds λw to the gradient (the coupled form), while torch.optim.AdamW applies the decoupled form; its default weight_decay is 0.01. For transformers and most modern models, AdamW is the standard. Lesson 2 of this level covers weight decay as a regulariser in more depth.

**Schedules.** The best learning rate early in training is not the best one late. Early on, large steps cover ground; late in training, noise in the gradient keeps a large step bouncing around the minimum, and a smaller step lets it settle. Common schedules:

- **Step decay**: divide η by 10 at fixed epochs. Classic for image models trained with SGD.
- **Cosine decay**: η follows half a cosine from its peak down to near zero over the run.
- **Linear warmup**: start η near zero and raise it over the first few hundred or thousand steps. Adam's second-moment estimate is unreliable in the first steps, and warmup keeps those steps small. Warmup followed by cosine or linear decay is the default recipe for transformers.
- **Reduce on plateau**: lower η when validation loss stops improving.

~~~python
import torch
model = torch.nn.Sequential(torch.nn.Linear(20, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999), weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)   # 50 epochs
for epoch in range(50):
    for xb, yb in loader:                      # your DataLoader
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb)
        loss.backward()
        opt.step()
    sched.step()                               # once per epoch for this scheduler
~~~

The equivalent for SGD with momentum is torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4).`,
        check: { q: `Why does AdamW decouple weight decay from the gradient?`, options: [`To make training faster on GPUs, since the decay runs as its own separate kernel`, `Adam divides an L2 term by √v̂, so weights with big gradients barely decay`, `Because Adam cannot compute the gradient of an L2 penalty on the weights at all`, `To remove the need for a learning rate, since the decay then sets the step size`], answer: 1, why: `Coupled L2 is rescaled per parameter by the adaptive denominator, which distorts the regularisation. Decoupling applies the same relative shrinkage λη to every weight.` } },

      { h: `In code: the update rules in numpy`, md: `Each optimiser keeps **state** per parameter: momentum needs one array (the velocity), Adam needs two (m and v) plus the step counter t. That is why Adam uses about twice as much optimiser memory as SGD with momentum, a real cost when a model has billions of parameters.

~~~python
import numpy as np

def sgd_momentum_step(w, g, vel, lr=0.1, beta=0.9):
    vel = beta * vel + g
    return w - lr * vel, vel

def adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g ** 2
    m_hat = m / (1 - b1 ** t)          # t starts at 1, not 0
    v_hat = v / (1 - b2 ** t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps), m, v

# the ill-conditioned bowl from the worked example
w, m, v = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2)
for t in range(1, 301):
    g = np.array([100 * w[0], w[1]])
    w, m, v = adam_step(w, g, m, v, t, lr=0.05)
print(w)        # both coordinates are now tiny
~~~

The functions work unchanged on arrays of any shape, because every operation is element-wise. In a real network you would loop over the parameter tensors, keeping a separate m and v for each, which is exactly what torch.optim.Adam does internally.` },

      { h: `Pitfalls and how practitioners choose`, md: `**Which optimiser?** A sensible default for a new problem is Adam or AdamW with η = 10⁻³ (or 3 × 10⁻⁴ for larger models), because it is forgiving of poor scaling and of a learning rate that is off by a factor of three. For image classification with convolutional networks, carefully tuned SGD with momentum and a step or cosine schedule has often matched or beaten Adam on final test accuracy; many vision papers still use it. For transformers, AdamW with warmup is standard. For small tabular MLPs, Adam is almost always fine.

**The learning rate matters more than the optimiser.** Swapping SGD for Adam rarely rescues a learning rate that is ten times wrong. A short **learning-rate range test** helps: train for a few hundred steps while increasing η exponentially from 10⁻⁶ to 1, plot loss against η on a log axis, and pick a value somewhat below the point where the loss is falling fastest.

**Common failure signs.**

- Loss becomes NaN in the first few steps: η too large, often with no warmup, or unscaled inputs.
- Loss falls and then flattens high: η too small, or a schedule that decayed too early.
- Loss spikes occasionally late in training with Adam: ε too small relative to tiny v̂ values; raising ε to 10⁻⁶ or clipping the gradient norm usually helps.
- Training loss great, validation loss poor: an optimisation success and a generalisation failure, the subject of the next lesson.

**Gradient clipping** rescales the whole gradient vector if its norm exceeds a threshold (torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)). It is standard for recurrent networks and transformers, where occasional gradient spikes would otherwise throw the weights far away.

**Where this shows up in industry.** Every deep model in production was trained by one of these rules, and the choice shows up in cost. A team training a click-through model on billions of events cares that Adam's state doubles memory per parameter. A hospital imaging group fine-tuning a pretrained network on a few thousand scans uses a small AdamW learning rate so it does not destroy the pretrained features in the first epoch. In both cases the optimiser settings, the schedule and the seed belong in the experiment log next to the metrics, because they are part of the model.` },
    ],
    caseStudy: { title: `Fixing an unstable ranking model at an online retailer`, domain: `business`, md: `Imagine an e-commerce company that ranks products on its search page with a neural network. The model takes 120 features per query-product pair, including price, historical click-through rate, text-match scores and embeddings of the product category, and predicts the probability of a click. It is retrained every night on the previous 30 days of logs, about 40 million rows.

The first version used SGD with momentum 0.9 and a learning rate of 0.05, copied from an earlier image project. Two problems appeared. On about one night in five, the loss became NaN within the first 2,000 steps and the job had to be restarted by hand. On the other nights, the offline metric (area under the ROC curve on the last day of data) varied between 0.741 and 0.752 from run to run, which made it impossible to tell whether a new feature helped.

The data scientist started with the inputs, not the optimiser. Three of the features were raw counts with values up to 10⁶, while the rest were in the range 0 to 1. Their gradients dominated the first steps and, under a shared learning rate, produced the occasional explosion. Log-transforming and standardising those counts removed the NaNs at the same learning rate.

Then they compared optimisers on a fixed 5% sample with three seeds each, keeping everything else identical:

| setup | mean AUC | spread over seeds |
|---|---|---|
| SGD momentum, η = 0.05, constant | 0.747 | 0.009 |
| SGD momentum, η = 0.05, cosine | 0.751 | 0.005 |
| AdamW, η = 10⁻³, 1,000-step warmup, cosine | 0.756 | 0.002 |

Adam's per-parameter scaling suited the mixture of dense features and sparse embedding rows, where some category embeddings receive a gradient only when that category appears in the batch. The warmup removed the large, noisy first updates that had caused spread between seeds. The difference of 0.005 in AUC looks small, but in ranking it can be worth an A/B test, and the reduction in run-to-run spread mattered as much: a feature now had to beat a noise band of 0.002 rather than 0.009 to count as an improvement.

The memory cost was real. Adam's two state arrays tripled the memory needed for the embedding tables compared with plain SGD, and the team moved the embeddings to a sparse variant of Adam that only updates rows seen in the batch. The lesson they wrote into their runbook: standardise first, fix the seed and measure the spread, then tune the optimiser.` },
    mistakes: [
      `Copying a learning rate between optimisers or between momentum conventions. η = 0.1 is reasonable for SGD with momentum and almost always far too large for Adam. Re-tune η whenever you change the optimiser.`,
      `Using torch.optim.Adam(weight_decay=…) and believing it is AdamW. The former adds an L2 term to the gradient, which Adam rescales; use torch.optim.AdamW for decoupled decay.`,
      `Starting Adam's step counter at 0. Then 1 − β₁⁰ = 0 and the bias correction divides by zero. The first update uses t = 1.`,
      `Comparing optimisers with a single run each. Seeds change results by more than many optimiser tweaks; run at least three seeds and report the spread.`,
      `Calling the scheduler at the wrong frequency, for example a per-epoch cosine schedule stepped every batch, which decays the learning rate to nearly zero within the first epoch.`,
      `Expecting the optimiser to fix unscaled inputs. Standardise features first; adaptive methods reduce the damage but do not remove it, especially in the first steps.`,
    ],
    interview: [
      { q: `Explain Adam's bias correction. What would happen without it?`, a: `m and v are exponential moving averages that start at zero, so in early steps they are biased towards zero: after t steps their expected value is (1 − βᵗ) times the true moment. Dividing by 1 − βᵗ removes the bias. Without correction, v is underestimated far more than m (because β₂ = 0.999 is much closer to 1 than β₁ = 0.9), so m / √v is too large and the first steps are several times bigger than intended, which can destabilise training.` },
      { q: `Why does momentum help on ill-conditioned problems?`, a: `The velocity is a decaying sum of past gradients. Along directions where the gradient keeps the same sign, the terms add and the effective step grows towards η / (1 − β). Along steep directions where the gradient flips sign each step, the terms cancel. So the optimiser speeds up along the shallow valley floor and, when plain descent would zigzag across the walls, damps that oscillation, without raising η, which would cause divergence in the steep direction.` },
      { q: `When might you prefer SGD with momentum over Adam?`, a: `When there is a well-established recipe, as in many image-classification setups, where tuned SGD with momentum and a step or cosine schedule has matched or beaten Adam on test accuracy; when optimiser memory matters, since SGD with momentum keeps one state array per parameter instead of two; and when you want behaviour that is easier to reason about. Adam is the safer first choice when you have no recipe and little tuning budget.` },
      { q: `What is the difference between L2 regularisation and weight decay in Adam?`, a: `L2 regularisation adds λw to the gradient. In Adam that term is divided by √v̂ per parameter, so weights with large historical gradients get little regularisation. Decoupled weight decay (AdamW) subtracts ηλw from the weights directly, outside the adaptive scaling, so every weight shrinks by the same fraction. For plain SGD the two are equivalent; for adaptive methods they are not, and AdamW generally regularises better.` },
      { q: `Your training loss becomes NaN after 500 steps with Adam. What do you check?`, a: `In order: the input pipeline for NaNs, infinities or unscaled features; the learning rate and whether a warmup is used; the loss implementation for log(0) or exp overflow, preferring the logits-based losses; the gradient norm over time, adding gradient clipping if it spikes; and, with mixed precision, the loss-scaling settings. Reproduce on a small batch with a fixed seed so the failure happens at the same step every time.` },
    ],
    keyPoints: [
      `On ill-conditioned surfaces the steepest direction caps the learning rate (η < 2 / largest curvature), so plain SGD crawls along flat directions.`,
      `Momentum keeps a decaying sum of gradients: consistent directions accelerate towards η / (1 − β); directions where the gradient flips sign partly cancel.`,
      `Adam combines momentum (m) with a per-parameter scale (√v) and bias-corrects both; its steps have size roughly η regardless of gradient scale.`,
      `Defaults worth remembering: Adam η = 10⁻³, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸; SGD momentum 0.9.`,
      `Use AdamW for decoupled weight decay; torch.optim.Adam(weight_decay) is coupled L2.`,
      `Pair the optimiser with a schedule (warmup, cosine, step) and tune the learning rate first; compare setups over several seeds.`,
    ],
    quiz: [
      { q: `With β = 0.9, what is the steady-state effective step of momentum SGD (v = βv + g) when the gradient is a constant g?`, options: [`η · g`, `0.9 · η · g`, `10 · η · g`, `η · g / 0.9`], answer: 2, why: `In steady state v = βv + g gives v = g / (1 − β) = 10g, so the step is 10ηg.` },
      { q: `On L = ½(400·w₁² + w₂²), what is the largest learning rate for which plain gradient descent does not diverge along w₁?`, options: [`0.0025`, `0.005`, `0.02`, `0.5`], answer: 1, why: `The multiplier is 1 − 400η, which must lie in (−1, 1), so η < 2/400 = 0.005.` },
      { q: `In Adam, what does v_t estimate?`, options: [`The variance of the weights across all of the layers`, `A moving average of each parameter's squared gradient`, `The velocity of the loss, as in momentum-based SGD too`, `The validation loss, tracked to adjust the step size`], answer: 1, why: `v_t is the exponential moving average of g², the uncentred second moment of the gradient, used to scale each parameter's step.` },
      { q: `Adam's first step (t = 1) for a parameter with gradient −4, η = 0.001, ignoring ε, is…`, options: [`w increases by 0.004`, `w increases by 0.001`, `w decreases by 0.001`, `w decreases by 0.004`], answer: 1, why: `At t = 1, m̂ / √v̂ = g / |g| = −1, so w ← w − 0.001 · (−1): w increases by 0.001.` },
      { q: `A colleague uses torch.optim.Adam(params, lr=1e-3, weight_decay=0.01) and calls it AdamW. What is accurate?`, options: [`It is identical to AdamW, which is only a newer name for it`, `It adds coupled L2 that Adam rescales per weight, unlike AdamW`, `weight_decay is ignored by Adam, so it is plain unregularised Adam`, `It doubles the learning rate for weights that have weight decay`], answer: 1, why: `torch.optim.Adam adds weight_decay · w to the gradient before the adaptive scaling. AdamW applies the decay to the weights directly.` },
      { q: `Why is linear warmup commonly used with Adam on transformers?`, options: [`It saves memory, because the optimiser state starts small and grows`, `Early second-moment estimates rest on few gradients, so start small`, `It removes the need for bias correction during the very first steps`, `It makes the optimiser deterministic across repeated training runs`], answer: 1, why: `Early v̂ values are noisy estimates; warmup keeps steps small until the statistics settle and the network leaves its random initial state.` },
      { q: `You change from SGD (η = 0.1, momentum 0.9) to Adam and keep η = 0.1. The loss explodes. Best explanation?`, options: [`Adam does not support momentum, so its updates have no damping at all`, `Adam steps about η per weight whatever the gradient; 10⁻³ is usual`, `Adam needs a much larger batch than SGD to give stable updates early`, `SGD's momentum state was not copied into the new Adam optimiser state`], answer: 1, why: `Adam normalises the gradient, so η directly sets the step size per parameter. η = 0.1 moves every weight by up to 0.1 per step.` },
    ],
    practice: { type: 'code',
      prompt: `Implement the two update rules from the lesson in numpy. Both must work on arrays of any shape, element-wise.

1. **sgd_momentum_step(w, g, vel, lr=0.1, beta=0.9)**: PyTorch-style momentum. Update vel ← beta · vel + g, then w ← w − lr · vel. Return (new_w, new_vel).
2. **adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8)**: one Adam step with bias correction. t is the step number, starting at 1. Return (new_w, new_m, new_v).

The tests reproduce the hand-worked tables (momentum on L = w² from w = 4, and two Adam steps from w = 1), check that Adam's first step has size lr in every coordinate whatever the gradient scale, and then minimise the ill-conditioned bowl L = ½(100·w₁² + w₂²).`,
      starter: `import numpy as np

def sgd_momentum_step(w, g, vel, lr=0.1, beta=0.9):
    # TODO: update the velocity, then the weights
    return w, vel

def adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    # TODO: update m and v, bias-correct them, then update w
    return w, m, v
`,
      tests: `import numpy as np
w, vel = np.array(4.0), np.array(0.0)
ws = []
for _ in range(3):
    w, vel = sgd_momentum_step(w, 2 * w, vel, lr=0.1, beta=0.9)
    ws.append(float(w))
assert np.allclose(ws, [3.2, 1.84, 0.248]), f"momentum path should be 3.2, 1.84, 0.248, got {ws}"

w, m, v = np.array(1.0), np.array(0.0), np.array(0.0)
w, m, v = adam_step(w, np.array(0.5), m, v, 1, lr=0.1)
assert np.isclose(w, 0.9) and np.isclose(m, 0.05) and np.isclose(v, 0.00025), "first Adam step: w=0.9, m=0.05, v=0.00025"
w, m, v = adam_step(w, np.array(0.3), m, v, 2, lr=0.1)
assert np.isclose(w, 0.804251, atol=1e-5), f"second Adam step should give w = 0.80425, got {w}"

g = np.array([1e-3, -2.0, 50.0])
w1, _, _ = adam_step(np.zeros(3), g, np.zeros(3), np.zeros(3), 1, lr=0.01)
assert np.allclose(np.abs(w1), 0.01, rtol=1e-4), "Adam's first step must have size lr in every coordinate"
assert np.all(np.sign(w1) == -np.sign(g)), "Adam must step against the gradient"

w, m, v = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2)
for t in range(1, 301):
    w, m, v = adam_step(w, np.array([100 * w[0], w[1]]), m, v, t, lr=0.05)
assert np.linalg.norm(w) < 1e-3, f"Adam should solve the bowl, got {w}"
w, vel = np.array([1.0, 1.0]), np.zeros(2)
for t in range(300):
    w, vel = sgd_momentum_step(w, np.array([100 * w[0], w[1]]), vel, lr=0.009, beta=0.9)
assert np.linalg.norm(w) < 1e-3, f"momentum should solve the bowl, got {w}"
print('All tests passed!')
`,
    },
    reading: [
      { title: `Adam: A Method for Stochastic Optimization`, by: `Diederik P. Kingma and Jimmy Ba (ICLR 2015)`, note: `The original paper; section 2 gives the algorithm and section 3 the bias-correction argument.` },
      { title: `Decoupled Weight Decay Regularization`, by: `Ilya Loshchilov and Frank Hutter (ICLR 2019)`, note: `Why L2 and weight decay differ for adaptive methods, and the AdamW algorithm.` },
      { title: `Deep Learning, chapter 8: Optimization for Training Deep Models`, by: `Ian Goodfellow, Yoshua Bengio and Aaron Courville (MIT Press, 2016)`, note: `Ill-conditioning, momentum, Nesterov, AdaGrad, RMSProp and Adam in one careful chapter.` },
      { title: `An overview of gradient descent optimization algorithms`, by: `Sebastian Ruder (arXiv, 2016)`, note: `A readable side-by-side comparison of the update rules and their motivations.` },
    ],
  },
  'dl-2-2': {
    minutes: 45,
    objectives: [
      `Diagnose overfitting from training and validation curves and say which regulariser addresses which symptom`,
      `Compute a weight-decay update, an inverted-dropout output and a batch-norm output by hand`,
      `Explain why dropout and batch normalisation behave differently in training and evaluation, and what goes wrong if you forget to switch modes`,
      `Implement batch-norm forward passes (training and evaluation) and inverted dropout in numpy`,
      `Choose a sensible regularisation recipe for a tabular, image or sequence model`,
    ],
    prerequisites: ['dl-1-3', 'dl-2-1'],
    sections: [
      { h: `Why a network that fits perfectly can still be useless`, md: `A deep network has far more parameters than most datasets have examples. A two-hidden-layer MLP with 256 units per layer on 40 input features already has about 76,000 weights. Give it a clinical dataset of 8,000 patients and it can, in principle, memorise every one of them.

This is not hypothetical. Zhang and colleagues (2017) showed that standard image networks can reach zero training error on CIFAR-10 even when the labels are replaced by random ones. The network learned nothing about images; it simply memorised a lookup table. Training error alone therefore tells you almost nothing about whether a network has learned something that will hold up on new data.

The symptom you look for is a **generalisation gap**: training loss keeps falling while validation loss flattens and then rises. The epoch where validation loss is lowest is the best model you trained; everything after it is the network fitting noise specific to the training set.

**Regularisation** is any change to the training procedure that is meant to reduce that gap, usually at a small cost in training loss. This lesson covers the three you will use most in deep learning:

- **Weight decay** keeps weights small, which limits how sharply the function can bend.
- **Dropout** randomly silences units during training, so no unit can rely on a specific partner.
- **Batch normalisation** standardises each layer's inputs per mini-batch. Its main job is to make optimisation easier, but the noise it adds also regularises slightly.

Alongside them, two cheap methods are worth stating up front because they often matter more: **early stopping** (keep the weights from the best validation epoch) and **more or augmented data**. No regulariser beats ten times more relevant data.` },

      { h: `Weight decay: shrinking every weight a little`, md: `Weight decay adds a penalty on the size of the weights to the loss:

~~~text
L_total(w) = L_data(w) + (λ / 2) · ‖w‖²
~~~

- L_data is the ordinary loss, such as cross-entropy.
- ‖w‖² is the sum of squares of all weights (usually not the biases).
- λ (lambda) is the strength, typically between 10⁻⁵ and 10⁻² depending on the model and optimiser.
- The factor ½ is a convenience so that the gradient is clean.

The gradient of the penalty is λw, so a gradient-descent step becomes

~~~text
w ← w − η (g + λw) = (1 − ηλ) · w − η · g
~~~

Read the second form carefully: before the ordinary update, every weight is multiplied by (1 − ηλ), a number just below 1. That is where the name comes from. Without a gradient pushing back, a weight decays geometrically to zero.

**By hand.** Take w = 2, η = 0.1, λ = 0.01 and a data gradient g = 0.5. Without decay, w becomes 2 − 0.05 = 1.95. With decay, w becomes (1 − 0.001) · 2 − 0.05 = 1.998 − 0.05 = 1.948. The extra shrinkage of 0.002 per step looks tiny, but over 10,000 steps a weight that the data does not actively support decays by a factor of 0.999¹⁰⁰⁰⁰ ≈ 4.5 × 10⁻⁵.

**Why small weights generalise better.** A network's output can change sharply with its input only if some weights are large. Penalising ‖w‖² favours smoother functions that cannot carve out a separate pocket for every training point. A second view is Bayesian: the L2 penalty is what you get from a Gaussian prior on the weights centred at zero, so weight decay is the statement "before seeing data, I believe weights are small".

**Two practical rules.** First, decay weights but not biases or the scale and shift parameters of normalisation layers; decaying those only removes useful flexibility. Second, with Adam use decoupled decay (AdamW), for the reason explained in the previous lesson.`,
        check: { q: `With η = 0.1 and λ = 0.05, by what factor is every weight multiplied before the ordinary gradient step?`, options: [`0.95`, `0.995`, `0.9995`, `1.005`], answer: 1, why: `The factor is 1 − ηλ = 1 − 0.005 = 0.995.` } },

      { h: `Dropout: training an ensemble inside one network`, md: `**Dropout** (Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, 2014) sets each unit's activation to zero with probability p on every training step, independently for every example in the batch. A different random sub-network is trained each step. At evaluation time all units are used.

Two intuitions explain why this helps. A unit cannot count on any particular other unit being present, so it has to learn features that are useful in many contexts rather than fragile co-adaptations. And because there are 2ⁿ possible sub-networks for n droppable units, training with dropout resembles training a huge ensemble that shares weights; using the full network at test time approximates averaging that ensemble.

**The scaling problem.** If units are dropped with probability p during training, the next layer sees inputs that are on average only (1 − p) of their full size. At test time, with all units on, its inputs would suddenly be larger. Modern libraries fix this with **inverted dropout**: during training, the surviving activations are divided by (1 − p), so the expected value is unchanged and evaluation needs no adjustment.

~~~text
mask_i ~ Bernoulli(1 − p)            1 = keep, 0 = drop
a_out_i = a_i · mask_i / (1 − p)      training
a_out_i = a_i                         evaluation
~~~

**By hand.** Activations a = [1, 2, 3, 4], p = 0.5, and suppose the random mask is [1, 0, 1, 0]. The output is [1·2, 0, 3·2, 0] = [2, 0, 6, 0]. For each unit the expected output is (1 − p) · a / (1 − p) + p · 0 = a, so on average nothing changes, but any single step sees a noisy, thinned version.

**Choosing p.** In PyTorch, nn.Dropout(p) uses p as the probability of dropping, and the same convention holds in Keras. The original paper often kept about 80% of input units and 50% of hidden units. Today values of 0.1 to 0.3 are more common in hidden layers of MLPs and transformers, with no dropout on the input for tabular data. Convolutional layers usually get little or no standard dropout because neighbouring pixels are so correlated that dropping single activations removes little information.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13"><g stroke="currentColor" stroke-width="1" opacity="0.55"><line x1="110" y1="60" x2="310" y2="40"/><line x1="110" y1="60" x2="310" y2="150"/><line x1="110" y1="60" x2="310" y2="260"/><line x1="110" y1="125" x2="310" y2="40"/><line x1="110" y1="125" x2="310" y2="150"/><line x1="110" y1="125" x2="310" y2="260"/><line x1="110" y1="190" x2="310" y2="40"/><line x1="110" y1="190" x2="310" y2="150"/><line x1="110" y1="190" x2="310" y2="260"/><line x1="110" y1="255" x2="310" y2="40"/><line x1="110" y1="255" x2="310" y2="150"/><line x1="110" y1="255" x2="310" y2="260"/><line x1="310" y1="40" x2="500" y2="150"/><line x1="310" y1="150" x2="500" y2="150"/><line x1="310" y1="260" x2="500" y2="150"/></g><g stroke="currentColor" stroke-width="1"><circle cx="110" cy="60" r="16" fill="var(--fig-soft)"/><circle cx="110" cy="125" r="16" fill="var(--fig-soft)"/><circle cx="110" cy="190" r="16" fill="var(--fig-soft)"/><circle cx="110" cy="255" r="16" fill="var(--fig-soft)"/><circle cx="310" cy="40" r="16" fill="var(--fig-accent)"/><circle cx="310" cy="95" r="16" fill="none" stroke-dasharray="4 3"/><circle cx="310" cy="150" r="16" fill="var(--fig-accent)"/><circle cx="310" cy="205" r="16" fill="none" stroke-dasharray="4 3"/><circle cx="310" cy="260" r="16" fill="var(--fig-accent)"/><circle cx="500" cy="150" r="16" fill="var(--fig-soft)"/></g><g stroke="currentColor" stroke-width="2"><line x1="300" y1="85" x2="320" y2="105"/><line x1="320" y1="85" x2="300" y2="105"/><line x1="300" y1="195" x2="320" y2="215"/><line x1="320" y1="195" x2="300" y2="215"/></g><text x="70" y="292" fill="currentColor">inputs</text><text x="262" y="292" fill="currentColor">hidden layer, p = 0.4</text><text x="478" y="190" fill="currentColor">output</text><text x="345" y="44" fill="currentColor">kept: × 1/(1−p)</text><text x="345" y="99" fill="currentColor">dropped this step</text><text x="345" y="209" fill="currentColor">dropped this step</text></svg>`, caption: `One training step with dropout. Two of the five hidden units are silenced and their connections removed; the three survivors are scaled by 1/(1 − p) so the next layer's expected input is unchanged. A fresh random mask is drawn on the next step.` },
        check: { q: `With inverted dropout at p = 0.2, a unit's activation is 5.00 and it survives. What value is passed on during training?`, options: [`5.0`, `4.00`, `6.25`, `1.00`], answer: 2, why: `Survivors are divided by 1 − p = 0.8, so 5.0 / 0.8 = 6.25. At evaluation time the unit passes 5.0 unchanged.` } },

      { h: `Batch normalisation: standardising inside the network`, md: `You already standardise input features so that each has mean 0 and standard deviation 1, because gradient descent behaves much better on well-scaled inputs. **Batch normalisation** (Ioffe and Szegedy, 2015) applies the same idea to the inputs of hidden layers, using statistics computed over the current mini-batch.

For a mini-batch of B examples and one feature (one column of a layer's pre-activations), batch norm computes:

~~~text
μ_B = (1/B) Σᵢ xᵢ                         batch mean
σ²_B = (1/B) Σᵢ (xᵢ − μ_B)²               batch variance (divide by B)
x̂ᵢ = (xᵢ − μ_B) / √(σ²_B + ε)            standardised value
yᵢ = γ · x̂ᵢ + β                           learned scale and shift
~~~

- ε is a small constant (PyTorch default 10⁻⁵) that keeps the division safe when a feature is nearly constant in the batch.
- γ (gamma) and β (beta) are learnable parameters, one pair per feature, initialised to 1 and 0. They let the network undo the standardisation if that is useful, so batch norm never reduces what the layer can represent.

For convolutional layers, the statistics are taken per channel, over the batch and both spatial dimensions.

**By hand.** One feature takes the values [2, 4, 6, 8] in a batch of four. The mean is 5. The deviations are −3, −1, 1, 3, their squares 9, 1, 1, 9, so the variance is 20 / 4 = 5 and the standard deviation is √5 ≈ 2.236. The standardised values are [−1.342, −0.447, 0.447, 1.342]. With γ = 2 and β = 1 the output is [−1.683, 0.106, 1.894, 3.683]. Its mean is exactly β = 1 and its standard deviation is γ = 2 (up to the tiny ε).

**Training versus evaluation.** At evaluation time you may predict a single patient, and a batch of one has no meaningful mean or variance. So during training batch norm also keeps **running averages** of μ and σ²:

~~~text
running_mean ← (1 − m) · running_mean + m · μ_B
running_var  ← (1 − m) · running_var  + m · σ²_B
~~~

with momentum m = 0.1 by default in PyTorch (note that this "momentum" weights the new value, the opposite of the optimiser convention). At evaluation time the running values replace the batch statistics, so the layer becomes a fixed affine transformation and each prediction no longer depends on which other examples share the batch. One detail if you compare with PyTorch: it normalises with the biased variance (divide by B) but stores the unbiased variance (divide by B − 1) in running_var. In the example above that stored value would be 20 / 3 ≈ 6.67.

**Why it helps.** The original paper argued that batch norm reduces "internal covariate shift", the drift of each layer's input distribution as earlier layers change. Later work, notably Santurkar and colleagues (2018), argued that the benefit comes mainly from making the loss surface smoother, so larger learning rates are stable. What is not disputed is the practical effect: deep networks with batch norm train faster, tolerate higher learning rates and are less sensitive to initialisation. The per-batch noise in μ_B and σ²_B also acts as a mild regulariser.`,
        check: { q: `During evaluation, which statistics does a batch-norm layer use?`, options: [`The mean and variance of the current evaluation batch`, `The running averages accumulated during training`, `Mean 0 and variance 1 always`, `The statistics of the first training batch`], answer: 1, why: `In eval mode the layer uses running_mean and running_var, so outputs do not depend on batch composition and batches of one work.` } },

      { h: `When batch norm is the wrong tool`, md: `Batch norm's reliance on the batch is both its strength and its weakness.

**Small batches.** With a batch of 2 or 4, the batch mean and variance are very noisy estimates and training becomes unstable. This is common in medical imaging, where 3D scans are so large that only a few fit in GPU memory. **Group normalisation** (Wu and He, 2018) normalises over groups of channels within each example and does not depend on batch size.

**Sequences and transformers.** For recurrent networks and transformers, **layer normalisation** (Ba, Kiros and Hinton, 2016) is standard: it standardises across the features of each example separately, so it works identically at training and evaluation time and for any batch size or sequence length.

~~~text
batch norm:  statistics over the batch, per feature       (columns of a B × D matrix)
layer norm:  statistics over the features, per example    (rows of a B × D matrix)
~~~

**Distribution shift between training and use.** Because evaluation uses running statistics, a model deployed on data from a different scanner, hospital or market segment normalises with the wrong means. Some teams recompute the running statistics on a sample of target-domain data before deployment; whatever you do, validate on data from the deployment setting.

**Interaction with dropout.** Placing dropout immediately before a batch-norm layer can make the variance seen in training differ from the variance at evaluation. A common, safe arrangement in MLPs is Linear → BatchNorm → ReLU → Dropout, or to use only one of the two.` },

      { h: `In code: numpy and PyTorch`, md: `The numpy versions follow the formulas line by line. Work column-wise: axis 0 is the batch.

~~~python
import numpy as np

def batchnorm_forward(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=0)
    var = x.var(axis=0)                       # divides by B
    x_hat = (x - mean) / np.sqrt(var + eps)
    return gamma * x_hat + beta, mean, var

def inverted_dropout(a, p, rng):
    mask = rng.random(a.shape) >= p           # keep with probability 1 - p
    return a * mask / (1 - p)

x = np.array([[2.0], [4.0], [6.0], [8.0]])
y, mu, var = batchnorm_forward(x, gamma=np.array([2.0]), beta=np.array([1.0]))
print(y.ravel().round(3))                     # [-1.683  0.106  1.894  3.683]
~~~

In PyTorch, the same ideas are layers, and the training-versus-evaluation switch is a single call:

~~~python
import torch
import torch.nn as nn
model = nn.Sequential(
    nn.Linear(40, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 1),
)
decay, no_decay = [], []
for name, p in model.named_parameters():
    (no_decay if p.ndim == 1 else decay).append(p)   # biases and BN gamma/beta are 1-D
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01},
                         {'params': no_decay, 'weight_decay': 0.0}], lr=1e-3)

model.train()   # dropout active, BN uses batch stats and updates running stats
# ... training loop ...
model.eval()    # dropout off, BN uses running stats
~~~

The parameter grouping is the standard way to exclude biases and normalisation parameters from weight decay.`,
        check: { q: `A model with dropout and batch norm gives different predictions for the same patient depending on which other patients are in the evaluation batch. Most likely cause?`, options: [`Weight decay is too strong, so the weights are unstable at evaluation`, `model.eval() was not called: batch norm uses batch statistics`, `The learning rate schedule ended too early, before weights settled`, `Batch norm's γ was initialised to 1, which is the wrong starting value`], answer: 1, why: `Only in training mode do outputs depend on the batch (through μ_B and σ²_B) and on random masks. Evaluation mode makes each prediction a deterministic function of that one input.` } },

      { h: `Putting it together: a recipe and where it is used`, md: `Regularisers interact, and stacking every one at full strength usually underfits. A practical order of operations:

1. **Get a baseline that overfits.** If the network cannot fit the training set, regularisation is the wrong lever; fix capacity, the learning rate or the data first.
2. **Add early stopping.** Track validation loss every epoch and keep the best checkpoint. It is free and almost always helps.
3. **Add weight decay** with AdamW (start near 0.01) or SGD (start near 5 × 10⁻⁴).
4. **Add dropout** of 0.1 to 0.3 on hidden layers if the gap is still large.
5. **Add batch norm** (or layer norm) mainly for depth and training speed, then re-tune the learning rate, because normalised networks usually tolerate higher ones.
6. **Change one thing at a time** and compare over several seeds, as in the optimiser lesson.

**Data augmentation** belongs on this list for images, audio and text: random crops, flips, colour jitter and small rotations for photographs; time shifts and added noise for audio. It is often the strongest regulariser available, because it injects real knowledge about which changes should not alter the label. Choose augmentations that respect the domain: a horizontal flip is harmless for a photo of a dog but can be wrong for a chest X-ray, where the heart is on a specific side.

**In industry.** Clinical tabular models built on a few thousand patients live or die by regularisation, early stopping and honest validation; there is no web-scale dataset to fall back on. Image models in radiology and pathology rely heavily on augmentation and on normalisation layers chosen for small batches. Recommendation and ranking models with huge embedding tables use weight decay or similar penalties to stop rare items' embeddings from memorising a handful of interactions. In each case, the measure of success is the gap between validation (ideally external) performance and training performance, reported alongside the regularisation settings.` },
    ],
    caseStudy: { title: `A readmission model on 8,000 patients`, domain: `medicine`, md: `Imagine a hospital analytics team predicting 30-day readmission after discharge from a cardiology ward. They have 8,000 historical admissions with 45 structured features: age, length of stay, number of prior admissions, laboratory values at discharge, medication counts and comorbidity flags. About 15% of patients were readmitted, roughly 1,200 positives. They hold out 1,600 admissions, the most recent ones, as a validation set so that the evaluation mimics future use.

Their first network has two hidden layers of 256 units, ReLU, Adam with η = 10⁻³ and no regularisation. After 60 epochs the training AUC is 0.97 and the validation AUC is 0.66. The validation loss bottoms out at epoch 7 and rises steadily afterwards. With roughly 78,000 weights and fewer than 1,000 training positives, the network has memorised the training patients.

The team then changes one thing at a time, three seeds each:

| change | validation AUC (mean) |
|---|---|
| baseline, last epoch | 0.66 |
| + early stopping on validation loss | 0.71 |
| + AdamW, weight decay 0.01 | 0.72 |
| + dropout 0.3 on both hidden layers | 0.73 |
| + hidden layers reduced to 64 and 32 units | 0.73 |
| logistic regression with L2, for comparison | 0.72 |

Two observations shape the decision. First, early stopping alone recovered most of the gap, which is typical when data are scarce. Second, the regularised network finished only 0.01 above a well-regularised logistic regression, a difference smaller than the spread across seeds, which was about 0.015.

Batch normalisation was tried and dropped: with a batch size of 64 it made no measurable difference on this shallow network, and it added a training-versus-evaluation behaviour that the deployment engineers would have to get right.

The model the team took to the clinical review board was the logistic regression, with the regularised MLP documented as a challenger to be re-evaluated once two more years of data were available. The board's main questions were not about architecture at all: how the model performed for patients over 80, and whether a change in the hospital's discharge process would shift the inputs. That is the normal outcome on small tabular clinical data, and a good reason to always train the simple baseline next to the network.` },
    mistakes: [
      `Forgetting model.eval() before validation or inference. Dropout keeps dropping and batch norm uses batch statistics, so predictions are noisy and depend on what else is in the batch.`,
      `Applying weight decay to biases and normalisation parameters. Exclude 1-D parameters from decay with parameter groups.`,
      `Using batch norm with tiny batches (2 to 8). The batch statistics are too noisy; use group norm or layer norm instead.`,
      `Scaling activations at test time as well as using inverted dropout. With inverted dropout, the scaling already happened during training; evaluation passes activations unchanged.`,
      `Stacking strong dropout, strong weight decay and heavy augmentation at once, then concluding the model is too small. Add regularisers one at a time and watch both curves.`,
      `Choosing the early-stopping epoch on the test set. Use a validation split; the test set is touched once, at the end.`,
    ],
    interview: [
      { q: `Why does inverted dropout divide by 1 − p during training?`, a: `Each unit survives with probability 1 − p, so without correction the expected input to the next layer during training is (1 − p) times what it will be at evaluation, when all units are on. Dividing survivors by 1 − p makes the expected value equal in both modes, so the evaluation network needs no change and the same code path can serve predictions.` },
      { q: `What do γ and β do in batch normalisation, and why are they needed?`, a: `After standardising to mean 0 and variance 1, the layer applies y = γx̂ + β with learnable γ and β per feature. Without them every layer's input would be forced to unit scale and zero mean, which could limit what the network represents, for example by keeping a following sigmoid in its nearly linear range. With γ = √(σ² + ε) and β = μ the layer can recover the identity, so batch norm never reduces expressiveness.` },
      { q: `Batch norm versus layer norm: what is the difference and when do you use each?`, a: `Batch norm computes statistics per feature across the examples in a mini-batch and needs running averages for evaluation. Layer norm computes statistics per example across its features, so it behaves the same in training and evaluation and does not depend on batch size. Batch norm is standard in convolutional image models with reasonable batch sizes; layer norm is standard in transformers and recurrent networks and whenever batches are small or variable.` },
      { q: `How is L2 regularisation related to a prior?`, a: `Minimising data loss plus (λ/2)‖w‖² is equivalent to maximum a posteriori estimation with a zero-mean Gaussian prior on the weights, with prior variance inversely proportional to λ. Larger λ encodes a stronger belief that weights are small, and pulls the solution towards zero more strongly.` },
      { q: `Your network's validation loss starts rising at epoch 5 while training loss falls. List what you would try, in order.`, a: `Restore the epoch-5 checkpoint with early stopping; check for data problems such as duplicates between splits or a leaking feature; add weight decay; add moderate dropout; reduce the model's width or depth; add augmentation if the data type allows it; and get more data if possible. Compare each change over several seeds and keep a simple baseline such as regularised logistic regression for reference.` },
    ],
    keyPoints: [
      `Regularisation targets the gap between training and validation performance; first make sure the model can fit the training data at all.`,
      `Weight decay multiplies each weight by (1 − ηλ) per step; exclude biases and normalisation parameters, and use AdamW with adaptive optimisers.`,
      `Inverted dropout zeros units with probability p and scales survivors by 1/(1 − p) during training; evaluation uses the full network unchanged.`,
      `Batch norm standardises each feature with batch statistics, then applies learnable γ and β; evaluation uses running averages.`,
      `model.train() and model.eval() switch dropout and batch norm between their two behaviours; forgetting the switch is a classic bug.`,
      `Use layer norm or group norm when batches are small or for sequences and transformers.`,
      `Early stopping and more or augmented data are often the most effective regularisers of all.`,
    ],
    quiz: [
      { q: `A batch of one feature is [1, 3, 5, 7] and batch norm uses γ = 1, β = 0. What is the normalised value of 7 (ignore ε)?`, options: [`1.000`, `1.342`, `1.500`, `3.000`], answer: 1, why: `Mean 4, deviations −3, −1, 1, 3, variance (9+1+1+9)/4 = 5, standard deviation √5 ≈ 2.236, so (7 − 4)/2.236 ≈ 1.342.` },
      { q: `With w = 1.00, η = 0.1, λ = 0.1 and data gradient g = 0, what is w after one SGD step with weight decay?`, options: [`1.0`, `0.99`, `0.90`, `0.00`], answer: 1, why: `w ← (1 − ηλ)w − ηg = 0.99 · 1 − 0 = 0.99.` },
      { q: `With inverted dropout at p = 0.5, what is the expected value of a unit's training-time output if its activation is a?`, options: [`a / 2`, `a`, `2a`, `0`], answer: 1, why: `With probability 0.5 it outputs 2a and otherwise 0: 0.5 · 2a = a.` },
      { q: `A 3D medical-imaging model can fit only 2 scans per batch. Which normalisation is most appropriate?`, options: [`Batch norm with a momentum of 0.9`, `Group norm, or another per-sample one`, `No normalisation is possible here at all`, `Dropout in place of any normalisation`], answer: 1, why: `Batch statistics from 2 examples are very noisy. Group norm and layer norm compute statistics within each example, independent of batch size.` },
      { q: `Why are biases usually excluded from weight decay?`, options: [`Biases have no gradient, so decay would be the only update they ever get`, `Biases don't set how sharply the output varies, so decay barely helps`, `PyTorch forbids weight decay on biases and raises an error if you try`, `Biases are always zero after training, so there is nothing left to decay`], answer: 1, why: `Overfitting comes from large input weights that allow sharp functions. A bias shifts the output; penalising it mostly biases predictions.` },
      { q: `Training AUC 0.98, validation AUC 0.65, and the validation loss is lowest at epoch 6 of 50. What is the most effective first step?`, options: [`Train for 100 epochs so that the validation loss can recover`, `Stop early at epoch 6, keep those weights, add regularisation`, `Increase the hidden layer sizes so the model can generalise better`, `Remove the validation set and train on all of the data instead`], answer: 1, why: `The model is overfitting after epoch 6. Early stopping recovers the best model at no cost; further regularisation can then shrink the gap.` },
      { q: `In PyTorch, what does nn.BatchNorm1d's momentum = 0.1 mean?`, options: [`The optimiser's momentum for γ and β`, `running_stat ← 0.9 · running_stat + 0.1 · batch_stat`, `running_stat ← 0.1 · running_stat + 0.9 · batch_stat`, `10% of units are dropped`], answer: 1, why: `In batch norm, momentum is the weight on the new batch statistic in the running average, the opposite of the optimiser's convention.` },
    ],
    practice: { type: 'code',
      prompt: `Implement the regularisation layers from the lesson in numpy. Inputs x have shape (batch, features); statistics are per column.

1. **batchnorm_forward(x, gamma, beta, eps=1e-5)**: training-mode batch norm. Use the biased variance (x.var(axis=0)). Return (out, batch_mean, batch_var).
2. **update_running(running_mean, running_var, mean, var, momentum=0.1)**: return the updated (running_mean, running_var) using new = (1 − momentum) · old + momentum · batch.
3. **batchnorm_eval(x, gamma, beta, running_mean, running_var, eps=1e-5)**: evaluation-mode batch norm with the running statistics.
4. **inverted_dropout(a, p, rng)**: keep each element when rng.random(a.shape) >= p, zero it otherwise, and scale survivors by 1/(1 − p). Draw the random numbers with exactly one call to rng.random(a.shape).

The tests use the worked example [2, 4, 6, 8] with γ = 2, β = 1, check per-column mean and standard deviation on random data, check that evaluation mode works on a single example, and check the dropout rate and scaling.`,
      starter: `import numpy as np

def batchnorm_forward(x, gamma, beta, eps=1e-5):
    # TODO: batch mean and variance per column, standardise, scale and shift
    return x, None, None

def update_running(running_mean, running_var, mean, var, momentum=0.1):
    # TODO
    return running_mean, running_var

def batchnorm_eval(x, gamma, beta, running_mean, running_var, eps=1e-5):
    # TODO: like batchnorm_forward but with the running statistics
    return x

def inverted_dropout(a, p, rng):
    # TODO: one call to rng.random(a.shape); keep where >= p; scale by 1/(1-p)
    return a
`,
      tests: `import numpy as np
x = np.array([[2.0], [4.0], [6.0], [8.0]])
out, mu, var = batchnorm_forward(x, np.array([2.0]), np.array([1.0]))
assert np.allclose(out.ravel(), [-1.68328, 0.10557, 1.89443, 3.68328], atol=1e-4), f"worked example wrong: {out.ravel()}"
assert np.isclose(mu[0], 5.0) and np.isclose(var[0], 5.0), "batch mean should be 5 and biased variance 5"

rng = np.random.default_rng(0)
X = rng.normal([10, -3, 0.5], [4, 0.1, 2], size=(256, 3))
g, b = np.array([1.5, 0.5, 2.0]), np.array([0.0, 3.0, -1.0])
out, mu, var = batchnorm_forward(X, g, b)
assert out.shape == X.shape
assert np.allclose(out.mean(0), b, atol=1e-6), "each column's mean should equal beta"
assert np.allclose(out.std(0), g, atol=1e-3), "each column's std should equal gamma"

rm, rv = update_running(np.zeros(3), np.ones(3), np.array([5.0, 1.0, -2.0]), np.array([4.0, 1.0, 9.0]))
assert np.allclose(rm, [0.5, 0.1, -0.2]) and np.allclose(rv, [1.3, 1.0, 1.8]), "running average update wrong"

one = np.array([[14.0, -3.0, 0.5]])
e = batchnorm_eval(one, g, b, np.array([10.0, -3.0, 0.5]), np.array([16.0, 0.01, 4.0]))
assert np.allclose(e, [[1.5 * 4 / np.sqrt(16 + 1e-5), 3.0, -1.0]], atol=1e-5), f"eval mode wrong: {e}"

a = np.ones((400, 250))
d = inverted_dropout(a, 0.3, np.random.default_rng(1))
assert set(np.unique(d).round(6)) <= {0.0, round(1 / 0.7, 6)}, "survivors must be scaled by 1/(1-p)"
assert abs((d == 0).mean() - 0.3) < 0.01, "about 30% of units should be dropped"
assert abs(d.mean() - 1.0) < 0.01, "inverted dropout must preserve the mean"
ref = np.random.default_rng(5).random((3, 4)) >= 0.5
d2 = inverted_dropout(np.arange(12.0).reshape(3, 4), 0.5, np.random.default_rng(5))
assert np.allclose(d2, np.arange(12.0).reshape(3, 4) * ref * 2), "use one call rng.random(a.shape) and keep where >= p"
print('All tests passed!')
`,
    },
    reading: [
      { title: `Dropout: A Simple Way to Prevent Neural Networks from Overfitting`, by: `Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov (JMLR, 2014)`, note: `The dropout paper, with the ensemble interpretation and many experiments on choosing p.` },
      { title: `Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift`, by: `Sergey Ioffe and Christian Szegedy (ICML 2015)`, note: `The original algorithm, including the running statistics used at inference.` },
      { title: `How Does Batch Normalization Help Optimization?`, by: `Shibani Santurkar, Dimitris Tsipras, Andrew Ilyas and Aleksander Madry (NeurIPS 2018)`, note: `Evidence that smoothing the loss landscape, not covariate shift, explains much of batch norm's benefit.` },
      { title: `Deep Learning, chapter 7: Regularization for Deep Learning`, by: `Ian Goodfellow, Yoshua Bengio and Aaron Courville (MIT Press, 2016)`, note: `Weight decay, early stopping, dropout, augmentation and their connections.` },
    ],
  },
  'dl-2-3': {
    minutes: 50,
    objectives: [
      `Explain why fully connected layers scale badly to images and how locality and weight sharing fix that`,
      `Compute a 2D convolution and a max-pooling output by hand on a small grid`,
      `Use the output-size formula ⌊(n + 2p − k) / s⌋ + 1 and count the parameters of a convolutional layer`,
      `Implement a single-channel 2D convolution with stride and padding in numpy`,
      `Describe how LeNet, VGG and ResNet are built and how transfer learning is used on small medical image datasets`,
    ],
    prerequisites: ['dl-1-3', 'dl-2-2'],
    sections: [
      { h: `Why images need a different layer`, md: `A modest colour photograph of 224 × 224 pixels has 224 · 224 · 3 = 150,528 input numbers. Connect it to a fully connected layer of 1,000 units and that single layer has more than 150 million weights. It would need enormous amounts of data to train, and it would still be wasteful, because it ignores two facts that are true of almost every image.

**Locality.** The pixels that matter for recognising an edge, a corner or a microaneurysm in a retinal photograph are close together. A unit detecting an edge in the top-left corner does not need to look at the bottom-right corner.

**Translation.** An edge is an edge wherever it appears. A detector that is useful at one position is useful at every position, so there is no reason to learn a separate set of weights for each location.

A **convolutional layer** builds both facts into its structure. Each output unit looks only at a small patch of the input, say 3 × 3 pixels, and the same small set of weights, called a **kernel** or **filter**, is slid across every position. The layer's parameter count depends on the size of the kernel and the number of channels, not on the size of the image.

The output of sliding one kernel over the image is a **feature map**: a grid that is large wherever the patch under the kernel matches the pattern the kernel has learned. Because the same kernel is used everywhere, shifting the input image shifts the feature map by the same amount. This property is called **translation equivariance**, and it is the main reason convolutional networks (CNNs) learn from far fewer images than a fully connected network would need.` },

      { h: `Worked example: finding a vertical edge`, md: `Take a 5 × 5 greyscale image whose left three columns are bright (value 10) and whose right two columns are dark (value 0). Use the 3 × 3 kernel below, which subtracts the right column of each patch from the left column:

~~~text
input x (5 × 5)              kernel K (3 × 3)
10 10 10  0  0               1  0 −1
10 10 10  0  0               1  0 −1
10 10 10  0  0               1  0 −1
10 10 10  0  0
10 10 10  0  0
~~~

Place the kernel over the top-left 3 × 3 patch (columns 0 to 2). Multiply element by element and add: each row contributes 1 · 10 + 0 · 10 + (−1) · 10 = 0, so the output is 0. The patch is uniformly bright and contains no edge.

Slide one column to the right (columns 1 to 3). Each row now contributes 1 · 10 + 0 · 10 + (−1) · 0 = 10, so the output is 30. The patch straddles the boundary between bright and dark.

Slide once more (columns 2 to 4): each row gives 1 · 10 + 0 · 0 + (−1) · 0 = 10, output 30. Moving down a row changes nothing, because every row of the image is the same. The full feature map is

~~~text
 0 30 30
 0 30 30
 0 30 30
~~~

It is 3 × 3 because a 3-wide kernel fits in 3 positions across a 5-wide image. The large values mark exactly where the vertical edge is. In a trained network nobody writes this kernel by hand: the first layer of an image model learns kernels like it, along with others for horizontal edges, diagonals and colour contrasts, because they reduce the loss.

**A note on names.** Mathematicians define convolution with the kernel flipped. Deep-learning libraries do not flip it; what they compute is strictly a **cross-correlation**. Because the kernel is learned, the difference does not matter, and everyone calls it convolution.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13"><text x="30" y="40" fill="currentColor">input 5 × 5</text><g stroke="currentColor" stroke-width="1"><rect x="62" y="55" width="96" height="160" fill="var(--fig-soft)"/><rect x="30" y="55" width="160" height="160" fill="none"/><line x1="62" y1="55" x2="62" y2="215"/><line x1="94" y1="55" x2="94" y2="215"/><line x1="126" y1="55" x2="126" y2="215"/><line x1="158" y1="55" x2="158" y2="215"/><line x1="30" y1="87" x2="190" y2="87"/><line x1="30" y1="119" x2="190" y2="119"/><line x1="30" y1="151" x2="190" y2="151"/><line x1="30" y1="183" x2="190" y2="183"/></g><rect x="62" y="55" width="96" height="96" fill="none" stroke="var(--fig-accent)" stroke-width="3"/><g fill="currentColor" text-anchor="middle"><text x="46" y="76">10</text><text x="78" y="76">10</text><text x="110" y="76">10</text><text x="142" y="76">0</text><text x="174" y="76">0</text><text x="46" y="108">10</text><text x="78" y="108">10</text><text x="110" y="108">10</text><text x="142" y="108">0</text><text x="174" y="108">0</text><text x="46" y="140">10</text><text x="78" y="140">10</text><text x="110" y="140">10</text><text x="142" y="140">0</text><text x="174" y="140">0</text><text x="46" y="172">10</text><text x="78" y="172">10</text><text x="110" y="172">10</text><text x="142" y="172">0</text><text x="174" y="172">0</text><text x="46" y="204">10</text><text x="78" y="204">10</text><text x="110" y="204">10</text><text x="142" y="204">0</text><text x="174" y="204">0</text></g><text x="232" y="40" fill="currentColor">kernel 3 × 3</text><g stroke="currentColor" stroke-width="1"><rect x="240" y="87" width="96" height="96" fill="none"/><line x1="272" y1="87" x2="272" y2="183"/><line x1="304" y1="87" x2="304" y2="183"/><line x1="240" y1="119" x2="336" y2="119"/><line x1="240" y1="151" x2="336" y2="151"/></g><g fill="currentColor" text-anchor="middle"><text x="256" y="108">1</text><text x="288" y="108">0</text><text x="320" y="108">−1</text><text x="256" y="140">1</text><text x="288" y="140">0</text><text x="320" y="140">−1</text><text x="256" y="172">1</text><text x="288" y="172">0</text><text x="320" y="172">−1</text></g><text x="212" y="140" fill="currentColor" text-anchor="middle">⊛</text><text x="362" y="140" fill="currentColor" text-anchor="middle">=</text><text x="430" y="40" fill="currentColor">feature map 3 × 3</text><g stroke="currentColor" stroke-width="1"><rect x="430" y="87" width="96" height="96" fill="none"/><rect x="462" y="87" width="32" height="32" fill="var(--fig-accent)"/><line x1="462" y1="87" x2="462" y2="183"/><line x1="494" y1="87" x2="494" y2="183"/><line x1="430" y1="119" x2="526" y2="119"/><line x1="430" y1="151" x2="526" y2="151"/></g><g fill="currentColor" text-anchor="middle"><text x="446" y="108">0</text><text fill="#fff" x="478" y="108">30</text><text x="510" y="108">30</text><text x="446" y="140">0</text><text x="478" y="140">30</text><text x="510" y="140">30</text><text x="446" y="172">0</text><text x="478" y="172">30</text><text x="510" y="172">30</text></g><path d="M158 60 C 300 10, 400 20, 470 84" fill="none" stroke="var(--fig-accent-2)" stroke-width="2"/><polygon points="470,84 460,78 468,72" fill="var(--fig-accent-2)"/><text x="30" y="250" fill="currentColor">The highlighted window (rows 0–2, columns 1–3) times the kernel, summed:</text><text x="30" y="272" fill="currentColor">3 · (1·10 + 0·10 − 1·0) = 30, written to output row 0, column 1. Slide by the stride and repeat.</text></svg>`, caption: `A 3 × 3 kernel slides over a 5 × 5 input with stride 1 and no padding. Each position produces one number in the feature map: the sum of the element-wise product of the window and the kernel. The shaded input columns are bright; the feature map lights up where the window straddles the bright-to-dark edge.` },
        check: { q: `In the worked example, what would the feature map be if the kernel were multiplied by −1 (that is, −1 0 1 in every row)?`, options: [`All zeros`, `0 −30 −30 in every row`, `30 0 0 in every row`, `The same as before`], answer: 1, why: `Convolution is linear in the kernel, so negating the kernel negates every output: 0, −30, −30. The kernel now responds to dark-to-bright edges.` } },

      { h: `The general layer: channels, stride, padding`, md: `Real images have several **channels** (red, green, blue), and hidden layers have many more, one per learned filter. A convolutional layer with C_in input channels and C_out output channels has C_out filters, each of shape C_in × k × k. Output channel o at position (i, j) is

~~~text
y[o, i, j] = b[o] + Σ_c Σ_u Σ_v  W[o, c, u, v] · x[c, i·s + u, j·s + v]
~~~

- c runs over the C_in input channels, and u, v over the k × k kernel positions.
- W[o, c, u, v] is the weight of filter o for channel c at kernel offset (u, v); b[o] is one bias per output channel.
- s is the **stride**: how many pixels the window moves between outputs.
- x is the input after **padding**: p rows and columns of zeros added on every side.

**Output size.** Along one dimension of size n, with kernel size k, padding p and stride s, the number of positions is

~~~text
n_out = ⌊(n + 2p − k) / s⌋ + 1
~~~

The padded length is n + 2p; the kernel's first position uses k of it, and each further step of s pixels gives one more output, as long as the window still fits. The floor ⌊ ⌋ discards a final partial step.

Check it on examples you will meet:

- The edge example: n = 5, k = 3, p = 0, s = 1 gives (5 − 3)/1 + 1 = 3.
- "Same" padding for a 3 × 3 kernel: n = 32, k = 3, p = 1, s = 1 gives 32. In general p = (k − 1)/2 keeps the size for odd k and stride 1.
- A ResNet's first layer: n = 224, k = 7, p = 3, s = 2 gives ⌊223/2⌋ + 1 = 112.
- Stride 2 with padding 1 on a 5 × 5 input and a 3 × 3 kernel: ⌊(5 + 2 − 3)/2⌋ + 1 = 3.

**Parameter count.** A layer with C_in = 64, C_out = 128 and k = 3 has 3 · 3 · 64 · 128 = 73,728 weights plus 128 biases, 73,856 in total, and that number is the same whether the image is 32 × 32 or 1,024 × 1,024. The compute cost does grow with image size, because every filter is applied at every output position.

A **1 × 1 convolution** (k = 1) looks at one pixel at a time but mixes all its channels, which makes it a cheap way to change the number of channels between layers.`,
        check: { q: `An input of 64 × 64 goes through a convolution with k = 5, p = 0, s = 1, then another with k = 3, p = 1, s = 2. What is the final spatial size?`, options: [`30 × 30`, `31 × 31`, `32 × 32`, `60 × 60`], answer: 0, why: `First layer: (64 − 5)/1 + 1 = 60. Second: ⌊(60 + 2 − 3)/2⌋ + 1 = ⌊59/2⌋ + 1 = 29 + 1 = 30.` } },

      { h: `Pooling and the receptive field`, md: `**Pooling** shrinks a feature map by summarising small neighbourhoods. **Max pooling** with a 2 × 2 window and stride 2 keeps the largest value in each non-overlapping 2 × 2 block, halving the height and width. On the 4 × 4 grid with rows [0 1 2 3], [4 5 6 7], [8 9 10 11], [12 13 14 15], the four blocks have maxima 5, 7, 13 and 15, so the output is [[5, 7], [13, 15]]. Pooling has no parameters. It makes the representation slightly insensitive to small shifts and cuts the compute of later layers by a factor of four. **Average pooling** takes the mean instead, and **global average pooling** averages each whole feature map to a single number, which is how most modern CNNs turn their final feature maps into a vector for the classifier. Many recent architectures replace pooling with stride-2 convolutions, which learn how to downsample.

The **receptive field** of a unit is the region of the original image that can influence it. One 3 × 3 convolution sees a 3 × 3 patch. A second 3 × 3 layer on top sees 3 × 3 positions of the first, which together cover 5 × 5 pixels; a third covers 7 × 7. Each downsampling step doubles how fast the receptive field grows. This is how a deep CNN builds a hierarchy: early layers respond to edges and textures, middle layers to parts such as vessel branchings or an eye, and late layers to whole objects or lesions.

The same arithmetic explains a classic design choice. Three stacked 3 × 3 layers with C channels in and out have the receptive field of one 7 × 7 layer but use 3 · 9 · C² = 27C² weights instead of 49C², and they insert two extra nonlinearities. VGG networks (Simonyan and Zisserman, 2015) were built almost entirely from 3 × 3 convolutions for this reason.`,
        check: { q: `How large is the receptive field of a unit after four stacked 3 × 3 convolutions with stride 1 and no pooling?`, options: [`7 × 7`, `9 × 9`, `12 × 12`, `81 × 81`], answer: 1, why: `Each 3 × 3 layer with stride 1 adds 2 pixels to the receptive field: 3, 5, 7, 9.` } },

      { h: `Architectures that shaped the field`, md: `Four networks are worth knowing by name, because their ideas appear in nearly every model you will use.

**LeNet-5** (LeCun, Bottou, Bengio and Haffner, 1998) read handwritten digits on bank cheques. It established the pattern: convolution, subsampling, convolution, subsampling, then fully connected layers.

**AlexNet** (Krizhevsky, Sutskever and Hinton, 2012) won the ImageNet challenge by a wide margin with a deeper CNN trained on GPUs, using ReLU activations, dropout in the fully connected layers and data augmentation. It is the usual starting point for the modern deep-learning era.

**VGG** (2015) showed that depth built from small 3 × 3 filters works well, at the cost of many parameters in its fully connected head.

**ResNet** (He, Zhang, Ren and Sun, 2016) solved the problem that very deep plain networks trained worse than shallower ones. Each block learns a correction F(x) and adds it to its own input: output = x + F(x). These **skip connections** give gradients a direct path back through the network, and they made networks with 50, 101 and 152 layers trainable. ResNet blocks use batch normalisation after each convolution and global average pooling at the end. A ResNet-50 is still a common baseline in medical imaging.

**Transfer learning** is how most practitioners use these architectures. Instead of training from random weights, you start from a network pretrained on ImageNet's 1.2 million labelled photographs, replace its final classification layer with one for your own classes, and fine-tune. The early layers' edge and texture detectors transfer well even to X-rays and microscope slides. With a few thousand labelled medical images, a fine-tuned pretrained network usually beats one trained from scratch by a wide margin. A common recipe is to train only the new head for a few epochs, then unfreeze the whole network with a learning rate about ten times smaller.` },

      { h: `In code: numpy and PyTorch`, md: `The numpy version is two loops over output positions, with the window arithmetic straight from the formula. It is slow, but it is exactly what the fast library kernels compute.

~~~python
import numpy as np

def conv_output_size(n, k, p=0, s=1):
    return (n + 2 * p - k) // s + 1

def conv2d(x, kernel, stride=1, padding=0):
    x = np.pad(x, padding)                       # zeros on every side
    kh, kw = kernel.shape
    out = np.zeros((conv_output_size(x.shape[0], kh, 0, stride),
                    conv_output_size(x.shape[1], kw, 0, stride)))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            window = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(window * kernel)
    return out

x = np.zeros((5, 5)); x[:, :3] = 10
print(conv2d(x, np.array([[1, 0, -1]] * 3)))      # rows of 0 30 30
~~~

Note that the padding is applied first, so the output size is computed on the padded array with p = 0.

In PyTorch, a small CNN for 1-channel 64 × 64 images with two classes looks like this. Tensors are laid out as (batch, channels, height, width).

~~~python
import torch.nn as nn
model = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
    nn.MaxPool2d(2),                                   # 64 -> 32
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
    nn.MaxPool2d(2),                                   # 32 -> 16
    nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(),             # global average pool -> (batch, 64)
    nn.Linear(64, 2),
)

# transfer learning from an ImageNet-pretrained ResNet-18
import torchvision
net = torchvision.models.resnet18(weights='IMAGENET1K_V1')
net.fc = nn.Linear(net.fc.in_features, 2)              # new head for two classes
~~~

The first convolution has 1 · 16 · 9 + 16 = 160 parameters, the second 16 · 32 · 9 + 32 = 4,640 and the third 32 · 64 · 9 + 64 = 18,496. Use these counts to sanity-check model.parameters().` },

      { h: `Pitfalls and where CNNs are used`, md: `**Shape errors.** Most CNN bugs are shape bugs: channels-last numpy images (H, W, C) fed to a channels-first framework (C, H, W), or a fully connected layer sized for the wrong flattened length after pooling. Compute the output size of each layer by hand, or print shapes after each layer on one batch.

**Preprocessing mismatches.** A pretrained network expects the input normalisation it was trained with (for torchvision's ImageNet models, per-channel mean and standard deviation of ImageNet). Forgetting it, or applying it during training but not in deployment, silently degrades predictions.

**Shortcut learning.** CNNs learn whatever separates the classes, including artefacts. Image models in medicine have been found to rely on scanner markers, text overlays and hospital-specific acquisition differences rather than the pathology. Inspect saliency maps, test on images from other sites and other devices, and stratify the evaluation by acquisition source.

**Data leakage across splits.** Several images from the same patient (two eyes, multiple slides, follow-up scans) must stay in the same split. Splitting by image instead of by patient inflates validation scores.

**Where CNNs are used.** In medicine: screening for diabetic retinopathy from retinal photographs, detecting findings on chest X-rays, grading tumours on digital pathology slides, and segmenting organs on CT and MRI with encoder-decoder CNNs such as the U-Net. In business and engineering: visual quality inspection on production lines, document and receipt reading, product image search and moderation in e-commerce, and satellite imagery analysis for agriculture and insurance. Vision transformers now compete with CNNs on large datasets, but CNNs remain widely deployed, particularly where data are limited and compute budgets are tight, because their built-in locality acts as a strong, helpful prior.` },
    ],
    caseStudy: { title: `Screening retinal photographs in a primary-care network`, domain: `medicine`, md: `Imagine a regional health service that photographs the retinas of people with diabetes in primary-care clinics and sends the images to graders, who look for referable diabetic retinopathy. Grading is slow, and the service wants a model that can triage clearly normal images so that graders spend their time on the uncertain ones.

The team has 18,000 graded images from 9,000 patients, two eyes each, with about 12% referable. They split by patient, not by image, into 70% training, 15% validation and 15% test, so that no patient's second eye leaks into evaluation.

They start from an ImageNet-pretrained ResNet-50, resize images to 512 × 512 to keep small lesions such as microaneurysms visible, and replace the final layer with a single logit. The first ResNet layer (k = 7, s = 2, p = 3) maps 512 pixels to ⌊(512 + 6 − 7)/2⌋ + 1 = 256, and the network's total downsampling of 32 leaves a 16 × 16 grid of 2,048 channels before global average pooling. Training uses AdamW at 10⁻⁴, random rotations, small brightness and contrast changes and horizontal flips (acceptable here, because a left and right eye are mirror images, and the label does not depend on side).

On the internal test set the model reaches an AUC of 0.95. The service wants at least 95% sensitivity for referable disease, so the team chooses the threshold on the validation set to achieve that and reports the test result at the same threshold: 95.4% sensitivity and 71% specificity. In practice that means graders could skip about 71% of the normal images while missing a little under 5 in 100 referable cases, which the clinical lead compares with the miss rate of the current human process before agreeing to a pilot.

Then comes the external check. A second clinic network uses a different camera model. On 2,000 of its images, with the same threshold, sensitivity falls to 89%. Inspection shows that its images are darker and have a different field of view. The team adds images from the new camera to training, recomputes the threshold on a mixed validation set and agrees with the service that any new camera type triggers a fresh validation before the model is used on its images.

The architecture took a day to set up. The patient-level split, the threshold choice and the external validation took most of the project, and they are what the clinical governance board asked about.` },
    mistakes: [
      `Splitting images rather than patients into training and test sets. Images from the same patient are highly correlated; keep each patient in one split.`,
      `Miscounting the output size and hard-coding the wrong input size for the first fully connected layer. Use n_out = ⌊(n + 2p − k)/s⌋ + 1 at every layer, or use global average pooling so the head does not depend on image size.`,
      `Feeding a pretrained network images without the normalisation it was trained with, or with channels in the wrong order (H, W, C instead of C, H, W).`,
      `Using augmentations that change the label, such as horizontal flips where laterality matters or colour jitter where colour is diagnostic.`,
      `Fine-tuning a pretrained network with a large learning rate from the first step, which destroys the useful pretrained features. Train the new head first, then fine-tune with a smaller rate.`,
      `Trusting internal validation alone. Test on images from a different site, device or time period before deployment.`,
    ],
    interview: [
      { q: `Why do convolutional layers need so many fewer parameters than fully connected layers on images?`, a: `Two built-in assumptions. Local connectivity: each output depends only on a small k × k patch, not on every pixel. Weight sharing: the same kernel is used at every position, so the parameter count is k · k · C_in · C_out + C_out regardless of image size. A dense layer from a 224 × 224 × 3 image to 1,000 units needs over 150 million weights; a 3 × 3 convolution from 3 to 64 channels needs 1,792.` },
      { q: `Derive the output size of a convolution.`, a: `After padding, the length is n + 2p. The first window occupies positions 0 to k − 1. Each further output moves the window by s, and the window must still fit, so the starting position i·s must satisfy i·s + k ≤ n + 2p. The number of valid i is ⌊(n + 2p − k)/s⌋ + 1. For example 224, k = 7, p = 3, s = 2 gives 112.` },
      { q: `What problem do residual connections solve?`, a: `Very deep plain networks trained worse than shallower ones, even on training data, which is an optimisation problem rather than overfitting. A residual block computes x + F(x), so it only has to learn a correction, and the identity path lets gradients flow back without passing through every layer's weights. This made networks with over 100 layers trainable and improved accuracy.` },
      { q: `Why stack 3 × 3 convolutions instead of using one large kernel?`, a: `Stacked small kernels reach the same receptive field with fewer parameters and more nonlinearity. Three 3 × 3 layers cover 7 × 7 with 27C² weights instead of 49C² for one 7 × 7 layer, and add two extra activation functions, which make the function more expressive.` },
      { q: `You have 3,000 labelled pathology patches. How would you build a classifier?`, a: `Start from an ImageNet-pretrained CNN such as a ResNet, replace the head, and fine-tune with a small learning rate after briefly training the head alone. Use augmentations that respect the domain (rotations and flips are usually fine for patches; stain variation can be simulated with colour jitter). Split by patient or slide, choose the operating threshold on validation, evaluate on slides from another lab or scanner, and inspect saliency maps for shortcut features.` },
    ],
    keyPoints: [
      `Convolution slides one small kernel over every position: local connectivity plus weight sharing gives translation equivariance and few parameters.`,
      `Output size per dimension: ⌊(n + 2p − k)/s⌋ + 1; padding p = (k − 1)/2 with stride 1 keeps the size for odd k.`,
      `A layer has k · k · C_in · C_out weights plus C_out biases, independent of image size.`,
      `Pooling and stride downsample; stacked layers grow the receptive field, building edges into parts into objects.`,
      `ResNet's skip connections (x + F(x)) made very deep networks trainable; global average pooling feeds the classifier.`,
      `Transfer learning from ImageNet is the default for small image datasets; split by patient and validate externally.`,
    ],
    quiz: [
      { q: `How many parameters does nn.Conv2d(3, 32, kernel_size=5) have?`, options: [`2,400`, `2,432`, `800`, `15,360`], answer: 1, why: `5 · 5 · 3 · 32 = 2,400 weights plus 32 biases = 2,432.` },
      { q: `A 28 × 28 input passes through a 3 × 3 convolution with padding 0 and stride 1, then 2 × 2 max pooling with stride 2. What is the output size?`, options: [`14 × 14`, `13 × 13`, `12 × 12`, `26 × 26`], answer: 1, why: `Convolution: 28 − 3 + 1 = 26. Pooling: ⌊(26 − 2)/2⌋ + 1 = 13.` },
      { q: `What does translation equivariance of a convolutional layer mean?`, options: [`The output is the same wherever the object is`, `Shifting the input shifts the feature map by the same amount`, `The layer is invariant to rotation`, `The kernel is flipped before use`], answer: 1, why: `Because the same kernel is applied everywhere, a shifted input produces a correspondingly shifted output. Invariance (same output) comes only after pooling or global averaging.` },
      { q: `Max pooling 2 × 2 with stride 2 on the grid [[1, 3, 2, 0], [4, 2, 1, 1], [0, 0, 5, 6], [1, 2, 7, 8]] gives…`, options: [`[[4, 2], [2, 8]]`, `[[3, 2], [2, 8]]`, `[[4, 1], [2, 8]]`, `[[2.5, 1], [0.75, 6.5]]`], answer: 0, why: `Block maxima: top-left {1,3,4,2} = 4, top-right {2,0,1,1} = 2, bottom-left {0,0,1,2} = 2, bottom-right {5,6,7,8} = 8.` },
      { q: `Why is splitting by image rather than by patient a problem for a retinal-image model?`, options: [`It makes training slower`, `A patient's two eyes are highly similar, so the test set contains near-copies of training data and scores are inflated`, `It changes the class balance`, `It is required by the CNN architecture`], answer: 1, why: `Correlated images across splits leak information. Splitting by patient gives an honest estimate of performance on new patients.` },
      { q: `A residual block computes…`, options: [`F(x) · x`, `x + F(x), where F is a small stack of convolutions`, `max(x, F(x))`, `F(F(x))`], answer: 1, why: `The block learns a correction F(x) added to the identity path, which eases optimisation of deep networks.` },
      { q: `Which padding keeps a 5 × 5 kernel's output the same size as its input at stride 1?`, options: [`p = 1`, `p = 2`, `p = 5`, `p = 0`], answer: 1, why: `n + 2p − 5 + 1 = n requires p = 2, which is (k − 1)/2.` },
    ],
    practice: { type: 'code',
      prompt: `Implement convolution arithmetic and a single-channel convolution in numpy. No deep-learning libraries.

1. **conv_output_size(n, k, p=0, s=1)**: the number of output positions along one dimension, ⌊(n + 2p − k)/s⌋ + 1.
2. **conv2d(x, kernel, stride=1, padding=0)**: the deep-learning convolution (cross-correlation, no kernel flip) of a 2D array x with a 2D kernel. Pad x with padding zeros on every side first (np.pad(x, padding)), then slide the kernel with the given stride. Kernels may be rectangular.
3. **maxpool2d(x, size=2)**: non-overlapping max pooling with window and stride equal to size. Drop any rows or columns that do not fill a whole window.

The tests check the output-size formula on the lesson's examples, reproduce the vertical-edge feature map, compare conv2d against a brute-force reference with stride 2 and padding 1, and check max pooling.`,
      starter: `import numpy as np

def conv_output_size(n, k, p=0, s=1):
    # TODO
    return n

def conv2d(x, kernel, stride=1, padding=0):
    # TODO: pad, then loop over output positions
    return np.zeros_like(x)

def maxpool2d(x, size=2):
    # TODO
    return x
`,
      tests: `import numpy as np
assert conv_output_size(5, 3) == 3
assert conv_output_size(32, 3, 1, 1) == 32
assert conv_output_size(224, 7, 3, 2) == 112, "ResNet stem: 224 -> 112"
assert conv_output_size(112, 3, 1, 2) == 56
assert conv_output_size(64, 5, 0, 1) == 60 and conv_output_size(60, 3, 1, 2) == 30

x = np.zeros((5, 5)); x[:, :3] = 10
edge = conv2d(x, np.array([[1.0, 0, -1]] * 3))
assert edge.shape == (3, 3), f"expected 3x3 feature map, got {edge.shape}"
assert np.allclose(edge, [[0, 30, 30]] * 3), f"vertical-edge example wrong: {edge}"

rng = np.random.default_rng(0)
img = rng.normal(size=(9, 8)); ker = rng.normal(size=(3, 2))
def ref(x, k, s, p):
    x = np.pad(x, p); H = (x.shape[0] - k.shape[0]) // s + 1; W = (x.shape[1] - k.shape[1]) // s + 1
    return np.array([[sum(x[i*s+u, j*s+v] * k[u, v] for u in range(k.shape[0]) for v in range(k.shape[1])) for j in range(W)] for i in range(H)])
out = conv2d(img, ker, stride=2, padding=1)
assert out.shape == (conv_output_size(9, 3, 1, 2), conv_output_size(8, 2, 1, 2)), f"wrong shape {out.shape}"
assert np.allclose(out, ref(img, ker, 2, 1)), "conv2d with stride 2 and padding 1 does not match the reference"
assert not np.allclose(conv2d(img, ker), ref(img, ker[::-1, ::-1], 1, 0)), "do not flip the kernel"

assert np.array_equal(maxpool2d(np.arange(16.0).reshape(4, 4)), [[5, 7], [13, 15]])
assert maxpool2d(np.ones((5, 7))).shape == (2, 3), "drop rows/columns that do not fill a window"
print('All tests passed!')
`,
    },
    reading: [
      { title: `Gradient-Based Learning Applied to Document Recognition`, by: `Yann LeCun, Léon Bottou, Yoshua Bengio and Patrick Haffner (Proceedings of the IEEE, 1998)`, note: `LeNet-5 and the case for convolutional networks, written for a real deployment.` },
      { title: `Deep Residual Learning for Image Recognition`, by: `Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun (CVPR 2016)`, note: `The degradation problem and residual blocks; still the most reused CNN design.` },
      { title: `A guide to convolution arithmetic for deep learning`, by: `Vincent Dumoulin and Francesco Visin (arXiv, 2016)`, note: `Every combination of kernel, stride and padding drawn out, including transposed convolutions.` },
      { title: `Deep Learning, chapter 9: Convolutional Networks`, by: `Ian Goodfellow, Yoshua Bengio and Aaron Courville (MIT Press, 2016)`, note: `Sparse interactions, parameter sharing, equivariance and pooling, treated carefully.` },
    ],
  },
  'dl-2-4': {
    minutes: 50,
    objectives: [
      `Explain how a recurrent network carries a hidden state through time and why its weights are shared across time steps`,
      `Run a simple RNN forward pass by hand and in vectorised numpy for a batch of sequences`,
      `Show with numbers why gradients vanish or explode through long sequences, and what clipping and gating do about it`,
      `Write the LSTM and GRU equations, say what every gate does, and count their parameters`,
      `Choose between an RNN-family model, a simpler baseline and a transformer for a real sequence problem`,
    ],
    prerequisites: ['dl-1-3', 'dl-2-1'],
    sections: [
      { h: `When order is the information`, md: `The networks so far take a fixed-size input and treat its features as an unordered set: shuffle the columns consistently and nothing is lost. Many important data are not like that. A patient's heart rate over the last twelve hours, a shop's daily sales for the past year, the words of a discharge summary and the readings of a vibration sensor on a pump are all **sequences**. The order carries the meaning: a heart rate that rises steadily is different from one that spikes and recovers, even if the twelve numbers are the same.

Sequences raise two problems for an ordinary MLP. Their **length varies**: one admission has 20 hours of vitals, another 200. And the same pattern can appear **at any position**, so a model that learns "a sharp rise" at hour 3 should recognise it at hour 30 without learning it again.

You could cut every sequence into fixed windows of, say, the last 24 values and feed those to an MLP. That works surprisingly often and is a good baseline. But the window length is a hard limit on memory, and the MLP learns separate weights for each position in the window.

A **recurrent neural network (RNN)** solves both problems with one idea. It reads the sequence one step at a time and keeps a **hidden state**, a vector that summarises everything it has seen so far. At each step it combines the new input with the previous hidden state, using the **same weights at every step**. This is the sequence equivalent of a convolution's weight sharing: the convolution reuses one kernel across positions in space, the RNN reuses one cell across positions in time.` },

      { h: `The simple RNN, by hand`, md: `The simple (Elman) RNN updates its hidden state with

~~~text
h_t = tanh( x_t W_x + h_{t−1} W_h + b )
~~~

- x_t is the input at step t, a row vector of d features.
- h_{t−1} is the previous hidden state, a row vector of H numbers; h_0 is usually all zeros.
- W_x (d × H) maps the input into the hidden space; W_h (H × H) maps the old state into the new one; b is a bias of length H.
- tanh squashes each component into (−1, 1), which keeps the state bounded.

To make a prediction you add an output layer on top, for example ŷ_t = σ(h_t w_out + b_out) at every step (many-to-many, such as an hourly risk score) or only at the final step (many-to-one, such as classifying a whole sequence).

**By hand with one hidden unit.** Let w_x = 0.5, w_h = 0.8, b = 0 and h_0 = 0. Feed the sequence x = [1, 0, 0]: a single pulse followed by silence.

| t | x_t | pre-activation 0.5·x_t + 0.8·h_{t−1} | h_t = tanh(·) |
|---|---|---|---|
| 1 | 1 | 0.5 | 0.4621 |
| 2 | 0 | 0.8 · 0.4621 = 0.3697 | 0.3537 |
| 3 | 0 | 0.8 · 0.3537 = 0.2830 | 0.2757 |

The pulse at t = 1 is still visible in the state two steps later, but it is fading, by a factor a little below 0.8 per step. That fading is the network's memory, and in this simple form the memory is short. With w_h = 0.8 and no new input, the trace of the pulse is below 2% of its initial size after about 18 steps (0.8¹⁸ ≈ 0.018).

**Parameter count.** For d inputs and H hidden units the cell has d·H + H·H + H parameters, independent of the sequence length. With d = 10 and H = 32 that is 320 + 1,024 + 32 = 1,376.`,
        check: { q: `Continue the table: with x_4 = 0, what is h_4 (to two decimals)?`, options: [`0.22`, `0.28`, `0.18`, `0.00`], answer: 0, why: `The pre-activation is 0.8 · 0.2757 = 0.2205, and tanh(0.2205) ≈ 0.217, which rounds to 0.22.` } },

      { h: `Training through time, and why gradients vanish`, md: `To train an RNN you unroll it: a sequence of T steps becomes a feed-forward network T layers deep, in which every layer shares the same W_x, W_h and b. Ordinary backpropagation through this unrolled graph is called **backpropagation through time (BPTT)**. The gradient for a shared weight is the sum of its gradients from every time step.

The trouble is in how a loss at step T reaches an early hidden state h_1. By the chain rule,

~~~text
∂h_T / ∂h_1 = Π_{t=2..T}  ∂h_t / ∂h_{t−1}  =  Π_{t=2..T}  diag(1 − h_t²) · W_hᵀ
~~~

- diag(1 − h_t²) is the derivative of tanh at step t, a diagonal matrix with entries between 0 and 1.
- W_hᵀ is the transpose of the recurrent weight matrix, the same at every step.

The gradient is a **product of T − 1 matrices**. In the scalar case each factor is (1 − h_t²) · w_h. If those factors are around 0.8, then over 20 steps the gradient shrinks by about 0.8²⁰ ≈ 0.012. If they are around 1.2, it grows by about 1.2²⁰ ≈ 38. In the matrix case the same happens according to the largest singular value of W_h: below 1 (allowing for the tanh derivative) the signal **vanishes**, above 1 it can **explode**. Bengio, Simard and Frasconi analysed this difficulty in 1994.

Exploding gradients are the easier problem. **Gradient clipping** rescales the whole gradient whenever its norm exceeds a threshold, and it is standard for every recurrent model. **Truncated BPTT** backpropagates through only the last k steps (for example 100) to bound the cost and the product length on very long sequences.

Vanishing gradients are worse, because nothing in the update signals the failure. The network simply cannot learn that an event 50 steps ago matters, since the gradient from that event is effectively zero. A simple RNN in practice remembers on the order of ten to a few tens of steps. Fixing this needed a change of architecture.`,
        check: { q: `In a scalar RNN, every factor (1 − h_t²) · w_h along a 30-step sequence equals 0.9. By roughly what factor is the gradient reaching step 1 scaled?`, options: [`0.9`, `0.27`, `0.047`, `27`], answer: 2, why: `There are 29 factors: 0.9²⁹ ≈ 0.047. Over 30 steps the early input receives under 5% of the gradient signal.` } },

      { h: `The LSTM: a memory with gates`, md: `The **long short-term memory** network (Hochreiter and Schmidhuber, 1997) adds a second state, the **cell state** c_t, whose update is mostly additive, and three **gates** that decide what to forget, what to write and what to reveal. Each gate is a vector of numbers between 0 and 1 produced by a sigmoid, and it acts by element-wise multiplication: 0 blocks, 1 passes.

With [h_{t−1}, x_t] meaning the previous hidden state and the current input concatenated into one vector:

~~~text
f_t = σ( W_f [h_{t−1}, x_t] + b_f )         forget gate: how much of the old cell to keep
i_t = σ( W_i [h_{t−1}, x_t] + b_i )         input gate: how much new content to write
g_t = tanh( W_g [h_{t−1}, x_t] + b_g )      candidate content to write
o_t = σ( W_o [h_{t−1}, x_t] + b_o )         output gate: how much of the cell to reveal
c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t             new cell state
h_t = o_t ⊙ tanh(c_t)                        new hidden state
~~~

- σ is the logistic sigmoid; ⊙ is element-wise multiplication.
- Each W has H rows and H + d columns; each b has length H.
- c_t is the long-term memory; h_t is what the rest of the network sees at step t.

**Why this fixes vanishing gradients.** Along the cell path, ∂c_t / ∂c_{t−1} = f_t, element by element, with no squashing nonlinearity and no repeated weight matrix in between. If the network learns to set the forget gate near 1 for a memory component, information and gradient pass through many steps almost unchanged. With f = 0.95 the gradient after 20 steps is still 0.95²⁰ ≈ 0.36 of its size, against 0.8²⁰ ≈ 0.012 for the simple RNN above. The network decides, per component and per step, how long to remember. A common practical trick is to initialise the forget-gate bias to 1, so that gates start mostly open and memories survive early training.

**By hand, one cell component.** Suppose at some step the gates come out as f = 0.9, i = 0.2, o = 0.5, the candidate is g = 0.8, and the previous cell value is c_{t−1} = 1.0. Then c_t = 0.9 · 1.0 + 0.2 · 0.8 = 1.06 and h_t = 0.5 · tanh(1.06) = 0.5 · 0.786 ≈ 0.393. The cell kept most of its old content, added a little new information, and revealed half of its squashed value.

**Parameters.** Four gate blocks, each with H(H + d) weights and H biases: 4(H(H + d) + H). With d = 10 and H = 32 that is 4 · (1,344 + 32) = 5,504, four times the simple RNN. PyTorch keeps two bias vectors per gate (one for the input path, one for the recurrent path), so nn.LSTM(10, 32) reports 5,632.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13"><rect x="110" y="30" width="420" height="220" rx="14" fill="var(--fig-soft)" stroke="currentColor"/><line x1="40" y1="70" x2="600" y2="70" stroke="var(--fig-accent)" stroke-width="3"/><polygon points="600,70 590,64 590,76" fill="var(--fig-accent)"/><text x="40" y="58" fill="currentColor">c_{t−1}</text><text x="566" y="58" fill="currentColor">c_t</text><circle cx="210" cy="70" r="13" fill="var(--fig-soft)" stroke="currentColor"/><text x="210" y="75" fill="currentColor" text-anchor="middle">×</text><circle cx="320" cy="70" r="13" fill="var(--fig-soft)" stroke="currentColor"/><text x="320" y="75" fill="currentColor" text-anchor="middle">+</text><g stroke="currentColor" fill="var(--fig-accent-2)" fill-opacity="0.25"><rect x="180" y="180" width="60" height="30" rx="4"/><rect x="260" y="180" width="60" height="30" rx="4"/><rect x="340" y="180" width="60" height="30" rx="4"/><rect x="420" y="180" width="60" height="30" rx="4"/></g><g fill="currentColor" text-anchor="middle"><text x="210" y="200">σ  f</text><text x="290" y="200">σ  i</text><text x="370" y="200">tanh g</text><text x="450" y="200">σ  o</text></g><line x1="40" y1="230" x2="460" y2="230" stroke="currentColor" stroke-width="1.5"/><text x="40" y="250" fill="currentColor">h_{t−1}</text><line x1="150" y1="290" x2="150" y2="230" stroke="currentColor" stroke-width="1.5"/><text x="158" y="286" fill="currentColor">x_t</text><g stroke="currentColor" stroke-width="1.5"><line x1="210" y1="230" x2="210" y2="210"/><line x1="290" y1="230" x2="290" y2="210"/><line x1="370" y1="230" x2="370" y2="210"/><line x1="450" y1="230" x2="450" y2="210"/><line x1="210" y1="180" x2="210" y2="83"/><line x1="290" y1="180" x2="290" y2="140"/><line x1="370" y1="180" x2="370" y2="140"/><line x1="290" y1="140" x2="370" y2="140"/></g><circle cx="320" cy="140" r="13" fill="var(--fig-soft)" stroke="currentColor"/><text x="320" y="145" fill="currentColor" text-anchor="middle">×</text><line x1="320" y1="127" x2="320" y2="83" stroke="currentColor" stroke-width="1.5"/><line x1="500" y1="70" x2="500" y2="112" stroke="currentColor" stroke-width="1.5"/><rect x="474" y="112" width="52" height="24" rx="4" fill="var(--fig-soft)" stroke="currentColor"/><text x="500" y="129" fill="currentColor" text-anchor="middle">tanh</text><circle cx="500" cy="165" r="13" fill="var(--fig-soft)" stroke="currentColor"/><text x="500" y="170" fill="currentColor" text-anchor="middle">×</text><line x1="500" y1="136" x2="500" y2="152" stroke="currentColor" stroke-width="1.5"/><line x1="480" y1="195" x2="490" y2="175" stroke="currentColor" stroke-width="1.5"/><line x1="513" y1="165" x2="600" y2="165" stroke="currentColor" stroke-width="1.5"/><polygon points="600,165 590,159 590,171" fill="currentColor"/><text x="566" y="155" fill="currentColor">h_t</text><text x="222" y="120" fill="currentColor">forget</text><text x="330" y="112" fill="currentColor">write i ⊙ g</text></svg>`, caption: `One LSTM step. The cell state runs along the top and is changed only by an element-wise multiplication with the forget gate f and the addition of new content i ⊙ g. All four gate blocks read the previous hidden state h_{t−1} and the input x_t. The output gate o scales tanh(c_t) to give the new hidden state h_t.` },
        check: { q: `In an LSTM, what happens to a cell-state component if its forget gate is 1 and its input gate is 0 for many steps?`, options: [`It decays towards zero`, `It is copied unchanged from step to step`, `It is reset to the candidate value`, `It explodes`], answer: 1, why: `c_t = 1 · c_{t−1} + 0 · g_t = c_{t−1}. The memory is held exactly, and so is the gradient along that path.` } },

      { h: `The GRU: fewer gates, similar results`, md: `The **gated recurrent unit** (Cho and colleagues, 2014) merges the cell and hidden states and uses two gates:

~~~text
z_t = σ( W_z [h_{t−1}, x_t] + b_z )                update gate: how much to replace
r_t = σ( W_r [h_{t−1}, x_t] + b_r )                reset gate: how much of the past to use for the candidate
h̃_t = tanh( W_h [r_t ⊙ h_{t−1}, x_t] + b_h )       candidate state
h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t             blend old and new
~~~

The last line is the key. When z_t is near 0 the old state is copied forward, which gives the same additive, gradient-friendly path as the LSTM's cell state. When z_t is near 1 the state is overwritten by the candidate. The reset gate lets the cell ignore its past when computing the candidate, which helps it start a fresh segment. Be aware that libraries differ on which side of the blend z multiplies: PyTorch's documentation writes h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t−1}. The behaviour is the same; the gate simply learns the opposite meaning.

A GRU has three gate blocks instead of four, so 3(H(H + d) + H) = 4,128 parameters for d = 10, H = 32 (PyTorch, with its two bias vectors, reports 4,224). Empirical comparisons, such as Chung and colleagues (2014), found no consistent winner between GRU and LSTM: each is better on some tasks. A reasonable rule is to start with a GRU when data or compute are limited and to try an LSTM if results are close to a target.

Two more variations are common. **Bidirectional** RNNs run one network forwards and another backwards and concatenate their states, which helps when the whole sequence is available at prediction time (classifying a finished document) but is not allowed when predicting the future from the past. **Stacked** RNNs feed the hidden states of one layer as the inputs of the next, usually two or three layers deep, often with dropout between layers.`,
        check: { q: `For a GRU written as h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t, what does z_t = 0 for a component mean?`, options: [`The component is set to zero`, `The previous value is kept unchanged`, `The candidate replaces the previous value`, `The reset gate is ignored`], answer: 1, why: `With z = 0 the blend is 1 · h_{t−1} + 0 · h̃_t, a direct copy of the old state.` } },

      { h: `In code: numpy and PyTorch`, md: `In numpy, the cell is one line and the sequence is a loop over time. Batches are laid out as (batch, time, features), matching PyTorch's batch_first=True.

~~~python
import numpy as np

def rnn_cell_forward(x_t, h_prev, Wx, Wh, b):
    return np.tanh(x_t @ Wx + h_prev @ Wh + b)

def rnn_forward(X, h0, Wx, Wh, b):
    h, hs = h0, []
    for t in range(X.shape[1]):                 # loop over time steps
        h = rnn_cell_forward(X[:, t, :], h, Wx, Wh, b)
        hs.append(h)
    return np.stack(hs, axis=1)                  # (batch, time, hidden)

X = np.array([[[1.0], [0.0], [0.0]]])            # one sequence: the pulse
H = rnn_forward(X, np.zeros((1, 1)), np.array([[0.5]]), np.array([[0.8]]), np.zeros(1))
print(H.ravel().round(4))                        # [0.4621 0.3537 0.2757]
~~~

The loop over time cannot be parallelised, because step t needs h_{t−1}. That sequential dependency is the main reason transformers, which process all positions at once, train much faster on modern hardware.

In PyTorch, a many-to-one GRU classifier for sequences of 6 vital signs:

~~~python
import torch
import torch.nn as nn

class VitalsGRU(nn.Module):
    def __init__(self, n_features=6, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, 1)
    def forward(self, x):                        # x: (batch, time, 6)
        out, h_n = self.gru(x)                   # out: (batch, time, 64); h_n: (2, batch, 64)
        return self.head(out[:, -1, :]).squeeze(1)   # logit from the last time step

model = VitalsGRU()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
# in the training loop, after loss.backward():
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
~~~

For sequences of different lengths in one batch, pad them to the same length and use torch.nn.utils.rnn.pack_padded_sequence so the GRU stops at each sequence's true end; otherwise out[:, -1, :] reads the state after a run of padding values. nn.LSTM has the same interface but returns (h_n, c_n) as its second output.` },

      { h: `Pitfalls, alternatives and where these models are used`, md: `**Leakage through time.** The most damaging mistakes in sequence modelling are about time, not architecture. Normalising each series with statistics computed over its whole length, including the future, leaks information. So does a random train/test split of time windows from the same series. Split by time (train on the past, test on the future) or by entity (patients, stores), and compute any normalisation on the training period only.

**Baselines first.** For forecasting, compare against a seasonal naive forecast (the value from the same day last week or last year) and a gradient-boosted model on lag features. These are cheap, strong and often hard to beat on tabular time series. A recurrent model earns its place when the sequences are long, irregular or high-dimensional, or when one model must serve thousands of related series.

**Padding and masking.** Losses computed on padded time steps teach the model to predict padding. Mask them out.

**Transformers.** Since 2017, transformer models built on attention have replaced RNNs for most language tasks and many others, because attention connects any two positions directly instead of through a long product of Jacobians, and because all positions are processed in parallel. RNNs still have advantages: constant memory per step at inference, which suits streaming data and small devices, and a natural fit for online prediction where each new reading updates the state in one cheap step. The gating idea itself, a learned decision about what to keep, reappears in many modern architectures.

**Where they are used.** In medicine: early-warning scores from streaming ICU vital signs, modelling sequences of diagnoses and prescriptions in electronic health records, and analysing ECG and EEG signals. In business: demand and sales forecasting across many products, predicting customer churn from sequences of events, fraud detection from the order of transactions, and next-item recommendation from browsing sessions. In engineering: predictive maintenance from sensor streams and keyword spotting on low-power devices.` },
    ],
    caseStudy: { title: `Forecasting daily demand for 1,200 products`, domain: `business`, md: `Imagine a grocery chain that wants a 7-day-ahead forecast of daily unit sales for 1,200 fresh products across 40 stores, so that orders can be placed each morning. Wasted fresh stock is expensive, and so are empty shelves. The data are three years of daily sales per product and store, with prices, promotions, public holidays and local weather.

The forecasting team builds three models and evaluates them on the most recent 12 weeks, which none of the models saw during training, using weighted absolute percentage error (WAPE: total absolute error divided by total actual sales).

| model | WAPE |
|---|---|
| seasonal naive (same weekday last week) | 31% |
| gradient-boosted trees on lag and calendar features | 22% |
| 2-layer GRU, 128 units, trained on all series together | 21% |
| average of the GRU and the boosted trees | 19.5% |

The GRU reads the last 56 days for one product in one store: sales, price, a promotion flag and calendar features, 9 inputs per day. A small learned embedding for the product and the store is concatenated to each step's input, so one network serves all 48,000 product-store series and learns shared patterns, such as how promotions lift sales in the following days. Its output is the next 7 days' sales. Sequences are standardised per series using statistics from the training period only; an early version that standardised over the full three years looked 2 points better on the test weeks, and the team traced the difference to that leak.

Two findings shaped deployment. First, the GRU's advantage was concentrated in products with long promotion histories and in new stores, where sharing across series helped; for stable, high-volume products the trees were as good. Second, the simple average of the two models beat both, a common result when models make different kinds of errors.

The chain deployed the average, with the seasonal naive forecast kept as a fallback whenever either model's input data were incomplete. In the first eight weeks of a controlled pilot in ten stores, fresh-produce waste fell compared with ten matched stores using the old ordering rules, and the team reported the result with the matched-store comparison rather than a before-and-after figure, because seasonality alone moves waste from month to month.

The lesson they recorded: the recurrent model was worth having, but only next to strong baselines, a strictly time-ordered evaluation and a fallback.` },
    mistakes: [
      `Splitting time series randomly into training and test windows, or normalising with statistics that include the test period. Split by time or by entity and fit all preprocessing on the training period.`,
      `Training an RNN without gradient clipping. A single exploding gradient can throw the weights far away; clip the global norm, typically at 1 to 5.`,
      `Reading the last output of a padded batch as the sequence summary. Use packed sequences or gather the output at each sequence's true length.`,
      `Using a bidirectional RNN for forecasting or real-time prediction. The backward direction sees the future, which will not be available when the model is used.`,
      `Skipping simple baselines. Compare with a seasonal naive forecast and a gradient-boosted model on lag features before claiming a recurrent model is needed.`,
      `Computing the loss on padded time steps. Mask them so the model is not trained to predict padding.`,
    ],
    interview: [
      { q: `Why do simple RNNs struggle with long-range dependencies?`, a: `The gradient from a loss at step T to the state at an early step is a product of T − 1 Jacobians, each diag(1 − h²)·W_hᵀ. If their typical scale is below 1 the product shrinks geometrically (vanishing), above 1 it grows (exploding). With factors of 0.8, after 20 steps the gradient is about 1% of its size, so the network cannot learn that early inputs matter. Clipping fixes explosion; gating architectures such as LSTM and GRU address vanishing.` },
      { q: `Walk through the LSTM equations and explain how the cell state helps gradient flow.`, a: `From [h_{t−1}, x_t] the LSTM computes forget, input and output gates with sigmoids and a candidate g with tanh. The cell updates as c_t = f ⊙ c_{t−1} + i ⊙ g and the hidden state as h_t = o ⊙ tanh(c_t). Along the cell path the derivative ∂c_t/∂c_{t−1} is just f, element-wise, without a repeated weight matrix or a squashing derivative. When f is near 1, information and gradients pass through many steps nearly unchanged, and the network learns when to forget.` },
      { q: `How many parameters does an LSTM layer with input size 10 and hidden size 32 have?`, a: `Each of the four gate blocks has a 32 × (32 + 10) weight matrix and 32 biases: 4 · (1,344 + 32) = 5,504. PyTorch's nn.LSTM stores separate input and recurrent bias vectors, adding another 128, so it reports 5,632. A GRU of the same size has three blocks: 4,128, or 4,224 in PyTorch.` },
      { q: `GRU or LSTM: which would you choose and why?`, a: `Neither dominates in published comparisons. A GRU has about 25% fewer parameters and is a little faster, so it is a sensible first choice with limited data or compute. An LSTM's separate cell and output gate can help on some tasks. I would try the GRU first, keep the LSTM as an alternative if results are close, and spend more effort on baselines, features and evaluation design than on this choice.` },
      { q: `When would you still use an RNN rather than a transformer?`, a: `For streaming or online prediction where each new reading should update the state in constant time and memory, for deployment on small devices, and for moderate-length sequences with limited data, where an RNN's built-in sequential bias can be enough. For long text, large datasets and tasks that benefit from direct links between distant positions, transformers usually win and train faster because they process positions in parallel.` },
    ],
    keyPoints: [
      `An RNN carries a hidden state h_t = tanh(x_t W_x + h_{t−1} W_h + b) and reuses the same weights at every time step.`,
      `Backpropagation through time multiplies one Jacobian per step, so gradients vanish or explode over long sequences.`,
      `Gradient clipping handles explosion; gating (LSTM, GRU) gives an additive memory path that handles vanishing.`,
      `LSTM: forget, input and output gates plus a cell state, c_t = f ⊙ c_{t−1} + i ⊙ g, h_t = o ⊙ tanh(c_t); 4(H(H + d) + H) parameters.`,
      `GRU: update and reset gates blending old and candidate states; three gate blocks, similar accuracy to the LSTM in practice.`,
      `Split time series by time or entity, fit preprocessing on the past only, and always compare against seasonal naive and tree-based baselines.`,
    ],
    quiz: [
      { q: `An RNN has 8 input features and 16 hidden units. How many parameters does its cell (W_x, W_h, b) have?`, options: [`144`, `400`, `272`, `384`], answer: 1, why: `8 · 16 + 16 · 16 + 16 = 128 + 256 + 16 = 400.` },
      { q: `With w_x = 1, w_h = 0.5, b = 0 and h_0 = 0, what is h_2 for the inputs x = [0.5, 0]?`, options: [`0.23`, `0.46`, `0.50`, `0.12`], answer: 0, why: `h_1 = tanh(0.5) = 0.4621. h_2 = tanh(0.5 · 0.4621) = tanh(0.2311) ≈ 0.227.` },
      { q: `Which change most directly addresses exploding gradients in an RNN?`, options: [`Larger hidden size`, `Gradient norm clipping`, `Bidirectional layers`, `Removing the bias`], answer: 1, why: `Clipping rescales any gradient whose norm exceeds a threshold, preventing single huge updates.` },
      { q: `An LSTM component has f = 0.5, i = 1, g = 0.4, o = 1 and c_{t−1} = 2. What is c_t?`, options: [`1.4`, `2.4`, `0.9`, `1.0`], answer: 0, why: `c_t = 0.5 · 2 + 1 · 0.4 = 1.4.` },
      { q: `An ICU model must give a deterioration risk score every hour, using the vitals recorded so far. Why is a bidirectional GRU, trained on whole stays, the wrong choice?`, options: [`It has too many parameters for hourly use`, `Its backward direction uses later hours of the stay, which do not exist yet when each hourly score is made`, `It cannot be trained with batch_first=True`, `It only works with an LSTM cell inside`], answer: 1, why: `Trained on whole stays, the backward direction lets the score at hour 5 depend on hours 6, 7, 8 and so on. At hour 5 in real use those hours have not happened, so the model sees different inputs in deployment than in training. A model that scores once on a finished window of past data could still be bidirectional.` },
      { q: `What is the main reason transformers train faster than RNNs on long sequences on GPUs?`, options: [`They have fewer parameters`, `They process all positions in parallel instead of one step after another`, `They do not need gradients`, `They use ReLU`], answer: 1, why: `An RNN's step t depends on h_{t−1}, forcing sequential computation. Attention computes all positions at once.` },
      { q: `A forecasting model standardises each series using its mean over all three years of data, then is tested on the last 12 weeks. What is wrong?`, options: [`Nothing; standardisation is always safe`, `The test period's values influenced the preprocessing, leaking future information and inflating the score`, `Standardisation should use the median`, `RNNs cannot take standardised inputs`], answer: 1, why: `Preprocessing must be fitted on the training period only; otherwise the test data have shaped the inputs the model sees.` },
    ],
    practice: { type: 'code',
      prompt: `Implement a simple RNN forward pass in numpy for a batch of sequences.

1. **rnn_cell_forward(x_t, h_prev, Wx, Wh, b)**: one step, h_t = tanh(x_t @ Wx + h_prev @ Wh + b). Shapes: x_t (batch, d), h_prev (batch, H), Wx (d, H), Wh (H, H), b (H,). Returns (batch, H).
2. **rnn_forward(X, h0, Wx, Wh, b)**: run the cell over every time step of X, which has shape (batch, T, d), starting from h0 of shape (batch, H). Return all hidden states stacked as (batch, T, H).

The tests reproduce the hand-worked pulse table, check shapes on a random batch, compare one step against a direct formula, and check that the model is sensitive to the order of the inputs.`,
      starter: `import numpy as np

def rnn_cell_forward(x_t, h_prev, Wx, Wh, b):
    # TODO: one RNN step
    return h_prev

def rnn_forward(X, h0, Wx, Wh, b):
    # TODO: loop over time, collect hidden states, return (batch, T, H)
    return np.zeros((X.shape[0], X.shape[1], h0.shape[1]))
`,
      tests: `import numpy as np
X = np.array([[[1.0], [0.0], [0.0]]])
H = rnn_forward(X, np.zeros((1, 1)), np.array([[0.5]]), np.array([[0.8]]), np.zeros(1))
assert H.shape == (1, 3, 1), f"expected (1, 3, 1), got {H.shape}"
assert np.allclose(H.ravel(), [0.4621, 0.3537, 0.2757], atol=1e-4), f"pulse example wrong: {H.ravel()}"

rng = np.random.default_rng(0)
B, T, d, Hd = 4, 7, 3, 5
Xb = rng.normal(size=(B, T, d)); Wx = rng.normal(0, 0.5, (d, Hd)); Wh = rng.normal(0, 0.5, (Hd, Hd)); b = rng.normal(0, 0.1, Hd)
h0 = rng.normal(0, 0.1, (B, Hd))
step = rnn_cell_forward(Xb[:, 0, :], h0, Wx, Wh, b)
assert step.shape == (B, Hd)
assert np.allclose(step, np.tanh(Xb[:, 0, :] @ Wx + h0 @ Wh + b)), "one step must be tanh(x Wx + h Wh + b)"
Hs = rnn_forward(Xb, h0, Wx, Wh, b)
assert Hs.shape == (B, T, Hd), f"expected {(B, T, Hd)}, got {Hs.shape}"
assert np.allclose(Hs[:, 0], step), "first stored state must be the first step's output"
assert np.allclose(Hs[:, 3], rnn_cell_forward(Xb[:, 3, :], Hs[:, 2], Wx, Wh, b)), "each state must use the previous state"
assert np.all(np.abs(Hs) < 1), "tanh keeps states in (-1, 1)"
rev = rnn_forward(Xb[:, ::-1, :], h0, Wx, Wh, b)
assert not np.allclose(rev[:, -1], Hs[:, -1]), "an RNN's final state must depend on input order"
print('All tests passed!')
`,
    },
    reading: [
      { title: `Long Short-Term Memory`, by: `Sepp Hochreiter and Jürgen Schmidhuber (Neural Computation, 1997)`, note: `The original LSTM paper and its constant error flow argument.` },
      { title: `Learning long-term dependencies with gradient descent is difficult`, by: `Yoshua Bengio, Patrice Simard and Paolo Frasconi (IEEE Transactions on Neural Networks, 1994)`, note: `The analysis of vanishing and exploding gradients in recurrent networks.` },
      { title: `Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation`, by: `Kyunghyun Cho and colleagues (EMNLP 2014)`, note: `Introduces the gated recurrent unit.` },
      { title: `Deep Learning, chapter 10: Sequence Modeling: Recurrent and Recursive Nets`, by: `Ian Goodfellow, Yoshua Bengio and Aaron Courville (MIT Press, 2016)`, note: `Unrolling, BPTT, long-term dependencies, LSTM and GRU in one chapter.` },
    ],
  },
};
