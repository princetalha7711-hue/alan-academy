# Council vote, Machine Learning Level 1

I read all five `content.md`, `questions.py` and `project.py` files, and generated 200 to 300 variants of each question template (105 multiple choice, 75 coding), plus thousands of whole tests.

## Role 1: testing specialist

**Score: 76. Open: YES.** The questions are sound, but the way tests are assembled is not. The MUST is one change in shared code.

**Strongest points**
1. Numeric distractors are real mistakes: swapped precision and recall, test-set scaling numbers, `r * k` for `r ** k`.
2. I found no wrong answer key in the variants I read. The coding solutions passed their own checks.
3. The projects test edge cases (ties, no alarms, unseen categories, a car seeing its own price), so shallow code fails.

**Problems**
- **MUST. Exams skip whole topics.** `qlib.py`, `make_test`; every exam page says "Covers every part of this lesson". Topics are drawn at random. Exam 2 (5 tasks, 5 topics) misses at least one topic in about 92% of tests. In lesson 2, about 25% of Exam 2 papers have no gradient descent task. A 5-question multiple-choice Exam 1 misses a topic in about 93%, a 10-question one in 21 to 30%. A student can pass and wrongly believe that everything was checked. Change: take topics in turn, then fill at random. At 5 questions, that gives one per topic.
- **COULD (high). Identical questions inside one test.** The topic tests say "questions do not repeat" (`lesson.js`). Each topic has only 4 or 5 multiple-choice templates, and tests offer 10 questions. On average 63% of 10-question multiple-choice topic tests contain the same question word for word (lesson 1 `idea`: 98%). Change: redraw when question and data are already in the test, and cap the count or add templates.
- **COULD (high). The longest option is almost never right.** In the 108 quick checks, the correct option is the longest **0 times**. In 66 of them the longest is a wrong option with a reason word, such as "Degree 12, because it can pass through nearly all of the points". In the test templates the correct answer is the single longest option in 0 to 11% of variants, by lesson. Change: in about a quarter of the checks, give the right answer the reason, or shorten the wrong one.
- **COULD. Few situations in the concept questions.** 42 of 105 templates have 10 or fewer different wordings; `m_when`, `m_steps` and `m_which` have one to four. Others always have the same right answer: `m_differs` ("scikit-learn uses a penalty by default"), `m_shift`, `m_move`, `m_conf`. After one attempt this tests memory. Change: add a reversed version, for example "your loop and `penalty=None` agree: why?"
- **COULD. Answers that never change.** Lesson 3 `k_perclass`: `base` is always 0.5. Lesson 4 `k_group`: `shared` is always 0. Lesson 1 `k_sklearn`: `accuracy` is always 1.0. Change: vary the class sizes, and in `k_group` give a faulty split to repair.
- **COULD. Impossible distractors.** Lesson 2 `m_r2` offers "10.001" and `m_grid` offers "2,437" or "327". Lesson 3 `m_grad` offers "0.35" beside one-decimal options. Change: use 1/f rounded normally, `w ** k`, and p − y.
- **COULD. A second defensible answer.** Lesson 5 `m_enc`, "energy label from G to A": "Numbers in alphabetical order" also gives the correct order for letters. Change: replace this case with "risk: low, medium, high".
- **COULD. Lesson 4 `m_cost`:** the answer is 0.05 in 75% of variants and never 0.80. Change: include expensive false alarms.

## Role 2: advanced student

**Score: 82. Open: YES.** More depth than most first courses. It prepares me well for practice, and less well for theory.

**Strongest points**
1. Everything is built by hand and then checked against scikit-learn: gradient check, normal equation, softmax loop, out-of-fold encoding.
2. Lesson 4 goes beyond beginner level: grouped splits, cost thresholds, paired bootstrap, slices.
3. Honest limits and pointers: the hidden default penalty, why pickle is dangerous, and a guided research paper in each lesson.

**Problems** (no MUST)
- **COULD. The gradients are never derived.** Lesson 2, `descent`: "The formulas come from calculus, but you can read them in words." Lesson 3, `learn`: "The long calculation... simplifies". Change: an optional "Go deeper" box in each lesson, four to six lines, with the chain rule and p′ = p(1 − p).
- **COULD. The learning-rate limit is unexplained.** Lesson 2: "The limit for this data is close to 0.12". It is 2 divided by the largest eigenvalue of 2AᵀA/n (0.1198 here). `k_rates` uses this rule internally, but the student never sees it. It also explains why scaling helps. Change: add it to the same box.
- **COULD. Squared loss is not linked to likelihood.** Lesson 3 introduces maximum likelihood, but lesson 2 never says that squared loss follows from normally distributed noise. Change: two sentences in lesson 3, `loss`.
- **COULD. No real data.** Every data set is invented, so I never meet a surprise that the author did not plan. Change: one optional task in lesson 5 with a data set that ships with scikit-learn, such as `load_diabetes`.
- **COULD. Tasks always name the method.** For example: "Fit `energy` with a bias, `temp` and `temp ** 2`". I am never asked to choose or to find a fault. Change: one task per lesson that gives a leaking or diverging program to repair.
