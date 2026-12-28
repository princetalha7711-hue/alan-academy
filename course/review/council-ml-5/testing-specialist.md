# Council, ML Level 5: testing specialist, then advanced student

**Checked:** all five lessons, question files, projects and keys. 200 variants of each of the 165 multiple-choice templates; 400 variants of each of the 104 coding solutions with two other ways of rounding; over 100 typical mistakes; single repairs undone in every "Repair" task; the projects with 83 changed keys. Not checked: printed numbers against the text, explainers, the browser.

## Role 1: testing specialist
**Score: 84/100. Open to students: NO, until the two MUSTs are fixed; then YES.**

**Strongest points**
1. Marking is steady: in lessons 23, 24 and 25 no correct solution failed with other rounding.
2. Length no longer helps: the right option is the longest in 7 to 16% of questions.
3. The projects of lessons 21 and 24 caught nearly every serious mistake, such as training on the test week.

**Problems**
1. **MUST. Lesson 21, "many", `k_fixgroup`.** The task is about shops that mix. A student who sorts the table and repairs `level`, but leaves `d['lag'] = d['y'].shift(2)`, gets "Correct!" in 600 of 600 variants. The first rows of "hill" then hold sales of "east". `total` skips these rows, because their `level` is empty. Change: also check the number of missing values in `lag`.
2. **MUST. Lesson 25, "data", `k_fixsplit`.** The task says: "The test rows must not influence any choice or number." A program that still chooses the column with all rows (`np.corrcoef(X[:, j], y)`) passes in 72% of 600 variants. Change: draw again until this program chooses another column.
3. **COULD. Lesson 24, "convex", `k_fixgd`.** The hint asks "Which direction limits the rate?", but `1 / eigvalsh(...).min()` passes in 100%: with one scaled column, both eigenvalues are 2. Change: use two related columns.
4. **COULD. More tasks accept the mistake they should catch.** Share of variants that pass:
   - lesson 25 `k_fixcost`, threshold a ÷ (a + m) instead of a ÷ m: 88%
   - lesson 21 `k_mase`, `wins = mase < 1`: 71%
   - lesson 22 `k_need`, any gain above 0 instead of two standard errors: 66%
   - lesson 22 `k_reasons`, `largest` without the absolute value: 51%
   - lesson 22 `k_search`, sizes not divided by `sd`: 38%
   - lesson 24 `k_fixfair`, rate chosen by the luckiest seed: 26%

   Change: draw again until the typical mistake fails.
5. **COULD. Answers that never change.** Lesson 24 `k_count`: `shattered` was False in 1,000 of 1,000 variants: these rules can shatter only 2 points, and the task has 3 to 5. Lesson 25 `k_paired`: `better` is True in only 1.7%. Change: use 2 points in some variants, and more clearly better rivals.
6. **COULD. Lesson 22, project, `smallest_change`.** The rule "÷ standard deviation" is not tested: a key without it passes everything, although it can choose another column. A chance equal to `limit` is not tested either. Change: add both cases.
7. **COULD. Lesson 22, project, `choose`.** The message says "more than two standard errors", but the gain in that case is only 0.46 standard errors, so a key with one standard error passes. The baseline rule for the box is untested too. Change: add a gain of 1.5 standard errors, and a box that beats only the simple model.
8. **COULD. Lesson 21, `k_new`.** Correct code with `np.round(..., 2)` is marked wrong in 2.1% of 3,000 variants (ties). Change: ask for 3 decimals.
9. **COULD. Lesson 25, `m_after`, `m_weights`, `m_family`, `m_manager`.** The right sentence is the same each time, and in `m_after` it is always the shortest. Change: two or three right sentences for each.

## Role 2: advanced student
**Score: 87/100. Open to students: YES.**

**Strongest points**
1. I build ALE, exact and sampled Shapley values, LIME, a Gaussian process with its evidence, Metropolis and AdamW myself.
2. The conclusions are honest: tuned plain SGD beats Adam on table A, and the capstone keeps the simple rule. I also tried a forest and boosting with 300 trees: the line stayed best.
3. Nothing is slow: the slowest program needs 1.5 seconds here.

**Problems**
1. **COULD, the most important one. Lesson 22, "shapley".** The lesson opens with a boosting model that refuses a person (chance 0.32) and asks "why was *I* refused?" That model is never explained: Shapley and LIME run on formulas, and the counterfactual on a logistic regression. Change: use `shares` on it. With 500 background rows it takes 0.02 seconds: base 0.14, income +0.01, debt +0.06, years +0.06, late payments +0.05.
2. **COULD. Lesson 23, "decide".** MCMC is recommended for "many unknown numbers", but runs only on one number whose answer is known. R-hat is never calculated. Change: walk over middle and strength of the 40 wards with four chains, and calculate R-hat.
3. **COULD. Lesson 25, "question".** Only after the test do I learn that about 4,000 samples are needed to decide. Change: estimate the width of the interval from the working rows, in the plan.
4. **COULD. Lesson 21, "trust".** All ranges are symmetric, and series with many zeros are missing; there, a forecast of 0 can win on MAE. Change: one page with quantile loss (lesson 12) and such a series.
5. **COULD. Lesson 24, "adam".** The table recommends Adam for neural networks, but both tests are convex. Change: a tiny network with equal tuning.
6. **COULD. Pace, lesson 25.** Twelve of 15 programs load and split the same table again. Change: fold these lines away.
