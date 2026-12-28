# Role 1: testing specialist
**Score: 86/100. Open to students: NO, until the one MUST is fixed; then YES.**

What I did: read the five lessons; built 200 variants of each of the 166 multiple-choice templates and 60 of each of the 102 coding templates; read one full example of each; re-graded the coding solutions with a different, equally correct way of rounding.

**Strongest points**
1. Real variety. Most templates give over 100 different questions. A ten-question multiple-choice exam uses all-new templates for three tries, so an old review does not help.
2. Length does not give the answer away. The right option is the single longest in only 7 to 11% of questions, and the shortest in 6 to 14%.
3. Wrong options come from real mistakes (weight not undone, validation score reported, vote instead of mean). "Nothing is wrong" is sometimes right, so students must read the code.

**Problems**
1. **MUST. Lesson 13, `k_log` and `k_outer`; lesson 15, `k_group`; rarely lesson 11 `k_fixbag`, lesson 12 `k_fix1`, lesson 15 `k_iso`.** Correct code is marked wrong when the value lies on a rounding tie. Example: the mean is 0.80225; pandas `.round(4)` gives 0.8022, Python `round()` gives 0.8023, and only the first is accepted: "means is wrong." With ordinary correct student code over 1,000 variants, 21% of `k_log`, 15% of `k_outer` and 5% of `k_group` failed. In a three-question topic test, one false "wrong" means failing. Change: in these templates, draw the data again when an unrounded answer lies within 1e-6 of a tie. Then check all lessons with both ways of rounding; earlier levels may have the same fault.
2. **COULD. All lessons, Exam 2.** About 19 of 102 coding prompts print the formula they test. `k_brier`: "1 minus the unrounded Brier score divided by q × (1 − q)"; `k_wilson` and `k_corr` give the whole interval. This tests translation into NumPy, not knowledge. Change: name the measure and move the formula to the hint in the practice drills. Keep it for Wilson.
3. **COULD. Lessons 13 and 15, repair tasks.** Some prompts give the diagnosis. `k_posfix`: "it does not sort, it uses n instead of n + 1…"; `k_fixrandom` lists its three mistakes. Change: say only how many mistakes there are.
4. **COULD. Lesson 13, `m_trap`.** Three options say the same thing ("A constant", "A straight line", "The curve with the lowest degree"), so the odd one out is always right. Change: use a middle candidate and "none, halving never removes a winner".
5. **COULD. Lesson 13, `m_first`.** Wrong options such as "The amount of printed output" need no knowledge. Change: use real but weaker settings, such as the number of trees in a forest or the solver.
6. **COULD. Lessons 14 and 15, number questions.** The right number is one of the two middle values in about 70% (lesson 14) and 67% (lesson 15) of cases; 50% would be fair. In `m_move` it is second lowest in 131 of 200. Change: reuse the `num()` helper of lesson 11, which gives the answer a random rank.
7. **COULD. Lesson 14, `m_folds`.** For "one from each patient, in random order", StratifiedGroupKFold is also valid, because every group has one row, but it is marked wrong. Change: remove that option in this case.

# Role 2: advanced student
**Score: 88/100. Open to students: YES.**

**Strongest points**
1. I build the real thing: forest, boosting with log loss, Gaussian-process search, SMOTE, isotonic pooling, conformal ranges. Several are checked against scikit-learn.
2. The lessons show where methods fail: OOB 0.94 on random labels, halving that drops the best k, SMOTE that gains nothing, 80% coverage that hides 63% in one group.
3. It prepares for research reading: corrected intervals, proper scores, exchangeability, and a paper with a reading plan in every lesson. The projects are demanding.

**Problems**
1. **COULD. Level 3 as a whole.** Stacking and blending never appear in these lessons or in the course plan, although the level is about strong ensembles. Change: add one page to lesson 13: out-of-fold predictions as features, a simple model on top, and a comparison with the best single model.
2. **COULD. Lesson 15, "meaning" and "fix".** Everything is yes/no, and the lesson does not say so. With three classes I would not know what to calibrate. Change: add a short page on one-against-rest curves, normalising, and temperature scaling.
3. **COULD. Lesson 12, "modern".** "You will meet three other libraries at work", but there is no line of code for them. Change: add a short example for my own computer: XGBoost or LightGBM with a validation set and early stopping.
4. **COULD. Lesson 13, "smart".** Halving stops at one fixed schedule. The lesson shows that the starting resource is a gamble but not the usual answer. Change: add a paragraph on Hyperband, which runs several schedules, and on stopping weak runs early.
5. **COULD. Lesson 12, "work".** `subsample` and `max_features` get one sentence each and no experiment, though both are common tuning choices. Change: add one small table of validation error for 1.0 and 0.5.
6. **COULD. Exams, all lessons.** Tasks have 2 to 11 solution lines and one idea each. Nothing in an exam asks me to join tuning, threshold and calibration. Change: add one longer "case" task at the end of Level 3 that goes from raw scores to a decision.
