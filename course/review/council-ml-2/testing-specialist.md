# Council 2: testing specialist, then advanced student

I read all five lessons, `questions.py` and `project.py`. I drew 3,000 variants of each multiple-choice template, graded the solutions of 1,000 variants of most coding templates (about 50 for six slow ones), and built 240 full exams per lesson.

## Role 1: testing specialist
**Score 81. YES, once the two MUST items are fixed** (each is a one-line change).

**Strongest points**
1. The improved `make_test` works. Every exam covered all five topics, and none held the same question twice.
2. No sampled coding solution was rejected. The right option is rarely the longest, and wrong options are mostly real mistakes.
3. The projects test edge cases that catch copied or careless code: ties, constant columns, very long texts, "prune must not change the old tree".

**Problems**
- **MUST, ml-bayes, smooth, `m_share`.** 4.4% of variants have two right answers. Example: 60 words, count 6, vocabulary 10. "7 / 70" is marked right and "6 / 60" wrong, but both are 0.1. It happens whenever count × V = total. Change: redraw while `c * v == t`.
- **MUST, ml-svm, margin, `m_remove`.** For "the only support vector of its class", the option "The boundary moves towards the deleted rows" is marked wrong, but it is normally true. In 301 simulated deletions the boundary moved that way in 275, the same number in which the street became wider. Change: replace that option with "The boundary moves away from the deleted rows".
- **COULD (first priority), all lessons: practice and exam share one pool.** Each topic has three coding templates. The endless drill shows their solutions, and Exam 2 draws from the same three with new numbers. A student who memorises 15 short programs passes. Change: add one or two exam-only templates per topic that the drill never shows.
- **COULD, fixed answers.** ml-fit `m_onese` always has the answer 3, always with options 2, 3, 4, 6. ml-knn `m_cos` is always 0. ml-bayes `m_density` is always class B. Change: vary the chosen degree; use some non-proportional baskets; let class A win sometimes.
- **COULD, the position in size gives the answer away.** In 19 of 36 numeric templates the right value has the same rank in at least 95% of variants. In ml-bayes `m_row` it is always the largest number; in ml-tree `m_gini` and `m_sse`, always the third smallest. Change: write five or six plausible wrong values, some on each side, and draw three.
- **COULD, ml-fit, `m_diag`.** Example: baseline 31, training 24, new 29, marked "underfits". New error is more than 1.2 × training, so the project's own rule would also report overfitting. This affects 4% of the underfitting variants. Change: keep the gap at 2 or less there.
- **COULD, ml-knn, `m_vote`.** 37% of variants offer nonsense such as "Wanted and wanted together". The labels after the first k are also always the wrong class, so "choose the label that is not at the end" always works. Change: fix the option text; mix the tail.
- **COULD, few judgement questions.** Most items ask for one calculation or one definition. Add items that show a short pipeline or a result table and ask "what is wrong here?" (leak, wrong folds, alpha chosen on test data).

## Role 2: advanced student
**Score 86. YES.**

**Strongest points**
1. I build the real algorithms and check them against scikit-learn: coordinate descent for lasso, sub-gradient SVM, a recursive tree, multinomial naive Bayes.
2. The lessons go past the usual introduction: bias-variance measured by simulation, grouped folds, one-standard-error rule, double descent, Nystroem, approximate search with recall, biased importance, tree instability.
3. Each lesson ends with a real paper and a reading plan, and the limits are honest (over-confidence, extrapolation, stored patient rows).

**Problems**
- **COULD (first priority), ml-svm, kernel:** "a second, equivalent form, called the *dual*". The dual is named but never written, although the code then uses `dual_coef_`. I cannot say where the weight of a support vector comes from or what C does to it. Change: add one formula box: maximise Σαᵢ − ½ΣΣαᵢαⱼyᵢyⱼK(xᵢ, xⱼ), with 0 ≤ αᵢ ≤ C and Σαᵢyᵢ = 0. Then three lines: α = 0 outside the street, between 0 and C on its edge, C inside it or on the wrong side; `dual_coef_` is α × y.
- **COULD, ml-svm, kernel:** nothing says that not every similarity function is a kernel. Lesson 23 (Gaussian processes) needs this. Change: two sentences: the table of all pairs must be symmetric and have no negative eigenvalues; sums and products of kernels are kernels.
- **COULD, ml-bayes, gauss:** linear and quadratic discriminant analysis appear nowhere in the ML lessons or plan. They are the natural next step from Gaussian naive Bayes, and a common interview topic. Change: one page: keep the correlations, share one covariance (straight border) or not (curved border), compared with `GaussianNB` on correlated columns.
- **COULD, coding practice stays easy.** Most reference solutions have 2 to 5 lines, the longest 9, and formulas are often in the prompt. The step up to the project is large. Change: one optional "stretch" task per lesson, for example grouped CV with selection inside the folds, a KD-tree query, or the pruning path of a tree.

**Does it prepare me for expert level?** Yes for practice and for Level 3: trees, instability and cross-validation lead directly to forests, boosting and tuning. For the theory in lessons 23 and 24, the SVM additions above matter most.
