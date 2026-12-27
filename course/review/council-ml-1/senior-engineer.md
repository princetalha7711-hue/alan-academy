# Council: Machine Learning Level 1. Senior engineer, then hiring manager

**Checked:** all five lessons, the projects and all 180 question templates. I ran the 81 Python examples (scikit-learn 1.6.1): no crashes, and the quoted figures I compared match. All five reference solutions pass their tests, and all five question self-checks pass. I did not view the pages in a browser.

## Role 1: senior engineer. 84/100. YES, once the MUST is fixed

**Strongest points**
1. Leakage is shown, not only named: `label_printed` (0.996 falls to 0.648), the same patient on both sides (0.86 to 0.51), encoding before the split (R² 0.34 on noise).
2. By hand first, then checked against the library, including a gradient check and the hidden default penalty.
3. Production habits at beginner level: pipelines, unseen categories, saving the whole pipeline with versions, pickle risk, drift, thresholds from costs.

**Problems**

**MUST 1. ml-logistic, project, rule 1: "Do not scale the columns."** The lesson says to scale, and rule 6 suggests raw age (`{"age": 10}`). I ran the reference `fit` on 600 invented callers with raw age (18 to 90) and pain (0 to 10):

| | log loss |
|---|---|
| project `fit`, 2,000 steps | 17.72 |
| baseline | 0.658 |
| scikit-learn, no penalty | 0.496 |
| project `fit`, scaled columns | 0.496 |

Accuracy was 39%, and the odds ratio for ten years was 219; one step earlier it was 0.0. Nothing warns the student, because the tests use only small-range columns.
*Change:* scale inside `fit` and return weights in real units, as the lesson 2 project does. Smaller fix: say "columns must already be scaled; raw age will diverge", raise `ValueError` if the final loss exceeds the starting loss, and test it with raw age.

**COULD 2. ml-prep, project, `fit_transform(self, df, price, folds)`.** The lesson gives "Five rules make such a class work with pipelines", but `CarPrep` cannot go in one. `make_pipeline(CarPrep(), Ridge()).fit(...)` gives `TypeError: missing ... 'folds'`, and `clone` fails because there is no `get_params`.
*Change:* inherit from `TransformerMixin, BaseEstimator`, use `folds=None` with a default five-fold split, and add one test inside a pipeline.

**COULD 3. ml-evaluate, project, `best_threshold`.** The lesson says "Choose it on validation data... Confirm it on test data". The project returns the cost from the same rows used for choosing, with no test step.
*Change:* add `final_cost(y_val, s_val, y_test, s_test, miss, alarm)`.

**COULD 4. ml-evaluate, `best_threshold` and pairwise `auc`.** The threshold search took 0.07 s for 2,000 payments and 2.7 s for 20,000, so it grows with the square of the rows.
*Change:* one sentence: "At work, sort once and use cumulative sums, or `roc_auc_score`."

**COULD 5. ml-intro, project, `by_group`.** The hidden test scores groups on the full table, training rows included, and `report` never shows groups.
*Change:* test it on the hidden rows.

**COULD 6. ml-linear, "For 200 features, solve directly."** Forming XᵀX loses precision when columns are nearly copies. The warning covers only exact copies.
*Change:* add "In real code use `lstsq` or `LinearRegression`, not `solve(A.T @ A, ...)`."

**COULD 7. ml-logistic, "In version 1.10, `penalty` is gone and `C` is being replaced by `alpha`".** I could not confirm this offline, and my search of the lesson's source notes found no mention.
*Change:* recheck it, or say only "newer versions change these settings".

**COULD 8. Code style.** Examples use `rmse = lambda ...`, one-line `def`s and repeated data-making blocks.
*Change:* show one example in lesson 5 as a small, clean file with named functions and one test.

## Role 2: hiring manager. 70/100. YES to opening the lessons; NO to an interview on these projects alone

**Strongest points**
1. The interview answers are ones I want to hear: baseline first, suspect a 0.99 AUC, paired comparison of models.
2. Students learn to tie a model to a decision and to money, including when not to build one.
3. The project functions are real work: cost threshold, recall by group with "too few cases", out-of-fold encoding.

**Problems**

**COULD 1 (my top request). All five projects.** Each is six or so functions with fixed names, checked by hidden tests. Every student submits nearly the same code. There is no dataset to explore, no choice to defend and no written result. The evaluation and preparation projects never train a model.
*Change:* add one Level 1 closing project on a real public table with a licence: write the decision, choose the split, beat a baseline, build a pipeline, set a threshold or margin, test once, check groups, and write one page with limits. Mark it with a rubric, not only tests.

**COULD 2. All lessons, for example ml-intro: "All data in this lesson is invented."** This is honest, but five lessons without one real table leave the candidate unable to answer "What was wrong with your data?"
*Change:* use one small real dataset in lesson 4 or 5.

**COULD 3. ml-logistic, project.** It has no split and no baseline, though the lesson says "Forgetting the baseline" is a mistake.
*Change:* add `report(X_train, y_train, X_test, y_test)` with the model and baseline log loss.

**COULD 4. Project endings.** Nothing tells students how to show the work.
*Change:* add three lines: put it on GitHub, write a README with the result against the baseline, and state one limit. Say clearly that these are exercises, not portfolio pieces.
