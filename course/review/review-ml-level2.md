# Independent review: ML lessons 6 to 10 (2026-12-27)
Verdict: no BLOCKER found. 11 FIX, 9 NICE. Fix first: 4.1 (SVM project without scaling), 1.1 (question marks an overfitted model as a good fit), 4.2 and 2.1 (two defensible answers).
**The sources are NOT checked.** All 29 page requests failed with a usage limit (resets 20:10 Karachi time). Links, authors, years and claims taken from pages still need a reviewer.
Versions reviewed (content.md): ml-fit 15:33, ml-knn 15:30, ml-bayes 15:29, ml-svm 15:37, ml-tree 15:26.

## 1. ml-fit
1. FIX. questions.py, `m_diag`, `(rng.randint(8, 10), rng.randint(11, 12))`. The "right" answer is "The fit is good: low error and a small gap", but the pairs include 8 and 12 (validation 50% higher). The lesson suggests 20% as the limit, and the project's `diagnose(8, 12, 30, 7)` returns "overfitting". Of 666 such draws, 63% break the 20% rule. Replacement: compute `t = rng.randint(8, 10)` first and use the pair `(t, t + 1)`.
2. FIX. project, intro: "No column of `X` is constant." That is not enough. A rare 0/1 column can be constant in the training part of one fold. I tested one with a single 1 in 60 rows: every mean and se became `nan`. Replacement: "No column of `X` is constant, also not in the training part of any fold."
3. NICE. project, rule 1: "Row i goes to fold i % k". With daily data and k = 7, each fold is one weekday (tested). Add after rule 1: "This is fair only if the rows are in random order. Mix them first if they are sorted or follow a calendar."
4. NICE. curves, first example, comment "# average over 40 samples of m days": the code takes the median (`np.median`). Replacement: "# median over 40 samples of m days".
5. NICE. questions.py, `m_parts`: in about 8% of draws two wrong options are equal, and a filler such as "0" or "None" appears (bias 2, variance 11, sd 2). Replacement: add one more wrong option, `f"{t + s}"`.
6. NICE. questions.py, `m_fits`: the right option is the longest in 53% of 400 draws (chance is 25%). Replacement: use `f"{s * k * r + k}"` in place of `f"{s + k + r + 1}"`.

## 2. ml-knn
1. FIX. questions.py, `m_weight`: "Which label wins?" In 32% of draws two options name the winning label, for example "“healthy”, by 1.33 to 1.00" and "“healthy”, by 2 votes to 1". Both answer the question as asked. Replacement: "What is the result of the weighted vote?"
2. FIX. space, "What to do", code: `search = GridSearchCV(pipe(), {"pick__k": [...]}, cv=5)`. `GridSearchCV`, and the name with two underscores, are used without a word. No lesson from 1 to 6 uses them, and lesson 9 builds on them. Add before the code: "`GridSearchCV` cross-validates every value in a list, keeps the best one and fits the pipeline again on all training rows. `pick__k` means: the setting `k` of the step `pick`."
3. NICE. questions.py, `m_share`: in about 2% of draws the text is "With k = 10, 1 neighbours ... the share is at least 0.0". Everything reaches a threshold of 0. Replacement: `m = rng.randint(6, 12) * k // 20` (this gives at least 3 neighbours, so the threshold stays above 0).
4. NICE. project, rule 6: "the number of homes used, and the lowest and highest price among them". With identical homes, `estimate` uses only those, but the reference counts all k. Tested: two identical homes at 300 and 320 give "Estimate 310.0 from 5 similar homes (245.6 to 320.0)". Replacement: "the number of homes that `similar` returns, and the lowest and highest price among them (also when `estimate` used only identical homes)".

## 3. ml-bayes
No problem found in the text, the numbers, the charts, the questions or the project.

## 4. ml-svm
1. FIX (first priority). project, rule 3, `train(X, y, lam=0.1, steps=2000)`. The text never says that the columns must be scaled before training. This is the problem that the council marked MUST in lesson 3. I ran the reference on 400 invented parts with a length near 50, a width near 0.8 and a weight near 1,200:

   | | objective on training parts | result on 200 new parts |
   |---|---|---|
   | zero weights | 1.0 | - |
   | raw, 1,999 steps | 630.9 | 145 good parts rejected, accuracy 0.275 |
   | raw, 2,000 steps | 1,051.5 | all 55 faulty parts passed, accuracy 0.725 (always "good": 0.725) |
   | scaled with `fit_scale` | 0.336 | accuracy 0.905, the same as `SVC` |

   Replacement, at the start of rule 3: "`X` must already be scaled: subtract the mean and divide by the sd from `fit_scale`, learned on the training parts only. Scale new parts with the same two arrays. With raw columns the steps jump around and never settle." The tests already use scaled parts, so they do not change.
2. FIX. questions.py, `m_tool`: "3 million short texts with 40,000 word columns", right answer `LinearSVC`. `SGDClassifier(loss="hinge")` is also an option, and the lesson's own table says "very many rows, or data that arrives in parts" for it. Two defensible answers. Replacement: "30,000 short texts with 40,000 word columns, all in memory".
3. NICE. work, grid example: once 2.2 is done, add "`GridSearchCV` (lesson 7) tries all 4 × 4 = 16 pairs; `svc__C` is the setting `C` of the step `svc`."

## 5. ml-tree
1. FIX. prune, text under the first chart: "Its last leaves hold one or two loans each." Not true for all leaves. Of the 138 leaves, 59% hold one or two loans; the largest holds 57, and 489 of the 600 loans are in leaves with three or more. Replacement: "More than half of its leaves hold only one or two loans."
2. FIX. grow, dry soil and watering page: "A rule such as "stop when the gain is small" would give up at the root." The student is not told that the lesson's own `grow` does exactly this: "a question must beat the group itself". I ran it on this data: it returns a single leaf, 0.5. The project does the same (gain above 0, else `None`), while scikit-learn without that rule finds the perfect tree. Add: "Our own `grow` has this weakness too: it stops when no question has a gain above 0, so it returns one leaf here. scikit-learn goes on, because it also accepts a question with a gain of 0."
3. FIX. project, rule 3, for the same reason. Add at the end: "This rule stops at the root when two columns help only together, as in the watering example. scikit-learn can therefore give a larger tree."
4. FIX. exam practice, model answer 5: "A group becomes a leaf when it is pure, when no question can separate its cases, or when a limit ... is reached." This describes scikit-learn, not the student's `grow`. Replacement: "... when it is pure, when no question can separate its cases (some programs also stop when no question has a gain above 0), or when a limit ... is reached."
5. NICE. project, rule 5: "Write thresholds with the format `:g`". This keeps only six digits: 123456.5 becomes "123456" and 1234567.5 becomes "1.23457e+06". Add: "(`:g` shows six digits, so give large amounts in thousands)".

## All five lessons
1. FIX. Repeat the source check when the limit is over: 31 links. Start with the claims that rest only on a page: Cover and Hart ("at most twice"), Beyer ("10 to 15 dimensions"), Ng and Jordan (15 charts in Figure 1), `probability=True` deprecated since 1.9, and the Strobl paper.
2. NICE. ml-fit, ml-knn, ml-svm and ml-tree link to scikit-learn "stable" (the evidence lists say it showed 1.10), while the course runs 1.6.1. ml-bayes and Level 1 now use /1.6/. Replacement: use the /1.6/ addresses, after opening them. Exception: keep "stable" for the `SVC` page in ml-svm, because the deprecation is newer than 1.6.

## Checked
- Read in full: content.md, questions.py, project.py, answers.py and the evidence lists of all five lessons; both briefs, no-skipping.md, the Level 1 review and the four council reports.
- check.py on all five: "all good", no project problem, no example raises an error. Compared the numbers in the text with the output, and recalculated the pencil examples, explainers and written-exam answers by hand. Apart from the points above I found no mismatch.
- Each multiple-choice template 400 times (fillers, equal values, length of the right option), plus reading each for one defensible answer.
- Looked at all 25 charts as small overviews: titles agree with the data. Recalculated 87% to 59% and "about 70%" in ml-knn.
- Projects: compared each test with the text, and ran the references on other data. fit: income in euros agrees with scikit-learn. knn: 200 homes with raw metres are fine. bayes: 500 new messages agree with `MultinomialNB`. svm: see 4.1. tree: income in euros is fine.
- scikit-learn 1.6.1: the `SGDRegressor` and histogram boosting source has no return to a best round, as ml-fit says.
## Not checked or not certain
- No source page was opened (see above).
- Lessons 1 to 5 were only searched for single terms and rules, not read again.
- Coding templates: read, and run by check.py; not solved in other ways.
- Not done: browser Python, app tests, charts at phone size, playing the explainers in the app, references to Data Science lessons.
