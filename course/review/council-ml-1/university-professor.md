# Council: university professor, then researcher (ML Level 1)

Read: all five content.md and project.py; questions.py (very long lines cut). Ran all 81 Python boxes on scikit-learn 1.6.1: none failed, and I found no wrong number in the text.

## Role 1: University professor. Score 88/100. Open: YES, after the one MUST
**Strongest points**
1. Each model is built by hand, checked, then matched to scikit-learn: gradient check (lesson 3), normal equation against descent (lesson 2), softmax loop (lesson 3).
2. Evaluation is stricter than in many first courses: grouped and time splits, thresholds from costs, paired bootstrap, slices with counts.
3. Assumptions are stated where they matter, such as a / m against a / (a + m), and penalty on or off.

**Problems**
1. **MUST. ml-evaluate, curves**, "0.13 is about 13 times better than random order", and the quick check on 0.30 against 0.55. This teaches students to rank models by AP ÷ share of positives across data sets. The lesson's own example refutes that: the same quality of scores gives 0.86 / 0.50 = 1.7 times and 0.13 / 0.01 = 13 times. *Change:* add "This ratio also grows when positives get rarer, so do not use it to compare models on data with different shares. Use ROC AUC for that, or test both on the same rows." In the quick check, ask which result is hardly better than its own baseline (the second).
2. **COULD (first priority). ml-intro, project**, "at least 0.05, end with `Use it.`" The test has 60 rows, yet this lesson shows that even 100 rows move a score by about 8 points. I simulated a rule and a baseline that are both truly right 57% of the time, with independent errors: "Use it" appeared in 32% of runs. *Change:* add "0.05 is only an exercise rule. With 60 rows, such a gap can be luck; lesson 4 shows how to check."
3. **COULD. ml-logistic, learn**, "This is the same form as for the straight line. Only the way we calculate p has changed." Lesson 2 has a factor 2 and this formula has none, so careful students may suspect an error. *Change:* "The 2 of lesson 2 came from the square; log loss has none."
4. **COULD. ml-logistic, learn**, "The long calculation ... simplifies". The central result is stated, not shown. *Change:* an optional tap-to-open derivation: the slope of the loss for p, times p(1 − p), gives p − y.
5. **COULD. ml-evaluate, split**, "use cross-validation, which is in lesson 6". Lesson 5 already uses `cross_val_score` twice and asks exam questions about folds. *Change:* one short page in lesson 4 with a five-fold picture and loop; keep the depth in lesson 6.
6. **COULD. ml-evaluate, split.** The final fit is missing. *Change:* "After choosing, you may fit the chosen settings again on training plus validation rows, then test once. Check that the threshold still suits the new model."
7. **COULD. ml-evaluate, matrix**, "Recall and specificity describe the model." They also change with the patients: mild cases in screening are harder to find than ward cases. *Change:* add "if the ill people are similar in each place".
8. **COULD. ml-intro, first.** Two models are compared on 150 "new pumps"; the next topic says to use the test set once. *Change:* call them "pumps for choosing".
9. **COULD. All five, "About 2 hours with practice".** Each has 7,400 to 8,700 words outside code, 16 or 17 programs, 20 to 23 checks, drills, two exams and a project. I expect well over two hours. *Change:* time a few students and state that figure; suggest one topic per sitting.

**Order:** sound, because lessons 2 and 3 introduce scaling, pipelines and validation briefly when needed.

## Role 2: Researcher. Score 82/100. Open: YES
**Strongest points**
1. The paper guides are excellent: why it matters, three words, what to read first, what to skip. Preprint or published is stated.
2. The missing-data paper (GigaScience, 2022) fits its lesson exactly, and its result is reported with care.
3. Version honesty: code is pinned to 1.6, with a warning about `penalty`, `C` and `alpha` in 1.10.

**Problems** (papers I suggest are from memory: open and check each before citing)
1. **COULD (first priority). ml-evaluate, curves, sources and interview answer**, "Why is a precision-recall curve better for rare events?" The lesson presents the 2015 view as settled. Later work disputes it: McDermott and others, *A Closer Look at AUROC and AUPRC under Class Imbalance* (NeurIPS 2024), argues that AUPRC is not generally superior under imbalance and can favour some groups. *Change:* add "Researchers still debate this. The precision-recall curve shows the work behind each alarm; ROC AUC compares ordering across different shares." Reword the interview question: "When is it more useful?"
2. **COULD. Leakage has no paper**, although lessons 1, 4 and 5 all define it. *Change:* add Kapoor and Narayanan, *Leakage and the reproducibility crisis in machine-learning-based science* (Patterns, 2023), as second reading in lesson 4 or 5.
3. **COULD. ml-linear, paper**, Ruder, 2016. It predates AdamW, now a common default for large networks. *Change:* one sentence saying so, pointing to lesson 24.
4. **COULD. Age of the set:** 2012, 2016, 1998, 2015, 2022. Nothing is newer than 2022. Items 1 and 2 fix this.
5. **COULD. ml-linear, many**, "`np.linalg.solve(A.T @ A, A.T @ y)`". Forming XᵀX magnifies rounding errors. *Change:* add "In real work use `lstsq` or scikit-learn."
