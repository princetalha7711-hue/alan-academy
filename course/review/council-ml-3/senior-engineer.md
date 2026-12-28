# Council, ML Level 3: senior engineer, then hiring manager

**Checked:** all five content.md files and all five projects with their answer keys. Every key passes its tests; I then ran the keys on new data. I only skimmed questions.py and did not re-run every lesson example.

## Role 1: Senior engineer

**Score: 87/100. Open to students: YES, after the two MUST fixes (both in projects).**

**Strongest points**
1. "Balancing the data as a reflex" is named a mistake, and thresholds come from costs or capacity.
2. Failures are shown in code: OOB 0.94 on pure chance (turbines), calibration on training rows worse than no model, the 10,000-row early stopping default.
3. Project specs define missing values, constant columns, ties and errors.

**Problems**

1. **MUST. ml-boost, project, `report`: "use the model".** The only baseline is the mean, although the lesson lists "Forgetting the simple line" as a mistake.
   - On the project's own test data the expected answer is "3.7 minutes against 12.4 ... use the model". A plain line gets **3.1** on the same rows. The line won in all 12 further samples from the same generator (mean 3.25 against 3.73).
   - On scikit-learn's diabetes table the kit also says "use the model": 46.3 against 44.6 for a line.
   - *Change:* add a least-squares line (`np.linalg.lstsq`) as second baseline and a third answer, "keep the line". Give the test data a jump or curve, so that boosting can win honestly.

2. **MUST. ml-imbalance, project, `chances` + `queue`: "The expected gain of a check is p × amount − cost".** The tests feed the raw amount into a logistic regression, and rule 3 only allows scaling. The lesson's own example uses `np.log(amount)` and never says why.
   - For very large payments p becomes far too high, and `queue` puts exactly these first.
   - Over 30 samples from the project's generator (60 checks), the median promised gain was **30,532** euros and the real one **9,493**. With a log amount: 10,976 and 9,616.
   - The tests miss it: they check the *mean* probability and the ranking. The list still beat the simple rule every time.
   - *Change:* explain the log in the lesson. In the project, take the log of skewed columns or pass log amount in `X`. Add `"promised"` to `report`, beside `"net"`.

3. **COULD. ml-tuning, project, rule 3: "If `learn` stops with an error (any `Exception`) ... `float("inf")`".** I put a misspelled variable in a learner. The only message was "no candidate works"; the NameError was gone. *Change:* keep the last error and chain it: `raise ValueError(...) from last_error`.

4. **COULD. ml-tuning, "space".** The text says "tune the learning rate and let early stopping choose the number of trees", but no program does it. The searches use ridge, SVM, a tree and k-NN. *Change:* one `RandomizedSearchCV` over `HistGradientBoosting` with `early_stopping=True`.

5. **COULD. ml-calibration, project, `report`.** One test expects "Keep the old score: Brier 0.0380, corrected score 0.0383". That gap can be luck. For an already honest score, the kit said "Use the corrected score" in 3 to 11 of 60 runs. *Change:* add the number of rows and events to the sentence, and "too close to call" for tiny gaps.

6. **COULD. ml-boost, why + project.** The story starts with rush hour costing more per km. The project uses stumps, which cannot learn that. On the lesson's 1,200 deliveries the kit misses by 5.1 minutes; depth 3 gets 4.35. *Change:* one sentence in the project saying so.

7. **COULD. ml-boost, early stopping.** "use the latest rows for validation" is good advice, but no boosting code does it, and no project has dates. *Change:* one example with a time split beside a random split.

## Role 2: Hiring manager

**Score: 80/100. Open to students: YES, after the same two fixes.**

**Would these projects make me interview the student?** The fraud queue and calibration kit: probably, if the student can explain them. The forest and boosting kits alone: no, many candidates have rebuilt an algorithm. The tuner is the rare one: few juniors know nested cross-validation or a corrected interval.

**Strongest points**
1. Every project ends in a sentence a manager can use, and may say "do not use the model".
2. Money, team capacity and waiting cases appear in the work, not only AUC.
3. The interview answers are short and close to what I ask.

**Problems**

1. **MUST (same as engineer 1 and 2).** If a candidate shows me "use the model" and I beat it with a line in two minutes, the interview goes badly.

2. **COULD. All five projects: every choice is already made.** Names, tie rules and even the sentences are fixed, so I see careful coding, not judgement. *Change:* add one open decision per project (such as the validation split or the margin), with a written reason.

3. **COULD. "write three sentences: what you found, what you recommend, what could go wrong".** I would read this first, and it has no example. *Change:* show one good and one weak version.

4. **COULD. The five projects never meet.** *Change:* a short closing task that joins the fraud queue with the calibration kit and compares promised with real euros.

5. **COULD. ml-boost, "modern".** XGBoost and LightGBM appear in many job adverts, but only in tables here. *Change:* a ten-line example marked "run this on your own computer".
