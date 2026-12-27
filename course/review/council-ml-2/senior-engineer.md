# Role 1: Senior engineer
**Score: 86/100. Open to students: YES, after the one MUST below.**

**What I did.** Read the five lessons, projects and reference answers, and most of the question templates (the last few in each bank were cut off). Ran all example programs under scikit-learn 1.6.1: no errors, and the results I compared with the text match. Ran the five reference solutions on larger data: two real sets (diabetes, breast cancer), the rest generated.

**Strongest points**
1. Leakage is handled as in a real job: pipelines, whole-patient folds, vocabulary after the split, column selection inside folds, test set used once.
2. Hand-written code is checked against scikit-learn. The tree project gave the same number of leaves as `ccp_alpha` in all 30 comparisons I ran.
3. Honest limits: k-NN and kernel models contain training rows, naive Bayes is too sure, trees cannot extrapolate.

**Projects on realistic data**

| Project | Result |
|---|---|
| Model doctor | Diabetes data: test RMSE 55.7, baseline 72.3. Good |
| Similar homes | 400 homes, 8 columns, 5 values of k: 0.5 s. Good |
| Message sorter | 24% go to a person, 97.6% of the rest are right. Good |
| Quality control | Breast cancer: 3 missed, 98.6% accuracy. **Fails with rare faults** |
| Loan tree | 10,000 rows, depth 4: 3.9 s. Good |

**Problems**

1. **MUST. ml-svm, project, step 3**, "`train(X, y, lam=0.1, steps=2000)`". Faults on a factory line are usually rare, but the seeded test uses about 30%. I trained on 2,000 generated parts and tested on 2,000, with clearly shifted faulty parts (2 standard deviations in both columns), check limit 0.3, two seeds per rate:

   | Faulty | Missed, lam 0.1 | Missed, lam 0.001 | Missed, classes weighted |
   |---|---|---|---|
   | 10% | 90 of 215, 106 of 196 | 40, 35 | 3, 6 |
   | 5% | **113 of 113, 92 of 92** | 33, 30 | 1, 3 |
   | 3% | **65 of 65, 52 of 52** | 26, 20 | 0, 2 |

   At 5%, a correct solution passes every faulty part, sends none to a person and reports about 95% accuracy. `SVC` with the same balance does the same, so the cause is the setting, not the code.
   *Change:* warn about this in the lesson. In the project, weight each class's pushes by n ÷ (2 × class size), and add a test with 5% faulty parts that requires a low `missed`. Say that weighting costs false alarms (69 to 98 in these runs).

2. **COULD (do this first). ml-svm, project, step 5**, "`"pass"` for all others". A missing sensor value gives a score of NaN, and the part is passed. So is everything when all weights are 0. *Change:* "If the distance is not a finite number, write `"check"`", plus one test.

3. **COULD. ml-fit, project**, "No column of `X` is constant, also not in the training part of any fold". Rare 0/1 columns break this in real tables: one such column made every CV result NaN, and `choose` then crashed. *Change:* use spread 1 for constant columns, as the k-NN and SVM projects already do.

4. **COULD. ml-knn, project, step 6**, "`limit=1.5`". Distances grow with the number of columns. With independent columns, the share of ordinary homes refused was 0% with 2 columns, 10% with 6, 50% with 8 and 90% with 10. *Change:* divide the distance by √p.

5. **COULD. ml-bayes, project, step 6**, "`minimum=0.8`". The lesson warns "0.99 is not 99%", but the project uses 0.8 without checking it. *Change:* add a function that returns, for held-out messages, the share sent to a person and the share right among the rest.

6. **COULD. ml-tree, "Ask, divide, repeat", page 3.** `if g < best[0] - 1e-12: best = (g, j, t)` would not pass code review. *Change:* use the clear version from page 2.

# Role 2: Hiring manager
**Score: 74/100. Open to students: YES.**

**Would these projects make me interview this student? Not alone.** Someone who can explain their own pruning loop stands out, but I would see five files of functions and no result.

**Strongest points**
1. Algorithms from scratch, with exact specifications and edge cases.
2. The interview answers are short, correct and close to what I ask.
3. Business sense: "What does this mean for the company?", the hospital-beds message to managers, and unclear cases sent to a person.

**Problems**

1. **COULD (most valuable). All five projects** end when the functions pass. *Change:* add a last step with a supplied invented table: run your functions, print the result beside the baseline, and write three sentences: what you found, what you recommend, what could go wrong.

2. **COULD. All five projects** fix every function name, rule and rounding, so all correct solutions look alike. I cannot see judgement. *Change:* leave one choice open per project (check limit, alpha, minimum) and ask for the reason.

3. **COULD. End of level.** No project compares the models. *Change:* a short closing task after ml-tree: logistic regression, k-NN, naive Bayes, SVM and a tree on one table, same folds, one recommendation.

4. **COULD. All five projects** are NumPy, pandas or standard library only. *Change:* one step that compares the student's version with the library's.

No MUST for this role.
