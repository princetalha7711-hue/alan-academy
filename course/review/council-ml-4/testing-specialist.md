# Council, ML Level 4: testing specialist, then advanced student

**Checked:** all five lessons, question files, projects and keys. I built 200 variants of each of the 160 multiple-choice templates, graded about 200 variants of every coding solution with two other ways of rounding, broke about 50 correct coding solutions on purpose, and ran the five projects with 35 changed keys. Not checked: numbers printed by the examples, explainers, the browser.

## Role 1: testing specialist
**Score: 85/100. Open to students: NO, until the one MUST is fixed; then YES.**

**Strongest points**
1. Marking is far steadier than in Level 3: other rounding fails in only two templates, each in about 2% of variants or fewer.
2. Length gives nothing away in the tests: the right option is the longest in 6 to 11% of questions.
3. The project tests are strong. They caught wrong limits, a restarted generator and peaks sorted before rounding.

**Problems**
1. **MUST. Lesson 16, "steps", `k_fixloop`.** The task names three mistakes, one "in the place of the stop test". If a student repairs only the other two, the loop stops after one round, but 68% of 1,500 variants still say "Correct!". This confirms a wrong program for the central algorithm. Change: draw again until the program with only the stop test wrong gives another result.
2. **COULD. Four more tasks accept the mistake they should catch.** Share of variants that pass: lesson 20 `k_profile` with a plain product instead of the cosine, 88%; lesson 20 `k_vary` with the mean instead of the largest similarity, 54%; lesson 20 `k_ap` dividing by m instead of min(m, length), 41%; lesson 19 `k_rz` without the absolute value, 56%. Change: draw again until the typical mistake fails, or add one fixed check, such as a low outlier for `k_rz`.
3. **COULD. Lesson 19, `k_rz`.** Correct code is marked wrong in 1.7% of 3,000 variants: 0.6745 × 10 = 6.745 becomes 6.75 or 6.74, and `np.round(z, 2)` gives the other one. The tolerance in `qlib.py` starts at three decimals. Lesson 16 `k_falls` (one decimal) and lesson 17 `k_keep` (1.1 + 2.2 counts as "more" than 3.3) fail correct code in 0.4%. Change: round `k_rz` to 3 decimals; draw again on ties in the others.
4. **COULD. Lesson 20, project, `verdict`.** The rule "not above 2 standard errors" is not tested: a program with 1 standard error passes. Change: add a case with a gain of about 1.5 standard errors.
5. **COULD. Quick checks, all lessons.** One long option with a reason is nearly always wrong: "0.06, since all four of them have to succeed". In 41 of 104 checks exactly one option has such a clause, and it is right in only 2. Change: cut the clauses.
6. **COULD. Number questions, all lessons.** The right number is one of the two middle values in 63% (lesson 18) to 79% (lesson 19) of cases; 50% would be fair. Change: give the right answer a random rank.
7. **COULD. Lesson 18, `m_batch`.** The clumps always show the device, laboratory or branch, never the diagnosis. Change: let the diagnosis win in some variants.
8. **COULD. Lesson 18, `m_equal`.** In 0.4% of variants an option reads "False" or "IndexError". Change: remove equal options before drawing.
9. **COULD. Lesson 20, "rank", first quick check.** "In all, she took 6 other courses later" can mean 6 besides the 3 hits, so recall would be 3/9. Change: "In all, she took 6 new courses later, these 3 included."

## Role 2: advanced student
**Score: 86/100. Open to students: YES.**

**Strongest points**
1. I build the methods myself: k-means++, DBSCAN, EM, t-SNE with its cost, isolation forest, LOF and matrix factorisation.
2. The doubt is taught with experiments: maps of pure chance, HDBSCAN finding 20 groups in random points, a random split that picks the wrong winner.
3. The papers are critical ones (Dacrema, Chari and Pachter, ADBench), each with a reading plan.

**Problems**
1. **COULD, the most important one. Lesson 20, "factors" and "rank".** The lesson says "Judge the list, not the stars", but its factor model is judged only by RMSE. It never meets similar items or recent best-sellers on NDCG with a split by time. So I never learn whether factors help. Change: add the model to the comparison in "rank".
2. **COULD. Lesson 20, "factors".** Implicit data gets two sentences: "ALS handles this well." But the opening shop, the "rank" page and the project all use purchases or loans. Change: one short program for weighted ALS on 0/1 data, or a ranking loss.
3. **COULD. Lesson 17, "mixture".** "Look at cases with a low density p(x): this idea returns in lesson 19." It does not: lesson 19 never mentions mixtures or p(x). Change: score cases with `GaussianMixture.score_samples` in lesson 19, or delete the promise.
4. **COULD. Lesson 17, "choose".** Spectral clustering is missing, although lessons 16 and 17 use rings and moons. Change: one page that joins the neighbour graph with k-means and prepares for UMAP's graph.
5. **COULD. Lesson 19, "alerts".** Slow wear is only compared with an old reference. Change: a short CUSUM example on the same pump.
6. **COULD. Pace.** "Compare with random data" is taught from the start again in lessons 16, 17 and 18. Change: in 17 and 18, refer back in one line and show only what is new.
