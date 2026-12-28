# Council, Level 5: professor and researcher
Read: all five content.md, all project.py, parts of questions.py. I ran every content program and found no printed number that contradicts its text. ml-capstone: version of 28 December, 20:10.

## Role 1: university professor
**Score 87. YES**, after the MUST points.

**Strongest**
1. Theory checks its claims: Hoeffding, union bound and VC promise stand beside simulated gaps.
2. One thread through all lessons: a strong simple rule, a margin, and permission to say "keep the simple rule".
3. Two uncertainties (line, new case), prior checks and shrinkage are derived, calculated by hand and tested on new cases.

**Problems**
1. **MUST. ml-capstone, `decision`.** "the whole interval is above 0" (19.9 euros, 5.6 to 28.4), and the figure "Only the saving against 'read everybody' is clear". The interval rests on one miss. In my simulation with a true miss rate of 1/64, this "95%" bootstrap covered the truth in only 68% of 2,000 tests, and in 31% it lay wholly on the too-good side. The lesson's own Wilson limit (91.7% found) allows about 5 misses: 55 euros per sample, more than the 50 for reading everybody. Change: say that a bootstrap cannot imagine misses it has not seen; add the cost at the Wilson limit; soften the bullet and the figure title. Support the claim with the 398 working rows (25.5 euros) and the repeated splits.
2. **MUST. ml-capstone, `models`.** "For a fair comparison" uses a forest of 10 trees and boosting with 15 small trees, then says complex models "bring nothing that we can measure". Lesson 24 calls unequal tuning the main weakness of such a report. With 300 trees I get 0.113 (printed: 0.133), and with 100 to 300 boosting rounds 0.108 (printed: 0.126). The line (0.090) still wins, so honesty costs nothing. Change: say that the small sizes are for browser speed, and print the full-size results as a note.
3. COULD. ml-bayesian, `decide`. The only business decision uses Beta(1, 1) without a reason, after `estimate` showed how unrealistic it is and asked for "a second reasonable prior". With Beta(6, 34) for both letters, the chance that it pays falls from 83% to 76% and the mean gain from 22,600 to 13,400 euros. Show both.
4. COULD. ml-capstone, `decision`. "5 times narrower ... more than 4,000" has no target. If the true saving is 2.3 euros, 4,000 samples prove it only about half the time; if it is 9, far fewer are enough. Start from the smallest saving that matters.
5. COULD. ml-capstone, `why`. "uses lessons 1 to 24" is untrue: no clustering, recommender, forecasting or Bayesian step. Write "uses many earlier lessons", or add a posterior for the miss rate.
6. COULD. ml-theory, `adam`. The gradient derivations open the Adam topic. Move them to `convex`.

**Order.** Sound.

**What 25 lessons still lack** (none blocks opening)
1. Generalised additive models: the missing step between a line and boosting.
2. Generalised linear models for counts and amounts (Poisson, Gamma).
3. Few labels: semi-supervised learning, active learning, noisy labels.
4. Predicting time to an event with features; Data Science has only the survival curve.
5. Learning to rank and multi-label prediction.
6. Discriminant analysis, the natural partner of naive Bayes.
7. A study with dates, groups, gaps and categories together.

Add 1 and 2 first. PCA, causality and neural networks belong to the other courses.

## Role 2: researcher
**Score 84. YES**, after the MUST points.

**Strongest**
1. Current and cautious: Chronos-2 and a December 2026 benchmark, with "one study of one field".
2. The papers to read (Montero-Manso and Hyndman, Rudin, Gabry, Kingma and Ba, Varoquaux and Cheplygina) are well chosen, with a reading task.
3. Adaptive conformal ranges, AdamW and Slack's attack are rebuilt in code.

**Problems**
1. **MUST. ml-explain, `shapley`.** Unknown columns come "from a set of real rows". This mixes the case with other rows, so it creates the same impossible cases that `effect` warns about. The lesson never says so. A student will move to SHAP for related columns. I ran the lesson's own rent model: a flat of 145 m² with 6 rooms gets **−55** euros for its rooms; the truth is +95. Change: add a warning with this example, name the two choices (independent or conditional background), and advise one joint share for related columns.
2. **MUST. ml-explain, `ask`.** "The law can ask for reasons too" names only Article 86 of the AI Act, with postponed dates. For a refused loan, the reader concludes that no EU right exists today. The GDPR (Articles 15 and 22) already covers automated decisions, and the EU Court of Justice ruled on credit scoring (C-634/21, 2023; C-203/22, 2025). This is from memory: open the sources, then add two sentences.
3. COULD. ml-explain, `ask`. "Test a strong simple model first" stops at a line, a short rule and a small tree. Name additive models and explainable boosting, today's strongest interpretable rivals for tables.
4. COULD. ml-forecast, `many`. "A global model assumes that the rule is shared" conflicts with the paper recommended at the end, which argues that similar series are not required. Write "works most easily when".
5. COULD. ml-theory, `adam`. The evidence on optimisers ends in 2021. Add one dated sentence on the AlgoPerf benchmark and Muon, after opening a source.
6. COULD. ml-explain, sources. The original SHAP paper (Lundberg and Lee, 2017) and ALE paper (Apley and Zhu) are missing.
