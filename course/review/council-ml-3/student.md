# Council, ML Level 3: university student / non-native speaker

Checked: all five `content.md` files; `questions.py` skimmed. All 107 chart and example programs ran without error, and I looked at all 25 charts. The main numbers in the text match the output. The 23 explainers build; I judged them from source, not on screen. Not checked: project code, the seven other seeds in tuning/smart. The project parts of boost and imbalance were edited (09:03) after I had read them; the quotes below are still in the files.

## Role 1: second-year university student

**Score: 88. Open the lessons: YES.**

**Strongest points**
1. The written practice is like a real exam: short calculations (variance 9.2, leaf value 1.21, corrected interval −3.27 to 0.07) and long answers with full models.
2. Formula boxes explain every symbol, and most formulas are then tested by code or by hand.
3. Summary table, interview questions and "Mistakes to watch for" suit last-evening revision.

**Problems**
- **COULD. Some exam terms have no definition box.** Missing: *interaction* (boost/errors), *permutation importance* (forest/read, formula only), *Bayesian optimisation* (tuning/smart), *recalibration* and *Platt scaling* (calibration/fix), *quantile* (boost/gradient). Change: add a one-sentence `!def` for each.
- **COULD. boost/modern: the letter G changes its sign.** The bins page says "the sum G of the residuals". The next page says "G is the sum of the slopes of the loss", so −G is the sum of the residuals. Change: call the first one R, or add "Attention: this G is minus the G of the last page".
- **COULD. Summary tables miss formulas that the drills ask for.** Tuning: grid cost `v₁ × ... × k + 1`, and `1 − (1 − q)ⁿ`. Boost: leaf values Σ(y − p) ÷ Σ(p(1 − p)) and −G ÷ (H + λ). Calibration: skill score and the three Brier parts. Change: add these rows.
- **COULD. The standard names are hard to find.** Boost reports "average miss" everywhere; only the project says that this is the mean absolute error. Calibration calls the conformal errors "misses"; books say *conformity* or *nonconformity scores*. Change: give the usual name in brackets at first use.
- **COULD. One quantity has several letters.** The share of positives is s in imbalance and q in calibration. But q is also the quantile (boost, calibration), the weighted probability (imbalance) and the good part of the search space (tuning). Change: use one letter for the share in lessons 14 and 15.

## Role 2: student whose first language is not English

**Score: 85. Open the lessons: YES, after the one MUST below (a title and two sentences).**

**Strongest points**
1. Short sentences and everyday cases (buses, parcels, moves). New words are explained where they appear.
2. The explainers use tiny numbers, one step at a time. "Two rounds of boosting by hand" and "An honest range from nine past moves" should work even with weak English.
3. Most charts carry labels on the lines and a caption that states the message. 23 of 25 show what they say without a problem.

**Problems**
- **MUST. calibration/fix, chart "Before and after", right title "After: close to the line".** The picture does not clearly show this. Over the ten points, the mean distance from the line is 0.038 before and 0.033 after. In the upper half the green points now lie *above* the line: said 0.45, real 0.51; said 0.56, real 0.64. Between about 0.3 and 0.7 the red "before" curve is closer. By the lesson's own rule for luck (about ± 0.04 with 600 customers) this is more than chance. Readers who depend on pictures will be confused. Change the title to "After: the extreme ends are repaired", and add: "The largest gap falls from 0.11 to 0.08. In the upper half the model now promises a little too little; Platt scaling is not perfect here. The big gain is in the log loss."
- **COULD. imbalance/honest, chart of recall intervals: "±23" under the first bar.** The dot is at 80 but the bar runs from 49 to 94, so it is not 80 ± 23 (57 to 103). Change: print the ends, "49 to 94".
- **COULD. calibration/interval, chart "Both ranges cover 80%".** With a lift, the grey range goes below 0 hours. This is not explained. Change: add "A fixed margin can even give negative hours; cut the range at 0."
- **COULD. "limit" has two meanings.** In forest it is the split value in a node ("every limit halfway between") and also the cut-off for a decision ("at the usual limit of 0.5", "move the limit first"). Lessons 4 and 14 call the second one *threshold*. Change: write "threshold" for decisions in forest.
- **COULD. "miss" has too many meanings.** An error size ("average miss"), a case that was not found ("a missed fault"), a conformal error ("sort the misses") and the "miss rate" outside a range. Change: in calibration, use "error" for the conformal steps and "share outside" for the rate.
- **COULD. calibration/fix: "melt the two neighbours into one block".** The project says "merge". Use it everywhere.
- **COULD. tuning/compare: "t is the 97.5% point of the t distribution with J − 1 degrees of freedom".** This is the hardest sentence in Level 3, and I found neither term in ML lessons 1 to 10. Change: add "a number from a table; for 5 folds it is 2.776, for 25 splits 2.064", and name the lesson that teaches it.
