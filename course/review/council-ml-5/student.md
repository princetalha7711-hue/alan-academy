# Council vote, ML Level 5: student roles

I read all five lessons completely, sampled about 40 generated exam questions, drew 13 of the 22 charts, and recalculated many hand examples. I found no wrong number.

## Role 1: second-year university student
**Score: 87/100. Open the lessons: YES.**

**Strongest points**
1. **Hand calculations like exam tasks.** Shapley orders, MASE, one Bayesian weight, momentum and two Adam steps are small enough to repeat on paper. The six `?write` tasks in each lesson have short and long model answers.
2. **Reasons, not only formulas.** "Why this form?" explains the square root in Hoeffding, the MASE scale and the Shapley weight. The limit 2 ÷ λmax is derived.
3. **The practice matches the teaching.** Every sampled question used a method from its lesson, with new numbers. Wrong options are typical mistakes, such as a forgotten square root in Adam.

**Problems**
- **COULD, ml-theory, `risk` and `capacity`.** "fail", "gap" and "D" replace the usual symbols. A lecture or textbook writes δ, ε and d_VC, so I would not recognise my own exam question. Only Adam gets a translation ("The paper calls them m and v"). *Change:* one line under each formula: "In textbooks: gap = ε, fail = δ, D = d_VC, rate = η."
- **COULD, ml-theory, `risk`.** "A limit for this distance is called the **gap**", but the programs then print "largest gap" and "real gap" for the distance itself. *Change:* use "distance" for the real difference and "gap" only for the limit.
- **COULD, ml-capstone, `models`.** The lesson says only "top model". Books say *meta-model* or *meta-learner*, and scikit-learn's argument is `final_estimator`. `StackingClassifier` is named without a line of code. *Change:* add both names to the definition, and a three-line example with `final_estimator` and `cv`.
- **COULD, ml-forecast, `why` and `trust`.** Trend, season, seasonal naive and rolling backtest are only bold words in the text, although exams ask for them. *Change:* make them `!def` boxes.
- **COULD, ml-bayesian, `estimate`.** The step from the posterior to ridge is one line: "Multiply by −2σ²". The log posterior itself stands outside a formula box, and there is no `?write` for this classic exam question. *Change:* box it, and add "Show that ridge is a MAP estimate" as a written task.
- **COULD, all summaries.** The tables are good for revision but leave out examined items: the formula of the adaptive range (ml-forecast), the sd of a new case and expected loss (ml-bayesian), the batch noise σ ÷ √B (ml-theory). *Change:* one row for each.

**Could I pass an exam from this?** Yes for calculation, explanation and code. A theory paper needs the symbol translation first. Definitions in boxes are quick to find; those in running text are not.

## Role 2: student whose first language is not English
**Score: 83/100. Open the lessons: YES, after the one MUST.**

**Strongest points**
1. **Short, direct sentences.** Difficult words are often explained at once: "**Malignant** means cancer", "*risk* means an average error, not a danger", and the warning about three meanings of alpha.
2. **The pictures carry the idea.** Labels stand next to the lines. The three Gaussian process curves, the impossible flats and the zigzag valley are clear without the text.
3. **The explainers go step by step.** I can follow the numbers when a sentence is hard.

**Problems**
- **MUST, ml-forecast, `trust`, "Adaptive range".** The word "miss" has two meanings on one page. The formula says "miss is 1 if the last value fell outside its range and 0 if not". The code directly below has `miss = np.abs(rng.normal(0, spread))`, the size of the error. The text before it also says "sort n misses". With the code's `miss` in the formula, the answer is wrong. *Change:* call the 0/1 value "outside" in the formula box and the text ("asked + g × (0.2 − outside)"), and keep "miss" for the size of the error.
- **COULD, ml-forecast, `lags` and `trust`.** "A zero for a broken till", "a till that reports differently". Learners know "till" as "until". *Change:* "cash register".
- **COULD, ml-explain, `shapley`; ml-theory, `convex`.** "Share" means a Shapley value in one lesson, a proportion in others, and the mixing number q in the definition of convexity ("every share q from 0 to 1"). *Change:* write "Shapley share" at first use in each topic, and "every number q" in the convexity box.
- **COULD, ml-capstone, `deliver`.** The model report says: "read samples with large nuclei first, from a chance of 5%". I do not understand what the laboratory must do. On these data the rule means: worst perimeter of about 88.5 or more (I checked: 111 urgent, 64 of 64 found). *Change:* write this number in the report.
- **COULD, projects of ml-explain (rules 2 and 4) and ml-forecast (rule 4).** One paragraph holds six to ten conditions, for example "For equal costs, take the change with fewer columns, then the one with the lower chance". *Change:* one bullet for each condition, and a small input with its expected output.
- **COULD, ml-explain, `effect`, chart "Two curves for one model".** Two panels share the width, and the labels are 9 to 9.5 points, so they are small on a phone. *Change:* put the panels under each other, as in the first ml-forecast chart.

**Do the pictures help?** Yes, very much. The language is simple enough; the main difficulty is one ordinary word with several technical meanings.
