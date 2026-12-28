# Independent review: ML lessons 21, 23 and 24 (2026-12-28)
Verdict: no BLOCKER. 8 FIX, 9 NICE. Fix first: 1.1 (the project says "Use the model" where a one-line rule is as good) and 1.2 (basic words are never explained to students without the Data Science course). Line numbers are those of content.md unless a file is named.

Word limit: check.py counts 7,393 (forecast), 7,500 (bayesian) and 7,499 (theory), and the limit is 7,500. Lessons 23 and 24 need cuts for each addition; proposals are given below.

## 1. ml-forecast (21)
**BLOCKER:** none.

1. **FIX (first priority).** Project, lines 740 to 748: the only rivals are last week's value and the mean of four same weekdays. Two short rules without any training are often as good as the model. I ran the reference on 30 invented tables of each kind (25 shops, 210 days, 12 test weeks):

   | Data | "Use the model" | mean MASE: best present rule | model | short rule |
   |---|---|---|---|---|
   | noise around a fixed level, no weekday pattern | 30 of 30 | 0.806 | 0.733 | 0.730 (mean of the last 28 days) |
   | moving levels, drift 0.03, as in the project test | 30 of 30 | 0.991 | 0.881 | 0.883 (mean of 4 weekdays × last week's mean ÷ 28-day mean) |

   In none of these 60 tables was the model 5% better than the best short rule. So the sentence recommends a model that is not needed. Add after line 746 (no test changes):
   "Before you believe `"Use the model"`, test two more short rules on the same weeks: the mean of the last 28 days, and the mean of the four same weekdays × last week's mean ÷ the 28-day mean. In our 60 invented tables the reference always said "Use the model", but it was never 5% better than the best of these rules. If one of them is as good, use the rule."
2. **FIX.** Lines 27, 253, 522, 688 and 695: the lesson builds on Data Science lesson 13, which these students have not done. "Trend", "season" and "rolling backtest" are not explained in it, "MASE" is used in line 253 but explained only in line 530, and "seasonal naive" is asked in lines 688 and 695 and in the coding tasks `k_horizon` and `k_mase` without ever being defined.
   - Line 27, replace "Data Science lesson 13 taught the parts of a series, simple forecasts and backtests. This lesson turns" with: "A **trend** is a slow change of the level. A **season** is a pattern that repeats, such as a week. The rule "same day last week" is called the **seasonal naive** forecast. This lesson turns"
   - Line 253, replace "Errors are MASE values (Data Science lesson 13): below 1 is good." with: "Errors are MASE values: the mean miss divided by the usual change from one week to the next. Lower is better; the last topic explains it."
   - Line 522, replace "Data Science lesson 13 introduced the rolling backtest. With a learning model, three points are new." with: "A **rolling backtest** repeats the real situation: stand at a past date, forecast the next days, compare, move on, and repeat. With a learning model, three points matter."
3. **NICE.** Line 382: "the classical ARIMA" is never explained. Replacement: "and ARIMA, a classical model for one series,". Line 235: "a form of exponential smoothing". Replacement: "a form of exponential smoothing (an average in which recent days count more)".
4. **NICE.** questions.py, the right option is too often the longest: `m_split` 51% and `m_cold` 49% of 300 draws. Tested replacements:
   - `m_split`: `rng.choice(["", ", so that no test row belongs to a known series"])` → `rng.choice(["", ", so that no test row belongs to a known series", ", so that no test row belongs to a known series"])` (gives 37%)
   - `m_cold`: give the long wrong option ("... trained now and again every evening with the new sales of the day") twice in its `rng.choice` list (gives 31%)

## 2. ml-bayesian (23)
**BLOCKER:** none.

1. **FIX.** Project, rules 4 to 6: the helper can contradict itself. If all wards have the same real rate, `report` rightly says "Keep the overall share", but `visits` still names wards. 300 tables, 25 wards with 5 to 39 patients, real rate 0.12 everywhere, limit 0.15, visit 300, saving 1,000: in 283 tables the report kept the overall share, and in 25% of these at least one ward was on the visit list, although no ward was above the limit. The text never connects the two results. Add after line 772 (no test changes):
   "Read rules 4 and 6 together. If the report keeps the overall share, the wards show no useful difference, so do not choose visits by this list. In our test with equal real rates, the list still named a ward in 25% of such tables."
   Cut to stay inside the limit: line 681, delete "In December 2026 the PyMC home page shows version 6.3.2, and the Stan manual version 2.40." It is correct today, but it ages in weeks and helps nobody. Also make cut 2.
2. **NICE.** Lines 577 and 584 refer to Data Science lessons 21 and 20. The ideas are explained on the spot, so nothing is missing, but the student may think so. Line 577: delete "(Data Science lesson 21)". Line 584: replace "Data Science lesson 20 introduced **Thompson sampling**: draw" with "**Thompson sampling** does this: draw".
3. **NICE.** Line 774: the shares 39%, 9% and 1% depend on the sizes of the wards. My tables (12 small and 13 large wards, equal rates) gave 32%, 12% and 2%. Replace "In 300 invented tables of 25 wards with equal real rates" with "In our 300 invented tables of 25 wards with equal real rates (yours may differ)".

## 3. ml-theory (24)
**BLOCKER:** none.

1. **FIX.** Line 361: "Its **eigenvalues** are the curvatures along special directions (in Data Science lesson 9 they were the spreads)". No earlier Machine Learning lesson uses the word, and the limit of the rate, κ, several templates and the project need it. Replacement:
   "For some special directions, H only stretches: H @ v = λ × v. Each such factor λ is an **eigenvalue**, and here it is the curvature along the direction v. NumPy's `eigvalsh` calculates them. None may be negative anywhere."
2. **FIX.** Line 628: "With beta2 = 0.9, s moves towards 16, and the step stays near the rate." Not true at the start. With s = 0 at first and no correction, the steps are 3.16, 2.29 and 1.92 × rate, and 1.24 × rate at step 10. Replacement:
   "RMSProp forgets old slopes. With beta2 = 0.9, s starts at 1.6 and moves towards 16. So the first step is 3.2 × rate, and later steps come close to the rate. Adam corrects this start."
3. **FIX.** Project, line 841: plain descent is kept if its mean is below the constant's by any amount. On pure noise (40 tables with a yes/no outcome, 40 with a number; 300 training rows, 6 columns, margin 0.01) the reference said "Keep plain descent" in 13 of 80 tables, although nothing can be predicted. The margin protects only the switch. The smallest change is a note after line 842:
   "The margin does not protect the second sentence. On 80 tables of pure noise, the reference still kept plain descent in 13. If its loss is lower than the constant's by less than your margin, use the constant."
   (A change of the rule itself would break the test "the gain must be more than the margin", where plain is 0.05 better than the constant with margin 0.05.)
4. **FIX.** questions.py, `m_fairavg`: the wrong option `(g1 + g2) / 2 + .05` often lies almost on the right one, for example −5.47 against −5.45 (slopes −6 and −5), and 4.53 against 4.55. A student who rounds once is marked wrong. Replacement: `a / .81` (divides by 0.9² instead of 1 − 0.9²). Tested with 300 draws: no option within 1% of the right one, no equal options.
5. **NICE.** Line 245: four points on one line are not covered by the proof. Replace "**One point inside the triangle of the others, or on its edge.**" with "**One point inside the triangle of the others, on its edge, or all four on one line.**" and "It cannot be "yes" alone" with "A point between others cannot be "yes" alone".
6. **NICE.** Line 363: "A ridge penalty alpha × w² adds 2 × alpha to every eigenvalue." This holds if the penalty is added to the **mean** loss and to every weight, also the bias. scikit-learn's `Ridge` adds it to the sum. Replacement: "A penalty alpha × w² for every weight, added to this mean loss, adds 2 × alpha to every eigenvalue."

Cuts for lesson 24: line 757, shorten to "A lower training loss is not the goal | The decision needs the loss on new rows." Line 741, delete "Scaling is simpler, but it fills a large table of zeros." Line 805: delete ", with interactive pictures". Then count again with check.py.

## All three lessons
1. **NICE.** Several templates have few different question texts: `m_when` 8, `m_seriescol` 10 and `m_dirrec` 10 (forecast), `m_patterns` 18 (theory). The options change, so this is not a fault, but a student who repeats the drill will see the same sentence.
2. **NICE.** Lessons 23 and 24 stand at the word limit. Any later addition needs a cut.

## Checked and fine
- Read in full: content.md, project.py and answers.py and questions.py of all three.
- check.py on all three: "all good", no project problem, no example raises an error. I compared the numbers in the text with the output, and recalculated the pencil examples, explainers, quick checks and written-exam answers. The only mismatch is 3.2.
- Claims that rest on one seed, tried with others: local against global models with 8 weeks (12 seeds, same result each time), direct against recursive at day 14 (12 of 12), fixed against adaptive range (59 seeds, coverage 0.47 against 0.81 later). `BayesianRidge` and `RidgeCV` have almost the same penalty (20.2 and 18.9). Upper limits 0.25 and 0.10 for 0 of 12: right.
- 99 multiple-choice templates, 300 draws each: no equal options, no fillers, random rank of the right number. Each template read for one defensible answer: only 3.4 needs a change.
- Projects: every test compared with the brief; I found no rule that is tested but not stated. Forecast reference with a fixed level (25 shops, weekday pattern): never "Use the model" in 40 tables; also sensible with closed Sundays, spikes, stock-outs and one giant shop. Bayesian reference with equal rates: "borrow" in 12% with margin 0.02. Workbench: "Switch" in 1 of 80 noise tables.
- All 13 charts drawn and looked at: titles agree with the data, no overlapping labels.
- Quick checks: the right option is the longest in 4 of 18, 3 of 17 and 4 of 18.
- Sources, 11 web calls. Confirmed: M5 (5,507 teams, 42,840 series, 22.4%, 7.5%, LightGBM average), arXiv 2612.08361 (17 models, 1,000 series, four not distinguishable, 2.3 s against 3,404 s, naive beats 6 of 16, pretraining not counted), Ben Taieb (111 series, multiple output best), Chronos-2 (17 October 2025), Gibbs and Candès (2021), Montero-Manso and Hyndman (2020, revised 2021), Schmidt (fifteen, revised 2021), CS229 (23 August 2026, chapter 8), Gabry (2017, version of 2018), PyMC 6.3.2, Stan 2.40 with the limit 1.01.

## Not verified
- The web tool gives a summary, mostly of stored copies; two long PDFs were read only in part.
- "December 2026" for arXiv 2612.08361: the page text shows no date; it follows from the arXiv number.
- NN5 as "daily cash withdrawals" and the update formula of the adaptive range: not on the opened abstract pages. Both agree with my own knowledge.
- Not opened again: Hyndman's book, the scikit-learn pages, Rasmussen and Williams, BDA3, Russo, Goh, Boyd, Loshchilov, Kingma. The VC bound with the constants 8 and 4, d + 1, and the sine example are standard results that I know, not checked on a page.
- Charts were not looked at in the app or at 330 px. Not done: browser Python, app tests, playing the explainers.
- Coding tasks were read and run by check.py, not solved in other ways.
- No lesson file was changed. Scratch files are in /tmp/review5/.
