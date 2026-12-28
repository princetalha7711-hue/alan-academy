# Independent review: ML lessons 11 to 15 (2026-12-28)
Verdict: no BLOCKER found. 13 FIX, 12 NICE. Fix first: 5.1 (question contradicts the lesson's own luck rule), 1.1, 2.1 and 3.1 (two defensible answers), 4.2 (project test checks a choice that is not stated).

## 1. ml-forest
1. FIX. questions.py, `m_bugrf`, bagging case (`m={p}   # {p} features in all`, one third of draws). Right answer: "This is only bagging: each node can use every feature". The wrong option "The features are not random, so the trees stay alike" is always beside it, and it is also true: with all features allowed, nothing is random. Replacement for that option (it still fits its own case, the `argsort(gains)` code): `"Only the features with the best gains are offered, so the trees stay alike"`.
2. FIX. project, last paragraphs, "Judge your forest with `report(y, chances(forest, X, oob=True), visit, failure)`". Any gain above 0 gives "Use the forest". On pure noise (200 machines, 10% failures, 40 tables) the reference said "Use the forest" 13 times with costs 50 / 400 and 3 times with 50 / 1000. Add after "would know each other.": "A small gain can be luck. Even with columns that say nothing, a table of 200 machines can end with `Use the forest`. Trust a gain only if it is clear, and check it on new machines."
3. FIX. Quick checks: the right option is the longest in 0 of 19 (the guide asks for about a quarter, "not never"). Replace four right options:
   - flats of 100,000 to 600,000: "At most 600,000, since each tree gives a mean of the prices it was trained on"
   - training accuracy 1.00, OOB 0.81: "About 0.81, since those rows were new to the trees that judged them"
   - RMSE 5.1 against 5.0: "The line, because the gain is within the noise and it is easier to explain"
   - row 12: "Trees 3 and 4, which did not see row 12 in training"
4. NICE. random, "Two details in the code". There is a third difference from scikit-learn. If the m drawn features allow no useful question, the student's node becomes a leaf; scikit-learn goes on to other features (its reference page says so; I also tested it with 9 constant columns of 10). Add a bullet: "If the drawn features offer no useful question, our node becomes a leaf. scikit-learn then looks at more features until it finds a possible split." The project follows the student's version, which is fine.
5. NICE. why, "oil quality" and the chart label "oil quality index". In the data a HIGH value raises the risk (`oil > 8`), so high "quality" is bad. Replacement: "oil wear" in the text, "oil wear index" on the axis, and "only old buses with a high oil wear index are at high risk".
6. NICE. questions.py, `m_report`: the right number is always the second smallest (500 of 500 draws). Replacement for the wrong option `f"About {(1 + o) / 2 + .001:.2f}"` in half of the draws: `f"About {(b + o) / 2 + .001:.2f}"`.

## 2. ml-boost
1. FIX. questions.py, `m_loss`, the three "Absolute error" cases (25% of draws), for example "House prices contain some typing errors, and the median is wanted". "Quantile loss" is marked wrong, but with q = 0.5 it also gives the median, and the lesson trains exactly that model ("0.5 quantile"). Replacement: for these cases show the wrong option as `"Quantile loss with q = 0.9"`.
2. NICE. Fewer than 15 different situations (the guide's minimum): `m_valid` 8, `m_interact` 10, `m_leak` 10 wordings; `m_versus` has only 5 right statements and `m_mono` 6. Additions:
   - `m_valid`: ("300 students with ten tests each, to predict for new students", "Some students, with all their tests"); ("hourly bike rentals of two years, to predict next month", "The latest months"); ("one row per order, mixed, all from the same day", "A random part of the rows").
   - `m_interact`: ("night work tires new staff, but not experienced staff", 1); ("salt lowers the harvest only on clay soil", 1); ("each extra passenger adds the same fuel on every route", 0); ("each kilometre adds two euros at any time of day", 0).
   - `m_mono`: "The fuel used on a trip may only rise with the load"; "The delivery price may only rise with the weight of the parcel".
3. NICE. gradient, "The trees add up **log-odds** F". Lessons 3 and 15 write "log odds". Replacement: "log odds" everywhere in this lesson and its questions.
4. NICE. work, "Use permutation importance on new data (lesson 10)". Lesson 10 explains it in one sentence; lesson 11 teaches it with a formula and code. Replacement: "(lesson 11)".

## 3. ml-tuning
1. FIX. questions.py, `m_flow`, case "Hold back ... look at the score on the held-back rows each time, and report the best one as a test score" (27% of draws). Right answer: "The test rows took part in the choice". The option "The winner's score is reported without an outer loop" is also true there. Replacement for that option: `"The winner's cross-validation score is reported as the final accuracy"` (still right for its own case, and false here, because no cross-validation is used).
2. FIX. smart, "We tried four other seeds for the search. Three times the errors were equal again. Once halving removed good candidates too early". True for seeds 1 to 4, but it makes the risk look smaller than it is. I ran seeds 1 to 7: four were equal, three worse. Replacement: "We tried seven other seeds for the search. Four times the errors were equal again. Three times halving removed good candidates too early, and its test error was higher: 4.80 instead of 4.31, 5.00 instead of 4.64, and 4.55 instead of 4.32."
3. NICE. smart, formula "`candidates = n // f^i`" beside "In scikit-learn 1.6 this is `HalvingRandomSearchCV`". The user guide gives the same formula, but the installed 1.6.1 rounds up (20 candidates, factor 3: 20, 7, 3) and stops when `factor` or fewer candidates are compared. The student sees `[27, 9, 3]` here, while the hand-made version goes down to 1. Add below the program: "scikit-learn stops when a round compares no more than `factor` candidates, and takes the best of them. It also rounds the number of candidates up, not down."
4. NICE. project, rule 5: it is not said what `tuned` gets if the winner stops with an error on the outer fold, although rule 6 has a sentence for infinite errors. Add: "If the winner fails on the outer fold, its error is `float("inf")`, as in rule 3."

## 4. ml-imbalance
1. FIX. rare, below the table: "In the last two columns, the rule "always no" beats this useful alarm on accuracy." Not true for the first two rows (87.5% against 50.0%, 93.5% against 90.0%). Replacement: "In the last two rows, the rule "always no" beats this useful alarm on accuracy."
2. FIX. project, rule 3, "scale with the mean and standard deviation of the chosen rows". A student who uses the sample standard deviation (`ddof=1`, the pandas default) fails the test "median of X for missing values, then scale with the chosen rows" (I tested it). Replacement: "scale with the mean and the standard deviation of the chosen rows (`np.std`, which divides by n)".
3. FIX. Quick checks: the right option is the longest in 0 of 22. Replace five right options:
   - highest probability 0.27: "Choose a threshold that fits the costs of a check and of a miss"
   - SMOTE and plain model cost the same: "The plain model: it is simpler, trains faster, and its probabilities can be used without a correction"
   - 30 alerts a day: "On many days there will be more than 30 alerts, and some cases will have to wait until later"
   - 25 positives: "Rough: recall looks only at the 25 positives, not at the 100,000 rows of the table"
   - 9 known cases: "Anomaly scores, checked by people, because next month's cases will look different"
4. NICE. project, rule 6: the model wins with any larger net. With columns that say nothing (40 trials, 40 checks a day, against "the 40 largest amounts") the reference said "Use the model" 9 times. The "Few frauds" sentence helps. Add after rule 6: "One day proves little. Compare the two lists on many days before you decide."
5. NICE. questions.py, `m_cols`: 7 right answers and one question text. Add `"heart rate and temperature"`, `"fuel use and engine load"`, `"tree height and trunk width"` to `good`.

## 5. ml-calibration
1. FIX (first priority). questions.py, `m_thin`. The right answer says "so the gap can be luck". In 40% of 1,000 draws the gap is larger than the lesson's own limit 2 × √(p(1 − p) ÷ n): for example 1 of 7 against 0.71, a gap of 0.57 with luck ± 0.34 (chance about 0.3%). The first alarm of the colleague is then justified. Replacement: `[rng.choice([round(n[3] * .71) - 1, n[3]])]` in place of `[rng.choice([1, n[3]])]`. I checked n = 3 to 7: every gap then lies inside the limit.
2. FIX. questions.py: the right option is the longest in 100% of 500 draws in `m_thin`, `m_pick` and `m_zero`. Longer wrong options, to be used in about three of four draws:
   - `m_thin`: "The bins with many cases must be removed first, because they hide the error at high chances"
   - `m_pick`: `f"The choice is right: an ECE of 0 is the best possible result, so {n[0]} is perfect"`
   - `m_zero`: `f"“{'Impossible' if v == 0 else 'Certain'}: the calibration has proved this for all {w} of this kind”"`
3. FIX. interval, "The learned edges are narrow for easy moves and wide for difficult ones." The output also shows that they still miss the promise in each group: 0.85 with a lift, 0.75 without. Add: "Their coverage is 0.85 with a lift and 0.75 without: much closer than 0.99 and 0.63, but still not 0.80 in each group."
4. NICE. questions.py, `m_say`: one question text, and the right option is the longest in 55% of draws. Vary the question ("Which sentence belongs in the letter?", "How do you tell this chance to a customer?").

## All five lessons
1. FIX. Other templates where the right option is the longest in 47% to 55% of 500 draws (chance is 25%): forest `m_bias`, `m_leak`, `m_id`, `m_claim`; tuning `m_explore`, `m_seed`; imbalance `m_diag`, `m_effect`, `m_table`, `m_method`; calibration `m_slope`. Replacement: lengthen one wrong option in each, for example forest `m_id`: `f"{i} is the most useful column for new cases, because its impurity is so high"`; imbalance `m_method`: "The plain rule that nothing is bad, because bad cases are so rare"; calibration `m_slope`: "There is no problem with these probabilities, because the order of the cases is right".
2. NICE. Lessons 11 and 12 both present the Grinsztajn paper, and lessons 12 and 15 both define the quantile loss. The wording agrees, so this is only repetition. In lesson 15 write "(repeated from lesson 12)" after "**quantile loss**".

## Checked
- Read in full: content.md, questions.py, project.py and meta.json of all five; the guide, the plan, both earlier reviews. The ten council files: most in full, a few long ones only in part, because the output was cut. The five evidence lists.
- check.py on all five: "all good", no project problem, no example raises an error. I compared the numbers in the text with the output, and recalculated the pencil examples, explainers, quick checks and written-exam answers by hand. Apart from the points above I found no mismatch.
- Every multiple-choice template 500 to 600 times (length, fillers, close values, rank, variety), and read each one for one defensible answer. `m_load`, `m_choose` and `m_thin` were solved independently 1,000 times.
- All 25 charts drawn and looked at; 14 of them also at 330 px. Titles agree with the data. The smallest labels at 330 px are in "The sum of many stumps ..." (lesson 12) and "Three typical ways ..." (lesson 15): small but readable.
- Projects: every test compared with the text. References run on other data. Forest: raw units, missing values, constant column, 2% to 30% failures: mean chances near the real share, AUC 0.69 to 0.76. Boosting: distance in metres, a 1% column: miss 3.4 against 11.5. Tuner: raw units, a 2% column, missing values, and pure noise ("Keep the baseline"). Its tests also pass with 60 other valid versions of `make_folds`. Fraud queue: 0.4% fraud. Calibration kit: rare outcome.
- The five lessons agree on terms, on a / m against a / (a + m), on the effect of class weights, on quantile loss and on early stopping. References to other lessons fit the course plan, apart from 2.4.
- Test data: used once in the examples, or the text says that it has become validation data.
- Every example runs in 1.7 seconds or less here when nothing else is running. The slowest is the learning-rate example of lesson 12; expect about 5 seconds in the browser.
- Sources: 34 web calls. Every listed link opened; titles, authors and years match where the page shows them. Claims checked: Breiman (voting, OOB too high with few trees), Janitza (20 and 1,000 rows), XGBoost formulas, CatBoost order, LightGBM growth, Bergstra, corrected t, Elkan, van den Goorbergh (24 settings), conformal position, Van Calster.
## Not checked or not certain
- The web tool gives a summary, often of a stored copy, and long pages were cut. Not seen: the Brier and pinball sections of the scikit-learn metrics guide (the cut came before them), and a sentence in the imbalanced-learn page that its pipeline resamples during `fit` and not during `predict` (the page only suggests it; it agrees with general knowledge). The SMOTE page shows the DOI, but not the journal's name.
- Coding templates: read, and run by check.py; not solved in other ways.
- Not done: browser Python, app tests, playing the explainers in the app (I built them and read their captions), references to Data Science lessons, reading lessons 1 to 10 again (searched for single terms only).
- The repo was not changed. Scratch files are in /tmp/review3/.
