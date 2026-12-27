# Independent review: ML lessons 1 to 5 (2026-12-27)
Verdict: no BLOCKER found. 10 FIX, 12 NICE. Fix first: 4.1 (threshold rule disagrees with lesson 3) and 3.1 (scikit-learn version).
File versions reviewed: ml-intro 15:19, ml-linear 15:21, ml-logistic 15:20, ml-evaluate 15:20, ml-prep 15:23 (content.md times).

## 1. ml-intro
1. FIX. questions.py, `m_base`: in one case of three the model has baseline + 1 point, and the "right" answer is "It is hardly better than the baseline". With 97% against 98%, one third of all baseline errors are gone, so this judgement can be disputed. Correction: always use the baseline value itself (`d = 0`).
2. NICE. idea, table: "some mistakes always remain". Too absolute: on market A in the same topic the learned rule makes none. Correction: "some mistakes usually remain".
3. NICE. questions.py, `m_acc`: when wrong / right repeats another option, the filler "None" appears (e.g. 4 wrong of 200: 0.980, None, 0.960, 0.020). Correction: add one more numeric wrong option, e.g. (right - 1) / n.
4. NICE. questions.py, `m_future`: the right option is the longest in 51% of 400 draws (chance is 25%). Correction: lengthen some wrong options.
5. NICE. Sources: two links go to scikit-learn "stable", which is now 1.10.0, while the course runs 1.6.1 and lessons 2, 3 and 5 link to 1.6. Correction: use the /1.6/ addresses (I did not open the 1.6 "getting started" page). Same for the three links in lesson 4.

## 2. ml-linear
1. FIX. curves, warn box "choose the degree on validation data, not on the test data" (also the quick check, the key box and the margin page). "Validation data" is not explained before lesson 4; lesson 1 only says "a third part of the data for choosing". Correction, at first use: "Validation data is a third part of the rows: not used for training, and used to choose between models (lesson 4)."
2. FIX. curves, page "How far can we bend?": the example uses `make_pipeline`, `PolynomialFeatures` and `StandardScaler`. The pipeline is explained only in the next topic, and `PolynomialFeatures` two pages later. Correction, before the code: "`PolynomialFeatures(d)` makes the columns x, x², ... up to degree d. `make_pipeline` joins this step, the scaling and the model into one object."
3. FIX. practice, outliers: "The definition below gives the formula". `HuberRegressor` does not use a fixed limit d in litres. It divides the errors by a spread that it estimates, and its limit is `epsilon` = 1.35 of these units (here about 24 litres; I computed 1.35 x 17.6). Correction: "`HuberRegressor` estimates the usual spread of the errors and puts the limit at 1.35 times this spread. The definition below shows the same idea with a fixed limit d."
4. NICE. Same page: "The Huber loss stays at 693". 693 is a prediction, not a loss. Correction: "With the Huber loss the prediction is 693, close to the truth."

## 3. ml-logistic
1. FIX. learn, "unless you switch it off with `penalty=None`" (also mistakes, code and quick checks). Right for the course's 1.6.1, but the current 1.10.0 reference page shows no `penalty` parameter in the signature, says `C` is deprecated since 1.10 (removal in 1.14) and gives `alpha` = 1 / C, with `alpha=0` for no penalty. A student with a new installation will get an error. Correction, one sentence in the warn box: "This course uses scikit-learn 1.6. In version 1.10, `penalty` is gone and `C` is being replaced by `alpha` = 1 / C; `alpha=0` means no penalty."
2. NICE. boundary, figure "Squares turn the straight boundary ...": the titles "66% right" and "87% right" are measured on the training points, against the course's own rule. Correction: write "right on these points", or score new points.
3. NICE. questions.py, `m_curve`: "Shops lose sales at very low and at very high prices". Very low prices normally do not lose sales. Correction: "Shops earn little at very low and at very high prices".

## 4. ml-evaluate
1. FIX (first priority). threshold, "t = a / (a + m)", against lesson 3, "cost of acting ÷ cost of a missed case". Both are right under different assumptions, but lesson 4 never says so. Lesson 3: every action costs a, also a useful one, so t = a / m. Lesson 4: only a FALSE alarm costs a, and a right alarm costs nothing. Correction, below the formula box: "Lesson 3 used a / m, because there the cost of acting is paid for every case. Here only a false alarm costs money. If right alarms cost a as well, the threshold is a / m. For a small a the two are close: 0.050 and 0.048."
   The long model answer has the same problem: "A call ... costs 2 euros" is paid for every call, but the answer counts only "2 for each unnecessary call" and uses 2 / (2 + 60). For the same kind of clinic, lesson 3 uses 2 / 40. Correction: "use 2 for each call and 60 for each missed appointment without a call ... it should be near 2 / 60 = 0.03". Then the total cost is also right.
2. FIX. split, page 2: "With 2 cases, recall can only be 0%, 50% or 100%". Recall is taught only in the next topic. Correction: "With 2 cases, the share of cases that the model finds can only be 0%, 50% or 100%."
3. FIX. threshold, "They give a **score**". Lesson 3 defined the score z as the log odds and warned "A score is not a probability". Here the scores are 0.95, 0.90 and so on. Correction: "In this lesson, a score is any number that puts the cases in order. It can be a probability or the score z of lesson 3."
4. FIX. report, "**Bias**, the mean of predicted minus real". Lesson 2 used "bias" for the intercept, and its residual is real minus predicted, the opposite sign. Correction: add "This is not the bias b of lesson 2. The sign is also opposite to the residual there: here a minus means that we predict too low."
5. NICE. "Threshold": lesson 1 gives class 1 to values ABOVE the limit; lessons 3 and 4 use at or above. Each project states its own rule. Correction, in lesson 4: "In lesson 1, only values above the threshold counted. From lesson 3 on, a value equal to it counts as yes."

## 5. ml-prep (content.md of 15:23; the author may still change it)
1. FIX. Research paper: "complicated filling did not beat simple filling". Too strong, and the main result is missing. The paper says that iterative and KNN imputation do not CONSISTENTLY beat mean or median. Its best result without bagging is gradient-boosted trees that handle the gaps themselves; the best rank overall is iterative imputation + mask with bagging, at about 100 times the computing cost. Correction: "Marking the gaps helped. Complicated filling did not consistently beat the mean or the median. Among the methods without bagging, boosted trees that accept gaps directly did best."
2. NICE. pipeline, homes example: `Ridge(alpha=1.0)` appears without a word (ridge is lesson 6). Correction: "Ridge is linear regression with a penalty for large weights, as in lesson 3; lesson 6 explains it."
3. NICE. Same example: `mae = -cross_val_score(..., scoring="neg_mean_absolute_error")`. The minus sign is not explained. Correction: "scikit-learn wants larger to be better, so it returns the error with a minus sign. We turn it back."
4. NICE. missing: "The names go back to Donald Rubin's work in 1976". The opened page cites Rubin (1976) for the three categories, not for the names. Correction: "The idea goes back to ...".
5. NICE. The evidence file still says "RESEARCH PAPER MISSING" and that the paper is not named; the lesson now names it. Update the file. I opened the paper: title, five authors, GigaScience, 2022, volume 11 all match.

## Checked
- Read in full: content.md, questions.py, project.py and the evidence lists of all five lessons.
- Ran check.py on all five: "all good", no project problem, no example raises an error. Compared the numbers in the text with the output, and recalculated the pencil examples, explainers and written-exam answers by hand or in code. Apart from the points above I found no mismatch.
- Ran each multiple-choice template 400 times: no two options with the same value. Judged by reading whether each has one defensible answer: only 1.1 is doubtful.
- Compared every project test with the project text: every rule that the tests use is stated.
- Rendered all 26 charts and looked at them as small overviews: the titles and labels agree with the data.
- Sources: 30 web calls. All 29 listed pages opened; titles, and authors and years where shown, match. The 30th was the current LogisticRegression page (3.1).
## Not checked or not certain
- The web tool returns a summary, often of a stored copy, and long pages were cut. Not seen: polynomial features in the scikit-learn linear models guide, MAPE and the dummy-estimator section in the metrics guide. The FES page shows no book title or authors, the van Buuren page no author, and the Sculley PDF no year; these agree with general knowledge only.
- `penalty` missing in 1.10.0 was read in the page's signature through that tool, not tested by running 1.10.
- Coding templates: read, and run by check.py; I did not solve them in other ways.
- Not done: browser Python, app tests, phone-size reading of charts, playing the explainers in the app, references to Data Science lessons.
