# Independent review: ML lesson 25, ml-capstone (2026-12-28)
Verdict: no BLOCKER. 8 FIX, 6 NICE. The main result is calculated and signed correctly: saving = cost of the one-column rule − cost of the line = 2.3 euros per sample, interval −11.4 to 10.5. Fix first: 1 (what this result means) and 2 (the stop rule).

Line numbers are those of content.md unless a file is named. All text and example replacements below were applied together to a copy: check.py's count goes from 7,499 to 7,497 words (limit 7,500), and examples 5, 6 and 12 and the charts run with the new numbers.

## BLOCKER
None.

## FIX
1. **The main result hangs on one unlucky split, and the lesson does not say so.** The saving is 31 × 50 − 4 × 50 + (50 − 1,000) = 400 euros on 171 rows. About 29% of the bootstrap means are below 0. I repeated the whole test with 200 random splits (seeds 0 to 199, same code): mean saving 9.0 euros, above 0 in 195, and the whole interval above 0 in **155 of 200**. Only 12 splits gave 2.3 or less. In the working rows (out-of-fold) the saving is 12.4 (8.5 to 18.3). So the plan was followed correctly and "keep the simple rule for now" is right by the plan, but the present text lets the student believe that the line has little advantage. The interval also needs one sentence in plain words.

   Line 516, replace:
   ```
 The line needs 28 fewer urgent readings, but it missed one malignant sample. The simple rule missed none.
   ```
   with:
   ```
 In plain words: the data fits a saving of 10 euros, and also a loss of 11. The line needs 28 fewer urgent readings, but it missed one malignant sample. The simple rule missed none.
   ```

   Line 520, replace:
   ```
In cross-validation the line was clearly better in log loss. But better chances do not always give a saving that 171 samples can prove.
   ```
   with:
   ```
This is "not proved", not "no saving". The interval covers only the luck of these 171 rows, not of the split. After the study we repeated it with 200 random splits. The mean saving was 9.0 euros, and in 155 splits the whole interval was above 0. So our split was an unlucky one. We keep the answer, because the plan allowed one test, but this is a good reason for a larger trial.
   ```

2. **The stop rule contradicts itself and the lesson.** Line 663 counts 3 misses "in any 100 checked" samples, line 769 in 100 checked **malignant** samples. With the model's own miss rate (1 of 64), luck alone gives 3 or more of 100 in 21% of checks, although line 730 asks for a limit "that luck rarely passes"; 5 or more gives 2% (and still finds a miss rate of 10% in 98%). The fallback "all samples are read in the normal order" means nobody urgent: by the lesson's costs this is the most expensive policy (372 euros per sample against 32.5).

   Line 769, replace:
   ```
"If 3 or more of 100 checked malignant samples were missed, or if the scanner changes, the head of the laboratory switches the model off, and all samples are read in the normal order."
   ```
   with:
   ```
"If 5 or more of 100 malignant samples were missed, or if the scanner changes, the head of the laboratory switches the model off, and the simple rule decides again." With our miss rate of 1 in 64, luck alone gives 5 or more in only 2% of such checks. A limit of 3 would stop a good model in 21%.
   ```

   Line 663, replace:
   ```
card["stop if"] = "3 or more missed malignant samples in any 100 checked, or a new scanner"
   ```
   with:
   ```
card["stop if"] = "5 or more missed of 100 malignant samples, or a new scanner"
   ```

3. **Example 5 is too slow.** In Pyodide here: 8.6 and 9.4 s on a calmer machine (up to 15.8 s under load). The version below took 2.8, 2.8 and 3.6 s; so it is about 3 seconds, not safely under it. `line` and `neighbours` keep their numbers. New means: forest 0.133, boosting 0.126 (0.113 and 0.141 before). The choice, the limit 0.109 and the message do not change. The small rivals do not cause the result: with 200 trees the forest has 0.114, and boosting with 150 trees 0.135, against 0.090 for the line. New output of example 6: forest 0.043 (−0.088 to 0.175), boosting 0.036 (−0.107 to 0.179).

   Line 291, replace:
   ```
    "forest": (RandomForestClassifier(30, random_state=0), {"min_samples_leaf": [1, 5]}),
   ```
   with:
   ```
    "forest": (RandomForestClassifier(10, random_state=0), {"min_samples_leaf": [5, 10]}),
   ```

   Line 292, replace:
   ```
    "boosting": (GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=0),
                 {"learning_rate": [0.1, 0.3]})}
   ```
   with:
   ```
    "boosting": (GradientBoostingClassifier(n_estimators=15, max_depth=2, max_features=3,
                                            random_state=0), {"learning_rate": [0.1, 0.3]})}
   ```

   Line 314, replace:
   ```
        "forest":     [0.123, 0.099, 0.094, 0.111, 0.136],
        "boosting":   [0.133, 0.118, 0.148, 0.134, 0.170]}
   ```
   with:
   ```
        "forest":     [0.129, 0.114, 0.129, 0.140, 0.152],
        "boosting":   [0.091, 0.090, 0.147, 0.156, 0.143]}
   ```

   Line 335, replace:
   ```
"forest": [.123, .099, .094, .111, .136], "boosting": [.133, .118, .148, .134, .170]}
   ```
   with:
   ```
"forest": [.129, .114, .129, .140, .152], "boosting": [.091, .090, .147, .156, .143]}
   ```

   Line 343, replace:
   ```
The forest's interval against the line goes from −0.104 to 0.151.
   ```
   with:
   ```
The forest's interval against the line goes from −0.088 to 0.175.
   ```

   Line 343, replace:
   ```
The forest is worse by 0.023 for every new sample
   ```
   with:
   ```
The forest is worse by 0.043 for every new sample
   ```

   Line 793, replace:
   ```
and the search for the forest and boosting was small.
   ```
   with:
   ```
and the forest and boosting were small, so that they run in a browser.
   ```

4. **"Malignant", "benign" and "nuclei" are never explained**, here or in lessons 1 to 24, and the whole lesson uses them.

   Line 2, replace:
   ```
A thin needle takes some cells, and a machine measures the cell nuclei on a digital picture.
   ```
   with:
   ```
A thin needle takes some cells, and a machine measures the cell nuclei (the cores of the cells) on a digital picture. **Malignant** means cancer, and **benign** means harmless.
   ```

5. **Two references to the Data Science course**, which these students have not done (lines 153 and 541).

   Line 153, replace:
   ```
After the usual checks of Data Science lesson 2 come checks that use **knowledge about the real thing**:
   ```
   with:
   ```
After the usual checks come checks that use **knowledge about the real thing**:
   ```

   Line 541, replace:
   ```
The width shrinks with the square root of the number of rows (Data Science lesson 6). To make
   ```
   with:
   ```
The width shrinks with the square root of the number of rows. To make
   ```

6. **Project: the study can recommend a useless rule.** Nothing compares with a constant. On 200 tables of pure noise the reference never said "Use the line" (good), but in 135 of 200 the one-column rule was not better than the mean, and the sentence is then still "Keep the simple rule". No test changes.

   Line 908, replace:
   ```
Then use your functions on a table of your own and write
   ```
   with:
   ```
`conclude` compares only two rules. If the columns say nothing, both are useless. So also calculate the error of the constant `y_train.mean()`: if the simple rule does not beat it, use neither.

Then use your functions on a table of your own and write
   ```

7. **questions.py: typical wrong code is accepted.** Share of 300 draws in which it passed, before → after the changes below: `k_cost` with `>` in place of `>=` 66% → 0; `k_related` without the absolute value 89% → 9%, although the task stresses "or below"; `k_weeks` with two standard errors 72% → 0, always n = 100 71% → 0, only high weeks 27% → 0; `k_groups` with `>` 68% → 7%; `k_fixsplit` without `abs` 83% → 24%; `k_audit` counting rows, not cells, 100% → 0; `k_choose` ignoring the margin 20% → 0. All 20 coding templates passed 600 seeds with these changes, none slower than 0.4 s.

   Line 221:
   ```
T = sorted(rng.sample([.05, .1, .2, .3, .4, .5], 3)); setup
   ```
   becomes
   ```
T = sorted(rng.sample([.05, .1, .2, .3, .4, .5], 2) + [rng.choice(p)]); setup
   ```

   Line 246:
   ```
d[N[2]][j] = None if j != i else d[N[2]][j]; d["site"]
   ```
   becomes
   ```
d[N[2]][j] = d[N[3]][j] = None; d["site"]
   ```

   Line 241:
   ```
d = [round(-v + 40 + rng.uniform(-9, 9), 1) for v in a]
   ```
   becomes
   ```
d = [round(-v + 40 + rng.uniform(-3, 3), 1) for v in a]
   ```

   Line 311:
   ```
f = [1 if v and rng.random() < .75 else 0 for v in y]; k = rng.choice([3, 4]);
   ```
   becomes
   ```
f = [1 if v and rng.random() < .75 else 0 for v in y]; k = max(3, min(sum(v for v, x in zip(y, g) if x == G[0]), sum(v for v, x in zip(y, g) if x == G[1])));
   ```

   Line 332:
   ```
if all(abs(x - 3) > .05 for x in z) and 1 <= sum(x > 3 for x in z) <= 4: break
   ```
   becomes
   ```
hit = [x > 3 for x in z]; low = [k / n < u for n, k in W]; hundred = [abs(k / n - u) > 3 * _m.sqrt(u * (1 - u) / 100) for n, k in W]
        if all(abs(x - 3) > .05 for x in z) and 1 <= sum(hit) <= 4 and any(2 < x < 3 for x in z) and any(h and l for h, l in zip(hit, low)) and hundred != hit: break
   ```

   Line 263:
   ```
X[:, 2] += 9 * y"
   ```
   becomes
   ```
X[:, 2] -= 9 * y"
   ```

   Line 273:
   ```
if all(abs(x - min(v) - g) > .0015 for x in v): break
        Q.append
   ```
   becomes
   ```
if all(abs(x - min(v) - g) > .0015 for x in v) and (Q or next(x for x in v if x <= min(v) + g) > min(v)): break
        Q.append
   ```

8. **Line 843 lists one person twice.** The UCI page shows "Nick Street" and "W. Street", but scikit-learn's page names one person, W. Nick Street.

   Line 843, replace:
   ```
- William Wolberg, Olvi Mangasarian, Nick Street and W. Street, *Breast
   ```
   with:
   ```
- William Wolberg, Olvi Mangasarian and W. Nick Street, *Breast
   ```


## NICE
1. **Line 330** leaves out the neighbours, whose interval also contains 0.

   Line 330, replace:
   ```
- **Against the forest and boosting**, the line is better on average, but the intervals contain 0.
   ```
   with:
   ```
- **Against the other three**, the line is better on average, but the intervals contain 0.
   ```

2. **Model card, line 658:** the card describes a model that the report does not recommend. Give it a status.

   Line 658, replace:
   ```
    "groups checked": "small, middle and large cells",
   ```
   with:
   ```
    "status": "silent trial, not in use",
    "groups checked": "small, middle and large cells",
   ```

3. **Line 547:** the rule of three gives 4.7%, but the output above shows a Wilson limit of 94.3%, so 5.7%. Both are right (one-sided and two-sided). If words are free, add: "(The Wilson interval above is a little wider.)"
4. **Line 632:** "from a chance of 5%" cannot be used without the program. The one-column rule equals: worst perimeter of about 88.5 or more. This would make the simple rule really simple.
5. **questions.py, `m_physical` (line 75):** "arrival 17, departure 14" is possible overnight. Replace `departure (hour)` with `departure (hour of the same day)`.
6. **questions.py, not repaired:** `k_fixsplit` still accepts a column chosen with all rows in 73% of draws, because the same column wins; the leak in mean and sd is always caught. `k_paired` accepts `d.mean() < 0` for `better` in 55%, and `k_best` accepts `>` in 26%. In `m_badcard` the right option is the longest in 41%.

## Cuts that pay for the additions (all needed)

   Line 776, replace:
   ```
 A visitor has two minutes, so make the first screen count.
   ```
   with nothing (delete).

   Line 99, replace:
   ```
Test your plan: could it lead to the answer "**do not use the model**"? If not, it is an advertisement.
   ```
   with:
   ```
Test your plan: could it lead to the answer "**do not use the model**"?
   ```

   Line 50, replace:
   ```
But an open number is better than a hidden one.
   ```
   with nothing (delete).

   Line 22, replace:
   ```
 Would a much simpler rule do the same work? Does the number hold in **her** laboratory? And who stops the model if it fails?

This capstone answers these questions one by one. It uses lessons 1 to 24, and it adds one new method, stacking.
   ```
   with:
   ```
 Would a simpler rule do the same? Does the number hold in **her** laboratory? Who stops the model if it fails?

This capstone uses lessons 1 to 24 and adds one new method, stacking.
   ```

   Line 787, replace:
   ```
 And do not hide the result "the simple rule stays". It shows that you are honest.
   ```
   with nothing (delete).

   Line 222, replace:
   ```
 It says what the column adds when all others stay fixed, and related columns change together.
   ```
   with nothing (delete).

   Line 50, replace:
   ```
 A delay for a patient is more than money.
   ```
   with nothing (delete).

   Line 853, replace:
   ```
 At the end, ask: which of its recommendations did our study follow, and which one did it not?
   ```
   with nothing (delete).

   Line 804, replace:
   ```
- **Comparing only with the most common class.** Every model wins against a weak opponent.
   ```
   with nothing (delete).

   Line 906, replace:
   ```
 With fewer, repair the missing lines first.
   ```
   with nothing (delete).

   Line 256, replace:
   ```
One sentence explains the rule: "Read samples with large nuclei first."
   ```
   with:
   ```
The rule in words: "Read samples with large nuclei first."
   ```

   Line 787, replace:
   ```
 Does it print the numbers of the README?
   ```
   with nothing (delete).

   Line 630, replace:
   ```
 The report has the answer first. Here is ours.
   ```
   with:
   ```
 Here is our report.
   ```

## Checked and fine
- check.py: "all good" (35 multiple-choice, 20 coding templates), no project problem, no example raises. I compared every number in the text with the output of the 15 examples, and recalculated the explainers, quick checks and written-exam answers.
- Main result: sign, pairing of the two costs, 28 fewer urgent readings, one miss, 19.9 (5.6 to 28.4), "a quarter of the urgent readings" (28 of 111), "25 times as many samples". Other bootstrap seeds: −11.4 to −10.5 and 10.2 to 10.5.
- Sample 290 lies in fold 5, as line 301 promises. C = 1 was chosen in four of five folds.
- Stacking: with 8 other fold seeds the out-of-fold stack was as good as or better than the line in all 8, and better than the stack on seen rows in all 8. Its gain was 0.000 to 0.014, always below the margin.
- Scanner example: with 200 seeds the radius check gives an alarm in 68% to 76% of the changed weeks, the share check in 1% to 3%. The message holds.
- References to lessons 3, 4, 7, 11, 12, 13, 14, 15 and 22: numbers and content are right. Correlation is taught in Python Foundations (`np-stats`).
- Multiple choice, 600 seeds for each template with a time limit: no endless loop, no error, no equal options, no fillers, no wrong number within 2% of the right one, right number at a random rank, right option the longest in 0% to 26% except `m_badcard`. Each template was read for one defensible answer.
- Project: brief and tests agree. Diabetes table, 100 seeds: the line is chosen in 100 (margins 1 and 2) and 99 (margin 5); "Use" in 94. One real column and nine empty ones: "Use the line" in 0 of 200. A curved relation: neighbours chosen and recommended in 97 of 100.
- The four charts were drawn and looked at: titles agree, no overlapping labels. Quick checks: right option longest in 4 of 18.
- Sources (4 web calls, one of them a repeat after an interruption; 3 pages read): UCI (CC BY 4.0, 1995, 569 rows, no missing values, no information on patients or dates), scikit-learn's page (212 and 357, "worst", 442 patients, age in years, sex coding not given), Varoquaux and Cheplygina (article 48, 2022, "several hundred" samples).

## Not verified
- The web tool gives a summary, partly of stored copies. Not opened again: the scikit-learn page on stacking, Mitchell (2019), TRIPOD+AI with 27 items. The last two agree with my own knowledge.
- Browser times come from Pyodide in Node on a shared machine, not from a real browser or phone. Only example 5 was run there.
- Not done: app tests, playing the explainers, charts at 330 px.
- The new sentences were not read by a second person. No lesson file was changed. Scratch files, with the patched copies `content_patched.md` and `questions_patched.py`, are in /tmp/review5c/.
