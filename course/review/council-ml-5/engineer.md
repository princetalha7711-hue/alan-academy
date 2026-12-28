# Council, Machine Learning Level 5: senior engineer and hiring manager

Read: all five `content.md`, `project.py`, `answers.py`. `questions.py`: capstone almost completely, forecast and explain in part, bayesian and theory **not read**. Run: every Python block (no errors), the five answer keys (pass), and the projects on my own data. `ml-capstone` changed while I read; quotes are from its 20:12 version.

| Project | No effect | Realistic data |
|---|---|---|
| forecast, 20 chains each | "Use the model" 0 | drift 0, messy 1; model 15-18% better than last week, 0.6-3% better than the best rule |
| explain, 40 runs each | "Use neither" 40 | straight-line truth: "Keep the simple" 40; bent truth: "Use the box" 38 |
| wards, 400 tables | borrows in 9%, as the lesson says | borrows in 93% |
| workbench, 30 runs, margin 0.01 | "Keep the constant" 30 | plain descent stays in 30, also with related or rare columns |
| study | "Use the line" 0 of 300 | diabetes, 40 splits: "Use the line" 40 |

## Role 1: senior engineer
**Score 88. Opening: YES, after the one MUST.**

Strongest:
1. The verdicts are honest, also on data without any effect.
2. Leaks are shown with numbers: rolling without shift, real weather, stacks on seen rows.
3. Operations are taught: retraining signals, input alarms, a stop rule with its false-alarm rate, silent trial.

Problems:
- **MUST, ml-capstone, `deliver`, report:** "From Monday, use the simple rule ... it found all 64 malignant ones ... saves 17.5 euros per sample (95% interval 14.0 to 21.1)". The report hides the risk of its own recommendation.
  - The same rule missed **2 of 148** malignant working rows (out-of-fold, threshold 0.05) and saved only 12.1 there (3.9 to 17.8). The lesson never says so.
  - The test had no miss, so no bootstrap sample can contain one: the interval is too narrow. The lesson's rule of three allows 4.7% misses, and at about 4.9% the saving is gone.
  - Why it matters: today everything is read urgently, so this rule creates new delays for patients. Students will copy this report.
  - Change: write "0 of 64 missed in the test, 2 of 148 in the working rows; up to about 5% is possible, and then almost nothing is saved". Say that the interval ignores misses that did not occur. Start the rule as a trial with its own stop rule. Print the 17.5 in the final-test program; no program shows it now.
- **COULD, ml-bayesian, project rules 2 and 5:** the ranges are never tested. With stable rates, 95% ranges held 92% of the real rates. When rates moved between years (sd 0.2 in log odds), they held 75% in large wards. Change: say "the range is for this year's rate, not next year's".
- **COULD, ml-theory, project rule 6:** "better than plain for each of the three seeds". Seeds change only the row order; the new rows stay the same. With margin 0.001 and rare columns it switched in 9 of 30 runs, although momentum gained 0.0003 on average and Adam was worse. Change: say this beside the margin, and advise a paired interval over rows.
- **COULD, ml-capstone, starter:** `one_column` is called "the strong simple rule". A line on two columns (bmi and s5; I chose them knowing the table) cuts the full line's gain from 8.4 to 2.9 points, and "Use the line" from 40 to 23 of 40 splits. Change: in Part 2, ask for a two-column rule, chosen inside the folds.
- **COULD, all lessons, code:** names such as `A, _, a, _` would not pass a review. Change: one capstone box, "from lesson code to team code": clear names, one function per step, one test, a saved pipeline (lesson 5).

## Role 2: hiring manager
**Score 83. Opening: YES.** I would interview a student with a finished capstone study. The other four projects alone would not bring the invitation, but they give good interview talk.

Strongest:
1. "Tell me about a project in which the simple solution won" has a real answer with numbers.
2. Plan, data card, model card and a one-page answer are what I ask juniors for.
3. The interview questions are realistic, the answers short.

Problems:
- **COULD, do this first, ml-capstone, project:** "A clinic can offer extra support to patients whose disease will probably progress fast", but every function measures the mean absolute error. The lesson's own question bank says that a fixed number of places needs the share found at the top of the list. In 40 splits, the line found 65% of the fastest fifth, one column 50%. That sentence would impress me; "8 points lower error" would not. Change: in Part 2, ask for the number of places and the share found, beside `gain`.
- **COULD, ml-forecast, project:** "the honest answer is usually 'Keep the simple rule'". True, but the student hardly ever sees a model win. The text names offers as useful information, and the table has no place for them. Change: an optional step with a planned-offer column, and the question "how much is this information worth?"
- **COULD, all projects:** function names and output sentences are fixed, so all students' code looks alike, and nobody checks the open part. Change: ask for one own design choice and its measured result.
