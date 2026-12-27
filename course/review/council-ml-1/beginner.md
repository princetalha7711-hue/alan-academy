# Council: complete beginner, and career changer

I read all five content.md files, ran all 81 Python examples (none failed; the numbers I compared with the text agreed), skimmed questions.py, and searched the Python course for words and code these lessons take for granted.

## Role 1: complete beginner. Score 81/100. Open: YES, after the two MUSTs

**Strongest**
1. New ideas start with numbers small enough to check by hand: seven milk tanks, four farm shifts, four trains.
2. Definitions sit beside first use, and wrong answers explain the mistake.
3. My own code meets scikit-learn and agrees (threshold 4.8, w = 1.282).

**First place I got lost:** ml-intro, "why", the first code box, line 4.

**Problems**
- **MUST. ml-intro, why:** `missed = (rng.random(2000) < np.where(wait > 14, 0.75, 0.10)).astype(int)`. This way of inventing yes/no data is never explained, here or in the Python course, yet all five lessons use it. I could not tell which lines make the data and which lines learn. *Change:* add under the box: "`rng.random(n) < p` is True with chance p. The first lines only invent the data; learning starts at `mistakes`." In later boxes, mark the split with `# invented data` and `# the model`.
- **MUST. ml-logistic, score, odds page:** "The logarithm of the odds is exactly the score." Logarithm is never explained. The Python course gives `np.log` only a table row ("natural log"). Log odds, log loss and cross-entropy all need it. The loss section also says the sum of logs replaces the product, without saying why. *Change:* a short box before the odds: log undoes e to the power; log(1) = 0, log(0.5) = −0.69, log(0.01) = −4.61; log(a × b) = log(a) + log(b).
- COULD. **ml-linear, many:** "slopes for w = 2 × Xᵀ @ error / n". This formula has no worked numbers, and the drill and project use it. *Change:* work out one slope for the three trips and say: "each row of Xᵀ is one feature, so this is the mean of error × feature again."
- COULD. **ml-intro honest; ml-linear why:** `train, test = slice(0, 180), slice(180, 240)`. The Python course never teaches `slice()` objects. *Change:* comment "same as [0:180]".
- COULD. **ml-logistic, score drill (`k_need`):** it asks for the x where the chance is, say, 0.8. The method is only worked out in "boundary", three topics later. *Change:* add one example to the score page, or move the question.
- COULD. **Threshold rule:** ml-intro says "values above it"; logistic and evaluate say "at or above". Nobody mentions the change. *Change:* one sentence in ml-logistic.
- COULD. **ml-prep, scale table:** "SVM", "ridge, lasso", "boosting" are unexplained names. *Change:* add "you meet these in later lessons; remember only the reason column."

**Which word was never explained?** Logarithm. Also "independent" (likelihood page).

## Role 2: career changer. Score 84/100. Open: YES, after the time estimate is corrected

**Strongest**
1. Every lesson opens with a decision at work, and the technical part answers it: buses to charge, patients to call, "99% correct and completely useless".
2. Results become money or people: 200 calls reach 96 instead of 42 missed visits; a threshold of 0.06 costs 7,990 euros against 18,290.
3. It says when not to use machine learning, and shows a model that finds more customers but earns less (700 against 1,200 euros).

**Problems**
- **MUST. All five meta.json files:** "About 2 hours with practice". Each lesson has about 7,400 to 8,700 words outside the code, 16 or 17 programs, 20 or more checks, five drills, two exams and a project. Someone studying after work will plan wrongly and think they are slow. *Change:* time real students, then give separate figures for reading, practice, and exams with project. Until then, remove the number and suggest one topic per evening.
- COULD. **ml-evaluate, threshold:** "Lesson 3 used a / m, because there the cost of acting is paid for every case". Lesson 3 teaches 2 / 40, this lesson teaches 10 / 210, and a later model answer goes back to 2 / 60. The reason is correct but buried in one dense paragraph, and the summary gives only the second formula. *Change:* a two-row table: "you pay for every action: a / m" (reminder call) and "you pay only for false alarms: a / (a + m)" (blocked payment). Repeat it in the summary.
- COULD. **ml-prep, pipeline:** the custom `Clip` class and its five rules come without a reason to write one. *Change:* begin with a work case, such as a company rule that must run the same way every day, and mark the page "useful later".
- COULD. **ml-evaluate, curves:** ROC, AUC, precision-recall and AP come one after another; the table that says when to use each comes last. *Change:* move that table to the start.
- COULD. **All lessons:** "Data Science lesson 11 showed how to read a residual plot" and similar, 12 references in all. The stated entry point is only the Python course. *Change:* say once in lesson 1 that these are optional.
- COULD. **ml-intro, workflow:** the eight steps never say who does them. *Change:* add a column (manager, analyst, engineer) so I can see where my old experience fits.

## Overall
Both roles: YES, once the three MUSTs are done. All three are text changes. I found no wrong fact or number that would mislead a student, apart from the study time.
