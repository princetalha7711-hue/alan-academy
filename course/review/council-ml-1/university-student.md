# Council vote, ML Level 1: university student / non-native English reader

**How I checked.** Read all five content files, skimmed the question banks, ran all 81 example programs (no errors; the results quoted in the text that I compared agree), and looked at all 26 charts. I read the explainers as source and did not play them on the site.

## Role 1: second-year university student
**Score 88/100. Vote: YES.**

**Strongest points**
1. The exam practice is the right kind: definitions, hand calculations and long answers with full model answers. The gradient step (ml-linear, question 2) and the TP/FP/FN/TN question (ml-evaluate) look like real exam questions.
2. Most methods are calculated by hand and then checked against scikit-learn, so I can test my own work.
3. Each lesson ends with a summary table, interview questions and a list of mistakes. Good for revision.

**Problems** (no MUST)
- **COULD, first priority. ml-linear, "line" and "practice".** Linear regression, residual and R² have no definition box, although the lesson exam is called "Linear regression exam" and asks for R² by hand. "**R²**: 1 − SSE / SST" sits in a bullet list. Add three `!def` boxes and one `!formula` box for MAE, RMSE and R².
- **COULD. ml-prep, "missing".** Exam practice asks for all three kinds of missing data, but only MNAR has a box. Add MCAR and MAR. Ordinal encoding also needs a box.
- **COULD. Threshold, lessons 1, 3 and 4.** Lesson 1: "values above it get one class, all other values get the other class". Lesson 3: "Cases at or above it lead to the action". An equal value gets opposite answers. The tasks state their own rule, but my notes would conflict. Add to lesson 1: "Here we use >. From lesson 3 we use ≥."
- **COULD. ml-evaluate, summary.** It lists only "alarm cost / (alarm cost + miss cost)", while the hospital model answer uses "2 / 60". The reason is given once, in the threshold part. Add both to the summary: a / (a + m) if only false alarms cost money, a / m if every action costs money.
- **COULD. Sign of an error, ml-linear and ml-evaluate.** Residual is real − prediction; error and the evaluation "bias" are prediction − real. Add one three-row table in ml-evaluate, "report".
- **COULD. Repeated definitions.** Baseline and data leakage are each defined three times, in different words. Use one wording, then add only what is new.
- **COULD. ml-linear, "curves".** The test trips are used after every change, against lesson 1's "Use the test set once". The honest note comes only in the summary. Move it to the first comparison.
- **COULD. Exam practice.** Only ml-evaluate gives marks. Add marks everywhere, so that I know how much to write.

**Could I pass an exam from this?** Yes, for definitions, calculations and short explanations. A proof-based course would need more: the gradients are given and checked numerically, not derived. That is right for Level 1.

## Role 2: student whose first language is not English
**Score 85/100. Vote: YES.**

**Strongest points**
1. The sentences are short, about 12 words on average by my count, and few pass 25.
2. New words are explained where they appear, often with the other name too (recall, sensitivity, true positive rate).
3. Many pictures teach without the text: the bowl, the three splits, the moving threshold and the clock circle.

**Problems**
- **MUST. ml-logistic, "boundary", greenhouse chart.** The title says "Squares turn the straight boundary into a closed one", but the left panel shows no boundary. That model never reaches 0.5 (its highest chance is 0.37), so it calls every seedling dead; 66% is just the share of dead ones. A reader who depends on pictures looks for a line that is not there. Write in the panel "no boundary: always 'dead'", and change the title to "Without squares the model finds no boundary; with squares it finds a closed one".
- **COULD, first priority. ml-logistic, "score" and "loss".** "The logarithm of the odds" and "Take minus the logarithm" are used without saying what a logarithm is. The NumPy lesson only lists `np.log`. Many countries write "ln", and "log" on a calculator often means base 10. Add: "log(x) is the power of e that gives x. On a calculator, use ln. log(1) = 0, log(0.1) = −2.30."
- **COULD. "default", ml-logistic, "learn".** The loan code names the label `default`; the same part then says "The default is C = 1". The loan meaning is explained only in lesson 5. Rename the variable `not_repaid`.
- **COULD. "score".** It means z, a test result, and any ordering number. Lesson 4 explains its own use. In lesson 3, write "score z" throughout.
- **COULD. Rare words.** "letting agency" (ml-intro), "blight" (ml-evaluate), "compulsory" (ml-prep). Use "a company that rents out flats", "leaf disease" and "required".
- **COULD. ml-logistic, "classes".** "you have not learned a new model, only a wider one" is a figure of speech. Write "softmax is the same model, extended to more classes".
- **COULD. Study time.** ml-intro promises "About 2 hours with practice" for about 7,400 words, 17 programs, tests and a project. Give reading and practice times separately.

**Is the language simple enough? Do the pictures help?** Yes to both, except the greenhouse chart.
