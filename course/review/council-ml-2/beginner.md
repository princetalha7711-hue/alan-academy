# Council: Machine Learning, Level 2 (lessons 6 to 10)

I read all five content.md files, read the project pages and skimmed questions.py. I ran every python block: none stopped with an error. I looked up suspect words in Level 1.

## Role 1: complete beginner, just finished Level 1

**Score: 82/100. Open to students: YES, after the one MUST.**

**Strongest points**
1. Small numbers come before the formula: four repairs, six patients, fifteen bus trips, eight apples. I could follow each with a pencil.
2. "By hand" and scikit-learn print the same number, so I trust that I understood.
3. The quick questions use mistakes I would make, and explain them.

**First place I got lost:** lesson 6, section `bias`, the word "Bias" itself. The next page, with the formula E[(y − f̂(x))²], was the second.

**Problems**
- **MUST. Lesson 6, `bias`:** "**Bias**: the predictions are wrong *on average*." Lesson 2 has a boxed definition, "Bias (intercept)": the number b added to the weighted sum. Lesson 6 never says that this is another meaning. I first read "high bias" as "a large b". *Change:* add to the definition: "This is not the bias b (intercept) of lesson 2. Same word, different idea."
- **COULD. Lesson 6, `shrink`:** "w = (XᵀX + alpha × I)⁻¹ Xᵀy". The sign ⁻¹ is never explained in lessons 1 to 6, and the code uses `np.linalg.solve` instead. *Change:* write it as in lesson 2, "(XᵀX + alpha × I) w = Xᵀy".
- **COULD. Lesson 6, `shrink`:** "First centre X and y." The word is used without a meaning. *Change:* "First centre X and y: subtract each column's mean."
- **COULD. Lesson 6, `bias`:** "standard deviation 4, so its variance is 4² = 16". Level 1 never uses the word variance, and the page before defines a different variance, that of a model. *Change:* "The variance of a list of numbers is its standard deviation squared."
- **COULD. Lesson 6, `cv`:** "A cross-validation score is an estimate, so it needs an uncertainty", then SE = s / √k. Level 1 never uses the term, and I do not learn what 0.32 tells me. *Change:* "Roughly: with other folds, the mean could easily move by about this much."
- **COULD. Lesson 7, `k`:** "square root of the number of training rows: here √400 = 20". The program says n = 500. *Change:* "each fold trains on 400 of the 500 rows, and √400 = 20".
- **COULD. Lesson 8, `text`:** "the model sees only 'bill' and 'power'". The output says 5 known words, and the same program lists "no" as a top outage word. *Change:* "it adds up single words such as 'bill', 'no' and 'power', and cannot connect them".
- **COULD. Lesson 9, `train`:** `(y[near, None] * X[near]).sum(axis=0)` is the key line, and has no comment. *Change:* add "# y × x for the pushing rows, added up".
- **COULD. Lesson 9, `kernel`:** the `expand` function uses √2 without a reason, so it looks like magic. *Change:* "The √2 is there only so that both ways give the same number."
- **COULD. Lesson 10, `read`:** the program prints "late loans in this leaf: 0.76 of 113", which reads as less than one loan. *Change:* print "share of late loans: 0.76, from 113 loans".

Hardest lesson: 9, from `train` on. Easiest: 10.

## Role 2: career changer from a non-technical job

**Score: 85/100. Open to students: YES.**

**Strongest points**
1. Every lesson opens with a decision at work: electricity to buy, a flat to price, an inbox to sort, bottles to reject, pumps to visit. I know why I am reading.
2. Results become decisions. In lesson 8, 18 of 130 outage messages go to the wrong team. Lesson 6 even gives me the sentence for the managers.
3. The limits are honest and practical: a k-NN file contains patient data, 0.99 is not 99%, a rule is not a cause.

**Problems**
- **COULD. Lesson 9, `train`:** "To find the best w and b, use the small steps of lesson 2". It never says why I should write a loop when `SVC` exists. *Change:* open with "At work you will call scikit-learn. You build it once to see why scaling, C and support vectors matter."
- **COULD. Lesson 9, `why`:** the opening sells the widest street, but I learn only at the end of `work` when to choose something else. *Change:* add two sentences at the start: good for small and medium numeric tables and for text; for large mixed tables, tree ensembles are usually the first choice.
- **COULD. All five lessons:** each has about 10,000 words and "3 to 5 hours", and nothing separates the core from the extra. Coordinate descent (6), the KD-tree and cell search (7) and Nystroem (9) look as important as overfitting. *Change:* mark such pages "Extra detail: know that it exists; come back later", if the exams allow it.
- **COULD. Lessons 7 to 9:** only lesson 6 shows how to report a result to people who do not code. *Change:* add one such sentence to each. Lesson 8 could say: "Of 130 urgent messages, 18 went to the wrong team; we suggest a lower threshold."
- **COULD. Lesson 6, `shrink`:** the ridge formula comes before the farm story that explains why anyone wants it. *Change:* put the farm adviser with 45 fields and 30 measurements first.
