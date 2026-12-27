# Council vote, Level 2: university student, then non-native English speaker

Checked: all five content.md files read in full; every example run; all 25 charts drawn and compared with title and text; one sample question read from almost every template. The outputs I compared with the text agree, apart from the points below. Not checked: the website itself, the explainers as they play, project.py.

## Role 1: second-year university student

**Score: 88. Vote: YES.**

Could I pass an exam from this? Yes for definitions, calculations and "explain" questions. A course with its own notation needs a little more.

**Strongest points**
1. Definitions are quick to find: about 70 labelled boxes, each short enough to learn. The summary tables work for last-day revision.
2. Calculations are done by hand first, then checked against scikit-learn: k-fold with six parcels, "power bill", the 3-4-5 street, the breaking price of a branch.
3. The written exam practice has model answers that show the length and the steps a marker expects.

**Problems**
- **MUST. ml-svm, exam question `m_remove`** (questions.py line 37): "A separable data set... train the hard-margin SVM again". Neither "separable" nor "hard margin" appears in the lesson text; it only says that a huge C means "nobody may stand in the street". A student can lose a mark, with three tries, on words never taught. Change: in "soft", after the soft margin definition, add: "The version that allows no case in the street is called the **hard margin**. It works only if a straight boundary can separate the classes without mistakes; such data is called **linearly separable**."
- **COULD. All five summaries**: some formulas the exam practice needs are missing from the revision table. Examples: SE = s / √k and the ridge and lasso goals (ml-fit), the bell curve (ml-bayes), entropy, SSE and breaking price (ml-tree). I would have to page back through the lesson. Change: add a "Formulas" table to each summary.
- **COULD. ml-bayes, "rule"**: "P(c given x)" is clear, but the usual exam notation P(c | x) is never shown. Change: one sentence: "Textbooks write a vertical line for 'given'."
- **COULD. ml-tree, "split"**: "Gain" is never called **information gain**, the usual exam name when entropy is used. Change: add the name after the entropy definition.
- **COULD. ml-fit, "bias"**: lesson 2 defined "Bias (intercept)", and lesson 6 defines "Bias (of a model)" without a link. In an exam I could write the wrong one. Change: add "This is not the bias (intercept) of lesson 2."

## Role 2: student whose first language is not English

**Score: 87. Vote: YES.**

Is the language simple enough? Yes. Sentences are mostly short, only a few run past 28 words, and hard words are normally explained at first use. Do the pictures help? Yes: of 25 charts, 21 show what their title says without any reservation. One has a wrong label and three need a small repair.

**Strongest points**
1. One plain picture carries each lesson: the street, the neighbours who vote, the chain of questions. I can follow the idea before the formula.
2. Charts have short titles, labelled axes and labels beside the lines. The best are the bias and variance curves, the three k maps, and the tree's flat line outside the data.
3. Every symbol is named in words directly under its formula.

**Problems**
- **MUST. ml-svm, "soft", hinge loss chart and the table before it**: the chart shades only 0 to 1 and calls it "in the street". But the street runs from score −1 to +1, so y × score from −1 to 0 is in the street too, on the wrong half. The lesson's own chart "One unusual machine" shows this: the new machine has y × score −0.37 and stands inside the shaded street. A reader who trusts pictures learns two different streets. Change: label the zone "in the street, right side", and add a table row: "between −1 and 0 | in the street, wrong side | between 1 and 2"; the last row becomes "below −1".
- **COULD. ml-bayes, exam questions `m_post` and `m_shift`**: the generator can print "Brown spots appears in 80..." and "Brown spots is 10 times as common". I would stop and wonder whether I misread. Change: write "The clue “brown spots” appears..." and "The clue ... is...".
- **COULD. ml-knn, "near", circle chart**: the title says the circle holds three patients, but Cem's marker touches the line, so I count four. The text explains it only afterwards. Change: draw the circle at radius 3.0 with smaller markers, or write "4th, just outside" beside Cem.
- **COULD. ml-svm, "kernel", gamma chart**: the third title says "islands around points", but the picture shows one large area with holes and a few separate pieces. Change: "gamma 50: a ragged area that follows single points", or use a larger gamma.
- **COULD. ml-fit, "shrink", weights chart**: "Ridge makes every weight smaller", but one blue line rises slightly before it falls. Change: "Ridge pulls the weights towards zero together; lasso sets them to zero one by one", plus "A single weight can rise for a while when columns are related."
- **COULD. ml-knn, "k"**: the Cover and Hart sentence has 39 words and three conditions. Change: split it into three sentences.
