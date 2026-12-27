# Module 1: review

Date: 27 December 2026

Reviewer: a separate agent, not a person. The reviewer wrote none of the lessons.

**Verdict: ready for students**, with the open points at the end.

## What was checked

- All **5** lessons, from the first line to the last, and `projects.md`.
- All **405** questions: 45 in Topic 1, 75 in each of Topics 2 to 5, and 60 in the module test. Each was read for one defensible answer, right reasons, and repeats.
- **29** web pages were opened, one for each source below. They were read through a tool that answers questions about a page, and most answers came from stored copies.
  - Confirmed: S1, S2, S4 to S9, S101, S102, S104 to S115, and the project sources S181 to S185. For S9 and S106, the dataset pages were read.
  - S3 was opened twice: the web page and the PDF.
- The hand-worked examples and the calculations in the theory questions were worked again in Python (29 groups of results). All agreed.
- The code of all lessons was run again by the builder. Its output was compared with the text. The **144** code questions passed: 100 by printed output and 44 by a test.
- All **23** pictures were looked at. All five graph scripts were run again and gave the same files, and their numbers match the lessons.
- The marking guides add up to 100 in all three projects.

## Problems found and repaired

**Facts (3)**

1. Topic 1: the AlexNet error rates (39.7% and 18.9%) came from the abstract on the web page. The paper itself gives **37.5%** and **17.0%**, in its abstract and in its table. The lesson, one question and the source list now use the paper.
2. Topic 4: the Transformer was announced for Module 6. It is taught in **Module 7**.
3. Topic 4: "its hidden layers use leaky ReLU" said too much about DeepLOB. The paper names it for one kind of layer only. The text now says "many of its hidden layers".

**Numbers:** no difference was found between the text and the printed output.

**Questions (4)**

1. Topic 1 review: the first question repeated the first test question. Replaced.
2. Topic 3 test: two questions asked about multiplying all weights and the bias by one number. One was replaced.
3. Topic 3 review: a question on the halfway point repeated a test question with "silent" for "fires". Replaced.
4. Topic 4 review: a wrong option used "sparsity", a word never taught. Changed.

**Order and unexplained words (12)**

- Topic 1: decision tree and tree-based model, linear model, class, and the names of AlexNet's layers.
- Topic 2: number formats such as `.1%`, and masks. Practice 4 also gave no answer in words.
- Topic 4: hidden and output layers were used before Topic 5 defined them. Slope and `lambda` were not explained.
- Topic 5: continuous, `np.linspace` with `prepend`, and `rng.uniform` with `np.column_stack`.

**Projects (2)**

- Project 3 needs random row numbers and a scatter plot, and no lesson teaches either. The lines are now given, and they were tested on made-up data of the same shape.
- Project 2 now asks the student to compare the failure counts in the file with those on the page.

**Pictures (1)**

- Topic 1, layers: white text on a mid-blue box was hard to read. It is dark now.

## By lesson

Topic 2 had no wrong fact, number or question. Its shapes, products, broadcasting cases and error messages were all worked again or run. Topic 5 had no wrong fact or question. Its parameter counts, the folding example and the recycling network were worked again or run.

## Still open

- The data files of the three projects were not opened. Only their pages were read, so the code that loads them has not been run on the real files.
- Several papers were read only as abstracts. The source list says which.
- S10 to S14, S103, S116 and S117 were not opened again. The behaviour of NumPy that they describe was confirmed by running code.
- The number of malignant and benign samples (212 and 357) is not on the dataset page. It was counted from the data that scikit-learn supplies.
- Some easy skills, such as a dot product by hand, are asked in both the test and the review with other numbers. This was left as practice.
- No real student has tried the module, and the council has not voted.
