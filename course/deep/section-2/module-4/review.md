# Module 4: review, with the test and papers of Section 2

Date: 27 December 2026. Reviewer: a separate agent, not a person.

## What was checked

- All 6 lessons, `projects.md` and `section-2/papers.md`, read from the first line to the last.
- All **510** questions of the module (450 topic and review questions, 60 in the module test) and the **60** of the section test. The builder ran the code questions again in every bank that was changed. A text comparison looked for near-equal wording across Modules 1 to 4.
- All **23** pictures, seen as PNG and compared with the text around them. None needed a change.
- The numbers in the text against the printed output. More than 30 hand calculations (weight decay, dropout, smoothed targets, Xavier and He, normalisation, running means, chances of random search, precision in the paper) were worked again in Python.
- Two results that the lessons give without code: small moves with 100 epochs (87% and 76%, repeated with the program behind the graph) and the 10-layer network with Adam (39% to 71%, and 86% to 91%). Both came out again.
- 25 web calls. Pages were read through a tool that answers questions about a page, not word for word. Read in this way: S371, S386 (abstract page), S385, S387, S388, S391, S405, S423, S425, S451, S453, S455, S461, S463, S466, S471, S472, S476.
- Settings of BatchNorm1d, LayerNorm, Dropout and `kaiming_normal_`, read in the installed PyTorch 2.16.
- Marking guides: each of the three projects adds up to 100 points. Dataset sizes, licences and file format agree with the pages.

## Problems found and repaired

| Where | Problem | Repair |
|---|---|---|
| Topic 6, guided search (S476) | The paper contradicts itself: 18.97% for random search in Table 2, 17% in the discussion. The lesson gave only the first | Both numbers are given, with a warning about the gap |
| Topic 4, group normalisation | "10.6% lower error" reads like a relative gain. It is the difference between 24.1% and 34.7% | Now: percentage points, with both errors |
| Topic 4, running variance | A hard question needs the division by n − 1, but the lesson said "in the same way" | The difference is explained |
| Topic 4, settings of BatchNorm1d | The setting `bias` was missing | Row added |
| Topic 2, label smoothing | A question asked why it harms teaching a smaller network. The lesson gave no reason | Reason added |
| Topic 3, `gain` | `calculate_gain` was used in a question but never named | Added to the table |
| Topic 5, 100 epochs | The text did not say where 87% and 76% come from | Now: mean of five runs with the program of the graph |
| Topic 5, SMOTE (S466) | No year, short title | 2002, volume 16, full title. The volume comes from links in search results, not from an opened page |
| Papers, dropout | 1.60% against 1.25% also compares sigmoid with ReLU units | Said clearly, with the fair row of 1.35% |
| Papers, precision-recall | "Follow the three parts" stood above four parts. "Close to that of guessing" was stronger than the paper | "Four parts" and "very low" |
| Topic 6, question on versions A and B | Each run of B was exactly one point above the run of A, so "B is better" could be defended as a paired comparison | Order of the runs and one option changed |
| All six topics and the module test | 20 questions repeated others, two of them word for word from Modules 2 and 3 | Replaced by 20 new ones |

## Lesson by lesson

- **Topic 1:** no wrong fact or number found. Splits, leaks, both hand examples and the 17 fields and 294 papers were checked. One repeated review question was replaced.
- **Topics 2 to 6:** see the table. No marked answer was wrong, apart from the doubt about versions A and B.
- **Section test:** no problem found. 12 of its 60 questions are about Section 1, as planned.

## Still open

- S462: the article could not be opened during this review. A journal index confirms title, journal and year. The authors' names and the advice on turns of up to 20 degrees rest on the writer's reading and on search results.
- S386: the page opened here does not give the numbers 89 and 85. The dataset page confirms 174 people and 451 columns apart from the class.
- The gas sensor page gives CC BY 4.0 and also says "research only". The project tells students to follow the stricter rule. For a paid course, the owner should ask the author of the data or choose another dataset.
- No data file of the three projects was opened, so the loading code has not been run on the real files.
- Not opened in this review: S401 to S404, S406, S411 to S417, S421, S422, S424, S452, S454, S464, S465, S473 to S475, S389, S390.
- A few calculation questions in different banks still train the same formula with a different task around it.
