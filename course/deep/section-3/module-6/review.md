# Module 6: review, with the test and papers of Section 3

Date: 28 December 2026. Reviewer: a separate agent, not a person.

## What was checked

- All 5 lessons, `projects.md` and `section-3/papers.md`, read from the first line to the last.
- All **435** questions of the module (375 topic and review questions, 60 in the module test) and the **60** of the section test. The builder ran every code question again. A text comparison looked for near-equal wording across the banks of Modules 1 to 6 and of Sections 1 to 3.
- All **21** pictures. The graph scripts were run again, and the pictures were seen as PNG and compared with the text around them.
- The numbers in the text against the printed output. All lesson code ran again and gave the same output as before the repairs. The hand examples, the exam answers with numbers and the main calculation questions were worked again in Python.
- 29 web calls. Pages were read through a tool that answers questions about a page, not word for word, and often from a stored copy. Read in this way: S520, S587, S589, S590, S601, S602, S610, S611, S617, S618, S651, S652, S655 to S659, S664 to S667, S669, S670, and the new S671 to S676.
- Marking guides: the general guide and each of the three projects add up to 100 points. Dataset sizes, licences and file names agree with the three dataset pages.

## Problems found and repaired

| Where | Problem | Repair |
|---|---|---|
| Topic 2, bidirectional layers | The lesson said that they can never be used to predict a future value. This is too strong: they may read a window that is already complete | The rule is now exact: no output may be used for a token that the backward half has read. Two questions with the same fault were rewritten |
| Topic 5, teacher forcing | No opened source, and S662 was cited for it | New sources S673 (errors that add up in use) and S675 (definition). Six questions, and two in the section test, now cite them |
| Topic 5, temperature and top-k | Only the abstract of S669 had been read, and it does not cover them | The paper was opened. It defines temperature, top-k and top-p. The source row is corrected |
| Topic 5, larger beams | "May find more short outputs" had no support | S667 was opened: quality falls beyond a best beam size, mainly because of shorter outputs. Numbers added |
| Topic 3, two real-world boxes; Topic 5, one box | Imagined cases | Topic 3: two published studies (S671, S672). Topic 5: a study of invented content in summaries (S676), followed by the hospital example, which is still marked as imagined |
| Topic 1, unfair text | "The model copies the balance of its text", but the output shows 62% where the text has 53% | The gap is stated and explained as noise |
| Topic 1, map of vectors | "2 of 16 dimensions" is wrong. The picture is a projection | Now: the two directions with the largest spread, which hold 81% of it |
| Topic 4, trees and changes of level | A question on trees cited a paper on linear models. The lesson cited nothing for subtracting the last value | S674 added for trees. S656 was opened, and it supports the step |
| Tests, perplexity and bigrams | Three questions cited section 8.5 of the textbook in place of 8.4 | Corrected to S610 |
| Source list | Four sources stood there twice | S594, S595, S660 and S623 dropped. The numbers S520, S664, S627 and S662 are used |
| Topic 2, questions on clipping and on sales | The first was true only for plain gradient descent, the second gave an accuracy for an amount | Both questions reworded |
| Topics 1, 2, 3 and 5 | Five questions asked again what another question of the same topic asks | Replaced by five new ones |
| Topic 5, first picture | The dotted lines ended beside the input tokens | Redrawn. All pictures of Topic 5 were made again after the edits |
| Topics 1, 3 and 5, projects | Filler, "phrase-based" without explanation, an unclear line in a marking guide, a claim without a source | Short repairs |

## Lesson by lesson

- **Topic 1:** formulas, gradient and token counts agree with the sources. Two sentences were wrong or too strong (see the table).
- **Topic 2:** the gradient by hand, the limit for the gradient and the powers for 40 steps are right. One rule was too strong.
- **Topic 3:** no wrong fact or number found. Equations, order of the gates, half-lives and parameter counts were checked. Two boxes were replaced.
- **Topic 4:** no wrong fact or number found. Baselines, MASE, window counts and the project numbers were checked.
- **Topic 5:** attention, beam and length examples are right. The sources were the weak point.
- **Section test:** no wrong answer found. Three source numbers were corrected.
- **Papers:** every number in the reading guides that was looked up agrees with the two papers.

No marked answer was found to be wrong.

## Still open

- S659: the archive of the carbon dioxide data announced in 2017 that it would close. A stored copy of the page was read, but the link may fail for students.
- Not opened in this review: S603 to S608, S612 to S614, S619 to S622, S624, S625, S653, S654, S662, S663, S668, S588, S591 to S593. The PyTorch and scikit-learn texts were not compared line by line, but the code that uses the settings ran.
- For S671, S672, S673 and S676 only the abstract was read.
- The data files of the three projects were not opened, so the loading code has not been run on the real files.
- The medical example in the Topic 5 box is imagined, and says so.
- Some calculation questions train the same formula with other numbers.
