# Module 7: review

Date: 28 December 2026. Reviewer: a separate agent, not a person.

An earlier reviewer had already repaired part of this module and was stopped before writing a review. Those repairs were in the files when this review began. They could not be counted or listed here. This review therefore read everything again. The lists below hold only what was changed now.

## What was checked

- All 6 lessons, `projects.md` and the source list of the module, read once from the first line to the last.
- All **510** questions: 360 in the topic tests, 90 review questions and the 60 of the module test. The builder ran every code question again. A comparison of wording looked for repeats inside the module, and compared the module test with the section test.
- All **22** pictures, seen as PNG and compared with their descriptions and the text around them. All six graph scripts were run again, and the numbers they print agree with the lessons.
- The numbers in the text against the printed output. Hand examples and exam answers were followed step by step, and a few of them were worked again in Python.
- 18 web pages were read, through a tool that answers questions about a page and often reads a stored copy. Read in this way: S701, S709, S710, S715, S719, S751, S752, S753, S756, S759, S761, S765, S768, S770, S771, S772, S784 and S785.
- Links to earlier modules. Softmax, warm-up, AdamW, leakage, the shift property, the cosine, temperature and masking before the softmax are all taught where the lessons say. The attention of Module 6, Topic 5 and that of Topic 1 agree in roles and in the way masks are used.

## The rotary-position finding in Topic 2

The finding holds. Six runs with different starts were made again: the rotary network was right at 82% to 94% of the new places, learned vectors at 12% to 13%, sine positions at 24% to 34%. In the five runs looked at place by place, the large fall came at place 42.

The explanation was incomplete. It named only the fastest pair of numbers. But at distance 28 this pair fits distance 3 even better, and nothing goes wrong there. At distance 41 the **two** fastest pairs both come close to whole turns. The lesson, one exam answer and one question now say so.

## The sentences in Topic 3

The French, German and Spanish sentences are correct and say nearly the same as the English one, with accents written as plain letters. "Tension" and "presión" are normal words for blood pressure in French and Spanish. The reviewer is not a native speaker. The lesson says that the sentences are the course's own and are not checked translations.

## Problems found and repaired

| Where | Problem | Repair |
|---|---|---|
| Topic 2, review | "A causal mask in training only": the marked answer was wrong for any model with two or more blocks, because earlier tokens change and the last token reads them | The question now speaks of a single block, and the reason explains the deeper case |
| Topic 2, rotary positions | Incomplete explanation, see above | Lesson, exam answer and question corrected |
| Module test | 30 of 60 questions asked again what a topic test or review of this module asks. A few were nearly word for word the same | Replaced by 30 new questions at the same levels |
| Module test, two tokenisers | The larger vocabulary had the lower loss for each token, which already decides the comparison | Among the replaced questions |
| Module test, one DPO question | A wrong option was explained by a false calculation | Among the replaced questions |
| Module test, constant added to a token | The reason said that nothing changes. The changed token itself does change | Reason corrected |
| Topic 5, review | The question on where facts are kept repeated one of the topic test | Replaced |
| Topic 5, cost of a wrong answer | The paper S761 prints a cost of 2 for t = 0.75. Its own formula gives 3, as the lesson says | A note in the lesson and in the source list |
| Topic 6, patches | "About 39,000 pairs" for 196 patches. It is 38,416 | "About 38,000" |
| Topic 6, code questions | Two unclear wordings | Reworded |
| Projects | The project test lacked the mix of question types, a question for a manager and the practice list after a pass. The judging guide did not name the domain. One phrase said the same twice | Added and corrected |
| Topics 2, 3 and 4 | Some text repairs of the earlier reviewer had not reached the built lessons | All six topics built again |

## Lesson by lesson

- **Topic 1:** no wrong fact or number found. Checked: the formula, the variance proof, the derivative, both hand examples, memory sizes, masks and the meaning of `True` in both functions.
- **Topic 2:** one wrong question and one incomplete explanation. Head tests, parameter counts for BERT and GPT-3 and the comparison of the two norms are right.
- **Topic 3:** no wrong fact found. The table of the GPT-3 mix and the check for test questions agree with S715. Entropy, perplexity and the joins by hand are right.
- **Topic 4:** no wrong fact or number found. The LoRA figures, the three-step recipe, the DPO loss, both values of β and the PEFT defaults agree with their sources. The rule for the odds was derived again.
- **Topic 5:** no wrong number found. The exchange of the index, the rule p > t and the airline case agree with their sources.
- **Topic 6:** one rounded number was wrong. The tables, the training cost, the Whisper settings and the study of invented sentences agree with their sources.
- **Projects:** the general table and the three marking guides each add up to 100. The ranks are right. The student brings the idea and gets no help with building. For Examples 2 and 3, sizes, fields and licences agree with the data set pages.

## Still open

- Not opened in this review: S702, S704 to S708, S711 to S714, S716 to S718, S720 to S723, S754, S755, S757, S758, S760, S762 to S764, S766, S769, S773 and S774. Their claims were compared only with general knowledge of these papers, and no conflict was found.
- S781, S782 and S793 (Example 1) were not opened again. S791 and S792 are searches and were not repeated.
- The PyTorch, scikit-learn and torchvision texts (S703, S724, S767, S775, S776) were not compared line by line. The code that uses them ran.
- For many papers only the abstract was read by the writers. The source list says which.
- The data files of the projects were not opened. FLORES+ needs a login.
- Some code and calculation questions train the same step with other numbers. The closest pair is the joining of heads in the Topic 2 test and in the module test.
- The 30 new questions were written by this reviewer. Nobody else has checked them.
