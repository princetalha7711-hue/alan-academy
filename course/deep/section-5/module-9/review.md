# Module 9: review

Date: 28 December 2026. Reviewers: two separate agents, not persons. The first checked everything in the list below and was then stopped. The second finished the review, and its work is described in "Second pass".

## What was checked in the first pass

- All 5 lessons, read from the first line to the last, and all rows S901 to S974 of the source list.
- All **435** questions: 375 topic and review questions and the 60 of the module test. The builder ran every code question again. A comparison of wording looked for repeats inside the module and against all other banks of the course.
- All **24** pictures, seen as PNG and compared with the text around them. The script of Topic 3 was run again.
- The numbers in the text against the printed output. The hand examples and the exam answers with numbers were worked again in Python.
- 30 web calls, all but the searches through a tool that answers questions about a page, often from a stored copy. Read in this way: S901, S903, S906, S907, S910 to S914, S917, S919, S922 to S927, S955, S958, S963, S965, S966, S972, S973.

## Second pass

- The repairs in the table below were looked up in the source files and the built lessons, and they are there. Exceptions: for the two questions of the Topic 1 review and the reworded flu reason, the old wording was not available, so only the present text was checked. It is sound.
- All 5 lessons were read once more from the first line to the last, and all 24 pictures were seen as PNG next to their text.
- All 60 questions of the module test were read, with every option and reason. The questions of the topic banks were not all read again, only the reviews of Topics 1 and 5 and part of the Topic 5 theory bank. A comparison of wording was repeated over all 435 questions of the module.
- About 45 numbers from hand examples, exam answers and test questions were worked again in Python. All are right.
- 15 web calls: 14 pages and 1 search. Read through a tool that answers questions about a page, from stored copies where it gave a date: S922, S951, S952, S954, S957, S961, S962, S964, S966, S967, S968, S969, S970 and S971. No number or statement taken from them had to be changed.
- All five lessons and the module test were built again after the last change: CLEAN.

## The open doubt in Topic 3: rows and columns swapped

The result is right. Four ways of swapping gave the same pictures and the same answers, and so did asking for one picture at a time. With four different starting weights, 691 to 700 of the 700 answers were a 4, and accuracy was 10%. The confidence was 0.998 and was printed as 1.00. A simple linear classifier (691 of 700) and the nearest average picture (554 of 700) also answer mostly 4.

The reason: a swapped digit lies on its side and puts ink near the left and right edges, more than three times as much as any training digit. The score of the 4 rises to 13.5, against 10.6 for real 4s. With this ink erased, 80% of the answers are still a 4, and the confidence falls to 0.82. So the ink at the edges is a large part of the reason, not all of it. The lesson now prints three decimals, shows this test and explains it.

## Problems found and repaired

| Where | Problem | Repair |
|---|---|---|
| Topic 1, large batches | "At 65,536 training failed". The paper says that training diverges **beyond** this size | Corrected in the lesson and the source row |
| Topic 3, swapped rows and columns | A surprising result without a reason, and a confidence rounded to 1.00 | Explained and tested, see above |
| Topic 3, TorchServe | "Since August 2025 it has received no security patches". The notice gives no such starting date | The lesson and one question now say that no patches are planned, and give the archive date separately |
| Topic 3, definitions | "The first two definitions" pointed to the wrong ones | Names covariate shift and label shift |
| Topic 3, picture of the loop | The arrow "new version" ended at the input check | It now ends at the model |
| Topic 4, reliability picture | The description said that all bars lie below the line. One lies above it | "Almost all bars" |
| Topic 4, eye disease | The result was stated for all tests. The paper reports it for several settings | Limited to several of the tests |
| Topic 5, digits under attack | "The intervals do not overlap" is false for the digits 8 and 9 | Now says which intervals are apart and which overlap |
| Topic 5, results on MNIST and CIFAR10 | Two results stood side by side without their very different limits | Limits 0.3 and 8/255 added |
| Topic 1, review | A question with a broken sentence, and one that repeated a code question | One reworded, one replaced |
| Topic 5, review | The product example asked again what a code question asks | Now uses another baseline |
| Module test | Two questions (certificate, date of the EU rules) repeated questions of Topic 5 | Replaced by new ones |
| Module test, flu | The reason against "concept drift" was unclear | Reworded |
| Topic 2, speed limit (second pass) | "At most about 28 tokens": 100/3.5 is 28.6 | "About 29" |
| Topic 2, small network against pruning (second pass) | "It wins" in the code below. At 64 neurons both reach 0.977 | Says: as good at 64 neurons, better at 32 and 16 |
| Topic 2 and Topic 5 (second pass) | "The loss falls most on rare examples" and "the pixel whose loss lowers the score" can be read as the training loss | Both reworded |
| Module test, certificate (second pass) | The question put in by the first pass again asked for the length of an equal change of every pixel, as a question in the Topic 5 review does | Replaced by a question on the choice of the noise |
| Module test, covered squares | The source does not deal with this method | Now S963, which uses it |

## Lesson by lesson

- **Topic 1:** one wrong fact (see the table). Memory, ZeRO, checkpointing and save-interval numbers are right.
- **Topic 2:** no wrong fact in the first pass; three small repairs in the second. The scales, sizes and speed limits were worked again, and the numbers from S912, S913, S914, S917 and S919 agree with the sources.
- **Topic 3:** queue, canary and cost numbers are right. A simulation of the two servers in the long exam question gives a p99 of about 7 s, inside the limit of 10 s.
- **Topic 4:** calibration, conformal positions and the proof are right.
- **Topic 5:** fairness, attribution and radius examples are right. All seven dates of the EU AI Act agree with the Commission's two pages.
- **Module test:** no wrong marked answer found.

No marked answer was found to be wrong in any bank.

## Still open

- `projects.md` did **not** exist when the second pass ended, so it was not checked. It needs its own check of data pages, licences and marking.
- S922: the notice is confirmed, but the archive date, 7 August 2025, was seen only by the writer. The copy read here has no date, and a search did not show one either. The date stands in the table of Topic 3, and "August 2025" in the reason of one question.
- S966: the title, the journal and both numbers were confirmed on PubMed in both passes. The copy did not list the authors, so the four names were not seen on an opened page.
- Not opened in either pass: S902, S909, S915, S916, S918, S953, S956 and S959. For all but S953 the writers read only the abstract, and the source list says so.
- The PyTorch and scikit-learn texts (S904, S905, S908, S920, S921, S960, S974) were not compared line by line. The code that uses them ran, and the first pass found the note that TorchScript is deprecated since version 2.5 in the installed package.
- Some questions about plain arithmetic or plain Python name the nearest source on the subject. The example is the question on `isinstance(True, int)`, which names S921. The answers were proved by running the code, not by that source.
- Times in milliseconds change with each build. The text around them does not depend on the exact values.
