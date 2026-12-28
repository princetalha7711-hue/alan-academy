# Module 10 and the placement test: review

Date: 28 December 2026. Reviewer: a separate agent, not a person.

## What was checked

- All 5 lessons, read from the first line to the last, and all rows S1001 to S1074 of the source list.
- All **405** questions of the module: 270 topic questions, 75 review questions and the 60 of the module test. All **80** questions of the placement test. The builder ran every code question again. A comparison of wording looked for repeats against all 4,910 questions of the course.
- All **22** pictures, seen as PNG and compared with the text around them. All five graph scripts were run again in another folder. The new pictures are the same as the ones in the course.
- The numbers in the text against the printed output. The hand examples and the exam answers with numbers were checked again.
- 28 web calls, most of them through a tool that answers questions about a page, often from a stored copy. Read in this way: S1001, S1004, S1005, S1009, S1010, S1020 to S1022, S1024 to S1026, S1051, S1053, S1058, S1061, S1066, S1067, S1069, S1070, S1073, and the four new sources S1019, S1028, S1029, S1030.
- `projects.md`, `papers.md` and the test of Section 5 did **not** exist when this review ended, so they were not checked.

## The points that the writers flagged

- **Topic 1, sign of the bias in SigLIP.** The paper disagrees with itself. Its printed formula gives the bias the opposite sign, and its program code adds the bias. Only the code fits a start of −10. The lesson was right, and it now says this openly.
- **Topic 1, mirrored X-rays.** Now with two sources: MedlinePlus for the rare condition, and a study of chest X-rays (MedAug) for pairs from the same patient. The advice against mirrored views is marked as ours.
- **Topic 2, remedies.** Two remedies for the limits of graph networks now rest on a survey (S1029), and mixing in the start rests on APPNP (S1030). The remedy "add a feature such as triangles" is shown by the lesson's own example.
- **Topic 3, 32 billion parameters.** The calculation is right: a separate formula gives 32 billion and 3.0 trillion tokens. The paper itself reads about 40 billion from a graph for the same method, and 63 to 67 billion for the other two. The lesson now gives these numbers and says that 32 is our own calculation.
- **Topic 5, looking at test results.** The lesson said so already. It now adds that the learning rate in the example table was found in this way too.
- **Placement test, questions 32, 52 and 58.** No repeats. Question 32 asks for the end of a training, while its nearest neighbour asks for one step. Question 58 shares code with momentum questions but asks what a new optimiser forgets. Question 52 has no close neighbour.

## Problems found and repaired

| Where | Problem | Repair |
|---|---|---|
| Topic 2, citation graphs | Best earlier result on Cora given as 75.1%. The table says 75.7% | Corrected |
| Topic 5, probability of winning | The rule of S1070 was told wrongly, as "at least 0.75" | Now the real rule: the interval lies above 0.5 and reaches above 0.75. One table comment and one question changed too |
| Topic 1, common errors and a code question | "The loss falls to 0" if a view is its own target. A test gave 1.9, not 0 | Lesson and question now say what happens, with the measured numbers |
| Topic 4, late generalisation | Suggested that weight decay explains it in the original study. There it also appeared without | Corrected |
| Topic 4, guarantees of 16% to 22% | Did not say that they hold for a network with randomly shaken weights | Added |
| Topic 3, Chinchilla fit | Did not say clearly whose number the 32 billion is | See above |
| Topic 5, leakage | "Every case that they studied" was too wide | Limited to the civil war study, with the authors' own doubt |
| Topic 1, masked autoencoder | "At least three times faster". The measured times start at 2.8 | "About three times" |
| Topic 5, study of 255 papers | Named the author "he" | Reworded |
| Topic 1, review | One question cited a paper on graphs that does not deal with its subject | Now S1068 |
| Topic 4, code | An unclear reason against a wrong option | Reworded |
| Module test, InfoNCE | "403" candidates. e⁶ is 403.4, so 403 are not enough | 404 |
| Module test | One question was the same as one in Module 6, one repeated a code question of Topic 2 | Both replaced |
| Topic 3, code | One question almost the same as one in Module 6 | Replaced |
| Reviews of Topics 1, 2 and 4 | Four questions asked again what the topic tests ask | Replaced |

## Lesson by lesson

- **Topic 1:** the SimCLR temperature table, the CLIP numbers and the SigLIP numbers agree with the papers.
- **Topic 2:** the example by hand, the eigenvalue argument and the numbers of the graphs are right.
- **Topic 3:** exponents, fitted values, balance loss and the state space examples are right.
- **Topic 4:** the four examples by hand and the guarantee of 55% are right.
- **Topic 5:** intervals, the numbers of runs (29, 46, 181) and both ablation tables agree with a new run of the script.
- **Module test:** one marked answer was slightly wrong (403), see above.
- **Placement test:** no wrong marked answer and no repeat found. Nothing was changed.

## Still open

- `projects.md`, `papers.md` and the section test need their own check.
- S1005: the two signs of the bias were read through extracted text, not on the printed page.
- S1028 compares its result with another team's method. It is not a direct test of both kinds of pairs in one table.
- Not opened again in this review: S1002, S1003, S1006 to S1008, S1011 to S1016, S1023, S1052, S1054 to S1057, S1059, S1060, S1062, S1063, S1065, S1068, S1071, S1072, S1074. Their rows rest on the writers' reading.
- The documentation texts of PyTorch and NumPy (S1017, S1018, S1027, S1064) were not compared line by line. The code that uses them ran.
- Topics 1 to 4 are longer than planned (about 5,900 to 6,800 words with code and output).
