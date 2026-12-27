# Module 3: review

Date: 27 December 2026. Reviewer: a separate agent, not a person.

## What was checked

- All 6 lessons and `projects.md`, read from the first line to the last.
- All **510** questions: 450 topic and review questions and 60 in the module test. The builder ran all 204 code questions again after the repairs. A text comparison looked for repeats, with Modules 1 and 2 included.
- All **25** pictures, seen as PNG and compared with the text around them.
- The numbers in the text against the printed output. The main hand-worked examples (momentum, cosine rates, AUC pairs, confusion matrices, rare disease, cost threshold, exam answers) were worked again, most of them in Python.
- 23 web calls. Pages were read through a tool that answers questions about a page, not word for word. Opened: S5, S6, S7, S305, S309, S311, S315, S320, S321, S353, S356, S357, S361, S362, S363, S365, S366, S368, S371 and the dataset and paper pages S381 to S384.
- Default settings of SGD, RMSprop, AdamW and DataLoader, read in the installed PyTorch 2.16.
- Marking guides: each of the three projects adds up to 100 points. Rows, countries, licences and class counts agree with the pages.

## Problems found and repaired

| Where | Problem | Repair |
|---|---|---|
| Topic 1, update inside `no_grad` | The lesson said that `w = w - …` gives a tensor that is "no longer a leaf". A test run showed that it is a leaf, but it is not tracked. A test question already said it correctly | Both places rewritten |
| Topic 2, X-ray networks | "Did worse on pictures from elsewhere" was too general | Now: in three of five comparisons |
| Topic 2, `num_workers` | Linux was missing. Since Python 3.14 its new processes also start differently | Added |
| Topic 2, raw inputs | The picture and the code end at different losses (about 1.2 and 9.4), and nobody said why | Explained: separate runs with another order of batches |
| Topic 2, `random_split` | `indices` and `Subset` were used but not explained | One sentence added |
| Topic 3, loss weights | "Makes mistakes on rare classes count more" is true only if the rare class gets the larger weight | Reworded |
| Topic 4, adaptive methods | "Sometimes did worse" was weaker than the source | Now: on the models it tested, often clearly |
| Topic 4, choosing table | Convolutional networks and ResNet were named without an explanation | Two sentences added, with the modules where they come |
| Topic 5, step schedule | The definition allowed only equal periods, but the picture and the ResNet example use chosen epochs | Definition widened, formula named "with equal periods" |
| Topic 6, threshold from costs | The formula also needs right answers to cost nothing | Condition added |
| Topic 6, `.numpy()` | "scikit-learn needs an array" is too strong. A CPU tensor also worked in a test | Lesson and question reworded |
| Sources S312 | Year differed from S373 for the same dataset | 1993, donated 1995 |
| Topics 1 and 5 (review), module test | 3 questions repeated others: a detached factor, a cosine half-way, a softmax before the loss | Replaced by 3 new ones |
| Questions, Topics 2 to 6 | 8 more were unclear, used an untaught word (pickle, pretrained, BytesIO), had a joke option or a vague reason | Reworded |
| Projects 2 and 3 | A claim about "many reports" had no source. The two groups of companies come from different years, and the student was not warned | Claim replaced by the numbers of the dataset. A question about the years added |

## Lesson by lesson

No wrong number was found in any of the six lessons, and no marked answer was wrong.

## Still open

- The data files of the three projects were not opened, so column names and the class column are taken from the pages.
- Not opened again: S301 to S304, S306 to S308, S310, S313, S314, S351, S352, S355, S364, S369, S370, S372.
- Code for a graphics card was not run.
- Some skills are still practised more than once with other numbers. Examples are gradients that add up, an optimiser that holds the wrong layer, and precision for a rare disease. One Topic 1 question on automatic differentiation is close to one in Module 2, Topic 4.
- No real student has tried the module.

## Verdict

Ready for students, with the open points above.
