# Module 5: review, with its test and projects

Date: 28 December 2026. Reviewer: a separate agent, not a person.

## What was checked

- All 6 lessons, the 6 topic banks, the 6 review banks, the module test and `projects.md`, read from the first line to the last.
- All **510** questions (450 topic and review questions, 60 in the module test). Every bank was built again, so all code questions ran again. A text comparison looked for repeats inside Module 5 and against Modules 1 to 4, Module 6 and the section test.
- All **24** pictures, seen as PNG and compared with the text and the alt texts.
- The numbers in the text against the printed output. About 35 hand calculations (output sizes, receptive fields, parameters, MACs, IoU, Dice, average precision, focal loss, products of slopes, dataset totals) were worked again in Python. Two results without printed output were repeated: the share of influence in the middle 9 × 9 pixels (72% in our run with another network, 73% in the lesson) and the search for a better baseline from scratch in Topic 4 (the lesson reports 60%, the best of six settings gave 61%).
- 22 web calls. Pages were read through a tool that answers questions about a page, not word for word. Read in this way: S505, S514, S515, S520, S523, S525 (abstract), S552, S554 (abstract), S557, S561, S568, S570 (first part), S574, S575 to S578 (abstracts), S581 to S585.
- Marking: the general table and each of the three examples add up to 100. Ranks, pass mark, waiting time and level of help agree with the course rules.

## Problems found and repaired

| Where | Problem | Repair |
|---|---|---|
| Topic 6, pixels without a label | A test question and project 3 need `ignore_index`, but no lesson taught it | New short part with code that shows the effect |
| Topic 6, weighted cross-entropy | Used in a graph, two questions and an exam answer, never explained | Paragraph added |
| Topic 6, cross-entropy question | The reason said that 99% of the mean *comes from* the background. Only 99% of the terms do | Corrected |
| Project 2, grape photos | The text did not say that the class in every label line is 0. The main experiment needs the variety, which stands only in the file name | Added |
| Project 1, solar cells | Only the tie on poly cells (86.13% each) was given. On mono cells the network won, 84.58% against 82.33% | Both given, with the origin of the features. The papers that the authors ask to be cited are mentioned |
| Project 3, litter | The forest's 0.69 needs hand-made features. With the channels alone it reached 0.57, like the U-Net | Said clearly |
| Projects | "Random forest" was not explained anywhere in the course | One sentence added |
| Topic 4, advice without a source | Splitting by object, photographing and negative transfer had no source or only the nearest one | Sources S574, S575 and S578 added, six questions moved to them |
| Topics 5 and 6, tiles | Cutting large photos into tiles was in a question, not in the Topic 5 lesson, and had no source | Paragraph and S577 added. The question on tiles of one photo now cites S574 |
| Topic 4, cross-validation | Used in a model answer, never explained | Explained in two sentences |
| Topic 5, COCO and VOC | Named without saying what they are | Explained, S576 added |
| Topic 5, "corrected curve" | Used in questions, never defined | Defined |
| Topic 1, skin study | "the 21 dermatologists". The paper says at least 21 | Corrected, now the same as in Topic 4 |
| Topic 6, averaging | The advice of the expert group to score each image first was missing | Added |
| Topics 4 and 5, text beside pictures | "The order of the bars turns round" was not exact. An alt text said "dashed" for dotted boxes | Corrected |
| All banks | 16 questions repeated another question or a worked example, some with other numbers only | Replaced by 16 new ones |

## Lesson by lesson

- **Topic 1:** no wrong formula or number. All sizes, fields and counts were worked again. One wording repaired, four repeated review questions replaced.
- **Topic 2:** no problem in the lesson. VGG errors, contest places, 81%, the AlexNet numbers and the field of 212 agree with the sources. One review question replaced.
- **Topic 3:** no problem in the lesson. The ResNet tables, all 14 steps of the ConvNeXt graph and the two torchvision remarks agree with the sources. Five review questions replaced.
- **Topics 4 to 6:** see the table. No marked answer was wrong.

## Still open

- The solar cell and grape datasets allow **no commercial use**. The licences are stated in the projects. If the course is sold, the owner should decide whether to keep these two examples or ask the authors.
- No data file of the three projects was opened. The loading code and the number that stands for "no label" in the litter masks were not tested.
- S574 to S578 are new. S575 to S578 were read as abstracts only. The example of tables and grass is ours. The abstract supports the general idea.
- Not opened in this review: S501 to S504, S506, S507, S509, S512, S513, S516, S517, S521, S522, S524, S526, S527, S551, S553, S555, S556, S558, S562 to S566, S569, S571, S573, S586. They rest on the writers' reading.
- Some calculation questions still train the same formula in different tasks, for example output sizes in Topic 1.
- The lessons are longer than planned (5,000 to 5,900 words with code and output).
