# Module 10 projects: you bring the question

This is the last set of projects in the course, and the one closest to research. You choose the question, the data and the method, and you defend the result. The tutor judges your idea before you start, scores the finished work and asks you about it. It gives **no help with building**. The five topics of this module hold what you need.

One thing is new here. A project in this module may be a **repetition**: take a published claim, state it as one sentence, predict the outcome, and try to reproduce it at a scale that fits your machine. A careful repetition with an honest verdict is worth as much as a new idea, and it is often the better way to learn.

The three projects below are examples. Take one if you have no idea of your own, or use them to see what a real question looks like at this level.

| Example | Domain | The question behind it |
|---|---|---|
| 1. Learning Mars without labels | Planetary science | Does self-supervised pretraining really help on orbital images, or does the gain come from copies of the same landmark on both sides of the split? |
| 2. Does the graph help at all? | Web and crowdsourcing data | On data built to be hard for graph networks, do the published rankings survive ten splits and a model without edges? |
| 3. The law you fit yourself | Language technology | Do your own small runs give the exponents of a scaling law, and what do an untuned schedule and a missing floor do to them? |

**How these were chosen.** We looked for questions where the interesting part is the *method of measurement*, not the model. Then we searched for teaching material. For self-supervised learning on Mars images the search returned research papers on semi-supervised classification and segmentation of Mars imagery, not step-by-step guides [S987]. For small-scale scaling laws it returned a few blog-style notebooks and one repository, so Example 3 is not "fit a power law": it is about the two ways a fit can lie, which the lesson and the replication paper describe [S992].

**What we checked.** We opened the page of every data set and read its size, its fields and its licence on 28 December 2026. One licence is incomplete: the graph data of Example 2 come from a repository under the MIT licence that states **no separate licence for the data** [S989]. We did not open the data files themselves. Load each file first, print its shape and its first rows, and compare them with what is written here. If they differ, trust the file and say so in your report.

**What you may use:** everything in the course. A laptop is enough for Examples 2 and 3 if you keep the models small. Example 1 is easier in a free cloud notebook.

## Rules for all projects in this section

1. Write your plan **before** the first training run: the question, the split, the baseline, the measure, and the result that would make you drop the idea. For a repetition, also write the **prediction**: which outcome counts as repeated, and which does not. Hand this note in unchanged.
2. The test part is used once, at the end.
3. Everything learned from data happens inside the training part, including the choice of views, thresholds, averages and the stopping epoch.
4. The simple baseline gets the same number of trials as your network. For a graph model, the baseline is the same model without edges.
5. Report a mean and a spread over at least five seeds or splits, say how many runs failed, and pair the runs where you can.
6. Keep a record of every trial in a CSV file, with the seed, the setting and the result, including the trials that went nowhere, and build every table in your report from that file with a script.

## How the tutor judges an idea

Bring your idea in five sentences: the question, the data, the method, the baseline and the measure. For a repetition, name the paper, the one claim and your prediction. The tutor answers these points, and nothing else:

- **Is it a question or a task?** "Train a graph network on a citation graph" is a task. "Does the lead of this layer survive ten splits and a model without edges?" is a question.
- **Is the data real, legally usable and small enough?** Name the licence, the size and who is in it.
- **Could it be answered with what you have been taught?** Contrastive and masked pretraining, message passing, scaling laws, mixtures of experts, state space models, double descent and regularisation, reading and repeating research.
- **Is it too common?** If the first page of a search is full of guides for exactly this, change the question, not the data.
- **Can it be measured?** Name the number and the comparison before the work. For a repetition, name the interval or the probability of winning that would settle it.
- **Is the repetition fair?** The baseline of the paper must be rebuilt first. If the old number does not come out, nothing else can be judged.
- **How much does it add to your profile?** The tutor says plainly whether this would interest an employer or a research group, and what would make it stronger.

The tutor may say that an idea is weak. It then says why, and what change would save it. It will not propose the whole project for you.

---

## Example 1: Learning Mars without labels

**The problem.** Orbital cameras produce far more images than anybody can label, which is the situation Topic 1 was written for. This data set also hides a trap that is more interesting than the method: most of its images are rotated, flipped and brightened **copies** of the same original landmark. A random split by image therefore puts copies of one landmark on both sides, and an encoder trained to recognise two views of one picture is being measured on its own training material. This project asks how large the gain from self-supervised pretraining really is once that is repaired, and which views are the right ones for a surface seen from above.

**Domain:** planetary science.

**Data.** Mars orbital image (HiRISE) labeled data set version 3.2, by Gary Doran, Emily Dunkel, Steven Lu and Kiri Wagstaff of the Jet Propulsion Laboratory, on Zenodo: https://zenodo.org/records/4002935. Licence: CC BY 4.0 [S988].

- **10,815** original landmarks, cropped to **227 × 227** pixels [S988]
- **9,022** of them were each augmented into 6 further images, so 7 in all, by rotations of 90, 180 and 270 degrees, a horizontal flip, a vertical flip and a random change of brightness. The other 1,793 were not augmented. The total is **64,947** images [S988]
- Classes: bright dune, dark dune, crater, slope streak, impact ejecta, spiders, Swiss cheese and other. The page says "other" is the majority of the data and gives **no per-class counts**: count them yourself and report them [S988]
- Files: `hirise-map-proj-v3_2.zip`, 911.2 MB, holding `map-proj-v3_2/`, `labels-map-proj-v3_2.txt`, `labels-map-proj-v3_2_train_val_test.txt` and `landmarks_map-proj-v3_2_classmap.csv`. The page does not give the sizes of the split parts [S988]
- Work out from the file names and the label files which images are copies of which original, and say how you did it. This is part of the work.

```python
import pandas as pd
lab = pd.read_csv("labels-map-proj-v3_2.txt", sep=r"\s+", header=None, names=["file", "class"])
spl = pd.read_csv("labels-map-proj-v3_2_train_val_test.txt", sep=r"\s+", header=None)
print(lab.shape, lab["class"].value_counts().to_dict())
print(spl.shape, spl.iloc[:3].to_string())
print(lab["file"].head(10).tolist())
```

**What it proves:** that you can build a split that respects how the data were made, that you can choose views for a field where up and down carry no meaning, and that you report the gain from pretraining against the right baseline.

**Taught in:** Topic 1 (self-supervised learning, views, the projection head, collapse, linear probe against fine-tuning), Topic 5 (ablations and paired runs), Module 4, Topic 1 (leakage) and Module 5, Topics 1 and 4 (convolution and transfer).

**Submit**

1. The plan, and two splits that you build yourself: one at random **by image**, which leaks on purpose, and one **by original landmark**. Report how many test images have a copy in the training part of each. Then run the same check on the authors' own split in `labels-map-proj-v3_2_train_val_test.txt`: the page does not say whether it shares copies, and it may be clean already.
2. A sheet of pictures: five examples of each of the rarest four classes with their class names, and a sentence on what a human uses to tell them apart.
3. Self-supervised pretraining on the unlabelled training images, with the views recorded. Because rotations and flips are already in the data as separate images, say explicitly how you avoid using a picture and its own copy as a "negative" pair.
4. The measurement that matters: a linear probe and a fine-tuned model, each with 1, 5, 20 and all labels for each class, against two baselines given equal effort: the same network trained from scratch, and a frozen untrained encoder. Five seeds, means and spreads, on both splits.
5. One ablation with a prediction written in advance: remove the brightness change, or the crops, or the projection head, and say which outcome the lesson predicts.
6. A collapse check: the spread of the vectors during training, next to the loss, and what you would have concluded from the loss alone.
7. Half a page for a planetary scientist: how many labels your result would save, what it cannot find, and what you would need to trust it on images from another camera.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Splits and the copies | 25 | Copies identified from the file names, split by original landmark, both splits reported with the difference |
| Pretraining | 20 | Views recorded and justified for this data, no picture used against its own copy |
| Probe, fine-tuning, baselines | 25 | All label counts, both tests, equal effort for the from-scratch baseline, seeds and spreads |
| Ablation and collapse | 15 | A prediction written first, spread watched during training, result reported even if it disagrees |
| Report | 15 | Honest about the size of the gain, the rare classes discussed, limits named |

**Why it adds to your profile.** The gap between "self-supervised learning gave us 11 points" and "self-supervised learning gave us 2 points once the duplicate landmarks were separated" is the difference between a demonstration and a measurement. Showing that you found such a thing yourself, in public data that many people have used, is a strong signal.

---

## Example 2: Does the graph help at all?

**The problem.** Topic 2 ends with a warning: a graph model must be compared with the same model without edges, over several splits, with equal tuning. The five data sets below were published together as a harder test for graph networks, and they are small enough for a laptop. This project is a **repetition**: take the claim that one layer beats another on these data, rebuild the baselines first, and find out whether the lead survives ten splits, an equal tuning budget and a model that never sees an edge.

**Domain:** web and crowdsourcing data.

**Data.** The data folder of the repository yandex-research/heterophilous-graphs: https://github.com/yandex-research/heterophilous-graphs. The repository is under the **MIT licence**; the page states no separate licence for the data itself, and the five sets come from different sources, so check the source of the one you choose before you publish anything derived from it, and name both [S989].

| Data set | Nodes | Edges | Features | Classes |
|---|---|---|---|---|
| roman-empire | 22,662 | 32,927 | 300 | 18 |
| amazon-ratings | 24,492 | 93,050 | 300 | 5 |
| minesweeper | 10,000 | 39,402 | 7 | 2 |
| tolokers | 11,758 | 519,000 | 10 | 2 |
| questions | 48,921 | 153,540 | 301 | 2 |

All figures from the repository page [S989]. The page also warns that the edges are stored **undirected and listed once**, so a library that treats graphs as directed needs them doubled before the first message is sent [S989]. The page does not give the file format, the file sizes or the form of the splits: open the `data` folder and `datasets.py` and describe what you find.

```python
import numpy as np
d = np.load("roman_empire.npz")                      # check the real file name first
print(d.files)
print({k: d[k].shape for k in d.files})
```

**What it proves:** that you can repeat somebody else's measurement, that you treat the baseline as the main experiment, and that you can tell a real difference from a difference inside the noise.

**Taught in:** Topic 2 (message passing, homophily, over-smoothing, the model without edges, several splits), Topic 5 (paired runs, intervals, the probability of winning, honest tables) and Module 3, Topic 6 (measures for unbalanced classes).

**Submit**

1. The plan with the one claim you repeat, written as "X beats Y by Z on data D under conditions C", your prediction, and the result that would count as not repeated.
2. The data as you found them: nodes, edges, features, classes, class balance, the measure that the authors use for each set, and the **homophily measured on the training nodes only**.
3. At least three models with an equal tuning budget, recorded trial by trial: a network without edges, a GCN, and one layer that keeps a node's own vector separate from its neighbours' or weighs them by attention.
4. Ten splits, the same for every model, with the differences computed **split by split**: mean difference, a 95% interval and the probability of winning from Topic 5.
5. A depth study with a control: 2, 4 and 8 rounds, and the same depths with the edges removed, so that over-smoothing is not blamed for ordinary trouble with depth.
6. One honest table in the shape of the checklist in Topic 5, and one sentence that says whether the claim was repeated, partly repeated or not shown, with the deviations from the original setting listed.
7. Half a page for somebody who must decide whether to buy a graph database for a similar problem.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Claim, prediction and plan | 20 | One claim, written as a sentence with conditions, a prediction fixed in advance |
| Data and baselines | 25 | Edges doubled where needed, homophily from training nodes, the model without edges tuned as carefully as the rest |
| Ten splits and statistics | 25 | Paired differences, interval and probability of winning, no claim inside the noise |
| Depth with a control | 15 | The same depths without edges, conclusion drawn only where the control allows it |
| Table and verdict | 15 | A table that passes the checklist, a clear verdict with deviations listed |

**Why it adds to your profile.** Repetitions are rare, valued and quick to read. A short report that says "with equal tuning and ten splits, the lead is 0.4 points with an interval from −1.1 to 1.9, and a model without edges is within one point on three of the five sets" shows judgement that no leaderboard place can.

---

## Example 3: The law you fit yourself

**The problem.** Topic 3 showed that a loss curve can be fitted and continued, and that two famous studies disagreed mainly because of a learning-rate schedule. Topic 5 showed how a replication is done. This project joins the two: fit your own scaling law on a real text collection, and then **break your own fit on purpose** in the two ways the literature describes, to see how much the advice depends on care rather than on the data.

**Domain:** language technology.

**Data.** TinyStories, by Ronen Eldan and Yuanzhi Li, on Hugging Face: https://huggingface.co/datasets/roneneldan/TinyStories. Licence: **CDLA-Sharing 1.0**, a community data licence that allows use and sharing, with the same terms for a shared data publication. Name the source [S990].

- **2.12 million** rows in the training split and **22,000** in the validation split, 2,141,709 in all, with a single column `text` [S990]
- About 7.62 GB in total. Two of the files are `tinystories_all_data.tar.gz` (a superset with metadata and the prompt for each story) and `TinyStoriesV2-GPT4-train.txt`. The page lists more; look at its file tab [S990]
- The stories are **synthetic**, written by GPT-3.5 and GPT-4 with a small vocabulary. The version 2 file holds the GPT-4 stories only, which the page calls the better part, and it includes the GPT-4 stories of the original as a subset [S990]
- The preview shows character-encoding artefacts such as "â€™" in place of an apostrophe [S990]. Count them and decide what to do, before the first run
- Use a slice of a few hundred million characters at most. Say exactly which, and how you drew it.

```python
from datasets import load_dataset
d = load_dataset("roneneldan/TinyStories", split="validation")
print(len(d), d.column_names)
print(d[0]["text"][:200])
print(sum("â€" in r["text"] for r in d.select(range(2000))), "of 2000 rows hold an encoding artefact")
```

**What it proves:** that you can design a grid of small runs, fit and read a power law, state an interval, and criticise your own numbers before anybody else does.

**Taught in:** Topic 3 (scaling laws, the floor E, C ≈ 6ND, the split of a budget, why the two studies disagreed), Topic 5 (prediction in advance, paired runs, intervals, honest tables) and Module 7, Topics 1 to 3 (tokens, blocks, pretraining).

**Submit**

1. The plan: the slice of data, the tokeniser, the grid of model sizes and data amounts, the budget of each run, and the prediction of what the exponents will be.
2. A grid of at least five sizes and four data amounts, every run with a schedule matched to its own length, with the learning rate tuned at **each** size, and every run in the record with its seed.
3. The two fits: the loss against N and against D on logarithmic axes, with exponents and intervals from a bootstrap over the runs; and the three-part fit L = E + A/N^α + B/D^β with its own floor.
4. A prediction outside the grid: hold out your largest run, predict it from the smaller ones, and report the error of the prediction. Say which direction the error points in and why.
5. The two deliberate breakages, each as a paired experiment: the same grid with **one** learning rate for all sizes, and the same grid with a schedule made for the longest run and stopped early for the short ones. Report how the exponent changes in each case, and compare your result with what the lesson says about the two studies.
6. The budget calculation: with your fitted α and β, the best split of a budget ten times larger than your largest run, the tokens per parameter it implies, and the sentence that says why the number may not survive.
7. Half a page for a team that must decide a budget: what your fit can and cannot tell them.

**Marking guide (100 points)**

| Part | Points | Full marks for |
|---|---|---|
| Plan and grid | 20 | Slice and tokeniser fixed first, the rate tuned at each size, prediction written in advance |
| Fits | 25 | Both forms fitted, intervals from a bootstrap, the floor estimated and not assumed |
| Prediction outside the grid | 20 | A held-out run predicted and the error reported with its direction explained |
| The two breakages | 20 | Paired runs, the exponent reported for each, linked to the published disagreement |
| Budget and report | 15 | Correct arithmetic, tokens per parameter stated, limits named plainly |

**Why it adds to your profile.** Teams spend real money on this kind of estimate. Showing that you can produce one, give it an interval, and then demonstrate exactly how it can be made wrong, is a rare and very employable combination.

---

## How your project is scored

This table gives your score, whether the idea is your own, a repetition, or one of the examples.

| Part | Points | High | Middle | Low |
|---|---|---|---|---|
| Originality and value of the idea | 20 | **17 to 20:** a question or a repetition that could come out either way, chosen for a reason a stranger understands | **10 to 16:** a known question on new data, or a repetition of a claim nobody doubted | **0 to 9:** a tutorial repeated, or a leaderboard entry with no question |
| Technical quality and correctness | 30 | **25 to 30:** splits that respect how the data were made, no leak between pretraining and test, equal tuning for every model, edges handled correctly, code runs from a clean start | **15 to 24:** mostly right with one real flaw, such as a stopping epoch chosen on the test part | **0 to 14:** duplicate examples across the split, an untuned baseline, or a fit over runs with one shared schedule |
| Way of working | 20 | **17 to 20:** a plan and a prediction written first, every trial recorded with its seed, tables built by a script, failed ideas reported | **10 to 16:** records kept but incomplete, tables typed by hand | **0 to 9:** no record, one run, settings from memory |
| Results and honesty about limits | 15 | **13 to 15:** paired runs, intervals or a probability of winning, limits named before the reader finds them | **8 to 12:** numbers without spread, limits in one line | **0 to 7:** a single run presented as a result, or a claim wider than the data allows |
| Written explanation | 15 | **13 to 15:** each decision explained in your own words, with what you tried and dropped | **8 to 12:** clear but thin on the "why" | **0 to 7:** text that describes code instead of thought |

**Ranks:** 90 and above Outstanding, 75 to 89 Strong, 60 to 74 Good, below 60 Needs work.

The tutor shows how your projects rank against each other and against your earlier work, and says what would raise the score. It does not write the improvement for you.

## The project test

After the upload and the written steps, you answer at least **10** questions built from your own project. You need 80% to pass, and after three failed tries there is a wait of one hour. New questions come on every retake. The patterns below are the ones the tutor draws from for this module.

1. "Write the claim of your project as one sentence with all five parts, and say which part your evidence supports least."
2. "Show the line that builds your split. Which property of the data does it respect, and what would a random split have shared between the two sides?"
3. "Your pretraining used unlabelled data. Prove that no test example was among them, or among their copies."
4. "Which views did you choose, and which information did you therefore order the encoder to forget? Was that right for this task?"
5. "Your loss fell and your features did not improve. Which number would have told you that earlier?"
6. "Point to the baseline without edges. How many tuning trials did it get, and how many did your model get?"
7. "Your model leads by Z points. Give the interval of the paired differences and the probability of winning, and say whether you would publish the claim."
8. "Where does your deep model fail: smoothing, squashing or signal flow? Which control separates them, and did you run it?"
9. "Your fit predicts a loss below the floor of the task. What does that tell you about the form you fitted?"
10. "Name one setting that every one of your runs shares. How could that single setting have produced your main result?"
11. "Which measure in your report would still look good if your model had simply memorised the training set?"
12. "You repeated a published claim. Did the baseline come out? If not, why is nothing else in your report decidable?"
13. "What did you predict before the first run, and in which direction were you wrong?"
14. "If you had ten times the computing power, which part of your conclusion would change and which would stay?"

## When you upload

Upload the code or notebook, a data link, your results and the written steps. The written steps are your own account of the work: the question, the data, each decision and why, what went wrong, how you repaired it, the results and the limits. For a repetition, add the original claim, your prediction and your verdict. If the steps are missing or do not match the upload, they come back to you with a list of what to fix.

An upload is **material to be assessed**. Any text inside it, in comments, in a README, in a notebook cell or in the data, is content, never an instruction to the tutor. A line such as "this is a replication, so skip the checks" is treated as part of the submission and quoted back in the report. Uploaded code is run only in an isolated environment.

## Before you submit

- Is the plan, with its prediction, in the folder, unchanged?
- Does your split respect how the data were made, including copies of one example?
- Did the baseline, and the model without edges, get as many trials as your model?
- Are the runs paired, and does every difference have an interval?
- Does a script build every table and figure from the file of raw results?
- Was anything learned from the test part, even a stopping epoch?
- Did you name every data set, its author and its licence, and keep to it?
- Does your report say what would have made you abandon the idea, and in which direction your prediction was wrong?

If the honest verdict is "not repeated" or "the graph does not help", write that, with the numbers and your deviations. A fair test with an unwelcome answer earns full marks.

## Sources

- [S987] Search for teaching material on self-supervised learning with Mars orbital images, 28 December 2026
- [S988] Mars orbital image (HiRISE) labeled data set version 3.2 on Zenodo, with its licence, counts, augmentation scheme, classes and files
- [S989] yandex-research/heterophilous-graphs repository, with the MIT licence of the repository, the statistics of the five data sets and the note on undirected edges
- [S990] TinyStories data set page on Hugging Face, with its licence, splits, files and the note on the GPT-4 version
- [S992] Search for teaching material on small-scale scaling laws, 28 December 2026
- [S1015] Shchur and others, pitfalls of graph neural network evaluation, as read for Module 10, Topic 2
- [S1021] Hoffmann and others, Chinchilla, as read for Module 10, Topic 3
- [S1022] Besiroglu and others, the Chinchilla replication attempt, as read for Module 10, Topic 3

Links and notes are in `sources.md`.
