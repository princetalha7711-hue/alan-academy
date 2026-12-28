# Topic 5: Reading, repeating and writing research

## What you will learn

By the end of this topic you can:

- read a paper in three passes and write its main claim in one sentence
- judge whether the evidence really supports the claim, and name other possible causes
- plan a repetition, predict the result in advance, and report success or failure fairly
- design an ablation, calculate an interval and a probability of winning, and build an honest table
- write a short paper that says no more than the results allow

**What you need first:** Fair comparisons and records (Module 4, Topic 6), data leakage (Module 4, Topic 1) and Topic 4 of this module, whose experiments return here as examples.

## The idea in plain words

A paper is not a truth. It is an argument: "We claim this, and here is our evidence." Your task as a reader is to find the claim and to test the argument. Your task as a writer is to make this easy.

Repeating a result is the strongest form of reading. You notice what the paper does not say. You also learn whether the effect survives in other hands.

**An everyday comparison.** Think of a recipe for bread. A friend says: "With my new flour, the bread rises much higher." You ask: higher than what? Did you use the same oven and the same time? How many loaves did you bake? You bake it yourself, once with the old flour and once with the new. Then you know.

**Where the comparison stops being true.** You can see with your eyes that a loaf is higher. A gain of half a percentage point cannot be seen in one run. It needs repeated runs and some statistics. And a recipe has ten steps, while a training run has perhaps a hundred settings, of which many are never written down.

## Formal definition

:::definition Claim
A **claim** is a statement that evidence could show to be wrong. A complete claim about a method names the method, the comparison, the size of the effect and the conditions.
:::

:::definition Repeatability, reproducibility, replicability
A result is **repeatable** if the same team gets it again with the same setup. It is **reproducible** if a different team gets it with the authors' own code and data. It is **replicable** if a different team gets it with a setup that it built itself.
:::

:::definition Ablation study
An **ablation study** removes or exchanges one part of a method at a time, keeps the rest unchanged, and measures what this does to the result.
:::

:::definition Confidence interval for a difference
A **95% confidence interval** is a range calculated from the runs by a method that covers the true mean difference in **95%** of all repetitions of the whole experiment.
:::

The second definition follows the policy of the computing society ACM, version 1.1 of August 2020 [S1072]. **Be careful with older texts.** The society exchanged the words "reproducibility" and "replicability" in that version. Other fields sort the words differently: one report on machine learning asks whether the *data* and the *analysis* are the same or new [S1066]. So write what you did, not only the word.

:::formula Interval for a paired difference
**d̄ ± t · s / √k**

- *d̄*: mean of the *k* differences "new minus old", one for each split and seed
- *s*: standard deviation of these differences
- *t*: a value from the t table: **2.78** for *k* = 5, **2.26** for 10, **2.09** for 20
- it assumes that the runs are independent and the differences roughly normal
:::

:::formula Probability of winning
**P(A > B) = (wins of A + ½ · ties) / k**

- the share of *k* paired runs in which A is better than B
- 0.5 means no difference, 1 means that A always wins
:::

:::formula Runs needed
**k ≥ (z_α + z_β)² / ( 6 · (γ − ½)² )**

- *γ*: the probability of winning that you want to detect
- *z_α*, *z_β*: 1.645 each, if both kinds of error may happen in 5% of cases
- for *γ* = 0.75 this gives **29** runs [S1070]
:::

## How it works

### Finding the claim

**Three passes.** Do not read a paper like a novel. A well-known guide suggests three passes [S1065]:

| Pass | Time | What you read | What you know afterwards |
|---|---|---|---|
| 1 | 5 to 10 minutes | Title, abstract, introduction, headings, conclusion, references | Whether to go on |
| 2 | up to 1 hour | Figures, tables and main text, without proofs | The main points with their evidence |
| 3 | 4 to 5 hours for beginners | Everything; you rebuild the work in your mind | Hidden assumptions, weak places, ideas |

After the first pass, answer five questions: What **category** of paper is it? In what **context** does it stand? Do the assumptions look **correct**? What does it **contribute**? Is it **clear**? [S1065] Most papers stop here for you, and that is right.

**Write the claim in one sentence.** Use a fixed pattern: "**X** makes **Y** better by **Z**, compared with **B**, under conditions **C**." If you cannot fill a place, the paper has a gap, or you have found your next question. Then collect evidence around the sentence.

![Diagram. At the top, the claim in one sentence: X makes Y better by Z, under C. An arrow leads to four boxes: evidence, comparison, conditions, and other causes such as more parameters, longer training, a leak or luck. A second arrow leads to the verdict: supported, partly supported, or not shown.](images/topic-5-claim.svg)

*What to notice: the fourth box is the one that authors write least about. Fill it in yourself.*

**Separate three kinds of sentences.** "Accuracy rose from 93.9 to 94.4" is a **result**. "Our method is better on small image sets" is a **claim**, and it goes beyond the result. "It works because it smooths the loss surface" is an **explanation**. A critical article names four frequent weaknesses in machine learning papers: guesses written as explanations, gains whose source is not identified, mathematics that decorates instead of clarifying, and words that suggest more than was shown [S1068].

**Ask where the gain comes from.** Weak comparisons are the most common trap. A team tested methods for learning distances between pictures. Papers had reported large gains over the years, often with other networks, more settings or tuning on the test set. With equal networks and equal tuning, most methods from 2006 to 2019 were close together [S1069].

You can see the mechanism in a small experiment of ours. Our "method" is a network with extra width, dropout and weight decay, trained on 300 digits. We compare it with a plain network, whose learning rate we choose well or badly.

![Bar chart of the gain of one method over a baseline with five learning rates. With a baseline rate of 0.0003 the gain is 14.5 points, with 0.001 it is 2.8, with 0.003 it is 0.7, and with 0.01 and 0.03 it is 0.5. Small lines show the 95% intervals.](images/topic-5-baseline.svg)

*What to notice: the method is the same in all five bars. Only the care for the baseline changes. The honest number is about half a point.*

**A field at a glance.** To enter a new field, find three to five recent papers and read their sections on related work. Names and papers that appear again and again are the key works. Read those next [S1065]. Note for each paper: the claim in one sentence, the data, the baseline, the number of runs, and one doubt.

### Repeating a result

**How often does it work?** One researcher tried to rebuild **255** papers without using the authors' code. A paper counted as reproduced if at least 75% of its claims held. It worked for **63.5%** [S1067]. Papers that were easy to read, gave their settings and had authors who answered questions did better. Papers with more equations on each page did worse. This was one person with papers of his own choice, and a link is not a cause. A failure can also be the fault of the person who repeats.

**A plan in seven steps:**

1. **Choose one claim**, the smallest one that matters. One table row is enough.
2. **Write down every setting** in a table: data, split, preparation, network, optimiser, steps, seeds, measure. Mark what the paper does not say.
3. **Predict before you run.** "We expect a gain between 0.5 and 1.5 points. Below 0.2, we call it not repeated." Afterwards everybody finds reasons why the result is close enough.
4. **Begin with the baseline.** If the known number of the old method does not come out, the new one cannot be judged.
5. **Use small checks** from Module 3: overfit one batch, look at the inputs, compare the loss at the start with −ln(1/classes).
6. **Change one thing at a time**, and write every run into the record, failed ones as well.
7. **Report what happened**, with your deviations from the paper. Write to the authors before you publish a failure. Often a missing setting explains it.

**Which kind of repetition?** Running the authors' code tests whether the numbers come out again. Writing your own tests whether the *idea* works. A mistake in the original code would be repeated by the first and found by the second.

**What to publish so that others can repeat you.** Code, the exact versions of the libraries, the command for each table, the split of the data, the seeds, and the raw result of each run. At a large conference in 2019, about 40% of papers came with code at first submission and **74.4%** in the final version. The organisers wrote that they had no conclusive proof yet that such rules improve the papers [S1066]. Here is a folder that a stranger can use:

```text
project/
  README.md        what is claimed, and one command for each table
  requirements.txt exact versions
  data.md          where the data comes from, licence, how it was split
  train.py         one run, all settings as arguments
  results.csv      one row for each run: settings, seed, result, date
  tables.py        builds every table and figure from results.csv
```

The last line matters most. If a script builds the tables, no number is typed by hand, and none can be typed wrongly.

**Leakage is the first suspect when a result is too good.** A survey found leakage errors in **17** research fields, which affected **329** papers. In its case study, complex models had seemed clearly better than logistic regression at predicting civil wars. After the errors were corrected, the advantage was practically gone [S1073].

### Ablations and honest tables

Your method has four new parts and beats the baseline. Which part does the work? Without an answer, others must copy all four for ever.

**Our example.** We add four parts to a small network for 300 digits: random **shifting** of the pictures by one pixel, **dropout**, **weight decay** and **extra width** (256 instead of 64 neurons). Then we take away one part at a time. Each version gets 20 runs, and run number *i* uses the same split for every version.

![Two dot plots with 20 runs for each of six versions. After 300 steps the mean accuracies are: start 93.9, all four parts 92.0, without shifting 94.4, without dropout 92.3, without weight decay 92.2, without extra width 87.9. After 1,000 steps they are 93.9, 94.4, 94.7, 94.6, 94.5 and 91.4.](images/topic-5-ablation.svg)

*What to notice: after 300 steps, all four parts together are worse than none. One part, the shifting, does the damage. After 1,000 steps the damage is gone.*

Three lessons are hidden here:

- **A part can hurt.** After 300 steps, removing the shifting raises accuracy by **2.4** points (± 0.5). Only the ablation shows it.
- **The verdict depends on the budget.** Shifted pictures are harder to learn. With 1,000 steps, the difference shrinks to 0.3 ± 0.5. So the claim "shifting hurts" needs the words "with 300 steps".
- **Parts work together.** Taking the width out of the full method costs **3.0** points after 1,000 steps. But adding width alone to the plain network brings only 0.3. Width is needed *because* of the shifting. So "remove one" and "add one" answer different questions. If you can afford it, do both.

**From runs to a statement.** Look at the difference of each pair, not at two separate means. The same split makes both versions good or bad together, and this shared luck disappears in the difference.

![Line graph of the share of right decisions against the number of runs. With the same splits for both versions: 90% with one run, 98% with three, almost 100% with five or more. With different splits: 66% with one run, 78% with three, 84% with five, 92% with ten and 99% with thirty.](images/topic-5-runs.svg)

*What to notice: five paired runs beat twenty unpaired ones. Pairing costs nothing.*

The curves come from drawing again and again from 60 real runs of two versions that differ by 0.54 points. For other tasks the numbers will differ.

**How many runs?** A study of five tasks measured where the variation comes from. The choice of the data was the largest source, and the starting weights gave less than half as much. The authors advise to vary as many sources as possible at once. They ask two questions about the 95% interval of P(A > B). Does it lie completely above 0.5? Then the lead is probably not luck. Does it reach above **0.75**? Then the lead may be large enough to matter. For this they recommend about 29 runs [S1070]. If you can afford only three, say so and claim less.

**The honest table.** Compare these two versions of the same experiment, both real:

*Version 1*

| Method | Accuracy |
|---|---|
| Baseline | 91.6 |
| **Ours** | **96.2** |

*Version 2*

| Method (300 training pictures, 300 steps, 20 paired runs) | Mean ± sd | Difference to ours (95% interval) | P(ours better) |
|---|---|---|---|
| Plain network, rate 0.001 | 91.6 ± 0.5 | +2.8 ± 0.5 | 1.00 |
| Plain network, rate 0.01 | 93.9 ± 0.7 | +0.5 ± 0.3 | 0.83 |
| Extra width only | 94.2 ± 0.8 | +0.2 ± 0.2 | 0.73 |
| Ours: width, dropout, weight decay | 94.4 ± 0.8 | | |

Version 1 uses a baseline with a poor learning rate, and for "ours" the best of the 20 runs instead of the mean. Every number in it is a true measurement, and yet the table misleads. Version 2 shows that about half of the gain over a tuned baseline has a simple explanation: a larger network. Against that one, ours wins in 73% of cases, and the gain of 0.2 points is as small as its own uncertainty.

:::key Checklist for a table
Same data and splits for all rows. Same tuning effort. Mean and spread, and the caption says which spread. Number of runs. A simple baseline and an equally large one. No bold for differences inside the noise. Cost in parameters or time. Every row that you ran, also the bad ones.
:::

**Standard deviation or standard error?** The standard deviation says how much single runs scatter. The standard error is smaller by the factor √*k* and says how well the mean is known. "± 0.2" without a word about which one it is can mean either. The checklist of a large conference asks authors to state it [S1071].

**Never choose with the test set.** We looked at test results several times in this lesson, in order to teach. The baseline rate 0.01 in version 2 was also found in this way, so the table is an example of form and not a clean result. In a paper, the learning rate must be chosen on validation data (Module 4, Topic 6).

### Writing a paper

![Diagram of a paper in six blocks. The introduction and related work become narrower towards the middle. Method and experiments are narrow. Limits and discussion and the conclusion become wider again. Each block carries one question, for example: what exactly was done?](images/topic-5-paper.svg)

*What to notice: every section answers one question of the reader. If a paragraph answers none, take it out.*

**Write in another order than it is read.** Start with the tables and figures, since they are the argument. Then write method and experiments, while you remember the details. Then the limits, the introduction and, at the very end, the abstract.

**An abstract in five sentences:** the problem, the gap, what you did, the main result with a number and its comparison, and the limit or meaning.

Here is an abstract for our own small experiment:

> Shifting, dropout, weight decay and extra width are often added to small networks together. It is rarely shown which of them helps when only a few hundred pictures are available. We trained a network with one hidden layer on 300 handwritten digits and removed one part at a time, with 20 paired runs for each version. With 300 training steps, shifting by one pixel lowered accuracy by 2.4 points (± 0.5), and with 1,000 steps we found no clear effect. The results hold for one dataset and one kind of network, so the training budget should be reported with every such ablation.

**Choose words that match the evidence:**

| Evidence | Fitting words | Too strong |
|---|---|---|
| One dataset, 20 runs | "On this dataset, X was better" | "X is better" |
| Interval includes 0 | "We found no clear difference" | "X has no effect" |
| Two things went up together | "X went together with Y" | "X causes Y" |
| An idea why, not tested | "One possible reason is" | "This is because" |

**Limits are a sign of strength.** The checklist mentioned above asks whether the abstract matches the results, whether limits are discussed, how settings were chosen, what the error bars mean, and how much computing was used. Answering "no" with a good reason is allowed [S1071]. Write the limits that a critical reader would find anyway.

**Honesty rules without exceptions.** Never invent, change or silently drop a result. Cite what you used, and open every source that you cite. Name everyone who contributed. In medical journals, authors must have contributed to the work and to the text, must approve the final version and must answer for it. Programs that write text cannot be authors, because they cannot take responsibility. Their use must be stated [S1074]. The people who sign are responsible for every sentence and every reference, also for those that a program suggested. Other journals have their own rules, so read them before you submit.

**Reviews.** Two or three strangers will read your paper. Sort their points into three groups: a mistake (repair it and thank them), a misunderstanding (your text was unclear, so change the text), and a different opinion (answer politely with evidence). When you review for others, begin with their claim in your own words. Then say what would convince you.

**Open problems.** Nobody has solved how to repeat results that cost millions in computing. Conferences reward new methods more than careful repetitions. And when thousands of teams use the same test sets, some gains are found by chance alone. Work on any of these is research as well.

## Examples

:::example 1. Simple: from abstract to claim
"Our novel module achieves excellent results on several benchmarks." Try the pattern: X is the module. Y, Z, B and C are missing. This sentence cannot be wrong, so it is not yet a claim. Better: "With the module, the error on CIFAR-10 falls from 6.1% to 5.6%, compared with the same network without it, mean of 10 runs." (Made-up numbers.)
:::

:::example 2. By hand: an interval
Five paired differences: 0.4, 0.9, 0.1, 0.7, 0.4. The mean is 2.5 / 5 = 0.5. The squared distances to it are 0.01, 0.16, 0.16, 0.04 and 0.01, together 0.38. *s* = √(0.38 / 4) = 0.31. *s* / √5 = 0.138. Times 2.78 this is 0.38. The interval goes from **0.12 to 0.88**. It does not include 0, but the size of the gain is hardly known.
:::

:::example 3. By hand: probability of winning and runs needed
In 20 paired runs, A wins 14 times, B wins 5 times, and one is a tie. P(A > B) = (14 + 0.5) / 20 = **0.725**. To detect a probability of 0.6 reliably you would need (1.645 + 1.645)² / (6 × 0.1²) = 10.82 / 0.06 = **181** runs. Small effects are expensive.
:::

:::example 4. Realistic: a repetition of a published claim
**Claim:** with the best L2 penalty, the test error of certain linear models falls steadily with their size, and experiments show less double descent in other models as well [S1059]. **Our setting:** random ReLU features, 300 digits, 15% wrong labels, 5 seeds (Topic 4). **Prediction:** no peak at 300 features. **Result:** without a penalty 16% at 60 features, 87% at 300, 18% at 10,000. With *λ* = 1: 13%, 8% and 7%, with no step up larger than 0.2 points. **Verdict:** supported in this setting. **Deviations:** one fixed *λ* instead of the best for each size, and real pictures instead of the kind of data in the proof.
:::

:::example 5. Realistic: when it fails
A student gets 88% where the paper reports 93%. The baseline gives 87%, but should be 91%. So the problem lies in the common part and not in the new idea. A comparison of the data preparation shows that the paper scales the inputs. After this repair, the baseline gives 91% and the method 92.1%. The report says: baseline repeated, gain about half as large as claimed, 5 runs. (Made-up story.)
:::

## Real-world use

:::realworld Medicine: a study before a tool
Imagine a clinic that reads: "The network finds 95% of tumours." Before buying, the hospital writes the claim with all its parts. It turns out that the images came from one scanner and that patients with unclear findings were left out. The conditions C are not those of the clinic. A test on its own past cases comes first.
:::

:::realworld Research: leakage in many fields
The survey of leakage suggests a short information sheet for each paper with a model. Authors explain why training and test data are cleanly separated, why each input is allowed, and why the test data match the scientific question. In the authors' view this would have revealed every case in their study of civil war predictions. They add that subtle leaks could still be missed [S1073].
:::

:::realworld Tech: one part instead of five
Imagine a company whose model for search results contains five additions from five papers. Each makes training slower. An ablation with paired runs shows that two of them carry the whole gain. The other three are removed, and the monthly bill falls.
:::

:::realworld Business and finance: the many ideas that failed
Imagine a team that tests 40 trading rules on past data and shows the best one to the board. With 40 tries and a 5% level, about two "discoveries" are expected by chance alone. An honest report gives the number of tries on its first page.
:::

## Common mistakes

:::warning Reading from the first word to the last
You spend a day on a paper that you should have put away after ten minutes. Do the first pass always, the third one rarely.
:::

:::warning Reporting the best seed
The best of 20 runs is not what a user will get. Report the mean, the spread and the number of runs.
:::

:::warning Giving the new method more care than the old one
If only yours was tuned, you measured tuning. Give both the same number of trials.
:::

:::warning "Not significant" read as "no effect"
A wide interval that includes 0 means that you do not know. Only a narrow interval around 0 speaks for "no important effect".
:::

:::warning An ablation without thinking about interactions
Removing one part shows its value in the company of the others. Alone, it may do something different.
:::

:::warning Calling a failed repetition proof of an error
It can also come from a missing setting or from your own bug. Check the baseline, ask the authors, and then report calmly.
:::

## Key points

:::key The claim
X makes Y better by Z, compared with B, under C. A missing letter is a question for the authors.
:::

:::key The comparison
The size of a gain depends on the care for the baseline. Look at the baseline first.
:::

:::key The repetition
One claim, all settings in a table, a prediction in advance, the baseline first, one change at a time, everything recorded.
:::

:::key The table
Paired runs, mean, spread, number of runs, and an ablation that names the part which does the work.
:::

:::key The text
Say exactly as much as the evidence allows. Limits belong in the paper, not in the memory of the authors.
:::

## Exam practice

**Short questions**

1. *What are the parts of a complete claim about a method?* (3 marks)

   **Model answer:** The method, the measure that improves, the size of the effect, the comparison, and the conditions such as data, budget and number of runs.

2. *Explain the difference between reproducing and replicating a result in the current words of the ACM.* (2 marks)

   **Model answer:** In both cases a different team works. Reproducing uses the code and data of the authors. Replicating uses a setup that the new team built itself.

3. *Four paired differences are 0.2, 0.6, 0.4 and 0.8. Calculate mean, standard deviation and standard error.* (3 marks)

   **Model answer:** The mean is 2.0 / 4 = 0.5. Squared distances: 0.09, 0.01, 0.01, 0.09, together 0.20. The standard deviation is √(0.20 / 3) = 0.26. The standard error is 0.26 / 2 = 0.13.

4. *Why does pairing runs by split make a comparison sharper?* (3 marks)

   **Model answer:** An easy or difficult split raises or lowers the results of both versions. In the difference of a pair, this shared part disappears. The differences therefore scatter less than the single results, and fewer runs are enough.

**Long questions**

5. *A paper reports: "Our network with modules A, B and C reaches 94.8%, the previous best method 93.9%." Only one run is given. Write a plan that shows whether the claim holds and which module matters.* (10 marks)

   **Model answer:** First, write the claim with its conditions: data, split, network size, training budget. Then repeat the baseline and check that about 93.9% comes out. Tune the learning rate for the baseline and for the new network on validation data with equally many trials. Run both with the same splits and seeds, if possible 20 to 30 times, at least 5. Report the mean difference with its interval and the probability of winning. For the ablation, train the full network without A, without B and without C, and the baseline with each module alone, in order to see interactions. Add a baseline that is widened to the same number of parameters, because more parameters could be the real cause. Say in advance which difference counts as important. Report all runs, the cost and the limits, such as the use of one dataset.

6. *Discuss the statement: "A result that was published and peer-reviewed does not need to be repeated."* (10 marks)

   **Model answer:** Reviewers read the text, but they seldom run the experiments. One attempt to rebuild 255 papers without the authors' code succeeded for 63.5%. Failures have several reasons: missing settings, unclear text, chance, errors by the authors or by the person who repeats. Surveys also found leakage in many fields, which made complex models look better than they were. Repetition finds such errors, measures how large an effect is in other hands, and shows under which conditions it holds. On the other hand, not everything can be repeated: some experiments cost too much, and time is limited. A sensible rule is to repeat a result when a decision depends on it, to begin with the smallest important claim, and to trust results more if independent teams found them in different settings. A single failed repetition is no proof of an error either and should be reported with its deviations.

## Sources

- [S1059] Nakkiran and others, "Optimal Regularization Can Mitigate Double Descent", 2021
- [S1065] Keshav, "How to Read a Paper", 2007
- [S1066] Pineau and others, "Improving Reproducibility in Machine Learning Research", 2020
- [S1067] Raff, "A Step Toward Quantifying Independently Reproducible Machine Learning Research", 2019
- [S1068] Lipton and Steinhardt, "Troubling Trends in Machine Learning Scholarship", 2018
- [S1069] Musgrave, Belongie and Lim, "A Metric Learning Reality Check", 2020
- [S1070] Bouthillier and others, "Accounting for Variance in Machine Learning Benchmarks", 2021
- [S1071] NeurIPS Paper Checklist
- [S1072] ACM, "Artifact Review and Badging", version 1.1, 2020
- [S1073] Kapoor and Narayanan, "Leakage and the Reproducibility Crisis in ML-based Science"
- [S1074] International Committee of Medical Journal Editors, "Defining the Role of Authors and Contributors"

The pictures of digits come from Alpaydin and Kaynak, 1998 [S9]. Links and notes are in `sources.md`. The graphs are made by `images/topic-5-graphs.py`.
