# Council vote, ML Level 4 (lessons 16 to 20)

Read: all five content.md files and the project briefs; question templates skimmed. I ran all 79 example programs: no errors, and the outputs I compared match the text. I looked terms up in lessons 1 to 15. I did not view the charts.

## Role 1: beginner who has just finished lessons 1 to 15

**Score: 81/100. Open to students: YES, once the two MUST items are fixed.**

**Where I first got lost:** ml-kmeans, "Are the groups real?", page 1: "A normal distribution with the same covariance (Data Science lesson 9) does this."

**Words never explained (lessons 1 to 20):** covariance, inverse of a matrix, p-value, manifold. PCA is only sketched.

**Strongest points**
1. The small-number explainers. Six addresses, eight bikes and five pressures can be checked with a pencil before any code appears.
2. Words with two meanings are flagged: "noise", "component", "bias", "stability".
3. Methods built by hand are checked against scikit-learn, so I can trust my understanding.

**Problems**
- **MUST. ml-kmeans, real; ml-cluster, mixture; ml-anomaly, model.** "covariance matrix (Data Science lesson 9)". The course plan says Data Science only "helps", so a student may not have done it. Lessons 1 to 15 never use the word. ml-cluster gives no pointer at all, and ml-anomaly adds "C⁻¹ is its inverse" and a coding exam task on it. Change: add a `!def Covariance matrix` in ml-kmeans with a 2 × 2 example, and repeat one sentence in the other two lessons. In ml-anomaly add: "the inverse undoes the stretching that C describes; NumPy calculates it".
- **MUST. ml-kmeans, work; ml-maps, read.** "proudly reports tiny p-values (Data Science lesson 7)". Lessons 1 to 15 never explain a p-value, and ml-maps has no pointer. The key warning, a quick question and a model answer depend on it. Change: add "p-value: how often chance alone would give a difference at least this large".
- **COULD. ml-maps, need; ml-anomaly, model.** "Data Science lesson 9 teaches it in detail." PCA is the baseline of one lesson and a detector in the other. Change: add a `!def PCA` and a three-row example of "component" and "variance kept".
- **COULD. ml-cluster, varied, page 3.** "Go through the tree from the top", then "applied from the bottom of the tree to the top". Two directions, lambda and stability arrive on one page. Change: number the steps: build the tree, remove small pieces from the top, choose groups from the bottom.
- **COULD. ml-maps, tsne, last page.** The 39-line program mixes the width search, the cost and momentum. Change: split it into three runnable parts, or mark it "optional: read the three comments first".
- **COULD. ml-recommend, why.** The first program uses `dirichlet`, `gumbel` and `put_along_axis`. The note "You do not need the lines that invent the customers" comes after it. Change: move the note above the code.
- **COULD. ml-recommend, real.** "Watch it with **coverage**". In lesson 15, coverage is the share of real values inside an interval. Change: add one sentence on the second meaning, as was done for "bias".
- **COULD. ml-maps, umap.** "manifold" is left unexplained. Change: "manifold: a curved surface inside a space with more dimensions".

## Role 2: career changer from a non-technical job

**Score: 85/100. Open to students: YES.**

**Strongest points**
1. Lessons open with a work problem, often with a wrong answer that looks right: tidy groups in random numbers, twelve worn pumps that look normal.
2. Results become decisions: depot rent against driving cost, 288 false alarms a day, "ten cases a day" as a budget.
3. Fair treatment of people is part of the method. Night workers are 5% of customers but get 49% of the alarms, and four known loans single out 74% of readers.

**Problems** (no MUST: nothing here stopped or misled me)
- **COULD, most important. ml-kmeans, work.** "Data Science lesson 15 showed how to give a group a profile, a name and an action." That course is optional, and no example here prints the groups in real units with a name. Change: add a short table for the energy company: group, size, mean evening and night use, name, letter.
- **COULD. ml-maps, whole lesson.** It explains well what a map cannot prove, but I never see one that helped. I ask: why learn this? Change: add one short case where a map raised a question and the original columns confirmed it, for example the two devices, found and corrected.
- **COULD. ml-maps, tsne.** Four pages on bell curves, the long tail and KL come before the advice on use. Change: open with "To use maps at work you need perplexity and the three reading rules. The rest explains why."
- **COULD. ml-recommend, rank.** NDCG is calculated well, but "difference of 0.170" has no meaning for a manager. Change: place it beside the first program's result: 80% of customers get a hit, against 46%.
- **COULD. All five, study time.** "About 3 to 5 hours with practice" covers about 11,000 words, some 15 programs, drills, two exams and a project. That looks short for someone new to code. Change: give reading time and practice time separately.

**Where the roles disagree:** the beginner is stopped by words borrowed from an optional course. The career changer can follow the reasons without them, but misses the final step from groups to a page for a manager.
