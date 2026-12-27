# Section 1: your first research papers

You have finished Modules 1 and 2. You know what a network is, how it learns and how to test it. That is enough to read a real paper. This page explains what a paper is and how to read one, and then guides you through two.

## What is a research paper?

A **research paper** is a report in which researchers say what they asked, what they did, what they found, and why others should believe it. It is written for other experts, so it is dense. Nobody expects a beginner to understand every line. Most experts do not read every line either.

Many papers are **peer-reviewed**: before a journal prints them, other experts read them and ask for changes. This finds many mistakes, but not all. A **preprint** is a paper that the authors put online before such a review. It can be very good, but nobody has checked it for a journal yet.

A paper is not the final truth. It is one piece of evidence. Good papers tell you how sure you may be.

## What each part is for

| Part | What it is for | Ask yourself |
|---|---|---|
| Title and authors | Topic, and who is responsible | What is it about, and who might gain from the result? |
| Abstract | The whole paper in one paragraph | What is the main claim? |
| Introduction | Why the question matters, and what was known before | What was missing? |
| Methods | What was done, with enough detail to repeat it | Which data? How was it split? |
| Results | What came out: numbers, tables and graphs | Which table carries the main claim? |
| Discussion | What the authors think it means, and its limits | Do the results really support this? |
| Conclusion | The message in a few sentences | Is it the same claim as in the abstract? |
| References | Earlier work that the paper builds on | Which one should I read next? |

Not every paper has all the parts, and names differ. Papers on deep learning often have a "Related work" part, and "Experiments" in place of "Methods" and "Results".

## In which order to read

Do not start at the first word and end at the last. S. Keshav, a computer scientist, suggests going through a paper up to three times, each time with another goal [S194]. Here is a version for you:

1. **First pass, about 10 minutes.** Title, abstract, introduction, the headings, and the conclusion. Skip everything else. Then say in one sentence what the paper claims. Decide whether to go on.
2. **Second pass, up to an hour.** Now the figures and tables, and the text around them. Look at the axes of each graph. Mark words that you do not know, but do not stop at each one. Skip the hard mathematics. Then explain the evidence to a friend.
3. **Third pass, only if you need it.** Go through the methods slowly, and ask at each step: would I have done the same? This can take a beginner several hours. For the papers below, two passes are enough.

:::key The most useful habit
After each pass, close the paper and write down the main claim in your own words. If you cannot do it, read the abstract again before you go on.
:::

---

## Paper 1: a network that looked at the wrong thing

**Title:** Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study

**Authors:** John R. Zech, Marcus A. Badgeley, Manway Liu, Anthony B. Costa, Joseph J. Titano and Eric Karl Oermann

**Year:** 2018, in the journal *PLOS Medicine* 15(11), e1002683. Peer-reviewed.

**Free and legal link:** https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764 (licence CC BY 4.0) [S6]

**Why we chose it.** You already met this study in Module 1, Topic 1. It asks the question of Module 2, Topic 5: does a network still work on data from another place? It needs hardly any mathematics, its parts have the classic order, and it has a short **author summary** in plain language. Start there if the abstract feels hard.

**Words to know first**

| Word | Meaning here |
|---|---|
| Radiograph | An X-ray picture |
| CNN | Convolutional neural network, a kind of network that is made for pictures. You will build one in Module 5. For now, read it as "the network" |
| Generalise | To work on new data, not only on the data used for training |
| Internal test | Test on new patients from the **same** hospitals as in training |
| External test | Test on patients from **other** hospitals |
| Tune set | Another name for validation data |
| Prevalence | The share of people who have the illness |
| Sensitivity | Of all the ill people, the share that is found |
| Specificity | Of all the healthy people, the share that is correctly called healthy |
| AUC | A score for how well the network puts ill cases above healthy ones. 0.5 is guessing, and 1.0 is perfect. Module 3 explains it |
| P value, "significant" | A small P value means that chance alone would rarely give such a difference. It does not say that the difference is large |
| Confounding | A hidden third thing makes two others look connected, such as the hospital here |

**Reading guide**

*First pass.* Read the title, the abstract and the author summary. Then read the last paragraph of the paper. The claim is in the title already: the performance is **variable**, which means that it changes from place to place.

*Second pass.* Go through the results with these steps:

1. **The data.** The pictures come from three hospital systems, **158,323** in all. Find Table 1, and compare the share of pneumonia: **34.2%** in one system (called MSH), but only about **1%** in the two others. Stop here and think. What could a lazy network learn from this?
2. **The split.** In the methods, look at how patients were divided into training, tune and test parts. Notice that it is **patients** who are divided, not pictures. One person can have several X-rays.
3. **The main result.** Look at Figure 1 and Table 2. Compare internal with external tests. In **3 of 5** comparisons, the external result was clearly worse. For example, a network trained on two systems together reached an AUC of **0.931** on new patients from these two, but **0.815** in a third.
4. **The surprise.** Another network had to name the hospital system from the X-ray alone. For one system, it was right for **22,050 of 22,062** pictures. Figure 2 shows which parts of the pictures it used. Look at the corners.
5. **The key comparison.** The authors also tried a "method" that never looks at the picture. It only knows which system the patient came from, and answers with the usual rate of pneumonia there. On the joint test data its AUC was **0.861**. This is the simple method that every project in Module 2 asks you for. Compare 0.931 with 0.861, and not with 0.5.
6. **The experiment.** The authors then changed the shares of pneumonia on purpose (Figure 3). The more the two systems differed, the better the **internal** result became. The external result did not follow.

*You may skip* the statistical methods and the details of the network's design.

**Questions to think about**

1. Why did the network look better when one hospital had many more ill patients than the other?
2. The external results were not worse in all five comparisons. How would you report this fairly in one sentence?
3. A small metal marker on the X-ray helped to give away the hospital. What could play this part in one of your own projects?
4. A company shows you an AUC of 0.93 for its hospital product. Which two questions do you ask, now that you have read this paper?
5. The authors could not publish all their data, because it belongs to patients. What does this mean for people who want to check the result?

---

## Paper 2: advice that textbooks leave out

**Title:** A Few Useful Things to Know About Machine Learning

**Author:** Pedro Domingos, University of Washington

**Year:** 2012, in *Communications of the ACM* 55(10), pages 78 to 87.

**Free and legal link:** https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf (the author's own page) [S193]

**Why we chose it.** This is a different kind of paper. It has no experiment of its own at its centre. It is a **review article**: an expert collects twelve lessons from years of practice. It shows that a paper can also give advice and opinions. Read it as a list, one lesson at a time. It is older than most of today's deep learning, so some parts call for a critical eye.

**Words to know first**

| Word | Meaning here |
|---|---|
| Learner | Any method that learns from data. Your training loop is one |
| Classifier | A model that chooses a class |
| Representation | The kind of model. For you: a network with certain layers |
| Evaluation | The score that says how good a model is. For you: the loss |
| Optimisation | The search for the best model. For you: gradient descent |
| Hypothesis space | All the models that a learner could end up with. For you: all possible weights |
| Bias and variance | Two reasons for errors. Bias here means always wrong in the same direction. Variance means a different result with each new sample of data. This bias is **not** the bias of a neuron |
| Ensemble | Several models that vote |
| Dimension | One input, one column of the data |

**Reading guide**

*First pass.* Read the introduction, the box with the key insights, all the headings and the conclusion. Many headings are full sentences, so together they tell you the content.

*Second pass.* Read these parts, in this order:

1. **Learning = representation + evaluation + optimisation.** Match each of the three with a topic in Modules 1 and 2. The four parts of learning in Module 1, Topic 1 say nearly the same. Which one is missing here?
2. **Generalisation is what counts.** This is the reason for your test data. Look for what the author says about using test data too early.
3. **Overfitting.** Look at the picture with the darts. Try to say in your own words how bias and variance differ. Skip the part on multiple testing if it is too hard.
4. **Feature engineering.** The author calls it the key to success. Compare this with Module 1, Topic 1, where a deep network finds its own features. The text was written in the year of AlexNet.
5. **Representable does not mean learnable.** This is the warning about the universal approximation theorem from Module 1, Topic 5, in other words. The example with parity asks whether the number of ones is odd or even. For two inputs, this is XOR.
6. **Correlation is not causation.** Think of the hospital in paper 1.

*You may skip* the part on theoretical guarantees, and the formulas and names of methods that you do not know, such as naive Bayes.

**Questions to think about**

1. Which of the twelve lessons did you already meet while you built your own network? Give one example from your projects.
2. The author says that more data often beats a cleverer method. Look again at the graph in Module 1, Topic 1 with 30 to 1,257 digits. Does it agree?
3. Which piece of advice would you change today, after what you know about deep networks?
4. A review article gives fewer measurements of its own than paper 1. How can you decide whether to trust its advice?

---

## Your reading note

Write half a page for each paper. It will help you to remember it, and it is a good entry for a portfolio.

1. The claim, in one sentence of your own
2. The strongest piece of evidence, with its number
3. One limit that the authors name, and one that you found yourself
4. One thing that you will do differently in your next project

## Sources

- [S6] Zech and others, 2018
- [S193] Domingos, 2012
- [S194] Keshav, "How to Read a Paper", 2007

Links and notes are in `sources.md`.
