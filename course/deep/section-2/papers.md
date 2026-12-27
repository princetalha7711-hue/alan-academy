# Section 2: two papers that change how you read results

You have finished Modules 3 and 4. You can train a network in PyTorch, measure it, and keep it from memorising. The two papers here belong to these modules, one to each. Both are clear, free to read, and still used today.

You know the parts of a paper and the three passes from the page for Section 1. Now one more step: read as a **critic**. A critic is not unkind. A critic asks, at each claim, "which experiment shows this, and what else could explain it?"

:::key What is new in this section
For each paper, choose the one figure or table that carries the main claim. Cover the text, and explain the figure aloud. If you can do this, you have understood the paper.
:::

---

## Paper 1: when a good-looking curve misleads

**Title:** The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets

**Authors:** Takaya Saito and Marc Rehmsmeier

**Year:** 2015, in the journal *PLOS ONE* 10(3), e0118432. Peer-reviewed.

**Free and legal link:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432 (licence CC BY 4.0) [S371]

**Why we chose it.** Module 3, Topic 6 told you to look at the precision-recall curve when positives are rare. This is where the advice is worked out. The paper needs no more mathematics than TP, FP, FN and TN. It also shows three ways to support one claim: a simulation, a survey of other papers, and a second look at an old study.

**Words to know first**

| Word | Meaning here |
|---|---|
| Binary classifier | A model that answers yes or no |
| Imbalanced | One class is much more common than the other |
| PRC | Short for precision-recall curve |
| Threshold-free, or model-wide, measure | A measure for all thresholds together, such as the AUC |
| Early retrieval | How good the results are among the cases with the highest scores |
| Simulation | An experiment with made-up data, in which the truth is known |
| Baseline | What a guessing model reaches. In the PRC it is the share of positives |
| SVM | Support vector machine, an older kind of classifier. For this paper you only need to know that it gives scores |
| miRNA | Micro-RNA, a very short piece of genetic material. The paper uses the search for it as its real example |
| CROC, cost curve | Two other kinds of graph. You may skip them |

**Reading guide**

*First pass.* Read the title, the abstract and the conclusion. Then look at Figure 5. Say in one sentence which of its graphs change when negatives become more common.

*Second pass.* Follow the four parts:

1. **The idea.** Read the text on the baseline of the PRC. Work out the baseline yourself for 1 positive and 10 negatives, and compare it with the value of 0.09 in the text.
2. **The simulation.** There are two samples: 1,000 positives with **1,000** negatives, and 1,000 positives with **10,000** negatives. The scores are drawn from the same sources, so the model is equally good in both. At one point of the "poor early retrieval" case, 500 positives are found in both samples, with 160 false alarms in the first and 1,600 in the second. Work out both precisions before you read on. You should get about 0.76 and 0.24.
3. **The survey.** The authors looked at published studies that used a certain method on large, imbalanced data. Of the 33 studies left at the end, **22** used an ROC plot and only **4** a precision-recall plot. Ask what this shows, and what it does not.
4. **The second look.** Figure 7 is the most important one. Five programs are compared again on two test sets. The second set has 111 positives and 13,444 negatives, so its baseline lies below 1%. Compare the two kinds of curve for this set. In the ROC plot one program looks like a clear winner. In the other plot, its precision is very low.

*You may skip* the comparison of software tools, the details of the CROC curve, and the way in which curves are drawn between two points.

**Questions to think about**

1. Both samples in the simulation come from an equally good model. Why does precision change, and why does the false positive rate not?
2. The title says "more informative". Is there a question for which you would still prefer the ROC curve? Think of comparing two hospitals with different shares of ill people.
3. The survey covers one method in one field, up to 2013. How far would you carry its result over to deep learning today?
4. In the project on sepsis, survivors are 93% of the patients. What does the PRC look like if you call *them* positive? What would the authors say?
5. The scores in the simulation are made up. Which part of the paper protects the claim against the answer "this happens only in simulations"?

---

## Paper 2: a network that must work with a different team each day

**Title:** Dropout: A Simple Way to Prevent Neural Networks from Overfitting

**Authors:** Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov

**Year:** 2014, in the *Journal of Machine Learning Research* 15, pages 1929 to 1958. Peer-reviewed.

**Free and legal link:** https://jmlr.org/papers/v15/srivastava14a.html [S413]. The PDF is one click away [S391].

**Why we chose it.** You have used dropout since Module 3. Here its inventors explain where the idea came from, test it on many kinds of data, and say what it costs. The paper is long, but it is built from short parts, and you need only about half of them. It is also a good model of how to test **one** idea from many sides.

:::warning The letter p has another meaning here
In this paper, *p* is the probability that a neuron is **kept**. In PyTorch and in your lessons, `p` is the probability that it is switched **off**. So "p = 0.8" in the paper is `nn.Dropout(0.2)` for you. Write this on your copy before you start.
:::

**Words to know first**

| Word | Meaning here |
|---|---|
| Unit | A neuron |
| Thinned network | What is left of a network after some units were dropped |
| Co-adaptation | Units that work only together, because each corrects the mistakes of the others |
| Model combination, model averaging | Letting several networks answer and taking the mean |
| Weight scaling | The paper makes the weights smaller at test time. PyTorch makes the outputs larger during training. On average the two give the same |
| Max-norm | A rule that limits how long the vector of weights of one unit may become |
| MNIST, SVHN, CIFAR, TIMIT | Public datasets: handwritten digits, house numbers, small photos, and speech |
| Bayesian neural network | A method that averages over many possible weights. Slow, but strong on small data |
| RBM, DBN, DBM | Older kinds of networks that are trained in another way. You may skip them |

**Reading guide**

*First pass.* Read the abstract, the introduction and the conclusion, and look at Figure 1. The conclusion names a price. Find it: training usually takes **two to three times** longer.

*Second pass.* Read these parts, in this order:

1. **Section 2, Motivation.** The authors take their idea from biology, and add a comparison with conspiracies: ten small ones are harder to break than one large one. Decide for yourself whether this is evidence, or only a way to explain.
2. **Section 4, the model.** Follow Figure 2, and find the place where training and test differ. Compare it with the formula in Module 4, Topic 2.
3. **Section 6.1.1, MNIST.** The table lists test errors in percent. A standard network makes **1.60%** errors. With dropout and ReLU it is **1.25%**. But the standard network uses sigmoid units, so two things have changed here. The table also has a row for dropout with sigmoid units: 1.35%. With max-norm added to dropout and ReLU the error is **1.06%** or less, depending on the size. The test set has 10,000 digits. Turn these percentages into numbers of digits. Then ask whether the difference is large.
4. **Section 6.5, comparison with other regularisers.** This is the fair comparison that Module 4, Topic 6 asks for. Weight decay (called L2) gives 1.62%, dropout with L2 gives 1.25%, and dropout with max-norm 1.05%.
5. **Sections 7.3 and 7.4.** Two graphs that every user of dropout should know. In the first, the error is nearly flat for *p* between 0.4 and 0.8. In the second, dropout brings **no** gain with only 100 or 500 examples, more gain with a few thousand, and less again when there is very much data.
6. **Appendix A.** Practical advice on the size of the network, the learning rate and *p*. It is the part that most people come back to.

*You may skip* Section 5.2, the parts on RBMs (Section 8), Section 9, and the proofs in between.

**Questions to think about**

1. The authors compare dropout with the average of very many networks. Which figure or experiment supports this comparison?
2. Dropout did not help with 100 or 500 examples. Our lesson used 300 examples with wrong labels, and there it did help. Which differences between the two experiments could explain this?
3. The paper advises a larger network and a higher learning rate with dropout. What happens to the fairness of a comparison if you change these for one version only?
4. A result falls from 1.60% to 1.25%. What would you want to know about the seeds before you believe a difference of this size?
5. The paper is from 2014. Batch normalisation came a year later. Which experiment would you plan to find out whether dropout still helps in a network with normalisation layers?

---

## Your reading note

Write half a page for each paper, as in Section 1, and add two lines:

1. The claim, in one sentence of your own
2. The figure or table that carries it, and what its axes or columns are
3. One limit that the authors name, and one that you found yourself
4. **New:** another explanation for the main result, and the experiment that could rule it out
5. **New:** one line of your own project code that you will change because of this paper

## Sources

- [S371] Saito and Rehmsmeier, 2015
- [S391] Srivastava and others, 2014, the full text as a PDF
- [S413] Srivastava and others, 2014, the page of the journal

Links and notes are in `sources.md`.
