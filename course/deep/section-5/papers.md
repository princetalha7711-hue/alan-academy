# Section 5: two papers, and one that checks the other

Modules 9 and 10 are over. You can train with short number formats and split a model over devices, shrink a model and measure what the shrinking costs, serve it and watch it, say how sure it is, explain and audit it, learn without labels, pass messages on a graph, fit a scaling law, and read a paper as a reviewer.

The two papers here belong to the two halves of the section. The first is the paper behind Module 9, Topic 4: the one that made temperature scaling the standard repair for overconfident networks. The second is unusual for a reading list, and that is the point of this section: it is a **replication attempt**, a paper whose whole content is the careful re-measurement of a famous result that you met in Module 10, Topic 3.

In Section 1 you learned the three passes of reading. In Section 2 you read as a critic. In Section 4 you read as somebody who would have to rebuild the work. Now add the last habit.

:::key What is new in this section
Read a paper **together with its challenge**. For the first paper, write down what you would have to measure to disagree with it, and then check whether the paper already measured it. For the second, read the original and the replication side by side and decide, from the evidence in front of you, which parts of the original survive. A field moves by exactly this kind of reading, and nothing else in the course has prepared you for it as directly as Topic 5 of Module 10.
:::

Both papers are on arXiv. The calibration paper carries arXiv's own distribution licence, so read it online or download it from arXiv and do not republish it [S993]. The replication paper is published under **CC BY 4.0**, so you may share and quote it with attribution [S995].

---

## Paper 1: one number repairs a modern network

**Title:** On Calibration of Modern Neural Networks

**Authors:** Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Q. Weinberger, Cornell University. The first three are marked as equal contributors.

**Year:** 2017, at ICML. Version 1 was submitted on 14 June 2017 and version 2, the one to read, on 3 August 2017 [S993].

**Free and legal link:** https://arxiv.org/abs/1706.04599 [S993]

**Why we chose it.** Module 9, Topic 4 is built on this paper: perfect calibration, the reliability diagram, the expected calibration error, and temperature scaling, which you implemented in nine lines. The paper is also a model of a well-limited claim. It reports that depth, width, weight decay and batch normalisation go together with worse calibration, and then writes in plain words that it **cannot claim causality** [S994]. Watch how a careful author separates a measurement from an explanation; that distinction is the whole of Module 10, Topic 5.

**Words to know first**

| Word | Meaning here |
|---|---|
| Confidence | The probability the network gives to its own answer |
| Reliability diagram | Accuracy drawn against confidence, in bins |
| ECE, MCE | The average and the largest gap between accuracy and confidence over the bins |
| NLL | Negative log likelihood, the same thing as cross-entropy |
| Logits | The scores before the softmax |
| Temperature scaling | Dividing all logits by one learned positive number |
| Platt scaling | The older two-parameter version for two classes, of which temperature scaling is a special case |
| Vector and matrix scaling | Richer versions with one number per class, or a whole matrix |
| Histogram binning, isotonic regression, BBQ | Three methods that learn a stepwise or monotone map from confidence to probability |
| Stochastic depth (SD) | A training trick that drops whole residual blocks; it appears in several of the model names |
| DAN, TreeLSTM | The two text models used, so that the results are not only about pictures |

**Reading guide**

*First pass.* Read the abstract, the introduction and the conclusion, then look at Figure 1: confidence histograms above, reliability diagrams below, a small LeNet beside a 110-layer ResNet on CIFAR-100 [S994]. Write down in one sentence what changed between 2005 and the time of writing. Then write the paper's claim in the pattern of Module 10, Topic 5: method, measure, size of the effect, comparison, conditions.

*Second pass.* Read in this order:

1. **The definitions.** Perfect calibration, the reliability diagram, ECE, MCE and NLL. Note the sentence that a reliability diagram does **not** show how many examples are in each bin [S994], and connect it with what you measured in Topic 4: a perfectly calibrated model can show an ECE above 0 on a small test set.
2. **The observations.** Figure 2 shows ECE and error against depth, width, batch normalisation and weight decay. Read the four short arguments, and then find the sentence about causality. Decide for yourself which of the four could be tested by an experiment that the paper did not run.
3. **Figure 3, the most interesting picture in the paper.** Test error and cross-entropy over training, after the learning rate is lowered: the error keeps improving while the cross-entropy gets worse. The authors call this overfitting to the likelihood. Ask what this means for early stopping, which Module 4, Topic 2 chose on a loss.
4. **The methods and Table 1.** The uncalibrated network beside the calibration methods, on several image and text collections and several networks, with ECE at 15 bins. The numbers you met in the lesson are here: **16.53%** to **1.26%** for ResNet-110 on CIFAR-100, and 5.48% to 1.86% for ResNet-152 on ImageNet [S994]. Look for the rows where temperature scaling is **not** the best or not an improvement: isotonic regression wins on the two sentiment collections, and on Reuters temperature scaling makes the ECE very slightly worse [S994]. A paper that shows its own exceptions is easier to trust.
5. **The supplementary tables.** Table S2 shows the test error, which temperature scaling leaves unchanged, as it must. Table S3 shows the cross-entropy. Matrix scaling fails badly on CIFAR-100 and ImageNet [S994]. Ask yourself why the richest method is the worst one, and whether the answer is in the paper or in Module 4.

*You may skip* the related-work section and the derivation in the supplement on first reading.

**Questions to think about**

1. The paper measures calibration on data from the same source as the training data. Module 9, Topic 4 showed that temperature chosen on such data loses much of its advantage once the data change. Is that a contradiction of this paper, or a measurement of something outside its conditions?
2. Write down the experiment that would turn "batch normalisation goes together with worse calibration" into a claim about cause. Which parts of it could you run on your own computer this week?
3. ECE is an average over bins, and a model that ignores its input can have an ECE near 0. Cross-entropy is a proper scoring rule, and Table S3 reports it. Does that table rank the methods in the same order as Table 1?
4. Figure 3 shows the cross-entropy getting worse while the error improves. If you had to choose a stopping epoch for a clinical model from these two curves, which would you use, and what would you lose?
5. If you had to repeat Table 1 for one row, which five numbers would you need that the paper gives, and which would you have to guess?

---

## Paper 2: the paper that checked the famous one

**Title:** Chinchilla Scaling: A replication attempt

**Authors:** Tamay Besiroglu, Ege Erdil, Matthew Barnett and Josh You, of Epoch AI.

**Year:** 2024. Version 1 was submitted on 15 April 2024 and version 2 on 15 May 2024 [S995].

**Free and legal link:** https://arxiv.org/abs/2404.10102, under CC BY 4.0 [S995]

**Read it together with:** Hoffmann and others, "Training Compute-Optimal Large Language Models", https://arxiv.org/abs/2203.15556, the paper behind the "20 tokens for each parameter" rule in Module 10, Topic 3 [S1021].

**Why we chose it.** You already know the result: at a fixed training budget, model size and training data should grow at about the same rate. You also know, from the lesson, that one of the three ways the original paper reached that conclusion did not agree with the other two. This paper is where that is shown, and it is short, concrete and completely within your reach. It does what Topic 5 asks of a repetition: it names one claim, rebuilds the fit, states what it did differently, gives intervals, and says where its own evidence is weak. It is also a rare chance to see how a correction is written politely.

**Words to know first**

| Word | Meaning here |
|---|---|
| Approach 1, 2, 3 | The three ways the original paper estimated the best split of a budget: minima of training curves, profiles at fixed compute, and a parametric fit |
| Parametric loss function | The form L(N, D) = E + A/N^α + B/D^β from Topic 3 |
| a and b | The exponents in N ∝ C^a and D ∝ C^b; equal growth means a ≈ b ≈ 0.5 |
| Huber loss | A loss that behaves like a squared error near zero and like an absolute error far away, used to fit the curve |
| L-BFGS, BFGS | Optimisers for small fitting problems, not for networks |
| Bootstrap | Refitting on resampled points, many times, to get a spread for each parameter |
| Goodness of fit, residual | How well a fit matches the data, and what is left over at each point |
| Likelihood-ratio test, χ² test | Two tests that compare how well two sets of parameters explain the same data |
| Digitising a figure | Reading data points out of a published picture, here from positions and colours |
| Tokens per parameter | The practical form of the advice: D / N at the best point |

**Reading guide**

*First pass.* Read the abstract and the discussion, and look at the table of parameters. The whole paper hangs on one comparison, and you can see it in a minute: the original fit and the new fit of the same five numbers [S995].

*Second pass.* Read in this order:

1. **How the data were obtained.** The authors had no access to the original runs, so they read **240** points out of a figure: positions for size and compute, and colours for the loss, with a precision of about 0.01 on a logarithmic colour bar. Five points with very low tokens-per-parameter ratios are left out of the main fit, and the appendix repeats everything with them [S995]. Before you read any result, decide how much you believe a data set made this way, and note that the paper itself says the conclusions hold "if our data reconstruction is correct" [S995].
2. **The two fits side by side.** The original gives A = 406.4, B = 410.7, E = 1.6934, α = 0.3392, β = 0.2849 and a = 0.454; this paper gives A = 482.0, B = 2085.4, E = 1.8172, α = 0.3478, β = 0.3658 and a = 0.5126, each with a standard error from 4,000 bootstrap resamples [S995]. Only E and β differ in a way the test calls significant. Work out for yourself what a change of β from 0.28 to 0.37 does to the advice.
3. **Why the original fit missed.** Two causes are separated. The rounded value 0.28 in place of 0.2849 adds a bias of about 13% at 10¹¹ tokens, which explains most of the pattern in the residuals; and even with unrounded values the original fit is clearly worse in likelihood [S995]. The authors report that a lead author of the original confirmed the reason: the Huber losses were **averaged** over points instead of summed, which made the optimiser stop too early [S995]. Note where that information comes from: a public thread, not a formal exchange [S995]. Ask whether you would cite such a source, and how you would label it.
4. **The intervals.** The original reports a between 0.454 and 0.455. This paper's spread is about fifty times wider, and it argues that so narrow an interval would need roughly **600,000** runs, against the "over 400" that the original describes [S995]. Check the size of that number yourself: an interval shrinks with the square root of the number of runs, and √(600,000 / 240) = 50. This is an argument about plausibility and not a measurement, so read it carefully.
5. **What it means in the end.** The original fit implies about 70 tokens for each parameter; the new fit implies about 20, which is what the Chinchilla model itself was trained with [S995]. So the headline advice survives and one table of numbers does not. Compare this with the original paper's own exponents, a = 0.50, 0.49 and 0.46 for its three approaches [S1021], and decide what you would now write in a report that cites "the Chinchilla law".

*You may skip* Appendix A.2 on the likelihood-ratio construction on first reading.

:::warning Read the original's limits too
Before you judge the replication, read two sentences of the original: that Chinchilla was not trained more than once, and that there are only two comparable large runs to compare, Chinchilla and Gopher [S1021]. Much of what both papers argue about rests on fits, not on repeated large experiments. That is a fact about the field, not a fault of either paper.
:::

**Questions to think about**

1. The replication fits points read out of a picture. Name two ways this could create the exact difference it reports, and the check in the paper that speaks against each.
2. The original paper gives three approaches and they now agree. Does that make the parametric form right, or only the fitted numbers better? What evidence would separate those two?
3. The authors say a narrow interval is implausible because of the number of runs it would need. Turn that into the language of Module 10, Topic 5: what is being tested, and what would convince you that the interval was honest after all?
4. Module 10, Topic 3 explained why Kaplan and others reached a different rule, and the original paper names a fixed schedule and mostly small models as the causes [S1021]. Write the one experiment that would show, on your own small runs, how much a shared schedule alone can move an exponent.
5. If you had read only the original paper and had to spend a budget, which of its numbers would you have used, and what in your report would have had to change after reading this one?

---

## Your reading note

Write half a page for each paper, as in the earlier sections, with these lines:

1. The claim, in one sentence of your own, with all five of its parts.
2. The figure, table or fit that carries it.
3. One limit that the authors state, and one that you found yourself.
4. Another explanation for the main result, and the experiment that would rule it out.
5. The shortest list of numbers that would let you repeat the main measurement, and which of them the paper does not give.
6. **New:** for the pair of papers in Part 2, one sentence that a careful report may now write about the Chinchilla rule, and one sentence that it may not.

## Sources

- [S993] Guo, Pleiss, Sun and Weinberger, "On Calibration of Modern Neural Networks", arXiv page with authors, dates and licence
- [S994] The same paper, read for this reading guide: sections, figures, tables and the sentence about causality
- [S995] Besiroglu, Erdil, Barnett and You, "Chinchilla Scaling: A replication attempt", arXiv page and PDF
- [S951] Guo and others, 2017, as read for Module 9, Topic 4
- [S1021] Hoffmann and others, "Training Compute-Optimal Large Language Models", as read for Module 10, Topic 3
- [S1022] Besiroglu and others, 2024, as read for Module 10, Topic 3

Links and notes are in `sources.md`.
