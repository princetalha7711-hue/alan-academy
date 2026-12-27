# Council, Level 2 (lessons 6 to 10): university professor, then researcher

**Checked:** all five content.md and project.py files completely; the question banks read except the last few templates of each file. All 78 Python examples ran without an error, and I compared the main numbers with the text.

## Role 1: University professor. "Is it rigorous, complete and in the right order?"
**Score: 88/100. Open to students: YES, after the two MUST fixes (both small).**

**Strongest points**
1. Methods are built by hand and checked against scikit-learn: ridge, lasso coordinate descent, multinomial naive Bayes, the sub-gradient SVM, the RBF score, the tree.
2. Assumptions and limits are stated: the bias-variance sum is verified by simulation, the CV standard error is called "only a rough guide", Cover-Hart is given with its conditions.
3. The order is right. Capacity, cross-validation and the one-standard-error rule come first and are reused in k-NN, SVM and trees.

**Problems**

1. **MUST. ml-svm, "why": the example does not prove its claim.**
   - Quote: "The third rule has the widest gap... A rule with much empty space on both sides survives small differences". The first quiz marks the space as the reason.
   - Why: rules 1 and 2 use one sensor, rule 3 uses two. The best possible error for this data is 2.3% with echo alone, 3.6% with weight alone and 0.4% with both. These are exactly the printed results. The third rule wins because it has more information, not because of its margin.
   - Change: let all three rules use both sensors and differ only in direction. I ran this on the same data; all three make 0 errors on the 20 bottles:

   | Direction | Gap | Error on 4,000 new |
   |---|---|---|
   | −10° | 1.24 | 5.1% |
   | 80° | 2.04 | 1.7% |
   | 40° | 2.61 | 0.3% |

   Adapt the story and quiz to match.

2. **MUST. ml-tree, "prune": a false statement about the test set.**
   - Quote: "The test data was used **once**, at the end."
   - Why: the same 300 loans (same seed, same split) were already scored for 18 depths in the figure and for four settings in the pre-pruning table. This breaks the course's own rule while claiming to follow it.
   - Change: call those rows "validation" in the figure and table, and hold out a new test part for the alpha example. Minimum fix: "Alpha was chosen without the test data. These loans were shown earlier; in real work, keep them closed until now."

3. **COULD. ml-svm, "kernel".** Quote: "An SVM can be solved in a second, equivalent form, called the *dual*." The link from w · x + b to "weight × label × similarity" is missing. Add one sentence: the best w is always a sum of weight × label × x over the support vectors, so w · x needs only dot products.

4. **COULD. ml-bayes, "text" or "gauss".** The lesson never says that multinomial and Bernoulli naive Bayes are linear classifiers in log space. Say that the score has the same form as in lesson 3.

5. **COULD. ml-bayes, "gauss".** Linear discriminant analysis is absent here and I did not find it in the course plan. Two sentences are enough: bell curves with a shared covariance give LDA, which handles related columns.

6. **COULD. ml-fit, "bias".** The formula should state its conditions: y = f(x) + noise, with noise of mean 0 that is independent of the training set.

## Role 2: Researcher. "Is it current, and are the papers well chosen?"
**Score: 82/100. Open to students: YES.**

**Strongest points**
1. Every paper belongs to its lesson's hardest idea: Ng and Jordan explains the naive Bayes chart, Strobl the parcel number, Beyer the distance table.
2. The reading guides are excellent: three words first, where to start, what to leave out.
3. Practice is current: embeddings, approximate search measured by recall, `probability=True` flagged as deprecated, permutation importance.

**Problems** (publication details below are from memory; check them before use)

1. **COULD, most important. All five papers date from 1995 to 2019.** In ml-fit, add one line after Belkin: Curth, Jeffares and van der Schaar, *A U-turn on Double Descent* (NeurIPS 2023), which argues that the second fall in non-neural models depends on how model size is counted.

2. **COULD. ml-fit, "cv".** Quote: "This is only a rough guide, because the folds share most of their training rows." Correct, but unsourced. Cite Bengio and Grandvalet (2004), who show that no unbiased estimate of the k-fold variance exists, or Bates, Hastie and Tibshirani, *Cross-validation: what does it estimate and how well does it do it?*

3. **COULD. ml-knn, "work".** Only cell search (IVF) is taught. Graph search (HNSW) is very common in vector databases. Add one sentence and the Malkov and Yashunin paper.

4. **COULD. ml-knn and ml-svm, reading sections.** ml-fit and ml-tree say their paper is "free to read"; the Beyer and Cortes-Vapnik entries link to the publisher and say nothing about access. I could not test this offline. Check both without a login; if closed, link an author's copy or say so.

5. **COULD. ml-tree, sources.** The origin of the method is missing: Breiman, Friedman, Olshen and Stone, *Classification and Regression Trees* (1984).

6. **COULD. ml-svm, sources.** It links scikit-learn "stable" while the other lessons pin 1.6. Pin a version, with a 1.9 link for the deprecation note.
