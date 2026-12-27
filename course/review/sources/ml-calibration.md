# Evidence for ml-calibration
Web calls: 10 (2 WebSearch, 8 WebFetch, one page read in two parts, so 7 different pages). WebFetch returns a small model's reading of a page, mostly a stored copy, so sections below are as it reported them.

| Source | What it supports in the lesson | Where |
|---|---|---|
| scikit-learn 1.6 user guide, Probability calibration. https://scikit-learn.org/1.6/modules/calibration.html | meaning of calibration; curves; habits of logistic regression, naive Bayes, forests, SVM; calibrate on data not used in training; `ensemble`/`cv`, `FrozenEstimator`; sigmoid for few rows, isotonic for about 1,000 or more; isotonic ties can change AUC; a lower Brier score is not always better calibration | 1.16, 1.16.1 to 1.16.3 |
| scikit-learn 1.6 user guide, Metrics and scoring. https://scikit-learn.org/1.6/modules/model_evaluation.html | Brier score formula and range, its split into calibration and refinement; pinball loss formula | 3.4.4.18, 3.4.6.10 |
| scikit-learn 1.6 example, Prediction Intervals for Gradient Boosting Regression. https://scikit-learn.org/1.6/auto_examples/ensemble/plot_gradient_boosting_quantile.html | 90% interval from two quantile models: 0.900 on training data, 0.868 on test data | text and tables |
| Tibshirani, Conformal Prediction, lecture notes, UC Berkeley, Spring 2024. https://www.stat.berkeley.edu/~ryantibs/statlearn-s24/lectures/conformal.pdf | split method, position (n + 1)(1 − miss rate) rounded up, guarantee, exchangeability, coverage of one calibration set varies (Beta distribution), corrected quantile models | 1.2, 2, 2.3, 4.2 |
| Angelopoulos and Bates, A Gentle Introduction to Conformal Prediction, arXiv 2107.07511v6 (preprint). https://arxiv.org/html/2107.07511v6 | same rule, coverage on average, score for corrected quantile models. Only the first part of the page was read | 1, 1.1, 2.2 |
| Van Calster et al., BMC Medicine 17:230, 2019 (journal article, CC BY). https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996 | good AUC with wrong risks; slope below 1 means too extreme; expected against observed; slope and intercept better than a curve for small data; updating a model | main text, Figure 1, Table 1 |
| Guo et al., On Calibration of Modern Neural Networks, ICML 2017. https://arxiv.org/abs/1706.04599 | opened (summary page only) and then not used in the lesson | abstract |

Checked by running code: every number in examples, explainers and charts; Newton's method agrees with scikit-learn; the project's staircase agrees with `IsotonicRegression` at the training points on 40 random data sets; that scikit-learn 1.6 puts its sigmoid on the raw probability was read in the installed source file `calibration.py`.
Not backed by a page: "a few hundred" calibration rows as a sensible minimum (from the simulation in the lesson); the ± 2 standard error rule for a bin is a normal approximation; the ECE traps are shown by simulation; the `!real` boxes are possible uses, written as "can".
