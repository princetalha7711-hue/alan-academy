# Evidence for ml-linear
Web calls: 10 (1 WebSearch, 9 WebFetch). WebFetch returns a small model's reading of a page, so page and section numbers below are as it reported them.

| Source | What it supports in the lesson | Where |
|---|---|---|
| Ma and Ng, CS229 Lecture Notes, Stanford, 23 August 2026. https://cs229.stanford.edu/main_notes.pdf | squared cost, update rule with a learning rate, batch and stochastic descent, SGD keeps moving near the minimum, one global optimum, normal equation XᵀXθ = Xᵀy, not invertible when columns are dependent | chapter 1, pp. 10 to 16, footnote 3 |
| Dive into Deep Learning, Linear Regression. https://d2l.ai/chapter_linear-regression/linear-regression.html | weights and bias, squared loss and its weakness to corrupted labels, analytic solution and lstsq, mini-batches, learning rate as a setting tuned on validation data | section 2.1 as numbered on the page. The tool showed no authors, so the lesson names none |
| scikit-learn 1.6, Linear Models. https://scikit-learn.org/1.6/modules/linear_model.html | least squares by SVD at cost n × p²; Huber: straight line for outliers; partial_fit for data that does not fit in memory; polynomial features are still linear in the weights | 1.1.1.2, 1.1.13, 1.1.16.4, 1.1.18 |
| scikit-learn 1.6, SGD. https://scikit-learn.org/1.6/modules/sgd.html | scale, fit the scaler on training rows only, shuffle, tol and max_iter, Huber formula as used in the lesson (½ error², then d × size − ½ d²), l2 penalty | warning box, 1.5.1, 1.5.2, 1.5.6 to 1.5.8 |
| James, Witten, Hastie, Tibshirani, Taylor, ISL with Python, 2023. https://www.statlearning.com/ | further reading only: authors, year, free download | home page; the book itself was not opened |
| Ruder, An overview of gradient descent optimization algorithms, arXiv 1609.04747, 2016, v2 2017 (preprint, first a blog post). https://arxiv.org/abs/1609.04747 and https://arxiv.org/pdf/1609.04747 | mini-batches of 50 to 256 are common; shuffle each epoch; section numbers in the reading advice | abstract page; PDF sections 2.3, 3, 6.1, 6.3 |

Checked by running code, not by a source: every number in the examples, explainers and charts; the limit of about 0.12 for the learning rate (2 / largest eigenvalue of the farm data = 0.1197); 41 × 41 = 1,681; column counts for degree 2 and 3; 100,000² × 8 bytes = 80 GB.
Not backed by a page: the `!real` boxes (possible uses, written as "can") and that trees find bends by themselves (standard knowledge, course lessons 10 to 12).
Checked with a small simulation: Huber loss does not protect against wrong feature values (3 of 80 homes recorded with 60 people pull the slope from 105 to 5.4).
