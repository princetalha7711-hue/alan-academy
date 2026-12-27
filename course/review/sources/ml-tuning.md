# Evidence for ml-tuning (Machine Learning lesson 13)
Web calls: 8 (all WebFetch), 2026-12-27. WebFetch returns a small model's reading of a page, here from stored copies; section numbers are as it reported them.
All data and cases in the lesson are invented and computed by code. "A bank can ..." boxes are illustrations, not reports.

| Source opened | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://scikit-learn.org/1.6/modules/grid_search.html | 3.2.2 | budget chosen independently of the number of settings; settings without effect do not lower efficiency; loguniform is the continuous version of a log-spaced grid | `space`, `search` |
| same | 3.2.3 | successive halving, formulas for candidates and resources, factor 3 usually works well, resource is rows or a parameter, estimators are experimental and need a special import | `smart` |
| same | 3.2.4 | evaluate on held-out data; step__setting names | `space`, `nested` |
| https://scikit-learn.org/1.6/auto_examples/model_selection/plot_grid_search_stats.html | whole example | Nadeau and Bengio's corrected t: variance × (1/(kr) + n_test/n_train), kr − 1 degrees of freedom; scores are not independent; region of practical equivalence | `compare`, corrected interval, margin |
| https://scikit-learn.org/1.6/auto_examples/model_selection/plot_nested_cross_validation_iris.html | whole example | non-nested score is optimistic; inner loop chooses, outer loop estimates; effect depends on data size and model stability | `nested` |
| https://scikit-learn.org/1.6/common_pitfalls.html | 10.3 | whole-number seeds for splitters so that models meet the same folds; let the model's seed vary for robust results | `compare`, seeds |
| https://jmlr.org/papers/v13/bergstra12a.html (Bergstra, Bengio, JMLR 13, 281-305, 2012) | abstract page only | random search as good or better in a small part of the time for neural networks; only a few settings matter for most data sets, and they differ; random search as baseline | `search`, recommended paper |
| https://jmlr.org/papers/v11/cawley10a.html (Cawley, Talbot, JMLR 11, 2079-2107, 2010) | abstract page only | over-fitting the selection criterion; the effect can be as large as differences between algorithms | source list, `nested` |
| https://distill.pub/2020/bayesian-optimization/ (Agnihotri, Batra, 2020) | whole article | surrogate, acquisition function, exploration and exploitation, the loop, expected improvement, suited to expensive evaluations, non-smooth functions are difficult | `smart` |
| https://arxiv.org/abs/1502.07943 (Jamieson, Talwalkar, 2015, preprint) | abstract | tuning as best-arm identification; the abstract does not name successive halving | not used, not listed |

## Not supported by an opened source
- Table of starting ranges and the "first choice" table: rules of thumb, and the lesson says so for the ranges.
- "The best k usually grows with the number of rows", "more trees make a forest steadier", "a smaller learning rate needs more trees": standard knowledge; the first is shown by the example.
- "Look for the picture of a grid beside random points" in the 2012 paper: from memory of the paper; only the abstract page was opened.
- Optuna offers a search of this kind; scikit-learn has no Bayesian search: general knowledge.
- Default gamma of `SVC` ("scale") = 1 / (columns × variance): checked by the run in the lesson, not on a web page.

## Checked by running code outside the lesson
- Halving against full random search with four other search seeds: test RMSE 4.32/4.32, 4.33/4.33, 4.80/4.31, 4.33/4.33 (halving/random).
