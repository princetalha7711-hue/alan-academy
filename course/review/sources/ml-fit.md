# Evidence for ml-fit (Machine Learning lesson 6)
Web calls: 9 (2 WebSearch, 7 WebFetch), 2026-12-27. WebFetch returns a small model's reading of a page, sometimes of a stored copy; section numbers are as it reported them.
All data and cases in the lesson are invented and computed by code. "A bank can ..." boxes are illustrations, not reports.

| Source opened | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://www.stat.cmu.edu/~ryantibs/statml/review/modelbasics.pdf (R. Tibshirani with L. Wasserman, Carnegie Mellon, Spring 2015) | section 1 | expected squared error = noise variance + bias² + variance; irreducible error | `bias`, formula box, noise floor |
| same | section 2 | average training error is far too optimistic | `gap` |
| same | section 4 | k-fold CV; SE from the fold errors divided by √k, a rough guide; one-standard-error rule picks the simplest model within one SE | `cv` |
| same | section 5 | ridge solution (XᵀX + λI)⁻¹Xᵀy. The page does not cover the lasso | `shrink`, ridge formula |
| https://scikit-learn.org/stable/modules/linear_model.html (page showed 1.10; the lesson runs 1.6.1) | 1.1.2, 1.1.3, 1.1.5 | objectives and their different scaling; coordinate descent step; lasso is likely to pick one of several correlated features, elastic net both; the effect of a fixed alpha fades with more rows for ridge, not for lasso; ridge cost max(n, p) × min(n, p)²; standardise first | `shrink`, formulas, warning on alpha, cost |
| https://scikit-learn.org/stable/modules/cross_validation.html | 3.1 | k-fold definition; no shuffle by default; stratified for classifiers when cv is a number; 5 or 10 folds preferred to leave-one-out; patients as groups; time series; repeated k-fold; preprocessing in a pipeline | `cv` |
| https://scikit-learn.org/stable/modules/learning_curve.html | 3.5 | bias, variance, noise; under- and overfitting from two scores; learning curves and when more data helps | `gap`, `curves` |
| https://scikit-learn.org/stable/modules/sgd.html | 1.5.6 | early_stopping, validation_fraction, n_iter_no_change. It does not say how the rows are drawn | `curves` |
| https://d2l.ai/chapter_multilayer-perceptrons/generalization-deep.html | 4.5.2, 4.5.4, exercise 2 | patience, restoring the best checkpoint, early stopping in linear least squares acts like a squared penalty, double descent | `curves`, `bias` |
| https://pmc.ncbi.nlm.nih.gov/articles/PMC6689936 (Belkin, Hsu, Ma, Mandal, PNAS 116(32), 15849-15854, 2019) | Fig. 1, Fig. 2, Concluding Thoughts | U-shaped curve, interpolation threshold, second descent; mostly experiments, many on MNIST subsets | double descent paragraph, recommended paper |

## Checked in the installed scikit-learn 1.6.1 source code, not on a web page
- `SGDRegressor` (ShuffleSplit), `MLPRegressor` and `HistGradientBoostingRegressor` (train_test_split) draw the validation rows at random.
- Only `MLPRegressor` of the three sets its weights back to the best round (`_best_coefs`).

## Not supported by an opened source
- "Averaging many models lowers variance and leaves bias about the same", "C works like 1 / alpha" and the table of capacity settings: standard knowledge, not cited.
- The first-choice table for penalties: a rule of thumb. The two correlated-feature statements are supported above.
- Selecting columns before the folds is too optimistic: standard result, not shown by code here.
