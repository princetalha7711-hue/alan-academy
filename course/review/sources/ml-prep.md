# Evidence for ml-prep (10 web calls: 2 searches, 8 page fetches, 7 pages opened)
Pages were read through WebFetch, which returns a summary made by a small model, not the full text.

| Page opened | Section | What it says | Claim in the lesson |
|---|---|---|---|
| https://scikit-learn.org/1.6/common_pitfalls.html | 10.1, 10.2 | leakage is using information not available at prediction time; estimates become too optimistic; never call fit on test data; use a pipeline | definition of data leakage; the one rule; pipeline topic |
| https://scikit-learn.org/1.6/modules/impute.html | 6.4.2, 6.4.4, 6.4.6, 6.4.7 | SimpleImputer strategies; KNN uses the nearest rows with a value; indicators keep informative missingness; trees, forests and HistGradientBoosting accept NaN | imputation, KNN imputation, indicator, "some models need no filling" |
| https://scikit-learn.org/1.6/modules/preprocessing.html | 6.3.1, 6.3.2.2, 6.3.4.1, 6.3.4.2, 6.3.5.1, 6.3.8 | why to scale; min-max formula; RobustScaler for outliers; power transforms; min_frequency and infrequent group; smoothing with m; auto m = var in category / global var; KBinsDiscretizer; FunctionTransformer(np.log1p) | scale, encode and create topics. The lesson's (S + m M)/(n + m) is the page's formula rearranged |
| https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.TargetEncoder.html | Notes, parameters | fit_transform is not fit().transform(), because of cross-fitting; unseen categories get the target mean | out-of-fold page |
| https://scikit-learn.org/1.6/model_persistence.html | 9.3 to 9.6 | pickle and joblib can run code; no support for loading in another version; custom classes must be importable; skops lets you inspect types | saving page |
| https://stefvanbuuren.name/fimd/sec-MCAR.html | 1.2 | MCAR, MAR, MNAR, citing Rubin 1976; scale without battery as an example | first page of `missing`. Author shown only through the site name |
| https://bookdown.org/max/FES/encoding-predictors-with-many-categories.html | whole page | group rare categories into "other", also useful for novel ones; do it inside resampling | rare categories |

## Not verified
- FES page: the summary did not show the book's title or authors. "Feature Engineering and Selection, Kuhn and Johnson" is from general knowledge: check on the book's front page.
- No page was opened for: sine/cosine encoding, log of the target giving a value near the median, NumPy/pandas std difference, "a scaler leak is usually small". The first and third follow from the definition or were run; the second follows from the mean of a skewed distribution being above its median; the last is general knowledge.
- Research paper added by the main session after opening https://pmc.ncbi.nlm.nih.gov/articles/PMC9012100/ (findings and limitations sections, read as a summary of the first half of the page).
