# Evidence list: ml-evaluate (Machine Learning lesson 4)
Read through WebFetch on 2026-12-27. WebFetch returns a small model's summary of a page (sometimes a stored copy), not the full text.
10 web calls in all: 2 searches and 8 fetches (2 fetches of PMC pages only returned a redirect).

| Source | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://scikit-learn.org/stable/modules/model_evaluation.html (page showed version 1.10.0; the lesson runs 1.6.1) | 3.4.4.6 | rows of the confusion matrix are the true classes; other references may transpose it | matrix page, warning box |
| same | 3.4.4.1, 3.4.4.9.2 | macro = unweighted mean, weighted = by presence in the true data; micro equals accuracy when all labels are included | report, several classes |
| same | 3.4.4.9.1 | F-beta formula and its form with counts | matrix, F1 formula box |
| same | 3.4.4.9 | average precision is a sum of precision × change in recall; random predictions give the fraction of positives | curves, average precision |
| same | 3.4.4.15 | ROC = TPR against FPR; FPR = 1 − specificity. No probability meaning of AUC is given | curves, ROC definition |
| same | 3.4.6.5 | MAPE divides by the absolute real value, with a small epsilon to avoid undefined results at zero | report, MAPE |
| same | 3.4.8 | dummy estimators as baselines | baseline |
| https://scikit-learn.org/stable/modules/cross_validation.html | 3.1 introduction | tuning on the test set leaks knowledge; use a validation set and keep the test set for the end | split, three sets |
| same | 3.1.2.2, 3.1.2.4, 3.1.2.6 | stratified splits keep class shares; group splits for several samples per patient; time series need "future" test data | split |
| https://scikit-learn.org/stable/modules/classification_threshold.html | introduction, 3.3.1, 3.3.1.2 | 0.5 is the cut-off of predict and often not ideal; tune for a business metric; never tune on the training data | threshold |
| https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800 (Saito and Rehmsmeier, PLoS ONE 10(3): e0118432, 2015, CC BY) | Tables 1 to 4, Figure 5 | formulas; ROC unchanged and precision-recall changed under imbalance; baseline P / (P + N); 1,000:1,000 against 1,000:10,000; 58 articles, 35 with ROC and 4 with PRC | curves, research paper |

## Not supported by an opened source
- AUC as the chance that a positive scores above a negative: no opened page states it. The lesson shows it by counting pairs and agreeing with roc_auc_score.
- Break-even threshold a / (a + m): derived in the text, not cited.
- Bootstrap percentile interval and the paired comparison: standard methods, shown by code, not cited.
- 60 / 20 / 20 as a common division: general practice, not cited.
- The page https://hastie.su.domains/ElemStatLearn/ was opened, but the result gave only title and edition. It is not listed in the lesson.
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11240176/ (title in the search results: "The receiver operating characteristic curve accurately assesses imbalanced datasets") argues, by its title, for the other side. It was not opened and is not listed. A reviewer may want to add it.
