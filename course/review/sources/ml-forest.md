# Evidence for ml-forest
Web calls: 10 (1 WebSearch, 9 WebFetch; one fetch was blocked, one page had no usable text). WebFetch returns a small model's reading of a page (often a stored copy), so sections below are as it reported them.

| Source | What it supports in the lesson | Where |
|---|---|---|
| Breiman, Random Forests, UC Berkeley, January 2001, author's page. https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf | definition, voting; more trees converge and do not overfit; error bounded by correlation and strength; about one third of cases left out, OOB runs high with few trees; importance by shuffling; regression: forest error at most correlation × mean tree error | 1.1, 2.1, 2.2, 3.1, 10, 11 |
| scikit-learn 1.6 user guide, Ensembles. https://scikit-learn.org/1.6/modules/ensemble.html | average of chances instead of votes; bootstrap; random subset; lower variance, sometimes slightly more bias; max_features defaults, 0.3 typical in the literature; more trees better until it settles; memory; Extra Trees with random limits and bootstrap=False; n_jobs; two faults of impurity importance; bagging suits strong models | 1.11.2.1 to 1.11.2.5, 1.11.3 |
| scikit-learn 1.6 reference, RandomForestClassifier. https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.RandomForestClassifier.html | defaults in the settings table, class_weight, oob_score_, oob_decision_function_ (can hold NaN with few trees), estimators_, predict_proba | parameters, attributes, notes (page read in part) |
| scikit-learn 1.6 user guide, Permutation feature importance. https://scikit-learn.org/1.6/modules/permutation_importance.html | formula, unseen data, only for a good model, related columns share importance, keep one of a group | 4.2.1 to 4.2.3 |
| Janitza, Hornung, PLoS ONE 13(8): e0201904, 2018 (peer-reviewed). https://pmc.ncbi.nlm.nih.gov/articles/PMC6078316 | OOB error too high for small n, balanced classes, many weak features; clear at n = 20, almost none at n = 1000; reason (class shares in the sample) and stratified sampling | abstract, results, discussion (page read in part) |
| Probst, Wright, Boulesteix, arXiv 1804.03515, 2018 (v2 2019). https://arxiv.org/abs/1804.03515 | default values work reasonably well, tuning can improve | summary only |
| Grinsztajn, Oyallon, Varoquaux, arXiv 2207.08815, 2022. https://arxiv.org/abs/2207.08815 | 45 tables, about 10,000 rows, tree ensembles ahead of deep learning | summary only; the page names no journal, so it is called a preprint |

Opened without result: link.springer.com (blocked), hastie.su.domains/ElemStatLearn (no text). Not listed in the lesson.
Checked by running code: all numbers in examples, explainers and charts; the variance formula by simulation; OOB by hand equals `oob_score_`; mean of `estimators_` equals the forest; partial dependence by hand equals scikit-learn; missing values accepted by forests in 1.6.1.
Not backed by a page: "at least 100 trees" for OOB and "try the square root, a third and all" are rules of thumb; "boosting often gets a little further, but needs more care" and "the model file must be small" are common experience; `!real` boxes are possible uses, written as "can".
