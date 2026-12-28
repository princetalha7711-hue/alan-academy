# Evidence for ml-explain
Web calls: 10 (10 WebFetch, no search). WebFetch returns a small model's reading of a page, often of a stored copy, so sections below are as it reported them. For the five arXiv links only the abstract page was opened, not the paper.

| Source | What it supports in the lesson | Where |
|---|---|---|
| Christoph Molnar, Interpretable Machine Learning, 3rd edition. https://christophm.github.io/interpretable-ml-book/ (start page: author, title, edition; no year shown) and https://christophm.github.io/interpretable-ml-book/shapley.html | definition, efficiency, symmetry, dummy, additivity; random orders with a background row; a value is not the effect of removing or changing a feature; dependence on the reference data; impossible rows | chapter 17: Definition, Estimating Shapley values, Limitations |
| Same book, https://christophm.github.io/interpretable-ml-book/ale.html | ALE: quantile intervals, differences at both edges, mean, sum, centring; partial dependence for unrelated columns, ALE if the two differ; no ICE version | Estimation, ALE versus PDP, Limitations |
| scikit-learn 1.6 user guide. https://scikit-learn.org/1.6/modules/partial_dependence.html | partial dependence and ICE, `kind="both"`, centred curves, independence assumption, interactions hidden by the mean, cost of the brute method | 4.1 to 4.1.4 |
| Ribeiro, Singh, Guestrin 2016. https://arxiv.org/abs/1602.04938 | LIME: a simple model fitted locally around one prediction | abstract |
| Wachter, Mittelstadt, Russell, Harvard Journal of Law & Technology 2018. https://arxiv.org/abs/1711.00399 | counterfactual = smallest change for the wanted result; no need to open the box | abstract |
| Slack and others. https://arxiv.org/abs/1911.02508 | first version November 2019, version 2 February 2020: biased models that fool LIME and SHAP | abstract |
| Rudin, Nature Machine Intelligence 2019. https://arxiv.org/abs/1811.10154 | interpretable models instead of explained black boxes for high stakes | abstract |
| EU AI Act, Article 86. https://artificialintelligenceact.eu/article/86/ (a website with the text, not the official journal) | right to an explanation for certain decisions with high-risk systems; the page names 2 August 2026 | article text |
| SHAP documentation. https://shap.readthedocs.io/en/latest/ | what SHAP is, `pip install shap`. The start page shows no code | start page |

Checked by running code: every number in the text, explainers and charts; hand-made partial dependence equals scikit-learn; both Shapley formulas agree; the shares add up.
Not backed by a page that was opened: the four SHAP lines of code (`Explainer`, `plots.waterfall`, `plots.beeswarm`) and the remark on log odds for tree models are from general knowledge and were not run; that the four Shapley rules allow only one division is textbook knowledge; whether the start date in Article 86 has been moved was not checked; the two-standard-error rule follows lesson 13; the `!real` boxes are possible uses, written as "can".
