# Evidence for ml-intro
Web calls: 8 (1 search, 7 page fetches), 2026-12-27. Each page was read through a summarising fetch tool, not word by word.
All data, numbers and the clinic, dairy, shop, gym and courier cases are invented and computed by code. "A bank can ..." boxes are illustrations, not reports.

| Source opened | What it says | Claim in the lesson |
|---|---|---|
| https://www.statlearning.com/ (start page only, not the PDF) | authors, editions 2013/2021/2023 (Python), PDF downloads, list of topics | book entry in the sources list |
| https://d2l.ai/chapter_introduction/index.html, "Key Components" | features, labels, parameterised model, training reduces a loss, training and test set, overfitting | definitions in `idea` and `honest` |
| same page, "Supervised Learning", "Unsupervised and Self-Supervised Learning", "Reinforcement Learning" | number or category; structure without labels; next token as label from the data; agent, reward, exploration and exploitation | `kinds` |
| same page, opening section | explicit rules that always work need no machine learning | first page of `idea`, "no machine learning" table |
| https://developers.google.com/machine-learning/guides/rules-of-ml (M. Zinkevich) | rule 1: launch without ML is fine; rule 33: test on data after the training period; skew also comes from changes over time | `workflow`, `honest` rule 3 |
| https://scikit-learn.org/stable/getting_started.html | fit, predict, X is (n_samples, n_features), fit on training data does not show results on unseen data | `first` |
| https://scikit-learn.org/stable/common_pitfalls.html, 12.2 | leakage definition; split first, before preprocessing | `honest` definition and rule 2 |
| https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf, sections 5 and 7 | only a tiny fraction of the code in many ML systems does learning or prediction; the external world is rarely stable; live monitoring | first page and drift page of `workflow` |
| https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf | CACM 55(10), 2012, pp. 78-87; generalisation counts; keep test data clean; overfitting; features matter most | recommended paper; quick check on features |

The year and venue (NIPS 2015) of Sculley et al. come from the search result titles and the proceedings address; the PDF summary did not show them.
Not taken from a source: the general remarks that health, credit, job and insurance decisions have special rules in many countries, that scikit-learn is widely used, that large models have millions of parameters, and that test shares of 20% to 30% are common.
"Hypothesis space" and other terms of the Domingos paper are not used; the three words listed are explained in our own words.
