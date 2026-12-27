# Evidence list: ml-bayes (Machine Learning lesson 8)
Read through WebFetch on 2026-12-27. WebFetch returns a small model's summary of a page (sometimes a stored copy), not the full text.
10 web calls in all: 3 searches and 7 fetches (1 fetch only returned a redirect and was not followed).

| Source | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://scikit-learn.org/1.6/modules/naive_bayes.html | introduction | conditional independence assumption; argmax of prior × product of likelihoods | naive, definition and formula box |
| same | introduction | needs little training data; `predict_proba` "not to be taken too seriously" | gauss, trust page |
| same | Gaussian | normal density with mean and variance per class | gauss formula box |
| same | Multinomial | (N_yi + α) / (N_y + αn); α = 1 Laplace, α < 1 Lidstone | smooth, formula and definition |
| same | Bernoulli, Categorical | non-occurrence is penalised, multinomial ignores it; may suit shorter documents; categorical adds α × number of categories | text table, smooth yes/no page |
| same | Complement | suited to imbalanced data sets | gauss, last page |
| same | out-of-core | `partial_fit` for three versions; the first call needs all class labels | gauss, stream page |
| same | references | Manning, Raghavan, Schütze, Introduction to Information Retrieval, 2008 | authors in the sources list |
| https://scikit-learn.org/1.6/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html | parameters | lower case by default; tokens of 2 or more characters; punctuation separates; ngram_range; sparse output | text, bag of words |
| https://web.stanford.edu/~jurafsky/slp3/B.pdf (draft of 19 August 2026) | B.1, B.2 | bag of words, prior and likelihood, add-one smoothing, unknown words removed, log space against underflow | text, naive, smooth |
| https://nlp.stanford.edu/IR-book/html/htmledition/properties-of-naive-bayes-1.html | whole page | assumption is false for text; estimates pushed to 0 or 1 but the choice is often right; one pass over the data | naive copies page, gauss |
| https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html | abstract | logistic regression has lower asymptotic error; naive Bayes may approach its higher one much faster | research paper, last chart |
| https://www.cs.cmu.edu/afs/cs.cmu.edu/usr/guestrin/www/Class/10701/readings/ng-jordan-2001.pdf | sections 1, 3 to 5, Figure 1 | 15 data sets, error against number of training examples; generative and discriminative explained | how to read the paper |

## Not supported by an opened source
- `class_prior`, `priors`, `var_smoothing`: known scikit-learn parameters, not looked up. The error of MultinomialNB on negative values was confirmed by running it.
- Milk conductivity and udder infection: no source was opened, so the lesson presents it only as a property of the invented herd.
- Calibration and removing copied columns as remedies: standard practice, shown by the simulation, not cited.
- The summary of the Information Retrieval page did not name the authors; they come from the scikit-learn reference list.
