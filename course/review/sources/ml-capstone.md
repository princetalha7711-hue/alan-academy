# Evidence for ml-capstone (Machine Learning lesson 25)
Web calls: 10 (8 WebFetch, 2 WebSearch), 2026-12-28. WebFetch returns a small model's reading of a page, mostly from stored copies; section numbers are as it reported them.
Two of the 8 fetches gave no text: a redirect (PMC, opened afterwards at the new address) and the NC State page of the diabetes data (blocked by its robots rules).
The two tables are real and come with scikit-learn 1.6.1. All costs, laboratories, weeks and the scanner change are invented.

| Source opened | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic | whole page | CC BY 4.0; donated 1995; 569 rows, 30 features; no missing values; cell nuclei in a digital image of a fine needle aspirate; nothing on age, dates, hospital or repeated patients | `question`, data card; `why`; limits |
| https://scikit-learn.org/1.6/datasets/toy_dataset.html | 7.1.6 breast cancer | 212 malignant, 357 benign; mean, standard error and "worst" = mean of the three largest values; three creators | data card, plausibility check |
| same | 7.1.2 diabetes | 442 patients, ten columns, progression one year after baseline; years for age, no other units | project text |
| https://scikit-learn.org/1.6/modules/ensemble.html | 1.11.6 Stacked generalization | final estimator trained on cross-validated predictions, base estimators on all rows; about as good as the best base model, sometimes better; expensive | `models`, stacking |
| https://arxiv.org/abs/1810.03993 (Mitchell and others, FAT* 2019) | abstract page | intended use, evaluation, performance by group | `deliver`, model card |
| https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/ (Collins and others, BMJ 385, 2024) | checklist table; first 100,000 of 196,277 characters | 27 items; 5b dates; 14 fairness | `deliver`, TRIPOD+AI |
| https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663 (Varoquaux, Cheplygina, npj Digital Medicine 5:48, 2022) | "Data, an imperfect window on the clinic", "Incorrectly chosen baselines", "Higher standards for benchmarking" | data often differ from the patients; weak baselines; at least several hundred test samples | limits, recommended paper |

## Not supported by an opened source
- Rule of three, Wilson interval, three-standard-error limits, prior correction, corrected interval: standard formulas. The last two repeat lessons 14 and 13.
- Zeros in the concavity columns mean "no dents": our reading, called an assumption in the lesson.
- "Benchmark" and "leaderboard" are explained in our own words.
- Advice on the files of a repository: practice, not a cited source.

## Honesty of the plan and the test rows
- Model, C, costs and threshold were fixed before the test rows were scored. The comparison ran on the test rows when the example was written; reruns give the same numbers and nothing was changed.
- The plan table in the lesson was written after all calculations, including its rule for the recommendation. The lesson says so in its limits.
- The table is famous, so no test on it is truly new.
