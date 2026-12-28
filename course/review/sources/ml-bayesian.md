# Evidence for ml-bayesian (Machine Learning lesson 23)
Web calls: 10 (all WebFetch), 2026-12-28. WebFetch returns a small model's reading of a page, partly from stored copies; section and equation numbers are as it reported them.
All data and cases in the lesson are invented and computed by code. "A shop can ..." boxes are illustrations, not reports.

| Source opened | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://gaussianprocess.org/gpml/chapters/ (Rasmussen, Williams, MIT Press 2006) | chapter list | authors, publisher, year, free to read | source list |
| https://gaussianprocess.org/gpml/chapters/RW2.pdf | eq. 2.1 to 2.9 | Bayesian linear model: posterior mean and covariance, predictive distribution | `linear`, formula box |
| same | eq. 2.23 to 2.26, 2.30, 2.31, algorithm 2.1, section 2.5 | GP mean and variance with noise, log marginal likelihood, length, height, noise, variance does not depend on y, cost n³ | `process` |
| https://scikit-learn.org/1.6/modules/gaussian_process.html | 1.7, 1.7.1, 1.7.4 | prior mean 0 or the training mean (`normalize_y`), `alpha` on the diagonal, `WhiteKernel`, evidence maximised with restarts, not sparse, weak above a few dozen features | `process` |
| https://scikit-learn.org/1.6/modules/linear_model.html | 1.1.2.1, 1.1.10 | ridge objective; `BayesianRidge` estimates noise and weight precision by the log marginal likelihood; ridge as MAP with a normal prior | `estimate`, `linear`, "three meanings of alpha" |
| https://arxiv.org/abs/1707.02038 (Russo and others, v3 2020) | abstract | what Thompson sampling is, when and why it works | `decide` |
| https://arxiv.org/abs/1709.01449 (Gabry and others, v5 2018) | abstract | analysis as a cycle, pictures at each stage | recommended paper |
| https://sites.stat.columbia.edu/gelman/book/ (BDA3) | page | authors, edition, PDF for non-commercial use | source list |
| https://mc-stan.org/docs/reference-manual/analysis.html | page, version 2.40 | several chains, R-hat near 1, limit 1.01, effective sample size | `decide` |
| https://www.pymc.io/index.html | page, stored copy of 2026-12-25 | version 6.3.2, NUTS, ArviZ, Bambi | `decide`, tools |

(The tenth call, pymc.io/welcome.html, was only a redirect page.)

## Not supported by an opened source
- Beta prior with yes/no data, credible and confidence interval, empirical Bayes, expected loss, the Metropolis rule and its year 1953, lasso as MAP with a peaked prior, kriging as the name in the earth sciences: standard textbook knowledge. The first and the Metropolis rule are checked by code in the lesson.
- That Gabry and others show trace plots and posterior predictive checks: general knowledge of the paper; only the abstract page was opened.
- "Up to a few thousand rows" for Gaussian processes: rule of thumb. The 800 MB is 10,000 × 10,000 × 8 bytes.

## Checked by running code outside the lesson
- 200 other ward tables (seeds 1000 to 1199): mean miss in points for own, overall, borrowed: small wards 6.21, 2.62, 2.42; large wards 1.50, 2.56, 1.33.
- Energy example, line with known bends at 16 and 22 degrees: RMSE 5.17.
- Project, 300 tables of 25 wards with equal real rates: "Use the borrowed estimates" in 38.7% (margin 0), 9.0% (0.02), 1.0% (0.05). With real rates from Beta(12, 88): 85.7%, 74.0%, 58.3%.
