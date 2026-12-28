# Evidence for ml-forecast (Machine Learning lesson 21)
Web calls: 10 (2 WebSearch, 8 WebFetch), 2026-12-28. WebFetch returns a small model's reading of a page, here from stored copies; long PDFs were cut.
All data and cases in the lesson are invented and computed by code. "A blood bank can ..." boxes are illustrations, not reports.

| Source opened | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://otexts.com/fpp3/accuracy.html | section on accuracy | scaled errors divide by the training MAE of (seasonal) naive; below 1 is better than the average naive forecast on training data | `trust`, MASE |
| https://scikit-learn.org/1.6/auto_examples/applications/plot_time_series_lagged_features.html | whole example | shift before rolling; TimeSeriesSplit with gap; shuffled split too optimistic; quantile models | `lags`, `trust` |
| https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf | preprint, Oct 2020, first 100,000 of 134,160 characters | 42,840 Walmart series, 5,507 teams; winner: equal-weight average of LightGBM models across series, 22.4% better than ES bu; 7.5% of teams beat ES bu with the selected submission | `models`, M5 paragraph |
| https://arxiv.org/abs/1108.3259 (Ben Taieb and others, 2011) | abstract page only | 111 NN5 series; multiple-output strategies best | `steps`, last paragraph on recursive and direct |
| https://arxiv.org/abs/2106.00170 (Gibbs, Candès, 2021) | abstract page only | conformal under drift; one parameter is updated online | `trust`, adaptive range |
| https://arxiv.org/abs/2510.15821 (Chronos-2, Oct 2025) | abstract page only | pretrained, zero-shot forecasting | `many`, pretrained models |
| https://arxiv.org/pdf/2612.08361 (Kohyarnejadfard, Reavie; company preprint) | first 100,000 of 161,032 characters | 17 models, 1,000 weekly series, mostly fresh produce; at 4 weeks Chronos-2, TimesFM-2.5, AutoARIMA and N-HiTS not distinguishable; 2.3 s against about 3,404 s per 1,000 series; pretraining cost excluded; naive beats 6 of 16 | `many`, pretrained models |
| https://arxiv.org/abs/2008.00444 (Montero-Manso, Hyndman) | abstract page only | global models need no similarity between series; simple global models did well with far fewer parameters | recommended paper |

Not from an opened source:
- The update formula of the adaptive range is from general knowledge of the Gibbs and Candès method; the abstract page describes the idea, not the formula.
- "December 2026" for arXiv 2612.08361 is read from the arXiv number. "Daily cash withdrawals" for NN5 is general knowledge.
