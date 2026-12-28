# Evidence for ml-theory (Machine Learning lesson 24)
Web calls: 10 (all WebFetch), 2026-12-28. WebFetch returns a small model's reading of a page, here from stored copies; section numbers are as it reported them.
All data and cases in the lesson are invented and computed by code. "A bank can ..." boxes are illustrations, not reports.

| Source opened | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://cs229.stanford.edu/main_notes.pdf (Ma, Ng, notes dated 23 August 2026), 2 calls | contents page | chapter 8: 8.2 double descent, 8.3.2 finite H, 8.3.3 infinite H | source list, order of topics 1 and 2 |
| same | part on VC dimension | definitions of shattering and VC dimension; lines in the plane: 3; no 4 points; gap of order √((D/n) log(n/D) + (1/n) log(1/δ)) for all h; rows needed grow linearly with D | `capacity` |
| https://distill.pub/2017/momentum/ (Goh, 2017) | first half | rate below 2/λ for every eigenvalue; momentum (2 + 2β)/λ; κ = largest/smallest; rates (κ−1)/(κ+1) and (√κ−1)/(√κ+1) | `convex`, `sgd` |
| https://arxiv.org/abs/1412.6980 (Kingma, Ba) | abstract page only | adaptive estimates of lower-order moments; submitted December 2014, ICLR 2015 | `adam`, recommended paper |
| https://d2l.ai/chapter_optimization/adam.html | section 9.5 | Adam formulas with correction, usual values 0.9, 0.999, 1e-8; AdaGrad's growing sum; RMSProp; AdamW | `adam` (opened, not in the lesson's list) |
| https://arxiv.org/abs/1711.05101 (Loshchilov, Hutter, ICLR 2019) | abstract page only | L2 penalty and weight decay are the same for plain SGD after rescaling by the rate, not for Adam | AdamW page |
| https://arxiv.org/abs/2007.01547 (Schmidt, Schneider, Hennig, 2020, v6 2021) | abstract page only | fifteen optimisers; none clearly dominates; Adam stays strong | `adam`, last page |
| https://scikit-learn.org/1.6/modules/neural_networks_supervised.html | 1.17.5, 1.17.7 | L-BFGS for small data, Adam robust on larger data, SGD can be better if the rate is well tuned | `adam`, table of first choices |
| https://arxiv.org/abs/1812.11118 (Belkin and others) | abstract page only | double descent | `capacity` (lesson 6 recommends a paper on it; not listed again) |
| https://web.stanford.edu/~boyd/cvxbook/ | book page only | title, authors, publisher, free PDF; no contents shown | source list |

## Not supported by an opened page
- Hoeffding's inequality and the union bound: the text of section 8.3.2 of CS229 was not in the parts that the tool returned. Standard results; both are checked by simulation in the lesson.
- The explicit VC bound with the constants 8 and 4: a standard textbook form, written from general knowledge. The opened source gives only the order of growth.
- D = d + 1 for linear rules in d columns, and the infinite VC dimension of sin(w × x): standard facts, not on an opened page.
- "The textbook for the topic convex" (Boyd): the page that was opened does not show the chapters.
- Schedules, "one tenth of the rate with momentum 0.9", the table of first choices for lines and large tables: common practice. The factor 10 follows from 1 / (1 - beta) and agrees with the lesson's comparison.

## Checked by running code outside the lesson
- Our Adam gives the same weights as scikit-learn's internal AdamOptimizer after 50 steps (tiny set to 0).
- Table B with scaled columns: plain SGD 0.6 (rate 1), momentum 0.8, Adam 0.6. Stated in the lesson as "not shown".
- Project reference on raw columns with missing values, a constant column, a 2% column and 4% positives: plain descent 0.162, best other 0.168, constant 0.181. On pure noise (40 tables): the reference never said "Switch": 33 times "Keep the constant", 7 times "Keep plain descent".
