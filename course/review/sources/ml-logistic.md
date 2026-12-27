# Evidence for ml-logistic (lesson 3, Logistic regression)
10 web calls: 3 searches and 7 pages opened. The pages were read through a tool that answers questions about them, not line by line.

1. https://web.stanford.edu/~jurafsky/slp3/4.pdf
   Jurafsky and Martin, Speech and Language Processing, ch. 4 "Logistic Regression and Text Classification", draft 19 August 2026.
   - 4.2: sigmoid; Eq. 4.7: logit = log odds, inverse of the sigmoid -> topic score.
   - 4.5, Eq. 4.19-4.20: binary cross-entropy -> topic loss.
   - 4.6: the loss is convex; Eq. 4.26 and 4.28: gradient (prediction - y) x, and the bias -> topics loss and learn.
   - 4.14: L2 and L1 penalties -> topic learn. 4.7-4.8: softmax, multinomial training -> topic classes.
2. https://d2l.ai/chapter_linear-classification/softmax-regression.html
   Dive into Deep Learning, 3.1. Softmax depends only on differences between scores; one-hot labels; cross-entropy = negative log-likelihood; gradient = prediction minus one-hot label -> topic classes. The page shows no author names, so the lesson gives none.
3. https://scikit-learn.org/1.6/modules/linear_model.html (1.1.11)
   Penalty applied by default; objective with 1/2 ||w||^2 and C; saga for large data and L1 -> formula box and settings list in learn.
4. https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html
   Defaults: penalty l2, C 1.0, max_iter 100, solver lbfgs; smaller C = stronger penalty; three or more classes use the multinomial loss; one-vs-rest through OneVsRestClassifier -> learn and classes.
   Note: page 3 calls one-vs-rest the "default" in one sentence, page 4 does not. The lesson follows page 4, and our run in 1.6.1 agrees with a hand-written softmax model.
5. https://stats.oarc.ucla.edu/other/mult-pkg/faq/general/faqwhat-is-complete-or-quasi-complete-separation-in-logistic-regression-and-what-are-some-strategies-to-deal-with-the-issue/
   Under complete separation the maximum likelihood estimate does not exist; the coefficient grows without end -> last page of learn, interview answer.
6. https://pmc.ncbi.nlm.nih.gov/articles/PMC1112884
   Davies, Crombie, Tavakoli, When can odds ratios mislead? BMJ 1998;316:989-991. The odds ratio is further from 1 than the relative risk; the gap grows with initial risk and with the size of the ratio -> warn box in boundary, recommended paper.
7. https://ijcai.org/proceedings/2001/133
   Elkan, The Foundations of Cost-Sensitive Learning, IJCAI 2001. Abstract only: optimal decisions can be computed from a classifier's probability estimates. No threshold formula visible, so it is NOT listed in the lesson.

Not supported by a source, derived in the lesson or by our own code: threshold = cost of acting / cost of a missed case (one line of arithmetic, assumptions stated); maximum slope w/4 (derivative of the sigmoid at 0.5); the weak pull of squared error (computed in an example). The !real boxes describe possible uses ("can"), not real companies. All data is invented and seeded.
