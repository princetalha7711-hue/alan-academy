# Evidence for ml-recommend
Web calls: 10 (1 WebSearch, 9 WebFetch). WebFetch returns a small model's reading of a page (often a stored copy), so the details below are as it reported them.

| Source | What it supports in the lesson | Where |
|---|---|---|
| Koren, Bell, Volinsky, Matrix Factorization Techniques for Recommender Systems, IEEE Computer, August 2009, pp. 42-49. Read in the copy at https://gwern.net/doc/ai/tabular/2009-koren.pdf | μ + b_i + b_u + q·p; loss over known ratings with λ; the two gradient steps; most variation comes from user and item effects; ALS is good for parallel work and implicit data; cold start, where content methods are better | eq. 2, 4, 5, learning algorithms. The lesson gives the DOI, not this copy, because the copy is not on the publisher's or an author's page. The DOI is from general knowledge and was not opened |
| Dive into Deep Learning, 30.3 Matrix Factorization. https://d2l.ai/chapter_recommender-systems/mf.html | same model with biases; fitted on observed ratings only; coordinates have no fixed meaning (rotation gives the same predictions) | whole section |
| Google, Recommendation Systems, collaborative filtering basics. https://developers.google.com/machine-learning/recommendation/collaborative/basics | feedback matrix, explicit and implicit feedback | whole page |
| Christakopoulou and others, Scalability and Distribution of Collaborative Recommenders. https://www-users.cs.umn.edu/~chri2951/chapter11.pdf | user-based and item-based prediction with mean-centred ratings. It does not cover shrinking. The book's title and year were not shown | neighbourhood part |
| scikit-learn 1.6, ndcg_score. https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.ndcg_score.html | logarithmic discount, division by the ideal DCG, k also in the ideal, ties are averaged | the page does not state the log base; our formula agrees with the function in the example |
| Chaney, Stewart, Engelhardt. https://arxiv.org/abs/1710.11214 | feedback loops make behaviour more alike without more utility; simulations | abstract page only |
| Narayanan, Shmatikov. https://arxiv.org/abs/cs/0610105 | Netflix Prize records of known users identified with IMDb as background knowledge | abstract page only |
| Ferrari Dacrema, Cremonesi, Jannach. https://arxiv.org/abs/1907.06902 | 18 methods examined, 7 reproduced with reasonable effort, 6 of these often beaten by simple methods | abstract page only |

Also opened: scikit-learn 1.6 TruncatedSVD (works on sparse matrices; says nothing about gaps). That empty cells count as 0 was checked by running it.

Checked by running code: every number in the examples, explainers and charts; cosine, ridge step of ALS, NDCG and average precision agree with scikit-learn. The claims about the damped mean, shrinking, the two splits and content profiles were repeated with six other seeds and pointed the same way.
Not backed by an opened page: shrinking of similarities, the damped mean, 20 to 100 neighbours as a usual number, the form of the variety score, bandits, and the advice on A/B tests and privacy. These come from general knowledge. The `!real` boxes are possible uses, written as "can".
