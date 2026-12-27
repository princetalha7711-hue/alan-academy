# Evidence for ml-knn (Machine Learning lesson 7)
Web calls: 10 of 10 (2 WebSearch, 8 WebFetch), 2026-12-27. WebFetch returns a small model's reading of a page (stored copies), not the full text, so section numbers are as it reported them.

| Source opened | Where | What it says | Claim in the lesson |
|---|---|---|---|
| https://scikit-learn.org/stable/modules/neighbors.html (stable; the lesson runs 1.6.1) | 1.6 intro, 1.6.2 | instance-based, "remembers" the training data; majority vote; uniform or inverse-distance weights; larger k suppresses noise | near: fit, lazy learner; k: weights, choice of k |
| same | 1.6.1 warning | equal distances with different labels: result depends on the order of the training data | k: ties |
| same | 1.6.3 | regression returns the mean of the neighbours | work |
| same | 1.6.4 | brute force O(DN) per query; KD-tree good for D < 20, inefficient for large D; what algorithm="auto" does | work: speed |
| https://scikit-learn.org/stable/modules/metrics.html | 8.8.1 | cosine formula, normalised dot product, common for tf-idf documents. Cosine distance = 1 - similarity is NOT stated there | distance; embeddings |
| https://nlp.stanford.edu/IR-book/html/htmledition/k-nearest-neighbor-1.html (Cambridge UP 2008) | page | odd k, share of neighbours as probability, 1NN not robust, k from held-out data | near, k |
| https://www.gwern.net/doc/ai/nn/retrieval/1967-cover.pdf (Cover and Hart, IEEE Trans. Inf. Theory IT-13(1), 21-27) | section VI theorem, IX | large-sample 1-NN error is at most twice the Bayes error, under mild conditions | k: famous result |
| https://members.loria.fr/MOBerger/Enseignement/AVR/Exposes/beyer.pdf (Beyer et al., ICDT 1999, LNCS 1540) | theorem 1 (section 3), sections 4 and 5 | nearest distance approaches farthest; seen from 10 to 15 dimensions; still meaningful with clusters or low implicit dimension | space; research paper |
| https://stat.ethz.ch/R-manual/R-devel/library/cluster/html/daisy.html | details | Gower: absolute difference / range, 0 or 1 for nominal, weighted mean | distance: mixed features |
| https://github.com/facebookresearch/faiss/wiki/Faster-search | IndexIVFFlat | cells, nprobe trades speed for accuracy, nprobe = nlist equals brute force | work: approximate search |
| https://arxiv.org/abs/1702.08734 | abstract | opened, not used and not listed in the lesson | none |

## Not supported by an opened source
- The square root of n as a first guess for k: a common rule of thumb, not cited.
- An even vote going to the class that is first in sorted order: shown by running scikit-learn 1.6.1, not read in the documentation.
- KD-tree comparison counts, noise columns and recall figures: computed by the lesson's own code on invented data.
- Description of embeddings and of document search by chat assistants, and the privacy remarks: general knowledge, not cited.
- "A bank / shop / factory / hospital / energy company can ..." boxes are illustrations, not reports.
