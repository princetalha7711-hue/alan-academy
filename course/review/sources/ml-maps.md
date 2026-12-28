# Evidence for ml-maps
Web calls: 10 (all WebFetch, no search). WebFetch returns a small model's reading of a page (often a stored copy), so sections below are as it reported them.

| Source | What it supports in the lesson | Where |
|---|---|---|
| van der Maaten and Hinton, JMLR 9, 2008. https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf | bell-curve similarities, one width per row found by binary search, perplexity as 2 to the entropy (usual 5 to 50), P = (p + p) / 2n, long tail 1 / (1 + d²), KL cost, gradient, crowding, PCA first, many local minima | 2, 3.1 to 3.4, 4.2, 6.2 |
| scikit-learn 1.6 user guide, Manifold learning. https://scikit-learn.org/1.6/modules/manifold.html | cost not convex, compare seeds by the lowest KL, exact method n², Barnes-Hut n log n and at most 3 dimensions, PCA start for the large structure, same scale for all columns | 2.2.9, 2.2.10 |
| scikit-learn 1.6, TSNE. https://scikit-learn.org/1.6/modules/generated/sklearn.manifold.TSNE.html | defaults (30, 12, "auto", "pca", 1,000 rounds), perplexity below the number of rows, PCA to about 50 columns first, no transform | parameters, notes |
| scikit-learn 1.6, trustworthiness. https://scikit-learn.org/1.6/modules/generated/sklearn.manifold.trustworthiness.html | what the measure punishes, range 0 to 1 | function page |
| Wattenberg, Viégas, Johnson, Distill, 2016. https://distill.pub/2016/misread-tsne/ | sizes and gaps mean little, noise shows clumps at low perplexity, stopping early gives pinched shapes, use several plots | the six numbered points |
| McInnes, Healy, Melville, UMAP, arXiv 1802.03426v3, 2020. https://arxiv.org/pdf/1802.03426 | weights with the nearest distance subtracted and the sum log2(k), a + b − ab, start from a graph layout, random pairs pushed apart, n_neighbors, min_dist, weaknesses (axes, noise, local distances) | 3.1, 3.2, 4.1, 4.3, 6. Characters 0 to 100,000 of 109,080 were read |
| UMAP documentation, clustering. https://umap-learn.readthedocs.io/en/latest/clustering.html | care before clustering, false tears, larger n_neighbors, min_dist 0, more than two dimensions | whole page |
| UMAP documentation, new data. https://umap-learn.readthedocs.io/en/latest/transform.html | transform needs a similar distribution of old and new rows | whole page |
| Kobak and Berens, Nature Communications, 2019. https://www.nature.com/articles/s41467-019-13056-x | PCA start, share of 10 neighbours kept, Spearman correlation of distances, new points at the median of 10 neighbours, large tables | method and results. The reading did not state journal and year; they come from general knowledge |
| Chari and Pachter, PLOS Computational Biology 19(8), 2023. https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011288 | the paper to read next: distortion of neighbours and distances, elephant map, perspective article, CC BY, correction of 2025 | characters 0 to 100,000 of 117,529 were read |

Checked by running code, not by a source: every number in examples, explainers and charts; the hand-written cost formula gives the same KL as scikit-learn; group widths, gaps, the effect of the start and of the running time.
Not backed by a page: UMAP's first publication in 2018, the UMAP default min_dist of 0.1, the shuffled reference as a check (a general permutation idea), the comparison table's words "fast" and "slow", "up to some thousands of rows" for t-SNE, and the `!real` boxes, which are possible uses written as "can".
