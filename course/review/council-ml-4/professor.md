# Council ML Level 4: university professor, then researcher

Read: all five `content.md` and `project.py` in full; most choice questions; coding tasks by their statements only. Ran all example programs once: every one worked, and I found no printed result that contradicts the text. No web, so items marked (*) are from memory: check them first.

## Role 1: university professor
**Score 88/100. Open to students: YES.**

**Strongest points**
1. Methods are built by hand and matched with the library: k-means, linkage, DBSCAN, EM, t-SNE cost, isolation forest, LOF, NDCG. The formulas I checked are right, also the hard ones (Ward height √(2 × growth), ARI, z limit (n − 1)/√n, BIC count).
2. "Compared with what?" runs through the level: clouds, random points, shuffled columns, planted faults, popularity.
3. The order works. Pair agreement (16) leads to ARI (17), the silhouette returns in 18, "distance to old rows" (18) leads to 19. Limits are stated, including those of the projects' own tests.

**MUST:** none.

**COULD**
1. **Lesson 17, tree**, "So the three groups are clearer than chance." The random tables are uniform in a box. Lesson 16 used clouds with the same covariance and warned about related columns; here that is silently dropped. I tested 30 single clouds with correlation 0.9 and no groups: 7 beat all 100 uniform tables, where about 0.3 would be expected. The next sentence is honest, but students will copy the code. *Change:* use the clouds of lesson 16 for the jump test, or say that related columns alone can win. Add a small table: which reference answers which question (same-covariance cloud, uniform points, shuffled columns).
2. **Lesson 20, factors and rank.** The number of factors is chosen by RMSE; the next topic says RMSE misleads. Matrix factorisation is never judged as a list or against similar items. On the lesson's own library data I got NDCG at 5 (relevant = 4 or 5 stars, all unused books): popularity 0.53, similar items 0.81, offsets 0.77, two factors 0.90. *Change:* add this comparison to "rank", with the note that here RMSE and NDCG choose the same model, which is not guaranteed.
3. **Lesson 20, factors**, "ALS handles this well." The lesson says implicit data is the common kind, yet gives it three sentences, no formula and no code. *Change:* add the weighted loss Σ c × (r − p · q)² and a short example on the purchase data.
4. **Lesson 19, simple.** Contextual anomalies are defined, but not **collective** ones: readings that are normal singly and strange as a sequence, such as a flat line. "Events" only joins alarms that already rang. *Change:* one definition and a short example with a rolling spread.
5. **Lesson 16, real.** "Reference data" is close to the **gap statistic**, which uses the WCSS instead of the silhouette. *Change:* one sentence.

## Role 2: researcher
**Score 81/100. Open to students: YES, after the one-line correction below.**

**Strongest points**
1. The papers to read are critical ones: Dalmaijer (power), "DBSCAN Revisited, Revisited", Chari and Pachter, ADBench, Ferrari Dacrema. Each has a reason, three words and a reading path.
2. Opposing views are shown: Chari and Pachter against Kobak and Berens. Preprints, corrections and pages read only as abstracts are labelled.
3. The evaluation habits are current: time split, strong baselines, paired differences, stability, shuffled references.

**MUST**
1. **Lesson 18, umap**, table "large tables: t-SNE slow", "up to some thousands of rows", and the interview answer that UMAP is "faster on large data and can place new rows". This is true of scikit-learn's program, not of t-SNE. Faster programs (FIt-SNE, openTSNE) handle very large tables, and openTSNE places new rows (*). The lesson's own source, Kobak and Berens, is listed for "large tables" and "placing new rows" with t-SNE. A student would repeat an outdated claim in an interview. *Change:* write "slow in scikit-learn; openTSNE is fast and can place new rows" in the table, the goal table and the interview answer, and add "with scikit-learn" to question `m_which`.

**COULD**
1. **Lesson 20, sources.** The newest work is from 2019, and the text never says what large services do now: a first step that finds candidates, a second that ranks them, learned vectors for users and items, and models of the order of actions. *Change:* one page, "Where the field is now", without code. Candidate papers (*): Rendle and others 2020 (neural against matrix factorisation), Krichene and Rendle 2020 (sampled measures), Ji and others (data leakage in offline tests), which supports the time split.
2. **Lesson 20.** The implicit-data method has no source. *Change:* cite Hu, Koren and Volinsky 2008 (*).
3. **Lesson 17, sources.** HDBSCAN is taught from software documentation only. *Change:* cite Campello, Moulavi and Sander 2013 (*).
4. **Lesson 18**, "UMAP starts from a layout of the graph, and ... the start matters much." This settles a real debate without a source. *Change:* cite Kobak and Linderman 2021 (*). Name PaCMAP and densMAP in one line as later attempts to keep large structure and density.
5. **Lesson 16, count.** The doubts about the elbow rest on one example. *Change:* cite Schubert's paper against the elbow method (*).
6. **Lesson 19, model.** Later methods are only pointed to through ADBench. *Change:* name two, such as ECOD and the extended isolation forest (*); the second addresses the "pale arms" in the figure.
