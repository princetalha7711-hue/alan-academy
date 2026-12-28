# Council, ML Level 4: university student / non-native speaker

Read: all five `content.md` files. I ran all 79 runnable examples: no errors, and the numbers I compared with the text agree. I drew all 23 charts. Read closely: the lesson 16 question bank. Skimmed, not checked fully: the question texts of lessons 17 to 20.

## Role 1: second-year university student

**Score 87/100. Open: YES, after the one MUST.**
Could I pass an exam from this? Yes. Can I find the definitions quickly? Not for four of the main methods.

**Strongest points**
1. Every main idea is worked out with small numbers and then checked against scikit-learn: silhouette, LOF, EM, ARI, NDCG. I could repeat these by hand in an exam.
2. The quick checks have the same form as the exam questions, and each explanation shows the calculation.
3. "Compare with data that has no groups" returns in lessons 16, 17 and 18. It answers the usual exam question "how do you know the clusters are real?"

**Problems**

- **MUST. Lesson 17, `density`, question `m_degree`** ("How long is a step of … degrees to the **east**?"). The answer needs metres × cos(latitude). The lesson only says that "one degree of longitude is not as long as one degree of latitude". The rule first appears in the project, after the drill and the exam. The haversine code contains a cosine, but nobody explains it. I would lose marks on something never taught. *Change:* add one `!formula` beside the haversine text: metres east = degrees × 111,320 × cos(latitude), with the example already there (0.01° at 60.17° is 553 m). Or remove the question.
- **COULD. Lessons 17, 18, 19, definitions.** DBSCAN, HDBSCAN, t-SNE and isolation forest have no `!def` box, although UMAP and one-class SVM do. "Define DBSCAN" is a typical first exam question. *Change:* one definition box each.
- **COULD. All lessons, standard names.** "Centroid" and "latent factors" never appear; the lessons say "centre" and "hidden factors". Lesson 20 describes exploration and exploitation (bandits) without naming them. My lecturer and the papers use these words. *Change:* add "(also called centroid)" and so on, once each.
- **COULD. Lesson 20, `summary`.** Average precision has its own exam question (`m_ap`) but is missing from the table. The ARI formula (lesson 17) and the KL formula (lesson 18) are also missing there; only their meaning is given. *Change:* add these three formulas.
- **COULD. Lesson 17, `mixture`, BIC.** "p is the number of free values", but p(x) is the density in the same topic. *Change:* use another letter in the formula, the text and question `k_bic`.
- **COULD. All lessons, long exam answers.** Most are one block of 100 to 200 words, so I cannot mark my own answer. Lesson 16's report question numbers its six points, which works. *Change:* number the points in every long answer.
- **COULD. Lessons 18 and 19, PCA.** Both send me to Data Science lesson 9. The ML course itself has no definition. *Change:* one `!def` box in lesson 18, `need`.

## Role 2: student whose first language is not English

**Score 86/100. Open: YES.**
Is the language simple enough? Yes. Do the pictures help? Yes, nearly all.

**Strongest points**
1. Sentences are short: about 11 words on average, and only 25 of about 1,600 have more than 28.
2. Words with two meanings are explained where they occur: noise, component and stability (lesson 17), bias and coverage (lesson 20). This saved me several times.
3. The explainers carry the meaning without much text. The best are the stuck villages (16), the eight bikes (17) and the shuffled table (18). Chart titles state the result.

**Problems**

- **COULD. Lesson 19, "ring".** A limit "can **never** ring", "a pump rings", but also "normal readings form a ring" and `def ring(n)`. One is an alarm, the other a circle, and nothing says so. *Change:* write "give an alarm" for the first meaning.
- **COULD. Lesson 19, "plant".** "We planted the worn pumps", "plant 15 anomalies". A learner knows plants in a garden, or a plant as a factory. *Change:* at first use: "We put the worn pumps into the data ourselves (we *planted* them)."
- **COULD. Lesson 19, `local`, key box.** "divided by the own density" is not correct English, and students will copy it. *Change:* "divided by its own density"; the same in the summary table.
- **COULD. Idioms in titles.** "The same data cannot be the witness twice" (16) and "A column can write the answer" (16) are hard to translate, and titles are read first. *Change:* "Do not test groups on the columns that made them"; "One column can decide the groups".
- **COULD. Lesson 18, charts with six colours.** Two of the greys are very similar. In the PCA chart I had to look twice to see which states overlap. *Change:* replace one grey, or use different marker shapes.
- **COULD. First program of lessons 16 to 19.** It comes before any explanation and mixes invented data with the method. Lesson 20 says "You do not need the lines that invent the customers", which helped. *Change:* the same sentence in the other four.
- **COULD. Project pages.** They have 660 to 800 words of exact rules, the hardest reading in each lesson. *Change:* one small input and its expected output for each function.

I found no sentence that would teach a non-native reader something false.
