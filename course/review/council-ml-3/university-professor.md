# Council, ML Level 3: university professor and researcher

I read all five lessons, projects and question files, and ran all 82 python examples. The printed numbers I compared with the text agree.

## Role 1: University professor
**Score 88/100. Open: YES**, after the one MUST.

**Strongest points**
1. Methods are built and then checked: a hand-made forest (70.8% against 71.5%), and boosting for squared error and log loss identical to scikit-learn.
2. Lesson 13 is unusually rigorous: nested cross-validation on pure noise (0.65 against 0.49) and the corrected interval (26% against 4% false alarms).
3. Assumptions stay next to results: exchangeability, "80% in total is not 80% for each group", prior correction only if the cases inside each class are unchanged.

**Problems**
- **MUST. ml-forest, `random`, page 2:** "0.27 × 7.94 ≈ 2.1. This is the formula of the last topic, at a large B." It is not. The last topic defines σ² as variance and ρ as correlation over training samples. The program uses squared error (bias included) and correlates misses across patients in one sample. That is Breiman's separate result for regression forests: forest error is about ρ × tree error.
  - Harm: the table shows the correlation *rising* from 0.19 to 0.21 at m = 1, while the key box says a smaller m makes trees less correlated.
  - Check: over 30 training samples I measured the lesson's own ρ. It falls all the way: 0.11, 0.04, 0.02 for m = 9, 3, 1. Squared bias rises: 1.0, 1.2, 2.7.
  - Change: "This is a related result by Breiman, for errors instead of variances. This correlation also contains shared bias, so it rises again at m = 1." Name the column "correlation of the misses", also in question `m_bestm`.
- **COULD. ml-imbalance, `weights` and `sample`:** "It rarely improves the order" rests on logistic models fitted to logistic data, plus one small tree. I tried 8 invented non-linear tables (1.7% positives). For a full-tree forest, 5 negatives per positive raised AUC from 0.819 to 0.849; average precision stayed at 0.14. Add one forest row, or write "for models that fit the data well".
- **COULD. ml-imbalance, `decide`:** "With good probabilities, trust the formula" is stated, but the cost at 0.033 is not printed. I get 151,680 for the formula and 155,760 for 0.048. Print it; it supports the sentence.
- **COULD. Completeness, ml-boost:** AdaBoost appears only in an interview answer, and stacking appears nowhere in the ML lessons. University syllabuses have both. Add half a page: AdaBoost reweights rows; stacking trains a model on out-of-fold predictions (students know these from lesson 5).
- **COULD. ml-boost, `work`:** `subsample` gets two sentences and no experiment. Add it to the rate program.
- **COULD. ml-calibration:** it treats only yes/no outcomes, although lesson 3 teaches several classes. Say so, and add one paragraph: calibrate each class against the rest, then rescale to a sum of 1.
- **COULD. ml-forest, `random`, opening:** "Suppose that the patient's age is clearly the best feature." No patient has been introduced; add a sentence.

**Order:** sound. Tuning after two tunable models is right, and imbalance before calibration works because the odds correction prepares Platt scaling.

## Role 2: Researcher
**Score 81/100. Open: YES**, after the one MUST.

**Strongest points**
1. The "read next" papers are well chosen: free, readable, each with three words and a reading task. Van den Goorbergh and Van Calster are the right papers for lessons 14 and 15.
2. The lessons take the modern position on imbalance (threshold first, SMOTE as an experiment) and teach conformal prediction.
3. Sources are honest about status: "preprint", "only the summary was read".

**Problems**
- **MUST. ml-boost, `work`, page 2, and ml-forest, `read`, last page:** "For tables of about 10,000 rows, a study of 45 data sets found that trees ... were still ahead of deep networks." The study is from 2022, and neither passage gives the year. Pretrained table models have since been published for this size, notably TabPFN v2 (Hollmann and others, *Nature*, 2025), which reports beating tuned boosting on tables up to about 10,000 rows. A student who repeats the sentence in an interview is out of date.
  - Change: write "a 2022 study" in both places and add: "Since then, pretrained models for tables such as TabPFN report better results on small tables. Boosting remains a strong, cheap standard." This is from my knowledge, without web access: verify the paper before adding it.
- **COULD. ml-tuning, `smart`:** the only surrogate is a Gaussian process, and then Optuna is named. Optuna's default is a different method (TPE), and Hyperband and ASHA, the common successors of halving, are missing. Add two sentences.
- **COULD. ml-calibration, sources:** central methods have no original reference: Platt (1999), Niculescu-Mizil and Caruana (2005), and Romano, Patterson and Candès (2019) for "conformalised quantile regression". In ml-tuning, Nadeau and Bengio are named without a reference. Add them.
- **COULD. ml-calibration, `fix`:** temperature scaling, the usual repair for neural networks, is missing. One sentence links to Deep Learning: Platt scaling with a = 0.
- **COULD. ml-forest and ml-boost** both rely on the Grinsztajn paper. Lesson 12 could recommend the XGBoost paper, whose formulas it already teaches.
- **COULD. All lessons:** pages and defaults are pinned to scikit-learn 1.6. As far as I know, newer versions deprecate `penalty=None` in `LogisticRegression`, used throughout lesson 15. Add a note on versions; verify first.
