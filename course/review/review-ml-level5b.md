# Independent review: ML lesson 22, ml-explain (2026-12-28)
Verdict: no BLOCKER. 6 FIX, 8 NICE. Fix first: 1 (the project can say "Keep the simple model" when nothing can be predicted) and 2 (the AI Act date is out of date without the 2026 amendment). Line numbers are those of content.md unless a file is named.

Word limit: check.py counts 7,487 of 7,500. All text changes below together with the cuts at the end give 7,498 (counted on a copy with check.py's rule).

## BLOCKER
None.

## FIX
1. **Project, line 884, and answers.py: the simple model is kept if it beats the baseline by any amount.** Tables without any effect (60 each, logistic regression against boosting, scored on new rows):

   | Data without effect | present rule: "Keep the simple model" | with a margin of two standard errors |
   |---|---|---|
   | 5% late, 400 rows | 8 of 60 | 0 |
   | 5% late, 3,000 rows | 4 of 60 | 0 |
   | 30% late, 400 rows | 8 of 60 | 0 |
   | 30% late, 3,000 rows | 10 of 60 | 0 |

   So the kit recommends a useless model in 30 of 240 tables (12.5%). The margin protects only the box. Replace "the simple model is below the baseline: `" with:
   "the simple model is below the baseline by more than two standard errors (the same calculation, with the differences: squared error of q − squared error of the simple model): `"
   In answers.py replace `if eb.mean() < z: return` with:
   ```
   h = (q - y) ** 2 - eb
   if h.mean() > 2 * h.std(ddof=1) / np.sqrt(len(y)): return
   ```
   All present project tests still pass with it, so **add one test** for the new rule. Price of the change: with a real effect and only 400 rows, "Use neither model" comes in 36 of 60 (straight effect) and 21 of 60 (bent effect); with 3,000 rows never.
2. **Line 136, AI Act:** "names 2 August 2026 as the start". Article 86 does name this date. But Regulation (EU) 2026/1744 of 8 July 2026 (the "digital omnibus" on AI), in force since 27 July 2026, moved the duties for high-risk systems of Annex III to 2 December 2027. The summaries that I read name Chapter III, Sections 1 to 3, as moved and do not mention Article 86. So its own date seems unchanged, but its effect before December 2027 is unclear. Replace "The page that we opened in December 2026 names 2 August 2026 as the start. Dates and exceptions can change, so ask a lawyer." with:
   "The article names 2 August 2026 as its start. But Regulation (EU) 2026/1744, in force since 27 July 2026, moved the main duties for such systems to 2 December 2027. Ask a lawyer what this means for the right to an explanation."
   Add after line 849: "- CMS, *The EU's Digital Omnibus*, 2026: the new dates. [Open the page](https://cms.law/en/gbr/publication/the-eu-s-digital-omnibus-streamlined-ai-act-compliance-rules-are-now-in-force)"
3. **Line 513, SHAP:** "with many tree models it is log odds, not chances". The SHAP documentation says that scikit-learn's `RandomForestClassifier` returns probabilities for both classes, and that XGBoost and LightGBM return log odds. With two classes there is one more dimension, so `waterfall(values[0])` (line 509) does not fit a forest classifier. The lesson's own pipeline cannot be passed as `model`: for a logistic regression the documentation passes a function. Replacement for line 513:
   "For classifiers, check the unit: boosting models usually give log odds, scikit-learn forests give chances, with one set of shares for each class (choose one: `values[:, :, 1]`). For a pipeline, pass a function that returns the chance instead of `model`."
4. **Lines 627, 661 and 698** send students to Data Science lessons that they have not done. "Causal analysis" and "sensitive column" are not explained.
   - 627: delete "(Data Science lesson 17)".
   - 661: "For causes you need an experiment, in which chance decides who gets the treatment, or a causal analysis, which compares groups that are alike in everything else that matters."
   - 698: "carry the same information. Test it: can you predict the origin from the other columns?"
5. **questions.py: typical wrong code is often accepted.** 600 draws each now, 300 with the new code:

   | Template | Wrong code | passes now | after the fix |
   |---|---|---|---|
   | `k_need` (253) | standard error without √n | 43% | 0% |
   | `k_need` | `ddof=0`, although the task demands `ddof=1` | 99% | 11% |
   | `k_pd` (270) | average row in place of the real rows (the fault taught in `m_bug`) | 52% | 9% |
   | `k_ale` (280) | rows at the lowest edge are lost | 49% | 3% |
   | `k_fixcf` (331) | only the copy repaired, not the division by `sd` | 38% | 0% |
   | `k_kernel` (312) | width not squared | 33% | under 1% |

   Exact changes (selfcheck: "all good" with all of them):
   - `k_need`: solution `gain = round(d.mean(), 4)\nraw = d.std(ddof=1) / np.sqrt(len(d))\nse = round(raw, 4)\nuse_box = bool(d.mean() > 2 * raw)`; starter `"gain = \nse = \nuse_box = "`; extra check `("float(se)", "se is wrong.")`; prompt: "... rounded to 4. Set `se` to the standard error of the mean of the paired differences (standard deviation with `ddof=1`), rounded to 4. Set `use_box` to `True` if the unrounded gain is larger than two unrounded standard errors, otherwise to `False`."
   - `k_pd`: `j = rng.randint(0, 1)` → `j = 0` (for column 1 the wrong code gives the right answer)
   - `k_ale`: `X[0][0], X[1][0], X[2][0] = 1, e[1] + 1, 9` → `X[0][0], X[1][0], X[2][0], X[3][0] = 1, e[1] + 1, 9, 0`
   - `k_fixcf`, line 336, replace with:
     ```
        r = ev(s + "\n" + good, "smallest(x, permitted)")
        if ev(s, "bool(chance(x) > limit)") and r is not None and r != ev(s + "\n" + good.replace(" / sd[j]", ""), "smallest(x, permitted)"): break
     ```
   - `k_kernel`: `w = rng.choice([1, 2, 3])` → `w = rng.choice([2, 3])`
6. **questions.py, `m_ice` (86):** if no home reacts, "moves each home by the same amount, so there is no sign of an interaction" is also true (the amount is 0). Two right answers in about a third of the draws. Replace "by the same amount, so there" with "by the same amount and not by 0, so there".

## NICE
1. Line 882: the "strong simple model" is only a logistic regression. On 60 tables with one jump (debt over 30 **and** a late payment, 3,000 rows) the kit said "Use the box" every time, but a six-cell table of these two columns was as good every time. (My table used the true cut of 30, so it is a best case.) Replace "for example a logistic regression." with "for example a logistic regression or a short rule."
2. `m_solve` (196): in 47 of 3,000 draws a wrong number lies within 0.7 of the right one, for example 30.0 against 29.9. A student who rounds the log odds to two decimals, as the explanation does, can choose it. Replace the list with `[c for c in [(p - lim) / w, abs(L(lim)) / w, (p - lim) * 100] if abs(c - r) > 1]`.
3. `m_read` (151): the right option is the longest in 40%. `alt(rng, .4, "", " against the background")` → `alt(rng, .2, "", " against the background, whatever its own value is")` gives 17%. `m_claim` has 39%, no tested proposal.
4. `k_reasons` (248): "largest" found without `abs` passes in 52%, because the strongest part is often positive. Draw again until the strongest part is negative in most cases.
5. `k_fixcf`: two changes have the same size in 8 of 600 draws. Then the order of the search decides. The student's repaired loop has the same order, so there is little risk.
6. `m_keep`, `m_which`, `m_swap` and `m_move` have only two possible right answers.
7. Line 791 asks for a comparison with the average, but the project's `letter` gives only "debt (48)". The open part could ask the student to add it.
8. Line 312, "2 × n": the program in line 284 uses overlapping intervals, so most rows are used twice (about 4 × n). The general rule is right.

## Cuts (−74 words, already in the count of 7,498)
- 127: "(Our invented data follows a line. Real data can go the other way.)"
- 131: delete "Others accept a black box if it is clearly better and well tested."
- 796: delete "Let a person from the target group read the text first."
- 841: delete "These pages were opened while this lesson was checked."
- 846: delete "Free to read on arXiv." 848: delete "arXiv version of 2020:" and write "*Fooling LIME and SHAP*, 2020: a biased ..."
- 849: "EU Artificial Intelligence Act, Article 86: the right to an explanation."
- 855: "Then look for one example for and one against the author."
- 889: replace "A weak version: ... A better one:" with "For example:"

## Checked and fine
- Read in full: content.md, questions.py, project.py, answers.py, meta.json. check.py: "all good", no project problem, no example raises an error. All numbers in the text agree with the output. Recalculated by hand: the pencil examples in the explainers, the quick checks and the written-exam answers.
- Claims that rest on one seed, tried with others: line against boosting (6 more, boosting never better), partial dependence unstable and sometimes far too steep (8 more; the accumulated curve always rises), LIME shows about half of the unfair rule (8), lung example (4), replacement test (3).
- 31 multiple-choice templates and 20 coding templates, 600 seeds each with a time limit: no endless loop, no equal options, no filler options, right number at a random rank, every solution accepted, no starter accepted. Correct alternative programs are accepted (4-decimal gain, `polyfit`). Only `m_ice` has two right answers.
- Quick checks: the right option is the longest in 5 of 18.
- Project: every tested rule is in the brief, except that a missing value in `x` for rule 4 is neither stated nor tested. The shares add up on raw ages and incomes and with a constant column (0.2 s for 3,000 rows). The box is never recommended on data without effect.
- All 5 charts drawn and looked at: titles agree with the data, no overlapping labels.
- Terms from earlier lessons are explained there: AUC, Brier score, log odds, standard error, interaction, partial dependence, permutation importance.
- SHAP code: `Explainer(model, background)`, `plots.waterfall` and `plots.beeswarm` agree with the current documentation.

## Not verified
- The wording of the new Article 113 and whether it touches Article 86. EUR-Lex confirmed only the title, the date and the start (27 July 2026); its stored copy had no text. The new dates come from summaries by two law firms, Cuatrecasas and CMS. The page of the European Parliament could not be opened.
- The SHAP lines were not run (package not installed). `values[:, :, 1]` follows from the documented array shape.
- That scikit-learn's boosting gives log odds in SHAP: own knowledge; the page names XGBoost and LightGBM.
- The Molnar, scikit-learn and arXiv sources were not opened again (10 web calls used, one of them failed). They agree with my knowledge.
- Charts were not looked at in the app or at 330 px. Not done: browser Python, app tests, playing the explainers.
- No lesson file was changed. Scratch files are in /tmp/review5b/.
