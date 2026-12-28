# Council, ML Level 3: beginner and career changer

Read all five content files completely; skimmed the start of the forest, boost and tuning question files and searched the others for hard terms. Ran 19 example programs: every number I compared with the text matched.

## Role 1: beginner who has finished lessons 1 to 10
**Score 83. Opening: YES, after the one MUST.**

**Strongest points**
1. Small hand examples come before the code: six deliveries (boosting), nine moves (conformal ranges), ten parcels (class weights).
2. Old words are recalled with their lesson number, and clashes are named ("Bias here... is not the weight b of lesson 2").
3. The quick checks test the idea just taught, and the answers explain the typical mistake.

**First place where I got lost:** lesson 12, `gradient`, the box "Leaf value for log loss". See problem 2.

**Problems**
1. **MUST. Lesson 12, `modern`: G changes its meaning and sign.** The bins page says "the sum G of the residuals". The penalty page says `value = −G ÷ (H + λ)`, where "G is the sum of the slopes of the loss". For squared error that is minus the old G. If I keep the first meaning, the leaf with residual 24 and λ = 5 gives −4, while the program prints +4. *Change:* call the bin total R (also in the explainer, `m_border` and `k_hist`), or add under the formula: "Careful: here G has the opposite sign of G on the bins page."
2. **COULD. Lesson 12, `gradient`:** "a push in chances is not a step in log odds". Then `Σ(y − p) ÷ Σ(p × (1 − p))` appears with no reason for the division. I can calculate it, but not explain it. *Change:* add "p × (1 − p) says how much the chance moves for a small step in log odds: 0.25 at p = 0.5, only 0.09 at p = 0.9. So divide the missing chance by it."
3. **COULD. Lesson 13, `compare`: the word never explained is "t distribution".** The explainer uses 2.776 before any t is mentioned. The formula then says "97.5% point of the t distribution with J − 1 degrees of freedom". ML lessons 1 to 10 never use these words; Data Science lessons do. *Change:* "With few differences, s² is itself uncertain, so we use a number larger than 1.96: 2.776 for five. `stats.t.ppf(0.975, J − 1)` gives it (Data Science, lesson on tests)."
4. **COULD. Lesson 13, `smart`, the Gaussian process program:** "a real surrogate in a few lines". `length`, `noise`, `K` and the `np.linalg.solve` line are not explained. The idea and the chart are clear; the code is not. *Change:* say "You need only the printed table; lesson 23 explains the code", and add one comment each for `length` and `noise`.
5. **COULD. Lesson 12, `modern`:** "The best border has the largest value of G² ÷ n..." Why this number? Lesson 10 used the fall in squared error. *Change:* "This is the same choice as the smallest SSE, but it needs only the totals."
6. **COULD. Lesson 15, `meaning`:** the table calls the forest "often too careful near 0 and 1". The next program shows it "too extreme as well, against its usual habit", with no reason. *Change:* give the reason, or point to leaf size as something to test.
7. **COULD. Lesson 11, `random`:** "Suppose that the patient's age is clearly the best feature." No patients have been introduced; we were with buses. *Change:* "A hospital predicts which patients will come back. Suppose that age..."

## Role 2: career changer from a non-technical job
**Score 81. Opening: YES.**

**Strongest points**
1. Each lesson opens with a work problem and its consequence: 72% reported and 59% in use; 3 of 264 failures found; 839 returns promised and 398 real.
2. Lesson 14, `decide`, speaks my language: costs, queue, team capacity. Finding fewer frauds (32, not 42) but saving more money is the best example of the level.
3. The lessons say when *not* to use the method: the line wins for 100 homes, tuning gains nothing on the machine data, SMOTE is not needed.

**Problems** (no MUST: nothing here would stop or mislead me)
1. **COULD. Lesson 12, `modern`:** bins, λ, γ and three libraries come in a row, with no "real" box and little about who benefits. *Change:* open with a reason: "A shop with 5 million orders must retrain every night. The exact search is too slow."
2. **COULD. Lesson 11, `bag`:** `Var(average) = ρ × σ² + (1 − ρ) × σ² / B` and its derivation come before the practical message. *Change:* first say "This tells you when paying for more trees is a waste", then the formula.
3. **COULD. Lesson 15, `score`:** reliability, resolution, uncertainty, ECE, slope and ratio follow each other. I cannot tell which one my manager needs. *Change:* end with a three-row table: choose a model → Brier or log loss; explain an error → curve and slope; monthly check → expected ÷ real.
4. **COULD. Lessons 11 and 12:** there is no finished sentence for a manager. Lesson 13 has a very good one for the letting agency. *Change:* add one to each, for example "On 2,000 new deliveries we miss by 4.2 minutes, against 14.4 for the average."
5. **COULD. All lessons:** the data function (`buses`, `deliveries`) is repeated at the top of many programs, so the new lines are hard to find. *Change:* mark them with a comment `# new here`.
