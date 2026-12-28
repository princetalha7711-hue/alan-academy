# Council, ML Level 5: beginner and career changer

I read all five `content.md` files (ml-capstone as saved at 19:00:57; ml-explain was saved again at 20:07 while I read), sampled the question files (mostly lessons 21 to 23), and searched lessons 1 to 20 for words I did not know. I ran one check, on the capstone test rows.

## Role 1: beginner (lessons 1 to 20 done, no Data Science course)
**Score: 80/100. Open to students: YES**, with the MUST below fixed soon.

**Strongest points**
1. The small worked examples: six days become three rows, six orders for Shapley, two steps of Adam. I could redo each on paper.
2. Every formula box names its letters, and most say why the formula has that form.
3. Old ideas come back with a lesson number (leaf means, conformal rule, ridge), so I could look them up.

**First place I got lost:** lesson 21, topic `many`, first program. The idea (local against global) was clear, but the code uses `np.stack(columns, axis=2)`, `level[:, :, None]` and tables with three directions, with no picture of the shape. I read only the output.

**Problems**
- **MUST. Lesson 24, `convex`:** "For some special directions, H only stretches: H @ v = λ × v." Eigenvalues appear nowhere in lessons 1 to 20. This one sentence carries the rate limit, the condition number and exam questions. *Change:* add a 2 × 2 example by hand: H = [[2, 0], [0, 50]] turns (1, 0) into (2, 0) and (0, 1) into (0, 50), so the eigenvalues are 2 and 50. Then add a definition box.
- **COULD. Lesson 21, `many`:** before the program, say "X has shops × days × columns: 60 × 7 × 5", and tell readers they may read only the output.
- **COULD. Lesson 21, `models`, last quick check:** "equal on your backtest". The word is explained three topics later, in `trust`. *Change:* "equal on your test weeks".
- **COULD. Lesson 23, `why`:** the first program uses `rng.beta(12, 88, 40)`, but the beta distribution comes in the next topic. *Change:* comment "random rates around 12%".
- **COULD. Lesson 23, `estimate` and `linear`:** "standard deviation (sd)" is used throughout. Lesson 2 already uses the term without saying what it means, and I found no explanation in lessons 1 to 6. *Change:* one line, "sd: the typical distance from the mean; about 95% of a normal curve lies within 1.96 sd".
- **COULD. Lesson 23, `linear`:** the step from one weight to `C = (XᵀX ÷ σ² + D)⁻¹` is steep. `⁻¹` for a matrix appeared only briefly, in lesson 19. *Change:* say "⁻¹ is the matrix version of 1 ÷", and that C plays the part of 1 ÷ information.
- **COULD. Lesson 25, `data` and `decision`:** "the usual checks of Data Science lesson 2" and "(Data Science lesson 6)" send me to a course I have not taken. *Change:* name the checks (missing, repeated, constant), and point to lesson 24's 1 ÷ √n rule.

## Role 2: career changer from a non-technical job
**Score: 77/100. Open to students: NO for lesson 25 until its two MUSTs are fixed; YES for lessons 21 to 24.**

**Strongest points**
1. Lesson 25 begins with a decision, a cost and "what must a model beat?", and may end with "keep the simple rule". That is how work looks.
2. The sentences for a manager and the weak/better letter table can be used at work tomorrow.
3. Costs in euros and invented but believable cases (wards, bakery, reminder letter) show why each method matters.

**Problems**
- **MUST. Lesson 25, `deliver`, report:** I cannot tell what the laboratory does on Monday. "Keep the simple rule for now" says to use it. Then: "Both make predictions beside the present work, but nobody acts on them." That says not to use it. A quick check also says "Keep the present rule", but the comparison "instead of 171" suggests that today every sample is read urgently. *Change:* state today's practice once, then choose one, for example: "Use the simple rule from Monday. The larger model runs silently beside it until about 4,000 samples are checked."
- **MUST. Lesson 25, `deliver`, stop rule:** there are two different rules. The model card says "3 or more missed malignant samples in any 100 checked"; the text says "3 or more of 100 checked malignant samples". Where 3% are malignant, 100 samples hold about 3 malignant ones, so the first rule would almost never fire. After the stop, "all samples are read in the normal order", which is the 1,000-euro delay the lesson warns about. *Change:* use "of 100 checked malignant samples" in both places, and fall back to the simple rule or to reading everybody urgently.
- **COULD. Lesson 25, `deliver`, model card:** the card describes the larger model, which was not recommended. *Change:* say "card for the model in the silent trial".
- **COULD. Lesson 25, `decision`:** the simple rule is recommended without an interval against reading everybody. I calculated it: it saves 17.5 euros per sample (95% interval 14.0 to 21.1). *Change:* add this line; it supports the advice.
- **COULD. Lesson 24, `capacity`:** no work example, and the bound of 1.27 "says nothing". *Change:* open with a use, such as "a supplier says its model has no errors on 50 rows: should you be impressed?", and mark the proofs as optional for a first reading.
