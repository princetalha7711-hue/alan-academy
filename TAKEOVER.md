# Alan Academy: take over the whole project

Written on 27 December 2026 by Claude (called "the last AI" here), for the AI that now continues. The owner is Talha. **You do everything from here: finish Machine Learning, then the other courses, and also merging, testing and releasing.**

You started this project, so you know the app. This file tells you what has changed since, what is half finished, and what to do next.

**Newer than the rest of this file (27 December, evening):** Talha's order is now Deep Learning first, then the upgrade of Python Foundations. The Machine Learning drafts (11 to 15) wait.

**28 December, morning: two AIs work at the same time again (Talha's choice).** Claude in the first chat has **Machine Learning** (lessons 11 to 25: files `course/lessons/ml-*`, `course/plan_ml.md`). The other AI has **Deep Learning**, then the upgrade of **Data Science & Analysis** (Talha, 28 December), then **Python Foundations**. Machine Learning and Deep Learning are finished. Claude in the first chat now has **ML Engineering** and nothing else (`mle-*`, `course/plan_mle.md`; Talha, 29 December). Talha said on 29 December: one AI finished Deep Learning and works on Data Science now; another one did Python and Spark. So the first chat touches none of these. Artificial Intelligence is not given to anyone yet; a plan is ready in `course/plan_ai.md`. Please do not change each other's lessons. New in `qlib.py` (28 December): a coding answer that differs by one unit in the last digit (3 to 8 decimals) counts as right, because of rounding ties. Before every push: `git pull`, then take the next free number in `sw.js`, and rebuild only your own course's pages.
Deep Learning follows `course/deep/plan.md` (10 modules, 54 lessons), not the 24 lessons in section 6. A module is shown when its number is in `course/deep/release.json`.
Build only this course: `cd course && python3 shared/deep.py ../preview` (needs `pip install markdown`). Test it: `python3 tests/deep_test.py`, `course/shared/walk.py` and `node course/shared/pyodide_deep.mjs <slug>`.
Modules 3 to 10 use PyTorch, so their code is shown with real output and does not run in the browser.

**28 December, afternoon (Talha's decisions):** the name is **Cormandria**, and the front page "walk with Alan" is live (`welcome.html`, `welcome.css`, `js/welcome.js`, `js/gate.js`). This replaces section 7. After Deep Learning, the other AI works on the look of the site with Talha; Data Science waits for his word. Please write "Cormandria" and not "Alan Academy" in new texts for students.

## 1. Where everything stands

| Course | Live | What is left |
|---|---|---|
| Python Foundations | 27 of 27 | Upgrade to the new standard (section 5) |
| Data Science & Analysis | 22 of 22 | Upgrade to the new standard (section 5) |
| **Machine Learning** | **25 of 25** | complete |
| AI | plan written, no lessons yet, given to nobody | `course/plan_ai.md` |
| Deep Learning | new lessons not started | 24 lessons, plan in section 6 |
| ML Engineering | 1 of 14 | Lesson 1 is thin (1,775 words, no charts): rewrite it too |
| Apache Spark | done by another AI (Talha, 29 December; its lessons are not in this repository yet). Old plan and unfinished teaching version of the first chat: | `course/plan_spark.md`, `course/spark/` |

Live version: **v47** (`alan-v47` in `sw.js`). Everything is on `main`.

## 2. Half-finished work: Machine Learning lessons 11 to 15
They are in `course/lessons/`. A lesson with `"draft": true` in `meta.json`, or without all its files, is left out of the build. None of them is live, reviewed or voted on.

| Lesson | State on 27 December, 21:15 (Pakistan time) |
|---|---|
| 11 `ml-forest` Random forests | all files written; question bank passes; the writer had not finished its final checks |
| 12 `ml-boost` Gradient boosting | written; the writer's own checks pass |
| 13 `ml-tuning` Tuning and model selection | written; the writer's own checks pass |
| 14 `ml-imbalance` Imbalanced data | written; the writer's own checks pass |
| 15 `ml-calibration` Probabilities you can trust | written; the writer's own checks pass |

Run all checks on lesson 11 before the review. What each lesson must contain is in `course/review/plan-ml-11-to-15.md`.

## 3. What to do next, in this order
1. Run all checks on lesson 11, and correct what they show.
2. Let a reviewer who wrote nothing check lessons 11 to 15: facts, numbers, questions, projects, sources.
3. Council vote with ten roles (`course/review/COUNCIL.md`, change the lesson names). Fix everything marked MUST.
4. Remove `"draft": true`, build, test, release as v48. Write the votes into `course/owner-review.md`.
5. Machine Learning lessons 21 to 25 (plan in `course/plan_ml.md`), five at a time, with the same steps.
6. Then AI, Deep Learning, ML Engineering, Spark. The upgrade of Python and Data Science (section 5) has no fixed place yet: ask Talha. My advice was to do it before AI, because students start there.

## 4. What is new since you worked on it
- **`course/WRITING_GUIDE.md` is the standard for a lesson.** Where an older file differs, this one wins. Copy the structure of `ml-fit` and `ml-tree`.
- **Talha's skill, Expert Course Studio** (`expert-course-studio.skill`): writers, a separate reviewer, a council vote. We keep the website's lesson format, not the skill's page layout.
- New lines in `content.md`: `!key`, `!formula`, `!warn`, `!real`, `?write`, links, `>` quotes.
- `course/shared/qlib.py`: tests take the topics in turn and do not repeat a question while the bank has others. Dictionaries with number keys were marked wrong before; fixed.
- `course/shared/check.py` sends questions through JSON, as the page does.
- `course/shared/pyodide_check.mjs` runs a lesson in the browser's own Python. **Use it for every lesson.** It found errors that normal Python did not show.
- `course/shared/even_checks.py <slug>` shortens wrong answers in quick checks that are too long, so that length gives no clue. Read what it changed.
- `course/owner-review.md`: votes, and the open points for each level.
- `course/review/`: all reviewer and council reports, and the evidence for sources.
- Building again redraws pictures in some old lessons. If only the picture data changed, restore them: `git checkout -- preview/<file>` for ds-eda, ds-features, ds-pca, ds-prob, ds-quality, ds-sampling, ds-tests, ds-viz, project, charts. Not if you changed the lesson or the page itself.

## 5. Open points
1. **Python and Data Science** have no source lists, key-point boxes or written exam practice, and no council has read them. Python 20 to 24 are thin (1,500 to 2,000 words).
2. Questions still repeat in topic tests of charts, ds-sampling, ds-viz, errors, files, and a little in ds-tests: these topics need more templates.
3. Practice and exams use the same templates. Better: some that only the exam uses.
4. **Real data.** The hiring manager gave the lowest marks (70 and 74): all student projects look alike and use invented data. Plan: one open project per level with a real public data set and a written result.
5. Not in the app yet: level tests, placement test, daily review, portfolio, and project upload outside Python.
6. 20 of the 31 source links in lessons 6 to 10 were opened only by the writers.
7. Real students have not tried the new lessons. Talha was asked to find three to five, two of them beginners.

## 6. Deep Learning: suggested plan (24 lessons)

| Level | Lessons |
|---|---|
| 1 · Your first networks | 1 Neurons and the perceptron · 2 Activation functions and ReLU · 3 Loss, backpropagation and the training loop · 4 A first network in PyTorch · 5 Preparing data and batches |
| 2 · Training that works | 6 Optimisers: SGD, momentum, Adam · 7 Starting weights and vanishing gradients · 8 Dropout, normalisation and weight decay · 9 Finding faults in training |
| 3 · Images and sequences | 10 Convolutional networks · 11 Residual networks and modern CNNs · 12 Transfer learning and fine-tuning · 13 Recurrent networks (RNN) · 14 LSTM and GRU · 15 Attention and the Transformer |
| 4 · Modern models | 16 Pretrained language models · 17 Autoencoders and VAEs · 18 GANs · 19 Diffusion models · 20 Deep learning for medical images |
| 5 · Mastery | 21 Efficient deep learning · 22 Scaling and large training runs · 23 Interpretability and graph networks · 24 Capstone: reproduce a paper |

**PyTorch and PySpark do not run in the browser** (Pyodide 0.27.2: NumPy 2.0.2, pandas 2.2.3, SciPy 1.14.1, Matplotlib 3.8.4, scikit-learn 1.6.1). Let students build each idea in NumPy. Show the PyTorch or Spark code beside it as code to read (a block with three backticks and `text`), after you have really run it, with its real output.
The AI course comes before Deep Learning, so it must explain the few ideas about neural networks that it needs.

## 7. Decisions that wait for Talha
1. **New name for the app.** Last offer: Crownsmont (my first choice), Caesarford, Monarchmont, Clarenford. He wants a strong, royal, university-like name (as Oxford or Princeton) that nobody uses. In our search on 27 December: .com free, no exact match on the web, no YouTube or TikTok account with the exact name. **Not checked:** Instagram, Facebook (they need a login) and trademarks. He rejected: Gradient, Vector, Kairo, Tavenford, Harlbridge, Halkeley, Merrowford, Norringford, Regentford. Change the name nowhere before he decides.
2. **New home page.** The sample "walk with Alan" is a private page in his Claude account: https://claude.ai/artifact/5QSQjVKvy8B8hSBjGkDVRe . Its source is in the private zip. **Do not change the real home page until he clearly says yes.**

## 8. Rules from Talha
- **Never put keys on GitHub or anywhere public.** The repository is public. `answers.py`, `tests/solutions*`, passwords and tokens stay out. Before each commit, `git status --short | grep -c answers` must print 0.
- One app, one look: lessons live inside the app and use its design.
- Quality first, but no wasted time. He approved going on lesson after lesson without asking. Ask before anything that costs money, changes the database or touches other people.
- Write to him in short, simple English.
- Council members are agents. Never present them as real people.

## 9. The private zip
Talha has `alan-academy-private.zip`. **Never upload it to GitHub.** Inside:
- `answer-keys/`: put its `course` and `tests` folders over the repository. Git ignores these files.
- `sample-home-page/`: source of the sample (`src7.html`, built with `build7.py` into `site.html`). The original pose pictures of Alan are not included, because they are large; Talha made them and has them.
- `expert-course-studio.skill`

## 10. How to release
Build (`cd course && python build.py ../preview`), run `check.py`, `pyodide_check.mjs`, `walk.py`, `test3.py` and `tests/app_test.py`, raise the number in `sw.js`, update `HANDOVER.md` and `course/owner-review.md`, check that no key is staged, commit, push, deploy on Vercel, and look at the live site.

**What we learned the hard way**
- Automatic checks are not enough. In lessons that had passed them, the council found a project that failed on real ages, one that missed every rare fault, and questions with two right answers.
- Ten agents at once used up the usage limit. Five at a time worked.
- Test every project on realistic data: large numbers, rare cases, a constant column, a missing value.
