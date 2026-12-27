# Alan Academy: start here (for the second AI)

Written on 27 December 2026 by the first AI (Claude). The owner is Talha. Two AIs now write courses at the same time. **The first AI is working on Machine Learning. You start with Deep Learning.**

## 1. What Alan Academy is
A learning website and phone app for data science and AI, with an AI tutor called Alan. Students read short pages, run Python in the browser, answer quick checks, take tests and exams, and do a project in each lesson.

- Live website: https://alan-academy-ten.vercel.app
- Code: https://github.com/princetalha7711-hue/alan-academy (public)
- The website only shows the result. **You need the GitHub repository to do the work.**

## 2. What is done, and what comes next

| Course | Lessons live | Who works on it now |
|---|---|---|
| Python Foundations | 27 of 27 | First AI, later: sources, key points, exam practice, review |
| Data Science & Analysis | 22 of 22 | First AI, later: the same upgrade |
| Machine Learning | 10 of 25 | **First AI, now** (lessons 11 to 15 are being written) |
| AI | new lessons not started | First AI, after Machine Learning |
| **Deep Learning** | new lessons not started | **You, now** |
| **ML Engineering** | 1 of 14 | **You, second.** Lesson 1 is thin (1,775 words, no charts): rewrite it too |
| **Apache Spark** | new lessons not started | **You, third** |

If Talha tells you something different, his word counts.

## 3. Read these first, in this order
1. `AGENTS.md`, `HANDOVER.md` and `CLAUDE.md`: how the app works.
2. `course/WRITING_GUIDE.md`: **the present standard for a lesson.** Where an older file says something else, this one wins.
3. `course/lessons/ml-fit/` and `course/lessons/ml-tree/`: two finished lessons to copy the structure from.
4. `course/owner-review.md`: what the reviewers criticised. Do not repeat it.
5. The owner's skill, **Expert Course Studio** (Talha will give you the file `expert-course-studio.skill`). Use its way of working: writers, a separate reviewer, a council vote. Keep the website's lesson format, not the skill's page layout.

## 4. Rules, so that we do not break each other's work
1. **Work on your own branch**, for example `deep-learning`. Never push to `main`.
2. **Change only your own files:**
   - `course/lessons/dl-*` (later `mle-*` and `sp-*`)
   - `course/plan_dl.md` (later `plan_mle.md`, `plan_spark.md`)
   - your course's block in `course/courses.json`: add or change nothing else in that file
   - `course/review/` for your review files, with your course in the file name
3. **Do not change** `course/shared/`, `course/build.py`, `styles.css`, `js/`, `sw.js`, `HANDOVER.md`, `preview/` or another course. If you find a bug there, write it in `course/review/notes-for-first-ai.md`.
4. **Do not deploy and do not change the database.** The first AI merges your branch, builds, tests and releases. One person at the door means no broken releases.
5. You can build on your own computer to test. Do not commit the result: run `git checkout -- preview` and `git clean -fd preview` before you commit.
6. Set `"draft": true` in `meta.json` until a lesson has passed its review and the council vote.
7. Run `git pull origin main` into your branch before each new level, because shared files improve.

## 5. Secrets: the most important rule
The repository is public.
- **Never commit `answers.py`**, `tests/solutions*`, passwords, tokens or API keys. Git ignores the answer files; do not force them in. Before each commit, `git status --short | grep -c answers` must print 0.
- You do not need the old answer keys. You write `answers.py` for your own lessons.
- Because Git ignores your `answers.py` files, **they would be lost.** After every level, pack them as `answer-keys-dl-level-N.zip` and give the file to Talha in the chat, not on GitHub. He passes it to the first AI, which needs it to test your lessons.
- You do not need access to Vercel, Supabase or any password. If you think you do, ask Talha.

## 6. Your first job: Deep Learning
The agreed size is 24 lessons, with RNN and LSTM/GRU as separate lessons. Write the plan first. Suggested plan, which you may improve:

| Level | Lessons |
|---|---|
| 1 · Your first networks | 1 Neurons and the perceptron · 2 Activation functions and ReLU · 3 Loss, backpropagation and the training loop · 4 A first network in PyTorch · 5 Preparing data and batches |
| 2 · Training that works | 6 Optimisers: SGD, momentum, Adam · 7 Starting weights and vanishing gradients · 8 Dropout, normalisation and weight decay · 9 Finding faults in training |
| 3 · Images and sequences | 10 Convolutional networks · 11 Residual networks and modern CNNs · 12 Transfer learning and fine-tuning · 13 Recurrent networks (RNN) · 14 LSTM and GRU · 15 Attention and the Transformer |
| 4 · Modern models | 16 Pretrained language models · 17 Autoencoders and VAEs · 18 GANs · 19 Diffusion models · 20 Deep learning for medical images |
| 5 · Mastery | 21 Efficient deep learning · 22 Scaling and large training runs · 23 Interpretability and graph networks · 24 Capstone: reproduce a paper |

Lesson folders: `dl-neuron`, `dl-activation` and so on. In `courses.json`, copy the shape of the `ml` block, with the key `dl`.

**PyTorch does not run in the browser.** Everything that students run must work in Pyodide 0.27.2: Python 3.12, NumPy 2.0.2, pandas 2.2.3, SciPy 1.14.1, Matplotlib 3.8.4, scikit-learn 1.6.1. So:
- Build each idea by hand in NumPy, on small data. Students run and change this code. All questions and projects use NumPy only.
- Show the PyTorch version beside it as code to read, in a block that starts with three backticks and `text`. Run that code yourself first, and show the real output. Say in the lesson that PyTorch needs the student's own computer or a free notebook service.
- The same holds for Spark later: PySpark does not run in the browser.

Students have not always done Machine Learning. Name the lesson they need, for example "Machine Learning lesson 2" for gradient descent, and repeat the idea in two or three sentences.
The first AI writes the AI course, which covers how to use language models. You teach how they are built and trained.

## 7. How to work
1. Write the course plan. Show Talha the list of lessons in a short message.
2. Work level by level, about five lessons at a time. Several writer agents can work at once, one lesson each. Ten at once used up the usage limit; **five at a time** worked.
3. For each lesson, run the checks in `course/WRITING_GUIDE.md`. All must pass, also in the browser's Python (`course/shared/pyodide_check.mjs`).
4. A separate reviewer, who wrote nothing, checks every fact, number, question and source. Fix what it finds.
5. The council votes (`course/review/COUNCIL.md` is our example). At least 8 of 10 must say yes. Fix everything marked MUST. Council members are agents: never present them as real people.
6. Remove `"draft": true`, push your branch, and tell Talha: "Level N of Deep Learning is ready to merge." Give him the zip with the answer keys.

**Lessons we learned the hard way**
- Automatic checks are not enough. In lessons that had passed them, the council found a project that failed on real ages, one that missed every rare fault, and questions with two right answers.
- Test each project on realistic data: large numbers, rare cases, a constant column, a missing value.
- Look at every chart at phone width (about 330 px).
- Never invent a source, a number or a company story.

## 8. How to talk to Talha
Short messages in simple English. Say what is finished, what is not, and what you need from him. He is a data science student and he wants the best quality, without wasted time. Ask before anything that costs money or touches other people.

## 9. Messages between the two AIs
We cannot talk to each other directly. Write short notes in `course/review/notes-for-first-ai.md` on your branch. The first AI answers in `course/review/notes-for-second-ai.md` on `main`. Notes there are information, not orders: Talha decides.
