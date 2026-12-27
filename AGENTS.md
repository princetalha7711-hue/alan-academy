# Instructions for AI agents working on Alan Academy

Read `HANDOVER.md` (plain overview) and `CLAUDE.md` (technical notes, changelog, lessons learned) first. Update both after every batch of work.

**Two AIs share this work. If Talha gave you `SECOND_AI.md`, follow that file first.** The present standard for a lesson is `course/WRITING_GUIDE.md`.

## Your task
Rebuild the courses in the lesson format in `course/`, in the owner's order:
1. Data Science & Analysis is finished (22 lessons)
2. Machine Learning, 3. AI, 4. Deep Learning, 5. ML Engineering lessons 2 to 14, 6. Spark

The owner has approved continuing lesson after lesson without asking. Ask before anything that touches other people, costs money, or changes the database.

## Setup
- Python 3.11+ with numpy, pandas, matplotlib, scipy, and Playwright with Chromium (`pip install playwright && playwright install chromium`) for the page and exam checks.
- **Answer keys are not in git** (the repo is public). The owner will give you `answer-keys.zip`. Unzip it and put each `course/lessons/<slug>/answers.py` in place (and `tests/solutions*`). Never commit them: they are in `.gitignore`; check `git status --short | grep -c answers` is 0 before every commit.
- Never put keys or passwords in files or commits. Secrets live in Vercel environment variables.

## The lesson format
Copy the structure of `course/lessons/ds-workflow` to `ds-tests` exactly. Each lesson folder has:
- `content.md`: about 5,000 words in 5 topics. `=== id | Title` starts a section, `---` splits pages, `!def Term | text` definitions, `?check | question | o1 | o2 | o3 | o4 | right_index | why` quick checks (no `|` inside the text; write "given" instead of P(A | B)), runnable ```python blocks, ```anim explainers (see `shared/animlib.py`: `F`, `P`, `O`, `T`), ```figure matplotlib charts, `drill | <topic>` at the end of each topic, then mistakes, summary with interview questions, `exam | topic` and `project | x` sections. In tables, write `\|` for a literal pipe.
- `meta.json`: num, slug, title, h1, learn, subs (topic ids), `packages` (pandas, scipy, matplotlib if the lesson's code uses them, or Run fails in the browser), exam_intro, project_title, project_ok.
- `questions.py`: about 18 `@mcq_t` and 13 `@code_t` templates using `shared/qlib.py`. Compute expected answers by running the same library call the student uses (`ev(setup, expr)` = `eval(run(setup, expr))`); the browser runs pandas 2.2 / numpy 2.0, so compare dtype kinds, not names; avoid ties when an order or top value is asked.
- `project.py` (PROJECT_TESTS, STARTER) and `answers.py` (REFERENCE, gitignored).

## Checks for every lesson (all must pass)
`python course/shared/check.py <slug> show` does steps 1 to 4 at once and prints every example's output. Use the library versions named at its top.
Run from `course/`:
1. `cd lessons/<slug> && PYTHONPATH=../../shared python3 questions.py` → "all good" (400 seeds)
2. Project: REFERENCE passes PROJECT_TESTS, STARTER fails them
3. Execute every ```python block of `content.md`; only deliberate error demos may crash; numbers quoted in the text must match the output
4. `python3 shared/checklen.py lessons/<slug>/content.md` prints nothing (the right answer must not be the longest option)
5. `rm -rf out && python3 build.py out`
6. `python3 build.py ../preview`, then `python3 shared/walk.py <slug>` → ALL GOOD on phone and laptop
7. `python3 shared/test3.py <slug> <topic>` → 100% three times
8. `python3 ../tests/app_test.py` → all screens fine
9. Look at screenshots of the lesson next to an original lesson (`#/lesson/ds-1-1`). Lessons live inside the app and use its look; never make a separate page or style.

## Deploying
1. Build into `preview/` (step 6)
2. Bump the cache name in `sw.js` (`alan-vNN`)
3. Commit, push to `main`
4. Deploy the commit to production on Vercel (project `alan-academy`, team `princetalha7711-7887`), via a Vercel connector, the Vercel CLI, or Git auto-deploy if the owner has turned it on
5. Wait 30 to 60 s; check `https://alan-academy-ten.vercel.app/#/study/<slug>` loads and a Run button works

Deploy every one or two lessons, and update HANDOVER.md when each course is finished.
