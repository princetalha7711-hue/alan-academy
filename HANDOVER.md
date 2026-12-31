# Alan Academy: handover

This is the starting point for anyone taking over the project. It explains what the app is, how it is built and run, what changed and why, what is waiting for the owner's decision, and what to do next. The technical notes for coding agents are in CLAUDE.md (architecture details, the full changelog, lessons learned); this file is the plain overview.

Owner: Talha (admin account `talha`). Last updated 30 December 2026.

## 1. What the app is

Alan Academy is a learning app for data science and AI, used in a web browser or installed on a phone. Students sign in with a username and password, study lessons in six tracks (Data Science & Analysis, AI, Machine Learning, Deep Learning, ML Engineering, Apache Spark), run Python in the browser, read books and research papers inside the app with understanding checks, and ask **Alan**, the AI tutor, for help at any point.

- Live app: https://alan-academy-ten.vercel.app
- Code: GitHub `princetalha7711-hue/alan-academy` (public; the answer keys are deliberately not in it, see section 7).

## 2. How it is built

- **No build step.** Plain HTML, CSS and JavaScript modules. `index.html` loads `js/app.js`, which holds every screen.
- **Lessons** are data files: `content/courses.js` lists the tracks and lessons; `content/long/<track>-l<level>.js` holds the 50 hand-written lessons (levels 1 and 2); `content/glance.js` holds each lesson's "At a glance" part. Lessons at levels 3 to 5 are drafted by Alan the first time someone opens them and saved for everyone, marked as an unreviewed AI draft.
- **Database and sign-in:** Supabase project `alan-academy` (id `rzwshsmoznrywekxwtrj`, Mumbai). Tables, security rules and changes are the numbered files in `supabase/`.
- **Server functions** (Vercel, folder `api/`): `alan.js` (talks to the AI model, holds Alan's instructions), `import.js` (stores arXiv papers), `feed.js` (articles and videos), `admin-reset.js` (password resets).
- **AI model:** Groq, `openai/gpt-oss-120b` with `openai/gpt-oss-20b` as backup.
- **Hosting:** Vercel project `alan-academy` (team `princetalha7711-7887`).

## 3. Running, testing and releasing

- Local preview: `python3 -m http.server` in the project folder.
- Content checks: `node tests/check.mjs`, then `OMP_NUM_THREADS=1 node tests/check_long.mjs content/long/*.js` (every exercise must pass with its answer and fail with its starter code).
- Before every release, open every screen with the screen-walk test (`gen/screenwalk.py` in the build workspace; it fails on any script error). Two real bugs once passed every other check.
- Release: commit, push to `main` on GitHub, deploy that commit to production on Vercel, check the live `sw.js` shows the new cache name, and raise the cache name (`alan-vNN` in `sw.js`) each release.
- Secret keys are added by the owner in Vercel. Never paste keys into chats or code.
- New-format lessons (section 5a) live in `course/` and are built separately:
  - `cd course && python3 build.py ../preview` writes `preview/<slug>.html` (text) and `preview/<slug>-data.js` for every finished lesson, plus `pf-lesson.js` (the engine) and `courses.json` (the course lists). The app's `viewStudy` shows them.
  - `python3 tests/app_test.py` opens every screen of the app as a sample student, with no internet and no real database. Run it before each release.
  - Question check for one lesson: `cd course/lessons/<slug> && PYTHONPATH=../../shared python3 questions.py`. Every question type is built 400 times; each coding answer must pass and each starter must fail. Run it from a scratch folder for lessons that write files (Files and modules).
  - Project check: `python3 project.py` in the lesson folder. It needs `answers.py`, the answer key, which is **not in git** (see section 7).
  - Student walk and test run, inside the real app: `python3 course/shared/walk.py [phone|laptop] [slug ...]` (every page) and `python3 course/shared/test3.py <slug> <subtopic>` (one topic test and both exams). Build into `preview/` first.

## 4. What changed recently, and why

Versions v1 to v14 (21 to 22 December) built the app, the six tracks, the library, Alan, the books shelf and the design. CLAUDE.md has the full list. The changes since then:

| Version | What changed | Why |
|---|---|---|
| v63 (30 Dec built, deployed live 31 Dec) | **Machine Learning rewritten as a full course** like Data Science/AI/ML Engineering/Deep Learning: 5 sections, 10 modules, 40 topics, 30 projects, 15 papers, placement, glossary (251 terms), tests inside lessons from encrypted server banks (99 banks, 3,980 questions; 594 banks / 23,760 questions in total, uploaded and verified). Reviewer [S..] source marks are hidden in the student view; the UMAP box is code to read with no Run button, and the slow search lessons (Modules 6 and 10) warn that running them in the browser can take a minute or more. Old 25-lesson links redirect to the nearest new lesson and old progress still counts. Placement cut scores are not set yet, so the placement lesson says the result is advisory only. Owner review and a real-student pilot are still pending; the course page says so, with no job/certificate promise. **Pushed to main and deployed live together with Data Science (v61) and AI (v62) on 31 Dec 2026 (alan-v63) after the owner's go.** | Owner: start with Data Science, Python, AI and ML following the expert-course-studio skill; ML was the old 25-lesson course. |
| v62 (30 Dec built, deployed live 31 Dec) | **Artificial Intelligence created as a full course** like Data Science/ML Engineering/Deep Learning: 5 sections, 10 modules, 40 topics, 30 projects, papers, placement, glossary (228 terms), tests inside lessons from encrypted server banks (99 banks, 3,980 questions; 495 banks / 19,780 questions in total, uploaded and verified). Reviewer [S..] source marks are hidden in the student view. AI had no old full-lesson slugs, so there are no redirects or old-progress mappings. Owner review and a real-student pilot are still pending; the course page says so, with no job/certificate promise. **Pushed and deployed live with Data Science (v61) and ML (v63) on 31 Dec 2026.** | Owner: start with Data Science, Python, AI and ML following the expert-course-studio skill; AI was plan-only. |
| v61 (30 Dec) | **Data Science rewritten as a full course** like Python/Spark/ML Engineering/Deep Learning: 5 sections, 10 modules, 40 topics, 30 projects, 15 papers, placement, glossary (216 terms), tests inside lessons from encrypted server banks (99 banks, 3,980 questions; 396 banks / 15,800 questions in total). Reviewer [S..] source marks are hidden in the student view. Old 22-lesson links redirect to the nearest new lesson and old progress still counts. Owner review and a real-student pilot are still pending; the course page says so, with no job/certificate promise. | Owner: start with Data Science, Python, AI and ML following the expert-course-studio skill; Data Science was the old 22-lesson course. |
| v60 (29 Dec, built locally; deployment by the coordinator after council) | **ML Engineering rewritten as a full course** like Python/Spark/Deep Learning: 5 sections, 10 modules, 40 topics, 30 projects, papers, placement, glossary (207 terms), tests inside lessons from encrypted server banks. Old roadmap links redirect to the nearest new lesson and old `mle-lifecycle` progress still counts. Owner review and a real-student pilot are still pending; the course page says so, with no job/certificate promise. | Owner: rewrite ML Engineering following the expert-course-studio skill; the old 17-lesson material failed the audit (`course/review/audit-mle-2026-12-29.md`). |
| v59 (29 Dec) | **Python and Apache Spark now display like Deep Learning**: course page by module, one lesson per topic with parts/pages, outline and stepper, boxes, figures with captions, quick review and tests inside the lesson, projects/papers/tests at each module end, placement and glossary lessons. Tests still come from the encrypted server banks (shuffled every sitting, marked on the server, answers only after submitting). Old links and old progress still work. | Owner: the courses had display issues; write them like Deep Learning. |
| v57 (28 Dec) | **Finished courses are now shown as finished.** Home, Courses, the course page and Progress count, open and continue the full lessons of Python, Data Science, Machine Learning and Deep Learning (`whole()` in js/app.js: every lesson of the course in preview/courses.json is open). The old short lessons stay in their own tab; other tracks switch by themselves when their last lesson opens. | Talha looks at it. |
| v56 (28 Dec) | **Machine Learning is complete: all 25 lessons are open.** New: forecasting, explaining models, Bayesian machine learning, theory and optimisation, capstone. Council passed with 84. | Apache Spark: plan in `course/plan_spark.md`; first the teaching version `minispark`, then lessons 1 to 4. |
| v55 (28 Dec) | **Deep Learning is complete:** Module 10 projects and test, Section 5 test and papers. All 65 pages are open. | The design with Talha; then Data Science on his word. |
| v54 (28 Dec) | **Machine Learning, lessons 16 to 20** (k-means, other clustering, maps, anomalies, recommenders): council passed with 84. 20 of 25 lessons are open. Drafts 21 to 24 are written, 25 is in work. | Lessons 21 to 25: review, council, release. Then Apache Spark. |
| v53 (28 Dec) | **Deep Learning, Modules 7 to 10, and the placement test:** all 54 lessons are open. Only "Module 10: projects and test" with the Section 5 test is still being written. | The last page of the course, then the design with Talha. |
| v52 (28 Dec) | **New front page and new name.** Talha's page "walk with Alan" is now the real front page, and the site is called **Cormandria** (logo: a C with stairs). Alan stays the tutor. The web address and all accounts are unchanged. | Talha looks at it and says what comes next. |
| v51 (28 Dec) | **Machine Learning lessons 11 to 15**, reviewed and passed by the council. Marking of coding answers accepts both results of a rounding tie (`_same` in `qlib.py`); all lesson data files were rebuilt for it. | ML lessons 16 to 20 are drafts under review. |
| v50 (28 Dec) | **Deep Learning, Section 3 (Modules 5 and 6):** 11 lessons on images and sequences, 6 example projects, tests and papers, checked by separate reviewers (agents). | Next section of the course. |
| v49 (27 Dec) | **Deep Learning, Section 2 (Modules 3 and 4):** 12 PyTorch lessons, 6 projects, tests and papers, checked by separate reviewers (agents). | Next section of the course. |
| v48 (27 Dec) | **Deep Learning, Section 1 (Modules 1 and 2):** 10 lessons, 6 projects, 2 module tests, the section test and 2 guided papers, checked by separate reviewers (agents). The course has its own source format in `course/deep/`; `course/shared/deep.py` turns it into normal lessons. Code boxes of these lessons share their variables. Tests use fixed banks of checked questions (10, 20 or 30 a time, no repeats until the bank is used up). | Owner: finish Deep Learning, then upgrade Python. |
| v47 (27 Dec) | **Machine Learning lessons 6 to 10**, reviewed and passed by the council. | ML lessons 11 to 15. |
| v46 (27 Dec) | **Machine Learning lessons 1 to 5** (new course page entry, plan in `course/plan_ml.md`), reviewed and passed by the council (`course/owner-review.md`). Boxes for key points, formulas, mistakes and real use; written exam practice; sources and a paper. **All courses:** a test now takes the topics in turn and does not repeat a question while the bank has others. Study time of the long lessons corrected to 3 to 5 hours. A lesson with `"draft": true` in meta.json is left out of the build. | ML lessons 6 to 10 are drafts under review. |
| v45 (27 Dec) | **Data Science lessons 13 to 22: the course is complete.** Fixed: answers that are dictionaries with number keys were marked wrong (`_norm` in qlib.py; check.py now sends questions through JSON as the page does), and a box plot in the Python charts lesson that failed in the browser. All lessons were run in real Pyodide 0.27.2 (`course/shared/pyodide_check.mjs`). | Other courses in the owner's order. |
| v44 (27 Dec) | Data Science lesson 12, data storytelling and dashboards: about 4,600 words, 3 explainers, 4 charts, 20 multiple-choice and 15 coding templates, project: the Monday report. | Next lesson in the owner's order. |
| v43 (27 Dec) | Data Science lesson 11, regression analysis and interpretation: about 5,200 words, 4 explainers, 4 charts, 21 multiple-choice and 14 coding templates, project: a rent report. One quick check in the Functions lesson no longer refers to "the last option" (the options are shuffled). | Next lesson in the owner's order. |
| v42 (26 Dec) | **Five major projects in Python Foundations** (`#/major/1` to `5`): 1 guided (solar power, which country next), 2 Alan interviews the student (AI model prices), 3 the student builds, Alan marks out of 100 (measles outbreak, target 80), 4 own project with strict marking (target 95), 5 independent work uploaded as Word + code (worth pursuing, effort, mark). Real public data in `data/`. Reminders: a card on Home, a "finish this first" message when a lesson of another course is opened (once an hour at most, the student can go on), and notifications on the device. | Owner's request: real, current problems, less help each time, strict feedback, and a push to finish before the next course. |
| v41 (26 Dec) | **Full lessons moved into the app.** They open at `#/study/<slug>` in the original lesson screen: top bar, outline, stepper, progress card, Alan, Sora and Inter fonts, the app's check cards and code boxes. The separate preview pages are gone (old links lead into the app). Course pages list the full course and the original short lessons under two tabs; Python Foundations has a tile on Courses; search finds full lessons; a finished lesson is saved to the student's account (`progress.lesson_id = study:<slug>`, no database change). Run buttons in dark code boxes are visible again (black on black before), and the old orange hover colour is gone. | Owner: the lessons opened in a completely different setup from the app. |
| v39–v40 (26 Dec) | Data Science lessons 8 (SQL), 9 (PCA) and 10 (feature selection). A `*` inside inline code, such as `COUNT(*)`, no longer disappears and turns the sentence italic; this repaired six live lessons. All 35 older lessons re-checked with the browser's exact library versions (`course/shared/check.py`): no failures. | Next lessons in the owner's order; the star bug was found while looking at the new pages. |
| v28–v30 (26 Dec) | The other 14 Python Foundations lessons deepened (new pages, 49 explainers, 9 figures); stderr shown in code boxes; build-time figures. | Owner: every topic needs far more material. |
| v25–v27 (26 Dec) | NumPy unit (6 lessons) and pandas unit (7 lessons) finished at full depth; inline code wraps on phones; code boxes get one extra line for the scrollbar. | Owner: every topic needs far more material. |
| v24 (26 Dec) | Animated step-by-step explainers in lessons; NumPy and pandas split into units of 6 and 7 lessons; NumPy lesson 1 rewritten at three times the depth. | Owner: lessons were far too short to learn NumPy and pandas. |
| v23 (26 Dec) | Course covers: the owner's four illustrations replace the drawn block-and-node covers for ML Engineering, Machine Learning, AI and Data Science (`img/course-<id>.webp`; Deep Learning and Spark keep the drawn covers until pictures are given). Lesson engine builds several courses with a roadmap; ML Engineering course started (lesson 1 live). | Owner's request. |
|---|---|---|
| v15 | The owner's 128 uploaded books given real titles, track and level, and shared; the school library grouped by track and level | The owner had uploaded them without sorting or sharing them |
| v16 | Search finds books and uploads; duplicate catalogue books hidden; every lesson starts with an "At a glance" part (definition, key terms, comparison table) | Search could not find books, books appeared twice, lessons lacked clear definitions |
| v17 | Smoother menus, tabs, loading and busy buttons | Owner asked for more professional motion, but only on things that already existed |
| v18 | Commercial books are restricted: students see them and ask the admin for access; the admin approves or declines with a note on the Book access page. Projects open again, written grading fixed, Alan rules for answer length, language and student wellbeing | Owner's request, plus fixes from an outside review that scored the app 59/100 |
| v19 | 322 quiz questions rewritten so the right answer is no longer usually the longest option, with an automatic check | The review found students could pass by picking the longest answer |
| v20 | Ten wrong facts in lessons corrected (for example the degree-15 polynomial error, DBSCAN settings, momentum, MLflow aliases, the antibiotic example) | Found by the review; every number was re-checked by running code |

v20 went live on 26 December 2026.

**v22 (26 December): the "White sneaker" look**, chosen by the owner from the design canvas: light paper, coat-black top bar and buttons, silver lines, blue for the part you are on, green for finished parts, Sora headings, and lesson parts shown as buttons. Course covers and interactive figures still use navy and gold.

**v21 (26 December): Alan's animated full body is in the app** as a small figure in the corner; tapping him offers Type, Speak to type and Talk with Alan (section 5b). The lesson sidebar now turns each opened part green. The microphone is allowed for the site.

**26 December 2026, after v20: all of Python Foundations in the new lesson format.** These lessons are live as preview pages and are not yet linked from the app's course list. Each deploy is a commit on `main`, deployed to production through the Vercel connector; the last one is commit 71c5757.

| Change | Why |
|---|---|
| The 16 Python Foundations lessons written in full: Running Python, Variables and types, Strings, Lists, Tuples and sets, Dictionaries, Conditions, Loops, Functions, Errors and debugging, Files and modules, Classes, NumPy, pandas, Charts, and a final Project (a clinic waiting-time study) | The owner found the old material vague and asked for every topic and subtopic in depth, with several examples, practice, tests and projects |
| One shared lesson engine in `course/shared/` (page, script, question library); each lesson is only `meta.json`, `content.md`, `questions.py`, `project.py` | So every new lesson reuses the approved format and the owner does not have to review the format again |
| Run fixed: a status light shows Python starting and ready; Python starts loading as soon as the page opens; after 60 s (150 s for lessons with data libraries) it shows an error and Run tries again | In the chat's sample page Run never finished, because that page cannot download Python. The real app can, and it now always tells the student what is happening |
| Reading examples can be edited and run, with "Undo my changes"; examples that are not real code show "Not code to run" and have no Run button | Owner's requests |
| Very short parts are joined to the part before; practice uses real-world tasks (clinic, pharmacy, bank, shop) | Fixes from the owner's review |
| Lessons can load NumPy, pandas and matplotlib (`"packages"` in meta.json), and charts drawn by a student's code appear under the output | Needed for lessons 13 to 16; checked live on the real site |
| Grading fixes: answers containing pairs, sets or numpy values are compared correctly; a check that crashes reports the error instead of breaking the test; checks can read what the code printed (`__out__`) | Found by the self-checks and student walks: correct answers were being marked wrong |
| No quick-check answer is the longest option | The same problem the v19 review found |

## 5. Work in review: samples, not yet in the app

The owner reviews a sample of each new feature before it goes into the app. The samples are private pages; their source is in `design/samples/`.

### 5a. New lesson format (now used by all of Python Foundations)

Owner's verdict: approved, with changes that have all been made. The working version is `course/` (section 3); `design/samples/lesson-lists/` is the earlier sample and is kept only for history. Live: https://alan-academy-ten.vercel.app/preview/running.html (the sidebar opens every lesson).

What a lesson now has, and why:
- **One short part at a time with Back and Next**, so students are not faced with a whole chapter at once.
- **Definitions in a dark box** with a gold edge, so they stand out from the explanation.
- **Several runnable examples** per idea and **quick checks** inside the reading.
- **Practice after each skill** with a **Next example** button: every example has new data, as many times as the student wants.
- **A test after every subtopic**: the student picks multiple choice, coding or both, and 3, 5 or 10 questions. Pass mark 80%, three tries, then the test locks for **1 hour**.
- **Two exams at the end of the topic**: one in the student's chosen format (5, 10 or 15 questions) and one with five real-world coding tasks. Pass mark 80%, three tries, then a **3-hour** lock. The topic only counts as done when both are passed.
- **Questions are generated, never a fixed bank.** Each question type builds a new real-world situation (clinic, pharmacy, courier, shop, airport) with new data, and the answer is worked out by running Python. A test prefers question types the student has not seen. The Lists lesson has 32 multiple-choice types and 12 coding types, each checked over 400 random versions.
- **A sidebar with the lesson's steps**, which folds away on computers and slides out on phones. A link at its top opens the course's lesson list, where finished lessons are green, the current one has a teal edge and the rest are white.
- **A mini project** checked by tests.

A finished lesson is saved to the account. Test results and locks are still kept in the browser (key `aa-<course>-<slug>`); they must move to the server, with exam questions built there, so students cannot clear a lock or read answers from the page.

The roadmap is the course page itself: levels and lessons in order, green when done, "Being written" for lessons not built yet.

**Deeper lessons and animated explainers (v24).** The owner found the lessons too short (NumPy was 1,550 words for the whole library). Every topic is being rewritten at several times the depth: how things work inside, more worked examples, real error messages, comparison tables, interview questions. NumPy and pandas are now units of 6 and 7 lessons (Python Foundations has 27 lessons). The NumPy unit is finished: 6 lessons, about 23,400 words, 26 explainers, 91 multiple-choice and 70 coding question types, each lesson with its own project (ward data, night-shift report, model features, sensor pipeline, vital-signs monitor, clinic planning tools). The pandas unit is finished too: 7 lessons, about 21,300 words, 27 explainers, 92 multiple-choice and 75 coding question types, each with its own project (loading the admissions file, the ward manager's questions, cleaning the export, model features, the management report, one table from four, the dashboard numbers). Checked in a real browser: Pyodide runs NumPy 2.0 and pandas 2.2.3; lesson text avoids anything that differs from pandas 3. 

**All of Python Foundations is now at the new depth (v28–v30):** 27 lessons, about 100,500 words, 102 explainers and 9 figures. The 14 lessons outside NumPy and pandas kept their checked question banks; new teaching pages were inserted before each topic's practice with `python3 shared/deepen.py lessons/<slug> additions/<slug>.md` (the `additions/` files are the source of those pages; the script refuses to run twice on a lesson). New in the engine: blocks that start with three backticks and `figure <caption>` run matplotlib at build time and embed the picture; code boxes now show error output (stderr) as well as printed output, so tracebacks, warnings and logging appear. Next, in the owner's order (26 December): Data Science, then Machine Learning, then Deep Learning, then ML Engineering lessons 2 to 14.

Explainers are step-by-step animations inside the lesson, with Back, Play/Pause and Next, a caption per step and a step counter. In `content.md` write a block that starts with three backticks and `anim <title>`; inside, Python calls `F(caption, P(label, array, hl=..., mark=..., ghost=...), O("+"), T("code line"))` once per step. The Python runs at build time with real numpy and pandas (`shared/animlib.py`), so every number shown is computed, never typed. Narrated video files are not possible from this workspace (the voice tools need the internet); the explainers do that job and can be stepped through at the student's pace. `shared/checklen.py lessons/*/content.md` flags quick checks whose right answer is the longest option.

**Several courses (v23).** `course/courses.json` lists each course: its name, short description, plan file and levels with `[number, title, slug]` for every lesson. `build.py` builds every lesson folder that exists and shows the rest as "being written". Lessons of a new course use a slug prefix (`mle-...`) and save progress under `aa-<course>-<slug>`; Python Foundations keeps `aa-pf-<slug>`, so nobody's saved progress was lost. To add a lesson: make `course/lessons/<slug>/` with the five files, run `python3 build.py out`, then the self-check, `shared/walk.py <slug>` and `shared/test3.py <slug> <subtopic>`, and copy `out/` into `preview/`.

**ML Engineering course (v23, being written).** 14 lessons in three levels (plan in `course/plan_mle.md`, roadmap in `courses.json`). Lesson 1, "What ML engineering is", is live at /preview/mle-lifecycle.html and linked from the ML Engineering track page ("New: full course with tests and roadmap"): the lifecycle, silent failures (drift, training-serving skew, leakage, feedback loops), model, business and system metrics, SLOs, percentile latency and error budgets; 11 multiple-choice and 8 coding question types; project: a daily health report for a prediction service. Lessons 2 to 14 still to write, in roadmap order.

### 5b. Alan's body and voice, and the course mind map

Source: `design/samples/alan-and-mindmap/`.

- **Alan button:** the owner's picture of Alan stands in the bottom-right corner. Tapping him offers three modes: Type, Speak to type, Voice conversation.
- **Animation:** the owner rejected a drawn version and wants his own picture animated. The picture is cut into layers (body, head, sleeve cuff, hand; `cut_layers.py`). In voice mode Alan walks in, waves and says "Hi! I am Alan", then the view zooms to head and shoulders. He blinks, his mouth opens with the sounds he speaks, and he nods, gestures and tilts his head while listening and thinking.
- **Voice:** the owner chose **Grok by xAI**. Plan: xAI text-to-speech for Alan's voice and xAI speech-to-text for the student (it handles Urdu), through a new server function, with the key in Vercel as `XAI_API_KEY` (the owner still has to create and add it). The sample uses the browser's own voice, because the key cannot be in a page. Note: `vercel.json` currently sends `Permissions-Policy: microphone=()`, which blocks the microphone; change it to `microphone=(self)` when voice is built.
- **Mind map:** the owner approved the round mind map (course in the centre, levels around it, lessons around each level), with progress colours and a lesson card that starts the lesson. It is not built into the app yet.

## 6. The big content rewrite (approved direction)

The owner found the lessons too short and vague (all of basic Python was one 263-word section). The plan, as approved in principle:

- Every lesson rewritten in the new format (section 5a): about 6,000 to 10,000 words, every subtopic taught, several examples, practice, tests, exams and a mini project.
- **New tracks:** Python Foundations (16 lessons, start here) and Maths for ML (8 lessons).
- **Machine Learning** grows to 25 lessons, so every model has its own (k-NN, Naive Bayes, SVMs, decision trees, random forests, boosting, clustering and more). **Deep Learning** grows to 24, with RNNs and LSTM/GRU as separate lessons. The other four tracks keep their lessons, each rewritten in full.
- Python Foundations is **done** (16 lessons, 26 December). The other tracks are next.
- About 158 lessons in all. Each is written, checked by a separate reviewer, and has every piece of code run before release.
- Order (changed by the owner on 27 December): Python Foundations, Data Science, Machine Learning, **AI**, Deep Learning, ML Engineering, Spark. One track at a time.
- The approved format (sidebar, parts, definition boxes, tests, exams, locks, progress colours) applies to every course, so later tracks do not need a separate review of the format.

## 7. Rules to keep

- **One app, one look.** Everything a student sees opens inside the app and uses its screens, `styles.css` tokens and components. Never build a separate page with its own header, fonts or colours. Before building a screen, open the nearest original one and compare the two side by side (`tests/appmock.py` runs the real app with a sample student).
- Keys and passwords: never ask for them in chat or write them in code. The owner adds keys in Vercel. Agents may not type passwords into sites.
- The Supabase service-role key is server-only.
- Answer keys (`tests/solutions.py`, `tests/solutions/`, and each new lesson's `course/lessons/<slug>/answers.py`) stay out of the public GitHub repo. The `answers.py` files exist only in the build workspace (`/home/claude/course/lessons/`) and must go into the release zip; back them up, or they have to be rewritten.
- New lessons: every code example must run on its own (each Run starts fresh), and file tasks must delete their output file first.
- Ask the owner before anything that reaches other people or cannot be undone, including each release and each database change.
- Never fetch, host or search pirated books (most GitHub book collections are). Only list them; free editions link to the author's or publisher's site. Alan may quote only openly licensed text.
- Owner's way of working: show a sample first, then build. **Before showing a sample, use it yourself as a student on a phone and a laptop and fix the clumsy parts**, so the owner is only judging whether he likes it.

## 8. Next steps, in order

**Major projects, what to know (v42).** Texts, target marks and marking points: `content/majors.js` (read by the browser and the server). Screens, code runner, uploads, reminders: `js/majors.js`. Marking: `api/_review.js`, two AI calls per submission; Alan judges each point as met, partly or missing and the app adds the marks. Data: `python3 tests/build_data.py` downloads it again; the quoted numbers are checked by `tests/majors_test.py`. Tests: `node tests/review.test.mjs` and `python3 tests/majors_test.py` (pretend Alan). The student's work is one `user_code` row per project (`major:<n>`); a mark reaching the target sets `progress` `major:<n>` to completed. No database change was needed. A student's own CSV stays on their device. **Limits:** marks come from the browser like every other score, so treat them as self-reported; notifications to a closed app work only where the browser supports periodic sync (installed app on Android, desktop Chrome and Edge). Daily push to every phone needs a new table, keys and a server job. Alan's real marking has not been tried with a real account yet: submit one good and one weak project and compare the marks.


**Data Science progress (26 December, end of session):** the course is 22 lessons in `course/courses.json` (plan in `course/plan_ds.md`). **All 22 lessons are done**: SQL, principal component analysis, feature analysis and selection, and the first seven: workflow, data quality and tidy data, EDA, honest charts, descriptive statistics and probability, distributions/sampling/confidence intervals, hypothesis testing and A/B tests. Each has about 5,000 to 6,500 words, explainers, worked charts, 17 to 19 multiple-choice and 12 to 14 coding templates, two exams and a mini project. Lessons 1 to 6 passed every check (page walk, exams at 100%, every example run). All seven passed every check: question bank on 400 seeds, project, every example, balanced quick checks, page walk on phone and computer, and both exams at 100%.

**One AI continues the whole project from 27 December: read `TAKEOVER.md` first.** The standard for a lesson is `course/WRITING_GUIDE.md`.

**Remaining work (29 December):** ML Engineering has been rewritten and built locally (v60, see the last section); council, bank upload and live deployment are the coordinator's next steps, then owner review and a real-student pilot. Data Science (v61), Artificial Intelligence (v62) and Machine Learning (v63) were pushed to main and deployed live together on 31 December 2026 (alan-v63); owner review and a real-student pilot remain pending for all three.

**Expert Course Studio (27 December).** The owner added this skill and wants every course checked and upgraded with it. The website keeps its lesson format; the skill's parts map to it like this: section = level, module = lesson, topic = part of a lesson. New markdown in `build.py`: `!key`, `!formula`, `!warn`, `!real` boxes, `?write | question | answer`, and links. Gaps found by counting (all courses, 27 December): no live lesson (Python 1-27, Data Science 1-22, ML Engineering 1) has a source list, key-point boxes or written exam practice. Thin lessons: `mle-lifecycle` (1,775 words, no charts or explainers) and Python 20-24 (1,500 to 2,000 words). Not in the app yet: module and section tests, placement test, daily review, research papers per level, portfolio, project upload and test for every course.
Order: 1) Machine Learning level 1 as the pilot, with a separate reviewer and the ten-role council; 2) the rest of Machine Learning; 3) add sources, key points, warnings and exam practice to Data Science, then Python; 4) the new app features. Council votes are made by agents, never present them as real people. Real students' feedback outranks them.

**Prompt to continue (paste into a new chat with this repo):**

> Read CLAUDE.md and HANDOVER.md in the alan-academy repo. Continue the course rebuild in `course/` in the owner's order. Data Science is finished. Write the Machine Learning course next (plan first: 25 lessons), in exactly the same format as `course/lessons/ds-regression` and `ds-story`: `content.md` (about 5,000 words; 5 topics, each split into pages with `---`, worked examples that run, `!def` boxes, `?check` quick checks with no `|` inside the text, 4 to 6 ```anim explainers and ```figure charts where useful, a `drill | <topic>` at the end of each topic, mistakes, summary with interview questions, exam and project sections), `meta.json` (with `packages` for pandas/scipy/matplotlib when used), `questions.py` (about 18 multiple-choice and 13 coding templates; compute expected answers with `ev(setup, expr)` so they match pandas exactly; no ties when order matters), `project.py` and `answers.py` (answers stay out of git). For each lesson run: `shared/check.py <slug> show` (question bank, project, every example, quick checks, packages) and compare every number in the text with the output, `build.py`, `walk.py <slug>` and `test3.py <slug> <topic>`. Deploy every one or two lessons (build into `preview/`, run `python3 tests/app_test.py`, bump the cache name in `sw.js`, commit, push, Vercel `create_deployment` from git). Update HANDOVER.md and CLAUDE.md after each batch, and update HANDOVER.md again when the Data Science course is finished. Then do Deep Learning and ML Engineering lessons 2 to 14 the same way. Don't wait for approval between lessons; the owner approved this.

1. Python Foundations is done at the new depth. The owner set the order for the rest on 26 December: **Data Science & Analysis first, then Machine Learning, then Deep Learning, and only then ML Engineering lessons 2 to 14** (lesson 1 is live). **Changed on 27 December: AI comes straight after Machine Learning, before Deep Learning.** Spark is last. Each course is rebuilt in the new lesson format in `course/` (same depth as Python Foundations: topics split into short pages, explainers, figures, quick checks, coding practice with fresh data, topic tests, exam, mini project). This file is updated when each course is finished. The owner has said to go ahead without asking for each lesson.
2. Done in v41: Python Foundations is on the Courses page and the lesson engine runs inside the app.
3. Save results, locks and exam questions on the server instead of in the browser, so students cannot clear a lock or read answers from the page. This needs a new database file, which the owner must approve before it is applied. Remove the reset link at the same time.
4. Switch Alan's voice to Grok (xAI) once the owner adds `XAI_API_KEY` (his body, the three modes and the microphone are done in v21); build the mind map for each course.
5. Later items from earlier reviews: a school join code and sign-up limits, the remaining exercise-test gaps (dl-1-3, dl-1-4, mle-1-3), lesson drafting locks, backups, account deletion and a privacy link.
6. Teaching videos per topic: only when the owner asks.

## 2026-12-29: Python and Apache Spark replaced (v58, owner chose live deployment)

The owner chose to replace Python Foundations and the old Apache Spark track with the new
Expert Course Studio courses and deploy live to main, after being told owner review and a
real-student pilot are still pending (the course pages say so honestly; no job/certificate
promise). Each new course: 5 sections, 10 modules, 40 topics, 30 projects, papers,
glossary, placement test (parts = Modules 1-4, 80% to pass a part, stop at first fail).

- Content: `tools/build_nc.py` builds `content/nc/<python|spark>/*.json` + `img/nc/` SVGs
  from the course source. `js/ncourse.js` renders topics (::: boxes with labels, dark
  mode, [S..] marks hidden, diagram tap-to-zoom, phone table/code scroll, glossary from
  every topic). Routes `#/course/<python|spark>` and `#/ncourse/...`. Progress keys
  `nc:<course>:m<m>:t<t>`; old `study:<pf-slug>` / `sp-*` progress rows are orphaned
  (harmless, no migration). Major projects kept, reattached to Python.
- Question banks (7,840: Python 3,980, Spark 3,860) are NOT in this public repo.
  `tools/upload_banks.py` encrypts each bank (AES-256-GCM) into Supabase
  `generated_lessons` rows `bank:<bankId>` (198 rows; that table is student-readable,
  hence encryption). `api/course.js` decrypts server-side with Vercel env
  `COURSE_BANK_KEY`, shuffles question AND option order fresh every sitting/retake,
  scores server-side, records `quiz_attempts`. The key file `.course-bank-key` is
  gitignored; its value must be set as the Vercel env var before deploy, never committed.
  `supabase/006_course_banks.sql` documents this and a future service-only table.
- Removed: pf lessons/preview/additions/plan, old spark long lessons/glance/lessons-b
  entries, `course/spark`, `course/plan_spark.md`. Kept `preview/pf-lesson.js` (generic
  engine for ds/ml/mle/dl). `course/build.py ../preview` rebuilt clean (ds 22, ml 25,
  mle 17, dl 65; no pf).
- Checks: `node tests/check.mjs`, `node tests/course_api_test.mjs`,
  `python3 tests/nc_test.py` (phone width), `python3 tests/app_test.py` — all pass.
  Not yet verified: live deployment, real phone/dark mode, pilot feedback, owner review.

## 2026-12-29: ML Engineering rewritten (v60, built locally, not yet deployed)

The old ML Engineering material (17-lesson roadmap in `course/plan_mle.md`, one live
lesson `mle-lifecycle`, untrusted partial drafts in `course/lessons/mle-*`) failed the
expert-course-studio audit in `course/review/audit-mle-2026-12-29.md` and was rewritten
from scratch. The new course source is `~/workspace/courses/ml-engineering/`
(5 sections, 10 modules, 40 topics, 3 projects per module, papers per section,
placement test for Modules 1-4, glossary of 207 terms, 3,980 questions).
Owner review and a real-student pilot are still pending; the course page and the
placement lesson say so honestly and promise no job or certificate.

- Build: `python3 tools/build_mle.py` (wrapper over `tools/build_python_spark.py`,
  which now also knows the `mle` course; building MLE alone never touches the
  Python/Spark files or their `preview/courses.json` entries). Output:
  `preview/mle-start`, `mle-m<M>-t<T>`, `mle-m<M>-end`, `mle-glossary` (52 lessons,
  Deep Learning display: parts/pages, outline/stepper, callout boxes, figures with
  captions, collapsible model answers, styled [S..] marks and a Sources part),
  figures in `preview/mle/m<M>/`, quiz pictures in `preview/mle/img/`, and only the
  `mle` entry of `preview/courses.json` (10 levels). Do NOT use `course/build.py`
  for this course: it overwrites `preview/courses.json` from the old roadmap.
- Code: all 40 topics are browser-runnable (45 Python boxes, shared namespace,
  packages derived from imports: numpy/pandas/scipy/scikit-learn/joblib as needed).
  Docker/CI/FastAPI/pytest/LLM/distributed snippets are fenced text/yaml/dockerfile
  in the source and render as plain code to read with real output, never a Run button.
- Question banks (3,980) are NOT in this public repo. Lesson data holds bank ids only
  (`BANKS={}`): `mle:m<M>:t<T>:test|review`, `mle:m<M>:module`, `mle:s<S>:section`,
  `mle:placement:part<1-4>` (99 banks). `api/course.js` accepts `mle` ids and decrypts
  AES-256-GCM rows `bank:<bankId>` in Supabase `generated_lessons` server-side,
  shuffling and scoring there; answers appear only after submitting. Uploading the
  MLE banks still has to be done by the coordinator (see
  `course/review/mle-deploy-manifest.md` for the exact command and approvals);
  `tools/upload_banks.py` now knows `mle` (with a `--course` option) and a
  local `--course mle --dry-run` passed (99 rows, 3,980 questions, decrypt
  probe OK). The key file is NOT in this tree; it is only in
  `~/workspace/alan-academy/.course-bank-key`, so the coordinator must pass
  `--key-file` pointing there or the tool would generate a new key and orphan
  the existing Python/Spark banks.
- App: `mle` joined the server-bank courses in `js/app.js` (course page, catalogue,
  search, continue/next, placement + glossary links, no short-lessons tab). The 17 old
  roadmap slugs redirect to the nearest new lesson (`OLD_MLE`), old `#/ncourse/mle/...`
  links redirect too, and a completed `study:mle-lifecycle` progress row counts as
  `mle-m1-t1` completed. No progress is deleted; the old drafts and
  `preview/mle-lifecycle.html` are left in place.
- `sw.js` cache bumped to `alan-v60`.
