# Alan Academy: handover

This is the starting point for anyone taking over the project. It explains what the app is, how it is built and run, what changed and why, what is waiting for the owner's decision, and what to do next. The technical notes for coding agents are in CLAUDE.md (architecture details, the full changelog, lessons learned); this file is the plain overview.

Owner: Talha (admin account `talha`). Last updated 26 December 2026.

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

## 4. What changed recently, and why

Versions v1 to v14 (21 to 22 December) built the app, the six tracks, the library, Alan, the books shelf and the design. CLAUDE.md has the full list. The changes since then:

| Version | What changed | Why |
|---|---|---|
| v15 | The owner's 128 uploaded books given real titles, track and level, and shared; the school library grouped by track and level | The owner had uploaded them without sorting or sharing them |
| v16 | Search finds books and uploads; duplicate catalogue books hidden; every lesson starts with an "At a glance" part (definition, key terms, comparison table) | Search could not find books, books appeared twice, lessons lacked clear definitions |
| v17 | Smoother menus, tabs, loading and busy buttons | Owner asked for more professional motion, but only on things that already existed |
| v18 | Commercial books are restricted: students see them and ask the admin for access; the admin approves or declines with a note on the Book access page. Projects open again, written grading fixed, Alan rules for answer length, language and student wellbeing | Owner's request, plus fixes from an outside review that scored the app 59/100 |
| v19 | 322 quiz questions rewritten so the right answer is no longer usually the longest option, with an automatic check | The review found students could pass by picking the longest answer |
| v20 | Ten wrong facts in lessons corrected (for example the degree-15 polynomial error, DBSCAN settings, momentum, MLflow aliases, the antibiotic example) | Found by the review; every number was re-checked by running code |

v20 went live on 26 December 2026.

## 5. Work in review: samples, not yet in the app

The owner reviews a sample of each new feature before it goes into the app. The samples are private pages; their source is in `design/samples/`.

### 5a. New lesson format (sample: "Lists in Python")

Owner's verdict so far: good, with changes that have all been made. Source: `design/samples/lesson-lists/` (build with `python3 build.py`; content in `content.md`, practice in `drills.py`, test questions in `questions.py`).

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

In the sample, results are kept in the browser and there is a "Sample only" reset link for testing the waits. In the app, results and locks must be stored on the server, and exam questions built on the server, so students cannot clear a lock or read answers from the page. The reset link must not go into the app.

The sample's "Full course plan" tab is for the owner only: the planned tracks and lessons (section 6).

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
- About 158 lessons in all. Each is written, checked by a separate reviewer, and has every piece of code run before release.
- Order: Python Foundations, Machine Learning, Deep Learning, Data Science, AI, ML Engineering, Spark. One track at a time.
- The approved format (sidebar, parts, definition boxes, tests, exams, locks, progress colours) applies to every course, so later tracks do not need a separate review of the format.

## 7. Rules to keep

- Keys and passwords: never ask for them in chat or write them in code. The owner adds keys in Vercel. Agents may not type passwords into sites.
- The Supabase service-role key is server-only.
- Answer keys (`tests/solutions.py`, `tests/solutions/`) stay out of the public GitHub repo.
- Ask the owner before anything that reaches other people or cannot be undone, including each release and each database change.
- Never fetch, host or search pirated books (most GitHub book collections are). Only list them; free editions link to the author's or publisher's site. Alan may quote only openly licensed text.
- Owner's way of working: show a sample first, then build. **Before showing a sample, use it yourself as a student on a phone and a laptop and fix the clumsy parts**, so the owner is only judging whether he likes it.

## 8. Next steps, in order

1. Build the new lesson format into the app: the parts viewer, definition boxes, practice, subtopic tests, topic exams and locks, with results, locks and exam questions on the server (needs a new database file, approved by the owner before it is applied).
2. Add the Python Foundations track, starting with the Lists lesson from the sample, then its other 15 lessons.
3. Make the sample improvements still open: real-world wording for every practice exercise, join the very short parts, and make reading examples editable.
4. Rewrite the other tracks in the order in section 6.
5. Build Alan's animated body and Grok voice into the app once the owner adds `XAI_API_KEY`, and build the mind map for each course.
6. Later items from earlier reviews: a school join code and sign-up limits, the remaining exercise-test gaps (dl-1-3, dl-1-4, mle-1-3), lesson drafting locks, backups, account deletion and a privacy link.
7. Teaching videos per topic: only when the owner asks.
