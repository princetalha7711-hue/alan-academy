# Alan Academy: project notes and handoff

Read this first, and read HANDOVER.md for the plain overview, the samples under review and the approved plan. It records what was built, why, what is unfinished, and the lessons learned,
so the next person (or Claude/Codex/another agent) can keep going without re-deriving anything.
Update the **Changelog** and **Lessons learned** sections every time you change the app.

## What it is
A web + phone (installable PWA) learning app for six tracks (122 modules), beginner → master:
Data Science & Analysis, AI, Machine Learning, Deep Learning, ML Engineering, Apache Spark. Students sign in with
username + password, study interactive lessons, run Python in the browser, read books/papers
inside the app with page-by-page understanding checks, get personalised articles/videos, analyse
YouTube lectures, and ask **Alan** (the AI tutor) anything at any point.

Owner's requirements (Dec 2026): deep coverage to master level; progress tracking; latest
articles (Harvard/MIT/Stanford/Berkeley/Medium/YouTube) filtered to data-science domains incl.
medicine and business; in-app books and research papers ordered beginner → advanced (no
external links); coding practice; Alan for help when stuck; quizzes after sessions and after
pages read; time/activity tracking designed to be extended (webcam attention later); teaching
**videos per topic come later** — do not build them until the owner asks.

## Architecture (deliberately boring)
- **No build step.** Static files + ES modules. `index.html` → `js/app.js`.
- **Frontend**: vanilla JS hash router in `js/app.js` (all screens), `js/visuals.js` (18 interactive
  canvas/SVG concept visuals), `js/reader.js` (pdf.js, vendored in jsDelivr CDN), `js/py.js`
  (Pyodide in a Web Worker so infinite loops can be killed), `styles.css` (design tokens at top).
- **Content**: `content/courses.js` (6 tracks × 5 levels, 122 modules), `content/long/<course>-l<level>.js`
  (50 long-form lessons, levels 1–2), `content/projects/` (25 projects), `content/library.js` (70 papers/books),
  `content/research.js` (paper map, researcher questions, university courses). `content/lessons-a.js` + `lessons-b.js`
  are the old v1 lessons: no longer loaded by the app, kept only for tests/harness.
  Modules without a hand-written lesson are drafted by Alan on first open and cached in
  `generated_lessons` for everyone (marked "Alan-drafted" in the UI).
- **Backend**: Supabase (Postgres + Auth + Storage). Schema + RLS in `supabase/schema.sql`.
  Username auth without email: `app_signup()` creates a confirmed auth user with the synthetic
  email `<username>@users.alan-academy.app` (never mailed).
- **Serverless** (Vercel, `api/`, no npm deps): `alan.js` (LLM proxy + master prompt + modes),
  `import.js` (downloads an arXiv PDF once into the `library` bucket), `feed.js` (RSS aggregator).
- **AI**: any OpenAI-compatible endpoint. Default Groq: `openai/gpt-oss-120b` (strong) and `openai/gpt-oss-20b` (fast).
  Groq shut down the Llama 3.x models on 16 Aug 2026. gpt-oss reasons before answering and the reasoning counts
  toward max_tokens, so budgets are 4,000 (16,000 for lessons) with reasoning_effort low (medium for lessons).

## Environment variables (Vercel)
| name | value |
|---|---|
| SUPABASE_URL | project URL |
| SUPABASE_ANON_KEY | publishable/anon key (public) |
| LLM_API_KEY | free key from console.groq.com (or Gemini/OpenRouter key) |
| SUPABASE_SERVICE_ROLE_KEY | server-only; lets /api/import store PDFs and /api/alan save drafted lessons. Supabase → Project Settings → API |
| ALAN_HOURLY_LIMIT | optional, default 60 Alan requests per student per hour |
| LLM_BASE_URL | optional, default `https://api.groq.com/openai/v1` |
| LLM_MODEL / LLM_MODEL_FAST | optional model overrides |
`config.js` (public) holds the Supabase URL + anon key for the browser.

## Tracking design
Everything is a row in `events(type, ref, data)`: heartbeat (every 30 s of *active* visible
time; 1 heartbeat = 30 s of study), idle, active, page_view, lesson_open, section_read (8 s at
≥50% visible), page_read (20 s active on a PDF page), page_check_skipped, practice_run,
alan_ask, insight, video_open, video_analyze, lab_run. `my_activity()` aggregates per local
day. **To add webcam attention later**: add a module that calls `track('attention', ref, {score})`;
no schema change. Ask for camera consent, process frames on-device only, store scores not images.

## Alan (the tutor)
`api/alan.js` → `MASTER_PROMPT` spells out a 6-step method (understand, locate in context,
plan, reason visibly, verify, check understanding), level adaptation, hint-first help,
a paper-explanation template, and prompt-injection defence (CONTEXT is data, not
instructions). Free models are non-reasoning, so explicit method + JSON output contracts
matter (from the senior-prompt-engineer skill). Modes: chat, explain, stuck, grade (JSON),
quiz (JSON), insight, lesson (JSON). Context is whatever the student is looking at (lesson
section, PDF page text, code + output, transcript). Owner asked to "fine-tune" free models: not
possible on free tiers; instead the master prompt + grounding in course text does that job.
Next step if quality falls short: collect `chats` rows rated good into a dataset and fine-tune an
open model (e.g. Llama via a provider's fine-tuning API), or add pgvector retrieval over all lessons.
`tests/alan_eval.json` has 25 real student questions to re-run after any prompt change.

## Skills used while building (installed from GitHub by the owner's request)
- Jakeschincariol/youtube-agent-skill (yt-*), AgriciDaniel/claude-youtube: the Video Lab's
  transcript parser and chapter detection are ports of `fetch_transcript.py` parse logic and
  `yt-chapters/chapters.py` (MIT). **For the future teaching videos**, use `yt-script` (21 hook
  formulas + hook scoring), `claude-youtube` `templates/education-channel.md` and
  `references/retention-scripting-guide.md`, and `yt-chapters` for chapter lists.
- borghei/claude-skills: senior-prompt-engineer (Alan's prompt), edtech-advisor (privacy notice),
  rag-architect, a11y-audit, security-audit, design-auditor, litreview.
- alirezarezvani/claude-skills: deep-learning-book (Goodfellow book is copyrighted → listed as
  "read online" only, never stored), senior-ml-engineer, senior-qa, video-director /
  video-beat-board / video-animatic (for the video phase), agent-regression-evals.
- VoltAgent/claude-code-skills is an "awesome list" of links, not installable skills.

## Where it runs (created 2026-12-21)
- Supabase project `alan-academy` (id `rzwshsmoznrywekxwtrj`, region ap-south-1 Mumbai, org minotech).
- Vercel project `alan-academy` (prj_J3ljbXOthnZ2N1M6D41gfXnPQqnB, team princetalha7711-7887, functions in bom1).
  **Public URL: https://alan-academy-ten.vercel.app** (the team alias alan-academy-princetalha7711-7887.vercel.app
  is behind Vercel login, owner only).
- Env vars set: SUPABASE_URL, SUPABASE_ANON_KEY, LLM_API_KEY, SUPABASE_SERVICE_ROLE_KEY (owner added the two secrets).
- 002_qa_fixes.sql applied to the live project on 2026-12-21.
- Deploying from this workspace: no shell route to Vercel, so files go through the Vercel connector
  (`create_deployment` with inline files, then later deployments reference files by SHA-1 + size).
  A deployment that references only SHAs fails if any file differs, which proves byte-exact uploads.

## Commands
- `node tests/check.mjs`: content integrity + every coding exercise passes with its reference
  solution (`tests/solutions.py`) and fails with the starter code.
- `python3 -m http.server` then open `tests/harness.html`: renders every lesson + visual.
- Deploy: Vercel project from this folder; apply `supabase/schema.sql` once.
- Make someone an admin: `update profiles set role='admin' where username='...';`

## Not done yet / next steps (in priority order)
0. Course rebuild order set by the owner (2026-12-26): Data Science & Analysis → Machine Learning → Deep Learning → ML Engineering lessons 2-14 → AI → Spark, each in the course/ lesson format at Python Foundations depth. Update HANDOVER.md after each course.
See HANDOVER.md section 8. In short: (1) rewrite ML, DL, DS, AI, MLE and Spark in the new format (Python Foundations is done, 16 lessons in
course/); (2) link the new lessons from the app and move the engine into the app; (3) results, locks and exam questions on the server (needs an
approved database file); (4) Alan's animated body and Grok (xAI) voice once the owner adds XAI_API_KEY, plus the course mind map; (5) older
review items; (6) teaching videos only when the owner asks.

## Lessons learned
- course/ lessons whose code uses pandas or matplotlib must list them in meta.json `packages`, or Run fails in the browser (Pyodide does not load them from imports). In question templates, compute expected answers by running the same pandas call (`ev(setup, expr)` = `eval(run(...))`): Python's round() on a numpy float uses numpy rounding, and sum()/len() can differ from pandas mean() in the last digit.
- Examples are exec'd as one block: a SyntaxError anywhere stops the whole box, so show invalid syntax through compile("...") in a try.
- After writing lesson text, run every ```python example (with stdout and stderr captured) and list the ones that raise; keep only deliberate error demonstrations.
- Browser runs pandas 2.2.3 (Pyodide 0.27); this workspace has pandas 3.0. Never state dtype names that differ (object vs str); compute every expected answer with the same library call the student uses (rounding of x / total can differ from Python's round).
- Generated tables must not have ties when a question asks for an order or a top value (use rng.sample for numeric columns).
- Pyodide 0.27 runs NumPy 2 on 32-bit wasm: the default int dtype can be int32 there. Questions must compare dtype.kind, never 'int64'.
- Lesson checks that compare against a rounded value must round the same way as the solution (mle-lifecycle k_budget failed the self-check until both used round(allowed, 1)).
- New-format lessons: every example must run on its own (each Run uses a fresh namespace); file tasks must delete their output file in setup;
  answers travel through JSON (no sets, no numpy ints: compare with .tolist(), int(), float(), sorted()); the right MCQ option must not be the longest.
- Before showing the owner any sample, use it as a student on a phone and a laptop (every part, button and test) and fix what is clumsy. A `hidden` attribute on an element with `display:grid` CSS still shows: add `[hidden]{display:none!important}`.
- Check every number in a lesson by running it: a floating-point solver gave 2.239 where exact least squares gives 490 million, and eps 0.5 looked fine until run on the course's own data.
- Quiz options: write the right option concise and the wrong ones as real mistakes of the same length; check.mjs now counts how often the right option is the longest.
- Run gen/screenwalk.py (opens every screen) before a release: two one-line ReferenceErrors broke projects and grading while every static check passed.
- The `data-r` attribute belongs to the router: visuals had three buttons with it, so route() toggled their classes. Use data-run, data-reset.
- Book collections on GitHub are usually pirated, whatever licence the repo shows. Only list such books, and link free editions to the
  author's or publisher's own site. Alan may quote only openly licensed text (see the credits in the Books tab).
- Groq's free plan is shared by the whole school (about 8,000 tokens a minute on the large model, per the v8 audit). Keep Alan's
  context to the part on screen, and keep max_tokens small: the request size counts toward the per-minute limit.
- When a lesson has parts, everything Alan is told must name the part on screen; a stale context makes him answer confidently about the wrong thing.
- Supabase query builders do nothing until awaited. Every write goes through `persist()` in js/app.js (runs, retries once,
  warns on failure); success messages appear only after the save succeeded. Never call sb.from(...).upsert() bare.
- AI model names expire: check Groq's deprecations page before assuming a model exists; keep defaults in api/alan.js current.
- Quizzes: options are shuffled with the right answers spread evenly over positions (`mixAll`), so no letter passes a quiz.
- Lesson drafting prompts are built on the server from the lesson id; never trust prompt text from the browser for shared content.
  AI drawings pass an allow-list (js/svg.js, used by server and browser).
- vercel.json sets a Content-Security-Policy. Inline onclick handlers are blocked: use `data-reload` or bind in JS.
  New outside hosts (CDNs, images) must be added to the policy.
- Local browser tests: block service workers (Playwright `service_workers='block'`), or the SW fetches real CDN files.
- Tests run without the answer keys (public copy): `node tests/check.mjs` and check_long skip only "solution passes" checks.
- Never let Alan invent citations: research mode may only name papers passed in as KNOWN FOLLOW-UPS; every curated follow-up must be a
  real paper whose own text says what question it answers. Add new RESEARCH_Q entries only after checking both papers.
- Paid books stay out of the app (copyright); only free editions link out and arXiv-hosted books open in the reader.
- Run `OMP_NUM_THREADS=1 node tests/check_long.mjs ...`: HistGradientBoosting oversubscribes threads in this container and runs several times slower otherwise.
- Reference solutions (tests/solutions*, tests/solutions/) are NOT committed to the public GitHub repo
  (they are the answer key); they live in the release zip. Keep them out of git.
- Never use a `data-r` attribute for motion: the router already uses `data-r` on nav links.
- Local screenshots: no CDN access here, so gen/appshot.py style tests intercept jsDelivr imports and serve
  a mock supabase client + local marked; that renders every signed-in view with sample data.
- The Stanford AI Lab feed returned 0 items on 2026-12-21 (format or URL changed); the other 18 sources work.
- Agents here may not type passwords into sites, so signed-in flows are verified via SQL (app_signup in a
  rolled-back transaction) and by the owner signing in. Add a Playwright test with a seeded test user
  run from a machine that can reach Supabase if you want automated end-to-end coverage.
- arXiv's API/robots block automated fetch from some tools; the app downloads PDFs server-side
  from arxiv.org/pdf/<id> once and serves them from Supabase Storage.
- Free LLM JSON can be malformed: every JSON mode is parsed defensively and quiz answers are
  validated (`options[answer]` must exist) before display.
- Keep coding exercises verifiable: every code exercise ships with a reference solution that
  `tests/check.mjs` runs; the starter must fail.

## QA review (independent agent, 2026-12-21): all 12 findings fixed in code
Shared lessons/PDFs now written only server-side with validation; page/route race fixes (S.seq);
reader render cancellation; quiz cleaning (cleanQuiz); `{N}` prompt bug; grade score sanitised;
Python worker queue + load timeout; JSON/timeout error handling; safe URL decode; chat insert race;
per-student AI rate limit (bump_usage); sign-up throttle. DB part = `supabase/002_qa_fixes.sql`.

## Changelog
- 2026-12-30 (v63, built 30 Dec, deployed live 31 Dec combined with v61 Data Science + v62 AI): Machine Learning rewritten to the expert-course-studio format and built like DS/AI. tools/build_ml.py wraps tools/build_python_spark.py (now python/spark/mle/ds/ai/ml; building ml alone leaves other courses' files and courses.json entries unchanged, verified by hashes and byte-identical DS/AI rebuilds) building ~/workspace/courses/ml into preview/ml-start/m<M>-t<T>/m<M>-end/glossary (52 lessons, 10 levels, 251 glossary terms, 56 figures preview/ml/m<M>/ + 52 quiz pictures preview/ml/img/). Builder fixes: ML glossary shape (- **term** (Module N): definition), a source-marked code-to-read box renders plain even in a runnable topic, SLOW topics get a browser-runtime warning, placement_advisory courses label placement advisory-only. Code: 94 of 95 Python boxes browser-runnable in one shared namespace per topic (NumPy/pandas/SciPy/scikit-learn via Pyodide); the ml-m7-t4 UMAP box is code to read, no Run; XGBoost/LightGBM/CatBoost/SHAP are prose or hand-reimplemented. Slow native single-thread boxes: ml-m6-t2 ~60s, ml-m6-t1 ~24s+8s, ml-m10-t3 ~22s, ml-m10-t4 ~11s (Pyodide slower, lesson engine has no run timeout; lessons warn, assessed content unchanged). Bank ids only in lesson data: ml:m<M>:t<T>:test|review, ml:m<M>:module, ml:s<S>:section, ml:placement:part<1-4> (99 banks, 3,980 questions, uploaded with --require-existing-key --key-file ~/workspace/alan-academy/.course-bank-key and verified: 594 rows / 23,760 questions, all 99 ml banks decrypt and match source); api/course.js BANK_RE/titleFor accept ml ("Machine Learning"), shuffle/scoring unchanged. tools/upload_banks.py: ml course added, fix-work scratch copies skipped. js/app.js: NC += ml, lessonsOnly/studyDone/ncourse regexes += ml, OLD_ML redirects the 25 old slugs to the nearest new lesson, old study:ml-* progress recognised (never deleted). Honest owner-review/pilot-pending status, no job/certificate promise; placement cut scores undefined, advisory only. tests/nc_test.py, tests/app_test.py and tests/course_api_test.mjs extended for ml; all 52 ml lessons walked at 390px and 1366px. sw.js alan-v63. Pushed to main and deployed live 31 Dec 2026 with DS+AI (alan-v63).
- 2026-12-30 (v62, built 30 Dec, deployed live 31 Dec combined with v61 Data Science + v63 ML): Artificial Intelligence created to the expert-course-studio format and built like DS/MLE. tools/build_ai.py wraps tools/build_python_spark.py (now python/spark/mle/ds/ai; building ai alone leaves other courses' files and courses.json entries unchanged) building ~/workspace/courses/ai into preview/ai-start/m<M>-t<T>/m<M>-end/glossary (52 lessons, 10 levels, 228 glossary terms, 44 figures preview/ai/m<M>/ + 43 quiz pictures preview/ai/img/). Builder fixes: a real "- [S#]" sources entry replaces a lowercase prose-mention fragment (AI preamble S1000), hide_marks also strips [S..] inside source titles, ordered-list <em>Model answer:</em> and "Model answer outline:" collapse into details (also rebuilt ds-m5-t1..t4, whose model answers now collapse), a trailing "## For the website" overview section is stripped. All 38 code topics browser-runnable (72 Python boxes audited in one shared namespace per topic; stdlib/NumPy, scikit-learn via Pyodide for ai-m6-t1; ai-m1-t1/ai-m10-t3 theory-only; no API key needed, mocks labelled). Bank ids only in lesson data: ai:m<M>:t<T>:test|review, ai:m<M>:module, ai:s<S>:section, ai:placement:part<1-4> (99 banks, 3,980 questions, uploaded with --require-existing-key and verified: 495 rows / 19,780 questions); api/course.js BANK_RE/titleFor accept ai ("Artificial Intelligence"), shuffle/scoring unchanged. tools/upload_banks.py: ai course added. js/app.js: NC += ai, lessonsOnly/studyDone/ncourse regexes += ai; NO old-slug map (AI had no old full lessons). Honest owner-review/pilot-pending status, no job/certificate promise. tests/nc_test.py, tests/app_test.py and tests/course_api_test.mjs extended for ai; all 52 ai lessons walked at 390px and 1366px. sw.js alan-v62. Pushed to main and deployed live 31 Dec 2026 with DS+ML (alan-v63); an earlier DS push card had timed out unanswered.
- 2026-12-30 (v61): Data Science rewritten to the expert-course-studio format and built like Python/Spark/MLE. tools/build_ds.py wraps tools/build_python_spark.py (now python/spark/mle/ds; building ds alone leaves other courses' files and courses.json entries unchanged) building ~/workspace/courses/data-science into preview/ds-start/m<M>-t<T>/m<M>-end/glossary (52 lessons, 10 levels, 216 glossary terms, 52 figures preview/ds/m<M>/ + quiz pictures preview/ds/img/). Builder generalisations: sources.md parser handles the DS shape (## [S#] Title with - Author:/- Year: fields), hide_marks strips reviewer [S..] marks (incl. link-reference style) from the student view while keeping the Sources list, a closing code fence with prose on the same line still closes the box. All 40 DS topics browser-runnable (96 Python boxes audited in one shared namespace per topic; pandas/numpy/scipy/matplotlib/sqlite3, scikit-learn via Pyodide). Bank ids only in lesson data: ds:m<M>:t<T>:test|review, ds:m<M>:module, ds:s<S>:section, ds:placement:part<1-4> (99 banks, 3,980 questions); api/course.js BANK_RE/titleFor accept ds, shuffle/scoring unchanged. tools/upload_banks.py: ds course added (396 rows / 15,800 questions after upload; always --require-existing-key with the existing key file, never load-or-create in a tree without it). js/app.js: NC += ds, lessonsOnly/studyDone/ncourse regexes += ds, OLD_DS redirects the 22 old slugs to the nearest new lesson, old study:ds-* progress recognised (never deleted). Honest owner-review/pilot-pending status, no job/certificate promise. tests/nc_test.py, tests/app_test.py and tests/course_api_test.mjs extended for ds. sw.js alan-v61.
- 2026-12-29 (v60, built locally; coordinator deploys after council): ML Engineering rewritten to the expert-course-studio format (audit of the old material: course/review/audit-mle-2026-12-29.md) and built like Python/Spark. tools/build_mle.py wraps tools/build_python_spark.py (now python/spark/mle, optional course args; building mle alone leaves other courses' files and courses.json entries byte-identical) building ~/workspace/courses/ml-engineering into preview/mle-start/m<M>-t<T>/m<M>-end/glossary (52 lessons, 10 levels, 207 glossary terms, 48 figures preview/mle/m<M>/ + quiz pictures preview/mle/img/). Builder generalisations: sources.md parser handles the MLE shapes (- [S#], - **[S#]**, ## S# with - Title:/- Link:), browser packages derived from runnable-code imports, plan/source/figure assertions, glossary intro regex fixed (re.S greedy .* swallowed the glossary). All 40 MLE topics browser-runnable (45 Python boxes audited in one shared namespace; Docker/CI/FastAPI/LLM snippets are text/yaml/dockerfile fences = code to read, no Run). Bank ids only in lesson data (BANKS={}): mle:m<M>:t<T>:test|review, mle:m<M>:module, mle:s<S>:section, mle:placement:part<1-4> (99 banks, 3,980 questions); api/course.js BANK_RE/titleFor accept mle, encryption/shuffle/scoring/pass-80% unchanged. js/app.js: NC += mle, lessonsOnly/studyDone/ncourse regexes += mle, OLD_MLE redirects the 17 old roadmap slugs to the nearest new lesson, study:mle-lifecycle progress recognised as mle-m1-t1 (never deleted). Honest owner-review/pilot-pending status, no job/certificate promise. tests/nc_test.py and tests/course_api_test.mjs extended for mle (297 rows / 11,820 questions after upload). Deployment manifest: course/review/mle-deploy-manifest.md (bank upload + push + deploy are the coordinator's, after council; tools/upload_banks.py still needs the mle course added before running). sw.js alan-v60.
- 2026-12-29 (v59): Python + Apache Spark converted to the Deep Learning display. tools/build_python_spark.py builds ~/workspace/courses/{python,apache-spark} into preview/{python,spark}-start/m<M>-t<T>/m<M>-end/glossary + courses.json entries (52 lessons each: placement, 40 topics, 10 module ends, glossary); figures preview/<course>/m<M>/, quiz pictures preview/<course>/img/. Lesson data holds bank ids only (LMETA.server); course/shared/lesson.js fetches sittings from api/course.js (new optional count: server-side shuffle-then-sample) and the server scores; answers only after submit. 20 Python topics have browser-runnable shared-namespace code (audited safe; deliberate-error boxes data-err); Spark and the other Python topics are code-to-read with real output. app.js: no NC bypass, no short-lessons tab for python/spark, honest owner-review/pilot-pending status on the course page, placement+glossary links, old #/ncourse routes redirect, old nc: progress recognised (studyDone fallback + HOST.passed seeds passed tests). js/ncourse.js + content/nc/ + img/nc/ are now unreferenced orphans (snapshot push cannot delete; remove in a later cleanup). tests/nc_test.py rewritten for the new display. sw.js alan-v59.
- 2026-12-29 (v58): Python + Apache Spark replaced by Expert Course Studio courses (content/nc/, js/ncourse.js, api/course.js encrypted banks in Supabase generated_lessons, COURSE_BANK_KEY env required). Old pf/sp-* removed; majors kept under Python. Owner chose live deploy despite owner-review/pilot pending. See HANDOVER.md 2026-12-29 section. sw.js alan-v58.
- 2026-12-28 (v55): Deep Learning complete (Module 10 closing page, Section 5 test and papers; review in course/deep/section-5/closing-review.md, which sync.sh does not copy by itself).
- 2026-12-28 (v53): Deep Learning Modules 7 to 10 and the placement test (`dl-start`, `LMETA.place`, one try per part). deep.py lists a module's closing page as "Being written" until projects.md and all its tests exist. tests/place_test.py.
- 2026-12-28 (v52): front page and name. welcome.html is a page of its own (3D walk, three.js r128 in js/vendor because the CSP allows no other script host; no inline scripts). js/gate.js runs first in index.html and sends visitors without a Supabase token to /welcome.html; `#/login` and `#/signup` open the form (`viewSignIn`), closing it goes back, and a deep link stays after signing in. viewLanding is gone. The visible name is Cormandria; the internal e-mail domain users.alan-academy.app, storage keys and cache names must NOT change (accounts and progress depend on them). tests/appmock.py now sends the live CSP and has `signed_in=False`; tests/welcome_test.py checks the way in.
- 2026-12-27 (v48): Deep Learning Section 1 live. course/deep/ (markdown + JSON banks + SVGs) is built by course/shared/deep.py into preview/dl-m<M>-t<T> and dl-m<M>-end; pictures go to preview/dl/. lesson.js: `LMETA.deep`, `BANKS`, `bankTest()`, `runShared()` (boxes with data-k share a namespace; earlier boxes run silently first). Definition boxes on dark ground need `strong {color:inherit}`. build.py also calls deep.py. New tests: tests/deep_test.py, course/shared/pyodide_deep.mjs.
- 2026-12-26 (v42): major projects (content/majors.js, js/majors.js, api/_review.js, api/alan.js modes `coach` and `review`, data/*.csv, sw.js `remind`). js/majors.js gets app helpers through `MA` in app.js. Files are written into Pyodide by one long first line, so error line numbers shift by one and are corrected. Charts come back as `#@@png@@` lines. Caches named keep-* survive a release (own CSV, reminder text) and are deleted on sign-out. appmock.py also replaces js/py.js. sw.js alan-v42.
- 2026-12-26 (v41): full lessons run inside the app. js/app.js `viewStudy(main, slug)` (route #/study/<slug>) draws the viewLesson frame, fetches preview/<slug>.html (sections only; a direct visit redirects), <slug>-data.js and pf-lesson.js, and runs data + engine as one `new Function('HOST', code)`. HOST.show and HOST.state keep the outline, stepper, progress card and Alan's context in step (during a test Alan is told only that a test is on). Pyodide is kept on window.__pyo between lessons. Engine styles are scoped under `.study` at the end of styles.css and use the app's tokens. preview/courses.json feeds course pages, search and next-lesson. `studyMap()` reads it once. Completion: setProgress('study:<slug>'). tests/appmock.py = the real app with Supabase, marked and Pyodide replaced; tests/app_test.py opens every screen. walk.py and test3.py use it, so the /home/claude/course link is no longer needed.
- 2026-12-26 (v39-v40): ds-sql, ds-pca, ds-features live (Data Science Levels 1 and 2 complete). build.py `inline()` and lesson.js `mdl()` write `*` inside code as &#42; so it is never read as bold or italic. Packages: a lesson that uses SQLite needs `sqlite3` in meta.json (Pyodide does not load it by default); scikit-learn is `scikit-learn`. ds-sql's questions.py registers a small `pharmacy` module (`sql`, `connect`) that its examples import; the page runs questions.py at start, so any lesson can provide helpers this way. New course/shared/check.py runs every text check in one go. walk.py and test3.py expect the course at /home/claude/course: `ln -s <repo>/course /home/claude/course`. sw.js alan-v40.
- 2026-12-26 (v31-v37): Data Science course rebuilt in course/ format, 22 lessons planned; lessons 1-7 live (ds-workflow, ds-quality, ds-eda, ds-viz, ds-prob, ds-sampling, ds-tests). DS lessons load pandas (and scipy/matplotlib where used) via meta.json packages. build.py tables now accept `\|` as a literal pipe. Track page links the new DS course (NEWCOURSE). All seven pass every check. Continuation prompt is in HANDOVER.md.
- 2026-12-26 (v28-v30): Python Foundations finished at full depth (about 100,500 words, 102 explainers, 9 figures). course/shared/deepen.py inserts additions/<slug>.md pages before each 'drill | sub' (marker <!-- deepened -->, stripped by build.py). ```figure blocks (build-time matplotlib, data: PNG, allowed by CSP img-src). lesson.js runCode also redirects stderr. Lists' drill names differ from its subs (pick_item, slice_part, copy_alias...). sw.js alan-v30.
- 2026-12-26 (v25-v27): all 13 NumPy and pandas lessons rewritten (numpy, np-index, np-math, np-shape, np-stats, np-random, pandas, pd-select, pd-clean, pd-transform, pd-group, pd-combine, pd-time): about 44,700 words, 53 explainers, 183 MCQ and 145 coding templates, 13 projects. Old NumPy/pandas material kept in /home/claude/course/old-numpy and old-pandas. shared/checklen.py flags quick checks whose right option is the longest. sw.js alan-v27.
- 2026-12-26 (v24): lesson explainers (```anim blocks in content.md, built by course/shared/animlib.py with real numpy/pandas; player in shared/lesson.js). Python Foundations now 27 lessons: NumPy unit (numpy, np-index, np-math, np-shape, np-stats, np-random) and pandas unit (pandas, pd-select, pd-clean, pd-transform, pd-group, pd-combine, pd-time); lesson numbers come from courses.json. NumPy lesson 1 rewritten (4,600 words). Old NumPy questions/project kept in /home/claude/course/old-numpy for reuse in np-math/np-stats. sw.js alan-v24.
- 2026-12-26 (v23): owner's illustrations as covers for mle, ml, ai, ds (`COVER()` in js/app.js picks .webp for ids in PHOTO; dl and spark keep SVG). course/ engine is multi-course: course/courses.json + build.py roadmap (plan tab), course-aware progress key (pf keeps aa-pf-<slug>). New ML Engineering course (14 lessons planned, course/plan_mle.md); lesson 1 mle-lifecycle live at /preview/, linked from the mle track page (NEWCOURSE in app.js). sw.js cache alan-v23.
- 2026-12-26 (v22, "White sneaker" look, the owner's choice): colours taken from Alan's outfit. Paper #F6F6F5, coat-black ink and top
  bar (#16171B), silver lines (#C9CDD3), white cards, badge blue #2F5BD3 for the part you are on, green #1F8A4F only for finished parts;
  main buttons black with white text; Sora headings and Inter for reading text. Lesson parts in the outline are buttons: white = not started,
  blue edge = here, green with a tick = opened. Same look in the new-format lessons. Covers and interactive figures keep navy and gold. Cache alan-v22.
- 2026-12-26 (v21, Alan's body in the app + lesson steps): the corner button is now Alan's whole body, small (86×150 px, 64×112 on phones), from
  img/alan-rig.svg animated by js/alanbody.js (breathing, blinking, sway, a wave every 20-35 s). Tapping him opens three ways to talk: Type a question
  (the chat panel), Speak, Alan types it (speech to text into the chat box, then sent), Talk with Alan (a voice panel: he walks in, waves, greets,
  listens, answers through ask(), which now returns the reply, and speaks it with lip movement; English, English UK or Urdu). Browser voices for now;
  xAI voice when XAI_API_KEY is added. vercel.json now allows the microphone for this site. Lesson outline: parts already opened turn green and are
  remembered per lesson (localStorage lseen:<user>:<lesson>). Cache alan-v21.
- 2026-12-26 (design samples, not in the app): new lesson format approved in principle (design/samples/lesson-lists: parts with Next,
  definition boxes, practice with endless new examples, subtopic tests and two topic exams built from real-world question generators,
  80% pass, 3 tries, 1 h / 3 h locks, foldable steps sidebar, course list coloured by progress). Alan's animated photo body, three talk
  modes and the course mind map (design/samples/alan-and-mindmap). HANDOVER.md written. v20 deployed live.
- 2026-12-23 (v20, lesson facts from the fourth review): ml-1-5 code flips the breast cancer labels so recall and precision are for malignant,
  ml-1-3 says class 1 is benign; ml-2-3 degree-15 row is exact least squares (train 0.026, test about 490 million) with a note on why
  floating-point solvers show less; ml-2-4 picks DBSCAN eps from the 10th-neighbour distances (eps 0.5 made every point noise); ds-2-4 case:
  total = download + upload gives infinite VIF; dl-1-3 case: starting loss 41, and the b₂ bug is a mean-vs-sum that cannot crash; dl-1-2: the
  starting scale changes the sigmoid ratio a lot (2e-12 at 1/√n, 0.1 at std 0.5); dl-2-1: momentum helps the flat direction, and on the
  steep one plain descent settles in 6 steps against about 260; mle-1-2 logging sets level INFO; mle-2-1: open-source MLflow keeps no
  alias history, so record promotions; ai-2-4 adds the test-first option (two thresholds) and antibiotic resistance.
- 2026-12-23 (v19, quiz options): the review found the right option was usually the longest. 322 of the 594 quiz and check questions in
  the 50 hand-written lessons were rewritten so wrong options are real student mistakes of the same length; the right option is now strictly
  the longest in 75 of 594 (13%, below the 25% of chance) and strictly the shortest in 117 (20%). tests/check.mjs fails if a lesson has the
  right option longest in over 60% of its questions, or over 30% overall.
- 2026-12-23 (v18, fourth review scored v17 59/100 + owner's book-access request): projects open again (`--t-${P.course}`), written
  grading works (lesson text built from sections), and gen/screenwalk.py opens all 166 screens and fails on any script error (run it before
  every release; check.mjs alone missed both bugs). Book access: shared books are `access` open or restricted (supabase/005_book_access.sql,
  then 005b marks 55 commercial books restricted). Restricted books stay listed and searchable; they open only for the uploader, admins and
  people in `book_grants`. Students ask through `requestSheet()` (book_requests, one pending per book); the admin answers on `#/access`
  (Requests with a note the student sees, People to grant or take back per student, Books to switch open/restricted). Approving inserts the
  grant and declining removes it (trigger `book_request_decided`); storage reads go through `can_read_upload()`. Deleting the admin no longer
  deletes the school library (owner FK set null). Books tab has a title/author search box. Alan: rules for length by question type, the
  student's language and script, never giving quiz answers, and a student in distress; book passages searched with the question only and
  shown only on strong matches; the three no-derivatives books (ML Systems, Python Data Science Handbook, NLTK) removed from the search
  data; "No" on a private document is respected inside ask(); 40 s timeout (55 s for lessons); the student is told when the backup model
  answered; drafts with a blank corner cell in the comparison table are no longer rejected. Content: sp-1-1 wave example and quiz, dl-2-4 Q5,
  ai-2-2 allergy note, ml-1-2 R² option, ml-2-4 KMeans n_init default, mle-1-4 .gitignore comment, eight At a glance pages; ml-1-4 and
  ml-2-2 tests now reject the wrong answers the review wrote. UX: browser Back steps through lesson parts, aria-current/pressed/selected,
  drift and score legends name the drawn colours, backprop interactive no longer clipped, sp-1-3 plan shows a possible step order, darker
  teal (#0B7A70, 4.8:1), only the newest chat message animates, faster answer and progress animations, / opens search at once.
- 2026-12-23 (v17, motion pass with the unslop-motion skill): of the ten interactions the owner listed, five exist in the app and were
  improved; the others (toggle squash, magnetic button, hold to confirm, velocity tilt, liquid heart) do not exist and were not added.
  Account menu and search: `modal(html, wide, from)` grows the card out of its trigger (scale .95, origin at the trigger, 200 ms
  ease-out) and shrinks it back on close (140 ms ease-in); above 700 px the card is pinned under the trigger as a menu. Tab pill glide:
  `glide()` clips a hidden copy of each `.seg` row to the selected tab and moves the clip (clip-path, 240 ms ease-in-out), wired for
  every view by `watchMain()`. Skeleton handoff: when a view replaces its skeleton, `main.handoff` fades the content up 4 px (220 ms).
  Button to progress: `busy(btn, on)` keeps an async button's size, sets aria-busy and draws a thin progress sweep (sign-in, grade,
  run code, upload, bulk upload). Reduced motion turns all of it off.
- 2026-12-23 (v16): every lesson opens with an "At a glance" part: a definition, 4-6 key terms, a comparison table of the ideas students
  confuse, and the main points. Hand-written lessons get theirs from content/glance.js (checked by tests/check.mjs); Alan's drafts must
  now return `definition`, `terms` and `compare` (cleanLesson rejects drafts without them) plus a markdown table in the sections. Drafts
  saved before v16 have no `compare`, so the app redrafts them on next open and the server overwrites the row (merge-duplicates); the
  server returns an existing current draft instead of paying for a new one. Search (/ or the search button) now finds the book
  catalogue and the school library, ignoring punctuation. Catalogue books that match a shared upload (`bkeys` in js/app.js) are hidden
  from the link-out list, so a book appears once.
- 2026-12-23 (v15): the owner's 128 uploaded books sorted in the database: real titles and authors, track, level (1 Beginner, 3 Intermediate,
  5 Master), cheat sheets/notes/reports as kind 'article', all shared. 6 exact copies (same file fingerprint) and one off-topic report left
  private. School library on the Books tab now groups by track, then Beginner / Intermediate / Master, then "Cheat sheets and notes", and
  follows the track filter. Mapping script: gen/books/fix.py (outside the repo). 4 files could not be identified from their names (titles say so).
- 2026-12-22 (v14, bulk upload): choose or drop many PDFs at once (`bulkSheet` in js/app.js). Titles come from file names with download-site
  tags, ISBNs and copy numbers removed (`titleFromFile`); type and level are shared, title and track are per file; files upload one after
  another with a per-file result and a total. Admins can share the whole batch with every student. Shared books also appear in a
  "School library" list at the top of the Books tab. The owner said he holds licences for his books; files from the pirated GitHub
  collections are still never fetched or hosted by us.
- 2026-12-22 (v13, Observatory look): the owner rejected v12's bright palette and chose "Option A · Observatory" from six mockups.
  Tokens: navy #0A1A33 ink and night panels, teal #0D8A7E accent, gold #F2B23D actions, cool paper #F4F6F9; every track uses the
  same teal (`--t-*`), the covers carry each track's identity. Covers: glowing 3D maths on navy, drawn by tests/build_covers.py
  (loss surface for ML, 3D bar chart for DS, network planes for DL, knowledge-graph sphere for AI, pipeline cubes for MLE,
  partitions for Spark, stacked cubes for projects). Interactives (js/visuals.js) recoloured to teal and gold.
  Rejected alternatives (Bauhaus, Riso print and its variants, Observatory variants A1-A3) were mockups only; their
  generator scripts are not in the repo.
- 2026-12-22 (v12, colour and covers): new palette in styles.css tokens: cool paper #F3F5FA instead of cream, deep-indigo ink and night
  panels, brand blue #3355FF, sunflower #FFB224 for actions, and one colour per track (`--t-ds` teal, `--t-ai` violet, `--t-ml` blue,
  `--t-dl` magenta, `--t-mle` green, `--t-spark` orange) used on course tiles, the course header, home cards and the lesson part bar
  (`--tc`). Course covers are now SVG illustrations of what each track teaches (img/course-<id>.svg, img/projects.svg), drawn by
  `python3 tests/build_covers.py`; the old dark line-art .webp covers are gone. Interactives and confetti use the new colours.
- 2026-12-22 (v11): Alan's answers list the book chapters his search found under the reply ("From the books", from the `sources` the API
  now returns for chat/explain), instead of relying on the model to cite them; chat history sent to the API strips `sources`. Maths:
  `$p$`, `$p=0.8$` and other short single-$ formulas starting with a letter or backslash now render; prices like $5 stay text.
- 2026-12-22 (v10, books): the Books shelf has 193 books (`BOOKS` in content/library.js), every real book from the owner's three GitHub
  collections (mdnuruzzamanKALLOL/Machine-Learning-Book-Collections, Data-Science-Book-Collections, aniketpotabatti/Data-Science-EBooks)
  with titles, authors and editions corrected by hand. Those repos hold mostly commercial PDFs shared without permission, so no file from
  them is hosted or searched: free books link to the official free edition (39, each link checked), paid ones are listed with "Upload my
  copy". Skipped: duplicates, translations, cheat sheets, vendor reports, off-topic titles and files whose book could not be identified.
  Six core books per track (`K()`), shown first with a "Core" badge; filters by track and free editions. Alan: gets the six core books of the
  student's track (client sends `track`) and up to two passages from openly licensed books found by BM25 (`api/_booksearch.js` over
  `api/_bookdata.js`, 8,396 passages from D2L, ML Systems vol. I, Think Python 3e, Think Stats 3e, Python Data Science Handbook, the NLTK
  book and the Spark guides; rebuild with `python3 tests/build_books.py` after cloning the sources). Credits and licences in the Books tab.
- 2026-12-22 (v9, fixes from the third audit, which scored v8 68/100): Alan gets the lesson outline plus the full text of the part
  on screen (case study, mistakes, practice with the student's code, quiz) instead of the whole lesson, about half the tokens;
  the hint button no longer pins him to the exercise; hidden tests are never sent; "stuck" gives one hint and no corrected code;
  "Ask Alan about my mistakes" sends each wrong question with the chosen and correct answer. Server: falls back to the small model
  on a 429/413 from the large one, max_tokens 3,000, last 8 messages, default 20 Alan requests per student per hour.
  Phones: Next shows only "Next", parts end above Ask Alan, a part menu (select) replaces the outline at 1,200 px or less,
  figures keep a 600 px minimum width and scroll sideways, long formulas scroll inside the chat. Focus goes to the top of a part.
  Figures: white text on solid blue boxes (13 figures), cut-off labels fixed in dl-2-1, ml-2-3, mle-1-1. Interactives sit in the
  part that teaches them (`visualAt`, checked by check_long); the lifecycle and API interactives were removed from mle-2-1/mle-2-3.
- 2026-12-22 (v8, lessons in parts, Alan): a lesson shows one part at a time (each section, then case study and mistakes, practice,
  quiz) with a segmented progress bar, minutes left, Back/Next, and the outline as a part menu; it reopens on the last part
  (localStorage `lstep:<user>:<lesson>`). Alan's lesson context says which part is on screen. Alan: strong-model modes think at
  medium effort (8,000-token budget) and retry once at low effort if the answer comes back empty; the prompt asks for the answer
  first, under ~250 words unless depth is asked for, and to name a misconception up front. Includes the v7 patch (KaTeX math in
  Alan's replies, context sent with the newest message, research mode never calls a question open).
- 2026-12-22 (v6, second audit, UI and UX): landing page opens with a working piece of lesson ml-1-3 instead of the particle field; js/motion.js and
  img/hero.webp deleted (v5 still counted numbers up and faded every block in on scroll). Home shows one title and one action, and a real empty state.
  Phones: 44px targets, filters slide in one row, reader tools in three groups, Alan button shows his letter. Code safety: a "dirty" mark keeps newer
  code in this browser from being replaced by an older server copy, and sign-out warns before deleting unsaved code. Quiz options change order on retry.
  Quiz feedback is a status region, dialogs have names, Escape leaves the Code Lab editor, visuals' captions match their colours. AI drafts carry a clear
  "Unreviewed AI draft" notice. ds-1-4 and ds-2-1 effect-size examples corrected. New DB file to run once: supabase/004_score_ranges.sql.
- 2026-12-22 (v5, audit fixes, audit scored v4 49/100): Alan on gpt-oss models (C1); reading progress, video quiz and all writes
  actually saved via persist() (C2, H4); ds-1-4 overbooking 87% and bootstrap quiz corrected (C3); quizzes balanced-shuffled (H2);
  lesson/project/lab code stored per user in Supabase `user_code` and cleared from the browser on sign-out (H3, H5, M3);
  completed lessons can't revert (DB trigger, H13); Python timeout starts after packages load (H6); lesson prompts server-side,
  SVG allow-list (H7, M5); chats private, admin_read on chats dropped (H8); password change + admin temporary-password reset via
  api/admin-reset.js (H9); native <dialog> modals, Escape leaves the code editor, reader text view + zoom (H10, H11); CI workflow and
  key-less tests (H12); consent before AI use on private uploads, privacy copy names Groq (H14); lesson load failures show retry
  (H15); unknown modes refused, usage check fails closed, imports counted (H16, M9); 11 lesson errors fixed (H17); 8 project test
  fixes incl. churn cost model 0.20 threshold (H18); Insights entity decoding, per-source caps, cache (M16, M17, M24); CSP and
  security headers (M15); phone search, menu links, key points, round Ask Alan (M11, M12); profile columns restricted (M22);
  generated_lessons.created_by on delete set null (M7); student_overview excludes practice (M6). DB: supabase/003_audit_fixes.sql
  (applied live 22 Dec). Design: removed count-up, parallax, magnetic buttons, cursor glow, marquee motion, pulsing dot, routine
  confetti, sparkle icons, uppercase eyebrows; ease-out curve and press states per charles-polish / emil-design-eng.
- 2026-12-22 (v4): Research papers in three tiers (Beginner/Intermediate/Advanced via `tierOf` in content/research.js); 27 verified
  follow-up papers added (70 library items). Paper map per paper (Read first / Read next / Similar; `paperMap()`), shown in the
  reader and on cards. "Think like a researcher": at curated pages (`RESEARCH_Q`, real question + the paper that answered it) or page 4
  for other papers, the student writes a research question; Alan mode `research` (JSON) judges it and may name a paper only from the
  curated KNOWN FOLLOW-UPS list; "I don't know" reveals the real question, or Alan mode `rqsuggest` for papers without curated data.
  Final 5-question paper quiz on the last page or "Finish & quiz". Library is now tabs: Papers / Books / University courses / My shelf
  (`#/library/uni` etc.). 12 verified free university courses (`UNIVERSITY`: MIT, Stanford, Harvard, Berkeley, CMU, Caltech), also on
  each track page. tests/check.mjs validates the research data.
- 2026-12-22 (v3): new sixth track **Data Science & Analysis** (`ds`, first in the catalogue; 8 long-form lessons in
  content/long/ds-l1.js and ds-l2.js incl. PCA, feature analysis/selection, SQL with sqlite3, A/B tests). Projects are now a
  catalogue of 25 industry projects (`content/projects/<slug>.js`, metadata in generated `content/projects/index.js`; run
  `node tests/build_index.mjs` after editing any project). Project spec: content/PROJECT_SPEC.md. Library: 11 verified gentle
  first papers (`G()` in content/library.js), an Essential books shelf (`BOOKS`: free official editions link out; paid books such as
  Géron are never hosted, students upload their own copy privately), add-any-arXiv-paper by link, drag-and-drop PDF upload.
  Insights: 7 more YouTube channels (freeCodeCamp, DeepLearning.AI, Krish Naik, codebasics, Alex The Analyst, sentdex, Tech With Tim;
  general channels filtered to data/AI topics) and a Build-along tab for project walk-throughs.
- 2026-12-22: v2 "premium" release. New design system (styles.css tokens: ivory paper, ink, ink-blue accent,
  amber CTA, dark "tech" panels; Newsreader + Inter + JetBrains Mono; Lucide icons in js/icons.js; generated
  cover art in img/ from a numpy/Pillow script; replaced in v12 by tests/build_covers.py SVGs). Motion layer js/motion.js (scroll reveals, split-word
  headlines, count-up numerals, parallax covers, live flow-field hero canvas, figure line-drawing, pointer
  spotlight, magnetic buttons; all off under prefers-reduced-motion). Public landing page with auth sheet.
  42 long-form lessons for levels 1-2 of all five tracks in content/long/<course>-l<level>.js (2,000-3,200
  words each, SVG figures, worked examples, case studies, mistakes, interview Q&A, graded exercises) and
  5 guided projects in content/projects/<course>.js, all validated by `node tests/check_long.mjs content/long/*.js content/projects/*.js`.
  Lessons lazy-load per course/level. Alan's lesson drafting (levels 3-5) now produces the same long-form
  schema with validated SVG figures. Visuals recoloured for dark panels. Project steps run the student's
  own earlier-step code (saved in localStorage) before the current step.
- 2026-12-21: v1. 5 courses mapped (102 modules), 18 interactive lessons with 18 visuals and
  13 auto-graded Python exercises, 32-item reading library, Alan tutor, page checks, session
  quizzes, Insights feed (19 sources; Stanford feed returns 0), Video Lab, Code Lab, progress, admin view, PWA.

- `js/math.js` draws the LaTeX in Alan's replies (KaTeX, MathML output). `setCtx` accepts a function when the text can change, such as code in an editor.
- 2026-12-26 (preview lessons): the new lesson format lives in course/: shared/page.html, shared/lesson.js and shared/qlib.py, plus one folder per
  lesson, course/lessons/<slug>/, holding meta.json, content.md, questions.py and project.py. Each project's answer key, answers.py, stays out of git.
  `cd course && python3 build.py ../preview` builds every finished lesson into preview/<slug>.html plus <slug>-data.js. The data goes in a separate
  script because the CSP blocks inline scripts. Checks: `cd course/lessons/<slug> && PYTHONPATH=../../shared python3 questions.py`;
  student walk `python3 shared/walk.py <slug>`; tests `shared/test3.py <slug>`. Live: all 16 Python Foundations lessons at /preview/<slug>.html (running, variables, strings, lists, tuples, dicts, conditions,
  loops, functions, errors, files, classes, numpy, pandas, charts, project). meta.json "packages" makes a lesson load numpy/pandas/matplotlib
  in Pyodide; charts drawn by student code are captured as PNGs and shown under the output. Checks can read printed output via `__out__`.
  Answer keys for the projects (answers.py) live only in the workspace/release zip. Next: same format for ML, DL, DS, AI, MLE, Spark.
