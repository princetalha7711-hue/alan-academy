# Alan Academy: project notes and handoff

Read this first. It records what was built, why, what is unfinished, and the lessons learned,
so the next person (or Claude/Codex/another agent) can keep going without re-deriving anything.
Update the **Changelog** and **Lessons learned** sections every time you change the app.

## What it is
A web + phone (installable PWA) learning app for five courses, beginner → master:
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
- **Content**: `content/courses.js` (full 5×5-level syllabus map, 102 modules),
  `content/lessons-a.js` + `lessons-b.js` (18 hand-written interactive lessons),
  `content/library.js` (32 open-access books/papers on arXiv, ordered by level).
  Modules without a hand-written lesson are drafted by Alan on first open and cached in
  `generated_lessons` for everyone (marked "Alan-drafted" in the UI).
- **Backend**: Supabase (Postgres + Auth + Storage). Schema + RLS in `supabase/schema.sql`.
  Username auth without email: `app_signup()` creates a confirmed auth user with the synthetic
  email `<username>@users.alan-academy.app` (never mailed).
- **Serverless** (Vercel, `api/`, no npm deps): `alan.js` (LLM proxy + master prompt + modes),
  `import.js` (downloads an arXiv PDF once into the `library` bucket), `feed.js` (RSS aggregator).
- **AI**: any OpenAI-compatible endpoint. Default free Groq: `llama-3.3-70b-versatile` (strong)
  and `llama-3.1-8b-instant` (fast: quizzes, insights). Set via env vars.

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
1. Teaching videos per topic (owner: "later, when I tell you"). Plan: script-first with the yt-*
   skills, animate with HyperFrames/Remotion, store in Supabase Storage, attach to modules.
2. Hand-write the remaining 84 modules (currently Alan-drafted on demand). Priority: ML L2–L3
   (logistic regression, boosting), DL L2–L3 (CNNs, Transformers), Spark L2 (MLlib).
3. Webcam attention tracking (owner: later; must be opt-in).
4. pgvector retrieval across all lessons for Alan; spaced-repetition flashcards.
5. Rate limiting on `app_signup` and `/api/alan` if the app goes public.
6. Run the code editor upgrade (CodeMirror) if students ask for syntax highlighting.

## Lessons learned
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
  cover art in img/ from a numpy/Pillow script). Motion layer js/motion.js (scroll reveals, split-word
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
