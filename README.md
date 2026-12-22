# Alan Academy

AI · Machine Learning · Deep Learning · ML Engineering · Apache Spark, from beginner to master,
with **Alan**, an AI tutor. Web app + installable phone app (PWA). Read `CLAUDE.md` for the full design notes.

## Run it
1. Supabase: create a project, run `supabase/schema.sql`, then `supabase/002_qa_fixes.sql`, in the SQL editor.
2. Put the project URL + anon key in `config.js`.
3. Vercel: import this folder (no build step). Environment variables:
   `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY` (server only), `LLM_API_KEY` (free key from https://console.groq.com).
   Optional: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_MODEL_FAST` for another OpenAI-compatible provider.
4. Make yourself admin: `update profiles set role='admin' where username='you';`

## Test
`node tests/check.mjs`: content integrity, and every coding exercise passes its reference solution.
`python3 -m http.server` → open `/tests/harness.html` to render all lessons and visuals.
