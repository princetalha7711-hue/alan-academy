# Alan Academy project spec (v3: industry project library)

The owner wants a library of portfolio projects that mirror what software houses and big tech
companies actually ask new hires to build today. Each project is a realistic brief from a
stakeholder, built in graded steps that run real Python in the browser (Pyodide).

Read `content/SPEC.md` first (voice, accuracy rules, Pyodide limits). Then follow this file.
Look at `content/projects/ml.js` + `tests/solutions/proj-ml.py` as a worked example of the format.

## Files you write (one pair per project, never edit other files)
- `content/projects/<slug>.js` — `export default { ... }` (plain data, template literals for markdown,
  no backticks inside them, escape `${` as `\${`).
- `tests/solutions/proj-<slug>.py` — `SOL = {'proj-<slug>:1': '''...''', 'proj-<slug>:2': ..., }`.

`<slug>` is lowercase-with-hyphens, e.g. `semantic-search`. The object's `id` must be `proj-<slug>`.

## Project object
```js
export default {
  id: 'proj-<slug>', course: 'ds'|'ai'|'ml'|'dl'|'mle'|'spark', title: '…',
  domain: 'business'|'medicine'|'finance'|'retail'|'technology'|'manufacturing',
  level: 'Beginner'|'Intermediate'|'Advanced', minutes: 120,
  roles: ['Data scientist', 'ML engineer'],          // job titles that do this work
  skills: ['…', '…'],                               // 5–8 concrete, employable skills practised
  trend: `2–3 sentences: why companies build this now and where it is used. No invented statistics.`,
  brief: `markdown: the company, the stakeholder (fictional name), the problem, the deliverable`,
  data: `how the dataset is generated (seeded numpy) or which bundled sklearn dataset is used`,
  steps: [ { h: 'Step 1: …', md: `instructions + why it matters`, starter: '…', tests: '…', setup?: '…' } ], // 5–6 steps
  rubric: ['…'],   // 4–6 items: what a strong final write-up or demo includes
  stretch: ['…'],  // 2–4 stretch goals, including how it would be done at production scale with real tools
  tools: ['…'],    // the real production tools a company would use for this (e.g. FAISS, Airflow, MLflow), named only if you are sure they exist
}
```

## Rules
- Steps build on each other: the checker runs `setup + previous step solutions + this step's code + tests`.
  In the app the student's own earlier code runs first, so each step must state the functions it relies on.
- Everything runs offline in Pyodide: Python 3.12, numpy, pandas, scikit-learn, and the standard library
  (sqlite3, json, re, hashlib, statistics, math, collections, heapq, datetime). No network, no files, no
  torch, no LLM API. Generate data with `np.random.default_rng(seed)` or use sklearn's bundled datasets
  (load_digits, load_breast_cancer, load_wine, load_iris, load_diabetes). Where a real system would call an
  LLM or embedding model, use an honest stand-in (TF-IDF, LSA via TruncatedSVD, a deterministic rule-based
  "model" function) and say so plainly in the brief.
- Each step: native runtime under 1.5 s (the browser is ~3x slower). Tests are plain asserts ending with
  `print('All tests passed!')`. The starter must FAIL, the solution must PASS. Tests check behaviour and
  numbers, not only shapes. Where a number depends on library versions, use tolerances.
- Total words (brief + steps) 1,000–1,800. Explain *why* at every step, and what a senior engineer at a
  company would check in code review.
- Figures in case of money or medicine are illustrative; say so once. No invented studies or statistics.

## Before you finish
Run `node tests/check_long.mjs content/projects/<slug>.js` for every project and fix until each prints
without FAIL. Report: projects written, step counts, word counts, anything you were unsure of.
