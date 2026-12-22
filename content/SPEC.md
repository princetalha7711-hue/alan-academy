# Alan Academy lesson spec (premium release)

The owner judged the first lessons "cheap and shallow". Every lesson must read like a chapter of a
first-class textbook written by a senior practitioner who teaches well: precise, concrete, warm,
never padded. Audience: motivated adults moving into data science / ML careers (the owner is a data
scientist interested in medicine and business applications).

## File you write
`content/long/<course>-l<level>.js`:

```js
export default {
  'ml-1-1': { ...lesson },
  ...
};
```
Use the exact module ids and titles from `content/courses.js` for your course + level. Only plain
JS data: no imports, no functions. Use template literals for markdown; never put a backtick inside one
(use ~~~ fences for code blocks). Escape `${` as `\${` inside template literals.

Reference solutions go in `tests/solutions/<course>-l<level>.py` as a dict `SOL = {'ml-1-1': '''...'''}`
(one entry per lesson whose practice.type is 'code', and one per project step).

## Lesson object
```js
{
  minutes: 35,                       // honest reading + practice time
  objectives: ['…', '…', '…'],       // 3–5 "you will be able to …" outcomes
  prerequisites: ['ml-1-1'],         // module ids, may be []
  visual: 'gd',                      // optional: one of the existing interactive visuals (list below) if it fits
  visualAt: 3,                      // section index where the visual's idea is taught (default 0)
  sections: [                        // 6–9 sections, 1,800–3,200 words in total across the lesson
    { h: 'Heading', md: `markdown…`,
      check: { q, options:[4 strings], answer: 0-3, why },   // optional quick check, at least 3 in the lesson
      figure: { svg: '<svg …>…</svg>', caption: '…' } },     // optional, at least 1 per lesson
  ],
  caseStudy: { title: '…', domain: 'medicine'|'business'|'science'|'engineering', md: `…` }, // a realistic applied case, 250–450 words, with numbers
  mistakes: ['…'],                   // 4–6 common mistakes and how to avoid them
  interview: [{ q: '…', a: '…' }],    // 4–6 real interview-style questions with model answers
  keyPoints: ['…'],                  // 5–7
  quiz: [{ q, options:[4], answer, why }],  // 6–8 questions that test understanding, not trivia
  practice: { type: 'code', prompt: `markdown`, starter: '…', tests: '…', setup?: '…' }
         // or { type: 'written', prompt: `…`, rubric: ['…'] }
  reading: [{ title: '…', by: '…', note: '…' }], // 2–4 canonical references (books/papers/docs you are CERTAIN exist). No URLs.
}
```

## Content requirements
- Structure each lesson: intuition → concrete example with small numbers worked by hand → the formal
  definition/maths → code (numpy/pandas/scikit-learn or PySpark, in ~~~python fences) → pitfalls →
  where it is used in industry (medicine/business especially).
- Every formula is explained symbol by symbol. Every number in a worked example must be correct; recompute it.
- Code exercises run in the browser with Pyodide: Python 3.12, numpy, pandas, scikit-learn available;
  NO network, NO file system datasets — generate data in code (np.random.default_rng(seed)) or embed a
  small CSV string. Tests are plain `assert`s ending with `print('All tests passed!')`. The starter must
  FAIL the tests; your reference solution must PASS. Keep runtime under 5 s.
- Spark lessons: PySpark is not available in the browser. Show real PySpark in fenced code blocks; for
  exercises use pandas equivalents or the mini RDD engine (`setup` may define it; see `content/lessons-b.js`
  MINI_SPARK) and say so plainly.
- Accuracy over breadth. If unsure about a fact, leave it out. No invented statistics, studies, quotes or URLs.
- Voice: second person, plain English, short paragraphs, no filler ("In today's fast-paced world",
  "dive into", "let's explore", "crucial", "delve", "unlock"), no emoji, no exclamation marks.
- Figures: hand-written SVG, viewBox ~ "0 0 640 300", stroke="currentColor", text fill="currentColor",
  font-size 13, accent fills `var(--fig-accent)`, soft fills `var(--fig-soft)`, second accent `var(--fig-accent-2)`.
  No scripts, no external refs, no <foreignObject>. Diagrams must be correct (axes labelled, arrows meaningful).

## Projects (only the level-2 writer of each course)
`content/projects/<course>.js`:
```js
export default {
  id: 'proj-ml', course: 'ml', title: '…', domain: 'business'|'medicine'|…, minutes: 120,
  brief: `markdown: the scenario, the stakeholder, the deliverable`,
  data: `how the dataset is generated / described`,
  steps: [ { h: '…', md: `instructions`, starter: '…', tests: '…', setup?: '…' } ],  // 4–6 graded steps building on each other
  rubric: ['…'],                    // what a strong final write-up includes
  stretch: ['…'],                   // 2–4 stretch goals
}
```
Each step's code runs after the previous steps' reference solutions (the checker concatenates
`setup` + previous solutions + your step solution + tests). Project solutions: `SOL['proj-ml:1']` etc.

## Existing interactive visuals you may reference
aimap, search, composite, rag, split, gd, tree, forest, threshold, neuron, activations, backprop,
lifecycle, api, drift, spark, lazy, catalyst

## Before you finish
Run `node tests/check_long.mjs content/long/<course>-l<level>.js` (and the project file if you wrote one)
and fix everything until it prints PASS. Report: lessons written, word counts, anything you were unsure of.
